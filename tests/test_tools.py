import asyncio

import httpx
import pytest
from structlog.testing import capture_logs

from app.schemas.llm import ToolCall
from app.services.token_counter import EstimatingTokenCounter
from app.tools import build_toolset
from app.tools.base import Tool, ToolRegistry, truncate_output
from app.tools.errors import ToolError
from app.tools.grep_repo import MAX_MATCHES, GrepArgs, GrepRepoTool
from app.tools.limits import ToolBudget
from app.tools.list_tests import MAX_RESULTS, ListTestsArgs, ListTestsTool, is_test_path
from app.tools.read_file import MAX_WINDOW, ReadFileArgs, ReadFileTool
from app.tools.snapshot import RepoSnapshot
from tests.fake_repo import FakeRepoSource
from tests.fakes import tool_use
from tests.harness import settings

COUNTER = EstimatingTokenCounter()
SOURCE_FILE = "\n".join(f"line {n}" for n in range(1, 11)) + "\n"


def snapshot_of(files, **kw):
    source = FakeRepoSource(files, **kw)
    return RepoSnapshot(source), source


# ======================= read_file =======================


async def read(files, **args):
    snapshot, _ = snapshot_of(files)
    return await ReadFileTool(snapshot).run(ReadFileArgs(**args))


async def test_read_file_returns_numbered_lines_with_a_header():
    out = await read({"a.py": SOURCE_FILE}, path="a.py")
    assert out.splitlines()[0] == "a.py (lines 1-10 of 10)"
    assert "    1 | line 1" in out and "   10 | line 10" in out
    assert "more lines below" not in out


async def test_read_file_range():
    out = await read({"a.py": SOURCE_FILE}, path="a.py", start=3, end=5)
    assert out.splitlines()[0] == "a.py (lines 3-5 of 10)"
    assert "line 2" not in out and "line 6" not in out
    assert "[5 more lines below: call again with start=6]" in out


async def test_read_file_default_window_and_hard_maximum():
    big = {"big.py": "\n".join(f"l{n}" for n in range(1, 1001))}
    default = await read(big, path="big.py")
    assert "lines 1-200 of 1000" in default and "start=201" in default
    greedy = await read(big, path="big.py", start=1, end=1000)
    assert f"lines 1-{MAX_WINDOW} of 1000" in greedy  # clamped, not an error


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ({"path": "a.py", "start": 99}, "beyond the end"),
        ({"path": "a.py", "start": 5, "end": 2}, "end must not be smaller"),
        ({"path": "missing.py"}, "no file 'missing.py'"),
        ({"path": "../secret"}, "'..'"),
        ({"path": "/etc/passwd"}, "relative"),
    ],
)
async def test_read_file_errors_tell_the_model_what_to_fix(args, message):
    with pytest.raises(ToolError, match=message):
        await read({"a.py": SOURCE_FILE}, **args)


async def test_read_file_never_reaches_the_source_for_a_rejected_path():
    snapshot, source = snapshot_of({"a.py": "x"})
    with pytest.raises(ToolError):
        await ReadFileTool(snapshot).run(ReadFileArgs(path="a/../../etc/passwd"))
    assert source.calls == []


async def test_read_file_clips_very_long_lines():
    out = await read({"min.py": "x" * 5000}, path="min.py")
    assert "[line cut]" in out and len(out) < 600


async def test_read_file_on_a_file_without_trailing_newline():
    out = await read({"a.py": "one\ntwo"}, path="a.py")
    assert "(lines 1-2 of 2)" in out


# ======================= grep_repo =======================

REPO = {
    "src/auth.py": "def login(user):\n    password = user.password\n    return token\n",
    "src/db.py": "def query(sql):\n    return run(sql)\n",
    "tests/test_auth.py": "def test_login():\n    login(None)\n",
    "vendor/x.py": "def login(vendored): pass\n",
}


async def grep(files=REPO, **args):
    snapshot, _ = snapshot_of(files)
    return await GrepRepoTool(snapshot).run(GrepArgs(**args))


async def test_grep_finds_matches_as_path_line_text():
    out = await grep(pattern=r"def login\(")
    assert out.splitlines() == [
        "src/auth.py:1: def login(user):",
    ]  # the vendored copy is not searched


async def test_grep_regex_ignore_case_and_path_prefix():
    assert (await grep(pattern="PASSWORD", ignore_case=True)).startswith("src/auth.py:2")
    assert "No matches" in await grep(pattern="PASSWORD")
    out = await grep(pattern="login", path_prefix="tests")
    assert out.splitlines() == [
        "tests/test_auth.py:1: def test_login():",
        "tests/test_auth.py:2: login(None)",
    ]


async def test_grep_no_matches_says_so():
    assert "No matches for 'nothing_here' in 3 files" in await grep(pattern="nothing_here")


async def test_grep_invalid_regex_is_a_clear_error():
    with pytest.raises(ToolError, match="invalid regular expression"):
        await grep(pattern="(unclosed")


async def test_grep_refuses_a_catastrophic_pattern_instead_of_hanging():
    nasty = {"evil.txt": "a" * 60 + "b"}
    with pytest.raises(ToolError, match="too expensive"):
        await grep(files=nasty, pattern=r"^(a|aa)+$")


async def test_grep_caps_the_number_of_matches_and_says_more_exist():
    many = {"big.txt": "\n".join("needle" for _ in range(200))}
    out = await grep(files=many, pattern="needle")
    assert len([ln for ln in out.splitlines() if ln.startswith("big.txt:")]) == MAX_MATCHES
    assert "more matches exist" in out


async def test_grep_truncates_long_matching_lines():
    out = await grep(files={"a.txt": "needle " + "x" * 1000}, pattern="needle")
    assert out.endswith("...") and len(out) < 300


async def test_grep_path_prefix_is_validated():
    with pytest.raises(ToolError):
        await grep(pattern="x", path_prefix="../other")


async def test_grep_on_a_repository_too_large_to_download():
    snapshot, _ = snapshot_of(REPO, archive_too_large=True)
    with pytest.raises(ToolError, match="too large to search"):
        await GrepRepoTool(snapshot).run(GrepArgs(pattern="x"))


async def test_grep_downloads_the_repository_only_once():
    snapshot, source = snapshot_of(REPO)
    tool = GrepRepoTool(snapshot)
    await tool.run(GrepArgs(pattern="login"))
    await tool.run(GrepArgs(pattern="query"))
    assert source.calls.count(("get_archive",)) == 1


# ======================= list_tests =======================

TREE = {
    "src/auth/login.py": "",
    "src/auth/session.py": "",
    "src/billing/pay.py": "",
    "tests/test_login.py": "",
    "tests/auth/test_session.py": "",
    "tests/test_billing.py": "",
    "web/app.test.ts": "",
    "web/app.ts": "",
    "pkg/server_test.go": "",
    "README.md": "",
}


async def tests_for(path="", files=TREE, **kw):
    snapshot, _ = snapshot_of(files, **kw)
    return await ListTestsTool(snapshot).run(ListTestsArgs(path=path))


@pytest.mark.parametrize(
    "path",
    [
        "tests/test_a.py",
        "a_test.py",
        "web/x.test.ts",
        "web/x.spec.js",
        "pkg/a_test.go",
        "src/FooTest.java",
        "spec/models/user_spec.rb",
        "src/__tests__/thing.js",
        "test/helper.py",
    ],
)
def test_test_files_are_recognised_by_convention(path):
    assert is_test_path(path)


@pytest.mark.parametrize(
    "path",
    [
        "tests/__init__.py",  # support files and fixtures inside tests/ are not tests
        "tests/conftest.py",
        "tests/certs/README.md",
        "tests/certs/expired/Makefile",
        "tests/fixtures/data.json",
    ],
)
def test_support_files_and_fixtures_in_test_directories_are_not_test_files(path):
    assert not is_test_path(path)


@pytest.mark.parametrize(
    "path", ["src/auth/login.py", "README.md", "web/app.ts", "latest/notes.txt"]
)
def test_ordinary_files_are_not_tests(path):
    assert not is_test_path(path)


async def test_lists_the_tests_named_after_the_source_file_first():
    out = await tests_for("src/auth/login.py")
    lines = out.splitlines()
    assert lines[1] == "tests/test_login.py"  # name match ranks first
    assert "tests/test_billing.py" not in out


async def test_a_directory_finds_tests_under_or_mirroring_it():
    out = await tests_for("src/auth")
    assert "tests/auth/test_session.py" in out
    assert "tests/test_billing.py" not in out


async def test_empty_path_lists_all_tests():
    out = await tests_for("")
    assert out.splitlines()[0] == "5 test file(s):"
    assert (
        "tests/test_billing.py" in out and "pkg/server_test.go" in out and "web/app.test.ts" in out
    )
    assert "src/auth/login.py" not in out


async def test_a_repository_without_any_tests_says_so():
    out = await tests_for("src/billing/pay.py", files={"src/billing/pay.py": "", "README.md": ""})
    assert out == "No test files found in the repository."


async def test_when_no_test_is_named_after_the_file_it_does_not_claim_the_file_is_untested():
    """Regression, found on psf/requests: sessions.py is covered by tests/test_requests.py, but
    nothing is NAMED 'sessions'. 'No tests found' there would be a false and costly claim."""
    layout = {
        "src/requests/sessions.py": "",
        "src/requests/api.py": "",
        "tests/test_requests.py": "",
        "tests/test_lowlevel.py": "",
    }
    out = await tests_for("src/requests/sessions.py", files=layout)
    assert "No test file is named after, or located next to, src/requests/sessions.py" in out
    assert "does not mean it is untested" in out and "grep_repo" in out
    assert "tests/test_requests.py" in out and "tests/test_lowlevel.py" in out  # shows what exists
    assert "No test files found" not in out


async def test_the_fallback_listing_is_capped_like_any_other():
    many = {f"tests/test_{n}.py": "" for n in range(100)}
    out = await tests_for("src/unrelated.py", files={**many, "src/unrelated.py": ""})
    assert out.count("tests/test_") == MAX_RESULTS and "70 more not shown" in out


async def test_results_are_capped():
    many = {f"tests/test_{n}.py": "" for n in range(100)}
    out = await tests_for("", files=many)
    assert out.count("tests/test_") == MAX_RESULTS and "70 more not shown" in out


async def test_a_truncated_listing_is_flagged():
    out = await tests_for("", files=TREE, tree_truncated=True)
    assert "GitHub truncated the file listing" in out


async def test_list_tests_rejects_traversal():
    with pytest.raises(ToolError):
        await tests_for("../..")


# ======================= the registry =======================


def registry_for(files=REPO, *, max_total=30, per_minute=20, clock=None):
    snapshot, source = snapshot_of(files)
    budget = ToolBudget(max_total, per_minute, clock=clock or (lambda: 0.0))
    return ToolRegistry(
        [ReadFileTool(snapshot), GrepRepoTool(snapshot), ListTestsTool(snapshot)], budget, COUNTER
    ), source


async def run(registry, name, **args):
    return await registry.execute(tool_use(name, **args), chunk_index=0, step=1)


async def test_tool_specs_describe_every_tool_with_a_json_schema():
    specs = {s.name: s for s in build_toolset(snapshot_of({})[0], settings(), COUNTER).specs()}
    assert set(specs) == {"read_file", "grep_repo", "list_tests"}
    assert specs["read_file"].input_schema["properties"]["path"]["description"]
    assert specs["read_file"].input_schema["required"] == ["path"]
    assert "title" not in specs["read_file"].input_schema


async def test_a_successful_call_returns_content_and_a_record_of_sizes_only():
    registry, _ = registry_for()
    block, record = await run(registry, "read_file", path="src/db.py")
    assert not block.is_error and "def query(sql)" in block.content
    assert (record.tool, record.arguments, record.is_error) == (
        "read_file",
        {"path": "src/db.py"},
        False,
    )
    assert record.output_chars == len(block.content) and record.output_tokens > 0
    assert not hasattr(record, "content")  # the output itself is not stored


async def test_unknown_tool():
    registry, _ = registry_for()
    block, record = await run(registry, "run_shell", cmd="rm -rf /")
    assert block.is_error and "unknown tool 'run_shell'" in block.content
    assert "read_file, grep_repo, list_tests" in block.content and record.is_error


@pytest.mark.parametrize(
    ("name", "args", "expected"),
    [
        ("read_file", {}, "path: Field required"),
        (
            "read_file",
            {"path": "a.py", "start": 0},
            "start: Input should be greater than or equal to 1",
        ),
        ("read_file", {"path": "a.py", "start": "soon"}, "start:"),
        ("grep_repo", {"pattern": ""}, "pattern:"),
        ("grep_repo", {"pattern": "x" * 500}, "pattern:"),
        ("list_tests", {"path": 5}, "path:"),
    ],
)
async def test_invalid_arguments_become_a_readable_error_and_nothing_runs(name, args, expected):
    registry, source = registry_for()
    block, record = await run(registry, name, **args)
    assert block.is_error and f"invalid arguments for {name}" in block.content
    assert expected in block.content
    assert source.calls == [] and record.is_error


@pytest.mark.parametrize("path", ["../../etc/passwd", "/etc/passwd", "%2e%2e/x", "a\\b", "x?ref=y"])
async def test_path_traversal_attempts_are_rejected_before_any_request(path):
    registry, source = registry_for()
    block, record = await run(registry, "read_file", path=path)
    assert block.is_error and record.is_error
    assert source.calls == []  # nothing was fetched


async def test_rate_limit_window_refuses_bursts_then_recovers():
    now = [0.0]
    registry, _ = registry_for(per_minute=2, clock=lambda: now[0])
    first = await run(registry, "list_tests")
    second = await run(registry, "list_tests", path="src")
    third = await run(registry, "list_tests", path="tests")
    assert [r[0].is_error for r in (first, second, third)] == [False, False, True]
    assert "rate limit" in third[0].content
    now[0] = 61.0  # a minute later
    assert not (await run(registry, "list_tests", path="web"))[0].is_error


async def test_total_call_cap_is_hard():
    registry, _ = registry_for(max_total=2)
    await run(registry, "list_tests", path="a")
    await run(registry, "list_tests", path="b")
    block, _ = await run(registry, "list_tests", path="c")
    assert block.is_error and "tool call limit reached (2 per review)" in block.content


async def test_refused_and_invalid_calls_do_not_spend_the_budget():
    registry, _ = registry_for(max_total=1)
    await run(registry, "nope")
    await run(registry, "read_file")  # invalid arguments
    assert not (await run(registry, "list_tests"))[0].is_error  # the one real call is still there


async def test_an_identical_repeated_call_is_refused_without_running():
    registry, source = registry_for()
    seen: set[str] = set()
    call = tool_use("read_file", path="src/db.py")
    await registry.execute(call, chunk_index=0, step=1, seen=seen)
    again, _ = await registry.execute(
        ToolCall(id="other", name="read_file", input={"path": "src/db.py"}),
        chunk_index=0,
        step=2,
        seen=seen,
    )
    assert again.is_error and "already made this exact call" in again.content
    assert source.calls.count(("get_file", "src/db.py")) == 1


async def test_large_output_is_truncated_and_flagged():
    registry, _ = registry_for({"big.py": "\n".join("x" * 80 for _ in range(400))})
    block, record = await run(registry, "read_file", path="big.py", end=400)
    assert "[output truncated: showing" in block.content and record.truncated
    assert len(block.content) < 12_500


def test_truncate_output_cuts_on_a_line_boundary():
    text = "\n".join(f"line{n}" for n in range(100))
    out, truncated = truncate_output(text, 50)
    assert truncated and out.split("\n[output truncated")[0].endswith(tuple("0123456789"))
    assert truncate_output("short", 50) == ("short", False)


class Exploding(Tool):
    name = "explode"
    description = "x"
    args_model = ReadFileArgs

    def __init__(self, exc: BaseException) -> None:
        self._exc = exc

    async def run(self, args):
        raise self._exc


class Slow(Tool):
    name = "slow"
    description = "x"
    args_model = ReadFileArgs
    timeout_seconds = 0.05

    async def run(self, args):
        await asyncio.sleep(1)


def exploding_registry(tool: Tool) -> ToolRegistry:
    return ToolRegistry([tool], ToolBudget(10, 10, clock=lambda: 0.0), COUNTER)


async def test_github_errors_become_a_generic_message_without_details():
    request = httpx.Request("GET", "https://api.github.com/repos/o/r/contents/secret-path")
    registry = exploding_registry(Exploding(httpx.ConnectError("boom to host-x", request=request)))
    block, _ = await run(registry, "explode", path="a")
    assert block.is_error and "temporarily unavailable" in block.content
    assert "host-x" not in block.content and "secret-path" not in block.content


async def test_unexpected_exceptions_do_not_escape_and_do_not_leak():
    registry = exploding_registry(Exploding(KeyError("internal-secret-detail")))
    with capture_logs() as logs:
        block, _ = await run(registry, "explode", path="a")
    assert block.is_error and "internal error" in block.content
    assert "internal-secret-detail" not in block.content
    assert any(entry["event"] == "tool_crashed" for entry in logs)  # but it IS logged


async def test_a_slow_tool_is_cut_off():
    block, record = await run(exploding_registry(Slow()), "slow", path="a")
    assert block.is_error and "timed out" in block.content and record.duration_ms < 500


async def test_cancellation_is_not_swallowed():
    registry = exploding_registry(Exploding(asyncio.CancelledError()))
    with pytest.raises(asyncio.CancelledError):
        await run(registry, "explode", path="a")


async def test_every_call_is_logged_with_tool_arguments_and_sizes_but_not_output():
    registry, _ = registry_for()
    with capture_logs() as logs:
        await run(registry, "read_file", path="src/db.py")
        await run(registry, "grep_repo", pattern="login")
    calls = [e for e in logs if e["event"] == "tool_call"]
    assert [(e["tool"], e["is_error"]) for e in calls] == [
        ("read_file", False),
        ("grep_repo", False),
    ]
    assert calls[0]["arguments"] == {"path": "src/db.py"}
    assert (
        calls[0]["output_chars"] > 0 and "output_tokens" in calls[0] and "duration_ms" in calls[0]
    )
    assert all("def query" not in str(e) for e in calls)  # file contents never reach the log


async def test_secrets_in_arguments_are_masked_in_the_record_and_the_log():
    registry, _ = registry_for()
    leaked = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2"
    with capture_logs() as logs:
        _, record = await run(registry, "grep_repo", pattern=leaked)
    assert "ghp_" not in str(record.arguments) and "[REDACTED]" in record.arguments["pattern"]
    assert leaked not in str(logs)
