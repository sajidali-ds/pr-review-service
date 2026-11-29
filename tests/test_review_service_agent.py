"""The whole review in agent mode: webhook-level plumbing is covered elsewhere; here a scripted
LLM investigates a fake repository and the review is posted and recorded."""

import pytest

from app.clients.llm.base import LLMError
from app.db import repositories as repo
from tests.fakes import tool_reply, tool_use
from tests.harness import c, reply, settings

AUTH = "\n".join(f"line {n}" for n in range(1, 61))  # app/auth.py at the head commit
REPO = {
    "app/auth.py": AUTH,
    "app/db.py": "def query(sql):\n    return run(sql)\n",
    "tests/test_auth.py": "def test_login(): pass\n",
}


def agent_cfg(**overrides):
    return settings(
        review_mode="agent",
        prompt_version="v2",
        surrounding_context_lines=5,
        tool_calls_per_minute=100,
        **overrides,
    )


async def test_the_model_investigates_the_repository_and_the_review_records_everything(
    make_harness,
):
    h = make_harness(
        [
            tool_reply(tool_use("read_file", path="app/db.py")),
            tool_reply(
                tool_use("grep_repo", pattern="def query"),
                tool_use("list_tests", path="app/auth.py"),
            ),
            reply(c(line=13, text="Password is stored in plain text")),
        ],
        cfg=agent_cfg(),
        files=REPO,
    )
    review = await h.review()

    assert h.raised is None and review["status"] == "completed"
    assert len(h.github.posts) == 1 and h.github.posts[0]["comments"][0]["line"] == 13

    # three model calls were made and ALL their tokens are accounted for
    assert len(h.llm.calls) == 3
    assert (review["input_tokens"], review["output_tokens"]) == (300, 60)
    assert review["prompt_version"] == "v2"

    # every tool call was recorded for debugging and evaluation
    rows = await repo.get_tool_calls(h.engine, review["id"])
    assert [(r["tool"], r["step"], r["is_error"]) for r in rows] == [
        ("read_file", 1, False),
        ("grep_repo", 2, False),
        ("list_tests", 2, False),
    ]
    assert rows[0]["arguments"] == {"path": "app/db.py"}
    assert rows[1]["arguments"] == {"pattern": "def query"}
    assert all(
        r["output_chars"] > 0 and r["output_tokens"] > 0 and r["chunk_index"] == 0 for r in rows
    )
    assert all(r["duration_ms"] >= 0 and r["truncated"] is False for r in rows)


async def test_everything_read_from_github_is_pinned_to_the_pr_head_commit(make_harness):
    h = make_harness(
        [
            tool_reply(tool_use("read_file", path="app/db.py")),
            tool_reply(tool_use("grep_repo", pattern="query")),
            tool_reply(tool_use("list_tests")),
            reply(),
        ],
        cfg=agent_cfg(),
        files=REPO,
    )
    await h.review()

    refs = {ref for _, ref in h.github.content_requests}
    assert refs == {"abc123"}  # never a branch name, never "main"
    assert {p for p, _ in h.github.content_requests} == {"app/auth.py", "app/db.py"}
    assert h.github.tree_requests == ["abc123"] and h.github.tarball_requests == ["abc123"]


async def test_the_model_sees_the_code_around_each_change_marked_as_not_part_of_the_pr(
    make_harness,
):
    h = make_harness([reply()], cfg=agent_cfg(), files=REPO)
    await h.review()
    task = h.llm.calls[0]["messages"][0].content
    assert "    5 ~ line 5" in task and "   22 ~ line 22" in task  # 5 lines above/below hunk 1
    assert "   13 +     password = user.password" in task  # the real change is unchanged
    assert "package-lock.json" not in task  # skipped files still never reach the model


async def test_surrounding_code_is_fetched_once_per_file_and_shared_with_the_tools(make_harness):
    h = make_harness(
        [tool_reply(tool_use("read_file", path="app/auth.py", start=1, end=3)), reply()],
        cfg=agent_cfg(),
        files=REPO,
    )
    await h.review()
    # app/auth.py was read for the surrounding code AND requested by the model: one request
    assert [p for p, _ in h.github.content_requests].count("app/auth.py") == 1


async def test_a_limit_hit_in_agent_mode_still_posts_a_review(make_harness):
    endless = [tool_reply(tool_use("list_tests", path=f"d{n}")) for n in range(2)]
    h = make_harness([*endless, reply(c(line=13))], cfg=agent_cfg(agent_max_steps=2), files=REPO)
    review = await h.review()
    assert review["status"] == "completed" and len(h.github.posts) == 1
    assert h.llm.calls[-1]["tool_choice"] == "none"  # the wrap-up call
    assert len(await repo.get_tool_calls(h.engine, review["id"])) == 2


async def test_github_trouble_while_the_agent_works_is_reported_to_the_model_not_fatal(
    make_harness,
):
    h = make_harness(
        [tool_reply(tool_use("read_file", path="app/db.py")), reply(c(line=13))],
        cfg=agent_cfg(),
        files=REPO,
        contents_status=500,
    )
    review = await h.review()

    assert review["status"] == "completed" and len(h.github.posts) == 1
    result = h.llm.calls[1]["messages"][2].content[0]
    assert result.is_error and "temporarily unavailable" in result.content
    assert "500" not in result.content  # details stay out of what the model sees
    rows = await repo.get_tool_calls(h.engine, review["id"])
    assert rows[0]["is_error"] is True and "temporarily unavailable" in rows[0]["error"]
    # and the surrounding code, which needed the same endpoint, was simply left out
    assert "~" not in h.llm.calls[0]["messages"][0].content.split("<diff_")[1]


async def test_a_path_traversal_attempt_never_reaches_github_in_a_full_review(make_harness):
    h = make_harness(
        [tool_reply(tool_use("read_file", path="../../other-repo/secrets.txt")), reply(c(line=13))],
        cfg=agent_cfg(),
        files=REPO,
    )
    review = await h.review()
    requested = {p for p, _ in h.github.content_requests}
    assert requested == {
        "app/auth.py"
    }  # only the surrounding-code read; the attack made no request
    rows = await repo.get_tool_calls(h.engine, review["id"])
    assert rows[0]["is_error"] and "'..'" in rows[0]["error"]
    assert review["status"] == "completed"


async def test_a_retryable_llm_failure_during_the_investigation_schedules_a_job_retry(make_harness):
    h = make_harness(
        [
            tool_reply(tool_use("list_tests")),
            LLMError("LLM API returned HTTP 429", retryable=True, retry_after=75.0),
        ],
        cfg=agent_cfg(),
        files=REPO,
    )
    review = await h.review()
    assert (review["status"], len(h.retries)) == ("queued", 1)
    assert h.retries[0][0] == 75.0  # the API's Retry-After was respected
    assert h.github.posts == []


async def test_single_pass_mode_never_touches_the_repository_endpoints(make_harness):
    h = make_harness([reply(c(line=13))], files=REPO)  # default test settings: single_pass
    review = await h.review()
    assert review["status"] == "completed"
    assert (h.github.content_requests, h.github.tree_requests, h.github.tarball_requests) == (
        [],
        [],
        [],
    )
    assert h.llm.calls[0]["tools"] is None
    assert await repo.get_tool_calls(h.engine, review["id"]) == []


async def test_secrets_the_model_greps_for_are_masked_in_what_is_stored(make_harness):
    leaked = "ghp_" + "Zy9X8w7V6u5T4s3R2q1P0o9N"
    h = make_harness(
        [tool_reply(tool_use("grep_repo", pattern=leaked)), reply()], cfg=agent_cfg(), files=REPO
    )
    review = await h.review()
    (row,) = await repo.get_tool_calls(h.engine, review["id"])
    assert leaked not in str(row["arguments"]) and "[REDACTED]" in row["arguments"]["pattern"]


@pytest.mark.parametrize("mode", ["single_pass", "agent"])
async def test_both_modes_post_the_same_kind_of_review(make_harness, mode):
    cfg = agent_cfg() if mode == "agent" else settings()
    h = make_harness([reply(c(line=13))], cfg=cfg, files=REPO)
    review = await h.review()
    assert (review["status"], review["post_mode"]) == ("completed", "inline")
    assert h.github.posts[0]["comments"][0]["path"] == "app/auth.py"
