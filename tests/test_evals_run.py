"""Running cases offline, cache replay, metrics, the comparison report, labelling, the CLI."""

import csv
import io
import json

import httpx
import pytest
import respx

from app.clients.github_auth import GitHubAuth
from app.clients.github_client import GitHubClient
from app.clients.llm.base import LLMError
from app.schemas.github import ReviewJob
from app.services.diff_pipeline import prepare_review_input
from app.services.prompt_loader import load_prompts
from evals import dataset
from evals.__main__ import main
from evals.cache import EvalCache, cache_key
from evals.labelling import collect, run_labelling
from evals.labels import load_case_labels, load_labels
from evals.matching import comment_fingerprint, match_comments
from evals.metrics import Rate, compute
from evals.report import build, to_csv, to_markdown, write_report
from evals.runner import Context, EvalAborted, EvalConfig, build_input, run_case, run_experiment
from evals.schemas import CommentRecord
from tests.evals_support import (
    CALL_COST,
    PRICES,
    ResponderLLM,
    by_file,
    comment,
    make_case,
    numbered,
)
from tests.fakes import FakeLLM, tool_reply, tool_use
from tests.harness import settings

API = "https://api.github.com"


def ctx_for(tmp_path, llm, version="v1", mode="single_pass", **cfg) -> Context:
    config = EvalConfig(model="fake-model", prompt_version=version, review_mode=mode, **cfg)
    return Context(llm, load_prompts(version), EvalCache(tmp_path / "cache"), PRICES, config)


# ---------- one case ----------


async def test_a_case_is_reviewed_mapped_and_costed(tmp_path):
    case = make_case(tmp_path, "c1")
    llm = ResponderLLM(by_file({"app/a.py": [comment("app/a.py", 12)]}))
    result = await run_case(case, ctx_for(tmp_path, llm))

    assert result.status == "ok" and result.chunks == 1 and result.live_chunks == 1
    (c,) = result.comments
    assert c.would_post and c.mapped_line == 12 and c.effective_file == "app/a.py"
    assert (result.input_tokens, result.output_tokens, result.llm_calls) == (100, 20, 1)
    assert result.cost_usd == CALL_COST and result.spent_usd == CALL_COST
    assert result.models == ["fake-model-1"]


async def test_comments_removed_by_noise_control_are_kept_and_marked(tmp_path):
    case = make_case(tmp_path, "c1")
    llm = ResponderLLM(
        by_file(
            {
                "app/a.py": [
                    comment("app/a.py", 12, "real problem", 0.9),
                    comment("app/a.py", 13, "unsure", 0.2),
                    comment("elsewhere.py", 1, "hallucinated file", 0.9),
                ]
            }
        )
    )
    result = await run_case(case, ctx_for(tmp_path, llm))
    reasons = {c.body: (c.would_post, c.suppressed_reason) for c in result.comments}
    assert reasons["real problem"] == (True, None)
    assert reasons["unsure"] == (False, "low_confidence")
    assert reasons["hallucinated file"] == (False, "file_not_in_diff")


async def test_a_second_run_replays_the_cache_and_reports_the_original_cost(tmp_path):
    case = make_case(tmp_path, "c1")
    llm = ResponderLLM(by_file({"app/a.py": [comment("app/a.py", 12)]}))
    ctx = ctx_for(tmp_path, llm)
    first = await run_case(case, ctx)
    second = await run_case(case, ctx)

    assert len(llm.calls) == 1  # the second run did not call the model
    assert second.cache_hits == 1 and second.live_chunks == 0
    assert second.comments == first.comments
    # a cached run is not free: it reports what the answer cost when it was made ...
    assert second.cost_usd == first.cost_usd == CALL_COST
    assert second.wall_ms == first.wall_ms and second.llm_latency_ms == first.llm_latency_ms
    # ... while the spend of THIS run is zero
    assert second.spent_usd == "0.000000"


async def test_changing_anything_that_affects_the_answer_misses_the_cache(tmp_path):
    case = make_case(tmp_path, "c1")
    llm = ResponderLLM(lambda _text: "[]")
    await run_case(case, ctx_for(tmp_path, llm))
    await run_case(case, ctx_for(tmp_path, llm, version="v3"))  # other prompt text
    await run_case(case, ctx_for(tmp_path, llm, temperature=0.0))  # other temperature
    assert len(llm.calls) == 3
    off = ctx_for(tmp_path, llm)
    off.cache = EvalCache(tmp_path / "cache", enabled=False)
    await run_case(case, off)
    assert len(llm.calls) == 4  # --no-cache really asks again


async def test_the_prompt_text_of_a_chunk_is_identical_on_every_run(tmp_path):
    case = make_case(tmp_path, "c1")
    seen = []
    for run in range(2):
        llm = ResponderLLM(lambda _text: "[]")
        ctx = ctx_for(tmp_path / f"run{run}", llm)
        await run_case(case, ctx)
        seen.append(llm.calls[0][0].content)
    assert seen[0] == seen[1]  # production uses a random nonce; the eval does not


async def test_failed_chunks_are_reported_and_never_cached(tmp_path):
    case = make_case(tmp_path, "c1")

    def boom(_text):
        raise LLMError("HTTP 429", retryable=True)

    ctx = ctx_for(tmp_path, ResponderLLM(lambda t: boom(t)))
    # the fake raises inside complete(); LLMError must come out as a failed case, not a crash
    result = await run_case(case, ctx)
    assert result.status == "failed" and result.retryable_failure
    assert not list((tmp_path / "cache").rglob("*.json"))


async def test_agent_mode_gives_the_model_the_case_repository_as_tools(tmp_path):
    case = make_case(tmp_path, "c1")
    llm = FakeLLM([tool_reply(tool_use("read_file", path="app/a.py", start=1, end=3)), "[]"])
    result = await run_case(case, ctx_for(tmp_path, llm, version="v2", mode="agent"))

    assert result.status == "ok" and result.tool_calls == 1 and result.steps == 2
    assert result.tools_available and llm.calls[0]["tools"]
    assert result.llm_calls == 2


async def test_a_case_without_a_repo_is_reviewed_by_an_agent_without_tools(tmp_path):
    case = make_case(tmp_path, "c1")
    import shutil

    shutil.rmtree(case.path / "repo")
    case = dataset.load_case(case.path)
    llm = FakeLLM(["[]"])
    result = await run_case(case, ctx_for(tmp_path, llm, version="v2", mode="agent"))
    assert llm.calls[0]["tools"] is None and result.tools_available is False


async def test_the_eval_builds_the_same_chunks_as_the_production_pipeline(tmp_path, rsa_keys):
    """Guards drift: evals/runner.build_input mirrors diff_pipeline.prepare_review_input."""
    case = make_case(tmp_path, "c1")
    head_files = {
        p: (case.repo_dir / p).read_text()  # type: ignore[operator]
        for p in ("app/a.py",)
    }
    cfg = EvalConfig(model="m", prompt_version="v2", review_mode="agent")
    expected, _ = await build_input(case, cfg)

    from app.tools.snapshot import RepoSnapshot
    from app.tools.source import GitHubRepoSource
    from tests.fake_github import FakeGitHub

    with respx.mock(assert_all_called=False) as mock:
        FakeGitHub(mock, diff=case.diff_text, files=head_files)
        async with httpx.AsyncClient(base_url=API) as http:
            github = GitHubClient(http, GitHubAuth("1", rsa_keys[0], http))
            job = ReviewJob(
                delivery_id="d", repo_full_name="octo/repo", pr_number=7, head_sha="abc123",
                installation_id=999,
            )  # fmt: skip
            snapshot = RepoSnapshot(GitHubRepoSource(github, "octo/repo", "abc123", 999))
            actual = await prepare_review_input(
                github, job, settings(surrounding_context_lines=20), snapshot=snapshot
            )
    assert [c.text for c in actual.chunks] == [c.text for c in expected.chunks]
    assert "~" in expected.chunks[0].text  # surrounding code really was added


# ---------- matching ----------


def record(file="app/a.py", line=12, mapped=None, body="x", category="bug") -> CommentRecord:
    return CommentRecord(
        fingerprint=comment_fingerprint("c", file, line, body), file=file, line=line,
        mapped_file=file if mapped else None, mapped_line=mapped, severity="high",
        category=category, confidence=0.9, body=body, would_post=True,
    )  # fmt: skip


def test_a_comment_hits_an_issue_within_the_tolerance_only(tmp_path):
    issue = make_case(tmp_path, "c1").labels.issues[0]  # line 12
    for line, hit in [(10, True), (14, True), (9, False), (15, False)]:
        assert bool(match_comments([record(line=line)], [issue], 2).by_issue["issue-1"]) is hit
    assert not match_comments([record(file="other.py")], [issue], 2).by_issue["issue-1"]
    assert match_comments([record(file="./app/a.py")], [issue], 2).by_issue["issue-1"]


def test_the_relocated_line_is_what_counts_not_the_one_the_model_wrote(tmp_path):
    issue = make_case(tmp_path, "c1").labels.issues[0]
    far = record(line=40, mapped=12)  # the mapper moved it onto the issue
    assert match_comments([far], [issue], 2).by_issue["issue-1"]


def test_the_fingerprint_ignores_case_and_spacing_but_not_the_line():
    a = comment_fingerprint("c", "f.py", 3, "Missing  CHECK here")
    assert a == comment_fingerprint("c", "f.py", 3, "missing check   here")
    assert a != comment_fingerprint("c", "f.py", 4, "missing check here")


def test_wilson_interval_and_empty_rates():
    low, high = Rate(25, 40).wilson()
    assert 0.46 < low < 0.48 and 0.75 < high < 0.78
    assert Rate(0, 0).value is None and Rate(0, 0).wilson() is None
    assert Rate(10, 10).wilson()[1] == 1.0


def test_cache_entries_survive_corruption_and_keys_cover_the_settings(tmp_path):
    cache = EvalCache(tmp_path)
    key = cache_key(case_content_hash="h", chunk_text="t", settings={"a": 1})
    assert key != cache_key(case_content_hash="h", chunk_text="t", settings={"a": 2})
    path = cache._path(key)
    path.parent.mkdir(parents=True)
    path.write_text("{not json")
    assert cache.get(key) is None  # unreadable = just review again


# ---------- a whole experiment, metrics, report ----------


def three_cases(tmp_path):
    make_case(tmp_path, "case-a", path="app/a.py")  # issue at line 12
    make_case(tmp_path, "case-b", path="app/b.py")  # issue at line 12
    make_case(tmp_path, "case-c", path="app/c.py", issue_line=None)  # clean
    return dataset.load_cases(tmp_path / "cases")


async def run_version(tmp_path, cases, version, mapping, **kw):
    llm = kw.pop("llm", None) or ResponderLLM(by_file(mapping))
    ctx = ctx_for(tmp_path, llm, version=version)
    return await run_experiment(
        cases, ctx, experiment="exp", dataset_path=tmp_path / "cases",
        dataset_hash=dataset.dataset_hash(cases), results_dir=tmp_path / "results",
        progress=lambda _line: None, **kw,
    )  # fmt: skip


V1 = {
    "app/a.py": [comment("app/a.py", 12, "catches a")],  # hits issue in a
    "app/b.py": [comment("app/b.py", 15, "wrong place")],  # misses issue in b
    "app/c.py": [comment("app/c.py", 12, "alarm on clean")],  # clean PR alarm
}
V3 = {**V1, "app/b.py": [comment("app/b.py", 12, "now catches b")]}


async def test_metrics_follow_their_definitions(tmp_path):
    cases = three_cases(tmp_path)
    run = await run_version(tmp_path, cases, "v1", V1)
    by_id = {c.id: c for c in cases}
    labels = {}
    for r in run.cases:
        (c,) = r.comments
        labels[(r.case_id, c.fingerprint)] = {
            "case-a": "useful",
            "case-b": "wrong",
            "case-c": "noise",
        }[r.case_id]

    m = compute(run, by_id, labels, tolerance=2)
    assert (m.recall.num, m.recall.den) == (1, 2)
    assert (m.verified_recall.num, m.verified_recall.den) == (1, 2)
    assert (m.unmatched_rate.num, m.unmatched_rate.den) == (2, 3)
    assert (m.clean_alarm_rate.num, m.clean_alarm_rate.den) == (1, 1)
    assert (m.useful_rate.num, m.wrong_rate.num, m.noise_rate.num) == (1, 1, 1)
    assert (m.label_coverage.num, m.label_coverage.den) == (3, 3)
    assert m.comments_per_pr == 1.0
    assert m.cost_per_pr == pytest.approx(0.002) and m.cost_total == pytest.approx(0.006)
    assert m.recall_by_category["bug"].den == 2


async def test_without_labels_the_label_based_rates_are_undefined_not_zero(tmp_path):
    cases = three_cases(tmp_path)
    run = await run_version(tmp_path, cases, "v1", V1)
    m = compute(run, {c.id: c for c in cases}, {}, tolerance=2)
    assert m.useful_rate.value is None and m.label_coverage.num == 0
    assert m.recall.value == 0.5  # label-free metrics still work


async def test_unpriced_models_give_unknown_cost_not_zero(tmp_path):
    cases = three_cases(tmp_path)
    ctx = ctx_for(tmp_path, ResponderLLM(by_file(V1)))
    ctx.prices = type(PRICES)({})  # no prices at all
    run = await run_experiment(
        cases, ctx, experiment="e", dataset_path=tmp_path, dataset_hash="h",
        results_dir=tmp_path / "r", progress=lambda _l: None,
    )  # fmt: skip
    m = compute(run, {c.id: c for c in cases}, {}, tolerance=2)
    assert m.cost_per_pr is None and m.cost_total is None


async def test_comparison_report_has_deltas_gained_issues_markdown_and_csv(tmp_path):
    cases = three_cases(tmp_path)
    runs = [
        await run_version(tmp_path, cases, "v1", V1),
        await run_version(tmp_path, cases, "v3", V3),
    ]
    by_id = {c.id: c for c in cases}
    md_path, csv_path, metrics, ids = write_report(runs, by_id, {}, 2, tmp_path / "reports", "cmp")
    text = md_path.read_text()
    assert "| Recall (issues caught by a posted comment) | 50% (1/2)" in text
    assert "100% (2/2)" in text  # v3 caught both
    assert "+50.0 pp" in text and "case-b / issue-1" in text
    assert "not every posted comment is labelled" in text

    rows = list(csv.DictReader(io.StringIO(csv_path.read_text())))
    assert [r["prompt_version"] for r in rows] == ["v1", "v3"]
    assert [float(r["recall"]) for r in rows] == [0.5, 1.0]
    assert rows[0]["recall_num"] == "1" and rows[0]["recall_den"] == "2"
    assert to_csv(metrics).replace(
        "\r\n", "\n"
    ) == csv_path.read_text() and "Recall" in to_markdown(runs, metrics, by_id, ids, 2)


async def test_a_case_that_failed_in_one_run_is_left_out_of_all_runs(tmp_path):
    cases = three_cases(tmp_path)
    ok = await run_version(tmp_path, cases, "v1", V1)

    def flaky(text: str) -> str:
        if "app/b.py" in text:
            raise LLMError("HTTP 500", retryable=True)
        return by_file(V1)(text)

    bad = await run_version(tmp_path, cases, "v3", {}, llm=ResponderLLM(flaky))
    assert [r.status for r in bad.cases] == ["ok", "failed", "ok"]
    by_id = {c.id: c for c in cases}
    metrics, ids = build([ok, bad], by_id, {}, 2)
    assert ids == {"case-a", "case-c"}
    assert [m.n_cases for m in metrics] == [2, 2]
    assert metrics[0].issues_total == 1  # case-b's issue no longer counts for v1 either


async def test_a_run_aborts_when_every_case_fails_permanently(tmp_path):
    for n in range(5):
        make_case(tmp_path, f"c{n}")
    cases = dataset.load_cases(tmp_path / "cases")

    def bad_key(_text: str) -> str:
        raise LLMError("HTTP 401", retryable=False)

    with pytest.raises(EvalAborted, match="Nothing from this run was saved"):
        await run_version(tmp_path, cases, "v1", {}, llm=ResponderLLM(bad_key))
    assert not (tmp_path / "results").exists()


async def test_run_record_has_the_reproducibility_metadata(tmp_path):
    cases = three_cases(tmp_path)
    run = await run_version(tmp_path, cases, "v1", V1)
    saved = json.loads(next((tmp_path / "results").glob("*.json")).read_text())
    assert saved["config"]["prompt_fingerprint"] == load_prompts("v1").fingerprint
    assert saved["dataset_hash"] == dataset.dataset_hash(cases)
    assert saved["models_reported"] == ["fake-model-1"] and saved["environment"]["httpx"]
    assert any("alias" in w for w in run.warnings)  # 'fake-model' is not a dated snapshot
    assert any("temperature" in w for w in run.warnings)


# ---------- labelling ----------


async def test_labelling_is_blind_saved_immediately_and_undoable(tmp_path):
    cases = three_cases(tmp_path)
    run = await run_version(tmp_path, cases, "v1", V1)
    by_id = {c.id: c for c in cases}
    items = collect([run], by_id, include_suppressed=False, relabel=False)
    assert len(items) == 3

    answers = iter(["u", "w", "b", "n", "q"])  # useful, wrong, undo the wrong one, noise, quit
    shown = []
    written = run_labelling(
        items, tolerance=2, input_fn=lambda _p: next(answers), print_fn=shown.append
    )
    assert written == 2
    assert "v1" not in "\n".join(shown)  # the prompt version is never shown
    labels = load_labels(cases)
    assert sorted(labels.values()) == ["noise", "useful"]  # the undone 'wrong' is gone
    # labelled comments are not offered again; the one left is
    assert len(collect([run], by_id, include_suppressed=False, relabel=False)) == 1
    assert len(collect([run], by_id, include_suppressed=False, relabel=True)) == 3


async def test_the_same_comment_from_two_runs_is_labelled_once(tmp_path):
    cases = three_cases(tmp_path)
    r1 = await run_version(tmp_path, cases, "v1", V1)
    r2 = await run_version(tmp_path, cases, "v3", V1)  # identical comments
    items = collect([r1, r2], {c.id: c for c in cases}, include_suppressed=False, relabel=False)
    assert len(items) == 3
    assert load_case_labels(cases[0].path) == {}


# ---------- command line ----------


def test_cli_list_and_dry_run(tmp_path, capsys):
    make_case(tmp_path, "c1")
    cases_dir = str(tmp_path / "cases")
    assert main(["list", "--cases-dir", cases_dir]) == 0
    assert "1 cases: 0 clean, 1 with issues" in capsys.readouterr().out

    args = ["run", "--prompt-versions", "v1", "v3", "--model", "openai/gpt-oss-120b", "--dry-run"]
    args += ["--cases-dir", cases_dir, "--cache-dir", str(tmp_path / "cache")]
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "DRY RUN" in out and "v1 (single_pass)" in out and "lower-bound cost" in out
    assert "v3 (agent)" in out  # v3 has a tools section; v1 does not

    assert main([*args[:2], "nope", *args[3:]]) == 2  # unknown prompt version
    assert main(["list", "--cases-dir", str(tmp_path / "missing")]) == 2


def test_cli_new_case_creates_a_loadable_case(tmp_path, capsys):
    base, head = tmp_path / "base", tmp_path / "head"
    for directory, text in ((base, numbered(20)), (head, numbered(20, {5: "BAD"}))):
        directory.mkdir()
        (directory / "m.py").write_text(text)
    out = tmp_path / "cases"
    spec = "m.py:5-5:security:hard-coded"
    code = main(["new-case", "--id", "mine", "--base", str(base), "--head", str(head),
                 "--issue", spec, "--out", str(out)])  # fmt: skip
    assert code == 0
    (case,) = dataset.load_cases(out)
    assert case.labels.issues[0].category == "security" and "+BAD" in case.diff_text
