import subprocess
import sys
import textwrap
from decimal import Decimal

import pytest

from app.clients.llm.base import LLMError
from app.db import repositories as repo
from app.services.prompt_loader import load_prompts
from app.services.response_cache import InMemoryResponseCache
from tests import sample_diffs as d
from tests.fakes import tool_reply, tool_use
from tests.harness import CALL_COST, FAKE_PRICES, c, make_job, reply, settings
from tests.test_review_service_agent import REPO

D = Decimal


def tokens(h, direction: str, version: str = "v1") -> float:
    return sample(
        h,
        "reviewer_llm_tokens_total",
        model="fake-model-1",
        direction=direction,
        prompt_version=version,
    )


def sample(h, name: str, **labels) -> float:
    return h.metrics.registry.get_sample_value(name, labels) or 0.0


# ---------- the per-review row ----------


async def test_a_review_leaves_one_row_with_everything_that_matters(make_harness):
    h = make_harness(
        [
            tool_reply(tool_use("read_file", path="app/db.py")),
            tool_reply(tool_use("grep_repo", pattern="def query")),
            reply(c(line=13), c(line=14, confidence=0.2, text="Weak guess about this line")),
        ],
        cfg=settings(
            review_mode="agent",
            prompt_version="v3",
            surrounding_context_lines=5,
            tool_calls_per_minute=100,
            model_prices=FAKE_PRICES,
        ),
        files=REPO,
    )
    review = await h.review()
    m = await repo.get_review_metrics(h.engine, review["id"])

    assert m["outcome"] == "completed"
    assert (m["prompt_version"], m["review_mode"], m["model"]) == (
        "v3",
        "agent",
        "fake-model-1",
    )
    assert m["prompt_fingerprint"] == load_prompts("v3").fingerprint
    assert (m["input_tokens"], m["output_tokens"], m["llm_calls"]) == (300, 60, 3)
    assert m["cost_usd"] == D(CALL_COST) * 3 == D("0.006")
    assert (m["steps"], m["tool_calls"]) == (3, 2)
    assert (m["chunks"], m["chunks_failed"]) == (1, 0)
    assert m["comments_posted"] == 1  # the second comment was filtered out, not posted
    assert m["llm_latency_ms"] == 15  # FakeLLM reports 5ms per call
    assert m["duration_ms"] >= 0
    # the reviews row still carries its own copy of the headline numbers
    assert (review["prompt_version"], review["input_tokens"]) == ("v3", 300)


async def test_each_review_records_the_prompt_version_it_ran_under(make_harness):
    for version, sha in [("v1", "aaa111"), ("v2", "bbb222"), ("v3", "ccc333")]:
        h = make_harness(
            [reply()],
            cfg=settings(prompt_version=version),
            head_shas=(sha,),
        )
        review = await h.review(make_job(sha=sha, delivery=sha))
        m = await repo.get_review_metrics(h.engine, review["id"])
        assert (review["prompt_version"], m["prompt_version"]) == (version, version)


async def test_a_model_without_a_price_has_unknown_cost_not_zero(make_harness):
    h = make_harness([reply(c(line=13))])  # fake-model-1 is not in the built-in table
    review = await h.review()
    m = await repo.get_review_metrics(h.engine, review["id"])
    assert m["cost_usd"] is None
    assert m["input_tokens"] == 100  # tokens are still known
    assert sample(h, "reviewer_llm_unpriced_calls_total", model="fake-model-1") == 1
    assert sample(h, "reviewer_llm_cost_usd_total", model="fake-model-1", prompt_version="v1") == 0


async def test_a_review_that_fails_after_spending_tokens_still_records_the_spend(make_harness):
    h = make_harness(
        ["not json", "still not json", "nope"],  # 1 try + 2 re-asks, all unusable
        cfg=settings(model_prices=FAKE_PRICES),
    )
    review = await h.review()
    assert review["status"] == "failed"
    m = await repo.get_review_metrics(h.engine, review["id"])
    assert m["outcome"] == "failed"
    assert (m["input_tokens"], m["llm_calls"], m["comments_posted"]) == (300, 3, 0)
    assert m["cost_usd"] == D("0.006")
    assert (m["chunks"], m["chunks_failed"]) == (1, 1)


async def test_a_review_superseded_after_the_model_ran_keeps_its_cost(make_harness):
    # head moves on between the start and the end of the review
    h = make_harness(
        [reply(c(line=13))],
        cfg=settings(model_prices=FAKE_PRICES),
        head_shas=("abc123", "newer"),
    )
    review = await h.review()
    assert (review["status"], review["skip_reason"]) == ("skipped", "superseded")
    m = await repo.get_review_metrics(h.engine, review["id"])
    assert (m["outcome"], m["comments_posted"], m["cost_usd"]) == ("skipped", 0, D(CALL_COST))


async def test_a_review_skipped_before_any_model_call_has_no_metrics_row(make_harness):
    h = make_harness([], diff=d.added_file("package-lock.json", 5))
    review = await h.review()
    assert review["skip_reason"] == "no_reviewable_files"
    assert await repo.get_review_metrics(h.engine, review["id"]) is None


# ---------- Prometheus ----------


async def test_a_completed_review_updates_every_family(make_harness):
    h = make_harness(
        [reply(c(line=13))],
        cfg=settings(model_prices=FAKE_PRICES),
        cache=InMemoryResponseCache(),
    )
    await h.review()
    v = {"prompt_version": "v1"}

    assert sample(h, "reviewer_reviews_total", outcome="completed", **v) == 1
    assert tokens(h, "input") == 100
    assert tokens(h, "output") == 20
    assert sample(h, "reviewer_llm_cost_usd_total", model="fake-model-1", **v) == 0.002
    assert sample(h, "reviewer_review_duration_seconds_count", **v) == 1
    assert sample(h, "reviewer_llm_call_duration_seconds_count", model="fake-model-1", **v) == 1
    assert sample(h, "reviewer_cache_requests_total", result="miss", **v) == 1
    assert sample(h, "reviewer_cache_requests_total", result="hit", **v) == 0


async def test_cache_hits_are_counted_so_a_hit_rate_can_be_computed(make_harness):
    cache = InMemoryResponseCache()
    h = make_harness(
        [reply()],
        diff=d.added_file("a.py", 40),
        cfg=settings(model_prices=FAKE_PRICES),
        cache=cache,
    )
    await h.review()
    h.github.head_shas = ["def456"]
    await h.review(make_job(sha="def456", delivery="d-2"))

    hit = sample(h, "reviewer_cache_requests_total", result="hit", prompt_version="v1")
    miss = sample(h, "reviewer_cache_requests_total", result="miss", prompt_version="v1")
    assert (hit, miss) == (1, 1) and hit / (hit + miss) == 0.5
    # tokens and cost were only paid once
    assert (
        sample(
            h,
            "reviewer_llm_tokens_total",
            model="fake-model-1",
            direction="input",
            prompt_version="v1",
        )
        == 100
    )


async def test_a_retried_failure_is_counted_as_a_failure_but_not_as_a_failed_review(
    make_harness,
):
    h = make_harness(
        [reply(c(line=13))], cfg=settings(model_prices=FAKE_PRICES), post_statuses=(500, 200)
    )
    review = await h.review()
    assert review["status"] == "queued"  # a retry is scheduled

    v = {"prompt_version": "v1"}
    assert sample(h, "reviewer_review_failures_total", kind="transient", **v) == 1
    assert sample(h, "reviewer_reviews_total", outcome="failed", **v) == 0  # not final yet
    # the model WAS paid for on this attempt, even though the review will be re-run
    assert tokens(h, "input") == 100
    assert sample(h, "reviewer_llm_cost_usd_total", model="fake-model-1", **v) == 0.002


async def test_a_permanent_failure_is_counted_once_as_failure_and_as_failed_review(
    make_harness,
):
    h = make_harness(["x", "y", "z"])
    await h.review()
    v = {"prompt_version": "v1"}
    assert sample(h, "reviewer_review_failures_total", kind="permanent", **v) == 1
    assert sample(h, "reviewer_reviews_total", outcome="failed", **v) == 1


async def test_running_out_of_retries_makes_a_transient_failure_final(make_harness):
    h = make_harness([LLMError("overloaded", retryable=True)], cfg=settings(max_job_attempts=1))
    review = await h.review()
    assert review["status"] == "failed"
    v = {"prompt_version": "v1"}
    assert sample(h, "reviewer_review_failures_total", kind="transient", **v) == 1
    assert sample(h, "reviewer_reviews_total", outcome="failed", **v) == 1


async def test_skipped_reviews_are_counted_but_do_not_pollute_the_latency_histogram(
    make_harness,
):
    h = make_harness([], diff=d.added_file("package-lock.json", 5))
    await h.review()
    v = {"prompt_version": "v1"}
    assert sample(h, "reviewer_reviews_total", outcome="skipped", **v) == 1
    assert sample(h, "reviewer_review_duration_seconds_count", **v) == 0  # never reached the model


# ---------- the worker forks a process per job: counters must survive that ----------

FORK_SCRIPT = textwrap.dedent(
    """
    import os, sys
    from pathlib import Path
    from app import metrics

    directory = Path(sys.argv[1])
    registry = metrics.enable_multiprocess(directory)   # what the worker does at startup

    def one_job(tokens):                                # what an RQ work horse does
        pid = os.fork()
        if pid == 0:
            m = metrics.get_metrics()
            m.tokens.labels("m", "v1", "input").inc(tokens)
            m.reviews.labels("v1", "completed").inc()
            m.review_seconds.labels("v1").observe(2.0)
            os._exit(0)
        os.waitpid(pid, 0)

    for tokens in (100, 200, 300, 400):
        one_job(tokens)

    def value(name, labels):
        for family in registry.collect():
            for s in family.samples:
                if s.name == name and s.labels == labels:
                    return s.value

    print("tokens", value("reviewer_llm_tokens_total",
                          {"model": "m", "prompt_version": "v1", "direction": "input"}))
    print("reviews", value("reviewer_reviews_total",
                           {"prompt_version": "v1", "outcome": "completed"}))
    print("observations", value("reviewer_review_duration_seconds_count",
                                {"prompt_version": "v1"}))
    print("files", len(list(directory.glob("*.db"))))
    """
)


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="prometheus multiprocess fork semantics are POSIX-only; exercised on Ubuntu CI",
)
def test_counters_add_up_across_forked_jobs_and_do_not_leave_a_file_per_job(tmp_path):
    out = subprocess.run(
        [sys.executable, "-c", FORK_SCRIPT, str(tmp_path / "prom")],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    ).stdout
    result = dict(line.split() for line in out.strip().splitlines())

    assert float(result["tokens"]) == 1000  # 4 jobs, each in its own process
    assert float(result["reviews"]) == 4
    assert float(result["observations"]) == 4
    # 4 jobs, but one file per metric type: not 4 per type (the default PID naming)
    assert int(result["files"]) <= 2
