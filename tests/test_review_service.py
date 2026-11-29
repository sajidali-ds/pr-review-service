import httpx
import pytest

from app.clients.llm.base import LLMError
from app.db import repositories as repo
from app.services.summary import marker_for
from tests import sample_diffs as d
from tests.harness import STALE, c, make_job, reply, settings

# ---------- happy path ----------


async def test_full_review_posts_one_batched_review_with_inline_comments_and_summary(make_harness):
    h = make_harness(
        [
            reply(
                c(line=13),  # kept
                c(line=14, text="Password stored in plain text here"),  # duplicate of the first
                c(line=200, severity="medium", category="bug", text="Off the diff entirely"),
                c(file="nope.py", line=1, text="File does not exist"),
                c(line=44, severity="low", category="style", text="Rename this", confidence=0.3),
                c(
                    line=18,
                    severity="medium",
                    category="bug",
                    text="Logout never revokes the session",
                ),
            )
        ]
    )
    review = await h.review()

    # exactly one review was posted
    (posted,) = h.github.posts
    assert posted["commit_id"] == "abc123" and posted["event"] == "COMMENT"
    assert [(x["path"], x["line"], x["side"]) for x in posted["comments"]] == [
        ("app/auth.py", 13, "RIGHT"),
        ("app/auth.py", 17, "RIGHT"),  # line 18 was outside the diff -> moved to 17
    ]
    assert posted["comments"][0]["body"].startswith("**High · security** · confidence 90%")
    assert "moved to the nearest changed line" in posted["comments"][1]["body"]

    summary = posted["body"]
    assert "Posted **2 inline comments**" in summary
    assert "| high | 1 |" in summary and "| medium | 1 |" in summary
    assert "1 duplicate" in summary and "1 low confidence" in summary
    assert "1 outside the diff" in summary and "1 unknown file" in summary
    assert "- lockfile: `package-lock.json`" in summary  # skipped files are reported
    assert marker_for("abc123") in summary

    # the database agrees
    assert (review["status"], review["post_mode"], review["github_review_id"]) == (
        "completed",
        "inline",
        555,
    )
    assert (review["input_tokens"], review["output_tokens"], review["prompt_version"]) == (
        100,
        20,
        "v1",
    )
    assert review["completed_at"] is not None
    rows = await repo.get_comments(h.engine, review["id"])
    assert len(rows) == 6
    assert sorted(r["suppressed_reason"] or "posted" for r in rows) == sorted(
        ["posted", "posted", "duplicate", "line_not_in_diff", "file_not_in_diff", "low_confidence"]
    )
    relocated = next(r for r in rows if r["original_line"] == 18)
    assert (relocated["line"], relocated["posted"]) == (17, True)


async def test_only_reviewable_files_are_sent_to_the_model(make_harness):
    h = make_harness([reply()])
    await h.review()
    sent = h.llm.calls[0]["messages"][0].content
    assert "app/auth.py" in sent and "package-lock.json" not in sent


# ---------- new commit on the same PR ----------


async def test_new_commit_gets_its_own_review_on_its_own_sha(make_harness):
    h = make_harness([reply(c(line=13)), reply(c(line=13))], head_shas=["sha1"])
    first = await h.review(make_job("sha1", "d-1"))

    h.github.head_shas[:] = ["sha2"]  # the author pushes again
    second = await h.review(make_job("sha2", "d-2"))

    assert [p["commit_id"] for p in h.github.posts] == ["sha1", "sha2"]
    assert first["id"] != second["id"]
    assert (first["status"], second["status"]) == ("completed", "completed")
    assert [r["head_sha"] for r in await repo.list_reviews(h.engine, "octo/repo", 7)] == [
        "sha1",
        "sha2",
    ]


async def test_review_of_an_outdated_commit_is_dropped_before_any_llm_cost(make_harness):
    h = make_harness([], head_shas=["newer"])  # PR has already moved on
    review = await h.review(make_job("older"))
    assert (review["status"], review["skip_reason"]) == ("skipped", "superseded")
    assert h.llm.calls == [] and h.github.posts == []


async def test_push_during_the_review_drops_the_stale_review_instead_of_posting_it(make_harness):
    # head check #1 (before the work) sees our commit; check #2 (before posting) sees a push
    h = make_harness([reply(c())], head_shas=["abc123", "newer"])
    review = await h.review()
    assert (review["status"], review["skip_reason"]) == ("skipped", "superseded")
    assert len(h.llm.calls) == 1 and h.github.posts == []
    assert review["input_tokens"] == 100  # the LLM cost is still recorded


# ---------- idempotency / crash recovery ----------


async def test_review_already_on_github_is_not_posted_or_paid_for_again(make_harness):
    existing = {
        "id": 777, "body": f"## AI review summary\n\n{marker_for('abc123')}",
        "commit_id": "abc123", "user": {"type": "Bot"},
    }  # fmt: skip
    h = make_harness([], reviews=[existing])
    review = await h.review()
    assert (review["status"], review["post_mode"], review["github_review_id"]) == (
        "completed",
        "already_posted",
        777,
    )
    assert h.llm.calls == [] and h.github.posts == []


@pytest.mark.parametrize(
    "fake",
    [
        {"body": marker_for("abc123"), "commit_id": "abc123", "user": {"type": "User"}},  # human
        {
            "body": marker_for("abc123"),
            "commit_id": "other",
            "user": {"type": "Bot"},
        },  # other commit
        {"body": "some other bot review", "commit_id": "abc123", "user": {"type": "Bot"}},
    ],
)
async def test_lookalike_reviews_do_not_block_ours(make_harness, fake):
    h = make_harness([reply(c())], reviews=[{"id": 1, **fake}])
    review = await h.review()
    assert review["status"] == "completed" and len(h.github.posts) == 1


# ---------- failures: transient errors are retried, permanent ones are not ----------


async def test_github_5xx_is_transient_so_a_retry_is_scheduled_and_the_retry_succeeds(make_harness):
    h = make_harness([reply(c()), reply(c())], post_statuses=[502, 200])
    review = await h.review()

    assert h.raised is None  # not a failure: a retry is scheduled
    assert (review["status"], review["attempts"]) == ("queued", 1)
    assert (
        review["error"] == "GitHub API returned HTTP 502 for POST /repos/octo/repo/pulls/7/reviews"
    )
    assert review["next_retry_at"] is not None
    assert [(delay, rid) for delay, rid, _ in h.retries] == [(30.0, review["id"])]
    assert await repo.get_comments(h.engine, review["id"]) == []  # nothing half-saved

    # the scheduled job runs: second attempt
    _, review_id, job = h.retries[0]
    await h.attempt(review_id, job)
    retried = await repo.get_review(h.engine, review_id)
    assert h.raised is None
    assert (retried["status"], retried["attempts"], retried["error"]) == ("completed", 2, None)
    assert retried["next_retry_at"] is None


async def test_github_404_is_permanent_so_no_retry_and_the_job_goes_to_the_failed_registry(
    make_harness,
):
    h = make_harness([reply(c())], post_statuses=[404])
    review = await h.review()

    assert isinstance(h.raised, httpx.HTTPStatusError)  # re-raised so RQ marks the job failed
    assert h.retries == []
    assert review["status"] == "failed"
    assert (
        review["error"] == "GitHub API returned HTTP 404 for POST /repos/octo/repo/pulls/7/reviews"
    )


async def test_github_422_falls_back_to_a_summary_with_the_findings_in_the_body(make_harness):
    h = make_harness(
        [reply(c(line=13, text="Password is stored in plain text"))], post_statuses=[422, 200]
    )
    review = await h.review()

    first, second = h.github.posts
    assert len(first["comments"]) == 1  # tried inline first
    assert second["comments"] == []  # then summary only
    assert "could not be attached inline" in second["body"]
    assert "Password is stored in plain text" in second["body"]
    assert (review["status"], review["post_mode"]) == ("completed", "summary_only")


async def test_server_error_inside_the_fallback_post_is_also_retried(make_harness):
    h = make_harness([reply(c())], post_statuses=[422, 500])
    review = await h.review()
    assert (review["status"], len(h.retries)) == ("queued", 1)
    assert "HTTP 500" in review["error"]


async def test_network_error_to_github_is_transient(make_harness):
    h = make_harness([reply(c())])
    h.service._github.create_review = _raise(httpx.ConnectError("dns boom"))  # type: ignore[method-assign]
    review = await h.review()
    assert (review["status"], len(h.retries)) == ("queued", 1)
    assert review["error"] == "network error talking to GitHub: ConnectError"


async def test_llm_timeout_on_every_chunk_is_transient(make_harness):
    h = make_harness([LLMError("LLM request timed out", retryable=True)])
    review = await h.review()
    assert (review["status"], len(h.retries)) == ("queued", 1)
    assert "timed out" in review["error"]
    assert h.github.posts == []


async def test_llm_429_with_retry_after_is_waited_out(make_harness):
    h = make_harness([LLMError("LLM API returned HTTP 429", retryable=True, retry_after=95.0)])
    await h.review()
    assert [delay for delay, _, _ in h.retries] == [95.0]  # longer than the 30s backoff


async def test_llm_auth_error_is_permanent(make_harness):
    h = make_harness([LLMError("LLM API returned HTTP 401", retryable=False)])
    review = await h.review()
    assert h.raised is not None and h.retries == []
    assert review["status"] == "failed" and "401" in review["error"]
    assert h.github.posts == []


async def test_model_that_keeps_returning_junk_is_permanent_and_its_tokens_are_recorded(
    make_harness,
):
    h = make_harness(["not json", "still not", "nope"])
    review = await h.review()
    assert h.retries == [] and h.raised is not None
    assert review["status"] == "failed" and "invalid output" in review["error"]
    assert (review["input_tokens"], review["output_tokens"]) == (300, 60)  # money was spent


async def test_unexpected_exception_is_a_bug_so_it_is_not_retried(make_harness):
    h = make_harness([ValueError("surprise")])  # FakeLLM raises it
    review = await h.review()
    assert isinstance(h.raised, ValueError) and h.retries == []
    assert review["status"] == "failed" and "ValueError: surprise" in review["error"]


async def test_one_failed_chunk_still_posts_the_rest_and_says_the_review_is_incomplete(
    make_harness,
):
    diff = d.added_file("a.py", 40) + d.added_file("b.py", 40)
    h = make_harness(
        [
            LLMError("boom", retryable=False),
            reply(c(file="b.py", line=5, text="Loop is off by one")),
        ],
        diff=diff,
        cfg=settings(chunk_token_budget=600),
    )
    review = await h.review()
    (posted,) = h.github.posts
    assert [x["path"] for x in posted["comments"]] == ["b.py"]
    assert "1 of 2 parts of this diff could not be reviewed" in posted["body"]
    assert review["status"] == "completed"


# ---------- nothing to say / nothing to review ----------


async def test_no_surviving_comments_means_nothing_is_posted_by_default(make_harness):
    h = make_harness([reply(c(confidence=0.2), c(line=14, confidence=0.1))])
    review = await h.review()
    assert h.github.posts == []
    assert (review["status"], review["post_mode"]) == ("completed", "none")
    rows = await repo.get_comments(h.engine, review["id"])
    assert [r["suppressed_reason"] for r in rows] == ["low_confidence", "low_confidence"]


async def test_post_empty_reviews_setting_posts_the_summary_anyway(make_harness):
    h = make_harness([reply()], cfg=settings(post_empty_reviews=True))
    review = await h.review()
    (posted,) = h.github.posts
    assert posted["comments"] == [] and "Posted **0 inline comments**" in posted["body"]
    assert review["post_mode"] == "inline"


async def test_max_comments_setting_limits_the_review(make_harness):
    many = [
        c(line=13 + i % 2, text=f"distinct finding number {i} xyz{i}", severity="medium")
        for i in range(1)
    ]
    many += [
        c(line=41, text="Totally unrelated thing", severity="critical"),
        c(line=44, text="Another unrelated matter", severity="high"),
    ]
    h = make_harness([reply(*many)], cfg=settings(max_comments_per_review=2))
    await h.review()
    (posted,) = h.github.posts
    assert len(posted["comments"]) == 2
    assert "1 over the comment limit" in posted["body"]


async def test_pr_with_only_ignored_files_is_skipped_without_calling_the_llm(make_harness):
    h = make_harness([], diff=d.added_file("package-lock.json", 5) + d.BINARY)
    review = await h.review()
    assert (review["status"], review["skip_reason"]) == ("skipped", "no_reviewable_files")
    assert h.llm.calls == [] and h.github.posts == []


async def test_diff_too_large_for_github_is_skipped_not_retried(make_harness):
    h = make_harness([])
    h.github.diff_status = 406
    review = await h.review()
    assert (review["status"], review["skip_reason"]) == ("skipped", "diff_too_large")
    assert await repo.claim_review(h.engine, make_job(delivery="d-2"), STALE) is None  # not retried


def _raise(exc: Exception):
    async def boom(*args, **kwargs):
        raise exc

    return boom
