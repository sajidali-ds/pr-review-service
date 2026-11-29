"""The job runner's policy: when to retry, when to give up, and how a crashed or duplicated
job is kept safe. Uses the real Postgres and the real run_attempt()."""

import asyncio
import time

import httpx
import pytest

from app.clients.llm.base import LLMError
from app.db import repositories as repo
from tests.harness import STALE, c, make_job, reply, settings


class SimulatedCrash(BaseException):
    """Stands in for kill -9: a BaseException is not caught by `except Exception`, so nothing
    gets a chance to record a failure, just like a process that is killed."""


async def age(engine, review_id: int, minutes: int) -> None:
    import sqlalchemy as sa

    async with engine.begin() as conn:
        await conn.execute(
            sa.text(
                "UPDATE reviews SET updated_at = now() - make_interval(mins => :m) WHERE id = :i"
            ),
            {"m": minutes, "i": review_id},
        )


# ---------- success ----------


async def test_a_clean_run_takes_one_attempt_and_schedules_nothing(make_harness):
    h = make_harness([reply(c())])
    review = await h.review()
    assert (review["status"], review["attempts"]) == ("completed", 1)
    assert h.raised is None and h.retries == []


async def test_the_queue_job_id_is_recorded_on_the_review(make_harness):
    h = make_harness([reply(c())])
    job = make_job()
    review_id = await repo.claim_review(h.engine, job, STALE)
    await h.attempt(review_id, job, rq_job_id="rq-123")
    assert (await repo.get_review(h.engine, review_id))["rq_job_id"] == "rq-123"


# ---------- retries with exponential backoff ----------


async def test_backoff_doubles_between_attempts_and_the_last_attempt_fails_for_good(make_harness):
    h = make_harness([reply(c())] * 5, post_statuses=[503])  # GitHub is down the whole time
    job = make_job()
    review_id = await repo.claim_review(h.engine, job, STALE)

    for attempt in range(1, 5):
        await h.attempt(review_id, job)
        row = await repo.get_review(h.engine, review_id)
        assert (row["status"], row["attempts"], h.raised) == ("queued", attempt, None)
    assert [delay for delay, _, _ in h.retries] == [30, 60, 120, 240]

    await h.attempt(review_id, job)  # attempt 5 of 5: out of retries
    row = await repo.get_review(h.engine, review_id)
    assert (row["status"], row["attempts"]) == ("failed", 5)
    assert isinstance(h.raised, httpx.HTTPStatusError)  # -> RQ's failed registry
    assert len(h.retries) == 4  # no sixth retry was scheduled


async def test_max_attempts_is_configurable(make_harness):
    h = make_harness([reply(c())] * 2, post_statuses=[500], cfg=settings(max_job_attempts=2))
    job = make_job()
    review_id = await repo.claim_review(h.engine, job, STALE)
    await h.attempt(review_id, job)
    assert h.raised is None and len(h.retries) == 1
    await h.attempt(review_id, job)
    assert (
        h.raised is not None and (await repo.get_review(h.engine, review_id))["status"] == "failed"
    )


async def test_a_retry_after_hint_from_github_is_respected(make_harness):
    h = make_harness([reply(c())], post_statuses=[429], error_headers={"Retry-After": "120"})
    await h.review()
    assert [delay for delay, _, _ in h.retries] == [120.0]


async def test_a_github_rate_limit_reset_time_is_respected(make_harness):
    reset = str(int(time.time()) + 300)
    h = make_harness(
        [reply(c())],
        post_statuses=[403],
        error_headers={"x-ratelimit-remaining": "0", "x-ratelimit-reset": reset},
    )
    await h.review()
    ((delay, _, _),) = h.retries
    assert 295 <= delay <= 302  # waited until the limit resets, not just the 30s default


async def test_a_plain_403_is_a_permission_problem_and_is_not_retried(make_harness):
    h = make_harness([reply(c())], post_statuses=[403])
    review = await h.review()
    assert h.retries == [] and h.raised is not None and review["status"] == "failed"


async def test_the_retry_wait_is_capped(make_harness):
    h = make_harness(
        [reply(c())],
        post_statuses=[429],
        error_headers={"Retry-After": "99999"},
        cfg=settings(retry_max_seconds=600),
    )
    await h.review()
    assert [delay for delay, _, _ in h.retries] == [600.0]


async def test_a_retry_can_succeed_after_the_wait(make_harness):
    h = make_harness([LLMError("LLM request timed out", retryable=True), reply(c())])
    job = make_job()
    review_id = await repo.claim_review(h.engine, job, STALE)
    await h.attempt(review_id, job)  # LLM times out
    await h.attempt(review_id, job)  # the retry
    row = await repo.get_review(h.engine, review_id)
    assert (row["status"], row["attempts"], row["error"]) == ("completed", 2, None)
    assert len(h.github.posts) == 1


async def test_if_the_retry_cannot_be_scheduled_the_review_fails_loudly(make_harness):
    h = make_harness([reply(c())], post_statuses=[502])

    def broken_scheduler(delay, review_id, job):
        raise ConnectionError("redis is down")

    h._schedule = broken_scheduler  # type: ignore[method-assign]
    review = await h.review()
    assert isinstance(h.raised, ConnectionError)
    assert review["status"] == "failed" and "retry not scheduled" in review["error"]


# ---------- duplicates: the queue delivers at least once ----------


async def test_the_same_job_delivered_again_after_success_does_nothing(make_harness):
    h = make_harness([reply(c())])
    job = make_job()
    review_id = await repo.claim_review(h.engine, job, STALE)
    await h.attempt(review_id, job)
    await h.attempt(review_id, job)  # duplicate delivery of the same job

    assert len(h.llm.calls) == 1 and len(h.github.posts) == 1
    assert (await repo.get_review(h.engine, review_id))["attempts"] == 1


async def test_two_workers_picking_up_the_same_job_at_once_run_it_once(make_harness):
    h = make_harness([reply(c())])
    job = make_job()
    review_id = await repo.claim_review(h.engine, job, STALE)
    await asyncio.gather(h.attempt(review_id, job), h.attempt(review_id, job))
    assert len(h.llm.calls) == 1 and len(h.github.posts) == 1


async def test_a_job_for_a_failed_review_does_nothing_until_it_is_requeued_on_purpose(make_harness):
    h = make_harness([reply(c()), reply(c())], post_statuses=[404])
    job = make_job()
    review_id = await repo.claim_review(h.engine, job, STALE)
    await h.attempt(review_id, job)
    assert (await repo.get_review(h.engine, review_id))["status"] == "failed"

    await h.attempt(review_id, job)  # a stray duplicate job: must not burn LLM money again
    assert len(h.llm.calls) == 1

    h.github.post_statuses[:] = [200]  # GitHub is fine now; an admin re-queues it
    assert await repo.reset_for_requeue(h.engine, review_id)
    await h.attempt(review_id, job)
    assert (await repo.get_review(h.engine, review_id))["status"] == "completed"


# ---------- a worker crashes mid-job ----------


async def test_crash_before_posting_the_rerun_posts_exactly_once(make_harness):
    h = make_harness([reply(c())])
    job = make_job()
    review_id = await repo.claim_review(h.engine, job, STALE)
    await repo.begin_attempt(h.engine, review_id, STALE)  # a worker started... and was killed

    await h.attempt(review_id, job)  # re-delivered right away: the worker may still be alive
    assert h.github.posts == []  # so it waits instead of racing it

    await age(h.engine, review_id, minutes=30)  # silent far too long: it is dead
    await h.attempt(review_id, job)
    row = await repo.get_review(h.engine, review_id)
    assert (row["status"], row["attempts"]) == ("completed", 2)
    assert len(h.github.posts) == 1


async def test_crash_after_github_accepted_the_review_the_rerun_does_not_post_again(
    make_harness, monkeypatch
):
    h = make_harness([reply(c())])
    job = make_job()
    review_id = await repo.claim_review(h.engine, job, STALE)

    real_finish = repo.finish_review

    async def die_while_saving(engine, rid, *, status, **fields):
        if status == "completed":
            raise SimulatedCrash()  # GitHub already has the review; we never recorded it
        return await real_finish(engine, rid, status=status, **fields)

    monkeypatch.setattr(repo, "finish_review", die_while_saving)
    with pytest.raises(SimulatedCrash):
        await h.attempt(review_id, job)
    monkeypatch.setattr(repo, "finish_review", real_finish)

    row = await repo.get_review(h.engine, review_id)
    assert row["status"] == "running" and len(h.github.posts) == 1  # the dangerous state

    await age(h.engine, review_id, minutes=30)
    await h.attempt(review_id, job)  # the re-run

    row = await repo.get_review(h.engine, review_id)
    assert (row["status"], row["post_mode"], row["github_review_id"]) == (
        "completed",
        "already_posted",
        555,
    )
    assert len(h.github.posts) == 1  # still exactly one review on the PR
    assert len(h.llm.calls) == 1  # and no second LLM bill
