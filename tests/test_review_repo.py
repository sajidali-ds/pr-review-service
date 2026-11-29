import asyncio
from datetime import timedelta

import pytest
import sqlalchemy as sa
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy.exc import IntegrityError

from app.db import repositories as repo
from app.db.tables import metadata
from app.schemas.github import ReviewJob

STALE = timedelta(minutes=15)


def job(sha="abc123", pr=7, repo_name="octo/repo", delivery="d-1") -> ReviewJob:
    return ReviewJob(
        delivery_id=delivery,
        repo_full_name=repo_name,
        pr_number=pr,
        head_sha=sha,
        installation_id=999,
    )


async def age(engine, review_id: int, minutes: int) -> None:
    async with engine.begin() as conn:
        await conn.execute(
            sa.text(
                "UPDATE reviews SET updated_at = now() - make_interval(mins => :m) WHERE id = :i"
            ),
            {"m": minutes, "i": review_id},
        )


async def test_first_claim_wins_and_creates_a_queued_row(engine):
    review_id = await repo.claim_review(engine, job(sha="ABC123"), STALE)
    row = await repo.get_review(engine, review_id)
    assert (row["status"], row["attempts"], row["head_sha"]) == ("queued", 0, "abc123")
    assert (row["repo_full_name"], row["pr_number"], row["delivery_id"]) == ("octo/repo", 7, "d-1")


async def test_second_claim_for_the_same_key_loses(engine):
    assert await repo.claim_review(engine, job(), STALE) is not None
    assert await repo.claim_review(engine, job(delivery="d-2"), STALE) is None
    assert len(await repo.list_reviews(engine, "octo/repo", 7)) == 1


async def test_simultaneous_claims_have_exactly_one_winner(engine):
    results = await asyncio.gather(
        *[repo.claim_review(engine, job(delivery=f"d-{i}"), STALE) for i in range(12)]
    )
    winners = [r for r in results if r is not None]
    assert len(winners) == 1
    assert len(await repo.list_reviews(engine, "octo/repo", 7)) == 1


async def test_different_sha_or_pr_or_repo_are_separate_keys(engine):
    ids = [
        await repo.claim_review(engine, job(sha="aaa"), STALE),
        await repo.claim_review(engine, job(sha="bbb"), STALE),
        await repo.claim_review(engine, job(pr=8), STALE),
        await repo.claim_review(engine, job(repo_name="octo/other"), STALE),
    ]
    assert all(i is not None for i in ids) and len(set(ids)) == 4


async def test_failed_review_can_be_reclaimed_and_error_is_cleared(engine):
    review_id = await repo.claim_review(engine, job(), STALE)
    await repo.finish_review(engine, review_id, status="failed", error="boom")

    again = await repo.claim_review(engine, job(delivery="d-2"), STALE)
    assert again == review_id  # same row, not a new one
    row = await repo.get_review(engine, review_id)
    assert (row["status"], row["attempts"], row["error"], row["delivery_id"]) == (
        "queued",
        0,  # attempts counts worker runs, not deliveries
        None,
        "d-2",
    )


@pytest.mark.parametrize("final", ["completed", "skipped"])
async def test_completed_or_skipped_review_is_never_reclaimed(engine, final):
    review_id = await repo.claim_review(engine, job(), STALE)
    await repo.finish_review(engine, review_id, status=final)
    await age(engine, review_id, minutes=600)  # even if very old
    assert await repo.claim_review(engine, job(), STALE) is None


@pytest.mark.parametrize("status", ["queued", "running"])
async def test_fresh_in_progress_review_is_not_reclaimed(engine, status):
    review_id = await repo.claim_review(engine, job(), STALE)
    if status == "running":
        await repo.begin_attempt(engine, review_id, STALE)
    assert await repo.claim_review(engine, job(), STALE) is None


@pytest.mark.parametrize("status", ["queued", "running"])
async def test_stale_in_progress_review_is_reclaimed(engine, status):
    review_id = await repo.claim_review(engine, job(), STALE)
    if status == "running":
        await repo.begin_attempt(engine, review_id, STALE)
    await age(engine, review_id, minutes=30)  # the worker must have died
    assert await repo.claim_review(engine, job(), STALE) == review_id


async def test_finish_review_stores_comments_and_completion_together(engine):
    review_id = await repo.claim_review(engine, job(), STALE)
    comment = {
        "file_path": "app/auth.py",
        "line": 13,
        "original_line": None,
        "severity": "high",
        "category": "security",
        "body": "x",
        "confidence": 0.9,
        "posted": True,
        "suppressed_reason": None,
    }
    await repo.finish_review(
        engine,
        review_id,
        status="completed",
        comments=[comment],
        post_mode="inline",
        input_tokens=5,
    )
    row = await repo.get_review(engine, review_id)
    assert (row["status"], row["post_mode"], row["input_tokens"]) == ("completed", "inline", 5)
    assert row["completed_at"] is not None
    (stored,) = await repo.get_comments(engine, review_id)
    assert (stored["file_path"], stored["side"], stored["posted"]) == ("app/auth.py", "RIGHT", True)


async def test_failed_status_has_no_completion_time(engine):
    review_id = await repo.claim_review(engine, job(), STALE)
    await repo.finish_review(engine, review_id, status="failed", error="boom")
    assert (await repo.get_review(engine, review_id))["completed_at"] is None


async def test_database_rejects_an_invalid_status(engine):
    review_id = await repo.claim_review(engine, job(), STALE)
    with pytest.raises(IntegrityError):
        await repo.finish_review(engine, review_id, status="exploded")


async def test_database_enforces_the_unique_key_even_without_our_code(engine):
    await repo.claim_review(engine, job(), STALE)
    with pytest.raises(IntegrityError):
        async with engine.begin() as conn:
            await conn.execute(
                sa.text(
                    "INSERT INTO reviews (repo_full_name, pr_number, head_sha, installation_id) "
                    "VALUES ('octo/repo', 7, 'abc123', 999)"
                )
            )


async def test_migration_matches_the_table_definitions(engine):
    """If someone edits tables.py but forgets the migration (or vice versa), this fails."""

    def diff(sync_conn):
        return compare_metadata(MigrationContext.configure(sync_conn), metadata)

    async with engine.connect() as conn:
        assert await conn.run_sync(diff) == []


# ---------- the worker's gate: begin_attempt ----------


async def claimed(engine) -> int:
    return await repo.claim_review(engine, job(), STALE)


async def test_begin_attempt_runs_a_queued_review_and_counts_the_attempt(engine):
    review_id = await claimed(engine)
    assert await repo.begin_attempt(engine, review_id, STALE, rq_job_id="rq-1") == 1
    row = await repo.get_review(engine, review_id)
    assert (row["status"], row["attempts"], row["rq_job_id"]) == ("running", 1, "rq-1")


async def test_two_workers_cannot_run_the_same_review(engine):
    review_id = await claimed(engine)
    results = await asyncio.gather(
        *[repo.begin_attempt(engine, review_id, STALE) for _ in range(10)]
    )
    assert sorted(r for r in results if r is not None) == [1]  # exactly one got through


@pytest.mark.parametrize("final", ["completed", "skipped", "failed"])
async def test_begin_attempt_refuses_finished_or_failed_reviews(engine, final):
    review_id = await claimed(engine)
    await repo.finish_review(
        engine, review_id, status=final, **({"error": "x"} if final == "failed" else {})
    )
    assert await repo.begin_attempt(engine, review_id, STALE) is None


async def test_begin_attempt_refuses_a_review_that_is_running_right_now(engine):
    review_id = await claimed(engine)
    await repo.begin_attempt(engine, review_id, STALE)
    assert await repo.begin_attempt(engine, review_id, STALE) is None


async def test_begin_attempt_takes_over_a_review_whose_worker_went_silent(engine):
    review_id = await claimed(engine)
    await repo.begin_attempt(engine, review_id, STALE)
    await age(engine, review_id, minutes=30)
    assert await repo.begin_attempt(engine, review_id, STALE) == 2


async def test_schedule_retry_parks_the_review_as_queued_with_a_retry_time(engine):
    review_id = await claimed(engine)
    await repo.begin_attempt(engine, review_id, STALE)
    await repo.schedule_retry(engine, review_id, error="HTTP 502", delay=timedelta(minutes=2))
    row = await repo.get_review(engine, review_id)
    assert (row["status"], row["error"], row["attempts"]) == ("queued", "HTTP 502", 1)
    assert row["next_retry_at"] is not None
    assert await repo.begin_attempt(engine, review_id, STALE) == 2  # the retry job may run


async def test_a_review_waiting_for_its_retry_is_not_taken_for_abandoned(engine):
    review_id = await claimed(engine)
    await repo.begin_attempt(engine, review_id, STALE)
    await repo.schedule_retry(engine, review_id, error="429", delay=timedelta(hours=1))
    await age(engine, review_id, minutes=30)  # silent for longer than STALE...
    # ...but a retry is scheduled for later, so a redelivered webhook must not duplicate it
    assert await repo.claim_review(engine, job(delivery="d-2"), STALE) is None


async def test_final_state_clears_the_previous_attempts_error_and_retry_time(engine):
    review_id = await claimed(engine)
    await repo.begin_attempt(engine, review_id, STALE)
    await repo.schedule_retry(engine, review_id, error="HTTP 502", delay=timedelta(minutes=1))
    await repo.begin_attempt(engine, review_id, STALE)
    await repo.finish_review(engine, review_id, status="completed")
    row = await repo.get_review(engine, review_id)
    assert (row["status"], row["error"], row["next_retry_at"]) == ("completed", None, None)


async def test_reset_for_requeue_only_touches_failed_or_running_reviews(engine):
    failed = await claimed(engine)
    await repo.finish_review(engine, failed, status="failed", error="boom")
    assert await repo.reset_for_requeue(engine, failed) is True
    row = await repo.get_review(engine, failed)
    assert (row["status"], row["error"]) == ("queued", None)

    done = await repo.claim_review(engine, job(sha="other"), STALE)
    await repo.finish_review(engine, done, status="completed")
    assert await repo.reset_for_requeue(engine, done) is False
    assert (await repo.get_review(engine, done))["status"] == "completed"


async def test_reset_for_requeue_accepts_a_review_that_never_left_queued(engine):
    review_id = await claimed(engine)  # e.g. the job failed before reaching the gate
    assert await repo.reset_for_requeue(engine, review_id) is True


async def test_fail_if_queued_only_touches_queued_reviews(engine):
    queued = await claimed(engine)
    await repo.fail_if_queued(engine, queued, "worker setup failed: boom")
    row = await repo.get_review(engine, queued)
    assert (row["status"], row["error"]) == ("failed", "worker setup failed: boom")

    done = await repo.claim_review(engine, job(sha="other"), STALE)
    await repo.finish_review(engine, done, status="completed")
    await repo.fail_if_queued(engine, done, "late failure")
    assert (await repo.get_review(engine, done))["status"] == "completed"
