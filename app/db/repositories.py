from datetime import timedelta
from typing import Any

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncEngine

from app.db.tables import review_comments, review_metrics, reviews, tool_calls
from app.schemas.github import ReviewJob


async def claim_review(engine: AsyncEngine, job: ReviewJob, stale_after: timedelta) -> int | None:
    """Try to take ownership of reviewing (repo, PR, head SHA). Returns the review id if
    this caller won, or None if someone else already has it.

    One atomic statement, so two simultaneous deliveries cannot both win:
      - no row yet            -> INSERT it            -> we own it
      - row exists, 'failed'  -> reset to 'queued'    -> we own the retry
      - row exists, stuck in queued/running for longer than `stale_after`
                              -> reset to 'queued'    -> the previous worker died
      - anything else (running, completed, skipped) -> the WHERE is false, nothing
        changes, RETURNING gives no row -> duplicate, do nothing.
    """
    stmt = pg_insert(reviews).values(
        repo_full_name=job.repo_full_name,
        pr_number=job.pr_number,
        head_sha=job.head_sha.lower(),
        installation_id=job.installation_id,
        delivery_id=job.delivery_id,
    )
    stmt = stmt.on_conflict_do_update(
        constraint="uq_reviews_repo_pr_sha",
        set_={
            "status": "queued",
            "error": None,
            "next_retry_at": None,
            "skip_reason": None,
            "delivery_id": stmt.excluded.delivery_id,
            "updated_at": sa.func.now(),
        },
        where=sa.or_(
            reviews.c.status == "failed",
            sa.and_(
                reviews.c.status.in_(["queued", "running"]),
                reviews.c.updated_at < sa.func.now() - stale_after,
                # a review waiting for its scheduled retry is not abandoned
                sa.or_(reviews.c.next_retry_at.is_(None), reviews.c.next_retry_at < sa.func.now()),
            ),
        ),
    ).returning(reviews.c.id)

    async with engine.begin() as conn:
        return (await conn.execute(stmt)).scalar_one_or_none()


async def begin_attempt(
    engine: AsyncEngine, review_id: int, stale_after: timedelta, rq_job_id: str | None = None
) -> int | None:
    """The worker's gate: may THIS job run the review right now? Returns the attempt number
    (1 for the first run) or None if it must do nothing.

    A queue delivers at-least-once, so the same job can arrive twice (a retry race, an admin
    re-enqueue, a crashed worker's job handed to another worker). This single atomic UPDATE
    lets exactly one of them proceed:
      - 'queued'                          -> run it
      - 'running' but silent for too long -> the previous worker died, take over
      - 'running' (fresh), 'completed', 'skipped', 'failed' -> not ours, do nothing
    A 'failed' review only runs again after someone re-queues it on purpose
    (a webhook redelivery or the admin endpoint).
    """
    values: dict[str, Any] = {
        "status": "running",
        "attempts": reviews.c.attempts + 1,
        "next_retry_at": None,
        "updated_at": sa.func.now(),
    }
    if rq_job_id is not None:
        values["rq_job_id"] = rq_job_id
    stmt = (
        sa.update(reviews)
        .where(
            reviews.c.id == review_id,
            sa.or_(
                reviews.c.status == "queued",
                sa.and_(
                    reviews.c.status == "running",
                    reviews.c.updated_at < sa.func.now() - stale_after,
                ),
            ),
        )
        .values(**values)
        .returning(reviews.c.attempts)
    )
    async with engine.begin() as conn:
        return (await conn.execute(stmt)).scalar_one_or_none()


async def schedule_retry(
    engine: AsyncEngine, review_id: int, *, error: str, delay: timedelta
) -> None:
    """A transient error happened: park the review as 'queued' until `delay` has passed."""
    async with engine.begin() as conn:
        await conn.execute(
            sa.update(reviews)
            .where(reviews.c.id == review_id, reviews.c.status == "running")
            .values(
                status="queued",
                error=error,
                next_retry_at=sa.func.now() + delay,
                updated_at=sa.func.now(),
            )
        )


async def fail_if_queued(engine: AsyncEngine, review_id: int, error: str) -> None:
    """Record a failure that happened before the job could even start (bad config, database
    unreachable at startup). Only touches a review that is still 'queued'."""
    async with engine.begin() as conn:
        await conn.execute(
            sa.update(reviews)
            .where(reviews.c.id == review_id, reviews.c.status == "queued")
            .values(status="failed", error=error, updated_at=sa.func.now())
        )


async def reset_for_requeue(engine: AsyncEngine, review_id: int) -> bool:
    """Admin action: put a failed (or presumed-crashed 'running') review back to 'queued' so
    a re-enqueued job is allowed to run. Completed or skipped reviews are left alone."""
    async with engine.begin() as conn:
        result = await conn.execute(
            sa.update(reviews)
            .where(
                reviews.c.id == review_id,
                # 'queued' is included: a job can fail before it ever reaches the database
                # gate, leaving the row untouched; re-queueing it must still be allowed.
                reviews.c.status.in_(["queued", "failed", "running"]),
            )
            .values(status="queued", error=None, next_retry_at=None, updated_at=sa.func.now())
            .returning(reviews.c.id)
        )
        return result.scalar_one_or_none() is not None


async def finish_review(
    engine: AsyncEngine,
    review_id: int,
    *,
    status: str,
    comments: list[dict[str, Any]] | None = None,
    tool_call_rows: list[dict[str, Any]] | None = None,
    metrics: dict[str, Any] | None = None,
    **fields: Any,
) -> None:
    """Move a review to a final status and store its comments (and metrics row), in ONE
    transaction, so a review is never 'completed' without its comments (or the other way
    round). A re-run of the same review replaces its metrics row."""
    async with engine.begin() as conn:
        if metrics:
            stmt = pg_insert(review_metrics).values(review_id=review_id, **metrics)
            await conn.execute(
                stmt.on_conflict_do_update(index_elements=["review_id"], set_=metrics)
            )
        if comments:
            await conn.execute(
                sa.insert(review_comments), [{**row, "review_id": review_id} for row in comments]
            )
        if tool_call_rows:
            await conn.execute(
                sa.insert(tool_calls), [{**row, "review_id": review_id} for row in tool_call_rows]
            )
        await conn.execute(
            sa.update(reviews)
            .where(reviews.c.id == review_id)
            .values(
                **{
                    "error": None,  # a final state forgets the last attempt's error...
                    "next_retry_at": None,
                    "status": status,
                    "updated_at": sa.func.now(),
                    "completed_at": sa.func.now() if status in ("completed", "skipped") else None,
                    **fields,  # ...unless the caller passes one (status 'failed')
                }
            )
        )


async def get_review(engine: AsyncEngine, review_id: int) -> dict[str, Any] | None:
    async with engine.connect() as conn:
        row = (await conn.execute(sa.select(reviews).where(reviews.c.id == review_id))).first()
    return dict(row._mapping) if row else None


async def list_reviews(engine: AsyncEngine, repo: str, pr_number: int) -> list[dict[str, Any]]:
    async with engine.connect() as conn:
        rows = await conn.execute(
            sa.select(reviews)
            .where(reviews.c.repo_full_name == repo, reviews.c.pr_number == pr_number)
            .order_by(reviews.c.id)
        )
    return [dict(r._mapping) for r in rows]


async def get_comments(engine: AsyncEngine, review_id: int) -> list[dict[str, Any]]:
    async with engine.connect() as conn:
        rows = await conn.execute(
            sa.select(review_comments)
            .where(review_comments.c.review_id == review_id)
            .order_by(review_comments.c.id)
        )
    return [dict(r._mapping) for r in rows]


async def get_tool_calls(engine: AsyncEngine, review_id: int) -> list[dict[str, Any]]:
    async with engine.connect() as conn:
        rows = await conn.execute(
            sa.select(tool_calls)
            .where(tool_calls.c.review_id == review_id)
            .order_by(tool_calls.c.id)
        )
    return [dict(r._mapping) for r in rows]


async def get_review_metrics(engine: AsyncEngine, review_id: int) -> dict[str, Any] | None:
    async with engine.connect() as conn:
        row = (
            await conn.execute(
                sa.select(review_metrics).where(review_metrics.c.review_id == review_id)
            )
        ).first()
    return dict(row._mapping) if row else None


async def stats_by_prompt_version(engine: AsyncEngine, days: int) -> list[dict[str, Any]]:
    """Cost and latency per prompt version over the last `days` days, from review_metrics."""
    m = review_metrics

    def where(condition):
        return sa.func.count().filter(condition)

    stmt = (
        sa.select(
            m.c.prompt_version,
            sa.func.array_agg(sa.distinct(m.c.model)).label("models"),
            sa.func.count().label("reviews"),
            where(m.c.outcome == "completed").label("completed"),
            where(m.c.outcome == "skipped").label("skipped"),
            where(m.c.outcome == "failed").label("failed"),
            sa.func.sum(m.c.input_tokens).label("input_tokens"),
            sa.func.sum(m.c.output_tokens).label("output_tokens"),
            sa.func.sum(m.c.cost_usd).label("cost_usd"),
            sa.func.avg(m.c.cost_usd).label("avg_cost_usd"),
            where(m.c.cost_usd.is_(None)).label("unpriced_reviews"),
            sa.func.avg(m.c.duration_ms).label("avg_duration_ms"),
            sa.func.percentile_cont(0.5).within_group(m.c.duration_ms).label("p50_duration_ms"),
            sa.func.percentile_cont(0.95).within_group(m.c.duration_ms).label("p95_duration_ms"),
            sa.func.avg(m.c.llm_latency_ms).label("avg_llm_latency_ms"),
            sa.func.avg(m.c.steps).label("avg_steps"),
            sa.func.avg(m.c.comments_posted).label("avg_comments_posted"),
            sa.func.sum(m.c.cache_hits).label("cache_hits"),
            sa.func.sum(m.c.cache_misses).label("cache_misses"),
        )
        .where(m.c.created_at >= sa.func.now() - timedelta(days=days))
        .group_by(m.c.prompt_version)
        .order_by(m.c.prompt_version)
    )
    async with engine.connect() as conn:
        return [dict(r._mapping) for r in await conn.execute(stmt)]
