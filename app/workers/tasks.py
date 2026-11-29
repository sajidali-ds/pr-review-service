import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import timedelta

import structlog
from redis.asyncio import Redis as AsyncRedis
from rq import get_current_job
from sqlalchemy.ext.asyncio import AsyncEngine

from app.clients.github_auth import GitHubAuth
from app.clients.github_client import GitHubClient, create_github_http
from app.clients.llm.factory import create_llm_client
from app.config import Settings, get_settings
from app.db import repositories as repo
from app.db.engine import create_engine
from app.schemas.github import ReviewJob
from app.services.failures import PermanentError, backoff_delay, classify, describe
from app.services.prompt_loader import load_prompts
from app.services.response_cache import RedisResponseCache
from app.services.review_service import ReviewService
from app.workers.queue import ReviewQueue, redis_options

logger = structlog.get_logger()

# (delay in seconds, review id, job) -> queue job id. ReviewQueue.enqueue_in in production.
RetryScheduler = Callable[[float, int, ReviewJob], str]


async def run_attempt(
    *,
    engine: AsyncEngine,
    service: ReviewService,
    schedule_retry: RetryScheduler,
    settings: Settings,
    review_id: int,
    job: ReviewJob,
    rq_job_id: str | None = None,
    jitter: bool = True,
) -> None:
    log = logger.bind(review_id=review_id, repo=job.repo_full_name, pr=job.pr_number)

    attempt = await repo.begin_attempt(
        engine, review_id, timedelta(minutes=settings.review_stale_minutes), rq_job_id
    )
    if attempt is None:
        # Not ours to run: already done, already running elsewhere, or deliberately failed.
        log.info("job_ignored", reason="review_not_runnable")
        return
    log = log.bind(attempt=attempt)

    try:
        await service.run(review_id, job)
        log.info("job_done")
        return
    except Exception as exc:
        failure = classify(exc)
        error = describe(exc)
        metrics, version = service.metrics, service.prompt_version
        metrics.review_failures.labels(
            version, "transient" if failure.transient else "permanent"
        ).inc()

        if failure.transient and attempt < settings.max_job_attempts:
            delay = backoff_delay(
                attempt,
                failure.retry_after,
                base=settings.retry_base_seconds,
                cap=settings.retry_max_seconds,
                jitter=jitter,
            )
            try:
                await repo.schedule_retry(
                    engine, review_id, error=error, delay=timedelta(seconds=delay)
                )
                schedule_retry(delay, review_id, job)
            except Exception as schedule_exc:
                # Could not even schedule the retry (Redis down?): give up loudly.
                await repo.finish_review(
                    engine, review_id, status="failed", error=f"{error}; retry not scheduled"
                )
                metrics.reviews.labels(version, "failed").inc()
                log.error("retry_not_scheduled", exc_info=True)
                raise schedule_exc from exc
            log.warning(
                "retry_scheduled",
                delay_seconds=round(delay, 1),
                error=error,
                retry_after=failure.retry_after,
            )
            return

        fields = exc.fields if isinstance(exc, PermanentError) else {}
        row = exc.metrics if isinstance(exc, PermanentError) else None
        await repo.finish_review(
            engine, review_id, status="failed", error=error, metrics=row, **fields
        )
        metrics.reviews.labels(version, "failed").inc()
        log.error(
            "job_failed",
            permanent=not failure.transient,
            attempts_used=attempt,
            error=error,
        )
        raise  # RQ records the traceback and moves the job to the failed registry


# ---------- production wiring (a real RQ worker calls process_review) ----------


@dataclass
class WorkerContext:
    engine: AsyncEngine
    service: ReviewService


@asynccontextmanager
async def build_context(settings: Settings) -> AsyncIterator[WorkerContext]:
    """Everything a job needs. Built per job: each job runs in its own event loop
    (asyncio.run), and async connections must not outlive the loop that created them."""
    http = create_github_http(settings.github_api_url, settings.github_timeout_seconds)
    engine = create_engine(
        settings.database_url,
        connect_timeout=settings.db_connect_timeout_seconds,
        statement_timeout=settings.db_statement_timeout_seconds,
    )
    redis = (
        AsyncRedis.from_url(settings.redis_url, **redis_options(settings))
        if settings.response_cache_enabled
        else None
    )
    llm = None
    try:
        llm = create_llm_client(settings)
        auth = GitHubAuth(settings.github_app_id, settings.load_github_private_key(), http)
        service = ReviewService(
            engine,
            GitHubClient(http, auth),
            llm,
            load_prompts(settings.prompt_version),
            settings,
            cache=RedisResponseCache(redis) if redis else None,
        )
        yield WorkerContext(engine, service)
    finally:
        await http.aclose()
        await engine.dispose()
        if redis:
            await redis.aclose()
        if llm is not None and hasattr(llm, "aclose"):
            await llm.aclose()


def process_review(review_id: int, job: dict) -> None:
    """The function RQ runs (see queue.TASK). Sync, because RQ workers are sync; the async
    pipeline runs inside asyncio.run()."""
    settings = get_settings()
    rq_job = get_current_job()
    asyncio.run(
        _process(
            settings,
            review_id,
            ReviewJob.model_validate(job),
            rq_job_id=rq_job.id if rq_job else None,
            queue=ReviewQueue(rq_job.connection, settings) if rq_job else None,
        )
    )


async def _process(
    settings: Settings,
    review_id: int,
    job: ReviewJob,
    *,
    rq_job_id: str | None,
    queue: ReviewQueue | None,
) -> None:
    entered = False
    try:
        async with build_context(settings) as ctx:
            entered = True
            await run_attempt(
                engine=ctx.engine,
                service=ctx.service,
                schedule_retry=queue.enqueue_in if queue else _no_queue,
                settings=settings,
                review_id=review_id,
                job=job,
                rq_job_id=rq_job_id,
            )
    except Exception as exc:
        if not entered:
            # Setup failed (bad config, database down...) before run_attempt could track
            # state. Without this the row would stay 'queued' while the RQ job sits failed.
            await _record_setup_failure(settings, review_id, exc)
        raise


async def _record_setup_failure(settings: Settings, review_id: int, exc: Exception) -> None:
    engine = create_engine(
        settings.database_url,
        connect_timeout=settings.db_connect_timeout_seconds,
        statement_timeout=settings.db_statement_timeout_seconds,
    )
    try:
        await repo.fail_if_queued(engine, review_id, f"worker setup failed: {describe(exc)}")
    except Exception:
        logger.error("setup_failure_not_recorded", review_id=review_id, exc_info=True)
    finally:
        await engine.dispose()


def _no_queue(delay: float, review_id: int, job: ReviewJob) -> str:
    raise RuntimeError("cannot schedule a retry outside an RQ worker")
