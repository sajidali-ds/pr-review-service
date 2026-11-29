import hmac
from decimal import Decimal
from typing import Annotated, Any

import structlog
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool

from app.config import Settings, get_settings
from app.db import repositories as repo
from app.services.prompt_loader import available_versions

logger = structlog.get_logger()


def require_admin(
    settings: Annotated[Settings, Depends(get_settings)],
    x_admin_token: Annotated[str | None, Header()] = None,
) -> None:
    if settings.admin_token is None:
        raise HTTPException(status_code=404)  # not configured: the endpoint does not exist
    expected = settings.admin_token.get_secret_value().encode()
    # constant-time compare, same reason as the webhook signature check
    if not x_admin_token or not hmac.compare_digest(x_admin_token.encode(), expected):
        raise HTTPException(status_code=401, detail="invalid admin token")


router = APIRouter(prefix="/admin", dependencies=[Depends(require_admin)])


@router.get("/failed")
async def list_failed(request: Request) -> dict:
    """Jobs in RQ's failed registry (permanent errors, or retries used up), newest data
    first, each joined with what Postgres says about its review."""
    infos = await run_in_threadpool(request.app.state.review_queue.failed_jobs)
    jobs = []
    for info in infos:
        review = (
            await repo.get_review(request.app.state.engine, info.review_id)
            if info.review_id
            else None
        )
        jobs.append(
            info.model_dump(mode="json")
            | {
                "review_status": review["status"] if review else None,
                "attempts": review["attempts"] if review else None,
            }
        )
    return {"count": len(jobs), "jobs": jobs}


@router.post("/failed/{job_id}/requeue")
async def requeue_failed(job_id: str, request: Request) -> dict:
    queue = request.app.state.review_queue
    info = await run_in_threadpool(queue.get_failed, job_id)
    if info is None or info.review_id is None:
        raise HTTPException(status_code=404, detail="no such failed job")

    # Database first: the re-queued job is only allowed to run if the review is 'queued'.
    # (If we re-queued first, a fast worker could start it while the row still said 'failed'
    # and the job would silently do nothing.)
    if not await repo.reset_for_requeue(request.app.state.engine, info.review_id):
        raise HTTPException(status_code=409, detail="review is already completed or skipped")
    await run_in_threadpool(queue.requeue, job_id)
    logger.info("admin_requeued", job_id=job_id, review_id=info.review_id)
    return {"status": "requeued", "job_id": job_id, "review_id": info.review_id}


def _num(value: Any, digits: int = 1) -> float | None:
    if value is None:
        return None
    return round(float(value), digits)


def _version_stats(row: dict[str, Any]) -> dict[str, Any]:
    lookups = (row["cache_hits"] or 0) + (row["cache_misses"] or 0)
    return {
        "prompt_version": row["prompt_version"],
        "models": sorted(row["models"]),
        "reviews": row["reviews"],
        "completed": row["completed"],
        "skipped": row["skipped"],
        "failed": row["failed"],
        "input_tokens": int(row["input_tokens"] or 0),
        "output_tokens": int(row["output_tokens"] or 0),
        "cost_usd": _num(row["cost_usd"], 6),
        "avg_cost_usd": _num(row["avg_cost_usd"], 6),
        # reviews whose model has no configured price: cost_usd above leaves them out
        "unpriced_reviews": row["unpriced_reviews"],
        "duration_ms": {  # wall clock, start of the review to the end of posting
            "avg": _num(row["avg_duration_ms"], 0),
            "p50": _num(row["p50_duration_ms"], 0),
            "p95": _num(row["p95_duration_ms"], 0),
        },
        "avg_llm_latency_ms": _num(row["avg_llm_latency_ms"], 0),
        "avg_steps": _num(row["avg_steps"], 2),
        "avg_comments_posted": _num(row["avg_comments_posted"], 2),
        "cache_hit_rate": round(row["cache_hits"] / lookups, 4) if lookups else None,
    }


@router.get("/stats")
async def stats(request: Request, days: Annotated[int, Query(ge=1, le=365)] = 30) -> dict[str, Any]:
    """Cost and latency per prompt version over the last `days` days (default 30).

    Built from review_metrics: only reviews that reached the model are in it. Money is an
    estimate: token counts times the configured price table (see app/services/pricing.py).
    """
    rows = await repo.stats_by_prompt_version(request.app.state.engine, days)
    versions = [_version_stats(r) for r in rows]
    priced = [r["cost_usd"] for r in rows if r["cost_usd"] is not None]
    return {
        "window_days": days,
        "configured_prompt_version": get_settings().prompt_version,
        "available_prompt_versions": available_versions(),
        "total_cost_usd": _num(sum(priced, Decimal(0)), 6) if priced else None,
        "by_prompt_version": versions,
    }
