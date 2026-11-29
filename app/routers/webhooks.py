from datetime import timedelta
from typing import Annotated

import structlog
from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import ValidationError

from app.config import Settings, get_settings
from app.db import repositories as repo
from app.schemas.github import PullRequestEvent
from app.services import webhook_service

router = APIRouter()
logger = structlog.get_logger()


async def _read_body_capped(request: Request, limit: int) -> bytes:
    """The request body, refused (413) as soon as it is known to exceed `limit`: nobody can make
    us buffer an unbounded upload, and this runs BEFORE authentication, so the cap matters."""
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > limit:
        raise HTTPException(status_code=413, detail="payload too large")
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > limit:
            raise HTTPException(status_code=413, detail="payload too large")
        chunks.append(chunk)
    return b"".join(chunks)


@router.post("/webhooks/github")
async def github_webhook(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
    x_hub_signature_256: Annotated[str | None, Header()] = None,
    x_github_event: Annotated[str, Header()] = "",
    x_github_delivery: Annotated[str, Header()] = "",
) -> dict[str, str]:
    # 1. Read the RAW bytes. The signature covers the exact bytes GitHub sent,
    #    so we must verify before parsing/re-serialising anything.
    body = await _read_body_capped(request, settings.webhook_max_body_bytes)

    # 2. Authenticate first. Nothing else runs for an unsigned/forged request.
    secret = settings.github_webhook_secret.get_secret_value()
    if not webhook_service.verify_signature(secret, body, x_hub_signature_256):
        logger.warning("webhook_rejected", reason="bad_signature", delivery_id=x_github_delivery)
        raise HTTPException(status_code=401, detail="invalid signature")

    # 3. Ignore event types we don't handle (ping, push, issues, ...). Still 200,
    #    otherwise GitHub marks the delivery as failed.
    if x_github_event != "pull_request":
        logger.info("webhook_ignored", github_event=x_github_event, delivery_id=x_github_delivery)
        return {"status": "ignored"}

    try:
        event = PullRequestEvent.model_validate_json(body)
    except ValidationError:
        logger.warning("webhook_rejected", reason="bad_payload", delivery_id=x_github_delivery)
        raise HTTPException(status_code=400, detail="invalid payload") from None

    # 4. Ignore pull_request actions we don't review (closed, labeled, edited, ...).
    if not webhook_service.should_handle(x_github_event, event):
        logger.info("webhook_ignored", action=event.action, delivery_id=x_github_delivery)
        return {"status": "ignored"}

    # 5. Record the delivery: claim (repo, PR, head SHA). One atomic INSERT ... ON CONFLICT
    #    decides whether this is new work or a duplicate (a redelivery, or "opened" +
    #    "synchronize" for the same commit). Only the winner enqueues a job.
    job = webhook_service.build_job(x_github_delivery, event)
    engine = request.app.state.engine
    review_id = await repo.claim_review(
        engine, job, timedelta(minutes=settings.review_stale_minutes)
    )
    if review_id is None:
        logger.info(
            "webhook_duplicate",
            delivery_id=x_github_delivery,
            repo=job.repo_full_name,
            pr=job.pr_number,
            sha=job.head_sha,
        )
        return {"status": "duplicate"}

    # 6. Hand the work to the queue and answer. Nothing slow happens here: the review
    #    itself runs in the worker container. The Redis call is synchronous, so it runs in
    #    a thread to keep the event loop free.
    try:
        await run_in_threadpool(request.app.state.review_queue.enqueue, review_id, job)
    except Exception:
        # The row says 'queued' but no job exists. Mark it failed and return 503: GitHub
        # (or a person pressing "redeliver") will try again, and a failed row can be re-claimed.
        logger.error("enqueue_failed", review_id=review_id, exc_info=True)
        await repo.finish_review(
            engine, review_id, status="failed", error="could not enqueue the job (Redis down?)"
        )
        raise HTTPException(status_code=503, detail="queue unavailable") from None
    return {"status": "accepted"}
