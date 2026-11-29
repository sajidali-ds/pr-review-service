import asyncio

import structlog
from fastapi import APIRouter, Request, Response
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import text

router = APIRouter()
logger = structlog.get_logger()

CHECK_TIMEOUT_SECONDS = 3.0


@router.get("/health")
async def health() -> dict[str, str]:
    """Liveness: the process is up and can answer. It deliberately checks nothing else, so a
    database outage does not make the platform restart a healthy web process in a loop."""
    return {"status": "ok"}


@router.get("/ready")
async def ready(request: Request, response: Response) -> dict:
    """Readiness: can this instance do its job (record a delivery AND enqueue it)? Use it for
    monitoring and load-balancer checks. Failures say WHICH dependency, never why (the reason
    goes to the log)."""

    async def database() -> None:
        async with request.app.state.engine.connect() as conn:
            await conn.execute(text("SELECT 1"))

    async def redis() -> None:
        await run_in_threadpool(request.app.state.review_queue.queue.connection.ping)

    checks: dict[str, str] = {}
    for name, check in (("database", database), ("redis", redis)):
        try:
            async with asyncio.timeout(CHECK_TIMEOUT_SECONDS):
                await check()
            checks[name] = "ok"
        except Exception as exc:
            logger.warning("readiness_check_failed", dependency=name, error=type(exc).__name__)
            checks[name] = "unavailable"

    healthy = all(v == "ok" for v in checks.values())
    if not healthy:
        response.status_code = 503
    return {"status": "ready" if healthy else "unavailable", "checks": checks}
