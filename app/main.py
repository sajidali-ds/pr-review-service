import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Request, Response

from app.config import get_settings
from app.db.engine import create_engine
from app.logging import configure_logging
from app.routers import admin, health, webhooks
from app.services.redact import register_settings_secrets
from app.workers.queue import ReviewQueue, make_redis


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Runs once at startup (before `yield`) and once at shutdown (after it)."""
    settings = get_settings()
    configure_logging(settings.log_level)
    register_settings_secrets(settings)  # so logs can never contain them, even by accident

    # This process faces the internet, so it holds as little as possible: it validates the
    # webhook signature, records the delivery and enqueues a job. It has no GitHub App key and
    # no LLM key; reviews run in the worker.
    engine = create_engine(
        settings.database_url,
        connect_timeout=settings.db_connect_timeout_seconds,
        statement_timeout=settings.db_statement_timeout_seconds,
    )  # connects lazily, on first query
    app.state.engine = engine

    redis = make_redis(settings)
    app.state.review_queue = ReviewQueue(redis, settings)

    yield

    await engine.dispose()
    redis.close()


def create_app() -> FastAPI:
    # No /docs, /redoc or /openapi.json: nobody needs an interactive API console on the public
    # internet, and the endpoints are two (a webhook and a token-protected admin API).
    app = FastAPI(
        title="AI Pull Request Reviewer",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    @app.middleware("http")
    async def request_id_middleware(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response

    app.include_router(health.router)
    app.include_router(webhooks.router)
    app.include_router(admin.router)
    return app
