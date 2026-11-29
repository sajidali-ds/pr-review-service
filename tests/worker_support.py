"""Helpers for tests that run a real RQ worker (in-process, one burst) on fake Redis."""

import os
from contextlib import asynccontextmanager

import httpx
from rq import Queue, SimpleWorker
from rq.registry import FailedJobRegistry, ScheduledJobRegistry
from rq.serializers import JSONSerializer

from app.clients.github_auth import GitHubAuth
from app.clients.github_client import GitHubClient
from app.db.engine import create_engine
from app.services.prompt_loader import load_prompts
from app.services.review_service import ReviewService
from app.workers.tasks import WorkerContext
from app.workers.worker import FastShutdownMixin
from tests.fake_github import API
from tests.harness import settings


def rq_queue(redis_conn, name: str = "reviews") -> Queue:
    return Queue(name, connection=redis_conn, serializer=JSONSerializer)


class _TestWorker(FastShutdownMixin, SimpleWorker):
    """In-process worker (no fork) that also shuts down promptly against a real Redis."""


def run_worker(redis_conn) -> None:
    """Process everything currently in the queue, then return (burst mode)."""
    _TestWorker([rq_queue(redis_conn)], connection=redis_conn, serializer=JSONSerializer).work(
        burst=True
    )


def failed_registry(redis_conn) -> FailedJobRegistry:
    return FailedJobRegistry(queue=rq_queue(redis_conn))


def scheduled_registry(redis_conn) -> ScheduledJobRegistry:
    return ScheduledJobRegistry(queue=rq_queue(redis_conn))


def use_fake_dependencies(monkeypatch, *, llm, rsa_key: str) -> None:
    """Make the worker build its dependencies from fakes (scripted LLM; GitHub is mocked by
    respx in the test) instead of real ones. Same wiring as production otherwise."""

    @asynccontextmanager
    async def fake_build_context(_settings):
        http = httpx.AsyncClient(base_url=API)
        engine = create_engine(os.environ["DATABASE_URL"])
        try:
            service = ReviewService(
                engine,
                GitHubClient(http, GitHubAuth("1", rsa_key, http)),
                llm,
                load_prompts("v1"),
                settings(),
            )
            yield WorkerContext(engine, service)
        finally:
            await http.aclose()
            await engine.dispose()

    monkeypatch.setattr("app.workers.tasks.build_context", fake_build_context)


def make_setup_fail(monkeypatch) -> None:
    """The worker cannot build its dependencies (bad config, missing key...)."""

    @asynccontextmanager
    async def broken_context(_settings):
        raise RuntimeError("worker is misconfigured")
        yield  # pragma: no cover

    monkeypatch.setattr("app.workers.tasks.build_context", broken_context)
