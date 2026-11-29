import asyncio
import hashlib
import hmac
import json
import os
from pathlib import Path

import fakeredis
import pytest
from alembic import command
from alembic.config import Config
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
from redis import Redis
from rq import Queue
from rq.serializers import JSONSerializer
from sqlalchemy import text

from app.config import get_settings
from app.db import repositories as repo
from app.db.engine import create_engine
from app.main import create_app

WEBHOOK_SECRET = "test-webhook-secret"
ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def rsa_keys() -> tuple[str, str]:
    """A throwaway RSA key pair so tests never touch a real GitHub App key."""
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    private_pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode()
    public_pem = (
        key.public_key()
        .public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        .decode()
    )
    return private_pem, public_pem


# ---------- database ----------


@pytest.fixture(scope="session")
def database_url(tmp_path_factory):
    """A real PostgreSQL with our migrations applied.
    Uses TEST_DATABASE_URL if set (e.g. the docker-compose Postgres); otherwise starts a
    throwaway embedded Postgres (pgserver), so `make test` needs no Docker."""
    url = os.environ.get("TEST_DATABASE_URL")
    server = None
    if not url:
        import pgserver

        server = pgserver.get_server(tmp_path_factory.mktemp("pgdata"), cleanup_mode="stop")
        url = server.get_uri()

    patch = pytest.MonkeyPatch()
    patch.setenv("DATABASE_URL", url)  # alembic's env.py reads this
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "migrations"))
    command.upgrade(config, "head")  # also proves the migration itself works
    yield url
    patch.undo()
    if server is not None:
        server.cleanup()


async def _truncate(url: str) -> None:
    engine = create_engine(url)
    async with engine.begin() as conn:
        await conn.execute(text("TRUNCATE reviews RESTART IDENTITY CASCADE"))
    await engine.dispose()


async def _fetch_reviews(url: str, repo_name: str, pr_number: int) -> list[dict]:
    engine = create_engine(url)
    try:
        return await repo.list_reviews(engine, repo_name, pr_number)
    finally:
        await engine.dispose()


@pytest.fixture
async def engine(database_url):
    """An empty database for one async test."""
    await _truncate(database_url)
    eng = create_engine(database_url)
    yield eng
    await eng.dispose()


# ---------- redis ----------


@pytest.fixture
def redis_conn():
    """In-memory fake Redis by default. Set TEST_REDIS_URL to run against a real Redis
    (it will be flushed: use a scratch instance)."""
    url = os.environ.get("TEST_REDIS_URL")
    if url:
        conn = Redis.from_url(url)
        conn.flushdb()
        yield conn
        conn.flushdb()
    else:
        yield fakeredis.FakeStrictRedis(server=fakeredis.FakeServer())


def queued_jobs(redis_conn, queue_name: str = "reviews") -> list[dict]:
    """The keyword arguments of every job currently waiting in the queue."""
    queue = Queue(queue_name, connection=redis_conn, serializer=JSONSerializer)
    return [job.kwargs for job in queue.jobs]


# ---------- scripted GitHub + review harness ----------


@pytest.fixture
async def http(rsa_keys):
    import httpx
    import respx

    from tests.fake_github import API

    with respx.mock(assert_all_called=False) as mock:
        async with httpx.AsyncClient(base_url=API) as client:
            yield mock, client


@pytest.fixture
def make_harness(engine, http, rsa_keys):
    from tests.harness import Harness

    mock, client = http
    return lambda llm_replies, **kw: Harness(
        engine, mock, client, rsa_keys, llm_replies=llm_replies, **kw
    )


# ---------- web app ----------


def _make_client(monkeypatch, tmp_path, rsa_keys, database_url, redis_conn, *, admin_token):
    key_file = tmp_path / "app.pem"
    key_file.write_text(rsa_keys[0])
    monkeypatch.chdir(tmp_path)  # so a developer's real .env file can't leak into tests
    monkeypatch.setenv("GITHUB_APP_ID", "12345")
    monkeypatch.setenv("GITHUB_PRIVATE_KEY_PATH", str(key_file))
    monkeypatch.setenv("GITHUB_WEBHOOK_SECRET", WEBHOOK_SECRET)
    monkeypatch.setenv("DATABASE_URL", database_url)
    monkeypatch.delenv("ADMIN_TOKEN", raising=False)
    if admin_token:
        monkeypatch.setenv("ADMIN_TOKEN", admin_token)
    monkeypatch.setattr("app.main.make_redis", lambda settings: redis_conn)
    # The app's startup replaces structlog's global config. Module loggers that already cached
    # the old one then bypass structlog.testing.capture_logs() in LATER tests, so whether
    # those tests pass would depend on which test files ran before them.
    monkeypatch.setattr("app.main.configure_logging", lambda level: None)
    get_settings.cache_clear()
    asyncio.run(_truncate(database_url))

    with TestClient(create_app()) as test_client:
        test_client.database_url = database_url
        test_client.redis = redis_conn
        yield test_client
    get_settings.cache_clear()


ADMIN_TOKEN = "admin-test-token"


@pytest.fixture
def client(monkeypatch, tmp_path, rsa_keys, database_url, redis_conn):
    yield from _make_client(
        monkeypatch, tmp_path, rsa_keys, database_url, redis_conn, admin_token=ADMIN_TOKEN
    )


@pytest.fixture
def client_without_admin_token(monkeypatch, tmp_path, rsa_keys, database_url, redis_conn):
    yield from _make_client(
        monkeypatch, tmp_path, rsa_keys, database_url, redis_conn, admin_token=None
    )


def reviews_in_db(client, repo_name: str = "octo/repo", pr_number: int = 7) -> list[dict]:
    return asyncio.run(_fetch_reviews(client.database_url, repo_name, pr_number))


def sign(body: bytes, secret: str = WEBHOOK_SECRET) -> str:
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


def pr_payload(
    action: str = "opened", *, number: int = 7, sha: str = "abc123", repo: str = "octo/repo"
) -> bytes:
    return json.dumps(
        {
            "action": action,
            "pull_request": {
                "number": number,
                "head": {"sha": sha, "ref": "feature"},
                "base": {"sha": "def456", "ref": "main"},
            },
            "repository": {"full_name": repo},
            "installation": {"id": 999},
        }
    ).encode()


@pytest.fixture(autouse=True)
def _no_registered_secrets_leak_between_tests():
    """app startup registers this process's secrets with the log scrubber (a process-wide list).
    Without this, the test database password ("reviewer") registered by one test would be
    scrubbed out of text in every later test."""
    from app.services.redact import clear_registered_secrets

    clear_registered_secrets()
    yield
    clear_registered_secrets()
