"""Every outbound call has a limit. If someone adds a network client without one, this fails."""

import ast
import asyncio
from pathlib import Path

import httpx
import pytest

from app.clients.github_client import create_github_http
from app.clients.llm.groq_client import GroqLLMClient
from app.clients.llm.base import LLMError
from app.config import Settings
from app.db.engine import create_engine
from app.workers.queue import make_redis, redis_options
from tests.conftest import pr_payload, sign
from tests.harness import settings

APP = Path(__file__).resolve().parent.parent / "app"

# constructor -> the keyword that must be passed (or **options carrying it)
NEEDS_TIMEOUT = {
    "AsyncClient": "timeout",  # httpx
    "Client": "timeout",
}


def _calls(tree: ast.AST):
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            yield name, node


def test_no_network_client_is_created_without_a_timeout():
    offenders = []
    for path in APP.rglob("*.py"):
        for name, call in _calls(ast.parse(path.read_text())):
            wanted = NEEDS_TIMEOUT.get(name)
            if wanted and not any(kw.arg in (wanted, None) for kw in call.keywords):
                offenders.append(f"{path.relative_to(APP.parent)}:{call.lineno} {name}()")
    assert offenders == []


def test_redis_and_database_connections_are_only_made_by_the_configured_factories():
    allowed = {"app/workers/queue.py", "app/db/engine.py", "app/workers/tasks.py"}
    offenders = []
    for path in APP.rglob("*.py"):
        rel = path.relative_to(APP.parent).as_posix()
        for name, call in _calls(ast.parse(path.read_text())):
            if name in {"create_async_engine", "from_url"} and rel not in allowed:
                offenders.append(f"{rel}:{call.lineno} {name}()")
    assert offenders == []


def test_github_client_has_bounded_connect_read_write_and_pool_waits():
    timeout = create_github_http("https://api.github.com", 10.0).timeout
    assert timeout.connect == 5.0 and timeout.read == 10.0
    assert timeout.write == 10.0 and timeout.pool == 10.0


def test_the_database_engine_has_client_and_server_side_limits(monkeypatch):
    seen = {}

    def fake_create_async_engine(url, **kwargs):
        seen.update(kwargs)

    monkeypatch.setattr("app.db.engine.create_async_engine", fake_create_async_engine)
    create_engine("postgresql://u:p@localhost/db", connect_timeout=7, statement_timeout=20)

    assert seen["pool_timeout"] == 7 and seen["pool_pre_ping"] is True
    connect = seen["connect_args"]
    assert connect["timeout"] == 7
    assert connect["command_timeout"] == 25  # the driver's limit sits just above Postgres'
    server = connect["server_settings"]
    assert server["statement_timeout"] == "20000"  # milliseconds, enforced by Postgres itself
    assert server["idle_in_transaction_session_timeout"] == "60000"


def test_redis_options_exempt_only_the_workers_blocking_connection():
    cfg = settings()
    normal, blocking = redis_options(cfg), redis_options(cfg, blocking=True)
    assert normal["socket_timeout"] == cfg.redis_socket_timeout_seconds
    assert "socket_timeout" not in blocking
    assert normal["socket_connect_timeout"] == blocking["socket_connect_timeout"] > 0
    connection = make_redis(cfg).connection_pool.connection_kwargs
    assert connection["socket_timeout"] == cfg.redis_socket_timeout_seconds


@pytest.mark.parametrize(
    "field",
    [
        "github_timeout_seconds",
        "prepare_timeout_seconds",
        "db_connect_timeout_seconds",
        "db_statement_timeout_seconds",
        "redis_socket_timeout_seconds",
    ],
)
def test_a_timeout_of_zero_or_less_is_refused_at_startup(field):
    for value in (0, -1):
        with pytest.raises(ValueError):
            Settings(_env_file=None, github_app_id="1", github_webhook_secret="x", **{field: value})


async def test_a_hung_llm_call_is_cut_off_and_marked_retryable():
    async def hang(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(30)
        return httpx.Response(200, json={})

    sdk = httpx.AsyncClient(transport=httpx.MockTransport(hang), timeout=60)
    client = GroqLLMClient("gsk-test", "openai/gpt-oss-120b", timeout_seconds=60,
                           max_retries=0, client=sdk)
    client._overall_timeout = 0.3
    with pytest.raises(LLMError) as raised:
        await asyncio.wait_for(client.complete(system="s", messages=[], max_tokens=10), timeout=5)
    assert raised.value.retryable


def test_the_overall_llm_ceiling_covers_every_retry():
    client = GroqLLMClient("gsk-test", "openai/gpt-oss-120b", timeout_seconds=60,
                           max_retries=2)
    assert client._overall_timeout == 60 * 3 + 5


def test_an_oversized_webhook_body_is_refused_before_it_is_read(client):
    big = b'{"x": "' + b"a" * 2_100_000 + b'"}'
    response = client.post(
        "/webhooks/github",
        content=big,
        headers={
            "X-GitHub-Event": "pull_request",
            "X-GitHub-Delivery": "big-1",
            "X-Hub-Signature-256": sign(big),
        },
    )
    assert response.status_code == 413


def test_a_normal_webhook_body_is_not_affected_by_the_cap(client):
    body = pr_payload()
    response = client.post(
        "/webhooks/github",
        content=body,
        headers={
            "X-GitHub-Event": "pull_request",
            "X-GitHub-Delivery": "ok-1",
            "X-Hub-Signature-256": sign(body),
        },
    )
    assert response.status_code != 413


async def test_a_stalled_diff_fetch_hits_the_prepare_deadline_and_is_retried(
    make_harness, monkeypatch
):
    async def stalls(*args, **kwargs):
        await asyncio.sleep(30)

    monkeypatch.setattr("app.services.review_service.prepare_review_input", stalls)
    h = make_harness(["[]"], cfg=settings(prepare_timeout_seconds=0.2))

    review = await asyncio.wait_for(h.review(), timeout=5)  # not 30 s: the deadline ended it

    assert h.raised is None  # a transient failure is retried, not sent to the failed registry
    assert len(h.retries) == 1  # one retry was scheduled
    assert review["status"] != "completed"
    assert h.llm.calls == []  # and no LLM money was spent
    assert h.github.posts == []
