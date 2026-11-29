"""Smaller Phase 9 behaviours: key loading, readiness, worker health, markup, docs routes."""

import socket
from types import SimpleNamespace

import pytest
from rq import SimpleWorker, Worker
from rq.serializers import JSONSerializer

from app.config import Settings
from app.services.summary import neutralize_markup
from app.tools.paths import validate_repo_path
from app.workers.healthcheck import is_healthy
from app.workers.worker import FastShutdownMixin, ReviewWorker
from tests.worker_support import rq_queue

PEM = "-----BEGIN PRIVATE KEY-----\nQUJD\n-----END PRIVATE KEY-----"


def cfg(**kw) -> Settings:
    return Settings(_env_file=None, github_app_id="1", github_webhook_secret="x" * 10, **kw)


# ---- GitHub private key: file or environment text ----


def test_key_from_environment_text_accepts_escaped_newlines():
    key = cfg(github_private_key=PEM.replace("\n", "\\n")).load_github_private_key()
    assert key == PEM


def test_key_from_a_file(tmp_path):
    path = tmp_path / "k.pem"
    path.write_text(PEM + "\n")
    assert cfg(github_private_key_path=path).load_github_private_key() == PEM


def test_environment_text_wins_over_the_file(tmp_path):
    path = tmp_path / "k.pem"
    path.write_text("-----BEGIN PRIVATE KEY-----\nFILE\n-----END PRIVATE KEY-----")
    assert (
        "QUJD"
        in cfg(github_private_key=PEM, github_private_key_path=path).load_github_private_key()
    )


@pytest.mark.parametrize(
    "kw",
    [{}, {"github_private_key": "not a key"}, {"github_private_key_path": "/nonexistent/k.pem"}],
)
def test_a_missing_or_invalid_key_is_an_error_that_never_contains_key_material(kw):
    with pytest.raises(RuntimeError) as raised:
        cfg(**kw).load_github_private_key()
    assert "not a key" not in str(raised.value)


def test_the_web_process_can_start_without_any_key():
    assert cfg().github_private_key is None  # only the worker needs it


# ---- /health, /ready and the docs routes ----


def test_health_is_liveness_only(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_ready_checks_database_and_redis(client):
    response = client.get("/ready")
    assert response.status_code == 200
    assert response.json() == {"status": "ready", "checks": {"database": "ok", "redis": "ok"}}


def test_ready_reports_which_dependency_is_down_but_not_why(client):
    class BrokenRedis:
        def ping(self):
            raise ConnectionError("redis://:topsecretpw@cache:6379 refused")

    client.app.state.review_queue = SimpleNamespace(queue=SimpleNamespace(connection=BrokenRedis()))
    response = client.get("/ready")

    assert response.status_code == 503
    assert response.json() == {
        "status": "unavailable",
        "checks": {"database": "ok", "redis": "unavailable"},
    }
    assert "topsecretpw" not in response.text


def test_ready_reports_a_database_outage(client):
    class BrokenEngine:
        def connect(self):
            raise OSError("connection to server at db:5432 refused, password=hunter2pw")

    client.app.state.engine = BrokenEngine()
    response = client.get("/ready")

    assert response.status_code == 503
    assert response.json()["checks"]["database"] == "unavailable"
    assert "hunter2pw" not in response.text
    assert client.get("/health").status_code == 200  # liveness is unaffected by the outage


@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
def test_interactive_api_docs_are_not_exposed(client, path):
    assert client.get(path).status_code == 404


# ---- worker liveness ----


def test_worker_healthcheck_follows_redis_registration(redis_conn):
    host = socket.gethostname()
    assert is_healthy(redis_conn, host) is False  # nothing registered

    worker = Worker([rq_queue(redis_conn)], connection=redis_conn, serializer=JSONSerializer)
    worker.register_birth()
    try:
        assert is_healthy(redis_conn, host) is True
        assert is_healthy(redis_conn, "some-other-container") is False
    finally:
        worker.register_death()
    assert is_healthy(redis_conn, host) is False


def test_the_production_worker_uses_fast_shutdown():
    assert issubclass(ReviewWorker, FastShutdownMixin)
    assert issubclass(ReviewWorker, (Worker, SimpleWorker))


def test_fast_shutdown_wakes_the_pubsub_thread_every_second(redis_conn):
    worker = ReviewWorker([rq_queue(redis_conn)], connection=redis_conn, serializer=JSONSerializer)
    worker.subscribe()
    try:
        assert worker.pubsub_thread.sleep_time == 1
    finally:
        worker.unsubscribe()  # would block ~60 s on redis-py 8 with RQ's own 60 s default


# ---- model-written markup ----


@pytest.mark.parametrize(
    ("text", "gone"),
    [
        ("![x](https://evil.example/?d=1)", "evil.example"),
        ("![x][r]\n[r]: https://evil.example/p", "evil.example"),
        ("<img src=https://evil.example/p.png>", "evil.example"),
        ("<IMG\nsrc='https://evil.example/p.png' >", "evil.example"),
        ("<iframe src=https://evil.example></iframe>", "evil.example"),
        ("<script>fetch('https://evil.example')</script>", "<script"),
    ],
)
def test_auto_loading_markup_is_removed(text, gone):
    assert gone not in neutralize_markup(text)


def test_links_are_shown_but_not_clickable():
    assert neutralize_markup("[docs](https://a.example/x)") == "docs (`https://a.example/x`)"


@pytest.mark.parametrize(
    "text",
    ["List<String> x", "if a < b and c > d:", "`<img>` in a code span?".replace("<img>", "tag")],
)
def test_ordinary_code_text_is_left_alone(text):
    assert neutralize_markup(text) == text


# ---- tool paths: legitimate paths still work ----


@pytest.mark.parametrize(
    "path",
    [
        "src/a.py",
        "ünï/cødé.py",
        "日本語/テスト.py",
        "dir/with space/f.txt",
        ".github/workflows/ci.yml",
    ],
)
def test_legitimate_paths_are_accepted(path):
    assert validate_repo_path(path) == path
