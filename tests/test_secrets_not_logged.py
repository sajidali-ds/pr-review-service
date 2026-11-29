"""Credentials must never reach logs, the database, or a response.

Two layers are tested: the scrubber and the logging processor (the safety net), and whole
reviews and requests with canary secrets planted in every place a credential could travel.
"""

import io
import json

import pytest
import structlog
from sqlalchemy import text
from structlog.testing import capture_logs

from app.config import Settings
from app.logging import build_processors, redact_processor
from app.services.redact import (
    REDACTED,
    clear_registered_secrets,
    redact,
    register_secret,
    register_settings_secrets,
    scrub,
)
from tests.conftest import WEBHOOK_SECRET as SECRET
from tests.harness import c, reply, settings

CANARY = "sk-ant-api03-CANARYcanaryCANARYcanary0123"
PEM = (
    "-----BEGIN RSA PRIVATE KEY-----\n"
    "MIIEowIBAAKCAQEAcanarycanarycanarycanarycanarycanary1\n"
    "xyzxyzxyzxyzxyzxyzxyzxyzxyzxyzxyzxyzxyzxyzxyzxyzxyzxy2\n"
    "-----END RSA PRIVATE KEY-----"
)


@pytest.fixture(autouse=True)
def _clean_registry():
    clear_registered_secrets()
    yield
    clear_registered_secrets()


# ============ the scrubber ============


@pytest.mark.parametrize(
    "secret",
    [
        "ghp_abcdefghijklmnopqrstuvwxyz0123456789",
        "ghs_abcdefghijklmnopqrstuvwxyz0123456789",
        "github_pat_11ABCDEFG0abcdefghijkl_mnopqrstuvwxyz",
        "sk-ant-api03-abcdefghijklmnopqrstuvwx",
        "sk_live_" + ("A" * 24),
        "AKIAIOSFODNN7EXAMPLE",
        "AIzaSyA-1234567890abcdefghijklmnopqrstuv",
        "xoxb-1234567890-abcdefghijkl",
        "eyJhbGciOiJSUzI1NiJ9.eyJpc3MiOiIxMjM0NSJ9.c2lnbmF0dXJl",
        "Bearer abcdefghijklmnopqrstuvwxyz0123456789",
        PEM,
    ],
)
def test_known_credential_shapes_are_removed(secret):
    cleaned = scrub(f"before {secret} after")
    assert REDACTED in cleaned and cleaned.startswith("before ") and cleaned.endswith(" after")
    assert secret[10:30] not in cleaned


def test_a_password_inside_a_connection_url_is_removed_but_the_rest_is_kept():
    cleaned = scrub("could not connect to postgresql+asyncpg://reviewer:hunter2pw@db:5432/app")
    assert "hunter2pw" not in cleaned
    assert "reviewer" in cleaned and "db:5432/app" in cleaned  # still useful for debugging


def test_ordinary_text_is_left_alone():
    plain = "The function skips tokens: input_tokens=1200, task-based sk-learn style names ok."
    assert scrub(plain) == plain


def test_a_header_alone_does_not_swallow_the_sentence():
    assert scrub("remove -----BEGIN PRIVATE KEY----- from the repo, it is a key") == (
        f"remove {REDACTED} from the repo, it is a key"
    )


def test_registered_secrets_are_removed_even_when_they_look_like_nothing():
    register_secret("correct-horse-battery")
    assert scrub("x correct-horse-battery y") == f"x {REDACTED} y"


def test_very_short_values_are_never_registered():
    register_secret("s")  # would otherwise blank every "s" in every log line
    assert scrub("a status") == "a status"


def test_redact_scrubs_then_truncates():
    cleaned = redact("ghs_abcdefghijklmnopqrstuvwxyz0123456789" + "x" * 500, limit=40)
    assert "ghs_" not in cleaned and len(cleaned) <= 40


def test_settings_secrets_are_registered(tmp_path):
    key_file = tmp_path / "app.pem"
    key_file.write_text(PEM)
    cfg = Settings(
        _env_file=None,
        github_app_id="1",
        github_webhook_secret="webhook-secret-value",
        groq_api_key="plain-groq-key-value",
        admin_token="admin-token-value",
        database_url="postgresql://reviewer:db-password-1@db/app",
        redis_url="redis://:redis-password-1@cache:6379/0",
        github_private_key_path=key_file,
    )
    register_settings_secrets(cfg, worker=True)
    for value in (
        "webhook-secret-value",
        "plain-groq-key-value",
        "admin-token-value",
        "db-password-1",
        "redis-password-1",
    ):
        assert value not in scrub(f"leaked: {value}")
    assert "MIIEowIBAAKCAQEAcanary" not in scrub(PEM.splitlines()[1])  # a fragment of the key


def test_the_web_process_does_not_register_or_read_the_private_key(tmp_path):
    key_file = tmp_path / "app.pem"
    key_file.write_text(PEM)
    cfg = Settings(
        _env_file=None,
        github_app_id="1",
        github_webhook_secret="x" * 10,
        github_private_key_path=key_file,
    )
    register_settings_secrets(cfg)  # worker=False
    assert "MIIEowIBAAKCAQEAcanary" in scrub("MIIEowIBAAKCAQEAcanary")  # not registered


def test_repr_of_settings_hides_secrets():
    cfg = Settings(
        _env_file=None,
        github_app_id="1",
        github_webhook_secret="webhook-secret-value",
        groq_api_key="plain-groq-key-value",
        github_private_key=PEM,
    )
    shown = repr(cfg) + str(cfg) + json.dumps(cfg.model_dump(mode="json"), default=str)
    assert "webhook-secret-value" not in shown and "plain-groq-key-value" not in shown
    assert "MIIEowIBAAKC" not in shown


# ============ the logging processor ============


def isolated_logger(out: io.StringIO):
    return structlog.wrap_logger(
        structlog.PrintLogger(out),
        processors=build_processors(),
        wrapper_class=structlog.BoundLogger,
    )


def render(**fields) -> dict:
    """Run fields through the real production processor chain, in isolation."""
    out = io.StringIO()
    log = structlog.wrap_logger(
        structlog.PrintLogger(out),
        processors=build_processors(),
        wrapper_class=structlog.BoundLogger,
    )
    log.info("event", **fields)
    return json.loads(out.getvalue())


def test_a_secret_in_a_field_a_message_or_a_nested_structure_is_removed():
    rendered = render(
        error=f"failed with {CANARY}",
        nested={"a": [f"x {CANARY}"], "b": ("ghs_abcdefghijklmnopqrstuvwxyz0123456789",)},
        exc=ValueError(CANARY),
    )
    assert CANARY not in json.dumps(rendered)
    assert "ghs_abcdefgh" not in json.dumps(rendered)


def test_a_traceback_is_scrubbed():
    out = io.StringIO()
    log = structlog.wrap_logger(
        structlog.PrintLogger(out),
        processors=build_processors(),
        wrapper_class=structlog.BoundLogger,
    )
    try:
        raise RuntimeError(f"upstream said {CANARY}")
    except RuntimeError:
        log.error("boom", exc_info=True)
    assert CANARY not in out.getvalue() and "RuntimeError" in out.getvalue()


@pytest.mark.parametrize(
    "key", ["token", "access_token", "installation_token", "webhook_secret", "password", "api_key"]
)
def test_fields_named_like_credentials_are_masked_whatever_the_value(key):
    assert render(**{key: "an-innocent-looking-value"})[key] == REDACTED


@pytest.mark.parametrize("key", ["input_tokens", "tokens", "token_budget", "review_id", "path"])
def test_counters_and_ordinary_fields_are_not_masked(key):
    assert render(**{key: 1234})[key] == 1234


def test_the_processor_leaves_unmasked_fields_untouched():
    event = {"event": "x", "count": 3, "ok": True, "none": None, "items": [1, 2]}
    assert redact_processor(None, "", dict(event)) == {**event, "items": [1, 2]}


# ============ whole flows with canary secrets ============


async def test_a_credential_in_an_llm_error_reaches_neither_logs_nor_database(make_harness):
    """A provider error message that echoes a key: it lands in the review's error, in the
    metrics and in log events. All of them must come out clean."""
    from app.clients.llm.base import LLMError

    h = make_harness([LLMError(f"401 invalid x-api-key {CANARY}", retryable=False)])
    with capture_logs(processors=[redact_processor]) as logs:
        review = await h.review()

    assert review["status"] == "failed"
    assert CANARY not in json.dumps(logs, default=str)
    async with h.engine.connect() as conn:
        dump = []
        for table in ("reviews", "review_comments", "tool_calls", "review_metrics"):
            rows = (await conn.execute(text(f"SELECT row_to_json(t)::text FROM {table} t"))).all()
            dump.extend(row[0] for row in rows)
    assert CANARY not in " ".join(dump)


async def test_application_code_never_puts_a_secret_into_a_log_call(make_harness):
    """The processor is a net. This checks the code itself: secrets are planted in the model's
    reply, the diff and the file contents, and NO raw log event may contain them."""
    secret = "ghs_PLANTEDplantedPLANTEDplanted012345"
    h = make_harness(
        [reply(c(text=f"hardcoded token {secret}"))],
        files={"app/auth.py": f'TOKEN = "{secret}"\n'},
        cfg=settings(surrounding_context_lines=0),
    )
    with capture_logs() as logs:  # NO processors: the raw events the code produced
        await h.review()
    assert secret not in json.dumps(logs, default=str)


def test_a_bad_webhook_signature_is_rejected_without_logging_secrets(client):
    with capture_logs() as logs:
        response = client.post(
            "/webhooks/github",
            content=b"{}",
            headers={
                "X-GitHub-Event": "pull_request",
                "X-GitHub-Delivery": "d-1",
                "X-Hub-Signature-256": "sha256=" + "0" * 64,
            },
        )
    assert response.status_code == 401
    blob = json.dumps(logs, default=str) + response.text
    assert SECRET not in blob and "0" * 64 not in blob


def test_logging_quiets_the_http_libraries():
    """In a subprocess: configure_logging changes process-wide state that other tests rely on."""
    import subprocess
    import sys

    code = (
        "import logging; from app.logging import configure_logging; configure_logging('DEBUG'); "
        "names = ('httpx', 'httpcore', 'groq'); "
        "print([logging.getLogger(n).level == logging.WARNING for n in names])"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[True, True, True]"
