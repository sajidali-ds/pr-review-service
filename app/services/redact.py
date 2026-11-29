"""Keeping credentials out of logs, the database and posted comments.

Two layers, because neither is enough alone:

* SHAPES: patterns for common credentials (GitHub / Groq / AWS / Stripe tokens, JWTs, PEM
  private keys, passwords inside connection URLs ...). They catch secrets we never heard of.
* EXACT VALUES: the secrets this deployment actually holds (webhook secret, API keys, the
  GitHub private key, the passwords inside DATABASE_URL / REDIS_URL). They catch our own
  secrets even when they do not look like a known token (a hand-typed webhook secret).

This is a safety NET. The primary defence is that application code never puts a secret into a
log call or a message in the first place (tests/test_secrets_not_logged.py checks that).
"""

import re
from typing import Any
from urllib.parse import unquote, urlsplit

REDACTED = "[REDACTED]"
MIN_SECRET_LENGTH = 8  # shorter values would redact ordinary words ("s", "change-me")

_PEM_BLOCK = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.DOTALL
)
# A header on its own (a key that was cut off): remove it and any long base64 lines after it,
# but not the sentence that mentions it.
_PEM_HEADER = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----(?:\s*[A-Za-z0-9+/=]{32,})*")
_URL_PASSWORD = re.compile(r"(?i)\b([a-z][a-z0-9+.\-]*://[^\s:/@]+):[^\s@/]+@")

_SECRET_PATTERNS = [
    re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),  # GitHub tokens
    re.compile(r"gsk_[A-Za-z0-9]{20,}"),  # Groq API keys
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"sk-[A-Za-z0-9_\-]{16,}"),  # OpenAI-compatible API key shapes
    re.compile(r"\b[sr]k_(?:live|test)_[A-Za-z0-9]{10,}"),  # Stripe secret / restricted keys
    re.compile(r"AKIA[0-9A-Z]{16}"),  # AWS access key id
    re.compile(r"AIza[0-9A-Za-z_\-]{35}"),  # Google API key
    re.compile(r"xox[baprs]-[A-Za-z0-9\-]{10,}"),  # Slack tokens
    re.compile(r"eyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]*"),  # JWTs
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/\-]{20,}=*"),  # Authorization: Bearer <token>
]

# The exact secret values of this process. Longest first so a value that contains another is
# replaced as a whole.
_known_secrets: list[str] = []


def register_secret(value: str | None) -> None:
    """Make scrub() remove this exact value from now on (ignored if it is too short)."""
    if value and len(value) >= MIN_SECRET_LENGTH and value not in _known_secrets:
        _known_secrets.append(value)
        _known_secrets.sort(key=len, reverse=True)


def clear_registered_secrets() -> None:
    """For tests."""
    _known_secrets.clear()


def register_settings_secrets(settings: Any, *, worker: bool = False) -> None:
    """Register every secret a Settings object holds. Duck-typed on purpose: this module must
    not import app.config (which imports services).

    worker=True also loads and registers the GitHub App private key. The web process leaves it
    False and never reads the key at all."""
    for name in ("github_webhook_secret", "groq_api_key", "admin_token"):
        secret = getattr(settings, name, None)
        if secret is not None:
            register_secret(secret.get_secret_value())
    for name in ("database_url", "redis_url"):
        register_secret(_url_password(getattr(settings, name, "") or ""))
    if worker:
        try:
            _register_pem(settings.load_github_private_key())
        except RuntimeError:
            pass  # the worker reports a missing or invalid key itself, with a proper message


def _register_pem(pem: str) -> None:
    """The whole key, its unwrapped body, and each base64 line: a leaked FRAGMENT of a key is
    still a leak."""
    register_secret(pem)
    body_lines = [ln.strip() for ln in pem.splitlines() if ln.strip() and "-----" not in ln]
    register_secret("".join(body_lines))
    for line in body_lines:
        register_secret(line)


def _url_password(url: str) -> str | None:
    try:
        password = urlsplit(url).password
    except ValueError:
        return None
    return unquote(password) if password else None


def scrub(text: str) -> str:
    """`text` with every credential-looking string and every registered secret replaced by
    [REDACTED]. Never truncates."""
    text = _PEM_BLOCK.sub(REDACTED, text)
    text = _PEM_HEADER.sub(REDACTED, text)
    text = _URL_PASSWORD.sub(rf"\1:{REDACTED}@", text)
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub(REDACTED, text)
    for secret in _known_secrets:
        if secret in text:
            text = text.replace(secret, REDACTED)
    return text


def redact(text: str, limit: int = 200) -> str:
    """scrub(), then cut to `limit` characters (for what we log about tool calls)."""
    text = scrub(text)
    return text if len(text) <= limit else text[: limit - 1] + "…"
