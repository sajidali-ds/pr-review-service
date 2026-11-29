import random
from dataclasses import dataclass

import httpx
from rq.timeouts import BaseTimeoutException
from sqlalchemy.exc import InterfaceError, OperationalError

from app.clients.llm.base import LLMError
from app.clients.rate_limit import retry_after_seconds
from app.services.redact import scrub


class TransientError(Exception):
    """Failed, but trying again later may well work (timeouts, rate limits, 5xx)."""

    def __init__(self, message: str, *, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class PermanentError(Exception):
    """Failed, and trying again will not help (bad credentials, model keeps returning junk).
    `fields` are extra review columns to save with the failure (e.g. tokens already spent);
    `metrics` is the review_metrics row, so the money spent on a failed review is still counted."""

    def __init__(
        self, message: str, *, fields: dict | None = None, metrics: dict | None = None
    ) -> None:
        super().__init__(message)
        self.fields = fields or {}
        self.metrics = metrics


@dataclass(frozen=True)
class Failure:
    transient: bool
    retry_after: float | None = None  # server-provided wait, in seconds


def classify(exc: BaseException, now: float | None = None) -> Failure:
    """Retry or not? The default for anything unrecognised is NO: a bug in our own code
    would only fail the same way again, and each retry can cost real LLM money."""
    if isinstance(exc, TransientError):
        return Failure(True, exc.retry_after)
    if isinstance(exc, PermanentError):
        return Failure(False)
    if isinstance(exc, LLMError):
        return Failure(exc.retryable, exc.retry_after)
    if isinstance(exc, httpx.HTTPStatusError):
        return _classify_http_status(exc.response, now)
    if isinstance(exc, httpx.TransportError):  # timeouts, connection refused/reset, DNS
        return Failure(True)
    if isinstance(exc, OperationalError | InterfaceError):  # database blip
        return Failure(True)
    if isinstance(exc, BaseTimeoutException | TimeoutError | ConnectionError):
        return Failure(True)
    return Failure(False)


def _classify_http_status(response: httpx.Response, now: float | None) -> Failure:
    status = response.status_code
    hint = retry_after_seconds(response.headers, now)
    if status in (408, 429) or status >= 500:
        return Failure(True, hint)
    if status == 403 and hint is not None:
        return Failure(True, hint)  # GitHub signals rate limits with 403 + a wait hint
    return Failure(False)  # 400/401/403/404/422 ...: our request or credentials are wrong


def backoff_delay(
    attempt: int,
    retry_after: float | None,
    *,
    base: float,
    cap: float,
    jitter: bool = True,
    rng: random.Random | None = None,
) -> float:
    """Seconds to wait after failed attempt number `attempt` (1 = the first try).

    Exponential: base, 2*base, 4*base ... Jitter (+-20%) spreads out workers that failed at
    the same moment so they do not all retry in lockstep. A server's Retry-After is a
    FLOOR (never retry sooner than it asked), and `cap` bounds the total wait."""
    delay = base * 2 ** (attempt - 1)
    if jitter:
        delay *= (rng or random).uniform(0.8, 1.2)
    return min(max(delay, retry_after or 0.0), cap)


def describe(exc: BaseException) -> str:
    """A short, safe error string for the database. Never includes request bodies."""
    if isinstance(exc, httpx.HTTPStatusError):
        status, request = exc.response.status_code, exc.request
        return f"GitHub API returned HTTP {status} for {request.method} {request.url.path}"
    if isinstance(exc, httpx.HTTPError):
        return f"network error talking to GitHub: {type(exc).__name__}"
    return scrub(f"{type(exc).__name__}: {str(exc)[:300]}")
