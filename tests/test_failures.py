import random
from datetime import UTC, datetime
from email.utils import format_datetime

import httpx
import pytest
from rq.timeouts import JobTimeoutException
from sqlalchemy.exc import OperationalError

from app.clients.llm.base import LLMError
from app.clients.rate_limit import retry_after_seconds
from app.services.failures import (
    PermanentError,
    TransientError,
    backoff_delay,
    classify,
    describe,
)

NOW = 1_800_000_000.0


def http_error(status: int, headers: dict | None = None) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://api.github.com/repos/o/r/pulls/1/reviews")
    return httpx.HTTPStatusError(
        "boom", request=request, response=httpx.Response(status, headers=headers, request=request)
    )


# ---------- Retry-After and rate-limit headers ----------


def test_retry_after_in_seconds():
    assert retry_after_seconds({"retry-after": "120"}, NOW) == 120.0


def test_retry_after_as_an_http_date():
    when = datetime.fromtimestamp(NOW + 90, tz=UTC)
    assert retry_after_seconds({"retry-after": format_datetime(when, usegmt=True)}, NOW) == 90.0


def test_retry_after_in_the_past_means_no_wait():
    assert retry_after_seconds({"retry-after": "-5"}, NOW) == 0.0


def test_github_primary_rate_limit_uses_the_reset_time():
    headers = {"x-ratelimit-remaining": "0", "x-ratelimit-reset": str(int(NOW) + 200)}
    assert retry_after_seconds(headers, NOW) == 201.0  # +1 second of safety


def test_rate_limit_reset_is_ignored_while_requests_remain():
    headers = {"x-ratelimit-remaining": "42", "x-ratelimit-reset": str(int(NOW) + 200)}
    assert retry_after_seconds(headers, NOW) is None


@pytest.mark.parametrize("headers", [{}, {"retry-after": "soon"}, {"x-ratelimit-remaining": "0"}])
def test_no_usable_hint_gives_none(headers):
    assert retry_after_seconds(headers, NOW) is None


def test_retry_after_wins_over_the_reset_time():
    headers = {
        "retry-after": "7",
        "x-ratelimit-remaining": "0",
        "x-ratelimit-reset": str(int(NOW) + 500),
    }
    assert retry_after_seconds(headers, NOW) == 7.0


# ---------- transient vs permanent ----------


@pytest.mark.parametrize("status", [500, 502, 503, 504, 408, 429])
def test_github_server_errors_and_429_are_transient(status):
    assert classify(http_error(status)).transient


def test_429_carries_the_retry_after_hint():
    assert classify(http_error(429, {"Retry-After": "75"}), NOW).retry_after == 75.0


def test_403_is_transient_only_when_it_is_a_rate_limit():
    limited = http_error(
        403, {"x-ratelimit-remaining": "0", "x-ratelimit-reset": str(int(NOW) + 60)}
    )
    assert classify(limited, NOW).transient
    assert classify(http_error(403, {"Retry-After": "30"}), NOW).transient  # secondary limit
    assert not classify(http_error(403)).transient  # a real permission problem


@pytest.mark.parametrize("status", [400, 401, 404, 410, 422])
def test_other_client_errors_are_permanent(status):
    assert not classify(http_error(status)).transient


@pytest.mark.parametrize(
    "exc",
    [
        httpx.ConnectError("refused"),
        httpx.ReadTimeout("slow"),
        httpx.RemoteProtocolError("reset"),
        OperationalError("SELECT 1", {}, Exception("db down")),
        ConnectionResetError(),
        TimeoutError(),
        JobTimeoutException(),
    ],
)
def test_network_database_and_timeout_errors_are_transient(exc):
    assert classify(exc).transient


def test_llm_errors_follow_their_own_retryable_flag_and_hint():
    assert classify(LLMError("429", retryable=True, retry_after=40.0)) == classify(
        TransientError("x", retry_after=40.0)
    )
    assert not classify(LLMError("401", retryable=False)).transient


def test_our_own_error_types():
    assert classify(TransientError("x", retry_after=5)).retry_after == 5
    assert not classify(PermanentError("x")).transient


@pytest.mark.parametrize("exc", [ValueError("bug"), KeyError("x"), AssertionError()])
def test_unknown_exceptions_are_not_retried(exc):
    assert not classify(exc).transient  # a bug would just fail again, and each retry costs money


# ---------- backoff ----------


def delays(**kw):
    return [backoff_delay(n, None, base=30, cap=3600, jitter=False, **kw) for n in range(1, 6)]


def test_backoff_doubles_each_attempt():
    assert delays() == [30, 60, 120, 240, 480]


def test_retry_after_is_a_floor_not_a_suggestion():
    assert backoff_delay(1, 120, base=30, cap=3600, jitter=False) == 120  # longer than backoff
    assert backoff_delay(3, 10, base=30, cap=3600, jitter=False) == 120  # backoff is longer


def test_the_cap_limits_even_a_huge_retry_after():
    assert backoff_delay(1, 99_999, base=30, cap=900, jitter=False) == 900
    assert backoff_delay(10, None, base=30, cap=900, jitter=False) == 900


def test_jitter_stays_within_twenty_percent_and_actually_varies():
    rng = random.Random(7)
    values = [backoff_delay(2, None, base=30, cap=3600, rng=rng) for _ in range(200)]
    assert all(48 <= v <= 72 for v in values)  # 60s +-20%
    assert len(set(values)) > 100


# ---------- error text stored in the database ----------


def test_describe_http_errors_without_leaking_bodies():
    text = describe(http_error(502))
    assert text == "GitHub API returned HTTP 502 for POST /repos/o/r/pulls/1/reviews"


def test_describe_network_and_other_errors():
    assert (
        describe(httpx.ConnectError("secret-host"))
        == "network error talking to GitHub: ConnectError"
    )
    assert (
        describe(ValueError("x" * 1000)).startswith("ValueError: xxx")
        and len(describe(ValueError("x" * 1000))) < 330
    )
