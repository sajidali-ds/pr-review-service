import time
from collections.abc import Mapping
from email.utils import parsedate_to_datetime


def retry_after_seconds(headers: Mapping[str, str], now: float | None = None) -> float | None:
    """How long should we wait before trying again, according to the server? None = no hint.

    Understands:
      - Retry-After: 120                           (seconds)
      - Retry-After: Wed, 21 Oct 2026 07:28:00 GMT (a date)
      - GitHub's primary rate limit: X-RateLimit-Remaining: 0 plus X-RateLimit-Reset: <epoch>
    """
    now = time.time() if now is None else now

    raw = headers.get("retry-after")
    if raw:
        try:
            return max(float(raw), 0.0)
        except ValueError:
            try:
                return max(parsedate_to_datetime(raw).timestamp() - now, 0.0)
            except (TypeError, ValueError):
                pass  # unreadable: fall through to the other signal

    if headers.get("x-ratelimit-remaining") == "0":
        try:
            return max(float(headers["x-ratelimit-reset"]) - now, 0.0) + 1.0  # +1s: be safe
        except (KeyError, ValueError):
            return None
    return None
