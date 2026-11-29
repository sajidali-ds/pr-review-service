import logging
import re
from typing import Any

import structlog
from structlog.typing import EventDict, Processor, WrappedLogger

from app.services.redact import REDACTED, scrub

_SECRET_KEY = re.compile(
    r"(?i)(secret|passw(or)?d|api[_-]?key|private[_-]?key|authorization|(^|[_-])token$)"
)

# Libraries that log request details at INFO/DEBUG. Their warnings and errors are kept.
_QUIET_LOGGERS = ("httpx", "httpcore", "groq", "asyncio", "rq.worker")


def _scrub_value(value: Any, depth: int = 0) -> Any:
    if isinstance(value, str):
        return scrub(value)
    if depth > 6:  # a cyclic or absurdly nested structure: do not recurse forever
        return scrub(repr(value))
    if isinstance(value, dict):
        return {k: _scrub_field(k, v, depth + 1) for k, v in value.items()}
    if isinstance(value, list | tuple | set | frozenset):
        return [_scrub_value(v, depth + 1) for v in value]
    if isinstance(value, BaseException):
        return scrub(f"{type(value).__name__}: {value}")
    return value


def _scrub_field(key: Any, value: Any, depth: int = 0) -> Any:
    if isinstance(key, str) and _SECRET_KEY.search(key) and value not in (None, "", False):
        return REDACTED
    return _scrub_value(value, depth)


def redact_processor(_logger: WrappedLogger, _method: str, event_dict: EventDict) -> EventDict:
    """Last step before rendering: nothing that reaches stdout can hold a credential, whether it
    was passed as a field, interpolated into the message, or is inside a formatted traceback."""
    return {key: _scrub_field(key, value) for key, value in event_dict.items()}


def build_processors() -> list[Processor]:
    return [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.format_exc_info,  # turns exc_info into text ...
        redact_processor,  # ... which is why this comes AFTER it
        structlog.processors.JSONRenderer(),
    ]


def configure_logging(level: str = "INFO") -> None:
    """JSON logs to stdout. Anything bound with structlog.contextvars (e.g. request_id)
    is automatically added to every log line emitted while handling that request."""
    structlog.configure(
        processors=build_processors(),
        wrapper_class=structlog.make_filtering_bound_logger(logging.getLevelName(level.upper())),
        cache_logger_on_first_use=True,
    )
    for name in _QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
