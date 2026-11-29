from typing import Any

from pydantic import BaseModel


class ToolCallRecord(BaseModel):
    """One tool call, for debugging and evaluation (becomes a row of the tool_calls table).
    Holds sizes, never the tool's output; arguments are redacted and truncated."""

    chunk_index: int
    step: int
    tool: str
    arguments: dict[str, Any]
    output_chars: int
    output_tokens: int  # an estimate
    is_error: bool
    error: str | None = None
    truncated: bool = False
    duration_ms: int = 0
