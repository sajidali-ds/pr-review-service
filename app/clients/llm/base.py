from typing import Literal, Protocol

from app.schemas.llm import LLMMessage, LLMResponse, ToolSpec


class LLMError(Exception):
    """Any failure to get an answer from the model (timeout, auth, rate limit, server error).

    `retryable` says whether trying again later could help: True for timeouts, 429 and 5xx,
    False for things like a bad API key or a malformed request.
    """

    def __init__(self, message: str, *, retryable: bool, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.retry_after = retry_after  # seconds the API asked us to wait (429/overloaded)


class LLMClient(Protocol):
    """The only thing the rest of the app knows about an LLM provider."""

    model: str

    async def complete(
        self,
        *,
        system: str,
        messages: list[LLMMessage],
        max_tokens: int,
        tools: list[ToolSpec] | None = None,
        tool_choice: Literal["auto", "none"] = "auto",
    ) -> LLMResponse: ...
