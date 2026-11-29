from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.llm import LLMCallRecord
from app.schemas.tools import ToolCallRecord

Severity = Literal["critical", "high", "medium", "low"]
Category = Literal["bug", "security", "style"]


class ReviewComment(BaseModel):
    """One review comment as the LLM must return it. Anything else fails validation."""

    file: str = Field(min_length=1, max_length=500)
    line: int = Field(ge=1)
    severity: Severity
    category: Category
    comment: str = Field(min_length=1, max_length=2000)
    confidence: float = Field(ge=0.0, le=1.0)


class ChunkReview(BaseModel):
    chunk_index: int
    comments: list[ReviewComment]
    calls: list[LLMCallRecord]
    error: str | None = None  # set when the chunk could not be reviewed
    error_retryable: bool = False  # True only for LLM infrastructure errors (timeout, 429, 5xx)
    retry_after: float | None = None  # the API's Retry-After, when it sent one
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    agent_stop: str | None = (
        None  # why the agent loop ended: final | max_steps | token_budget | timeout
    )
    agent_steps: int = 0
    # None = the response cache was not consulted. "error" = it was, but Redis failed (the
    # chunk was reviewed normally; a cache outage never fails a review).
    cache: Literal["hit", "miss", "error"] | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


class ReviewRun(BaseModel):
    prompt_version: str
    chunk_reviews: list[ChunkReview]

    @property
    def comments(self) -> list[ReviewComment]:
        return [c for r in self.chunk_reviews for c in r.comments]

    @property
    def calls(self) -> list[LLMCallRecord]:
        return [c for r in self.chunk_reviews for c in r.calls]

    @property
    def tool_calls(self) -> list[ToolCallRecord]:
        return [t for r in self.chunk_reviews for t in r.tool_calls]

    @property
    def failed_chunks(self) -> list[int]:
        return [r.chunk_index for r in self.chunk_reviews if not r.ok]

    @property
    def input_tokens(self) -> int:
        return sum(c.input_tokens for c in self.calls)

    @property
    def output_tokens(self) -> int:
        return sum(c.output_tokens for c in self.calls)

    @property
    def latency_ms(self) -> int:
        return sum(c.latency_ms for c in self.calls)

    @property
    def agent_steps(self) -> int:
        return sum(r.agent_steps for r in self.chunk_reviews)

    @property
    def cache_hits(self) -> int:
        return sum(1 for r in self.chunk_reviews if r.cache == "hit")

    @property
    def cache_misses(self) -> int:
        """Lookups that did not produce an answer (a miss, or a cache error)."""
        return sum(1 for r in self.chunk_reviews if r.cache in ("miss", "error"))
