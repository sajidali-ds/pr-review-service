import time

import structlog

from app.clients.llm.base import LLMClient, LLMError
from app.schemas.diff import Chunk
from app.schemas.llm import LLMCallRecord, LLMMessage
from app.schemas.review import ChunkReview, ReviewRun
from app.services.prompt_loader import PromptBundle
from app.services.review_output import InvalidReviewOutput, parse_review_output

logger = structlog.get_logger()


class ChunkReviewer:
    """Single-pass review: one chunk in, validated comments out. Never raises for model
    problems: a chunk that cannot be reviewed comes back with `error` set, so one bad chunk
    does not sink the whole pull request."""

    def __init__(
        self,
        llm: LLMClient,
        prompts: PromptBundle,
        *,
        max_validation_retries: int = 2,
        max_output_tokens: int = 4096,
    ) -> None:
        self._llm = llm
        self._prompts = prompts
        self._max_attempts = max_validation_retries + 1
        self._max_output_tokens = max_output_tokens

    async def review_chunk(
        self, chunk: Chunk, total_chunks: int, *, nonce: str | None = None
    ) -> ChunkReview:
        user_message = self._prompts.build_user_message(
            chunk.text, chunk.index + 1, total_chunks, nonce
        )
        messages = [LLMMessage(role="user", content=user_message)]
        calls: list[LLMCallRecord] = []
        last_problem = ""

        for attempt in range(1, self._max_attempts + 1):
            record = {
                "purpose": "review" if attempt == 1 else "review_retry",
                "chunk_index": chunk.index,
                "attempt": attempt,
                "prompt_version": self._prompts.version,
            }
            started = time.perf_counter()
            try:
                response = await self._llm.complete(
                    system=self._prompts.system,
                    messages=messages,
                    max_tokens=self._max_output_tokens,
                )
            except LLMError as exc:
                # Timeouts, rate limits etc. were already retried inside the client.
                # Asking the model again with "fix your JSON" would not help here.
                calls.append(
                    LLMCallRecord(
                        **record,
                        model=self._llm.model,
                        latency_ms=round((time.perf_counter() - started) * 1000),
                        status="error",
                        error=str(exc),
                    )
                )
                logger.warning("llm_call_failed", chunk=chunk.index, retryable=exc.retryable)
                return ChunkReview(
                    chunk_index=chunk.index,
                    comments=[],
                    calls=calls,
                    error=f"LLM call failed: {exc}",
                    error_retryable=exc.retryable,
                    retry_after=exc.retry_after,
                )

            base = {
                **record,
                "model": response.model,
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
                "latency_ms": response.latency_ms,
            }
            try:
                comments = parse_review_output(response.text)
            except InvalidReviewOutput as exc:
                last_problem = str(exc)
                if response.stop_reason == "max_tokens":
                    last_problem += (
                        " Your reply was cut off because it was too long: "
                        "report fewer, shorter comments."
                    )
                calls.append(LLMCallRecord(**base, status="invalid_output", error=last_problem))
                logger.warning("llm_output_invalid", chunk=chunk.index, attempt=attempt)
                if attempt < self._max_attempts:
                    messages += [
                        # The API rejects empty assistant messages, hence the placeholder.
                        LLMMessage(role="assistant", content=response.text or "(empty reply)"),
                        LLMMessage(
                            role="user", content=self._prompts.build_retry_message(last_problem)
                        ),
                    ]
                continue

            calls.append(LLMCallRecord(**base, status="ok"))
            return ChunkReview(chunk_index=chunk.index, comments=comments, calls=calls)

        return ChunkReview(
            chunk_index=chunk.index,
            comments=[],
            calls=calls,
            error=f"invalid output after {self._max_attempts} attempts: {last_problem}",
        )

    async def review_chunks(self, chunks: list[Chunk]) -> ReviewRun:
        # Sequential on purpose (simple, and gentle on rate limits). Concurrency can come later.
        reviews = [await self.review_chunk(chunk, len(chunks)) for chunk in chunks]
        return ReviewRun(prompt_version=self._prompts.version, chunk_reviews=reviews)
