import dataclasses
import time
from collections.abc import Callable

import structlog

from app.clients.llm.base import LLMClient, LLMError
from app.schemas.diff import Chunk
from app.schemas.review import ChunkReview, ReviewRun
from app.services.agent import AgentLimits, AgentSession
from app.services.prompt_loader import PromptBundle
from app.services.review_output import InvalidReviewOutput, parse_review_output
from app.services.token_counter import TokenCounter
from app.tools.base import ToolRegistry

logger = structlog.get_logger()

MIN_EXPLORE_SECONDS = 10.0  # with less time than this left (plus the wrap-up), do not use tools


class AgentChunkReviewer:
    """Reviews each chunk with an AgentSession: the model may look around the repository with
    tools before it answers. Same contract as ChunkReviewer (never raises for model problems;
    a chunk that cannot be reviewed comes back with `error` set)."""

    def __init__(
        self,
        llm: LLMClient,
        prompts: PromptBundle,
        *,
        tools: ToolRegistry | None,
        limits: AgentLimits,
        counter: TokenCounter,
        max_validation_retries: int = 2,
        deadline: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._llm, self._prompts, self._tools = llm, prompts, tools
        self._limits, self._counter = limits, counter
        self._max_attempts = max_validation_retries + 1
        self._deadline = deadline  # monotonic time by which ALL chunks must be done
        self._clock = clock

    def _plan_for_chunk(self) -> tuple[AgentLimits, ToolRegistry | None]:
        """Share the review's remaining time between chunks: a late chunk gets less time to
        explore, and when little time is left it is answered directly, without tools."""
        if self._deadline is None or self._tools is None:
            return self._limits, self._tools
        remaining = self._deadline - self._clock()
        if remaining < self._limits.finalize_timeout_seconds + MIN_EXPLORE_SECONDS:
            return self._limits, None
        wall = min(
            self._limits.wall_clock_seconds, remaining - self._limits.finalize_timeout_seconds
        )
        return dataclasses.replace(self._limits, wall_clock_seconds=wall), self._tools

    async def review_chunk(
        self, chunk: Chunk, total_chunks: int, *, nonce: str | None = None
    ) -> ChunkReview:
        limits, tools = self._plan_for_chunk()
        tools_section = (
            self._prompts.build_tools_section(limits.max_steps, limits.max_tool_calls_per_step)
            if tools
            else ""
        )
        session = AgentSession(
            llm=self._llm,
            system=self._prompts.system,
            user_message=self._prompts.build_user_message(
                chunk.text, chunk.index + 1, total_chunks, nonce, tools_section
            ),
            tools=tools,
            limits=limits,
            counter=self._counter,
            prompts=self._prompts,
            chunk_index=chunk.index,
        )

        def result(**kwargs) -> ChunkReview:
            return ChunkReview(
                chunk_index=chunk.index,
                calls=session.calls,
                tool_calls=session.tool_records,
                agent_steps=session.steps,
                **kwargs,
            )

        last_problem = ""
        for attempt in range(1, self._max_attempts + 1):
            try:
                turn = await session.run(attempt)
            except LLMError as exc:
                logger.warning("llm_call_failed", chunk=chunk.index, retryable=exc.retryable)
                return result(
                    comments=[],
                    error=f"LLM call failed: {exc}",
                    error_retryable=exc.retryable,
                    retry_after=exc.retry_after,
                )
            try:
                comments = parse_review_output(turn.text)
            except InvalidReviewOutput as exc:
                last_problem = str(exc)
                if turn.truncated:
                    last_problem += (
                        " Your reply was cut off because it was too long: "
                        "report fewer, shorter comments."
                    )
                turn.record.status = "invalid_output"
                turn.record.error = last_problem
                logger.warning("llm_output_invalid", chunk=chunk.index, attempt=attempt)
                if attempt < self._max_attempts:
                    session.reject(turn.text, self._prompts.build_retry_message(last_problem))
                continue

            logger.info(
                "agent_finished",
                chunk=chunk.index,
                stop=turn.stop_reason,
                steps=session.steps,
                tokens=session.tokens_used,
                tool_calls=len(session.tool_records),
            )
            return result(comments=comments, agent_stop=turn.stop_reason)

        return result(
            comments=[],
            error=f"invalid output after {self._max_attempts} attempts: {last_problem}",
        )

    async def review_chunks(self, chunks: list[Chunk]) -> ReviewRun:
        # Sequential: simple, and it keeps tool calls and LLM calls gentle on rate limits.
        reviews = [await self.review_chunk(chunk, len(chunks)) for chunk in chunks]
        return ReviewRun(prompt_version=self._prompts.version, chunk_reviews=reviews)
