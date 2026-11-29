import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import structlog

from app.clients.llm.base import LLMClient, LLMError
from app.schemas.llm import (
    LLMCallRecord,
    LLMMessage,
    LLMResponse,
    TextBlock,
    ToolResultBlock,
)
from app.schemas.tools import ToolCallRecord
from app.services.agent_context import compact_tool_results, estimate_tokens
from app.services.prompt_loader import PromptBundle
from app.services.token_counter import TokenCounter
from app.tools.base import ToolRegistry

logger = structlog.get_logger()

StopReason = Literal["final", "max_steps", "token_budget", "timeout"]


@dataclass(frozen=True)
class AgentLimits:
    """Every way the loop is bounded. The loop stops at the FIRST one it hits."""

    max_steps: int = 6  # model calls spent exploring
    token_budget: int = 80_000  # input + output tokens, summed over all calls
    wall_clock_seconds: float = 120.0
    finalize_timeout_seconds: float = 30.0  # the single wrap-up call has its own clock
    max_tool_calls_per_step: int = 4
    context_token_limit: int = 24_000  # above this, old tool outputs are elided
    max_output_tokens: int = 4096


@dataclass
class AgentTurn:
    text: str  # the model's answer (may be empty)
    stop_reason: StopReason
    record: LLMCallRecord  # the call that produced `text`
    truncated: bool  # the answer was cut off by max_tokens


class AgentSession:
    """The agent loop for ONE chunk of the diff. Stateful: the conversation, the step count,
    the tokens spent and the clock all live here, and survive a 'your JSON was invalid, try
    again' round (so retries cannot be used to sneak past the limits).

        loop:
          1. is any limit used up?  yes -> wrap up (below)
          2. keep the conversation small (elide old tool outputs)
          3. ask the model, with the tools available
          4. no tool requested  -> that is the final answer: done
          5. run the requested tools, add their results, go to 1

        wrap up: ONE last call, tools forbidden, "answer now with what you have".
    """

    def __init__(
        self,
        *,
        llm: LLMClient,
        system: str,
        user_message: str,
        tools: ToolRegistry | None,
        limits: AgentLimits,
        counter: TokenCounter,
        prompts: PromptBundle,
        chunk_index: int,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._llm, self._system, self._tools = llm, system, tools
        self._limits, self._counter, self._prompts = limits, counter, prompts
        self._chunk = chunk_index
        self._clock = clock
        self._started = clock()
        self._seen: set[str] = set()  # exact tool calls already made (repeats are refused)
        self.messages: list[LLMMessage] = [LLMMessage(role="user", content=user_message)]
        self.steps = 0
        self.tokens_used = 0
        self.calls: list[LLMCallRecord] = []
        self.tool_records: list[ToolCallRecord] = []

    # ---- the loop ----

    async def run(self, attempt: int = 1) -> AgentTurn:
        lim = self._limits
        deadline = self._started + lim.wall_clock_seconds
        while True:
            reason = self._limit_reached(deadline)
            if reason:
                return await self._wrap_up(reason, attempt)

            compact_tool_results(self.messages, self._counter, lim.context_token_limit)
            try:
                async with asyncio.timeout(max(deadline - self._clock(), 0.001)):
                    response = await self._call(attempt, "agent_step", tool_choice="auto")
            except TimeoutError:
                self._record_error(attempt, "agent_step", "wall-clock limit hit during the call")
                return await self._wrap_up("timeout", attempt)

            self.steps += 1
            if not response.tool_calls:
                return AgentTurn(
                    response.text,
                    "final",
                    self.calls[-1],
                    truncated=response.stop_reason == "max_tokens",
                )
            await self._run_tools(response)

    def _limit_reached(self, deadline: float) -> StopReason | None:
        lim = self._limits
        if self.steps >= lim.max_steps:
            return "max_steps"
        if self._clock() >= deadline:
            return "timeout"
        # Enough budget left for THIS step AND a final answer after it? (Both are estimated
        # as: the conversation so far, plus the largest reply we allow.)
        per_call = estimate_tokens(self.messages, self._counter) + lim.max_output_tokens
        if self.tokens_used + 2 * per_call > lim.token_budget:
            return "token_budget"
        return None

    async def _run_tools(self, response: LLMResponse) -> None:
        assert self._tools is not None, "the model asked for a tool but none were offered"
        self.messages.append(response.assistant_message())
        results: list[ToolResultBlock] = []
        for index, call in enumerate(response.tool_calls):
            if index >= self._limits.max_tool_calls_per_step:
                results.append(
                    ToolResultBlock(
                        tool_use_id=call.id,
                        is_error=True,
                        content=(
                            f"too many tool calls in one step (max "
                            f"{self._limits.max_tool_calls_per_step}); this one was not run"
                        ),
                    )
                )
                continue
            block, record = await self._tools.execute(
                call, chunk_index=self._chunk, step=self.steps, seen=self._seen
            )
            results.append(block)
            self.tool_records.append(record)
        self.messages.append(LLMMessage(role="user", content=list(results)))

    # ---- wrapping up when a limit is hit ----

    async def _wrap_up(self, reason: StopReason, attempt: int) -> AgentTurn:
        """Stop exploring and get an answer from what the model has already seen. This is
        the 'return what it has' behaviour: tools are forbidden, so the model can only answer."""
        logger.warning(
            "agent_limit_hit",
            reason=reason,
            chunk=self._chunk,
            steps=self.steps,
            tokens=self.tokens_used,
        )
        self._append_user_text(self._prompts.build_finalize_message(reason))
        try:
            async with asyncio.timeout(self._limits.finalize_timeout_seconds):
                response = await self._call(attempt, "agent_final", tool_choice="none")
        except TimeoutError:
            self._record_error(attempt, "agent_final", "wrap-up call timed out")
            raise LLMError("LLM request timed out during wrap-up", retryable=True) from None
        # Tool requests are ignored here: the only thing we want is the text.
        return AgentTurn(
            response.text, reason, self.calls[-1], truncated=response.stop_reason == "max_tokens"
        )

    def _append_user_text(self, text: str) -> None:
        """Add text to the pending user turn (the last message is always a user message here,
        and the API wants roles to alternate)."""
        last = self.messages[-1]
        if last.role != "user":
            self.messages.append(LLMMessage(role="user", content=text))
        elif isinstance(last.content, str):
            last.content = f"{last.content}\n\n{text}"
        else:
            last.content = [*last.content, TextBlock(text=text)]

    # ---- the answer was unusable: ask again, inside the same limits ----

    def reject(self, answer: str, problem_message: str) -> None:
        self.messages.append(LLMMessage(role="assistant", content=answer or "(empty reply)"))
        self.messages.append(LLMMessage(role="user", content=problem_message))

    # ---- one model call ----

    async def _call(self, attempt: int, purpose: str, *, tool_choice: str) -> LLMResponse:
        specs = self._tools.specs() if self._tools else None
        started = self._clock()
        try:
            response = await self._llm.complete(
                system=self._system,
                messages=self.messages,
                max_tokens=self._limits.max_output_tokens,
                tools=specs,
                tool_choice=tool_choice,  # type: ignore[arg-type]
            )
        except LLMError as exc:
            self._record_error(attempt, purpose, str(exc), latency=self._clock() - started)
            raise
        self.tokens_used += response.input_tokens + response.output_tokens
        self.calls.append(
            LLMCallRecord(
                purpose=purpose,  # type: ignore[arg-type]
                chunk_index=self._chunk,
                attempt=attempt,
                step=self.steps + 1,  # the call being made now (steps counts finished ones)
                model=response.model,
                prompt_version=self._prompts.version,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                latency_ms=response.latency_ms,
                status="ok",
            )
        )
        return response

    def _record_error(self, attempt: int, purpose: str, error: str, latency: float = 0.0) -> None:
        self.calls.append(
            LLMCallRecord(
                purpose=purpose,  # type: ignore[arg-type]
                chunk_index=self._chunk,
                attempt=attempt,
                step=self.steps + 1,
                model=getattr(self._llm, "model", "unknown"),
                prompt_version=self._prompts.version,
                latency_ms=round(latency * 1000),
                status="error",
                error=error,
            )
        )
