import asyncio
import json
import time
from abc import ABC, abstractmethod
from typing import Any, ClassVar

import httpx
import structlog
from pydantic import BaseModel, ValidationError

from app.schemas.llm import ToolCall, ToolResultBlock, ToolSpec
from app.schemas.tools import ToolCallRecord
from app.services.redact import redact
from app.services.token_counter import TokenCounter
from app.tools.errors import ToolError
from app.tools.limits import ToolBudget

logger = structlog.get_logger()


class Tool(ABC):
    """A read-only capability the model may use. Subclasses declare their arguments as a
    pydantic model (that model is both the JSON schema the LLM sees and the validator)."""

    name: ClassVar[str]
    description: ClassVar[str]
    args_model: ClassVar[type[BaseModel]]
    max_output_chars: ClassVar[int] = 8000
    timeout_seconds: ClassVar[float] = 20.0

    @abstractmethod
    async def run(self, args: Any) -> str: ...

    def spec(self) -> ToolSpec:
        schema = self.args_model.model_json_schema()
        schema.pop("title", None)
        for prop in schema.get("properties", {}).values():
            prop.pop("title", None)
        return ToolSpec(name=self.name, description=self.description, input_schema=schema)


def truncate_output(text: str, limit: int) -> tuple[str, bool]:
    """Cut at a line boundary and SAY so, so the model knows to narrow its request."""
    if len(text) <= limit:
        return text, False
    cut = text[:limit].rsplit("\n", 1)[0] or text[:limit]
    note = (
        f"\n[output truncated: showing {len(cut)} of {len(text)} characters. "
        "Narrow the request (a smaller line range, a more specific pattern) to see the rest.]"
    )
    return cut + note, True


def _format_validation_error(tool: str, exc: ValidationError) -> str:
    problems = []
    for err in exc.errors(include_url=False, include_input=False)[:5]:
        where = ".".join(str(p) for p in err["loc"]) or "arguments"
        problems.append(f"{where}: {err['msg']}")
    return f"invalid arguments for {tool}: " + "; ".join(problems)


class ToolRegistry:
    """Everything between 'the model asked for a tool' and 'here is the result'.

    execute() NEVER raises (cancellation aside): whatever goes wrong becomes an error result
    that is sent back to the model, which can then correct itself or move on.
    """

    def __init__(self, tools: list[Tool], budget: ToolBudget, counter: TokenCounter) -> None:
        self._tools = {t.name: t for t in tools}
        self._budget = budget
        self._counter = counter

    def specs(self) -> list[ToolSpec]:
        return [t.spec() for t in self._tools.values()]

    async def execute(
        self, call: ToolCall, *, chunk_index: int, step: int, seen: set[str] | None = None
    ) -> tuple[ToolResultBlock, ToolCallRecord]:
        started = time.perf_counter()
        truncated = False
        error: str | None = None
        output = ""

        tool = self._tools.get(call.name)
        key = f"{call.name}:{json.dumps(call.input, sort_keys=True, default=str)}"
        if tool is None:
            error = f"unknown tool {call.name!r}. Available tools: {', '.join(self._tools)}"
        elif seen is not None and key in seen:
            # Same tool, same arguments: the answer is already in the conversation.
            error = "you already made this exact call; its result is earlier in the conversation"
        else:
            try:
                args = tool.args_model.model_validate(call.input)
            except ValidationError as exc:
                error = _format_validation_error(call.name, exc)
            else:
                refusal = self._budget.take()  # rate limiting; only real calls spend budget
                if refusal:
                    error = refusal
                else:
                    if seen is not None:
                        seen.add(key)
                    output, error, truncated = await self._run(tool, args)

        text = error if error is not None else output
        record = ToolCallRecord(
            chunk_index=chunk_index,
            step=step,
            tool=call.name,
            arguments=_loggable(call.input),
            output_chars=len(text),
            output_tokens=self._counter.count(text),
            is_error=error is not None,
            error=error[:300] if error else None,
            truncated=truncated,
            duration_ms=round((time.perf_counter() - started) * 1000),
        )
        # one line per call: what, with which arguments, how big. Never the output itself.
        logger.info("tool_call", **record.model_dump())
        return (
            ToolResultBlock(tool_use_id=call.id, content=text, is_error=error is not None),
            record,
        )

    async def _run(self, tool: Tool, args: Any) -> tuple[str, str | None, bool]:
        try:
            async with asyncio.timeout(tool.timeout_seconds):
                output = await tool.run(args)
        except ToolError as exc:
            return "", str(exc), False
        except TimeoutError:
            return "", f"{tool.name} timed out. Try a narrower request.", False
        except (httpx.HTTPError, ConnectionError):
            # GitHub trouble. Details stay in the logs, not in what the model sees.
            return "", "GitHub is temporarily unavailable. Try again, or answer without it.", False
        except Exception:
            logger.error("tool_crashed", tool=tool.name, exc_info=True)
            return "", f"internal error while running {tool.name}", False
        output, truncated = truncate_output(output, tool.max_output_chars)
        return output, None, truncated


def _loggable(arguments: dict[str, Any]) -> dict[str, Any]:
    """Arguments as stored and logged: secrets masked, long strings cut."""
    return {k: redact(v) if isinstance(v, str) else v for k, v in arguments.items()}
