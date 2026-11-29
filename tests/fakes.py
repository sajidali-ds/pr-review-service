import asyncio
from dataclasses import dataclass, field

from app.schemas.llm import LLMMessage, LLMResponse, ToolCall, ToolSpec

_counter = 0


def tool_use(name: str, **arguments) -> ToolCall:
    """A tool request as the model would make it. Ids are unique across the test run."""
    global _counter
    _counter += 1
    return ToolCall(id=f"toolu_{_counter}", name=name, input=arguments)


@dataclass
class ToolReply:
    """A scripted reply in which the model asks for tools (instead of answering)."""

    calls: list[ToolCall]
    text: str = ""


def tool_reply(*calls: ToolCall, text: str = "") -> ToolReply:
    return ToolReply(list(calls), text)


@dataclass
class Slow:
    """Wrap a scripted reply so it takes `seconds` to arrive."""

    seconds: float
    reply: object = field(default="[]")


class FakeLLM:
    """Plays back scripted replies. A reply is a string, a (text, stop_reason) tuple, a
    ToolReply, a Slow(...) wrapper, or an LLMError to raise. Every call is recorded (with a
    COPY of the messages, because the agent edits its conversation as it goes)."""

    model = "fake-model"

    def __init__(self, replies: list, tokens: tuple[int, int] = (100, 20)) -> None:
        self._replies = list(replies)
        self._tokens = tokens
        self.calls: list[dict] = []

    async def complete(
        self,
        *,
        system: str,
        messages: list[LLMMessage],
        max_tokens: int,
        tools: list[ToolSpec] | None = None,
        tool_choice: str = "auto",
    ) -> LLMResponse:
        self.calls.append(
            {
                "system": system,
                "messages": [m.model_copy(deep=True) for m in messages],
                "max_tokens": max_tokens,
                "tools": tools,
                "tool_choice": tool_choice,
            }
        )
        reply = self._replies.pop(0)
        if isinstance(reply, Slow):
            await asyncio.sleep(reply.seconds)
            reply = reply.reply
        if isinstance(reply, Exception):
            raise reply
        calls: list[ToolCall] = []
        if isinstance(reply, ToolReply):
            text, stop, calls = reply.text, "tool_use", reply.calls
        elif isinstance(reply, tuple):
            text, stop = reply
        else:
            text, stop = reply, "end_turn"
        return LLMResponse(
            text=text,
            model="fake-model-1",
            input_tokens=self._tokens[0],
            output_tokens=self._tokens[1],
            latency_ms=5,
            stop_reason=stop,
            tool_calls=calls,
        )
