import json

from app.schemas.llm import LLMMessage, TextBlock, ToolResultBlock, ToolUseBlock
from app.services.token_counter import TokenCounter

ELIDED_PREFIX = "[output elided to save context"


def estimate_tokens(messages: list[LLMMessage], counter: TokenCounter) -> int:
    """A cheap estimate of how big the conversation is (the API's own usage numbers are what
    the budget is charged with; this is only for deciding what to shrink)."""
    total = 0
    for message in messages:
        if isinstance(message.content, str):
            total += counter.count(message.content)
            continue
        for block in message.content:
            if isinstance(block, TextBlock):
                total += counter.count(block.text)
            elif isinstance(block, ToolUseBlock):
                total += counter.count(block.name) + counter.count(json.dumps(block.input))
            elif isinstance(block, ToolResultBlock):
                total += counter.count(block.content)
    return total


def compact_tool_results(messages: list[LLMMessage], counter: TokenCounter, limit: int) -> int:
    """Keep the conversation under `limit` tokens by replacing the OLDEST tool outputs with a
    one-line stub saying what they were. Returns how many were elided.

    Why elide instead of summarise with the LLM: it is free, instant and predictable, and
    nothing is lost for good: the stub names the call, so the model can simply repeat it.
    The task itself (the first message with the diff) and the newest tool results are never
    touched.
    """
    if estimate_tokens(messages, counter) <= limit:
        return 0

    calls: dict[str, str] = {}  # tool_use_id -> "read_file(path='a.py', start=1)"
    for message in messages:
        if message.role == "assistant" and isinstance(message.content, list):
            for block in message.content:
                if isinstance(block, ToolUseBlock):
                    args = ", ".join(f"{k}={v!r}" for k, v in block.input.items())
                    calls[block.id] = f"{block.name}({args[:120]})"

    last_results_index = max(
        (
            i
            for i, m in enumerate(messages)
            if isinstance(m.content, list)
            and any(isinstance(b, ToolResultBlock) for b in m.content)
        ),
        default=-1,
    )
    elided = 0
    for index, message in enumerate(messages):
        if index >= last_results_index or not isinstance(message.content, list):
            continue  # never touch the newest tool results
        for block in message.content:
            if isinstance(block, ToolResultBlock) and not block.content.startswith(ELIDED_PREFIX):
                what = calls.get(block.tool_use_id, "an earlier tool call")
                block.content = (
                    f"{ELIDED_PREFIX}: {len(block.content)} characters from {what}. "
                    "Call the tool again if you still need it.]"
                )
                elided += 1
                if estimate_tokens(messages, counter) <= limit:
                    return elided
    return elided
