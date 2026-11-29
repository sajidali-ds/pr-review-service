"""Groq Chat Completions client implementing the application's provider-neutral LLM protocol."""

import asyncio
import json
import time
from typing import Any, Literal

import httpx

from app.clients.llm.base import LLMError
from app.clients.rate_limit import retry_after_seconds
from app.schemas.llm import (
    LLMMessage,
    LLMResponse,
    TextBlock,
    ToolCall,
    ToolResultBlock,
    ToolSpec,
    ToolUseBlock,
)

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"


def _messages(system: str, messages: list[LLMMessage]) -> list[dict[str, Any]]:
    """Convert internal tool blocks to OpenAI-compatible messages.

    Groq's GPT-OSS guidance recommends putting instructions in a user message rather than a
    system role. The application's system prompt is therefore prepended to the first user turn.
    """
    result: list[dict[str, Any]] = []
    instructions_pending = system
    for message in messages:
        if isinstance(message.content, str):
            content = message.content
            if message.role == "user" and instructions_pending:
                content = f"{instructions_pending}\n\n{content}"
                instructions_pending = ""
            result.append({"role": message.role, "content": content})
            continue

        text_parts = [b.text for b in message.content if isinstance(b, TextBlock)]
        tool_uses = [b for b in message.content if isinstance(b, ToolUseBlock)]
        tool_results = [b for b in message.content if isinstance(b, ToolResultBlock)]
        if message.role == "assistant":
            item: dict[str, Any] = {
                "role": "assistant",
                "content": "\n".join(text_parts) or None,
            }
            if tool_uses:
                item["tool_calls"] = [
                    {
                        "id": block.id,
                        "type": "function",
                        "function": {
                            "name": block.name,
                            "arguments": json.dumps(block.input, separators=(",", ":")),
                        },
                    }
                    for block in tool_uses
                ]
            result.append(item)
        else:
            for block in tool_results:
                content = f"Tool error: {block.content}" if block.is_error else block.content
                result.append(
                    {
                        "role": "tool",
                        "tool_call_id": block.tool_use_id,
                        "content": content,
                    }
                )
            if text_parts:
                content = "\n".join(text_parts)
                if instructions_pending:
                    content = f"{instructions_pending}\n\n{content}"
                    instructions_pending = ""
                result.append({"role": "user", "content": content})
    if instructions_pending:
        result.insert(0, {"role": "user", "content": instructions_pending})
    return result


class GroqLLMClient:
    """LLMClient backed by Groq's OpenAI-compatible Chat Completions endpoint."""

    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        timeout_seconds: float = 60.0,
        max_retries: int = 2,
        temperature: float | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.max_retries = max_retries
        self._overall_timeout = timeout_seconds * (max_retries + 1) + 5.0
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds, connect=min(5.0, timeout_seconds)),
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        )
        if client is not None:
            self._client.headers.update(
                {
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                }
            )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def complete(
        self,
        *,
        system: str,
        messages: list[LLMMessage],
        max_tokens: int,
        tools: list[ToolSpec] | None = None,
        tool_choice: Literal["auto", "none"] = "auto",
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": _messages(system, messages),
            "max_completion_tokens": max_tokens,
        }
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.input_schema,
                    },
                }
                for tool in tools
            ]
            payload["tool_choice"] = tool_choice
        if self.model.startswith("openai/gpt-oss-"):
            # GPT-OSS exposes reasoning separately by default; do not return it to the app.
            payload["include_reasoning"] = False

        started = time.perf_counter()
        try:
            async with asyncio.timeout(self._overall_timeout):
                response = None
                for attempt in range(self.max_retries + 1):
                    try:
                        response = await self._client.post(GROQ_API_URL, json=payload)
                        if response.status_code in (408, 429) or response.status_code >= 500:
                            if attempt < self.max_retries:
                                delay = retry_after_seconds(response.headers)
                                backoff = delay if delay is not None else 0.5 * (2**attempt)
                                await asyncio.sleep(min(backoff, 5.0))
                                continue
                        response.raise_for_status()
                        break
                    except (httpx.TimeoutException, httpx.TransportError):
                        if attempt >= self.max_retries:
                            raise
                        await asyncio.sleep(min(0.5 * (2**attempt), 5.0))
                assert response is not None
                data = response.json()
        except TimeoutError as exc:
            raise LLMError("LLM request timed out", retryable=True) from exc
        except httpx.TimeoutException as exc:
            raise LLMError("LLM request timed out", retryable=True) from exc
        except httpx.TransportError as exc:
            raise LLMError("could not connect to the Groq API", retryable=True) from exc
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            raise LLMError(
                f"LLM API returned HTTP {status}",
                retryable=(status in (408, 429) or status >= 500),
                retry_after=retry_after_seconds(exc.response.headers),
            ) from exc
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError("Groq API returned an invalid response", retryable=False) from exc

        try:
            choice = data["choices"][0]
            message = choice["message"]
            text = message.get("content") or ""
            tool_calls = []
            for call in message.get("tool_calls") or []:
                raw_args = call["function"].get("arguments") or "{}"
                parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                tool_calls.append(
                    ToolCall(
                        id=call["id"],
                        name=call["function"]["name"],
                        input=dict(parsed),
                    )
                )
            usage = data.get("usage") or {}
            finish = choice.get("finish_reason")
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise LLMError("Groq API returned an invalid response", retryable=False) from exc

        stop_reason = {
            "stop": "end_turn",
            "length": "max_tokens",
            "tool_calls": "tool_use",
        }.get(finish, finish)
        return LLMResponse(
            text=text,
            tool_calls=tool_calls,
            model=data.get("model", self.model),
            input_tokens=int(usage.get("prompt_tokens", 0)),
            output_tokens=int(usage.get("completion_tokens", 0)),
            latency_ms=round((time.perf_counter() - started) * 1000),
            stop_reason=stop_reason,
        )
