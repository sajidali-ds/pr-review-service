"""Groq Chat Completions wire contract tests using httpx MockTransport."""

import json

import httpx
import pytest

from app.clients.llm.base import LLMError
from app.clients.llm.factory import create_llm_client
from app.clients.llm.groq_client import GroqLLMClient
from app.config import Settings
from app.schemas.llm import (
    LLMMessage,
    TextBlock,
    ToolResultBlock,
    ToolSpec,
    ToolUseBlock,
)

MESSAGES = [LLMMessage(role="user", content="hi")]


def ok_body(text: str = "[]") -> dict:
    return {
        "id": "chatcmpl_1",
        "object": "chat.completion",
        "model": "openai/gpt-oss-120b",
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
        ],
        "usage": {"prompt_tokens": 123, "completion_tokens": 45, "total_tokens": 168},
    }


def make_client(handler) -> tuple[GroqLLMClient, list[httpx.Request]]:
    requests: list[httpx.Request] = []

    def recording_handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    sdk = httpx.AsyncClient(transport=httpx.MockTransport(recording_handler), timeout=12.0)
    return GroqLLMClient("gsk-test-key", "openai/gpt-oss-120b", client=sdk, max_retries=0), requests


async def test_successful_call_maps_text_tokens_model_and_latency():
    client, requests = make_client(lambda r: httpx.Response(200, json=ok_body("[1]")))
    result = await client.complete(system="be careful", messages=MESSAGES, max_tokens=500)

    assert result.text == "[1]"
    assert (result.input_tokens, result.output_tokens) == (123, 45)
    assert result.model == "openai/gpt-oss-120b" and result.stop_reason == "end_turn"
    assert result.latency_ms >= 0

    (request,) = requests
    sent = json.loads(request.content)
    assert sent["model"] == "openai/gpt-oss-120b" and sent["max_completion_tokens"] == 500
    assert sent["messages"][0] == {"role": "user", "content": "be careful\n\nhi"}
    assert sent["include_reasoning"] is False
    assert request.headers["authorization"] == "Bearer gsk-test-key"
    assert request.url.path == "/openai/v1/chat/completions"


async def test_text_content_is_mapped():
    body = ok_body("[1,2]")
    client, _ = make_client(lambda r: httpx.Response(200, json=body))
    assert (await client.complete(system="s", messages=MESSAGES, max_tokens=5)).text == "[1,2]"


@pytest.mark.parametrize(
    ("status", "retryable"),
    [(401, False), (400, False), (404, False), (429, True), (500, True), (529, True)],
)
async def test_http_errors_become_llm_errors(status, retryable):
    error = {"error": {"message": "secret details"}}
    client, _ = make_client(lambda r: httpx.Response(status, json=error))
    with pytest.raises(LLMError) as exc:
        await client.complete(system="s", messages=MESSAGES, max_tokens=5)
    assert exc.value.retryable is retryable
    assert str(status) in str(exc.value)
    assert "gsk-test-key" not in str(exc.value) and "secret details" not in str(exc.value)


async def test_timeout_becomes_a_retryable_llm_error():
    def slow(request):
        raise httpx.ReadTimeout("slow", request=request)

    client, _ = make_client(slow)
    with pytest.raises(LLMError, match="timed out") as exc:
        await client.complete(system="s", messages=MESSAGES, max_tokens=5)
    assert exc.value.retryable


async def test_connection_failure_becomes_a_retryable_llm_error():
    def down(request):
        raise httpx.ConnectError("no route", request=request)

    client, _ = make_client(down)
    with pytest.raises(LLMError, match="connect") as exc:
        await client.complete(system="s", messages=MESSAGES, max_tokens=5)
    assert exc.value.retryable


def test_real_client_is_built_with_a_strict_timeout():
    llm = GroqLLMClient("gsk-x", "m", timeout_seconds=12.0, max_retries=1)
    assert llm._client.timeout.read == 12.0 and llm._client.timeout.connect == 5.0
    assert llm.max_retries == 1


def _github_env(monkeypatch):
    values = {"GITHUB_APP_ID": "1", "GITHUB_PRIVATE_KEY_PATH": "k", "GITHUB_WEBHOOK_SECRET": "s"}
    for name, value in values.items():
        monkeypatch.setenv(name, value)


def test_factory_requires_an_api_key(monkeypatch):
    _github_env(monkeypatch)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        create_llm_client(Settings(_env_file=None))


def test_factory_builds_the_configured_model(monkeypatch):
    _github_env(monkeypatch)
    llm = create_llm_client(Settings(_env_file=None, groq_api_key="gsk-x", llm_model="m-1"))
    assert llm.model == "m-1"


# ---------- tool use ----------

READ_FILE = ToolSpec(
    name="read_file",
    description="Read a file",
    input_schema={
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
    },
)


def tool_use_body() -> dict:
    body = ok_body("Let me look.")
    body["choices"][0]["message"]["tool_calls"] = [
        {
            "id": "toolu_1",
            "type": "function",
            "function": {"name": "read_file", "arguments": '{"path":"a.py"}'},
        },
        {
            "id": "toolu_2",
            "type": "function",
            "function": {"name": "grep_repo", "arguments": '{"pattern":"x"}'},
        },
    ]
    body["choices"][0]["finish_reason"] = "tool_calls"
    return body


async def test_tool_definitions_and_choice_are_sent():
    client, requests = make_client(lambda r: httpx.Response(200, json=ok_body()))
    await client.complete(system="s", messages=MESSAGES, max_tokens=5, tools=[READ_FILE])
    sent = json.loads(requests[0].content)
    assert sent["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file",
                "parameters": READ_FILE.input_schema,
            },
        }
    ]
    assert sent["tool_choice"] == "auto"


async def test_tool_choice_none_is_passed_through_for_the_wrap_up_call():
    client, requests = make_client(lambda r: httpx.Response(200, json=ok_body()))
    await client.complete(
        system="s", messages=MESSAGES, max_tokens=5, tools=[READ_FILE], tool_choice="none"
    )
    assert json.loads(requests[0].content)["tool_choice"] == "none"


async def test_without_tools_neither_tools_nor_tool_choice_is_sent():
    client, requests = make_client(lambda r: httpx.Response(200, json=ok_body()))
    await client.complete(system="s", messages=MESSAGES, max_tokens=5)
    sent = json.loads(requests[0].content)
    assert "tools" not in sent and "tool_choice" not in sent


async def test_tool_requests_in_the_response_are_parsed():
    client, _ = make_client(lambda r: httpx.Response(200, json=tool_use_body()))
    result = await client.complete(system="s", messages=MESSAGES, max_tokens=5, tools=[READ_FILE])
    assert result.stop_reason == "tool_use" and result.text == "Let me look."
    assert [(c.id, c.name, c.input) for c in result.tool_calls] == [
        ("toolu_1", "read_file", {"path": "a.py"}),
        ("toolu_2", "grep_repo", {"pattern": "x"}),
    ]


async def test_a_conversation_with_tool_blocks_is_serialised_in_the_apis_format():
    messages = [
        LLMMessage(role="user", content="Review this."),
        LLMMessage(
            role="assistant",
            content=[
                TextBlock(text="Checking."),
                ToolUseBlock(id="toolu_1", name="read_file", input={"path": "a.py"}),
            ],
        ),
        LLMMessage(
            role="user",
            content=[
                ToolResultBlock(tool_use_id="toolu_1", content="1 | x = 1", is_error=False),
                TextBlock(text="You are out of steps."),
            ],
        ),
    ]
    client, requests = make_client(lambda r: httpx.Response(200, json=ok_body()))
    await client.complete(system="s", messages=messages, max_tokens=5, tools=[READ_FILE])
    sent = json.loads(requests[0].content)["messages"]
    assert sent[0] == {"role": "user", "content": "s\n\nReview this."}
    assert sent[1]["role"] == "assistant"
    assert sent[1]["tool_calls"][0]["function"]["name"] == "read_file"
    assert sent[2] == {"role": "tool", "tool_call_id": "toolu_1", "content": "1 | x = 1"}
    assert sent[3] == {"role": "user", "content": "You are out of steps."}
