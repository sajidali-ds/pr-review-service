from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field

# --- message content. A plain string is a text-only message; a list of blocks is what tool
#     use needs: the model's tool requests and our results go back and forth as blocks. ---


class TextBlock(BaseModel):
    type: Literal["text"] = "text"
    text: str


class ToolUseBlock(BaseModel):
    """The model asking us to run a tool."""

    type: Literal["tool_use"] = "tool_use"
    id: str
    name: str
    input: dict[str, Any]


class ToolResultBlock(BaseModel):
    """Our answer to one ToolUseBlock (matched by tool_use_id)."""

    type: Literal["tool_result"] = "tool_result"
    tool_use_id: str
    content: str
    is_error: bool = False


ContentBlock = Annotated[TextBlock | ToolUseBlock | ToolResultBlock, Field(discriminator="type")]


class LLMMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str | list[ContentBlock]


class ToolSpec(BaseModel):
    """What the model is told about a tool: its name, what it does, and its JSON schema."""

    name: str
    description: str
    input_schema: dict[str, Any]


class ToolCall(BaseModel):
    id: str
    name: str
    input: dict[str, Any]


class LLMResponse(BaseModel):
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: int
    stop_reason: str | None = None  # "end_turn", "max_tokens", "tool_use", ...
    tool_calls: list[ToolCall] = Field(default_factory=list)

    def assistant_message(self) -> LLMMessage:
        """This response as a message we can append to the conversation. If the model asked
        for tools, the tool_use blocks MUST be kept: the next message answers them."""
        if not self.tool_calls:
            return LLMMessage(role="assistant", content=self.text or "(empty reply)")
        blocks: list[ContentBlock] = [TextBlock(text=self.text)] if self.text else []
        blocks += [ToolUseBlock(id=c.id, name=c.name, input=c.input) for c in self.tool_calls]
        return LLMMessage(role="assistant", content=blocks)


class LLMCallRecord(BaseModel):
    """One row of the future llm_calls table: what was called, with what, and how it went."""

    purpose: Literal["review", "review_retry", "agent_step", "agent_final"]
    chunk_index: int
    attempt: int
    model: str
    prompt_version: str
    step: int = 1  # position inside an agent loop (1 for single-pass calls)
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    status: Literal["ok", "invalid_output", "error"]
    error: str | None = None
