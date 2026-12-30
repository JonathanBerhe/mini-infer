"""Pydantic schemas for the OpenAI-compatible HTTP API.

Field bounds (`max_tokens`, prompt length, stop count) protect the engine from
oversized payloads. Callers can raise the text limits at process start with
`MINI_INFER_MAX_PROMPT_CHARS` and `MINI_INFER_MAX_OUTPUT_TOKENS`.
"""

import json
import os
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MAX_PROMPT_CHARS: int = int(os.environ.get("MINI_INFER_MAX_PROMPT_CHARS", "131072"))
MAX_OUTPUT_TOKENS: int = int(os.environ.get("MINI_INFER_MAX_OUTPUT_TOKENS", "4096"))
MAX_STOP_SEQUENCES: int = 16
MAX_STOP_CHARS: int = 256
MAX_TOOLS: int = 64
MAX_MESSAGES: int = 512
MAX_CONTENT_PARTS: int = 64
MAX_TOOL_CALLS_PER_MESSAGE: int = 64

FinishReasonLiteral = Literal["stop", "length", "cancelled", "tool_calls"]
ChatRoleLiteral = Literal["system", "user", "assistant", "developer", "tool"]


def _validate_stop_field(value: str | list[str] | None) -> str | list[str] | None:
    """Reject empty, oversized, or too many stop sequences."""
    if value is None:
        return None
    items = [value] if isinstance(value, str) else value
    if len(items) > MAX_STOP_SEQUENCES:
        raise ValueError(f"stop can contain at most {MAX_STOP_SEQUENCES} sequences")
    for item in items:
        if not item:
            raise ValueError("stop sequences must be non-empty strings")
        if len(item) > MAX_STOP_CHARS:
            raise ValueError(f"each stop sequence must be at most {MAX_STOP_CHARS} characters")
    return value


def _normalize_stop(value: str | list[str] | None) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    return tuple(value)


class JsonSchemaSpec(BaseModel):
    """Schema payload for `response_format={"type": "json_schema", ...}`."""

    model_config = ConfigDict(populate_by_name=True)

    name: str = Field(min_length=1, max_length=256)
    schema_: dict[str, Any] = Field(alias="schema")
    strict: bool = True


class ResponseFormat(BaseModel):
    """Output format constraint requested by a client."""

    type: Literal["text", "json_object", "json_schema", "regex"]
    json_schema: JsonSchemaSpec | None = None
    regex: str | None = Field(default=None, max_length=MAX_PROMPT_CHARS)

    @model_validator(mode="after")
    def _check_fields_match_type(self) -> "ResponseFormat":
        if self.type == "json_schema":
            if self.json_schema is None:
                raise ValueError("json_schema is required when type is 'json_schema'")
            if self.regex is not None:
                raise ValueError("regex is only valid when type is 'regex'")
        elif self.type == "regex":
            if not self.regex:
                raise ValueError("non-empty regex is required when type is 'regex'")
            if self.json_schema is not None:
                raise ValueError("json_schema is only valid when type is 'json_schema'")
        else:
            if self.json_schema is not None:
                raise ValueError("json_schema is only valid when type is 'json_schema'")
            if self.regex is not None:
                raise ValueError("regex is only valid when type is 'regex'")
        return self


class StreamOptions(BaseModel):
    include_usage: bool = False


class CompletionRequest(BaseModel):
    model: str = Field(min_length=1, max_length=512)
    prompt: str = Field(min_length=1, max_length=MAX_PROMPT_CHARS)
    max_tokens: int = Field(default=16, ge=1, le=MAX_OUTPUT_TOKENS)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    top_k: int = Field(default=0, ge=0)
    stream: bool = False
    stream_options: StreamOptions | None = None
    stop: str | list[str] | None = None
    response_format: ResponseFormat | None = None

    @field_validator("stop")
    @classmethod
    def _validate_stop(cls, value: str | list[str] | None) -> str | list[str] | None:
        return _validate_stop_field(value)

    @property
    def stop_sequences(self) -> tuple[str, ...]:
        return _normalize_stop(self.stop)

    @property
    def include_usage(self) -> bool:
        return bool(self.stream_options is not None and self.stream_options.include_usage)


class CompletionChoice(BaseModel):
    text: str
    index: int = 0
    finish_reason: Literal["stop", "length", "cancelled"] | None = None


class CompletionUsage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class CompletionResponse(BaseModel):
    id: str
    object: Literal["text_completion"] = "text_completion"
    created: int
    model: str
    choices: list[CompletionChoice]
    usage: CompletionUsage


class CompletionChunk(BaseModel):
    id: str
    object: Literal["text_completion.chunk"] = "text_completion.chunk"
    created: int
    model: str
    choices: list[CompletionChoice]
    usage: CompletionUsage | None = None


class FunctionDefinition(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    description: str = ""
    parameters: dict[str, Any] = Field(default_factory=dict)


class ToolDefinition(BaseModel):
    type: Literal["function"] = "function"
    function: FunctionDefinition


class ToolChoiceFunction(BaseModel):
    name: str = Field(min_length=1, max_length=128)


class ToolChoiceObject(BaseModel):
    type: Literal["function"] = "function"
    function: ToolChoiceFunction


class ToolCallFunction(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    arguments: str = Field(max_length=MAX_PROMPT_CHARS)


class ToolCall(BaseModel):
    id: str = Field(min_length=1, max_length=128)
    type: Literal["function"] = "function"
    function: ToolCallFunction


class ToolCallDeltaFunction(BaseModel):
    name: str | None = None
    arguments: str | None = None


class ToolCallDelta(BaseModel):
    index: int
    id: str | None = None
    type: Literal["function"] | None = None
    function: ToolCallDeltaFunction


class ChatContentPart(BaseModel):
    type: str = Field(min_length=1, max_length=64)
    text: str = Field(default="", max_length=MAX_PROMPT_CHARS)


class ChatMessage(BaseModel):
    role: ChatRoleLiteral
    content: (
        Annotated[str, Field(max_length=MAX_PROMPT_CHARS)]
        | Annotated[list[ChatContentPart], Field(max_length=MAX_CONTENT_PARTS)]
        | None
    ) = ""
    name: str | None = Field(default=None, max_length=128)
    tool_call_id: str | None = Field(default=None, max_length=128)
    tool_calls: list[ToolCall] | None = Field(default=None, max_length=MAX_TOOL_CALLS_PER_MESSAGE)

    def text_content(self) -> str:
        """Return the plain text content of this message."""
        if self.content is None:
            return ""
        if isinstance(self.content, str):
            return self.content
        return "".join(part.text for part in self.content if part.type == "text")

    def to_template_dict(self) -> dict[str, Any]:
        """Build a message dict for Hugging Face `apply_chat_template()`."""
        msg: dict[str, Any] = {"role": self.role, "content": self.text_content()}
        if self.name is not None:
            msg["name"] = self.name
        if self.tool_call_id is not None:
            msg["tool_call_id"] = self.tool_call_id
        if self.tool_calls:
            template_calls: list[dict[str, Any]] = []
            for call in self.tool_calls:
                parsed_args: Any = call.function.arguments
                try:
                    decoded = json.loads(call.function.arguments)
                    if isinstance(decoded, dict):
                        parsed_args = decoded
                except json.JSONDecodeError:
                    pass
                template_calls.append(
                    {
                        "id": call.id,
                        "type": call.type,
                        "function": {
                            "name": call.function.name,
                            "arguments": parsed_args,
                        },
                    }
                )
            msg["tool_calls"] = template_calls
        return msg


class ChatCompletionRequest(BaseModel):
    model: str = Field(min_length=1, max_length=512)
    messages: list[ChatMessage] = Field(min_length=1, max_length=MAX_MESSAGES)
    max_tokens: int = Field(default=16, ge=1, le=MAX_OUTPUT_TOKENS)
    max_completion_tokens: int | None = Field(default=None, ge=1, le=MAX_OUTPUT_TOKENS)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    top_k: int = Field(default=0, ge=0)
    stream: bool = False
    stream_options: StreamOptions | None = None
    stop: str | list[str] | None = None
    tools: list[ToolDefinition] | None = Field(default=None, max_length=MAX_TOOLS)
    tool_choice: Literal["none", "auto", "required"] | ToolChoiceObject | None = None
    response_format: ResponseFormat | None = None
    enable_thinking: bool | None = None

    @field_validator("stop")
    @classmethod
    def _validate_stop(cls, value: str | list[str] | None) -> str | list[str] | None:
        return _validate_stop_field(value)

    @model_validator(mode="after")
    def _check_total_message_length(self) -> "ChatCompletionRequest":
        total_chars = 0
        for message in self.messages:
            if isinstance(message.content, str):
                total_chars += len(message.content)
            elif isinstance(message.content, list):
                total_chars += sum(len(part.type) + len(part.text) for part in message.content)
            total_chars += len(message.name or "") + len(message.tool_call_id or "")
            if message.tool_calls:
                total_chars += sum(
                    len(call.id)
                    + len(call.type)
                    + len(call.function.name)
                    + len(call.function.arguments)
                    for call in message.tool_calls
                )
        if self.tools:
            total_chars += len(json.dumps([t.model_dump() for t in self.tools]))
        if total_chars > MAX_PROMPT_CHARS:
            raise ValueError(f"total message length must be at most {MAX_PROMPT_CHARS} characters")
        if isinstance(self.tool_choice, ToolChoiceObject):
            declared = {t.function.name for t in (self.tools or [])}
            if self.tool_choice.function.name not in declared:
                raise ValueError(
                    f"tool_choice function {self.tool_choice.function.name!r} is not in tools"
                )
        return self

    def active_tools(self) -> list[dict[str, Any]]:
        """Return tool dicts active for this request, honoring `tool_choice`."""
        if not self.tools or self.tool_choice == "none":
            return []
        if isinstance(self.tool_choice, ToolChoiceObject):
            target = self.tool_choice.function.name
            return [t.model_dump() for t in self.tools if t.function.name == target]
        return [t.model_dump() for t in self.tools]

    @property
    def stop_sequences(self) -> tuple[str, ...]:
        return _normalize_stop(self.stop)

    @property
    def effective_max_tokens(self) -> int:
        if self.max_completion_tokens is not None:
            return self.max_completion_tokens
        return self.max_tokens

    @property
    def include_usage(self) -> bool:
        return bool(self.stream_options is not None and self.stream_options.include_usage)


class ChatCompletionMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str | None = None
    tool_calls: list[ToolCall] | None = None


class ChatCompletionChoice(BaseModel):
    index: int = 0
    message: ChatCompletionMessage
    finish_reason: FinishReasonLiteral | None = None


class ChatCompletionResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionChoice]
    usage: CompletionUsage


class ChatCompletionDelta(BaseModel):
    role: Literal["assistant"] | None = None
    content: str | None = None
    tool_calls: list[ToolCallDelta] | None = None


class ChatCompletionChunkChoice(BaseModel):
    index: int = 0
    delta: ChatCompletionDelta
    finish_reason: FinishReasonLiteral | None = None


class ChatCompletionChunk(BaseModel):
    id: str
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int
    model: str
    choices: list[ChatCompletionChunkChoice]
    usage: CompletionUsage | None = None
