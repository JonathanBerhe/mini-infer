"""Pydantic schemas for the OpenAI-compatible HTTP API.

Field bounds (`max_tokens`, prompt length, stop count) protect the engine from
oversized payloads. Callers can raise the text limits at process start with
`MINI_INFER_MAX_PROMPT_CHARS` and `MINI_INFER_MAX_OUTPUT_TOKENS`.
"""

import os
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MAX_PROMPT_CHARS: int = int(os.environ.get("MINI_INFER_MAX_PROMPT_CHARS", "131072"))
MAX_OUTPUT_TOKENS: int = int(os.environ.get("MINI_INFER_MAX_OUTPUT_TOKENS", "4096"))
MAX_STOP_SEQUENCES: int = 16
MAX_STOP_CHARS: int = 256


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


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "developer"]
    content: str = Field(max_length=MAX_PROMPT_CHARS)


class ChatCompletionRequest(BaseModel):
    model: str = Field(min_length=1, max_length=512)
    messages: list[ChatMessage] = Field(min_length=1)
    max_tokens: int = Field(default=16, ge=1, le=MAX_OUTPUT_TOKENS)
    max_completion_tokens: int | None = Field(default=None, ge=1, le=MAX_OUTPUT_TOKENS)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    top_k: int = Field(default=0, ge=0)
    stream: bool = False
    stream_options: StreamOptions | None = None
    stop: str | list[str] | None = None
    response_format: ResponseFormat | None = None
    enable_thinking: bool | None = None

    @field_validator("stop")
    @classmethod
    def _validate_stop(cls, value: str | list[str] | None) -> str | list[str] | None:
        return _validate_stop_field(value)

    @model_validator(mode="after")
    def _check_total_message_length(self) -> "ChatCompletionRequest":
        total = sum(len(message.content) for message in self.messages)
        if total > MAX_PROMPT_CHARS:
            raise ValueError(f"total message length must be at most {MAX_PROMPT_CHARS} characters")
        return self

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
    content: str


class ChatCompletionChoice(BaseModel):
    index: int = 0
    message: ChatCompletionMessage
    finish_reason: Literal["stop", "length", "cancelled"] | None = None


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


class ChatCompletionChunkChoice(BaseModel):
    index: int = 0
    delta: ChatCompletionDelta
    finish_reason: Literal["stop", "length", "cancelled"] | None = None


class ChatCompletionChunk(BaseModel):
    id: str
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int
    model: str
    choices: list[ChatCompletionChunkChoice]
    usage: CompletionUsage | None = None
