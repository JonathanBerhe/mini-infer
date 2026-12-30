"""Unit tests for OpenAI `tools`, `tool_choice`, and `tool_calls` (ADR-070)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from mini_infer.api.overload import OverloadPolicy
from mini_infer.api.schemas import ChatCompletionRequest
from mini_infer.api.server import app
from mini_infer.api.tool_parser import (
    StreamingToolCallParser,
    parse_tool_calls,
    tool_parser_from_env,
)
from mini_infer.engine.tokenizer import Tokenizer
from mini_infer.scheduler.request_state import (
    GenerationStep,
    Request,
    RequestHandle,
    RunningRequest,
    StepQueue,
)

WEATHER_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Return weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}

TIME_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "get_time",
        "description": "Return local time for a timezone.",
        "parameters": {
            "type": "object",
            "properties": {"tz": {"type": "string"}},
            "required": ["tz"],
        },
    },
}


class _StubHFToolTokenizer:
    def __init__(self) -> None:
        self.chat_template = "dummy"
        self.last_messages: list[dict[str, Any]] | None = None
        self.last_kwargs: dict[str, Any] | None = None

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        **kwargs: Any,
    ) -> list[int]:
        assert tokenize is True
        assert add_generation_prompt is True
        self.last_messages = messages
        self.last_kwargs = kwargs
        return [1, 2, 3, 4]


class _RecordingToolTokenizer:
    def __init__(self) -> None:
        self.calls: list[tuple[list[dict[str, Any]], list[dict[str, Any]] | None]] = []

    def has_chat_template(self) -> bool:
        return True

    def encode_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        enable_thinking: bool | None = None,
    ) -> list[int]:
        self.calls.append((messages, tools))
        return [11, 12, 13, 14]


class _ScriptedScheduler:
    def __init__(self, steps: list[GenerationStep], *, tokenizer: Any) -> None:
        self._steps = steps
        self.tokenizer = tokenizer
        self.is_running = True
        self.submitted: list[Request] = []

    def submit(self, request: Request) -> RequestHandle:
        self.submitted.append(request)
        q: StepQueue = StepQueue(maxsize=64)
        generated: list[int] = []
        for step in self._steps:
            generated.extend(range(step.num_tokens))
            q.put(step)
        running = RunningRequest(
            request=request,
            output_queue=q,
            prompt_token_ids=list(request.prompt_token_ids or [1, 2]),
            tokens_generated=generated,
        )
        return RequestHandle(running)


@pytest.fixture
def restore_app_state() -> Iterator[None]:
    saved = dict(app.state._state)
    yield
    app.state._state.clear()
    app.state._state.update(saved)


def _mount(scheduler: _ScriptedScheduler, *, parser: str = "auto") -> TestClient:
    app.state.scheduler = scheduler
    app.state.served_model_name = "qwen-coder"
    app.state.overload_policy = OverloadPolicy()
    app.state.overload_rejections = 0
    app.state.tool_call_parser = parser
    if hasattr(app.state, "tokenizer"):
        delattr(app.state, "tokenizer")
    return TestClient(app)


def _parse_sse(response: Any) -> tuple[list[dict[str, Any]], bool]:
    chunks: list[dict[str, Any]] = []
    saw_done = False
    for raw_line in response.iter_lines():
        line = raw_line.strip()
        if not line.startswith("data: "):
            continue
        payload = line[len("data: ") :]
        if payload == "[DONE]":
            saw_done = True
            break
        chunks.append(json.loads(payload))
    return chunks, saw_done


def test_tokenizer_encode_messages_forwards_tools_and_tool_history() -> None:
    hf = _StubHFToolTokenizer()
    tok = Tokenizer(hf)  # type: ignore[arg-type]
    messages = [
        {"role": "user", "content": "Weather in Paris?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": {"city": "Paris"}},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "name": "get_weather", "content": "20C sunny"},
    ]
    ids = tok.encode_messages(messages, tools=[WEATHER_TOOL])
    assert ids == [1, 2, 3, 4]
    assert hf.last_messages == messages
    assert hf.last_kwargs == {"tools": [WEATHER_TOOL]}


def test_chat_schema_tool_choice_validation_and_filtering() -> None:
    req_named = ChatCompletionRequest(
        model="qwen",
        messages=[{"role": "user", "content": "weather"}],  # type: ignore[list-item]
        tools=[WEATHER_TOOL, TIME_TOOL],  # type: ignore[list-item]
        tool_choice={"type": "function", "function": {"name": "get_time"}},  # type: ignore[arg-type]
    )
    assert [t["function"]["name"] for t in req_named.active_tools()] == ["get_time"]

    req_none = ChatCompletionRequest(
        model="qwen",
        messages=[{"role": "user", "content": "weather"}],  # type: ignore[list-item]
        tools=[WEATHER_TOOL],  # type: ignore[list-item]
        tool_choice="none",
    )
    assert req_none.active_tools() == []

    with pytest.raises(ValidationError, match="not in tools"):
        ChatCompletionRequest(
            model="qwen",
            messages=[{"role": "user", "content": "weather"}],  # type: ignore[list-item]
            tools=[WEATHER_TOOL],  # type: ignore[list-item]
            tool_choice={"type": "function", "function": {"name": "unknown_fn"}},  # type: ignore[arg-type]
        )


def test_tool_parser_formats_and_malformed_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MINI_INFER_TOOL_CALL_PARSER", raising=False)
    assert tool_parser_from_env() == "auto"
    monkeypatch.setenv("MINI_INFER_TOOL_CALL_PARSER", "hermes")
    assert tool_parser_from_env() == "hermes"
    monkeypatch.setenv("MINI_INFER_TOOL_CALL_PARSER", "invalid")
    with pytest.raises(ValueError, match="MINI_INFER_TOOL_CALL_PARSER"):
        tool_parser_from_env()

    # Hermes parallel tool calls with prose prefix.
    hermes_text = (
        'Checking now.\n<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}'
        '</tool_call>\n<tool_call>{"name": "get_time", "arguments": {"tz": "CET"}}</tool_call>'
    )
    parsed = parse_tool_calls(hermes_text, allowed_names={"get_weather", "get_time"})
    assert parsed.content == "Checking now."
    assert [c.function.name for c in parsed.tool_calls] == ["get_weather", "get_time"]
    assert json.loads(parsed.tool_calls[0].function.arguments) == {"city": "Paris"}

    # Mistral format.
    mistral_text = '[TOOL_CALLS][{"name": "get_weather", "arguments": {"city": "Turin"}}]'
    parsed_m = parse_tool_calls(mistral_text, allowed_names={"get_weather"})
    assert parsed_m.content is None
    assert len(parsed_m.tool_calls) == 1
    assert json.loads(parsed_m.tool_calls[0].function.arguments) == {"city": "Turin"}

    # Raw JSON with Llama `parameters` alias inside a fence.
    raw_json = '```json\n{"name": "get_weather", "parameters": {"city": "Rome"}}\n```'
    parsed_j = parse_tool_calls(raw_json, allowed_names={"get_weather"})
    assert parsed_j.content is None
    assert len(parsed_j.tool_calls) == 1
    assert json.loads(parsed_j.tool_calls[0].function.arguments) == {"city": "Rome"}

    # Undeclared tool name or malformed JSON stays plain content.
    bad = '<tool_call>{"name": "rm_rf", "arguments": {}}</tool_call>'
    parsed_bad = parse_tool_calls(bad, allowed_names={"get_weather"})
    assert parsed_bad.tool_calls == []
    assert parsed_bad.content == bad


def test_streaming_tool_parser_splits_tags_and_preserves_prose() -> None:
    parser = StreamingToolCallParser(allowed_names={"get_weather", "get_time"})
    chunks = [
        "Let me check <tool_",
        'call>{"name": "get_weather", ',
        '"arguments": {"city": "Paris"}}</tool_call>\n<tool_call>',
        '{"name": "get_time", "arguments": {"tz": "UTC"}}</tool_call>',
    ]
    out_text: list[str] = []
    out_calls = []
    for piece in chunks:
        text_delta, call_deltas = parser.push(piece)
        if text_delta:
            out_text.append(text_delta)
        out_calls.extend(call_deltas)
    tail_text, tail_calls = parser.finish()
    if tail_text:
        out_text.append(tail_text)
    out_calls.extend(tail_calls)

    assert "".join(out_text) == "Let me check "
    assert [c.index for c in out_calls] == [0, 1]
    assert [c.function.name for c in out_calls] == ["get_weather", "get_time"]
    assert parser.has_tool_calls is True


def test_chat_completions_non_stream_tool_calls_and_tool_choice_none(
    restore_app_state: None,
) -> None:
    tok = _RecordingToolTokenizer()
    tool_output = '<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>'
    scheduler = _ScriptedScheduler(
        [
            GenerationStep(text=tool_output, num_tokens=5),
            GenerationStep(text="", finish_reason="stop"),
        ],
        tokenizer=tok,
    )
    client = _mount(scheduler)

    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "qwen-coder",
            "messages": [{"role": "user", "content": "Weather in Paris?"}],
            "tools": [WEATHER_TOOL],
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["choices"][0]["finish_reason"] == "tool_calls"
    msg = body["choices"][0]["message"]
    assert msg["content"] is None
    assert len(msg["tool_calls"]) == 1
    assert msg["tool_calls"][0]["id"].startswith("call_")
    assert msg["tool_calls"][0]["function"]["name"] == "get_weather"
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"city": "Paris"}
    assert tok.calls[0][1] == [WEATHER_TOOL]

    # With tool_choice="none", tools are omitted from template and tags stay plain content.
    scheduler2 = _ScriptedScheduler(
        [
            GenerationStep(text=tool_output, num_tokens=5),
            GenerationStep(text="", finish_reason="stop"),
        ],
        tokenizer=tok,
    )
    client2 = _mount(scheduler2)
    resp_none = client2.post(
        "/v1/chat/completions",
        json={
            "model": "qwen-coder",
            "messages": [{"role": "user", "content": "Weather in Paris?"}],
            "tools": [WEATHER_TOOL],
            "tool_choice": "none",
        },
    )
    assert resp_none.status_code == 200
    body_none = resp_none.json()
    assert body_none["choices"][0]["finish_reason"] == "stop"
    assert "tool_calls" not in body_none["choices"][0]["message"]
    assert body_none["choices"][0]["message"]["content"] == tool_output
    assert tok.calls[1][1] is None


def test_chat_completions_stream_tool_calls_with_usage(restore_app_state: None) -> None:
    tok = _RecordingToolTokenizer()
    scheduler = _ScriptedScheduler(
        [
            GenerationStep(text="Looking up <tool_", num_tokens=2),
            GenerationStep(text='call>{"name": "get_weather", ', num_tokens=2),
            GenerationStep(text='"arguments": {"city": "Turin"}}</tool_call>', num_tokens=3),
            GenerationStep(text="", finish_reason="stop"),
        ],
        tokenizer=tok,
    )
    client = _mount(scheduler)

    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": "qwen-coder",
            "messages": [{"role": "user", "content": "Weather in Turin?"}],
            "tools": [WEATHER_TOOL],
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    ) as resp:
        assert resp.status_code == 200
        chunks, saw_done = _parse_sse(resp)

    assert saw_done
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    content = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
    assert content == "Looking up "
    tool_chunks = [
        tc
        for c in chunks
        if c["choices"]
        for tc in (c["choices"][0]["delta"].get("tool_calls") or [])
    ]
    assert len(tool_chunks) == 1
    assert tool_chunks[0]["index"] == 0
    assert tool_chunks[0]["function"]["name"] == "get_weather"
    assert json.loads(tool_chunks[0]["function"]["arguments"]) == {"city": "Turin"}
    assert chunks[-2]["choices"][0]["finish_reason"] == "tool_calls"
    assert chunks[-1]["choices"] == []
    assert chunks[-1]["usage"] == {"prompt_tokens": 4, "completion_tokens": 7, "total_tokens": 11}


def test_chat_completions_multi_turn_tool_history_round_trip(restore_app_state: None) -> None:
    tok = _RecordingToolTokenizer()
    scheduler = _ScriptedScheduler(
        [
            GenerationStep(text="It is 20C and sunny in Paris.", num_tokens=7),
            GenerationStep(text="", finish_reason="stop"),
        ],
        tokenizer=tok,
    )
    client = _mount(scheduler)

    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "qwen-coder",
            "tools": [WEATHER_TOOL],
            "messages": [
                {"role": "user", "content": "Weather in Paris?"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_abc",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": '{"city": "Paris"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_abc",
                    "name": "get_weather",
                    "content": "20C sunny",
                },
            ],
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["choices"][0]["finish_reason"] == "stop"
    assert body["choices"][0]["message"] == {
        "role": "assistant",
        "content": "It is 20C and sunny in Paris.",
    }
    sent_messages = tok.calls[0][0]
    assert sent_messages[1]["tool_calls"][0]["function"]["arguments"] == {"city": "Paris"}
    assert sent_messages[2]["tool_call_id"] == "call_abc"
