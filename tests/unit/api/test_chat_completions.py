"""CPU HTTP tests for `/v1/chat/completions`, stop sequences, and `response_format`."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence

import pytest
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mini_infer.api.schemas import ResponseFormat
from mini_infer.api.server import _unhandled_exception_handler, chat_completions, completions
from mini_infer.engine.model_runner import ModelRunner
from mini_infer.engine.sampler import LogitsProcessor
from mini_infer.scheduler import ContinuousScheduler
from tests.unit._dspark_doubles import CharTokenizer, micro_setup

_ALPHABET = 'abcdefghijklmnopqrstuvwxyz{}" :!|='


class _ChatCharTokenizer(CharTokenizer):
    """Bijective char tokenizer with a deterministic chat template within VOCAB=64."""

    def __init__(self, *, with_template: bool = True) -> None:
        super().__init__()
        self._with_template = with_template

    def encode(self, text: str) -> list[int]:
        return [_ALPHABET.index(ch) if ch in _ALPHABET else 0 for ch in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(_ALPHABET[i % len(_ALPHABET)] for i in ids)

    def encode_messages(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        enable_thinking: bool | None = None,
    ) -> list[int]:
        if not self._with_template:
            raise ValueError("tokenizer has no chat_template; use encode() instead")
        tag = f"think={enable_thinking}|" if enable_thinking is not None else ""
        rendered = tag + "|".join(f"{m['role']}:{m['content']}" for m in messages) + "|assistant:"
        return self.encode(rendered)


def _force_text(target: str) -> LogitsProcessor:
    target_ids = [_ALPHABET.index(ch) for ch in target]

    def _proc(generated_ids: Sequence[int], logits: torch.Tensor) -> torch.Tensor:
        idx = len(generated_ids)
        token_id = target_ids[idx] if idx < len(target_ids) else 0
        logits.fill_(float("-inf"))
        logits[token_id] = 10.0
        return logits

    return _proc


def _make_app(
    *, with_template: bool = True, resolver: object | None = None
) -> tuple[FastAPI, ContinuousScheduler]:
    micro, _ = micro_setup(seed=7)
    tokenizer = _ChatCharTokenizer(with_template=with_template)
    runner = ModelRunner(micro._model, tokenizer, "cpu", micro.block_pool)  # type: ignore[arg-type]
    scheduler = ContinuousScheduler(runner, async_sampling=False)
    scheduler.start()
    app = FastAPI()
    app.add_api_route("/v1/completions", completions, methods=["POST"], response_model=None)
    app.add_api_route(
        "/v1/chat/completions", chat_completions, methods=["POST"], response_model=None
    )
    app.add_exception_handler(Exception, _unhandled_exception_handler)
    app.state.scheduler = scheduler
    if resolver is not None:
        app.state.response_format_resolver = resolver
    return app, scheduler


@pytest.fixture
def chat_client() -> Iterator[TestClient]:
    def _resolver(fmt: ResponseFormat) -> tuple[LogitsProcessor, ...]:
        if fmt.type == "json_object":
            return (_force_text('{"ok":true}end'),)
        raise ValueError(f"unsupported test format: {fmt.type}")

    app, scheduler = _make_app(with_template=True, resolver=_resolver)
    try:
        with TestClient(app) as client:
            yield client
    finally:
        scheduler.stop()


def test_chat_completions_non_stream_and_stop_sequence(chat_client: TestClient) -> None:
    response = chat_client.post(
        "/v1/chat/completions",
        json={
            "model": "micro-qwen",
            "messages": [
                {"role": "system", "content": "brief"},
                {"role": "user", "content": "hi"},
            ],
            "max_tokens": 20,
            "stop": "end",
            "response_format": {"type": "json_object"},
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"] == {"role": "assistant", "content": '{"ok":true}'}
    assert body["choices"][0]["finish_reason"] == "stop"
    assert body["usage"]["prompt_tokens"] > 0
    assert body["usage"]["completion_tokens"] == len('{"ok":true}end')


def test_chat_completions_stream_chunks_and_done(chat_client: TestClient) -> None:
    with chat_client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": "micro-qwen",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 20,
            "stream": True,
            "stop": "end",
            "response_format": {"type": "json_object"},
        },
    ) as response:
        assert response.status_code == 200
        chunks: list[dict[str, object]] = []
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

    assert saw_done
    assert chunks[0]["object"] == "chat.completion.chunk"
    first_delta = chunks[0]["choices"][0]["delta"]  # type: ignore[index]
    assert first_delta["role"] == "assistant"
    content = "".join(
        c["choices"][0]["delta"].get("content", "")  # type: ignore[index]
        for c in chunks
    )
    assert content == '{"ok":true}'
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"  # type: ignore[index]
    assert chunks[-1]["choices"][0]["delta"] == {}  # type: ignore[index]


def test_chat_completions_rejects_model_without_chat_template() -> None:
    app, scheduler = _make_app(with_template=False)
    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/chat/completions",
                json={"model": "base", "messages": [{"role": "user", "content": "hi"}]},
            )
    finally:
        scheduler.stop()

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"


def test_response_format_returns_501_without_resolver() -> None:
    app, scheduler = _make_app(with_template=True, resolver=None)
    try:
        with TestClient(app) as client:
            ok_text = client.post(
                "/v1/completions",
                json={
                    "model": "micro-qwen",
                    "prompt": "hi",
                    "max_tokens": 2,
                    "response_format": {"type": "text"},
                },
            )
            no_json = client.post(
                "/v1/completions",
                json={
                    "model": "micro-qwen",
                    "prompt": "hi",
                    "max_tokens": 2,
                    "response_format": {"type": "json_object"},
                },
            )
    finally:
        scheduler.stop()

    assert ok_text.status_code == 200
    assert no_json.status_code == 501
    assert no_json.json()["error"]["type"] == "not_implemented_error"


def test_chat_stream_include_usage_emits_final_usage_chunk(chat_client: TestClient) -> None:
    with chat_client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": "micro",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 3,
            "stream": True,
            "stream_options": {"include_usage": True},
            "response_format": {"type": "json_object"},
        },
    ) as response:
        assert response.status_code == 200
        chunks: list[dict[str, object]] = []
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

    assert saw_done
    assert "usage" not in chunks[0]
    assert chunks[-1]["choices"] == []
    usage = chunks[-1]["usage"]
    assert isinstance(usage, dict)
    assert usage["prompt_tokens"] > 0
    assert usage["completion_tokens"] == 3
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]


def test_completions_stream_include_usage_emits_final_usage_chunk(
    chat_client: TestClient,
) -> None:
    with chat_client.stream(
        "POST",
        "/v1/completions",
        json={
            "model": "micro",
            "prompt": "hi",
            "max_tokens": 2,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    ) as response:
        assert response.status_code == 200
        chunks: list[dict[str, object]] = []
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

    assert saw_done
    assert "usage" not in chunks[0]
    assert chunks[-1]["choices"] == []
    usage = chunks[-1]["usage"]
    assert isinstance(usage, dict)
    assert usage["prompt_tokens"] > 0
    assert usage["completion_tokens"] == 2
