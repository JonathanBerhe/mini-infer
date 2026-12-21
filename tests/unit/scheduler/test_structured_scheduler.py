"""End-to-end CPU scheduler and HTTP tests for structured outputs."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence

import pytest
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mini_infer.api.server import _unhandled_exception_handler, chat_completions, completions
from mini_infer.engine.model_runner import ModelRunner
from mini_infer.engine.sampler import SamplingParams
from mini_infer.engine.structured import (
    ConstraintSpec,
    GrammarLogitsProcessor,
    PythonFSMBackend,
    make_response_format_resolver,
)
from mini_infer.scheduler import ContinuousScheduler, Request
from tests.unit._dspark_doubles import EOS, VOCAB, micro_setup

# 57 distinct JSON/regex characters plus EOS=63, fitting inside VOCAB=64.
_JSON_CHARS = 'abcdefghijklmnopqrstuvwxyz0123456789{}"[:,]-_.!|/\\= '


class _JsonCharTokenizer:
    """Bijective character tokenizer for micro Qwen3 structured-output tests."""

    eos_token_id = EOS
    vocab_size = VOCAB

    def encode(self, text: str) -> list[int]:
        return [_JSON_CHARS.index(ch) if ch in _JSON_CHARS else 0 for ch in text]

    def decode(self, ids: Sequence[int]) -> str:
        out: list[str] = []
        for idx in ids:
            i = int(idx)
            if i == self.eos_token_id:
                continue
            if 0 <= i < len(_JSON_CHARS):
                out.append(_JSON_CHARS[i])
        return "".join(out)

    def encode_messages(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        enable_thinking: bool | None = None,
    ) -> list[int]:
        del enable_thinking
        rendered = "|".join(f"{m['role']}:{m['content']}" for m in messages) + "|assistant:"
        return self.encode(rendered)


def _make_runner(seed: int = 0) -> tuple[ModelRunner, _JsonCharTokenizer]:
    micro, _ = micro_setup(seed=seed)
    tok = _JsonCharTokenizer()
    runner = ModelRunner(micro._model, tok, "cpu", micro.block_pool)  # type: ignore[arg-type]
    return runner, tok


@pytest.mark.parametrize("async_sampling", [False, True])
def test_continuous_scheduler_enforces_regex_and_json_schema_in_mixed_batch(
    async_sampling: bool,
) -> None:
    runner, tok = _make_runner(seed=11)
    backend = PythonFSMBackend(tok)
    regex_compiled = backend.compile(ConstraintSpec.from_regex(r"[a-z]{3}-[0-9]{2}"))
    json_compiled = backend.compile(
        ConstraintSpec.from_json_schema(
            {
                "type": "object",
                "properties": {
                    "ok": {"type": "boolean"},
                    "n": {"type": "integer"},
                },
                "required": ["ok", "n"],
            }
        )
    )

    scheduler = ContinuousScheduler(runner, async_sampling=async_sampling)
    scheduler.start()
    try:
        h_regex = scheduler.submit(
            Request(
                prompt="make code",
                sampling_params=SamplingParams(
                    temperature=0.0,
                    logits_processors=(GrammarLogitsProcessor(regex_compiled.new_matcher()),),
                ),
                max_tokens=16,
            )
        )
        h_json = scheduler.submit(
            Request(
                prompt="make json",
                sampling_params=SamplingParams(
                    temperature=0.8,
                    logits_processors=(GrammarLogitsProcessor(json_compiled.new_matcher()),),
                ),
                max_tokens=48,
            )
        )
        h_plain = scheduler.submit(
            Request(
                prompt="free text",
                sampling_params=SamplingParams(temperature=0.0),
                max_tokens=6,
            )
        )
        torch.manual_seed(0)
        res_regex = h_regex.wait(timeout=30)
        res_json = h_json.wait(timeout=30)
        res_plain = h_plain.wait(timeout=30)
    finally:
        scheduler.stop()

    assert res_regex.finish_reason == "stop"
    assert re.fullmatch(r"[a-z]{3}-[0-9]{2}", res_regex.text)
    assert res_json.finish_reason == "stop"
    parsed = json.loads(res_json.text)
    assert set(parsed.keys()) == {"ok", "n"}
    assert isinstance(parsed["ok"], bool)
    assert isinstance(parsed["n"], int) and not isinstance(parsed["n"], bool)
    assert res_plain.finish_reason in {"stop", "length"}
    assert 1 <= len(res_plain.tokens) <= 6


def test_http_endpoints_enforce_response_format_end_to_end() -> None:
    runner, tok = _make_runner(seed=13)
    scheduler = ContinuousScheduler(runner, async_sampling=False)
    scheduler.start()
    app = FastAPI()
    app.add_api_route("/v1/completions", completions, methods=["POST"], response_model=None)
    app.add_api_route(
        "/v1/chat/completions", chat_completions, methods=["POST"], response_model=None
    )
    app.add_exception_handler(Exception, _unhandled_exception_handler)
    app.state.scheduler = scheduler
    app.state.response_format_resolver = make_response_format_resolver(tok, backend="fsm")

    try:
        with TestClient(app) as client:
            chat_resp = client.post(
                "/v1/chat/completions",
                json={
                    "model": "micro-qwen",
                    "messages": [{"role": "user", "content": "answer"}],
                    "max_tokens": 32,
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "flag",
                            "schema": {
                                "type": "object",
                                "properties": {"v": {"enum": ["yes", "no"]}},
                                "required": ["v"],
                            },
                        },
                    },
                },
            )
            cmpl_resp = client.post(
                "/v1/completions",
                json={
                    "model": "micro-qwen",
                    "prompt": "code",
                    "max_tokens": 16,
                    "response_format": {"type": "regex", "regex": r"[0-9]{4}"},
                },
            )
    finally:
        scheduler.stop()

    assert chat_resp.status_code == 200
    chat_body = chat_resp.json()
    assert json.loads(chat_body["choices"][0]["message"]["content"])["v"] in {"yes", "no"}
    assert chat_body["choices"][0]["finish_reason"] == "stop"

    assert cmpl_resp.status_code == 200
    cmpl_body = cmpl_resp.json()
    assert re.fullmatch(r"[0-9]{4}", cmpl_body["choices"][0]["text"])
    assert cmpl_body["choices"][0]["finish_reason"] == "stop"
