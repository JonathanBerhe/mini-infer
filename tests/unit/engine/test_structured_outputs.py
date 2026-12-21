"""Unit tests for dual-backend structured outputs (FSM oracle + xgrammar adapter)."""

from __future__ import annotations

import json
import re
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import mini_infer.engine.structured.xgrammar_backend as xgr_mod
from mini_infer.engine.sampler import SamplingParams, sample
from mini_infer.engine.structured import (
    ConstraintSpec,
    GrammarLogitsProcessor,
    PythonFSMBackend,
    XGrammarBackend,
    compile_regex_dfa,
    create_grammar_backend,
    json_schema_to_regex,
)


class _MultiTokenVocab:
    """Small BPE-like tokenizer with both single-char and multi-char tokens."""

    def __init__(self, pieces: list[str]) -> None:
        self._pieces = pieces
        self.eos_token_id = len(pieces) - 1
        self.vocab_size = len(pieces)

    def decode(self, ids: list[int]) -> str:
        return "".join("" if i == self.eos_token_id else self._pieces[i] for i in ids)


def test_regex_dfa_matches_standard_constructs() -> None:
    dfa = compile_regex_dfa(r"^(?:cat|dog)-[0-9]{2,3}[a-z]?$")
    for ok in ("cat-12", "dog-999z", "cat-00a"):
        state = dfa.step_str(dfa.start, ok)
        assert state is not None and state in dfa.accept
    for bad in ("cat-1", "bird-12", "dog-1234", "cat-12A"):
        state = dfa.step_str(dfa.start, bad)
        assert state is None or state not in dfa.accept


def test_regex_dfa_rejects_malformed_patterns() -> None:
    with pytest.raises(ValueError):
        compile_regex_dfa("(abc")
    with pytest.raises(ValueError):
        compile_regex_dfa("a{3,1}")
    with pytest.raises(ValueError):
        compile_regex_dfa("[z-a]")


def test_json_schema_to_regex_and_unsupported_keywords() -> None:
    schema = {
        "type": "object",
        "properties": {
            "kind": {"enum": ["a", "b"]},
            "count": {"type": "integer"},
            "note": {"type": "string"},
        },
        "required": ["kind", "count"],
    }
    pattern = json_schema_to_regex(schema)
    assert re.fullmatch(pattern, '{"kind":"a","count":42}')
    assert re.fullmatch(pattern, '{"kind":"b","count":-3,"note":"ok"}')
    assert not re.fullmatch(pattern, '{"kind":"c","count":1}')
    assert not re.fullmatch(pattern, '{"count":1}')

    with pytest.raises(ValueError, match="xgrammar"):
        json_schema_to_regex({"$ref": "#/defs/Node"})
    with pytest.raises(ValueError, match="xgrammar"):
        json_schema_to_regex({"anyOf": [{"type": "string"}, {"type": "integer"}]})


def test_python_fsm_backend_masks_multi_char_tokens_and_caches() -> None:
    pieces = ['{"ok":', "true", "false", "}", "bad", "<eos>"]
    tok = _MultiTokenVocab(pieces)
    backend = PythonFSMBackend(tok)
    spec = ConstraintSpec.from_json_schema(
        {
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
        }
    )
    compiled_a = backend.compile(spec)
    compiled_b = backend.compile(spec)
    assert compiled_a is compiled_b

    proc = GrammarLogitsProcessor(compiled_a.new_matcher())
    # Bias logits strongly toward the illegal token "bad" (index 4).
    raw = torch.tensor([0.0, 0.5, 0.2, 0.1, 100.0, 50.0])
    params = SamplingParams(temperature=0.0, logits_processors=(proc,))
    generated: list[int] = []
    for _ in range(6):
        nxt = sample(raw, params, generated_ids=generated)
        if nxt == tok.eos_token_id:
            break
        generated.append(nxt)

    text = tok.decode(generated)
    assert json.loads(text) == {"ok": True}
    assert proc.matcher.accept_token(tok.eos_token_id)
    assert proc.matcher.is_terminated()


def test_xgrammar_backend_adapter_with_stub_module(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise `XGrammarBackend` without requiring the native wheel in CI."""
    calls: list[str] = []

    class _FakeMatcher:
        def __init__(self, compiled: Any) -> None:
            self.compiled = compiled
            self.accepted: list[int] = []

        def accept_token(self, tok: int) -> bool:
            self.accepted.append(tok)
            return True

        def is_terminated(self) -> bool:
            return len(self.accepted) >= 2

        def fill_next_token_bitmask(self, bitmask: torch.Tensor) -> None:
            bitmask.fill_(1)

    class _FakeCompiler:
        def __init__(self, info: Any) -> None:
            self.info = info

        def compile_builtin_json_grammar(self) -> str:
            calls.append("json_object")
            return "compiled_json"

        def compile_json_schema(self, schema_str: str) -> str:
            calls.append(f"json_schema:{schema_str}")
            return "compiled_schema"

        def compile_regex(self, regex: str) -> str:
            calls.append(f"regex:{regex}")
            return "compiled_regex"

    def _apply_inplace(logits: torch.Tensor, bitmask: torch.Tensor) -> None:
        del bitmask
        logits[:, 0] = float("-inf")

    fake_xgr = SimpleNamespace(
        TokenizerInfo=SimpleNamespace(
            from_huggingface=lambda hf, vocab_size: ("info", hf, vocab_size)
        ),
        GrammarCompiler=_FakeCompiler,
        GrammarMatcher=_FakeMatcher,
        allocate_token_bitmask=lambda batch, vocab: torch.zeros((batch, 1), dtype=torch.int32),
        apply_token_bitmask_inplace=_apply_inplace,
    )
    monkeypatch.setattr(xgr_mod, "xgr", fake_xgr)

    fake_tok = SimpleNamespace(_tokenizer=object(), vocab_size=8)
    backend = create_grammar_backend(fake_tok, backend="auto")
    assert isinstance(backend, XGrammarBackend)
    assert backend.name == "xgrammar"

    c1 = backend.compile(ConstraintSpec.from_json_object())
    c2 = backend.compile(ConstraintSpec.from_json_object())
    assert c1 is c2
    backend.compile(ConstraintSpec.from_json_schema({"type": "integer"}))
    backend.compile(ConstraintSpec.from_regex("[0-9]+"))
    assert calls == ["json_object", 'json_schema:{"type":"integer"}', "regex:[0-9]+"]

    proc = GrammarLogitsProcessor(c1.new_matcher())
    masked = proc([], torch.tensor([10.0, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    assert masked[0].item() == float("-inf")
    assert int(masked.argmax().item()) == 1


def test_create_grammar_backend_auto_falls_back_when_xgrammar_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(xgr_mod, "xgr", None)
    tok = _MultiTokenVocab(["a", "b", "<eos>"])
    backend = create_grammar_backend(tok, backend="auto")
    assert backend.name == "fsm"
    with pytest.raises(ImportError, match="xgrammar"):
        create_grammar_backend(tok, backend="xgrammar")
