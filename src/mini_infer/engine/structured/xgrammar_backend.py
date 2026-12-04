"""Optional import-guarded `xgrammar` backend for fast structured outputs.

`xgrammar` stays an optional dependency (the `structured` extra in
`pyproject.toml`) so base installs and CPU CI need no native wheels. When
installed, `XGrammarBackend` uses C++ vocabulary splitting and CUDA bitmask
application behind the same `GrammarBackend` protocol as `PythonFSMBackend`.
"""

from __future__ import annotations

import json
from typing import Any

import torch

from mini_infer.engine.structured.backend import (
    CompiledGrammar,
    ConstraintSpec,
    GrammarMatcher,
)

try:
    import xgrammar as xgr
except ImportError:
    xgr = None


def is_xgrammar_available() -> bool:
    """Return True when the optional `xgrammar` package can be imported."""
    return xgr is not None


class _XGrammarCompiled:
    """`CompiledGrammar` wrapper around an `xgrammar.CompiledGrammar`."""

    def __init__(self, compiled: Any, vocab_size: int) -> None:
        self._compiled = compiled
        self._vocab_size = vocab_size

    def new_matcher(self) -> GrammarMatcher:
        return _XGrammarMatcher(self._compiled, self._vocab_size)


class _XGrammarMatcher:
    """Per-request `GrammarMatcher` backed by `xgrammar.GrammarMatcher`."""

    def __init__(self, compiled: Any, vocab_size: int) -> None:
        assert xgr is not None
        self._matcher = xgr.GrammarMatcher(compiled)
        self._vocab_size = vocab_size
        self._bitmask = xgr.allocate_token_bitmask(1, vocab_size)

    def accept_token(self, token_id: int) -> bool:
        return bool(self._matcher.accept_token(int(token_id)))

    def is_terminated(self) -> bool:
        return bool(self._matcher.is_terminated())

    def apply_bitmask(self, logits: torch.Tensor) -> torch.Tensor:
        assert xgr is not None
        self._matcher.fill_next_token_bitmask(self._bitmask)
        bitmask = self._bitmask
        if logits.is_cuda:
            bitmask = bitmask.to(device=logits.device, non_blocking=True)
        row = logits.unsqueeze(0)
        xgr.apply_token_bitmask_inplace(row, bitmask)
        return row.squeeze(0)


class XGrammarBackend:
    """`GrammarBackend` powered by the optional `xgrammar` package."""

    def __init__(self, tokenizer: Any) -> None:
        if xgr is None:
            raise ImportError(
                "xgrammar is not installed; install the 'structured' extra or select backend='fsm'"
            )
        hf_tokenizer = getattr(tokenizer, "_tokenizer", None)
        if hf_tokenizer is None:
            raise ValueError(
                "XGrammarBackend requires a Tokenizer wrapping a Hugging Face tokenizer"
            )
        vocab_size = int(tokenizer.vocab_size)
        self._vocab_size = vocab_size
        tokenizer_info = xgr.TokenizerInfo.from_huggingface(hf_tokenizer, vocab_size=vocab_size)
        self._compiler = xgr.GrammarCompiler(tokenizer_info)
        self._cache: dict[tuple[str, str], _XGrammarCompiled] = {}

    @property
    def name(self) -> str:
        return "xgrammar"

    def compile(self, spec: ConstraintSpec) -> CompiledGrammar:
        key = spec.cache_key()
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        if spec.kind == "json_object":
            compiled = self._compiler.compile_builtin_json_grammar()
        elif spec.kind == "json_schema":
            assert spec.json_schema is not None
            compiled = self._compiler.compile_json_schema(
                json.dumps(spec.json_schema, separators=(",", ":"))
            )
        else:
            assert spec.regex is not None
            compiled = self._compiler.compile_regex(spec.regex)
        wrapped = _XGrammarCompiled(compiled, self._vocab_size)
        self._cache[key] = wrapped
        return wrapped
