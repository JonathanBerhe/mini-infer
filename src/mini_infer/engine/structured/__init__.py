"""Dual-backend structured outputs (pure-Python FSM oracle + optional xgrammar)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from mini_infer.api.schemas import ResponseFormat
from mini_infer.engine.sampler import LogitsProcessor
from mini_infer.engine.structured.backend import (
    CompiledGrammar,
    ConstraintSpec,
    GrammarBackend,
    GrammarLogitsProcessor,
    GrammarMatcher,
    extract_vocab,
)
from mini_infer.engine.structured.fsm_oracle import (
    CharDFA,
    CompiledRegexFSM,
    PythonFSMBackend,
    compile_regex_dfa,
    json_schema_to_regex,
)
from mini_infer.engine.structured.xgrammar_backend import (
    XGrammarBackend,
    is_xgrammar_available,
)

BackendMode = Literal["auto", "fsm", "xgrammar"]


def create_grammar_backend(
    tokenizer: Any,
    *,
    backend: BackendMode = "auto",
) -> GrammarBackend:
    """Build a `GrammarBackend` for `tokenizer`.

    `backend="auto"` picks `XGrammarBackend` when `xgrammar` is installed and
    `tokenizer` wraps a Hugging Face tokenizer, else `PythonFSMBackend`.
    """
    if backend == "fsm":
        return PythonFSMBackend(tokenizer)
    if backend == "xgrammar":
        return XGrammarBackend(tokenizer)
    if backend == "auto":
        if is_xgrammar_available() and getattr(tokenizer, "_tokenizer", None) is not None:
            return XGrammarBackend(tokenizer)
        return PythonFSMBackend(tokenizer)
    raise ValueError(
        f"unsupported grammar backend {backend!r}; expected 'auto', 'fsm', or 'xgrammar'"
    )


def constraint_from_response_format(response_format: ResponseFormat) -> ConstraintSpec | None:
    """Convert an HTTP `ResponseFormat` into a `ConstraintSpec`, or None for `'text'`."""
    if response_format.type == "text":
        return None
    if response_format.type == "json_object":
        return ConstraintSpec.from_json_object()
    if response_format.type == "json_schema":
        assert response_format.json_schema is not None
        return ConstraintSpec.from_json_schema(response_format.json_schema.schema_)
    assert response_format.regex is not None
    return ConstraintSpec.from_regex(response_format.regex)


def make_response_format_resolver(
    tokenizer: Any,
    *,
    backend: BackendMode = "auto",
) -> Callable[[ResponseFormat], tuple[LogitsProcessor, ...]]:
    """Return a resolver for `app.state.response_format_resolver`.

    The grammar backend is built lazily on the first non-text request, so
    servers that serve unconstrained traffic pay zero startup cost.
    """
    cached_backend: GrammarBackend | None = None

    def _resolve(response_format: ResponseFormat) -> tuple[LogitsProcessor, ...]:
        nonlocal cached_backend
        spec = constraint_from_response_format(response_format)
        if spec is None:
            return ()
        if cached_backend is None:
            cached_backend = create_grammar_backend(tokenizer, backend=backend)
        compiled = cached_backend.compile(spec)
        return (GrammarLogitsProcessor(compiled.new_matcher()),)

    return _resolve


__all__ = [
    "BackendMode",
    "CharDFA",
    "CompiledGrammar",
    "CompiledRegexFSM",
    "ConstraintSpec",
    "GrammarBackend",
    "GrammarLogitsProcessor",
    "GrammarMatcher",
    "PythonFSMBackend",
    "XGrammarBackend",
    "compile_regex_dfa",
    "constraint_from_response_format",
    "create_grammar_backend",
    "extract_vocab",
    "is_xgrammar_available",
    "json_schema_to_regex",
    "make_response_format_resolver",
]
