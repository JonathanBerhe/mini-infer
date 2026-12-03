# ADR-062: Dual-backend structured outputs

Date: 2026-12-03
Status: Accepted

## Context

Grammar-guided decoding forces model output to match a regular expression or a
JSON Schema by masking illegal token logits to `-inf` before sampling. Two
needs pull in opposite directions. Full JSON Schema support over a 150k
vocabulary needs a C++ compiler and CUDA bitmask kernel for low latency. At
the same time, base installs and CPU CI must stay free of native C++ and CUDA
wheels.

## Decision

1. Add `engine/structured/backend.py` with `ConstraintSpec`, `GrammarBackend`,
   `CompiledGrammar`, `GrammarMatcher`, and `GrammarLogitsProcessor`.
   `GrammarLogitsProcessor` implements `LogitsProcessor` from
   [ADR-060](ADR-060-chat-api-stop-sequences-logits-hook.md) and advances its
   matcher from `generated_ids`, so schedulers need no extra callbacks.
2. Add `PythonFSMBackend` in `engine/structured/fsm_oracle.py`. It compiles a
   regular expression or non-recursive JSON Schema into a pruned
   character-level deterministic finite automaton (DFA), then lazily caches
   legal token ids per visited DFA state. It has zero external dependencies and
   serves as the CPU reference oracle.
3. Add `XGrammarBackend` in `engine/structured/xgrammar_backend.py` behind a
   try/except import guard and a new `structured` extra in `pyproject.toml`.
   When installed, it uses `xgrammar` C++ compilation and CUDA bitmask kernels
   through the same `GrammarBackend` interface.
4. Wire `make_response_format_resolver` into `api/server.py` lifespan, selected
   by `MINI_INFER_GRAMMAR_BACKEND` (`auto`, `fsm`, `xgrammar`, or `off`).
   `auto` picks `XGrammarBackend` when available on a Hugging Face tokenizer
   and falls back to `PythonFSMBackend` otherwise. The backend builds lazily on
   the first constrained request.

## Alternatives Considered

- Build a full JSON Schema and CFG compiler in Python from scratch. Rejected,
  because recursive schemas, `$ref`, and 150k-vocab masking are slow in Python
  and create high maintenance cost outside GPU inference systems.
- Require `xgrammar` as a hard dependency. Rejected, because native wheels add
  build and ABI friction on macOS arm64 and CPU CI, breaking the pattern in
  [ADR-023](ADR-023-cross-accelerator-scope.md).

## Consequences

- Both `/v1/completions` and `/v1/chat/completions` now enforce `regex`,
  `json_object`, and `json_schema` constraints out of the box.
- Base installs and CI stay pure Python while CUDA servers can install the
  `structured` extra for native bitmask speed.
- Unconstrained traffic pays zero startup or per-step cost.
