# ADR-061: DraftProposer protocol and zero-weight n-gram speculation

Date: 2026-12-03
Status: Accepted

## Context

`ContinuousScheduler` wired speculative decoding directly to `DSparkSpec`
([ADR-031](ADR-031-multi-request-dspark.md)). That coupling blocked other
speculative methods, such as n-gram suffix matching (prompt lookup) and future
multi-token prediction heads. It also forced prefix caching off and required
hidden-state taps, even for drafters that read only token ids.

## Decision

1. Extract `DraftProposer`, `DraftState`, `DraftStats`, `Proposal`,
   `SpecSummary`, and `verify_proposal` into `engine/proposer.py`.
   `ContinuousScheduler` now accepts `proposer: DraftProposer | None` alongside
   the existing `dspark` argument and rejects passing both.
2. Have `DSparkSpec` implement `DraftProposer` and `SpecDecodeState` inherit
   from `DraftState`. `DSparkSpec.draft` delegates to `DSparkSpec.propose`, so
   existing callers and scripted DSpark test doubles stay unchanged.
3. Guard prefix caching and hidden-state taps by
   `proposer.requires_hidden_state_taps`. Proposers that need no taps run on
   every paged model family and work with `PrefixCache` enabled.
4. Add `NgramProposer` in `engine/ngram_proposer.py`. Each request keeps an
   incremental hash table mapping seen n-grams (lengths `min_ngram_size` to
   `max_ngram_size`) to their latest end position in `prompt_token_ids` plus
   `generated_ids`. On each round, `draft` searches from longest to shortest
   suffix and proposes up to `num_speculative_tokens` following tokens. When no
   suffix matches, it offers zero drafts and the target step runs a
   single-token decode.
5. Extend `verify_proposal` to accept `draft_probs=None` for deterministic
   one-hot drafters. At temperature 0 it runs exact integer argmax matching. At
   higher temperatures it runs one-hot rejection sampling, which preserves the
   target distribution without allocating a `(1, k, vocab)` draft probability
   tensor.

## Alternatives Considered

- Scan the full token sequence on every decode step. Rejected, because linear
  scans grow with prompt length, while an incremental table costs O(1) lookups
  per step and stays idempotent on retries.
- Restrict `NgramProposer` to greedy decoding only. Rejected, because one-hot
  rejection sampling takes ~20 lines of code and preserves the exact target
  distribution at any temperature.
- Materialize a one-hot `(1, k, vocab)` tensor for `verify_block`. Rejected,
  because a 150k vocabulary wastes megabytes per round for a single index.

## Consequences

- `ContinuousScheduler` drops all DSpark-specific context and cache logic while
  keeping every existing DSpark test green.
- `NgramProposer` accelerates repetitive coding, RAG, and editing workloads
  with zero extra VRAM and full prefix-cache compatibility.
- Future native MTP and EAGLE proposers can plug into `ContinuousScheduler`
  by implementing `DraftProposer` alone.
