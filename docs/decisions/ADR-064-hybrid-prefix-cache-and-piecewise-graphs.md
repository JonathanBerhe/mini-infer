# ADR-064: Block-aligned hybrid prefix caching and piecewise CUDA graphs

Date: 2026-12-03
Status: Accepted

## Context

Two gaps limited hybrid and heterogeneous models. First, `StatePrefixCache`
supported only full-prompt DeepSeek-V4 snapshots. Qwen3.5, Nemotron-H, and Kimi
Linear had no prefix sharing, and two prompts sharing an uncached system prompt
missed completely. Second, whole-step `PagedDecodeGraph` requires uniform full
attention under FlashInfer, so sliding-window (Gemma 3), large-head (Gemma 4),
and MLA (DeepSeek-V2) models ran every layer eagerly.

## Decision

1. Add `snapshot_row` and `restore_row` to `Qwen35StateCache`,
   `NemotronHStateCache`, and `KimiStateCache`. Update `StatePrefixCache` to
   dispatch to those methods, switch eviction from FIFO to LRU, and add an
   optional `checkpoint_interval` parameter.
2. Update `prefill_with_prefix_cache` in `engine/state_cache_generator.py` to
   snapshot intermediate prefix boundaries at every multiple of
   `checkpoint_interval`. Two prompts that share a prefix of at least
   `checkpoint_interval` tokens now reuse both recurrent states and KV buffers
   even when the shared prefix never ran alone.
3. Add `PiecewiseGraphRunner` in `engine/piecewise_graph.py` with
   `GraphSegment` and `EagerSegment`. On CUDA it captures each non-attention
   `GraphSegment` per token bucket into one shared memory pool and executes
   `EagerSegment` attention calls between graph replays. Off CUDA it runs the
   same bucket-padded pipeline eagerly as a CPU reference oracle.

## Alternatives Considered

- Build one shared state-cache base class across V4, Qwen3.5, Nemotron-H, and
  Kimi Linear. Rejected, because each family owns distinct recurrent tensors
  and a two-method snapshot protocol avoids coupling their layouts.
- Capture attention inside per-layer graphs with custom padded attention
  kernels. Rejected, because piecewise graphs keep vendor attention paths
  eager while removing launch overhead from norms, projections, and MLPs.

## Consequences

- All four hybrid state-cache families share one LRU block-aligned prefix
  cache with verified logit parity on CPU.
- `PiecewiseGraphRunner` unblocks graph replay for non-attention segments on
  SWA, MLA, and large-head models once benchmarked on CUDA.
