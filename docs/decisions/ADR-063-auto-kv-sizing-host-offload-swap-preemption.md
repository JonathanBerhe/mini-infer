# ADR-063: Auto KV pool sizing, host KV offloading, and swap preemption

Date: 2026-12-03
Status: Accepted

## Context

`ModelRunner.from_pretrained` fixed the KV block pool to `DEFAULT_NUM_BLOCKS`
(1024), so callers had to hand-tune block counts per model and GPU. When the
GPU pool filled up, `BlockPool.allocate` discarded evicted prefix blocks and
[ADR-024](ADR-024-engine-oom-preemption.md) cancelled the youngest request.
Both behaviors waste computed KV state on multi-turn and overloaded workloads.

## Decision

1. Add `cache/kv_sizing.py` with `bytes_per_block`,
   `compute_num_blocks_from_memory`, and `estimate_num_blocks_for_device`. It
   handles uncompressed homogeneous, heterogeneous, multi-stream MLA, FP8,
   NVFP4, and TurboQuant pools. `ModelRunner.from_pretrained` now accepts
   `num_blocks=None` or `gpu_memory_utilization` to auto-size the pool on CUDA
   and falls back to `DEFAULT_NUM_BLOCKS` on CPU and MPS.
2. Add `HostBlockPool` in `cache/host_block_pool.py` behind `BlockPool`. It
   allocates fixed-size KV blocks in CPU RAM (pinned on CUDA) and transfers
   blocks over a dedicated CUDA copy stream. `ModelRunner.from_pretrained`
   attaches one when `host_offload_blocks > 0`.
3. Wire tier-2 prefix offloading into `BlockPool.allocate` and
   `PagedKVCache.add_request_slot`. When `PrefixCache` evicts an idle GPU
   block, `BlockPool` copies it into `HostBlockPool` before reusing the slot. A
   later request whose prompt misses the GPU cache promotes matching blocks
   from host RAM back into fresh GPU blocks.
4. Add `preemption_mode` (`"cancel"`, `"recompute"`, or `"swap"`) to
   `ContinuousScheduler`. `"cancel"` remains the default. Under `"recompute"`,
   the victim drops its GPU blocks and re-prefills `prompt_token_ids` plus
   `tokens_generated` without re-emitting tokens. Under `"swap"`,
   `PagedKVCache.swap_out_slot` moves the blocks of the victim to
   `HostBlockPool` and `swap_in_slot` restores them ahead of new waiting
   pool is full, `"swap"` falls back to `"recompute"`. If only one request is
   running, OOM still cancels it.

## Alternatives Considered

- Change the default `preemption_mode` from `"cancel"` to `"recompute"`.
  Rejected, because existing overload tests and callers expect ADR-024 cancel
  semantics unless opted in.
- Support compressed (`fp8`, `nvfp4`, `turbo`) pools in `HostBlockPool` now.
  Rejected, because per-block scales and shadows add complexity. Uncompressed
  streams cover all model families first.

## Consequences

- Callers on CUDA can drop manual `num_blocks` tuning by passing
  `gpu_memory_utilization`.
- Evicted prefixes survive GPU pressure in host RAM and restore bit-exact KV
  state on later hits.
- Both `"recompute"` and `"swap"` recover from mid-step OOM with bit-exact
  output and zero leaked GPU or host blocks.
