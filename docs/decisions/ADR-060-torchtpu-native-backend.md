# ADR-060: Native PyTorch TPU backend with TorchTPU

Date: 2026-11-29
Status: Accepted

## Context

ADR-023 added Google TPU as a target accelerator, and ADR-024 built Pallas paged-attention kernels in JAX. Those kernels stayed outside `ModelRunner` because `mini-infer` runs models in PyTorch. Connecting them needed a second engine loop, a second model loader, and a second KV cache in JAX.

TorchTPU (`torch_tpu`) removes that split. It registers `"tpu"` as a native PyTorch device through `PrivateUse1` (the PyTorch out-of-tree device interface). Models run standard PyTorch tensors on TPU, compile through `torch.compile`, and scale across chips with `tpu_dist` (the TPU collective backend for `torch.distributed`). TorchTPU also provides `torch.tpu.pallas.jax_op`, a bridge that wraps a JAX Pallas kernel as a PyTorch operator on TPU tensors.

## Decision

1. Run `mini-infer` natively on TPU through TorchTPU instead of building a JAX runner. Add `is_tpu_device`, `tpu_is_available`, and `synchronize_device` to `src/mini_infer/device.py`. Extend `ModelRunner` to detect `"tpu"` in `_resolve_device("auto")` and to pick `torch.bfloat16` on TPU. Extend `init_distributed(backend="auto")` in `src/mini_infer/distributed/group.py` to select `"tpu_dist"` on TPU.
2. Add a `kv_layout` parameter to `BlockPool` with two values: `"nhd"` (the existing `(num_blocks, block_size, num_kv_heads, head_dim)` layout) and `"heads_first"` (`(num_kv_heads, num_blocks, block_size, head_dim)`). In `"heads_first"`, every page ends in `(block_size, head_dim)`. This satisfies the TPU Mosaic block-shape rule from ADR-024 with zero per-step transpose.
3. Wrap the existing Pallas paged-attention kernels (`pallas_paged_attention`, `pallas_paged_prefill_attention`, and `pallas_paged_mixed_attention`) in `src/mini_infer/backends/tpu/torchtpu_ops.py` with `torch.tpu.pallas.jax_op`. Route `"tpu_pallas"` in `src/mini_infer/cache/packed_attention.py` to these operators when the pool uses `"heads_first"` and full causal attention. Fall back to `packed_attention_torch` for sliding-window layers or compressed pools.
4. Keep every TPU import optional. Base installs on CPU, MPS, and CUDA continue to import and run without `torch_tpu` or `jax`. Keep the Pallas interpret-mode tests in `tests/unit/backends/tpu/` so CPU CI continues to test kernel math with no TPU hardware.
5. Add a repeatable GCP Spot TPU runner (`scripts/tpu/gcp_run.sh`) and an end-to-end validation and profiling script (`scripts/tpu/run_torchtpu_e2e.py`). The runner deletes its TPU VM in an exit trap so test runs stay cheap. The script runs greedy parity against the golden tokens and captures XProf (the TPU performance profiler) traces with `torch.profiler`.

## Alternatives Considered

1. Build a parallel JAX engine and port models to JAX. Rejected, because it duplicates the runner, scheduler, KV cache, and every ported model family.
2. Transpose `BlockPool` pages from `"nhd"` to `"heads_first"` on every attention call. Rejected, because a full-pool transpose copies the entire KV cache on every layer and wastes HBM bandwidth.
3. Use legacy PyTorch/XLA with lazy tensors. Rejected, because PyTorch/XLA is deprecated in favor of TorchTPU and needs explicit graph-step markers across the engine.

## Consequences

- Every PyTorch model in `src/mini_infer/models/` can run on TPU through the existing `ModelRunner`, scheduler, and prefix cache.
- Existing Pallas kernels run inside real packed-varlen generation instead of standalone JAX scripts.
- `BlockPool` and `PagedKVCache` handle two uncompressed layouts (`"nhd"` and `"heads_first"`). That adds a small layout branch in four cache read and write helpers.
- Static shape buckets with `torch.compile(backend="tpu")` live in `src/mini_infer/engine/tpu_compiled_decode.py` (`TpuCompiledDecode`) and reuse `PagedKVCache.begin_static_step`. Static bucketing, GQA-grouped Pallas decode, non-blocking metadata copies, and `DeviceTokens` reach `99.1%` TPU duty cycle on TPU v5e (`7,338.7 tok/s` on `Qwen2.5-0.5B` at batch 32). On 4-chip slices, SPMD-fused `TP=4` runs `Qwen2.5-7B-Instruct` at `99.1%` to `99.5%` duty cycle: `4,620.0 tok/s` at batch 32 on `v5litepod-4`, and `5,928.2 tok/s` (short context), `4,423.5 tok/s` (context 1,024), and `3,017.9 tok/s` (context 2,048) on `v6e-4` with `block_size=128`.
