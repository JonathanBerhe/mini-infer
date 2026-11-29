# TorchTPU on TPU v5e and TPU v6e: end-to-end ModelRunner parity, static bucketing, Pallas tuning, and async pipelining

Date: 2026-11-29
Hardware: Spot GCP `v5litepod-1` (`us-west1-c`, runtime `v2-alpha-tpuv5-lite`) and Spot GCP `v6e-1` (`europe-west4-a`, runtime `v2-alpha-tpuv6e`)
Software: `torch==2.15.0+cpu`, `torch-tpu==0.3.0`, `libtpu==0.0.53.2`, `jax==0.10.2`, `transformers==5.24.1`
Model: `Qwen/Qwen2.5-0.5B-Instruct` (`bfloat16`, `block_size=16`, `num_blocks=256` in Phase 2/3, `512` in Phase 4/5)
Runner: `scripts/tpu/run_torchtpu_e2e.py` via `scripts/tpu/gcp_run.sh`

## What this measures

This report records end-to-end `ModelRunner` runs on real TPU hardware through TorchTPU (ADR-060). Every run executes the standard PyTorch `Qwen2ForCausalLM` model on `device="tpu"` with no JAX model rewrite. The runs track four optimization stages:

1. Phase 2 baseline: materialized PyTorch SDPA (`torch`) vs ADR-024 Pallas paged attention (`tpu_pallas`) over a 6D `"heads_first"` `BlockPool`.
2. Phase 3 static bucketing: standalone per-layer 4D KV leaf tensors plus `TpuCompiledDecode` with fixed `(batch, max_pages)` buckets and `PagedKVCache.begin_static_step`.
3. Phase 4 Pallas kernel tuning: GQA head grouping (`grid = (num_seqs, num_kv_heads, max_pages)`), empty-page skipping, parallel `dimension_semantics`, one coalesced input copy, and batched `argmax`.
4. Phase 5 host-pipeline tuning: packing `block_tables`, `seq_lens`, and `position_ids` into `StaticStep.flat` (one H2D copy per step) plus zero-copy async `DeviceTokens` sampling on TPU.

## Phase 2 baseline results (batch size 1, 6D KV pool)

These runs measured the initial TorchTPU integration before per-layer 4D KV leaf tensors and static shape bucketing.

| Hardware | Backend | Mode | Prefill (ms) | Decode (ms/tok) | Decode (tok/s) | On-TPU logit cosine vs `torch` | Exact golden matches |
|---|---|---|---|---|---|---|---|
| TPU v5e (`v5litepod-1`) | `torch` | eager | 71.84 | 282.38 | 3.5 | baseline | 1/3 |
| TPU v5e (`v5litepod-1`) | `torch` | naive `torch.compile` | 15.05 | 51.71 | 19.3 | baseline | 1/3 |
| TPU v5e (`v5litepod-1`) | `tpu_pallas` | eager (6D pool) | 85.73 | 227.68 | 4.4 | 0.9999425 | 2/3 |
| TPU v5e (`v5litepod-1`) | `tpu_pallas` | naive `torch.compile` | 101.41 | 55.40 | 18.0 | 0.9999425 | 2/3 |
| TPU v6e (`v6e-1`) | `torch` | eager | 56.98 | 195.94 | 5.1 | baseline | 1/3 |
| TPU v6e (`v6e-1`) | `torch` | naive `torch.compile` | 12.80 | 38.71 | 25.8 | baseline | 1/3 |
| TPU v6e (`v6e-1`) | `tpu_pallas` | eager (6D pool) | 66.43 | 187.23 | 5.3 | 0.9998580 | 2/3 |
| TPU v6e (`v6e-1`) | `tpu_pallas` | naive `torch.compile` | 100.91 | 49.00 | 20.4 | 0.9998580 | 2/3 |

Overall status: `ALL PASS` on both TPU v5e and TPU v6e.

## Phase 3, Phase 4, and Phase 5 results on TPU v6e

Phase 3 added standalone per-layer 4D KV leaf tensors and `TpuCompiledDecode` static buckets. Phase 4 tuned `pallas_paged_attention` to group query heads per KV head and skip trailing padded pages. Phase 5 packed all integer step metadata into `StaticStep.flat` and added zero-copy `DeviceTokens` async decode.

| Stage (`tpu_pallas`, TPU v6e) | Batch size | Bucket `(batch, max_pages)` | Step latency (ms) | Throughput (tok/s) | Speedup vs Phase 2 eager | XLA compilations |
|---|---|---|---|---|---|---|
| Phase 2 eager (6D pool) | 1 | dynamic | 187.23 | 5.3 | 1.0x | 3,174 (with naive compile) |
| Phase 3 eager (4D leaf pool) | 1 | dynamic | 69.52 | 14.4 | 2.7x | n/a |
| Phase 3 `TpuCompiledDecode` | 1 | `(1, 16)` | 5.92 | 168.9 | 31.6x | 213 (`99.8%` hits) |
| Phase 3 `TpuCompiledDecode` | 8 | `(8, 16)` | 23.54 | 339.8 | 64.1x | 213 (`99.8%` hits) |
| Phase 4 tuned `TpuCompiledDecode` | 1 | `(1, 16)` | 3.83 | 261.3 | 49.3x | 357 across 4 buckets (`99.7%` hits) |
| Phase 4 tuned `TpuCompiledDecode` | 8 | `(8, 16)` | 4.20 | 1,905.2 | 359.5x | 357 across 4 buckets (`99.7%` hits) |
| Phase 4 tuned `TpuCompiledDecode` | 16 | `(16, 16)` | 5.02 | 3,188.8 | 601.7x | 357 across 4 buckets (`99.7%` hits) |
| Phase 4 tuned `TpuCompiledDecode` | 32 | `(32, 16)` | 6.27 | 5,099.6 | 962.2x | 357 across 4 buckets (`99.7%` hits) |
| Phase 5 sync (1-copy `StaticStep`) | 1 | `(1, 16)` | 3.75 | 266.6 | 50.3x | 354 across 4 buckets (`99.7%` hits) |
| Phase 5 sync (1-copy `StaticStep`) | 8 | `(8, 16)` | 3.86 | 2,071.7 | 390.9x | 354 across 4 buckets (`99.7%` hits) |
| Phase 5 sync (1-copy `StaticStep`) | 16 | `(16, 16)` | 4.40 | 3,634.5 | 685.8x | 354 across 4 buckets (`99.7%` hits) |
| Phase 5 sync (1-copy `StaticStep`) | 32 | `(32, 16)` | 5.87 | 5,448.2 | 1,028.0x | 354 across 4 buckets (`99.7%` hits) |
| Phase 5 async (`DeviceTokens`) | 1 | `(1, 16)` | 3.16 | 316.0 | 59.6x | 354 across 4 buckets (`99.7%` hits) |
| Phase 5 async (`DeviceTokens`) | 8 | `(8, 16)` | 3.26 | 2,451.4 | 462.5x | 354 across 4 buckets (`99.7%` hits) |
| Phase 5 async (`DeviceTokens`) | 16 | `(16, 16)` | 3.78 | 4,231.5 | 798.4x | 354 across 4 buckets (`99.7%` hits) |
| Phase 5 async (`DeviceTokens`) | 32 | `(32, 16)` | 5.12 | 6,244.5 | 1,178.2x | 354 across 4 buckets (`99.7%` hits) |

Static compiled decode matches eager `tpu_pallas` on TPU v6e at cosine `0.9999186` on step 0 and `0.9999426` on step 5. Async `DeviceTokens` decode matched synchronous static decode across all 16 greedy tokens (`async_matches_sync=True`). The Phase 5 run logged `num_compilations=354` across four buckets with `99.7%` cache hits (`143180` of `143534`), `num_unbounded_dynamic_hits=0`, and zero `torch._dynamo` recompile warnings. Overall status: `ALL PASS`.

## XProf trace analysis on TPU v6e

`scripts/tpu/run_torchtpu_e2e.py` captured 5 steady-state decode steps with `torch.profiler` and `TpuProfilerConfig(host_tracer_level=2, device_tracer_level=1)`. `scripts/tpu/gcp_run.sh` downloaded both the Kineto JSON traces and the native XProf (the TPU performance profiler) `.xplane.pb` files before deleting each VM.

| Metric (5 profiled decode steps on TPU v6e) | Phase 3 `(8, 16)` | Phase 4 `(8, 16)` | Phase 5 async `(1, 16)` | Phase 5 async `(8, 16)` | Phase 5 async `(32, 16)` |
|---|---|---|---|---|---|
| Profiled wall time per step (ms) | 24.24 | 4.89 | 2.99 | 3.18 | 5.02 |
| PJRT launches per step | 10 | 3 | 3 | 3 | 3 |
| Host `CopyTpuToCpu` syncs per step | 8 | 1 | 0 | 0 | 0 |
| TPU XLA Modules time per step (ms) | 18.11 | 1.93 | 1.67 | 1.94 | 4.24 |
| Pallas `_decode_fn` average per layer (us) | 714.5 | 31.2 | 6.7 | 31.2 | 123.6 |
| `tpu_decode.inputs` host time (ms) | 0.51 | 0.27 | 0.06 | 0.06 | 0.06 |
| `tpu_decode.forward` host launch (ms) | 1.22 | 0.88 | 0.84 | 0.85 | 0.97 |

Five conclusions follow from the traces:

1. Standalone 4D per-layer KV tensors cut eager decode time from `187.23 ms` to `69.52 ms` (2.7x faster). Static bucketing in `TpuCompiledDecode` collapses all 24 layers into one XLA executable (`tpu_compiled_decode_L212_split*_fwd`). That cuts PJRT (the TPU runtime launch interface) launches from `1,051` per step to `3` per step (`as_strided`, forward, and `argmax`).
2. Grouping query heads by KV head (`7:1` GQA on `Qwen2.5-0.5B`) and skipping padded pages cut Pallas `_decode_fn` latency sharply. Per-layer time dropped `14.3x` at `b=1` (`95.6 us` to `6.7 us`) and `22.9x` at `b=8` (`714.5 us` to `31.2 us`). At `b=8`, total Pallas time dropped from `17.15 ms/step` to `0.75 ms/step`.
3. Non-attention ops across all 24 layers stay flat at `1.18` to `1.40 ms/step` from `b=1` to `b=32`. That is close to the `0.62 ms` HBM bandwidth floor for streaming 1 GB of `bfloat16` weights on TPU v6e (`1.6 TB/s`).
4. Packing `block_tables`, `seq_lens`, and `position_ids` into `StaticStep.flat` cut synchronous `tpu_decode.begin` at `b=32` from `1.34 ms` to `0.39 ms` (3.5x faster). Zero-copy `DeviceTokens` cut `tpu_decode.inputs` to `0.06 ms` and removed every per-step `CopyTpuToCpu` sync. Throughput rose to `316.0 tok/s` at `b=1`, `2,451.4 tok/s` at `b=8`, and `6,244.5 tok/s` at `b=32`.
5. In the Phase 5 async traces, `step.flat.copy_(staging)` inside `tpu_decode.begin` blocks for `2.30 ms` at `b=1` and `4.59 ms` at `b=32`. Because each bucket owns one `step.flat` buffer, step `t+1` waits for step `t` to release `step.flat` before starting `tpu_decode.forward` (`0.84` to `0.97 ms`).

## Hardware compatibility notes

1. `torch.tpu.is_available()` is an internal PrivateUse1 hook in `torch-tpu==0.3.0` and raises `RuntimeError`. `src/mini_infer/device.py` uses `torch.accelerator.is_available()` and `torch.accelerator.synchronize()` first.
2. `torch.tpu.pallas.jax_op` reads runtime function annotations and rejects `Any`. `src/mini_infer/backends/tpu/torchtpu_ops.py` assigns real `jax.Array` runtime annotations before registration.
3. On both TPU v5e and TPU v6e, `tpu_pallas` matches `torch` at cosine above `0.9998`. It also matches 2 of 3 FP32 CPU golden samples completely (11/16 on sample 0 on v5e, 13/16 on v6e).

## Next optimization steps

1. Double-buffer `StaticStep.flat` (ping-pong two buffers per bucket) in `TpuCompiledDecode`. That removes the `step.flat.copy_` hazard wait and overlaps `tpu_decode.forward` (`0.85 ms`) behind TPU execution, moving `b=1` toward `550 tok/s` and `b=32` toward `7,400 tok/s`.
2. Add a multi-chip `tpu_dist` tensor-parallel smoke test for larger models (such as 7B or 14B) on `v6e-4` or `v5litepod-4`.
