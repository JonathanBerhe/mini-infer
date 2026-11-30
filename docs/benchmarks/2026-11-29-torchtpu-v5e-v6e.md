# TorchTPU on TPU v5e and TPU v6e: end-to-end ModelRunner parity, static bucketing, Pallas tuning, and async pipelining

Date: 2026-11-29
Hardware: Spot GCP `v5litepod-1` (`us-west1-c`, runtime `v2-alpha-tpuv5-lite`) and Spot GCP `v6e-1` (`europe-west4-a`, runtime `v2-alpha-tpuv6e`)
Software: `torch==2.15.0+cpu`, `torch-tpu==0.3.0`, `libtpu==0.0.53.2`, `jax==0.10.2`, `transformers==5.24.1`
Model: `Qwen/Qwen2.5-0.5B-Instruct` (`bfloat16`, `block_size=16`, `num_blocks=256` in Phase 2/3, `512` in Phase 4/5/6)
Runner: `scripts/tpu/run_torchtpu_e2e.py` via `scripts/tpu/gcp_run.sh`

## What this measures

This report records end-to-end `ModelRunner` runs on real TPU hardware through TorchTPU (ADR-060). Every run executes the standard PyTorch `Qwen2ForCausalLM` model on `device="tpu"` with no JAX model rewrite. The runs track five optimization stages:

1. Phase 2 baseline: materialized PyTorch SDPA (`torch`) vs ADR-024 Pallas paged attention (`tpu_pallas`) over a 6D `"heads_first"` `BlockPool`.
2. Phase 3 static bucketing: standalone per-layer 4D KV leaf tensors plus `TpuCompiledDecode` with fixed `(batch, max_pages)` buckets and `PagedKVCache.begin_static_step`.
3. Phase 4 Pallas kernel tuning: GQA head grouping (`grid = (num_seqs, num_kv_heads, max_pages)`), empty-page skipping, parallel `dimension_semantics`, one coalesced input copy, and batched `argmax`.
4. Phase 5 host-pipeline tuning: packing `block_tables`, `seq_lens`, and `position_ids` into `StaticStep.flat` (one H2D copy per step) plus zero-copy async `DeviceTokens` sampling on TPU.
5. Phase 6 non-blocking H2D pipelining: `non_blocking=True` on TPU copies with a 4-slot host `staging_ring` in `StaticStep` so CPU step preparation overlaps TPU execution completely.
6. Phase 7 multi-chip tensor parallelism: `TP=4` on `Qwen/Qwen2.5-7B-Instruct` across `v5litepod-4` with `tpu_dist`, sharded KV heads, CPU-staged weight slicing, `tpu_pallas`, and `TpuCompiledDecode`.
7. Phase 8 SPMD collective fusion: non-persistent rank-bound buffers in `VocabParallelEmbedding`, `@torch.tpu.distributed.spmd_safe` in `TpuCompiledDecode`, and `TORCH_TPU_SPMD_HANDSHAKE_STAGE=COMPILE_STAGE`.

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

## Phase 6 non-blocking H2D pipelining results on TPU v5e

Phase 6 switched TPU `StaticStep` copies to `non_blocking=True` backed by a 4-slot host `staging_ring`. Because all four `v6e-1` zones lacked capacity during this window, Phase 6 ran on Spot TPU v5e (`v5litepod-1` in `us-west1-c`, 819 GB/s HBM).

| Stage (`tpu_pallas`, TPU v5e) | Batch size | Bucket `(batch, max_pages)` | Step latency (ms) | Throughput (tok/s) | Speedup vs Phase 2 v5e eager | TPU forward time (ms) |
|---|---|---|---|---|---|---|
| Phase 2 eager (6D pool) | 1 | dynamic | 227.68 | 4.4 | 1.0x | n/a |
| Phase 6 eager (tuned Pallas) | 1 | dynamic | 88.82 | 11.3 | 2.6x | n/a |
| Phase 6 sync | 1 | `(1, 16)` | 4.81 | 207.9 | 47.3x | 2.45 |
| Phase 6 sync | 8 | `(8, 16)` | 4.59 | 1,744.5 | 396.5x | 2.46 |
| Phase 6 sync | 16 | `(16, 16)` | 5.36 | 2,984.1 | 678.2x | n/a |
| Phase 6 sync | 32 | `(32, 16)` | 6.54 | 4,889.3 | 1,111.2x | 4.63 |
| Phase 6 async (`non_blocking=True`) | 1 | `(1, 16)` | 2.54 | 393.7 | 89.5x | 2.45 |
| Phase 6 async (`non_blocking=True`) | 8 | `(8, 16)` | 2.46 | 3,253.6 | 739.5x | 2.46 |
| Phase 6 async (`non_blocking=True`) | 16 | `(16, 16)` | 3.10 | 5,169.2 | 1,174.8x | n/a |
| Phase 6 async (`non_blocking=True`) | 32 | `(32, 16)` | 4.36 | 7,338.7 | 1,667.9x | 4.63 |

On TPU v5e, eager `tpu_pallas`, synchronous static decode, and async non-blocking `DeviceTokens` decode produced identical 16-token greedy outputs (`greedy_tokens_identical=True`, `async_matches_sync=True`). Static compiled logits matched eager at cosine `0.9997435` on step 0 and `0.9999335` on step 5. The run logged `num_compilations=354` across four buckets with `99.7%` cache hits (`143180` of `143534`), `num_unbounded_dynamic_hits=0`, and zero `torch._dynamo` recompile warnings. Overall status: `ALL PASS`.

## XProf trace analysis

`scripts/tpu/run_torchtpu_e2e.py` captured 5 steady-state decode steps with `torch.profiler` and `TpuProfilerConfig(host_tracer_level=2, device_tracer_level=1)`. `scripts/tpu/gcp_run.sh` downloaded both the Kineto JSON traces and the native XProf (the TPU performance profiler) `.xplane.pb` files before deleting each VM.

| Metric (5 profiled decode steps) | Phase 3 v6e `(8, 16)` | Phase 5 async v6e `(32, 16)` | Phase 6 async v5e `(1, 16)` | Phase 6 async v5e `(8, 16)` | Phase 6 async v5e `(32, 16)` |
|---|---|---|---|---|---|
| Unprofiled step wall time (ms) | 23.54 | 5.12 | 2.54 | 2.46 | 4.36 |
| TPU forward executable time (ms) | 17.99 | 4.10 | 2.45 | 2.46 | 4.63 |
| Inter-step TPU idle gap (ms) | 6.25 | 1.71 | 0.04 | 0.04 | 0.04 |
| TPU duty cycle | 74.2% | 70.6% | 98.4% | 98.4% | 99.1% |
| Pallas `_decode_fn` average per layer (us) | 714.5 | 123.6 | 6.0 | 29.8 | 117.6 |
| CPU enqueue time per step (ms) | 2.73 | 5.95 | 1.60 | 1.53 | 1.64 |

Five conclusions follow from the traces:

1. Standalone 4D per-layer KV tensors cut eager decode time on v6e from `187.23 ms` to `69.52 ms` (2.7x faster). Static bucketing in `TpuCompiledDecode` collapses all 24 layers into one XLA executable (`embedding_L105_split*_fwd`). That cuts PJRT (the TPU runtime launch interface) launches from `1,051` per step to `3` per step (`as_strided`, forward, and `argmax`).
2. Grouping query heads by KV head (`7:1` GQA on `Qwen2.5-0.5B`) and skipping padded pages cut Pallas `_decode_fn` latency sharply. On v6e, per-layer time dropped `14.3x` at `b=1` (`95.6 us` to `6.7 us`) and `22.9x` at `b=8` (`714.5 us` to `31.2 us`). On v5e, per-layer Pallas time is `6.0 us` at `b=1`, `29.8 us` at `b=8`, and `117.6 us` at `b=32`.
3. Packing `block_tables`, `seq_lens`, and `position_ids` into `StaticStep.flat` cut synchronous `tpu_decode.begin` at `b=32` from `1.34 ms` to `0.39 ms` (3.5x faster). Zero-copy `DeviceTokens` cut `tpu_decode.inputs` to `0.06 ms` and removed every per-step `CopyTpuToCpu` sync.
4. In Phase 5, `step.flat.copy_(staging, non_blocking=False)` issued `TransferToDevice` in `0.15 ms` and then blocked until the prior step finished (`4.59 ms` at `b=32`). That wait left a `1.71 ms` TPU idle gap on every step.
5. In Phase 6, `non_blocking=True` with a 4-slot `staging_ring` dropped CPU enqueue time to `1.53` to `1.64 ms/step`, hidden behind TPU compute. The inter-step TPU gap fell from `1.71 ms` to `0.04 ms` (just `tt_jit_argmax`). That reached `98.4%` to `99.1%` TPU duty cycle and `7,338.7 tok/s` at `b=32` on one Spot TPU v5e chip.

## Phase 7 and Phase 8 multi-chip TP=4 results on Spot TPU v5e-4 (`Qwen/Qwen2.5-7B-Instruct`)

Phase 7 ran `Qwen/Qwen2.5-7B-Instruct` (`bfloat16`, 15.2 GB, 28 layers, `head_dim=128`) across 4 TPU v5e chips (`v5litepod-4` in `us-south1-a`, `2x2` ICI mesh). `torchrun --nproc_per_node=4 scripts/tpu/run_torchtpu_tp_e2e.py` gave each chip `1` KV head, `7` Q heads, and `3.8 GB` of weights. Phase 8 added SPMD collective fusion (`spmd_safe`, `TORCH_TPU_SPMD_HANDSHAKE_STAGE=COMPILE_STAGE`, and rank-bound buffers in `VocabParallelEmbedding`). That lets TorchTPU fuse all 28 layers and 58 collectives into one XLA executable.

| Stage (`TP=4`, `Qwen/Qwen2.5-7B-Instruct`, `v5litepod-4`) | Batch size | Step latency (ms) | Throughput (tok/s) | XLA modules/step | TPU forward (ms) | Inter-step gap (ms) | TPU duty cycle |
|---|---|---|---|---|---|---|---|
| Phase 7 sync (skinny collectives) | 1 | 15.42 | 64.8 | 148 | n/a | n/a | n/a |
| Phase 7 async (skinny collectives) | 1 | 14.31 | 69.9 | 148 | 6.04 | n/a | n/a |
| Phase 7 async (skinny collectives) | 8 | 13.44 | 595.4 | 148 | 6.00 | n/a | n/a |
| Phase 7 async (skinny collectives) | 16 | 13.78 | 1,161.2 | 148 | n/a | n/a | n/a |
| Phase 7 async (skinny collectives) | 32 | 14.21 | 2,251.2 | 148 | 7.80 | n/a | n/a |
| Phase 8 sync (SPMD fused) | 1 | 7.92 | 126.3 | 3 | n/a | n/a | n/a |
| Phase 8 sync (SPMD fused) | 8 | 8.14 | 982.6 | 3 | n/a | n/a | n/a |
| Phase 8 sync (SPMD fused) | 16 | 8.62 | 1,856.8 | 3 | n/a | n/a | n/a |
| Phase 8 sync (SPMD fused) | 32 | 9.48 | 3,374.7 | 3 | n/a | n/a | n/a |
| Phase 8 async (SPMD fused) | 1 | 5.55 | 180.2 | 3 | 5.42 | 0.035 | 99.4% |
| Phase 8 async (SPMD fused) | 8 | 5.70 | 1,403.3 | 3 | 5.62 | 0.034 | 99.4% |
| Phase 8 async (SPMD fused) | 16 | 6.15 | 2,602.6 | 3 | n/a | n/a | n/a |
| Phase 8 async (SPMD fused) | 32 | 6.93 | 4,620.0 | 3 | 7.00 | 0.056 | 99.2% |

All four ranks agreed on eager greedy outputs (`ranks_agree=True`). Static compiled logits matched eager at cosine `0.9995172` on step 0 and `0.9999470` on step 5. Async `DeviceTokens` matched synchronous compiled decode across all 16 greedy tokens (`async_matches_sync=True`). Overall status: `ALL PASS`.

Three points stand out in the Phase 8 rank-0 XProf traces:

1. SPMD collective fusion collapsed the 28-layer `TP=4` forward from `148` XLA sub-modules to `3` (`as_strided`, one fused 28-layer forward, and `argmax`).
2. CPU enqueue time dropped from `6.0 ms/step` to `1.70` to `1.83 ms/step`, hidden behind TPU compute. Inter-step TPU gaps dropped to `0.034` to `0.056 ms`. TPU duty cycle reached `99.2%` to `99.4%` across all four chips.
3. On four TPU v5e chips (`3,276 GB/s` aggregate HBM bandwidth), streaming `15.2 GB` of `bfloat16` weights has a `4.64 ms` floor. End-to-end `b=1` decode ran in `5.55 ms` (`83.6%` of raw HBM speed of light), and `b=32` reached `4,620.0 tok/s`.

## Hardware compatibility notes

1. `torch.tpu.is_available()` is an internal PrivateUse1 hook in `torch-tpu==0.3.0` and raises `RuntimeError`. `src/mini_infer/device.py` uses `torch.accelerator.is_available()` and `torch.accelerator.synchronize()` first.
2. `torch.tpu.pallas.jax_op` reads runtime function annotations and rejects `Any`. `src/mini_infer/backends/tpu/torchtpu_ops.py` assigns real `jax.Array` runtime annotations before registration.
3. On both TPU v5e and TPU v6e, `tpu_pallas` matches `torch` at cosine above `0.9998`. It also matches 2 of 3 FP32 CPU golden samples completely (11/16 on sample 0 on v5e, 13/16 on v6e).

## Next optimization steps

1. Re-run Phase 6 and Phase 8 on TPU v6e (`v6e-1` and `v6e-4`) once capacity opens to record `99%` duty-cycle throughput at `1.6 TB/s` per chip.
2. Test longer context buckets (`max_pages=64` and `256`) and multi-page Pallas tiling for long-context decode.
