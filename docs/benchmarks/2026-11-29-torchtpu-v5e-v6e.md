# TorchTPU on TPU v5e and TPU v6e: end-to-end ModelRunner parity, static bucketing, Pallas tuning, and async pipelining

Date: 2026-11-29 (updated 2026-12-02)
Hardware: Spot GCP `v5litepod-1` (`us-west1-c`), `v5litepod-4` (`us-south1-a`), `v6e-1` (`europe-west4-a`), and `v6e-4` (`europe-west4-a`)
Software: `torch==2.15.0+cpu`, `torch-tpu==0.3.0`, `libtpu==0.0.53.2`, `jax==0.10.2`, `transformers==5.24.1`
Models: `Qwen/Qwen2.5-0.5B-Instruct` (`bfloat16`, single-chip) and `Qwen/Qwen2.5-7B-Instruct` (`bfloat16`, `TP=4`)
Runners: `scripts/tpu/run_torchtpu_e2e.py` and `scripts/tpu/run_torchtpu_tp_e2e.py` via `scripts/tpu/gcp_run.sh`

## What this measures

This report records end-to-end `ModelRunner` runs on real TPU hardware through TorchTPU (ADR-060). Every run executes standard PyTorch models on `device="tpu"` with no JAX model rewrite. The runs track eight optimization stages:

1. Phase 2 baseline: materialized PyTorch SDPA (`torch`) vs ADR-024 Pallas paged attention (`tpu_pallas`) over a 6D `"heads_first"` `BlockPool`.
2. Phase 3 static bucketing: standalone per-layer 4D KV leaf tensors plus `TpuCompiledDecode` with fixed `(batch, max_pages)` buckets and `PagedKVCache.begin_static_step`.
3. Phase 4 Pallas kernel tuning: GQA head grouping (`grid = (num_seqs, num_kv_heads, max_pages)`), empty-page skipping, parallel `dimension_semantics`, one coalesced input copy, and batched `argmax`.
4. Phase 5 host-pipeline tuning: packing `block_tables`, `seq_lens`, and `position_ids` into `StaticStep.flat` (one H2D copy per step) plus zero-copy async `DeviceTokens` sampling on TPU.
5. Phase 6 non-blocking H2D pipelining: `non_blocking=True` on TPU copies with a 4-slot host `staging_ring` in `StaticStep` so CPU step preparation overlaps TPU execution completely.
6. Phase 7 multi-chip tensor parallelism: `TP=4` on `Qwen/Qwen2.5-7B-Instruct` across `v5litepod-4` with `tpu_dist`, sharded KV heads, CPU-staged weight slicing, `tpu_pallas`, and `TpuCompiledDecode`.
7. Phase 8 SPMD collective fusion: non-persistent rank-bound buffers in `VocabParallelEmbedding`, `@torch.tpu.distributed.spmd_safe` in `TpuCompiledDecode`, and `TORCH_TPU_SPMD_HANDSHAKE_STAGE=COMPILE_STAGE`.
8. Phase 9 prefill, KV scatter, and TPU page-size tuning: GQA-grouped, Q-tiled, causal-skipping Pallas prefill and mixed kernels, 3-axis heads-first KV scatter, `page_bucket=4`, non-blocking `DeviceTokens.gather()` on TPU, and TPU-native `block_size=64` and `128` on Spot `v6e-1` and `v6e-4`.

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

## Phase 9 long-context and TPU v6e results (`v6e-1` and `v6e-4`)

Phase 9 upgraded `pallas_paged_prefill_attention` and `pallas_paged_mixed_attention` with GQA head grouping, power-of-two query tiling (`bq <= 128`, `q_per_kv * bq <= 512`), causal upper-triangle page skipping, and parallel `dimension_semantics`. It also switched heads-first KV scatter writes to index all three leading axes (`head_ids`, `block_ids`, `slots`) so XLA avoids `{3,0,2,1}` layout transposes when `num_kv_heads > 1`, lowered the smallest default page bucket to `4`, and enabled `non_blocking=True` in `DeviceTokens.gather()` on TPU.

### Single-chip TPU v6e-1 page-size sweep (`Qwen/Qwen2.5-0.5B-Instruct`, ~830 MB KV pool)

Each run sized `num_blocks` to hold 32 concurrent 2,048-token sequences (`4,288` blocks at `block_size=16`, `1,120` at `64`, `608` at `128`). The `block_size=128` run also includes the 3-axis KV scatter fix and `page_bucket=4`.

| Workload (`v6e-1`, `tpu_pallas`, async decode) | `block_size=16` | `block_size=64` | `block_size=128` (with scatter + bucket=4) | Speedup (`128` vs `16`) |
|---|---|---|---|---|
| Short context decode (`b=32`) | 11.37 ms (2,814.8 tok/s) | 11.20 ms (2,858.2 tok/s) | 6.69 ms (4,782.7 tok/s) | 1.70x |
| Context 1,024 prefill (`b=1`) | 71.56 ms (14,309.9 tok/s) | 66.02 ms (15,509.4 tok/s) | 70.70 ms (14,483.8 tok/s) | 1.01x |
| Context 1,024 decode (`b=8`) | 26.89 ms (297.5 tok/s) | 12.86 ms (622.1 tok/s) | 8.01 ms (998.9 tok/s) | 3.36x |
| Context 1,024 decode (`b=16`) | 46.95 ms (340.8 tok/s) | 17.85 ms (896.2 tok/s) | 10.29 ms (1,554.2 tok/s) | 4.56x |
| Context 1,024 decode (`b=32`) | 86.47 ms (370.1 tok/s) | 27.95 ms (1,144.9 tok/s) | 13.61 ms (2,351.2 tok/s) | 6.35x |
| Context 2,048 prefill (`b=1`) | 136.91 ms (14,958.8 tok/s) | 76.72 ms (26,693.5 tok/s) | 74.70 ms (27,414.7 tok/s) | 1.83x |
| Context 2,048 decode (`b=8`) | 36.28 ms (220.5 tok/s) | 15.42 ms (518.8 tok/s) | 9.90 ms (808.1 tok/s) | 3.66x |
| Context 2,048 decode (`b=16`) | 65.55 ms (244.1 tok/s) | 22.98 ms (696.3 tok/s) | 14.07 ms (1,137.2 tok/s) | 4.66x |
| Context 2,048 decode (`b=32`) | 123.66 ms (258.8 tok/s) | 38.20 ms (837.7 tok/s) | 22.41 ms (1,427.7 tok/s) | 5.52x |

Every run printed `ALL PASS` with `async_matches_sync=True`, `step0_cos=0.9999186`, and `step5_cos=0.9999426`. XProf traces showed two causes behind the speedup:

1. Each Pallas decode grid step carries about `0.55 us` of fixed DMA setup overhead on TPU. Raising `block_size` from `16` to `128` cuts page count by `8x` and fills the 128-lane TPU tile, speeding up 1,024-token `b=32` decode by `6.35x` and 2,048-token `b=32` decode by `5.52x`.
2. Before the 3-axis scatter fix, `k_pool[:, block_ids, slots]` forced XLA to copy the entire 830 MB KV pool through layout `{3,0,2,1}` on every layer (`6.6 ms/step` overhead on the 4,288-block pool). Indexing `(head_ids, block_ids, slots)` removes that `{3,0,2,1}` transpose.

### Multi-chip TPU v6e-4 TP=4 results (`Qwen/Qwen2.5-7B-Instruct`, `block_size=128`)

Spot `v6e-4` (`europe-west4-a`, 4x Trillium chips, `6.4 TB/s` aggregate HBM bandwidth, `num_blocks=608`, `block_size=128`) ran `Qwen/Qwen2.5-7B-Instruct` with SPMD collective fusion and `page_bucket=4`.

| Workload (`TP=4`, `Qwen/Qwen2.5-7B-Instruct`, `v6e-4`, `block_size=128`) | Batch size | Step latency (ms) | Throughput (tok/s) | TPU duty cycle |
|---|---|---|---|---|
| Short context sync decode | 1 | 7.61 | 131.4 | n/a |
| Short context sync decode | 8 | 6.21 | 1,287.4 | n/a |
| Short context sync decode | 16 | 6.41 | 2,496.6 | n/a |
| Short context sync decode | 32 | 6.50 | 4,925.0 | n/a |
| Short context async decode | 1 | 6.87 | 145.5 | 99.5% |
| Short context async decode | 8 | 5.28 | 1,515.5 | 99.4% |
| Short context async decode | 16 | 5.33 | 3,003.5 | n/a |
| Short context async decode | 32 | 5.40 | 5,928.2 | 99.1% |
| Context 1,024 async decode | 8 | 5.30 | 1,510.0 | n/a |
| Context 1,024 async decode | 16 | 5.45 | 2,935.8 | n/a |
| Context 1,024 async decode | 32 | 7.23 | 4,423.5 | n/a |
| Context 2,048 async decode | 8 | 5.42 | 1,477.0 | n/a |
| Context 2,048 async decode | 16 | 6.94 | 2,305.1 | n/a |
| Context 2,048 async decode | 32 | 10.60 | 3,017.9 | n/a |

All four ranks agreed on eager greedy outputs (`ranks_agree=True`). Static compiled logits matched eager at cosine `0.9999472` on step 0 and `0.9998020` on step 5, with `async_matches_sync=True` and overall status `ALL PASS`.

Rank-0 XProf traces on `v6e-4` confirmed:

1. At `b=32` (short context, `page_bucket=4`), all 28 `pallas_decode` calls took `0.491 ms` total (`17.5 us/layer`), all 56 KV `scatter` writes took `0.125 ms` total (`2.2 us/write`), all 58 ICI `all-reduce` collectives took `0.702 ms`, and zero KV layout copies ran. Steady-state TPU duty cycle stayed between `99.1%` and `99.5%` (`0.038` to `0.057 ms` inter-step gaps).
2. At `b=8` and `b=32`, `block_size=128` kept 1,024-token decode at `5.30 ms/step` (`1,510.0 tok/s`) and `7.23 ms/step` (`4,423.5 tok/s`), and served 65,536 cached KV tokens (`b=32`, context 2,048) at `3,017.9 tok/s`.
3. At `b=1`, XLA lowered the single-element KV scatter on the 608-block (`20 MB/tensor`) pool into a non-aliased copy (`2.12 ms` across 51 copies), making `b=1` (`6.87 ms`) slower than `b=8` (`5.28 ms`). Padding `b=1` into `batch_bucket=2` avoids this 1-element scatter copy when single-stream latency on large pools is the priority.

## Hardware compatibility notes

1. `torch.tpu.is_available()` is an internal PrivateUse1 hook in `torch-tpu==0.3.0` and raises `RuntimeError`. `src/mini_infer/device.py` uses `torch.accelerator.is_available()` and `torch.accelerator.synchronize()` first.
2. `torch.tpu.pallas.jax_op` reads runtime function annotations and rejects `Any`. `src/mini_infer/backends/tpu/torchtpu_ops.py` assigns real `jax.Array` runtime annotations before registration.
3. On both TPU v5e and TPU v6e, `tpu_pallas` matches `torch` at cosine above `0.9998`. It also matches 2 of 3 FP32 CPU golden samples completely (11/16 on sample 0 on v5e, 13/16 on v6e).
4. For `head_dim < 128` (such as `Qwen2.5-0.5B` with `head_dim=64`), XLA default layout assignment places `num_blocks` minormost (`{1,3,2,0}`). Models with `head_dim >= 128` (`Qwen2.5-7B/14B/32B`, `Llama-3`, `Qwen3`) naturally keep `{3,2,1,0}` with zero KV pool copies.

## Next optimization steps

1. Compile bucketed prefill shapes for multi-chip `TP=4` so 1,024-token and 2,048-token prefill fuse ICI collectives like decode does.
2. Evaluate `pages_per_compute_block` inside Pallas decode for 8K to 32K context lengths.
