# TorchTPU on TPU v5e and TPU v6e: end-to-end ModelRunner parity, static bucketing, Pallas tuning, and XProf traces

Date: 2026-11-29
Hardware: Spot GCP `v5litepod-1` (`us-west1-c`, runtime `v2-alpha-tpuv5-lite`) and Spot GCP `v6e-1` (`europe-west4-a`, runtime `v2-alpha-tpuv6e`)
Software: `torch==2.15.0+cpu`, `torch-tpu==0.3.0`, `libtpu==0.0.53.2`, `jax==0.10.2`, `transformers==5.24.1`
Model: `Qwen/Qwen2.5-0.5B-Instruct` (`bfloat16`, `block_size=16`, `num_blocks=256` in Phase 2/3, `512` in Phase 4)
Runner: `scripts/tpu/run_torchtpu_e2e.py` via `scripts/tpu/gcp_run.sh`

## What this measures

This report records end-to-end `ModelRunner` runs on real TPU hardware through TorchTPU (ADR-060). Every run executes the standard PyTorch `Qwen2ForCausalLM` model on `device="tpu"` with no JAX model rewrite. The runs track four stages of optimization:

1. Phase 2 baseline: materialized PyTorch SDPA (`torch`) vs ADR-024 Pallas paged attention (`tpu_pallas`) over a 6D `"heads_first"` `BlockPool`.
2. Phase 3 static bucketing: standalone per-layer 4D KV leaf tensors plus `TpuCompiledDecode` with fixed `(batch, max_pages)` buckets and `PagedKVCache.begin_static_step`.
3. Phase 4 Pallas kernel tuning: GQA head grouping (`grid = (num_seqs, num_kv_heads, max_pages)`), empty-page skipping, parallel `dimension_semantics`, one coalesced input copy, and batched `argmax`.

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

## Phase 3 and Phase 4 results on TPU v6e

Phase 3 added standalone per-layer 4D KV leaf tensors and `TpuCompiledDecode` static buckets. Phase 4 tuned `pallas_paged_attention` to group query heads per KV head, skip trailing padded pages, and batch `argmax` into one device-to-host transfer.

| Stage (`tpu_pallas`, TPU v6e) | Batch size | Bucket `(batch, max_pages)` | Step latency (ms) | Throughput (tok/s) | Speedup vs Phase 2 eager | XLA compilations |
|---|---|---|---|---|---|---|
| Phase 2 eager (6D pool) | 1 | dynamic | 187.23 | 5.3 | 1.0x | 3,174 (with naive compile) |
| Phase 3 eager (4D leaf pool) | 1 | dynamic | 69.52 | 14.4 | 2.7x | n/a |
| Phase 3 `TpuCompiledDecode` | 1 | `(1, 16)` | 5.92 | 168.9 | 31.6x | 213 (`99.8%` hits) |
| Phase 3 `TpuCompiledDecode` | 8 | `(8, 16)` | 23.54 | 339.8 | 64.1x | 213 (`99.8%` hits) |
| Phase 4 eager (tuned Pallas) | 1 | dynamic | 62.66 | 16.0 | 3.0x | n/a |
| Phase 4 tuned `TpuCompiledDecode` | 1 | `(1, 16)` | 3.83 | 261.3 | 49.3x | 357 across 4 buckets (`99.7%` hits) |
| Phase 4 tuned `TpuCompiledDecode` | 8 | `(8, 16)` | 4.20 | 1,905.2 | 359.5x | 357 across 4 buckets (`99.7%` hits) |
| Phase 4 tuned `TpuCompiledDecode` | 16 | `(16, 16)` | 5.02 | 3,188.8 | 601.7x | 357 across 4 buckets (`99.7%` hits) |
| Phase 4 tuned `TpuCompiledDecode` | 32 | `(32, 16)` | 6.27 | 5,099.6 | 962.2x | 357 across 4 buckets (`99.7%` hits) |

Static compiled decode matches eager `tpu_pallas` on TPU v6e at cosine `0.9999186` on step 0 and `0.9999426` on step 5. The Phase 4 run logged `num_compilations=357` across four buckets (`(1, 16)` through `(32, 16)`) with `99.7%` cache hits (`136247` of `136604`). It had `num_unbounded_dynamic_hits=0` and zero `torch._dynamo` recompile warnings. Overall status: `ALL PASS`.

## XProf trace analysis on TPU v6e

`scripts/tpu/run_torchtpu_e2e.py` captured 5 steady-state decode steps for each mode with `torch.profiler` and `TpuProfilerConfig(host_tracer_level=2, device_tracer_level=1)`. `scripts/tpu/gcp_run.sh` downloaded both the Kineto JSON traces and the native XProf (the TPU performance profiler) `.xplane.pb` files before deleting each VM.

| Metric (5 profiled decode steps on TPU v6e) | Phase 3 `(1, 16)` | Phase 3 `(8, 16)` | Phase 4 `(1, 16)` | Phase 4 `(8, 16)` | Phase 4 `(16, 16)` | Phase 4 `(32, 16)` |
|---|---|---|---|---|---|---|
| Profiled wall time per step (ms) | 6.31 | 24.24 | 4.21 | 4.89 | 5.92 | 7.61 |
| PJRT launches per step | 3 | 10 | 3 | 3 | 3 | 3 |
| Host `CopyTpuToCpu` syncs per step | 1 | 8 | 1 | 1 | 1 | 1 |
| TPU XLA Modules time per step (ms) | 3.46 | 18.11 | 1.66 | 1.93 | 2.72 | 4.24 |
| TPU XLA Ops time per step (ms) | 3.41 | 18.10 | 1.56 | 1.92 | 2.71 | 4.23 |
| Pallas `_decode_fn` total per step (ms) | 2.30 | 17.15 | 0.16 | 0.75 | 1.49 | 2.97 |
| Pallas `_decode_fn` average per layer (us) | 95.6 | 714.5 | 6.7 | 31.2 | 61.9 | 123.6 |
| Pallas share of TPU XLA Ops time | 67.3% | 94.7% | 10.3% | 38.9% | 54.9% | 70.2% |
| All other TPU ops per step (ms) | 1.12 | 0.95 | 1.40 | 1.18 | 1.22 | 1.26 |

Four conclusions follow from the Phase 3 and Phase 4 traces:

1. Standalone 4D per-layer KV tensors cut eager decode time from `187.23 ms` to `69.52 ms` (2.7x faster). Static bucketing in `TpuCompiledDecode` collapses all 24 layers into one XLA executable (`tpu_compiled_decode_L212_split*_fwd`). That cuts PJRT (the TPU runtime launch interface) launches from `1,051` per step to `3` per step (`as_strided`, forward, and `argmax`).
2. Grouping query heads by KV head (`7:1` GQA on `Qwen2.5-0.5B`) and skipping padded pages cut Pallas `_decode_fn` latency sharply. Per-layer time dropped `14.3x` at `b=1` (`95.6 us` to `6.7 us`) and `22.9x` at `b=8` (`714.5 us` to `31.2 us`). At `b=8`, total Pallas time dropped from `17.15 ms/step` to `0.75 ms/step`.
3. Non-attention ops across all 24 layers stay flat at `1.18` to `1.40 ms/step` from `b=1` to `b=32`. That is close to the `0.62 ms` HBM bandwidth floor for streaming 1 GB of `bfloat16` weights on TPU v6e (`1.6 TB/s`).
4. Host overhead between steps stays nearly constant at `2.0` to `2.3 ms/step` across all batch sizes. That time covers `begin_static_decode` host-to-TPU copies, TorchDynamo guard lookup, and one synchronous `argmax` transfer. At `b=1`, host time is `57%` of step wall time. At `b=32`, TPU execution is `68%` of step wall time, and throughput reaches `5,099.6 tok/s` on one chip.

## Hardware compatibility notes

1. `torch.tpu.is_available()` is an internal PrivateUse1 hook in `torch-tpu==0.3.0` and raises `RuntimeError`. `src/mini_infer/device.py` uses `torch.accelerator.is_available()` and `torch.accelerator.synchronize()` first.
2. `torch.tpu.pallas.jax_op` reads runtime function annotations and rejects `Any`. `src/mini_infer/backends/tpu/torchtpu_ops.py` assigns real `jax.Array` runtime annotations before registration.
3. On both TPU v5e and TPU v6e, `tpu_pallas` matches `torch` at cosine above `0.9998`. It also matches 2 of 3 FP32 CPU golden samples completely (11/16 on sample 0 on v5e, 13/16 on v6e).

## Next optimization steps

1. Overlap host-to-device copies and sample on TPU via `DeviceTokens`. Removing the `2.1 ms/step` host sync gap can push `b=1` past `400 tok/s`.
2. Pack `write_block_ids`, `write_slots`, `block_tables`, and `seq_lens` into one host-to-TPU transfer in `PagedKVCache.begin_static_decode` for TPU pools.
3. Add a multi-chip `tpu_dist` tensor-parallel smoke test for larger models (such as 7B or 14B) on `v6e-4` or `v5litepod-4`.
