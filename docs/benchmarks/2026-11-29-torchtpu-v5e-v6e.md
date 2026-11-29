# TorchTPU on TPU v5e and TPU v6e: end-to-end ModelRunner parity, static bucketing, and XProf traces

Date: 2026-11-29
Hardware: Spot GCP `v5litepod-1` (`us-west1-c`, runtime `v2-alpha-tpuv5-lite`) and Spot GCP `v6e-1` (`europe-west4-a`, runtime `v2-alpha-tpuv6e`)
Software: `torch==2.15.0+cpu`, `torch-tpu==0.3.0`, `libtpu==0.0.53.2`, `jax==0.10.2`, `transformers==5.24.1`
Model: `Qwen/Qwen2.5-0.5B-Instruct` (`bfloat16`, `block_size=16`, `num_blocks=256`)
Runner: `scripts/tpu/run_torchtpu_e2e.py` via `scripts/tpu/gcp_run.sh`

## What this measures

This report records end-to-end `ModelRunner` runs on real TPU hardware through TorchTPU (ADR-060). Every run executes the standard PyTorch `Qwen2ForCausalLM` model on `device="tpu"` with no JAX model rewrite. The runs test three execution paths:

1. `torch`: materialized PyTorch SDPA over the `"nhd"` `BlockPool` layout.
2. `tpu_pallas` eager and naive `torch.compile`: the ADR-024 Pallas paged-attention kernels wrapped with `torch.tpu.pallas.jax_op` over the `"heads_first"` `BlockPool` layout.
3. `tpu_pallas` static bucketed decode (`TpuCompiledDecode`): fixed `(batch_bucket, page_bucket)` shapes with `PagedKVCache.begin_static_step` and standalone per-layer 4D KV leaf tensors.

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

## Phase 3 static bucketing results on TPU v6e

Phase 3 made two changes. First, `BlockPool` allocates one standalone 4D K tensor and one 4D V tensor per layer for `"heads_first"`. That removes full 6D pool relayout copies on every layer. Second, `TpuCompiledDecode` moves KV-cache slot booking outside the compiled graph and pads `block_tables` to static `(batch, max_pages)` buckets.

| Mode (`tpu_pallas`, TPU v6e) | Batch size | Bucket `(batch, max_pages)` | Step latency (ms) | Throughput (tok/s) | Speedup vs Phase 2 eager | XLA compilations |
|---|---|---|---|---|---|---|
| Eager (6D pool, Phase 2) | 1 | dynamic | 187.23 | 5.3 | 1.0x | 3,174 (with naive compile) |
| Eager (per-layer 4D pool) | 1 | dynamic | 69.52 | 14.4 | 2.7x | n/a |
| `TpuCompiledDecode` | 1 | `(1, 16)` | 5.92 | 168.9 | 31.6x | 213 total (`99.8%` cache hits) |
| `TpuCompiledDecode` | 8 | `(8, 16)` | 23.54 | 339.8 | 64.1x | 213 total (`99.8%` cache hits) |

Static compiled decode matches eager `tpu_pallas` on the same TPU v6e at cosine `0.9999186` on decode step 0 and `0.9999426` on decode step 5. The run logged `num_compilations=213`, `num_cache_hits=133264` out of `133477` requests (`99.8%`), `num_unbounded_dynamic_hits=0`, and zero `torch._dynamo` recompile warnings. Overall status: `ALL PASS`.

## XProf trace analysis on TPU v6e

`scripts/tpu/run_torchtpu_e2e.py` captured 5 steady-state decode steps for each mode with `torch.profiler` and `TpuProfilerConfig(host_tracer_level=2, device_tracer_level=1)`. `scripts/tpu/gcp_run.sh` downloaded both the Kineto JSON traces and the native XProf (the TPU performance profiler) `.xplane.pb` files before deleting the VM.

| Metric (5 profiled decode steps on TPU v6e) | Eager (4D pool, `b=1`) | Static bucket `(1, 16)` | Static bucket `(8, 16)` |
|---|---|---|---|
| Profiled wall time per step (ms) | 76.95 | 6.31 | 24.24 |
| PJRT launches per step | 1,051 | 3 | 10 |
| TPU XLA Modules time per step (ms) | 5.38 | 3.46 | 18.11 |
| TPU XLA Ops time per step (ms) | 4.51 | 3.41 | 18.10 |
| Pallas `_decode_fn` total per step (ms) | 0.55 | 2.30 | 17.15 |
| Pallas `_decode_fn` average per layer (us) | 22.8 | 95.6 | 714.5 |
| Pallas share of TPU XLA Ops time | 12.1% | 67.3% | 94.7% |
| All other TPU ops per step (ms) | 3.96 | 1.12 | 0.95 |

Four conclusions follow from these traces:

1. Standalone 4D per-layer KV tensors cut eager decode time from `187.23 ms` to `69.52 ms` (2.7x faster). Eager mode still executes `1,051` PJRT (the TPU runtime launch interface) launches per step, so host dispatch takes `71.6 ms` of each `76.95 ms` step.
2. `TpuCompiledDecode` collapses all 24 layers of `Qwen2ForCausalLM` into one XLA executable (`embedding_L105_split0_fwd` at `b=1`, `embedding_L105_split1_fwd` at `b=8`). Launch count drops from `1,051` to `3` per step at `b=1` (forward, `as_strided`, and `argmax`). That brings `b=1` decode to `5.92 ms/step` (`168.9 tok/s`), which is 8.3x faster than naive `torch.compile`.
3. All other ops across the 24 layers finish in `1.12 ms/step` at `b=1` and `0.95 ms/step` at `b=8`. Those ops include RMSNorm, RoPE, QKV/O/MLP projections, KV writes, and the 151,936-token LM head. At `b=8`, XLA maps the projections onto wider MXU (the TPU matrix multiply unit) tiles while streaming the same 1 GB of `bfloat16` weights.
4. The ADR-024 Pallas decode kernel (`_decode_fn`) is now the main device bottleneck at static bucket widths. It uses `grid = (num_seqs, num_heads, max_pages)` with `pages_per_compute_block=1` (16 tokens per DMA tile), loads each KV page once per query head, and visits every padded page. Each grid step costs about `0.40` to `0.54 us` on v6e, so latency scales linearly with grid size. Eager runs `42` grid steps (`22.8 us/layer`). Bucket `(1, 16)` runs `224` steps (`95.6 us/layer`, `67.3%` of device time). Bucket `(8, 16)` runs `1,792` steps (`714.5 us/layer`, `94.7%` of device time).

## Hardware compatibility notes

1. `torch.tpu.is_available()` is an internal PrivateUse1 hook in `torch-tpu==0.3.0` and raises `RuntimeError`. `src/mini_infer/device.py` uses `torch.accelerator.is_available()` and `torch.accelerator.synchronize()` first.
2. `torch.tpu.pallas.jax_op` reads runtime function annotations and rejects `Any`. `src/mini_infer/backends/tpu/torchtpu_ops.py` assigns real `jax.Array` runtime annotations before registration.
3. On both TPU v5e and TPU v6e, `tpu_pallas` matches `torch` at cosine above `0.9998`. It also matches 2 of 3 FP32 CPU golden samples completely (11/16 on sample 0 on v5e, 13/16 on v6e).

## Next optimization steps

1. Group query heads by KV head (`grid = (num_seqs, num_kv_heads, max_pages)`) and skip padded pages inside `src/mini_infer/backends/tpu/pallas_paged_attention.py`, or wire Tokamax Ragged Paged Attention. Cutting `_decode_fn` from `17.15 ms` toward `1 ms` at `b=8` can push single-chip v6e throughput past `1,000 tok/s`.
2. Replace the per-sequence Python `argmax().item()` loop in batched decode with one batched `logits.argmax(dim=-1).tolist()` transfer. That cuts `b=8` host `CopyTpuToCpu` syncs from `8` per step to `1`.
3. Add a multi-chip `tpu_dist` tensor-parallel smoke test for larger models on `v6e-4` or `v5litepod-4`.
