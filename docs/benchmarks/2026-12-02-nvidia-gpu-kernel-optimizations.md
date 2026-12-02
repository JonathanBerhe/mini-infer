# NVIDIA GPU kernel optimizations across all model families

Date: 2026-12-02
Hardware: one NVIDIA H100 80GB HBM3 (compute capability 9.0, 132 SMs) and
one NVIDIA B200 (compute capability 10.0, 148 SMs), on Modal
Software on both GPUs: CUDA 13.2, torch 2.14.1+cu132, Triton 3.8.0,
FlashInfer 0.6.10, transformers 5.14.0, no flash-attn
Commits: `2a8ede4` (Wave 1), `a9d120a` (Wave 2), `bc24e1c` (Wave 3), on
branch `modal_gpu_performance_tests`

## Summary

Three waves of changes target GPU kernel latency, host synchronization, and
CUDA graph coverage across all 13 model families in mini-infer.

- Wave 1 (`2a8ede4`) removes hot-path host syncs and adds per-layer
  FlashInfer dispatch for Gemma 4. It switches pure-decode FlashInfer CUDA
  graphs to FA2 and shares one memory pool across batch buckets. It also
  caches RoPE tables on CUDA, vectorizes KV stream and MSA prep, and tunes
  Blackwell FP8 and W4A8 MoE dispatch.
- Wave 2 (`a9d120a`) adds fused Triton kernels for `GemmaRMSNorm`,
  `clamped_swiglu`, `swigluoai`, `situ`, `GeGLU`, and 3-kernel Mamba-2
  decode. It tiles GDN decode across `HEAD_V`, enables FP8 KV-cache CUDA
  graphs, and adds a 2D tiled W8A16 INT8 kernel. It also wires Inkling onto
  grouped MoE experts and adds absorbed MLA decode plus Flash SDPA prefill.
- Wave 3 (`bc24e1c`) adds bucketed target verify CUDA graphs for DSpark and
  multi-window sliding-window CUDA graphs for Gemma 3. It speeds up
  TurboQuant `turbo3` writes and V2b Triton decode, and turns on Split-KV
  MiniMax-M3 MSA decode by default. It also adds Triton prefill kernels for
  GDN and Mamba-2 SSD, chunks DeepSeek-V4 HCA and Indexer prefill, and wires
  Kimi K3 packed MXFP4 experts plus Kimi K3.1 Pro sparse DSA decode.

## End-to-end model results

All times are median latency in milliseconds per step unless noted.

| Model and workload | GPU | Before | After | Gain | Parity |
|---|---|---:|---:|---:|---|
| Gemma 3 1B, decode B=1, ctx 1k (graph) | H100 | 32.12 ms | 2.10 ms | 15.3x | max diff 0.0 vs eager |
| Gemma 3 1B, decode B=16, ctx 1k (graph) | H100 | 36.93 ms | 2.58 ms | 14.3x | max diff 0.0 vs eager |
| Gemma 4 31B, prefill T=1k | B200 | 153.9 ms | 55.70 ms | 2.76x | FlashInfer sliding + SDPA global |
| Gemma 4 31B, decode B=16, ctx 1k | B200 | 411.5 ms | 60.77 ms | 6.77x | FlashInfer sliding + SDPA global |
| Qwen3-8B, FP8 KV decode B=16 (graph) | H100 | 127.54 ms | 10.60 ms | 12.0x | graph matches eager |
| Qwen3-8B, FP8 KV decode B=16 (graph) | B200 | 99.83 ms | 7.74 ms | 12.9x | graph matches eager |
| Qwen3-8B, INT8 W8A16 decode B=16 (graph) | H100 | 8.88 ms | 7.25 ms | 1.22x | faster than bf16 graph (8.92 ms) |
| Qwen3-8B, TurboQuant `turbo3` B=1, ctx 1k | H100 | 155.4 ms | 36.72 ms | 4.23x | syncs 362 to 11, V2b cos 0.9993 |
| Qwen3-4B + DSpark, 64 greedy tokens | H100 | 766.1 ms (83.5 tok/s) | 262.6 ms (243.7 tok/s) | 2.92x | exact vs eager, 1.16x vs target graph |
| DeepSeek-V2-Lite, prefill T=1k | H100 | 875.28 ms | 53.21 ms | 16.5x | Flash SDPA MLA prefill |
| DeepSeek-V2-Lite, decode B=16, ctx 1k | H100 | 528.41 ms | 59.33 ms | 8.91x | absorbed MLA decode |
| GLM-5.3 2L FP8, decode B=16, ctx 1k | H100 | 57.67 ms | 15.41 ms | 3.74x | absorbed sparse DSA decode |
| Inkling 2L, prefill T=1k | H100 | 113.87 ms | 7.39 ms | 15.4x | syncs 1,505 to 6 |
| Inkling 2L, decode B=1, ctx 1k | H100 | 35.42 ms | 8.78 ms | 4.04x | grouped MoE + zero-sync SConv |
| Inkling 2L, decode B=16, ctx 1k | H100 | 140.14 ms | 41.20 ms | 3.40x | grouped MoE + zero-sync SConv |
| MiniMax-M3 2L, decode B=16, ctx 4k | H100 | 50.8 ms | 8.33 ms | 6.10x | Split-KV MSA + FlashInfer dense |
| Nemotron-H 30B, decode B=1, ctx 1k (graph) | H100 | 9.52 ms | 5.43 ms | 1.75x | max diff 0.0, kernels 2,638 to 1,264 |
| Nemotron-H 30B, prefill T=1k | H100 | 96.5 ms | 63.17 ms | 1.53x | Triton SSD prefill + last-token slice |
| Nemotron-H 30B, prefill T=4k | H100 | 217.4 ms | 172.31 ms | 1.26x | Triton SSD prefill + last-token slice |
| Qwen3.8-27B, prefill T=1k | H100 | 525.0 ms | 152.25 ms | 3.45x | Triton GDN prefill + last-token slice |
| Qwen3.8-27B, prefill T=4k | H100 | 1,500.0 ms | 580.44 ms | 2.58x | Triton GDN prefill + last-token slice |
| Qwen3.8-27B, decode B=1, ctx 8k (graph) | H100 | 22.6 ms | 20.85 ms | 1.08x | 20.80 ms GPU time (99.7% util) |

Note on Gemma 3 1B: the baseline eager decode was 32.12 ms at B=1 and
36.93 ms at B=16. Wave 2 fused `GemmaRMSNorm` and `GeGLU` brought eager
decode down to 12.78 ms at B=1 and 14.00 ms at B=16. Wave 3 multi-window
CUDA graphs brought those steps to 2.10 ms and 2.58 ms.

## Kernel microbenchmarks

| Kernel or operator | GPU | Before | After | Gain | Parity |
|---|---|---:|---:|---:|---|
| `RotaryEmbedding` table lookup | H100 | 0.270 ms | 0.032 ms | 8.4x | exact |
| `Int8Linear` W8A16 (`M=128`) | H100 | 0.411 ms | 0.125 ms | 3.29x | exact vs ref |
| `Int8Linear` W8A16 (`M=128`) | B200 | 0.336 ms | 0.081 ms | 4.15x | exact vs ref |
| Blackwell FP8 Gluon MoE (`T=2048`) | B200 | 2.60 ms | 2.08 ms | 1.25x | `_BLACKWELL_MIN_MEAN_ROWS = 32` |
| `clamped_swiglu` Triton kernel | H100 | 0.095 ms | 0.057 ms | 1.67x | max diff 0.0 |
| `swigluoai` Triton kernel | H100 | 0.160 ms | 0.057 ms | 2.81x | max diff 0.0 |
| `situ` Triton kernel | H100 | 0.475 ms | 0.057 ms | 8.33x | max diff 0.0 |
| `gdn_decode_step` (`BLOCK_V=32`, B=16) | B200 | 0.062 ms | 0.045 ms | 1.38x | exact |
| `gdn_chunkwise` Triton prefill (`T=1024`) | H100 | 3.15 ms | 0.799 ms | 3.94x | out cos 0.999990 |
| `ssd_chunked` Triton prefill (`T=1024`) | H100 | 0.689 ms | 0.517 ms | 1.33x | out cos 0.999992 |
| `msa_paged_decode_triton` (B=16, ctx 1k) | H100 | 15.89 ms | 0.625 ms | 25.4x | max diff 4.9e-4 |
| `msa_paged_decode_triton` Split-KV (B=1, ctx 4k) | H100 | - | 0.496 ms | - | max diff 3.0e-5 |
| DeepSeek-V4 chunked HCA (`T=8k, k=1024`) | H100 | OOM (21.5 GiB) | 44.19 ms | fits in 1.92 GiB | exact vs dense |
| DeepSeek-V4 chunked Indexer (`T=16k, k=4k`) | H100 | OOM (17+ GiB) | 51.85 ms | fits in 1.51 GiB | exact tie-break topk |
| Kimi K3.1 Pro sparse DSA decode (B=16, ctx 4k) | H100 | - | 1.46 ms | - | finite, matches mask ref |
| Kimi K3 packed MXFP4 experts (B=16) | H100 | bf16 0.806 ms | fp4 0.921 ms | 4x smaller weights | cos 1.0 |
| Kimi K3 packed W4A8 experts (B=16) | B200 | bf16 0.742 ms | w4a8 0.876 ms | 4x smaller weights | cos 0.9989 |

## Key engineering changes

### Attention, KV cache, and CUDA graphs

- `PagedDecodeGraph` shares one CUDA graph memory pool across all captured
  batch buckets and uses `backend="fa2"` for pure-decode FlashInfer plans
  (`step.rows == step.slots`).
- `FlashInferPagedBackend` plans each distinct sliding window size in a
  separate 64 MiB workspace buffer, so hybrid sliding and global models such
  as Gemma 3 capture full decode CUDA graphs.
- Gemma 4 removes its model-wide `"torch"` override. Sliding layers with
  `head_dim <= 256` run on FlashInfer, and global layers with `head_dim = 512`
  run on CUDA SDPA through `packed_attention_torch`.
- `BlockPool` caches FP8 and NVFP4 scale tensors on the host and vectorizes
  FP8 block writes, which removes the host-sync barrier that blocked FP8
  KV-cache CUDA graphs.
- `PagedKVCache` vectorizes `append_stream_packed`, `materialize_packed_stream`,
  and TurboQuant `turbo3` writes. TurboQuant V2b caches per-step dequant
  indices, hoists the orthogonal rotation out of the decode loop, and
  dispatches Triton kernels even when `flash_attn` is absent.
- `ContiguousFlashInferPlan` reuses persistent pinned staging buffers for
  state-cache models, which cuts the Qwen3.8-27B host gap at B=1 from
  1.84 ms to 0.056 ms.

### Fused norms, activations, and quantization

- `GemmaRMSNorm`, `clamped_swiglu`, `swigluoai`, `situ`, and `GeGLU` run in
  fused Triton kernels on CUDA.
- `RotaryEmbedding` caches its CUDA cosine and sine tables lazily and shares
  one table across layers in Qwen3.5/3.8 and DeepSeek-V4.
- `Int8Linear` caches device capability, coalesces operand-A dequantization,
  stores directly when `SPLIT_K == 1`, and uses a 2D tiled W8A16 kernel for
  `64 < M <= 512`.
- `BlockFp4Weight` keeps Kimi K3 MXFP4 experts packed at 4 bits on Hopper
  (BF16 activations) and Blackwell (W4A8 activations) instead of dequantizing
  at load.

### Linear attention, MLA, sparse attention, MoE, and DSpark

- `MLAAttention` caches post-norm `kv_latent`, uses Flash SDPA for prefill,
  runs batched `torch.bmm` absorbed decode when key lengths match, and
  gathers only selected keys when `dsa_topk` is active. GLM-MoE-DSA reuses
  one `q_lora` projection across the indexer and main attention.
- `MiniMaxM3` enables `use_decode_kernel=True` by default with Split-KV and
  BF16 tensor-core PV in `msa_paged_decode_triton`, plus FlashInfer on dense
  layers.
- `InklingMoE` packs its routed experts onto `PackedSwigluExperts` and
  removes host syncs from its SConv and attention paths.
- `gdn_prefill_kernel.py` fuses the Gated DeltaNet chunk recurrence in
  Triton, and `gdn_decode_kernel.py` tiles `HEAD_V` with `BLOCK_V=32`.
- `mamba2_decode_kernel.py` fuses Mamba-2 decode into three Triton kernels,
  and `mamba2_prefill_kernel.py` accelerates `ssd_chunked` with Triton decay
  matrices, chunk state scans, and tensor-core matmuls.
- DeepSeek-V4 chunks HCA attention and Lightning Indexer prefill to avoid
  quadratic OOMs, replaces top-k tie breaking with O(N) bit-packing, uses
  batched matmuls in `HyperConnections`, and uses a direct Sinkhorn loop on
  Triton 3.8.
- DSpark adds bucketed target verify CUDA graphs with fused tap
  concatenation, fused drafter RMSNorms, combined K/V projections with
  `enable_gqa`, and a pre-allocated `DSparkDraftCache`.

## Verification

- Local CPU suite: 934 unit tests passed (`uv run pytest tests/unit/ -q`).
- Modal H100 GPU suite: 40 of 40 targeted GPU tests passed across graphs,
  FlashInfer, TurboQuant, DSpark, INT8, activations, norms, MLA, GDN,
  Mamba-2, MSA, and DeepSeek-V4.
- Static checks: `uv run ruff check src/mini_infer/` and
  `uv run mypy src/mini_infer/` (172 files) passed with zero errors.
