# Time to first token and tokens per second of each model

Date: 2026-12-03

This report measures every supported model that fits one node, on one NVIDIA
H100 and one B200, with the same workload as
[2026-11-05-model-metrics.md](2026-11-05-model-metrics.md). The
[README](../../README.md#performance) shows a summary of these numbers.

## Setup

- Code: branch `modal_gpu_performance_tests` (Waves 1 to 4 NVIDIA GPU kernel
  optimizations).
- GPUs: one NVIDIA H100 80GB HBM3 (Modal `H100!`, which allows no H200 in
  its place) and one NVIDIA B200. DeepSeek-V4-Flash runs on two B200s.
- Image: CUDA 13.2, `torch==2.14.1+cu132`, `triton==3.8.0`,
  `flashinfer-python==0.6.10`, `transformers==5.14.0`.
- Script: `scripts/bench/modal_model_metrics.py`. Each model runs in its own
  container, through the scheduler that the API server uses for it.

## Workload

- Each prompt is a window of 1,024 tokens from
  `scripts/data/technical_passage.md`. Each window starts at another offset,
  so no two prompts share a prefix, and the prefix cache never hits.
- Each request asks for up to 128 output tokens, with greedy sampling and
  bf16 weights.
- TTFT (time to first token) is the median over 5 requests, sent one at a
  time, from submit to the first output token.
- Decode speed is the output speed of one request: the median over the same
  5 requests of `(output tokens - 1)` divided by the time from the first
  token to the last token.
- Throughput is the total output speed of 16 requests that start together:
  all output tokens divided by the time from the first submit to the last
  token. The 16 prompts are prefilled in this time too.
- Warm-up requests run first, so timed requests include no kernel compile.

## Results

TTFT and decode speed are for one request. Throughput and "TTFT at 16" are
for 16 requests at once.

| Model | GPU | Path | TTFT (ms) | Decode (tok/s) | Throughput (tok/s) | TTFT at 16 (ms) |
|---|---|---|---:|---:|---:|---:|
| Qwen2.5-7B | H100 | Paged, FlashInfer, CUDA graphs | 36.7 | 163.7 | 1,598 | 377 |
| Qwen2.5-7B | B200 | Paged, FlashInfer, CUDA graphs | 27.6 | 299.6 | 2,890 | 202 |
| Qwen3-8B | H100 | Paged, FlashInfer, CUDA graphs | 43.9 | 150.8 | 1,432 | 434 |
| Qwen3-8B | B200 | Paged, FlashInfer, CUDA graphs | 33.6 | 244.6 | 2,343 | 252 |
| Llama 3.1 8B Instruct | H100 | Paged, FlashInfer, CUDA graphs | 43.4 | 163.2 | 1,558 | 406 |
| Llama 3.1 8B Instruct | B200 | Paged, FlashInfer, CUDA graphs | 34.9 | 271.6 | 2,601 | 232 |
| Mistral 7B Instruct v0.3 | H100 | Paged, FlashInfer, CUDA graphs | 44.1 | 171.0 | 1,601 | 403 |
| Mistral 7B Instruct v0.3 | B200 | Paged, FlashInfer, CUDA graphs | 33.1 | 287.4 | 2,690 | 220 |
| Gemma 3 1B | H100 | Paged, FlashInfer, CUDA graphs (multi-window) | 21.1 | 539.0 | 5,564 | 92 |
| Gemma 3 1B | B200 | Paged, FlashInfer, CUDA graphs (multi-window) | 17.0 | 583.8 | 6,963 | 59 |
| Gemma 4 31B | H100 | Out of memory | - | - | - | - |
| Gemma 4 31B | B200 | Paged, FlashInfer + 512-dim Triton, CUDA graphs | 117.7 | 77.1 | 665 | 1,018 |
| Mixtral 8x7B Instruct | B200 | Paged, FlashInfer, CUDA graphs | 131.2 | 99.0 | 541 | 487 |
| DeepSeek-V2-Lite-Chat | H100 | Paged, absorbed MLA + Flash SDPA, no graph | 211.0 | 27.6 | 377 | 473 |
| DeepSeek-V2-Lite-Chat | B200 | Paged, absorbed MLA + Flash SDPA, no graph | 108.6 | 56.7 | 742 | 316 |
| Qwen3.8-27B | H100 | Own cache, Triton GDN, decode graph | 160.1 | 42.5 | 353 | 2,575 |
| Qwen3.8-27B | B200 | Own cache, Triton GDN, decode graph | 119.7 | 70.7 | 534 | 1,820 |
| Nemotron 3.5 Lightning 30B-A3B | H100 | Own cache, Triton Mamba-2, decode graph | 74.3 | 117.1 | 615 | 1,150 |
| Nemotron 3.5 Lightning 30B-A3B | B200 | Own cache, Triton Mamba-2, decode graph | 53.8 | 151.5 | 869 | 833 |
| Kimi Linear 48B-A3B Instruct | B200 | Own cache, Triton KDA, decode graph | 126.1 | 132.7 | 571 | 1,959 |
| DeepSeek-V4-Flash | 2x B200 | Tensor parallel, own cache, decode graph | 181.8 | 30.7 | 269 | 2,879 |

## Gains vs 2026-11-05 baseline

| Model | GPU | TTFT gain | Decode gain | Throughput (16 reqs) gain |
|---|---|---:|---:|---:|
| Kimi Linear 48B-A3B | B200 | 26.8x (3,375 to 126 ms) | 63.2x (2.1 to 132.7 tok/s) | 40.8x (14 to 571 tok/s) |
| Gemma 3 1B | H100 | 7.3x (155 to 21.1 ms) | 13.5x (40 to 539 tok/s) | 10.3x (542 to 5,564 tok/s) |
| Gemma 3 1B | B200 | 4.5x (77 to 17.0 ms) | 7.0x (84 to 584 tok/s) | 6.4x (1,088 to 6,963 tok/s) |
| Gemma 4 31B | B200 | 2.41x (284 to 118 ms) | 2.75x (28 to 77 tok/s) | 9.93x (67 to 665 tok/s) |
| DeepSeek-V2-Lite | H100 | 2.80x (590 to 211 ms) | 1.10x (25 to 27.6 tok/s) | 5.71x (66 to 377 tok/s) |
| DeepSeek-V2-Lite | B200 | 3.83x (416 to 109 ms) | 1.58x (36 to 56.7 tok/s) | 8.63x (86 to 742 tok/s) |
| Nemotron-H 30B-A3B | H100 | 1.24x (92 to 74.3 ms) | 1.77x (66 to 117.1 tok/s) | 1.35x (457 to 615 tok/s) |
| Nemotron-H 30B-A3B | B200 | 1.13x (61 to 53.8 ms) | 1.74x (87 to 151.5 tok/s) | 1.29x (673 to 869 tok/s) |
| Qwen3.8-27B | H100 | 1.36x (217 to 160 ms) | 1.29x (33 to 42.5 tok/s) | 1.30x (271 to 353 tok/s) |
| Qwen3.8-27B | B200 | 1.20x (144 to 120 ms) | 1.41x (50 to 70.7 tok/s) | 1.30x (410 to 534 tok/s) |
| DeepSeek-V4-Flash | 2x B200 | 1.24x (226 to 182 ms) | 1.04x (29.5 to 30.7 tok/s) | 1.12x (240 to 269 tok/s) |
| Qwen2.5-7B | H100 | 1.09x (40 to 36.7 ms) | 1.06x (155 to 163.7 tok/s) | 1.17x (1,365 to 1,598 tok/s) |
| Llama 3.1 8B | H100 | 1.11x (48 to 43.4 ms) | 1.11x (147 to 163.2 tok/s) | 1.19x (1,313 to 1,558 tok/s) |
| Mistral 7B v0.3 | H100 | 1.04x (46 to 44.1 ms) | 1.08x (158 to 171.0 tok/s) | 1.18x (1,358 to 1,601 tok/s) |
| Qwen3-8B | H100 | 1.00x (44 to 43.9 ms) | 1.05x (143 to 150.8 tok/s) | 1.16x (1,230 to 1,432 tok/s) |

## Reproduce

Run from the repository root:

```bash
HF_TOKEN=$(cat ~/.cache/huggingface/token) uv run modal run scripts/bench/modal_model_metrics.py --out metrics.jsonl
```
