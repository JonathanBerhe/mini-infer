# Benchmarks

Each file in this folder is one dated report: the workload, the hardware, the
commit, the results and the command that reproduces them. The time to the
first token and the tokens per second of each supported model are in
[2026-11-05-model-metrics.md](2026-11-05-model-metrics.md), and the
[README](../../README.md#performance) shows their summary.

## Optimization results

These results measure one optimization each, against the path without it.
Each row links to the report or ADR that measured it.

| Workload | Model | Hardware | Result |
|---|---|---|---|
| [Serving, 32 requests](2026-11-05-b300-paged-decode.md) | Qwen2.5-7B | B200, B300 | About 4,500 tokens per second |
| [Serving, 8 requests](../decisions/ADR-053-paged-prefill-cuda-graph.md) | Qwen2.5-7B | H100 | 1,251 tokens per second, 3x the eager path. 1,833 with int8 weights |
| [Prefill, 32k-token prompt](../decisions/ADR-054-gdn-scalar-gate-prefill.md) | Qwen3.8-27B | B200 | 12.6x faster: 74.1 s to 5.9 s |
| [Decode step, 1 request](2026-11-05-gpu-support-gate.md) | Qwen3.8-27B | B300 | 5.6x faster with a CUDA graph and a fused kernel: 80.2 ms to 14.2 ms |
| [MLA decode, 16k-token history](2026-11-06-kimi-mla-decode-profile.md) | Kimi Linear 48B layer widths | H100 | 3x faster per MLA layer in the absorbed form: 1.42 ms to 0.48 ms |
| [Decode, 16 requests](../decisions/ADR-046-v4-tp-decode-host-syncs.md) | DeepSeek-V4-Flash | 2x B200 | 399 tokens per second |
| [Speculative decoding](2026-10-19-dspark-concurrency.md) | Qwen3-4B with the DSpark drafter | L4 | Decode 2.5x (chat) to 4.5x (math) faster |
| [FP8 MoE experts](../decisions/ADR-038-gluon-fp8-grouped-hopper.md) | GLM-5.3 | H100 | 1.6x faster with Gluon kernels. As fast as bf16 with half the expert memory |
| [Largest model](2026-07-03-minimax-m3-428b-gate.md) | MiniMax-M3, 428B parameters | 4x H200 | Runs with FP8 experts, 121 GB per GPU |
| [Decode step, 32k-token request](2026-11-06-state-cache-flashinfer.md) | Qwen3.8-27B | B200 | 3.1x faster with FlashInfer: 46.8 ms to 15.2 ms |
| [Decode step, 2k request in a 64k buffer](2026-11-06-state-cache-flashinfer.md) | Qwen3.8-27B | B200 | 5.3x faster with FlashInfer: 79.0 ms to 14.9 ms |
| [Decode step, 32k-token request](2026-11-06-state-cache-flashinfer.md) | Nemotron-H 30B | B200 | 1.5x faster with FlashInfer: 11.6 ms to 7.7 ms |
| [TorchTPU static decode, 32 requests](2026-11-29-torchtpu-v5e-v6e.md) | Qwen2.5-0.5B | 1x TPU v5e | 7,338.7 tokens per second, 99.1% duty cycle (1,668x over eager) |
| [TorchTPU long-context decode, 32 requests](2026-11-29-torchtpu-v5e-v6e.md) | Qwen2.5-0.5B | 1x TPU v6e | 6.35x faster at 1,024 context (2,351.2 tok/s) and 5.52x at 2,048 context with `block_size=128` |
| [TorchTPU TP=4 SPMD decode, 32 requests](2026-11-29-torchtpu-v5e-v6e.md) | Qwen2.5-7B | 4x TPU v5e / 4x TPU v6e | 4,620.0 tok/s on v5e-4 (`99.4%` duty); 5,928.2 tok/s short, 4,423.5 at 1k, 3,017.9 at 2k on v6e-4 |
| [TorchTPU sliding-window decode, 32 requests](2026-12-02-torchtpu-model-coverage.md) | Gemma 3 1B | 1x TPU v5e | 6,966.4 tok/s (`4.59 ms/step`, 56.5x over eager at batch 1); all 8 architectures pass parity (`cos >= 0.999986`) |
