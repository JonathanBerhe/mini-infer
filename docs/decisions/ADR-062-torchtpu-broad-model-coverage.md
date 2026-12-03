# ADR-062: Broad model coverage on TorchTPU

Date: 2026-12-02
Status: Accepted

## Context

ADR-060 added native TPU execution through TorchTPU (`torch_tpu`), Pallas paged attention, and `TpuCompiledDecode`. That first version supported only homogeneous full-attention dense models (`Qwen2`, `Qwen3`, `Llama`, and `Mistral`). Four gaps blocked the rest of the supported model families on TPU:

1. Pallas paged attention and `TpuCompiledDecode` rejected sliding-window attention (attention limited to the most recent `W` tokens) and heterogeneous per-layer KV shapes. That blocked `Gemma3` and `Gemma4`.
2. `MoEFFN` (Mixture of Experts feed-forward network) ran a Python loop over every expert on TPU. That loop relied on dynamic boolean masks (`nonzero`), which broke `torch.compile(backend="tpu")`.
3. Multi-head Latent Attention (MLA, which stores one shared low-rank latent per token) had no Pallas decode kernel and no static stream write path. That blocked compiled decode for `DeepSeek-V2`, `GLM-MoE-DSA`, `MiniMax-M3`, and `Inkling`.
4. Models with `USES_STATE_CACHE = True` (hybrid recurrent and attention models) had `DecodeCudaGraph` on CUDA, but no static compiled decode runner on TPU.

## Decision

1. Add sliding-window support (`window: int | None`) to `pallas_paged_attention`, `pallas_paged_prefill_attention`, and `pallas_paged_mixed_attention`. Clamp the page-grid start and end to the window, skip expired pages in VMEM (on-chip TPU scratchpad memory), and mask tokens older than `q_pos - window`. Register one `torch.tpu.pallas.jax_op` bundle per distinct window size so `TpuCompiledDecode` handles mixed window sizes and heterogeneous per-layer KV shapes natively. Add `ModelBase.required_attention_backend_for(device)` so `Gemma4` and `DeepSeek-V2` stay on `"torch"` on CUDA while using `"tpu_pallas"` on TPU.
2. Enable `grouped_expert_mlp` on TPU with a static-shape dispatcher (`_tpu_static_expert_mlp`) that needs zero dynamic shapes and zero host syncs. When `tokens * top_k <= num_local_experts`, gather only active expert weights with `index_select` and run `bmm`. When `tokens * top_k > num_local_experts`, run batched `einsum` over local experts with static `one_hot` routing so each expert weight is read once. Pack `MoEFFN` weights eagerly before compilation and match packs by tensor object identity under `torch.compile`.
3. Add an absorbed Pallas paged MLA decode kernel (`src/mini_infer/backends/tpu/pallas_mla_attention.py`) tiled across query heads (`bh <= 32`). Compute `kv_a_layernorm` RMSNorm in float32 inside VMEM so `"kv_latent"` stream storage stays bit-identical to CPU and CUDA. Add static-step writes to `PagedKVCache.append_stream_packed` and collect per-stream storage tensors in `TpuCompiledDecode`.
4. Add `TpuCompiledStateDecode` in `src/mini_infer/engine/tpu_compiled_state_decode.py` and wire `tpu_compile=True` into `StateCacheContinuousScheduler`. Pass every mutable cache tensor as an explicit compiled argument, and reuse a 4-slot host staging ring for non-blocking metadata copies. Wrap the compiled step with `@torch.tpu.distributed.spmd_safe` under tensor parallelism. Add `decode_step_static` to `KimiLinearForCausalLM` so Kimi MLA skips its host-sync length read during static decode.

## Alternatives Considered

1. Materialize dense K and V buffers from MLA latents on every decode step. Rejected, because materializing expands the KV cache by about 7x and wastes TPU HBM bandwidth.
2. Pad every token into per-expert buckets on TPU with dynamic `argsort` and ragged matmuls. Rejected, because small-batch MoE decode runs faster with `index_select` plus `bmm`, and large-batch decode reads every local expert once with a single static `einsum`.
3. Keep `USES_STATE_CACHE` models eager on TPU. Rejected, because eager TPU decode runs at 58 to 295 ms per step, while `TpuCompiledStateDecode` runs at 0.56 to 0.70 ms per step.

## Consequences

- Every model family in `src/mini_infer/models/` runs with static `torch.compile(backend="tpu")` on TPU, with zero impact on CUDA or CPU hot paths and all TPU imports optional.
- On Spot TPU v5e (`v5litepod-1`), all eight tested architectures passed greedy and logit parity against eager TPU (`cos >= 0.999986`). Full numbers are in [docs/benchmarks/2026-12-02-torchtpu-model-coverage.md](../benchmarks/2026-12-02-torchtpu-model-coverage.md).
- Real `unsloth/gemma-3-1b-it` (26 layers, sliding window 512 and full attention) reached `223.3 tok/s` at batch 1 (`4.48 ms/step`, 56.5x over eager) and `6,966.4 tok/s` at batch 32 (`4.59 ms/step`) with identical greedy output.
- Sparse MLA layers with a learned top-k indexer (`GlmMoeDsa`, `MiniMax-M3`, `Inkling`) still fall back to the existing PyTorch attention path for indexed layers, while dense MLA layers and all MoE layers compile cleanly.
