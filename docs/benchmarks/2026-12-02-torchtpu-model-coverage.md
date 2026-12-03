# TorchTPU broad model coverage on TPU v5e

Date: 2026-12-02
Hardware: Spot GCP `v5litepod-1` (`us-south1-a`)
Software: `torch==2.15.0+cpu`, `torch-tpu==0.3.0`, `libtpu==0.0.54`, `jax==0.10.2`, `transformers==5.24.1`
Runner: `scripts/tpu/run_torchtpu_model_coverage.py` via `scripts/tpu/gcp_run.sh`

## What this measures

This report records parity and compiled async decode throughput across eight model architectures on one Spot TPU v5e chip (ADR-062). The suite exercises all four new TorchTPU paths:

1. Sliding-window attention and heterogeneous per-layer KV shapes in Pallas (`tpu_pallas`) and `TpuCompiledDecode`.
2. Static-shape TPU Mixture of Experts (MoE) dispatch in `grouped_expert_mlp` across both dispatch regimes (`tokens * top_k <= num_local` and `tokens * top_k > num_local`).
3. Absorbed Pallas paged Multi-head Latent Attention (MLA) decode (`pallas_paged_mla_attention`) with static `"kv_latent"` and `"k_rope"` stream writes.
4. Static compiled decode for `USES_STATE_CACHE = True` hybrid recurrent models through `TpuCompiledStateDecode`.

One model (`unsloth/gemma-3-1b-it`, 26 layers, sliding window 512 and full attention) loads real Hugging Face weights in `bfloat16`. The other seven runs build compact 2-layer to 4-layer instances in `bfloat16`. Every architectural kernel and static graph path fits on one 16 GB TPU v5e chip.

## Parity and throughput results (Spot `v5litepod-1`)

Every run compares compiled static decode logits against eager TPU decode at step 0 and step 5. It then measures steady-state async `DeviceTokens` throughput at batch sizes 1, 8, and 32 (plus batch 16 for `unsloth/gemma-3-1b-it`).

| Architecture | Path | Eager (ms/step) | Step 0 / Step 5 cos | Batch 1 (ms / tok/s) | Batch 8 (ms / tok/s) | Batch 32 (ms / tok/s) | Speedup vs eager (b=1) |
|---|---|---|---|---|---|---|---|
| `unsloth/gemma-3-1b-it` (real 26L, SWA 512 + full) | `TpuCompiledDecode` + Pallas SWA | 253.20 | 0.999987 / 0.999958 | 4.48 / 223.3 | 4.49 / 1,782.8 | 4.59 / 6,966.4 | 56.5x |
| Gemma 4 (compact 4L, `hd=256` SWA + `hd=512` full) | `TpuCompiledDecode` + Pallas SWA | 274.37 | 0.999987 / 0.999987 | 0.97 / 1,035.7 | 1.06 / 7,517.6 | 1.41 / 22,757.7 | 282.9x |
| Mixtral MoE (compact 2L, 8 experts, top-2) | `TpuCompiledDecode` + static MoE | 231.18 | 0.999992 / 0.999993 | 0.79 / 1,263.1 | 0.80 / 10,051.3 | 0.89 / 36,094.8 | 292.6x |
| DeepSeek-V2 MLA (compact 2L, `kv_lora=512`, 16H, 16E) | `TpuCompiledDecode` + Pallas MLA + static MoE | 1,525.83 | 0.999994 / 0.999994 | 0.81 / 1,232.5 | 1.00 / 8,026.7 | 0.89 / 35,815.7 | 1,883.7x |
| Qwen3.5 hybrid (compact 2L, GDN + full attn) | `TpuCompiledStateDecode` | 101.22 | 1.000001 / 1.000001 | 0.60 / 1,677.5 | 0.64 / 12,451.9 | 0.60 / 53,035.2 | 168.7x |
| Nemotron-H hybrid (compact 3L, Mamba2 + MoE + attn) | `TpuCompiledStateDecode` + static MoE | 58.81 | 0.999999 / 0.999998 | 0.56 / 1,794.5 | 0.55 / 14,517.1 | 0.56 / 57,226.0 | 105.0x |
| DeepSeek-V4 hybrid (compact 2L, SWA + HCA + CSA + MoE) | `TpuCompiledStateDecode` + static MoE | 295.46 | 0.999993 / 0.999992 | 0.70 / 1,437.3 | 0.70 / 11,457.3 | 0.70 / 46,025.3 | 422.1x |
| Kimi Linear hybrid (compact 2L, KDA + MLA + MoE) | `TpuCompiledStateDecode` + static MoE | 117.28 | 0.999986 / 0.999987 | 0.61 / 1,628.4 | 0.62 / 12,844.9 | 0.63 / 50,778.2 | 192.3x |

Additional measurements from the same run:

- `unsloth/gemma-3-1b-it` produced identical greedy output (`' Paris.\n\nThe largest city in France is'`) in both eager and compiled modes, and reached `3,549.4 tok/s` (`4.51 ms/step`) at batch 16.
- All three paged compact models (`Gemma 4`, `Mixtral`, `DeepSeek-V2`) passed `async_matches_sync=True`.
- XLA compilation cache across the full 8-model run recorded `num_cache_hits=72,043` (`95.3%`), `num_unbounded_dynamic_hits=0`, and final status `ALL PASS`.

## Reproduction command

Run the script on an ephemeral Spot TPU v5e VM from the repository root. The wrapper deletes the VM automatically on exit.

```bash
ACCEL=v5litepod-1 SPOT=1 TIMEOUT_SEC=1200 \
  SCRIPT=scripts/tpu/run_torchtpu_model_coverage.py \
  bash scripts/tpu/gcp_run.sh
```
