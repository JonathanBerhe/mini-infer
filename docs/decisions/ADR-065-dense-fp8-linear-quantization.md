# ADR-065: Dense W8A8 FP8 linear quantization

Date: 2026-12-03
Status: Accepted

## Context

`mini-infer` already ships FP8 and FP4 grouped kernels for mixture-of-experts
layers, while dense `nn.Linear` layers supported only weight-only W8A16 INT8
([ADR-010](ADR-010-int8-weight-quant.md)). Models in the 31B to 50B range
(such as Gemma 4 31B and Kimi Linear 48B) exceed one 80 GB H100 in bf16 and
benefit from native FP8 tensor cores on Ada, Hopper, and Blackwell GPUs.

## Decision

1. Add `quant/fp8.py` with `quantize_per_channel_fp8`,
   `dequantize_per_channel_fp8`, `quantize_activations_fp8`, `Fp8Linear`, and
   `quantize_model_to_fp8`.
2. Store each `Fp8Linear` weight in `torch.float8_e4m3fn` with one float32
   scale per output channel (`max(|row|) / 448`). Quantize activations
   dynamically per token row to `float8_e4m3fn` on forward.
3. On CUDA SM89+ with `in_features` and `out_features` divisible by 16 and
   bf16 or fp16 inputs, run `torch._scaled_mm`. On CPU, MPS, older GPUs, or
   unaligned shapes, run the dequantized W8A8 reference matmul so CPU tests
   measure the same quantization error.
4. Wire `quant="fp8"` into `ModelRunner.from_pretrained`, skipping `lm_head`
   by default just like `quant="int8"`.

## Alternatives Considered

- Write a custom Triton FP8 dense GEMM kernel. Rejected, because
  `torch._scaled_mm` already calls cuBLASLt FP8 tensor cores and follows the
  vendor-path-first rule in [ADR-023](ADR-023-cross-accelerator-scope.md).
- Use W8A16 FP8 weight-only dequantization. Rejected, because dynamic per-row
  activation scaling uses FP8 tensor cores on compute-bound prefill chunks as
  well as halving weight bytes during decode.

## Consequences

- Dense 31B to 50B checkpoints halve their weight footprint and run on
  cuBLASLt FP8 tensor cores on Hopper and Blackwell GPUs.
- CPU tests run the exact W8A8 error model without requiring a GPU.
