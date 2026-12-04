"""Weight quantization primitives for inference (W8A16 INT8 and W8A8 FP8)."""

from mini_infer.quant.fp8 import (
    Fp8Linear,
    dequantize_per_channel_fp8,
    quantize_activations_fp8,
    quantize_model_to_fp8,
    quantize_per_channel_fp8,
)
from mini_infer.quant.int8 import (
    Int8Linear,
    dequantize_per_channel,
    quantize_model_to_int8,
    quantize_per_channel,
)

__all__ = [
    "Fp8Linear",
    "Int8Linear",
    "dequantize_per_channel",
    "dequantize_per_channel_fp8",
    "quantize_activations_fp8",
    "quantize_model_to_fp8",
    "quantize_model_to_int8",
    "quantize_per_channel",
    "quantize_per_channel_fp8",
]
