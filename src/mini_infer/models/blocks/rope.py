"""Rotary Position Embeddings shared by Llama-shape models.

Both the cos/sin table generation (`RotaryEmbedding`) and the rotation
helper (`apply_rotary_pos_emb`) match HF's Llama/Qwen2 implementation
exactly. Mirroring the math is important because per-token logits must
match across the boundary between owned-model-code and the HF reference
parity tests.

Includes optional **YaRN** long-context correction (`Yet another RoPE
extensioN`, [Peng et al. 2023](https://arxiv.org/abs/2309.00071)) used
by DeepSeek-V2 / V3 / V4 / Kimi-K2 to extend the rotation past their
training context. YaRN blends the high-frequency `inv_freq` components
unchanged with the low-frequency components scaled by `1/factor` via a
smooth linear ramp between two correction-wavelength thresholds —
preserving short-range positions while preventing aliasing past the
original training length.

Also includes the **llama3** frequency rescale of Llama 3.1, 3.2 and 3.3
(`rope_type: "llama3"`): low-frequency `inv_freq` entries are divided by
`factor`, high-frequency entries stay as they are, and a band in between
blends the two. `read_rope_parameters` reads it from an HF config.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from mini_infer.models.blocks.partial_rope_kernel import (
    broadcast_rope_tables,
    partial_rope_triton,
    supports_partial_rope_kernel,
)


def yarn_get_mscale(scale: float = 1.0, mscale: float = 1.0) -> float:
    """YaRN attention-magnitude correction factor ("mscale", Peng et al. 2023).

    Matches HF's `yarn_get_mscale`: `1.0` when there is no context extension
    (`scale <= 1`), otherwise `0.1 * mscale * ln(scale) + 1.0`. DeepSeek-shape
    models (GLM-MoE-DSA included) fold the SQUARE of this factor into the
    attention softmax scale when the rope parameters set `mscale_all_dim`.
    """
    if scale <= 1.0:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


def _yarn_correction_dim(
    num_rotations: float, head_dim: int, base: float, max_seq_len: int
) -> float:
    """Frequency-component index that completes `num_rotations` full rotations
    over a sequence of length `max_seq_len`.

    From the YaRN paper: a frequency component `f_i = base^(-2i/dim)` rotates
    `max_seq_len * f_i / (2 * pi)` times across the sequence. Setting that to
    `num_rotations` and solving for `i` gives the formula below. The two
    thresholds (`beta_fast = 32`, `beta_slow = 1`) bound the smooth blend
    region: components rotating much more than `beta_fast` times stay
    high-frequency (unscaled); components rotating less than `beta_slow`
    times get the `1/factor` extension.
    """
    return head_dim * math.log(max_seq_len / (num_rotations * 2 * math.pi)) / (2 * math.log(base))


def _yarn_correction_range(
    beta_fast: int, beta_slow: int, head_dim: int, base: float, max_seq_len: int
) -> tuple[int, int]:
    """The `(low, high)` index range over `head_dim // 2` components where the
    smooth ramp blends scaled and unscaled frequencies.

    `beta_fast` corresponds to the lower-bound rotation count (so the
    `low` index is for the highest-frequency end of the ramp); `beta_slow`
    is the upper-bound (the lower-frequency end). Indices clamp into
    `[0, head_dim - 1]` so degenerate corner cases don't escape the ramp.
    """
    low_index = math.floor(_yarn_correction_dim(beta_fast, head_dim, base, max_seq_len))
    high_index = math.ceil(_yarn_correction_dim(beta_slow, head_dim, base, max_seq_len))
    return max(low_index, 0), min(high_index, head_dim - 1)


def _yarn_linear_ramp(min_index: int, max_index: int, num_components: int) -> torch.Tensor:
    """A `(num_components,)` ramp tensor: 0.0 below `min_index`, 1.0 above
    `max_index`, linearly blending in between.

    Used as the YaRN smoothing window — components below `min_index` are
    fully high-frequency (unscaled), above `max_index` are fully low-frequency
    (scaled by `1/factor`), and between the two get a linear blend.
    """
    # Degenerate ramp (min_index == max_index) would divide by zero; nudge
    # the upper bound by 0.001 so the boundary point lands cleanly at 0.
    max_index_effective = max_index + 0.001 if min_index == max_index else float(max_index)
    component_indices = torch.arange(num_components, dtype=torch.float32)
    linear_func = (component_indices - min_index) / (max_index_effective - min_index)
    return linear_func.clamp(0.0, 1.0)


def apply_yarn_correction(
    inv_freq: torch.Tensor,
    *,
    head_dim: int,
    base: float,
    original_seq_len: int,
    scaling_factor: float,
    beta_fast: int = 32,
    beta_slow: int = 1,
) -> torch.Tensor:
    """Return YaRN-corrected `inv_freq` for long-context RoPE.

    Math (matches DeepSeek-V4 reference's `precompute_freqs_cis` exactly):
        smooth = 1 - linear_ramp(low, high, head_dim // 2)
        inv_freq_yarn = inv_freq / scaling_factor * (1 - smooth) + inv_freq * smooth

    The smooth tensor is 1.0 for high-frequency components (kept unscaled)
    and 0.0 for low-frequency components (scaled by `1/scaling_factor`).
    The linear blend in between lives over the range determined by
    `beta_fast` / `beta_slow`.

    Args:
        inv_freq: `(head_dim // 2,)` standard RoPE inverse frequencies.
        head_dim: Full RoPE head dimension (used to size the ramp).
        base: RoPE base (used to compute correction-wavelength indices).
        original_seq_len: The pre-extension training context length. YaRN
            applies on top of frequencies that originally fit `original_seq_len`
            tokens; pass `0` to disable YaRN (returns `inv_freq` unchanged).
        scaling_factor: Multiplier for the new context length over the
            original (e.g. `40.0` for 4k -> 160k extension).
        beta_fast, beta_slow: Rotation-count thresholds bounding the smooth
            ramp. Defaults match the YaRN paper / DeepSeek configs.

    Returns:
        `(head_dim // 2,)` YaRN-corrected inverse frequencies. Same dtype
        and device as the input. Returns `inv_freq` unchanged when
        `original_seq_len == 0`.
    """
    if original_seq_len <= 0:
        return inv_freq
    if scaling_factor <= 0:
        raise ValueError(f"scaling_factor must be positive, got {scaling_factor}")
    num_components = head_dim // 2
    if inv_freq.shape[-1] != num_components:
        raise ValueError(
            f"inv_freq has {inv_freq.shape[-1]} components but head_dim={head_dim} "
            f"implies {num_components}"
        )

    low_index, high_index = _yarn_correction_range(
        beta_fast=beta_fast,
        beta_slow=beta_slow,
        head_dim=head_dim,
        base=base,
        max_seq_len=original_seq_len,
    )
    ramp = _yarn_linear_ramp(low_index, high_index, num_components).to(
        device=inv_freq.device, dtype=inv_freq.dtype
    )
    # In the inv_freq table, INDEX 0 is the HIGHEST frequency (shortest
    # wavelength). The correction range `[low, high]` lives among the
    # low-frequency end — `low_index` covers the components that complete
    # `beta_fast=32` rotations, `high_index` covers `beta_slow=1`. So
    # `ramp == 0` at low indices (high freq, keep unscaled) and `ramp == 1`
    # at high indices (low freq, scale by 1/factor). The blend follows the
    # reference's `smooth = 1 - ramp` convention.
    smooth = 1.0 - ramp  # 1.0 at high frequency (unscaled), 0.0 at low frequency (scaled)
    return inv_freq / scaling_factor * (1.0 - smooth) + inv_freq * smooth


@dataclass(frozen=True)
class Llama3RopeScaling:
    """The `rope_type: "llama3"` parameters of Llama 3.1, 3.2 and 3.3 configs.

    The released checkpoints use `factor=8` (3.1, 3.3) or `32` (3.2),
    `low_freq_factor=1`, `high_freq_factor=4` and
    `original_max_position_embeddings=8192`.
    """

    factor: float
    low_freq_factor: float
    high_freq_factor: float
    original_max_position_embeddings: int

    def __post_init__(self) -> None:
        if self.factor <= 0:
            raise ValueError(f"llama3 rope factor must be positive, got {self.factor}")
        if self.high_freq_factor <= self.low_freq_factor:
            raise ValueError(
                f"llama3 rope needs high_freq_factor > low_freq_factor, got "
                f"{self.high_freq_factor} <= {self.low_freq_factor}"
            )
        if self.original_max_position_embeddings <= 0:
            raise ValueError(
                f"llama3 rope original_max_position_embeddings must be positive, "
                f"got {self.original_max_position_embeddings}"
            )


def apply_llama3_scaling(inv_freq: torch.Tensor, scaling: Llama3RopeScaling) -> torch.Tensor:
    """Return llama3-rescaled `inv_freq` (transformers' `_compute_llama3_parameters`).

    Each entry has a wavelength `2 * pi / inv_freq`. With
    `L = original_max_position_embeddings`:

        - wavelength < L / high_freq_factor: kept as is (short range).
        - wavelength > L / low_freq_factor: divided by `factor` (long range).
        - in between: `(1 - s) * inv_freq / factor + s * inv_freq`, with
          `s = (L / wavelength - low_freq_factor) / (high_freq_factor - low_freq_factor)`.

    Same ops in the same order as transformers, so an fp32 input gives the
    same fp32 table.
    """
    old_context_len = scaling.original_max_position_embeddings
    low_freq_wavelen = old_context_len / scaling.low_freq_factor
    high_freq_wavelen = old_context_len / scaling.high_freq_factor

    wavelen = 2 * math.pi / inv_freq
    scaled = torch.where(wavelen > low_freq_wavelen, inv_freq / scaling.factor, inv_freq)
    smooth = (old_context_len / wavelen - scaling.low_freq_factor) / (
        scaling.high_freq_factor - scaling.low_freq_factor
    )
    smoothed = (1 - smooth) * scaled / scaling.factor + smooth * scaled
    is_medium_freq = ~(wavelen < high_freq_wavelen) * ~(wavelen > low_freq_wavelen)
    return torch.where(is_medium_freq, smoothed, scaled)


def read_rope_parameters(hf_config: Any) -> tuple[float, Llama3RopeScaling | None]:
    """`(rope_theta, llama3 scaling or None)` from a Llama-shape HF config.

    transformers 5.x keeps the RoPE fields in a `rope_parameters` dict,
    `rope_theta` included. transformers 4.x and a raw `config.json` keep
    them in `rope_scaling` (which can be null) next to a top-level
    `rope_theta`. Older configs name the type `type`, newer ones
    `rope_type`.

    Raises `NotImplementedError` for a `rope_type` other than "default" or
    "llama3" (for example "linear", "dynamic" or "yarn"), so a checkpoint
    never loads with a RoPE table that differs from the one it was trained
    with.
    """
    params = getattr(hf_config, "rope_parameters", None) or getattr(hf_config, "rope_scaling", None)
    params = dict(params or {})
    if "rope_theta" in params:
        rope_theta = float(params["rope_theta"])
    else:
        rope_theta = float(getattr(hf_config, "rope_theta", None) or 10000.0)

    rope_type = params.get("rope_type") or params.get("type") or "default"
    if rope_type == "default":
        return rope_theta, None
    if rope_type == "llama3":
        try:
            scaling = Llama3RopeScaling(
                factor=float(params["factor"]),
                low_freq_factor=float(params["low_freq_factor"]),
                high_freq_factor=float(params["high_freq_factor"]),
                original_max_position_embeddings=int(params["original_max_position_embeddings"]),
            )
        except KeyError as missing:
            raise ValueError(
                f"llama3 rope parameters are missing {missing}; got {sorted(params)}"
            ) from None
        return rope_theta, scaling
    raise NotImplementedError(
        f"rope_type={rope_type!r} is not supported; only 'default' and 'llama3' are. "
        f"Loading with plain RoPE would give a different position encoding than "
        f"the checkpoint was trained with."
    )


class RotaryEmbedding(nn.Module):
    """Computes `(cos, sin)` tables for RoPE on demand.

    Holds only the inverse-frequency buffer (no parameters). Each forward
    builds cos/sin for the given `position_ids` so we never cache against
    HF's static-cache assumption.

    `inv_freq` stays fp32 when the module is cast with `.to(dtype)`,
    `.half()` or `.bfloat16()` (see `_apply`). The cos/sin tables come out
    in the dtype of the hidden states.
    """

    inv_freq: torch.Tensor

    def __init__(
        self,
        head_dim: int,
        base: float = 10000.0,
        partial_rotary_factor: float = 1.0,
        *,
        yarn_original_seq_len: int = 0,
        yarn_scaling_factor: float = 1.0,
        yarn_beta_fast: int = 32,
        yarn_beta_slow: int = 1,
        llama3_scaling: Llama3RopeScaling | None = None,
    ) -> None:
        """Build the inverse-frequency table.

        YaRN long-context correction (DeepSeek-V2 / V3 / V4 / Kimi-K2,
        [Peng et al. 2023](https://arxiv.org/abs/2309.00071)) is opt-in:

            - `yarn_original_seq_len = 0` (default): no YaRN. Standard
              `inv_freq = base^(-2i/head_dim)`.
            - `yarn_original_seq_len > 0`: apply `apply_yarn_correction`
              with the given factor and beta thresholds. The corrected
              `inv_freq` keeps high-frequency components (short-range
              positions) intact and divides low-frequency components by
              `yarn_scaling_factor` so they don't alias past the
              extended context.

        Standard kwargs:
            head_dim: Full RoPE head dimension (must be even).
            base: RoPE base, default 10000.0.
            partial_rotary_factor: Fraction of `head_dim` that actually
                rotates. The rest keep zero inv_freq (cos=1, sin=0,
                no-op rotation). Used by Gemma 4 global layers.

        YaRN kwargs:
            yarn_original_seq_len: pre-extension training context. `0` disables.
            yarn_scaling_factor: ratio between extended and original lengths.
            yarn_beta_fast / yarn_beta_slow: rotation-count thresholds for
                the smooth blend ramp. Defaults match the YaRN paper.

        llama3 kwarg:
            llama3_scaling: the Llama 3.1+ rescale (`apply_llama3_scaling`).
                `None` (default) disables it. It cannot be combined with YaRN.
        """
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
        if llama3_scaling is not None and yarn_original_seq_len > 0:
            raise ValueError("llama3_scaling and YaRN are two RoPE variants; pick one")
        if not 0.0 < partial_rotary_factor <= 1.0:
            raise ValueError(
                f"partial_rotary_factor must be in (0, 1]; got {partial_rotary_factor}"
            )
        # Standard RoPE: rotate every dim. Partial RoPE (Gemma 4 global
        # layers): only the first `head_dim * partial_rotary_factor` dims
        # rotate; the remaining dims keep zero inv_freq so cos=1, sin=0
        # and the rotation is a no-op for them. Same math as HF's
        # `_compute_proportional_rope_parameters` with `factor=1.0`.
        rope_angles = int(partial_rotary_factor * head_dim) // 2
        rotated = 1.0 / (
            base ** (torch.arange(0, 2 * rope_angles, 2, dtype=torch.float32) / head_dim)
        )
        if yarn_original_seq_len > 0:
            # YaRN reshapes inv_freq for the rotated dims; the nope tail
            # (zeros) is unaffected.
            rotated = apply_yarn_correction(
                rotated,
                head_dim=2 * rope_angles,
                base=base,
                original_seq_len=yarn_original_seq_len,
                scaling_factor=yarn_scaling_factor,
                beta_fast=yarn_beta_fast,
                beta_slow=yarn_beta_slow,
            )
        if llama3_scaling is not None:
            rotated = apply_llama3_scaling(rotated, llama3_scaling)
        nope_pad = head_dim // 2 - rope_angles
        if nope_pad > 0:
            inv_freq = torch.cat([rotated, torch.zeros(nope_pad, dtype=torch.float32)])
        else:
            inv_freq = rotated
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        # Lazy CUDA lookup table so decode and prefill avoid recomputing trig ops.
        default_len = 131072 if head_dim <= 128 else 65536
        if yarn_original_seq_len > 0:
            yarn_len = math.ceil(yarn_original_seq_len * yarn_scaling_factor)
            default_len = min(max(default_len, yarn_len), 262144)
        self._cuda_cache_len = default_len
        self._cos_cache: torch.Tensor | None = None
        self._sin_cache: torch.Tensor | None = None
        self._cache_key: tuple[torch.device, torch.dtype, int, int] | None = None

    def _apply(
        self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True
    ) -> "RotaryEmbedding":
        """Apply `fn` to the tensors of the module, but keep `inv_freq` in fp32.

        `nn.Module.to(dtype)`, `.half()` and `.bfloat16()` cast every floating
        point buffer. In bf16, `inv_freq` has a relative rounding error of up
        to 2^-8, and the RoPE angle at distance p is `p * inv_freq`. With
        head_dim 128 and theta 500000, the angle moves by up to 1.8 rad at
        1000 tokens. transformers builds this table in fp32 when it loads a
        checkpoint in bf16, so this module keeps it in fp32 too. Device moves
        still apply.
        """
        before = self.inv_freq
        super()._apply(fn, recurse)  # type: ignore[no-untyped-call]
        after = self.inv_freq
        if after.dtype != torch.float32:
            if before.is_meta or after.is_meta:
                self.inv_freq = after.to(dtype=torch.float32)
            else:
                # Copy the fp32 values from before the cast, not the rounded ones.
                self.inv_freq = before.to(device=after.device, dtype=torch.float32)
        self._cos_cache = None
        self._sin_cache = None
        self._cache_key = None
        return self

    def _cache_signature(
        self, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.device, torch.dtype, int, int]:
        inv_freq = self.inv_freq
        return (device, dtype, id(inv_freq), inv_freq._version)

    def _get_cuda_tables(
        self, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = self._cache_signature(device, dtype)
        if self._cache_key == key and self._cos_cache is not None and self._sin_cache is not None:
            return self._cos_cache, self._sin_cache
        inv_freq = self.inv_freq.to(device=device)
        positions = torch.arange(self._cuda_cache_len, device=device, dtype=torch.float32)
        with torch.autocast(device_type=device.type, enabled=False):
            freqs = torch.outer(positions, inv_freq.float())
            cos_half = freqs.cos().to(dtype=dtype)
            sin_half = freqs.sin().to(dtype=dtype)
            cos_cache = torch.cat([cos_half, cos_half], dim=-1)
            sin_cache = torch.cat([sin_half, sin_half], dim=-1)
        self._cos_cache = cos_cache
        self._sin_cache = sin_cache
        self._cache_key = key
        return cos_cache, sin_cache

    def forward(
        self, hidden_states: torch.Tensor, position_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # position_ids: (B, total_q) absolute positions.
        # Output cos/sin: (B, total_q, head_dim) ready for apply_rotary_pos_emb.
        device = hidden_states.device
        dtype = hidden_states.dtype
        if (
            device.type == "cuda"
            and position_ids.dtype in (torch.int32, torch.int64)
            and (
                self._cache_key == self._cache_signature(device, dtype)
                or not torch.cuda.is_current_stream_capturing()
            )
        ):
            cos_cache, sin_cache = self._get_cuda_tables(device, dtype)
            return cos_cache[position_ids], sin_cache[position_ids]
        inv_freq = self.inv_freq.to(device=device)
        # autocast off: rope tables must be fp32 to avoid drift on long contexts.
        with torch.autocast(device_type=device.type, enabled=False):
            freqs = position_ids.to(torch.float32).unsqueeze(-1) * inv_freq.float()
            cos_half = freqs.cos().to(dtype=dtype)
            sin_half = freqs.sin().to(dtype=dtype)
            cos = torch.cat([cos_half, cos_half], dim=-1)
            sin = torch.cat([sin_half, sin_half], dim=-1)
        return cos, sin


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Half-rotation used by Llama-shape RoPE: `(-x_high, x_low)` along last dim."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE to Q and K. Same math as HF's `apply_rotary_pos_emb`."""
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def apply_rotary_pos_emb_partial(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Partial RoPE, first-`rotary_dim`-dims split (HF standard partial; Phi,
    MiniMax-M3). `cos`/`sin` have last dim `rotary_dim < head_dim`; the leading
    `rotary_dim` dims of q/k are rotated with the half-rotation and the trailing
    `head_dim - rotary_dim` dims pass through unchanged.

    Distinct from `apply_rotary_pos_emb` (rotates the full head_dim, so a
    zero-padded width-head_dim table pairs dim i with i + head_dim/2) and from
    `apply_partial_rope_last_n_dims` (rotates the TRAILING dims, DeepSeek layout).
    Here dim i pairs with dim i + rotary_dim/2 within the leading block, matching
    HF's `apply_rotary_pos_emb` which slices to `cos.shape[-1]` before rotating.
    """
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    rotary_dim = cos.shape[-1]
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
    q_embed = torch.cat([(q_rot * cos) + (rotate_half(q_rot) * sin), q_pass], dim=-1)
    k_embed = torch.cat([(k_rot * cos) + (rotate_half(k_rot) * sin), k_pass], dim=-1)
    return q_embed, k_embed


def apply_interleaved_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """RoPE with interleaved (real, imag) pairing — DeepSeek-V2 / V3 / Kimi-K2.

    Matches HF's `apply_rotary_emb` (complex-number form) bit-for-bit but
    expressed in real arithmetic. For each consecutive pair `(q[2i],
    q[2i+1])` at position `p` and frequency `f_i`:
        q[2i]_new   = q[2i]   * cos(p*f_i) - q[2i+1] * sin(p*f_i)
        q[2i+1]_new = q[2i]   * sin(p*f_i) + q[2i+1] * cos(p*f_i)

    Note `cos` / `sin` here have last dim `head_dim` (matching our
    `RotaryEmbedding` output, which produces `cat([freqs, freqs])`); we
    take the first half since the second half mirrors it. The pairing
    convention differs from `apply_rotary_pos_emb`'s "stacked halves"
    layout — DeepSeek's checkpoint stores rope-dim weights interleaved.
    """
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    # Take only the first half — second half is identical (cat-of-self).
    rope_dim_half = q.shape[-1] // 2
    cos_half = cos[..., :rope_dim_half]
    sin_half = sin[..., :rope_dim_half]

    def _rotate(t: torch.Tensor) -> torch.Tensor:
        # Split into even / odd indices along the last dim.
        t_even = t[..., 0::2]
        t_odd = t[..., 1::2]
        rot_even = t_even * cos_half - t_odd * sin_half
        rot_odd = t_even * sin_half + t_odd * cos_half
        # Interleave back: stack along a new dim, then flatten.
        return torch.stack([rot_even, rot_odd], dim=-1).flatten(-2)

    return _rotate(q), _rotate(k)


def apply_partial_rope_last_n_dims(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    last_n_rotated: int,
    inverse: bool = False,
) -> torch.Tensor:
    """Rotate only the LAST `last_n_rotated` dims of `x` via interleaved RoPE.

    DeepSeek-V4 splits each KV head into `[nope_dims | rope_dims]` along the
    last axis; only the rope tail rotates. The reference V4 code expresses
    this as `apply_rotary_emb(x[..., -rd:], freqs_cis)` (in-place mutation
    of a slice). We return a new tensor for safety.

    On CUDA one Triton kernel (`partial_rope_kernel.py`) does the whole call,
    with the rounding of the PyTorch path, so the output is the same bit for
    bit. Other devices, and tensors that need a gradient, take the PyTorch path.

    Difference vs V2's `apply_interleaved_rotary_pos_emb`: V2 rotates the
    whole input (which is already the rope-only slice); V4 takes the full
    head and selectively rotates the tail. Centralizing the slice-and-rotate
    keeps callers from re-implementing the split.

    `inverse=True` rotates by the conjugate frequency. The reference uses
    this on the attention output to recover relative position encoding —
    `q · k^T` carries the position phase from both Q and K rotations, but
    after attention the output keeps Q's phase; rotating output by `-i`
    cancels it so subsequent layers see relative positions only.

    Shapes:
        x:   `(..., kv_head_dim)` where `kv_head_dim >= last_n_rotated`.
        cos, sin: `(B, T, last_n_rotated)` (full-dim form, halves
                  duplicated — matches our `RotaryEmbedding` output).
        Returns: `x` with the last `last_n_rotated` dims rotated.
    """
    if last_n_rotated <= 0 or last_n_rotated > x.shape[-1]:
        raise ValueError(
            f"last_n_rotated={last_n_rotated} out of range for x.shape[-1]={x.shape[-1]}"
        )
    if last_n_rotated % 2 != 0:
        raise ValueError(f"last_n_rotated must be even (interleaved RoPE), got {last_n_rotated}")
    if supports_partial_rope_kernel(x, cos, sin):
        tables = broadcast_rope_tables(x, cos, sin, last_n_rotated)
        if tables is not None:
            return partial_rope_triton(x, *tables, last_n_rotated, inverse=inverse)
    return _partial_rope_torch(x, cos, sin, last_n_rotated, inverse)


def _partial_rope_torch(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, last_n_rotated: int, inverse: bool
) -> torch.Tensor:
    """The PyTorch path of `apply_partial_rope_last_n_dims`, one op per step."""
    rope_part = x[..., -last_n_rotated:]
    rest_part = x[..., :-last_n_rotated]

    # Broadcast cos/sin over leading dims of rope_part.
    while cos.ndim < rope_part.ndim:
        cos = cos.unsqueeze(-2)
        sin = sin.unsqueeze(-2)

    # Take half — `RotaryEmbedding` emits `cat([freqs, freqs])` so the
    # second half mirrors the first. Interleaved pairing only needs one half.
    half = last_n_rotated // 2
    cos_half = cos[..., :half]
    sin_half = sin[..., :half] if not inverse else -sin[..., :half]

    real = rope_part[..., 0::2]
    imag = rope_part[..., 1::2]
    rot_real = real * cos_half - imag * sin_half
    rot_imag = real * sin_half + imag * cos_half
    rotated = torch.stack([rot_real, rot_imag], dim=-1).flatten(-2)

    if rest_part.shape[-1] == 0:
        return rotated
    return torch.cat([rest_part, rotated], dim=-1)
