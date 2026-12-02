"""HCA / CSA core attention: shared-KV MQA with attention sink and sparse gather.

The DeepSeek-V4 reference dispatches every attention call (HCA, CSA,
pure-SWA) through one tile-lang `sparse_attn` kernel. The kernel takes:

    q          : (B, T, n_h, c)
    kv         : (B, n_kv, c)          # SHARED across heads — V == K == kv
    attn_sink  : (n_h,)                # per-head learnable softmax-denom logit
    topk_idxs  : (B, T, n_topk)        # int indices into kv; -1 = padding

and returns `o : (B, T, n_h, c)`. For each `(B, T)` query, it gathers
the topk_idxs columns of `kv`, runs softmax with the sink baked into
the denominator, and writes the weighted-V output (V is the same kv
tensor — no separate V projection in V4's "Shared KV MQA").

We mirror that signature in pure PyTorch. The kernel exists because
sparse gather + per-head softmax + sink is awkward to express
efficiently in a generic SDPA call — but for parity testing on
synthetic configs, a vectorized PyTorch implementation is sufficient
and serves as the oracle for any future Triton port.

Variables:
- `n_topk` is the number of source positions per query. For HCA at
  prefill: `min(seqlen, window_size) + (seqlen // m')`. For CSA at
  prefill: `min(seqlen, window_size) + min(top_k, seqlen // m)`.
- A `topk_idx` of `-1` means "this slot is padding" and contributes
  nothing to the softmax (logit forced to `-inf`).

Sink semantics (V4 paper §2.3.3 formula 27, confirmed by the reference
kernel):
    den = sum_k exp(score_{q,k,h}) + exp(z'_h)
    o_{q,h,d} = sum_k softmax_k(score_{q,*,h})[k] * kv[k, d]
where the sink contributes to the denominator but has no value, so the
output magnitude shrinks by `exp(z'_h) / den` worth of mass per query.
The "concat one extra key with value=0 and logit=z'_h" formulation is
mathematically identical and is what we implement (it's easier to read
and to differentiate than the explicit two-term denominator).
"""

from __future__ import annotations

import torch

# Max elements for one unchunked `(B, T, n_topk, c)` gather buffer (~64 MB in bf16).
_HCA_GATHER_ELEM_LIMIT = 32 * 1024 * 1024
_HCA_Q_CHUNK = 64


def _hca_mqa_chunk(
    q: torch.Tensor,
    kv: torch.Tensor,
    sink_logits_f32: torch.Tensor,
    topk_idxs: torch.Tensor,
    softmax_scale: float,
    batch_idx: torch.Tensor,
    use_half: bool,
) -> torch.Tensor:
    """Compute HCA MQA with sink over a query slice `(B, T_c, n_h, c)`."""
    bsz, seqlen, n_h, _ = q.shape
    is_padding = topk_idxs < 0  # (B, T_c, n_topk)
    safe_idxs = topk_idxs.clamp(min=0)
    # Direct batch indexing avoids expanding `kv` to `(B, T_c, n_kv, c)`.
    gathered = kv[batch_idx, safe_idxs]  # (B, T_c, n_topk, c)

    if use_half:
        scores = torch.matmul(q, gathered.transpose(-1, -2)).float() * softmax_scale
    else:
        scores = (
            torch.matmul(q.float(), gathered.float().transpose(-1, -2)) * softmax_scale
        )
    scores = scores.masked_fill(is_padding.unsqueeze(2), float("-inf"))

    sink_col = sink_logits_f32.view(1, 1, n_h, 1).expand(bsz, seqlen, n_h, 1)
    weights = torch.cat([scores, sink_col], dim=-1).softmax(dim=-1)[..., :-1]

    if use_half:
        out = torch.matmul(weights.to(q.dtype), gathered)
    else:
        out = torch.matmul(weights, gathered.float()).to(q.dtype)
    return out


def hca_mqa_with_sink(
    q: torch.Tensor,
    kv: torch.Tensor,
    sink_logits: torch.Tensor,
    topk_idxs: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    """Sparse-gather MQA with per-head sink and shared K=V tensor.

    Chunks along the query axis on long prefills so the gathered `(B, T, n_topk, c)`
    buffer stays bounded instead of overflowing GPU memory. Uses tensor-core
    batched matmuls on CUDA half inputs while keeping softmax in fp32.
    """
    bsz, seqlen, n_h, c = q.shape
    if kv.shape[0] != bsz or kv.shape[2] != c:
        raise ValueError(
            f"kv shape {tuple(kv.shape)} does not match q ({bsz=}, c={c}); expected (B, n_kv, c)"
        )
    if sink_logits.shape != (n_h,):
        raise ValueError(f"sink_logits shape {tuple(sink_logits.shape)} != (n_h={n_h},)")
    if topk_idxs.shape[:2] != (bsz, seqlen):
        raise ValueError(
            f"topk_idxs leading shape {tuple(topk_idxs.shape[:2])} != (B={bsz}, T={seqlen})"
        )

    n_topk = topk_idxs.shape[2]
    use_half = q.is_cuda and q.dtype in (torch.bfloat16, torch.float16) and kv.dtype == q.dtype
    sink_logits_f32 = sink_logits.float()
    batch_idx = torch.arange(bsz, device=q.device).view(bsz, 1, 1)

    if seqlen <= _HCA_Q_CHUNK or bsz * seqlen * n_topk * c <= _HCA_GATHER_ELEM_LIMIT:
        return _hca_mqa_chunk(
            q, kv, sink_logits_f32, topk_idxs, softmax_scale, batch_idx, use_half
        )

    out = torch.empty_like(q)
    for start in range(0, seqlen, _HCA_Q_CHUNK):
        end = min(start + _HCA_Q_CHUNK, seqlen)
        out[:, start:end] = _hca_mqa_chunk(
            q[:, start:end],
            kv,
            sink_logits_f32,
            topk_idxs[:, start:end],
            softmax_scale,
            batch_idx,
            use_half,
        )
    return out
