"""Gated DeltaProduct (GDP) core math for Mistral 5 (NemoChonk).

A GDP layer keeps one fixed-size recurrent matrix state `S` per head of shape
`(num_v_heads, head_k_dim, head_v_dim)`. For each token, the layer decays `S`
once with a per-head scalar log-decay, applies `num_householder` sequential
rank-1 delta-rule updates (a Householder product transition), and reads the
updated state with `q`:

    S <- S * exp(g_t)
    for j in 0 .. num_householder - 1:
        S <- S + beta_{t,j} * k_{t,j} (v_{t,j} - S^T k_{t,j})^T
    o_t = S^T q_t

Two equivalent evaluation paths live here:

  - `gdp_recurrent`: folds each token's `num_householder` updates and query read
    into a single rank-`num_householder` WY matrix update so `S` is read once
    and written once per token. Decode steps and parity tests use this path.
  - `gdp_chunkwise`: runs a token-aligned chunked gated delta rule without
    padding zero queries on intermediate Householder steps, using BF16 intra-
    chunk matmuls on CUDA and TPU. Prefill uses this path.

All state math runs in fp32, and outputs return in `v.dtype`.
"""

from __future__ import annotations

import torch
from torch.nn import functional

from mini_infer.device import is_cuda_device, is_tpu_device


def gdp_log_decay(
    decay: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None = None,
) -> torch.Tensor:
    """Compute per-head scalar log-decay in fp32 with an optional lower clamp.

    Applies `-exp(a_log) * softplus(decay + dt_bias)` in fp32. When
    `lower_bound` is set (for example `-20.0` in NemoChonk Flash), clamps the
    result from below at `lower_bound`.
    """
    log_decay = -a_log.float().exp() * functional.softplus(decay.float() + dt_bias.float())
    if lower_bound is not None:
        log_decay = log_decay.clamp_min(lower_bound)
    return log_decay


def _gdp_token_step_wy(
    q_t: torch.Tensor,
    k_t: torch.Tensor,
    v_t: torch.Tensor,
    g_t: torch.Tensor,
    beta_t: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply one token's decay, `P` Householder updates, and query read in one state pass.

    Reads `state` once via `[k_0, ..., k_{P-1}, q] @ S_0`, solves the `P`-step
    lower-triangular dependency on `(B, H, dim_v)` vectors, and writes `state`
    once via a rank-`P` outer product.
    """
    num_householder = k_t.shape[2]
    s0 = state * g_t.exp()[:, :, None, None]
    kq = torch.cat([k_t, q_t.unsqueeze(2)], dim=2)
    proj = torch.matmul(kq, s0)
    kk_q = torch.matmul(kq, k_t.transpose(-1, -2))

    delta_list: list[torch.Tensor] = []
    for j in range(num_householder):
        pred = proj[:, :, j, :]
        for prev in range(j):
            pred = pred + kk_q[:, :, j, prev : prev + 1] * delta_list[prev]
        delta_list.append((v_t[:, :, j, :] - pred) * beta_t[:, :, j : j + 1])

    deltas = torch.stack(delta_list, dim=2)
    new_state = s0 + torch.matmul(k_t.transpose(-1, -2), deltas)
    q_corr = torch.matmul(kk_q[:, :, num_householder : num_householder + 1, :], deltas).squeeze(2)
    out_t = proj[:, :, num_householder, :] + q_corr
    return out_t, new_state


def gdp_recurrent(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run Gated DeltaProduct one token at a time.

    The caller normalizes `q` and `k` with L2 norm and scales `q` by
    `head_k_dim ** -0.5` before calling this function.

    Args:
        q: `(batch, seq_len, num_heads, dim_k)` queries.
        k: `(batch, seq_len, num_heads, num_householder, dim_k)` keys.
        v: `(batch, seq_len, num_heads, num_householder, dim_v)` values.
        g: `(batch, seq_len, num_heads)` fp32 log-decays.
        beta: `(batch, seq_len, num_heads, num_householder)` fp32 step sizes.
        initial_state: `(batch, num_heads, dim_k, dim_v)` fp32 state, or None.

    Returns:
        `(out, state)` where `out` has shape `(batch, seq_len, num_heads, dim_v)`
        in `v.dtype` and `state` has shape `(batch, num_heads, dim_k, dim_v)` in
        fp32.
    """
    batch, seq_len, num_heads, dim_k = q.shape
    dim_v = v.shape[-1]

    q32 = q.float()
    k32 = k.float()
    v32 = v.float()
    g32 = g.float()
    beta32 = beta.float()

    state = (
        q32.new_zeros(batch, num_heads, dim_k, dim_v)
        if initial_state is None
        else initial_state.float()
    )

    # Single-token decode skips list stacking so XLA compiles a static graph.
    if seq_len == 1:
        out_single, state = _gdp_token_step_wy(
            q32[:, 0], k32[:, 0], v32[:, 0], g32[:, 0], beta32[:, 0], state
        )
        return out_single.unsqueeze(1).to(v.dtype), state

    outputs: list[torch.Tensor] = []
    for t in range(seq_len):
        out_t, state = _gdp_token_step_wy(
            q32[:, t], k32[:, t], v32[:, t], g32[:, t], beta32[:, t], state
        )
        outputs.append(out_t)
    out = torch.stack(outputs, dim=1)
    return out.to(v.dtype), state


def gdp_chunkwise(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run Gated DeltaProduct over a span via a token-aligned chunked delta rule.

    Groups `tokens_per_chunk` whole tokens (`tokens_per_chunk * num_householder`
    update steps) into each chunk. Only the first step of each token applies the
    token log-decay `g`, while the remaining steps use zero log-decay. Query
    projections run only on the `tokens_per_chunk` actual queries per chunk
    instead of padding zero queries for intermediate Householder steps.
    """
    batch, seq_len, num_heads, dim_k = q.shape
    num_householder = k.shape[3]
    dim_v = v.shape[-1]

    tokens_per_chunk = max(1, chunk_size // num_householder)
    step_chunk = tokens_per_chunk * num_householder
    pad_tok = (-seq_len) % tokens_per_chunk
    total_tok = seq_len + pad_tok
    num_chunks = total_tok // tokens_per_chunk

    q_pad = functional.pad(q.float(), (0, 0, 0, 0, 0, pad_tok))
    k_pad = functional.pad(k.float(), (0, 0, 0, 0, 0, 0, 0, pad_tok))
    v_pad = functional.pad(v.float(), (0, 0, 0, 0, 0, 0, 0, pad_tok))
    g_pad = functional.pad(g.float(), (0, 0, 0, pad_tok))
    beta_pad = functional.pad(beta.float(), (0, 0, 0, 0, 0, pad_tok))

    qc = (
        q_pad.view(batch, num_chunks, tokens_per_chunk, num_heads, dim_k)
        .permute(0, 3, 1, 2, 4)
        .contiguous()
    )
    kc = (
        k_pad.permute(0, 2, 1, 3, 4)
        .reshape(batch, num_heads, num_chunks, step_chunk, dim_k)
        .contiguous()
    )
    vc = (
        v_pad.permute(0, 2, 1, 3, 4)
        .reshape(batch, num_heads, num_chunks, step_chunk, dim_v)
        .contiguous()
    )
    beta_c = beta_pad.permute(0, 2, 1, 3).reshape(batch, num_heads, num_chunks, step_chunk)

    # Every Householder sub-step within token `i` shares cumulative log-decay `g_q[..., i]`.
    g_q = (
        g_pad.view(batch, num_chunks, tokens_per_chunk, num_heads)
        .permute(0, 3, 1, 2)
        .cumsum(dim=-1)
    )
    g_cum = (
        g_q.unsqueeze(-1)
        .expand(batch, num_heads, num_chunks, tokens_per_chunk, num_householder)
        .reshape(batch, num_heads, num_chunks, step_chunk)
    )

    device = qc.device
    use_half = (is_cuda_device(device) or is_tpu_device(device)) and v.dtype in (
        torch.bfloat16,
        torch.float16,
    )
    compute_dtype = v.dtype if use_half else torch.float32

    step_causal = torch.tril(torch.ones(step_chunk, step_chunk, dtype=torch.bool, device=device))
    decay_kk = (
        (g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)).masked_fill(~step_causal, float("-inf")).exp()
    )

    tok_causal = torch.tril(
        torch.ones(tokens_per_chunk, tokens_per_chunk, dtype=torch.bool, device=device)
    )
    decay_tok = (
        (g_q.unsqueeze(-1) - g_q.unsqueeze(-2)).masked_fill(~tok_causal, float("-inf")).exp()
    )
    decay_qk = (
        decay_tok.unsqueeze(-1)
        .expand(
            batch,
            num_heads,
            num_chunks,
            tokens_per_chunk,
            tokens_per_chunk,
            num_householder,
        )
        .reshape(batch, num_heads, num_chunks, tokens_per_chunk, step_chunk)
    )

    if use_half:
        kc_h = kc.to(compute_dtype)
        qc_h = qc.to(compute_dtype)
        vc_h = vc.to(compute_dtype)
        kk = (kc_h @ kc_h.transpose(-1, -2)).float()
        qk = (qc_h @ kc_h.transpose(-1, -2)).float()
    else:
        kk = kc @ kc.transpose(-1, -2)
        qk = qc @ kc.transpose(-1, -2)

    gram = (kk * decay_kk * beta_c.unsqueeze(-1)).tril(diagonal=-1)
    identity = torch.eye(step_chunk, dtype=torch.float32, device=device)
    transform = torch.linalg.solve_triangular(
        gram + identity, torch.diag_embed(beta_c), upper=False, unitriangular=True
    )

    g_step_exp = g_cum.exp().unsqueeze(-1)
    g_q_exp = g_q.exp().unsqueeze(-1)
    end = g_q[..., -1:]
    end_decay = end.exp().unsqueeze(-1)

    if use_half:
        t_h = transform.to(compute_dtype)
        w = (t_h @ (g_step_exp * kc).to(compute_dtype)).float()
        u = (t_h @ vc_h).float()
        attn = qk * decay_qk
        q_decayed = qc * g_q_exp
        k_to_end = kc * (end - g_cum).exp().unsqueeze(-1)
    else:
        w = transform @ (g_step_exp * kc)
        u = transform @ vc
        attn = qk * decay_qk
        q_decayed = qc * g_q_exp
        k_to_end = kc * (end - g_cum).exp().unsqueeze(-1)

    state = qc.new_zeros(batch, num_heads, dim_k, dim_v)
    if initial_state is not None:
        state = state + initial_state.float()

    out = qc.new_empty(batch, num_heads, num_chunks, tokens_per_chunk, dim_v)
    for n in range(num_chunks):
        v_adjusted = u[:, :, n] - w[:, :, n] @ state
        out[:, :, n] = q_decayed[:, :, n] @ state + attn[:, :, n] @ v_adjusted
        state = state * end_decay[:, :, n] + k_to_end[:, :, n].transpose(-1, -2) @ v_adjusted

    out_flat = out.permute(0, 2, 3, 1, 4).reshape(batch, total_tok, num_heads, dim_v)[:, :seq_len]
    return out_flat.to(v.dtype), state


def gdp_gated_group_rmsnorm(
    y: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    *,
    group_size: int,
    eps: float,
) -> torch.Tensor:
    """Apply Mamba-2 style gated group RMSNorm (`norm_before_gate=False`).

    Multiplies `y` by `silu(gate)` in fp32, normalizes each group of
    `group_size` channels with RMSNorm, scales by `weight` in fp32, and casts
    back to `y.dtype`.
    """
    input_dtype = y.dtype
    gated = y.float() * functional.silu(gate.float())
    grouped = gated.view(*gated.shape[:-1], -1, group_size)
    normed = grouped * torch.rsqrt(grouped.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (normed.view_as(gated) * weight.float()).to(input_dtype)
