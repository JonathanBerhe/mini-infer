"""Block-sparse paged attention for the MSA decode path (MiniMax-M3).

The torch oracle for M3 materializes the FULL per-request K/V history each step
and applies a dense additive block mask (`packed_attention_torch(block_mask=...)`),
so its per-step traffic grows with context length. At decode the query only
attends to the indexer's selected index blocks (top-k + local), so the kernel
path reads exactly those blocks from the paged pool via the block table and
never materializes the rest: per-step traffic is O(topk * index_block_size)
regardless of context.

Two implementations:
- `msa_paged_decode_torch`: pure PyTorch, hardware-agnostic. Validated CPU-side
  against the dense-mask oracle (`tests/unit/models/minimax_m3/test_msa_paged_attention.py`).
- `msa_paged_decode_triton`: CUDA-only Triton kernel, one program per
  (request, q_head), online softmax in fp32 over the selected blocks only.
  Mirrors `paged_attention.py`'s decode kernel plus the selection indirection.

Selection comes from `MiniMaxM3Indexer.select_cached` (the same routine that
builds the oracle's dense mask, so both paths share one selection). The
selection is PER INDEX HEAD — `index_n_heads == num_key_value_heads`, one
independent block set per KV / GQA group (transformers 5.14 semantics) — so
each request carries a `(num_kv_heads, topk)` id tensor and each KV head's
program walks its own block list. At decode the query is the newest token
(position `seq_len - 1`), so every cached position in a selected block is
causally visible; the only masking needed is `position < seq_len` in the
(possibly partial) last block.
"""

from __future__ import annotations

import math

import torch

from mini_infer.device import is_cuda_device, require_cuda_device

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:  # macOS / no-CUDA installs typically lack triton
    _TRITON_AVAILABLE = False
    triton = None
    tl = None


def supports_msa_kernel(device: torch.device | str) -> bool:
    """Whether the MSA block-sparse decode kernel can run on this device."""
    if not _TRITON_AVAILABLE:
        return False
    return is_cuda_device(device)


def _selected_pool_entries(
    selected_blocks: torch.Tensor,
    block_table: torch.Tensor,
    seq_len: int,
    index_block_size: int,
    pool_block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Translate selected INDEX-block ids into (physical pool block id, base pos) pairs.

    An index block spans `index_block_size` tokens; the pool stores
    `pool_block_size` tokens per physical block. Each selected index block
    therefore expands to `index_block_size // pool_block_size` pool entries
    (the sizes must divide; enforced by the caller). `-1` selection padding
    expands to `-1` base positions, which the consumers mask out.

    Selected ids are sorted ASCENDING first (mirroring the reference kernel's
    contract): it fixes the accumulation order to a deterministic position
    order, matching the oracle's natural key order.

    Returns `(pool_ids, base_positions)`, both 1D int32 of length
    `num_selected * ratio`, where entry i covers token positions
    `[base_positions[i], base_positions[i] + pool_block_size)`.
    """
    device = selected_blocks.device
    ratio = index_block_size // pool_block_size
    # Ascending sort; -1 padding sorts to the FRONT, which is fine (dead entries
    # are masked wherever they land).
    sel = selected_blocks.to(torch.int64).sort().values  # (topk,)
    chunk = torch.arange(ratio, device=device, dtype=torch.int64)  # (ratio,)
    # Logical pool-block index of each (selected index block, chunk) pair.
    logical = sel[:, None] * ratio + chunk[None, :]  # (topk, ratio)
    base = logical * pool_block_size  # token base position per entry
    valid = (sel[:, None] >= 0) & (base < seq_len)
    # Clamp invalid logical ids to 0 so the block-table gather stays in range;
    # the -1 base positions mark them dead for the consumers.
    logical_safe = logical.clamp(min=0).clamp(max=max(block_table.numel() - 1, 0))
    pool_ids = block_table.to(torch.int64)[logical_safe]
    pool_ids = torch.where(valid, pool_ids, torch.zeros_like(pool_ids))
    base = torch.where(valid, base, torch.full_like(base, -1))
    return pool_ids.reshape(-1).to(torch.int32), base.reshape(-1).to(torch.int32)


def _selected_pool_entries_batched(
    selected_blocks: list[torch.Tensor],
    block_tables: list[torch.Tensor],
    seq_lens_t: torch.Tensor,
    index_block_size: int,
    pool_block_size: int,
    num_kv_heads: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Translate selected index-block ids into physical pool ids and base positions for a batch.

    Computes all `(batch, num_kv_heads)` rows in one vectorized GPU pass instead
    of looping per request and per head. Output tensors have shape
    `(batch, num_kv_heads, max_entries)` in int32 and match `_selected_pool_entries`.
    """
    device = seq_lens_t.device
    batch = len(selected_blocks)
    ratio = index_block_size // pool_block_size

    topks = [t.shape[1] for t in selected_blocks]
    max_topk = max(topks)
    if all(tk == max_topk for tk in topks):
        sel = torch.stack(selected_blocks, dim=0).to(device=device, dtype=torch.int64)
    else:
        sel = torch.full((batch, num_kv_heads, max_topk), -1, dtype=torch.int64, device=device)
        for r, sb in enumerate(selected_blocks):
            sel[r, :, : sb.shape[1]] = sb.to(device=device, dtype=torch.int64)

    # Sort each (request, kv_head) row ascending so accumulation order matches the oracle.
    sel = sel.sort(dim=-1).values
    max_entries = max_topk * ratio
    chunk = torch.arange(ratio, device=device, dtype=torch.int64)
    logical = (sel.unsqueeze(-1) * ratio + chunk).reshape(batch, num_kv_heads, max_entries)
    base = logical * pool_block_size
    sel_valid = (sel >= 0).unsqueeze(-1).expand(batch, num_kv_heads, max_topk, ratio)
    valid = sel_valid.reshape(batch, num_kv_heads, max_entries) & (
        base < seq_lens_t.to(torch.int64)[:, None, None]
    )

    table_lens = [bt.numel() for bt in block_tables]
    max_blocks = max(max(table_lens, default=0), 1)
    if all(tl_ == max_blocks for tl_ in table_lens):
        tables = torch.stack(block_tables, dim=0).to(device=device, dtype=torch.int64)
    else:
        tables = torch.zeros((batch, max_blocks), dtype=torch.int64, device=device)
        for r, bt in enumerate(block_tables):
            if bt.numel() > 0:
                tables[r, : bt.numel()] = bt.to(device=device, dtype=torch.int64)

    logical_safe = logical.clamp(min=0, max=max_blocks - 1)
    req_idx = torch.arange(batch, device=device, dtype=torch.int64)[:, None, None]
    gathered = tables[req_idx, logical_safe]
    pool_ids = torch.where(valid, gathered, 0).to(torch.int32)
    base_pos = torch.where(valid, base, -1).to(torch.int32)
    return pool_ids.contiguous(), base_pos.contiguous()


def msa_paged_decode_torch(
    q: torch.Tensor,
    k_pool_layer: torch.Tensor,
    v_pool_layer: torch.Tensor,
    block_tables: list[torch.Tensor],
    seq_lens: list[int],
    selected_blocks: list[torch.Tensor],
    *,
    index_block_size: int,
    scale: float | None = None,
) -> torch.Tensor:
    """Pure PyTorch reference: gather ONLY the selected blocks, then attention.

    Shapes:
      q               : (B, num_q_heads, head_dim), one decode token per request
      k_pool_layer    : (num_blocks, pool_block_size, num_kv_heads, head_dim)
      v_pool_layer    : same shape
      block_tables    : per request, 1D int tensor of pool block ids in order
      seq_lens        : per request, cached length INCLUDING the current token
      selected_blocks : per request, (num_kv_heads, topk) int64 selected
                        index-block ids, -1 padded — one row per KV / GQA
                        group (the decode row of
                        `MiniMaxM3Indexer.select_cached`)

    Returns: (B, num_q_heads, head_dim).
    """
    batch, num_q_heads, head_dim = q.shape
    _, pool_block_size, num_kv_heads, _ = k_pool_layer.shape
    if index_block_size % pool_block_size != 0:
        raise ValueError(
            f"index_block_size={index_block_size} must be a multiple of the pool "
            f"block_size={pool_block_size} for the block-sparse decode path"
        )
    if num_q_heads % num_kv_heads != 0:
        raise ValueError(f"num_q_heads={num_q_heads} not divisible by num_kv_heads={num_kv_heads}")
    group_size = num_q_heads // num_kv_heads
    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)

    outs = []
    offs = torch.arange(pool_block_size, device=q.device, dtype=torch.int32)
    for r in range(batch):
        if selected_blocks[r].ndim != 2 or selected_blocks[r].shape[0] != num_kv_heads:
            raise ValueError(
                f"request {r}: selected_blocks must be (num_kv_heads={num_kv_heads}, topk); "
                f"got {tuple(selected_blocks[r].shape)}"
            )
        head_outs = []
        for kv_h in range(num_kv_heads):
            pool_ids, base = _selected_pool_entries(
                selected_blocks[r][kv_h],
                block_tables[r],
                seq_lens[r],
                index_block_size,
                pool_block_size,
            )
            # Expand entries to token positions; drop dead entries and the tail
            # beyond seq_len (partial last block).
            positions = base[:, None] + offs[None, :]  # (entries, pool_block_size)
            keep = (base[:, None] >= 0) & (positions < seq_lens[r])
            entry_ids = pool_ids[:, None].expand_as(positions)[keep].long()
            slot = (positions % pool_block_size)[keep].long()
            k_sel = k_pool_layer[entry_ids, slot, kv_h].float()  # (n_sel, d)
            v_sel = v_pool_layer[entry_ids, slot, kv_h].float()

            q_g = q[r, kv_h * group_size : (kv_h + 1) * group_size].float()  # (group, d)
            scores = torch.einsum("gd,sd->gs", q_g, k_sel) * scale
            weights = torch.softmax(scores, dim=-1)
            head_outs.append(torch.einsum("gs,sd->gd", weights, v_sel))
        outs.append(torch.cat(head_outs, dim=0))
    return torch.stack(outs, dim=0).to(q.dtype)


if _TRITON_AVAILABLE:

    @triton.jit  # type: ignore[untyped-decorator]
    def _msa_paged_decode_kernel(  # type: ignore[no-untyped-def]
        Q_ptr,
        K_pool_ptr,
        V_pool_ptr,
        pool_ids_ptr,  # (B, num_kv_heads, max_entries) int32 physical pool block ids
        base_pos_ptr,  # (B, num_kv_heads, max_entries) int32 token base positions, -1 = dead
        seq_lens_ptr,  # (B,) int32
        Out_ptr,
        max_entries,
        stride_q_b,
        stride_q_h,
        stride_q_d,
        stride_kv_blk,
        stride_kv_pos,
        stride_kv_h,
        stride_kv_d,
        stride_o_b,
        stride_o_h,
        stride_o_d,
        GROUP: tl.constexpr,  # q heads per kv head (16 for M3)
        HEAD_DIM: tl.constexpr,
        POOL_BLOCK_SIZE: tl.constexpr,
        SCALE: tl.constexpr,
    ) -> None:
        # One program per (request, KV head): a (GROUP, HEAD_DIM) output tile
        # covering the whole GQA group. Each selected K/V block is read ONCE
        # per group (vs once per q head in a per-head grid), and QK / PV are
        # real tl.dot MMAs. The selection is one block set PER KV head
        # (index_n_heads == num_kv_heads, transformers 5.14 semantics), so
        # each program walks its own head's entry row; dead entries carry
        # base position -1.
        req_idx = tl.program_id(0)
        kv_h = tl.program_id(1)
        num_kv_heads = tl.num_programs(1)

        seq_len = tl.load(seq_lens_ptr + req_idx)

        g_offsets = tl.arange(0, GROUP)  # q heads kv_h*GROUP .. +GROUP-1
        d_offsets = tl.arange(0, HEAD_DIM)
        q_offsets = (
            req_idx * stride_q_b
            + (kv_h * GROUP + g_offsets[:, None]) * stride_q_h
            + d_offsets[None, :] * stride_q_d
        )
        q = tl.load(Q_ptr + q_offsets)  # (GROUP, HEAD_DIM), pool dtype

        # Online-softmax accumulators, one lane per q head; fp32 throughout,
        # same as the torch oracle (scores fp32, softmax fp32, fp32 acc).
        m_i = tl.full([GROUP], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([GROUP], dtype=tl.float32)
        acc = tl.zeros([GROUP, HEAD_DIM], dtype=tl.float32)

        pos_in_block = tl.arange(0, POOL_BLOCK_SIZE)
        entry_offset = (req_idx * num_kv_heads + kv_h) * max_entries

        for entry in range(0, max_entries):
            base = tl.load(base_pos_ptr + entry_offset + entry)
            # Dead entries (selection -1 padding, sorted to the front) are
            # skipped OUTSIDE the softmax update: running them through would
            # compute exp(-inf - -inf) = nan in the rescale while the running
            # max is still -inf. The branch is a uniform scalar, so the whole
            # program skips together (no divergence cost).
            if base >= 0:
                block_id = tl.load(pool_ids_ptr + entry_offset + entry)
                global_pos = base + pos_in_block
                # The tail past seq_len (partial last block) masks to -inf.
                mask = global_pos < seq_len

                k_offsets = (
                    block_id * stride_kv_blk
                    + pos_in_block[:, None] * stride_kv_pos
                    + kv_h * stride_kv_h
                    + d_offsets[None, :] * stride_kv_d
                )
                k = tl.load(K_pool_ptr + k_offsets, mask=mask[:, None], other=0.0)

                # QK in the storage dtype with fp32 accumulation: bf16*bf16
                # products are exact in fp32, so only the reduction order
                # differs from the oracle's fp32 einsum.
                scores = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * SCALE
                scores = tl.where(mask[None, :], scores, -float("inf"))

                m_new = tl.maximum(m_i, tl.max(scores, axis=1))
                alpha = tl.exp(m_i - m_new)
                p = tl.exp(scores - m_new[:, None])  # (GROUP, POOL_BLOCK_SIZE) fp32
                l_i = l_i * alpha + tl.sum(p, axis=1)

                v_offsets = (
                    block_id * stride_kv_blk
                    + pos_in_block[:, None] * stride_kv_pos
                    + kv_h * stride_kv_h
                    + d_offsets[None, :] * stride_kv_d
                )
                v = tl.load(V_pool_ptr + v_offsets, mask=mask[:, None], other=0.0)
                if V_pool_ptr.dtype.element_ty == tl.float32:
                    pv = tl.dot(p, v, input_precision="ieee", out_dtype=tl.float32)
                else:
                    pv = tl.dot(p.to(v.dtype), v, out_dtype=tl.float32)
                acc = acc * alpha[:, None] + pv
                m_i = m_new

        out = acc / l_i[:, None]
        out_offsets = (
            req_idx * stride_o_b
            + (kv_h * GROUP + g_offsets[:, None]) * stride_o_h
            + d_offsets[None, :] * stride_o_d
        )
        tl.store(Out_ptr + out_offsets, out.to(Out_ptr.dtype.element_ty))

    @triton.jit  # type: ignore[untyped-decorator]
    def _msa_paged_decode_split_kernel(  # type: ignore[no-untyped-def]
        Q_ptr,
        K_pool_ptr,
        V_pool_ptr,
        pool_ids_ptr,
        base_pos_ptr,
        seq_lens_ptr,
        Partial_acc_ptr,  # (B, num_q_heads, NUM_SPLITS, HEAD_DIM) fp32
        Partial_m_ptr,  # (B, num_q_heads, NUM_SPLITS) fp32
        Partial_l_ptr,  # (B, num_q_heads, NUM_SPLITS) fp32
        max_entries,
        entries_per_split,
        num_splits,
        stride_q_b,
        stride_q_h,
        stride_q_d,
        stride_kv_blk,
        stride_kv_pos,
        stride_kv_h,
        stride_kv_d,
        stride_pa_b,
        stride_pa_h,
        stride_pa_s,
        stride_pa_d,
        stride_pm_b,
        stride_pm_h,
        stride_pm_s,
        GROUP: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        POOL_BLOCK_SIZE: tl.constexpr,
        SCALE: tl.constexpr,
    ) -> None:
        """Split-KV MSA decode kernel: one program per (request, kv_head, split)."""
        req_idx = tl.program_id(0)
        kv_h = tl.program_id(1)
        split_idx = tl.program_id(2)
        num_kv_heads = tl.num_programs(1)

        seq_len = tl.load(seq_lens_ptr + req_idx)

        g_offsets = tl.arange(0, GROUP)
        d_offsets = tl.arange(0, HEAD_DIM)
        q_offsets = (
            req_idx * stride_q_b
            + (kv_h * GROUP + g_offsets[:, None]) * stride_q_h
            + d_offsets[None, :] * stride_q_d
        )
        q = tl.load(Q_ptr + q_offsets)

        m_i = tl.full([GROUP], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([GROUP], dtype=tl.float32)
        acc = tl.zeros([GROUP, HEAD_DIM], dtype=tl.float32)

        pos_in_block = tl.arange(0, POOL_BLOCK_SIZE)
        entry_offset = (req_idx * num_kv_heads + kv_h) * max_entries
        start_entry = split_idx * entries_per_split
        end_entry = tl.minimum(start_entry + entries_per_split, max_entries)

        for entry in range(start_entry, end_entry):
            base = tl.load(base_pos_ptr + entry_offset + entry)
            if base >= 0:
                block_id = tl.load(pool_ids_ptr + entry_offset + entry)
                global_pos = base + pos_in_block
                mask = global_pos < seq_len

                k_offsets = (
                    block_id * stride_kv_blk
                    + pos_in_block[:, None] * stride_kv_pos
                    + kv_h * stride_kv_h
                    + d_offsets[None, :] * stride_kv_d
                )
                k = tl.load(K_pool_ptr + k_offsets, mask=mask[:, None], other=0.0)
                scores = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * SCALE
                scores = tl.where(mask[None, :], scores, -float("inf"))

                m_new = tl.maximum(m_i, tl.max(scores, axis=1))
                alpha = tl.exp(m_i - m_new)
                p = tl.exp(scores - m_new[:, None])
                l_i = l_i * alpha + tl.sum(p, axis=1)

                v = tl.load(V_pool_ptr + k_offsets, mask=mask[:, None], other=0.0)
                if V_pool_ptr.dtype.element_ty == tl.float32:
                    pv = tl.dot(p, v, input_precision="ieee", out_dtype=tl.float32)
                else:
                    pv = tl.dot(p.to(v.dtype), v, out_dtype=tl.float32)
                acc = acc * alpha[:, None] + pv
                m_i = m_new

        pa_offsets = (
            req_idx * stride_pa_b
            + (kv_h * GROUP + g_offsets[:, None]) * stride_pa_h
            + split_idx * stride_pa_s
            + d_offsets[None, :] * stride_pa_d
        )
        tl.store(Partial_acc_ptr + pa_offsets, acc)
        pm_offsets = (
            req_idx * stride_pm_b
            + (kv_h * GROUP + g_offsets) * stride_pm_h
            + split_idx * stride_pm_s
        )
        tl.store(Partial_m_ptr + pm_offsets, m_i)
        tl.store(Partial_l_ptr + pm_offsets, l_i)


def msa_paged_decode_triton(
    q: torch.Tensor,
    k_pool_layer: torch.Tensor,
    v_pool_layer: torch.Tensor,
    block_tables: list[torch.Tensor],
    seq_lens: list[int],
    selected_blocks: list[torch.Tensor],
    *,
    index_block_size: int,
    scale: float | None = None,
) -> torch.Tensor:
    """CUDA-only Triton launcher. Same contract as `msa_paged_decode_torch`."""
    if not _TRITON_AVAILABLE:
        raise RuntimeError("triton not available; use msa_paged_decode_torch instead")
    require_cuda_device(q.device, "MSA block-sparse decode kernel")

    batch, num_q_heads, head_dim = q.shape
    _, pool_block_size, num_kv_heads, _ = k_pool_layer.shape
    if index_block_size % pool_block_size != 0:
        raise ValueError(
            f"index_block_size={index_block_size} must be a multiple of the pool "
            f"block_size={pool_block_size} for the block-sparse decode path"
        )
    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)

    group = num_q_heads // num_kv_heads
    if group < 16 or pool_block_size < 16 or head_dim < 16:
        # tl.dot needs every MMA dim >= 16; tiny shapes take the torch reference.
        return msa_paged_decode_torch(
            q,
            k_pool_layer,
            v_pool_layer,
            block_tables,
            seq_lens,
            selected_blocks,
            index_block_size=index_block_size,
            scale=scale,
        )

    num_kv_heads_local = k_pool_layer.shape[2]
    seq_lens_t = torch.tensor(seq_lens, dtype=torch.int32, device=q.device)
    pool_ids, base_pos = _selected_pool_entries_batched(
        selected_blocks,
        block_tables,
        seq_lens_t,
        index_block_size,
        pool_block_size,
        num_kv_heads_local,
    )
    max_entries = pool_ids.shape[2]

    q_c = q.contiguous()
    if batch * num_kv_heads < 32 and max_entries >= 32:
        num_splits = min(max(1, 64 // max(batch * num_kv_heads, 1)), max_entries // 8, 16)
    else:
        num_splits = 1

    if num_splits > 1:
        entries_per_split = (max_entries + num_splits - 1) // num_splits
        partial_acc = torch.empty(
            (batch, num_q_heads, num_splits, head_dim), dtype=torch.float32, device=q.device
        )
        partial_m = torch.empty(
            (batch, num_q_heads, num_splits), dtype=torch.float32, device=q.device
        )
        partial_l = torch.empty(
            (batch, num_q_heads, num_splits), dtype=torch.float32, device=q.device
        )
        grid_split = (batch, num_kv_heads, num_splits)
        _msa_paged_decode_split_kernel[grid_split](
            q_c,
            k_pool_layer,
            v_pool_layer,
            pool_ids,
            base_pos,
            seq_lens_t,
            partial_acc,
            partial_m,
            partial_l,
            max_entries,
            entries_per_split,
            num_splits,
            q_c.stride(0),
            q_c.stride(1),
            q_c.stride(2),
            k_pool_layer.stride(0),
            k_pool_layer.stride(1),
            k_pool_layer.stride(2),
            k_pool_layer.stride(3),
            partial_acc.stride(0),
            partial_acc.stride(1),
            partial_acc.stride(2),
            partial_acc.stride(3),
            partial_m.stride(0),
            partial_m.stride(1),
            partial_m.stride(2),
            GROUP=group,
            HEAD_DIM=head_dim,
            POOL_BLOCK_SIZE=pool_block_size,
            SCALE=scale,
        )
        m_global = partial_m.max(dim=2, keepdim=True).values
        weights = torch.where(partial_l > 0.0, torch.exp(partial_m - m_global), 0.0)
        denom = (partial_l * weights).sum(dim=2, keepdim=True).clamp_min(1e-30)
        out_f32 = (partial_acc * weights.unsqueeze(-1)).sum(dim=2) / denom
        return out_f32.to(q.dtype)

    out = torch.empty((batch, num_q_heads, head_dim), dtype=q.dtype, device=q.device)
    grid = (batch, num_kv_heads)
    _msa_paged_decode_kernel[grid](
        q_c,
        k_pool_layer,
        v_pool_layer,
        pool_ids,
        base_pos,
        seq_lens_t,
        out,
        max_entries,
        q_c.stride(0),
        q_c.stride(1),
        q_c.stride(2),
        k_pool_layer.stride(0),
        k_pool_layer.stride(1),
        k_pool_layer.stride(2),
        k_pool_layer.stride(3),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        GROUP=group,
        HEAD_DIM=head_dim,
        POOL_BLOCK_SIZE=pool_block_size,
        SCALE=scale,
    )
    return out


def msa_paged_decode(
    q: torch.Tensor,
    k_pool_layer: torch.Tensor,
    v_pool_layer: torch.Tensor,
    block_tables: list[torch.Tensor],
    seq_lens: list[int],
    selected_blocks: list[torch.Tensor],
    *,
    index_block_size: int,
    scale: float | None = None,
) -> torch.Tensor:
    """Dispatcher: Triton on CUDA, pure PyTorch otherwise."""
    if supports_msa_kernel(q.device):
        return msa_paged_decode_triton(
            q,
            k_pool_layer,
            v_pool_layer,
            block_tables,
            seq_lens,
            selected_blocks,
            index_block_size=index_block_size,
            scale=scale,
        )
    return msa_paged_decode_torch(
        q,
        k_pool_layer,
        v_pool_layer,
        block_tables,
        seq_lens,
        selected_blocks,
        index_block_size=index_block_size,
        scale=scale,
    )


if _TRITON_AVAILABLE:

    @triton.jit  # type: ignore[untyped-decorator]
    def _msa_paged_prefill_kernel(  # type: ignore[no-untyped-def]
        Q_ptr,
        K_pool_ptr,
        V_pool_ptr,
        block_table_ptr,
        sel_blocks_ptr,
        Out_ptr,
        q_offset,
        k_len,
        topk_blocks,
        ratio,
        num_table_blocks,
        stride_q_t,
        stride_q_h,
        stride_q_d,
        stride_kv_blk,
        stride_kv_pos,
        stride_kv_h,
        stride_kv_d,
        stride_sel_h,
        stride_sel_q,
        stride_sel_k,
        stride_o_t,
        stride_o_h,
        stride_o_d,
        SCALE,
        GROUP: tl.constexpr,
        GROUP_PAD: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        POOL_BLOCK_SIZE: tl.constexpr,
    ) -> None:
        """One program per `(q_pos, kv_head)` reading only selected index blocks."""
        q_pos = tl.program_id(0).to(tl.int64)
        kv_h = tl.program_id(1).to(tl.int64)
        q_abs = q_offset + q_pos

        offs_g = tl.arange(0, GROUP_PAD)
        g_mask = offs_g < GROUP
        offs_d = tl.arange(0, HEAD_DIM)
        offs_p = tl.arange(0, POOL_BLOCK_SIZE)
        q_heads = kv_h * GROUP + offs_g

        q_tile = tl.load(
            Q_ptr
            + q_pos * stride_q_t
            + q_heads[:, None] * stride_q_h
            + offs_d[None, :] * stride_q_d,
            mask=g_mask[:, None],
            other=0.0,
        )

        m_i = tl.full((GROUP_PAD,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((GROUP_PAD,), dtype=tl.float32)
        acc = tl.zeros((GROUP_PAD, HEAD_DIM), dtype=tl.float32)

        for bi in range(0, topk_blocks):
            idx_blk = tl.load(
                sel_blocks_ptr + kv_h * stride_sel_h + q_pos * stride_sel_q + bi * stride_sel_k
            ).to(tl.int64)
            if idx_blk >= 0:
                for sub in range(0, ratio):
                    logical = idx_blk * ratio + sub
                    base_pos = logical * POOL_BLOCK_SIZE
                    if base_pos <= q_abs and base_pos < k_len and logical < num_table_blocks:
                        phys_blk = tl.load(block_table_ptr + logical).to(tl.int64)
                        k_pos = base_pos + offs_p
                        valid = (k_pos <= q_abs) & (k_pos < k_len)
                        kv_base = (
                            phys_blk * stride_kv_blk
                            + offs_p[:, None] * stride_kv_pos
                            + kv_h * stride_kv_h
                        )
                        k_tile = tl.load(
                            K_pool_ptr + kv_base + offs_d[None, :] * stride_kv_d,
                            mask=valid[:, None],
                            other=0.0,
                        )
                        v_tile = tl.load(
                            V_pool_ptr + kv_base + offs_d[None, :] * stride_kv_d,
                            mask=valid[:, None],
                            other=0.0,
                        )
                        s = tl.dot(q_tile, tl.trans(k_tile)) * SCALE
                        s = tl.where(valid[None, :], s, -float("inf"))
                        m_ij = tl.max(s, axis=1)
                        m_new = tl.maximum(m_i, m_ij)
                        valid_row = m_new > -1e30
                        alpha = tl.where(valid_row, tl.exp(m_i - m_new), 0.0)
                        p = tl.where(valid_row[:, None], tl.exp(s - m_new[:, None]), 0.0)
                        l_i = l_i * alpha + tl.sum(p, axis=1)
                        acc = acc * alpha[:, None] + tl.dot(p.to(q_tile.dtype), v_tile)
                        m_i = m_new

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        tl.store(
            Out_ptr
            + q_pos * stride_o_t
            + q_heads[:, None] * stride_o_h
            + offs_d[None, :] * stride_o_d,
            (acc * inv_l[:, None]).to(Out_ptr.dtype.element_ty),
            mask=g_mask[:, None],
        )


def msa_paged_prefill_triton(
    q_packed: torch.Tensor,
    k_pool_layer: torch.Tensor,
    v_pool_layer: torch.Tensor,
    block_tables: list[torch.Tensor],
    cu_seqlens_q: list[int],
    selections: list[tuple[torch.Tensor, int]],
    *,
    index_block_size: int,
    scale: float | None = None,
) -> torch.Tensor:
    """Block-sparse Triton paged prefill reading only indexer-selected blocks."""
    require_cuda_device(q_packed.device, "MSA paged prefill")
    _, num_q_heads, head_dim = q_packed.shape
    _, pool_block_size, num_kv_heads, _ = k_pool_layer.shape
    if index_block_size % pool_block_size != 0:
        raise ValueError(
            f"index_block_size={index_block_size} must be a multiple of "
            f"pool_block_size={pool_block_size}"
        )
    group = num_q_heads // num_kv_heads
    group_pad = 16
    while group_pad < group:
        group_pad <<= 1
    ratio = index_block_size // pool_block_size
    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)

    out = torch.empty_like(q_packed)
    for r, (sel_r, k_len_r) in enumerate(selections):
        q_s, q_e = cu_seqlens_q[r], cu_seqlens_q[r + 1]
        q_len_r = q_e - q_s
        if q_len_r == 0:
            continue
        q_r = q_packed[q_s:q_e].contiguous()
        out_r = torch.empty_like(q_r)
        # Sort selected block ids ascending so accumulation order matches the oracle.
        sel_sorted = (
            sel_r.to(device=q_packed.device, dtype=torch.int32).sort(dim=-1).values.contiguous()
        )
        bt_r = block_tables[r].to(device=q_packed.device, dtype=torch.int32).contiguous()
        topk_blocks = sel_sorted.shape[2]
        q_offset = k_len_r - q_len_r

        _msa_paged_prefill_kernel[(q_len_r, num_kv_heads)](
            q_r,
            k_pool_layer,
            v_pool_layer,
            bt_r,
            sel_sorted,
            out_r,
            q_offset,
            k_len_r,
            topk_blocks,
            ratio,
            bt_r.numel(),
            q_r.stride(0),
            q_r.stride(1),
            q_r.stride(2),
            k_pool_layer.stride(0),
            k_pool_layer.stride(1),
            k_pool_layer.stride(2),
            k_pool_layer.stride(3),
            sel_sorted.stride(0),
            sel_sorted.stride(1),
            sel_sorted.stride(2),
            out_r.stride(0),
            out_r.stride(1),
            out_r.stride(2),
            scale,
            GROUP=group,
            GROUP_PAD=group_pad,
            HEAD_DIM=head_dim,
            POOL_BLOCK_SIZE=pool_block_size,
        )
        out[q_s:q_e] = out_r
    return out
