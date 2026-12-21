#!/usr/bin/env python
"""End-to-end TorchTPU parity and benchmark suite for broad model coverage.

Validates all four pillars on real Google Cloud TPU hardware with `torch_tpu`
and `torch.compile(backend="tpu")`:
1. Sliding-window + heterogeneous KV (`unsloth/gemma-3-1b-it` real checkpoint +
   Gemma-4 heterogeneous `head_dim=256/512` shape) via `tpu_pallas` and
   `TpuCompiledDecode`.
2. Static-shape TPU MoE (`MixtralForCausalLM` gather and dense einsum branches).
3. Absorbed Pallas MLA + static TPU MoE (DeepSeek-V2-Lite layer geometry:
   `kv_lora_rank=512`, `qk_nope=128`, `qk_rope=64`, `v=128`, `16` heads).
4. `TpuCompiledStateDecode` for `USES_STATE_CACHE = True` hybrid models
   (`Qwen35ForConditionalGeneration`, `NemotronHForCausalLM`,
   `DeepseekV4ForCausalLM`, and `KimiLinearForCausalLM`).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import torch

from mini_infer.cache.block_pool import BlockPool
from mini_infer.cache.paged_kv_cache import PagedKVCache
from mini_infer.device import synchronize_device, tpu_is_available
from mini_infer.engine.device_tokens import DeviceTokens
from mini_infer.engine.model_runner import ModelRunner
from mini_infer.engine.tpu_compiled_decode import TpuCompiledDecode
from mini_infer.engine.tpu_compiled_state_decode import (
    TpuCompiledStateDecode,
    supports_tpu_compiled_state_decode,
)


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(
        torch.nn.functional.cosine_similarity(
            a.detach().float().cpu().flatten(),
            b.detach().float().cpu().flatten(),
            dim=0,
        ).item()
    )


def _bench_paged_model(
    label: str,
    model: Any,
    *,
    prompt_ids: list[int],
    batch_sizes: list[int],
    block_size: int = 64,
    num_blocks: int = 256,
    warmup: int = 4,
    measure: int = 24,
) -> bool:
    """Parity + throughput benchmark for any `PagedKVCache` model on TPU."""
    print(f"\n=== [PAGED] {label} ===", flush=True)
    device = torch.device("tpu")
    dims = model.kv_cache_dims
    dtype = torch.bfloat16

    pool_eager = BlockPool(
        num_blocks=64,
        block_size=block_size,
        num_layers=dims.num_layers,
        num_kv_heads=dims.num_kv_heads,
        head_dim=dims.head_dim,
        dtype=dtype,
        device=device,
        attention_backend="torch",
        kv_layout="nhd",
        layer_attention=model.per_layer_attention(),
        layer_kv_shape=model.per_layer_kv_shape(),
        layer_streams=model.per_layer_streams(),
    )
    pool_tpu = BlockPool(
        num_blocks=num_blocks,
        block_size=block_size,
        num_layers=dims.num_layers,
        num_kv_heads=dims.num_kv_heads,
        head_dim=dims.head_dim,
        dtype=dtype,
        device=device,
        attention_backend="tpu_pallas",
        kv_layout="heads_first",
        layer_attention=model.per_layer_attention(),
        layer_kv_shape=model.per_layer_kv_shape(),
        layer_streams=model.per_layer_streams(),
    )

    # Eager reference decode on TPU with materialized SDPA.
    c_eager = PagedKVCache(pool_eager)
    c_eager.add_request_slot()
    p_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    p_pos = torch.arange(len(prompt_ids), dtype=torch.long, device=device).unsqueeze(0)
    cu_p = torch.tensor([0, len(prompt_ids)], dtype=torch.int32, device=device)
    with torch.inference_mode():
        lg0_e = model(input_ids=p_t, position_ids=p_pos, past_key_values=c_eager, cu_seqlens_q=cu_p)
    tok = int(torch.argmax(lg0_e[0, -1]).item())
    eager_logits: list[torch.Tensor] = []
    t_e0 = time.perf_counter()
    for step in range(6):
        with torch.inference_mode():
            lg = model(
                input_ids=torch.tensor([[tok]], dtype=torch.long, device=device),
                position_ids=torch.tensor(
                    [[len(prompt_ids) + step]], dtype=torch.long, device=device
                ),
                past_key_values=c_eager,
                cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32, device=device),
            )
        eager_logits.append(lg[0, -1].detach().float().cpu())
        tok = int(torch.argmax(lg[0, -1]).item())
    synchronize_device(device)
    eager_ms = (time.perf_counter() - t_e0) * 1e3 / 6.0
    c_eager.free()

    # Compiled TPU decode.
    batch_buckets = tuple(sorted(set(batch_sizes) | {1}))
    tpu_decode = TpuCompiledDecode(
        model,
        pool_tpu,
        device=device,
        batch_buckets=batch_buckets,
        page_buckets=(4, 16),
    )

    c_tpu = PagedKVCache(pool_tpu)
    c_tpu.add_request_slot()
    with torch.inference_mode():
        lg0_t = model(input_ids=p_t, position_ids=p_pos, past_key_values=c_tpu, cu_seqlens_q=cu_p)
    tok_t = int(torch.argmax(lg0_t[0, -1]).item())
    comp_logits: list[torch.Tensor] = []
    comp_tokens: list[int] = [tok_t]
    for step in range(6):
        lg = tpu_decode.replay(c_tpu, [tok_t], [len(prompt_ids) + step])
        comp_logits.append(lg[0, -1].detach().float().cpu())
        tok_t = int(torch.argmax(lg[0, -1]).item())
        comp_tokens.append(tok_t)
    c_tpu.free()

    # Verify async DeviceTokens matches sync compile.
    c_async = PagedKVCache(pool_tpu)
    c_async.add_request_slot()
    with torch.inference_mode():
        lg0_a = model(input_ids=p_t, position_ids=p_pos, past_key_values=c_async, cu_seqlens_q=cu_p)
    dev_tok = DeviceTokens(lg0_a[0, -1].argmax().reshape(1), (0,))
    recorded: list[torch.Tensor] = [dev_tok.source]
    for step in range(6):
        lg = tpu_decode.replay(c_async, dev_tok, [len(prompt_ids) + step])
        dev_tok = DeviceTokens(lg[0].argmax(dim=-1), (0,))
        recorded.append(dev_tok.source)
    synchronize_device(device)
    async_tokens = [int(t.item()) for t in recorded]
    c_async.free()

    cos0 = _cosine(comp_logits[0], eager_logits[0])
    cos5 = _cosine(comp_logits[5], eager_logits[5])
    async_ok = async_tokens == comp_tokens
    print(
        f"  [PARITY] eager={eager_ms:.2f} ms/tok  step0_cos={cos0:.7f}  "
        f"step5_cos={cos5:.7f}  async_matches_sync={async_ok}",
        flush=True,
    )
    ok = cos0 > 0.99 and cos5 > 0.99 and async_ok

    # Batched async decode benchmark.
    for bsz in batch_sizes:
        cache = PagedKVCache(pool_tpu)
        for _ in range(bsz):
            cache.add_request_slot()
        packed_p = torch.tensor([prompt_ids * bsz], dtype=torch.long, device=device)
        pos_p = torch.tensor([list(range(len(prompt_ids))) * bsz], dtype=torch.long, device=device)
        cu_b = torch.tensor(
            [i * len(prompt_ids) for i in range(bsz + 1)], dtype=torch.int32, device=device
        )
        with torch.inference_mode():
            plg = model(
                input_ids=packed_p, position_ids=pos_p, past_key_values=cache, cu_seqlens_q=cu_b
            )
        last_idx = [i * len(prompt_ids) - 1 for i in range(1, bsz + 1)]
        rows = tuple(range(bsz))
        dtok = DeviceTokens(plg[0, last_idx].argmax(dim=-1), rows)
        for _ in range(warmup):
            lg = tpu_decode.replay(cache, dtok, cache.seq_lens_list())
            dtok = DeviceTokens(lg[0].argmax(dim=-1), rows)
        synchronize_device(device)
        t0 = time.perf_counter()
        for _ in range(measure):
            lg = tpu_decode.replay(cache, dtok, cache.seq_lens_list())
            dtok = DeviceTokens(lg[0].argmax(dim=-1), rows)
        synchronize_device(device)
        dt_ms = (time.perf_counter() - t0) * 1e3
        ms_step = dt_ms / measure
        tps = (bsz * measure) / (dt_ms / 1e3)
        cache.free()
        print(
            f"  [COMPILED ASYNC b={bsz:2d}] step={ms_step:.2f} ms/step  throughput={tps:.1f} tok/s",
            flush=True,
        )
    return ok


def _bench_state_model(
    label: str,
    model: Any,
    *,
    batch_sizes: list[int],
    max_seq_len: int = 256,
    warmup: int = 4,
    measure: int = 24,
) -> bool:
    """Parity + throughput benchmark for any `USES_STATE_CACHE = True` model on TPU."""
    print(f"\n=== [STATE CACHE] {label} ===", flush=True)
    device = torch.device("tpu")
    dtype = torch.bfloat16
    assert supports_tpu_compiled_state_decode(model, device), (
        f"{type(model).__name__} rejected by supports_tpu_compiled_state_decode"
    )

    # Parity check at batch=2 with ragged positions.
    cache_e = model.build_state_cache(
        max_seq_len=max_seq_len, batch_size=2, device=device, dtype=dtype
    )
    cache_c = model.build_state_cache(
        max_seq_len=max_seq_len, batch_size=2, device=device, dtype=dtype
    )
    prompts = [[1, 2, 3, 4], [5, 6, 7, 8, 9, 10]]
    for row, p_ids in enumerate(prompts):
        for cache in (cache_e, cache_c):
            tmp = model.build_state_cache(
                max_seq_len=max_seq_len, batch_size=1, device=device, dtype=dtype
            )
            with torch.inference_mode():
                model.forward_prefill_with_cache(
                    torch.tensor([p_ids], dtype=torch.long, device=device), state_cache=tmp
                )
            cache.copy_row_from(tmp, src_row=0, dst_row=row)

    pos = torch.tensor([len(p) for p in prompts], dtype=torch.long)
    tok = torch.tensor([[11], [13]], dtype=torch.long)

    # Warmup eager + measure eager latency.
    eager_logits: list[torch.Tensor] = []
    t_e0 = time.perf_counter()
    for step in range(6):
        with torch.inference_mode():
            lg_e = model.forward_decode_with_cache_ragged(
                tok.to(device), positions=(pos + step).to(device), state_cache=cache_e
            )
        eager_logits.append(lg_e[:, -1].detach().float().cpu())
        tok_next = torch.argmax(lg_e[:, -1], dim=-1).cpu().unsqueeze(1)
        if step == 0:
            first_tok_seq = [tok.clone()]
        tok = tok_next
        first_tok_seq.append(tok.clone())
    synchronize_device(device)
    eager_ms = (time.perf_counter() - t_e0) * 1e3 / 6.0

    # Compiled TpuCompiledStateDecode parity.
    runner = TpuCompiledStateDecode(model, cache_c, batch_size=2, device=device)
    comp_logits: list[torch.Tensor] = []
    for step in range(6):
        lg_c = runner.replay(first_tok_seq[step], pos + step)
        comp_logits.append(lg_c[:, -1].detach().float().cpu())
    synchronize_device(device)

    cos0 = _cosine(comp_logits[0], eager_logits[0])
    cos5 = _cosine(comp_logits[5], eager_logits[5])
    print(
        f"  [PARITY b=2] eager={eager_ms:.2f} ms/step  step0_cos={cos0:.7f}  step5_cos={cos5:.7f}",
        flush=True,
    )
    ok = cos0 > 0.99 and cos5 > 0.99

    # Throughput sweep with DeviceTokens async sampling.
    for bsz in batch_sizes:
        cache = model.build_state_cache(
            max_seq_len=max_seq_len, batch_size=bsz, device=device, dtype=dtype
        )
        tpu_runner = TpuCompiledStateDecode(model, cache, batch_size=bsz, device=device)
        rows = tuple(range(bsz))
        dev_tok = DeviceTokens(torch.ones(bsz, dtype=torch.long, device=device), rows)
        base_pos = torch.full((bsz,), 16, dtype=torch.long)
        for step in range(warmup):
            lg = tpu_runner.replay(dev_tok, base_pos + step)
            dev_tok = DeviceTokens(lg[:, -1].argmax(dim=-1), rows)
        synchronize_device(device)
        t0 = time.perf_counter()
        for step in range(measure):
            lg = tpu_runner.replay(dev_tok, base_pos + warmup + step)
            dev_tok = DeviceTokens(lg[:, -1].argmax(dim=-1), rows)
        synchronize_device(device)
        dt_ms = (time.perf_counter() - t0) * 1e3
        ms_step = dt_ms / measure
        tps = (bsz * measure) / (dt_ms / 1e3)
        print(
            f"  [STATE COMPILED ASYNC b={bsz:2d}] step={ms_step:.2f} ms/step  "
            f"throughput={tps:.1f} tok/s",
            flush=True,
        )
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description="TorchTPU broad model coverage parity + bench")
    parser.add_argument("--profile-dir", type=Path, default=None)
    parser.add_argument("--gemma3-model", default="unsloth/gemma-3-1b-it")
    parser.add_argument("--skip-gemma3-real", action="store_true")
    args = parser.parse_args()
    del args.profile_dir

    if not tpu_is_available():
        print("ERROR: No TPU device detected by TorchTPU.", file=sys.stderr)
        return 1

    torch._dynamo.config.allow_unspec_int_on_nn_module = True
    torch._dynamo.config.recompile_limit = 64

    all_ok = True
    device = torch.device("tpu")

    # 1a. Real ungated Gemma 3 1B-it checkpoint (sliding window 512 + full attention).
    if not args.skip_gemma3_real:
        print(f"\n=== [REAL CHECKPOINT] {args.gemma3_model} (Gemma3 SWA + full) ===", flush=True)
        runner = ModelRunner.from_pretrained(
            args.gemma3_model,
            device="tpu",
            attention_backend="tpu_pallas",
            block_size=64,
            num_blocks=256,
        )
        p_ids = runner.tokenizer.encode("The capital of France is")
        # Eager reference.
        e_cache, e_lg0 = runner.prefill(p_ids)
        e_tok = int(torch.argmax(e_lg0).item())
        e_logits: list[torch.Tensor] = []
        e_toks = [e_tok]
        t_e0 = time.perf_counter()
        for _ in range(8):
            e_cache, e_lg = runner.decode(e_cache, e_tok)
            e_logits.append(e_lg.detach().float().cpu())
            e_tok = int(torch.argmax(e_lg).item())
            e_toks.append(e_tok)
        synchronize_device(device)
        e_ms = (time.perf_counter() - t_e0) * 1e3 / 8.0
        e_cache.free()
        print(
            f"  [EAGER] {e_ms:.2f} ms/tok  output={runner.tokenizer.decode(e_toks)!r}",
            flush=True,
        )

        runner.enable_tpu_compiled_decode(batch_buckets=(1, 8, 16, 32), page_buckets=(4, 16))
        c_cache, c_lg0 = runner.prefill(p_ids)
        c_tok = int(torch.argmax(c_lg0).item())
        c_logits: list[torch.Tensor] = []
        c_toks = [c_tok]
        for _ in range(8):
            c_cache, c_lg = runner.decode(c_cache, c_tok)
            c_logits.append(c_lg.detach().float().cpu())
            c_tok = int(torch.argmax(c_lg).item())
            c_toks.append(c_tok)
        c_cache.free()
        cos0 = _cosine(c_logits[0], e_logits[0])
        cos5 = _cosine(c_logits[5], e_logits[5])
        print(
            f"  [COMPILED PARITY] step0_cos={cos0:.7f}  step5_cos={cos5:.7f}  "
            f"greedy_identical={c_toks == e_toks}",
            flush=True,
        )
        all_ok &= cos0 > 0.99 and cos5 > 0.99

        for bsz in (1, 8, 16, 32):
            cache = PagedKVCache(runner.block_pool)
            for _ in range(bsz):
                cache.add_request_slot()
            cu_q = [i * len(p_ids) for i in range(bsz + 1)]
            plg = runner.forward_step_packed(
                cache, p_ids * bsz, cu_q, [0] * bsz, last_rows_only=True
            )
            dec_cu = list(range(bsz + 1))
            rows = tuple(range(bsz))
            dtok = DeviceTokens(plg[0].argmax(dim=-1), rows)
            for _ in range(4):
                lg = runner.forward_step_packed(
                    cache, dtok, dec_cu, cache.seq_lens_list(), last_rows_only=True
                )
                dtok = DeviceTokens(lg[0].argmax(dim=-1), rows)
            synchronize_device(device)
            t0 = time.perf_counter()
            for _ in range(32):
                lg = runner.forward_step_packed(
                    cache, dtok, dec_cu, cache.seq_lens_list(), last_rows_only=True
                )
                dtok = DeviceTokens(lg[0].argmax(dim=-1), rows)
            synchronize_device(device)
            dt_ms = (time.perf_counter() - t0) * 1e3
            cache.free()
            print(
                f"  [GEMMA3-1B ASYNC b={bsz:2d}] step={dt_ms / 32:.2f} ms/step  "
                f"throughput={(bsz * 32) / (dt_ms / 1e3):.1f} tok/s",
                flush=True,
            )
        del runner

    # 1b. Gemma 4 heterogeneous (head_dim=256 SWA + head_dim=512 full + k_eq_v).
    from mini_infer.models.gemma.gemma4 import Gemma4Config, Gemma4ForCausalLM

    torch.manual_seed(1)
    g4_cfg = Gemma4Config(
        vocab_size=2048,
        hidden_size=512,
        intermediate_size=1024,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=256,
        num_global_key_value_heads=2,
        global_head_dim=512,
        attention_k_eq_v=True,
        layer_types=[
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ],
        sliding_window=32,
        rms_norm_eps=1e-6,
        rope_theta_local=10000.0,
        rope_theta_global=1000000.0,
        rope_partial_rotary_factor_global=0.25,
        final_logit_softcapping=30.0,
        tie_word_embeddings=True,
    )
    g4 = Gemma4ForCausalLM(g4_cfg).to(device=device, dtype=torch.bfloat16).eval()
    all_ok &= _bench_paged_model(
        "Gemma4 heterogeneous (hd=256 SWA + hd=512 full)",
        g4,
        prompt_ids=list(range(1, 41)),
        batch_sizes=[1, 8, 32],
    )
    del g4

    # 2. Mixtral MoE (8 experts, top-2: tests gather branch at b=1 and einsum branch at b=16/32).
    from mini_infer.models.mistral.mixtral import MixtralConfig, MixtralForCausalLM

    torch.manual_seed(2)
    mix_cfg = MixtralConfig(
        vocab_size=2048,
        hidden_size=512,
        intermediate_size=1024,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=64,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        num_local_experts=8,
        num_experts_per_tok=2,
        tie_word_embeddings=True,
    )
    mix = MixtralForCausalLM(mix_cfg).to(device=device, dtype=torch.bfloat16).eval()
    all_ok &= _bench_paged_model(
        "Mixtral MoE (8 experts, top-2, static TPU MoE)",
        mix,
        prompt_ids=list(range(1, 17)),
        batch_sizes=[1, 8, 32],
    )
    del mix

    # 3. DeepSeek-V2-Lite layer geometry (absorbed Pallas MLA + static TPU MoE).
    from mini_infer.models.deepseek_v2.deepseek_v2 import (
        DeepseekV2Config,
        DeepseekV2ForCausalLM,
    )

    torch.manual_seed(3)
    ds2_cfg = DeepseekV2Config(
        vocab_size=2048,
        hidden_size=1024,
        intermediate_size=2048,
        moe_intermediate_size=512,
        num_hidden_layers=4,
        num_attention_heads=16,
        kv_lora_rank=512,
        q_lora_rank=None,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        n_routed_experts=16,
        n_shared_experts=2,
        num_experts_per_tok=4,
        first_k_dense_replace=1,
        norm_topk_prob=False,
        routed_scaling_factor=1.0,
        attention_bias=False,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        tie_word_embeddings=True,
    )
    ds2 = DeepseekV2ForCausalLM(ds2_cfg).to(device=device, dtype=torch.bfloat16).eval()
    all_ok &= _bench_paged_model(
        "DeepSeek-V2 MLA (kv_lora=512, 16 heads, 16 experts)",
        ds2,
        prompt_ids=list(range(1, 33)),
        batch_sizes=[1, 8, 32],
    )
    del ds2

    # 4a. Qwen3.5 StateCache hybrid (GDN linear attention + full attention).
    from mini_infer.models.qwen.qwen3_5 import Qwen35Config, Qwen35ForConditionalGeneration

    torch.manual_seed(4)
    q35_cfg = Qwen35Config(
        vocab_size=2048,
        hidden_size=512,
        intermediate_size=1024,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=64,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        linear_num_key_heads=4,
        linear_num_value_heads=8,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_conv_kernel_dim=4,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        partial_rotary_factor=0.25,
        tie_word_embeddings=True,
        max_position_embeddings=512,
    )
    q35 = Qwen35ForConditionalGeneration(q35_cfg).to(device=device, dtype=torch.bfloat16).eval()
    all_ok &= _bench_state_model("Qwen3.5 hybrid (GDN + full attn)", q35, batch_sizes=[1, 8, 32])
    del q35

    # 4b. Nemotron-H StateCache hybrid (Mamba2 + static TPU MoE + attention).
    from mini_infer.models.nemotron_h.nemotron_h import NemotronHConfig, NemotronHForCausalLM

    torch.manual_seed(5)
    nh_cfg = NemotronHConfig(
        vocab_size=2048,
        hidden_size=512,
        layer_types=("mamba", "moe", "mamba", "attention"),
        norm_eps=1e-5,
        tie_word_embeddings=True,
        max_position_embeddings=512,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=64,
        attention_bias=False,
        mamba_num_heads=8,
        mamba_head_dim=64,
        ssm_state_size=64,
        n_groups=4,
        conv_kernel=4,
        use_conv_bias=True,
        use_bias=False,
        chunk_size=16,
        time_step_limit=(0.0, float("inf")),
        intermediate_size=1024,
        mlp_bias=False,
        n_routed_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=512,
        moe_shared_expert_intermediate_size=512,
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
        moe_latent_size=None,
    )
    nh = NemotronHForCausalLM(nh_cfg).to(device=device, dtype=torch.bfloat16).eval()
    all_ok &= _bench_state_model(
        "Nemotron-H hybrid (Mamba2 + MoE + attn)", nh, batch_sizes=[1, 8, 32]
    )
    del nh

    # 4c. DeepSeek-V4 StateCache hybrid (SWA + HCA + CSA + static TPU MoE).
    from mini_infer.models.deepseek_v4.deepseek_v4 import (
        DeepseekV4Config,
        DeepseekV4ForCausalLM,
    )

    torch.manual_seed(6)
    v4_cfg = DeepseekV4Config(
        vocab_size=2048,
        hidden_size=512,
        intermediate_size=1024,
        num_hidden_layers=4,
        num_attention_heads=8,
        q_lora_rank=128,
        kv_head_dim=64,
        rope_head_dim=32,
        o_num_groups=2,
        o_lora_rank=128,
        window_size=32,
        compress_ratios=(0, 4, 8, 4),
        index_num_heads=4,
        index_head_dim=64,
        index_top_k=8,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        tie_word_embeddings=True,
        use_moe_ffn=True,
        moe_intermediate_size=512,
        num_routed_experts=8,
        num_activated_experts=2,
        num_hash_routed_layers=1,
        n_shared_experts=1,
    )
    v4 = DeepseekV4ForCausalLM(v4_cfg).to(device=device, dtype=torch.bfloat16).eval()
    all_ok &= _bench_state_model(
        "DeepSeek-V4 hybrid (SWA + HCA + CSA + MoE)", v4, batch_sizes=[1, 8, 32]
    )
    del v4

    # 4d. Kimi Linear StateCache hybrid (KDA + static MLA + static TPU MoE).
    from mini_infer.models.kimi_linear.kimi_linear import (
        KimiLinearConfig,
        KimiLinearForCausalLM,
    )

    torch.manual_seed(7)
    kl_cfg = KimiLinearConfig(
        vocab_size=2048,
        hidden_size=512,
        num_hidden_layers=4,
        num_attention_heads=8,
        kv_lora_rank=128,
        qk_nope_head_dim=64,
        qk_rope_head_dim=32,
        v_head_dim=64,
        kda_num_heads=8,
        kda_head_dim=64,
        kda_conv_kernel_size=4,
        kda_layers=(1, 2, 3),
        full_attn_layers=(4,),
        intermediate_size=1024,
        moe_intermediate_size=512,
        num_experts=8,
        num_experts_per_token=2,
        num_shared_experts=1,
        routed_scaling_factor=1.0,
        moe_renormalize=True,
        moe_router_activation_func="sigmoid",
        num_expert_group=1,
        topk_group=1,
        first_k_dense_replace=1,
        moe_layer_freq=1,
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
    )
    kl = KimiLinearForCausalLM(kl_cfg).to(device=device, dtype=torch.bfloat16).eval()
    all_ok &= _bench_state_model("Kimi Linear hybrid (KDA + MLA + MoE)", kl, batch_sizes=[1, 8, 32])
    del kl

    # 4e. Mistral 5 (NemoChonk) StateCache hybrid (GDP + Sparse MQA + Shortcut Latent MoE).
    from mini_infer.models.mistral.mistral_large5 import (
        MistralLarge5Config,
        MistralLarge5ForCausalLM,
    )

    torch.manual_seed(8)
    ml5_cfg = MistralLarge5Config(
        vocab_size=2048,
        hidden_size=512,
        intermediate_size=1024,
        hybrid_layer_pattern="M-M*EM",
        num_attention_heads=8,
        num_key_value_heads=1,
        head_dim=64,
        linear_num_key_heads=8,
        linear_num_value_heads=8,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_conv_kernel_dim=4,
        linear_num_householder=3,
        linear_decay_lower_bound=-20.0,
        n_routed_experts=16,
        num_experts_per_tok=4,
        moe_intermediate_size=512,
        moe_latent_size=256,
        n_shared_experts=1,
        routed_scaling_factor=3.16,
        router_bias_space="score",
        index_topk=32,
        index_n_heads=4,
        index_head_dim=64,
        num_residual_streams=3,
        wide_residual_max_forget=0.1,
        tie_word_embeddings=True,
    )
    ml5 = MistralLarge5ForCausalLM(ml5_cfg).to(device=device, dtype=torch.bfloat16).eval()
    all_ok &= _bench_state_model(
        "Mistral 5 NemoChonk hybrid (GDP-3 + DSA MQA + Shortcut Latent MoE)",
        ml5,
        batch_sizes=[1, 8, 32],
    )
    del ml5

    print("\nALL PASS" if all_ok else "\nSOME FAILED", flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
