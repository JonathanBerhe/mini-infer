#!/usr/bin/env python
"""End-to-end TorchTPU parity and throughput suite for Mistral 5 (NemoChonk).

Tests `MistralLarge5ForCausalLM` on Google Cloud TPU with `torch_tpu` and
`TpuCompiledStateDecode`:

1. Compact NemoChonk Nano geometry (`router_bias_space="score"`, no decay
   clamp, `residual_in_fp32=False`) with sparse DSA active (`max_seq_len >
   index_topk`).
2. Compact NemoChonk Flash geometry (`router_bias_space="logit"`,
   `linear_decay_lower_bound=-20.0`, `residual_in_fp32=True`, shared DSA
   indexer layers `"F"` and `"S"`).
3. Real Nano layer dimensions (`hidden_size=3072`, `n_heads=16`,
   `head_dim=256`, `gdp` 24 heads with `qk=128`, `v=64`, `num_householder=3`,
   `moe_latent=768`, `moe_intermediate=4096`) across 4 representative blocks
   (`M-M*EM`) to measure steady-state compiled TPU decode speed.
"""

from __future__ import annotations

import argparse
import importlib
import sys
import time
from pathlib import Path
from typing import Any

import torch

from mini_infer.device import synchronize_device, tpu_is_available
from mini_infer.engine.device_tokens import DeviceTokens
from mini_infer.engine.tpu_compiled_state_decode import (
    TpuCompiledStateDecode,
    supports_tpu_compiled_state_decode,
)
from mini_infer.models.mistral.mistral_large5 import (
    MistralLarge5Config,
    MistralLarge5ForCausalLM,
)


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(
        torch.nn.functional.cosine_similarity(
            a.detach().float().cpu().flatten(),
            b.detach().float().cpu().flatten(),
            dim=0,
        ).item()
    )


def _capture_xprof_trace(
    tpu_runner: TpuCompiledStateDecode,
    dev_tok: DeviceTokens,
    start_pos: torch.Tensor,
    profile_dir: Path,
    device: torch.device,
) -> None:
    """Record a CPU + TPU XProf trace over 8 compiled Mistral 5 decode steps."""
    profile_dir.mkdir(parents=True, exist_ok=True)
    activities = [torch.profiler.ProfilerActivity.CPU]
    tpu_activity = getattr(torch.profiler.ProfilerActivity, "TPU", None)
    if tpu_activity is not None:
        activities.append(tpu_activity)

    experimental_config = None
    try:
        tpu_prof = importlib.import_module("torch.tpu.profiler")
        experimental_config = tpu_prof.TpuProfilerConfig(host_tracer_level=2, device_tracer_level=1)
    except Exception as exc:
        print(f"  [WARN] TpuProfilerConfig unavailable ({exc}). Profiling with defaults.")

    rows = dev_tok.rows
    tok = dev_tok
    with torch.profiler.profile(
        activities=activities,
        experimental_config=experimental_config,
        schedule=torch.profiler.schedule(wait=1, warmup=2, active=5, repeat=1),
        on_trace_ready=torch.profiler.tensorboard_trace_handler(str(profile_dir)),
    ) as prof:
        for step in range(8):
            lg = tpu_runner.replay(tok, start_pos + step)
            tok = DeviceTokens(lg[:, -1].argmax(dim=-1), rows)
            synchronize_device(device)
            prof.step()
    print(f"  Saved XProf trace to {profile_dir}", flush=True)


def _bench_ml5(
    label: str,
    model: Any,
    *,
    batch_sizes: list[int],
    max_seq_len: int = 256,
    warmup: int = 4,
    measure: int = 24,
    profile_dir: Path | None = None,
) -> bool:
    """Run eager vs compiled parity and batched async throughput on TPU."""
    print(f"\n=== [MISTRAL 5 TPU] {label} ===", flush=True)
    device = torch.device("tpu")
    dtype = torch.bfloat16
    assert supports_tpu_compiled_state_decode(model, device), (
        f"{type(model).__name__} rejected by supports_tpu_compiled_state_decode"
    )

    cache_e = model.build_state_cache(
        max_seq_len=max_seq_len, batch_size=2, device=device, dtype=dtype
    )
    cache_c = model.build_state_cache(
        max_seq_len=max_seq_len, batch_size=2, device=device, dtype=dtype
    )
    prompts = [[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12, 13, 14, 15, 16]]
    for row, p_ids in enumerate(prompts):
        for cache in (cache_e, cache_c):
            tmp = model.build_state_cache(
                max_seq_len=max_seq_len, batch_size=1, device=device, dtype=dtype
            )
            with torch.inference_mode():
                model.forward_prefill_with_cache(
                    torch.tensor([p_ids], dtype=torch.long, device=device),
                    state_cache=tmp,
                    last_token_only=True,
                )
            cache.copy_row_from(tmp, src_row=0, dst_row=row)

    pos = torch.tensor([len(p) for p in prompts], dtype=torch.long)
    tok = torch.tensor([[17], [19]], dtype=torch.long)

    eager_logits: list[torch.Tensor] = []
    step_inputs: list[torch.Tensor] = []
    t_e0 = time.perf_counter()
    for step in range(6):
        step_inputs.append(tok.clone())
        with torch.inference_mode():
            lg_e = model.forward_decode_with_cache_ragged(
                tok.to(device), positions=(pos + step).to(device), state_cache=cache_e
            )
        eager_logits.append(lg_e[:, -1].detach().float().cpu())
        tok = torch.argmax(lg_e[:, -1], dim=-1).cpu().unsqueeze(1)
    synchronize_device(device)
    eager_ms = (time.perf_counter() - t_e0) * 1e3 / 6.0

    runner = TpuCompiledStateDecode(model, cache_c, batch_size=2, device=device)
    comp_logits: list[torch.Tensor] = []
    for step in range(6):
        lg_c = runner.replay(step_inputs[step], pos + step)
        comp_logits.append(lg_c[:, -1].detach().float().cpu())
    synchronize_device(device)

    cos0 = _cosine(comp_logits[0], eager_logits[0])
    cos5 = _cosine(comp_logits[5], eager_logits[5])
    top1_ok = all(
        torch.equal(torch.argmax(c, dim=-1), torch.argmax(e, dim=-1))
        for c, e in zip(comp_logits, eager_logits, strict=True)
    )
    print(
        f"  [PARITY b=2] eager={eager_ms:.2f} ms/step  step0_cos={cos0:.7f}  "
        f"step5_cos={cos5:.7f}  top1_match={top1_ok}",
        flush=True,
    )
    ok = cos0 > 0.999 and cos5 > 0.999

    for bsz in batch_sizes:
        cache = model.build_state_cache(
            max_seq_len=max_seq_len, batch_size=bsz, device=device, dtype=dtype
        )
        tpu_runner = TpuCompiledStateDecode(model, cache, batch_size=bsz, device=device)
        rows = tuple(range(bsz))
        dev_tok = DeviceTokens(torch.ones(bsz, dtype=torch.long, device=device), rows)
        base_pos = torch.full((bsz,), 32, dtype=torch.long)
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
            f"  [COMPILED ASYNC b={bsz:2d}] step={ms_step:.2f} ms/step  throughput={tps:.1f} tok/s",
            flush=True,
        )
        if profile_dir is not None and bsz == batch_sizes[-1]:
            _capture_xprof_trace(
                tpu_runner,
                dev_tok,
                base_pos + warmup + measure,
                profile_dir,
                device,
            )
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description="TorchTPU parity and bench for Mistral 5")
    parser.add_argument("--profile-dir", type=Path, default=None)
    args = parser.parse_args()
    profile_dir: Path | None = args.profile_dir

    if not tpu_is_available():
        print("ERROR: No TPU device detected by TorchTPU.", file=sys.stderr)
        return 1

    torch._dynamo.config.allow_unspec_int_on_nn_module = True
    torch._dynamo.config.recompile_limit = 64

    device = torch.device("tpu")
    all_ok = True

    # 1. Compact NemoChonk Nano geometry with sparse DSA active (max_seq_len=256 > index_topk=32).
    torch.manual_seed(101)
    nano_compact = MistralLarge5Config(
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
        linear_decay_lower_bound=None,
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
        residual_in_fp32=False,
        unemb_logits_in_fp32=True,
        num_residual_streams=3,
        wide_residual_max_forget=0.1,
        tie_word_embeddings=True,
    )
    m_nano = MistralLarge5ForCausalLM(nano_compact).to(device=device, dtype=torch.bfloat16).eval()
    all_ok &= _bench_ml5(
        "Nano compact (4 blocks, score bias, sparse DSA topk=32)",
        m_nano,
        batch_sizes=[1, 8, 32],
        max_seq_len=256,
    )
    del m_nano

    # 2. Compact NemoChonk Flash geometry (logit bias, decay clamp -20, fp32 residual, shared DSA).
    torch.manual_seed(102)
    flash_compact = MistralLarge5Config(
        vocab_size=2048,
        hidden_size=512,
        intermediate_size=1024,
        hybrid_layer_pattern="M-*E*E",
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
        router_bias_space="logit",
        index_topk=32,
        index_n_heads=4,
        index_head_dim=64,
        index_topk_pattern=("D", "F", "S"),
        residual_in_fp32=True,
        unemb_logits_in_fp32=True,
        num_residual_streams=3,
        wide_residual_max_forget=0.1,
        tie_word_embeddings=True,
    )
    m_flash = MistralLarge5ForCausalLM(flash_compact).to(device=device, dtype=torch.bfloat16).eval()
    all_ok &= _bench_ml5(
        "Flash compact (3 blocks, logit bias, decay=-20, fp32 residual, shared DSA F+S)",
        m_flash,
        batch_sizes=[1, 8, 32],
        max_seq_len=256,
    )
    del m_flash

    # 3. Real NemoChonk Nano per-layer dimensions (4 blocks, 64 routed experts to fit 16 GB v5e).
    torch.manual_seed(103)
    nano_real_dim = MistralLarge5Config(
        vocab_size=4096,
        hidden_size=3072,
        intermediate_size=12288,
        hybrid_layer_pattern="M-M*EM",
        num_attention_heads=16,
        num_key_value_heads=1,
        head_dim=256,
        linear_num_key_heads=24,
        linear_num_value_heads=24,
        linear_key_head_dim=128,
        linear_value_head_dim=64,
        linear_conv_kernel_dim=4,
        linear_num_householder=3,
        linear_decay_lower_bound=None,
        n_routed_experts=64,
        num_experts_per_tok=10,
        moe_intermediate_size=4096,
        moe_latent_size=768,
        n_shared_experts=1,
        routed_scaling_factor=3.16,
        router_bias_space="score",
        index_topk=128,
        index_n_heads=4,
        index_head_dim=128,
        residual_in_fp32=False,
        unemb_logits_in_fp32=True,
        num_residual_streams=3,
        wide_residual_max_forget=0.1,
        tie_word_embeddings=False,
    )
    m_real = MistralLarge5ForCausalLM(nano_real_dim).to(device=device, dtype=torch.bfloat16).eval()
    all_ok &= _bench_ml5(
        "Nano real layer dims (dim=3072, hd=256, gdp 24x128x64x3, 64E top-10, latent=768)",
        m_real,
        batch_sizes=[1, 8, 32],
        max_seq_len=256,
        profile_dir=profile_dir,
    )
    del m_real

    print("\nALL PASS" if all_ok else "\nSOME FAILED", flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
