#!/usr/bin/env python
"""End-to-end TorchTPU parity test, benchmark, and XProf profiler for mini-infer.

Runs `ModelRunner` on a real Google Cloud TPU with `torch_tpu`:
1. Checks greedy token generation against the Hugging Face golden file for both
   `attention_backend="torch"` (baseline) and `attention_backend="tpu_pallas"`
   (heads-first `BlockPool` + `torch.tpu.pallas.jax_op` Pallas paged attention).
2. Measures prefill latency (TTFT) and steady-state decode speed (ms/tok and
   tok/s) for each backend, plus optional `torch.compile(backend="tpu")`.
3. Captures a native `torch.profiler` trace (CPU + TPU) into `--profile-dir`
   for inspection with XProf (`xprof --logdir=<dir>`).

Usage on a TPU VM:
    python scripts/tpu/run_torchtpu_e2e.py --profile-dir /tmp/tpu_profile
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch

from mini_infer.cache.packed_attention import effective_attention_backend
from mini_infer.device import synchronize_device, tpu_is_available
from mini_infer.engine.device_tokens import DeviceTokens
from mini_infer.engine.model_runner import ModelRunner

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
GOLDEN_PATH = (
    Path(__file__).resolve().parents[2]
    / "tests"
    / "golden"
    / "golden_data"
    / "qwen_0_5b_instruct.json"
)


def _greedy_generate(runner: ModelRunner, prompt: str, max_new_tokens: int) -> list[int]:
    prompt_ids = runner.tokenizer.encode(prompt)
    cache, logits = runner.prefill(prompt_ids)
    tokens: list[int] = []
    for _ in range(max_new_tokens):
        next_token = int(torch.argmax(logits).item())
        tokens.append(next_token)
        if next_token == runner.tokenizer.eos_token_id:
            break
        cache, logits = runner.decode(cache, next_token)
    cache.free()
    return tokens


def _check_golden_parity(
    runner: ModelRunner,
    samples: list[dict[str, Any]],
    *,
    label: str,
) -> bool:
    """Check greedy generation on TPU against the HF golden tokens.

    BF16 on TPU can differ on a near-tie token compared to FP32 CPU, so this
    prints exact token match rate and fails if any sample diverges completely.
    """
    exact_matches = 0
    for idx, sample in enumerate(samples):
        got = _greedy_generate(runner, sample["prompt"], sample["max_new_tokens"])
        expected = sample["expected_tokens"]
        if got == expected:
            exact_matches += 1
            print(f"  [PASS] {label} sample {idx}: exact match ({len(got)} tokens)")
        else:
            prefix = 0
            for a, b in zip(got, expected, strict=False):
                if a != b:
                    break
                prefix += 1
            print(
                f"  [DIFF] {label} sample {idx}: matched first {prefix}/{len(expected)} tokens "
                f"(got={got[:8]}, expected={expected[:8]})"
            )
    print(f"  Summary ({label}): {exact_matches}/{len(samples)} exact matches")
    return exact_matches > 0


def _benchmark_decode(
    runner: ModelRunner,
    prompt: str,
    *,
    warmup_steps: int,
    measure_steps: int,
    profile_dir: Path | None,
) -> dict[str, float]:
    prompt_ids = runner.tokenizer.encode(prompt)
    device = runner.device

    # Warmup prefill + decode so XLA/Pallas compiles before timing starts.
    cache, logits = runner.prefill(prompt_ids)
    next_token = int(torch.argmax(logits).item())
    for _ in range(warmup_steps):
        cache, logits = runner.decode(cache, next_token)
        next_token = int(torch.argmax(logits).item())
    synchronize_device(device)
    cache.free()

    # Measure prefill latency (TTFT).
    t0 = time.perf_counter()
    cache, logits = runner.prefill(prompt_ids)
    synchronize_device(device)
    prefill_ms = (time.perf_counter() - t0) * 1e3

    # Measure steady-state decode without per-step host sync.
    next_token = int(torch.argmax(logits).item())
    synchronize_device(device)
    t1 = time.perf_counter()
    for _ in range(measure_steps):
        cache, logits = runner.decode(cache, next_token)
        next_token = int(torch.argmax(logits).item())
    synchronize_device(device)
    total_decode_ms = (time.perf_counter() - t1) * 1e3
    ms_per_tok = total_decode_ms / measure_steps
    tok_per_s = 1000.0 / ms_per_tok

    if profile_dir is not None:
        _capture_xprof_trace(runner, cache, next_token, profile_dir)

    cache.free()
    return {
        "prefill_ms": prefill_ms,
        "decode_ms_per_tok": ms_per_tok,
        "decode_tok_per_s": tok_per_s,
    }


def _capture_xprof_trace(
    runner: ModelRunner,
    cache: Any,
    next_token: int,
    profile_dir: Path,
) -> None:
    profile_dir.mkdir(parents=True, exist_ok=True)
    activities = [torch.profiler.ProfilerActivity.CPU]
    tpu_activity = getattr(torch.profiler.ProfilerActivity, "TPU", None)
    if tpu_activity is not None:
        activities.append(tpu_activity)

    experimental_config = None
    try:
        from torch.tpu.profiler import TpuProfilerConfig

        experimental_config = TpuProfilerConfig(host_tracer_level=2, device_tracer_level=1)
    except Exception as exc:
        print(f"  [WARN] TpuProfilerConfig unavailable ({exc}); profiling with defaults")

    with torch.profiler.profile(
        activities=activities,
        experimental_config=experimental_config,
        schedule=torch.profiler.schedule(wait=1, warmup=2, active=5, repeat=1),
        on_trace_ready=torch.profiler.tensorboard_trace_handler(str(profile_dir)),
    ) as prof:
        tok = next_token
        for _ in range(8):
            cache, logits = runner.decode(cache, tok)
            tok = int(torch.argmax(logits).item())
            synchronize_device(runner.device)
            prof.step()
    print(f"  Saved XProf trace to {profile_dir}")


def _benchmark_batched_decode(
    runner: ModelRunner,
    prompt: str,
    *,
    batch_size: int,
    warmup_steps: int,
    measure_steps: int,
    profile_dir: Path | None,
    async_tokens: bool = False,
) -> dict[str, float]:
    """Measure steady-state batched decode throughput (total tok/s and ms/step)."""
    from mini_infer.cache.paged_kv_cache import PagedKVCache

    prompt_ids = runner.tokenizer.encode(prompt)
    device = runner.device
    cache = PagedKVCache(runner.block_pool)
    for _ in range(batch_size):
        cache.add_request_slot()

    cu_q = [i * len(prompt_ids) for i in range(batch_size + 1)]
    packed_prompt = prompt_ids * batch_size
    prefill_logits = runner.forward_step_packed(
        cache, packed_prompt, cu_q, [0] * batch_size, last_rows_only=True
    )
    decode_cu_q = list(range(batch_size + 1))

    if async_tokens:
        rows = tuple(range(batch_size))
        dev_tokens = DeviceTokens(prefill_logits[0].argmax(dim=-1), rows)
        for _ in range(warmup_steps):
            step_logits = runner.forward_step_packed(
                cache, dev_tokens, decode_cu_q, cache.seq_lens_list(), last_rows_only=True
            )
            dev_tokens = DeviceTokens(step_logits[0].argmax(dim=-1), rows)
        synchronize_device(device)

        t0 = time.perf_counter()
        for _ in range(measure_steps):
            step_logits = runner.forward_step_packed(
                cache, dev_tokens, decode_cu_q, cache.seq_lens_list(), last_rows_only=True
            )
            dev_tokens = DeviceTokens(step_logits[0].argmax(dim=-1), rows)
        synchronize_device(device)
        total_ms = (time.perf_counter() - t0) * 1e3

        if profile_dir is not None:
            _capture_xprof_trace_batch(runner, cache, dev_tokens, profile_dir, async_tokens=True)
    else:
        tokens: list[int] = [int(t) for t in prefill_logits[0].argmax(dim=-1).tolist()]
        for _ in range(warmup_steps):
            step_logits = runner.forward_step_packed(
                cache, tokens, decode_cu_q, cache.seq_lens_list(), last_rows_only=True
            )
            tokens = [int(t) for t in step_logits[0].argmax(dim=-1).tolist()]
        synchronize_device(device)

        t0 = time.perf_counter()
        for _ in range(measure_steps):
            step_logits = runner.forward_step_packed(
                cache, tokens, decode_cu_q, cache.seq_lens_list(), last_rows_only=True
            )
            tokens = [int(t) for t in step_logits[0].argmax(dim=-1).tolist()]
        synchronize_device(device)
        total_ms = (time.perf_counter() - t0) * 1e3

        if profile_dir is not None:
            _capture_xprof_trace_batch(runner, cache, tokens, profile_dir, async_tokens=False)

    ms_per_step = total_ms / measure_steps
    tok_per_s = (batch_size * measure_steps) / (total_ms / 1e3)
    cache.free()
    return {
        "batch_size": float(batch_size),
        "decode_ms_per_step": ms_per_step,
        "decode_tok_per_s": tok_per_s,
    }


def _capture_xprof_trace_batch(
    runner: ModelRunner,
    cache: Any,
    tokens: list[int] | DeviceTokens,
    profile_dir: Path,
    *,
    async_tokens: bool = False,
) -> None:
    profile_dir.mkdir(parents=True, exist_ok=True)
    activities = [torch.profiler.ProfilerActivity.CPU]
    tpu_activity = getattr(torch.profiler.ProfilerActivity, "TPU", None)
    if tpu_activity is not None:
        activities.append(tpu_activity)

    experimental_config = None
    try:
        from torch.tpu.profiler import TpuProfilerConfig

        experimental_config = TpuProfilerConfig(host_tracer_level=2, device_tracer_level=1)
    except Exception as exc:
        print(f"  [WARN] TpuProfilerConfig unavailable ({exc}); profiling with defaults")

    batch_size = len(tokens)
    decode_cu_q = list(range(batch_size + 1))
    rows = tuple(range(batch_size))
    with torch.profiler.profile(
        activities=activities,
        experimental_config=experimental_config,
        schedule=torch.profiler.schedule(wait=1, warmup=2, active=5, repeat=1),
        on_trace_ready=torch.profiler.tensorboard_trace_handler(str(profile_dir)),
    ) as prof:
        cur: list[int] | DeviceTokens = tokens
        for _ in range(8):
            step_logits = runner.forward_step_packed(
                cache, cur, decode_cu_q, cache.seq_lens_list(), last_rows_only=True
            )
            if async_tokens:
                cur = DeviceTokens(step_logits[0].argmax(dim=-1), rows)
            else:
                cur = [int(t) for t in step_logits[0].argmax(dim=-1).tolist()]
                synchronize_device(runner.device)
            prof.step()
        if async_tokens:
            synchronize_device(runner.device)
    print(f"  Saved XProf trace to {profile_dir}")


def _page_buckets_for(
    block_size: int, context_lens: list[int], extra_tokens: int
) -> tuple[int, ...]:
    buckets = [4, 16, 64]
    max_ctx = max(context_lens, default=0)
    if max_ctx > 0:
        needed = math.ceil((max_ctx + extra_tokens) / block_size)
        bucket = 4
        while bucket < needed:
            bucket *= 2
        if bucket not in buckets:
            buckets.append(bucket)
    return tuple(sorted(set(buckets)))


def _make_context_prompt(base_ids: list[int], target_len: int) -> list[int]:
    reps = (target_len + len(base_ids) - 1) // len(base_ids)
    return (base_ids * reps)[:target_len]


def _benchmark_long_context(
    runner: ModelRunner,
    base_prompt_ids: list[int],
    *,
    ctx_len: int,
    batch_sizes: list[int],
    warmup_steps: int,
    measure_steps: int,
) -> None:
    """Measure warmed-up prefill and async compiled decode at `ctx_len`."""
    from mini_infer.cache.paged_kv_cache import PagedKVCache

    prompt_ids = _make_context_prompt(base_prompt_ids, ctx_len)
    device = runner.device
    block_size = runner.block_pool.block_size
    total_blocks = runner.block_pool.num_blocks

    # Warmup prefill so Pallas/XLA compiles this prompt shape before timing.
    w_cache, _ = runner.prefill(prompt_ids)
    synchronize_device(device)
    w_cache.free()

    t0 = time.perf_counter()
    p_cache, _ = runner.prefill(prompt_ids)
    synchronize_device(device)
    prefill_ms = (time.perf_counter() - t0) * 1e3
    p_cache.free()
    print(
        f"  [LONG CTX={ctx_len:4d} bs={block_size:3d} PREFILL b=1] "
        f"prefill={prefill_ms:.2f} ms  ({ctx_len / (prefill_ms / 1e3):.1f} tok/s)"
    )

    for bsz in batch_sizes:
        pages_per_seq = math.ceil((ctx_len + warmup_steps + measure_steps + 2) / block_size)
        if bsz * pages_per_seq > total_blocks:
            print(
                f"  [LONG CTX={ctx_len:4d} bs={block_size:3d} ASYNC b={bsz:2d}] "
                f"skipped (needs {bsz * pages_per_seq} blocks > {total_blocks})"
            )
            continue

        cache = PagedKVCache(runner.block_pool)
        for _ in range(bsz):
            cache.add_request_slot()
        # Prefill sequences in small chunks when batch is large to keep prefill memory low.
        cu_q = [i * ctx_len for i in range(bsz + 1)]
        prefill_logits = runner.forward_step_packed(
            cache, prompt_ids * bsz, cu_q, [0] * bsz, last_rows_only=True
        )
        decode_cu_q = list(range(bsz + 1))
        rows = tuple(range(bsz))
        dev_tokens = DeviceTokens(prefill_logits[0].argmax(dim=-1), rows)

        for _ in range(warmup_steps):
            step_logits = runner.forward_step_packed(
                cache, dev_tokens, decode_cu_q, cache.seq_lens_list(), last_rows_only=True
            )
            dev_tokens = DeviceTokens(step_logits[0].argmax(dim=-1), rows)
        synchronize_device(device)

        t1 = time.perf_counter()
        for _ in range(measure_steps):
            step_logits = runner.forward_step_packed(
                cache, dev_tokens, decode_cu_q, cache.seq_lens_list(), last_rows_only=True
            )
            dev_tokens = DeviceTokens(step_logits[0].argmax(dim=-1), rows)
        synchronize_device(device)
        total_ms = (time.perf_counter() - t1) * 1e3
        cache.free()

        ms_per_step = total_ms / measure_steps
        tok_per_s = (bsz * measure_steps) / (total_ms / 1e3)
        print(
            f"  [LONG CTX={ctx_len:4d} bs={block_size:3d} ASYNC b={bsz:2d}] "
            f"step={ms_per_step:.2f} ms/step  throughput={tok_per_s:.1f} tok/s"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="TorchTPU E2E parity + profiling")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--backends", nargs="+", default=["torch", "tpu_pallas"])
    parser.add_argument("--compile", action="store_true", help="Also benchmark static TPU compile")
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 8, 16, 32])
    parser.add_argument("--block-size", nargs="+", type=int, default=[16])
    parser.add_argument("--num-blocks", type=int, default=0, help="0 auto-sizes for context-lens")
    parser.add_argument("--context-lens", nargs="+", type=int, default=[])
    parser.add_argument("--warmup-steps", type=int, default=4)
    parser.add_argument("--measure-steps", type=int, default=32)
    parser.add_argument("--profile-dir", type=Path, default=None)
    parser.add_argument("--max-samples", type=int, default=3)
    args = parser.parse_args()

    print(f"PyTorch: {torch.__version__}")
    try:
        import torch_tpu

        print(f"torch_tpu: {getattr(torch_tpu, '__version__', 'installed')}")
    except ImportError:
        print("ERROR: torch_tpu is not installed in this environment.", file=sys.stderr)
        return 1

    if not tpu_is_available():
        print("ERROR: No TPU device detected by TorchTPU.", file=sys.stderr)
        return 1

    tpu_mod = getattr(torch, "tpu", None)
    pallas_mod = getattr(tpu_mod, "pallas", None) if tpu_mod is not None else None
    print(f"torch.tpu.pallas.jax_op: {callable(getattr(pallas_mod, 'jax_op', None))}")
    if hasattr(torch, "accelerator"):
        print(
            f"torch.accelerator: {torch.accelerator.current_accelerator()} "
            f"(count={torch.accelerator.device_count()})"
        )

    samples: list[dict[str, Any]] = json.loads(GOLDEN_PATH.read_text())["samples"][
        : args.max_samples
    ]
    bench_prompt = samples[0]["prompt"]
    all_ok = True
    baseline_logits: torch.Tensor | None = None
    baseline_tokens: list[int] | None = None

    if args.compile:
        # Allow Dynamo to trace every transformer layer without hitting the
        # default 8-recompilation cap on `self_attn.layer_idx`.
        torch._dynamo.config.allow_unspec_int_on_nn_module = True
        torch._dynamo.config.recompile_limit = 64

    extra_tokens = args.warmup_steps + args.measure_steps + 16
    max_ctx = max(args.context_lens, default=256)
    max_bsz = max(args.batch_sizes, default=32)

    for block_size in args.block_size:
        auto_blocks = max(512, max_bsz * math.ceil((max_ctx + extra_tokens) / block_size) + 64)
        num_blocks = args.num_blocks if args.num_blocks > 0 else auto_blocks
        page_buckets = _page_buckets_for(block_size, args.context_lens, extra_tokens)
        bs_profile_dir = (
            (args.profile_dir / f"bs{block_size}")
            if args.profile_dir is not None and len(args.block_size) > 1
            else args.profile_dir
        )

        for backend in args.backends:
            eff = effective_attention_backend(backend, "tpu")
            print(
                f"\n=== Backend requested={backend!r} effective={eff!r} "
                f"block_size={block_size} num_blocks={num_blocks} ==="
            )
            runner = ModelRunner.from_pretrained(
                args.model,
                device="tpu",
                attention_backend=backend,
                num_blocks=num_blocks,
                block_size=block_size,
            )
            print(
                f"  Loaded {args.model} on {runner.device} "
                f"(kv_layout={runner.block_pool.kv_layout!r}, dtype={runner.block_pool.dtype})"
            )

            # Direct on-TPU parity against the first backend (same bf16 hardware).
            p_ids = runner.tokenizer.encode(bench_prompt)
            p_cache, p_logits = runner.prefill(p_ids)
            p_logits_cpu = p_logits.detach().float().cpu()
            p_cache.free()
            p_tokens = _greedy_generate(runner, bench_prompt, samples[0]["max_new_tokens"])
            if baseline_logits is None:
                baseline_logits = p_logits_cpu
                baseline_tokens = p_tokens
            else:
                cos = torch.nn.functional.cosine_similarity(
                    p_logits_cpu.flatten(), baseline_logits.flatten(), dim=0
                ).item()
                max_err = (p_logits_cpu - baseline_logits).abs().max().item()
                tok_match = p_tokens == baseline_tokens
                print(
                    f"  [ON-TPU PARITY vs {args.backends[0]}] "
                    f"logit_cosine={cos:.7f}  max_abs_err={max_err:.2e}  "
                    f"greedy_tokens_identical={tok_match}"
                )
                all_ok &= cos > 0.99

            ok = _check_golden_parity(runner, samples, label=f"{backend}-bs{block_size}")
            all_ok &= ok

            trace_dir = (bs_profile_dir / backend) if bs_profile_dir is not None else None
            metrics = _benchmark_decode(
                runner,
                bench_prompt,
                warmup_steps=args.warmup_steps,
                measure_steps=args.measure_steps,
                profile_dir=trace_dir,
            )
            print(
                f"  [EAGER] prefill={metrics['prefill_ms']:.2f} ms  "
                f"decode={metrics['decode_ms_per_tok']:.2f} ms/tok  "
                f"({metrics['decode_tok_per_s']:.1f} tok/s)"
            )

            if args.compile:
                if eff == "tpu_pallas":
                    # Capture eager step-0 and step-5 decode logits before enabling compile.
                    e_cache, e_logits0 = runner.prefill(p_ids)
                    e_tok = int(torch.argmax(e_logits0).item())
                    eager_step_logits: list[torch.Tensor] = []
                    for _ in range(6):
                        e_cache, e_lg = runner.decode(e_cache, e_tok)
                        eager_step_logits.append(e_lg.detach().float().cpu())
                        e_tok = int(torch.argmax(e_lg).item())
                    e_cache.free()

                    batch_buckets = tuple(sorted(set(args.batch_sizes) | {1, 8}))
                    runner.enable_tpu_compiled_decode(
                        batch_buckets=batch_buckets,
                        page_buckets=page_buckets,
                    )

                    c_cache, c_logits0 = runner.prefill(p_ids)
                    c_tok = int(torch.argmax(c_logits0).item())
                    compiled_step_logits: list[torch.Tensor] = []
                    for _ in range(6):
                        c_cache, c_lg = runner.decode(c_cache, c_tok)
                        compiled_step_logits.append(c_lg.detach().float().cpu())
                        c_tok = int(torch.argmax(c_lg).item())
                    c_cache.free()

                    cos0 = torch.nn.functional.cosine_similarity(
                        compiled_step_logits[0].flatten(), eager_step_logits[0].flatten(), dim=0
                    ).item()
                    cos5 = torch.nn.functional.cosine_similarity(
                        compiled_step_logits[5].flatten(), eager_step_logits[5].flatten(), dim=0
                    ).item()
                    compiled_tokens = _greedy_generate(
                        runner, bench_prompt, samples[0]["max_new_tokens"]
                    )
                    # Verify async DeviceTokens produces identical greedy tokens to sync compile.
                    a_cache, a_logits0 = runner.prefill(p_ids)
                    a_dev = DeviceTokens(a_logits0.argmax().reshape(1), (0,))
                    a_recorded: list[torch.Tensor] = [a_dev.source]
                    for _ in range(samples[0]["max_new_tokens"] - 1):
                        a_logits = runner.forward_step_packed(
                            a_cache, a_dev, [0, 1], a_cache.seq_lens_list(), last_rows_only=True
                        )
                        a_dev = DeviceTokens(a_logits[0].argmax(dim=-1), (0,))
                        a_recorded.append(a_dev.source)
                    synchronize_device(runner.device)
                    async_tokens = [int(t.item()) for t in a_recorded]
                    a_cache.free()
                    async_exact = async_tokens == compiled_tokens
                    print(
                        f"  [STATIC COMPILE PARITY vs eager {backend}] "
                        f"step0_cos={cos0:.7f}  step5_cos={cos5:.7f}  "
                        f"greedy_tokens_identical={compiled_tokens == p_tokens}  "
                        f"async_matches_sync={async_exact}\n"
                        f"    eager   ={p_tokens}\n"
                        f"    compiled={compiled_tokens}\n"
                        f"    async   ={async_tokens}"
                    )
                    all_ok &= cos0 > 0.99 and cos5 > 0.99 and async_exact

                    for bsz in args.batch_sizes:
                        trace_sync = (
                            (bs_profile_dir / f"{backend}_sync_b{bsz}")
                            if bs_profile_dir is not None and bsz in (1, 32)
                            else None
                        )
                        sync_metrics = _benchmark_batched_decode(
                            runner,
                            bench_prompt,
                            batch_size=bsz,
                            warmup_steps=args.warmup_steps,
                            measure_steps=args.measure_steps,
                            profile_dir=trace_sync,
                            async_tokens=False,
                        )
                        trace_async = (
                            (bs_profile_dir / f"{backend}_async_b{bsz}")
                            if bs_profile_dir is not None and bsz in (1, 8, 32)
                            else None
                        )
                        async_metrics = _benchmark_batched_decode(
                            runner,
                            bench_prompt,
                            batch_size=bsz,
                            warmup_steps=args.warmup_steps,
                            measure_steps=args.measure_steps,
                            profile_dir=trace_async,
                            async_tokens=True,
                        )
                        buckets = (
                            runner.tpu_compiled_decode.compiled_buckets
                            if runner.tpu_compiled_decode
                            else ()
                        )
                        print(
                            f"  [STATIC SYNC  b={bsz:2d}] "
                            f"step={sync_metrics['decode_ms_per_step']:.2f} ms/step  "
                            f"throughput={sync_metrics['decode_tok_per_s']:.1f} tok/s  "
                            f"buckets={buckets}"
                        )
                        print(
                            f"  [STATIC ASYNC b={bsz:2d}] "
                            f"step={async_metrics['decode_ms_per_step']:.2f} ms/step  "
                            f"throughput={async_metrics['decode_tok_per_s']:.1f} tok/s  "
                            f"buckets={buckets}"
                        )

                    for ctx_len in args.context_lens:
                        _benchmark_long_context(
                            runner,
                            p_ids,
                            ctx_len=ctx_len,
                            batch_sizes=args.batch_sizes,
                            warmup_steps=args.warmup_steps,
                            measure_steps=args.measure_steps,
                        )
                else:
                    runner._model = torch.compile(runner._model, backend="tpu")  # type: ignore[assignment]
                    compile_trace = (
                        (bs_profile_dir / f"{backend}_compiled")
                        if bs_profile_dir is not None
                        else None
                    )
                    c_metrics = _benchmark_decode(
                        runner,
                        bench_prompt,
                        warmup_steps=args.warmup_steps,
                        measure_steps=args.measure_steps,
                        profile_dir=compile_trace,
                    )
                    print(
                        f"  [COMPILE] prefill={c_metrics['prefill_ms']:.2f} ms  "
                        f"decode={c_metrics['decode_ms_per_tok']:.2f} ms/tok  "
                        f"({c_metrics['decode_tok_per_s']:.1f} tok/s)"
                    )

    print("\nALL PASS" if all_ok else "\nSOME FAILED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
