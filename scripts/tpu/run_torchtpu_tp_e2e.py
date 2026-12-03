#!/usr/bin/env python
"""Multi-chip TorchTPU tensor-parallel parity, benchmark, and XProf script.

Launches under `torchrun --nproc_per_node=<N>` after exporting the TorchTPU
topology environment via `python -m torch.tpu.distributed`. Every rank runs
`ModelRunner` on its local TPU chip with `backend="tpu_dist"` and
`attention_backend="tpu_pallas"`:

1. Verifies `tpu_dist` all-reduce across all ranks.
2. Loads a real HF model (default `Qwen/Qwen2.5-7B-Instruct` for TP=4) with
   CPU-staged per-rank weight slicing and sharded `BlockPool` KV heads.
3. Checks cross-rank greedy output agreement and finite logits in eager mode.
4. Enables `TpuCompiledDecode`, verifies static compiled parity against eager
   and `DeviceTokens` async parity against sync, and benchmarks batched decode
   with XProf traces captured on rank 0.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from mini_infer.device import synchronize_device, tpu_is_available
from mini_infer.distributed.comm import all_reduce_sum, barrier
from mini_infer.distributed.group import destroy_distributed, init_distributed
from mini_infer.engine.device_tokens import DeviceTokens
from mini_infer.engine.model_runner import ModelRunner

DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_PROMPT = "The capital of France is"


def _log(rank: int, msg: str) -> None:
    if rank == 0:
        print(msg, flush=True)


def _greedy_generate(runner: ModelRunner, prompt_ids: list[int], max_new_tokens: int) -> list[int]:
    cache, logits = runner.prefill(prompt_ids)
    tokens: list[int] = []
    for _ in range(max_new_tokens):
        next_token = int(torch.argmax(logits).item())
        tokens.append(next_token)
        cache, logits = runner.decode(cache, next_token)
    cache.free()
    return tokens


def _capture_xprof_trace_batch(
    runner: ModelRunner,
    cache: Any,
    tokens: DeviceTokens,
    profile_dir: Path,
    *,
    is_rank0: bool,
) -> None:
    batch_size = len(tokens)
    decode_cu_q = list(range(batch_size + 1))
    rows = tuple(range(batch_size))

    if not is_rank0:
        cur = tokens
        for _ in range(8):
            step_logits = runner.forward_step_packed(
                cache, cur, decode_cu_q, cache.seq_lens_list(), last_rows_only=True
            )
            cur = DeviceTokens(step_logits[0].argmax(dim=-1), rows)
        synchronize_device(runner.device)
        return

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
        cur = tokens
        for _ in range(8):
            step_logits = runner.forward_step_packed(
                cache, cur, decode_cu_q, cache.seq_lens_list(), last_rows_only=True
            )
            cur = DeviceTokens(step_logits[0].argmax(dim=-1), rows)
            prof.step()
        synchronize_device(runner.device)
    print(f"  Saved XProf trace to {profile_dir}", flush=True)


def _benchmark_batched_decode(
    runner: ModelRunner,
    prompt_ids: list[int],
    *,
    batch_size: int,
    warmup_steps: int,
    measure_steps: int,
    async_tokens: bool,
    profile_dir: Path | None,
    is_rank0: bool,
) -> dict[str, float]:
    from mini_infer.cache.paged_kv_cache import PagedKVCache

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
        barrier()

        t0 = time.perf_counter()
        for _ in range(measure_steps):
            step_logits = runner.forward_step_packed(
                cache, dev_tokens, decode_cu_q, cache.seq_lens_list(), last_rows_only=True
            )
            dev_tokens = DeviceTokens(step_logits[0].argmax(dim=-1), rows)
        synchronize_device(device)
        barrier()
        total_ms = (time.perf_counter() - t0) * 1e3

        if profile_dir is not None:
            _capture_xprof_trace_batch(runner, cache, dev_tokens, profile_dir, is_rank0=is_rank0)
    else:
        tokens: list[int] = [int(t) for t in prefill_logits[0].argmax(dim=-1).tolist()]
        for _ in range(warmup_steps):
            step_logits = runner.forward_step_packed(
                cache, tokens, decode_cu_q, cache.seq_lens_list(), last_rows_only=True
            )
            tokens = [int(t) for t in step_logits[0].argmax(dim=-1).tolist()]
        synchronize_device(device)
        barrier()

        t0 = time.perf_counter()
        for _ in range(measure_steps):
            step_logits = runner.forward_step_packed(
                cache, tokens, decode_cu_q, cache.seq_lens_list(), last_rows_only=True
            )
            tokens = [int(t) for t in step_logits[0].argmax(dim=-1).tolist()]
        synchronize_device(device)
        barrier()
        total_ms = (time.perf_counter() - t0) * 1e3

    cache.free()
    ms_per_step = total_ms / measure_steps
    tok_per_s = (batch_size * measure_steps) / (total_ms / 1e3)
    return {
        "decode_ms_per_step": ms_per_step,
        "decode_tok_per_s": tok_per_s,
    }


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
    rank: int,
    world_size: int,
) -> None:
    from mini_infer.cache.paged_kv_cache import PagedKVCache

    prompt_ids = _make_context_prompt(base_prompt_ids, ctx_len)
    device = runner.device
    block_size = runner.block_pool.block_size
    total_blocks = runner.block_pool.num_blocks

    w_cache, _ = runner.prefill(prompt_ids)
    synchronize_device(device)
    barrier()
    w_cache.free()

    t0 = time.perf_counter()
    p_cache, _ = runner.prefill(prompt_ids)
    synchronize_device(device)
    barrier()
    prefill_ms = (time.perf_counter() - t0) * 1e3
    p_cache.free()
    _log(
        rank,
        f"  [TP={world_size} LONG CTX={ctx_len:4d} bs={block_size:3d} PREFILL b=1] "
        f"prefill={prefill_ms:.2f} ms  ({ctx_len / (prefill_ms / 1e3):.1f} tok/s)",
    )

    for bsz in batch_sizes:
        pages_per_seq = math.ceil((ctx_len + warmup_steps + measure_steps + 2) / block_size)
        if bsz * pages_per_seq > total_blocks:
            _log(
                rank,
                f"  [TP={world_size} LONG CTX={ctx_len:4d} bs={block_size:3d} ASYNC b={bsz:2d}] "
                f"skipped (needs {bsz * pages_per_seq} blocks > {total_blocks})",
            )
            continue

        cache = PagedKVCache(runner.block_pool)
        for _ in range(bsz):
            cache.add_request_slot()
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
        barrier()

        t1 = time.perf_counter()
        for _ in range(measure_steps):
            step_logits = runner.forward_step_packed(
                cache, dev_tokens, decode_cu_q, cache.seq_lens_list(), last_rows_only=True
            )
            dev_tokens = DeviceTokens(step_logits[0].argmax(dim=-1), rows)
        synchronize_device(device)
        barrier()
        total_ms = (time.perf_counter() - t1) * 1e3
        cache.free()

        ms_per_step = total_ms / measure_steps
        tok_per_s = (bsz * measure_steps) / (total_ms / 1e3)
        _log(
            rank,
            f"  [TP={world_size} LONG CTX={ctx_len:4d} bs={block_size:3d} ASYNC b={bsz:2d}] "
            f"step={ms_per_step:.2f} ms/step  throughput={tok_per_s:.1f} tok/s",
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Multi-chip TorchTPU TP E2E parity + benchmark")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 8, 16, 32])
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--context-lens", nargs="+", type=int, default=[])
    parser.add_argument("--warmup-steps", type=int, default=4)
    parser.add_argument("--measure-steps", type=int, default=32)
    parser.add_argument("--num-blocks", type=int, default=0, help="0 auto-sizes for context-lens")
    parser.add_argument("--profile-dir", type=Path, default=None)
    parser.add_argument("--compile", action="store_true", help="Benchmark static TPU compile")
    args = parser.parse_args()

    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))

    try:
        import torch_tpu
    except ImportError:
        print("ERROR: torch_tpu is not installed in this environment.", file=sys.stderr)
        return 1

    if not tpu_is_available():
        print(f"ERROR: rank {rank} detected no TPU device.", file=sys.stderr)
        return 1

    _log(
        rank,
        f"PyTorch={torch.__version__} torch_tpu={getattr(torch_tpu, '__version__', 'installed')} "
        f"world_size={world_size} local_rank={local_rank}",
    )

    init_distributed(
        world_size=world_size,
        rank=rank,
        backend="auto",
        master_addr=os.environ.get("MASTER_ADDR", "127.0.0.1"),
        master_port=int(os.environ.get("MASTER_PORT", "29500")),
    )
    try:
        # 1. Verify tpu_dist collective works across all ranks.
        probe = torch.ones((4,), dtype=torch.float32, device="tpu")
        all_reduce_sum(probe)
        synchronize_device("tpu")
        probe_val = float(probe[0].item())
        if abs(probe_val - float(world_size)) > 1e-3:
            raise RuntimeError(
                f"rank {rank}: all_reduce_sum expected {world_size}, got {probe_val}"
            )
        _log(
            rank,
            f"  [PASS] tpu_dist all_reduce_sum across {world_size} chips "
            f"(backend={dist.get_backend()}, sum={probe_val:.1f})",
        )

        # 2. Download checkpoint once on rank 0 before all ranks load their shards.
        if rank == 0:
            from huggingface_hub import snapshot_download

            snapshot_download(args.model)
        barrier()

        if args.compile:
            torch._dynamo.config.allow_unspec_int_on_nn_module = True
            torch._dynamo.config.recompile_limit = 64

        extra_tokens = args.warmup_steps + args.measure_steps + 16
        max_ctx = max(args.context_lens, default=256)
        max_bsz = max(args.batch_sizes, default=32)
        auto_blocks = max(512, max_bsz * math.ceil((max_ctx + extra_tokens) / args.block_size) + 64)
        num_blocks = args.num_blocks if args.num_blocks > 0 else auto_blocks
        page_buckets = _page_buckets_for(args.block_size, args.context_lens, extra_tokens)

        t_load = time.perf_counter()
        runner = ModelRunner.from_pretrained(
            args.model,
            device="tpu",
            attention_backend="tpu_pallas",
            num_blocks=num_blocks,
            block_size=args.block_size,
        )
        barrier()
        load_s = time.perf_counter() - t_load
        _log(
            rank,
            f"  Loaded {args.model} across TP={world_size} in {load_s:.1f}s "
            f"(local_kv_heads={runner.block_pool.num_kv_heads}, "
            f"block_size={args.block_size}, num_blocks={num_blocks}, "
            f"kv_layout={runner.block_pool.kv_layout!r}, dtype={runner.block_pool.dtype})",
        )

        prompt_ids = runner.tokenizer.encode(args.prompt)

        # 3. Eager prefill + 16-token greedy generation and cross-rank agreement.
        t_prefill = time.perf_counter()
        e_cache, e_logits0 = runner.prefill(prompt_ids)
        synchronize_device(runner.device)
        prefill_ms = (time.perf_counter() - t_prefill) * 1e3
        assert torch.isfinite(e_logits0).all(), f"rank {rank}: non-finite prefill logits"

        e_tok = int(torch.argmax(e_logits0).item())
        eager_step_logits: list[torch.Tensor] = []
        eager_tokens = [e_tok]
        for step_idx in range(15):
            e_cache, e_lg = runner.decode(e_cache, e_tok)
            if step_idx < 6:
                eager_step_logits.append(e_lg.detach().float().cpu())
            e_tok = int(torch.argmax(e_lg).item())
            eager_tokens.append(e_tok)
        e_cache.free()

        # Confirm every rank generated the exact same token ids.
        tok_t = torch.tensor(eager_tokens, dtype=torch.int32, device="tpu")
        tok_sum = tok_t.clone()
        all_reduce_sum(tok_sum)
        ranks_agree = bool(torch.equal(tok_sum, tok_t * world_size))
        decoded_text = runner.tokenizer.decode(eager_tokens)
        _log(
            rank,
            f"  [EAGER TP={world_size}] prefill={prefill_ms:.2f} ms  "
            f"ranks_agree={ranks_agree}  output={decoded_text!r}",
        )
        all_ok = ranks_agree

        if args.compile:
            batch_buckets = tuple(sorted(set(args.batch_sizes) | {1, 8}))
            runner.enable_tpu_compiled_decode(
                batch_buckets=batch_buckets,
                page_buckets=page_buckets,
            )

            # Static compiled parity vs eager on step 0 and step 5.
            c_cache, c_logits0 = runner.prefill(prompt_ids)
            c_tok = int(torch.argmax(c_logits0).item())
            compiled_step_logits: list[torch.Tensor] = []
            compiled_tokens = [c_tok]
            for step_idx in range(15):
                c_cache, c_lg = runner.decode(c_cache, c_tok)
                if step_idx < 6:
                    compiled_step_logits.append(c_lg.detach().float().cpu())
                c_tok = int(torch.argmax(c_lg).item())
                compiled_tokens.append(c_tok)
            c_cache.free()

            cos0 = torch.nn.functional.cosine_similarity(
                compiled_step_logits[0].flatten(), eager_step_logits[0].flatten(), dim=0
            ).item()
            cos5 = torch.nn.functional.cosine_similarity(
                compiled_step_logits[5].flatten(), eager_step_logits[5].flatten(), dim=0
            ).item()

            # Async DeviceTokens parity vs sync compiled.
            a_cache, a_logits0 = runner.prefill(prompt_ids)
            a_dev = DeviceTokens(a_logits0.argmax().reshape(1), (0,))
            a_recorded: list[torch.Tensor] = [a_dev.source]
            for _ in range(15):
                a_logits = runner.forward_step_packed(
                    a_cache, a_dev, [0, 1], a_cache.seq_lens_list(), last_rows_only=True
                )
                a_dev = DeviceTokens(a_logits[0].argmax(dim=-1), (0,))
                a_recorded.append(a_dev.source)
            synchronize_device(runner.device)
            async_tokens = [int(t.item()) for t in a_recorded]
            a_cache.free()
            async_exact = async_tokens == compiled_tokens
            _log(
                rank,
                f"  [TP={world_size} COMPILE PARITY] step0_cos={cos0:.7f}  "
                f"step5_cos={cos5:.7f}  greedy_identical={compiled_tokens == eager_tokens}  "
                f"async_matches_sync={async_exact}",
            )
            all_ok &= cos0 > 0.99 and cos5 > 0.99 and async_exact

            for bsz in args.batch_sizes:
                sync_m = _benchmark_batched_decode(
                    runner,
                    prompt_ids,
                    batch_size=bsz,
                    warmup_steps=args.warmup_steps,
                    measure_steps=args.measure_steps,
                    async_tokens=False,
                    profile_dir=None,
                    is_rank0=(rank == 0),
                )
                trace_async = (
                    (args.profile_dir / f"tp{world_size}_async_b{bsz}")
                    if args.profile_dir is not None and bsz in (1, 8, 32)
                    else None
                )
                async_m = _benchmark_batched_decode(
                    runner,
                    prompt_ids,
                    batch_size=bsz,
                    warmup_steps=args.warmup_steps,
                    measure_steps=args.measure_steps,
                    async_tokens=True,
                    profile_dir=trace_async,
                    is_rank0=(rank == 0),
                )
                _log(
                    rank,
                    f"  [TP={world_size} SYNC  b={bsz:2d}] "
                    f"step={sync_m['decode_ms_per_step']:.2f} ms/step  "
                    f"throughput={sync_m['decode_tok_per_s']:.1f} tok/s",
                )
                _log(
                    rank,
                    f"  [TP={world_size} ASYNC b={bsz:2d}] "
                    f"step={async_m['decode_ms_per_step']:.2f} ms/step  "
                    f"throughput={async_m['decode_tok_per_s']:.1f} tok/s",
                )

            for ctx_len in args.context_lens:
                _benchmark_long_context(
                    runner,
                    prompt_ids,
                    ctx_len=ctx_len,
                    batch_sizes=args.batch_sizes,
                    warmup_steps=args.warmup_steps,
                    measure_steps=args.measure_steps,
                    rank=rank,
                    world_size=world_size,
                )

        barrier()
        _log(rank, "\nALL PASS" if all_ok else "\nSOME FAILED")
        return 0 if all_ok else 1
    finally:
        destroy_distributed()


if __name__ == "__main__":
    raise SystemExit(main())
