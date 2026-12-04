"""Modal L4 benchmark suite for PRs 1 through 9 (single-GPU + 2x L4 NCCL).

Reuses the CUDA 13.2 image and `hf-cache` volume (which already stores
`Qwen/Qwen2.5-7B`) from `scripts/bench/modal_paged_graph_bench.py`.

Run:
    uv run modal run scripts/bench/modal_vllm_parity_bench.py
    uv run modal run scripts/bench/modal_vllm_parity_bench.py --suite single
    uv run modal run scripts/bench/modal_vllm_parity_bench.py --suite multi
"""

from __future__ import annotations

import gc
import os
import statistics
import time
from typing import Any

import modal

_HF_TOKEN = os.environ.get("HF_TOKEN")
_SECRETS = [modal.Secret.from_dict({"HF_TOKEN": _HF_TOKEN})] if _HF_TOKEN else []
_HF_CACHE = modal.Volume.from_name("hf-cache", create_if_missing=True)
_MODEL_NAME = "Qwen/Qwen2.5-7B"
_SINGLE_GPU_MODEL = "Qwen/Qwen2.5-3B-Instruct"
_TIMEOUT_S = 300

app = modal.App("mini-infer-vllm-parity-bench")

image = (
    modal.Image.from_registry("nvidia/cuda:13.2.1-devel-ubuntu22.04", add_python="3.11")
    .pip_install("torch==2.14.1+cu132", extra_index_url="https://download.pytorch.org/whl/cu132")
    .pip_install(
        "triton==3.8.0",
        "transformers==5.14.0",
        "safetensors",
        "huggingface_hub[hf_xet]",
        "fastapi>=0.110",
        "uvicorn[standard]>=0.27",
        "pydantic>=2.5",
        "pytest",
    )
    .pip_install("flashinfer-python==0.6.10")
    .add_local_python_source("mini_infer")
)


def _log(msg: str = "") -> None:
    print(msg, flush=True)


def _cuda_median_us(fn: Any, *, warmup: int = 10, iters: int = 50) -> float:
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_ms: list[float] = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times_ms.append(float(start.elapsed_time(end)))
    return statistics.median(times_ms) * 1000.0


@app.function(
    image=image,
    gpu="L4",
    timeout=_TIMEOUT_S,
    secrets=_SECRETS,
    volumes={"/root/.cache/huggingface": _HF_CACHE},
)
def bench_single_gpu(skip_micro: bool = False) -> str:
    import torch
    import triton
    from torch import nn
    from torch.nn import functional

    from mini_infer.bench import DEFAULT_PROMPTS
    from mini_infer.bench.harness import drive_scheduler
    from mini_infer.cache.paged_kv_cache import PagedKVCache
    from mini_infer.engine.lora import LoRAAdapter, LoRAManager, LoRAWeight, expand_adapter_ids
    from mini_infer.engine.model_runner import ModelRunner
    from mini_infer.engine.mtp_proposer import LinearMtpHead
    from mini_infer.engine.ngram_proposer import NgramProposer
    from mini_infer.engine.piecewise_graph import (
        EagerSegment,
        GraphSegment,
        PiecewiseGraphRunner,
    )
    from mini_infer.engine.sampler import SamplingParams
    from mini_infer.engine.structured import (
        ConstraintSpec,
        GrammarLogitsProcessor,
        PythonFSMBackend,
    )
    from mini_infer.quant.fp8 import Fp8Linear, _supports_scaled_mm, quantize_activations_fp8
    from mini_infer.scheduler import ContinuousScheduler, Request

    t0 = time.monotonic()
    device = torch.device("cuda:0")
    cc = torch.cuda.get_device_capability(device)
    total_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)
    header = (
        f"SINGLE-GPU L4: gpu={torch.cuda.get_device_name(device)} cc={cc} "
        f"vram={total_gb:.1f}GB torch={torch.__version__} triton={triton.__version__}"
    )
    _log(header)
    lines: list[str] = [header, ""]

    if not skip_micro:
        # 1. Raw Fp8Linear microbenchmark vs bf16 (fused Triton quant + use_fast_accum=True).
        _log("1. Running Fp8Linear microbenchmark on SM89 (fused Triton quant + fast_accum)...")
        lines.append("## 1. Fp8Linear microbenchmark (SM89 fused Triton quant + torch._scaled_mm)")
        assert _supports_scaled_mm(device, 3584, 3584)
        for in_f, out_f, use_bias in (
            (3584, 3584, False),
            (3584, 3584, True),
            (18944, 3584, False),
        ):
            torch.manual_seed(0)
            lin = nn.Linear(in_f, out_f, bias=use_bias, device=device, dtype=torch.bfloat16).eval()
            fp8 = Fp8Linear.from_float(lin).eval()
            for m in (1, 8, 512, 2048):
                x = torch.randn(m, in_f, device=device, dtype=torch.bfloat16)
                with torch.inference_mode():
                    ref = lin(x)
                    got = fp8(x)
                    cos = float(
                        functional.cosine_similarity(
                            ref.float().flatten(), got.float().flatten(), dim=0
                        )
                    )
                    bf16_us = _cuda_median_us(lambda fn=lin, inp=x: fn(inp), warmup=10, iters=40)
                    q_us = _cuda_median_us(
                        lambda inp=x: quantize_activations_fp8(inp), warmup=10, iters=40
                    )
                    fp8_us = _cuda_median_us(lambda fn=fp8, inp=x: fn(inp), warmup=10, iters=40)
                ratio = bf16_us / fp8_us
                row = (
                    f"  {in_f:5d}->{out_f} bias={use_bias!s:5s} M={m:4d}: bf16={bf16_us:7.1f} us, "
                    f"fp8={fp8_us:7.1f} us (quant={q_us:5.1f} us, {ratio:.2f}x), cos={cos:.5f}"
                )
                _log(row)
                lines.append(row)
            del lin, fp8
        torch.cuda.empty_cache()
        lines.append("")

        # 2. PiecewiseGraphRunner vs eager CUDA (8-layer MLP stack per segment + eager gap).
        _log("2. Running PiecewiseGraphRunner microbenchmark (8-layer segments)...")
        lines.append("## 2. PiecewiseGraphRunner vs eager (2 x 6-layer MLP segments + eager gap)")

        class _DeepSeg(nn.Module):
            def __init__(self, depth: int = 6) -> None:
                super().__init__()
                self.layers = nn.ModuleList(
                    [
                        nn.Linear(2048, 2048, bias=False, device=device, dtype=torch.bfloat16)
                        for _ in range(depth)
                    ]
                )

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                h = x
                for layer in self.layers:
                    h = h + functional.silu(layer(h)) * 0.01
                return h

        seg0 = _DeepSeg(6).eval()
        seg1 = _DeepSeg(6).eval()

        def _gap(x: torch.Tensor, _active: int, _ctx: Any) -> torch.Tensor:
            return x * 0.5 + 0.1

        runner_pw = PiecewiseGraphRunner(
            segments=[GraphSegment(seg0), EagerSegment(_gap), GraphSegment(seg1)],
            buckets=(1, 8, 32),
            hidden_size=2048,
            dtype=torch.bfloat16,
            device=device,
        )
        for m in (1, 8):
            x = torch.randn(m, 2048, device=device, dtype=torch.bfloat16)
            with torch.inference_mode():
                eager_out = seg1(_gap(seg0(x), m, None))
                graph_out = runner_pw.run(x)
                max_err = float((eager_out - graph_out).abs().max().item())
                eager_us = _cuda_median_us(
                    lambda s0=seg0, s1=seg1, inp=x, rows=m: s1(_gap(s0(inp), rows, None)),
                    warmup=10,
                    iters=50,
                )
                pw_us = _cuda_median_us(lambda r=runner_pw, inp=x: r.run(inp), warmup=10, iters=50)
            row = (
                f"  M={m:2d}: eager={eager_us:7.1f} us, piecewise_graph={pw_us:7.1f} us "
                f"({eager_us / pw_us:.2f}x), max_err={max_err:.2e}"
            )
            _log(row)
            lines.append(row)
        del seg0, seg1, runner_pw
        torch.cuda.empty_cache()
        lines.append("")

        # 3. Batched Multi-LoRA vs sequential per-adapter forwards.
        _log("3. Running Batched Multi-LoRA microbenchmark...")
        lines.append(
            "## 3. Batched Multi-LoRA vs sequential per-adapter forwards (3584 -> 3584, B=32)"
        )

        class _BaseWrap(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = nn.Linear(3584, 3584, bias=False, device=device, dtype=torch.bfloat16)

        base_mod = _BaseWrap().eval()
        manager = LoRAManager.wrap_model(base_mod, target_modules={"proj"})
        adapters = [
            LoRAAdapter(
                f"a{i}",
                {
                    "proj": LoRAWeight(
                        lora_a=torch.randn(rank, 3584, device=device, dtype=torch.bfloat16) * 0.02,
                        lora_b=torch.randn(3584, rank, device=device, dtype=torch.bfloat16) * 0.02,
                        scaling=2.0,
                    )
                },
            )
            for i, rank in enumerate((8, 16, 8))
        ]
        for ad in adapters:
            manager.register_adapter(ad)

        x_lora = torch.randn(32, 3584, device=device, dtype=torch.bfloat16)
        cu = [0, 8, 16, 24, 32]
        row_ids = expand_adapter_ids(["a0", "a1", "a2", None], cu)

        def _run_batched_lora(
            mgr: LoRAManager = manager, mod: _BaseWrap = base_mod
        ) -> torch.Tensor:
            with mgr.active_adapters(row_ids):
                return mod.proj(x_lora)

        def _run_separate_lora(
            mgr: LoRAManager = manager, mod: _BaseWrap = base_mod
        ) -> torch.Tensor:
            outs = []
            for idx, aid in enumerate(["a0", "a1", "a2", None]):
                sl = x_lora[cu[idx] : cu[idx + 1]]
                with mgr.active_adapters([aid] * sl.shape[0]):
                    outs.append(mod.proj(sl))
            return torch.cat(outs, dim=0)

        with torch.inference_mode():
            err_lora = float((_run_batched_lora() - _run_separate_lora()).abs().max().item())
            sep_us = _cuda_median_us(_run_separate_lora, warmup=10, iters=50)
            bat_us = _cuda_median_us(_run_batched_lora, warmup=10, iters=50)
        row = (
            f"  4 groups (3 adapters + base): separate={sep_us:7.1f} us, "
            f"batched={bat_us:7.1f} us ({sep_us / bat_us:.2f}x), max_err={err_lora:.2e}"
        )
        _log(row)
        lines.append(row)
        del base_mod, manager, adapters
        torch.cuda.empty_cache()
        lines.append("")

    # 4. End-to-end Qwen2.5-3B-Instruct on 22.1 GB L4.
    _log(f"4. Loading {_SINGLE_GPU_MODEL} bf16 with auto KV sizing + HostBlockPool...")
    lines.append(
        f"## 4. {_SINGLE_GPU_MODEL} on L4 (22.1GB): bf16 vs FP8 + auto KV + HostBlockPool + Ngram"
    )

    def _eval_model(label: str, quant: str | None) -> dict[str, Any]:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        t_load = time.monotonic()
        runner = ModelRunner.from_pretrained(
            _SINGLE_GPU_MODEL,
            device="cuda",
            attention_backend="flashinfer",
            quant=quant,
            num_blocks=None,
            gpu_memory_utilization=0.88,
            prefix_cache=True,
            host_offload_blocks=64,
        )
        load_s = time.monotonic() - t_load
        alloc_gb = torch.cuda.memory_allocated(device) / (1024**3)
        weight_bytes = sum(
            t.numel() * t.element_size()
            for t in list(runner._model.parameters()) + list(runner._model.buffers())
        )
        weight_gb = weight_bytes / (1024**3)
        num_blocks = runner.block_pool.num_blocks

        # Warmup + timed concurrency 1 and 8 (32 new tokens).
        rates: dict[int, float] = {}
        sigs: dict[int, tuple[tuple[int, ...], ...]] = {}
        for conc in (1, 8):
            prompts = [DEFAULT_PROMPTS[i % len(DEFAULT_PROMPTS)] for i in range(conc)]
            drive_scheduler(ContinuousScheduler(runner), prompts, 16)
            samples: list[float] = []
            for _ in range(2):
                sec, toks, _, sig = drive_scheduler(ContinuousScheduler(runner), prompts, 32)
                samples.append(toks / sec)
                sigs[conc] = sig
            rates[conc] = statistics.median(samples)

        extra: dict[str, Any] = {}
        if label == "bf16":
            # 4a. HostBlockPool tier-2 prefix reload vs full GPU prefill (512 tokens).
            long_ids = runner.tokenizer.encode(
                "The quick brown fox jumps over the lazy dog. " * 60
            )[:512]
            pool = runner.block_pool
            cache_cold = PagedKVCache(pool)
            cache_cold.add_request_slot(long_ids)
            t_cold = time.perf_counter()
            runner.forward_step(cache_cold, long_ids, [0, len(long_ids)], [0])
            torch.cuda.synchronize()
            cold_ms = (time.perf_counter() - t_cold) * 1000.0
            # Evict GPU prefix blocks to HostBlockPool by exhausting free blocks temporarily.
            cache_cold.remove_request(0)
            assert pool.prefix_cache is not None and pool.host_pool is not None
            temp_bids: list[int] = []
            while pool.num_free_blocks > 0 or pool.prefix_cache.num_evictable > 0:
                temp_bids.append(pool.allocate())
            for bid in temp_bids:
                pool.free(bid)
            host_cached = pool.host_pool.num_cached_prefix_blocks
            # Re-admit prompt to promote prefix blocks from HostBlockPool and run tail.
            cache_warm = PagedKVCache(pool)
            t_host = time.perf_counter()
            cache_warm.add_request_slot(long_ids)
            cached_toks = cache_warm.seq_lens_list()[0]
            rem = long_ids[cached_toks:]
            runner.forward_step(cache_warm, rem, [0, len(rem)], [cached_toks])
            torch.cuda.synchronize()
            host_ms = (time.perf_counter() - t_host) * 1000.0
            cache_warm.remove_request(0)
            extra["host_offload"] = (cold_ms, host_ms, cached_toks, host_cached)

            # 4b. NgramProposer on a repetitive copy prompt.
            rep_prompt = (
                "Repeat the exact list below verbatim:\n"
                "item_alpha=101, item_beta=202, item_gamma=303, item_delta=404, "
                "item_epsilon=505, item_zeta=606, item_eta=707, item_theta=808.\n"
                "Verbatim copy: item_alpha=101,"
            )
            t_plain = time.perf_counter()
            sched_plain = ContinuousScheduler(runner, async_sampling=False)
            sched_plain.start()
            try:
                res_plain = sched_plain.run(
                    Request(prompt=rep_prompt, sampling_params=SamplingParams(), max_tokens=48)
                )
            finally:
                sched_plain.stop()
            plain_ms = (time.perf_counter() - t_plain) * 1000.0

            t_ng = time.perf_counter()
            sched_ng = ContinuousScheduler(
                runner,
                proposer=NgramProposer(
                    num_speculative_tokens=4, min_ngram_size=2, max_ngram_size=4
                ),
                async_sampling=False,
            )
            sched_ng.start()
            try:
                res_ng = sched_ng.run(
                    Request(prompt=rep_prompt, sampling_params=SamplingParams(), max_tokens=48)
                )
            finally:
                sched_ng.stop()
            ng_ms = (time.perf_counter() - t_ng) * 1000.0
            assert res_ng.tokens == res_plain.tokens
            tau = res_ng.spec_summary.tau if res_ng.spec_summary else 1.0
            rounds = res_ng.spec_summary.rounds if res_ng.spec_summary else 0
            extra["ngram"] = (plain_ms, ng_ms, tau, rounds, len(res_ng.tokens))

            # 4c. LinearMtpHead step latency on GPU (model hidden dims).
            hidden_dim = int(runner._model.model.embed_tokens.weight.shape[1])
            mtp_head = (
                LinearMtpHead(
                    hidden_dim,
                    embed_tokens=runner._model.model.embed_tokens,
                    lm_head=runner._model.lm_head,
                )
                .to(device=device, dtype=torch.bfloat16)
                .eval()
            )
            h_in = torch.randn(1, hidden_dim, device=device, dtype=torch.bfloat16)
            with torch.inference_mode():
                mtp_us = _cuda_median_us(
                    lambda: mtp_head.step(h_in, 42, step_idx=0), warmup=5, iters=30
                )
            extra["mtp_us"] = mtp_us
            del mtp_head

            # 4d. PythonFSMBackend regex mask step latency on real 152k tokenizer.
            fsm_backend = PythonFSMBackend(runner.tokenizer)
            spec = ConstraintSpec.from_regex(r'\{"ok":(true|false)\}')
            t_comp = time.perf_counter()
            compiled = fsm_backend.compile(spec)
            compile_ms = (time.perf_counter() - t_comp) * 1000.0
            proc = GrammarLogitsProcessor(compiled.new_matcher())
            dummy_logits = torch.zeros(runner.tokenizer.vocab_size, device=device)
            t_mask = time.perf_counter()
            proc([], dummy_logits)
            torch.cuda.synchronize()
            mask_ms = (time.perf_counter() - t_mask) * 1000.0
            extra["fsm"] = (compile_ms, mask_ms)

        del runner
        gc.collect()
        torch.cuda.empty_cache()
        return {
            "load_s": load_s,
            "weight_gb": weight_gb,
            "alloc_gb": alloc_gb,
            "num_blocks": num_blocks,
            "rates": rates,
            "sigs": sigs,
            "extra": extra,
        }

    bf16_res = _eval_model("bf16", None)
    fp8_res = _eval_model("fp8", "fp8")

    for name, res in (("bf16", bf16_res), ("fp8 ", fp8_res)):
        row = (
            f"  {name}: weights={res['weight_gb']:.2f} GB, auto_kv_blocks={res['num_blocks']}, "
            f"conc1={res['rates'][1]:.1f} tok/s, conc8={res['rates'][8]:.1f} tok/s "
            f"(load={res['load_s']:.1f}s)"
        )
        _log(row)
        lines.append(row)

    # Token parity count between bf16 and fp8.
    for conc in (1, 8):
        same = sum(
            a == b for a, b in zip(bf16_res["sigs"][conc], fp8_res["sigs"][conc], strict=True)
        )
        row = f"  fp8 vs bf16 greedy exact sequence match at conc={conc}: {same}/{conc}"
        _log(row)
        lines.append(row)

    cold_ms, host_ms, cached_toks, host_cached = bf16_res["extra"]["host_offload"]
    row = (
        f"  HostBlockPool (512-tok prompt): cold_prefill={cold_ms:.2f} ms, "
        f"host_promote+tail={host_ms:.2f} ms ({cold_ms / host_ms:.2f}x), "
        f"promoted_tokens={cached_toks}/512, host_blocks_stored={host_cached}"
    )
    _log(row)
    lines.append(row)

    plain_ms, ng_ms, tau, rounds, n_toks = bf16_res["extra"]["ngram"]
    row = (
        f"  NgramProposer (48-tok copy): plain={plain_ms:.1f} ms, ngram={ng_ms:.1f} ms "
        f"({plain_ms / ng_ms:.2f}x), tau={tau:.2f} tok/round, rounds={rounds} for {n_toks} tok"
    )
    _log(row)
    lines.append(row)

    mtp_us = bf16_res["extra"]["mtp_us"]
    row = f"  LinearMtpHead single draft step ({_SINGLE_GPU_MODEL}, GPU): {mtp_us:.1f} us"
    _log(row)
    lines.append(row)

    comp_ms, mask_ms = bf16_res["extra"]["fsm"]
    row = (
        f"  PythonFSMBackend (152k vocab regex): compile={comp_ms:.1f} ms, "
        f"step_mask={mask_ms:.1f} ms"
    )
    _log(row)
    lines.append(row)

    elapsed = time.monotonic() - t0
    footer = f"\nSINGLE-GPU total container time: {elapsed:.1f} s"
    _log(footer)
    lines.append(footer)
    return "\n".join(lines)


def _nccl_worker(rank: int, world_size: int, port: int, result_queue: Any) -> None:
    import resource
    import tracemalloc

    import torch
    import torch.distributed as dist
    from torch import nn
    from torch.nn import functional

    from mini_infer.distributed import (
        ColumnParallelLinear,
        ExpertParallelDispatcher,
        ExpertPartition,
        ParallelTopology,
        RowParallelLinear,
        VocabParallelEmbedding,
        load_safetensors_streaming_with_tp,
        load_state_dict_with_tp,
        ring_attention_prefill,
        sync_dp_token_counts,
    )
    from mini_infer.distributed.group import destroy_distributed, init_distributed

    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    init_distributed(world_size, rank, backend="nccl", master_addr="127.0.0.1", master_port=port)
    try:
        topo = ParallelTopology.from_mesh(
            world_size,
            rank,
            tp_size=1,
            cp_size=1,
            dp_size=world_size,
            ep_size=world_size,
            create_groups=True,
        )
        cp_topo = ParallelTopology.from_mesh(
            world_size,
            rank,
            tp_size=1,
            cp_size=world_size,
            dp_size=1,
            ep_size=1,
            create_groups=True,
        )
        out: dict[str, Any] = {"rank": rank}

        # 1. 2-GPU NCCL ExpertParallelDispatcher + sync_dp_token_counts.
        torch.manual_seed(42)
        num_experts, hidden, inter, top_k = 8, 2048, 2048, 2
        gates = [
            nn.Linear(hidden, inter, bias=False, device=device, dtype=torch.bfloat16)
            for _ in range(num_experts)
        ]
        ups = [
            nn.Linear(hidden, inter, bias=False, device=device, dtype=torch.bfloat16)
            for _ in range(num_experts)
        ]
        downs = [
            nn.Linear(inter, hidden, bias=False, device=device, dtype=torch.bfloat16)
            for _ in range(num_experts)
        ]

        partition = ExpertPartition(
            num_experts=num_experts, ep_size=world_size, ep_rank=topo.ep_rank
        )
        dispatcher = ExpertParallelDispatcher(partition, ep_group=topo.ep_group)

        def _run_local(recv_h: torch.Tensor, local_ids: torch.Tensor) -> torch.Tensor:
            if recv_h.shape[0] == 0:
                return torch.empty_like(recv_h)
            res = torch.empty_like(recv_h)
            for le in range(partition.num_local_experts):
                mask = local_ids == le
                if not bool(mask.any()):
                    continue
                ge = partition.local_to_global(le)
                sub = recv_h[mask]
                res[mask] = downs[ge](functional.silu(gates[ge](sub)) * ups[ge](sub))
            return res

        def _ref_moe(x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
            acc = torch.zeros_like(x, dtype=torch.float32)
            for k_i in range(top_k):
                for e_id in range(num_experts):
                    mask = ids[:, k_i] == e_id
                    if not bool(mask.any()):
                        continue
                    sub = x[mask]
                    y = downs[e_id](functional.silu(gates[e_id](sub)) * ups[e_id](sub))
                    acc[mask] += y.float() * weights[mask, k_i : k_i + 1].float()
            return acc.to(x.dtype)

        # Balanced DP batch (64 tokens per rank).
        torch.manual_seed(100 + rank)
        x_ep = torch.randn(64, hidden, device=device, dtype=torch.bfloat16)
        topk_ids = torch.randint(0, num_experts, (64, top_k), device=device)
        topk_w = functional.softmax(
            torch.randn(64, top_k, device=device, dtype=torch.float32), dim=-1
        )

        with torch.inference_mode():
            dp_batch = sync_dp_token_counts(
                x_ep.shape[0], dp_size=topo.dp_size, dp_group=topo.dp_group, device=device
            )
            disp = dispatcher.dispatch(x_ep, topk_ids, topk_w)
            ep_out = dispatcher.combine(
                _run_local(disp.hidden_states, disp.local_expert_ids), disp.state
            )
            ref_out = _ref_moe(x_ep, topk_ids, topk_w)
            ep_err = float((ep_out - ref_out).abs().max().item())

            # Idle DP rank parity check (rank 0 has 64 tokens, rank 1 has 0 tokens).
            x_idle = (
                x_ep if rank == 0 else torch.empty((0, hidden), device=device, dtype=torch.bfloat16)
            )
            ids_idle = (
                topk_ids if rank == 0 else torch.empty((0, top_k), device=device, dtype=torch.long)
            )
            w_idle = (
                topk_w if rank == 0 else torch.empty((0, top_k), device=device, dtype=torch.float32)
            )
            dp_idle = sync_dp_token_counts(
                x_idle.shape[0], dp_size=topo.dp_size, dp_group=topo.dp_group, device=device
            )
            disp_i = dispatcher.dispatch(x_idle, ids_idle, w_idle)
            out_i = dispatcher.combine(
                _run_local(disp_i.hidden_states, disp_i.local_expert_ids), disp_i.state
            )
            idle_err = float((out_i - ref_out).abs().max().item()) if rank == 0 else 0.0

            def _ep_step() -> torch.Tensor:
                d = dispatcher.dispatch(x_ep, topk_ids, topk_w)
                return dispatcher.combine(_run_local(d.hidden_states, d.local_expert_ids), d.state)

            dist.barrier()
            ep_us = _cuda_median_us(_ep_step, warmup=5, iters=30)
            ref_us = _cuda_median_us(lambda: _ref_moe(x_ep, topk_ids, topk_w), warmup=5, iters=30)

        out["ep"] = {
            "dp_counts": dp_batch.per_rank_tokens,
            "dp_idle_counts": dp_idle.per_rank_tokens,
            "max_err": ep_err,
            "idle_err": idle_err,
            "ep_ms": ep_us / 1000.0,
            "single_ref_ms": ref_us / 1000.0,
        }

        # 2. 2-GPU NCCL Ring Attention CP=2 (FlashInfer fused LSE + async overlap, S=4096 & 8192).
        cp_results: dict[int, dict[str, float]] = {}
        for seq_len in (4096, 8192):
            torch.manual_seed(777 + seq_len)
            q_full = torch.randn(1, 28, seq_len, 128, device=device, dtype=torch.bfloat16)
            k_full = torch.randn(1, 4, seq_len, 128, device=device, dtype=torch.bfloat16)
            v_full = torch.randn(1, 4, seq_len, 128, device=device, dtype=torch.bfloat16)
            chunk = seq_len // world_size
            q_local = q_full[:, :, rank * chunk : (rank + 1) * chunk, :].contiguous()
            k_local = k_full[:, :, rank * chunk : (rank + 1) * chunk, :].contiguous()
            v_local = v_full[:, :, rank * chunk : (rank + 1) * chunk, :].contiguous()

            with torch.inference_mode():
                cp_out = ring_attention_prefill(
                    q_local,
                    k_local,
                    v_local,
                    cp_rank=cp_topo.cp_rank,
                    cp_size=cp_topo.cp_size,
                    cp_group=cp_topo.cp_group,
                    causal=True,
                )
                ref_full = functional.scaled_dot_product_attention(
                    q_full, k_full, v_full, is_causal=True, enable_gqa=True
                )
                ref_slice = ref_full[:, :, rank * chunk : (rank + 1) * chunk, :]
                cp_err = float((cp_out - ref_slice).abs().max().item())

                dist.barrier()
                cp_us = _cuda_median_us(
                    lambda ql=q_local, kl=k_local, vl=v_local: ring_attention_prefill(
                        ql,
                        kl,
                        vl,
                        cp_rank=cp_topo.cp_rank,
                        cp_size=cp_topo.cp_size,
                        cp_group=cp_topo.cp_group,
                        causal=True,
                    ),
                    warmup=5,
                    iters=20,
                )
                sdpa_us = _cuda_median_us(
                    lambda qf=q_full, kf=k_full, vf=v_full: functional.scaled_dot_product_attention(
                        qf, kf, vf, is_causal=True, enable_gqa=True
                    ),
                    warmup=5,
                    iters=20,
                )
            cp_results[seq_len] = {
                "max_err": cp_err,
                "cp_ms": cp_us / 1000.0,
                "full_sdpa_ms": sdpa_us / 1000.0,
            }
            del q_full, k_full, v_full, q_local, k_local, v_local
        out["cp"] = cp_results

        # 3. Streaming TP=2 loader peak host RAM vs full state_dict on real Qwen2.5-7B shards.
        if rank == 0:
            from mini_infer.models.loader import _resolve_local_dir, load_safetensors_state_dict

            ckpt_dir = _resolve_local_dir(_MODEL_NAME)

            class _Qwen2SliceProbe(nn.Module):
                """Holds real TP-sharded embed_tokens + layer 0 projections + lm_head."""

                def __init__(self) -> None:
                    super().__init__()
                    self.model = nn.Module()
                    self.model.embed_tokens = VocabParallelEmbedding(
                        152064, 3584, dtype=torch.bfloat16
                    )
                    layer0 = nn.Module()
                    attn = nn.Module()
                    attn.q_proj = ColumnParallelLinear(3584, 3584, bias=True, dtype=torch.bfloat16)
                    attn.k_proj = ColumnParallelLinear(3584, 512, bias=True, dtype=torch.bfloat16)
                    attn.v_proj = ColumnParallelLinear(3584, 512, bias=True, dtype=torch.bfloat16)
                    attn.o_proj = RowParallelLinear(3584, 3584, bias=False, dtype=torch.bfloat16)
                    mlp = nn.Module()
                    mlp.gate_proj = ColumnParallelLinear(
                        3584, 18944, bias=False, dtype=torch.bfloat16
                    )
                    mlp.up_proj = ColumnParallelLinear(
                        3584, 18944, bias=False, dtype=torch.bfloat16
                    )
                    mlp.down_proj = RowParallelLinear(18944, 3584, bias=False, dtype=torch.bfloat16)
                    layer0.self_attn = attn
                    layer0.mlp = mlp
                    self.model.layers = nn.ModuleList([layer0])
                    self.lm_head = ColumnParallelLinear(
                        3584, 152064, bias=False, dtype=torch.bfloat16
                    )

            def _rss_mb() -> float:
                return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

            gc.collect()
            tracemalloc.start()
            with torch.device("meta"):
                m_stream = _Qwen2SliceProbe()
            t_s = time.perf_counter()
            miss_s, _ = load_safetensors_streaming_with_tp(
                m_stream, ckpt_dir, target_device=device, dtype=torch.bfloat16
            )
            stream_s = time.perf_counter() - t_s
            _, stream_py_peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            rss_after_stream = _rss_mb()

            gc.collect()
            t_f = time.perf_counter()
            full_sd = load_safetensors_state_dict(str(ckpt_dir), device="cpu", dtype=torch.bfloat16)
            with torch.device("meta"):
                m_full = _Qwen2SliceProbe()
            miss_f, _ = load_state_dict_with_tp(m_full, full_sd, target_device=device)
            full_s = time.perf_counter() - t_f
            rss_after_full = _rss_mb()

            exact = all(
                torch.equal(p1, p2)
                for p1, p2 in zip(m_stream.parameters(), m_full.parameters(), strict=True)
            )
            del full_sd, m_stream, m_full
            out["loader"] = {
                "missing_stream": len(miss_s),
                "missing_full": len(miss_f),
                "exact_parity": exact,
                "stream_s": stream_s,
                "full_s": full_s,
                "rss_after_stream_gb": rss_after_stream / 1024.0,
                "rss_after_full_gb": rss_after_full / 1024.0,
                "stream_py_peak_mb": stream_py_peak / (1024**2),
            }

        dist.barrier()
        result_queue.put(out)
    finally:
        destroy_distributed()


@app.function(
    image=image,
    gpu="L4:2",
    timeout=_TIMEOUT_S,
    secrets=_SECRETS,
    volumes={"/root/.cache/huggingface": _HF_CACHE},
)
def bench_multi_gpu() -> str:
    import socket

    import torch
    import torch.multiprocessing as mp

    t0 = time.monotonic()
    n_gpus = torch.cuda.device_count()
    header = f"MULTI-GPU 2x L4: count={n_gpus} name={torch.cuda.get_device_name(0)}"
    _log(header)
    assert n_gpus >= 2, f"expected 2 GPUs, got {n_gpus}"

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    mp.spawn(_nccl_worker, args=(2, port, q), nprocs=2, join=True)
    results = sorted([q.get(), q.get()], key=lambda d: d["rank"])

    lines = [header, ""]
    ep0, ep1 = results[0]["ep"], results[1]["ep"]
    lines.append(
        "## 5. 2-GPU NCCL ExpertParallelDispatcher + DP-Attention (E=8, H=2048, top_k=2, T=64/rank)"
    )
    lines.append(
        f"  dp_counts={ep0['dp_counts']}, idle_dp_counts={ep0['dp_idle_counts']}, "
        f"max_err=(r0:{ep0['max_err']:.2e}, r1:{ep1['max_err']:.2e}), "
        f"idle_err={ep0['idle_err']:.2e}"
    )
    lines.append(
        f"  EP-2 NCCL={ep0['ep_ms']:.3f} ms vs single-GPU ref={ep0['single_ref_ms']:.3f} ms"
    )
    lines.append("")

    cp0, cp1 = results[0]["cp"], results[1]["cp"]
    lines.append("## 6. 2-GPU NCCL Ring Attention CP=2 (FlashInfer LSE, Hq=28, Hkv=4, D=128)")
    for seq_len in sorted(cp0.keys()):
        c0, c1 = cp0[seq_len], cp1[seq_len]
        lines.append(
            f"  S={seq_len}: max_err=(r0:{c0['max_err']:.2e}, r1:{c1['max_err']:.2e}), "
            f"ring_cp2={c0['cp_ms']:.3f} ms vs full_sdpa={c0['full_sdpa_ms']:.3f} ms "
            f"({c0['full_sdpa_ms'] / c0['cp_ms']:.2f}x)"
        )
    lines.append("")

    ld = results[0]["loader"]
    lines.append(
        "## 7. TP=2 load_safetensors_streaming_with_tp vs load_state_dict_with_tp (Qwen2.5-7B)"
    )
    lines.append(
        f"  exact_parity={ld['exact_parity']}, "
        f"missing=(stream:{ld['missing_stream']}, full:{ld['missing_full']})"
    )
    lines.append(
        f"  time: streaming={ld['stream_s']:.2f} s vs full_state_dict={ld['full_s']:.2f} s "
        f"({ld['full_s'] / ld['stream_s']:.2f}x faster)"
    )
    lines.append(
        f"  peak host RSS: streaming={ld['rss_after_stream_gb']:.2f} GB vs "
        f"full_state_dict={ld['rss_after_full_gb']:.2f} GB"
    )
    lines.append(f"\nMULTI-GPU total container time: {time.monotonic() - t0:.1f} s")
    report = "\n".join(lines)
    _log(report)
    return report


@app.local_entrypoint()
def main(suite: str = "both") -> None:
    if suite == "e2e":
        print("\n================ SINGLE-GPU L4 E2E REPORT ================")
        print(bench_single_gpu.remote(skip_micro=True))
        return
    if suite in ("both", "single"):
        print("\n================ SINGLE-GPU L4 REPORT ================")
        print(bench_single_gpu.remote())
    if suite in ("both", "multi"):
        print("\n================ MULTI-GPU 2x L4 REPORT ================")
        print(bench_multi_gpu.remote())
