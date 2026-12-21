"""Scheduler tests for recompute preemption, swap preemption, and tier-2 prefix caching."""

from __future__ import annotations

import queue

import pytest

from mini_infer.cache.block_pool import BlockPool
from mini_infer.cache.host_block_pool import HostBlockPool
from mini_infer.cache.prefix_cache import PrefixCache
from mini_infer.engine.model_runner import ModelRunner
from mini_infer.engine.sampler import SamplingParams
from mini_infer.exceptions import OutOfMemoryError
from mini_infer.scheduler import ContinuousScheduler, Request
from mini_infer.scheduler.request_state import RequestState, RunningRequest
from tests.unit._dspark_doubles import CharTokenizer, micro_setup
from tests.unit._oom_injection import MidAppendOom


def _make_micro_runner(
    seed: int = 0,
    *,
    num_blocks: int = 32,
    block_size: int = 4,
    prefix_cache: bool = False,
    host_blocks: int = 0,
) -> ModelRunner:
    micro, _ = micro_setup(seed=seed)
    pc = PrefixCache(block_size=block_size) if prefix_cache else None
    dims = micro._model.kv_cache_dims
    pool = BlockPool(
        num_blocks=num_blocks,
        block_size=block_size,
        num_layers=dims.num_layers,
        num_kv_heads=dims.num_kv_heads,
        head_dim=dims.head_dim,
        dtype=next(micro._model.parameters()).dtype,
        device="cpu",
        prefix_cache=pc,
        attention_backend="torch",
    )
    if host_blocks > 0:
        pool.attach_host_pool(HostBlockPool.for_device_pool(pool, num_blocks=host_blocks))
    return ModelRunner(micro._model, CharTokenizer(), "cpu", pool)  # type: ignore[arg-type]


def _enqueue(sched: ContinuousScheduler, prompt: str, max_tokens: int) -> RunningRequest:
    req = RunningRequest(
        request=Request(prompt=prompt, sampling_params=SamplingParams(), max_tokens=max_tokens),
        output_queue=queue.Queue(maxsize=128),
    )
    sched._waiting.put(req)
    return req


def _drain_text(req: RunningRequest) -> str:
    parts: list[str] = []
    while True:
        step = req.output_queue.get_nowait()
        if step.finish_reason is not None:
            return "".join(parts)
        parts.append(step.text)


def test_swap_mode_requires_host_pool() -> None:
    runner = _make_micro_runner(seed=0, host_blocks=0)
    with pytest.raises(ValueError, match="HostBlockPool"):
        ContinuousScheduler(runner, preemption_mode="swap")


@pytest.mark.parametrize("mode", ["recompute", "swap"])
def test_preemption_modes_recover_bit_exact_tokens_after_mid_step_oom(mode: str) -> None:
    # 1. Baseline run with no OOM for bit-exact reference tokens.
    base_runner = _make_micro_runner(seed=9, num_blocks=32, block_size=4)
    base = ContinuousScheduler(base_runner, async_sampling=False)
    base.start()
    try:
        ref_a = base.run(Request(prompt="abcd", sampling_params=SamplingParams(), max_tokens=8))
        ref_b = base.run(Request(prompt="efgh", sampling_params=SamplingParams(), max_tokens=8))
    finally:
        base.stop()

    # 2. Force a mid-step OOM on the first decode step that allocates a new block.
    runner = _make_micro_runner(
        seed=9,
        num_blocks=32,
        block_size=4,
        host_blocks=16 if mode == "swap" else 0,
    )
    sched = ContinuousScheduler(
        runner,
        async_sampling=False,
        preemption_mode=mode,  # type: ignore[arg-type]
    )
    ra = _enqueue(sched, "abcd", max_tokens=8)
    rb = _enqueue(sched, "efgh", max_tokens=8)

    sched._step()  # prefill both (4 tokens = 1 full block each)
    oom = MidAppendOom(runner.block_pool, lambda: sched._batched_cache)
    oom.arm()
    with pytest.raises(OutOfMemoryError):
        sched._step()
    assert oom.fired
    sched._preempt_on_oom()

    # rb (youngest) was preempted into `_preempted`, not cancelled.
    assert rb.finish_reason is None
    assert len(sched._preempted) == 1
    if mode == "swap":
        assert rb.swapped_slot is not None
        assert runner.block_pool.host_pool is not None
        assert runner.block_pool.host_pool.swap_out_count > 0

    for _ in range(40):
        if ra.state == RequestState.DONE and rb.state == RequestState.DONE:
            break
        sched._step()
    sched._reap_done()

    assert ra.finish_reason == "length"
    assert rb.finish_reason == "length"
    assert ra.tokens_generated == ref_a.tokens
    assert rb.tokens_generated == ref_b.tokens
    assert _drain_text(ra) == ref_a.text
    assert _drain_text(rb) == ref_b.text
    assert len(rb.prompt_token_ids) == ref_b.prompt_tokens
    assert runner.block_pool.num_free_blocks == runner.block_pool.num_blocks
    if mode == "swap":
        host_pool = runner.block_pool.host_pool
        assert host_pool is not None
        assert host_pool.swap_in_count > 0
        assert host_pool.num_free_blocks == host_pool.num_blocks


def test_single_request_oom_still_cancels_under_swap_and_recompute() -> None:
    runner = _make_micro_runner(seed=1, num_blocks=16, block_size=4, host_blocks=8)
    sched = ContinuousScheduler(runner, async_sampling=False, preemption_mode="swap")
    ra = _enqueue(sched, "abcd", max_tokens=6)
    sched._step()  # prefill

    def _always_oom() -> int:
        raise OutOfMemoryError("forced single-request OOM")

    runner.block_pool.allocate = _always_oom  # type: ignore[method-assign]
    with pytest.raises(OutOfMemoryError):
        sched._step()
    sched._preempt_on_oom()
    assert ra.state == RequestState.DONE
    assert ra.finish_reason == "cancelled"
    assert runner.block_pool.num_free_blocks == runner.block_pool.num_blocks


def test_cancel_while_swapped_frees_host_blocks() -> None:
    runner = _make_micro_runner(seed=2, num_blocks=16, block_size=4, host_blocks=8)
    sched = ContinuousScheduler(runner, async_sampling=False, preemption_mode="swap")
    ra = _enqueue(sched, "abcd", max_tokens=6)
    rb = _enqueue(sched, "efgh", max_tokens=6)
    sched._step()
    oom = MidAppendOom(runner.block_pool, lambda: sched._batched_cache)
    oom.arm()
    with pytest.raises(OutOfMemoryError):
        sched._step()
    sched._preempt_on_oom()
    assert rb.swapped_slot is not None
    rb.cancel_event.set()
    sched._admit_waiting()
    sched._reap_done()
    assert rb.finish_reason == "cancelled"
    host_pool = runner.block_pool.host_pool
    assert host_pool is not None
    assert host_pool.num_free_blocks == host_pool.num_blocks
    # Clean up ra too.
    ra.cancel_event.set()
    sched._cancel_pending()
    sched._reap_done()


def test_tier2_prefix_offload_matches_no_cache_bit_for_bit_in_scheduler() -> None:
    prompt_a = "abcdefghij"  # 10 tokens -> 2 full blocks (8 tokens) + 2 tail tokens
    prompt_a2 = "abcdefghxy"  # shares the first 8 tokens (2 blocks) with prompt_a

    # Reference without prefix caching.
    ref_runner = _make_micro_runner(seed=15, num_blocks=16, block_size=4, prefix_cache=False)
    ref_sched = ContinuousScheduler(ref_runner, async_sampling=False)
    ref_sched.start()
    try:
        expected = ref_sched.run(
            Request(prompt=prompt_a2, sampling_params=SamplingParams(), max_tokens=6)
        )
    finally:
        ref_sched.stop()

    # Tiny 4-block GPU pool + 8-block host pool: prompt_a caches 2 blocks; prompt_b
    # (12 tokens + 2 decode = 4 blocks) evicts both of A's cached blocks to host RAM.
    prompt_b_long = "mnopqrstuvwx"
    runner = _make_micro_runner(
        seed=15, num_blocks=4, block_size=4, prefix_cache=True, host_blocks=8
    )
    sched = ContinuousScheduler(runner, decode_headroom_blocks=1, async_sampling=False)
    sched.start()
    try:
        sched.run(Request(prompt=prompt_a, sampling_params=SamplingParams(), max_tokens=2))
        sched.run(Request(prompt=prompt_b_long, sampling_params=SamplingParams(), max_tokens=2))
        got = sched.run(Request(prompt=prompt_a2, sampling_params=SamplingParams(), max_tokens=6))
    finally:
        sched.stop()

    host_pool = runner.block_pool.host_pool
    assert host_pool is not None
    assert host_pool.offload_count >= 2
    assert host_pool.promote_count >= 2
    assert got.tokens == expected.tokens
    assert got.text == expected.text
