"""Scheduler tests for `DraftProposer` and `NgramProposer` in `ContinuousScheduler`."""

from __future__ import annotations

import pytest
import torch

from mini_infer.cache.block_pool import BlockPool
from mini_infer.cache.paged_kv_cache import PagedKVCache
from mini_infer.cache.prefix_cache import PrefixCache
from mini_infer.engine.model_runner import ModelRunner
from mini_infer.engine.ngram_proposer import NgramProposer
from mini_infer.engine.sampler import SamplingParams
from mini_infer.scheduler import ContinuousScheduler, Request
from tests.unit._dspark_doubles import VOCAB, CharTokenizer, micro_setup
from tests.unit._oom_injection import MidAppendOom


class _EchoRunner:
    """Scripted runner with `supports_hidden_state_taps = False` that cycles through a pattern."""

    supports_hidden_state_taps = False

    def __init__(self, pattern: list[int], *, prefix_cache: bool = False) -> None:
        pc = PrefixCache(block_size=8) if prefix_cache else None
        self.block_pool = BlockPool(
            num_blocks=64,
            block_size=8,
            num_layers=1,
            num_kv_heads=1,
            head_dim=8,
            dtype=torch.float32,
            device="cpu",
            attention_backend="torch",
            prefix_cache=pc,
        )
        self.tokenizer = CharTokenizer()
        self._pattern = pattern
        self.forwards = 0

    def forward_step_packed(
        self,
        cache: PagedKVCache,
        packed_input_ids: list[int],
        cu_seqlens_q: list[int],
        position_offsets: list[int],
    ) -> torch.Tensor:
        del position_offsets
        self.forwards += 1
        total_q = len(packed_input_ids)
        zeros = torch.zeros((total_q, 1, 8), dtype=torch.float32)
        cache.append_kv_packed(
            zeros, zeros.clone(), torch.tensor(cu_seqlens_q, dtype=torch.int32), 0
        )
        logits = torch.full((1, total_q, VOCAB), -10.0)
        for row, tok in enumerate(packed_input_ids):
            idx = self._pattern.index(tok) if tok in self._pattern else 0
            nxt = self._pattern[(idx + 1) % len(self._pattern)]
            logits[0, row, nxt] = 10.0
        return logits


def test_constructor_rejects_both_dspark_and_proposer() -> None:
    micro, drafter = micro_setup(seed=0)
    from mini_infer.engine.dspark import DSparkSpec

    with pytest.raises(ValueError, match="not both"):
        ContinuousScheduler(
            micro,  # type: ignore[arg-type]
            dspark=DSparkSpec(drafter),
            proposer=NgramProposer(),
        )


def test_ngram_matches_plain_greedy_bit_for_bit_on_micro_qwen3() -> None:
    prompts = (
        "abcde abcde abcde",
        "the quick brown fox the quick",
        "hello world hello",
    )
    plain_micro, _ = micro_setup(seed=5)
    plain_runner = ModelRunner(
        plain_micro._model,
        CharTokenizer(),
        "cpu",
        plain_micro.block_pool,  # type: ignore[arg-type]
    )
    plain = ContinuousScheduler(plain_runner, chunk_size=8, async_sampling=False)
    plain.start()
    try:
        expected = [
            plain.submit(Request(prompt=p, sampling_params=SamplingParams(), max_tokens=10)).wait()
            for p in prompts
        ]
    finally:
        plain.stop()

    spec_micro, _ = micro_setup(seed=5)
    spec_runner = ModelRunner(
        spec_micro._model,
        CharTokenizer(),
        "cpu",
        spec_micro.block_pool,  # type: ignore[arg-type]
    )
    spec = ContinuousScheduler(
        spec_runner,
        chunk_size=8,
        proposer=NgramProposer(num_speculative_tokens=4, min_ngram_size=2, max_ngram_size=4),
        async_sampling=False,
    )
    spec.start()
    try:
        handles = [
            spec.submit(Request(prompt=p, sampling_params=SamplingParams(), max_tokens=10))
            for p in prompts
        ]
        got = [h.wait() for h in handles]
    finally:
        spec.stop()

    assert [r.tokens for r in got] == [r.tokens for r in expected]
    assert [r.finish_reason for r in got] == [r.finish_reason for r in expected]
    assert all(r.spec_summary is not None and r.spec_summary.drafter_forwards == 0 for r in got)


def test_ngram_achieves_high_acceptance_without_hidden_state_taps() -> None:
    pattern = [1, 2, 3, 4, 5, 6]
    prompt_ids = tuple(pattern * 2)  # prompt already contains every transition

    plain_runner = _EchoRunner(pattern)
    plain = ContinuousScheduler(plain_runner, async_sampling=False)  # type: ignore[arg-type]
    plain.start()
    try:
        expected = plain.run(
            Request(
                prompt="",
                prompt_token_ids=prompt_ids,
                sampling_params=SamplingParams(),
                max_tokens=16,
            )
        )
    finally:
        plain.stop()

    spec_runner = _EchoRunner(pattern)
    spec = ContinuousScheduler(
        spec_runner,  # type: ignore[arg-type]
        proposer=NgramProposer(num_speculative_tokens=4, min_ngram_size=2, max_ngram_size=4),
        async_sampling=False,
    )
    spec.start()
    try:
        got = spec.run(
            Request(
                prompt="",
                prompt_token_ids=prompt_ids,
                sampling_params=SamplingParams(),
                max_tokens=16,
            )
        )
    finally:
        spec.stop()

    assert got.tokens == expected.tokens
    assert got.spec_summary is not None
    assert got.spec_summary.tau > 3.0
    assert spec_runner.forwards < plain_runner.forwards


def test_ngram_works_with_prefix_cache_and_mixed_plain_requests() -> None:
    pattern = [1, 2, 3, 4, 5, 6, 7, 8]
    shared_prefix = tuple(pattern * 2)
    runner = _EchoRunner(pattern, prefix_cache=True)
    sched = ContinuousScheduler(
        runner,  # type: ignore[arg-type]
        proposer=NgramProposer(num_speculative_tokens=3, min_ngram_size=2, max_ngram_size=3),
        async_sampling=False,
    )
    sched.start()
    try:
        first = sched.run(
            Request(
                prompt="",
                prompt_token_ids=(*shared_prefix, 1, 2),
                sampling_params=SamplingParams(temperature=0.0),
                max_tokens=10,
            )
        )
        # Second request hits the prefix cache; third forces plain path via top_k.
        h_cached = sched.submit(
            Request(
                prompt="",
                prompt_token_ids=(*shared_prefix, 1, 2),
                sampling_params=SamplingParams(temperature=0.0),
                max_tokens=10,
            )
        )
        h_plain = sched.submit(
            Request(
                prompt="",
                prompt_token_ids=(*shared_prefix, 1, 2),
                sampling_params=SamplingParams(temperature=0.0, top_k=1),
                max_tokens=10,
            )
        )
        second = h_cached.wait()
        plain = h_plain.wait()
    finally:
        sched.stop()

    assert second.tokens == first.tokens
    assert plain.tokens == first.tokens
    assert first.spec_summary is not None and first.spec_summary.accepted > 0
    assert second.spec_summary is not None and second.spec_summary.accepted > 0
    assert plain.spec_summary is None


def test_ngram_recovers_from_mid_step_oom() -> None:
    import queue

    from mini_infer.exceptions import OutOfMemoryError
    from mini_infer.scheduler.request_state import RequestState, RunningRequest

    pattern = [1, 2, 3, 4, 5, 6]
    # 16 tokens fills two 8-token blocks exactly, so the first verify step allocates a new block.
    prompt_ids = tuple((pattern * 3)[:16])
    runner = _EchoRunner(pattern)
    sched = ContinuousScheduler(
        runner,  # type: ignore[arg-type]
        proposer=NgramProposer(num_speculative_tokens=3, min_ngram_size=2, max_ngram_size=3),
        async_sampling=False,
    )
    r1 = RunningRequest(
        request=Request(
            prompt="",
            prompt_token_ids=prompt_ids,
            sampling_params=SamplingParams(),
            max_tokens=10,
        ),
        output_queue=queue.Queue(maxsize=64),
    )
    r2 = RunningRequest(
        request=Request(
            prompt="",
            prompt_token_ids=prompt_ids,
            sampling_params=SamplingParams(),
            max_tokens=10,
        ),
        output_queue=queue.Queue(maxsize=64),
    )
    sched._waiting.put(r1)
    sched._waiting.put(r2)

    sched._step()  # prefill both
    oom = MidAppendOom(runner.block_pool, lambda: sched._batched_cache)
    oom.arm()
    with pytest.raises(OutOfMemoryError):
        sched._step()
    assert oom.fired
    sched._preempt_on_oom()
    assert r2.state == RequestState.DONE and r2.finish_reason == "cancelled"
    assert r1.state == RequestState.DECODING

    for _ in range(30):
        if r1.state == RequestState.DONE:
            break
        sched._step()
    sched._reap_done()
    assert r1.state == RequestState.DONE and r1.finish_reason == "length"
    assert len(r1.tokens_generated) == 10
    assert runner.block_pool.num_free_blocks == runner.block_pool.num_blocks
