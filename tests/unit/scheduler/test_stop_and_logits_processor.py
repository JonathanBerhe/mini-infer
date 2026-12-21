"""End-to-end CPU tests for stop sequences, logits processors, and `prompt_token_ids`."""

from __future__ import annotations

from collections.abc import Sequence

import pytest
import torch

from mini_infer.engine.model_runner import ModelRunner
from mini_infer.engine.sampler import SamplingParams
from mini_infer.engine.state_cache_generator import StateCacheGenerator
from mini_infer.models.deepseek_v4.deepseek_v4 import DeepseekV4Config, DeepseekV4ForCausalLM
from mini_infer.scheduler import ContinuousScheduler, Request, StateCacheContinuousScheduler
from mini_infer.workers import PDScheduler
from tests.unit._dspark_doubles import CharTokenizer, micro_setup


def _force_letters(target: str):
    """Build a stateful logits processor that emits lowercase `target` under `CharTokenizer`.

    `CharTokenizer.decode` maps token id `i` to `chr(97 + (i % 26))`, so
    `ord(ch) - ord('a')` is in `[0, 25]` and round-trips cleanly within VOCAB=64.
    """
    target_ids = [ord(ch) - ord("a") for ch in target]

    def _proc(generated_ids: Sequence[int], logits: torch.Tensor) -> torch.Tensor:
        idx = len(generated_ids)
        token_id = target_ids[idx] if idx < len(target_ids) else 25
        logits.fill_(float("-inf"))
        logits[token_id] = 10.0
        return logits

    return _proc


def _make_paged_runner(seed: int = 0) -> ModelRunner:
    micro, _ = micro_setup(seed=seed)
    return ModelRunner(micro._model, CharTokenizer(), "cpu", micro.block_pool)  # type: ignore[arg-type]


@pytest.mark.parametrize("async_sampling", [False, True])
def test_continuous_scheduler_stop_sequence_and_logits_processor(async_sampling: bool) -> None:
    runner = _make_paged_runner(seed=1)
    scheduler = ContinuousScheduler(runner, async_sampling=async_sampling)
    scheduler.start()
    try:
        req = Request(
            prompt="hello",
            sampling_params=SamplingParams(
                temperature=0.0,
                stop=("end",),
                logits_processors=(_force_letters("abcendxyz"),),
            ),
            max_tokens=12,
        )
        steps = list(scheduler.stream(req))
    finally:
        scheduler.stop()

    text = "".join(step.text for step in steps if step.finish_reason is None)
    assert text == "abc"
    assert steps[-1].finish_reason == "stop"


@pytest.mark.parametrize("async_sampling", [False, True])
def test_continuous_scheduler_flushes_partial_stop_prefix_on_length(async_sampling: bool) -> None:
    runner = _make_paged_runner(seed=2)
    scheduler = ContinuousScheduler(runner, async_sampling=async_sampling)
    scheduler.start()
    try:
        req = Request(
            prompt="hello",
            sampling_params=SamplingParams(
                temperature=0.0,
                stop=("end",),
                logits_processors=(_force_letters("aben"),),
            ),
            max_tokens=4,
        )
        result = scheduler.run(req)
    finally:
        scheduler.stop()

    assert result.text == "aben"
    assert result.finish_reason == "length"


def test_continuous_scheduler_uses_explicit_prompt_token_ids() -> None:
    runner = _make_paged_runner(seed=3)
    scheduler = ContinuousScheduler(runner, async_sampling=False)
    scheduler.start()
    try:
        result = scheduler.run(
            Request(
                prompt="",
                prompt_token_ids=(1, 2, 3),
                sampling_params=SamplingParams(
                    temperature=0.0,
                    logits_processors=(_force_letters("ok"),),
                ),
                max_tokens=2,
            )
        )
    finally:
        scheduler.stop()

    assert result.prompt_tokens == 3
    assert result.text == "ok"


def test_state_cache_scheduler_stop_sequence_and_prompt_token_ids() -> None:
    cfg = DeepseekV4Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        q_lora_rank=32,
        kv_head_dim=32,
        rope_head_dim=8,
        o_num_groups=2,
        o_lora_rank=32,
        window_size=8,
        compress_ratios=(4, 8),
        index_num_heads=2,
        index_head_dim=16,
        index_top_k=2,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        tie_word_embeddings=False,
    )
    torch.manual_seed(0)
    model = DeepseekV4ForCausalLM(cfg).eval()
    scheduler = StateCacheContinuousScheduler(
        StateCacheGenerator(model, CharTokenizer()),  # type: ignore[arg-type]
        max_batch_size=2,
        max_seq_len=32,
    )
    scheduler.start()
    try:
        result = scheduler.run(
            Request(
                prompt="",
                prompt_token_ids=(1, 2),
                sampling_params=SamplingParams(
                    temperature=0.0,
                    stop=("zz",),
                    logits_processors=(_force_letters("yeszzno"),),
                ),
                max_tokens=10,
            )
        )
    finally:
        scheduler.stop()

    assert result.prompt_tokens == 2
    assert result.text == "yes"
    assert result.finish_reason == "stop"


def test_pd_scheduler_stop_sequence_and_logits_processor() -> None:
    runner = _make_paged_runner(seed=4)
    scheduler = PDScheduler(runner, mode="serial")
    scheduler.start()
    try:
        result = scheduler.run(
            Request(
                prompt="",
                prompt_token_ids=(1, 2),
                sampling_params=SamplingParams(
                    temperature=0.0,
                    stop=("end",),
                    logits_processors=(_force_letters("hiendzz"),),
                ),
                max_tokens=8,
            )
        )
    finally:
        scheduler.stop()

    assert result.text == "hi"
    assert result.finish_reason == "stop"
