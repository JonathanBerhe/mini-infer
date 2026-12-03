"""CPU unit tests for native Multi-Token Prediction (MTP) speculative proposing."""

from __future__ import annotations

import pytest
import torch

from mini_infer.engine.mtp_proposer import LinearMtpHead, MtpProposer
from mini_infer.engine.sampler import SamplingParams
from mini_infer.scheduler import ContinuousScheduler, Request
from tests.unit._dspark_doubles import HIDDEN, micro_setup


def _run_batch(
    scheduler: ContinuousScheduler,
    prompts: list[str],
    *,
    max_tokens: int,
    temperature: float = 0.0,
) -> list[tuple[list[int], int]]:
    scheduler.start()
    try:
        handles = [
            scheduler.submit(
                Request(
                    prompt=prompt,
                    sampling_params=SamplingParams(temperature=temperature),
                    max_tokens=max_tokens,
                )
            )
            for prompt in prompts
        ]
        results = [h.wait() for h in handles]
    finally:
        scheduler.stop()
    return [
        (r.tokens, r.spec_summary.drafter_forwards if r.spec_summary is not None else 0)
        for r in results
    ]


def test_mtp_proposer_greedy_exact_parity_with_plain_scheduler() -> None:
    micro_plain, _ = micro_setup(seed=5)
    micro_mtp, _ = micro_setup(seed=5)

    torch.manual_seed(17)
    head = LinearMtpHead(
        HIDDEN,
        embed_tokens=micro_mtp._model.model.embed_tokens,
        lm_head=micro_mtp._model.lm_head,
    ).eval()
    assert head.embed_tokens is micro_mtp._model.model.embed_tokens
    assert head.lm_head is micro_mtp._model.lm_head

    proposer = MtpProposer(head, tap_layer=3, num_speculative_tokens=3)
    plain_sched = ContinuousScheduler(micro_plain, chunk_size=4, async_sampling=False)  # type: ignore[arg-type]
    mtp_sched = ContinuousScheduler(
        micro_mtp,  # type: ignore[arg-type]
        chunk_size=4,
        proposer=proposer,
        async_sampling=False,
    )

    prompts = ["hello world!", "second prompt here"]
    plain_out = _run_batch(plain_sched, prompts, max_tokens=12, temperature=0.0)
    mtp_out = _run_batch(mtp_sched, prompts, max_tokens=12, temperature=0.0)

    assert [toks for toks, _ in mtp_out] == [toks for toks, _ in plain_out]
    assert all(len(toks) == 12 for toks, _ in mtp_out)
    assert all(forwards > 0 for _, forwards in mtp_out)


def test_mtp_proposer_stochastic_rejection_sampling_and_fallback() -> None:
    micro, _ = micro_setup(seed=9)
    torch.manual_seed(23)
    head = LinearMtpHead(
        HIDDEN,
        embed_tokens=micro._model.model.embed_tokens,
        lm_head=micro._model.lm_head,
    ).eval()
    proposer = MtpProposer(head, tap_layer=3, num_speculative_tokens=2)

    assert proposer.init_state([1, 2], SamplingParams(top_k=5)) is None
    assert proposer.init_state([1, 2], SamplingParams(top_p=0.9)) is None
    assert (
        proposer.init_state(
            [1, 2],
            SamplingParams(logits_processors=(lambda _ids, logits: logits,)),
        )
        is None
    )

    sched = ContinuousScheduler(micro, proposer=proposer, async_sampling=False)  # type: ignore[arg-type]
    outputs = _run_batch(sched, ["stochastic decode"], max_tokens=10, temperature=0.8)
    tokens, drafter_forwards = outputs[0]
    assert len(tokens) == 10
    assert drafter_forwards > 0


def test_mtp_proposer_validation_errors() -> None:
    micro, _ = micro_setup(seed=1)
    head = LinearMtpHead(
        HIDDEN,
        embed_tokens=micro._model.model.embed_tokens,
        lm_head=micro._model.lm_head,
    )
    with pytest.raises(ValueError, match="num_speculative_tokens"):
        MtpProposer(head, tap_layer=0, num_speculative_tokens=0)
    with pytest.raises(ValueError, match="tap_layer"):
        MtpProposer(head, tap_layer=-1, num_speculative_tokens=2)
