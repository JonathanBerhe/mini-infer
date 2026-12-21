"""Unit tests for `NgramProposer` and `verify_proposal`."""

from __future__ import annotations

import math

import pytest
import torch

from mini_infer.engine.ngram_proposer import NgramProposer
from mini_infer.engine.proposer import verify_proposal
from mini_infer.engine.sampler import SamplingParams


def test_ngram_proposer_validation() -> None:
    with pytest.raises(ValueError, match="num_speculative_tokens"):
        NgramProposer(num_speculative_tokens=0)
    with pytest.raises(ValueError, match="min_ngram_size"):
        NgramProposer(min_ngram_size=0)
    with pytest.raises(ValueError, match="max_ngram_size"):
        NgramProposer(min_ngram_size=4, max_ngram_size=2)


def test_ngram_prefers_longest_suffix_match() -> None:
    proposer = NgramProposer(num_speculative_tokens=3, min_ngram_size=2, max_ngram_size=3)
    state = proposer.init_state([], SamplingParams())
    assert state is not None
    # 3-gram (1, 2, 3) -> [9, 8, 7]; later 2-gram (2, 3) -> [5, 6].
    prompt = [1, 2, 3, 9, 8, 7, 2, 3, 5, 6, 1, 2, 3]
    proposal = proposer.draft(
        state,
        prompt_token_ids=prompt,
        generated_ids=[],
        anchor=3,
        start=len(prompt),
        max_draft=3,
        temperature=0.0,
    )
    assert proposal.tokens == [9, 8, 7]
    assert proposal.draft_probs is None
    assert proposal.ran_drafter_forward is False


def test_ngram_prefers_most_recent_match_and_is_idempotent() -> None:
    proposer = NgramProposer(num_speculative_tokens=2, min_ngram_size=2, max_ngram_size=2)
    state = proposer.init_state([], SamplingParams())
    assert state is not None
    # (1, 2) appears twice before the tail: first followed by [3, 4], then by [7, 8].
    prompt = [1, 2, 3, 4, 1, 2, 7, 8, 1]
    generated = [2]
    first = proposer.draft(
        state,
        prompt_token_ids=prompt,
        generated_ids=generated,
        anchor=2,
        start=len(prompt) + 1,
        max_draft=2,
        temperature=0.0,
    )
    second = proposer.draft(
        state,
        prompt_token_ids=prompt,
        generated_ids=generated,
        anchor=2,
        start=len(prompt) + 1,
        max_draft=2,
        temperature=0.0,
    )
    assert first.tokens == [7, 8]
    assert second.tokens == [7, 8]


def test_ngram_never_matches_tail_against_itself_and_indexes_generated_tokens() -> None:
    proposer = NgramProposer(num_speculative_tokens=3, min_ngram_size=2, max_ngram_size=3)
    state = proposer.init_state([], SamplingParams())
    assert state is not None
    empty = proposer.draft(
        state,
        prompt_token_ids=[1, 2, 3],
        generated_ids=[],
        anchor=3,
        start=3,
        max_draft=3,
        temperature=0.0,
    )
    assert empty.tokens == []

    # Repeat a span inside generated_ids so the matcher picks it up across steps.
    matched = proposer.draft(
        state,
        prompt_token_ids=[1, 2, 3],
        generated_ids=[4, 5, 6, 7, 4, 5],
        anchor=5,
        start=9,
        max_draft=3,
        temperature=0.0,
    )
    assert matched.tokens == [6, 7, 4]


def test_verify_proposal_greedy_and_empty_offered() -> None:
    # Target argmax at positions [0, 1, 2, 3] is [10, 11, 99, 13].
    logits = torch.zeros(1, 4, 100)
    for pos, tok in enumerate((10, 11, 99, 13)):
        logits[0, pos, tok] = 10.0

    assert verify_proposal(logits, offered=[10, 11, 12], draft_probs=None, temperature=0.0) == (
        2,
        99,
    )
    assert verify_proposal(logits, offered=[10, 11, 99], draft_probs=None, temperature=0.0) == (
        3,
        13,
    )
    assert verify_proposal(logits[:, :1, :], offered=[], draft_probs=None, temperature=0.0) == (
        0,
        10,
    )


def test_verify_proposal_one_hot_rejection_sampling_preserves_target_distribution() -> None:
    """One-hot rejection sampling (`draft_probs=None`) matches exact target softmax."""
    torch.manual_seed(0)
    # Target probs over 3 tokens: [0.2, 0.5, 0.3].
    target = torch.tensor([0.2, 0.5, 0.3])
    row = torch.log(target)
    logits = torch.stack([row, row], dim=0).unsqueeze(0)  # (1, 2, 3)

    counts = [0, 0, 0]
    draws = 6000
    for _ in range(draws):
        accepted, bonus = verify_proposal(logits, offered=[0], draft_probs=None, temperature=1.0)
        first_emitted = 0 if accepted == 1 else bonus
        counts[first_emitted] += 1

    for idx, expected_p in enumerate(target.tolist()):
        assert counts[idx] / draws == pytest.approx(expected_p, abs=0.025)
    assert math.isclose(sum(counts), draws)
