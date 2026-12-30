"""Unit tests for HTTP 429 overload rejection and uniform scheduler `load_stats()`."""

from __future__ import annotations

import queue
from collections.abc import Iterator
from types import SimpleNamespace

import pytest
import torch
from fastapi.testclient import TestClient

from mini_infer.api.overload import OVERLOAD_HEADER, OverloadPolicy
from mini_infer.api.server import app
from mini_infer.cache.block_pool import BlockPool
from mini_infer.engine.sampler import SamplingParams
from mini_infer.scheduler import (
    Request,
    RequestHandle,
    RequestState,
    SchedulerLoad,
    StateCacheContinuousScheduler,
)
from mini_infer.scheduler.request_state import GenerationStep, RunningRequest, StepQueue
from mini_infer.scheduler.state_cache_continuous_scheduler import _Slot
from mini_infer.workers.pd_scheduler import PDScheduler


class _StubTokenizer:
    def encode_messages(self, messages: list[dict[str, str]], **_kwargs: object) -> list[int]:
        return [1, 2]


class _OverloadStubScheduler:
    def __init__(self, load: SchedulerLoad) -> None:
        self.is_running = True
        self.tokenizer = _StubTokenizer()
        self._load = load
        self.submit_count = 0

    def load_stats(self) -> SchedulerLoad:
        return self._load

    def submit(self, request: Request) -> RequestHandle:
        self.submit_count += 1
        q: StepQueue = StepQueue(maxsize=16)
        q.put(GenerationStep(text="ok", num_tokens=1))
        q.put(GenerationStep(text="", finish_reason="stop"))
        running = RunningRequest(
            request=request,
            output_queue=q,
            prompt_token_ids=[1, 2],
            tokens_generated=[3],
        )
        return RequestHandle(running)


@pytest.fixture
def restore_app_state() -> Iterator[None]:
    saved = dict(app.state._state)
    yield
    app.state._state.clear()
    app.state._state.update(saved)


def _mount(
    load: SchedulerLoad, policy: OverloadPolicy
) -> tuple[TestClient, _OverloadStubScheduler]:
    scheduler = _OverloadStubScheduler(load)
    app.state.scheduler = scheduler
    app.state.served_model_name = "served/model"
    app.state.overload_policy = policy
    app.state.overload_rejections = 0
    return TestClient(app), scheduler


def test_overload_policy_from_env_parses_and_validates(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "MINI_INFER_OVERLOAD_KV_USAGE",
        "MINI_INFER_OVERLOAD_MAX_WAITING",
        "MINI_INFER_OVERLOAD_RETRY_AFTER",
        "MINI_INFER_OVERLOAD_MODE",
    ):
        monkeypatch.delenv(key, raising=False)
    default_policy = OverloadPolicy.from_env()
    assert default_policy.enabled is False
    assert default_policy.mode == "header"
    assert default_policy.retry_after_seconds == 5

    monkeypatch.setenv("MINI_INFER_OVERLOAD_KV_USAGE", "0.85")
    monkeypatch.setenv("MINI_INFER_OVERLOAD_MAX_WAITING", "3")
    monkeypatch.setenv("MINI_INFER_OVERLOAD_RETRY_AFTER", "7")
    monkeypatch.setenv("MINI_INFER_OVERLOAD_MODE", "always")
    policy = OverloadPolicy.from_env()
    assert policy == OverloadPolicy(
        kv_usage_limit=0.85, max_waiting=3, retry_after_seconds=7, mode="always"
    )

    monkeypatch.setenv("MINI_INFER_OVERLOAD_KV_USAGE", "0.0")
    with pytest.raises(ValueError, match="MINI_INFER_OVERLOAD_KV_USAGE"):
        OverloadPolicy.from_env()

    monkeypatch.setenv("MINI_INFER_OVERLOAD_KV_USAGE", "0.9")
    monkeypatch.setenv("MINI_INFER_OVERLOAD_MAX_WAITING", "0")
    with pytest.raises(ValueError, match="MINI_INFER_OVERLOAD_MAX_WAITING"):
        OverloadPolicy.from_env()

    monkeypatch.setenv("MINI_INFER_OVERLOAD_MAX_WAITING", "2")
    monkeypatch.setenv("MINI_INFER_OVERLOAD_MODE", "bogus")
    with pytest.raises(ValueError, match="MINI_INFER_OVERLOAD_MODE"):
        OverloadPolicy.from_env()


def test_header_mode_rejects_burst_requests_and_queues_local_only(restore_app_state: None) -> None:
    hot_load = SchedulerLoad(
        num_waiting=2, num_running=4, kv_cache_usage=0.92, block_size=16, num_blocks=100
    )
    policy = OverloadPolicy(kv_usage_limit=0.90, retry_after_seconds=6, mode="header")
    client, scheduler = _mount(hot_load, policy)

    # Burst route sends the overload header and receives 429 so LiteLLM spills.
    burst = client.post(
        "/v1/chat/completions",
        headers={OVERLOAD_HEADER: "1"},
        json={"model": "served/model", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert burst.status_code == 429
    assert burst.headers["retry-after"] == "6"
    assert burst.json()["error"]["code"] == "worker_overloaded"
    assert scheduler.submit_count == 0

    # Local-only route omits the header and still queues locally.
    local_only = client.post(
        "/v1/chat/completions",
        json={"model": "served/model", "messages": [{"role": "user", "content": "secret"}]},
    )
    assert local_only.status_code == 200
    assert scheduler.submit_count == 1

    # Metrics expose the incremented overload rejection counter.
    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert 'mini_infer_overload_rejections_total{model_name="served/model"} 1' in (
        metrics_resp.text.splitlines()
    )


def test_always_mode_rejects_completions_on_waiting_queue(restore_app_state: None) -> None:
    queued_load = SchedulerLoad(
        num_waiting=4, num_running=2, kv_cache_usage=0.40, block_size=16, num_blocks=100
    )
    policy = OverloadPolicy(max_waiting=4, retry_after_seconds=3, mode="always")
    client, scheduler = _mount(queued_load, policy)

    resp = client.post(
        "/v1/completions",
        json={"model": "served/model", "prompt": "hello", "max_tokens": 4},
    )
    assert resp.status_code == 429
    assert resp.headers["retry-after"] == "3"
    assert scheduler.submit_count == 0


def test_below_threshold_allows_burst_header(restore_app_state: None) -> None:
    cool_load = SchedulerLoad(
        num_waiting=1, num_running=1, kv_cache_usage=0.50, block_size=16, num_blocks=100
    )
    policy = OverloadPolicy(kv_usage_limit=0.90, max_waiting=4, mode="header")
    client, scheduler = _mount(cool_load, policy)

    resp = client.post(
        "/v1/completions",
        headers={OVERLOAD_HEADER: "true"},
        json={"model": "served/model", "prompt": "hello", "max_tokens": 4},
    )
    assert resp.status_code == 200
    assert scheduler.submit_count == 1


def test_state_cache_scheduler_load_stats() -> None:
    fake_gen = SimpleNamespace(model=SimpleNamespace(), device="cpu", dtype=torch.float32)
    scheduler = StateCacheContinuousScheduler(fake_gen, max_batch_size=4, max_seq_len=512)  # type: ignore[arg-type]
    req = RunningRequest(
        request=Request(prompt="p", sampling_params=SamplingParams(), max_tokens=2),
        output_queue=queue.Queue(maxsize=4),
    )
    scheduler._slots[0] = _Slot(request=req, position=3, next_token=1)
    scheduler._slots[2] = _Slot(request=req, position=5, next_token=2)
    scheduler._waiting.put(req)

    assert scheduler.load_stats() == SchedulerLoad(
        num_waiting=1,
        num_running=2,
        kv_cache_usage=0.5,
        block_size=512,
        num_blocks=4,
    )


def test_pd_scheduler_load_stats() -> None:
    pool = BlockPool(
        num_blocks=8,
        block_size=4,
        num_layers=1,
        num_kv_heads=1,
        head_dim=4,
        dtype=torch.float32,
        device="cpu",
    )
    runner = SimpleNamespace(block_pool=pool, tokenizer=SimpleNamespace())
    scheduler = PDScheduler(runner, max_concurrent=4, mode="serial")  # type: ignore[arg-type]
    pool.allocate()
    pool.allocate()
    req = RunningRequest(
        request=Request(prompt="p", sampling_params=SamplingParams(), max_tokens=2),
        output_queue=queue.Queue(maxsize=4),
        state=RequestState.DECODING,
    )
    scheduler._waiting.put(req)
    scheduler._prefilling.append(req)
    scheduler._active_prefill = 2
    scheduler._decoding[0] = req

    assert scheduler.load_stats() == SchedulerLoad(
        num_waiting=1,
        num_running=4,
        kv_cache_usage=2 / 8,
        block_size=4,
        num_blocks=8,
    )


def test_gcp_tpu_deploy_script_escapes_torch_pin_and_uses_mktemp() -> None:
    from pathlib import Path

    script = (Path(__file__).resolve().parents[3] / "scripts/deploy/gcp_tpu_serve.sh").read_text()
    assert '\\"torch>=2.15,<2.16\\"' in script
    assert ' "torch>=2.15,<2.16" ' not in script
    assert "mktemp" in script
    assert "trap cleanup_tmp EXIT" in script
    assert "write_systemd_env" in script
