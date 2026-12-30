"""End-to-end CPU tests for two-worker LiteLLM-style spillover and deploy helpers."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mini_infer.api.overload import OVERLOAD_HEADER, OverloadPolicy
from mini_infer.api.server import (
    _unhandled_exception_handler,
    chat_completions,
    completions,
    health,
    metrics,
    models,
)
from mini_infer.scheduler.load import SchedulerLoad
from mini_infer.scheduler.request_state import (
    GenerationStep,
    Request,
    RequestHandle,
    RunningRequest,
    StepQueue,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


class _StubTokenizer:
    def encode_messages(self, messages: list[dict[str, str]], **_kwargs: object) -> list[int]:
        return [1, 2, 3]


class _WorkerStubScheduler:
    """In-memory worker scheduler with controllable load and labelled output."""

    def __init__(self, worker_label: str, load: SchedulerLoad) -> None:
        self._label = worker_label
        self.tokenizer = _StubTokenizer()
        self.load = load
        self.is_running = True
        self.served_requests = 0

    def load_stats(self) -> SchedulerLoad:
        return self.load

    def submit(self, request: Request) -> RequestHandle:
        self.served_requests += 1
        q: StepQueue = StepQueue(maxsize=16)
        q.put(GenerationStep(text=f"from-{self._label}", num_tokens=2))
        q.put(GenerationStep(text="", finish_reason="stop"))
        running = RunningRequest(
            request=request,
            output_queue=q,
            prompt_token_ids=[1, 2, 3],
            tokens_generated=[4, 5],
        )
        return RequestHandle(running)


def _make_worker_app(
    scheduler: _WorkerStubScheduler,
    *,
    policy: OverloadPolicy,
    served_name: str = "qwen-coder",
) -> FastAPI:
    worker = FastAPI()
    worker.add_api_route("/health", health, methods=["GET"])
    worker.add_api_route("/metrics", metrics, methods=["GET"])
    worker.add_api_route("/v1/models", models, methods=["GET"])
    worker.add_api_route("/v1/completions", completions, methods=["POST"], response_model=None)
    worker.add_api_route(
        "/v1/chat/completions", chat_completions, methods=["POST"], response_model=None
    )
    worker.add_exception_handler(Exception, _unhandled_exception_handler)
    worker.state.scheduler = scheduler
    worker.state.served_model_name = served_name
    worker.state.overload_policy = policy
    worker.state.overload_rejections = 0
    return worker


def _route_priority_chat(
    primary: TestClient,
    secondary: TestClient | None,
    payload: dict[str, Any],
    *,
    allow_spill: bool,
) -> tuple[str, Any]:
    """Minimal LiteLLM-compatible order:1 -> order:2 spillover client for tests."""
    headers = {OVERLOAD_HEADER: "1"} if allow_spill else {}
    if payload.get("stream"):
        with primary.stream("POST", "/v1/chat/completions", json=payload, headers=headers) as resp:
            if resp.status_code != 429 or secondary is None:
                return "primary", _read_sse_events(resp)
        with secondary.stream("POST", "/v1/chat/completions", json=payload) as resp:
            assert resp.status_code == 200
            return "secondary", _read_sse_events(resp)

    resp = primary.post("/v1/chat/completions", json=payload, headers=headers)
    if resp.status_code == 429 and secondary is not None:
        assert "retry-after" in resp.headers
        resp2 = secondary.post("/v1/chat/completions", json=payload)
        assert resp2.status_code == 200
        return "secondary", resp2.json()
    assert resp.status_code == 200
    return "primary", resp.json()


def _read_sse_events(response: Any) -> tuple[list[dict[str, Any]], bool]:
    chunks: list[dict[str, Any]] = []
    saw_done = False
    for raw_line in response.iter_lines():
        line = raw_line.strip()
        if not line.startswith("data: "):
            continue
        payload = line[len("data: ") :]
        if payload == "[DONE]":
            saw_done = True
            break
        chunks.append(json.loads(payload))
    return chunks, saw_done


def test_two_worker_spillover_and_local_only_isolation() -> None:
    cool = SchedulerLoad(
        num_waiting=0, num_running=1, kv_cache_usage=0.25, block_size=16, num_blocks=100
    )
    hot = SchedulerLoad(
        num_waiting=4, num_running=8, kv_cache_usage=0.95, block_size=16, num_blocks=100
    )

    local_sched = _WorkerStubScheduler("local", cool)
    cloud_sched = _WorkerStubScheduler("modal", cool)
    local_app = _make_worker_app(
        local_sched,
        policy=OverloadPolicy(
            kv_usage_limit=0.90, max_waiting=4, retry_after_seconds=5, mode="header"
        ),
    )
    cloud_app = _make_worker_app(cloud_sched, policy=OverloadPolicy())

    local_client = TestClient(local_app)
    cloud_client = TestClient(cloud_app)

    chat_body = {
        "model": "qwen-coder",
        "messages": [{"role": "user", "content": "explain paging"}],
    }

    # 1. Under normal load, burst route stays on local GPU.
    target, body = _route_priority_chat(local_client, cloud_client, chat_body, allow_spill=True)
    assert target == "primary"
    assert body["choices"][0]["message"]["content"] == "from-local"
    assert local_sched.served_requests == 1
    assert cloud_sched.served_requests == 0

    # 2. Local GPU saturates: burst route spills to cloud worker (non-stream + stream).
    local_sched.load = hot
    target, body = _route_priority_chat(local_client, cloud_client, chat_body, allow_spill=True)
    assert target == "secondary"
    assert body["choices"][0]["message"]["content"] == "from-modal"
    assert local_sched.served_requests == 1
    assert cloud_sched.served_requests == 1

    stream_body = {
        **chat_body,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    target, (chunks, saw_done) = _route_priority_chat(
        local_client, cloud_client, stream_body, allow_spill=True
    )
    assert target == "secondary"
    assert saw_done
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
    assert text == "from-modal"
    assert chunks[-1]["choices"] == []
    assert chunks[-1]["usage"] == {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}

    # 3. Private local-only route omits the overload header and stays on local even when hot.
    target, body = _route_priority_chat(local_client, None, chat_body, allow_spill=False)
    assert target == "primary"
    assert body["choices"][0]["message"]["content"] == "from-local"
    assert local_sched.served_requests == 2
    assert cloud_sched.served_requests == 2

    # 4. Primary /metrics records the exact 2 spilled overload rejections.
    metrics_text = local_client.get("/metrics").text
    assert 'mini_infer_overload_rejections_total{model_name="qwen-coder"} 2' in (
        metrics_text.splitlines()
    )


def test_modal_deploy_build_worker_env_requires_auth_and_sets_defaults() -> None:
    module_path = REPO_ROOT / "scripts" / "deploy" / "modal_serve.py"
    spec = importlib.util.spec_from_file_location("mini_infer_modal_serve_test", module_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    with pytest.raises(RuntimeError, match="MINI_INFER_API_KEY"):
        mod.build_worker_env({})

    unauth_env = mod.build_worker_env({"MINI_INFER_ALLOW_UNAUTHENTICATED": "1"})
    assert unauth_env["MINI_INFER_HOST"] == "0.0.0.0"
    assert unauth_env["MINI_INFER_PORT"] == "8000"
    assert unauth_env["MINI_INFER_ATTENTION_BACKEND"] == "flashinfer"
    assert unauth_env["MINI_INFER_PREFIX_CACHE"] == "1"

    auth_env = mod.build_worker_env(
        {
            "MINI_INFER_API_KEY": "secret-token",
            "MINI_INFER_MODEL": "Qwen/Qwen3-8B",
            "MINI_INFER_SERVED_MODEL_NAME": "qwen-coder",
        }
    )
    assert auth_env["MINI_INFER_API_KEY"] == "secret-token"
    assert auth_env["MINI_INFER_MODEL"] == "Qwen/Qwen3-8B"
    assert auth_env["MINI_INFER_SERVED_MODEL_NAME"] == "qwen-coder"


@pytest.mark.parametrize("filename", ["litellm_config.yaml", "litellm_gcp_config.yaml"])
def test_reference_litellm_config_defines_burst_and_local_only_routes(filename: str) -> None:
    config_path = REPO_ROOT / "scripts" / "deploy" / filename
    text = config_path.read_text()

    # Validate YAML structure when PyYAML is available, and always check key invariants.
    yaml_spec = importlib.util.find_spec("yaml")
    if yaml_spec is not None:
        import yaml  # type: ignore[import-untyped]

        parsed = yaml.safe_load(text)
        entries = parsed["model_list"]
        burst_entries = [e for e in entries if e["model_name"] == "team-coder"]
        local_only_entries = [e for e in entries if e["model_name"] == "team-coder-local"]
        assert [e["litellm_params"]["order"] for e in burst_entries] == [1, 2]
        assert burst_entries[0]["litellm_params"]["extra_headers"] == {
            OVERLOAD_HEADER: "1",
        }
        assert len(local_only_entries) == 1
        assert "extra_headers" not in local_only_entries[0]["litellm_params"]
        assert parsed["router_settings"]["routing_strategy"] == "least-busy"
    else:
        assert "model_name: team-coder" in text
        assert "model_name: team-coder-local" in text
        assert f'{OVERLOAD_HEADER}: "1"' in text
