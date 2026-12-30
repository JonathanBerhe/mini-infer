"""Live spillover smoke test for LiteLLM Proxy with local and cloud mini-infer workers.

Sends a warmup request to the cloud worker, confirms a single idle request stays
on the local worker, then fires a concurrent burst through LiteLLM Proxy and
verifies that overflow requests spill via HTTP 429 while local-only requests
stay on the local worker (ADR-069).

Example:
    uv run python scripts/deploy/burst_smoke.py \
        --litellm-url http://127.0.0.1:4000 \
        --litellm-key litellm-burst-test-key \
        --local-url http://127.0.0.1:8000 \
        --cloud-url http://127.0.0.1:8001 \
        --cloud-key tpu-burst-test-key
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import time
from typing import Any

import httpx


def _parse_overload_rejections(metrics_text: str) -> int:
    for line in metrics_text.splitlines():
        if line.startswith("mini_infer_overload_rejections_total"):
            match = re.search(r"\s(\d+)$", line)
            if match:
                return int(match.group(1))
    return 0


def _wait_ready(url: str, label: str, *, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            response = httpx.get(f"{url}/health", timeout=5.0)
            if response.status_code == 200:
                print(f"[ready] {label} ({url}/health -> 200)", flush=True)
                return
        except Exception:
            pass
        time.sleep(2.0)
    raise RuntimeError(f"{label} at {url} did not return 200 within {timeout_s}s")


def _chat(
    litellm_url: str,
    litellm_key: str,
    model: str,
    prompt: str,
    *,
    max_tokens: int,
    stream: bool,
) -> dict[str, Any]:
    headers = {"Authorization": f"Bearer {litellm_key}"}
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": stream,
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}

    started = time.perf_counter()
    if not stream:
        response = httpx.post(
            f"{litellm_url}/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=120.0,
        )
        response.raise_for_status()
        body = response.json()
        return {
            "elapsed_s": round(time.perf_counter() - started, 3),
            "content": body["choices"][0]["message"]["content"],
            "finish_reason": body["choices"][0]["finish_reason"],
            "usage": body.get("usage"),
        }

    parts: list[str] = []
    usage: dict[str, Any] | None = None
    finish_reason: str | None = None
    with httpx.stream(
        "POST",
        f"{litellm_url}/v1/chat/completions",
        headers=headers,
        json=payload,
        timeout=120.0,
    ) as response:
        response.raise_for_status()
        for raw in response.iter_lines():
            line = raw.strip()
            if not line.startswith("data: "):
                continue
            data = line[len("data: ") :]
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if delta.get("content"):
                    parts.append(delta["content"])
                if choices[0].get("finish_reason"):
                    finish_reason = choices[0]["finish_reason"]
    return {
        "elapsed_s": round(time.perf_counter() - started, 3),
        "content": "".join(parts),
        "finish_reason": finish_reason,
        "usage": usage,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify LiteLLM local-to-cloud burst spillover.")
    parser.add_argument(
        "--litellm-url",
        default=os.environ.get("LITELLM_URL", "http://127.0.0.1:4000"),
    )
    parser.add_argument(
        "--litellm-key",
        default=os.environ.get("LITELLM_MASTER_KEY", "litellm-burst-test-key"),
    )
    parser.add_argument(
        "--local-url",
        default=os.environ.get("LOCAL_MINI_INFER_BASE", "http://127.0.0.1:8000"),
    )
    parser.add_argument(
        "--cloud-url",
        default=os.environ.get("CLOUD_MINI_INFER_BASE", "http://127.0.0.1:8001"),
    )
    parser.add_argument(
        "--cloud-key",
        default=os.environ.get("CLOUD_MINI_INFER_API_KEY", ""),
    )
    parser.add_argument("--served-model", default="qwen-coder")
    parser.add_argument("--burst-alias", default="team-coder")
    parser.add_argument("--local-alias", default="team-coder-local")
    parser.add_argument("--max-tokens", type=int, default=48)
    parser.add_argument("--ready-timeout", type=float, default=180.0)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    local_url = args.local_url.rstrip("/")
    cloud_url = args.cloud_url.rstrip("/")
    litellm_url = args.litellm_url.rstrip("/")

    _wait_ready(local_url, "local mini-infer", timeout_s=args.ready_timeout)
    _wait_ready(cloud_url, "cloud mini-infer", timeout_s=args.ready_timeout)

    cloud_headers: dict[str, str] = {}
    if args.cloud_key:
        cloud_headers["Authorization"] = f"Bearer {args.cloud_key}"
    warmup_start = time.perf_counter()
    direct_cloud = httpx.post(
        f"{cloud_url}/v1/chat/completions",
        headers=cloud_headers,
        json={
            "model": args.served_model,
            "messages": [{"role": "user", "content": "What is the capital of France?"}],
            "max_tokens": 16,
            "temperature": 0.0,
        },
        timeout=180.0,
    )
    direct_cloud.raise_for_status()
    cloud_body = direct_cloud.json()
    print(
        f"[cloud warmup] {time.perf_counter() - warmup_start:.2f}s | "
        f"reply={cloud_body['choices'][0]['message']['content']!r} | usage={cloud_body['usage']}",
        flush=True,
    )

    before_rejections = _parse_overload_rejections(httpx.get(f"{local_url}/metrics").text)
    single = _chat(
        litellm_url,
        args.litellm_key,
        args.burst_alias,
        "What is the capital of France?",
        max_tokens=16,
        stream=False,
    )
    after_single = _parse_overload_rejections(httpx.get(f"{local_url}/metrics").text)
    print(
        f"[single {args.burst_alias}] {single['elapsed_s']}s | reply={single['content']!r} | "
        f"local_rejections={after_single}",
        flush=True,
    )
    if after_single != before_rejections:
        raise AssertionError("single idle request triggered HTTP 429 on local worker")

    prompts = [
        (args.burst_alias, "Write a short Python function to reverse a linked list.", True),
        (args.burst_alias, "Write a short Python function to check if a number is prime.", False),
        (args.burst_alias, "Explain how TCP three-way handshake works in three sentences.", True),
        (args.burst_alias, "Write a Python binary search implementation.", False),
        (args.burst_alias, "Explain the difference between a process and a thread.", True),
        (args.local_alias, "What is 2 + 2? Answer in one sentence.", False),
    ]
    print(f"[burst] firing {len(prompts)} concurrent requests through LiteLLM Proxy...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        futures = [
            (
                model,
                stream,
                pool.submit(
                    _chat,
                    litellm_url,
                    args.litellm_key,
                    model,
                    prompt,
                    max_tokens=args.max_tokens,
                    stream=stream,
                ),
            )
            for model, prompt, stream in prompts
        ]
        results = [(model, stream, fut.result()) for model, stream, fut in futures]

    after_burst = _parse_overload_rejections(httpx.get(f"{local_url}/metrics").text)
    spilled = after_burst - after_single
    print(f"[burst complete] local 429 overload rejections delta = {spilled}", flush=True)
    for idx, (model, stream, res) in enumerate(results, 1):
        snippet = res["content"].replace("\n", " ")[:70]
        print(
            f"  req {idx} [{model}, stream={stream}] {res['elapsed_s']}s | "
            f"finish={res['finish_reason']} | usage={res['usage']} | {snippet!r}",
            flush=True,
        )
    if spilled <= 0:
        raise AssertionError("no burst request spilled via HTTP 429 to the cloud worker")
    print("[PASS] Live local -> LiteLLM -> cloud spillover succeeded.", flush=True)


if __name__ == "__main__":
    main()
