"""Deploy mini-infer as a scale-to-zero GPU burst worker on Modal.

This wrapper starts `mini_infer.api.server` inside a Modal web server container
with weights cached on the shared `hf-cache` Modal Volume. LiteLLM Proxy routes
overflow traffic here when local GPUs return HTTP 429 (ADR-069).

Deploy with:
    MINI_INFER_MODEL=Qwen/Qwen2.5-7B-Instruct \\
    MINI_INFER_MODAL_GPU=H100 \\
    MINI_INFER_MODAL_SECRET=mini-infer-worker \\
        uv run modal deploy scripts/deploy/modal_serve.py

Store `MINI_INFER_API_KEY` (and `HF_TOKEN` for gated checkpoints) in the
`mini-infer-worker` Modal Secret before deploying.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping

import modal

DEFAULT_APP_NAME = "mini-infer-burst-worker"
DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_GPU = "H100"
DEFAULT_PORT = 8000
DEFAULT_ATTENTION_BACKEND = "flashinfer"
DEFAULT_NUM_BLOCKS = "2048"
DEFAULT_MAX_CONTAINERS = 2
DEFAULT_MIN_CONTAINERS = 0
DEFAULT_SCALEDOWN_WINDOW = 240
DEFAULT_MAX_INPUTS = 32
DEFAULT_STARTUP_TIMEOUT = 300
DEFAULT_TIMEOUT = 600


def _int_env(env: Mapping[str, str], name: str, default: int, *, minimum: int = 0) -> int:
    raw = env.get(name, "").strip()
    value = int(raw) if raw else default
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")
    return value


def build_worker_env(env: Mapping[str, str]) -> dict[str, str]:
    """Build the subprocess environment for `mini_infer.api.server` on Modal.

    Requires `MINI_INFER_API_KEY` unless `MINI_INFER_ALLOW_UNAUTHENTICATED=1`
    is set, so a deployed Modal endpoint does not accept anonymous traffic by
    mistake.
    """
    api_key = env.get("MINI_INFER_API_KEY", "").strip()
    allow_unauth = env.get("MINI_INFER_ALLOW_UNAUTHENTICATED", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }
    if not api_key and not allow_unauth:
        raise RuntimeError(
            "MINI_INFER_API_KEY is required for Modal web deployments. "
            "Set it in the Modal Secret or pass MINI_INFER_ALLOW_UNAUTHENTICATED=1."
        )

    model = env.get("MINI_INFER_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    served_name = env.get("MINI_INFER_SERVED_MODEL_NAME", "").strip() or model
    worker_env = dict(env)
    worker_env["MINI_INFER_MODEL"] = model
    worker_env["MINI_INFER_SERVED_MODEL_NAME"] = served_name
    worker_env["MINI_INFER_HOST"] = "0.0.0.0"
    worker_env["MINI_INFER_PORT"] = str(DEFAULT_PORT)
    worker_env["MINI_INFER_ATTENTION_BACKEND"] = (
        env.get("MINI_INFER_ATTENTION_BACKEND", "").strip() or DEFAULT_ATTENTION_BACKEND
    )
    worker_env["MINI_INFER_PREFIX_CACHE"] = env.get("MINI_INFER_PREFIX_CACHE", "").strip() or "1"
    worker_env["MINI_INFER_NUM_BLOCKS"] = (
        env.get("MINI_INFER_NUM_BLOCKS", "").strip() or DEFAULT_NUM_BLOCKS
    )
    return worker_env


def _build_secrets(env: Mapping[str, str]) -> list[modal.Secret]:
    secret_name = env.get("MINI_INFER_MODAL_SECRET", "").strip()
    if secret_name:
        return [modal.Secret.from_name(secret_name)]
    inline: dict[str, str | None] = {}
    for key in ("MINI_INFER_API_KEY", "HF_TOKEN", "MINI_INFER_ALLOW_UNAUTHENTICATED"):
        val = env.get(key, "").strip()
        if val:
            inline[key] = val
    return [modal.Secret.from_dict(inline)] if inline else []


_APP_NAME = os.environ.get("MINI_INFER_MODAL_APP", DEFAULT_APP_NAME).strip() or DEFAULT_APP_NAME
_GPU = os.environ.get("MINI_INFER_MODAL_GPU", DEFAULT_GPU).strip() or DEFAULT_GPU
_MAX_CONTAINERS = _int_env(
    os.environ, "MINI_INFER_MODAL_MAX_CONTAINERS", DEFAULT_MAX_CONTAINERS, minimum=1
)
_MIN_CONTAINERS = _int_env(
    os.environ, "MINI_INFER_MODAL_MIN_CONTAINERS", DEFAULT_MIN_CONTAINERS, minimum=0
)
_SCALEDOWN_WINDOW = _int_env(
    os.environ, "MINI_INFER_MODAL_SCALEDOWN_WINDOW", DEFAULT_SCALEDOWN_WINDOW, minimum=1
)
_MAX_INPUTS = _int_env(os.environ, "MINI_INFER_MODAL_MAX_INPUTS", DEFAULT_MAX_INPUTS, minimum=1)
_STARTUP_TIMEOUT = _int_env(
    os.environ, "MINI_INFER_MODAL_STARTUP_TIMEOUT", DEFAULT_STARTUP_TIMEOUT, minimum=30
)
_TIMEOUT = _int_env(os.environ, "MINI_INFER_MODAL_TIMEOUT", DEFAULT_TIMEOUT, minimum=30)

_STATIC_ENV = {
    "MINI_INFER_MODEL": os.environ.get("MINI_INFER_MODEL", DEFAULT_MODEL),
    "MINI_INFER_SERVED_MODEL_NAME": os.environ.get(
        "MINI_INFER_SERVED_MODEL_NAME",
        os.environ.get("MINI_INFER_MODEL", DEFAULT_MODEL),
    ),
    "MINI_INFER_ATTENTION_BACKEND": os.environ.get(
        "MINI_INFER_ATTENTION_BACKEND", DEFAULT_ATTENTION_BACKEND
    ),
    "MINI_INFER_PREFIX_CACHE": os.environ.get("MINI_INFER_PREFIX_CACHE", "1"),
    "MINI_INFER_NUM_BLOCKS": os.environ.get("MINI_INFER_NUM_BLOCKS", DEFAULT_NUM_BLOCKS),
}
for _optional_key in (
    "MINI_INFER_BLOCK_SIZE",
    "MINI_INFER_MAX_PROMPT_CHARS",
    "MINI_INFER_MAX_OUTPUT_TOKENS",
    "MINI_INFER_OVERLOAD_KV_USAGE",
    "MINI_INFER_OVERLOAD_MAX_WAITING",
    "MINI_INFER_OVERLOAD_MODE",
):
    _val = os.environ.get(_optional_key, "").strip()
    if _val:
        _STATIC_ENV[_optional_key] = _val

_HF_CACHE = modal.Volume.from_name("hf-cache", create_if_missing=True)
_SECRETS = _build_secrets(os.environ)

app = modal.App(_APP_NAME)

# Matches `scripts/smoke/modal_smoke.py`: CUDA 13.2 + torch 2.14 + FlashInfer.
image = (
    modal.Image.from_registry("nvidia/cuda:13.2.1-devel-ubuntu22.04", add_python="3.11")
    .pip_install("torch==2.14.1+cu132", extra_index_url="https://download.pytorch.org/whl/cu132")
    .pip_install(
        "triton==3.8.0",
        "transformers==5.14.0",
        "safetensors>=0.4",
        "huggingface_hub>=0.20",
        "fastapi>=0.110",
        "uvicorn[standard]>=0.27",
        "pydantic>=2.5",
    )
    .pip_install("flashinfer-python==0.6.10")
    .add_local_python_source("mini_infer")
)


@app.function(
    image=image,
    gpu=_GPU,
    min_containers=_MIN_CONTAINERS,
    max_containers=_MAX_CONTAINERS,
    scaledown_window=_SCALEDOWN_WINDOW,
    timeout=_TIMEOUT,
    env=_STATIC_ENV,
    secrets=_SECRETS,
    volumes={"/root/.cache/huggingface": _HF_CACHE},
)
@modal.concurrent(max_inputs=_MAX_INPUTS)
@modal.web_server(port=DEFAULT_PORT, startup_timeout=_STARTUP_TIMEOUT)
def serve() -> None:
    """Start the mini-infer HTTP server on port 8000."""
    worker_env = build_worker_env(os.environ)
    subprocess.Popen(["python", "-m", "mini_infer.api.server"], env=worker_env)
