"""Owned model registry and entry point.

`load_model(name, ...)` looks up an HF checkpoint's architecture in
`REGISTRY`, instantiates our matching model class, and loads HF
safetensors weights into it. Adding a new model means writing a class
under `mini_infer.models.<family>` that inherits `BaseCausalLM`,
declares `HF_ARCHITECTURE`, decorates with `@register_model`, and is
imported from `_register_builtin_models()` below.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from mini_infer.models.base import BaseCausalLM

logger = logging.getLogger(__name__)


class ModelRegistry:
    """Maps an HF `config.architectures[0]` string to our model class."""

    def __init__(self) -> None:
        self._models: dict[str, type[BaseCausalLM]] = {}

    def register(self, model_cls: type[BaseCausalLM]) -> None:
        """Register `model_cls` under its `HF_ARCHITECTURE` key.

        Logs a warning on duplicate registration so silent overwrites
        (typically caused by accidental double-registration in tests
        or plugins) are visible.
        """
        if not model_cls.HF_ARCHITECTURE:
            raise ValueError(
                f"{model_cls.__name__} must declare a non-empty HF_ARCHITECTURE class attr"
            )
        existing = self._models.get(model_cls.HF_ARCHITECTURE)
        if existing is not None and existing is not model_cls:
            logger.warning(
                "ModelRegistry: %r is being overwritten (was %s, now %s)",
                model_cls.HF_ARCHITECTURE,
                existing.__name__,
                model_cls.__name__,
            )
        self._models[model_cls.HF_ARCHITECTURE] = model_cls

    def lookup(self, hf_architecture: str) -> type[BaseCausalLM]:
        if hf_architecture not in self._models:
            raise ValueError(
                f"no owned model for HF architecture {hf_architecture!r}; "
                f"supported: {sorted(self._models)}"
            )
        return self._models[hf_architecture]


REGISTRY = ModelRegistry()


def register_model(model_cls: type[BaseCausalLM]) -> type[BaseCausalLM]:
    """Class decorator that registers `model_cls` with the global `REGISTRY`.

    Used as `@register_model` directly above the class definition so the
    side effect is visible at the registration site.
    """
    REGISTRY.register(model_cls)
    return model_cls


def load_model(name: str, *, dtype: torch.dtype, device: str) -> BaseCausalLM:
    """Load an HF checkpoint into our owned model implementation.

    Pulls config + weights via HF's APIs, looks up our class in
    `REGISTRY`, instantiates it, then copies the HF state_dict in.
    HF tokenizer is constructed separately by the caller.
    """
    from transformers import AutoConfig

    from mini_infer.models.loader import load_safetensors_state_dict

    try:
        hf_config = AutoConfig.from_pretrained(name)
    except (KeyError, ValueError, OSError):
        # Families transformers only knows via trust_remote_code (Kimi
        # Linear) or Mistral native checkpoints that ship `params.json`
        # without `config.json` (Mistral 5 / NemoChonk). Read the JSON raw:
        # our `Config.from_hf` only reads plain fields from a namespace.
        hf_config = _raw_config_namespace(name)
    if not hf_config.architectures:
        raise ValueError(f"HF config for {name!r} has no `architectures`; can't dispatch")
    arch = hf_config.architectures[0]

    model_cls = REGISTRY.lookup(arch)
    config_cls = model_cls.Config
    cfg = config_cls.from_hf(hf_config)  # type: ignore[attr-defined]
    from mini_infer.distributed.group import get_world_size

    model = model_cls(cfg).to(device=device, dtype=dtype)
    # Under tensor parallelism (world_size > 1), load the unsharded checkpoint
    # on CPU so each rank slices only its own shard into device HBM.
    load_device = "cpu" if get_world_size() > 1 else device
    state_dict = load_safetensors_state_dict(name, device=load_device, dtype=dtype)
    model_cls.load_weights(model, state_dict)
    model.eval()
    return model


def _read_raw_config_dict(name: str) -> tuple[dict[str, Any], bool]:
    """Read a checkpoint's `config.json` (or Mistral `params.json`) as a dict.

    Returns `(raw_dict, is_mistral_params)`.
    """
    import json
    from pathlib import Path

    candidate = Path(name)
    if candidate.is_dir():
        config_path = candidate / "config.json"
        if config_path.exists():
            with config_path.open() as config_file:
                return dict(json.load(config_file)), False
        params_path = candidate / "params.json"
        if params_path.exists():
            with params_path.open() as params_file:
                return dict(json.load(params_file)), True
        raise FileNotFoundError(f"no config.json or params.json under {candidate}")

    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    try:
        config_path = Path(hf_hub_download(name, "config.json"))
    except EntryNotFoundError:
        params_path = Path(hf_hub_download(name, "params.json"))
        with params_path.open() as params_file:
            return dict(json.load(params_file)), True
    with config_path.open() as config_file:
        return dict(json.load(config_file)), False


def _infer_mistral_params_architecture(raw: dict[str, Any]) -> list[str]:
    """Infer the registered architecture name for a native Mistral `params.json`."""
    if raw.get("hybrid_layer_pattern") and raw.get("gdp"):
        if raw.get("vision_encoder") or raw.get("multimodal"):
            return ["MistralLarge5ForConditionalGeneration"]
        return ["MistralLarge5ForCausalLM"]
    return []


def _raw_config_namespace(name: str) -> Any:
    """A checkpoint's `config.json` or `params.json` as an attribute namespace.

    Nested dicts stay plain dicts, which the owned `Config.from_hf` methods
    expect. Runs no remote code from the hub.
    """
    from types import SimpleNamespace

    raw, is_params = _read_raw_config_dict(name)
    namespace = SimpleNamespace(**raw)
    if not getattr(namespace, "architectures", None):
        namespace.architectures = _infer_mistral_params_architecture(raw) if is_params else []
    return namespace


def checkpoint_architecture(name: str) -> str | None:
    """`architectures[0]` from a checkpoint's `config.json` or Mistral `params.json`."""
    raw, is_params = _read_raw_config_dict(name)
    architectures = raw.get("architectures") or (
        _infer_mistral_params_architecture(raw) if is_params else []
    )
    return str(architectures[0]) if architectures else None


def architecture_uses_state_cache(name: str) -> bool:
    """Whether `name`'s architecture decodes via a per-request StateCache.

    Checks the registered class's `USES_STATE_CACHE` marker. The API server
    uses this to route V4 / Kimi to the StateCacheContinuousScheduler.
    Returns False (the PagedKVCache path) if the architecture is unregistered.
    """
    arch = checkpoint_architecture(name)
    if arch is None:
        return False
    try:
        model_cls = REGISTRY.lookup(arch)
    except ValueError:
        return False
    return bool(model_cls.USES_STATE_CACHE)


def _register_builtin_models() -> None:
    """Import builtin model modules so their `@register_model` decorators fire.

    Side-effect-only: each imported module mutates `REGISTRY`. Kept as an
    explicit function (vs a bare bottom-of-file import) so the side-effect
    has a name and a docstring.
    """
    from mini_infer.models.deepseek_v2 import deepseek_v2 as _deepseek_v2  # noqa: F401
    from mini_infer.models.deepseek_v4 import deepseek_v4 as _deepseek_v4  # noqa: F401
    from mini_infer.models.gemma import gemma3 as _gemma3  # noqa: F401
    from mini_infer.models.gemma import gemma4 as _gemma4  # noqa: F401
    from mini_infer.models.glm import glm_moe_dsa as _glm_moe_dsa  # noqa: F401
    from mini_infer.models.inkling import inkling as _inkling  # noqa: F401
    from mini_infer.models.kimi_linear import kimi_k3 as _kimi_k3  # noqa: F401
    from mini_infer.models.kimi_linear import kimi_linear as _kimi_linear  # noqa: F401
    from mini_infer.models.llama import llama as _llama  # noqa: F401
    from mini_infer.models.minimax_m3 import minimax_m3 as _minimax_m3  # noqa: F401
    from mini_infer.models.mistral import mistral as _mistral  # noqa: F401
    from mini_infer.models.mistral import mistral_large5 as _mistral_large5  # noqa: F401
    from mini_infer.models.mistral import mixtral as _mixtral  # noqa: F401
    from mini_infer.models.nemotron_h import nemotron_h as _nemotron_h  # noqa: F401
    from mini_infer.models.qwen import qwen2 as _qwen2  # noqa: F401
    from mini_infer.models.qwen import qwen3 as _qwen3  # noqa: F401
    from mini_infer.models.qwen import qwen3_5 as _qwen3_5  # noqa: F401


_register_builtin_models()


__all__ = [
    "REGISTRY",
    "ModelRegistry",
    "architecture_uses_state_cache",
    "checkpoint_architecture",
    "load_model",
    "register_model",
]
