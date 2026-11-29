"""Hardware-detection helpers used across the engine.

Centralizing these avoids the slow bleed of `device.type == "cuda"` and
`x.is_cuda` checks across kernel wrappers, dispatchers, and quant
modules. Each kernel module still owns its own `supports_X_kernel(device)`
predicate (which checks library availability + bench toggles + the
device), but the device piece itself comes from here.
"""

from __future__ import annotations

import importlib
from typing import Any

import torch


def is_cuda_device(device: torch.device | str) -> bool:
    """Whether a torch device is a CUDA device.

    Accepts both string ("cuda", "cuda:0", "cpu", ...) and `torch.device`
    inputs so call sites do not have to normalize first.
    """
    if isinstance(device, str):
        return device == "cuda" or device.startswith("cuda:")
    return device.type == "cuda"


def is_tpu_device(device: torch.device | str) -> bool:
    """Whether a torch device is a TorchTPU device.

    Accepts both string ("tpu", "tpu:0", ...) and `torch.device` inputs.
    """
    if isinstance(device, str):
        return device == "tpu" or device.startswith("tpu:")
    return device.type == "tpu"


def _load_torch_tpu() -> Any | None:
    """Import `torch_tpu` if installed so the `"tpu"` device backend registers.

    Returns the imported module or `None` when `torch_tpu` is absent.
    """
    try:
        return importlib.import_module("torch_tpu")
    except ImportError:
        return None


def tpu_is_available() -> bool:
    """Whether TorchTPU is installed and a TPU device is reachable.

    Uses PyTorch's stable `torch.accelerator` API first, because TorchTPU's
    `torch.tpu.is_available` is an internal PrivateUse1 hook that raises
    `RuntimeError` when called directly. Safe to call on hosts without
    `torch_tpu` or TPU hardware.
    """
    tpu_mod = getattr(torch, "tpu", None)
    if tpu_mod is None:
        if _load_torch_tpu() is None:
            return False
        tpu_mod = getattr(torch, "tpu", None)

    accelerator = getattr(torch, "accelerator", None)
    if accelerator is not None:
        try:
            if accelerator.is_available():
                current = accelerator.current_accelerator()
                if current is not None and current.type == "tpu":
                    return True
        except RuntimeError:
            pass

    if tpu_mod is not None:
        is_avail = getattr(tpu_mod, "is_available", None)
        if callable(is_avail):
            try:
                return bool(is_avail())
            except RuntimeError:
                pass
        device_count = getattr(tpu_mod, "device_count", None)
        if callable(device_count):
            try:
                return int(device_count()) > 0
            except RuntimeError:
                pass
    return False


def synchronize_device(device: torch.device | str) -> None:
    """Wait for queued operations on `device` to finish.

    Supports CUDA, TorchTPU, and MPS. CPU is a no-op.
    """
    if is_cuda_device(device):
        torch.cuda.synchronize(device)
        return
    if is_tpu_device(device):
        accelerator = getattr(torch, "accelerator", None)
        if accelerator is not None and callable(getattr(accelerator, "synchronize", None)):
            try:
                if accelerator.is_available():
                    current = accelerator.current_accelerator()
                    if current is not None and current.type == "tpu":
                        accelerator.synchronize()
                        return
            except RuntimeError:
                pass
        tpu_mod = getattr(torch, "tpu", None)
        if tpu_mod is not None and callable(getattr(tpu_mod, "synchronize", None)):
            tpu_mod.synchronize()
        return
    dev_type = device.split(":", 1)[0] if isinstance(device, str) else device.type
    if dev_type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def require_cuda_device(device: torch.device | str, what: str) -> None:
    """Raise `RuntimeError` if `device` is not CUDA.

    `what` is a short noun phrase naming the caller (e.g. "fused W8A16
    kernel"); it gets formatted into the error message for diagnostics.
    """
    if not is_cuda_device(device):
        raise RuntimeError(f"{what} requires CUDA; got device={device}")


def _cuda_major(device: torch.device | str | None) -> int | None:
    """Compute-capability major of a CUDA device, or `None` if it is not one."""
    if not torch.cuda.is_available():
        return None
    if device is not None and not is_cuda_device(device):
        return None
    if device is None:
        idx: int | str = torch.cuda.current_device()
    elif isinstance(device, str):
        idx = device
    else:
        idx = device.index if device.index is not None else torch.cuda.current_device()
    major, _minor = torch.cuda.get_device_capability(idx)
    return major


def is_blackwell_device(device: torch.device | str | None = None) -> bool:
    """Whether the current (or specified) CUDA device is Blackwell (SM_100+).

    Pass a specific device to query that one; pass `None` (default) for
    the current device. Compute capability >= (10, 0) is the Blackwell
    family (B100, B200, B300, RTX 50-series, ...). H100 is (9, 0); A100
    is (8, 0).
    """
    major = _cuda_major(device)
    return major is not None and major >= 10


def is_datacenter_blackwell_device(device: torch.device | str | None = None) -> bool:
    """Whether the current (or specified) CUDA device is SM_10x (B200, B300).

    Same device argument as `is_blackwell_device`. These are the Blackwell
    GPUs with `tcgen05` and tensor memory. The RTX 50 series (12, 0) has
    neither.
    """
    return _cuda_major(device) == 10


def is_hopper_device(device: torch.device | str | None = None) -> bool:
    """Whether the current (or specified) CUDA device is Hopper (SM_90).

    Same device argument as `is_blackwell_device`. H100 / H200 are (9, 0).
    For kernels that use Hopper-only instructions (`wgmma`).
    """
    return _cuda_major(device) == 9


def is_hopper_or_newer_device(device: torch.device | str | None = None) -> bool:
    """Whether the current (or specified) CUDA device is Hopper or newer (SM_90+).

    Same device argument as `is_blackwell_device`. H100 / H200 are (9, 0);
    every Blackwell part also qualifies.
    """
    major = _cuda_major(device)
    return major is not None and major >= 9
