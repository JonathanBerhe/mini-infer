"""Overload rejection configuration and admission check for burst routing.

See ADR-069. When local KV-cache use or waiting queue length reaches a
configured limit, the HTTP server returns HTTP 429 with a `Retry-After` header
before submitting the request to the scheduler.
"""

from __future__ import annotations

import dataclasses
import os
from typing import Literal

from mini_infer.scheduler.load import SchedulerLoad

OVERLOAD_HEADER = "X-Mini-Infer-Reject-On-Overload"
_TRUTHY = frozenset({"1", "true", "yes"})
OverloadMode = Literal["header", "always"]


@dataclasses.dataclass(frozen=True)
class OverloadPolicy:
    """Limits that trigger HTTP 429 before request admission."""

    kv_usage_limit: float | None = None
    max_waiting: int | None = None
    retry_after_seconds: int = 5
    mode: OverloadMode = "header"

    @property
    def enabled(self) -> bool:
        return self.kv_usage_limit is not None or self.max_waiting is not None

    @classmethod
    def from_env(cls) -> OverloadPolicy:
        """Read overload limits from `MINI_INFER_OVERLOAD_*` environment variables."""
        raw_kv = os.environ.get("MINI_INFER_OVERLOAD_KV_USAGE", "").strip()
        raw_waiting = os.environ.get("MINI_INFER_OVERLOAD_MAX_WAITING", "").strip()
        raw_retry = os.environ.get("MINI_INFER_OVERLOAD_RETRY_AFTER", "5").strip()
        raw_mode = os.environ.get("MINI_INFER_OVERLOAD_MODE", "header").strip().lower()

        kv_limit: float | None = None
        if raw_kv:
            kv_limit = float(raw_kv)
            if not (0.0 < kv_limit <= 1.0):
                raise ValueError(
                    f"MINI_INFER_OVERLOAD_KV_USAGE must be in (0.0, 1.0], got {kv_limit}"
                )

        max_waiting: int | None = None
        if raw_waiting:
            max_waiting = int(raw_waiting)
            if max_waiting < 1:
                raise ValueError(
                    f"MINI_INFER_OVERLOAD_MAX_WAITING must be at least 1, got {max_waiting}"
                )

        retry_after = int(raw_retry) if raw_retry else 5
        if retry_after < 1:
            raise ValueError(
                f"MINI_INFER_OVERLOAD_RETRY_AFTER must be at least 1, got {retry_after}"
            )

        if raw_mode not in {"header", "always"}:
            raise ValueError(
                f"MINI_INFER_OVERLOAD_MODE must be 'header' or 'always', got {raw_mode!r}"
            )
        mode: OverloadMode = "always" if raw_mode == "always" else "header"

        return cls(
            kv_usage_limit=kv_limit,
            max_waiting=max_waiting,
            retry_after_seconds=retry_after,
            mode=mode,
        )

    def should_reject(self, load: SchedulerLoad | None, header_value: str | None) -> bool:
        """Return True when the server must reject this request with HTTP 429."""
        if not self.enabled or load is None:
            return False
        if self.mode == "header" and (header_value or "").strip().lower() not in _TRUTHY:
            return False
        if self.kv_usage_limit is not None and load.kv_cache_usage >= self.kv_usage_limit:
            return True
        return self.max_waiting is not None and load.num_waiting >= self.max_waiting
