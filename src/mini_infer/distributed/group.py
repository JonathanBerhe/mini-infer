"""Process-group lifecycle for tensor-parallel inference.

mini-infer's TP layer is built on top of `torch.distributed`. This module is
the single point that owns *initialisation* and *teardown* of the global
process group, plus tiny accessors so the rest of the code never has to
guard `dist.is_initialized()` itself.

Contract
--------
- Every TP-aware module (`ColumnParallelLinear`, `VocabParallelEmbedding`, ...)
  reads `get_world_size()` / `get_rank()` at construction time and slices its
  weight buffer accordingly.
- Outside a multi-process launch, `get_world_size()` returns 1 and
  `get_rank()` returns 0. The TP-aware modules then behave as ordinary
  `nn.Linear` / `nn.Embedding` modules with no collective calls. This is the
  invariant that keeps the existing single-device unit tests bit-identical.
- Multi-process tests / production launches call `init_distributed(...)`
  exactly once at startup; the matching `destroy_distributed()` is called at
  shutdown (or in a `finally:` block in test harnesses).

Backend selection
-----------------
`backend="auto"` picks `nccl` when CUDA is available (production), else
`gloo` (CPU multi-process tests on macOS / CI). Callers can force either.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.distributed as dist

from mini_infer.device import tpu_is_available

# When True, `get_world_size()` / `get_rank()` report (1, 0) regardless of the
# active process group. This is for ranks that participate in a multi-rank PG
# for some OTHER purpose than tensor parallelism, and need their model built +
# run as a full, un-sharded replica with no TP collectives.
#
# The motivating case is prefill/decode (PD) disaggregation: the prefill rank
# and decode rank form a 2-rank PG, but each runs a COMPLETE model and they
# communicate only via an explicit `kv_transfer` send/recv handoff, never via
# TP all-reduces. Without this, the model's TP-aware layers see world_size=2,
# insert all-reduce collectives, and rank 0's prefill deadlocks on the first
# collective (the token embedding) waiting for rank 1, which is parked in
# `recv_handoff`. The handoff itself uses `dist.send`/`dist.recv` + the torch
# `dist.get_rank()` directly, so it is unaffected by this override.
#
# It must stay active for the worker's whole lifetime (construction AND every
# forward): some layers capture world_size at construction (embedding), but
# others call `all_reduce_sum` unconditionally and rely on its live
# world_size==1 no-op (MoE). A construction-only scope would miss the latter.
_FORCE_REPLICA = False

# The gloo group of `get_cpu_group()`, built on first use.
_CPU_GROUP: dist.ProcessGroup | None = None


@contextmanager
def replica_scope() -> Iterator[None]:
    """Force single-replica (no-TP) topology for the duration of the scope.

    Within the scope `get_world_size()` returns 1 and `get_rank()` returns 0,
    so TP-aware modules build + run as plain replicas with no collective calls.
    Wrap a PD worker's entire model lifetime (load + prefill / decode) in this;
    the `kv_transfer` handoff inside the scope still uses the real process group
    via `dist.send`/`dist.recv`. Nesting is supported.
    """
    global _FORCE_REPLICA
    previous = _FORCE_REPLICA
    _FORCE_REPLICA = True
    try:
        yield
    finally:
        _FORCE_REPLICA = previous


def init_distributed(
    world_size: int,
    rank: int,
    *,
    backend: str = "auto",
    master_addr: str = "127.0.0.1",
    master_port: int = 29500,
) -> None:
    """Initialise the global process group.

    Idempotent under "already initialised" only when the existing world_size /
    rank match; mismatched re-init raises so a misconfigured test fails loudly
    rather than silently using stale collective topology.
    """
    if world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size}")
    if not (0 <= rank < world_size):
        raise ValueError(f"rank must be in [0, {world_size}), got {rank}")

    if dist.is_available() and dist.is_initialized():
        existing_world = dist.get_world_size()
        existing_rank = dist.get_rank()
        if existing_world != world_size or existing_rank != rank:
            raise RuntimeError(
                f"init_distributed called with world_size={world_size}, rank={rank} "
                f"but process group already initialised with "
                f"world_size={existing_world}, rank={existing_rank}"
            )
        return

    # `world_size=1` is a useful no-op: the same code path the multi-rank
    # launcher takes, but skipped here so single-device tests don't have to
    # spin up a real PG (NCCL on a 1-rank world is wasteful; gloo on macOS
    # is finicky).
    if world_size == 1:
        return

    if backend == "auto":
        if torch.cuda.is_available():
            backend = "nccl"
        elif tpu_is_available():
            backend = "tpu_dist"
        else:
            backend = "gloo"

    # `torch.distributed` reads these from the environment. We set them here
    # so callers don't have to remember the magic variable names.
    os.environ.setdefault("MASTER_ADDR", master_addr)
    os.environ.setdefault("MASTER_PORT", str(master_port))
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)

    dist.init_process_group(
        backend=backend,
        world_size=world_size,
        rank=rank,
    )


def destroy_distributed() -> None:
    """Tear down the global process group if one was created.

    Safe to call from a `finally:` block whether or not init succeeded.
    """
    global _CPU_GROUP
    _CPU_GROUP = None
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()  # destroys every group, the CPU group too


def get_cpu_group() -> dist.ProcessGroup:
    """A gloo group over every rank, for small control messages between hosts.

    Under NCCL, a message on the default group goes through the GPUs: the
    tensor must be on the device, and the host waits for the GPU to read it.
    On this group the message stays in host memory and no GPU stream takes
    part. The first call creates the group. Like any collective, every rank
    must make that first call at the same point.
    """
    global _CPU_GROUP
    if not is_initialized():
        raise RuntimeError("get_cpu_group needs an initialized process group")
    if _CPU_GROUP is None:
        group = dist.new_group(backend="gloo")
        assert isinstance(group, dist.ProcessGroup)
        _CPU_GROUP = group
    return _CPU_GROUP


def is_initialized() -> bool:
    """True iff a real (multi-rank) process group is live."""
    return dist.is_available() and dist.is_initialized()


def get_world_size() -> int:
    """Number of TP ranks; 1 when no PG is active or inside `replica_scope()`.

    Returning 1 (instead of raising) is what lets TP-aware modules build
    transparently in single-device tests. Inside `replica_scope()` it returns
    1 even under a live multi-rank PG, so a PD worker builds a full replica.
    """
    if _FORCE_REPLICA:
        return 1
    if is_initialized():
        return dist.get_world_size()
    return 1


def get_rank() -> int:
    """This rank's TP index; 0 when no PG is active or inside `replica_scope()`."""
    if _FORCE_REPLICA:
        return 0
    if is_initialized():
        return dist.get_rank()
    return 0


@dataclass(frozen=True)
class ParallelTopology:
    """Rank coordinates and optional process groups across TP, CP, DP, and EP.

    Rank order puts tensor parallelism innermost, context parallelism next, and
    data parallelism outermost: `rank = (dp_rank * cp_size + cp_rank) * tp_size + tp_rank`.
    Expert parallelism groups `ep_size` consecutive ranks so DP attention ranks
    can share a single expert-parallel MoE pool (such as `dp_size == ep_size == world_size`
    with `tp_size == 1`).
    """

    world_size: int = 1
    rank: int = 0
    tp_size: int = 1
    tp_rank: int = 0
    tp_group: dist.ProcessGroup | None = None
    cp_size: int = 1
    cp_rank: int = 0
    cp_group: dist.ProcessGroup | None = None
    dp_size: int = 1
    dp_rank: int = 0
    dp_group: dist.ProcessGroup | None = None
    ep_size: int = 1
    ep_rank: int = 0
    ep_group: dist.ProcessGroup | None = None

    @classmethod
    def single(cls) -> ParallelTopology:
        """Return the single-rank topology with no collective groups."""
        return cls()

    @classmethod
    def from_mesh(
        cls,
        world_size: int,
        rank: int,
        *,
        tp_size: int = 1,
        cp_size: int = 1,
        dp_size: int = 1,
        ep_size: int = 1,
        create_groups: bool = False,
    ) -> ParallelTopology:
        """Build a validated parallel topology for `(world_size, rank)`.

        Requires `tp_size * cp_size * dp_size == world_size` and
        `world_size % ep_size == 0`. When `create_groups=True` and a process
        group is live, allocates the matching `torch.distributed` subgroups.
        """
        for name, val in (
            ("world_size", world_size),
            ("tp_size", tp_size),
            ("cp_size", cp_size),
            ("dp_size", dp_size),
            ("ep_size", ep_size),
        ):
            if val < 1:
                raise ValueError(f"{name} must be >= 1, got {val}")
        if not (0 <= rank < world_size):
            raise ValueError(f"rank must be in [0, {world_size}), got {rank}")
        if tp_size * cp_size * dp_size != world_size:
            raise ValueError(
                f"tp_size ({tp_size}) * cp_size ({cp_size}) * dp_size ({dp_size}) "
                f"must equal world_size ({world_size})"
            )
        if world_size % ep_size != 0:
            raise ValueError(f"world_size ({world_size}) must be divisible by ep_size ({ep_size})")

        tp_rank = rank % tp_size
        cp_rank = (rank // tp_size) % cp_size
        dp_rank = rank // (tp_size * cp_size)
        ep_rank = rank % ep_size

        tp_group: dist.ProcessGroup | None = None
        cp_group: dist.ProcessGroup | None = None
        dp_group: dist.ProcessGroup | None = None
        ep_group: dist.ProcessGroup | None = None

        if create_groups and is_initialized():
            if tp_size > 1:
                for dp_i in range(dp_size):
                    for cp_i in range(cp_size):
                        base = (dp_i * cp_size + cp_i) * tp_size
                        members = list(range(base, base + tp_size))
                        pg = dist.new_group(ranks=members)
                        if rank in members:
                            assert isinstance(pg, dist.ProcessGroup)
                            tp_group = pg
            if cp_size > 1:
                for dp_i in range(dp_size):
                    for tp_i in range(tp_size):
                        members = [
                            (dp_i * cp_size + cp_i) * tp_size + tp_i for cp_i in range(cp_size)
                        ]
                        pg = dist.new_group(ranks=members)
                        if rank in members:
                            assert isinstance(pg, dist.ProcessGroup)
                            cp_group = pg
            if dp_size > 1:
                for cp_i in range(cp_size):
                    for tp_i in range(tp_size):
                        members = [
                            (dp_i * cp_size + cp_i) * tp_size + tp_i for dp_i in range(dp_size)
                        ]
                        pg = dist.new_group(ranks=members)
                        if rank in members:
                            assert isinstance(pg, dist.ProcessGroup)
                            dp_group = pg
            if ep_size > 1:
                for ep_base in range(0, world_size, ep_size):
                    members = list(range(ep_base, ep_base + ep_size))
                    pg = dist.new_group(ranks=members)
                    if rank in members:
                        assert isinstance(pg, dist.ProcessGroup)
                        ep_group = pg

        return cls(
            world_size=world_size,
            rank=rank,
            tp_size=tp_size,
            tp_rank=tp_rank,
            tp_group=tp_group,
            cp_size=cp_size,
            cp_rank=cp_rank,
            cp_group=cp_group,
            dp_size=dp_size,
            dp_rank=dp_rank,
            dp_group=dp_group,
            ep_size=ep_size,
            ep_rank=ep_rank,
            ep_group=ep_group,
        )
