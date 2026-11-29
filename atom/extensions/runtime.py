# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The runtime a plugin's kernels bind to: a small read-only facade.

A plugin that runs inside ATOM's forward needs a few facts only ATOM knows (is
this call being recorded into a graph, how many rows are real, which process
groups are these) and one shared resource (the MoRI symmetric heap). They are
here, behind functions with contract tests, so that a change in ATOM's forward
context, in AITER's parallel state or in how the heap is brought up cannot
silently break a plugin: the tests fail in ATOM's CI first.

Nothing here imports torch, aiter or mori at import time. See
``docs/extensions_runtime.md`` for what a plugin may allocate, compile and create
when, and for what stays a direct import of ATOM or AITER.
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import threading
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger("atom")

# Bumped when a function below changes what it means (not when one is added).
CONTRACT_VERSION = 1

FUNCTIONS = (
    "is_capturing",
    "capture_rows",
    "valid_rows",
    "dp_rows",
    "graph_single_stream",
    "tp_group",
    "dp_group",
    "pcp_group",
    "ep_group",
    "custom_comm",
    "mori_heap",
    "mark_kv_sized",
    "late_allocation",
    "late_headroom_bytes",
    "release_graphs",
    "recapture_graphs",
)


class ExtensionUnavailable(RuntimeError):
    """The running ATOM does not provide something a plugin requires."""


def capabilities() -> dict[str, Any]:
    """What this ATOM provides, for a plugin's probe (``require``)."""
    return {"contract": CONTRACT_VERSION, "functions": list(FUNCTIONS)}


def require(*names: str, contract: int = 1) -> None:
    """Raise `ExtensionUnavailable` unless every function in ``names`` exists
    and this ATOM's contract is at least ``contract``."""
    missing = [n for n in names if n not in FUNCTIONS]
    if CONTRACT_VERSION < contract or missing:
        raise ExtensionUnavailable(
            f"this ATOM provides runtime contract {CONTRACT_VERSION} with "
            f"{list(FUNCTIONS)}; required: contract>={contract}, {list(names)}"
            + (f" (missing: {missing})" if missing else "")
        )


# -- the step and the graph being recorded ------------------------------------------


def _forward_context():
    """The current ATOM forward context, or None outside an ATOM forward."""
    try:
        from atom.utils.forward_context import get_forward_context

        return get_forward_context()
    except Exception:  # noqa: BLE001 - it asserts when none is set
        return None


def _stream_capturing() -> bool:
    try:
        import torch

        return torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing()
    except Exception:  # noqa: BLE001 - a build without CUDA
        return False


def is_capturing() -> bool:
    """Whether the code running now is being recorded into a graph: ATOM's capture
    loop (its eager warmup forward included: it forks exactly where the recording
    does) or any other stream capture."""
    context = _forward_context()
    return bool(getattr(context, "in_hipgraph", False)) or _stream_capturing()


def capture_rows() -> int | None:
    """While `is_capturing`, the pass's padded rows (``Context.running_tokens``): the
    bucket being recorded. None otherwise, and outside an ATOM forward."""
    if not is_capturing():
        return None
    context = getattr(_forward_context(), "context", None)
    return getattr(context, "running_tokens", None)


def valid_rows(padded: int):
    """The device tensor (``[1]`` int32) holding the pass's real row count, for a
    consumer of ``padded`` rows; None unless ``padded`` is the pass's whole rows
    (``running_tokens``): a consumer of any other subset runs every row. The
    tensor is read in place, so a captured kernel that takes it sees each replay's
    own count. None outside an ATOM forward."""
    try:
        from atom.utils.forward_context import pass_scheduled_tokens_gpu

        return pass_scheduled_tokens_gpu(padded)
    except Exception:  # noqa: BLE001 - outside an ATOM forward: all rows real
        return None


@dataclass(frozen=True)
class DpRows:
    """The pass's rows under data parallelism."""

    rows: int  # this rank's padded rows (``running_tokens``)
    per_rank: tuple[int, ...] | None  # every DP rank's, None when not exchanged
    unified: bool  # every rank decodes: ``rows`` is the group's number


def dp_rows() -> DpRows | None:
    """What a collective inside the forward must size by, not the local shape:
    the rows of every DP rank (None outside an ATOM forward)."""
    context = getattr(_forward_context(), "context", None)
    if context is None:
        return None
    return DpRows(
        int(context.running_tokens),
        getattr(context, "running_tokens_across_dp", None),
        bool(getattr(context, "running_tokens_are_unified", True)),
    )


def graph_single_stream() -> bool:
    """Whether a graph window must stay on one stream (``ATOM_GRAPH_SIDE_STREAMS``
    off: a fork that the graph records is bound to a hardware queue and can run
    several times slower). A plugin forks a side stream in a recording only when
    this is False."""
    try:
        from atom.utils.forward_context import graph_records_single_stream

        return bool(graph_records_single_stream())
    except Exception:  # noqa: BLE001 - outside an ATOM forward
        return False


# -- process groups -----------------------------------------------------------------


def tp_group():
    """AITER's tensor-parallel group coordinator. The attributes a plugin may
    rely on: ``world_size``, ``rank_in_group``, ``ranks``, ``cpu_group``,
    ``device_group``, ``device_communicator``. ``world_size`` is the logical TP
    width (ATOM's simulated TP makes the group report it)."""
    from aiter.dist.parallel_state import get_tp_group

    return get_tp_group()


def dp_group():
    from aiter.dist.parallel_state import get_dp_group

    return get_dp_group()


def pcp_group():
    from aiter.dist.parallel_state import get_pcp_group

    return get_pcp_group()


def ep_group():
    """The expert-parallel group, or None where there is none."""
    try:
        from aiter.dist.parallel_state import get_ep_group

        return get_ep_group()
    except AssertionError:  # not initialized
        return None


def custom_comm(group):
    """AITER's custom all-reduce object of ``group`` (``ca_comm``), or None."""
    return getattr(getattr(group, "device_communicator", None), "ca_comm", None)


# -- the MoRI symmetric heap --------------------------------------------------------

HEAP_GROUP_NAME = "mori"  # what aiter registers the heap's process group as
_UNITS = {"": 1, "K": 1 << 10, "M": 1 << 20, "G": 1 << 30, "T": 1 << 40}


class MoriHeapError(RuntimeError):
    """The MoRI heap cannot do what was asked."""


class MoriHeapIncompatible(MoriHeapError):
    """The requested group is not the heap's world."""


class HeapSealed(MoriHeapError):
    """An allocation after the KV cache was sized, outside `late_allocation`."""


def heap_size_bytes() -> int | None:
    """``MORI_SHMEM_HEAP_SIZE`` in bytes (``32G``, ``512M``, a number); None when
    unset. MoRI reads it once, when the heap comes up, so it must be set in the
    environment of every process before that."""
    raw = os.environ.get("MORI_SHMEM_HEAP_SIZE", "").strip().upper()
    if not raw:
        return None
    found = re.fullmatch(r"(\d+)\s*([KMGT]?)I?B?", raw)
    if found is None:
        raise MoriHeapError(f"MORI_SHMEM_HEAP_SIZE={raw!r} is not a size")
    return int(found.group(1)) * _UNITS[found.group(2)]


class _State:
    lock = threading.RLock()
    heap: MoriHeap | None = None
    kv_sized = False
    late_budget: int | None = None  # bytes a `late_allocation` block may take


def _dist():
    import torch.distributed as dist

    return dist


def _registered_group():
    """The process group the heap was brought up on (registered as "mori" by
    aiter's all-to-all manager or by `mori_heap`), or None before that. Not
    `shmem_npes()`: MoRI aborts the process when asked before it is initialized."""
    import torch

    try:
        return torch._C._distributed_c10d._resolve_process_group(HEAP_GROUP_NAME)
    except Exception:  # noqa: BLE001 - there is none (the error type is torch's)
        return None


def _cpu_group(group):
    return getattr(group, "cpu_group", group)


def _ranks(cpu_group) -> list[int]:
    return list(_dist().get_process_group_ranks(cpu_group))


def _ep_communicator():
    """The expert-parallel communicator when ATOM runs an all-to-all on it."""
    group = ep_group()
    comm = getattr(group, "device_communicator", None)
    if comm is not None and getattr(comm, "use_all2all", False):
        return group, comm
    return None, None


class MoriHeap:
    """The process's MoRI symmetric heap, as `mori_heap` hands it out.

    Allocations are collective over the heap's world: every rank makes the same
    ones, with the same sizes, in the same order (each is checked across ranks).
    There is no free: MoRI's VMM mode would return physical pages that other
    ranks' mappings still name, so memory taken here is the process's for good, and
    `create_tensor` by name returns the tensor it already made.
    """

    def __init__(self, cpu_group, owner: str):
        self._cpu_group = cpu_group
        self.owner = owner  # "aiter" (the EP all-to-all manager) or "extensions"
        self.ranks = _ranks(cpu_group)
        self.world = len(self.ranks)
        self.rank = _dist().get_rank(cpu_group)
        self._tensors: dict[str, tuple[Any, tuple, Any, int]] = {}
        self.allocated = 0

    def _check_group(self, group) -> None:
        if group is None:
            return
        ranks = _ranks(_cpu_group(group))
        if ranks != self.ranks:
            raise MoriHeapIncompatible(
                f"the MoRI heap spans ranks {self.ranks}; the group asked for is "
                f"{ranks}. Allocations are collective over the heap's world, so a "
                "plugin takes the heap's own group (ATOM's EP group when ATOM runs "
                "expert parallel)"
            )

    def create_tensor(self, name: str, shape, dtype):
        """The symmetric tensor ``name`` (made once; later calls with the same
        shape and dtype return it). Not while a graph is being recorded (MoRI
        synchronizes the device), not after the KV cache was sized except inside
        `late_allocation`, not past ``MORI_SHMEM_HEAP_SIZE``."""
        import torch

        shape = tuple(int(s) for s in shape)
        held = self._tensors.get(name)
        if held is not None:
            if held[1] != shape or held[2] != dtype:
                raise MoriHeapError(
                    f"heap tensor {name!r} exists as {held[1]} {held[2]}, asked for "
                    f"{shape} {dtype}"
                )
            return held[0]
        if is_capturing():
            raise MoriHeapError(
                f"heap tensor {name!r}: a heap allocation synchronizes the device, "
                "which a graph recording does not allow; allocate before capture"
            )
        nbytes = torch.Size(shape).numel() * dtype.itemsize
        self._admit(name, nbytes)
        self._agree(name, shape, dtype)
        from mori.shmem import mori_shmem_create_tensor

        tensor = mori_shmem_create_tensor(shape, dtype)
        self._tensors[name] = (tensor, shape, dtype, nbytes)
        self.allocated += nbytes
        if _State.late_budget is not None:
            _State.late_budget -= nbytes
        return tensor

    def _admit(self, name: str, nbytes: int) -> None:
        if _State.kv_sized:
            if _State.late_budget is None:
                raise HeapSealed(
                    f"heap tensor {name!r}: the KV cache is sized, and what the "
                    "profile did not count may not fit; wrap a deliberate "
                    "allocation in late_allocation(budget)"
                )
            if nbytes > _State.late_budget:
                raise HeapSealed(
                    f"heap tensor {name!r} needs {nbytes} bytes, the late "
                    f"allocation has {_State.late_budget} left"
                )
        size = heap_size_bytes()
        if size is not None and self.allocated + nbytes > size:
            raise MoriHeapError(
                f"heap tensor {name!r}: {self.allocated} + {nbytes} bytes exceed "
                f"MORI_SHMEM_HEAP_SIZE ({size})"
            )

    def _agree(self, name: str, shape, dtype) -> None:
        """Every rank asks for the same tensor in the same order, or the
        symmetric addresses no longer line up."""
        if self.world == 1:
            return
        mine = (name, shape, str(dtype))
        seen: list[Any] = [None] * self.world
        _dist().all_gather_object(seen, mine, group=self._cpu_group)
        if any(other != mine for other in seen):
            raise MoriHeapError(
                f"ranks allocate different heap tensors at this step: {seen}; "
                "every rank makes the same allocations in the same order"
            )

    def peer(self, tensor, pe: int):
        """``tensor`` as processing element ``pe`` maps it."""
        from mori.shmem import symm_mori_shmem_tensor

        return symm_mori_shmem_tensor(tensor, pe)

    def barrier(self) -> None:
        """``shmem_barrier_all``: every rank of the heap, device-synchronized."""
        from mori.shmem import shmem_barrier_all

        shmem_barrier_all()

    def names(self) -> tuple[str, ...]:
        return tuple(self._tensors)

    def remaining_bytes(self) -> int | None:
        """What is left of ``MORI_SHMEM_HEAP_SIZE`` (None: the size is not set). The
        heap's whole size is committed on the device when it comes up, so a tensor
        taken from it costs no further device memory."""
        size = heap_size_bytes()
        return None if size is None else max(0, size - self.allocated)


def _is_gfx125x() -> bool:
    try:
        from aiter.jit.utils.chip_info import get_gfx_runtime

        return get_gfx_runtime().startswith("gfx125")
    except Exception:  # noqa: BLE001 - no aiter: not that arch
        return False


def _init_heap_on(cpu_group) -> None:
    """What aiter's ``MoriAll2AllManager._init_mori_shmem`` does: register the CPU
    group as "mori" and initialize shmem on it. Registering twice raises, and
    initializing twice is not defined, so only the caller that finds no "mori"
    group runs it (and a lost race is the same as a found group)."""
    import mori
    import torch

    ranks = _ranks(cpu_group)
    if ranks[0] != 0:
        # `shmem_torch_process_group_init` has the group's first rank make the unique
        # id and broadcasts it from *global* rank 0 (`broadcast_object_list(src=0)`):
        # a group that does not start at global rank 0 fails inside MoRI (measured).
        raise MoriHeapError(
            f"the MoRI heap cannot be brought up on ranks {ranks}: MoRI broadcasts its "
            "unique id from global rank 0, so the group must start at it (the heap's "
            "world is the whole job or a group that contains rank 0 first)"
        )
    try:
        torch._C._distributed_c10d._register_process_group(HEAP_GROUP_NAME, cpu_group)
    except RuntimeError as error:
        if "already registered" in str(error):
            return  # brought up meanwhile, by aiter or by another copy of this
        raise
    mori.shmem.shmem_torch_process_group_init(HEAP_GROUP_NAME)


def _admit_bring_up() -> None:
    """Bringing the heap up commits ``MORI_SHMEM_HEAP_SIZE`` bytes of device memory at
    once (measured: the whole size at init, none at ``shmem_malloc``). After the KV
    sizing nothing counts that, so it takes a deliberate `late_allocation` of at least
    the heap's size."""
    if not _State.kv_sized:
        return
    size = heap_size_bytes()
    if _State.late_budget is None or size is None or _State.late_budget < size:
        raise HeapSealed(
            "the KV cache is sized, and bringing up the MoRI heap commits "
            f"MORI_SHMEM_HEAP_SIZE ({size}) bytes of device memory the sizing did not "
            "count: bring it up in pre_warmup, or inside late_allocation(budget) with "
            "a budget of at least the heap size (late_headroom_bytes says what fits)"
        )


def mori_heap(group=None) -> MoriHeap:
    """The process's MoRI symmetric heap; idempotent.

    Where ATOM/AITER already brought it up (expert parallelism with a MoRI
    all-to-all: aiter's manager registers the group "mori" and initializes shmem)
    the heap is returned after checking that ``group`` is its world. Otherwise it is
    initialized once, here, on ``group``. ``group``: an AITER group coordinator or a
    CPU process group; None: ATOM's EP group.

    Where ATOM runs an all-to-all on the EP group, the heap is brought up by asking
    that communicator for its manager, never by initializing shmem first: aiter's
    manager registers "mori" itself and would then fail.
    """
    with _State.lock:
        if _State.heap is not None:
            _State.heap._check_group(group)
            return _State.heap
        if _is_gfx125x():
            raise MoriHeapError("MoRI shmem is not supported on gfx125x")
        owner = "aiter"
        registered = _registered_group()
        if registered is None:
            _admit_bring_up()
            ep, comm = _ep_communicator()
            if comm is not None and (
                group is None or _ranks(_cpu_group(group)) == _ranks(ep.cpu_group)
            ):
                comm.get_or_create_all2all_manager()  # brings the heap up
                registered = _registered_group()
            if registered is None:
                cpu = _cpu_group(group if group is not None else ep)
                if cpu is None:
                    raise MoriHeapError(
                        "no group to bring the MoRI heap up on: pass one"
                    )
                _init_heap_on(cpu)
                registered = _registered_group()
                owner = "extensions"
        heap = MoriHeap(registered, owner)
        heap._check_group(group)
        _State.heap = heap
        logger.info(
            "extensions: MoRI heap on ranks %s (brought up by %s, size %s)",
            heap.ranks,
            owner,
            os.environ.get("MORI_SHMEM_HEAP_SIZE", "default"),
        )
        return heap


def mark_kv_sized() -> None:
    """Called by the model runner once the KV cache is sized: from here a heap
    allocation must be a deliberate `late_allocation`."""
    _State.kv_sized = True


@contextlib.contextmanager
def late_allocation(budget_bytes: int):
    """Allow heap allocations of up to ``budget_bytes`` in all after the KV cache
    was sized (a plugin that switches what it runs), collectively: inside a drained
    ``collective_rpc``, the same budget on every rank. Tensors of a heap that is
    already up cost no device memory (see `MoriHeap.remaining_bytes`); bringing the
    heap up inside this block needs a budget of at least its size, and
    `late_headroom_bytes` says what the device can still give."""
    if _State.late_budget is not None:
        raise MoriHeapError("late_allocation does not nest")
    _State.late_budget = int(budget_bytes)
    try:
        yield
    finally:
        _State.late_budget = None


def late_headroom_bytes(group=None, reserve_fraction: float = 0.02) -> int:
    """Device memory every rank of ``group`` (a CPU group or coordinator; None: this
    rank alone) still has beyond a reserve of ``reserve_fraction`` of the device (the
    margin ATOM's KV sizing keeps): the most a plugin's own allocations after the
    sizing (torch tensors, IPC windows, JIT) or a heap bring-up may take."""
    import torch

    free, total = torch.cuda.mem_get_info()
    mine = max(0, int(free - reserve_fraction * total))
    cpu = _cpu_group(group)
    if cpu is None:
        return mine
    from atom.distributed.group_agreement import group_min

    return group_min(mine, cpu)


# -- the graphs ---------------------------------------------------------------------


def release_graphs(runner) -> None:
    """Drop every captured graph of ``runner`` (the replayed addresses are about to
    change); `recapture_graphs` records them again."""
    from atom.rollout.memory_manager import release_cudagraphs

    release_cudagraphs(runner)


def recapture_graphs(runner) -> bool:
    """Record ``runner``'s graphs again (``capture_cudagraph``, whose events fire).
    Raises when the capture fails: no silent fall back to eager. Returns False for an
    eager runner."""
    if getattr(runner, "enforce_eager", True):
        return False
    runner.capture_cudagraph()
    runner._graphs_released_for_sleep = False
    if hasattr(runner, "_graphs_backup_keys"):
        del runner._graphs_backup_keys
    return True


def _reset_for_testing() -> None:
    _State.heap = None
    _State.kv_sized = False
    _State.late_budget = None
