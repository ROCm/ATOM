# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""EPLB expert-weight migration transports and the background async worker.

Every transport is an `EplbCommunicator`, built by `create_eplb_communicator`
from ``EPLBConfig.communicator`` over the process groups `create_eplb_groups`
makes once for all of a manager's placements:

  - ``rccl``: ``batch_isend_irecv`` on a dedicated RCCL migration group (the
    EP ranks, apart from the EP group the forward's collectives run on);
    synchronous only.
  - ``mori_cco``: MoRI CCO symmetric window (``alloc_mem`` +
    ``register_window`` + ``DevCommHandle`` flat LSA VA); senders copy rows
    straight from the live weights into the peers' windows with one batched
    Triton kernel. Needs every EP rank in one LSA domain
    (``lsa_size >= world_size``): intra-node XGMI, or one scale-up fabric.
  - ``mori_io_fabric``: MoRIIO ``BackendType.FABRIC`` sender push
    (``session.batch_write``) over a ``mori.io.fabric_alloc`` slab of
    ``(num_buffers + 1) * layer_bytes``; needs fabric-capable GPUs.
  - ``mori_io_rdma``: MoRIIO ``BackendType.RDMA`` sender push over a staging
    slab of the same size, registered with the NIC once, before KV cache
    sizing.
  - ``symm_mem``: the first of ``mori_cco`` -> ``mori_io_fabric`` ->
    ``mori_io_rdma`` every EP rank can build, agreed in lockstep.

The MoRI transports fence on Gloo CPU groups only (after synchronizing their
stream), never on a GPU spin barrier, which can deadlock cooperative MegaMoE
kernels. Under ``use_async`` the background worker's transfer barriers run on
a second Gloo group with a bounded timeout (`EplbGroups.runtime`), so the
worker thread and the main thread's per-step votes (`EplbGroups.main`) never
interleave collectives on one group.
"""

from __future__ import annotations

import contextlib
import ctypes
import logging
import threading
import time
import uuid
import warnings
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

import torch

from atom.distributed.group_agreement import group_agree, group_max, group_max_each
from atom.utils.hip_runtime import clear_hip_last_error
from atom.utils.network import get_ip

logger = logging.getLogger("atom")

# Alignment for slicing multiple tensors out of one flat symmetric byte buffer.
_SLAB_ALIGN = 256
# MoRI CCO VMM allocation page granularity (2 MiB on gfx1250).
_CCO_ALLOC_GRANULARITY = 2 << 20
# VMM room past the window for the resource window ``create_dev_comm()`` takes
# in this rank's slot: one granule, as MegaMoE sizes it (``_CCO_DEVCOMM_BYTES``
# in ``atom/model_ops/fused_moe/mori_v2_prepare_finalize.py``).
_CCO_DEVCOMM_BYTES = 2 << 20
# Persistent CTA count and per-iteration uint64 block size for the batched
# direct peer-pointer Triton P2P copy kernel (kept small so background EPLB
# copies barely contend with concurrent forward / MegaMoE compute kernels).
_CCO_P2P_NUM_PROGRAMS = 16
_CCO_P2P_BLOCK_ELEMS = 1024
# Largest RDMA memory region a slab registers. The NICs refuse a single MR
# past ~2 GiB, which KV transfer stays under with ``MAX_RDMA_CHUNK_BYTES``
# (just under 2 GiB, ``atom/kv_transfer/disaggregation/utils.py``); EPLB's RDMA
# runs were measured with 1 GiB regions.
_RDMA_MAX_MR_BYTES = 1 << 30
# Gloo timeout of the async worker's transfer group: a failed peer parks the
# other ranks' worker barriers this long at most.
_EPLB_WORKER_CPU_GROUP_TIMEOUT = timedelta(seconds=30)


def _round_up(value: int, align: int) -> int:
    return ((value + align - 1) // align) * align


def _as_flat_u8(tensor: torch.Tensor) -> torch.Tensor:
    """View a contiguous tensor as 1-D uint8 for dtype-agnostic byte copies
    (handles packed low-bit dtypes like float4_e2m1fn_x2 and fp8 variants)."""
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    return tensor.view(torch.uint8).reshape(-1)


def _compute_layer_slab_layout(
    layer_tensors: Sequence[torch.Tensor],
    align: int = _SLAB_ALIGN,
) -> tuple[list[int], int]:
    """Return ``(offsets, total_bytes)`` for packing ``layer_tensors`` into a
    single contiguous uint8 slab with ``align``-byte alignment per tensor."""
    offsets: list[int] = []
    cursor = 0
    for t in layer_tensors:
        offsets.append(cursor)
        cursor += _round_up(t.nbytes, align)
    return offsets, cursor


def _slice_layer_views(
    flat_u8: torch.Tensor,
    template_layer: Sequence[torch.Tensor],
    offsets: Sequence[int],
    base_offset: int = 0,
) -> list[torch.Tensor]:
    """Create typed, shaped tensor views aliasing ``flat_u8`` at ``offsets``."""
    views: list[torch.Tensor] = []
    for off, tmpl in zip(offsets, template_layer):
        start = base_offset + off
        end = start + tmpl.nbytes
        views.append(flat_u8[start:end].view(tmpl.dtype).view(tmpl.shape))
    return views


def _drain_hip_error(call: str) -> None:
    """``call`` failed and left its error as HIP's last error (mori does not
    reset it on that failure return), which torch would raise at its next
    launch -- the next ``symm_mem`` candidate's first one: reset it."""
    code = clear_hip_last_error()
    if code:
        logger.info("EPLB: %s failed; reset HIP last error %d", call, code)


def _sync_stream(stream: torch.cuda.Stream | None) -> None:
    if stream is not None:
        stream.synchronize()
    elif torch.cuda.is_available():
        torch.cuda.current_stream().synchronize()


def _cpu_barrier(cpu_group: Any) -> None:
    """Host-only collective barrier over a Gloo CPU process group."""
    flag = torch.zeros(1, dtype=torch.int32, device="cpu")
    torch.distributed.all_reduce(flag, group=cpu_group)


def _stream_ctx(stream: torch.cuda.Stream | None):
    if stream is not None:
        return torch.cuda.stream(stream)
    return contextlib.nullcontext()


@contextlib.contextmanager
def _voted(cpu_group: Any, what: str) -> Iterator[None]:
    """Run the block, then agree over ``cpu_group`` that every rank's block
    succeeded: a rank whose block raised (any exception) votes failure and
    re-raises; the others raise that ``what`` failed on a peer rank. No rank
    leaves the vote early, so a one-rank failure fails every rank at once
    instead of parking the others until the group's timeout."""
    try:
        yield
    except BaseException:
        group_max(1, cpu_group)
        raise
    if group_max(0, cpu_group):
        raise RuntimeError(f"{what} failed on a peer rank")


def _wait_all(statuses: Sequence[tuple[int, Any]]) -> None:
    """Wait for every issued write, even after one wait raises (a write
    nobody waited on could still land in a slot reused next); then raise the
    first error."""
    first: BaseException | None = None
    for _dst_rank, status in statuses:
        try:
            status.Wait()
        except BaseException as exc:
            if first is None:
                first = exc
            logger.exception("EPLB: MoRIIO transfer wait failed")
    if first is not None:
        raise first


def _validate_uniform_layers(
    template_layer: Sequence[torch.Tensor],
    expert_weights_of_layer: dict[int, list[torch.Tensor]],
) -> None:
    """Verify every layer's expert weight tensors match ``template_layer``."""
    expected = [(tuple(t.shape), t.dtype, t.nbytes) for t in template_layer]
    for layer_id, layer_tensors in expert_weights_of_layer.items():
        actual = [(tuple(t.shape), t.dtype, t.nbytes) for t in layer_tensors]
        if actual != expected:
            raise ValueError(
                f"EPLB MoRI communicator requires uniform per-layer tensor "
                f"layouts; layer {layer_id} has {actual}, expected {expected}"
            )


class _ProbeFallbackError(RuntimeError):
    """Raised when every rank agrees in lockstep that a candidate backend is
    unavailable during ``symm_mem`` auto-selection."""


class _ExternalPtrOwner:
    """Exposes a raw device or host pointer to PyTorch without copying and
    optionally invokes ``free_fn(ptr)`` on release / GC."""

    def __init__(
        self,
        ptr: int,
        nbytes: int,
        free_fn: Callable[[int], None] | None = None,
    ) -> None:
        self.ptr = int(ptr)
        self.nbytes = int(nbytes)
        self._free_fn = free_fn
        self.__cuda_array_interface__ = {
            "shape": (self.nbytes,),
            "typestr": "|u1",
            "data": (self.ptr, False),
            "version": 3,
            "strides": None,
        }

    def release(self) -> None:
        fn = self._free_fn
        self._free_fn = None
        if fn is not None and self.ptr:
            try:
                fn(self.ptr)
            except Exception:
                logger.exception("EPLB: freeing buffer %#x failed", self.ptr)

    def __del__(self) -> None:
        self.release()


def _wrap_external_ptr(
    owner: _ExternalPtrOwner, device: torch.device, label: str
) -> torch.Tensor:
    """Alias ``owner``'s raw pointer as a flat 1-D ``uint8`` tensor on
    ``device``, raising ``RuntimeError`` if PyTorch copies instead of aliasing."""
    if device.type == "cuda":
        flat = torch.as_tensor(owner, device=device)
    else:
        buf = (ctypes.c_uint8 * owner.nbytes).from_address(owner.ptr)
        flat = torch.frombuffer(buf, dtype=torch.uint8)
    if flat.data_ptr() != owner.ptr:
        raise RuntimeError(
            f"Wrapping {label} copied instead of aliasing "
            f"({flat.data_ptr():#x} != {owner.ptr:#x})"
        )
    return flat


# ---------------------------------------------------------------------------
# Process groups and the communicator interface
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EplbGroups:
    """The process groups over the EP ranks a manager's communicators share
    (`create_eplb_groups`). For ``rccl`` both are the RCCL migration group,
    which its P2P, its barrier and the has-prefill vote run on. For MoRI they
    are Gloo groups: ``main`` carries startup, the load reduction, the barrier
    and the main thread's per-step votes, ``runtime`` the transfer fences, a
    second group with a bounded timeout under ``use_async``."""

    main: Any
    runtime: Any


def create_eplb_groups(
    backend: str, ranks: list[int], *, use_async: bool
) -> EplbGroups:
    """The groups ``backend``'s communicators run on, over ``ranks`` (the EP
    group's, in its order, so the plan's EP-relative peer ranks stay valid).
    Collective over the default group: every rank calls it."""
    if backend == "rccl":
        # Apart from the EP group: RCCL matches P2P per (peer, op order) on a
        # communicator, so a migration send sharing it with in-flight forward
        # ops to the same peer could cross-match and hang.
        group = torch.distributed.new_group(ranks=ranks)
        # batch_isend_irecv must not be a new RCCL group's first collective
        # when only some ranks take part (fill_redundant's P2P): every rank
        # joins this barrier first.
        torch.distributed.barrier(group=group)
        return EplbGroups(main=group, runtime=group)
    main = torch.distributed.new_group(ranks=ranks, backend="gloo")
    runtime = (
        torch.distributed.new_group(
            ranks=ranks, backend="gloo", timeout=_EPLB_WORKER_CPU_GROUP_TIMEOUT
        )
        if use_async
        else main
    )
    return EplbGroups(main=main, runtime=runtime)


class EplbCommunicator(ABC):
    """Transport for EPLB expert weight migration, one per placement.

    The manager reads what it needs from it -- the receive buffers it owns,
    the group the load counts reduce over, the fence after a migration, the
    has-prefill vote -- and never the backend's name."""

    _active_slot: int = 0
    _stream: torch.cuda.Stream | None = None

    @property
    def needs_recv_rows(self) -> bool:
        """Whether ``set_transfer_context`` requires every rank's ``recv_rows``
        (mapping ``logical_expert_id -> dst_slot`` in the receiver's buffer)."""
        return False

    @property
    def owned_expert_buffers(self) -> list[list[torch.Tensor]] | None:
        """All backend-allocated receive buffer slots (for multi-buffer async
        pipelining), or ``None`` if buffers are managed externally."""
        return None

    @property
    def num_recv_buffers(self) -> int:
        """Number of independent receive buffer slots supported by this
        communicator (1 for sync/single-buffer, >=2 for ring-buffer async)."""
        return 1

    @property
    def load_cpu_group(self) -> Any | None:
        """The Gloo group the load window's counts reduce over; None: the EP
        group's device group."""
        return None

    @property
    def active_buffer_slot(self) -> int:
        """Currently selected receive buffer slot for the next ``execute()``."""
        return self._active_slot

    def set_buffer_slot(self, slot: int) -> None:
        """Select which receive buffer slot ``execute()`` writes into."""
        n = self.num_recv_buffers
        if not (0 <= slot < n):
            raise ValueError(f"buffer slot {slot} out of range [0, {n})")
        self._active_slot = int(slot)

    def set_stream(self, stream: torch.cuda.Stream | None) -> None:
        self._stream = stream

    def set_transfer_context(
        self,
        *,
        num_logical_experts: int,
        recv_rows_by_rank: Sequence[dict[int, int]] | None,
    ) -> None:
        """Provide per-layer global placement context before add_send/add_recv."""

    @abstractmethod
    def add_send(
        self,
        tensors: list[torch.Tensor],
        dst_rank: int,
        logical_expert_id: int,
        src_slot: int,
    ) -> None:
        """Enqueue sending one expert's weight slices to ``dst_rank``."""

    @abstractmethod
    def add_recv(
        self,
        tensors: list[torch.Tensor],
        src_rank: int,
        logical_expert_id: int,
        dst_slot: int,
    ) -> None:
        """Enqueue receiving one expert's weight slices from ``src_rank``."""

    @abstractmethod
    def execute(self) -> None:
        """Complete all enqueued transfers for the current layer.

        Upon return, all received data has landed in the local receive buffer
        and it is safe for the caller to run ``move_from_buffer`` and update
        live weights without racing remote readers/writers.
        """

    @abstractmethod
    def barrier(self) -> None:
        """Return once every EP rank got here: after a migration, no rank
        runs on while another still copies (main thread)."""

    @abstractmethod
    def any_rank(self, flag: bool) -> bool:
        """``flag`` ORed over the EP ranks (main thread)."""

    def close(self) -> None:
        """Release any registered handles / fabric allocations."""


# ---------------------------------------------------------------------------
# RCCL (``rccl``)
# ---------------------------------------------------------------------------


def _effective_p2p_chunk_size(*, requested: int, num_logical_experts: int) -> int:
    if num_logical_experts <= 1:
        return 1
    req = max(1, int(requested))
    max_allowed = num_logical_experts - 1
    if req > max_allowed:
        logger.warning(
            "EPLB ROCm P2P chunk size clamped from %d to %d "
            "(must be < num_logical_experts=%d).",
            req,
            max_allowed,
            num_logical_experts,
        )
        return max_allowed
    return req


def _as_p2p_bytes(t: torch.Tensor) -> torch.Tensor:
    """Reinterpret a tensor as uint8 for NCCL/RCCL P2P.

    NCCL/RCCL send/recv rejects packed low-bit dtypes (e.g. float4_e2m1fn_x2)
    and some fp8 dtypes. Weight migration is a raw byte copy, so a uint8 view is
    dtype-agnostic and correct. Both send and recv apply this, so element counts
    stay matched. The slice must be contiguous (true for empty_like temp buffers
    and contiguous expert-weight rows) so the uint8 view aliases the same storage
    — required for irecv to write into the real buffer rather than a copy.
    """
    if t.dtype == torch.uint8:
        return t
    if not t.is_contiguous():
        t = t.contiguous()
    return t.view(torch.uint8)


def _execute_batched_p2p_ops(
    *,
    ops_by_logical: dict[int, list[Any]],
    num_logical_experts: int,
    p2p_batch_chunk_size: int,
    cuda_stream: torch.cuda.Stream | None = None,
) -> None:
    total_ops = sum(len(v) for v in ops_by_logical.values())
    if total_ops == 0:
        return
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        raise RuntimeError(
            "torch.distributed must be initialized for EPLB migration P2P"
        )

    chunk = _effective_p2p_chunk_size(
        requested=p2p_batch_chunk_size, num_logical_experts=num_logical_experts
    )

    with _stream_ctx(cuda_stream):
        for start in range(0, num_logical_experts, chunk):
            end = min(start + chunk, num_logical_experts)
            batch = []
            for logical_id in range(start, end):
                batch.extend(ops_by_logical.get(logical_id, []))
            if not batch:
                continue
            reqs = torch.distributed.batch_isend_irecv(batch)
            for req in reqs:
                req.wait()


class RcclEplbCommunicator(EplbCommunicator):
    """``batch_isend_irecv`` on the RCCL migration group (`EplbGroups.main`),
    on the caller's stream, ``p2p_batch_chunk_size`` logical experts a batch.
    Synchronous only: background RCCL P2P collides with the forward's
    collectives and HIP graphs (``EPLBConfig`` refuses it with ``use_async``)."""

    def __init__(self, *, groups: EplbGroups, p2p_batch_chunk_size: int) -> None:
        self._migration_group = groups.main
        self._p2p_batch_chunk_size = int(p2p_batch_chunk_size)
        self._num_logical_experts = 0
        self._ops_by_logical: dict[int, list[Any]] = {}

    def set_transfer_context(
        self,
        *,
        num_logical_experts: int,
        recv_rows_by_rank: Sequence[dict[int, int]] | None,
    ) -> None:
        self._num_logical_experts = int(num_logical_experts)

    def add_send(
        self,
        tensors: list[torch.Tensor],
        dst_rank: int,
        logical_expert_id: int,
        src_slot: int,
    ) -> None:
        ops = self._ops_by_logical.setdefault(logical_expert_id, [])
        for t in tensors:
            ops.append(
                torch.distributed.P2POp(
                    torch.distributed.isend,
                    _as_p2p_bytes(t),
                    dst_rank,
                    self._migration_group,
                )
            )

    def add_recv(
        self,
        tensors: list[torch.Tensor],
        src_rank: int,
        logical_expert_id: int,
        dst_slot: int,
    ) -> None:
        ops = self._ops_by_logical.setdefault(logical_expert_id, [])
        for t in tensors:
            ops.append(
                torch.distributed.P2POp(
                    torch.distributed.irecv,
                    _as_p2p_bytes(t),
                    src_rank,
                    self._migration_group,
                )
            )

    def execute(self) -> None:
        ops_by_logical, self._ops_by_logical = self._ops_by_logical, {}
        _execute_batched_p2p_ops(
            ops_by_logical=ops_by_logical,
            num_logical_experts=self._num_logical_experts,
            p2p_batch_chunk_size=self._p2p_batch_chunk_size,
            cuda_stream=self._stream,
        )

    def barrier(self) -> None:
        torch.distributed.barrier(group=self._migration_group)

    def any_rank(self, flag: bool) -> bool:
        reduced = torch.tensor([int(flag)], device="cuda", dtype=torch.int32)
        torch.distributed.all_reduce(
            reduced, op=torch.distributed.ReduceOp.MAX, group=self._migration_group
        )
        return bool(reduced.item())


# ---------------------------------------------------------------------------
# MoRI transports: shared sender-push base
# ---------------------------------------------------------------------------


class _MoriEplbCommunicator(EplbCommunicator):
    """What the MoRI transports share: a sender pushes each row into the
    receiver's buffer slot found from ``recv_rows_by_rank`` (``add_recv`` is
    a no-op), into receive buffers the communicator owns, fenced on Gloo
    (`EplbGroups`), and the load counts reduce over the main Gloo group."""

    def _init_common(
        self,
        *,
        groups: EplbGroups,
        rank: int,
        world_size: int,
        template_layer: Sequence[torch.Tensor],
        expert_weights_of_layer: dict[int, list[torch.Tensor]],
        num_buffers: int,
    ) -> None:
        if int(num_buffers) < 1:
            raise ValueError(f"num_buffers must be >= 1, got {num_buffers}")
        _validate_uniform_layers(template_layer, expert_weights_of_layer)
        self._main_group = groups.main
        self._runtime_group = groups.runtime
        self._rank = int(rank)
        self._world_size = int(world_size)
        self._num_buffers = int(num_buffers)
        self._active_slot = 0
        self._stream: torch.cuda.Stream | None = None
        self._recv_buffers: list[list[torch.Tensor]] = []
        self._recv_rows_by_rank: Sequence[dict[int, int]] = []

    @property
    def needs_recv_rows(self) -> bool:
        return True

    @property
    def owned_expert_buffers(self) -> list[list[torch.Tensor]]:
        return self._recv_buffers

    @property
    def num_recv_buffers(self) -> int:
        return self._num_buffers

    @property
    def load_cpu_group(self) -> Any:
        return self._main_group

    def set_transfer_context(
        self,
        *,
        num_logical_experts: int,
        recv_rows_by_rank: Sequence[dict[int, int]] | None,
    ) -> None:
        assert (
            recv_rows_by_rank is not None
        ), f"{type(self).__name__} requires recv_rows_by_rank"
        self._recv_rows_by_rank = recv_rows_by_rank

    def add_recv(
        self,
        tensors: list[torch.Tensor],
        src_rank: int,
        logical_expert_id: int,
        dst_slot: int,
    ) -> None:
        # No-op: the sender pushes into our receive buffer in execute().
        pass

    def barrier(self) -> None:
        _sync_stream(None)
        _cpu_barrier(self._main_group)

    def any_rank(self, flag: bool) -> bool:
        return bool(group_max(int(flag), self._main_group))


# ---------------------------------------------------------------------------
# MoRIIO staging-slab base (FABRIC and RDMA)
# ---------------------------------------------------------------------------


def _build_mr_spans(
    layer_bytes: int,
    num_buffers: int,
    max_mr_bytes: int | None,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]], bool]:
    """Return ``(send_spans, recv_spans, unified)`` as ``(offset, length)``
    slices covering the ``(num_buffers + 1) * layer_bytes`` slab.

    When ``max_mr_bytes`` is None or the entire slab fits in one MR, a single
    unified MR covers both send and receive regions (1 MR, 1 session/peer).
    Otherwise each receive slot and the send staging slot are sliced into
    contiguous regions of at most ``max_mr_bytes`` bytes.
    """
    total_bytes = (num_buffers + 1) * layer_bytes
    if max_mr_bytes is None or total_bytes <= max_mr_bytes:
        single = [(0, total_bytes)]
        return single, single, True

    if max_mr_bytes < 1:
        raise ValueError(f"max_mr_bytes must be >= 1, got {max_mr_bytes}")

    def _slice_range(start: int, end: int) -> list[tuple[int, int]]:
        spans: list[tuple[int, int]] = []
        pos = start
        while pos < end:
            chunk = min(max_mr_bytes, end - pos)
            spans.append((pos, chunk))
            pos += chunk
        return spans

    recv_spans: list[tuple[int, int]] = []
    for slot in range(num_buffers):
        recv_spans.extend(_slice_range(slot * layer_bytes, (slot + 1) * layer_bytes))
    send_spans = _slice_range(num_buffers * layer_bytes, total_bytes)
    return send_spans, recv_spans, False


def _find_span_index(spans: Sequence[tuple[int, int]], offset: int) -> int:
    for idx, (start, length) in enumerate(spans):
        if start <= offset < start + length:
            return idx
    raise IndexError(f"Offset {offset} outside registered MR spans {spans}")


def _split_into_mr_ops(
    local_off: int,
    remote_off: int,
    nbytes: int,
    send_spans: Sequence[tuple[int, int]],
    recv_spans: Sequence[tuple[int, int]],
) -> list[tuple[int, int, int, int, int]]:
    """Split one logical ``(local_off, remote_off, nbytes)`` write across
    registered ``(send_span_idx, recv_span_idx, local_rel_off, remote_rel_off, seg_bytes)``
    segments so every ``batch_write`` op stays inside one MR pair."""
    if nbytes <= 0:
        return []
    s_idx = _find_span_index(send_spans, local_off)
    r_idx = _find_span_index(recv_spans, remote_off)
    cur_l = local_off
    cur_r = remote_off
    rem = nbytes
    ops: list[tuple[int, int, int, int, int]] = []
    while rem > 0:
        s_start, s_len = send_spans[s_idx]
        r_start, r_len = recv_spans[r_idx]
        s_rel = cur_l - s_start
        r_rel = cur_r - r_start
        seg = min(rem, s_len - s_rel, r_len - r_rel)
        ops.append((s_idx, r_idx, s_rel, r_rel, seg))
        cur_l += seg
        cur_r += seg
        rem -= seg
        if cur_l >= s_start + s_len:
            s_idx += 1
        if cur_r >= r_start + r_len:
            r_idx += 1
    return ops


@dataclass
class _SharedRdmaEngineHolder:
    engine: Any
    refcount: int = 0
    registered_peers: set[bytes] = field(default_factory=set)


_SHARED_RDMA_LOCK = threading.Lock()
_SHARED_RDMA_ENGINES: dict[tuple[int, int, str, int, int], _SharedRdmaEngineHolder] = {}


class _MoriIoSlabCommunicator(_MoriEplbCommunicator):
    """Shared sender-push MoRIIO communicator over one ``(num_buffers + 1) *
    layer_bytes`` slab: ``[recv_0 | ... | recv_{N-1} | send_staging]``.

    Subclasses specialize only slab allocation and backend creation
    (``MoriIoFabricEplbCommunicator`` and ``MoriIoRdmaEplbCommunicator``).
    """

    _BACKEND_TAG: str = ""
    _MAX_MR_BYTES: int | None = None

    def __init__(
        self,
        *,
        groups: EplbGroups,
        rank: int,
        world_size: int,
        template_layer: Sequence[torch.Tensor],
        expert_weights_of_layer: dict[int, list[torch.Tensor]],
        num_buffers: int,
        local_ip: str | None = None,
        mori_io_module: Any = None,
        probe_consensus: bool = False,
        max_mr_bytes: int | None = None,
    ) -> None:
        if not template_layer:
            raise ValueError(f"{type(self).__name__} requires non-empty layer")
        self._init_common(
            groups=groups,
            rank=rank,
            world_size=world_size,
            template_layer=template_layer,
            expert_weights_of_layer=expert_weights_of_layer,
            num_buffers=num_buffers,
        )
        self._owner: _ExternalPtrOwner | None = None
        self._flat_u8: torch.Tensor | None = None
        self._send_staging: list[torch.Tensor] = []
        self._send_descs: list[Any] = []
        self._recv_descs: list[Any] = []
        self._engine: Any = None
        self._registered_peers: set[bytes] = set()
        self._sessions: dict[tuple[int, int, int], Any] = {}
        # (src_tensors, dst_rank, dst_slot, src_slot)
        self._sends: list[tuple[list[torch.Tensor], int, int, int]] = []

        device = template_layer[0].device
        self._device = device
        self._device_id = (
            int(device.index)
            if device.index is not None
            else (torch.cuda.current_device() if device.type == "cuda" else 0)
        )

        self._offsets, self._layer_bytes = _compute_layer_slab_layout(template_layer)
        self._tensor_row_bytes = [t.nbytes // int(t.shape[0]) for t in template_layer]
        self._send_base_offset = self._num_buffers * self._layer_bytes
        self._total_bytes = (self._num_buffers + 1) * self._layer_bytes
        effective_max_mr = (
            self._MAX_MR_BYTES if max_mr_bytes is None else int(max_mr_bytes)
        )
        self._send_spans, self._recv_spans, self._unified_mr = _build_mr_spans(
            self._layer_bytes, self._num_buffers, effective_max_mr
        )

        if mori_io_module is None:
            import mori.io as mori_io_module
        self._mori_io = mori_io_module

        # Phase 1 (purely local, no collectives): allocate the slab,
        # acquire/create the IOEngine + backend, register_memory.
        local_exc: BaseException | None = None
        local_recv_packed: list[bytes] = []
        try:
            self._owner, self._flat_u8 = self._alloc_slab(
                self._total_bytes, device, self._device_id
            )
            self._recv_buffers = [
                _slice_layer_views(
                    self._flat_u8,
                    template_layer,
                    self._offsets,
                    base_offset=s * self._layer_bytes,
                )
                for s in range(self._num_buffers)
            ]
            self._send_staging = _slice_layer_views(
                self._flat_u8,
                template_layer,
                self._offsets,
                base_offset=self._send_base_offset,
            )

            ip = local_ip or str(get_ip())
            self._engine, self._registered_peers = self._acquire_engine(str(ip))

            base_ptr = int(self._flat_u8.data_ptr())
            if self._unified_mr:
                desc = self._register(base_ptr, self._total_bytes)
                self._send_descs = [desc]
                self._recv_descs = [desc]
            else:
                for start, length in self._recv_spans:
                    self._recv_descs.append(self._register(base_ptr + start, length))
                for start, length in self._send_spans:
                    self._send_descs.append(self._register(base_ptr + start, length))
            local_recv_packed = [d.pack() for d in self._recv_descs]
        except Exception as exc:
            if not probe_consensus:
                self.close()
                raise
            local_exc = exc

        if probe_consensus and not group_agree(local_exc is None, self._main_group):
            self.close()
            reason = (
                f"{type(local_exc).__name__}: {local_exc}"
                if local_exc is not None
                else "failed on peer rank"
            )
            raise _ProbeFallbackError(reason) from local_exc

        # Phase 2 (collective, entered only when every rank passed Phase 1):
        # exchange descriptors and build all peer sessions eagerly. mori
        # refuses a session it cannot serve (for FABRIC: no fabric handle on
        # either side, or the peers in different vPODs) by returning None,
        # locally, so every rank sees its own refusals and votes.
        local_meta = (self._engine.get_engine_desc().pack(), local_recv_packed)
        gathered: list[Any] = [None] * self._world_size
        torch.distributed.all_gather_object(
            gathered, local_meta, group=self._main_group
        )

        sess_exc: BaseException | None = None
        try:
            for peer in range(self._world_size):
                if peer == self._rank:
                    continue
                peer_engine_packed, peer_descs_packed = gathered[peer]
                if peer_engine_packed not in self._registered_peers:
                    self._engine.register_remote_engine(
                        self._mori_io.EngineDesc.unpack(peer_engine_packed)
                    )
                    self._registered_peers.add(peer_engine_packed)
                peer_mem_descs = [
                    self._mori_io.MemoryDesc.unpack(p) for p in peer_descs_packed
                ]
                for s_idx, s_desc in enumerate(self._send_descs):
                    for r_idx, r_desc in enumerate(peer_mem_descs):
                        session = self._engine.create_session(s_desc, r_desc)
                        if session is None:
                            raise RuntimeError(
                                f"MoRIIO {self._BACKEND_TAG} refused a session "
                                f"rank {self._rank} -> rank {peer} "
                                f"(mr={s_idx}->{r_idx})"
                            )
                        self._sessions[(peer, s_idx, r_idx)] = session
        except Exception as exc:
            if not probe_consensus:
                self.close()
                raise
            sess_exc = exc

        if probe_consensus and not group_agree(sess_exc is None, self._main_group):
            self.close()
            reason = (
                f"{type(sess_exc).__name__}: {sess_exc}"
                if sess_exc is not None
                else "peer session setup failed on peer rank"
            )
            raise _ProbeFallbackError(reason) from sess_exc

        num_mrs = (
            1 if self._unified_mr else len(self._send_descs) + len(self._recv_descs)
        )
        logger.info(
            "Initialized EPLB communicator: %s "
            "(rank=%d/%d, layer=%.1f MiB, total_slab=%.1f MiB, slots=%d, mrs=%d)",
            type(self).__name__,
            self._rank,
            self._world_size,
            self._layer_bytes / (1 << 20),
            self._total_bytes / (1 << 20),
            self._num_buffers,
            num_mrs,
        )

    def _register(self, ptr: int, nbytes: int) -> Any:
        return self._engine.register_memory(
            ptr, nbytes, self._device_id, self._mori_io.MemoryLocationType.GPU
        )

    def _acquire_engine(self, ip: str) -> tuple[Any, set[bytes]]:
        engine_key = (
            f"atom-eplb-{self._BACKEND_TAG.lower()}:{ip}:r{self._rank}:"
            f"{uuid.uuid4().hex[:8]}"
        )
        engine = self._mori_io.IOEngine(
            engine_key,
            self._mori_io.IOEngineConfig(host=ip, port=0),
        )
        self._engine = engine
        self._create_backend()
        return engine, set()

    def _release_engine(self) -> None:
        self._engine = None
        self._registered_peers = set()

    @abstractmethod
    def _alloc_slab(
        self, nbytes: int, device: torch.device, device_id: int
    ) -> tuple[_ExternalPtrOwner | None, torch.Tensor]: ...

    @abstractmethod
    def _create_backend(self) -> None: ...

    def add_send(
        self,
        tensors: list[torch.Tensor],
        dst_rank: int,
        logical_expert_id: int,
        src_slot: int,
    ) -> None:
        dst_slot = self._recv_rows_by_rank[dst_rank][logical_expert_id]
        self._sends.append((tensors, int(dst_rank), int(dst_slot), int(src_slot)))

    def _writes_by_session(
        self, sends: list[tuple[list[torch.Tensor], int, int, int]]
    ) -> dict[tuple[int, int, int], tuple[list[int], list[int], list[int]]]:
        """``(local offsets, remote offsets, sizes)`` of one ``batch_write``
        per ``(dst_rank, send_mr, recv_mr)`` session."""
        recv_base = self._active_slot * self._layer_bytes
        per_session: dict[
            tuple[int, int, int], tuple[list[int], list[int], list[int]]
        ] = {}
        for _src_tensors, dst_rank, dst_slot, src_slot in sends:
            for t_off, row_bytes in zip(self._offsets, self._tensor_row_bytes):
                local_off = self._send_base_offset + t_off + src_slot * row_bytes
                remote_off = recv_base + t_off + dst_slot * row_bytes
                if self._unified_mr:
                    l_offs, r_offs, sizes = per_session.setdefault(
                        (dst_rank, 0, 0), ([], [], [])
                    )
                    l_offs.append(local_off)
                    r_offs.append(remote_off)
                    sizes.append(row_bytes)
                    continue
                for s_idx, r_idx, s_rel, r_rel, seg in _split_into_mr_ops(
                    local_off,
                    remote_off,
                    row_bytes,
                    self._send_spans,
                    self._recv_spans,
                ):
                    l_offs, r_offs, sizes = per_session.setdefault(
                        (dst_rank, s_idx, r_idx), ([], [], [])
                    )
                    l_offs.append(s_rel)
                    r_offs.append(r_rel)
                    sizes.append(seg)
        return per_session

    def execute(self) -> None:
        sends, self._sends = self._sends, []
        tag = f"MoRIIO {self._BACKEND_TAG} EPLB"

        # 1. Stage each unique outgoing local expert row into the send slab;
        #    the vote is also the pre-write fence: every peer's active
        #    receive slot has been drained.
        with _voted(self._runtime_group, f"{tag} staging (rank={self._rank})"):
            staged_slots: set[int] = set()
            if sends:
                with _stream_ctx(self._stream):
                    for src_tensors, _dst_rank, _dst_slot, src_slot in sends:
                        if src_slot in staged_slots:
                            continue
                        staged_slots.add(src_slot)
                        for src_t, stg_t in zip(src_tensors, self._send_staging):
                            _as_flat_u8(stg_t[src_slot]).copy_(
                                _as_flat_u8(src_t), non_blocking=True
                            )
            _sync_stream(self._stream)

        # 2. One batch_write per active session; the vote after every issued
        #    write has landed is the post-write fence.
        with _voted(self._runtime_group, f"{tag} transfer (rank={self._rank})"):
            statuses: list[tuple[int, Any]] = []
            try:
                for (dst_rank, s_idx, r_idx), (
                    l_offs,
                    r_offs,
                    sizes,
                ) in self._writes_by_session(sends).items():
                    uid = self._engine.allocate_transfer_uid()
                    status = self._sessions[(dst_rank, s_idx, r_idx)].batch_write(
                        l_offs, r_offs, sizes, uid
                    )
                    statuses.append((dst_rank, status))
            finally:
                _wait_all(statuses)
            for dst_rank, status in statuses:
                if not status.Succeeded():
                    raise RuntimeError(
                        f"{tag} batch_write rank {self._rank} -> {dst_rank} "
                        f"failed: code={status.Code()} msg={status.Message()}"
                    )

    def close(self) -> None:
        self._sessions.clear()
        engine = self._engine
        # A unified slab registers one desc for both directions.
        descs = list(
            {id(d): d for d in (*self._send_descs, *self._recv_descs)}.values()
        )
        self._send_descs = []
        self._recv_descs = []
        if engine is not None:
            for desc in descs:
                try:
                    engine.deregister_memory(desc)
                except Exception:
                    logger.exception(
                        "EPLB: MoRIIO %s deregister_memory failed", self._BACKEND_TAG
                    )
        self._release_engine()
        self._recv_buffers = []
        self._send_staging = []
        self._flat_u8 = None
        # fabric_free is not stream-ordered: a commit queued from these slots
        # finishes first.
        _sync_stream(None)
        owner = self._owner
        self._owner = None
        if owner is not None:
            owner.release()


# ---------------------------------------------------------------------------
# Backend 1: MoRIIO FABRIC (``mori_io_fabric``)
# ---------------------------------------------------------------------------


class MoriIoFabricEplbCommunicator(_MoriIoSlabCommunicator):
    """Symmetric-memory sender-push EPLB over MoRIIO ``BackendType.FABRIC``.

    Allocates one fabric-exportable VMM slab of
    ``(num_buffers + 1) * layer_bytes`` per rank via ``mori.io.fabric_alloc``.
    Works both intra-node (XGMI) and cross-node inside an AMD Helios UALoE
    vPOD, with zero RCCL usage and CPU-only Gloo barriers.
    """

    _BACKEND_TAG = "FABRIC"

    def __init__(
        self,
        *,
        groups: EplbGroups,
        rank: int,
        world_size: int,
        template_layer: Sequence[torch.Tensor],
        expert_weights_of_layer: dict[int, list[torch.Tensor]],
        num_buffers: int,
        fabric_num_streams: int = 16,
        fabric_num_events: int = 16,
        local_ip: str | None = None,
        mori_io_module: Any = None,
        probe_consensus: bool = False,
    ) -> None:
        self._fabric_num_streams = int(fabric_num_streams)
        self._fabric_num_events = int(fabric_num_events)
        super().__init__(
            groups=groups,
            rank=rank,
            world_size=world_size,
            template_layer=template_layer,
            expert_weights_of_layer=expert_weights_of_layer,
            num_buffers=num_buffers,
            local_ip=local_ip,
            mori_io_module=mori_io_module,
            probe_consensus=probe_consensus,
        )

    def _alloc_slab(
        self, nbytes: int, device: torch.device, device_id: int
    ) -> tuple[_ExternalPtrOwner, torch.Tensor]:
        with (
            torch.cuda.device(device_id)
            if device.type == "cuda"
            else contextlib.nullcontext()
        ):
            try:
                ptr = self._mori_io.fabric_alloc(nbytes, device_id)
            except Exception:
                _drain_hip_error("mori.io.fabric_alloc")
                raise
            if not ptr:
                _drain_hip_error("mori.io.fabric_alloc")
                raise RuntimeError(
                    f"mori.io.fabric_alloc({nbytes}, dev={device_id}) returned NULL"
                )
            owner = _ExternalPtrOwner(ptr, nbytes, free_fn=self._mori_io.fabric_free)
            try:
                flat = _wrap_external_ptr(owner, device, "fabric_alloc buffer")
                flat.zero_()
            except BaseException:
                owner.release()
                raise
            return owner, flat

    def _create_backend(self) -> None:
        # mori warns (RuntimeWarning) when its fabric copy kernel fails to JIT;
        # large FABRIC transfers then fail. Raised here, it fails the probe and
        # symm_mem moves on to the next backend.
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            self._engine.create_backend(
                self._mori_io.BackendType.FABRIC,
                self._mori_io.FabricBackendConfig(
                    self._fabric_num_streams, self._fabric_num_events
                ),
            )


# ---------------------------------------------------------------------------
# Backend 2: MoRIIO RDMA (``mori_io_rdma``, pre-registered staging slab)
# ---------------------------------------------------------------------------


class MoriIoRdmaEplbCommunicator(_MoriIoSlabCommunicator):
    """Sender-push RDMA EPLB over MoRIIO ``BackendType.RDMA`` using a
    pre-registered staging slab allocated once at startup (before KV cache
    sizing).

    Design notes:
      - Registers only this ``(num_buffers + 1) * layer_bytes`` slab with the
        NIC once in ``__init__`` (no per-layer live-weight NIC pinning, which
        mid-serving runs into KFD pinned-memory accounting). A slab past
        ``_RDMA_MAX_MR_BYTES`` is registered as several memory regions, its
        receive slots and send staging each sliced at that size.
      - Shares one refcounted RDMA ``IOEngine`` per rank across target and
        draft placements (so ``include_draft_layers=True`` runs 1 CQ thread
        per rank instead of 2).
      - Creates all peer RDMA sessions eagerly in ``__init__`` so QP setup and
        memory pinning happen at startup.
      - ``PollCqMode.POLLING``, as KV transfer configures it
        (``moriio_connector.py``), with one worker thread (KV transfer's
        default is 4): the CQ thread keeps one CPU core busy for the engine's
        lifetime, the server's (mori's ``EVENT`` loop polls too,
        ``epoll_wait`` with a zero timeout).
    """

    _BACKEND_TAG = "RDMA"
    _MAX_MR_BYTES = _RDMA_MAX_MR_BYTES

    def __init__(
        self,
        *,
        groups: EplbGroups,
        rank: int,
        world_size: int,
        template_layer: Sequence[torch.Tensor],
        expert_weights_of_layer: dict[int, list[torch.Tensor]],
        num_buffers: int,
        qp_per_transfer: int = 4,
        num_worker_threads: int = 1,
        local_ip: str | None = None,
        mori_io_module: Any = None,
        probe_consensus: bool = False,
        max_mr_bytes: int | None = None,
    ) -> None:
        self._qp_per_transfer = int(qp_per_transfer)
        self._num_worker_threads = int(num_worker_threads)
        self._shared_engine_key: tuple[int, int, str, int, int] | None = None
        super().__init__(
            groups=groups,
            rank=rank,
            world_size=world_size,
            template_layer=template_layer,
            expert_weights_of_layer=expert_weights_of_layer,
            num_buffers=num_buffers,
            local_ip=local_ip,
            mori_io_module=mori_io_module,
            probe_consensus=probe_consensus,
            max_mr_bytes=max_mr_bytes,
        )

    def _acquire_engine(self, ip: str) -> tuple[Any, set[bytes]]:
        key = (
            self._rank,
            self._device_id,
            ip,
            self._qp_per_transfer,
            self._num_worker_threads,
        )
        with _SHARED_RDMA_LOCK:
            holder = _SHARED_RDMA_ENGINES.get(key)
            if holder is None:
                engine, registered_peers = super()._acquire_engine(ip)
                holder = _SharedRdmaEngineHolder(
                    engine=engine, registered_peers=registered_peers
                )
                _SHARED_RDMA_ENGINES[key] = holder
            holder.refcount += 1
            self._shared_engine_key = key
            return holder.engine, holder.registered_peers

    def _release_engine(self) -> None:
        key = self._shared_engine_key
        self._shared_engine_key = None
        if key is not None:
            with _SHARED_RDMA_LOCK:
                holder = _SHARED_RDMA_ENGINES[key]
                holder.refcount -= 1
                if holder.refcount == 0:
                    del _SHARED_RDMA_ENGINES[key]
        super()._release_engine()

    def _alloc_slab(
        self, nbytes: int, device: torch.device, device_id: int
    ) -> tuple[None, torch.Tensor]:
        return None, torch.zeros(nbytes, dtype=torch.uint8, device=device)

    def _create_backend(self) -> None:
        rdma_cfg = self._mori_io.RdmaBackendConfig(
            self._qp_per_transfer,
            -1,
            self._num_worker_threads,
            self._mori_io.PollCqMode.POLLING,
            False,
        )
        self._engine.create_backend(self._mori_io.BackendType.RDMA, rdma_cfg)


# ---------------------------------------------------------------------------
# Backend 3: MoRI CCO Symmetric Window (``mori_cco``, unified LSA direct P2P)
# ---------------------------------------------------------------------------


def _resolve_cco_lsa_ptrs(
    cco_comm: Any,
    local_ptr: int,
    world_size: int,
    *,
    cpu_group: Any = None,
    expected_rank: int | None = None,
    total_bytes: int = 0,
    probe_consensus: bool = False,
) -> tuple[list[int], Any]:
    """Resolve every peer rank's direct P2P base pointer for a MoRI CCO window
    via ``cco_comm.create_dev_comm()`` flat LSA VA geometry
    (``flat_base + peer_lsa_rank * per_rank_size + peer_local_offset``).

    Returns ``(peer_ptrs, dev_comm_handle)`` where ``dev_comm_handle`` must
    stay alive for the lifetime of the communicator.
    """
    dev_comm = None
    dev_exc: BaseException | None = None
    try:
        dev_comm = cco_comm.create_dev_comm()
    except Exception as exc:
        _drain_hip_error("mori.cco create_dev_comm")
        if not probe_consensus:
            raise
        dev_exc = exc

    if probe_consensus and not group_agree(dev_exc is None, cpu_group):
        if dev_comm is not None:
            _close_dev_comm(dev_comm)
        reason = (
            f"{type(dev_exc).__name__}: {dev_exc}"
            if dev_exc is not None
            else "create_dev_comm failed on peer rank"
        )
        raise _ProbeFallbackError(reason) from dev_exc

    try:
        cco_comm.barrier()
        flat_base = int(dev_comm.flat_base)
        per_rank_size = int(dev_comm.per_rank_size)
        lsa_rank = int(dev_comm.lsa_rank)
        lsa_size = int(dev_comm.lsa_size)
        lsa_ok = lsa_size >= world_size
        if probe_consensus:
            if not group_agree(lsa_ok, cpu_group):
                raise _ProbeFallbackError(
                    f"mori.cco lsa_size={lsa_size} < world_size={world_size}; "
                    "EP ranks do not share one LSA P2P/fabric domain"
                )
        elif not lsa_ok:
            raise RuntimeError(
                f"mori.cco lsa_size={lsa_size} < world_size={world_size}; "
                "all EP ranks must share one LSA P2P/fabric domain"
            )
        local_off = int(local_ptr) - (flat_base + lsa_rank * per_rank_size)
        if local_off < 0 or (local_off + int(total_bytes)) > per_rank_size:
            raise RuntimeError(
                f"mori.cco local_ptr={local_ptr:#x} out of LSA slot bounds "
                f"(flat_base={flat_base:#x}, lsa_rank={lsa_rank}, "
                f"per_rank_size={per_rank_size}, local_off={local_off}, "
                f"total_bytes={total_bytes})"
            )
        if cpu_group is not None and world_size > 1:
            gathered: list[Any] = [None] * world_size
            torch.distributed.all_gather_object(
                gathered, (lsa_rank, local_off), group=cpu_group
            )
            peer_ptrs = [
                flat_base + int(peer_lsa_rank) * per_rank_size + int(peer_off)
                for peer_lsa_rank, peer_off in gathered
            ]
        else:
            if expected_rank is not None and lsa_rank != expected_rank:
                raise RuntimeError(
                    f"mori.cco lsa_rank={lsa_rank} != expected rank={expected_rank}"
                )
            peer_ptrs = [
                flat_base + r * per_rank_size + local_off for r in range(world_size)
            ]
    except BaseException:
        _close_dev_comm(dev_comm)
        raise
    return peer_ptrs, dev_comm


def _close_dev_comm(dev_comm: Any) -> None:
    try:
        dev_comm.close()
    except Exception:
        logger.exception("EPLB: mori.cco DevComm close failed")


_CCO_P2P_KERNEL: Any = None


def _use_cco_p2p_kernel(device: torch.device) -> bool:
    """Return True when the batched Triton P2P copy kernel should be used."""
    return device.type == "cuda" and torch.cuda.is_available()


def _get_cco_p2p_copy_kernel() -> Any:
    """Return the cached batched Triton direct peer-pointer P2P copy kernel."""
    global _CCO_P2P_KERNEL
    if _CCO_P2P_KERNEL is not None:
        return _CCO_P2P_KERNEL
    import triton
    import triton.language as tl

    @triton.jit(do_not_specialize=["num_ops"])
    def _batched_p2p_copy_kernel(
        src_ptrs_ptr,
        dst_ptrs_ptr,
        sizes_ptr,
        num_ops,
        BLOCK_ELEMS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pids = tl.num_programs(0)
        offs = tl.max_contiguous(tl.arange(0, BLOCK_ELEMS), BLOCK_ELEMS).to(tl.int64)

        for op_idx in range(num_ops):
            src_addr = tl.load(src_ptrs_ptr + op_idx).to(tl.int64)
            dst_addr = tl.load(dst_ptrs_ptr + op_idx).to(tl.int64)
            nbytes = tl.load(sizes_ptr + op_idx).to(tl.int64)

            start_pid = (pid - (op_idx % num_pids) + num_pids) % num_pids

            if ((src_addr | dst_addr) & 7) == 0:
                n_u64 = nbytes >> 3
                num_chunks = tl.cdiv(n_u64, BLOCK_ELEMS)
                src_u64 = src_addr.to(tl.pointer_type(tl.uint64), bitcast=True)
                dst_u64 = dst_addr.to(tl.pointer_type(tl.uint64), bitcast=True)
                chunk = start_pid.to(tl.int64)
                while chunk < num_chunks:
                    idx = chunk * BLOCK_ELEMS + offs
                    mask = idx < n_u64
                    val = tl.load(
                        src_u64 + idx, mask=mask, eviction_policy="evict_first"
                    )
                    tl.store(
                        dst_u64 + idx, val, mask=mask, eviction_policy="evict_first"
                    )
                    chunk += num_pids

                tail_start = n_u64 << 3
                tail_bytes = nbytes - tail_start
                if (tail_bytes > 0) and (start_pid == 0):
                    src_u8 = (src_addr + tail_start).to(
                        tl.pointer_type(tl.uint8), bitcast=True
                    )
                    dst_u8 = (dst_addr + tail_start).to(
                        tl.pointer_type(tl.uint8), bitcast=True
                    )
                    tmask = offs < tail_bytes
                    tval = tl.load(
                        src_u8 + offs, mask=tmask, eviction_policy="evict_first"
                    )
                    tl.store(
                        dst_u8 + offs, tval, mask=tmask, eviction_policy="evict_first"
                    )
            else:
                num_chunks = tl.cdiv(nbytes, BLOCK_ELEMS)
                src_u8 = src_addr.to(tl.pointer_type(tl.uint8), bitcast=True)
                dst_u8 = dst_addr.to(tl.pointer_type(tl.uint8), bitcast=True)
                chunk = start_pid.to(tl.int64)
                while chunk < num_chunks:
                    idx = chunk * BLOCK_ELEMS + offs
                    mask = idx < nbytes
                    val = tl.load(
                        src_u8 + idx, mask=mask, eviction_policy="evict_first"
                    )
                    tl.store(
                        dst_u8 + idx, val, mask=mask, eviction_policy="evict_first"
                    )
                    chunk += num_pids

    _CCO_P2P_KERNEL = _batched_p2p_copy_kernel
    return _CCO_P2P_KERNEL


def _coalesce_ptr_copies(
    ops: Sequence[tuple[int, int, int]],
) -> list[tuple[int, int, int]]:
    """Merge contiguous ``(src_ptr, dst_ptr, nbytes)`` byte copies into larger
    runs so the batched P2P kernel executes fewer descriptors."""
    valid = [(s, d, n) for s, d, n in ops if n > 0]
    if len(valid) <= 1:
        return valid
    valid.sort(key=lambda item: (item[1], item[0]))
    merged: list[tuple[int, int, int]] = []
    cur_s, cur_d, cur_n = valid[0]
    for s, d, n in valid[1:]:
        if cur_s + cur_n == s and cur_d + cur_n == d:
            cur_n += n
        else:
            merged.append((cur_s, cur_d, cur_n))
            cur_s, cur_d, cur_n = s, d, n
    merged.append((cur_s, cur_d, cur_n))
    return merged


class MoriCcoSymmMemEplbCommunicator(_MoriEplbCommunicator):
    """Direct peer-pointer symmetric-memory EPLB over ``mori.cco`` (unified LSA
    domain, intra-node XGMI or cross-node scale-up fabric).

    Design:
      - Allocates one symmetric receive ring buffer (``num_buffers * layer_bytes``)
        via ``cco_comm.alloc_mem`` + ``cco_comm.register_window``, resolves
        every peer's flat LSA VA via ``cco_comm.create_dev_comm()``, and wraps
        ONLY the local receive window into typed PyTorch tensor views on CUDA.
      - Senders write directly from live PyTorch weights into peers' symmetric
        receive windows via a single batched persistent Triton kernel targeting
        raw int64 peer LSA VAs (zero send staging copy, zero RCCL, zero HIP
        memcpy onto peer CCO windows, bounded CU footprint).
      - Uses CPU-only Gloo barriers so cooperative MegaMoE kernels never
        deadlock.
    """

    def __init__(
        self,
        *,
        groups: EplbGroups,
        rank: int,
        world_size: int,
        template_layer: Sequence[torch.Tensor],
        expert_weights_of_layer: dict[int, list[torch.Tensor]],
        num_buffers: int,
        cco_comm: Any = None,
        mori_cco_module: Any = None,
        probe_consensus: bool = False,
    ) -> None:
        if not template_layer:
            raise ValueError("MoriCcoSymmMemEplbCommunicator requires non-empty layer")
        self._init_common(
            groups=groups,
            rank=rank,
            world_size=world_size,
            template_layer=template_layer,
            expert_weights_of_layer=expert_weights_of_layer,
            num_buffers=num_buffers,
        )
        device = template_layer[0].device
        self._device = device
        self._cco_comm: Any = None
        self._owns_comm = False
        self._local_raw: Any = None
        self._window: Any = None
        self._dev_comm: Any = None
        self._peer_owners: list[_ExternalPtrOwner] = []
        self._peer_base_ptrs: list[int] = []
        self._peer_buffers_by_slot: list[list[list[torch.Tensor]]] = []
        # (src_ptr, dst_ptr, nbytes) descriptor rows, pinned host and device.
        self._descriptors_host: torch.Tensor | None = None
        self._descriptors_device: torch.Tensor | None = None
        self._p2p_kernel: Any = None
        # (src_tensors, dst_rank, dst_slot)
        self._sends: list[tuple[list[torch.Tensor], int, int]] = []

        dev_ctx = (
            torch.cuda.device(device)
            if device.type == "cuda"
            else contextlib.nullcontext()
        )
        if cco_comm is None and mori_cco_module is None:
            import mori.cco as mori_cco_module

        # Phase 1 (purely local, no collectives): on CUDA, pre-allocate the
        # descriptor buffers and warm up the batched Triton P2P copy kernel
        # BEFORE any rank enters Gloo or MoRI collectives, so a single-rank
        # failure falls back via consensus instead of aborting symm_mem after
        # collective window registration.
        local_exc: BaseException | None = None
        try:
            if _use_cco_p2p_kernel(device):
                with dev_ctx:
                    self._p2p_kernel = _get_cco_p2p_copy_kernel()
                    num_local = int(template_layer[0].shape[0])
                    self._alloc_desc_buffers(
                        max(64, num_local * self._world_size * len(template_layer))
                    )
                    self._warmup_p2p_kernel()
        except Exception as exc:
            self._descriptors_host = self._descriptors_device = None
            self._p2p_kernel = None
            if not probe_consensus:
                raise
            local_exc = exc

        if probe_consensus and not group_agree(local_exc is None, self._main_group):
            self._descriptors_host = self._descriptors_device = None
            self._p2p_kernel = None
            reason = (
                f"{type(local_exc).__name__}: {local_exc}"
                if local_exc is not None
                else "failed on peer rank"
            )
            raise _ProbeFallbackError(reason) from local_exc

        # Do not gate on same hostname: on Helios (gfx1250), one unified
        # scale-up UALoE fabric spans multiple trays inside a vPOD with
        # ``dev_comm.lsa_size == world_size``. Clusters without unified LSA
        # report ``lsa_size < world_size`` in ``_resolve_cco_lsa_ptrs`` and
        # fall back via ``_ProbeFallbackError`` under ``probe_consensus=True``.
        self._offsets, self._layer_bytes = _compute_layer_slab_layout(template_layer)
        self._tensor_row_bytes = [t.nbytes // int(t.shape[0]) for t in template_layer]
        self._total_bytes = self._num_buffers * self._layer_bytes
        self._alloc_bytes = _round_up(self._total_bytes, _CCO_ALLOC_GRANULARITY)
        self._per_rank_vmm = self._alloc_bytes + _CCO_DEVCOMM_BYTES

        with dev_ctx:
            if cco_comm is None:
                comm_cls = mori_cco_module.Communicator
                uid_exc: BaseException | None = None
                local_uid = None
                if self._rank == 0:
                    try:
                        local_uid = comm_cls.get_unique_id()
                    except Exception as exc:
                        if not probe_consensus:
                            self.close()
                            raise
                        uid_exc = exc
                if probe_consensus and not group_agree(
                    uid_exc is None, self._main_group
                ):
                    self.close()
                    reason = (
                        f"{type(uid_exc).__name__}: {uid_exc}"
                        if uid_exc is not None
                        else "rank 0 get_unique_id failed"
                    )
                    raise _ProbeFallbackError(reason) from uid_exc

                uids: list[Any] = [None] * self._world_size
                torch.distributed.all_gather_object(
                    uids, local_uid, group=self._main_group
                )
                uid = uids[0]

                init_exc: BaseException | None = None
                try:
                    cco_comm = comm_cls.init(
                        self._world_size,
                        self._rank,
                        uid,
                        per_rank_vmm=self._per_rank_vmm,
                    )
                    self._cco_comm = cco_comm
                    self._owns_comm = True
                except Exception as exc:
                    if not probe_consensus:
                        self.close()
                        raise
                    init_exc = exc

                # Agree on init success across all ranks BEFORE calling
                # cco_comm.barrier() so a single-rank init failure never
                # deadlocks healthy peers inside the CCO collective barrier.
                if probe_consensus and not group_agree(
                    init_exc is None, self._main_group
                ):
                    self.close()
                    reason = (
                        f"{type(init_exc).__name__}: {init_exc}"
                        if init_exc is not None
                        else "mori.cco.Communicator.init failed on peer rank"
                    )
                    raise _ProbeFallbackError(reason) from init_exc
                assert self._cco_comm is not None
                barrier_exc: BaseException | None = None
                try:
                    self._cco_comm.barrier()
                except Exception as exc:
                    if not probe_consensus:
                        self.close()
                        raise
                    barrier_exc = exc

                if probe_consensus and not group_agree(
                    barrier_exc is None, self._main_group
                ):
                    self.close()
                    reason = (
                        f"{type(barrier_exc).__name__}: {barrier_exc}"
                        if barrier_exc is not None
                        else "mori.cco.Communicator.barrier failed on peer rank"
                    )
                    raise _ProbeFallbackError(reason) from barrier_exc
            else:
                self._cco_comm = cco_comm
                self._owns_comm = False

            # Local symmetric buffer allocation — agree on an ok flag across
            # all ranks BEFORE entering collective ``register_window`` so a
            # single-rank VRAM OOM never deadlocks peers inside MoRI's
            # bootstrap collective.
            alloc_exc: BaseException | None = None
            try:
                self._local_raw = self._cco_comm.alloc_mem(self._alloc_bytes)
            except Exception as exc:
                _drain_hip_error("mori.cco alloc_mem")
                if not probe_consensus:
                    self.close()
                    raise
                alloc_exc = exc

            if probe_consensus and not group_agree(alloc_exc is None, self._main_group):
                self.close()
                reason = (
                    f"{type(alloc_exc).__name__}: {alloc_exc}"
                    if alloc_exc is not None
                    else "alloc_mem failed on peer rank"
                )
                raise _ProbeFallbackError(reason) from alloc_exc

            # Collective window registration + DevComm LSA pointer resolution:
            # under probe_consensus=True, create_dev_comm failure or
            # lsa_size < world_size raises _ProbeFallbackError after consensus
            # and releases all local handles cleanly via self.close().
            try:
                local_ptr = int(self._local_raw.ptr)
                local_size = int(self._local_raw.size)
                self._window = self._cco_comm.register_window(local_ptr, local_size)

                peer_ptrs, self._dev_comm = _resolve_cco_lsa_ptrs(
                    self._cco_comm,
                    local_ptr,
                    self._world_size,
                    cpu_group=self._main_group,
                    expected_rank=self._rank,
                    total_bytes=self._total_bytes,
                    probe_consensus=probe_consensus,
                )
                for r, ptr in enumerate(peer_ptrs):
                    if not ptr:
                        raise RuntimeError(
                            f"mori.cco peer LSA pointer for rank {r} is NULL "
                            f"on rank {self._rank}"
                        )
                self._peer_base_ptrs = peer_ptrs

                # On CUDA, wrap ONLY our local window allocation as PyTorch
                # views for ``owned_expert_buffers``; remote peer pointers stay
                # raw int64 VAs for the Triton P2P kernel.
                local_owner = _ExternalPtrOwner(
                    peer_ptrs[self._rank], self._total_bytes, free_fn=None
                )
                self._peer_owners.append(local_owner)
                local_flat = _wrap_external_ptr(local_owner, device, "local CCO window")
                self._recv_buffers = [
                    _slice_layer_views(
                        local_flat,
                        template_layer,
                        self._offsets,
                        base_offset=s * self._layer_bytes,
                    )
                    for s in range(self._num_buffers)
                ]

                if self._p2p_kernel is None:
                    # Non-CUDA host execution (CPU unit tests): alias peer host
                    # LSA buffers directly so execute() copies into peers' slabs.
                    peer_flats: list[torch.Tensor] = []
                    for r, ptr in enumerate(peer_ptrs):
                        if r == self._rank:
                            peer_flats.append(local_flat)
                        else:
                            owner = _ExternalPtrOwner(
                                ptr, self._total_bytes, free_fn=None
                            )
                            self._peer_owners.append(owner)
                            peer_flats.append(
                                _wrap_external_ptr(
                                    owner, device, f"peer {r} CCO window"
                                )
                            )
                    self._peer_buffers_by_slot = [
                        [
                            _slice_layer_views(
                                peer_flats[r],
                                template_layer,
                                self._offsets,
                                base_offset=s * self._layer_bytes,
                            )
                            for r in range(self._world_size)
                        ]
                        for s in range(self._num_buffers)
                    ]
            except BaseException:
                self.close()
                raise

        logger.info(
            "Initialized EPLB communicator: MoriCcoSymmMemEplbCommunicator "
            "(rank=%d/%d, layer=%.1f MiB, slots=%d, alloc=%.1f MiB, vmm=%.1f MiB, "
            "p2p_kernel=%s)",
            self._rank,
            self._world_size,
            self._layer_bytes / (1 << 20),
            self._num_buffers,
            self._alloc_bytes / (1 << 20),
            self._per_rank_vmm / (1 << 20),
            self._p2p_kernel is not None,
        )

    def _alloc_desc_buffers(self, capacity: int) -> None:
        cap = _round_up(max(64, int(capacity)), 16)
        self._descriptors_host = torch.empty(
            (3, cap), dtype=torch.int64, device="cpu", pin_memory=True
        )
        self._descriptors_device = torch.empty(
            (3, cap), dtype=torch.int64, device=self._device
        )

    def _launch_p2p_kernel(self, ops: Sequence[tuple[int, int, int]]) -> None:
        """Copy ``ops``' ``(src_ptr, dst_ptr, nbytes)`` rows to the device and
        launch the batched kernel over them, on the current stream."""
        assert (
            self._descriptors_host is not None and self._descriptors_device is not None
        )
        num_ops = len(ops)
        if num_ops > self._descriptors_host.shape[1]:
            raise RuntimeError(
                f"CCO P2P descriptor count {num_ops} exceeds pre-allocated "
                f"capacity {self._descriptors_host.shape[1]}"
            )
        self._descriptors_host[:, :num_ops].copy_(
            torch.tensor(ops, dtype=torch.int64).T
        )
        self._descriptors_device.copy_(self._descriptors_host, non_blocking=True)
        self._p2p_kernel[(_CCO_P2P_NUM_PROGRAMS,)](
            self._descriptors_device[0],
            self._descriptors_device[1],
            self._descriptors_device[2],
            num_ops,
            BLOCK_ELEMS=_CCO_P2P_BLOCK_ELEMS,
        )

    def _warmup_p2p_kernel(self) -> None:
        """Compile the batched Triton P2P kernel once on the main thread using
        two 0-byte no-op descriptors so background ``execute()`` hits the exact
        cached specialization (``do_not_specialize=['num_ops']``)."""
        assert self._descriptors_device is not None
        ptr = int(self._descriptors_device.data_ptr())
        self._launch_p2p_kernel([(ptr, ptr, 0), (ptr, ptr, 0)])
        torch.cuda.current_stream(self._device).synchronize()

    def _launch_p2p_kernel_copies(
        self,
        sends: list[tuple[list[torch.Tensor], int, int]],
        slot: int,
    ) -> list[torch.Tensor]:
        """Launch a single batched Triton kernel copying all outgoing expert
        slices directly into peers' CCO LSA windows via raw int64 peer VAs.

        Returns a list keeping any temporary contiguous source tensors alive
        until the caller synchronizes the stream.
        """
        keepalive: list[torch.Tensor] = []
        raw_ops: list[tuple[int, int, int]] = []
        slot_base = slot * self._layer_bytes
        for src_tensors, dst_rank, dst_slot in sends:
            peer_base = self._peer_base_ptrs[dst_rank] + slot_base
            for src_t, t_off, row_bytes in zip(
                src_tensors, self._offsets, self._tensor_row_bytes
            ):
                if src_t.nbytes != row_bytes:
                    raise ValueError(
                        f"CCO P2P send tensor size mismatch: got {src_t.nbytes} B, "
                        f"expected {row_bytes} B"
                    )
                if not src_t.is_contiguous():
                    src_t = src_t.contiguous()
                    keepalive.append(src_t)
                dst_ptr = peer_base + t_off + dst_slot * row_bytes
                raw_ops.append((src_t.data_ptr(), dst_ptr, row_bytes))

        ops = _coalesce_ptr_copies(raw_ops)
        if ops:
            self._launch_p2p_kernel(ops)
        return keepalive

    def add_send(
        self,
        tensors: list[torch.Tensor],
        dst_rank: int,
        logical_expert_id: int,
        src_slot: int,
    ) -> None:
        dst_slot = self._recv_rows_by_rank[dst_rank][logical_expert_id]
        self._sends.append((tensors, int(dst_rank), int(dst_slot)))

    def execute(self) -> None:
        sends, self._sends = self._sends, []
        slot = self._active_slot
        tag = f"MoRI CCO EPLB (rank={self._rank})"
        with _stream_ctx(self._stream):
            # 1. Pre-write fence: every peer's active receive slot drained.
            with (
                torch.profiler.record_function("eplb.cco.pre_barrier"),
                _voted(self._runtime_group, f"{tag} pre-write sync"),
            ):
                _sync_stream(self._stream)
            # 2. Direct P2P writes into peers' symmetric LSA windows; the vote
            #    after they land is the post-write fence.
            with (
                torch.profiler.record_function("eplb.cco.p2p_copy"),
                _voted(self._runtime_group, f"{tag} transfer"),
            ):
                if self._p2p_kernel is not None:
                    keepalive = self._launch_p2p_kernel_copies(sends, slot)
                else:
                    keepalive = []
                    peer_buffers = self._peer_buffers_by_slot[slot]
                    for src_tensors, dst_rank, dst_slot in sends:
                        for src_t, peer_t in zip(src_tensors, peer_buffers[dst_rank]):
                            _as_flat_u8(peer_t[dst_slot]).copy_(
                                _as_flat_u8(src_t), non_blocking=True
                            )
                _sync_stream(self._stream)
                del keepalive

    def close(self) -> None:
        self._peer_buffers_by_slot.clear()
        self._recv_buffers.clear()
        self._peer_owners.clear()
        self._peer_base_ptrs.clear()
        self._descriptors_host = self._descriptors_device = None
        # mori frees them on the device's behalf (not stream-ordered): a
        # commit queued from these slots finishes first.
        _sync_stream(None)
        dev_comm = self._dev_comm
        self._dev_comm = None
        if dev_comm is not None:
            _close_dev_comm(dev_comm)
        for what, resource in (("window", self._window), ("memory", self._local_raw)):
            if resource is not None:
                try:
                    resource.close()
                except Exception:
                    logger.exception("EPLB: mori.cco %s close failed", what)
        self._window = None
        self._local_raw = None
        if self._owns_comm and self._cco_comm is not None:
            comm = self._cco_comm
            self._cco_comm = None
            try:
                comm.destroy()
            except Exception:
                logger.exception("EPLB: mori.cco Communicator destroy failed")


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

# Every MoRI backend by name; ``symm_mem`` tries them in this order, fastest
# first.
_MORI_COMMUNICATORS: dict[str, type[_MoriEplbCommunicator]] = {
    "mori_cco": MoriCcoSymmMemEplbCommunicator,
    "mori_io_fabric": MoriIoFabricEplbCommunicator,
    "mori_io_rdma": MoriIoRdmaEplbCommunicator,
}


def create_eplb_communicator(
    *,
    backend: str,
    groups: EplbGroups,
    rank: int,
    world_size: int,
    expert_weights_of_layer: dict[int, list[torch.Tensor]],
    num_buffers: int,
    p2p_batch_chunk_size: int,
    cco_comm: Any = None,
    mori_io_module: Any = None,
    mori_cco_module: Any = None,
) -> EplbCommunicator:
    """The communicator ``backend`` (``EPLBConfig.communicator``) names, over
    ``groups`` (`create_eplb_groups`). ``symm_mem`` builds the first MoRI
    backend of `_MORI_COMMUNICATORS` every rank can, agreed in lockstep.
    ``p2p_batch_chunk_size`` is ``rccl``'s; ``num_buffers`` the MoRI
    backends' receive slots (``rccl`` has one)."""
    if backend == "rccl":
        return RcclEplbCommunicator(
            groups=groups, p2p_batch_chunk_size=p2p_batch_chunk_size
        )
    probe = backend == "symm_mem"
    names = tuple(_MORI_COMMUNICATORS) if probe else (backend,)
    first_layer = expert_weights_of_layer[min(expert_weights_of_layer)]
    errors: list[str] = []
    for name in names:
        cls = _MORI_COMMUNICATORS[name]
        dependency = (
            {"cco_comm": cco_comm, "mori_cco_module": mori_cco_module}
            if cls is MoriCcoSymmMemEplbCommunicator
            else {"mori_io_module": mori_io_module}
        )
        try:
            comm = cls(
                groups=groups,
                rank=rank,
                world_size=world_size,
                template_layer=first_layer,
                expert_weights_of_layer=expert_weights_of_layer,
                num_buffers=num_buffers,
                probe_consensus=probe,
                **dependency,
            )
        except _ProbeFallbackError as exc:
            reason = str(exc) or "unavailable"
            errors.append(f"{name}: {reason}")
            logger.warning(
                "EPLB communicator='symm_mem' probe %s unavailable (%s); "
                "trying next fallback",
                name,
                reason,
            )
            continue
        if probe:
            logger.info(
                "EPLB communicator='symm_mem' auto-selected %s (slots=%d, rank=%d/%d)",
                name,
                comm.num_recv_buffers,
                rank,
                world_size,
            )
        return comm
    raise RuntimeError(
        "EPLB communicator='symm_mem' found no usable MoRI backend: "
        + "; ".join(errors)
    )


# ---------------------------------------------------------------------------
# Async Background Transfer Worker (1 layer / forward step)
# ---------------------------------------------------------------------------


class CpuGpuEvent:
    """Cross-thread + cross-stream handoff event (CPU ``threading.Event`` paired
    with an optional ``torch.cuda.Event``)."""

    def __init__(self, use_cuda: bool = True) -> None:
        self._cpu_ev = threading.Event()
        self._cuda_ev = (
            torch.cuda.Event() if (use_cuda and torch.cuda.is_available()) else None
        )

    def record(self, stream: torch.cuda.Stream | None = None) -> None:
        if self._cpu_ev.is_set():
            return
        if self._cuda_ev is not None:
            if stream is not None:
                self._cuda_ev.record(stream)
            else:
                self._cuda_ev.record()
        self._cpu_ev.set()

    def wait(self, stream: torch.cuda.Stream | None = None) -> None:
        self._cpu_ev.wait()
        if self._cuda_ev is not None:
            if stream is not None:
                stream.wait_event(self._cuda_ev)
            else:
                self._cuda_ev.synchronize()


@dataclass
class PendingLayerCommit:
    """Completed background transfer of one MoE layer ready for main-thread
    ``commit_layer``."""

    layer_id: int
    copy_plan: list[tuple[int, int]]
    new_meta: Any
    consumed_event: CpuGpuEvent
    is_last: bool
    buffer_slot: int = 0
    cancelled: bool = False


@dataclass
class _AsyncRebalanceJob:
    layer_ids: list[int]
    old_meta: Any
    new_meta: Any
    transfer_fn: Callable[
        [int, Any, Any, torch.cuda.Stream | None], list[tuple[int, int]]
    ]
    communicator: EplbCommunicator


class AsyncEplbWorker:
    """Dedicated background thread that pipelines MoE layer transfers across
    an N-slot ring receive buffer (default 2-slot ping-pong) while the main
    thread keeps running decode/prefill.

    Synchronization protocol (deadlock-free with cooperative MegaMoE):
      1. Main thread calls ``submit(job)`` once per rebalance cycle.
      2. For each layer ``idx`` targeting ring slot ``s = idx % num_buffers``:
           - Background thread waits only on ``slot_consumed[s]`` (the commit
             of layer ``idx - num_buffers``), eliminating inter-layer bubbles
             whenever ``num_buffers >= 2``.
           - Calls ``communicator.set_buffer_slot(s)`` and runs
             ``transfer_fn(layer_id, ..., bg_stream)`` on its own stream
             (MoRIIO/MoRI CCO + Gloo barriers on ``worker_cpu_group``),
             synchronizes ``bg_stream``, and appends ``PendingLayerCommit`` to
             the FIFO ``pending_queue``.
      3. On each forward pass end, main thread calls
         ``try_consume_ready(main_cpu_group, commit_fn)``:
           - One tiny 2-int64 CPU ``all_reduce`` on ``main_cpu_group`` ensures
             every EP rank commits the exact same FIFO head layer on the exact
             same step.
           - ``commit_fn(pending)`` copies locally from
             ``recv_buffers[pending.buffer_slot]`` into live weights (fixed
             address, HIP-graph safe) and updates live routing maps, then
             records ``pending.consumed_event`` to release ``pending.buffer_slot``
             for the background worker.
    """

    def __init__(
        self,
        *,
        device: torch.device,
        num_buffers: int,
        worker_cpu_group: Any,
    ) -> None:
        self._device = device
        self._use_cuda = device.type == "cuda" and torch.cuda.is_available()
        self._worker_cpu_group = worker_cpu_group
        self._num_buffers = int(num_buffers)
        # Built here, on the main thread: a failure raises to the caller
        # instead of ending the worker thread before it can record an error.
        self._stream: torch.cuda.Stream | None = None
        self._device_index = 0
        if self._use_cuda:
            self._device_index = (
                device.index
                if device.index is not None
                else torch.cuda.current_device()
            )
            self._stream = torch.cuda.Stream(device=self._device_index)

        self._lock = threading.Lock()
        self._job_ready = threading.Event()
        self._stop_requested = False
        self._cancel_requested = False
        self._current_job: _AsyncRebalanceJob | None = None
        self._in_progress: bool = False
        self._pending_queue: deque[PendingLayerCommit] = deque()
        self._slot_consumed: list[CpuGpuEvent | None] = [None] * self._num_buffers
        self._error: BaseException | None = None

        self._thread = threading.Thread(
            target=self._run, name="atom-eplb-async-worker", daemon=True
        )
        self._thread.start()

    @property
    def in_progress(self) -> bool:
        return self._in_progress

    @property
    def error(self) -> BaseException | None:
        return self._error

    @property
    def is_alive(self) -> bool:
        return self._thread.is_alive()

    def submit(
        self,
        *,
        layer_ids: list[int],
        old_meta: Any,
        new_meta: Any,
        transfer_fn: Callable[
            [int, Any, Any, torch.cuda.Stream | None], list[tuple[int, int]]
        ],
        communicator: EplbCommunicator,
    ) -> None:
        if not layer_ids:
            return
        if len(set(layer_ids)) != len(layer_ids):
            raise ValueError(
                f"AsyncEplbWorker.submit requires distinct layer_ids, got {layer_ids}"
            )
        if self._error is not None:
            raise RuntimeError("AsyncEplbWorker previously failed") from self._error
        with self._lock:
            if self._in_progress:
                raise RuntimeError(
                    "AsyncEplbWorker.submit called while a rebalance is already active"
                )
            self._current_job = _AsyncRebalanceJob(
                layer_ids=list(layer_ids),
                old_meta=old_meta,
                new_meta=new_meta,
                transfer_fn=transfer_fn,
                communicator=communicator,
            )
            self._cancel_requested = False
            self._in_progress = True
            self._job_ready.set()

    def _run(self) -> None:
        bg_stream = self._stream
        while True:
            self._job_ready.wait()
            with self._lock:
                job = self._current_job
                self._current_job = None
                self._job_ready.clear()
                stopping = self._stop_requested
            if job is None:
                if stopping:
                    break
                continue
            try:
                if self._use_cuda:
                    torch.cuda.set_device(self._device_index)
                job_comm = job.communicator
                job_comm.set_stream(bg_stream)
                total = len(job.layer_ids)
                for idx, layer_id in enumerate(job.layer_ids):
                    slot = idx % self._num_buffers
                    with self._lock:
                        prev_consumed = (
                            None if self._stop_requested else self._slot_consumed[slot]
                        )
                    if prev_consumed is not None:
                        with torch.profiler.record_function(
                            f"eplb.bg.wait_slot_{slot}"
                        ):
                            prev_consumed.wait(stream=bg_stream)
                            # Host-issued DMA/RDMA writes (MoRIIO) are not
                            # stream-ordered; synchronize bg_stream so
                            # main-thread move_from_buffer on this slot is
                            # guaranteed done on GPU before overwriting it.
                            _sync_stream(bg_stream)
                        with self._lock:
                            if self._slot_consumed[slot] is prev_consumed:
                                self._slot_consumed[slot] = None
                    # Lockstep cancel/stop check across all EP ranks: every
                    # rank that submitted the job enters idx=0 and they abort
                    # at the same layer, on the vote alone (a stop arriving
                    # after it runs this layer with the peers; the next vote
                    # stops), never stranding peers in the worker's fences.
                    local_cancel = self._cancel_requested or self._stop_requested
                    cancelled = bool(
                        group_max(int(local_cancel), self._worker_cpu_group)
                    )
                    if cancelled:
                        if not self._stop_requested:
                            consumed = CpuGpuEvent(use_cuda=self._use_cuda)
                            pending = PendingLayerCommit(
                                layer_id=-1,
                                copy_plan=[],
                                new_meta=job.new_meta,
                                consumed_event=consumed,
                                is_last=True,
                                buffer_slot=0,
                                cancelled=True,
                            )
                            with self._lock:
                                self._pending_queue.append(pending)
                        break
                    job_comm.set_buffer_slot(slot)
                    with torch.profiler.record_function(
                        f"eplb.bg.transfer_layer_{layer_id}"
                    ):
                        copy_plan = job.transfer_fn(
                            layer_id, job.old_meta, job.new_meta, bg_stream
                        )
                        _sync_stream(bg_stream)
                    consumed = CpuGpuEvent(use_cuda=self._use_cuda)
                    pending = PendingLayerCommit(
                        layer_id=layer_id,
                        copy_plan=copy_plan,
                        new_meta=job.new_meta,
                        consumed_event=consumed,
                        is_last=(idx == total - 1),
                        buffer_slot=slot,
                    )
                    with self._lock:
                        self._slot_consumed[slot] = consumed
                        self._pending_queue.append(pending)
                        if self._stop_requested:
                            consumed.record()
            except BaseException as exc:
                # Do NOT clear ``_in_progress`` here on the failing rank alone:
                # every rank must stay in lockstep and observe the error via
                # ``_all_ranks_ready`` before clearing ``_in_progress``.
                self._error = exc
                logger.exception("AsyncEplbWorker failed")
                return
            if self._stop_requested:
                break

    def _all_ranks_ready(self, main_cpu_group: Any) -> bool:
        has_err = int(self._error is not None)
        with self._lock:
            not_ready = int(len(self._pending_queue) == 0)
        any_err, any_not_ready = group_max_each((has_err, not_ready), main_cpu_group)
        if any_err:
            with self._lock:
                if self._error is None:
                    self._error = RuntimeError(
                        "AsyncEplbWorker failed on a peer EP rank"
                    )
                self._in_progress = False
            raise RuntimeError(
                "AsyncEplbWorker failed on at least one EP rank"
            ) from self._error
        return any_not_ready == 0

    def try_consume_ready(
        self,
        main_cpu_group: Any,
        commit_fn: Callable[[PendingLayerCommit], None],
    ) -> bool:
        """If all EP ranks have a transferred layer ready, commit the FIFO head
        in lockstep on the main thread and release its buffer slot.

        Returns ``True`` if a layer was committed on this call.
        """
        if not self._in_progress and self._error is None:
            return False
        with torch.profiler.record_function("eplb.main.poll_ready"):
            if not self._all_ranks_ready(main_cpu_group):
                return False
        with self._lock:
            pending = self._pending_queue.popleft()
        with torch.profiler.record_function(
            f"eplb.main.commit_layer_{pending.layer_id}"
        ):
            if not pending.cancelled:
                commit_fn(pending)
            pending.consumed_event.record()
            if pending.is_last:
                with self._lock:
                    self._in_progress = False
        return not pending.cancelled

    def drain(
        self,
        main_cpu_group: Any,
        commit_fn: Callable[[PendingLayerCommit], None] | None = None,
        *,
        cancel: bool = False,
        poll_interval_s: float = 0.0005,
    ) -> int:
        """Block until the active async rebalance finishes (or cancels at the
        next layer in lockstep when ``cancel=True``)."""
        if cancel:
            self._cancel_requested = True
        committed = 0
        while self._in_progress or self._error is not None:
            if self.try_consume_ready(
                main_cpu_group,
                commit_fn if commit_fn is not None else (lambda _p: None),
            ):
                committed += 1
            elif self._in_progress or self._error is not None:
                time.sleep(poll_interval_s)
        return committed

    def close(self, timeout: float | None = None) -> None:
        """Request worker shutdown, unblock any waiting slot events, and wait
        for the background thread to exit before returning.

        Raises ``TimeoutError`` if ``timeout`` expires while the thread is
        still alive so callers never tear down communicators or process groups
        under a running worker.
        """
        with self._lock:
            self._cancel_requested = True
            self._stop_requested = True
            queued = list(self._pending_queue)
            self._pending_queue.clear()
            slot_events = [ev for ev in self._slot_consumed if ev is not None]
        seen: list[CpuGpuEvent] = []
        for ev in [*(p.consumed_event for p in queued), *slot_events]:
            if not any(ev is prev for prev in seen):
                seen.append(ev)
                ev.record()
        self._job_ready.set()
        if self._thread.is_alive():
            self._thread.join(timeout=timeout)
        if self._thread.is_alive():
            raise TimeoutError(
                f"AsyncEplbWorker thread {self._thread.name!r} is still alive "
                f"after {timeout}s; refusing to release communicator/process "
                "groups while the worker is still running"
            )
