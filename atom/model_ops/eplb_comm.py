# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Symmetric-memory and RDMA EPLB communicators backed by MoRIIO / MoRI CCO,
plus the background async transfer worker.

Design notes (aligned with vLLM's ``SymmMemEplbCommunicator`` and
``NixlEplbCommunicator``, adapted for ROCm / MI355X / MI455X):

- **No RCCL in migration**: None of the MoRI backends touch RCCL or create an
  extra RCCL process group, avoiding HIP-graph HW-queue stalls and forward
  collective contention.
- **CPU barriers only**: All cross-rank fences run on a dedicated Gloo CPU
  process group (after synchronizing the worker's own stream). Never use GPU
  spin barriers, which can deadlock cooperative MegaMoE kernels.
- **Two isolated CPU groups in async mode**: The background worker's transfer
  barriers run on ``worker_cpu_group``; the main thread's lockstep commit
  consensus runs on ``main_cpu_group`` so the two threads never interleave
  Gloo collectives on the same communicator.

Supported backends:
  - ``symm_mem``: automatic MoRI symmetric-memory selector — tries
    ``mori_cco`` first (lowest latency, 1x layer buffer, zero send staging;
    works both intra-node and across nodes inside one unified LSA / Helios
    UALoE fabric domain), falling back cleanly when ``lsa_size < world_size``
    to ``mori_io_fabric`` (Helios UALoE scale-up fabric) then
    ``mori_io_rdma`` (IB/RoCE).
  - ``mori_cco``: MoRI CCO symmetric window (``alloc_mem`` +
    ``register_window`` + ``DevCommHandle`` flat LSA VA) direct peer GPU
    pointer P2P copy via a batched persistent Triton kernel (intra-node XGMI
    or unified scale-up fabric where ``lsa_size == world_size``, avoiding HIP
    memcpy on peer CCO windows).
  - ``mori_io_fabric``: MoRIIO ``BackendType.FABRIC`` over
    ``mori.io.fabric_alloc`` VMM buffers (intra-node XGMI & cross-node Helios
    UALoE scale-up fabric). Sender-push via ``session.batch_write``.
  - ``mori_io_rdma``: MoRIIO ``BackendType.RDMA`` sender-push via
    ``session.batch_write`` over a single pre-registered staging slab
    (``(num_buffers + 1) * layer_bytes``, allocated once at startup before KV
    cache sizing, avoiding per-layer live-weight NIC pinning and mid-serving
    KFD pinned-memory accounting issues).
"""

from __future__ import annotations

import contextlib
import logging
import socket
import threading
import time
import uuid
import warnings
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch

logger = logging.getLogger("atom")

# Alignment for slicing multiple tensors out of one flat symmetric byte buffer.
_SLAB_ALIGN = 256
# MoRI CCO VMM allocation page granularity (2 MiB on gfx1250).
_CCO_ALLOC_GRANULARITY = 2 << 20
# Extra VMM headroom reserved for ``cco_comm.create_dev_comm()`` internal
# allocations, which also draw from ``per_rank_vmm``.
_CCO_VMM_HEADROOM = 256 << 20
# Persistent CTA count and per-iteration uint64 block size for the batched
# direct peer-pointer Triton P2P copy kernel (kept small so background EPLB
# copies barely contend with concurrent forward / MegaMoE compute kernels).
_CCO_P2P_NUM_PROGRAMS = 16
_CCO_P2P_BLOCK_ELEMS = 1024
# MemoryDesc msgpack field indices (mori/io/common.hpp MSGPACK_DEFINE).
_DESC_FABRIC_HANDLE = 10
_DESC_VPOD_ID = 11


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


def _clear_hip_last_error() -> None:
    """Drain any sticky HIP error left behind by a failed native C++ call.

    ``mori.io.fabric_alloc`` on non-fabric GPUs (e.g. MI355X / ``gfx950``)
    internally fails ``hipMemCreate(..., hipMemHandleTypeFabric)`` with
    ``hipErrorNotSupported`` and returns NULL without clearing the thread's
    HIP error state. Without draining ``hipGetLastError()``, the very next
    PyTorch CUDA/HIP call during ``mori_io_rdma`` fallback raises that stale
    ``hipErrorNotSupported``.
    """
    with contextlib.suppress(Exception):
        import ctypes

        ctypes.CDLL("libamdhip64.so").hipGetLastError()


def _desc_fabric_info(packed_desc: bytes) -> tuple[bool, int]:
    """Return ``(has_fabric_handle, vpod_id)`` from a packed MoRIIO MemoryDesc."""
    import msgpack

    fields = msgpack.unpackb(packed_desc, raw=True)
    handle = fields[_DESC_FABRIC_HANDLE]
    return bool(handle) and any(handle), int(fields[_DESC_VPOD_ID])


def _get_local_ip() -> str:
    try:
        from atom.utils.network import get_ip

        return str(get_ip())
    except (ImportError, OSError, RuntimeError):
        return socket.gethostbyname(socket.gethostname())


def _sync_stream(stream: torch.cuda.Stream | None) -> None:
    if stream is not None:
        stream.synchronize()
    elif torch.cuda.is_available():
        torch.cuda.current_stream().synchronize()


def _cpu_barrier(cpu_group: Any) -> None:
    """Host-only collective barrier over a Gloo CPU process group.

    Uses ``all_reduce`` on a 1-element CPU int32 tensor (matches vLLM's
    ``SymmMemEplbCommunicator._barrier`` and ``NixlEplbCommunicator``): works
    on every Gloo subgroup without touching GPU streams or RCCL.
    """
    if cpu_group is None:
        return
    flag = torch.zeros(1, dtype=torch.int32, device="cpu")
    torch.distributed.all_reduce(flag, group=cpu_group)


def _stream_ctx(stream: torch.cuda.Stream | None):
    if stream is not None:
        return torch.cuda.stream(stream)
    return contextlib.nullcontext()


class _ProbeFallbackError(RuntimeError):
    """Raised when every rank agrees in lockstep that a candidate backend is
    unavailable during ``symm_mem`` auto-selection."""


class _ExternalPtrOwner:
    """Exposes a raw device pointer to PyTorch via ``__cuda_array_interface__``
    and optionally invokes ``free_fn(ptr)`` when garbage-collected."""

    def __init__(
        self,
        ptr: int,
        nbytes: int,
        free_fn: Callable[[int], None] | None = None,
    ) -> None:
        self._ptr = int(ptr)
        self._free_fn = free_fn
        self.__cuda_array_interface__ = {
            "shape": (int(nbytes),),
            "typestr": "|u1",
            "data": (int(ptr), False),
            "version": 3,
            "strides": None,
        }

    def release(self) -> None:
        fn = self._free_fn
        self._free_fn = None
        if fn is not None and self._ptr:
            with contextlib.suppress(Exception):
                fn(self._ptr)

    def __del__(self) -> None:
        self.release()


# ---------------------------------------------------------------------------
# Abstract EPLB Communicator Interface
# ---------------------------------------------------------------------------


class EplbCommunicator(ABC):
    """Abstract transport for EPLB expert weight migration."""

    @property
    def needs_recv_rows(self) -> bool:
        """Whether ``set_transfer_context`` requires every rank's ``recv_rows``
        (mapping ``logical_expert_id -> dst_slot`` in the receiver's buffer)."""
        return False

    @property
    def owned_expert_buffer(self) -> list[torch.Tensor] | None:
        """Backend-allocated symmetric receive buffer (slot 0), or ``None`` to
        use the manager's standard ``_reusable_temp_buffers``."""
        return None

    @property
    def owned_expert_buffers(self) -> list[list[torch.Tensor]] | None:
        """All backend-allocated receive buffer slots (for multi-buffer async
        pipelining), or ``None`` if buffers are managed externally."""
        buf0 = self.owned_expert_buffer
        return [buf0] if buf0 is not None else None

    @property
    def num_recv_buffers(self) -> int:
        """Number of independent receive buffer slots supported by this
        communicator (1 for sync/single-buffer, >=2 for ring-buffer async)."""
        return 1

    @property
    def active_buffer_slot(self) -> int:
        """Currently selected receive buffer slot for the next ``execute()``."""
        return int(getattr(self, "_active_slot", 0))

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
        layer_id: int,
        old_p2l_layer: Sequence[int],
        recv_rows_by_rank: Sequence[dict[int, int]] | None = None,
        src_slots_by_rank: Sequence[dict[int, int]] | None = None,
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

    def close(self) -> None:
        """Release any registered handles / fabric allocations."""


# ---------------------------------------------------------------------------
# Backend 1: MoRIIO FABRIC (``mori_io_fabric`` / ``symm_mem``)
# ---------------------------------------------------------------------------


class MoriIoFabricEplbCommunicator(EplbCommunicator):
    """Symmetric-memory sender-push EPLB over MoRIIO ``BackendType.FABRIC``.

    Allocates one fabric-exportable VMM slab of
    ``(num_buffers + 1) * layer_bytes`` per rank via ``mori.io.fabric_alloc``:
      - Slots ``0 .. num_buffers - 1``: receive ring buffer
        (``owned_expert_buffers``), written by remote peers via
        ``session.batch_write`` and consumed by ``move_from_buffer`` on the
        main stream.
      - Trailing slot (``[num_buffers * layer_bytes, (num_buffers + 1) * layer_bytes)``):
        local send staging so live PyTorch model weights never need to be
        allocated inside fabric memory.

    Works both intra-node (XGMI) and cross-node inside an AMD Helios UALoE
    vPOD, with zero RCCL usage and CPU-only Gloo barriers.
    """

    def __init__(
        self,
        *,
        cpu_group: Any,
        rank: int,
        world_size: int,
        template_layer: Sequence[torch.Tensor],
        num_buffers: int = 1,
        fabric_num_streams: int = 16,
        fabric_num_events: int = 16,
        local_ip: str | None = None,
        mori_io_module: Any = None,
        probe_consensus: bool = False,
    ) -> None:
        if not template_layer:
            raise ValueError("MoriIoFabricEplbCommunicator requires non-empty layer")
        if int(num_buffers) < 1:
            raise ValueError(f"num_buffers must be >= 1, got {num_buffers}")

        self._cpu_group = cpu_group
        self._rank = int(rank)
        self._world_size = int(world_size)
        self._num_buffers = int(num_buffers)
        self._active_slot = 0
        self._stream: torch.cuda.Stream | None = None
        self._owner: _ExternalPtrOwner | None = None
        self._flat_u8: torch.Tensor | None = None
        self._recv_buffers: list[list[torch.Tensor]] = []
        self._recv_buffer: list[torch.Tensor] = []
        self._send_staging: list[torch.Tensor] = []
        self._local_desc: Any = None
        self._engine: Any = None
        self._sessions: dict[int, Any] = {}

        device = template_layer[0].device
        self._device = device
        self._device_id = (
            int(device.index)
            if device.index is not None
            else (torch.cuda.current_device() if device.type == "cuda" else 0)
        )

        self._offsets, self._layer_bytes = _compute_layer_slab_layout(template_layer)
        self._tensor_row_bytes = [t.nbytes // int(t.shape[0]) for t in template_layer]
        self._num_local_experts = int(template_layer[0].shape[0])
        self._send_base_offset = self._num_buffers * self._layer_bytes
        self._total_bytes = (self._num_buffers + 1) * self._layer_bytes

        # Phase 1 (purely local, no collectives): import, fabric_alloc,
        # IOEngine + BackendType.FABRIC, register_memory, verify fabric handle.
        local_exc: BaseException | None = None
        local_desc_packed: bytes | None = None
        local_vpod = -1
        try:
            if mori_io_module is None:
                import mori.io as mori_io_module
            self._mori_io = mori_io_module

            self._owner, self._flat_u8 = self._alloc_fabric_buffer(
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
            self._recv_buffer = self._recv_buffers[0]
            self._send_staging = _slice_layer_views(
                self._flat_u8,
                template_layer,
                self._offsets,
                base_offset=self._send_base_offset,
            )

            ip = local_ip or _get_local_ip()
            engine_key = f"atom-eplb-fabric:{ip}:r{self._rank}:{uuid.uuid4().hex[:8]}"
            self._engine = self._mori_io.IOEngine(
                engine_key,
                self._mori_io.IOEngineConfig(host=str(ip), port=0),
            )
            with warnings.catch_warnings():
                warnings.simplefilter("error", RuntimeWarning)
                self._engine.create_backend(
                    self._mori_io.BackendType.FABRIC,
                    self._mori_io.FabricBackendConfig(
                        int(fabric_num_streams), int(fabric_num_events)
                    ),
                )

            self._local_desc = self._engine.register_memory(
                self._flat_u8.data_ptr(),
                self._total_bytes,
                self._device_id,
                self._mori_io.MemoryLocationType.GPU,
            )
            if self._local_desc is None:
                raise RuntimeError("MoRIIO FABRIC register_memory returned None")
            local_desc_packed = self._local_desc.pack()
            has_handle, local_vpod = self._check_fabric_desc(local_desc_packed)
            if not has_handle:
                raise RuntimeError(
                    f"MoRIIO FABRIC buffer at {self._flat_u8.data_ptr():#x} "
                    f"({self._total_bytes} B) has no fabric handle; device "
                    f"{self._device_id} cannot export fabric memory"
                )
        except Exception as exc:
            if not probe_consensus:
                self.close()
                raise
            local_exc = exc

        if probe_consensus and not _probe_all_ranks_ok(
            self._cpu_group, local_exc is None
        ):
            self.close()
            reason = (
                f"{type(local_exc).__name__}: {local_exc}"
                if local_exc is not None
                else "failed on peer rank"
            )
            raise _ProbeFallbackError(reason) from local_exc

        # Phase 2 (collective, entered only when every rank passed Phase 1):
        # exchange descriptors and build peer sessions.
        assert local_desc_packed is not None
        local_meta = (self._engine.get_engine_desc().pack(), local_desc_packed)
        gathered: list[Any] = [None] * self._world_size
        torch.distributed.all_gather_object(gathered, local_meta, group=self._cpu_group)

        sess_exc: BaseException | None = None
        try:
            for peer in range(self._world_size):
                if peer == self._rank:
                    continue
                peer_engine_packed, peer_desc_packed = gathered[peer]
                peer_has_handle, peer_vpod = self._check_fabric_desc(peer_desc_packed)
                if not peer_has_handle:
                    raise RuntimeError(
                        f"MoRIIO FABRIC peer rank {peer} buffer has no fabric handle"
                    )
                peer_engine_desc = self._mori_io.EngineDesc.unpack(peer_engine_packed)
                self._engine.register_remote_engine(peer_engine_desc)
                peer_mem_desc = self._mori_io.MemoryDesc.unpack(peer_desc_packed)
                session = self._engine.create_session(self._local_desc, peer_mem_desc)
                if session is None:
                    raise RuntimeError(
                        f"MoRIIO FABRIC failed to create session rank {self._rank} "
                        f"(vPOD {local_vpod}) -> rank {peer} (vPOD {peer_vpod})"
                    )
                self._sessions[peer] = session
        except Exception as exc:
            if not probe_consensus:
                self.close()
                raise
            sess_exc = exc

        if probe_consensus and not _probe_all_ranks_ok(
            self._cpu_group, sess_exc is None
        ):
            self.close()
            reason = (
                f"{type(sess_exc).__name__}: {sess_exc}"
                if sess_exc is not None
                else "peer session setup failed on peer rank"
            )
            raise _ProbeFallbackError(reason) from sess_exc

        self._recv_rows_by_rank: Sequence[dict[int, int]] = []
        # (src_tensors, dst_rank, dst_slot, src_slot)
        self._sends: list[tuple[list[torch.Tensor], int, int, int]] = []
        logger.info(
            "Initialized EPLB communicator: MoriIoFabricEplbCommunicator "
            "(rank=%d/%d, layer=%.1f MiB, total_fabric=%.1f MiB, vpod=%d)",
            self._rank,
            self._world_size,
            self._layer_bytes / (1 << 20),
            self._total_bytes / (1 << 20),
            local_vpod,
        )

    def _alloc_fabric_buffer(
        self, nbytes: int, device: torch.device, device_id: int
    ) -> tuple[_ExternalPtrOwner | None, torch.Tensor]:
        if hasattr(self._mori_io, "fabric_alloc_tensor"):
            # Test hook / convenience wrapper when running without CUDA.
            return None, self._mori_io.fabric_alloc_tensor(nbytes, device)
        with (
            torch.cuda.device(device_id)
            if device.type == "cuda"
            else contextlib.nullcontext()
        ):
            try:
                ptr = self._mori_io.fabric_alloc(nbytes, device_id)
            except Exception:
                _clear_hip_last_error()
                raise
            if not ptr:
                _clear_hip_last_error()
                raise RuntimeError(
                    f"mori.io.fabric_alloc({nbytes}, dev={device_id}) returned NULL"
                )
            free_fn = getattr(self._mori_io, "fabric_free", None)
            owner = _ExternalPtrOwner(ptr, nbytes, free_fn=free_fn)
            flat = torch.as_tensor(owner, device=device)
            flat.zero_()
            return owner, flat

    def _check_fabric_desc(self, packed_desc: bytes) -> tuple[bool, int]:
        if hasattr(self._mori_io, "desc_fabric_info"):
            return self._mori_io.desc_fabric_info(packed_desc)
        return _desc_fabric_info(packed_desc)

    @property
    def needs_recv_rows(self) -> bool:
        return True

    @property
    def owned_expert_buffer(self) -> list[torch.Tensor]:
        return self._recv_buffers[0]

    @property
    def owned_expert_buffers(self) -> list[list[torch.Tensor]]:
        return self._recv_buffers

    @property
    def num_recv_buffers(self) -> int:
        return self._num_buffers

    def set_transfer_context(
        self,
        *,
        layer_id: int,
        old_p2l_layer: Sequence[int],
        recv_rows_by_rank: Sequence[dict[int, int]] | None = None,
        src_slots_by_rank: Sequence[dict[int, int]] | None = None,
    ) -> None:
        assert (
            recv_rows_by_rank is not None
        ), "MoriIoFabricEplbCommunicator requires recv_rows_by_rank"
        self._recv_rows_by_rank = recv_rows_by_rank

    def add_send(
        self,
        tensors: list[torch.Tensor],
        dst_rank: int,
        logical_expert_id: int,
        src_slot: int,
    ) -> None:
        dst_slot = self._recv_rows_by_rank[dst_rank][logical_expert_id]
        self._sends.append((tensors, dst_rank, dst_slot, src_slot))

    def add_recv(
        self,
        tensors: list[torch.Tensor],
        src_rank: int,
        logical_expert_id: int,
        dst_slot: int,
    ) -> None:
        # No-op: sender pushes into our fabric recv_buffer in execute().
        pass

    def execute(self) -> None:
        sends = self._sends
        self._sends = []

        # 1. Stage each unique outgoing local expert row into the send staging slot.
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

        # 2. Pre-write barrier: local send staging is visible AND every peer's
        #    active recv slot has been drained by the previous commit_layer.
        _sync_stream(self._stream)
        _cpu_barrier(self._cpu_group)

        # 3. Group writes per dst_rank and issue one batch_write per peer.
        recv_base = self._active_slot * self._layer_bytes
        per_peer: dict[int, tuple[list[int], list[int], list[int]]] = {}
        for _src_tensors, dst_rank, dst_slot, src_slot in sends:
            l_offs, r_offs, sizes = per_peer.setdefault(dst_rank, ([], [], []))
            for t_idx, (t_off, row_bytes) in enumerate(
                zip(self._offsets, self._tensor_row_bytes)
            ):
                local_off = self._send_base_offset + t_off + src_slot * row_bytes
                remote_off = recv_base + t_off + dst_slot * row_bytes
                l_offs.append(local_off)
                r_offs.append(remote_off)
                sizes.append(row_bytes)

        statuses: list[tuple[int, Any]] = []
        for dst_rank, (l_offs, r_offs, sizes) in per_peer.items():
            uid = self._engine.allocate_transfer_uid()
            status = self._sessions[dst_rank].batch_write(l_offs, r_offs, sizes, uid)
            statuses.append((dst_rank, status))

        for dst_rank, status in statuses:
            status.Wait()
            if not status.Succeeded():
                raise RuntimeError(
                    f"MoRIIO FABRIC EPLB batch_write rank {self._rank} -> "
                    f"{dst_rank} failed: code={status.Code()} msg={status.Message()}"
                )

        # 4. Post-write barrier: every incoming push has landed in recv_buffer.
        _cpu_barrier(self._cpu_group)

    def close(self) -> None:
        self._sessions.clear()
        self._local_desc = None
        self._engine = None
        self._recv_buffers = []
        self._recv_buffer = []
        self._send_staging = []
        self._flat_u8 = None
        owner = self._owner
        self._owner = None
        if owner is not None:
            owner.release()


# ---------------------------------------------------------------------------
# Backend 2: MoRIIO RDMA (``mori_io_rdma``, pre-registered staging slab)
# ---------------------------------------------------------------------------


class MoriIoRdmaEplbCommunicator(EplbCommunicator):
    """Sender-push RDMA EPLB over MoRIIO ``BackendType.RDMA`` using a single
    pre-registered staging slab allocated once at startup (before KV cache
    sizing).

    Design notes:
      - Allocates one contiguous GPU staging buffer of
        ``(num_buffers + 1) * layer_bytes`` per rank:
        ``[recv_0 | ... | recv_{N-1} | send_staging]`` and registers ONLY this
        slab with the NIC once in ``__init__``. This avoids registering every
        MoE layer's live weights with the NIC (preventing KFD pinned-memory
        double-accounting OOM / HIP 209 mid-serving; ROCm/mori#721).
      - Creates all ``world_size - 1`` peer RDMA sessions eagerly in
        ``__init__`` so QP setup and memory pinning happen at startup rather
        than on the first rebalance.
      - Uses ``PollCqMode.POLLING`` (matching ``moriio_connector.py`` — upstream
        ``mori``'s ``PollCqMode.EVENT`` loop still busy-spins on
        ``epoll_wait(..., 0)`` and hangs on Pensando ``ionic`` CQ completion
        channels under concurrent ``batch_write``) with
        ``num_worker_threads=1`` to bound background RDMA threads.
    """

    def __init__(
        self,
        *,
        cpu_group: Any,
        rank: int,
        world_size: int,
        template_layer: Sequence[torch.Tensor] | None = None,
        expert_weights_of_layer: dict[int, list[torch.Tensor]] | None = None,
        num_buffers: int = 1,
        qp_per_transfer: int = 4,
        num_worker_threads: int = 1,
        local_ip: str | None = None,
        mori_io_module: Any = None,
        probe_consensus: bool = False,
    ) -> None:
        if template_layer is None and expert_weights_of_layer:
            template_layer = expert_weights_of_layer[min(expert_weights_of_layer)]
        if not template_layer:
            raise ValueError("MoriIoRdmaEplbCommunicator requires non-empty weights")
        if int(num_buffers) < 1:
            raise ValueError(f"num_buffers must be >= 1, got {num_buffers}")

        self._cpu_group = cpu_group
        self._rank = int(rank)
        self._world_size = int(world_size)
        self._num_buffers = int(num_buffers)
        self._active_slot = 0
        self._stream: torch.cuda.Stream | None = None
        self._flat_u8: torch.Tensor | None = None
        self._recv_buffers: list[list[torch.Tensor]] = []
        self._recv_buffer: list[torch.Tensor] = []
        self._send_staging: list[torch.Tensor] = []
        self._local_desc: Any = None
        self._engine: Any = None
        self._sessions: dict[int, Any] = {}

        device = template_layer[0].device
        self._device = device
        self._device_id = (
            int(device.index)
            if device.index is not None
            else (torch.cuda.current_device() if device.type == "cuda" else 0)
        )

        self._offsets, self._layer_bytes = _compute_layer_slab_layout(template_layer)
        self._tensor_row_bytes = [t.nbytes // int(t.shape[0]) for t in template_layer]
        self._num_local_experts = int(template_layer[0].shape[0])
        self._send_base_offset = self._num_buffers * self._layer_bytes
        self._total_bytes = (self._num_buffers + 1) * self._layer_bytes

        # Phase 1 (purely local, no collectives): import, allocate staging slab,
        # create IOEngine + BackendType.RDMA, register_memory.
        local_exc: BaseException | None = None
        local_desc_packed: bytes | None = None
        try:
            if mori_io_module is None:
                import mori.io as mori_io_module
            self._mori_io = mori_io_module

            if hasattr(self._mori_io, "rdma_alloc_tensor"):
                self._flat_u8 = self._mori_io.rdma_alloc_tensor(
                    self._total_bytes, device
                )
            else:
                self._flat_u8 = torch.zeros(
                    self._total_bytes, dtype=torch.uint8, device=device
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
            self._recv_buffer = self._recv_buffers[0]
            self._send_staging = _slice_layer_views(
                self._flat_u8,
                template_layer,
                self._offsets,
                base_offset=self._send_base_offset,
            )

            ip = local_ip or _get_local_ip()
            engine_key = f"atom-eplb-rdma:{ip}:r{self._rank}:{uuid.uuid4().hex[:8]}"
            self._engine = self._mori_io.IOEngine(
                engine_key,
                self._mori_io.IOEngineConfig(host=str(ip), port=0),
            )
            poll_mode = self._mori_io.PollCqMode.POLLING
            rdma_cfg = self._mori_io.RdmaBackendConfig(
                int(qp_per_transfer),
                -1,
                int(num_worker_threads),
                poll_mode,
                False,
            )
            self._engine.create_backend(self._mori_io.BackendType.RDMA, rdma_cfg)

            self._local_desc = self._engine.register_memory(
                self._flat_u8.data_ptr(),
                self._total_bytes,
                self._device_id,
                self._mori_io.MemoryLocationType.GPU,
            )
            if self._local_desc is None:
                raise RuntimeError(
                    "MoRIIO RDMA register_memory(staging_slab) returned None"
                )
            local_desc_packed = self._local_desc.pack()
        except Exception as exc:
            if not probe_consensus:
                self.close()
                raise
            local_exc = exc

        if probe_consensus and not _probe_all_ranks_ok(
            self._cpu_group, local_exc is None
        ):
            self.close()
            reason = (
                f"{type(local_exc).__name__}: {local_exc}"
                if local_exc is not None
                else "failed on peer rank"
            )
            raise _ProbeFallbackError(reason) from local_exc

        # Phase 2 (collective, entered only when every rank passed Phase 1):
        # exchange descriptors and eagerly create all peer RDMA sessions.
        assert local_desc_packed is not None
        local_payload = (self._engine.get_engine_desc().pack(), local_desc_packed)
        gathered: list[Any] = [None] * self._world_size
        torch.distributed.all_gather_object(
            gathered, local_payload, group=self._cpu_group
        )

        sess_exc: BaseException | None = None
        try:
            for peer in range(self._world_size):
                if peer == self._rank:
                    continue
                peer_engine_packed, peer_desc_packed = gathered[peer]
                self._engine.register_remote_engine(
                    self._mori_io.EngineDesc.unpack(peer_engine_packed)
                )
                peer_mem_desc = self._mori_io.MemoryDesc.unpack(peer_desc_packed)
                session = self._engine.create_session(self._local_desc, peer_mem_desc)
                if session is None:
                    raise RuntimeError(
                        f"MoRIIO RDMA failed to create session rank {self._rank} -> "
                        f"rank {peer}"
                    )
                self._sessions[peer] = session
        except Exception as exc:
            if not probe_consensus:
                self.close()
                raise
            sess_exc = exc

        if probe_consensus and not _probe_all_ranks_ok(
            self._cpu_group, sess_exc is None
        ):
            self.close()
            reason = (
                f"{type(sess_exc).__name__}: {sess_exc}"
                if sess_exc is not None
                else "peer session setup failed on peer rank"
            )
            raise _ProbeFallbackError(reason) from sess_exc

        self._recv_rows_by_rank: Sequence[dict[int, int]] = []
        # (src_tensors, dst_rank, dst_slot, src_slot)
        self._sends: list[tuple[list[torch.Tensor], int, int, int]] = []
        logger.info(
            "Initialized EPLB communicator: MoriIoRdmaEplbCommunicator "
            "(rank=%d/%d, layer=%.1f MiB, total_rdma_slab=%.1f MiB, slots=%d)",
            self._rank,
            self._world_size,
            self._layer_bytes / (1 << 20),
            self._total_bytes / (1 << 20),
            self._num_buffers,
        )

    @property
    def needs_recv_rows(self) -> bool:
        return True

    @property
    def owned_expert_buffer(self) -> list[torch.Tensor]:
        return self._recv_buffers[0]

    @property
    def owned_expert_buffers(self) -> list[list[torch.Tensor]]:
        return self._recv_buffers

    @property
    def num_recv_buffers(self) -> int:
        return self._num_buffers

    def set_transfer_context(
        self,
        *,
        layer_id: int,
        old_p2l_layer: Sequence[int],
        recv_rows_by_rank: Sequence[dict[int, int]] | None = None,
        src_slots_by_rank: Sequence[dict[int, int]] | None = None,
    ) -> None:
        assert (
            recv_rows_by_rank is not None
        ), "MoriIoRdmaEplbCommunicator requires recv_rows_by_rank"
        self._recv_rows_by_rank = recv_rows_by_rank

    def add_send(
        self,
        tensors: list[torch.Tensor],
        dst_rank: int,
        logical_expert_id: int,
        src_slot: int,
    ) -> None:
        dst_slot = self._recv_rows_by_rank[dst_rank][logical_expert_id]
        self._sends.append((tensors, int(dst_rank), int(dst_slot), int(src_slot)))

    def add_recv(
        self,
        tensors: list[torch.Tensor],
        src_rank: int,
        logical_expert_id: int,
        dst_slot: int,
    ) -> None:
        # No-op: sender pushes into our registered RDMA recv_buffer in execute().
        pass

    def execute(self) -> None:
        sends = self._sends
        self._sends = []

        # 1. Stage each unique outgoing local expert row into the RDMA send slab.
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

        # 2. Pre-write barrier: local send staging is visible AND every peer's
        #    active recv slot has been drained by the previous commit_layer.
        _sync_stream(self._stream)
        _cpu_barrier(self._cpu_group)

        # 3. Group writes per dst_rank and issue one batch_write per peer.
        recv_base = self._active_slot * self._layer_bytes
        per_peer: dict[int, tuple[list[int], list[int], list[int]]] = {}
        for _src_tensors, dst_rank, dst_slot, src_slot in sends:
            l_offs, r_offs, sizes = per_peer.setdefault(dst_rank, ([], [], []))
            for t_off, row_bytes in zip(self._offsets, self._tensor_row_bytes):
                local_off = self._send_base_offset + t_off + src_slot * row_bytes
                remote_off = recv_base + t_off + dst_slot * row_bytes
                l_offs.append(local_off)
                r_offs.append(remote_off)
                sizes.append(row_bytes)

        statuses: list[tuple[int, Any]] = []
        for dst_rank, (l_offs, r_offs, sizes) in per_peer.items():
            uid = self._engine.allocate_transfer_uid()
            status = self._sessions[dst_rank].batch_write(l_offs, r_offs, sizes, uid)
            statuses.append((dst_rank, status))

        for dst_rank, status in statuses:
            status.Wait()
            if not status.Succeeded():
                raise RuntimeError(
                    f"MoRIIO RDMA EPLB batch_write rank {self._rank} -> "
                    f"{dst_rank} failed: code={status.Code()} msg={status.Message()}"
                )

        # 4. Post-write barrier: every incoming RDMA write has landed.
        _cpu_barrier(self._cpu_group)

    def close(self) -> None:
        self._sessions.clear()
        self._local_desc = None
        self._engine = None
        self._recv_buffers = []
        self._recv_buffer = []
        self._send_staging = []
        self._flat_u8 = None


# ---------------------------------------------------------------------------
# Backend 3: MoRI CCO Symmetric Window (``mori_cco``, intra-node direct P2P)
# ---------------------------------------------------------------------------


def _resolve_cco_lsa_ptrs(
    cco_comm: Any,
    window: Any,
    local_ptr: int,
    world_size: int,
    device: torch.device,
    *,
    cpu_group: Any = None,
    expected_rank: int | None = None,
    total_bytes: int = 0,
    probe_consensus: bool = False,
) -> tuple[list[int], Any]:
    """Resolve every peer rank's direct P2P base pointer for a MoRI CCO window.

    Returns ``(peer_ptrs, dev_comm_handle)`` where ``dev_comm_handle`` (if
    created) must stay alive for the lifetime of the communicator.

    Resolution order:
      1. ``window.lsa_ptr(rank, 0)`` if exposed directly by the wheel.
      2. ``cco_comm.create_dev_comm()`` flat LSA VA geometry
         (``flat_base + peer_lsa_rank * per_rank_size + peer_local_offset``),
         the standard host-side API in ``mori.cco.Communicator``.
      3. 1-wave FlyDSL fallback querying ``mori.cco.device.flydsl.Window``.
    """
    if hasattr(window, "lsa_ptr"):
        return [int(window.lsa_ptr(r, 0)) for r in range(world_size)], None

    if hasattr(cco_comm, "create_dev_comm"):
        dev_comm = None
        dev_exc: BaseException | None = None
        try:
            dev_comm = cco_comm.create_dev_comm()
        except Exception as exc:
            _clear_hip_last_error()
            if not probe_consensus:
                raise
            dev_exc = exc

        if probe_consensus and not _probe_all_ranks_ok(
            cpu_group, dev_exc is None and dev_comm is not None
        ):
            if dev_comm is not None and hasattr(dev_comm, "close"):
                with contextlib.suppress(Exception):
                    dev_comm.close()
            reason = (
                f"{type(dev_exc).__name__}: {dev_exc}"
                if dev_exc is not None
                else "create_dev_comm failed on peer rank"
            )
            raise _ProbeFallbackError(reason) from dev_exc

        assert dev_comm is not None
        try:
            if hasattr(cco_comm, "barrier"):
                cco_comm.barrier()
            flat_base = int(dev_comm.flat_base)
            per_rank_size = int(dev_comm.per_rank_size)
            lsa_rank = int(dev_comm.lsa_rank)
            lsa_size = int(dev_comm.lsa_size)
            lsa_ok = lsa_size >= world_size
            if probe_consensus:
                if not _probe_all_ranks_ok(cpu_group, lsa_ok):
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
                    flat_base + r * per_rank_size + local_off
                    for r in range(world_size)
                ]
        except BaseException:
            if hasattr(dev_comm, "close"):
                with contextlib.suppress(Exception):
                    dev_comm.close()
            raise
        return peer_ptrs, dev_comm

    import flydsl.compiler as flyc
    import flydsl.expr as fx
    import mori.cco.device.flydsl as cco_dev
    from aiter.ops.flydsl.kernels.tensor_shim import ptr_buf_tensor

    addr_out = torch.empty((world_size,), dtype=torch.int64, device=device)

    @flyc.kernel(name=f"eplb_cco_lsa_table_n{world_size}", known_block_size=[64, 1, 1])
    def _kernel(handle: fx.Int64, out_ptr: fx.Int64):
        tid = fx.Int32(fx.thread_idx.x)
        if tid < fx.Int32(world_size):
            out = ptr_buf_tensor(out_ptr, fx.Int64)
            out[tid] = fx.Int64(cco_dev.Window(handle).lsa_ptr(tid, 0))

    @flyc.jit
    def _launch(handle: fx.Int64, out_ptr: fx.Int64):
        _kernel(handle, out_ptr).launch(grid=(1, 1, 1), block=(64, 1, 1))

    handle_val = int(getattr(window, "handle", window))
    _launch(fx.Int64(handle_val), fx.Int64(addr_out.data_ptr()))
    torch.cuda.synchronize(device)
    return [int(x) for x in addr_out.cpu().tolist()], None


_CCO_P2P_KERNEL: Any = None


def _use_cco_p2p_kernel(device: torch.device) -> bool:
    """Return True when the batched Triton P2P copy kernel should be used."""
    return device.type == "cuda" and torch.cuda.is_available()


def _get_cco_p2p_copy_kernel() -> Any:
    """Return the cached batched Triton direct peer-pointer P2P copy kernel,
    or ``None`` if Triton is unavailable."""
    global _CCO_P2P_KERNEL
    if _CCO_P2P_KERNEL is not None:
        return _CCO_P2P_KERNEL
    try:
        import triton
        import triton.language as tl
    except ImportError:
        return None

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


class MoriCcoSymmMemEplbCommunicator(EplbCommunicator):
    """Direct peer-pointer symmetric-memory EPLB over ``mori.cco`` (intra-node).

    1:1 port of vLLM's ``SymmMemEplbCommunicator`` adapted for ROCm / CCO:
      - Allocates one symmetric receive buffer via ``cco_comm.alloc_mem`` +
        ``cco_comm.register_window`` and maps every peer's direct P2P LSA
        address into typed ``_peer_buffers[dst_rank]`` tensor views.
      - Senders write directly from live PyTorch weights into peers' symmetric
        receive buffers via a single batched persistent Triton kernel targeting
        peer LSA pointers (zero send staging copy, zero RCCL, zero HIP
        memcpy onto peer CCO windows, bounded CU footprint).
      - Uses CPU-only Gloo barriers so cooperative MegaMoE kernels never
        deadlock.
    """

    def __init__(
        self,
        *,
        cpu_group: Any,
        rank: int,
        world_size: int,
        template_layer: Sequence[torch.Tensor],
        num_buffers: int = 1,
        cco_comm: Any = None,
        mori_cco_module: Any = None,
        probe_consensus: bool = False,
    ) -> None:
        if not template_layer:
            raise ValueError("MoriCcoSymmMemEplbCommunicator requires non-empty layer")
        if int(num_buffers) < 1:
            raise ValueError(f"num_buffers must be >= 1, got {num_buffers}")

        self._cpu_group = cpu_group
        self._rank = int(rank)
        self._world_size = int(world_size)
        self._num_buffers = int(num_buffers)
        self._active_slot = 0
        self._stream: torch.cuda.Stream | None = None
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
        self._peer_buffers: list[list[torch.Tensor]] = []
        self._recv_buffers: list[list[torch.Tensor]] = []
        self._recv_buffer: list[torch.Tensor] = []
        self._desc_src_h: torch.Tensor | None = None
        self._desc_dst_h: torch.Tensor | None = None
        self._desc_sz_h: torch.Tensor | None = None
        self._desc_src_d: torch.Tensor | None = None
        self._desc_dst_d: torch.Tensor | None = None
        self._desc_sz_d: torch.Tensor | None = None
        self._p2p_kernel: Any = None

        dev_ctx = (
            torch.cuda.device(device)
            if device.type == "cuda"
            else contextlib.nullcontext()
        )

        # Phase 1 (purely local, no collectives): verify mori.cco importable
        # and, on CUDA, pre-allocate descriptor buffers + warm up the batched
        # Triton P2P copy kernel BEFORE any rank enters Gloo or MoRI
        # collectives. A single-rank failure (import, pinned-memory alloc, or
        # Triton JIT) therefore falls back via consensus instead of aborting
        # symm_mem after collective window registration.
        local_exc: BaseException | None = None
        try:
            if cco_comm is None and mori_cco_module is None:
                import mori.cco as mori_cco_module
            if _use_cco_p2p_kernel(device):
                with dev_ctx:
                    kernel = _get_cco_p2p_copy_kernel()
                    if kernel is not None:
                        self._p2p_kernel = kernel
                        num_local = int(template_layer[0].shape[0])
                        init_cap = max(
                            64, num_local * self._world_size * len(template_layer)
                        )
                        self._alloc_desc_buffers(init_cap)
                        assert self._desc_src_d is not None
                        self._warmup_p2p_kernel(int(self._desc_src_d.data_ptr()))
        except Exception as exc:
            self._clear_desc_buffers()
            self._p2p_kernel = None
            if not probe_consensus:
                raise
            local_exc = exc

        if probe_consensus and not _probe_all_ranks_ok(
            self._cpu_group, local_exc is None
        ):
            self._clear_desc_buffers()
            self._p2p_kernel = None
            reason = (
                f"{type(local_exc).__name__}: {local_exc}"
                if local_exc is not None
                else "failed on peer rank"
            )
            raise _ProbeFallbackError(reason) from local_exc

        # Note: Do not gate on same hostname here — on Helios (gfx1250), a
        # unified scale-up UALoE fabric spans multiple trays inside one vPOD
        # with ``dev_comm.lsa_size == world_size``. Multi-node clusters without
        # cross-node LSA (e.g. MI355X or cross-vPOD Helios) report
        # ``lsa_size < world_size`` in ``_resolve_cco_lsa_ptrs`` and fall back
        # cleanly via ``_ProbeFallbackError`` under ``probe_consensus=True``.

        self._offsets, self._layer_bytes = _compute_layer_slab_layout(template_layer)
        self._tensor_row_bytes = [t.nbytes // int(t.shape[0]) for t in template_layer]
        self._total_bytes = self._num_buffers * self._layer_bytes
        self._alloc_bytes = _round_up(self._total_bytes, _CCO_ALLOC_GRANULARITY)
        self._per_rank_vmm = _round_up(
            self._alloc_bytes + _CCO_VMM_HEADROOM, _CCO_ALLOC_GRANULARITY
        )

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
                if probe_consensus and not _probe_all_ranks_ok(
                    self._cpu_group, uid_exc is None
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
                    uids, local_uid, group=self._cpu_group
                )
                uid = uids[0]
                cco_comm = comm_cls.init(
                    self._world_size,
                    self._rank,
                    uid,
                    per_rank_vmm=self._per_rank_vmm,
                )
                self._cco_comm = cco_comm
                self._owns_comm = True
                try:
                    cco_comm.barrier()
                except BaseException:
                    self.close()
                    raise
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
                _clear_hip_last_error()
                if not probe_consensus:
                    self.close()
                    raise
                alloc_exc = exc

            if probe_consensus and not _probe_all_ranks_ok(
                self._cpu_group, alloc_exc is None and self._local_raw is not None
            ):
                self.close()
                reason = (
                    f"{type(alloc_exc).__name__}: {alloc_exc}"
                    if alloc_exc is not None
                    else "alloc_mem failed on peer rank"
                )
                raise _ProbeFallbackError(reason) from alloc_exc

            # Collective window registration + DevComm creation: a rank-local
            # failure here would leave peers waiting inside MoRI's collective,
            # so treat failures from here onward as fatal (no fallback), while
            # still cleaning up local handles before propagating.
            try:
                local_ptr = (
                    int(self._local_raw.ptr)
                    if hasattr(self._local_raw, "ptr")
                    else int(self._local_raw.data_ptr())
                )
                local_size = int(getattr(self._local_raw, "size", self._alloc_bytes))
                self._window = self._cco_comm.register_window(local_ptr, local_size)
                self._dev_comm = None

                # Mock windows (CPU/unit-test fakes) expose get_peer_tensor and
                # do not use the Triton peer-pointer kernel.
                use_mock_tensors = hasattr(self._window, "get_peer_tensor")
                if use_mock_tensors:
                    self._p2p_kernel = None
                    self._clear_desc_buffers()
                self._peer_owners = []
                self._peer_base_ptrs = []
                self._peer_buffers_by_slot = []

                if use_mock_tensors:
                    peer_flats = [
                        self._window.get_peer_tensor(r) for r in range(self._world_size)
                    ]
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
                    self._peer_buffers = self._peer_buffers_by_slot[0]
                    self._recv_buffers = [
                        self._peer_buffers_by_slot[s][self._rank]
                        for s in range(self._num_buffers)
                    ]
                else:
                    peer_ptrs, self._dev_comm = _resolve_cco_lsa_ptrs(
                        self._cco_comm,
                        self._window,
                        local_ptr,
                        self._world_size,
                        device,
                        cpu_group=self._cpu_group,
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

                    # Always wrap ONLY our local window allocation as PyTorch
                    # views for ``owned_expert_buffers``. Remote peer pointers
                    # stay raw int64 VAs when using the Triton P2P kernel so
                    # PyTorch never calls ``hipPointerGetAttributes`` or
                    # implicit peer copies on remote VMM pointers during
                    # ``torch.as_tensor``.
                    local_owner = _ExternalPtrOwner(
                        peer_ptrs[self._rank], self._total_bytes, free_fn=None
                    )
                    self._peer_owners.append(local_owner)
                    local_flat = torch.as_tensor(local_owner, device=device)
                    if local_flat.data_ptr() != peer_ptrs[self._rank]:
                        raise RuntimeError(
                            "torch.as_tensor copied local CCO window instead of "
                            f"aliasing ({local_flat.data_ptr():#x} != "
                            f"{peer_ptrs[self._rank]:#x})"
                        )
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
                        peer_flats = []
                        for r, ptr in enumerate(peer_ptrs):
                            if r == self._rank:
                                peer_flats.append(local_flat)
                            else:
                                owner = _ExternalPtrOwner(
                                    ptr, self._total_bytes, free_fn=None
                                )
                                self._peer_owners.append(owner)
                                t_flat = torch.as_tensor(owner, device=device)
                                if t_flat.data_ptr() != ptr:
                                    raise RuntimeError(
                                        f"torch.as_tensor copied peer {r} CCO window "
                                        f"instead of aliasing ({t_flat.data_ptr():#x} "
                                        f"!= {ptr:#x})"
                                    )
                                peer_flats.append(t_flat)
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
                        self._peer_buffers = self._peer_buffers_by_slot[0]
                    else:
                        self._peer_buffers = []

                self._recv_buffer = self._recv_buffers[0]
                self._recv_rows_by_rank: Sequence[dict[int, int]] = []
                # (src_tensors, dst_rank, dst_slot)
                self._sends: list[tuple[list[torch.Tensor], int, int]] = []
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

    def _clear_desc_buffers(self) -> None:
        self._desc_src_h = None
        self._desc_dst_h = None
        self._desc_sz_h = None
        self._desc_src_d = None
        self._desc_dst_d = None
        self._desc_sz_d = None

    def _alloc_desc_buffers(self, capacity: int) -> None:
        cap = _round_up(max(64, int(capacity)), 16)
        self._desc_src_h = torch.empty(
            (cap,), dtype=torch.int64, device="cpu", pin_memory=True
        )
        self._desc_dst_h = torch.empty(
            (cap,), dtype=torch.int64, device="cpu", pin_memory=True
        )
        self._desc_sz_h = torch.empty(
            (cap,), dtype=torch.int64, device="cpu", pin_memory=True
        )
        self._desc_src_d = torch.empty((cap,), dtype=torch.int64, device=self._device)
        self._desc_dst_d = torch.empty((cap,), dtype=torch.int64, device=self._device)
        self._desc_sz_d = torch.empty((cap,), dtype=torch.int64, device=self._device)

    def _warmup_p2p_kernel(self, local_ptr: int) -> None:
        """Compile the batched Triton P2P kernel once on the main thread using
        two 0-byte no-op descriptors so background ``execute()`` hits the exact
        cached specialization (``do_not_specialize=['num_ops']``)."""
        assert self._p2p_kernel is not None
        assert self._desc_src_h is not None and self._desc_src_d is not None
        assert self._desc_dst_h is not None and self._desc_dst_d is not None
        assert self._desc_sz_h is not None and self._desc_sz_d is not None
        for i in range(2):
            self._desc_src_h[i] = int(local_ptr)
            self._desc_dst_h[i] = int(local_ptr)
            self._desc_sz_h[i] = 0
        self._desc_src_d[:2].copy_(self._desc_src_h[:2], non_blocking=False)
        self._desc_dst_d[:2].copy_(self._desc_dst_h[:2], non_blocking=False)
        self._desc_sz_d[:2].copy_(self._desc_sz_h[:2], non_blocking=False)
        self._p2p_kernel[(_CCO_P2P_NUM_PROGRAMS,)](
            self._desc_src_d,
            self._desc_dst_d,
            self._desc_sz_d,
            2,
            BLOCK_ELEMS=_CCO_P2P_BLOCK_ELEMS,
        )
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
                if not src_t.is_contiguous():
                    src_t = src_t.contiguous()
                    keepalive.append(src_t)
                dst_ptr = peer_base + t_off + dst_slot * row_bytes
                raw_ops.append((src_t.data_ptr(), dst_ptr, src_t.nbytes))

        ops = _coalesce_ptr_copies(raw_ops)
        if not ops:
            return keepalive

        num_ops = len(ops)
        assert self._desc_src_h is not None and self._desc_src_d is not None
        assert self._desc_dst_h is not None and self._desc_dst_d is not None
        assert self._desc_sz_h is not None and self._desc_sz_d is not None
        if num_ops > self._desc_src_h.shape[0]:
            self._alloc_desc_buffers(num_ops)
            assert self._desc_src_h is not None and self._desc_src_d is not None
            assert self._desc_dst_h is not None and self._desc_dst_d is not None
            assert self._desc_sz_h is not None and self._desc_sz_d is not None

        src_row = self._desc_src_h
        dst_row = self._desc_dst_h
        sz_row = self._desc_sz_h
        for i, (s_ptr, d_ptr, nbytes) in enumerate(ops):
            src_row[i] = s_ptr
            dst_row[i] = d_ptr
            sz_row[i] = nbytes

        self._desc_src_d[:num_ops].copy_(src_row[:num_ops], non_blocking=True)
        self._desc_dst_d[:num_ops].copy_(dst_row[:num_ops], non_blocking=True)
        self._desc_sz_d[:num_ops].copy_(sz_row[:num_ops], non_blocking=True)
        self._p2p_kernel[(_CCO_P2P_NUM_PROGRAMS,)](
            self._desc_src_d,
            self._desc_dst_d,
            self._desc_sz_d,
            num_ops,
            BLOCK_ELEMS=_CCO_P2P_BLOCK_ELEMS,
        )
        return keepalive

    @property
    def needs_recv_rows(self) -> bool:
        return True

    @property
    def owned_expert_buffer(self) -> list[torch.Tensor]:
        return self._recv_buffers[0]

    @property
    def owned_expert_buffers(self) -> list[list[torch.Tensor]]:
        return self._recv_buffers

    @property
    def num_recv_buffers(self) -> int:
        return self._num_buffers

    def set_transfer_context(
        self,
        *,
        layer_id: int,
        old_p2l_layer: Sequence[int],
        recv_rows_by_rank: Sequence[dict[int, int]] | None = None,
        src_slots_by_rank: Sequence[dict[int, int]] | None = None,
    ) -> None:
        assert (
            recv_rows_by_rank is not None
        ), "MoriCcoSymmMemEplbCommunicator requires recv_rows_by_rank"
        self._recv_rows_by_rank = recv_rows_by_rank

    def add_send(
        self,
        tensors: list[torch.Tensor],
        dst_rank: int,
        logical_expert_id: int,
        src_slot: int,
    ) -> None:
        dst_slot = self._recv_rows_by_rank[dst_rank][logical_expert_id]
        self._sends.append((tensors, int(dst_rank), int(dst_slot)))

    def add_recv(
        self,
        tensors: list[torch.Tensor],
        src_rank: int,
        logical_expert_id: int,
        dst_slot: int,
    ) -> None:
        # No-op: sender copies straight into our symmetric receive buffer.
        pass

    def execute(self) -> None:
        sends = self._sends
        self._sends = []
        slot = self._active_slot
        keepalive: list[torch.Tensor] = []
        with _stream_ctx(self._stream):
            # 1. Every peer's active receive buffer slot is free to overwrite.
            with torch.profiler.record_function("eplb.cco.pre_barrier"):
                _sync_stream(self._stream)
                _cpu_barrier(self._cpu_group)
            # 2. Direct P2P writes into peers' symmetric LSA windows.
            with torch.profiler.record_function("eplb.cco.p2p_copy"):
                if self._p2p_kernel is not None:
                    keepalive = self._launch_p2p_kernel_copies(sends, slot)
                else:
                    peer_buffers = self._peer_buffers_by_slot[slot]
                    for src_tensors, dst_rank, dst_slot in sends:
                        for src_t, peer_t in zip(src_tensors, peer_buffers[dst_rank]):
                            _as_flat_u8(peer_t[dst_slot]).copy_(
                                _as_flat_u8(src_t), non_blocking=True
                            )
            # 3. Every push has landed in its receiver's buffer.
            with torch.profiler.record_function("eplb.cco.post_barrier"):
                _sync_stream(self._stream)
                keepalive.clear()
                _cpu_barrier(self._cpu_group)

    def close(self) -> None:
        self._peer_buffers_by_slot.clear()
        self._peer_buffers.clear()
        self._recv_buffers.clear()
        self._recv_buffer = []
        self._peer_owners.clear()
        self._peer_base_ptrs.clear()
        self._clear_desc_buffers()
        for attr in ("_dev_comm", "_window", "_local_raw"):
            res = getattr(self, attr, None)
            setattr(self, attr, None)
            if res is not None and hasattr(res, "close"):
                with contextlib.suppress(Exception):
                    res.close()
        if self._owns_comm and self._cco_comm is not None:
            comm = self._cco_comm
            self._cco_comm = None
            with contextlib.suppress(Exception):
                comm.destroy()


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def _probe_all_ranks_ok(cpu_group: Any, local_ok: bool) -> bool:
    """Return True iff every rank in ``cpu_group`` reports ``local_ok=True``."""
    err = int(not local_ok)
    if cpu_group is None:
        return err == 0
    flag = torch.tensor([err], dtype=torch.int32, device="cpu")
    torch.distributed.all_reduce(flag, group=cpu_group)
    return int(flag[0].item()) == 0


def _auto_select_symm_mem_communicator(
    *,
    cpu_group: Any,
    rank: int,
    world_size: int,
    expert_weights_of_layer: dict[int, list[torch.Tensor]],
    num_buffers: int = 1,
    cco_comm: Any = None,
    mori_io_module: Any = None,
    mori_cco_module: Any = None,
) -> EplbCommunicator:
    """Auto-select the fastest available MoRI symmetric-memory backend in
    lockstep across all EP ranks:
      ``mori_cco`` -> ``mori_io_fabric`` -> ``mori_io_rdma``

    ``mori_cco`` works both intra-node and across nodes inside a unified
    scale-up LSA / Helios UALoE fabric domain (``lsa_size == world_size``),
    and falls back cleanly via ``_ProbeFallbackError`` when ranks span
    multiple LSA domains (e.g. multi-node MI355X or cross-vPOD Helios).
    """
    hosts: list[Any] = [None] * int(world_size)
    torch.distributed.all_gather_object(hosts, socket.gethostname(), group=cpu_group)
    is_single_node = len(set(hosts)) == 1
    candidates = ("mori_cco", "mori_io_fabric", "mori_io_rdma")

    first_layer = expert_weights_of_layer[min(expert_weights_of_layer)]
    errors: list[str] = []
    for cand in candidates:
        try:
            if cand == "mori_cco":
                comm: EplbCommunicator = MoriCcoSymmMemEplbCommunicator(
                    cpu_group=cpu_group,
                    rank=rank,
                    world_size=world_size,
                    template_layer=first_layer,
                    num_buffers=num_buffers,
                    cco_comm=cco_comm,
                    mori_cco_module=mori_cco_module,
                    probe_consensus=True,
                )
            elif cand == "mori_io_fabric":
                comm = MoriIoFabricEplbCommunicator(
                    cpu_group=cpu_group,
                    rank=rank,
                    world_size=world_size,
                    template_layer=first_layer,
                    num_buffers=num_buffers,
                    mori_io_module=mori_io_module,
                    probe_consensus=True,
                )
            else:
                comm = MoriIoRdmaEplbCommunicator(
                    cpu_group=cpu_group,
                    rank=rank,
                    world_size=world_size,
                    template_layer=first_layer,
                    expert_weights_of_layer=expert_weights_of_layer,
                    num_buffers=num_buffers,
                    mori_io_module=mori_io_module,
                    probe_consensus=True,
                )
        except _ProbeFallbackError as exc:
            reason = str(exc) or "unavailable"
            errors.append(f"{cand}: {reason}")
            logger.warning(
                "EPLB communicator='symm_mem' probe %s unavailable (%s); trying next fallback",
                cand,
                reason,
            )
            continue

        logger.info(
            "EPLB communicator='symm_mem' auto-selected %s "
            "(single_node=%s, slots=%d, rank=%d/%d)",
            cand,
            is_single_node,
            comm.num_recv_buffers,
            rank,
            world_size,
        )
        return comm

    raise RuntimeError(
        f"EPLB communicator='symm_mem' found no usable MoRI backend "
        f"(single_node={is_single_node}): " + "; ".join(errors)
    )


def create_eplb_communicator(
    *,
    backend: str,
    cpu_group: Any,
    rank: int,
    world_size: int,
    expert_weights_of_layer: dict[int, list[torch.Tensor]],
    num_buffers: int = 1,
    cco_comm: Any = None,
    mori_io_module: Any = None,
    mori_cco_module: Any = None,
) -> EplbCommunicator | None:
    """Instantiate the configured EPLB communicator backend.

    Returns ``None`` for ``backend == "rccl"`` so ``EPLBManager`` keeps its
    legacy RCCL ``batch_isend_irecv`` path unchanged.
    """
    name = str(backend).lower().strip()
    if name == "rccl":
        return None

    first_layer = expert_weights_of_layer[min(expert_weights_of_layer)]
    if name == "symm_mem":
        return _auto_select_symm_mem_communicator(
            cpu_group=cpu_group,
            rank=rank,
            world_size=world_size,
            expert_weights_of_layer=expert_weights_of_layer,
            num_buffers=num_buffers,
            cco_comm=cco_comm,
            mori_io_module=mori_io_module,
            mori_cco_module=mori_cco_module,
        )
    if name == "mori_io_fabric":
        return MoriIoFabricEplbCommunicator(
            cpu_group=cpu_group,
            rank=rank,
            world_size=world_size,
            template_layer=first_layer,
            num_buffers=num_buffers,
            mori_io_module=mori_io_module,
        )
    if name == "mori_io_rdma":
        return MoriIoRdmaEplbCommunicator(
            cpu_group=cpu_group,
            rank=rank,
            world_size=world_size,
            template_layer=first_layer,
            expert_weights_of_layer=expert_weights_of_layer,
            num_buffers=num_buffers,
            mori_io_module=mori_io_module,
        )
    if name == "mori_cco":
        return MoriCcoSymmMemEplbCommunicator(
            cpu_group=cpu_group,
            rank=rank,
            world_size=world_size,
            template_layer=first_layer,
            num_buffers=num_buffers,
            cco_comm=cco_comm,
            mori_cco_module=mori_cco_module,
        )
    raise ValueError(f"Unknown EPLB communicator backend: {backend!r}")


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
    is_first: bool
    is_last: bool
    all_layer_ids: list[int]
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
    communicator: EplbCommunicator | None = None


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
           - One tiny 2-int32 CPU ``all_reduce`` on ``main_cpu_group`` ensures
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
        communicator: EplbCommunicator,
        worker_cpu_group: Any = None,
    ) -> None:
        self._device = device
        self._use_cuda = device.type == "cuda" and torch.cuda.is_available()
        self._communicator = communicator
        self._worker_cpu_group = (
            worker_cpu_group
            if worker_cpu_group is not None
            else getattr(communicator, "_cpu_group", None)
        )
        self._num_buffers = max(1, int(communicator.num_recv_buffers))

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
    def num_buffers(self) -> int:
        return self._num_buffers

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
        communicator: EplbCommunicator | None = None,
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
        bg_stream: torch.cuda.Stream | None = None
        if self._use_cuda:
            dev_idx = (
                self._device.index
                if self._device.index is not None
                else torch.cuda.current_device()
            )
            torch.cuda.set_device(dev_idx)
            bg_stream = torch.cuda.Stream(device=self._device)
        self._communicator.set_stream(bg_stream)

        while not self._stop_requested:
            self._job_ready.wait()
            if self._stop_requested:
                break
            with self._lock:
                job = self._current_job
                self._current_job = None
                self._job_ready.clear()
            if job is None:
                continue
            try:
                job_comm = (
                    job.communicator
                    if job.communicator is not None
                    else self._communicator
                )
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
                    # Lockstep cancel/stop check across all EP ranks: when
                    # drain(cancel=True) or close() runs, all ranks agree to
                    # abort at the exact same next layer instead of leaving a
                    # peer parked in worker_cpu_group barriers.
                    local_cancel = self._cancel_requested or self._stop_requested
                    if self._worker_cpu_group is not None:
                        cflag = torch.tensor(
                            [int(local_cancel)],
                            dtype=torch.int32,
                            device="cpu",
                        )
                        torch.distributed.all_reduce(
                            cflag, group=self._worker_cpu_group
                        )
                        cancelled = int(cflag[0].item()) > 0
                    else:
                        cancelled = local_cancel
                    if cancelled or self._stop_requested:
                        if not self._stop_requested:
                            consumed = CpuGpuEvent(use_cuda=self._use_cuda)
                            pending = PendingLayerCommit(
                                layer_id=-1,
                                copy_plan=[],
                                new_meta=job.new_meta,
                                consumed_event=consumed,
                                is_first=(idx == 0),
                                is_last=True,
                                all_layer_ids=job.layer_ids,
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
                        is_first=(idx == 0),
                        is_last=(idx == total - 1),
                        all_layer_ids=job.layer_ids,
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

    def _all_ranks_ready(self, main_cpu_group: Any) -> bool:
        has_err = int(self._error is not None)
        with self._lock:
            not_ready = int(len(self._pending_queue) == 0)
        if main_cpu_group is not None:
            flags = torch.tensor([has_err, not_ready], dtype=torch.int32, device="cpu")
            torch.distributed.all_reduce(flags, group=main_cpu_group)
            num_err, num_not_ready = int(flags[0].item()), int(flags[1].item())
        else:
            num_err, num_not_ready = has_err, not_ready
        if num_err:
            with self._lock:
                if self._error is None:
                    self._error = RuntimeError(
                        "AsyncEplbWorker failed on a peer EP rank"
                    )
                self._in_progress = False
            raise RuntimeError(
                "AsyncEplbWorker failed on at least one EP rank"
            ) from self._error
        return num_not_ready == 0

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
        for pending in queued:
            pending.consumed_event.record()
        for ev in slot_events:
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
