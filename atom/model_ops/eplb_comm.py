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
  - ``symm_mem``: automatic MoRI symmetric-memory selector — prefers
    ``mori_cco`` on a single node (lowest latency, 1x layer buffer, zero send
    staging), falling back to ``mori_io_fabric`` then ``mori_io_rdma``; across
    nodes tries ``mori_io_fabric`` (Helios UALoE scale-up fabric) then
    ``mori_io_rdma`` (IB/RoCE).
  - ``mori_cco``: MoRI CCO symmetric window (``alloc_mem`` +
    ``register_window`` + ``DevCommHandle`` flat LSA VA) direct peer GPU
    pointer P2P ``copy_(non_blocking=True)`` (intra-node).
  - ``mori_io_fabric``: MoRIIO ``BackendType.FABRIC`` over
    ``mori.io.fabric_alloc`` VMM buffers (intra-node XGMI & cross-node Helios
    UALoE scale-up fabric). Sender-push via ``session.batch_write``.
  - ``mori_io_rdma``: MoRIIO ``BackendType.RDMA`` zero-copy receiver-initiated
    ``session.batch_read`` directly from peers' registered live expert weights
    into the local staging buffer (IB/RoCE across nodes).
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

    Allocates one fabric-exportable VMM buffer of ``2 * layer_bytes`` per rank
    via ``mori.io.fabric_alloc``:
      - Half 0 (``[0, layer_bytes)``): receive buffer (``owned_expert_buffer``),
        written by remote peers via ``session.batch_write`` and consumed by
        ``move_from_buffer`` on the main stream.
      - Half 1 (``[layer_bytes, 2 * layer_bytes)``): local send staging so live
        PyTorch model weights never need to be allocated inside fabric memory.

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
    ) -> None:
        if not template_layer:
            raise ValueError("MoriIoFabricEplbCommunicator requires non-empty layer")
        if int(num_buffers) < 1:
            raise ValueError(f"num_buffers must be >= 1, got {num_buffers}")

        if mori_io_module is None:
            import mori.io as mori_io_module  # type: ignore[import-not-found]

        self._mori_io = mori_io_module
        self._cpu_group = cpu_group
        self._rank = int(rank)
        self._world_size = int(world_size)
        self._num_buffers = int(num_buffers)
        self._active_slot = 0
        self._stream: torch.cuda.Stream | None = None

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

        # Allocate one contiguous fabric-exportable buffer:
        #   [recv_0 | ... | recv_{N-1} | send_staging]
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

        # Build MoRIIO IOEngine with BackendType.FABRIC only.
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

        # Register the single fabric allocation once.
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

        # Exchange engine & buffer descriptors over CPU Gloo group.
        local_meta = (self._engine.get_engine_desc().pack(), local_desc_packed)
        gathered: list[Any] = [None] * self._world_size
        torch.distributed.all_gather_object(gathered, local_meta, group=self._cpu_group)

        self._sessions: dict[int, Any] = {}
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
            ptr = self._mori_io.fabric_alloc(nbytes, device_id)
            if not ptr:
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

        # 1. Stage each unique outgoing local expert row into fabric Half 1.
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
        #    recv_buffer (Half 0) has been drained by the previous commit_layer.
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
        if self._owner is not None:
            self._owner.release()


# ---------------------------------------------------------------------------
# Backend 2: MoRIIO RDMA (``mori_io_rdma``, receiver-initiated zero-copy READ)
# ---------------------------------------------------------------------------


class MoriIoRdmaEplbCommunicator(EplbCommunicator):
    """Zero-copy receiver-initiated RDMA READ EPLB over MoRIIO ``BackendType.RDMA``.

    Mirrors vLLM's ``NixlEplbCommunicator``:
      - Registers all layers' live expert weight tensors and the single-layer
        receive buffer directly with ``IOEngine.register_memory`` (no extra
        send staging copy).
      - On ``execute()``, receivers issue ``session.batch_read`` directly from
        senders' live expert weights into local ``recv_buffer``.
      - A post-read Gloo CPU barrier guarantees no rank overwrites its live
        weights in ``commit_layer`` while a peer is still RDMA-reading them.
    """

    def __init__(
        self,
        *,
        cpu_group: Any,
        rank: int,
        world_size: int,
        expert_weights_of_layer: dict[int, list[torch.Tensor]],
        recv_buffer: Sequence[torch.Tensor] | None = None,
        recv_buffers: Sequence[Sequence[torch.Tensor]] | None = None,
        qp_per_transfer: int = 4,
        num_worker_threads: int = 4,
        local_ip: str | None = None,
        mori_io_module: Any = None,
    ) -> None:
        if not expert_weights_of_layer:
            raise ValueError("MoriIoRdmaEplbCommunicator requires non-empty weights")
        if recv_buffers is not None:
            buf_slots = [list(b) for b in recv_buffers]
        elif recv_buffer is not None:
            buf_slots = [list(recv_buffer)]
        else:
            raise ValueError(
                "MoriIoRdmaEplbCommunicator requires non-empty recv_buffer(s)"
            )
        if not buf_slots or not buf_slots[0]:
            raise ValueError(
                "MoriIoRdmaEplbCommunicator requires non-empty recv_buffer(s)"
            )

        if mori_io_module is None:
            import mori.io as mori_io_module  # type: ignore[import-not-found]

        self._mori_io = mori_io_module
        self._cpu_group = cpu_group
        self._rank = int(rank)
        self._world_size = int(world_size)
        self._stream: torch.cuda.Stream | None = None
        self._recv_buffers = buf_slots
        self._recv_buffer = self._recv_buffers[0]
        self._num_buffers = len(self._recv_buffers)
        self._active_slot = 0
        self._num_local_experts = int(self._recv_buffer[0].shape[0])

        device = self._recv_buffer[0].device
        self._device_id = (
            int(device.index)
            if device.index is not None
            else (torch.cuda.current_device() if device.type == "cuda" else 0)
        )

        ip = local_ip or _get_local_ip()
        engine_key = f"atom-eplb-rdma:{ip}:r{self._rank}:{uuid.uuid4().hex[:8]}"
        self._engine = self._mori_io.IOEngine(
            engine_key,
            self._mori_io.IOEngineConfig(host=str(ip), port=0),
        )
        rdma_cfg = self._mori_io.RdmaBackendConfig(
            int(qp_per_transfer),
            -1,
            int(num_worker_threads),
            self._mori_io.PollCqMode.POLLING,
            False,
        )
        self._engine.create_backend(self._mori_io.BackendType.RDMA, rdma_cfg)

        # Register local receive buffer tensors for each ring-buffer slot.
        self._local_recv_descs_by_slot: list[list[Any]] = []
        self._tensor_row_bytes: list[int] = []
        for s_idx, slot_buf in enumerate(self._recv_buffers):
            slot_descs: list[Any] = []
            for t in slot_buf:
                if not t.is_contiguous():
                    raise RuntimeError(
                        "MoriIoRdmaEplb recv_buffer tensor must be contiguous"
                    )
                desc = self._engine.register_memory(
                    t.data_ptr(),
                    t.nbytes,
                    self._device_id,
                    self._mori_io.MemoryLocationType.GPU,
                )
                if desc is None:
                    raise RuntimeError(
                        "MoRIIO RDMA register_memory(recv_buffer) returned None"
                    )
                slot_descs.append(desc)
                if s_idx == 0:
                    self._tensor_row_bytes.append(t.nbytes // self._num_local_experts)
            self._local_recv_descs_by_slot.append(slot_descs)
        self._local_recv_descs = self._local_recv_descs_by_slot[0]

        # Register all layers' live expert weight tensors.
        self._local_weight_descs: dict[tuple[int, int], Any] = {}
        local_weight_meta: dict[tuple[int, int], tuple[bytes, int]] = {}
        for layer_id in sorted(expert_weights_of_layer):
            for t_idx, w in enumerate(expert_weights_of_layer[layer_id]):
                if not w.is_contiguous():
                    raise RuntimeError(
                        f"MoriIoRdmaEplb weight (layer={layer_id}, t={t_idx}) must be contiguous"
                    )
                desc = self._engine.register_memory(
                    w.data_ptr(),
                    w.nbytes,
                    self._device_id,
                    self._mori_io.MemoryLocationType.GPU,
                )
                if desc is None:
                    raise RuntimeError(
                        f"MoRIIO RDMA register_memory(layer={layer_id}, t={t_idx}) returned None"
                    )
                self._local_weight_descs[(layer_id, t_idx)] = desc
                local_weight_meta[(layer_id, t_idx)] = (
                    desc.pack(),
                    w.nbytes // self._num_local_experts,
                )

        # Exchange engine & per-(layer, tensor) weight descriptors via CPU Gloo.
        local_payload = (self._engine.get_engine_desc().pack(), local_weight_meta)
        gathered: list[Any] = [None] * self._world_size
        torch.distributed.all_gather_object(
            gathered, local_payload, group=self._cpu_group
        )

        self._remote_weight_descs: dict[int, dict[tuple[int, int], tuple[Any, int]]] = (
            {}
        )
        for peer in range(self._world_size):
            if peer == self._rank:
                continue
            peer_engine_packed, peer_meta = gathered[peer]
            self._engine.register_remote_engine(
                self._mori_io.EngineDesc.unpack(peer_engine_packed)
            )
            unpacked: dict[tuple[int, int], tuple[Any, int]] = {}
            for key, (packed_desc, stride) in peer_meta.items():
                unpacked[key] = (
                    self._mori_io.MemoryDesc.unpack(packed_desc),
                    int(stride),
                )
            self._remote_weight_descs[peer] = unpacked

        # Lazily cached sessions keyed by (slot, src_rank, layer_id, t_idx).
        self._sessions: dict[tuple[int, int, int, int], Any] = {}
        self._layer_id: int | None = None
        self._src_slots_by_rank: Sequence[dict[int, int]] = []
        # (src_rank, logical_expert_id, dst_slot)
        self._recvs: list[tuple[int, int, int]] = []
        logger.info(
            "Initialized EPLB communicator: MoriIoRdmaEplbCommunicator "
            "(rank=%d/%d, layers=%d, tensors_per_layer=%d, slots=%d)",
            self._rank,
            self._world_size,
            len(expert_weights_of_layer),
            len(self._recv_buffer),
            self._num_buffers,
        )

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
        self._layer_id = int(layer_id)
        if src_slots_by_rank is not None:
            self._src_slots_by_rank = src_slots_by_rank
        else:
            n = self._num_local_experts
            table: list[dict[int, int]] = []
            for r in range(self._world_size):
                base = r * n
                slots: dict[int, int] = {}
                for local_slot in range(n):
                    eid = int(old_p2l_layer[base + local_slot])
                    if eid >= 0:
                        slots.setdefault(eid, local_slot)
                table.append(slots)
            self._src_slots_by_rank = table

    def add_send(
        self,
        tensors: list[torch.Tensor],
        dst_rank: int,
        logical_expert_id: int,
        src_slot: int,
    ) -> None:
        # No-op: RDMA READ is receiver-initiated from registered live weights.
        pass

    def add_recv(
        self,
        tensors: list[torch.Tensor],
        src_rank: int,
        logical_expert_id: int,
        dst_slot: int,
    ) -> None:
        self._recvs.append((int(src_rank), int(logical_expert_id), int(dst_slot)))

    def _get_session(self, slot: int, src_rank: int, layer_id: int, t_idx: int) -> Any:
        key = (slot, src_rank, layer_id, t_idx)
        sess = self._sessions.get(key)
        if sess is None:
            remote_desc, _ = self._remote_weight_descs[src_rank][(layer_id, t_idx)]
            sess = self._engine.create_session(
                self._local_recv_descs_by_slot[slot][t_idx], remote_desc
            )
            if sess is None:
                raise RuntimeError(
                    f"MoRIIO RDMA create_session failed: rank {self._rank} <- "
                    f"{src_rank} (slot={slot}, layer={layer_id}, t={t_idx})"
                )
            self._sessions[key] = sess
        return sess

    def execute(self) -> None:
        recvs = self._recvs
        self._recvs = []
        layer_id = self._layer_id

        # Ensure any previous stream work reading out of recv_buffer is done
        # before RDMA DMA writes into it.
        _sync_stream(self._stream)

        statuses: list[tuple[int, int, Any]] = []
        if recvs:
            assert layer_id is not None, "set_transfer_context must precede execute"
            # Batch reads per (src_rank, t_idx).
            grouped: dict[tuple[int, int], tuple[list[int], list[int], list[int]]] = {}
            for src_rank, eid, dst_slot in recvs:
                src_slot = self._src_slots_by_rank[src_rank][eid]
                for t_idx, row_bytes in enumerate(self._tensor_row_bytes):
                    _, remote_stride = self._remote_weight_descs[src_rank][
                        (layer_id, t_idx)
                    ]
                    if remote_stride != row_bytes:
                        raise RuntimeError(
                            f"MoRIIO RDMA stride mismatch for (layer={layer_id}, "
                            f"t={t_idx}): local={row_bytes}, remote={remote_stride}"
                        )
                    l_offs, r_offs, sizes = grouped.setdefault(
                        (src_rank, t_idx), ([], [], [])
                    )
                    l_offs.append(dst_slot * row_bytes)
                    r_offs.append(src_slot * remote_stride)
                    sizes.append(row_bytes)

            slot = self._active_slot
            for (src_rank, t_idx), (l_offs, r_offs, sizes) in grouped.items():
                sess = self._get_session(slot, src_rank, layer_id, t_idx)
                uid = self._engine.allocate_transfer_uid()
                status = sess.batch_read(l_offs, r_offs, sizes, uid)
                statuses.append((src_rank, t_idx, status))

        for src_rank, t_idx, status in statuses:
            status.Wait()
            if not status.Succeeded():
                raise RuntimeError(
                    f"MoRIIO RDMA EPLB batch_read rank {self._rank} <- "
                    f"{src_rank} (t={t_idx}) failed: "
                    f"code={status.Code()} msg={status.Message()}"
                )

        # Correctness fence: no sender may overwrite its live expert weights
        # until every receiver's RDMA READ of this layer has retired.
        _cpu_barrier(self._cpu_group)

    def close(self) -> None:
        self._sessions.clear()


# ---------------------------------------------------------------------------
# Backend 3: MoRI CCO Symmetric Window (``mori_cco``, intra-node direct P2P)
# ---------------------------------------------------------------------------


def _resolve_cco_lsa_ptrs(
    cco_comm: Any,
    window: Any,
    local_ptr: int,
    world_size: int,
    device: torch.device,
) -> tuple[list[int], Any]:
    """Resolve every peer rank's direct P2P base pointer for a MoRI CCO window.

    Returns ``(peer_ptrs, dev_comm_handle)`` where ``dev_comm_handle`` (if
    created) must stay alive for the lifetime of the communicator.

    Resolution order:
      1. ``window.lsa_ptr(rank, 0)`` if exposed directly by the wheel.
      2. ``cco_comm.create_dev_comm()`` flat LSA VA geometry
         (``flat_base + rank * per_rank_size + local_offset``), the standard
         host-side API in ``mori.cco.Communicator``.
      3. 1-wave FlyDSL fallback querying ``mori.cco.device.flydsl.Window``.
    """
    if hasattr(window, "lsa_ptr"):
        return [int(window.lsa_ptr(r, 0)) for r in range(world_size)], None

    if hasattr(cco_comm, "create_dev_comm"):
        dev_comm = cco_comm.create_dev_comm()
        flat_base = int(dev_comm.flat_base)
        per_rank_size = int(dev_comm.per_rank_size)
        lsa_rank = int(dev_comm.lsa_rank)
        lsa_size = int(dev_comm.lsa_size)
        if lsa_size < world_size:
            raise RuntimeError(
                f"mori.cco lsa_size={lsa_size} < world_size={world_size}; "
                "all EP ranks must share one intra-node LSA P2P domain"
            )
        local_off = int(local_ptr) - (flat_base + lsa_rank * per_rank_size)
        peer_ptrs = [
            flat_base + r * per_rank_size + local_off for r in range(world_size)
        ]
        return peer_ptrs, dev_comm

    import flydsl.compiler as flyc
    import flydsl.expr as fx
    import mori.cco.device.flydsl as cco_dev  # type: ignore[import-not-found]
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


class MoriCcoSymmMemEplbCommunicator(EplbCommunicator):
    """Direct peer-pointer symmetric-memory EPLB over ``mori.cco`` (intra-node).

    1:1 port of vLLM's ``SymmMemEplbCommunicator``:
      - Allocates one symmetric receive buffer via ``cco_comm.alloc_mem`` +
        ``cco_comm.register_window`` and maps every peer's direct P2P LSA
        address into typed ``_peer_buffers[dst_rank]`` tensor views.
      - Senders copy directly from live PyTorch weights into the peer's
        receive buffer row via ``peer[dst_slot].copy_(src, non_blocking=True)``
        on the hardware copy engine (zero send staging copy, zero RCCL, zero
        SM/CU contention).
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

        # Verify all EP ranks are on the same node (CCO LSA is intra-node P2P).
        hosts: list[Any] = [None] * self._world_size
        torch.distributed.all_gather_object(
            hosts, socket.gethostname(), group=self._cpu_group
        )
        if len(set(hosts)) != 1:
            raise ValueError(
                "mori_cco EPLB requires all EP ranks on one node (LSA P2P), "
                f"got hosts={sorted(set(hosts))}; use 'mori_io_fabric' "
                "('symm_mem') or 'mori_io_rdma' across nodes."
            )

        self._offsets, self._layer_bytes = _compute_layer_slab_layout(template_layer)
        self._total_bytes = self._num_buffers * self._layer_bytes
        self._alloc_bytes = _round_up(self._total_bytes, _CCO_ALLOC_GRANULARITY)

        if cco_comm is None:
            if mori_cco_module is None:
                import mori.cco as mori_cco_module  # type: ignore[import-not-found]
            comm_cls = mori_cco_module.Communicator
            local_uid = comm_cls.get_unique_id() if self._rank == 0 else None
            uids: list[Any] = [None] * self._world_size
            torch.distributed.all_gather_object(uids, local_uid, group=self._cpu_group)
            uid = uids[0]
            cco_comm = comm_cls.init(
                self._world_size,
                self._rank,
                uid,
                per_rank_vmm=self._alloc_bytes,
            )
            cco_comm.barrier()
            self._owns_comm = True
        else:
            self._owns_comm = False
        self._cco_comm = cco_comm

        # Collective symmetric buffer allocation + window registration.
        self._local_raw = self._cco_comm.alloc_mem(self._alloc_bytes)
        local_ptr = (
            int(self._local_raw.ptr)
            if hasattr(self._local_raw, "ptr")
            else int(self._local_raw.data_ptr())
        )
        local_size = int(getattr(self._local_raw, "size", self._alloc_bytes))
        self._window = self._cco_comm.register_window(local_ptr, local_size)
        self._dev_comm: Any = None

        # Resolve peer LSA pointers (or direct peer tensors in unit tests).
        self._peer_owners: list[_ExternalPtrOwner] = []
        peer_flats: list[torch.Tensor] = []
        if hasattr(self._window, "get_peer_tensor"):
            # Test / high-level hook returning a uint8 tensor directly.
            for r in range(self._world_size):
                peer_flats.append(self._window.get_peer_tensor(r))
        else:
            peer_ptrs, self._dev_comm = _resolve_cco_lsa_ptrs(
                self._cco_comm,
                self._window,
                local_ptr,
                self._world_size,
                device,
            )
            for r, ptr in enumerate(peer_ptrs):
                if not ptr:
                    raise RuntimeError(
                        f"mori.cco peer LSA pointer for rank {r} is NULL "
                        f"on rank {self._rank}"
                    )
                owner = _ExternalPtrOwner(ptr, self._total_bytes, free_fn=None)
                self._peer_owners.append(owner)
                peer_flats.append(torch.as_tensor(owner, device=device))

        # Slice N independent ring-buffer slots out of the single CCO window.
        self._peer_buffers_by_slot: list[list[list[torch.Tensor]]] = [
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
            self._peer_buffers_by_slot[s][self._rank] for s in range(self._num_buffers)
        ]
        self._recv_buffer = self._recv_buffers[0]
        self._recv_rows_by_rank: Sequence[dict[int, int]] = []
        # (src_tensors, dst_rank, dst_slot)
        self._sends: list[tuple[list[torch.Tensor], int, int]] = []
        logger.info(
            "Initialized EPLB communicator: MoriCcoSymmMemEplbCommunicator "
            "(rank=%d/%d, layer=%.1f MiB, slots=%d, vmm=%.1f MiB)",
            self._rank,
            self._world_size,
            self._layer_bytes / (1 << 20),
            self._num_buffers,
            self._alloc_bytes / (1 << 20),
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
        peer_buffers = self._peer_buffers_by_slot[self._active_slot]
        with _stream_ctx(self._stream):
            # 1. Every peer's active receive buffer slot is free to overwrite.
            with torch.profiler.record_function("eplb.cco.pre_barrier"):
                _sync_stream(self._stream)
                _cpu_barrier(self._cpu_group)
            # 2. Direct P2P copy via copy engine (dtype-agnostic uint8 view).
            with torch.profiler.record_function("eplb.cco.p2p_copy"):
                for src_tensors, dst_rank, dst_slot in sends:
                    for src_t, peer_t in zip(src_tensors, peer_buffers[dst_rank]):
                        _as_flat_u8(peer_t[dst_slot]).copy_(
                            _as_flat_u8(src_t), non_blocking=True
                        )
            # 3. Every push has landed in its receiver's buffer.
            with torch.profiler.record_function("eplb.cco.post_barrier"):
                _sync_stream(self._stream)
                _cpu_barrier(self._cpu_group)

    def close(self) -> None:
        self._peer_buffers_by_slot.clear()
        self._peer_buffers.clear()
        self._peer_owners.clear()
        if self._owns_comm and self._cco_comm is not None:
            comm = self._cco_comm
            self._cco_comm = None
            self._dev_comm = None
            self._window = None
            self._local_raw = None
            with contextlib.suppress(Exception):
                comm.destroy()
        else:
            for attr in ("_dev_comm", "_window", "_local_raw"):
                res = getattr(self, attr, None)
                setattr(self, attr, None)
                if res is not None and hasattr(res, "close"):
                    with contextlib.suppress(Exception):
                        res.close()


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
    recv_buffer: Sequence[torch.Tensor] | None = None,
    recv_buffers: Sequence[Sequence[torch.Tensor]] | None = None,
    recv_buffer_factory: Callable[[], list[torch.Tensor]] | None = None,
    recv_buffers_factory: Callable[[], list[list[torch.Tensor]]] | None = None,
    cco_comm: Any = None,
    mori_io_module: Any = None,
    mori_cco_module: Any = None,
) -> EplbCommunicator:
    """Auto-select the fastest available MoRI symmetric-memory backend in
    lockstep across all EP ranks:
      - Single node: ``mori_cco`` -> ``mori_io_fabric`` -> ``mori_io_rdma``
      - Multi-node:  ``mori_io_fabric`` -> ``mori_io_rdma``
    """
    hosts: list[Any] = [None] * int(world_size)
    torch.distributed.all_gather_object(hosts, socket.gethostname(), group=cpu_group)
    is_single_node = len(set(hosts)) == 1
    candidates = (
        ("mori_cco", "mori_io_fabric", "mori_io_rdma")
        if is_single_node
        else ("mori_io_fabric", "mori_io_rdma")
    )

    first_layer = expert_weights_of_layer[min(expert_weights_of_layer)]
    errors: list[str] = []
    for cand in candidates:
        comm: EplbCommunicator | None = None
        local_exc: BaseException | None = None
        try:
            if cand == "mori_cco":
                comm = MoriCcoSymmMemEplbCommunicator(
                    cpu_group=cpu_group,
                    rank=rank,
                    world_size=world_size,
                    template_layer=first_layer,
                    num_buffers=num_buffers,
                    cco_comm=cco_comm,
                    mori_cco_module=mori_cco_module,
                )
            elif cand == "mori_io_fabric":
                comm = MoriIoFabricEplbCommunicator(
                    cpu_group=cpu_group,
                    rank=rank,
                    world_size=world_size,
                    template_layer=first_layer,
                    num_buffers=num_buffers,
                    mori_io_module=mori_io_module,
                )
            elif cand == "mori_io_rdma":
                rbs = recv_buffers
                if rbs is None and recv_buffers_factory is not None:
                    rbs = recv_buffers_factory()
                rb = recv_buffer
                if rbs is None and rb is None and recv_buffer_factory is not None:
                    rb = recv_buffer_factory()
                if rbs is None and rb is None:
                    raise ValueError("mori_io_rdma requires pre-allocated recv_buffer")
                comm = MoriIoRdmaEplbCommunicator(
                    cpu_group=cpu_group,
                    rank=rank,
                    world_size=world_size,
                    expert_weights_of_layer=expert_weights_of_layer,
                    recv_buffer=rb,
                    recv_buffers=rbs,
                    mori_io_module=mori_io_module,
                )
        except Exception as exc:  # noqa: BLE001 - intentional backend probe fallback
            local_exc = exc

        if _probe_all_ranks_ok(cpu_group, local_exc is None and comm is not None):
            assert comm is not None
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

        if comm is not None:
            with contextlib.suppress(Exception):
                comm.close()
        reason = (
            f"{type(local_exc).__name__}: {local_exc}"
            if local_exc is not None
            else "failed on peer rank"
        )
        errors.append(f"{cand}: {reason}")
        logger.warning(
            "EPLB communicator='symm_mem' probe %s unavailable (%s); trying next fallback",
            cand,
            reason,
        )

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
    recv_buffer: Sequence[torch.Tensor] | None = None,
    recv_buffers: Sequence[Sequence[torch.Tensor]] | None = None,
    recv_buffer_factory: Callable[[], list[torch.Tensor]] | None = None,
    recv_buffers_factory: Callable[[], list[list[torch.Tensor]]] | None = None,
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
            recv_buffer=recv_buffer,
            recv_buffers=recv_buffers,
            recv_buffer_factory=recv_buffer_factory,
            recv_buffers_factory=recv_buffers_factory,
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
        rbs = recv_buffers
        if rbs is None and recv_buffers_factory is not None:
            rbs = recv_buffers_factory()
        rb = recv_buffer
        if rbs is None and rb is None and recv_buffer_factory is not None:
            rb = recv_buffer_factory()
        if rbs is None and rb is None:
            raise ValueError("mori_io_rdma requires pre-allocated recv_buffer")
        return MoriIoRdmaEplbCommunicator(
            cpu_group=cpu_group,
            rank=rank,
            world_size=world_size,
            expert_weights_of_layer=expert_weights_of_layer,
            recv_buffer=rb,
            recv_buffers=rbs,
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


@dataclass
class _AsyncRebalanceJob:
    layer_ids: list[int]
    old_meta: Any
    new_meta: Any
    transfer_fn: Callable[
        [int, Any, Any, torch.cuda.Stream | None], list[tuple[int, int]]
    ]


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
    ) -> None:
        self._device = device
        self._use_cuda = device.type == "cuda" and torch.cuda.is_available()
        self._communicator = communicator
        self._num_buffers = max(1, int(communicator.num_recv_buffers))

        self._lock = threading.Lock()
        self._job_ready = threading.Event()
        self._stop_requested = False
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

    def submit(
        self,
        *,
        layer_ids: list[int],
        old_meta: Any,
        new_meta: Any,
        transfer_fn: Callable[
            [int, Any, Any, torch.cuda.Stream | None], list[tuple[int, int]]
        ],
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
            )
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
                total = len(job.layer_ids)
                for idx, layer_id in enumerate(job.layer_ids):
                    if self._stop_requested:
                        return
                    slot = idx % self._num_buffers
                    prev_consumed = self._slot_consumed[slot]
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
                        self._slot_consumed[slot] = None
                    if self._stop_requested:
                        return
                    self._communicator.set_buffer_slot(slot)
                    with torch.profiler.record_function(
                        f"eplb.bg.transfer_layer_{layer_id}"
                    ):
                        copy_plan = job.transfer_fn(
                            layer_id, job.old_meta, job.new_meta, bg_stream
                        )
                        _sync_stream(bg_stream)
                    consumed = CpuGpuEvent(use_cuda=self._use_cuda)
                    self._slot_consumed[slot] = consumed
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
                        self._pending_queue.append(pending)
            except BaseException as exc:
                self._error = exc
                self._in_progress = False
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
            commit_fn(pending)
            pending.consumed_event.record()
            if pending.is_last:
                with self._lock:
                    self._in_progress = False
        return True

    def drain(
        self,
        main_cpu_group: Any,
        commit_fn: Callable[[PendingLayerCommit], None] | None = None,
        poll_interval_s: float = 0.0005,
    ) -> int:
        """Block until the active async rebalance finishes every layer."""
        committed = 0
        while self._in_progress or self._error is not None:
            if self.try_consume_ready(
                main_cpu_group,
                commit_fn if commit_fn is not None else (lambda _p: None),
            ):
                committed += 1
            else:
                time.sleep(poll_interval_s)
        return committed

    def close(self) -> None:
        self._stop_requested = True
        with self._lock:
            queued = list(self._pending_queue)
            self._pending_queue.clear()
        for pending in queued:
            pending.consumed_event.record()
        for ev in self._slot_consumed:
            if ev is not None:
                ev.record()
        self._job_ready.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
