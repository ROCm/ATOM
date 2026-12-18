# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Symmetric-memory and RDMA EPLB communicators backed by MoRIIO / MoRI CCO,
plus the background async transfer worker.

Design notes (adapted for ROCm / MI355X / MI455X):

- **No RCCL in migration**: None of the MoRI backends touch RCCL or create an
  extra RCCL process group, avoiding HIP-graph HW-queue stalls and forward
  collective contention.
- **CPU barriers only**: All cross-rank fences run on a dedicated Gloo CPU
  process group (after synchronizing the worker's own stream). Never use GPU
  spin barriers, which can deadlock cooperative MegaMoE kernels.
- **Two isolated CPU groups in async mode**: Startup probing/setup, load
  reduction, and main-thread lockstep commit consensus run on
  ``main_cpu_group`` (standard/multinode timeout); the background worker's
  runtime transfer barriers run on ``worker_cpu_group`` (bounded timeout) so
  the two threads never interleave Gloo collectives on the same communicator.

Supported backends:
  - ``symm_mem``: automatic MoRI symmetric-memory selector — tries
    ``mori_cco`` first (lowest latency, zero send staging; 1x/2x layer buffer
    plus 256 MiB VMM headroom in sync/async modes; works both intra-node and
    across nodes inside one unified LSA / Helios UALoE fabric domain), falling
    back cleanly when ``lsa_size < world_size`` to ``mori_io_fabric`` (Helios
    UALoE scale-up fabric) then ``mori_io_rdma`` (IB/RoCE).
  - ``mori_cco``: MoRI CCO symmetric window (``alloc_mem`` +
    ``register_window`` + ``DevCommHandle`` flat LSA VA) direct peer GPU
    pointer P2P copy via a batched persistent Triton kernel (intra-node XGMI
    or unified scale-up fabric where ``lsa_size >= world_size``, avoiding HIP
    memcpy on peer CCO windows).
  - ``mori_io_fabric``: MoRIIO ``BackendType.FABRIC`` over
    ``mori.io.fabric_alloc`` VMM buffers (intra-node XGMI & cross-node Helios
    UALoE scale-up fabric). Sender-push via ``session.batch_write`` over a
    ``(num_buffers + 1) * layer_bytes`` slab.
  - ``mori_io_rdma``: MoRIIO ``BackendType.RDMA`` sender-push via
    ``session.batch_write`` over a single pre-registered staging slab
    (``(num_buffers + 1) * layer_bytes``, allocated once at startup before KV
    cache sizing, avoiding per-layer live-weight NIC pinning and mid-serving
    KFD pinned-memory accounting issues).
"""

from __future__ import annotations

import contextlib
import ctypes
import functools
import logging
import os
import threading
import time
import uuid
import warnings
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import msgspec
import torch

from atom.distributed.group_agreement import group_agree, group_max, group_max_each
from atom.utils.network import get_ip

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
# Maximum single RDMA Memory Region size (1 GiB). Pensando AINIC / ionic
# enforces an ~2 GiB ibv_reg_mr single-MR limit (matching moriio_engine.py);
# chunking slabs into <= 1 GiB MRs supports arbitrary layer sizes and EP counts
# (e.g. DeepSeek EP4/EP8 async slabs of 2.5–5.0 GiB).
_RDMA_MAX_MR_BYTES = 1 << 30
# MemoryDesc msgpack field indices (mori/io/common.hpp MSGPACK_DEFINE).
# mori.io.MemoryDesc does not currently expose Python getters for these fields.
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


def _mapped_libraries(prefix: str) -> list[str]:
    paths: list[str] = []
    try:
        with open("/proc/self/maps", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) < 6:
                    continue
                path = parts[5]
                if os.path.basename(path).startswith(prefix) and path not in paths:
                    paths.append(path)
    except OSError:
        pass
    return paths


@functools.cache
def _hip_get_last_error() -> Any | None:
    """Resolve ``hipGetLastError`` from the HIP runtime PyTorch already loaded
    (a ROCm wheel bundles ``torch/lib/libamdhip64.so.*``), or None."""
    if not torch.version.hip:
        return None
    candidates = _mapped_libraries("libamdhip64.so")
    torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    with contextlib.suppress(OSError):
        candidates += sorted(
            os.path.join(torch_lib, name)
            for name in os.listdir(torch_lib)
            if name.startswith("libamdhip64.so")
        )
    candidates.append("libamdhip64.so")
    for path in candidates:
        try:
            hip = ctypes.CDLL(path)
            return hip.hipGetLastError
        except (OSError, AttributeError):
            continue
    return None


def _clear_hip_last_error() -> None:
    """Drain any sticky HIP error left behind by a failed native C++ call.

    ``mori.io.fabric_alloc`` on non-fabric GPUs (e.g. MI355X / ``gfx950``)
    and failed ``ccoDevCommCreate`` calls leave a sticky HIP error on the
    calling thread; draining ``hipGetLastError()`` prevents that stale error
    from crashing the next PyTorch HIP call during ``mori_io_rdma`` fallback.
    """
    fn = _hip_get_last_error()
    if fn is not None:
        fn()


# Concrete exception types caught around collective pre/post-barrier transfers
# so single-rank failures always reach lockstep group_max error consensus.
_TRANSFER_ERRORS = (RuntimeError, OSError, ValueError, KeyError, IndexError, TypeError)


def _raw_msgpack_bytes(raw: msgspec.Raw) -> bytes:
    """Extract payload bytes from a msgpack bin, str, or integer-array item
    (handles non-UTF-8 C ``char[N]`` buffers encoded as msgpack str)."""
    buf = memoryview(raw)
    if not buf:
        return b""
    tag = buf[0]
    if 0xA0 <= tag <= 0xBF:  # fixstr
        return bytes(buf[1:])
    if tag in (0xC4, 0xD9):  # bin8 / str8
        return bytes(buf[2:])
    if tag in (0xC5, 0xDA):  # bin16 / str16
        return bytes(buf[3:])
    if tag in (0xC6, 0xDB):  # bin32 / str32
        return bytes(buf[5:])
    decoded = msgspec.msgpack.decode(raw)
    return bytes(x & 0xFF for x in decoded) if isinstance(decoded, list) else b""


def _desc_fabric_info(packed_desc: bytes) -> tuple[bool, int]:
    """Return ``(has_fabric_handle, vpod_id)`` from a packed MoRIIO MemoryDesc."""
    fields = msgspec.msgpack.decode(packed_desc, type=list[msgspec.Raw])
    if len(fields) <= _DESC_VPOD_ID:
        raise RuntimeError(
            f"Unexpected MoRIIO MemoryDesc field count {len(fields)} "
            f"(need > {_DESC_VPOD_ID})"
        )
    handle = _raw_msgpack_bytes(fields[_DESC_FABRIC_HANDLE])
    vpod_id = msgspec.msgpack.decode(fields[_DESC_VPOD_ID], type=int)
    return bool(handle) and any(handle), int(vpod_id)


def _sync_stream(stream: torch.cuda.Stream | None) -> None:
    if stream is not None:
        stream.synchronize()
    elif torch.cuda.is_available():
        torch.cuda.current_stream().synchronize()


def _cpu_barrier(cpu_group: Any) -> None:
    """Host-only collective barrier over a Gloo CPU process group."""
    if cpu_group is None:
        return
    flag = torch.zeros(1, dtype=torch.int32, device="cpu")
    torch.distributed.all_reduce(flag, group=cpu_group)


def _stream_ctx(stream: torch.cuda.Stream | None):
    if stream is not None:
        return torch.cuda.stream(stream)
    return contextlib.nullcontext()


def _validate_uniform_layers(
    template_layer: Sequence[torch.Tensor],
    expert_weights_of_layer: dict[int, list[torch.Tensor]] | None,
) -> None:
    """Verify every layer's expert weight tensors match ``template_layer``."""
    if not expert_weights_of_layer:
        return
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
            with contextlib.suppress(Exception):
                fn(self.ptr)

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
# Abstract EPLB Communicator Interface
# ---------------------------------------------------------------------------


class EplbCommunicator(ABC):
    """Abstract transport for EPLB expert weight migration."""

    _active_slot: int = 0
    _stream: torch.cuda.Stream | None = None
    _cpu_group: Any = None

    @property
    def cpu_group(self) -> Any:
        """Runtime Gloo CPU process group used for transfer barriers."""
        return self._cpu_group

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
        recv_rows_by_rank: Sequence[dict[int, int]] | None = None,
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
# Shared MoRIIO Staging-Slab Base (FABRIC and RDMA)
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
    mori_io: Any
    engine: Any
    refcount: int = 0
    registered_peers: set[bytes] = field(default_factory=set)


_SHARED_RDMA_LOCK = threading.Lock()
_SHARED_RDMA_ENGINES: dict[tuple[int, int, str, int, int], _SharedRdmaEngineHolder] = {}


class _MoriIoSlabCommunicator(EplbCommunicator):
    """Shared sender-push MoRIIO communicator over one ``(num_buffers + 1) *
    layer_bytes`` slab: ``[recv_0 | ... | recv_{N-1} | send_staging]``.

    Subclasses specialize only slab allocation, backend creation, and optional
    descriptor validation (``MoriIoFabricEplbCommunicator`` and
    ``MoriIoRdmaEplbCommunicator``).
    """

    _BACKEND_TAG: str = ""
    _MAX_MR_BYTES: int | None = None

    def __init__(
        self,
        *,
        cpu_group: Any,
        runtime_cpu_group: Any = None,
        rank: int,
        world_size: int,
        template_layer: Sequence[torch.Tensor],
        expert_weights_of_layer: dict[int, list[torch.Tensor]] | None = None,
        num_buffers: int = 1,
        local_ip: str | None = None,
        mori_io_module: Any = None,
        probe_consensus: bool = False,
        max_mr_bytes: int | None = None,
    ) -> None:
        if not template_layer:
            raise ValueError(f"{type(self).__name__} requires non-empty layer")
        if int(num_buffers) < 1:
            raise ValueError(f"num_buffers must be >= 1, got {num_buffers}")
        _validate_uniform_layers(template_layer, expert_weights_of_layer)

        self._init_cpu_group = cpu_group
        self._cpu_group = (
            runtime_cpu_group if runtime_cpu_group is not None else cpu_group
        )
        self._rank = int(rank)
        self._world_size = int(world_size)
        self._num_buffers = int(num_buffers)
        self._active_slot = 0
        self._stream: torch.cuda.Stream | None = None
        self._owner: _ExternalPtrOwner | None = None
        self._flat_u8: torch.Tensor | None = None
        self._recv_buffers: list[list[torch.Tensor]] = []
        self._send_staging: list[torch.Tensor] = []
        self._send_descs: list[Any] = []
        self._recv_descs: list[Any] = []
        self._engine: Any = None
        self._registered_peers: set[bytes] = set()
        self._sessions: dict[tuple[int, int, int], Any] = {}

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

        # Phase 1 (purely local, no collectives): import, allocate slab,
        # acquire/create IOEngine + backend, register_memory, validate local descs.
        local_exc: BaseException | None = None
        local_recv_packed: list[bytes] = []
        local_info: Any = None
        try:
            if mori_io_module is None:
                import mori.io as mori_io_module
            self._mori_io = mori_io_module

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
                desc = self._engine.register_memory(
                    base_ptr,
                    self._total_bytes,
                    self._device_id,
                    self._mori_io.MemoryLocationType.GPU,
                )
                if desc is None:
                    raise RuntimeError(
                        f"MoRIIO {self._BACKEND_TAG} register_memory returned None"
                    )
                self._send_descs = [desc]
                self._recv_descs = [desc]
            else:
                self._recv_descs = []
                for start, length in self._recv_spans:
                    desc = self._engine.register_memory(
                        base_ptr + start,
                        length,
                        self._device_id,
                        self._mori_io.MemoryLocationType.GPU,
                    )
                    if desc is None:
                        raise RuntimeError(
                            f"MoRIIO {self._BACKEND_TAG} register_memory "
                            f"(recv offset={start}, size={length}) returned None"
                        )
                    self._recv_descs.append(desc)
                self._send_descs = []
                for start, length in self._send_spans:
                    desc = self._engine.register_memory(
                        base_ptr + start,
                        length,
                        self._device_id,
                        self._mori_io.MemoryLocationType.GPU,
                    )
                    if desc is None:
                        raise RuntimeError(
                            f"MoRIIO {self._BACKEND_TAG} register_memory "
                            f"(send offset={start}, size={length}) returned None"
                        )
                    self._send_descs.append(desc)

            local_recv_packed = [d.pack() for d in self._recv_descs]
            local_info = self._validate_local_desc(local_recv_packed[0])
        except Exception as exc:
            if not probe_consensus:
                self.close()
                raise
            local_exc = exc

        if probe_consensus and not group_agree(local_exc is None, self._init_cpu_group):
            self.close()
            reason = (
                f"{type(local_exc).__name__}: {local_exc}"
                if local_exc is not None
                else "failed on peer rank"
            )
            raise _ProbeFallbackError(reason) from local_exc

        # Phase 2 (collective, entered only when every rank passed Phase 1):
        # exchange descriptors and build all peer sessions eagerly.
        assert local_recv_packed
        local_meta = (self._engine.get_engine_desc().pack(), local_recv_packed)
        gathered: list[Any] = [None] * self._world_size
        torch.distributed.all_gather_object(
            gathered, local_meta, group=self._init_cpu_group
        )

        sess_exc: BaseException | None = None
        try:
            for peer in range(self._world_size):
                if peer == self._rank:
                    continue
                peer_engine_packed, peer_descs_packed = gathered[peer]
                peer_info = self._validate_peer_desc(peer, peer_descs_packed[0])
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
                                f"MoRIIO {self._BACKEND_TAG} failed to create session "
                                f"rank {self._rank} ({local_info}) -> rank {peer} "
                                f"({peer_info}, mr={s_idx}->{r_idx})"
                            )
                        self._sessions[(peer, s_idx, r_idx)] = session
        except Exception as exc:
            if not probe_consensus:
                self.close()
                raise
            sess_exc = exc

        if probe_consensus and not group_agree(sess_exc is None, self._init_cpu_group):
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
        num_mrs = (
            1 if self._unified_mr else len(self._send_descs) + len(self._recv_descs)
        )
        logger.info(
            "Initialized EPLB communicator: %s "
            "(rank=%d/%d, layer=%.1f MiB, total_slab=%.1f MiB, slots=%d, mrs=%d, info=%s)",
            type(self).__name__,
            self._rank,
            self._world_size,
            self._layer_bytes / (1 << 20),
            self._total_bytes / (1 << 20),
            self._num_buffers,
            num_mrs,
            local_info,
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

    def _validate_local_desc(self, packed_desc: bytes) -> Any:
        return "ok"

    def _validate_peer_desc(self, peer: int, packed_desc: bytes) -> Any:
        return "ok"

    @property
    def needs_recv_rows(self) -> bool:
        return True

    @property
    def owned_expert_buffers(self) -> list[list[torch.Tensor]]:
        return self._recv_buffers

    @property
    def num_recv_buffers(self) -> int:
        return self._num_buffers

    def set_transfer_context(
        self,
        *,
        recv_rows_by_rank: Sequence[dict[int, int]] | None = None,
    ) -> None:
        assert (
            recv_rows_by_rank is not None
        ), f"{type(self).__name__} requires recv_rows_by_rank"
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
        # No-op: sender pushes into our registered recv_buffer in execute().
        pass

    def execute(self) -> None:
        sends = self._sends
        self._sends = []

        # 1. Stage each unique outgoing local expert row into the send slab.
        pre_err: BaseException | None = None
        try:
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
        except _TRANSFER_ERRORS as exc:
            pre_err = exc

        # 2. Lockstep pre-write barrier + error consensus: local send staging
        #    is visible AND every peer's active recv slot has been drained.
        if group_max(int(pre_err is not None), self._cpu_group):
            if pre_err is not None:
                raise pre_err
            raise RuntimeError(
                f"MoRIIO {self._BACKEND_TAG} EPLB staging failed on a peer rank "
                f"(rank={self._rank})"
            )

        # 3. Group writes per (dst_rank, send_mr, recv_mr) session and issue
        #    one batch_write per active session.
        recv_base = self._active_slot * self._layer_bytes
        per_session: dict[
            tuple[int, int, int], tuple[list[int], list[int], list[int]]
        ] = {}
        statuses: list[tuple[int, Any]] = []
        local_err: BaseException | None = None
        try:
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
                    else:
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

            for (dst_rank, s_idx, r_idx), (
                l_offs,
                r_offs,
                sizes,
            ) in per_session.items():
                uid = self._engine.allocate_transfer_uid()
                status = self._sessions[(dst_rank, s_idx, r_idx)].batch_write(
                    l_offs, r_offs, sizes, uid
                )
                statuses.append((dst_rank, status))
        except _TRANSFER_ERRORS as exc:
            local_err = exc

        for dst_rank, status in statuses:
            try:
                status.Wait()
                if not status.Succeeded() and local_err is None:
                    local_err = RuntimeError(
                        f"MoRIIO {self._BACKEND_TAG} EPLB batch_write rank "
                        f"{self._rank} -> {dst_rank} failed: "
                        f"code={status.Code()} msg={status.Message()}"
                    )
            except _TRANSFER_ERRORS as exc:
                if local_err is None:
                    local_err = exc

        # 4. Lockstep post-write barrier + error consensus: every incoming push
        #    has landed in recv_buffer, and a single-rank failure fails every
        #    peer immediately instead of stranding them until Gloo timeout.
        any_failed = group_max(int(local_err is not None), self._cpu_group)
        if local_err is not None:
            raise local_err
        if any_failed:
            raise RuntimeError(
                f"MoRIIO {self._BACKEND_TAG} EPLB transfer failed on a peer rank "
                f"(rank={self._rank})"
            )

    def close(self) -> None:
        self._sessions.clear()
        self._send_descs = []
        self._recv_descs = []
        self._release_engine()
        self._recv_buffers = []
        self._send_staging = []
        self._flat_u8 = None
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
        cpu_group: Any,
        runtime_cpu_group: Any = None,
        rank: int,
        world_size: int,
        template_layer: Sequence[torch.Tensor],
        expert_weights_of_layer: dict[int, list[torch.Tensor]] | None = None,
        num_buffers: int = 1,
        fabric_num_streams: int = 16,
        fabric_num_events: int = 16,
        local_ip: str | None = None,
        mori_io_module: Any = None,
        probe_consensus: bool = False,
    ) -> None:
        self._fabric_num_streams = int(fabric_num_streams)
        self._fabric_num_events = int(fabric_num_events)
        super().__init__(
            cpu_group=cpu_group,
            runtime_cpu_group=runtime_cpu_group,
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
                _clear_hip_last_error()
                raise
            if not ptr:
                _clear_hip_last_error()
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
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            self._engine.create_backend(
                self._mori_io.BackendType.FABRIC,
                self._mori_io.FabricBackendConfig(
                    self._fabric_num_streams, self._fabric_num_events
                ),
            )

    def _validate_local_desc(self, packed_desc: bytes) -> str:
        has_handle, local_vpod = _desc_fabric_info(packed_desc)
        if not has_handle:
            assert self._flat_u8 is not None
            raise RuntimeError(
                f"MoRIIO FABRIC buffer at {self._flat_u8.data_ptr():#x} "
                f"({self._total_bytes} B) has no fabric handle; device "
                f"{self._device_id} cannot export fabric memory"
            )
        return f"vpod={local_vpod}"

    def _validate_peer_desc(self, peer: int, packed_desc: bytes) -> str:
        peer_has_handle, peer_vpod = _desc_fabric_info(packed_desc)
        if not peer_has_handle:
            raise RuntimeError(
                f"MoRIIO FABRIC peer rank {peer} buffer has no fabric handle"
            )
        return f"vpod={peer_vpod}"


# ---------------------------------------------------------------------------
# Backend 2: MoRIIO RDMA (``mori_io_rdma``, pre-registered staging slab)
# ---------------------------------------------------------------------------


class MoriIoRdmaEplbCommunicator(_MoriIoSlabCommunicator):
    """Sender-push RDMA EPLB over MoRIIO ``BackendType.RDMA`` using a
    pre-registered staging slab allocated once at startup (before KV cache
    sizing).

    Design notes:
      - Registers only this ``(num_buffers + 1) * layer_bytes`` slab with the
        NIC once in ``__init__`` (avoiding per-layer live-weight NIC pinning
        and mid-serving KFD pinned-memory accounting issues). When the slab
        exceeds ``_RDMA_MAX_MR_BYTES`` (1 GiB), receive slots and send staging
        are automatically chunked into ``<= 1 GiB`` MRs to stay under Pensando
        AINIC's ``~2 GiB`` ``ibv_reg_mr`` single-MR limit (matching
        ``moriio_engine.py``).
      - Shares one refcounted RDMA ``IOEngine`` per rank across target and
        draft placements (so ``include_draft_layers=True`` pins 1 polling
        thread per rank instead of 2).
      - Creates all peer RDMA sessions eagerly in ``__init__`` so QP setup and
        memory pinning happen at startup.
      - Uses ``PollCqMode.POLLING`` (matching ``moriio_connector.py`` —
        upstream ``PollCqMode.EVENT`` hangs on Pensando ``ionic`` CQ channels
        under concurrent ``batch_write``) with ``num_worker_threads=1``.
    """

    _BACKEND_TAG = "RDMA"
    _MAX_MR_BYTES = _RDMA_MAX_MR_BYTES

    def __init__(
        self,
        *,
        cpu_group: Any,
        runtime_cpu_group: Any = None,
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
        max_mr_bytes: int | None = None,
    ) -> None:
        if template_layer is None and expert_weights_of_layer:
            template_layer = expert_weights_of_layer[min(expert_weights_of_layer)]
        if not template_layer:
            raise ValueError("MoriIoRdmaEplbCommunicator requires non-empty weights")
        self._qp_per_transfer = int(qp_per_transfer)
        self._num_worker_threads = int(num_worker_threads)
        self._shared_engine_key: tuple[int, int, str, int, int] | None = None
        super().__init__(
            cpu_group=cpu_group,
            runtime_cpu_group=runtime_cpu_group,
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
            if holder is not None and holder.mori_io is self._mori_io:
                holder.refcount += 1
                self._shared_engine_key = key
                return holder.engine, holder.registered_peers
        engine, reg_peers = super()._acquire_engine(ip)
        with _SHARED_RDMA_LOCK:
            holder = _SHARED_RDMA_ENGINES.get(key)
            if holder is None:
                _SHARED_RDMA_ENGINES[key] = _SharedRdmaEngineHolder(
                    mori_io=self._mori_io,
                    engine=engine,
                    refcount=1,
                    registered_peers=reg_peers,
                )
                self._shared_engine_key = key
        return engine, reg_peers

    def _release_engine(self) -> None:
        key = self._shared_engine_key
        self._shared_engine_key = None
        if key is not None:
            with _SHARED_RDMA_LOCK:
                holder = _SHARED_RDMA_ENGINES.get(key)
                if holder is not None:
                    holder.refcount -= 1
                    if holder.refcount <= 0:
                        _SHARED_RDMA_ENGINES.pop(key, None)
        super()._release_engine()

    def _alloc_slab(
        self, nbytes: int, device: torch.device, device_id: int
    ) -> tuple[None, torch.Tensor]:
        return None, torch.zeros(nbytes, dtype=torch.uint8, device=device)

    def _create_backend(self) -> None:
        poll_mode = self._mori_io.PollCqMode.POLLING
        rdma_cfg = self._mori_io.RdmaBackendConfig(
            self._qp_per_transfer,
            -1,
            self._num_worker_threads,
            poll_mode,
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
        _clear_hip_last_error()
        if not probe_consensus:
            raise
        dev_exc = exc

    if probe_consensus and not group_agree(
        dev_exc is None and dev_comm is not None, cpu_group
    ):
        if dev_comm is not None:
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
        with contextlib.suppress(Exception):
            dev_comm.close()
        raise
    return peer_ptrs, dev_comm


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
        cpu_group: Any,
        runtime_cpu_group: Any = None,
        rank: int,
        world_size: int,
        template_layer: Sequence[torch.Tensor],
        expert_weights_of_layer: dict[int, list[torch.Tensor]] | None = None,
        num_buffers: int = 1,
        cco_comm: Any = None,
        mori_cco_module: Any = None,
        probe_consensus: bool = False,
    ) -> None:
        if not template_layer:
            raise ValueError("MoriCcoSymmMemEplbCommunicator requires non-empty layer")
        if int(num_buffers) < 1:
            raise ValueError(f"num_buffers must be >= 1, got {num_buffers}")
        _validate_uniform_layers(template_layer, expert_weights_of_layer)

        self._init_cpu_group = cpu_group
        self._cpu_group = (
            runtime_cpu_group if runtime_cpu_group is not None else cpu_group
        )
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
        self._recv_buffers: list[list[torch.Tensor]] = []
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
        # collectives. A single-rank failure therefore falls back via consensus
        # instead of aborting symm_mem after collective window registration.
        local_exc: BaseException | None = None
        try:
            if cco_comm is None and mori_cco_module is None:
                import mori.cco as mori_cco_module
            if _use_cco_p2p_kernel(device):
                with dev_ctx:
                    kernel = _get_cco_p2p_copy_kernel()
                    if kernel is None:
                        raise RuntimeError(
                            "MoriCcoSymmMemEplbCommunicator requires Triton on "
                            "CUDA for direct peer-VA P2P copies"
                        )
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

        if probe_consensus and not group_agree(local_exc is None, self._init_cpu_group):
            self._clear_desc_buffers()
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
                if probe_consensus and not group_agree(
                    uid_exc is None, self._init_cpu_group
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
                    uids, local_uid, group=self._init_cpu_group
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
                    _clear_hip_last_error()
                    if not probe_consensus:
                        self.close()
                        raise
                    init_exc = exc

                # Agree on init success across all ranks BEFORE calling
                # cco_comm.barrier() so a single-rank init failure never
                # deadlocks healthy peers inside the CCO collective barrier.
                if probe_consensus and not group_agree(
                    init_exc is None, self._init_cpu_group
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
                except (RuntimeError, OSError, ValueError) as exc:
                    _clear_hip_last_error()
                    if not probe_consensus:
                        self.close()
                        raise
                    barrier_exc = exc

                if probe_consensus and not group_agree(
                    barrier_exc is None, self._init_cpu_group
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
                _clear_hip_last_error()
                if not probe_consensus:
                    self.close()
                    raise
                alloc_exc = exc

            if probe_consensus and not group_agree(
                alloc_exc is None and self._local_raw is not None,
                self._init_cpu_group,
            ):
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
                self._dev_comm = None
                self._peer_owners = []
                self._peer_base_ptrs = []
                self._peer_buffers_by_slot = []

                peer_ptrs, self._dev_comm = _resolve_cco_lsa_ptrs(
                    self._cco_comm,
                    local_ptr,
                    self._world_size,
                    cpu_group=self._init_cpu_group,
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
        if not ops:
            return keepalive

        num_ops = len(ops)
        assert self._desc_src_h is not None and self._desc_src_d is not None
        assert self._desc_dst_h is not None and self._desc_dst_d is not None
        assert self._desc_sz_h is not None and self._desc_sz_d is not None
        if num_ops > self._desc_src_h.shape[0]:
            raise RuntimeError(
                f"CCO P2P descriptor count {num_ops} exceeds pre-allocated "
                f"capacity {self._desc_src_h.shape[0]}"
            )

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
    def owned_expert_buffers(self) -> list[list[torch.Tensor]]:
        return self._recv_buffers

    @property
    def num_recv_buffers(self) -> int:
        return self._num_buffers

    def set_transfer_context(
        self,
        *,
        recv_rows_by_rank: Sequence[dict[int, int]] | None = None,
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
        local_err: BaseException | None = None
        with _stream_ctx(self._stream):
            # 1. Lockstep pre-write barrier + error consensus.
            pre_err: BaseException | None = None
            with torch.profiler.record_function("eplb.cco.pre_barrier"):
                try:
                    _sync_stream(self._stream)
                except _TRANSFER_ERRORS as exc:
                    pre_err = exc
                pre_failed = group_max(int(pre_err is not None), self._cpu_group)
            if pre_failed:
                if pre_err is not None:
                    raise pre_err
                raise RuntimeError(
                    f"MoRI CCO EPLB pre-barrier sync failed on a peer rank "
                    f"(rank={self._rank})"
                )
            # 2. Direct P2P writes into peers' symmetric LSA windows.
            with torch.profiler.record_function("eplb.cco.p2p_copy"):
                try:
                    if self._p2p_kernel is not None:
                        keepalive = self._launch_p2p_kernel_copies(sends, slot)
                    else:
                        peer_buffers = self._peer_buffers_by_slot[slot]
                        for src_tensors, dst_rank, dst_slot in sends:
                            for src_t, peer_t in zip(
                                src_tensors, peer_buffers[dst_rank]
                            ):
                                _as_flat_u8(peer_t[dst_slot]).copy_(
                                    _as_flat_u8(src_t), non_blocking=True
                                )
                    _sync_stream(self._stream)
                except _TRANSFER_ERRORS as exc:
                    local_err = exc
                finally:
                    keepalive.clear()
            # 3. Lockstep post-write barrier + error consensus.
            with torch.profiler.record_function("eplb.cco.post_barrier"):
                any_failed = group_max(int(local_err is not None), self._cpu_group)
        if local_err is not None:
            raise local_err
        if any_failed:
            raise RuntimeError(
                f"MoRI CCO EPLB transfer failed on a peer rank (rank={self._rank})"
            )

    def close(self) -> None:
        self._peer_buffers_by_slot.clear()
        self._recv_buffers.clear()
        self._peer_owners.clear()
        self._peer_base_ptrs.clear()
        self._clear_desc_buffers()
        dev_comm = self._dev_comm
        self._dev_comm = None
        if dev_comm is not None:
            with contextlib.suppress(Exception):
                dev_comm.close()
        self._window = None
        self._local_raw = None
        if self._owns_comm and self._cco_comm is not None:
            comm = self._cco_comm
            self._cco_comm = None
            with contextlib.suppress(Exception):
                comm.destroy()


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def _auto_select_symm_mem_communicator(
    *,
    cpu_group: Any,
    runtime_cpu_group: Any = None,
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
    scale-up LSA / Helios UALoE fabric domain (``lsa_size >= world_size``),
    and falls back cleanly via ``_ProbeFallbackError`` when ranks span
    multiple LSA domains (e.g. multi-node MI355X or cross-vPOD Helios).
    """
    candidates = ("mori_cco", "mori_io_fabric", "mori_io_rdma")
    first_layer = expert_weights_of_layer[min(expert_weights_of_layer)]
    errors: list[str] = []
    for cand in candidates:
        try:
            if cand == "mori_cco":
                comm: EplbCommunicator = MoriCcoSymmMemEplbCommunicator(
                    cpu_group=cpu_group,
                    runtime_cpu_group=runtime_cpu_group,
                    rank=rank,
                    world_size=world_size,
                    template_layer=first_layer,
                    expert_weights_of_layer=expert_weights_of_layer,
                    num_buffers=num_buffers,
                    cco_comm=cco_comm,
                    mori_cco_module=mori_cco_module,
                    probe_consensus=True,
                )
            elif cand == "mori_io_fabric":
                comm = MoriIoFabricEplbCommunicator(
                    cpu_group=cpu_group,
                    runtime_cpu_group=runtime_cpu_group,
                    rank=rank,
                    world_size=world_size,
                    template_layer=first_layer,
                    expert_weights_of_layer=expert_weights_of_layer,
                    num_buffers=num_buffers,
                    mori_io_module=mori_io_module,
                    probe_consensus=True,
                )
            else:
                comm = MoriIoRdmaEplbCommunicator(
                    cpu_group=cpu_group,
                    runtime_cpu_group=runtime_cpu_group,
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
                "EPLB communicator='symm_mem' probe %s unavailable (%s); "
                "trying next fallback",
                cand,
                reason,
            )
            continue

        logger.info(
            "EPLB communicator='symm_mem' auto-selected %s " "(slots=%d, rank=%d/%d)",
            cand,
            comm.num_recv_buffers,
            rank,
            world_size,
        )
        return comm

    raise RuntimeError(
        "EPLB communicator='symm_mem' found no usable MoRI backend: "
        + "; ".join(errors)
    )


def create_eplb_communicator(
    *,
    backend: str,
    cpu_group: Any,
    runtime_cpu_group: Any = None,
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
            runtime_cpu_group=runtime_cpu_group,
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
            runtime_cpu_group=runtime_cpu_group,
            rank=rank,
            world_size=world_size,
            template_layer=first_layer,
            expert_weights_of_layer=expert_weights_of_layer,
            num_buffers=num_buffers,
            mori_io_module=mori_io_module,
        )
    if name == "mori_io_rdma":
        return MoriIoRdmaEplbCommunicator(
            cpu_group=cpu_group,
            runtime_cpu_group=runtime_cpu_group,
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
            runtime_cpu_group=runtime_cpu_group,
            rank=rank,
            world_size=world_size,
            template_layer=first_layer,
            expert_weights_of_layer=expert_weights_of_layer,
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
        communicator: EplbCommunicator,
        worker_cpu_group: Any = None,
    ) -> None:
        self._device = device
        self._use_cuda = device.type == "cuda" and torch.cuda.is_available()
        self._communicator = communicator
        self._worker_cpu_group = (
            worker_cpu_group if worker_cpu_group is not None else communicator.cpu_group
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
                    # Lockstep cancel/stop check across all EP ranks: every
                    # rank that submitted the job enters idx=0 and agrees to
                    # abort at the exact same layer instead of stranding peers
                    # in worker_cpu_group barriers.
                    local_cancel = self._cancel_requested or self._stop_requested
                    cancelled = bool(
                        group_max(int(local_cancel), self._worker_cpu_group)
                    )
                    if cancelled or self._stop_requested:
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
