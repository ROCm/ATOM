# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""PP stage boundary over HIP IPC (``ATOM_PP_IPC``): the sender copies its outputs into
the receiver's ring on a copy stream, ordered by per-slot counters in each side's
uncached memory that the peer's stream writes and this side's streams wait on
(`PPIpcSender.send`).
"""

from __future__ import annotations

import ctypes
import logging
import math
import pickle

import torch

from atom.models.utils import IntermediateTensors
from atom.utils import envs

logger = logging.getLogger("atom")

_HIP_MEMCPY_DEVICE_TO_DEVICE = 3
_HIP_DEVICE_MALLOC_DEFAULT = 0x0
SLOTS = 3
_COUNTER_BYTES = 8
_HIP_STREAM_WAIT_VALUE_GTE = 0x0
# Unwaited gloo isends; a peer posts the matching receive only on its next
# transfer, so they are never drained on idle.
_SENDS_MAX = 64
_sends: list = []


def pp_ipc_enabled(config) -> bool:
    """ATOM_PP_IPC: a MiniMax-M3 P/D prefill producer at PP4 with one rank a
    stage on gfx950 takes the IPC boundary, with ATOM_PP_IPC_K3 a Kimi-K3 one at
    PP4 or PP8 too; every other server keeps NCCL."""
    if not envs.ATOM_PP_IPC or config.pipeline_parallel_size not in (4, 8):
        return False
    sizes = (
        config.tensor_parallel_size,
        config.prefill_context_parallel_size,
        config.decode_context_parallel_size,
        config.sequence_parallel_size,
        config.parallel_config.data_parallel_size,
    )
    if any(size != 1 for size in sizes):
        return False
    from atom.config import _is_minimax_m3_config
    from atom.kv_transfer.disaggregation.pd_producer import pd_producer_configured

    if _is_minimax_m3_config(config.hf_config):
        # The only measured size (the ring and the doubled in-flight cap).
        served = config.pipeline_parallel_size == 4
    else:
        # Kimi-K3 alone has attention residuals, whose blocks its stages hand on.
        served = envs.ATOM_PP_IPC_K3 and getattr(
            config.hf_config, "attn_res_block_size", None
        )
    if not served or not pd_producer_configured(config):
        return False
    from aiter.jit.utils.chip_info import get_gfx_runtime

    return get_gfx_runtime() == "gfx950"


# ---- gloo messages ------------------------------------------------------------


def _send_obj(obj, dst: int, group, blocking: bool = True) -> None:
    raw = torch.frombuffer(bytearray(pickle.dumps(obj)), dtype=torch.uint8)
    size = torch.tensor([raw.numel()], device="cpu")
    if blocking:
        torch.distributed.send(size, dst=dst, group=group)
        torch.distributed.send(raw, dst=dst, group=group)
        return
    # Kept alive until done, never waited for here: waiting would chain this
    # stage's CPU to the peer's.
    for t in (size, raw):
        _sends.append((torch.distributed.isend(t, dst=dst, group=group), t))
    while _sends and _sends[0][0].is_completed():
        _sends.pop(0)[0].wait()
    while len(_sends) > _SENDS_MAX:
        _sends.pop(0)[0].wait()


def _recv_obj(src: int, group):
    size = torch.empty(1, dtype=torch.long, device="cpu")
    torch.distributed.recv(size, src=src, group=group)
    raw = torch.empty(int(size.item()), dtype=torch.uint8, device="cpu")
    torch.distributed.recv(raw, src=src, group=group)
    return pickle.loads(raw.numpy().tobytes())


def _hip():
    from atom.mono.runtime.hip_ipc import load_runtime

    lib = load_runtime()
    lib.hipMemcpyAsync.restype = ctypes.c_int
    lib.hipMemcpyAsync.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.hipStreamWriteValue64.restype = ctypes.c_int
    lib.hipStreamWriteValue64.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint,
    ]
    lib.hipStreamWaitValue64.restype = ctypes.c_int
    lib.hipStreamWaitValue64.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint,
        ctypes.c_uint64,
    ]
    return lib


# ---- counters -----------------------------------------------------------------


class _Counters:
    """Per-slot 64-bit counters: ``local`` in this side's uncached memory (its
    streams wait on them), ``remote`` the peer's (this side's streams write
    them). A counter holds the sequence number of the last transfer of its
    slot that wrote it (`aux_ready` only those that carry aux).

    HIP documents hipStreamWaitValue64 on hipMallocSignalMemory; on this plain
    memory it takes HIP's default wait, a polling kernel. With
    GPU_STREAMOPS_CP_WAIT=1 the wait returns hipErrorInvalidValue and `wait`
    raises."""

    def __init__(self, n: int):
        from atom.mono.runtime.hip_ipc import allocate_uncached

        self.hip = _hip()
        self.local = allocate_uncached(n * _COUNTER_BYTES)
        self.remote = None

    def handle(self) -> bytes:
        from atom.mono.runtime.hip_ipc import get_ipc_handle

        return get_ipc_handle(self.local)

    def open(self, handle: bytes) -> None:
        from atom.mono.runtime.hip_ipc import open_ipc_handle

        self.remote = open_ipc_handle(handle)

    def wait(self, i: int, value: int, stream) -> None:
        """``stream`` waits until local counter i reaches ``value``."""
        err = self.hip.hipStreamWaitValue64(
            ctypes.c_void_p(stream.cuda_stream),
            ctypes.c_void_p(self.local + i * _COUNTER_BYTES),
            ctypes.c_uint64(value),
            _HIP_STREAM_WAIT_VALUE_GTE,
            ctypes.c_uint64(2**64 - 1),
        )
        if err != 0:
            raise RuntimeError(f"hipStreamWaitValue64 on a PP IPC counter: {err}")

    def write(self, i: int, value: int, stream) -> None:
        """Set the peer's counter i to ``value`` once ``stream``'s work so far is done."""
        err = self.hip.hipStreamWriteValue64(
            ctypes.c_void_p(stream.cuda_stream),
            ctypes.c_void_p(self.remote + i * _COUNTER_BYTES),
            ctypes.c_uint64(value),
            0,
        )
        if err != 0:
            raise RuntimeError(f"hipStreamWriteValue64 to a PP IPC counter: {err}")


# ---- the two ends -------------------------------------------------------------


class _End:
    def close(self) -> None:
        """Graceful exit: every queued wait and write is done."""
        torch.cuda.synchronize(self.device)


class PPIpcReceiver(_End):
    """The receiving side of one stage boundary (this stage's input). Its
    counters: ready[k] and aux_ready[k] (slot k's blocks landed); the sender's:
    consumed[k] (every copy out of slot k is done)."""

    def __init__(
        self, max_tokens: int, row_shapes: dict, dtype: torch.dtype, aux_cols: int
    ):
        """``row_shapes``: by key, the shape of one row of each tensor to receive."""
        from aiter.dist.parallel_state import get_pp_group

        from atom.mono.runtime.hip_ipc import (
            HipRuntime,
            get_allocation_base,
            get_ipc_handle,
        )
        from atom.mono.runtime.uncached import DeviceBytes

        pp = get_pp_group()
        self.src = pp.ranks[(pp.rank_in_group - 1) % pp.world_size]
        self.group = pp.cpu_group
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.row_shapes, self.dtype, self.aux_cols = row_shapes, dtype, aux_cols
        self.esize = torch.empty(0, dtype=dtype).element_size()
        self.key_bytes = {
            key: max_tokens * math.prod(shape) * self.esize
            for key, shape in row_shapes.items()
        }
        self.aux_bytes = max_tokens * aux_cols * self.esize
        self.slot_bytes = sum(self.key_bytes.values()) + self.aux_bytes
        nbytes = SLOTS * self.slot_bytes
        # Never freed (the ring lives as long as the stage).
        ptr = HipRuntime().allocate_uncached(nbytes, _HIP_DEVICE_MALLOC_DEFAULT)
        self.buf = torch.as_tensor(DeviceBytes(ptr, nbytes), device=self.device)
        base = get_allocation_base(ptr)
        self.counters = _Counters(2 * SLOTS)
        _send_obj(
            {
                "handle": get_ipc_handle(base),
                "offset": ptr - base,
                "slot_bytes": self.slot_bytes,
                "key_bytes": self.key_bytes,
                "aux_bytes": self.aux_bytes,
                "counters": self.counters.handle(),
            },
            self.src,
            self.group,
        )
        self._aux = None  # (slot, seq, rows, aux tensor)
        logger.info(
            f"PP IPC receiver: {SLOTS} slots x {self.slot_bytes / 2**20:.0f} MiB"
            f" (aux {aux_cols} columns)"
        )

    def _view(self, k: int, offset: int, *shape: int) -> torch.Tensor:
        start = k * self.slot_bytes + offset
        view = self.buf[start : start + math.prod(shape) * self.esize]
        return view.view(self.dtype).view(shape)

    def recv(self) -> tuple[IntermediateTensors, torch.Tensor | None]:
        """This forward's input, copied out of the ring after its transfer, and
        the aux block's tensor, which `finish_aux` fills."""
        meta = _recv_obj(self.src, self.group)
        if "counters" in meta:
            self.counters.open(meta["counters"])
        k, seq, rows = meta["slot"], meta["seq"], meta["rows"]
        self.counters.wait(k, seq, torch.cuda.current_stream())
        # Local copies: the model faulted reading the ring slots directly.
        tensors, offset = {}, 0
        for key, shape in self.row_shapes.items():
            tensors[key] = self._view(k, offset, rows, *shape).clone()
            offset += self.key_bytes[key]
        aux = None
        if meta["aux_cols"]:
            aux = torch.empty(rows, self.aux_cols, dtype=self.dtype, device=self.device)
            self._aux = (k, seq, rows, aux)
        else:
            self._release(k, seq)
        return IntermediateTensors(tensors), aux

    def finish_aux(self) -> None:
        """Fill the aux tensor `recv` returned and free its slot; call before
        the aux is first read."""
        if self._aux is None:
            return
        k, seq, rows, aux = self._aux
        self._aux = None
        stream = torch.cuda.current_stream()
        self.counters.wait(SLOTS + k, seq, stream)
        offset = self.slot_bytes - self.aux_bytes
        aux.copy_(self._view(k, offset, rows, self.aux_cols))
        self._release(k, seq)

    def _release(self, k: int, seq: int) -> None:
        """Every copy out of slot k is enqueued: hand it back to the sender."""
        self.counters.write(k, seq, torch.cuda.current_stream())


class PPIpcSender(_End):
    """The sending side of one stage boundary (this stage's output)."""

    def __init__(self):
        from aiter.dist.parallel_state import get_pp_group

        from atom.mono.runtime.hip_ipc import open_ipc_handle

        pp = get_pp_group()
        self.dst = pp.ranks[(pp.rank_in_group + 1) % pp.world_size]
        self.group = pp.cpu_group
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.hip = _hip()
        theirs = _recv_obj(self.dst, self.group)
        self.remote = open_ipc_handle(theirs["handle"]) + theirs["offset"]
        self.slot_bytes = theirs["slot_bytes"]
        self.key_bytes, self.aux_bytes = theirs["key_bytes"], theirs["aux_bytes"]
        self.counters = _Counters(SLOTS)
        self.counters.open(theirs["counters"])
        # High priority: its own hardware queue, so the copy's completion
        # barrier never sits in front of the next forward's kernels.
        self.stream = torch.cuda.Stream(self.device, priority=-1)
        self.sent = 0
        logger.info("PP IPC sender ready")

    def _copy(self, dst: int, t: torch.Tensor, limit: int) -> None:
        assert t.is_contiguous(), "PP IPC sends contiguous tensors"
        nbytes = t.numel() * t.element_size()
        assert nbytes <= limit, (nbytes, limit)
        err = self.hip.hipMemcpyAsync(
            ctypes.c_void_p(dst),
            ctypes.c_void_p(t.data_ptr()),
            ctypes.c_size_t(nbytes),
            _HIP_MEMCPY_DEVICE_TO_DEVICE,
            ctypes.c_void_p(self.stream.cuda_stream),
        )
        if err != 0:
            raise RuntimeError(f"hipMemcpyAsync to the next PP stage: {err}")
        # The caching allocator keeps it until the copy is done.
        t.record_stream(self.stream)

    def send(self, it: IntermediateTensors, aux: torch.Tensor | None) -> None:
        """Copy the forward's outputs (and the relayed aux block) into the
        next stage's ring. No clone: PP runs eager (`_pp_ipc_sender` asserts
        it), so they are this forward's fresh allocations, kept alive for the
        copy by `record_stream`, and no graph output buffer can overwrite them."""
        k, seq = self.sent % SLOTS, self.sent // SLOTS + 1
        if seq > 1:
            self.counters.wait(k, seq - 1, self.stream)
        self.stream.wait_stream(torch.cuda.current_stream())
        dst = self.remote + k * self.slot_bytes
        for key, limit in self.key_bytes.items():
            self._copy(dst, it.tensors[key], limit)
            dst += limit
        self.counters.write(k, seq, self.stream)
        aux_cols = 0
        if aux is not None:
            aux_cols = aux.shape[1]
            self._copy(dst, aux, self.aux_bytes)
            self.counters.write(SLOTS + k, seq, self.stream)
        meta = {
            "slot": k,
            "seq": seq,
            "rows": it.tensors["hidden_states"].shape[0],
            "aux_cols": aux_cols,
        }
        if self.sent == 0:
            meta["counters"] = self.counters.handle()
        self.sent += 1
        _send_obj(meta, self.dst, self.group, blocking=False)
