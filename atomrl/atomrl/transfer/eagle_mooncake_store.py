# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Eagle3 Mooncake store for speculative decoding hidden state transfer.

Eagle3 Mooncake store. Provides async RDMA/TCP
transfers of hidden states between inference and FSDP2 training.
"""

from __future__ import annotations

import contextlib
import ctypes
import itertools
import logging
import os
import re
import threading
import time
import typing
import uuid
from collections import defaultdict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Any

import torch

from atomrl.transfer.mooncake_config import MooncakeConfig

logger = logging.getLogger(__name__)

HIDDEN_STATES_STORAGE_DTYPE = torch.bfloat16

# Mooncake result codes, as a failed put reports them per key ("code=-200").
# NO_AVAILABLE_HANDLE: the segment had no room for the object.
_MOONCAKE_NO_SPACE = -200
_MOONCAKE_TRANSFER_FAIL = -800
# TRANSFER_FAIL and INVALID_PARAMS: not a matter of room, whatever else failed.
_MOONCAKE_NOT_CAPACITY = frozenset({_MOONCAKE_TRANSFER_FAIL, -600})
_PUT_RESULT_CODE = re.compile(r"code=(-?\d+)")

# Buffers a store sets aside at most because a failed transfer may still use them;
# past that, the one set aside first is used again.
MAX_RETIRED_BUFFERS = 4

_DTYPE_ELEMENT_SIZES = {
    torch.float64: 8,
    torch.float32: 4,
    torch.bfloat16: 2,
    torch.float16: 2,
    torch.int64: 8,
    torch.int32: 4,
    torch.int16: 2,
    torch.int8: 1,
    torch.uint8: 1,
    torch.bool: 1,
}


def calculate_eagle3_buffer_size(
    max_seq_len: int,
    batch_size: int,
    hidden_dim: int,
    num_aux_layers: int = 3,
    include_last_hidden_states: bool = True,
    safety_margin: float = 1.1,
) -> int:
    bfloat16_size = 2
    int64_size = 8
    total = (
        batch_size * max_seq_len * hidden_dim * num_aux_layers * bfloat16_size
        + batch_size * max_seq_len * int64_size
    )
    if include_last_hidden_states:
        total += batch_size * max_seq_len * hidden_dim * bfloat16_size
    aligned = (int(total * safety_margin) + 255) // 256 * 256
    return aligned


def _format_bytes(size: int) -> str:
    if size < 0:
        return f"{size}B"
    units = ["B", "KB", "MB", "GB", "TB"]
    value = float(size)
    for unit in units:
        if value < 1024 or unit == units[-1]:
            return f"{value:.1f}{unit}"
        value /= 1024


# ---------------------------------------------------------------------------
# Host / GPU buffer classes
# ---------------------------------------------------------------------------


class HostBuffer:
    PIN_MEMORY = True

    def __init__(self, size: int):
        self.size = size
        self._tensor = torch.empty(size, dtype=torch.uint8, pin_memory=self.PIN_MEMORY)
        self._ptr = self._tensor.data_ptr()

    @property
    def ptr(self) -> int:
        return self._ptr

    def copy_from_tensor(self, tensor: torch.Tensor, offset: int = 0) -> int:
        tensor = tensor.contiguous()
        nbytes = tensor.numel() * tensor.element_size()
        if offset + nbytes > self.size:
            raise ValueError(
                f"Buffer overflow: need {offset + nbytes}, have {self.size}"
            )
        self._tensor[offset : offset + nbytes].copy_(tensor.view(torch.uint8).view(-1))
        return nbytes

    def free(self) -> None:
        if self._tensor is not None:
            del self._tensor
            self._tensor = None
            self._ptr = 0


class HostReceiveBuffer(HostBuffer):
    """Not pinned through the GPU runtime: the trainers read rows on a thread that
    must not use it while they train. Mooncake's registration pins it for the NIC."""

    PIN_MEMORY = False


class HostBufferPool:
    def __init__(self, buffer_size: int, pool_size: int = 2):
        self.buffer_size = buffer_size
        self.pool_size = pool_size
        self._buffers: list[HostBuffer] = []
        self._current_idx = 0

    def initialize(self) -> None:
        for _ in range(self.pool_size):
            self._buffers.append(HostBuffer(self.buffer_size))
        logger.info(
            "Host buffer pool: %d x %.1fGB", self.pool_size, self.buffer_size / 1024**3
        )

    def get_buffer(self) -> HostBuffer:
        if not self._buffers:
            self.initialize()
        buf = self._buffers[self._current_idx]
        self._current_idx = (self._current_idx + 1) % len(self._buffers)
        return buf

    def replace(self, old: HostBuffer, new: HostBuffer) -> None:
        self._buffers[self._buffers.index(old)] = new

    def shutdown(self) -> None:
        for buf in self._buffers:
            buf.free()
        self._buffers.clear()


class FailedTransfers:
    """The buffers that a failed Mooncake call may still read or write: Mooncake
    gives up on a transfer without cancelling what it posted, and nothing bounds
    how late that runs."""

    def __init__(self):
        self.buffer_ptrs: set[int] = set()

    def call(self, transfer, keys, buffer_ptrs, sizes, **kwargs) -> list[int]:
        """``transfer`` from or into one buffer, which starts at the first of
        ``buffer_ptrs``."""
        failed = True
        try:
            results = transfer(keys, buffer_ptrs, sizes, **kwargs)
            failed = _MOONCAKE_TRANSFER_FAIL in results
        finally:
            if failed:
                self.buffer_ptrs.add(buffer_ptrs[0])
        return results

    def put(self, store, keys, buffer_ptrs, sizes, config=None) -> list[int]:
        """``batch_put_from``. What a failed one left posted is written to the memory
        of a store owner, which Mooncake gives to the next object at once: nothing
        here can hold that memory, or tell the reader of that object."""
        kwargs = {} if config is None else {"config": config}
        failed = True
        try:
            results = self.call(
                store.batch_put_from, keys, buffer_ptrs, sizes, **kwargs
            )
            failed = _MOONCAKE_TRANSFER_FAIL in results
        finally:
            if failed:
                logger.warning(
                    "The put of %s failed in transfer. Mooncake may still write its "
                    "bytes, into memory that it has given to another object since: "
                    "a row that was put after this one may read wrong",
                    keys[0],
                )
        return results


class AsyncPutManager:
    def __init__(
        self,
        store: Any,
        failed_transfers: FailedTransfers,
        max_workers: int = 1,
        replicate_config: Any = None,
    ):
        self._store = store
        self._failed_transfers = failed_transfers
        self._replicate_config = replicate_config
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="async_put"
        )
        self._in_flight: dict[int, Future] = {}
        self._last_error: BaseException | None = None
        self._put_lock = threading.Lock()
        self._flight_lock = threading.Lock()

    def check_last_error(self) -> None:
        if self._last_error is not None:
            err = self._last_error
            self._last_error = None
            raise err

    def wait_for_buffer(self, buffer_ptr: int) -> None:
        with self._flight_lock:
            future = self._in_flight.pop(buffer_ptr, None)
        if future is None:
            return
        try:
            future.result()
        except Exception as exc:
            self._last_error = exc
            raise

    def submit(
        self,
        keys,
        buffer_ptrs,
        sizes,
        owner_buffer_ptr,
        wait_event=None,
        device_index=None,
    ):
        future = self._executor.submit(
            self._do_put, keys, buffer_ptrs, sizes, wait_event, device_index
        )
        with self._flight_lock:
            self._in_flight[owner_buffer_ptr] = future

    def _do_put(
        self,
        keys,
        buffer_ptrs,
        sizes,
        wait_event=None,
        device_index=None,
        _max_retries=3,
        _retry_delay=0.5,
    ):
        if wait_event is not None:
            if device_index is not None:
                torch.cuda.set_device(device_index)
            wait_event.synchronize()
        for attempt in range(_max_retries):
            with self._put_lock:
                results = self._failed_transfers.put(
                    self._store, keys, buffer_ptrs, sizes, self._replicate_config
                )
            failures = [(k, r) for k, r in zip(keys, results) if r != 0]
            if not failures:
                if attempt > 0:
                    logger.info(
                        "batch_put_from succeeded on attempt %d for %s",
                        attempt + 1,
                        keys[0],
                    )
                return
            try:
                self._store.batch_remove(keys, force=True)
            except (
                OSError,
                RuntimeError,
            ):  # Failed put cleanup must preserve the primary store error.
                pass
            if attempt < _max_retries - 1:
                detail = ", ".join(f"{k} (code={r})" for k, r in failures)
                logger.warning(
                    "batch_put_from attempt %d/%d failed: %s; retrying in %.1fs",
                    attempt + 1,
                    _max_retries,
                    detail,
                    _retry_delay,
                )
                time.sleep(_retry_delay)
                _retry_delay *= 2
            else:
                detail = ", ".join(f"{k} (code={r})" for k, r in failures)
                raise RuntimeError(
                    f"async batch_put_from failed after {_max_retries} attempts: {detail}"
                )

    def drain(self) -> None:
        with self._flight_lock:
            items = list(self._in_flight.items())
        for _, future in items:
            try:
                future.result()
            # Drain records arbitrary executor task failures for the caller.
            except Exception as exc:  # noqa: BLE001 -- boundary
                if self._last_error is None:
                    self._last_error = exc
        with self._flight_lock:
            self._in_flight.clear()

    def shutdown(self) -> None:
        self.drain()
        self._executor.shutdown(wait=True)


class GPUReceiveBuffer:
    def __init__(self, size: int, device=None):
        self.size = size
        self.device = torch.device(device) if device else torch.device("cuda")
        self._tensor = None
        self._ptr = 0

    def initialize(self):
        self._tensor = torch.empty(self.size, dtype=torch.uint8, device=self.device)
        self._ptr = self._tensor.data_ptr()

    @property
    def ptr(self):
        return self._ptr

    def get_slice(self, offset, size):
        return self._tensor[offset : offset + size]

    def free(self):
        if self._tensor is not None:
            del self._tensor
            self._tensor = None
            self._ptr = 0


class GPUSendBuffer:
    def __init__(self, size: int, device=None):
        self.size = size
        self.device = torch.device(device) if device else torch.device("cuda")
        self._tensor = None
        self._ptr = 0

    def initialize(self):
        self._tensor = torch.empty(self.size, dtype=torch.uint8, device=self.device)
        self._ptr = self._tensor.data_ptr()

    @property
    def ptr(self):
        return self._ptr

    def copy_from_tensor(self, tensor, offset=0):
        tensor = tensor.contiguous()
        nbytes = tensor.numel() * tensor.element_size()
        if offset + nbytes > self.size:
            raise ValueError(
                f"Buffer overflow: need {offset + nbytes}, have {self.size}"
            )
        self._tensor[offset : offset + nbytes].copy_(tensor.view(torch.uint8).view(-1))
        return nbytes

    def free(self):
        if self._tensor is not None:
            del self._tensor
            self._tensor = None
            self._ptr = 0


def _wait_for_queued_work(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _wait_for_current_stream(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.current_stream(device).synchronize()


def _new_like(buf: HostBuffer | GPUReceiveBuffer | GPUSendBuffer, size: int):
    if isinstance(buf, HostBuffer):
        return type(buf)(size)
    new = type(buf)(size, device=buf.device)
    new.initialize()
    # The allocator may reuse memory that a queued kernel still writes, and the NIC
    # does not wait for the GPU.
    _wait_for_queued_work(new.device)
    return new


# ---------------------------------------------------------------------------
# EagleMooncakeStore
# ---------------------------------------------------------------------------


@dataclass
class Eagle3TargetOutput:
    hidden_states: torch.Tensor
    input_ids: torch.Tensor
    target: torch.Tensor | None = None
    last_hidden_states: torch.Tensor | None = None
    loss_mask: torch.Tensor | None = None
    input_ids_cpu: torch.Tensor | None = None


@dataclass
class _HostObject:
    """An object in this store's own memory, read as Mooncake's handle of one is."""

    address: int
    size: int

    def ptr(self) -> int:
        return self.address


_warned_unsized_objects = False


def _require_object_size(key: str, shape, nbytes: int, buf) -> None:
    """Refuse a Mooncake object whose size is not what its reader expects.

    The reader takes the shape from a manifest and the bytes from Mooncake. If
    the writer stored fewer positions than the manifest says, reading ``nbytes``
    runs past the object; if it stored more, the reader pairs hidden states
    with the wrong tokens. Neither shows up as an error on its own.
    """
    global _warned_unsized_objects
    size = getattr(buf, "size", None)
    if callable(size):
        size = size()
    if not isinstance(size, int):
        if not _warned_unsized_objects:
            _warned_unsized_objects = True
            logger.warning(
                "This Mooncake build does not report object sizes; hidden states "
                "read from it are not checked against their expected size"
            )
        return
    stored = int(size)
    if stored != nbytes:
        raise RuntimeError(
            f"Mooncake object {key} holds {stored} bytes, but shape "
            f"{tuple(shape)} needs {nbytes} bytes: the writer stored a different "
            "number of positions than the reader was told"
        )


class EagleMooncakeStore:
    """Mooncake store specialized for Eagle3 hidden state transfer.

    Supports async host-buffer RDMA puts and GPU Direct RDMA.
    Each Eagle3 output stored as tensors with key suffixes: _hs, _ids, _tgt, _lhs.
    """

    TENSOR_SUFFIXES: typing.ClassVar = ["_hs", "_tgt", "_ids", "_lhs"]

    def __init__(self, config):
        self.config = config
        self._store = None
        self._initialized = False
        self._init_event = threading.Event()
        self._registered_buffers: dict[int, int] = {}
        self._host_buffer_pool: HostBufferPool | None = None
        self._async_put_manager: AsyncPutManager | None = None
        self._gpu_receive_buffer: GPUReceiveBuffer | None = None
        self._gpu_send_buffer: GPUSendBuffer | None = None
        self._gpu_direct_available = False
        self._failed_transfers = FailedTransfers()
        self._retired_buffers: defaultdict[type, deque] = defaultdict(deque)
        # The ones no get is using. A get takes one for itself: several may run.
        self._free_receive_buffers: list[HostReceiveBuffer] = []
        self._receive_buffers_lock = threading.Lock()
        self._warned_mooncake_memory = False
        self._copy_stream = None
        self._replicate_config = None
        # Whether ``get`` refuses an object that is not exactly the size of the
        # shape it is asked for. Off by default: only a reader that takes its
        # shapes from a per-row manifest sets it.
        self.verify_object_sizes = False

    def setup(self, device=None) -> None:
        if self._initialized:
            return

        if device is not None and not isinstance(device, torch.device):
            device = torch.device(device)

        from mooncake.store import MooncakeDistributedStore

        self._store = MooncakeDistributedStore()

        gs = self.config.global_segment_size
        global_segment_size = (
            (self.config.parse_size(gs) if isinstance(gs, str) else int(gs))
            if hasattr(self.config, "parse_size")
            else int(gs)
        )
        lb = self.config.local_buffer_size
        local_buffer_size = (
            (self.config.parse_size(lb) if isinstance(lb, str) else int(lb))
            if hasattr(self.config, "parse_size")
            else int(lb)
        )

        local_hostname = self.config.local_hostname or "localhost"
        metadata_server = self.config.metadata_server or ""
        master_addr = self.config.master_server_address or ""

        logger.info(
            "Connecting to Mooncake: master=%s, metadata=%s",
            master_addr,
            metadata_server,
        )
        result = self._store.setup(
            local_hostname=local_hostname,
            metadata_server=metadata_server,
            global_segment_size=global_segment_size,
            local_buffer_size=local_buffer_size,
            protocol=self.config.protocol,
            rdma_devices=self.config.device_name,
            master_server_addr=master_addr,
        )
        if result is not None and result != 0:
            raise RuntimeError(f"Mooncake setup failed (error={result})")

        self._build_replicate_config()

        pool_size = getattr(self.config, "async_put_pool_size", None) or 1
        if pool_size > 0:
            host_buf_size = (
                getattr(self.config, "host_buffer_size", None) or 512 * 1024**2
            )
            self._host_buffer_pool = HostBufferPool(
                buffer_size=host_buf_size, pool_size=pool_size
            )
            self._host_buffer_pool.initialize()
            for buf in self._host_buffer_pool._buffers:
                self._register_buffer(buf.ptr, buf.size)
            self._async_put_manager = AsyncPutManager(
                store=self._store,
                failed_transfers=self._failed_transfers,
                max_workers=pool_size,
                replicate_config=self._replicate_config,
            )

        if (
            getattr(self.config, "enable_gpu_direct", False)
            and torch.cuda.is_available()
        ):
            self._setup_gpu_direct(device)

        if torch.cuda.is_available():
            cuda_device = device if device else torch.device("cuda")
            self._copy_stream = torch.cuda.Stream(device=cuda_device)

        self._initialized = True
        self._init_event.set()
        logger.info(
            "EagleMooncakeStore initialized (protocol=%s, device=%s, gpu_direct=%s)",
            self.config.protocol,
            self.config.device_name or "(auto)",
            self._gpu_direct_available,
        )

    def _setup_gpu_direct(self, device=None):
        try:
            gpu_buf_size = (
                getattr(self.config, "gpu_buffer_size", None) or 512 * 1024**2
            )
            self._gpu_receive_buffer = GPUReceiveBuffer(
                size=gpu_buf_size, device=device
            )
            self._gpu_receive_buffer.initialize()
            if not self._register_buffer(
                self._gpu_receive_buffer.ptr, self._gpu_receive_buffer.size
            ):
                self._gpu_receive_buffer.free()
                self._gpu_receive_buffer = None
                return
            host_buf_size = (
                getattr(self.config, "host_buffer_size", None) or 512 * 1024**2
            )
            self._gpu_send_buffer = GPUSendBuffer(size=host_buf_size, device=device)
            self._gpu_send_buffer.initialize()
            if not self._register_buffer(
                self._gpu_send_buffer.ptr, self._gpu_send_buffer.size
            ):
                self._gpu_send_buffer.free()
                self._gpu_send_buffer = None
            self._gpu_direct_available = True
        except (ImportError, OSError, RuntimeError) as e:
            logger.warning("GPU Direct setup failed: %s", e)
            self._gpu_direct_available = False

    def _register_buffer(self, ptr, size):
        if ptr in self._registered_buffers:
            return True
        try:
            if hasattr(self._store, "register_buffer"):
                result = self._store.register_buffer(ptr, size)
                if result == 0:
                    self._registered_buffers[ptr] = size
                    return True
                logger.warning(
                    "register_buffer of %s failed: %s", _format_bytes(size), result
                )
        except (OSError, RuntimeError) as e:
            logger.warning("register_buffer failed: %s", e)
        return False

    def _unregister_buffer(self, ptr):
        del self._registered_buffers[ptr]
        result = self._store.unregister_buffer(ptr)
        if result != 0:
            logger.warning("unregister_buffer failed: %s", result)

    def _new_registered(self, make, *args):
        """The new buffer ``make`` returns, registered; None without memory for it."""
        try:
            new = make(*args)
        except RuntimeError as e:
            logger.warning("Cannot allocate a new Mooncake buffer: %s", e)
            return None
        return new if self._register_buffer(new.ptr, new.size) else None

    def _buffer_to_fill(self, buf, size=None):
        """``buf``, or another in its place if a failed transfer may still use it.

        The other is a new one, and ``buf`` stays registered and allocated. Once
        ``MAX_RETIRED_BUFFERS`` of its kind are, or without memory for a new one, it
        is the one retired first: it had the longest time for its transfer to end.
        None if there is none either. The other has ``size`` bytes or more, by
        default as many as ``buf``.
        """
        size = size or buf.size
        if buf.ptr not in self._failed_transfers.buffer_ptrs:
            return buf
        retired = self._retired_buffers[type(buf)]
        other = None
        if len(retired) < MAX_RETIRED_BUFFERS:
            other = self._new_registered(_new_like, buf, size)
        what = "a new one takes its place"
        if other is None:
            other = next((old for old in retired if old.size >= size), None)
            if other is not None:
                retired.remove(other)
                self._failed_transfers.buffer_ptrs.discard(other.ptr)
                what = "the one set aside first takes its place"
        if other is None:
            what = "there is no other"
        else:
            retired.append(buf)
        logger.warning(
            "A failed Mooncake transfer may still use a buffer of %s; %s (%d set aside)",
            _format_bytes(buf.size),
            what,
            len(retired),
        )
        return other

    def _build_replicate_config(self):
        self._replicate_config = None
        if not getattr(self.config, "enable_hard_pin", False):
            return
        try:
            from mooncake.store import ReplicateConfig

            cfg = ReplicateConfig()
            if hasattr(cfg, "with_hard_pin"):
                cfg.with_hard_pin = True
                self._replicate_config = cfg
        except ImportError:
            pass

    def _ensure_initialized(self, timeout=30.0):
        if self._init_event.is_set():
            return
        if not self._init_event.wait(timeout=timeout) and not self._initialized:
            self.setup()

    def warmup_rdma(self) -> None:
        self._ensure_initialized()
        if self._host_buffer_pool is None:
            return
        key = f"_warmup_{uuid.uuid4().hex[:8]}"
        buf = self._host_buffer_pool.get_buffer()
        self._failed_transfers.put(self._store, [key], [buf.ptr], [4096])
        self._store.batch_remove([key], force=True)
        logger.info("RDMA warmup complete")

    # ---- PUT ----

    def put(self, key, hidden_states, input_ids, last_hidden_states=None, target=None):
        self._ensure_initialized()

        if hidden_states.dtype != HIDDEN_STATES_STORAGE_DTYPE:
            hidden_states = hidden_states.to(HIDDEN_STATES_STORAGE_DTYPE)
        if (
            last_hidden_states is not None
            and last_hidden_states.dtype != HIDDEN_STATES_STORAGE_DTYPE
        ):
            last_hidden_states = last_hidden_states.to(HIDDEN_STATES_STORAGE_DTYPE)
        if target is not None and target.dtype != HIDDEN_STATES_STORAGE_DTYPE:
            target = target.to(HIDDEN_STATES_STORAGE_DTYPE)

        keys = [f"{key}_hs", f"{key}_ids"]
        tensors = [hidden_states, input_ids]
        if target is not None:
            keys.append(f"{key}_tgt")
            tensors.append(target)
        if last_hidden_states is not None:
            keys.append(f"{key}_lhs")
            tensors.append(last_hidden_states)

        if self._gpu_direct_available and self._gpu_send_buffer is not None:
            # Without another the same one, rather than no put.
            self._gpu_send_buffer = (
                self._buffer_to_fill(self._gpu_send_buffer) or self._gpu_send_buffer
            )
            buffer_ptrs, sizes = self._stage_tensors_into_buffer(
                self._gpu_send_buffer, tensors
            )
            _wait_for_current_stream(self._gpu_send_buffer.device)  # for the copies
            self._do_sync_batch_put(keys, buffer_ptrs, sizes)
        elif self._host_buffer_pool is None or self._async_put_manager is None:
            raise RuntimeError("put() requires host buffer pool or GPU Direct")
        else:
            buf = self._host_buffer_pool.get_buffer()
            self._async_put_manager.check_last_error()
            self._async_put_manager.wait_for_buffer(buf.ptr)
            old, buf = buf, self._buffer_to_fill(buf) or buf
            self._host_buffer_pool.replace(old, buf)

            compute_event = torch.cuda.Event()
            compute_event.record()
            with torch.cuda.stream(self._copy_stream):
                self._copy_stream.wait_event(compute_event)
                buffer_ptrs, sizes = self._stage_tensors_into_buffer(buf, tensors)
                copy_done = torch.cuda.Event()
                copy_done.record()

            for t in tensors:
                if t.is_cuda:
                    t.record_stream(self._copy_stream)

            self._async_put_manager.submit(
                keys,
                buffer_ptrs,
                sizes,
                buf.ptr,
                wait_event=copy_done,
                device_index=self._copy_stream.device.index,
            )

        shapes = {
            "hidden_states": tuple(hidden_states.shape),
            "input_ids": tuple(input_ids.shape),
        }
        dtypes = {"hidden_states": hidden_states.dtype, "input_ids": input_ids.dtype}
        if target is not None:
            shapes["target"] = tuple(target.shape)
            dtypes["target"] = target.dtype
        if last_hidden_states is not None:
            shapes["last_hidden_states"] = tuple(last_hidden_states.shape)
            dtypes["last_hidden_states"] = last_hidden_states.dtype
        return {"shapes": shapes, "dtypes": dtypes}

    def flush(self):
        self._ensure_initialized()
        if self._async_put_manager is None:
            return
        self._async_put_manager.check_last_error()
        self._async_put_manager.drain()
        self._async_put_manager.check_last_error()

    def _do_sync_batch_put(
        self, keys, buffer_ptrs, sizes, _max_retries=3, _retry_delay=0.5
    ):
        for attempt in range(_max_retries):
            results = self._failed_transfers.put(
                self._store, keys, buffer_ptrs, sizes, self._replicate_config
            )
            failures = [(k, r) for k, r in zip(keys, results) if r != 0]
            if not failures:
                if attempt > 0:
                    logger.info(
                        "batch_put_from succeeded on attempt %d for %s",
                        attempt + 1,
                        keys[0],
                    )
                return
            try:
                self._store.batch_remove(keys, force=True)
            except (
                OSError,
                RuntimeError,
            ):  # Failed put cleanup must preserve the primary store error.
                pass
            if attempt < _max_retries - 1:
                detail = ", ".join(f"{k} (code={r})" for k, r in failures)
                logger.warning(
                    "batch_put_from attempt %d/%d failed: %s; retrying in %.1fs",
                    attempt + 1,
                    _max_retries,
                    detail,
                    _retry_delay,
                )
                time.sleep(_retry_delay)
                _retry_delay *= 2
            else:
                detail = ", ".join(f"{k} (code={r})" for k, r in failures)
                raise RuntimeError(
                    f"batch_put_from failed after {_max_retries} attempts: {detail}"
                )

    @staticmethod
    def _stage_tensors_into_buffer(buf, tensors):
        buffer_ptrs, sizes = [], []
        offset = 0
        for tensor in tensors:
            nbytes = buf.copy_from_tensor(tensor, offset=offset)
            buffer_ptrs.append(buf.ptr + offset)
            sizes.append(nbytes)
            offset += nbytes
        return buffer_ptrs, sizes

    # ---- GET ----

    def get(self, key, shapes, dtypes, device) -> Eagle3TargetOutput:
        self._ensure_initialized()

        keys = [f"{key}_hs", f"{key}_ids"]
        tensor_specs = [
            (
                "hidden_states",
                shapes["hidden_states"],
                dtypes.get("hidden_states", HIDDEN_STATES_STORAGE_DTYPE),
            ),
            ("input_ids", shapes["input_ids"], torch.int64),
        ]
        if "target" in shapes:
            keys.append(f"{key}_tgt")
            tensor_specs.append(
                (
                    "target",
                    shapes["target"],
                    dtypes.get("target", HIDDEN_STATES_STORAGE_DTYPE),
                )
            )
        if "last_hidden_states" in shapes:
            keys.append(f"{key}_lhs")
            tensor_specs.append(
                (
                    "last_hidden_states",
                    shapes["last_hidden_states"],
                    dtypes.get("hidden_states", HIDDEN_STATES_STORAGE_DTYPE),
                )
            )

        tensor_map = None
        if self._gpu_direct_available and self._gpu_receive_buffer is not None:
            tensor_map = self._get_tensors_gpu_direct(keys, tensor_specs, device)

        if tensor_map is None:
            tensor_map = self._get_tensors_via_host_buffer(keys, tensor_specs, device)

        return Eagle3TargetOutput(
            hidden_states=tensor_map["hidden_states"],
            target=tensor_map.get("target"),
            input_ids=tensor_map["input_ids"],
            last_hidden_states=tensor_map.get("last_hidden_states"),
            input_ids_cpu=tensor_map.get("input_ids_cpu"),
        )

    def _get_tensors_gpu_direct(self, keys, tensor_specs, device):
        total_size = sum(self._compute_tensor_size(s, d) for _, s, d in tensor_specs)
        if total_size > self._gpu_receive_buffer.size:
            return None
        buffer = self._buffer_to_fill(self._gpu_receive_buffer)
        if buffer is None:  # read through host memory
            return None
        self._gpu_receive_buffer = buffer
        buffer_ptrs, sizes, offsets = [], [], []
        offset = 0
        for _, shape, dtype in tensor_specs:
            size = self._compute_tensor_size(shape, dtype)
            buffer_ptrs.append(self._gpu_receive_buffer.ptr + offset)
            sizes.append(size)
            offsets.append(offset)
            offset += size
        try:
            results = self._failed_transfers.call(
                self._store.batch_get_into, keys, buffer_ptrs, sizes
            )
            for i, (k, r) in enumerate(zip(keys, results)):
                if r < 0:
                    return None
        except (OSError, RuntimeError, ValueError):
            return None
        tensor_map = {}
        for i, (name, shape, dtype) in enumerate(tensor_specs):
            numel = 1
            for dim in shape:
                numel *= dim
            buf_slice = self._gpu_receive_buffer.get_slice(offsets[i], sizes[i])
            tensor_map[name] = buf_slice.view(dtype)[:numel].reshape(shape)
        return tensor_map

    @staticmethod
    def _compute_tensor_size(shape, dtype):
        numel = 1
        for d in shape:
            numel *= d
        return numel * _DTYPE_ELEMENT_SIZES[dtype]

    def _get_tensors_via_host_buffer(self, keys, tensor_specs, device):
        wait_seconds = max(getattr(self.config, "get_retry_wait_seconds", 0.5), 0.05)
        max_wait = max(getattr(self.config, "get_retry_max_wait_seconds", 60.0), 0.0)
        start_time = time.time()
        nbytes = [self._compute_tensor_size(s, d) for _, s, d in tensor_specs]

        while True:
            with self._read_objects(keys, nbytes) as (buffers, missing):
                if not missing:
                    return self._copy_out(keys, tensor_specs, buffers, device)
            elapsed = time.time() - start_time
            if max_wait > 0 and elapsed >= max_wait:
                mk = ", ".join(keys[i] for i in missing)
                raise RuntimeError(f"Mooncake get timed out for: {mk} ({elapsed:.1f}s)")
            time.sleep(wait_seconds)

    @contextlib.contextmanager
    def _read_objects(self, keys, nbytes):
        """``keys`` in host memory while the context lasts, and which are missing.

        They are read into a buffer of the store's own. ``batch_get_buffer`` reads
        into Mooncake's, which hands the memory of a key that failed out again while
        the read may still write it; it is for when the store has no buffer of its
        own: there is no memory for one, or ``MAX_RETIRED_BUFFERS`` are set aside and
        all too small.
        """
        own = None
        try:
            stored = [self._store.get_size(key) for key in keys]
            missing = [i for i, size in enumerate(stored) if size <= 0]
            if missing:
                yield [], missing
                return
            # Of an object shorter than asked for, ``nbytes`` are copied out too.
            spaces = [max(sizes) for sizes in zip(stored, nbytes)]
            own = self._take_receive_buffer(sum(spaces))
            if own is None:
                if not self._warned_mooncake_memory:
                    self._warned_mooncake_memory = True
                    logger.warning(
                        "Reading hidden states into Mooncake's own memory, which a "
                        "read that failed may still write once another uses it: "
                        "the store has no buffer of its own for the read"
                    )
                buffers = self._store.batch_get_buffer(keys)
                yield buffers, [i for i, buf in enumerate(buffers) if buf is None]
                return
            offsets = itertools.accumulate(spaces[:-1], initial=0)
            ptrs = [own.ptr + offset for offset in offsets]
            results = self._failed_transfers.call(
                self._store.batch_get_into, keys, ptrs, spaces
            )
            yield (
                [_HostObject(ptr, size) for ptr, size in zip(ptrs, results)],
                [i for i, size in enumerate(results) if size < 0],
            )
        finally:
            if own is not None:
                with self._receive_buffers_lock:
                    self._free_receive_buffers.append(own)

    def _take_receive_buffer(self, size):
        """A registered host buffer of ``size`` bytes or more for one get alone; None
        without memory for one."""
        failed = self._failed_transfers.buffer_ptrs
        with self._receive_buffers_lock:
            if self._free_receive_buffers:
                # Rather one to use as it is, then one that only has to grow.
                free = max(
                    self._free_receive_buffers,
                    key=lambda buf: (buf.ptr not in failed, buf.size >= size),
                )
                buf = self._buffer_to_fill(free, size)
                if buf is None:
                    return None
                self._free_receive_buffers.remove(free)
                if buf.size >= size:
                    return buf
                self._unregister_buffer(buf.ptr)  # `free`, which nothing uses
                # Registering takes tens of ms: rows that get longer bit by bit
                # should not do it each time.
                size = max(size, 2 * buf.size)
            return self._new_registered(HostReceiveBuffer, size)

    def _copy_out(self, keys, tensor_specs, buffers, device):
        tensor_map = {}
        for i, ((name, shape, dtype), buf) in enumerate(zip(tensor_specs, buffers)):
            numel = 1
            for d in shape:
                numel *= d
            nbytes = numel * _DTYPE_ELEMENT_SIZES[dtype]
            if self.verify_object_sizes:
                _require_object_size(keys[i], shape, nbytes, buf)
            c_arr = (ctypes.c_byte * nbytes).from_address(buf.ptr())
            host_t = torch.frombuffer(c_arr, dtype=dtype, count=numel).reshape(shape)
            if device is not None and device.type != "cpu":
                tensor_map[name] = host_t.to(device)
            else:
                tensor_map[name] = host_t.clone()
            if name == "input_ids":
                tensor_map["input_ids_cpu"] = host_t.clone()
        return tensor_map

    # ---- REMOVE ----

    def remove_eagle3_tensors(
        self, key, has_last_hidden_states=False, has_target=False
    ):
        keys = [f"{key}_hs", f"{key}_ids"]
        if has_target:
            keys.append(f"{key}_tgt")
        if has_last_hidden_states:
            keys.append(f"{key}_lhs")
        for attempt in range(1, 4):
            try:
                results = self._store.batch_remove(keys, force=True)
            except (OSError, RuntimeError):
                if attempt < 3:
                    time.sleep(0.5)
                continue
            failed = [(k, r) for k, r in zip(keys, results) if r not in (None, 0, -704)]
            if not failed:
                return
            if attempt < 3:
                time.sleep(0.5)
                keys = [k for k, _ in failed]
            else:
                logger.error("Force delete abandoned for %s: %s", key, failed)

    def close(self):
        if self._async_put_manager is not None:
            self._async_put_manager.shutdown()
            self._async_put_manager = None
        # Ends a transfer still under way, before its buffer is freed.
        if self._store is not None and hasattr(self._store, "close"):
            self._store.close()
        self._retired_buffers.clear()
        self._free_receive_buffers.clear()
        self._registered_buffers.clear()
        self._failed_transfers.buffer_ptrs.clear()
        if self._gpu_send_buffer is not None:
            self._gpu_send_buffer.free()
            self._gpu_send_buffer = None
        if self._gpu_receive_buffer is not None:
            self._gpu_receive_buffer.free()
            self._gpu_receive_buffer = None
        if self._host_buffer_pool is not None:
            self._host_buffer_pool.shutdown()
            self._host_buffer_pool = None
        self._copy_stream = None
        self._initialized = False
        self._init_event.clear()
        self._gpu_direct_available = False


class SegmentedEagleMooncakeStore(EagleMooncakeStore):
    """Producer pool of independently registered Mooncake segments.

    This is intentionally producer-only: Mooncake metadata makes physical keys
    globally discoverable, so a normal :class:`EagleMooncakeStore` can consume
    values written by any member of the pool.

    ``ATOMRL_TEACHER_MOONCAKE_SEGMENT_POOL_SIZE`` is the number of segments
    and ``ATOMRL_TEACHER_MOONCAKE_SEGMENT_SIZE`` the size of each. Unset, the
    pool is one segment of the config's size: the plain store.
    """

    def __init__(
        self,
        config,
        *args,
        _store_factory=EagleMooncakeStore,
        _sleep=time.sleep,
        **kwargs,
    ):
        self._pool_size = min(
            128,
            max(
                1,
                int(
                    os.environ.get(
                        "ATOMRL_TEACHER_MOONCAKE_SEGMENT_POOL_SIZE",
                        "1",
                    )
                ),
            ),
        )
        segment_size = os.environ.get(
            "ATOMRL_TEACHER_MOONCAKE_SEGMENT_SIZE",
            config.global_segment_size,
        )
        self._segment_size = (
            config.parse_size(segment_size)
            if isinstance(segment_size, str)
            else int(segment_size)
        )
        local_buffer_size = os.environ.get(
            "MOONCAKE_LOCAL_BUFFER_SIZE",
            str(config.local_buffer_size),
        )
        self._local_buffer_size = (
            config.parse_size(local_buffer_size)
            if isinstance(local_buffer_size, str)
            else int(local_buffer_size)
        )
        self._devices = [
            item.strip()
            for item in os.environ.get(
                "MOONCAKE_DEVICE_NAME",
                config.device_name,
            ).split(",")
            if item.strip()
        ] or [config.device_name]
        self._base_config = config
        self._store_factory = _store_factory
        self._sleep = _sleep
        self._pool_wait_seconds = float(
            os.environ.get(
                "ATOMRL_TEACHER_MOONCAKE_POOL_WAIT_SECONDS",
                "300",
            )
        )
        self._stores: list[EagleMooncakeStore | None] = [None] * self._pool_size
        self._next_store = 0
        self._pool_lock = threading.Lock()
        self._closed = False
        self._setup_device = None

        if self._pool_size == 1:
            config = replace(
                config,
                global_segment_size=self._segment_size,
                local_buffer_size=self._local_buffer_size,
            )
            super().__init__(config, *args, **kwargs)
        else:
            self._initialized = False

    def setup(self, device=None) -> None:
        if self._pool_size == 1:
            return super().setup(device)
        if device is not None and not isinstance(device, torch.device):
            device = torch.device(device)
        self._setup_device = device

    def _current_device(self) -> torch.device | None:
        if self._setup_device is not None:
            return self._setup_device
        if torch.cuda.is_available():
            return torch.device(f"cuda:{torch.cuda.current_device()}")
        return None

    def _create_store(self, index: int) -> EagleMooncakeStore:
        device_name = self._devices[index % len(self._devices)]
        store_config = replace(
            self._base_config,
            device_name=device_name,
            global_segment_size=self._segment_size,
            local_buffer_size=self._local_buffer_size,
            async_put_pool_size=1,
        )
        store = self._store_factory(store_config)
        store.setup(self._current_device())
        # Mooncake otherwise balances writes across every segment registered
        # with the master. Multiple same-process RDMA clients must write to
        # their own mounted segment; cross-client QPs on one host are neither
        # needed nor reliably supported by the Ionic provider.
        if hasattr(store, "_store") and store._store is not None:
            try:
                from mooncake.store import ReplicateConfig

                replicate_config = store._replicate_config or ReplicateConfig()
                segment_name = store._store.get_hostname()
                replicate_config.preferred_segment = segment_name
                replicate_config.preferred_segments = [segment_name]
                store._replicate_config = replicate_config
                if store._async_put_manager is not None:
                    store._async_put_manager._replicate_config = replicate_config
            except (AttributeError, ImportError):
                logger.warning(
                    "Mooncake client does not expose preferred-segment "
                    "placement; segmented writes may be load-balanced"
                )
        logger.info(
            "Initialized segmented Mooncake producer store %d/%d on %s",
            index + 1,
            self._pool_size,
            device_name,
        )
        self._initialized = True
        return store

    def _get_store(self, index: int) -> EagleMooncakeStore:
        store = self._stores[index]
        if store is None:
            store = self._create_store(index)
            self._stores[index] = store
        return store

    @staticmethod
    def _is_capacity_error(exc: BaseException) -> bool:
        """Whether a put failed because its segment had no room for the object.

        Only that is worth another segment or a wait. Any other failed put,
        such as a lost master or a rejected key, is raised as it is.
        """
        codes = {int(code) for code in _PUT_RESULT_CODE.findall(str(exc))}
        return _MOONCAKE_NO_SPACE in codes and codes.isdisjoint(_MOONCAKE_NOT_CAPACITY)

    def put(self, key, *args, **kwargs):
        if self._pool_size == 1:
            if not self._initialized:
                self.setup(self._current_device())
            return super().put(key, *args, **kwargs)
        if self._closed:
            raise RuntimeError("Segmented Mooncake producer is closed")

        deadline = time.monotonic() + self._pool_wait_seconds
        last_error: BaseException | None = None
        while True:
            # One pass over the pool per hold of the lock. The wait between
            # passes is outside it, so flush, get and close are not kept
            # waiting for as long as the consumer takes to free a segment.
            with self._pool_lock:
                if self._closed:
                    raise RuntimeError("Segmented Mooncake producer is closed")
                start = self._next_store
                for offset in range(self._pool_size):
                    index = (start + offset) % self._pool_size
                    store = self._get_store(index)
                    try:
                        result = store.put(key, *args, **kwargs)
                        # A manifest must not precede the physical write. Flush
                        # also turns async capacity errors into sync failover.
                        store.flush()
                        self._next_store = (index + 1) % self._pool_size
                        return result
                    except BaseException as exc:
                        if not self._is_capacity_error(exc):
                            raise
                        last_error = exc
                        logger.warning(
                            "Mooncake producer store %d/%d is full; trying "
                            "another segment: %s",
                            index + 1,
                            self._pool_size,
                            exc,
                        )

            if time.monotonic() >= deadline:
                raise RuntimeError(
                    "All segmented Mooncake producer stores remained full "
                    f"for {self._pool_wait_seconds:.1f}s"
                ) from last_error
            self._sleep(0.05)

    def flush(self) -> None:
        if self._pool_size == 1:
            return super().flush()
        with self._pool_lock:
            for store in self._stores:
                if store is not None:
                    store.flush()

    def get(self, *args, **kwargs):
        if self._pool_size == 1:
            return super().get(*args, **kwargs)
        with self._pool_lock:
            return self._get_store(0).get(*args, **kwargs)

    def remove_eagle3_tensors(self, *args, **kwargs):
        if self._pool_size == 1:
            return super().remove_eagle3_tensors(*args, **kwargs)
        with self._pool_lock:
            return self._get_store(0).remove_eagle3_tensors(*args, **kwargs)

    def close(self) -> None:
        if self._pool_size == 1:
            return super().close()
        with self._pool_lock:
            if self._closed:
                return
            self._closed = True
            errors: list[BaseException] = []
            for store in self._stores:
                if store is not None:
                    try:
                        store.close()
                    # One store failing to close must not leave the rest open;
                    # the first failure is re-raised once all have been tried.
                    except BaseException as exc:  # noqa: BLE001 -- boundary
                        errors.append(exc)
            self._stores = [None] * self._pool_size
            if errors:
                raise RuntimeError(
                    f"Failed to close {len(errors)} Mooncake producer stores"
                ) from errors[0]


def build_teacher_store(mooncake_config: dict) -> SegmentedEagleMooncakeStore:
    """The store a teacher's ATOM worker writes hidden states through.

    The worker names this function in the ``store_qualname`` of the dict it
    passes to ``configure_hidden_states``. ATOM's runner imports it and calls
    it with the rest of that dict, which holds ``MooncakeConfig`` fields, so
    the teacher and the trainer that reads the tensors back share one
    implementation of the wire format.
    """
    return SegmentedEagleMooncakeStore(MooncakeConfig(**mooncake_config))
