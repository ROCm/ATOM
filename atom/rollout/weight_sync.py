# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

import gc
import logging
import time
import uuid
from collections.abc import Callable
from functools import wraps
from multiprocessing import shared_memory

import torch

from atom.model_engine.collective_rpc import DISCARD_WEIGHT_SYNC_CMD

logger = logging.getLogger("atom")


def _check_weight_scope(scope: str) -> None:
    # A draft update is the common command with ``scope="draft"`` in every
    # bucket; the engine routes it to the runners' draft updater.
    if scope not in {"policy", "draft"}:
        raise ValueError(f"invalid weight scope {scope!r}")


def _scope_metadata(
    scope: str,
    expected_names,
    *,
    first_bucket: bool,
    joint_draft_pending: bool = False,
) -> dict:
    metadata = {"scope": scope}
    if joint_draft_pending and scope == "policy":
        # The engine keeps serving fenced after this policy sync commits, until
        # the draft half of the same joint version commits too.
        metadata["joint_draft_pending"] = True
    if first_bucket and expected_names is not None:
        metadata["expected_names"] = list(expected_names)
    return metadata


def _serialized_weight_sync(func):
    """Hold CoreManager's session lock across every bucket and abort/finish."""

    @wraps(func)
    def wrapped(core_mgr, *args, **kwargs):
        with core_mgr.weight_sync_session():
            return func(core_mgr, *args, **kwargs)

    return wrapped


def rebuild_ipc_handle(
    handle: tuple[Callable, tuple], device_id: int | None = None
) -> torch.Tensor:
    """Rebuild a CUDA tensor from its IPC handle.

    When two processes have different CUDA_VISIBLE_DEVICES, the device_id
    in the handle may be wrong. This function fixes it by overriding
    the device_id field (index 6 in the args tuple).

    Args:
        handle: A tuple of (rebuild_function, args) from reduce_tensor().
        device_id: Override the device_id in the handle. If None, use the
            original device_id from the handle.

    Returns:
        The reconstructed CUDA tensor sharing the same GPU memory.
    """
    func, args = handle
    list_args = list(args)
    if device_id is not None:
        list_args[6] = device_id
    return func(*list_args)


def _relay_to_every_gpu(
    src: torch.Tensor,
    dsts: dict[int, torch.Tensor],
    streams: dict[int, "torch.cuda.Stream"],
    chunk_bytes: int = 128 << 20,
) -> None:
    """Copy one packed bucket into every GPU's buffer along a chain of GPUs.

    Each GPU passes a chunk on to the next as soon as it has it. A copy between
    GPUs runs on the source device's stream and engines, so every hop of the
    chain copies at once on a different GPU; copies all leaving the first GPU
    share its few copy engines. ``streams`` has one stream on the source's GPU
    and on each destination's.
    """
    n = src.numel()
    first = src.device.index
    # The source's own GPU first, when it is a destination.
    chain = sorted(dsts, key=lambda i: i != first)
    ready = torch.cuda.Event()
    ready.record(torch.cuda.current_stream(src.device))
    streams[first].wait_event(ready)
    prev_buf, prev_done = src, None
    for i in chain:
        stream = streams[prev_buf.device.index]
        done = []
        for c, start in enumerate(range(0, n, chunk_bytes)):
            end = min(start + chunk_bytes, n)
            if prev_done is not None:
                stream.wait_event(prev_done[c])
            with torch.cuda.stream(stream):
                dsts[i][start:end].copy_(prev_buf[start:end], non_blocking=True)
            event = torch.cuda.Event()
            event.record(stream)
            done.append(event)
        prev_buf, prev_done = dsts[i], done
    for stream in streams.values():
        stream.synchronize()
    for i in dsts:
        torch.cuda.synchronize(i)


def _abort_weight_sync(core_mgr, path: str) -> None:
    """Best-effort close of a sync whose sender stopped before its last bucket."""
    if not core_mgr.claim_weight_sync_abort():
        return
    try:
        core_mgr.broadcast_utility_command_sync(
            DISCARD_WEIGHT_SYNC_CMD,
            timeout=30.0,
            failed_cmd=path,
            error=f"{path} sender abandoned the sync before its final bucket",
        )
    except Exception:
        logger.exception("%s: failed to abort abandoned weight sync", path)


@_serialized_weight_sync
def load_weights_via_shm(
    core_mgr,
    weights,
    bucket_size_mb: int = 2048,
    *,
    scope: str = "policy",
    expected_names=None,
    joint_draft_pending: bool = False,
):
    """Load weights from a generator/iterator using shared memory.

    Tensor data is written to a POSIX shared-memory segment so that
    ``ModelRunner`` sub-processes can read it directly — **no pickle
    serialisation of tensor payloads** is needed.  Only lightweight metadata
    (parameter names, shapes, dtypes, offsets) travels through the existing
    ``EngineCore`` control path.

    Parameters
    ----------
    core_mgr : CoreManager
        Must expose ``broadcast_utility_command_sync`` and
        ``broadcast_utility_command`` methods.
    weights : Iterable[tuple[str, torch.Tensor]]
        Generator / iterator yielding ``(name, tensor)`` tuples.
    bucket_size_mb : int, optional
        Maximum size of each bucket in MiB (default 2048).
    """
    logger.info("load_weights_via_shm: starting weight update (SHM path)")

    bucket_size = int(bucket_size_mb) << 20  # MiB -> bytes
    shm_name = f"atom_weights_{uuid.uuid4().hex}"
    shm = shared_memory.SharedMemory(name=shm_name, create=True, size=bucket_size)
    buffer = torch.frombuffer(shm.buf, dtype=torch.uint8)

    total_params = 0
    started = False
    completed = False
    first_bucket = True
    _check_weight_scope(scope)
    command = "update_weights_shm"
    if scope == "draft" and expected_names is None:
        raise ValueError("draft SHM weight load requires expected_names")
    try:
        offset = 0
        bucket_meta: dict = {}

        for name, tensor in weights:
            # Move to CPU if on GPU
            if tensor.is_cuda:
                tensor = tensor.cpu()
            tensor = tensor.contiguous()

            tensor_nbytes = tensor.nbytes

            # If this tensor would overflow the current bucket, flush first
            if bucket_meta and offset + tensor_nbytes > bucket_size:
                started = True
                core_mgr.broadcast_utility_command_sync(
                    command,
                    shm_name=shm_name,
                    bucket_meta=bucket_meta,
                    is_last=False,
                    **_scope_metadata(
                        scope,
                        expected_names,
                        first_bucket=first_bucket,
                        joint_draft_pending=joint_draft_pending,
                    ),
                )
                first_bucket = False
                total_params += len(bucket_meta)
                bucket_meta = {}
                offset = 0

            # Safety: single tensor larger than bucket – should not happen
            # with a reasonable bucket_size_mb, but guard anyway
            assert tensor_nbytes <= bucket_size, (
                f"Weight '{name}' ({tensor.shape}, {tensor.dtype}) is "
                f"{tensor_nbytes / (1 << 20):.1f} MiB which exceeds "
                f"bucket_size_mb={bucket_size_mb}. Increase bucket_size_mb."
            )

            # Copy raw bytes into the shared-memory buffer
            tensor_bytes = tensor.view(-1).view(torch.uint8)
            buffer[offset : offset + tensor_nbytes].copy_(tensor_bytes)

            bucket_meta[name] = {
                "shape": tuple(tensor.shape),
                "dtype": str(tensor.dtype),
                "offset": offset,
                "nbytes": tensor_nbytes,
            }
            offset += tensor_nbytes

        # Flush remaining parameters (or empty generator)
        if bucket_meta:
            started = True
            core_mgr.broadcast_utility_command_sync(
                command,
                shm_name=shm_name,
                bucket_meta=bucket_meta,
                is_last=True,
                **_scope_metadata(
                    scope,
                    expected_names,
                    first_bucket=first_bucket,
                    joint_draft_pending=joint_draft_pending,
                ),
            )
            first_bucket = False
            completed = True
            total_params += len(bucket_meta)
        else:
            # Generator was empty – just clear KV cache
            logger.warning("load_weights_via_shm: no weights to load")
            core_mgr.broadcast_utility_command("clear_kv_cache")

    finally:
        if started and not completed:
            _abort_weight_sync(core_mgr, command)
        shm.close()
        shm.unlink()

    logger.info(f"load_weights_via_shm: done – {total_params} params via SHM")


@_serialized_weight_sync
def load_weights_via_ipc(
    core_mgr,
    weights,
    bucket_size_mb: int = 2048,
    num_gpus: int = 1,
    *,
    scope: str = "policy",
    expected_names=None,
    joint_draft_pending: bool = False,
):
    """Load weights using CUDA IPC for zero-copy GPU-to-GPU transfer.

    Allocates per-GPU buffers in the caller process, copies weight tensors
    into them, and sends per-GPU CUDA IPC handles to ModelRunner sub-processes.
    Each ModelRunner opens ONLY its own GPU's handle — always same-GPU IPC,
    no cross-GPU ``hipIpcOpenMemHandle``.

    When ``num_gpus == 1``, falls back to a single buffer (original behavior).

    Parameters
    ----------
    core_mgr : CoreManager
        Must expose ``broadcast_utility_command_sync`` method.
    weights : Iterable[tuple[str, torch.Tensor]]
        Generator / iterator yielding ``(name, tensor)`` tuples.
        Tensors should be on GPU for maximum efficiency.
    bucket_size_mb : int, optional
        Maximum size of each bucket in MiB (default 2048).
    num_gpus : int, optional
        Total number of GPUs used by this engine (TP * DP).  When > 1,
        per-GPU IPC buffers are allocated for safe cross-GPU distribution
        on ROCm/MI300X.
    """
    from torch.multiprocessing.reductions import reduce_tensor

    logger.info(
        f"load_weights_via_ipc: starting weight update "
        f"(CUDA IPC path, num_gpus={num_gpus})"
    )
    start_time = time.time()

    bucket_size = int(bucket_size_mb) << 20  # MiB -> bytes

    # Determine the device from the first weight tensor
    device = None
    total_params = 0

    # Allocate a GPU buffer for bucket streaming
    # We need to peek at the first weight to know the device
    weights_iter = iter(weights)
    first_item = None
    try:
        first_item = next(weights_iter)
    except StopIteration:
        logger.warning("load_weights_via_ipc: no weights to load")
        core_mgr.broadcast_utility_command("clear_kv_cache")
        return

    name, tensor = first_item
    if tensor.is_cuda:
        device = tensor.device
    else:
        # Fall back to cuda:0 if the tensor is on CPU
        device = torch.device("cuda:0")
        logger.warning(
            "load_weights_via_ipc: first weight is on CPU, using cuda:0. "
            "For best performance, keep weights on GPU."
        )

    # Primary buffer on the source device (cuda:0 typically)
    buffer = torch.empty(bucket_size, dtype=torch.uint8, device=device)

    # Allocate per-GPU buffers and IPC handles for multi-GPU distribution
    use_per_gpu = num_gpus > 1
    per_gpu_buffers = {}
    per_gpu_ipc_handles = {}
    copy_streams = {}
    if use_per_gpu:
        for i in range(num_gpus):
            buf = torch.empty(bucket_size, dtype=torch.uint8, device=f"cuda:{i}")
            per_gpu_buffers[i] = buf
            per_gpu_ipc_handles[i] = reduce_tensor(buf)
            copy_streams[i] = torch.cuda.Stream(device=f"cuda:{i}")
        # The bucket is packed on the first weight's GPU, which need not be one
        # of the engine's.
        if device.index not in copy_streams:
            copy_streams[device.index] = torch.cuda.Stream(device=device)
        logger.info(
            f"load_weights_via_ipc: allocated {num_gpus} per-GPU IPC "
            f"buffers ({bucket_size / (1 << 20):.1f} MiB each)"
        )
    else:
        # Single-GPU: use the primary buffer's IPC handle
        ipc_handle = reduce_tensor(buffer)

    started = False
    completed = False
    first_bucket = True
    _check_weight_scope(scope)
    command = "update_weights_ipc"
    if scope == "draft" and expected_names is None:
        raise ValueError("draft IPC weight load requires expected_names")
    try:
        import itertools

        all_weights = itertools.chain([(name, tensor)], weights_iter)

        offset = 0
        bucket_meta: dict = {}

        for name, tensor in all_weights:
            tensor = tensor.contiguous()
            if not tensor.is_cuda:
                tensor = tensor.to(device)
            tensor_nbytes = tensor.nbytes

            # If this tensor would overflow the current bucket, flush first
            if bucket_meta and offset + tensor_nbytes > bucket_size:
                torch.cuda.synchronize(device)
                started = True
                if use_per_gpu:
                    _relay_to_every_gpu(buffer[:offset], per_gpu_buffers, copy_streams)
                    core_mgr.broadcast_utility_command_sync(
                        command,
                        ipc_handle=None,
                        ipc_handles=per_gpu_ipc_handles,
                        bucket_meta=bucket_meta,
                        is_last=False,
                        **_scope_metadata(
                            scope,
                            expected_names,
                            first_bucket=first_bucket,
                            joint_draft_pending=joint_draft_pending,
                        ),
                    )
                else:
                    core_mgr.broadcast_utility_command_sync(
                        command,
                        ipc_handle=ipc_handle,
                        bucket_meta=bucket_meta,
                        is_last=False,
                        **_scope_metadata(
                            scope,
                            expected_names,
                            first_bucket=first_bucket,
                            joint_draft_pending=joint_draft_pending,
                        ),
                    )
                first_bucket = False
                total_params += len(bucket_meta)
                bucket_meta = {}
                offset = 0

            assert tensor_nbytes <= bucket_size, (
                f"Weight '{name}' ({tensor.shape}, {tensor.dtype}) is "
                f"{tensor_nbytes / (1 << 20):.1f} MiB which exceeds "
                f"bucket_size_mb={bucket_size_mb}. Increase bucket_size_mb."
            )

            # Copy weight bytes into the GPU buffer (GPU→GPU, no CPU)
            buffer[offset : offset + tensor_nbytes].copy_(
                tensor.view(-1).view(torch.uint8), non_blocking=True
            )

            bucket_meta[name] = {
                "shape": tuple(tensor.shape),
                "dtype": str(tensor.dtype),
                "offset": offset,
                "nbytes": tensor_nbytes,
            }
            offset += tensor_nbytes

        # Flush remaining parameters
        if bucket_meta:
            torch.cuda.synchronize(device)
            started = True
            if use_per_gpu:
                _relay_to_every_gpu(buffer[:offset], per_gpu_buffers, copy_streams)
                core_mgr.broadcast_utility_command_sync(
                    command,
                    ipc_handle=None,
                    ipc_handles=per_gpu_ipc_handles,
                    bucket_meta=bucket_meta,
                    is_last=True,
                    **_scope_metadata(
                        scope,
                        expected_names,
                        first_bucket=first_bucket,
                        joint_draft_pending=joint_draft_pending,
                    ),
                )
            else:
                core_mgr.broadcast_utility_command_sync(
                    command,
                    ipc_handle=ipc_handle,
                    bucket_meta=bucket_meta,
                    is_last=True,
                    **_scope_metadata(
                        scope,
                        expected_names,
                        first_bucket=first_bucket,
                        joint_draft_pending=joint_draft_pending,
                    ),
                )
            first_bucket = False
            completed = True
            total_params += len(bucket_meta)

    finally:
        if started and not completed:
            _abort_weight_sync(core_mgr, command)
        del buffer
        del per_gpu_buffers
        del per_gpu_ipc_handles
        del copy_streams
        gc.collect()
        torch.cuda.ipc_collect()
        torch.cuda.empty_cache()

    elapsed = time.time() - start_time
    logger.info(
        f"load_weights_via_ipc: done – {total_params} params via CUDA IPC "
        f"in {elapsed:.2f}s"
    )
