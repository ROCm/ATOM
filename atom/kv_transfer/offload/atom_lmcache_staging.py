# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

"""Staging-buffer helpers for the ATOM LMCache GPU connector."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import torch


def memory_object_as_uint8(memory_obj: Any, nbytes: int) -> torch.Tensor:
    """The leading `nbytes` of a LMCache MemoryObj as a flat uint8 view.

    Shared by every ATOM offload connector (dense block, K3 staging, state
    tier): each transfers raw bytes, so all validate the MemoryObj the same
    way. Kept here -- the connectors' common aiter-free dependency -- so the
    check lives once instead of byte-identically in each.
    """
    tensor = getattr(memory_obj, "tensor", None)
    if tensor is None and hasattr(memory_obj, "get_tensor"):
        tensor = memory_obj.get_tensor(0)
    if tensor is None:
        raise RuntimeError("ATOM LMCache connector: invalid MemoryObj tensor")
    if tensor.dtype != torch.uint8:
        raise TypeError(
            "ATOM LMCache connector: MemoryObj tensor must be uint8, "
            f"got {tensor.dtype}"
        )
    if not tensor.is_contiguous():
        raise RuntimeError("ATOM LMCache connector: MemoryObj tensor not contiguous")
    flat = tensor.reshape(-1)
    if int(flat.numel()) < int(nbytes):
        raise ValueError(
            "ATOM LMCache connector: MemoryObj tensor is too small "
            f"for {nbytes} bytes; got {int(flat.numel())}"
        )
    return flat[: int(nbytes)]


class _NullCtx:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False


class _StagingBuffer:
    def __init__(self, use_cuda: bool) -> None:
        self.tensor: torch.Tensor | None = None
        self.ready_event = None
        self.free_event = None
        self.free_event_valid = False
        if use_cuda:
            self.ready_event = torch.cuda.Event(blocking=False)
            self.free_event = torch.cuda.Event(blocking=False)


class _ThreadTransferState:
    def __init__(
        self,
        device: torch.device,
        use_cuda: bool,
        compute_stream_provider: Callable[[], Any] | None = None,
    ) -> None:
        self.device = device
        self._pack_stream = None
        self._copy_stream = None
        self._dma_stream = None
        # A connector that stages on the forward's stream (`compute_stream_provider`:
        # the Mooncake Store) runs both legs on it, so offload kernels never run
        # concurrently with forward kernels; `run_staged_pipeline` then skips the
        # cross-stream handshake entirely. Anyone else gets side streams.
        self._provider = compute_stream_provider
        self._pinned_stream = (
            compute_stream_provider() if use_cuda and compute_stream_provider else None
        )
        if use_cuda and self._pinned_stream is None:
            with torch.cuda.device(device):
                self._pack_stream = torch.cuda.Stream()
                self._copy_stream = torch.cuda.Stream()
        self.staging_buffer = _StagingBuffer(use_cuda)

    def begin_transfer(self) -> None:
        """Pin the stream this transfer stages on. A runner that picks a stream
        per forward (the disaggregated prefill pool) may move on while a transfer
        runs; the block-ID upload, both stages, the callbacks and the final fence
        must all use one stream, so the switch happens only here, between
        completed transfers."""
        if self._pinned_stream is not None:
            self._pinned_stream = self._provider() or self._pinned_stream

    @property
    def dma_stream(self):
        """The stream for a leg that is only a DMA copy (device -> pinned host).

        A state that follows the forward's stream keeps its kernels there, but a
        copy does not need the forward's queue: queued behind the forward it
        holds every later forward kernel for the copy's PCIe time (a 64 MiB
        save window can block them for its whole transfer), and on a side stream
        the copy engine moves it
        while the forward computes. The copy takes no CU, so it cannot hold
        CUs a persistent forward kernel waits for (the deadlock
        ``STAGES_ON_FORWARD_STREAM`` guards against is of offload *kernels*).
        A state with side streams of its own keeps ``copy_stream``.
        """
        if self._pinned_stream is None:
            return self._copy_stream
        if self._dma_stream is None:
            with torch.cuda.device(self.device):
                self._dma_stream = torch.cuda.Stream()
        return self._dma_stream

    @property
    def pack_stream(self):
        return self._pack_stream if self._pinned_stream is None else self._pinned_stream

    @property
    def copy_stream(self):
        return self._copy_stream if self._pinned_stream is None else self._pinned_stream

    def stream_ctx(self, stream):
        if stream is None:
            return _NullCtx()
        return torch.cuda.stream(stream)


@dataclass(frozen=True)
class _PipelineStage:
    """One leg of the event-synchronized staging pipeline."""

    stream: Any
    run: Callable[[Any, torch.Tensor], None]


def append_aligned(values: list[int], part: Iterable[int]) -> slice:
    """Append int64 ``part`` from a 16-byte boundary on; returns where it is.

    For metadata one upload carries and each launch reads a slice of. Triton
    specializes a launch on its pointers' 16-byte alignment, so a slice 8 bytes
    off builds a second kernel variant at its first launch, on a load or save
    thread while serving. The padding is never read.
    """
    values.extend([0] * (len(values) % 2))
    start = len(values)
    values.extend(part)
    return slice(start, len(values))


def fence_submitted_work(stream) -> None:
    """Wait for this submission point without draining later forward work.

    Keep the host wait: a device wait on a side stream can deadlock with
    persistent compute kernels. Recovery still fences whole affected streams.
    """
    completion = torch.cuda.Event(blocking=False)
    completion.record(stream)
    completion.synchronize()


def run_staged_pipeline(
    state: _ThreadTransferState,
    groups: Sequence[Any],
    *,
    stage_a: _PipelineStage,
    stage_b: _PipelineStage,
    ensure_buffer: Callable[[_StagingBuffer, int], torch.Tensor],
    group_nbytes: Callable[[Any], int],
    release_buffer: Callable[[_StagingBuffer], None] | None = None,
    recover_buffer: (
        Callable[[_StagingBuffer, _PipelineStage, _PipelineStage], bool] | None
    ) = None,
    stage_b_enqueued: Callable[[Any, Any], None] | None = None,
    host_wait_free: bool = False,
) -> None:
    """Drive a two-stream staging pipeline with explicit recovery ownership.

    ``host_wait_free`` gates the reuse of the staging buffer by a host wait on
    the free event instead of a device wait on stage A's stream.

    ``recover_buffer`` runs after any stage error and returns whether both
    streams were fenced successfully. An unfenced buffer is never released;
    the caller can quarantine it from the recovery callback.
    """

    staging_buffer = state.staging_buffer
    # One stream orders the two stages by itself, so the handshake around them
    # is a no-op -- but only semantically. Each of the four calls still enters
    # the GPU runtime, and each of those releases the GIL and has to take it
    # back; with a model co-resident that is about an interpreter switch
    # interval apiece, charged per staging group. Skipping them is what makes
    # the single-stream mode cheaper than the two-stream one, rather than
    # merely differently ordered.
    fenced = stage_a.stream is not stage_b.stream
    used_buffer = False
    buffer_safe_to_release = True
    try:
        for group in groups:
            if fenced and staging_buffer.free_event_valid:
                if host_wait_free:
                    # The save thread waits for the previous group's copy; a
                    # device wait would hold stage A's stream (the forward's)
                    # for the copy's duration.
                    staging_buffer.free_event.synchronize()
                else:
                    stage_a.stream.wait_event(staging_buffer.free_event)
            with state.stream_ctx(stage_a.stream):
                # ``ensure_buffer`` may allocate device storage. Allocate it on
                # the first consumer stream so a caching allocator cannot
                # reuse storage whose previous default-stream user is still
                # running and then let this side stream overwrite it early.
                device_buf = ensure_buffer(staging_buffer, group_nbytes(group))
                used_buffer = True
                stage_a.run(group, device_buf)
            if fenced:
                staging_buffer.ready_event.record(stage_a.stream)
                stage_b.stream.wait_event(staging_buffer.ready_event)
            with state.stream_ctx(stage_b.stream):
                stage_b.run(group, device_buf)
            if fenced:
                staging_buffer.free_event.record(stage_b.stream)
                # Only ever true when an event was actually recorded: a stale
                # event must never gate a later transfer.
                staging_buffer.free_event_valid = True
            if stage_b_enqueued is not None:
                stage_b_enqueued(group, stage_b.stream)
        fence_submitted_work(stage_b.stream)
    except Exception:
        buffer_safe_to_release = bool(
            recover_buffer is not None
            and recover_buffer(staging_buffer, stage_a, stage_b)
        )
        if buffer_safe_to_release:
            staging_buffer.free_event_valid = False
        raise
    finally:
        if used_buffer and buffer_safe_to_release and release_buffer is not None:
            release_buffer(staging_buffer)
