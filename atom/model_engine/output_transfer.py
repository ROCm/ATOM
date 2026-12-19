# SPDX-License-Identifier: MIT
"""Runner-owned FIFO transfers with reusable pinned storage."""

from collections import deque
from typing import Protocol, runtime_checkable

import torch


@runtime_checkable
class HostMirrored(Protocol):
    """A step output also written to host memory: ``host_view`` is readable once ``host_ready`` completes."""

    host_view: torch.Tensor
    host_ready: torch.cuda.Event


def attach_host_mirror(
    tensor: torch.Tensor, host_view: torch.Tensor, host_ready: torch.cuda.Event
) -> torch.Tensor:
    """Declare ``host_view`` (readable after ``host_ready``) the host copy of ``tensor``."""
    tensor.host_view = host_view
    tensor.host_ready = host_ready
    return tensor


def host_mirror(tensor) -> tuple[torch.Tensor, torch.cuda.Event] | None:
    """``(host_view, host_ready)`` when ``tensor`` carries a host mirror, else None."""
    view = getattr(tensor, "host_view", None)
    if view is None:
        return None
    return view, tensor.host_ready


class _D2HSlot:
    def __init__(self, capacity: int, dtype: torch.dtype):
        self.buffer = torch.empty(capacity, dtype=dtype, device="cpu", pin_memory=True)
        self.buffer_array = self.buffer.numpy()
        self.copy_done = torch.cuda.Event()
        self.shape = None
        self.host = None
        # The tensor being copied, held until copy_done has been waited on.
        self.source: torch.Tensor | None = None

    def set_shape_from(self, source: torch.Tensor) -> None:
        # Cache only the current views; changing batch size keeps the allocation.
        if self.shape != source.shape:
            self.shape = source.shape
            count = source.numel()
            self.tensor_view = self.buffer[:count].view(self.shape)
            self.array_view = self.buffer_array[:count].reshape(self.shape)


class D2HQueue:
    """Fixed-capacity slots, reused after their outputs have been received.

    Capacity counts tensor elements per slot. Only the owning runner thread
    sends and receives. Subclasses customize _copy_output to detach their NumPy
    outputs from pinned storage.

    Each slot holds its source until the copy is known to have completed. The
    caching allocator does not see the side-stream read, so a source the caller
    drops (e.g. the sampler's fresh verdict) would otherwise go to the next
    default-stream allocation before a late copy runs, and the host would
    receive the next step's data. Under MTP a stale bonus count becomes
    num_accepted_tokens, which the GDN conv kernel adds to the state offset
    unchecked.
    """

    def __init__(self, capacity: int, stream: torch.cuda.Stream):
        self.capacity = capacity
        self.stream = stream
        self._free: list[_D2HSlot] = []
        self._pending: deque[_D2HSlot] = deque()

    def send(
        self, source: torch.Tensor, *, ready: torch.cuda.Event | None = None
    ) -> torch.cuda.Event:
        """Enqueue a copy after ready, or after the caller's current stream;
        -> its ``copy_done``, valid until the copy is received: what a writer
        of ``source`` waits on where the source is a fixed address."""
        if source.numel() > self.capacity:
            raise ValueError(
                f"D2H shape {tuple(source.shape)} exceeds capacity {self.capacity}"
            )
        slot = self._free.pop() if self._free else None
        if slot is None or slot.buffer.dtype != source.dtype:
            slot = _D2HSlot(self.capacity, source.dtype)
        slot.set_shape_from(source)
        # Host mirror: read in place, no D2H.
        slot.host = host_mirror(source)
        if slot.host is not None:
            slot.source = source
            self._pending.append(slot)
            return
        producer = torch.cuda.current_stream() if ready is None else None
        with torch.cuda.stream(self.stream):
            if ready is None:
                self.stream.wait_stream(producer)
            else:
                ready.wait(stream=self.stream)
            slot.tensor_view.copy_(source, non_blocking=True)
            slot.copy_done.record(self.stream)
        slot.source = source
        self._pending.append(slot)
        return slot.copy_done

    def receive(self):
        """Wait for the oldest transfer and return an independently owned output."""
        if not self._pending:
            return None
        slot = self._pending[0]
        if slot.host is not None:
            slot.host[1].synchronize()
            output = self._copy_output(slot.host[0].numpy())
        else:
            slot.copy_done.synchronize()
            output = self._copy_output(slot.array_view)
        # The copy has completed; only now may the allocator reuse the source.
        slot.source = None
        self._pending.popleft()
        self._free.append(slot)
        return output

    def peek(self):
        """The oldest transfer's output, as ``receive`` returns it, left
        queued for the ``receive`` that consumes it."""
        if not self._pending:
            return None
        slot = self._pending[0]
        slot.copy_done.synchronize()
        return self._copy_output(slot.array_view)

    def drain(self) -> None:
        """Wait for every pending transfer, then drop its output and source."""
        while self._pending:
            slot = self._pending[0]
            (slot.copy_done if slot.host is None else slot.host[1]).synchronize()
            slot.source = None
            self._pending.popleft()
            self._free.append(slot)

    @staticmethod
    def _copy_output(array):
        return array.copy()
