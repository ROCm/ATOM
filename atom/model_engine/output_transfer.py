# SPDX-License-Identifier: MIT
"""Runner-owned FIFO transfers with reusable pinned storage."""

import weakref
from collections import deque
from typing import Protocol

import torch


class HostReady(Protocol):
    """Synchronization handle after which a host-mirrored view is readable."""

    def synchronize(self) -> None: ...


# Lets a producer that already writes a step output to pinned host memory (e.g. the
# gfx1250 single-launch step) skip the per-step device-to-host copy.
# A step output also written to host memory: id(tensor) -> (weak ref to the
# tensor, host view, ready handle after which the view is readable). Keyed by id, not
# by the tensor: a tensor's ``==`` is elementwise, so it cannot be a dict key.
# An entry is dropped when its tensor is collected; an unregistered tensor is
# copied D2H as usual.
_HOST_MIRRORS: dict[int, tuple] = {}


def _drop_host_mirror(key: int) -> None:
    _HOST_MIRRORS.pop(key, None)


def attach_host_mirror(
    tensor: torch.Tensor, host_view: torch.Tensor, host_ready: HostReady
) -> torch.Tensor:
    """Declare ``host_view`` (readable after ``host_ready.synchronize()``) the host copy of ``tensor``."""
    key = id(tensor)
    _HOST_MIRRORS[key] = (weakref.ref(tensor), host_view, host_ready)
    weakref.finalize(tensor, _drop_host_mirror, key)
    return tensor


def host_mirror(tensor) -> tuple[torch.Tensor, HostReady] | None:
    """``(host_view, host_ready)`` when ``tensor`` has a host mirror, else None."""
    entry = _HOST_MIRRORS.get(id(tensor))
    if entry is None or entry[0]() is not tensor:
        return None
    return entry[1], entry[2]


class _D2HSlot:
    def __init__(self, capacity: int, dtype: torch.dtype):
        self.buffer = torch.empty(capacity, dtype=dtype, device="cpu", pin_memory=True)
        self.buffer_array = self.buffer.numpy()
        self.copy_done = torch.cuda.Event()
        self.shape = None
        # (host_view, host_ready) when the source has a host mirror: no D2H copy is made.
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
    ) -> torch.cuda.Event | None:
        """Enqueue a copy after ready, or after the caller's current stream;
        -> its ``copy_done``, valid until the copy is received: what a writer
        of ``source`` waits on where the source is a fixed address (``None``
        for a host-mirrored tensor, which enqueues no D2H copy)."""
        if source.numel() > self.capacity:
            raise ValueError(
                f"D2H shape {tuple(source.shape)} exceeds capacity {self.capacity}"
            )
        slot = self._free.pop() if self._free else None
        if slot is None or slot.buffer.dtype != source.dtype:
            slot = _D2HSlot(self.capacity, source.dtype)
        slot.set_shape_from(source)
        # Host mirror: read in place after its ready handle, no D2H copy; the
        # slot is still queued so results stay in FIFO order.
        slot.host = host_mirror(source)
        if slot.host is not None:
            slot.source = source
            self._pending.append(slot)
            # no D2H copy is enqueued, so a writer of `source` has nothing to wait on
            return None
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
        output = self._read(slot)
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
        return self._read(self._pending[0])

    def _read(self, slot):
        """``slot``'s output once it is readable: after the mirror's ready handle for a
        mirrored slot (read in place), after the copy event otherwise."""
        if slot.host is not None:
            slot.host[1].synchronize()
            return self._copy_output(slot.host[0].numpy())
        slot.copy_done.synchronize()
        return self._copy_output(slot.array_view)

    def drain(self) -> None:
        """Wait for every pending transfer, then drop its output and source."""
        while self._pending:
            slot = self._pending[0]
            # Mirrored slots have no copy in flight; wait on the mirror's ready handle.
            (slot.copy_done if slot.host is None else slot.host[1]).synchronize()
            slot.source = None
            self._pending.popleft()
            self._free.append(slot)

    @staticmethod
    def _copy_output(array):
        return array.copy()
