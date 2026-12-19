# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_STORE_STAGING_MODE=registered_host: a registered host (DDR) ring
the Store puts go out from.

A save packs a segment into the worker's HBM transfer slots as before, then
copies it device-to-host into ring slots and gives the HBM slots back at once:
the put runs from DDR on the ring's own thread, and the save's store terminal
is recorded when its puts settle. A full ring (no slot, or past its pending
bytes) discards the segment, counted (ATOM_STORE_PRESSURE_POLICY=discard_cache):
nothing waits for it.

The ring is several registrations of at most ATOM_STORE_STAGING_MR_GIB each
(one huge registration fails on some NICs). Its memory comes from an
allocator (ATOM_STORE_STAGING_ALLOCATOR): ``hip`` (pinned, hipHostMalloc via
torch), ``mlock`` (anonymous mmap, locked) or ``anon`` (anonymous mmap, not
locked: tests). One that fails falls back to the next; a registration that
fails leaves the worker without staging (`StagingUnavailable`), logged once:
the save path is then unchanged.
"""

from __future__ import annotations

import ctypes
import logging
import mmap
import threading
from collections import Counter, deque
from collections.abc import Callable
from typing import Any

import torch

from atom.kv_transfer.offload.kv_store.pool import Slot

logger = logging.getLogger("atom")

_GIB = 1 << 30
_ALIGN = 4096
ALLOCATORS = ("hip", "mlock", "anon")


class StagingUnavailable(RuntimeError):
    """The ring could not be allocated or registered."""


def _allocate(kind: str, nbytes: int) -> tuple[torch.Tensor, Any]:
    """`nbytes` of host memory by `kind`; the tensor and what keeps it."""
    if kind == "hip":
        tensor = torch.empty((nbytes,), dtype=torch.uint8, pin_memory=True)
        return tensor, None
    mapped = mmap.mmap(-1, nbytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    tensor = torch.frombuffer(mapped, dtype=torch.uint8)
    if kind == "mlock":
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.mlock(ctypes.c_void_p(int(tensor.data_ptr())), ctypes.c_size_t(nbytes)):
            errno = ctypes.get_errno()
            del tensor
            mapped.close()
            raise OSError(errno, "mlock failed")
    return tensor, mapped


class HostStagingRing:
    """Chunk slots over registered host memory, and the thread the puts
    from them run on."""

    def __init__(
        self,
        *,
        client: Any,
        chunk_bytes: int,
        total_bytes: int,
        pending_bytes: int,
        mr_bytes: int = _GIB,
        allocator: str = "hip",
    ) -> None:
        self.chunk_bytes = int(chunk_bytes)
        self.slot_stride = -(-self.chunk_bytes // _ALIGN) * _ALIGN
        per_mr = max(1, int(mr_bytes) // self.slot_stride)
        slots_total = max(1, int(total_bytes) // self.slot_stride)
        self.pending_slots = max(1, int(pending_bytes) // self.slot_stride)
        order = (
            list(ALLOCATORS[ALLOCATORS.index(allocator) :])
            if allocator in (ALLOCATORS)
            else list(ALLOCATORS)
        )
        self._regions: list[tuple[torch.Tensor, Any]] = []
        self._slots: list[Slot] = []
        self.allocator = None
        self._client = client
        left = slots_total
        try:
            while left > 0:
                count = min(per_mr, left)
                nbytes = count * self.slot_stride
                tensor, keep = self._allocate_one(order, nbytes)
                base = int(tensor.data_ptr())
                if client.register(base, nbytes) is False:
                    raise StagingUnavailable(
                        f"registering a {nbytes}-byte staging region failed"
                    )
                self._regions.append((tensor, keep))
                for index in range(count):
                    view = tensor[
                        index * self.slot_stride : index * self.slot_stride
                        + self.chunk_bytes
                    ]
                    self._slots.append(Slot("staging", len(self._slots), view))
                left -= count
        except StagingUnavailable:
            self.close()
            raise
        except Exception as exc:  # any allocation or registration
            self.close()
            raise StagingUnavailable(f"staging ring: {exc!r}") from exc
        self._free: deque[Slot] = deque(self._slots)
        self._out = 0
        self._quarantined = 0
        self._lock = threading.Lock()
        self.stats: Counter = Counter()
        # sid -> [puts outstanding, failure or None, closed, on_done].
        self._requests: dict[Any, list] = {}
        self._work: deque = deque()
        self._wake = threading.Condition(self._lock)
        self._closed = False
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="store-staging-put"
        )
        self._thread.start()

    def _allocate_one(self, order: list[str], nbytes: int):
        last = None
        for kind in order:
            try:
                allocated = _allocate(kind, nbytes)
            except Exception as exc:  # noqa: BLE001  # the next allocator
                last = exc
                continue
            self.allocator = kind
            return allocated
        raise StagingUnavailable(f"no staging allocator succeeded: {last!r}")

    # -- slots -----------------------------------------------------------------
    @property
    def capacity(self) -> int:
        return len(self._slots)

    def acquire_nowait(self, count: int) -> list[Slot] | None:
        """`count` slots now, or None (full, or past the pending bound):
        the caller discards rather than waits."""
        with self._lock:
            if len(self._free) < count or self._out + count > self.pending_slots:
                self.stats["discarded_chunks"] += count
                return None
            slots = [self._free.popleft() for _ in range(count)]
            for slot in slots:
                slot.leased = True
            self._out += count
            return slots

    def release(self, slots: list[Slot]) -> None:
        with self._lock:
            for slot in slots:
                slot.leased = False
                self._free.append(slot)
            self._out -= len(slots)

    def quarantine(self, slots: list[Slot], *, reason: str = "") -> None:
        """Out of use for good (a put that may still read them)."""
        with self._lock:
            self._out -= len(slots)
            self._quarantined += len(slots)
        logger.warning("Store staging: %d slots quarantined: %s", len(slots), reason)

    # -- puts ------------------------------------------------------------------
    def begin(self, key: Any, on_done: Callable[[str | None], None]) -> None:
        """A save starts: `on_done(failure)` once it is closed and its puts
        settled (None: all stored)."""
        with self._lock:
            self._requests[key] = [0, None, False, on_done]

    def submit(self, key: Any, put: Callable[[], str | None]) -> None:
        """Run `put` (returns a failure, or None) on the ring's thread."""
        with self._lock:
            self._requests[key][0] += 1
            self._work.append((key, put))
            self._wake.notify()

    def close_request(self, key: Any, failure: str | None) -> None:
        """No more puts for `key`; `failure` is the save's own."""
        with self._lock:
            entry = self._requests[key]
            entry[2] = True
            if failure is not None and entry[1] is None:
                entry[1] = failure
        self._maybe_done(key)

    def abandon(self, key: Any) -> None:
        """`key`'s save raised (its terminal reported elsewhere): its puts
        settle, nothing is called for it."""
        with self._lock:
            entry = self._requests.get(key)
            if entry is None:
                return
            entry[2], entry[3] = True, lambda _failure: None
        self._maybe_done(key)

    def _maybe_done(self, key: Any) -> None:
        with self._lock:
            entry = self._requests.get(key)
            if entry is None or entry[0] or not entry[2]:
                return
            del self._requests[key]
        entry[3](entry[1])

    def _run(self) -> None:
        while True:
            with self._lock:
                while not self._work and not self._closed:
                    self._wake.wait()
                if self._closed and not self._work:
                    return
                key, put = self._work.popleft()
            try:
                failure = put()
            except Exception as exc:  # noqa: BLE001  # the save fails, reported
                failure = f"a staged put raised {exc!r}"
            with self._lock:
                entry = self._requests[key]
                entry[0] -= 1
                if failure is not None and entry[1] is None:
                    entry[1] = failure
                self.stats["puts"] += 1
            self._maybe_done(key)

    def pending(self) -> int:
        with self._lock:
            return self._out

    def close(self) -> None:
        if getattr(self, "_thread", None) is not None:
            with self._lock:
                self._closed = True
                self._wake.notify_all()
            self._thread.join(timeout=5)
            self._thread = None
        for tensor, _keep in getattr(self, "_regions", ()):
            try:
                self._client.unregister(int(tensor.data_ptr()))
            except Exception as exc:  # noqa: BLE001  # best effort at shutdown
                logger.debug("Store staging: unregister failed: %r", exc)
        self._regions = []
