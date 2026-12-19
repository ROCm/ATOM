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

ATOM_STORE_STAGING_L2=1 keeps a staged chunk in its slot after its put, until
the slot is reused (least recently used first): a load takes the chunks the
ring holds by a host-to-device copy and gets only the rest from the Store. A
slot a load reads is held from reuse until it is done (`reserve`).
"""

from __future__ import annotations

import ctypes
import logging
import mmap
import threading
from collections import Counter, OrderedDict, deque
from collections.abc import Callable
from typing import Any

import torch

from atom.kv_transfer.offload.kv_store.pool import Slot

logger = logging.getLogger("atom")

_GIB = 1 << 30
_ALIGN = 4096
ALLOCATORS = ("hip", "mlock", "anon")


def d2h_max_bytes() -> int:
    """The most HBM a rank holds packed and awaiting its D2H copy:
    ATOM_STORE_D2H_MAX_GIB_PER_RANK, and at most ATOM_STORE_D2H_MAX_HBM_FRAC
    of the device's memory where there is one."""
    from atom.utils import envs

    cap = int(envs.ATOM_STORE_D2H_MAX_GIB_PER_RANK * _GIB)
    if torch.cuda.is_available():
        total = torch.cuda.get_device_properties(torch.cuda.current_device())
        cap = min(cap, int(envs.ATOM_STORE_D2H_MAX_HBM_FRAC * total.total_memory))
    return cap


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
        l2: bool = False,
        put_threads: int = 2,
        verify_sample: int = 0,
    ) -> None:
        self.l2 = bool(l2)
        # ATOM_STORE_STAGING_VERIFY_SAMPLE: every Nth settled put is read back
        # into `scratch` (a slot kept out of use) and compared (0: off).
        self.verify_sample = max(0, int(verify_sample))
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
        # Idle slots, least recently used first: free, or (L2) still holding
        # a chunk a load may take (`_key_of`).
        self._idle: OrderedDict[int, Slot] = OrderedDict(
            (slot.index, slot) for slot in self._slots
        )
        self._out = 0
        self._quarantined = 0
        # ATOM_STORE_STAGING_L2: a slot's Store key, and the slot of a key.
        self._key_of: dict[int, str] = {}
        self._slot_of: dict[str, Slot] = {}
        # Loads reading a slot (`reserve`): it is not reused meanwhile.
        self._readers: Counter = Counter()
        self._retired: set[int] = set()
        # ATOM_STORE_WRITE_TRIGGER=evict_staged: slots staged and kept for a
        # later put or drop (`park`), by key, with when they were parked.
        self._parked: dict[str, tuple[Slot, float]] = {}
        self.scratch: Slot | None = None
        if self.verify_sample and len(self._idle) > 1:
            self.scratch = self._idle.popitem(last=True)[1]
        self._scratch_lock = threading.Lock()
        self._settled_puts = 0
        self._verify_warned: set[str] = set()
        self._lock = threading.Lock()
        self.stats: Counter = Counter()
        # sid -> [puts outstanding, failure or None, closed, on_done].
        self._requests: dict[Any, list] = {}
        self._work: deque = deque()
        self._wake = threading.Condition(self._lock)
        self._closed = False
        # ATOM_STORE_STAGING_PUT_THREADS puts in flight at once (the pending
        # bytes bound what they hold, `acquire_nowait`).
        self.put_threads = max(1, int(put_threads))
        self._threads = [
            threading.Thread(
                target=self._run, daemon=True, name=f"store-staging-put-{index}"
            )
            for index in range(self.put_threads)
        ]
        for thread in self._threads:
            thread.start()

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
            if len(self._idle) < count or self._out + count > self.pending_slots:
                self.stats["discarded_chunks"] += count
                return None
            slots = [self._idle.popitem(last=False)[1] for _ in range(count)]
            for slot in slots:
                slot.leased = True
                self._forget(slot)
            self._out += count
            return slots

    def release(self, slots: list[Slot]) -> None:
        with self._lock:
            self._release_locked(slots)

    def quarantine(self, slots: list[Slot], *, reason: str = "") -> None:
        """Out of use for good (a put that may still read them)."""
        with self._lock:
            self._out -= len(slots)
            self._quarantined += len(slots)
            for slot in slots:
                slot.leased = False
                self._forget(slot)
                self._retired.add(slot.index)
        logger.warning("Store staging: %d slots quarantined: %s", len(slots), reason)

    # -- L2: the chunks the ring still holds ---------------------------------
    def bind(self, slots: list[Slot], keys: list[str]) -> None:
        """`slots` (leased, filled) hold the chunks of `keys` (L2 only)."""
        if not self.l2:
            return
        with self._lock:
            for slot, key in zip(slots, keys, strict=True):
                old = self._slot_of.get(key)
                if old is not None and old is not slot:
                    self._key_of.pop(old.index, None)
                self._key_of[slot.index] = key
                self._slot_of[key] = slot

    def reserve(self, keys: list[str]) -> list[Slot | None]:
        """Per key the slot holding it, held from reuse until `unreserve`."""
        found: list[Slot | None] = []
        with self._lock:
            for key in keys:
                slot = self._slot_of.get(key)
                if slot is not None:
                    self._readers[slot.index] += 1
                    self._idle.pop(slot.index, None)
                found.append(slot)
        return found

    def unreserve(self, slots: list[Slot]) -> None:
        with self._lock:
            for slot in slots:
                self._readers[slot.index] -= 1
                if self._readers[slot.index]:
                    continue
                del self._readers[slot.index]
                if not slot.leased and slot.index not in self._retired:
                    self._idle[slot.index] = slot  # most recently used

    def _forget(self, slot: Slot) -> None:
        key = self._key_of.pop(slot.index, None)
        if key is not None and self._slot_of.get(key) is slot:
            del self._slot_of[key]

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

    # -- parked (ATOM_STORE_WRITE_TRIGGER=evict_staged) -------------------------
    def park(self, slots: list[Slot], keys: list[str], now: float) -> None:
        """`slots` (leased, filled) hold `keys`' chunks until `take_parked`
        or `drop_parked`; they stay out (counted pending) meanwhile."""
        with self._lock:
            for slot, key in zip(slots, keys, strict=True):
                old = self._parked.pop(key, None)
                if old is not None:
                    self._release_locked([old[0]])
                self._parked[key] = (slot, now)
                if self.l2:
                    self._key_of[slot.index] = key
                    self._slot_of[key] = slot
            self.stats["parked_chunks"] += len(slots)

    def take_parked(self, keys: list[str]) -> list[Slot | None]:
        """Per key its parked slot, now the caller's (still leased; it
        releases it), or None."""
        with self._lock:
            return [
                entry[0] if (entry := self._parked.pop(key, None)) else None
                for key in keys
            ]

    def drop_parked(self, keys: list[str]) -> int:
        """Release `keys`' parked slots (their bytes stay an L2 copy)."""
        with self._lock:
            slots = [entry[0] for key in keys if (entry := self._parked.pop(key, None))]
            self._release_locked(slots)
            return len(slots)

    def expire_parked(self, now: float, ttl_s: float) -> int:
        """Release slots parked `ttl_s` ago or earlier (no put or drop came)."""
        with self._lock:
            old = [key for key, (_s, at) in self._parked.items() if now - at > ttl_s]
            slots = [self._parked.pop(key)[0] for key in old]
            self._release_locked(slots)
            self.stats["parked_expired"] += len(slots)
            return len(slots)

    def _release_locked(self, slots: list[Slot]) -> None:
        for slot in slots:
            slot.leased = False
            if not self._readers[slot.index]:
                self._idle[slot.index] = slot
        self._out -= len(slots)

    # -- ATOM_STORE_STAGING_VERIFY_SAMPLE ----------------------------------------
    def verify_due(self) -> bool:
        """A put settled: whether it is one to read back."""
        if not self.verify_sample or self.scratch is None:
            return False
        with self._lock:
            self._settled_puts += 1
            return self._settled_puts % self.verify_sample == 0

    def verify(self, client: Any, key: str, slot: Slot, nbytes: int) -> None:
        """Read `key` back from the Store into `scratch` and compare it with
        `slot`, which still holds what was put (its put has not settled):
        verify_ok, verify_mismatch (logged once a key), verify_skipped (the
        scratch busy, or the get failed)."""
        if not self._scratch_lock.acquire(timeout=1.0):  # another thread's
            self.stats["verify_skipped"] += 1
            return
        try:
            scratch = self.scratch
            scratch.tensor.zero_()
            try:
                [code] = client.get([key], [scratch.ptr], [nbytes], tally="verify_")
            except Exception:  # noqa: BLE001  # counted, not raised
                code = -1
            if code != nbytes:
                self.stats["verify_skipped"] += 1
                return
            if torch.equal(scratch.tensor[:nbytes], slot.tensor[:nbytes]):
                self.stats["verify_ok"] += 1
                return
            self.stats["verify_mismatch"] += 1
            if key not in self._verify_warned and len(self._verify_warned) < 64:
                self._verify_warned.add(key)
                logger.warning(
                    "Store staging verify: %s read back differs from what was put",
                    key,
                )
        finally:
            self._scratch_lock.release()

    def pending(self) -> int:
        with self._lock:
            return self._out

    def close(self) -> None:
        threads = getattr(self, "_threads", None)
        if threads:
            with self._lock:
                self._closed = True
                self._wake.notify_all()
            for thread in threads:
                thread.join(timeout=5)
            self._threads = []
        for tensor, _keep in getattr(self, "_regions", ()):
            try:
                self._client.unregister(int(tensor.data_ptr()))
            except Exception as exc:  # noqa: BLE001  # best effort at shutdown
                logger.debug("Store staging: unregister failed: %r", exc)
        self._regions = []
