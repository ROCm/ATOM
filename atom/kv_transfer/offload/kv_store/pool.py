# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The registered memory every store transfer of one worker goes through.

One allocation, registered with the store client once, cut into chunk-sized
slots in two regions: ``save`` (GPU pack -> slot -> put) and ``load`` (get ->
slot -> GPU unpack). A slot holds bytes only while a transfer is in flight;
nothing is cached here. Each slot exposes ``.tensor``, a contiguous uint8 view
of exactly one chunk, so the block GPU connector copies to and from it as it
would any staged object.

The allocation sits on the worker's GPU: the store's transport (an RDMA NIC,
a server's HIP IPC mapping) reads and writes the HBM directly, and the copies
on either side of it are device-to-device. A backend subclasses
:class:`TransferSlotPool` to name itself in logs and errors.
"""

from __future__ import annotations

import logging
import threading
from collections import deque
from itertools import pairwise
from typing import Any

import torch

logger = logging.getLogger("atom")

REGIONS = ("save", "load")
# A slot starts on a page; the pool's base on a huge page, so a registration
# split into pieces (a transport's registration-size limit) never cuts one.
_SLOT_ALIGN = 4096
_BASE_ALIGN = 2 << 20
# A region's usable slots make at least this many windows, however few threads
# share it: when one transfer never settles and its slots are quarantined, the
# rest of the region keeps working.
_MIN_WINDOWS_PER_REGION = 4

# Backing memory of closed pools with a quarantined or still-leased slot. Kept
# registered and referenced for the life of the process: a late store transfer
# or GPU copy then lands in memory nothing else is given. Each closed pool adds
# at most one entry; a healthy device and fabric add none.
_UNSETTLED_ALLOCATIONS: list[torch.Tensor] = []


class SlotPoolExhausted(RuntimeError):
    """A region has fewer usable slots than a request needs.

    Not worth waiting for: a quarantined slot never returns.
    """


class Slot:
    """One chunk-sized piece of the registered pool."""

    __slots__ = ("index", "leased", "ptr", "region", "tensor")

    def __init__(self, region: str, index: int, tensor: torch.Tensor) -> None:
        self.region = region
        self.index = index
        # Exactly one chunk's bytes; `memory_object_as_uint8` accepts it as is.
        self.tensor = tensor
        self.ptr = int(tensor.data_ptr())
        self.leased = False

    def __repr__(self) -> str:
        return f"Slot({self.region}#{self.index}@{self.ptr:#x})"


def _round_up(value: int, multiple: int) -> int:
    return -(-int(value) // multiple) * multiple


def pool_allocation_bytes(save_bytes: int, load_bytes: int) -> int:
    """The GPU bytes a pool of these regions allocates, whatever its chunk size.

    Both regions whole, and room to put the base on a huge page. The worker
    reserves exactly this from the KV budget before the KV cache is sized,
    when no chunk size is known yet (``kv_budget_reserve_bytes``).
    """
    return int(save_bytes) + int(load_bytes) + _BASE_ALIGN


class TransferSlotPool:
    """Chunk slots of one registered allocation, handed out per transfer window.

    ``acquire`` blocks until a region has the slots free; a caller asking for
    more than the region can hand out (``quarantine`` shrinks it) gets
    :class:`SlotPoolExhausted` instead of waiting. Callers that keep their
    requests within ``window(region, threads)`` and release one window before
    asking for the next never wait on each other for long, and never deadlock.
    ``acquire_run`` never waits: it hands out what is free now, as one run.
    """

    # How logs name the backend, and the prefix of its pool size settings.
    LABEL = "KV store offload"
    SETTING_PREFIX = ""

    def __init__(
        self,
        *,
        device: torch.device | str,
        chunk_bytes: int,
        save_bytes: int,
        load_bytes: int,
        client: Any,
    ) -> None:
        self.device = torch.device(device)
        self.chunk_bytes = int(chunk_bytes)
        if self.chunk_bytes <= 0:
            raise ValueError("transfer pool chunk size must be positive")
        self.slot_stride = _round_up(self.chunk_bytes, _SLOT_ALIGN)
        capacity = {
            "save": int(save_bytes) // self.slot_stride,
            "load": int(load_bytes) // self.slot_stride,
        }
        for region, knob in (
            ("save", f"{self.SETTING_PREFIX}save_pool_mib"),
            ("load", f"{self.SETTING_PREFIX}load_pool_mib"),
        ):
            if capacity[region] < 1:
                raise ValueError(
                    f"{knob} is smaller than one {self.chunk_bytes}-byte chunk "
                    f"(slot stride {self.slot_stride})"
                )
        self._capacity = capacity
        self.nbytes = (capacity["save"] + capacity["load"]) * self.slot_stride
        # The slots use `nbytes` of it; the rest of a region short of a whole
        # slot stays unused.
        backing = torch.empty(
            (pool_allocation_bytes(save_bytes, load_bytes),),
            dtype=torch.uint8,
            device=self.device,
        )
        offset = (-int(backing.data_ptr())) % _BASE_ALIGN
        self._backing = backing
        self._buffer = backing[offset : offset + self.nbytes]
        self.base_ptr = int(self._buffer.data_ptr())
        # Register before any slot is handed out: a put from an unregistered
        # address fails every time.
        client.register(self.base_ptr, self.nbytes)
        self._client = client
        self._slots: dict[str, list[Slot]] = {}
        position = 0
        for region in REGIONS:
            slots = []
            for index in range(capacity[region]):
                view = self._buffer[position : position + self.chunk_bytes]
                slots.append(Slot(region, index, view))
                position += self.slot_stride
            self._slots[region] = slots
        self._free = {region: deque(self._slots[region]) for region in REGIONS}
        # Slots out of use for good, per region; see `quarantine`.
        self._quarantined = dict.fromkeys(REGIONS, 0)
        # Regions whose every slot is quarantined, reported once.
        self._exhausted: set[str] = set()
        self._cond = threading.Condition()
        self._closed = False
        # Bumped by every release and quarantine; see `wait_for_release`.
        self._releases = 0

    def holding(self) -> threading.Condition:
        """The pool's lock, re-entrant: no slot is acquired while it is held."""
        return self._cond

    # -- geometry ----------------------------------------------------------
    def capacity(self, region: str) -> int:
        """Slots the region was built with."""
        return self._capacity[self._region(region)]

    def usable(self, region: str) -> int:
        """Slots the region can hand out: capacity minus quarantined."""
        region = self._region(region)
        with self._cond:
            return self._capacity[region] - self._quarantined[region]

    def quarantined(self, region: str) -> int:
        """Slots of the region out of use for good."""
        region = self._region(region)
        with self._cond:
            return self._quarantined[region]

    def free_count(self, region: str) -> int:
        """Slots of the region free right now: a snapshot (stats and tests)."""
        region = self._region(region)
        with self._cond:
            return len(self._free[region])

    def window(self, region: str, n_threads: int) -> int:
        """Slots one of ``n_threads`` threads may hold at once in ``region``.

        At most a quarter of the usable slots, however few threads there are
        (see ``_MIN_WINDOWS_PER_REGION``).
        """
        shares = max(_MIN_WINDOWS_PER_REGION, int(n_threads))
        return max(1, self.usable(region) // shares)

    # -- lifecycle of a slot --------------------------------------------
    def acquire(self, region: str, n: int) -> list[Slot]:
        """Take ``n`` slots of ``region``, waiting until they are free.

        Raises:
            ValueError: ``n`` is not positive or exceeds the region.
            SlotPoolExhausted: Quarantine leaves the region fewer than ``n``.
            RuntimeError: The pool is closed.
        """
        region = self._region(region)
        n = int(n)
        if n <= 0 or n > self._capacity[region]:
            raise ValueError(
                f"cannot acquire {n} slots of the {self._capacity[region]}-slot "
                f"{region} region"
            )
        with self._cond:
            while True:
                if self._closed:
                    raise RuntimeError("the transfer pool is closed")
                quarantined = self._quarantined[region]
                usable = self._capacity[region] - quarantined
                if n > usable:
                    raise SlotPoolExhausted(
                        f"the {region} region has {usable} usable slots of "
                        f"{self._capacity[region]} ({quarantined} quarantined); "
                        f"{n} requested"
                    )
                if len(self._free[region]) >= n:
                    slots = self._take_locked(region, n)
                    for slot in slots:
                        slot.leased = True
                    return slots
                # A release wakes this, and so does a quarantine, which can
                # leave the region too small for `n`.
                self._cond.wait()

    def acquire_run(self, region: str, n: int) -> list[Slot] | None:
        """At most ``n`` free slots of ``region`` that are one run, without
        waiting: the lowest run of ``n`` if there is one, else the longest free
        run; None when no slot is free.

        A caller that copies one run at a time in place then never waits while
        slots are free, however scattered they are, and never holds slots while
        it waits for more.

        Raises:
            ValueError: ``n`` is not positive.
            SlotPoolExhausted: Quarantine left the region no slot.
            RuntimeError: The pool is closed.
        """
        region = self._region(region)
        n = int(n)
        if n <= 0:
            raise ValueError(f"cannot acquire a run of {n} slots")
        with self._cond:
            if self._closed:
                raise RuntimeError("the transfer pool is closed")
            if self._quarantined[region] >= self._capacity[region]:
                raise SlotPoolExhausted(
                    f"every one of the {self._capacity[region]} {region} slots "
                    "is quarantined"
                )
            if not self._free[region]:
                return None
            slots = self._take_locked(region, n, one_run=True)
            for slot in slots:
                slot.leased = True
            return slots

    def try_acquire(
        self, region: str, n: int, *, run_only: bool = False
    ) -> list[Slot] | None:
        """``acquire`` without the wait: None unless ``n`` slots are free now,
        and with ``run_only`` unless ``n`` consecutive ones are. For a caller
        whose own leases (the deferred unpack's) are what it waits for, so it
        returns them itself between tries (`wait_for_release`).

        Raises as ``acquire`` does.
        """
        region = self._region(region)
        n = int(n)
        if n <= 0 or n > self._capacity[region]:
            raise ValueError(
                f"cannot acquire {n} slots of the {self._capacity[region]}-slot "
                f"{region} region"
            )
        with self._cond:
            if self._closed:
                raise RuntimeError("the transfer pool is closed")
            quarantined = self._quarantined[region]
            usable = self._capacity[region] - quarantined
            if n > usable:
                raise SlotPoolExhausted(
                    f"the {region} region has {usable} usable slots of "
                    f"{self._capacity[region]} ({quarantined} quarantined); "
                    f"{n} requested"
                )
            if len(self._free[region]) < n:
                return None
            slots = self._take_locked(region, n, run_only=run_only)
            if slots is None:
                return None
            for slot in slots:
                slot.leased = True
            return slots

    @property
    def releases(self) -> int:
        """Releases and quarantines so far: a mark for `wait_for_release`."""
        with self._cond:
            return self._releases

    def wait_for_release(self, timeout: float, since: int | None = None) -> bool:
        """Wait at most ``timeout`` seconds for a release or quarantine after
        mark ``since`` (``releases``; now if None); True if one came (or the
        pool closed)."""
        with self._cond:
            releases = self._releases if since is None else since
            return self._cond.wait_for(
                lambda: self._releases != releases or self._closed, timeout
            )

    def contiguous_view(self, slots: list[Slot]) -> torch.Tensor | None:
        """``slots`` as one chunk-major buffer, or None when they are not one.

        Slots in index order whose bytes follow one another with no padding
        between them -- a chunk size that is a page multiple, as every
        GLM-5.2 stage's is -- are a buffer the codec packs or unpacks in one
        call, with no staging copy.
        """
        if self.slot_stride != self.chunk_bytes:
            return None
        return self.strided_view(slots)

    def strided_view(self, slots: list[Slot]) -> torch.Tensor | None:
        """An ordered physical slot run, including inter-slot padding."""
        if not slots:
            return None
        first = slots[0]
        for slot in slots:
            owned = self._slots.get(slot.region, ())
            if (
                slot.index < 0
                or slot.index >= len(owned)
                or owned[slot.index] is not slot
            ):
                return None
        for previous, slot in pairwise(slots):
            if not self._follows(previous, slot):
                return None
        offset = first.ptr - self.base_ptr
        return self._buffer[
            offset : offset + (len(slots) - 1) * self.slot_stride + self.chunk_bytes
        ]

    def runs(self, slots: list[Slot]) -> list[list[Slot]]:
        """``slots`` in their order, cut wherever a slot does not follow the one
        before it: the fewest pieces ``strided_view`` takes whole. A load
        unpacks a window of scattered slots in place a piece at a time."""
        pieces: list[list[Slot]] = []
        for slot in slots:
            if pieces and self._follows(pieces[-1][-1], slot):
                pieces[-1].append(slot)
            else:
                pieces.append([slot])
        return pieces

    def _follows(self, previous: Slot, slot: Slot) -> bool:
        """Whether ``slot`` lies right after ``previous`` in one region."""
        return (
            slot.region == previous.region
            and slot.index == previous.index + 1
            and slot.ptr == previous.ptr + self.slot_stride
        )

    def release(self, slots: list[Slot]) -> None:
        """Return slots no GPU or store access can still touch."""
        if not slots:
            return
        with self._cond:
            for slot in slots:
                self._require_leased(slot)
                slot.leased = False
                self._free[slot.region].append(slot)
            self._releases += 1
            self._cond.notify_all()

    def quarantine(
        self, slots: list[Slot], *, reason: str = "last access unconfirmed"
    ) -> None:
        """Take slots out of use for good: their last GPU or store access is unconfirmed.

        Reusing one could let a late copy or store transfer of the old chunk
        land in, or read from, the next chunk's bytes. Nothing bounds how late
        that can come: a store may give up on a call without cancelling its
        transfer, or a call may raise while the store still copies. A healthy
        device and store never get here; an unhealthy one shrinks the pool
        instead of corrupting what passes through it, and `close` keeps the
        memory of a pool with quarantined slots.
        """
        if not slots:
            return
        with self._cond:
            for slot in slots:
                self._require_leased(slot)
                slot.leased = False
                self._quarantined[slot.region] += 1
            counts = dict(self._quarantined)
            exhausted = [
                region
                for region in REGIONS
                if counts[region] == self._capacity[region]
                and region not in self._exhausted
            ]
            self._exhausted.update(exhausted)
            self._releases += 1
            self._cond.notify_all()
        logger.warning(
            "%s: quarantined %d transfer slot(s) for good "
            "(%s); out of use now: save %d/%d, load %d/%d",
            self.LABEL,
            len(slots),
            reason,
            counts["save"],
            self._capacity["save"],
            counts["load"],
            self._capacity["load"],
        )
        for region in exhausted:
            logger.error(
                "%s: every %s slot of this worker is out of "
                "use; its %ss fail at once for good",
                self.LABEL,
                region,
                region,
            )

    def close(self) -> None:
        """Unregister the pool and drop its memory, if no access can still reach it.

        A quarantined slot, or one still leased, may yet be read or written by
        the store or by a GPU copy. Unregistering or freeing the memory under
        it would let that access reach memory the process hands out again, so
        such a pool stays registered and allocated for the life of the
        process (``_UNSETTLED_ALLOCATIONS``); the store client's own teardown
        then ends what it still has in flight.
        """
        with self._cond:
            if self._closed:
                return
            self._closed = True
            leased = sum(
                1 for slots in self._slots.values() for slot in slots if slot.leased
            )
            quarantined = sum(self._quarantined.values())
            self._cond.notify_all()
        try:
            if leased or quarantined:
                _UNSETTLED_ALLOCATIONS.append(self._backing)
                logger.warning(
                    "%s: closing the transfer pool with %d "
                    "quarantined and %d leased slot(s); its %d bytes stay "
                    "registered and allocated for the life of the process",
                    self.LABEL,
                    quarantined,
                    leased,
                    self.nbytes,
                )
            else:
                self._client.unregister(self.base_ptr)
        finally:
            self._slots = {region: [] for region in REGIONS}
            self._free = {region: deque() for region in REGIONS}
            self._buffer = None
            self._backing = None

    def _region(self, region: str) -> str:
        if region not in REGIONS:
            raise ValueError(f"unknown transfer pool region {region!r}")
        return region

    def _take_locked(
        self, region: str, n: int, *, one_run: bool = False, run_only: bool = False
    ) -> list[Slot] | None:
        """``n`` free slots of ``region`` in index order, one run if there is one.

        The lowest run of ``n`` consecutive slots, so a window is one buffer:
        ``contiguous_view`` when slots are unpadded, or ``strided_view`` (the
        run including inter-slot padding) for a codec that restores padded
        slots in place. Only a region that quarantine or other windows have
        broken up hands out scattered slots: a load unpacks them in place a
        run at a time (``runs``) where its codec can, a save stages them. With
        ``one_run`` it hands out the longest free run instead, fewer than
        ``n`` slots (``acquire_run``); with ``run_only`` it hands out none
        (None).
        """
        free = self._free[region]
        ordered = sorted(free, key=lambda slot: slot.index)
        chosen = None if run_only else ordered[:n]
        longest: list[Slot] = []
        run_start = 0
        for position in range(1, len(ordered) + 1):
            if (
                position == len(ordered)
                or ordered[position].index != ordered[position - 1].index + 1
            ):
                if position - run_start >= n:
                    chosen = ordered[run_start : run_start + n]
                    break
                if position - run_start > len(longest):
                    longest = ordered[run_start:position]
                run_start = position
        else:
            if one_run:
                chosen = longest
        if chosen is None:
            return None
        taken = {slot.index for slot in chosen}
        self._free[region] = deque(slot for slot in free if slot.index not in taken)
        return chosen

    @staticmethod
    def _require_leased(slot: Slot) -> None:
        if not slot.leased:
            raise RuntimeError(f"{slot!r} is not held by a transfer")


__all__ = [
    "REGIONS",
    "Slot",
    "SlotPoolExhausted",
    "TransferSlotPool",
    "pool_allocation_bytes",
]
