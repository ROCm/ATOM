# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Which state images of the Mooncake Store tier (`state_tier`) the engine
retires because a newer one of the same conversation is in the Store."""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Callable

# Requests, successors and retired images remembered at once.
_RETENTION_CAP = 1 << 14


class SupersededImages:
    """``ATOM_STORE_STATE_DROP_SUPERSEDED``: the Store tier's retention policy
    on the engine's `StateOffloadIndex` (`StateOffloadIndex.retention`).

    A request that resumed from image H (an HBM checkpoint, or a Store load
    that landed for it) and stored newer images of its prompt makes H
    superseded: the next turn of its conversation resumes from one of those,
    and H only holds Store capacity the KV chunks could use. H is retired --
    dropped from the index, kept out of discovery, and removed (non-force) by
    every holder -- once a successor is fresh in the Store: its store or a load
    of it landed within `fresh_s` seconds, or with 0 the index's verified window
    (touch verdicts are not evidence: an unanswered touch reads as present).
    Until then H stays the fallback, so a resume normally has one of the two.
    Not always: a successor the Store evicted inside the window is noticed only
    when its load or a touch misses, and Mooncake evicts by when a read lease
    runs out while a put grants none, so the newer image can go shortly before H.
    An image more than one request resumed from -- HBM restores (`restored`) and
    Store loads (`load_landed`) counted together, as they happen -- is a shared
    prefix and stays; that is checked again when a deferred retirement comes
    due. An image stored again is live again: its unsent removal and any pending
    retirement of it are dropped.
    """

    def __init__(self, fresh_s: float = 0.0) -> None:
        self._fresh_s = fresh_s
        self._resumed_from: OrderedDict = OrderedDict()
        # image -> requests that resumed from it (HBM restores + Store loads).
        self._uses: OrderedDict[int, int] = OrderedDict()
        # superseded image -> (successors any of which retires it, is_shared)
        self._waiting: OrderedDict[int, tuple[set[int], Callable]] = OrderedDict()
        self._by_successor: dict[int, set[int]] = {}
        # Store residency evidence of this policy's own: landed stores, loads.
        self._fresh: OrderedDict[int, float] = OrderedDict()
        self.retired: OrderedDict[int, None] = OrderedDict()
        self._pending: dict[int, None] = {}
        # Stored again after their removal went to the workers, which hold it
        # back for a while (`_REMOVE_DELAY_S`): they are told to drop it.
        self._kept: dict[int, None] = {}
        self.images_retired = 0

    # -- index events ------------------------------------------------------
    def load_landed(self, index, req_id, h: int) -> None:
        h = int(h)
        self._resumed_from[req_id] = h
        # A load that settles after its request was released is never taken.
        while len(self._resumed_from) > _RETENTION_CAP:
            self._resumed_from.popitem(last=False)
        self._count_use(h)
        self._resident(index, h)

    def restored(self, index, h: int) -> None:
        self._count_use(h)

    def stored(self, index, h: int) -> None:
        # Stored again: live, whatever was planned for it.
        if h in self.retired and h not in self._pending:
            self._kept[h] = None
        self.retired.pop(h, None)
        self._pending.pop(h, None)
        self._drop_waiting(h)
        self._resident(index, h)

    def released(self, index, req_id, resumed: int, stored, is_shared) -> None:
        loaded = self._resumed_from.pop(req_id, -1)
        if resumed == -1:
            resumed = loaded
        newer = {int(h) for h in stored if h != resumed}
        if resumed == -1 or not newer or self._shared(resumed, is_shared):
            return
        resumed = int(resumed)
        if any(self._is_fresh(index, h) for h in newer):
            self._retire(index, resumed)
            return
        successors = self._waiting.pop(resumed, (set(), None))[0] | newer
        self._waiting[resumed] = (successors, is_shared)
        for h in newer:
            self._by_successor.setdefault(h, set()).add(resumed)
        while len(self._waiting) > _RETENTION_CAP:
            self._drop_waiting(next(iter(self._waiting)))

    def stats(self) -> dict[str, int]:
        """Counters for the periodic `state checkpoints:` line."""
        return {"images_retired": self.images_retired}

    def forgotten(self, h: int) -> None:
        # Out of the index: earlier residency evidence no longer holds, and a
        # later discovery (`note_stored(found=True)`) does not restore it.
        self._fresh.pop(h, None)

    def has_removes(self) -> bool:
        """Whether images retired, or stored again, wait for the next metadata."""
        return bool(self._pending or self._kept)

    def take_removes(self) -> list[int]:
        removes = list(self._pending)
        self._pending.clear()
        return removes

    def take_kept(self) -> list[int]:
        kept = list(self._kept)
        self._kept.clear()
        return kept

    # -- internals ---------------------------------------------------------
    def _count_use(self, h: int) -> None:
        self._uses[h] = self._uses.pop(h, 0) + 1
        while len(self._uses) > _RETENTION_CAP:
            self._uses.popitem(last=False)

    def _shared(self, h: int, is_shared) -> bool:
        """More than one request resumed from `h`: the HBM restores and
        Store loads this policy counted, or HBM's own record while it holds
        the image."""
        return self._uses.get(h, 0) > 1 or is_shared(h)

    def _is_fresh(self, index, h: int) -> bool:
        # Still indexed too: a failed load or a negative touch since the
        # evidence has taken it out, and it is no fallback then.
        at = self._fresh.get(h)
        window = self._fresh_s or index.verified_for_s
        return (
            at is not None
            and window > 0
            and time.monotonic() - at <= window
            and h in index.hashes
        )

    def _resident(self, index, h: int) -> None:
        if h not in index.hashes:
            # A failed load (or a negative touch) dropped h meanwhile: as at
            # release (`_is_fresh`), an unindexed image is no fallback.
            return
        self._fresh[h] = time.monotonic()
        self._fresh.move_to_end(h)
        while len(self._fresh) > _RETENTION_CAP:
            self._fresh.popitem(last=False)
        for old in list(self._by_successor.get(h, ())):
            entry = self._waiting.get(old)
            if entry is not None and not self._shared(old, entry[1]):
                self._retire(index, old)
            else:
                self._drop_waiting(old)

    def _drop_waiting(self, old: int) -> None:
        entry = self._waiting.pop(old, None)
        if entry is None:
            return
        for h in entry[0]:
            olds = self._by_successor.get(h)
            if olds is not None:
                olds.discard(old)
                if not olds:
                    del self._by_successor[h]

    def _retire(self, index, h: int) -> None:
        self._drop_waiting(h)
        # Images waiting on h keep waiting: h leaves the index here, so a load
        # of it that lands later is no evidence (`_resident`); only h stored
        # again -- live again -- retires them.
        index.forget(h)
        self.retired[h] = None
        self.retired.move_to_end(h)
        while len(self.retired) > _RETENTION_CAP:
            self.retired.popitem(last=False)
        self._pending[h] = None
        self.images_retired += 1
