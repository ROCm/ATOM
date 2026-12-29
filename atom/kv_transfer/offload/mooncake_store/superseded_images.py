# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Which state images of the Mooncake Store tier (`state_tier`) the engine
retires because a newer one of the same conversation is in the Store."""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import count
from math import inf

from atom.kv_transfer.disaggregation.types import StateTouchId
from atom.kv_transfer.offload.mooncake_store import client as store_client

# Requests, successors and retired images remembered at once.
_RETENTION_CAP = 1 << 14
# Seconds from an image's retirement to its removal. The Store refuses to remove
# a key under a read lease, and one may be on the image: the releasing request's
# own if it ran under 10 s, or the next turn's, whose lookup asked for the image
# too before its load of the newer one retired it. The margin covers a lookup,
# touch or load that was already on its way.
_REMOVE_DELAY_S = store_client.READ_LEASE_S + 1.0


@dataclass(frozen=True)
class StateProbeId(StateTouchId):
    """One question whether an image is in the Store. It goes to the workers and
    comes back as a touch does, but they ask it without a read lease."""

    asked_at: float


class SupersededImages:
    """``ATOM_STORE_STATE_DROP_SUPERSEDED``: the Store tier's retention policy
    on the engine's `StateOffloadIndex` (`StateOffloadIndex.retention`).

    A request that resumed from image H (an HBM checkpoint, or a Store load
    that landed for it) and stored newer images of its prompt makes H
    superseded: the next turn of its conversation resumes from one of those,
    and H only holds Store capacity the KV chunks could use. H is retired --
    dropped from the index, kept out of discovery, and removed (non-force) by
    every holder `_REMOVE_DELAY_S` later -- once the Store is known to have a
    successor: its store or a load of it landed, or every worker found it when
    asked, within the index's verified window. A prompt-end image lands before
    its request decodes, often longer ago than that, so the release asks for it
    (`take_probes`), and H goes when the answers are in. An unanswered
    question says nothing: H waits for the next evidence, and with a successor
    found gone it stays. Until then H is the fallback, so a resume normally has
    one of the two. Not always: the Store may evict the successor between that
    evidence and the next turn, which only a later miss of it shows.

    The question grants no read lease. Mooncake evicts the oldest lease first, so
    an image leased at every release would move behind the KV chunks of other
    conversations, and the Store would evict those chunks in its place.

    An image more than one request resumed from -- HBM restores (`restored`) and
    Store loads (`load_landed`) counted together, as they happen -- is a shared
    prefix and stays; that is checked again when a deferred retirement comes
    due. An image stored again is live again: its unsent removal and any pending
    retirement of it are dropped.
    """

    def __init__(self) -> None:
        self._resumed_from: OrderedDict = OrderedDict()
        # image -> requests that resumed from it (HBM restores + Store loads).
        self._uses: OrderedDict[int, int] = OrderedDict()
        # superseded image -> (successors any of which retires it, is_shared)
        self._waiting: OrderedDict[int, tuple[set[int], Callable]] = OrderedDict()
        self._by_successor: dict[int, set[int]] = {}
        # Store residency evidence of this policy's own: landed stores and loads,
        # and questions every worker answered with the image present.
        self._fresh: OrderedDict[int, float] = OrderedDict()
        # Images to ask the Store for with the next metadata; an idle engine does
        # not step for them alone.
        self._probes: OrderedDict[int, None] = OrderedDict()
        self._generation = count()
        self.retired: OrderedDict[int, None] = OrderedDict()
        # retired image -> `time.monotonic()` its removal is due, soonest first
        self._pending: OrderedDict[int, float] = OrderedDict()
        self.images_retired = 0
        self.successors_gone = 0
        self.probes_unanswered = 0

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
        self.retired.pop(h, None)
        self._pending.pop(h, None)
        self._drop_waiting(h)
        self._resident(index, h)

    def released(
        self, index, req_id, resumed: int, stored, is_shared, prompt_chain
    ) -> None:
        loaded = self._resumed_from.pop(req_id, -1)
        if resumed == -1:
            resumed = loaded
        left = {int(h) for h in stored if h != resumed}
        if resumed == -1 or not left or self._shared(resumed, is_shared):
            return
        # Prompt images only, shallowest first: a decode boundary's prefix holds
        # sampled tokens, which the next turn need not repeat.
        newer = [h for h in prompt_chain() if h in left]
        if not newer:
            return
        resumed = int(resumed)
        if any(self._is_fresh(index, h) for h in newer):
            self._retire(index, resumed)
            return
        successors = self._waiting.pop(resumed, (set(), None))[0].union(newer)
        self._waiting[resumed] = (successors, is_shared)
        for h in newer:
            self._by_successor.setdefault(h, set()).add(resumed)
        while len(self._waiting) > _RETENTION_CAP:
            self._drop_waiting(next(iter(self._waiting)))
        # Ask the Store for the deepest that landed: the next turn resumes from it.
        landed = next((h for h in reversed(newer) if h in index.hashes), None)
        if landed is not None:
            self._probes[landed] = None

    def stats(self) -> dict[str, int]:
        """Counters for the periodic `state checkpoints:` line.
        `successors_gone`: successors a question found gone, which then left the
        index; `probes_unanswered`: questions that no worker found gone and not
        every worker answered."""
        return {
            "images_retired": self.images_retired,
            "successors_gone": self.successors_gone,
            "probes_unanswered": self.probes_unanswered,
        }

    def forgotten(self, h: int) -> None:
        # Out of the index: earlier residency evidence no longer holds, and a
        # later discovery (`note_stored(found=True)`) does not restore it.
        self._fresh.pop(h, None)

    # -- questions ---------------------------------------------------------
    def take_probes(self) -> list[StateProbeId]:
        """What to ask the Store with this step, each handed over once."""
        if not self._probes:
            return []
        now = time.monotonic()
        probes = [StateProbeId(h, next(self._generation), now) for h in self._probes]
        self._probes.clear()
        return probes

    def apply_probe_verdict(
        self, index, probe: StateProbeId, resident: bool | None
    ) -> None:
        """A question came back: every worker found the image (`resident`), one
        did not, or not every worker answered (None), which says nothing. A gone
        image leaves the index, unless it was stored or loaded after the question
        went out."""
        h = probe.prefix_hash
        if resident is None:
            self.probes_unanswered += 1
        elif resident:
            self._resident(index, h)
        elif h in index.hashes and self._fresh.get(h, -inf) <= probe.asked_at:
            self.successors_gone += 1
            index.forget(h)

    # -- removals ----------------------------------------------------------
    def store_enqueued(self, hashes: Iterable[int]) -> None:
        """Stores of `hashes` go to the workers: a removal held for one of them
        must not run after its put."""
        for h in hashes:
            self._pending.pop(h, None)

    def has_removes(self) -> bool:
        """Whether a removal is due. One that is not does not count: the idle
        loop polls while this is true."""
        return bool(self._pending) and (
            next(iter(self._pending.values())) <= time.monotonic()
        )

    def take_removes(self) -> list[int]:
        """The removals that are due, each handed over once."""
        removes = []
        while self.has_removes():
            removes.append(self._pending.popitem(last=False)[0])
        return removes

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
        # Still indexed too: a failed load, or a touch or question that found it
        # gone since the evidence, has taken it out, and it is no fallback then.
        at = self._fresh.get(h)
        window = index.verified_for_s
        return (
            at is not None
            and window > 0
            and time.monotonic() - at <= window
            and h in index.hashes
        )

    def _resident(self, index, h: int) -> None:
        if h not in index.hashes:
            # A failed load (or a touch or question that found it gone) dropped h
            # meanwhile: as at release (`_is_fresh`), an unindexed image is no
            # fallback.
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
        self._pending[h] = time.monotonic() + _REMOVE_DELAY_S
        self._pending.move_to_end(h)
        while len(self.retired) > _RETENTION_CAP:
            # A lookup may find it again from here on: it is not removed either.
            self._pending.pop(self.retired.popitem(last=False)[0], None)
        self.images_retired += 1
