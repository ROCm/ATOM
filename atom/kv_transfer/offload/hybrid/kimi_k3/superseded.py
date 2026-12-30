# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Which state images the LMCache tier evicts first: a session's older ones.

Engine-side only. The worker's half is `KimiK3OffloadConnector._reorder_states`.
"""

from __future__ import annotations

from atom.model_engine.state_retention import StateRetention


class DemoteSuperseded(StateRetention):
    """The LMCache tier's retention policy on the engine's `StateOffloadIndex`
    (`StateOffloadIndex.retention`, installed by
    `KimiK3OffloadScheduler.bind_block_manager`).

    Each image a released request left is the child of the image that request
    resumed from. An image is demoted once one of its children is in the tier
    and that child has a child in the tier: the session has moved two turns
    past it. Its child stays, as HBM keeps it, for a next turn that diverges
    inside the newer image's anchor block; nothing is demoted while the child
    is out of the tier, where the image is still the session's fallback. So of
    the images its turns resumed from, a session keeps about two; one nobody
    resumed from (an interval checkpoint) is left to the LRU. The rule reads
    only which images are in the tier, so the order their stores land in does
    not change what is demoted.

    Demoted means evicted first, not removed: the index queues the image to be
    trimmed after the images demoted before it and ahead of every image not
    demoted, and the worker codecs, whose cap evicts in the same order, do the
    same (`take_reorders`). It stays loadable until then, and a request that
    uses it again moves it back to the warm end.

    An image resumed from more than once (a shared prefix), and one a load is
    still bringing back, are not demoted. Decided here, not on the worker:
    only the engine sees HBM restores and offered loads.
    """

    def __init__(self) -> None:
        super().__init__()
        # hash -> the image its storing request resumed from (`_note_parent`),
        # and the reverse, image -> the hashes whose parent it is.
        self._parent: dict[int, int] = {}
        self._children: dict[int, set[int]] = {}
        # HBM's record of shared images, as the last release passed it.
        self._hbm_shared = None
        # Demoted and not used since (`_undemote`); demotes and rewarms not
        # yet handed to the workers, in the order they were decided.
        self._demoted: set[int] = set()
        self._demote_wanted: dict[int, None] = {}
        self._rewarm_wanted: dict[int, None] = {}
        self.superseded_demoted = 0
        self.superseded_rewarmed = 0

    # -- index events ------------------------------------------------------
    def stored(self, index, h: int) -> None:
        # A fresh image of a demoted hash is warm again: a use, so it is not
        # demoted again for this store.
        used = h in self._demoted
        # No rewarm: the codec's `put` already moved its copy to the warm
        # end, as `note_stored` just did here, and one applied next step
        # would move it past the stores landed since. A queued demote (also
        # of an image the index trimmed after demoting it) is dropped too.
        self._demoted.discard(h)
        self._demote_wanted.pop(h, None)
        self._rewarm_wanted.pop(h, None)
        self._demote_around(index, h, itself=not used)

    def forgotten(self, index, h: int) -> None:
        parent = self._parent.get(h, -1)
        live = h not in self._demoted
        self._unlink(h)
        self._demoted.discard(h)
        self._rewarm_wanted.pop(h, None)
        if live:
            # A failed load or a touch miss took a live image: an ancestor
            # demoted for the chain through it may be the fallback again.
            # (The cap trims a live image only once no demoted one is left.)
            self._recheck_lost_child(index, parent)

    def load_offered(self, index, h: int) -> None:
        # Its rewarm rides the same metadata as the load and is applied first,
        # so no store queued ahead of the load evicts it.
        self._undemote(index, h)

    def touched(self, index, h: int) -> None:
        # The codec applied the touch when it went out, maybe before a demote
        # decided since; a rewarm, applied after the step's demotes, puts it
        # where the index just did.
        self._undemote(index, h)

    def restored(self, index, h: int) -> None:
        super().restored(index, h)
        # Its prefix is in use again: its CPU image is no longer demoted.
        self._undemote(index, int(h))

    def released(
        self, index, req_id, resumed: int, stored, is_shared, prompt_chain
    ) -> None:
        self._hbm_shared = is_shared
        parent = self.resumed_from(req_id, resumed)
        if parent == -1:
            return
        for h in map(int, stored):
            if h != parent:
                self._note_parent(index, h, parent)
                # The link changes no child set of `h`: only a store can make
                # `h` itself superseded.
                self._demote_around(index, h, itself=False)

    def stats(self) -> dict[str, int]:
        return {
            # Images demoted because the session moved two turns past them.
            "superseded_demoted": self.superseded_demoted,
            # Demoted images used again, whose rewarm was handed to the
            # workers.
            "superseded_rewarmed": self.superseded_rewarmed,
        }

    # -- the workers' half -------------------------------------------------
    def take_reorders(self, index) -> tuple[list[int], list[int]]:
        """`(demotes, rewarms)` for the next metadata, to apply before that
        step's loads and stores. Never throttled: a dropped rewarm leaves an
        image in use at the evict end.

        The codecs apply the rewarms only now, after every store put since
        they were decided, so `index` moves them to its warm end again here,
        in the same order: stores reported meanwhile, and touches, then sit
        before them in both."""
        demotes, rewarms = list(self._demote_wanted), list(self._rewarm_wanted)
        self._demote_wanted.clear()
        self._rewarm_wanted.clear()
        for h in rewarms:
            index.move_to_warm_end(h)
        self.superseded_rewarmed += len(rewarms)
        return demotes, rewarms

    # -- internals ---------------------------------------------------------
    def _note_parent(self, index, h: int, parent: int) -> None:
        old = self._unlink(h)
        self._parent[h] = parent
        self._children.setdefault(parent, set()).add(h)
        if old is not None and old != parent:
            # Re-linked: the parent it left may have lost the child that made
            # it superseded.
            self._recheck_lost_child(index, old)
        if len(self._parent) > 2 * index.capacity + 1024:
            # Images whose store never landed; drop what is not indexed.
            for k in [k for k in self._parent if k not in index.hashes]:
                self._unlink(k)

    def _unlink(self, h: int) -> int | None:
        """Drop `h`'s parent link; the parent it had, if any."""
        parent = self._parent.pop(h, None)
        if parent is None:
            return None
        children = self._children[parent]
        children.discard(h)
        if not children:
            del self._children[parent]
        return parent

    def _recheck_lost_child(self, index, parent: int) -> None:
        """`parent` lost a child: it, and its own parent, may no longer be
        superseded; rewarm each that was demoted and is not."""
        for x in (parent, self._parent.get(parent, -1)):
            if x in self._demoted and not self._superseded(index, x):
                self._undemote(index, x)

    def _demote_around(self, index, h: int, *, itself: bool) -> None:
        """`h` entered the tier, or was linked to its parent: demote what that
        can have superseded, its grandparent, its parent and, with `itself`,
        `h` (stores landing newest first)."""
        parent = self._parent.get(h, -1)
        for x in (self._parent.get(parent, -1), parent, h if itself else -1):
            # The refusals before the scan: a shared prefix has one child per
            # request that resumed from it, and every turn would scan them.
            # Childless (or -1): never superseded. `is_loading`, O(loads in
            # flight), only for an image the scan found superseded.
            if (
                x in self._children
                and self._demotable(index, x)
                and self._superseded(index, x)
                and not index.is_loading(x)
            ):
                self._queue_demote(index, x)

    def _superseded(self, index, x: int) -> bool:
        """Whether a child of `x` is in the tier and has a child there too."""
        hashes = index.hashes
        children = self._children
        return any(
            c in hashes and any(g in hashes for g in children.get(c, ()))
            for c in children.get(x, ())
        )

    def _demotable(self, index, h: int) -> bool:
        """The O(1) refusals: `h` is not indexed, already demoted, or shared.
        (An image being loaded is refused too, after the scan.)"""
        return not (
            h not in index.hashes
            or h in self._demoted  # already demoted: once, until used again
            or self.is_shared(h, self._hbm_shared)
        )

    def _queue_demote(self, index, h: int) -> None:
        index.demote(h)  # indexed: `_demotable`
        self._demoted.add(h)
        self._rewarm_wanted.pop(h, None)
        self._demote_wanted[h] = None
        self.superseded_demoted += 1

    def _undemote(self, index, h: int) -> None:
        """An image this policy demoted is in use again: back to the warm end
        of the index, and of the codecs.

        Always by a rewarm, also when the demote has not gone out yet (it is
        dropped then): the codec never saw the demote, but its LRU must still
        move `h` to the warm end as the index does here, and an HBM restore
        is no use the codec sees. Applied after the step's demotes, which
        only touch the demoted queue, so the codecs end in the index's
        order."""
        if h not in self._demoted:
            return
        self._demoted.discard(h)
        self._demote_wanted.pop(h, None)
        self._rewarm_wanted[h] = None
        index.move_to_warm_end(h)
