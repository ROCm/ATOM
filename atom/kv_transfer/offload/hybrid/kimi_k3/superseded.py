# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Which state images the LMCache tier evicts first: a session's older ones.

Engine-side only. The worker's half is `KimiK3OffloadConnector._reorder_states`.
"""

from __future__ import annotations

from atom.model_engine.state_retention import StateRetention


def _no_hbm_record(h: int) -> bool:
    return False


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

    Demoted means evicted first, not removed: the image is trimmed after the
    images demoted before it and ahead of every image not demoted. A request
    that uses it again moves it back to the warm end (a rewarm). Both are only
    queued when decided; the index and the worker codecs, whose cap evicts in
    the same order, apply them at one point, when they go out with the next
    metadata (`take_reorders`), so a trim in between takes the same image on
    both sides. It stays loadable until it is trimmed.

    An image resumed from more than once (a shared prefix), and one a load is
    still bringing back, are not demoted. Decided here, not on the worker:
    only the engine sees HBM restores and offered loads.
    """

    orders_evictions = True

    def __init__(self) -> None:
        super().__init__()
        # hash -> the image its storing request resumed from (`_note_parent`),
        # and the reverse, image -> the hashes whose parent it is.
        self._parent: dict[int, int] = {}
        self._children: dict[int, set[int]] = {}
        # HBM's record of shared images, as the last release passed it; none
        # before the first release (a path-cap retirement may come first).
        self._hbm_shared = _no_hbm_record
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
        # one left by an image trimmed before it went out) is dropped too.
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
            # (The cap trims a live image only once no demote that went out
            # is left.)
            self._recheck_lost_child(index, parent)

    def load_offered(self, index, h: int) -> None:
        # Its rewarm rides the same metadata as the load and is applied first,
        # so no store queued ahead of the load evicts it.
        self._undemote(h)

    def touched(self, index, h: int) -> None:
        # The codec applied the touch when it went out, maybe before a demote
        # decided since, and the index applied it on the verdict; the rewarm,
        # applied on both sides after the step's demotes, keeps `h` off the
        # demoted queue.
        self._undemote(h)

    def restored(self, index, h: int) -> None:
        super().restored(index, h)
        # Its prefix is in use again: its CPU image is no longer demoted.
        self._undemote(int(h))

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
            # Images demoted: the session moved two turns past them, or a
            # path-cap retirement (`demote`).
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

        The one point where `index` applies them too, demotes first and then
        rewarms, as `KimiK3OffloadConnector._reorder_states` does: the codecs
        apply them only now, after every store put since they were decided,
        so until now both trim by the order they had, and stores reported
        meanwhile, and touches, sit before the rewarms in both."""
        demotes, rewarms = list(self._demote_wanted), list(self._rewarm_wanted)
        self._demote_wanted.clear()
        self._rewarm_wanted.clear()
        for h in demotes:
            index.demote(h)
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
                self._undemote(x)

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
                self._queue_demote(x)

    def _superseded(self, index, x: int) -> bool:
        """Whether a child of `x` is in the tier and has a child there too."""
        hashes = index.hashes
        children = self._children
        return any(
            c in hashes and any(g in hashes for g in children.get(c, ()))
            for c in children.get(x, ())
        )

    def demote(self, index, h: int) -> bool:
        """A path-cap retirement (`StateOffloadIndex.retire_queued`): queue
        `h` for the index to trim, and for the codecs to evict, after the
        images demoted before it. Refused while `h` is not indexed, already
        demoted, shared, or being loaded."""
        if not self._demotable(index, h) or index.is_loading(h):
            return False
        self._queue_demote(h)
        return True

    def is_demoted(self, h: int) -> bool:
        return h in self._demoted

    def _demotable(self, index, h: int) -> bool:
        """The O(1) refusals: `h` is not indexed, already demoted, or shared.
        (An image being loaded is refused too, after the scan.)"""
        return not (
            h not in index.hashes
            or h in self._demoted  # already demoted: once, until used again
            or self.is_shared(h, self._hbm_shared)
        )

    def _queue_demote(self, h: int) -> None:
        """Queue `h`'s demote; the index and the codecs apply it when it goes
        out (`take_reorders`)."""
        self._demoted.add(h)
        self._rewarm_wanted.pop(h, None)
        self._demote_wanted[h] = None
        self.superseded_demoted += 1

    def _undemote(self, h: int) -> None:
        """An image this policy demoted is in use again: queue its rewarm, back
        to the warm end of the index and of the codecs when it goes out
        (`take_reorders`).

        Always by a rewarm, also when the demote has not gone out yet (it is
        dropped then): neither side applied the demote, but both must still
        move `h` to the warm end, and an HBM restore is no use the codec
        sees. Applied after the step's demotes, on both sides, so they end in
        the same order."""
        if h not in self._demoted:
            return
        self._demoted.discard(h)
        self._demote_wanted.pop(h, None)
        self._rewarm_wanted[h] = None
