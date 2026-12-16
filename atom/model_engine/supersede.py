# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`ATOM_SCHED_DROP_SUPERSEDED_CKPT`: release an earlier turn's PAGE prompt-end
anchor once a deeper image on the same prompt chain is READY.

`BlockManager` builds one `SupersedePolicy` when the switch is on and hangs it
on `PageUnitCheckpointStore.policy`; off, that is None and neither the store
nor `PagedStateCheckpointCoordinator` does anything here. The coordinator calls
`on_boundary_store_begun`/`on_store_begun` when it begins a store; the store
calls `on_ready`, `on_offload_settled`, `on_offload_reclaimed` and `on_release`
at those points of a record's life. Releasing an image goes through the store's
own index, LRU and `_release_record`.
"""

from __future__ import annotations

from weakref import WeakKeyDictionary

from atom.model_engine.page_unit_checkpoint import (
    EVICTING,
    READY,
    PageUnitCheckpointStore,
)

# The `checkpoint_fates` keys `stats` adds, summed across ranks by `LLMEngine`.
SUPERSEDE_STATS = (
    "checkpoints_superseded",
    "checkpoints_superseded_deferred",
    "checkpoints_superseded_after_offload",
    "supersede_landings",
)


class SupersedePolicy:
    """The per-checkpoint state, counters and release algorithm of
    `ATOM_SCHED_DROP_SUPERSEDED_CKPT`."""

    def __init__(
        self,
        store: PageUnitCheckpointStore,
        chain_of,
        anchor_of,
        restored_are_anchors: bool = False,
    ) -> None:
        self.store = store
        # Whether an image loaded back from the CPU tier counts as an anchor
        # (`on_adopted`): only when the tier can hold nothing but prompt-end
        # anchors and decode images (no interval grid, no demand rung).
        self.restored_are_anchors = restored_are_anchors
        # seq -> its full prompt-block hash chain (`BlockManager.full_prompt_chain`),
        # and seq -> the hash its prompt-end anchor is filed under
        # (`BlockManager.prompt_anchor_hash`).
        self.chain_of = chain_of
        self.anchor_of = anchor_of
        # seq -> the hash its prompt-end anchor store was queued under:
        # `midstep_anchor_pos`'s block, not `checkpoint_end_pos`'s, where the grid
        # moved it. This image is kept. Kept through a free (the same object):
        # stores queued before it begin after it, and a re-admission that
        # resumes from this image does not queue it again.
        self._anchor_hash: WeakKeyDictionary = WeakKeyDictionary()
        # Checkpoint id -> (its request's chain positions, cut): the
        # prompt-chain hashes at positions below the cut, in front of its
        # boundary, filed when its store begins. Once it is READY, every other
        # READY prompt-end anchor under one of those hashes is released
        # (`_release_superseded`). `_anchors` holds the ids filed as a request's
        # prompt-end anchor; rungs and forks are kept.
        self._supersedes: dict[int, tuple[dict[int, int], int]] = {}
        # seq -> (its chain list, that list's length, hash -> first position),
        # built once per chain so a begun store reads its cut without
        # `chain.index` or a prefix copy; rebuilt if the list changes.
        self._positions: WeakKeyDictionary = WeakKeyDictionary()
        self._anchors: set[int] = set()
        self.superseded = 0
        # Of those, pinned (restore or offload in flight) when superseded:
        # unindexed at once, units back when the pin drops (as `unindex`).
        self.superseded_deferred = 0
        # Landings that superseded anything at all, for diagnosing a run where
        # `superseded` stays 0 (no interior hash ever matched an image).
        self.supersede_landings = 0
        # Superseded while an offload store of it was dispatched: left fully
        # alone (READY, indexed) until that store settles, then superseded
        # (`on_offload_settled`). The store path is never raced.
        self._supersede_after_offload: set[int] = set()
        self.superseded_after_offload = 0

    def stats(self) -> dict[str, int]:
        return dict(
            zip(
                SUPERSEDE_STATS,
                (
                    self.superseded,
                    self.superseded_deferred,
                    self.superseded_after_offload,
                    self.supersede_landings,
                ),
            )
        )

    # ----------------------------- coordinator ----------------------------- #
    def on_boundary_store_begun(self, seq, h: int) -> None:
        """`take_checkpoint_ops` began a store for `seq` at `h`."""
        anchor = self.anchor_of(seq) == h
        if anchor:
            self._anchor_hash[seq] = h
        self.on_store_begun(seq, h, anchor)

    def note_anchor(self, seq, h: int) -> None:
        """`publish_midstep` queued `seq`'s prompt-end anchor store at `h`."""
        self._anchor_hash[seq] = h

    def on_store_begun(self, seq, h: int, anchor: bool) -> None:
        """File the prompt-chain hashes in front of `h` with the store just
        begun at `h` (`note_supersedes`). A decode image (past the prompt)
        supersedes nothing: the next turn may re-render the response and fall
        back to the prompt-end anchor."""
        chain = self.chain_of(seq)
        cached = self._positions.get(seq)
        if cached is None or cached[0] is not chain or cached[1] != len(chain):
            # Reversed, so a repeated hash keeps its first position (`chain.index`).
            pos = dict(zip(reversed(chain), range(len(chain) - 1, -1, -1)))
            cached = self._positions[seq] = (chain, len(chain), pos)
        pos = cached[2]
        cut = pos.get(h, -1)
        if cut < 0:
            return
        # The hash its anchor store was queued under: a midstep anchor is filed
        # where the forward's grid snapped it, which `anchor_of` (the unsnapped
        # `checkpoint_end_pos`) does not name.
        own = self._anchor_hash.get(seq, -1)
        if own < 0:
            own = self.anchor_of(seq)
        # A rung past its own anchor must not release that anchor.
        cut = min(cut, pos.get(own, cut))
        self.note_supersedes(h, pos, cut, anchor)

    def note_supersedes(
        self, prefix_hash: int, pos: dict[int, int], cut: int, anchor: bool
    ) -> None:
        """File the interior prompt-chain hashes a store being made at
        `prefix_hash` supersedes (those `pos` places below `cut`), acted on
        once that store is READY, and whether the image is a prompt-end
        anchor (the only kind released)."""
        checkpoint_id = self.store._pending_by_hash.get(prefix_hash, -1)
        if checkpoint_id < 0:
            return
        if anchor:
            self._anchors.add(checkpoint_id)
        if cut:
            self._supersedes[checkpoint_id] = (pos, cut)

    # -------------------------------- store -------------------------------- #
    def on_adopted(self, checkpoint_id: int) -> None:
        """`adopt_units` published `checkpoint_id` READY from the CPU tier.

        The tier does not keep an image's kind. Where it can hold only
        prompt-end anchors (and decode images), a restored image is an earlier
        turn's anchor, released by a deeper landing on its chain as it would
        have been before offload. Otherwise it is kept: it may be a rung that
        other sessions fork from, and releasing it would send each of them
        back to the tier. Nothing was filed for it to supersede."""
        if self.restored_are_anchors:
            self._anchors.add(checkpoint_id)

    def on_ready(self, checkpoint_id: int) -> None:
        """`checkpoint_id` was just published READY."""
        superseded = self._supersedes.pop(checkpoint_id, None)
        if superseded:
            self._release_superseded(superseded, checkpoint_id)

    def _release_superseded(
        self, superseded: tuple[dict[int, int], int], keep: int
    ) -> None:
        """Release READY prompt-end anchors filed under a hash `pos` places
        below `cut` (`superseded`).

        Each such image is an earlier turn's anchor at an interior boundary of
        a prompt whose own, deeper image just landed: a resume along that
        prompt takes the deeper one (`resumable_hit` scans right to left), so
        the old anchor serves only a request that diverges between the two.
        Rungs (demand, ladder) are kept: one at a shared header serves every
        session that forks there. Meanwhile an old anchor holds a whole
        image of units until the LRU reaches it (`_colder_victim`), and every
        past turn leaves one, so stale images crowd out the prefixes the next
        turns need. `demote` reaches the same image only once its successor is
        restored, which a turn that never resumes never does.

        One with an offload store dispatched (`_offload_pins`) is not touched at
        all: it stays READY and indexed until that store settles, and only then
        is it superseded (`on_offload_settled`), so no store ever runs against a
        record this changed. One pinned only by a restore is unindexed now and
        its units come back when the restore pin drops (as `unindex` does).
        """
        pos, cut = superseded
        hit = False
        offloading = {pin.checkpoint_id for pin in self.store._offload_pins.values()}
        for prefix_hash, checkpoint_id in list(self.store.hash_to_checkpoint.items()):
            if (
                checkpoint_id == keep
                or pos.get(prefix_hash, cut) >= cut
                or checkpoint_id not in self._anchors
            ):
                continue
            record = self.store.records[checkpoint_id]
            if record.state != READY:
                continue
            hit = True
            if checkpoint_id in offloading:
                self._supersede_after_offload.add(checkpoint_id)
                continue
            self._supersede_one(prefix_hash, checkpoint_id)
        self.supersede_landings += hit

    def _supersede_one(self, prefix_hash: int, checkpoint_id: int) -> None:
        record = self.store.records[checkpoint_id]
        self.store._note_change(prefix_hash)
        del self.store.hash_to_checkpoint[prefix_hash]
        record.state = EVICTING
        self.store._lru.pop(checkpoint_id, None)
        self.superseded += 1
        if record.pin_count == 0:
            self.store._release_record(checkpoint_id)
        else:
            # A restore is reading it: no new resume may find it, and its units
            # come back when the restore pin drops (`_release_restore_pin`).
            self.superseded_deferred += 1

    def on_offload_settled(self, checkpoint_id: int) -> None:
        """Supersede a checkpoint held back for its offload store, once no store
        of it is dispatched any more."""
        if checkpoint_id not in self._supersede_after_offload:
            return
        if any(
            p.checkpoint_id == checkpoint_id for p in self.store._offload_pins.values()
        ):
            return
        self._supersede_after_offload.discard(checkpoint_id)
        record = self.store.records.get(checkpoint_id)
        if record is None or record.state != READY:
            return
        if self.store.hash_to_checkpoint.get(record.prefix_hash) != checkpoint_id:
            return
        self.superseded_after_offload += 1
        self._supersede_one(record.prefix_hash, checkpoint_id)

    def on_offload_reclaimed(self, checkpoint_id: int) -> None:
        """The stale reclaimer took back an offload pin of `checkpoint_id`."""
        self._supersede_after_offload.discard(checkpoint_id)

    def on_release(self, checkpoint_id: int) -> None:
        """`checkpoint_id`'s record is being released."""
        self._supersedes.pop(checkpoint_id, None)
        self._anchors.discard(checkpoint_id)
        self._supersede_after_offload.discard(checkpoint_id)
