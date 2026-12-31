# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`ATOM_SCHED_DROP_SUPERSEDED_CKPT`: release an earlier turn's PAGE prompt-end
anchor once a deeper image on the same prompt chain is READY.

`attach_supersede_policy` builds one `SupersedePolicy` when the switch is on and
hangs it on `PageUnitCheckpointStore.policy`; off, that is None and neither the
store nor `PagedStateCheckpointCoordinator` does anything here. The coordinator
calls `on_queued` when it queues a store (`_note_queued`) and `on_store_begun`
when it begins one (`_begin_store`); the store calls `on_ready`,
`on_offload_settled`, `on_offload_reclaimed` and `on_release` at those points of
a record's life. Releasing an image is the store's own `unindex`.

Why the release is not the coordinator's supersede point (`begin_restore`'s
predecessor demotion; SWA's `_supersede`) moved earlier, to READY:

- That point demotes the one image the restored image's record names as its
  predecessor, linked by `rerank_checkpoints` once the request that stored it
  has ended. READY comes one batch after the store begins, while that request
  still runs, so at READY there is no link yet. The anchors released here are
  matched by their position on the prompt chain instead, which needs no link.
- With the switch off (the default) that point must keep doing what it does
  on main: demote, not release, and only once a successor is restored, so the
  next turn can still fall back to the older image. What this switch adds is
  the release at READY, for the turns whose successor is never restored.
"""

from __future__ import annotations

from weakref import WeakKeyDictionary

from atom.model_engine.page_unit_checkpoint import READY, PageUnitCheckpointStore
from atom.model_engine.sequence import Sequence
from atom.model_engine.state_pool import StateSlotPool
from atom.utils import envs

# `_positions`' value for a seq not cached yet: its list is no seq's chain.
_NO_POSITIONS: tuple[list[int], int, dict[int, int]] = ([], -1, {})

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
        restored_are_anchors: bool,
    ) -> None:
        self.store = store
        # Whether an image loaded back from the CPU tier counts as an anchor
        # (`on_adopted`): only when the tier can hold nothing but prompt-end
        # anchors and decode images (no interval grid, no demand rung).
        self.restored_are_anchors = restored_are_anchors
        # seq -> its full prompt-block hash chain (`BlockManager.full_prompt_chain`).
        self.chain_of = chain_of
        # seq -> the hash its prompt-end anchor store was queued under
        # (`on_queued`, the one place that decides it). That image is kept. Kept
        # through a free (the same object): stores queued before it begin
        # after it, and a re-admission that resumes from this image does not
        # queue it again.
        self._anchor_hash: WeakKeyDictionary[Sequence, int] = WeakKeyDictionary()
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
        self._positions: WeakKeyDictionary[
            Sequence, tuple[list[int], int, dict[int, int]]
        ] = WeakKeyDictionary()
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
    def on_queued(self, seq, h: int, pos: int) -> None:
        """A store for `seq` at `h`, `pos` tokens in, was queued: it is the
        prompt-end anchor if filed where `seq` files that anchor, the forward's
        grid position (`BlockManager.midstep_anchor`) or, without a midstep
        plan, `checkpoint_end_pos`. A kept position is at least one hash block
        (`BlockManager.checkpointers_at`), so `pos` is never 0 here."""
        if pos == StateSlotPool._anchor_of(seq):
            self._anchor_hash[seq] = h

    def on_store_begun(self, seq, h: int) -> None:
        """File the prompt-chain hashes in front of `h` with the store just
        begun at `h` (`note_supersedes`). A decode image (past the prompt)
        supersedes nothing: the next turn may re-render the response and fall
        back to the prompt-end anchor."""
        chain = self.chain_of(seq)
        cached_chain, cached_len, position_of = self._positions.get(seq, _NO_POSITIONS)
        if cached_chain is not chain or cached_len != len(chain):
            # Reversed, so a repeated hash keeps its first position (`chain.index`).
            position_of = dict(zip(reversed(chain), range(len(chain) - 1, -1, -1)))
            self._positions[seq] = (chain, len(chain), position_of)
        cut = position_of.get(h, -1)
        if cut < 0:
            return
        own = self._anchor_hash.get(seq, -1)
        # A rung past its own anchor must not release that anchor.
        cut = min(cut, position_of.get(own, cut))
        self.note_supersedes(h, position_of, cut, own == h)

    def note_supersedes(
        self,
        prefix_hash: int,
        position_of: dict[int, int],
        cut: int,
        is_anchor: bool,
    ) -> None:
        """File the interior prompt-chain hashes a store being made at
        `prefix_hash` supersedes (those `position_of` places below `cut`), acted on
        once that store is READY, and whether the image is a prompt-end
        anchor (the only kind released)."""
        checkpoint_id = self.store.pending_id(prefix_hash)
        if checkpoint_id < 0:
            return
        if is_anchor:
            self._anchors.add(checkpoint_id)
        if cut:
            self._supersedes[checkpoint_id] = (position_of, cut)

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
        """Release READY prompt-end anchors filed under a hash `position_of` places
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

        One with an offload store dispatched (`_hash_in_flight`) is not touched
        at all: it stays READY and indexed until that store settles, and only
        then is it superseded (`on_offload_settled`), so no store ever runs
        against a record this changed. One pinned only by a restore is
        unindexed now and its units come back when the restore pin drops (as
        `unindex` does).
        """
        position_of, cut = superseded
        hit = False
        for prefix_hash, checkpoint_id in list(self.store.hash_to_checkpoint.items()):
            if (
                checkpoint_id == keep
                or position_of.get(prefix_hash, cut) >= cut
                or checkpoint_id not in self._anchors
            ):
                continue
            record = self.store.records[checkpoint_id]
            if record.state != READY:
                continue
            hit = True
            if self.store._hash_in_flight(prefix_hash):
                self._supersede_after_offload.add(checkpoint_id)
                continue
            self._supersede_one(prefix_hash, checkpoint_id)
        self.supersede_landings += hit

    def _supersede_one(self, prefix_hash: int, checkpoint_id: int) -> None:
        # Pinned by a restore: `unindex` hides it now and its units come back
        # when the pin drops (`_release_restore_pin`).
        self.superseded_deferred += self.store.records[checkpoint_id].pin_count > 0
        self.superseded += 1
        self.store.unindex(prefix_hash)

    def on_offload_settled(self, prefix_hash: int) -> None:
        """An offload store of `prefix_hash` settled: supersede the checkpoint
        the index files there if it was held back for its offload store and no
        store of that hash is dispatched any more."""
        checkpoint_id = self.store.hash_to_checkpoint.get(prefix_hash, -1)
        if checkpoint_id not in self._supersede_after_offload:
            return
        if self.store._hash_in_flight(prefix_hash):
            return
        self._supersede_after_offload.discard(checkpoint_id)
        if self.store.records[checkpoint_id].state != READY:
            return
        self.superseded_after_offload += 1
        self._supersede_one(prefix_hash, checkpoint_id)

    def on_offload_reclaimed(self, checkpoint_id: int) -> None:
        """The stale reclaimer took back an offload pin of `checkpoint_id`."""
        self._supersede_after_offload.discard(checkpoint_id)

    def on_release(self, checkpoint_id: int) -> None:
        """`checkpoint_id`'s record is being released."""
        self._supersedes.pop(checkpoint_id, None)
        self._anchors.discard(checkpoint_id)
        self._supersede_after_offload.discard(checkpoint_id)


def attach_supersede_policy(coordinator, chain_of, restored_are_anchors: bool) -> None:
    """Hang a `SupersedePolicy` on `coordinator`'s store when
    `ATOM_SCHED_DROP_SUPERSEDED_CKPT` is on."""
    if envs.ATOM_SCHED_DROP_SUPERSEDED_CKPT:
        store = coordinator.store
        store.policy = SupersedePolicy(store, chain_of, restored_are_anchors)
