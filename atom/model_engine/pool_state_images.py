# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Checkpoint images a KV pool keeps once they leave HBM.

The Mooncake Store's state tier keeps a copy-checkpointed state's images
beyond HBM: a READY image is put into the Store under a key of its layout and
hash, found again by a probe and loaded back into a request's slot. A pool
other ranks share (`umbp_pool`) keeps them the same way, with the pool as the
container and its copies as the transport, so the HBM side is the same
machinery: PAGE checkpoints (`PageUnitCheckpointStore`), the state gate,
`StateRebuild` and an optimistic index (`StateOffloadIndex`).

* An image goes into the pool when it leaves HBM, not when it is READY: once
  it is evicted, or its boundary block is (`PageUnitCheckpointStore.
  image_sink`). Its raw units are published under keys of their own
  (`state_offload.pool_image_unit_hashes`) and released, so the pool keeps them
  as it keeps any cached block: in HBM until evicted, then in its store. Not a
  demoted image (a successor took over), nor one a rebuild from the prompt
  would replace (`StateRebuild.tokens` or less of prompt behind it).
* A request whose ask of other pools reaches past the last image HBM holds
  brings an image the catalogue names back before admission
  (`BlockManager._fetch_shared_prefix`): claimed back whole while its units
  are still cached in this pool (no copy, no RPC), else with the prefix's copy
  (`KVBlockPool.fetch_async`'s `image`), its units verified first and copied
  into fresh ones. Either way it is adopted as a READY HBM checkpoint and held
  for the request until its admission, and the gate and the restore are
  HBM's. A short, failed or vanished image leaves the catalogue; the request
  then resumes lower, or on a rebuilt state. A copy that stops before an
  image's units says nothing of the image, which stays. A request that waits
  for an image another request's copy may bring asks for it itself once that
  copy is over without it.
* Only this process finds the images it put there: the keys carry a random
  incarnation, since what an image's bytes mean depends on how this process
  lays its PAGE units out (`state_key_prefixes`' layout id and the stage
  geometry). Another process, or this one restarted, rebuilds instead.
"""

from __future__ import annotations

import logging
import secrets
from collections.abc import Hashable
from math import inf
from time import monotonic
from weakref import WeakKeyDictionary

from atom.model_engine.state_offload import (
    POOL_IMAGE_NAMESPACE,
    StateOffloadIndex,
    pool_image_unit_hashes,
    state_key_prefixes,
)

logger = logging.getLogger("atom")

#: How long an image brought back for a waiting request is held for it before
#: its admission (`PoolStateImages.expire`).
ADMISSION_HOLD_S = 30.0


class PoolImageAsk:
    """The images one ask of other pools may bring along: what
    `KVBlockPool.fetch_async` takes as `image`.

    `candidates`: `(blocks, prefix hash, unit keys)`, right to left, `blocks`
    the asked chain's blocks the image's boundary needs. `kv_blocks`: the
    asked chain's blocks worth copying without any of them (to the rebuild
    rung, or to an image already held). `unit_owner`: whose raw units the
    landed units become. The pool reports every candidate once: the image it
    brings (`landed`), and each one it does not, with why (`lost`).
    """

    __slots__ = ("_images", "blocks", "candidates", "kv_blocks", "owner", "seq_id")

    def __init__(self, images, seq_id, candidates, kv_blocks: int) -> None:
        self._images = images
        self.seq_id = seq_id
        self.owner = ("pool-image", seq_id)
        self.candidates = [(blocks, h, keys) for blocks, h, keys, _ in candidates]
        # The boundary of each candidate, in the request's hash blocks.
        self.blocks = {h: boundary for _, h, _, boundary in candidates}
        self.kv_blocks = kv_blocks

    @property
    def unit_owner(self) -> Hashable:
        return ("state-transfer", self.owner)

    def landed(self, prefix_hash: int, unit_ids: list[int]) -> None:
        self._images._landed(self, prefix_hash, unit_ids)

    def lost(self, prefix_hash: int, why: str) -> None:
        self._images._lost(self, prefix_hash, why)


class PoolStateImages:
    """The images a pool keeps for `coordinator`'s state (module doc)."""

    def __init__(self, coordinator, pool, *, rebuild, hash_block_size: int) -> None:
        self.coordinator = coordinator
        self.pool = pool
        self.rebuild = rebuild
        self.hash_block_size = int(hash_block_size)
        spec = coordinator.store.spec
        self.units = spec.units_per_checkpoint
        self.incarnation = secrets.randbits(64)
        self.key_prefix = state_key_prefixes(
            f"{POOL_IMAGE_NAMESPACE}/{self.incarnation:016x}", 0, 1, spec.layout_id
        )[0]
        # What was put into the pool, optimistic as the Store's index is: a
        # hash here was spilled once; a probe or a copy tells what is left.
        self.catalogue = StateOffloadIndex()
        # Images an ask may be bringing in, by hash: the request asking.
        self._loading: dict[int, Hashable] = {}
        # Requests waiting for an image another request is bringing in.
        self._waits: WeakKeyDictionary = WeakKeyDictionary()
        # Requests whose wait ended without that image in HBM: they ask for
        # it themselves (`reask_due`).
        self._missed: WeakKeyDictionary = WeakKeyDictionary()
        # request -> (checkpoint id, deadline) of the image held for it.
        self._admission: dict[Hashable, tuple[int, float]] = {}
        # Requests with a reservation (ATOM_POOL_RESERVE_PASSES): the image
        # held for one has no deadline, it goes with the reservation. A copy
        # that lands after its request went holds its image as without one.
        self.reserved: set[Hashable] = set()
        self.spills = 0
        self.spills_skipped_demoted = 0
        self.spills_skipped_short = 0
        self.spills_skipped_private = 0
        self.claims = 0
        self.fetches = 0
        self.fetches_failed = 0
        self.fetches_untried = 0
        self.verify_misses = 0
        self.loads_no_room = 0
        self.pins_expired = 0
        self.reasks = 0
        coordinator.store.image_sink = self.spill
        coordinator.images = self
        # Raw units the pool's shared part first, where they can stay.
        pool.units_ride_pool = True
        logger.info(
            "[State Cache] checkpoint images leaving HBM stay in the KV pool "
            "(units=%d, from %d tokens; found by this process only)",
            self.units,
            rebuild.tokens,
        )

    def unit_hashes(self, prefix_hash: int) -> list[int]:
        """The pool keys of image `prefix_hash`'s units, in unit order."""
        return pool_image_unit_hashes(self.key_prefix, prefix_hash, self.units)

    # -------------------------------- spill -------------------------------- #
    def spill(self, record, owner: Hashable) -> bool:
        """`PageUnitCheckpointStore.image_sink`: keep an image leaving HBM in
        the pool, releasing its units; False leaves the release to the store."""
        if record.demoted:
            self.spills_skipped_demoted += 1
            return False
        if record.boundary_blocks * self.hash_block_size < self.rebuild.tokens:
            # Short of a ring: a prefill from the prompt's start rebuilds it
            # for less than a rebuild costs anyway.
            self.spills_skipped_short += 1
            return False
        keys = self.unit_hashes(record.prefix_hash)
        if not self.pool.spill_units(record.unit_ids, owner, keys):
            # Its units lie in the private part, which no other pool reads.
            if not self.spills_skipped_private:
                logger.info(
                    "[State Cache] a checkpoint image in the KV pool's private "
                    "part leaves HBM for good: images stay only in its UMBP "
                    "part (counted as image_spills_skipped_private)"
                )
            self.spills_skipped_private += 1
            return False
        self.catalogue.note_stored(record.prefix_hash)
        self.catalogue.stores_attempted += 1
        self.catalogue.stores_completed += 1
        self.spills += 1
        return True

    # -------------------------------- plan --------------------------------- #
    def plan(
        self, seq, chain: list[int], local: int, n: int, rung: int, end: int
    ) -> tuple[int, PoolImageAsk | None]:
        """For `seq` about to ask other pools for `chain[local:end]`, `rung` the
        furthest boundary a hit can resume at without an image of the pool's
        (the rebuild rung, or an image HBM holds): the images the catalogue
        names past `rung` and up to `n`, right to left. The rightmost one
        still cached here whole is claimed back at once and ends the walk, as
        does one another request is bringing in (`waits`); those to its right,
        worth more if they can be had, go into the ask. Returns where the ask
        of KV ends and the image ask, if any. An image held for `seq` since an
        earlier ask (ATOM_POOL_COPY_REASK_S) stays held: the walk lies past it,
        and one it brings takes its place (`_hold`)."""
        self._waits.pop(seq, None)
        self._missed.pop(seq, None)
        candidates, floor = [], max(end, local)
        for b in range(n, rung, -1):
            h = chain[b - 1]
            if not self.catalogue.could_serve(h) or self.coordinator.contains(h):
                continue
            loader = self._loading.get(h)
            if loader is not None and loader != seq.id:
                if self.pool.fetch_pending(loader):
                    self._waits[seq] = (h, b)
                    floor = max(floor, b)
                    break
                del self._loading[h]
            keys = self.unit_hashes(h)
            if None not in self.pool.image_unit_slots(keys) and self._claim(
                seq.id, h, b, keys
            ):
                floor = max(floor, b)
                break
            candidates.append((b - local, h, keys, b))
        if not candidates:
            return floor, None
        for _, h, _, _ in candidates:
            self._loading[h] = seq.id
        ask = PoolImageAsk(self, seq.id, candidates, max(0, floor - local))
        return max(floor, candidates[0][3]), ask

    def waits(self, seq) -> bool:
        """Whether `seq` waits for an image another request is bringing in.
        A wait that ends with the image not in HBM (that request's copy did
        not bring it, or lost it) leaves `seq` to ask for it itself
        (`reask_due`)."""
        waited = self._waits.get(seq)
        if waited is None:
            return False
        h, _ = waited
        loader = self._loading.get(h)
        if loader is not None and self.pool.fetch_pending(loader):
            return True
        del self._waits[seq]
        if not self.coordinator.contains(h):
            self._missed[seq] = waited
        return False

    def reask_due(self, seq) -> bool:
        """Whether `seq` is to ask other pools again, now for an image it
        waited for and did not get (`waits`): once its own copy is over too,
        and unless an image held for it lies at or past that one's boundary.
        A probe; `take_reask` takes it."""
        if self.waits(seq) or self.pool.fetch_pending(seq.id):
            return False
        missed = self._missed.get(seq)
        if missed is None:
            return False
        h, boundary = missed
        if self.coordinator.contains(h) or self._held_blocks(seq.id) >= boundary:
            del self._missed[seq]  # it has an image to resume from there
            return False
        return True

    def take_reask(self, seq) -> bool:
        """`reask_due`, taken: the caller asks again. Once a wait."""
        if not self.reask_due(seq):
            return False
        del self._missed[seq]
        self.reasks += 1
        return True

    # ------------------------------- arrival ------------------------------- #
    def _claim(self, seq_id, h: int, boundary_blocks: int, keys) -> bool:
        """Take image `h` back while its units are still cached here."""
        owner = ("pool-image", seq_id, h)
        units = self.pool.claim_image_units(keys, ("state-transfer", owner))
        if units is None:
            return False
        self._adopt(seq_id, owner, h, units, boundary_blocks)
        self.claims += 1
        return True

    def _landed(self, ask: PoolImageAsk, h: int, unit_ids: list[int]) -> None:
        if self._loading.get(h) == ask.seq_id:
            del self._loading[h]
        self.catalogue.loads_attempted += 1
        self.catalogue.loads_completed += 1
        self.fetches += 1
        self._adopt(ask.seq_id, ask.owner, h, unit_ids, ask.blocks.get(h, 0))

    def _adopt(
        self, seq_id, owner: Hashable, h: int, units: list[int], boundary_blocks: int
    ) -> None:
        """Make `units` (raw units of `("state-transfer", owner)`) image `h`'s
        READY checkpoint, held for request `seq_id` until its admission."""
        coordinator = self.coordinator
        if coordinator.take_transfer_units(owner, lambda: units) is None:
            self.pool.release_units(units, ("state-transfer", owner))
            return
        if coordinator.adopt_transfer_units(owner, h, boundary_blocks):
            self._hold(seq_id, h)

    def _lost(self, ask: PoolImageAsk, h: int, why: str) -> None:
        """An image the ask did not bring: `stale` (short where the probe
        looked) or `failed` (the copy reached its units and did not land them
        all) leave the catalogue; `untried` (the copy ended before its units,
        stopped in the KV ahead of them or raised) is an attempt with no
        outcome, as an abandoned load is to the Store's tier; `room`,
        `touched`, `abandoned` and `unchosen` (another candidate rode the
        copy, or none did) say nothing of the image. A request waiting for it
        asks again (`waits`)."""
        if self._loading.get(h) == ask.seq_id:
            del self._loading[h]
        if why == "stale":
            self.verify_misses += 1
            self.catalogue.forget(h)
        elif why == "failed":
            self.fetches_failed += 1
            self.catalogue.loads_attempted += 1
            self.catalogue.loads_failed += 1
            self.catalogue.forget(h)
        elif why == "untried":
            self.fetches_untried += 1
            self.catalogue.loads_attempted += 1
        elif why == "room":
            self.loads_no_room += 1

    # ------------------------------ admission ------------------------------ #
    def _hold(self, seq_id, h: int) -> None:
        checkpoint_id = self.coordinator.store.pin_admission(h)
        if checkpoint_id >= 0:
            self.release_admission(seq_id)
            kept = seq_id in self.reserved
            until = inf if kept else monotonic() + ADMISSION_HOLD_S
            self._admission[seq_id] = (checkpoint_id, until)

    def hold_here(self, seq_id, h: int) -> None:
        """Hold image `h`, if HBM has it, for `seq_id`, which resumes from it
        unless its copy brings one further on."""
        self._hold(seq_id, h)

    def _held_blocks(self, seq_id) -> int:
        """The boundary, in hash blocks, of the image held for `seq_id`;
        0 for none."""
        held = self._admission.get(seq_id)
        if held is None:
            return 0
        record = self.coordinator.store.records.get(held[0])
        return 0 if record is None else record.boundary_blocks

    def release_admission(self, seq_id) -> None:
        """Let go of the image held for `seq_id`: it was admitted (its restore
        holds what it needs) or it went. One held for it later takes its place
        (`_hold`)."""
        held = self._admission.pop(seq_id, None)
        if held is not None:
            self.coordinator.store.release_admission_pin(held[0])

    def expire(self) -> None:
        """Let go of holds past `ADMISSION_HOLD_S`, and forget the loads of
        requests no longer asking. Once a scheduling pass."""
        if self._admission:
            now = monotonic()
            for seq_id in [s for s, (_, end) in self._admission.items() if end <= now]:
                self.pins_expired += 1
                self.release_admission(seq_id)
        if self._loading:
            pending = self.pool.fetch_pending
            self._loading = {h: s for h, s in self._loading.items() if pending(s)}

    def clear(self) -> None:
        """Forget every image: the pool dropped them (`clear_index`)."""
        for seq_id in list(self._admission):
            self.release_admission(seq_id)
        self.catalogue = StateOffloadIndex()
        self._loading.clear()
        self._waits.clear()
        self._missed.clear()

    def stats(self) -> dict[str, int]:
        """Counters for the `state checkpoints:` line, beside the HBM fates:
        the catalogue's as an offload tier's index reports them."""
        catalogue = self.catalogue.stats()
        out = {
            f"state_offload_{key}": catalogue[key]
            for key in (
                "stores_completed",
                "loads_attempted",
                "loads_completed",
                "loads_failed",
                "indexed",
                "hashes_evicted",
            )
        }
        out.update(
            image_spills=self.spills,
            image_spills_skipped_demoted=self.spills_skipped_demoted,
            image_spills_skipped_short=self.spills_skipped_short,
            image_spills_skipped_private=self.spills_skipped_private,
            image_claims=self.claims,
            image_fetches=self.fetches,
            image_fetches_failed=self.fetches_failed,
            image_fetches_untried=self.fetches_untried,
            image_verify_misses=self.verify_misses,
            image_loads_no_room=self.loads_no_room,
            image_pins_expired=self.pins_expired,
            image_reasks=self.reasks,
        )
        return out
