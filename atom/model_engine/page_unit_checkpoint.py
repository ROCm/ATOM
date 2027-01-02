# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""State checkpoints backed by arbitrary PAGE-sized physical units."""

from __future__ import annotations

import logging
from collections import OrderedDict, deque
from collections.abc import Hashable, Iterator, Mapping
from dataclasses import dataclass, replace
from time import monotonic

from atom.kv_transfer.disaggregation.types import StateStoreOperationId
from atom.model_engine.block_pool import BlockPool, RetainingBlockPool
from atom.model_engine.sequence import Sequence
from atom.model_engine.state_cache import KEEP_SETTLED, KEEP_SNAPSHOT
from atom.model_ops.attentions.pool_layout.sub_pool_spec import page_entry_bytes

_CHANGE_LOG_LIMIT = 4096

logger = logging.getLogger("atom")

#: How many reclaimed store operations to remember. Only has to outlive a
#: report already on the wire, which is one step, so this is generous.
_RECLAIMED_MEMORY = 4096

COPYING = "COPYING"
READY = "READY"
EVICTING = "EVICTING"


@dataclass(frozen=True)
class PagedStateCheckpointSpec:
    """Runtime geometry for PAGE-backed state checkpoints."""

    page_unit_bytes: int
    slot_bytes: int
    layout_id: str
    # Bytes of a slot a checkpoint image actually holds, which is less than
    # all of them: a resumer reads only part of the slot it resumes into, and
    # a compressor whose next pool starts exactly at the boundary reads none
    # of its own. `slot_bytes` stays for three things that still want the
    # whole slot — the `image_bytes <= slot_bytes` sanity check below, the
    # geometry cross-check in `allocate_per_req_cache`, and the startup log
    # line that reports an image as a fraction of one.
    image_bytes: int
    # Pipeline stages hold images of different sizes in units of different
    # sizes, yet one scheduler hands every stage the same unit ids. These are
    # what the stages agreed on: the largest unit count any stage needs and
    # the bytes an op names (every stage's image, summed), which also splits
    # the stages' CPU state budget. 0 outside PP, where the image alone
    # decides both. `layout_id` is then the stages' joint id.
    pipeline_units: int = 0
    pipeline_op_bytes: int = 0
    # The PP stages holding a part of each image; empty when every stage does.
    pipeline_holders: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        # A PP stage holding none of a joint image has a 0-byte slot and image.
        floor = 0 if self.pipeline_units else 1
        for name, value, least in (
            ("page_unit_bytes", self.page_unit_bytes, 1),
            ("slot_bytes", self.slot_bytes, floor),
            ("image_bytes", self.image_bytes, floor),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < least:
                raise ValueError(f"{name} must be an integer >= {least}")
        if self.image_bytes > self.slot_bytes:
            raise ValueError(
                f"image_bytes {self.image_bytes} exceeds the {self.slot_bytes} "
                "a slot holds"
            )
        if not isinstance(self.layout_id, str) or not self.layout_id:
            raise ValueError("paged state checkpoints need a non-empty layout id")
        for name, value in (
            ("pipeline_units", self.pipeline_units),
            ("pipeline_op_bytes", self.pipeline_op_bytes),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if bool(self.pipeline_units) != bool(self.pipeline_op_bytes):
            raise ValueError("pipeline_units and pipeline_op_bytes are agreed together")
        if self.pipeline_holders and not self.pipeline_units:
            raise ValueError("pipeline_holders are agreed with the pipeline units")
        if self.pipeline_units and self.pipeline_units < self._own_units:
            raise ValueError(
                f"the stages agreed on {self.pipeline_units} units but this "
                f"image needs {self._own_units}"
            )
        if self.pipeline_op_bytes and self.pipeline_op_bytes < self.image_bytes:
            raise ValueError(
                f"pipeline_op_bytes {self.pipeline_op_bytes} is less than this "
                f"stage's own {self.image_bytes} B image"
            )

    @property
    def _own_units(self) -> int:
        return (self.image_bytes + self.page_unit_bytes - 1) // self.page_unit_bytes

    @property
    def units_per_checkpoint(self) -> int:
        return self.pipeline_units or self._own_units

    @property
    def op_bytes(self) -> int:
        """The `total_bytes` a store or restore op names for one image."""
        return self.pipeline_op_bytes or self.image_bytes

    def for_pipeline(
        self, layout_id: str, units: int, op_bytes: int, holders: tuple[int, ...] = ()
    ) -> PagedStateCheckpointSpec:
        """This stage's spec under the geometry every stage agreed on."""
        return replace(
            self,
            layout_id=layout_id,
            pipeline_units=units,
            pipeline_op_bytes=op_bytes,
            pipeline_holders=holders,
        )

    def to_wire(self) -> dict[str, int | str]:
        wire: dict[str, int | str] = {
            "page_unit_bytes": self.page_unit_bytes,
            "slot_bytes": self.slot_bytes,
            "image_bytes": self.image_bytes,
            "layout_id": self.layout_id,
        }
        # Only when set: the wire form names the LMCache MP namespace, which
        # must not move for a run that is not pipelined.
        if self.pipeline_units:
            wire["pipeline_units"] = self.pipeline_units
            wire["pipeline_op_bytes"] = self.pipeline_op_bytes
        if self.pipeline_holders:
            wire["pipeline_holders"] = list(self.pipeline_holders)
        return wire

    @classmethod
    def from_wire(cls, wire: object) -> PagedStateCheckpointSpec:
        if not isinstance(wire, Mapping):
            raise TypeError("paged state checkpoint spec must be a mapping")
        expected = {"page_unit_bytes", "slot_bytes", "image_bytes", "layout_id"}
        pipelined = expected | {"pipeline_units", "pipeline_op_bytes"}
        held = pipelined | {"pipeline_holders"}
        if set(wire) not in (expected, pipelined, held):
            raise ValueError(
                "invalid paged state checkpoint spec fields: "
                f"expected={sorted(expected)}, {sorted(pipelined)} or "
                f"{sorted(held)}, got={sorted(wire)}"
            )
        return cls(
            page_unit_bytes=wire["page_unit_bytes"],  # type: ignore[arg-type]
            slot_bytes=wire["slot_bytes"],  # type: ignore[arg-type]
            image_bytes=wire["image_bytes"],  # type: ignore[arg-type]
            layout_id=wire["layout_id"],  # type: ignore[arg-type]
            pipeline_units=wire.get("pipeline_units", 0),  # type: ignore[arg-type]
            pipeline_op_bytes=wire.get("pipeline_op_bytes", 0),  # type: ignore[arg-type]
            pipeline_holders=tuple(wire.get("pipeline_holders", ())),  # type: ignore[arg-type]
        )


def published_page_unit_bytes(builder) -> int:
    """Bytes of one PAGE unit a checkpoint transfer publishes for `builder`.

    The state image lives in the target's own PAGE rows, so the unit is the
    target builder's share of the paged class, not the merged entry: a draft
    KV pool joined to the same class is ordinary KV after those rows. A
    backend whose charged share exceeds what it publishes (alignment padding
    that is not a region) narrows it with `checkpoint_page_unit_bytes()`;
    `None` keeps the share.
    """
    unit = page_entry_bytes(builder.sub_pool_specs())
    if unit <= 0:
        raise RuntimeError(f"{type(builder).__name__} declares no PAGE bytes")
    published_unit = getattr(builder, "checkpoint_page_unit_bytes", None)
    published = published_unit() if callable(published_unit) else None
    if published is None:
        return unit
    published = int(published)
    if published <= 0 or published > unit:
        raise RuntimeError(
            f"checkpoint PAGE unit is {published} B but "
            f"{type(builder).__name__} declares {unit} B per block"
        )
    return published


def checkpoint_copy_ops_per_batch(max_num_seqs: int) -> int:
    """PAGE checkpoint copies one batch's descriptor holds, stores and restores.

    One store and one restore per sequence. The runner sizes its pinned
    descriptor staging with this (`AttentionMetadataBuilder.
    _checkpoint_staging`), and the coordinator bounds how many queued midstep
    stores one batch begins with it (`attach_midstep_scratch`). Both read it
    from here: a coordinator that began more than the staging holds would make
    `build()` raise mid-serving.
    """
    return 2 * int(max_num_seqs or 0)


@dataclass(frozen=True)
class CheckpointStoreOp:
    """Scatter the checkpointed part of an Active Slot into PAGE units."""

    src_slot: int
    unit_ids: tuple[int, ...]
    total_bytes: int
    layout_id: str
    # A decode boundary's verify step, the scratch slot the backend builds the
    # image of that step in, and the slot a verify left that step's state in
    # when it leaves one per step; -1 for a slot that already holds it whole.
    step: int = -1
    scratch_slot: int = -1
    step_slot: int = -1


@dataclass(frozen=True)
class CheckpointRestoreOp:
    """Gather one ordered PAGE-unit image back into an Active Slot."""

    dst_slot: int
    unit_ids: tuple[int, ...]
    total_bytes: int
    layout_id: str


@dataclass
class CheckpointRecord:
    prefix_hash: int
    unit_ids: tuple[int, ...]
    state: str = COPYING
    pin_count: int = 0
    # Times restored (`begin_restore`), not distinct requests: a shared
    # prefix, or one conversation again after a preemption or a fallback.
    restores: int = 0
    # The image the storing request resumed from, or -1. Demoted the first
    # time this one is restored; see
    # `PagedStateCheckpointCoordinator.rerank_checkpoints`.
    predecessor: int = -1


@dataclass(frozen=True)
class SuspendedCheckpointRestore:
    """A queued restore removed from execution while retaining its source pin."""

    checkpoint_id: int
    operation: CheckpointRestoreOp


@dataclass
class _OffloadPin:
    """A store that has been dispatched to the worker but not yet indexed.

    Two-phase, because a store's life has two independent ends. The PAGE units
    it gathers are the KV pool's and are free the moment the D2H gather drains
    (`source_released`); whether the CPU `batched_put` then succeeded is decided
    strictly afterwards and cannot touch them. The pin therefore holds the units
    only until the source is released, but the *record itself* stays in
    `_offload_pins` until the index report lands -- so `has_offload_pins` and
    `_hash_in_flight`, which mean "dispatched but unreported", keep answering
    from dispatch all the way to the report, across the gap the source release
    opens in the middle.
    """

    checkpoint_id: int
    pinned_at: float
    source_released: bool = False
    # Explicit connector leases may still have DMA reading their PAGE units
    # after a timeout. Only a release or terminal completion can end them.
    timeout_reclaimable: bool = True


class PageUnitCheckpointStore:
    """Content index and ownership table for split state images."""

    def __init__(
        self,
        pool: BlockPool,
        spec: PagedStateCheckpointSpec,
        offload_sink: bool = False,
        owner_kind: str = "state-checkpoint",
    ):
        self.pool = pool
        pool.stamp_release = True
        # Queue-aware retention orders the victims only over a pool built
        # with it (`RetainingBlockPool`). Chosen here, so a store over a plain
        # pool runs the plain victim order at its own cost.
        self.retaining = isinstance(pool, RetainingBlockPool)
        if self.retaining:
            self._next_victim = self._next_victim_by_claim
            self._colder_victim = self._colder_victim_by_claim
        self.spec = spec
        # What the pool's raw-unit table calls the owner of this store's images, so that two stores over one pool never share an owner key.
        self.owner_kind = owner_kind
        # Other stores over the same pool: their READY images are units this one may spend too, coldest first (`share_pool`).
        self.peers: tuple[PageUnitCheckpointStore, ...] = ()
        # Whether anything downstream can carry a store. False leaves the
        # offload queue permanently empty and takes no pins, which is what a
        # deployment with no CPU tier must cost: a pin nobody releases would
        # hold 127 blocks per checkpoint out of the pool forever.
        self._offload_sink = offload_sink
        self.hash_to_checkpoint: dict[int, int] = {}
        # Bumped whenever the READY set can change (publish, unindex, evict,
        # release, clear), so callers can cache `contains` answers. The log
        # names the hash behind each recent bump (None: every hash), so a
        # caller can invalidate only the answers that bump can affect.
        self.generation = 0
        self._changes: deque[tuple[int, int | None]] = deque(maxlen=_CHANGE_LOG_LIMIT)
        self.records: dict[int, CheckpointRecord] = {}
        self._pending_by_hash: dict[int, int] = {}
        # READY checkpoints, coldest first, each with the `monotonic()` time it
        # was last useful: stored, restored, or its storing request finished.
        # A demoted image (`demote`) sits at the front with time -inf.
        self._lru: OrderedDict[int, float] = OrderedDict()
        self._inflight_stores: list[int] = []
        self._queued_restores: list[tuple[int, CheckpointRestoreOp]] = []
        self._inflight_restores: list[int] = []
        self._next_checkpoint_id = 0
        self.evictions = 0
        # Checkpoints that reached READY and have not been offered to the CPU
        # tier yet. Candidates only: NOT pinned, so one still counts as free
        # space and `_next_victim` may spend it. The pin is taken later, in
        # `take_offload_stores`, and only for the few actually in flight.
        self._offload_ready: deque[int] = deque()
        # Ceiling on that backlog. Under sustained tier backpressure the drain
        # loop in `take_offload_stores` exits at its first iteration -- pins
        # already at `max_inflight` -- and so never reaches the stale-drop that
        # otherwise clears spent nominations. An unbounded nomination stream
        # would then grow `_offload_ready` without limit with ids whose
        # checkpoints have long since been evicted. A nomination is unpinned and
        # the pool may spend its checkpoint anyway, so dropping the oldest
        # (coldest) on overflow costs a missed offload, never a lost image: the
        # checkpoint stays HBM-resident until it is evicted. Sized well above
        # any real in-flight-plus-waiting count so it only bites a runaway.
        self._offload_backlog_cap = 8192
        self.offload_nominations_dropped = 0
        # A record-lifecycle policy (`supersede.SupersedePolicy`,
        # `ATOM_SCHED_DROP_SUPERSEDED_CKPT`) or None: told when a record is
        # READY, when an offload store of it settles or its pin is reclaimed,
        # and when the record is released.
        self.policy = None
        # StateStoreOperationId -> _OffloadPin (checkpoint, when pinned, whether
        # the source units are already back).
        # A store's report carries no request -- by the time one lands its owner
        # is long gone -- so the hash is the only thing left to name it by. The
        # hash ALONE is not an identity though: the same prefix is stored again
        # after an eviction or a load miss, and `KVOutputAggregator` tombstones
        # every `(channel, operation_id)` it has taken quorum on, so the second
        # store under a bare hash was dropped as a duplicate -- its pin held
        # until stale reclamation and its bytes never re-indexed. The
        # generation separates the attempts, and keying the pins by the whole
        # operation is also what stops a late report from an earlier attempt
        # from settling a newer pin for the same hash.
        self._offload_pins: dict[StateStoreOperationId, _OffloadPin] = {}
        self._offload_generation = 0
        self.offload_pins_reclaimed = 0
        # Operations whose pin the stale reclaimer took back. Bounded, because
        # this only has to outlive a report already on the wire. A store whose
        # source was reclaimed underneath it may not be indexed -- see
        # `was_reclaimed`.
        self._offload_reclaimed: OrderedDict = OrderedDict()

    @property
    def units_per_checkpoint(self) -> int:
        return self.spec.units_per_checkpoint

    def lookup(self, prefix_hash: int) -> int:
        checkpoint_id = self.hash_to_checkpoint.get(prefix_hash, -1)
        record = self.records.get(checkpoint_id)
        if record is None or record.state != READY:
            return -1
        return checkpoint_id

    def contains(self, prefix_hash: int) -> bool:
        return self.lookup(prefix_hash) >= 0

    def contains_or_pending(self, prefix_hash: int) -> bool:
        return self.contains(prefix_hash) or prefix_hash in self._pending_by_hash

    def pending_id(self, prefix_hash: int) -> int:
        """The checkpoint a store begun at `prefix_hash` fills, -1 for none."""
        return self._pending_by_hash.get(prefix_hash, -1)

    def _new_identity(self) -> int:
        checkpoint_id = self._next_checkpoint_id
        self._next_checkpoint_id += 1
        return checkpoint_id

    def _is_evictable(self, checkpoint_id: int, protected: int = -1) -> bool:
        """Whether this checkpoint may be spent. Eligibility, not policy.

        The one statement of what is evictable. Everything that asks about
        free units goes through it, so a new state, a grace period or a
        second kind of pin cannot leave two answers behind. Do not order
        here -- which eligible checkpoint to spend first is `_next_victim`.
        """
        record = self.records[checkpoint_id]
        return (
            checkpoint_id != protected
            and record.state == READY
            and record.pin_count == 0
        )

    def _evictable(self, protected: int = -1) -> Iterator[int]:
        """Every checkpoint that may be spent. Yield order carries no promise."""
        return (cid for cid in self._lru if self._is_evictable(cid, protected))

    def _next_victim(self, protected: int = -1) -> int:
        """Which eligible checkpoint to spend when the free list is short.

        Least recently used, which `_lru` already orders. Whether it goes
        before a cached prefix block is `_colder_victim`'s call. A
        different policy must not touch `_is_evictable`, which is the
        eligibility rule three callers share.
        """
        return next(self._evictable(protected), -1)

    def _next_victim_by_claim(self, protected: int = -1) -> int:
        """`_next_victim` with queue-aware retention on (`retaining`): a
        checkpoint whose boundary hash a waiting request will resume from is
        passed over while an unclaimed one is eligible, and among claimed ones
        the request served last loses first. Never passes over every eligible
        checkpoint, so `ensure_free_units` reaches the same answer.
        """
        rank_of = self.pool.retention
        if not rank_of:
            return next(self._evictable(protected), -1)
        victim, victim_rank = -1, -1
        for checkpoint_id in self._evictable(protected):
            rank = rank_of.get(self.records[checkpoint_id].prefix_hash)
            if rank is None:
                return checkpoint_id
            if rank > victim_rank:
                victim, victim_rank = checkpoint_id, rank
        return victim

    def has_available_units(
        self, count: int, protected_hash: int | None = None
    ) -> bool:
        """Whether `count` units could be had, evicting if it came to that.

        Asked once per waiting sequence in `can_allocate` and once per running
        one in the decode append room check, so it is per-sequence per-pass and the walk has to
        be paid for. Two things keep it cheap. The free list is checked first,
        which is the whole answer whenever the pool is not tight. And the walk
        below stops at the shortfall rather than totalling the cache: the
        question is whether the eligible set reaches `count`, not how large it
        is, and a warm pool holds `num_kvcache_blocks / units_per_checkpoint`
        checkpoints -- thousands, walked for an answer a couple of them settle.

        Which checkpoints those are does not change the answer, only how soon
        the loop reaches it, so a future `_next_victim` cannot move this gate.
        """
        if count <= self.pool.num_free:
            return True
        protected = self.lookup(protected_hash) if protected_hash is not None else -1
        shortfall = count - self.pool.num_free
        for checkpoint_id in self._evictable(protected):
            shortfall -= len(self.records[checkpoint_id].unit_ids)
            if shortfall <= 0:
                return True
        for peer in self.peers:
            for checkpoint_id in peer._evictable():
                shortfall -= len(peer.records[checkpoint_id].unit_ids)
                if shortfall <= 0:
                    return True
        return False

    def ensure_free_units(self, count: int) -> bool:
        """Raise the free list to `count`, spending checkpoints where they are colder.

        Vacant units are taken first -- a caller asking for what is already
        there evicts nothing. Past them, a take spends cached prefix blocks in
        `BlockPool._take_free`'s order, and a checkpoint last used before the
        next such block was released is evicted instead
        (`_colder_victim`): both kinds of reusable content compete in one
        LRU. With queue-aware retention on (`retaining`) claims come
        first -- unclaimed content of either kind, then a later request's
        before an earlier one's -- and time decides only between equal claims.
        Each eviction returns a whole image's units, so the loop
        overshoots by at most one checkpoint.

        Unreachable counts are refused before anything is spent. The loop
        alone gives up only once it has evicted everything it can, so a count
        the cache cannot reach would destroy the cache on the way to saying
        no.
        """
        free = self.pool.num_free
        if count <= free:  # the steady state, before the generic checks
            if count <= free - self.pool.num_reusable_free:
                return True
            if not self.peers and self._colder_victim() < 0:
                return True
        elif not self.has_available_units(count):
            return False
        if self.peers:
            return self._ensure_free_units_shared(count)
        while True:
            if self.pool.num_free >= count:
                if self.pool.num_free - self.pool.num_reusable_free >= count:
                    return True
                victim = self._colder_victim()
                if victim < 0:
                    return True
            else:
                victim = self._next_victim()
                if victim < 0:
                    return False
            self._evict(victim)

    @staticmethod
    def _claim_rank_key(rank: float, used: float) -> tuple:
        """The order in which claimed content is spent: unclaimed first, then
        the later claim before the earlier one, and time only among equal
        claims."""
        return (0 if rank < 0 else 1, -rank if rank >= 0 else 0.0, used)

    @staticmethod
    def _colder_than_block(
        rank: float, used: float, block: float, released: float
    ) -> bool:
        if rank != block:
            return rank < 0 or rank > block >= 0
        return used < released

    def _coldest_of_all(self, before: float | None = None):
        """`(store, checkpoint id)` of the READY image, in this store or a peer's, that was used longest ago; None if none is spendable (or,
        with `before`, none was used before that time). With queue-aware
        retention on (`retaining`), unclaimed images go before claimed ones,
        a later claim before an earlier one, and `before` compares against the
        next reusable block by the same rule (`_colder_victim_by_claim`)."""
        rank_of = self.pool.retention if self.retaining else {}
        block_rank = -1 if self.retaining else None
        if rank_of and before is not None:
            next_rank = self.pool.next_reusable_rank()
            block_rank = -1 if next_rank is None else next_rank
        best = None
        for store in (self, *self.peers):
            checkpoint_id = store._next_victim()
            if checkpoint_id < 0:
                continue
            used = store._lru[checkpoint_id]
            if rank_of:
                rank = rank_of.get(store.records[checkpoint_id].prefix_hash, -1)
                if before is not None and not self._colder_than_block(
                    rank, used, block_rank, before
                ):
                    continue
                key = self._claim_rank_key(rank, used)
            else:
                if before is not None and not used < before:
                    continue
                key = (used,)
            if best is None or key < best[0]:
                best = (key, store, checkpoint_id)
        return None if best is None else (best[1], best[2])

    def _ensure_free_units_shared(self, count: int) -> bool:
        """`ensure_free_units` over this store and its peers: the images of all of them compete, with the cached blocks, in one LRU."""
        pool = self.pool
        while True:
            if pool.num_free >= count:
                if pool.num_free - pool.num_reusable_free >= count:
                    return True
                released = pool.next_reusable_release()
                victim = (
                    None if released is None else self._coldest_of_all(before=released)
                )
                if victim is None:
                    return True
            else:
                victim = self._coldest_of_all()
                if victim is None:
                    return False
            store, checkpoint_id = victim
            store._evict(checkpoint_id)

    def share_pool(self, *others: PageUnitCheckpointStore) -> None:
        """Let this store and `others`, which sit over the same pool, spend one another's images: a unit one of them is short of may be had
        by evicting the coldest image of any of them, or a cached block that is colder still.
        """
        stores = (self, *others)
        for store in stores:
            if store.pool is not self.pool:
                raise ValueError("stores that share units must share the pool")
            store.peers = tuple(o for o in stores if o is not store)

    def _colder_victim(self) -> int:
        """The checkpoint last used before the next cached block was released,
        or -1. That block is what a take spends once the vacant ones are gone.

        `_lru` is ordered by time, demoted images first at -inf, so a front
        entry no colder than the block settles it without a walk.
        """
        released = self.pool.next_reusable_release()
        if released is None or not self._lru:
            return -1
        if next(iter(self._lru.values())) >= released:
            return -1
        victim = self._next_victim()
        return victim if victim >= 0 and self._lru[victim] < released else -1

    def _colder_victim_by_claim(self) -> int:
        """`_colder_victim` with queue-aware retention on (`retaining`):
        unclaimed content goes before claimed content of either kind, a later
        claim before an earlier one, and only equal claims are weighed by
        time."""
        rank_of = self.pool.retention
        if not rank_of:
            return PageUnitCheckpointStore._colder_victim(self)
        released = self.pool.next_reusable_release()
        if released is None or not self._lru:
            return -1
        block = self.pool.next_reusable_rank()
        if block is None and next(iter(self._lru.values())) >= released:
            return -1  # no image is older than an unclaimed block
        block = -1 if block is None else block
        victim = self._next_victim()
        if victim < 0:
            return -1
        image = rank_of.get(self.records[victim].prefix_hash, -1)
        return (
            victim
            if self._colder_than_block(image, self._lru[victim], block, released)
            else -1
        )

    def touch(self, prefix_hash: int) -> None:
        """Mark `prefix_hash`'s READY image as used now."""
        checkpoint_id = self.lookup(prefix_hash)
        if checkpoint_id >= 0:
            self._lru.move_to_end(checkpoint_id)
            self._lru[checkpoint_id] = monotonic()

    def set_predecessor(self, prefix_hash: int, predecessor: int) -> None:
        checkpoint_id = self.lookup(prefix_hash)
        if checkpoint_id >= 0:
            self.records[checkpoint_id].predecessor = predecessor

    def take_predecessor(self, prefix_hash: int) -> int:
        """The predecessor `prefix_hash`'s READY image names, once, or -1."""
        checkpoint_id = self.lookup(prefix_hash)
        if checkpoint_id < 0:
            return -1
        record = self.records[checkpoint_id]
        predecessor, record.predecessor = record.predecessor, -1
        return predecessor

    def demote(self, prefix_hash: int) -> bool:
        """Make `prefix_hash`'s READY image the first to evict; False if it is
        no longer held, or if it has been restored more than once (a shared
        prefix, or one conversation again after a preemption or a fallback).

        Not released: a request that shares the prefix may still restore it,
        and `begin_restore` then moves it back to the warm end.
        """
        checkpoint_id = self.lookup(prefix_hash)
        if checkpoint_id < 0 or self.records[checkpoint_id].restores > 1:
            return False
        self._lru.move_to_end(checkpoint_id, last=False)
        self._lru[checkpoint_id] = float("-inf")
        return True

    def begin_store(self, prefix_hash: int, src_slot: int) -> CheckpointStoreOp | None:
        if self.lookup(prefix_hash) >= 0 or prefix_hash in self._pending_by_hash:
            return None
        needed = self.units_per_checkpoint
        # A store takes what its own image needs and nothing more. It used to
        # take a floor for live KV on top, which meant one accepted store
        # spent tens of checkpoints to build a cushion -- and the cushion
        # bought nothing: the pool cannot starve live KV. A READY unpinned
        # checkpoint is already counted as available by `has_available_units`,
        # so holding one costs live KV nothing; the unevictable set (COPYING,
        # or pinned by a restore) is created after every allocation in a pass
        # and resolved before the next one allocates; and every `_fresh_block`
        # sits behind a pin-aware check in its own pass, so the reachable
        # outcome is a refused admission, never the raise.
        #
        # A store that will be dropped has to cost nothing, which is what
        # `ensure_free_units` refusing before it evicts buys. Its answer is
        # read rather than assumed: `_next_victim` is meant to be replaced,
        # and a policy that passes over an eligible checkpoint would leave the
        # loop short after spending some -- taking an identity and a record
        # for a store that cannot happen would then be the second cost.
        if not self.ensure_free_units(needed):
            return None

        checkpoint_id = self._new_identity()
        owner = (self.owner_kind, checkpoint_id)
        unit_ids = self.pool.reserve_units(needed, owner)
        if unit_ids is None:
            return None
        record = CheckpointRecord(
            prefix_hash=prefix_hash,
            unit_ids=tuple(unit_ids),
        )
        self.records[checkpoint_id] = record
        self._pending_by_hash[prefix_hash] = checkpoint_id
        self._inflight_stores.append(checkpoint_id)
        return CheckpointStoreOp(
            src_slot=src_slot,
            unit_ids=record.unit_ids,
            total_bytes=self.spec.op_bytes,
            layout_id=self.spec.layout_id,
        )

    def restore_queued_for(self, dst_slot: int) -> bool:
        """Whether a queued restore will write `dst_slot` on the next batch."""
        return any(op.dst_slot == dst_slot for _cid, op in self._queued_restores)

    def begin_restore(
        self, prefix_hash: int, dst_slot: int
    ) -> CheckpointRestoreOp | None:
        checkpoint_id = self.lookup(prefix_hash)
        if checkpoint_id < 0:
            return None
        record = self.records[checkpoint_id]
        record.pin_count += 1
        record.restores += 1
        self._lru.move_to_end(checkpoint_id)
        self._lru[checkpoint_id] = monotonic()
        op = CheckpointRestoreOp(
            dst_slot=dst_slot,
            unit_ids=record.unit_ids,
            total_bytes=self.spec.op_bytes,
            layout_id=self.spec.layout_id,
        )
        self._queued_restores.append((checkpoint_id, op))
        return op

    def take_restore_ops(self) -> tuple[CheckpointRestoreOp, ...]:
        queued, self._queued_restores = self._queued_restores, []
        self._inflight_restores.extend(checkpoint_id for checkpoint_id, _ in queued)
        return tuple(op for _, op in queued)

    def cancel_queued_restore(self, dst_slot: int) -> None:
        kept: list[tuple[int, CheckpointRestoreOp]] = []
        for checkpoint_id, op in self._queued_restores:
            if op.dst_slot == dst_slot:
                self._release_restore_pin(checkpoint_id)
            else:
                kept.append((checkpoint_id, op))
        self._queued_restores = kept

    def suspend_queued_restore(
        self, dst_slot: int
    ) -> SuspendedCheckpointRestore | None:
        """Remove one queued restore without releasing its checkpoint pin.

        An external full-snapshot restore uses this to prevent an older local
        checkpoint copy from overwriting the destination SLOT later.  The
        caller must eventually either resume or release the returned lease.
        """
        found: SuspendedCheckpointRestore | None = None
        kept: list[tuple[int, CheckpointRestoreOp]] = []
        for checkpoint_id, op in self._queued_restores:
            if op.dst_slot == dst_slot:
                if found is not None:
                    raise AssertionError(
                        f"multiple queued checkpoint restores target slot {dst_slot}"
                    )
                found = SuspendedCheckpointRestore(checkpoint_id, op)
            else:
                kept.append((checkpoint_id, op))
        self._queued_restores = kept
        return found

    def resume_suspended_restore(self, restore: SuspendedCheckpointRestore) -> None:
        """Put a suspended restore back on the next maintenance batch."""
        record = self.records.get(restore.checkpoint_id)
        if record is None or record.pin_count <= 0:
            raise AssertionError("suspended checkpoint restore lost its source pin")
        self._queued_restores.append((restore.checkpoint_id, restore.operation))

    def release_suspended_restore(self, restore: SuspendedCheckpointRestore) -> None:
        """Release a suspended restore whose destination was filled elsewhere."""
        self._release_restore_pin(restore.checkpoint_id)

    def _note_change(self, prefix_hash: int | None) -> None:
        self.generation += 1
        self._changes.append((self.generation, prefix_hash))

    def _note_changes(self, prefix_hashes: tuple[int, ...]) -> None:
        """`_note_change` of each of `prefix_hashes`, in order."""
        first = self.generation + 1
        self.generation += len(prefix_hashes)
        self._changes.extend(zip(range(first, self.generation + 1), prefix_hashes))

    def changed_since(self, generation: int) -> set[int] | None:
        """Hashes whose READY state may have changed after ``generation``.

        None when that cannot be told: the log no longer reaches back that
        far, or a `clear` touched every hash.
        """
        if generation >= self.generation:
            return set()
        if not self._changes or self._changes[0][0] > generation + 1:
            return None
        changed: set[int] = set()
        for bumped_at, prefix_hash in reversed(self._changes):
            if bumped_at <= generation:
                break
            if prefix_hash is None:
                return None
            changed.add(prefix_hash)
        return changed

    def adopt_units(
        self, unit_ids: tuple[int, ...], owner: Hashable, prefix_hash: int
    ) -> bool:
        """Publish reserved units as a READY checkpoint without a copy.

        The units change owner in place, so no other allocation can observe
        them free in between. When `prefix_hash` is already READY or pending,
        the units are released instead and False is returned. The adopted
        checkpoint is not nominated for offload: it just arrived from that tier.
        """
        if self.contains_or_pending(prefix_hash):
            self.pool.release_units(unit_ids, owner)
            return False
        checkpoint_id = self._new_identity()
        self.pool.rekey_units(unit_ids, owner, (self.owner_kind, checkpoint_id))
        record = CheckpointRecord(
            prefix_hash=int(prefix_hash),
            unit_ids=tuple(unit_ids),
            state=READY,
        )
        self.records[checkpoint_id] = record
        self.hash_to_checkpoint[record.prefix_hash] = checkpoint_id
        self._lru[checkpoint_id] = monotonic()
        self._note_change(record.prefix_hash)
        if self.policy is not None:
            self.policy.on_adopted(checkpoint_id)
        return True

    def complete_inflight(self) -> None:
        stores, self._inflight_stores = self._inflight_stores, []
        for checkpoint_id in stores:
            record = self.records.get(checkpoint_id)
            if record is None:
                continue
            if self._pending_by_hash.get(record.prefix_hash) == checkpoint_id:
                del self._pending_by_hash[record.prefix_hash]
            if record.state == EVICTING:
                self._release_record(checkpoint_id)
                continue
            if record.state != COPYING:
                continue
            # Publish only after the scatter has ridden a batch.
            if self.lookup(record.prefix_hash) >= 0:
                self._release_record(checkpoint_id)
                continue
            record.state = READY
            self.hash_to_checkpoint[record.prefix_hash] = checkpoint_id
            self._note_change(record.prefix_hash)
            self._lru[checkpoint_id] = monotonic()
            self._queue_offload_store(checkpoint_id, record)
            if self.policy is not None:
                self.policy.on_ready(checkpoint_id)

        restores, self._inflight_restores = self._inflight_restores, []
        for checkpoint_id in restores:
            self._release_restore_pin(checkpoint_id)

    # ------------------------------- offload ------------------------------- #
    def _queue_offload_store(self, checkpoint_id: int, record) -> None:
        """Nominate this checkpoint for the CPU tier. Takes no pin.

        READY and nowhere else: `begin_store` is too early (the scatter has not
        ridden a batch, so the units hold no image yet) and `_evict`/`unindex`
        are too late (they fire when the pool wants those units *now*). READY is
        when the copy that writes the bytes has been issued -- not run, so the
        store fences on it -- and when the record is least wanted: it has just
        entered the LRU at the cold end.

        Nomination, not reservation: a queued candidate is unpinned, so
        `_next_victim` may still spend it. The pool never waits on the CPU tier.
        Dedup is free -- `begin_store` refuses a hash it already holds.
        """
        if not self._offload_sink:
            return
        self._offload_ready.append(checkpoint_id)
        # Bound the backlog (see `_offload_backlog_cap`). popleft-on-overflow
        # rather than a `deque(maxlen=)`: `take_offload_stores` re-queues
        # deferred nominations with `extendleft`, and a maxlen deque would evict
        # from whichever end an append pushed against -- dropping the freshly
        # re-queued oldest entries we take pains to preserve there.
        if len(self._offload_ready) > self._offload_backlog_cap:
            if self.offload_nominations_dropped == 0:
                logger.warning(
                    "state offload nomination backlog exceeded %d; dropping "
                    "oldest nominations. The CPU tier is draining checkpoints "
                    "slower than they reach READY -- offload is falling behind.",
                    self._offload_backlog_cap,
                )
            while len(self._offload_ready) > self._offload_backlog_cap:
                self._offload_ready.popleft()
                self.offload_nominations_dropped += 1

    @property
    def store_backlog(self) -> deque:
        """Nominations waiting for an in-flight slot. A gauge for the log."""
        return self._offload_ready

    def take_offload_stores(
        self, max_inflight: int
    ) -> list[tuple[StateStoreOperationId, tuple[int, ...]]]:
        """`(operation, unit_ids)` to hand the tier now, pinning each.

        The pin is taken HERE, not at READY, and that is what bounds it: a pin
        lives in this process while the D2H runs in the worker, so it spans
        several scheduler passes. Pinning at READY would make every checkpoint
        un-evictable for that window and break the admission invariant that a
        READY unpinned checkpoint counts as available to live KV.

        Over the cap, candidates wait rather than being dropped. Drained, not
        read: a second submission would store the same image twice and the
        second report would unpin a record the first released.

        Each hand-out gets its own generation, so a prefix stored again after
        an eviction is a different operation from the one that stored it
        before. Two attempts at the same hash may not be in flight at once --
        `_hash_in_flight` refuses that -- but they may follow one another
        closely enough that the earlier one's report is still on the wire.
        """
        out: list[tuple[StateStoreOperationId, tuple[int, ...]]] = []
        # Nominations whose hash is transiently in flight: held aside and
        # re-queued after the pass, NOT dropped (see below).
        deferred: list = []
        while self._offload_ready and len(self._offload_pins) < max_inflight:
            checkpoint_id = self._offload_ready.popleft()
            record = self.records.get(checkpoint_id)
            # Spent while it waited -- which nomination deliberately allows.
            # Terminal: there is nothing left to store, so drop it.
            if record is None or record.state != READY:
                continue
            if self._hash_in_flight(record.prefix_hash):
                # NOT terminal. The record is still READY and is a live, valid
                # nomination; its only problem is that an earlier generation of
                # the same hash is still on the wire (an eviction + re-store of
                # one prefix while the first store is mid-flight). Dropping it
                # here -- as a bare `continue` did -- lost this checkpoint image
                # from the store queue for good once the in-flight copy settled.
                # Defer it to a later pass instead. Held aside rather than
                # re-appended inside the loop so a hash that stays in flight
                # cannot spin this call.
                deferred.append(checkpoint_id)
                continue
            out.append(
                self._pin_offload_source(checkpoint_id, timeout_reclaimable=True)
            )
        # Re-queue the deferred nominations for the next drain, once the
        # colliding in-flight generation has had a chance to settle. The drain
        # is `popleft()` (oldest at the left), so `extend` would append these
        # older, already-waiting nominations *behind* newer ones and let them
        # starve until they age out at the `state != READY` check. Put them
        # back at the front, preserving their original oldest-first order.
        if deferred:
            self._offload_ready.extendleft(reversed(deferred))
        return out

    def acquire_checkpoint_source(
        self, prefix_hash: int, *, max_inflight: int | None = None
    ) -> tuple[StateStoreOperationId, tuple[int, ...]] | None:
        """Lease the existing READY image for an admitted external transfer.

        The caller must finish scheduler admission before acquiring this
        source. A lease pins the image's
        existing PAGE units; it neither copies an Active Slot nor queues a
        checkpoint. Missing, COPYING, or already dispatched hashes return
        None, as does a full optional operation limit. The limit includes
        operations whose source was released but whose result is outstanding.

        Release with `release_offload_store_source` once every reader has
        stopped, then `settle_offload_store` on terminal completion. Settlement
        can also release a source for a transfer known to have stopped or never
        started. These leases are never reclaimed by elapsed time: a missing
        report cannot prove that another process has stopped its DMA.
        """
        if max_inflight is not None and len(self._offload_pins) >= max_inflight:
            return None
        checkpoint_id = self.lookup(prefix_hash)
        if checkpoint_id < 0 or self._hash_in_flight(prefix_hash):
            return None
        return self._pin_offload_source(checkpoint_id, timeout_reclaimable=False)

    def _pin_offload_source(
        self, checkpoint_id: int, *, timeout_reclaimable: bool
    ) -> tuple[StateStoreOperationId, tuple[int, ...]]:
        record = self.records[checkpoint_id]
        self._offload_generation += 1
        op = StateStoreOperationId(int(record.prefix_hash), self._offload_generation)
        record.pin_count += 1
        self._offload_pins[op] = _OffloadPin(
            checkpoint_id, monotonic(), timeout_reclaimable=timeout_reclaimable
        )
        return op, record.unit_ids

    def _hash_in_flight(self, prefix_hash: int) -> bool:
        """Whether some generation of `prefix_hash` is already pinned.

        Kept from when the pins were keyed by hash: two live stores of one
        image would copy the same bytes twice and the second report would unpin
        a record the first already released. The generation exists to tell
        *sequential* attempts apart, not to license concurrent ones.
        """
        return any(op.prefix_hash == prefix_hash for op in self._offload_pins)

    def release_offload_store_source(self, op: StateStoreOperationId) -> None:
        """Phase one: the gather drained, so hand the PAGE units back now.

        This is the earlier of a store's two ends. It returns the units to the
        KV pool the instant the D2H copy is done reading them -- holding an
        image out of the pool across the subsequent CPU `batched_put` would cost
        reuse for a step that cannot touch the units. But it does NOT remove the
        operation from `_offload_pins`: the store is still dispatched-but-
        unreported, so `has_offload_pins` and `_hash_in_flight` must keep
        seeing it until the index report lands. It only marks the source gone,
        so the report (or a reclaim) does not release the same units twice.

        Idempotent, and matched on the whole operation: a release for a
        generation no longer here -- already reported, or reclaimed -- does
        nothing.
        """
        pin = self._offload_pins.get(op)
        if pin is None or pin.source_released:
            return
        pin.source_released = True
        self._release_offload_pin(pin.checkpoint_id)

    def settle_offload_store(self, op: StateStoreOperationId) -> None:
        """Phase two: the store reported, either way. Retire the operation.

        Removes the pin so `has_offload_pins`/`_hash_in_flight` stop seeing this
        operation -- the report is the true end of "dispatched but unreported".
        The units are normally already back (`release_offload_store_source` ran
        first); this is the backstop for a store that failed or reported before
        its source was released, so the units are freed here only when they were
        not freed there. Whether the hash becomes reachable is
        `StateOffloadIndex`'s business, not this one's.

        Matched on the whole operation: a report from an attempt whose pin was
        already reclaimed names a generation no longer here and settles
        nothing, rather than releasing a newer attempt's pin.
        """
        pin = self._offload_pins.pop(op, None)
        if pin is None:
            return
        if not pin.source_released:
            self._release_offload_pin(pin.checkpoint_id)
        if self.policy is not None:
            self.policy.on_offload_settled(op.prefix_hash)

    def has_offload_pins(self) -> bool:
        """Whether any dispatched store is still awaiting its index report.

        A pin lives here from the moment `take_offload_stores` hands a store to
        the worker until `settle_offload_store` retires it on the index report,
        or the last-resort `reclaim_stale_offload_pins` times it out. The source
        release in between hands the PAGE units back but leaves the pin, so this
        stays true across it: it is therefore true exactly while a store is
        dispatched-but-unreported, which is the interval the engine must keep
        polling across -- the report that clears the pin, and the reclaim that
        is its only other exit, both run only from `_poll_kv_transfer_progress`,
        which the idle loop skips once liveness reads False. Because reclaim
        shares this same dict, the signal cannot latch the busy loop: a lost
        report clears here when the reclaim fires.
        """
        return bool(self._offload_pins)

    def reclaim_stale_offload_pins(self, timeout_s: float) -> int:
        """Release pins whose report never came, after `timeout_s`.

        The pin lives here in the engine process and the D2H runs in the
        worker, so a lost report -- a crashed worker, a dropped completion --
        would hold a whole image out of the pool forever. This is the unit-side
        twin of `Scheduler._reconcile_stalled_deferred_saves`.

        **This is a last resort and it does not prove the reader stopped.** It
        used to be justified by LMCache's own pin timeout, on the grounds that
        by then upstream has force-unpinned and stopped reading. That argument
        does not hold for this source: a K3 state store bypasses
        `CacheEngine.store()` entirely and gathers ATOM PAGE units through
        `page_unit_views -> StagedTransfer.pack -> storage_manager.batched_put`,
        and those units are not covered by LMCache's GPU-source pin monitor.
        Nothing here can tell a lost report from a worker still inside the
        gather.

        What follows from that is not that the units may never be reclaimed --
        that would leak an image per dropped completion -- but that a store
        whose source was reclaimed can no longer be trusted: if the reader had
        not stopped, the pool may have handed those units to another request
        whose writes the gather then picked up, and the CPU image is a mix of
        two prefixes under the first one's hash. Resuming onto it is silent
        wrong output. So the operation is remembered here and
        `BlockManager.settle_state_store` refuses to index it. The reclaim
        recovers the memory and forfeits the entry, which is the only pair of
        outcomes this can honestly offer.

        Explicit `acquire_checkpoint_source` leases are excluded. Their
        connector must confirm source release or terminal completion; the
        legacy nomination path's timeout policy does not apply to them.
        """
        if timeout_s <= 0 or not self._offload_pins:
            return 0
        cutoff = monotonic() - timeout_s
        stale = [
            op
            for op, pin in self._offload_pins.items()
            if pin.timeout_reclaimable and pin.pinned_at <= cutoff
        ]
        for op in stale:
            pin = self._offload_pins.pop(op)
            self.offload_pins_reclaimed += 1
            if self.policy is not None:
                self.policy.on_offload_reclaimed(pin.checkpoint_id)
            if pin.source_released:
                # The gather already drained and the units are back; only the
                # index report was lost. Nothing to release again -- doing so
                # would underflow the record -- and nothing to forfeit: the
                # bytes are trustworthy because the reader provably stopped, so
                # a late report may still index the hash. This is a lost report,
                # not a taken-back source.
                logger.warning(
                    "state offload: store %s never reported after %.1fs; its "
                    "units were already returned at source release, so only "
                    "the index report is lost.",
                    op,
                    timeout_s,
                )
                continue
            # The source was never released, so the worker may still be inside
            # the gather. Taking the units back now means they cannot be
            # trusted: the pool may hand them to another request whose writes
            # this gather then picks up. Release and forfeit the entry.
            self._release_offload_pin(pin.checkpoint_id)
            self._offload_reclaimed[op] = None
            while len(self._offload_reclaimed) > _RECLAIMED_MEMORY:
                self._offload_reclaimed.popitem(last=False)
            logger.warning(
                "state offload: reclaimed the units of store %s after %.1fs "
                "with no report. The worker may still be reading them, so the "
                "image will not be indexed even if a report arrives later.",
                op,
                timeout_s,
            )
        return len(stale)

    def was_reclaimed(self, op) -> bool:
        """Whether this store's source was taken back before it reported."""
        return op in self._offload_reclaimed

    def _release_offload_pin(self, checkpoint_id: int) -> None:
        record = self.records.get(checkpoint_id)
        if record is None:
            return
        if record.pin_count <= 0:
            raise AssertionError("checkpoint offload pin underflow")
        record.pin_count -= 1
        if record.state == EVICTING and record.pin_count == 0:
            # `unindex` fired during the copy: the boundary's KV block was
            # spent, so this image is unreachable in HBM from now on. The copy
            # was still worth finishing -- the CPU copy outliving the HBM one
            # is the entire point of the tier -- and only now do the units go
            # back.
            self._release_record(checkpoint_id)

    def _release_restore_pin(self, checkpoint_id: int) -> None:
        record = self.records.get(checkpoint_id)
        if record is None:
            return
        if record.pin_count <= 0:
            raise AssertionError("checkpoint restore pin underflow")
        record.pin_count -= 1
        if record.state == EVICTING and record.pin_count == 0:
            self._release_record(checkpoint_id)

    def unindex(self, prefix_hash: int) -> bool:
        self._note_change(prefix_hash)
        checkpoint_id = self.hash_to_checkpoint.pop(prefix_hash, -1)
        if checkpoint_id < 0:
            checkpoint_id = self._pending_by_hash.pop(prefix_hash, -1)
        if checkpoint_id < 0:
            return False
        record = self.records.get(checkpoint_id)
        if record is None:
            return False
        record.state = EVICTING
        self._lru.pop(checkpoint_id, None)
        # Keep units alive while a queued GPU writer can still access them.
        if checkpoint_id not in self._inflight_stores and record.pin_count == 0:
            self._release_record(checkpoint_id)
        return True

    def clear(self) -> None:
        self._note_change(None)
        self.hash_to_checkpoint.clear()
        self._pending_by_hash.clear()
        self._lru.clear()
        inflight_stores = set(self._inflight_stores)
        for checkpoint_id in list(self.records):
            record = self.records[checkpoint_id]
            record.state = EVICTING
            if checkpoint_id not in inflight_stores and record.pin_count == 0:
                self._release_record(checkpoint_id)

    def _evict(self, checkpoint_id: int) -> None:
        record = self.records[checkpoint_id]
        if record.state != READY or record.pin_count:
            raise AssertionError("only an unpinned READY checkpoint is evictable")
        self._note_change(record.prefix_hash)
        if self.hash_to_checkpoint.get(record.prefix_hash) == checkpoint_id:
            del self.hash_to_checkpoint[record.prefix_hash]
        record.state = EVICTING
        self._lru.pop(checkpoint_id, None)
        self._release_record(checkpoint_id)
        self.evictions += 1

    def _release_record(self, checkpoint_id: int) -> None:
        if self.policy is not None:
            self.policy.on_release(checkpoint_id)
        record = self.records.pop(checkpoint_id)
        self._note_change(record.prefix_hash)
        self._lru.pop(checkpoint_id, None)
        if self.hash_to_checkpoint.get(record.prefix_hash) == checkpoint_id:
            del self.hash_to_checkpoint[record.prefix_hash]
        if self._pending_by_hash.get(record.prefix_hash) == checkpoint_id:
            del self._pending_by_hash[record.prefix_hash]
        self.pool.release_units(record.unit_ids, (self.owner_kind, checkpoint_id))


class PagedStateCheckpointCoordinator:
    """Schedules PAGE-backed checkpoints for per-request state."""

    successor_room = 0.0

    # ------------------------- midstep checkpointing ------------------------ #
    #
    # A PAGE image is written by a copy the runner issues before a later batch,
    # out of a slot. Unreadable by default: the image then comes from the slot
    # a forward *ended* in, so the engine cuts prefill chunks onto rungs.
    #
    # A backend that obtains interior states, from GDN chunk snapshots or Kimi
    # KDA head re-runs, can declare `readable_midstep`. Each target reaches the
    # image through a scratch slot borrowed from the shared state pool:
    #
    #   `reserve_midstep`  before the forward, borrow a scratch slot per
    #                      position. The runner copies the interior state in.
    #   `publish_midstep`  after it, queue `(hash, scratch, seq)` for storing.
    #   `take_checkpoint_ops`
    #                      while building the next batch, `begin_store` each
    #                      queued scratch, exactly as `checkpoint`'s pending
    #                      boundaries are begun. Not at publish: `begin_store`
    #                      enters the store's inflight list, which the *next*
    #                      `complete_previous_batch` turns READY, so begun at
    #                      publish the image would be READY -- and restorable
    #                      -- one batch before its copy ran.
    #   `complete_previous_batch`
    #                      the batch carrying those copies has been issued, so
    #                      the scratch goes back to the state pool. A later
    #                      writer of the slot runs after it on the same stream.
    #
    # A scratch slot is never a request's runtime slot, so nothing the owner
    # does next can overwrite it before its store is issued.
    # If no scratch can back an anchor, `plan_midstep` cuts there and uses the
    # ordinary boundary copy from the runtime slot between forwards.

    def __init__(
        self,
        pool: BlockPool,
        spec: PagedStateCheckpointSpec,
        enabled: bool,
        offload=None,
        readable_midstep: bool = False,
        decode_keep: str = KEEP_SETTLED,
        hash_block_size: int = 1,
    ) -> None:
        self.enabled = enabled
        self.readable_midstep = bool(readable_midstep)
        self.decode_keep = decode_keep
        # Tokens per prompt-chain block (`BlockManager.hash_block_size`), the
        # unit of `checkpoint`'s `boundary_blocks`: a store policy hears every
        # position in tokens (`_note_queued`).
        self.hash_block_size = hash_block_size
        # The state pool scratch slots are borrowed from, and how many stores
        # one batch's copy descriptor has room for. Set by
        # `attach_midstep_scratch`; a readable coordinator without them
        # reserves nothing.
        self._scratch = None
        self._max_ops_per_batch = 0
        # Published `(hash, scratch slot, seq or None)` not yet begun, oldest
        # first; the seq only for a store policy (`ATOM_SCHED_DROP_SUPERSEDED_CKPT`).
        self._scratch_queued: list[tuple[int, int, Sequence | None]] = []
        # Scratch slots whose store rides the batch built last pass.
        self._scratch_issued: list[int] = []
        # The CPU tier beneath this one, or None. Not a member of
        # `BlockManager.state_caches`: every one of those is a veto over where a
        # prefix may resume, and this does the opposite -- it makes MORE
        # boundaries reachable. It is consulted in exactly two places,
        # `resumable_hit` (the vote) and `take_offload_stores` (the sink).
        self.offload = offload
        self.store = PageUnitCheckpointStore(
            pool, spec, offload_sink=offload is not None
        )
        # Keyed by `(seq id, prefix hash)` rather than by seq: two boundaries of
        # one prompt are two checkpoints, and keying by seq alone let the later
        # one overwrite the earlier before either was stored. Re-reaching the
        # *same* hash still collapses, which is what the hash in the key is
        # for -- that is one boundary reached twice, not two boundaries.
        # `(seq, hash, step, forwards)`: `CheckpointStoreOp.step`, and the
        # `Sequence.num_forwards` at which the slot holds the boundary.
        self._pending: dict[tuple[int, int], tuple[Sequence, int, int, int]] = {}
        # Boundaries whose forward is in the batch being built, held back from
        # that batch's drain; see `checkpoint_when_scheduled`.
        self._staged: dict[tuple[int, int], tuple[Sequence, int, int, int]] = {}
        # Boundaries the batch being built reaches, copied right after its
        # forward (`checkpoint_after_forward`).
        self._after_forward: dict[tuple[int, int], tuple[Sequence, int]] = {}
        self._store_ops: list[CheckpointStoreOp] = []
        # External loads write temporary PAGE images before a runner gathers
        # them into an Active Slot. Owners include a transfer generation, so a
        # late release can never release a newer reservation.
        self._transfer_units: dict[Hashable, tuple[int, ...]] = {}
        self.checkpoints_kept = 0
        self.checkpoints_dropped = 0
        self.checkpoints_orphaned = 0
        # Per live request, by `id(seq)` like `_pending`: the image it resumed
        # from (`begin_restore`) and the boundaries it queued for storing, or
        # reached already stored or being stored (`take_checkpoint_ops`,
        # `take_post_forward_ops`, `publish_midstep`). Taken by
        # `rerank_checkpoints`.
        self._resumed_from: dict[int, int] = {}
        self._stored_by: dict[int, list[int]] = {}
        self.checkpoints_demoted = 0

    def applies(self, seq: Sequence) -> bool:
        return self.enabled and seq.has_per_req_cache

    def attach_midstep_scratch(self, slot_pool, max_ops_per_batch: int) -> None:
        """Where scratch slots come from, and the per-batch copy budget.

        `max_ops_per_batch` is what the runner's descriptor staging holds,
        stores and restores together (`AttentionMetadataBuilder.
        _checkpoint_staging`). A sequence can now publish several positions in
        one forward, so the one-store-per-sequence bound no longer holds on its
        own; `take_checkpoint_ops` begins only what fits and leaves the rest
        queued, still held in their scratch slots, for the next batch.
        """
        self._scratch = slot_pool
        self._max_ops_per_batch = int(max_ops_per_batch)

    def needs_anchor_cut(self, seq, positions: list[tuple[int, int]]) -> bool:
        """An unbacked anchor must use the runtime slot when scratch is full."""
        if self._scratch is not None and self._scratch.has_free():
            return False
        queued = {h for h, _slot, _seq in self._scratch_queued}
        return any(
            pos == seq.midstep_anchor_pos
            and h not in queued
            and not self.store.contains_or_pending(h)
            for pos, h in positions
        )

    def reserve_midstep(self, seq, positions: list[tuple[int, int]]) -> list[tuple]:
        """Borrow a scratch slot for each `(position, hash)` this forward covers.

        Best-effort, with the prompt-end anchor taking scratch before guesses.
        Returned reservations keep position order. A hash already stored, or already
        on its way, is skipped -- writing it again would be refused by
        `begin_store` after spending the slot and the copy.
        """
        if not positions or not (self.readable_midstep and self.applies(seq)):
            return []
        if self._scratch is None:
            return []
        queued = {h for h, _slot, _seq in self._scratch_queued}
        out = []
        if len(positions) > 1:
            positions = sorted(
                positions, key=lambda item: item[0] != seq.midstep_anchor_pos
            )
        for pos, h in positions:
            if h in queued or self.store.contains_or_pending(h):
                continue
            if not self._scratch.has_free():
                self.checkpoints_dropped += 1
                break
            out.append((self._scratch.pop(), pos, h))
        if len(out) > 1:
            out.sort(key=lambda reservation: reservation[1])
        return out

    def publish_midstep(self, reservations: list[tuple], seq=None) -> None:
        """Queue each written scratch slot for storing under its hash.

        Nothing is findable yet: the image is begun at the next
        `take_checkpoint_ops` and READY one batch after that, the same two
        steps `checkpoint`'s boundaries take.
        """
        policy = self.store.policy
        for slot, pos, h in reservations:
            self._scratch_queued.append((h, slot, seq if policy is not None else None))
            if seq is not None:
                self._stored_by.setdefault(id(seq), []).append(h)
                self._note_queued(seq, h, pos)

    def cancel_midstep(self, reservations: list[tuple]) -> None:
        """Hand back scratch slots whose forward never ran."""
        for slot, _pos, _h in reservations:
            self._scratch.release(slot)

    def _take_scratch_stores(self, budget: int) -> None:
        """Begin queued scratch stores, at most `budget` of them."""
        queued, self._scratch_queued = self._scratch_queued, []
        for i, (h, slot, seq) in enumerate(queued):
            if budget <= 0:
                self._scratch_queued = queued[i:]
                return
            op = None
            if not self.store.contains_or_pending(h):
                op = self._begin_store(seq, h, slot)
            if op is None:
                # Already stored, or no units for it: the scratch holds
                # nothing anybody will read, and the forward that wrote it has
                # completed, so it can go back now.
                self._scratch.release(slot)
                self.checkpoints_dropped += 1
                continue
            self._store_ops.append(op)
            self._scratch_issued.append(slot)
            self.checkpoints_kept += 1
            budget -= 1

    def resumable_hit(
        self,
        seq: Sequence,
        hit: int,
        block_hashes: list[int],
        assume_checkpointed: bool = False,
    ) -> int:
        if not self.applies(seq):
            return hit
        for i in range(hit - 1, -1, -1):
            if assume_checkpointed or self._reachable(block_hashes[i]):
                return i + 1
        return 0

    def _reachable(self, h: int) -> bool:
        """Whether `h`'s image can be *produced*, in HBM or from the CPU tier.

        The scan runs right to left and stops at the first boundary it accepts,
        so accepting one nothing can deliver costs the whole walk-back, hiding
        every shorter checkpoint still in HBM. No preference rule is needed:
        both tiers key on the same content hash and `_attach_state_slots` tries
        HBM first regardless.

        The tier's half is deliberately optimistic -- `hashes` means "was stored
        once", never "is still there". A false positive costs one park plus a
        recompute and retracts itself (`fail_load` -> `forget`); being certain
        would cost a synchronous cross-process lookup on the admission path.

        The tier's half goes through `could_serve`, not a bare `h in hashes`, so
        it also honours `can_load`: a store-only role (`kv_producer`) populates
        `hashes` from its own stores but cannot load them back, and voting a hit
        it would then refuse strands the scan at the tier rung -- skipping a
        still-resident HBM rung -- and forfeits the checkpoint to a recompute.
        A tier hit accepted here is a vote (`want_touch`).
        """
        if self.store.contains(h):
            return True
        if self.offload is None or not self.offload.could_serve(h):
            return False
        self.offload.want_touch(h)
        return True

    def checkpoint(
        self, seq: Sequence, boundary_blocks: int, h: int, step: int = -1
    ) -> None:
        """File a boundary to be stored, keyed by hash rather than by seq.

        Every boundary a seq reaches survives, not just its last: an anchor and
        the prompt-end checkpoint that follows it a chunk later are separate
        entries. Keying by seq alone would have the second overwrite the first
        before either is stored, which costs a shortened prefill chunk on every
        prompt and buys nothing. What makes keeping both affordable is the
        image's price against a whole Active Slot under `fork`.

        The anchor is the placement that pays, and the ladder is not (see
        `BlockManager._record_checkpoint_end`), so
        `--state-checkpoint-interval-tokens -1` drops the grid and leaves the
        anchor and the demand rung as the only two placements.

        One entry per seq per drain, though, and that is not the same as one
        per seq. A pending boundary names a hash and the slot that will be read
        for it, and the slot is read at the drain -- so two boundaries surviving
        into one drain would both be stored from whatever the *last* forward
        left there, filing the earlier hash over the later state. A request
        resuming on it would continue from a point ahead of its own prefix, and
        nothing downstream could tell: `_validate_paged_state_op` checks layout,
        size and unit count, all of which still match.

        A drain normally follows every forward, so the two boundaries of one
        prompt are ordinarily stored from separate slots correctly. The
        exception is a pass that schedules nothing (`scheduler.py:1828` passes
        `state_maintenance_ops=None` on an empty batch), which carries
        `_pending` into the next drain. `_supersede` resolves that the only way
        the bytes allow: the newer boundary is the one the slot actually holds,
        so it wins and the older is dropped rather than mis-stored.
        """
        if self.applies(seq) and seq.state_slot >= 0:
            self._supersede(id(seq))
            self._pending[(id(seq), h)] = (seq, h, step, seq.num_forwards)
            self._note_queued(seq, h, boundary_blocks * self.hash_block_size)

    def _note_queued(self, seq: Sequence, h: int, pos: int) -> None:
        """Tell a store policy that a store of `seq`'s boundary `h`, ``pos``
        tokens in, is queued. Every path that queues a store calls this, as
        every path that begins one calls `_begin_store`."""
        policy = self.store.policy
        if policy is not None:
            policy.on_queued(seq, h, pos)

    def _begin_store(
        self, seq: Sequence | None, h: int, src_slot: int
    ) -> CheckpointStoreOp | None:
        """`PageUnitCheckpointStore.begin_store` of `seq`'s boundary `h`, a
        store policy told of it once begun. Every path that begins a store
        calls this; a scratch store queued without its request (no policy, or
        `publish_midstep` given none) tells the policy nothing."""
        op = self.store.begin_store(h, src_slot)
        policy = self.store.policy
        if op is not None and policy is not None and seq is not None:
            policy.on_store_begun(seq, h)
        return op

    def checkpoint_when_scheduled(self, seq: Sequence, h: int, pos: int) -> None:
        """File a boundary whose forward is in the batch being built, ``pos``
        tokens in.

        That batch's own drain must not take it: its copy runs before the
        forward that fills the slot. Staged here, it becomes pending once the
        drain has passed, so the *next* batch carries the copy -- after the
        boundary's forward and before anything later, on every stage, since
        each runs its batches in order. With several forwards in flight this is
        the only point the slot is known to be read at the right moment: by
        retire, the chunk after the boundary has been issued and written it.
        """
        if self.applies(seq) and seq.state_slot >= 0:
            self._staged[(id(seq), h)] = (seq, h, -1, seq.num_forwards + 1)
            self._note_queued(seq, h, pos)

    def checkpoint_after_forward(self, seq: Sequence, h: int, pos: int) -> None:
        """File a boundary the batch being built reaches, ``pos`` tokens in, to
        be copied right after that batch's forward, on its stream
        (`take_post_forward_ops`). A store policy hears of it as of any store.

        Neither the next batch's drain (`checkpoint`, `checkpoint_when_scheduled`)
        nor retire can carry it when nothing may be scheduled after this batch
        before the slot is released: a P/D producer whose last prefill ends the
        request, the decode pulling its KV while the producer has no other work."""
        if self.applies(seq) and seq.state_slot >= 0:
            self._after_forward[(id(seq), h)] = (seq, h)
            self._note_queued(seq, h, pos)

    def take_post_forward_ops(self) -> tuple[CheckpointStoreOp, ...]:
        """The batch being built's post-forward stores; units reserved now,
        published by the drain after it (`complete_previous_batch`)."""
        filed, self._after_forward = self._after_forward, {}
        ops = []
        for seq, h in filed.values():
            if seq.state_slot < 0:
                continue
            if self.store.contains_or_pending(h):
                self._stored_by.setdefault(id(seq), []).append(h)
                continue
            op = self._begin_store(seq, h, seq.state_slot)
            if op is None:
                self.checkpoints_dropped += 1
                continue
            ops.append(op)
            self.checkpoints_kept += 1
            self._stored_by.setdefault(id(seq), []).append(h)
        return tuple(ops)

    def _supersede(self, seq_id: int) -> None:
        """Drop this seq's earlier pending boundaries; the slot has moved on.

        Counted as dropped, not silently forgotten: this is reuse the placement
        asked for and did not get, and it is the only signal that empty passes
        are costing checkpoints.
        """
        stale = [k for k in self._pending if k[0] == seq_id]
        for key in stale:
            del self._pending[key]
        self.checkpoints_dropped += len(stale)

    def forget_pending(self, seq: Sequence) -> None:
        """Drop every boundary this seq had pending, not just its last.

        A seq can now hold several. All of them describe state in the slot
        that is about to go back on the free list, so all of them die with it.
        """
        seq_id = id(seq)
        for filed in (self._pending, self._staged, self._after_forward):
            for key in [k for k in filed if k[0] == seq_id]:
                del filed[key]
        self.store.cancel_queued_restore(seq.state_slot)

    def has_pending(self, seq: Sequence) -> bool:
        """Whether a checkpoint of `seq` is yet to be drained into a batch.

        Its copy will read `seq`'s state slot there, so the slot has to stay.
        """
        seq_id = id(seq)
        return any(
            k[0] == seq_id for filed in (self._pending, self._staged) for k in filed
        )

    def restore_queued_for(self, dst_slot: int) -> bool:
        """Whether a queued restore will write `dst_slot` on the next batch.

        The evidence that a PAGE checkpoint really is behind a boundary the
        request has claimed; see `BlockManager._state_leg_secured`.
        """
        return self.store.restore_queued_for(dst_slot)

    def begin_restore(self, h: int, seq: Sequence) -> bool:
        if self.store.begin_restore(h, seq.state_slot) is None:
            return False
        self._resumed_from[id(seq)] = h
        predecessor = self.store.take_predecessor(h)
        if predecessor not in (-1, h) and self.store.demote(predecessor):
            self.checkpoints_demoted += 1
        return True

    def rerank_checkpoints(self, seq: Sequence) -> tuple[int, tuple[int, ...]]:
        """Re-rank `seq`'s checkpoints as its blocks are released, and return
        `(resumed, stored)`: the HBM image it resumed from (-1 for none) and
        the images it queued for storing, or reached already stored or being
        stored. That is no sign that one landed: a store dropped since, or an
        image HBM has evicted, is still listed.

        Those HBM still holds become as warm as its prefix. The image it resumed
        from is superseded, but is demoted only when a successor is restored
        (`begin_restore`): the next turn falls back to it when its prompt end
        lands inside the successor's anchor block.
        """
        resumed = self._resumed_from.pop(id(seq), -1)
        stored = self._stored_by.pop(id(seq), ())
        for h in stored:
            if not self.store.contains(h):
                continue
            self.store.touch(h)
            if resumed != -1 and h != resumed:
                self.store.set_predecessor(h, resumed)
        return resumed, tuple(stored)

    def restored_more_than_once(self, prefix_hash: int) -> bool:
        """Whether `prefix_hash`'s HBM image was restored by more than one
        request (a shared prefix): the one `demote` refuses to demote."""
        checkpoint_id = self.store.lookup(prefix_hash)
        return checkpoint_id >= 0 and self.store.records[checkpoint_id].restores > 1

    def take_checkpoint_ops(
        self,
    ) -> tuple[tuple[CheckpointStoreOp, ...], tuple[CheckpointRestoreOp, ...]]:
        pending, self._pending = self._pending, {}
        for seq, h, step, forwards in pending.values():
            # Safe to read now because `checkpoint` keeps at most one pending
            # boundary per seq: this slot holds the state as of that boundary
            # (of its verify `step`, for a decode one) and no other. See
            # `_supersede`.
            src_slot = seq.state_slot
            if src_slot < 0:
                continue
            if self.store.contains_or_pending(h):
                self._stored_by.setdefault(id(seq), []).append(h)
                continue
            if seq.num_forwards != forwards:
                # A forward was scheduled since: the slot has moved past it.
                self.checkpoints_dropped += 1
                continue
            build = step >= 0 and self.decode_keep == KEEP_SNAPSHOT
            if build and not self._scratch.has_free():
                self.checkpoints_dropped += 1
                continue
            op = self._begin_store(seq, h, src_slot)
            if op is None:
                self.checkpoints_dropped += 1
                continue
            if build:
                scratch = self._scratch.pop()
                self._scratch_issued.append(scratch)
                # A slot per verify step, or one for all of them (ReplaySSM).
                slots = seq.state_slots
                step_slot = slots[step] if len(slots) > 1 else src_slot
                op = replace(op, step=step, scratch_slot=scratch, step_slot=step_slot)
            self._store_ops.append(op)
            self.checkpoints_kept += 1
            self._stored_by.setdefault(id(seq), []).append(h)
        restores = self.store.take_restore_ops()
        if self._scratch_queued:
            self._take_scratch_stores(
                self._max_ops_per_batch - len(self._store_ops) - len(restores)
            )
        self._pending, self._staged = self._staged, {}
        stores, self._store_ops = self._store_ops, []
        return tuple(stores), restores

    def complete_previous_batch(self) -> None:
        self.store.complete_inflight()
        # The batch that carried these stores has been issued.
        issued, self._scratch_issued = self._scratch_issued, []
        for slot in issued:
            self._scratch.release(slot)

    def has_available_units(
        self, count: int, protected_hash: int | None = None
    ) -> bool:
        return self.store.has_available_units(count, protected_hash)

    def ensure_free_units(self, count: int) -> bool:
        return self.store.ensure_free_units(count)

    def reserve_transfer_units(self, owner: Hashable) -> tuple[int, ...] | None:
        """Reserve one raw checkpoint image for an admitted external load.

        `owner` must uniquely identify this transfer attempt, including its
        generation. Duplicate active owners and insufficient available units
        are refused. The caller releases these units only after both the
        transfer and restore stop using them. No checkpoint is published and no Active Slot is touched.
        """
        if owner is None:
            raise ValueError("a transfer reservation needs an owner")
        if owner in self._transfer_units:
            return None
        if not self.store.ensure_free_units(self.store.units_per_checkpoint):
            return None
        units = self.store.pool.reserve_units(
            self.store.units_per_checkpoint, ("state-transfer", owner)
        )
        if units is None:
            return None
        self._transfer_units[owner] = tuple(units)
        return self._transfer_units[owner]

    def release_transfer_units(self, owner: Hashable) -> None:
        """Release a completed or safely cancelled load reservation, once."""
        units = self._transfer_units.pop(owner, None)
        if units is not None:
            self.store.pool.release_units(units, ("state-transfer", owner))

    def adopt_transfer_units(self, owner: Hashable, prefix_hash: int) -> bool:
        """Publish a completed external image without exposing it to reuse.

        Returns ``True`` when the transfer's units became the canonical READY
        checkpoint. If the same hash was published concurrently, the incoming
        units are released and ``False`` is returned. The adopted checkpoint is
        deliberately not nominated for offload: it just arrived from that tier.
        """
        units = self._transfer_units.get(owner)
        if units is None:
            return False
        adopted = self.store.adopt_units(units, ("state-transfer", owner), prefix_hash)
        # Only now: if adoption raised, the units stay reachable for release.
        del self._transfer_units[owner]
        return adopted

    def suspend_queued_restore(
        self, dst_slot: int
    ) -> SuspendedCheckpointRestore | None:
        return self.store.suspend_queued_restore(dst_slot)

    def resume_suspended_restore(self, restore: SuspendedCheckpointRestore) -> None:
        self.store.resume_suspended_restore(restore)

    def release_suspended_restore(self, restore: SuspendedCheckpointRestore) -> None:
        self.store.release_suspended_restore(restore)

    def contains(self, h: int) -> bool:
        """Whether HBM holds a READY image for `h` right now.

        Distinct from `_reachable`, which also counts the CPU tier: this one
        answers "would a resume be free", and is what the `state_hbm` /
        `state_tier` split reports.
        """
        return self.store.contains(h)

    def attach_offload(self, index, *, sink: bool = True) -> None:
        """Wire the CPU tier in, after both objects exist.

        Not a constructor argument because the two are built in the wrong
        order: this class needs `checkpoint_spec`, which comes off
        `state_runtime`, while the index needs the connector config. One call
        sets both halves -- the vote (`_reachable`) and the sink (whether a
        READY checkpoint is nominated at all) -- so they cannot be turned on
        separately, which would either vote for hashes nothing stores or pin
        units nothing releases.
        """
        self.offload = index
        # `sink` is the store half specifically: a load-only role still votes
        # off `hashes` but must nominate nothing, since a nomination that is
        # handed over takes a pin nobody will release.
        self.store._offload_sink = index is not None and bool(sink)

    def take_offload_stores(
        self, max_inflight: int
    ) -> list[tuple[StateStoreOperationId, tuple[int, ...]]]:
        """`(operation, unit_ids)` to hand the tier now. See the store."""
        return self.store.take_offload_stores(max_inflight)

    def acquire_checkpoint_source(
        self, prefix_hash: int, *, max_inflight: int | None = None
    ) -> tuple[StateStoreOperationId, tuple[int, ...]] | None:
        """Lease an admitted transfer's exact READY image. See the store."""
        return self.store.acquire_checkpoint_source(
            prefix_hash, max_inflight=max_inflight
        )

    def release_offload_store_source(self, op: StateStoreOperationId) -> None:
        """The gather drained; hand the units back but keep the pin. See store."""
        self.store.release_offload_store_source(op)

    def settle_offload_store(self, op: StateStoreOperationId) -> None:
        """One store reported, either way; retire the operation. See store."""
        self.store.settle_offload_store(op)

    def has_offload_pins(self) -> bool:
        """Whether any dispatched store is still pinning its units. See store."""
        return self.store.has_offload_pins()

    def reclaim_stale_offload_pins(self, timeout_s: float) -> int:
        """Release offload pins whose report never came. See the store."""
        return self.store.reclaim_stale_offload_pins(timeout_s)

    def was_reclaimed(self, op) -> bool:
        """Whether this store's source was taken back before it reported."""
        return self.store.was_reclaimed(op)

    def unindex(self, h: int) -> None:
        # `_pending` is keyed by `(seq, hash)`, so one hash can be pending for
        # several sequences at once -- two turns of a conversation reaching the
        # same boundary. All of them lose it together.
        stale = 0
        for filed in (self._pending, self._staged):
            keys = [key for key, (_, filed_h, *_) in filed.items() if filed_h == h]
            for key in keys:
                del filed[key]
            stale += len(keys)
        removed = self.store.unindex(h)
        if stale or removed:
            self.checkpoints_orphaned += 1

    @property
    def has_image(self) -> bool:
        """Whether `unindex` could find an image under some hash: one waits for
        its batch (`_pending`, `_staged`), is being stored or is READY. While
        there is none, no block has to be weighed against one, and none goes
        when a block's content does. Like `unindex`, it does not look at images
        whose copy is not planned yet (`_scratch_queued`, `_after_forward`)."""
        store = self.store
        return bool(
            self._pending
            or self._staged
            or store.hash_to_checkpoint
            or store._pending_by_hash
        )

    def unindex_many(self, hashes: tuple[int, ...]) -> None:
        """`unindex` of each of `hashes`, in order. Without an image there is
        none to give up, only the change log to tell."""
        if self.has_image:
            for h in hashes:
                self.unindex(h)
        else:
            self.store._note_changes(hashes)

    def clear_index(self) -> None:
        """Drop everything, for `/reset_prefix_cache`-style admin calls.

        None of the four fates moves, and that is deliberate rather than an
        oversight: each argues for a different fix — `dropped` for a bigger
        pool, `evicted` for a longer-lived one, `orphaned` for a bigger paged
        pool — and an operator emptying the cache on purpose argues for none of
        them. Charging a reset to any of them would send tuning after a number
        the operator created. The reset is visible in the drop in
        `checkpoints_kept`'s growth rate, and in the admin call itself.
        """
        self._pending.clear()
        self._staged.clear()
        self.store.clear()

    def checkpoint_fates(self) -> dict[str, int]:
        """What became of this class's checkpoints, plus the CPU tier's own.

        The tier's counters are folded in here rather than reported separately
        because the two only mean anything against each other: `stores_completed`
        is worth reading only as a fraction of `checkpoints_kept`, and a tier
        that stored nothing is indistinguishable from a tier that was never
        asked unless both numbers sit on one line. Folding them in makes the
        load and store legs visible again under PAGE.

        Keys are prefixed `state_offload_` because the aggregation upstream is
        by key across every state class.
        """
        fates = {
            "checkpoints_kept": self.checkpoints_kept,
            "checkpoints_dropped": self.checkpoints_dropped,
            "checkpoints_evicted": self.store.evictions,
            # Non-zero means store reports are being lost, which would
            # otherwise show only as a pool that has quietly shrunk.
            "offload_pins_reclaimed": self.store.offload_pins_reclaimed,
            "checkpoints_orphaned": self.checkpoints_orphaned,
            "checkpoints_demoted": self.checkpoints_demoted,
        }
        if self.store.policy is not None:
            fates.update(self.store.policy.stats())
        # `getattr`, not a direct call: `attach_offload` accepts anything that
        # answers `hashes`, and the tests attach a double that does not carry
        # counters. A missing `stats` means "no numbers to fold", not an error.
        stats = getattr(self.offload, "stats", None) if self.offload else None
        if callable(stats):
            fates.update((f"state_offload_{k}", v) for k, v in stats().items())
            # A gauge, not a counter: how many nominations are waiting for a
            # slot under `OFFLOAD_MAX_PENDING_SAVES`. The queue is bounded by
            # `_offload_backlog_cap` and drained oldest-first, so a value that
            # climbs toward the cap means checkpoints are reaching READY faster
            # than the tier drains them and fresh nominations are queueing behind
            # stale ones; at the cap the oldest are dropped, counted next to it.
            fates["state_offload_store_backlog"] = len(self.store.store_backlog)
            fates["state_offload_nominations_dropped"] = (
                self.store.offload_nominations_dropped
            )
        return fates
