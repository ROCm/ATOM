# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A prefill server's side of the Store coordinator (`coordinator.py`).

Active with ``ATOM_STORE_MODE=incremental`` and ``ATOM_STORE_COORDINATOR``
(the coordinator's endpoint) and ``ATOM_STORE_COORDINATOR_MEMBER`` (this
server's member id, one of the coordinator's fixed ``--members``). It replaces
the per-server policy of `incremental.StoreIncrementalMixin`: no removal on
reuse or after a load, no deferred-record pre-write. Instead:

* **Holdings.** When a request finishes, every full prompt chunk whose blocks
  are all in the HBM index (under any block id) is tracked for write-back.
  It is also *held* -- it counts toward a delete -- when it is reachable from
  chunk 0 (its parent held) and its blocks have their draft rows: ADD; a
  tracked chunk that is not held is TRACK. A block leaving the HBM index (the
  pool's eviction hook, `clear_index`) evicts every chunk it belongs to:
  EVICT; their descendants are no longer reachable, so they stop being held
  (TRACK) but keep their write-back, pins and writes.
* **Cold.** The tail scan, coldest block first, marks a tracked chunk COLD
  when one of its blocks is in the coldest `ATOM_STORE_INCREMENTAL_TAIL_PCT`
  of the free LRU. A chunk not known to be in the Store is pinned (claimed)
  first, inside the pre-write pin cap, so it cannot be evicted before it is
  written back; one known stored (SKIP or WROTE) less than `_STORED_TRUST_S`
  ago is reported unpinned. COLD
  is never withdrawn; it ends with the chunk's eviction.
* **Writes** only on the coordinator's grant: SKIP (the Store holds it) frees
  the pin; WRITE puts it with the late-save path, and the pin is freed only
  after the store terminal confirmed it (WROTE). A failed write keeps the pin;
  the coordinator grants it again. A freed pin goes back to the cold end of
  the LRU, where it was.
* **Reads.** The run a held Store hit will load is READ until the hit is
  released (load reported, request finished, no load); the coordinator never
  deletes a chunk being read.
* **Sync.** Events are batched per step with a sequence number. A new
  coordinator generation, or a coordinator that does not know this
  incarnation (NEED_HELLO), gets a HELLO; its NEED_SNAP gets a snapshot of
  what the server tracks, holds, reports cold, reads and writes.
* **Fallback.** A pin no grant answered for `_FALLBACK_S`, with no grant or
  SYNCED from the coordinator for as long, is written without a grant (the
  Store is never shrunk then: only the coordinator removes).
* **Write on evict** (``ATOM_STORE_WRITE_TRIGGER=evict``, X1): no chunk is
  reported COLD from the zone -- a fresh chunk stays in HBM only, withheld
  (lossless), until the LRU reaches it. A withheld chunk the LRU passed over
  is reported COLD then, within the D2H bound
  (``ATOM_STORE_D2H_MAX_HBM_FRAC`` of the usable blocks, granted and not yet
  copied out); SKIP releases it with no copy; WRITE puts it with a late save
  through the workers' staging ring, and its blocks are released as soon as
  every rank has copied it out (source-safe), the put going on from DDR. A
  full ring discards it (the workers count it; the write fails).
* **Touch on evict** (``ATOM_STORE_TOUCH_ON_EVICT``): the master evicts in
  lease-deadline order and only a leasing access (put, exists, get) moves a
  key's rank; a probe does not. A chunk this server releases from HBM on its
  Store copy (evicted known stored; X1's release with no copy) is touched
  with a leasing exists on every rank's and draft rank's object, every pool,
  off the scheduler thread: its Store rank becomes now, as a full-mode
  lookup's reuse leaves it.
* **One member per server**: only the PP head stage's scheduler (the one
  that schedules and owns the block pool in use) joins.

Nothing here waits: sends are non-blocking, grants are polled each step.
"""

from __future__ import annotations

import copy
import itertools
import logging
import math
import os
import time
from collections import Counter, OrderedDict, deque
from dataclasses import dataclass

from atom.kv_transfer.offload.kv_store.keys import chunk_digest
from atom.kv_transfer.offload.kv_store.scheduler import prompt_chunk_hashes
from atom.utils import envs

logger = logging.getLogger("atom")

# Seconds without any coordinator message after which pinned cold chunks are
# written without a grant.
_FALLBACK_S = 10.0
# A member quiet this long says it is alive (PING): the coordinator deletes
# only while every member is (`coordinator._LIVE_S`).
_PING_S = 10.0
# Most chunks remembered as stored.
_STORED_CAP = 1 << 18
# Seconds a chunk known stored is trusted to still be in the Store: well under
# the time a small, busy Store takes to evict what it holds (minutes); a cold
# chunk known stored longer ago is pinned like one not known stored.
_STORED_TRUST_S = 60.0
# Most held ancestors a write-back run takes with it (`_coord_emit_writes`).
_ANCESTOR_CHUNKS = 64
# The cold zone (`ATOM_STORE_COLD_ZONE_S`): at least this many chunks, and the
# eviction rate it is sized by, smoothed over about this many seconds.
_ZONE_MIN_CHUNKS = 64
_ZONE_RATE_S = 20.0
# Cold-zone chunks reported COLD and not yet written, at most: the put rate
# measured (chunks/s, over `_ZONE_RATE_S`) x ATOM_STORE_COLD_ZONE_S x this,
# and at least _COLD_BUDGET_FLOOR before the rate is known.
_COLD_BUDGET_SHARE = 0.8
_COLD_BUDGET_FLOOR = 2048
# Most of the KV pool the write-backs in flight may claim (their late saves
# hold their blocks until the store terminal).
_WRITE_CLAIM_FRACTION = 0.25


@dataclass(eq=False)
class _Held:
    seq: object
    index: int
    hashes: tuple
    parent: bytes | None
    # Counts toward a delete (ADD); else only tracked for write-back (TRACK).
    counted: bool = True


class CoordinatedStoreMixin:
    """The coordinator member hooks; inert unless `_coord` is set."""

    _coord = False
    _coord_on_evict = False
    _coord_stage_first = False

    # -- setup -----------------------------------------------------------------
    def _coord_init_from_env(self) -> None:
        endpoint = envs.ATOM_STORE_COORDINATOR
        if not endpoint:
            return
        member = envs.ATOM_STORE_COORDINATOR_MEMBER
        if not member:
            raise ValueError(
                "ATOM_STORE_COORDINATOR needs ATOM_STORE_COORDINATOR_MEMBER, this "
                "server's member id"
            )
        config = getattr(self, "_config", None)
        parallel = getattr(config, "parallel_config", None)
        if int(getattr(parallel, "data_parallel_size", 1) or 1) > 1:
            raise ValueError(
                "ATOM_STORE_COORDINATOR: one member id per server; a data-parallel "
                "server has a block pool per rank"
            )
        if int(getattr(parallel, "pipeline_parallel_rank", 0) or 0) != 0:
            # Every PP stage builds a scheduler; only the head schedules and
            # owns the block pool the prefix cache uses. One member, one
            # connection: a stage's own client would take over the head's.
            return
        from atom.kv_transfer.offload.mooncake_store.coordinator import (
            CoordinatorClient,
        )

        self._coord_enable(CoordinatorClient(endpoint, member), member)

    def _coord_enable(self, client, member: str) -> None:
        """Become member `member` through `client` (`send` / `poll`)."""
        self._coord = True
        self._incr_removals = False  # the coordinator alone removes
        self._coord_client = client
        self._coord_member = str(member)
        self._coord_incarnation = f"{os.getpid()}-{time.time_ns()}"
        self._coord_seq = 0
        self._coord_events: list = []
        self._coord_generation = None
        # Last grant or SYNCED; and whether a HELLO awaits its NEED_SNAP (the
        # events until then are covered by the snapshot), since when.
        self._coord_heard_at = time.monotonic()
        self._coord_hello_at: float | None = None
        self._coord_held: dict[bytes, _Held] = {}
        self._coord_by_block: dict[int, set] = {}
        self._coord_children: dict[bytes, set] = {}
        self._coord_cold: set = set()
        self._coord_pins: dict[bytes, tuple] = {}
        # Pinned chunks awaiting a grant (or a regrant), since when.
        self._coord_asked: dict[bytes, float] = {}
        # Chunks known to be in the Store (SKIP, WROTE ok, the coordinator's
        # STORED notice), most recent last, and since when: cold, those known
        # for less than `_STORED_TRUST_S` are not pinned.
        self._coord_stored: OrderedDict[bytes, float | None] = OrderedDict()
        # Chunks the coordinator reported deleted (and not stored since): a
        # load of one that fails is counted apart.
        self._coord_deleted: OrderedDict[bytes, None] = OrderedDict()
        # Pins of evicted chunks, freed at the next step (not from inside the
        # pool's eviction callback).
        self._coord_release: list = []
        self._coord_to_write: dict[bytes, bool] = {}
        self._coord_writing: set = set()
        # Granted writes not yet terminated, since their grant: the oldest
        # one's age is on the stats line (the coordinator gives a write
        # `coordinator._WRITE_DEADLINE_S`).
        self._coord_granted_at: dict[bytes, float] = {}
        self._coord_reads: dict[str, tuple] = {}
        # Ids of the write-backs' own sources (`_coord_write_source`).
        self._coord_source_ids = itertools.count(-1, -1)
        # The cold zone: the coldest blocks covering `ATOM_STORE_COLD_ZONE_S`
        # of evictions at the measured rate (blocks/s); None: off (the
        # tail-percent zone with pinned write-backs).
        zone_s = float(envs.ATOM_STORE_COLD_ZONE_S)
        self._coord_zone_s = zone_s if zone_s > 0 else None
        # The zone covers at most this share of the free cached blocks: the
        # rest of the LRU is not about to be evicted.
        self._coord_zone_max_free = float(envs.ATOM_STORE_COLD_ZONE_MAX_FRAC)
        if self._coord_zone_max_free > 1:
            raise ValueError("ATOM_STORE_COLD_ZONE_MAX_FRAC must be at most 1")
        # ATOM_STORE_LOSSLESS_EVICT (the cold zone only): the blocks of a held
        # chunk the Store is not known to hold are withheld from eviction
        # (`BlockPool.withhold`) until it is; an allocation that only they
        # could serve waits, at most ATOM_STORE_LOSSLESS_EVICT_MAX_WAIT_S.
        self._coord_lossless = (
            bool(envs.ATOM_STORE_LOSSLESS_EVICT) and self._coord_zone_s is not None
        )
        if envs.ATOM_STORE_LOSSLESS_EVICT and not self._coord_lossless:
            logger.warning(
                "ATOM_STORE_LOSSLESS_EVICT needs the cold zone "
                "(ATOM_STORE_COLD_ZONE_S > 0): off"
            )
        self._coord_valve_s = float(envs.ATOM_STORE_LOSSLESS_EVICT_MAX_WAIT_S)
        # The most of the pool's usable blocks withheld at once.
        self._coord_withhold_frac = float(envs.ATOM_STORE_LOSSLESS_MAX_WITHHELD_FRAC)
        if not 0 < self._coord_withhold_frac <= 1:
            raise ValueError("ATOM_STORE_LOSSLESS_MAX_WITHHELD_FRAC needs (0, 1]")
        # Withheld chunks in the order they were withheld (about coldest
        # first): each gets its COLD -- its write or SKIP -- from here, past
        # the zone, within the put budget (`_coord_scan_withheld`).
        self._coord_withheld_queue: deque = deque()
        # ATOM_STORE_TOUCH_ON_EVICT: chunks released from HBM on their Store
        # copy, to touch (a leasing exists: their eviction rank becomes now);
        # and those touched at X1's release, not again at their eviction.
        self._coord_touch = bool(envs.ATOM_STORE_TOUCH_ON_EVICT)
        self._coord_to_touch: list = []
        self._coord_touched: set = set()
        self._coord_touch_done: deque = deque()
        # ATOM_STORE_WRITE_TRIGGER=evict (X1) or evict_staged (X1 v2, stage
        # first: `_coord_stage_tail`).
        trigger = envs.ATOM_STORE_WRITE_TRIGGER
        self._coord_on_evict = trigger in ("evict", "evict_staged")
        self._coord_stage_first = trigger == "evict_staged"
        if (
            self._coord_on_evict
            and not self._coord_stage_first
            and not self._coord_lossless
        ):
            raise ValueError(
                "ATOM_STORE_WRITE_TRIGGER=evict needs ATOM_STORE_LOSSLESS_EVICT=1 "
                "and the cold zone (ATOM_STORE_COLD_ZONE_S > 0)"
            )
        if self._coord_on_evict and (envs.ATOM_STORE_STAGING_MODE != "registered_host"):
            raise ValueError(
                f"ATOM_STORE_WRITE_TRIGGER={trigger} needs "
                "ATOM_STORE_STAGING_MODE=registered_host"
            )
        # X1 v2: chunks whose stage save is in flight (withheld until copied
        # out), and those parked in the workers' rings awaiting the
        # coordinator's verdict; the ring puts and drops to send, the puts in
        # flight by operation id.
        self._coord_staging: dict[bytes, float] = {}
        self._coord_staged: set = set()
        self._coord_ring_ops: list = []
        self._coord_pending_puts: list = []
        self._coord_ring_puts: dict = {}
        self._coord_ring_seq = itertools.count()
        # Granted WRITE while still resident: put once evicted.
        self._coord_await_evict: set = set()
        # Window chunks the stage budget passed over (their eviction unwritten
        # is `stage_deferred_chunks_evicted`).
        self._coord_stage_deferred: OrderedDict[bytes, None] = OrderedDict()
        # The write-backs' sources by id: their chunk digests (X1's release).
        self._coord_write_hashes: OrderedDict[int, bytes] = OrderedDict()
        # Granted chunks being written whose blocks are not copied out yet.
        self._coord_unstaged: set = set()
        # Evicted while their put goes on: EVICT follows their WROTE.
        self._coord_evict_after_write: set = set()
        # After the valve: nothing new is withheld until then.
        self._coord_withhold_paused_until = 0.0
        self._coord_zone_rate = 0.0
        # (time, the pool's blocks_evicted) over the last `_ZONE_RATE_S`.
        self._coord_zone_samples: deque = deque()
        # Cold-zone chunks reported COLD, not yet answered (SKIP or WRITE).
        self._coord_unanswered: dict[bytes, float] = {}
        # Chunks written (any terminal) and when, for the put rate.
        self._coord_put_samples: deque = deque()
        self._coord_puts = 0
        # ATOM_STORE_MISS_ATTRIB: Store misses reported to the coordinator.
        self._coord_miss_attrib = bool(envs.ATOM_STORE_MISS_ATTRIB)
        # Most chunks in one write-back piece (ATOM_STORE_WRITE_PIECE_CHUNKS).
        self._coord_piece_chunks = max(1, int(envs.ATOM_STORE_WRITE_PIECE_CHUNKS))
        self._coord_zone_size = 0
        self.coordinator_stats: Counter = Counter()
        if self._block_manager is not None:
            self._coord_bind(self._block_manager)
        self._coord_hello()
        logger.info(
            "Mooncake Store offload: incremental Store under the coordinator as "
            "member %s",
            member,
        )
        logger.info(
            "Mooncake Store offload: Store write trigger: %s; lossless=%d "
            "(withhold bound %.2f of the pool) staging=%s touch_on_evict=%d "
            "lookup_touch=%d",
            (
                "evict_staged (X1 v2): staged into the ring when the HBM LRU "
                "reaches a chunk, then put on the coordinator's grant"
                if self._coord_stage_first
                else (
                    "evict (X1): written when the HBM LRU reaches a chunk, through "
                    "the staging ring"
                    if self._coord_on_evict
                    else "prompt_chunk_ready (cold zone)"
                )
            ),
            int(self._coord_lossless),
            self._coord_withhold_frac,
            envs.ATOM_STORE_STAGING_MODE or "off",
            int(self._coord_touch),
            int(bool(envs.ATOM_STORE_INCR_LOOKUP_TOUCH)),
        )

    def _coord_bind(self, manager) -> None:
        """Hook the pool: a block leaving the index evicts its chunks."""
        if getattr(self, "_coord_bound", None) is manager:
            return
        self._coord_bound = manager
        pool = getattr(manager, "kv", None)
        if pool is None or not hasattr(pool, "_on_evict"):
            raise RuntimeError("the Store coordinator needs ATOM's BlockPool")
        previous = pool._on_evict

        def on_evict(block_hash, previous=previous):
            if previous is not None:
                previous(block_hash)
            self._coord_block_gone(block_hash)

        pool._on_evict = on_evict
        clear_index = pool.clear_index

        def clear(clear_index=clear_index):
            clear_index()
            for digest in list(self._coord_held):
                self._coord_evict(digest)

        pool.clear_index = clear

    # -- messages ----------------------------------------------------------------
    def _coord_send(self, message: dict) -> None:
        message.update(m=self._coord_member, inc=self._coord_incarnation)
        self._coord_sent_at = time.monotonic()
        if not self._coord_client.send(message):
            self.coordinator_stats["send_dropped"] += 1

    def _coord_hello(self, now: float | None = None) -> None:
        # The Store's key layout, which the coordinator's probes and removes
        # use (`coordinator.store_layout`): the same for every member.
        lookup = self._store_lookup
        layout = {
            "namespace": str(lookup._namespace),
            "world": int(lookup._world),
            "chunk": int(self.chunk_size),
            "draft_ranks": [int(rank) for rank in lookup.draft_ranks],
        }
        self._coord_events = []  # the snapshot that follows covers them
        self._coord_hello_at = time.monotonic() if now is None else now
        self._coord_send({"t": "hello", "layout": layout})

    def _coord_snapshot(self) -> None:
        self._coord_events = []
        self._coord_hello_at = None
        reads = [
            d for _seq, digests, _key in self._coord_reads.values() for d in digests
        ]
        held = self._coord_held
        self._coord_send(
            {
                "t": "snap",
                "seq": self._coord_seq,
                "held": [d for d, h in held.items() if h.counted],
                "tracked": [d for d, h in held.items() if not h.counted],
                "cold": [d for d in self._coord_cold if d in self._coord_held],
                "reads": reads,
                "writing": [d for d in self._coord_writing if d in self._coord_held],
            }
        )
        self._coord_seq += 1
        self.coordinator_stats["snapshots"] += 1

    def _coord_event(self, *event) -> None:
        self._coord_events.append(event)

    def _coord_flush(self) -> None:
        if self._coord_hello_at is not None:
            self._coord_events = []  # unsynced: the coming snapshot covers them
            return
        if not self._coord_events:
            return
        events, self._coord_events = self._coord_events, []
        self._coord_send({"t": "ev", "seq": self._coord_seq, "ev": events})
        self._coord_seq += 1

    def _coord_receive(self, now: float) -> None:
        for message in self._coord_client.poll():
            generation = message.get("gen")
            kind = message.get("t")
            if generation is not None and generation != self._coord_generation:
                new = self._coord_generation is not None
                self._coord_generation = generation
                if new:
                    # A new coordinator: introduce this incarnation first; the
                    # HELLO's NEED_SNAP asks for the snapshot.
                    self.coordinator_stats["new_coordinator"] += 1
                    self._coord_hello(now)
                    if kind in ("need_snap", "need_hello"):
                        continue
            if kind == "need_hello":
                self._coord_hello(now)
            elif kind == "need_snap":
                self._coord_snapshot()
            elif kind == "synced":
                self._coord_heard_at = now
            elif kind == "lease_grant":
                self._coord_heard_at = now
                granted = getattr(self, "_incr_lease_granted", None)
                if granted is not None:
                    granted(message.get("chunks", 0), now)
            elif kind == "grant":
                self._coord_heard_at = now
                for digest in message.get("stored", ()):
                    self._coord_known_stored(bytes(digest))
                for digest in message.get("absent", ()):
                    self._coord_stored.pop(bytes(digest), None)
                    self._coord_remember(self._coord_deleted, bytes(digest))
                for digest in message.get("skip", ()):
                    digest = bytes(digest)
                    if digest in self._coord_staged:
                        # The Store has it: the ring's copy goes.
                        self._coord_staged.discard(digest)
                        self._coord_ring_ops.append(("drop", None, [digest]))
                        self.coordinator_stats["skip_dropped"] += 1
                        if digest in self._coord_evict_after_write:
                            self._coord_evict_after_write.discard(digest)
                            self._coord_event("evict", digest)
                    self._coord_unanswered.pop(digest, None)
                    self._coord_to_write.pop(digest, None)
                    self._coord_known_stored(digest)
                    self._coord_unpin(digest)
                    self.coordinator_stats["grants_skip"] += 1
                for digest in message.get("write", ()):
                    digest = bytes(digest)
                    self._coord_unanswered.pop(digest, None)
                    self._coord_stored.pop(digest, None)
                    if digest in self._coord_staged:
                        # X1 v2: put from the ring slot it is parked in, once
                        # it left HBM.
                        self._coord_staged.discard(digest)
                        if digest in self._coord_held:
                            self._coord_await_evict.add(digest)
                        else:
                            self._coord_pending_puts.append(digest)
                        self._coord_writing.add(digest)
                        self._coord_granted_at.setdefault(digest, now)
                        self.coordinator_stats["grants_write"] += 1
                    elif self._coord_stage_first:
                        # X1 v2 writes only what it staged at the eviction
                        # tail: never a resident chunk from HBM (an owed
                        # write, a regrant). Refused; staged when it gets there.
                        self._coord_event("wrote", digest, False)
                        self.coordinator_stats["grants_write_refused"] += 1
                    elif digest in self._coord_held:
                        # One cold unpinned as stored (gone from the Store
                        # since) is written unpinned, from what is resident:
                        # a pin here would be outside the cap.
                        self._coord_asked.pop(digest, None)
                        self._coord_to_write[digest] = True
                        self._coord_granted_at.setdefault(digest, now)
                        self.coordinator_stats["grants_write"] += 1
                        if digest not in self._coord_pins:
                            self.coordinator_stats["grants_write_unpinned"] += 1
            elif kind == "reject":
                logger.error(
                    "Mooncake Store offload: the coordinator refused member %s",
                    self._coord_member,
                )

    # -- holdings ----------------------------------------------------------------
    def _coord_add_prefix(self, seq) -> None:
        """Track every complete chunk of a finished request whose blocks are
        all indexed; hold (count) those reachable from chunk 0 with their draft
        rows."""
        manager = self._block_manager
        if manager is None:
            return
        chunk = int(self.chunk_size)
        per_chunk = chunk // int(self.virtual_block_size)
        frontier = min(int(seq.num_cached_tokens), int(seq.num_prompt_tokens))
        table = list(seq.block_table)
        hashes = prompt_chunk_hashes(seq, chunk)
        kv = manager.kv
        parent = None
        counted = True
        now = time.monotonic()
        for index in range(frontier // chunk):
            blocks = table[index * per_chunk : (index + 1) * per_chunk]
            if len(blocks) < per_chunk:
                return
            block_hashes, indexed = [], []
            for block_id in blocks:
                # A request that computed or loaded a prefix another one
                # published first holds a duplicate: the index keeps the other
                # block, under the same hash. Either serves the chunk.
                block_hash = kv.block(int(block_id)).hash
                canonical = kv.lookup(block_hash) if block_hash != -1 else -1
                if canonical < 0:
                    return  # not in the index: nothing to hold or write back
                block_hashes.append(block_hash)
                indexed.append(canonical)
            if (
                counted
                and self._draft_window is not None
                and any(manager.draft_rows_missing(int(b)) for b in indexed)
            ):
                # Without its draft rows it is not a hit, nor what is above;
                # all of it is still written back.
                counted = False
            digest = chunk_digest(hashes, index)
            held = self._coord_held.get(digest)
            if held is not None:
                held.seq = seq  # the freshest source for a write-back
                if held.parent is None and parent is not None:
                    held.parent = parent
                    self._coord_children.setdefault(parent, set()).add(digest)
                if held.counted != counted:
                    held.counted = counted
                    self._coord_event("add" if counted else "track", digest)
            else:
                self._coord_held[digest] = _Held(
                    seq, index, tuple(block_hashes), parent, counted
                )
                for block_hash in block_hashes:
                    self._coord_by_block.setdefault(block_hash, set()).add(digest)
                if parent is not None:
                    self._coord_children.setdefault(parent, set()).add(digest)
                self._coord_event("add" if counted else "track", digest)
            stored_at = self._coord_stored.get(digest, -1.0)
            if (
                self._coord_lossless
                and not self._coord_stage_first
                and now >= self._coord_withhold_paused_until
                and (
                    stored_at is None
                    or stored_at < 0
                    or now - stored_at >= _STORED_TRUST_S
                )
                and not self._coord_withhold_full(kv, len(indexed))
            ):
                for block_id in indexed:
                    kv.withhold(block_id)
                if not self._coord_on_evict:
                    self._coord_withheld_queue.append(digest)
            parent = digest

    def _coord_withhold_full(self, kv, blocks: int) -> bool:
        """X1 (ATOM_STORE_WRITE_TRIGGER=evict): withholding `blocks` more
        would pass the bound (ATOM_STORE_LOSSLESS_MAX_WITHHELD_FRAC of the
        usable blocks), free or in use; past it a withheld block leaves by the
        pool's overflow, evicted unwritten. Such a chunk is not withheld
        (`withhold_skipped_bound`)."""
        if not self._coord_on_evict:
            return False
        limit = int(self._coord_withhold_frac * kv.num_usable_blocks)
        if int(getattr(kv, "num_withheld", 0)) + blocks <= limit:
            return False
        self.coordinator_stats["withhold_skipped_bound"] += 1
        return True

    def _coord_hit(self, seq, chunks: int) -> None:
        """An admission hit `seq`'s first `chunks` chunks in HBM: a cold one
        among them is in use again, and is reported COLD again when it next
        reaches the tail -- by then the Store may have evicted it, and only a
        new COLD gets it a rewrite grant. One with a pin, a grant or a write
        pending keeps its state. With the cold zone the coordinator is told
        (WARM): it has left the zone, and its Store copy, if any, may go --
        under Store pressure and after the delete hysteresis, not at once."""
        cold = self._coord_cold
        if not cold or chunks <= 0:
            return
        hashes = prompt_chunk_hashes(seq, int(self.chunk_size))
        busy = (self._coord_pins, self._coord_to_write, self._coord_writing)
        for index in range(chunks):
            digest = chunk_digest(hashes, index)
            if digest in cold and not any(digest in pending for pending in busy):
                cold.discard(digest)
                self._coord_unanswered.pop(digest, None)
                self.coordinator_stats["cold_rearmed"] += 1
                if self._coord_zone_s is not None:
                    self._coord_event("warm", digest)

    def _coord_cold_budget(self, now: float) -> int:
        """How many cold-zone chunks may await their write at once: what the
        measured put rate writes within `_COLD_BUDGET_SHARE` of the zone's
        seconds. More would be evicted before their put (v18x: the zone filled
        at once, 40.9k chunks were granted at ~500 puts/s against a 60 s zone),
        and their claims crowd the pool."""
        samples = self._coord_put_samples
        if samples and now < samples[-1][0]:
            samples.clear()
        samples.append((now, self._coord_puts))
        while len(samples) > 2 and now - samples[1][0] >= _ZONE_RATE_S:
            samples.popleft()
        span = now - samples[0][0]
        rate = (self._coord_puts - samples[0][1]) / span if span >= 1.0 else 0.0
        budget = int(rate * self._coord_zone_s * _COLD_BUDGET_SHARE)
        return max(_COLD_BUDGET_FLOOR, budget)

    def _coord_zone_blocks(self, now: float) -> int | None:
        """The cold zone's size in blocks: `ATOM_STORE_COLD_ZONE_S` of HBM
        evictions at the mean rate of the last `_ZONE_RATE_S`, at least
        `_ZONE_MIN_CHUNKS` chunks, at most ``ATOM_STORE_COLD_ZONE_MAX_FRAC`` of the free cached
        blocks. None: the zone is off.

        Its chunks are written back unpinned: sized to cover a write's
        latency, the zone lets a write land before its blocks are evicted.
        One that does not is counted (`evicted_unwritten`). A mean, not a
        peak: one admission allocates hundreds of blocks in a step, and a
        zone that followed such bursts (v18y: 4.5-5.8k blocks/s read, ~800
        real) outgrew the pool, turned every held chunk cold and granted
        writes for all of them."""
        if self._coord_zone_s is None:
            return None
        kv = self._block_manager.kv
        evicted = int(getattr(kv, "blocks_evicted", 0))
        samples = self._coord_zone_samples
        if samples and (now < samples[-1][0] or evicted < samples[-1][1]):
            samples.clear()  # another clock, or a reset counter: start over
        samples.append((now, evicted))
        while len(samples) > 2 and now - samples[1][0] >= _ZONE_RATE_S:
            samples.popleft()
        span = now - samples[0][0]
        if span > 0:
            self._coord_zone_rate = (evicted - samples[0][1]) / span
        per_chunk = int(self.chunk_size) // int(self.virtual_block_size)
        size = max(
            _ZONE_MIN_CHUNKS * per_chunk,
            math.ceil(self._coord_zone_rate * self._coord_zone_s),
        )
        free = getattr(kv, "num_cached_free", None)
        if free is not None:
            size = min(
                size,
                max(
                    _ZONE_MIN_CHUNKS * per_chunk,
                    int(free() * self._coord_zone_max_free),
                ),
            )
        self._coord_zone_size = size
        return size

    def _coord_block_gone(self, block_hash: int) -> None:
        for digest in list(self._coord_by_block.get(block_hash, ())):
            self._coord_evict(digest)

    def _coord_evict(self, digest: bytes) -> None:
        """Evict `digest`. What is above it is no longer reachable: no longer
        held, but still tracked -- its pins and writes go on."""
        held = self._coord_held.pop(digest, None)
        if held is None:
            return
        at = self._coord_stored.get(digest, -1.0)
        if digest in self._coord_await_evict:
            # X1 v2: granted while resident; it left HBM now -- put it.
            self._coord_await_evict.discard(digest)
            self._coord_pending_puts.append(digest)
        in_ring = (
            digest in self._coord_staging
            or digest in self._coord_staged
            or (self._coord_stage_first and digest in self._coord_writing)
        )
        if in_ring:
            self.coordinator_stats["evicted_staged"] += 1
        elif digest not in self._coord_writing:
            # Leaving HBM with no copy known in the Store: lost from both tiers
            # unless another server holds or wrote it. Known only from a belief
            # older than `_STORED_TRUST_S`, it may be lost too.
            if at is None or at < 0:
                self.coordinator_stats["evicted_unwritten"] += 1
                if self._coord_stage_deferred.pop(digest, None) is not None:
                    self.coordinator_stats["stage_deferred_chunks_evicted"] += 1
            elif time.monotonic() - at >= _STORED_TRUST_S:
                self.coordinator_stats["evicted_stale_stored"] += 1
        if self._coord_touch and at is not None and at >= 0:
            # Released on its Store copy: touched, unless X1 did at release.
            if digest in self._coord_touched:
                self._coord_touched.discard(digest)
            else:
                self._coord_to_touch.append(digest)
        journey = getattr(self, "_journey", None)
        if journey is not None:
            if at is None or at < 0:
                journey.chunk_evicted("no")
            elif time.monotonic() - at < _STORED_TRUST_S:
                journey.chunk_evicted("yes")
            else:
                journey.chunk_evicted("unknown")
        for block_hash in held.hashes:
            owners = self._coord_by_block.get(block_hash)
            if owners is not None:
                owners.discard(digest)
                if not owners:
                    del self._coord_by_block[block_hash]
        if held.parent is not None:
            siblings = self._coord_children.get(held.parent)
            if siblings is not None:
                siblings.discard(digest)
        stack = list(self._coord_children.pop(digest, ()))
        for current in stack:
            child = self._coord_held.get(current)
            if child is not None:
                child.parent = None
        while stack:
            current = stack.pop()
            child = self._coord_held.get(current)
            if child is not None and child.counted:
                # Above an uncounted chunk nothing is counted: stop there.
                child.counted = False
                self._coord_event("track", current)
                stack.extend(self._coord_children.get(current, ()))
                self.coordinator_stats["unreachable"] += 1
        self._coord_cold.discard(digest)
        self._coord_asked.pop(digest, None)
        self._coord_unanswered.pop(digest, None)
        self._coord_to_write.pop(digest, None)
        staged = in_ring or (
            self._coord_on_evict
            and digest in self._coord_writing
            and digest not in self._coord_unstaged
        )
        if not staged:
            self._coord_granted_at.pop(digest, None)
            self._coord_writing.discard(digest)
        self._coord_unstaged.discard(digest)
        blocks = self._coord_pins.pop(digest, None)
        if blocks:
            # From inside the pool's eviction: freed at the next step.
            self._coord_release.extend(blocks)
        if staged:
            # X1: copied out, its put goes on from the ring; the coordinator
            # hears of the eviction after its WROTE, so the write stands.
            self._coord_evict_after_write.add(digest)
        else:
            self._coord_event("evict", digest)
        self.coordinator_stats["evicted"] += 1

    # -- cold, pins, writes ------------------------------------------------------
    def _coord_scan_cold(self, tail, now: float) -> None:
        """`tail`: the coldest free blocks, coldest first."""
        if tail is None:
            return
        kv = self._block_manager.kv
        cap = self._incr_pin_cap()
        pinned = self._incr_pinned_blocks()
        zone = self._coord_zone_s is not None
        budget = self._coord_cold_budget(now) if zone else 0
        if zone and self._coord_unanswered:
            # A COLD the coordinator never answers (it no longer tracks the
            # chunk for us) stops counting after a zone's worth of time.
            expiry = now - max(_ZONE_RATE_S, self._coord_zone_s)
            for digest, at in list(self._coord_unanswered.items()):
                if at < expiry:
                    del self._coord_unanswered[digest]
                    if self._coord_lossless:
                        # Withheld: reported again, or it waits for the valve.
                        self._coord_cold.discard(digest)
        outstanding = (
            len(self._coord_unanswered)
            + len(self._coord_to_write)
            + len(self._coord_writing)
        )
        lossless = self._coord_lossless
        for block_id in tail:
            for digest in list(self._coord_by_block.get(kv.block(block_id).hash, ())):
                if digest not in self._coord_held:
                    continue
                if digest in self._coord_cold:
                    if not (lossless and self._coord_stale_stored(digest, now)):
                        continue
                    # Its Store copy may have been evicted since it was known
                    # stored: withheld, and asked of the coordinator again.
                    self._coord_withhold(digest, True)
                    self.coordinator_stats["stale_stored_reverified"] += 1
                if zone:
                    if outstanding >= budget and not (
                        lossless
                        and kv.withheld_starved_since is not None
                        and kv.is_withheld(block_id)
                    ):
                        # The coldest are reported; the rest stay unreported
                        # (and unclaimed) until the writes catch up.
                        self.coordinator_stats["cold_budget_deferred"] += 1
                        return
                    outstanding += 1
                    self._coord_unanswered[digest] = now
                if (
                    self._coord_zone_s is None
                    and not self._coord_trusted(digest, now)
                    and self._incr_sw.coord_pins
                ):
                    if pinned >= cap:
                        self.coordinator_stats["cold_unpinned"] += 1
                        continue  # asked again next scan; stored ones go on
                    blocks = self._coord_pin(digest)
                    if blocks is None:
                        continue
                    pinned += blocks
                    self._coord_asked[digest] = now
                self._coord_cold.add(digest)
                self._coord_event("cold", digest)

    def _coord_pin(self, digest: bytes) -> int | None:
        """Claim every block of `digest`; None (and evicted) if one is gone."""
        held = self._coord_held[digest]
        kv = self._block_manager.kv
        claimed = []
        for block_hash in held.hashes:
            block_id = kv.lookup(block_hash)
            if block_id < 0 or kv.block(block_id).hash != block_hash:
                if claimed:
                    self._block_manager.free_leased_blocks(claimed)
                self._coord_evict(digest)
                return None
            # A pin, not a use, of a chunk the tail scan found cold.
            claim_lease = getattr(kv, "claim_lease", None)
            if claim_lease is not None:
                claim_lease(block_id, cold=True)
            else:
                kv.claim(block_id)
            claimed.append(block_id)
        self._coord_pins[digest] = tuple(claimed)
        return len(claimed)

    def _coord_unpin(self, digest: bytes) -> None:
        """Free a pin back to the cold end of the LRU: the chunk was cold when
        pinned and is in the Store now; freed to the hot end it would stay
        resident a second LRU lifetime."""
        self._coord_asked.pop(digest, None)
        blocks = self._coord_pins.pop(digest, None)
        if not blocks:
            return
        kv = self._block_manager.kv
        free_cold = getattr(kv, "free_cold", None)
        if free_cold is None or not self._incr_sw.cold_release:
            self._block_manager.free_leased_blocks(blocks)
            return
        # The last block ends coldest: a chunk is evicted from its end.
        for block_id in blocks:
            free_cold(block_id)

    def _coord_known_stored(self, digest: bytes) -> None:
        self._coord_deleted.pop(digest, None)
        self._coord_remember(self._coord_stored, digest, time.monotonic())
        if self._coord_lossless:
            self._coord_withhold(digest, False)

    def _coord_withhold(self, digest: bytes, on: bool) -> bool:
        """ATOM_STORE_LOSSLESS_EVICT: withhold (or release) the blocks of a
        held chunk. False if it is not held."""
        held = self._coord_held.get(digest)
        if held is None:
            return False
        kv = self._block_manager.kv
        for block_hash in held.hashes:
            block_id = kv.lookup(block_hash)
            if block_id >= 0:
                if on:
                    kv.withhold(block_id)
                else:
                    kv.release_withheld(block_id)
        return True

    def _coord_valve(self, now: float) -> None:
        """ATOM_STORE_LOSSLESS_EVICT's liveness valve: an allocation the
        withheld blocks alone could serve has waited
        ATOM_STORE_LOSSLESS_EVICT_MAX_WAIT_S (a smaller one served meanwhile
        does not end the wait): the coldest half of the withheld blocks the
        LRU passed over are released to it (`lossless_fallbacks`,
        `lossless_fallback_blocks`), and nothing new is withheld for twice
        that wait -- the released blocks are spent, not withheld again."""
        kv = self._block_manager.kv
        since = kv.withheld_starved_since
        if (
            since is not None
            and now - since >= self._coord_valve_s
            and now - kv.withheld_starved_seen < max(1.0, self._coord_valve_s)
        ):
            self.coordinator_stats["lossless_fallbacks"] += 1
            given = kv.release_coldest_withheld(max(1, (kv.num_withheld_free + 1) // 2))
            self.coordinator_stats["lossless_fallback_blocks"] += given
            self._coord_withhold_paused_until = now + 2 * self._coord_valve_s

    def _coord_scan_withheld(self, now: float) -> None:
        """ATOM_STORE_LOSSLESS_EVICT: COLD for every withheld chunk, not only
        those in the zone, in the order they were withheld, while the put
        budget lasts (past it, while an allocation waits, up to twice it).
        The coordinator answers each: SKIP (stored) or WRITE; either way its
        blocks are released once it is known stored."""
        queue = self._coord_withheld_queue
        if not queue:
            return
        kv = self._block_manager.kv
        budget = self._coord_cold_budget(now)
        if kv.withheld_starved_since is not None:
            budget *= 2
        outstanding = (
            len(self._coord_unanswered)
            + len(self._coord_to_write)
            + len(self._coord_writing)
        )
        while queue and outstanding < budget:
            digest = queue.popleft()
            if (
                digest not in self._coord_held
                or digest in self._coord_cold
                or self._coord_trusted(digest, now)
            ):
                continue  # gone, reported, or stored since
            outstanding += 1
            self._coord_unanswered[digest] = now
            self._coord_cold.add(digest)
            self._coord_event("cold", digest)
            self.coordinator_stats["cold_beyond_zone"] += 1

    def _coord_scan_evicting(self, now: float) -> None:
        """ATOM_STORE_WRITE_TRIGGER=evict: COLD for each withheld chunk the
        LRU passed over (it would be evicted now), coldest first, while the
        chunks reported and not yet copied out stay within
        ATOM_STORE_D2H_MAX_HBM_FRAC of the usable blocks."""
        kv = self._block_manager.kv
        per_chunk = max(1, int(self.chunk_size) // int(self.virtual_block_size))
        bound = max(
            1,
            int(envs.ATOM_STORE_D2H_MAX_HBM_FRAC * kv.num_usable_blocks) // per_chunk,
        )
        outstanding = (
            len(self._coord_unanswered)
            + len(self._coord_to_write)
            + len(self._coord_unstaged)
        )
        seen: set = set()
        # Past half the bound the coldest withheld are reported too, before
        # an allocation reaches them: the bound holds by their writes.
        limit = int(self._coord_withhold_frac * kv.num_usable_blocks)
        extra = max(0, int(kv.num_withheld_free) - limit // 2)
        if outstanding >= bound:
            if extra or kv.withheld_starved_since is not None:
                self.coordinator_stats["evict_d2h_deferred"] += 1
            return
        # At most what the bound can still take past those already reported.
        extra = min(extra, (bound + len(self._coord_cold)) * per_chunk)
        for block_id in kv.passed_over_withheld(extra):
            if outstanding >= bound:
                self.coordinator_stats["evict_d2h_deferred"] += 1
                return
            for digest in list(self._coord_by_block.get(kv.block(block_id).hash, ())):
                if (
                    digest in seen
                    or digest not in self._coord_held
                    or digest in self._coord_cold
                    or digest in self._coord_writing
                ):
                    continue
                seen.add(digest)
                if self._coord_trusted(digest, now):
                    # Known stored: released with no copy.
                    self._coord_withhold(digest, False)
                    self.coordinator_stats["evict_stored_no_copy"] += 1
                    if self._coord_touch:
                        self._coord_to_touch.append(digest)
                        self._coord_touched.add(digest)
                    continue
                outstanding += 1
                self._coord_unanswered[digest] = now
                self._coord_cold.add(digest)
                self._coord_event("cold", digest)
                self.coordinator_stats["evict_reported"] += 1

    def _source_group_finished(self, identity) -> None:
        super()._source_group_finished(identity)
        if not self._coord or not self._coord_on_evict or not self._coord_unstaged:
            return
        operation = identity.save_operation
        hashes = self._coord_write_hashes.get(operation.req_id)
        if hashes is None:
            return
        # Every rank copied these chunks out of HBM: the ring has them.
        chunk = int(self.chunk_size)
        for start, end in identity.ranges:
            for index in range(start // chunk, -(-end // chunk)):
                digest = chunk_digest(hashes, index)
                if digest in self._coord_unstaged:
                    self._coord_unstaged.discard(digest)
                    self._coord_withhold(digest, False)
                    self.coordinator_stats["evict_staged_released"] += 1

    # -- X1 v2: stage first (ATOM_STORE_WRITE_TRIGGER=evict_staged) ------------
    def _coord_stage_tail(self, now: float) -> None:
        """X1 v2. The window is positional: the coldest K free cached blocks,
        K = ATOM_STORE_D2H_MAX_HBM_FRAC x the usable blocks, stored chunks and
        not alike -- what the next allocations evict, never deeper. It is
        staged only while an eviction is near (fewer vacant free blocks than
        K); then each chunk in it the Store is not known to hold (any age:
        the coordinator says when one is gone) is staged: withheld only until
        every rank copied it into its ring (a late save in the "stage"
        phase), then released to the LRU, and reported COLD once parked.
        A WRITE grant puts it from the ring only once it left HBM
        (`_coord_await_evict`); one used again meanwhile -- out of the window
        still resident -- has its ring copy dropped, so nothing resident is
        put. Past the window's chunks in flight the rest wait
        (`stage_deferred_events`; `stage_deferred_chunks_evicted` those then
        evicted unwritten)."""
        kv = self._block_manager.kv
        chunk = int(self.chunk_size)
        per_chunk = max(1, chunk // int(self.virtual_block_size))
        window = max(
            per_chunk, int(envs.ATOM_STORE_D2H_MAX_HBM_FRAC * kv.num_usable_blocks)
        )
        tail = kv.coldest_cached_ids(0.0, count=window, remember=False)
        in_window: set = set()
        for block_id in tail:
            in_window.update(self._coord_by_block.get(kv.block(block_id).hash, ()))
        # Granted and waiting for eviction, but used again: drop the copy.
        for digest in list(self._coord_await_evict):
            if digest in self._coord_held and digest not in in_window:
                self._coord_await_evict.discard(digest)
                self._coord_ring_ops.append(("drop", None, [digest]))
                self.coordinator_stats["stage_rehit_dropped"] += 1
                self._coord_write_done([digest], False, now)
        vacant = int(kv.num_free) - int(getattr(kv, "num_reusable_free", 0))
        if vacant >= window:
            return  # no eviction near: nothing staged
        room = window // per_chunk - len(self._coord_staging)
        picked: dict[int, list] = {}
        seen: set = set()
        deferred = False
        for block_id in tail:
            for digest in self._coord_by_block.get(kv.block(block_id).hash, ()):
                if digest in seen:
                    continue
                seen.add(digest)
                held = self._coord_held.get(digest)
                if (
                    held is None
                    or digest in self._coord_staging
                    or digest in self._coord_staged
                    or digest in self._coord_writing
                    or digest in self._coord_stored
                ):
                    continue  # in hand, or the Store holds it: evicted as is
                if room <= 0:
                    deferred = True
                    self._coord_stage_deferred[digest] = None
                    continue
                room -= 1
                self._coord_stage_deferred.pop(digest, None)
                picked.setdefault(id(held.seq), []).append(held)
        if deferred:
            self.coordinator_stats["stage_deferred_events"] += 1
        while len(self._coord_stage_deferred) > _STORED_CAP:
            self._coord_stage_deferred.popitem(last=False)
        for helds in picked.values():
            seq = helds[0].seq
            helds.sort(key=lambda held: held.index)
            hashes = prompt_chunk_hashes(seq, chunk)
            runs, first = [], helds[0].index
            last = first
            for held in helds[1:]:
                if held.index != last + 1:
                    runs.append((first, last))
                    first = held.index
                last = held.index
            runs.append((first, last))
            for first, last in runs:
                source = self._coord_write_source(seq)
                source._store_phase = "stage"
                source._put_path = "x1_stage"
                source._offload_finished = True
                source._offload_released = True
                source._offload_finished_cached_tokens = (last + 1) * chunk
                self._save_tracker[str(source.id)] = [source, first * chunk]
                self._coord_write_hashes[source.id] = hashes
                while len(self._coord_write_hashes) > _STORED_CAP:
                    self._coord_write_hashes.popitem(last=False)
                for index in range(first, last + 1):
                    digest = chunk_digest(hashes, index)
                    self._coord_withhold(digest, True)  # until copied out
                    self._coord_staging[digest] = now
                    self._coord_unstaged.add(digest)
                self.coordinator_stats["stages"] += 1

    def _coord_stage_done(self, digest: bytes, succeeded, now) -> bool:
        """A stage save's terminal for `digest`; False if it is not staging.
        Parked (True, or a terminal that does not say): reported COLD. Not
        (the ring full): a counted discard -- released, evicted unwritten."""
        if self._coord_staging.pop(digest, None) is None:
            return False
        self._coord_unstaged.discard(digest)
        self._coord_withhold(digest, False)
        if succeeded is False:
            self.coordinator_stats["discard_ring"] += 1
            if digest in self._coord_evict_after_write:
                self._coord_evict_after_write.discard(digest)
                self._coord_event("evict", digest)
            return True
        self._coord_staged.add(digest)
        self._coord_unanswered[digest] = time.monotonic() if now is None else now
        self._coord_cold.add(digest)
        self._coord_event("cold", digest)
        self.coordinator_stats["staged_at_evict"] += 1
        return True

    def _coord_take_ring_ops(self) -> list:
        """The ring puts (granted, in pieces) and drops for this step's
        metadata."""
        if self._coord_pending_puts:
            puts, self._coord_pending_puts = self._coord_pending_puts, []
            size = self._coord_piece_chunks
            for start in range(0, len(puts), size):
                piece = puts[start : start + size]
                operation = ("x1", self._coord_incarnation, next(self._coord_ring_seq))
                self._coord_ring_puts[operation] = piece
                self._coord_ring_ops.append(("put", operation, piece))
                self.coordinator_stats["ring_puts"] += 1
        ops, self._coord_ring_ops = self._coord_ring_ops, []
        return ops

    def _coord_ring_put_done(self, operation, succeeded: bool) -> None:
        digests = self._coord_ring_puts.pop(operation, None)
        if digests is not None:
            self._coord_write_done(digests, bool(succeeded))

    def _coord_stale_stored(self, digest: bytes, now: float) -> bool:
        """Answered, known stored only `_STORED_TRUST_S` ago or earlier, and
        nothing pending for it."""
        at = self._coord_stored.get(digest, -1.0)
        return (
            at is not None
            and at >= 0
            and now - at >= _STORED_TRUST_S
            and digest not in self._coord_unanswered
            and digest not in self._coord_to_write
            and digest not in self._coord_writing
        )

    def _coord_trusted(self, digest: bytes, now: float) -> bool:
        """Known stored recently enough to leave unpinned when it turns cold.

        The Store evicts on its own and tells no one: the coordinator learns
        of it only when it next checks (a grant). A cold chunk left unpinned
        on an old belief is evicted from HBM before the rewrite its grant
        asks for -- lost from both tiers (`cold_stale_stored` counts the
        beliefs too old to trust)."""
        at = self._coord_stored.get(digest, -1.0)
        if at is None or at < 0:
            return False
        if now - at < _STORED_TRUST_S:
            return True
        self.coordinator_stats["cold_stale_stored"] += 1
        return False

    @staticmethod
    def _coord_remember(history: OrderedDict, digest: bytes, value=None) -> None:
        history[digest] = value
        history.move_to_end(digest)
        while len(history) > _STORED_CAP:
            history.popitem(last=False)

    def _coord_miss(self, kind: str, seq, first: int, count: int) -> None:
        """ATOM_STORE_MISS_ATTRIB (log-only): a Store miss of `count` chunks
        from chunk `first` of `seq` -- ``lookup``, a lookup that stopped short
        of the prompt there, or ``load_fail``, a load whose get failed. One
        event; the coordinator says why the Store lacks that chunk."""
        if not self._coord_miss_attrib or count <= 0:
            return
        digest = chunk_digest(prompt_chunk_hashes(seq, int(self.chunk_size)), first)
        self._coord_event("miss", digest, kind, int(count))
        self.coordinator_stats[f"miss_reported_{kind}"] += 1

    def _coord_load_failed(self, seq, first: int, end: int) -> None:
        """A Store load of chunks `[first, end)` failed: whether the
        coordinator had deleted one of them (the scheduler does not see the
        per-key codes; the workers log those)."""
        hashes = prompt_chunk_hashes(seq, int(self.chunk_size))
        deleted = any(
            chunk_digest(hashes, index) in self._coord_deleted
            for index in range(first, end)
        )
        self.coordinator_stats[
            "load_not_found_after_delete" if deleted else "load_failed_other"
        ] += 1

    def _coord_pinned_blocks(self) -> int:
        return len(self._coord_release) + sum(
            len(blocks) for blocks in self._coord_pins.values()
        )

    def _coord_emit_writes(self, now: float) -> None:
        """Put the granted chunks, one late save per run of a request's
        contiguous chunks, each under its own source (`_coord_write_source`),
        while the chunks being written claim less than
        `_WRITE_CLAIM_FRACTION` of the KV pool.

        Parent-first: a run also takes the chunks below it this server holds
        and does not know stored, while a running request uses them (at most
        `_ANCESTOR_CHUNKS`, down to the first known stored -- however long
        ago: a hot prefix is not put again every `_STORED_TRUST_S` --, being
        written, or not in use). LRU order sends a suffix cold before the
        prefix it extends, which a prefix in use never is: written alone, the
        suffix would sit in the Store above a hole and no lookup counts past
        a hole -- a request on another server, without the prefix in HBM,
        would load nothing. In use, the ancestors are resident and their
        reacquisition by the late save moves nothing in the LRU (a free one
        would come back from it as just used) (``ancestors_written``)."""
        if now - self._coord_heard_at > _FALLBACK_S:
            # No answer for a pin, from a coordinator silent as long: write
            # it, unasked.
            for digest, since in list(self._coord_asked.items()):
                if now - since > _FALLBACK_S and digest not in self._coord_writing:
                    del self._coord_asked[digest]
                    self._coord_to_write.setdefault(digest, False)
                    self.coordinator_stats["fallback_writes"] += 1
        if not self._coord_to_write:
            return
        runs: dict[int, list] = {}
        for digest in self._coord_to_write:
            held = self._coord_held.get(digest)
            if held is not None and digest not in self._coord_writing:
                runs.setdefault(id(held.seq), []).append(held)
        chunk = int(self.chunk_size)
        per_chunk = max(1, chunk // int(self.virtual_block_size))
        budget = int(
            _WRITE_CLAIM_FRACTION * int(self._block_manager.kv.num_usable_blocks)
        )
        for helds in runs.values():
            seq = helds[0].seq
            helds.sort(key=lambda held: held.index)
            hashes = prompt_chunk_hashes(seq, chunk)
            # Every contiguous run of granted chunks, each its own late save.
            segments, first = [], helds[0].index
            last = first
            for held in helds[1:]:
                if held.index != last + 1:
                    segments.append((first, last))
                    first = held.index
                last = held.index
            segments.append((first, last))
            # Pieces of at most `_coord_piece_chunks`, head (coldest) first: a
            # late save stops at the first evicted block of its range, so a
            # piece loses only itself (v18x: whole-request runs found their
            # head evicted and stored nothing of 12k-280k resident tokens).
            size = self._coord_piece_chunks
            segments = [
                (start, min(start + size - 1, end))
                for begin, end in segments
                for start in range(begin, end + 1, size)
            ]
            for first, last in segments:
                if len(self._coord_writing) * per_chunk >= budget:
                    self.coordinator_stats["writes_deferred_claims"] += 1
                    return  # in-flight write-backs claim enough of the pool
                floor = max(0, first - _ANCESTOR_CHUNKS)
                while first > floor:
                    below = chunk_digest(hashes, first - 1)
                    if (
                        below in self._coord_writing
                        or below in self._coord_stored
                        or not self._coord_in_use(below)
                    ):
                        break
                    first -= 1
                    self.coordinator_stats["ancestors_written"] += 1
                source = self._coord_write_source(seq)
                source._put_path = "late_save"
                if self._coord_on_evict:
                    self._coord_write_hashes[source.id] = hashes
                    while len(self._coord_write_hashes) > _STORED_CAP:
                        self._coord_write_hashes.popitem(last=False)
                source._offload_finished = True
                source._offload_released = True
                source._offload_finished_cached_tokens = (last + 1) * chunk
                self._save_tracker[str(source.id)] = [source, first * chunk]
                for index in range(first, last + 1):
                    digest = chunk_digest(hashes, index)
                    self._coord_to_write.pop(digest, None)
                    self._coord_writing.add(digest)
                    if self._coord_on_evict:
                        self._coord_unstaged.add(digest)
                self.coordinator_stats["writes"] += 1

    def _coord_write_source(self, seq):
        """A write-back's own source: a shallow copy of the finished request
        `seq` under an id of its own (negative: no request has one), so its
        late save is tracked apart. The save path allows one save per request
        id at a time; under one id, every run of a busy prefix waited for the
        previous run's store terminal (v18z: 337k chunks granted, 150k
        written at +11 min) while its unpinned cold-zone blocks were evicted."""
        source = copy.copy(seq)
        source.id = next(self._coord_source_ids)
        return source

    def _coord_oldest_grant_s(self, now: float) -> float:
        """Age of the oldest granted write not yet terminated (-1: none)."""
        if not self._coord_granted_at:
            return -1.0
        return now - min(self._coord_granted_at.values())

    def _coord_in_use(self, digest: bytes) -> bool:
        """Every block of held chunk `digest` is in the index and in use."""
        held = self._coord_held.get(digest)
        if held is None:
            return False
        kv = self._block_manager.kv
        for block_hash in held.hashes:
            block_id = kv.lookup(block_hash)
            if block_id < 0 or kv.block(block_id).ref_count <= 0:
                return False
        return True

    def _coord_write_cut(self, seq, written: int, end: int) -> None:
        """A write-back's late save covers only ``[.., written)`` of the run
        ending at `end` (a block of it evicted since the grant, or nothing
        resident): the chunks past the cut failed."""
        chunk = int(self.chunk_size)
        first, last = written // chunk, end // chunk
        if first >= last:
            return
        hashes = prompt_chunk_hashes(seq, chunk)
        cut = [chunk_digest(hashes, index) for index in range(first, last)]
        cut = [digest for digest in cut if digest in self._coord_writing]
        if cut:
            self.coordinator_stats["writes_cut"] += len(cut)
            self._coord_write_done(cut, False)

    def _coord_write_done(
        self, digests, succeeded: bool | None, now: float | None = None
    ) -> None:
        """A late save's store terminal: tell the coordinator; free the pins
        of what is confirmed in the Store, keep the rest for the next grant.

        None: a terminal that does not say whether the put succeeded (no early
        block release); the pin stays until the coordinator, having checked
        the Store, answers SKIP (it is there) or WRITE (put it again)."""
        if self._coord_staging:
            digests = [
                digest
                for digest in digests
                if not self._coord_stage_done(digest, succeeded, now)
            ]
        for digest in digests:
            if digest not in self._coord_writing:
                continue
            self._coord_writing.discard(digest)
            self._coord_unstaged.discard(digest)
            self._coord_granted_at.pop(digest, None)
            self._coord_puts += 1
            self._coord_event("wrote", digest, succeeded)
            if digest in self._coord_evict_after_write:
                self._coord_evict_after_write.discard(digest)
                self._coord_event("evict", digest)
            if succeeded:
                self._coord_known_stored(digest)
                self._coord_unpin(digest)
                self.coordinator_stats["written"] += 1
                continue
            if digest in self._coord_pins:  # awaits the coordinator again
                self._coord_asked[digest] = time.monotonic() if now is None else now
            if succeeded is None:
                self.coordinator_stats["written_unverified"] += 1
            else:
                self.coordinator_stats["write_failed"] += 1

    # -- reads -------------------------------------------------------------------
    def _coord_read(self, sid: str, seq, first: int, end: int) -> None:
        chunk = int(self.chunk_size)
        previous = self._coord_reads.get(sid)
        key = (first // chunk, end // chunk)
        if previous is not None and previous[0] is seq and previous[2] == key:
            return
        self._coord_unread(sid)
        hashes = prompt_chunk_hashes(seq, chunk)
        digests = [chunk_digest(hashes, i) for i in range(*key)]
        self._coord_reads[sid] = (seq, digests, key)
        for digest in digests:
            self._coord_event("read", digest)

    def _coord_unread(self, sid: str) -> None:
        previous = self._coord_reads.pop(sid, None)
        if previous is not None:
            for digest in previous[1]:
                self._coord_event("unread", digest)

    def _coord_flush_touches(self) -> None:
        """ATOM_STORE_TOUCH_ON_EVICT: touch the chunks released on their Store
        copy since the last step, off this thread (`touch_digests_async`)."""
        done = self._coord_touch_done
        while done:
            keys, rpcs = done.popleft()
            self.coordinator_stats["touch_keys"] += keys
            self.coordinator_stats["touch_rpcs"] += rpcs
        if not self._coord_to_touch:
            return
        digests, self._coord_to_touch = self._coord_to_touch, []
        if len(self._coord_touched) > _STORED_CAP:
            self._coord_touched.clear()
        submitted = self._store_lookup.touch_digests_async(
            digests, lambda keys, rpcs: done.append((keys, rpcs))
        )
        key = "touches_on_evict" if submitted else "touches_dropped"
        self.coordinator_stats[key] += len(digests)

    # -- the step ------------------------------------------------------------------
    def _coord_tick(self, now: float, tail) -> None:
        if self._coord_release:
            released, self._coord_release = self._coord_release, []
            self._block_manager.free_leased_blocks(released)
        if self._coord_touch:
            self._coord_flush_touches()
        self._coord_receive(now)
        if self._coord_lossless:
            kv = self._block_manager.kv
            kv.withhold_limit = int(self._coord_withhold_frac * kv.num_usable_blocks)
            self._coord_valve(now)
        if self._coord_stage_first:
            self._coord_stage_tail(now)
        elif self._coord_on_evict:
            self._coord_scan_evicting(now)
        else:
            self._coord_scan_cold(tail, now)
            if self._coord_lossless and tail is not None:
                self._coord_scan_withheld(now)
        self._coord_emit_writes(now)
        if getattr(self._coord_client, "lost", False):
            # A dropped message: introduce again, then the snapshot.
            self._coord_client.lost = False
            self._coord_hello(now)
        elif (
            self._coord_hello_at is not None
            and now - self._coord_hello_at > _FALLBACK_S
        ):
            self._coord_hello(now)  # its answer never came
        elif now - getattr(self, "_coord_sent_at", 0.0) > _PING_S:
            self._coord_send({"t": "ping"})
        self._coord_flush()


__all__ = ["CoordinatedStoreMixin"]
