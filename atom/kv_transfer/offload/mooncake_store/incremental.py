# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""``ATOM_STORE_MODE=incremental``: a prefill server's Store holds what its HBM
does not.

In ``full`` mode (the default) the scheduler writes every computed chunk through to the Store as
the prefill runs, so the Store mirrors the HBM prefix cache. In ``incremental`` mode, on the
Mooncake Store scheduler:

1. **No write-through.** A running request emits no save (`_save_held`). When
   it finishes, its unsaved prefix ``[saved, frontier)`` becomes a deferred
   record, and its blocks go back to the pool like any other request's.
2. **Pre-write from the LRU tail.** At most every `_CHECK_INTERVAL_S`, a record
   one of whose chunks' blocks reached the coldest ``ATOM_STORE_INCREMENTAL_TAIL_PCT``
   percent of the free prefix-cache LRU (`BlockPool.coldest_cached_ids`), or
   was evicted already, goes back into the save tracker as a finished,
   released request: the late save reacquires the still-resident prefix by
   hash (`_late_save_source`), and an evicted block truncates it there
   (``truncated_late_saves``) and drops the rest of the record. Those late
   saves pin their blocks until the workers pack them, so all of them
   together pin at most `_PIN_FRACTION` of the pool: a record goes out in
   pieces of what the cap leaves, the next once the previous left the
   tracker, and the scan stops promoting at the cap. A scheduler without
   early block release (the state-tier one) leases nothing for a late save,
   so the blocks it reacquired are kept per save here and given back at its
   terminal (`finished_saving`, a store terminal, an abandon, or the abandon
   window: `_incr_settle_claim` / `_incr_reclaim_claim`). Leading chunks this scheduler knows are
   written or being written are skipped. A newer record whose prefix covers
   an older one (same chain digest at the older's last chunk) drops the older.
3. **Hit from the HBM floor.** A lookup probes every chunk without a read
   lease and keeps a per-chunk presence vector (`_StoreLookup._presence_of`:
   every rank, and every draft rank inside the draft read window). The tier
   hit is the run of present chunks from the request's chunk-aligned HBM floor
   (`_incr_run_hit`, before the park decision and the hit lowering; recounted
   from admission's final floor in `update_state_after_alloc`), never past a
   missing chunk; only that run is leased. Chunks below the floor come from
   HBM whatever the Store holds, so a hole there no longer ends the hit. The
   save floor is the first absent chunk from chunk 0. Co-evict is forced off.
4. **Delete on reuse** (unless ``ATOM_STORE_INCREMENTAL_REMOVALS=0``). Chunks a
   request reuses from HBM (at admission: those its lookup found present and
   whose blocks have their draft rows) or loads from the Store (once the load
   succeeded) are removed from the Store, from chunk 0, and the request's save floor is
   lowered to the first removed chunk so its own record puts them again once
   they cool. The removal is one unforced ``remove_many`` per pool on a
   background worker (`_StoreLookup.remove_chunk_objects`), issued
   `_REMOVE_DELAY_S` after the reuse: the request's own lookup and load gave
   those objects a read lease (10 s by master default), which an unforced
   remove is refused by. A chunk refused for a lease or a transient failure
   (`scheduler._RETRYABLE_REMOVE_CODES`) is asked again after `_RETRY_BASE_S`,
   doubling up to `_RETRY_MAX_S`, at most `_RETRY_LIMIT` times, while it is
   still DELETING; OBJECT_NOT_FOUND on a retry (evicted meanwhile) ends it
   (``removals_gone``). Until it is issued a removal can be withdrawn (an
   admission taken back; a record pre-writing the chunk keeps it instead).
   A Store hit a request holds -- its lookup answered, its load not yet
   reported -- has the read leases of the chunks it will load renewed every
   `_KEEPALIVE_S` (`_incr_keepalive`), so neither this server's removals nor
   another prefill server's succeed under a waiting reader; and this server
   never removes a chunk another of its requests holds that way. The
   keepalive covers only holds leased `_RENEW_AGE_S` or more ago: every load
   in flight, and the waiters, earliest arrival first, while the chunks it
   leases fit `ATOM_STORE_INCR_KEEPALIVE_CHUNKS`; a load's own pre-get
   renewal never blocks the scheduler (`_incr_ensure_lookup_pin`).
5. **Ordering.** A per-chunk state map (bounded, oldest forgotten first) owned
   by the scheduler thread: WRITING (a save in flight), STORED, DELETING. A
   delete of a WRITING chunk waits for the write's terminal; a pre-write
   skips STORED / WRITING chunks and waits while a removal of one of its
   chunks is in flight.

State-checkpoint images, the decode side and the LMCache backends are
untouched. In ``full`` mode every hook here checks one cached bool and defers to its
base: no state map, no tail scan, no removal worker.
"""

from __future__ import annotations

import functools
import heapq
import logging
import math
import time
from collections import Counter, OrderedDict, deque
from dataclasses import dataclass
from typing import Any

from atom.kv_transfer.disaggregation.types import LoadOperationId, SaveOperationId
from atom.kv_transfer.offload.chunked_scheduler import DENSE_PAGE_STORE_CHANNEL
from atom.kv_transfer.offload.kv_store.keys import chunk_digest
from atom.kv_transfer.offload.kv_store.scheduler import prompt_chunk_hashes
from atom.kv_transfer.offload.metadata import KV_STORE_RING_PUT_CHANNEL, LoadSpec
from atom.kv_transfer.offload.mooncake_store.coordinated import CoordinatedStoreMixin
from atom.kv_transfer.offload.mooncake_store.switches import Switches
from atom.utils import envs

logger = logging.getLogger("atom")

STORE_MODES = ("full", "incremental")
WRITE_TRIGGERS = ("prompt_chunk_ready", "evict", "evict_staged")

# A chunk's presence in a lookup's per-chunk vector
# (`_StoreLookup._presence_of`): every rank (and draft rank in the draft read
# window) holds it, one answered it absent, or no pool answered.
ABSENT, PRESENT, UNKNOWN = 0, 1, 2

WRITING = "writing"
STORED = "stored"
DELETING = "deleting"

# Chunks the state map remembers; the oldest are forgotten first. A forgotten
# chunk is "unknown": a pre-write puts it (the worker's put of an existing key
# moves nothing) and a delete removes it at once.
_STATE_CAP = 1 << 18
# Blocks the pre-writes' late saves may pin at once, as a fraction of the KV
# pool (at least one chunk): each pins its range until the workers pack it.
# ATOM_STORE_INCR_PIN_PCT sets it; this is its default.
_PIN_FRACTION = 0.05
# Seconds between two scans of the deferred records against the LRU tail.
_CHECK_INTERVAL_S = 0.5
# Seconds from a reuse to its removal: past the read lease (10 s by master
# default) the request's own lookup or load renewal granted.
_REMOVE_DELAY_S = 11.0
_STATS_INTERVAL_S = 60.0
# A removal refused for a read lease or a transient failure is asked again
# after _RETRY_BASE_S, doubling up to _RETRY_MAX_S, at most _RETRY_LIMIT times.
_RETRY_BASE_S = 11.0
_RETRY_MAX_S = 60.0
_RETRY_LIMIT = 5
# Seconds between two lease keepalive rounds of the held Store hits: under the
# 10 s read lease a lookup or renewal grants (master default).
_KEEPALIVE_S = 4.0
# A hit held longer than this is dropped from the keepalive.
_HOLD_MAX_S = 600.0
# A hold whose keys were leased less than this ago is not renewed: the lease
# (10 s) still covers the next round.
_RENEW_AGE_S = 5.0
# Admissions a step leases on the scheduler thread (`_incr_admit_lease`); the
# rest renew off it with the step's pre-load batch. One such lease slower than
# _ADMIT_LEASE_SLOW_S stops them for _ADMIT_LEASE_BACKOFF_S: a slow master
# holds the scheduler once, not every step.
_ADMIT_LEASES_PER_STEP = 4
_ADMIT_LEASE_SLOW_S = 0.1
_ADMIT_LEASE_BACKOFF_S = 10.0
# With ATOM_STORE_CAPACITY_CHUNKS, the keepalive's chunk budget follows the
# admission and put rates of the last _RATE_WINDOW_S (`_incr_lease_budget`),
# at least _LEASE_BUDGET_FLOOR chunks (under the cap).
_RATE_WINDOW_S = 60.0
_LEASE_BUDGET_FLOOR = 1024
# ATOM_STORE_SHARED_LEASES: most waiters one demand report lists; a grant not
# renewed for this many keepalive periods (at least _GRANT_STALE_MIN_S) is
# stale (ATOM_STORE_LEASE_FALLBACK).
_DEMAND_WAITERS = 1024
_GRANT_STALE_PERIODS = 5
_GRANT_STALE_MIN_S = 10.0


def _arrival(seq) -> int:
    """Arrival order of `seq`; `Sequence.id` counts arrivals."""
    try:
        return int(seq.id)
    except (TypeError, ValueError):
        return 0


@dataclass(eq=False)
class _Deferred:
    """A finished request's prefix ``[saved, frontier)``, not yet put."""

    seq: Any
    saved: int
    frontier: int
    # (block id, content hash) of each chunk's last block at finish.
    samples: list
    end_digest: bytes


@dataclass(eq=False)
class _Removal:
    due: float
    sid: str
    # The admission that asked for it, so a take-back withdraws it; None when
    # nothing can withdraw it (a finished load, a write that completed).
    owner: Any
    digests: list
    # Retries before this one (`_RETRY_LIMIT`).
    attempt: int = 0


class StoreIncrementalMixin(CoordinatedStoreMixin):
    """The ``ATOM_STORE_MODE=incremental`` hooks of a chunked Store scheduler."""

    _incremental = False
    _waiter_leases = False
    _staged_verdicts = False
    # ATOM_STORE_JOURNEY_LOG (`journey.StoreJourney`), set by the scheduler.
    _journey = None

    def _init_store_incremental(self) -> None:
        mode = envs.ATOM_STORE_MODE
        if mode not in STORE_MODES:
            raise ValueError(
                f"ATOM_STORE_MODE must be one of {'/'.join(STORE_MODES)}, got {mode!r}"
            )
        trigger = envs.ATOM_STORE_WRITE_TRIGGER
        if trigger not in WRITE_TRIGGERS:
            raise ValueError(
                f"ATOM_STORE_WRITE_TRIGGER must be one of {'/'.join(WRITE_TRIGGERS)}, "
                f"got {trigger!r}"
            )
        if trigger != "prompt_chunk_ready" and (
            mode != "incremental" or not envs.ATOM_STORE_COORDINATOR
        ):
            raise ValueError(
                f"ATOM_STORE_WRITE_TRIGGER={trigger} needs "
                "ATOM_STORE_MODE=incremental under the coordinator "
                "(ATOM_STORE_COORDINATOR)"
            )
        # Staged saves report their puts' verdict on the store channel also
        # without early block release (`KVStoreOffloadConnector._staged_done`).
        self._staged_verdicts = envs.ATOM_STORE_STAGING_MODE == "registered_host"
        # One cached check every hook makes; the rest exists only when on.
        self._incremental = mode == "incremental" and bool(self._do_save)
        # Store hits held and their leases kept alive (`_incr_keepalive`):
        # always in incremental mode; in full mode with ATOM_STORE_SHARED_LEASES.
        self._waiter_leases = self._incremental
        if not self._incremental:
            if envs.ATOM_STORE_SHARED_LEASES and self._do_load:
                self._incr_loads = {}
                self._incr_presence = {}
                self._incr_floor = {}
                self._init_waiter_leases()
                self._waiter_leases = True
                logger.info(
                    "Mooncake Store offload: ATOM_STORE_SHARED_LEASES: full mode "
                    "holds each Store hit and renews it, verified, until its "
                    "load (%d chunks of %d members' budget)",
                    self._incr_global_budget // self._lease_members,
                    self._lease_members,
                )
            return
        tail_pct = float(envs.ATOM_STORE_INCREMENTAL_TAIL_PCT)
        if not 1.0 <= tail_pct <= 50.0:
            raise ValueError(
                f"ATOM_STORE_INCREMENTAL_TAIL_PCT needs 1-50, got {tail_pct:g}"
            )
        self._incr_tail = tail_pct / 100.0
        pin_pct = float(envs.ATOM_STORE_INCR_PIN_PCT)
        if not 1.0 <= pin_pct <= 50.0:
            raise ValueError(f"ATOM_STORE_INCR_PIN_PCT needs 1-50, got {pin_pct:g}")
        self._incr_pin_fraction = pin_pct / 100.0
        # ATOM_STORE_INCREMENTAL_REMOVALS=0: nothing is removed from the Store;
        # everything else stays incremental.
        self._incr_removals = bool(envs.ATOM_STORE_INCREMENTAL_REMOVALS)
        # A Store object is removed only when every prefill server's HBM holds
        # it. Without the coordinator a server knows only its own HBM: it
        # removes only when it is the sole prefill server
        # (ATOM_STORE_INCR_SOLE_PREFILL); otherwise the coordinator decides.
        self._incr_sole = bool(envs.ATOM_STORE_INCR_SOLE_PREFILL)
        if envs.ATOM_STORE_STATE_DROP_SUPERSEDED:
            raise ValueError(
                "ATOM_STORE_STATE_DROP_SUPERSEDED=1 is refused under "
                "ATOM_STORE_MODE=incremental: a state image is removed from the "
                "Store only when every prefill server's HBM holds it, which this "
                "drop does not check"
            )
        # Each part switchable for bisection, from its env or a control file
        # read while the server runs (`switches.Switches`).
        self._incr_sw = Switches()
        self._incr_removals = self._incr_sw.removals and self._incr_sole
        if self._incr_sw.removals and not self._incr_sole:
            logger.info(
                "Mooncake Store offload: incremental removals need every prefill "
                "server's HBM to hold a chunk: off without the coordinator unless "
                "ATOM_STORE_INCR_SOLE_PREFILL=1"
            )
        backend = self._store_lookup
        if backend._coevict:
            # A hole a removal made on purpose must not cascade into removing
            # the suffix above it.
            backend._coevict = False
            logger.info(
                "Mooncake Store offload: ATOM_STORE_COEVICT_ORPHANS is off under "
                "ATOM_STORE_MODE=incremental"
            )
        # Lookups probe without a lease and keep a per-chunk presence vector;
        # the hit is the run from the request's HBM floor (`_incr_run_hit`).
        # ATOM_STORE_INCR_LOOKUP_TOUCH: they lease (exists) as in full mode,
        # so a Store hit's eviction rank becomes now.
        backend._probed_lookups = not envs.ATOM_STORE_INCR_LOOKUP_TOUCH
        # sid -> [seq, presence vector, stranded counted] of its last lookup,
        # and the chunk-aligned HBM floor its run was counted from.
        self._incr_presence: dict[str, list] = {}
        self._incr_floor: dict[str, int] = {}
        self._incr_records: OrderedDict[str, _Deferred] = OrderedDict()
        self._incr_by_end: dict[bytes, str] = {}
        self._incr_state: OrderedDict[bytes, str] = OrderedDict()
        self._incr_writes: dict[SaveOperationId, tuple[list, float]] = {}
        # digest -> (due, sid, owner) of a delete waiting for a write.
        self._incr_after_write: dict[bytes, tuple] = {}
        # Heap of (due, order, removal): retries are due later than removals
        # queued after them.
        self._incr_queue: list = []
        self._incr_order = 0
        self._incr_queued: dict[bytes, _Removal] = {}
        # (digests, removed, refused), appended by the removal worker.
        self._incr_done: deque = deque()
        # sid -> (seq, load operation, hbm tokens, transfer end tokens).
        self._incr_loads: dict[str, tuple] = {}
        # sid -> (seq, blocks) of each promoted piece still being put.
        self._incr_pins: dict[str, tuple] = {}
        # Without early release (the state-tier scheduler): the blocks each
        # pre-write's late save reacquired, by save, until its terminal; and
        # the one `_late_save_source` just claimed, for the build that follows.
        self._incr_claims: dict[SaveOperationId, tuple] = {}
        self._incr_claim: tuple | None = None
        # Most blocks the pre-writes pinned at once this stats interval.
        self._incr_pinned_peak = 0
        self._incr_next_check = 0.0
        self._init_waiter_leases()
        logger.info(
            "Mooncake Store offload: ATOM_STORE_MODE=incremental: no write-through; "
            "finished prefixes are put from the coldest %.1f%% of the HBM "
            "prefix-cache LRU, reused chunks are %s",
            tail_pct,
            "removed" if self._incr_removals else "kept (removals off)",
        )
        if self._block_manager is not None:
            self._incr_bind_pool(self._block_manager)
        # ATOM_STORE_COORDINATOR: the coordinator decides every write and
        # removal instead (`coordinated.CoordinatedStoreMixin`).
        self._coord_init_from_env()

    def _init_waiter_leases(self) -> None:
        """The lease keepalive of the Store hits requests hold: incremental
        mode's, and full mode's under ATOM_STORE_SHARED_LEASES."""
        # Lease keepalive of the Store hits requests hold (`_incr_keepalive`):
        # the backend's lookups record each hit; the digests they will read,
        # by holder (None: several), as of the last keepalive round.
        self._store_lookup.held_hits = OrderedDict()
        self._incr_next_keepalive = 0.0
        self._incr_keepalive_busy = False
        self._incr_keepalive_done: deque = deque()
        self._incr_held: dict[bytes, str | None] = {}
        # Chunks the keepalive holds leased at once: loads in flight, then
        # waiters by arrival while they fit (a bound on what the leases keep
        # the Store from evicting).
        self._incr_keepalive_chunks = int(envs.ATOM_STORE_INCR_KEEPALIVE_CHUNKS)
        self._incr_protected = (0, 0)
        # ATOM_STORE_CAPACITY_CHUNKS: the bound follows the measured rates
        # instead, under ATOM_STORE_LEASE_CAP_FRAC of the capacity.
        capacity = int(envs.ATOM_STORE_CAPACITY_CHUNKS)
        cap_frac = float(envs.ATOM_STORE_LEASE_CAP_FRAC)
        if cap_frac > 1:
            raise ValueError("ATOM_STORE_LEASE_CAP_FRAC must be at most 1")
        self._incr_capacity = capacity
        self._incr_lease_cap = int(capacity * cap_frac)
        self._incr_lease_chunks = self._incr_keepalive_chunks
        # Chunks loads dispatched and puts confirmed, and their samples.
        self._incr_admitted = 0
        self._incr_put = 0
        self._incr_rate_samples: deque = deque()
        # ATOM_STORE_INCR_LOAD_RETRY: the request each failed load was asked
        # again for (`_incr_retry_load`), once per request.
        self._incr_load_retry = bool(envs.ATOM_STORE_INCR_LOAD_RETRY)
        # ATOM_STORE_INCR_LEASE_FIX: off, the keepalive is first fit under the
        # fixed bound, a remembered hit is not leased again before allocation
        # and no failed load is retried (the three above are inert).
        self._incr_lease_fix = bool(envs.ATOM_STORE_INCR_LEASE_FIX)
        self._incr_keepalive_s = float(envs.ATOM_STORE_INCR_KEEPALIVE_S)
        # ATOM_STORE_SHARED_LEASES: verified renewal (a hold's lease deadline
        # moves only on every key's success; an absent chunk cuts the hold,
        # an unknown one leaves it) under one budget for every member,
        # ATOM_STORE_GLOBAL_LEASE_FRAC of the capacity, which the coordinator
        # splits (loads in flight, then queue heads in turn); head first.
        self._incr_shared = bool(envs.ATOM_STORE_SHARED_LEASES)
        # Without a coordinator each member takes its share of the budget.
        self._lease_members = max(1, int(envs.ATOM_STORE_LEASE_MEMBERS))
        self._incr_global_budget = int(
            capacity * float(envs.ATOM_STORE_GLOBAL_LEASE_FRAC)
        )
        if self._incr_shared and not capacity:
            raise ValueError(
                "ATOM_STORE_SHARED_LEASES needs ATOM_STORE_CAPACITY_CHUNKS"
            )
        fallback = str(envs.ATOM_STORE_LEASE_FALLBACK)
        if fallback not in ("existing_grants", "half"):
            raise ValueError(
                "ATOM_STORE_LEASE_FALLBACK must be existing_grants or half, "
                f"got {fallback!r}"
            )
        self._incr_fallback = fallback
        # (chunks, when) of the coordinator's last grant; the waiters the last
        # round under a live grant protected (`existing_grants`).
        self._incr_grant: tuple[int, float] | None = None
        self._incr_granted_sids: set[str] = set()
        # Holds whose last renewal covered only the head of their run.
        self._incr_partial: set[str] = set()
        self._incr_retried: dict[str, Any] = {}
        self._incr_completing = False
        # Loads a step dispatched whose keys are renewed off this thread.
        self._incr_preload: list = []
        self._incr_preload_done: deque = deque()
        self._incr_admit_leases = 0
        self._incr_admit_backoff_until = 0.0
        # Full mode's waiter revalidation (`_full_reval_blocks`): in flight
        # (sid -> seq), answered (filled off this thread), when each sid's
        # keys were last leased by one, and admissions passed over.
        self._full_reval_inflight: dict[str, Any] = {}
        self._full_reval_done: deque = deque()
        self._full_reval_leased: OrderedDict[str, tuple] = OrderedDict()
        self._full_reval_skips: dict[str, int] = {}
        self._full_reval_ahead = max(0, int(envs.ATOM_STORE_FULL_REVALIDATE_AHEAD))
        self._full_reval_max_skips = max(
            0, int(envs.ATOM_STORE_FULL_REVALIDATE_MAX_SKIPS)
        )
        self._full_reval_sync_max_ms = 0.0
        # Per stats interval: loads dispatched, renewal latencies.
        self._incr_window: Counter = Counter()
        self._incr_next_stats = time.monotonic() + _STATS_INTERVAL_S
        self.incremental_stats: Counter = Counter()

    # -- ATOM_STORE_JOURNEY_LOG (log-only) -----------------------------------
    def _journey_hbm(self, seq) -> int:
        manager = self._block_manager
        if manager is None or not hasattr(manager, "hbm_prefix_tokens"):
            return 0
        return int(manager.hbm_prefix_tokens(seq))

    def _journey_arrived(self, seq) -> None:
        if str(seq.id) not in self._journey.requests:
            self._journey.arrived(seq, self._journey_hbm(seq))

    def _journey_bind(self, manager) -> None:
        """Count each HBM block eviction (fresh or reloaded content)."""
        pool = getattr(manager, "kv", None)
        if pool is None or not hasattr(pool, "_on_evict"):
            return
        if getattr(pool, "_journey_hooked", None) is self._journey:
            return
        pool._journey_hooked = self._journey
        previous = pool._on_evict
        journey = self._journey
        if getattr(self, "_draft_window", None) is not None:
            journey.draft_rows_missing = lambda block_id: manager.draft_rows_missing(
                int(block_id)
            )

        def on_evict(block_hash, previous=previous):
            if previous is not None:
                previous(block_hash)
            journey.block_evicted(block_hash)

        pool._on_evict = on_evict

    def _journey_load_done(self, req_id, ok: bool) -> None:
        sid = str(req_id.req_id if isinstance(req_id, LoadOperationId) else req_id)
        self._journey.load_done(sid, ok)

    def _journey_finished(self, seq) -> None:
        kv = getattr(self._block_manager, "kv", None)
        size = int(getattr(self, "virtual_block_size", 0) or 0)
        self._journey.finished(
            seq,
            int(self.chunk_size),
            size if kv is not None else 0,
            (lambda block_id: kv.block(int(block_id)).hash) if kv is not None else None,
        )

    # -- hooks ---------------------------------------------------------------
    def _save_held(self, seq) -> bool:
        return (
            self._incremental
            and self._incr_sw.hold_saves
            and not getattr(seq, "_incr_finished", False)
            and self._reacquires_late_source()
        )

    def build_connector_meta(self):
        if self._journey is not None:
            self._journey.tick(time.monotonic(), self._store_lookup.probe_digests_async)
        if not self._incremental:
            if self._waiter_leases:
                self._full_lease_tick(time.monotonic())
                self._incr_admit_leases = 0
            return super().build_connector_meta()
        if self._do_save:
            self._incr_tick(time.monotonic())
        meta = super().build_connector_meta()
        if self._coord and self._coord_stage_first:
            ops = self._coord_take_ring_ops()
            if ops:
                meta.ring_ops = ops
        self._incr_flush_preload()
        self._incr_admit_leases = 0
        return meta

    def bind_block_manager(self, block_manager) -> None:
        super().bind_block_manager(block_manager)
        if self._journey is not None:
            self._journey_bind(block_manager)
        if self._incremental:
            self._incr_bind_pool(block_manager)
        if self._coord:
            self._coord_bind(block_manager)

    @staticmethod
    def _incr_bind_pool(block_manager) -> None:
        """Every offload lease here reads cold content: a write-back from the
        LRU tail (its source, its pin). Released, such a block goes back to
        the cold end unless something used it meanwhile; to the hot end it
        would live a second LRU lifetime, ahead of the prefixes in use."""
        pool = getattr(block_manager, "kv", None)
        if pool is not None and hasattr(pool, "leases_release_cold"):
            pool.leases_release_cold = True

    def request_finished(self, seq) -> None:
        if self._journey is not None:
            self._journey_finished(seq)
        if self._waiter_leases and not self._incremental:
            seq._incr_finished = True
            sid = str(seq.id)
            self._full_reval_forget(sid)
            self._store_lookup.release_hit(sid)
            load = self._incr_loads.get(sid)
            if load is not None and load[0] is seq:
                del self._incr_loads[sid]
        if self._incremental:
            seq._incr_finished = True
            sid = str(seq.id)
            if self._coord:
                self._coord_add_prefix(seq)
                self._coord_unread(sid)
            self._store_lookup.release_hit(sid)
            self._store_lookup.forget_presence(sid)
            entry = self._incr_presence.get(sid)
            if entry is not None and entry[0] is seq:
                del self._incr_presence[sid]
                self._incr_floor.pop(sid, None)
            load = self._incr_loads.get(sid)
            if load is not None and load[0] is seq:
                del self._incr_loads[sid]
            if self._incr_retried.get(sid) is seq:
                del self._incr_retried[sid]
            self._incr_defer(sid, seq)
        super().request_finished(seq)

    def update_state_after_alloc(self, seq) -> None:
        if self._journey is not None:
            self._journey_arrived(seq)
            self._journey.admitted(seq, self._journey_hbm(seq))
        if not self._incremental:
            return super().update_state_after_alloc(seq)
        sid = str(seq.id)
        chunk = int(self.chunk_size)
        hbm = self._chunk_floor(int(getattr(seq, "num_cached_tokens", 0)))
        if self._coord:
            self._coord_hit(seq, hbm // chunk)
        vector = self._incr_vector(seq, sid)
        spec = self._load_specs.get(sid)
        if self._incr_sw.diag:
            self._incr_diag(seq, sid, spec)
        if vector is not None and spec is not None and self._incr_sw.floor_lookup:
            # Admission's HBM hit is final (gates and chunk lowering applied):
            # count the run again from it, and never load past a hole.
            first = min(hbm // chunk, len(vector))
            probed = int(getattr(seq, "_store_probe_floor", 0) or 0) // chunk
            if self._store_lookup.floor_probe and first < min(probed, len(vector)):
                # HBM lost part of the prefix after the lookup (or admission
                # lowered it): those chunks were not asked, so not loaded.
                self.incremental_stats["floor_below_probe"] += 1
                self.incremental_stats["floor_below_probe_chunks"] += (
                    min(probed, len(vector)) - first
                )
            end = self._run_from(vector, first) * chunk
            self._incr_count_gap(vector, end // chunk, int(seq.num_prompt_tokens))
            self._incr_floor[sid] = first * chunk
            if end < int(spec.lmcache_cached_tokens):
                self.incremental_stats["run_shortened_at_admission"] += 1
                spec.lmcache_cached_tokens = end
            if (
                spec.transfer_end_tokens is not None
                and spec.transfer_end_tokens > spec.lmcache_cached_tokens
            ):
                spec.transfer_end_tokens = spec.lmcache_cached_tokens
            self._store_lookup.hold_hit(sid, seq, int(spec.lmcache_cached_tokens))
        if spec is not None:
            self._incr_admit_lease(seq, sid, spec, hbm)
        super().update_state_after_alloc(seq)
        if not self._is_tracked(sid, seq):
            return
        if vector is not None:
            # The Store holds [0, first absent chunk) only.
            self._lower_save_floor(sid, seq, self._run_from(vector, 0) * chunk)
            reused = [
                index
                for index in range(min(hbm // chunk, len(vector)))
                if vector[index] == PRESENT
            ]
        else:
            # What the Store holds by the save floor the tracker started from.
            held = max(
                self._lmcache_hit_save_floor(spec),
                int(self._hit_save_floors.get(sid, 0)),
            )
            reused = list(range(min(hbm, held) // chunk))
        if self._draft_window is not None:
            # A chunk whose blocks lack their draft rows is not held: its
            # Store copy (and its draft objects) stays.
            table = list(seq.block_table)
            reused = [i for i in reused if not self._draft_rows_missing_in(table, i)]
        if reused and self._incr_removals:
            self._incr_remove(sid, seq, seq, reused)
            self._lower_save_floor(sid, seq, reused[0] * chunk)

    def _incr_admit_lease(self, seq, sid: str, spec, hbm: int) -> None:
        """Lease the run an admitted request will load, on this thread, when
        its hold's keys were leased `_RENEW_AGE_S` ago or earlier, and cut the
        load at the first chunk the Store no longer holds.

        A waiter past the keepalive's chunk bound holds no lease, so the
        master may evict its chunks before it is admitted; renewed only after
        the dispatch (`_incr_flush_preload`), the load's all-or-nothing get
        then fails and the whole prompt is prefilled. Leasing here, before the
        dispatch, protects what is left, and the load reads that prefix. A
        load with a state joint (hybrid) keeps its end: the image it loads
        belongs to that end. At most `_ADMIT_LEASES_PER_STEP` a step, one RPC
        per pool each, none while backing off from a slow one; the rest renew
        off this thread as before.
        """
        chunk = int(self.chunk_size)
        end = int(
            spec.lmcache_cached_tokens
            if spec.transfer_end_tokens is None
            else spec.transfer_end_tokens
        )
        start = int(self._incr_floor.get(sid, hbm))
        if end - start < chunk:
            return
        backend = self._store_lookup
        now = time.monotonic()
        for held_sid, held_seq, _hit, _at, leased_at in backend.held_snapshot():
            if held_sid == sid and held_seq is seq:
                if now - leased_at < _RENEW_AGE_S:
                    return
                break
        if (
            self._incr_admit_leases >= _ADMIT_LEASES_PER_STEP
            or now < self._incr_admit_backoff_until
        ):
            self.incremental_stats["admit_lease_deferred"] += 1
            return
        self._incr_admit_leases += 1
        started = time.perf_counter()
        run = backend.lease_run(seq, start // chunk, end // chunk)
        took = time.perf_counter() - started
        self._incr_time("admit_lease", took * 1000)
        if took > _ADMIT_LEASE_SLOW_S:
            self._incr_admit_backoff_until = now + took + _ADMIT_LEASE_BACKOFF_S
        self.incremental_stats["admit_leases"] += 1
        if run is None:
            return
        backend.mark_leased([sid], now)
        if run * chunk >= end:
            return
        joint = getattr(seq, "offload_joint", None)
        if joint is not None and (
            getattr(joint, "load_hash", -1) != -1
            or getattr(joint, "boundary_tokens", 0)
        ):
            self.incremental_stats["admit_lease_lost_joint"] += 1
            return
        self.incremental_stats["run_shortened_at_dispatch"] += 1
        spec.lmcache_cached_tokens = max(start, run * chunk)
        if spec.transfer_end_tokens is not None:
            spec.transfer_end_tokens = spec.lmcache_cached_tokens
        backend.hold_hit(sid, seq, int(spec.lmcache_cached_tokens))

    def _answer_from_tier_hit(self, seq, sid: str, hit: int) -> tuple[int, bool]:
        if not self._incremental:
            if self._waiter_leases:
                # A revalidation answered may have cut the remembered hit.
                self._full_reval_drain()
                hit = min(int(hit), self._full_known_hit(seq, sid) or int(hit))
            answer = super()._answer_from_tier_hit(seq, sid, hit)
            if self._waiter_leases:
                self._hold_answer(seq, sid)
            return answer
        vector = self._incr_vector(seq, sid)
        if vector is not None and self._incr_sw.floor_lookup:
            hit = self._incr_run_hit(seq, sid, vector, hit)
        answer = super()._answer_from_tier_hit(seq, sid, hit)
        if vector is not None:
            # The Store holds [0, first absent chunk), not [0, hit): a hole
            # this request holds in HBM is put again by its own record.
            absent = self._run_from(vector, 0) * int(self.chunk_size)
            floor = self._hit_save_floors.get(sid)
            self._hit_save_floors[sid] = absent if floor is None else min(floor, absent)
        self._hold_answer(seq, sid)
        return answer

    # -- ATOM_STORE_SHARED_LEASES in full mode: waiter hits revalidated ------
    # Full mode answers every step from its one lookup, and its load always
    # goes ahead: a hit the Store evicted while its request waited fails the
    # whole get (-704). A hit whose keys were leased `_RENEW_AGE_S` ago or
    # earlier is leased again (`lease_run`) and cut where a chunk is gone:
    # off the scheduler thread for the next ATOM_STORE_FULL_REVALIDATE_AHEAD
    # queue heads (`prefetch_lookups`), and an admission that finds its hit
    # stale is passed over (`lookup_pending`) until that answers, at most
    # ATOM_STORE_FULL_REVALIDATE_MAX_SKIPS times; then it loads what the last
    # renewal confirmed. Only when the async worker refuses does admission
    # lease on this thread (within `_ADMIT_LEASES_PER_STEP`).
    def _full_reval_on(self) -> bool:
        return self._waiter_leases and not self._incremental

    def _full_known_hit(self, seq, sid: str) -> int | None:
        """The hit full mode answers `seq` from (its pending lookup result,
        else the memo's), None if none."""
        pending = self._lookup_results.get(sid)
        if pending is not None and pending[0] is seq:
            return int(pending[1])
        memo = self._tier_hit_memo
        entry = memo.get(sid) if memo else None
        if entry is not None and entry[0]() is seq and entry[1] is not None:
            return int(entry[1])
        return None

    def _full_leased_at(self, seq, sid: str) -> float:
        leased_at = self._lookup_client.query_started(sid) or 0.0
        own = self._full_reval_leased.get(sid)
        if own is not None and own[0] is seq:
            leased_at = max(leased_at, own[1])
        for (
            held_sid,
            held_seq,
            _hit,
            _at,
            held_leased,
        ) in self._store_lookup.held_snapshot():
            if held_sid == sid and held_seq is seq:
                leased_at = max(leased_at, held_leased)
                break
        return leased_at

    def _full_reval_range(self, seq, sid: str, age_s: float):
        """(first, end) chunks of `seq`'s hit to lease again when its keys were
        leased `age_s` ago or earlier; None otherwise."""
        hit = self._full_known_hit(seq, sid)
        if not hit:
            return None
        if time.monotonic() - self._full_leased_at(seq, sid) < age_s:
            return None
        chunk = int(self.chunk_size)
        first = self._incr_hbm_floor(seq) // chunk
        end = int(hit) // chunk
        return (first, end) if end > first else None

    def _full_reval_submit(self, seq, sid: str, first: int, end: int) -> bool:
        """Lease `[first, end)` off this thread; False if refused."""
        if sid in self._full_reval_inflight:
            return True
        backend = self._store_lookup
        done = self._full_reval_done

        def run() -> None:
            at = time.monotonic()
            try:
                run_end = backend.lease_run(seq, first, end)
            except Exception:  # noqa: BLE001  # unknown: nothing moves
                run_end = None
            done.append((sid, seq, end, run_end, at))

        if backend._renewal_executor("revalidate").submit(run) is None:
            return False
        self._full_reval_inflight[sid] = seq
        self.incremental_stats["full_reval_async"] += 1
        return True

    def _full_reval_apply(self, sid: str, seq, end: int, run, at: float) -> None:
        """A revalidation answered: its keys leased at `at`, the hit cut at
        `run` if a chunk is gone; unknown (None) moves nothing."""
        self._full_reval_skips.pop(sid, None)
        if run is None:
            self.incremental_stats["full_reval_unknown"] += 1
            return
        self._full_reval_leased[sid] = (seq, at)
        self._full_reval_leased.move_to_end(sid)
        while len(self._full_reval_leased) > 4096:
            self._full_reval_leased.popitem(last=False)
        self._store_lookup.mark_leased([sid], at)
        if run < end:
            chunk = int(self.chunk_size)
            self.incremental_stats["full_hit_shortened"] += 1
            self.incremental_stats["full_hit_shortened_chunks"] += end - run
            self._full_cut_hit(seq, sid, run * chunk)
            for (
                held_sid,
                held_seq,
                held_hit,
                _at,
                _l,
            ) in self._store_lookup.held_snapshot():
                if held_sid == sid and held_seq is seq and held_hit > run * chunk:
                    self._store_lookup.hold_hit(sid, seq, run * chunk)
                    break

    def _full_reval_drain(self) -> None:
        done = self._full_reval_done
        while done:
            sid, seq, end, run, at = done.popleft()
            if self._full_reval_inflight.get(sid) is seq:
                del self._full_reval_inflight[sid]
            self._full_reval_apply(sid, seq, end, run, at)

    def prefetch_lookups(self, seqs) -> None:
        if not self._full_reval_on():
            return super().prefetch_lookups(seqs)
        seqs = list(seqs)
        super().prefetch_lookups(seqs)
        self._full_reval_drain()
        # Ahead of admission: leased again before they go stale, so an
        # admission usually finds a young lease and asks nothing.
        for seq in seqs[: self._full_reval_ahead]:
            sid = str(seq.id)
            if sid in self._full_reval_inflight:
                continue
            span = self._full_reval_range(seq, sid, _RENEW_AGE_S / 2)
            if span is not None:
                self._full_reval_submit(seq, sid, *span)

    def _full_reval_blocks(self, seq, *, count: bool) -> bool:
        """Whether admission passes `seq` over: its hit is stale and its
        revalidation has not answered, within the skip bound. With `count`
        (`lookup_pending`), a skip is counted, and an admission whose
        revalidation the async worker refuses leases on this thread."""
        sid = str(seq.id)
        self._full_reval_drain()
        span = self._full_reval_range(seq, sid, _RENEW_AGE_S)
        if span is None:
            self._full_reval_skips.pop(sid, None)
            return False
        skips = self._full_reval_skips.get(sid, 0)
        if skips >= self._full_reval_max_skips:
            if count:
                self.incremental_stats["full_reval_skip_limit"] += 1
            return False  # loads what the last renewal confirmed
        if not self._full_reval_submit(seq, sid, *span):
            if not count:
                return True  # a probe (early load): passed over, nothing asked
            return self._full_reval_sync(seq, sid, *span)
        if count:
            self._full_reval_skips[sid] = skips + 1
            self.incremental_stats["full_reval_skips"] += 1
        return True

    def _full_reval_sync(self, seq, sid: str, first: int, end: int) -> bool:
        """Lease `[first, end)` on this thread (the async worker refused);
        False: admitted now, with the hit cut where the Store lost a chunk."""
        now = time.monotonic()
        if (
            self._incr_admit_leases >= _ADMIT_LEASES_PER_STEP
            or now < self._incr_admit_backoff_until
        ):
            self.incremental_stats["full_reval_sync_deferred"] += 1
            return False
        self._incr_admit_leases += 1
        started = time.perf_counter()
        run = self._store_lookup.lease_run(seq, first, end)
        took = time.perf_counter() - started
        if took > _ADMIT_LEASE_SLOW_S:
            self._incr_admit_backoff_until = now + took + _ADMIT_LEASE_BACKOFF_S
        self.incremental_stats["full_reval_sync"] += 1
        self.incremental_stats["full_reval_sync_ms"] += int(took * 1000)
        self._full_reval_sync_max_ms = max(self._full_reval_sync_max_ms, took * 1000)
        self._full_reval_apply(sid, seq, end, run, now)
        return False

    def lookup_pending(self, seq) -> bool:
        if super().lookup_pending(seq):
            return True
        return self._full_reval_on() and self._full_reval_blocks(seq, count=True)

    def lookup_would_defer(self, seq) -> bool:
        if super().lookup_would_defer(seq):
            return True
        return self._full_reval_on() and self._full_reval_blocks(seq, count=False)

    def _full_reval_forget(self, sid: str) -> None:
        self._full_reval_skips.pop(sid, None)
        self._full_reval_leased.pop(sid, None)

    def _full_cut_hit(self, seq, sid: str, hit: int) -> None:
        """Full mode: `seq`'s remembered hit (the lookup's answer every later
        step reuses, and the memo's) is at most `hit` tokens from now on."""
        pending = self._lookup_results.get(sid)
        if pending is not None and pending[0] is seq and pending[1] > hit:
            self._lookup_results[sid] = (seq, int(hit))
        memo = self._tier_hit_memo
        entry = memo.get(sid) if memo else None
        if entry is not None and entry[0]() is seq and (entry[1] or 0) > hit:
            memo[sid] = (entry[0], int(hit), entry[2])

    def _hold_answer(self, seq, sid: str) -> None:
        """Hold the hit a load of `sid` will read, `[hbm, lmcache)`; none
        when no load follows."""
        spec = self._load_specs.get(sid)
        if spec is not None:
            # Remembered hits too: their lookup's lease may be long gone.
            self._store_lookup.hold_hit(
                sid,
                seq,
                int(spec.lmcache_cached_tokens),
                leased_at=self._lookup_client.query_started(sid),
            )
        else:
            self._store_lookup.release_hit(sid)  # nothing to load

    def _fresh_tier_lookup(self, seq, sid: str):
        hit = super()._fresh_tier_lookup(seq, sid)
        if self._incremental:
            vector = self._store_lookup.presence(sid)
            if vector is not None:
                self._incr_presence[sid] = [seq, vector, False]
                if self._coord and self._coord_miss_attrib:
                    # Where the run the load would read, from the HBM floor,
                    # stops short of the prompt's last full chunk.
                    chunk = int(self.chunk_size)
                    first = min(self._incr_hbm_floor(seq) // chunk, len(vector))
                    end = self._run_from(vector, first)
                    self._coord_miss("lookup", seq, end, len(vector) - end)
        return hit

    def _incr_vector(self, seq, sid: str) -> bytes | None:
        entry = self._incr_presence.get(sid)
        return entry[1] if entry is not None and entry[0] is seq else None

    def _incr_count_gap(self, vector: bytes, end: int, prompt: int) -> None:
        """INTERIM no-hole policy (TEMPORARY; strict closure needs Store-side
        parent retention): a load stops at the first chunk the Store lacks
        (`_run_from`) and the rest of the prompt is recomputed, even where the
        Store still holds chunks past the gap. Counted at admission: the
        truncations, the stranded suffix chunks (present past the gap) and
        the tokens recomputed up to the end of the last of them."""
        if end >= len(vector) or vector[end] == PRESENT:
            return
        last = max(
            (i for i in range(end + 1, len(vector)) if vector[i] == PRESENT),
            default=-1,
        )
        if last < 0:
            return
        stats = self.incremental_stats
        stats["gap_truncations"] += 1
        stats["gap_stranded_chunks"] += sum(
            1 for code in vector[end + 1 :] if code == PRESENT
        )
        chunk = int(self.chunk_size)
        stats["gap_recomputed_tokens"] += min(prompt, (last + 1) * chunk) - end * chunk

    @staticmethod
    def _run_from(vector: bytes, first: int) -> int:
        """The chunk at which the run of present chunks from `first` ends:
        the first gap (INTERIM no-hole policy, TEMPORARY: `_incr_count_gap`)."""
        index = max(0, int(first))
        while index < len(vector) and vector[index] == PRESENT:
            index += 1
        return index

    def _incr_diag(self, seq, sid: str, spec) -> None:
        """One [STORE-DIAG] line per admission (ATOM_STORE_INCR_DIAG): the HBM
        hit, the walk of indexed blocks it came from (a hit shorter than the
        walk stopped at a state image or a gate, not at a missing block), the
        Store hit, and where the walk broke: that block's hash, and when and
        how the pool evicted it (its last release a cold one, or an ordinary
        LRU eviction), if it did."""
        manager = self._block_manager
        if manager is None:
            return
        hbs = int(manager.hash_block_size)
        walk = manager._walk_prefix(seq)
        walked = len(walk.hashes)
        kv = manager.kv
        reason, age = "-", -1.0
        if walked * hbs < int(seq.num_prompt_tokens) - hbs:
            parent = walk.hashes[-1] if walked else seq.cache_seed
            missing = manager.compute_hash(
                manager._hash_block_tokens(seq, walked), parent
            )
            journal = getattr(kv, "evict_journal", None)
            seen = journal.get(missing) if journal is not None else None
            if seen is not None:
                reason, age = seen[1], time.monotonic() - seen[0]
            else:
                reason = "never_indexed"
        logger.info(
            "[STORE-DIAG] seq=%s prompt=%d hbm_hit=%d walk=%d store_hit=%d "
            "load_from=%d break_block=%d break_by=%s break_age_s=%.1f %s",
            sid,
            int(seq.num_prompt_tokens),
            int(getattr(seq, "num_cached_tokens", 0) or 0),
            walked * hbs,
            int(spec.lmcache_cached_tokens) if spec is not None else 0,
            int(spec.hbm_cached_tokens) if spec is not None else -1,
            walked,
            reason,
            age,
            self._incr_sw.describe(),
        )

    def _incr_hbm_floor(self, seq) -> int:
        """`seq`'s HBM prefix, chunk-floored, before admission: the admission
        walk (`BlockManager.hbm_prefix_tokens`), or what it already holds."""
        hbm = int(getattr(seq, "num_cached_tokens", 0) or 0)
        manager = self._block_manager
        if manager is not None and hasattr(manager, "hbm_prefix_tokens"):
            hbm = max(hbm, int(manager.hbm_prefix_tokens(seq)))
        return self._chunk_floor(hbm)

    def _incr_run_hit(self, seq, sid: str, vector: bytes, hit: int) -> int:
        """The tier hit counted from the HBM floor: the end of the run of
        chunks the Store holds from the floor's chunk (every rank, and the
        draft objects in the draft read window), 0 when it holds nothing
        there. Chunks below the floor come from HBM, held or not in the Store.
        The run is leased now (it was probed without a lease).

        A remembered hit (asked again by a later step; the first answer is
        the probe's own) whose keys were leased `_RENEW_AGE_S` ago or earlier
        (a waiter the keepalive leaves out, or leases only the head of) is
        leased again here, on this thread, and cut where the Store lost a
        chunk meanwhile (`run_shortened_at_match`): admission then allocates,
        and joins any hybrid state, against the run still there, so the load
        reads that prefix rather than failing whole. Within the step's
        `_ADMIT_LEASES_PER_STEP`; past it, `_incr_admit_lease` after the
        allocation, as before."""
        chunk = int(self.chunk_size)
        first = min(self._incr_hbm_floor(seq) // chunk, len(vector))
        end = self._run_from(vector, first)
        self._incr_floor[sid] = first * chunk
        entry = self._incr_presence[sid]
        remembered = entry[2]
        if not remembered:
            entry[2] = True
            stranded = sum(1 for code in vector[end:] if code == PRESENT)
            if stranded:
                self.incremental_stats["lookup_stranded_chunks"] += stranded
        if end <= first:
            return 0
        run = (
            self._incr_lease_stale(sid, seq, first, end)
            if remembered and self._incr_lease_fix
            else None
        )
        if run is not None and run < end:
            # Remembered: later steps count the run from the vector.
            entry[1] = bytes(vector[:run]) + bytes([ABSENT]) + bytes(vector[run + 1 :])
            self.incremental_stats["run_shortened_at_match"] += 1
            end = run
            if end <= first:
                return 0
        if run is None:
            self._incr_lease_run(sid, seq, first * chunk, end * chunk)
        if self._coord:
            self._coord_read(sid, seq, first * chunk, end * chunk)
        return end * chunk

    def _incr_lease_stale(self, sid: str, seq, first: int, end: int) -> int | None:
        """Lease chunks ``[first, end)`` of the hold `sid` keeps for `seq` now,
        when its keys were leased `_RENEW_AGE_S` ago or earlier, and return
        where the run the Store still holds ends. None: no such hold, a young
        one, past the step's leases, or no pool answered."""
        now = time.monotonic()
        backend = self._store_lookup
        for held_sid, held_seq, _hit, _at, leased_at in backend.held_snapshot():
            if held_sid == sid and held_seq is seq:
                if now - leased_at < _RENEW_AGE_S:
                    return None
                break
        else:
            return None
        if (
            self._incr_admit_leases >= _ADMIT_LEASES_PER_STEP
            or now < self._incr_admit_backoff_until
        ):
            return None
        self._incr_admit_leases += 1
        started = time.perf_counter()
        run = backend.lease_run(seq, first, end)
        took = time.perf_counter() - started
        self._incr_time("admit_lease", took * 1000)
        if took > _ADMIT_LEASE_SLOW_S:
            self._incr_admit_backoff_until = now + took + _ADMIT_LEASE_BACKOFF_S
        self.incremental_stats["match_leases"] += 1
        if run is not None:
            backend.mark_leased([sid], now)
        return run

    def _incr_lease_run(self, sid: str, seq, start: int, end: int) -> None:
        """Lease ``[start, end)`` with the step's pre-load batch, unless the
        hold's keys were leased `_RENEW_AGE_S` ago or later."""
        for (
            held_sid,
            held_seq,
            _hit,
            _at,
            leased_at,
        ) in self._store_lookup.held_snapshot():
            if held_sid == sid and held_seq is seq:
                if time.monotonic() - leased_at < _RENEW_AGE_S:
                    return
                break
        self._incr_preload.append((sid, (seq, start, end)))
        self.incremental_stats["run_leases"] += 1

    def _clear_pending_load(self, sid: str) -> None:
        super()._clear_pending_load(sid)
        if self._waiter_leases and sid not in self._active_load_operations:
            self._store_lookup.release_hit(sid)
            if self._coord:
                self._coord_unread(sid)

    def detach_lookup(self, seq, num_hbm_tokens: int) -> bool:
        detached = super().detach_lookup(seq, num_hbm_tokens)
        if detached and self._waiter_leases:
            self._store_lookup.release_hit(str(seq.id))  # it loads nothing
            if self._coord:
                self._coord_unread(str(seq.id))
        return detached

    def cancel_preadmission(self, seq) -> None:
        if self._incremental:
            self._incr_withdraw(str(seq.id), seq)
        super().cancel_preadmission(seq)

    def _build_load_request(self, seq, load_spec, load_operation, transfer_end):
        request = super()._build_load_request(
            seq, load_spec, load_operation, transfer_end
        )
        if self._journey is not None:
            self._journey.load_planned(
                seq, int(load_spec.hbm_cached_tokens), int(transfer_end)
            )
        if self._waiter_leases:
            self.incremental_stats["loads_dispatched"] += 1
            self._incr_window["loads_dispatched"] += 1
            chunk = int(self.chunk_size)
            self._incr_admitted += max(
                0,
                int(transfer_end) // chunk - int(load_spec.hbm_cached_tokens) // chunk,
            )
            self._incr_loads[str(seq.id)] = (
                seq,
                load_operation,
                int(load_spec.hbm_cached_tokens),
                int(transfer_end),
            )
        return request

    def load_finished(self, req_id) -> bool:
        if self._journey is not None:
            self._journey_load_done(req_id, True)
        if not self._incremental:
            finished = super().load_finished(req_id)
            if finished and self._waiter_leases:
                sid = str(
                    req_id.req_id if isinstance(req_id, LoadOperationId) else req_id
                )
                self._incr_loads.pop(sid, None)
                self._store_lookup.release_hit(sid)  # read: no lease to keep
            return finished
        sid = str(req_id.req_id if isinstance(req_id, LoadOperationId) else req_id)
        load = self._incr_loads.get(sid)
        finished = super().load_finished(req_id)
        if finished:
            self._store_lookup.release_hit(sid)  # read: no lease to keep
            if self._coord:
                self._coord_unread(sid)
        if not finished or load is None:
            return finished
        seq, operation, hbm, end = load
        if isinstance(req_id, LoadOperationId) and req_id != operation:
            return finished
        del self._incr_loads[sid]
        chunk = int(self.chunk_size)
        start = hbm // chunk
        if start < end // chunk and self._incr_removals:
            self._incr_remove(sid, None, seq, range(start, end // chunk))
            self._lower_save_floor(sid, seq, start * chunk)
        return finished

    def load_failed(self, req_id) -> bool:
        if self._journey is not None:
            self._journey_load_done(req_id, False)
        if self._waiter_leases and not self._incremental:
            sid = str(req_id.req_id if isinstance(req_id, LoadOperationId) else req_id)
            load = self._incr_loads.get(sid)
            if load is not None and (
                not isinstance(req_id, LoadOperationId) or load[1] == req_id
            ):
                del self._incr_loads[sid]
        if self._incremental:
            sid = str(req_id.req_id if isinstance(req_id, LoadOperationId) else req_id)
            load = self._incr_loads.get(sid)
            if load is not None and (
                not isinstance(req_id, LoadOperationId) or load[1] == req_id
            ):
                del self._incr_loads[sid]
                if self._coord:
                    chunk = int(self.chunk_size)
                    self._coord_load_failed(load[0], load[2] // chunk, load[3] // chunk)
                    self._coord_miss(
                        "load_fail",
                        load[0],
                        load[2] // chunk,
                        load[3] // chunk - load[2] // chunk,
                    )
                if self._incr_retry_load(sid, req_id, load):
                    return False  # not failed: loads again
        return super().load_failed(req_id)

    def process_completions(self, output):
        # Only the engine's completions may be retried: a caller that reports
        # the request's load as ended whatever `load_failed` answers (the
        # vLLM plugin) must see the failure.
        self._incr_completing = True
        try:
            return super().process_completions(output)
        finally:
            self._incr_completing = False

    def _incr_retry_load(self, sid: str, req_id, load) -> bool:
        """Instead of the failure, load once more the run the Store still
        holds (``ATOM_STORE_INCR_LOAD_RETRY``).

        A load's get is all-or-nothing: one chunk the Store evicted between
        admission and the get (``OBJECT_NOT_FOUND``) fails it, and the
        request then prefills its whole prompt from the HBM floor. Here the
        run is leased again and, when what is left still makes a load, that
        load is dispatched into the same blocks with the next step, the
        request parked as it was (`load_retries`, `load_retry_chunks`). Once
        per request: a second failure, a run too short, or a load with a
        hybrid state joint (its state image belongs to the end it was
        admitted with: `load_retry_skipped_joint`) fails as before.
        """
        seq, operation, hbm, end = load
        if not (
            self._incr_lease_fix and self._incr_load_retry and self._incr_completing
        ):
            return False
        if (
            self._incr_retried.get(sid) is seq
            or self._load_lifecycles.get(sid) is not seq
            or getattr(seq, "_incr_finished", False)
            or getattr(seq, "_awaiting_aborted_load_cleanup", False)
        ):
            return False  # spent, or ended: its terminal is awaited
        active = self._active_load_operations.get(sid)
        if active is None or active[0] is not seq or active[1] != operation:
            return False
        joint = getattr(seq, "offload_joint", None)
        if joint is not None and (
            getattr(joint, "load_hash", -1) != -1
            or getattr(joint, "boundary_tokens", 0)
        ):
            self.incremental_stats["load_retry_skipped_joint"] += 1
            return False
        chunk = int(self.chunk_size)
        self._incr_retried[sid] = seq
        run = self._store_lookup.lease_run(seq, hbm // chunk, end // chunk)
        if run is None:
            return False
        claimed = int(getattr(seq, "offload_loaded_tokens", end) or end)
        spec = LoadSpec(
            hbm_cached_tokens=hbm,
            lmcache_cached_tokens=min(run * chunk, claimed),
            can_load=True,
        )
        if run * chunk > spec.lmcache_cached_tokens:
            spec.transfer_end_tokens = run * chunk
        if not self._decide_load_after_alloc(seq, spec)[0]:
            self.incremental_stats["load_retry_too_short"] += 1
            return False
        # `load_failed`'s bookkeeping, short of spending the request's attempt.
        self._active_load_operations.pop(sid, None)
        self._finish_load_statistics(operation, succeeded=False)
        self._reopen_saves(sid)
        self._load_specs[sid] = spec
        self._reqs_need_recv[sid] = seq
        self._store_lookup.hold_hit(sid, seq, int(spec.lmcache_cached_tokens))
        self._store_lookup.mark_leased([sid], time.monotonic())
        if self._coord:
            self._coord_read(sid, seq, hbm, run * chunk)
        self.incremental_stats["load_retries"] += 1
        self.incremental_stats["load_retry_chunks"] += run - hbm // chunk
        self._incr_window["load_retries"] += 1
        return True

    def _build_save_request(
        self, seq, saved, aligned, operation, block_ids, is_last_prefill
    ):
        # Taken before the build: if it raises or refuses, the base frees them.
        claim = None
        if self._incremental:
            claim, self._incr_claim = self._incr_claim, None
        request = super()._build_save_request(
            seq, saved, aligned, operation, block_ids, is_last_prefill
        )
        if self._incremental and request is not None:
            if claim is not None and claim[0] is seq and claim[1]:
                self._incr_claims[operation] = claim
            chunk = int(self.chunk_size)
            hashes = prompt_chunk_hashes(seq, chunk)
            digests = [
                chunk_digest(hashes, index)
                for index in range(saved // chunk, aligned // chunk)
            ]
            for digest in digests:
                self._incr_set(digest, WRITING)
            self._incr_writes[operation] = (digests, time.monotonic())
        return request

    def _store_finished(self, operation, *, succeeded: bool) -> None:
        super()._store_finished(operation, succeeded=succeeded)
        if self._incremental:
            self._incr_write_done(operation, succeeded)
            self._incr_settle_claim(operation)

    def save_finished(self, req_id) -> None:
        """The save terminal without early block release (`finished_saving`)."""
        if not self._incremental:
            return super().save_finished(req_id)
        sid = str(req_id.req_id if isinstance(req_id, SaveOperationId) else req_id)
        operation = (
            req_id
            if isinstance(req_id, SaveOperationId)
            else self._save_inflight.get(sid)
        )
        super().save_finished(req_id)
        if operation is not None and self._incr_claims.get(operation) is not None:
            # This terminal does not say whether the put succeeded: the chunks
            # become unknown, not STORED (a later put of a held key moves
            # nothing); the coordinator checks the Store itself. A staged save
            # says it on the store channel (`connector_completion`), before or
            # after this.
            if not self._staged_verdicts:
                self._incr_write_done(operation, None)
            self._incr_settle_claim(operation)

    def connector_completion(self, completion):
        channel = completion.channel
        if channel == KV_STORE_RING_PUT_CHANNEL:
            # X1 v2: a staging ring's put of parked chunks (`_coord_ring_ops`).
            if self._coord:
                self._coord_ring_put_done(completion.operation_id, completion.succeeded)
            return None
        if channel == DENSE_PAGE_STORE_CHANNEL and not self._early_release:
            # A staged save's verdict without early release; the save's own
            # terminal is `finished_saving` (`save_finished`).
            if self._incremental and completion.operation_id in self._incr_writes:
                self._incr_write_done(completion.operation_id, completion.succeeded)
            return None
        return super().connector_completion(completion)

    def abandon_save(self, req_id) -> None:
        sid = str(req_id.req_id if isinstance(req_id, SaveOperationId) else req_id)
        operation = self._save_inflight.get(sid)
        super().abandon_save(req_id)
        if self._incremental and operation is not None:
            self._incr_write_done(operation, False)
            self._incr_settle_claim(operation)

    def _incr_reclaim_claim(self, operation) -> None:
        """A pre-write that never reported within the abandon window: its
        workers stopped reading at their source read deadline, so its blocks
        and its in-flight slot go back, as `reclaim_stale_leases` does."""
        claim = self._incr_claims.get(operation)
        if claim is None:
            return
        sid = str(operation.req_id)
        if self._save_inflight.get(sid) == operation:
            del self._save_inflight[sid]
            self._cancel_save_statistics(operation)
        entry = self._save_tracker.get(sid)
        if entry is not None and entry[0] is claim[0]:
            del self._save_tracker[sid]
            self._forget_save_retries(sid, claim[0])
        self.incremental_stats["claims_reclaimed"] += 1
        self._incr_settle_claim(operation)

    def _incr_settle_claim(self, operation) -> None:
        """Give back the blocks a pre-write reacquired, once its save is no
        longer in flight (no early release: nothing else ever frees them)."""
        claim = self._incr_claims.get(operation)
        if claim is None:
            return
        if self._save_inflight.get(str(operation.req_id)) == operation:
            return  # still in flight (a failure that waits for quiescence)
        del self._incr_claims[operation]
        self._pending_source_safe_releases.append(frozenset(claim[1]))
        self.incremental_stats["claims_released"] += 1

    # -- deferred records ----------------------------------------------------
    def _incr_defer(self, sid: str, seq) -> None:
        """Turn a finished request's unsaved prefix into a deferred record."""
        entry = self._save_tracker.get(sid)
        if (
            entry is None
            or entry[0] is not seq
            or sid in self._save_inflight
            or sid in self._save_retry_blocked
            or not self._reacquires_late_source()
        ):
            return
        del self._save_tracker[sid]
        if self._coord:
            return  # the coordinator grants every write
        saved = int(entry[1])
        computed = min(int(seq.num_cached_tokens), int(seq.num_prompt_tokens))
        frontier = self._chunk_floor(computed)
        if frontier <= saved:
            return
        # Frozen before the block manager zeroes it: the late save's frontier.
        seq._offload_finished_cached_tokens = computed
        chunk = int(self.chunk_size)
        hashes = prompt_chunk_hashes(seq, chunk)
        chunks = frontier // chunk
        for index in range(chunks):
            older = self._incr_by_end.get(chunk_digest(hashes, index))
            if older is not None and older != sid:
                self._incr_drop(older)
                self.incremental_stats["superseded"] += 1
        self._incr_drop(sid)
        record = _Deferred(
            seq=seq,
            saved=saved,
            frontier=frontier,
            samples=self._incr_samples(seq, saved // chunk, chunks),
            end_digest=chunk_digest(hashes, chunks - 1),
        )
        self._incr_records[sid] = record
        self._incr_by_end[record.end_digest] = sid
        self.incremental_stats["deferred"] += 1

    def _incr_samples(self, seq, first: int, last: int) -> list:
        """(block id, hash) of the last block of each chunk ``[first, last)``."""
        kv = self._block_manager.kv
        if not hasattr(kv, "coldest_cached_ids"):
            return []
        per_block = int(self.virtual_block_size)
        chunk = int(self.chunk_size)
        table = list(seq.block_table)
        samples = []
        for index in range(first, last):
            position = ((index + 1) * chunk) // per_block - 1
            if 0 <= position < len(table):
                block_id = int(table[position])
                samples.append((block_id, kv.block(block_id).hash))
        return samples

    def _incr_drop(self, sid: str) -> None:
        record = self._incr_records.pop(sid, None)
        if record is not None and self._incr_by_end.get(record.end_digest) == sid:
            del self._incr_by_end[record.end_digest]

    def _incr_ready(self, record: _Deferred, tail) -> bool:
        if tail is None or not record.samples:
            return True
        kv = self._block_manager.kv
        return any(
            kv.block(block_id).hash != block_hash or block_id in tail
            for block_id, block_hash in record.samples
        )

    def _incr_promote(self, sid: str, record: _Deferred, budget: int) -> int:
        """Put the record's next piece back into the save tracker as a finished
        request; returns the blocks its late save will pin.

        A piece is at most ``budget`` blocks (at least one chunk): the late save
        claims every block of its range until the workers pack it, so a record
        larger than that goes out piece by piece, the next once the previous
        left the tracker. The record stays until its last piece is promoted.
        """
        seq = record.seq
        chunk = int(self.chunk_size)
        per_block = int(self.virtual_block_size)
        entry = self._save_tracker.get(sid)
        if entry is not None:
            if entry[0] is not seq:  # the request id was reused
                self._incr_drop(sid)
                self.incremental_stats["prewrite_dropped"] += 1
            return 0  # its previous piece is still being put
        hashes = prompt_chunk_hashes(seq, chunk)
        state = self._incr_state
        start, end = record.saved // chunk, record.frontier // chunk
        digests = [chunk_digest(hashes, index) for index in range(start, end)]
        if any(
            state.get(digest) == DELETING and digest not in self._incr_queued
            for digest in digests
        ):
            return 0  # a removal is in flight: put after it, next scan
        for digest in digests:
            if digest in self._incr_queued:
                # Still in the Store: keep it rather than remove and re-put.
                del self._incr_queued[digest]
                self._incr_set(digest, STORED)
                self.incremental_stats["removals_withdrawn"] += 1
        while start < end and state.get(chunk_digest(hashes, start)) in (
            WRITING,
            STORED,
        ):
            start += 1
        if start >= end:
            self._incr_drop(sid)
            self.incremental_stats["prewrite_skipped"] += 1
            return 0
        piece_chunks = max(1, (budget * per_block) // chunk)
        stop = min(end, start + piece_chunks)
        if stop < end:
            record.saved = stop * chunk
        else:
            self._incr_drop(sid)
        seq._offload_finished = True
        seq._offload_released = True
        # The late save's frontier: this piece's end.
        seq._offload_finished_cached_tokens = stop * chunk
        seq._put_path = "deferred"
        self._save_tracker[sid] = [seq, start * chunk]
        blocks = -(-((stop - start) * chunk) // per_block)
        self._incr_pins[sid] = (seq, blocks)
        self.incremental_stats["prewrites"] += 1
        return blocks

    def _incr_pinned_blocks(self) -> int:
        """Blocks the promoted pieces pin: an estimate until the late save
        claims them, then what its lease still holds."""
        pinned = 0
        claimed: dict[int, int] = {}
        for owner, blocks in self._incr_claims.values():
            claimed[id(owner)] = claimed.get(id(owner), 0) + len(blocks)
        for sid, (seq, estimate) in list(self._incr_pins.items()):
            lease = self._save_lease_blocks.get(id(seq))
            held = len(lease) if lease else claimed.get(id(seq), 0)
            entry = self._save_tracker.get(sid)
            tracked = entry is not None and entry[0] is seq
            if held:
                pinned += held
            elif tracked and sid not in self._save_inflight:
                pinned += estimate  # promoted, not emitted yet
            elif not tracked:
                del self._incr_pins[sid]
        if self._coord:
            pinned += self._coord_pinned_blocks()  # cold chunks, until written
        return pinned

    def _incr_pin_cap(self) -> int:
        kv = self._block_manager.kv
        return max(
            int(self.chunk_size) // int(self.virtual_block_size),
            math.ceil(
                int(kv.num_usable_blocks)
                * getattr(self, "_incr_pin_fraction", _PIN_FRACTION)
            ),
        )

    def _late_save_source(self, seq, saved, aligned):
        source = super()._late_save_source(seq, saved, aligned)
        if self._incremental and source is not None and not self._early_release:
            # Without early release the base leases nothing: the reacquired
            # blocks are this save's until its terminal (`_incr_settle_claim`).
            self._incr_claim = (seq, source[2])
        if self._incremental and (source is None or source[0] < aligned):
            # Truncated: past the evicted block the Store would hold chunks no
            # lookup reaches, so the rest of the record goes too.
            sid = str(seq.id)
            record = self._incr_records.get(sid)
            if record is not None and record.seq is seq:
                self._incr_drop(sid)
                self.incremental_stats["prewrite_truncated_dropped"] += 1
            if self._coord:
                # A granted run cut short: its chunks past the cut get no
                # terminal from this save, so they are failed writes now --
                # asked for again (a pin kept), not WRITING until the
                # coordinator's deadline with their pins held all along.
                written = int(source[0]) if source is not None else int(saved)
                self._coord_write_cut(seq, written, int(aligned))
        return source

    # -- removals ------------------------------------------------------------
    def _incr_set(self, digest: bytes, value: str) -> None:
        state = self._incr_state
        state[digest] = value
        state.move_to_end(digest)
        while len(state) > _STATE_CAP:
            state.popitem(last=False)

    def _incr_remove(self, sid: str, owner, seq, indices) -> None:
        """Queue the removal of `seq`'s chunks `indices`."""
        if not self._incr_removals:
            return
        hashes = prompt_chunk_hashes(seq, int(self.chunk_size))
        due = time.monotonic() + _REMOVE_DELAY_S
        batch = []
        for index in indices:
            digest = chunk_digest(hashes, index)
            current = self._incr_state.get(digest)
            if current == WRITING:
                if digest not in self._incr_after_write:
                    self.incremental_stats["removals_after_write"] += 1
                self._incr_after_write[digest] = (due, sid, owner)
            elif self._incr_held_by_other(digest, sid):
                self.incremental_stats["removals_held"] += 1
            elif current != DELETING:
                self._incr_set(digest, DELETING)
                batch.append(digest)
        if batch:
            self._incr_push(_Removal(due=due, sid=sid, owner=owner, digests=batch))

    def _incr_held_by_other(self, digest: bytes, sid: str) -> bool:
        """Whether a request other than `sid` is about to read `digest` from
        the Store (a held hit or a load in flight, as of the last keepalive):
        never removed by this server; that reader removes it after its load."""
        holder = self._incr_held.get(digest, sid)
        return holder != sid

    def _incr_withdraw(self, sid: str, owner) -> None:
        """Withdraw the removals an admission taken back asked for."""
        for _due, _order, removal in self._incr_queue:
            if removal.sid != sid or removal.owner is not owner:
                continue
            for digest in removal.digests:
                if self._incr_queued.get(digest) is removal:
                    del self._incr_queued[digest]
                    self._incr_state.pop(digest, None)
        for digest, (_due, waiting_sid, waiting_owner) in list(
            self._incr_after_write.items()
        ):
            if waiting_sid == sid and waiting_owner is owner:
                del self._incr_after_write[digest]

    def _incr_write_done(self, operation, succeeded: bool | None) -> None:
        write = self._incr_writes.pop(operation, None)
        if write is None:
            return
        if self._coord:
            self._coord_write_done(write[0], succeeded)
        if succeeded:
            self._incr_put += len(write[0])
        now = time.monotonic()
        waiting: dict = {}
        for digest in write[0]:
            if self._incr_state.get(digest) == WRITING:
                if succeeded:
                    self._incr_set(digest, STORED)
                else:
                    self._incr_state.pop(digest, None)
            after = self._incr_after_write.pop(digest, None)
            if after is not None:
                due, sid, owner = after
                waiting.setdefault((sid, id(owner)), (max(due, now), sid, owner, []))[
                    3
                ].append(digest)
        for due, sid, owner, digests in waiting.values():
            batch = [d for d in digests if self._incr_state.get(d) != DELETING]
            for digest in batch:
                self._incr_set(digest, DELETING)
            if batch:
                self._incr_push(_Removal(due=due, sid=sid, owner=owner, digests=batch))

    def _incr_push(self, removal: _Removal) -> None:
        self._incr_order += 1
        heapq.heappush(self._incr_queue, (removal.due, self._incr_order, removal))
        for digest in removal.digests:
            self._incr_queued[digest] = removal

    def _incr_removed(self, removal: _Removal, removed, refused, outcomes) -> None:
        """The removal worker's report; only appends, the scheduler drains."""
        self._incr_done.append((removal, removed, refused, outcomes))

    def _incr_issue(self, now: float) -> None:
        queue = self._incr_queue
        while queue and queue[0][0] <= now:
            removal = heapq.heappop(queue)[2]
            digests = [
                d for d in removal.digests if self._incr_queued.get(d) is removal
            ]
            for digest in digests:
                del self._incr_queued[digest]
            kept = [d for d in digests if self._incr_held_by_other(d, removal.sid)]
            if kept:
                self.incremental_stats["removals_held"] += len(kept)
                for digest in kept:
                    self._incr_state.pop(digest, None)
                digests = [d for d in digests if d not in kept]
            if not digests:
                continue
            removal.digests = digests
            if self._store_lookup.remove_chunk_objects(
                digests, functools.partial(self._incr_removed, removal)
            ):
                self.incremental_stats["removals_issued"] += 1
            else:
                self.incremental_stats["removals_skipped"] += 1
                for digest in digests:
                    if self._incr_state.get(digest) == DELETING:
                        self._incr_state.pop(digest)

    def _incr_drain(self, now: float) -> None:
        """Settle the worker's reports; retry the chunks a lease or a transient
        failure kept, with backoff, while the chunk is still ours to delete."""
        done = self._incr_done
        stats = self.incremental_stats
        while done:
            removal, removed, refused, outcomes = done.popleft()
            stats["objects_removed"] += removed
            stats["objects_refused"] += refused
            again = []
            for digest in removal.digests:
                if (
                    self._incr_state.get(digest) != DELETING
                    or digest in self._incr_queued
                ):
                    continue  # rewritten, re-promoted or withdrawn meanwhile
                outcome = outcomes.get(digest, "failed")
                if outcome == "retry" and removal.attempt < _RETRY_LIMIT:
                    again.append(digest)
                    continue
                self._incr_state.pop(digest)
                if outcome in ("retry", "failed"):
                    stats["removals_gave_up"] += 1
                elif removal.attempt:
                    stats[
                        "removals_retry_ok" if outcome == "removed" else "removals_gone"
                    ] += 1
            if again:
                stats["removals_retried"] += len(again)
                delay = min(_RETRY_MAX_S, _RETRY_BASE_S * 2**removal.attempt)
                self._incr_push(
                    _Removal(
                        due=now + delay,
                        sid=removal.sid,
                        owner=removal.owner,
                        digests=again,
                        attempt=removal.attempt + 1,
                    )
                )

    # -- the step ------------------------------------------------------------
    def _incr_keepalive(self, now: float) -> None:
        """Every `_KEEPALIVE_S`, renew the read leases of the chunks held Store
        hits will load, off this thread (`_StoreLookup.keepalive_async`).

        The lease a lookup grants (10 s by master default) is shorter than a
        request may wait for KV blocks; without this an unforced removal --
        this server's or another's -- succeeds meanwhile and the load's get
        finds nothing. Bounded, since every key is a master lookup:
        - only holds whose keys were leased `_RENEW_AGE_S` or more ago (a
          fresh lookup's own lease covers the rest);
        - loads in flight always, they read now; then the waiters in
          admission order, earliest arrival first, while the chunk budget
          (`_incr_lease_budget`) lasts: leased, the Store cannot evict them,
          so the budget keeps the leases from filling it. The waiter the
          budget ends in has the head of its run leased, which admission
          loads (`_incr_run_hit` cuts the hit where the Store lost its tail);
          the ones behind it nothing. ``keepalive_skipped_far`` counts the
          waiters not wholly leased and ``keepalive_unprotected_chunks``
          their chunks left out: the Store may evict or another server
          remove them meanwhile;
        - only ``[hbm, hit)`` of a waiter, ``[hbm, transfer_end)`` of a load.
        Holds end when the load reports, the request finishes or no load
        follows (`_clear_pending_load`), and after `_HOLD_MAX_S`.
        The same holds (near and loading) are what this server never removes.
        """
        while self._incr_keepalive_done:
            rpcs, keys, ms, *verified = self._incr_keepalive_done.popleft()
            self._incr_keepalive_busy = False
            self.incremental_stats["lookup_keepalive_rpcs"] += rpcs
            self.incremental_stats["lookup_keepalive_keys"] += keys
            self._incr_time("keepalive", ms)
            if verified:
                self._incr_renewed(*verified)
        if now < self._incr_next_keepalive:
            return
        self._incr_next_keepalive = now + self._incr_keepalive_s
        backend = self._store_lookup
        chunk = int(self.chunk_size)
        loading, waiting = [], []
        for sid, seq, hit, held_at, leased_at in backend.held_snapshot():
            if now - held_at > _HOLD_MAX_S or getattr(seq, "_incr_finished", False):
                backend.release_hit(sid)
                continue
            load = self._incr_loads.get(sid)
            if load is not None and load[0] is seq:
                loading.append((sid, seq, load[2], load[3], leased_at))
                continue
            spec = self._load_specs.get(sid)
            start = self._incr_floor.get(
                sid, int(spec.hbm_cached_tokens) if spec is not None else 0
            )
            waiting.append((sid, seq, start, hit, leased_at))
        # Arrival order stands for queue order: `Sequence.id` counts arrivals.
        waiting.sort(key=lambda entry: _arrival(entry[1]))
        load_chunks = sum(
            max(0, end // chunk - start // chunk) for _s, _q, start, end, _l in loading
        )
        head_first = self._incr_lease_fix or self._incr_shared
        if self._incr_shared:
            budget, granted_only = self._incr_shared_budget(now, load_chunks, waiting)
        else:
            budget, granted_only = self._incr_lease_budget(now), None
        budget -= load_chunks
        protected, unprotected, waiters = list(loading), 0, 0
        for sid, seq, start, end, leased_at in waiting:
            size = max(0, end // chunk - start // chunk)
            if granted_only is not None and sid not in granted_only:
                # A silent coordinator: only what it granted before.
                self.incremental_stats["keepalive_skipped_far"] += 1
                unprotected += size
                continue
            if size <= budget:
                budget -= size
                protected.append((sid, seq, start, end, leased_at))
                waiters += 1
                continue
            self.incremental_stats["keepalive_skipped_far"] += 1
            if not head_first:
                unprotected += size  # first fit: those behind may still fit
                continue
            if budget > 0:
                # The head of its run; leased now, never counted as renewed.
                protected.append((sid, seq, start, start + budget * chunk, None))
                waiters += 1
            unprotected += size - max(0, budget)
            budget = 0
        self.incremental_stats["keepalive_unprotected_chunks"] += unprotected
        self._incr_protected = (waiters, unprotected)
        if self._incr_shared and granted_only is None:
            self._incr_granted_sids = {entry[0] for entry in protected}
        held: dict[bytes, str | None] = {}
        ranges, renewed = [], []
        verified = []
        for sid, seq, start, end, leased_at in protected:
            first, last = start // chunk, end // chunk
            if first >= last:
                continue
            hashes = prompt_chunk_hashes(seq, chunk)
            for index in range(first, last):
                digest = chunk_digest(hashes, index)
                held[digest] = sid if held.get(digest, sid) == sid else None
            if leased_at is not None and now - leased_at < _RENEW_AGE_S:
                self.incremental_stats["keepalive_skipped_young"] += 1
                continue
            ranges.append((seq, first * chunk, last * chunk))
            verified.append((sid, seq, first * chunk, last * chunk))
            if leased_at is not None:
                renewed.append(sid)
        self._incr_held = held
        if not ranges or self._incr_keepalive_busy:
            return
        report = self._incr_keepalive_done.append
        if self._incr_shared:
            # The deadline moves when the answers come (`_incr_renewed`).
            self._incr_partial = {entry[0] for entry in protected if entry[4] is None}
            self._incr_keepalive_busy = backend.keepalive_verified_async(
                verified, lambda *answer: report(answer)
            )
            return
        self._incr_keepalive_busy = backend.keepalive_async(
            ranges, lambda *answer: report(answer)
        )
        if self._incr_keepalive_busy:
            backend.mark_leased(renewed, now)

    def _incr_shared_budget(
        self, now: float, load_chunks: int, waiting: list
    ) -> tuple[int, set | None]:
        """ATOM_STORE_SHARED_LEASES: this member's chunk budget, and the only
        waiters it may lease (None: any, head first).

        With the coordinator: what it granted of the shared budget for the
        demand reported last round (this round's goes out now). Before any
        grant half the shared budget; without the coordinator (full mode, or
        incremental without one) its ATOM_STORE_LEASE_MEMBERS share. A grant
        gone stale (the coordinator silent): ATOM_STORE_LEASE_FALLBACK --
        `existing_grants` renews only the waiters the last live grant
        covered, `half` takes half the shared budget."""
        chunk = int(self.chunk_size)
        shared = self._incr_global_budget
        if not self._coord:
            return shared // self._lease_members, None
        sizes = [
            max(0, end // chunk - start // chunk)
            for _s, _q, start, end, _l in waiting[:_DEMAND_WAITERS]
        ]
        self._coord_send(
            {
                "t": "lease",
                "gen": self._coord_generation,
                "loads": int(load_chunks),
                "waiters": sizes,
                "budget": shared,
            }
        )
        self.incremental_stats["lease_demands"] += 1
        grant = self._incr_grant
        if grant is None:
            return shared // self._lease_members, None
        stale = max(_GRANT_STALE_MIN_S, _GRANT_STALE_PERIODS * self._incr_keepalive_s)
        if now - grant[1] <= stale:
            return grant[0], None
        self.incremental_stats["lease_grant_stale_rounds"] += 1
        if self._incr_fallback == "half":
            return shared // self._lease_members, None
        return 1 << 62, set(self._incr_granted_sids)

    def _incr_lease_granted(self, chunks: int, now: float) -> None:
        self._incr_grant = (max(0, int(chunks)), now)
        self.incremental_stats["lease_grants"] += 1

    def _incr_renewed(self, at: float, results: list) -> None:
        """ATOM_STORE_SHARED_LEASES: a verified renewal answered. Per hold:
        every key present moves its lease deadline to the renewal's start; a
        chunk absent cuts its run there (the hold, and the presence vector
        admission counts from); a chunk no pool answered moves nothing (it
        is not absent). The head of a run is renewed without the deadline."""
        backend = self._store_lookup
        chunk = int(self.chunk_size)
        stats = self.incremental_stats
        ok = []
        for sid, seq, first, run, last, verdict in results:
            load = self._incr_loads.get(sid)
            loading = load is not None and load[0] is seq
            if verdict == "unknown":
                stats["renew_unknown"] += 1
                continue
            if verdict == "cut":
                stats["renew_absent"] += 1
                stats["renew_cut_chunks"] += last - run
                if not loading and not self._incremental:
                    # Full mode admits from its remembered hit: cut that too.
                    self._full_cut_hit(seq, sid, run * chunk)
                if not loading:
                    for held_sid, held_seq, _h, _a, _l in backend.held_snapshot():
                        if held_sid == sid and held_seq is seq:
                            backend.hold_hit(sid, seq, run * chunk)
                            break
                    entry = self._incr_presence.get(sid)
                    if entry is not None and entry[0] is seq and run < len(entry[1]):
                        vector = entry[1]
                        entry[1] = (
                            bytes(vector[:run])
                            + bytes([ABSENT])
                            + bytes(vector[run + 1 :])
                        )
            stats["renew_verified"] += 1
            if sid not in self._incr_partial or loading:
                ok.append(sid)
        backend.mark_leased(ok, at)

    def _full_lease_tick(self, now: float) -> None:
        """ATOM_STORE_SHARED_LEASES in full mode: the keepalive round, and its
        counters once a stats interval."""
        self._incr_keepalive(now)
        if now < self._incr_next_stats:
            return
        self._incr_next_stats = now + _STATS_INTERVAL_S
        stats = self.incremental_stats
        logger.info(
            "[OFFLOAD-WAITER-LEASES] holds=%d protected_waiters=%d "
            "unprotected_chunks=%d full_reval_inflight=%d "
            "full_reval_sync_max_ms=%.1f %s",
            len(self._store_lookup.held_snapshot()),
            *self._incr_protected,
            len(self._full_reval_inflight),
            self._full_reval_sync_max_ms,
            " ".join(f"{k}={v}" for k, v in sorted(stats.items())),
        )
        self._full_reval_sync_max_ms = 0.0

    def _incr_lease_budget(self, now: float) -> int:
        """Chunks the keepalive may hold leased at once.

        Without ``ATOM_STORE_CAPACITY_CHUNKS``, the fixed
        ``ATOM_STORE_INCR_KEEPALIVE_CHUNKS``. With it, the chunks admission
        reads within one Store turnover: the Store-hit chunks loads dispatched
        per second times the seconds the Store takes to put its capacity
        (capacity / the chunks put per second), both over the last
        `_RATE_WINDOW_S`; at least `_LEASE_BUDGET_FLOOR`, at most
        ``ATOM_STORE_LEASE_CAP_FRAC`` of the capacity. Waiters further back
        are not admitted before the Store has turned over: leases on them
        would hold Store space for nothing in that time. No put measured
        yet: the cap.
        """
        if not (self._incr_capacity and self._incr_lease_fix):
            return self._incr_keepalive_chunks
        samples = self._incr_rate_samples
        if samples and now < samples[-1][0]:
            samples.clear()  # another clock: start over
        samples.append((now, self._incr_admitted, self._incr_put))
        while len(samples) > 2 and now - samples[1][0] >= _RATE_WINDOW_S:
            samples.popleft()
        then, admitted, put = samples[0]
        span = now - then
        cap = self._incr_lease_cap
        if span < 1.0 or self._incr_put <= put:
            budget = cap
        else:
            admit_rate = (self._incr_admitted - admitted) / span
            put_rate = (self._incr_put - put) / span
            budget = int(admit_rate * self._incr_capacity / put_rate)
        self._incr_lease_chunks = min(cap, max(_LEASE_BUDGET_FLOOR, budget))
        return self._incr_lease_chunks

    def _incr_time(self, kind: str, ms: float) -> None:
        """One timed renewal of `kind` in this stats interval."""
        window = self._incr_window
        window[f"{kind}_n"] += 1
        window[f"{kind}_ms_sum"] += ms
        window[f"{kind}_ms_max"] = max(window[f"{kind}_ms_max"], ms)

    def _incr_ensure_lookup_pin(self, seq, sid, spec) -> bool:
        """`_ensure_lookup_pin` in incremental mode (the scheduler's calls it).

        Never renews on this thread: the keepalive holds the lease of a
        waiting hit, so a load is dispatched at once and its keys, unless
        leased `_RENEW_AGE_S` ago or later, are renewed in one batch per step
        off this thread (`_incr_flush_preload`)."""
        leased_at = 0.0
        for held_sid, held_seq, _hit, _at, at in self._store_lookup.held_snapshot():
            if held_sid == sid and held_seq is seq:
                leased_at = at
                break
        if time.monotonic() - leased_at >= _RENEW_AGE_S:
            end = (
                spec.lmcache_cached_tokens
                if spec.transfer_end_tokens is None
                else spec.transfer_end_tokens
            )
            self._incr_preload.append(
                (sid, (seq, int(spec.hbm_cached_tokens), int(end)))
            )
        return True

    def _incr_flush_preload(self) -> None:
        if not self._incr_preload:
            return
        batch, self._incr_preload = self._incr_preload, []
        backend = self._store_lookup
        if backend.renew_before_load_async(
            [entry for _sid, entry in batch],
            lambda *report: self._incr_preload_done.append(report),
        ):
            backend.mark_leased([sid for sid, _entry in batch], time.monotonic())
        else:
            self.incremental_stats["preload_renew_skipped"] += 1

    def _incr_apply_switches(self, now: float) -> None:
        sw = self._incr_sw
        if not sw.poll(now) and getattr(self, "_incr_sw_applied", False):
            return
        self._incr_sw_applied = True
        self._incr_removals = sw.removals and not self._coord and self._incr_sole
        kv = getattr(self._block_manager, "kv", None)
        if kv is not None and hasattr(kv, "leases_release_cold"):
            kv.leases_release_cold = sw.cold_release
            if hasattr(kv, "set_evict_journal"):
                kv.set_evict_journal(sw.diag)

    def _incr_tick(self, now: float) -> None:
        self._incr_apply_switches(now)
        while self._incr_preload_done:
            rpcs, keys, ms = self._incr_preload_done.popleft()
            self.incremental_stats["preload_renew_rpcs"] += rpcs
            self.incremental_stats["preload_renew_keys"] += keys
            self._incr_time("preload_renew", ms)
        self._incr_drain(now)
        self._incr_keepalive(now)
        self._incr_issue(now)
        if now < self._incr_next_check:
            if self._coord:
                self._coord_tick(now, None)
            return
        self._incr_next_check = now + _CHECK_INTERVAL_S
        # A write whose terminal never came (a reclaimed lease) stops holding
        # its chunks WRITING once the engine would have abandoned it.
        timeout = float(self.save_abandon_timeout_s())
        if timeout > 0:
            for operation, (_digests, at) in list(self._incr_writes.items()):
                if now - at > timeout:
                    self._incr_write_done(operation, False)
                    self._incr_reclaim_claim(operation)
        prewrite = self._incr_sw.prewrite
        if self._coord:
            coldest = getattr(self._block_manager.kv, "coldest_cached_ids", None)
            tail = None
            if coldest and prewrite:
                zone = self._coord_zone_blocks(now)
                tail = (
                    coldest(0.0, count=zone)
                    if zone is not None
                    else coldest(self._incr_tail)
                )
            self._coord_tick(now, tail)
        if self._incr_records and prewrite:
            kv = self._block_manager.kv
            coldest = getattr(kv, "coldest_cached_ids", None)
            tail = coldest(self._incr_tail) if coldest is not None else None
            # The late saves' pins are bounded (`_PIN_FRACTION`): records
            # that all turn cold at once must not pin the pool admission needs.
            cap = self._incr_pin_cap()
            pinned = self._incr_pinned_blocks()
            for sid, record in list(self._incr_records.items()):
                if cap - pinned < 1:
                    self.incremental_stats["prewrite_pin_capped"] += 1
                    break
                if self._incr_ready(record, tail):
                    pinned += self._incr_promote(sid, record, cap - pinned)
            self._incr_pinned_peak = max(self._incr_pinned_peak, pinned)
        if now >= self._incr_next_stats:
            self._incr_next_stats = now + _STATS_INTERVAL_S
            logger.info(
                "[OFFLOAD-INCREMENTAL] records=%d writing=%d queued_removals=%d %s "
                "truncated_late_saves=%d pinned=%d pinned_peak=%d pin_cap=%d",
                len(self._incr_records),
                len(self._incr_writes),
                len(self._incr_queue),
                " ".join(f"{k}={v}" for k, v in sorted(self.incremental_stats.items())),
                int(getattr(self, "total_truncated_late_saves", 0)),
                self._incr_pinned_blocks(),
                self._incr_pinned_peak,
                self._incr_pin_cap(),
            )
            self._incr_pinned_peak = 0  # the peak of each stats interval
            kv = getattr(self._block_manager, "kv", None)
            if kv is not None and hasattr(kv, "leases_released_cold"):
                # Where the cold end stands: blocks returned there, and how
                # old the next block a take spends looks to the state
                # checkpoints weighing it (`next_reusable_release`; -1: none
                # or unstamped).
                released = kv.next_reusable_release() if kv.stamp_release else None
                logger.info(
                    "[OFFLOAD-INCREMENTAL] leases_released_cold=%d "
                    "cold_end_age_s=%.1f",
                    kv.leases_released_cold,
                    -1.0 if released is None else time.monotonic() - released,
                )
            if self._coord:
                logger.info(
                    "[STORE-COORD-MEMBER] held=%d cold=%d pins=%d to_write=%d "
                    "writing=%d known_stored=%d oldest_grant_s=%.0f "
                    "cold_zone_blocks=%d evict_rate=%.0f/s withheld_free=%d "
                    "evict_waits=%d evict_wait_s=%.1f lossless_overflow=%d %s",
                    len(self._coord_held),
                    len(self._coord_cold),
                    len(self._coord_pins),
                    len(self._coord_to_write),
                    len(self._coord_writing),
                    len(self._coord_stored),
                    self._coord_oldest_grant_s(time.monotonic()),
                    self._coord_zone_size,
                    self._coord_zone_rate,
                    getattr(kv, "num_withheld_free", 0),
                    getattr(kv, "withheld_waits", 0),
                    getattr(kv, "withheld_wait_s", 0.0),
                    getattr(kv, "withheld_overflow", 0),
                    " ".join(
                        f"{k}={v}" for k, v in sorted(self.coordinator_stats.items())
                    ),
                )
                if self._coord_on_evict:
                    c = self.coordinator_stats
                    logger.info(
                        "[STORE-X1] cold_reported=%d grants_write=%d "
                        "grants_skip=%d staged_released=%d written=%d "
                        "write_failed=%d stored_no_copy=%d d2h_deferred=%d "
                        "withheld=%d/%d skipped_bound=%d overflow=%d "
                        "evicted_unwritten=%d touches=%d staged_at_evict=%d "
                        "skip_dropped=%d discard_ring=%d "
                        "stage_deferred_events=%d stage_deferred_chunks_evicted=%d "
                        "evicted_staged=%d stage_rehit_dropped=%d "
                        "grants_write_refused=%d x1_lost=%d",
                        c["evict_reported"] + c["staged_at_evict"],
                        c["grants_write"],
                        c["grants_skip"],
                        c["evict_staged_released"],
                        c["written"],
                        c["write_failed"],
                        c["evict_stored_no_copy"],
                        c["evict_d2h_deferred"],
                        getattr(kv, "num_withheld_free", 0),
                        int(self._coord_withhold_frac * kv.num_usable_blocks),
                        c["withhold_skipped_bound"],
                        getattr(kv, "withheld_overflow", 0),
                        c["evicted_unwritten"],
                        c["touches_on_evict"],
                        c["staged_at_evict"],
                        c["skip_dropped"],
                        c["discard_ring"],
                        c["stage_deferred_events"],
                        c["stage_deferred_chunks_evicted"],
                        c["evicted_staged"],
                        c["stage_rehit_dropped"],
                        c["grants_write_refused"],
                        c["discard_ring"] + c["evicted_unwritten"],
                    )
            window = self._incr_window
            timings = " ".join(
                f"{kind}=n:{window[kind + '_n']}"
                f"/mean_ms:{window[kind + '_ms_sum'] / max(1, window[kind + '_n']):.1f}"
                f"/max_ms:{window[kind + '_ms_max']:.1f}"
                for kind in ("keepalive", "preload_renew", "admit_lease")
            )
            logger.info(
                "[OFFLOAD-INCREMENTAL] interval=%.0fs loads_dispatched=%d %s "
                "holds=%d protected_waiters=%d unprotected_chunks=%d "
                "lease_budget=%d load_retries=%d",
                _STATS_INTERVAL_S,
                window["loads_dispatched"],
                timings,
                len(self._store_lookup.held_snapshot()),
                *self._incr_protected,
                self._incr_lease_chunks,
                window["load_retries"],
            )
            window.clear()


__all__ = [
    "ABSENT",
    "DELETING",
    "PRESENT",
    "STORED",
    "STORE_MODES",
    "UNKNOWN",
    "WRITING",
    "StoreIncrementalMixin",
]
