# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Scheduler side of the native Mooncake Store offload.

The policy, the digest-carrying requests and the paced save retries are the
store-agnostic :class:`KVStoreOffloadScheduler`'s. This module answers the one
question it asks a transport, how much of a prompt the Store holds, from the
masters of its pools, minding the Store's taint marker, and renews the read
leases a load relies on.
"""

from __future__ import annotations

import functools
import logging
import os
import threading
import time
from collections import OrderedDict
from typing import Any

from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
from atom.kv_transfer.offload import config as offcfg
from atom.kv_transfer.offload._offload_common import validated_kv_role
from atom.kv_transfer.offload.kv_store import scheduler as _store_scheduler
from atom.kv_transfer.offload.kv_store.keys import draft_namespace, rank_key_prefix
from atom.kv_transfer.offload.kv_store.scheduler import (  # noqa: F401  # re-exported
    _LOOKUP_STATS_INTERVAL_S,
    KVStoreOffloadScheduler,
    StoreLookupBase,
    monotonic_clock_id,
    prompt_chunk_hashes,
)
from atom.kv_transfer.offload.lookup_client import LookupPinStatus
from atom.kv_transfer.offload.metadata import LoadSpec
from atom.kv_transfer.offload.mooncake_store import client as store_client
from atom.kv_transfer.offload.mooncake_store.async_lookup import (
    AsyncStoreLookup,
    DaemonExecutor,
)
from atom.kv_transfer.offload.mooncake_store.config import (
    MooncakeStoreOffloadConfig,
    StorePool,
    check_engine_compatibility,
    parse_mooncake_store_config,
    store_draft_window,
)
from atom.kv_transfer.offload.mooncake_store.incremental import (
    ABSENT,
    PRESENT,
    UNKNOWN,
    StoreIncrementalMixin,
)
from atom.kv_transfer.offload.mooncake_store.journey import StoreJourney
from atom.kv_transfer.offload.mooncake_store.keys import (
    DIGEST_BYTES,
    STORE_TAINT_KEY,
    draft_ranks,
    store_namespace,
)
from atom.model_engine.sequence import SequenceStatus
from atom.spec_decode.draft_window_geometry import DraftReadWindow
from atom.utils import envs

logger = logging.getLogger("atom")

# Seconds lookups do not ask a pool the scheduler could not reach. Connecting
# blocks the scheduler thread (Mooncake's setup holds the GIL, and retries a
# master that does not answer for minutes), so a missing master must not cost
# that on every step.
_RECONNECT_INTERVAL_S = 30.0
# The same for a pool that failed a lookup: a master that is down holds each
# call for seconds, a hung one for coro_rpc's 30 s request timeout.
_LOOKUP_BACKOFF_S = 10.0
# Either pause lasts at least this many times as long as the failed call
# blocked the scheduler thread (`_StoreLookup._pause`).
_LOOKUP_BACKOFF_FACTOR = 10.0
# Seconds between two warnings about one pool's failing lookups.
_LOOKUP_WARNING_INTERVAL_S = 60.0
# A hit older than this is looked up again right before its load is
# dispatched. Only the lookup's read lease (10 s by default) keeps the chunks
# from eviction, and a request can wait far longer than that for KV blocks.
_LOOKUP_REUSE_S = 1.0
# Store lookups an arrival batch may queue at once (`offer_lookups`).
_MAX_OFFERS_PER_BATCH = 64
# ATOM_STORE_COEVICT_ORPHANS: seconds a truncating hole must have been seen
# before the rank objects past it are removed. A slower PP stage still writing
# that chunk is not a hole; a premature removal costs only a re-put by the next
# prefill of the prefix, which checks each rank's chunks again before it puts.
_COEVICT_HOLE_GRACE_S = 5.0
# Holes remembered for that grace, oldest dropped first.
_COEVICT_HOLES_CAP = 4096
# Orphan removals queued at once on the removal worker; more are skipped.
_COEVICT_QUEUE_LIMIT = 64
# ATOM_STORE_MODE=incremental: per-request removals queued at once on its worker.
_INCREMENTAL_QUEUE_LIMIT = 1024
# Removal refusals worth asking again: a read lease (a lookup's or a load's,
# 10 s by master default), an object still being written, a master RPC that
# failed or timed out. Any other refusal is final.
_RETRYABLE_REMOVE_CODES = frozenset(
    {
        store_client.OBJECT_HAS_LEASE,
        store_client.REPLICA_IS_NOT_READY,
        store_client.RPC_FAIL,
        store_client.RPC_TIMEOUT,
    }
)


def require_monotonic_clock_id() -> str:
    """The boot ID the saves are timed on, or a refusal to start without one.

    See :func:`atom.kv_transfer.offload.kv_store.scheduler.require_monotonic_clock_id`.
    """
    return _store_scheduler.require_monotonic_clock_id("the Mooncake Store offload")


class _PoolLookups:
    """One Store pool as the scheduler's lookups reach it.

    Its client is opened on the first lookup that asks it. A pool that cannot
    be reached, or fails a lookup, is not asked until ``paused_until``: every
    call to it holds the lookup worker, and the other pools answer meanwhile. A pool found to carry the taint marker is ``tainted`` for good
    and holds nothing for the lookups from then on.
    """

    __slots__ = ("client", "executor", "paused_until", "pool", "tainted")

    def __init__(self, pool: StorePool) -> None:
        self.pool = pool
        self.client: store_client.MooncakeStoreClient | None = None
        # Its own daemon worker when several pools are asked at once
        # (`_StoreLookup._exists_on`); None for a single pool.
        self.executor: DaemonExecutor | None = None
        self.paused_until = 0.0
        self.tainted = False


# Found-image lists kept for requests not yet admitted.
_FOUND_IMAGES_CAP = 4096


class _StoreLookup(StoreLookupBase):
    """The chunked scheduler's lookup client, answered by the Store's masters.

    A hit is the prefix every rank holds: per rank, the run of chunks present
    from chunk 0, and the minimum over ranks, since a load is all-or-nothing
    across the PP stages and TP ranks. ``batch_is_exist`` is one master RPC per
    call, and it grants each present key a read lease (10 s by default) that
    keeps it from being evicted for that long and no longer, so the scheduler
    asks again before it dispatches a load whose hit is older than
    ``_LOOKUP_REUSE_S``.

    Every pool is asked for every key (the scheduler cannot see which NIC a
    rank writes through). A key is present if any pool holds it, absent if a
    pool answered and none holds it, and unanswered if no pool answered: a
    pool that fails is absent for every key another pool answers. A lookup
    answers only what the unanswered keys cannot change, so a pool that fails
    never makes a hit longer. Under ATOM_MOONCAKE_STORE_DRAFT_WINDOW the same
    call asks for the draft objects of the hit's read window (`_gate_draft_rows`).

    Each call also asks for the Store's taint marker (:mod:`.taint`). A pool
    that carries it holds nothing from then on, for this scheduler's life, and
    is not asked again; one that cannot say whether it does answers nothing.

    A pool's Store client is opened on the first lookup that asks it, not at
    construction: every PP stage builds a scheduler, and only the head ever
    schedules. A pool the scheduler cannot reach, or that fails a lookup, is
    not asked for a while (``_RECONNECT_INTERVAL_S``, ``_LOOKUP_BACKOFF_S``).
    """

    def __init__(
        self,
        cfg: MooncakeStoreOffloadConfig,
        *,
        namespace: str,
        world: int,
        chunk_tokens: int,
        draft_window: DraftReadWindow | None = None,
        draft_ranks: range = range(0),
    ) -> None:
        super().__init__(
            namespace=namespace,
            world=world,
            chunk_tokens=chunk_tokens,
            draft_window=draft_window,
            draft_ranks=draft_ranks,
        )
        self._cfg = cfg
        # Exact while every server on these pools puts each rank on the same
        # NIC; see the offload README for what a different placement costs.
        self._pools = [_PoolLookups(pool) for pool in cfg.store_masters()]
        # Several pools are asked at once, each on a daemon worker of its own:
        # a master RPC that hangs must not keep the engine process alive at
        # exit, as a `ThreadPoolExecutor` worker would (it is joined then).
        if len(self._pools) > 1:
            for index, pool in enumerate(self._pools):
                pool.executor = DaemonExecutor(f"mooncake-store-lookup-{index}")
        # Per pool master: when its next warning may be logged.
        self._next_warning_at: dict[str, float] = {}
        # A state tier's images, asked in the same RPC as the chunks
        # (`state_tier.StoreImageProbe`), found ones kept by lookup id.
        self.image_probe = None
        self._found_images: OrderedDict[str, list[int]] = OrderedDict()
        self._found_lock = threading.Lock()
        # ATOM_STORE_COEVICT_ORPHANS (`_lookup_coevict`).
        self._coevict = bool(envs.ATOM_STORE_COEVICT_ORPHANS)
        self._coevict_lock = threading.Lock()
        self._coevict_executor: DaemonExecutor | None = None
        # Hole key -> time.monotonic() it was first seen truncating a hit.
        self._holes: OrderedDict[str, float] = OrderedDict()
        self._probe_warned = False
        self._next_coevict_warning_at = 0.0
        # ATOM_STORE_MODE=incremental (`remove_chunk_objects`): its own worker, opened on
        # the first removal.
        self._incremental_executor: DaemonExecutor | None = None
        # ATOM_STORE_MODE=incremental: lookup id -> (seq, hit, when held) of
        # every Store hit a request still holds (answered, its load not yet
        # reported), whose read leases the scheduler keeps alive
        # (`keepalive_async`). None in full mode: nothing is held.
        self.held_hits: OrderedDict[str, tuple] | None = None
        # Lookup id -> per-chunk presence (`_presence_of`) of its last lookup,
        # and whether lookups probe without a lease; both incremental only.
        self._presence: OrderedDict[str, bytes] = OrderedDict()
        self._probed_lookups = False
        # ATOM_STORE_FLOOR_PROBE: a lookup asks no key below the chunk-aligned
        # HBM floor the scheduler stamped on the request (`probe_floor`).
        self.floor_probe = bool(envs.ATOM_STORE_FLOOR_PROBE) and not self._coevict
        self.floor_probe_skipped_chunks = 0
        # Whether the last lookup probed (one backend call runs at a time).
        self._probe_ok = False
        self.held_version = 0
        self._held_lock = threading.Lock()
        # Lease keepalive and pre-load renewal workers, by kind, opened on use.
        self._keepalive_executors: dict[str, DaemonExecutor] = {}
        # Orphan objects removed, refused or failed, and skipped (queue full).
        self.orphan_removed = 0
        self.orphan_remove_failed = 0
        self.orphan_remove_skipped = 0
        if self._coevict:
            logger.info(
                "Mooncake Store offload: ATOM_STORE_COEVICT_ORPHANS on: lookups "
                "lease only the hit's chunks and remove the rank objects past a "
                "hit another rank truncated (hole seen >= %.0fs, not forced)",
                _COEVICT_HOLE_GRACE_S,
            )

    def lookup(self, seq: Any, lookup_id: str | None = None) -> int | None:
        """`_lookup_hit`; with ATOM_STORE_MODE=incremental a hit is also held
        (`hold_hit`) for the scheduler's lease keepalive."""
        asked_at = time.monotonic()
        hit = self._lookup_hit(seq, lookup_id)
        if self.held_hits is not None and lookup_id is not None:
            if hit or self.presence(lookup_id):
                # Its keys' read leases run from the query, unless it probed.
                leased = None if self._probed_lookups and self._probe_ok else asked_at
                self.hold_hit(lookup_id, seq, hit or 0, leased_at=leased)
            else:
                self.release_hit(lookup_id)
        return hit

    def _lookup_hit(self, seq: Any, lookup_id: str | None = None) -> int | None:
        """Tokens of ``seq``'s prompt prefix the Store holds on every rank.

        None, not 0, when the Store did not answer -- no pool reached, or the
        keys no pool answered decide the hit: the scheduler retries a
        non-answer later, where a 0 would be remembered as a miss.

        Store keys chain from `Sequence.cache_seed`, the source of the media
        salt, so the lookup takes no salt argument.
        """
        started = time.perf_counter()
        hashes = prompt_chunk_hashes(seq, self._chunk_tokens)
        chunks = len(hashes) // DIGEST_BYTES
        if not chunks:
            return 0
        # ATOM_STORE_FLOOR_PROBE: from the HBM floor, nothing below (UNKNOWN in
        # the presence vector; the hit is the floor plus the run from it).
        first = 0
        if self.floor_probe:
            floor = int(getattr(seq, "_store_probe_floor", 0) or 0)
            first = min(chunks, floor // self._chunk_tokens)
            self.floor_probe_skipped_chunks += first
        asked = chunks - first
        keys = self._rank_keys(hashes, first, chunks)
        draft = self._draft_range(seq, chunks)
        if first:
            draft = range(max(first, draft.start), max(first, draft.stop))
        keys += self._draft_keys(hashes, draft)
        probe = self.image_probe
        images, image_keys = probe.keys(seq) if probe is not None else ([], [])
        if self._coevict:
            return self._lookup_coevict(
                hashes, chunks, keys, images, image_keys, lookup_id, started, draft
            )
        self._probe_ok = self._probed_lookups and self._pools_can_probe()
        if self._probe_ok:
            # ATOM_STORE_MODE=incremental: no lease for what the load will not
            # read; the scheduler leases the run it loads once it knows its
            # HBM floor. State images keep the leasing ask.
            merged = self._ask(keys, method="probe")
            if merged is not None and image_keys:
                images_answer = self._ask(image_keys)
                merged = None if images_answer is None else merged + images_answer
        else:
            merged = self._ask(keys + image_keys)
        if merged is None:
            return None
        merged, image_codes = merged[: len(keys)], merged[len(keys) :]
        if self.held_hits is not None and lookup_id is not None:
            shifted = range(draft.start - first, draft.stop - first)
            self._keep_presence(
                lookup_id,
                bytes([UNKNOWN]) * first + self._presence_of(merged, asked, shifted),
            )
        # Per rank, the run of chunks from chunk `first` (0, or the floor) some
        # pool holds: at least `held` (an unanswered key counts as absent), at
        # most `bound` (as present).
        held, bound = self._rank_prefixes(merged, asked)
        held = [first + run for run in held]
        bound = [first + run for run in bound]
        hit_chunks = min(held)
        if min(bound) != hit_chunks:
            logger.debug(
                "[OFFLOAD-LOOKUP] lookup_id=%s chunks=%d: keys no pool answered "
                "decide the hit (%d to %d chunks); no answer",
                lookup_id,
                chunks,
                hit_chunks,
                min(bound),
            )
            return None
        stranded = sum(present - hit_chunks for present in held)
        hit_chunks = self._gate_draft_rows(
            lookup_id, draft, hit_chunks, merged[self._world * asked :]
        )
        if hit_chunks is None:
            return None
        self._count_lookup(stranded)
        hit = hit_chunks * self._chunk_tokens
        logger.debug(
            "[OFFLOAD-LOOKUP] lookup_id=%s chunks=%d keys=%d hit=%d elapsed_ms=%.2f",
            lookup_id,
            chunks,
            len(keys),
            hit,
            (time.perf_counter() - started) * 1000,
        )
        if probe is not None and lookup_id is not None:
            self._keep_found_images(lookup_id, probe.present(images, image_codes))
        return hit

    def _pools_can_probe(self) -> bool:
        """Whether every pool to ask has `batch_probe_key`; warns once if not
        (the lookup then leases every key it asks, as in full mode)."""
        if all(
            getattr(pool.client, "can_probe", False) for pool in self._pools_to_ask()
        ):
            return True
        if not self._probe_warned:
            self._probe_warned = True
            logger.warning(
                "Mooncake Store offload: ATOM_STORE_MODE=incremental: this Mooncake "
                "build has no batch_probe_key; lookups lease every chunk they ask"
            )
        return False

    @staticmethod
    def _code(codes) -> int:
        """1 every code present, 0 one answered absent, 2 otherwise (unknown)."""
        if all(code == 1 for code in codes):
            return PRESENT
        return ABSENT if any(code == 0 for code in codes) else UNKNOWN

    def _presence_of(self, merged: list, chunks: int, draft: range) -> bytes:
        """Per chunk of the prompt, whether every rank holds it (and, inside
        the draft read window `draft`, every draft rank its draft object):
        `PRESENT`, `ABSENT` or `UNKNOWN` (no pool answered a key of it)."""
        world = self._world
        width = len(draft)
        draft_codes = merged[world * chunks :]
        vector = bytearray(chunks)
        for index in range(chunks):
            codes = [merged[rank * chunks + index] for rank in range(world)]
            if index in draft:
                codes += draft_codes[index - draft.start :: width]
            vector[index] = self._code(codes)
        return bytes(vector)

    def _keep_presence(self, lookup_id: str, vector: bytes) -> None:
        with self._found_lock:
            self._presence[lookup_id] = vector
            self._presence.move_to_end(lookup_id)
            while len(self._presence) > _FOUND_IMAGES_CAP:
                self._presence.popitem(last=False)

    def presence(self, lookup_id: str) -> bytes | None:
        """The per-chunk presence `lookup_id`'s last lookup found (kept)."""
        with self._found_lock:
            return self._presence.get(lookup_id)

    def forget_presence(self, lookup_id: str) -> None:
        with self._found_lock:
            self._presence.pop(lookup_id, None)

    def _keep_found_images(self, lookup_id: str, found: list[int]) -> None:
        with self._found_lock:
            self._found_images[lookup_id] = found
            self._found_images.move_to_end(lookup_id)
            # A lookup whose request never reaches admission leaves one.
            while len(self._found_images) > _FOUND_IMAGES_CAP:
                self._found_images.popitem(last=False)

    # -- ATOM_STORE_COEVICT_ORPHANS ----------------------------------------
    def _lookup_coevict(
        self,
        hashes: bytes,
        chunks: int,
        keys: list[str],
        images: list[int],
        image_keys: list[str],
        lookup_id: str | None,
        started: float,
        draft: range = range(0),
    ) -> int | None:
        """`lookup` with ``ATOM_STORE_COEVICT_ORPHANS``: no lease past the hit,
        and the rank objects past a truncated hit removed.

        Under a draft window (`draft`, its keys after the rank keys in `keys`)
        the hit is cut by the draft objects as in `lookup`, and the draft
        objects the load reads, ``[d0, hit)``, are leased with the rank chunks.
        Draft objects are never co-evicted: they age out in lease order.

        1. Every pool is asked for every chunk key with ``batch_probe_key``
           and no lease mode, which leaves the keys' lease deadlines -- the
           master's eviction order -- as they were. The hit is computed from
           that answer exactly as `lookup` does. Then only every rank's chunks
           ``[0, hit)`` (and the state images) are asked with the leasing
           ``batch_is_exist``, which grants the read lease the load relies
           on; a chunk lost between the two calls shortens the hit, never
           lengthens it. A chunk past the first hole of any rank is never
           leased by a lookup, so it ages out in the master's lease order
           instead of being kept alive by every probe of its prefix. On a
           Mooncake build without ``batch_probe_key`` the chunks are asked
           with ``batch_is_exist`` as without the switch (warned once).
        2. A hit some rank truncated leaves the other ranks' chunks past it
           (and the truncating rank's own past its hole) unusable: a chunk key
           is the content hash of its chunk chained from chunk 0 (and the
           sequence's cache seed, the media salt), so the object of chunk
           ``k`` serves only prompts whose chunks ``0..k`` are the same, and
           every such prompt needs chunk ``hit`` on every rank too. Those
           objects are removed, per pool, as that pool reported them present,
           on a background worker (`_remove_orphans`). Nothing below index
           ``hit`` is ever removed.

           The removal waits until each truncating hole was seen at least
           `_COEVICT_HOLE_GRACE_S` earlier: a hole may be a chunk a slower PP
           stage is still putting. It is not forced, so an object under a read
           lease -- a save's own existence check that decided not to put it,
           a load another server dispatched -- is refused and stays. It runs
           only when every configured pool answered the probe: a pool paused,
           unreached or tainted would make its ranks' keys look absent.
           Exceptions to "nobody else needs it": a different cache seed or
           layout namespace yields different keys altogether, so nothing is
           shared across them; a removal that races a re-put of the hole
           chunk costs one re-put of the removed chunks by the next prefill,
           whose save checks every rank's chunks again before it puts.
        """
        pools = self._pools_to_ask()
        use_probe = bool(pools) and all(
            getattr(pool.client, "can_probe", False) for pool in pools
        )
        if pools and not use_probe and not self._probe_warned:
            self._probe_warned = True
            logger.warning(
                "Mooncake Store offload: ATOM_STORE_COEVICT_ORPHANS: this Mooncake "
                "build has no batch_probe_key; lookups lease every chunk they ask "
                "as without the switch (orphans are still removed)"
            )
        asked = keys if use_probe else keys + image_keys
        answers: list[list[int]] = []
        if any(pool.tainted for pool in self._pools):
            answers.append([0] * len(asked))
        per_pool = (
            self._exists_on(pools, asked, method="probe" if use_probe else "exists")
            if pools
            else []
        )
        answers += [answer for answer in per_pool if answer is not None]
        merged = self._merge(answers)
        if merged is None:
            return None
        held, bound = self._rank_prefixes(merged[: len(keys)], chunks)
        probe_hit = min(held)
        if min(bound) != probe_hit:
            logger.debug(
                "[OFFLOAD-LOOKUP] lookup_id=%s chunks=%d: keys no pool answered "
                "decide the hit (%d to %d chunks); no answer",
                lookup_id,
                chunks,
                probe_hit,
                min(bound),
            )
            return None
        hit_chunks = self._gate_draft_rows(
            lookup_id, draft, probe_hit, merged[self._world * chunks : len(keys)]
        )
        if hit_chunks is None:
            return None
        image_codes = merged[len(keys) :]
        if use_probe:
            # Lease what the load reads: every rank's chunks [0, hit), and the
            # draft objects in [d0, hit).
            lease_keys = (
                self._rank_keys(hashes, 0, hit_chunks)
                + self._draft_keys(
                    hashes, range(draft.start, max(draft.start, hit_chunks))
                )
                + image_keys
            )
            leased = self._ask(lease_keys) if lease_keys else []
            if leased is None:
                return None
            if hit_chunks:
                rank_keys = self._world * hit_chunks
                hit_chunks = min(self._rank_prefixes(leased[:rank_keys], hit_chunks)[0])
                if draft and hit_chunks > draft.start:
                    # A draft object lost between the calls cuts the hit too.
                    cut = self._draft_cut(
                        range(draft.start, hit_chunks),
                        hit_chunks,
                        leased[rank_keys : len(lease_keys) - len(image_keys)],
                    )
                    hit_chunks = hit_chunks if cut is None else min(hit_chunks, cut)
            image_codes = leased[len(lease_keys) - len(image_keys) :]
        self._count_lookup(sum(present - probe_hit for present in held))
        # Every configured pool answered every key: a pool not asked, or one
        # that erred on a key, may hold what the merge calls absent.
        complete = len(pools) == len(self._pools) and all(
            answer is not None and min(answer, default=0) >= 0 for answer in per_pool
        )
        if complete and probe_hit < chunks:
            self._coevict_orphans(keys, chunks, probe_hit, held, pools, per_pool)
        hit = hit_chunks * self._chunk_tokens
        logger.debug(
            "[OFFLOAD-LOOKUP] lookup_id=%s chunks=%d keys=%d hit=%d probe_hit=%d "
            "elapsed_ms=%.2f",
            lookup_id,
            chunks,
            len(keys),
            hit,
            probe_hit * self._chunk_tokens,
            (time.perf_counter() - started) * 1000,
        )
        probe = self.image_probe
        if probe is not None and lookup_id is not None:
            self._keep_found_images(lookup_id, probe.present(images, image_codes))
        return hit

    def _coevict_orphans(
        self,
        keys: list[str],
        chunks: int,
        hit: int,
        held: list[int],
        pools: list[_PoolLookups],
        per_pool: list[list[int] | None],
    ) -> None:
        """Queue the removal of each pool's objects of chunks ``[hit, chunks)``.

        Only once every hole truncating the hit (the key of chunk ``hit`` on
        each rank whose run ends there) was first seen `_COEVICT_HOLE_GRACE_S`
        ago or earlier; a lookup with orphans remembers the holes it sees.
        """
        work = []
        for pool, codes in zip(pools, per_pool):
            orphans = [
                keys[rank * chunks + index]
                for rank in range(self._world)
                for index in range(hit, chunks)
                if codes[rank * chunks + index] == 1
            ]
            if orphans:
                work.append((pool, orphans))
        if not work:
            return
        now = time.monotonic()
        holes = [
            keys[rank * chunks + hit]
            for rank in range(self._world)
            if held[rank] == hit
        ]
        with self._coevict_lock:
            ripe = True
            for hole in holes:
                first = self._holes.setdefault(hole, now)
                ripe = ripe and now - first >= _COEVICT_HOLE_GRACE_S
            while len(self._holes) > _COEVICT_HOLES_CAP:
                self._holes.popitem(last=False)
            if not ripe:
                return
            for hole in holes:
                self._holes.pop(hole, None)
            if self._coevict_executor is None:
                self._coevict_executor = DaemonExecutor(
                    "mooncake-store-coevict", limit=_COEVICT_QUEUE_LIMIT
                )
            executor = self._coevict_executor
        for pool, orphans in work:
            if executor.submit(self._remove_orphans, pool, orphans) is None:
                with self._coevict_lock:
                    self.orphan_remove_skipped += len(orphans)

    def _remove_orphans(self, pool: _PoolLookups, orphans: list[str]) -> None:
        """Remove ``orphans`` from ``pool``, unforced; failures are counted and
        logged (at most once a minute), never raised.

        Runs on the removal worker, beside lookups on the same client. Mooncake
        allows that: the binding releases the GIL for ``batch_remove`` /
        ``batch_probe_key`` / ``batch_is_exist``, and each is one master RPC
        through ``MasterClient::invoke_batch_rpc``, which takes the shared
        coro_io client pool under a shared lock (``RpcClientPool::GetClientPool``)
        and counts in-flight calls atomically. No pool state of this class
        (pause, taint) is touched here."""
        client, failure = pool.client, None
        try:
            if client is None:
                raise RuntimeError("the pool's client is closed")
            codes = client.remove_many(orphans, force=False)
        except Exception as exc:  # noqa: BLE001  # best effort
            codes, failure = None, exc
        removed = sum(1 for code in codes or () if code == 0)
        failed = len(orphans) - removed
        with self._coevict_lock:
            self.orphan_removed += removed
            self.orphan_remove_failed += failed
            now = time.monotonic()
            warn = failed and now >= self._next_coevict_warning_at
            if warn:
                self._next_coevict_warning_at = now + _LOOKUP_WARNING_INTERVAL_S
        if not failed:
            return
        if codes is None:
            message = f"raised {failure!r}"
        else:
            first = next(code for code in codes if code != 0)
            message = f"refused {failed}, first {store_client.describe(first)}"
        (logger.warning if warn else logger.debug)(
            "Mooncake Store offload: removing %d orphan object(s) from the pool "
            "at %s %s; ignored",
            len(orphans),
            pool.pool.master,
            message,
        )

    # -- ATOM_STORE_MODE=incremental ----------------------------------------
    def remove_chunk_objects(self, digests: list[bytes], done: Any) -> bool:
        """Queue the removal of every rank's (and draft rank's) object of the
        chunks ``digests`` name, from every pool; False when the queue is full.

        One ``remove_many`` per pool on a background worker, unforced (an
        object under a read lease is refused and stays). ``done`` is called on
        the worker with ``(removed, refused, outcomes)``: the objects some pool
        removed, the keys a pool refused (any code but OBJECT_NOT_FOUND), and
        per digest "removed", "gone" (no pool held any of its objects),
        "retry" (one was refused for a lease or a transient failure:
        `_RETRYABLE_REMOVE_CODES`) or "failed" (refused otherwise).
        """
        joined = b"".join(digests)
        chunks = range(len(digests))
        keys = self._keys_by_rank(
            self._namespace, range(self._world), joined, chunks
        ) + self._draft_keys(joined, chunks)
        with self._coevict_lock:
            if self._incremental_executor is None:
                self._incremental_executor = DaemonExecutor(
                    "mooncake-store-incremental", limit=_INCREMENTAL_QUEUE_LIMIT
                )
            executor = self._incremental_executor
        return executor.submit(self._remove_everywhere, keys, digests, done) is not None

    def hold_hit(
        self, sid: str, seq: Any, hit: int, leased_at: float | None = None
    ) -> None:
        """Hold ``sid``'s Store hit of ``hit`` tokens (any thread).

        ``leased_at``: when its keys were last leased, if this call knows (a
        lookup does); a hold already there keeps its own otherwise, and a new
        one without it counts as unleased."""
        with self._held_lock:
            held = self.held_hits
            if held is None:
                return
            previous = held.get(sid)
            if previous is None or previous[0] is not seq:
                self.held_version += 1
                held[sid] = (seq, int(hit), time.monotonic(), leased_at or 0.0)
            else:
                last = previous[3] if leased_at is None else max(previous[3], leased_at)
                held[sid] = (seq, int(hit), previous[2], last)

    def mark_leased(self, sids, at: float) -> None:
        """The keys of `sids`' holds were (asked to be) leased at `at`."""
        with self._held_lock:
            held = self.held_hits
            if held is None:
                return
            for sid in sids:
                entry = held.get(sid)
                if entry is not None:
                    held[sid] = (*entry[:3], max(entry[3], at))

    def release_hit(self, sid: str) -> None:
        with self._held_lock:
            if self.held_hits is not None and self.held_hits.pop(sid, None):
                self.held_version += 1

    def held_snapshot(self) -> list[tuple]:
        """``(sid, seq, hit, held_at, leased_at)`` of every held hit."""
        with self._held_lock:
            return [(sid, *entry) for sid, entry in (self.held_hits or {}).items()]

    def keepalive_async(self, ranges: list[tuple], done: Any) -> bool:
        """Renew the read leases of every rank's chunks of each ``(seq, start,
        end)`` token range, on every pool, on a background worker of its own:
        the keys are built there, then one ``batch_is_exist`` per pool (split
        by the client), no pool state touched. ``done(rpcs, keys, ms)`` is
        called on the worker. False while the previous round is still queued.
        """
        return (
            self._renewal_executor("keepalive").submit(self._keepalive, ranges, done)
            is not None
        )

    def renew_before_load_async(self, ranges: list[tuple], done: Any) -> bool:
        """`keepalive_async` for the loads a step dispatched, on its own worker
        so it never waits behind a keepalive round."""
        return (
            self._renewal_executor("preload").submit(self._keepalive, ranges, done)
            is not None
        )

    def _renewal_executor(self, kind: str) -> DaemonExecutor:
        with self._coevict_lock:
            executor = self._keepalive_executors.get(kind)
            if executor is None:
                executor = self._keepalive_executors[kind] = DaemonExecutor(
                    f"mooncake-store-{kind}", limit=1 if kind == "keepalive" else 8
                )
            return executor

    def probe_digests_async(self, digests: list[bytes], done: Any) -> bool:
        """Probe every rank's object of each chunk `digests` names, without a
        lease (``batch_probe_key``: the eviction order is untouched), off this
        thread: ``done(codes)``, per chunk 1 all present, 0 one absent, None
        unanswered. False (nothing asked) without probe support."""
        if not self._pools_can_probe():
            return False

        def run() -> None:
            world = self._world
            prefixes = [
                rank_key_prefix(self._namespace, r, world) for r in range(world)
            ]
            keys = [prefix + digest.hex() for digest in digests for prefix in prefixes]
            try:
                merged = self._ask(keys, method="probe")
            except Exception:  # noqa: BLE001  # log-only
                merged = None
            codes = []
            for index in range(len(digests)):
                column = (
                    [None] * world
                    if merged is None
                    else merged[index * world : (index + 1) * world]
                )
                code = self._code(column)
                codes.append(1 if code == PRESENT else 0 if code == ABSENT else None)
            done(codes)

        return self._renewal_executor("overlap").submit(run) is not None

    def touch_digests_async(self, digests: list[bytes], done: Any) -> bool:
        """ATOM_STORE_TOUCH_ON_EVICT: a leasing ``batch_is_exist`` on every
        rank's and draft rank's object of each chunk `digests` names, on every
        pool, off this thread, at most ATOM_STORE_LEASE_BATCH_KEYS keys a
        call: the master's eviction rank of each is "now", as a full-mode
        lookup's reuse leaves it. ``done(keys, rpcs)``. False: not submitted."""

        def run() -> None:
            world = self._world
            prefixes = [
                rank_key_prefix(self._namespace, r, world) for r in range(world)
            ]
            draft = draft_namespace(self._namespace)
            prefixes += [rank_key_prefix(draft, r, world) for r in self.draft_ranks]
            keys = [prefix + digest.hex() for digest in digests for prefix in prefixes]
            batch = max(1, int(envs.ATOM_STORE_LEASE_BATCH_KEYS))
            rpcs = 0
            for start in range(0, len(keys), batch):
                try:
                    self._ask(keys[start : start + batch])
                except Exception:  # a touch is best effort
                    logger.debug("Store touch failed", exc_info=True)
                rpcs += 1
            done(len(keys), rpcs)

        return self._renewal_executor("touch").submit(run) is not None

    def keepalive_verified_async(self, ranges: list[tuple], done: Any) -> bool:
        """`keepalive_async` that says, per ``(sid, seq, start, end)`` range,
        what each renewal found (ATOM_STORE_SHARED_LEASES): ``done(rpcs,
        keys, ms, at, results)``, ``at`` the renewal's start (monotonic) and
        per range ``(sid, seq, first, run, last, verdict)`` in chunks:
        ``ok`` (every key present: ``run == last``), ``cut`` (chunk ``run``
        answered absent) or ``unknown`` (chunk ``run`` unanswered, none
        absent before it). At most ATOM_STORE_LEASE_BATCH_KEYS keys a call."""
        return (
            self._renewal_executor("keepalive").submit(
                self._keepalive_verified, ranges, done
            )
            is not None
        )

    def _keepalive_verified(self, ranges: list[tuple], done: Any) -> None:
        started = time.perf_counter()
        at = time.monotonic()
        chunk_tokens = self._chunk_tokens
        layout, keys = [], []
        for sid, seq, start, end in ranges:
            hashes = prompt_chunk_hashes(seq, chunk_tokens)
            first = int(start) // chunk_tokens
            last = min(int(end) // chunk_tokens, len(hashes) // DIGEST_BYTES)
            if first >= last:
                continue
            rank_keys = self._rank_keys(hashes, first, last)
            window = self._draft_range(seq, last)
            draft = range(max(first, window.start), max(first, window.stop))
            layout.append((sid, seq, first, last, len(keys), draft))
            keys += rank_keys + self._draft_keys(hashes, draft)
        batch = max(1, int(envs.ATOM_STORE_LEASE_BATCH_KEYS))
        codes: list = []
        rpcs = 0
        for offset in range(0, len(keys), batch):
            part = keys[offset : offset + batch]
            try:
                merged = self._ask(part)
            except Exception as exc:  # noqa: BLE001  # best effort: unknown
                logger.debug("Mooncake Store offload: renewal raised %r", exc)
                merged = None
            rpcs += 1
            codes += merged if merged is not None else [None] * len(part)
        world = self._world
        results = []
        for sid, seq, first, last, offset, draft in layout:
            count = last - first
            mine = codes[
                offset : offset + world * count + len(draft) * len(self.draft_ranks)
            ]
            draft_codes = mine[world * count :]
            run, verdict = last, "ok"
            for index in range(first, last):
                column = [mine[rank * count + index - first] for rank in range(world)]
                if index in draft:
                    column += draft_codes[index - draft.start :: len(draft)]
                code = self._code(column)
                if code == PRESENT:
                    continue
                run, verdict = index, ("cut" if code == ABSENT else "unknown")
                break
            results.append((sid, seq, first, run, last, verdict))
        done(rpcs, len(keys), (time.perf_counter() - started) * 1000, at, results)

    def _keepalive(self, ranges: list[tuple], done: Any) -> None:
        started = time.perf_counter()
        keys = list(
            dict.fromkeys(
                key
                for seq, start, end in ranges
                for key in self.renew_key_snapshot(seq, start, end)
            )
        )
        rpcs = 0
        for pool in self._pools if keys else ():
            client = pool.client
            if client is None or pool.tainted:
                continue
            try:
                client.exists(keys)
                rpcs += 1
            except Exception as exc:  # noqa: BLE001  # best effort
                logger.debug(
                    "Mooncake Store offload: lease renewal of %d keys on %s "
                    "raised %r",
                    len(keys),
                    pool.pool.master,
                    exc,
                )
        done(rpcs, len(keys), (time.perf_counter() - started) * 1000)

    def _remove_everywhere(self, keys: list[str], digests: list[bytes], done) -> None:
        removed = refused = 0
        # Per key, every answering pool's code; a pool that raised answers
        # RPC_FAIL for each key (transient: retried).
        codes_of: list[list[int]] = [[] for _ in keys]
        for pool in self._pools:
            client = pool.client
            if client is None or pool.tainted:
                continue
            try:
                codes = [int(code) for code in client.remove_many(keys, force=False)]
            except Exception as exc:  # noqa: BLE001  # best effort
                logger.debug(
                    "Mooncake Store offload: incremental removal of %d keys from "
                    "%s raised %r",
                    len(keys),
                    pool.pool.master,
                    exc,
                )
                codes = [store_client.RPC_FAIL] * len(keys)
            for answers, code in zip(codes_of, codes):
                answers.append(code)
            removed += sum(1 for code in codes if code == 0)
            refused += sum(
                1 for code in codes if code not in (0, store_client.OBJECT_NOT_FOUND)
            )
        # Keys are rank-major over the digests (`_keys_by_rank`).
        count = len(digests)
        verdicts: list[set[str]] = [set() for _ in digests]
        for index, answers in enumerate(codes_of):
            verdict = verdicts[index % count]
            for code in answers:
                if code == 0:
                    verdict.add("removed")
                elif code in _RETRYABLE_REMOVE_CODES:
                    verdict.add("retry")
                elif code != store_client.OBJECT_NOT_FOUND:
                    verdict.add("failed")
        outcomes = {}
        for digest, verdict in zip(digests, verdicts):
            for outcome in ("retry", "failed", "removed"):
                if outcome in verdict:
                    break
            else:
                outcome = "gone"
            outcomes[digest] = outcome
        done(removed, refused, outcomes)

    def _count_lookup(self, stranded: int) -> None:
        logged_at = self._next_stats_at
        super()._count_lookup(stranded)
        if self._coevict and self._next_stats_at != logged_at:
            with self._coevict_lock:
                counts = (
                    self.orphan_removed,
                    self.orphan_remove_failed,
                    self.orphan_remove_skipped,
                )
            logger.info(
                "[OFFLOAD-LOOKUP-STATS] orphan_removed=%d orphan_remove_failed=%d "
                "orphan_remove_skipped=%d",
                *counts,
            )

    def take_found_images(self, lookup_id: str) -> list[int]:
        """The state images `lookup_id`'s last lookup found, once."""
        with self._found_lock:
            return self._found_images.pop(lookup_id, [])

    def renew(self, seq: Any, start: int, end: int) -> int:
        """Renew the read leases of every rank's chunks in tokens ``[start, end)``,
        and of the draft objects the load reads, ``[max(start, d0), end)``.

        Right before a load reads them: the leases of the lookup behind it may
        have run out while the request waited for KV blocks. Returns how many
        of those objects some pool holds; the load goes ahead whatever the
        answer, and its all-or-nothing get fails on a chunk the Store lost.
        A pool that fails is paused as after a lookup.
        """
        hashes = prompt_chunk_hashes(seq, self._chunk_tokens)
        first = int(start) // self._chunk_tokens
        last = min(int(end) // self._chunk_tokens, len(hashes) // DIGEST_BYTES)
        pools = self._pools_to_ask() if first < last else []
        if not pools:
            return 0
        keys = self._rank_keys(hashes, first, last)
        d0 = self._draft_range(seq, last).start
        keys += self._draft_keys(hashes, range(max(first, d0), last))
        answers = [a for a in self._exists_on(pools, keys) if a is not None]
        return sum(1 for codes in zip(*answers) if 1 in codes)

    def lease_run(self, seq: Any, first: int, last: int) -> int | None:
        """Lease every rank's chunks ``[first, last)`` of ``seq`` (and the
        draft objects of those in the draft read window) now, on this thread,
        and return the chunk at which the run every rank holds from ``first``
        ends. None when no pool answered, or keys none answered end the run.
        """
        hashes = prompt_chunk_hashes(seq, self._chunk_tokens)
        last = min(int(last), len(hashes) // DIGEST_BYTES)
        first = int(first)
        if first >= last:
            return first
        chunks = last - first
        keys = self._rank_keys(hashes, first, last)
        window = self._draft_range(seq, last)
        draft = range(max(first, window.start), window.stop)
        merged = self._ask(keys + self._draft_keys(hashes, draft))
        if merged is None:
            return None
        world = self._world
        draft_codes = merged[world * chunks :]
        for index in range(first, last):
            codes = [merged[rank * chunks + index - first] for rank in range(world)]
            if index in draft:
                codes += draft_codes[index - draft.start :: len(draft)]
            code = self._code(codes)
            if code == UNKNOWN:
                return None
            if code != PRESENT:
                return index
        return last

    # The two below serve only the asynchronous renewal (ATOM_STORE_ASYNC_RENEW).
    def renew_key_snapshot(self, seq: Any, start: int, end: int) -> tuple[str, ...]:
        """Snapshot keys on the scheduler thread before background renewal."""
        # `renew`'s range math, repeated so that `renew` stays main's code.
        hashes = prompt_chunk_hashes(seq, self._chunk_tokens)
        first = int(start) // self._chunk_tokens
        last = min(int(end) // self._chunk_tokens, len(hashes) // DIGEST_BYTES)
        keys = self._rank_keys(hashes, first, last)
        d0 = self._draft_range(seq, last).start
        return tuple(keys + self._draft_keys(hashes, range(max(first, d0), last)))

    def renew_keys(self, keys: tuple[str, ...]) -> int:
        answers = self._ask(list(keys)) if keys else None
        return sum(1 for code in answers or () if code == 1)

    def clear_lookup_status(self, lookup_id: str) -> None:
        """Nothing to release: a Store read lease expires by itself."""

    def close(self) -> None:
        """Stop the pool workers; one inside a hung RPC is a daemon thread."""
        for pool in self._pools:
            if pool.executor is not None:
                pool.executor.shutdown()
        if self._coevict_executor is not None:
            self._coevict_executor.shutdown()
        if self._incremental_executor is not None:
            self._incremental_executor.shutdown()
        for executor in self._keepalive_executors.values():
            executor.shutdown()

    def _ask(self, keys: list[str], method: str = "exists") -> list[int | None] | None:
        """Per key: 1 if a pool holds it, 0 if a pool answered and none holds
        it, None if no pool answered. None when no pool answered any key.
        """
        answers: list[list[int]] = []
        if any(pool.tainted for pool in self._pools):
            answers.append([0] * len(keys))
        pools = self._pools_to_ask()
        if pools:
            asked = (
                self._exists_on(pools, keys)
                if method == "exists"
                else self._exists_on(pools, keys, method=method)
            )
            answers += [answer for answer in asked if answer is not None]
        return self._merge(answers)

    @staticmethod
    def _merge(answers: list[list[int]]) -> list[int | None] | None:
        """`_ask`'s merge of per-pool codes; None when no pool answered."""
        if not answers:
            return None
        merged: list[int | None] = []
        for codes in zip(*answers):
            if 1 in codes:
                merged.append(1)
            elif 0 in codes:
                merged.append(0)
            else:
                merged.append(None)
        if all(code is None for code in merged):
            return None
        return merged

    def _pools_to_ask(self) -> list[_PoolLookups]:
        """The pools neither tainted nor paused, each connected, connecting
        those not yet."""
        now = time.monotonic()
        return [
            pool
            for pool in self._pools
            if not pool.tainted
            and now >= pool.paused_until
            and (pool.client is not None or self._connect(pool))
        ]

    def _exists_on(
        self, pools: list[_PoolLookups], keys: list[str], method: str = "exists"
    ) -> list[list[int] | None]:
        """Each pool's codes for ``keys``, concurrently.

        None for a pool that raised or could not say whether it carries the
        taint marker, and all 0 for one that does. A pool that raised or
        answered an error is paused (`_pause`). ``method`` is the client's
        ``exists`` (leasing) or ``probe`` (no lease).
        """
        asked = [STORE_TAINT_KEY, *keys]
        asked_at = time.monotonic()
        futures = (
            [
                pool.executor.submit(getattr(pool.client, method), asked)
                for pool in pools
            ]
            if all(pool.executor is not None for pool in pools)
            else None
        )
        answers: list[list[int] | None] = []
        for index, pool in enumerate(pools):
            try:
                taint, *codes = (
                    futures[index].result()
                    if futures is not None
                    else getattr(pool.client, method)(asked)
                )
            except Exception as exc:  # noqa: BLE001  # the pool is not asked a while
                self._warn(
                    pool,
                    "the Store pool at %s failed a lookup of %d keys; it is not "
                    "asked for %.0fs",
                    pool.pool.master,
                    len(keys),
                    self._pause(pool, _LOOKUP_BACKOFF_S, asked_at),
                    exc_info=exc,
                )
                answers.append(None)
                continue
            if taint == 1:
                pool.tainted = True
                logger.error(
                    "Mooncake Store offload: the Store pool at %s carries the "
                    "taint marker %s: a put a worker gave up on may still write "
                    "memory the Store has since given to other objects. Lookups "
                    "count nothing it holds from now on, so no load reads it; "
                    "restart the Store, then this engine, to load from it again",
                    pool.pool.master,
                    STORE_TAINT_KEY,
                )
                answers.append([0] * len(keys))
                continue
            errors = [code for code in (taint, *codes) if code < 0]
            if errors:
                self._warn(
                    pool,
                    "the Store pool at %s got %d error(s) for %d keys, first %s; "
                    "it is not asked for %.0fs",
                    pool.pool.master,
                    len(errors),
                    len(asked),
                    store_client.describe(errors[0]),
                    self._pause(pool, _LOOKUP_BACKOFF_S, asked_at),
                )
            # A pool that cannot say whether it carries the marker answers
            # nothing: what it holds may be what a late write reached.
            answers.append(None if taint < 0 else codes)
        return answers

    @staticmethod
    def _pause(pool: _PoolLookups, floor_s: float, since: float) -> float:
        """Pause ``pool`` after a failed call that started at ``since``.

        For ``floor_s`` or `_LOOKUP_BACKOFF_FACTOR` times as long as the call
        blocked, whichever is longer, counted from now: a failed setup can
        return minutes after it started, and a pause counted from before it
        would already be over. Returns the seconds paused.
        """
        now = time.monotonic()
        pause = max(floor_s, _LOOKUP_BACKOFF_FACTOR * (now - since))
        pool.paused_until = now + pause
        return pause

    def _connect(self, pool: _PoolLookups) -> bool:
        """Open ``pool``'s client; on failure pause it and return False."""
        started = time.monotonic()
        try:
            # Lookups are master RPCs only; tcp needs no NIC of its own.
            pool.client = store_client.MooncakeStoreClient(
                local_hostname=self._cfg.local_hostname,
                metadata_server=pool.pool.metadata,
                master_server_addr=pool.pool.master,
                protocol="tcp",
                rdma_devices="",
            )
        except Exception:
            pause = self._pause(pool, _RECONNECT_INTERVAL_S, started)
            logger.warning(
                "Mooncake Store offload: the scheduler cannot reach the Store "
                "pool at %s; lookups do not ask it for the next %.0fs",
                pool.pool.master,
                pause,
                exc_info=True,
            )
            return False
        logger.info(
            "Mooncake Store offload: scheduler lookups use %s", pool.pool.master
        )
        return True

    def _warn(
        self, pool: _PoolLookups, message: str, *args: Any, exc_info: Any = None
    ) -> None:
        """At most one warning per pool and `_LOOKUP_WARNING_INTERVAL_S`."""
        now = time.monotonic()
        if now < self._next_warning_at.get(pool.pool.master, 0.0):
            logger.debug("Mooncake Store offload: " + message, *args)
            return
        self._next_warning_at[pool.pool.master] = now + _LOOKUP_WARNING_INTERVAL_S
        logger.warning("Mooncake Store offload: " + message, *args, exc_info=exc_info)


class MooncakeStoreOffloadScheduler(StoreIncrementalMixin, KVStoreOffloadScheduler):
    """Chunked offload scheduling with the Mooncake Store as the tier."""

    LABEL = "Mooncake Store offload"
    # It answers `lookup_ready`, so the scheduler may start its loads early.
    supports_early_load = True
    # Whether a load may park on its lease renewal (`ATOM_STORE_ASYNC_RENEW`).
    supports_async_renew = True

    def __init__(self, config: Any) -> None:
        kvc = getattr(config, "kv_transfer_config", {}) or {}
        validated_kv_role(kvc)
        cfg = parse_mooncake_store_config(kvc)
        check_engine_compatibility(cfg, config)
        require_monotonic_clock_id()
        world = offcfg.lmcache_replica_world_size(config)
        namespace = store_namespace(config, cfg.chunk_tokens)
        # time.monotonic() of each request's last lookup; see `_ensure_lookup_pin`.
        self._looked_up_at: dict[str, float] = {}
        self._async_renew = envs.ATOM_STORE_ASYNC_RENEW and self.supports_async_renew
        if envs.ATOM_STORE_ASYNC_RENEW and not self._async_renew:
            logger.warning(
                "%s: ATOM_STORE_ASYNC_RENEW is off, renewing synchronously",
                self.LABEL,
            )
        self.cancels_undispatched_loads = self._async_renew
        store_lookup = _StoreLookup(
            cfg,
            namespace=namespace,
            world=world,
            chunk_tokens=cfg.chunk_tokens,
            draft_window=store_draft_window(config),
            draft_ranks=draft_ranks(config),
        )
        if store_lookup.draft_window is not None:
            logger.info(
                "Mooncake Store draft window split: window=%d draft_ranks=%s",
                store_lookup.draft_window.window,
                list(store_lookup.draft_ranks),
            )
        super().__init__(
            config,
            store_cfg=cfg,
            namespace=namespace,
            world=world,
            lookup_client=AsyncStoreLookup(store_lookup),
            endpoint="masters=" + ",".join(pool.master for pool in cfg.store_masters()),
            store_lookup=store_lookup,
        )
        if self._async_renew:
            # Bound only with the flag: without it these are the class's.
            self._pending_loads: dict[str, Any] = {}
            self._renew_before_load = self._renew_before_load_async
            self._clear_pending_load = self._clear_pending_load_async
            self.build_connector_meta = self._build_connector_meta_async
            self.has_pending_work = self._has_pending_work_async
        # The Store reads whole chunks into fresh blocks, so an HBM hit that
        # ends inside a chunk is lowered to the chunk floor
        # (`BlockManager.lower_hit_to_chunk`). The registry holds the flag, one
        # source for this and the DP router's tier profile.
        self.lowers_hbm_hit_to_chunk = KVConnectorFactory.lowers_hbm_hit_to_chunk(
            "mooncake_store"
        )
        # ATOM_STORE_MODE (`incremental.StoreIncrementalMixin`); validated here,
        # inert in `full` mode.
        self._init_store_incremental()
        # ATOM_STORE_JOURNEY_LOG: log-only request and eviction joins.
        self._journey = None
        if envs.ATOM_STORE_JOURNEY_LOG and self._do_load:
            label = envs.ATOM_STORE_COORDINATOR_MEMBER or f"pid{os.getpid()}"
            self._journey = StoreJourney(str(label))
            if self._block_manager is not None:
                self._journey_bind(self._block_manager)

    def offer_lookups(self, seqs):
        # Called on arrival after tokenization, before admission/prefill.
        if not self._do_load:
            return
        offered = 0
        for seq in seqs:
            if self._journey is not None:
                self._journey_arrived(seq)
            # Not a request that left WAITING meanwhile, and a bounded number per
            # arrival batch: the rest reach their lookup through the scheduler's
            # own prefetch (`prefetch_lookups`), as the queue drains.
            if offered >= _MAX_OFFERS_PER_BATCH:
                break
            if self._lookup_wanted(seq) and self._lookup_client.submit_if(
                seq, str(seq.id), lambda seq=seq: seq.status == SequenceStatus.WAITING
            ):
                offered += 1

    def _lookup_wanted(self, seq: Any) -> bool:
        if self._journey is not None:
            self._journey_arrived(seq)
        wanted = super()._lookup_wanted(seq)
        if wanted and self._store_lookup.floor_probe:
            # Every lookup path asks this right before it submits or asks.
            seq._store_probe_floor = self._probe_floor_tokens(seq)
        return wanted

    def _probe_floor_tokens(self, seq: Any) -> int:
        """ATOM_STORE_FLOOR_PROBE: `seq`'s HBM prefix as the admission walk
        finds it now, floored to a chunk; the lookup asks nothing below it.
        Admission's own floor is at most this (gates, chunk lowering), or
        lower when HBM evicts meanwhile: chunks between are then unknown, and
        neither loaded nor counted (`floor_below_probe`)."""
        manager = self._block_manager
        if manager is None or not hasattr(manager, "hbm_prefix_tokens"):
            return 0
        return self._chunk_floor(int(manager.hbm_prefix_tokens(seq)))

    def _lookup_starting(self, sid: str) -> None:
        # Stamped before asking: the lease runs from the master's answer.
        self._looked_up_at[sid] = time.monotonic()

    def _fresh_tier_lookup(self, seq: Any, sid: str) -> int | None:
        hit = super()._fresh_tier_lookup(seq, sid)
        # An answer the asynchronous lookup took earlier is as old as its query.
        started = self._lookup_client.query_started(sid)
        if started is not None and started < self._looked_up_at.get(sid, started):
            self._looked_up_at[sid] = started
        return hit

    def _ensure_lookup_pin(
        self, seq: Any, sid: str, spec: LoadSpec
    ) -> bool | LookupPinStatus:
        """Renew the read leases of what a load reads; the load always goes ahead.

        The base trusts a hit it still holds from this request's lookup, a
        live pin for LMCache. A Store lookup holds its chunks only for its
        read lease, which a request waiting for KV blocks outlives, so for a
        hit older than ``_LOOKUP_REUSE_S``, or one answered from the memo, the
        chunks the load reads, ``[hbm, transfer_end)`` of every rank, are asked
        for again: that renews their leases right before the get.

        The answer does not decide the load. The engine parked the request
        when it admitted it, before this dispatch, and only the load's report
        wakes it: a load dropped here would leave it parked for good, holding
        its KV blocks and a ``max_num_seqs`` slot. A prefix evicted meanwhile
        fails the worker's all-or-nothing get instead, and the request prefills
        once that failure reports (``load_failed``).
        """
        if self._incremental:
            # The lease keepalive holds it; renewed off this thread.
            return self._incr_ensure_lookup_pin(seq, sid, spec)
        looked_up_at = self._looked_up_at.get(sid)
        pending = self._lookup_results.get(sid)
        if (
            pending is not None
            and pending[0] is seq
            and looked_up_at is not None
            and time.monotonic() - looked_up_at <= _LOOKUP_REUSE_S
        ):
            return True
        start = int(spec.hbm_cached_tokens)
        end = int(
            spec.lmcache_cached_tokens
            if spec.transfer_end_tokens is None
            else spec.transfer_end_tokens
        )
        return self._renew_before_load(seq, sid, start, end)

    def _renew_before_load(self, seq: Any, sid: str, start: int, end: int) -> bool:
        """Renew the leases of tokens ``[start, end)`` now, on this thread.

        With ``ATOM_STORE_ASYNC_RENEW`` ``__init__`` binds
        ``_renew_before_load_async`` instead.
        """
        held = self._lookup_client.renew(seq, start, end)
        logger.debug(
            "[OFFLOAD-LOOKUP] seq=%s renewed the leases of tokens [%d, %d): the "
            "Store holds %d of their objects; dispatched whatever it holds",
            seq.id,
            start,
            end,
            held,
        )
        return True

    def _clear_pending_load(self, sid: str) -> None:
        super()._clear_pending_load(sid)
        self._looked_up_at.pop(sid, None)

    def _renew_before_load_async(
        self, seq: Any, sid: str, start: int, end: int
    ) -> bool | LookupPinStatus:
        """`_renew_before_load` with ``ATOM_STORE_ASYNC_RENEW`` (bound in ``__init__``).

        The renewal runs on the renewal executor
        (``AsyncStoreLookup.renew_async``). While it has not finished and was
        submitted less than its timeout ago (queued or running) the load stays
        parked and is retried next step (``PENDING``), so its GET goes out one
        or more steps later than on the synchronous path. A fresh hit (the
        caller returns before this), a rejected submission, or a new submission while an earlier renewal is
        still stuck (``renewal_busy``) dispatches in the same step; a renewal
        already queued behind a hung RPC stays parked until its own timeout.
        ``renew_parked`` counts the polls while parked (the idle drain polls
        every 1 ms, so it is not a step count). Any other outcome (finished,
        timed out, error, cancelled, rejected, busy) dispatches the get exactly
        as the synchronous path does (zero held keys included: the get
        validates residency); each fallback reason is counted as
        ``renew_fallback_<reason>``. Cancellation before dispatch retires the
        renewal and the reservation without worker work. Once dispatch has
        handed the blocks to workers, cleanup waits for their terminal report
        so it cannot release blocks still used by DMA.
        """
        # The keys of `[start, end)` never change for one request: they are
        # built only when the renewal is submitted, not on each retry.
        state = self._lookup_client.renew_async(
            sid,
            (start, end),
            functools.partial(
                self._lookup_client.backend.renew_key_snapshot, seq, start, end
            ),
        )
        if state == "pending":
            self._perf_bump("renew_parked")
            return LookupPinStatus.PENDING
        if state != "ready":
            self._perf_bump(f"renew_fallback_{state}")
            n = self._perf_counters[f"renew_fallback_{state}"]
            # The lookup logs an "error" itself, at most once a minute; the
            # counter counts every one.
            if state != "error" and (n == 1 or n % 100 == 0):
                logger.warning(
                    "Mooncake Store renewal for %s: %s; dispatching the load "
                    "anyway (%d so far)",
                    sid,
                    state,
                    n,
                )
        return True

    def _build_connector_meta_async(self):
        """The class's build, then the loads left ``PENDING`` wait for the next.

        ``_reqs_need_recv`` is emptied by every build; a load whose renewal has
        not finished is put back, so it keeps reporting work
        (``has_pending_work``) and is retried on the next build.
        """
        self._pending_loads.clear()
        meta = type(self).build_connector_meta(self)
        if self._pending_loads:
            self._reqs_need_recv.update(self._pending_loads)
            self._pending_loads.clear()
        return meta

    def _has_pending_work_async(self) -> bool:
        """The class's, plus loads handed to workers and not yet reported.

        With the flag a parked load's GET can go out from an idle or shutdown
        drain build; it leaves `_reqs_need_recv` then, so without this the
        drain could stop polling before the load's terminal report.
        """
        return type(self).has_pending_work(self) or bool(self._active_load_operations)

    def _clear_pending_load_async(self, sid: str) -> None:
        self._lookup_client.cancel_renewal(sid)
        type(self)._clear_pending_load(self, sid)

    def cancel_undispatched_load(self, seq: Any) -> bool:
        sid = str(seq.id)
        if (
            self._load_lifecycles.get(sid) is not seq
            or self._reqs_need_recv.get(sid) is not seq
        ):
            return False
        # Workers never got this load: `build_connector_meta` drops a load
        # from `_reqs_need_recv` in the same call that hands it to workers, so
        # one still there is undispatched. A running renewal retains immutable
        # keys, not these blocks.
        self.cancel_pending_load(seq)
        return True


__all__ = [
    "MooncakeStoreOffloadScheduler",
    "monotonic_clock_id",
    "prompt_chunk_hashes",
    "require_monotonic_clock_id",
]
