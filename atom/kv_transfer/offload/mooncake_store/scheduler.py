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
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from itertools import chain
from typing import Any

from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
from atom.kv_transfer.offload import config as offcfg
from atom.kv_transfer.offload._offload_common import validated_kv_role
from atom.kv_transfer.offload.kv_store import scheduler as _store_scheduler
from atom.kv_transfer.offload.kv_store.scheduler import (  # noqa: F401  # re-exported
    _LOOKUP_STATS_INTERVAL_S,
    _SAVE_RETRY_MAX_S,
    LOOKUP_BACKOFF_S,
    LOOKUP_RECONNECT_INTERVAL_S,
    LOOKUP_WARNING_INTERVAL_S,
    KVStoreOffloadScheduler,
    LookupWarnings,
    StoreLookupBase,
    monotonic_clock_id,
    pause_lookups,
    prompt_chunk_hashes,
    tail_chunk_hashes,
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
)
from atom.kv_transfer.offload.mooncake_store.keys import (
    DIGEST_BYTES,
    STORE_TAINT_KEY,
    chunk_digest,
    store_namespace,
    tail_digest,
)
from atom.model_engine.sequence import SequenceStatus
from atom.utils import envs

logger = logging.getLogger("atom")

# Lookups pause a pool after a failed call (`pause_lookups`): Mooncake's setup
# holds the GIL and retries a master that does not answer for minutes, a
# master that is down holds each call for seconds, a hung one for coro_rpc's
# 30 s request timeout.
# A hit older than this is looked up again right before its load is
# dispatched. Only the lookup's read lease (10 s by default) keeps the chunks
# from eviction, and a request can wait far longer than that for KV blocks.
_LOOKUP_REUSE_S = 1.0
# mooncake_store.ask_home_pool: objects of a rank found in one pool only before that
# pool alone is asked for the rank's keys, and how often every pool is asked again
# all the same.
_HOME_AFTER = 256
_ASK_ALL_EVERY = 64
# Store lookups an arrival batch may queue at once (`offer_lookups`).
_MAX_OFFERS_PER_BATCH = 64
# ATOM_STORE_COEVICT_ORPHANS: seconds a truncating hole must have been seen
# before the rank objects past it are removed. A slower PP stage still writing
# that chunk is not a hole: saves put a prompt's chunks tail first, and a failed
# save is retried after at most `_SAVE_RETRY_MAX_S`, so the grace outlasts that
# pause plus a put. A premature removal costs only a re-put by the next prefill
# of the prefix, which checks each rank's chunks again before it puts.
_COEVICT_HOLE_GRACE_S = _SAVE_RETRY_MAX_S + 5.0
# A hole not seen by any lookup for longer than this is treated as new again.
_COEVICT_HOLE_STALE_S = 2 * _COEVICT_HOLE_GRACE_S
# Holes remembered for that grace, oldest dropped first.
_COEVICT_HOLES_CAP = 4096
# Orphan removals queued at once on the removal worker; more are skipped.
_COEVICT_QUEUE_LIMIT = 64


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


# ATOM_STORE_IMAGE_PROBE_LASTHIT over several pools: images a lookup tries to
# lease whole, deepest first.
_IMAGE_LEASE_TRIES = 2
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
    never makes a hit longer.

    With ``mooncake_store.ask_home_pool`` every pool is asked for a rank's keys
    only until `_HOME_AFTER` of its objects were found, all in one pool; then
    that one alone is, and every pool again in one call of `_ASK_ALL_EVERY`
    (`_ask_homes`). With a pool for each of eight ranks this asks an eighth of
    the keys, on threads that share the interpreter with the scheduler. A rank
    whose home cannot be asked is asked of the others.

    Each call also asks for the Store's taint marker (:mod:`.taint`). A pool
    that carries it holds nothing from then on, for this scheduler's life, and
    is not asked again; one that cannot say whether it does answers nothing.

    A pool's Store client is opened on the first lookup that asks it, not at
    construction: every PP stage builds a scheduler, and only the head ever
    schedules. A pool the scheduler cannot reach, or that fails a lookup, is
    not asked for a while (``LOOKUP_RECONNECT_INTERVAL_S``, ``LOOKUP_BACKOFF_S``).
    """

    def __init__(
        self,
        cfg: MooncakeStoreOffloadConfig,
        *,
        namespace: str,
        world: int,
        chunk_tokens: int,
        ask_home_pool: bool = False,
    ) -> None:
        super().__init__(namespace=namespace, world=world, chunk_tokens=chunk_tokens)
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
        self._warnings = LookupWarnings("Mooncake Store offload")
        # A state tier's images, asked in the same RPC as the chunks
        # (`state_tier.StoreImageProbe`), found ones kept by lookup id.
        self.image_probe = None
        # `_ask_homes`: whether it is on; per rank, the objects found in each
        # pool (its place in `_pools`) while every pool was asked; the calls so
        # far. One call at a time comes here (`AsyncStoreLookup.backend_slot`).
        self._asks_homes = ask_home_pool and len(self._pools) > 1
        self._found_in: dict[int, dict[int, int]] = {}
        self._calls = 0
        self._found_images: OrderedDict[str, list[int]] = OrderedDict()
        self._found_lock = threading.Lock()
        # ATOM_STORE_COEVICT_ORPHANS (`_lookup_coevict`).
        self._coevict = bool(envs.ATOM_STORE_COEVICT_ORPHANS)
        self._coevict_lock = threading.Lock()
        self._coevict_executor: DaemonExecutor | None = None
        self._coevict_refused = False
        # ATOM_STORE_IMAGE_PROBE_LASTHIT (`_lease_deepest_image`).
        self._image_lasthit = bool(envs.ATOM_STORE_IMAGE_PROBE_LASTHIT)
        self.image_probes = 0
        self.image_keys_leased = 0
        self.image_fallbacks = 0
        # ATOM_STORE_PROMPT_TAIL: the hash block a tail ends on, 0 for off (set
        # by the state tier's scheduler); tail asks, tails found, their tokens.
        self.prompt_tail_block = 0
        self.tail_probes = 0
        self.tail_hits = 0
        self.tail_tokens = 0
        # Hole key -> (first, last) time.monotonic() it was seen truncating a hit.
        self._holes: OrderedDict[str, tuple[float, float]] = OrderedDict()
        self._next_coevict_warning_at = 0.0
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
        if self._image_lasthit:
            logger.info(
                "Mooncake Store offload: ATOM_STORE_IMAGE_PROBE_LASTHIT on: state "
                "images are asked after the KV hit, and only the deepest one "
                "within it is leased"
            )
        if self._asks_homes:
            logger.info(
                "Mooncake Store offload: mooncake_store.ask_home_pool on: a rank "
                "found in one of the %d pools only is asked of that pool alone",
                len(self._pools),
            )

    def lookup(self, seq: Any, lookup_id: str | None = None) -> int | None:
        """Tokens of ``seq``'s prompt prefix the Store holds on every rank:
        whole chunks (`_lookup_chunks`), then a tail object past them
        (`_with_tail`)."""
        hit = self._lookup_chunks(seq, lookup_id)
        if hit is None or not self.prompt_tail_block:
            return hit
        return self._with_tail(seq, hit, lookup_id)

    def _with_tail(self, seq: Any, hit: int, lookup_id: str | None) -> int:
        """``hit`` extended by the longest tail object every rank holds in the
        chunk the hit stops at (``ATOM_STORE_PROMPT_TAIL``), with the state
        images at the tails' ends, in one more RPC.

        A tail ends on the hash-block grid and short of this prompt's end, so a
        hit with one is never a whole number of chunks, nor the whole prompt.
        No tail is asked for in the first chunk: an anchor under one chunk is
        never floored, and never stored as a tail.
        """
        chunk, step = self._chunk_tokens, self.prompt_tail_block
        index, num_prompt = hit // chunk, int(seq.num_prompt_tokens)
        start = index * chunk
        # Deepest first.
        ends = [
            start + n for n in range(chunk - step, 0, -step) if start + n < num_prompt
        ]
        if not index or hit % chunk or not ends:
            return hit
        link = chunk_digest(prompt_chunk_hashes(seq, chunk), index - 1)
        tails = b"".join(tail_digest(link, seq.token_ids[start:end]) for end in ends)
        keys = self._rank_keys(tails, 0, len(ends))
        probe = self.image_probe
        images, image_keys, image_end = (
            probe.keys_at(seq, ends) if probe is not None else ([], [], {})
        )
        self.tail_probes += 1
        # A pool that fails this optional ask means no tail, not a pause that
        # would cost other requests their whole-chunk hits.
        paused = [(pool, pool.paused_until) for pool in self._pools]
        merged = self._ask(keys + image_keys, len(ends))
        for pool, until in paused:
            pool.paused_until = until
        if merged is None:
            return hit
        n = len(ends)
        held = [
            end
            for k, end in enumerate(ends)
            if all(merged[rank * n + k] == 1 for rank in range(self._world))
        ]
        if not held:
            return hit
        end = held[0]
        self.tail_hits += 1
        self.tail_tokens += end - start
        if probe is not None and lookup_id is not None:
            found = [
                h
                for h in probe.present(images, merged[len(keys) :])
                if image_end[h] <= end
            ]
            with self._found_lock:  # shallowest first, after the chunks' images
                self._found_images.setdefault(lookup_id, []).extend(found[::-1])
        return end

    def _lookup_chunks(self, seq: Any, lookup_id: str | None = None) -> int | None:
        """Tokens of ``seq``'s prompt prefix the Store holds on every rank, in
        whole chunks.

        None, not 0, when the Store did not answer -- no pool reached, or the
        keys no pool answered decide the hit: the scheduler retries a
        non-answer later, where a 0 would be remembered as a miss.

        Store keys chain from `Sequence.cache_seed`, the source of the media
        salt, so the lookup takes no salt argument.
        """
        debug = logger.isEnabledFor(logging.DEBUG)
        started = time.perf_counter() if debug else 0.0
        hashes = prompt_chunk_hashes(seq, self._chunk_tokens)
        chunks = len(hashes) // DIGEST_BYTES
        if not chunks:
            return 0
        keys = self._rank_keys(hashes, 0, chunks)
        probe = self.image_probe
        # ATOM_STORE_IMAGE_PROBE_LASTHIT: the images are asked apart, past the hit.
        apart = probe is not None and self._image_lasthit
        images, image_keys = (
            probe.keys(seq) if probe is not None and not apart else ([], [])
        )
        if self._coevict:
            hit = self._lookup_coevict(
                hashes, chunks, keys, images, image_keys, lookup_id, started
            )
            if apart and hit is not None and lookup_id is not None:
                self._keep_found_images(lookup_id, self._lease_deepest_image(seq, hit))
            return hit
        merged = self._ask(keys + image_keys, chunks)
        if merged is None:
            return None
        merged, image_codes = merged[: len(keys)], merged[len(keys) :]
        decided = self._hit_chunks(merged, chunks, lookup_id)
        if decided is None:
            return None
        hit_chunks, held = decided
        self._count_lookup(sum(present - hit_chunks for present in held))
        hit = hit_chunks * self._chunk_tokens
        if debug:
            logger.debug(
                "[OFFLOAD-LOOKUP] lookup_id=%s chunks=%d keys=%d hit=%d elapsed_ms=%.2f",
                lookup_id,
                chunks,
                len(keys),
                hit,
                (time.perf_counter() - started) * 1000,
            )
        if probe is not None and lookup_id is not None:
            self._keep_found_images(
                lookup_id,
                (
                    self._lease_deepest_image(seq, hit)
                    if apart
                    else probe.present(images, image_codes)
                ),
            )
        return hit

    def _hit_chunks(
        self, merged: list[int | None], chunks: int, lookup_id: str | None
    ) -> tuple[int, list[int]] | None:
        """The hit in chunks and each rank's held run, from merged chunk codes
        over ``chunks`` chunks; None when keys no pool answered decide it.

        Per rank, the run of chunks from chunk 0 some pool holds: at least
        `held` (an unanswered key counts as absent), at most `bound` (as
        present). The hit is the shortest over ranks.
        """
        held, bound = self._rank_prefixes(merged, chunks)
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
        return hit_chunks, held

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
    ) -> int | None:
        """`lookup` with ``ATOM_STORE_COEVICT_ORPHANS``: no lease past the hit,
        and the rank objects past a truncated hit removed.

        1. Every pool is asked for every chunk key with ``batch_probe_key``
           and no lease mode, which leaves the keys' lease deadlines -- the
           master's eviction order -- as they were. The hit is computed from
           that answer exactly as `lookup` does. Then only every rank's chunks
           ``[0, hit)`` (and the state images) are asked with the leasing
           ``batch_is_exist``, which grants the read lease the load relies
           on; a chunk lost between the two calls shortens the hit, never
           lengthens it. A chunk past the first hole of any rank is never
           leased by a lookup, so it ages out in the master's lease order
           instead of being kept alive by every probe of its prefix.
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
        merged, pools, per_pool = self._ask_each(keys, method="probe")
        if merged is None:
            return None
        if self._holes:
            # A remembered hole this probe found present was repaired (before
            # either pass can return early): if it opens again, a new save is
            # writing it and its grace starts over.
            with self._coevict_lock:
                for key, code in zip(keys, merged):
                    if code == 1:
                        self._holes.pop(key, None)
        decided = self._hit_chunks(merged, chunks, lookup_id)
        if decided is None:
            return None
        probe_hit, held = decided
        # Lease what the load reads: every rank's chunks [0, hit), and the
        # state images.
        hit_chunks = probe_hit
        lease_keys = self._rank_keys(hashes, 0, hit_chunks) + image_keys
        leased = self._ask(lease_keys, hit_chunks) if lease_keys else []
        if leased is None:
            return None
        if hit_chunks:
            decided = self._hit_chunks(
                leased[: len(lease_keys) - len(image_keys)], hit_chunks, lookup_id
            )
            if decided is None:
                return None
            hit_chunks = decided[0]
        image_codes = leased[len(lease_keys) - len(image_keys) :]
        self._count_lookup(sum(present - probe_hit for present in held))
        # Every configured pool answered every key: a pool not asked, or one
        # that erred on a key, may hold what the merge calls absent.
        # And none is tainted, also not one first found tainted during this
        # lookup: its answer is synthetic zeros, not absence.
        complete = (
            len(pools) == len(self._pools)
            and not any(pool.tainted for pool in self._pools)
            and all(
                answer is not None and min(answer, default=0) >= 0
                for answer in per_pool
            )
        )
        if complete and probe_hit < chunks:
            self._coevict_orphans(keys, chunks, probe_hit, held, pools, per_pool)
        hit = hit_chunks * self._chunk_tokens
        if logger.isEnabledFor(logging.DEBUG):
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
                first, last = self._holes.get(hole, (now, now))
                if now - last > _COEVICT_HOLE_STALE_S:
                    # Not seen for a while: a fresh put may be under way since,
                    # so the grace starts again.
                    first = now
                self._holes[hole] = (first, now)
                self._holes.move_to_end(hole)
                ripe = ripe and now - first >= _COEVICT_HOLE_GRACE_S
            while len(self._holes) > _COEVICT_HOLES_CAP:
                self._holes.popitem(last=False)
            if not ripe:
                return
            for hole in holes:
                self._holes.pop(hole, None)
            executor = self._coevict_executor
            if executor is None and not self._coevict_refused:
                try:
                    executor = self._coevict_executor = DaemonExecutor(
                        "mooncake-store-coevict", limit=_COEVICT_QUEUE_LIMIT
                    )
                except RuntimeError:
                    # The OS refused the thread (a thread or pids limit). The
                    # lookup still returns its hit; orphans are only counted
                    # as skipped from now on.
                    self._coevict_refused = True
                    logger.warning(
                        "Mooncake Store offload: no thread for orphan removal; "
                        "orphans are left to the Store's eviction from now on",
                        exc_info=True,
                    )
            if executor is None:
                self.orphan_remove_skipped += sum(len(o) for _, o in work)
                return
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
        # pybind maps C++ exceptions to RuntimeError (or ValueError, OSError).
        except (RuntimeError, ValueError, OSError) as exc:  # counted, logged below
            codes, failure = None, exc
        removed = sum(1 for code in codes or () if code == 0)
        failed = len(orphans) - removed
        with self._coevict_lock:
            self.orphan_removed += removed
            self.orphan_remove_failed += failed
            now = time.monotonic()
            warn = failed and now >= self._next_coevict_warning_at
            if warn:
                self._next_coevict_warning_at = now + LOOKUP_WARNING_INTERVAL_S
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

    # -- ATOM_STORE_IMAGE_PROBE_LASTHIT ------------------------------------
    def _lease_deepest_image(self, seq: Any, hit_tokens: int) -> list[int]:
        """The images every holder has a part of at the boundaries within the
        KV hit, shallowest first; only the deepest of them leased.

        A group is one boundary's keys of every holder, the groups shallowest
        first, so the master's ``LastHitOnly`` -- it leases the last group it
        holds whole, no other key -- leases the image a joint load resumes
        from (`BlockManager._joint_kv_boundary` takes the deepest rung within
        the hit), and a deeper image some holder lacks is skipped. With
        several pools a holder's part may be in any, and none may hold a
        group whole: they are probed without a lease, and the deepest image's
        parts leased after with ``exists``; a part gone by then drops it, and
        the next image below is leased instead, up to `_IMAGE_LEASE_TRIES`
        images, else none is reported. The images below the leased one are
        reported unleased: the engine resumes from the deepest within the hit.
        The taint marker is not asked: the KV ask of this lookup just did,
        and a pool found tainted is not asked.
        """
        probe = self.image_probe
        holders = len(probe.holders)
        images, image_keys = probe.keys(seq, hit_tokens)
        # One call a pool: the deepest images that fit in one batch.
        keep = store_client._LOOKUP_BATCH_KEYS // holders
        images, image_keys = images[-keep:], image_keys[-keep * holders :]
        pools = self._pools_to_ask()
        if not images or not pools:
            return []
        policy = "LastHitOnly" if len(pools) == 1 else "none"
        answers = []
        # shortcut: several pools are asked one after the other; use their
        # executors (as `_exists_each`) if multi-pool lookups get slow.
        for pool in pools:
            try:
                codes = pool.client.probe(image_keys, policy, holders)
            except Exception as exc:  # noqa: BLE001  # its images are not found
                self._warn(
                    pool,
                    "the Store pool at %s failed a state image probe",
                    pool.pool.master,
                    exc_info=exc,
                )
                continue
            if errors := [code for code in codes if code < 0]:
                self._warn(
                    pool,
                    "the Store pool at %s got %d error(s) probing %d state image "
                    "keys, first %s",
                    pool.pool.master,
                    len(errors),
                    len(codes),
                    store_client.describe(errors[0]),
                )
            answers.append(codes)
        self.image_probes += 1
        merged = self._merge(answers)
        if merged is None:
            return []
        found = probe.present(images, merged)
        if found and policy == "LastHitOnly":
            self.image_keys_leased += holders
        elif found:
            for _ in range(min(len(found), _IMAGE_LEASE_TRIES)):
                at = images.index(found[-1]) * holders
                leased = self._ask(image_keys[at : at + holders], 0, pools) or []
                self.image_keys_leased += leased.count(1)
                if leased.count(1) == holders:
                    break
                found.pop()  # a part left meanwhile: the next image below
            else:
                found = []  # none leased whole: a recompute, never a partial load
        # A deeper image than the one reported had a part: a holder lacks it.
        partial = max((at for at, code in enumerate(merged) if code == 1), default=-1)
        if partial >= 0 and (not found or images.index(found[-1]) < partial // holders):
            self.image_fallbacks += 1
        return found

    def _count_lookup(self, stranded: int) -> None:
        logged_at = self._next_stats_at
        super()._count_lookup(stranded)
        if (
            self._image_lasthit
            and self.image_probe is not None
            and self._next_stats_at != logged_at
        ):
            logger.info(
                "[OFFLOAD-LOOKUP-STATS] image_probes=%d image_keys_leased=%d "
                "image_fallbacks=%d",
                self.image_probes,
                self.image_keys_leased,
                self.image_fallbacks,
            )
        if self.prompt_tail_block and self._next_stats_at != logged_at:
            logger.info(
                "[OFFLOAD-LOOKUP-STATS] tail_probes=%d tail_hits=%d tail_tokens=%d",
                self.tail_probes,
                self.tail_hits,
                self.tail_tokens,
            )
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
        """Renew the read leases of every rank's chunks in tokens ``[start, end)``.

        Right before a load reads them: the leases of the lookup behind it may
        have run out while the request waited for KV blocks. Returns how many
        of those objects some pool holds; the load goes ahead whatever the
        answer, and its all-or-nothing get fails on a chunk the Store lost.
        A pool that fails is paused as after a lookup.
        """
        return self.renewal(seq, start, end)()

    def renewal(self, seq: Any, start: int, end: int) -> Callable[[], int]:
        """`renew` as a call another thread may make: it reads nothing of ``seq``."""
        hashes = self._load_hashes(seq)
        return functools.partial(self._renew_chunks, hashes, start, end)

    def _load_hashes(self, seq: Any) -> bytes:
        """The chain a load of ``seq`` reads: the prompt's, its last digest a
        tail's when the hit ends in one (`kv_store.scheduler.load_chunk_hashes`)."""
        joint = getattr(seq, "offload_joint", None)
        tail_end = int(getattr(joint, "kv_tail_end", 0) or 0)
        if tail_end % self._chunk_tokens:
            return tail_chunk_hashes(seq, self._chunk_tokens, tail_end)
        return prompt_chunk_hashes(seq, self._chunk_tokens)

    def _renew_chunks(self, hashes: bytes, start: int, end: int) -> int:
        first = int(start) // self._chunk_tokens
        last = min(int(end) // self._chunk_tokens, len(hashes) // DIGEST_BYTES)
        pools = self._pools_to_ask() if first < last else []
        if not pools:
            return 0
        keys = self._rank_keys(hashes, first, last)
        return (self._ask(keys, last - first, pools) or []).count(1)

    # The two below serve only the asynchronous renewal (ATOM_STORE_ASYNC_RENEW).
    def renew_key_snapshot(self, seq: Any, start: int, end: int) -> tuple[str, ...]:
        """Snapshot keys on the scheduler thread before background renewal."""
        # `_renew_chunks`' range math.
        hashes = self._load_hashes(seq)
        first = int(start) // self._chunk_tokens
        last = min(int(end) // self._chunk_tokens, len(hashes) // DIGEST_BYTES)
        return tuple(self._rank_keys(hashes, first, last))

    def renew_keys(self, keys: tuple[str, ...]) -> int:
        answers = self._ask(list(keys), len(keys) // self._world) if keys else None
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

    def _ask(
        self,
        keys: list[str],
        chunks: int,
        pools: list[_PoolLookups] | None = None,
    ) -> list[int | None] | None:
        """Per key: 1 if a pool holds it, 0 if a pool answered and none holds
        it, None if no pool answered. None when no pool answered any key.

        ``keys`` are every rank's of ``chunks`` chunks (`_rank_keys`), then the
        image probe's, if any. ``pools``: `_pools_to_ask`, where the caller
        already has it.
        """
        if self._asks_homes:
            return self._ask_homes(keys, chunks, pools)
        return self._ask_each(keys, pools=pools)[0]

    def _ask_each(
        self,
        keys: list[str],
        method: str = "exists",
        pools: list[_PoolLookups] | None = None,
    ) -> tuple[list[int | None] | None, list[_PoolLookups], list[list[int] | None]]:
        """`_ask` with the client's ``method`` (`_exists_on`), also returning
        the pools asked and each one's answer (None where it gave none)."""
        answers: list[list[int]] = []
        if any(pool.tainted for pool in self._pools):
            answers.append([0] * len(keys))
        if pools is None:
            pools = self._pools_to_ask()
        per_pool = self._exists_on(pools, keys, method=method) if pools else []
        answers += [answer for answer in per_pool if answer is not None]
        return self._merge(answers), pools, per_pool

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

    # -- mooncake_store.ask_home_pool --------------------------------------
    def _ask_homes(
        self,
        keys: list[str],
        chunks: int,
        pools: list[_PoolLookups] | None = None,
    ) -> list[int | None] | None:
        """`_ask`, a rank with a home (`_home`) asked of that pool alone."""
        if pools is None:
            pools = self._pools_to_ask()
        self._calls += 1
        homes = self._calls % _ASK_ALL_EVERY != 0
        # What each pool is asked for: the rank, where its keys are in `keys`,
        # and whether no other pool is asked for them.
        parts: list[list[tuple[int, slice, bool]]] = [[] for _ in pools]
        for rank, where in self._rank_parts(keys, chunks):
            home = self._home(rank) if homes else None
            alone = home is not None and home in pools
            for asked, pool in zip(parts, pools):
                if not alone or pool is home:
                    asked.append((rank, where, alone))
        asks = [(pool, asked) for pool, asked in zip(pools, parts) if asked]
        answers = self._exists_each(
            [
                (pool, [STORE_TAINT_KEY, *chain(*(keys[at] for _, at, _ in asked))])
                for pool, asked in asks
            ]
        )
        nobody = 0 if any(pool.tainted for pool in self._pools) else None
        merged: list[int | None] = [nobody] * len(keys)
        for (pool, asked), codes in zip(asks, answers):
            if codes is None:
                continue
            taken = 0
            for rank, where, alone in asked:
                known = merged[where]
                part = codes[taken : taken + len(known)]
                taken += len(known)
                if not alone:
                    if found := part.count(1):
                        found_in = self._found_in.setdefault(rank, {})
                        index = self._pools.index(pool)
                        found_in[index] = found_in.get(index, 0) + found
                elif min(part, default=0) >= 0:
                    merged[where] = part
                    continue
                merged[where] = [
                    1 if 1 in pair else 0 if 0 in pair else None
                    for pair in zip(known, part)
                ]
        if all(code is None for code in merged):
            return None
        return merged

    def _rank_parts(self, keys: list[str], chunks: int) -> list[tuple[int, slice]]:
        """Each rank with keys among an `_ask`'s ``keys``, and where they are."""
        parts = []
        if chunks:
            parts += [
                (rank, slice(rank * chunks, (rank + 1) * chunks))
                for rank in range(self._world)
            ]
        images = self._world * chunks
        if images < len(keys):
            parts += self.image_probe.holder_slices(images)
        return parts

    def _home(self, rank: int) -> _PoolLookups | None:
        """The pool alone to ask for `rank`'s keys, or None: every one."""
        found = self._found_in.get(rank)
        if found is None or len(found) != 1:
            return None
        ((index, objects),) = found.items()
        return self._pools[index] if objects >= _HOME_AFTER else None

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
        """Each pool's codes for ``keys``, concurrently (`_exists_each`)."""
        asked = [STORE_TAINT_KEY, *keys]
        return self._exists_each([(pool, asked) for pool in pools], method)

    def _exists_each(
        self, asks: list[tuple[_PoolLookups, list[str]]], method: str = "exists"
    ) -> list[list[int] | None]:
        """Each pool's codes for the keys it is asked for, concurrently. The
        first key of each is the taint marker, which gets no code.

        None for a pool that raised or could not say whether it carries the
        taint marker, and all 0 for one that does. A pool that raised or
        answered an error is paused (`pause_lookups`). ``method`` is the client's
        ``exists`` (leasing) or ``probe`` (no lease).
        """
        asked_at = time.monotonic()
        futures = (
            [
                pool.executor.submit(getattr(pool.client, method), asked)
                for pool, asked in asks
            ]
            if all(pool.executor is not None for pool, _ in asks)
            else None
        )
        answers: list[list[int] | None] = []
        for index, (pool, asked) in enumerate(asks):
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
                    len(asked) - 1,
                    pause_lookups(pool, LOOKUP_BACKOFF_S, asked_at),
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
                answers.append([0] * (len(asked) - 1))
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
                    pause_lookups(pool, LOOKUP_BACKOFF_S, asked_at),
                )
            # A pool that cannot say whether it carries the marker answers
            # nothing: what it holds may be what a late write reached.
            answers.append(None if taint < 0 else codes)
        return answers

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
            pause = pause_lookups(pool, LOOKUP_RECONNECT_INTERVAL_S, started)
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
        """At most one warning per pool and `LOOKUP_WARNING_INTERVAL_S`."""
        self._warnings.warn(pool.pool.master, message, *args, exc_info=exc_info)


class MooncakeStoreOffloadScheduler(KVStoreOffloadScheduler):
    """Chunked offload scheduling with the Mooncake Store as the tier."""

    LABEL = "Mooncake Store offload"
    # It answers `lookup_ready`, so the scheduler may start its loads early.
    supports_early_load = True
    # Whether a load may park on its lease renewal (`ATOM_STORE_ASYNC_RENEW`).
    # Where it may not, the load goes out at once and the renewal beside it.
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
        self._renew_beside_load = (
            envs.ATOM_STORE_ASYNC_RENEW and not self.supports_async_renew
        )
        self.cancels_undispatched_loads = self._async_renew
        super().__init__(
            config,
            store_cfg=cfg,
            namespace=namespace,
            world=world,
            lookup_client=AsyncStoreLookup(
                _StoreLookup(
                    cfg,
                    namespace=namespace,
                    world=world,
                    chunk_tokens=cfg.chunk_tokens,
                    ask_home_pool=cfg.ask_home_pool,
                )
            ),
            endpoint="masters=" + ",".join(pool.master for pool in cfg.store_masters()),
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

    def offer_lookups(self, seqs):
        # Called on arrival after tokenization, before admission/prefill.
        if not self._do_load:
            return
        offered = 0
        for seq in seqs:
            # Not a request that left WAITING meanwhile, and a bounded number per
            # arrival batch: the rest reach their lookup through the scheduler's
            # own prefetch (`prefetch_lookups`), as the queue drains.
            if offered >= _MAX_OFFERS_PER_BATCH:
                break
            if self._lookup_wanted(seq) and self._lookup_client.submit_if(
                seq, str(seq.id), lambda seq=seq: seq.status == SequenceStatus.WAITING
            ):
                offered += 1

    def ask_tier_again(self, seq: Any) -> bool:
        """Drop the answer held for `seq`, which still waits unadmitted, and send its
        lookup anew. False, changing nothing, when it has no answer to drop: its lookup
        is out, or its load is.

        A prompt that arrives while the turn before it is being stored is told of the
        prefix before that one, and the memo keeps the answer for as long as the
        request waits. A Store answer pins nothing, so there is nothing to give back.
        """
        sid = str(seq.id)
        client = self._lookup_client
        held = self._lookup_results.get(sid)
        if (
            not self._do_load
            or client is None
            or sid in self._active_load_operations
            or (held is not None and held[0] is not seq)
            or sid in client.pending_ids()
        ):
            return False
        self.cancel_pending_load(seq)
        self._lookup_results.pop(sid, None)
        self._forget_tier_hit(sid)
        self._lookup_defer_since.pop(sid, None)
        self._perf_bump("lookup_asked_again")
        # Not taken (a full queue): admission then asks by itself, as for a new request.
        client.submit(self._lookup_token_ids(seq), sid, **self._tier_lookup_kwargs(seq))
        return True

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
        ``_renew_before_load_async`` instead, or, where a load cannot park, the
        renewal is only started here.
        """
        if self._renew_beside_load:
            self._lookup_client.renew_unawaited(seq, start, end)
            return True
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
