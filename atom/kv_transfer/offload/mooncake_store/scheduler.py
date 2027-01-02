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
from collections.abc import Collection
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
    store_namespace,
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
# Requests a lookup's records are kept for at most: the images and tails it found
# until admission takes them, and what it leased until the request ends.
_LOOKUP_RECORDS_CAP = 4096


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
        # A state tier's images (`state_tier.StoreImageProbe`), asked in the
        # same RPC as the chunks, or apart after the hit with
        # ATOM_STORE_IMAGE_PROBE_LASTHIT; found ones kept by lookup id.
        self.image_probe = None
        self._found_images: OrderedDict[str, list[int]] = OrderedDict()
        # An engine with the SWA tails of Muse Spark's hybrid layout asks for
        # the tails the Store holds the same way (`muse_swa.StoreTailProbe`),
        # found ones kept by lookup id.
        self.window_probe = None
        self._found_windows: OrderedDict[str, list[bytes]] = OrderedDict()
        # Both kinds a lookup found, and so leased, by lookup id.
        self._leased_beside: OrderedDict[str, set[int | bytes]] = OrderedDict()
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
                "images are asked after the KV hit, and the deepest one within "
                "it is leased, not the shallower ones"
            )

    def lookup(self, seq: Any, lookup_id: str | None = None) -> int | None:
        """Tokens of ``seq``'s prompt prefix the Store holds on every rank.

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
            return self._lookup_coevict(
                seq, hashes, chunks, keys, images, image_keys, lookup_id, started
            )
        window_probe = self.window_probe
        windows, window_keys = (
            window_probe.keys(hashes, chunks) if window_probe is not None else ([], [])
        )
        merged = self._ask(keys + image_keys + window_keys)
        if merged is None:
            return None
        image_end = len(keys) + len(image_keys)
        merged, image_codes, window_codes = (
            merged[: len(keys)],
            merged[len(keys) : image_end],
            merged[image_end:],
        )
        decided = self._hit_chunks(merged, chunks, lookup_id)
        if decided is None:
            return None
        hit_chunks, held = decided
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
        if lookup_id is not None:
            self._keep_found(
                lookup_id,
                (
                    None
                    if probe is None
                    else (
                        self._lease_deepest_image(seq, hit)
                        if apart
                        else probe.present(images, image_codes)
                    )
                ),
                (
                    None
                    if window_probe is None
                    else window_probe.present(windows, window_codes)
                ),
            )
        # After the image lease: a stats line this logs counts it.
        self._count_lookup(sum(present - hit_chunks for present in held))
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

    def _keep_found(
        self, lookup_id: str, images: list[int] | None, windows: list[bytes] | None
    ) -> None:
        """Keep what a lookup found beside the chunks; None: it has no such probe."""
        leased = {*(images or ()), *(windows or ())} or None
        with self._found_lock:
            for found, kept in (
                (images, self._found_images),
                (windows, self._found_windows),
                (leased, self._leased_beside),
            ):
                if found is None:
                    kept.pop(lookup_id, None)  # an earlier lookup's
                    continue
                kept[lookup_id] = found
                kept.move_to_end(lookup_id)
                # A lookup whose request never reaches admission leaves one.
                while len(kept) > _LOOKUP_RECORDS_CAP:
                    kept.popitem(last=False)

    # -- ATOM_STORE_COEVICT_ORPHANS ----------------------------------------
    def _lookup_coevict(
        self,
        seq: Any,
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
           ``[0, hit)`` (and the state images unless
           ``ATOM_STORE_IMAGE_PROBE_LASTHIT`` asks them apart, and the SWA tails at the chunk
           boundaries up to the hit) are asked with the leasing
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
        # Lease what the load reads: every rank's chunks [0, hit), the state
        # images (asked apart, after the hit, with
        # ATOM_STORE_IMAGE_PROBE_LASTHIT), and the SWA tails at the chunk
        # boundaries up to the hit.
        hit_chunks = probe_hit
        window_probe = self.window_probe
        windows, window_keys = (
            window_probe.keys(hashes, hit_chunks)
            if window_probe is not None
            else ([], [])
        )
        chunk_keys = self._rank_keys(hashes, 0, hit_chunks)
        lease_keys = chunk_keys + image_keys + window_keys
        leased = self._ask(lease_keys) if lease_keys else []
        if leased is None:
            return None
        if hit_chunks:
            decided = self._hit_chunks(leased[: len(chunk_keys)], hit_chunks, lookup_id)
            if decided is None:
                return None
            hit_chunks = decided[0]
        image_end = len(chunk_keys) + len(image_keys)
        image_codes, window_codes = (
            leased[len(chunk_keys) : image_end],
            leased[image_end:],
        )
        probe = self.image_probe
        found_images = None
        if probe is not None and lookup_id is not None:
            found_images = (
                self._lease_deepest_image(seq, hit_chunks * self._chunk_tokens)
                if self._image_lasthit
                else probe.present(images, image_codes)
            )
        # After the image lease: a stats line this logs counts it.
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
        if lookup_id is not None:
            self._keep_found(
                lookup_id,
                found_images,
                (
                    None
                    if window_probe is None
                    else window_probe.present(windows, window_codes)
                ),
            )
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
        """The deepest image every holder has a part of at the boundaries
        within the KV hit, leased; [] when none is.

        A group is one boundary's keys of every holder, the groups shallowest
        first, so the master's ``LastHitOnly`` -- it leases the last group it
        holds whole, no other key -- leases the image a joint load resumes
        from (`BlockManager._joint_kv_boundary` takes the deepest rung within
        the hit), and a deeper image some holder lacks is skipped. With
        several pools a holder's part may be in any, and none may hold a
        group whole: they are probed without a lease (`_ask_each`), and the
        deepest image's parts leased after with ``exists``; a part gone by
        then drops it, and the next image below is tried, a bounded number of
        times (`_IMAGE_LEASE_TRIES`), else none is reported. A failed try's
        other parts keep their lease. Only the leased image is reported: the
        state index marks a reported image verified, and admission may resume
        from a lower one (a capped hit), which must then not be unleased.
        """
        probe = self.image_probe
        num_holders = probe.num_holders
        images, image_keys = probe.keys(seq, hit_tokens)
        # One call a pool: the deepest images that fit in one batch.
        keep = store_client.LOOKUP_BATCH_KEYS // num_holders
        images, image_keys = images[-keep:], image_keys[-keep * num_holders :]
        pools = self._pools_to_ask()
        if not images or not pools:
            return []
        self.image_probes += 1
        lasthit = len(pools) == 1
        if lasthit:
            merged = self._probe_lasthit(pools[0], image_keys, num_holders)
        else:
            merged = self._ask_each(image_keys, method="probe")[0]
        if merged is None:
            return []
        found = probe.present(images, merged)
        if found and lasthit:
            self.image_keys_leased += num_holders
        elif found:
            for _ in range(min(len(found), _IMAGE_LEASE_TRIES)):
                at = images.index(found[-1]) * num_holders
                leased = self._ask(image_keys[at : at + num_holders]) or []
                self.image_keys_leased += leased.count(1)
                if leased.count(1) == num_holders:
                    break
                found.pop()  # a part left meanwhile: the next image below
            else:
                found = []  # none leased whole: a recompute, never a partial load
        # A deeper image than the one reported had a part: a holder lacks it.
        last_present_key = max(
            (at for at, code in enumerate(merged) if code == 1), default=-1
        )
        if last_present_key >= 0 and (
            not found or images.index(found[-1]) < last_present_key // num_holders
        ):
            self.image_fallbacks += 1
        return found[-1:]

    def _probe_lasthit(
        self, pool: _PoolLookups, image_keys: list[str], num_holders: int
    ) -> list[int | None] | None:
        """One pool's ``LastHitOnly`` probe of ``image_keys``, paused on a
        failure as `_exists_on` pauses it. Not through `_exists_on`: its taint
        key would shift the groups; the KV ask of this lookup asked it."""
        asked_at = time.monotonic()
        try:
            codes = pool.client.probe(image_keys, "LastHitOnly", num_holders)
        except (RuntimeError, ValueError, OSError) as exc:
            self._warn(
                pool,
                "the Store pool at %s failed a state image probe; it is not "
                "asked for %.0fs",
                pool.pool.master,
                pause_lookups(pool, LOOKUP_BACKOFF_S, asked_at),
                exc_info=exc,
            )
            return None
        if errors := [code for code in codes if code < 0]:
            self._warn(
                pool,
                "the Store pool at %s got %d error(s) probing %d state image "
                "keys, first %s; it is not asked for %.0fs",
                pool.pool.master,
                len(errors),
                len(codes),
                store_client.describe(errors[0]),
                pause_lookups(pool, LOOKUP_BACKOFF_S, asked_at),
            )
        return self._merge([codes])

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

    def leased_beside(self, lookup_id: str) -> set[int | bytes]:
        """The images (by hash) and tails (by digest) that `lookup_id`'s last
        lookup found and so leased."""
        with self._found_lock:
            return self._leased_beside.get(lookup_id) or set()

    def take_found_images(self, lookup_id: str) -> list[int]:
        """The state images `lookup_id`'s last lookup found, once."""
        with self._found_lock:
            return self._found_images.pop(lookup_id, [])

    def take_found_windows(self, lookup_id: str) -> list[bytes]:
        """The digests of the SWA tails `lookup_id`'s last lookup found, once."""
        with self._found_lock:
            return self._found_windows.pop(lookup_id, [])

    def renew(self, seq: Any, start: int, end: int, *keys_beside_chunks: str) -> int:
        """Renew the read leases of every rank's chunks in tokens ``[start, end)``
        and of ``keys_beside_chunks``, which the same load reads, in the same call.

        Right before a load reads them: the leases of the lookup behind it may
        have run out while the request waited for KV blocks. Returns how many
        of those objects some pool holds; the load goes ahead whatever the
        answer, and its gets fail on an object the Store lost.
        A pool that fails is paused as after a lookup.
        """
        pools = self._pools_to_ask()
        if not pools:
            return 0
        keys = list(self.renew_key_snapshot(seq, start, end, *keys_beside_chunks))
        if not keys:
            return 0
        answers = [a for a in self._exists_on(pools, keys) if a is not None]
        return sum(1 for codes in zip(*answers) if 1 in codes)

    def renew_key_snapshot(
        self, seq: Any, start: int, end: int, *keys_beside_chunks: str
    ) -> tuple[str, ...]:
        """`renew`'s keys. The background renewal (ATOM_STORE_ASYNC_RENEW) has them
        built on the scheduler thread first."""
        hashes = prompt_chunk_hashes(seq, self._chunk_tokens)
        first = int(start) // self._chunk_tokens
        last = min(int(end) // self._chunk_tokens, len(hashes) // DIGEST_BYTES)
        return (*self._rank_keys(hashes, first, last), *keys_beside_chunks)

    def renew_keys(self, keys: tuple[str, ...]) -> int:
        answers = self._ask(list(keys)) if keys else None
        return sum(1 for code in answers or () if code == 1)

    def clear_lookup_status(self, lookup_id: str) -> None:
        """Forget what the lookup leased; the leases themselves expire."""
        with self._found_lock:
            self._leased_beside.pop(lookup_id, None)

    def close(self) -> None:
        """Stop the pool workers; one inside a hung RPC is a daemon thread."""
        for pool in self._pools:
            if pool.executor is not None:
                pool.executor.shutdown()
        if self._coevict_executor is not None:
            self._coevict_executor.shutdown()

    def _ask(self, keys: list[str]) -> list[int | None] | None:
        """Per key: 1 if a pool holds it, 0 if a pool answered and none holds
        it, None if no pool answered. None when no pool answered any key.
        """
        return self._ask_each(keys)[0]

    def _ask_each(
        self, keys: list[str], method: str = "exists"
    ) -> tuple[list[int | None] | None, list[_PoolLookups], list[list[int] | None]]:
        """`_ask` with the client's ``method`` (`_exists_on`), also returning
        the pools asked and each one's answer (None where it gave none)."""
        answers: list[list[int]] = []
        if any(pool.tainted for pool in self._pools):
            answers.append([0] * len(keys))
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
        answered an error is paused (`pause_lookups`). ``method`` is the client's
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
        super().__init__(
            config,
            store_cfg=cfg,
            namespace=namespace,
            world=world,
            lookup_client=AsyncStoreLookup(
                _StoreLookup(
                    cfg, namespace=namespace, world=world, chunk_tokens=cfg.chunk_tokens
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
        for again: that renews their leases right before the get. The same call
        asks for what else it reads (`_keys_beside_chunks`).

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
            # Its lookup leased the chunks just now, but of what else the load
            # reads only what it asked for.
            leased = self._lookup_client.backend.leased_beside(sid)
            if not self._keys_beside_chunks(seq, spec, leased):
                return True
        start = int(spec.hbm_cached_tokens)
        end = int(
            spec.lmcache_cached_tokens
            if spec.transfer_end_tokens is None
            else spec.transfer_end_tokens
        )
        beside = self._keys_beside_chunks(seq, spec)
        return self._renew_before_load(seq, sid, start, end, *beside)

    def _keys_beside_chunks(
        self, seq: Any, spec: LoadSpec, leased: Collection[int | bytes] = ()
    ) -> list[str]:
        """The keys of what else ``seq``'s load reads, but for what is ``leased``
        already: `renew` asks for them too."""
        return []

    def _renew_before_load(
        self, seq: Any, sid: str, start: int, end: int, *keys_beside_chunks: str
    ) -> bool:
        """Renew the leases of tokens ``[start, end)`` now, on this thread.

        With ``ATOM_STORE_ASYNC_RENEW`` ``__init__`` binds
        ``_renew_before_load_async`` instead.
        """
        held = self._lookup_client.renew(seq, start, end, *keys_beside_chunks)
        logger.debug(
            "[OFFLOAD-LOOKUP] seq=%s renewed the leases of tokens [%d, %d) and %d "
            "other keys: the Store holds %d objects; dispatched whatever it holds",
            seq.id,
            start,
            end,
            len(keys_beside_chunks),
            held,
        )
        return True

    def _clear_pending_load(self, sid: str) -> None:
        super()._clear_pending_load(sid)
        self._looked_up_at.pop(sid, None)

    def _renew_before_load_async(
        self, seq: Any, sid: str, start: int, end: int, *keys_beside_chunks: str
    ) -> bool | LookupPinStatus:
        """`_renew_before_load` with ``ATOM_STORE_ASYNC_RENEW`` (bound in ``__init__``).

        The renewal runs on the renewal executor
        (``AsyncStoreLookup.renew_async``). While it has not finished and was
        submitted less than its timeout ago (queued or running) the load stays
        parked and is retried next step (``PENDING``), so its GET goes out one
        or more steps later than on the synchronous path. A fresh hit whose
        lookup leased all the load reads (the caller returns before this), a
        rejected submission, or a new submission while an earlier renewal is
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
                self._lookup_client.backend.renew_key_snapshot,
                seq,
                start,
                end,
                *keys_beside_chunks,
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
