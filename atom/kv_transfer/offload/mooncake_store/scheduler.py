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

import bisect
import dataclasses
import functools
import itertools
import logging
import threading
import time
from collections import OrderedDict
from typing import Any

from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
from atom.kv_transfer.offload import config as offcfg
from atom.kv_transfer.offload._offload_common import validated_kv_role
from atom.kv_transfer.offload.kv_store import scheduler as _store_scheduler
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
    KEEP_FAILED,
    KEEP_KEYS_PER_CALL,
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
NOT_COVERED = object()
_READ_LEASE_S = 10.0
_LEASE_TRUST_S = _READ_LEASE_S - 5.0
_GATE_MARGIN_S = 0.25
_REFRESH_LOOKUP_S = 0.5
_REFRESH_KEPT_S = 3.0


@dataclasses.dataclass(frozen=True, slots=True)
class KeptLease:
    """A renewal sent ahead of a load's dispatch (`_StoreLookup.keep`).

    Per rank, the chunks of ``[0, last)`` not held (``holes``) and those
    absent (``zeros``); each image hash's codes; the pools tainted when it was
    sent, and when (the scheduler's ``time.monotonic()``, before the RPC).
    """

    seq: Any
    sent_at: float
    last: int
    holes: tuple[tuple[int, ...], ...]
    zeros: tuple[tuple[int, ...], ...]
    images: dict[int, tuple[int | None, ...]]
    tainted: frozenset[int]

    @classmethod
    def from_codes(
        cls,
        seq: Any,
        sent_at: float,
        last: int,
        codes: list[int | None],
        world: int,
        images: dict[int, tuple[int | None, ...]],
        tainted: frozenset[int],
    ) -> KeptLease:
        """``codes`` answer every rank's keys of chunks ``[0, last)``, rank by rank."""
        holes, zeros = [], []
        for rank in range(world):
            row = codes[rank * last : (rank + 1) * last]
            holes.append(tuple(i for i, code in enumerate(row) if code != 1))
            zeros.append(tuple(i for i, code in enumerate(row) if code == 0))
        return cls(seq, sent_at, last, tuple(holes), tuple(zeros), images, tainted)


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
    never makes a hit longer.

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
        self._next_warning_at: dict[str, float] = {}
        # A state tier's images, asked in the same RPC as the chunks
        # (`state_tier.StoreImageProbe`), found ones kept by lookup id.
        self.image_probe = None
        self._found_images: OrderedDict[str, list[int]] = OrderedDict()
        self._found_lock = threading.Lock()
        # Renewals that also asked for a joint load's state image, and those
        # that found it gone (`renew`).
        self.renewed_images = 0
        self.renew_images_lost = 0
        self._next_image_warning_at = 0.0

    def lookup(self, seq: Any, lookup_id: str | None = None) -> int | None:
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
        keys = self._rank_keys(hashes, 0, chunks)
        probe = self.image_probe
        images, image_keys = probe.keys(seq) if probe is not None else ([], [])
        merged = self._ask(keys + image_keys)
        if merged is None:
            return None
        merged, image_codes = merged[: len(keys)], merged[len(keys) :]
        # Per rank, the run of chunks from chunk 0 some pool holds: at least
        # `held` (an unanswered key counts as absent), at most `bound` (as
        # present).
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
        self._count_lookup(sum(present - hit_chunks for present in held))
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
            found = probe.present(images, image_codes)
            # Admission consumes the index copy. The keeper retains this copy.
            seq._store_found_images = tuple(found)
            with self._found_lock:
                self._found_images[lookup_id] = found
                self._found_images.move_to_end(lookup_id)
                # A lookup whose request never reaches admission leaves one.
                while len(self._found_images) > _FOUND_IMAGES_CAP:
                    self._found_images.popitem(last=False)
        return hit

    def take_found_images(self, lookup_id: str) -> list[int]:
        """The state images `lookup_id`'s last lookup found, once."""
        with self._found_lock:
            return self._found_images.pop(lookup_id, [])

    def renew(
        self, seq: Any, start: int, end: int, images: tuple[str, ...] = ()
    ) -> int:
        """Renew the read leases of every rank's chunks in tokens ``[start, end)``,
        and of ``images`` (every holder's key of a joint load's state image) in
        the same call.

        Right before a load reads them: the leases of the lookup behind it may
        have run out while the request waited for KV blocks, and a joint load's
        image is read with its chunks. Returns how many of the chunks' objects
        some pool holds; the load goes ahead whatever the answer, and its
        all-or-nothing gets fail on a chunk or an image the Store lost (the
        joint park then fails the pair). An image key the pools answered
        absent is counted (``renew_images_lost``). A pool that fails is paused
        as after a lookup.
        """
        hashes = prompt_chunk_hashes(seq, self._chunk_tokens)
        first = int(start) // self._chunk_tokens
        last = min(int(end) // self._chunk_tokens, len(hashes) // DIGEST_BYTES)
        images = tuple(images)
        pools = self._pools_to_ask() if first < last or images else []
        if not pools:
            return 0
        keys = self._rank_keys(hashes, first, last) if first < last else []
        answers = [a for a in self._exists_on(pools, [*keys, *images]) if a is not None]
        merged = list(zip(*answers))
        if images and merged:
            self.renewed_images += 1
            # Absent where a pool answered and none holds it; a key no pool
            # answered says nothing.
            if any(1 not in codes and 0 in codes for codes in merged[len(keys) :]):
                self._note_image_lost(seq)
        return sum(1 for codes in merged[: len(keys)] if 1 in codes)

    def _note_image_lost(self, seq: Any) -> None:
        """A joint load's image the Store no longer holds at its renewal: its
        state get fails and the request recomputes. Warned once a minute."""
        self.renew_images_lost += 1
        now = time.monotonic()
        if now < self._next_image_warning_at:
            logger.debug(
                "[OFFLOAD-LOOKUP] seq=%s: its state image is gone at the lease "
                "renewal",
                seq.id,
            )
            return
        self._next_image_warning_at = now + _LOOKUP_WARNING_INTERVAL_S
        logger.warning(
            "Mooncake Store offload: a joint load's state image was gone at its "
            "lease renewal (seq=%s, %d of %d renewed images so far); its state "
            "get fails and the request recomputes",
            seq.id,
            self.renew_images_lost,
            self.renewed_images,
        )

    # The two below serve only the asynchronous renewal (ATOM_STORE_ASYNC_RENEW).
    def renew_key_snapshot(self, seq: Any, start: int, end: int) -> tuple[str, ...]:
        """Snapshot keys on the scheduler thread before background renewal."""
        # `renew`'s range math, repeated so that `renew` stays main's code.
        hashes = prompt_chunk_hashes(seq, self._chunk_tokens)
        first = int(start) // self._chunk_tokens
        last = min(int(end) // self._chunk_tokens, len(hashes) // DIGEST_BYTES)
        return tuple(self._rank_keys(hashes, first, last))

    def renew_keys(self, keys: tuple[str, ...]) -> int:
        answers = self._ask(list(keys)) if keys else None
        return sum(1 for code in answers or () if code == 1)

    def renew_key_codes(self, keys: tuple[str, ...]) -> tuple[int | None, ...] | None:
        """Per-key renewal results for the keeper, with the usual pool merging."""
        answers = self._ask(list(keys)) if keys else []
        return None if answers is None else tuple(answers)

    def keep_cost(self, item) -> tuple[int, int]:
        """Count keys a pool receives for this request's whole-prefix renewal."""
        _sid, _seq, last, images = item
        probe = self.image_probe
        holders = len(probe.image_keys(0)) if probe is not None else 0
        keys = max(0, int(last)) * self._world + len(images) * holders
        return keys, KEEP_KEYS_PER_CALL

    def keep(self, items) -> tuple[dict[str, KeptLease], int]:
        """Renew ahead of dispatch what `renew` would renew at it.

        ``items`` are ``(sid, seq, last_chunk, image_hashes)``: every rank's
        chunks ``[0, last_chunk)`` and the images, in one `renew_key_codes` call, a
        key several items share asked once. Returns each item's answer as a
        `KeptLease` ({} when no pool answered) and the keys sent, over pools.
        """
        if not self._pools_to_ask() and not any(p.tainted for p in self._pools):
            return {}, 0
        probe = self.image_probe
        holders = len(probe.image_keys(0)) if probe is not None else 0
        index: dict[str, int] = {}
        plan = []
        for sid, seq, last, image_hashes in items:
            hashes = prompt_chunk_hashes(seq, self._chunk_tokens)
            last = min(int(last), len(hashes) // DIGEST_BYTES)
            images = tuple(int(h) for h in image_hashes) if probe is not None else ()
            asked = self._rank_keys(hashes, 0, last)
            asked += [key for h in images for key in probe.image_keys(h)]
            positions = [index.setdefault(key, len(index)) for key in asked]
            plan.append((sid, seq, last, images, positions))
        if not index:
            return {}, 0
        tainted = self.tainted_pools()
        sent_at = time.monotonic()
        sent = len(index) * len(self._pools_to_ask())
        codes = self.renew_key_codes(tuple(index))
        if codes is None or len(codes) != len(index):
            return {}, sent
        kept = {}
        for sid, seq, last, images, positions in plan:
            mine = [codes[position] for position in positions]
            kv = last * self._world
            kept[sid] = KeptLease.from_codes(
                seq,
                sent_at,
                last,
                mine[:kv],
                self._world,
                {
                    h: tuple(mine[kv + i * holders : kv + (i + 1) * holders])
                    for i, h in enumerate(images)
                },
                tainted,
            )
        return kept, sent

    def kept_held_end(
        self,
        lease: KeptLease,
        start: int,
        end: int,
        image_hashes: tuple[int, ...] = (),
    ) -> int | object:
        """`renew`'s answer for tokens ``[start, end)`` and the images at
        ``image_hashes``, read off ``lease``: an image code 0 gives ``start``,
        checked before an unanswered one, then `renewed_end`'s run.

        `NOT_COVERED` where `renew` would ask a key ``lease`` did not, or would
        answer None (an image unanswered, or unanswered keys decide the run).
        """
        chunk = self._chunk_tokens
        first, last = int(start) // chunk, int(end) // chunk
        if last > lease.last:
            return NOT_COVERED
        image_codes: list[int | None] = []
        for h in image_hashes:
            codes = lease.images.get(int(h))
            if codes is None:
                return NOT_COVERED
            image_codes += codes
        if 0 in image_codes:
            return int(start)
        if None in image_codes:
            return NOT_COVERED
        held = bound = max(0, last - first)
        for holes, zeros in zip(lease.holes, lease.zeros):
            i = bisect.bisect_left(holes, first)
            if i < len(holes) and holes[i] < last:
                held = min(held, holes[i] - first)
            i = bisect.bisect_left(zeros, first)
            if i < len(zeros) and zeros[i] < last:
                bound = min(bound, zeros[i] - first)
        if held != bound:
            return NOT_COVERED
        return min(int(end), (first + held) * chunk)

    def tainted_pools(self) -> frozenset[int]:
        """The pools found to carry the taint marker, by index."""
        return frozenset(i for i, pool in enumerate(self._pools) if pool.tainted)

    def clear_lookup_status(self, lookup_id: str) -> None:
        """Nothing to release: a Store read lease expires by itself."""

    def close(self) -> None:
        """Stop the pool workers; one inside a hung RPC is a daemon thread."""
        for pool in self._pools:
            if pool.executor is not None:
                pool.executor.shutdown()

    def _ask(self, keys: list[str]) -> list[int | None] | None:
        """Per key: 1 if a pool holds it, 0 if a pool answered and none holds
        it, None if no pool answered. None when no pool answered any key.
        """
        answers: list[list[int]] = []
        if any(pool.tainted for pool in self._pools):
            answers.append([0] * len(keys))
        pools = self._pools_to_ask()
        if pools:
            answers += [
                answer for answer in self._exists_on(pools, keys) if answer is not None
            ]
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
        self, pools: list[_PoolLookups], keys: list[str]
    ) -> list[list[int] | None]:
        """Each pool's codes for ``keys``, concurrently.

        None for a pool that raised or could not say whether it carries the
        taint marker, and all 0 for one that does. A pool that raised or
        answered an error is paused (`_pause`).
        """
        asked = [STORE_TAINT_KEY, *keys]
        asked_at = time.monotonic()
        futures = (
            [pool.executor.submit(pool.client.exists, asked) for pool in pools]
            if all(pool.executor is not None for pool in pools)
            else None
        )
        answers: list[list[int] | None] = []
        for index, pool in enumerate(pools):
            try:
                taint, *codes = (
                    futures[index].result()
                    if futures is not None
                    else pool.client.exists(asked)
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
        self._lease_keeper = envs.ATOM_STORE_LEASE_KEEPER
        if self._lease_keeper and envs.ATOM_STORE_ASYNC_RENEW:
            raise ValueError(
                "ATOM_STORE_LEASE_KEEPER cannot run beside ATOM_STORE_ASYNC_RENEW"
            )
        if envs.ATOM_STORE_KEEP_REACH and not self._lease_keeper:
            raise ValueError("ATOM_STORE_KEEP_REACH requires ATOM_STORE_LEASE_KEEPER=1")
        self._async_renew = envs.ATOM_STORE_ASYNC_RENEW and self.supports_async_renew
        if envs.ATOM_STORE_ASYNC_RENEW and not self._async_renew:
            logger.warning(
                "%s: ATOM_STORE_ASYNC_RENEW is off, renewing synchronously",
                self.LABEL,
            )
        self.cancels_undispatched_loads = self._async_renew
        lookup_type = _StoreLookup
        if envs.ATOM_STORE_LOOKUP_PROCESS:
            from atom.kv_transfer.offload.mooncake_store.lookup_process import (
                RemoteStoreLookup,
            )

            lookup_type = RemoteStoreLookup
        super().__init__(
            config,
            store_cfg=cfg,
            namespace=namespace,
            world=world,
            lookup_client=AsyncStoreLookup(
                lookup_type(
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
        if self._lease_keeper:
            self._kept_leases: dict[str, KeptLease] = {}
            self._lease_wait_since: dict[str, float] = {}
            self._keep_failed_at: dict[str, float] = {}
            self._keep_window: frozenset[str] = frozenset()
            self._lookup_client.start_keeper()
            if envs.ATOM_STORE_KEEP_REACH:
                self.keep_leases = self._keep_leases_in_reach
            else:
                self.prefetch_lookups = self._prefetch_lookups_keeping
            self.lookup_pending = self._lookup_pending_keeping
            self.lookup_would_defer = self._lookup_would_defer_keeping
            self._ensure_lookup_pin = self._ensure_lookup_pin_keeping
            self._release_lookup = self._release_lookup_keeping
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

    def _ensure_lookup_pin_keeping(self, seq: Any, sid: str, spec: LoadSpec) -> bool:
        """Use a fresh complete keeper answer or the existing renewal fallback.

        This backend dispatches loads through their normal terminal reports
        even when the Store lost a key. A joint load always leaves in one build.
        """
        now = time.monotonic()
        looked_up_at = self._looked_up_at.get(sid)
        pending = self._lookup_results.get(sid)
        if (
            pending is not None
            and pending[0] is seq
            and looked_up_at is not None
            and now - looked_up_at <= _LOOKUP_REUSE_S
        ):
            return True
        start = int(spec.hbm_cached_tokens)
        end = int(
            spec.lmcache_cached_tokens
            if spec.transfer_end_tokens is None
            else spec.transfer_end_tokens
        )
        self._harvest_kept_leases()
        lease = self._kept_leases.pop(sid, None)
        self._lease_wait_since.pop(sid, None)
        self._keep_failed_at.pop(sid, None)
        client = self._lookup_client
        client.keep_forget(sid)
        if lease is not None and self._kept_lease_usable(
            seq, lease, now, _LEASE_TRUST_S, looked_up_at
        ):
            held_end = client.backend.kept_held_end(
                lease, start, end, self._load_image_hashes(seq)
            )
            if held_end is not NOT_COVERED and held_end >= end:
                self._perf_bump("renew_kept")
                return True
        if client.keep_stuck():
            # The existing renewal timeout dispatches the same validated get.
            self._perf_bump("renew_keeper_stuck")
            return True
        self._perf_bump("renew_sync")
        return self._renew_before_load(seq, sid, start, end)

    def _prefetch_lookups_keeping(self, seqs) -> None:
        """The class's `prefetch_lookups`, then renewals ahead of dispatch for
        the window's waiting requests whose newest lease is getting old: a
        lookup's past `_REFRESH_LOOKUP_S`, a kept one's past `_REFRESH_KEPT_S`.
        """
        seqs = list(seqs)
        type(self).prefetch_lookups(self, seqs)
        self._keep_window = frozenset(str(seq.id) for seq in seqs)
        if self._do_load:
            self._refresh_kept_leases(self._holdable(seqs))

    def _keep_leases_in_reach(self, waiting, reach: int) -> None:
        """``ATOM_STORE_KEEP_REACH``: the window is the first ``reach`` of
        ``waiting`` the gate could hold (`_holdable`), so ready resumes take no
        place; ``reach`` covers the heads Phase 2 walks past for their lookups,
        so the window renews a request a pass before Phase 2 reaches it."""
        if not self._do_load:
            return
        held = list(itertools.islice(self._holdable(waiting), reach))
        self._keep_window = frozenset(sid for _, sid, _, _ in held)
        self._refresh_kept_leases(held)

    def _holdable(self, seqs):
        """``(seq, sid, hit, lease)`` of each of ``seqs`` `_waits_for_lease`
        could hold: WAITING, with an armed hit (`_armed_hit`)."""
        for seq in seqs:
            if getattr(seq, "status", None) != SequenceStatus.WAITING:
                continue
            sid = str(seq.id)
            armed = self._armed_hit(seq, sid)
            if armed is not None:
                yield seq, sid, *armed

    def _refresh_kept_leases(self, held) -> None:
        """Renew ahead of dispatch each of ``held`` (`_holdable`'s) whose newest
        lease is getting old: a lookup's past `_REFRESH_LOOKUP_S`, a kept one's
        past `_REFRESH_KEPT_S`."""
        self._harvest_kept_leases(prune=True)
        now = time.monotonic()
        items = []
        for seq, sid, hit, leased_at in held:
            if self._kept_lease_covers(seq, sid, hit, leased_at, now, _LEASE_TRUST_S):
                if now - self._kept_leases[sid].sent_at <= _REFRESH_KEPT_S:
                    continue
            elif leased_at is not None and now - leased_at <= _REFRESH_LOOKUP_S:
                continue
            items.append(self._keep_item(seq, sid, hit))
        if items:
            self._perf_bump("keep_window_items", self._lookup_client.keep_submit(items))

    def _lookup_pending_keeping(self, seq: Any) -> bool:
        return type(self).lookup_pending(self, seq) or self._waits_for_lease(
            seq, start_clock=True
        )

    def _lookup_would_defer_keeping(self, seq: Any) -> bool:
        return type(self).lookup_would_defer(self, seq) or self._waits_for_lease(
            seq, start_clock=False
        )

    def _waits_for_lease(self, seq: Any, *, start_clock: bool) -> bool:
        """Whether admission passes over ``seq``: its load would rest on a lease
        that neither its lookup (`_LOOKUP_REUSE_S`) nor a kept one
        (`_LEASE_TRUST_S`) still vouches for, `_GATE_MARGIN_S` ahead.

        Phase 2 (``start_clock``) asks the keeper for a request of the
        window (the prefetch's, or `_keep_leases_in_reach`'s), ahead of the
        rest of it, and starts its wait. Past
        the window (the DP vote walks every waiting request) and for the
        probes it only reads: such a request waits, unrefreshed and with no
        clock, until the window takes it. The wait ends after
        `OFFLOAD_LOOKUP_DEFER_S`, or once the refresh failed: the dispatch
        then renews as without the keeper.
        """
        if getattr(seq, "status", None) != SequenceStatus.WAITING:
            return False
        sid = str(seq.id)
        armed = self._armed_hit(seq, sid)
        if armed is None:
            return False
        hit, leased_at = armed
        start_clock = start_clock and sid in self._keep_window
        now = time.monotonic()
        trusted = _LOOKUP_REUSE_S - _GATE_MARGIN_S
        if leased_at is not None and now - leased_at <= trusted:
            self._lease_wait_since.pop(sid, None)
            return False
        self._harvest_kept_leases()
        trust = _LEASE_TRUST_S - _GATE_MARGIN_S
        if self._kept_lease_covers(seq, sid, hit, leased_at, now, trust):
            self._lease_wait_since.pop(sid, None)
            return False
        first = self._lease_wait_since.get(sid)
        failed = self._keep_failed_at.get(sid)
        if first is not None and failed is not None and failed >= first:
            return False
        expired = first is not None and now - first > envs.OFFLOAD_LOOKUP_DEFER_S
        if not start_clock:
            return not expired
        if expired:
            self._perf_bump("lease_wait_expired")
            return False
        item = self._keep_item(seq, sid, hit)
        if self._lookup_client.keep_submit([item], gate=True):
            self._perf_bump("keep_gate_items")
        if first is None:
            self._lease_wait_since[sid] = now
            self._perf_bump("lease_waited")
        self._perf_bump("lease_wait_passes")
        return True

    def _release_lookup_keeping(self, sid: str) -> None:
        self._kept_leases.pop(sid, None)
        self._lease_wait_since.pop(sid, None)
        self._keep_failed_at.pop(sid, None)
        self._lookup_client.keep_forget(sid)
        type(self)._release_lookup(self, sid)

    def _load_image_hashes(self, seq: Any) -> tuple[int, ...]:
        """The state images a load of ``seq`` reads beside its chunks; the
        state tier's joint load names one."""
        return ()

    def _armed_hit(self, seq: Any, sid: str) -> tuple[int, float | None] | None:
        """``(hit, lease)`` of the tier answer ``seq``'s coming load rests on:
        ``lease`` is when the lookup a dispatch trusts was sent, None for a
        remembered hit. None when no load is armed and no lookup answered."""
        held = self._lookup_results.get(sid)
        if held is not None:
            if held[0] is not seq or not held[1] or sid not in self._load_specs:
                return None
            return int(held[1]), self._looked_up_at.get(sid)
        memo = (self._tier_hit_memo or {}).get(sid)
        if memo is not None and memo[0]() is seq:
            if not memo[1] or sid not in self._load_specs:
                return None
            return int(memo[1]), None
        return self._lookup_client.peek(sid, seq=seq)

    def _kept_lease_usable(
        self,
        seq: Any,
        lease: KeptLease,
        now: float,
        trust: float,
        looked_up_at: float | None,
    ) -> bool:
        """Whether ``lease`` still vouches for a load of ``seq`` at ``now``: at
        most ``trust`` old, sent after the lookup behind the hit, and no pool
        tainted since (a tainted pool holds nothing a load may read)."""
        return (
            lease.seq is seq
            and now - lease.sent_at <= trust
            and (looked_up_at is None or lease.sent_at >= looked_up_at)
            and lease.tainted == self._lookup_client.backend.tainted_pools()
        )

    def _kept_lease_covers(
        self,
        seq: Any,
        sid: str,
        hit: int,
        leased_at: float | None,
        now: float,
        trust: float,
    ) -> bool:
        """Whether ``sid``'s kept lease is usable and asked chunks up to ``hit``."""
        lease = self._kept_leases.get(sid)
        newest = leased_at if leased_at is not None else self._looked_up_at.get(sid)
        return (
            lease is not None
            and self._kept_lease_usable(seq, lease, now, trust, newest)
            and lease.last >= int(hit) // self.chunk_size
        )

    def _keep_item(self, seq: Any, sid: str, hit: int) -> tuple:
        """The keeper's item for ``seq``: chunks up to ``hit`` and the images its
        lookup found; the keys are built on the keeper's thread."""
        images = ()
        if self._lookup_client.backend.image_probe is not None:
            images = tuple(getattr(seq, "_store_found_images", ()) or ())
        return (sid, seq, int(hit) // self.chunk_size, images)

    def _harvest_kept_leases(self, *, prune: bool = False) -> None:
        """File the keeper's answers for requests still waiting, or admitted
        and not dispatched yet. ``prune`` (once a pass) also drops leases past
        the read lease and takes the keeper's counters."""
        client = self._lookup_client
        now = time.monotonic()
        for sid, lease in client.keep_take().items():
            if lease is KEEP_FAILED:
                self._perf_bump("keep_failed")
                if sid in self._lease_wait_since:
                    self._keep_failed_at[sid] = now
                continue
            seq = lease.seq
            if (
                getattr(seq, "status", None) != SequenceStatus.WAITING
                and self._reqs_need_recv.get(sid) is not seq
            ):
                continue  # dispatched, finished or aborted meanwhile
            self._kept_leases[sid] = lease
            self._keep_failed_at.pop(sid, None)
        if not prune:
            return
        for sid, lease in list(self._kept_leases.items()):
            if now - lease.sent_at > _READ_LEASE_S:
                del self._kept_leases[sid]
        for name, value in client.keep_stats().items():
            if value:
                self._perf_bump(name, value)


__all__ = [
    "MooncakeStoreOffloadScheduler",
    "monotonic_clock_id",
    "prompt_chunk_hashes",
    "require_monotonic_clock_id",
]
