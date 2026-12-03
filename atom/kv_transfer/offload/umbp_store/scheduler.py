# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Scheduler side of the UMBP offload.

The policy, the digest-carrying requests and the paced save retries are the
store-agnostic :class:`KVStoreOffloadScheduler`'s. This module answers the one
question it asks a transport, how much of a prompt the server holds. Unlike a
Mooncake Store: one server instead of pools, no read leases (a UMBP lookup
holds nothing, so nothing is renewed before a load; the base dispatches it as
it is), and no cross-client taint marker (see :mod:`.taint`).
"""

from __future__ import annotations

import copy
import logging
import os
import threading
import time
import weakref
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Any

from atom.kv_transfer.disaggregation.types import LoadOperationId, SaveOperationId
from atom.kv_transfer.offload import config as offcfg
from atom.kv_transfer.offload._offload_common import (
    max_pending_saves,
    validated_kv_role,
)
from atom.kv_transfer.offload.hybrid.kimi_k3.state_face import (
    K3StateTierSchedulerMixin,
)
from atom.kv_transfer.offload.kv_store import scheduler as _store_scheduler
from atom.kv_transfer.offload.kv_store.keys import DIGEST_BYTES
from atom.kv_transfer.offload.kv_store.scheduler import (
    LOOKUP_BACKOFF_S,
    LOOKUP_RECONNECT_INTERVAL_S,
    LOOKUP_WARNING_INTERVAL_S,
    KVStoreOffloadScheduler,
    LookupWarnings,
    StoreLookupBase,
    pause_lookups,
    prompt_chunk_hashes,
    save_dispatch_fields,
)
from atom.kv_transfer.offload.lazy_save import LazySaveSchedulerMixin
from atom.kv_transfer.offload.metadata import LMCacheReqMeta, SaveSpec
from atom.kv_transfer.offload.miss_accounting import MissAccountant
from atom.kv_transfer.offload.tier_index import TierIndex
from atom.kv_transfer.offload.umbp_store import taint
from atom.kv_transfer.offload.umbp_store.client import UMBPStoreClient
from atom.kv_transfer.offload.umbp_store.config import (
    UMBPStoreOffloadConfig,
    check_engine_compatibility,
    endpoint_key,
    kv_load_workers,
    parse_umbp_store_config,
    rank_lookup_addresses,
    state_load_workers,
    store_namespace,
)
from atom.model_engine.state_lineage import StateImageLineage
from atom.utils import envs

logger = logging.getLogger("atom")


def load_workers_env() -> int | None:
    """``OFFLOAD_LOAD_WORKERS`` when it is set, else None (the worker then runs
    as many KV load threads as image load threads, `config.kv_load_workers`).
    Read by both halves, so the scheduler bounds its early loads by the
    threads the workers really run."""
    if os.environ.get("OFFLOAD_LOAD_WORKERS", "").strip():
        return envs.OFFLOAD_LOAD_WORKERS
    return None


# A prefetched answer older than this is asked again at admission: the server
# evicts on its own, and a stale hit only costs a failed all-or-nothing load,
# but a fresh one is cheap once the request is at the head.
_ANSWER_TTL_S = 2.0
# Answers nobody consumed (the request finished, or was admitted on a
# remembered hit) are dropped after this many TTLs.
_ANSWER_KEEP_TTLS = 8


def require_monotonic_clock_id() -> str:
    """The boot ID the saves are timed on, or a refusal to start without one."""
    return _store_scheduler.require_monotonic_clock_id("the UMBP offload")


class _ServerLookup(StoreLookupBase):
    """The chunked scheduler's lookup client, answered by the UMBP server.

    A lookup asks ``batch_exists`` for every rank's key of each chunk (split
    into batches by the client); it grants nothing, so a chunk found may be
    evicted before its load, whose all-or-nothing get then fails.

    UMBP answers a failed RPC as every key absent, so a lookup cannot tell a
    server that did not answer from one that holds nothing: that costs a miss,
    never a wrong hit. Each call waits at most ``umbp_store.lookup_timeout_ms``
    and then answers every key absent too. A lookup answers None, which the
    scheduler retries later, when it got no answer it can use: the call
    raised, it took the whole deadline, or the server is not asked for a
    while (``_client_to_ask``) because it could not be reached or its last
    lookup raised or was slow.

    **Off the scheduler thread** (``umbp_store.lookup_threads`` > 0, the
    default): the chunked base prefetches the head of the waiting queue
    (`prefetch_lookups` -> :meth:`submit`); each prefetch asks for every chunk
    of the prompt and keeps the per-chunk answer, so admission can read the
    run from wherever its lookup starts -- chunk 0, or past the HBM hit when
    the tier holds what HBM evicted (``save_policy: lazy``), which is not known
    when the prefetch is sent. While a prefetch is in flight the base passes
    the request over (`lookup_pending`, bounded by ``OFFLOAD_LOOKUP_DEFER_S``).
    A lookup with no fresh answer asks for its own chunks on the lookup thread
    and waits for it. Every call to the server runs on the lookup threads,
    each with its own client, never on the scheduler thread.

    A request whose HBM hit leaves less than the load floor is admitted
    without its prefetch's answer (`detach_lookup`, by default on): the base
    discards the prefetch (:meth:`discard`) and later reads the run from the
    prompt's head it found (:meth:`pop_discarded_hits`, which
    `reconcile_detached_lookups` takes). A UMBP lookup holds nothing on the
    server, so a discarded one has nothing else to release.

    A server this process has marked (:mod:`.taint`) holds nothing for the
    lookups. The mark is this process's only; the workers, which place it,
    refuse their own loads either way.

    **Under PP across nodes** every stage puts to its own node's server, so a
    lookup asks each node's server (``umbp_store.lookup_addresses``,
    `rank_lookup_addresses`) for that node's ranks' keys, one call per server
    in turn, and puts each answer back at its ranks' places. A chunk counts
    only when every rank holds it, so a server that gives no usable answer
    leaves the whole lookup unanswered.

    The clients are opened on the first lookup, not at construction: every PP
    stage builds a scheduler, and only the head ever schedules. When a server
    cannot be reached, or its lookup raised or was slow, no server is asked
    for a while (``LOOKUP_RECONNECT_INTERVAL_S``, ``LOOKUP_BACKOFF_S``).
    """

    def __init__(
        self,
        cfg: UMBPStoreOffloadConfig,
        *,
        namespace: str,
        world: int,
        chunk_tokens: int,
        rank_addresses: list[str] | None = None,
    ) -> None:
        """``rank_addresses``: per rank, the server holding its objects
        (`rank_lookup_addresses`); ``umbp_store.address`` for every rank by
        default."""
        super().__init__(namespace=namespace, world=world, chunk_tokens=chunk_tokens)
        self._cfg = cfg
        # Per server asked, its ranks in rank order.
        self._servers: dict[str, list[int]] = {}
        for rank, address in enumerate(rank_addresses or [cfg.address] * self._world):
            self._servers.setdefault(address, []).append(rank)
        # Servers whose mark (`taint`) in this process empties every lookup.
        self._marked_by = tuple(dict.fromkeys((cfg.address, *self._servers)))
        # The synchronous clients (``lookup_threads`` 0), per server.
        self.clients: dict[str, UMBPStoreClient] = {}
        self.paused_until = 0.0
        # Under ``lookup_addresses``, the servers where every rank asked of
        # them was found to have put its endpoint beacon, and when to look
        # again at one where some had not (`_endpoints_found`).
        self._endpoint_check = bool(cfg.lookup_addresses)
        self._endpoints_ok: set[str] = set()
        self._endpoints_recheck_at: dict[str, float] = {}
        self.endpoint_mismatch = 0
        self._warnings = LookupWarnings("UMBP offload")
        self._threads = int(cfg.lookup_threads)
        self._pool: ThreadPoolExecutor | None = None
        # One client per lookup thread: the scheduler thread never calls one.
        self._local = threading.local()
        self._lock = threading.Lock()
        # sid -> the prefetch in flight; sid -> (weak seq, chunks, per-chunk
        # answer or None for no answer, answered at).
        self._inflight: dict[str, Future] = {}
        self._answers: dict[str, tuple[Any, int, list[bool] | None, float]] = {}
        # Discarded lookups (`detach_lookup`): those still in flight, and the
        # runs from the prompt's head of those answered, for
        # `pop_discarded_hits`.
        self._orphans: set[str] = set()
        self._discarded_hits: dict[str, int] = {}
        self.prefetched = 0
        self.prefetch_answers_used = 0
        self.prefetch_answers_stale = 0

    @property
    def client(self) -> UMBPStoreClient | None:
        """The synchronous client of the first server asked (node 0's)."""
        return self.clients.get(next(iter(self._servers)))

    # -- the scheduler's lookup ------------------------------------------
    def lookup(
        self, seq: Any, lookup_id: str | None = None, start_chunk: int = 0
    ) -> int | None:
        """Tokens of ``seq``'s prompt prefix the server holds on every rank,
        counted from the prompt's head: the run of held chunks from
        ``start_chunk`` (0, or the HBM hit under ``save_policy: lazy``), 0 if
        it holds none of them.

        None, not 0, when the server could not be asked: the scheduler retries
        a non-answer later, where a 0 would be remembered as a miss.
        """
        started = time.perf_counter()
        hashes = prompt_chunk_hashes(seq, self._chunk_tokens)
        chunks = len(hashes) // DIGEST_BYTES
        if not chunks:
            return 0
        start = min(max(0, int(start_chunk)), chunks)
        if start == chunks:
            return 0
        answer, first, prefetched = None, start, False
        if lookup_id is not None:
            answer = self._take_answer(str(lookup_id), seq, chunks)
            if answer is not None:
                first, prefetched = 0, True
        if answer is None:
            answer = self._run(self._presence, hashes, start, chunks)
            if answer is None:
                return None
        run = 0
        for held in answer[start - first :]:
            if not held:
                break
            run += 1
        hit = (start + run) * self._chunk_tokens if run else 0
        logger.debug(
            "[OFFLOAD-LOOKUP] lookup_id=%s chunks=%d start=%d hit=%d "
            "prefetched=%s elapsed_ms=%.2f",
            lookup_id,
            chunks,
            start,
            hit,
            prefetched,
            (time.perf_counter() - started) * 1000,
        )
        return hit

    def peek(self, seq: Any, lookup_id: str, start_chunk: int) -> int | None:
        """The run a fresh prefetched answer gives from ``start_chunk``, in
        tokens from the prompt's head (0 if none held); None without one.
        Consumes nothing and sends nothing (`tier_probe`)."""
        with self._lock:
            entry = self._answers.get(str(lookup_id))
        if entry is None:
            return None
        ref, chunks, answer, at = entry
        if ref() is not seq or answer is None:
            return None
        if time.monotonic() - at > _ANSWER_TTL_S:
            return None
        start = min(max(0, int(start_chunk)), chunks)
        run = 0
        for held in answer[start:]:
            if not held:
                break
            run += 1
        return (start + run) * self._chunk_tokens if run else 0

    def clear_lookup_status(self, lookup_id: str) -> None:
        """Forget ``lookup_id``'s prefetch: a UMBP lookup holds nothing."""
        with self._lock:
            self._answers.pop(str(lookup_id), None)
            self._inflight.pop(str(lookup_id), None)
            self._orphans.discard(str(lookup_id))

    # -- the asynchronous protocol of the chunked base ----------------------
    def submit(self, seq: Any, lookup_id: str) -> bool:
        """Prefetch ``seq``'s per-chunk answer on a lookup thread; False when
        nothing was sent (no threads, a paused server, an empty prompt, or a
        prefetch of it already in flight or answered within the TTL). An
        answer past the TTL is asked again; the new one replaces it."""
        if self._threads <= 0 or time.monotonic() < self.paused_until:
            return False
        sid = str(lookup_id)
        hashes = prompt_chunk_hashes(seq, self._chunk_tokens)
        chunks = len(hashes) // DIGEST_BYTES
        if not chunks:
            return False
        # Marked in flight before the job can run, so the job's own pop on
        # completion can never be undone by this thread: a done placeholder
        # until the real future replaces it (a lookup that meets the
        # placeholder finds no answer yet and asks itself).
        placeholder: Future = Future()
        placeholder.set_result(None)
        with self._lock:
            if sid in self._inflight or self._fresh_answer_locked(sid):
                return False
            # A stale answer goes now, so that no reader takes it while the
            # new one is in flight (`_take_answer` waits for that one).
            self._answers.pop(sid, None)
            self._inflight[sid] = placeholder
        try:
            future = self._executor().submit(
                self._prefetch_job, hashes, chunks, sid, _weak(seq)
            )
        except Exception:
            with self._lock:
                if self._inflight.get(sid) is placeholder:
                    del self._inflight[sid]
            raise
        with self._lock:
            if self._inflight.get(sid) is placeholder:
                self._inflight[sid] = future
        self.prefetched += 1
        return True

    def pending_ids(self):
        """The prefetches in flight or answered within the TTL. One whose
        answer is older is not pending: the chunked base's prefetch asks again
        (`prefetch_lookups`)."""
        with self._lock:
            return set(self._inflight) | {
                sid for sid in self._answers if self._fresh_answer_locked(sid)
            }

    def is_pending(self, lookup_id) -> bool:
        with self._lock:
            return str(lookup_id) in self._inflight

    def poll(self, lookup_id) -> bool:
        """Whether ``lookup_id``'s prefetch has answered (or none is in flight)."""
        return not self.is_pending(lookup_id)

    def discard(self, lookup_id) -> None:
        """Forget a prefetch its request will never read (`detach_lookup`).

        An answered one reports its run from the prompt's head to
        :meth:`pop_discarded_hits` now, one in flight once it answers; one
        that got no answer reports nothing.
        """
        sid = str(lookup_id)
        with self._lock:
            entry = self._answers.pop(sid, None)
            if entry is not None:
                self._report_discarded_locked(sid, entry[2])
            elif sid in self._inflight:
                self._orphans.add(sid)

    def pop_discarded_hits(self) -> dict[str, int]:
        """Discarded lookups' runs from the prompt's head, in tokens, answered
        since the last call (`reconcile_detached_lookups`)."""
        with self._lock:
            hits, self._discarded_hits = self._discarded_hits, {}
        return hits

    def _report_discarded_locked(self, sid: str, answer: list[bool] | None) -> None:
        if answer is None:
            return
        run = 0
        for held in answer:
            if not held:
                break
            run += 1
        self._discarded_hits[sid] = run * self._chunk_tokens

    def answered(self, lookup_id) -> bool:
        with self._lock:
            return str(lookup_id) in self._answers

    def usable(self, lookup_id) -> bool:
        """Whether an answer a lookup takes without asking the server again
        (`_take_answer`) is held: within the TTL, and not a failed prefetch.
        For any other answer the lookup asks the server synchronously, on the
        scheduler thread (`UMBPStoreOffloadScheduler.lookup_ready`)."""
        sid = str(lookup_id)
        with self._lock:
            return self._fresh_answer_locked(sid) and self._answers[sid][2] is not None

    def _fresh_answer_locked(self, sid: str) -> bool:
        """Whether ``sid`` has an answer within the TTL; under ``_lock``."""
        entry = self._answers.get(sid)
        return entry is not None and time.monotonic() - entry[3] <= _ANSWER_TTL_S

    def pump(self) -> None:
        """Drop answers nobody consumed."""
        cutoff = time.monotonic() - _ANSWER_KEEP_TTLS * _ANSWER_TTL_S
        with self._lock:
            stale = [
                sid
                for sid, (ref, _, _, at) in self._answers.items()
                if at < cutoff or ref() is None
            ]
            for sid in stale:
                del self._answers[sid]

    def close(self) -> None:
        pool, self._pool = self._pool, None
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)

    # -- internals ------------------------------------------------------------
    def _executor(self) -> ThreadPoolExecutor:
        if self._pool is None:
            self._pool = ThreadPoolExecutor(
                max_workers=max(1, self._threads), thread_name_prefix="umbp-lookup"
            )
        return self._pool

    def _run(self, fn, *args):
        """``fn(*args)`` on a lookup thread when there are any, else here."""
        if self._threads <= 0:
            return fn(*args)
        return self._executor().submit(fn, *args).result()

    def _prefetch_job(self, hashes: bytes, chunks: int, sid: str, ref) -> None:
        try:
            answer = self._presence(hashes, 0, chunks)
        except Exception:  # a lost prefetch costs a sync lookup
            logger.warning(
                "UMBP offload: prefetched lookup %s failed", sid, exc_info=True
            )
            answer = None
        with self._lock:
            self._inflight.pop(sid, None)
            if sid in self._orphans:
                self._orphans.discard(sid)
                self._report_discarded_locked(sid, answer)
                return
            self._answers[sid] = (ref, chunks, answer, time.monotonic())

    def _take_answer(self, sid: str, seq: Any, chunks: int) -> list[bool] | None:
        """Consume ``sid``'s prefetched per-chunk answer, waiting (bounded) for
        one in flight; None when there is none fresh for this prompt."""
        with self._lock:
            future = self._inflight.get(sid)
        if future is not None:
            try:
                future.result(timeout=self._cfg.lookup_timeout_ms / 1000.0 + 1.0)
            except FutureTimeout:
                return None
            except Exception:  # noqa: BLE001  # the job logs its own failures
                return None
        with self._lock:
            entry = self._answers.pop(sid, None)
        if entry is None:
            return None
        ref, answered_chunks, answer, at = entry
        if ref() is not seq or answered_chunks != chunks or answer is None:
            return None
        if time.monotonic() - at > _ANSWER_TTL_S:
            self.prefetch_answers_stale += 1
            return None
        self.prefetch_answers_used += 1
        return answer

    def _presence(self, hashes: bytes, first: int, last: int) -> list[bool] | None:
        """Per chunk of ``[first, last)``, whether every rank's object is held;
        None when a server gave no usable answer (which pauses lookups)."""
        count = last - first
        if any(taint.reason(address) is not None for address in self._marked_by):
            return [False] * count
        # Per key of `_rank_keys` over every rank, filled server by server.
        present: list[bool] = [False] * (self._world * count)
        for address, ranks in self._servers.items():
            if self._endpoint_check and address not in self._endpoints_ok:
                found = self._endpoints_found(address, ranks)
                if found is None:
                    return None
                if not found:
                    return [False] * count  # not where its ranks put: all miss
            # Tail first: the server refreshes what a lookup finds in the order
            # it is named (`_tail_first_keys`), each server its own ranks.
            answers = self._ask(
                address, self._tail_first_keys(hashes, first, last, ranks)
            )
            if answers is None:
                return None
            answers = self._rank_major(answers, count, len(ranks))
            for index, rank in enumerate(ranks):
                present[rank * count : (rank + 1) * count] = answers[
                    index * count : (index + 1) * count
                ]
        # Per rank, the run from `first`; the objects past the shortest run are
        # stranded (another rank lacks the chunk).
        held, _ = self._rank_prefixes(present, count)
        shortest = min(held)
        self._count_lookup(
            sum(n - shortest for n in held),
            # Per node's server, in node order: each evicts on its own.
            node_runs=[min(held[rank] for rank in r) for r in self._servers.values()],
        )
        world = self._world
        return [
            all(present[rank * count + index] for rank in range(world))
            for index in range(count)
        ]

    def _endpoints_found(self, address: str, ranks: list[int]) -> bool | None:
        """Whether every rank in ``ranks`` put its endpoint beacon on the server
        at ``address``, under the namespace this scheduler computed; None when
        the server gave no usable answer.

        Every rank puts one at startup (`endpoint_key`), before the engine
        takes requests. One missing means the head asks the wrong server for
        that rank's objects -- a wrong ``lookup_addresses`` entry -- or the
        nodes compute different namespaces (model path, dtypes, environment),
        and every lookup would miss in silence: that is said once a minute,
        the server is looked at again as often, and lookups answer every chunk
        absent meanwhile (``umbp_endpoint_mismatch``).
        """
        now = time.monotonic()
        if now < self._endpoints_recheck_at.get(address, 0.0):
            return False
        answers = self._ask(address, [endpoint_key(self._namespace, r) for r in ranks])
        if answers is None:
            return None
        missing = [rank for rank, held in zip(ranks, answers, strict=True) if not held]
        if missing:
            self._endpoints_recheck_at[address] = now + LOOKUP_WARNING_INTERVAL_S
            self.endpoint_mismatch = 1
            logger.error(
                "UMBP offload: rank(s) %s did not put their endpoint beacons on "
                "the server at %s, which the PP head asks for their objects: a "
                "wrong umbp_store.lookup_addresses entry, or a key namespace "
                "that differs between nodes (%s here). Every lookup answers "
                "every chunk absent; the server is looked at again in %.0fs",
                missing,
                address,
                self._namespace,
                LOOKUP_WARNING_INTERVAL_S,
            )
            return False
        if self._endpoints_recheck_at.pop(address, None) is not None:
            logger.info(
                "UMBP offload: every endpoint beacon is now on the server at %s",
                address,
            )
        self._endpoints_ok.add(address)
        self.endpoint_mismatch = int(bool(self._endpoints_recheck_at))
        return True

    def _ask(self, address: str, keys: list[str]) -> list[bool] | None:
        """``batch_exists`` of ``keys`` at the server at ``address``; None when
        it gave no usable answer, which pauses every lookup."""
        client = self._client_to_ask(address)
        if client is None:
            return None
        asked_at = time.monotonic()
        try:
            answers = client.exists(keys)
        except Exception as exc:  # noqa: BLE001  # the server is not asked a while
            self._warn(
                "the UMBP server at %s failed a lookup of %d keys; it is not "
                "asked for %.0fs",
                address,
                len(keys),
                pause_lookups(self, LOOKUP_BACKOFF_S, asked_at),
                exc_info=exc,
                server=address,
            )
            return None
        waited_ms = (time.monotonic() - asked_at) * 1000
        if waited_ms >= self._cfg.lookup_timeout_ms:
            # Past the deadline Mori answers every key absent: not an answer.
            self._warn(
                "the UMBP server at %s took %.0f ms to answer a lookup of %d "
                "keys (umbp_store.lookup_timeout_ms=%d); it is not asked for %.0fs",
                address,
                waited_ms,
                len(keys),
                self._cfg.lookup_timeout_ms,
                pause_lookups(self, LOOKUP_BACKOFF_S, asked_at),
                server=address,
            )
            return None
        return answers

    def _client_to_ask(self, address: str | None = None) -> UMBPStoreClient | None:
        """This thread's client of the server at ``address`` (the first one
        asked by default), connecting it if needed; None while paused or when
        it cannot connect (which pauses lookups)."""
        if time.monotonic() < self.paused_until:
            return None
        address = next(iter(self._servers)) if address is None else address
        threaded = self._threads > 0
        if threaded:
            clients = getattr(self._local, "clients", None)
            if clients is None:
                clients = self._local.clients = {}
        else:
            clients = self.clients
        client = clients.get(address)
        if client is not None:
            return client
        started = time.monotonic()
        try:
            # Lookups only: no memory is registered.
            client = UMBPStoreClient(
                address=address,
                startup_timeout_ms=self._cfg.startup_timeout_ms,
                lookup_timeout_ms=self._cfg.lookup_timeout_ms,
            )
        except Exception:
            pause = pause_lookups(self, LOOKUP_RECONNECT_INTERVAL_S, started)
            logger.warning(
                "UMBP offload: the scheduler cannot reach the server at %s; "
                "lookups do not ask it for the next %.0fs",
                address,
                pause,
                exc_info=True,
            )
            return None
        clients[address] = client
        logger.info(
            "UMBP offload: scheduler lookups use %s (%s)",
            address,
            f"{self._threads} lookup thread(s)" if threaded else "synchronous",
        )
        return client

    def _warn(
        self,
        message: str,
        *args: Any,
        exc_info: Any = None,
        server: str | None = None,
    ) -> None:
        """At most one warning per server (``umbp_store.address`` by default)
        and `LOOKUP_WARNING_INTERVAL_S`."""
        self._warnings.warn(
            server or self._cfg.address, message, *args, exc_info=exc_info
        )


def _sid_of(req_id: Any) -> str:
    return str(req_id.req_id if isinstance(req_id, LoadOperationId) else req_id)


def _weak(seq: Any):
    try:
        return weakref.ref(seq)
    except TypeError:
        return lambda seq=seq: seq


class UMBPStoreOffloadScheduler(KVStoreOffloadScheduler):
    """Chunked offload scheduling with a UMBP standalone server as the tier
    (``save_policy: eager``: every computed prompt chunk is put after its
    prefill).

    Early tier load (``ATOM_UMBP_EARLY_LOAD``, off by default, with lookup
    threads): a waiting request whose prefetched lookup answered is admitted
    and parked for its load on any tick, wherever it waits
    (`Scheduler._early_load_tier_prefixes`), and prefills at its turn once the
    load has landed -- for Kimi-K3 both legs (`_JointPark`).
    """

    LABEL = "UMBP offload"

    def __init__(self, config: Any) -> None:
        kvc = config.kv_transfer_config or {}
        validated_kv_role(kvc)
        cfg = parse_umbp_store_config(kvc)
        check_engine_compatibility(cfg, config)
        require_monotonic_clock_id()
        world = offcfg.lmcache_replica_world_size(config)
        namespace = store_namespace(config, cfg.chunk_tokens)
        # One server per node: each rank's objects are on its node's.
        rank_addresses = rank_lookup_addresses(cfg, config, world)
        servers = list(dict.fromkeys(rank_addresses))
        super().__init__(
            config,
            store_cfg=cfg,
            namespace=namespace,
            world=world,
            lookup_client=_ServerLookup(
                cfg,
                namespace=namespace,
                world=world,
                chunk_tokens=cfg.chunk_tokens,
                rank_addresses=rank_addresses,
            ),
            endpoint=(
                f"server={servers[0]}"
                if len(servers) == 1
                else f"lookup servers (one per node)={','.join(servers)}"
            ),
        )
        # What the server is known to hold, for `tier_probe` ranking only.
        self._tier_index: TierIndex | None = (
            TierIndex(cfg.tier_index_chunks) if cfg.tier_index_chunks else None
        )
        # ATOM_OFFLOAD_MISS_ACCOUNTING: where each prompt's reusable prefix went.
        self._miss_accounting: MissAccountant | None = None
        if (
            envs.ATOM_OFFLOAD_MISS_ACCOUNTING
            and envs.ATOM_OFFLOAD_MISS_ACCOUNTING_CHUNKS
        ):
            self._miss_accounting = MissAccountant(
                envs.ATOM_OFFLOAD_MISS_ACCOUNTING_CHUNKS,
                cfg.chunk_tokens,
                f"umbp_store save_policy={cfg.save_policy}",
            )
        # The early tier load (`Scheduler._early_load_tier_prefixes`) starts a
        # load only on an answer the scheduler reads without a round trip
        # (`lookup_ready`): a prefetched one, so not with synchronous lookups.
        self.supports_early_load = bool(envs.ATOM_UMBP_EARLY_LOAD) and (
            int(cfg.lookup_threads) > 0
        )
        self.early_load_inflight_cap: int | None = self._early_load_inflight_cap(cfg)
        self._log_early_load(int(cfg.lookup_threads))

    def _early_load_inflight_cap(self, cfg: UMBPStoreOffloadConfig) -> int:
        """Early loads in flight at once: the KV loads each stage's worker runs
        at once (its load threads). A further early load would only queue
        there, holding its blocks."""
        return kv_load_workers(
            cfg, load_workers_env(), envs.ATOM_UMBP_STATE_LOAD_WORKERS
        )

    def _log_early_load(self, lookup_threads: int) -> None:
        """One INFO line: whether a GPU run has the early tier load armed."""
        if self.supports_early_load:
            logger.info(
                "UMBP offload: early tier load on (ATOM_UMBP_EARLY_LOAD=1): a "
                "waiting request's load starts once its prefetched lookup "
                "answers, on any tick; bounded by "
                "ATOM_OFFLOAD_EARLY_LOAD_KV_WATERMARK=%.2f and "
                "ATOM_OFFLOAD_EARLY_LOAD_MAX_FRAC=%.2f of the KV pool and of "
                "the Active Slots, and by %d in flight (the KV load threads; a "
                "Kimi-K3 tier also by its image load threads); stands down "
                "while a load is late or the queue grows as prefill "
                "throughput falls",
                envs.ATOM_OFFLOAD_EARLY_LOAD_KV_WATERMARK,
                envs.ATOM_OFFLOAD_EARLY_LOAD_MAX_FRAC,
                int(self.early_load_inflight_cap or 0),
            )
        elif not envs.ATOM_UMBP_EARLY_LOAD:
            logger.info(
                "UMBP offload: early tier load off (ATOM_UMBP_EARLY_LOAD=0): "
                "loads start from the admission pass only"
            )
        else:
            logger.info(
                "UMBP offload: early tier load off: umbp_store.lookup_threads "
                "is %d and it needs prefetched lookups; loads start from the "
                "admission pass only",
                lookup_threads,
            )

    def lookup_ready(self, seq: Any) -> bool:
        """Whether `seq`'s answer can be consumed without a round trip: held
        from a lookup already taken, or prefetched within the TTL
        (`_ServerLookup.usable`). The early tier load starts a load only on
        such an answer; a stale or failed prefetch is not one -- its lookup
        would ask the server on the scheduler thread -- and is asked again by
        the next prefetch (`_ServerLookup.pending_ids`)."""
        sid = str(seq.id)
        held = self._lookup_results.get(sid)
        if held is not None:
            return held[0] is seq
        return self._lookup_client.usable(sid)

    def build_connector_meta(self):
        # A request admitted without its lookup's answer (`detach_lookup`) is
        # settled here, as the MP scheduler settles its own: its save floor
        # follows the run the discarded lookup found, and the request is
        # forgotten once that lookup answered or ended.
        self.reconcile_detached_lookups()
        return super().build_connector_meta()

    def _prompt_digests(self, seq: Any, num_tokens: int) -> list[bytes]:
        """The store digests of `seq`'s first `num_tokens // chunk` chunks."""
        hashes = prompt_chunk_hashes(seq, int(self.chunk_size))
        n = min(int(num_tokens) // int(self.chunk_size), len(hashes) // DIGEST_BYTES)
        return [hashes[i * DIGEST_BYTES : (i + 1) * DIGEST_BYTES] for i in range(n)]

    # -- miss accounting (ATOM_OFFLOAD_MISS_ACCOUNTING) ----------------------
    def update_state_after_alloc(self, seq: Any) -> None:
        accounting = self._miss_accounting
        if accounting is None or not self._do_load:
            super().update_state_after_alloc(seq)
            return
        sid = str(seq.id)
        # Read before the base spends the remembered hit.
        tier_hit = self._last_tier_hit(seq, sid) or 0
        super().update_state_after_alloc(seq)
        spec = self._load_specs.get(sid)
        load = 0
        if spec is not None and spec.can_load:
            # What the dispatch will load. The spec still starts at the HBM
            # frontier of the lookup, before the allocation found the HBM hit;
            # the dispatch decides on a spec moved to that hit, so decide on a
            # copy here.
            loads, _reason, _hbm, _end, need, _chunk = self._decide_load_after_alloc(
                seq, copy.copy(spec)
            )
            load = need if loads else 0
        prompt = int(seq.num_prompt_tokens)
        accounting.admitted(
            sid,
            self._prompt_digests(seq, prompt),
            prompt_tokens=prompt,
            servable_tokens=self._loadable_hit(prompt, prompt),
            hbm_tokens=int(seq.num_cached_tokens),
            tier_hit_tokens=int(tier_hit),
            load_tokens=load,
        )

    def load_failed(self, req_id: Any) -> bool:
        if not super().load_failed(req_id):
            return False
        if self._miss_accounting is not None:
            self._miss_accounting.load_failed(_sid_of(req_id))
        return True

    def load_finished(self, req_id: Any) -> bool:
        if not super().load_finished(req_id):
            return False
        if self._miss_accounting is not None:
            self._miss_accounting.load_finished(_sid_of(req_id))
        return True

    def request_finished(self, seq: Any) -> None:
        accounting = self._miss_accounting
        if accounting is not None:
            # The prompt's KV now exists: the next prompt sharing it could reuse it.
            done = min(int(seq.num_hashed_tokens), int(seq.num_prompt_tokens))
            accounting.computed(self._prompt_digests(seq, done))
            accounting.forget(str(seq.id))
        super().request_finished(seq)

    def get_statistics(self) -> dict[str, int]:
        statistics = super().get_statistics()
        lookup = self._lookup_client
        statistics.update(
            {
                "umbp_lookups": lookup.lookups,
                "umbp_uneven_lookups": lookup.uneven_lookups,
                "umbp_lookups_prefetched": lookup.prefetched,
                "umbp_prefetch_answers_used": lookup.prefetch_answers_used,
                "umbp_prefetch_answers_stale": lookup.prefetch_answers_stale,
                "umbp_endpoint_mismatch": lookup.endpoint_mismatch,
                "umbp_xnode_uneven_lookups": lookup.xnode_uneven_lookups,
                "umbp_xnode_lost_chunks": lookup.xnode_lost_chunks,
            }
        )
        for node, shortest in sorted(lookup.xnode_short_by_node.items()):
            statistics[f"umbp_xnode_short_node{node}"] = shortest
        if self._miss_accounting is not None:
            statistics.update(self._miss_accounting.statistics())
        return statistics

    def _tier_probe_start(self, num_hbm_tokens: int) -> int:
        """Where a lookup past an HBM hit of `num_hbm_tokens` starts: the whole
        prompt, since an eager tier holds what HBM holds too."""
        return 0

    def _tier_lookup(self, seq: Any, sid: str) -> int | None:
        chunk = int(self.chunk_size)
        start = int(self._tier_lookup_start(seq)) // chunk
        hit = self._lookup_client.lookup(seq, lookup_id=sid, start_chunk=start)
        if hit is not None and self._tier_index is not None:
            hashes = prompt_chunk_hashes(seq, chunk)
            chunks = len(hashes) // DIGEST_BYTES
            digests = [
                hashes[i * DIGEST_BYTES : (i + 1) * DIGEST_BYTES]
                for i in range(min(start, chunks), chunks)
            ]
            self._tier_index.observe_lookup(digests, max(0, int(hit) // chunk - start))
        return hit

    def tier_probe(self, seq: Any, num_hbm_tokens: int) -> int:
        """The prompt tokens the server likely holds past where `seq`'s lookup
        would start: from a fresh prefetched answer, else from the tier index;
        0 if neither knows. For `Scheduler._order_waiting` only: sends nothing
        and pins nothing."""
        if not self._do_load:
            return 0
        chunk = int(self.chunk_size)
        start = int(self._tier_probe_start(num_hbm_tokens)) // chunk
        hit = self._lookup_client.peek(seq, str(seq.id), start)
        if hit is not None:
            return hit
        index = self._tier_index
        if index is None:
            return 0
        hashes = prompt_chunk_hashes(seq, chunk)
        chunks = len(hashes) // DIGEST_BYTES
        pos = min(start, chunks)
        while (
            pos < chunks
            and hashes[pos * DIGEST_BYTES : (pos + 1) * DIGEST_BYTES] in index
        ):
            pos += 1
        return pos * chunk if pos > start else 0


class UMBPLazyStoreScheduler(LazySaveSchedulerMixin, UMBPStoreOffloadScheduler):
    """``umbp_store.save_policy: lazy``: a prompt block is put to the server
    only when HBM is about to evict it (`LazySaveSchedulerMixin`), so HBM and
    the server together hold more prefixes than an eager tier the size of the
    server's DRAM -- what a node whose DRAM is about its HBM's size needs.

    The tier holds what HBM evicted, so a lookup starts past the HBM hit
    (`needs_hbm_probe_before_lookup`); a demotion is an ordinary store save
    whose chunk i is block ``block_ids[i]`` under the digest of the prompt
    chunk that block holds, one chunk per KV block. Under PP the head builds
    the demotions and every stage stores its own layers of those blocks under
    its own keys; the demotion reports once every stage has (`PPKVAggregator`).
    """

    _lazy_label = "UMBP lazy"
    _lazy_demotion_req_id = "umbp-lazy-demotion"

    def __init__(self, config: Any) -> None:
        super().__init__(config)
        # The mixin's chain is the store's digest chain (`prompt_chunk_hashes`).
        self._prehashed = True
        self._init_lazy_save()
        logger.info(
            "UMBP offload: save_policy lazy (a block is put when HBM is about to "
            "evict it); at most %d demotions of %d blocks in flight",
            self._max_demotions,
            self._demotion_blocks,
        )

    def _check_lazy_backend(self, chunk: int) -> None:
        if envs.ATOM_OFFLOAD_LAZY_EXCLUSIVE:
            raise ValueError(
                "ATOM_OFFLOAD_LAZY_EXCLUSIVE is not supported with umbp_store: "
                "UMBP has no call that makes an object the next it evicts"
            )

    def _prefix_chunk_hashes(self, seq: Any, n_chunks: int) -> list[bytes]:
        hashes = prompt_chunk_hashes(seq, int(self.chunk_size))
        n = min(int(n_chunks), len(hashes) // DIGEST_BYTES)
        return [hashes[i * DIGEST_BYTES : (i + 1) * DIGEST_BYTES] for i in range(n)]

    def _demotion_request(
        self, operation: SaveOperationId, block_ids: list[int], hashes: list
    ) -> LMCacheReqMeta:
        return LMCacheReqMeta(
            req_id=operation.req_id,
            token_ids=[],
            block_ids=list(block_ids),
            save_spec=SaveSpec(skip_leading_tokens=0, can_save=True),
            save_operation=operation,
            chunk_hashes=b"".join(hashes),
            **save_dispatch_fields(),
        )


class _UMBPKimiK3(K3StateTierSchedulerMixin):
    """What Kimi-K3 adds to either UMBP scheduler: the KDA state tier's face.

    K3's MLA rows resume a prefix only beside the KDA state at its boundary,
    so a K3 request loads KV only at a boundary `BlockManager` picked for both
    legs (`_decide_load_after_alloc` clamps the KV leg to it and refuses any
    other), and its images move through the state face's queues and channels:
    the engine hands this scheduler the loads, stores and touches it decided
    (`Scheduler._publish_state_loads` / `_publish_state_stores`), every PP
    stage's worker moves its own image of each, and the reports come back on
    the state channels, ANDed over the stages by the PP head.
    """

    #: `MultiConnectorScheduler._state_tier_sub` routes the state face here
    #: (beside a P/D producer on a prefill node).
    has_state_tier = True

    def __init__(self, config: Any) -> None:
        super().__init__(config)
        self._init_state_tier_scheduler()
        # Each image store pins its checkpoint store entry until every stage
        # has copied it out, so the stores in flight are bounded like the KV
        # saves of a pipelined tier: scaled with the stages unless set.
        pp = int(getattr(config, "pipeline_parallel_size", 1) or 1)
        self._state_max_pending_saves = max_pending_saves(
            getattr(config, "kv_transfer_config", None) or {},
            envs.OFFLOAD_COPY_WORKERS,
            pp_size=pp,
        )
        self._state_stores_sent = 0
        self._state_loads_sent = 0
        self._state_touches_sent = 0
        logger.info(
            "UMBP offload: Kimi-K3 KDA state tier on (one image object per "
            "boundary and PP stage); at most %d image stores in flight",
            self._state_max_pending_saves,
        )

    def _early_load_inflight_cap(self, cfg: UMBPStoreOffloadConfig) -> int:
        """A joint load lands once both legs have: the image load threads bound
        the early loads in flight as the KV load threads do."""
        return min(
            super()._early_load_inflight_cap(cfg),
            state_load_workers(cfg, envs.ATOM_UMBP_STATE_LOAD_WORKERS),
        )

    @property
    def max_pending_saves(self) -> int:
        """The image stores in flight at once (`Scheduler._state_store_pending_cap`
        reads this). The KV leg's bound is the UMBP scheduler's own
        (`_may_emit_save`), unchanged."""
        return self._state_max_pending_saves

    def get_statistics(self) -> dict[str, int]:
        """The UMBP statistics plus the state face's: what was handed to the
        workers (stores, loads, touches). Read beside the BlockManager's
        `joint_boundaries` / `state_tier_boundaries` / `joint_skips` and the
        state index's counters (`state_offload_*` in the checkpoint fates),
        and the workers' ``[OFFLOAD-STATE-STATS]`` lines."""
        return {
            **super().get_statistics(),
            "umbp_state_store_cap": self._state_max_pending_saves,
            "umbp_state_stores_sent": self._state_stores_sent,
            "umbp_state_loads_sent": self._state_loads_sent,
            "umbp_state_touches_sent": self._state_touches_sent,
        }

    def build_connector_meta(self):
        meta = super().build_connector_meta()
        self._state_stores_sent += len(meta.state_stores)
        self._state_loads_sent += len(meta.state_loads)
        self._state_touches_sent += len(meta.state_touches)
        return meta


class UMBPK3StoreScheduler(_UMBPKimiK3, UMBPStoreOffloadScheduler):
    """Kimi-K3 on UMBP, ``save_policy: eager``: every computed prompt chunk's
    MLA rows are put after its prefill."""


class UMBPK3LazyStoreScheduler(_UMBPKimiK3, UMBPLazyStoreScheduler):
    """Kimi-K3 on UMBP, ``save_policy: lazy``: MLA rows are put when HBM is
    about to evict their blocks, and the KDA images with them.

    An image is no use without its rows, nor rows without an image at their
    boundary. Stored at READY, an image would reach the server well before the
    rows it belongs to (they leave only when HBM demotes them), age out of the
    server's LRU first and leave those rows unloadable; and a session that
    returns while its KV is still in HBM never reads it. So images follow
    their KV out of HBM instead (the BlockManager nominates none at READY):

    * T1, with the KV: a demotion that takes a block whose boundary has a
      READY image leases that image into the same step's stores, so rows and
      image reach the server together and age together. A spent anchor (read
      once by the next turn, which filed its successor) is left behind; an
      image the tier already holds is touched instead of stored again.
    * T2, before the checkpoint store spends it: while the store has fewer
      free entries than two batches of stores, its coldest READY images the
      tier lacks (spent anchors aside) are leased, so a session whose KV
      outlives its image in HBM can still resume from the tier's copy.

    Superseded images (`ATOM_UMBP_SKIP_SUPERSEDED_IMAGES`, on by default): an
    image whose boundary has a newer anchor on the same chain -- the next
    turn of a linear session filed one, and its image is still in HBM or the
    tier -- is neither leased (T1, T2) nor, once in the tier, touched beside
    its KV, so UMBP's LRU ages it out. Shared prefixes are kept
    (`StateImageLineage`). The lineage is fed by the BlockManager at every
    filed anchor.

    Leases are bounded by `max_pending_saves` and reported like nominations.
    A T1 lease refused at that bound is queued and retried, oldest first,
    ahead of T2 in a later step: its KV is already on its way to the tier, and
    without the image that KV cannot be resumed. The queue holds hashes only,
    never more than the checkpoint store has records (an entry stands for a
    READY image in it); an image the store spent before its retry is dropped
    and counted (`state_lease_retries_lost`).
    """

    def __init__(self, config: Any) -> None:
        super().__init__(config)
        # Images leased beside their demoted KV (T1) and out of a tight
        # checkpoint store (T2); T1 images left behind as spent anchors, or
        # because the stores in flight were at their bound; images the tier
        # already held that a demotion touched instead.
        self.state_leases_with_kv = 0
        self.state_leases_cold = 0
        self.state_spent_anchors_skipped = 0
        self.state_leases_refused = 0
        self.state_touches_with_kv = 0
        # Superseded images left out of T1 / T2, and tier copies not touched.
        self.state_superseded_skipped = 0
        self.state_superseded_cold_skipped = 0
        self.state_superseded_touches_skipped = 0
        # T1 leases refused at the in-flight bound, retried oldest first; the
        # retries that got their store out, and the images spent first.
        self._refused_leases: OrderedDict[int, None] = OrderedDict()
        self.state_leases_retried = 0
        self.state_lease_retries_lost = 0
        self._lineage: StateImageLineage | None = None

    def bind_block_manager(self, block_manager) -> None:
        super().bind_block_manager(block_manager)
        parts = self._state_tier_parts()
        if parts is None:
            return
        if not envs.ATOM_UMBP_SKIP_SUPERSEDED_IMAGES:
            logger.info(
                "UMBP offload: superseded Kimi-K3 images are stored as before "
                "(ATOM_UMBP_SKIP_SUPERSEDED_IMAGES=0)"
            )
            return
        _bm, coordinator, index = parts
        store = coordinator.store

        def holds(h: int) -> bool:
            return store.contains_or_pending(h) or index.could_serve(h)

        self._lineage = StateImageLineage(holds)
        block_manager.state_lineage = self._lineage
        logger.info(
            "UMBP offload: superseded Kimi-K3 images are not stored or refreshed "
            "(ATOM_UMBP_SKIP_SUPERSEDED_IMAGES=1); shared prefixes kept"
        )

    def _superseded(self, h: int) -> bool:
        return self._lineage is not None and self._lineage.superseded(h)

    def _skip_cold(self, h: int) -> bool:
        """T2's filter: a superseded image is passed over (and counted)."""
        if self._superseded(h):
            self.state_superseded_cold_skipped += 1
            return True
        return False

    def build_connector_meta(self):
        # Before the base builds the step: the stores leased here and by this
        # step's demotions (`_demotion_request`) ride its metadata together.
        # Refused T1 leases first: their KV already left HBM.
        self._retry_refused_leases()
        self._lease_cold_images()
        return super().build_connector_meta()

    def get_statistics(self) -> dict[str, int]:
        return {
            **super().get_statistics(),
            "umbp_state_leases_with_kv": self.state_leases_with_kv,
            "umbp_state_leases_cold": self.state_leases_cold,
            "umbp_state_spent_anchors_skipped": self.state_spent_anchors_skipped,
            "umbp_state_leases_refused": self.state_leases_refused,
            "umbp_state_touches_with_kv": self.state_touches_with_kv,
            "umbp_state_superseded_skipped": self.state_superseded_skipped,
            "umbp_state_superseded_cold_skipped": self.state_superseded_cold_skipped,
            "umbp_state_superseded_touches_skipped": (
                self.state_superseded_touches_skipped
            ),
            "umbp_state_leases_retried": self.state_leases_retried,
            "umbp_state_lease_retries_lost": self.state_lease_retries_lost,
            "umbp_state_lease_retries_queued": len(self._refused_leases),
            "umbp_state_lineage_boundaries": (
                len(self._lineage) if self._lineage is not None else 0
            ),
        }

    def _demotion_request(
        self, operation: SaveOperationId, block_ids: list[int], hashes: list
    ) -> LMCacheReqMeta:
        self._lease_images_with_kv(block_ids)
        return super()._demotion_request(operation, block_ids, hashes)

    def _state_tier_parts(self):
        """`(BlockManager, checkpoint coordinator, state index)` when this
        engine stores images, else None."""
        bm = self._block_manager
        coordinator = getattr(bm, "paged_state_checkpoints", None)
        index = getattr(bm, "state_offload", None)
        if coordinator is None or index is None or not index.can_store:
            return None
        return bm, coordinator, index

    def _lease_images_with_kv(self, block_ids: list[int]) -> None:
        """T1: lease the READY image at the boundary of each demoted block."""
        parts = self._state_tier_parts()
        if parts is None:
            return
        bm, coordinator, index = parts
        blocks = bm.kv.blocks
        for block_id in block_ids:
            h = blocks[block_id].hash
            if index.could_serve(h):
                if self._superseded(h):
                    # A newer anchor on its chain is held: no refresh, so the
                    # server's LRU ages this copy out (UMBP has no delete).
                    self.state_superseded_touches_skipped += 1
                    continue
                # The tier holds it already: keep its recency beside the KV
                # being stored now rather than copy it out again.
                index.want_touch(h)
                self.state_touches_with_kv += 1
                continue
            if not coordinator.contains(h):
                continue
            if coordinator.restores_of(h) == 1:
                self.state_spent_anchors_skipped += 1
                continue
            if self._superseded(h):
                self.state_superseded_skipped += 1
                continue
            leased = bm.lease_state_store(h, self.max_pending_saves)
            if leased is None:
                self.state_leases_refused += 1
                self._queue_refused_lease(h, coordinator)
                continue
            self._pending_state_stores.append(leased)
            self.state_leases_with_kv += 1

    def _queue_refused_lease(self, h: int, coordinator) -> None:
        """Keep a refused T1 lease for `_retry_refused_leases`, bounded by the
        checkpoint store's records: the oldest entries past that are images
        the store has most likely spent already."""
        self._refused_leases[h] = None
        self._refused_leases.move_to_end(h)
        bound = max(1, len(coordinator.store.records))
        while len(self._refused_leases) > bound:
            self._refused_leases.popitem(last=False)
            self.state_lease_retries_lost += 1

    def _retry_refused_leases(self) -> None:
        """Lease the refused T1 images, oldest first, while stores may go out.

        An entry is settled without a store when the tier holds the image now,
        or it became a spent anchor or superseded since (T1 would skip it
        today); it is lost when the checkpoint store spent the image first. One
        whose own store is still in flight is dropped: that store carries it.
        """
        if not self._refused_leases:
            return
        parts = self._state_tier_parts()
        if parts is None:
            self._refused_leases.clear()
            return
        bm, coordinator, index = parts
        cap = self.max_pending_saves
        for h in list(self._refused_leases):
            if coordinator.offload_stores_in_flight() >= cap:
                return
            del self._refused_leases[h]
            if index.could_serve(h):
                continue
            if not coordinator.contains(h):
                self.state_lease_retries_lost += 1
                continue
            if coordinator.restores_of(h) == 1:
                self.state_spent_anchors_skipped += 1
                continue
            if self._superseded(h):
                self.state_superseded_skipped += 1
                continue
            leased = bm.lease_state_store(h, cap)
            if leased is not None:
                self._pending_state_stores.append(leased)
                self.state_leases_retried += 1

    def _lease_cold_images(self) -> None:
        """T2: lease the coldest READY images the tier lacks while the
        checkpoint store is short of two batches of stores' worth of entries."""
        parts = self._state_tier_parts()
        if parts is None:
            return
        bm, coordinator, index = parts
        cap = self.max_pending_saves
        store = coordinator.store
        if store.pool.num_free >= 2 * cap * store.units_per_checkpoint:
            return
        for h in list(
            coordinator.cold_offload_candidates(
                2 * cap, skip=self._skip_cold if self._lineage is not None else None
            )
        ):
            if index.could_serve(h):
                continue
            # None: the stores in flight are at their bound, or one of this
            # image is; either way nothing to queue for it this step.
            leased = bm.lease_state_store(h, cap)
            if leased is not None:
                self._pending_state_stores.append(leased)
                self.state_leases_cold += 1

    def _tier_lookup_start(self, seq: Any) -> int:
        """Past the KV-resident prefix, not past the last resumable rung.

        The tier holds what HBM evicted. For a K3 request the HBM hit the probe
        reports is the gated one -- the last block boundary whose KDA state
        some tier can produce -- which may sit well below the blocks whose KV
        HBM still holds (the compressed hit `_evaluate` recorded on the same
        probe). A lookup from the gated hit would start inside HBM, find
        nothing there in the tier and end, and no joint boundary past the HBM
        prefix could ever be found. A rung between the two is no loss: the
        gated hit is already the rightmost one either tier can produce.
        """
        start = int(super()._tier_lookup_start(seq))
        if getattr(seq, "has_per_req_cache", False):
            compressed = int(getattr(seq, "num_compressed_hit_blocks", 0) or 0)
            block_tokens = int(
                getattr(self._block_manager, "hash_block_size", 0)
                or self.virtual_block_size
            )
            start = max(start, compressed * block_tokens)
        return start


def make_umbp_store_scheduler(config: Any) -> UMBPStoreOffloadScheduler:
    """The scheduler half of ``umbp_store`` for its ``save_policy``, and for
    Kimi-K3 the one that hosts its KDA state tier."""
    cfg = parse_umbp_store_config(config.kv_transfer_config or {})
    k3 = offcfg.select_offload_layout(config) == "kimi_k3"
    if cfg.save_policy == "lazy":
        return (UMBPK3LazyStoreScheduler if k3 else UMBPLazyStoreScheduler)(config)
    return (UMBPK3StoreScheduler if k3 else UMBPStoreOffloadScheduler)(config)


__all__ = [
    "UMBPK3LazyStoreScheduler",
    "UMBPK3StoreScheduler",
    "UMBPLazyStoreScheduler",
    "UMBPStoreOffloadScheduler",
    "make_umbp_store_scheduler",
    "require_monotonic_clock_id",
]
