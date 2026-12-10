# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""``mooncake_store.save_policy: lazy``: the Store holds what HBM evicted.

The policy -- keys, write-back, demotions, pins, the PP reports -- is
`lazy_save`'s. This module answers its hooks for the Mooncake Store and reads
the Store from where the HBM hit ends:

* Keys. A block's chunk is named by its Store digest, the prompt's chunk hash
  chain (`prompt_chunk_hashes`). The chain starts from a multimodal prompt's
  media seed, so salted prompts are keyed too (`_lazy_skips_salted`).
* Demotion. An ordinary save request of the Store's worker
  (`KVStoreOffloadConnector._do_save_req`): chunk i is `block_ids[i]` under
  digest i of `chunk_hashes`, `skip_leading_tokens` 0, stamped with the
  dispatch time the demotion's abandon clock starts at, so the worker's source
  read deadline (`save_abandon_timeout_s`, less its margin) ends before the
  scheduler unpins. The worker skips chunks the Store already holds and reports
  a failure unless every chunk is held or put -- `must_store_all`. A failed
  slot acquire (`SlotPoolExhausted`, slots quarantined) is such a failure. Every
  rank's object of a chunk joins the chunk's Mooncake group, as eager saves do.
  The worker's store terminal reaches `connector_completion` only with early
  block release on, which the startup check asserts.
* Failures pause demotions 1 s, doubling to 30 s while they repeat
  (`_lazy_failure_backoff_s`); the demotions one fault fails together count
  once, and a stored demotion ends the pause, as a stored save resumes eager
  saves. While paused with nothing in flight the scheduler reports no pending
  work for its look: an idle engine would otherwise build metadata every
  millisecond for the whole pause.
* Lookup. A query asks every rank's key of every prompt chunk, as an eager
  tier's does (`batch_is_exist`, a read lease on every key found), and answers
  a `ChunkPresence`. The hit is read from it against the HBM hit of the moment
  (`offload_hbm_probe_tokens`): the run of chunks every rank holds from there,
  0 when there is none (never the HBM hit itself), None when a key no pool
  answered decides it. Chunks this scheduler demoted after the query count as
  held (`_demoted_at`): with one lazy writer per namespace a query older than
  them can only have missed them -- unless a pool carries the taint marker,
  which makes nothing count. A chunk the Store evicted since is a load that
  fails and prefills, as on the eager path.
* Reuse. Every answer kept for a waiting request is read again from its
  `ChunkPresence` with the start of the moment, never as the number it first
  was:

  - `_lookup_results` (the base reuses it as it stands): recomputed on every
    `get_num_new_matched_tokens`; dropped, and asked again, once the presence
    is older than the read lease (`mooncake_store.lease_ttl_s`) or a key no
    pool answered decides the new start;
  - the hit memo (`_remembered_tier_hit`): answered from the presence alone,
    by the same rule; `_forget_tier_hit` (admission, `cancel_preadmission`, a
    new lifecycle) drops the presence too, so a taken-back admission asks
    again;
  - an asynchronous answer is consumed as it arrives (`AsyncStoreLookup`),
    and one already older than the lease when it is is no answer.

  An answer that cannot stand any more -- one waiting to be taken whose query
  left a lease ago (a request that queued that long behind full sequence
  slots), one held or only remembered past the lease, or one that keys no
  pool answered decide from where the HBM hit ends now
  (`_answer_needs_asking_again`) -- is asked again before admission takes
  it: the prefetch and Phase 2's `lookup_pending` drop it, with the memo entry
  and an unarmed load spec, and send the query anew (`_ask_again`), so the
  request waits for the answer as for any lookup in flight
  (`OFFLOAD_LOOKUP_DEFER_S`) instead of being admitted without a load. The
  window is the new query's own when the answer dropped is older than a
  window (or its start is unknown): a defer clock an earlier wait left
  running -- Phase 2 saw the arrival query in flight, then broke on full
  sequence slots before reaching the request again -- is reset. A younger
  one keeps the clock, so a lease shorter than a round trip, or a key no pool
  keeps answering, cannot hold the request back for good. Until then it is
  not `lookup_ready` and `lookup_would_defer` holds, which keeps the early
  load off it. Only past the defer window does admission go ahead on no
  answer, as for any lookup; the match then asks again on its own.

* Duplicate-first: a dry run. Removing a copy fails while any lookup's lease
  on its group lasts (120 s as deployed) and every lookup leases its whole
  prompt, so nothing is removed. What the policy would reclaim once the Store
  is full (`mooncake_store.capacity_gib` at `eviction_high_watermark`) is
  counted (`lazy_dup_would_reclaim`), and of those, the ones a lease this
  scheduler saw would have bounced (`lazy_dup_would_bounce`). Without a
  capacity the dry run is off.
* A demotion that failed or was abandoned may have left some ranks' objects;
  its chunks that then leave HBM unsaved are counted
  (`lazy_unconfirmed_left_hbm`, looked at once a second at most), not removed.

Refused at startup: exclusive tiers (`ATOM_OFFLOAD_LAZY_EXCLUSIVE`), DP > 1 (a
Store the DP ranks share would hold only what each rank's HBM evicted), a
layout whose state the Store keeps (`config.store_worker_class`), a KV pool
without write-back (`umbp_pool`), and a chunk other than one KV block.

One lazy writer per namespace: two would each read the other's demotions only
through a fresh query, and neither counts what the other stores.
"""

from __future__ import annotations

import logging
import time
from collections import OrderedDict
from typing import Any

import numpy as np

from atom.kv_transfer.offload import config as offcfg
from atom.kv_transfer.offload.kv_store.keys import DIGEST_BYTES, chunk_digest
from atom.kv_transfer.offload.kv_store.scheduler import (
    _SAVE_RETRY_BASE_S,
    _SAVE_RETRY_MAX_S,
)
from atom.kv_transfer.offload.lazy_save import LazySaveSchedulerMixin
from atom.kv_transfer.offload.metadata import LMCacheReqMeta, SaveSpec
from atom.kv_transfer.offload.mooncake_store.config import (
    store_state_tier,
    store_worker_class,
)
from atom.kv_transfer.offload.mooncake_store.scheduler import (
    ChunkPresence,
    MooncakeStoreOffloadScheduler,
    monotonic_clock_id,
    prompt_chunk_hashes,
)
from atom.model_engine.sequence import SequenceStatus
from atom.utils import envs

logger = logging.getLogger("atom")

# Presences kept for requests not yet admitted, as `_FOUND_IMAGES_CAP`.
_PRESENCE_CAP = 4096
# Digests of chunks this scheduler demoted, kept for as long as a presence
# that predates them may be read (the lease): at most this many.
_DEMOTED_CAP = 1 << 18
# Digests a lookup or renewal leased, for the duplicate-first dry run: at most
# this many times the pool's blocks (every duplicate is a block's chunk).
_LEASED_PER_BLOCK = 2
# Chunks of failed or abandoned demotions watched until they are stored or
# leave HBM, how many of them one look checks, and how often one does.
_UNCONFIRMED_CAP = 1 << 16
_UNCONFIRMED_SCAN = 1024
_UNCONFIRMED_SCAN_S = 1.0
# Seconds between two counts of the saved blocks HBM holds.
_HBM_SAVED_COUNT_S = 10.0
# The KV pool calls write-back needs (`BlockPool`; not the UMBP pools).
_WRITE_BACK_POOL_CALLS = (
    "set_write_back",
    "next_evicted",
    "held_blocks",
    "claim_unreused",
)


class LazyMooncakeStoreOffloadScheduler(
    LazySaveSchedulerMixin, MooncakeStoreOffloadScheduler
):
    """``mooncake_store.save_policy: lazy`` (see the module doc). The worker is
    the eager one: a demotion is an ordinary save request."""

    _DEMOTION_REQ_ID = "store-lazy-demotion"
    _LAZY_LABEL = "Mooncake Store lazy"
    _LAZY_TIER = "Mooncake Store"
    _LAZY_TIER_HOLDER = "the Store"
    _LAZY_CHUNK_SETTING = "mooncake_store.chunk_tokens"
    _DUP_FIRST_MODE = (
        "duplicate-first dry run on: nothing is removed, what it would reclaim "
        "is counted"
    )
    lookup_answers_presence = True

    def __init__(self, config: Any) -> None:
        super().__init__(config)
        cfg = self._store_cfg
        self._lease_ttl_s = float(cfg.lease_ttl_s)
        # sid -> (weak ref to the sequence, its last query's presence).
        self._presences: OrderedDict[str, tuple[Any, ChunkPresence]] = OrderedDict()
        # digest -> when a demotion of it reported stored on every rank.
        self._demoted_at: OrderedDict[bytes, float] = OrderedDict()
        # digest -> when the last lookup or renewal this scheduler sent leased
        # it (a lease covers the chunk's whole group).
        self._leased_at: OrderedDict[bytes, float] = OrderedDict()
        self._leased_cap = 1 << 16
        # digest -> (block id, GPU hash) of chunks a failed or abandoned
        # demotion left unconfirmed.
        self._unconfirmed: OrderedDict[bytes, tuple[int, int]] = OrderedDict()
        self.total_lazy_demoted_chunks = 0
        self.total_lazy_unconfirmed_left_hbm = 0
        self.total_lazy_unconfirmed_dropped = 0
        self.total_lazy_dup_would_reclaim = 0
        self.total_lazy_dup_would_bounce = 0
        self._hbm_saved = (float("-inf"), 0)
        self._unconfirmed_looked_at = float("-inf")
        self._init_lazy_save()
        room = self._lazy_tier_room_chunks()
        if self._dup_first and room is None:
            self._dup_first = False
            logger.info(
                "%s: duplicate-first dry run off: it counts only once the Store "
                "is full, and mooncake_store.capacity_gib is %s",
                self._LAZY_LABEL,
                (
                    "unset"
                    if cfg.capacity_gib is None
                    else "set but this model's KV bytes per token are unknown"
                ),
            )
        logger.info(
            "%s: demotions of up to %d blocks, %d in flight; lookups from the "
            "HBM hit; lease %.0fs, Store room %s chunks",
            self._LAZY_LABEL,
            self._demotion_blocks,
            self._max_demotions,
            self._lease_ttl_s,
            room,
        )

    # -- the lazy hooks ------------------------------------------------------
    def _check_lazy_backend(self) -> None:
        if envs.ATOM_OFFLOAD_LAZY_EXCLUSIVE:
            raise ValueError(
                "mooncake_store.save_policy 'lazy' does not run exclusive tiers "
                "(ATOM_OFFLOAD_LAZY_EXCLUSIVE=1): they reorder the tier's "
                "eviction, which a Store client cannot"
            )
        dp = int(getattr(self._config, "data_parallel_size", 1) or 1)
        if dp > 1:
            raise ValueError(
                "mooncake_store.save_policy 'lazy' needs data_parallel_size 1 "
                f"(got {dp}): the DP ranks share the Store, which would hold "
                "only what each rank's HBM evicted, and DP routing counts on "
                "loading from it what another rank computed"
            )
        if store_state_tier(self._config):
            raise ValueError(
                "mooncake_store.save_policy 'lazy' does not run with a state "
                "tier: a demotion moves only KV pages"
            )
        worker = store_worker_class(self._config)
        if not (self._early_release and worker._supports_early_block_release):
            raise ValueError(
                "mooncake_store.save_policy 'lazy' needs early block release on "
                f"both sides ({type(self).__name__}, {worker.__name__}): a "
                "demotion ends on the store terminal only it reports"
            )

    # Phase 1's duplicate-first dry run (module doc) reads the Store's room:
    # statistics for phase 2's choice, which removes or replaces them.
    def _lazy_tier_room_chunks(self) -> int | None:
        """The chunks the Store holds before it evicts, from
        `mooncake_store.capacity_gib`; None when either is unknown."""
        cfg = self._store_cfg
        if cfg.capacity_gib is None:
            return None
        tokens = offcfg.store_tier_horizon_tokens(
            self._config, cfg.capacity_gib * 2**30 * cfg.eviction_high_watermark
        )
        return None if tokens is None else tokens // int(self.chunk_size)

    def _lazy_chunk_keys(self, seq, n_chunks: int) -> list[bytes]:
        hashes = prompt_chunk_hashes(seq, self.chunk_size)
        return [chunk_digest(hashes, index) for index in range(n_chunks)]

    def _lazy_skips_salted(self, seq) -> bool:
        # The digest chain starts from the media seed (`chain_seed`).
        return False

    def _lazy_demotion_request(
        self, operation, block_ids: list[int], chunk_keys: list, now: float
    ) -> LMCacheReqMeta:
        return LMCacheReqMeta(
            req_id=operation.req_id,
            token_ids=[],
            block_ids=block_ids,
            save_spec=SaveSpec(skip_leading_tokens=0, can_save=True),
            save_operation=operation,
            chunk_hashes=b"".join(chunk_keys),
            # The abandon clock's start (`_demotions`): the worker stops
            # reading the blocks before the scheduler unpins them.
            dispatched_at=now,
            dispatch_clock=monotonic_clock_id(),
        )

    def _lazy_chunks_stored(self, chunk_keys) -> None:
        now = time.monotonic()
        demoted, unconfirmed = self._demoted_at, self._unconfirmed
        for digest in chunk_keys:
            demoted[digest] = now
            demoted.move_to_end(digest)
            unconfirmed.pop(digest, None)
        self.total_lazy_demoted_chunks += len(chunk_keys)
        # A presence older than the lease is never read (`_held_presence`).
        horizon = now - self._lease_ttl_s
        while demoted and (
            len(demoted) > _DEMOTED_CAP or next(iter(demoted.values())) < horizon
        ):
            demoted.popitem(last=False)

    def _lazy_failure_backoff_s(self, failures_in_a_row: int) -> float:
        return min(
            _SAVE_RETRY_MAX_S, _SAVE_RETRY_BASE_S * 2 ** min(failures_in_a_row - 1, 16)
        )

    def _reclaim_dup(self, meta, block_id: int, h: int, chunk_key) -> None:
        # The dry run: the block stays saved and its copy stays in the Store.
        # Statistics for phase 2's choice, which removes or replaces this.
        self.total_lazy_dup_would_reclaim += 1
        leased = self._leased_at.get(chunk_key)
        if leased is not None and time.monotonic() - leased < self._lease_ttl_s:
            self.total_lazy_dup_would_bounce += 1

    # -- the pool, demotions ---------------------------------------------------
    def bind_block_manager(self, block_manager) -> None:
        pool = block_manager.kv
        missing = [
            name
            for name in _WRITE_BACK_POOL_CALLS
            if not callable(getattr(pool, name, None))
        ]
        if missing:
            raise ValueError(
                "mooncake_store.save_policy 'lazy' needs a KV pool with "
                f"write-back; {type(pool).__name__} has no {', '.join(missing)} "
                "(a pool another connector provides, such as umbp_pool's)"
            )
        super().bind_block_manager(block_manager)
        self._leased_cap = max(1 << 16, _LEASED_PER_BLOCK * int(pool.num_blocks))

    def _end_demotion(self, operation, *, stored: bool) -> None:
        entry = self._demotions.get(operation)
        if entry is not None and not stored:
            # Some ranks may have stored their objects: watched until a later
            # demotion stores the chunk or HBM evicts its block.
            keys, unconfirmed = self._block_keys, self._unconfirmed
            for block_id in entry[0]:
                key = keys.get(block_id)
                if key is not None:
                    unconfirmed[key[1]] = (block_id, key[0])
                    unconfirmed.move_to_end(key[1])
            while len(unconfirmed) > _UNCONFIRMED_CAP:
                unconfirmed.popitem(last=False)
                self.total_lazy_unconfirmed_dropped += 1
        super()._end_demotion(operation, stored=stored)
        if stored:
            # The Store takes demotions again: end the pause, as a stored save
            # resumes eager saves (`KVStoreOffloadScheduler._store_finished`).
            self._backoff_until = 0.0

    def _demote(self, meta) -> None:
        super()._demote(meta)
        if self._unconfirmed:
            now = time.monotonic()
            if now - self._unconfirmed_looked_at >= _UNCONFIRMED_SCAN_S:
                self._unconfirmed_looked_at = now
                self._count_unconfirmed_left_hbm()

    def _count_unconfirmed_left_hbm(self) -> None:
        """Count, and stop watching, unconfirmed chunks whose block no longer
        holds them; the rest go to the back of the queue."""
        pool = self._block_manager.kv
        blocks, indexed = pool.blocks, pool.index_get
        unconfirmed = self._unconfirmed
        for _ in range(min(len(unconfirmed), _UNCONFIRMED_SCAN)):
            digest, (block_id, h) = next(iter(unconfirmed.items()))
            if blocks[block_id].hash != h or indexed(h) != block_id:
                del unconfirmed[digest]
                self.total_lazy_unconfirmed_left_hbm += 1
            else:
                unconfirmed.move_to_end(digest)

    def has_pending_work(self) -> bool:
        if (
            not self._demotions
            and not self._tier_cold
            and time.monotonic() < self._backoff_until
        ):
            # Paused after failures: a look would pick nothing until the pause
            # ends, and an idle engine has nothing for it to protect.
            return MooncakeStoreOffloadScheduler.has_pending_work(self)
        return super().has_pending_work()

    # -- lookups ---------------------------------------------------------------
    def _tier_lookup(self, seq, sid: str) -> int | None:
        answer = self._lookup_client.lookup(
            self._lookup_token_ids(seq), lookup_id=sid, **self._tier_lookup_kwargs(seq)
        )
        if not isinstance(answer, ChunkPresence):
            return answer
        if time.monotonic() - answer.asked_at >= self._lease_ttl_s:
            # Consumed after its leases ran out: what it found may be gone.
            self._perf_bump("lazy_answer_stale")
            return None
        self._presences[sid] = (self._weak_seq(seq), answer)
        self._presences.move_to_end(sid)
        while len(self._presences) > _PRESENCE_CAP:
            self._presences.popitem(last=False)
        if self._dup_first:
            self._note_leases(self._present_digests(seq, answer), answer.asked_at)
        return self._presence_hit(seq, answer, count=True)

    def _held_presence(self, seq, sid: str) -> ChunkPresence | None:
        """`sid`'s presence while its read leases last, else None."""
        entry = self._presences.get(sid)
        if entry is None or entry[0]() is not seq:
            return None
        if time.monotonic() - entry[1].asked_at >= self._lease_ttl_s:
            return None
        return entry[1]

    def _presence_hit(
        self, seq, presence: ChunkPresence, *, count: bool = False
    ) -> int | None:
        """The tokens `seq` may load: the chunks every rank holds from where its
        HBM hit ends (module doc). `count` adds the query to the lookup
        statistics, past that start."""
        chunk = int(self.chunk_size)
        chunks = presence.chunks
        start = min(
            int(getattr(seq, "offload_hbm_probe_tokens", 0) or 0) // chunk, chunks
        )
        codes = np.frombuffer(b"".join(presence.ranks), dtype=np.uint8).reshape(
            len(presence.ranks), chunks
        )[:, start:]
        held = (codes == ChunkPresence.PRESENT).all(axis=0)
        run = len(held)
        # A tainted pool holds nothing for the lookups, this scheduler's
        # demotions included.
        demoted = {} if self._lookup_client.backend.tainted else self._demoted_at
        hashes = prompt_chunk_hashes(seq, chunk) if demoted else b""
        for gap in np.flatnonzero(~held):
            stored_at = (
                demoted.get(chunk_digest(hashes, start + gap)) if demoted else None
            )
            if stored_at is not None and stored_at >= presence.asked_at:
                continue  # demoted on every rank since the query
            if not (codes[:, gap] == ChunkPresence.ABSENT).any():
                # Only keys no pool answered keep the run from going on.
                return None
            run = int(gap)
            break
        if count:
            # Per rank, the run of its objects from the start.
            gaps = codes != ChunkPresence.PRESENT
            runs = [int(np.argmax(row)) if row.any() else len(row) for row in gaps]
            self._lookup_client.backend._count_lookup(sum(r - min(runs) for r in runs))
        return (start + run) * chunk if run else 0

    # The leases this scheduler's lookups and renewals took, for the
    # duplicate-first dry run's bounce count: statistics for phase 2's choice,
    # which removes or replaces them.
    def _present_digests(self, seq, presence: ChunkPresence) -> list[bytes]:
        """Digests of the chunks some rank holds: a lookup leased their groups."""
        codes = np.frombuffer(b"".join(presence.ranks), dtype=np.uint8).reshape(
            len(presence.ranks), presence.chunks
        )
        hashes = prompt_chunk_hashes(seq, self.chunk_size)
        return [
            chunk_digest(hashes, int(index))
            for index in np.flatnonzero((codes == ChunkPresence.PRESENT).any(axis=0))
        ]

    def _note_leases(self, digests, at: float) -> None:
        leased = self._leased_at
        for digest in digests:
            leased[digest] = at
            leased.move_to_end(digest)
        horizon = time.monotonic() - self._lease_ttl_s
        while leased and (
            len(leased) > self._leased_cap or next(iter(leased.values())) < horizon
        ):
            leased.popitem(last=False)

    def _get_num_new_matched_tokens(self, seq) -> tuple[int, bool]:
        sid = str(seq.id)
        spec = self._load_specs.get(sid)
        if spec is not None and not spec.can_load:
            # An earlier round's, read against that round's HBM hit; a hit of 0
            # now would leave it armed (`_answer_from_tier_hit`).
            del self._load_specs[sid]
        held = self._lookup_results.get(sid)
        if held is not None and held[0] is seq:
            presence = self._held_presence(seq, sid)
            hit = None if presence is None else self._presence_hit(seq, presence)
            if hit is None:
                # Stale, or a key no pool answered decides the new start.
                del self._lookup_results[sid]
                self._presences.pop(sid, None)
                self._perf_bump("lazy_lookup_reasked")
            else:
                self._lookup_results[sid] = (seq, hit)
        return super()._get_num_new_matched_tokens(seq)

    def _remembered_tier_hit(self, seq, sid: str) -> tuple[bool, int | None]:
        presence = self._held_presence(seq, sid)
        hit = None if presence is None else self._presence_hit(seq, presence)
        if hit is None:
            self._presences.pop(sid, None)
            return False, None
        self.total_lookups_skipped_by_memo += 1
        return True, hit

    def _forget_tier_hit(self, sid: str) -> None:
        super()._forget_tier_hit(sid)
        self._presences.pop(sid, None)

    def _answer_needs_asking_again(self, seq) -> bool:
        """Whether `seq`, still waiting, holds an answer admission may no
        longer take (module doc): one not taken yet whose query left a lease
        ago or at an unknown time, one held or only remembered past the lease, or one that keys no
        pool answered decide from where its HBM hit ends now. Side-effect
        free; a query in flight is no such answer."""
        if getattr(seq, "status", None) != SequenceStatus.WAITING:
            return False
        sid = str(seq.id)
        client = self._lookup_client
        if client.is_pending(sid):
            return False
        if client.answered(sid):
            # A query whose start was forgotten (`AsyncStoreLookup.asked_at` is
            # bounded) is as good as one a lease old.
            started = client.query_started(sid)
            return started is None or time.monotonic() - started >= self._lease_ttl_s
        presence = self._held_presence(seq, sid)
        if presence is not None:
            return self._presence_hit(seq, presence) is None
        entry = self._lookup_results.get(sid)
        if entry is not None and entry[0] is seq:
            return True
        entry = (self._tier_hit_memo or {}).get(sid)
        return entry is not None and entry[0]() is seq

    def _ask_again(self, seq) -> bool:
        """Drop the answer `_answer_needs_asking_again` found -- untaken, held
        or remembered, and an unarmed load spec read from it -- and send the
        query anew, with a defer window of its own when the answer dropped is
        older than one (module doc). Whether it was sent."""
        sid = str(seq.id)
        client = self._lookup_client
        started = client.query_started(sid)
        if started is None:
            presence = self._presences.get(sid)
            if presence is not None and presence[0]() is seq:
                started = presence[1].asked_at
        if started is None or time.monotonic() - started > envs.OFFLOAD_LOOKUP_DEFER_S:
            # The answer dropped is older than a defer window: a defer clock an
            # earlier wait left running (Phase 2 broke on full sequence slots
            # before it reached `lookup_pending` again) is not this query's,
            # and must not leave it no window. One a defer window old or less
            # keeps its clock: a lease shorter than a round trip, or a key no
            # pool keeps answering, must not hold the request back for good.
            self._lookup_defer_since.pop(sid, None)
        client.clear_lookup_status(sid)
        entry = self._lookup_results.get(sid)
        if entry is not None and entry[0] is seq:
            del self._lookup_results[sid]
        self._forget_tier_hit(sid)
        spec = self._load_specs.get(sid)
        if spec is not None and not spec.can_load:
            del self._load_specs[sid]
        self._perf_bump("lazy_lookup_reasked")
        return bool(
            client.submit(
                self._lookup_token_ids(seq), sid, **self._tier_lookup_kwargs(seq)
            )
        )

    def lookup_pending(self, seq) -> bool:
        # Phase 2 asks right after the admission probe: an answer that cannot
        # stand is asked again, and the request waits for it.
        if self._answer_needs_asking_again(seq):
            self._ask_again(seq)
        return super().lookup_pending(seq)

    def lookup_would_defer(self, seq) -> bool:
        # A probe, so nothing is sent: the prefetch or `lookup_pending` will.
        return self._answer_needs_asking_again(seq) or super().lookup_would_defer(seq)

    def lookup_ready(self, seq) -> bool:
        if self._answer_needs_asking_again(seq):
            return False  # asked again by the prefetch or `lookup_pending`
        return super().lookup_ready(seq)

    def prefetch_lookups(self, seqs) -> None:
        seqs = list(seqs)
        for seq in seqs:
            if self._answer_needs_asking_again(seq):
                self._ask_again(seq)
        super().prefetch_lookups(seqs)

    def _ensure_lookup_pin(self, seq, sid: str, spec):
        pinned = super()._ensure_lookup_pin(seq, sid, spec)
        if self._dup_first:
            # The renewal leases what the load reads (the dry run's bounce
            # count; phase 2 removes or replaces this).
            hashes = prompt_chunk_hashes(seq, self.chunk_size)
            chunk = int(self.chunk_size)
            end = (
                spec.lmcache_cached_tokens
                if spec.transfer_end_tokens is None
                else spec.transfer_end_tokens
            )
            last = min(int(end) // chunk, len(hashes) // DIGEST_BYTES)
            self._note_leases(
                (
                    chunk_digest(hashes, index)
                    for index in range(int(spec.hbm_cached_tokens) // chunk, last)
                ),
                time.monotonic(),
            )
        return pinned

    def reconcile_detached_lookups(self) -> None:
        """A detached lookup's answer is a presence, and no request saves its
        prompt here: there is no save floor to correct. Drain them."""
        client = self._lookup_client
        pop_hits = getattr(client, "pop_discarded_hits", None)
        if callable(pop_hits):
            pop_hits()
        in_flight = client.pending_ids()
        detached = self._detached_lookups
        for sid in [sid for sid in detached if sid not in in_flight]:
            del detached[sid]

    # -- statistics ------------------------------------------------------------
    def _hbm_saved_blocks(self) -> int:
        """Saved blocks HBM still holds under their key: both tiers hold their
        chunk. Counted at most every `_HBM_SAVED_COUNT_S`."""
        at, count = self._hbm_saved
        now = time.monotonic()
        pool = self._block_manager.kv if self._block_manager is not None else None
        if pool is None or now - at < _HBM_SAVED_COUNT_S:
            return count
        blocks, indexed = pool.blocks, pool.index_get
        count = sum(
            1
            for block_id, (h, _digest, saved) in self._block_keys.items()
            if saved and blocks[block_id].hash == h and indexed(h) == block_id
        )
        self._hbm_saved = (now, count)
        return count

    def get_statistics(self) -> dict[str, int]:
        return {
            **super().get_statistics(),
            "lazy_demoted_chunks": self.total_lazy_demoted_chunks,
            "lazy_hbm_saved_blocks": self._hbm_saved_blocks(),
            "lazy_dup_would_reclaim": self.total_lazy_dup_would_reclaim,
            "lazy_dup_would_bounce": self.total_lazy_dup_would_bounce,
            "lazy_unconfirmed_left_hbm": self.total_lazy_unconfirmed_left_hbm,
            "lazy_unconfirmed_dropped": self.total_lazy_unconfirmed_dropped,
            # Answers taken after their leases ran out, and answers asked again
            # (`_ask_again`, and the match's own fallback).
            "lazy_answer_stale": self._perf_count("lazy_answer_stale"),
            "lazy_lookup_reasked": self._perf_count("lazy_lookup_reasked"),
        }

    def _perf_count(self, key: str) -> int:
        counters = self.__dict__.get("_perf_counters")
        return int(counters.get(key, 0)) if counters else 0


__all__ = ["LazyMooncakeStoreOffloadScheduler"]
