# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Layout-neutral scheduler policy for chunked KV-cache offload."""

from __future__ import annotations

import logging
import time

from atom.kv_transfer.disaggregation.base import KVConnectorSchedulerBase
from atom.kv_transfer.disaggregation.types import (
    ConnectorCompletion,
    LoadLanes,
    LoadOperationId,
    SaveCompletionId,
    SaveOperationId,
    SaveSourceGroupId,
)
from atom.kv_transfer.offload import config as offcfg
from atom.kv_transfer.offload._offload_common import (
    OffloadSchedulerMixin,
    tier_cache_salt,
    tier_lookup_kwargs,
    validated_kv_role,
)
from atom.kv_transfer.offload.load_math import chunk_floor, tier_load_tokens
from atom.kv_transfer.offload.lookup_client import LookupPinStatus, as_lookup_client
from atom.kv_transfer.offload.metadata import (
    LMCacheOffloadMetadata,
    LMCacheReqMeta,
    LoadSpec,
    SaveSpec,
)
from atom.model_engine.sequence import SequenceStatus, resumes_offload_prefill
from atom.utils import envs

_PIN_PENDING = LookupPinStatus.PENDING
logger = logging.getLogger("atom")

DENSE_PAGE_SOURCE_SAFE_CHANNEL = "dense.page.source_safe"
DENSE_PAGE_SOURCE_QUIESCENT_CHANNEL = "dense.page.source_quiescent"
DENSE_PAGE_STORE_CHANNEL = "dense.page.store"


class _LaneHolds:
    """The load lanes' holds over time, under the scheduler's bound.

    Sampled whenever the holders are counted under it
    (`ChunkedOffloadSchedulerBase._load_lane_holders`: each admission check
    of the bound, each metadata build, each statistics read), so a hold runs
    from the pass that first saw it to the one that saw it gone -- its load
    queued, dispatched and terminal on every stage, and the pass after.

    `totals`, cumulative, in milliseconds (difference two reads for a
    window): `sampled_ms` the time sampled; `held_ms` the lanes counted held
    over it (/ `sampled_ms`: the time-average), `full_ms` the time they
    reached the bound, `blocks_ms` the KV blocks the holders own; `hold_n`,
    `hold_ms` and `hold_max_ms` the holds that ended; `stale` the holds
    stopped counting (`ChunkedOffloadSchedulerBase._LANE_HOLD_STALE_S`),
    looked for once a second, and `stale_ended` those of them that ended
    after all -- a load slower than the mark, or a cancel -- each logged:
    `stale - stale_ended` holds were never seen to end, the reports lost.
    """

    _STALE_CHECK_S = 1.0

    def __init__(self, now: float) -> None:
        self.since: dict[str, float] = {}
        self.stale: set[str] = set()
        self.at = now
        self.stale_check_at = now
        self.counted = 0
        self.blocks = 0
        self.full = False
        self.totals = dict.fromkeys(
            (
                "sampled_ms",
                "held_ms",
                "full_ms",
                "blocks_ms",
                "hold_n",
                "hold_ms",
                "hold_max_ms",
                "stale",
                "stale_ended",
            ),
            0.0,
        )

    def sample(
        self, now: float, holders: set, blocks_of, limit: int, stale_s: float
    ) -> int:
        """The holders counted against `limit` now, less those held past
        `stale_s`, each warned about once; the time since the last sample is
        charged to what that one saw. The scheduler asks at every turn of its
        admission loop, mostly with the holders unchanged: they are walked only
        when they change, and for staleness once a second."""
        totals = self.totals
        elapsed = max(0.0, now - self.at) * 1e3
        self.at = now
        totals["sampled_ms"] += elapsed
        totals["held_ms"] += self.counted * elapsed
        totals["blocks_ms"] += self.blocks * elapsed
        if self.full:
            totals["full_ms"] += elapsed
        since = self.since
        if since.keys() != holders:
            for sid in [sid for sid in since if sid not in holders]:
                held = (now - since.pop(sid)) * 1e3
                if sid in self.stale:
                    # Not lost after all: tells a slow load from a lost report.
                    self.stale.discard(sid)
                    totals["stale_ended"] += 1
                    logger.warning(
                        "load lane of request %s, presumed lost at the %.0f s "
                        "stale mark, ended after %.0f s: a late terminal report "
                        "or a cancel, not a lost one",
                        sid,
                        stale_s,
                        held / 1e3,
                    )
                totals["hold_n"] += 1
                totals["hold_ms"] += held
                totals["hold_max_ms"] = max(totals["hold_max_ms"], held)
            for sid in holders:
                since.setdefault(sid, now)
            # A holder's table is whole from its admission on.
            self.blocks = sum(blocks_of(sid) for sid in holders)
        if now >= self.stale_check_at:
            self.stale_check_at = now + self._STALE_CHECK_S
            for sid, start in since.items():
                if now - start > stale_s and sid not in self.stale:
                    self.stale.add(sid)
                    totals["stale"] += 1
                    logger.warning(
                        "load lane held %.0f s by request %s without a terminal "
                        "report from every PP stage; no longer counted against "
                        "the bound of %d parked loads (ATOM_MAX_PARKED_LOADS)",
                        now - start,
                        sid,
                        limit,
                    )
        self.counted = len(since) - len(self.stale)
        self.full = self.counted >= limit
        return self.counted


class ChunkedOffloadSchedulerBase(OffloadSchedulerMixin, KVConnectorSchedulerBase):
    """Transport- and layout-neutral policy for chunk-aligned KV offload."""

    # Consumer semantics: finished_recving wakes parked seqs (the engine asserts
    # `not is_producer` on that path). Offload never uses finished_sending.
    is_producer = False
    # Opt the scheduler into offload-wake (suffix prefill) instead of the P/D
    # decode-jump in Scheduler.schedule(); see Scheduler._is_offload_connector.
    is_offload = True
    # Only transports that publish source-safe completion groups may opt in.
    _supports_early_block_release = False
    # Whether a request may have several saves in flight, each over chunks no
    # earlier one covers; only a store keyed per chunk takes them in any order.
    _overlapping_saves = False
    _request_meta_type = LMCacheReqMeta
    _step_meta_type = LMCacheOffloadMetadata

    def __init__(
        self,
        config,
        *,
        chunk_size: int,
        lookup_client,
    ) -> None:
        """Initialize layout-independent chunked scheduling state.

        The standalone connector supplies LMCache's legacy lookup client. The
        multiprocess connector supplies a small adapter with the same public
        ``lookup``/``clear_lookup_status`` methods, so both transports retain one
        scheduling and exact-completion implementation. The two differ in one
        documented way: the adapter's ``lookup`` also returns ``None``, meaning
        "the worker did not answer in time", which is not a hit of zero and must
        not be remembered as one.
        """
        self._init_offload_statistics()
        self._config = config
        kvc = getattr(config, "kv_transfer_config", {}) or {}
        self.kv_role = validated_kv_role(kvc)
        self._do_save = self.kv_role in ("offload", "kv_both", "kv_producer")
        self._do_load = self.kv_role in ("offload", "kv_both", "kv_consumer")
        self.block_size = offcfg._strict_integer(
            "Offload block size",
            config.kv_cache_block_size,
            minimum=1,
        )
        self.virtual_block_size = self.block_size * int(
            getattr(config, "decode_context_parallel_size", 1) or 1
        )
        self.chunk_size = offcfg._strict_integer(
            "LMCache chunk size",
            chunk_size,
            minimum=1,
        )
        self._lookup_client = as_lookup_client(lookup_client)

        # Optional veto on how far a reported hit may reach, installed by a
        # hybrid connector. A model whose recurrent state must be restored
        # alongside the KV has a second condition this scheduler knows nothing
        # about -- the state at the hit boundary has to exist too -- and the
        # only safe answer to a missing state is a shorter hit. Called with
        # ``(seq, hit)`` and returns the permitted hit.
        self._hit_cap_hook = None

        # req_id -> LoadSpec (pending load decided at match time)
        self._load_specs: dict[str, LoadSpec] = {}
        # req_id -> Sequence (queued to recv this step)
        self._reqs_need_recv: dict[str, object] = {}
        # req_id -> HBM chunk frontier for an emitted load. If the load fails,
        # lower the save frontier to this value so recomputed chunks can be
        # stored again.
        self._load_save_floors: dict[str, int] = {}
        # req_id -> LMCache chunk frontier observed by lookup. The scheduler
        # should not re-save this already-persisted prefix unless a later load
        # actually fails.
        self._hit_save_floors: dict[str, int] = {}
        # Persistent save tracker: sid -> [seq, saved_offset]. A seq's prompt
        # prefix is stored to LMCache once prefill computes it
        # (seq.prefix_hashes_published flips True), chunk by chunk.
        self._save_tracker: dict[str, list] = {}
        # The save tracker as it was before the last admission, `(sid, frontier
        # or None)`: a take-back (`cancel_preadmission`) restores it.
        self._admission_undo: tuple[str, int | None] | None = None
        # Round-robin cursor over `_save_tracker`: the last sid that emitted a
        # save. Subclasses may bound the number of outstanding saves through
        # `_may_emit_save`; resuming after this sid prevents starvation.
        self._save_rr_last: str | None = None
        # sid -> its oldest save in flight, by exact generation (a late report of
        # an older lifecycle frees nothing); later ones are `_save_followers`.
        self._save_inflight: dict[str, SaveCompletionId] = {}
        # Early block-release bookkeeping. Operation maps retain the exact
        # token-index -> block-id relationship frozen at save emission; the
        # per-request lease set exists only after request teardown transfers a
        # refcount share from the request to the save. Source-safe and
        # store-terminal are separate connector completions.
        self._early_release = bool(self._supports_early_block_release)
        self._save_operation_blocks: dict[SaveOperationId, dict[int, int]] = {}
        self._save_operation_safe: dict[SaveOperationId, set[int]] = {}
        self._save_operation_owner: dict[SaveOperationId, object] = {}
        self._save_lease_blocks: dict[int, set[int]] = {}
        self._save_lease_at: dict[int, float] = {}
        self._save_lease_owner: dict[int, object] = {}
        self._pending_source_safe_releases: list[frozenset] = []
        self._source_safe_waiting_for_store: dict[SaveOperationId, set[int]] = {}
        # A failed store may retry only after every TP rank has stopped reading
        # its source. A post-submit failure need not provide that guarantee.
        self._save_previous_frontier: dict[SaveOperationId, int] = {}
        self._save_previous_owner: dict[SaveOperationId, object] = {}
        self._save_quiescent: set[SaveOperationId] = set()
        self._save_retry_blocked: dict[str, SaveOperationId] = {}
        self._ensure_save_retry_state()
        self._save_nonce = 0
        self._load_nonce = 0
        self._load_lifecycles: dict[str, object] = {}
        self._active_load_operations: dict[str, tuple[object, LoadOperationId]] = {}
        self._lookup_in_step: list[str] = []
        self._lookup_results: dict[str, tuple[object, int]] = {}
        self._handoff_loads: set[str] = set()
        self._block_manager = None
        self._lookup_defer_since: dict[str, float] = {}
        # Unaligned handoff is always on: when the HBM prefix-cache hit is not
        # chunk-aligned, recompute the misaligned head up to the next chunk
        # boundary, then load the aligned remainder from CPU. (Previously gated
        # by the OFFLOAD_UNALIGNED_HANDOFF env var; now unconditional.)
        self._min_load_tokens = config.offload_min_load_tokens

    def close(self) -> None:
        if self._lookup_client is not None:
            self._lookup_client.close()

    def bind_block_manager(self, block_manager) -> None:
        if self._block_manager is not None and self._block_manager is not block_manager:
            raise RuntimeError("offload scheduler is already bound to a block manager")
        self._block_manager = block_manager

    # -- match: how many extra tokens can come from CPU/NVMe -------------
    def _begin_load_lifecycle(self, seq) -> None:
        sid = str(seq.id)
        previous = self._load_lifecycles.get(sid)
        if previous is not None and previous is not seq:
            self._clear_pending_load(sid)
            self._active_load_operations.pop(sid, None)
            self._load_failed_seqs.pop(sid, None)
            self._forget_tier_hit(sid)
        self._load_lifecycles[sid] = seq

    def _lookup_token_ids(self, seq) -> list[int]:
        """The prompt extent this layout can safely ask the tier to resume."""
        return list(seq.token_ids[: seq.num_prompt_tokens])

    def _lookup_len(self, seq) -> int:
        """`len(self._lookup_token_ids(seq))` without copying the prompt."""
        return int(seq.num_prompt_tokens)

    def _lookup_wanted(self, seq) -> bool:
        """Whether a tier lookup for `seq` can change what is loaded; a tier
        that knows prompts it never loads from narrows this."""
        return self._lookup_len(seq) > 0

    def install_hit_cap_hook(self, hook) -> None:
        """Let a hybrid connector shorten every hit this scheduler reports.

        One hook, not a list: the cap is a correctness constraint rather than a
        policy, and two of them would raise the question of which wins for a
        reader who has to be sure the answer is "the shortest".
        """
        self._hit_cap_hook = hook

    def get_num_new_matched_tokens(self, seq) -> tuple[int, bool]:
        t0 = time.perf_counter()
        try:
            return self._get_num_new_matched_tokens(seq)
        finally:
            self._perf_bump("matched_us", int((time.perf_counter() - t0) * 1e6))
            self._perf_bump("matched_n")

    def _get_num_new_matched_tokens(self, seq) -> tuple[int, bool]:
        """How many extra prompt tokens the external tier can supply.

        Called once per step for as long as the request stays unadmitted, so
        the tier hit is remembered rather than asked for again
        (`OffloadSchedulerMixin._init_tier_hit_memo`) while the answer below is
        re-derived every call. A remembered hit carries no worker-side lookup
        pin; the pin is re-taken where the load is committed
        (`OffloadSchedulerMixin._ensure_lookup_pin`).
        """

        if not self._do_load or self._lookup_client is None:
            return 0, False
        self._begin_load_lifecycle(seq)
        sid = str(seq.id)
        if self._repeat_load_suppressed(seq, sid):
            return 0, False
        if self._lookup_len(seq) <= 0:
            return 0, False
        pending = self._lookup_results.get(sid)
        if pending is not None and pending[0] is not seq:
            # An older lifecycle still owns this worker-side pin. Its cleanup
            # must be dispatched before the ID can acquire a new lease.
            return 0, False
        if pending is not None:
            hit = pending[1]
        else:
            remembered, hit = self._remembered_tier_hit(seq, sid)
            if not remembered:
                hit = self._fresh_tier_lookup(seq, sid)
        if hit is None:
            return 0, False
        return self._answer_from_tier_hit(seq, sid, hit)

    def prefetch_lookups(self, seqs) -> None:
        """Send lookups for waiting requests before they reach admission.

        Called once per scheduling pass with the head of the waiting queue.
        The answer is consumed by the ordinary `_fresh_tier_lookup` when the
        request is admitted, so only the round trip moves off the admission
        path; the hit, its pin and the memo are exactly what a synchronous
        lookup would have produced.
        """
        client = self._lookup_client
        submit = getattr(client, "submit", None)
        if submit is None or not self._do_load:
            return
        t0 = time.perf_counter()
        client.pump()
        budget = envs.OFFLOAD_ASYNC_LOOKUP_DEPTH
        memo = self._tier_hit_memo or {}
        pending = client.pending_ids()
        for seq in seqs:
            if budget <= 0:
                break
            sid = str(seq.id)
            if sid in pending or sid in self._lookup_results or sid in self._load_specs:
                continue
            entry = memo.get(sid)
            if entry is not None and entry[0]() is seq:
                continue
            if self._load_failed_seqs.get(sid) is seq:
                continue
            # Its lookup was consumed when it parked; a finished load moves it
            # to the head before admission sets `offload_loaded`.
            if getattr(seq, "status", None) == SequenceStatus.WAITING_FOR_REMOTE_KVS:
                continue
            if resumes_offload_prefill(seq):
                continue
            if not self._lookup_wanted(seq):
                continue
            budget -= 1
            if submit(
                self._lookup_token_ids(seq), sid, **self._tier_lookup_kwargs(seq)
            ):
                self._perf_bump("lookup_prefetched")
        self._perf_bump("prefetch_us", int((time.perf_counter() - t0) * 1e6))

    def _load_ruled_out(self, seq, num_hbm_tokens: int) -> bool:
        """Whether no tier answer could make `seq` load anything.

        Every load path compares the tier hit with the post-allocation HBM
        prefix and refuses a load shorter than `_min_load_tokens`
        (`_decide_load_after_alloc`; the unaligned handoff only adds
        refusals). A tier hit never exceeds the prompt, so when the uncached
        tail is already below the threshold, no answer can produce a load.
        Using the connector's own threshold keeps this check and the load
        decision consistent.
        """
        if not self._do_load or self._lookup_client is None:
            return False
        hbm = max(0, int(num_hbm_tokens))
        # Store admission can reload an unaligned HBM tail. Its load budget
        # therefore starts at the preceding chunk, as the actual load does.
        if self.lowers_hbm_hit_to_chunk:
            hbm = chunk_floor(hbm, self.chunk_size)
        uncached = int(seq.num_tokens) - hbm
        return uncached < int(self._min_load_tokens)

    def can_detach_lookup(self, seq, num_hbm_tokens: int) -> bool:
        """Whether admission may proceed without waiting for `seq`'s lookup.

        Side-effect free, so the scheduler can ask before its admission checks
        and call `detach_lookup` only once the request is admitted. Requires:
        - `_load_ruled_out`: the answer cannot change what is loaded;
        - no load or consumed lookup in this lifecycle, which the ordinary
          path finishes;
        - an asynchronous lookup that is in flight or can be sent. A detached
          lookup is still sent, for its side effects (L1 recency and the MP
          session); a client that only looks up synchronously cannot do that.
        """
        if not self._load_ruled_out(seq, num_hbm_tokens):
            return False
        sid = str(seq.id)
        if (
            sid in self._load_specs
            or sid in self._lookup_results
            or sid in self._active_load_operations
        ):
            return False
        client = self._lookup_client
        if sid in client.pending_ids():
            return True
        supports_async = getattr(client, "supports_async", None)
        return (
            callable(supports_async)
            and bool(supports_async())
            and self._lookup_wanted(seq)
        )

    def detach_lookup(self, seq, num_hbm_tokens: int) -> bool:
        """Admit `seq` without its lookup's answer; keep the lookup itself.

        Called after the request is admitted. Sends the lookup unless a
        prefetch already did: on LMCache MP the lookup refreshes the prefix's
        L1 recency and opens the session whose end touches every chunk of the
        request. The client releases the answer's read locks when it arrives
        and reports the hit to `reconcile_detached_lookups`.

        The save floor starts at the HBM prefix and is corrected by
        `reconcile_detached_lookups`.

        Returns False, changing nothing, when the lookup cannot be tracked;
        the request then runs without a tier lookup, which loses only the LRU
        refresh (`_load_ruled_out` already excludes a load).
        """
        if not self.can_detach_lookup(seq, num_hbm_tokens):
            return False
        sid = str(seq.id)
        client = self._lookup_client
        if sid not in client.pending_ids():
            if not client.submit(
                self._lookup_token_ids(seq), sid, **self._tier_lookup_kwargs(seq)
            ):
                return False
            self._perf_bump("lookup_detached_sent")
        # Registered before `discard`, which releases an answered lookup at once.
        self._detached_lookups[sid] = seq
        client.discard(sid)
        self._lookup_defer_since.pop(sid, None)
        self._forget_tier_hit(sid)
        floor = self._chunk_floor(max(0, int(num_hbm_tokens)))
        if floor > 0:
            self._hit_save_floors[sid] = floor
        self._perf_bump("lookup_detached")
        return True

    def reconcile_detached_lookups(self) -> None:
        """Correct detached requests' save floors from their lookups' outcome.

        HBM residency does not prove the tier still holds the prefix: LMCache
        evicts independently, and because it matches contiguously from
        position 0, one missing chunk hides every later one. So:
        - an answered lookup lowers the floor to the tier's contiguous hit,
          and the chunks above it are saved again;
        - a lookup that ended without an answer (failed or timed out) gives
          no information, so the floor drops to 0.

        Best-effort: if the request finishes before its lookup answers, it
        saves nothing more, and the next request on the prefix repairs the
        gap with its own lookup.
        """
        client = self._lookup_client
        pop_hits = getattr(client, "pop_discarded_hits", None)
        if not callable(pop_hits):
            return
        try:
            hits = pop_hits()
        except Exception:
            logger.warning(
                "LMCache: reading discarded lookup hits failed", exc_info=True
            )
            hits = {}
        detached = self._detached_lookups
        for sid, hit in hits.items():
            seq = detached.pop(sid, None)
            if seq is not None and self._lower_save_floor(
                sid, seq, self._chunk_floor(max(0, int(hit)))
            ):
                self._perf_bump("detached_floor_lowered")

        in_flight = client.pending_ids() if client is not None else ()
        for sid, seq in list(detached.items()):
            if sid not in in_flight:
                del detached[sid]
                if self._lower_save_floor(sid, seq, 0):
                    self._perf_bump("detached_floor_reset")
            elif not self._is_tracked(sid, seq):
                # Finished while its lookup is in flight: nothing left to fix.
                del detached[sid]

    @property
    def _detached_lookups(self) -> dict[str, object]:
        """Admitted requests whose detached lookup has not answered yet.

        Created on first use, like the MP scheduler's `_pending_session_ends`,
        so schedulers assembled without this base's `__init__` still work.
        """
        return self.__dict__.setdefault("_detached_lookups_by_sid", {})

    def _is_tracked(self, sid: str, seq) -> bool:
        entry = self._save_tracker.get(sid)
        return entry is not None and entry[0] is seq

    def _lower_save_floor(self, sid: str, seq, tokens: int) -> bool:
        """Lower `sid`'s save floor to `tokens`; True if its tracker moved."""
        floor = self._hit_save_floors.get(sid)
        if floor is not None and tokens < floor:
            self._hit_save_floors[sid] = tokens
        if self._is_tracked(sid, seq) and tokens < int(self._save_tracker[sid][1]):
            self._save_tracker[sid][1] = tokens
            return True
        return False

    def _tier_lookup_kwargs(self, seq) -> dict:
        """A tier lookup's arguments past the prompt: the media salt, for a tier
        that keys by it through the call."""
        return tier_lookup_kwargs(seq)

    def _lookup_in_flight(self, seq) -> bool:
        """Submitted, not answered; advances the client, starts no clock."""
        client = self._lookup_client
        sid = str(seq.id)
        return client is not None and client.is_pending(sid) and not client.poll(sid)

    def lookup_would_defer(self, seq) -> bool:
        """What `lookup_pending` would answer, without starting the defer clock:
        for probes that must not decide when `seq`'s window runs out."""
        if not self._lookup_in_flight(seq):
            return False
        first = self._lookup_defer_since.get(str(seq.id))
        return first is None or time.monotonic() - first <= envs.OFFLOAD_LOOKUP_DEFER_S

    def lookup_pending(self, seq) -> bool:
        """True while admission should pass over `seq`: its lookup is in flight.

        Waiting a step or two for an answer that may carry tens of thousands of
        prompt tokens is cheaper than either blocking the scheduler thread on
        it (every DP rank waits in lockstep) or admitting the request without
        it (a recompute). Bounded by `OFFLOAD_LOOKUP_DEFER_S` from the first
        call here, which Phase 2 makes, or `Scheduler.has_forward_work` when
        its DP vote (`ATOM_DP_IDLE_WHEN_BLOCKED`) first sees `seq` blocked, at
        the time the first pass would have; past it admission goes ahead with
        whatever answer the lookup holds.
        """
        sid = str(seq.id)
        if not self._lookup_in_flight(seq):
            self._lookup_defer_since.pop(sid, None)
            return False
        now = time.monotonic()
        first = self._lookup_defer_since.setdefault(sid, now)
        if now - first > envs.OFFLOAD_LOOKUP_DEFER_S:
            self._perf_bump("lookup_defer_expired")
            return False
        self._perf_bump("lookup_deferred")
        return True

    # Whether the scheduler may start this tier's load at the chunk floor of an
    # unaligned HBM hit (`BlockManager.lower_hit_to_chunk`) instead of handing
    # off through a prefill to the next chunk boundary.
    lowers_hbm_hit_to_chunk = False

    def held_tier_hit(self, seq) -> int:
        """The tier hit armed for `seq`'s coming load, 0 when none.

        Set by `get_num_new_matched_tokens`; read side-effect free by the
        scheduler to decide how far down the HBM hit may be lowered.
        """
        spec = self._load_specs.get(str(seq.id))
        return int(spec.lmcache_cached_tokens) if spec is not None else 0

    def lookup_ready(self, seq) -> bool:
        """Whether `seq`'s tier answer can be consumed without a round trip.

        True when the answer is already held (`_lookup_results`) or its async
        lookup has answered and waits to be consumed (submitted, no longer in
        flight). `Scheduler._early_load_tier_prefixes` asks this so that it
        never blocks the scheduler thread -- and with it every DP rank -- on a
        synchronous lookup. It does not advance the lookup: call it after
        `lookup_pending`, or after a lookup driver thread answered.
        """
        sid = str(seq.id)
        held = self._lookup_results.get(sid)
        if held is not None:
            return held[0] is seq
        client = self._lookup_client
        return client is not None and bool(client.answered(sid))

    def cancel_preadmission(self, seq) -> None:
        """Forget an admission the scheduler takes back before any dispatch.

        `Scheduler._early_load_tier_prefixes` allocates and notifies this
        connector like a normal admission, then hands the request back to
        `waiting` when the outcome is not a load it can park for. Cancel its
        pending load -- which also gives the lookup's read locks back
        (`_clear_pending_load`) -- and drop the held answer, so the next
        admission asks the tier again instead of reusing an answer nothing pins
        (`_ensure_lookup_pin` trusts a held answer).
        """
        sid = str(seq.id)
        self._undo_admission_save_frontier(seq, sid)
        self.cancel_pending_load(seq)
        held = self._lookup_results.get(sid)
        if held is not None and held[0] is seq:
            del self._lookup_results[sid]
        self._forget_tier_hit(sid)

    def _undo_admission_save_frontier(self, seq, sid: str) -> None:
        """Give the save tracker back what `update_state_after_alloc` set for an
        admission the scheduler withdraws. Otherwise the frontier raised past the
        tier hit survives: if that prefix is evicted before the next admission,
        saves skip it and the Store cannot be refilled contiguously. A save
        generation dispatched before the admission keeps its own frontier."""
        undo, self._admission_undo = self._admission_undo, None
        if undo is None or undo[0] != sid:
            return
        entry = self._save_tracker.get(sid)
        if entry is None or entry[0] is not seq:
            return
        if undo[1] is None:
            del self._save_tracker[sid]
        else:
            entry[1] = undo[1]

    def _fresh_tier_lookup(self, seq, sid: str) -> int | None:
        """Ask the tier, take its pin, and remember the hit. None if it did not answer."""

        num_prompt = seq.num_prompt_tokens
        if sid not in self._lookup_in_step:
            self._lookup_in_step.append(sid)
        self._lookup_results[sid] = (seq, 0)
        _t0 = time.perf_counter()
        try:
            hit = self._tier_lookup(seq, sid)
            _us = int((time.perf_counter() - _t0) * 1e6)
            self._perf_bump("lookup_n")
            self._perf_bump("lookup_us", _us)
            if _us > self.__dict__.get("_perf_lookup_max_us", 0):
                self._perf_lookup_max_us = _us
                self._perf_counters["lookup_max_us"] = _us
            self._perf_bump("lookup_prompt_tokens", num_prompt)
            self._perf_bump("lookup_hbm_tokens", int(seq.num_cached_tokens))
            self._perf_bump("lookup_hit_tokens", int(hit or 0))
            if hit is None:
                self._perf_bump("lookup_none")
        except Exception:
            # The ID stays in `_lookup_in_step` so the dispatch unpins whatever
            # a half-run lookup may have taken.
            logger.exception("LMCache offload lookup failed for seq %s", seq.id)
            self._lookup_results.pop(sid, None)
            self._remember_tier_hit(seq, sid, None)
            return None
        if hit is None:
            self._lookup_results.pop(sid, None)
        else:
            hit = int(hit)
            self._lookup_results[sid] = (seq, hit)
        self._remember_tier_hit(seq, sid, hit)
        if logger.isEnabledFor(logging.DEBUG):
            _lh = None
            try:
                tdb = getattr(self._lookup_client, "token_database", None)
                if tdb is not None:
                    _lh = [
                        k
                        for (_s, _e, k) in list(
                            tdb.process_tokens(
                                self._lookup_token_ids(seq), make_key=False
                            )
                        )[:3]
                    ]
            except Exception as e:  # noqa: BLE001  # debug-only introspection
                _lh = f"err:{e}"
            logger.debug(
                "[OFFLOAD-LOOKUP] seq=%s num_prompt=%d hbm_cached=%d hit=%s lookuphash3=%s",
                seq.id,
                num_prompt,
                int(seq.num_cached_tokens),
                hit,
                _lh,
            )
        return hit

    def _tier_lookup(self, seq, sid: str) -> int | None:
        """One synchronous tier lookup of `seq`'s prompt under lookup id `sid`.

        The seam a layout overrides to ask the tier differently (the M3
        layout's `ATOM_OFFLOAD_PREHASHED_SAVE` sends its cached chunk hashes);
        the caller owns the pin and memo bookkeeping either way.
        """
        return self._lookup_client.lookup(
            self._lookup_token_ids(seq), lookup_id=sid, **self._tier_lookup_kwargs(seq)
        )

    def _answer_from_tier_hit(self, seq, sid: str, hit: int) -> tuple[int, bool]:
        """Turn a tier hit into this step's answer, and arm what it implies."""

        if not hit:
            return 0, False
        num_prompt = seq.num_prompt_tokens
        frontier = int(seq.num_cached_tokens)
        hit = self._loadable_hit(hit, num_prompt)
        if self._hit_cap_hook is not None:
            # After `_loadable_hit`, so the hook caps the hit that will
            # actually be requested; before the save floor is recorded, so a
            # capped hit does not leave a floor claiming the tier already holds
            # the part that was just refused. The cap names a state boundary,
            # which need not be a chunk multiple, so it is floored again --
            # `_loadable_hit`'s own reason applies unchanged to the capped
            # length.
            capped = int(self._hit_cap_hook(seq, hit))
            if capped < hit:
                logger.debug(
                    "[OFFLOAD-LOOKUP] seq=%s hit capped %d -> %d",
                    seq.id,
                    hit,
                    capped,
                )
                hit = self._chunk_floor(capped)
            if hit <= 0:
                self._clear_pending_load(sid)
                self._hit_save_floors.pop(sid, None)
                return 0, False
        self._hit_save_floors[sid] = hit
        need = hit - frontier
        if need <= 0:
            self._clear_pending_load(sid)
            self._hit_save_floors[sid] = self._chunk_floor(hit)
            return 0, False
        self._load_specs[sid] = LoadSpec(
            hbm_cached_tokens=frontier,
            lmcache_cached_tokens=hit,
            can_load=False,
        )
        # True => park in WAITING_FOR_REMOTE_KVS
        return need, True

    def update_state_after_alloc(self, seq) -> None:
        self._begin_load_lifecycle(seq)
        sid = str(seq.id)
        # Admitted: the frontier moves and the load spec is dispatched, so a
        # remembered hit has been spent. A preempted request asks again.
        self._forget_tier_hit(sid)
        ls = self._load_specs.get(sid) if self._do_load else None
        logger.debug(
            "[OFFLOAD-ALLOC] seq=%s ls_found=%s num_cached_now=%s",
            seq.id,
            ls is not None,
            int(getattr(seq, "num_cached_tokens", -1)),
        )
        if ls is not None:
            ls.can_load = True
            self._reqs_need_recv[sid] = seq
        # Track for save; build_connector_meta stores chunks once the scheduler's
        # computed frontier (seq.num_cached_tokens) has advanced past them.
        #
        # If LMCache lookup already found a prefix for this request, do not save
        # that prefix again. This covers both direct loads and the
        # hbm_satisfies_after_alloc case where HBM prefix cache already covers
        # the lookup hit. Only suffix chunks computed by this request should be
        # stored.
        initial_saved = max(
            self._lmcache_hit_save_floor(ls),
            int(self._hit_save_floors.get(sid, 0)),
        )
        if self._do_save:
            entry = self._save_tracker.get(sid)
            if entry is None or entry[0] is not seq:
                # What a take-back (`cancel_preadmission`) restores: no tracker
                # entry, or the frontier before this admission.
                self._admission_undo = (sid, None)
                self._save_tracker[sid] = [seq, initial_saved]
            else:
                self._admission_undo = (sid, int(entry[1]))
                entry[1] = max(int(entry[1]), initial_saved)

    def _clear_pending_load(self, sid: str) -> None:
        self._load_specs.pop(sid, None)
        self._reqs_need_recv.pop(sid, None)
        self._handoff_loads.discard(sid)
        self._load_save_floors.pop(sid, None)
        self._hit_save_floors.pop(sid, None)
        self._release_lookup(sid)

    def _release_lookup(self, sid: str) -> None:
        """Clear this request's lookup once no load spec needs it."""
        # The in-process client only clears its memo: the worker pins are
        # released by the next metadata dispatch, which keeps the ID. The MP
        # client also frees the lookup's read locks, unless a submitted
        # retrieve has taken them over (`complete_retrieve`).
        if self._lookup_client is not None:
            try:
                self._lookup_client.clear_lookup_status(sid)
            except Exception:
                logger.debug(
                    "LMCache offload: lookup status cleanup failed for req=%s",
                    sid,
                    exc_info=True,
                )

    def _decide_load_after_alloc(
        self, seq, ls: LoadSpec
    ) -> tuple[bool, str, int, int, int, int]:
        hbm = int(getattr(seq, "num_cached_tokens", ls.hbm_cached_tokens))
        ls.hbm_cached_tokens = hbm
        return self._load_decision(seq, ls, hbm, getattr(seq, "offload_joint", None))

    def _load_decision(
        self, seq, ls: LoadSpec, hbm: int, joint
    ) -> tuple[bool, str, int, int, int, int]:
        """`_decide_load_after_alloc` as a function of what it decides on: the
        load spec, the HBM prefix `hbm` the request keeps and its joint
        boundary `joint` (a hybrid layout's rule reads it), changing nothing;
        so `load_takes_lane` asks it before `allocate`."""
        lmc = int(ls.lmcache_cached_tokens)
        chunk = int(self.chunk_size or 256)
        need = lmc - hbm
        if lmc <= hbm:
            return False, "hbm_satisfies_after_alloc", hbm, lmc, need, chunk
        if hbm % chunk != 0:
            return False, "unaligned_hbm_prefill", hbm, lmc, need, chunk
        min_load = int(self._min_load_tokens)
        if not tier_load_tokens(hbm, lmc, chunk, min_load):
            return False, "too_small", hbm, lmc, need, chunk
        return True, "aligned_large_hit", hbm, lmc, need, chunk

    def adjust_prefill_chunk_after_alloc(self, seq, chunk: int) -> int:
        sid = str(seq.id)
        if sid not in self._handoff_loads:
            return chunk
        boundary = getattr(seq, "offload_handoff_boundary_tokens", None)
        if boundary is None:
            return chunk
        hbm = int(getattr(seq, "num_cached_tokens", 0))
        limit = int(boundary) - hbm
        if limit <= 0:
            return chunk
        adjusted = min(int(chunk), limit)
        return max(1, adjusted)

    def _may_emit_save(self) -> bool:
        """Return whether another save may be emitted this scheduler step."""
        return True

    def _new_load_operation(self, seq) -> LoadOperationId:
        operation = LoadOperationId(seq.id, self._load_nonce)
        self._load_nonce += 1
        return operation

    def _build_save_request(
        self,
        seq,
        saved: int,
        aligned: int,
        operation: SaveOperationId,
        block_ids: list[int],
        is_last_prefill: bool,
    ) -> LMCacheReqMeta | None:
        """Admit any layout-specific sources before advancing the watermark."""
        return self._request_meta_type(
            req_id=seq.id,
            token_ids=self._transfer_tokens(seq, aligned),
            block_ids=block_ids,
            save_spec=SaveSpec(skip_leading_tokens=saved, can_save=True),
            is_last_prefill=is_last_prefill,
            save_operation=operation,
            cache_salt=tier_cache_salt(seq),
        )

    def _retire_finished_save(self, sid: str, seq) -> None:
        """Retire a finished request's save that will never be emitted.

        Gives back the suffix leased at teardown, except blocks another
        operation of this request may still read; `_release_operation_lease`
        frees those when that operation becomes source-safe.
        """
        entry = self._save_tracker.get(sid)
        if entry is None or entry[0] is not seq:
            return
        self._save_tracker.pop(sid, None)
        self._forget_save_retries(sid, seq)
        lease_key = id(seq)
        leased = self._save_lease_blocks.get(lease_key)
        if not leased:
            return
        still_read: set[int] = set()
        for operation, owner in self._save_operation_owner.items():
            if owner is seq:
                still_read.update(
                    self._save_operation_blocks.get(operation, {}).values()
                )
        self._return_leased_blocks(lease_key, leased - still_read)

    def _return_leased_blocks(self, lease_key, blocks) -> None:
        """Give `blocks` back from the request lease `lease_key` names.

        The ones the lease still holds go to the next source-safe release, and
        the lease is dropped once nothing is left in it. `abandon_save` and
        `reclaim_stale_leases` drop a whole lease without it.
        """
        leased = self._save_lease_blocks.get(lease_key)
        releasable = set(blocks) & leased if leased is not None else set()
        if not releasable:
            return
        leased.difference_update(releasable)
        self._pending_source_safe_releases.append(frozenset(releasable))
        self.total_source_safe_released_blocks += len(releasable)
        if not leased:
            self._save_lease_blocks.pop(lease_key, None)
            self._save_lease_at.pop(lease_key, None)
            self._save_lease_owner.pop(lease_key, None)

    def _build_load_request(
        self,
        seq,
        load_spec: LoadSpec,
        load_operation: LoadOperationId,
        transfer_end: int,
    ) -> LMCacheReqMeta:
        """Describe one dispatched load of ``[hbm, transfer_end)`` to the worker.

        Ships the prompt prefix the transfer covers, from which the worker
        derives the chunk keys. A transport keyed differently overrides this.
        """
        return self._request_meta_type(
            req_id=seq.id,
            token_ids=self._transfer_tokens(seq, transfer_end),
            block_ids=list(seq.block_table),
            load_spec=load_spec,
            load_operation=load_operation,
            cache_salt=tier_cache_salt(seq),
        )

    def _transfer_tokens(self, seq, end: int):
        """The token ids a transfer covering ``[0, end)`` ships; a transport
        that keeps the prefix worker-side overrides it (LMCache MP)."""
        return list(seq.token_ids[:end])

    def _late_save_frontier(self, seq, saved: int, available: int) -> int:
        """Return the largest layout-valid boundary for a late-acquired source."""
        del seq, saved
        return self._chunk_floor(available)

    def _reacquires_late_source(self) -> bool:
        """Whether a finished request's final save reacquires its prefix by hash.

        Only a bound `BlockManager` with prefix caching has a hash index to
        reacquire through. Without one (the vLLM plugin, or
        `--no-enable_prefix_caching`) teardown instead leases the unemitted
        suffix of the frozen block table, and the final save reads exactly
        those leased blocks.
        """
        manager = self._block_manager
        return manager is not None and bool(
            getattr(manager, "enable_prefix_caching", False)
        )

    def _late_save_source(
        self, seq, saved: int, aligned: int
    ) -> tuple[int, list[int], frozenset[int]] | None:
        """Reacquire a finished request's still-resident prefix at admission."""
        if not self._reacquires_late_source():
            raise RuntimeError("late offload save requires a prefix-cache index")
        block_ids, available, claimed = self._block_manager.acquire_offload_prefix(
            seq, saved, aligned
        )
        target = self._late_save_frontier(seq, saved, available)
        source_block_size = int(getattr(self, "virtual_block_size", self.block_size))
        keep_count = max(0, (target - saved) // source_block_size)
        keep = frozenset(claimed[:keep_count])
        drop = claimed[keep_count:]
        if drop:
            self._block_manager.free_leased_blocks(drop)
        if available < aligned:
            # A block of the prefix was evicted (or reused) between teardown
            # and admission, so the final save stores less than was computed.
            self.total_truncated_late_saves += 1
            # Early release trades this: the tail's blocks went back to the pool
            # at teardown, so eviction before admission shortens the final save.
            logger.warning(
                "Late offload save of seq %s found %d of %d computed tokens still "
                "resident; the evicted tail is not stored "
                "(total truncated_late_saves=%d)",
                seq.id,
                available,
                aligned,
                self.total_truncated_late_saves,
            )
        if target <= saved:
            # Nothing savable is still resident (or no boundary qualifies):
            # retire the request rather than emit an empty save forever.
            if keep:
                self._block_manager.free_leased_blocks(keep)
            return None
        return target, block_ids, keep

    def _reconcile_lookups_each_step(self) -> None:
        """Release the answers of detached lookups and correct their save floors.

        Every tier that detaches lookups (`detach_lookup`) needs this each step,
        not only LMCache MP: without it a detached request stays in
        `_detached_lookups` and its answer in the client's discarded hits,
        unbounded, and its save floor stays at the HBM prefix even where the
        tier no longer holds it.
        """
        if self._lookup_client is not None:
            self._lookup_client.pump()
        self.reconcile_detached_lookups()

    def build_connector_meta(self) -> LMCacheOffloadMetadata:
        _perf_t0 = time.perf_counter()
        self._reconcile_lookups_each_step()
        meta = self._step_meta_type()
        if self._parked_load_limit:
            # Every build samples the lanes' holds, admission or not.
            self._load_lane_holders()

        # Loads
        logger.debug("[OFFLOAD-BUILD] reqs_need_recv=%d", len(self._reqs_need_recv))
        loading_sids: set[str] = set()
        load_items = list(self._reqs_need_recv.items()) if self._do_load else []
        for sid, seq in load_items:
            ls = self._load_specs.pop(sid, None)
            if ls is None or not ls.can_load:
                logger.debug(
                    "[OFFLOAD-LOAD-SKIP] seq=%s ls=%s can_load=%s",
                    sid,
                    ls is not None,
                    getattr(ls, "can_load", None),
                )
                continue
            # ★ Use the REAL HBM-cached count as the load floor.
            # get_num_new_matched_tokens runs BEFORE the prefix-cache match in
            # block_manager.allocate, so seq.num_cached_tokens was stale (often
            # 0) when the LoadSpec was recorded. By now (post-allocate) it is the
            # true HBM hit. Loading below this floor would overwrite HBM
            # prefix-cache blocks (possibly shared with other seqs) -> output
            # corruption. So load only [hbm_cached, offload_hit).
            should_load, reason, hbm, lmc, need, chunk = self._decide_load_after_alloc(
                seq, ls
            )
            if not should_load:
                self._mark_load_skip(seq, reason, hbm, lmc, need, chunk)
                self._clear_pending_load(sid)
                continue
            # The HBM frontier a load that fails from here on reopens saves to.
            self._load_save_floors[sid] = self._chunk_floor(hbm)
            # This is the one place a retrieve is handed to the worker, so it
            # is where the load's lookup pin has to be live -- a spec derived
            # from a remembered hit has none yet.
            pinned = self._ensure_lookup_pin(seq, sid, ls)
            if not pinned:
                if pinned is _PIN_PENDING:  # only a binding with the flag on
                    self._load_specs[sid] = ls
                    self._pending_loads[sid] = seq
                    continue
                self._mark_load_skip(seq, "tier_lost_prefix", hbm, lmc, need, chunk)
                if pinned is False:
                    # The tier answered less: it no longer holds the prefix
                    # this request recomputes. (None: the lookup did not answer,
                    # and the tier most likely still does.)
                    self._reopen_saves(sid)
                self._clear_pending_load(sid)
                continue
            # num_cached after load = max(HBM, offload); never drop below HBM.
            # The scheduler needs the physical load floor to publish the
            # restored blocks' hashes before resuming suffix prefill.
            seq.offload_load_start_tokens = hbm
            seq.offload_loaded_tokens = self._claim_after_load(seq, hbm, lmc)
            # req_id MUST be the raw seq.id (the type the scheduler compares
            # against in _update_waiting_for_remote_kv); str(seq.id) is only for
            # LMCache's lookup/pin API. A str here silently never wakes the seq.
            logger.debug(
                "[OFFLOAD-LOAD-EMIT] seq=%s hbm_cached=%d lmc_cached=%d "
                "offload_loaded=%d need=%d min_load=%d nblocks=%d reason=aligned_large_hit",
                seq.id,
                hbm,
                lmc,
                seq.offload_loaded_tokens,
                need,
                int(self._min_load_tokens),
                len(list(seq.block_table)),
            )
            loading_sids.add(sid)
            load_operation = self._new_load_operation(seq)
            seq._load_operation = load_operation
            self._active_load_operations[sid] = (seq, load_operation)
            self._track_load_statistics(load_operation, lmc - hbm)
            transfer_end = (
                lmc if ls.transfer_end_tokens is None else int(ls.transfer_end_tokens)
            )
            meta.add_request(
                self._build_load_request(seq, ls, load_operation, transfer_end)
            )
        meta.lookup_requests_in_step = [
            sid
            for sid in self._lookup_in_step
            if sid in loading_sids or sid not in self._load_specs
        ]
        # Saves: store prompt chunks up to the computed frontier,
        # seq.num_cached_tokens. Without PP it advances once a chunk's forward
        # has returned. Under PP, schedule() advances it as it dispatches a
        # chunk, right after it builds this metadata, so the frontier covers
        # the chunks of every batch dispatched before this one, some of them
        # still running on later stages. The producer fence still orders each
        # save after the forwards it reads: every stage takes metadata and
        # batches in dispatch order, one RPC at a time, and records its fence
        # when it takes this metadata (dense `start_load_kv`), after it has
        # enqueued every earlier forward on the same stream.
        tracker_sids = list(self._save_tracker.keys())
        if tracker_sids and self._save_rr_last in self._save_tracker:
            start = (tracker_sids.index(self._save_rr_last) + 1) % len(tracker_sids)
            tracker_sids = tracker_sids[start:] + tracker_sids[:start]
        for sid in tracker_sids:
            entry = self._save_tracker[sid]
            if not self._do_save:
                continue
            if not self._may_emit_save():
                self._perf_bump("save_cap_block_steps")
                break
            seq, saved = entry
            if sid in self._reqs_need_recv or sid in loading_sids:
                continue  # loading this step; defer its save
            if sid in self._save_inflight and not self._may_overlap_save(sid, saved):
                continue  # one save in flight, or none below the newest's end
            blocked = self._save_retry_blocked.get(sid)
            if blocked is not None and self._save_previous_owner.get(blocked) is seq:
                continue  # failed source may still be in use on another rank
            computed = self._save_computed_tokens(seq)
            is_last_prefill = computed >= int(seq.num_prompt_tokens)
            aligned = self._save_frontier(seq)
            if aligned <= saved:
                continue
            logger.debug(
                "[OFFLOAD-SAVE-EMIT] seq=%s computed=%d num_prompt=%d aligned=%d saved=%d",
                seq.id,
                computed,
                int(seq.num_prompt_tokens),
                aligned,
                saved,
            )
            save_operation = SaveOperationId(seq.id, self._save_nonce)
            self._save_nonce += 1
            late_acquired = frozenset()
            if getattr(seq, "_offload_released", False) and (
                self._reacquires_late_source()
            ):
                late_source = self._late_save_source(seq, saved, aligned)
                if late_source is None:
                    self._perf_bump("late_save_dropped")
                    self._perf_bump("late_save_dropped_tokens", aligned - saved)
                    self._save_tracker.pop(sid, None)
                    self._forget_save_retries(sid, seq)
                    continue
                self._perf_bump("late_save_emit")
                aligned, block_ids, late_acquired = late_source
            else:
                block_ids = list(
                    getattr(seq, "_offload_finished_block_ids", seq.block_table)
                )
            try:
                request = self._build_save_request(
                    seq, saved, aligned, save_operation, block_ids, is_last_prefill
                )
            except Exception:
                if late_acquired:
                    self._block_manager.free_leased_blocks(late_acquired)
                raise
            if request is None:
                if late_acquired:
                    self._block_manager.free_leased_blocks(late_acquired)
                continue
            self._track_save_statistics(save_operation, aligned - saved)
            meta.add_request(request)
            entry[1] = aligned
            self._save_previous_frontier[save_operation] = saved
            self._save_previous_owner[save_operation] = seq
            if sid in self._save_inflight:
                self._save_followers.setdefault(sid, []).append(save_operation)
            else:
                self._save_inflight[sid] = save_operation
            self._save_emitted_end[sid] = aligned
            self._note_save_dispatch(sid, seq, aligned)
            # Every dispatch, a retry too: the workers count a save's source
            # read deadline from its own dispatch, so the reclaim may not
            # start earlier. What bounds retries is `_save_retries_expired`.
            self._refresh_save_reclaim_clock(seq)
            self._save_rr_last = sid
            if getattr(self, "_early_release", False):
                # Freeze the exact token-index -> block-id mapping before a
                # finished request clears its block table. The lease itself is
                # activated only by `activate_block_leases` at teardown.
                source_block_size = getattr(self, "virtual_block_size", self.block_size)
                start_block = saved // source_block_size
                end_block = -(-aligned // source_block_size)  # ceil div
                self._save_operation_blocks[save_operation] = {
                    index: block_ids[index]
                    for index in range(start_block, min(end_block, len(block_ids)))
                }
                self._save_operation_safe[save_operation] = set()
                self._save_operation_owner[save_operation] = seq
                if late_acquired:
                    self.activate_block_leases(seq, late_acquired)
        dispatched = set(meta.lookup_requests_in_step)
        for sid in dispatched:
            self._lookup_results.pop(sid, None)
        self._lookup_in_step = [
            sid for sid in self._lookup_in_step if sid not in dispatched
        ]
        self._reqs_need_recv.clear()
        self._perf_bump("build_meta_us", int((time.perf_counter() - _perf_t0) * 1e6))
        self._perf_bump("build_meta_n")
        self._perf_maybe_log()
        return meta

    def build_load_meta(self) -> LMCacheOffloadMetadata:
        """`build_connector_meta` without the saves, for workers that are
        inside a forward (`load_wait.OffloadLoadWait`). A save's source fence
        is recorded on the forward stream, behind the forward that computed
        its tokens, so saves leave with a step's own metadata only."""
        do_save, self._do_save = self._do_save, False
        try:
            return self.build_connector_meta()
        finally:
            self._do_save = do_save

    # -- saves in flight --------------------------------------------------
    @property
    def _save_followers(self) -> dict[str, list[SaveOperationId]]:
        """sid -> the request's later saves in flight, in emission order.

        Created on first use, like `_detached_lookups`.
        """
        return self.__dict__.setdefault("_save_followers_by_sid", {})

    @property
    def _save_emitted_end(self) -> dict[str, int]:
        """sid -> where the request's newest save in flight ends: one from
        below it (a retry, a reopened range) waits until none is in flight."""
        return self.__dict__.setdefault("_save_emitted_end_by_sid", {})

    def _may_overlap_save(self, sid: str, saved: int) -> bool:
        """Whether ``sid``, with a save in flight, may emit one from ``saved``."""
        end = self._save_emitted_end.get(sid)
        return self._overlapping_saves and end is not None and saved >= end

    def _saves_in_flight(self, sid: str) -> list:
        """``sid``'s saves in flight, oldest first."""
        oldest = self._save_inflight.get(sid)
        if oldest is None:
            return []
        return [oldest, *self._save_followers.get(sid, ())]

    def _saves_in_flight_count(self) -> int:
        return len(self._save_inflight) + sum(map(len, self._save_followers.values()))

    def _save_is_in_flight(self, operation: SaveOperationId) -> bool:
        sid = str(operation.req_id)
        return self._save_inflight.get(sid) == operation or operation in (
            self._save_followers.get(sid, ())
        )

    def _retire_save_in_flight(self, operation: SaveOperationId) -> bool:
        """Drop one save from those in flight; whether it was one of them."""
        sid = str(operation.req_id)
        followers = self._save_followers.get(sid, [])
        if self._save_inflight.get(sid) == operation:
            if followers:
                self._save_inflight[sid] = followers.pop(0)
            else:
                del self._save_inflight[sid]
                self._save_emitted_end.pop(sid, None)
        elif operation in followers:
            followers.remove(operation)
        else:
            return False
        if not followers:
            self._save_followers.pop(sid, None)
        return True

    def _drop_saves_in_flight(self, sid: str) -> list:
        """Drop every save of ``sid`` in flight; returns them, oldest first."""
        operations = self._saves_in_flight(sid)
        self._save_inflight.pop(sid, None)
        self._save_followers.pop(sid, None)
        self._save_emitted_end.pop(sid, None)
        return operations

    def get_statistics(self) -> dict[str, int]:
        statistics = super().get_statistics()
        # Only a scheduler that carries lookup pins past their step
        # (`_lookup_results`); kimi_k3 builds this base without them.
        results = self.__dict__.get("_lookup_results")
        if results is not None:
            # Tier tokens pinned by lookups whose load is not dispatched yet:
            # a waiting request keeps the pin its lookup took until its load.
            statistics["lookup_pinned_tokens"] = sum(
                max(0, int(hit) - int(self._tier_lookup_start(seq)))
                for seq, hit in results.values()
            )
        if self._parked_load_limit:
            # The lanes held now and the bound the scheduler parks loads to,
            # then how they were held (`_LaneHolds`).
            statistics["load_lanes_in_flight"] = self._load_lane_holders()
            statistics["load_lanes_limit"] = self._parked_load_limit
            holds = self._lane_holds
            statistics["load_lanes_blocks"] = holds.blocks
            for key, value in holds.totals.items():
                statistics[f"load_lanes_{key}"] = int(value)
        return statistics

    # -- load lanes (`Scheduler._parked_load_limit`) ----------------------
    # The scheduler's bound on parked loads, once it binds one; 0: none.
    _parked_load_limit = 0
    # A lane held this long is presumed lost -- a terminal report dropped on
    # its way back, or a hand-off never resumed -- and stops counting against
    # the bound, with a warning, so that it cannot keep a lane for good. Far
    # past any load the lanes serve: 12-22, a p90 of 0.6 s, and a queue of 100
    # parked loads under arm C cleared in about 13 s. Yet short of the windows a
    # slow load may still legitimately end in (a joint load's park, the Store's
    # save-abandon window, 300 s by default): a hold presumed lost that ends
    # after all is logged as such and counted in `stale_ended` (`_LaneHolds`).
    _LANE_HOLD_STALE_S = 60.0
    # The clock the holds are timed on.
    _lane_clock = staticmethod(time.monotonic)

    def load_lanes(self) -> LoadLanes | None:
        """The workers' load lanes, and the requests holding one.

        Every PP stage's worker runs a load whole on one thread of its load
        executor, `OFFLOAD_LOAD_WORKERS` wide (`_init_worker_common`): the
        windows of one load follow each other on that thread in every Store
        load mode, so that many loads run at once per stage and the rest wait
        in the executor's FIFO. Each load runs on every stage, which take it
        with a batch in dispatch order.

        A request holds a lane from its admission with a load
        (`update_state_after_alloc`, so a park counts in its own pass) until
        the load is terminal on every stage or cancelled: queued for dispatch,
        waiting for its handoff prefill, or dispatched. None where nothing
        loads (a save-only role). Where a load reports once its unpacks are
        queued on the forward stream (`ATOM_STORE_LOAD_PIPELINE=2`,
        `ATOM_STORE_DEFER_UNPACK`), its thread and its lane are free from that
        report; the windows still queued keep load pool slots, which the next
        load may wait for, inside its own lane. A joint load (a state tier's
        KV leg and its image) reports once both legs landed (the workers'
        joint park), so it holds its lane until then; a state-only load (its
        KV resident) runs on the state tier's own thread and holds none.
        """
        if not self._do_load:
            return None
        # Read once: the scheduler asks at every turn of its admission loop.
        shape = self.__dict__.get("_lane_shape")
        if shape is None:
            shape = self._lane_shape = (
                envs.OFFLOAD_LOAD_WORKERS,
                int(getattr(self._config, "pipeline_parallel_size", 1) or 1),
            )
        return LoadLanes(
            width=shape[0], depth=shape[1], in_flight=self._load_lane_holders()
        )

    def _load_lane_holders(self) -> int:
        """The requests holding a lane now. Under a bound, less those held
        past `_LANE_HOLD_STALE_S`, and the holds are timed (`_LaneHolds`)."""
        # `_pending_loads` holds the loads a build leaves parked on their lease
        # renewal (`ATOM_STORE_ASYNC_RENEW` only), between its two halves --
        # where the build's own `[OFFLOAD-PERF]` line reads this.
        holders = set().union(
            self._reqs_need_recv,
            self.__dict__.get("_pending_loads", ()),
            self._handoff_loads,
            self._active_load_operations,
        )
        if not self._parked_load_limit:
            return len(holders)
        return self._lane_holds.sample(
            self._lane_clock(),
            holders,
            self._lane_hold_blocks,
            self._parked_load_limit,
            self._LANE_HOLD_STALE_S,
        )

    @property
    def _lane_holds(self) -> _LaneHolds:
        """The holds under the bound; created on first use, like
        `_detached_lookups`."""
        holds = self.__dict__.get("_lane_holds_state")
        if holds is None:
            holds = self._lane_holds_state = _LaneHolds(self._lane_clock())
        return holds

    def _lane_hold_blocks(self, sid: str) -> int:
        """The KV blocks the request holding lane `sid` owns."""
        active = self._active_load_operations.get(sid)
        if active is not None:
            seq = active[0]
        else:
            seq = self._reqs_need_recv.get(sid)
            if seq is None:
                seq = self._load_lifecycles.get(sid)
        return len(getattr(seq, "block_table", None) or ())

    def bind_parked_load_limit(self, limit: int) -> None:
        self._parked_load_limit = int(limit)

    def load_takes_lane(self, seq, num_hbm_tokens: int, joint=None) -> bool:
        """Whether admitting `seq` with `num_hbm_tokens` of HBM prefix would
        have the load its lookup armed hold a lane: the decision
        `should_park_for_load_after_alloc` takes once `allocate` has run
        (`_load_decision`), taken now and changing nothing. The load runs, or
        an unaligned prefix hands off to it (`_unaligned_handoff_applies`),
        both holding a lane; a prefix that covers the tier's hit, or leaves
        less of it than a load is worth, loads nothing. `joint`: the joint
        boundary `record_allocation` would commit
        (`BlockManager.preview_allocation`); None reads the request's own."""
        if not self._do_load:
            return False
        ls = self._load_specs.get(str(seq.id))
        if ls is None:
            return False
        if joint is None:
            joint = getattr(seq, "offload_joint", None)
        loads, reason, hbm, lmc, _, chunk = self._load_decision(
            seq, ls, int(num_hbm_tokens), joint
        )
        return loads or (
            reason == "unaligned_hbm_prefill"
            and self._unaligned_handoff_applies(hbm, lmc, chunk)
        )

    def should_defer_free(self, seq) -> bool:
        if self._has_active_load(seq):
            return True
        if not self._do_save:
            return False
        sid = str(seq.id)
        operation_blocks = getattr(self, "_save_operation_blocks", {})
        operation_safe = getattr(self, "_save_operation_safe", {})
        operation_owner = getattr(self, "_save_operation_owner", {})
        unsafe_retired_operation = any(
            owner is seq
            and not set(operation_blocks.get(operation, {}).values()).issubset(
                operation_safe.get(operation, set())
            )
            for operation, owner in operation_owner.items()
        )
        # `_save_inflight` holds a request's oldest save in flight while it has
        # any (`_retire_save_in_flight` promotes the next): held until the last.
        return (
            sid in self._save_inflight
            or self._has_pending_save(seq)
            or unsafe_retired_operation
        )

    def protected_block_ids(self, seq) -> frozenset | None:
        """Exact pending/in-flight source blocks not yet known source-safe.

        None means "this connector cannot narrow the protection" (the layout
        does not support exact leases, or a load is in flight, since a load also
        touches HBM blocks this connector does not track per-range) -- the
        scheduler falls back to deferring the whole request. This includes a
        final save that has not been emitted yet. When the prefix can be
        reacquired by hash (`_reacquires_late_source`) teardown freezes its
        token identity and computed frontier but protects no physical PAGE:
        admission reacquires the still-canonical prefix through the index.
        Otherwise there is nothing to reacquire through, so teardown freezes
        the block table and leases the unemitted suffix, and the final save
        reads exactly those leased blocks.
        """
        if not self._early_release or self._has_active_load(seq):
            return None
        seq._offload_finished = True
        if not hasattr(seq, "_offload_finished_cached_tokens"):
            seq._offload_finished_cached_tokens = min(
                int(getattr(seq, "num_cached_tokens", 0)), int(seq.num_prompt_tokens)
            )

        protected: set[int] = set()
        for operation, blocks in self._save_operation_blocks.items():
            if self._save_operation_owner.get(operation) is not seq:
                continue
            safe = self._save_operation_safe.get(operation, set())
            protected.update(
                block_id for block_id in blocks.values() if block_id not in safe
            )

        if not self._reacquires_late_source():
            table = list(getattr(seq, "_offload_finished_block_ids", seq.block_table))
            seq._offload_finished_block_ids = table
            entry = self._save_tracker.get(str(seq.id))
            if entry is not None and entry[0] is seq:
                saved = int(entry[1])
                aligned = self._save_frontier(seq)
                if aligned > saved:
                    start_block = saved // self.virtual_block_size
                    end_block = -(-aligned // self.virtual_block_size)
                    protected.update(table[start_block:end_block])
        return frozenset(protected)

    def activate_block_leases(self, seq, block_ids: frozenset[int]) -> None:
        """Record the refcount shares transferred at request deallocation."""

        if not self._early_release:
            return
        # Only a partial deallocation reaches here. `protected_block_ids` runs
        # before the scheduler decides, and a request deferred whole still owns
        # its table, so only from now on must a final save reacquire its source.
        seq._offload_released = True
        if not block_ids:
            return
        lease_key = id(seq)
        leased = self._save_lease_blocks.setdefault(lease_key, set())
        self._save_lease_owner[lease_key] = seq
        added = set(block_ids) - leased
        leased.update(added)
        if added:
            self._save_lease_at.setdefault(lease_key, time.monotonic())
            self.total_leased_source_blocks += len(added)

    def take_source_safe_releases(self) -> list[frozenset]:
        """Drain block-ID sets whose lease became source-safe since the last poll."""
        out = self._pending_source_safe_releases
        self._pending_source_safe_releases = []
        return out

    def reclaim_stale_leases(self, timeout_s: float) -> list[frozenset]:
        """Force-release leases whose save never reported, past ``timeout_s``."""
        if timeout_s <= 0 or not self._save_lease_at:
            return []
        now = time.monotonic()
        stale_keys = [
            lease_key
            for lease_key, at in self._save_lease_at.items()
            if now - at >= timeout_s
        ]
        released: list[frozenset] = []
        for lease_key in stale_keys:
            self._save_lease_at.pop(lease_key, None)
            blocks = self._save_lease_blocks.pop(lease_key, None)
            owner = self._save_lease_owner.pop(lease_key, None)
            owned_operations = [
                op
                for op, operation_owner in self._save_previous_owner.items()
                if id(operation_owner) == lease_key
            ]
            sid = str(owner.id) if owner is not None else None
            for operation in self._saves_in_flight(sid) if sid is not None else ():
                if operation in owned_operations:
                    self._retire_save_in_flight(operation)
                    self._cancel_save_statistics(operation)
            for candidate in owned_operations:
                self._save_operation_blocks.pop(candidate, None)
                self._save_operation_safe.pop(candidate, None)
                self._save_operation_owner.pop(candidate, None)
                self._source_safe_waiting_for_store.pop(candidate, None)
                self._save_previous_frontier.pop(candidate, None)
                self._save_previous_owner.pop(candidate, None)
                self._save_quiescent.discard(candidate)
                if sid is not None and self._save_retry_blocked.get(sid) == candidate:
                    self._save_retry_blocked.pop(sid, None)
            if sid is not None:
                entry = self._save_tracker.get(sid)
                if entry is not None and entry[0] is owner:
                    self._save_tracker.pop(sid, None)
                    self._forget_save_retries(sid, owner)
            if blocks:
                released.append(frozenset(blocks))
                self.total_abnormal_lease_reclaims += len(blocks)
        return released

    def release_stalled_save(self, seq) -> None:
        """Hook for layouts that allow the scheduler to reclaim stalled saves."""

    def has_pending_work(self) -> bool:
        """True while a load/cleanup is dispatchable or a save is unreported.

        Feeds ``EngineCore.has_pending_kv_work()``, so it reads only state
        that clears itself: ``_reqs_need_recv`` is emptied by every
        ``build_connector_meta`` except for loads still ``PENDING`` (an async
        Mooncake lease renewal not finished), which are re-inserted and keep
        reporting work -- so the shutdown drain and held work can still
        dispatch their GET once the renewal completes or times out -- and
        ``_save_inflight`` by ``save_finished``
        (or ``abandon_save`` when the scheduler reclaims a stalled save).
        With early release, a finished request's final not-yet-emitted save is
        no longer represented by ``deferred_free_blocks``; its frozen tracker
        entry must therefore keep the engine polling until it is dispatched.

        A pre-allocation lookup belongs to a waiting request. Keep its pin,
        but do not advertise idle work until allocation or cancellation makes
        a load or cleanup dispatchable in ``build_connector_meta``.
        """
        pending_finished_save = getattr(self, "_early_release", False) and any(
            getattr(entry[0], "_offload_finished", False)
            and self._has_pending_save(entry[0])
            for entry in self._save_tracker.values()
        )
        return (
            bool(self._reqs_need_recv)
            or bool(self._save_inflight)
            or bool(getattr(self, "_save_lease_blocks", {}))
            or pending_finished_save
            or any(sid not in self._load_specs for sid in self._lookup_in_step)
        )

    def save_finished(self, req_id) -> None:
        sid = str(req_id.req_id if isinstance(req_id, SaveOperationId) else req_id)
        if isinstance(req_id, SaveOperationId):
            if not self._retire_save_in_flight(req_id):
                return
        elif isinstance(self._save_inflight.get(sid), SaveOperationId):
            # Once this lifecycle has an exact identity, a raw request ID
            # cannot complete it.  Raw IDs still clear explicitly legacy
            # entries should one be restored from older scheduler state.
            return
        else:
            self._save_inflight.pop(sid, None)
            self._save_emitted_end.pop(sid, None)
        if getattr(self, "_early_release", False):
            # Store success/failure and lease release travel on the dedicated
            # connector channel. This terminal only clears the in-flight save.
            self._finish_retired_request(sid)
            return
        if isinstance(req_id, SaveOperationId):
            self._save_stored(sid, self._save_previous_owner.get(req_id))
            self._save_previous_frontier.pop(req_id, None)
            self._save_previous_owner.pop(req_id, None)
            self._save_quiescent.discard(req_id)
        self._finish_save_statistics(req_id)
        self._release_operation_lease(req_id)
        self._finish_retired_request(sid)

    def save_finished_by_request(self, req_id) -> None:
        """Complete a save when only the plain request id is available.

        `save_finished` refuses a raw id once the lifecycle has an exact
        `SaveOperationId`, so a delayed report cannot complete a newer
        lifecycle. A vLLM-plugin scheduler cannot satisfy that: vLLM's
        `KVConnectorOutput` carries request ids as plain strings, so the exact
        identity never survives the trip back from the worker.

        Resolving the parked identity here keeps the guard meaningful instead of
        weakening `save_finished` -- and without it the entry never clears, so
        `_save_inflight` grows for the life of the process and
        `has_pending_work()` never goes quiet.
        """
        sid = str(req_id)
        active = self._save_inflight.get(sid)
        self.save_finished(active if active is not None else sid)

    def load_finished_by_request(self, req_id) -> bool:
        """`load_finished` for a caller that has only the plain request id.

        Same reason as `save_finished_by_request`.
        """
        sid = str(req_id)
        entry = self._active_load_operations.get(sid)
        return self.load_finished(entry[1] if entry is not None else sid)

    def load_failed_by_request(self, req_id) -> bool:
        """`load_failed` for a caller that has only the plain request id.

        Same reason as `save_finished_by_request`: vLLM's `KVConnectorOutput`
        carries request ids as plain strings, so the exact `LoadOperationId`
        never survives the trip back from the worker half. Routing a failure
        through `load_finished` instead would pop `_load_save_floors`, which is
        the record that the `[HBM, LMCache)` range is NOT persisted -- the
        recomputed chunks would then never be saved.
        """

        sid = str(req_id)
        entry = self._active_load_operations.get(sid)
        return self.load_failed(entry[1] if entry is not None else sid)

    def connector_completion(self, completion: ConnectorCompletion) -> bool | None:
        """Apply TP/PP-quorumed source-safe and store-terminal reports."""

        if completion.channel == DENSE_PAGE_SOURCE_SAFE_CHANNEL:
            identity = completion.operation_id
            if not isinstance(identity, SaveSourceGroupId):
                return False
            self._source_group_finished(identity)
            return None
        if completion.channel == DENSE_PAGE_SOURCE_QUIESCENT_CHANNEL:
            operation = completion.operation_id
            if not isinstance(operation, SaveOperationId) or not completion.succeeded:
                return False
            self._source_quiescent(operation)
            return None
        if completion.channel != DENSE_PAGE_STORE_CHANNEL:
            return False
        operation = completion.operation_id
        if not isinstance(operation, SaveOperationId):
            return False
        self._store_finished(operation, succeeded=completion.succeeded)
        return True

    def _source_group_finished(self, identity: SaveSourceGroupId) -> None:
        operation = identity.save_operation
        block_map = self._save_operation_blocks.get(operation)
        if block_map is None:
            return
        source_blocks: set[int] = set()
        for start, end in identity.ranges:
            start_block = start // self.virtual_block_size
            end_block = -(-end // self.virtual_block_size)
            source_blocks.update(
                block_map[index]
                for index in range(start_block, end_block)
                if index in block_map
            )
        safe = self._save_operation_safe.setdefault(operation, set())
        newly_safe = source_blocks - safe
        safe.update(newly_safe)
        if not newly_safe:
            return
        sid = str(operation.req_id)
        owner = self._save_operation_owner.get(operation)
        self._return_leased_blocks(id(owner) if owner is not None else None, newly_safe)
        all_safe = set(block_map.values()).issubset(safe)
        if all_safe and operation in self._save_previous_frontier:
            # Every rank has finished reading every source block of this save,
            # so a store failure that arrives now (or already arrived) may
            # retry without waiting for a separate quiescent report.
            self._save_quiescent.add(operation)
        if self._save_is_in_flight(operation):
            self._source_safe_waiting_for_store.setdefault(operation, set()).update(
                newly_safe
            )
        elif all_safe:
            self._save_operation_blocks.pop(operation, None)
            self._save_operation_safe.pop(operation, None)
            self._save_operation_owner.pop(operation, None)
        if all_safe and self._save_retry_blocked.get(sid) == operation:
            self._retry_or_retire_failed_save(operation)

    def _store_finished(self, operation: SaveOperationId, *, succeeded: bool) -> None:
        sid = str(operation.req_id)
        in_flight = self._save_is_in_flight(operation)
        if (
            not in_flight
            and operation not in self._save_operation_blocks
            and operation not in self._save_inflight_tokens
        ):
            return
        if in_flight:
            self._retire_save_in_flight(operation)
        self._source_safe_waiting_for_store.pop(operation, None)
        if succeeded:
            self._save_stored(sid, self._save_previous_owner.get(operation))
            self._save_previous_frontier.pop(operation, None)
            self._save_previous_owner.pop(operation, None)
            self._save_quiescent.discard(operation)
            self._finish_save_statistics(operation)
            # Store completion is also a source-safety fence for cache hits.
            self._release_operation_lease(operation)
        else:
            self._cancel_save_statistics(operation)
            if operation in self._save_quiescent:
                self._retry_or_retire_failed_save(operation)
            else:
                # A post-submit failure may still be reading the source. Do
                # not retry or release its lease without a TP-wide fence.
                self._block_retry(sid, operation)
                return
        self._finish_retired_request(sid)

    def _block_retry(self, sid: str, operation: SaveOperationId) -> None:
        """Hold ``sid``'s saves until ``operation`` is quiescent everywhere.

        Of two such failures the one starting lower is kept: its retry covers
        both, and the other's own frontier is dropped.
        """
        held = self._save_retry_blocked.get(sid)
        frontier = self._save_previous_frontier
        if held is not None and held != operation:
            if frontier.get(held, 0) <= frontier.get(operation, 0):
                frontier.pop(operation, None)
                self._save_previous_owner.pop(operation, None)
                return
            frontier.pop(held, None)
            self._save_previous_owner.pop(held, None)
        self._save_retry_blocked[sid] = operation

    def _source_quiescent(self, operation: SaveOperationId) -> None:
        sid = str(operation.req_id)
        if (
            operation not in self._save_previous_frontier
            and operation not in self._save_operation_blocks
        ):
            return
        self._save_quiescent.add(operation)
        # Every rank either completed its store or rejected it before any GPU
        # read. Its source blocks no longer need a save lease.
        self._release_operation_lease(operation)
        if self._save_retry_blocked.get(sid) == operation:
            self._retry_or_retire_failed_save(operation)
        elif operation not in self._save_previous_frontier:
            # A failure another one's retry covers (`_block_retry`).
            self._save_quiescent.discard(operation)

    def _retry_or_retire_failed_save(self, operation: SaveOperationId) -> bool:
        """Retry a failed save that every rank stopped reading, or retire it.

        Returns whether a retry was set up: False when its request has
        finished, its ID was reused, or nothing of it is tracked any more.
        """
        sid = str(operation.req_id)
        if self._save_retry_blocked.get(sid) == operation:
            self._save_retry_blocked.pop(sid, None)
        self._save_quiescent.discard(operation)
        # The failed operation is quiescent on every rank: its exact block map
        # is no longer needed, and a retry records a fresh one.
        self._release_operation_lease(operation)
        previous = self._save_previous_frontier.pop(operation, None)
        entry = self._save_tracker.get(sid)
        owner = self._save_previous_owner.pop(operation, None)
        if entry is None or previous is None:
            return False
        if owner is not None and entry[0] is not owner:
            return False  # request ID was reused
        seq = entry[0]
        self._ensure_save_retry_state()
        if getattr(seq, "_offload_finished", False):
            # Teardown may already have returned the source blocks to the pool.
            # A missing cache entry is safer than a retry against recycled KV.
            self._retire_finished_save(sid, seq)
            self._report_given_up_save(operation.req_id)
            return False
        retries = self._failed_save_retries.get(sid)
        if retries is None or retries[0] is not seq:
            retries = self._failed_save_retries[sid] = [seq, 0, False]
        if retries[2]:
            # Another save of this request in flight with this one failed
            # first and set up a retry that has not gone out yet; it goes out
            # from the lower of the two starts, so one retry covers both.
            entry[1] = min(int(entry[1]), previous)
            return True
        retries[1] += 1
        expired = self._save_retries_expired(sid, seq)
        if retries[1] > self._max_failed_save_retries or expired:
            # The store keeps failing this request: give up on its save so
            # `should_defer_free` lets its blocks and state slot go. Its
            # prefix is then missing from the tier, and a later hit on it
            # recomputes.
            self._perf_bump("failed_save_dropped")
            logger.warning(
                "LMCache offload: dropping failed dense save req=%s after %d "
                "retries%s; its prefix from token %d will not be stored",
                sid,
                retries[1] - 1,
                " (no save progress within the abandon timeout)" if expired else "",
                previous,
            )
            self._retire_finished_save(sid, seq)
            self._report_given_up_save(operation.req_id)
            return False
        entry[1] = min(int(entry[1]), previous)
        retries[2] = True
        logger.warning(
            "LMCache offload: retrying failed dense save req=%s from token %d "
            "(retry %d of %d)",
            sid,
            previous,
            retries[1],
            self._max_failed_save_retries,
        )
        return True

    #: Whether a save given up on is queued for `process_completions` to report
    #: as finished. A frontend that never calls it turns this off, or the queue
    #: would never drain (see `PluginSchedulerMixin`).
    _reports_given_up_saves = True

    def _report_given_up_save(self, req_id) -> None:
        """Queue ``req_id`` for the next `process_completions` to report."""
        if self._reports_given_up_saves:
            self._save_given_up.add(req_id)

    def _ensure_save_retry_state(self) -> None:
        """Create the failed-save retry bookkeeping, once.

        A failed save is retried, but not forever: a store that keeps failing
        (a client whose transfers all fail, a full store) would otherwise keep
        every request it touched -- its blocks, and its per-request state slot
        -- parked in `deferred_free_blocks`, each retry restarting the reclaim
        clock (`_refresh_save_reclaim_clock`). Also called on first use, for a
        scheduler built without ``__init__``.
        """
        if hasattr(self, "_failed_save_retries"):
            return
        # sid -> [seq, retries set up since its last stored save, whether the
        # last one set up has yet to go out]. With overlapping saves several
        # of a request's saves can fail before its retry goes out; that one
        # retry covers them all and counts once.
        self._failed_save_retries: dict[str, list] = {}
        # sid -> [seq, highest frontier dispatched, when its save last made
        # progress: a new range dispatched or a save stored]. A retry of the
        # same range is not progress (`_save_retries_expired`).
        self._save_progress: dict[str, list] = {}
        self._max_failed_save_retries = envs.OFFLOAD_MAX_FAILED_SAVE_RETRIES
        # Raw request IDs whose save was given up on while handling a
        # completion that is not itself a store terminal: reported as
        # finished saves by the next `process_completions`, so the engine
        # re-checks their deferred free.
        self._save_given_up: set = set()

    def _note_save_dispatch(self, sid: str, seq, frontier: int) -> None:
        """Record a dispatched save; a range past every earlier one is progress.

        A retry set up for ``seq`` goes out with its next dispatch: one from
        below the newest save in flight waits until none is in flight
        (`_may_overlap_save`), so no other save of it goes out first.
        """
        self._ensure_save_retry_state()
        retries = self._failed_save_retries.get(sid)
        if retries is not None and retries[0] is seq:
            retries[2] = False
        progress = self._save_progress.get(sid)
        if progress is None or progress[0] is not seq:
            self._save_progress[sid] = [seq, int(frontier), time.monotonic()]
        elif frontier > progress[1]:
            progress[1] = int(frontier)
            progress[2] = time.monotonic()

    def _save_stored(self, sid: str, seq) -> None:
        """A save of ``seq`` was stored: its retry budget starts over."""
        self._ensure_save_retry_state()
        retries = self._failed_save_retries.get(sid)
        if retries is not None and retries[0] is seq:
            self._failed_save_retries.pop(sid, None)
        progress = self._save_progress.get(sid)
        if progress is not None and progress[0] is seq:
            progress[2] = time.monotonic()

    def _save_retries_expired(self, sid: str, seq) -> bool:
        """Whether ``seq``'s save has made no progress for the abandon timeout.

        The reclaim clock cannot bound retries: every dispatch, a retry of the
        same range too, restarts it (`_refresh_save_reclaim_clock`), and must,
        since the workers count a save's source read deadline from its
        dispatch. This is the clock retries cannot restart; the DSV4 scheduler
        keeps the same one (its `_save_retries_expired`).
        """
        self._ensure_save_retry_state()
        progress = self._save_progress.get(sid)
        if progress is None or progress[0] is not seq:
            return False
        timeout = float(self.save_abandon_timeout_s())
        return timeout > 0 and time.monotonic() - progress[2] >= timeout

    def _forget_save_retries(self, sid: str, seq) -> None:
        """Drop ``seq``'s retry bookkeeping once its save is no longer tracked."""
        self._ensure_save_retry_state()
        for table in (self._failed_save_retries, self._save_progress):
            record = table.get(sid)
            if record is not None and record[0] is seq:
                table.pop(sid, None)

    def process_completions(self, output):
        """Also report requests whose save was given up on as finished saves.

        A failed save that every rank stops reading may be retired or dropped
        on a source-safe or quiescent report, which is not a store terminal;
        reporting the request here makes the engine re-check its deferred free
        rather than wait for the stalled-save reclaim.
        """
        output = super().process_completions(output)
        self._ensure_save_retry_state()
        if self._save_given_up:
            output.finished_saving = set(output.finished_saving) | self._save_given_up
            self._save_given_up = set()
        return output

    def _release_operation_lease(self, operation) -> None:
        if not isinstance(operation, SaveOperationId):
            return
        block_map = self._save_operation_blocks.pop(operation, {})
        self._save_operation_safe.pop(operation, None)
        owner = self._save_operation_owner.pop(operation, None)
        self._return_leased_blocks(
            id(owner) if owner is not None else None, block_map.values()
        )

    def _finish_retired_request(self, sid: str) -> None:
        if sid in self._save_retry_blocked:
            return
        entry = self._save_tracker.get(sid)
        if entry is None:
            return
        seq = entry[0]
        if getattr(seq, "_offload_finished", False) and not self._has_pending_save(seq):
            self._save_tracker.pop(sid, None)
            self._forget_save_retries(sid, seq)

    def blocks_waiting_for_store(self) -> int:
        return sum(
            len(blocks) for blocks in self._source_safe_waiting_for_store.values()
        )

    def abandon_save(self, req_id) -> None:
        """Drop a save reclaimed after the backend failed to report it: every
        save of the request in flight, which the engine reclaims together."""
        sid = str(req_id.req_id if isinstance(req_id, SaveOperationId) else req_id)
        self._save_tracker.pop(sid, None)
        self._ensure_save_retry_state()
        self._failed_save_retries.pop(sid, None)
        self._save_progress.pop(sid, None)
        lease_key = None
        for operation in self._drop_saves_in_flight(sid):
            self._cancel_save_statistics(operation)
            owner = self._save_operation_owner.pop(operation, None)
            if owner is not None:
                lease_key = id(owner)
            if isinstance(operation, SaveOperationId):
                self._save_operation_blocks.pop(operation, None)
                self._save_operation_safe.pop(operation, None)
                self._source_safe_waiting_for_store.pop(operation, None)
                self._save_previous_frontier.pop(operation, None)
                self._save_previous_owner.pop(operation, None)
                self._save_quiescent.discard(operation)
                if self._save_retry_blocked.get(sid) == operation:
                    self._save_retry_blocked.pop(sid, None)
        self._save_lease_at.pop(lease_key, None)
        blocks = self._save_lease_blocks.pop(lease_key, None)
        self._save_lease_owner.pop(lease_key, None)
        if blocks:
            self._pending_source_safe_releases.append(frozenset(blocks))
            self.total_abnormal_lease_reclaims += len(blocks)

    def load_failed(self, req_id) -> bool:
        sid = str(req_id.req_id if isinstance(req_id, LoadOperationId) else req_id)
        active = self._active_load_operations.get(sid)
        if isinstance(req_id, LoadOperationId):
            if active is None or active[1] != req_id:
                return False
            self._active_load_operations.pop(sid, None)
        elif active is not None:
            # Once this lifecycle has an exact generation, a legacy raw request
            # ID cannot complete it (including after request-ID reuse).
            return False
        self._finish_load_statistics(req_id, succeeded=False)
        # The LMCache hit was not actually loaded.
        self._reopen_saves(sid)
        self._record_failed_load_attempt(sid)
        # Drop the hit too. `_repeat_load_suppressed` already answers for this
        # request, but the memo must not outlive the load spec it would imply
        # if that guard is ever moved or short-circuited.
        self._forget_tier_hit(sid)
        self._clear_pending_load(sid)
        return True

    def load_finished(self, req_id) -> bool:
        sid = str(req_id.req_id if isinstance(req_id, LoadOperationId) else req_id)
        active = self._active_load_operations.get(sid)
        if isinstance(req_id, LoadOperationId):
            if active is None or active[1] != req_id:
                return False
            self._active_load_operations.pop(sid, None)
        elif active is not None:
            return False
        self._finish_load_statistics(req_id, succeeded=True)
        self._load_save_floors.pop(sid, None)
        return True

    def cancel_pending_load(self, seq) -> None:
        sid = str(seq.id)
        if self._load_lifecycles.get(sid) is not seq:
            return
        # The remembered hit is left alone: a cancel says this connector is not
        # the one loading the request right now, not that the tier stopped
        # holding the prefix, so re-answering from it is honest. The tier is
        # asked again before anything is transferred (`_ensure_lookup_pin`).
        self._clear_pending_load(sid)
        active = self._active_load_operations.get(sid)
        if active is not None and active[0] is seq:
            self._active_load_operations.pop(sid, None)
            operation = active[1]
            self._cancel_load_statistics(operation)
            if getattr(seq, "_load_operation", None) == operation:
                delattr(seq, "_load_operation")

    def _drop_finished_save_state(self, sid: str, seq) -> None:
        """Forget a finished request's save bookkeeping.

        Keyed on the *blocks*, not the request: the tracker entry holds the
        `Sequence` and is what `build_connector_meta`'s save loop iterates, so
        it may only be dropped once nothing can still read that block table.
        Both terminals route here -- `request_finished` when the free was not
        deferred at all, `source_blocks_released` when it was.
        """
        entry = self._save_tracker.get(sid)
        if entry is not None and entry[0] is seq:
            self._save_tracker.pop(sid, None)
        self._forget_save_retries(sid, seq)
        blocked = self._save_retry_blocked.get(sid)
        if (
            blocked is not None
            and self._save_previous_owner.get(blocked) is seq
            and sid not in self._save_tracker
        ):
            # The request's blocks are gone (never deferred, or released back
            # to the pool), so a parked failed save has nothing left to retry
            # or reclaim.
            self._save_retry_blocked.pop(sid, None)
            self._save_previous_frontier.pop(blocked, None)
            self._save_previous_owner.pop(blocked, None)
            self._save_quiescent.discard(blocked)
            self._save_operation_blocks.pop(blocked, None)
            self._save_operation_safe.pop(blocked, None)
            self._save_operation_owner.pop(blocked, None)
            self._source_safe_waiting_for_store.pop(blocked, None)

    def request_finished(self, seq) -> None:
        sid = str(seq.id)
        if self._load_lifecycles.get(sid) is seq:
            self._clear_pending_load(sid)
            active = self._active_load_operations.get(sid)
            if active is not None and active[0] is seq:
                self._active_load_operations.pop(sid, None)
                self._cancel_load_statistics(active[1])
            self._load_lifecycles.pop(sid, None)
        elif self._load_lifecycles.get(sid) is None:
            # Arrival offers have not matched and acquired a load lifecycle.
            # A terminal request still cancels queued RPCs and drops capacity;
            # live HBM-detached requests retain the separate discard path.
            self._release_lookup(sid)
        self._release_failed_load_attempt(sid, seq)
        self._forget_tier_hit(sid)
        self._lookup_defer_since.pop(sid, None)
        discard = getattr(self._lookup_client, "discard", None)
        if discard is not None:
            try:
                discard(sid)
            except Exception:
                # Its read locks are then released only by the server's
                # session cleanup or read TTL.
                logger.warning(
                    "LMCache offload: async lookup discard failed for %s",
                    sid,
                    exc_info=True,
                )
        entry = self._save_tracker.get(sid)
        if entry is not None and entry[0] is seq:
            if self._early_release:
                # Freeze the final computed frontier before BlockManager
                # clears it during partial deallocation. Keep the tracker when
                # a final chunk still needs emission; a later metadata build
                # reacquires the prefix through the bound BlockManager, or
                # (unbound) reads the block table `protected_block_ids` froze.
                seq._offload_finished_cached_tokens = min(
                    int(getattr(seq, "num_cached_tokens", 0)),
                    int(seq.num_prompt_tokens),
                )
            if not self.should_defer_free(seq):
                self._drop_finished_save_state(sid, seq)
        else:
            # Never tracked, or its save already retired: nothing to retry.
            self._forget_save_retries(sid, seq)
        if hasattr(seq, "_load_operation"):
            delattr(seq, "_load_operation")

    def source_blocks_released(self, seq) -> None:
        """Terminal for the deferred path: the blocks are back in the pool.

        `request_finished` ran while `should_defer_free` was still True, so it
        left the tracker in place. Nothing else pops it on a save that
        *completes* normally (`save_finished` clears only `_save_inflight`;
        `abandon_save` and `release_stalled_save` cover the failure exits), so
        without this the entry -- and the `Sequence` it pins -- lives forever,
        and the save loop keeps visiting a freed, reusable block table.
        """
        self._drop_finished_save_state(str(seq.id), seq)


__all__ = [
    "DENSE_PAGE_SOURCE_QUIESCENT_CHANNEL",
    "DENSE_PAGE_SOURCE_SAFE_CHANNEL",
    "DENSE_PAGE_STORE_CHANNEL",
    "ChunkedOffloadSchedulerBase",
]
