# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Scheduler-side LMCache MP connector for generic PAGE offload."""

from __future__ import annotations

import functools
import logging
import threading
import time
from typing import Any

from atom.kv_transfer.disaggregation.types import (
    KVConnectorOutput,
    LoadOperationId,
    req_id_of,
)
from atom.kv_transfer.offload import config as offcfg
from atom.kv_transfer.offload._offload_common import (
    tier_lookup_kwargs,
    validated_kv_role,
)
from atom.kv_transfer.offload.chunked_scheduler import (
    ChunkedOffloadSchedulerBase,
)
from atom.kv_transfer.offload.mp.chunk_hashes import (
    HashedPrompt,
    chunk_hashes_enabled,
    hashed_prompt,
)
from atom.kv_transfer.offload.mp.deployment import (
    _extra_config,
    _make_scheduler_adapter,
    _mp_session_id,
    _validate_mp_config,
)
from atom.kv_transfer.offload.mp.lookup import (
    _DEFAULT_READ_TTL_S,
    PromptTokens,
    _MPLookupClient,
)
from atom.kv_transfer.offload.mp.lookup_driver import _LockedAdapter
from atom.kv_transfer.offload.mp.metadata import MPOffloadMetadata, MPReqMeta
from atom.kv_transfer.offload.mp.token_shipping import ShippedTokens, TokenShipper
from atom.kv_transfer.offload.mp.transfer import (
    _SCHEDULER_DEADLINE_MARGIN_S,
    LMCacheTransferUnprovable,
    _enforce_transfer_deadline,
    _transfer_deadline_s,
)
from atom.model_engine.capabilities import dp_lockstep
from atom.model_engine.sequence import SequenceStatus
from atom.utils import envs

logger = logging.getLogger("atom")


class LMCacheMPConnectorScheduler(ChunkedOffloadSchedulerBase):
    """Scheduler-side LMCache MP connector for generic PAGE offload."""

    _supports_early_block_release = True
    _request_meta_type = MPReqMeta
    _step_meta_type = MPOffloadMetadata
    # Whether a save may cover KV the current step computes (see
    # `note_scheduled_tokens`). A subclass whose save reads more than the
    # PAGE blocks that forward writes turns it off.
    _supports_same_step_save = True
    # OFFLOAD_MP_DEFER_DECODE_SAVE needs ATOM's own `Sequence` (its status and
    # leave reason); decided once in `__init__`, off for stand-ins without it.
    _supports_defer_decode_save = True
    _hold_decode_saves = False
    # ATOM's own scheduler can do without an answer, so the client never waits.
    _queues_unanswered = True

    def __init__(
        self, config: Any, *, checkpoint_spec: Any = None, images: bool = True
    ) -> None:
        _validate_mp_config(config)
        # Incremental token shipping (`token_shipping.py`).
        self._token_shipper = TokenShipper()
        kvc = getattr(config, "kv_transfer_config", {}) or {}
        validated_kv_role(kvc)
        offcfg._strict_integer(
            "LMCache MP block size",
            config.kv_cache_block_size,
            minimum=1,
        )
        adapter = _make_scheduler_adapter(
            config, checkpoint_spec=checkpoint_spec, images=images
        )
        raw_adapter = adapter
        lock = None
        driver_window = None
        if envs.OFFLOAD_MP_LOOKUP_THREAD:
            # The driver thread and this one both call the adapter.
            lock = threading.RLock()
            adapter = _LockedAdapter(adapter, lock)
            driver_window = envs.OFFLOAD_MP_LOOKUP_WINDOW
        try:
            extra = _extra_config(config)
            self._use_chunk_hashes = chunk_hashes_enabled(extra, raw_adapter)
            timeout = float(extra.get("lmcache.mp.lookup_timeout", 30.0))
            poll_interval = float(extra.get("lmcache.mp.lookup_poll_interval", 0.01))
            read_ttl_s = float(
                extra.get("lmcache.mp.read_ttl_seconds", _DEFAULT_READ_TTL_S)
            )
            # DP ranks step together: one that waits for the server on this
            # thread stops them all, for as long as the server is silent. Its
            # request waits in the queue instead, up to the lookup's timeout,
            # and runs without the tier if no answer came.
            never_wait = (
                self._queues_unanswered
                and dp_lockstep(config)
                and envs.OFFLOAD_ASYNC_LOOKUP_DEPTH > 0
            )
            lookup_client = _MPLookupClient(
                adapter,
                config=config,
                never_wait=never_wait,
                timeout=timeout,
                poll_interval=poll_interval,
                lock=lock,
                driver_window=driver_window,
                read_ttl_s=read_ttl_s,
            )
            if never_wait and lookup_client.supports_async():
                self.sends_lookup_at_admission = True
                self._min_lookup_defer_s = timeout
            self._mp_adapter = adapter
            self._scheduler_deadline_s = (
                _transfer_deadline_s(config) + _SCHEDULER_DEADLINE_MARGIN_S
            )
            self._transfer_seen_at: dict[Any, float] = {}
            super().__init__(
                config,
                chunk_size=int(adapter.lmcache_tokens_per_chunk),
                lookup_client=lookup_client,
            )
        except Exception:
            close = getattr(locals().get("lookup_client"), "close", None)
            if callable(close):
                close()
            shutdown = getattr(adapter, "shutdown", None)
            if callable(shutdown):
                shutdown()
            raise
        # Under PP the frontier already advances at dispatch, and a stage's
        # forward is not the one the save fence follows; keep the next-step
        # emission there.
        self._same_step_save = bool(
            envs.OFFLOAD_MP_SAVE_SAME_STEP
            and self._supports_same_step_save
            and int(getattr(config, "pipeline_parallel_size", 1) or 1) == 1
        )
        # sid -> prompt tokens computed once this step's forward runs; set by
        # `note_scheduled_tokens`, consumed by the next `build_connector_meta`.
        self._step_compute_end: dict[str, int] = {}
        # sids whose save frontier this step's forward extended.
        self._step_extended: set[str] = set()
        self._hold_decode_saves = bool(
            envs.OFFLOAD_MP_DEFER_DECODE_SAVE and self._supports_defer_decode_save
        )
        if envs.OFFLOAD_MP_DEFER_DECODE_SAVE and not self._hold_decode_saves:
            logger.info(
                "LMCache MP: OFFLOAD_MP_DEFER_DECODE_SAVE is off for %s (its "
                "requests are not ATOM sequences)",
                type(self).__name__,
            )
        if envs.OFFLOAD_MP_SAVE_SAME_STEP and not self._same_step_save:
            logger.info(
                "LMCache MP same-step saves are off for %s (pipeline parallel "
                "or a layout that does not support them)",
                type(self).__name__,
            )

    # -- lookups offered on arrival -----------------------------------------

    def offer_lookups(self, seqs: Any) -> None:
        """Start tier lookups for newly arrived requests (input IO thread).

        A no-op unless the lookup driver runs. Prefetch and admission are
        unchanged: whichever sends a request's lookup first, the others find
        it in flight.
        """
        client = self._lookup_client
        if not self._do_load or not getattr(client, "driving", False):
            return
        for seq in seqs:
            if not self._lookup_wanted(seq):
                continue
            client.offer(
                str(seq.id),
                functools.partial(self._offered_tokens, seq),
                **tier_lookup_kwargs(seq),
            )

    def _offered_tokens(self, seq: Any) -> PromptTokens | None:
        """The prompt to look up, or None once `seq` stopped waiting for one.

        Runs on the driver thread; reads only the request's own fields.
        """
        if getattr(seq, "status", None) != SequenceStatus.WAITING:
            return None
        return self._lookup_token_ids(seq)

    # -- turning lookups off ---------------------------------------------------

    _lookups_enabled = True

    def set_offload_lookups(self, enabled: bool) -> bool:
        """Start tier lookups for new requests or not; True if applied.

        Off once what a read-only tier holds is back in HBM (a replayed warmup).
        An answer already held still loads, and a load planned before the
        switch re-takes its pin with one synchronous lookup when dispatched, or
        is dropped where this thread never asks (`sends_lookup_at_admission`).
        A lookup no request has consumed, answered or not, is released, so
        that request prefills its prompt.
        Refused while this scheduler saves: without a lookup its saves would
        store every prompt from token 0 again.
        """
        if not enabled and self._do_save:
            return False
        self._lookups_enabled = bool(enabled)
        if enabled:
            for name in ("_lookup_wanted", "lookup_pending", "lookup_would_defer"):
                self.__dict__.pop(name, None)
        else:
            # On the instance: a scheduler that is never switched off keeps
            # the class methods and pays nothing for the switch.
            cls = type(self)
            self._lookup_wanted = lambda seq: False
            self.lookup_pending = lambda seq: (
                not self._lookups_off_for(seq) and cls.lookup_pending(self, seq)
            )
            self.lookup_would_defer = lambda seq: (
                not self._lookups_off_for(seq) and cls.lookup_would_defer(self, seq)
            )
        self._lookup_client.set_enabled(enabled)
        return True

    def _lookups_off_for(self, seq: Any) -> bool:
        """Lookups are off and `seq` holds no answer from before: it cannot load."""
        if self._lookups_enabled:
            return False
        held = self._lookup_results.get(str(seq.id))
        return held is None or held[0] is not seq

    # -- same-step saves -------------------------------------------------------

    def note_scheduled_tokens(
        self, scheduled_seqs: Any, num_scheduled_tokens: Any
    ) -> None:
        """Let this step's saves cover the KV this step's forward computes.

        Called right before `build_connector_meta` with the batch's sequences
        and their scheduled token counts, in the same order. A save that then
        reaches past what earlier forwards computed is marked `after_forward`:
        the worker records its fence after this step's forward is enqueued, so
        the server reads those blocks only once the forward wrote them.
        """
        if not getattr(self, "_same_step_save", False) or not self._do_save:
            return
        seqs = list(scheduled_seqs.values())
        counts = list(num_scheduled_tokens)
        if len(seqs) != len(counts):
            logger.warning(
                "LMCache MP: %d scheduled sequences but %d token counts; this "
                "step's saves wait for the next step",
                len(seqs),
                len(counts),
            )
            return
        self._step_compute_end = {
            str(seq.id): int(seq.num_cached_tokens) + int(count)
            for seq, count in zip(seqs, counts)
        }

    def _save_computed_tokens(self, seq: Any) -> int:
        computed = super()._save_computed_tokens(seq)
        end = self.__dict__.get("_step_compute_end", {}).get(str(seq.id))
        if end is None:
            return computed
        reach = min(end, int(seq.num_prompt_tokens))
        if self._chunk_floor(reach) <= self._chunk_floor(computed):
            return computed
        self.__dict__.setdefault("_step_extended", set()).add(str(seq.id))
        return reach

    def _defer_decode_save(self, seq: Any) -> bool:
        """OFFLOAD_MP_DEFER_DECODE_SAVE: a decoding request's save waits for
        the request to finish. The server's copy then runs between requests
        instead of under the first decode steps. Until then the request keeps
        its blocks but not a pin on its checkpoint, and the held save does not
        keep it from being preempted (`should_defer_free`)."""
        if not self._holds(seq, SequenceStatus.RUNNING):
            return False
        self._perf_bump("save_deferred_steps")
        return True

    def _holds(self, seq: Any, status: Any) -> bool:
        """Whether the save loop holds back `seq`'s save while it is in `status`."""
        return (
            self._hold_decode_saves
            and seq.status == status
            # Held only once earlier forwards computed the prompt: a same-step
            # save of the last chunk that goes out in its own step is not.
            and super()._save_computed_tokens(seq) >= int(seq.num_prompt_tokens)
        )

    def _owes_only_a_held_save(self, seq: Any, status: Any) -> bool:
        """Whether `seq` (in `status`) owes nothing but its held save: it has
        not finished, loads nothing, and no save of it is emitted and not yet
        source-safe."""
        return (
            self._holds(seq, status)
            and not seq.leave_reason
            and not self._has_active_load(seq)
            and not any(owner is seq for owner in self._save_operation_owner.values())
        )

    def should_defer_free(self, seq: Any) -> bool:
        # A held save reads nothing yet, so it never pins its running request:
        # the scheduler may preempt it, and the save goes with the blocks
        # (`release_stalled_save`); the recompute saves the prompt again.
        if self._owes_only_a_held_save(seq, SequenceStatus.RUNNING):
            return False
        return super().should_defer_free(seq)

    def release_stalled_save(self, seq: Any) -> None:
        super().release_stalled_save(seq)
        if not self._hold_decode_saves:
            return
        # `preempt` marks the request WAITING, then frees its blocks: drop the
        # held save before the save loop could read them.
        sid = str(seq.id)
        entry = self._save_tracker.get(sid)
        if (
            entry is not None
            and entry[0] is seq
            and self._owes_only_a_held_save(seq, SequenceStatus.WAITING)
        ):
            del self._save_tracker[sid]
            self._forget_save_retries(sid, seq)

    def get_num_new_matched_tokens(self, seq: Any) -> tuple[int, bool]:
        sid = str(seq.id)
        if not self._lookups_enabled and self._lookups_off_for(seq):
            # As with loads off (`_do_load`): no lookup, and a plan made from a
            # remembered hit before the switch must not load after allocation.
            if sid in self._load_specs:
                self._clear_pending_load(sid)
            return 0, False
        matched = super().get_num_new_matched_tokens(seq)
        num_prompt = int(seq.num_prompt_tokens)
        # The base's remembered hit, not `hit_tokens`: a step answered from the
        # memo runs no lookup, so there is no client-side state to read back.
        hit = self._last_tier_hit(seq, sid)
        if hit != num_prompt or num_prompt % self.chunk_size:
            return matched

        load_spec = self._load_specs.get(sid)
        if load_spec is None:
            return matched
        if self.virtual_block_size == 1:
            # Allocating prompt-1 one-token blocks cannot provide a destination
            # for the complete final LMCache chunk. Recompute instead.
            self._clear_pending_load(sid)
            return 0, False

        load_spec.transfer_end_tokens = num_prompt
        self._hit_save_floors[sid] = num_prompt
        return matched

    def _new_load_operation(self, seq: Any) -> LoadOperationId:
        operation = super()._new_load_operation(seq)
        # The worker restores PAGE KV straight into allocated blocks, which
        # never pass through `hash_blocks()`. Naming where the load starts lets
        # `Scheduler._mark_offload_load_ready` publish the loaded prefix once
        # the load succeeds; without it the suffix prefill finds its parent
        # block unhashed and cannot register its own blocks either.
        # `build_connector_meta` dispatches only chunk-aligned loads from the
        # post-allocate HBM frontier, so this is always a hash-block boundary.
        seq.offload_load_start_tokens = int(seq.num_cached_tokens)
        return operation

    def _lookup_token_ids(self, seq: Any) -> PromptTokens:
        end = self._lookup_len(seq)
        if getattr(self, "_use_chunk_hashes", False):
            return hashed_prompt(seq, self.chunk_size, end)
        # The slice is already a copy. An `array` stays one: LMCache packs it into
        # its key without an int object per token.
        return seq.token_ids[:end]

    def _transfer_tokens(self, seq: Any, end: int) -> ShippedTokens | HashedPrompt:
        if getattr(self, "_use_chunk_hashes", False):
            return hashed_prompt(seq, self.chunk_size, end)
        return self._token_shipper.ship(seq, end)

    def build_connector_meta(self) -> MPOffloadMetadata:
        try:
            metadata = super().build_connector_meta()
        finally:
            # Only the build right after `note_scheduled_tokens` may use them:
            # an idle-path build has no forward behind it.
            self._step_compute_end = {}
            extended = self.__dict__.get("_step_extended", set())
            self._step_extended = set()
        for req in metadata.requests:
            if req.save_spec is not None and str(req.req_id) in extended:
                req.after_forward = True
                self._perf_bump("save_same_step")
            if req.load_spec is not None:
                end = req.load_spec.transfer_end_tokens
                if end is None:
                    end = req.load_spec.lmcache_cached_tokens
                self._lookup_client.prepare_retrieve(
                    str(req.req_id),
                    int(req.load_spec.hbm_cached_tokens),
                    int(end),
                )
        # Also catches retirements that bypass _finish_retired_request, such as
        # a late save with nothing left to store. The shared builder above has
        # already advanced the lookups this step.
        self._end_finished_sessions(reconcile=False)
        stats = getattr(self._lookup_client, "driver_stats", None)
        if stats:
            for key, value in stats.items():
                self._perf_counters_set(f"lookup_driver_{key}", value)
        # Last: `_end_finished_sessions` above queues this step's drops.
        metadata.token_drops = self._token_shipper.take_drops()
        return metadata

    def _perf_counters_set(self, key: str, value: int) -> None:
        current = self.__dict__.get("_perf_counters", {}).get(key, 0)
        if value != current:
            self._perf_bump(key, int(value) - int(current))

    def load_finished(self, req_id: Any) -> bool:
        finished = super().load_finished(req_id)
        if finished:
            sid = req_id_of(req_id)
            try:
                self._lookup_client.complete_retrieve(
                    sid,
                    succeeded=True,
                )
            except Exception:
                logger.warning(
                    "LMCache MP successful-load cleanup failed for request %s",
                    sid,
                    exc_info=True,
                )
        return finished

    def load_failed(self, req_id: Any) -> bool:
        sid = req_id_of(req_id)
        active = self._active_load_operations.get(sid)
        # Only a submitted retrieve hands its lookup's read locks to the
        # transfer. A promise withdrawn before dispatch (a raw request id) did
        # not: the base's cleanup reaches `clear_lookup_status`, which frees
        # them, as long as nothing popped the lookup first.
        is_current = (
            isinstance(req_id, LoadOperationId)
            and active is not None
            and active[1] == req_id
        )
        if is_current:
            try:
                self._lookup_client.complete_retrieve(
                    sid,
                    succeeded=False,
                )
            except Exception:
                logger.warning(
                    "LMCache MP failed-load cleanup failed for request %s",
                    sid,
                    exc_info=True,
                )
        return super().load_failed(req_id)

    def waits_for_transfer_report(self, seq: Any) -> bool:
        """MP releases memory only on a report; see `_enforce_transfer_deadlines`.

        The engine's clock-based reclaim cannot prove the MP server stopped
        reading or writing, so it leaves MP requests alone instead of logging
        them as abandoned or wedged; a report that never comes stops the engine.
        """
        del seq
        return True

    def abandon_save(self, req_id: Any) -> None:
        # Reached only through a composite connector, which still abandons its
        # other legs: an MP save keeps its lease until a terminal report.
        logger.debug(
            "LMCache MP keeps the source of request %s leased until its save "
            "reports (deadline %.0fs)",
            req_id,
            self._scheduler_deadline_s,
        )

    def reclaim_stale_leases(self, timeout_s: float) -> list[frozenset]:
        del timeout_s  # See abandon_save: no release without a report.
        return []

    def _live_transfers(self) -> set[Any]:
        """Dispatched operations still waiting for a terminal worker report."""
        live: set[Any] = set(self._save_inflight.values())
        live.update(self._save_operation_owner)
        live.update(operation for _, operation in self._active_load_operations.values())
        return live

    def _enforce_transfer_deadlines(self) -> None:
        """Fail-stop when a dispatched transfer never reports.

        The worker bounds what it submitted; this catches what it cannot see,
        such as a lost completion or a TP rank that never reports.
        """
        live = self._live_transfers()
        seen = self._transfer_seen_at
        for operation in [op for op in seen if op not in live]:
            del seen[operation]
        now = time.monotonic()
        for operation in live:
            _enforce_transfer_deadline(
                operation, seen.setdefault(operation, now), self._scheduler_deadline_s
            )

    def process_completions(self, output: KVConnectorOutput) -> KVConnectorOutput:
        output = super().process_completions(output)
        self._enforce_transfer_deadlines()
        return output

    def request_finished(self, seq: Any) -> None:
        super().request_finished(seq)
        self._pending_session_ends()[str(seq.id)] = seq
        self._end_finished_sessions()

    def _finish_retired_request(self, sid: str) -> None:
        super()._finish_retired_request(sid)
        self._end_finished_sessions()

    def has_pending_work(self) -> bool:
        """Also report pending session ends, queued token drops and unreleased
        discarded lookups.

        A detached lookup can outlive its request. If no other request is
        running, nothing else steps the connector, so without this the lookup
        is never pumped and its session never ends. Both are bounded: a
        discarded lookup is given up after `_ORPHAN_TIMEOUT_S`, and a session
        waits only for its saves and its lookup.
        """
        orphans = getattr(self._lookup_client, "has_orphans", None)
        return (
            super().has_pending_work()
            or bool(self._pending_session_ends())
            or self._token_shipper.has_drops()
            or bool(callable(orphans) and orphans())
        )

    def _pending_session_ends(self) -> dict[str, Any]:
        """Finished requests whose MP session must outlive their last save.

        A late save is emitted, and submitted under the request's session,
        after request_finished, so the session ends only once none can follow.
        """
        return self.__dict__.setdefault("_sessions_to_end", {})

    def _end_finished_sessions(self, *, reconcile: bool = True) -> None:
        """End each finished request's session once no save or lookup remains.

        A detached lookup (`detach_lookup`) can outlive its request. If
        `end_session` ran first, the later `free_lookup_locks` would find no
        prefetch record in a recreated session and release only the
        full-attention groups; the state groups' read locks would pin their
        L1 objects until the read TTL. So the session ends only after its
        lookup has answered and released its locks.
        """
        # Pumped on every pass: a detached lookup must be released even while
        # its request is still transferring and the waiting queue, which
        # drives `prefetch_lookups`, is empty.
        # Terminal-only calls still need the shared reconciliation to free
        # detached lookup locks; the metadata build has already done it.
        if reconcile:
            self._reconcile_lookups_each_step()
        client = self._lookup_client
        pending = self._pending_session_ends()

        for sid, seq in list(pending.items()):
            entry = self._save_tracker.get(sid)
            if (entry is not None and entry[0] is seq) or sid in self._save_inflight:
                continue
            if client is not None and client.is_pending(sid):
                continue
            del pending[sid]
            # No save can follow now: the workers' copy of its tokens goes.
            self._token_shipper.drop(seq.id, seq)
            try:
                self._mp_adapter.end_session(_mp_session_id(self._config, seq.id))
            except Exception:
                logger.warning(
                    "LMCache MP end_session failed for request %s",
                    seq.id,
                    exc_info=True,
                )


__all__ = ["LMCacheMPConnectorScheduler", "LMCacheTransferUnprovable"]
