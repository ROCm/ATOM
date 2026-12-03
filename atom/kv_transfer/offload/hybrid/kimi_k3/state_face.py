# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The KDA state tier's two halves, apart from the store that holds the bytes.

`K3StateTierWorkerMixin` is the worker half: it turns a step's metadata into
state touches, joint parks, state loads and state stores on a
`StateOffloadTier`, and turns the tier's reports into completions. What builds
the tier's codec (which store the images live in) is the host class's
(`_make_state_codec`), and so is the window a lost report is waited for
(`_state_abandon_window_s`).

`K3StateTierSchedulerMixin` is the scheduler half: the `StateOffloadFace` the
engine drives (queues the next metadata carries, the completion channels, the
joint-boundary clamp of the KV leg).

The LMCache ``kimi_k3`` layout (`hybrid/kimi_k3/connector.py`) and the UMBP
offload (`umbp_store`) both mix these in.
"""

from __future__ import annotations

import logging
import time

from atom.kv_transfer.disaggregation.types import (
    ConnectorCompletion,
    StateStoreOperationId,
    StateTouchId,
    raw_req_id,
)
from atom.kv_transfer.offload import config as offcfg
from atom.kv_transfer.offload._offload_common import (
    StateOffloadFace,
    offload_save_abandon_timeout_s,
    pp_aware_rank_and_world,
    record_save_fence,
)
from atom.kv_transfer.offload.hybrid.kimi_k3.state_object import TouchResult
from atom.kv_transfer.offload.hybrid.kimi_k3.state_tier import (
    StateOffloadTier,
    _JointPark,
)
from atom.kv_transfer.offload.metadata import LMCacheOffloadMetadata
from atom.model_engine.state_offload import state_tier_spans_pipeline

logger = logging.getLogger("atom")

#: Completion channels the state tier owns. The generic aggregator transports
#: them opaquely and takes a failure-dominant TP quorum, which is what makes a
#: partial store resolve instead of pinning a key forever.
STATE_INDEX_CHANNEL = "k3_state_index"

#: The other half of a store's completion: the GPU has stopped reading the
#: checkpoint's PAGE units. Separate from the index channel because the units
#: are the KV pool's and are free as soon as the D2H drains, while whether the
#: CPU put succeeded is decided afterwards and cannot touch them.
STATE_SOURCE_CHANNEL = "k3_state_source"

#: The per-request state-load verdict, one completion per released joint/state
#: load (finding #6). `succeeded=True` means the state H2D landed and the index
#: must keep the hash even when the pair failed (a dropped KV chunk):
#: `abandon_load`, not `fail_load`. `succeeded=False` means the state leg itself
#: missed and the hash must be forgotten. Emitted for successful loads too so
#: the aggregator reaches quorum on the same step the KV load report does,
#: rather than leaving a partially-reported key pending forever.
STATE_LOAD_DISPOSITION_CHANNEL = "k3_state_load_disposition"

#: One verdict per `StateTouchId`: `succeeded` is whether the image is still
#: resident. Failure-dominant across TP: one missing shard and a load misses.
STATE_TOUCH_CHANNEL = "k3_state_touch"

#: Same id: `succeeded=False` when the image was present but not refreshed
#: (outside LocalCPU's hot cache).
STATE_TOUCH_REFRESH_CHANNEL = "k3_state_touch_refresh"


class K3StateTierWorkerMixin:
    """Worker side of the KDA state tier, over the host class's KV worker.

    Mixed in ahead of an offload worker (`OffloadWorkerMixin` underneath), so
    its `start_load_kv`, `get_finished` and `close` wrap the KV worker's. The
    host class supplies the codec (`_make_state_codec`) and, if it is not
    LMCache's, the abandon window (`_state_abandon_window_s`). Inert while
    `_state_tier` is None and no metadata names state work.
    """

    #: How log lines name the tier.
    _state_tier_log = "kimi_k3 offload"

    def __init__(self, config, *args, **kwargs) -> None:
        super().__init__(config, *args, **kwargs)
        self._init_state_tier_worker()

    def _init_state_tier_worker(self) -> None:
        self._state_tier = None
        # Inert until a request has both legs, which only a joint boundary
        # produces; costs one dict lookup per report otherwise.
        self._joint_park = _JointPark()
        # Stores this worker could not attempt because the tier never built.
        # Drained in `get_finished` into the same completion channels a real tier
        # failure uses (index-failed + source-release), so the engine unpins
        # their PAGE units now. A *worker-process* field: writing a scheduler-only
        # attribute from here (as the earlier code did) raised AttributeError on
        # the no-tier store path and took the whole step's KV loads/saves down
        # with it (super().start_load_kv never ran).
        self._store_failed_no_tier: set[StateStoreOperationId] = set()
        # Touch verdicts since the last `get_finished`.
        self._touch_verdicts: dict[StateTouchId, TouchResult] = {}
        # Only the first touch whose codec call raised is logged.
        self._warned_touch_failure = False

    def close(self) -> None:
        """Drain then join the state tier before the base executors.

        The tier's store/load threads copy PAGE units out of the KV pool. Draining
        first lets an in-flight transfer finish against a pool that is still
        mapped; `shutdown` then joins the tier's own executors. Only after that
        does the base close its save/load pools. Guarded because the tier is
        `None` until `register_kv_caches` builds it (and stays `None` on a
        non-owning layout).
        """
        tier = getattr(self, "_state_tier", None)
        if tier is not None:
            tier.drain()
            tier.shutdown()
        super().close()

    # -- hooks the host class provides ------------------------------------
    def _make_state_codec(self, backend, spec, entry_bytes: int, rank: int, world: int):
        """The codec that moves one image of this stage; None turns the tier
        off (after saying why)."""
        raise NotImplementedError

    def _state_abandon_window_s(self) -> float:
        """Seconds a joint park waits for a report before it is evicted;
        ``<= 0`` disables the eviction."""
        return offload_save_abandon_timeout_s()

    def _state_tier_rank_world(self) -> tuple[int, int]:
        """The worker id and world the codec keys images under."""
        from aiter.dist.parallel_state import get_tp_group

        return pp_aware_rank_and_world(self._config, get_tp_group())

    def _make_state_tier(self, codec) -> StateOffloadTier:
        return StateOffloadTier(codec)

    def _log_state_tier_up(self, codec, entry_bytes: int, rank: int, layout_id: str):
        logger.info(
            "%s: state tier up, entry=%.2f MiB rank=%d, layout=%s",
            self._state_tier_log,
            entry_bytes / (1 << 20),
            rank,
            layout_id,
        )

    # -- tier construction -------------------------------------------------
    def _build_state_tier(self, transfer_tensors) -> None:
        label = self._state_tier_log
        # Refused before the spec is read: such a layout publishes no layout id
        # under PP, and the warning below would blame a broken build for it.
        pp_size = int(getattr(self._config, "pipeline_parallel_size", 1) or 1)
        layout = offcfg.select_offload_layout(self._config) if pp_size > 1 else None
        if layout is not None and not state_tier_spans_pipeline(layout):
            logger.info(
                "%s: layout %r keeps no state tier at "
                "pipeline_parallel_size=%d; state tier off.",
                label,
                layout,
                pp_size,
            )
            return

        # Under PP every stage builds its own tier over its own layers' image.
        # The key's worker id is `pp_aware_rank_and_world`'s, so stages at one
        # TP rank do not collide, and `PPKVAggregator` takes each store's and
        # load's verdict across all of them.
        backend = getattr(transfer_tensors, "state_backend", None)
        if backend is None:
            logger.warning("%s: no attention backend published; state tier off.", label)
            return
        # The geometry the bytes are written under, folded into every key so a
        # changed build cannot read another's images. Read from the runtime, not
        # recomputed, so HBM and CPU sides share one owner of the string.
        spec = getattr(getattr(backend, "model_runner", None), "state_runtime", None)
        spec = getattr(spec, "checkpoint_spec", None)
        layout_id = getattr(spec, "layout_id", None)
        if not layout_id:
            logger.warning(
                "%s: no checkpoint layout id published; state tier "
                "off. Without it a build that changed the state geometry could "
                "read another's images back as valid.",
                label,
            )
            return
        try:
            views = backend.state_entry_views(0)
            entry_bytes = sum(int(v.numel()) * v.element_size() for v in views)
        except (NotImplementedError, AttributeError):
            # No per-request state on this backend. IndexError is deliberately
            # not caught: a zero-entry pool with the tier on is a sizing bug.
            logger.warning(
                "%s: %s owns no per-request state views; tier off.",
                label,
                type(backend).__name__,
            )
            return

        # The store reads `page_unit_views`, a *different* method than the load's
        # `state_entry_views` (validated above). A backend with one but not the
        # other would build the tier, pass every load, then AttributeError on the
        # first store -- which the tier's blind `except` masks as an endlessly
        # "failed" store. Probe it here so the mismatch fails fast and visibly.
        if not callable(getattr(backend, "page_unit_views", None)):
            logger.warning(
                "%s: %s has state_entry_views but no callable "
                "page_unit_views; the store path needs it, so a tier would fail "
                "every store silently. State tier off.",
                label,
                type(backend).__name__,
            )
            return

        # The store reads PAGE units and the load writes an Active Slot, so the
        # blob must be the same length both ways (equal for K3: a checkpoint
        # covers the whole slot). A model where they differ would truncate the
        # store or over-read the load -- checked here, where both are in scope.
        image_bytes = int(getattr(spec, "image_bytes", 0) or 0)
        if image_bytes and image_bytes != entry_bytes:
            logger.warning(
                "%s: a checkpoint image is %d B but an Active Slot "
                "is %d B; the store reads units and the load writes a slot, so "
                "they must match. State tier off.",
                label,
                image_bytes,
                entry_bytes,
            )
            return

        rank, world = self._state_tier_rank_world()
        codec = self._make_state_codec(backend, spec, entry_bytes, rank, world)
        if codec is None:
            return
        # No index here: StateOffloadIndex lives in the engine process; both
        # directions report and the engine applies.
        self._state_tier = self._make_state_tier(codec)
        self._log_state_tier_up(codec, entry_bytes, rank, layout_id)

    # -- per-step ----------------------------------------------------------
    def start_load_kv(self, metadata) -> None:
        if not isinstance(metadata, LMCacheOffloadMetadata):
            super().start_load_kv(metadata)
            return
        # The arm + three state helpers run before super() so the KV leg is
        # submitted against a park that already exists. None of them may skip
        # super(): _JointPark's correctness -- and the refutation of the
        # "park leaks on abort" candidate -- both rest on "the KV leg always
        # reports", which holds only while super().start_load_kv() cannot be
        # skipped. `ThreadPoolExecutor.submit` raises RuntimeError if the
        # executor was shut down by a racing close() or the OS refuses a thread,
        # and ModelRunner.process_kvconnector_output has no handler -- so each
        # submit is isolated inside its helper (a failure fails just that item,
        # into the same failed-load / failed-store channels a no-tier step uses,
        # so the armed park resolves to a recompute instead of hanging), and
        # super() runs in a finally so a KV load or save is never dropped.
        # `_arm_joint_loads` is inside the try too: it builds park state and can
        # raise (a MemoryError filing the dicts, say), and the same "KV leg must
        # still report" invariant that puts super() in a finally requires the
        # KV submit to run even when arming half-completed -- an arriving KV
        # completion then settles or evicts whatever the arm did file.
        try:
            self._touch_states(metadata)
            self._arm_joint_loads(metadata)
            self._start_state_loads(metadata)
            self._start_state_stores(metadata, received_at=time.monotonic())
        finally:
            super().start_load_kv(metadata)

    def _touch_states(self, metadata) -> None:
        """Refresh the voted state images and record whether each is still
        there. Inline, not on the tier's executors: a touch must not queue
        behind an image-sized store. With no tier every image is gone. A codec
        that answers several at once (`touch_many`) is asked once per step."""
        touches = getattr(metadata, "state_touches", None)
        if not touches:
            return
        tier = self._state_tier
        if tier is None:
            self._touch_verdicts.update(dict.fromkeys(touches, TouchResult.GONE))
            return
        touch_many = getattr(tier.codec, "touch_many", None)
        if callable(touch_many):
            try:
                found = touch_many([t.prefix_hash for t in touches])
            except Exception as exc:  # noqa: BLE001  # a touch says nothing
                self._warn_touch_failure(touches[0].prefix_hash, exc)
                found = {}
            for touch_id in touches:
                self._touch_verdicts[touch_id] = found.get(
                    touch_id.prefix_hash, TouchResult.PRESENT
                )
            return
        for touch_id in touches:
            try:
                result = tier.codec.touch(touch_id.prefix_hash)
            except Exception as exc:  # noqa: BLE001  # a touch says nothing
                self._warn_touch_failure(touch_id.prefix_hash, exc)
                result = TouchResult.PRESENT
            self._touch_verdicts[touch_id] = result

    def _warn_touch_failure(self, prefix_hash: int, exc: BaseException) -> None:
        """Says nothing about the bytes: kept, not refreshed. One traceback,
        since a drifted backend raises on every touch."""
        if self._warned_touch_failure:
            return
        self._warned_touch_failure = True
        logger.warning(
            "%s: touch of state hash %d failed; failed touches keep the "
            "image indexed and are counted in state_touches_unrefreshed",
            self._state_tier_log,
            prefix_hash,
            exc_info=exc,
        )

    def _arm_joint_loads(self, metadata) -> None:
        """Hold a request owning both legs until both report.

        Both legs surface on the KV completion channel, so an unheld id would
        collapse into one wake and resume the suffix prefill while the other
        transfer is still writing.

        **The two legs report different identities.** The KV worker reports the
        typed `LoadOperationId` (always issued for a load); the state tier the
        bare req id. So the park is filed under the KV identity (the one that has
        to reach the engine), with the bare id aliased onto it. Arming under the
        bare id instead parked nothing the KV leg could settle -- it passed
        through and the engine resumed prefill while the state H2D was still
        writing: silent wrong output, one leaked park per joint load.

        **No tier is armed exactly like a tier.** An earlier guard skipped the
        arm when `_state_tier is None`; but `_start_state_loads` fails these
        loads, and only an armed park turns that failure into a real
        `failed_loading` (recompute). Skipping it let the KV leg pass through as
        `finished_loading`, and `Scheduler._settle_state_load(ok=True)` counted a
        state restore that never happened -- silent wrong output. `get_finished`
        drains the park on the no-tier path too, so the arriving KV completion
        settles the pair and the entry cannot leak.
        """
        loads = getattr(metadata, "state_loads", None) or ()
        state_ids = {req_id for req_id, _h, _slot in loads}
        if not state_ids or not self._do_load:
            return
        # Drive the loop off the state loads, not `metadata.requests`. The two
        # sets have independent sources: `state_loads` arrives via
        # `BlockManager.take_state_loads()` -> `Scheduler._publish_state_loads`,
        # while `metadata.requests` is populated by the base KV scheduler. A
        # state-only load -- KV resident, recurrent state not; the
        # `_park_for_remote_load` path reached exactly when `needs_remote_load`
        # came back False -- has no `LMCacheReqMeta` this step, so it is absent
        # from `metadata.requests`. Iterating that set skipped precisely the
        # state-only requests the `else` branch below exists for: unarmed, their
        # failure emitted nothing and they hung in WAITING_FOR_REMOTE_KVS
        # forever. Look the KV leg up per state id instead of the other way
        # round.
        by_id = {req.req_id: req for req in metadata.requests}
        for req_id in state_ids:
            req = by_id.get(req_id)
            if req is not None and req.load_spec is not None:
                # Both legs: file the park under the KV identity, because that is
                # the one that has to reach the engine on finished/failed_loading.
                self._joint_park.arm(
                    req_id,
                    needs_kv=True,
                    needs_state=True,
                    kv_id=self._load_completion_id(req),
                )
            else:
                # State-only load (KV resident, or no KV meta this step). Arm it
                # on the state leg alone. Its SUCCESS already reached the engine
                # via the `_settle_joint` passthrough, but its FAILURE did not: an
                # unarmed park emitted nothing, so the request sat in
                # WAITING_FOR_REMOTE_KVS forever (the orphan reclaimer never wakes
                # a live parked request). Arming makes `take_ready` surface either
                # outcome under the same bare id the passthrough already used.
                self._joint_park.arm(
                    req_id,
                    needs_kv=False,
                    needs_state=True,
                )

    def _start_state_loads(self, metadata) -> None:
        """Hand this step's state loads to the tier's executor.

        No producer fence, unlike the save path: a load writes the entry, and
        the owning request is parked so no forward touches it. A codec that
        copies into the entry off the forward's stream (`record_load_fence`,
        UMBP's) is handed one event behind the forwards queued so far -- the
        entry's previous owner's among them -- recorded here, on the thread
        that queues them.
        """
        loads = getattr(metadata, "state_loads", None)
        if not loads:
            return
        if not self._do_load:
            # Symmetric with `_arm_joint_loads`' gate. Without it, a step that
            # does not load (e.g. `kv_role: kv_consumer`) leaves the park unarmed
            # -- `_arm_joint_loads` returned early on the same predicate -- yet
            # still submits/fails these loads here. For a state-only load with no
            # tier, `_fail_state_loads` -> `settle_state(req_id, False)` finds no
            # armed park (`need is None`) and emits nothing, so the request sits
            # in WAITING_FOR_REMOTE_KVS with nothing to wake it (the orphan
            # reclaimer frees the slot but never wakes a live parked request).
            # Gate both halves on the one predicate so neither runs without the
            # other.
            return
        if self._state_tier is None:
            # The engine's index can outlive a tier that refused to build. Fail
            # them so the requests recompute rather than park forever.
            logger.warning(
                "%s: %d state load(s) with no tier; failing them.",
                self._state_tier_log,
                len(loads),
            )
            self._fail_state_loads(loads)
            return
        fence = None
        record_fence = getattr(self._state_tier.codec, "record_load_fence", None)
        if callable(record_fence):
            try:
                fence = record_fence()
            except Exception:  # without one the codec copies
                # on the forward's stream, which orders the copy by itself
                logger.warning(
                    "%s: a state load fence could not be recorded; this step's "
                    "images are copied on the forward's stream",
                    self._state_tier_log,
                    exc_info=True,
                )
        for req_id, h, group in loads:
            # Isolate each submit (finding #4): a shut-down executor or an OS
            # thread refusal fails only this load -- settle its state leg False
            # so the armed park resolves to a recompute -- and cannot take down
            # the remaining loads or, via an escape past start_load_kv, the KV
            # legs super() still owes.
            try:
                self._state_tier.submit_load(req_id, int(h), int(group), fence)
            except Exception:
                logger.exception(
                    "%s: submit_load failed for %s; failing it.",
                    self._state_tier_log,
                    req_id,
                )
                self._joint_park.settle_state(req_id, False)

    def _start_state_stores(self, metadata, received_at: float | None = None) -> None:
        """Hand this step's ready checkpoints to the tier's executor.

        No staging copy: the source is the checkpoint's PAGE units, reserved out
        of the KV pool and pinned by the engine, so the packer gathers straight
        from where they sit. A checkpoint is READY once the batch carrying its
        slot->PAGE copy was issued, not once the copy ran, so every store waits
        on one event recorded on the current stream here, behind that copy.

        `received_at` is when this worker took the metadata, on its own
        monotonic clock; a codec that must stop reading its source within a
        window of it (`takes_receipt_time`) is handed it and counts from there.
        No dispatch stamp is read, unlike a KV save's (`save_dispatch_fields`):
        a stage on another host than the PP head's times its image stores the
        same way, on its own clock. The receipt trails the engine's pin by the
        pipeline's transit only, which the window's margin below the engine's
        reclaim covers.

        A store with no tier is reported failed rather than dropped -- the
        engine holds those units pinned against a report, and silence would
        leave them to the reconciler's full timeout.
        """
        stores = getattr(metadata, "state_stores", None)
        if not stores:
            return
        if self._state_tier is None:
            logger.warning(
                "%s: %d state store(s) with no tier; failing them "
                "so the engine releases their units now rather than on timeout.",
                self._state_tier_log,
                len(stores),
            )
            for op, _units in stores:
                self._store_failed_no_tier.add(op)
            return
        try:
            ready_event = record_save_fence()
        except Exception:
            logger.exception(
                "%s: state store fence creation failed; failing %d store(s).",
                self._state_tier_log,
                len(stores),
            )
            for op, _units in stores:
                self._store_failed_no_tier.add(op)
            return
        # Only a codec that reads its source under a deadline is handed the
        # receipt time; LMCache's store keeps its own three-argument call.
        receipt = {}
        codec = getattr(self._state_tier, "codec", None)
        if getattr(codec, "takes_receipt_time", False):
            receipt["received_at"] = received_at
        for op, unit_ids in stores:
            # Isolate each submit (finding #4): route a submit failure into the
            # same no-tier failure channel (get_finished drains it) so the engine
            # releases the store's pinned PAGE units now rather than on the
            # reconciler's full timeout, without escaping past super().
            try:
                self._state_tier.submit_store(
                    op, tuple(int(u) for u in unit_ids), ready_event, **receipt
                )
            except Exception:
                logger.exception(
                    "%s: submit_store failed for %s; failing it.",
                    self._state_tier_log,
                    op,
                )
                self._store_failed_no_tier.add(op)

    def _fail_state_loads(self, loads) -> None:
        for req_id, _h, _group in loads:
            self._joint_park.settle_state(req_id, False)

    # -- completions -------------------------------------------------------
    def get_finished(self):
        out = super().get_finished()
        # Sweep parks whose report never came before draining this step's, on
        # every path including no-tier (finding #3). Cheap: `_armed_at` holds
        # only in-flight joint loads and is usually empty. Ordering-independent
        # -- a park stale enough to evict is one whose window already elapsed, so
        # a report arriving this same step for it is exactly the late-report case
        # `reclaim_stale_parks` is built to pass through harmlessly.
        self._reclaim_stale_parks()
        # No-tier store failures must reach the engine even when the tier never
        # built -- the engine pinned their PAGE units and is holding them
        # against a report. Emit the tier's own failure pairing: index-failed so
        # the aggregator takes quorum instead of waiting for a second report,
        # plus a source-release so the units are freed now rather than on the
        # reconciler's full timeout. Drained BEFORE the tier-None early return
        # below, because that is exactly the case that populated this set.
        if self._store_failed_no_tier:
            for op in self._store_failed_no_tier:
                out.connector_completions.add(
                    ConnectorCompletion(STATE_INDEX_CHANNEL, op, False)
                )
                out.connector_completions.add(
                    ConnectorCompletion(STATE_SOURCE_CHANNEL, op, True)
                )
            self._store_failed_no_tier = set()
        # Before the tier-None return too: `_touch_states` answers for a
        # missing tier, and the engine may be holding an admission for it.
        self._emit_touch_verdicts(out)
        if self._state_tier is None:
            # `_arm_joint_loads` armed these even with no tier and
            # `_fail_state_loads` failed their state leg; drain the park here,
            # before the return, with empty tier reports. A joint load then owes
            # only the KV leg -- its arriving KV completion settles the pair into
            # `failed_loading` (recompute) and releases the entry, instead of
            # passing through as a miscounted state restore. A state-only load
            # was released when its one leg failed, so `take_ready` surfaces it
            # into `failed_loading` now rather than leaving it stuck in
            # WAITING_FOR_REMOTE_KVS.
            out.finished_loading, out.failed_loading = self._settle_joint(
                out.finished_loading, out.failed_loading, set(), set()
            )
            self._emit_load_dispositions(out)
            return out
        indexed, index_failed = self._state_tier.take_store_reports()
        state_done, state_failed = self._state_tier.get_finished()
        out.finished_loading, out.failed_loading = self._settle_joint(
            out.finished_loading, out.failed_loading, state_done, state_failed
        )
        self._emit_load_dispositions(out)
        # Store reports have no request identity (the owner is long gone), so
        # they ride the connector-owned channel with its failure-dominant quorum.
        # Keyed by operation, not bare hash: `KVOutputAggregator` tombstones each
        # `(channel, operation_id)` it takes quorum on, so a bare hash made the
        # second store of a re-evicted prefix a dropped duplicate -- its pin
        # waited for stale reclamation and the CPU index never learned it was back.
        for op in indexed:
            out.connector_completions.add(
                ConnectorCompletion(STATE_INDEX_CHANNEL, op, True)
            )
        for op in index_failed:
            out.connector_completions.add(
                ConnectorCompletion(STATE_INDEX_CHANNEL, op, False)
            )
        for op in self._state_tier.take_source_releases():
            out.connector_completions.add(
                ConnectorCompletion(STATE_SOURCE_CHANNEL, op, True)
            )
        return out

    def _settle_joint(self, kv_done, kv_failed, state_done, state_failed):
        """Merge the two report channels, holding armed pairs back.

        `waits_for` is asked first because `_settle` ignores ids it never
        armed, which is indistinguishable from a leg that landed.
        """
        park = self._joint_park
        passthrough_done: set = set()
        passthrough_failed: set = set()
        for settle, reports, ok in (
            (park.settle_kv, kv_done, True),
            (park.settle_kv, kv_failed, False),
            (park.settle_state, state_done, True),
            (park.settle_state, state_failed, False),
        ):
            for req_id in reports:
                if park.waits_for(req_id):
                    settle(req_id, ok)
                elif ok:
                    passthrough_done.add(req_id)
                else:
                    passthrough_failed.add(req_id)
        ready, ready_failed = park.take_ready()
        return passthrough_done | ready, passthrough_failed | ready_failed

    def _emit_load_dispositions(self, out) -> None:
        """Turn this step's park verdicts into state-index completions (finding #6).

        One `STATE_LOAD_DISPOSITION_CHANNEL` completion per released joint/state
        load, keyed by the same identity the KV leg reported on
        `finished/failed_loading` so the engine can correlate them. `succeeded`
        is the state leg's own outcome: the engine keeps the hash (`abandon_load`)
        for a failed pair whose state bytes are intact, and forgets it
        (`fail_load`) only when the state leg itself missed. Emitting for the
        successful loads too is deliberate -- the failure-dominant TP quorum
        needs every worker that reported the load to report a verdict, or the
        key never drains.
        """
        for key, state_intact in self._joint_park.take_dispositions().items():
            out.connector_completions.add(
                ConnectorCompletion(
                    STATE_LOAD_DISPOSITION_CHANNEL, key, bool(state_intact)
                )
            )

    def _emit_touch_verdicts(self, out) -> None:
        """Two completions per touch since the last call: still resident, and
        refreshed (GONE counts as refreshed: nothing was left unrefreshed)."""
        for touch_id, result in self._touch_verdicts.items():
            out.connector_completions.add(
                ConnectorCompletion(
                    STATE_TOUCH_CHANNEL, touch_id, result is not TouchResult.GONE
                )
            )
            out.connector_completions.add(
                ConnectorCompletion(
                    STATE_TOUCH_REFRESH_CHANNEL,
                    touch_id,
                    result is not TouchResult.PRESENT,
                )
            )
        self._touch_verdicts = {}

    def _reclaim_stale_parks(self) -> None:
        """Evict joint parks whose report never came (finding #3).

        A joint park is released only by both legs reporting. Three cases leave
        one leg forever unreported: the request is aborted mid-load (the KV leg
        is cancelled scheduler-side and never reports, while the state tier's leg
        still lands -- half a report cannot release the pair), a worker thread is
        killed mid-transfer, or a completion is dropped between worker and
        engine. Without an exit the key -- and the `_alias`/`_alias_of` under it
        -- sits in `_need` for the life of the process, and worse, `_settle_
        joint` swallows every later KV completion that reuses the stale `kv_id`,
        wedging that request in WAITING_FOR_REMOTE_KVS with its blocks held.

        The park is worker-side, so it is swept here -- `get_finished` is its one
        per-step worker driver. The abort signal itself is scheduler-side
        (`request_finished`/`cancel_pending_load` on the scheduler connector,
        which cannot reach this object), so an expiry sweep, not a synchronous
        abort call, is what closes the gap; the same-request re-admission shape
        is already handled by `arm`'s pre-file `_purge`. The window is the
        host's save-abandon timeout (`_state_abandon_window_s`) -- the same clock
        the engine's pin and orphan-slot reconcilers use -- and shares their
        caveat: a report that truly arrives after it finds the key gone and
        passes through `_settle_joint` harmlessly for the long-departed request.
        `<= 0` disables reclamation (the operator turned the pin timeout off),
        matching those reconcilers.
        """
        window = self._state_abandon_window_s()
        if window <= 0:
            return
        reclaimed = self._joint_park.reclaim_stale_parks(window)
        if reclaimed:
            logger.warning(
                "%s: reclaimed %d joint load park(s) whose report "
                "never came (aborted request, killed worker, or dropped "
                "completion); those requests recompute.",
                self._state_tier_log,
                reclaimed,
            )


class K3StateTierSchedulerMixin(StateOffloadFace):
    """Scheduler side of the KDA state tier: the `StateOffloadFace` the engine
    drives, the completion channels, and the joint-boundary clamp of the KV leg.

    Mixed in ahead of a chunked offload scheduler; call
    `_init_state_tier_scheduler` from ``__init__``. A channel this mixin does
    not own is handed to the next ``connector_completion`` in the MRO (the
    lazy save policy's demotion reports come that way), or answered
    unhandled when there is none.
    """

    def _init_state_tier_scheduler(self) -> None:
        # (req_id, state_hash, target_group) drained into each step's metadata.
        # A state load shares no shape with a KV transfer -- no token ids, no
        # block ids, no chunking -- only the park/report lifecycle.
        self._pending_state_loads: list[tuple] = []
        self._pending_state_stores: list[tuple] = []
        self._pending_state_touches: list[StateTouchId] = []
        self._touch_generation = 0
        self._state_touch_verdicts: dict[int, bool] = {}
        self._state_touches_unrefreshed = 0
        # Channel reports drained by the engine each step. No-tier store
        # failures arrive here too, via the worker's STATE_INDEX_CHANNEL /
        # STATE_SOURCE_CHANNEL completions -- the worker cannot write a
        # scheduler field directly (different process), so there is no
        # engine-side "failed locally" set to merge.
        self._state_indexed: set = set()
        self._state_index_failed: set = set()
        self._state_source_released: set = set()
        # Requests whose state H2D landed even though the joint load failed
        # (finding #6). Drained by the engine before it settles `failed_loading`,
        # to abandon rather than forget their still-present state hash.
        self._state_load_survived: set = set()

    # -- state load queue --------------------------------------------------
    def enqueue_state_loads(self, loads) -> bool:
        if not loads:
            return False
        self._pending_state_loads.extend(loads)
        return True

    def enqueue_state_stores(self, stores) -> bool:
        if not stores:
            return False
        self._pending_state_stores.extend(stores)
        return True

    def enqueue_state_touches(self, hashes) -> bool:
        """Queue touches for the next metadata, each under its own generation."""
        for h in hashes:
            self._pending_state_touches.append(
                StateTouchId(int(h), self._touch_generation)
            )
            self._touch_generation += 1
        return True

    def take_state_touch_verdicts(self) -> dict[int, bool]:
        """`{hash: resident}` from the touches that reached TP quorum."""
        verdicts = self._state_touch_verdicts
        self._state_touch_verdicts = {}
        return verdicts

    def get_statistics(self) -> dict[str, int]:
        # Touches that only confirmed presence, without refreshing the LRU.
        return {
            **super().get_statistics(),
            "state_touches_unrefreshed": self._state_touches_unrefreshed,
        }

    def build_connector_meta(self) -> LMCacheOffloadMetadata:
        meta = super().build_connector_meta()
        # Drained, not copied: a second submission would write the same entry
        # into a group the first transfer is already filling.
        meta.state_loads = self._pending_state_loads
        self._pending_state_loads = []
        # Drained for the same reason: a second submission would store the same
        # image twice, and the second report would unpin a record the first
        # already released.
        meta.state_stores = self._pending_state_stores
        self._pending_state_stores = []
        meta.state_touches = self._pending_state_touches
        self._pending_state_touches = []
        return meta

    def has_pending_work(self) -> bool:
        """Base KV liveness, plus the state queues.

        The KV scheduler's `has_pending_work` ORs only the KV load/save
        trackers, so a step whose only outstanding work is a queued state load
        or a last-of-burst state checkpoint reads as idle -- and the engine can
        stop stepping before the tier is ever handed that work. Every queue is
        drained into metadata every `build_connector_meta`, so OR-ing them keeps
        the predicate monotone: it goes False the step after the work is
        dispatched and never latches the busy loop.
        """
        return (
            super().has_pending_work()
            or bool(self._pending_state_loads)
            or bool(self._pending_state_stores)
            or bool(self._pending_state_touches)
        )

    # -- joint boundary ----------------------------------------------------
    def _decide_load_after_alloc(self, seq, ls):
        """Clamp a hybrid's KV leg to the boundary the state leg is aimed at.

        A hybrid's per-request state is the compressed history of exactly
        `[0, hbm)`. Raising the KV-loaded length past that would have the
        forward skip `[hbm, lmc)` while the linear layers never see it: wrong
        output, no exception. So a hybrid loads only when `can_allocate` picked
        one boundary for both legs (`_joint_kv_boundary`), and this clamps the
        KV leg down to it.
        """
        if not getattr(seq, "has_per_req_cache", False):
            return super()._decide_load_after_alloc(seq, ls)

        hbm = int(seq.num_cached_tokens)
        lmc = int(ls.lmcache_cached_tokens)
        chunk = self.chunk_size or 256
        joint = int(seq.offload_joint.boundary_tokens or 0)
        if joint <= hbm:
            return False, "per_req_cache_state_boundary", hbm, lmc, lmc - hbm, chunk
        # Where the transfer starts -- not where the request may call itself
        # cached. After allocate, `claim_tokens` is at or above
        # `num_cached_tokens` and on the chunk grid. Blocks strictly below
        # `start` are the shared prefix; resending them would land a second
        # copy (`publish_loaded_prefix` keeps the canonical mapping). An
        # unaligned hit has already lowered `num_cached_tokens` to the chunk
        # floor, and the partial chunk `[floor, hbm)` is private and sits at
        # `start`, which is what this leg writes.
        start = max(hbm, int(seq.offload_joint.claim_tokens or 0))
        # Whole chunks only. Blocks below `start` are shared, so an unaligned
        # start cannot be rounded down onto them.
        if start % chunk != 0:
            return False, "joint_unaligned_hbm_prefill", start, lmc, lmc - start, chunk
        # Transfer the chunk covering the boundary, claim only the boundary.
        kv_target = int(seq.offload_joint.kv_tokens or 0) or joint
        if joint > lmc or kv_target > lmc:
            return False, "joint_boundary_above_lookup", start, lmc, lmc - start, chunk
        if kv_target <= start:
            # The whole boundary is already resident. Unreachable while
            # `_gated_hit` returns the rightmost rung -- a boundary at or below
            # the compressed hit would have been the plain hit -- but a state
            # leg with no KV leg is a shape this must not emit silently.
            return False, "joint_kv_already_resident", start, lmc, 0, chunk
        # Both ends of the transfer, together: the base class writes the start
        # back on its own path and the worker reads `[hbm_cached_tokens,
        # lmcache_cached_tokens)`, so leaving the start at the value the lookup
        # recorded would fetch from token 0 every time.
        ls.hbm_cached_tokens = start
        ls.lmcache_cached_tokens = kv_target
        # Deliberately past the min-load floor: the boundary was chosen for both
        # legs, and refusing on size would leave the state leg claiming a prefix
        # whose KV never came.
        return True, "joint_state_and_kv", start, kv_target, kv_target - start, chunk

    def _claim_after_load(self, seq, hbm: int, lmc: int) -> int:
        """How far the request may call itself cached once the load lands.

        For a joint load that is the *state* boundary, which sits at or below
        the transfer's end: the KV leg is aimed at the chunk covering it, and
        claiming the rounded-up figure would have the forward skip tokens the
        recurrent state does not cover.
        """
        joint = int(seq.offload_joint.boundary_tokens or 0)
        return max(hbm, min(joint, lmc)) if joint else max(hbm, lmc)

    # -- connector-owned channels -----------------------------------------
    def connector_completion(self, completion) -> bool | None:
        if completion.channel == STATE_SOURCE_CHANNEL:
            self._state_source_released.add(completion.operation_id)
            return True
        if completion.channel == STATE_INDEX_CHANNEL:
            target = (
                self._state_indexed
                if completion.succeeded
                else self._state_index_failed
            )
            target.add(completion.operation_id)
            return True
        if completion.channel == STATE_TOUCH_CHANNEL:
            h = completion.operation_id.prefix_hash
            self._state_touch_verdicts[h] = (
                self._state_touch_verdicts.get(h, True) and completion.succeeded
            )
            # Handled, but not a terminal save: `process_completions` would
            # file the touch id under `finished_saving`.
            return None
        if completion.channel == STATE_TOUCH_REFRESH_CHANNEL:
            if not completion.succeeded:
                self._state_touches_unrefreshed += 1
            return None
        if completion.channel == STATE_LOAD_DISPOSITION_CHANNEL:
            # Finding #6: a state load whose bytes survived a failed pair. Record
            # only the survivors -- their `failed_loading` report must abandon
            # the index (keep the hash) instead of failing it (forget). A
            # genuine state miss drains `succeeded=False` and is left out, so the
            # engine's default `fail_load` still forgets it. Normalise the KV
            # identity to the bare request id here, matching how
            # `process_completions` normalises `finished/failed_loading`, so the
            # engine's set membership test lines up.
            if completion.succeeded:
                op = completion.operation_id
                self._state_load_survived.add(raw_req_id(op))
            return True
        # Channels this mixin does not own go down the MRO: a chunked scheduler
        # handles its source-safe / store channels and the lazy policy its
        # demotion reports there. `False` is the caller's contract for
        # "unhandled" (`OffloadSchedulerMixin.process_completions`) when nothing
        # below handles completions at all (the dense LMCache scheduler).
        parent = getattr(super(), "connector_completion", None)
        return parent(completion) if parent is not None else False

    def take_state_source_releases(self) -> set:
        """Drain the stores whose PAGE units the GPU has finished reading.

        A method of its own rather than a third element of
        `take_state_reports`: that tuple's arity is a contract between this
        class and the delegating shell's fallback, and widening it once
        already cost every TP worker in the pool.
        """
        released = self._state_source_released
        self._state_source_released = set()
        return released

    def take_state_reports(self) -> tuple[set[int], set[int]]:
        """Drain this step's tier store reports for the engine-side index.

        Both real tier failures and no-tier worker failures land in
        `_state_index_failed` via STATE_INDEX_CHANNEL, so there is a single
        source of truth to drain.
        """
        indexed = self._state_indexed
        failed = self._state_index_failed
        self._state_indexed = set()
        self._state_index_failed = set()
        return indexed, failed

    def take_state_load_survived(self) -> set:
        """Drain the requests whose state bytes outlived a failed joint load.

        Finding #6. The engine consults this before settling `failed_loading`:
        a member here abandons its state-index entry (keeps the loadable hash)
        instead of failing it (forgetting a hash whose bytes are present).
        """
        survived = self._state_load_survived
        self._state_load_survived = set()
        return survived


__all__ = [
    "STATE_INDEX_CHANNEL",
    "STATE_LOAD_DISPOSITION_CHANNEL",
    "STATE_SOURCE_CHANNEL",
    "STATE_TOUCH_CHANNEL",
    "STATE_TOUCH_REFRESH_CHANNEL",
    "K3StateTierSchedulerMixin",
    "K3StateTierWorkerMixin",
]
