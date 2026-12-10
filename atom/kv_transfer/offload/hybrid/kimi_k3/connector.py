# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3 offload: dense paged KV plus the KDA per-request state tier.

K3 keeps a recurrent (KDA) state alongside its paged KV, and a prefix is only
resumable where both are available. This variant is the dense connector plus a
CPU tier for that state: same paged-KV path, one extra leg.

The state tier's worker and scheduler halves are `K3StateTierWorkerMixin` and
`K3StateTierSchedulerMixin` (`state_face`); what is LMCache's here is the codec
that keeps an image in LMCache's CPU pool and the save-stall guard.
"""

from __future__ import annotations

import logging
import time

from atom.kv_transfer.offload import config as offcfg
from atom.kv_transfer.offload._offload_common import (
    _SAVE_ABANDON_MARGIN_S,
    max_pending_saves,
    offload_save_abandon_timeout_s,
)
from atom.kv_transfer.offload.dense.connector import (
    DenseOffloadConnector,
    DenseOffloadScheduler,
)
from atom.kv_transfer.offload.hybrid.kimi_k3.staging import StagedTransfer
from atom.kv_transfer.offload.hybrid.kimi_k3.state_face import (
    STATE_INDEX_CHANNEL,
    STATE_LOAD_DISPOSITION_CHANNEL,
    STATE_SOURCE_CHANNEL,
    STATE_TOUCH_CHANNEL,
    STATE_TOUCH_REFRESH_CHANNEL,
    K3StateTierSchedulerMixin,
    K3StateTierWorkerMixin,
)
from atom.kv_transfer.offload.hybrid.kimi_k3.state_object import StateByteCodec
from atom.kv_transfer.offload.metadata import LMCacheOffloadMetadata
from atom.model_engine.state_offload import (
    state_tier_cpu_entries,
    state_tier_spans_pipeline,
)
from atom.utils import envs

logger = logging.getLogger("atom")

#: The connector's standalone stall clock, used only when reclamation is
#: disabled (`LMCACHE_EC_PIN_TIMEOUT_SEC <= 0`) so there is no abandon window to
#: stay under. A save outstanding longer than this is a backend that stopped,
#: not one that is busy: a 4096-token store costs ~65ms.
_SAVE_STALL_DEFAULT_S = 120.0


def save_stall_seconds() -> float:
    """Seconds a save may sit before this connector calls the path stalled.

    Kept strictly under the scheduler's abandon window by construction. The two
    are complements on one deferred save: this connector releases the blocks of
    a save the backend never took, and `Scheduler._reconcile_stalled_deferred_
    saves` reclaims a save already handed out once its report is not coming --
    the scheduler docstring asserts this connector fires "on a shorter clock".
    A hardcoded 120 s broke that the moment `LMCACHE_EC_PIN_TIMEOUT_SEC` put the
    abandon window (`offload_save_abandon_timeout_s()` = pin + margin) below 120
    -- e.g. pin=60 gives abandon 90 < 120, inverting the order with nothing to
    detect it. Derive both from the one source instead: fire at LMCache's pin
    timeout itself (abandon minus the margin -- the point upstream has
    force-unpinned the source), but never above the 120 s default, so the
    ordering holds for every pin value and the default behaviour is unchanged.
    When reclamation is disabled (abandon <= 0) there is no window to stay
    under, so use the default.
    """
    abandon = offload_save_abandon_timeout_s()
    if abandon <= 0:
        return _SAVE_STALL_DEFAULT_S
    return min(_SAVE_STALL_DEFAULT_S, abandon - _SAVE_ABANDON_MARGIN_S)


class KimiK3OffloadConnector(K3StateTierWorkerMixin, DenseOffloadConnector):
    """Worker side: dense KV, plus spill/load of the per-request state."""

    # This connector owns a state tier and moves the per-request recurrent state
    # through it, so the dense codec must SKIP the state tensor rather than
    # reject it. The base rejects it (silent-wrong-output guard); we opt in here.
    _permit_per_request_state = True
    _supports_early_block_release = False

    def register_kv_caches(
        self, kv_caches: dict, transfer_tensors=None, num_blocks: int | None = None
    ) -> None:
        super().register_kv_caches(kv_caches, transfer_tensors, num_blocks)
        self._build_state_tier(transfer_tensors)

    # -- the state tier's LMCache codec -------------------------------------
    def _make_state_codec(self, backend, spec, entry_bytes: int, rank: int, world: int):
        cfg = offcfg.build_lmcache_config(
            getattr(self._config, "kv_transfer_config", None)
        )
        meta = offcfg.build_lmcache_metadata(self._config, cfg, world, rank)

        # One flat entry, packed on the tier's own `lmc-state` thread. Sized to
        # the entry rather than shared with the KV staging buffer, which is
        # sized in LMCache chunks and is routinely an order of magnitude smaller.
        gpu_connector = self._engine.gpu_connector
        staged = StagedTransfer(
            gpu_connector.device,
            staging_buffer_bytes=entry_bytes,
            release_after_transfer=gpu_connector.release_gpu_staging_after_transfer,
        )
        codec = StateByteCodec(
            backend,
            staged,
            entry_bytes,
            model_name=meta.model_name,
            world_size=world,
            worker_id=rank,
            layout_id=spec.layout_id,
            max_cache_bytes=state_tier_cpu_entries(spec, self._config) * entry_bytes,
        )
        # Share the allocator, but cap state retention separately so old
        # checkpoints cannot consume nearly the whole paged-KV CPU pool.
        codec.bind_storage_manager(self._engine.storage_manager)
        return codec

    def _log_state_tier_up(self, codec, entry_bytes: int, rank: int, layout_id: str):
        logger.info(
            "kimi_k3 offload: state tier up, entry=%.2f MiB rank=%d, "
            "sharing the paged-KV CPU pool, max_state_entries=%d, layout=%s",
            entry_bytes / (1 << 20),
            rank,
            codec._max_entries,
            layout_id,
        )

    def _state_abandon_window_s(self) -> float:
        """LMCache's own save-abandon timeout, the engine reconcilers' clock."""
        return offload_save_abandon_timeout_s()


class KimiK3OffloadScheduler(K3StateTierSchedulerMixin, DenseOffloadScheduler):
    """Scheduler side: dense KV, plus the state tier's load queue and the
    save-stall guard that keeps a stopped backend from stopping the engine.

    Inherits `StateOffloadFace` (through `K3StateTierSchedulerMixin`) -- an
    offload scheduler that hosts the KDA state tier -- so routing can select it
    with `isinstance` rather than probing for a method the delegating shell
    defines on every layout (see `StateOffloadFace` and the shell's
    `has_state_tier`)."""

    _supports_early_block_release = False

    def __init__(self, config) -> None:
        super().__init__(config)
        self._init_state_tier_scheduler()
        # A finished request whose save is queued keeps its blocks pinned
        # (`should_defer_free`), so the queue depth is also how much of the pool
        # a slow backend can hold. Same knob and default the DSV4 layout bounds
        # its worker queue with, read from the other end. The default scales
        # with the pipeline depth only for a layout whose state tier spans the
        # stages; only that one has been run with the scaled default under PP.
        pp_size = int(getattr(config, "pipeline_parallel_size", 1) or 1)
        if not state_tier_spans_pipeline(offcfg.select_offload_layout(config)):
            pp_size = 1
        self._max_pending_saves = max_pending_saves(
            getattr(config, "kv_transfer_config", None) or {},
            envs.OFFLOAD_COPY_WORKERS,
            pp_size=pp_size,
        )
        self._save_inflight_since: dict[object, float] = {}
        self._save_stalled = False
        self._warned_save_stalled = False

    def build_connector_meta(self) -> LMCacheOffloadMetadata:
        self._refresh_save_stall()
        return super().build_connector_meta()

    def _may_emit_save(self) -> bool:
        """Nothing new goes out while the backend is stalled, and never more
        than `OFFLOAD_MAX_PENDING_SAVES` requests pinned at once."""
        return (
            not self._save_stalled
            and len(self._save_inflight) < self._max_pending_saves
        )

    # -- save stall --------------------------------------------------------
    def _refresh_save_stall(self) -> None:
        """Decide whether the save path has stopped draining.

        Ages are tracked off `_save_inflight` rather than stamped at emission,
        so this needs no hook inside the base class's save loop.
        """
        now = time.monotonic()
        # A long prefill can emit many consecutive saves for the same request.
        # Age the exact operation, not the request across completed generations.
        inflight = set(self._save_inflight.values())
        for operation in inflight - set(self._save_inflight_since):
            self._save_inflight_since[operation] = now
        for operation in set(self._save_inflight_since) - inflight:
            del self._save_inflight_since[operation]
        if not self._save_inflight_since:
            if self._save_stalled:
                logger.info("kimi_k3 offload: save path draining again")
            self._save_stalled = False
            self._warned_save_stalled = False
            return
        oldest = min(self._save_inflight_since.values())
        self._save_stalled = (now - oldest) > save_stall_seconds()
        if self._save_stalled and not self._warned_save_stalled:
            self._warned_save_stalled = True
            logger.warning(
                "kimi_k3 offload: no save completed in %.0fs (%d in flight); "
                "releasing the blocks of requests whose save was never sent.",
                now - oldest,
                len(self._save_inflight),
            )

    def abandon_save(self, req_id) -> None:
        """Drop a reclaimed save, then recompute the stall latch.

        K3 ages saves off `_save_inflight` (`_refresh_save_stall`). Once the
        base drops the inflight entry, re-run the refresh so the age index sheds
        the abandoned sid (its `_save_inflight_since` sweep) and the stall latch
        clears -- otherwise `_save_stalled` stays stuck True on a save that is
        already gone.
        """
        super().abandon_save(req_id)
        self._refresh_save_stall()

    def _save_is_stall_escaped(self, seq) -> bool:
        """Whether a stalled, never-dispatched save lets these blocks go free.

        A save already handed out is reading these blocks, so freeing them would
        let the next request write into them mid-transfer and index the result
        under this prefix's hash. One never handed out has no reader, and holding
        it is what turns a stopped backend into a stopped engine.

        The handed-out save is left to `Scheduler._reconcile_stalled_deferred_saves`,
        on a longer clock tied to LMCache's force-unpin window. Neither subsumes
        the other: this asks whether the backend ever took the save, that whether
        it ever answered.
        """
        sid = str(seq.id)
        return (
            self._save_stalled
            and sid not in self._save_inflight
            and self._has_pending_save(seq)
        )

    def should_defer_free(self, seq) -> bool:
        """Pure query: base behaviour, plus the stall escape.

        An active load is checked *first*: the escape must not override the base
        holding blocks under a live load, or releasing mid-load is
        free-while-writing corruption (a stalled-save request can still have one).

        Predicate only -- `_is_preemptable`/`_maybe_release_deferred` probe it, so
        it must not mutate. The `_save_tracker` cleanup the escape needs on the
        preempt free is done by `release_stalled_save`; the finished path pops
        the tracker in `request_finished` (its `not should_defer_free` guard
        reads False here).
        """
        if self._has_active_load(seq):
            return True
        if self._save_is_stall_escaped(seq):
            return False
        return super().should_defer_free(seq)

    def release_stalled_save(self, seq) -> None:
        """Drop the tracker for a stall-escaped save whose blocks are being freed.

        The mutator half of the escape in `should_defer_free`. The scheduler
        calls this at `preempt`'s `block_manager.deallocate`, which runs no
        `request_finished`, so nothing else removes this sid. Left in, the save
        loop would later (once the stall clears) emit a save reading a now-freed,
        possibly-reused `block_table` -- silent cross-prefix corruption, as the
        loop does not re-check liveness. Dropping the save is intended (this KV
        goes un-offloaded rather than wedging the engine); guarded by the same
        escape predicate so a non-stalled save is never dropped.
        """
        if self._save_is_stall_escaped(seq):
            self._save_tracker.pop(str(seq.id), None)


__all__ = [
    "STATE_INDEX_CHANNEL",
    "STATE_LOAD_DISPOSITION_CHANNEL",
    "STATE_SOURCE_CHANNEL",
    "STATE_TOUCH_CHANNEL",
    "STATE_TOUCH_REFRESH_CHANNEL",
    "KimiK3OffloadConnector",
    "KimiK3OffloadScheduler",
    "save_stall_seconds",
]
