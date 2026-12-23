# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Public ``lmcache_offload`` connector selection and delegation shell.

The public connector name stays stable while the implementation is selected on
both the scheduler and worker from configuration alone:

* ``dense`` stores ordinary token-indexed KV chunks;
* ``hybrid`` stores DSV4 compressed PAGE chunks plus complete SLOT sidecars;
* ``kimi_k3`` stores dense MLA KV plus a KDA per-request state tier;
* ``qwen`` stores dense MHA KV plus a GDN page-image state tier, by
  subclassing the ``kimi_k3`` connector;
* ``m3`` stores MiniMax-M3 PAGE-only KV including the NSA index cache.

``save_policy: lazy`` (`lazy_save`) runs on the ``dense`` and ``m3`` layouts,
whose scheduler is the dense one, and picks its classes on both sides.

Keeping selection config-only is important because the scheduler process does
not have access to the worker's transfer tensors.
"""

from __future__ import annotations

import logging
import time

from atom.kv_transfer.disaggregation.base import (
    KVConnectorBase,
    KVConnectorSchedulerBase,
)
from atom.kv_transfer.offload._offload_common import StateOffloadFace
from atom.kv_transfer.offload.config import lmcache_save_policy, select_offload_layout
from atom.utils import envs

logger = logging.getLogger("atom")


def select_variant(config) -> str:
    """Return the offload family selected for ``config``."""

    return select_offload_layout(config)


def _in_process_variant(config) -> str:
    """The family this in-process shell serves; ``dsv41`` it never does.

    DeepSeek-V4.1's checkpoints restore only through the MP server's PAGE
    units, and the dense codec would restore KV over a window ring it does
    not carry.
    """
    variant = select_variant(config)
    if variant == "dsv41":
        raise ValueError(
            "DeepSeek-V4.1 offload runs only on the LMCache MP server: use the "
            "lmcache_mp connector"
        )
    return variant


def _in_process_policy(config, variant: str) -> str:
    """The ``save_policy``, refused where lazy saves are not supported."""
    policy = lmcache_save_policy(getattr(config, "kv_transfer_config", None))
    if policy == "lazy" and variant not in ("dense", "m3"):
        raise ValueError(
            f"lmcache_offload: save_policy 'lazy' does not support the "
            f"{variant!r} layout yet: a prefix hit there also needs the "
            "per-request state checkpoint at its boundary, and a demotion moves "
            "only KV pages"
        )
    return policy


def _build_worker(config):
    variant = _in_process_variant(config)
    policy = _in_process_policy(config, variant)
    logger.info("lmcache_offload: worker family=%s save_policy=%s", variant, policy)
    if variant == "hybrid":
        from atom.kv_transfer.offload.hybrid.dsv4.connector import (
            DSV4OffloadConnector,
        )

        return DSV4OffloadConnector(config)

    if variant == "kimi_k3":
        from atom.kv_transfer.offload.hybrid.kimi_k3.connector import (
            KimiK3OffloadConnector,
        )

        return KimiK3OffloadConnector(config)

    if variant == "qwen":
        from atom.kv_transfer.offload.hybrid.qwen.connector import (
            QwenOffloadConnector,
        )

        return QwenOffloadConnector(config)

    if variant == "m3":
        from atom.kv_transfer.offload.hybrid.m3.connector import (
            M3OffloadConnector,
        )

        return M3OffloadConnector(config)

    if policy == "lazy":
        from atom.kv_transfer.offload.lazy_save import LazyDenseOffloadConnector

        return LazyDenseOffloadConnector(config)

    from atom.kv_transfer.offload.dense.connector import DenseOffloadConnector

    return DenseOffloadConnector(config)


def _build_scheduler(config):
    variant = _in_process_variant(config)
    policy = _in_process_policy(config, variant)
    logger.info("lmcache_offload: scheduler family=%s save_policy=%s", variant, policy)
    if policy == "lazy":
        from atom.kv_transfer.offload.lazy_save import LazyOffloadScheduler

        return LazyOffloadScheduler(config)

    if variant == "hybrid":
        from atom.kv_transfer.offload.hybrid.dsv4.connector import (
            DSV4OffloadScheduler,
        )

        return DSV4OffloadScheduler(config)

    if variant == "kimi_k3":
        from atom.kv_transfer.offload.hybrid.kimi_k3.connector import (
            KimiK3OffloadScheduler,
        )

        return KimiK3OffloadScheduler(config)

    if variant == "qwen":
        from atom.kv_transfer.offload.hybrid.qwen.connector import (
            QwenOffloadScheduler,
        )

        return QwenOffloadScheduler(config)

    if variant == "m3":
        from atom.kv_transfer.offload.hybrid.m3.connector import (
            M3OffloadScheduler,
        )

        return M3OffloadScheduler(config)

    from atom.kv_transfer.offload.dense.connector import DenseOffloadScheduler

    return DenseOffloadScheduler(config)


class LMCacheOffloadConnector(KVConnectorBase):
    """Worker-side shell delegating to the selected implementation."""

    is_producer = False

    def __init__(self, config) -> None:
        self._impl = _build_worker(config)
        # ATOM_OFFLOAD_DISPATCH_WARN_MS: 0 times nothing.
        self._dispatch_warn_ms = int(envs.ATOM_OFFLOAD_DISPATCH_WARN_MS)

    @property
    def _state_tier(self):
        """Expose the implementation's KDA state tier through the shell.

        `MultiConnector._adopt_state_tier` probes `_state_tier` on each
        sub-connector to find the one offload backend that built a state tier.
        Under the `multi` shell the sub IS this object, not the `kimi_k3` impl
        behind `_impl`, so without this forwarder the probe reads None on every
        member and the composite never adopts the tier that was actually built
        -- state spills silently go nowhere. The same "every probed member
        appears on the shell" contract enforced on
        `LMCacheOffloadConnectorScheduler`.
        """
        return getattr(self._impl, "_state_tier", None)

    def register_kv_caches(
        self, kv_caches, transfer_tensors=None, num_blocks=None
    ) -> None:
        self._impl.register_kv_caches(kv_caches, transfer_tensors, num_blocks)

    def start_load_kv(self, metadata) -> None:
        warn_ms = getattr(self, "_dispatch_warn_ms", 0)
        if not warn_ms:
            self._impl.start_load_kv(metadata)
            return
        # The step's forward follows this call on the same thread: a rank whose
        # dispatch is slow enters the step's collectives that much late.
        t0 = time.perf_counter()
        self._impl.start_load_kv(metadata)
        ms = (time.perf_counter() - t0) * 1e3
        if ms > warn_ms:
            logger.warning(
                "[OFFLOAD-DISPATCH] rank=%s start_load_kv took %.1f ms (> %d ms); "
                "this rank's forward starts that much late",
                getattr(self._impl, "_rank", "?"),
                ms,
                warn_ms,
            )

    def get_finished(self):
        return self._impl.get_finished()

    def get_finished_recv_blocks(self):
        return self._impl.get_finished_recv_blocks()

    def record_kv_cache_ready(self, req_ids) -> None:
        """Pass the prefill-ready event on to an impl that wants one.

        Guarded rather than a plain forward because no offload impl needs it
        now: the event exists only for the Mooncake producer's DSA index
        staging stream.
        """
        callback = getattr(self._impl, "record_kv_cache_ready", None)
        if callable(callback):
            callback(req_ids)

    def after_forward(self) -> None:
        """Pass the post-forward hook on to an impl that has one (lmcache_mp)."""
        callback = getattr(self._impl, "after_forward", None)
        if callable(callback):
            callback()

    def runs_after_forward(self) -> bool:
        """Whether `after_forward` does anything: the impl has the hook
        (`connector_runs_after_forward`)."""
        return callable(getattr(self._impl, "after_forward", None))

    def close(self) -> None:
        """Join the impl's save/load executors at worker teardown.

        `ModelRunner.exit()` resolves this through
        `getattr(connector, "close", None)` on `self.kv_connector` -- which is
        this shell. Without the forwarder that getattr returns None, so
        `OffloadWorkerMixin.close()` / `KimiK3OffloadConnector.close()` never
        run: `destroy_dist_env()` then releases the KV pool while non-daemon
        `state-store` / `state-load` / `offload-save` threads are still
        copying out of it -- use-after-free on the KV tensors, or the
        interpreter-shutdown hang `close()` exists to prevent. Every `_impl`
        defines `close` (`OffloadWorkerMixin`), so this is a plain forward, the
        same "every probed member appears on the shell" contract as `_state_tier`.
        """
        self._impl.close()


class LMCacheOffloadConnectorScheduler(KVConnectorSchedulerBase):
    """Scheduler-side shell delegating to the selected implementation.

    **Every member `Scheduler` reads off `self.kv_connector` has to appear here**,
    because `self.kv_connector` IS this object -- the implementation behind
    `_impl` is invisible from outside. A member the scheduler probes with
    `getattr(..., default)` and this class does not define does not raise; it
    silently takes the default forever, which is how `enqueue_state_stores`
    refused every state store from the day it was written. `tests/
    test_lmcache_offload_connector.py` sweeps for the gap rather than trusting
    this comment.
    """

    is_producer = False
    is_offload = True

    def __init__(self, config) -> None:
        self._impl = _build_scheduler(config)
        keep = getattr(self._impl, "keep_leases", None)
        if callable(keep):
            self.keep_leases = keep

    def bind_block_manager(self, block_manager) -> None:
        callback = getattr(self._impl, "bind_block_manager", None)
        if callable(callback):
            callback(block_manager)

    def bind_save_abandoned(self, report) -> None:
        callback = getattr(self._impl, "bind_save_abandoned", None)
        if callable(callback):
            callback(report)

    def load_lanes(self):
        # None from an impl that does not count them (DSV4's).
        callback = getattr(self._impl, "load_lanes", None)
        return callback() if callable(callback) else None

    def bind_parked_load_limit(self, limit: int) -> None:
        callback = getattr(self._impl, "bind_parked_load_limit", None)
        if callable(callback):
            callback(limit)

    def load_takes_lane(self, seq, num_hbm_tokens: int, joint=None) -> bool:
        callback = getattr(self._impl, "load_takes_lane", None)
        return (
            bool(callback(seq, num_hbm_tokens, joint)) if callable(callback) else True
        )

    def prefetch_lookups(self, seqs) -> None:
        callback = getattr(self._impl, "prefetch_lookups", None)
        if callable(callback):
            callback(seqs)

    def note_scheduled_tokens(self, scheduled_seqs, num_scheduled_tokens) -> None:
        callback = getattr(self._impl, "note_scheduled_tokens", None)
        if callable(callback):
            callback(scheduled_seqs, num_scheduled_tokens)

    def lookup_pending(self, seq) -> bool:
        return self._impl.lookup_pending(seq)

    def lookup_would_defer(self, seq) -> bool:
        return self._impl.lookup_would_defer(seq)

    def cancel_preadmission(self, seq) -> None:
        self._impl.cancel_preadmission(seq)

    def close(self) -> None:
        """Close the impl's lookup threads at scheduler teardown (the Mooncake
        Store's)."""
        self._impl.close()

    def tier_probe(self, seq, num_hbm_tokens: int) -> int:
        callback = getattr(self._impl, "tier_probe", None)
        return int(callback(seq, num_hbm_tokens)) if callable(callback) else 0

    @property
    def needs_hbm_probe_before_lookup(self) -> bool:
        return self._impl.needs_hbm_probe_before_lookup

    def can_detach_lookup(self, seq, num_hbm_tokens: int) -> bool:
        callback = getattr(self._impl, "can_detach_lookup", None)
        return bool(callback(seq, num_hbm_tokens)) if callable(callback) else False

    def detach_lookup(self, seq, num_hbm_tokens: int) -> bool:
        callback = getattr(self._impl, "detach_lookup", None)
        return bool(callback(seq, num_hbm_tokens)) if callable(callback) else False

    @property
    def has_state_tier(self) -> bool:
        """True when the selected impl actually hosts the KDA state tier.

        This shell defines the whole state face (`enqueue_state_stores`,
        `enqueue_state_loads`, `take_state_reports`,
        `take_state_source_releases`) unconditionally, delegating through
        `getattr` to `_impl` and returning the no-tier default when the impl
        does not implement a method. So method *presence on the shell* cannot
        tell a tier-hosting `kimi_k3` impl from a `dense`/`hybrid` impl that has
        none -- which is exactly how `MultiConnector._first_with`, selecting by
        attribute presence, routed every state call to a dense offload shell
        whose `_impl` silently returns the no-tier defaults. Ask the impl's
        *type* instead: only `KimiK3OffloadScheduler` inherits `StateOffloadFace`
        (see there), so the check cannot be fooled by the shell's own forwards.
        """
        return isinstance(self._impl, StateOffloadFace)

    def get_num_new_matched_tokens(self, seq):
        return self._impl.get_num_new_matched_tokens(seq)

    def update_state_after_alloc(self, seq) -> None:
        self._impl.update_state_after_alloc(seq)

    def build_connector_meta(self):
        return self._impl.build_connector_meta()

    def request_finished(self, seq) -> None:
        self._impl.request_finished(seq)

    def source_blocks_released(self, seq) -> None:
        self._impl.source_blocks_released(seq)

    def should_park_for_load_after_alloc(self, seq) -> bool:
        return self._impl.should_park_for_load_after_alloc(seq)

    def should_defer_free(self, seq) -> bool:
        return self._impl.should_defer_free(seq)

    def send_finished(self, req_id) -> None:
        self._impl.send_finished(req_id)

    def protected_block_ids(self, seq):
        callback = getattr(self._impl, "protected_block_ids", None)
        return callback(seq) if callback is not None else None

    def can_partially_deallocate_state(self, seq) -> bool:
        callback = getattr(self._impl, "can_partially_deallocate_state", None)
        return callable(callback) and callback(seq) is True

    def activate_block_leases(self, seq, block_ids) -> None:
        callback = getattr(self._impl, "activate_block_leases", None)
        if callback is not None:
            callback(seq, block_ids)

    def take_source_safe_releases(self):
        callback = getattr(self._impl, "take_source_safe_releases", None)
        return callback() if callback is not None else []

    def reclaim_stale_leases(self, timeout_s: float):
        callback = getattr(self._impl, "reclaim_stale_leases", None)
        return callback(timeout_s) if callback is not None else []

    def record_early_release(self, count: int) -> None:
        callback = getattr(self._impl, "record_early_release", None)
        if callback is not None:
            callback(count)

    def connector_completion(self, completion):
        callback = getattr(self._impl, "connector_completion", None)
        return callback(completion) if callback is not None else False

    def release_stalled_save(self, seq) -> None:
        # Plain forward, not getattr-guarded: OffloadSchedulerMixin declares the
        # save/load lifecycle abstract, so every _impl defines all six methods or
        # fails at construction. A guard here would silently swallow a genuinely
        # missing forwarder -- the exact failure mode the abstract contract exists
        # to make loud.
        self._impl.release_stalled_save(seq)

    def has_pending_work(self) -> bool:
        return self._impl.has_pending_work()

    def save_finished(self, req_id) -> None:
        self._impl.save_finished(req_id)

    def abandon_save(self, req_id) -> None:
        self._impl.abandon_save(req_id)

    def load_failed(self, req_id):
        return self._impl.load_failed(req_id)

    def adjust_prefill_chunk_after_alloc(self, seq, chunk):
        callback = getattr(self._impl, "adjust_prefill_chunk_after_alloc", None)
        return callback(seq, chunk) if callback is not None else chunk

    def should_park_partial_prefill_for_load(self, seq) -> bool:
        callback = getattr(self._impl, "should_park_partial_prefill_for_load", None)
        return callback(seq) if callback is not None else False

    def cancel_pending_load(self, seq) -> None:
        # Plain forward: the lifecycle contract (see release_stalled_save)
        # guarantees every _impl defines this.
        self._impl.cancel_pending_load(seq)

    def load_finished(self, req_id):
        # Plain forward: guaranteed by the abstract lifecycle contract.
        return self._impl.load_finished(req_id)

    def process_completions(self, output):
        return self._impl.process_completions(output)

    def enqueue_state_loads(self, loads) -> bool:
        callback = getattr(self._impl, "enqueue_state_loads", None)
        return bool(callback(loads)) if callback is not None else False

    def enqueue_state_stores(self, stores) -> bool:
        callback = getattr(self._impl, "enqueue_state_stores", None)
        return bool(callback(stores)) if callback is not None else False

    def enqueue_state_touches(self, hashes) -> bool:
        """State touches for the impl; False when it carries none."""
        callback = getattr(self._impl, "enqueue_state_touches", None)
        return bool(callback(hashes)) if callback is not None else False

    def take_state_touch_verdicts(self) -> dict:
        """`{hash: resident}` for touches that reached quorum."""
        callback = getattr(self._impl, "take_state_touch_verdicts", None)
        return callback() if callback is not None else {}

    def take_state_reports(self):
        # Contract is a 2-tuple (indexed, failed) -- matched by the kimi_k3 impl
        # and by the sole caller `indexed, failed = take()` in
        # scheduler._update_from_kv_xfer_finished. The no-tier fallback returned
        # a 3-tuple, so any offload variant whose _impl lacks take_state_reports
        # (e.g. dense/hybrid non-k3) but still exposes state_offload crashed the
        # engine mid-run with "too many values to unpack (expected 2)", wedging
        # all TP workers on the next collective. Return the 2-tuple empty set.
        callback = getattr(self._impl, "take_state_reports", None)
        return callback() if callback is not None else (set(), set())

    def take_state_load_survived(self) -> set:
        """Requests whose state bytes outlived a failed joint load.

        `Scheduler._update_from_kv_xfer_finished` reads this off the SHELL, so
        without the forwarder the `getattr(..., None)` default won and every
        survivor settled as a failure -- forgetting a hash whose bytes are
        present, which is the opposite of what the channel exists to do. An
        impl that does not advertise the channel survives nothing.
        """
        callback = getattr(self._impl, "take_state_load_survived", None)
        return callback() if callback is not None else set()

    def take_state_source_releases(self) -> set:
        """Stores whose PAGE units the GPU has finished reading.

        Its own forwarder rather than a third element of `take_state_reports`,
        for the reason recorded above: that tuple's arity is a contract with
        the caller, and widening it is exactly the change that wedged the pool
        once already. An impl without a state tier releases nothing.
        """
        callback = getattr(self._impl, "take_state_source_releases", None)
        return callback() if callback is not None else set()

    def waits_for_transfer_report(self, seq) -> bool:
        # In-process offload proves its copies finished, so the engine's
        # clock-based reclaim applies unless the impl says otherwise.
        callback = getattr(self._impl, "waits_for_transfer_report", None)
        return bool(callback(seq)) if callback is not None else False

    def save_abandon_timeout_s(self) -> float:
        # Plain forward: the abstract lifecycle contract guarantees every _impl
        # defines this (concrete on OffloadSchedulerMixin). The scheduler sources
        # the reclaim window from the connector because it is LMCache knowledge.
        return self._impl.save_abandon_timeout_s()

    @property
    def max_pending_saves(self) -> int | None:
        """The state leg's running-plus-queued save bound, read off the impl.

        `Scheduler._state_store_pending_cap` reads this off `self.kv_connector`
        -- which is this shell -- so it must appear here rather than only on the
        `_impl`, or the scheduler falls back to the bare env default of 2.
        """
        return getattr(self._impl, "max_pending_saves", None)

    def get_statistics(self) -> dict[str, int]:
        return self._impl.get_statistics()


__all__ = [
    "LMCacheOffloadConnector",
    "LMCacheOffloadConnectorScheduler",
    "select_variant",
]
