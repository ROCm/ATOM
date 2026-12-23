"""Snapshot cache, metric collection and Prometheus rendering.

Legacy state metrics use engine snapshots. Event observations are exported by
the native Prometheus client, using multiprocess storage in server launches.
"""

from __future__ import annotations

import asyncio
import copy
import gc
import threading
import time
from collections.abc import Callable, Iterable
from contextvars import ContextVar
from typing import Any

from prometheus_client import CollectorRegistry, generate_latest
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily
from prometheus_client.exposition import CONTENT_TYPE_LATEST

from atom.model_engine.dp_routing.share_cache import ShareCacheRouter

Snapshot = dict[str, Any]
SnapshotState = tuple[Snapshot, int, float]

# The offload tiers' load lanes under a bound on parked loads
# (`ChunkedOffloadSchedulerBase.get_statistics`, keys `load_lanes_*`): the
# metric, its type and its key in the snapshot's offload statistics. The
# cumulative ones are milliseconds or counts since start; difference two
# scrapes for a window.
LOAD_LANE_SERIES = (
    (
        GaugeMetricFamily,
        (
            "Requests holding a load lane now, counted against the bound on parked "
            "loads (ATOM_MAX_PARKED_LOADS); holds presumed lost are not counted."
        ),
        "load_lanes_in_flight",
    ),
    (
        GaugeMetricFamily,
        "The bound on parked loads the scheduler admits to; 0 when none is bound.",
        "load_lanes_limit",
    ),
    (
        GaugeMetricFamily,
        "KV blocks owned by the requests holding a load lane now.",
        "load_lanes_blocks",
    ),
    (
        GaugeMetricFamily,
        "Longest load-lane hold that ended, in milliseconds.",
        "load_lanes_hold_max_ms",
    ),
    (
        CounterMetricFamily,
        (
            "Milliseconds the load lanes were sampled over: the denominator of "
            "held_ms, full_ms and blocks_ms."
        ),
        "load_lanes_sampled_ms",
    ),
    (
        CounterMetricFamily,
        "Lane-milliseconds held; over sampled_ms, the lanes held on average.",
        "load_lanes_held_ms",
    ),
    (
        CounterMetricFamily,
        "Milliseconds the held lanes were at the bound (the gate closed).",
        "load_lanes_full_ms",
    ),
    (
        CounterMetricFamily,
        (
            "Block-milliseconds owned by the lanes' holders; over sampled_ms, "
            "their KV blocks on average."
        ),
        "load_lanes_blocks_ms",
    ),
    (
        CounterMetricFamily,
        "Load-lane holds that ended.",
        "load_lanes_hold_n",
    ),
    (
        CounterMetricFamily,
        "Milliseconds of the load-lane holds that ended; over hold_n, the mean hold.",
        "load_lanes_hold_ms",
    ),
    (
        CounterMetricFamily,
        (
            "Load-lane holds presumed lost: held past the stale mark without a "
            "terminal report from every PP stage, then no longer counted."
        ),
        "load_lanes_stale",
    ),
    (
        CounterMetricFamily,
        (
            "Of those, holds that ended after all (a late report or a cancel): "
            "stale minus stale_ended were never seen to end."
        ),
        "load_lanes_stale_ended",
    ),
)


class _AtomMetricsCollector:
    def __init__(self, exporter: AtomMetricsExporter):
        self._exporter = exporter

    def describe(self):
        # Reserve all original families, including data-dependent label sets,
        # without reading the runtime snapshot or live process state.
        return self._collect(None)

    def collect(self) -> Iterable[GaugeMetricFamily | CounterMetricFamily]:
        return self._collect(self._exporter.read())

    def _collect(
        self, state: SnapshotState | None
    ) -> Iterable[GaugeMetricFamily | CounterMetricFamily]:
        describe = state is None
        snapshot, refresh_errors, last_refresh = ({}, 0, 0.0) if describe else state
        available = bool(snapshot.get("enabled", False))

        metric = GaugeMetricFamily(
            "atom:metrics_snapshot_available",
            "Whether a runtime metrics snapshot has been collected successfully.",
        )
        metric.add_metric([], float(available))
        yield metric

        metric = CounterMetricFamily(
            "atom:metrics_refresh_errors",
            "Number of failed runtime metrics refreshes.",
        )
        metric.add_metric([], float(refresh_errors))
        yield metric

        metric = GaugeMetricFamily(
            "atom:metrics_last_refresh_timestamp_seconds",
            "Unix timestamp of the last successful runtime metrics refresh.",
        )
        metric.add_metric([], last_refresh)
        yield metric

        # Read live rather than from the snapshot: the snapshot is refreshed by
        # the engine, and a stream starved by the engine is exactly the case
        # where that refresh may also be late. This one is answered by the
        # event loop that is serving the stalled request.
        metric = GaugeMetricFamily(
            "atom:stream_longest_silence_seconds",
            "Seconds the most starved in-flight SSE stream has gone without a "
            "chunk. Zero when none is waiting. Non-zero and growing is a "
            "response that has stopped delivering while the client waits.",
        )
        metric.add_metric([], 0.0 if describe else self._exporter.stream_silence())
        yield metric

        gauges = (
            (
                "atom:requests_running",
                "Number of requests currently running across data-parallel ranks.",
                snapshot.get("requests_running", 0),
            ),
            (
                "atom:requests_waiting",
                "Number of requests waiting across data-parallel ranks.",
                snapshot.get("requests_waiting", 0),
            ),
            (
                "atom:requests_parked_kv_load",
                "Number of requests parked for an external KV load.",
                snapshot.get("requests_parked_kv_load", 0),
            ),
            (
                "atom:requests_partial_prefill",
                "Number of requests currently in chunked prefill.",
                snapshot.get("requests_partial_prefill", 0),
            ),
            (
                "atom:kv_cache_blocks_used",
                "Number of allocated KV-cache blocks.",
                snapshot.get("kv_blocks_used", 0),
            ),
            (
                "atom:kv_cache_blocks_free",
                "Number of free KV-cache blocks.",
                snapshot.get("kv_blocks_free", 0),
            ),
            (
                "atom:kv_cache_blocks_total",
                "Total number of KV-cache blocks.",
                snapshot.get("kv_blocks_total", 0),
            ),
            (
                "atom:kv_cache_blocks_indexed",
                "Number of KV-cache blocks reachable by prefix hash.",
                snapshot.get("kv_blocks_indexed", 0),
            ),
            (
                "atom:kv_cache_usage_ratio",
                "Fraction of KV-cache blocks currently allocated.",
                snapshot.get("kv_cache_usage_ratio", 0),
            ),
            (
                "atom:requests_deferred_free",
                "Finished or aborted requests held whole until every connector releases them: a P/D decode pull, a whole-request offload save, or a load still writing into their blocks. Early-release offload leases are excluded.",
                snapshot.get("requests_deferred_free", 0),
            ),
            (
                "atom:kv_cache_blocks_deferred_free",
                "Physical KV blocks of finished or aborted requests held whole until every connector releases them: a P/D decode pull, a whole-request offload save, or a load still writing into their blocks. Early-release offload leases are excluded. Shared prefix blocks are counted once.",
                snapshot.get("kv_blocks_deferred_free", 0),
            ),
        )
        for name, documentation, value in gauges:
            metric = GaugeMetricFamily(name, documentation)
            metric.add_metric([], float(value))
            yield metric

        for name, documentation, value in (
            (
                "atom:requests_finished",
                "Number of requests completed by the scheduler.",
                snapshot.get("requests_finished", 0),
            ),
            (
                "atom:prompt_tokens",
                "Number of prompt tokens in completed requests.",
                snapshot.get("prompt_tokens", 0),
            ),
            (
                "atom:generation_tokens",
                "Number of generated tokens in completed requests.",
                snapshot.get("generation_tokens", 0),
            ),
            (
                "atom:preemptions",
                "Number of scheduler preemptions.",
                snapshot.get("preemptions", 0),
            ),
        ):
            metric = CounterMetricFamily(name, documentation)
            metric.add_metric([], float(value))
            yield metric

        dp_router = snapshot.get("dp_router", {})
        for key, documentation in ShareCacheRouter.DECISIONS.items():
            name = "atom:dp_" + key.removesuffix("_total")
            metric = CounterMetricFamily(name, documentation)
            metric.add_metric([], float(dp_router.get(key, 0)))
            yield metric
        for name, documentation, value in (
            (
                "atom:dp_affinity_new",
                (
                    "Number of new sticky DP sessions assigned to a load-aware "
                    "cache owner."
                ),
                dp_router.get("affinity_new_total", 0),
            ),
            (
                "atom:dp_affinity_owner_hit",
                "Number of requests routed to an existing session cache owner.",
                dp_router.get("affinity_owner_hit_total", 0),
            ),
            (
                "atom:dp_affinity_spill",
                (
                    "Number of existing sessions moved off their cache owner; "
                    "strict affinity keeps this zero."
                ),
                dp_router.get("affinity_spill_total", 0),
            ),
            (
                "atom:dp_affinity_moved",
                (
                    "Number of P/D decode sessions moved to the lightest DP rank "
                    "past the load margin or ATOM_DP_HINT_LOAD_SLACK; their "
                    "prompt is pushed whole."
                ),
                dp_router.get("affinity_moved_total", 0),
            ),
            (
                "atom:dp_affinity_parent_ignored",
                (
                    "Number of new child sessions independently placed instead of "
                    "inheriting a parent owner."
                ),
                dp_router.get("affinity_parent_ignored_total", 0),
            ),
            (
                "atom:dp_route_explicit",
                "Number of requests routed by an explicit data-parallel rank.",
                dp_router.get("explicit_total", 0),
            ),
            (
                "atom:dp_route_explicit_overridden",
                (
                    "Number of requests with an explicit data-parallel rank that "
                    "ATOM_DP_HINT_LOAD_SLACK or ATOM_DP_BALANCE_NEW_SESSIONS "
                    "placed on another rank."
                ),
                dp_router.get("explicit_overridden_total", 0),
            ),
            (
                "atom:dp_new_session_hint_differed",
                (
                    "Number of new P/D decode sessions placed by the decode's "
                    "load on another rank than the router's explicit rank."
                ),
                dp_router.get("new_session_hint_differed_total", 0),
            ),
            (
                "atom:dp_owner_hint_differed",
                (
                    "Number of P/D decode session turns kept on their owner "
                    "rank against another explicit rank from the router."
                ),
                dp_router.get("owner_hint_differed_total", 0),
            ),
            (
                "atom:dp_route_load_balanced",
                (
                    "Number of sessionless requests placed by round_robin, "
                    "least_requests or least_tokens (not by the offline "
                    "backpressure pool). 0 under prefix_spread, whose placements "
                    "are atom:dp_prefix_route."
                ),
                dp_router.get("load_balanced_total", 0),
            ),
        ):
            metric = CounterMetricFamily(name, documentation)
            metric.add_metric([], float(value))
            yield metric

        decisions = dp_router.get("prefix_route")
        if decisions is not None:
            # Present only under `--dp-load-balance prefix_spread`.
            routed = CounterMetricFamily(
                "atom:dp_prefix_route",
                "Prefix-spread placement decisions (not completed loads): owner "
                "(kept on the rank holding the prefix), moved (placed on another "
                "rank; where the tier holds the prefix and admission finds KV "
                "for it, that rank restores it there) or cold (no known prefix).",
                labels=["decision"],
            )
            for label, value in decisions.items():
                routed.add_metric([label], float(value))
            yield routed
            moved_tokens = CounterMetricFamily(
                "atom:dp_prefix_moved_tokens",
                "Prefix tokens credited to moved prefix-spread requests at "
                "placement (an estimate, not completed restores).",
            )
            moved_tokens.add_metric([], float(dp_router["prefix_moved_tokens"]))
            yield moved_tokens

        index = dp_router.get("prefix_index")
        if index is not None:
            # Prefix-index budget path (`prefix_spread`): shows whether eviction
            # ever ran and how much history it shed.
            events = CounterMetricFamily(
                "atom:dp_prefix_index_events",
                "Prefix-spread index budget events: tail_trim (an old history "
                "shortened from its tail), leaf_evict (an old history dropped "
                "whole), over_budget (budget checks that found the index over "
                "budget), blocked (still over budget after eviction ran out of "
                "evictable history: only still-prefilling edges and their "
                "ancestors were left).",
                labels=["event"],
            )
            for label, key in (
                ("tail_trim", "tail_trim_total"),
                ("leaf_evict", "leaf_evict_total"),
                ("over_budget", "over_budget_total"),
                ("blocked", "trim_blocked_total"),
            ):
                events.add_metric([label], float(index[key]))
            yield events
            shed = CounterMetricFamily(
                "atom:dp_prefix_index_evicted_tokens",
                "Prompt tokens of prefix history shed by the index budget, by "
                "kind: tail_trim (cut from a leaf's tail) or leaf_evict (a whole "
                "leaf).",
                labels=["kind"],
            )
            shed.add_metric(["tail_trim"], float(index["tail_trim_tokens_total"]))
            shed.add_metric(["leaf_evict"], float(index["leaf_evict_tokens_total"]))
            yield shed
            indexed = GaugeMetricFamily(
                "atom:dp_prefix_index_tokens",
                "Prompt tokens currently held by the prefix-spread index "
                "(unique edges, not per-rank holders).",
            )
            indexed.add_metric([], float(index["indexed_tokens"]))
            yield indexed

        metric = CounterMetricFamily(
            "atom:dp_requests_routed",
            "Cumulative requests routed to each data-parallel rank.",
            labels=["rank"],
        )
        for rank, value in enumerate(dp_router.get("requests_per_rank", [])):
            metric.add_metric([str(rank)], float(value))
        yield metric

        for name, documentation, values in (
            (
                "atom:dp_inflight_requests",
                "Current in-flight requests charged to each data-parallel rank.",
                dp_router.get("inflight_requests_per_rank", []),
            ),
            (
                "atom:dp_queued_prefill_tokens",
                (
                    "Current estimated uncached prefill-token debt per "
                    "data-parallel rank; later sticky turns charge only positive "
                    "prompt growth."
                ),
                dp_router.get("queued_prefill_tokens_per_rank", []),
            ),
            (
                "atom:dp_sessions",
                "Sticky sessions currently owned by each data-parallel rank.",
                dp_router.get("session_count_per_rank", []),
            ),
            (
                "atom:dp_inflight_context_tokens",
                (
                    "Context tokens of the in-flight requests on each "
                    "data-parallel rank (P/D decode balance only)."
                ),
                dp_router.get("inflight_context_tokens_per_rank", []),
            ),
        ):
            metric = GaugeMetricFamily(name, documentation, labels=["rank"])
            for rank, value in enumerate(values):
                metric.add_metric([str(rank)], float(value))
            yield metric

        cache = snapshot.get("cache", {})
        cache_counters = (
            (
                "atom:prefix_cache_requests",
                "Number of prefill requests observed by prefix-cache accounting.",
                cache.get("requests", 0),
            ),
            (
                "atom:prefix_cache_cached_tokens",
                "Number of prompt tokens served from the admitted prefix cache.",
                cache.get("cached_tokens", 0),
            ),
            (
                "atom:prefix_cache_compressed_tokens",
                "Number of tokens matched by the compressed-prefix index.",
                cache.get("compressed_tokens", 0),
            ),
            (
                "atom:prefix_cache_full_tokens",
                "Number of prompt tokens considered by prefix-cache accounting.",
                cache.get("full_tokens", 0),
            ),
            (
                "atom:prefix_cache_wanted_tokens",
                "Number of reusable tokens wanted after checkpoint gates.",
                cache.get("wanted_tokens", 0),
            ),
            (
                "atom:prefix_cache_checkpoints_kept",
                "Number of prefix-cache checkpoints kept.",
                cache.get("checkpoints_kept", 0),
            ),
            (
                "atom:prefix_cache_checkpoints_dropped",
                "Number of prefix-cache checkpoints dropped.",
                cache.get("checkpoints_dropped", 0),
            ),
            (
                "atom:prefix_cache_checkpoints_evicted",
                "Number of prefix-cache checkpoints evicted.",
                cache.get("checkpoints_evicted", 0),
            ),
            (
                "atom:prefix_cache_checkpoints_orphaned",
                "Number of prefix-cache checkpoints orphaned.",
                cache.get("checkpoints_orphaned", 0),
            ),
        )
        for name, documentation, value in cache_counters:
            metric = CounterMetricFamily(name, documentation)
            metric.add_metric([], float(value))
            yield metric

        for name, documentation, value in (
            (
                "atom:prefix_cache_hit_ratio",
                "Admitted prefix-cache token hit ratio.",
                cache.get("hit", 0),
            ),
            (
                "atom:prefix_cache_compressed_hit_ratio",
                "Compressed-prefix token hit ratio before state gates.",
                cache.get("compressed_hit", 0),
            ),
            (
                "atom:prefix_cache_lost_to_checkpoint_ratio",
                "Reusable-token ratio lost because a checkpoint was unavailable.",
                cache.get("lost_to_checkpoint", 0),
            ),
            (
                "atom:prefix_cache_lost_unrecoverable_ratio",
                "Reusable-token ratio not recoverable by checkpointing.",
                cache.get("lost_unrecoverable", 0),
            ),
        ):
            metric = GaugeMetricFamily(name, documentation)
            metric.add_metric([], float(value))
            yield metric

        offload = snapshot.get("offload", {})
        for name, documentation, value in (
            (
                "atom:lmcache_load_requests",
                "Number of completed LMCache load operations.",
                offload.get("load_requests", 0),
            ),
            (
                "atom:lmcache_loaded_tokens",
                "Number of tokens loaded from LMCache.",
                offload.get("loaded_tokens", 0),
            ),
            (
                "atom:lmcache_load_failures",
                "Number of failed LMCache load operations.",
                offload.get("load_failures", 0),
            ),
            (
                "atom:lmcache_save_requests",
                "Number of completed LMCache save operations.",
                offload.get("save_requests", 0),
            ),
            (
                "atom:lmcache_saved_tokens",
                "Number of tokens saved to LMCache.",
                offload.get("saved_tokens", 0),
            ),
            (
                "atom:lmcache_lazy_evicted_unsaved_blocks",
                "Lazy policy: unsaved blocks HBM evicted with no clean block left.",
                offload.get("lazy_evicted_unsaved", 0),
            ),
            (
                "atom:lmcache_lazy_demotions_failed",
                "Lazy policy: demotions the CPU tier refused or failed.",
                offload.get("lazy_demotions_failed", 0),
            ),
        ):
            metric = CounterMetricFamily(name, documentation)
            metric.add_metric([], float(value))
            yield metric

        for name, documentation, value in (
            (
                "atom:lmcache_loads_pending",
                "Number of LMCache loads currently in flight.",
                offload.get("loads_pending", 0),
            ),
            (
                "atom:lmcache_saves_pending",
                "Number of LMCache saves currently in flight.",
                offload.get("saves_pending", 0),
            ),
            (
                "atom:lmcache_lazy_held_blocks",
                "Lazy policy: unsaved free blocks held back from HBM eviction.",
                offload.get("lazy_held_blocks", 0),
            ),
            (
                "atom:lmcache_lookup_pinned_tokens",
                "Tier tokens pinned by lookups whose load is not dispatched yet.",
                offload.get("lookup_pinned_tokens", 0),
            ),
        ):
            metric = GaugeMetricFamily(name, documentation)
            metric.add_metric([], float(value))
            yield metric

        # The load lanes a bound on parked loads counts (`ATOM_MAX_PARKED_LOADS`),
        # under the names `[OFFLOAD-PERF]` prints; all 0 where none is bound.
        for family, documentation, key in LOAD_LANE_SERIES:
            metric = family(f"atom:{key}", documentation)
            metric.add_metric([], float(offload.get(key, 0)))
            yield metric

        mtp = snapshot.get("mtp", {})
        for name, documentation, value in (
            (
                "atom:mtp_draft_tokens",
                "Number of speculative draft tokens considered.",
                mtp.get("total_draft_tokens", 0),
            ),
            (
                "atom:mtp_accepted_tokens",
                "Number of accepted speculative bonus tokens.",
                mtp.get("total_accepted_tokens", 0),
            ),
        ):
            metric = CounterMetricFamily(name, documentation)
            metric.add_metric([], float(value))
            yield metric

        for name, documentation, value in (
            (
                "atom:mtp_acceptance_rate",
                "Fraction of speculative draft tokens accepted.",
                mtp.get("acceptance_rate", 0),
            ),
            (
                "atom:mtp_average_tokens_per_forward",
                "Average emitted tokens per speculative decode forward.",
                mtp.get("average_tokens_per_forward", 0),
            ),
        ):
            metric = GaugeMetricFamily(name, documentation)
            metric.add_metric([], float(value))
            yield metric

        distribution = CounterMetricFamily(
            "atom:mtp_decode_steps",
            "Number of speculative decode steps by accepted bonus-token count.",
            labels=["accepted_tokens"],
        )
        for accepted, steps in sorted(mtp.get("distribution", {}).items()):
            distribution.add_metric([str(accepted)], float(steps))
        yield distribution

        ranks = snapshot.get("scheduler_metrics", [])
        for name, help_text, key, states in (
            (
                "atom:scheduler_requests",
                "Requests by scheduler state; waiting excludes KV waits.",
                None,
                ("running", "waiting", "waiting_kv"),
            ),
            (
                "atom:scheduler_kv_cache_blocks",
                "KV block pool by state; used + evictable + vacant = total.",
                "kv_blocks",
                ("used", "evictable", "vacant", "total"),
            ),
        ):
            metric = GaugeMetricFamily(
                name, help_text, labels=["dp_rank", "engine_role", "state"]
            )
            for rank in ranks:
                values = rank if key is None else rank.get(key, {})
                for queue_state in states:
                    if queue_state in values:
                        metric.add_metric(
                            [str(rank["dp_rank"]), rank["engine_role"], queue_state],
                            values[queue_state],
                        )
            yield metric

        pending = GaugeMetricFamily(
            "atom:pd_admission_pending_requests",
            "PD requests holding admission credits through their first scheduled forward.",
            labels=["dp_rank", "engine_role", "state"],
        )
        pending_bytes = GaugeMetricFamily(
            "atom:pd_admission_pending_kv_bytes",
            "Physical receive-target bytes held by pending PD requests per D rank.",
            labels=["dp_rank", "engine_role"],
        )
        deferred = CounterMetricFamily(
            "atom:pd_admission_deferred",
            "PD requests deferred by a credit limit, counted once per admission wait and limit.",
            labels=["dp_rank", "engine_role", "reason"],
        )
        for rank in ranks:
            if "pd_admission" not in rank:
                continue
            labels = [str(rank["dp_rank"]), rank["engine_role"]]
            admission = rank["pd_admission"]
            for request_state, count in admission["pending"].items():
                pending.add_metric([*labels, request_state], count)
            pending_bytes.add_metric(labels, admission["pending_kv_bytes"])
            for reason, count in admission["deferred"].items():
                deferred.add_metric([*labels, reason], count)
        yield pending
        yield pending_bytes
        yield deferred

        cache = snapshot.get("cache", {})
        if describe or "offload_tokens" in cache:
            metric = CounterMetricFamily(
                "atom:prefix_cache_offload_tokens",
                "Prompt tokens reused from LMCache beyond the admitted GPU prefix; shares prefix-cache input accounting, not transfer volume.",
            )
            metric.add_metric([], float(cache.get("offload_tokens", 0)))
            yield metric

        yield from _gc_metrics(
            describe=describe,
            others=None if describe else self._exporter.other_processes_gc(),
        )


def _gc_metrics(
    *, describe: bool = False, others: list[tuple[str, list, tuple]] | None = None
) -> Iterable[GaugeMetricFamily | CounterMetricFamily]:
    """This process's own collector -- the frontend's, not the engine's, since
    each interpreter keeps its own counters.

    `atom:gc_collected_total` is the one to watch, and why the rest are here:
    it is what decides whether spacing this process's collections out with
    `ATOM_GC_THRESHOLD` would cost nothing or would defer real work. Flat after
    startup means the collector is finding nothing; a rising line means the
    process builds reference cycles and raising thresholds has a price.

    Keep each source O(1): rendering runs in a thread but still competes with
    SSE delivery for CPU and the GIL. `atom:gc_frozen_objects` came from
    `gc.get_freeze_count()`, which walks the permanent generation -- 11.9 ms
    at 430k frozen against 0.5 us for
    `gc.get_stats()`, i.e. the cost freezing exists to remove -- for a number
    that changes twice in a process's life. It and the tracked-set size both
    live in `/debug/gc_census` now, which is asked for rather than scraped.

    ``others`` are the same readings from the front-end worker processes
    (``--api-server-count``), as ``(process, stats, thresholds)``. With them,
    every series gets a ``process`` label and this process is ``hub``.
    """
    stats = [] if describe else gc.get_stats()
    threshold_now = () if describe else gc.get_threshold()
    readings = [("hub", stats, threshold_now)] + list(others or ())
    labels = ["generation", "process"] if others else ["generation"]

    def label_values(generation, process):
        return [str(generation), process] if others else [str(generation)]

    for name, key, doc in (
        (
            "atom:gc_collections",
            "collections",
            "Collections run by this process's collector, per generation.",
        ),
        (
            "atom:gc_collected",
            "collected",
            (
                "Objects reclaimed by this process's collector, per generation. "
                "Expected flat after startup; growth means raising this "
                "process's ATOM_GC_THRESHOLD would defer real work."
            ),
        ),
        (
            "atom:gc_uncollectable",
            "uncollectable",
            "Objects found unreclaimable by this process's collector.",
        ),
    ):
        metric = CounterMetricFamily(name, doc, labels=labels)
        for process, per_process, _ in readings:
            for generation, per_gen in enumerate(per_process):
                metric.add_metric(
                    label_values(generation, process), float(per_gen.get(key, 0))
                )
        yield metric

    threshold = GaugeMetricFamily(
        "atom:gc_threshold",
        "Collection threshold in effect in this process, per generation.",
        labels=labels,
    )
    for process, _, per_process in readings:
        for generation, value in enumerate(per_process):
            threshold.add_metric(label_values(generation, process), float(value))
    yield threshold


class AtomMetricsExporter:
    """Own a cached runtime snapshot and render it without engine RPCs."""

    content_type = CONTENT_TYPE_LATEST

    def __init__(self, *, stream_silence: Callable[[], float] | None = None):
        self._stream_silence = stream_silence
        # Front-end worker readings (--api-server-count > 1), set by the hub.
        self._frontend_board = None
        self._lock = threading.Lock()
        self._snapshot: Snapshot = {}
        self._refresh_errors = 0
        self._last_refresh = 0.0
        self._render_silence: ContextVar[float | None] = ContextVar(
            "metrics_render_silence", default=None
        )
        # Owned by the API event loop. Share only in-flight work, never a
        # completed response: the next scrape must observe fresh API metrics.
        self._render_task: asyncio.Task[bytes] | None = None
        self.registry = CollectorRegistry(auto_describe=False)
        self.registry.register(_AtomMetricsCollector(self))

    def update(self, snapshot: dict[str, Any]) -> None:
        snapshot = copy.deepcopy(snapshot)
        with self._lock:
            # Published snapshots are replaced, never mutated or exposed.
            self._snapshot = snapshot
            self._last_refresh = time.time()

    def record_refresh_error(self) -> None:
        with self._lock:
            self._refresh_errors += 1

    def read(self) -> tuple[dict[str, Any], int, float]:
        with self._lock:
            snapshot = self._snapshot
            refresh_errors = self._refresh_errors
            last_refresh = self._last_refresh
        # A renderer must not hold up the API loop's next update while copying
        # the engine state. The captured snapshot is immutable here.
        return copy.deepcopy(snapshot), refresh_errors, last_refresh

    def attach_frontend_board(self, board) -> None:
        """Export the front-end workers' silence and GC readings too.
        ``board`` provides ``longest_silence()`` and ``gc_readings()``."""
        self._frontend_board = board

    def other_processes_gc(self) -> list[tuple[str, list, tuple]] | None:
        board = self._frontend_board
        return board.gc_readings() if board is not None else None

    def stream_silence(self) -> float:
        captured = self._render_silence.get()
        if captured is not None:
            return captured
        local = self._stream_silence() if self._stream_silence is not None else 0.0
        board = self._frontend_board
        return max(local, board.longest_silence()) if board is not None else local

    def render(self, *, stream_silence: float | None = None) -> bytes:
        silence_token = self._render_silence.set(stream_silence)
        try:
            return generate_latest(self.registry)
        finally:
            self._render_silence.reset(silence_token)

    async def render_async(self) -> bytes:
        """Render on demand off the API loop, coalescing concurrent scrapes."""
        task = self._render_task
        if task is None or task.done():
            # Read the provider on its owning event loop before handing
            # serialization to a thread; registry instruments have their own
            # synchronization and are collected in that thread.
            silence = self.stream_silence()
            task = asyncio.create_task(
                asyncio.to_thread(self.render, stream_silence=silence),
                name="metrics_render",
            )
            self._render_task = task
            task.add_done_callback(self._render_finished)
        # Cancelling an HTTP waiter cannot stop the thread. Keep tracking its
        # task so another scrape shares it instead of starting more work.
        return await asyncio.shield(task)

    def _render_finished(self, task: asyncio.Task[bytes]) -> None:
        if self._render_task is task:
            self._render_task = None
        if not task.cancelled():
            task.exception()  # Retrieve failures even if every client left.

    async def wait_for_render(self) -> None:
        """Drain in-flight rendering during API shutdown without blocking it."""
        if self._render_task is not None:
            await asyncio.gather(
                asyncio.shield(self._render_task), return_exceptions=True
            )
