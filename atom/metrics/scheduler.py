"""Scheduler-owned Prometheus observations.

Only the scheduler owner updates these metrics. Diagnostic request context
gauges carry per-request labels and are opt-in. No GPU synchronization is
needed, and scrapes never consume observations.
"""

from __future__ import annotations

import time
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from prometheus_client import Counter, Gauge, Histogram

from atom.metrics.histogram import LATENCY_BUCKETS
from atom.metrics.summed_counters import SummedCounters

# Why a prefill admission pass left a request waiting (`Scheduler._schedule`);
# each reason is also the gate `atom:prefill_admission_gate_seconds` times.
ADMISSION_STOP_REASONS = (
    "state_slots",
    "kv_blocks",
    "max_num_seqs",
    "load_parked_cap",
    "token_budget",
    "cost_limit",
    "decode_reserve",
    "tier_lookup",
    "inflight_prefix_wait",
    "decode_not_ready",
    "prefill_delay",
    "pp_inflight",
    "other",
)

BATCH_BUCKETS = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512, 1024)
TOKEN_BUCKETS = (
    0,
    16,
    64,
    256,
    1024,
    2048,
    4096,
    8192,
    16384,
    32768,
    65536,
    131072,
    262144,
    524288,
    1048576,
    2097152,
    4194304,
    8388608,
)
# A batch sums many contexts. Keep fixed bounds across schedulers so their
# histograms can be pooled, covering up to 1024 rows of 8M tokens each.
BATCH_CONTEXT_BUCKETS = (*TOKEN_BUCKETS, *(2**power for power in range(24, 34)))
# The connector leg holding a deferred-free request; one per request.
DEFERRED_FREE_LEGS = ("send", "save", "send_save", "load", "other")
# Seconds between samples of the held set while it is non-empty.
_DEFERRED_SAMPLE_S = 0.5


class TimeIntegral:
    """Seconds each key was in force, from point reports: the time between two
    reports goes, whole, to every key the earlier one named."""

    def __init__(self):
        self._keys: tuple[str, ...] = ()
        self._since: float | None = None

    @property
    def keys(self) -> tuple[str, ...]:
        """What the last report named, still charged until the next."""
        return self._keys

    def report(self, keys: Iterable[str], now: float) -> dict[str, float]:
        """Hold `keys` from `now`; return the seconds charged to each key held
        until then."""
        held, since = self._keys, self._since
        self._keys, self._since = tuple(keys), now
        if since is None or now <= since:
            return {}
        return dict.fromkeys(held, now - since)


@dataclass
class RequestQueueTiming:
    received_at: float
    observed: bool = False
    is_pd: bool = False
    prefill_observed: bool = False
    decode_context_observed: bool = False


class SchedulerMetrics:
    def __init__(
        self,
        dp_rank=0,
        engine_role="default",
        *,
        request_context_enabled=False,
        admission=False,
        registry=None,
    ):
        labels = {"dp_rank": str(dp_rank), "engine_role": engine_role}
        self._labels = labels
        # Do not allocate request-label children
        # by default: native multiprocess storage retains them after completion.
        self.queue_time = Histogram(
            "atom:request_queue_time_seconds",
            "Time from engine receipt to first real forward dispatch, including KV loading waits.",
            labels,
            buckets=LATENCY_BUCKETS,
            registry=registry,
        ).labels(**labels)
        self.decode_batch_size = Histogram(
            "atom:decode_batch_size",
            "Real decode request rows per forward; excludes dummy work and graph padding.",
            labels,
            buckets=BATCH_BUCKETS,
            registry=registry,
        ).labels(**labels)
        self.pd_transfer = Histogram(
            "atom:pd_kv_transfer_seconds",
            "Decode-side PD KV load wait until all workers complete; includes dispatch, handshake and notification.",
            labels,
            buckets=LATENCY_BUCKETS,
            registry=registry,
        ).labels(**labels)
        self.prefill_request_tokens = Histogram(
            "atom:prefill_request_tokens",
            "Prompt tokens remaining at first local prefill dispatch, once per request.",
            labels,
            buckets=TOKEN_BUCKETS,
            registry=registry,
        ).labels(**labels)
        self.prefill_batch_tokens = Histogram(
            "atom:prefill_batch_tokens",
            "Real prefill tokens scheduled per forward, excluding cached prefix and padding.",
            labels,
            buckets=TOKEN_BUCKETS,
            registry=registry,
        ).labels(**labels)
        self.prefill_context_tokens = Histogram(
            "atom:prefill_context_tokens",
            "Sum of logical prefill context lengths at the current chunk end per real forward, including cached prefixes and excluding decode rows and padding.",
            labels,
            buckets=BATCH_CONTEXT_BUCKETS,
            registry=registry,
        ).labels(**labels)
        self.prefill_request_context_tokens = self._request_context_gauge(
            "atom:prefill_request_context_tokens",
            "Full prompt length including cached prefixes at first real prefill dispatch, once per request sequence; retained until metrics storage is cleaned.",
            enabled=request_context_enabled,
            registry=registry,
        )
        self.decode_context_tokens = Histogram(
            "atom:decode_context_tokens",
            "Sum of logical decode sequence lengths per real forward, without padding or TP multiplication.",
            labels,
            buckets=BATCH_CONTEXT_BUCKETS,
            registry=registry,
        ).labels(**labels)
        self.decode_request_context_tokens = self._request_context_gauge(
            "atom:decode_request_context_tokens",
            "Logical context length at first real decode dispatch, once per request sequence; retained until metrics storage is cleaned.",
            enabled=request_context_enabled,
            registry=registry,
        )
        deferred_free_seconds = Counter(
            "atom:requests_deferred_free_seconds",
            "Request-seconds finished or aborted requests sat in deferred free, "
            "by the connector leg holding them; the rate is the mean number held.",
            [*labels, "leg"],
            registry=registry,
        )
        self.deferred_free_seconds = {
            leg: deferred_free_seconds.labels(**labels, leg=leg)
            for leg in DEFERRED_FREE_LEGS
        }
        # Leg counts of the last sample and when it was taken.
        self._deferred_held: dict[str, int] = {}
        self._deferred_sampled_at: float | None = None
        # Series only for the owner whose admission loop records them
        # (`admission`), each from zero, so an absent series means not counted.
        self._admission_stops = {}
        self._gate_seconds = {}
        if admission:
            stops = Counter(
                "atom:prefill_admission_stops",
                "Prefill admission passes that left a request waiting, one per pass, by the reason admission stopped; pp_inflight counts each PP head pass skipped at its in-flight cap.",
                [*labels, "reason"],
                registry=registry,
            )
            self._admission_stops = {
                reason: stops.labels(**labels, reason=reason)
                for reason in ADMISSION_STOP_REASONS
            }
            gate_seconds = Counter(
                "atom:prefill_admission_gate_seconds",
                "Seconds each prefill admission gate was closed while a request waited, charged from one scheduling pass to the next; gates closed together each count.",
                [*labels, "gate"],
                registry=registry,
            )
            self._gate_seconds = {
                gate: gate_seconds.labels(**labels, gate=gate)
                for gate in ADMISSION_STOP_REASONS
            }
        self._gate_integral = TimeIntegral()
        self._admission_sums = SummedCounters()
        # Only in-flight external loads are retained; removed on every terminal
        # path, including abort and fallback. Sequence timing dies with the seq.
        self._loads: dict[str, tuple[object, float]] = {}

    def _request_context_gauge(self, name, description, *, enabled, registry):
        if not enabled:
            return None
        return Gauge(
            name,
            description,
            [*self._labels, "request_id", "sequence_id", "started_at"],
            multiprocess_mode="max",
            registry=registry,
        )

    @staticmethod
    def enqueue(seq, *, received_at: float | None = None) -> None:
        # The input thread stamps receipt before buffering the request. Keep
        # that timestamp when the scheduler drains the input queue later.
        # Direct scheduler users fall back to their admission time.
        if received_at is None:
            if getattr(seq, "queue_timing", None) is not None:
                return
            received_at = time.perf_counter()
        seq.queue_timing = RequestQueueTiming(
            received_at=received_at,
            is_pd=bool(
                (getattr(seq, "kv_transfer_params", None) or {}).get(
                    "do_remote_prefill"
                )
            ),
        )

    def record_admission_stop(self, reason: str) -> None:
        """Written by the pass's `report_gates`."""
        self._admission_sums.add(self._admission_stops[reason])

    @property
    def charging_gates(self) -> bool:
        """Whether the last report named a gate, still charged until the next."""
        return bool(self._gate_integral.keys)

    def report_gates(self, closed: Iterable[str]) -> None:
        """The admission gates closed now, none when no request waits; the time
        since the last report goes to each gate closed then. The same gates
        again are settled only when a write is due."""
        closed = tuple(closed)
        sums = self._admission_sums
        unchanged = closed == self._gate_integral.keys
        if unchanged and not closed and not sums.unwritten:
            return
        now = time.perf_counter()
        if closed and unchanged and not sums.due(now):
            return
        for gate, seconds in self._gate_integral.report(closed, now).items():
            sums.add(self._gate_seconds[gate], seconds)
        sums.write_due(now, force=not closed)

    def start_kv_wait(self, seq) -> None:
        key = str(seq.id)
        if key in self._loads:
            return
        self._loads[key] = (seq, time.perf_counter())

    def finish_kv_wait(self, req_id, *, succeeded: bool) -> None:
        pending = self._loads.pop(str(req_id), None)
        if pending is None:
            return
        seq, started = pending
        now = time.perf_counter()
        timing = getattr(seq, "queue_timing", None)
        if timing is not None and succeeded and timing.is_pd:
            self.pd_transfer.observe(now - started)

    @property
    def charging_deferred_free(self) -> bool:
        """Whether the last sample held requests, still charged until the next."""
        return bool(self._deferred_held)

    def sample_deferred_legs(self, counts_now, *, force: bool = False) -> None:
        """Charge the last sample's leg counts for the time since, then hold
        `counts_now()`; at most every 0.5 s while any are held, unless forced."""
        now = time.perf_counter()
        if self._deferred_sampled_at is not None:
            elapsed = now - self._deferred_sampled_at
            if not force and self._deferred_held and elapsed < _DEFERRED_SAMPLE_S:
                return
            for leg, held in self._deferred_held.items():
                self.deferred_free_seconds[leg].inc(held * elapsed)
        self._deferred_held = {leg: n for leg, n in counts_now().items() if n}
        self._deferred_sampled_at = now

    def _record_request_context(self, metric, req_id, seq, tokens):
        if metric is None:
            return
        # Retain completed requests so a scrape can still see short requests.
        metric.labels(
            **self._labels,
            request_id=(
                getattr(seq, "external_request_id", None)
                or getattr(seq, "parent_request_id", None)
                or str(req_id)
            ),
            sequence_id=str(req_id),
            started_at=str(time.time()),
        ).set(int(tokens))

    def record_forward(self, batch, seqs) -> None:
        if batch.is_dummy_run or not batch.req_ids:
            return
        now = time.perf_counter()
        context_lens = getattr(batch, "context_lens", None)
        # Rows are `[prefill | decode]`: a mixed batch carries both, a pure one
        # only one kind, so these bounds describe every batch.
        n_prefill = batch.total_seqs_num_prefill
        n_rows = len(batch.req_ids)
        for i, req_id in enumerate(batch.req_ids):
            seq = seqs[req_id]
            timing = getattr(seq, "queue_timing", None)
            if timing is None:
                continue
            if not timing.observed:
                self.queue_time.observe(now - timing.received_at)
                timing.observed = True
            if (
                i >= n_prefill
                and context_lens is not None
                and not timing.decode_context_observed
            ):
                # The marker survives preemption.
                timing.decode_context_observed = True
                self._record_request_context(
                    self.decode_request_context_tokens, req_id, seq, context_lens[i]
                )
        # Count real request rows, not MTP tokens or a padded graph size.
        if batch.total_seqs_num_decode > 0:
            self.decode_batch_size.observe(batch.total_seqs_num_decode)
            if context_lens is not None:
                self.decode_context_tokens.observe(
                    int(np.sum(context_lens[n_prefill:n_rows], dtype=np.int64))
                )
        if n_prefill > 0:
            self.prefill_batch_tokens.observe(batch.total_tokens_num_prefill)
            for i in range(n_prefill):
                req_id = batch.req_ids[i]
                seq = seqs[req_id]
                timing = getattr(seq, "queue_timing", None)
                if timing is not None and not timing.prefill_observed:
                    self.prefill_request_tokens.observe(
                        max(0, seq.num_prompt_tokens - batch.num_cached_tokens[i])
                    )
                    # Full input length, independent of chunk size or prefix
                    # reuse. The same marker survives chunks and preemption.
                    self._record_request_context(
                        self.prefill_request_context_tokens,
                        req_id,
                        seq,
                        seq.num_prompt_tokens,
                    )
                    timing.prefill_observed = True
            if context_lens is not None:
                # Batch context still uses immutable chunk ends, including
                # cached prefixes and excluding decode rows and graph padding.
                self.prefill_context_tokens.observe(
                    int(np.sum(context_lens[:n_prefill], dtype=np.int64))
                )
