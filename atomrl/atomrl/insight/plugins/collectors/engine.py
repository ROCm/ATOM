# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The engine collector: rollout engines' statistics as ``engine`` events.

It polls an ``EngineStatsSource`` on its own thread, so no request is ever
made or awaited on the trainer thread. Counter deltas are computed only
within one engine instance; a new instance or a counter that went down is a
reset that starts a new baseline. Stopping drains the source once, within
``DRAIN_TIMEOUT_S``, so the last boundaries and counters aren't lost.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Mapping
from typing import Any

from atomrl.insight.api.context import RunContext
from atomrl.insight.api.engine import (
    BOUNDARIES,
    BOUNDARY,
    COUNTER_KEYS,
    GAUGE_KEYS,
    INSTANCE,
    READ_WALL_NS,
    REPLICA,
    RESOLUTION_S,
)
from atomrl.insight.api.events import KIND_ENGINE
from atomrl.insight.api.plugins import PLUGIN_API_VERSION, StillRunning
from atomrl.insight.api.services import ENGINE_STATS_SOURCE, RuntimeServices
from atomrl.insight.core.config import OptionError, validate_options

logger = logging.getLogger(__name__)

DEFAULTS: dict[str, Any] = {"backend": "auto", "interval_s": 2.0, "timeout_s": 5.0}
NAME_POLL = "poll"
# The polling thread never blocks for long, so stopping it is quick; the
# final drain then waits for the engines, inside the manager's stop deadline.
STOP_TIMEOUT_S = 1.0
DRAIN_TIMEOUT_S = 2.0

STEP_PREEMPTIONS = "rollout/engine/preemptions"
STEP_KV_USAGE_MAX = "rollout/engine/kv_usage_max"


class EngineCollector:
    """Polls rollout engines and publishes their statistics.

    Options:
        backend: ``auto``, ``atom`` or ``vllm``; recorded for the report.
        interval_s: How often to poll.
        timeout_s: Age past which an outstanding request counts as timed out.
    """

    plugin_api_version = PLUGIN_API_VERSION

    def __init__(self, options: Mapping[str, Any]) -> None:
        self._options = validate_options("collector engine", options, DEFAULTS)
        for name in ("interval_s", "timeout_s"):
            if self._options[name] <= 0:
                raise OptionError(f"collector engine: {name} must be above zero")
        self._source: Any = None
        self._observer: Any = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._last: dict[Any, dict[str, Any]] = {}
        self._timed_out: set[Any] = set()
        self._polls = 0
        self._snapshots = 0
        self._timeouts = 0
        self._resets = 0
        self._errors = 0
        self._step_preemptions: float | None = None
        self._step_kv_max: float | None = None
        self._final_drain: dict[str, Any] | None = None

    def start(self, context: RunContext, services: RuntimeServices) -> None:
        """Start polling on a daemon thread.

        Raises:
            RuntimeError: If the run has no engine-statistics source.
        """
        del context
        self._source = services.get(ENGINE_STATS_SOURCE)
        if self._source is None:
            raise RuntimeError(
                "no engine statistics source; the run has no Ray rollout"
            )
        self._observer = services.observer
        self._thread = threading.Thread(
            target=self._run, name="insight-collector-engine", daemon=True
        )
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self._options["interval_s"]):
            try:
                self.poll_once()
            except Exception as exc:  # noqa: BLE001 -- keep collecting
                with self._lock:
                    self._errors += 1
                logger.warning("Insight engine collector poll failed: %s", exc)

    def poll_once(self) -> None:
        """Collect what completed since the last poll and count timeouts."""
        snapshots = self._source.poll()
        with self._lock:
            self._polls += 1
        for snapshot in snapshots:
            self._ingest(snapshot)
        # Recomputed from the requests' ages each time: a request that completed
        # has been replaced by a new one, so its replica drops out until the
        # new request also runs late, which counts as another timeout.
        late = {
            replica
            for replica, age_s in self._source.outstanding().items()
            if age_s > self._options["timeout_s"]
        }
        with self._lock:
            self._timeouts += len(late - self._timed_out)
            self._timed_out = late

    def _ingest(self, snapshot: Mapping[str, Any]) -> None:
        if "error" in snapshot:
            with self._lock:
                self._errors += 1
            return
        for boundary in snapshot.get(BOUNDARIES) or ():
            self._publish(boundary, str(boundary.get(BOUNDARY) or NAME_POLL))
        self._publish(snapshot, NAME_POLL)

    def _publish(self, snapshot: Mapping[str, Any], name: str) -> None:
        replica = snapshot.get(REPLICA)
        counters = {key: snapshot.get(key) for key in COUNTER_KEYS}
        gauges = {key: snapshot.get(key) for key in GAUGE_KEYS}
        with self._lock:
            self._snapshots += 1
            previous = self._last.get(replica)
            reset = previous is not None and (
                previous[INSTANCE] != snapshot.get(INSTANCE)
                or any(
                    previous["counters"][key] is not None
                    and counters[key] is not None
                    and counters[key] < previous["counters"][key]
                    for key in COUNTER_KEYS
                )
            )
            deltas: dict[str, Any] = {}
            if previous is not None and not reset:
                deltas = {
                    key: counters[key] - previous["counters"][key]
                    for key in COUNTER_KEYS
                    if counters[key] is not None
                    and previous["counters"][key] is not None
                }
            if reset:
                self._resets += 1
            self._last[replica] = {
                INSTANCE: snapshot.get(INSTANCE),
                "counters": counters,
            }
            if "preemptions" in deltas:
                self._step_preemptions = (self._step_preemptions or 0) + deltas[
                    "preemptions"
                ]
            usage = gauges.get("kv_cache_usage")
            if usage is not None:
                self._step_kv_max = max(self._step_kv_max or 0.0, float(usage))
        self._observer.emit(
            KIND_ENGINE,
            name,
            replica=replica,
            instance=snapshot.get(INSTANCE),
            read_wall_ns=snapshot.get(READ_WALL_NS),
            resolution_s=snapshot.get(RESOLUTION_S),
            counters=counters,
            gauges=gauges,
            deltas=deltas,
            reset=reset,
        )

    def take_step_metrics(self) -> dict[str, float]:
        """Preemptions and peak KV cache use since the last call, for step metrics.

        Keys the engines didn't report are omitted, never zero.
        """
        with self._lock:
            metrics: dict[str, float] = {}
            if self._step_preemptions is not None:
                metrics[STEP_PREEMPTIONS] = float(self._step_preemptions)
            if self._step_kv_max is not None:
                metrics[STEP_KV_USAGE_MAX] = float(self._step_kv_max)
            self._step_preemptions = None
            self._step_kv_max = None
            return metrics

    def health(self) -> dict[str, Any]:
        """Polls, snapshots, timeouts, resets and the final drain, for the health record."""
        with self._lock:
            return {
                "backend": self._options["backend"],
                "polls": self._polls,
                "snapshots": self._snapshots,
                "replicas": len(self._last),
                "timeouts": self._timeouts,
                "timed_out_now": len(self._timed_out),
                "resets": self._resets,
                "errors": self._errors,
                "final_drain": self._final_drain,
            }

    def stop(self) -> None:
        """Stop polling, then drain the source once, within ``DRAIN_TIMEOUT_S``.

        The drain picks up what the last poll missed, such as the boundary a
        final weight load left. Replicas that don't answer in time are
        counted in ``final_drain`` rather than waited for.

        Raises:
            StillRunning: The polling thread is still inside a poll after
                ``STOP_TIMEOUT_S``. Draining then would race that poll, so
                there's no final drain.
        """
        self._stop.set()
        if self._thread is not None:
            self._thread.join(STOP_TIMEOUT_S)
            if self._thread.is_alive():
                raise StillRunning(
                    f"polling thread still running after {STOP_TIMEOUT_S:g} s; "
                    "no final drain"
                )
        drain = getattr(self._source, "drain", None)
        if not callable(drain):
            return
        try:
            snapshots = drain(DRAIN_TIMEOUT_S)
        except Exception as exc:  # noqa: BLE001 -- the run is ending anyway
            with self._lock:
                self._errors += 1
            logger.warning("Insight engine collector's final drain failed: %s", exc)
            return
        for snapshot in snapshots:
            self._ingest(snapshot)
        unanswered = len(self._source.outstanding())
        with self._lock:
            self._final_drain = {
                "snapshots": len(snapshots),
                "replicas_unanswered": unanswered,
            }
