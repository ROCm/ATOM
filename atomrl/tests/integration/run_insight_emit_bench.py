# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Measure what Insight's emit costs the trainer thread.

The gate: the cost per event, times the events per step, stays under 0.1% of
the shortest step. Events are emitted with a JSONL sink attached, the way a
run uses them, and the cost is the trainer-side call only; delivery runs on
the sink's own thread.

Usage:
    python atomrl/tests/integration/run_insight_emit_bench.py \
        --events-per-step 400 --shortest-step-s 5
"""

from __future__ import annotations

import argparse
import logging
import statistics
import tempfile
import time

from atomrl.insight.core.config import InsightSettings
from atomrl.insight.core.manager import InsightManager

logger = logging.getLogger(__name__)

GATE_FRACTION = 0.001


def _measure(func, iterations: int, repeats: int) -> float:
    """Median seconds per call over ``repeats`` timed loops."""
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        for i in range(iterations):
            func(i)
        samples.append((time.perf_counter() - started) / iterations)
    return statistics.median(samples)


def main() -> int:
    """Run the benchmark and log the per-event cost against the gate."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--events-per-step", type=int, default=400)
    parser.add_argument("--shortest-step-s", type=float, default=5.0)
    parser.add_argument("--iterations", type=int, default=5000)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    with tempfile.TemporaryDirectory() as out:
        settings = InsightSettings.from_mapping(
            {
                "output_dir": out,
                "event_bus": {"queue_size": 1_000_000, "max_queue_mb": 4096},
                "sinks": {"jsonl": {"enabled": True, "flush_interval_s": 2.0}},
            }
        )
        manager = InsightManager(settings, run_id_prefix="bench")
        manager.open()
        observer = manager.observer
        per_group = list(range(16))
        costs = {
            "emit, 3 scalar attrs": _measure(
                lambda i: observer.emit(
                    "group", step=i, group_id=i, kept=True, tokens=4096
                ),
                args.iterations,
                args.repeats,
            ),
            "emit, 16-item lists": _measure(
                lambda i: observer.emit(
                    "batch", step=i, group_ids=per_group, admitted=per_group
                ),
                args.iterations,
                args.repeats,
            ),
            "record_span": _measure(
                lambda i: observer.record_span("rl.stage.gen", i, i + 1, step=i),
                args.iterations,
                args.repeats,
            ),
            "mark_stage": _measure(
                lambda i: observer.mark_stage("rl.stage.gen", step=i),
                args.iterations,
                args.repeats,
            ),
        }
        manager.close("complete")

    budget_s = GATE_FRACTION * args.shortest_step_s
    worst = max(costs.values())
    per_step = worst * args.events_per_step
    for name, cost in costs.items():
        logger.info("%-22s %7.2f us per call", name, cost * 1e6)
    logger.info(
        "worst case %d events per step: %.3f ms against a %.3f ms budget (%s)",
        args.events_per_step,
        per_step * 1e3,
        budget_s * 1e3,
        "within the gate" if per_step <= budget_s else "OVER the gate",
    )
    return 0 if per_step <= budget_s else 1


if __name__ == "__main__":
    raise SystemExit(main())
