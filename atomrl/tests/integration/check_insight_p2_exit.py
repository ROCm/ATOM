# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Check Insight P2's exit criteria on the directory of a real run.

The RFC accepts P2 on real runs, not only on fixtures. This probe recomputes
each identity straight from the recorded events and compares it with what the
analyzers report:

- stage totals against the trainer's own ``timing_s/*`` timers;
- the group-weighted mean and the maximum of ``S_max`` against
  ``async/staleness_mean`` and ``async/staleness_max``;
- starvation plus sync drain plus the sync pause against ``async/trainer_wait_s``;
- generated tokens against the rollout engine's counter.

Run with PYTHONPATH=atomrl, on a CPU machine that can read the run directory:
    python atomrl/tests/integration/check_insight_p2_exit.py <run_dir> [--attempt N]

It prints one JSON object and exits 1 if a check fails.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from atomrl.insight.core.analysis_runner import run_analysis
from atomrl.insight.core.dataset_builder import build_dataset
from atomrl.insight.core.registry import builtin_registry

# Stage span -> the trainer timer that measures the same interval. In async
# modes timing_s/gen spans the consumed groups' generation, which overlaps
# training, so wait_rollout is checked against async/trainer_wait_s below.
STAGE_TIMERS = {
    "gen": "timing_s/gen",
    "old_log_prob": "timing_s/old_log_prob",
    "ref": "timing_s/ref",
    "reward": "timing_s/reward",
    "adv": "timing_s/adv",
    "update_actor": "timing_s/update_actor",
    "update_weights": "timing_s/update_weights",
}


def close(a: float, b: float, rel: float = 0.01, abs_s: float = 0.01) -> bool:
    """Equal within 1% or 10 ms, whichever is larger."""
    return abs(a - b) <= max(abs_s, rel * max(abs(a), abs(b)))


def metric(results, analyzer: str, name: str):
    result = results.get(analyzer)
    if result is None:
        return None
    return result.values.get("metrics", {}).get(name, {}).get("value")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--attempt", type=int)
    args = parser.parse_args()
    registry = builtin_registry()
    data = build_dataset(args.run_dir, registry, attempt=args.attempt)
    results = run_analysis(data, registry)
    checks: dict[str, dict] = {}

    def check(name: str, ok: bool | None, **detail) -> None:
        checks[name] = {"ok": ok, **detail}

    steps = sorted(data.selected("step"), key=lambda e: e.step)
    step_metrics = {e.step: e.attrs.get("metrics", {}) for e in steps}

    # 1. Stage totals equal timing_s/*.
    for stage, timer in STAGE_TIMERS.items():
        reported = metric(results, "stage_timing", f"rl.stage.{stage}.duration")
        spans = [e for e in data.selected("span") if e.name == f"rl.stage.{stage}"]
        if reported is None or not spans:
            continue
        span_steps = {e.step for e in spans}
        timers = [
            m[timer]
            for s, m in step_metrics.items()
            if s in span_steps and isinstance(m.get(timer), (int, float))
        ]
        if not timers:
            continue
        expected = sum(timers) / len(step_metrics)
        check(
            f"stage_total.{stage}",
            close(reported, expected),
            reported_s=reported,
            timer_mean_s=expected,
            timer=timer,
        )

    # 2. Staleness: group-weighted mean and max of S_max.
    batches = {e.step: e for e in data.selected("batch")}
    weighted, groups, maximum = 0.0, 0, None
    for s, m in step_metrics.items():
        if "async/staleness_mean" not in m or s not in batches:
            continue
        n = len(batches[s].attrs.get("group_ids") or ())
        weighted += m["async/staleness_mean"] * n
        groups += n
        value = m["async/staleness_max"]
        maximum = value if maximum is None else max(maximum, value)
    if groups:
        mean = metric(results, "staleness", "rl.staleness.s_max_mean")
        top = metric(results, "staleness", "rl.staleness.s_max_max")
        check(
            "staleness.s_max_mean",
            mean is not None and close(mean, weighted / groups, abs_s=1e-9),
            reported=mean,
            expected=weighted / groups,
        )
        check(
            "staleness.s_max_max",
            top is not None and close(top, maximum, abs_s=1e-9),
            reported=top,
            expected=maximum,
        )

    # 3. Starvation + sync drain + sync pause = async/trainer_wait_s.
    waits = [
        m["async/trainer_wait_s"]
        for m in step_metrics.values()
        if "async/trainer_wait_s" in m
    ]
    if waits:
        expected = sum(waits) / len(step_metrics)
        parts = {
            name: metric(results, "stage_timing", f"rl.trainer.{name}")
            for name in ("starvation", "sync_drain", "sync_pause")
        }
        reported = metric(results, "stage_timing", "rl.trainer.wait")
        total = None if any(v is None for v in parts.values()) else sum(parts.values())
        check(
            "trainer_wait.identity",
            reported is not None
            and total is not None
            and close(reported, expected)
            and close(total, expected),
            reported_wait_s=reported,
            parts_s=parts,
            trainer_wait_s_mean=expected,
        )

    # 4. Run-level generated tokens reconcile with the engine's counter.
    rows = (
        results.get("rollout")
        .values.get("tables", {})
        .get("engine_token_reconciliation", [])
        if results.get("rollout")
        else []
    )
    if rows:
        row = rows[0]
        engine, training = row.get("engine_observed_tokens"), row.get(
            "training_generated_tokens"
        )
        boundary = row.get("boundary_or_reset_tokens") or 0
        # The engine counts at least what training saw, up to deltas that
        # straddle the window edge or a collection gap.
        check(
            "tokens.engine_reconciliation",
            (
                None
                if engine is None or training is None
                else engine + boundary >= training
            ),
            engine_observed_tokens=engine,
            training_generated_tokens=training,
            boundary_or_reset_tokens=boundary,
            difference=row.get("engine_minus_training"),
            note="the engine also counts validation, aborted and cancelled tokens",
        )

    # 5. No analyzer failed, and every unavailable result says why.
    errors = {n: r.coverage for n, r in results.items() if r.reason == "analyzer_error"}
    check("analyzers.no_error", not errors, errors=errors)
    unexplained = [n for n, r in results.items() if r.status != "ok" and not r.reason]
    check("analyzers.reasons", not unexplained, without_reason=unexplained)

    statuses = defaultdict(list)
    for n, r in sorted(results.items()):
        statuses[r.status].append(n)
    output = {
        "run_dir": str(args.run_dir),
        "state": data.health.get("state"),
        "steps": len(step_metrics),
        "analyzers": dict(statuses),
        "checks": checks,
        "failed": sorted(n for n, c in checks.items() if c["ok"] is False),
    }
    sys.stdout.write(json.dumps(output, indent=2, sort_keys=True, default=str) + "\n")
    return 1 if output["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
