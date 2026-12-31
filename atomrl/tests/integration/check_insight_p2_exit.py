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
- generated tokens against the rollout engine's counter;
- with ``--timeline``, the lifecycle arrows and engine counters of the exported
  timeline as Perfetto imports them (needs the ``perfetto`` package).

Every check ends in one of three statuses:

- ``PASS``: the observations are there and satisfy the identity;
- ``FAIL``: they are missing or don't;
- ``NOT_APPLICABLE``: the run's rollout pipeline has no such measurement.

Run with PYTHONPATH=atomrl, on a CPU machine that can read the run directory:
    python atomrl/tests/integration/check_insight_p2_exit.py <run_dir> [--attempt N]

It prints one JSON object. It exits 1 if a check fails, and 2 if the run can't
be read.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from atomrl.insight.api.reporting import ReportContext
from atomrl.insight.core.analysis_runner import run_analysis
from atomrl.insight.core.analysis_utils import (
    MODE_FULLY_ASYNC,
    MODE_SYNC,
    config,
    number,
    run_mode,
)
from atomrl.insight.core.dataset_builder import build_dataset
from atomrl.insight.core.registry import builtin_registry

try:
    from perfetto.trace_processor import TraceProcessor
except ImportError:
    TraceProcessor = None

PASS, FAIL, NOT_APPLICABLE = "PASS", "FAIL", "NOT_APPLICABLE"

# Stage span -> the trainer timer that measures the same interval.
STAGE_TIMERS = {
    "gen": "timing_s/gen",
    "old_log_prob": "timing_s/old_log_prob",
    "ref": "timing_s/ref",
    "reward": "timing_s/reward",
    "adv": "timing_s/adv",
    "update_actor": "timing_s/update_actor",
    "update_weights": "timing_s/update_weights",
}
# Every run trains, so its absence is missing data in any mode.
REQUIRED_STAGES = {"update_actor"}

# Lifecycle links: the slices an arrow leaves and enters, and the argument
# that identifies each.
FLOWS = {
    "group-batch": (("group",), "group_id", ("batch/",), "batch_id"),
    "batch-update": (("batch/",), "batch_id", ("update/completed",), "update_id"),
    "update-sync": (
        ("update/completed",),
        "update_id",
        ("weight_sync/completed",),
        "sync_id",
    ),
    "sync-activated-version": (
        ("weight_sync", "weight_sync/completed"),
        "activated_version",
        ("group",),
        "start_version",
    ),
}


def close(a: float, b: float, rel: float = 0.01, abs_s: float = 0.01) -> bool:
    """Equal within 1% or 10 ms, whichever is larger."""
    return abs(a - b) <= max(abs_s, rel * max(abs(a), abs(b)))


def metric(results, analyzer: str, name: str):
    result = results.get(analyzer)
    if result is None:
        return None
    return result.values.get("metrics", {}).get(name, {}).get("value")


def status_of(ok: bool) -> str:
    return PASS if ok else FAIL


def stage_checks(data, results, mode: str) -> dict[str, dict]:
    """Stage totals equal ``timing_s/*``."""
    steps = [e.attrs.get("metrics", {}) for e in data.selected("step")]
    spans = {e.name for e in data.selected("span")}
    checks = {}
    for stage, timer in STAGE_TIMERS.items():
        name = f"stage_total.{stage}"
        if stage == "gen" and mode != MODE_SYNC:
            checks[name] = {
                "status": NOT_APPLICABLE,
                "reason": "generation overlaps training in an async run; its wait "
                "is checked by trainer_wait.identity",
            }
            continue
        timers = [m[timer] for m in steps if number(m.get(timer))]
        recorded = f"rl.stage.{stage}" in spans
        required = stage in REQUIRED_STAGES or stage == "gen"
        expected = sum(timers) / len(steps) if steps and timers else None
        if not recorded and not required and (expected is None or expected <= 0.01):
            checks[name] = {
                "status": NOT_APPLICABLE,
                "reason": "the run has neither the stage's span nor time on its timer",
            }
            continue
        reported = metric(results, "stage_timing", f"rl.stage.{stage}.duration")
        checks[name] = {
            "status": status_of(
                recorded
                and reported is not None
                and expected is not None
                and close(reported, expected)
            ),
            "reported_s": reported,
            "timer_mean_s": expected,
            "timer": timer,
            "span_recorded": recorded,
        }
    return checks


def staleness_checks(data, results, mode: str) -> dict[str, dict]:
    """Group-weighted mean and maximum of ``S_max``."""
    names = ("staleness.s_max_mean", "staleness.s_max_max")
    if mode != MODE_FULLY_ASYNC:
        reason = "only fully async runs schedule groups with their own versions"
        return {name: {"status": NOT_APPLICABLE, "reason": reason} for name in names}
    batches = {e.step: e for e in data.selected("batch")}
    weighted, groups, maximum = 0.0, 0, None
    for event in data.selected("step"):
        values = event.attrs.get("metrics", {})
        mean, top = (values.get(f"async/staleness_{key}") for key in ("mean", "max"))
        if event.step not in batches or not number(mean) or not number(top):
            continue
        n = len(batches[event.step].attrs.get("group_ids") or ())
        weighted += mean * n
        groups += n
        maximum = top if maximum is None else max(maximum, top)
    checks = {}
    for name, expected in zip(
        names, (weighted / groups if groups else None, maximum), strict=True
    ):
        reported = metric(results, "staleness", f"rl.{name}")
        checks[name] = {
            "status": status_of(
                reported is not None
                and expected is not None
                and close(reported, expected, abs_s=1e-9)
            ),
            "reported": reported,
            "expected": expected,
        }
    return checks


def trainer_wait_check(data, results, mode: str) -> dict:
    """Starvation + sync drain + sync pause = ``async/trainer_wait_s``."""
    if mode == MODE_SYNC:
        return {
            "status": NOT_APPLICABLE,
            "reason": "a synchronous trainer generates in the step; it never waits",
        }
    steps = [e.attrs.get("metrics", {}) for e in data.selected("step")]
    waits = [m.get("async/trainer_wait_s") for m in steps]
    waits = [value for value in waits if number(value)]
    expected = sum(waits) / len(steps) if waits else None
    reported = metric(results, "stage_timing", "rl.trainer.wait")
    parts = {
        name: metric(results, "stage_timing", f"rl.trainer.{name}")
        for name in ("starvation", "sync_drain", "sync_pause")
    }
    known = expected is not None and all(
        value is not None for value in (reported, *parts.values())
    )
    timing = results.get("stage_timing")
    details = timing.values.get("details", {}) if timing else {}
    incomplete = details.get("incomplete_wait_steps", {})
    recorded = bool(steps) and all(
        "wait_rollout" not in reasons for reasons in incomplete.values()
    ) and details.get("step_count") == len(steps)
    return {
        "status": status_of(
            known
            and recorded
            and not incomplete
            and not details.get("wait_mismatch_steps")
            and len(waits) == len(steps)
            and close(reported, expected)
            and close(sum(parts.values()), expected)
        ),
        "reported_wait_s": reported,
        "parts_s": parts,
        "trainer_wait_s_mean": expected,
        "steps_with_wait": len(waits),
        "wait_rollout_recorded": recorded,
        "incomplete_wait_steps": incomplete,
    }


def token_check(data, results) -> dict:
    """Generated tokens reconcile with the engine's counter over the run."""
    if config(data, "policy.generation_backend") == "vllm":
        return {
            "status": NOT_APPLICABLE,
            "reason": "the vLLM backend reports no engine statistics until P3",
        }
    rollout = results.get("rollout")
    rows = (
        rollout.values.get("tables", {}).get("engine_token_reconciliation", [])
        if rollout
        else []
    )
    row = rows[0] if rows else {}
    engine = row.get("engine_observed_tokens")
    training = row.get("training_generated_tokens")
    boundary = row.get("boundary_or_reset_tokens") or 0
    return {
        # The engine counts at least what training saw, up to deltas that
        # straddle the window edge or a collection gap.
        "status": status_of(
            engine is not None
            and training is not None
            and engine + boundary >= training
        ),
        "engine_observed_tokens": engine,
        "training_generated_tokens": training,
        "boundary_or_reset_tokens": boundary,
        "difference": row.get("engine_minus_training"),
        "note": "the engine also counts validation, aborted and cancelled tokens",
    }


def expected_links(data) -> dict[str, Counter]:
    """The lifecycle links the recorded events state, by semantic identity."""
    links = {name: Counter() for name in FLOWS}
    groups = {}
    for event in data.events("group"):
        start = event.attrs.get("submitted_wall_ns")
        end = event.attrs.get("finished_wall_ns")
        if type(start) is int and type(end) is int and end > start:
            groups[event.attrs.get("group_id")] = (start, event)
    batches = {e.attrs.get("batch_id"): e for e in data.events("batch")}
    for batch_id, batch in batches.items():
        for group_id in batch.attrs.get("group_ids") or ():
            if group_id in groups:
                links["group-batch"][group_id, batch_id] += 1
    syncs = {
        e.attrs.get("activated_version"): e
        for e in data.events("weight_sync")
        if e.name == "completed"
    }
    published = set()
    for update in data.events("update"):
        if update.name != "completed":
            continue
        update_id, version = (
            update.attrs.get(key) for key in ("update_id", "policy_version")
        )
        if update.attrs.get("batch_id") in batches:
            links["batch-update"][update.attrs["batch_id"], update_id] += 1
        # A sync publishes every update up to the version it activates.
        later = [v for v in syncs if number(v) and number(version) and v >= version]
        if later:
            links["update-sync"][update_id, syncs[min(later)].attrs.get("sync_id")] += 1
            published.add(min(later))
    for version in published:
        sync = syncs[version]
        began = sync.wall_time_ns - round((sync.attrs.get("duration_s") or 0) * 1e9)
        if any(
            event.attrs.get("start_version") == version and start >= began
            for start, event in groups.values()
        ):
            links["sync-activated-version"][version, version] += 1
    return links


def imported_timeline(path: Path) -> dict[str, Any]:
    """Arrows, engine counter samples and import errors, as Perfetto has them."""
    keys = sorted({key for flow in FLOWS.values() for key in (flow[1], flow[3])})
    columns = ", ".join(
        f"extract_arg({side}.arg_set_id, 'args.{key}') AS {side}_{key}"
        for side in ("src", "dst")
        for key in keys
    )
    links = {name: Counter() for name in FLOWS}
    unmatched = 0
    with TraceProcessor(trace=str(path)) as trace:
        for row in trace.query(
            f"SELECT src.name AS src_name, dst.name AS dst_name, {columns} FROM flow "
            "JOIN slice src ON src.id = flow.slice_out "
            "JOIN slice dst ON dst.id = flow.slice_in"
        ):
            for name, (sources, source_key, targets, target_key) in FLOWS.items():
                if row.src_name.startswith(sources) and row.dst_name.startswith(
                    targets
                ):
                    identity = (
                        getattr(row, f"src_{source_key}"),
                        getattr(row, f"dst_{target_key}"),
                    )
                    links[name][identity] += 1
                    break
            else:
                unmatched += 1
        samples = Counter(
            {
                row.name: row.samples
                for row in trace.query(
                    "SELECT t.name AS name, COUNT(*) AS samples FROM counter c "
                    "JOIN counter_track t ON t.id = c.track_id "
                    "WHERE t.name GLOB 'engine/*' GROUP BY t.id"
                )
            }
        )
        problems = {
            row.name: row.value
            for row in trace.query(
                "SELECT name, SUM(value) AS value FROM stats WHERE value > 0 "
                "AND severity IN ('error', 'data_loss') GROUP BY name"
            )
        }
    return {
        "links": links,
        "unmatched": unmatched,
        "samples": samples,
        "problems": problems,
    }


def timeline_checks(data, results, registry) -> dict[str, dict]:
    """The exported timeline links and counts what the events recorded."""
    with tempfile.TemporaryDirectory(prefix="insight-timeline-") as temporary:
        registry.create("reporter", "perfetto", {}).render(
            ReportContext([data], results), Path(temporary)
        )
        imported = imported_timeline(Path(temporary) / "timeline.json")
    checks = {
        "timeline.import": {
            "status": status_of(not imported["problems"] and not imported["unmatched"]),
            "import_errors": imported["problems"],
            "arrows_between_unexpected_slices": imported["unmatched"],
        }
    }
    has_groups = bool(data.events("group"))
    for name, expected in expected_links(data).items():
        actual = imported["links"][name]
        if not has_groups and "group" in FLOWS[name][0] + FLOWS[name][2]:
            checks[f"timeline.{name}"] = {
                "status": NOT_APPLICABLE,
                "reason": "only fully async runs record groups",
            }
            continue
        checks[f"timeline.{name}"] = {
            "status": status_of(bool(expected) and expected == actual),
            "expected": expected.total(),
            "correct": (expected & actual).total(),
            "missing": sorted((expected - actual).elements(), key=str)[:10],
            "unexpected": sorted((actual - expected).elements(), key=str)[:10],
        }
    recorded = Counter()
    for event in data.events("engine"):
        values = dict(event.attrs.get("gauges", {}))
        values["preemptions"] = event.attrs.get("counters", {}).get("preemptions")
        for key, value in values.items():
            if number(value):
                recorded[f"engine/replica-{event.attrs.get('replica')} {key}"] += 1
    if recorded:
        checks["timeline.engine_counters"] = {
            "status": status_of(recorded == imported["samples"]),
            "recorded_samples": dict(recorded),
            "imported_samples": dict(imported["samples"]),
        }
    return checks


def run_checks(data, results, registry, timeline: bool = False) -> dict[str, dict]:
    """Every exit check of one run, by name."""
    mode = run_mode(data)
    steps = data.selected("step")
    checks = {
        "steps.recorded": {"status": status_of(bool(steps)), "steps": len(steps)},
        **stage_checks(data, results, mode),
        **staleness_checks(data, results, mode),
        "trainer_wait.identity": trainer_wait_check(data, results, mode),
        "tokens.engine_reconciliation": token_check(data, results),
    }
    # No analyzer failed, and every unavailable result says why.
    errors = {n: r.coverage for n, r in results.items() if r.reason == "analyzer_error"}
    checks["analyzers.no_error"] = {"status": status_of(not errors), "errors": errors}
    unexplained = [n for n, r in results.items() if r.status != "ok" and not r.reason]
    checks["analyzers.reasons"] = {
        "status": status_of(not unexplained),
        "without_reason": unexplained,
    }
    if timeline:
        checks.update(timeline_checks(data, results, registry))
    return checks


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--attempt", type=int)
    parser.add_argument(
        "--timeline",
        action="store_true",
        help="also import the timeline into Perfetto (needs the perfetto package)",
    )
    args = parser.parse_args()
    if args.timeline and TraceProcessor is None:
        parser.error("--timeline needs the perfetto package: pip install perfetto")
    registry = builtin_registry()
    try:
        data = build_dataset(args.run_dir, registry, attempt=args.attempt)
    except (OSError, ValueError) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2
    results = run_analysis(data, registry)
    checks = run_checks(data, results, registry, args.timeline)
    statuses = defaultdict(list)
    for name, result in sorted(results.items()):
        statuses[result.status].append(name)
    failed = sorted(n for n, c in checks.items() if c["status"] == FAIL)
    output = {
        "run_dir": str(args.run_dir),
        "state": data.health.get("state"),
        "mode": run_mode(data),
        "steps": len(data.selected("step")),
        "analyzers": dict(statuses),
        "checks": checks,
        "failed": failed,
        "status": FAIL if failed else PASS,
    }
    sys.stdout.write(json.dumps(output, indent=2, sort_keys=True, default=str) + "\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
