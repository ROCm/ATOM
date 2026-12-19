# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Stable report schema and shared output helpers; no domain calculations.

The summary model built here is the single source of every report output:
``summary.json`` serializes it, and the Markdown and HTML reporters render the
values they show from it (see ``report_view``). Besides the analyzers' results
it carries presentation inputs that are plain arithmetic on those results
(``derived``), the header facts read from the manifest and health record
(``header``), and the incidents derived from statuses and diagnostics
(``incidents``).
"""

from __future__ import annotations

import csv
import io
import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from atomrl.insight.api.reporting import ReportContext
from atomrl.insight.core.analysis_utils import indexed

SUMMARY_SCHEMA_VERSION = 1
INCIDENTS_SCHEMA_VERSION = 1

# Diagnostics that mean events or trace records may be missing or misplaced.
_DIAGNOSTIC_INCIDENTS = {
    "sink_record_loss": ("record_loss", "error"),
    "producer_invalid_events": ("record_loss", "error"),
    "no_events": ("record_loss", "error"),
    "manifest_unavailable": ("missing_input", "error"),
    "health_unavailable": ("missing_input", "warning"),
    "invalid_artifact": ("missing_input", "warning"),
    "unaligned_events": ("unaligned_events", "warning"),
    "invalid_or_duplicate_identity": ("correlation", "warning"),
    "incomplete_update_link": ("correlation", "warning"),
    "sync_precedes_update": ("correlation", "warning"),
}


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _ratio(part: Any, whole: Any) -> float | None:
    if _number(part) and _number(whole) and whole > 0:
        return part / whole
    return None


def _config(manifest: Mapping[str, Any], key: str, default: Any = None) -> Any:
    snapshot = manifest.get("config", {}).get("snapshot", {})
    return snapshot.get(key, default) if isinstance(snapshot, Mapping) else default


def _header(dataset: Any, results: Mapping[str, Any]) -> dict[str, Any]:
    """Job, pools, provenance and coverage facts for the report header."""
    manifest, health = dataset.manifest, dataset.health
    fully_async = _config(manifest, "controller.ray.fully_async", {}) or {}
    if isinstance(fully_async, Mapping) and fully_async.get("enabled"):
        mode = "fully async"
    elif _config(manifest, "controller.ray.one_step_off_policy"):
        mode = "one-step off-policy"
    elif manifest.get("config"):
        mode = "synchronous"
    else:
        mode = None
    gpus: dict[str, set] = {"learner": set(), "rollout": set()}
    hosts, host_names, replicas = set(), set(), set()
    for source in manifest.get("sources", {}).values():
        host = source.get("boot_id") or source.get("host")
        role = str(source.get("role", ""))
        # A fused learner group registers as "actor+ref"; match the way
        # gpu_count does, by substring.
        pool = (
            "rollout" if "rollout" in role else "learner" if "actor" in role else None
        )
        for gpu in source.get("gpus", ()):
            identity = gpu.get("uuid") or gpu.get("pci_bus_id") or gpu.get("index")
            if pool:
                gpus[pool].add((host, identity))
            hosts.add(host)
            if source.get("host"):
                host_names.add(str(source["host"]))
        if pool == "rollout" and source.get("replica") is not None:
            replicas.add(source.get("replica"))
    engine_replicas = (
        (health.get("collectors", {}) or {}).get("engine", {}) or {}
    ).get("replicas")
    model_name = _config(manifest, "policy.model_name")
    provenance = manifest.get("provenance", {}) or {}
    versions = provenance.get("versions", {}) or manifest.get("versions", {}) or {}
    seeds = provenance.get("seeds", {}) or {}
    sinks = health.get("sinks", {}) or {}
    written = dropped = 0
    for sink in sinks.values():
        written += sink.get("written", 0) if _number(sink.get("written")) else 0
        lost = sink.get("dropped", {})
        if isinstance(lost, Mapping):
            dropped += sum(v for v in lost.values() if _number(v))
        elif _number(lost):
            dropped += lost
    engine = (health.get("collectors", {}) or {}).get("engine", {}) or {}
    kernels = results.get("kernels")
    return {
        "job": {
            "algorithm": _config(manifest, "algorithm.name"),
            "model": str(model_name).rstrip("/").split("/")[-1] if model_name else None,
            "mode": mode,
            "staleness_threshold": (
                fully_async.get("staleness_threshold")
                if isinstance(fully_async, Mapping) and fully_async.get("enabled")
                else None
            ),
            "partial_rollout": (
                fully_async.get("partial_rollout")
                if isinstance(fully_async, Mapping) and fully_async.get("enabled")
                else None
            ),
            "training_backend": _config(manifest, "policy.training_backend"),
            "generation_backend": _config(manifest, "policy.generation_backend"),
            "weight_sync_backend": _config(manifest, "weight_sync.backend"),
        },
        "pools": {
            "learner_gpus": len(gpus["learner"]) or None,
            "rollout_gpus": len(gpus["rollout"]) or None,
            # Replicas the run actually had: num_workers counts TP ranks
            # (ATOM TP8 has 8 workers and 1 replica).
            "rollout_replicas": len(replicas) or engine_replicas or None,
            "nodes": len(hosts) or _config(manifest, "cluster.num_nodes"),
            "node_names": sorted(host_names) or None,
        },
        "provenance": {
            "atom": versions.get("atom"),
            "atomrl": versions.get("atomrl"),
            "torch": versions.get("torch"),
            "rocm": provenance.get("rocm"),
            "hip": provenance.get("hip"),
            "gpu": provenance.get("gpu") or None,
            "config_hash": (manifest.get("config", {}) or {}).get("hash"),
            "seed": seeds.get("seed", _config(manifest, "seed")),
        },
        "coverage": {
            "events_written": written if sinks else None,
            "events_dropped": dropped if sinks else None,
            "invalid_events": health.get("invalid_events"),
            "engine_replicas": engine.get("replicas"),
            "engine_snapshots": engine.get("snapshots"),
            "engine_resets": engine.get("resets"),
            "engine_timeouts": engine.get("timeouts"),
            "kernel_traces": kernels.status if kernels is not None else "not_run",
            "kernel_traces_reason": kernels.reason if kernels is not None else None,
            "ras": "not_running",
        },
    }


def _derived(analyses: Mapping[str, Any], metrics: Mapping[str, Any]) -> dict:
    """Shares and counts the reports show, computed once on analyzer results."""
    timing = analyses.get("stage_timing", {}).get("details", {})
    total = timing.get("step_total_s")
    stage_share = {
        name: _ratio(seconds, total)
        for name, seconds in timing.get("stage_totals_s", {}).items()
    }
    if "untracked_s" in timing:
        stage_share["untracked"] = _ratio(timing["untracked_s"], total)
    # The same totals per observed step, shown beside each share.
    steps = timing.get("step_count")
    stage_seconds = {
        name: _ratio(seconds, steps)
        for name, seconds in timing.get("stage_totals_s", {}).items()
    }
    if "untracked_s" in timing:
        stage_seconds["untracked"] = _ratio(timing["untracked_s"], steps)
    states = {
        key.removeprefix("rl.rollout.state."): item.get("value")
        for key, item in metrics.items()
        if key.startswith("rl.rollout.state.") and _number(item.get("value"))
    }
    state_total = sum(states.values())
    outcomes = analyses.get("weight_sync", {}).get("details", {}).get("outcomes") or {}
    return {
        "stage_share": stage_share,
        "stage_seconds_per_step": stage_seconds,
        "rollout_submission_share": {
            name: _ratio(seconds, state_total) for name, seconds in states.items()
        },
        # Attempts by (sync_id, retry): failed, or started and never completed.
        "weight_sync": {
            "syncs": sum(outcomes.values()) if "weight_sync" in analyses else None,
            "failed": (
                outcomes.get("failed", 0) + outcomes.get("unfinished", 0)
                if "weight_sync" in analyses
                else None
            ),
        },
    }


def derive_incidents(model: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Incidents found in the recorded evidence, one per finding.

    The rules are deliberately simple and only restate recorded facts:
    - ``record_loss``, ``missing_input``, ``unaligned_events`` and
      ``correlation`` come from the dataset's collection diagnostics.
    - ``weight_sync_failed`` counts sync attempts (sync_id, retry) that never
      completed: failed, or started and cut off (a killed run).
    - ``engine_reset`` comes from a rollout replica's counter resets.
    - ``unaligned_kernels`` counts trace records the clock model couldn't map.
    - ``analyzer_error`` is an analyzer that raised.
    They aren't MORI RAS incidents (track R); the reliability reader adds those.
    """
    incidents = []

    def add(kind, severity, source, detail):
        incidents.append(
            {
                "id": f"inc-{len(incidents) + 1:04d}",
                "kind": kind,
                "severity": severity,
                "source": source,
                "detail": detail,
            }
        )

    for item in model["coverage"]["diagnostics"]:
        mapped = _DIAGNOSTIC_INCIDENTS.get(item.get("reason"))
        if mapped:
            add(mapped[0], mapped[1], "collection_diagnostics", dict(item))
    analyses = model["analyses"]
    failed = model["derived"]["weight_sync"]["failed"]
    if failed:
        add(
            "weight_sync_failed",
            "error",
            "weight_sync",
            {"count": failed, "syncs": model["derived"]["weight_sync"]["syncs"]},
        )
    for row in model["tables"].get("rollout_replicas", []):
        if _number(row.get("resets")) and row["resets"] > 0:
            add(
                "engine_reset",
                "warning",
                "rollout",
                {"replica": row.get("replica"), "resets": row["resets"]},
            )
    unaligned = analyses.get("kernels", {}).get("details", {}).get("unaligned_records")
    if _number(unaligned) and unaligned > 0:
        add("unaligned_kernels", "warning", "kernels", {"records": unaligned})
    for name, analysis in sorted(analyses.items()):
        if analysis.get("reason") == "analyzer_error":
            add("analyzer_error", "error", name, {"analyzer": name})
    return incidents


def build_report_model(context: ReportContext) -> dict[str, Any]:
    """Organize computed values, including every unavailable analysis."""
    dataset = context.datasets[0]
    metrics, tables, series, analyses, not_run = {}, {}, [], {}, []
    for name, analysis in sorted(context.results.items()):
        for key, value in sorted(analysis.values.get("metrics", {}).items()):
            if key in metrics:
                raise ValueError(f"duplicate report metric: {key}")
            metrics[key] = dict(value)
        details = dict(analysis.values.get("details", {}))
        details.pop(
            "busy_tracks", None
        )  # Timeline-only intervals are not report tables.
        series.extend(details.pop("series", []))
        tables.update(analysis.values.get("tables", {}))
        analyses[name] = {
            "status": analysis.status,
            "reason": analysis.reason,
            "coverage": dict(analysis.coverage),
            "details": details,
        }
        if analysis.status == "unavailable":
            not_run.append({"analyzer": name, "reason": analysis.reason})
    model = {
        "summary_schema_version": SUMMARY_SCHEMA_VERSION,
        "run_id": dataset.manifest.get("run_id", "unknown"),
        "attempt_id": dataset.manifest.get("attempt_id"),
        "state": dataset.health.get("state", "unknown"),
        "window": indexed(dataset).window.to_dict(),
        "header": _header(dataset, context.results),
        "provenance": {
            "config": dataset.manifest.get("config", {}),
            "versions": dataset.manifest.get("versions", {}),
            "sources": dataset.manifest.get("sources", {}),
            "dataset": dataset.manifest.get("dataset", "unknown"),
            "recorded": dataset.manifest.get("provenance", {}),
        },
        "coverage": {
            "diagnostics": indexed(dataset).diagnostics,
            "health": dict(dataset.health),
            "consistency": "files read independently; active attempts are not an atomic snapshot",
        },
        "metrics": dict(sorted(metrics.items())),
        "derived": _derived(analyses, metrics),
        "series": series,
        "tables": tables,
        "analyses": analyses,
        "not_run": not_run,
        "extensions": {
            "ras": "not_enabled",
            "power": "not_in_p2",
            "precise_token_versions": "p3",
        },
    }
    model["incidents"] = derive_incidents(model)
    return model


def write_text_atomic(path: Path, content: str) -> None:
    """Replace one complete UTF-8 output while cleaning up failed temporary writes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        # mkstemp creates 0600; a report is as readable as an ordinary file.
        umask = os.umask(0)
        os.umask(umask)
        os.chmod(temporary, 0o666 & ~umask)
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def encode_json(value: Any) -> str:
    """Strict JSON rejects nonfinite domain results rather than serializing NaN."""

    def plain(obj: Any) -> Any:
        if isinstance(obj, Mapping):
            return {key: plain(item) for key, item in obj.items()}
        if isinstance(obj, (tuple, list)):
            return [plain(item) for item in obj]
        return obj

    return json.dumps(
        plain(value), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
    )


KERNEL_COLUMNS = ("device", "name", "category", "duration_s", "calls")


def write_side_files(model: Mapping[str, Any], out_dir: Path) -> None:
    """Write ``incidents.json`` always, and ``kernels.csv`` when kernels exist."""
    write_text_atomic(
        out_dir / "incidents.json",
        encode_json(
            {
                "incidents_schema_version": INCIDENTS_SCHEMA_VERSION,
                "run_id": model["run_id"],
                "attempt_id": model["attempt_id"],
                "definition": "derived from collection diagnostics and analyzer "
                "results; MORI RAS incidents are not included (track R)",
                "incidents": model["incidents"],
            }
        )
        + "\n",
    )
    rows = model["tables"].get("kernels", [])
    if not rows:
        return
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=KERNEL_COLUMNS, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                key: (
                    "'" + value
                    if isinstance(value, str)
                    and value.lstrip().startswith(("=", "+", "-", "@"))
                    else value
                )
                for key, value in row.items()
            }
        )
    write_text_atomic(out_dir / "kernels.csv", output.getvalue())
