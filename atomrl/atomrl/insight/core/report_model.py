# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Stable report schema and shared presentation helpers; no domain calculations."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from atomrl.insight.api.reporting import ReportContext
from atomrl.insight.core.analysis_utils import indexed

SUMMARY_SCHEMA_VERSION = 1
SECTIONS = (
    ("L1 Outcome", ("stage_timing", "goodput", "learning")),
    (
        "L2 Pipeline",
        ("token_flow", "staleness", "rollout", "weight_sync", "bottleneck"),
    ),
    ("L3 GPU", ("kernels",)),
    ("L4 Hardware", ("allocation",)),
    ("Estimates", ()),
    ("NOT RUN", ()),
)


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
    return {
        "summary_schema_version": SUMMARY_SCHEMA_VERSION,
        "run_id": dataset.manifest.get("run_id", "unknown"),
        "attempt_id": dataset.manifest.get("attempt_id"),
        "state": dataset.health.get("state", "unknown"),
        "window": indexed(dataset).window.to_dict(),
        "provenance": {
            "config": dataset.manifest.get("config", {}),
            "versions": dataset.manifest.get("versions", {}),
            "sources": dataset.manifest.get("sources", {}),
            "dataset": dataset.manifest.get("dataset", "unknown"),
        },
        "coverage": {
            "diagnostics": indexed(dataset).diagnostics,
            "health": dict(dataset.health),
            "consistency": "files read independently; active attempts are not an atomic snapshot",
        },
        "metrics": dict(sorted(metrics.items())),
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


def format_metric(item: Mapping[str, Any]) -> str:
    """One formatting policy for Markdown and HTML, without changing raw values."""
    value = item.get("value")
    if value is None:
        return f"unavailable ({item.get('reason', 'missing_data')})"
    display = f"{value:.6g}" if isinstance(value, float) else str(value)
    suffix = f" [{item['status']}]" if item.get("status") != "ok" else ""
    return f"{display} {item.get('unit', '')}{suffix}".strip()


def write_text_atomic(path: Path, content: str) -> None:
    """Replace one complete output while cleaning up failed temporary writes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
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
