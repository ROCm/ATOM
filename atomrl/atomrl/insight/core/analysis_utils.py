# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Shared metric contracts and dataset access for offline analyzers."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from atomrl.insight.api.analysis import AnalysisResult
from atomrl.insight.api.dataset import RunDataset
from atomrl.insight.api.events import KNOWN_KINDS, InsightEvent
from atomrl.insight.core.dataset_builder import IndexedDataset


def indexed(dataset: RunDataset) -> IndexedDataset:
    """Adapt a protocol-only dataset without requiring new public properties."""
    if isinstance(dataset, IndexedDataset):
        return dataset
    records = [event for kind in KNOWN_KINDS for event in dataset.events(kind)]
    result = IndexedDataset(
        dataset.attempt_dir, dataset.manifest, dataset.health, records
    )
    result._kernels = list(dataset.kernel_intervals())
    result._annotations = list(dataset.annotations())
    result.diagnostics.append({"reason": "reader_coverage_unknown"})
    return result


def number(value: Any) -> bool:
    """Finite numeric observations, excluding booleans."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def metric(
    value: Any,
    unit: str,
    aggregation: str = "sum",
    samples: int = 0,
    reason: str | None = None,
    coverage: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Produce a version-one metric, retaining explicit missing-data reasons."""
    if isinstance(value, float) and not math.isfinite(value):
        value, reason = None, "nonfinite_value"
    result: dict[str, Any] = {
        "value": value,
        "unit": unit,
        "status": "unavailable" if value is None else "partial" if reason else "ok",
    }
    if value is not None:
        result.update(aggregation=aggregation, samples=samples)
    if result["status"] != "ok":
        result["reason"] = reason or "missing_data"
    if result["status"] == "partial":
        result["coverage"] = dict(
            coverage or {"fraction": None, "denominator": None, "basis": "unknown"}
        )
        result["coverage"].setdefault("denominator", samples if samples else None)
    return result


# Reasons that qualify a value without saying the analyzer lacked data: a
# caveat on how the value is measured, an option the user didn't pass, or a
# capability outside P2. They never downgrade an analyzer's status.
CAVEAT_REASONS = frozenset(
    {
        "batch_counts_not_kernel_work",
        "bucketed_response_lengths",
        "capacity_not_calibrated",
        "capture_completeness_unknown",
        "not_applicable",
        "not_in_p2",
        "target_not_supplied",
    }
)

# Reader counters that mean recorded events may be missing.
_LOSS_COUNTERS = (
    "truncated_final_line",
    "invalid_records",
    "sequence_gaps",
    "missing_initial_sequences",
)
_LOSS_REASONS = frozenset(
    {
        "health_unavailable",
        "manifest_unavailable",
        "no_events",
        "producer_invalid_events",
        "reader_coverage_unknown",
        "sink_record_loss",
        "unaligned_events",
    }
)


def record_loss(dataset: RunDataset) -> list[dict[str, Any]]:
    """Diagnostics meaning events may be missing, not every caveat.

    Correlation notes such as a final update still in flight, or clock
    uncertainty, don't lose records, so they don't make counts partial.
    """
    lost = []
    for item in indexed(dataset).diagnostics:
        if item.get("reason") in _LOSS_REASONS or any(
            number(item.get(key)) and item.get(key) > 0 for key in _LOSS_COUNTERS
        ):
            lost.append(item)
    return lost


def result(
    name: str,
    metrics: Mapping[str, Any],
    *,
    tables: Mapping[str, Any] | None = None,
    details: Mapping[str, Any] | None = None,
) -> AnalysisResult:
    """Derive analyzer status from its metric statuses rather than hiding gaps.

    An analyzer is ``unavailable`` when it produced no value, ``partial`` when
    a value it produced lacks data, and ``ok`` otherwise. A metric that is
    unavailable on its own (its input isn't recorded) is listed with its
    reason; it doesn't make the values beside it partial. Caveats in
    ``CAVEAT_REASONS`` never downgrade the analyzer. The analyzer's reason is
    the most common reason among the metrics that downgraded it.
    """
    statuses = [item["status"] for item in metrics.values()]
    gaps = [
        item.get("reason") or "missing_data"
        for item in metrics.values()
        if item["status"] == "partial" and item.get("reason") not in CAVEAT_REASONS
    ]
    if not statuses or all(s == "unavailable" for s in statuses):
        status = "unavailable"
        gaps = [item.get("reason") or "missing_data" for item in metrics.values()]
    else:
        status = "partial" if gaps else "ok"
    reason = max(sorted(set(gaps)), key=gaps.count) if gaps else None
    return AnalysisResult(
        name,
        status,
        {
            "metrics": dict(metrics),
            "tables": dict(tables or {}),
            "details": dict(details or {}),
        },
        None if status == "ok" else (reason or "missing_data"),
        {
            "metrics_available_fraction": (
                sum(s != "unavailable" for s in statuses) / len(statuses)
                if statuses
                else 0
            )
        },
    )


def percentile(values: Sequence[float], fraction: float) -> float | None:
    """Nearest-rank empirical percentile, with no invented sample on empty input."""
    return (
        sorted(values)[max(0, math.ceil(len(values) * fraction) - 1)]
        if values
        else None
    )


def config(dataset: RunDataset, name: str, default: Any = None) -> Any:
    """Read the allowlisted dotted configuration snapshot."""
    return dataset.manifest.get("config", {}).get("snapshot", {}).get(name, default)


def gpu_count(dataset: RunDataset, role: str | None = None) -> int | None:
    """Count physical devices once even when learner and rollout share them."""
    sources = dataset.manifest.get("sources", {})
    devices = set()
    for source in sources.values() if isinstance(sources, Mapping) else sources:
        if role and role not in str(source.get("role", "")):
            continue
        host = source.get("boot_id") or source.get("host")
        for gpu in source.get("gpus", ()):
            identity = gpu.get("uuid") or gpu.get("pci_bus_id")
            if host and identity:
                devices.add((host, identity))
    return len(devices) or None


def selected_steps(dataset: RunDataset) -> list[InsightEvent]:
    """Selected step observations ordered by their native step number."""
    return sorted(
        indexed(dataset).selected("step"),
        key=lambda e: e.step if e.step is not None else -1,
    )


def options_checked(options: Mapping[str, Any], allowed: set[str]) -> dict[str, Any]:
    """Reject misspelled plugin options at construction."""
    if set(options) - allowed:
        raise ValueError(f"unknown options: {sorted(set(options) - allowed)}")
    return dict(options)
