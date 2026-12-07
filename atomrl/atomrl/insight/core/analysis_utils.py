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


def result(
    name: str,
    metrics: Mapping[str, Any],
    *,
    tables: Mapping[str, Any] | None = None,
    details: Mapping[str, Any] | None = None,
) -> AnalysisResult:
    """Derive analyzer status from its metric statuses rather than hiding gaps."""
    statuses = [item["status"] for item in metrics.values()]
    status = (
        "unavailable"
        if not statuses or all(s == "unavailable" for s in statuses)
        else "partial" if any(s != "ok" for s in statuses) else "ok"
    )
    return AnalysisResult(
        name,
        status,
        {
            "metrics": dict(metrics),
            "tables": dict(tables or {}),
            "details": dict(details or {}),
        },
        None if status == "ok" else "incomplete_inputs",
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
