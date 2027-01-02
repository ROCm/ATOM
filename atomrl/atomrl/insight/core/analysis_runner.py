# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Dependency-ordered offline execution with explicit per-analyzer failures."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

from atomrl.insight.api.analysis import AnalysisResult
from atomrl.insight.api.dataset import RunDataset
from atomrl.insight.core.registry import PluginRegistry

LOGGER = logging.getLogger(__name__)
DEFAULT_ANALYZERS = (
    "stage_timing",
    "token_flow",
    "staleness",
    "rollout",
    "weight_sync",
    "learning",
    "allocation",
    "kernels",
    "goodput",
    "bottleneck",
)


def run_analysis(
    dataset: RunDataset,
    registry: PluginRegistry,
    selected: Sequence[str] | None = None,
    options: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, AnalysisResult]:
    """Execute each node once; missing optional observations remain plugin concerns.

    Raises:
        ValueError: Unknown analyzers, invalid plugin options, or dependency cycles.
    """
    results, plugins, active = {}, {}, set()

    def visit(name: str) -> None:
        if name in results:
            return
        if name in active:
            raise ValueError(f"analyzer dependency cycle at {name}")
        if name not in plugins:
            plugins[name] = registry.create(
                "analyzer", name, (options or {}).get(name, {})
            )
        plugin = plugins[name]
        requirements = plugin.requirements()
        active.add(name)
        for dependency in requirements.analyzers:
            visit(dependency)
        active.remove(name)
        missing = [
            kind for kind in requirements.event_kinds if not dataset.events(kind)
        ]
        missing += [
            producer
            for producer in requirements.artifacts
            if not any(
                a.get("producer") == producer
                for a in dataset.manifest.get("artifacts", [])
            )
        ]
        if missing:
            results[name] = AnalysisResult(
                name,
                "unavailable",
                reason="missing_inputs",
                coverage={"missing": missing},
            )
            return
        try:
            results[name] = plugin.analyze(
                dataset, {key: results[key] for key in requirements.analyzers}
            )
        except Exception as exc:
            LOGGER.exception("Insight analyzer %s failed", name)
            results[name] = AnalysisResult(
                name,
                "unavailable",
                reason="analyzer_error",
                coverage={"exception": type(exc).__name__, "detail": str(exc)},
            )

    for name in selected if selected is not None else DEFAULT_ANALYZERS:
        visit(name)
    return results
