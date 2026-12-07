# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Observed memory and GPU allocation, without model-size guesses."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from atomrl.insight.api.analysis import AnalysisResult, DataRequirements
from atomrl.insight.api.dataset import RunDataset
from atomrl.insight.core.analysis_utils import (
    gpu_count,
    indexed,
    metric,
    number,
    options_checked,
    result,
)


class Allocation:
    """Deduplicate colocated devices and retain allocator peaks separately."""

    def __init__(self, options: Mapping[str, Any]) -> None:
        options_checked(options, set())

    def requirements(self) -> DataRequirements:
        """Manifest allocation remains useful without memory samples."""
        return DataRequirements()

    def analyze(
        self, dataset: RunDataset, upstream: Mapping[str, AnalysisResult]
    ) -> AnalysisResult:
        """Report recorded peaks, not inferred free memory or allocation advice."""
        data = indexed(dataset)
        devices = gpu_count(data)
        metrics = {
            "rl.allocated.gpus": metric(devices, "GPU", "physical_device_count", 1),
            "rl.allocated.gpu_seconds": metric(
                devices * data.window.wall_time_s if devices else None,
                "GPU-s",
                "allocation_integral",
                1,
            ),
        }
        rows = []
        for event in data.selected("step"):
            for key, value in event.attrs.get("metrics", {}).items():
                if key.startswith("mem/") and number(value):
                    rows.append({"step": event.step, "source": key, "value": value})
        for key in sorted({r["source"] for r in rows}):
            values = [r["value"] for r in rows if r["source"] == key]
            metrics["rl.memory." + key.removeprefix("mem/").replace("/", ".")] = metric(
                max(values),
                "GiB" if key.endswith("_gb") else "source_unit",
                "observed_max",
                len(values),
            )
        metrics["rl.memory.headroom"] = metric(
            None, "bytes", reason="device_capacity_and_concurrent_peak_not_recorded"
        )
        return result(
            "allocation",
            metrics,
            tables={"memory": rows},
            details={
                "allocation_assumption": "manifest devices allocated throughout selected window",
                "recommendation": "requires calibrated capacity and measured memory headroom",
            },
        )
