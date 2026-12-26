# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Observed GPU interval unions and overlap, never capacity estimates."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping
from typing import Any

from atomrl.insight.api.analysis import AnalysisResult, DataRequirements
from atomrl.insight.api.dataset import RunDataset
from atomrl.insight.core.analysis_utils import indexed, metric, options_checked, result
from atomrl.insight.core.intervals import (
    IntervalMeasure,
    difference,
    duration,
    intersection,
    union,
)

CLASSIFIER_VERSION = 3
# Regular expressions searched in the lowercase kernel name, first match wins.
CATEGORY_PATTERNS = (
    (
        "communication",
        (
            "nccl",
            "rccl",
            "allreduce",
            "all_reduce",
            "allgather",
            "reduce_scatter",
            "mori",
        ),
    ),
    # Tensile / hipBLASLt GEMM kernels are named Cijk_<layout>_...
    # "gemma" is a model name, not a GEMM.
    ("gemm", ("gemm(?!a)", "matmul", "(?<!ge)mma", "cijk_")),
    ("attention", ("attention", "flash", "fmha")),
    ("copy", ("memcpy", "copy")),
    ("pointwise", ("elementwise", "pointwise", "rmsnorm", "layernorm", "activation")),
)


def classify(name: str) -> str:
    """Conservative, versioned name rules; no FLOP or MFU inference."""
    lower = name.lower()
    return next(
        (
            category
            for category, patterns in CATEGORY_PATTERNS
            if any(re.search(p, lower) for p in patterns)
        ),
        "other",
    )


def device_identity(data: RunDataset, source: str, device: int) -> str:
    """Use a physical identity only when the profiler index mapping is explicit."""
    info = data.manifest.get("sources", {}).get(source, {})
    mapping = info.get("profiler_gpu_map", {})
    uuid = mapping.get(str(device))
    if uuid and info.get("host"):
        return f"{info.get('boot_id') or info['host']}/{uuid}"
    # gpuId is not necessarily CUDA_VISIBLE_DEVICES order.
    return f"{source}/profiler-device-{device}"


class Kernels:
    """Compute per-device unions and preserve unaligned sources as unknown."""

    def __init__(self, options: Mapping[str, Any]) -> None:
        options_checked(options, set())

    def requirements(self) -> DataRequirements:
        """Attempt trace coverage is diagnosed by the reader."""
        return DataRequirements(artifacts=("rtl",))

    def analyze(
        self, dataset: RunDataset, upstream: Mapping[str, AnalysisResult]
    ) -> AnalysisResult:
        """Clip intervals before measuring compute/communication overlap."""
        data = indexed(dataset)
        alignment = data.alignment
        grouped, top = defaultdict(lambda: defaultdict(list)), defaultdict(
            lambda: [0, 0]
        )
        unaligned = aligned = 0
        busy_tracks = []
        device_sources = defaultdict(set)
        for kernel in data.kernel_intervals():
            left = alignment.convert(kernel.source_id, kernel.start_ns, kernel.clock)
            right = alignment.convert(kernel.source_id, kernel.end_ns, kernel.clock)
            if left is None or right is None:
                unaligned += 1
                continue
            clips = intersection(
                [(left[0], right[0])], [(data.window.start_ns, data.window.end_ns)]
            )
            if not clips:
                continue
            aligned += 1
            category = kernel.category or classify(kernel.name)
            identity = device_identity(data, kernel.source_id, kernel.device)
            device_sources[identity].add(kernel.source_id)
            grouped[identity][category].extend(clips)
            top[(identity, kernel.name, category)][0] += sum(b - a for a, b in clips)
            top[(identity, kernel.name, category)][1] += 1
        devices, stages = [], []
        stage_intervals = defaultdict(list)
        for event in data.events("span"):
            if (
                event.name.startswith("rl.stage.")
                and event.source_id == "controller"
                and event.clock == "wall"
                and event.start_ns is not None
                and event.end_ns is not None
            ):
                stage_intervals[event.name].extend(
                    intersection(
                        [(event.start_ns, event.end_ns)],
                        [(data.window.start_ns, data.window.end_ns)],
                    )
                )
        local_stages = defaultdict(lambda: defaultdict(list))
        for annotation in data.annotations():
            if not annotation.name.startswith("rl.stage."):
                continue
            start = alignment.convert(
                annotation.source_id, annotation.start_ns, annotation.clock
            )
            end = alignment.convert(
                annotation.source_id, annotation.end_ns, annotation.clock
            )
            if start and end:
                local_stages[annotation.source_id][annotation.name].extend(
                    intersection(
                        [(start[0], end[0])],
                        [(data.window.start_ns, data.window.end_ns)],
                    )
                )
        for identity, categories in sorted(grouped.items()):
            comm = union(categories.get("communication", []))
            compute = union(
                [
                    interval
                    for category, values in categories.items()
                    if category != "communication"
                    for interval in values
                ]
            )
            busy = union(comm + compute)
            overlap = duration(intersection(comm, compute))
            devices.append(
                {
                    "device": identity,
                    "observed_busy_s": duration(busy) / 1e9,
                    "observed_busy_ratio": (
                        duration(busy) / 1e9 / data.window.wall_time_s
                        if data.window.wall_time_s
                        else None
                    ),
                    "communication_s": duration(comm) / 1e9,
                    "compute_s": duration(compute) / 1e9,
                    "overlap_s": overlap / 1e9,
                    "exposed_communication_s": (duration(comm) - overlap) / 1e9,
                    "idle_s": None,
                    "unknown_s": max(0, data.window.wall_time_s - duration(busy) / 1e9),
                    "physical_mapping": (
                        "verified" if "/profiler-device-" not in identity else "unknown"
                    ),
                }
            )
            busy_tracks.extend(
                {"device": identity, "start_ns": a, "end_ns": b} for a, b in busy
            )
            busy_measure, comm_measure, compute_measure = (
                IntervalMeasure(busy),
                IntervalMeasure(comm),
                IntervalMeasure(compute),
            )
            local = defaultdict(list)
            for source in device_sources[identity]:
                for name, intervals in local_stages[source].items():
                    local[name].extend(intervals)
            locally_marked = union(
                interval for intervals in local.values() for interval in intervals
            )
            effective = {
                name: union(
                    local.get(name, [])
                    + difference(stage_intervals.get(name, []), locally_marked)
                )
                for name in local.keys() | stage_intervals.keys()
            }
            for name, intervals in sorted(effective.items()):
                stages.append(
                    {
                        "device": identity,
                        "stage": name,
                        "attribution": (
                            "local_annotations_then_controller_fallback"
                            if local
                            else "controller_fallback"
                        ),
                        "observed_busy_s": busy_measure.within(intervals) / 1e9,
                        "observed_communication_s": comm_measure.within(intervals)
                        / 1e9,
                        "observed_compute_s": compute_measure.within(intervals) / 1e9,
                    }
                )
            attributed = union(
                interval for intervals in effective.values() for interval in intervals
            )
            stages.append(
                {
                    "device": identity,
                    "stage": "unattributed",
                    "attribution": "outside_known_stages",
                    "observed_busy_s": (
                        duration(busy) - busy_measure.within(attributed)
                    )
                    / 1e9,
                    "observed_communication_s": (
                        duration(comm) - comm_measure.within(attributed)
                    )
                    / 1e9,
                    "observed_compute_s": (
                        duration(compute) - compute_measure.within(attributed)
                    )
                    / 1e9,
                }
            )
        total = sum(d["observed_busy_s"] for d in devices)
        coverage = {
            "fraction": aligned / (aligned + unaligned) if aligned + unaligned else 0,
            "denominator": aligned + unaligned,
            "basis": "aligned_trace_records",
            "capture_completeness": "unknown",
        }
        metrics = {
            "rl.gpu.observed_busy": metric(
                total if devices else None,
                "GPU-s",
                "per_trace_device_union",
                aligned,
                "capture_and_physical_mapping_require_validation",
                coverage,
            ),
            "rl.gpu.idle": metric(None, "GPU-s", reason="capture_completeness_unknown"),
            "rl.gpu.mfu": metric(None, "ratio", reason="not_in_p2"),
        }
        kernels = [
            {
                "device": key[0],
                "name": key[1],
                "category": key[2],
                "duration_s": value[0] / 1e9,
                "calls": value[1],
            }
            for key, value in sorted(
                top.items(), key=lambda item: (-item[1][0], item[0])
            )
        ]
        return result(
            "kernels",
            metrics,
            tables={"kernels": kernels, "gpu_devices": devices, "gpu_stages": stages},
            details={
                "classifier_version": CLASSIFIER_VERSION,
                "unaligned_records": unaligned,
                "busy_tracks": busy_tracks,
                "category_source": "kernel_name_rules",
                "duration_note": "kernel duration sums can exceed elapsed time; busy uses unions",
            },
        )
