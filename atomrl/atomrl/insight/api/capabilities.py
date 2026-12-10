# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""What a profiler can capture, read before anything optional is called."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ProfilerCapabilities:
    """A profiler's capabilities in one mode; analyzers state coverage from them."""

    requires_preload: bool = False
    supports_runtime_capture: bool = False
    supports_kernel_trace: bool = False
    supports_graph_trace: bool = False
    supports_hardware_counters: bool = False
    supports_collective_trace: bool = False
    records_annotations: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Return the capabilities as a dictionary."""
        return asdict(self)
