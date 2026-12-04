# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The normalized records analyzers read. Readers build them; analyzers never read files."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from atomrl.insight.api.events import InsightEvent


@dataclass(frozen=True)
class KernelInterval:
    """One GPU kernel execution from a profiler artifact."""

    name: str
    source_id: str
    device: int  # the device index the tool reported
    start_ns: int
    end_ns: int
    clock: str  # the clock domain of start_ns and end_ns
    category: str | None = None


@dataclass(frozen=True)
class Annotation:
    """A named region, such as a stage marker, from a profiler artifact."""

    name: str
    source_id: str
    start_ns: int
    end_ns: int
    clock: str


class RunDataset(Protocol):
    """One attempt's manifest, health record, events and profiler records."""

    @property
    def attempt_dir(self) -> str:
        """The attempt directory the dataset was built from."""

    @property
    def manifest(self) -> Mapping[str, Any]:
        """The attempt's manifest."""

    @property
    def health(self) -> Mapping[str, Any]:
        """The attempt's last health record."""

    def events(self, kind: str) -> Sequence[InsightEvent]:
        """Events of one kind, ordered by source and sequence."""

    def kernel_intervals(self) -> Sequence[KernelInterval]:
        """Kernel intervals from every profiler artifact."""

    def annotations(self) -> Sequence[Annotation]:
        """Annotations from every profiler artifact."""
