# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Analyzer contracts, for one run and across runs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from atomrl.insight.api.dataset import RunDataset

STATUS_OK = "ok"
STATUS_PARTIAL = "partial"
STATUS_UNAVAILABLE = "unavailable"
STATUSES = (STATUS_OK, STATUS_PARTIAL, STATUS_UNAVAILABLE)


@dataclass(frozen=True)
class DataRequirements:
    """What an analyzer needs before it can run.

    Attributes:
        event_kinds: Event kinds it reads.
        artifacts: Artifact producers it reads, such as ``rtl``.
        analyzers: Other analyzers whose results it uses; they run first.
    """

    event_kinds: tuple[str, ...] = ()
    artifacts: tuple[str, ...] = ()
    analyzers: tuple[str, ...] = ()


@dataclass(frozen=True)
class AnalysisResult:
    """An analyzer's output. A value is never built on data that isn't there.

    Attributes:
        analyzer: The analyzer's registered name.
        status: ``ok``, ``partial`` or ``unavailable``.
        values: The results.
        reason: Why the result isn't ``ok``.
        coverage: What part of the window or of the sources it covers.
    """

    analyzer: str
    status: str
    values: Mapping[str, Any] = field(default_factory=dict)
    reason: str | None = None
    coverage: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}, got {self.status!r}")
        if self.status != STATUS_OK and not self.reason:
            raise ValueError("a result that isn't ok needs a reason")


@dataclass(frozen=True)
class CompareOptions:
    """Options for a comparison across runs."""

    mode: str = "steps"
    common_steps: bool = False
    metric: str | None = None
    target: float | None = None
    budget: float | None = None
    smoothing: int = 1
    direction: str = "max"


@runtime_checkable
class Analyzer(Protocol):
    """Computes one diagnostic from one run."""

    def requirements(self) -> DataRequirements:
        """Return what the analyzer needs."""

    def analyze(
        self, dataset: RunDataset, upstream: Mapping[str, AnalysisResult]
    ) -> AnalysisResult:
        """Analyze ``dataset``; ``upstream`` holds the results it required."""


@runtime_checkable
class CrossRunAnalyzer(Protocol):
    """Compares several runs at once, as ``compare`` needs."""

    def requirements(self) -> DataRequirements:
        """Return what the analyzer needs from each run."""

    def compare(
        self, datasets: Sequence[RunDataset], options: CompareOptions
    ) -> AnalysisResult:
        """Compare the runs."""
