# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Reporter contracts. Reporters read the dataset and results; they compute nothing."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from atomrl.insight.api.analysis import AnalysisResult
from atomrl.insight.api.dataset import RunDataset


@dataclass(frozen=True)
class ReportContext:
    """What a reporter receives.

    Attributes:
        datasets: The runs being reported; one for ``report``, several for
            ``compare``.
        results: Analysis results by analyzer name.
        options: Report options, such as the step window.
    """

    datasets: Sequence[RunDataset]
    results: Mapping[str, AnalysisResult]
    options: Mapping[str, Any] = field(default_factory=dict)


@runtime_checkable
class Reporter(Protocol):
    """Writes one output from a ``ReportContext``."""

    def render(self, context: ReportContext, out_dir: Path) -> None:
        """Write the output into ``out_dir``."""
