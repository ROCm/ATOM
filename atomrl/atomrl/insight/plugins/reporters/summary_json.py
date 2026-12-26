# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Versioned JSON, with the spreadsheet-safe kernel and incident exports."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from atomrl.insight.api.reporting import ReportContext
from atomrl.insight.core.analysis_utils import options_checked
from atomrl.insight.core.report_model import (
    build_report_model,
    encode_json,
    write_side_files,
    write_text_atomic,
)


class SummaryJson:
    """Serialize the shared report model; no metrics are calculated here."""

    def __init__(self, options: Mapping[str, Any]) -> None:
        options_checked(options, set())

    def render(self, context: ReportContext, out_dir: Path) -> None:
        """Write strict JSON, incidents.json, and kernels.csv when available."""
        model = build_report_model(context)
        write_text_atomic(out_dir / "summary.json", encode_json(model) + "\n")
        write_side_files(model, out_dir)
