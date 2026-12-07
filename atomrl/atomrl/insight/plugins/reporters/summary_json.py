# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Versioned JSON and spreadsheet-safe kernel detail export."""

from __future__ import annotations

import csv
import io
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from atomrl.insight.api.reporting import ReportContext
from atomrl.insight.core.analysis_utils import options_checked
from atomrl.insight.core.report_model import (
    build_report_model,
    encode_json,
    write_text_atomic,
)


class SummaryJson:
    """Serialize the shared report model; no metrics are calculated here."""

    def __init__(self, options: Mapping[str, Any]) -> None:
        options_checked(options, set())

    def render(self, context: ReportContext, out_dir: Path) -> None:
        """Write strict JSON and full kernel aggregation CSV when available."""
        model = build_report_model(context)
        write_text_atomic(out_dir / "summary.json", encode_json(model) + "\n")
        rows = model["tables"].get("kernels", [])
        if rows:
            output = io.StringIO(newline="")
            writer = csv.DictWriter(
                output, fieldnames=("device", "name", "category", "duration_s", "calls")
            )
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        key: (
                            "'" + value
                            if isinstance(value, str)
                            and value.lstrip().startswith(("=", "+", "-", "@"))
                            else value
                        )
                        for key, value in row.items()
                    }
                )
            write_text_atomic(out_dir / "kernels.csv", output.getvalue())
