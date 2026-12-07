# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Portable Markdown presentation of the same versioned summary."""

from __future__ import annotations

import html
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from atomrl.insight.api.reporting import ReportContext
from atomrl.insight.core.analysis_utils import options_checked
from atomrl.insight.core.report_model import (
    SECTIONS,
    build_report_model,
    encode_json,
    format_metric,
    write_text_atomic,
)


def escape(value: Any) -> str:
    """Keep untrusted labels inside their table cells."""
    return html.escape(str(value)).replace("|", "&#124;").replace("\n", " ")


class Markdown:
    """Render all available diagnostics, with explicit unavailable sections."""

    def __init__(self, options: Mapping[str, Any]) -> None:
        options_checked(options, set())

    def render(self, context: ReportContext, out_dir: Path) -> None:
        """Use stable headings and show the source window and coverage."""
        model = build_report_model(context)
        lines = [
            "# AtomRL Insight",
            "",
            f"Run: {escape(model['run_id'])} · attempt: {model['attempt_id']} · state: {escape(model['state'])}",
            "",
            "## Header",
            "",
            f"Window: {escape(model['window'])}",
            "",
            "Native step indices are used; callback log steps may be one-based.",
            "",
            "## Coverage",
            "",
            escape(model["coverage"]["consistency"]),
            "",
        ]
        for item in model["coverage"]["diagnostics"]:
            lines.append(f"- {escape(item)}")
        for title, names in SECTIONS:
            lines.extend(["", f"## {title}", ""])
            if title == "NOT RUN":
                lines.extend(
                    f"- {escape(row['analyzer'])}: {escape(row['reason'])}"
                    for row in model["not_run"]
                )
                lines.extend(
                    f"- {escape(key)}: {escape(value)}"
                    for key, value in model["extensions"].items()
                )
                continue
            if title == "Estimates":
                lines.append(
                    "Conditional opportunity bounds, not measured speedups or allocation recommendations."
                )
                lines.extend(
                    f"- {escape(row)}"
                    for row in model["tables"].get("opportunities", [])
                )
                continue
            for name in names:
                analysis = context.results.get(name)
                if analysis is None:
                    continue
                lines.extend(
                    [
                        f"### {escape(name)} — {analysis.status}",
                        "",
                        "| Metric | Value |",
                        "|---|---|",
                    ]
                )
                for key, value in sorted(analysis.values.get("metrics", {}).items()):
                    lines.append(f"| {escape(key)} | {escape(format_metric(value))} |")
                for key, rows in analysis.values.get("tables", {}).items():
                    lines.extend(["", f"#### {escape(key)}", ""])
                    for row in rows[:30]:
                        lines.append(f"- {escape(row)}")
                    if len(rows) > 30:
                        lines.append(
                            "Additional rows are available in summary.json / kernels.csv."
                        )
                if analysis.reason:
                    lines.extend(["", f"Reason: {escape(analysis.reason)}"])
        if "comparison" in context.results:
            lines.extend(
                [
                    "",
                    "## Comparison",
                    "",
                    escape(model["analyses"]["comparison"]["details"]),
                ]
            )
            lines.extend(
                f"- {escape(row)}" for row in model["tables"].get("comparison", [])
            )
        lines.extend(
            [
                "",
                "## Provenance",
                "",
                "<details><summary>Recorded configuration and sources</summary>",
                "",
                "<pre>" + html.escape(encode_json(model["provenance"])) + "</pre>",
                "",
                "</details>",
                "",
            ]
        )
        write_text_atomic(out_dir / "report.md", "\n".join(lines))
