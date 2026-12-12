# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Portable Markdown presentation of the reference report layout."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from atomrl.insight.api.reporting import ReportContext
from atomrl.insight.core.analysis_utils import options_checked
from atomrl.insight.core.report_model import (
    build_report_model,
    write_side_files,
    write_text_atomic,
)
from atomrl.insight.core.report_view import Block, build_view, text_of


def cell(line: list) -> str:
    """Keep a table cell on one row; Markdown text is not HTML-escaped."""
    return text_of(line).replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def inline(line: list) -> str:
    """One text line, flattened."""
    return text_of(line).replace("\r", " ").replace("\n", " ")


def render_block(block: Block) -> list[str]:
    """A label with its lines as a list, then its table when it has one."""
    out = []
    if len(block.lines) == 1 and not block.columns:
        out.append(f"- **{block.label}** {inline(block.lines[0])}")
        return out
    out.append(f"**{block.label}**")
    out.append("")
    out.extend(f"- {inline(line)}" for line in block.lines)
    if block.columns:
        if block.lines:
            out.append("")
        out.append("| " + " | ".join(block.columns) + " |")
        out.append("|" + "---|" * len(block.columns))
        out.extend("| " + " | ".join(cell(c) for c in row) + " |" for row in block.rows)
    if block.note:
        out.extend(["", block.note])
    return out


def render_markdown(model: Mapping[str, Any]) -> str:
    """The whole report as Markdown text."""
    lines = ["# AtomRL Insight report", ""]
    for section in build_view(model):
        lines.extend([f"## {section.title}", ""])
        for block in section.blocks:
            lines.extend(render_block(block))
            lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


class Markdown:
    """Render every level of the report, with explicit unavailable values."""

    def __init__(self, options: Mapping[str, Any]) -> None:
        options_checked(options, set())

    def render(self, context: ReportContext, out_dir: Path) -> None:
        """Write report.md beside incidents.json and kernels.csv."""
        model = build_report_model(context)
        write_text_atomic(out_dir / "report.md", render_markdown(model))
        write_side_files(model, out_dir)
