# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""HTML values are bound to summary values, with malicious labels escaped."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from html.parser import HTMLParser
from pathlib import Path

from atomrl.insight.api.analysis import AnalysisResult
from atomrl.insight.api.reporting import ReportContext
from atomrl.insight.core.analysis_runner import run_analysis
from atomrl.insight.core.registry import builtin_registry
from atomrl.insight.core.report_model import build_report_model
from atomrl.insight.plugins.reporters.html import Html

from .test_offline_analysis import dataset, ten_second_run
from .test_offline_data import event


class InspectHtml(HTMLParser):
    """Capture inert JSON and declarative value bindings."""

    def __init__(self):
        super().__init__()
        self.bindings = []
        self.scripts = []
        self.script = None
        self.external = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "data-summary-path" in attrs:
            self.bindings.append(
                (attrs["data-summary-path"], json.loads(attrs["data-raw"]))
            )
        if tag == "script":
            self.script = []
            self.scripts.append((attrs, self.script))
        if "src" in attrs or tag == "link":
            self.external.append((tag, attrs))

    def handle_endtag(self, tag):
        if tag == "script":
            self.script = None

    def handle_data(self, data):
        if self.script is not None:
            self.script.append(data)


def resolve(model, path):
    for part in path.split("/")[1:]:
        part = part.replace("~1", "/").replace("~0", "~")
        model = model[int(part)] if isinstance(model, list) else model[part]
    return model


def test_html_all_bound_values_match_summary_and_has_no_external_assets(tmp_path):
    data = dataset(
        list(ten_second_run().records)
        + [
            replace(
                event(40, "span", "rl.stage.gen"),
                start_ns=0,
                end_ns=2_000_000_000,
                clock="wall",
            )
        ]
    )
    results = run_analysis(data, builtin_registry())
    context = ReportContext([data], results)
    Html({}).render(context, tmp_path)
    page = (tmp_path / "report.html").read_text(encoding="utf-8")
    parsed = InspectHtml()
    parsed.feed(page)
    summary = build_report_model(context)
    payload = next(
        "".join(parts)
        for attrs, parts in parsed.scripts
        if attrs.get("id") == "report-data"
    )
    assert json.loads(payload) == summary
    assert len(parsed.bindings) > 30
    for path, value in parsed.bindings:
        assert value == resolve(summary, path)
    assert not parsed.external
    for heading in (
        "Step time",
        "Admitted goodput",
        "Trainer wait share",
        "Reward",
        "HEADER",
        "L1 OUTCOME",
        "L2 PIPELINE",
        "L3 GPU",
        "L4 HARDWARE",
        "ESTIMATES",
        "NOT RUN",
    ):
        assert heading in page
    assert "data-sort-column" in page
    assert "aria-live" in page


def test_html_script_breakout_is_inert_and_csv_formula_is_escaped(tmp_path):
    data = ten_second_run()
    malicious = "</script><img src=x onerror=alert(1)>"
    data.manifest = {**data.manifest, "run_id": malicious}
    results = {
        "kernels": AnalysisResult(
            "kernels",
            "ok",
            {
                "tables": {
                    "kernels": [
                        {
                            "device": "gpu",
                            "name": "=2+3" + malicious,
                            "category": "other",
                            "duration_s": 1.0,
                            "calls": 1,
                        }
                    ]
                }
            },
        )
    }
    context = ReportContext([data], results)
    Html({}).render(context, tmp_path)
    builtin_registry().create("reporter", "json", {}).render(context, tmp_path)
    page = (tmp_path / "report.html").read_text(encoding="utf-8")
    parsed = InspectHtml()
    parsed.feed(page)
    assert len(parsed.scripts) == 2
    assert not parsed.external
    assert malicious not in page
    payload = next(
        "".join(parts)
        for attrs, parts in parsed.scripts
        if attrs.get("id") == "report-data"
    )
    assert json.loads(payload)["run_id"] == malicious
    assert "'=2+3" in (tmp_path / "kernels.csv").read_text(encoding="utf-8")


def test_fixed_summary_contract_and_markdown_sections(tmp_path):
    expected = json.loads(
        (Path(__file__).parent / "fixtures/offline_contract.json").read_text()
    )
    data = ten_second_run()
    registry = builtin_registry()
    context = ReportContext([data], run_analysis(data, registry))
    registry.create("reporter", "json", {}).render(context, tmp_path)
    registry.create("reporter", "markdown", {}).render(context, tmp_path)
    actual = json.loads((tmp_path / "summary.json").read_text())
    assert actual["summary_schema_version"] == expected["summary_schema_version"]
    for key, value in expected["metrics"].items():
        assert actual["metrics"][key] == value
    text = (tmp_path / "report.md").read_text(encoding="utf-8")
    headings = [line for line in text.splitlines() if line.startswith("## ")]
    assert headings == expected["markdown_sections"]
    blocks, section = {}, None
    for line in text.splitlines():
        if line.startswith("## "):
            section = line[3:]
            blocks[section] = []
        match = re.match(r"^(?:- )?\*\*(.+?)\*\*", line)
        if match and section:
            blocks[section].append(match.group(1))
    assert blocks == expected["markdown_blocks"]
    for line in expected["markdown_lines"]:
        assert line in text.splitlines(), [
            other for other in text.splitlines() if other[:12] == line[:12]
        ]
