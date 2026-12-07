# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A self-contained, offline HTML view of the versioned report model."""

from __future__ import annotations

import html
import json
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

STYLE = """
:root{color-scheme:light;--ink:#182b38;--muted:#5c6b77;--border:#dae3e8;--teal:#087f8c;--bg:#f4f7f9}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,sans-serif}
a{color:var(--teal)}header{background:#142c3b;color:white;padding:30px 5vw}header small{color:#accbd7}
h1{font-size:30px;letter-spacing:-.7px;margin:6px 0}h2{font-size:23px;margin-top:0}h3{font-size:17px}
.layout{display:grid;grid-template-columns:175px minmax(0,1120px);gap:28px;max-width:1390px;margin:28px auto;padding:0 24px}
nav{position:sticky;top:20px;align-self:start}nav a{display:block;text-decoration:none;margin:8px 0;padding:6px 10px}
main{min-width:0}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-bottom:24px}
.card,section{background:white;border:1px solid var(--border);border-radius:10px;padding:22px;margin-bottom:22px}
.card{margin:0}.card .value{font-size:23px;font-weight:650;margin-top:12px;overflow-wrap:anywhere}.label,small,.muted{color:var(--muted)}
.badge{display:inline-block;border-radius:20px;background:#e8f3ee;color:#175939;padding:2px 9px;font-size:12px}
.badge.partial{background:#fff1d9;color:#815818}.badge.unavailable{background:#edf0f2;color:#586673}
.findings{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-top:20px}.finding{border-left:3px solid var(--teal);padding-left:14px}
table{width:100%;border-collapse:collapse;font-size:13px;table-layout:fixed}td,th{text-align:left;border-bottom:1px solid var(--border);padding:10px 8px;vertical-align:top;overflow-wrap:anywhere}
.scroll table{min-width:640px;table-layout:auto}main{overflow-wrap:anywhere}
td:first-child{overflow-wrap:anywhere}th{background:#f3f6f8}.scroll{overflow:auto;max-height:470px}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px;background:#f3f6f8;padding:14px;border-radius:6px}
details{margin:12px 0}summary{cursor:pointer;color:var(--teal);padding:5px 0}button,select{font:inherit;border:1px solid #b4c6cf;background:white;color:var(--ink);border-radius:5px;padding:5px 9px}
button{cursor:pointer}button:hover{background:#eaf2f5}:focus-visible{outline:3px solid #1596ad;outline-offset:3px}
.bar{display:flex;height:32px;border-radius:4px;overflow:hidden;background:#e9eef1}.segment{min-width:1px}
.legend{display:flex;flex-wrap:wrap;gap:8px 18px;font-size:12px;margin-top:12px}.swatch{display:inline-block;width:9px;height:9px;margin-right:5px}
.note{background:#f1f7f9;border-radius:6px;padding:12px;font-size:13px}.empty{font-style:italic;color:var(--muted)}
section{scroll-margin-top:20px}footer{padding:20px;text-align:center;color:var(--muted)}
@media(max-width:900px){.layout{display:block}nav{position:static;display:flex;flex-wrap:wrap;gap:3px}.cards{grid-template-columns:repeat(2,1fr)}}
@media(max-width:550px){.cards,.findings{grid-template-columns:1fr}header{padding:20px}.layout{padding:0 12px}.card,section{padding:16px}}
@media print{nav,.controls,button{display:none}body{background:white}.layout{display:block;margin:0;padding:0}header{background:white;color:black;padding:10px}.scroll{max-height:none;overflow:visible}section{break-inside:avoid}.cards{grid-template-columns:repeat(4,1fr)}}
"""

SCRIPT = """
"use strict";
const model = JSON.parse(document.getElementById("report-data").textContent);
const selector = document.getElementById("step-select");
if (selector) {
  selector.addEventListener("change", () => {
    const rows = model.tables.step_timing || [];
    const row = rows.find(item => String(item.step) === selector.value);
    const output = document.getElementById("step-detail");
    output.textContent = row ? JSON.stringify(row, null, 2) : "No observed step selected.";
  });
}
document.querySelectorAll("button[data-sort-column]").forEach(button => {
  button.addEventListener("click", () => {
    const table = button.closest("table");
    const body = table.tBodies[0];
    const column = Number(button.dataset.sortColumn);
    const ascending = button.dataset.order !== "asc";
    const rows = Array.from(body.rows);
    rows.sort((left, right) => {
      const a = left.cells[column].dataset.sortValue || "";
      const b = right.cells[column].dataset.sortValue || "";
      const numeric = a !== "" && b !== "" && Number.isFinite(Number(a)) && Number.isFinite(Number(b));
      return (numeric ? Number(a) - Number(b) : a.localeCompare(b)) * (ascending ? 1 : -1);
    });
    rows.forEach(row => body.appendChild(row));
    table.querySelectorAll("th").forEach(th => th.removeAttribute("aria-sort"));
    button.closest("th").setAttribute("aria-sort", ascending ? "ascending" : "descending");
    button.dataset.order = ascending ? "asc" : "desc";
  });
});
"""

PALETTE = (
    "#087f8c",
    "#3b6a9c",
    "#9b69a0",
    "#d19b3c",
    "#5c9b80",
    "#bb695e",
    "#7b88a6",
    "#93aab6",
)
CARDS = (
    ("Step timer", "rl.step.duration"),
    ("Admitted goodput", "rl.token.admitted_goodput"),
    ("Trainer wait share", "rl.trainer.wait_share"),
    ("Reward", "rl.learning.reward"),
)


def escape(value: Any) -> str:
    """Escape text and attribute values from all recorded input."""
    return html.escape(str(value), quote=True)


def pointer(*parts: Any) -> str:
    """JSON Pointer identifying a displayed value in the summary."""
    return "/" + "/".join(
        str(part).replace("~", "~0").replace("/", "~1") for part in parts
    )


def bound(value: Any, path: str, label: str | None = None) -> str:
    """Attach the exact unrounded value and its summary path to a visible cell."""
    raw = json.dumps(value, ensure_ascii=False, allow_nan=False)
    return (
        f'<span data-summary-path="{escape(path)}" data-raw="{escape(raw)}">'
        f"{escape(label if label is not None else raw)}</span>"
    )


def metric_cell(name: str, item: Mapping[str, Any]) -> str:
    """Bind a metric display to the exact summary metric value."""
    return (
        f'<span data-metric-id="{escape(name)}">'
        + bound(
            item.get("value"), pointer("metrics", name, "value"), format_metric(item)
        )
        + "</span>"
    )


def table_html(name: str, rows: list[Mapping[str, Any]]) -> str:
    """Bounded rendering of precomputed table values; full values stay in JSON/CSV."""
    if not rows:
        return '<p class="empty">No observations available.</p>'
    columns = list(rows[0])
    cells = []
    for index, row in enumerate(rows[:100]):
        values = []
        for column in columns:
            value = row.get(column)
            label = (
                f"{value:.6g}"
                if isinstance(value, float)
                else (
                    str(value)
                    if not isinstance(value, (dict, list))
                    else encode_json(value)
                )
            )
            rendered = bound(value, pointer("tables", name, index, column), label)
            if isinstance(value, (dict, list)):
                rendered = (
                    "<details><summary>Show recorded values</summary><pre>"
                    + rendered
                    + "</pre></details>"
                )
            values.append(
                f'<td data-sort-value="{escape(value if isinstance(value, (str, int, float)) else "")}">{rendered}</td>'
            )
        cells.append("<tr>" + "".join(values) + "</tr>")
    heads = "".join(
        f'<th scope="col"><button type="button" data-sort-column="{i}">{escape(name)}</button></th>'
        for i, name in enumerate(columns)
    )
    note = (
        '<p class="muted">Showing the first 100 rows. Full details are in summary.json / kernels.csv.</p>'
        if len(rows) > 100
        else ""
    )
    return (
        f'<div class="scroll"><table><thead><tr>{heads}</tr></thead><tbody>{"".join(cells)}</tbody></table></div>'
        + note
    )


class Html:
    """Render an offline single file with no external fonts, scripts or requests."""

    def __init__(self, options: Mapping[str, Any]) -> None:
        options_checked(options, set())

    def render(self, context: ReportContext, out_dir: Path) -> None:
        """Display the same model as summary.json, with safe progressive enhancement."""
        model = build_report_model(context)
        cards = []
        for title, name in CARDS:
            item = model["metrics"].get(name)
            display = (
                metric_cell(name, item)
                if item
                else '<span class="empty">Unavailable</span>'
            )
            cards.append(
                f'<article class="card"><div class="label">{title}</div><div class="value">{display}</div></article>'
            )
        stages = (
            model["analyses"]
            .get("stage_timing", {})
            .get("details", {})
            .get("stage_totals_s", {})
        )
        stages = dict(stages)
        untracked = (
            model["analyses"]
            .get("stage_timing", {})
            .get("details", {})
            .get("untracked_s")
        )
        if untracked is not None:
            stages["untracked"] = untracked
        total = sum(max(0, v) for v in stages.values())
        segments, legend = [], []
        for i, (name, seconds) in enumerate(stages.items()):
            color = PALETTE[i % len(PALETTE)]
            width = max(0, seconds) / total * 100 if total else 0
            segments.append(
                f'<div class="segment" style="width:{width:.6f}%;background:{color}" title="{escape(name)}"></div>'
            )
            legend.append(
                f'<span><i class="swatch" style="background:{color}"></i>{escape(name)} '
                + bound(
                    seconds,
                    (
                        pointer("analyses", "stage_timing", "details", "untracked_s")
                        if name == "untracked"
                        else pointer(
                            "analyses",
                            "stage_timing",
                            "details",
                            "stage_totals_s",
                            name,
                        )
                    ),
                    f"{seconds:.6g} s",
                )
                + "</span>"
            )
        findings = model["analyses"].get("bottleneck", {}).get("details", {})
        finding_html = []
        for key in ("primary", "secondary"):
            item = findings.get(key)
            text = escape(item.get("kind")) if item else "Insufficient evidence"
            finding_html.append(
                f'<div class="finding"><small>{key.title()} evidence</small><div>{text}</div></div>'
            )
        body = [
            '<div class="cards">' + "".join(cards) + "</div>",
            '<section id="overview"><h2>Run overview</h2><p class="muted">Step timers and elapsed-window throughput use distinct denominators.</p>',
            '<div class="bar" role="img" aria-label="Observed stage time composition; values are listed below">'
            + "".join(segments)
            + "</div>",
            '<div class="legend">' + "".join(legend) + "</div>",
            '<div class="findings">' + "".join(finding_html) + "</div></section>",
            '<section id="coverage"><h2>Window & coverage</h2><p>Native steps '
            + bound(model["window"]["start_step"], pointer("window", "start_step"))
            + " through "
            + bound(model["window"]["end_step"], pointer("window", "end_step"))
            + " · elapsed "
            + bound(
                model["window"]["wall_time_s"],
                pointer("window", "wall_time_s"),
                f'{model["window"]["wall_time_s"]:.6g} s',
            )
            + "</p><details><summary>Exact time boundaries</summary><pre>"
            + escape(encode_json(model["window"]))
            + "</pre></details>",
            '<p class="note">'
            + escape(model["coverage"]["consistency"])
            + "</p><details><summary>Collection diagnostics and health</summary><pre>"
            + escape(encode_json(model["coverage"]))
            + "</pre></details></section>",
        ]
        rows = model["tables"].get("step_timing", [])
        if rows:
            options = "".join(
                f'<option value="{escape(row["step"])}">Step {escape(row["step"])}</option>'
                for row in rows
            )
            body.append(
                '<section id="steps"><h2>Step detail</h2><label class="controls" for="step-select">Native step </label>'
                f'<select id="step-select" class="controls"><option value="">Choose a step</option>{options}</select>'
                '<pre id="step-detail" aria-live="polite">No observed step selected.</pre></section>'
            )
        for i, (title, names) in enumerate(SECTIONS):
            body.append(f'<section id="section-{i}"><h2>{title}</h2>')
            if title == "Estimates":
                body.append(
                    '<p class="note">Conditional bounds assume unchanged token needs and quality. They are not measured speedups or allocation recommendations.</p>'
                )
                body.append(
                    table_html(
                        "opportunities", model["tables"].get("opportunities", [])
                    )
                )
            elif title == "NOT RUN":
                body.append(
                    "<ul>"
                    + "".join(
                        f'<li>{escape(row["analyzer"])}: {escape(row["reason"])}</li>'
                        for row in model["not_run"]
                    )
                    + "</ul>"
                )
                body.append(
                    "<pre>" + escape(encode_json(model["extensions"])) + "</pre>"
                )
                unavailable = [
                    (key, value)
                    for key, value in model["metrics"].items()
                    if value["status"] == "unavailable"
                ]
                body.append(
                    "<ul>"
                    + "".join(
                        f"<li>{escape(key)}: {metric_cell(key,value)}</li>"
                        for key, value in unavailable
                    )
                    + "</ul>"
                )
            for name in names:
                analysis = context.results.get(name)
                if not analysis:
                    continue
                body.append(
                    f'<h3>{escape(name)} <span class="badge {analysis.status}">{analysis.status}</span></h3>'
                )
                body.append(
                    '<table><thead><tr><th scope="col">Metric</th><th scope="col">Value</th></tr></thead><tbody>'
                )
                for key, item in sorted(analysis.values.get("metrics", {}).items()):
                    body.append(
                        f"<tr><td>{escape(key)}</td><td>{metric_cell(key,item)}</td></tr>"
                    )
                body.append("</tbody></table>")
                for name, rows in analysis.values.get("tables", {}).items():
                    if name == "opportunities":
                        continue
                    body.append(
                        f"<details><summary>{escape(name)}</summary>{table_html(name,rows)}</details>"
                    )
                body.append(
                    "<details><summary>Interpretation and limitations</summary><pre>"
                    + escape(
                        encode_json(model["analyses"][analysis.analyzer]["details"])
                    )
                    + "</pre></details>"
                )
            body.append("</section>")
        if "comparison" in context.results:
            body.append(
                '<section id="comparison"><h2>Comparison</h2>'
                + table_html("comparison", model["tables"].get("comparison", []))
                + "<pre>"
                + escape(encode_json(model["analyses"]["comparison"]["details"]))
                + "</pre></section>"
            )
        body.append(
            '<section id="provenance"><h2>Provenance</h2><details><summary>Configuration, versions and sources</summary><pre>'
            + escape(encode_json(model["provenance"]))
            + "</pre></details></section>"
        )
        navigation = (
            '<a href="#overview">Overview</a><a href="#coverage">Coverage</a>'
            + "".join(
                f'<a href="#section-{i}">{title}</a>'
                for i, (title, _) in enumerate(SECTIONS)
            )
        )
        embedded = (
            encode_json(model)
            .replace("&", "\\u0026")
            .replace("<", "\\u003c")
            .replace(">", "\\u003e")
            .replace("\u2028", "\\u2028")
            .replace("\u2029", "\\u2029")
        )
        page = (
            '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            '<meta name="referrer" content="no-referrer"><title>AtomRL Insight — '
            + escape(model["run_id"])
            + "</title><style>"
            + STYLE
            + "</style></head><body>"
            "<header><small>ATOMRL · INSIGHT</small><h1>Training run analysis</h1><div>"
            + escape(model["run_id"])
            + " · attempt "
            + escape(model["attempt_id"])
            + " · "
            + escape(model["state"])
            + "</div></header>"
            '<div class="layout"><nav aria-label="Report sections">'
            + navigation
            + "</nav><main>"
            + "".join(body)
            + "</main></div>"
            "<footer>Offline report · Summary schema 1 · Unknown values remain unknown.</footer>"
            '<script id="report-data" type="application/json">'
            + embedded
            + "</script><script>"
            + SCRIPT
            + "</script></body></html>"
        )
        write_text_atomic(out_dir / "report.html", page)
