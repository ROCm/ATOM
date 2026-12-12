# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A self-contained, offline HTML view of the reference report.

Every displayed number is a ``Ref`` from ``report_view``: the page shows its
text and binds its summary path and raw value (``data-summary-path`` and
``data-raw``), and the summary model itself is embedded as inert JSON. The page
loads nothing from the network, and its static text is ASCII or HTML entities,
so it reads the same whatever encoding a viewer assumes.
"""

from __future__ import annotations

import html
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from atomrl.insight.api.reporting import ReportContext
from atomrl.insight.core.analysis_utils import options_checked
from atomrl.insight.core.report_model import (
    SUMMARY_SCHEMA_VERSION,
    build_report_model,
    encode_json,
    write_side_files,
    write_text_atomic,
)
from atomrl.insight.core.report_view import (
    Block,
    Ref,
    Refs,
    build_view,
    finding_lines,
    pointer,
)

STYLE = """
:root{color-scheme:light;--ink:#182b38;--muted:#5c6b77;--border:#dae3e8;--teal:#087f8c;--bg:#f4f7f9}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:18px/1.6 system-ui,sans-serif}
a{color:var(--teal)}header{background:#142c3b;color:white;padding:30px 5vw}header small{color:#accbd7;font-size:15px}
h1{font-size:34px;letter-spacing:-.5px;margin:6px 0}h2{font-size:26px;margin-top:0;letter-spacing:.5px}h3{font-size:17px;letter-spacing:.6px;color:var(--muted);margin:22px 0 8px}
.layout{display:grid;grid-template-columns:200px minmax(0,1240px);gap:28px;max-width:1520px;margin:28px auto;padding:0 24px}
nav{position:sticky;top:20px;align-self:start}nav a{display:block;text-decoration:none;margin:6px 0;padding:5px 10px}
main{min-width:0;overflow-wrap:anywhere}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-bottom:24px}
.card,section{background:white;border:1px solid var(--border);border-radius:10px;padding:24px;margin-bottom:22px}
.card{margin:0}.card .value{font-size:28px;font-weight:650;margin-top:10px}.label,small,.muted{color:var(--muted)}
.finding{border-left:4px solid var(--teal);padding-left:16px;margin-top:18px}.finding small{font-size:15px;letter-spacing:.6px}
.finding .what{font-size:22px;font-weight:650}.job{display:grid;grid-template-columns:max-content 1fr;gap:4px 18px;margin:0 0 8px}.job dt{color:var(--muted)}.job dd{margin:0;font-weight:600}
.segment{display:flex;align-items:center;overflow:hidden;white-space:nowrap}.in-bar{color:white;font-weight:650;font-size:16px;padding:0 12px}
table.stages,table.facts{margin-top:10px}table.stages td,table.facts td{border-bottom:1px solid var(--border)}.num{text-align:right;white-space:nowrap}.top-row td{font-weight:650}
ul.lines{margin:0;padding-left:20px}ul.lines li{margin:4px 0}
table{width:100%;border-collapse:collapse;font-size:16px;margin-top:8px}td,th{text-align:left;border-bottom:1px solid var(--border);padding:9px;vertical-align:top}
th{background:#f3f6f8}.scroll{overflow:auto;max-height:560px}
pre{white-space:pre-wrap;font-size:15px;background:#f3f6f8;padding:14px;border-radius:6px}code{font-size:.92em}
button,select{font:inherit;border:1px solid #b4c6cf;background:white;color:var(--ink);border-radius:5px;padding:4px 8px}
th button{border:0;background:none;padding:0;font-weight:650;cursor:pointer}:focus-visible{outline:3px solid #1596ad;outline-offset:3px}
.bar{display:flex;height:30px;border-radius:4px;overflow:hidden;background:#e9eef1}.segment{min-width:1px}
.bar{height:36px}.swatch{display:inline-block;width:12px;height:12px;margin-right:6px}
.note{background:#f1f7f9;border-radius:6px;padding:12px 14px;font-size:16px}
section{scroll-margin-top:20px}footer{padding:20px;text-align:center;color:var(--muted)}
@media(max-width:900px){.layout{display:block}nav{position:static;display:flex;flex-wrap:wrap;gap:3px}.cards{grid-template-columns:repeat(2,1fr)}}
@media(max-width:550px){.cards{grid-template-columns:1fr}header{padding:20px}.layout{padding:0 12px}.card,section{padding:16px}}
@media print{nav,.controls,button{display:none}body{background:white}.layout{display:block;margin:0;padding:0}header{background:white;color:black;padding:10px}.scroll{max-height:none;overflow:visible}section{break-inside:avoid}}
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
    if (!row) { output.textContent = "No observed step selected."; return; }
    const lines = [];
    const walk = (prefix, value) => {
      if (value && typeof value === "object" && !Array.isArray(value)) {
        Object.keys(value).sort().forEach(key => walk(prefix ? prefix + "." + key : key, value[key]));
      } else {
        lines.push(prefix + ": " + (typeof value === "number" ? value.toPrecision(4) : String(value)));
      }
    };
    walk("", row);
    output.textContent = lines.join("\\n");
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
    ("Step time", "rl.step.duration"),
    ("Admitted goodput", "rl.token.admitted_goodput"),
    ("Trainer wait share", "rl.trainer.wait_share"),
    ("Reward", "rl.learning.reward"),
)


def escape(value: Any) -> str:
    """Escape text and attribute values from all recorded input."""
    return html.escape(str(value), quote=True)


def fragment(part: Any) -> str:
    """Plain text, or a value bound to its exact summary path and raw value."""
    if not isinstance(part, Ref):
        return escape(part)
    raw = json.dumps(part.value, ensure_ascii=False, allow_nan=False)
    return (
        f'<span data-summary-path="{escape(pointer(part.path))}" '
        f'data-raw="{escape(raw)}">{escape(part.text)}</span>'
    )


def line_html(line: list) -> str:
    return "".join(fragment(part) for part in line)


def sort_value(line: list) -> str:
    for part in line:
        if isinstance(part, Ref) and isinstance(part.value, (int, float, str)):
            return escape(part.value)
    return ""


def block_html(block: Block) -> str:
    out = [f"<h3>{escape(block.label)}</h3>"]
    if block.lines:
        out.append(
            '<ul class="lines">'
            + "".join(f"<li>{line_html(line)}</li>" for line in block.lines)
            + "</ul>"
        )
    if block.columns:
        heads = "".join(
            f'<th scope="col"><button type="button" data-sort-column="{i}">{escape(name)}</button></th>'
            for i, name in enumerate(block.columns)
        )
        rows = "".join(
            "<tr>"
            + "".join(
                f'<td data-sort-value="{sort_value(c)}">{line_html(c)}</td>'
                for c in row
            )
            + "</tr>"
            for row in block.rows
        )
        out.append(
            f'<div class="scroll"><table><thead><tr>{heads}</tr></thead>'
            f"<tbody>{rows}</tbody></table></div>"
        )
    if block.note:
        out.append(f'<p class="muted">{escape(block.note)}</p>')
    return "".join(out)


def job_html(refs: Refs) -> str:
    """Model, mode and where the run ran, one fact per line."""
    h = ("header",)
    rows = [
        ("model", [refs.value(*h, "job", "model", missing="n/a (not recorded)")]),
        (
            "mode",
            [
                refs.value(*h, "job", "algorithm", missing="n/a"),
                ", ",
                refs.value(*h, "job", "mode", missing="n/a"),
            ],
        ),
        (
            "GPUs",
            [
                "learner ",
                refs.value(*h, "pools", "learner_gpus"),
                ", rollout ",
                refs.value(*h, "pools", "rollout_gpus"),
                " in ",
                refs.value(*h, "pools", "rollout_replicas", unit="replicas"),
            ],
        ),
        (
            "nodes",
            [refs.value(*h, "pools", "nodes")]
            + (
                [": ", refs.value(*h, "pools", "node_names")]
                if refs.get(*h, "pools", "node_names")
                else []
            ),
        ),
    ]
    return (
        '<dl class="job">'
        + "".join(f"<dt>{title}</dt><dd>{line_html(line)}</dd>" for title, line in rows)
        + "</dl>"
    )


def overview_html(model: Mapping[str, Any]) -> str:
    """Headline cards, the stage bar, the primary finding and the coverage."""
    refs = Refs(model)
    cards = "".join(
        f'<article class="card"><div class="label">{title}</div>'
        f'<div class="value">{fragment(refs.metric(name))}</div></article>'
        for title, name in CARDS
    )
    shares = model.get("derived", {}).get("stage_share", {})
    ordered = sorted(
        (name for name, share in shares.items() if isinstance(share, (int, float))),
        key=lambda name: -shares[name],
    )
    segments, legend = [], []
    for i, name in enumerate(ordered):
        color = PALETTE[i % len(PALETTE)]
        width = max(0.0, shares[name]) * 100
        share = refs.value("derived", "stage_share", name, unit="ratio")
        # The largest stage is named inside its own segment: it is what a
        # reader looks for first.
        label = (
            f'<span class="in-bar">top-1 {escape(name)} {escape(share.text)}</span>'
            if i == 0
            else ""
        )
        segments.append(
            f'<div class="segment" style="width:{width:.4f}%;background:{color}" '
            f'title="{escape(name)}">{label}</div>'
        )
        legend.append(
            f'<tr{" class=top-row" if i == 0 else ""}>'
            f'<td><i class="swatch" style="background:{color}"></i>{escape(name)}</td>'
            '<td class="num">'
            + fragment(refs.value("derived", "stage_seconds_per_step", name, unit="s"))
            + '</td><td class="num">'
            + fragment(share)
            + "</td></tr>"
        )
    bar = (
        '<div class="bar" role="img" aria-label="Step time by stage; values are listed below">'
        + "".join(segments)
        + "</div>"
        + '<table class="stages"><thead><tr><th scope="col">stage</th>'
        '<th scope="col" class="num">per step</th><th scope="col" class="num">'
        f'share</th></tr></thead><tbody>{"".join(legend)}</tbody></table>'
        if ordered
        else '<p class="muted">Step time by stage: n/a (stage_timing not available)</p>'
    )
    coverage = model["header"]["coverage"]
    kernels = (
        "Enabled" if coverage.get("kernel_traces") in ("ok", "partial") else "Disabled"
    )
    lines = finding_lines(refs, "primary")
    # One finding: the stage table above already ranks every other stage.
    finding = (
        '<div class="finding primary"><small>PRIMARY FINDING</small>'
        f'<div class="what">{line_html(lines[0])}</div>'
        + "".join(f"<div>{line_html(line)}</div>" for line in lines[1:])
        + "</div>"
    )
    c = ("header", "coverage")
    facts = [
        ("RL events captured", fragment(refs.value(*c, "events_written"))),
        ("Dropped events", fragment(refs.value(*c, "events_dropped"))),
        ("Engine snapshots", fragment(refs.value(*c, "engine_snapshots"))),
        ("Engine collection timeouts", fragment(refs.value(*c, "engine_timeouts"))),
        ("GPU kernel traces", kernels),
        ("MORI RAS", "Not running"),
    ]
    return (
        f'<div class="cards">{cards}</div>'
        '<section id="overview"><h2>Overview</h2>'
        + job_html(refs)
        + "<h3>STEP TIME BY STAGE</h3>"
        + bar
        + finding
        + '<h3>COVERAGE</h3><table class="facts"><tbody>'
        + "".join(
            f'<tr><td>{title}</td><td class="num">{value}</td></tr>'
            for title, value in facts
        )
        + "</tbody></table>"
        + '<p class="note">timeline: open <code>timeline.json</code> (next to this '
        "file) in ui.perfetto.dev for the per-step timeline with RL stages, rollout "
        "state, learner annotations and, when traced, GPU kernels</p></section>"
    )


def render_html(model: Mapping[str, Any]) -> str:
    """The whole report as one offline HTML page."""
    sections = build_view(model)
    body = [overview_html(model)]
    rows = model["tables"].get("step_timing", [])
    for section in sections:
        body.append(
            f'<section id="{section.id}"><h2>{escape(section.title)}</h2>'
            + "".join(block_html(block) for block in section.blocks)
        )
        if section.id == "l2" and rows:
            options = "".join(
                f'<option value="{escape(row.get("step"))}">Step {escape(row.get("step"))}</option>'
                for row in rows
            )
            body.append(
                '<h3>STEP DETAIL</h3><label class="controls" for="step-select">Native step </label>'
                f'<select id="step-select" class="controls"><option value="">Choose a step</option>{options}</select>'
                '<pre id="step-detail" aria-live="polite">No observed step selected.</pre>'
            )
        body.append("</section>")
    navigation = '<a href="#overview">Overview</a>' + "".join(
        f'<a href="#{section.id}">{escape(section.title)}</a>' for section in sections
    )
    embedded = (
        encode_json(model)
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace(" ", "\\u2028")
        .replace(" ", "\\u2029")
    )
    title = (
        f"{escape(model['run_id'])}, attempt {escape(model['attempt_id'])}, "
        f"{escape(model['state'])}"
    )
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<meta name="referrer" content="no-referrer">'
        '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; '
        "style-src 'unsafe-inline'; script-src 'unsafe-inline'\">"
        f"<title>AtomRL Insight - {escape(model['run_id'])}</title><style>"
        + STYLE
        + "</style></head><body>"
        "<header><small>ATOMRL &middot; INSIGHT</small><h1>Training run report</h1><div>"
        + title
        + "</div></header>"
        '<div class="layout"><nav aria-label="Report sections">'
        + navigation
        + "</nav><main>"
        + "".join(body)
        + "</main></div>"
        f"<footer>Offline report &middot; summary schema {SUMMARY_SCHEMA_VERSION} "
        "&middot; values come from summary.json &middot; unknown values stay unknown"
        "</footer>"
        '<script id="report-data" type="application/json">'
        + embedded
        + "</script><script>"
        + SCRIPT
        + "</script></body></html>"
    )


class Html:
    """Render an offline single file with no external fonts, scripts or requests."""

    def __init__(self, options: Mapping[str, Any]) -> None:
        options_checked(options, set())

    def render(self, context: ReportContext, out_dir: Path) -> None:
        """Write report.html beside incidents.json and kernels.csv."""
        model = build_report_model(context)
        write_text_atomic(out_dir / "report.html", render_html(model))
        write_side_files(model, out_dir)
