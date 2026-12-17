# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The scorecard as one HTML page: the verdict, the ladder as bars, the load
over the window, every number with its source, and what was left out.

The page is one file: its style and its charts (SVG) are inline, it loads
nothing and runs no script. A mark's exact figures are in its tooltip.
"""

from __future__ import annotations

from html import escape

from . import shadow

# The look of report.html of this directory; two series colours, checked
# against each other for colour-blind readers: what the replay gives, what
# the engines measured.
STYLE = """
:root{color-scheme:light;--bg:#f5f7fb;--paper:#fff;--ink:#18243b;--muted:#7b879b;--line:#e8edf4;--replayed:#3864e8;--measured:#f09b58}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.55 Inter,-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif}
header{background:var(--paper);border-bottom:1px solid var(--line);padding:14px 28px;font-weight:700;letter-spacing:.5px}
header span{color:var(--muted);font-weight:500;font-size:11px;letter-spacing:2px;margin-left:10px}
main{max-width:1180px;margin:0 auto;padding:26px 28px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:14px;margin:0 0 10px}
.sub{color:var(--muted);font-size:12px;margin-bottom:18px}
.panel{background:var(--paper);border:1px solid var(--line);border-radius:10px;padding:16px 20px;margin-bottom:16px}
.verdict{font-size:15px}.verdict b{display:block;font-size:11px;letter-spacing:1.5px;color:var(--muted);margin-bottom:4px}
.tiles{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin-bottom:16px}
.tile{background:var(--paper);border:1px solid var(--line);border-radius:10px;padding:12px 16px}
.tile .label{font-size:11px;color:var(--muted)}.tile .value{font-size:24px;font-weight:700;font-variant-numeric:tabular-nums}
.tile .note{font-size:11px;color:var(--muted)}
.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}.grid .panel{margin:0}
.grid+.panel{margin-top:16px}
.legend{font-size:12px;color:var(--muted);margin-bottom:6px}.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin:0 5px 0 12px}
svg{display:block;width:100%;height:auto}svg text{font:11px Inter,-apple-system,"Segoe UI",sans-serif;fill:var(--ink)}
svg .dim{fill:var(--muted)}svg .rule{stroke:var(--line);stroke-width:1}
table{border-collapse:collapse;width:100%;font-size:12px}td,th{text-align:left;padding:4px 8px;border-top:1px solid var(--line);vertical-align:top}
th{color:var(--muted);font-weight:600;border-top:0}td.n{font-variant-numeric:tabular-nums;white-space:nowrap}
td.src{color:var(--muted)}ul{margin:0;padding-left:18px;font-size:12px}
@media(max-width:850px){.tiles{grid-template-columns:repeat(2,minmax(0,1fr))}.grid{grid-template-columns:1fr}}
"""
LEVELS = (
    ("L0", "L0 ideal", "one cache without bound"),
    ("L1", "L1 capacity", "one LRU of the pool's capacity"),
    ("L2", "L2 partition", "a cache per unit, best reference"),
    ("L3", "L3 routed", "the router's placements"),
    ("L5", "L5 observed", "what the engines report"),
)
LOSSES = {"L1": "capacity_loss", "L2": "partition_loss", "L3": "routing_loss"}


def number_at(card: dict, path: str):
    node = card
    for key in path.split("."):
        node = node.get(key) if isinstance(node, dict) else None
    return node if isinstance(node, dict) and "value" in node else None


def value_at(card: dict, path: str):
    node = number_at(card, path)
    return None if node is None else node["value"]


def bar(x: float, y: float, width: float, height: float, colour: str, tip: str) -> str:
    """A bar from a baseline at `x`: square there, rounded at its data end."""
    r = min(4.0, width)
    path = (
        f"M{x:.1f},{y:.1f}h{width - r:.1f}a{r:.1f},{r:.1f} 0 0 1 {r:.1f},{r:.1f}"
        f"v{height - 2 * r:.1f}a{r:.1f},{r:.1f} 0 0 1 -{r:.1f},{r:.1f}h-{width - r:.1f}z"
    )
    return f'<path d="{path}" fill="{colour}"><title>{escape(tip)}</title></path>'


def bars(rows: list, unit: str, ceiling: float | None = None) -> str:
    """Horizontal bars on one axis from zero. A row is (label, what, value,
    colour, the text after the bar, the tooltip, the note under it)."""
    left, right, top, step = 250, 700, 8, 38
    # Rows that are all 0 have no longest bar: any scale draws them alike.
    top_value = ceiling or max(row[2] for row in rows) or 1.0
    scale = (right - left) / top_value
    height = top + step * len(rows) + 22
    parts = [f'<svg viewBox="0 0 1000 {height}" role="img">']
    for share in (0, 0.25, 0.5, 0.75, 1):
        x = left + share * (right - left)
        parts.append(
            f'<line class="rule" x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{height - 20}"/>'
        )
        tick = f"{share * top_value:,.0f}{unit}"
        parts.append(
            f'<text class="dim" x="{x:.1f}" y="{height - 6}" text-anchor="middle">{tick}</text>'
        )
    for index, (label, what, value, colour, after, tip, note) in enumerate(rows):
        y = top + step * index
        parts.append(
            f'<text x="0" y="{y + 12}" font-weight="600">{escape(label)}</text>'
        )
        parts.append(f'<text class="dim" x="0" y="{y + 26}">{escape(what)}</text>')
        width = max(value * scale, 1.0)
        parts.append(bar(left, y + 2, width, 16, colour, tip))
        parts.append(
            f'<text x="{left + width + 8:.1f}" y="{y + 14}">{escape(after)}</text>'
        )
        if note:
            parts.append(
                f'<text class="dim" x="{left + 4}" y="{y + 31}">{escape(note)}</text>'
            )
    return "".join(parts) + "</svg>"


def ladder(card: dict) -> str:
    """The levels as the prompt tokens a request computes: the losses are the
    steps between the bars."""
    rows = []
    for key, label, what in LEVELS:
        tokens = value_at(card, f"cache.miss_per_request.{key}")
        rate = value_at(card, f"cache.{key}")
        if tokens is None or rate is None:
            continue
        colour = "var(--measured)" if key == "L5" else "var(--replayed)"
        loss = value_at(card, f"cache.{LOSSES.get(key, '-')}")
        note = (
            ""
            if loss is None
            else f"{LOSSES[key].replace('_', ' ')} {100 * loss:.2f} pt"
        )
        after = f"{tokens:,.0f} tokens, {100 * rate:.2f}% reused"
        tip = f"{label}: {after}. {number_at(card, f'cache.{key}')['source']}"
        rows.append((label, what, tokens, colour, after, tip, note))
    if not rows:
        return "<p>No level of the ladder could be computed.</p>"
    text = bars(rows, "")
    around = value_at(card, "cache.miss_per_request.rr")
    if around is not None:
        rate = value_at(card, "cache.rr")
        text += (
            f'<p class="sub">Round-robin replay, off this axis: {around:,.0f} tokens a request, '
            f"{100 * rate:.2f}% reused.</p>"
        )
    return text


def in_place(card: dict) -> str:
    """The device tier's part of each level, where the run has tiers."""
    rows = []
    for key, label, what in (
        *LEVELS[1:4],
        ("rr", "Round-robin", "requests dealt in turn"),
        LEVELS[4],
    ):
        node = number_at(card, f"cache.{key}_gpu")
        if node is None:
            continue
        colour = "var(--measured)" if key == "L5" else "var(--replayed)"
        after = f"{100 * node['value']:.1f}%"
        rows.append(
            (
                label,
                what,
                100 * node["value"],
                colour,
                after,
                f"{label}: {after}. {node['source']}",
                "",
            )
        )
    # The engines always say what they reused in place; without a replayed
    # level beside it the run has no tiers and there is nothing to set it against.
    replayed = any(row[3] == "var(--replayed)" for row in rows)
    return bars(rows, "%", 100.0) if replayed else ""


def line(points: list, top_value: float, unit: str) -> str:
    """One series over the window, on its own axis: points of (seconds,
    value, the seconds the point's bucket is long)."""
    left, right, top, bottom = 44, 384, 10, 150
    end = max(points[-1][0], 1.0)

    def at(seconds, value):
        x = left + (right - left) * seconds / end
        return x, bottom - (bottom - top) * min(value / top_value, 1.0)

    parts = ['<svg viewBox="0 0 400 176" role="img">']
    for share in (0, 0.5, 1):
        y = bottom - share * (bottom - top)
        parts.append(
            f'<line class="rule" x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}"/>'
        )
        tick = f"{share * top_value:g}{unit}"
        parts.append(
            f'<text class="dim" x="{left - 6}" y="{y + 4:.1f}" text-anchor="end">{tick}</text>'
        )
    for share in (0, 0.5, 1):
        x = left + share * (right - left)
        anchor = ("start", "middle", "end")[int(2 * share)]
        parts.append(
            f'<text class="dim" x="{x:.1f}" y="{bottom + 16}" text-anchor="{anchor}">{share * end / 60:.0f} min</text>'
        )
    path = " ".join(f"{x:.1f},{y:.1f}" for x, y in (at(*point[:2]) for point in points))
    parts.append(
        f'<polyline points="{path}" fill="none" stroke="var(--replayed)" stroke-width="2" '
        'stroke-linejoin="round" stroke-linecap="round"/>'
    )
    for seconds, value, bucket in points:
        x, y = at(seconds, value)
        tip = f"minute {seconds / 60:.1f}, {bucket:.0f} s: {value:.2f}{unit}"
        parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="transparent"><title>{tip}</title></circle>'
        )
    x, y = at(*points[-1][:2])
    parts.append(
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="var(--replayed)" stroke="#fff" stroke-width="2"/>'
    )
    return "".join(parts) + "</svg>"


def over_time(card: dict) -> str:
    series = card.get("series")
    if not series:
        return ""
    # Every bucket is `bucket_s` long but the last, which runs to the
    # window's end and has its own length where the card gives it.
    lengths = [series["bucket_s"]] * len(series["seconds"])
    if lengths and series.get("last_bucket_s") is not None:
        lengths[-1] = series["last_bucket_s"]
    panels = []
    for key, title, path, scale, unit in (
        (
            "idle_while_waiting",
            "Idle-while-waiting share",
            "load.idle_while_waiting",
            100,
            "%",
        ),
        ("imbalance", "Imbalance, max / mean", "load.imbalance_p90", 1, ""),
        ("queue_share", "Queue share of TTFT", "load.queue_share", 100, "%"),
    ):
        points = [
            (seconds, scale * value, length)
            for seconds, value, length in zip(series["seconds"], series[key], lengths)
            if value is not None
        ]
        whole = value_at(card, path)
        if scale == 100:
            said = "-" if whole is None else f"{100 * whole:.1f}% over the window"
        else:
            said = "-" if whole is None else f"P90 {whole:.2f} over the window"
        body = '<p class="sub">Not enough scrapes for a line.</p>'
        if len(points) > 1:
            highest = max(value for _, value, _ in points)
            top_value = 100.0 if scale == 100 and highest <= 100 else None
            top_value = top_value or 1.25 * highest or 1.0
            body = line(points, top_value, unit)
        panels.append(
            f'<div class="panel"><h2>{title}</h2><div class="sub">{said}</div>{body}</div>'
        )
    return f'<div class="grid">{"".join(panels)}</div>'


def shadow_panel(card: dict) -> str:
    """What the shadow policy would have done differently: the agreement as a
    table, then the comparison as the text form has it. Empty without the
    section."""
    section = card.get("shadow")
    if not section:
        return ""
    agreement = section["agreement"]
    rows = [("every selection", agreement)]
    for key, whose in (
        ("by_live_branch", "live branch"),
        ("by_shadow_branch", "shadow's branch"),
    ):
        rows += [(f"{whose} {b}", cell) for b, cell in agreement.get(key, {}).items()]
    table = "".join(
        f"<tr><td>{escape(label)}</td>"
        f'<td class="n">{sum(cell[name]["n"] for name in shadow.OUTCOMES):,}</td>'
        + "".join(
            f'<td class="n">{cell[name]["value"]:.1%}</td>' for name in shadow.OUTCOMES
        )
        + "</tr>"
        for label, cell in rows
    )
    said = "".join(
        f"<li>{escape(line.strip())}</li>" for line in shadow.comparison_lines(card)
    )
    return (
        f'<div class="panel"><h2>Shadow policy: {escape(str(section["policy"]))} beside '
        f'{escape(str(section["live_policy"]))}</h2><div class="sub">A shadow policy is asked beside '
        "the live one and decides nothing. Nothing of this panel is in the verdict. "
        f"Against the rows: {escape(shadow.counted(card))}.</div>"
        "<table><tr><th>Selections</th><th>n</th><th>Agreed</th><th>Other unit</th><th>No pick</th></tr>"
        f"{table}</table><ul>{said}</ul></div>"
    )


def rows_of(node, path: str = ""):
    if isinstance(node, dict) and "value" in node and "source" in node:
        yield path, node
        node = node.get("references") and {"references": node["references"]}
    if isinstance(node, dict):
        for key, child in node.items():
            if key not in ("validity", "series", "run"):
                yield from rows_of(child, f"{path}.{key}" if path else key)


def tile(label: str, node, form: str, note: str) -> str:
    value = "-" if node is None else form.format(node["value"])
    return (
        f'<div class="tile"><div class="label">{label}</div>'
        f'<div class="value">{value}</div><div class="note">{note}</div></div>'
    )


def misplaced_tile(card: dict) -> str:
    """The fourth headline: the load figures the verdict goes by, the least
    and the most of the waiting requests a placement could have spared. A
    card of scrape files with means alone has the first as an estimate and
    no second."""
    least, most = (
        number_at(card, f"load.misplaced_wait{end}") for end in ("", "_bound")
    )
    of = "of the waiting requests: "
    if least is None:
        return tile("Misplaced wait", None, "", of + "not on the card, see below")
    if most is None:
        note = of + "an estimate from means of the scrape intervals, no upper figure"
        return tile("Misplaced wait", least, "{:.1%}", note)
    both = {"value": (least["value"], most["value"])}
    note = of + "the least and the most a placement could have spared"
    return tile("Misplaced wait", both, "{0[0]:.1%} to {0[1]:.1%}", note)


def render(card: dict, name: str) -> str:
    run, window = card.get("run", {}), card.get("window", {})
    about = " · ".join(
        str(run.get(k)) for k in ("scene", "policy", "backend", "model", "pool")
    )
    seconds, requests = value_at(card, "window.seconds"), value_at(
        card, "window.requests"
    )
    span = f"window {seconds:,.0f} s from {window.get('start_utc')} + {window.get('warmup_s')} s, {requests:,.0f} requests"
    reasons = card["validity"]["reasons"]
    tiered = in_place(card)
    table = "".join(
        f'<tr><td>{escape(path)}</td><td class="n">{node["value"]:,.6g}</td>'
        f'<td class="n">{node["n"]:,}</td><td class="src">{escape(node["source"])}</td></tr>'
        for path, node in rows_of(card)
    )
    legend = (
        '<div class="legend"><i style="background:var(--replayed);margin-left:0"></i>replayed through the '
        'cache model<i style="background:var(--measured)"></i>measured by the engines</div>'
    )
    rules = f'<div class="sub" style="margin:8px 0 0">Thresholds: {escape(card["thresholds"]["said"])}.</div>'
    body = [
        f'<h1>{escape(name)}</h1><div class="sub">{escape(about)} · {escape(span)}</div>',
        f'<div class="panel verdict"><b>VERDICT</b>{escape(card["verdict"])}{rules}</div>',
        '<div class="tiles">'
        + tile(
            "Controllable share",
            number_at(card, "controllable_share"),
            "{:.1%}",
            "P queue + P compute over TTFT",
        )
        + tile(
            "Engine-reported reuse (L5)",
            number_at(card, "cache.L5"),
            "{:.2%}",
            "of the prompt tokens",
        )
        + tile(
            "Queue share of TTFT",
            number_at(card, "load.queue_share"),
            "{:.1%}",
            "the prefill queue",
        )
        + misplaced_tile(card)
        + "</div>",
        f'<div class="panel"><h2>Prompt tokens a request computes, by level of the ladder</h2>{legend}{ladder(card)}</div>',
    ]
    if tiered:
        body.append(
            '<div class="panel"><h2>Prompt tokens reused in place, on the device tier</h2>'
            f'<div class="sub">The rest of a level\'s reuse is loaded from a peer or a lower tier.</div>{legend}{tiered}</div>'
        )
    body.append(over_time(card))
    body.append(shadow_panel(card))
    body.append(
        f'<div class="panel"><h2>Left out, or not to be relied on ({len(reasons)})</h2><ul>'
        + "".join(f"<li>{escape(reason)}</li>" for reason in reasons)
        + "</ul></div>"
    )
    body.append(
        '<div class="panel"><h2>Every number, with its samples and its source</h2><table>'
        f"<tr><th>Key</th><th>Value</th><th>n</th><th>Source</th></tr>{table}</table></div>"
    )
    return (
        '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>Routing scorecard · {escape(name)}</title><style>{STYLE}</style></head><body>"
        "<header>ATOM<span>ROUTING SCORECARD</span></header><main>"
        + "".join(body)
        + "</main></body></html>\n"
    )
