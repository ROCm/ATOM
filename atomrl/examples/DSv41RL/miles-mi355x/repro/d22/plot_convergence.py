# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Draw the report's convergence chart (report/charts/miles-convergence.svg) and print its numbers.

Series: Miles 16x MI355X = R3 (r3_as_atomrl.log from extract_r3.py); AtomRL 16x MI355X = mean of R1 and R2
(trainer logs, reward/accuracy). A_k = step k+1. Thick lines: 5-step moving mean (shorter windows
at the ends); thin lines: per-step values; right-hand labels: mean of steps 76-80.
The chart text (title, axis, series names) is read from a labels JSON (chart_labels.zh.json is the report's).

Usage: python3 -I plot_convergence.py R3_AS_ATOMRL_LOG R1_LOG R2_LOG LABELS_JSON OUT_SVG
"""

import json
import re
import sys
from pathlib import Path

R3, R1, R2, LABELS, OUT = sys.argv[1:6]


def atomrl(path):
    v = {}
    for line in Path(path).read_text(errors="ignore").splitlines():
        if "atomrl.trainer.callbacks: step=" not in line:
            continue
        m = re.search(r" step=(\d+) ", line)
        a = re.search(r"reward/accuracy=([0-9.eE+-]+)", line)
        if m and a:
            v.setdefault(int(m.group(1)) - 1, float(a.group(1)))  # A_k = step k+1
    return v


r1 = atomrl(R1)
r2 = atomrl(R2)
r3 = atomrl(R3)
lab = json.loads(Path(LABELS).read_text(encoding="utf-8"))
K = range(81)
assert all(k in r1 and k in r2 and k in r3 for k in K), (len(r1), len(r2), len(r3))
atom = {k: (r1[k] + r2[k]) / 2 for k in K}


def mean(d, ks):
    ks = [k for k in ks if k in d]
    return sum(d[k] for k in ks) / len(ks)


F5, L5 = range(5), range(76, 81)
print(
    f"first5->last5  m355 {mean(r3, F5):.3f}->{mean(r3, L5):.3f}  "
    f"r1 {mean(r1, F5):.3f}->{mean(r1, L5):.3f} r2 {mean(r2, F5):.3f}->{mean(r2, L5):.3f}"
)
print(f"81-step mean  r3 {mean(r3, K):.3f} r1 {mean(r1, K):.3f} r2 {mean(r2, K):.3f}")
print(
    f"steps 76-80 mean (chart labels)  m355 {mean(r3, L5):.3f} "
    f"atomrl {mean(atom, L5):.3f}"
)


def smooth(d, w=5):
    h = w // 2
    return {k: mean(d, range(k - h, k + h + 1)) for k in K if k in d}


S = [
    (lab["series"][0], "#f47230", smooth(r3), r3),
    (lab["series"][1], "#00b894", smooth(atom), atom),
]
W, H = 880, 536
L, R, T, B = 64, 250, 72, 64
x0, x1, y0, y1 = 0, 80, 0.25, 0.95


def X(k):
    return L + (k - x0) / (x1 - x0) * (W - L - R)


def Y(v):
    return T + (y1 - v) / (y1 - y0) * (H - T - B)


FONT = "Noto Sans CJK SC, PingFang SC, Microsoft YaHei, sans-serif"
o = [
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="{FONT}">',
    f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
    f'<text x="{L}" y="24" font-size="16" font-weight="600" fill="#191919">{lab["title"]}</text>',
    f'<text x="{L}" y="44" font-size="12" fill="#666666">{lab["subtitle1"]}</text>',
    f'<text x="{L}" y="60" font-size="12" fill="#666666">{lab["subtitle2"]}</text>',
]
o.append(
    f'<defs><clipPath id="plot"><rect x="{L}" y="{T}" width="{W-L-R}" height="{H-T-B}"/></clipPath></defs>'
)
for v in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    o.append(
        f'<line x1="{L}" x2="{W-R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="#e8e8e8" stroke-width="1"/>'
    )
    o.append(
        f'<text x="{L-8}" y="{Y(v)+4:.1f}" font-size="12" fill="#666666" text-anchor="end">{int(v*100)}%</text>'
    )
for k in [0, 20, 40, 60, 80]:
    o.append(
        f'<text x="{X(k):.1f}" y="{H-B+20}" font-size="12" fill="#666666" text-anchor="middle">{k}</text>'
    )
o.append(
    f'<line x1="{L}" x2="{W-R}" y1="{H-B}" y2="{H-B}" stroke="#bdbdbd" stroke-width="1"/>'
)
o.append(
    f'<text x="{(L+W-R)/2:.1f}" y="{H-12}" font-size="12" fill="#666666" text-anchor="middle">{lab["x_axis"]}</text>'
)


def path(d):
    segs = []
    cur = []
    for k in K:
        if k in d:
            cur.append(f"{X(k):.1f},{Y(d[k]):.1f}")
        elif cur:
            segs.append(cur)
            cur = []
    if cur:
        segs.append(cur)
    return "".join("M" + " L".join(s) for s in segs)


for name, c, sm, raw in S:
    o.append(
        f'<path d="{path(raw)}" fill="none" stroke="{c}" stroke-opacity="0.28" stroke-width="1" '
        f'clip-path="url(#plot)"/>'
    )
for name, c, sm, raw in S:
    o.append(
        f'<path d="{path(sm)}" fill="none" stroke="#ffffff" stroke-width="4" stroke-linejoin="round"/>'
    )
    o.append(
        f'<path d="{path(sm)}" fill="none" stroke="{c}" stroke-width="2.25" stroke-linejoin="round">'
        f"<title>{name}</title></path>"
    )
# end labels, de-collided
ends = sorted(
    [(mean(raw, range(76, 81)), name, c, sm[80]) for name, c, sm, raw in S],
    reverse=True,
)
ys = []
for v, name, c, e in ends:
    y = Y(e)
    if ys and y - ys[-1] < 30:
        y = ys[-1] + 30
    ys.append(y)
for (v, name, c, e), y in zip(ends, ys):
    o.append(
        f'<circle cx="{X(80):.1f}" cy="{Y(e):.1f}" r="4" fill="{c}" stroke="#ffffff" stroke-width="2"/>'
    )
    o.append(
        f'<line x1="{X(80)+6:.1f}" y1="{Y(e):.1f}" x2="{X(80)+14:.1f}" y2="{y:.1f}" stroke="#bdbdbd"/>'
    )
    a, b = name.split(" · ", 1)
    o.append(
        f'<text x="{X(80)+18:.1f}" y="{y-2:.1f}" font-size="12" font-weight="600" fill="#191919">'
        f"{a} {v*100:.0f}%</text>"
    )
    o.append(
        f'<text x="{X(80)+18:.1f}" y="{y+13:.1f}" font-size="11" fill="#666666">{b}</text>'
    )
o.append("</svg>")
Path(OUT).write_text("\n".join(o), encoding="utf-8")
print("wrote", OUT)
