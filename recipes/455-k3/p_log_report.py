#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""plog_report.py <P stage-0 log (k3pd2_<tag>_PA0.log)> [--from HH:MM:SS] [--to HH:MM:SS]

Per-minute view of P's scheduler from its own log lines:
  - "Scheduled prefill batch": micro-batches per s, requests and new tokens per micro-batch, new tok/s, mean cached
    prefix per request, relative attention work (sum new * (prefix + new / 2))
  - "[Pool Pressure] ... state: U/T used": KDA state-slot occupancy (live slots held by running requests and by
    finished requests waiting for their handoff to D)
  - "[Cache Stats Interval]": prefix hit rate
and a summary over [--from, --to].
"""

import argparse
import collections
import re

ap = argparse.ArgumentParser()
ap.add_argument("log")
ap.add_argument("--from", dest="t0", default="00:00:00")
ap.add_argument("--to", dest="t1", default="99:99:99")
a = ap.parse_args()

RB = re.compile(
    r"\[atom (\d+:\d+):(\d+)\] Scheduled prefill batch: (\d+) reqs, (\d+) new tokens "
    r"\(done: \[([^\]]*)\], new: \[([^\]]*)\]\)"
)
RS = re.compile(r"\[atom (\d+:\d+):(\d+)\] \[Pool Pressure\].*state: (\d+)/(\d+) used")
RH = re.compile(
    r"\[atom (\d+:\d+):(\d+)\] \[Cache Stats Interval\] Reqs: (\d+), .*Hit: ([\d.]+)%"
)
mins = collections.defaultdict(
    lambda: {
        "b": 0,
        "r": 0,
        "new": 0,
        "done": 0,
        "aw": 0.0,
        "st": [],
        "stT": 0,
        "hit": [],
    }
)
allst, allb = [], []
with open(a.log, errors="replace") as f:
    for raw in f:
        for line in raw.split("\r"):
            m = RB.search(line)
            if m:
                t = f"{m[1]}:{m[2]}"
                if not (a.t0 <= t <= a.t1):
                    continue
                done = [int(x) for x in m[5].split(",") if x.strip()]
                new = [int(x) for x in m[6].split(",") if x.strip()]
                x = mins[m[1]]
                x["b"] += 1
                x["r"] += int(m[3])
                x["new"] += int(m[4])
                x["done"] += sum(done)
                x["aw"] += sum(n * (d + n / 2) for d, n in zip(done, new))
                allb.append((int(m[3]), int(m[4])))
                continue
            m = RS.search(line)
            if m:
                t = f"{m[1]}:{m[2]}"
                if a.t0 <= t <= a.t1:
                    mins[m[1]]["st"].append(int(m[3]))
                    mins[m[1]]["stT"] = int(m[4])
                    allst.append(int(m[3]))
                continue
            m = RH.search(line)
            if m:
                t = f"{m[1]}:{m[2]}"
                if a.t0 <= t <= a.t1 and int(m[3]) > 0:
                    mins[m[1]]["hit"].append(float(m[4]))
print(
    "min    ubatch/s  reqs/ub  new tok/ub  new tok/s  prefix/req  attn work/s(rel)  state slots used (mean/max of T)  hit%"
)
base = None
for k in sorted(mins):
    x = mins[k]
    if x["b"] < 3:
        continue
    aw = x["aw"] / 60
    base = base or aw
    st = x["st"]
    print(
        f"{k}  {x['b'] / 60:8.2f}  {x['r'] / x['b']:7.1f}  {x['new'] / x['b']:10.0f}  {x['new'] / 60:9.0f}  "
        f"{x['done'] / max(1, x['r']):10.0f}  {aw / base:8.2f}          "
        f"{(sum(st) / len(st)) if st else float('nan'):6.0f} / {max(st) if st else 0:3d} of {x['stT']:3d}"
        f"                {(sum(x['hit']) / len(x['hit'])) if x['hit'] else float('nan'):5.1f}"
    )
if allst:
    s = sorted(allst)
    n = len(s)
    print(
        f"\nstate slots used over the range: p10 {s[n // 10]}, p50 {s[n // 2]}, p90 {s[9 * n // 10]}, max {s[-1]}; "
        f">= 90% of the pool {100 * sum(v >= 0.9 * mins[next(iter(mins))]['stT'] for v in s) / n:.0f}% of samples"
    )
if allb:
    r = sorted(b[0] for b in allb)
    t = sorted(b[1] for b in allb)
    n = len(allb)
    print(
        f"micro-batches {n}: reqs p50 {r[n // 2]} / p90 {r[9 * n // 10]}; new tokens p10 {t[n // 10]}, p50 {t[n // 2]}, "
        f"p90 {t[9 * n // 10]}, max {t[-1]}; full (>= 15000) {100 * sum(v >= 15000 for v in t) / n:.1f}%"
    )
