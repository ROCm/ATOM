# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Where a P/D request's wait for its KV goes, hop by hop (LLM-Booster #883).

Reads, with ``ATOM_MORIIO_TRANSFER_STATS=1`` on both ends:

- P's logs: ``MoRIIO transfer stats: ... queue_ms= wait_ms= write_ms= ... stage=``,
  one line per push per PP stage;
- D's logs: ``MoRIIO write timeline: ... gate_ms= report_ms= pickup_ms= total_ms=``,
  one line per receive;

and, with ``ATOM_REQUEST_LOG`` on D, each request's ``park_ms`` / ``kv_ms`` /
``ttft_ms``. Prints p50 / p90 / mean per hop.

    python3 pd_timeline_report.py --logs P*.log D*.log --reqlog <request-log dir>
"""

import argparse
import glob
import json
import os
import re
import statistics

KV = re.compile(r"(\w+)=([-\w.]+)")


def quantile(sorted_values, f):
    return sorted_values[int(f * (len(sorted_values) - 1))]


def summary(name, values):
    v = sorted(x for x in values if x is not None)
    if v:
        print(
            f"  {name:<34} n={len(v):6d}  p50 {quantile(v, 0.5):8.1f}"
            f"  p90 {quantile(v, 0.9):8.1f}  mean {statistics.mean(v):8.1f} ms"
        )


def fields(line, marker):
    return dict(KV.findall(line.split(marker, 1)[1]))


def read_logs(paths):
    push = {}  # PP stage -> field -> values
    recv = {"gate_ms": [], "report_ms": [], "pickup_ms": [], "total_ms": []}
    for path in paths:
        with open(path, errors="replace") as fh:
            for line in fh:
                if "MoRIIO transfer stats:" in line and "fabric-write" in line:
                    f = fields(line, "MoRIIO transfer stats:")
                    stage = push.setdefault(
                        int(f.get("stage", 0)),
                        {"queue_ms": [], "wait_ms": [], "write_ms": []},
                    )
                    for key, values in stage.items():
                        if key in f:
                            values.append(float(f[key]))
                elif "MoRIIO write timeline:" in line:
                    f = fields(line, "MoRIIO write timeline:")
                    for key, values in recv.items():
                        if key in f:
                            values.append(float(f[key]))
    return push, recv


def read_requests(paths):
    rows = []
    for p in paths:
        files = (
            sorted(glob.glob(os.path.join(p, "*.jsonl"))) if os.path.isdir(p) else [p]
        )
        for path in files:
            with open(path) as fh:
                for line in fh:
                    try:
                        rows.append(json.loads(line))
                    except ValueError:
                        pass
    return rows


def both(row, a, b):
    return row.get(a) is not None and row.get(b) is not None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", nargs="*", default=[])
    ap.add_argument("--reqlog", nargs="*", default=[])
    args = ap.parse_args()

    push, recv = read_logs(args.logs)
    if push:
        print(
            "P, per push and PP stage (queue: arrival -> taken by the write service;"
            " wait: -> posted; write: -> found done):"
        )
        for stage in sorted(push):
            for key, values in push[stage].items():
                summary(f"stage {stage} {key}", values)
    if any(recv.values()):
        print(
            "D, per receive (gate: scheduled -> write asked; report: -> last stage"
            " reported; pickup: -> a step took it):"
        )
        for key, values in recv.items():
            summary(key, values)

    rows = read_requests(args.reqlog)
    if rows:
        print(f"D requests ({len(rows)}), from arrival:")
        summary("park_ms (began waiting for KV)", [r.get("park_ms") for r in rows])
        summary("kv_ms (scheduler found KV)", [r.get("kv_ms") for r in rows])
        summary(
            "kv wait (kv_ms - park_ms)",
            [r["kv_ms"] - r["park_ms"] for r in rows if both(r, "kv_ms", "park_ms")],
        )
        summary(
            "first token after KV",
            [r["ttft_ms"] - r["kv_ms"] for r in rows if both(r, "ttft_ms", "kv_ms")],
        )
        summary("ttft_ms (D side)", [r.get("ttft_ms") for r in rows])


if __name__ == "__main__":
    main()
