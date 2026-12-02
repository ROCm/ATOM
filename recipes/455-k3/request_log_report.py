# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""DSpark acceptance against context length, from ``ATOM_REQUEST_LOG`` (LLM-Booster #878).

``ATOM_REQUEST_LOG`` writes one JSON line per finished request on D. Per
context-length bin this prints the requests, verify steps, acceptance per
drafted token, tokens per forward, and the per-request spread.

    python3 request_log_report.py <request-log dir or files> [--bin 8192]
"""

import argparse
import glob
import json
import os
import statistics


def quantile(sorted_values, f):
    return sorted_values[int(f * (len(sorted_values) - 1))]


def read_rows(paths, min_steps):
    files = []
    for p in paths:
        files += (
            sorted(glob.glob(os.path.join(p, "*.jsonl"))) if os.path.isdir(p) else [p]
        )
    rows = []
    for path in files:
        with open(path) as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("steps", 0) >= min_steps and r.get("drafted", 0) > 0:
                    rows.append(r)
    return rows, len(files)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument(
        "--bin", type=int, default=8192, help="context-length bin width in tokens"
    )
    ap.add_argument(
        "--min-steps",
        type=int,
        default=5,
        help="ignore requests with fewer verify steps",
    )
    args = ap.parse_args()

    rows, n_files = read_rows(args.paths, args.min_steps)
    print(
        f"{len(rows)} requests from {n_files} files (>= {args.min_steps} verify steps)"
    )
    if not rows:
        return
    bins = {}
    for r in rows:
        bins.setdefault(r["prompt"] // args.bin, []).append(r)
    print(
        f"{'context (tokens)':>18} {'reqs':>6} {'steps':>8} {'acc/draft':>9}"
        f" {'tok/fwd':>8} {'p25-p75 acc':>12}"
    )
    for b in sorted(bins):
        rs = bins[b]
        steps = sum(r["steps"] for r in rs)
        accepted = sum(r["accepted"] for r in rs)
        acc = accepted / sum(r["drafted"] for r in rs)
        per = sorted(r["accepted"] / r["drafted"] for r in rs)
        print(
            f"{b * args.bin:>8}-{(b + 1) * args.bin:<9} {len(rs):>6} {steps:>8} {acc:>9.3f}"
            f" {1 + accepted / steps:>8.2f}"
            f" {quantile(per, 0.25):>5.2f}-{quantile(per, 0.75):<5.2f}"
        )
    total = sum(r["accepted"] for r in rows) / sum(r["drafted"] for r in rows)
    median_ctx = statistics.median(r["prompt"] for r in rows)
    print(
        f"all: acceptance {total:.3f}, k={max(r['k'] for r in rows)},"
        f" median context {median_ctx:.0f} tokens"
    )


if __name__ == "__main__":
    main()
