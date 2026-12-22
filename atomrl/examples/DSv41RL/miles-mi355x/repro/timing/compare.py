# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Ladder levels 1-3 metric and comparison (the pinned tuning comparison script).

Metric = mean of steps 2 and 3 of the 'pairhwq' block of each run's steps.json (written on the node from the
run's step events). Segments: rest = train - old_median - fb_median - adam_median; other = steps.json 'other'
(gap + offload_rollout + switch_to_rollout + kv_onload); weight_sync, generation as in steps.json.
Only closed runs (<run>/closed) with steps 2 and 3 closed are used.

Usage: python3 -I compare.py BASE_ARM[,BASE_ARM...] CAND_ARM[,CAND_ARM...] [RUNS_DIR]
  arm = a directory under RUNS_DIR (default ../data/runs); every closed run under it is taken.
Prints per run, per group mean / SD / n, and cand - base for the step and each segment. The AtomRL reference
(F1, steps 2-3 of the 80-step run: 183.5 s etc.) is printed for reference.

Same computation as the pinned original (sha256 bc71e2cd...); only the runs root is a parameter and the code is
black-formatted.
"""

import glob
import json
import statistics as st
import sys
from pathlib import Path

M = (
    Path(sys.argv[3])
    if len(sys.argv) > 3
    else Path(__file__).resolve().parent.parent / "data" / "runs"
)
SEG = [
    ("step", "seconds"),
    ("generation", "generation"),
    ("old", "old_median"),
    ("fb", "fb_median"),
    ("adam", "adam_median"),
    ("train_rest", "rest"),
    ("other", "other"),
    ("sync", "weight_sync"),
]
F1 = {
    "seconds": 183.5,
    "generation": 35.4,
    "old_median": 38.7,
    "fb_median": 25.2,
    "adam_median": 47.5,
    "rest": 0.0,
    "other": 0.5,
    "weight_sync": 36.3,
}


def runs(arm):
    out = []
    for f in sorted(glob.glob(str(M / arm / "m*" / "steps.json"))):
        S = Path(f).parent
        if not (S / "closed").exists():
            continue
        d = {
            x["step"]: dict(x)
            for x in json.loads(Path(f).read_text())["pairhwq"]["steps"]
        }
        if not all(k in d and d[k]["closed"] for k in (2, 3)):
            print(f"skip {arm} {S.name}: step 2/3 not closed")
            continue
        for x in d.values():
            x["rest"] = x["train"] - x["old_median"] - x["fb_median"] - x["adam_median"]
        out.append((f"{arm}:{S.name}", {k: (d[2][k] + d[3][k]) / 2 for _, k in SEG}))
    return out


def group(spec):
    rs = [r for arm in spec.split(",") for r in runs(arm)]
    assert rs, f"no closed run for {spec}"
    return rs


def summ(rs, k):
    v = [r[1][k] for r in rs]
    return st.mean(v), (st.stdev(v) if len(v) > 1 else float("nan")), len(v)


base, cand = group(sys.argv[1]), group(sys.argv[2])
for label, rs in (("base", base), ("cand", cand)):
    for name, v in rs:
        print(f"{label} {name} " + " ".join(f"{s}={v[k]:.2f}" for s, k in SEG))
print("| segment | base mean (SD, n) | cand mean (SD, n) | cand - base | F1 |")
for s, k in SEG:
    bm, bs, bn = summ(base, k)
    cm, cs, cn = summ(cand, k)
    print(
        f"| {s} | {bm:.2f} ({bs:.2f}, {bn}) | {cm:.2f} ({cs:.2f}, {cn}) | {cm - bm:+.2f} | {F1[k]} |"
    )
