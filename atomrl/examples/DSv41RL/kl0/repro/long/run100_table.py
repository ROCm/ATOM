# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Section 5 of the report, the 100-step runs: validation table, steps 50-100 means, entropy and mismatch, from the
j100.json files in kl0/repro/data/run100 (written by j100.py; KL=0 runs: k100-1 / k100-2, standard: s100-1 / s100-2,
the same prompt order). Accuracies are rounded to whole answers (n = 1024). Also the standard config's share of response
tokens whose train / rollout log-prob differs by more than 0.1 (AtomRL's mismatch/frac_abs_gt_0.1, steps 1-4), read
from the callbacks lines in data/collapse/s100-*.log.

  python3 -I run100_table.py [data/run100]
"""

import json
import re
import statistics as st
import sys
from pathlib import Path

D = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else Path(__file__).resolve().parent.parent / "data" / "run100"
)
RUNS = ("k100-1", "k100-2", "s100-1", "s100-2")


def acc(r, g):
    e = r["evals"][str(g)]
    return round(e["acc"] * e["n"]) / e["n"]


def win(r, key, lo, hi):
    return st.mean(x[key] for x in r["steps"] if lo <= x["step"] <= hi)


def main():
    R = {n: json.loads((D / n / "j100.json").read_text()) for n in RUNS}
    print("step   " + " ".join(f"{g:5d}" for g in range(0, 101, 10)))
    for n, r in R.items():
        print(
            f"{n:7}"
            + " ".join(f"{100 * acc(r, g):5.1f}" for g in range(0, 101, 10))
            + f"   verdict {r['verdict']}"
        )
    late = {n: st.mean(acc(r, g) for g in range(50, 101, 10)) for n, r in R.items()}
    k = st.mean(late[n] for n in RUNS[:2])
    s = st.mean(late[n] for n in RUNS[2:])
    print(
        f"val mean steps 50-100: KL=0 {100 * k:.1f}% standard {100 * s:.1f}% diff {100 * (k - s):+.1f} points; "
        f"KL=0 range {100 * min(acc(R[n], g) for n in RUNS[:2] for g in range(50, 101, 10)):.1f}-"
        f"{100 * max(acc(R[n], g) for n in RUNS[:2] for g in range(50, 101, 10)):.1f}%"
    )
    for n, r in R.items():
        print(
            f"{n}: entropy 1-10 {win(r, 'entropy', 1, 10):.3f} 91-100 {win(r, 'entropy', 91, 100):.3f}; "
            f"native k3 1-10 {win(r, 'native_k3', 1, 10):.4f} 91-100 {win(r, 'native_k3', 91, 100):.3f}; "
            f"reward 1-25 {win(r, 'reward_accuracy', 1, 25):.4f}"
        )
    rk = st.mean(win(R[n], "reward_accuracy", 1, 25) for n in RUNS[:2])
    rs = st.mean(win(R[n], "reward_accuracy", 1, 25) for n in RUNS[2:])
    print(f"reward 1-25 KL=0 - standard {100 * (rk - rs):+.2f} points")
    for n in RUNS[2:]:
        log = (D.parent / "collapse" / f"{n}.log").read_text()
        f = {
            int(a): float(b)
            for a, b in re.findall(
                r"callbacks: step=(\d+) .*?mismatch/frac_abs_gt_0\.1=(\S+)", log
            )
        }
        print(
            f"{n}: |train - rollout log-prob| > 0.1 on {100 * st.mean(f[i] for i in range(1, 5)):.1f}% of response tokens (steps 1-4)"
        )
    for g in (20, 30):
        d = st.mean(acc(R[n], g) for n in RUNS[:2]) - st.mean(
            acc(R[n], g) for n in RUNS[2:]
        )
        print(f"val step {g}: KL=0 - standard {100 * d:+.1f} points")


if __name__ == "__main__":
    main()
