# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Section 5 of the report, the 25-step runs: KL=0 config (k25, 4 runs) vs standard config (s25, 5 runs), from the
j25.json files in kl0/repro/data/run25 (written by j25.py; every run's verdict must be OK, i.e. for k25 a zero
train-rollout KL at every step). Reported: mean training reward (reward/accuracy over steps 1-25), validation accuracy
at step 25 (128 prompts x 8) and the improvement step 25 - step 0. Accuracies are rounded to whole answers (n = 1024).

  python3 -I run25_groups.py [data/run25]
"""

import json
import statistics as st
import sys
from pathlib import Path

D = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else Path(__file__).resolve().parent.parent / "data" / "run25"
)
GROUPS = {
    "k25": [f"k25-{i}" for i in range(1, 5)],
    "s25": [f"s25-{i}" for i in range(1, 6)],
}


def acc(r, g):
    e = r["evals"][str(g)]
    return round(e["acc"] * e["n"]) / e["n"]


def main():
    out = {}
    for kind, names in GROUPS.items():
        runs = [json.loads((D / n / "j25.json").read_text()) for n in names]
        assert all(r["verdict"] == "OK" for r in runs), [
            (r["run"], r["verdict"]) for r in runs
        ]
        rew = st.mean(st.mean(x["reward_accuracy"] for x in r["steps"]) for r in runs)
        v0, v25 = st.mean(acc(r, 0) for r in runs), st.mean(acc(r, 25) for r in runs)
        out[kind] = rew, v25, v25 - v0
        zero = all(
            r["summary"]["all_exact"] and r["summary"]["max_abs_k3"] == 0 for r in runs
        )
        print(
            f"{kind} n={len(runs)}: reward 1-25 {rew:.4f}; val step 0 {100 * v0:.1f}% step 25 {100 * v25:.1f}% "
            f"(+{100 * (v25 - v0):.1f} points); bitwise / KL 0 at every step: {zero}"
        )
    print(
        f"k25 - s25: reward {100 * (out['k25'][0] - out['s25'][0]):+.2f} points, "
        f"val25 {100 * out['k25'][1]:.1f}% vs {100 * out['s25'][1]:.1f}%"
    )


if __name__ == "__main__":
    main()
