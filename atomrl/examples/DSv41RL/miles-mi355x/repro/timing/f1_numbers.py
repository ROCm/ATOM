# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""AtomRL (F1, the 80-step full-parameter run) numbers quoted in the Miles report.

Inputs (../data/f1/): steps.csv (one row per step, extracted from the run's trainer log by the audit parser),
audit.json (its aggregates and the validation lines), bounds.json (the window sensitivity), crosscheck.json (the
second clock: request-level timestamps).
steps.csv columns used: delta = wall seconds between adjacent step callbacks, total_s = the trainer's step timer,
gen_s / old_s / update_s / opt_s / sync_s = phase timers, output_tokens, all_tokens, hit_cap (replies that reached
the 2048-token cap).

Usage: python3 -I f1_numbers.py [F1_DATA_DIR]
"""

import csv
import json
import statistics as st
import sys
from pathlib import Path

D = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else Path(__file__).resolve().parent.parent / "data" / "f1"
)
rows = {int(r["step"]): r for r in csv.DictReader((D / "steps.csv").open())}
audit = json.loads((D / "audit.json").read_text())
bounds = json.loads((D / "bounds.json").read_text())
cross = json.loads((D / "crosscheck.json").read_text())


def f(s, k):
    return float(rows[s][k])


# Steps 2-3 (ladder levels 1-3 reference)
d2, d3 = f(2, "delta"), f(3, "delta")
m23 = (d2 + d3) / 2
seg = {
    "generation": (f(2, "gen_s") + f(3, "gen_s")) / 2,
    "old": (f(2, "old_s") + f(3, "old_s")) / 2,
    "fb": (f(2, "update_s") - f(2, "opt_s") + f(3, "update_s") - f(3, "opt_s")) / 2,
    "adam": (f(2, "opt_s") + f(3, "opt_s")) / 2,
    "sync": (f(2, "sync_s") + f(3, "sync_s")) / 2,
}
print(f"steps 2-3 wall: {d2:.1f} / {d3:.1f}, mean {m23:.2f} s")
print("steps 2-3 phases: " + ", ".join(f"{k} {v:.1f}" for k, v in seg.items()))
print(f"steps 2-3 switch (wall - sum of phases): {m23 - sum(seg.values()):.2f} s")
print(f"old-policy forward step 2 / 3: {f(2, 'old_s'):.1f} / {f(3, 'old_s'):.1f} s")

# Steady window of the report: steps 2-79 without step 40 (the step with the validation pass)
steady = [s for s in range(2, 80) if s != 40]
assert len(steady) == 77
med = st.median(f(s, "total_s") for s in steady)
print(f"\nsteady (steps 2-79 without 40, n={len(steady)}): timer median {med:.3f} s")
print(
    f"  audit.json steady median total_s {audit['steady']['median']['total_s']:.3f} s"
)
print(
    f"  steps 4-80 timer median {st.median(f(s, 'total_s') for s in range(4, 81)):.3f} s (same value)"
)
phase_med = {
    "generation": st.median(f(s, "gen_s") for s in steady),
    "old": st.median(f(s, "old_s") for s in steady),
    "fb": st.median(f(s, "update_s") - f(s, "opt_s") for s in steady),
    "adam": st.median(f(s, "opt_s") for s in steady),
    "sync": st.median(f(s, "sync_s") for s in steady),
}
print("  phase medians: " + ", ".join(f"{k} {v:.1f}" for k, v in phase_med.items()))
reply = sum(int(rows[s]["output_tokens"]) for s in steady)
hits = sum(int(rows[s]["hit_cap"]) for s in steady)
tokens = sum(int(rows[s]["all_tokens"]) for s in steady)
n_rep = 128 * len(steady)
print(
    f"  mean reply {reply / n_rep:.0f} tokens; {100 * hits / n_rep:.1f}% at the 2048 cap; "
    f"input + output per step {tokens / len(steady):.0f} tokens"
)
print(
    f"  outside the step timer (crosscheck): {cross['omitted_s_per_step']:.2f} s per step"
)
sens = bounds["sensitivity"]
lo, hi = min(v["s"] for v in sens.values()), max(v["s"] for v in sens.values())
windows = ", ".join(f"{k} {v['s']:.1f}" for k, v in sens.items())
print(f"  window sensitivity: {lo:.1f}-{hi:.1f} s per step ({windows})")
ev = [e[2] for e in audit["evals"] if " acc=" in e[2]]
print("  validation: " + "; ".join(x.split(" score_mean")[0] for x in ev))

# Steps 4-24 (ladder level 4 reference, same steps as the 24-step Miles runs)
w = range(4, 25)
print(f"\nsteps 4-24: wall median {st.median(f(s, 'delta') for s in w):.2f} s")
print(f"  output tokens mean {st.mean(int(rows[s]['output_tokens']) for s in w):.0f}")
m23_out = (int(rows[2]["output_tokens"]) + int(rows[3]["output_tokens"])) / 2
print(
    f"  output tokens steps 4-24 vs steps 2-3: {st.mean(int(rows[s]['output_tokens']) for s in w) / m23_out - 1:+.1%}"
)
