# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Ladder level 4 metric (the pinned L4 script).

Per-step wall time of one Miles run for all steps, from the driver's 'ready' events in the run's receipts (step k
wall = ready(k-1) -> ready(k), driver pid, monotonic ns), plus the per-step workload from the 'rows' events (128
samples, sum of prompt and response tokens).
AtomRL (F1) for the same step numbers from the F1 per-step table steps.csv (wall = delta column; input_tokens,
output_tokens).
Steady state = median over steps FROM..N (default FROM 4).
Workload check per step: Miles prompt-token sum == F1 input_tokens (same prompts in the same order), printed as
same_prompts.

Usage: python3 -I l4_steady.py RUN_DIR [FROM] [F1_STEPS_CSV]
  RUN_DIR = a directory with receipts/<node>/events-*.jsonl (../data/l4/<arm>/<run>);
  F1_STEPS_CSV defaults to ../data/f1/steps.csv.

Same computation as the pinned original (sha256 93178ba8...); only the F1 table path is a parameter, the code is
black-formatted, and one comment is corrected: the original said F1's quoted 140.6 s is the timer median of steps
4-80; the report's 140.6 s (140.613) is the timer median of steps 2-79 without step 40 (f1_numbers.py), and the
median of steps 4-80 printed here happens to be the same value.
"""

import csv
import glob
import json
import statistics as st
import sys
from pathlib import Path

run = Path(sys.argv[1])
first = int(sys.argv[2]) if len(sys.argv) > 2 else 4
F1_CSV = (
    Path(sys.argv[3])
    if len(sys.argv) > 3
    else Path(__file__).resolve().parent.parent / "data" / "f1" / "steps.csv"
)
ev = []
for fn in sorted(glob.glob(str(run / "receipts" / "*" / "events-*.jsonl"))):
    ev.extend(
        json.loads(x) for x in Path(fn).read_text().splitlines() if x.endswith("}")
    )
ready = [e for e in ev if e["stage"] == "ready"]
drv = {(e["node"], e["pid"]) for e in ready}
assert len(drv) == 1, ("ready events from more than one driver", drv)
by = {}
for e in ready:
    assert e["step"] not in by, ("duplicate ready", e["step"])
    by[e["step"]] = e["mono"]
rows = {e["step"]: e for e in ev if e["stage"] == "rows"}
f1 = {int(r["step"]): r for r in csv.DictReader(F1_CSV.read_text().splitlines())}
out = []
k = 1
while (k - 1) in by and k in by:
    wall = (by[k] - by[k - 1]) * 1e-9
    assert wall > 0
    r = rows.get(k - 1)
    s = r["samples"] if r else []
    prompt = sum(x["prompt"] for x in s)
    resp = sum(x["response"] for x in s)
    f = f1.get(k)
    out.append(
        {
            "step": k,
            "wall": round(wall, 3),
            "samples": len(s),
            "prompt_tokens": prompt,
            "response_tokens": resp,
            "f1_wall": (
                (float(f["delta"]) if f["delta"] else float(f["total_s"]))
                if f
                else None
            ),
            "f1_input_tokens": int(f["input_tokens"]) if f else None,
            "f1_output_tokens": int(f["output_tokens"]) if f else None,
            "same_prompts": (f is not None and prompt == int(f["input_tokens"])),
        }
    )
    k += 1
print(
    "| step | Miles wall s | samples | prompt tok | response tok | F1 wall s | F1 input tok "
    "| F1 output tok | same prompts |"
)
print("|---|---|---|---|---|---|---|---|---|")
for x in out:
    print(
        f"| {x['step']} | {x['wall']:.2f} | {x['samples']} | {x['prompt_tokens']} | {x['response_tokens']} | "
        f"{x['f1_wall'] if x['f1_wall'] is not None else 'n/a'} | {x['f1_input_tokens']} | "
        f"{x['f1_output_tokens']} | {x['same_prompts']} |"
    )
st_m = [x for x in out if x["step"] >= first]
n = out[-1]["step"] if out else 0
print(
    f"\nsteps with a wall: {len(out)} (1..{n}); steady window {first}..{n}: {len(st_m)} steps"
)
if st_m:
    f1_same = [
        float(f1[x["step"]]["delta"])
        for x in st_m
        if x["step"] in f1 and f1[x["step"]]["delta"]
    ]
    f1_all = [float(f1[s]["delta"]) for s in f1 if s >= 4 and f1[s]["delta"]]
    # timer median of steps 4-80; equal to the report's 140.613 s (steps 2-79 without 40), see the docstring
    f1_timer = [float(f1[s]["total_s"]) for s in f1 if s >= 4]
    print(
        f"Miles steady median {st.median(x['wall'] for x in st_m):.2f} s "
        f"(mean {st.mean(x['wall'] for x in st_m):.2f}); "
        f"response tokens mean {st.mean(x['response_tokens'] for x in st_m):.0f}"
    )
    print(
        f"F1 median same steps {first}..{n}: {st.median(f1_same):.2f} s (n={len(f1_same)}); "
        f"F1 median steps 4..80: delta {st.median(f1_all):.2f} s (n={len(f1_all)}), "
        f"timer total_s {st.median(f1_timer):.3f} s (n={len(f1_timer)}); "
        f"F1 output tokens mean same steps "
        f"{st.mean(int(f1[x['step']]['output_tokens']) for x in st_m if x['step'] in f1):.0f}"
    )
    print(
        f"all steps same prompts as F1: {all(x['same_prompts'] for x in out)}; "
        f"all steps 128 samples: {all(x['samples'] == 128 for x in out)}"
    )
