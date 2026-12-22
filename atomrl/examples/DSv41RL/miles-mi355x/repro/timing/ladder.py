# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Miles-side numbers of the report's ladder (section 2), the phase table (section 4) and the ratios.

Same definitions as compare.py (level 1-3 metric: mean of steps 2 and 3 of each run's steps.json 'pairhwq'
block) and l4_steady.py (level 4: median over steps 4-24 of the walls between the driver's 'ready' events).
The 'pair' block that every steps.json carries is the per-step record of the first port run (before the
hardware-queue fix), copied in by the node-side writer as the reference.

Usage: python3 -I ladder.py [DATA_DIR]   (default ../data)
"""

import csv
import json
import statistics as st
import sys
from pathlib import Path

D = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else Path(__file__).resolve().parent.parent / "data"
)
LEVELS = {  # level -> arms (two runs each)
    "L1": ["l1r128a", "l1r128b"],
    "L2": ["dprimemf128a", "dprimemf128b"],
    "L3": ["tunewb4a", "tunewb4b"],
    "L3 control (1 GiB buckets)": ["tunebase1", "tunebase2"],
}
# HWQ-fix configuration, in run order; gend1 is a plain repeat of it (same overlay as pairdev)
D_RUNS = ["pairdev"] + [f"pairdevr{i}" for i in range(1, 9)] + ["gend1"]


def steps_json(arm):
    out = []
    for f in sorted((D / "runs" / arm).glob("m*/steps.json")):
        if (f.parent / "closed").exists():
            out.append((f.parent.name, json.loads(f.read_text())))
    return out


def metric(arm):
    """Per closed run: the steps 2-3 mean of each segment (compare.py's metric)."""
    res = []
    for name, d in steps_json(arm):
        s = {x["step"]: x for x in d["pairhwq"]["steps"]}
        if not all(k in s and s[k]["closed"] for k in (2, 3)):
            continue
        seg = {}
        for k in (
            "seconds",
            "generation",
            "old_median",
            "fb_median",
            "adam_median",
            "other",
            "weight_sync",
        ):
            seg[k] = (s[2][k] + s[3][k]) / 2
        rest = [
            s[i]["train"] - s[i]["old_median"] - s[i]["fb_median"] - s[i]["adam_median"]
            for i in (2, 3)
        ]
        seg["rest"] = sum(rest) / 2
        seg["response_tokens"] = (s[2]["response_tokens"] + s[3]["response_tokens"]) / 2
        res.append((f"{arm}:{name}", seg))
    return res


def l4(arm):
    (run,) = sorted((D / "l4" / arm).glob("m*"))
    ev = [
        json.loads(x)
        for fn in sorted(run.glob("receipts/*/events-*.jsonl"))
        for x in fn.read_text().splitlines()
    ]
    ready = {e["step"]: e["mono"] for e in ev if e["stage"] == "ready"}
    rows = {e["step"]: e for e in ev if e["stage"] == "rows"}
    wall = {
        k: round((ready[k] - ready[k - 1]) * 1e-9, 3) for k in ready if k - 1 in ready
    }
    w = range(4, max(wall) + 1)
    resp = st.mean(sum(x["response"] for x in rows[k - 1]["samples"]) for k in w)
    resp23 = st.mean(sum(x["response"] for x in rows[k - 1]["samples"]) for k in (2, 3))
    return st.median(wall[k] for k in w), resp, resp23


f1 = {int(r["step"]): r for r in csv.DictReader((D / "f1" / "steps.csv").open())}
F1_23 = (float(f1[2]["delta"]) + float(f1[3]["delta"])) / 2
F1_4_24 = st.median(float(f1[k]["delta"]) for k in range(4, 25))
F1_OUT_4_24 = st.mean(int(f1[k]["output_tokens"]) for k in range(4, 25))
F1_SEG = {
    "adam_median": (float(f1[2]["opt_s"]) + float(f1[3]["opt_s"])) / 2,
    "generation": (float(f1[2]["gen_s"]) + float(f1[3]["gen_s"])) / 2,
    "fb_median": sum(float(f1[k]["update_s"]) - float(f1[k]["opt_s"]) for k in (2, 3))
    / 2,
    "weight_sync": (float(f1[2]["sync_s"]) + float(f1[3]["sync_s"])) / 2,
    "old_median": (float(f1[2]["old_s"]) + float(f1[3]["old_s"])) / 2,
}
F1_SEG["other"] = F1_23 - sum(
    F1_SEG.values()
)  # the switch: wall minus the sum of the timed phases
F1_SEG["rest"] = 0.0

print("## First port run (before the hardware-queue fix)")
pair = steps_json("dprime1")[0][1]["pair"]
p = {x["step"]: x["seconds"] for x in pair["steps"]}
print(
    f"steps 2 / 3: {p[2]:.1f} / {p[3]:.1f} s; mean {pair['steady_2_on']['seconds_mean']:.1f} s"
)
assert all(
    d["pair"] == pair
    for a in D_RUNS + [a for arms in LEVELS.values() for a in arms]
    for _, d in steps_json(a)
)

print(
    "\n## Hardware-queue fix (training GPU_MAX_HW_QUEUES=2 + weights read onto the own device), same config"
)
dv = []
for a in D_RUNS:
    for name, d in steps_json(a):
        sd = d["pairhwq"]["steady_2_on"]
        if sd.get("count") == 2:
            dv.append((f"{a}:{name}", sd["seconds_mean"]))
for n, v in dv:
    print(f"  {n} {v:.1f}")
first5 = [v for _, v in dv[:5]]
alld = [v for _, v in dv]
print(
    f"first five runs: mean {st.mean(first5):.1f} s, range {min(first5):.1f}-{max(first5):.1f}"
)
print(
    f"all runs with steps 2-3 closed (n={len(alld)}): mean {st.mean(alld):.1f} s, "
    f"range {min(alld):.1f}-{max(alld):.1f}"
)
kfd = json.loads((D / "kfd" / "kfd_max_compute_queues.json").read_text())["runs"]
for cfg, arms in (
    ("H (training HWQ=2 only, weights through GPU 0)", ("pairhwq",)),
    ("D (HWQ=2 + own-device weights)", ("pairdev", "gend1")),
):
    sel = [
        e
        for r, e in kfd.items()
        if r.split("/")[0].rstrip("0123456789").rstrip("r") in arms
    ]
    g0 = sorted({v["gpu0"] for e in sel for v in e.values()})
    other = sorted({q for e in sel for v in e.values() for q in v["other_gpus"]})
    print(f"max compute queues, {cfg}, {len(sel)} runs: GPU0 {g0}, other GPUs {other}")
print("the first port run (1485 s) has no queue samples")

print(f"\n## Levels 1-3 (mean of steps 2-3) against AtomRL steps 2-3 = {F1_23:.1f} s")
lv = {}
for lvl, arms in LEVELS.items():
    rs = [r for a in arms for r in metric(a)]
    lv[lvl] = {k: st.mean(r[1][k] for r in rs) for k in rs[0][1]}
    runs = " / ".join(f"{r[1]['seconds']:.1f}" for r in rs)
    adam = " / ".join(f"{r[1]['adam_median']:.1f}" for r in rs)
    print(
        f"{lvl}: {lv[lvl]['seconds']:.2f} s (runs {runs}; optimizer {adam}); AtomRL ahead {lv[lvl]['seconds'] / F1_23:.2f}x"
    )
print(
    f"level 1 gaps: optimizer +{lv['L1']['adam_median'] - F1_SEG['adam_median']:.1f} s, generation +{lv['L1']['generation'] - F1_SEG['generation']:.1f} s"
)
sync_l3 = [r[1]["weight_sync"] for a in LEVELS["L3"] for r in metric(a)]
sync_c = [
    r[1]["weight_sync"] for a in LEVELS["L3 control (1 GiB buckets)"] for r in metric(a)
]
cross = [a - b for a in sync_l3 for b in sync_c]
print(
    f"level 3 bucket change 1 -> 4 GiB, sync: {st.mean(sync_l3) - st.mean(sync_c):+.2f} s "
    f"(run-by-run differences {max(cross):+.2f} to {min(cross):+.2f} s)"
)
old2 = {
    a: [d for _, d in steps_json(a)]
    for a in ("dprime1", "dprime2", "dprime3", "dprime4")
}
o2 = [
    {x["step"]: x for x in d["pairhwq"]["steps"]}[2]["old_median"]
    for v in old2.values()
    for d in v
]
print(
    f"old-policy forward at step 2 without the Engram lock (dprime1-4): {min(o2):.1f}-{max(o2):.1f} s; level 3: {lv['L3']['old_median']:.1f} s"
)

print(
    f"\n## Level 4 (median of steps 4-24) against AtomRL steps 4-24 = {F1_4_24:.2f} s"
)
l4v = {a: l4(a) for a in ("l4wb4a", "l4wb4b")}
for a, (m, r, _) in l4v.items():
    print(
        f"{a}: {m:.2f} s, AtomRL ahead {m / F1_4_24:.2f}x; reply tokens mean {r:.0f} ({r / F1_OUT_4_24 - 1:+.1%} vs AtomRL {F1_OUT_4_24:.0f})"
    )
l4m = st.mean(v[0] for v in l4v.values())
(ma, ra, r23a), (mb, rb, r23b) = l4v.values()
print(
    f"mean {l4m:.2f} s; AtomRL ahead {l4m / F1_4_24:.2f}x; the two runs differ by {max(ma, mb) / min(ma, mb) - 1:.1%}"
)
f1_out_23 = (int(f1[2]["output_tokens"]) + int(f1[3]["output_tokens"])) / 2
print(
    f"reply tokens, steps 4-24 against steps 2-3 of the same runs: Miles {ra / r23a - 1:+.1%} / {rb / r23b - 1:+.1%}, "
    f"AtomRL {F1_OUT_4_24 / f1_out_23 - 1:+.1%}; Miles steps 4-24 against level 3 steps 2-3: "
    f"{st.mean([ra, rb]) / lv['L3']['response_tokens'] - 1:+.1%}"
)
print(f"level 4 step gap: {l4m - F1_4_24:.1f} s")

print("\n## Weight sync volume at level 4 (Miles' default EP-gather weight iterator)")
for a in ("l4wb4a", "l4wb4b"):
    (run,) = sorted((D / "l4" / a).glob("m*"))
    bk = [
        json.loads(x)
        for fn in sorted(run.glob("receipts/*/events-*.jsonl"))
        for x in fn.read_text().splitlines()
    ]
    bk = [e for e in bk if e["stage"] == "buckets"]
    vol = {}
    for e in bk:
        vol.setdefault(e["version"], []).append(e)
    tb = {sum(e["logical_bytes"] for e in v) / 1e12 for v in vol.values()}
    per_rank = {e["sent"] for e in bk}
    ranks = {len(v) for v in vol.values()}
    print(
        f"{a}: {len(vol)} syncs, {sorted(ranks)} ranks each, {sorted(round(x, 3) for x in tb)} TB logical bytes per sync, "
        f"{sorted(per_rank)} buckets per rank"
    )

print("\n## Weight sync volume per level (receipts of every cited run)")
sv = json.loads((D / "sync" / "sync_volume.json").read_text())["runs"]
GROUPS = [
    ("first port run", ("prefix",)),
    ("HWQ fix", tuple(D_RUNS)),
    ("level-1 base (dprime1-4)", ("dprime1", "dprime2", "dprime3", "dprime4")),
    ("L1", tuple(LEVELS["L1"])),
    ("L2", tuple(LEVELS["L2"])),
    ("L3 control (1 GiB)", tuple(LEVELS["L3 control (1 GiB buckets)"])),
    ("L3", tuple(LEVELS["L3"])),
    ("L4", ("l4wb4a", "l4wb4b")),
    ("D22 Miles run", ("d22_r3",)),
]
for name, arms in GROUPS:
    pubs = [p for r, v in sv.items() if r.split("/")[0] in arms for p in v]
    runs = sum(1 for r in sv if r.split("/")[0] in arms)
    tb = sorted({round(p["logical_bytes"] / 1e12, 3) for p in pubs})
    bk = sorted({p["buckets_per_rank"] for p in pubs})
    print(
        f"{name}: {runs} runs, {len(pubs)} syncs (at most the first 4 a run), {tb} TB per sync, {bk} buckets per rank"
    )

print("\n## Overall")
print(
    f"first port run / level 3: {pair['steady_2_on']['seconds_mean'] / lv['L3']['seconds']:.2f}x"
)

print("\n## Phase table, level 3 against AtomRL (steps 2-3 means)")
print(
    "| phase | Miles | AtomRL | gap |  (the report rounds each value to 0.1 s, half up, and subtracts the rounded values)"
)
for name, k in (
    ("optimizer", "adam_median"),
    ("generation", "generation"),
    ("switch", "other"),
    ("forward-backward", "fb_median"),
    ("training rest", "rest"),
    ("weight sync", "weight_sync"),
    ("old-policy forward", "old_median"),
):
    print(
        f"| {name} | {lv['L3'][k]:.2f} | {F1_SEG[k]:.2f} | {lv['L3'][k] - F1_SEG[k]:+.2f} |"
    )
print(
    f"| step | {lv['L3']['seconds']:.2f} | {F1_23:.2f} | {lv['L3']['seconds'] - F1_23:+.2f} |"
)
