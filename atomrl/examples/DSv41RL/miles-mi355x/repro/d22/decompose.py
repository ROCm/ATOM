# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Accuracy split into untruncated share, untruncated accuracy and credit on truncated replies (R3 vs R1 / R2).

R3 (Miles) from the per-response rows events; R1 / R2 (AtomRL) from the trainer callback lines (clip ratio,
accuracy of unclipped replies, accuracy). Also checks that extract_r3.py's two adapter files agree with its csv.

Usage: python3 -I decompose.py R3_EVENTS_JSONL R3_STEPS_CSV R3_OUT_DIR R1_LOG R2_LOG
  R3_OUT_DIR = the directory extract_r3.py wrote (r3_as_atomrl.log, r3_as_miles_readings.json).

Same computation as the original review script (sha256 0f7541f0...); the input paths are arguments and the
optional train.log line count at the end is dropped (the Miles train.log is not in this kit).
"""

import csv
import json
import re
import sys
from pathlib import Path

E, OUT, OD, R1, R2 = sys.argv[1:6]
# R3 pooled from raw rows
ev = {}
for x in Path(E).read_text().splitlines():
    if '"stage":"rows"' in x:
        e = json.loads(x)
        ev[e["step"]] = e["samples"]


def side_r3():
    per = []
    for k in range(81):
        s = ev[k]
        nu = sum(v["response"] < 2048 for v in s)
        cu = sum(v["raw"] for v in s if v["response"] < 2048)
        ct = sum(v["raw"] for v in s if v["response"] >= 2048)
        per.append((nu, cu, 128 - nu, ct))
    return per


def side_atom(p):
    A = {}
    for ln in Path(p).read_text(errors="replace").splitlines():
        if "trainer.callbacks: step=" not in ln:
            continue
        kv = dict(re.findall(r"(\S+?)=([-\d.eE]+)(?=\s|$)", ln))
        A[int(kv["step"])] = {k: float(v) for k, v in kv.items() if k != "step"}
    per = []
    maxfrac = 0
    for s in range(1, 82):
        a = A[s]
        nt = a["response_length/clip_ratio"] * 128
        nu = 128 - nt
        cu = a["response_length/accuracy_unclipped"] * nu
        c = a["reward/accuracy"] * 128
        ct = c - cu
        for v in (nt, cu, c, ct):
            maxfrac = max(maxfrac, abs(v - round(v)))
        per.append((round(nu), round(cu), round(nt), round(ct)))
    print(
        p.split("/")[-1],
        "max deviation from integer counts",
        round(maxfrac, 4),
        " neg ct steps",
        sum(1 for q in per if q[3] < 0),
    )
    return per


S = {"R3": side_r3(), "R1": side_atom(R1), "R2": side_atom(R2)}
agg = {}
for n, per in S.items():
    nu = sum(q[0] for q in per)
    cu = sum(q[1] for q in per)
    nt = sum(q[2] for q in per)
    ct = sum(q[3] for q in per)
    N = nu + nt
    s = nu / N
    u = cu / nu
    t = ct / nt
    acc = (cu + ct) / N
    agg[n] = (s, u, t, acc)
    print(
        f"{n}: N={N} untrunc share s={s:.4f} acc_untrunc u={u:.4f} ({cu}/{nu}) "
        f"credit_trunc t={t:.4f} ({ct}/{nt}) acc={acc:.4f}"
    )
    # early/late
    for lo, hi in ((0, 5), (76, 81)):
        q = per[lo:hi]
        print(
            f"   steps {lo + 1}-{hi}: s={sum(a[0] for a in q) / (128 * (hi - lo)):.3f} "
            f"u={sum(a[1] for a in q) / sum(a[0] for a in q):.3f} "
            f"t={sum(a[3] for a in q) / max(1, sum(a[2] for a in q)):.3f}"
        )
for a in ("R1", "R2"):
    s1, u1, t1, _ = agg[a]
    s0, u0, t0, _ = agg["R3"]
    ds = s1 - s0
    sm = (s1 + s0) / 2
    um = (u1 + u0) / 2
    tm = (t1 + t0) / 2
    c_s = ds * (um - tm)
    c_u = sm * (u1 - u0)
    c_t = (1 - sm) * (t1 - t0)
    print(
        f'{a}-R3: dacc={agg[a][3] - agg["R3"][3]:+.4f} = share term {c_s:+.4f} '
        f"+ untrunc-acc term {c_u:+.4f} + trunc-credit term {c_t:+.4f}"
    )
# check adapter files vs csv
rows = {int(r["step"]): r for r in csv.DictReader(Path(OUT).read_text().splitlines())}
log = [
    line
    for line in Path(OD, "r3_as_atomrl.log").read_text().splitlines()
    if "step=" in line
]
for line in log:
    kv = dict(re.findall(r"(\S+?)=([-\d.eE]+)(?=\s|$)", line))
    k = int(kv["step"])
    assert abs(float(kv["reward/accuracy"]) - float(rows[k]["raw_reward"])) < 1e-9
mr = json.loads(Path(OD, "r3_as_miles_readings.json").read_text())
assert len(mr["steps"]) == 81
assert all(
    abs(x["snapped"] - float(rows[x["k"] + 1]["raw_reward"])) < 1e-12
    and not x["censored"]
    for x in mr["steps"]
)
print(
    "adapters consistent with csv:",
    len(log),
    "log lines,",
    len(mr["steps"]),
    "readings",
)
