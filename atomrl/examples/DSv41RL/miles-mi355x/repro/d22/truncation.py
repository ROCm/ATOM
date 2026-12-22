# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Report-only: truncation vs accuracy, R3 (Miles on MI355X) vs R1 / R2 (AtomRL); same 81 steps, same problem order.

Usage: python3 -I truncation.py R3_STEPS_CSV R1_LOG R2_LOG
  R3_STEPS_CSV = r3_steps.csv written by extract_r3.py; R1_LOG / R2_LOG = AtomRL trainer logs (callback lines).

Same computation as the original read-out script (sha256 of the original in REPRODUCE.md); only the input paths
are arguments and the code is black-formatted.
"""

import csv
import re
import statistics as st
import sys
from pathlib import Path

r3 = {
    int(r["step"]): r
    for r in csv.DictReader(Path(sys.argv[1]).read_text().splitlines())
}


def atom(p):
    out = {}
    for ln in Path(p).read_text(errors="replace").splitlines():
        if "trainer.callbacks: step=" not in ln:
            continue
        kv = dict(re.findall(r"(\S+?)=([-\d.eE]+)(?=\s|$)", ln))
        out[int(kv["step"])] = {k: float(v) for k, v in kv.items() if k != "step"}
    return out


A = {"R1": atom(sys.argv[2]), "R2": atom(sys.argv[3])}
S = range(1, 82)


def pear(x, y):
    mx, my = st.mean(x), st.mean(y)
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    return num / (sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y)) ** 0.5


acc3 = [float(r3[s]["raw_reward"]) for s in S]
clip3 = [float(r3[s]["clip_ratio"]) for s in S]
len3 = [float(r3[s]["response_mean"]) for s in S]
# Truncated responses are NOT scored 0 (both sides credit ~18-20% of them: the math scorer takes the last
# \boxed{}), so R3's untruncated accuracy cannot be derived from n_correct and clip; it needs the per-response
# rows (decompose.py). The regression below is attenuated by per-step sampling noise in clip (report only; its
# intercept is not a residual effect).


def w(x, lo, hi):
    return st.mean(x[lo - 1 : hi])


print(
    f"R3 acc mean {st.mean(acc3):.4f} first5 {w(acc3, 1, 5):.4f} last5 {w(acc3, 77, 81):.4f}; "
    f"clip mean {st.mean(clip3):.4f} first5 {w(clip3, 1, 5):.4f} last5 {w(clip3, 77, 81):.4f}; "
    f"len mean {st.mean(len3):.0f}; pearson(acc,1-clip) {pear(acc3, [1 - c for c in clip3]):.3f}"
)
for name, a in A.items():
    acc = [a[s]["reward/accuracy"] for s in S]
    clip = [a[s]["response_length/clip_ratio"] for s in S]
    ln = [a[s]["response_length/mean"] for s in S]
    unc = [a[s]["response_length/accuracy_unclipped"] for s in S]
    dacc = [x - y for x, y in zip(acc, acc3)]
    dunc = [x - y for x, y in zip([1 - c for c in clip], [1 - c for c in clip3])]
    print(
        f"{name} acc mean {st.mean(acc):.4f} first5 {w(acc, 1, 5):.4f} last5 {w(acc, 77, 81):.4f}; "
        f"clip mean {st.mean(clip):.4f} first5 {w(clip, 1, 5):.4f} last5 {w(clip, 77, 81):.4f}; "
        f"len mean {st.mean(ln):.0f}; acc_unclipped mean {st.mean(unc):.4f} last5 {w(unc, 77, 81):.4f}; "
        f"pearson(acc,1-clip) {pear(acc, [1 - c for c in clip]):.3f}"
    )
    # does the accuracy gap follow the truncation gap step by step?
    b = sum(
        (x - st.mean(dunc)) * (y - st.mean(dacc)) for x, y in zip(dunc, dacc)
    ) / sum((x - st.mean(dunc)) ** 2 for x in dunc)
    print(
        f"   {name}-R3: mean d_acc {st.mean(dacc):+.4f}, mean d_(1-clip) {st.mean(dunc):+.4f}, "
        f"pearson(d_acc, d_(1-clip)) {pear(dacc, dunc):.3f}, slope {b:.3f}, "
        f"intercept at d_(1-clip)=0 {st.mean(dacc) - b * st.mean(dunc):+.4f}"
    )
