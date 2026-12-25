# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""F arm (PPO ratio pinned to 1): how much later F2 reaches the collapse than F1, by three onset readings on the same
data (report only; new, reads only kl0/repro/data/collapse through cmpc.parse / PA / PB):
  proxy  first step whose trailing-5 mean of the entropy proxy (cmpc.PA + cmpc.PB * mismatch/frac_abs_gt_0.1) is < 0.30
         (F logs no entropy; = summn2.py's D30 prox);
  k3     first step whose trailing-5 median of mismatch/k3_kl is >= 0.1;
  gn     first step whose trailing-5 mean of actor/grad_norm is >= 0.007.
The F2 - F1 differences of the three give the report's "another 4-6 steps later" (inferred: F1 and F2 are single runs).
Usage: python3 -I f_delay.py"""

import importlib.util
import statistics as st
from pathlib import Path

C = Path(__file__).resolve().parent
D = C.parent / "data" / "collapse"
spec = importlib.util.spec_from_file_location("cmpc", C / "cmpc.py")
cmpc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cmpc)


def load(*names):
    d = {}
    for n in names:  # a later segment's step replaces an earlier one's
        # one-shot open, closed as the expression ends (SIM115)
        d.update(
            cmpc.parse(open(D / f"{n}.log", errors="replace").read())[  # noqa: SIM115
                "steps"
            ]
        )
    return d


def onset(d, key, agg, test, f=lambda v: v):
    for s in range(5, 101):
        v = [d.get(t, {}).get(key) for t in range(s - 4, s + 1)]
        if all(a is not None for a in v) and test(agg([f(a) for a in v])):
            return s
    return None


RUNS = {
    "s100-1": ("s100-1",),
    "s100-2": ("s100-2",),
    "F1+x": ("F1", "F1-cont"),
    "F2+y": ("F2", "F2-cont2"),
}
res = {}
for name, logs in RUNS.items():
    d = load(*logs)
    res[name] = {
        "proxy": onset(
            d,
            "mismatch/frac_abs_gt_0.1",
            st.mean,
            lambda m: m < 0.30,
            lambda f: cmpc.PA + cmpc.PB * f,
        ),
        "k3": onset(d, "mismatch/k3_kl", st.median, lambda m: m >= 0.1),
        "gn": onset(d, "actor/grad_norm", st.mean, lambda m: m >= 0.007),
    }
    print(f"ONSET {name} " + " ".join(f"{k}={v}" for k, v in res[name].items()))
diff = {k: res["F2+y"][k] - res["F1+x"][k] for k in ("proxy", "k3", "gn")}
print(
    "F2 - F1 "
    + " ".join(f"{k}={v:+d}" for k, v in diff.items())
    + f" -> {min(diff.values())}-{max(diff.values())} steps later"
)
