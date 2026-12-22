# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Standard-config collapse study, 100-step summary of the two runs per arm (report only; uses cmpc.parse / PA / PB).
Reads kl0/repro/data/collapse/<run>.log (see cmpc.py for the run names); a later segment's step replaces an earlier one's.
Usage: python3 -I summn2.py"""

import importlib.util
import statistics as st
from pathlib import Path

C = Path(__file__).resolve().parent
D = C.parent / "data" / "collapse"
spec = importlib.util.spec_from_file_location("cmpc", C / "cmpc.py")
cmpc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cmpc)


def load(*names):
    d = {"steps": {}, "evals": {}}
    for n in names:  # later segment wins on the same step
        # one-shot open, closed as the expression ends (SIM115)
        x = cmpc.parse(open(D / f"{n}.log", errors="replace").read())  # noqa: SIM115
        d["steps"].update(x["steps"])
        d["evals"].update(x["evals"])
    return d


runs = {
    "s100-1": load("s100-1"),
    "s100-2": load("s100-2"),
    "k100-1": load("k100-1"),
    "k100-2": load("k100-2"),
    "T1": load("T1"),
    "T2": load("T2"),
    "F2+x": load("F2", "F2-cont"),
    "F1+x": load("F1", "F1-cont"),
    "F1cal": load("F1-cal"),
    "T2+x": load("T2", "T2-cont"),
    "F2+y": load("F2", "F2-cont2"),
    "T1+x": load("T1", "T1-cont"),
}


def ser(d, key):
    return {s: v[key] for s, v in d["steps"].items() if key in v}


def ent(d):
    return ser(d, "actor/entropy")


def prox(d):
    return {
        s: cmpc.PA + cmpc.PB * f for s, f in ser(d, "mismatch/frac_abs_gt_0.1").items()
    }


def w(x, lo, hi, f=st.mean):
    v = [x[s] for s in range(lo, hi + 1) if s in x]
    return (f(v), len(v)) if v else (None, 0)


def slope(x, lo, hi):
    pts = [(s, x[s]) for s in range(lo, hi + 1) if s in x]
    if len(pts) < hi - lo + 1:
        return None
    mx = st.mean(a for a, _ in pts)
    my = st.mean(b for _, b in pts)
    return sum((a - mx) * (b - my) for a, b in pts) / sum((a - mx) ** 2 for a, _ in pts)


def d30(x, last=100):
    for s in range(5, last + 1):
        v = [x.get(t) for t in range(s - 4, s + 1)]
        if all(a is not None for a in v) and st.mean(v) < 0.30:
            return s
    return None


def fmt(t, n=4):
    v, k = t if isinstance(t, tuple) else (t, None)
    return (
        "-"
        if v is None
        else (f"{v:.{n}f}" if k in (None, 10, 5) else f"{v:.{n}f}(n={k})")
    )


W = [
    (1, 10),
    (11, 20),
    (21, 30),
    (31, 40),
    (41, 50),
    (51, 60),
    (61, 70),
    (71, 80),
    (81, 90),
    (91, 100),
]
for name, d in runs.items():
    e, p = ent(d), prox(d)
    last = max(d["steps"]) if d["steps"] else 0
    print(f"RUN {name} steps={min(d['steps'], default=0)}..{last} n={len(d['steps'])}")
    print("  ENT  " + " ".join(fmt(w(e, a, b)) for a, b in W))
    print("  PROX " + " ".join(fmt(w(p, a, b)) for a, b in W))
    print("  ACC  " + " ".join(fmt(w(ser(d, "reward/accuracy"), a, b)) for a, b in W))
    print(
        "  K3md "
        + " ".join(fmt(w(ser(d, "mismatch/k3_kl"), a, b, st.median), 4) for a, b in W)
    )
    print(
        "  GN   " + " ".join(fmt(w(ser(d, "actor/grad_norm"), a, b), 5) for a, b in W)
    )
    print(
        "  AUNC "
        + " ".join(
            fmt(w(ser(d, "response_length/accuracy_unclipped"), a, b)) for a, b in W
        )
    )
    sl = lambda x, a, b: "-" if slope(x, a, b) is None else f"{slope(x, a, b):+.4f}"
    print(
        f"  slope ent51-70={sl(e,51,70)} 81-100={sl(e,81,100)} | prox51-70={sl(p,51,70)} 81-100={sl(p,81,100)}"
    )
    print(f"  D30 ent={d30(e)} prox={d30(p)}")
    print(
        "  VAL " + " ".join(f"{s}:{d['evals'][s][0]:.4f}" for s in sorted(d["evals"]))
    )
# calibration (F1cal: two steps resumed with the entropy pass on): formula bias = mean over cal steps of measured - proxy(cal); config diff = proxy71(cal) - proxy71(cont)
cal, cont = runs["F1cal"], runs["F1+x"]
ce, cp, xp = ent(cal), prox(cal), prox(cont)
bias = [ce[s] - cp[s] for s in sorted(ce) if s in cp]
print(
    "CAL steps",
    sorted(ce),
    "measured-proxy(cal) per step",
    " ".join(f"{b:+.4f}" for b in bias),
    f"mean={st.mean(bias):+.4f} sd={st.stdev(bias):.4f}",
)
print(f"CAL config diff proxy71(cal)-proxy71(cont)={cp[71]-xp[71]:+.4f} (single pair)")
P = w(prox(cont), 61, 70)[0]
print(
    f"CAL F1 P_proxy61-70={P:.4f} -> bias-corrected {P+st.mean(bias):.4f}; ref: measured71-P_proxy61-70={ce[71]-P:+.4f}"
)
for a, b in W[6:]:
    v = w(prox(cont), a, b)[0]
    print(f"CAL F1 prox{a}-{b}={v:.4f} corrected={v+st.mean(bias):.4f}")
# s100 proxy-vs-measured per window (proxy fit quality reference)
for name in ("s100-1", "s100-2", "k100-1", "k100-2"):
    e, p = ent(runs[name]), prox(runs[name])
    print(
        f"FIT {name} measured-proxy per 10 steps "
        + " ".join(f"{(w(e,a,b)[0]-w(p,a,b)[0]):+.3f}" for a, b in W)
    )
