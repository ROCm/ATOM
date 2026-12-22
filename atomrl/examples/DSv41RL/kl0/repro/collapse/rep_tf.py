# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""T+F arm of the collapse study (s100 + token-level IS, cap 2, + PPO ratio pinned to 1; three uninterrupted runs to step 100):
the judge, pre-registered before any T+F run and unchanged in logic. In this repository the runs are
kl0/repro/data/collapse/TF1.log, TF2.log (the two runs the answer is read from) and TF3.log (a third, report-only run,
see rep_tf3.py); the reference runs are the data/collapse logs named in selftest(). READ-TF, READ-T100, READ-N2 and
PLAN below are the pre-registered reading notes (not in this repository); their rules are the code. The run itself needs
headlogits_detach.patch (DeepSeek-V4.1's head does not expand logits; force_on_policy_ratio takes its entropy from a
detached HeadLogits). Original header follows.

  python3 -I rep_tf.py report <log> <variant p1|p2> <TF1|TF2>      one run: GATE / VALID / windows / CLASS / secondary lines
  python3 -I rep_tf.py judge <TF1 log> <TF2 log> <variant>          both runs: per-run CLASS, MERGE, ANSWER
  python3 -I rep_tf.py selftest                                     reproduces the T / F / k100 / s100 classes from the real data

Reading (READ-TF.md §2-§4): measured entropy (`actor/entropy`, else `entropy`; both variants log it), E = mean of steps
91-100, S = least-squares slope of steps 81-100, the thresholds of READ-T100 §2 / PLAN §5:
  E >= 0.33 and S > -0.0025 -> NO_COLLAPSE_100; E >= 0.33 and S <= -0.0025 -> DELAYED_100; 0.26 < E < 0.33 -> PARTIAL_100;
  E <= 0.26 -> COLLAPSE_100. Flags (READ-T100 §2's RISING split, review 中2): RISING_S = S >= +0.0025 (a real rise);
  HIGH = E > 0.45 and S < +0.0025 (flat but above the k100 band). NO_COLLAPSE_100 with neither = STABLE (k100's own 91-100:
  E 0.378 / 0.363, S -0.0010 / -0.0001). E and S are compared rounded to 6 decimals. Fewer than 10 of steps 91-100, or any of
  steps 81-100 missing (S needs all 20) -> INCOMPLETE (numbers only).
Gates (all must hold for VALID): G1 steps 1..100; G2 evals at 0, 10 .. 100 with n=1024; G3 lr 3e-5; G4 prompt statistics
equal s100-1's every step; G5tf IS active (0 < rollout_is_mean <= 2) and ratio 1 (actor/ppo_kl == 0 and pg_clipfrac == 0)
and a finite entropy, every step; G6 mismatch metrics every step; G7 last segment exit=0.
Secondary (report only): validation 0..100 vs k100 / s100 means (2se = 0.026), reward/accuracy 91-100, grad_norm windows, k3
median (P2's rollout-side caliber differs: unreported positions filled with the update's own log-prob), D30.
"""

import importlib.util
import math
import statistics as st
import sys
from pathlib import Path

TF = Path(__file__).resolve().parent
D = TF.parent / "data" / "collapse"
spec = importlib.util.spec_from_file_location("cmpc", TF / "cmpc.py")
cmpc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cmpc)
HI, LO, SLOPE_D, RISE_S, RISE_E = 0.33, 0.26, -0.0025, 0.0025, 0.45
LR = 3e-05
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
VAL_K = {80: 0.799, 90: 0.799, 100: 0.812}  # k100a/b means (READ-T100 §3)
VAL_S = {80: 0.750, 90: 0.746, 100: 0.711}  # s100 means
SE2 = 0.026


def load(*paths):
    d = {"steps": {}, "evals": {}, "segs": [], "tb": 0}
    for p in paths:
        # one-shot open, closed as the expression ends (SIM115)
        x = cmpc.parse(open(p, errors="replace").read())  # noqa: SIM115
        d["steps"].update(x["steps"])
        d["evals"].update(x["evals"])
        d["segs"] += x["segs"]
        d["tb"] += x["tb"]
    return d


def ent_of(kv):
    for k in ("actor/entropy", "entropy"):
        if k in kv:
            return kv[k]
    return None


def ser(d, key):
    return {s: v[key] for s, v in d["steps"].items() if key in v}


def ent(d, proxy=False):
    if proxy:
        return {
            s: cmpc.PA + cmpc.PB * f
            for s, f in ser(d, "mismatch/frac_abs_gt_0.1").items()
        }
    return {
        s: e
        for s, e in ((s, ent_of(kv)) for s, kv in d["steps"].items())
        if e is not None and math.isfinite(e)
    }


def wmean(x, lo, hi, f=st.mean):
    v = [x[s] for s in range(lo, hi + 1) if s in x]
    return (f(v) if v else None), len(v)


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


def classify(e):
    """(class, flags, E, S) from a step -> entropy dict (READ-TF §2)."""
    E, n = wmean(e, 91, 100)
    S = slope(e, 81, 100)
    if n < 10 or S is None:
        return "INCOMPLETE", [], E, S
    E, S = round(E, 6), round(
        S, 6
    )  # compared at 6 decimals (READ-TF §2), so exact boundary values are not float noise
    if E >= HI:
        cls = "NO_COLLAPSE_100" if S > SLOPE_D else "DELAYED_100"
    elif E > LO:
        cls = "PARTIAL_100"
    else:
        cls = "COLLAPSE_100"
    flags = []
    if S >= RISE_S:
        flags.append("RISING_S")
    elif E > RISE_E:
        flags.append("HIGH")
    if cls == "NO_COLLAPSE_100" and not flags:
        flags.append("STABLE")
    return cls, flags, E, S


def classify_f_proxy(d):
    """READ-N2 §1 F rule (proxy entropy + k3), used only by the selftest to reproduce RESULT-final's F classes."""
    p = ent(d, proxy=True)
    E, n = wmean(p, 91, 100)
    S = slope(p, 81, 100)
    k3, _ = wmean(ser(d, "mismatch/k3_kl"), 91, 100, st.median)
    if n < 10:
        return "INCOMPLETE", E, S, k3
    if E <= LO and k3 >= 0.1:
        return "COLLAPSE_100", E, S, k3
    if E >= HI and S > SLOPE_D and k3 < 0.05:
        return "NO_COLLAPSE_100", E, S, k3
    return "PARTIAL_100", E, S, k3


def s100_prompts():
    d = load(D / "s100-1.log")
    return {
        s: tuple(kv.get(f"prompt_length/{k}") for k in ("mean", "max", "min"))
        for s, kv in d["steps"].items()
    }


def gates(d, ref=None):
    ref = s100_prompts() if ref is None else ref
    bad, stp = [], d["steps"]
    if sorted(stp) != list(range(1, 101)):
        ks = sorted(stp)
        bad.append(f"G1 steps {ks[:1]}..{ks[-1:]} n={len(ks)} != 1..100")
    ev = [g for g in range(0, 101, 10) if d["evals"].get(g, (0, 0))[1] != 1024]
    if ev:
        bad.append(f"G2 evaluations missing / n != 1024 at {ev}")
    x = [s for s, kv in stp.items() if abs(kv.get("actor/lr", -1) - LR) > 1e-12]
    if x:
        bad.append(f"G3 lr != 3e-5 at {sorted(x)[:5]}")
    x = [
        s
        for s, kv in stp.items()
        if s in ref
        and tuple(kv.get(f"prompt_length/{k}") for k in ("mean", "max", "min"))
        != ref[s]
    ]
    if x:
        bad.append(f"G4 prompt set differs from s100 at {sorted(x)[:5]}")
    x = [
        s
        for s, kv in stp.items()
        if not (0 < kv.get("rollout_corr/rollout_is_mean", -1) <= 2.0)
    ]
    if x:
        bad.append(f"G5tf rollout_is_mean missing / outside (0, 2] at {sorted(x)[:5]}")
    x = [
        s
        for s, kv in stp.items()
        if any(kv.get(k, 0) != 0 for k in ("actor/ppo_kl", "ppo_kl", "pg_clipfrac"))
        or "pg_clipfrac" not in kv
    ]
    if x:
        bad.append(f"G5tf ratio not 1 (ppo_kl / pg_clipfrac != 0) at {sorted(x)[:5]}")
    x = [
        s
        for s, kv in stp.items()
        if ent_of(kv) is None or not math.isfinite(ent_of(kv))
    ]
    if x:
        bad.append(f"G5tf no finite entropy at {sorted(x)[:5]}")
    x = [
        s
        for s, kv in stp.items()
        if "mismatch/k3_kl" not in kv or kv.get("mismatch/frac_abs_gt_0.1", 0) <= 0
    ]
    if x:
        bad.append(f"G6 mismatch metrics missing at {sorted(x)[:5]}")
    last = d["segs"][-1]["exit"] if d["segs"] else "exit=none"
    if last != "exit=0":
        bad.append(f"G7 last segment {last}")
    return bad


def fmt(v, n=4):
    return "-" if v is None else f"{v:.{n}f}"


def report(name, d, out=print, ref=None, proxy=False):
    g = gates(d, ref)
    out(f"GATE {name} " + ("ok" if not g else "; ".join(g)))
    out(
        f"VALID {name} {'VALID' if not g else 'INVALID'} tracebacks/errors={d['tb']} segments={[s['name'] + ':' + s['exit'] for s in d['segs']]}"
    )
    e = ent(d, proxy)
    out(f"ENT {name} " + " ".join(f"{a}-{b}:{fmt(wmean(e, a, b)[0])}" for a, b in W))
    cls, flags, E, S = classify(e)
    out(
        f"SLOPE {name} 51-70={fmt(slope(e, 51, 70), 4)} 81-100={fmt(S, 4)} D30={d30(e)}"
    )
    out(
        f"CLASS {name} {cls}{''.join(' ' + f for f in flags)} E91-100={fmt(E)} S81-100={'-' if S is None else f'{S:+.4f}'}"
        f"{'' if not g else ' (INVALID run: class reported, not read)'}"
    )
    acc = ser(d, "reward/accuracy")
    gn = ser(d, "actor/grad_norm")
    k3 = ser(d, "mismatch/k3_kl")
    ris = ser(d, "rollout_corr/rollout_is_mean")
    out(
        f"ACC {name} "
        + " ".join(f"{a}-{b}:{fmt(wmean(acc, a, b)[0])}" for a, b in W)
        + " (k100 91-100 0.744, s100 0.682)"
    )
    out(
        f"GN {name} 61-70={fmt(wmean(gn, 61, 70)[0], 5)} 91-100={fmt(wmean(gn, 91, 100)[0], 5)} (k100 91-100 0.0041 / 0.0033; s100 0.0266 / 0.0270)"
    )
    out(
        f"K3MED {name} "
        + " ".join(f"{a}-{b}:{fmt(wmean(k3, a, b, st.median)[0])}" for a, b in W[6:])
        + " (caliber: report only)"
    )
    out(
        f"IS {name} mean={fmt(wmean(ris, 1, 100)[0])} min={fmt(min(ris.values(), default=None))} max={fmt(max(ris.values(), default=None))}"
    )
    v = d["evals"]
    vt = []
    for s in (80, 90, 100):
        if s in v:
            a = v[s][0]
            vk = (
                "low" if a < VAL_K[s] - SE2 else ("high" if a > VAL_K[s] + SE2 else "~")
            )
            vs = (
                "low" if a < VAL_S[s] - SE2 else ("high" if a > VAL_S[s] + SE2 else "~")
            )
            vt.append(f"{s}:{a:.4f}(vs k100 {vk}, vs s100 {vs})")
    out(
        f"VAL {name} "
        + " ".join(f"{s}:{v[s][0]:.4f}" for s in sorted(v))
        + " | "
        + " ".join(vt)
    )
    return cls, flags, E, S, (not g)


def merge(c1, c2):
    """READ-TF §3: two runs of the arm -> merged class and the answer to the question."""
    (a, fa), (b, fb) = c1, c2
    if "INCOMPLETE" in (a, b):
        return (
            "INCOMPLETE (n<2 complete: the complete run is read as n=1, READ-TF §3)",
            "INCOMPLETE",
        )
    k = lambda c, f: (
        c
        if c != "NO_COLLAPSE_100"
        else (
            "STABLE" if "STABLE" in f else ("RISING_S" if "RISING_S" in f else "HIGH")
        )
    )
    ka, kb = k(a, fa), k(b, fb)
    if ka == kb == "STABLE":
        return "STABLE n=2", "YES_LIKE_K100"
    if ka == kb == "RISING_S":
        return "NO_COLLAPSE_100 + RISING_S n=2", "NO_LIKE_T"
    if ka == kb == "HIGH":
        return "NO_COLLAPSE_100 + HIGH n=2 (flat, above the k100 band)", "HIGH_FLAT"
    if ka == kb == "COLLAPSE_100":
        return "COLLAPSE_100 n=2", "NO_LIKE_S100"
    if "COLLAPSE_100" in (ka, kb):
        return (
            f"inconsistent ({ka} / {kb}): at least one collapses by step 100",
            "NO_AT_LEAST_ONE_COLLAPSES",
        )
    if {ka, kb} == {"STABLE", "RISING_S"}:
        return "NO_COLLAPSE_100 n=2, one rising (inconsistent)", "NOT_SHOWN_ONE_RISES"
    if ka == kb:
        return f"{ka} n=2", "PARTIAL"
    return f"{ka} / {kb} (inconsistent, read as the worse: PARTIAL)", "PARTIAL"


ANSWER = {
    "YES_LIKE_K100": "T+F stays as stable as KL=0 through step 100 in both runs (entropy flat in the k100 band, no rise)",
    "NO_LIKE_T": "not like KL=0: with both removed the entropy still rises as in T (the IS-driven rise is not fixed by removing the ratio noise)",
    "HIGH_FLAT": "neither collapses nor clearly rises, but the entropy stays above the k100 band (it did not come down)",
    "NO_LIKE_S100": "not like KL=0: with both removed it still collapses as s100 (points to H_other: training-path numerics / inference config)",
    "NO_AT_LEAST_ONE_COLLAPSES": "not shown: at least one of the two runs collapses by step 100",
    "NOT_SHOWN_ONE_RISES": "not shown: one run stays k100-like, the other rises (n=2 inconsistent)",
    "PARTIAL": "partial: neither k100-like nor a clean collapse; report the numbers (delayed / partial)",
    "INCOMPLETE": "no n=2 answer (a run did not complete steps 91-100)",
}


def selftest():
    """The collapse study's classes from the real data (T and k / s with measured entropy; F with the proxy rule)."""
    runs = {
        "T2+x": load(D / "T2.log", D / "T2-cont.log"),
        "T1+x": load(D / "T1.log", D / "T1-cont.log"),
        "k100-1": load(D / "k100-1.log"),
        "k100-2": load(D / "k100-2.log"),
        "s100-1": load(D / "s100-1.log"),
        "s100-2": load(D / "s100-2.log"),
        "F1+x": load(D / "F1.log", D / "F1-cont.log"),
        "F2+y": load(D / "F2.log", D / "F2-cont2.log"),
    }
    want = {  # RESULT-final-1220 (n=2 table) and RESULT-final's k100 / s100 rows
        "T2+x": ("NO_COLLAPSE_100", ["RISING_S"], 1.136, 0.0130),
        "T1+x": ("NO_COLLAPSE_100", ["RISING_S"], 1.786, 0.0554),
        "k100-1": ("NO_COLLAPSE_100", ["STABLE"], 0.378, -0.0010),
        "k100-2": ("NO_COLLAPSE_100", ["STABLE"], 0.363, -0.0001),
        "s100-1": ("COLLAPSE_100", [], 0.029, -0.0027),
        "s100-2": ("COLLAPSE_100", [], 0.028, -0.0018),
    }
    ok = tot = 0
    ref = s100_prompts()

    def chk(name, cond, msg):
        nonlocal ok, tot
        tot += 1
        ok += bool(cond)
        print(f"{'PASS' if cond else 'FAIL'} {name}: {msg}")

    for n, (wc, wf, wE, wS) in want.items():
        cls, fl, E, S = classify(ent(runs[n]))
        chk(
            n,
            cls == wc and fl == wf and abs(E - wE) < 0.0015 and abs(S - wS) < 0.00015,
            f"{cls} {fl} E={E:.4f} S={S:+.4f} (want {wc} {wf} {wE} {wS:+.4f})",
        )
    for n, wc, wE, wk in (
        ("F1+x", "COLLAPSE_100", 0.190, 0.844),
        ("F2+y", "PARTIAL_100", 0.262, 0.160),
    ):
        cls, E, S, k3 = classify_f_proxy(runs[n])
        chk(
            n + " (READ-N2 proxy rule)",
            cls == wc and abs(E - wE) < 0.0015 and abs(k3 - wk) < 0.0015,
            f"{cls} proxy E={E:.4f} k3med={k3:.4f} (want {wc} {wE} {wk})",
        )
    # gates: real runs fail exactly the gates they should (none of them is T+F)
    g = gates(runs["T1+x"], ref)
    chk(
        "gates T1+x",
        any("G5tf ratio" in b for b in g)
        and not any("G5tf rollout_is" in b or "G1" in b for b in g),
        "; ".join(g)[:200],
    )
    g = gates(runs["k100-1"], ref)
    chk(
        "gates k100-1",
        any("G5tf rollout_is" in b for b in g)
        and not any("G5tf ratio" in b or "G4" in b for b in g),
        "; ".join(g)[:200],
    )
    g = gates(runs["F2+y"], ref)
    chk(
        "gates F2+y",
        any("G5tf rollout_is" in b for b in g) and any("entropy" in b for b in g),
        "; ".join(g)[:200],
    )
    g = gates(runs["s100-1"], ref)
    chk(
        "gates s100-1 (G4 ok against itself)",
        not any("G4" in b for b in g) and not any("G1" in b for b in g),
        "; ".join(g)[:200],
    )
    # a synthetic VALID T+F run: T1+x with ratio zeroed (ratio 1) -> passes every gate; then cut to 95 steps -> G1 + INCOMPLETE
    import copy

    syn = copy.deepcopy(runs["T1+x"])
    for kv in syn["steps"].values():
        kv["actor/ppo_kl"] = 0.0
        kv["ppo_kl"] = 0.0
        kv["pg_clipfrac"] = 0.0
    syn["segs"] = [{"name": "TF2", "exit": "exit=0"}]
    chk(
        "synthetic valid T+F",
        gates(syn, ref) == [],
        "; ".join(gates(syn, ref)) or "no gate failed",
    )
    cut = copy.deepcopy(syn)
    [cut["steps"].pop(s) for s in range(96, 101)]
    chk(
        "synthetic 95 steps",
        classify(ent(cut))[0] == "INCOMPLETE"
        and any(b.startswith("G1") for b in gates(cut, ref)),
        str(classify(ent(cut))[:2]),
    )
    syn2 = copy.deepcopy(syn)
    syn2["steps"][50]["entropy"] = float("nan")
    syn2["steps"][50].pop("actor/entropy")
    chk(
        "synthetic nan entropy",
        any("finite entropy" in b for b in gates(syn2, ref)),
        "; ".join(gates(syn2, ref))[:120],
    )

    # boundaries (READ-T100 §2): E exactly 0.33 / 0.26, slopes exactly -0.0025 / +0.0025, E 0.45 vs 0.4501
    def flat(E, S):
        return {s: E + S * (s - 95.5) if s > 80 else E for s in range(1, 101)}

    for (E, S), wc, wf in (
        ((0.33, 0.0), "NO_COLLAPSE_100", ["STABLE"]),
        ((0.33, -0.0025), "DELAYED_100", []),
        ((0.329999, 0.0), "PARTIAL_100", []),
        ((0.26, 0.0), "COLLAPSE_100", []),
        ((0.260001, 0.0), "PARTIAL_100", []),
        ((0.40, 0.0025), "NO_COLLAPSE_100", ["RISING_S"]),
        ((0.45, 0.0), "NO_COLLAPSE_100", ["STABLE"]),
        ((0.4501, 0.0), "NO_COLLAPSE_100", ["HIGH"]),
        ((0.40, 0.002499), "NO_COLLAPSE_100", ["STABLE"]),
        ((0.46, 0.0), "NO_COLLAPSE_100", ["HIGH"]),
        ((0.46, 0.002499), "NO_COLLAPSE_100", ["HIGH"]),
        ((0.46, 0.0025), "NO_COLLAPSE_100", ["RISING_S"]),
    ):
        cls, fl, e2, s2 = classify(flat(E, S))
        chk(
            f"boundary E={E} S={S}",
            (cls, fl) == (wc, wf),
            f"{cls} {fl} E={e2:.6f} S={s2:+.6f}",
        )
    # merges (READ-TF §3)
    for c1, c2, wm in (
        (
            ("NO_COLLAPSE_100", ["STABLE"]),
            ("NO_COLLAPSE_100", ["STABLE"]),
            "YES_LIKE_K100",
        ),
        (
            ("NO_COLLAPSE_100", ["RISING_S"]),
            ("NO_COLLAPSE_100", ["RISING_S"]),
            "NO_LIKE_T",
        ),
        (("NO_COLLAPSE_100", ["HIGH"]), ("NO_COLLAPSE_100", ["HIGH"]), "HIGH_FLAT"),
        (("NO_COLLAPSE_100", ["HIGH"]), ("NO_COLLAPSE_100", ["RISING_S"]), "PARTIAL"),
        (("NO_COLLAPSE_100", ["HIGH"]), ("NO_COLLAPSE_100", ["STABLE"]), "PARTIAL"),
        (("COLLAPSE_100", []), ("COLLAPSE_100", []), "NO_LIKE_S100"),
        (
            ("COLLAPSE_100", []),
            ("NO_COLLAPSE_100", ["STABLE"]),
            "NO_AT_LEAST_ONE_COLLAPSES",
        ),
        (
            ("NO_COLLAPSE_100", ["STABLE"]),
            ("NO_COLLAPSE_100", ["RISING_S"]),
            "NOT_SHOWN_ONE_RISES",
        ),
        (("NO_COLLAPSE_100", ["STABLE"]), ("PARTIAL_100", []), "PARTIAL"),
        (("DELAYED_100", []), ("DELAYED_100", []), "PARTIAL"),
        (("INCOMPLETE", []), ("NO_COLLAPSE_100", ["STABLE"]), "INCOMPLETE"),
    ):
        m = merge(c1, c2)
        chk(f"merge {c1[0]}{c1[1]} + {c2[0]}{c2[1]}", m[1] == wm, f"{m}")
    # what the two real T runs would read as if they were the T+F pair (shape check of judge's output)
    m = merge(classify(ent(runs["T2+x"]))[:2], classify(ent(runs["T1+x"]))[:2])
    chk("merge T2+x / T1+x", m[1] == "NO_LIKE_T", str(m))
    m = merge(classify(flat(0.46, 0.0))[:2], classify(flat(0.46, 0.0))[:2])
    chk("merge flat E 0.46 S 0 x2 (review 中2)", m[1] == "HIGH_FLAT", str(m))
    m = merge(classify(ent(runs["k100-1"]))[:2], classify(ent(runs["k100-2"]))[:2])
    chk("merge k100-1 / k100-2", m[1] == "YES_LIKE_K100", str(m))
    print("--- full report of the synthetic valid T+F run (T1+x with ratio zeroed):")
    report("synthetic", syn, ref=ref)
    print(f"SELFTEST {ok}/{tot} {'PASS' if ok == tot else 'FAIL'}")
    return ok == tot


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["selftest"]:
        sys.exit(0 if selftest() else 1)
    if a and a[0] == "report" and len(a) == 4:
        assert a[2] in ("p1", "p2") and a[3] in ("TF1", "TF2"), a
        print(f"# rep_tf.py report variant={a[2]} run={a[3]} {Path(a[1]).name}")
        report(a[3], load(a[1]))
    elif a and a[0] == "judge" and len(a) == 4:
        cs = []
        for p, nd in ((a[1], "TF1"), (a[2], "TF2")):
            cls, fl, E, S, valid = report(nd, load(p))
            cs.append(((cls if valid else "INCOMPLETE"), fl))
        m = merge(*cs)
        print(f"MERGE {m[0]}")
        print(f"ANSWER {m[1]}: {ANSWER[m[1]]}")
        for p, nd in (
            (a[1], "TF1"),
            (a[2], "TF2"),
        ):  # READ-TF §4: the validation caveat of YES_LIKE_K100
            ev = load(p)["evals"]
            low = [s for s in (80, 90, 100) if s in ev and ev[s][0] < VAL_K[s] - SE2]
            print(
                f"VALCAVEAT {nd} {len(low)} of 80/90/100 below the k100 mean by > 2se {low}"
                + (
                    " -> must add: entropy stable but validation not at the KL=0 level"
                    if len(low) >= 2 and m[1] == "YES_LIKE_K100"
                    else ""
                )
            )
    else:
        print(__doc__)
        sys.exit(2)
