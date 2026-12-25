# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Mechanism arms and uninterrupted controls of the collapse study's T arm (report section 6), the pinned judge with its
logic unchanged; paths read kl0/repro/data/collapse and run names are the anonymized ones there. Left out: the
first-3-steps switch gate (a launch-time check) and the self-test (it needs reference runs and per-step keys not in this
repository).

  python3 -I rep_tm.py report <log> <variant> <name>          one run: GATE / VALID / windows / CLASS / secondary / SAY lines
  python3 -I rep_tm.py judge <T+F ANSWER code|none> <variant>=<log>[@<machine>] ...
                                                               joint reading of the arms given (run name = the log's stem;
                                                               <machine> is any label, used only for "same machine")

Variants: c10 (TC10: IS cap 2 -> 10), low (TLOW: IS weights < 0.5 set to 0, cap 10), noclip (TNOCLIP: PPO clip removed),
sym (TSYM: clip_ratio_high 0.28 -> 0.2), lr (TLR: learning rate halved, 100 steps), c12 (TC12, not run); each is the T arm
(token-level IS, cap 2, 70 steps) with that one change. Control arms: tplain (TPLAIN = the T arm) and fplain (FPLAIN = the
F arm, PPO ratio pinned to 1), 0 -> 100 uninterrupted, classified with the rules the resumed runs were judged with
(rep_tf.py, imported: its classify on the measured entropy for T, classify_f_proxy on the entropy proxy for F).

Reading: measured entropy `actor/entropy` (else `entropy`). 70-step arms: E = mean of steps 61-70 (all 10), S =
least-squares slope of 51-70 (all 20), S_e = slope of 31-50; TLR: E100 = mean 91-100, S100 = slope 81-100, plus E / S /
S_e. All rounded to 6 decimals before any comparison. Classes: cls70 / clslr below, in order. NEAR: a value within the
tolerance of a boundary AND the classes on the two sides of that boundary (the other value fixed) differ in group (70
steps: 减弱 / 没变 / 更快 / 只报数) or, for TLR, in class; alt= lists the classes on both sides. DISCORDANT (S_e only): an
up class (T_LIKE, RISE_FASTER, RISE_PARTIAL, HIGH_SLOWING; TLR LINEAR, FASTER_THAN_LINEAR, PARTIAL_LR) needs S_e > 0; a
flat / down class (K_LIKE, FLAT_PRE, DOWN_PARTIAL, S_LIKE; TLR NO_RISE_LR, DOWN_LR, S_LIKE) needs S_e < +0.0010.
Gates (all must hold for VALID): G0 the variant passed the config-load check (data/collapse/cfgcheck-*.out); G1 all steps
from one uninterrupted segment; G2 evaluations every 10 steps with n=1024; G3 the variant's lr; G4 prompt statistics equal
s100-1's every step; G5 the variant's switch is visible in every step's metrics (e.g. noclip: pg_clipfrac = 0 at every
step); a finite entropy every step except F; G6 mismatch metrics every step; G7 last segment exit=0. Reference values in
the output (T, k100, s100) come from the runs in data/collapse; the k100 / T step-70 validation means from k100-1..5 and
T1 / T2. READ-TMECH (READ §n), READ-T100, READ-N2, READ-TF, PLAN and RESULT-final named in comments and output are the
pre-registered reading notes and the study's summary (not in this repository); their rules are the code here and in
rep_tf.py."""

import math
import re
import statistics as st
import sys

sys.dont_write_bytecode = True  # importing rep_tf.py must not write a .pyc
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = HERE.parent / "data" / "collapse"

STEPS = {
    "c10": 70,
    "low": 70,
    "noclip": 70,
    "sym": 70,
    "lr": 100,
    "c12": 70,
    "tplain": 100,
    "fplain": 100,
}
ARM = {
    "c10": "TC10",
    "low": "TLOW",
    "noclip": "TNOCLIP",
    "sym": "TSYM",
    "lr": "TLR",
    "c12": "TC12",
    "tplain": "TPLAIN",
    "fplain": "FPLAIN",
}
PLAIN = ("tplain", "fplain")
_rt = None


def rt():
    """rep_tf.py, imported read-only for the control arms' READ-T100 / READ-N2 rules."""
    global _rt
    if _rt is None:
        import importlib.util

        sp = importlib.util.spec_from_file_location("rep_tf", HERE / "rep_tf.py")
        _rt = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(_rt)
    return _rt


LR = {"lr": 1.5e-05}
LR0 = 3e-05
K_MEAN, T_MEAN = 0.365, 0.716  # READ §0 (k100 n=5 mean of E, T n=2 mean of E)
B70_E, B70_S, T70_E, T70_S = (
    (0.26, 0.30, 0.42, 0.50, 0.60, 0.80),
    (-0.0030, 0.0030, 0.0060),
    0.03,
    0.0010,
)
BLR_E, BLR_S, TLR_E, TLR_S = (
    (0.26, 0.47, 0.50, 0.65),
    (-0.0030, 0.0010, 0.0015),
    0.03,
    0.0005,
)
WEAK = (
    "RISE_PARTIAL",
    "K_LIKE",
    "FLAT_PRE",
    "DOWN_PARTIAL",
    "S_LIKE",
)  # "减弱" (READ §2.1)
GROUP = dict(
    {c: "减弱" for c in WEAK}, T_LIKE="没变", RISE_FASTER="更快", HIGH_SLOWING="只报数"
)
UP = (
    "T_LIKE",
    "RISE_FASTER",
    "RISE_PARTIAL",
    "HIGH_SLOWING",
    "LINEAR",
    "FASTER_THAN_LINEAR",
    "PARTIAL_LR",
)  # READ §2.3
FLAT = ("K_LIKE", "FLAT_PRE", "DOWN_PARTIAL", "S_LIKE", "NO_RISE_LR", "DOWN_LR")
LEN_K, CLIP_K = 1033, 0.177  # READ §5 H4 (k100 highest length / truncation 61-70)
PLATEAU = (0.449, 0.466)  # READ §0: T steps 1-30, 5-step entropy means
CFGOUT = D  # G0: data/collapse/cfgcheck-*.out
SE2 = 0.026  # 2 x the single-point se 0.013 (READ §5)
W70 = [(1, 10), (11, 20), (21, 30), (31, 40), (41, 50), (51, 60), (61, 70)]
W100 = W70 + [(71, 80), (81, 90), (91, 100)]
ENTK = ("actor/entropy", "entropy")
SYM_TOKEN = "algorithm.dapo.clip_ratio_high=0.2"


# ---------------------------------------------------------------- parsing (cmpc.parse + segment of each step, driver, trace)
def parse(text):
    segs, steps, sseg, evals, tb, drv, trc = [], {}, {}, {}, 0, [], []
    for ln in text.splitlines():
        if ln.startswith("## SEGMENT "):
            p = ln.split()
            segs.append({"name": p[2], "exit": p[3] if len(p) > 3 else "exit=none"})
            continue
        if ln.startswith("## DRIVER "):
            drv.append((len(segs) - 1, ln[len("## DRIVER ") :]))
            continue
        if ln.startswith("## TRACE "):
            p = ln.split()
            trc.append((p[2], int(p[3]) if len(p) > 3 and p[3].isdigit() else None))
            continue
        if ln.startswith(("## ", "DISTURBED_TOTAL ")):
            continue
        if not segs:
            segs.append({"name": "?", "exit": "exit=none"})
        if "trainer.callbacks: step=" in ln:
            kv = {}
            for tok in ln.split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    try:
                        kv[k] = float(v)
                    except ValueError:
                        pass
            if "step" in kv:
                steps[int(kv["step"])] = kv
                sseg[int(kv["step"])] = len(segs) - 1
        elif "[eval] step=" in ln:
            m = re.search(r"\[eval\] step=(\d+) acc=([0-9.]+).* n=(\d+)", ln)
            if m:
                evals[int(m.group(1))] = (float(m.group(2)), int(m.group(3)))
        if "Traceback" in ln or "] ERROR" in ln:
            tb += 1
    return {
        "segs": segs,
        "steps": steps,
        "sseg": sseg,
        "evals": evals,
        "tb": tb,
        "drv": drv,
        "trc": trc,
    }


def load(*paths):
    d = {
        "segs": [],
        "steps": {},
        "sseg": {},
        "evals": {},
        "tb": 0,
        "drv": [],
        "trc": [],
    }
    for p in paths:
        # one-shot open, closed as the expression ends (SIM115)
        x = parse(open(p, errors="replace").read())  # noqa: SIM115
        o = len(d["segs"])
        d["steps"].update(x["steps"])
        d["sseg"].update({s: i + o for s, i in x["sseg"].items()})
        d["evals"].update(x["evals"])
        d["segs"] += x["segs"]
        d["tb"] += x["tb"]
        d["drv"] += [(i + o, t) for i, t in x["drv"]]
        d["trc"] += x["trc"]
    return d


def ent_of(kv):
    for k in ENTK:
        if k in kv:
            return kv[k]
    return None


def ser(d, key):
    return {s: v[key] for s, v in d["steps"].items() if key in v}


def ent(d):
    return {
        s: e
        for s, e in ((s, ent_of(kv)) for s, kv in d["steps"].items())
        if e is not None and math.isfinite(e)
    }


def wmean(x, lo, hi, f=st.mean, full=False):
    v = [x[s] for s in range(lo, hi + 1) if s in x]
    if full and len(v) < hi - lo + 1:
        return None
    return f(v) if v else None


def slope(x, lo, hi):
    pts = [(s, x[s]) for s in range(lo, hi + 1) if s in x]
    if len(pts) < hi - lo + 1:
        return None
    mx = st.mean(a for a, _ in pts)
    my = st.mean(b for _, b in pts)
    return sum((a - mx) * (b - my) for a, b in pts) / sum((a - mx) ** 2 for a, _ in pts)


def r6(v):
    return None if v is None else round(v, 6)


# ---------------------------------------------------------------- classes (READ §2)
def cls70(E, S):
    """READ §2.1, rows 1-10 in order."""
    if E is None or S is None:
        return "INCOMPLETE"
    if E <= 0.26:
        return "S_LIKE"
    if E < 0.30:
        return "DOWN_PARTIAL"
    if E <= 0.50:
        if S <= -0.0030:
            return "DOWN_PARTIAL"
        if S < 0.0030:
            return "K_LIKE" if E <= 0.42 else "FLAT_PRE"
        return "RISE_PARTIAL"
    if E < 0.60:
        return "RISE_PARTIAL"
    if E >= 0.80:
        return "RISE_FASTER"
    return "T_LIKE" if S >= 0.0060 else "HIGH_SLOWING"


def clslr(E, S):
    """READ §2.2, rows 1-6 in order (E = E100, S = S100)."""
    if E is None or S is None:
        return "INCOMPLETE"
    if E <= 0.26:
        return "S_LIKE"
    if E < 0.50 and S <= -0.0030:
        return "DOWN_LR"
    if E < 0.50 and -0.0030 < S < 0.0010:
        return "NO_RISE_LR"
    if 0.47 <= E <= 0.65 and S >= 0.0015:
        return "LINEAR"
    if E > 0.65:
        return "FASTER_THAN_LINEAR"
    return "PARTIAL_LR"


def sides(E, S, lr):
    """[(boundary label, [classes just below / at / just above it])] for every boundary E or S is within tolerance of."""
    f = clslr if lr else cls70
    be, bs, te, ts = (
        (BLR_E, BLR_S, TLR_E, TLR_S) if lr else (B70_E, B70_S, T70_E, T70_S)
    )
    out = []
    if E is None or S is None:
        return out
    for b in be:
        if abs(E - b) < te:
            out.append((f"E~{b}", [f(r6(b + x), S) for x in (-1e-6, 0.0, 1e-6)]))
    for b in bs:
        if abs(S - b) < ts:
            out.append((f"S~{b:+.4f}", [f(E, r6(b + x)) for x in (-1e-6, 0.0, 1e-6)]))
    return out


def near(E, S, lr):
    """READ §2.1 / §2.2 NEAR: within tolerance and the two sides differ (70 steps: in group; TLR: in class)."""
    key = (lambda c: c) if lr else (lambda c: GROUP.get(c, c))
    return [lab for lab, cs in sides(E, S, lr) if len({key(c) for c in cs}) > 1]


def alts(E, S, lr):
    """The run's class, then the classes on both sides of each NEAR boundary (READ §2: each side is read once)."""
    f = clslr if lr else cls70
    nb = set(near(E, S, lr))
    out = [f(E, S)]
    for lab, cs in sides(E, S, lr):
        if lab in nb:
            out += cs
    return list(dict.fromkeys(out))


def discordant(cls, Se):
    """READ §2.3: S_e only."""
    if Se is None:
        return False
    return (cls in UP and not Se > 0) or (cls in FLAT and not Se < 0.0010)


def windows(d, var):
    """E, S, S_e (+ E100, S100 for lr), each rounded to 6 decimals."""
    e = ent(d)
    w = {
        "E": r6(wmean(e, 61, 70, full=True)),
        "S": r6(slope(e, 51, 70)),
        "Se": r6(slope(e, 31, 50)),
    }
    if var == "lr":
        w.update(E100=r6(wmean(e, 91, 100, full=True)), S100=r6(slope(e, 81, 100)))
    return w


def classify(d, var):
    """(class, E, S, flags dict) of one run (READ §2), flags: near, alt, discordant, w."""
    w = windows(d, var)
    lr = var == "lr"
    E, S = (w["E100"], w["S100"]) if lr else (w["E"], w["S"])
    cls = (clslr if lr else cls70)(E, S)
    fl = {"near": near(E, S, lr), "alt": [], "discordant": False, "w": w}
    if fl["near"]:
        fl["alt"] = alts(E, S, lr)
    if cls != "INCOMPLETE":
        fl["discordant"] = discordant(cls, w["Se"])
    return cls, E, S, fl


# ---------------------------------------------------------------- gates (READ §1)
def s100_prompts():
    d = load(D / "s100-1.log")
    return {
        s: tuple(kv.get(f"prompt_length/{k}") for k in ("mean", "max", "min"))
        for s, kv in d["steps"].items()
    }


def every(stp, f):
    return sorted(s for s, kv in stp.items() if not f(kv))


def g0(var, files=None):
    """READ §1 G0: the variant passed the kit's config-load DRY (dry/cfgcheck.py) in every dry/cfgcheck-*.out present."""
    files = sorted(CFGOUT.glob("cfgcheck-*.out")) if files is None else files
    if not files:
        return "G0 no dry/cfgcheck-*.out (config-load DRY not run)"
    for f in files:
        # one-shot open, closed as the expression ends (SIM115)
        t = open(f, errors="replace").read()  # noqa: SIM115
        if (
            "CFGCHECK_SUMMARY" not in t
            or f"CFG_OK {var} loads" not in t
            or re.search(rf"^CFG_BAD {var} ", t, re.MULTILINE)
        ):
            return f"G0 {Path(f).name}: {var} not loaded / asserted cleanly"
    return None


def gates(d, var, ref=None, cfg=None):
    ref = s100_prompts() if ref is None else ref
    n = STEPS[var]
    bad, notes, stp = [], [], d["steps"]
    x = g0(var, cfg)
    if x:
        bad.append(x)
    if sorted(stp) != list(range(1, n + 1)):
        ks = sorted(stp)
        bad.append(f"G1 steps {ks[:1]}..{ks[-1:]} n={len(ks)} != 1..{n}")
    sg = sorted(set(d["sseg"].values()))
    if len(sg) > 1 or any(
        "/r" in d["segs"][i]["name"] for i in sg if i < len(d["segs"])
    ):
        bad.append(
            f"G1 not one uninterrupted run: steps come from segments {[d['segs'][i]['name'] for i in sg if i < len(d['segs'])]}"
        )
    ev = [g for g in range(0, n + 1, 10) if d["evals"].get(g, (0, 0))[1] != 1024]
    if ev:
        bad.append(f"G2 evaluations missing / n != 1024 at {ev}")
    lr = LR.get(var, LR0)
    x = every(stp, lambda kv: abs(kv.get("actor/lr", -1) - lr) <= 1e-12)
    if x:
        bad.append(f"G3 actor/lr != {lr:g} at {x[:5]}")
    x = sorted(
        s
        for s, kv in stp.items()
        if s in ref
        and tuple(kv.get(f"prompt_length/{k}") for k in ("mean", "max", "min"))
        != ref[s]
    )
    if x:
        bad.append(f"G4 prompt set differs from s100-1 at {x[:5]}")
    g = lambda k, dflt=None: (lambda kv: kv.get(k, dflt))
    ism, imax, imin = (
        g("rollout_corr/rollout_is_mean", -1),
        g("rollout_corr/rollout_is_max"),
        g("rollout_corr/rollout_is_min"),
    )
    oob, cf, pk = (
        g("rollout_corr/rollout_is_oob_ratio"),
        g("pg_clipfrac"),
        g("actor/ppo_kl", 0),
    )

    def need(name, f):
        x = every(stp, f)
        if x:
            bad.append(
                f"G5 {name} fails at {x[:5]}{' (n=' + str(len(x)) + ')' if len(x) > 5 else ''}"
            )

    def atleast(name, f, k=35):
        c = sum(1 for kv in stp.values() if f(kv))
        if c < k:
            bad.append(f"G5 {name} on {c} steps < {k}")

    cfpos = lambda kv: cf(kv) is not None and cf(kv) > 0
    if var == "c10":
        need("0 < rollout_is_mean <= 10", lambda kv: 0 < ism(kv) <= 10)
        need("rollout_is_max <= 10", lambda kv: imax(kv) is not None and imax(kv) <= 10)
        atleast("rollout_is_max > 2", lambda kv: imax(kv) is not None and imax(kv) > 2)
        need("pg_clipfrac > 0", cfpos)
    elif var == "low":
        need(
            "rollout_corr/rollout_is_oob_ratio present", lambda kv: oob(kv) is not None
        )
        need("rollout_is_max <= 10", lambda kv: imax(kv) is not None and imax(kv) <= 10)
        atleast(
            "oob_ratio > 0 and rollout_is_min = 0",
            lambda kv: (oob(kv) or 0) > 0 and imin(kv) == 0,
        )
        atleast("rollout_is_max > 2", lambda kv: imax(kv) is not None and imax(kv) > 2)
        need("pg_clipfrac > 0", cfpos)
    elif var == "c12":
        need(
            "rollout_is_max <= 1.2", lambda kv: imax(kv) is not None and imax(kv) <= 1.2
        )
        need("0 < rollout_is_mean <= 1.2", lambda kv: 0 < ism(kv) <= 1.2)
        need("pg_clipfrac > 0", cfpos)
    elif var == "noclip":
        need("pg_clipfrac = 0", lambda kv: cf(kv) == 0)
        atleast("actor/ppo_kl != 0", lambda kv: pk(kv) != 0)
        need("0 < rollout_is_mean <= 2", lambda kv: 0 < ism(kv) <= 2)
    elif var in ("sym", "tplain"):
        need("0 < rollout_is_mean <= 2", lambda kv: 0 < ism(kv) <= 2)
        need("pg_clipfrac > 0", cfpos)
        if (
            var == "sym"
        ):  # READ §1: the switch value is evidenced by G0 (review 低8); the driver line is a note
            notes.append(
                "G5 sym: clip_ratio_high=0.2 由 G0 的配置加载断言作证；driver 行"
                + (
                    "含 " + SYM_TOKEN
                    if any(SYM_TOKEN in t for _, t in d["drv"])
                    else "缺 " + SYM_TOKEN
                )
            )
    elif var == "fplain":
        need(
            "ratio 1 (actor/ppo_kl = 0 and pg_clipfrac = 0)",
            lambda kv: kv.get("actor/ppo_kl", 1) == 0 and cf(kv) == 0,
        )
        need(
            "no IS (rollout_is_mean absent)",
            lambda kv: "rollout_corr/rollout_is_mean" not in kv,
        )
    if (
        var != "fplain"
    ):  # F skips the old pass, so it logs no entropy (READ §8 reads it through the proxy)
        need(
            "finite actor/entropy",
            lambda kv: ent_of(kv) is not None and math.isfinite(ent_of(kv)),
        )
    x = every(
        stp,
        lambda kv: "mismatch/k3_kl" in kv and kv.get("mismatch/frac_abs_gt_0.1", 0) > 0,
    )
    if x:
        bad.append(f"G6 mismatch metrics missing at {x[:5]}")
    last = d["segs"][-1]["exit"] if d["segs"] else "exit=none"
    if last != "exit=0":
        bad.append(f"G7 last segment {last}")
    return bad, notes


# ---------------------------------------------------------------- wording (READ §3, §6)
def fmt(v, n=4):
    return "-" if v is None else f"{v:.{n}f}"


def sg6(v):
    return "-" if v is None else f"{v:+.6f}"


INF = "（推断，n=1）"


def say(var, cls, info=None, tf=None):
    """READ §3: the sentence for one arm (cls is a class or INVALID / INCOMPLETE)."""
    info = info or {}
    R = info.get("R")
    fh = info.get("fh")
    rr = "-" if R is None else f"{R:.2f}"
    if cls == "INVALID":
        return f"该臂无效：{info.get('gate', '?')}；不解读"
    if cls == "INCOMPLETE":
        return f"{ARM[var]} INCOMPLETE：只报数，不分类"
    if cls == "HIGH_SLOWING":
        return f"{ARM[var]} HIGH_SLOWING：E = {fmt(info.get('E'), 3)}、S = {sg6(info.get('S'))}、R = {rr}；高于平台、比 T 放缓，不归入减弱或没变（只报数）"
    if var == "c10":
        if cls == "T_LIKE":
            return f"把 IS 上限从 2 放到 10，熵照样涨：不支持截断偏差（H1）是上涨的来源{INF} [残余截断：rollout_is_ratio_fraction_high（此时是 > 10 的占比）61-70 = {fh}]"
        if cls in WEAK:
            return f"放宽上限后上涨减弱（类 {cls}，R = {rr}）：支持截断偏差参与（H1）{INF} [建议 TC10 复跑 n=2 与 TC12]"
        if cls == "RISE_FASTER":
            return f"放宽上限反而涨得更快：原来被截到 2 的高权重 token 在往上推熵{INF} [与 H1 方向相反]"
    if var == "c12":
        return f"TC12 {cls}：只与 TC10 联读（TC10 减弱且 TC12 RISE_FASTER 才写“截断偏差有剂量关系（推断）”）"
    if var == "low":
        return f"TLOW 对 T 的类 {cls}（次要报告；TLOW 对 T 同时改了上尾和下尾，不作 H7 归因；主对照是 TC10，见联读 §4.1）"
    if var in ("noclip", "sym"):
        c = "PPO clip" if var == "noclip" else "clip-higher 的不对称（0.28 → 0.2）"
        c2 = "clip" if var == "noclip" else c
        if cls in WEAK:
            return f"去掉 {c}（比值噪声仍在）后上涨减弱：支持 {c2} 作用在比值噪声上（H3）{INF}" + (
                " [下一步 TSYM]" if var == "noclip" else ""
            )
        if cls == "T_LIKE":
            return f"去掉 {c2} 熵照样涨：不支持 {c2} 是必要条件{INF}"
        if cls == "RISE_FASTER":
            return f"去掉 {c2} 涨得更快：{c2} 在压上涨{INF}"
    if var == "lr":
        if cls == "LINEAR":
            return f"lr 减半，熵按 lr × 步数的比例照样涨：与“偏差逐步累积”一致，不像步长型失稳{INF} [对 H1 / H6 / H7 都相容]"
        if cls == "NO_RISE_LR":
            where = info.get("where", "…")
            return f"lr 减半后第 81–100 步不再上涨（停在 {where}）：上涨有步长阈值（H5）{INF} [“降 lr 是否可用作修法”另议]"
        if cls == "PARTIAL_LR":
            return f"TLR PARTIAL_LR：只报数（E100 = {fmt(info.get('E'), 3)}、S100 = {sg6(info.get('S'))}）"
        return f"TLR {cls}：报数，“与两种预测都不符”"
    return f"{ARM[var]} {cls}：（READ §3 无此行）报数"


def hedge(s, why):
    """READ §3 / §6: a NEAR or DISCORDANT arm only gets "倾向于 …（推断）", never 支持 / 不支持."""
    if not why:
        return s
    s = s.replace("不支持", "不倾向于认为").replace("支持", "倾向于")
    return f"倾向于（推断，{'+'.join(why)}）：{s}" + (
        "（早期方向不一致，只作倾向）" if "DISCORDANT" in why else ""
    )


def weak(c):
    return c in WEAK


# ---------------------------------------------------------------- one run
def kv_window(d, key, lo, hi, f=st.mean):
    return wmean(ser(d, key), lo, hi, f)


RESREF = {
    "tplain": (("T1+x", "T1", "T1-cont"), ("T2+x", "T2", "T2-cont")),
    "fplain": (("F1+x", "F1", "F1-cont"), ("F2+y", "F2", "F2-cont2")),
}


def say_plain(var, cls, rising, info):
    """READ §8 table."""
    if var == "tplain":
        if cls == "NO_COLLAPSE_100" and rising:
            return (
                "不中断时 T 到第 100 步同样不塌且熵上涨：T 的终判类不依赖续跑段（n=1）"
                f" [E91-100 = {fmt(info['E'], 3)}、S81-100 = {sg6(info['S'])}，续跑段 1.136 / 1.786、+0.0130 / +0.0554；幅度只报不判]"
            )
        if cls in ("NO_COLLAPSE_100", "DELAYED_100"):
            return "不中断时 T 不塌但没有上涨（或在下降）：“熵失稳上涨”可能依赖续跑段（推断，n=1）；RESULT-final 的 T 终判要加注"
        if cls in ("PARTIAL_100", "COLLAPSE_100"):
            return "不中断时 T 到第 100 步塌或近塌：T 的“不塌”依赖续跑段（推断，n=1）；RESULT-final 的 T 终判要加注"
    else:
        if cls == "COLLAPSE_100":
            return "不中断时 F 到第 100 步也塌：“至少一条塌”不依赖续跑段（n=1）"
        if cls == "PARTIAL_100":
            return "与 F2+y 同类：F 的“不一致”维持（n=1）"
        if cls == "NO_COLLAPSE_100":
            return "不中断时 F 到第 100 步不塌：F 的“至少一条塌”可能依赖续跑段（推断，n=1；代理未校准，在 F 状态偏高约 0.08）"
    return f"{ARM[var]} {cls}：READ §8 无此行，报数"


def report_plain(name, d, var, out=print, ref=None, cfg=None):
    """Control arms TPLAIN / FPLAIN (READ §8): gates, the rule RESULT-final used (rep_tf.py), the wording, the resumed segments
    next to it (report only), the timing_s/gen ratio and the 1-70 sample."""
    g, notes = gates(d, var, ref, cfg)
    out(
        f"GATE {name} "
        + ("ok" if not g else "; ".join(g))
        + ("" if not notes else " | " + "; ".join(notes))
    )
    out(
        f"VALID {name} {'VALID' if not g else 'INVALID'} tracebacks/errors={d['tb']} segments={[s['name'] + ':' + s['exit'] for s in d['segs']]}"
    )
    r = rt()
    e = ent(d) if var == "tplain" else r.ent(d, proxy=True)
    lab = (
        "measured entropy"
        if var == "tplain"
        else "proxy entropy (READ-N2: PA + PB x frac_abs_gt_0.1, not calibrated)"
    )
    out(
        f"ENT {name} ({lab}) "
        + " ".join(f"{a}-{b}:{fmt(wmean(e, a, b))}" for a, b in W100)
    )
    if var == "tplain":
        cls, fl, E, S = r.classify(e)
        rising = bool({"RISING_S", "HIGH"} & set(fl))
        out(
            f"CLASS {name} {cls}{''.join(' ' + f for f in fl)}{' RISING' if rising else ''} E91-100={fmt(E, 6)} S81-100={sg6(S)} (READ §8: READ-T100 §2 via rep_tf.py classify; RISING = S >= +0.0025 or E > 0.45)"
            + ("" if not g else " (INVALID run: class reported, not read)")
        )
    else:
        cls, E, S, k3 = r.classify_f_proxy(d)
        rising = False
        out(
            f"CLASS {name} {cls} proxyE91-100={fmt(E, 6)} proxyS81-100={sg6(S)} k3med91-100={fmt(k3, 4)} (READ §8: READ-N2 §1 proxy rule via rep_tf.py classify_f_proxy)"
            + ("" if not g else " (INVALID run: class reported, not read)")
        )
    for lab2, a, b in RESREF[var]:
        try:
            rd = load(D / f"{a}.log", D / f"{b}.log")
        except OSError as x:
            out(f"VS_RESUMED {name} {lab2}: unreadable ({x})")
            continue
        re_ = ent(rd) if var == "tplain" else r.ent(rd, proxy=True)
        out(
            f"VS_RESUMED {name} vs {lab2} (steps 71-100 from the resumed segment {b}): "
            + " ".join(
                f"{x}-{y}: {fmt(wmean(e, x, y))} vs {fmt(wmean(re_, x, y))}"
                for x, y in ((61, 70), (71, 80), (81, 90), (91, 100))
            )
            + " (report only)"
        )
    g6, g7 = kv_window(d, "timing_s/gen", 61, 70), kv_window(d, "timing_s/gen", 71, 100)
    ratio = None if not g6 or g7 is None else g7 / g6
    out(
        f"TIME {name} timing_s/gen 61-70={fmt(g6, 1)} 71-100={fmt(g7, 1)} s ratio={fmt(ratio, 2)} -> "
        + (
            "-"
            if ratio is None
            else (
                "不中断速度正常"
                if ratio <= 1.5
                else "不中断也变慢（变慢与续跑无关，写进报告）"
            )
        )
        + " (READ §8: <= 1.5 normal)"
    )
    out(
        f"N3 {name} steps 1-70 as a third {'T' if var == 'tplain' else 'F'} sample: {'E' if var == 'tplain' else 'proxy'}61-70={fmt(wmean(e, 61, 70), 3)} (T 0.732 / 0.699; report only, RESULT-final's 70-step verdict unchanged)"
    )
    v = d["evals"]
    out(f"VAL {name} " + " ".join(f"{s}:{v[s][0]:.4f}" for s in sorted(v)))
    out(
        f"TRACE {name} "
        + (" ".join(f"{a}:{b}" for a, b in d["trc"]) or "no ## TRACE line")
    )
    out(
        f"SAY {name} "
        + (
            f"该臂无效：{'; '.join(g)}；不解读"
            if g
            else say_plain(var, cls, rising, {"E": E, "S": S})
        )
    )
    return {
        "cls": "INVALID" if g else cls,
        "raw": cls,
        "near": False,
        "alt": [cls],
        "valid": not g,
        "disc": False,
        "E": E,
        "S": S,
    }


def report(name, d, var, out=print, ref=None, tf=None, cfg=None):
    if var in PLAIN:
        return report_plain(name, d, var, out, ref, cfg)
    g, notes = gates(d, var, ref, cfg)
    out(
        f"GATE {name} "
        + ("ok" if not g else "; ".join(g))
        + ("" if not notes else " | " + "; ".join(notes))
    )
    out(
        f"VALID {name} {'VALID' if not g else 'INVALID'} tracebacks/errors={d['tb']} segments={[s['name'] + ':' + s['exit'] for s in d['segs']]}"
    )
    e = ent(d)
    out(
        f"ENT {name} "
        + " ".join(
            f"{a}-{b}:{fmt(wmean(e, a, b))}" for a, b in (W100 if var == "lr" else W70)
        )
    )
    cls, E, S, fl = classify(d, var)
    w = fl["w"]
    out(
        f"WIN {name} E61-70={fmt(w['E'], 6)} S51-70={sg6(w['S'])} S_e31-50={sg6(w['Se'])}"
        + (
            f" E91-100={fmt(w['E100'], 6)} S81-100={sg6(w['S100'])}"
            if var == "lr"
            else ""
        )
    )
    tags = []
    if fl["near"]:
        tags.append(f"NEAR[{' '.join(fl['near'])}] alt={fl['alt']}")
    if fl["discordant"]:
        tags.append("DISCORDANT")
    where = None
    if cls == "NO_RISE_LR":
        where = "k100 带" if E <= 0.42 else "T 起涨前平台"
        tags.append(f"({where})")
    lab, slab = ("E91-100", "S81-100") if var == "lr" else ("E61-70", "S51-70")
    out(
        f"CLASS {name} {cls} group={GROUP.get(cls, '-') if var != 'lr' else '-'} {lab}={fmt(E, 6)} {slab}={sg6(S)}{''.join(' ' + t for t in tags)}"
        f"{'' if not g else ' (INVALID run: class reported, not read)'}"
    )
    R = None if w["E"] is None else (T_MEAN - w["E"]) / (T_MEAN - K_MEAN)
    out(
        f"R {name} {'-' if R is None else f'{R:.3f}'} (= (0.716 - E61-70) / (0.716 - 0.365); 0 like T, 1 k100 mean; report only)"
    )
    if var == "lr":
        e61 = w["E"]
        out(
            f"TLR_SCALE {name} E61-70 - T31-35: "
            + (
                "-"
                if e61 is None
                else f"{e61 - 0.477:+.4f} (T1 0.477) / {e61 - 0.470:+.4f} (T2 0.470)"
            )
            + f" (report only); E61-70={fmt(w['E'], 6)} S51-70={sg6(w['S'])}"
        )
    ln, cp = kv_window(d, "response_length/mean", 61, 70), kv_window(
        d, "response_length/clip_ratio", 61, 70
    )
    h4 = ""
    if ln is not None and cp is not None:
        if cls in ("T_LIKE", "RISE_FASTER") and ln <= LEN_K and cp <= CLIP_K:
            h4 = " -> 上涨仍不伴随回复变长"
        elif ln > LEN_K and cp > CLIP_K:
            h4 = " -> 这一臂的上涨伴随变长"
    out(
        f"H4 {name} length61-70={fmt(ln, 1)} truncation61-70={fmt(cp, 4)} (k100 max 1033 / 0.177; T 956 / 911, 0.161 / 0.141){h4}"
    )
    acc = ser(d, "reward/accuracy")
    out(
        f"ACC {name} "
        + " ".join(
            f"{a}-{b}:{fmt(wmean(acc, a, b))}"
            for a, b in (W100 if var == "lr" else W70)
        )
        + " (61-70: k100 0.739-0.748, s100 0.697-0.715, T 0.708 / 0.687)"
    )
    v = d["evals"]
    vt = ""
    if 70 in v:
        a = v[70][0]
        vk = "low" if a < VAL70_K - SE2 else ("high" if a > VAL70_K + SE2 else "~")
        vT = "low" if a < VAL70_T - SE2 else ("high" if a > VAL70_T + SE2 else "~")
        vt = f" | 70: {a:.4f} vs k100 mean {VAL70_K:.4f} {vk}, vs T mean {VAL70_T:.4f} {vT} (2se {SE2})"
    out(f"VAL {name} " + " ".join(f"{s}:{v[s][0]:.4f}" for s in sorted(v)) + vt)
    out(
        f"PPL {name} training_ppl61-70={fmt(kv_window(d, 'rollout_corr/training_ppl', 61, 70), 3)} rollout_ppl61-70={fmt(kv_window(d, 'rollout_corr/rollout_ppl', 61, 70), 3)} (T 1.92 / 1.85 training)"
    )
    isk = [
        "rollout_is_mean",
        "rollout_is_ratio_fraction_high",
        "rollout_is_ratio_fraction_low",
        "rollout_is_max",
        "rollout_is_min",
        "rollout_is_eff_sample_size",
        "rollout_is_std",
    ]
    if var == "low":
        isk.append("rollout_is_oob_ratio")
    cav = {
        "c10": " [fraction_low = < 0.1, std / ESS clipped at 10: not comparable with T]",
        "c12": " [fraction_low = < 0.833, std / ESS clipped at 1.2: not comparable with T]",
        "low": " [fraction_low = < 0.5: comparable with T; fraction_high = > 10 as TC10]",
    }.get(var, "")
    out(
        f"IS {name} 61-70 "
        + " ".join(
            f"{k.replace('rollout_is_', '')}={fmt(kv_window(d, 'rollout_corr/' + k, 61, 70), 6)}"
            for k in isk
        )
        + f" | run max rollout_is_max={fmt(max(ser(d, 'rollout_corr/rollout_is_max').values(), default=None), 4)}{cav}"
    )
    out(
        f"CLIP {name} pg_clipfrac61-70={fmt(kv_window(d, 'pg_clipfrac', 61, 70), 6)} ppo_kl61-70={fmt(kv_window(d, 'actor/ppo_kl', 61, 70), 8)} (T pg_clipfrac 0.0049 / 0.0050)"
    )
    gn = ser(d, "actor/grad_norm")
    out(
        f"GN {name} 61-70={fmt(wmean(gn, 61, 70), 5)} max={fmt(max(gn.values(), default=None), 5)} at step {max(gn, key=gn.get) if gn else '-'} (T 0.0053 / 0.0057; k100 0.0035-0.0044)"
    )
    out(
        f"K3 {name} k3_median61-70={fmt(kv_window(d, 'mismatch/k3_kl', 61, 70, st.median), 4)} frac_abs_gt_0.1 61-70={fmt(kv_window(d, 'mismatch/frac_abs_gt_0.1', 61, 70), 3)} (T 0.0055 / 0.0053, 0.152 / 0.146; T caliber, trend only)"
    )
    out(
        f"GEN {name} timing_s/gen 61-70={fmt(kv_window(d, 'timing_s/gen', 61, 70), 1)} s (uninterrupted: about 50 s throughout)"
    )
    out(
        f"SE {name} S_e31-50={sg6(w['Se'])} (T +0.0038 / +0.0044; k100 / s100 negative){' DISCORDANT' if fl['discordant'] else ''}"
    )
    out(
        f"TRACE {name} "
        + (" ".join(f"{a}:{b}" for a, b in d["trc"]) or "no ## TRACE line")
        + " (KL_TRACE files, record only)"
    )
    fh = kv_window(d, "rollout_corr/rollout_is_ratio_fraction_high", 61, 70)
    info = {
        "R": R,
        "fh": fmt(fh, 6),
        "gate": "; ".join(g),
        "E": E,
        "S": S,
        "where": where,
    }
    eff = "INVALID" if g else cls
    why = [x for x, b in (("NEAR", fl["near"]), ("DISCORDANT", fl["discordant"])) if b]
    out(
        f"SAY {name} {say(var, eff, info, tf) if eff in ('INVALID', 'INCOMPLETE') else hedge(say(var, eff, info, tf), why)}"
    )
    if fl["near"] and not g:
        for c in fl["alt"]:
            if c != cls:
                out(
                    f"SAY_ALT {name} [{c}] {hedge(say(var, c, info, tf), ['NEAR'] + (['DISCORDANT'] if fl['discordant'] else []))}"
                )
    return {
        "cls": eff,
        "raw": cls,
        "near": bool(fl["near"]),
        "alt": fl["alt"] if fl["near"] else [cls],
        "valid": not g,
        "disc": fl["discordant"],
        "E": w["E"],
        "S": w["S"],
        "fh": fh,
    }


# ---------------------------------------------------------------- joint reading (READ §4)
BR = {
    "NO_LIKE_T": "R",
    "YES_LIKE_K100": "K",
    "HIGH_FLAT": "K",
    "NO_LIKE_S100": "K",
    "NO_AT_LEAST_ONE_COLLAPSES": "K",
}


def low_vs_c10(dE, dS):
    """READ §4.1 row: 更快 / 更慢 / 无差别 / 不定."""
    if dE >= 0.08 and dS >= 0.0030:
        return "更快"
    if dE <= -0.08 and dS <= -0.0030:
        return "更慢"
    if abs(dE) < 0.08 and abs(dS) < 0.0030:
        return "无差别"
    return "不定"


def low_vs_c10_all(dE, dS):
    """The §4.1 outcome and, when near a line (|dE -+ 0.08| < 0.03 or |dS -+ 0.0030| < 0.0010), the outcomes on both sides."""
    ce, cs = [dE], [dS]
    for b in (0.08, -0.08):
        if abs(dE - b) < 0.03:
            ce += [r6(b + x) for x in (-1e-6, 0.0, 1e-6)]
    for b in (0.0030, -0.0030):
        if abs(dS - b) < 0.0010:
            cs += [r6(b + x) for x in (-1e-6, 0.0, 1e-6)]
    return list(dict.fromkeys(low_vs_c10(a, b) for a in ce for b in cs))


LOW_SAY = {
    "更快": "下尾（w < 0.5）置 0 后涨得更快：支持“下尾得不到压制推动上涨”（H7）（推断，n=1，跨台）",
    "更慢": "下尾置 0 后涨得更慢：下尾 token 剩下的那点梯度在往上推熵（与 H7 方向相反，推断，n=1，跨台）",
    "无差别": "下尾置 0 与否无差别：不支持 H7（推断，n=1，跨台）",
}


def joint(ans, res, out=print):
    br = BR.get(ans, "U")
    out(
        f"BRANCH {br} (T+F ANSWER {ans}) "
        + {"R": "READ §4.2", "K": "READ §4.3", "U": "READ §4.4: T+F 未定，前提未知"}[br]
    )
    pre = {
        "R": "前提（READ-TF §4，推断）：比值恒 1、clip 从不触发时照样涨 → H2、H3 不是来源。",
        "K": "前提（推断）：去掉比值噪声（并把 IS 参照换成更新前向）上涨就没了或变成塌 → 上涨要靠比值噪声。",
        "U": "T+F 未定，前提未知；照 §4.3 写，不写任何排除法结论。",
    }[br]
    out(f"PREMISE {pre}")
    U = "T+F 未定，前提未知：" if br == "U" else ""

    def usable(v):
        r = res.get(v)
        return r is not None and r["valid"] and r["cls"] != "INCOMPLETE"

    def groups(
        v,
    ):  # the §3 groups of arm v (both sides when NEAR); DISCORDANT -> 只报数 (READ §4.2 / §4.3 last rows)
        r = res[v]
        if r.get("disc"):
            return ["只报数"]
        return list(
            dict.fromkeys(
                GROUP.get(c, c) for c in (r["alt"] if r["near"] else [r["cls"]])
            )
        )

    for v in res:
        if v in PLAIN:
            out(f"JOINT_SKIP {ARM[v]}: control arm, read by READ §8 only")
        elif not usable(v):
            out(
                f"JOINT_SKIP {ARM[v]}: {'INVALID' if not res[v]['valid'] else res[v]['cls']} -> 不进联读，单读见 §3"
            )
    # §4.1 TLOW vs TC10
    lowo = None
    if usable("low") and usable("c10"):
        a, b = res["low"], res["c10"]
        if None in (a["E"], b["E"], a["S"], b["S"]):
            out("JOINT_41 TLOW vs TC10: E / S missing -> 不定")
        else:
            dE, dS = r6(a["E"] - b["E"]), r6(a["S"] - b["S"])
            lowo = low_vs_c10_all(dE, dS)
            same_node = bool(a.get("node")) and a.get("node") == b.get(
                "node"
            )  # review 低1: "跨台" only when the nodes differ
            nr = len(lowo) > 1
            for o in lowo:
                s = LOW_SAY.get(o, f"ΔE = {dE:+.6f}、ΔS = {dS:+.6f}：不定（报数）")
                if same_node:
                    s = s.replace("，跨台", "")
                out(
                    f"JOINT_41 TLOW-TC10 ΔE={dE:+.6f} ΔS={dS:+.6f} -> {o}{' (NEAR: both sides, 推断)' if nr else ''}: {U}{s}"
                )
            out(
                f"JOINT_41 fraction_high 61-70 (both > 10): TLOW {fmt(a.get('fh'), 6)} (置 0) / TC10 {fmt(b.get('fh'), 6)} (截到 10)；"
                + (
                    f"两臂同台（{a['node']}）"
                    if same_node
                    else "两臂不同台，要下结论须同台复跑"
                )
            )
    elif usable("low") and not usable("c10"):
        out(
            "JOINT_41 TC10 not usable: TLOW 只报对 T 的类，不写任何 H7 归因（READ §4.5）"
        )
    elif usable("c10") and res.get("low") is not None:
        out("JOINT_41 TLOW not usable: H7 本轮未检验（READ §4.5）")
    third = "lr" if br == "R" else "noclip"
    excl = not (res.get(third) is not None and not usable(third)) and br == "R"
    # §4.2 table (branch R) / the same table with "比值噪声在" (K) / prefixed (U)
    if usable("c10"):
        go = groups("c10")
        lo = lowo if lowo is not None else [None]
        nr = len(go) * len(lo) > 1
        for gc in go:
            for o in lo:
                if gc == "减弱":
                    s = "截断偏差参与上涨（H1）（推断，n=1）；§4.1 的句子另写"
                elif gc == "没变" and o == "无差别":
                    s = "不支持 IS 的截断与下尾是来源（推断，n=1）"
                    if excl:
                        s += "；在 H4 未检验的前提下，按排除法指向 H6（对 BF16 训练端 π 的 on-policy 梯度 / 前缀分布），或步长（看 TLR）"
                elif gc == "没变" and o in ("更快", "更慢"):
                    s = "截断不是来源；下尾的作用见 §4.1（推断，n=1）"
                elif gc == "更快":
                    s = "原来被截断的高权重 token 推涨（与 H1 方向相反，推断）"
                elif gc == "只报数":
                    s = "只报数，不进排除法"
                else:
                    s = (
                        "表中无此行（"
                        + ("TLOW 不可用 / 不定" if o in (None, "不定") else o)
                        + "）：只按 §3 单读"
                    )
                if br == "K":
                    s = "在有比值噪声时：" + s
                out(
                    f"JOINT TC10={gc} TLOW-vs-TC10={o or '-'}{' (NEAR: both sides, 推断)' if nr else ''}: {U}{s}"
                )
    if br == "R":
        if usable("lr"):
            row2 = usable("c10") and groups("c10") == ["没变"] and lowo == ["无差别"]
            for c in (res["lr"]["alt"] if res["lr"]["near"] else [res["lr"]["cls"]]):
                if res["lr"].get("disc"):
                    out(f"JOINT TLR={c} DISCORDANT: 只报数")
                    continue
                if c == "LINEAR" and row2:
                    out(
                        f"JOINT TLR={c}: 上涨是随 lr × 步数累积的偏差，来源不在 IS 截断与下尾；在 H4 未检验的前提下指向 H6（推断）"
                    )
                elif c == "NO_RISE_LR":
                    out(f"JOINT TLR={c}: 存在步长阈值；IS 截断与下尾的结论照上表")
                else:
                    out(
                        f"JOINT TLR={c}: 按 READ §3 单独写（{say('lr', c, {'E': res['lr']['E'], 'S': res['lr']['S']})}）"
                    )
    else:
        if usable("noclip"):
            for gc in groups("noclip"):
                if gc == "减弱":
                    s = "上涨要靠 clip 作用在比值噪声上（H3），比值噪声本身不够（推断，n=1），下一步 TSYM"
                elif gc in ("没变", "更快"):
                    s = "clip 不是必要的；比值噪声经乘性比值 r 或“IS 对 old 那一遍算”（H2）起作用（推断，n=1），下一步 P1-70"
                else:
                    s = "只报数"
                out(f"JOINT TNOCLIP={gc}: {U}{s}")
    if usable("c12") and usable("c10"):
        c12 = res["c12"]["alt"] if res["c12"]["near"] else [res["c12"]["cls"]]
        if "减弱" in groups("c10") and "RISE_FASTER" in c12:
            out(
                f"JOINT TC12: {U}TC10 减弱且 TC12 RISE_FASTER：截断偏差有剂量关系（推断，n=1）"
            )
        else:
            out(f"JOINT TC12={c12}: 与 TC10 联读无剂量结论")
    out(
        "NOTE 每臂 n=1：只写“支持 / 不支持（推断，n=1）”；NEAR / DISCORDANT 只写“倾向于”；不写“证实”“机制是”“主要来自”；跨台比较注明“跨台”（READ §6、§7）"
    )


# ---------------------------------------------------------------- references from the data (READ §0, PLAN §1)
def _val70():
    """Step-70 validation means of the five KL=0 100-step runs (k100-1..5) and the two T runs (T1, T2)."""
    try:
        k = [load(D / f"k100-{n}.log") for n in (1, 2, 3, 4, 5)]
        t = [load(D / f"T{n}.log") for n in (1, 2)]
        return st.mean(d["evals"][70][0] for d in k), st.mean(
            d["evals"][70][0] for d in t
        )
    # references unavailable: the VAL line then compares with READ's midpoints (BLE001)
    except Exception:  # noqa: BLE001
        return 0.7965, 0.7345


VAL70_K, VAL70_T = _val70()


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "report" and len(a) == 4:
        assert a[2] in STEPS, a
        print(f"# rep_tm.py report variant={a[2]} ({ARM[a[2]]}) run={a[3]} {a[1]}")
        report(a[3], load(a[1]), a[2])
    elif a and a[0] == "judge" and len(a) >= 3:
        ans = a[1]
        res = {}
        for spec in a[2:]:
            v, p = spec.split("=", 1)
            p, _, nd = p.partition("@")
            assert v in STEPS, spec
            print(f"# {ARM[v]} {p} machine={nd or '?'}")
            res[v] = report(Path(p).stem, load(p), v, tf=ans)
            res[v]["node"] = nd or None
        joint(ans, res)
    else:
        print(__doc__)
        sys.exit(2)
