# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Standard-config collapse study: judge (stdlib only), pre-registered before any arm ran and unchanged since.
Arms (variants of the standard 100-step config s100, the same data order as k100 / s100):
  T = s100 + token-level rollout importance sampling (rollout_is=token, cap 2), steps 1-70, then resumed to 100;
  F = s100 + force_on_policy_ratio=true (PPO ratio pinned to 1), steps 1-70, then resumed to 100.
In this repository the logs are kl0/repro/data/collapse/<run>.log (the lines parse() reads; callbacks reduced to the
keys this file and summn2.py use) and the reference CSVs data/collapse/cb-<run>.csv; run names: s100-1 / s100-2 /
k100-1 / k100-2 as in the 100-step comparison, T1 / T2 / F1 / F2 the two runs of each arm (-cont / -cont2: the resumed
segments, F1-cal: the two-step calibration resume). Original header follows.

  python3 -I cmpc.py arm <c70t|c70f> <cb.txt> [teardown 0|1]   validity gates of one arm + its readouts ("ARM .. verdict=VALID|INVALID")
  python3 -I cmpc.py judge <T cb.txt> <F cb.txt>                 per-arm class and the joint reading (needs both arms VALID)
  python3 -I cmpc.py selftest <kl0/repro/data/collapse>         known cases on the run100 logs (s100 x2, k100) and synthetic edits
<cb.txt> = a run's log: '## SEGMENT <dir> exit=<n> ...' headers, then that segment's train.log lines (callbacks,
[eval], the trainer's 'response positions are exactly 0.0' line, Traceback / ERROR); a later segment's step replaces an
earlier one's (a resumed run's re-run steps).
Rework 2026-12-19, before any arm ran: the has_ris gate is gone (the actor's INFO line never reaches
train.log; IS on is shown by rollout_corr/rollout_is_mean on every step, and that the weights enter the loss is read from
the code, not the log); slope 51-70 and the DELAYED class; joint wording "delayed >= ~25 steps", not "necessary".
Readouts, steps 61-70 unless named:
  P      primary: mean entropy. Arm T (and s100 / k100): actor/entropy. Arm F logs no entropy (the old-log-prob pass that
         computes it is skipped), so P = the proxy  A + B * mismatch/frac_abs_gt_0.1  (A, B below: least squares on
         s100-1 steps 1-70; on s100-2 steps 1-70 it is off by -0.003, residual sd 0.012).
  slope  least-squares slope per step of the same entropy series over steps 51-70 (F: the proxy, which is linear).
  class  P >= 0.33: DELAYED if slope <= -0.0025, else NO_COLLAPSE; COLLAPSE if P <= 0.26; PARTIAL between.
         (k100 0.402, any 20-step slope -0.0017..+0.0010; s100 0.189 / 0.192; the s100 curve delayed 25 steps reads
         P 0.337 / 0.352 with slope -0.0045 / -0.0042, so NO_COLLAPSE / DELAYED both mean "collapse delayed >= ~25 steps
         by step 70", not "no collapse"; an arm so classed is continued to step 100 before any conclusion.)
  D30    first step (5..70) whose trailing-5 mean of the same entropy series is < 0.30 (s100: 50 / 53; k100: none).
  second gn = mean actor/grad_norm, au = mean response_length/accuracy_unclipped. COL-like if gn >= 0.0055 and au <= 0.84;
         NO-like if gn <= 0.0047 and au >= 0.87; else MIXED. Disagreement with the class is printed as DISCORDANT (report only).
  report k3 median over 66-70, reward 61-70, validation accuracy at 0..70, T's rollout_is_mean, T's proxy-vs-measured P,
         the share of rollout logprobs rewritten (exactly 0.0 -> old; only with IS on, so T) and their mean there.
         T's mismatch/* and rollout_corr/kl are not on s100's basis (rewritten positions; rollout_corr/kl = rollout - old).
         F's P within 0.03 of a band is flagged: "inferred" only, unless calibrated by a 1-2 step resume that logs entropy.
"""

import re
import statistics as st
import sys
from pathlib import Path

PA, PB = -0.2822254483089996, 5.08108104649928
P_NO, P_COL = 0.33, 0.26
SLOPE_DELAYED = -0.0025
NEAR = 0.03
RW_RE = re.compile(
    r"rollout_log_probs: (\d+) of (\d+) response positions are exactly 0\.0; substituted old_log_probs \(mean (\S+) there"
)
GN_COL, AU_COL, GN_NO, AU_NO = 0.0055, 0.84, 0.0047, 0.87
STEPS = 70
LR = 3e-05
# prompt_length/{mean,max,min} of steps 1..70, the same in s100-1, s100-2 and k100-1 (seed 10086 order);
# read from data/collapse/cb-s100-1.csv.
REF = Path(__file__).resolve().parent.parent / "data" / "collapse" / "cb-s100-1.csv"


def load_ref():
    import csv

    # one-shot open, closed as the expression ends (SIM115)
    rows = list(csv.DictReader(open(REF)))  # noqa: SIM115
    return {
        int(r["step"]): tuple(
            float(r[f"prompt_length/{k}"]) for k in ("mean", "max", "min")
        )
        for r in rows
    }


def parse(text):
    segs, steps, evals, rw, tb = [], {}, {}, [], 0
    for ln in text.splitlines():
        if ln.startswith("## SEGMENT "):
            p = ln.split()
            segs.append({"name": p[2], "exit": p[3] if len(p) > 3 else "exit=none"})
            continue
        if ln.startswith("DISTURBED_TOTAL "):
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
            steps[int(kv["step"])] = kv
        elif "[eval] step=" in ln:
            m = re.search(r"\[eval\] step=(\d+) acc=([0-9.]+).* n=(\d+)", ln)
            if m:
                evals[int(m.group(1))] = (float(m.group(2)), int(m.group(3)))
        elif "response positions are exactly 0.0" in ln:
            m = RW_RE.search(ln)
            if m:
                rw.append((int(m.group(1)), int(m.group(2)), float(m.group(3))))
        if "Traceback" in ln or "] ERROR" in ln:
            tb += 1
    return {"segs": segs, "steps": steps, "evals": evals, "tb": tb, "rw": rw}


def series(d, key):
    return [
        d["steps"][s].get(key) if s in d["steps"] else None for s in range(1, STEPS + 1)
    ]


def ent_series(d, proxy):
    if proxy:
        return [
            None if f is None else PA + PB * f
            for f in series(d, "mismatch/frac_abs_gt_0.1")
        ]
    return series(d, "actor/entropy")


def mean_w(x, lo, hi):
    v = [x[i - 1] for i in range(lo, hi + 1)]
    return None if any(a is None for a in v) else st.mean(v)


def slope_w(x, lo, hi):
    v = [x[i - 1] for i in range(lo, hi + 1)]
    if any(a is None for a in v):
        return None
    xs = list(range(lo, hi + 1))
    mx, my = st.mean(xs), st.mean(v)
    return sum((a - mx) * (b - my) for a, b in zip(xs, v)) / sum(
        (a - mx) ** 2 for a in xs
    )


def classify(P, sl):
    if P is None:
        return None
    if P >= P_NO:
        return (
            None
            if sl is None
            else ("DELAYED" if sl <= SLOPE_DELAYED else "NO_COLLAPSE")
        )
    return "COLLAPSE" if P <= P_COL else "PARTIAL"


def readouts(d, proxy):
    e = ent_series(d, proxy)
    P = mean_w(e, 61, 70)
    d30 = None
    for s in range(5, STEPS + 1):
        w = e[s - 5 : s]
        if all(a is not None for a in w) and st.mean(w) < 0.30:
            d30 = s
            break
    gn, au = mean_w(series(d, "actor/grad_norm"), 61, 70), mean_w(
        series(d, "response_length/accuracy_unclipped"), 61, 70
    )
    k3 = series(d, "mismatch/k3_kl")[65:70]
    sl = slope_w(e, 51, 70)
    cls = classify(P, sl)
    sec = (
        None
        if gn is None or au is None
        else (
            "COL-like"
            if gn >= GN_COL and au <= AU_COL
            else "NO-like" if gn <= GN_NO and au >= AU_NO else "MIXED"
        )
    )
    disc = (
        cls in ("NO_COLLAPSE", "COLLAPSE")
        and sec != {"NO_COLLAPSE": "NO-like", "COLLAPSE": "COL-like"}[cls]
    )
    n0, nt = sum(a for a, _, _ in d["rw"]), sum(b for _, b, _ in d["rw"])
    r = {
        "P": P,
        "sl": sl,
        "cls": cls,
        "d30": d30,
        "gn": gn,
        "au": au,
        "sec": sec,
        "disc": disc,
        "k3med": None if any(a is None for a in k3) else st.median(k3),
        "rew": mean_w(series(d, "reward/accuracy"), 61, 70),
        "val": " ".join(
            f"{g}:{d['evals'][g][0]:.4f}" if g in d["evals"] else f"{g}:-"
            for g in range(0, STEPS + 1, 10)
        ),
        "P_proxy": mean_w(ent_series(d, True), 61, 70),
        "P_meas": mean_w(ent_series(d, False), 61, 70),
        "ris": mean_w(series(d, "rollout_corr/rollout_is_mean"), 1, STEPS),
        "rw": (
            len(d["rw"]),
            n0,
            nt,
            None if not n0 else sum(a * m for a, _, m in d["rw"]) / n0,
        ),
        "near": proxy and P is not None and min(abs(P - P_NO), abs(P - P_COL)) <= NEAR,
    }
    return r


def fmt(r):
    f = lambda v, p=4: "-" if v is None else f"{v:.{p}f}"
    k, n0, nt, m0 = r["rw"]
    rw = f"lines={k} rewritten={n0}/{nt}" + (
        f" ({n0 / nt:.3g}) mean_there={m0:.4g}" if nt else ""
    )
    return (
        f"P={f(r['P'])} slope51-70={f(r['sl'], 5)} class={r['cls']}"
        f"{' F_NEAR_BAND(inferred-only-unless-calibrated)' if r['near'] else ''} D30={r['d30'] or 'none'} gn61-70={f(r['gn'], 5)} acc_unc61-70={f(r['au'])} "
        f"second={r['sec']}{' DISCORDANT' if r['disc'] else ''} k3med66-70={f(r['k3med'], 5)} reward61-70={f(r['rew'])} "
        f"P_measured={f(r['P_meas'])} P_proxy={f(r['P_proxy'])} rollout_is_mean1-70={f(r['ris'])} "
        f"rollout_lp_0.0[{rw}] val[{r['val']}]"
    )


def gates(kind, d, teardown, ref):
    bad = []
    if sorted(d["steps"]) != list(range(1, STEPS + 1)):
        ks = sorted(d["steps"])
        bad.append(f"G1 steps {ks[:1]}..{ks[-1:]} n={len(ks)} != 1..{STEPS}")
    ev = [g for g in range(0, STEPS + 1, 10) if d["evals"].get(g, (0, 0))[1] != 1024]
    if ev:
        bad.append(f"G2 evaluations missing / n != 1024 at {ev}")
    lr = [s for s, kv in d["steps"].items() if abs(kv.get("actor/lr", -1) - LR) > 1e-12]
    if lr:
        bad.append(f"G3 lr != 3e-5 at {lr[:5]}")
    pr = [
        s
        for s, kv in d["steps"].items()
        if s in ref
        and tuple(kv.get(f"prompt_length/{k}") for k in ("mean", "max", "min"))
        != ref[s]
    ]
    if pr:
        bad.append(f"G4 prompt set differs from s100 at {pr[:5]}")
    miss = [
        s
        for s, kv in d["steps"].items()
        if "mismatch/k3_kl" not in kv or kv.get("mismatch/frac_abs_gt_0.1", 0) <= 0
    ]
    if miss:
        bad.append(f"G6 mismatch metrics missing at {miss[:5]}")
    if kind == "c70t":
        # IS on = rollout_is_mean logged on every step (the metric exists only when rollout_is is set). That the weights
        # enter the loss is read from the code (23fa51dc9: rl_trainer.py:6582-6615 -> batch rollout_is_weights ->
        # megatron_base_engine.py:954,972 -> loss_functions.py:253-254), not from the log: the actor's has_ris INFO line
        # does not reach train.log (0 hits in either s100 log), so it is not gated.
        x = [
            s
            for s, kv in d["steps"].items()
            if not (0 < kv.get("rollout_corr/rollout_is_mean", -1) <= 2.0)
        ]
        if x:
            bad.append(
                f"G5t rollout_corr/rollout_is_mean missing / outside (0, 2] at {x[:5]}"
            )
        x = [
            s
            for s, kv in d["steps"].items()
            if "actor/entropy" not in kv or kv.get("pg_clipfrac", 0) <= 0
        ]
        if x:
            bad.append(
                f"G5t no entropy or pg_clipfrac == 0 (old-log-prob pass missing) at {x[:5]}"
            )
    elif kind == "c70f":
        x = [
            s
            for s, kv in d["steps"].items()
            if kv.get("pg_clipfrac", -1) != 0 or kv.get("actor/ppo_kl", -1) != 0
        ]
        if x:
            bad.append(f"G5f pg_clipfrac / ppo_kl != 0 (switch not active) at {x[:5]}")
        x = [s for s, kv in d["steps"].items() if "rollout_corr/rollout_is_mean" in kv]
        if x:
            bad.append(f"G5f rollout IS active at {x[:5]}")
    else:
        bad.append(f"kind {kind}")
    last = d["segs"][-1]["exit"] if d["segs"] else "exit=none"
    if not teardown and last != "exit=0":
        bad.append(f"G7 last segment {last}")
    if teardown and last == "exit=0":
        bad.append("G7 teardown=1 but the last segment exited 0")
    return bad


def arm(kind, path, teardown=False, ref=None):
    d = parse(Path(path).read_text())
    bad = gates(kind, d, teardown, ref or load_ref())
    r = readouts(d, proxy=(kind == "c70f"))
    name = d["segs"][0]["name"] if d["segs"] else "?"
    note = (
        (
            " | note: T is token-level IS only; its mismatch/* and rollout_corr/kl are not on s100's basis"
            " (0.0 rollout logprobs rewritten to old; rollout_corr/kl = rollout - old)"
        )
        if kind == "c70t"
        else ""
    )
    line = (
        f"ARM {name} kind={kind} verdict={'INVALID' if bad else 'VALID'} segments={len(d['segs'])} tracebacks={d['tb']} "
        f"| {fmt(r)}" + note + (f" | failed: {'; '.join(bad)}" if bad else "")
    )
    return line, bad, r


HELD = (
    "NO_COLLAPSE",
    "DELAYED",
)  # P >= 0.33 at steps 61-70: the collapse is delayed >= ~25 steps (the slope tells which)
GROUP = {"NO_COLLAPSE": "held", "DELAYED": "held", "COLLAPSE": "col"}
FINAL = (
    "not final: an arm read NO_COLLAPSE or DELAYED is continued from its step-70 checkpoint to step 100 and compared "
    "with k100 steps 91-100 (0.378); the joint reading is made only with k100-2"
)
JOINT = {
    (
        "held",
        "col",
    ): "H_MIS: token-level IS on the train-rollout mismatch delays the collapse by >= ~25 steps (to step 70); "
    "removing the ratio noise does not. Limited to the part of the mismatch token-level IS corrects "
    "(the prefix / sequence-level shift is untouched by T)",
    (
        "col",
        "held",
    ): "H_RATIO: removing the training-side ratio noise (old != update, with clip / dual-clip) delays the "
    "collapse by >= ~25 steps; token-level IS does not -> the part of the mismatch token-level IS "
    "corrects is not what drives it (the prefix / sequence-level mismatch is not tested by T)",
    (
        "col",
        "col",
    ): "NEITHER: neither single removal delays the collapse. Readings: (a) redundant causation -- the mismatch "
    "and the ratio noise each alone suffice to cause the collapse, so removing one changes nothing; "
    "(b) training-path gradient numerics or the inference config; (c) k100 not collapsing by chance "
    "(k100b decides). Next: the T+F combined arm",
    (
        "held",
        "held",
    ): "BOTH: each removal alone delays the collapse by >= ~25 steps (they may act together, or each "
    "only slows it); the slopes and the step-100 continuations tell which",
}


def judge(tp, fp):
    out, ok = [], True
    rs = {}
    for kind, p in (("c70t", tp), ("c70f", fp)):
        line, bad, r = arm(kind, p)
        out.append(line)
        ok &= not bad
        rs[kind] = r
    if not ok:
        out.append("JUDGE INVALID: an arm failed its gates; no reading")
        return out
    ct, cf = rs["c70t"]["cls"], rs["c70f"]["cls"]
    reading = JOINT.get(
        (GROUP.get(ct), GROUP.get(cf)),
        f"PARTIAL: T={ct} F={cf}; an arm between the bands only delays / weakens the collapse "
        f"(D30 T={rs['c70t']['d30'] or 'none'} F={rs['c70f']['d30'] or 'none'}, s100 50 / 53): report as partial contribution",
    )
    sl = lambda r: "-" if r["sl"] is None else f"{r['sl']:+.5f}"
    out.append(
        f"JUDGE T={ct} F={cf} (slope51-70 T={sl(rs['c70t'])} F={sl(rs['c70f'])}; DELAYED = still falling at an s-like "
        f"slope <= {SLOPE_DELAYED}) -> {reading}"
        + (
            "; F's P is within 0.03 of a band: inferred only unless calibrated"
            if rs["c70f"]["near"]
            else ""
        )
        + (
            f"; {FINAL}"
            if ct in HELD or cf in HELD
            else "; joint reading only with k100-2"
        )
    )
    return out


def selftest(result_dir):
    import csv

    rd = Path(result_dir)
    ref = load_ref()
    fails = []

    def logtext(tag, n=STEPS):
        lines = [
            l
            for l in (rd / f"{tag}.log").read_text().splitlines()
            if (
                "callbacks: step=" in l
                and int(re.search(r"step=(\d+)", l).group(1)) <= n
            )
            or ("[eval] step=" in l and int(re.search(r"step=(\d+)", l).group(1)) <= n)
        ]
        seen, uniq = set(), []
        for l in lines:  # the events copies carry each [eval] line twice
            if l not in seen:
                seen.add(l)
                uniq.append(l)
        return [f"## SEGMENT {tag} exit=0 disturbed=0"] + uniq

    def edit(lines, fn):
        out = []
        for l in lines:
            if "callbacks: step=" in l:
                s = int(re.search(r"step=(\d+)", l).group(1))
                l = fn(s, l)
            out.append(l)
        return out

    def setv(l, k, v):
        if f" {k}=" in l:
            return re.sub(rf" {re.escape(k)}=[^ ]+", f" {k}={v}", l)
        return l + f" {k}={v}"

    def drop(l, k):
        return re.sub(rf" {re.escape(k)}=[^ ]+", "", l)

    import tempfile

    tmp = Path(tempfile.mkdtemp(prefix="cmpc-selftest-"))

    def run(name, lines, kind, want_valid, want_cls, proxy=None):
        p = tmp / f"{name}.txt"
        p.write_text("\n".join(lines) + "\n")
        _line, bad, r = arm(kind, p, ref=ref)
        if proxy is not None:
            r = readouts(parse(p.read_text()), proxy)
        ok = (not bad) == want_valid and r["cls"] == want_cls
        print(
            f"{'PASS' if ok else 'FAIL'} {name}: want valid={want_valid} class={want_cls}; got valid={not bad} class={r['cls']} "
            f"P={r['P']:.4f} D30={r['d30']} second={r['sec']}{' DISCORDANT' if r['disc'] else ''}"
            + (f" | {'; '.join(bad)}" if bad else "")
        )
        if not ok:
            fails.append(name)
        return p

    s1001, s1002, k = logtext("s100-1"), logtext("s100-2"), logtext("k100-1")
    # 1. the real runs, measured entropy, as they are: no arm switch -> INVALID for both kinds; classes from the data
    run("s100-1-as-T", s1001, "c70t", False, "COLLAPSE")
    run("s100-2-as-T", s1002, "c70t", False, "COLLAPSE")
    run("k100-as-T", k, "c70t", False, "NO_COLLAPSE")
    run("s100-1-as-F", s1001, "c70f", False, "COLLAPSE")  # F reads the proxy
    run("s100-2-as-F", s1002, "c70f", False, "COLLAPSE")
    # 2. synthetic valid arms built from the s100 logs
    # T as it really logs: s100's lines + rollout_is_mean on every step, no has_ris line (none reaches train.log)
    tval = edit(s1001, lambda s, l: setv(l, "rollout_corr/rollout_is_mean", "0.995"))
    assert not any("has_ris" in l for l in tval)
    run("T-valid-s100-1", tval, "c70t", True, "COLLAPSE")
    fval = edit(
        s1002,
        lambda s, l: drop(
            drop(
                setv(setv(l, "pg_clipfrac", "0"), "actor/ppo_kl", "0"), "actor/entropy"
            ),
            "entropy",
        ),
    )
    run("F-valid-s100-2", fval, "c70f", True, "COLLAPSE")
    # k-like entropy written into a valid T arm -> NO_COLLAPSE; and F with k-like proxy (frac set so that proxy = k entropy)
    kent = {
        int(r["step"]): float(r["actor/entropy"])
        # one-shot open, closed as the expression ends (SIM115)
        for r in csv.DictReader(open(REF.parent / "cb-k100-1.csv"))  # noqa: SIM115
    }
    tno = edit(tval, lambda s, l: setv(l, "actor/entropy", f"{kent[s]:.6f}"))
    tno = edit(
        tno,
        lambda s, l: setv(
            setv(l, "actor/grad_norm", "0.0037"),
            "response_length/accuracy_unclipped",
            "0.9",
        ),
    )
    run("T-valid-k-like", tno, "c70t", True, "NO_COLLAPSE")
    fno = edit(
        fval,
        lambda s, l: setv(l, "mismatch/frac_abs_gt_0.1", f"{(kent[s] - PA) / PB:.6f}"),
    )
    run("F-valid-k-like", fno, "c70f", True, "NO_COLLAPSE")
    tmid = edit(tval, lambda s, l: setv(l, "actor/entropy", "0.295") if s > 60 else l)
    run("T-valid-mid", tmid, "c70t", True, "PARTIAL")
    # DELAYED: the s100 curve delayed 25 steps (P ~0.337 / proxy, slope ~-0.0045) is not NO_COLLAPSE
    ent2 = {
        # one-shot open, closed as the expression ends (SIM115)
        int(r["step"]): float(r["actor/entropy"])
        for r in csv.DictReader(open(REF))  # noqa: SIM115
    }
    fr3 = {
        int(r["step"]): float(r["mismatch/frac_abs_gt_0.1"])
        # one-shot open, closed as the expression ends (SIM115)
        for r in csv.DictReader(open(REF.parent / "cb-s100-2.csv"))  # noqa: SIM115
    }
    tdel = edit(
        tval, lambda s, l: setv(l, "actor/entropy", f"{ent2[max(1, s - 25)]:.6f}")
    )
    run("T-valid-s100-1-delayed25", tdel, "c70t", True, "DELAYED")
    fdel = edit(
        fval,
        lambda s, l: setv(l, "mismatch/frac_abs_gt_0.1", f"{fr3[max(1, s - 25)]:.6f}"),
    )
    run("F-valid-s100-2-delayed25", fdel, "c70f", True, "DELAYED")
    for sl, want in (
        ("-0.0026", "DELAYED"),
        ("-0.0024", "NO_COLLAPSE"),
    ):  # the slope band, P ~0.387
        run(
            f"T-slope{sl}",
            edit(
                tval,
                lambda s, l: (
                    # the closure runs within this iteration (B023)
                    setv(
                        l,
                        "actor/entropy",
                        f"{0.40 + float(sl) * (s - 60.5):.6f}",  # noqa: B023
                    )
                    if s > 50
                    else l
                ),
            ),
            "c70t",
            True,
            want,
        )
    # boundary cases: P exactly on the bands (T); nearest 6-decimal frac inside / outside (F); D30 at 0.30
    for v, want in (
        ("0.33", "NO_COLLAPSE"),
        ("0.329999", "PARTIAL"),
        ("0.26", "COLLAPSE"),
        ("0.260001", "PARTIAL"),
    ):
        run(
            f"T-P-{v}",
            # the closure runs within this iteration (B023)
            edit(
                tval,
                lambda s, l: setv(l, "actor/entropy", v) if s > 60 else l,  # noqa: B023
            ),
            "c70t",
            True,
            want,
        )
    import math

    for P, inside, want in (
        (0.33, math.ceil, "NO_COLLAPSE"),
        (0.33, math.floor, "PARTIAL"),
        (0.26, math.floor, "COLLAPSE"),
        (0.26, math.ceil, "PARTIAL"),
    ):
        fv = f"{inside((P - PA) / PB * 1e6) / 1e6:.6f}"
        run(
            f"F-P-{P}-frac{fv}",
            edit(
                fval,
                # the closure runs within this iteration (B023)
                lambda s, l: (
                    setv(l, "mismatch/frac_abs_gt_0.1", fv)  # noqa: B023
                    if s > 60
                    else l
                ),
            ),
            "c70f",
            True,
            want,
        )
    d30 = readouts(
        parse(
            "\n".join(
                edit(
                    tval,
                    lambda s, l: (
                        setv(l, "actor/entropy", "0.30") if 46 <= s <= 50 else l
                    ),
                )
            )
        ),
        False,
    )["d30"]
    print(
        f"{'PASS' if d30 == 51 else 'FAIL'} D30 with steps 46-50 = 0.30 exactly: {d30} (want 51; 0.30 is not < 0.30)"
    )
    if d30 != 51:
        fails.append("d30-boundary")
    # rewritten rollout logprobs: the trainer's INFO line, summed over lines
    rwl = (
        "2026-12-19 x INFO atomrl.rollout_correction: rollout_log_probs: {} of {} response positions are exactly 0.0; "
        "substituted old_log_probs (mean {} there -- near 0 means the token really was certain, large means a reporting gap)"
    )
    trw = (
        tval[:3]
        + [rwl.format(30, 120000, "-0.01"), rwl.format(10, 80000, "-0.05")]
        + tval[3:]
    )
    run("T-rewritten-lines", trw, "c70t", True, "COLLAPSE")
    rr = readouts(parse("\n".join(trw)), False)["rw"]
    ok = rr[:3] == (2, 40, 200000) and abs(rr[3] - (-0.02)) < 1e-12
    print(f"{'PASS' if ok else 'FAIL'} rewritten share parsed: {rr}")
    if not ok:
        fails.append("rewritten")
    # 3. gate failures
    run(
        "T-missing-step",
        [l for l in tval if " step=37 " not in l],
        "c70t",
        False,
        "COLLAPSE",
    )
    run(
        "T-no-is-metric",
        edit(
            tval, lambda s, l: drop(l, "rollout_corr/rollout_is_mean") if s == 12 else l
        ),
        "c70t",
        False,
        "COLLAPSE",
    )
    run(
        "F-clipfrac",
        edit(fval, lambda s, l: setv(l, "pg_clipfrac", "0.001") if s == 5 else l),
        "c70f",
        False,
        "COLLAPSE",
    )
    run(
        "F-prompt-differs",
        edit(fval, lambda s, l: setv(l, "prompt_length/max", "999") if s == 9 else l),
        "c70f",
        False,
        "COLLAPSE",
    )
    run(
        "F-exit-1",
        [fval[0].replace("exit=0", "exit=1")] + fval[1:],
        "c70f",
        False,
        "COLLAPSE",
    )
    run(
        "F-eval-missing",
        [l for l in fval if "[eval] step=40 " not in l],
        "c70f",
        False,
        "COLLAPSE",
    )
    # resumed: segment 2 repeats steps 31-40 with other values; the later ones must win
    seg1 = [fval[0].replace("exit=0", "exit=1")] + [
        l
        for l in fval[1:]
        if not re.search(r"(callbacks: |\[eval\] )step=(4\d|5\d|6\d|70)\b", l)
    ]
    seg2 = ["## SEGMENT F-x/r1 exit=0 disturbed=0"] + [
        l
        for l in fval[1:]
        if re.search(r"(callbacks: |\[eval\] )step=(3[1-9]|40|4\d|5\d|6\d|70)\b", l)
    ]
    run("F-resumed", seg1 + seg2, "c70f", True, "COLLAPSE")
    # 4. proxy check on the real s100 (P_proxy close to the measured P) and the joint readings
    for tag, lines in (("s100-1", s1001), ("s100-2", s1002)):
        r = readouts(parse("\n".join(lines)), False)
        ok = abs(r["P_meas"] - r["P_proxy"]) < 0.03
        print(
            f"{'PASS' if ok else 'FAIL'} proxy {tag}: measured {r['P_meas']:.4f} proxy {r['P_proxy']:.4f}"
        )
        if not ok:
            fails.append("proxy " + tag)
    pt, pf = tmp / "T-valid-s100-1.txt", tmp / "F-valid-s100-2.txt"
    for a, b, want in (
        (tmp / "T-valid-k-like.txt", pf, ("H_MIS", "not final", "token-level")),
        (tmp / "T-valid-s100-1-delayed25.txt", pf, ("T=DELAYED", "H_MIS", "not final")),
        (pt, tmp / "F-valid-k-like.txt", ("H_RATIO", "token-level", "not final")),
        (
            pt,
            pf,
            ("NEITHER", "redundant", "each alone suffice", "T+F combined", "k100b"),
        ),
        (
            tmp / "T-valid-k-like.txt",
            tmp / "F-valid-s100-2-delayed25.txt",
            ("BOTH", "F=DELAYED", "not final"),
        ),
        (tmp / "T-valid-mid.txt", pf, ("PARTIAL",)),
        (tmp / "T-missing-step.txt", pf, ("JUDGE INVALID",)),
    ):
        last = judge(a, b)[-1]
        ok = all(w in last for w in want) and "necessary" not in last
        print(f"{'PASS' if ok else 'FAIL'} judge {a.stem} + {b.stem}: {last[:150]}")
        if not ok:
            fails.append(f"judge {a.stem}+{b.stem}")
    # 5. the proxy constants reproduce from the pinned data
    # one-shot open, closed as the expression ends (SIM115)
    rows = list(csv.DictReader(open(REF)))[:70]  # noqa: SIM115
    x = [float(r["mismatch/frac_abs_gt_0.1"]) for r in rows]
    y = [float(r["actor/entropy"]) for r in rows]
    mx, my = st.mean(x), st.mean(y)
    b = sum((p - mx) * (q - my) for p, q in zip(x, y)) / sum((p - mx) ** 2 for p in x)
    ok = abs(b - PB) < 1e-9 and abs(my - b * mx - PA) < 1e-9
    print(
        f"{'PASS' if ok else 'FAIL'} proxy constants from data: A={my - b * mx!r} B={b!r}"
    )
    if not ok:
        fails.append("constants")
    print("CMPC_SELFTEST " + ("OK" if not fails else f"FAIL {fails}"))
    return not fails


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "arm":
        line, bad, _ = arm(
            sys.argv[2], sys.argv[3], len(sys.argv) > 4 and sys.argv[4] == "1"
        )
        print(line)
        sys.exit(1 if bad else 0)
    elif mode == "judge":
        print("\n".join(judge(sys.argv[2], sys.argv[3])))
    elif mode == "selftest":
        sys.exit(0 if selftest(sys.argv[2]) else 1)
    else:
        sys.exit(2)
