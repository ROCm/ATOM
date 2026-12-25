# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# Kept as close as possible to the pinned script that produced the report (black formatting and the
# changes its docstring lists only), so these lint rules are not applied.
# ruff: noqa: PIE808, PLR0124, RUF046, RUF059, SIM115, UP031
"""Pre-registered comparison of AtomRL R1 (and R2) per-step reward with Miles' readings.

Python standard library only.  Deterministic (fixed bootstrap seed, no timestamps).

Notation: M_k = Miles step k (field 'snapped' of the --miles file, k = 0..80, written by extract_r3.py from the
Miles run; censored points -> missing);
A_k = AtomRL step k+1 value of --key (default reward/accuracy) from the trainer log; d_k = A_k - M_k.

  G0  Pearson(dA, dM) over the 80 first differences (differences touching a censored / missing point are
      dropped) >= 0.5.  Early stop (--early N): Pearson over the first N differences < 0.2 -> STOP.
  G1  mean d_k, moving-block bootstrap (block 5, 10,000 resamples, seed fixed) 90% percentile CI inside
      [-0.04, 0.04].
  G2  rise = mean(last 21) - mean(first 21); CI of rise_A - rise_M (= mean d over k=60..80 minus mean d over
      k=0..20) by the same bootstrap applied within each 21-step window, inside [-0.06, 0.06].
  G3  sd(d_k) <= 1.25 * sd(A1_k - A2_k) (A2 = R2).  Analytic reference sqrt(2)*sqrt(sum_i p_i(1-p_i)/(7*128))
      per-step mean (needs per-problem p_i: --phat JSON {"<atomrl step>": [p_1, ..., p_16]}; NA otherwise).
  Conclusion per the pre-registered plan.

Same computation as the pinned original (sha256 6c0f767b...); the CONCLUSION strings are translated to English and
two report-only lines no longer quote figures from the Miles docs.

Usage:
  compare.py --miles r3_as_miles_readings.json --a1 R1.log [--a2 R2.log] [--key reward/accuracy] [--phat p.json]
  compare.py --miles r3_as_miles_readings.json --a1 R1.log --early 10      # prints G0_EARLY ... verdict=STOP|GO
"""

import argparse
import json
import math
import random
import re
import sys

NSTEP = 81
SEED = 20261219
B = 10000
BLOCK = 5
ALPHA = 0.10
G0_MIN = 0.5
G0_EARLY_MIN = 0.2
G1_BOUND = 0.04
G2_BOUND = 0.06
G3_FACTOR = 1.25
WIN = 21
STEP_RE = re.compile(r"atomrl\.trainer\.callbacks: step=(\d+) ")
REPORT_KEYS = [
    "rollout_corr/kl",
    "mismatch/k3_kl",
    "mismatch/abs_diff",
    "actor/grad_norm",
    "response_length/mean",
    "response_length/clip_ratio",
    "prompt_length/mean",
    "reward/mean",
]


def parse_log(path, keys):
    """step -> {key: float}; conflicting duplicate step lines are an error."""
    out = {}
    dup = 0
    with open(path, "r", errors="replace") as f:
        for line in f:
            if "atomrl.trainer.callbacks: step=" not in line:
                continue
            m = STEP_RE.search(line)
            if not m:
                continue
            step = int(m.group(1))
            rec = {}
            for tok in line[m.start() :].split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    if k in keys:
                        try:
                            rec[k] = float(v)
                        except ValueError:
                            pass
            if step in out:
                dup += 1
                if out[step] != rec:
                    raise SystemExit(
                        "conflicting duplicate metrics for step %d in %s" % (step, path)
                    )
            out[step] = rec
    return out, dup


def series(log, key):
    """A_k = log step k+1."""
    return [log.get(k + 1, {}).get(key) for k in range(NSTEP)]


def mean(v):
    return sum(v) / len(v)


def sd(v):
    m = mean(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))


def pearson(x, y):
    n = len(x)
    if n < 3:
        return float("nan")
    mx, my = mean(x), mean(y)
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    if sxx == 0 or syy == 0:
        return float("nan")
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / math.sqrt(sxx * syy)


def diffs(a, m, lo=1, hi=NSTEP - 1):
    da, dm, used, dropped = [], [], [], []
    for k in range(lo, hi + 1):
        if None in (a[k], a[k - 1], m[k], m[k - 1]):
            dropped.append(k)
            continue
        da.append(a[k] - a[k - 1])
        dm.append(m[k] - m[k - 1])
        used.append(k)
    return da, dm, used, dropped


def mbb_indices(rng, lo, hi):
    """Moving-block bootstrap sample of positions lo..hi (inclusive): blocks of BLOCK consecutive positions."""
    n = hi - lo + 1
    starts = n - BLOCK + 1
    idx = []
    while len(idx) < n:
        s = lo + rng.randrange(starts)
        idx.extend(range(s, s + BLOCK))
    return idx[:n]


def pct_ci(stats):
    s = sorted(stats)
    lo = s[int(math.floor(ALPHA / 2 * len(s)))]
    hi = s[int(math.ceil((1 - ALPHA / 2) * len(s))) - 1]
    return lo, hi


def boot_mean(d, lo, hi, rng):
    stats = []
    for _ in range(B):
        v = [d[i] for i in mbb_indices(rng, lo, hi) if d[i] is not None]
        stats.append(mean(v) if v else float("nan"))
    return pct_ci([x for x in stats if x == x])


def boot_rise(d, rng):
    stats = []
    for _ in range(B):
        f = [d[i] for i in mbb_indices(rng, 0, WIN - 1) if d[i] is not None]
        l_ = [
            d[i] for i in mbb_indices(rng, NSTEP - WIN, NSTEP - 1) if d[i] is not None
        ]
        if f and l_:
            stats.append(mean(l_) - mean(f))
    return pct_ci(stats)


def fmt(x, nd=4):
    if x is None or (isinstance(x, float) and x != x):
        return "NA"
    return ("%." + str(nd) + "f") % x


def rng_range(log, key, steps):
    v = [log[s][key] for s in steps if s in log and key in log[s]]
    if not v:
        return "NA"
    return "%s..%s (median %s, n=%d)" % (
        fmt(min(v), 5),
        fmt(max(v), 5),
        fmt(sorted(v)[len(v) // 2], 5),
        len(v),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--miles", required=True)
    ap.add_argument("--a1", required=True, help="R1 trainer log")
    ap.add_argument("--a2", help="R2 trainer log (noise yardstick for G3)")
    ap.add_argument("--key", default="reward/accuracy")
    ap.add_argument(
        "--phat",
        help="JSON {atomrl_step: [p_hat per problem]} for the G3 analytic reference",
    )
    ap.add_argument(
        "--early", type=int, help="early-stop mode: use the first N differences only"
    )
    ap.add_argument("--label-a1", default="R1")
    ap.add_argument("--label-a2", default="R2")
    args = ap.parse_args()

    mr = json.load(open(args.miles))
    assert (
        mr.get("verdict") == "PASS"
    ), "Miles readings did not pass the extraction checks"
    steps = sorted(mr["steps"], key=lambda s: s["k"])
    assert [s["k"] for s in steps] == list(range(NSTEP))
    M = [None if s["censored"] else s["snapped"] for s in steps]
    cens = [s["k"] for s in steps if s["censored"]]

    keys = set([args.key] + REPORT_KEYS)
    log1, dup1 = parse_log(args.a1, keys)
    A1 = series(log1, args.key)
    miss1 = [k for k in range(NSTEP) if A1[k] is None]

    print(
        "inputs: miles=%s (png sha256 %s..., censored k=%s)"
        % (args.miles.split("/")[-1], mr["png_sha256"][:12], cens)
    )
    print(
        "        %s=%s: %d step lines (duplicates %d), key %s; A_k = step k+1; missing k=%s"
        % (args.label_a1, args.a1.split("/")[-1], len(log1), dup1, args.key, miss1)
    )

    if args.early is not None:
        n = args.early
        need = [k for k in range(0, n + 1) if A1[k] is None]
        if need:
            print(
                "G0_EARLY pearson=NA n=0 verdict=INSUFFICIENT need_atomrl_steps=%s"
                % ",".join(str(k + 1) for k in need)
            )
            sys.exit(3)
        da, dm, used, dropped = diffs(A1, M, 1, n)
        r = pearson(da, dm)
        verdict = "GO" if (r == r and r >= G0_EARLY_MIN) else "STOP"
        print(
            "G0_EARLY pearson=%s n=%d dropped=%s verdict=%s"
            % (fmt(r), len(used), ",".join(map(str, dropped)) or "-", verdict)
        )
        return

    rng_seed_note = "seed %d, %d resamples, block %d, %d%% percentile CI" % (
        SEED,
        B,
        BLOCK,
        int(100 * (1 - ALPHA)),
    )
    # ---- G0
    da, dm, used, dropped = diffs(A1, M)
    r0 = pearson(da, dm)
    g0 = r0 == r0 and r0 >= G0_MIN
    print(
        "\nG0 pearson(dA,dM)=%s over n=%d differences (dropped %d touching censored/missing: %s) -> %s (>= %.1f)"
        % (fmt(r0), len(used), len(dropped), dropped, "PASS" if g0 else "FAIL", G0_MIN)
    )
    da10, dm10, u10, dr10 = diffs(A1, M, 1, 10)
    print(
        "   first 10 differences: pearson=%s n=%d (early-stop rule < %.1f)"
        % (fmt(pearson(da10, dm10)), len(u10), G0_EARLY_MIN)
    )

    # ---- paired d
    d = [
        None if (A1[k] is None or M[k] is None) else A1[k] - M[k] for k in range(NSTEP)
    ]
    dv = [x for x in d if x is not None]
    nd = len(dv)
    # ---- G1
    g1_pt = mean(dv)
    g1_lo, g1_hi = boot_mean(d, 0, NSTEP - 1, random.Random(SEED))
    g1 = -G1_BOUND <= g1_lo and g1_hi <= G1_BOUND
    print(
        "G1 mean d=%s over n=%d paired steps; 90%% CI [%s, %s] (%s) -> %s (inside +-%.2f)"
        % (
            fmt(g1_pt),
            nd,
            fmt(g1_lo),
            fmt(g1_hi),
            rng_seed_note,
            "PASS" if g1 else "FAIL",
            G1_BOUND,
        )
    )
    # ---- G2
    F = [k for k in range(0, WIN) if d[k] is not None]
    L = [k for k in range(NSTEP - WIN, NSTEP) if d[k] is not None]
    riseA = mean([A1[k] for k in L]) - mean([A1[k] for k in F])
    riseM = mean([M[k] for k in L]) - mean([M[k] for k in F])
    g2_pt = riseA - riseM
    g2_lo, g2_hi = boot_rise(d, random.Random(SEED))
    g2 = -G2_BOUND <= g2_lo and g2_hi <= G2_BOUND
    print(
        "G2 rise A=%s M=%s (paired k: first %d of 0..20, last %d of 60..80); diff=%s 90%% CI [%s, %s] "
        "(block bootstrap within each window) -> %s (inside +-%.2f)"
        % (
            fmt(riseA),
            fmt(riseM),
            len(F),
            len(L),
            fmt(g2_pt),
            fmt(g2_lo),
            fmt(g2_hi),
            "PASS" if g2 else "FAIL",
            G2_BOUND,
        )
    )
    # ---- G3
    sd_d = sd(dv)
    g3 = None
    A2 = None
    log2 = {}
    if args.a2:
        log2, dup2 = parse_log(args.a2, keys)
        A2 = series(log2, args.key)
        miss2 = [k for k in range(NSTEP) if A2[k] is None]
        print(
            "        %s=%s: %d step lines (duplicates %d); missing k=%s"
            % (args.label_a2, args.a2.split("/")[-1], len(log2), dup2, miss2)
        )
        n12 = [
            A1[k] - A2[k]
            for k in range(NSTEP)
            if A1[k] is not None and A2[k] is not None
        ]
        sd12 = sd(n12)
        n12m = [
            A1[k] - A2[k]
            for k in range(NSTEP)
            if A1[k] is not None and A2[k] is not None and M[k] is not None
        ]
        g3 = sd_d <= G3_FACTOR * sd12
        print(
            "G3 sd(d)=%s (n=%d) vs 1.25*sd(A1-A2)=%s (sd=%s, n=%d; on Miles-paired k only: sd=%s, n=%d) -> %s"
            % (
                fmt(sd_d),
                nd,
                fmt(G3_FACTOR * sd12),
                fmt(sd12),
                len(n12),
                fmt(sd(n12m)),
                len(n12m),
                "PASS" if g3 else "FAIL",
            )
        )
    else:
        print("G3 sd(d)=%s (n=%d); sd(A1-A2) NA (no R2 log) -> NA" % (fmt(sd_d), nd))
    if args.phat:
        ph = json.load(open(args.phat))
        vals = []
        for st in sorted(ph, key=int):
            p = ph[st]
            vals.append(
                math.sqrt(2.0) * math.sqrt(sum(x * (1 - x) for x in p) / (7.0 * 128.0))
            )
        print(
            "   G3 analytic reference sqrt(2)*sqrt(sum p(1-p)/(7*128)) per-step mean = %s over %d steps "
            "(PLAN formula; a 16x8 mean has var sum p(1-p)/(7*256) with the 8/7 correction, i.e. the PLAN value "
            "is sqrt(2) larger: %s)"
            % (fmt(mean(vals)), len(vals), fmt(mean(vals) / math.sqrt(2.0)))
        )
    else:
        print(
            "   G3 analytic reference: NA (per-problem p_hat not available from the trainer log; pass --phat)"
        )

    # ---- report-only
    lv = [(A1[k], M[k]) for k in range(NSTEP) if d[k] is not None]
    print("\nreport-only:")
    print(
        "   pearson(A,M) levels over %d paired steps = %s; mean|d|=%s max|d|=%s sd(d)=%s"
        % (
            len(lv),
            fmt(pearson([a for a, _ in lv], [m for _, m in lv])),
            fmt(mean([abs(x) for x in dv])),
            fmt(max(abs(x) for x in dv)),
            fmt(sd_d),
        )
    )
    print(
        "   mean A k=0-4 %s, k=76-80 %s"
        % (
            fmt(mean([A1[k] for k in range(5) if A1[k] is not None])),
            fmt(
                mean([A1[k] for k in range(76, 81) if A1[k] is not None])
                if any(A1[k] is not None for k in range(76, 81))
                else None
            ),
        )
    )
    st1 = [k + 1 for k in range(NSTEP)]
    for key in REPORT_KEYS:
        print("   %s %-28s %s" % (args.label_a1, key, rng_range(log1, key, st1)))
    print(
        "   %s actor/grad_norm at step 1 = %s"
        % (args.label_a1, fmt(log1.get(1, {}).get("actor/grad_norm"), 5))
    )
    if A2 is not None:
        dA2, dM2, u2, dr2 = diffs(A2, M)
        dd1 = [
            A1[k] - A1[k - 1]
            for k in range(1, NSTEP)
            if None not in (A1[k], A1[k - 1], A2[k], A2[k - 1])
        ]
        dd2 = [
            A2[k] - A2[k - 1]
            for k in range(1, NSTEP)
            if None not in (A1[k], A1[k - 1], A2[k], A2[k - 1])
        ]
        print(
            "   pearson(dA1,dA2)=%s (n=%d) [self-pairing analogue of G0]; pearson(dA2,dM)=%s (n=%d)"
            % (fmt(pearson(dd1, dd2)), len(dd1), fmt(pearson(dA2, dM2)), len(u2))
        )
        d2 = [
            A2[k] - M[k] for k in range(NSTEP) if A2[k] is not None and M[k] is not None
        ]
        print(
            "   %s vs Miles: mean d=%s sd(d)=%s n=%d"
            % (args.label_a2, fmt(mean(d2)), fmt(sd(d2)), len(d2))
        )
        same = [s for s in range(1, NSTEP + 1) if s in log1 and s in log2]
        neq = [
            s
            for s in same
            if log1[s].get("prompt_length/mean") != log2[s].get("prompt_length/mean")
        ]
        print(
            "   same-problem-order sanity: prompt_length/mean equal at %d/%d common steps (differs at %s)"
            % (len(same) - len(neq), len(same), neq[:10])
        )

    # ---- conclusion
    fails = [n for n, ok in (("G1", g1), ("G2", g2), ("G3", g3)) if ok is False]
    nas = [n for n, ok in (("G3", g3),) if ok is None]
    prefix = "INCOMPLETE (A1 missing k=%s) " % miss1 if miss1 else ""
    if not g0:
        concl = (
            "G0 fails: no step-by-step pairing claim; only whether the curves are close"
        )
    elif not fails and not nas:
        concl = "G0-G3 all pass: same problems paired step by step, within noise"
    else:
        concl = "G0 passes: same problems paired, difference %s (90%% CI [%s, %s])" % (
            fmt(g1_pt, 3),
            fmt(g1_lo, 3),
            fmt(g1_hi, 3),
        )
        if fails:
            concl += ", outside noise; failed: %s" % ",".join(fails)
        if nas:
            concl += "; %s cannot be decided (NA), no within-noise claim" % ",".join(
                nas
            )
    print(
        "\nSUMMARY G0=%s(%s) G1=%s[%s,%s] G2=%s[%s,%s] G3=%s"
        % (
            "PASS" if g0 else "FAIL",
            fmt(r0, 3),
            "PASS" if g1 else "FAIL",
            fmt(g1_lo, 3),
            fmt(g1_hi, 3),
            "PASS" if g2 else "FAIL",
            fmt(g2_lo, 3),
            fmt(g2_hi, 3),
            {True: "PASS", False: "FAIL", None: "NA"}[g3],
        )
    )
    print("CONCLUSION %s%s" % (prefix, concl))


if __name__ == "__main__":
    main()
