# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""run25 comparison across runs (no torch; reads <result dir>/<run>/j25.json written by j25.py).
  python3 -I cmp25.py <result dir> --k k25-1,k25-2,k25-3 --s s25-1,s25-2,s25-3 [--selftest]
Pre-registered (written before any run):
 (2) performance, per k25 run and mean over k25 runs: mean of the 25 steps' step time minus the step's eval time
     (the previous report's standard run, 206.3 s, is this number); also the median of steps 2-24 and token/s/card
     (steps 2-25, eval excluded). Same numbers for s25. Report only, no gate.
 (3) correctness:
   a. KL=0: every k25 run's j25 verdict OK (25 steps, each k1 = k3 = abs_diff = 0, three pairs bitwise 0, max prob
      diff 0, K engaged) -> KL0_OK;
   b. validation accuracy (128 prompts x 8, the previous report's held-out set; v2, fixed before the first run):
      the gate is the IMPROVEMENT d = acc(step 25) - acc(step 0) of each run, k25 against s25 (same held-out set,
      same evaluation, same step-0 model). sigma_d = one run's noise of d = max(binomial
      sqrt(p0(1-p0)/1024 + p25(1-p25)/1024) at the pooled step-0 / step-25 accuracies of all runs, the sample sd of
      d over the runs of each config separately (largest one; only configs with >= 2 runs)). VAL=OK if
      |mean d_k - mean d_s| <= 2 sigma_d sqrt(1/n_k + 1/n_s). Report only (not in VAL): step 0 and step 25
      separately, k25 vs s25 (same limit with the one-evaluation sigma; "within" / "OUTSIDE" printed); historical
      standard 51.2 -> 67.5% (the previous report's standard run, older code). The binomial term is an upper bound of one evaluation's
      sampling noise (the 128 prompts are fixed: sum p_i(1-p_i)/(8*128^2) <= p(1-p)/1024); the run sd adds the
      training-path randomness; with < 2 runs per config only the binomial term is used and that is printed;
   c. reward curve (reward/accuracy per step): envelope = per-step [min, max] over the s25 runs; report the number of
      steps where the k25 mean lies outside; within spread if the k25 runs' 25-step mean reward accuracy lies in
      [min - r, max + r] of the s25 runs' 25-step means, r = max - min of those (n_s >= 2; else not judged).
Last line: CMP25 KL0=OK|FAIL VAL=OK|FAIL|NA REWARD=OK|FAIL|NA (report only: step0 within|OUTSIDE step25 ..); exit 0
only if KL0, VAL and REWARD are all OK. v1 -> v2 (before any run): v1 also gated step 0, step 25 and an
absolute step-25 accuracy; v2 gates only the improvement, so a k25 step-0 or step-25 shift with the same improvement is
OUTSIDE in the report line but not a FAIL."""

import argparse
import json
import math
import statistics as st
import sys
from pathlib import Path

HIST = (0.5117, 0.6748)


def load(d, tags):
    out = []
    for t in tags:
        p = d / t / "j25.json"
        out.append(
            json.loads(p.read_text())
            if p.exists()
            else {
                "run": t,
                "verdict": "MISSING",
                "summary": {},
                "evals": {},
                "steps": [],
            }
        )
    return out


def acc(r, s):
    e = r["evals"].get(str(s)) or r["evals"].get(s)
    return e["acc"] if e else None


def judge(K, S):
    lines, ok = [], {}
    for name, R in (("k25", K), ("s25", S)):
        for r in R:
            s = r["summary"]
            if s:
                lines.append(
                    f"PERF {name} {r['run']} mean_excl_eval {s['mean_excl_eval_s']:.2f} s "
                    f"incl_eval {s['mean_incl_eval_s']:.2f} "
                    f"median2-24 {s['median_2_to_last_minus_1_s']:.2f} tok/s/card {s['tokens_per_s_per_card_2_to_N']:.2f} "
                    f"val {acc(r, 0)} -> {acc(r, 25)} verdict {r['verdict']}"
                )
            else:
                lines.append(f"PERF {name} {r['run']} no summary ({r['verdict']})")
        m = [r["summary"]["mean_excl_eval_s"] for r in R if r["summary"]]
        if m:
            lines.append(
                f"PERFMEAN {name} n={len(m)} mean_excl_eval {st.mean(m):.2f} s range {min(m):.2f}-{max(m):.2f}"
            )
    ok["KL0"] = "OK" if K and all(r["verdict"] == "OK" for r in K) else "FAIL"
    # validation: gate = improvement d = acc25 - acc0, k25 vs s25; the rest is report only
    a = {
        (n, st_): [
            acc(r, st_) for r in R if acc(r, 0) is not None and acc(r, 25) is not None
        ]
        for n, R in (("k", K), ("s", S))
        for st_ in (0, 25)
    }
    if a[("k", 0)] and a[("s", 0)]:
        nk, ns = len(a[("k", 0)]), len(a[("s", 0)])
        d = {n: [y - x for x, y in zip(a[(n, 0)], a[(n, 25)])] for n in "ks"}
        p0 = st.mean(a[("k", 0)] + a[("s", 0)])
        p25 = st.mean(a[("k", 25)] + a[("s", 25)])
        binom_d = math.sqrt(p0 * (1 - p0) / 1024 + p25 * (1 - p25) / 1024)
        sds = [st.stdev(d[n]) for n in "ks" if len(d[n]) >= 2]
        sig_d = max([binom_d] + sds)
        lim = 2 * sig_d * math.sqrt(1 / nk + 1 / ns)
        dd = st.mean(d["k"]) - st.mean(d["s"])
        good = abs(dd) <= lim
        lines.append(
            f"VAL gate improvement (step 25 - step 0): k25 {st.mean(d['k']):+.4f} (n={nk}) s25 {st.mean(d['s']):+.4f} "
            f"(n={ns}) diff {dd:+.4f} limit {lim:.4f} -> {'within' if good else 'OUTSIDE'}; sigma_d {sig_d:.4f} "
            f"(binomial {binom_d:.4f}, run sd {[round(x, 4) for x in sds] or 'n/a (<2 runs per config)'})"
        )
        for s_ in (0, 25):
            p = p0 if s_ == 0 else p25
            sig1 = max(
                [math.sqrt(p * (1 - p) / 1024)]
                + [st.stdev(a[(n, s_)]) for n in "ks" if len(a[(n, s_)]) >= 2]
            )
            l1 = 2 * sig1 * math.sqrt(1 / nk + 1 / ns)
            d1 = st.mean(a[("k", s_)]) - st.mean(a[("s", s_)])
            ok[f"val{s_}"] = "within" if abs(d1) <= l1 else "OUTSIDE"
            lines.append(
                f"VAL report step {s_}: k25 {st.mean(a[('k', s_)]):.4f} s25 {st.mean(a[('s', s_)]):.4f} diff {d1:+.4f} "
                f"limit {l1:.4f} -> {'within' if abs(d1) <= l1 else 'OUTSIDE'} (report only)"
            )
        lines.append(
            f"VAL report (report only): k25 {st.mean(a[('k', 0)]):.4f} -> {st.mean(a[('k', 25)]):.4f} "
            f"(d {st.mean(d['k']):+.4f}); s25 {st.mean(a[('s', 0)]):.4f} -> {st.mean(a[('s', 25)]):.4f} "
            f"(d {st.mean(d['s']):+.4f}); historical standard (previous report) {HIST[0]} -> {HIST[1]}"
        )
        ok["VAL"] = "OK" if good else "FAIL"
    else:
        ok["VAL"] = "NA"
        lines.append(
            "VAL missing evaluations (needs step 0 and step 25 of >= 1 k25 and >= 1 s25 run)"
        )
    # reward curve
    ks = [r for r in K if r["steps"]]
    ss = [r for r in S if r["steps"]]
    if ks and len(ss) >= 2:
        n = min(len(r["steps"]) for r in ks + ss)
        out = 0
        for i in range(n):
            km = st.mean(r["steps"][i]["reward_accuracy"] for r in ks)
            sv = [r["steps"][i]["reward_accuracy"] for r in ss]
            out += not (min(sv) <= km <= max(sv))
        mk = st.mean(st.mean(x["reward_accuracy"] for x in r["steps"][:n]) for r in ks)
        ms = [st.mean(x["reward_accuracy"] for x in r["steps"][:n]) for r in ss]
        rr = max(ms) - min(ms)
        good = min(ms) - rr <= mk <= max(ms) + rr
        lines.append(
            f"REWARD steps outside the s25 per-step envelope: {out}/{n}; 25-step mean k25 {mk:.4f} vs s25 "
            f"{[round(x, 4) for x in ms]} (band {min(ms) - rr:.4f}-{max(ms) + rr:.4f}) -> {'within' if good else 'OUTSIDE'}"
        )
        ok["REWARD"] = "OK" if good else "FAIL"
    else:
        ok["REWARD"] = "NA"
        lines.append("REWARD not judged (needs k25 runs and >= 2 s25 runs)")
    rep = f" (report only: step0 {ok.get('val0', 'NA')} step25 {ok.get('val25', 'NA')})"
    lines.append(f"CMP25 KL0={ok['KL0']} VAL={ok['VAL']} REWARD={ok['REWARD']}{rep}")
    return lines, ok


def fake(tag, verdict, a0, a25, rew, t):
    steps = [
        {"reward_accuracy": rew + 0.01 * i, "step_s": t, "testing_s": 0.0}
        for i in range(25)
    ]
    return {
        "run": tag,
        "verdict": verdict,
        "evals": {"0": {"acc": a0}, "25": {"acc": a25}},
        "steps": steps,
        "summary": {
            "mean_excl_eval_s": t,
            "mean_incl_eval_s": t + 2,
            "median_2_to_last_minus_1_s": t,
            "tokens_per_s_per_card_2_to_N": 900.0,
        },
    }


def selftest():
    K = [
        fake("k25-a", "OK", 0.512, 0.675, 0.40, 241),
        fake("k25-b", "OK", 0.51, 0.67, 0.41, 242),
    ]
    S = [
        fake("s25-a", "OK", 0.513, 0.672, 0.40, 217),
        fake("s25-b", "OK", 0.509, 0.68, 0.42, 218),
    ]
    # the same improvement on a held-out set ~8 points harder for both configs: absolute accuracy is report only -> VAL OK
    Kh = [
        fake("k25-a", "OK", 0.43, 0.60, 0.40, 241),
        fake("k25-b", "OK", 0.435, 0.59, 0.41, 242),
    ]
    Sh = [
        fake("s25-a", "OK", 0.432, 0.597, 0.40, 217),
        fake("s25-b", "OK", 0.428, 0.60, 0.42, 218),
    ]
    cases = [
        ("all ok", K, S, {"KL0": "OK", "VAL": "OK", "REWARD": "OK"}),
        ("k fail", [dict(K[0], verdict="FAIL")] + K[1:], S, {"KL0": "FAIL"}),
        (
            "val off (improvement 0.04 vs 0.165)",
            [fake("k25-a", "OK", 0.512, 0.55, 0.40, 241)],
            S,
            {"VAL": "FAIL"},
        ),
        (
            "val off, both k25 runs (improvement 0.10 vs 0.165)",
            [
                fake("k25-a", "OK", 0.512, 0.61, 0.40, 241),
                fake("k25-b", "OK", 0.51, 0.612, 0.41, 242),
            ],
            S,
            {"VAL": "FAIL"},
        ),
        (
            "harder set (absolute accuracy report only)",
            Kh,
            Sh,
            {"KL0": "OK", "VAL": "OK", "REWARD": "OK"},
        ),
        (
            "step-0 shift with the same improvement (step report only)",
            [
                fake("k25-a", "OK", 0.48, 0.643, 0.40, 241),
                fake("k25-b", "OK", 0.478, 0.638, 0.41, 242),
            ],
            S,
            {"VAL": "OK"},
        ),
        (
            "missing step-25 eval",
            [dict(K[0], evals={"0": {"acc": 0.51}})],
            S,
            {"VAL": "NA"},
        ),
        (
            "reward off",
            [fake("k25-a", "OK", 0.512, 0.675, 0.70, 241)],
            S,
            {"REWARD": "FAIL"},
        ),
        ("one s25", K, S[:1], {"VAL": "OK", "REWARD": "NA"}),
    ]
    allok = True
    for name, k, s, want in cases:
        _, got = judge(k, s)
        good = all(got[x] == y for x, y in want.items())
        allok &= good
        print(f"SELFTEST {name}: {got} {'ok' if good else 'WRONG'}")
    print("CMP25_SELFTEST_OK" if allok else "CMP25_SELFTEST_FAIL")
    return allok


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("result", type=Path, nargs="?")
    p.add_argument("--k", default="")
    p.add_argument("--s", default="")
    p.add_argument("--selftest", action="store_true")
    a = p.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    lines, ok = judge(
        load(a.result, [t for t in a.k.split(",") if t]),
        load(a.result, [t for t in a.s.split(",") if t]),
    )
    print("\n".join(lines))
    sys.exit(0 if all(ok[x] == "OK" for x in ("KL0", "VAL", "REWARD")) else 1)
