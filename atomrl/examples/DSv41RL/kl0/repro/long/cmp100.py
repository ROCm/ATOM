# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""run100 comparison of the 100-step runs (no torch; reads <result dir>/<run>/j100.json written by j100.py).
Derived from cmp25.py.
  python3 -I cmp100.py <result dir> --k k100-1[,..] --s s100-1[,..] [--selftest]
Pre-registered (written 2026-12-19 before any run100 run, unchanged after the first run):
 GATE (the only one): KL0 = every k100 run's j100 verdict OK (steps 1..100 each kept once, every audited step of every
   segment, kept or discarded, k1 = k3 = abs_diff = 0, three pairs bitwise 0, max prob diff 0, K engaged in every
   segment, 11 validations n = 1024, resume continuity). Exit code 0 iff KL0=OK.
 REPORT ONLY, NO GATE (with one run a config there is no run-to-run spread to set a limit from, and the 25-step
   k-vs-s reward gap (~1%, cmp25 REWARD=FAIL) is unexplained, see the report's section 5, so a limit chosen now would
   be a guess):
   - performance per run: mean over the 100 steps of step time minus its eval time, incl eval, median of steps
     2-99, token/s/card (steps 2-100); resumes and restart steps;
   - validation curve at steps 0, 10, .., 100: mean acc k100 vs s100, diff, and the one-evaluation binomial scale
     se = sqrt(pk(1-pk)/(1024 n_k) + ps(1-ps)/(1024 n_s)) (an upper bound of the sampling noise of fixed 128 prompts
     x 8, as in cmp25; it does not include run-to-run training randomness, so "beyond 2 se" is a pointer, not a
     verdict); also the improvement acc(g) - acc(0) per config;
   - reward curve: per 10-step window the mean reward/accuracy of k100 vs s100 (each step is a different set of 128
     prompts x 8, so a window mean has a scale of about sqrt(p(1-p)/1024/10) ~ 0.005 per run; printed as se_w; it
     leaves out the run-to-run spread, so it is a scale, not a limit), diff, diff / se_w; and the catch-up line: gap
     of windows 1-2 (the 25-step region) vs windows 8-10 (steps 71-100);
   - PROMPTS: at how many steps the k100 and s100 runs drew the same prompt set (checked-N prompt_digest; same data,
     shuffle seed 10086 and prompt cursor, so expected 100/100; the reward comparison is then paired by step).
Last line: CMP100 KL0=OK|FAIL (report only: val100 k-s .. [within|beyond] 2se; reward 71-100 k-s ..; reward 1-20 k-s ..).
"""

import argparse
import json
import math
import statistics as st
import sys
from pathlib import Path

N, VE = 100, 10


def load(d, tags):
    out = []
    for t in tags:
        p = d / t / "j100.json"
        out.append(
            json.loads(p.read_text())
            if p.exists()
            else {
                "run": t,
                "verdict": "MISSING",
                "summary": {},
                "evals": {},
                "steps": [],
                "segments": [],
            }
        )
    return out


def acc(r, g):
    e = r["evals"].get(str(g)) or r["evals"].get(g)
    return e["acc"] if e else None


def judge(K, S):
    lines, ok = [], {}
    for name, R in (("k100", K), ("s100", S)):
        for r in R:
            s = r["summary"]
            if s:
                lines.append(
                    f"PERF {name} {r['run']} mean_excl_eval {s['mean_excl_eval_s']:.2f} s "
                    f"incl_eval {s['mean_incl_eval_s']:.2f} "
                    f"median2-99 {s['median_2_to_last_minus_1_s']:.2f} tok/s/card {s['tokens_per_s_per_card_2_to_N']:.2f} "
                    f"segments {len(r.get('segments') or [])} resumed_from {s.get('resumed_from')} "
                    f"val {acc(r, 0)} -> {acc(r, N)} verdict {r['verdict']}"
                )
            else:
                lines.append(
                    f"PERF {name} {r['run']} no summary ({r['verdict']}{': ' + '; '.join(r.get('bad', [])[:3]) if r.get('bad') else ''})"
                )
    ok["KL0"] = "OK" if K and all(r["verdict"] == "OK" for r in K) else "FAIL"
    # validation curve (report only)
    rep = {}
    vk = [r for r in K if r["summary"]]
    vs = [r for r in S if r["summary"]]
    if vk and vs:
        lines.append(
            "VAL step   k100    s100    k-s     se    (k-s)/se  k_impr  s_impr"
        )
        for g in range(0, N + 1, VE):
            a = [acc(r, g) for r in vk if acc(r, g) is not None]
            b = [acc(r, g) for r in vs if acc(r, g) is not None]
            if not a or not b:
                lines.append(f"VAL {g:4d} missing")
                continue
            pk, ps = st.mean(a), st.mean(b)
            se = math.sqrt(
                pk * (1 - pk) / (1024 * len(a)) + ps * (1 - ps) / (1024 * len(b))
            )
            ik = st.mean(
                acc(r, g) - acc(r, 0)
                for r in vk
                if acc(r, g) is not None and acc(r, 0) is not None
            )
            is_ = st.mean(
                acc(r, g) - acc(r, 0)
                for r in vs
                if acc(r, g) is not None and acc(r, 0) is not None
            )
            lines.append(
                f"VAL {g:4d} {pk:.4f}  {ps:.4f}  {pk - ps:+.4f} {se:.4f} {(pk - ps) / se:+6.2f}  {ik:+.4f} {is_:+.4f}"
            )
            if g == N:
                rep["val100"] = (
                    f"{pk - ps:+.4f} {'within' if abs(pk - ps) <= 2 * se else 'beyond'} 2se"
                )
        # reward windows (report only)
        lines.append("REWARD window  k100    s100    k-s     se_w   (k-s)/se_w  rel%")
        wk = [r["summary"]["windows"] for r in vk]
        ws = [r["summary"]["windows"] for r in vs]
        gaps = []
        for i in range(N // VE):
            a, b = st.mean(w[i]["reward_accuracy"] for w in wk), st.mean(
                w[i]["reward_accuracy"] for w in ws
            )
            se_w = math.sqrt(
                a * (1 - a) / (1024 * VE * len(wk))
                + b * (1 - b) / (1024 * VE * len(ws))
            )
            gaps.append(a - b)
            lines.append(
                f"REWARD {i * VE + 1:3d}-{(i + 1) * VE:3d} {a:.4f}  {b:.4f}  {a - b:+.4f} {se_w:.4f} {(a - b) / se_w:+7.2f}  "
                f"{100 * (a / b - 1):+.2f}"
            )
        early, late = st.mean(gaps[:2]), st.mean(gaps[-3:])
        rep["reward_late"] = f"{late:+.4f}"
        rep["reward_early"] = f"{early:+.4f}"
        lines.append(
            f"REWARD catch-up (report only): k-s steps 1-20 {early:+.4f}, steps 71-100 {late:+.4f}; "
            f"{'gap smaller late' if abs(late) < abs(early) else 'gap not smaller late'} (run25 25-step gap: k25 0.5153 vs s25 ~0.526, about -1%)"
        )
        pd = [{x["step"]: x.get("prompt_digest") for x in r["steps"]} for r in vk + vs]
        same = sum(
            1
            for g in range(1, N + 1)
            if len({d.get(g) for d in pd}) == 1 and pd[0].get(g) is not None
        )
        lines.append(
            f"PROMPTS same prompt set in all {len(pd)} runs at {same}/{N} steps (report only)"
        )
        perf = [
            (r["summary"]["mean_excl_eval_s"], name)
            for name, R in (("k100", vk), ("s100", vs))
            for r in R
        ]
        lines.append(
            "PERFMEAN "
            + " ".join(
                f"{n}={st.mean(v for v, m in perf if m == n):.2f}s"
                for n in ("k100", "s100")
            )
        )
    else:
        lines.append(
            "VAL / REWARD not reported (needs >= 1 k100 and >= 1 s100 run with a summary)"
        )
    lines.append(
        f"CMP100 KL0={ok['KL0']} (report only: val100 k-s {rep.get('val100', 'NA')}; reward 71-100 k-s "
        f"{rep.get('reward_late', 'NA')}; reward 1-20 k-s {rep.get('reward_early', 'NA')})"
    )
    return lines, ok


def fake(tag, verdict, a0, a100, rew, slope, t):
    steps = [
        {
            "step": i + 1,
            "reward_accuracy": rew + slope * i,
            "step_s": t,
            "testing_s": 0.0,
            "prompt_digest": f"p{i + 1}",
        }
        for i in range(N)
    ]
    win = [
        {
            "steps": [i + 1, i + VE],
            "reward_accuracy": st.mean(s["reward_accuracy"] for s in steps[i : i + VE]),
        }
        for i in range(0, N, VE)
    ]
    ev = {str(g): {"acc": a0 + (a100 - a0) * g / N} for g in range(0, N + 1, VE)}
    return {
        "run": tag,
        "verdict": verdict,
        "evals": ev,
        "steps": steps,
        "segments": [{"name": tag}],
        "summary": {
            "mean_excl_eval_s": t,
            "mean_incl_eval_s": t + 7,
            "median_2_to_last_minus_1_s": t,
            "tokens_per_s_per_card_2_to_N": 900.0,
            "windows": win,
            "resumed_from": [],
        },
    }


def selftest():
    K = [fake("k100-a", "OK", 0.503, 0.70, 0.515, 0.002, 230)]
    S = [fake("s100-a", "OK", 0.504, 0.72, 0.526, 0.0019, 202)]
    cases = [
        ("k OK", K, S, {"KL0": "OK"}),
        ("k FAIL", [dict(K[0], verdict="FAIL")], S, {"KL0": "FAIL"}),
        (
            "k missing",
            [
                {
                    "run": "k100-a",
                    "verdict": "MISSING",
                    "summary": {},
                    "evals": {},
                    "steps": [],
                    "segments": [],
                }
            ],
            S,
            {"KL0": "FAIL"},
        ),
        ("no k runs", [], S, {"KL0": "FAIL"}),
        ("no s runs (reports NA, gate unaffected)", K, [], {"KL0": "OK"}),
    ]
    allok = True
    for name, k, s, want in cases:
        lines, got = judge(k, s)
        good = all(got[x] == y for x, y in want.items())
        allok &= good
        print(f"SELFTEST {name}: {got} {'ok' if good else 'WRONG'} | {lines[-1]}")
    lines, _ = judge(K, S)
    print("\n".join(lines))
    print("CMP100_SELFTEST_OK" if allok else "CMP100_SELFTEST_FAIL")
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
    sys.exit(0 if ok["KL0"] == "OK" else 1)
