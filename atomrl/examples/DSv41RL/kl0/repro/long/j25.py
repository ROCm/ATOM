# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""run25 per-run judge (CPU, with torch; after ../parity/tally.py <run> --steps 25 wrote checked-N.json).
  python3 -B j25.py <run dir> <k25|s25> [steps=25]  -> <run dir>/j25.json, last line `J25 <tag> kind=.. verdict=OK|FAIL ...`
Reads only: <run>/checked-{1..N}.json and validated.json (../parity/tally.py / review.py, unchanged), train.log (callbacks and [eval]
lines), trace/stepNN-rankRR.pt (for the probability differences), evid/ (k25: modules / x74 / c1 records).
Per step (all from the run's own records, nothing substituted):
  timing: timing_s/step (incl. eval), timing_s/testing (eval), step_excl_eval = step - testing, gen / old_log_prob /
          update_actor / update_weights; tokens: total_tokens (prompt + response), valid (response tokens);
  correctness: native rollout_corr/kl (k1), mismatch/k3_kl (k3), mismatch/abs_diff; per pair rollout_vs_old,
          rollout_vs_update, old_vs_update: k1, k3_raw, abs_max (max |d logprob|), bitwise_nonzero (from checked-N);
          max |exp(a) - exp(b)| (max prob diff, computed here from the trace in float64);
  learning: reward/accuracy, critic/score/mean, response_length/mean, actor/grad_norm, actor/entropy.
Validation: `[eval] step=0 acc=..` and `[eval] step=N acc=..` lines (n must be 1024 = 128 prompts x 8).
Summary: mean_excl_eval_s = mean over all N steps of step_excl_eval (eval excluded; the previous report's standard run,
  206.3 s, is this); also mean incl. eval, median of steps 2..N-1 (excl. eval), token/s/card = sum total_tokens /
  (8 x sum step_excl_eval) over steps 2..N and over 1..N.
Verdict: OK needs N steps with checked-N, both [eval] lines with n=1024, and for k25 additionally (KL=0 gate, every
  step): checked exact, native k1 = k3 = abs_diff = 0, all three pairs bitwise_nonzero = abs_max = 0, max prob diff
  = 0; train.log 8x `C37_MODULES rank=r ok=1`, 8x `X74 pid=.. first call`, no X74_SELFCHECK_REFUSED; evid
  params-stepNN-rankRR.json for every step and rank with success and x74.fp_ok true, x items and c1.launched growing
  every step on every rank, c1.late 0. s25: the same numbers are reported, no zero gate.
"""

import json
import math
import re
import statistics as st
import sys
from pathlib import Path

import torch

run, kind = Path(sys.argv[1]), sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 25
assert kind in ("k25", "s25"), kind
log = (run / "train.log").read_text(errors="replace")
bad = []


def callbacks():
    out = {}
    for m in re.finditer(r"trainer\.callbacks: step=(\d+) (.*)", log):
        kv = dict(t.split("=", 1) for t in m.group(2).split() if "=" in t)
        out.setdefault(int(m.group(1)), kv)
    return out


def f(kv, k):
    try:
        return float(kv[k])
    except (KeyError, ValueError):
        return None


cb = callbacks()
if sorted(cb) != list(range(1, N + 1)):
    bad.append(
        f"callback steps {sorted(cb)[:3]}..{sorted(cb)[-3:] if cb else []} != 1..{N}"
    )
evals = {}
for m in re.finditer(
    r"\[eval\] step=(\d+) acc=([0-9.]+) score_mean=(\S+) resp_len=(\S+) n=(\d+)(?: clip=(\S+))?",
    log,
):
    evals[int(m.group(1))] = {
        "acc": float(m.group(2)),
        "score_mean": float(m.group(3)),
        "resp_len": float(m.group(4)),
        "n": int(m.group(5)),
        "clip": float(m.group(6)) if m.group(6) else None,
    }
for s in (0, N):
    if s not in evals or evals[s]["n"] != 1024:
        bad.append(f"[eval] step={s} missing or n != 1024 ({evals.get(s)})")
PAIRS = (("rollout", "old"), ("rollout", "update"), ("old", "update"))


def prob_diff(step):
    mx = {f"{a}_vs_{b}": 0.0 for a, b in PAIRS}
    for r in range(8):
        d = torch.load(
            run / f"trace/step{step:02d}-rank{r:02d}.pt",
            weights_only=True,
            map_location="cpu",
            mmap=True,
        )
        for row in d["rows"]:
            m = row["mask"]
            for a, b in PAIRS:
                x = (
                    (row[a][m].double().exp() - row[b][m].double().exp())
                    .abs()
                    .max()
                    .item()
                )
                mx[f"{a}_vs_{b}"] = max(mx[f"{a}_vs_{b}"], x)
    return mx


steps = []
for i in range(1, N + 1):
    p = run / f"checked-{i}.json"
    if not p.exists():
        bad.append(f"checked-{i}.json missing")
        continue
    c = json.loads(p.read_text())
    kv = cb.get(i, {})
    nat = c["native"]
    testing = f(kv, "timing_s/testing") or 0.0
    rec = {
        "step": i,
        "step_s": nat["timing_s/step"],
        "testing_s": testing,
        "step_excl_eval_s": nat["timing_s/step"] - testing,
        "gen_s": nat["timing_s/gen"],
        "old_log_prob_s": nat["timing_s/old_log_prob"],
        "update_actor_s": nat["timing_s/update_actor"],
        "update_weights_s": nat["timing_s/update_weights"],
        "total_tokens": c["total_tokens"],
        "valid": c["valid"],
        "exact": c["exact"],
        "native_k1": nat["rollout_corr/kl"],
        "native_k3": nat["mismatch/k3_kl"],
        "native_abs_diff": nat["mismatch/abs_diff"],
        "pairs": {
            k: {
                q: c[k][q]
                for q in (
                    "k1",
                    "k3_raw",
                    "abs_max",
                    "abs_mean",
                    "bitwise_nonzero",
                    "nonzero",
                )
            }
            for k in ("rollout_vs_old", "rollout_vs_update", "old_vs_update")
        },
        "max_prob_diff": prob_diff(i),
        "reward_accuracy": f(kv, "reward/accuracy"),
        "score_mean": f(kv, "critic/score/mean"),
        "response_length_mean": f(kv, "response_length/mean"),
        "grad_norm": nat["actor/grad_norm"],
        "entropy": f(kv, "actor/entropy"),
    }
    steps.append(rec)
    if kind == "k25":
        z = (
            rec["exact"]
            and rec["native_k1"] == rec["native_k3"] == rec["native_abs_diff"] == 0
            and all(
                v["bitwise_nonzero"] == 0 and v["abs_max"] == 0
                for v in rec["pairs"].values()
            )
            and all(v == 0 for v in rec["max_prob_diff"].values())
        )
        if not z:
            bad.append(
                f"step {i} not exactly zero (k1 {rec['native_k1']} k3 {rec['native_k3']} "
                f"maxdp {max(rec['max_prob_diff'].values())})"
            )
    if testing > 1.0 and i != N:
        bad.append(f"step {i} has eval time {testing} (eval expected only at step {N})")

if kind == "k25":
    mods = len(set(re.findall(r"C37_MODULES rank=(\d+) ok=1", log)))
    x74 = len(re.findall(r"X74 pid=\d+ first call", log))
    if (
        mods != 8
        or x74 != 8
        or "X74_SELFCHECK_REFUSED" in log
        or re.search(r"C37_MODULES rank=\d+ ok=0", log)
    ):
        bad.append(
            f"K not engaged: modules ok {mods}/8, x74 first call {x74}/8, refused/ok=0 seen"
        )
    prev = {}
    for i in range(1, N + 1):
        for r in range(8):
            p = run / f"evid/params-step{i:02d}-rank{r:02d}.json"
            if not p.exists():
                bad.append(f"evid {p.name} missing")
                continue
            e = json.loads(p.read_text())
            x, c1 = e.get("x74") or {}, e.get("c1") or {}
            items = (x.get("x_items_fan1") or 0) + (x.get("x_items_fan3") or 0)
            if not (e.get("success") and x.get("fp_ok")) or c1.get("late", 1) != 0:
                bad.append(
                    f"evid step {i} rank {r}: success {e.get('success')} fp_ok {x.get('fp_ok')} late {c1.get('late')}"
                )
            if r in prev and not (
                items > prev[r][0] and c1.get("launched", 0) > prev[r][1]
            ):
                bad.append(f"evid step {i} rank {r}: x items / c1 launched not growing")
            prev[r] = (items, c1.get("launched", 0))

summary = {}
if len(steps) == N:
    ex = [s["step_excl_eval_s"] for s in steps]
    w = steps[1:]
    tok_w = sum(s["total_tokens"] for s in w)
    summary = {
        "mean_excl_eval_s": st.mean(ex),
        "mean_incl_eval_s": st.mean(s["step_s"] for s in steps),
        "median_2_to_last_minus_1_s": st.median(ex[1 : N - 1]),
        "step1_s": ex[0],
        "eval_s": {0: None, N: steps[-1]["testing_s"]},
        "tokens_per_s_per_card_2_to_N": tok_w
        / (8 * sum(s["step_excl_eval_s"] for s in w)),
        "tokens_per_s_per_card_1_to_N": sum(s["total_tokens"] for s in steps)
        / (8 * sum(ex)),
        "response_tokens_per_s_per_card_2_to_N": sum(s["valid"] for s in w)
        / (8 * sum(s["step_excl_eval_s"] for s in w)),
        "val_acc": {str(k): v["acc"] for k, v in sorted(evals.items())},
        "reward_accuracy": [s["reward_accuracy"] for s in steps],
        "all_exact": all(s["exact"] for s in steps),
        "max_abs_k1": max(abs(s["native_k1"]) for s in steps),
        "max_abs_k3": max(abs(s["native_k3"]) for s in steps),
        "max_prob_diff": max(max(s["max_prob_diff"].values()) for s in steps),
    }
    for k, v in summary.items():
        if isinstance(v, float) and not math.isfinite(v):
            bad.append(f"summary {k} not finite")
verdict = "OK" if not bad else "FAIL"
doc = {
    "run": run.name,
    "kind": kind,
    "steps_expected": N,
    "verdict": verdict,
    "bad": bad,
    "evals": evals,
    "summary": summary,
    "steps": steps,
}
out = run / "j25.json"
with out.with_suffix(".partial").open("w") as fh:
    json.dump(doc, fh, indent=1, default=str)
out.with_suffix(".partial").replace(out)
for s in steps:
    print(
        f"J25STEP {s['step']:2d} step {s['step_s']:.1f} eval {s['testing_s']:.1f} gen {s['gen_s']:.1f} "
        f"old {s['old_log_prob_s']:.1f} upd {s['update_actor_s']:.1f} sync {s['update_weights_s']:.1f} "
        f"tok {s['total_tokens']} k1 {s['native_k1']} k3 {s['native_k3']} maxdp {max(s['max_prob_diff'].values()):.3g} "
        f"acc {s['reward_accuracy']}"
    )
if summary:
    print(
        "J25SUM "
        + json.dumps(
            {k: v for k, v in summary.items() if k not in ("reward_accuracy",)},
            default=str,
        )
    )
print(
    f"J25 {run.name} kind={kind} verdict={verdict}"
    + ("" if not bad else " bad=" + "; ".join(bad[:8]))
)
sys.exit(0 if verdict == "OK" else 1)
