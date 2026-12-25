# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""run100 per-run judge (CPU, with torch; after ../parity/tally.py --steps 100, or tally.py per segment of a
resumed run, wrote checked-N.json). Derived from j25.py: same per-step record and K checks, generalised to
100 steps, validation every 10 steps, and the segments of a resumed run.
  python3 -B j100.py <run dir> <k100|s100> [steps=100] [val_every=10] [--teardown]
  --teardown (only when all steps ran and the exit / teardown failed): the last segment's exit is
     recorded (teardown_exit) instead of failing the verdict; every other gate is unchanged.
     -> <run dir>/j100.json, last line `J100 <tag> kind=.. verdict=OK|FAIL segs=.. ...`
Segments: <run> (attempt 0) and <run>/r1, <run>/r2 if resumed; each has train.log, checked-<i>.json (local i),
trace/step<i>-rank<r>.pt, evid/ (k100). offset = 0 for <run>, else from the segment's `Ray resume complete. Next
training log will be global_step=<g>` line (g - 1). A segment's step i is global step offset + i.
Kept steps: segment j keeps global steps offset_j+1 .. offset_{j+1} (the next segment's resume step), the last one
  up to its end; steps a crashed segment ran after its last checkpoint are "discarded" (run again by the next).
Reads only the runs' own records (nothing substituted): callbacks lines, `[eval] step=..` lines, checked-N.json
(../parity/tally.py / review.py, unchanged), validated.json, trace (max prob diff in float64), evid (k100).
Per step (as j25): timing step / testing / step_excl_eval, gen / old_log_prob / update_actor / update_weights; tokens;
  native k1 / k3 / abs_diff; per pair k1, k3_raw, abs_max, bitwise_nonzero; max |exp(a) - exp(b)|; reward/accuracy,
  critic/score/mean, response_length/mean, grad_norm, entropy; plus seg, kept, global step.
Verdict OK needs:
  - global steps 1..N each kept exactly once (segments contiguous: offset_{j+1} a multiple of val_every, > 0, and
    offset_j <= offset_{j+1} <= last step segment j finished; a resumed attempt that died before its resume completed
    and ran no step is listed as empty and skipped); last segment exit=0;
  - every audited step (kept or discarded) has checked-<i>.json; validated.json of every segment;
  - validation at 0 and every val_every steps (11 for 100 / 10), n = 1024, each taken from the segment that keeps that
    step (step 0 from the first); eval time > 1 s only on steps that are multiples of val_every;
  - resume continuity: every kept step's prompt set distinct (prompt_digest); every discarded step's prompt set ==
    the kept step's of the same global number (the checkpoint's prompt cursor, rl_trainer _keep_resumed_cursor);
  - k100 (KL=0 gate) on EVERY audited step, kept or discarded: exact, native k1 = k3 = abs_diff = 0, three pairs
    bitwise_nonzero = abs_max = 0, max prob diff = 0; per segment train.log 8x `C37_MODULES rank=r ok=1`, 8x
    `X74 pid=.. first call`, no X74_SELFCHECK_REFUSED / ok=0; evid params-step<i>-rank<r>.json for every local step
    and rank with success and x74.fp_ok, c1.late 0, x items and c1.launched growing within the segment.
  s100: the same numbers, no zero gate.
Summary (kept steps): mean_excl_eval_s = mean over steps 1..N of step_excl_eval; mean incl eval; median of steps
  2..N-1; token/s/card (2..N, 1..N); per window of val_every steps: mean reward/accuracy, mean step_excl_eval, mean
  response length; validation curve {0, 10, .., 100}; restart steps (first step of each resumed segment).
"""

import json
import math
import re
import statistics as st
import sys
from pathlib import Path

import torch

TEARDOWN = "--teardown" in sys.argv[1:]
ARGS = [a for a in sys.argv[1:] if a != "--teardown"]
run, kind = Path(ARGS[0]), ARGS[1]
N = int(ARGS[2]) if len(ARGS) > 2 else 100
VE = int(ARGS[3]) if len(ARGS) > 3 else 10
assert kind in ("k100", "s100"), kind
bad = []
PAIRS = (("rollout", "old"), ("rollout", "update"), ("old", "update"))


def f(kv, k):
    try:
        return float(kv[k])
    except (KeyError, ValueError):
        return None


def prob_diff(seg, step):
    mx = {f"{a}_vs_{b}": 0.0 for a, b in PAIRS}
    for r in range(8):
        d = torch.load(
            seg / f"trace/step{step:02d}-rank{r:02d}.pt",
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


segs = [run] + [run / f"r{n}" for n in (1, 2) if (run / f"r{n}").is_dir()]
S = []
for j, seg in enumerate(segs):
    log = (seg / "train.log").read_text(errors="replace")
    res = re.findall(
        r"Ray resume complete\. Next training log will be global_step=(\d+)", log
    )
    off = int(res[-1]) - 1 if res else 0
    cb = {}
    for m in re.finditer(r"trainer\.callbacks: step=(\d+) (.*)", log):
        cb.setdefault(
            int(m.group(1)),
            dict(t.split("=", 1) for t in m.group(2).split() if "=" in t),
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
    n = len(cb)
    if (j == 0) != (not res) and not (j and not res and n == 0):
        bad.append(f"segment {seg.name}: resume line {'present' if res else 'missing'}")
    if j and not res and n == 0 and (seg / "exit").exists() and len(segs) > j + 1:
        # a resumed attempt that died before its resume completed (its audit is empty): nothing ran
        S.append(
            {
                "seg": seg,
                "name": str(seg.relative_to(run.parent)),
                "empty": True,
                "exit": (seg / "exit").read_text().strip(),
            }
        )
        continue
    if sorted(cb) != list(range(off + 1, off + n + 1)):
        bad.append(
            f"segment {seg.name}: callback steps {sorted(cb)[:3]}..{sorted(cb)[-3:]} not {off + 1}..{off + n}"
        )
    if not (seg / "validated.json").exists():
        bad.append(f"segment {seg.name}: validated.json missing")
    S.append(
        {
            "seg": seg,
            "name": str(seg.relative_to(run.parent)),
            "log": log,
            "off": off,
            "n": n,
            "cb": cb,
            "evals": evals,
            "exit": (
                (seg / "exit").read_text().strip() if (seg / "exit").exists() else None
            ),
        }
    )
empty = [s["name"] for s in S if s.get("empty")]
S = [s for s in S if not s.get("empty")]
for j in range(len(S)):
    s = S[j]
    s["keep_to"] = S[j + 1]["off"] if j + 1 < len(S) else s["off"] + s["n"]
    if j + 1 < len(S):
        o = S[j + 1]["off"]
        if not (o > 0 and o % VE == 0 and s["off"] <= o <= s["off"] + s["n"]):
            bad.append(
                f"segment {S[j + 1]['name']} resumes from {o}, but {s['name']} ran {s['off'] + 1}..{s['off'] + s['n']}"
            )
teardown_exit = None
if TEARDOWN:
    teardown_exit = S[-1]["exit"]
    if teardown_exit == "exit=0":
        bad.append("--teardown given but the last segment exit is exit=0")
elif S[-1]["exit"] != "exit=0":
    bad.append(f"last segment exit {S[-1]['exit']}")
if S[-1]["keep_to"] != N:
    bad.append(f"last segment ends at step {S[-1]['keep_to']}, not {N}")

steps, discarded = {}, []
for s in S:
    seg = s["seg"]
    for i in range(1, s["n"] + 1):
        g = s["off"] + i
        kept = g <= s["keep_to"]
        p = seg / f"checked-{i}.json"
        if not p.exists():
            bad.append(f"{s['name']} checked-{i}.json (global {g}) missing")
            continue
        c = json.loads(p.read_text())
        kv = s["cb"].get(g, {})
        nat = c["native"]
        testing = f(kv, "timing_s/testing") or 0.0
        rec = {
            "step": g,
            "seg": s["name"],
            "local": i,
            "kept": kept,
            "restart": (i == 1 and s["off"] > 0),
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
            "prompt_digest": c["prompt_digest"],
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
            "max_prob_diff": prob_diff(seg, i),
            "reward_accuracy": f(kv, "reward/accuracy"),
            "score_mean": f(kv, "critic/score/mean"),
            "response_length_mean": f(kv, "response_length/mean"),
            "grad_norm": nat["actor/grad_norm"],
            "entropy": f(kv, "actor/entropy"),
        }
        if kind == "k100":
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
                    f"step {g} ({s['name']} local {i}) not exactly zero (k1 {rec['native_k1']} k3 {rec['native_k3']} "
                    f"maxdp {max(rec['max_prob_diff'].values())})"
                )
        if testing > 1.0 and g % VE:
            bad.append(
                f"step {g} has eval time {testing} (eval expected only every {VE} steps)"
            )
        if kept:
            if g in steps:
                bad.append(f"step {g} kept twice")
            steps[g] = rec
        else:
            discarded.append(rec)
    if kind == "k100" and s["n"] > 0:
        log = s["log"]
        mods = len(set(re.findall(r"C37_MODULES rank=(\d+) ok=1", log)))
        x74 = len(re.findall(r"X74 pid=\d+ first call", log))
        if (
            mods != 8
            or x74 != 8
            or "X74_SELFCHECK_REFUSED" in log
            or re.search(r"C37_MODULES rank=\d+ ok=0", log)
        ):
            bad.append(
                f"{s['name']}: K not engaged: modules ok {mods}/8, x74 first call {x74}/8, refused/ok=0 seen"
            )
        prev = {}
        for i in range(1, s["n"] + 1):
            for r in range(8):
                p = seg / f"evid/params-step{i:02d}-rank{r:02d}.json"
                if not p.exists():
                    bad.append(f"{s['name']} evid {p.name} missing")
                    continue
                e = json.loads(p.read_text())
                x, c1 = e.get("x74") or {}, e.get("c1") or {}
                items = (x.get("x_items_fan1") or 0) + (x.get("x_items_fan3") or 0)
                if not (e.get("success") and x.get("fp_ok")) or c1.get("late", 1) != 0:
                    bad.append(
                        f"{s['name']} evid step {i} rank {r}: success {e.get('success')} fp_ok {x.get('fp_ok')} late {c1.get('late')}"
                    )
                if r in prev and not (
                    items > prev[r][0] and c1.get("launched", 0) > prev[r][1]
                ):
                    bad.append(
                        f"{s['name']} evid step {i} rank {r}: x items / c1 launched not growing"
                    )
                prev[r] = (items, c1.get("launched", 0))
if sorted(steps) != list(range(1, N + 1)):
    miss = sorted(set(range(1, N + 1)) - set(steps))
    bad.append(
        f"kept steps miss {miss[:5]}{'..' if len(miss) > 5 else ''} ({len(miss)})"
    )
# validation: step 0 from the first segment, step g from the segment that keeps g
evals = {}
if 0 in S[0]["evals"]:
    evals[0] = dict(S[0]["evals"][0], seg=S[0]["name"])
for g in range(VE, N + 1, VE):
    owner = next((s for s in S if s["off"] < g <= s["keep_to"]), None)
    if owner is not None and g in owner["evals"]:
        evals[g] = dict(owner["evals"][g], seg=owner["name"])
for g in range(0, N + 1, VE):
    if g not in evals or evals[g]["n"] != 1024:
        bad.append(f"[eval] step={g} missing or n != 1024 ({evals.get(g)})")
# resume continuity
dig = [steps[g]["prompt_digest"] for g in sorted(steps)]
if len(set(dig)) != len(dig):
    bad.append(f"kept steps share prompt sets ({len(dig) - len(set(dig))} repeats)")
cont = []
for d in discarded:
    k = steps.get(d["step"])
    same = k is not None and k["prompt_digest"] == d["prompt_digest"]
    cont.append(
        {
            "step": d["step"],
            "discarded_in": d["seg"],
            "kept_in": k and k["seg"],
            "same_prompts": same,
        }
    )
    if not same:
        bad.append(
            f"step {d['step']}: prompts of the discarded run ({d['seg']}) != the kept run's"
        )

summary = {}
if sorted(steps) == list(range(1, N + 1)):
    K = [steps[g] for g in range(1, N + 1)]
    ex = [s["step_excl_eval_s"] for s in K]
    w = K[1:]
    win = []
    for a in range(0, N, VE):
        part = K[a : a + VE]
        win.append(
            {
                "steps": [a + 1, a + VE],
                "reward_accuracy": st.mean(s["reward_accuracy"] for s in part),
                "step_excl_eval_s": st.mean(s["step_excl_eval_s"] for s in part),
                "response_length_mean": st.mean(
                    s["response_length_mean"] for s in part
                ),
                "val_acc_end": evals.get(a + VE, {}).get("acc"),
            }
        )
    summary = {
        "mean_excl_eval_s": st.mean(ex),
        "mean_incl_eval_s": st.mean(s["step_s"] for s in K),
        "median_2_to_last_minus_1_s": st.median(ex[1 : N - 1]),
        "step1_s": ex[0],
        "eval_s": {g: steps[g]["testing_s"] for g in range(VE, N + 1, VE)},
        "tokens_per_s_per_card_2_to_N": sum(s["total_tokens"] for s in w)
        / (8 * sum(s["step_excl_eval_s"] for s in w)),
        "tokens_per_s_per_card_1_to_N": sum(s["total_tokens"] for s in K)
        / (8 * sum(ex)),
        "response_tokens_per_s_per_card_2_to_N": sum(s["valid"] for s in w)
        / (8 * sum(s["step_excl_eval_s"] for s in w)),
        "val_acc": {str(k): v["acc"] for k, v in sorted(evals.items())},
        "reward_accuracy": [s["reward_accuracy"] for s in K],
        "windows": win,
        "restart_steps": [s["step"] for s in K if s["restart"]],
        "resumed_from": [s["off"] for s in S[1:]],
        "discarded_steps": [d["step"] for d in discarded],
        "continuity": cont,
        "all_exact": all(s["exact"] for s in K + discarded),
        "max_abs_k1": max(abs(s["native_k1"]) for s in K + discarded),
        "max_abs_k3": max(abs(s["native_k3"]) for s in K + discarded),
        "max_prob_diff": max(max(s["max_prob_diff"].values()) for s in K + discarded),
    }
    for k, v in summary.items():
        if isinstance(v, float) and not math.isfinite(v):
            bad.append(f"summary {k} not finite")
verdict = "OK" if not bad else "FAIL"
doc = {
    "run": run.name,
    "kind": kind,
    "steps_expected": N,
    "val_every": VE,
    "verdict": verdict,
    "bad": bad,
    "segments": [
        {
            "name": s["name"],
            "offset": s["off"],
            "steps": s["n"],
            "keep_to": s["keep_to"],
            "exit": s["exit"],
        }
        for s in S
    ],
    "empty_segments": empty,
    "teardown": TEARDOWN,
    "teardown_exit": teardown_exit,
    "evals": {str(k): v for k, v in evals.items()},
    "summary": summary,
    "steps": [steps[g] for g in sorted(steps)],
    "discarded": discarded,
}
out = run / "j100.json"
with out.with_suffix(".partial").open("w") as fh:
    json.dump(doc, fh, indent=1, default=str)
out.with_suffix(".partial").replace(out)
for s in [steps[g] for g in sorted(steps)] + discarded:
    print(
        f"J100STEP {s['step']:3d} {s['seg']}{'' if s['kept'] else ' DISCARDED'} step {s['step_s']:.1f} eval {s['testing_s']:.1f} "
        f"gen {s['gen_s']:.1f} old {s['old_log_prob_s']:.1f} upd {s['update_actor_s']:.1f} sync {s['update_weights_s']:.1f} "
        f"tok {s['total_tokens']} k1 {s['native_k1']} k3 {s['native_k3']} maxdp {max(s['max_prob_diff'].values()):.3g} "
        f"acc {s['reward_accuracy']}"
    )
if summary:
    print(
        "J100SUM "
        + json.dumps(
            {
                k: v
                for k, v in summary.items()
                if k not in ("reward_accuracy", "windows")
            },
            default=str,
        )
    )
    for x in summary["windows"]:
        print(
            f"J100WIN {x['steps'][0]:3d}-{x['steps'][1]:3d} reward {x['reward_accuracy']:.4f} step_excl_eval "
            f"{x['step_excl_eval_s']:.1f} resp_len {x['response_length_mean']:.1f} val_end {x['val_acc_end']}"
        )
print(
    f"J100 {run.name} kind={kind} verdict={verdict} segs={len(S)}"
    + (f" teardown_exit={teardown_exit}" if TEARDOWN else "")
    + ("" if not bad else " bad=" + "; ".join(bad[:8]))
)
sys.exit(0 if verdict == "OK" else 1)
