#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""pd_sampler_report.py <samples.tsv> [--from HH:MM:SS] [--to HH:MM:SS] [--every N] [--gpus 16]

Turns pd_sampler.py's cumulative counters into per-interval rates, and one summary over [--from, --to]:
  P: running / waiting / awaiting hand-off (deferred free), queue time and TTFT (P's own view), turns/s, computed
     (uncached) prompt tok/s, prefix hit, mean prefill batch, /health latency
  D: running / waiting / waiting for KV, mean decode batch and step time (from the decode-batch counters of the ranks
     D0's API reports), ITL, D queue time, generated tok/s (and per GPU), KV used, preemptions, DSpark acceptance and
     tokens per forward, /health latency
  power: per exporter and total GPU package power, tok/s per kW
How to read it: P bound on admission = P waiting high with P's live state slots full and few running (see
p_log_report.py) while P's GPUs idle; D bound on KV = D KV used > ~90% with preemptions and D waiting; a saturated
front end = /health in seconds.
"""

import argparse
import math

ap = argparse.ArgumentParser()
ap.add_argument("tsv")
ap.add_argument("--from", dest="t0", default="00:00:00")
ap.add_argument("--to", dest="t1", default="99:99:99")
ap.add_argument("--every", type=int, default=1)
ap.add_argument("--gpus", type=int, default=16)
ap.add_argument(
    "--d-ranks-reported",
    type=int,
    default=4,
    help="DP ranks whose decode-batch counters D0's /metrics carries",
)
a = ap.parse_args()

hdr, rows = None, []
with open(a.tsv) as fh:
    lines = fh.readlines()
for line in lines:
    line = line.rstrip("\n")
    if line.startswith("# epoch"):
        hdr = line[2:].split("\t")
        continue
    if not line or line[0] == "#" or hdr is None:
        continue
    f = line.split("\t")
    if len(f) != len(hdr):
        continue
    r = dict(zip(hdr, f))
    if a.t0 <= r["time"] <= a.t1:
        rows.append(r)
if len(rows) < 2:
    raise SystemExit("not enough rows in the range")
PW = [k for k in hdr if k.startswith("pw_")]


def num(r, k):
    try:
        return float(r[k])
    except (ValueError, KeyError):
        return float("nan")


def safe(n, m):
    return n / m if m else float("nan")


def dist(r):
    out = {}
    for kv in (r.get("mtp_dist") or "").split(","):
        if ":" in kv:
            k, v = kv.split(":")
            out[k] = float(v)
    return out


def kw(r):
    vals = [num(r, k) for k in PW]
    vals = [v for v in vals if not math.isnan(v)]
    return sum(vals) / 1000 if vals else float("nan")


def derive(x, y):
    dt = num(y, "epoch") - num(x, "epoch")

    def d(k):
        return num(y, k) - num(x, k)

    dd = {k: v - dist(x).get(k, 0.0) for k, v in dist(y).items()}
    steps = sum(dd.values())
    acc = d("mtp_acc")
    gen = d("D_gen") / dt
    return {
        "dt": dt,
        "P_run": num(y, "P_run"),
        "P_wait": num(y, "P_wait"),
        "P_deferred": num(y, "P_deferred"),
        "P_queue_s": safe(d("P_qt_sum"), d("P_qt_cnt")),
        "P_ttft_s": safe(d("P_ttft_sum"), d("P_ttft_cnt")),
        "P_turns_s": d("P_qt_cnt") / dt,
        "P_new_tok_s": (d("P_full") - d("P_cached")) / dt,
        "P_hit": safe(d("P_cached"), d("P_full")),
        "P_batch_tok": safe(d("P_pbt_sum"), d("P_pbt_cnt")),
        "D_run": num(y, "D_run"),
        "D_wait": num(y, "D_wait"),
        "D_wait_kv": num(y, "D_wait_kv"),
        "D_batch": safe(d("D_bs_sum"), d("D_bs_cnt")),
        "D_step_ms": safe(1000 * dt * a.d_ranks_reported, d("D_bs_cnt")),
        "D_itl_ms": 1000 * safe(d("D_itl_sum"), d("D_itl_cnt")),
        "D_queue_s": safe(d("D_qt_sum"), d("D_qt_cnt")),
        "D_gen_tok_s": gen,
        "per_gpu": gen / a.gpus,
        "D_kv_used": safe(num(y, "D_kv_used"), num(y, "D_kv_total")),
        "D_preempt": d("D_preempt"),
        "acc": safe(acc, d("mtp_draft")),
        "tok_per_fwd": safe(acc + steps, steps),
        "D_health_s": num(y, "D_health_s"),
        "kW": kw(y),
    }


print(
    f"{'time':8} {'P run/wait/handoff':>18} {'Pq s':>5} {'Pttft':>5} {'turn/s':>6} {'P new tok/s':>11} {'hit%':>5} "
    f"{'D run/wait/kv':>13} {'D bs':>5} {'step ms':>7} {'ITL ms':>6} {'Dq s':>5} {'tok/s/GPU':>9} {'KV%':>4} "
    f"{'preempt':>7} {'acc':>5} {'t/fwd':>5} {'D hlth s':>8} {'kW':>5}"
)
for i in range(1, len(rows), a.every):
    v = derive(rows[i - 1], rows[i])
    print(
        f"{rows[i]['time']:8} {v['P_run']:5.0f}/{v['P_wait']:<5.0f}/{v['P_deferred']:<5.0f} {v['P_queue_s']:5.2f} "
        f"{v['P_ttft_s']:5.2f} {v['P_turns_s']:6.1f} {v['P_new_tok_s']:11,.0f} {100 * v['P_hit']:5.1f} "
        f"{v['D_run']:5.0f}/{v['D_wait']:<3.0f}/{v['D_wait_kv']:<3.0f} {v['D_batch']:5.1f} {v['D_step_ms']:7.1f} "
        f"{v['D_itl_ms']:6.1f} {v['D_queue_s']:5.2f} {v['per_gpu']:9,.0f} {100 * v['D_kv_used']:4.0f} "
        f"{v['D_preempt']:7.0f} {v['acc']:5.3f} {v['tok_per_fwd']:5.2f} {v['D_health_s']:8.2f} {v['kW']:5.1f}"
    )
v = derive(rows[0], rows[-1])
n = len(rows) - 1


def mean(k):
    return sum(num(r, k) for r in rows[1:]) / n


kw_mean = sum(kw(r) for r in rows[1:]) / n
print(f"\n== summary {rows[0]['time']} .. {rows[-1]['time']} ({v['dt']:.0f} s)")
print(
    f"D generated {v['D_gen_tok_s']:,.0f} tok/s = {v['per_gpu']:,.0f} tok/s/GPU ({a.gpus} GPUs); "
    f"GPU package {kw_mean:.1f} kW -> {v['D_gen_tok_s'] / kw_mean:,.0f} tok/s/kW"
)
print(
    f"P: running {mean('P_run'):.0f}, waiting {mean('P_wait'):.0f}, awaiting hand-off {mean('P_deferred'):.0f} "
    f"(means); queue {v['P_queue_s']:.2f} s, TTFT (P side) {v['P_ttft_s']:.2f} s; {v['P_turns_s']:.1f} turns/s; "
    f"computed {v['P_new_tok_s']:,.0f} tok/s, prefix hit {100 * v['P_hit']:.1f}%; mean prefill batch "
    f"{v['P_batch_tok']:,.0f} tok; P /health {mean('P_health_s'):.2f} s"
)
print(
    f"D: running {mean('D_run'):.0f}, waiting {mean('D_wait'):.1f}; decode batch {v['D_batch']:.1f}/rank, step "
    f"{v['D_step_ms']:.1f} ms, ITL {v['D_itl_ms']:.1f} ms, D queue {v['D_queue_s']:.2f} s; KV used "
    f"{100 * v['D_kv_used']:.0f}% at the end; preemptions {v['D_preempt']:.0f}; DSpark acceptance {v['acc']:.3f}, "
    f"{v['tok_per_fwd']:.2f} tokens/forward; D /health {mean('D_health_s'):.2f} s"
)
print("power (mean W): " + ", ".join(f"{k[3:]} {mean(k):.0f}" for k in PW))
