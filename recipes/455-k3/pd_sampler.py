#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""pd_sampler.py <out.tsv> --p-url URL --d-url URL [--exporter LABEL=HOST ...] [--interval 20] [--max 7200] [--wait-up 3600]

Read-only time series of a running Kimi-K3 1P1D deployment (recipes/455-k3-recipe.md): one row per --interval s of the
raw cumulative counters and gauges that tell where the deployment is bound. Only HTTP GETs:
  - P's and D's ATOM `/metrics` (the API servers: P stage 0's tray, D rank 0's tray) and `/health` (its latency
    shows a saturated front end);
  - the AMD device-metrics exporter (`:12347/metrics`) of each `--exporter LABEL=HOST`, for GPU package power.
Never `/debug/mtp_stats`: it is a synchronous broadcast to every engine and blocks D's event loop. DSpark's counters
come from `/metrics` instead.

Waits up to --wait-up s until P and D both answer /health, then samples until both are silent twice in a row or --max
s have passed. pd_sampler_report.py turns the counters into rates. Columns (all cumulative unless noted):
  P: running / waiting (gauges), queue-time and TTFT sums and counts, prefill-batch tokens, prefix-cache full / cached
     tokens, checkpoint kept / evicted, KV blocks used / total, requests awaiting their hand-off (`deferred_free`),
     /health latency
  D: running / waiting / waiting_kv (gauges), per-rank running, decode-batch sums and counts, ITL sums and counts,
     queue time, generated tokens, preemptions, KV blocks used / total over the DP ranks, DSpark draft / accepted
     tokens and the accept-length histogram, /health latency, the longest stream silence
  power: total package power per exporter, and every GPU's power in exporter order
"""

import argparse
import re
import time
import urllib.request


def get(url, t=5):
    try:
        with urllib.request.urlopen(url, timeout=t) as r:
            return r.read().decode()
    except Exception:  # noqa: BLE001
        return None


def parse(text):
    out = []
    for line in (text or "").splitlines():
        if not line or line[0] == "#":
            continue
        m = re.match(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{([^}]*)\})?\s+(\S+)", line)
        if not m:
            continue
        try:
            v = float(m.group(4))
        except ValueError:
            continue
        out.append(
            (m.group(1), dict(re.findall(r'(\w+)="([^"]*)"', m.group(3) or "")), v)
        )
    return out


def s(rows, name, **flt):
    return sum(
        v
        for n, lab, v in rows
        if n == name and all(lab.get(k) == x for k, x in flt.items())
    )


def healthy(url):
    try:
        with urllib.request.urlopen(url + "/health", timeout=5) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


def timed_health(url):
    t = time.time()
    healthy(url)
    return time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--p-url", required=True, help="P's API, e.g. http://<P0>:8000")
    ap.add_argument("--d-url", required=True, help="D's API, e.g. http://<D0>:8000")
    ap.add_argument(
        "--exporter",
        action="append",
        default=[],
        help="LABEL=HOST of a tray's device-metrics exporter (port 12347); repeat per tray, P trays first",
    )
    ap.add_argument("--interval", type=float, default=20)
    ap.add_argument("--max", type=float, default=7200)
    ap.add_argument("--wait-up", type=float, default=3600)
    a = ap.parse_args()
    P, D = a.p_url.rstrip("/"), a.d_url.rstrip("/")
    exporters = [e.split("=", 1) for e in a.exporter]
    cols = (
        [
            "epoch",
            "time",
            "P_run",
            "P_wait",
            "P_qt_sum",
            "P_qt_cnt",
            "P_ttft_sum",
            "P_ttft_cnt",
            "P_pbt_sum",
            "P_pbt_cnt",
            "P_full",
            "P_cached",
            "P_ckpt_kept",
            "P_ckpt_evicted",
            "P_kv_used",
            "P_kv_total",
            "P_deferred",
            "P_blocks_deferred",
            "P_partial",
            "P_parked_kv",
            "P_health_s",
            "D_run",
            "D_wait",
            "D_wait_kv",
            "D_parked_kv",
            "D_rank_run",
            "D_bs_sum",
            "D_bs_cnt",
            "D_itl_sum",
            "D_itl_cnt",
            "D_qt_sum",
            "D_qt_cnt",
            "D_gen",
            "D_preempt",
            "D_kv_used",
            "D_kv_total",
            "mtp_draft",
            "mtp_acc",
            "mtp_dist",
            "D_health_s",
            "D_silence_s",
        ]
        + [f"pw_{label}" for label, _ in exporters]
        + ["gpu_pw"]
    )
    t0 = time.time()
    while not (healthy(P) and healthy(D)):
        if time.time() - t0 > a.wait_up:
            with open(a.out, "a") as f:
                f.write(f"# {time.strftime('%T')} P / D never became healthy\n")
            return
        time.sleep(15)
    with open(a.out, "a") as f:
        f.write("# " + "\t".join(cols) + "\n")
    t1 = time.time()
    silent = 0
    while time.time() - t1 < a.max:
        pt, dt = get(P + "/metrics", 15), get(D + "/metrics", 20)
        if pt is None and dt is None:
            silent += 1
            if silent >= 2:
                with open(a.out, "a") as f:
                    f.write(f"# {time.strftime('%T')} P and D both silent: stopping\n")
                return
            time.sleep(a.interval)
            continue
        silent = 0
        p, d = parse(pt), parse(dt)
        dist = {
            lab.get("accepted_tokens"): v
            for n, lab, v in d
            if n == "atom:mtp_decode_steps_total"
        }
        dh, ph = timed_health(D), timed_health(P)
        pw, gpw = [], []
        for _, host in exporters:
            e = parse(get(f"http://{host}:12347/metrics", 4))
            g = {lab.get("gpu_id"): v for n, lab, v in e if n == "gpu_package_power"}
            pw.append(f"{sum(g.values()):.0f}" if g else "NA")
            gpw += [f"{g[k]:.0f}" for k in sorted(g)] if g else ["NA"] * 4
        ranks = sorted(
            {lab.get("dp_rank") for n, lab, v in d if n == "atom:scheduler_requests"},
            key=lambda x: int(x),
        )
        row = [
            f"{time.time():.0f}",
            time.strftime("%T"),
            s(p, "atom:requests_running"),
            s(p, "atom:requests_waiting"),
            s(p, "atom:request_queue_time_seconds_sum"),
            s(p, "atom:request_queue_time_seconds_count"),
            s(p, "atom:time_to_first_token_seconds_sum"),
            s(p, "atom:time_to_first_token_seconds_count"),
            s(p, "atom:prefill_batch_tokens_sum"),
            s(p, "atom:prefill_batch_tokens_count"),
            s(p, "atom:prefix_cache_full_tokens_total"),
            s(p, "atom:prefix_cache_cached_tokens_total"),
            s(p, "atom:prefix_cache_checkpoints_kept_total"),
            s(p, "atom:prefix_cache_checkpoints_evicted_total"),
            s(p, "atom:kv_cache_blocks_used"),
            s(p, "atom:kv_cache_blocks_total"),
            s(p, "atom:requests_deferred_free"),
            s(p, "atom:kv_cache_blocks_deferred_free"),
            s(p, "atom:requests_partial_prefill"),
            s(p, "atom:requests_parked_kv_load"),
            f"{ph:.2f}",
            s(d, "atom:scheduler_requests", state="running"),
            s(d, "atom:scheduler_requests", state="waiting"),
            s(d, "atom:scheduler_requests", state="waiting_kv"),
            s(d, "atom:requests_parked_kv_load"),
            ",".join(
                f"{s(d, 'atom:scheduler_requests', state='running', dp_rank=r):.0f}"
                for r in ranks
            ),
            s(d, "atom:decode_batch_size_sum"),
            s(d, "atom:decode_batch_size_count"),
            s(d, "atom:inter_token_latency_seconds_sum"),
            s(d, "atom:inter_token_latency_seconds_count"),
            s(d, "atom:request_queue_time_seconds_sum"),
            s(d, "atom:request_queue_time_seconds_count"),
            s(d, "atom:generation_tokens_total"),
            s(d, "atom:preemptions_total"),
            s(d, "atom:scheduler_kv_cache_blocks", state="used"),
            s(d, "atom:scheduler_kv_cache_blocks", state="total"),
            s(d, "atom:mtp_draft_tokens_total"),
            s(d, "atom:mtp_accepted_tokens_total"),
            ",".join(
                f"{k}:{v:.0f}"
                for k, v in sorted(dist.items(), key=lambda kv: str(kv[0]))
            ),
            f"{dh:.2f}",
            s(d, "atom:stream_longest_silence_seconds"),
            *pw,
            ",".join(gpw),
        ]
        with open(a.out, "a") as f:
            f.write(
                "\t".join(f"{x:.6g}" if isinstance(x, float) else str(x) for x in row)
                + "\n"
            )
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
