#!/usr/bin/env python3
"""window_metrics.py <profile_export.jsonl> [--gpus 10] [--window S ...] [--steady 480]

Metrics of one AIPerf AgentX export over the full profiling phase and over windows from its start, with the
formulas of kit/summarize.py and ATOM .github/scripts/atomesh/interactivity.py (InferenceX):
  t0          first request_start_ns of a profiling record
  tok/s/GPU   (sum ISL + sum OSL of successful profiling records) / (first start .. last end) / GPUS
              (GPUS = all P + D GPUs; 12-11 run: 2 + 8 = 10. kit summarize.py divides by TP=4 instead.)
  intvty      1000 / p90 (and p50) of per-request ITL (ms), over successful profiling records with OSL > 0,
              TTFT and ITL present (interactivity.per_request_latencies filter)
  ITL / TTFT  percentile_linear over the same records (TTFT over every successful profiling record with a TTFT)
  prefix hit  sum usage_prompt_cache_read_tokens / sum usage_prompt_tokens (aiperf overall_usage_prompt_cache_read_pct)
Window "start" (A): records whose request_start_ns is in [t0, t0+W) -- the summarize.py method restricted to them.
Window "done"  (B): records whose request_end_ns <= t0+W, tokens / W -- what aiperf's realtime "tot in/out" counts.
"""
import argparse, json, math

def pct(vals, p):
    v = sorted(vals)
    if not v: return float("nan")
    if len(v) == 1: return float(v[0])
    r = (len(v) - 1) * p / 100.0; lo, hi = math.floor(r), math.ceil(r)
    return float(v[lo] + (v[hi] - v[lo]) * (r - lo))

def mv(rec, k):
    e = (rec.get("metrics") or {}).get(k)
    if isinstance(e, dict): e = e.get("value")
    return float(e) if isinstance(e, (int, float)) and not isinstance(e, bool) else None

ap = argparse.ArgumentParser()
ap.add_argument("jsonl"); ap.add_argument("--gpus", type=float, default=10)
ap.add_argument("--window", type=float, nargs="*", default=[900]); ap.add_argument("--steady", type=float, default=480)
a = ap.parse_args()
recs = []
for line in open(a.jsonl, encoding="utf-8"):
    if not line.strip(): continue
    r = json.loads(line); md = r.get("metadata") or {}
    ph = md.get("benchmark_phase")
    if ph is not None and ph != "profiling": continue
    recs.append((int(md.get("request_start_ns") or 0), int(md.get("request_end_ns") or 0), bool(r.get("error")), r))
t0 = min(s for s, _, _, _ in recs if s)

def stats(sel, label, span=None):
    ok = [x for x in sel if not x[2]]; err = len(sel) - len(ok)
    if not ok: print(f"{label}: no records"); return
    isl = sum(int(mv(r, "input_sequence_length") or 0) for _, _, _, r in ok)
    osl = sum(int(mv(r, "output_sequence_length") or 0) for _, _, _, r in ok)
    if span is None: span = (max(e for _, e, _, _ in ok) - min(s for s, _, _, _ in ok)) / 1e9
    lat = [r for _, _, _, r in ok if mv(r, "inter_token_latency") is not None and mv(r, "time_to_first_token") is not None and (mv(r, "output_sequence_length") or 0) > 0]
    itl = [mv(r, "inter_token_latency") for r in lat]
    ttft = [mv(r, "time_to_first_token") / 1e3 for _, _, _, r in ok if mv(r, "time_to_first_token") is not None]
    pr = sum(mv(r, "usage_prompt_tokens") or 0 for _, _, _, r in ok); ca = sum(mv(r, "usage_prompt_cache_read_tokens") or 0 for _, _, _, r in ok)
    g = a.gpus
    print(f"{label}: {(isl + osl) / span / g:,.0f} tok/s/GPU (in {isl / span / g:,.0f}, out {osl / span / g:,.1f}) over {g:g} GPUs | "
          f"intvty P90 {1e3 / pct(itl, 90):.1f}, median {1e3 / pct(itl, 50):.1f} tok/s/user | ITL p50/p90 {pct(itl, 50):.2f}/{pct(itl, 90):.2f} ms | "
          f"TTFT p50/p90/p99 {pct(ttft, 50):.2f}/{pct(ttft, 90):.2f}/{pct(ttft, 99):.2f} s | prefix hit {100 * ca / pr:.2f}% | "
          f"{len(ok):,} ok, {err} failed | span {span:,.0f} s | tokens in {isl:,} out {osl:,}")

print(f"t0 (first profiling request start) = {t0} ns; profiling records {len(recs):,}")
stats(recs, "full profiling")
stats([x for x in recs if x[0] >= t0 + a.steady * 1e9], f"steady (start >= t0+{a.steady:g} s)")
for w in a.window:
    stats([x for x in recs if t0 <= x[0] < t0 + w * 1e9], f"window A: start in first {w:g} s")
    stats([x for x in recs if x[1] and x[1] <= t0 + w * 1e9], f"window B: done by t0+{w:g} s (tokens / {w:g} s)", span=w)
