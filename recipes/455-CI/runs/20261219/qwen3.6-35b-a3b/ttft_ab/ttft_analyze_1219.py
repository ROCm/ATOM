"""Summarize the seeded TTFT A/B (ttft_ab2_1219.sh) from each run's raw.json (--save-detailed).
Per server and run: total tok/s, TTFT p50 of the first wave (the first CONC requests) and of the later requests,
ITL p50 / mean, and the decode gaps over 100 ms (steps a prefill held up): count and median length.
usage: python3 ttft_analyze_1219.py [run dir]"""
import glob, json, os, statistics as st, sys

R = sys.argv[1] if len(sys.argv) > 1 else "/mnt/data/qichu/ci455/runs/20261219"
rows = []
for d in sorted(glob.glob(f"{R}/ttft19b-qwen3.6-img*_s*")):
    server = os.path.basename(d).split("img")[1]          # e.g. 1216_s1
    for run in ("c4s0", "c4s1", "c4s2", "c1s1000", "c1s1001"):
        p = f"{d}/{run}/raw.json"
        if not os.path.exists(p):
            continue
        x = json.load(open(p))
        conc = x["max_concurrency"]
        ttft = [t * 1000 for t in x["ttfts"]]
        gaps = [g * 1000 for r in x["itls"] for g in r]
        long = [g for g in gaps if g > 100]
        rows.append(dict(server=server, run=run, tok_s=x["total_token_throughput"],
                         ttft_first=st.median(ttft[:conc]), ttft_later=st.median(ttft[conc:]) if len(ttft) > conc else float("nan"),
                         ttft_p50=x["median_ttft_ms"], itl_p50=x["median_itl_ms"], itl_mean=x["mean_itl_ms"],
                         long_n=len(long), long_p50=st.median(long) if long else 0.0, steps=len(gaps)))
hdr = "server  run      tok/s    TTFT p50  first-wave  later    ITL p50  ITL mean  gaps>100ms  gap p50  steps"
print(hdr)
for r in rows:
    print(f"{r['server']:7} {r['run']:8} {r['tok_s']:8.1f} {r['ttft_p50']:8.1f} {r['ttft_first']:10.1f} {r['ttft_later']:8.1f}"
          f" {r['itl_p50']:8.2f} {r['itl_mean']:8.2f} {r['long_n']:10d} {r['long_p50']:8.1f} {r['steps']:6d}")
for run in ("c4s0", "c4s1", "c4s2", "c1s1000", "c1s1001"):
    for img in ("1216", "1219"):
        sel = [r for r in rows if r["run"] == run and r["server"].startswith(img)]
        if sel:
            print(f"mean {run:8} img{img}: tok/s {st.mean(r['tok_s'] for r in sel):.1f}  TTFT p50 {st.mean(r['ttft_p50'] for r in sel):.1f}"
                  f"  later-TTFT p50 {st.mean(r['ttft_later'] for r in sel):.1f}  ITL mean {st.mean(r['itl_mean'] for r in sel):.2f}"
                  f"  gap p50 {st.mean(r['long_p50'] for r in sel):.1f}  (n={len(sel)})")
