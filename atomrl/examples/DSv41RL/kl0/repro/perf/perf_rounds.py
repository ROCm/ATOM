# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Section 3 of the report (performance rounds) and the 4-step parity verdict, from kl0/repro/data/perf/rounds.json.

rounds.json holds, for each 4-step run, the per-step records parity/tally.py wrote (checked-<step>.json, the fields
used here) and its validated.json. The timing is tally.py's (`timing`, copied unchanged): median of steps 2-4 of
timing_s/step, and total (prompt + response) tokens per second per card over steps 2-4; a round's throughput share is
its tokens/s/card over the standard config's ("standard" = the same code with KL_EXACT unset, same prompts).

  python3 -I perf_rounds.py [rounds.json]
"""

import json
import statistics
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data" / "perf" / "rounds.json"
ORDER = (
    "standard",
    "first",
    "round1",
    "round2-partial",
    "round2",
    "round3",
    "round3-rerun",
    "round4",
    "round4-rerun",
)


def timing(rows):  # = parity/tally.py main().timing
    sec = lambda x: x["native"]["timing_s/step"]
    warm = rows[1:]
    median = statistics.median
    return {
        "median_s": median(map(sec, warm)),
        "seconds": [sec(x) for x in rows],
        "response_tokens": [x["valid"] for x in rows],
        "total_tokens": [x["total_tokens"] for x in rows],
        "total_tps_per_gpu": sum(x["total_tokens"] for x in warm)
        / (8 * sum(map(sec, warm))),
        "response_tps_per_gpu": sum(x["valid"] for x in warm)
        / (8 * sum(map(sec, warm))),
        "responses_per_second": 1024 * len(warm) / sum(map(sec, warm)),
        "stage_median": {
            k: median(x["native"]["timing_s/" + k] for x in warm)
            for k in ("gen", "old_log_prob", "update_actor", "update_weights")
        },
    }


def main():
    runs = json.loads(Path(sys.argv[1] if len(sys.argv) > 1 else DATA).read_text())
    base = timing(runs["standard"]["checked"])
    first = timing(runs["first"]["checked"])
    print(
        f"{'run':15} {'median s':>9} {'tok/s/card':>10} {'share':>8}  exact  rows  positions  mismatches(r-o,r-u,o-u)"
    )
    for name in ORDER:
        r = runs[name]
        c, v = r["checked"], r["validated"]
        # same prompts as the standard run at every step (tally.py --compare asserts this too)
        assert [x["prompt_digest"] for x in c] == [
            x["prompt_digest"] for x in runs["standard"]["checked"]
        ], name
        t = timing(c)
        mm = [
            sum(s["mismatches"][k] for s in v["independent"])
            for k in ("rollout_vs_old", "rollout_vs_update", "old_vs_update")
        ]
        share = 100 * t["total_tps_per_gpu"] / base["total_tps_per_gpu"]
        print(
            f"{name:15} {t['median_s']:9.3f} {t['total_tps_per_gpu']:10.2f} {share:7.2f}%  {v['exact']!s:5}  "
            f"{v['rows']:4}  {v['valid']:9}  {mm}"
        )
    best = timing(runs["round4"]["checked"])
    print(
        f"SPEEDUP first -> round4 step time: {first['median_s'] / best['median_s']:.2f}x "
        f"({first['median_s']:.1f} -> {best['median_s']:.1f} s)"
    )


if __name__ == "__main__":
    main()
