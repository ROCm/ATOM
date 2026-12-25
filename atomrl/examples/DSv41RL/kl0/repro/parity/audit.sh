#!/bin/bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# Bitwise train-rollout parity audit of one finished run directory written by kl0/run_kl0.sh (train.log, trace/, exit).
# CPU only; run it after the training has released the GPUs, with the training image's Python (needs torch).
#
#   bash audit.sh <run dir> [<standard run dir>] [steps]
#
# 1. tally.py: per step, review.py re-derives the three FP32 log-probs of every response token from trace/ (rollout,
#    recomputed old policy, training forward) and compares them as int32 bit patterns, pairwise, no tolerance; it also
#    checks the step's callbacks line, the weight sync, the packing and the 128 x 8 batch. Writes checked-<step>.json
#    and validated.json ("exact": true and zero bitwise mismatches in every pair = the "bitwise identical" verdict).
#    With a standard run of the same prompts (the same command with KL_EXACT unset), also paired.json: steps 2-4 median
#    step time and tokens/s/card against it (the performance table of the report).
# 2. split_check.py (4-step runs): no prompt was split across two prefill batches (affected_rows 0 at every step).
# These are the scripts the reported runs were audited with, unchanged; the original wrappers added only the container
# and the copy of the outputs.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
run="$(cd "$1" && pwd)"
ref="${2:-}"
steps="${3:-4}"
grep -q '^exit=0' "$run/exit"
cd "$(dirname "$run")"
compare=()
if [ -n "$ref" ]; then
  test -s "$ref/validated.json"
  compare=(--compare "$(cd "$ref" && pwd)")
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-3}"
PYTHONPATH="$here${PYTHONPATH:+:$PYTHONPATH}" python3 -B -u "$here/tally.py" "$run" --steps "$steps" "${compare[@]}"
if [ "$steps" = 4 ] && [ ! -s "$run/split.json" ]; then
  PYTHONPATH="$here${PYTHONPATH:+:$PYTHONPATH}" python3 -B -u "$here/split_check.py" "$run" > /dev/null
fi
python3 - "$run" <<'PY'
import json, sys
from pathlib import Path
run = Path(sys.argv[1])
v = json.loads((run / "validated.json").read_text())
mm = {k: sum(s["mismatches"][k] for s in v["independent"]) for k in ("rollout_vs_old", "rollout_vs_update", "old_vs_update")}
split = json.loads((run / "split.json").read_text()) if (run / "split.json").exists() else []
print(f"AUDIT {run.name} steps={v['steps']} rows={v['rows']} positions={v['valid']} exact={v['exact']} mismatches={mm} "
      f"split_rows={[s['affected_rows'] for s in split]}")
if (run / "paired.json").exists():
    p = json.loads((run / "paired.json").read_text())
    share = 100 * p["actual"]["total_tps_per_gpu"] / p["base"]["total_tps_per_gpu"]
    print(f"PAIRED median {p['actual']['median_s']:.3f} s vs {p['base']['median_s']:.3f} s; tokens/s/card {share:.2f}% of the standard run")
PY
