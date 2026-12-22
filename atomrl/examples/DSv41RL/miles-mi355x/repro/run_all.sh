#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# Regenerate every number of report/miles-mi355x.zh.md that this kit covers, from the data in ./data, and
# compare each output with ./expected. Python 3.10+ standard library only; no GPU, no network.
#   bash run_all.sh [OUT_DIR]          (default: a new temporary directory)
#   UPDATE=1 bash run_all.sh           (rewrite ./expected instead of comparing)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-$(mktemp -d)}
mkdir -p "$OUT"
PY="python3 -I"
T=$HERE/timing
C=$HERE/d22
DATA=$HERE/data
R3RUN=$DATA/d22/r3_miles/m20261220012150
R1=$DATA/d22/atomrl_r1_callbacks.txt
R2=$DATA/d22/atomrl_r2_callbacks.txt

run() {  # run <name> <command...>: stdout to $OUT/<name>.txt
  local name=$1
  shift
  (cd "$HERE" && "$@") >"$OUT/$name.txt"
}

# Timing ladder (report sections conclusion, 1, 2, 4)
run level1 $PY "$T/compare.py" dprime1,dprime2,dprime3 l1r128a,l1r128b
run level2 $PY "$T/compare.py" l1r128a,l1r128b dprimemf128a,dprimemf128b
run level3 $PY "$T/compare.py" tunebase1,tunebase2 tunewb4a,tunewb4b
run level4a $PY "$T/l4_steady.py" "$DATA/l4/l4wb4a/m20261219001247"
run level4b $PY "$T/l4_steady.py" "$DATA/l4/l4wb4b/m20261219022841"
run ladder $PY "$T/ladder.py"
run atomrl_f1 $PY "$T/f1_numbers.py"

# D22 convergence (report section 3 and the chart)
rm -rf "$OUT/r3"
run r3_extract $PY "$C/extract_r3.py" "$R3RUN" "$OUT/r3"
run d22_r1_vs_r3 $PY "$C/compare.py" --miles "$OUT/r3/r3_as_miles_readings.json" --a1 "$R1" --a2 "$R2"
run d22_r2_vs_r3 $PY "$C/compare.py" --miles "$OUT/r3/r3_as_miles_readings.json" --a1 "$R2" --a2 "$R1" --label-a1 R2 --label-a2 R1
run d22_truncation $PY "$C/truncation.py" "$OUT/r3/r3_steps.csv" "$R1" "$R2"
run d22_decompose $PY "$C/decompose.py" "$R3RUN/receipts/node0/events-slim.jsonl" "$OUT/r3/r3_steps.csv" "$OUT/r3" "$R1" "$R2"
run d22_atomrl_log $PY "$C/atomrl_log.py" "$R1" "$R2"
run d22_chart $PY "$C/plot_convergence.py" "$OUT/r3/r3_as_atomrl.log" "$R1" "$R2" "$C/chart_labels.zh.json" \
  "$OUT/miles-convergence.svg"
sed -i "s#$OUT/##g" "$OUT"/*.txt
if cmp -s "$OUT/miles-convergence.svg" "$HERE/../../report/charts/miles-convergence.svg"; then
  echo "chart: identical to report/charts/miles-convergence.svg"
else
  echo "chart: DIFFERS from report/charts/miles-convergence.svg"
  exit 1
fi
if [[ -n ${UPDATE:-} ]]; then
  mkdir -p "$HERE/expected"
  cp "$OUT"/*.txt "$HERE/expected/"
  echo "expected/ updated from $OUT"
  exit 0
fi
fail=0
for f in "$HERE"/expected/*.txt; do
  n=$(basename "$f")
  if diff -u "$f" "$OUT/$n" >/dev/null; then echo "ok   $n"; else echo "DIFF $n"; fail=1; fi
done
exit $fail
