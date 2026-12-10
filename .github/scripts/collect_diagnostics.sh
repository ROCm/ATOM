#!/bin/bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# collect_diagnostics.sh <port> <out_dir> <tag>
# For catalog cases with output_length_check, run once as pre_eval (server up,
# before any request) and once as post_eval (after lm_eval): the host
# fingerprint (which machine, virtualized or not, driver and firmware) and
# every rank's state checksums (POST /debug/state_checksum, served because the
# launch set ATOM_DIAG_DIR). Each rank also writes a post_load checksum itself
# at startup; this diffs post_load -> pre_eval -> post_eval tensor by tensor
# (diff_state_checksums.py). Reporting only; never fails the job.
set -uo pipefail
PORT=${1:-8000}
OUT=${2:-accuracy_test_results/diag}
TAG=${3:-post_eval}
mkdir -p "$OUT"

first() { command -v "$1" >/dev/null 2>&1; }
{
  echo "runner: ${RUNNER_NAME:-unknown}"
  echo "hostname: $(hostname)"
  echo "kernel: $(uname -r)"
  echo "cmdline: $(cat /proc/cmdline 2>/dev/null)"
  echo "amdgpu: $(cat /sys/module/amdgpu/version 2>/dev/null)"
  echo "numa_balancing: $(cat /proc/sys/kernel/numa_balancing 2>/dev/null)"
  echo "dmi: $(cat /sys/class/dmi/id/sys_vendor 2>/dev/null) / $(cat /sys/class/dmi/id/product_name 2>/dev/null)"
  echo "virt: $(first systemd-detect-virt && systemd-detect-virt 2>/dev/null || echo n/a)"
  lscpu 2>/dev/null | grep -iE 'hypervisor|model name|^CPU\(s\)' | sed 's/^/lscpu: /'
  uuids=$(rocminfo 2>/dev/null | grep -oE 'Uuid: +GPU-[0-9a-f]+' | awk '{print $2}' | sort)
  echo "gpu_uuids: $(echo $uuids)"
  echo "host_fingerprint: $(echo "$uuids" | sha256sum | cut -c1-16)"
  first amd-smi && amd-smi firmware 2>/dev/null | grep -E 'FW_ID|FW_VERSION' | paste - - | sort -u | head -20 | sed 's/^/firmware: /'
  first amd-smi && amd-smi metric --ecc 2>/dev/null | grep -E 'TOTAL_(CORRECTABLE|UNCORRECTABLE|DEFERRED)_COUNT' | sort | uniq -c | sed 's/^/ecc: /'
  first amd-smi && amd-smi xgmi 2>/dev/null | head -30 | sed 's/^/xgmi: /'
} > "$OUT/fingerprint.txt" 2>&1
grep -E '^(runner|amdgpu|virt|dmi|host_fingerprint):' "$OUT/fingerprint.txt"

REPLY="$OUT/state_checksum_${TAG}.json"
CODE=$(curl -s -X POST "http://localhost:${PORT}/debug/state_checksum?tag=${TAG}&timeout=300" \
  -o "$REPLY" -w '%{http_code}' --max-time 330) || CODE=000
if [ "$CODE" = "501" ]; then
  # Pipeline stages or a P/D pair: collective_rpc cannot reach every runner.
  echo "state_checksum: skipped, $(cat "$REPLY")"
elif [ "$CODE" != "200" ]; then
  echo "state_checksum: request failed (HTTP $CODE) $(head -c 300 "$REPLY" 2>/dev/null)"
else
  python3 - "$REPLY" <<'PY'
import json, sys
for r in json.load(open(sys.argv[1])):
    v = r.get("value") or {}
    name = r.get("rank_name") or f"tp{r['tp_rank']}"
    print(f"state_checksum {name}: ok={r['ok']} tensors={v.get('tensors')} "
          f"param_digest={v.get('param_digest')} {v.get('seconds')}s {r.get('error') or ''}")
PY
fi

# Where did weights change: post_load (as loaded, before any kernel ran) ->
# post_warmup -> post_capture (each rank writes these itself) -> pre_eval ->
# post_eval (after lm_eval). Each rank also checks after every captured batch
# size and leaves changes_<point>_<rank>.json where something changed.
DIFF=.github/scripts/diff_state_checksums.py
case "$TAG" in
  pre_eval)  python3 "$DIFF" --dir "$OUT" --from post_load --to post_warmup
             python3 "$DIFF" --dir "$OUT" --from post_warmup --to post_capture
             python3 "$DIFF" --dir "$OUT" --from post_load --to pre_eval ;;
  post_eval) python3 "$DIFF" --dir "$OUT" --from pre_eval --to post_eval
             python3 "$DIFF" --dir "$OUT" --from post_load --to post_eval ;;
esac
for f in "$OUT"/changes_*.json; do
  [ -e "$f" ] || continue
  # Startup points' reports at pre_eval, post_eval's own at post_eval.
  case "$(basename "$f")" in
    changes_post_eval_*) [ "$TAG" = post_eval ] || continue ;;
    *) [ "$TAG" = pre_eval ] || continue ;;
  esac
  python3 - "$f" <<'PY'
import json, os, sys
path = sys.argv[1]
for e in json.load(open(path)):
    spans = ", ".join(f"{r[2]}-{r[3]}" for r in e["ranges"][:4])
    print(f"::error title=Weights overwritten ({os.path.basename(path)[8:-5]})::"
          f"{e['name']} {e['dtype']} nonfinite={e['nonfinite']} "
          f"{len(e['ranges'])} range(s) {spans}")
PY
done
# Weights holding NaN/Inf, located at the first point that saw them
# (load_weights, post_load_hooks, drafter_load, post_load, ...).
for f in "$OUT"/nonfinite_*.json; do
  [ -e "$f" ] || continue
  case "$(basename "$f")" in
    nonfinite_post_eval_*) [ "$TAG" = post_eval ] || continue ;;
    *) [ "$TAG" = pre_eval ] || continue ;;
  esac
  python3 - "$f" <<'PY'
import json, os, sys
path = sys.argv[1]
for e in json.load(open(path)):
    spans = ", ".join(f"{s[2]}-{s[3]}" for s in e["spans"][:4])
    print(f"::error title=NaN/Inf in weights ({os.path.basename(path)[10:-5]})::"
          f"{e['name']} {e['dtype']} {e['shape']} nonfinite={e['nonfinite']} "
          f"at {e['first_positions'][:3]} in {e['blocks']} block(s) {spans}")
PY
done
exit 0
