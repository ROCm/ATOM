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
# launch set ATOM_DIAG_DIR). post_eval also reports, per rank, which tensors
# present at pre_eval changed since. Reporting only; never fails the job.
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
  exit 0
elif [ "$CODE" != "200" ]; then
  echo "state_checksum: request failed (HTTP $CODE) $(head -c 300 "$REPLY" 2>/dev/null)"
  exit 0
fi
python3 - "$REPLY" "$OUT" "$TAG" <<'PY'
import json, os, sys

def rows(path):
    with open(path) as f:
        next(f, None)  # header
        return {line.split("\t", 1)[0]: line for line in f}

replies = json.load(open(sys.argv[1]))
for r in replies:
    v = r.get("value") or {}
    name = r.get("rank_name") or f"tp{r['tp_rank']}"
    print(f"state_checksum {name}: ok={r['ok']} tensors={v.get('tensors')} "
          f"param_digest={v.get('param_digest')} {v.get('seconds')}s {r.get('error') or ''}")

# Compare per tensor, not the digest: some params only appear on the first
# forward (lazily built views such as MLA's _qrep_local_proj), which moves
# the digest without any weight changing.
out_dir, tag = sys.argv[2], sys.argv[3]
if tag != "pre_eval":
    for r in replies:
        name = r.get("rank_name") or f"tp{r['tp_rank']}"
        pre_tsv = os.path.join(out_dir, f"checksum_pre_eval_{name}.tsv")
        now_tsv = os.path.join(out_dir, f"checksum_{tag}_{name}.tsv")
        if not (os.path.exists(pre_tsv) and os.path.exists(now_tsv)):
            continue
        pre, now = rows(pre_tsv), rows(now_tsv)
        changed = sorted(k for k in now if k in pre and pre[k] != now[k])
        added = sum(1 for k in now if k not in pre)
        print(f"state_checksum {name}: since pre_eval {len(changed)} changed, "
              f"{added} new (created after load)")
        for k in changed[:20]:
            print(f"::warning title=Tensor changed since pre_eval ({name})::{k}")
PY
exit 0
