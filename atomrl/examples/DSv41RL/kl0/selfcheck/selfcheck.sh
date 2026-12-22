#!/bin/bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# KL=0 startup self-check (about 16 s on 8 idle MI355X): which hipBLASLt solution each expert-backward GEMM
# row count selects on this image must equal the table in runtime/slot_vjp.py (HZ), on every card. The
# training's expert backward refuses to import without a passing result (KL_X74_FP).
#   bash selfcheck.sh <out dir>   ->  <out dir>/selfcheck-fp.json, last line SELF74_OK
# Run it in the training image, on the training node, with the GPUs idle; run_kl0.sh calls it.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out="$(mkdir -p "$1" && cd "$1" && pwd)"
ngpu=8  # diag74.py checks cards 0..7
pids=()
for c in $(seq 0 $((ngpu - 1))); do
  mkdir -p "$out/c$c"
  env HIP_VISIBLE_DEVICES="$c" CARD="$c" OUT="$out/c$c" HIPBLASLT_LOG_MASK=32 HIPBLASLT_LOG_FILE="$out/c$c/hipblaslt-%i.log" \
    GPU_MAX_HW_QUEUES=4 HIP_FORCE_DEV_KERNARG=1 HSA_NO_SCRATCH_RECLAIM=1 CUDA_DEVICE_MAX_CONNECTIONS=1 \
    timeout -k 20 900 python3 -u "$here/selfcheck74.py" > "$out/c$c/driver.log" 2>&1 &
  pids+=($!)
done
i=0
for p in "${pids[@]}"; do rc=0; wait "$p" || rc=$?; echo "rc=$rc" > "$out/c$i/rc"; i=$((i + 1)); done
python3 -I "$here/diag74.py" selfcheck "$out" "$out/selfcheck-fp.json" | tee "$out/selfcheck.txt"
tail -1 "$out/selfcheck.txt" | grep -q '^SELF74_OK$'
