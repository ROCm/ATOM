#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

# Run one immutable benchmark arm. Authentication is read only by underlying tools.
set -euo pipefail

usage() {
  echo "Usage: $0 {sync-ar|sync-dspark|async-ar|async-dspark} {smoke|full}" >&2
  exit 2
}

[[ $# -eq 2 ]] || usage
ARM="$1"
SCALE="$2"
[[ "$SCALE" == "smoke" || "$SCALE" == "full" ]] || usage

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXAMPLE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
ATOMRL_DIR="$(cd "$EXAMPLE_DIR/../.." && pwd)"

case "$ARM" in
  sync-ar) CONFIG="$EXAMPLE_DIR/configs/sync_ar_bf16.yaml" ;;
  sync-dspark) CONFIG="$EXAMPLE_DIR/configs/sync_dspark_bf16.yaml" ;;
  async-ar) CONFIG="$EXAMPLE_DIR/configs/async_4plus4_ar_bf16.yaml" ;;
  async-dspark) CONFIG="$EXAMPLE_DIR/configs/async_4plus4_dspark_bf16.yaml" ;;
  *) usage ;;
esac

: "${DATA_ROOT:?Set DATA_ROOT; credentials are never accepted as arguments}"

# The asynchronous arms publish weights through a shared folder; fail here, not
# after the model has loaded, when it is unset or not writable.
if [[ "$ARM" == async-* ]]; then
  : "${ATOMRL_WEIGHT_SYNC_DIR:?Set ATOMRL_WEIGHT_SYNC_DIR for the asynchronous arms}"
  mkdir -p "$ATOMRL_WEIGHT_SYNC_DIR"
  [[ -w "$ATOMRL_WEIGHT_SYNC_DIR" ]] || {
    echo "ATOMRL_WEIGHT_SYNC_DIR is not writable: $ATOMRL_WEIGHT_SYNC_DIR" >&2
    exit 2
  }
fi

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
BASE_RUN_ID="${STAMP}-${ARM}-${SCALE}"
RUN_ID="$BASE_RUN_ID"
SUFFIX=1
while [[ -e "$EXAMPLE_DIR/logs/$RUN_ID" || -e "$EXAMPLE_DIR/results/runs/$RUN_ID" ]]; do
  RUN_ID="${BASE_RUN_ID}-${SUFFIX}"
  SUFFIX=$((SUFFIX + 1))
done
LOG_DIR="$EXAMPLE_DIR/logs/$RUN_ID"
RESULT_DIR="$EXAMPLE_DIR/results/runs/$RUN_ID"
mkdir -p "$LOG_DIR" "$RESULT_DIR"
cp "$CONFIG" "$RESULT_DIR/config.yaml"

python3 - "$ATOMRL_DIR" "$CONFIG" "$RESULT_DIR/metadata.json" "$ARM" "$SCALE" <<'PY'
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

repo, config, output = map(Path, sys.argv[1:4])
arm, scale = sys.argv[4], sys.argv[5]


def command(*args):
    result = subprocess.run(
        list(args), cwd=repo, check=False, capture_output=True, text=True
    )
    return result.stdout.strip() if result.returncode == 0 else "unavailable"


payload = {
    "arm": arm,
    "scale": scale,
    "overrides": ["num_training_steps=1", "val_steps=0"] if scale == "smoke" else [],
    "git_commit": command("git", "rev-parse", "HEAD"),
    "git_dirty": bool(command("git", "status", "--porcelain")),
    "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
    "environment": {
        key: os.environ[key]
        for key in (
            "DATA_ROOT",
            "HIP_VISIBLE_DEVICES",
            "ROCR_VISIBLE_DEVICES",
            "CUDA_VISIBLE_DEVICES",
            "RAY_ADDRESS",
        )
        if key in os.environ
    },
    "python": platform.python_version(),
    "platform": platform.platform(),
    "rocm": command("rocminfo", "--version"),
}
output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY

OVERRIDES=()
if [[ "$SCALE" == "smoke" ]]; then
  OVERRIDES=("num_training_steps=1" "val_steps=0")
fi

cd "$ATOMRL_DIR"
set +e
python3 -u -m atomrl.trainer.main --config "$CONFIG" ${OVERRIDES[@]+"${OVERRIDES[@]}"} \
  2>&1 | tee "$LOG_DIR/trainer.log"
STATUS=${PIPESTATUS[0]}
set -e

python3 - "$RESULT_DIR/metadata.json" "$STATUS" "$LOG_DIR/trainer.log" <<'PY'
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

metadata, status, log = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
payload = json.loads(metadata.read_text(encoding="utf-8"))
payload["exit_status"] = status
payload["log_sha256"] = hashlib.sha256(log.read_bytes()).hexdigest()
payload["log"] = str(log)
metadata.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY

echo "log: $LOG_DIR/trainer.log"
echo "metadata: $RESULT_DIR/metadata.json"
exit "$STATUS"
