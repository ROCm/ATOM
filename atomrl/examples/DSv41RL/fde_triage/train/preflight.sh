#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

# What a node must have before a run starts on it; run_train.sh calls it with its environment.
# Prints one line a check and exits 1 when one fails. It deletes nothing but the Adam moments a
# stopped run left in OPTSTATE_DIR.
#   MIN_HOST_GB [2000 for fullparam, 0 for lora]   MIN_NVME_GB [1800 for fullparam, 20 for lora]
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bad=0
say() { printf '  %-4s %s\n' "$1" "$2"; [ "$1" = ok ] || bad=1; }
is() { local what="$1"; shift; if "$@" > /dev/null 2>&1; then say ok "$what"; else say BAD "$what"; fi; }
free_gb() { df -B1000000000 --output=avail "$1" | tail -n 1 | tr -d ' '; }
full="${FULLPARAM:?run it through run_train.sh}"
echo "preflight: $(basename "$CONFIG")"

# Data, model, code
is "training file $TRAIN_FILE" test -s "$TRAIN_FILE"
if [ -n "${TRAIN_SHA256:-}" ]; then
  is "its sha256" bash -c 'echo "$TRAIN_SHA256  $TRAIN_FILE" | sha256sum -c --quiet'
fi
is "model $MODEL_PATH: every shard whole" python3 "$HERE/../eval/export_fullparam.py" bundle "$MODEL_PATH"
want=$([ "$full" = 1 ] && echo bf16 || echo fp4)
is "its routed experts are $want" python3 - "$MODEL_PATH" "$want" <<'PY'
import json, sys

c = json.load(open(f"{sys.argv[1]}/config.json"))
q = c.get("quantization_config") or c["text_config"]["quantization_config"]
sys.exit((q.get("expert_dtype") == "bf16") != (sys.argv[2] == "bf16"))
PY
is "patched Megatron-Core" test -d "${MEGATRON_DSV4:-$DATA_ROOT/megatron_dsv4}/megatron"

# GPUs
idle="$(rocm-smi --showmeminfo vram 2> /dev/null | awk '/Used Memory/ && $NF < 3e9' | wc -l)"
is "$idle of ${GPUS_PER_NODE:-8} GPUs idle" test "$idle" = "${GPUS_PER_NODE:-8}"

# Host memory. The page cache counts as available, but pinning ~1.1 TB waits for its reclaim: the
# launcher and the trainer drop the model's pages; the free memory shows whether other files fill it.
mem="$(awk '/MemAvailable/ {printf "%d", $2 / 1e6}' /proc/meminfo)"
need="${MIN_HOST_GB:-$((full * 2000))}"
is "host memory available $mem GB, need $need" test "$mem" -ge "$need"
echo "       free now, by socket: $(awk '/MemFree/ {printf "%d GB  ", $4 / 1e6}' /sys/devices/system/node/node*/meminfo)"

# Disk
if [ "$full" = 1 ]; then
  mkdir -p "$OPTSTATE_DIR" && rm -f "$OPTSTATE_DIR"/rank*.exp_avg.bin "$OPTSTATE_DIR"/rank*.exp_avg_sq.bin
  kind="$(df --output=fstype "$OPTSTATE_DIR" | tail -n 1)"
  is "OPTSTATE_DIR is on a local file system ($kind)" bash -c "[[ '$kind' != nfs* && '$kind' != lustre ]]"
  where="$OPTSTATE_DIR" need="${MIN_NVME_GB:-1800}"      # ~1.1 TB of moments, ~0.55 TB of trained weights
else
  where="$DATA_ROOT" need="${MIN_NVME_GB:-20}"
fi
is "$(free_gb "$where") GB free at $where, need $need" test "$(free_gb "$where")" -ge "$need"

# NICs, two nodes
if [ -n "${RAY_ROLE:-}" ]; then
  is "interface ${NCCL_SOCKET_IFNAME:-(NCCL_SOCKET_IFNAME unset)}" test -d "/sys/class/net/${NCCL_SOCKET_IFNAME:-none}"
  for hca in $(tr ',' ' ' <<< "${NCCL_IB_HCA:-none}"); do
    is "RDMA device $hca" test -d "/sys/class/infiniband/${hca%%:*}"
  done
fi
[ "$bad" = 0 ] && echo "preflight: ready" || echo "preflight: NOT READY"
exit "$bad"
