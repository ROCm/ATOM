#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

# FlowGRPO for SimWAM's action expert on NAVSIM, with the runtime patches of this directory.
# SimWAM ($SIMWAM_ROOT, default $WORK/src/SimWAM) stays unmodified.
#
# Usage (container):
#   WORK=/path/to/work NPROC=4 CUDA_VISIBLE_DEVICES=4,5,6,7 bash run_grpo.sh \
#     data.train.scene_filter=$WORK/simwam/navtrain_pdm_score_below0p9_complete.yaml
# Extra Hydra overrides are appended after the config file.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ATOMRL_ROOT="$(cd "$HERE/../.." && pwd)"
SIMWAM="${SIMWAM_ROOT:-${WORK:?set WORK or SIMWAM_ROOT}/src/SimWAM}"
NPROC="${NPROC:-4}"
CONFIG="${CONFIG:-$HERE/configs/simwam_navsim_grpo.yaml}"
TRAIN_PY="${TRAIN_PY:-$HERE/train_grpo.py}"
MASTER_PORT="${MASTER_PORT:-29531}"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-$CUDA_VISIBLE_DEVICES}"
fi
# hf_attn_patch keeps the log-probs of the original example (torch SDPA changes them);
# aiter_conv moves the VAE convolutions to AITER and is not bit-identical to torch.
export LUMEN_ENABLE="${LUMEN_ENABLE:-hf_attn_patch,aiter_conv}"
export SIMWAM_ROOT="$SIMWAM"
export DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-$SIMWAM/checkpoints}"

export NUPLAN_MAP_VERSION="${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-${SIMWAM}/data/navsim/maps}"
export NAVSIM_EXP_ROOT="${NAVSIM_EXP_ROOT:-${SIMWAM}/runs}"
export NAVSIM_DEVKIT_ROOT="${NAVSIM_DEVKIT_ROOT:-${SIMWAM}/navsim}"
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-${SIMWAM}/data/navsim}"
export NAVSIM_LOG_PATH="${NAVSIM_LOG_PATH:-${OPENSCENE_DATA_ROOT}/navsim_logs/trainval}"
export NAVSIM_SENSOR_BLOBS_PATH="${NAVSIM_SENSOR_BLOBS_PATH:-${OPENSCENE_DATA_ROOT}/sensor_blobs/trainval}"
export NAVSIM_METRIC_CACHE_PATH="${NAVSIM_METRIC_CACHE_PATH:-${SIMWAM}/data/metric_cache_navtrain}"
export PYTHONPATH="${ATOMRL_ROOT}:${SIMWAM}/src:${NAVSIM_DEVKIT_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
# The trainer requires Accelerate's DeepSpeed mode for multi-GPU runs; with
# SIMWAM_GRPO_MANUAL_DP=1 (default) manual_dp.py switches it off before the trainer is built.
export ACCELERATE_USE_DEEPSPEED=true
export ACCELERATE_DEEPSPEED_CONFIG_FILE="${SIMWAM}/scripts/ds_configs/ds_zero1_config.json"

for required_dir in \
  "${NUPLAN_MAPS_ROOT}" \
  "${NAVSIM_DEVKIT_ROOT}/navsim" \
  "${NAVSIM_LOG_PATH}" \
  "${NAVSIM_SENSOR_BLOBS_PATH}" \
  "${NAVSIM_METRIC_CACHE_PATH}"; do
  if [[ ! -d "${required_dir}" ]]; then
    echo "Error: required directory does not exist: ${required_dir}" >&2
    exit 1
  fi
done

mapfile -t CFG_OVERRIDES < <(python3 - "$CONFIG" <<'PY'
import sys
for raw in open(sys.argv[1], encoding="utf-8"):
    line = raw.split("#", 1)[0].strip()
    if not line or ":" not in line:
        continue
    key, val = line.split(":", 1)
    key, val = key.strip(), val.strip().strip("'").strip('"')
    if key and val and not key.startswith("-"):
        print(f"{key}={val}")
PY
)

TASK_BASENAME="train_grpo"
for arg in "${CFG_OVERRIDES[@]}" "$@"; do
  case "${arg}" in
    task=*)
      cfg="${arg#task=}"
      TASK_BASENAME="${cfg%.yaml}"
      ;;
  esac
done
RUN_ID="${RUN_ID:-$(date +%Y-%m-%d_%H-%M-%S)}"

cd "$SIMWAM"
exec torchrun \
  --nnodes 1 \
  --nproc_per_node "$NPROC" \
  --master_port "$MASTER_PORT" \
  "$TRAIN_PY" \
  "output_dir=./runs/grpo/${TASK_BASENAME}/${RUN_ID}" \
  "wandb.name=${TASK_BASENAME}" \
  "${CFG_OVERRIDES[@]}" \
  "$@"
