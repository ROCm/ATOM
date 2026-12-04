#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

# FlowGRPO for SimWAM's action expert on NAVSIM, with the runtime patches of this directory.
# SimWAM ($SIMWAM_ROOT, default $WORK/src/SimWAM) stays unmodified.
#
# Usage (container):
#   WORK=/path/to/work RUN_NAME=<name> NPROC=4 CUDA_VISIBLE_DEVICES=4,5,6,7 bash run_grpo.sh \
#     data.train.scene_filter=$WORK/simwam/navtrain_pdm_score_below0p9_complete.yaml
# Extra Hydra overrides are appended after the ones below. The run directory is $WORK/runs/$RUN_NAME:
# train.log, SimWAM's outputs and checkpoints (checkpoints/weights/). wandb.enabled=true logs to W&B,
# online when WANDB_API_KEY is set, offline otherwise.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ATOMRL_ROOT="$(cd "$HERE/../.." && pwd)"
SIMWAM="${SIMWAM_ROOT:-${WORK:?set WORK or SIMWAM_ROOT}/src/SimWAM}"
NPROC="${NPROC:-4}"
TRAIN_PY="${TRAIN_PY:-$HERE/train_grpo.py}"
MASTER_PORT="${MASTER_PORT:-29531}"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-$CUDA_VISIBLE_DEVICES}"
fi
# optimization switches (options.py); configs/optimizations_bitexact.yaml for the bit-identical mode
export OPT_CONFIG="${OPT_CONFIG:-$HERE/configs/optimizations.yaml}"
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
# manual_dp on (default) manual_dp.py switches it off before the trainer is built.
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

# DiffSynth-Studio/Wan-Series-Converted-Safetensors is gated: use the Wan-AI/Wan2.2-TI2V-5B VAE and
# T5 checkpoints directly (model.redirect_common_files=false).
CFG_OVERRIDES=(
  task=navsim_grpo_action_pdm_384x672_flowgrpo_lora
  model.redirect_common_files=false
  num_workers=4
  max_steps=20000
  save_every=1000
  grpo.eval.num_batches=8
)

RUN_NAME="${RUN_NAME:-simwam-navsim-$(date +%Y%m%d-%H%M%S)}"
RUN_DIR="${WORK:-$SIMWAM}/runs/$RUN_NAME"
mkdir -p "$RUN_DIR"
export WANDB_DIR="$RUN_DIR"
if [[ -n "${WANDB_API_KEY:-}" ]]; then WANDB_MODE="${WANDB_MODE:-online}"; else WANDB_MODE=offline; fi

cd "$SIMWAM"
torchrun \
  --nnodes 1 \
  --nproc_per_node "$NPROC" \
  --master_port "$MASTER_PORT" \
  "$TRAIN_PY" \
  "output_dir=$RUN_DIR" \
  "wandb.name=$RUN_NAME" \
  "wandb.mode=$WANDB_MODE" \
  "${CFG_OVERRIDES[@]}" \
  "$@" 2>&1 | tee "$RUN_DIR/train.log"
