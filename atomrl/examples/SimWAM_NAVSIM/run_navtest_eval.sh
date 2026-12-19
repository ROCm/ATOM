#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

# NAVSIM navtest inference for a LoRA-merged FlowGRPO checkpoint with SimWAM's eval script;
# the trajectories it saves are then scored with the official PDM weights.
# Applies patches/eval_navsim_lumen.patch to the SimWAM checkout once (merged-checkpoint
# loading and the Lumen entries of LUMEN_PATCH inside the eval).
#
# Usage (container):
#   WORK=/path/to/work CKPT=/path/to/step_020000.pt bash run_navtest_eval.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NAVSIM_DATA_SPLIT=test
source "$HERE/env.sh"
CKPT="${CKPT:?Set CKPT to a LoRA-merged checkpoint, e.g. step_020000.pt}"
OUT="${OUT:-$SIMWAM/evaluate_results/navtest}"
NPROC="${NPROC:-4}"
MASTER_PORT="${MASTER_PORT:-27891}"

export NAVSIM_SPLIT=navtest
export HYDRA_FULL_ERROR=1
mkdir -p "$OUT"

EVAL_PY="$SIMWAM/experiments/navsim/eval_navsim.py"
if grep -q "import lumen_flags" "$EVAL_PY"; then
  # an earlier version of the patch; SimWAM is otherwise unmodified
  git -C "$SIMWAM" checkout -- experiments/navsim/eval_navsim.py
fi
if ! grep -q "Lumen patches enabled" "$EVAL_PY"; then
  git -C "$SIMWAM" apply "$HERE/patches/eval_navsim_lumen.patch"
fi

cd "$SIMWAM"
torchrun \
  --nproc_per_node "$NPROC" \
  --nnodes 1 \
  --master_port "$MASTER_PORT" \
  experiments/navsim/eval_navsim.py \
  task=navsim_grpo_action_pdm_384x672_flowgrpo_lora \
  "ckpt=${CKPT}" \
  experiment_name=navtest \
  model.redirect_common_files=false \
  '~model.checkpoint_path' \
  data.train.video_frame_mode=current_only \
  data.train.num_frames=1 \
  EVALUATION.save_videos=false \
  EVALUATION.save_gt_video=false \
  EVALUATION.num_inference_steps=10 \
  "EVALUATION.output_dir=${OUT}" \
  "$@"
