#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# Trains the triage model inside the AtomRL image: sets up label SFT, then hands over to ../../run_dsv41.sh,
# which sets the environment, starts Ray and runs the trainer. examples/run.sh starts the containers and
# calls this on each node (../README.md); by hand:
#
#   CONFIG=configs/label_sft_dsv41_flash_lora_1node.yaml TRAIN_FILE=... DATA_ROOT=... RL_ROOT=... bash train/run_train.sh
#   CONFIG=configs/label_sft_dsv41_flash_fullparam_2node.yaml RAY_ROLE=head|worker|driver NODE_IP=... HEAD_IP=... ... \
#     bash train/run_train.sh
#
#   CONFIG        one of ../configs, by path or by name
#   TRAIN_FILE    the training parquet (../data/FORMAT.md)
#   TRAIN_SHA256  its hash, checked before the start when set
#   MODEL_PATH    fullparam: the checkpoint with BF16 routed experts [$DATA_ROOT/models/DeepSeek-V4.1-Flash-bf16experts]
#                 lora: the released one [$DATA_ROOT/models/DeepSeek-V4.1-Flash]
#   STEPS, SEED   [the config's]
#   OPTSTATE_DIR  fullparam: local NVMe, at the same path on both nodes [$DATA_ROOT/optstate]
#   SAVE_DIR      where the trained weights go, on the nodes' own disks; "" saves nothing
#                 [fullparam: $OPTSTATE_DIR/trained-<log name>, lora: $DATA_ROOT/fde_triage/<log name>]
#   LABEL_SFT_PREFIX, LABEL_SFT_SUFFIX   the opening of the answer before the label, and the text after it
#   PREFLIGHT=0   skip preflight.sh
#   EXTRA_OVERRIDE   more key=value overrides of the config
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RECIPE="$(dirname "$HERE")" EX="$(dirname "$(dirname "$HERE")")"
: "${DATA_ROOT:?}" "${RL_ROOT:?}" "${TRAIN_FILE:?the training parquet}" "${CONFIG:?a config of ../configs}"
# examples/run.sh names it from atomrl/, a user perhaps from here: the name is what counts.
CONFIG="$RECIPE/configs/$(basename "$CONFIG")"
[ -f "$CONFIG" ] || { echo "no $CONFIG" >&2; exit 2; }
seed="${SEED:-$(sed -n 's/^seed: //p' "$CONFIG")}"
export STEPS="${STEPS:-$(sed -n 's/^num_training_steps: //p' "$CONFIG")}" VAL_FILE=""
export LOG="${LOG:-$DATA_ROOT/logs/triage-$(date +%Y%m%d-%H%M%S).log}"
run="$(basename "$LOG" .log)"
if grep -q '^ *expert_optimizer_stream:' "$CONFIG"; then
  export FULLPARAM=1 OPTSTATE_DIR="${OPTSTATE_DIR:-$DATA_ROOT/optstate}"
  MODEL_PATH="${MODEL_PATH:-$DATA_ROOT/models/DeepSeek-V4.1-Flash-bf16experts}"
  SAVE_DIR="${SAVE_DIR-$OPTSTATE_DIR/trained-$run}"
else
  export FULLPARAM=0
  MODEL_PATH="${MODEL_PATH:-$DATA_ROOT/models/DeepSeek-V4.1-Flash}"
  SAVE_DIR="${SAVE_DIR-$DATA_ROOT/fde_triage/$run}"
fi
export CONFIG MODEL_PATH LABEL_SFT_SAVE_DIR="$SAVE_DIR"
export EXTRA_OVERRIDE="seed=$seed reward.shuffle_seed=$seed ${EXTRA_OVERRIDE:-}"
# The container is root: no __pycache__ of root's in the checkout.
export PYTHONDONTWRITEBYTECODE=1
export LABEL_SFT=1 PYTHONPATH="$HERE/hook:$HERE${PYTHONPATH:+:$PYTHONPATH}"

# Each node checks itself before its Ray starts; the driver comes after both.
if [ "${PREFLIGHT:-1}" = 1 ] && [ "${RAY_ROLE:-}" != driver ]; then
  bash "$HERE/preflight.sh"
fi
echo "label SFT: $(basename "$CONFIG"), seed $seed, $STEPS steps, trained weights to ${SAVE_DIR:-nowhere}"
exec bash "$EX/run_dsv41.sh"
