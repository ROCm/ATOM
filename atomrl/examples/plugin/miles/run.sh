#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 ZhangDanyang-AMD
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

# Launch Qwen3-8B training on miles with AtomRL Megatron/Lumen hooks.
set -euo pipefail

: "${DATA_ROOT:?Set DATA_ROOT to the prepared AtomRL data root}"
: "${MILES_ROOT:?Set MILES_ROOT to the miles repository}"

STEPS="${STEPS:-3}"
MODEL="${DATA_ROOT}/models/Qwen3-8B-Base"
TRAIN_DATA="${DATA_ROOT}/data_cached/qwen3-8b-maxprompt1024/dapo-math-17k.filtered.parquet"
LOG="${LOG:-${DATA_ROOT}/logs/miles-plugin-qwen3-8b-$(date +%Y%m%d-%H%M%S).log}"
SAVE_ROOT="${SAVE_ROOT:-${DATA_ROOT}/checkpoints/miles-plugin-qwen3-8b}"
TRAIN_FP8="${TRAIN_FP8:-0}"
mkdir -p "$(dirname "${LOG}")" "${SAVE_ROOT}"

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export NCCL_TIMEOUT=7200
if [[ "${TRAIN_FP8}" == 1 ]]; then
    export ATOMRL_PLUGIN_TRAIN_FP8=1
    export LUMEN_FP8=1 FP8_PARAM_MANAGER=0 LUMEN_NORM=1
    export LUMEN_FP8_SCALING=blockwise2d LUMEN_FP8_FORMAT=fp8_e4m3
    export LUMEN_FP8_BLOCK_SIZE=128 LUMEN_FP8_ATTN=none
else
    unset ATOMRL_PLUGIN_TRAIN_FP8
fi

python3 - <<'PY'
from atomrl.plugin.miles.hooks import (
    custom_megatron_before_log_prob_hook,
    custom_megatron_before_train_step_hook,
    custom_megatron_init,
    custom_megatron_post_save_hook,
    custom_model_provider,
    custom_update_weight_post_write,
    generate_rollout,
)
from atomrl.plugin.miles.lifecycle import setup_atom_manager, teardown_atom_manager

print("AtomRL miles hooks: importable")
PY

PLUGIN_ARGS=(
    --custom-megatron-init-path
        atomrl.plugin.miles.hooks.custom_megatron_init
    --custom-model-provider-path
        atomrl.plugin.miles.hooks.custom_model_provider
    --custom-megatron-before-train-step-hook-path
        atomrl.plugin.miles.hooks.custom_megatron_before_train_step_hook
    --custom-megatron-before-log-prob-hook-path
        atomrl.plugin.miles.hooks.custom_megatron_before_log_prob_hook
    --custom-megatron-post-save-hook-path
        atomrl.plugin.miles.hooks.custom_megatron_post_save_hook
)

cd "${MILES_ROOT}"
MODEL_ARGS_LINE="$(
    python3 miles/utils/external_utils/model_args_utils.py qwen3-8B
)"
read -r -a MODEL_ARGS <<< "${MODEL_ARGS_LINE}"

python3 -u train.py \
    --actor-num-nodes 1 \
    --actor-num-gpus-per-node 8 \
    --colocate \
    "${MODEL_ARGS[@]}" \
    --hf-checkpoint "${MODEL}" \
    --prompt-data "${TRAIN_DATA}" \
    --input-key prompt \
    --apply-chat-template \
    --rm-type deepscaler \
    --num-rollout "${STEPS}" \
    --rollout-batch-size 128 \
    --micro-batch-size 1 \
    --n-samples-per-prompt 16 \
    --rollout-max-response-len 2048 \
    --global-batch-size 2048 \
    --lr 1.0e-6 \
    --lr-warmup-iters 10 \
    --advantage-estimator grpo \
    --save "${SAVE_ROOT}/megatron" \
    --save-hf "${SAVE_ROOT}/hf-{}" \
    --save-interval 1 \
    --update-weight-transfer-mode broadcast \
    --tensor-model-parallel-size 1 \
    --pipeline-model-parallel-size 1 \
    "${PLUGIN_ARGS[@]}" \
    2>&1 | tee "${LOG}"
