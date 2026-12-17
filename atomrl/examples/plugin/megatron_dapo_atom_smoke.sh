#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

# Qwen3-30B-A3B DAPO 4k smoke on a Megatron host (slime, vime, or miles) with
# AtomRL plugged into all three of the host's pieces:
#   actor        --custom-megatron-init-path / --custom-model-provider-path
#                build the AtomRL/Lumen Megatron model
#   rollout      ATOMRL_PLUGIN_ROLLOUT=atom: the init hook starts one ATOM
#                engine per trainer GPU (colocated, 0.40 of its memory) and
#                --rollout-function-path generates with it; the host starts no
#                SGLang/vLLM engine of its own
#   weight sync  the host's Megatron-to-HF export, then an ATOM reload
#                (slime/vime: --update-weight-transport disk; miles: HF export)
#
# The recipe is examples/DAPO/configs/dapo_qwen3moe_a3b_ray_vllm_verlref_4k_smoke.yaml:
# 2048 prompt + 4096 response, 8 prompts x n=16 (24 sampled per round), lr 1e-6
# no warmup, wd 0.1, clip_grad 1.0, clip 0.2/0.28/10, token-mean loss, overlong
# buffer 512/1.0, groups filtered on nonzero accuracy std (10 rounds max),
# token-level TIS C=2.0, temperature/top_p/top_k 1.0/1.0/-1, BF16 router,
# seed 10086, 3 steps.
#
# Usage: FRAMEWORK=slime DATA_ROOT=/data bash examples/plugin/megatron_dapo_atom_smoke.sh
set -euo pipefail

: "${FRAMEWORK:?Set FRAMEWORK to slime, vime, or miles}"
: "${DATA_ROOT:?Set DATA_ROOT to the prepared AtomRL data root}"
case "${FRAMEWORK}" in
    slime) HOST_ROOT="${SLIME_ROOT:-/workspace/slime}" ;;
    vime) HOST_ROOT="${VIME_ROOT:-/workspace/vime}" ;;
    miles) HOST_ROOT="${MILES_ROOT:-/workspace/miles}" ;;
    *) echo "unsupported FRAMEWORK=${FRAMEWORK}" >&2; exit 2 ;;
esac

STEPS="${STEPS:-3}"
MODEL="${MODEL:-${DATA_ROOT}/models/Qwen3-30B-A3B-Base}"
SOURCE_DATA="${DATA_ROOT}/data_cached/qwen3-8b-maxprompt1024/dapo-math-17k.filtered.parquet"
WORK_DIR="${WORK_DIR:-${DATA_ROOT}/plugin-runs/${FRAMEWORK}-dapo-qwen3moe-a3b}"
LOG="${LOG:-${WORK_DIR}/run-$(date +%Y%m%d-%H%M%S).log}"
WEIGHT_DIR="${ATOMRL_PLUGIN_WEIGHT_DIR:-/dev/shm/atomrl-plugin-weights}"
mkdir -p "${WORK_DIR}" "$(dirname "${LOG}")" "${WEIGHT_DIR}"

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export NCCL_TIMEOUT=7200
export HIP_FORCE_DEV_KERNARG=1
export HSA_NO_SCRATCH_RECLAIM=1
export ATOMRL_FP32_MOE_ROUTER=0
export ATOMRL_PLUGIN_ROLLOUT=atom
export ATOMRL_PLUGIN_WEIGHT_DIR="${WEIGHT_DIR}"
export ATOMRL_PLUGIN_ATOM_TP="${ATOMRL_PLUGIN_ATOM_TP:-1}"
export ATOMRL_PLUGIN_ATOM_MAX_NUM_SEQS="${ATOMRL_PLUGIN_ATOM_MAX_NUM_SEQS:-256}"
# vLLM's 0.30 in the native recipe leaves ATOM no KV cache: ATOM's budget also
# covers non-torch memory next to the 57 GB of TP=1 BF16 weights.
export ATOMRL_PLUGIN_ATOM_GPU_MEMORY_UTILIZATION="${ATOMRL_PLUGIN_ATOM_GPU_MEMORY_UTILIZATION:-0.40}"
export ATOMRL_PLUGIN_OVERLONG_BUFFER_LEN=512
export ATOMRL_PLUGIN_OVERLONG_PENALTY=1.0
export ATOMRL_PLUGIN_MAX_SAMPLING_ROUNDS=10
unset CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES 2>/dev/null || true
# The hosts select GPUs by node-local id, so Ray must not narrow
# HIP_VISIBLE_DEVICES per actor; only miles opts out of it by itself.
export RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES=1

# The hosts read a flat prompt/label table; AtomRL's prepared parquet nests the
# answer under reward_model.ground_truth.
HOST_DATA="${WORK_DIR}/dapo-math-17k.host.parquet"
if [[ ! -f "${HOST_DATA}" ]]; then
    python3 - "${SOURCE_DATA}" "${HOST_DATA}" <<'PY'
import sys

import pandas as pd

frame = pd.read_parquet(sys.argv[1])
pd.DataFrame(
    {
        "prompt": frame["prompt"].map(lambda messages: [dict(m) for m in messages]),
        "label": frame["reward_model"].map(lambda reward: reward["ground_truth"]),
    }
).to_parquet(sys.argv[2])
PY
fi

HOOKS="atomrl.plugin.${FRAMEWORK}.hooks"
PLUGIN_ARGS=(
    --custom-megatron-init-path "${HOOKS}.custom_megatron_init"
    --custom-model-provider-path "${HOOKS}.custom_model_provider"
    --custom-megatron-before-train-step-hook-path "${HOOKS}.custom_megatron_before_train_step_hook"
    --custom-megatron-before-log-prob-hook-path "${HOOKS}.custom_megatron_before_log_prob_hook"
    --rollout-function-path "${HOOKS}.generate_rollout"
    --custom-reward-post-process-path atomrl.plugin.dapo_reward.overlong_reward_post_process
    --dynamic-sampling-filter-path
        "${FRAMEWORK}.rollout.filter_hub.dynamic_sampling_filters.check_reward_nonzero_std"
)

cd "${HOST_ROOT}"
if [[ "${FRAMEWORK}" == miles ]]; then
    read -r -a MODEL_ARGS <<< "$(python3 miles/utils/external_utils/model_args_utils.py qwen3-30B-A3B)"
    HOST_ARGS=(
        # No local engines: ATOM, started by the init hook, serves rollout.
        --debug-train-only
        # --save-hf only enables the HF exporter the weight sync reuses;
        # with no save interval nothing is saved.
        --save-hf "${WORK_DIR}/hf-{rollout_id}"
        --num-gpus-per-node 8
    )
else
    MODEL_ARGS_ROTARY_BASE=1000000 source scripts/models/qwen3-30B-A3B.sh
    HOST_ARGS=(
        --colocate
        --rollout-num-gpus 0
        --no-offload-train
        --no-offload-rollout
        --update-weight-transport disk
        --update-weight-disk-dir "${WEIGHT_DIR}"
    )
fi
# BF16 router, as in the verlref recipe.
FILTERED_MODEL_ARGS=()
skip=0
for arg in "${MODEL_ARGS[@]}"; do
    if (( skip )); then skip=0; continue; fi
    if [[ "${arg}" == --moe-router-dtype ]]; then skip=1; continue; fi
    FILTERED_MODEL_ARGS+=("${arg}")
done

ray stop --force >/dev/null 2>&1 || true
ray start --head --num-gpus 8 --disable-usage-stats >/dev/null
trap 'ray stop --force >/dev/null 2>&1 || true' EXIT
export RAY_ADDRESS=auto

echo "=== ${FRAMEWORK} + AtomRL plugin: Qwen3-30B-A3B DAPO 4k smoke (${STEPS} steps) ==="
echo "    LOG=${LOG}"
python3 -u train.py \
    --actor-num-nodes 1 \
    --actor-num-gpus-per-node 8 \
    "${HOST_ARGS[@]}" \
    "${FILTERED_MODEL_ARGS[@]}" \
    --hf-checkpoint "${MODEL}" \
    --ref-load "${MODEL}" \
    --prompt-data "${HOST_DATA}" \
    --input-key prompt \
    --label-key label \
    --apply-chat-template \
    --rollout-shuffle \
    --rollout-seed 10086 \
    --seed 10086 \
    --rm-type dapo \
    --reward-key score \
    --num-rollout "${STEPS}" \
    --rollout-batch-size 8 \
    --n-samples-per-prompt 16 \
    --over-sampling-batch-size 24 \
    --global-batch-size 128 \
    --rollout-max-prompt-len 2048 \
    --rollout-max-response-len 4096 \
    --rollout-temperature 1.0 \
    --rollout-top-p 1.0 \
    --rollout-top-k -1 \
    --advantage-estimator grpo \
    --kl-coef 0.0 \
    --entropy-coef 0.0 \
    --eps-clip 0.2 \
    --eps-clip-high 0.28 \
    --eps-clip-c 10.0 \
    --calculate-per-token-loss \
    --use-tis \
    --tis-clip 2.0 \
    --optimizer adam \
    --lr 1e-6 \
    --lr-decay-style constant \
    --lr-warmup-iters 0 \
    --weight-decay 0.1 \
    --adam-beta1 0.9 \
    --adam-beta2 0.999 \
    --clip-grad 1.0 \
    --tensor-model-parallel-size 1 \
    --pipeline-model-parallel-size 1 \
    --expert-model-parallel-size 8 \
    --expert-tensor-parallel-size 1 \
    --use-distributed-optimizer \
    --recompute-granularity full \
    --recompute-method uniform \
    --recompute-num-layers 1 \
    --micro-batch-size 1 \
    --attention-dropout 0.0 \
    --hidden-dropout 0.0 \
    --accumulate-allreduce-grads-in-fp32 \
    --attention-softmax-in-fp32 \
    "${PLUGIN_ARGS[@]}" \
    2>&1 | tee "${LOG}"
