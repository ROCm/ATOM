#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# atomrl/lumen/examples/qwen3-30b-a3b -> atomrl (the directory holding the
# importable atomrl package).
ATOMRL_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
IMAGE_NAME=${IMAGE_NAME:-zhangdanyangamd/lumen:qwen3-30b-a3b-350x-pretrain260829-multistream}
COMMAND=${COMMAND:-"bash run_qwen3_30b_a3b_megatron.sh"}
HOST_ASSET_ROOT=${HOST_ASSET_ROOT:-/dev/shm/qwen3-30b-a3b}
# AITER checkout mounted over the image's AITER tree. Use mainline ROCm/aiter
# (it provides aiter.ops.triton.moe.sonicmoe and needs FlyDSL >= 0.5.0 in the
# image). The older lumen/moe branch layout (79c1a41) is no longer supported.
# Empty keeps the AITER tree baked into the image. The default image's AITER
# is too old (no `_compute_scale_and_quant`, FlyDSL 0.3.2), so with it AITER_ROOT
# must be set: see "Reproduction setup" in README.md.
AITER_ROOT=${AITER_ROOT:-}
FLYDSL_ROOT=${FLYDSL_ROOT:-/home/leiwu/FlyDSL}
# Core 0.18.2 provides get_batch_on_this_cp_rank in megatron.core.utils.
# Mount ROCm Megatron-LM for megatron.training and checkpoint conversion.
# Mounted at /workspace/Megatron-LM, which is already on PYTHONPATH.
MEGATRON_ROOT=${MEGATRON_ROOT:-}

if [ ! -f "${ATOMRL_ROOT}/atomrl/lumen/__init__.py" ]; then
    echo "ERROR: atomrl package not found under ${ATOMRL_ROOT}" >&2
    exit 2
fi

AITER_ARGS=()
if [ -n "${AITER_ROOT}" ]; then
    # Mainline: aiter/ops/triton/moe/sonicmoe.py.
    if [ ! -f "${AITER_ROOT}/aiter/ops/triton/moe/sonicmoe.py" ]; then
        echo "ERROR: AITER_ROOT=${AITER_ROOT} has no SonicMoE kernels" \
            "(expected aiter/ops/triton/moe/sonicmoe.py)" >&2
        exit 2
    fi
    AITER_ARGS+=(--volume "${AITER_ROOT}:/workspace/Lumen/third_party/aiter")
fi

MEGATRON_ARGS=()
if [ -n "${MEGATRON_ROOT}" ]; then
    if [ ! -f "${MEGATRON_ROOT}/megatron/training/utils.py" ]; then
        echo "ERROR: MEGATRON_ROOT=${MEGATRON_ROOT} has no megatron/training/utils.py" >&2
        exit 2
    fi
    MEGATRON_ARGS+=(--volume "${MEGATRON_ROOT}:/workspace/Megatron-LM")
fi

NCCL_ENV_ARGS=()
for _v in \
    NCCL_MIN_P2P_NCHANNELS NCCL_MIN_CTAS NCCL_NCHANNELS_PER_NET_PEER \
    NCCL_NVLS_ENABLE NCCL_DEBUG NCCL_PROTO NCCL_ALGO \
    NCCL_MIN_NCHANNELS NCCL_MAX_NCHANNELS NCCL_P2P_NET_CHUNKSIZE \
    NCCL_BUFFSIZE NCCL_IB_DISABLE NCCL_SOCKET_IFNAME \
    RCCL_MSCCL_ENABLE TORCH_NCCL_AVOID_RECORD_STREAMS
do
    if [ -n "${!_v:-}" ]; then
        NCCL_ENV_ARGS+=(--env "${_v}=${!_v}")
    fi
done

FLYDSL_ARGS=()
if [[ "${SONIC_MOE_GEMM_BACKEND:-triton}" == flydsl* ]]; then
    if [ ! -f "${FLYDSL_ROOT}/kernels/moe/sonic.py" ]; then
        echo "ERROR: FlyDSL SonicMoE not found under ${FLYDSL_ROOT}" >&2
        exit 2
    fi
    FLYDSL_ARGS+=(
        --volume "${FLYDSL_ROOT}:/workspace/FlyDSL"
        --volume lumen-qwen3-flydsl-cache:/root/.flydsl
    )
fi

docker run --rm --init \
    "${NCCL_ENV_ARGS[@]}" \
    "${AITER_ARGS[@]}" \
    "${MEGATRON_ARGS[@]}" \
    "${FLYDSL_ARGS[@]}" \
    --device=/dev/kfd \
    --device=/dev/dri \
    --group-add video \
    --group-add render \
    --ipc=host \
    --network=host \
    --security-opt=seccomp=unconfined \
    --cap-add=SYS_PTRACE \
    --shm-size=64G \
    --volume "${ATOMRL_ROOT}:/workspace/atomrl" \
    --volume "${HOST_ASSET_ROOT}:/nobackup" \
    --volume lumen-qwen3-triton-cache:/root/.triton \
    --workdir /workspace/atomrl/lumen/examples/qwen3-30b-a3b \
    --env PYTHONPATH=/workspace/atomrl:/workspace/Lumen/third_party/aiter:/workspace/FlyDSL:/workspace/Megatron-LM \
    --env MOE_IMPL="${MOE_IMPL:-sequential}" \
    --env TRAIN_STEPS="${TRAIN_STEPS:-20}" \
    --env SEQ_LEN="${SEQ_LEN:-4096}" \
    --env MBS="${MBS:-1}" \
    --env GBS="${GBS:-8}" \
    --env AUX_LOSS_COEFF="${AUX_LOSS_COEFF:-1e-3}" \
    --env LR="${LR:-1e-5}" \
    --env MIN_LR="${MIN_LR:-0}" \
    --env MODEL_PATH="${MODEL_PATH:-}" \
    --env DATA_PATH="${DATA_PATH:-}" \
    --env MEGATRON_LOAD_PATH="${MEGATRON_LOAD_PATH:-}" \
    --env LR_WARMUP_ITERS="${LR_WARMUP_ITERS:-2}" \
    --env MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}" \
    --env MASTER_PORT="${MASTER_PORT:-29500}" \
    --env RUN_SUFFIX="${RUN_SUFFIX:-}" \
    --env EXPERT_BACKEND="${EXPERT_BACKEND:-te_grouped}" \
    --env LUMEN_NORM="${LUMEN_NORM:-1}" \
    --env FUSED_ROUTER="${FUSED_ROUTER:-0}" \
    --env LUMEN_MOE_FUSED_ROUTER="${LUMEN_MOE_FUSED_ROUTER:-${FUSED_ROUTER:-0}}" \
    --env MOE_DISPATCH_OVERLAP="${MOE_DISPATCH_OVERLAP:-0}" \
    --env MOE_GLOBAL_EXPERT_LAYOUT="${MOE_GLOBAL_EXPERT_LAYOUT:-0}" \
    --env PYTORCH_TUNABLEOP_ENABLED="${PYTORCH_TUNABLEOP_ENABLED:-0}" \
    --env SONIC_MOE_GEMM_BACKEND="${SONIC_MOE_GEMM_BACKEND:-triton}" \
    --env SONIC_MOE_FLYDSL_NATIVE="${SONIC_MOE_FLYDSL_NATIVE:-1}" \
    --env SONIC_MOE_GROUPED_GEMM_BACKEND="${SONIC_MOE_GROUPED_GEMM_BACKEND:-triton}" \
    --env SONIC_MOE_USE_QWEN3_TUNED_GEMM="${SONIC_MOE_USE_QWEN3_TUNED_GEMM:-1}" \
    --env LUMEN_EXPERT_FUSED_SWIGLU="${LUMEN_EXPERT_FUSED_SWIGLU:-1}" \
    --env SONIC_MOE_MULTISTREAM_PRIORITY="${SONIC_MOE_MULTISTREAM_PRIORITY:-0}" \
    --env SONIC_MOE_LOG_BACKEND="${SONIC_MOE_LOG_BACKEND:-0}" \
    --env SONIC_MOE_TRACE_GEMM="${SONIC_MOE_TRACE_GEMM:-0}" \
    --env SONIC_MOE_TRACE_ALL_RANKS="${SONIC_MOE_TRACE_ALL_RANKS:-0}" \
    --env SONIC_MOE_FP8_GROUPED="${SONIC_MOE_FP8_GROUPED:-1}" \
    --env LUMEN_WEIGHT_QUANT_ONCE="${LUMEN_WEIGHT_QUANT_ONCE:-0}" \
    --env LUMEN_FUSED_QUANT_AMAX="${LUMEN_FUSED_QUANT_AMAX:-0}" \
    --env LUMEN_FUSED_QUANT_SCALE="${LUMEN_FUSED_QUANT_SCALE:-0}" \
    --env LUMEN_FUSED_QUANT_TRANSPOSE_CPP="${LUMEN_FUSED_QUANT_TRANSPOSE_CPP:-0}" \
    --env LUMEN_FUSED_CAST_TRANSPOSE="${LUMEN_FUSED_CAST_TRANSPOSE:-0}" \
    --env LUMEN_FUSED_CAST_TRANSPOSE_V2="${LUMEN_FUSED_CAST_TRANSPOSE_V2:-0}" \
    --env LUMEN_FUSED_NORM_QUANT="${LUMEN_FUSED_NORM_QUANT:-0}" \
    --env LUMEN_FUSED_RESIDUAL_NORM="${LUMEN_FUSED_RESIDUAL_NORM:-0}" \
    --env LUMEN_NORM_CLI="${LUMEN_NORM_CLI:-0}" \
    --env LUMEN_QK_RMSNORM="${LUMEN_QK_RMSNORM:-0}" \
    --env LUMEN_ROUTER_BWD_BF16="${LUMEN_ROUTER_BWD_BF16:-0}" \
    --env LUMEN_LINEAR_CLI="${LUMEN_LINEAR_CLI:-0}" \
    --env LUMEN_FP8_EXPERTS_ONLY="${LUMEN_FP8_EXPERTS_ONLY:-0}" \
    --env NVTE_USE_CUTLASS_GROUPED_GEMM="${NVTE_USE_CUTLASS_GROUPED_GEMM:-0}" \
    --env NVTE_CUTLASS_GROUPED_GEMM_WARN_FALLBACK="${NVTE_CUTLASS_GROUPED_GEMM_WARN_FALLBACK:-0}" \
    --env NVTE_USE_HIPBLASLT="${NVTE_USE_HIPBLASLT:-}" \
    --env NVTE_USE_HIPKITTENS_GEMM="${NVTE_USE_HIPKITTENS_GEMM:-}" \
    --env NVTE_USE_HIPKITTENS_GROUPED_GEMM="${NVTE_USE_HIPKITTENS_GROUPED_GEMM:-}" \
    --env LUMEN_USE_MEGATRON_ATTENTION="${LUMEN_USE_MEGATRON_ATTENTION:-0}" \
    --env LUMEN_ATTN_BACKEND="${LUMEN_ATTN_BACKEND:-csrc}" \
    --env LUMEN_ATTN_BWD_ATOMIC_FP32="${LUMEN_ATTN_BWD_ATOMIC_FP32:-1}" \
    --env FP8_MODE="${FP8_MODE:-bf16}" \
    --env USE_ROCM_AITER_ROPE_BACKEND="${USE_ROCM_AITER_ROPE_BACKEND:-1}" \
    --env MEGATRON_OVERLAP="${MEGATRON_OVERLAP:-1}" \
    --env OVERLAP_MOE_EP_COMM="${OVERLAP_MOE_EP_COMM:-1}" \
    --env LUMEN_MOE_ASYNC_SPLITS="${LUMEN_MOE_ASYNC_SPLITS:-1}" \
    --env LUMEN_MOE_DEVICE_A2A="${LUMEN_MOE_DEVICE_A2A:-1}" \
    --env LUMEN_EXPERT_REMAP="${LUMEN_EXPERT_REMAP:-1}" \
    --env CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-8}" \
    --env MOE_PAD_TO_CAPACITY="${MOE_PAD_TO_CAPACITY:-0}" \
    --env MOE_EXPERT_CAPACITY_FACTOR="${MOE_EXPERT_CAPACITY_FACTOR:-1.0}" \
    --env GRAD_ACC_FUSION="${GRAD_ACC_FUSION:-0}" \
    --env CUDA_GRAPH_IMPL="${CUDA_GRAPH_IMPL:-transformer_engine}" \
    --env CUDA_GRAPH_SCOPE="${CUDA_GRAPH_SCOPE:-attn}" \
    --env CUDA_GRAPH_WARMUP_STEPS="${CUDA_GRAPH_WARMUP_STEPS:-}" \
    --env QWEN_PARITY_DUMP_DIR="${QWEN_PARITY_DUMP_DIR:-}" \
    --env QWEN_PARITY_DUMP_MAX="${QWEN_PARITY_DUMP_MAX:-64}" \
    --env QWEN_PARITY_LOG_LOCAL_LOSS="${QWEN_PARITY_LOG_LOCAL_LOSS:-0}" \
    --env LUMEN_PROFILE_OUTPUT="${LUMEN_PROFILE_OUTPUT:-}" \
    --env LUMEN_PROFILE_STEP="${LUMEN_PROFILE_STEP:-1}" \
    --env TE_HIPBLASLT_ALGO_LOAD="${TE_HIPBLASLT_ALGO_LOAD:-}" \
    --env TE_HIPBLASLT_ALGO_SAVE="${TE_HIPBLASLT_ALGO_SAVE:-}" \
    --env TE_HIPBLASLT_TUNING_RUN_COUNT="${TE_HIPBLASLT_TUNING_RUN_COUNT:-}" \
    --env TE_HIPBLASLT_TUNING_ALGO_COUNT="${TE_HIPBLASLT_TUNING_ALGO_COUNT:-}" \
    "${IMAGE_NAME}" \
    bash -lc "export PYTHONPATH=/workspace/atomrl:\${PYTHONPATH}; ${COMMAND}"
