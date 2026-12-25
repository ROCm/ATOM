#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

# DeepSeek-V4.1-Flash RL: the native Megatron engine trains, colocated ATOM replicas roll out.
#
#   CONFIG=examples/DSv41RL/configs/<config>.yaml bash examples/DSv41RL/run_dsv41.sh
#
# Paths are the container's. DATA_ROOT holds models/, data_cached/, megatron_dsv4/ and logs/
# (see README.md for how each is made); the variables below override the defaults. run.sh sets
# STEPS, LOG, EXTRA_OVERRIDE (extra key=value overrides) and, on two nodes, RAY_ROLE.
#   MODEL_PATH     checkpoint with BF16 routed experts (tools/convert_bf16_experts.py)
#   TRAIN_FILE     training prompts; VAL_FILE the validation set ("" for none), both from prepare_data.py
#   MEGATRON_DSV4  the DeepSeek-V4-patched Megatron-Core (../DAPO/dsv41/megatron/build_megatron_dsv4.sh)
#   OPTSTATE_DIR   where full-parameter runs stream the routed experts' Adam moments: local NVMe
#                  on every node, ~1.1 TB a node for the full model (configs say so where it applies)
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${RL_ROOT:?}"; : "${DATA_ROOT:?}"; : "${CONFIG:?set CONFIG to a config under examples/DSv41RL/configs}"
STEPS="${STEPS:-80}"
MODEL_PATH="${MODEL_PATH:-$DATA_ROOT/models/DeepSeek-V4.1-Flash-bf16experts}"
TRAIN_FILE="${TRAIN_FILE:-$DATA_ROOT/data/dsv41rl/dapo17k_train.parquet}"
VAL_FILE="${VAL_FILE-$DATA_ROOT/data/dsv41rl/dapo17k_heldout256.parquet}"
MEGATRON_DSV4="${MEGATRON_DSV4:-$DATA_ROOT/megatron_dsv4}"
OPTSTATE_DIR="${OPTSTATE_DIR:-$DATA_ROOT/optstate}"
LOG="${LOG:-$DATA_ROOT/logs/dsv41-$(date +%Y%m%d-%H%M%S).log}"
ATOMRL_DIR="${ATOMRL_DIR:-$RL_ROOT/ATOM/atomrl}"
AITER_DIR="${AITER_DIR:-/app/aiter-test}"
ATOM_DIR="${ATOM_DIR:-$RL_ROOT/ATOM}"
[ -d "$MEGATRON_DSV4/megatron" ] || { echo "no $MEGATRON_DSV4/megatron: build it with DAPO/dsv41/megatron/build_megatron_dsv4.sh" >&2; exit 2; }
mkdir -p "$(dirname "$LOG")"
cd "$ATOMRL_DIR"

export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false TORCHDYNAMO_DISABLE=1 HYDRA_FULL_ERROR=1
export NCCL_TIMEOUT=7200 NCCL_CUMEM_ENABLE=0 NCCL_ALGO=Ring
# Two nodes: run.sh hands over the site's RDMA NICs (NCCL_IB_HCA and the rest). One node: no RDMA.
if [ -n "${NCCL_IB_HCA:-}" ]; then
  export NCCL_IB_DISABLE=0 NCCL_NET_GDR_LEVEL="${NCCL_NET_GDR_LEVEL:-3}" NCCL_DMABUF_ENABLE="${NCCL_DMABUF_ENABLE:-1}"
else
  export NCCL_IB_DISABLE=1
fi
[ -n "${NCCL_SOCKET_IFNAME:-}" ] && export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-$NCCL_SOCKET_IFNAME}"
# 4, not 8: at 8 a colocated ATOM and the training ranks open more hardware queues a GPU than the
# scheduler maps at once, and its time slicing suspends the training kernels about 30% of the time.
export GPU_MAX_HW_QUEUES=4
# Transformer Engine's grouped GEMM on Triton: hipBLASLt's Stream-K grouped GEMM (the MoE experts') can
# spin forever in its fixup in the first step's log-prob pass.
export NVTE_USE_GROUPED_GEMM_TRITON="${NVTE_USE_GROUPED_GEMM_TRITON:-1}"
# Expandable segments stay off: hipMemRelease regressed on ROCm 7.2.
unset PYTORCH_CUDA_ALLOC_CONF
export HIP_FORCE_DEV_KERNARG=1 HSA_NO_SCRATCH_RECLAIM=1 CUDA_DEVICE_MAX_CONNECTIONS=1 ATOMRL_DISABLE_CUSTOM_AR=0
export RAY_DEDUP_LOGS=0 RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0 LUMEN_DISABLE_HF_ATTN_PATCH=1
export ATOM_DISABLE_VLLM_PLUGIN=1 ATOM_DISABLE_MMAP=true AITER_REUSE_IDENTICAL_COMM_GROUPS=1 HF_HUB_OFFLINE=1
export ATOM_ISOLATE_TORCH_COMPILE_CACHE=1 ATOM_TORCH_COMPILE_CACHE_ROOT=/tmp/atomcc TORCHINDUCTOR_CACHE_DIR=/tmp/inductor
export HF_HOME="$DATA_ROOT/hf_home" ATOMRL_LOG_LEVEL=INFO
# No prefill token graphs (decode graphs stay): re-capturing them right after the trainer frees
# its memory could hang a replica while the driver was still reclaiming it.
export ATOM_TOKEN_GRAPH_SIZES="${ATOM_TOKEN_GRAPH_SIZES:-}"
# A wake or a sync that has to wait for the driver gets 15 minutes before ATOM gives up on it.
export ATOM_UTILITY_TIMEOUT_S="${ATOM_UTILITY_TIMEOUT_S:-900}"
export PYTHONPATH="$MEGATRON_DSV4:$ATOMRL_DIR:$ATOM_DIR:$AITER_DIR${PYTHONPATH:+:$PYTHONPATH}"
# ATOM's DeepSeek-V4.1 MoE calls aiter's tensor_model_parallel_all_reduce_add, which an aiter older
# than ROCm/aiter#7499 lacks (the 261209b image's): aiter_shim/usercustomize.py adds it then.
_aiter_comm="$(python3 -c 'import importlib.util as u; s = u.find_spec("aiter"); print(s.submodule_search_locations[0] if s else "")' 2>/dev/null)/dist/communication_op.py"
if ! grep -qs 'def tensor_model_parallel_all_reduce_add' "$_aiter_comm"; then
  export PYTHONPATH="$HERE/aiter_shim:$PYTHONPATH"
fi

# The full-parameter configs pin the experts' fp32 master in host memory (~1.1 TB a node) at the
# first optimizer step. A checkpoint written just before the run (a conversion, a copy) can still
# fill the page cache then, and the pinning waits on its reclaim: write the model's pages back and
# drop them first. No root needed.
if grep -q '^ *expert_optimizer_stream:' "$CONFIG"; then
  sync
  python3 - "$MODEL_PATH" <<'PY'
import os, sys

for d, _, files in os.walk(sys.argv[1]):
    for f in files:
        try:
            fd = os.open(os.path.join(d, f), os.O_RDONLY)
        except OSError:
            continue
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
PY
fi

# Two nodes: one Ray cluster, started from here so every raylet (and so every Ray worker) carries
# the environment above. RAY_ROLE=head|worker starts that node's raylet and exits; driver runs the
# trainer against the cluster. Unset: one node, the trainer starts its own Ray.
case "${RAY_ROLE:-}" in
  head|worker)
    ulimit -n 524288 2>/dev/null || true
    ray stop --force >/dev/null 2>&1 || true
    if [ "$RAY_ROLE" = head ]; then
      ray start --head --node-ip-address="${NODE_IP:?}" --port="${RAY_PORT:-6379}" \
        --num-gpus="${GPUS_PER_NODE:-8}" --disable-usage-stats --include-dashboard=false
    else
      ray start --address="${HEAD_IP:?}:${RAY_PORT:-6379}" --node-ip-address="${NODE_IP:?}" \
        --num-gpus="${GPUS_PER_NODE:-8}" --disable-usage-stats
    fi
    exit $? ;;
  driver) RAY_ADDR=(cluster.ray_address=auto) ;;
  "") RAY_ADDR=() ;;
  *) echo "unknown RAY_ROLE=$RAY_ROLE (head|worker|driver)" >&2; exit 2 ;;
esac

# Only a config that streams the experts' optimizer state gets a directory for it: setting one
# would turn the streaming on.
STREAM=()
if grep -q '^ *expert_optimizer_stream:' "$CONFIG"; then
  mkdir -p "$OPTSTATE_DIR"
  STREAM=(policy.training.megatron_cfg.expert_optimizer_stream.dir="$OPTSTATE_DIR")
fi

# No validation set: `val_dataset=` alone would read as None, which the field (a string) refuses.
VAL_ARG="val_dataset=$VAL_FILE"
[ -n "$VAL_FILE" ] || VAL_ARG='val_dataset=""'

echo "=== CONFIG=$CONFIG STEPS=$STEPS MODEL_PATH=$MODEL_PATH LOG=$LOG ==="
python3 -u -m atomrl.trainer.main --config "$CONFIG" "${RAY_ADDR[@]}" \
  policy.model_name="$MODEL_PATH" reward.dataset="$TRAIN_FILE" "$VAL_ARG" "${STREAM[@]}" \
  num_training_steps="$STEPS" ${EXTRA_OVERRIDE:-} > "$LOG" 2>&1
exit_code=$?
echo "=== exit=$exit_code ==="
exit "$exit_code"
