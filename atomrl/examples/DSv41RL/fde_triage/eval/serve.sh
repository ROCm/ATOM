#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

# Serve the trained model with ATOM's OpenAI server, inside the AtomRL image with this checkout's ATOM.
#
#   MODEL=<directory of export_fullparam.py> RL_ROOT=/opt/atomrl bash eval/serve.sh
#   MODEL=<released checkpoint> ADAPTER=<adapter.safetensors> RL_ROOT=/opt/atomrl bash eval/serve.sh
#   MODEL=<released checkpoint> RL_ROOT=/opt/atomrl bash eval/serve.sh       the untrained model
#
#   PORT [30000]   NAME [triage], the served model name   HOST [127.0.0.1]
#   TP   [4 for LoRA, else 8]   MAX_LEN [32768]   MAX_SEQS [256]   MEM [0.85]
# More arguments go to atom.entrypoints.openai.api_server.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EX="$(dirname "$(dirname "$HERE")")"
: "${MODEL:?a model directory}" "${RL_ROOT:?}"
ATOM_DIR="${ATOM_DIR:-$RL_ROOT/ATOM}" ATOMRL_DIR="${ATOMRL_DIR:-$RL_ROOT/ATOM/atomrl}"
if [ -n "${ADAPTER:-}" ]; then
  test -s "$ADAPTER"
  export ADAPTER ATOM_AITER_FLYDSL_MOE_KERNELS="$EX/aiter_patch/moe_kernels.py"
  TP="${TP:-4}"
elif [ -e "$MODEL/bf16_dense.json" ]; then
  # The trained dense linears are BF16: bf16_dense.py loads them, and only into BF16 linears.
  test -s "$MODEL/EXPORTED"
  export ATOM_NATIVE_GROUP32_BF16=1 DSV41_BF16_DENSE=1
fi
TP="${TP:-8}"
# The rollouts' environment (../run_dsv41.sh), one node.
export PYTHONPATH="$HERE/../train/hook:$EX/aiter_shim:$ATOMRL_DIR:$ATOM_DIR:${AITER_DIR:-/app/aiter-test}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false TORCHDYNAMO_DISABLE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
export NCCL_CUMEM_ENABLE=0 NCCL_ALGO=Ring NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
export GPU_MAX_HW_QUEUES=4 HIP_FORCE_DEV_KERNARG=1 HSA_NO_SCRATCH_RECLAIM=1 CUDA_DEVICE_MAX_CONNECTIONS=1
export ATOM_DISABLE_VLLM_PLUGIN=1 ATOM_DISABLE_MMAP=true AITER_REUSE_IDENTICAL_COMM_GROUPS=1 ATOM_TOKEN_GRAPH_SIZES=
export ATOM_ISOLATE_TORCH_COMPILE_CACHE=1 ATOM_TORCH_COMPILE_CACHE_ROOT=/tmp/atomcc TORCHINDUCTOR_CACHE_DIR=/tmp/inductor
PORT="${PORT:-30000}"
exec python3 -u "$HERE/serve.py" --model "$MODEL" --served-model-name "${NAME:-triage}" --trust-remote-code \
  --host "${HOST:-127.0.0.1}" --server-port "$PORT" --port $((PORT + 100)) --data-parallel-base-port $((PORT + 150)) \
  -tp "$TP" --enable-expert-parallel --kv_cache_dtype bf16 --index-cache-dtype fp8 --block-size 16 \
  --gpu-memory-utilization "${MEM:-0.85}" --max-model-len "${MAX_LEN:-32768}" --max-num-seqs "${MAX_SEQS:-256}" \
  --level 0 --cudagraph-mode FULL --cudagraph-capture-sizes "[1,2,3,4,5,6,7,8,16,32,64,96,128,192,256]" "$@"
