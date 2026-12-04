#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

# DSV4-Flash pretraining from random init on 4 nodes of 8 GPUs with ../pretrain_dsv4_megatron.py, one container per
# node running torchrun; the Megatron arguments are pretrain_args.sh. The BF16 and FP8 runs differ only in
# LUMEN_DSV4_LINEAR_FP8, which turns on the FP8 linears and the KV, indexer and wo_a fake quant together.
#
# Usage, on each node (any order: torchrun waits until all nodes have joined):
#   PRECISION=bf16|fp8 run_pretrain.sh run RUN_ID MASTER_ADDR NODE_RANK   # MASTER_ADDR: node 0's $IFNAME address
#   run_pretrain.sh status RUN_ID
#   run_pretrain.sh down RUN_ID
# Hyperparameter overrides (STEPS, LR, ...) are listed in pretrain_args.sh and must be the same on every node.
# One node with a layer slice: NNODES=1 NLAYERS=4 PP=2 PP_FIRST=3 PP_LAST=1 EP=4 (the losses are then on node0.log).
#
# The run chain, on the same nodes in the same order:
#   main:       PRECISION=bf16 ... run bf16-main;  SAVE=1 PRECISION=fp8 ... run fp8-main
#   warmup:     LOAD_RUN=fp8-main SAVE=1 STEPS=30 CSA_MODE=warmup INDEXER_LOSS_COEFF=1 LR=1e-3 \
#               LR_DECAY_STYLE=constant WARMUP_STEPS=0 MTP_LOSS_WEIGHT=0.1 PRECISION=fp8 ... run fp8-warmup
#   sparse:     LOAD_RUN=fp8-warmup STEPS=50 CSA_MODE=sparse INDEXER_LOSS_COEFF=0.01 LR=2.7e-5 \
#               LR_DECAY_STYLE=constant WARMUP_STEPS=0 MTP_LOSS_WEIGHT=0.1 PRECISION=fp8 ... run fp8-sparse
#   dense:      LOAD_RUN=fp8-main STEPS=50 LR=2.7e-5 LR_DECAY_STYLE=constant WARMUP_STEPS=0 MTP_LOSS_WEIGHT=0.1 \
#               PRECISION=fp8 ... run fp8-dense
#   isolation:  SAMPLE_ISOLATION=1 EXIT_STEP=20 PRECISION=fp8 ... run fp8-isolation   (the main run's lr schedule)
# and compare_loss.py on their last node's logs.
#
# Environment:
#   IMAGE       a ROCm image with PyTorch, aiter and Megatron-LM's dependencies
#   CKPT_DIR    the DeepSeek-V4-Flash Hugging Face checkpoint (tokenizer and the hash-routing table tid2eid)
#   DATA_DIR    the node's copy of the indexed datasets (prepare_data.sh install)
#   RUNS_DIR    a directory every node shares: logs, the dataset index cache, checkpoint metadata
#   LOCAL_DIR   node-local storage: /tmp, the Triton and aiter JIT caches, checkpoints
#   IFNAME      the network interface of MASTER_ADDR
#   MEGATRON_DIR (optional) a Megatron-LM tree prepared by ../prepare_rocm_megatron.sh from this checkout, mounted
#               over the image's MEGATRON_PATH (default /workspace/Megatron-LM)
#   NCCL_IB_HCA (default: every device under /sys/class/infiniband), NCCL_IB_GID_INDEX (optional)
#   EXTRA_DOCKER_ARGS (optional) more docker run arguments, e.g. the site's RDMA provider library mounts
#   LUMEN_DSV4_INDEXER_CHUNKED (default 1) the indexer scores by token chunks, as the KL's forward does
# This checkout's atomrl directory is mounted at /workspace/ATOM/atomrl, over the image's.
#
# Each node logs to $RUNS_DIR/logs/RUN_ID/nodeN.log and writes its exit code to nodeN.exit. Megatron prints the
# losses on the last rank, so they are in the last node's log.
#
# /tmp and the JIT caches are on local storage: an NFS /tmp breaks HIP's unpacking of hipBLASLt code objects, and
# JIT builds from several nodes must not share one NFS directory. The dataset index cache is on shared storage,
# since rank 0 builds it and every other rank reads it.
#
# Checkpoints (SAVE=1) are on local storage too, $LOCAL_DIR/ckpt/RUN_ID on each node: the model alone is ~570 GB.
# Each node holds one pipeline stage, so it writes and reads its own shards; the few files only global rank 0 writes
# (the iteration tracker, common.pt, metadata.json, .metadata) go through $RUNS_DIR/ckpt_meta/RUN_ID. A run with
# LOAD_RUN=RUN_ID must use the same nodes in the same NODE_RANK order.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ATOMRL_DIR="${ATOMRL_DIR:-$(cd "${SCRIPT_DIR}/../../../.." && pwd)}"
MEGATRON_PATH="${MEGATRON_PATH:-/workspace/Megatron-LM}"
usage="usage: PRECISION=bf16|fp8 $0 run RUN_ID MASTER_ADDR NODE_RANK | status RUN_ID | down RUN_ID"
cmd=${1:-} rid=${2:-}
[ -n "$rid" ] || { echo "$usage" >&2; exit 2; }
RUNS_DIR=${RUNS_DIR:?set RUNS_DIR to a directory every node shares}
name=dsv4-pretrain-$rid
logs=$RUNS_DIR/logs/$rid
log() { echo "$(date '+%F %T') $*"; }

case $cmd in
run)
  master=${3:?MASTER_ADDR} rank=${4:?NODE_RANK}
  case ${PRECISION:-} in
    bf16) fp8=0 ;;
    fp8) fp8=1 ;;
    *) echo "PRECISION must be bf16 or fp8" >&2; exit 2 ;;
  esac
  : "${IMAGE:?set IMAGE}" "${CKPT_DIR:?set CKPT_DIR}" "${DATA_DIR:?set DATA_DIR}" "${LOCAL_DIR:?set LOCAL_DIR}"
  : "${IFNAME:?set IFNAME to the network interface of MASTER_ADDR}"
  [ -f "$ATOMRL_DIR/atomrl/lumen/__init__.py" ] || { echo "$ATOMRL_DIR is not an atomrl checkout" >&2; exit 1; }
  (cd "$DATA_DIR" && sha256sum --quiet -c SHA256SUMS) || { echo "$DATA_DIR is incomplete; run prepare_data.sh install" >&2; exit 1; }
  hca=${NCCL_IB_HCA:-$(ls /sys/class/infiniband 2>/dev/null | paste -sd, -)}
  RUN_ID=$rid
  # shellcheck source=pretrain_args.sh
  source "$SCRIPT_DIR/pretrain_args.sh"
  ckpt=$LOCAL_DIR/ckpt/$rid
  mkdir -p "$logs" "$RUNS_DIR/data_cache/$rid" "$LOCAL_DIR/$rid/tmp" "$LOCAL_DIR/cache" "$ckpt"
  ckpt_mounts=(-v "$ckpt:/ckpt")
  if [ "${SAVE:-0}" = 1 ]; then
    # Megatron's global rank 0 creates the checkpoint directory, on node 0 only.
    mkdir -p "$ckpt/$(printf 'iter_%07d' "$STEPS")"
  fi
  if [ -n "${LOAD_RUN:-}" ]; then
    load=$LOCAL_DIR/ckpt/$LOAD_RUN meta=$RUNS_DIR/ckpt_meta/$LOAD_RUN
    [ -f "$meta/latest_checkpointed_iteration.txt" ] || { echo "no checkpoint of $LOAD_RUN in $meta" >&2; exit 1; }
    [ -d "$load" ] || { echo "$load is missing: LOAD_RUN must run on the nodes that saved it" >&2; exit 1; }
    cp -rn "$meta/." "$load/"
    ckpt_mounts+=(-v "$load:/load:ro")
  fi
  rm -f "$logs/node$rank.exit"
  printf '%s\n' "PRECISION=$PRECISION" "${PRETRAIN_ARGS[@]}" > "$logs/node$rank.args"
  # After a save, node 0 publishes the files only global rank 0 writes.
  publish=$([ "${SAVE:-0}" = 1 ] && [ "$rank" = 0 ] && echo "/runs/ckpt_meta/$rid" || true)
  extra_mounts=(-v "$ATOMRL_DIR:/workspace/ATOM/atomrl:ro")
  if [ -n "${MEGATRON_DIR:-}" ]; then extra_mounts+=(-v "$MEGATRON_DIR:$MEGATRON_PATH:ro"); fi
  if [ -d /dev/infiniband ]; then extra_mounts+=(--device=/dev/infiniband); fi
  net_env=(-e NCCL_SOCKET_IFNAME="$IFNAME" -e GLOO_SOCKET_IFNAME="$IFNAME" -e NCCL_DEBUG="${NCCL_DEBUG:-VERSION}")
  if [ -n "$hca" ]; then net_env+=(-e NCCL_IB_DISABLE=0 -e NCCL_IB_HCA="$hca"); fi
  if [ -n "${NCCL_IB_GID_INDEX:-}" ]; then net_env+=(-e NCCL_IB_GID_INDEX="$NCCL_IB_GID_INDEX"); fi
  # NCCL_TRACE=1: PyTorch's NCCL flight recorder, dumped per rank to $logs/nccl_trace_rank_N when a collective times
  # out (pair with DIST_TIMEOUT_MIN), to see which collective each rank is stuck in.
  if [ "${NCCL_TRACE:-0}" = 1 ]; then
    net_env+=(-e TORCH_NCCL_TRACE_BUFFER_SIZE=4000 -e TORCH_NCCL_DUMP_ON_TIMEOUT=1
      -e TORCH_NCCL_DEBUG_INFO_TEMP_FILE="/runs/logs/$rid/nccl_trace_rank_" -e TORCH_NCCL_ASYNC_ERROR_HANDLING=1)
  fi
  read -r -a extra_args <<< "${EXTRA_DOCKER_ARGS:-}"
  docker run -d --name "$name" --network=host --ipc=host "${extra_mounts[@]}" "${net_env[@]}" "${extra_args[@]}" \
    --device=/dev/kfd --device=/dev/dri --group-add video \
    --cap-add SYS_PTRACE --cap-add IPC_LOCK --security-opt seccomp=unconfined \
    --ulimit memlock=-1 --ulimit stack=67108864 \
    -v "$CKPT_DIR:/model:ro" -v "$DATA_DIR:/data:ro" \
    -v "$LOCAL_DIR/$rid/tmp:/tmp" -v "$LOCAL_DIR/cache:/cache" -v "$RUNS_DIR:/runs" "${ckpt_mounts[@]}" \
    -e TRITON_CACHE_DIR=/cache/triton -e AITER_JIT_DIR=/cache/aiter_jit \
    -e CUDA_DEVICE_MAX_CONNECTIONS=1 -e MEGATRON_PATH="$MEGATRON_PATH" -e LUMEN_DSV4_LINEAR_FP8="$fp8" \
    -e LUMEN_DSV4_FP8_WEIGHT_CACHE="${LUMEN_DSV4_FP8_WEIGHT_CACHE:-0}" \
    -e LUMEN_DSV4_INDEXER_CHUNKED="${LUMEN_DSV4_INDEXER_CHUNKED:-1}" \
    -w /workspace/ATOM/atomrl/lumen --entrypoint bash "$IMAGE" -c \
    'log=$1 exit_file=$2 publish=$3; shift 3; ulimit -n 524288
     export PYTHONPATH="/workspace/ATOM/atomrl:$MEGATRON_PATH${PYTHONPATH:+:$PYTHONPATH}"
     torchrun "$@" > "$log" 2>&1; code=$?
     if [ "$code" = 0 ] && [ -n "$publish" ]; then
       mkdir -p "$publish" && cd /ckpt && find . -maxdepth 2 \( -name latest_checkpointed_iteration.txt \
         -o -name common.pt -o -name metadata.json -o -name .metadata \) -exec cp --parents {} "$publish/" \; || code=$?
     fi
     echo $code > "$exit_file"' _ \
    "/runs/logs/$rid/node$rank.log" "/runs/logs/$rid/node$rank.exit" "$publish" \
    --nnodes "${NNODES:-4}" --nproc-per-node 8 --node-rank "$rank" --master-addr "$master" --master-port "${MASTER_PORT:-29500}" \
    examples/dsv4/pretrain_dsv4_megatron.py "${PRETRAIN_ARGS[@]}" >/dev/null
  log "node $rank started in $name, log $logs/node$rank.log"
  ;;
status)
  docker ps -a --filter "name=^$name\$" --format '{{.Names}} {{.Status}}'
  for f in "$logs"/node*.exit; do
    if [ -f "$f" ]; then echo "$(basename "$f" .exit) exit code: $(cat "$f")"; fi
  done
  last=$logs/node$(( ${NNODES:-4} - 1 )).log
  if [ -f "$last" ]; then grep ' iteration ' "$last" | tail -n 3 || true; fi
  ;;
down)
  docker rm -f "$name" >/dev/null 2>&1 || true
  ;;
*)
  echo "$usage" >&2
  exit 2
  ;;
esac
