#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

# DSV4-Flash pretraining from random init on 4 nodes of 8 GPUs with ../pretrain_dsv4_megatron.py, one container per
# node running torchrun; the Megatron arguments are pretrain_args.sh. The BF16 and FP8 runs differ only in
# LUMEN_DSV4_LINEAR_FP8, which turns on the FP8 linears and the KV, indexer and wo_a fake quant together.
#
# Usage, on each node (any order: torchrun waits until all nodes have joined). Use a fresh RUN_ID for each job:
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
#   LUMEN_BLOCKSCALE_BACKEND (optional) triton or gluon; unset selects the architecture default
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
# shellcheck source=pretrain_common.sh
source "$SCRIPT_DIR/pretrain_common.sh"
usage="usage: PRECISION=bf16|fp8 $0 run RUN_ID MASTER_ADDR NODE_RANK | status RUN_ID | down RUN_ID"
cmd=${1:-} rid=${2:-}
[ -n "$rid" ] || { echo "$usage" >&2; exit 2; }
valid_id() {
  [[ $1 =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || { echo "invalid run ID: $1" >&2; exit 2; }
}
valid_id "$rid"
RUNS_DIR=${RUNS_DIR:?set RUNS_DIR to a directory every node shares}
name=dsv4-pretrain-$rid
logs=$RUNS_DIR/logs/$rid
log() { echo "$(date '+%F %T') $*"; }

case $cmd in
run)
  master=${3:?MASTER_ADDR} rank=${4:?NODE_RANK}
  NNODES=${NNODES:-4}
  [[ $NNODES =~ ^[1-9][0-9]*$ && $rank =~ ^(0|[1-9][0-9]*)$ && $rank -lt $NNODES ]] || {
    echo "invalid NODE_RANK=$rank for NNODES=$NNODES" >&2; exit 2
  }
  case ${PRECISION:-} in
    bf16) fp8=0 ;;
    fp8) fp8=1 ;;
    *) echo "PRECISION must be bf16 or fp8" >&2; exit 2 ;;
  esac
  : "${IMAGE:?set IMAGE}" "${CKPT_DIR:?set CKPT_DIR}" "${DATA_DIR:?set DATA_DIR}" "${LOCAL_DIR:?set LOCAL_DIR}"
  : "${IFNAME:?set IFNAME to the network interface of MASTER_ADDR}"
  [ -f "$ATOMRL_DIR/atomrl/lumen/__init__.py" ] || { echo "$ATOMRL_DIR is not an atomrl checkout" >&2; exit 1; }
  megatron_docker_args
  cmp -s "$DATA_DIR/SHA256SUMS" "$RUNS_DIR/data/SHA256SUMS" && (cd "$DATA_DIR" && sha256sum --quiet -c SHA256SUMS) || {
    echo "$DATA_DIR is incomplete or differs from $RUNS_DIR/data; run prepare_data.sh install" >&2; exit 1
  }
  hca=${NCCL_IB_HCA:-}
  if [ -z "$hca" ] && [ -d /sys/class/infiniband ]; then hca=$(ls /sys/class/infiniband | paste -sd, -); fi
  RUN_ID=$rid
  # shellcheck source=pretrain_args.sh
  source "$SCRIPT_DIR/pretrain_args.sh"
  [[ $STEPS =~ ^[1-9][0-9]*$ && ${EXIT_STEP:-$STEPS} =~ ^[1-9][0-9]*$ ]] || {
    echo "STEPS and EXIT_STEP must be positive integers" >&2; exit 2
  }
  expected_step=
  if (( rank == NNODES - 1 )); then
    expected_step=$STEPS
    if (( ${EXIT_STEP:-$STEPS} < STEPS )); then expected_step=$EXIT_STEP; fi
  fi
  ckpt=$LOCAL_DIR/ckpt/$rid
  # Other ranks may already be joining. Never overwrite an earlier attempt or mix its shards with new metadata.
  for used in "$RUNS_DIR/ckpt_meta/$rid" "$ckpt" "$LOCAL_DIR/$rid/tmp" "$logs/node$rank.args" "$logs/node$rank.log" "$logs"/node*.exit; do
    if [ -e "$used" ]; then
      echo "RUN_ID=$rid already used ($used exists); choose a fresh RUN_ID on all nodes" >&2; exit 1
    fi
  done
  ckpt_mounts=(-v "$ckpt:/ckpt")
  if [ -n "${LOAD_RUN:-}" ]; then
    valid_id "$LOAD_RUN"
    load=$LOCAL_DIR/ckpt/$LOAD_RUN meta=$RUNS_DIR/ckpt_meta/$LOAD_RUN
    iter=$(checkpoint_iteration "$meta")
    [ -d "$load/$iter" ] || { echo "$load/$iter is missing: LOAD_RUN needs the original nodes and ranks" >&2; exit 1; }
    # Node 0 already has these files. Do not silently keep stale metadata or overwrite the original checkpoint.
    for f in "$tracker" "$iter"/{common.pt,metadata.json,.metadata}; do
      if [ ! -e "$load/$f" ]; then
        cp "$meta/$f" "$load/$f"
      elif ! cmp -s "$meta/$f" "$load/$f"; then
        echo "LOAD_RUN=$LOAD_RUN: $load/$f does not match published metadata in $meta" >&2; exit 1
      fi
    done
    ckpt_mounts+=(-v "$load:/load:ro")
  fi
  mkdir -p "$logs" "$RUNS_DIR/data_cache" "$LOCAL_DIR/ckpt" "$LOCAL_DIR/cache"
  # Reserve each rank once, including when two nodes accidentally start with the same rank.
  (set -C; printf '%s\n' "PRECISION=$PRECISION" "${PRETRAIN_ARGS[@]}" > "$logs/node$rank.args") || {
    echo "cannot reserve node $rank of RUN_ID=$rid; choose a fresh RUN_ID on all nodes" >&2; exit 1
  }
  if [ "$rank" = 0 ]; then
    mkdir "$RUNS_DIR/data_cache/$rid" || { echo "cannot create a fresh data cache for RUN_ID=$rid" >&2; exit 1; }
  fi
  mkdir -p "$LOCAL_DIR/$rid/tmp"
  mkdir "$ckpt"
  publish=
  if [ "${SAVE:-0}" = 1 ]; then
    # Megatron's global rank 0 creates the checkpoint directory, on node 0 only.
    mkdir "$ckpt/$(printf 'iter_%07d' "$STEPS")"
    if [ "$rank" = 0 ]; then publish="/runs/ckpt_meta/$rid"; fi
  fi
  extra_mounts=(-v "$ATOMRL_DIR:/workspace/ATOM/atomrl:ro")
  if [ -d /dev/infiniband ]; then extra_mounts+=(--device=/dev/infiniband); fi
  net_env=(-e NCCL_SOCKET_IFNAME="$IFNAME" -e GLOO_SOCKET_IFNAME="$IFNAME" -e NCCL_DEBUG="${NCCL_DEBUG:-VERSION}")
  if [ -n "$hca" ]; then net_env+=(-e NCCL_IB_DISABLE=0 -e NCCL_IB_HCA="$hca"); fi
  if [ -n "${NCCL_IB_GID_INDEX:-}" ]; then net_env+=(-e NCCL_IB_GID_INDEX="$NCCL_IB_GID_INDEX"); fi
  read -r -a extra_args <<< "${EXTRA_DOCKER_ARGS:-}"
  if [ -n "${LUMEN_BLOCKSCALE_BACKEND:-}" ]; then
    extra_args+=(-e LUMEN_BLOCKSCALE_BACKEND="$LUMEN_BLOCKSCALE_BACKEND")
  fi
  docker run -d --name "$name" --network=host --ipc=host "${extra_mounts[@]}" "${net_env[@]}" "${extra_args[@]}" \
    --device=/dev/kfd --device=/dev/dri --group-add video \
    --cap-add SYS_PTRACE --cap-add IPC_LOCK --security-opt seccomp=unconfined \
    --ulimit memlock=-1 --ulimit stack=67108864 --ulimit nofile=524288:524288 "${megatron_args[@]}" \
    -v "$CKPT_DIR:/model:ro" -v "$DATA_DIR:/data:ro" \
    -v "$LOCAL_DIR/$rid/tmp:/tmp" -v "$LOCAL_DIR/cache:/cache" -v "$RUNS_DIR:/runs" "${ckpt_mounts[@]}" \
    -e TRITON_CACHE_DIR=/cache/triton -e AITER_JIT_DIR=/cache/aiter_jit \
    -e EXPECTED_STEP="$expected_step" -e CUDA_DEVICE_MAX_CONNECTIONS=1 -e LUMEN_DSV4_LINEAR_FP8="$fp8" \
    -e LUMEN_DSV4_FP8_WEIGHT_CACHE="${LUMEN_DSV4_FP8_WEIGHT_CACHE:-0}" \
    -e LUMEN_DSV4_INDEXER_CHUNKED="${LUMEN_DSV4_INDEXER_CHUNKED:-1}" \
    -w /workspace/ATOM/atomrl/lumen --entrypoint bash "$IMAGE" -c \
    'set -euo pipefail; source examples/dsv4/fp8_pretrain/pretrain_common.sh; run_training "$@"' _ \
    "/runs/logs/$rid/node$rank" "$publish" \
    --nnodes "$NNODES" --nproc-per-node 8 --node-rank "$rank" --master-addr "$master" --master-port "${MASTER_PORT:-29500}" \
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
