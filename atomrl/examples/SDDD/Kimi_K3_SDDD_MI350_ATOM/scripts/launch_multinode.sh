#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

# Start a multi-node run: N-1 teacher nodes and one draft node.
#
# Runs on any machine that can reach every node. The checkout that holds this
# script must be visible at the same path on every node.
#
# Usage:
#   ONNODE_ENV=site.env K3_NODES="n0 n1 n2 n3 n4" DATA_ROOT=... SHARED_ROOT=... \
#     MODEL=... DATASET_PATH=... TOKEN_CACHE_DIR=... CKPT_DIR=... \
#     EVAL_FIXED_PATH=... bash scripts/launch_multinode.sh
#   CONFIG_NAME=smoke_test.yaml ... bash scripts/launch_multinode.sh
#   CONFIG_NAME=train_from_scratch_mxfp4.yaml ... bash scripts/launch_multinode.sh
set -uo pipefail
: "${ONNODE_ENV:?Set ONNODE_ENV to a shell file that defines onnode()}"
# shellcheck source=/dev/null
source "${ONNODE_ENV}"

# ------------------------------------------------------------- site settings
# onnode() is yours to supply. Its contract: `onnode <node> <command>` runs one
# shell command on that node and returns its exit status. ssh, srun and
# kubectl exec all fit.
EXAMPLE_DIR="${EXAMPLE_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
# NODES[0] is the Ray head and runs the launcher. The draft node is the one
# named by K3_DRAFT_NODE, by default the last in the list; the `Draft node:`
# line in the rank-0 log says where it actually landed.
: "${K3_NODES:?Set K3_NODES to the node identifiers, Ray head first}"
read -r -a NODES <<<"${K3_NODES}"
NODE_COUNT="${#NODES[@]}"
if (( NODE_COUNT < 2 )); then
  echo "K3_NODES must contain at least two node identifiers" >&2
  exit 2
fi
DRAFT_NODE="${K3_DRAFT_NODE:-${NODES[$((NODE_COUNT - 1))]}}"
DRAFT_NODE_RANK=-1
for ((rank = 0; rank < NODE_COUNT; rank++)); do
  if [[ "${NODES[$rank]}" == "$DRAFT_NODE" ]]; then
    (( DRAFT_NODE_RANK == -1 )) || {
      echo "K3_DRAFT_NODE appears more than once in K3_NODES: $DRAFT_NODE" >&2
      exit 2
    }
    DRAFT_NODE_RANK=$rank
  fi
done
(( DRAFT_NODE_RANK >= 0 )) || {
  echo "K3_DRAFT_NODE is not present in K3_NODES: $DRAFT_NODE" >&2
  exit 2
}
RUN_TAG="${RUN_TAG:-run}"
# Seconds and the launcher PID keep two starts in the same minute from sharing
# coordination state. An explicit RUN_ID still wins.
RUN_ID="${RUN_ID:-$RUN_TAG-$(date -u +%m%d%H%M%S)-$$}"
: "${SHARED_ROOT:?Set SHARED_ROOT to storage every node mounts at the same path}"
LOG_ROOT="${LOG_ROOT:-${SHARED_ROOT}/logs}"
TRAIN_IMAGE="${TRAIN_IMAGE:-kimi_k3_dspark_atom:latest}"
CONFIG_NAME="${CONFIG_NAME:-train_from_scratch.yaml}"
# As run_multinode_rank.sh names its coordination and log directories.
if [[ "$(basename "$EXAMPLE_DIR")" == Kimi_K3_1_Pro_SDDD_MI350_ATOM ]]; then
  RUN_PREFIX=kimi_k3_1_pro_dspark_atom
  if [[ "$CONFIG_NAME" == smoke_test.yaml ]]; then RUN_PREFIX="${RUN_PREFIX}_smoke"; fi
elif [[ "${CONFIG_NAME%.yaml}" == *_mxfp4 ]]; then
  RUN_PREFIX=kimi_k3_dspark_mxfp4_atom
else
  RUN_PREFIX=kimi_k3_dspark_atom
fi
: "${DATA_ROOT:?Set DATA_ROOT to node-local storage holding the model}"
: "${MODEL:?Set MODEL to the Kimi-K3 model directory}"
: "${DATASET_PATH:?Set DATASET_PATH to the training data train.jsonl}"
: "${TOKEN_CACHE_DIR:?Set TOKEN_CACHE_DIR}"
CKPT_DIR="${CKPT_DIR:-${SHARED_ROOT}/checkpoints/${RUN_PREFIX}}"
# The smoke config has no fixed eval slice; the rank script checks that this
# is set whenever the chosen config reads it.
EVAL_FIXED_PATH="${EVAL_FIXED_PATH:-}"
LOGDIR="${LOG_ROOT}/${RUN_PREFIX}_${RUN_ID}"
COORD="${SHARED_ROOT}/coord/${RUN_PREFIX}_${RUN_ID}"
CONFIG_FILE="${EXAMPLE_DIR}/configs/${CONFIG_NAME}"
[[ -f "$CONFIG_FILE" ]] || {
  echo "no such config: $CONFIG_FILE" >&2
  exit 2
}
if grep -Eq '^[[:space:]]+mxfp4:[[:space:]]*true[[:space:]]*$' "$CONFIG_FILE"; then
  PRECISION=mxfp4
else
  PRECISION=bf16
fi
log() { echo "[$(date -u '+%F %T')] $*"; }

OVR="${EXTRA_OVERRIDES:-}"
# run_multinode_rank.sh has a default for each of these, or leaves it unset.
# One that is set here is handed to every node; the others are left to the
# rank script, so its defaults stay in one place.
OPTIONAL_SETTINGS=(
  NCCL_SOCKET_IFNAME NCCL_IB_HCA NCCL_IB_GID_INDEX NCCL_DMABUF_ENABLE
  MOONCAKE_PROTOCOL MOONCAKE_DEVICE_NAME MOONCAKE_KV_LEASE_TTL_S
  MOONCAKE_GLOBAL_SEGMENT_SIZE MOONCAKE_LOCAL_BUFFER_SIZE
  ATOMRL_DRAFT_MOONCAKE_SEGMENT_SIZE
  ATOMRL_TEACHER_MOONCAKE_SEGMENT_POOL_SIZE ATOMRL_TEACHER_MOONCAKE_SEGMENT_SIZE
  ATOMRL_TEACHER_MOONCAKE_POOL_WAIT_SECONDS ATOMRL_TEACHER_READY_TIMEOUT_SECONDS
  ATOMRL_DISAGG_PREFETCH ATOMRL_TORCH_MASTER_PORT ATOMRL_TEACHER_ACTOR_PREFIX
  ATOMRL_LOG_LEVEL
)
FORWARDED=""
for setting in "${OPTIONAL_SETTINGS[@]}"; do
  if [[ -n "${!setting:-}" ]]; then
    printf -v quoted '%q' "${!setting}"
    FORWARDED+="${setting}=${quoted} "
  fi
done
MODEL_LABEL="Kimi K3"
if [[ "$RUN_PREFIX" == kimi_k3_1_pro_dspark_atom* ]]; then MODEL_LABEL="Kimi K3.1 Pro"; fi
log "=== ${MODEL_LABEL} DSpark ${PRECISION}: ${CONFIG_NAME} on ${NODE_COUNT} nodes ==="

printf -v Q_LOGDIR '%q' "$LOGDIR"
printf -v Q_COORD '%q' "$COORD"
printf -v Q_EXAMPLE '%q' "$EXAMPLE_DIR"
printf -v Q_RUN_ID '%q' "$RUN_ID"
if ! onnode "${NODES[0]}" "
  if [[ -e $Q_COORD || -e $Q_LOGDIR ]]; then
    echo \"run_id already has coordination or log state:\" $Q_RUN_ID >&2
    exit 3
  fi
  mkdir -p $Q_LOGDIR
"; then
  log "run_id=$RUN_ID already exists or its log directory cannot be created"
  exit 2
fi
log "run_id=$RUN_ID  logs=$LOGDIR"

# Start the ranks in parallel. A remote-exec call that leaves a background
# process behind can take about 100 s to return; started one after another, the
# nodes' coordination files end up minutes apart and can miss the 600 s
# discovery window in run_multinode_rank.sh.
launch_pids=()
printf -v rank_settings '%q ' \
  "SLURM_NTASKS=$NODE_COUNT" "ATOMRL_RUN_ID=$RUN_ID" \
  "ATOMRL_DRAFT_NODE_RANK=$DRAFT_NODE_RANK" "CONFIG_NAME=$CONFIG_NAME" \
  "DATA_ROOT=$DATA_ROOT" "SHARED_ROOT=$SHARED_ROOT" "LOG_ROOT=$LOG_ROOT" \
  "LOG_DIR=$LOGDIR" "MODEL_PATH=$MODEL" "DATASET_PATH=$DATASET_PATH" \
  "CKPT_DIR=$CKPT_DIR" "TOKEN_CACHE_DIR=$TOKEN_CACHE_DIR" \
  "EVAL_FIXED_PATH=$EVAL_FIXED_PATH" "EXTRA_OVERRIDES=$OVR" \
  "DOCKER_IMAGE=$TRAIN_IMAGE"
for ((rank = 0; rank < NODE_COUNT; rank++)); do
  n="${NODES[$rank]}"
  printf -v Q_RANK_LOG '%q' "$LOGDIR/rank-$rank-$n.out"
  onnode "$n" "
    cd $Q_EXAMPLE &&
    SLURM_PROCID=$rank $rank_settings$FORWARDED\
    setsid nohup bash run_multinode_rank.sh \
      >> $Q_RANK_LOG 2>&1 < /dev/null &
    sleep 1" >/dev/null 2>&1 &
  launch_pids+=("$!")
done
launch_failed=0
for pid in "${launch_pids[@]}"; do
  wait "$pid" || launch_failed=1
done
(( launch_failed == 0 )) || {
  log "at least one rank failed to start; telling the started ranks to exit"
  abort_written=0
  for n in "${NODES[@]}"; do
    if onnode "$n" "
      mkdir -p $Q_COORD &&
      printf '2\n' > $Q_COORD/exit-code
    " >/dev/null 2>&1; then
      abort_written=1
      break
    fi
  done
  (( abort_written == 1 )) || {
    log "could not write the shared exit signal; started ranks exit after their discovery timeout"
  }
  exit 2
}
log "all $NODE_COUNT ranks submitted"

# Rank 0 writes cluster-ready only after every Ray node has joined. The node-N,
# image-N and ray-N files show how far startup got; they do not show that the
# cluster is usable.
ready=0
for i in $(seq 1 40); do
  sleep 30
  if onnode "${NODES[0]}" "test -f $Q_COORD/cluster-ready" \
      >/dev/null 2>&1; then
    observed="$(
      onnode "${NODES[0]}" "cat $Q_COORD/cluster-ready" 2>/dev/null \
        | tr -dc '0-9'
    )"
    [[ "$observed" == "$NODE_COUNT" ]] || {
      log "cluster-ready reports ${observed:-nothing}, expected $NODE_COUNT nodes"
      exit 1
    }
    ready=1
    log "$NODE_COUNT Ray nodes are ready"
    break
  fi
  if onnode "${NODES[0]}" "test -f $Q_COORD/exit-code" \
      >/dev/null 2>&1; then
    rc="$(
      onnode "${NODES[0]}" "cat $Q_COORD/exit-code" 2>/dev/null \
        | tr -dc '0-9'
    )"
    log "the cluster exited before it was ready, exit=${rc:-unknown}"
    exit 1
  fi
  log "waiting for the Ray cluster ($i/40)"
done
(( ready == 1 )) || {
  log "timed out waiting for cluster-ready; the $NODE_COUNT-node start failed"
  exit 1
}
if [[ -n "${RID_FILE:-}" ]]; then
  echo "$RUN_ID" >"$RID_FILE"
fi
log "run_id=$RUN_ID"
log "next: watch the step lines in $LOGDIR/node-00-*.log"
