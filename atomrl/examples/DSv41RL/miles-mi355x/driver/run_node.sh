#!/bin/bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

# Start one node of the two-node Miles run on 2 x 8 MI355X. Run it inside the container (see README.md for the
# docker run line), once on each node: NODE_RANK=0 on the head (it also runs train.py), NODE_RANK=1 on the other.
#
# Required:
#   LEVEL         prefix | hwqfix | L1 | L2 | L3 | L4 | D22 (driver/miles_cmd.py; the tree must be prepared for it)
#   TREE          tree made by tools/prepare_tree.sh for LEVEL
#   MODEL_DIR     BF16 checkpoint from tools/convert_miles_bf16.py (same path on both nodes)
#   PROMPT_DATA   L1-L4: tools/make_f1_prompts.py output; D22: Miles' dapo-math-17k.jsonl (same path on both nodes)
#   OFFLOAD_DIR   empty directory on node-local NVMe (~2.2 TB free for L1, ~1.1 TB for L2+)
#   OUT_DIR       per-node output: train.log (head), driver.log, events/ (step-time events)
#   NODE_RANK     0 = head, 1 = worker
#   HEAD_IP       head node's IP on NET_IF;  NODE_IP  this node's IP on NET_IF
#   NET_IF        TCP interface for NCCL / Gloo bootstrap;  IB_HCAS  comma-separated RDMA devices
# Optional (defaults in brackets): IB_GID_INDEX [1], RAY_PORT [22843], RAY_TOKEN_FILE [unset: no Ray auth],
#   REPLAY_DIR [unset: no per-step replay files], AITER_JIT_DIR [$OUT_DIR/aiter], ENGRAM_LOCK [1 for L3/L4/D22 on
#   the head: pin the two Engram table shards in the page cache].
set -euo pipefail
umask 077
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
: "${LEVEL:?}" "${TREE:?}" "${MODEL_DIR:?}" "${PROMPT_DATA:?}" "${OFFLOAD_DIR:?}" "${OUT_DIR:?}"
: "${NODE_RANK:?}" "${HEAD_IP:?}" "${NODE_IP:?}" "${NET_IF:?}" "${IB_HCAS:?}"
IB_GID_INDEX=${IB_GID_INDEX:-1}
RAY_PORT=${RAY_PORT:-22843}
mkdir -p "$OUT_DIR"
exec >>"$OUT_DIR/driver.log" 2>&1
echo "$(date -u +%FT%TZ) level=$LEVEL node_rank=$NODE_RANK"

export HOME=$OUT_DIR/home TMPDIR=$OUT_DIR/tmp
export AITER_JIT_DIR=${AITER_JIT_DIR:-$OUT_DIR/aiter}
export FLYDSL_RUNTIME_CACHE_DIR=$OUT_DIR/flydsl TRITON_CACHE_DIR=$OUT_DIR/triton TILELANG_CACHE_DIR=$OUT_DIR/tilelang
export TORCHINDUCTOR_CACHE_DIR=$OUT_DIR/torchinductor
# Step-time events (driver/miles_evidence.py, called by the patched Miles and SGLang); PAIR_NODE labels this node.
export PAIR_EVIDENCE_DIR=$OUT_DIR/events PAIR_NODE=node$NODE_RANK
mkdir -p "$HOME" "$TMPDIR" "$AITER_JIT_DIR" "$FLYDSL_RUNTIME_CACHE_DIR" "$TRITON_CACHE_DIR" "$TILELANG_CACHE_DIR" \
  "$TORCHINDUCTOR_CACHE_DIR" "$PAIR_EVIDENCE_DIR"
export PYTHONPATH=$HERE:$TREE/deps:$TREE/megatron:$TREE/mbridge:$TREE/tms:$TREE/miles:$TREE/sglang/python
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export WANDB_MODE=disabled SGLANG_PLUGINS=__no_external_plugins__ SGLANG_ENABLE_DSV41_ENGRAM_DROP_PAGE_CACHE=0
export NCCL_SOCKET_IFNAME=$NET_IF GLOO_SOCKET_IFNAME=$NET_IF NCCL_IB_HCA=$IB_HCAS NCCL_IB_GID_INDEX=$IB_GID_INDEX
export NCCL_DMABUF_ENABLE=1 NVTE_USE_GROUPED_GEMM_TRITON=1 NCCL_NVLS_ENABLE=0 NCCL_DEBUG=WARN
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export MASTER_ADDR=$HEAD_IP NO_PROXY=127.0.0.1,localhost,$HEAD_IP,$NODE_IP no_proxy=127.0.0.1,localhost,$HEAD_IP,$NODE_IP
export RAY_USAGE_STATS_ENABLED=0 RAY_DEDUP_LOGS=0
export RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES=1 RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1
if [ -n "${RAY_TOKEN_FILE:-}" ]; then export RAY_AUTH_MODE=token RAY_AUTH_TOKEN_PATH=$RAY_TOKEN_FILE; fi
unset RAY_ADDRESS ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES

# Miles' recipe environment and train.py arguments for LEVEL.
replay=()
if [ -n "${REPLAY_DIR:-}" ]; then replay=(--replay-dir "$REPLAY_DIR"); fi
eval "$(python3 "$HERE/miles_cmd.py" "$LEVEL" --model "$MODEL_DIR" --prompt-data "$PROMPT_DATA" \
  --offload-dir "$OFFLOAD_DIR" "${replay[@]}")"
# RCCL over the RDMA NICs; four hardware queues per process in the container. The training actors get two through
# --train-env-vars (all levels but prefix): the platform fix of README.md.
export NCCL_IB_DISABLE=0 NCCL_NET_GDR_LEVEL=3 NCCL_CUMEM_ENABLE=0 NCCL_CROSS_NIC=0 GPU_MAX_HW_QUEUES=4

python3 - <<'PY'
import torch
assert torch.version.hip and torch.cuda.device_count() == 8
for i in range(8):
    assert torch.cuda.get_device_properties(i).gcnArchName.startswith("gfx950")
PY

if [ "$NODE_RANK" = 0 ] && [ "${ENGRAM_LOCK:-1}" = 1 ] && [[ "$LEVEL" =~ ^(L3|L4|D22)$ ]]; then
  # PP stage 0 (this node) holds the Engram layers; keep their two table shards resident (needs memlock unlimited).
  python3 -B "$HERE/engram_lock.py" "$OUT_DIR/engram_lock.log" \
    "$MODEL_DIR/model-00047-of-00048.safetensors" "$MODEL_DIR/model-00048-of-00048.safetensors" &
  lock_pid=$!
  trap 'kill $lock_pid 2>/dev/null || true' EXIT
  until grep -q 'ALL LOCKED' "$OUT_DIR/engram_lock.log" 2>/dev/null; do
    kill -0 "$lock_pid" || { echo "engram_lock.py exited early"; exit 1; }
    sleep 5
  done
fi

cd "$TREE/miles"
rayopts=(--num-gpus=8 --num-cpus=72 --object-store-memory=34359738368 --disable-usage-stats --node-ip-address="$NODE_IP"
  --min-worker-port=23000 --max-worker-port=23799)
if [ "$NODE_RANK" != 0 ]; then
  ray start --address="$HEAD_IP:$RAY_PORT" "${rayopts[@]}" --block
  exit 0
fi
ray start --head --port="$RAY_PORT" --include-dashboard=false "${rayopts[@]}"
export RAY_ADDRESS=$HEAD_IP:$RAY_PORT
echo "$(date -u +%FT%TZ) waiting for 16 GPUs"
until python3 -c 'import ray; ray.init(); assert ray.cluster_resources().get("GPU", 0) >= 16' 2>/dev/null; do sleep 10; done
echo "$(date -u +%FT%TZ) train.py"
python3 -u "$TREE/miles/train.py" "${MILES_ARGS[@]}" >>"$OUT_DIR/train.log" 2>&1
echo "$(date -u +%FT%TZ) train.py exited normally"
ray stop
