#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

# Serve Kimi K3 with one DSpark draft on ATOM and record acceptance statistics.
#
# One invocation is one fresh server for one draft. scripts/run_benchmark.sh
# wraps this script with restart-and-resume; call that one unless you are
# debugging the server itself.
#
#   benchmark_dspark.sh <draft_dir> <label> [num_prompts] [max_tokens]
#
# Environment:
#   TARGET_MODEL   Kimi K3 checkpoint directory     (required)
#   BENCH_DIR      directory holding run_client.py  (required)
#   QUESTION_SETS  space-separated name:path pairs  (required)
#   RESULT_DIR     where JSON and logs land         (default $BENCH_DIR/results)
#   IMAGE          docker image                     (default kimi_k3_dspark_atom:latest)
#   SERVER_PORT    HTTP port                        (default 8000)
#   NUM_SPEC       --num-speculative-tokens         (default 7)
#   MAX_NUM_SEQS   --max-num-seqs                   (default 8)
#   NCCL_SOCKET_IFNAME, NCCL_IB_HCA, NCCL_IB_GID_INDEX, NCCL_DMABUF_ENABLE
#                  passed to the server only when set
#
# max_num_seqs defaults to 8 because K3's recurrent state is allocated per
# slot: at 64 the state pool alone asks for 28.91 GB against a KV budget of
# about 19 GB and the engine refuses to start. The client is serial, so nothing
# above 1 is exercised anyway.
#
# Several question sets share one server on purpose. Loading K3 takes many
# minutes, and although /debug/mtp_stats is cumulative since server start, the
# client records the counters before and after its own run and reports the
# difference, so each set still gets an isolated measurement.

set -uo pipefail

DRAFT_DIR="${1:?usage: benchmark_dspark.sh <draft_dir> <label> [num_prompts] [max_tokens]}"
LABEL="${2:?missing label}"
NUM_PROMPTS="${3:-20}"
MAX_TOKENS="${4:-256}"

TARGET_MODEL="${TARGET_MODEL:?Set TARGET_MODEL to the Kimi-K3 model directory}"
BENCH_DIR="${BENCH_DIR:?Set BENCH_DIR to the directory holding run_client.py}"
QUESTION_SETS="${QUESTION_SETS:?Set QUESTION_SETS to name:path pairs}"
IMAGE="${IMAGE:-kimi_k3_dspark_atom:latest}"
RESULT_DIR="${RESULT_DIR:-$BENCH_DIR/results}"
SERVER_PORT="${SERVER_PORT:-8000}"
NUM_SPEC="${NUM_SPEC:-7}"
# Serving uses an fp8 KV cache, the same as the training teacher.
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-fp8}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-3600}"
# Sized for question sets whose prompts stay under about 10k tokens. Raise both
# for sets with longer inputs.
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-10240}"

mkdir -p "$RESULT_DIR"
SERVER_LOG="$RESULT_DIR/server_${LABEL}.log"
CONTAINER="atom-dspark-${LABEL}"

echo "=== benchmark_dspark: $LABEL ==="
echo "  target : $TARGET_MODEL"
echo "  draft  : $DRAFT_DIR"
echo "  kv     : $KV_CACHE_DTYPE"
echo "  window : $MAX_MODEL_LEN (batched tokens $MAX_NUM_BATCHED_TOKENS)"
python3 -m json.tool "$DRAFT_DIR/config.json" | grep -E 'rope|mscale' || true

docker rm -f "$CONTAINER" >/dev/null 2>&1
# Another server on the same port would answer the health check below and the
# client would then measure that server's draft.
if curl -sf "http://127.0.0.1:${SERVER_PORT}/health" >/dev/null; then
  echo "port ${SERVER_PORT} is already served by another healthy process" >&2
  exit 2
fi

SPEC_ARGS_EXTRA=()
if [[ -n "${ONLINE_QUANT_CONFIG:-}" ]]; then
  SPEC_ARGS_EXTRA=(--online_quant_config "$ONLINE_QUANT_CONFIG")
fi

EAGER_ARGS=()
if [[ -n "${CUDAGRAPH_MODE:-}" ]]; then
  EAGER_ARGS+=(--cudagraph-mode "$CUDAGRAPH_MODE")
fi
# Eager mode separates a numerics problem from a graph-replay problem.
if [[ "${ENFORCE_EAGER:-0}" == "1" ]]; then
  EAGER_ARGS=(--enforce-eager)
fi

SPEC_ARGS=(--method dspark --draft-model /draft --num-speculative-tokens "$NUM_SPEC")
if [[ -n "${DSPARK_CONFIG:-}" ]]; then
  SPEC_ARGS+=(--dspark-config "$DSPARK_CONFIG")
fi
# DISABLE_SPEC=1 serves the target alone: the output that greedy speculative
# decoding must reproduce token for token.
if [[ "${DISABLE_SPEC:-0}" == "1" ]]; then
  SPEC_ARGS=()
fi

# NCCL fabric settings and the host's Ionic userspace provider, as in
# run_multinode_rank.sh: passed through only when present.
NET_ARGS=()
for nccl_setting in NCCL_SOCKET_IFNAME NCCL_IB_HCA NCCL_IB_GID_INDEX NCCL_DMABUF_ENABLE; do
  if [[ -n "${!nccl_setting:-}" ]]; then
    NET_ARGS+=(-e "${nccl_setting}=${!nccl_setting}")
  fi
done
if [[ -d /dev/infiniband ]]; then
  NET_ARGS+=(-v /dev/infiniband:/dev/infiniband)
  for rdma_device in /dev/infiniband/*; do
    [[ -c "$rdma_device" ]] && NET_ARGS+=(--device "$rdma_device:$rdma_device")
  done
fi
HOST_IBVERBS_PROVIDER=/usr/lib/x86_64-linux-gnu/libibverbs/libionic-rdmav34.so
HOST_IONIC_LIB=/usr/lib/x86_64-linux-gnu/libionic.so.1
if [[ -f "$HOST_IBVERBS_PROVIDER" && -f "$HOST_IONIC_LIB" ]]; then
  NET_ARGS+=(
    -v "$HOST_IBVERBS_PROVIDER:$HOST_IBVERBS_PROVIDER:ro"
    -v "$HOST_IONIC_LIB:$HOST_IONIC_LIB:ro"
  )
fi

# No --rm: the container has to outlive its own exit so `docker logs` can still
# explain a failed startup.
docker run -d --name "$CONTAINER" \
  --device=/dev/kfd --device=/dev/dri --group-add video --group-add render \
  --security-opt seccomp=unconfined --cap-add=SYS_PTRACE \
  --ipc=host --shm-size 128g --network host --ulimit memlock=-1:-1 \
  "${NET_ARGS[@]}" \
  -e NCCL_TIMEOUT=7200 \
  -v "$TARGET_MODEL":/target:ro \
  -v "$DRAFT_DIR":/draft:ro \
  "$IMAGE" \
  python -m atom.entrypoints.openai_server \
    --model /target \
    --served-model-name Kimi-K3 \
    "${SPEC_ARGS[@]}" \
    "${SPEC_ARGS_EXTRA[@]}" \
    "${EAGER_ARGS[@]}" \
    --kv_cache_dtype "$KV_CACHE_DTYPE" \
    -tp 8 \
    --trust-remote-code \
    --max-model-len "$MAX_MODEL_LEN" \
    --max-num-seqs "${MAX_NUM_SEQS:-8}" \
    --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" \
    --gpu-memory-utilization 0.93 \
    --block-size 128 \
    --no-enable_prefix_caching \
    --server-port "$SERVER_PORT" \
  >/dev/null || { echo "docker run failed"; exit 1; }

cleanup() {
  echo "--- stopping server ---"
  docker logs "$CONTAINER" >"$SERVER_LOG" 2>&1 || true
  docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
}
trap cleanup EXIT

echo "--- waiting for /health (timeout ${STARTUP_TIMEOUT}s) ---"
deadline=$((SECONDS + STARTUP_TIMEOUT))
while true; do
  if ! docker ps --format '{{.Names}}' | grep -qx "$CONTAINER"; then
    echo "server container exited early; last 60 log lines:"
    docker logs "$CONTAINER" 2>&1 | tail -60
    exit 1
  fi
  if curl -sf "http://127.0.0.1:${SERVER_PORT}/health" >/dev/null; then
    break
  fi
  if (( SECONDS > deadline )); then
    echo "startup timed out"
    exit 1
  fi
  sleep 10
done
echo "--- server up after ${SECONDS}s ---"

# Which aux-capture path the serving side took, and the draft's rope settings.
docker logs "$CONTAINER" 2>&1 \
  | grep -aiE "dspark|hidden states extraction|rope|aux" \
  | tail -40 >"$RESULT_DIR/startup_${LABEL}.log"

rc=0
for entry in $QUESTION_SETS; do
  set_name="${entry%%:*}"
  set_path="${entry#*:}"
  if [[ ! -f "$set_path" ]]; then
    echo "!!! question set $set_name not found at $set_path, skipping"
    rc=1
    continue
  fi
  echo
  echo "=== question set: $set_name ($set_path) ==="
  # CLIENT_EXTRA_ARGS is unquoted on purpose: it has to word-split.
  # shellcheck disable=SC2086
  python3 "$BENCH_DIR/run_client.py" \
    --base-url "http://127.0.0.1:${SERVER_PORT}" \
    --model Kimi-K3 \
    --questions "$set_path" \
    --num-prompts "$NUM_PROMPTS" \
    --max-tokens "$MAX_TOKENS" \
    --num-spec "$NUM_SPEC" \
    --label "${LABEL}-${set_name}" \
    ${CLIENT_EXTRA_ARGS:-} \
    --out "$RESULT_DIR/bench_${LABEL}-${set_name}.json" || rc=$?
  echo "result -> $RESULT_DIR/bench_${LABEL}-${set_name}.json"
done

exit $rc
