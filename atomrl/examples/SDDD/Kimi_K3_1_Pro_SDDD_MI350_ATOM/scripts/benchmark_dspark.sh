#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

# Launch a fresh, isolated native ATOM server for one benchmark mode.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  benchmark_dspark.sh <target-greedy|dspark-greedy|dspark-sampled> \
    <public-questions.jsonl> <result.json> \
    [--num-prompts N] [--max-tokens N] [--request-timeout SECONDS]

Set IMAGE to a local ATOM image built from this checkout, TARGET_MODEL to the
local Kimi-K3.1 Pro checkpoint, and DRAFT to the BF16 Pro export (DSpark only).
Each input row needs id (or question_id) and prompt (or turns[0]).
Existing server knobs: STARTUP_TIMEOUT, SERVER_PORT, MAX_MODEL_LEN,
MAX_NUM_BATCHED_TOKENS, MAX_NUM_SEQS, GPU_MEM_UTIL, ENFORCE_EAGER.
EOF
}

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then usage; exit 0; fi
if (( $# < 3 )); then usage >&2; exit 2; fi
mode=$1
questions=$2
out=$3
shift 3

client_args=()
while (( $# )); do
  case "$1" in
    --num-prompts|--max-tokens|--request-timeout)
      (( $# >= 2 )) || { echo "missing value for $1" >&2; exit 2; }
      client_args+=("$1=$2")
      shift 2
      ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

spec_args=()
draft_args=()
draft_mount=()
lossless=0
case "$mode" in
  target-greedy) ;;
  dspark-greedy|dspark-sampled)
    draft_dir="$(realpath -e "${DRAFT:?Set DRAFT to the BF16 Pro export}")"
    draft_args=(--draft "$draft_dir")
    draft_mount=(-v "$draft_dir:/draft:ro")
    spec_args=(--method dspark --draft-model /draft --num-speculative-tokens 7)
    if [[ "$mode" == dspark-sampled ]]; then lossless=1; fi
    ;;
  *) usage >&2; exit 2 ;;
esac

bench="$(cd "$(dirname "${BASH_SOURCE[0]}")/../benchmark" && pwd)"
target="$(realpath -e "${TARGET_MODEL:?Set TARGET_MODEL to the Kimi-K3.1 Pro checkpoint}")"
questions="$(realpath -e "$questions")"
[[ -f "$questions" ]] || { echo "not a question file: $questions" >&2; exit 2; }
python3 "$bench/run_client.py" check-configs --target "$target" "${draft_args[@]}"

startup_timeout="${STARTUP_TIMEOUT:-3600}"
port="${SERVER_PORT:-8000}"
if [[ ! "$startup_timeout" =~ ^[1-9][0-9]{0,8}$ ||
      ! "$port" =~ ^[1-9][0-9]{0,4}$ ]] || (( port > 65535 )); then
  echo "invalid STARTUP_TIMEOUT or SERVER_PORT" >&2
  exit 2
fi
image_id="$(docker image inspect --format '{{.Id}}' "${IMAGE:?Set IMAGE to a native ATOM image}")"

# Refuse a stale image that would silently serve the Pro draft non-causally.
if (( ${#spec_args[@]} )); then
  docker run --rm --network none --entrypoint python3 "$image_id" -c '
import ast
from importlib.util import find_spec
from pathlib import Path

root = Path(next(iter(find_spec("atom").submodule_search_locations)))
tree = ast.parse((root / "spec_decode/dspark_proposer.py").read_text())
if not any(
    (isinstance(node, ast.Attribute) and node.attr == "full_attention_causal")
    or (isinstance(node, ast.Constant) and node.value == "full_attention_causal")
    for node in ast.walk(tree)
):
    raise SystemExit("image lacks native causal DSpark support; rebuild from this checkout")
'
fi

mkdir -p "$(dirname "$out")"
if [[ -e "$out" || -L "$out" ]]; then
  echo "result already exists: $out" >&2
  exit 2
fi
work="$(mktemp -d -- "$(dirname "$out")/.atom-pro-benchmark.XXXXXXXX")"
work="$(realpath -e "$work")"
container=
cleanup() {
  if [[ -n "$container" ]]; then
    docker logs "$container" >"$out.server.log" 2>&1 || true
    docker rm -f "$container" >/dev/null 2>&1 || true
  fi
  rm -f -- "$work/startup.log" "$work/result.json"
  rmdir -- "$work"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
: >"$work/startup.log"

graph_args=(--cudagraph-mode FULL)
if [[ "${ENFORCE_EAGER:-0}" == 1 ]]; then graph_args=(--enforce-eager); fi
container="$(docker run -d \
  --device=/dev/kfd --device=/dev/dri --group-add video --group-add render \
  --security-opt seccomp=unconfined --cap-add=SYS_PTRACE \
  --network none --shm-size 64g --ulimit memlock=-1:-1 \
  -e NCCL_TIMEOUT=7200 -e AITER_LOG_LEVEL=WARNING -e AITER_CUSTOM_AR_MAX_SIZE=134217728 \
  -e ATOM_MONO_ENABLE=0 -e ATOM_LOG_LEVEL=INFO -e ATOM_ENABLE_RELAXED_MTP=0 \
  -e "ATOM_SPEC_LOSSLESS_SAMPLING=$lossless" \
  -v "$target:/target:ro" "${draft_mount[@]}" \
  -v "$bench:/bench:ro" -v "$questions:/questions.jsonl:ro" \
  -v "$work/startup.log:/startup.log:ro" \
  --entrypoint python3 "$image_id" -m atom.entrypoints.openai_server \
  --model /target --served-model-name Kimi-K3.1-Pro --trust-remote-code \
  --tensor-parallel-size 8 --decode-context-parallel-size 1 \
  --kv_cache_dtype bf16 --index-cache-dtype fp8 --block-size 128 \
  --level 0 "${graph_args[@]}" --no-enable_prefix_caching \
  --max-model-len "${MAX_MODEL_LEN:-16384}" --max-num-seqs "${MAX_NUM_SEQS:-8}" \
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS:-10240}" \
  --gpu-memory-utilization "${GPU_MEM_UTIL:-0.85}" \
  --host 127.0.0.1 --server-port "$port" "${spec_args[@]}")"

base_url="http://127.0.0.1:$port"
deadline=$((SECONDS + startup_timeout))
while true; do
  if [[ "$(docker inspect --format '{{.State.Running}}' "$container")" != true ]]; then
    echo "server exited during startup; see $out.server.log" >&2
    exit 1
  fi
  if docker exec "$container" python3 -c \
    'import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=2).close()' \
    "$base_url/health" >/dev/null 2>&1; then
    break
  fi
  if (( SECONDS >= deadline )); then
    echo "server startup timed out; see $out.server.log" >&2
    exit 1
  fi
  sleep 5
done

# Capture this container's log after readiness. The client must see a positive
# arm signal before it requests any completions; /health alone is insufficient.
docker logs "$container" >"$work/startup.log" 2>&1
docker exec "$container" python3 /bench/run_client.py run \
  --mode "$mode" --base-url "$base_url" --questions /questions.jsonl \
  --server-log /startup.log --image-id "$image_id" \
  "${client_args[@]}" >"$work/result.json"
# Publish atomically and never replace a result from another invocation.
ln -T -- "$work/result.json" "$out"
echo "result: $out"
