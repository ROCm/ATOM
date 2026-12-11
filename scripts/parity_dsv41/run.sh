#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# DeepSeek-V4.1 render/parse parity harness (ATOMesh gRPC vs vLLM), one command, CPU only:
#   1. corpus  (vLLM image python: tokenizers) -> corpus.json
#   2. vLLM    (`vllm launch render` on CPU, recipe flags) -> vllm.json
#   3. ATOMesh (cargo test --lib parity_dsv41 -- --ignored, rocm/atom-dev) -> atomesh.json
#   4. compare -> report.json + report.md
# Containers get no GPU devices. Re-runnable; outputs under $OUT.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
# Required: MODEL_DIR (DeepSeek-V4.1 checkpoint), BUILD_CACHE (cargo home/target and outputs; must be
# under SHARE, which is mounted into both containers at the same path).
: "${MODEL_DIR:?set MODEL_DIR to the DeepSeek-V4.1 checkpoint directory}"
: "${BUILD_CACHE:?set BUILD_CACHE to a writable directory for cargo and the outputs}"
SHARE="${SHARE:-$BUILD_CACHE}"
OUT="${OUT:-$BUILD_CACHE/parity_dsv41}"
VLLM_IMAGE="${VLLM_IMAGE:-vllm/vllm-openai-rocm:deepseek-v41-flash-8a13616}"
RUST_IMAGE="${RUST_IMAGE:-rocm/atom-dev:nightly_202611171508}"
# Optional: an aiperf mmap directory of the AgentX traces (index.dat, dataset.dat) for the agentx cases.
AGENTX_MMAP="${AGENTX_MMAP:-}"
AGENTX_N="${AGENTX_N:-3}"
PORT="${PORT:-18100}"
VLLM_C="${VLLM_C:-mesh_parity_vllm}"
RUST_C="${RUST_C:-mesh_parity_rust}"
KEEP="${KEEP:-0}"   # 1: leave the containers running

mkdir -p "$OUT/logs"
MOUNTS=(-v "$SHARE:$SHARE" -v "$REPO:$REPO" -v "$MODEL_DIR:$MODEL_DIR:ro")
[ -n "$AGENTX_MMAP" ] && MOUNTS+=(-v "$AGENTX_MMAP:$AGENTX_MMAP:ro")

start() {  # name image extra-args...
    local name=$1 image=$2
    shift 2
    if ! docker ps --format '{{.Names}}' | grep -qx "$name"; then
        docker rm -f "$name" >/dev/null 2>&1 || true
        docker run -d --name "$name" "${MOUNTS[@]}" "$@" --entrypoint sleep "$image" infinity >/dev/null
    fi
}
cleanup() {
    if [ "$KEEP" != 1 ]; then
        docker rm -f "$VLLM_C" "$RUST_C" >/dev/null 2>&1 || true
    fi
}
trap cleanup EXIT

echo "[parity] containers"
start "$VLLM_C" "$VLLM_IMAGE" --network none \
    -e VLLM_TARGET_DEVICE=cpu -e HF_HUB_OFFLINE=1 -e VLLM_USE_RUST_FRONTEND=0 \
    -e HF_HOME="$OUT/hf"
start "$RUST_C" "$RUST_IMAGE" \
    -e CARGO_HOME="$BUILD_CACHE/cargo" -e CARGO_TARGET_DIR="${PARITY_TARGET:-$BUILD_CACHE/target-grpc-parity}" \
    -w "$REPO/atom/mesh"

echo "[parity] corpus"
docker exec "$VLLM_C" python3 "$HERE/corpus.py" --model-dir "$MODEL_DIR" --out "$OUT/corpus.json" \
    ${AGENTX_MMAP:+--agentx-mmap "$AGENTX_MMAP"} --agentx-n "$AGENTX_N"

echo "[parity] vLLM render server (CPU, serving recipe flags)"
if ! docker exec "$VLLM_C" python3 -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:$PORT/ping')" 2>/dev/null; then
    docker exec -d "$VLLM_C" bash -c "python3 $HERE/vllm_render_server.py $MODEL_DIR \
        --served-model-name deepseek-ai/DeepSeek-V4.1-Flash --tokenizer-mode deepseek_v41 \
        --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41 --enable-auto-tool-choice \
        --language-model-only --max-model-len 1048576 --host 127.0.0.1 --port $PORT \
        > $OUT/logs/render_server.log 2>&1"
    for _ in $(seq 1 120); do
        if docker exec "$VLLM_C" python3 -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:$PORT/ping')" 2>/dev/null; then
            break
        fi
        sleep 2
    done
fi
docker exec "$VLLM_C" python3 "$HERE/vllm_side.py" --corpus "$OUT/corpus.json" --out "$OUT/vllm.json" \
    --url "http://127.0.0.1:$PORT"

echo "[parity] ATOMesh dumper (cargo test --lib parity_dsv41)"
docker exec -e PARITY_CORPUS="$OUT/corpus.json" -e PARITY_OUT="$OUT/atomesh.json" \
    -e PARITY_MODEL_DIR="$MODEL_DIR" "$RUST_C" bash -lc \
    "export PATH=/root/.cargo/bin:\$PATH; cargo test --lib -j 64 parity_dsv41 -- --ignored --nocapture" \
    > "$OUT/logs/atomesh_dumper.log" 2>&1 || { tail -40 "$OUT/logs/atomesh_dumper.log"; exit 1; }
tail -3 "$OUT/logs/atomesh_dumper.log"

echo "[parity] compare"
docker exec "$VLLM_C" python3 "$HERE/compare.py" --corpus "$OUT/corpus.json" --atomesh "$OUT/atomesh.json" \
    --vllm "$OUT/vllm.json" --model-dir "$MODEL_DIR" --out-dir "$OUT" > "$OUT/logs/compare.log"
# Files written as root in the containers: hand them back.
docker exec "$VLLM_C" chown -R "$(id -u):$(id -g)" "$OUT" 2>/dev/null || true
echo "[parity] report: $OUT/report.md, $OUT/report.json"
