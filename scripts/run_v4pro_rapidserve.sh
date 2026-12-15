#!/bin/bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# Start DeepSeek-V4-Pro-0813 under RapidServe (intra-GPU prefill/decode
# disaggregation) with DSpark speculative decoding, DP attention and EP.
#
# Usage:  bash scripts/run_v4pro_rapidserve.sh [EXTRA_SERVER_ARGS...]
#
# Launch it with the Bash tool's `run_in_background: true` (never a trailing
# `&`), then gate on the real readiness check before sending any traffic:
#
#   bash scripts/wait_server_ready.sh 8888 20 10 /app/logs_claude/atom_server.log
#
# Env overrides (all optional):
#   MODEL, PORT, TP, LOG_FILE, HF_HOME
#   CLEAR_COMPILE_CACHE=0   keep /root/.cache/atom (default 1 = wipe it)
#   HF_HUB_OFFLINE=1        resolve the model from HF_HOME only, no network
#
# Topology this produces: `--enable-dp-attention` makes DisaggCoreManager pick
# the PAIRED rapidserve layout -- tp*dp = 8 pairs, each one prefill + one
# decode process at TP=1 sharing a single GPU, weights and KV aliased over
# CUDA IPC. Engine indices 0-7 are prefill, 8-15 decode; only the decode slice
# is routable (`DisaggCoreManager._route_window`).

set -uo pipefail

MODEL="${MODEL:-deepseek-ai/DeepSeek-V4-Pro-0813}"
PORT="${PORT:-8888}"
TP="${TP:-8}"
LOG_FILE="${LOG_FILE:-/app/logs_claude/atom_server.log}"

# The model directory, as requested. Must be exported before the server starts:
# transformers resolves the snapshot at import time of the tokenizer.
export HF_HOME="${HF_HOME:-/workspace/hf_cache}"

# --- Environment -----------------------------------------------------------
# The run's own knobs, verbatim from the command this script encodes.
export ATOM_DP_SESSION_AFFINITY=1     # sticky session -> one DP rank, for prefix reuse
export ATOM_DP_LB_REQ_EQUIV=512       # token-equivalent decode pressure per in-flight req
export ATOM_ENABLE_PREFILL_DELAYER=1  # coalesce waiting prefills (on by default under DPA)
export ATOM_DISABLE_MORI_ALL2ALL=1    # EP via the DP all_gather/reduce path, not MoRI
# One log line per scheduler step, on all three schedulers. Deliberate here --
# it is how a rapidserve batch is told apart from a baseline one -- but it is
# NOT free at decode rates with 128 concurrent requests: expect a large log.
# Set ATOM_LOG_SCHED_BATCHES=0 for a clean throughput number.
export ATOM_LOG_SCHED_BATCHES="${ATOM_LOG_SCHED_BATCHES:-1}"

# CLAUDE.md critical rule: suppress aiter kernel log flooding.
export AITER_LOG_LEVEL="${AITER_LOG_LEVEL:-WARNING}"
# DeepSeek-V4-Pro family requirements (run-atom-workload): without these the
# model silently regresses. Override only if you are deliberately A/B-ing them.
export AITER_BF16_FP8_MOE_BOUND="${AITER_BF16_FP8_MOE_BOUND:-0}"
export ATOM_MOE_GU_ITLV="${ATOM_MOE_GU_ITLV:-1}"

# CLAUDE.md critical rule: a stale compile cache fails silently after code
# changes. Wipe it unless the caller is deliberately reusing it.
if [ "${CLEAR_COMPILE_CACHE:-1}" = "1" ]; then
    echo "=== clearing compile cache (/root/.cache/atom) ==="
    rm -rf /root/.cache/atom/* 2>/dev/null || true
fi

mkdir -p "$(dirname "$LOG_FILE")"

echo "=== starting ATOM server ==="
echo "  model   : $MODEL"
echo "  HF_HOME : $HF_HOME"
echo "  tp      : $TP      port: $PORT"
echo "  log     : $LOG_FILE"
echo "  commit  : $(git -C "$(dirname "$0")/.." rev-parse --short HEAD 2>/dev/null || echo '?')"

# stdout/stderr go STRAIGHT to the log file, not through `tee`:
# `wait_infer_drain.sh` discovers the server log by readlink-ing
# /proc/<server pid>/fd/1, and a pipe to tee would hand it a pipe instead of a
# path. Follow the run with `tail -f "$LOG_FILE"` if you want it on screen.
#
# `exec` so this shell is REPLACED by the server: the Bash tool's background
# task then tracks the server process itself, and TaskStop reaches the real
# process instead of a wrapper that would orphan it holding GPU memory.
exec > "$LOG_FILE" 2>&1
exec python -m atom.entrypoints.openai_server \
    --model "$MODEL" \
    --served-model-name "$MODEL" \
    -tp "$TP" \
    --timeout-keep-alive 900 \
    --data-parallel-size 1 \
    --index-cache-dtype fp4 \
    --enable-prefix-caching \
    --gpu-memory-utilization 0.9 \
    --max-num-batched-tokens 16384 \
    --attn-prefill-chunk-size 16384 \
    --state-checkpoint-interval-tokens 8192 \
    --level 3 \
    --cudagraph-mode FULL \
    --method dspark \
    --num-speculative-tokens 6 \
    --max-num-seqs 128 \
    --kv-cache-dtype fp8 \
    --enable-expert-parallel \
    --enable-dp-attention \
    --dp-load-balance least_tokens \
    --cudagraph-capture-sizes '[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,32,48,64,128]' \
    --server-port="$PORT" \
    --enable-rapidserve \
    "$@"
