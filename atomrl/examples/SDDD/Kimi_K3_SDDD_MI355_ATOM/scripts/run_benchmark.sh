#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

# Benchmark one draft on a list of question sets, restarting the server when
# it stops answering.
#
# benchmark_dspark.sh has no restart of its own: once the client exits with 42
# (one request timed out, so the engine is stuck) or 43 (planned rotation), it
# stops there. An engine can stop mid-set while /health keeps answering 200,
# because the API front end and the engine core are separate processes.
#
# This wrapper adds two things:
#   1. on a non-zero exit, restart the server and continue with --resume
#   2. before restarting, drop the sets that already have a final JSON.
#      run_client.py deletes its .partial.json on the final flush, so --resume
#      has nothing to read for a finished set and would run it again from the
#      start.
#
# Continuing across server restarts is a valid measurement: the accepted-length
# distribution adds up over forward steps, run_client.py reads the cumulative
# distribution back from the partial file as its baseline and uses the server
# counters only as the start of the next increment, prefix caching is off, and
# sampling is greedy.
#
# Usage (everything through the environment, so several can run side by side):
#   BENCH_DIR_ROOT=... TARGET_MODEL=... DRAFT=... LABEL=bf16-final SETS="math500" \
#     bash scripts/run_benchmark.sh
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH="${BENCH_DIR_ROOT:?Set BENCH_DIR_ROOT to the directory holding data/<set>.jsonl}"
RESULTS=$BENCH/results
DRAFT="${DRAFT:?Set DRAFT to the exported draft directory}"
LABEL="${LABEL:?Set LABEL to a name for this run}"
SETS="${SETS:?Set SETS to the question set names}"
MAX_TOKENS="${MAX_TOKENS:-12288}"
BENCH_NUM_PROMPTS="${BENCH_NUM_PROMPTS:-0}"
MAX_RESTARTS="${MAX_RESTARTS:-12}"
BENCH_RETRY_UNEXPECTED="${BENCH_RETRY_UNEXPECTED:-1}"
ROTATE_AFTER="${ROTATE_AFTER:-400}"
REQUEST_TIMEOUT="${REQUEST_TIMEOUT:-900}"

export TARGET_MODEL="${TARGET_MODEL:?Set TARGET_MODEL to the Kimi-K3 model directory}"
export IMAGE="${BENCH_IMAGE:-kimi_k3_dspark_atom:latest}"
# benchmark_dspark.sh takes run_client.py from BENCH_DIR.
BENCH_DIR="$(cd "${SCRIPT_DIR}/../benchmark" && pwd)"
export BENCH_DIR
export RESULT_DIR=$RESULTS
export MAX_NUM_SEQS=8
export KV_CACHE_DTYPE=fp8
export STARTUP_TIMEOUT=3600
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-10240}"

log() { echo "[$(date -u '+%F %T')] [$LABEL] $*"; }

for attempt in $(seq 0 "$MAX_RESTARTS"); do
  pending=""
  for s in $SETS; do
    if [[ -f "$RESULTS/bench_${LABEL}-${s}.json" && ! -f "$RESULTS/bench_${LABEL}-${s}.json.partial.json" ]]; then
      continue
    fi
    pending="$pending $s"
  done
  pending="${pending# }"

  [[ -z "$pending" ]] && { log "all question sets are finished"; break; }
  log "attempt $attempt, pending: $pending"

  qs=""
  for s in $pending; do qs="$qs $s:$BENCH/data/$s.jsonl"; done
  export QUESTION_SETS="${qs# }"
  export CLIENT_EXTRA_ARGS="--temperature 0 --top-p 1.0 --request-timeout $REQUEST_TIMEOUT --rotate-after $ROTATE_AFTER --resume"

  bash "${SCRIPT_DIR}/benchmark_dspark.sh" \
    "$DRAFT" "$LABEL" "$BENCH_NUM_PROMPTS" "$MAX_TOKENS"
  rc=$?
  log "benchmark_dspark.sh exited with $rc"
  case "$rc" in
    0)  ;;
    42) log "engine stuck; restarting and resuming" ;;
    43) log "planned rotation; restarting and resuming" ;;
    *)
      log "unexpected exit code $rc (see $RESULTS/server_${LABEL}.log)"
      [[ "${BENCH_RETRY_UNEXPECTED}" == "1" ]] || exit "$rc"
      log "retrying because BENCH_RETRY_UNEXPECTED=1"
      ;;
  esac
  sleep 30
done

log "=== summary ==="
missing=0
for s in $SETS; do
  f="$RESULTS/bench_${LABEL}-${s}.json"
  [[ -f "$f" ]] || { echo "  $s: missing"; missing=1; continue; }
  python3 - "$f" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print(f"  {d['label']:34} n={d['n']:5} tok/fwd={d['tok_per_fwd']:.4f} "
      f"accept={100*d['acceptance_rate']:.2f}% steps={d['forward_steps']}")
PY
done
(( missing == 0 )) || exit 1
