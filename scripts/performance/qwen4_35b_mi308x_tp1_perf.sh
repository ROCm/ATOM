#!/usr/bin/env bash
# Qwen4-35B-A3B-FP8 MI308X TP1 helpers (recipe: recipes/atom_sglang/Qwen4-35B-A3B-FP8.md)
#
# Usage:
#   bash scripts/performance/qwen4_35b_mi308x_tp1_perf.sh launch
#   MODE=latency|throughput bash scripts/performance/qwen4_35b_mi308x_tp1_perf.sh sweep
#   MODE=latency bash scripts/performance/qwen4_35b_mi308x_tp1_perf.sh one 8192 32
#
# Environment:
#   MODEL_PATH   checkpoint (default /raid/models/Qwen4-35B-A3B-FP8)
#   PORT         server port (default 30080)
#   MODE         latency (num_prompts=concurrency) or throughput (num_prompts≈2×)
#   SIMULATE_ACC set to 0 to skip exporting SGLANG_SIMULATE_ACC_LEN (default 1 → 3)
#   WORKDIR      logs + jsonl root (default /workspace/qwen4_perf_v3)

set -euo pipefail

MODEL_PATH="${MODEL_PATH:-/raid/models/Qwen4-35B-A3B-FP8}"
PORT="${PORT:-30080}"
MODE="${MODE:-latency}"
SIMULATE_ACC="${SIMULATE_ACC:-1}"
WORKDIR="${WORKDIR:-/workspace/qwen4_perf_v3}"
OSL="${OSL:-2048}"
# shellcheck disable=SC2206
ISLS=(${ISLS:-4098 8192 16384 32768 63488})
# shellcheck disable=SC2206
BSS=(${BSS:-1 2 4 8 16 24 32 48})
RESULT_JSONL="${RESULT_JSONL:-$WORKDIR/bench_results.jsonl}"

CMD="${1:-}"
shift || true

max_bs_for_isl() {
  local isl="$1"
  # Capacity cliff at ISL≈64k: keep concurrency low for latency work.
  if (( isl >= 60000 )); then
    echo 8
  else
    echo 48
  fi
}

num_prompts_for() {
  local bs="$1"
  case "$MODE" in
    latency) echo "$bs" ;;
    throughput)
      local np=$((bs * 2))
      (( np < 8 )) && np=8
      (( np > 48 )) && np=48
      echo "$np"
      ;;
    *) echo "MODE must be latency or throughput (got $MODE)" >&2; exit 2 ;;
  esac
}

export_env() {
  export PYTHONPATH="${PYTHONPATH:-/app/sglang/python:/app/ATOM}"
  export SGLANG_PLUGINS=atom_sglang
  export SGLANG_EXTERNAL_MODEL_PACKAGE=atom.plugin.sglang.models
  export SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE=atom.plugin.sglang.models
  export SGLANG_USE_AITER=1
  export SGLANG_AITER_KV_CACHE_LAYOUT=nhd
  export AITER_MOE_PADDING_SIZE=128
  export FLYDSL_RUNTIME_CACHE_DIR="${FLYDSL_RUNTIME_CACHE_DIR:-$WORKDIR/cache/flydsl}"
  export ATOM_REPLAYSSM_CACHE_LEN=16
  if [[ -z "${AITER_CONFIG_GEMM_BF16:-}" && -f /app/configs/qwen4_bf16_tuned_gemm.csv ]]; then
    export AITER_CONFIG_GEMM_BF16=/app/configs/qwen4_bf16_tuned_gemm.csv
  fi
  unset AITER_CONFIG_FMOE AITER_USE_NT || true
  export ATOM_QWEN4_EXP_GDN_FUSED_VERIFY=1
  export ATOM_SGLANG_REPLAYSSM_FUSED_FRONT=1
  export ATOM_QWEN4_EXP_AITER_HC_ROWS=16
  export ATOM_QWEN4_EXP_QSA_FRONT=1
  export ATOM_QWEN4_EXP_FUSED_QSA_METADATA=1
  export ATOM_QWEN4_EXP_FUSED_SHARED_MLP=1
  export ATOM_QWEN4_EXP_MOE_FRONT=1
  export ATOM_QWEN4_EXP_PACKED_PROJ=1
  export ATOM_QWEN4_EXP_PACKED_LM_HEAD=1
  export ATOM_SGLANG_DRAFT_LM_HEAD_FP8=1
  export ATOM_SGLANG_ASYNC_SEQ_LENS=1
  if [[ "$SIMULATE_ACC" == "1" ]]; then
    export SGLANG_SIMULATE_ACC_LEN=3
  else
    unset SGLANG_SIMULATE_ACC_LEN || true
  fi
}

do_launch() {
  export_env
  mkdir -p "$WORKDIR/logs" "$FLYDSL_RUNTIME_CACHE_DIR"
  echo "Launching Qwen4-35B TP1 on :$PORT (SIMULATE_ACC=$SIMULATE_ACC)"
  nohup python3 -m sglang.launch_server \
    --model-path "$MODEL_PATH" \
    --trust-remote-code \
    --host 127.0.0.1 --port "$PORT" \
    --tp 1 --ep-size 1 \
    --attention-backend aiter \
    --kv-cache-dtype bf16 \
    --page-size 64 \
    --context-length 132096 \
    --max-running-requests 64 \
    --mem-fraction-static 0.88 \
    --chunked-prefill-size 32768 \
    --max-prefill-tokens 32768 \
    --cuda-graph-backend-decode full \
    --cuda-graph-max-bs-decode 64 \
    --speculative-algo=NEXTN \
    --speculative-num-steps=3 \
    --speculative-eagle-topk=1 \
    --speculative-num-draft-tokens=4 \
    --sampling-defaults openai \
    --mamba-radix-cache-strategy extra_buffer \
    --max-mamba-cache-size 330 \
    >"$WORKDIR/logs/repro_server.log" 2>&1 &
  echo "PID=$! log=$WORKDIR/logs/repro_server.log"
}

wait_ready() {
  local i
  for i in $(seq 1 600); do
    if curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
      echo "Server ready on :$PORT"
      return 0
    fi
    sleep 2
  done
  echo "ERROR: server not ready" >&2
  return 1
}

extract_row() {
  local log="$1" isl="$2" bs="$3"
  python3 - "$log" "$RESULT_JSONL" "$isl" "$OSL" "$bs" <<'PY'
import json, re, sys
log = open(sys.argv[1], errors="replace").read()
out, isl, osl, bs = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])

def grab(pat):
    m = re.search(pat, log, re.I)
    return float(m.group(1)) if m else None

row = {
    "isl": isl,
    "osl": osl,
    "batch": bs,
    "request_throughput": grab(r"Request throughput \(req/s\):\s*([0-9.]+)"),
    "input_throughput": grab(r"Input token throughput \(tok/s\):\s*([0-9.]+)"),
    "output_throughput": grab(r"Output token throughput \(tok/s\):\s*([0-9.]+)"),
    "total_throughput": grab(r"Total token throughput \(tok/s\):\s*([0-9.]+)"),
    "ttft_mean_ms": grab(r"Mean TTFT \(ms\):\s*([0-9.]+)"),
    "ttft_median_ms": grab(r"Median TTFT \(ms\):\s*([0-9.]+)"),
    "ttft_p99_ms": grab(r"P99 TTFT \(ms\):\s*([0-9.]+)"),
    "tpot_mean_ms": grab(r"Mean TPOT \(ms\):\s*([0-9.]+)"),
    "tpot_median_ms": grab(r"Median TPOT \(ms\):\s*([0-9.]+)"),
    "tpot_p99_ms": grab(r"P99 TPOT \(ms\):\s*([0-9.]+)"),
    "itl_mean_ms": grab(r"Mean ITL \(ms\):\s*([0-9.]+)"),
}
open(out, "a", encoding="utf-8").write(json.dumps(row) + "\n")
print("ROW", json.dumps(row))
PY
}

run_one() {
  local isl="$1" bs="$2"
  local np cap tag
  np="$(num_prompts_for "$bs")"
  cap="$(max_bs_for_isl "$isl")"
  if (( bs > cap )); then
    echo "SKIP isl=$isl bs=$bs (cap=$cap for this ISL under MODE=$MODE)"
    return 0
  fi
  tag="isl${isl}_bs${bs}"
  echo "==== BENCH ${tag} np=${np} mode=${MODE} $(date -Is) ===="
  if ! python3 -m sglang.bench_serving \
      --backend sglang-oai \
      --base-url "http://127.0.0.1:${PORT}" \
      --model "$MODEL_PATH" \
      --dataset-name random \
      --random-input-len "$isl" \
      --random-output-len "$OSL" \
      --random-range-ratio 1.0 \
      --num-prompts "$np" \
      --max-concurrency "$bs" \
      >"$WORKDIR/logs/bench_${tag}.log" 2>&1; then
    echo "BENCH_FAIL $tag"
    echo "{\"isl\":$isl,\"osl\":$OSL,\"batch\":$bs,\"error\":1}" >>"$RESULT_JSONL"
    return 0
  fi
  extract_row "$WORKDIR/logs/bench_${tag}.log" "$isl" "$bs"
}

do_sweep() {
  export_env
  wait_ready
  mkdir -p "$WORKDIR/logs"
  : >"$RESULT_JSONL"
  local isl bs
  echo "SWEEP_START $(date -Is) MODE=$MODE SIMULATE_ACC=$SIMULATE_ACC" | tee -a "$WORKDIR/logs/sweep_master.log"
  for isl in "${ISLS[@]}"; do
    for bs in "${BSS[@]}"; do
      run_one "$isl" "$bs" | tee -a "$WORKDIR/logs/sweep_master.log"
    done
  done
  echo "SWEEP_DONE $(date -Is)" | tee -a "$WORKDIR/logs/sweep_master.log"
  echo "Results: $RESULT_JSONL"
}

case "$CMD" in
  launch) do_launch ;;
  wait) wait_ready ;;
  one)
    [[ $# -ge 2 ]] || { echo "Usage: $0 one ISL BS" >&2; exit 2; }
    export_env
    wait_ready
    mkdir -p "$WORKDIR/logs"
    run_one "$1" "$2"
    ;;
  sweep) do_sweep ;;
  *)
    echo "Usage: $0 {launch|wait|one ISL BS|sweep}" >&2
    exit 2
    ;;
esac
