#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# One benchmark cell's phase: the client, its drain supervision, then the
# post-processing of the result file the bundle reads. atom_test.sh runs it
# under `python3 -m atom.benchmarks.results run` (atom/benchmarks/results/
# lifecycle.py), which owns the collector, stops what is left of this session
# (on a signal, or a client a failed drain gave up on) and packages the
# bundle; nothing here traps a signal or EXIT. The cell's settings come
# exported from atom_test.sh, the collector's pid and the random client's
# request records from the owner.
set -euo pipefail

if [ "$BENCH_KIND" == "aiperf_agentic" ]; then
  # shellcheck source=aiperf_agentic.sh
  source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/aiperf_agentic.sh"
else
  PROFILE_ARG=""
  if [ "${ENABLE_TORCH_PROFILER:-0}" == "1" ]; then
    PROFILE_ARG="--profile"
    echo "Profiling enabled via --profile flag"
  fi
  # Build the benchmark command as an array so the printed command is exactly
  # what runs (no echo/cmd drift). $PROFILE_ARG and $BENCH_EXTRA_ARGS stay
  # unquoted so they word-split into 0+ args, matching the previous behavior.
  BENCH_CMD=(
    python -m atom.benchmarks.benchmark_serving
    --model="$MODEL_PATH" --backend=vllm --base-url="http://localhost:${ATOM_SERVER_PORT}"
    --dataset-name=random
    --random-input-len="$ISL" --random-output-len="$OSL" --random-range-ratio="$RANDOM_RANGE_RATIO"
    --max-concurrency="$CONC"
    --num-prompts="${NUM_PROMPTS_OVERRIDE:-$(( CONC * 10 ))}"
    --trust-remote-code
    --num-warmups="$(( CONC * 2 ))"
    --request-rate=inf --ignore-eos
    --save-result --percentile-metrics="ttft,tpot,itl,e2el"
    --result-dir=. --result-filename="${RESULT_FILENAME}.json"
    $PROFILE_ARG ${BENCH_EXTRA_ARGS:-}
  )
  echo "Benchmark command:"
  printf '%q ' "${BENCH_CMD[@]}"
  echo
  python3 -m atom.benchmarks.results capture-launch \
    --output "$ATOM_BUNDLE_WORK/client-launch.json" -- "${BENCH_CMD[@]}"
fi

# The benchmark + tee pipeline runs in the background so wait_infer_drain.sh
# can supervise the engine in the foreground. It stays in this session's
# process group, the one the owner stops.
(
  set +e
  if [ "$BENCH_KIND" == "aiperf_agentic" ]; then
    run_aiperf_agentic "http://localhost:${ATOM_SERVER_PORT}" "$CONC" \
      "$AGENTIC_OUT_DIR" "http://localhost:${ATOM_SERVER_PORT}/metrics"
  else
    "${BENCH_CMD[@]}"
  fi 2>&1 | tee "$ATOM_CLIENT_LOG"
  client_rc=$?
  # Scrapes keep the access log busy. Stop them before waiting for a quiet
  # server; otherwise the collector itself prevents drain detection.
  kill -TERM "$ATOM_BUNDLE_COLLECTOR_PID" 2>/dev/null || true
  exit "$client_rc"
) &
CLIENT_PID=$!

echo "========== Supervising benchmark with wait_infer_drain.sh =========="
# Drain budget: BENCH_KIND picks the default -- 120 min for the random sweep,
# and for the agentic replay `agentic_prepare` derives it from the trace
# duration (must stay below the workflow step's `timeout-minutes`).
# Per-model overrides from models.json: ATOM_BENCHMARK_MAX_MINUTES raises the
# budget for long random cases (e.g. 8k/1k high concurrency);
# ATOM_BENCHMARK_STUCK_POLLS widens the stuck window (default 18 x POLL_SEC
# = 3 min) -- see the accuracy block of atom_test.sh for the rationale.
benchmark_stuck_polls=${ATOM_BENCHMARK_STUCK_POLLS:-18}
set +e
bash scripts/wait_infer_drain.sh \
  "${ATOM_SERVER_PORT}" "$BENCH_MAX_MIN" 10 \
  "$ATOM_CLIENT_LOG" "$benchmark_stuck_polls"
DRAIN_RC=$?
set -e
if [ "$DRAIN_RC" -ne 0 ]; then
  # The owner stops the client left in this session.
  echo "wait_infer_drain.sh exit=$DRAIN_RC — the benchmark is stopped with this phase"
  exit "$DRAIN_RC"
fi
wait "$CLIENT_PID"

if [ "$BENCH_KIND" == "aiperf_agentic" ]; then
  # AIPerf's own export carries the metrics; this converts it into the same
  # dashboard shape `benchmark_serving` emits, so the summarizer needs no
  # special case. ISL/OSL below are labels for the random sweep and have no
  # meaning for a trace replay.
  write_aiperf_dashboard_json \
    "${AGENTIC_OUT_DIR}/profile_export_aiperf.json" \
    "${RESULT_FILENAME}.json" "$CONC"
fi

# Inject ISL/OSL into result JSON for summary table
if [ "$BENCH_KIND" != "aiperf_agentic" ] && [ -f "${RESULT_FILENAME}.json" ]; then
  RESULT_PATH="${RESULT_FILENAME}.json" python3 - <<'PY'
import json
import os
import re

result_path = os.environ["RESULT_PATH"]
with open(result_path, encoding="utf-8") as f:
    d = json.load(f)

d["random_input_len"] = int(os.environ["ISL"])
d["random_output_len"] = int(os.environ["OSL"])
d["benchmark_backend"] = "ATOM"

server_args = os.environ.get("SERVER_ARGS", "")
tp_match = re.search(r"(?:^|\s)-tp\s+(\d+)", server_args)
d["tensor_parallel_size"] = int(tp_match.group(1)) if tp_match else 1
dp_match = re.search(r"(?:--data-parallel-size|(?:^|\s)-dp)\s+(\d+)", server_args)
d["data_parallel_size"] = int(dp_match.group(1)) if dp_match else 1
d["enable_dp_attention"] = "--enable-dp-attention" in server_args

with open(result_path, "w", encoding="utf-8") as f:
    json.dump(d, f, indent=2)
PY
fi
