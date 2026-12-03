#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  run_benchmark.sh <greedy|sampled> <public-questions.jsonl> <result-prefix> \
    [--num-prompts N] [--max-tokens N] [--request-timeout SECONDS]

Set TARGET_MODEL, DRAFT and IMAGE (or BENCH_IMAGE).
greedy runs target-only and DSpark on separate servers, then compares outputs.
sampled runs DSpark at T=1, top_p=0.95 and requires an armed lossless verifier.
Use a unique result prefix for each input set/run. See benchmark_dspark.sh
--help for the single-server entry point and server knobs.
EOF
}

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then usage; exit 0; fi
if (( $# < 3 )); then usage >&2; exit 2; fi
mode=$1
questions=$2
prefix=$3
shift 3

case "$mode" in
  greedy|sampled) ;;
  *) usage >&2; exit 2 ;;
esac
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Both sides of the greedy comparison use the same local image, even if its
# tag changes while the target-only benchmark runs.
export IMAGE
IMAGE="$(docker image inspect --format '{{.Id}}' "${BENCH_IMAGE:-${IMAGE:?Set IMAGE or BENCH_IMAGE}}")"

benchmark() {
  bash "$script_dir/benchmark_dspark.sh" "$@"
}

if [[ "$mode" == sampled ]]; then
  benchmark dspark-sampled "$questions" "$prefix.dspark-sampled.json" "$@"
  exit
fi

baseline="$prefix.target-greedy.json"
draft="$prefix.dspark-greedy.json"
report="$prefix.greedy-comparison.json"
for path in "$baseline" "$draft" "$report"; do
  if [[ -e "$path" || -L "$path" ]]; then
    echo "result already exists: $path" >&2
    exit 2
  fi
done
benchmark target-greedy "$questions" "$baseline" "$@"
benchmark dspark-greedy "$questions" "$draft" "$@"
# A mismatch is an unsuccessful comparison but its report is useful.
# A malformed comparison (status 2) creates no report.
status=0
comparison="$(python3 "$script_dir/../benchmark/run_client.py" \
  compare-greedy "$baseline" "$draft")" || status=$?
if (( status < 2 )); then
  (set -o noclobber; printf '%s\n' "$comparison" >"$report")
  echo "comparison: $report"
fi
exit "$status"
