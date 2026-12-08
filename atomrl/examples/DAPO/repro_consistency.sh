#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

# Reproduce the train-inference consistency result (docs/train_infer_consistency.md).
#
# Runs one DAPO configuration twice, with the same seed, steps and batch shape:
#   base  ATOMRL_CONSISTENT=0   run_dapo.sh defaults
#   cons  ATOMRL_CONSISTENT=1   trainer logprob == rollout logprob, bit for bit
# then reads both logs, prints the mismatch and speed numbers, and exits non-zero
# unless the consistent arm is exactly 0 on every step.
#
#   bash examples/DAPO/repro_consistency.sh                         # Qwen3-8B BF16, 1 prompt x 8 responses, 20 steps
#   bash examples/DAPO/repro_consistency.sh --model 30b --precision fp8 --shape p8g16 --steps 100
#   bash examples/DAPO/repro_consistency.sh --dry-run               # show the commands, run nothing
#
# It starts the arms through examples/run.sh, so the site file (ATOMRL_SITE or
# examples/site.yaml), the data (bash examples/run.sh prepare 5 9) and the GPUs
# are those of that launcher. All 8 GPUs of the host are used, one arm at a time.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ATOMRL_DIR="$(cd "$HERE/../.." && pwd)"
RUN_SH="${RUN_SH:-$ATOMRL_DIR/examples/run.sh}"
SUMMARIZE="$HERE/tools/summarize_consistency.py"
PYTHON="${PYTHON:-python3}"

MODEL=8b PRECISION=bf16 SHAPE=p1g8 STEPS=20 ARMS="base cons" GPUS=8
OUT_DIR="" DRY_RUN=0 BASE_LOG="" CONS_LOG=""
SHARED_ARGS=() BASE_ARGS=() CONS_ARGS=()

usage() {
  cat <<'EOF'
usage: repro_consistency.sh [options]

  --model 8b|30b            Qwen3-8B (dense) or Qwen3-30B-A3B (MoE)        default 8b
  --precision bf16|fp8      ATOM BF16 rollout + BF16 trainer, or ATOM per-block FP8 rollout + FP8 trainer
                                                                            default bf16
  --shape p1g8|p8g16|p8g32  prompts per step x responses per prompt:
                            p1g8 = 1 x 8, p8g16 = 8 x 16, p8g32 = 8 x 32    default p1g8
  --steps N                 training steps per arm                          default 20
  --arms "base cons"        which arms to run                               default "base cons"
  --base-log FILE           use this log for the baseline instead of running it
  --cons-log FILE           use this log for the consistent arm instead of running it
  --gpus N                  GPUs per node, for the tok/GPU/s figure         default 8
  --out-dir DIR             where the launcher output of each arm goes
                            default atomrl/output/consistency/<timestamp>
  --override K=V            extra config override, both arms (repeatable)
  --env K=V                 extra container env, both arms (repeatable)
  --base-env K=V            extra container env, baseline only (repeatable)
  --cons-env K=V            extra container env, consistent arm only (repeatable)
  --site FILE               site file passed to examples/run.sh
  --dry-run                 print the launcher commands and stop

Exit status: 0 consistent arm is exactly 0 on every step; 1 it is not;
2 usage error; 3 an arm failed to run.
EOF
}

die() { echo "error: $*" >&2; exit 2; }

while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODEL="${2:?}"; shift 2 ;;
    --precision) PRECISION="${2:?}"; shift 2 ;;
    --shape) SHAPE="${2:?}"; shift 2 ;;
    --steps) STEPS="${2:?}"; shift 2 ;;
    --arms) ARMS="${2:?}"; shift 2 ;;
    --base-log) BASE_LOG="${2:?}"; shift 2 ;;
    --cons-log) CONS_LOG="${2:?}"; shift 2 ;;
    --gpus) GPUS="${2:?}"; shift 2 ;;
    --out-dir) OUT_DIR="${2:?}"; shift 2 ;;
    --override) SHARED_ARGS+=(--override "${2:?}"); shift 2 ;;
    --env) SHARED_ARGS+=(--env "${2:?}"); shift 2 ;;
    --base-env) BASE_ARGS+=(--env "${2:?}"); shift 2 ;;
    --cons-env) CONS_ARGS+=(--env "${2:?}"); shift 2 ;;
    --site) SHARED_ARGS+=(--site "${2:?}"); shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; die "unknown option: $1" ;;
  esac
done

case "$STEPS" in ''|*[!0-9]*|0) die "--steps must be a positive integer" ;; esac
case "$GPUS" in ''|*[!0-9]*|0) die "--gpus must be a positive integer" ;; esac

# The example that carries the model, config and env; --precision fp8 on 30B reuses
# the BF16 30B example and switches it to FP8 below.
ARGS=()
case "$MODEL:$PRECISION" in
  8b:bf16)  EXAMPLE=5 ;;
  8b:fp8)   EXAMPLE=4 ;;
  30b:bf16) EXAMPLE=9 ;;
  30b:fp8)  EXAMPLE=9
            ARGS+=(--env MODE=atomfp8 --env TRAIN_FP8=1
                   --override policy.generation.vllm_cfg.quantization=fp8_per_block
                   --override quantization.rollout.precision=fp8) ;;
  *) die "--model 8b|30b and --precision bf16|fp8, got $MODEL / $PRECISION" ;;
esac

case "$SHAPE" in
  p1g8)  SEQS=8   SHAPE_OVR=(policy.gen_batch_size=1 policy.train_global_batch_size=8   algorithm.dapo.num_generations=8) ;;
  p8g16) SEQS=128 SHAPE_OVR=(policy.gen_batch_size=8 policy.train_global_batch_size=128 algorithm.dapo.num_generations=16) ;;
  p8g32) SEQS=256 SHAPE_OVR=(policy.gen_batch_size=8 policy.train_global_batch_size=256 algorithm.dapo.num_generations=32) ;;
  *) die "--shape must be p1g8, p8g16 or p8g32, got $SHAPE" ;;
esac

# Same seed and sampling in both arms; no dynamic sampling, group filtering or rollout IS,
# so the two arms differ only in ATOMRL_CONSISTENT. The 8B runs use 7168 response tokens
# (8192 total); the 30B runs use the 4096 / 6144 of their example config.
COMMON_OVR=(
  algorithm.dapo.dynamic_sampling=false algorithm.dapo.filter_groups.enable=false
  quantization.rollout_correction.rollout_is=null
  seed=1234 reward.shuffle_seed=1234
)
if [ "$MODEL" = 8b ]; then
  COMMON_OVR+=(
    policy.max_response_length=7168 algorithm.dapo.max_resp_len=7168
    policy.max_total_sequence_length=8192 policy.max_token_len_per_gpu=4096
    policy.generation.vllm_cfg.max_model_len=8192 policy.generation.atom_cfg.max_model_len=8192
    policy.generation.atom_cfg.engine_kwargs.max_model_len=8192
    policy.generation.vllm_cfg.max_num_batched_tokens=16384
    policy.generation.atom_cfg.engine_kwargs.max_num_batched_tokens=16384
    policy.generation.vllm_cfg.gpu_memory_utilization=0.38
    policy.generation.atom_cfg.gpu_memory_utilization=0.38
  )
else
  COMMON_OVR+=(algorithm.dapo.kl_coeff=0)
fi
for kv in "${COMMON_OVR[@]}" "${SHAPE_OVR[@]}"; do ARGS+=(--override "$kv"); done

[ -n "$OUT_DIR" ] || OUT_DIR="$ATOMRL_DIR/output/consistency/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT_DIR"

# run_arm NAME CONSISTENT_VALUE EXTRA_ARGS... -> sets <NAME>_LOG to the training log
run_arm() {
  local name="$1" flag="$2"; shift 2
  local out="$OUT_DIR/$name.launcher.out" log rc
  echo ">>> $name: ATOMRL_CONSISTENT=$flag, Qwen3-${MODEL^^} $PRECISION, $SHAPE, $STEPS steps"
  local cmd=(bash "$RUN_SH" run "$EXAMPLE" --steps "$STEPS" "${ARGS[@]}" ${SHARED_ARGS[@]+"${SHARED_ARGS[@]}"}
             --env "ATOMRL_CONSISTENT=$flag" ${@+"$@"} --no-check)
  if [ "$DRY_RUN" = 1 ]; then
    printf '    %q' "${cmd[@]}" "--dry-run"; echo
    "${cmd[@]}" --dry-run
    return 0
  fi
  "${cmd[@]}" 2>&1 | tee "$out"
  rc=${PIPESTATUS[0]}
  log="$(grep -m1 -E '^ *log: ' "$out" | awk '{print $2}')"
  echo ">>> $name: launcher exit $rc, log $log"
  if [ "$rc" != 0 ] || [ -z "$log" ] || [ ! -f "$log" ]; then
    echo "error: arm '$name' failed to run (see $out)" >&2
    exit 3
  fi
  printf -v "${name^^}_LOG" '%s' "$log"
}

for arm in $ARMS; do
  case "$arm" in
    base) [ -n "$BASE_LOG" ] || run_arm base 0 ${BASE_ARGS[@]+"${BASE_ARGS[@]}"} ;;
    cons) [ -n "$CONS_LOG" ] || run_arm cons 1 ${CONS_ARGS[@]+"${CONS_ARGS[@]}"} ;;
    *) die "--arms takes base and/or cons, got '$arm'" ;;
  esac
done
[ "$DRY_RUN" = 1 ] && exit 0

[ -n "$CONS_LOG" ] || die "no consistent-arm log: run the cons arm or pass --cons-log"
SUMMARY_ARGS=(--cons "$CONS_LOG" --seqs "$SEQS" --gpus "$GPUS" --steps "$STEPS")
[ -n "$BASE_LOG" ] && SUMMARY_ARGS+=(--base "$BASE_LOG")
echo
echo "=== Qwen3-${MODEL^^} $PRECISION, $SHAPE ($SEQS sequences/step), $STEPS steps ==="
"$PYTHON" "$SUMMARIZE" "${SUMMARY_ARGS[@]}" | tee "$OUT_DIR/summary.txt"
exit "${PIPESTATUS[0]}"
