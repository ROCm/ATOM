#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# DeepSeek-V4.1-Flash routed-expert LoRA DAPO with bitwise train-rollout parity (KL=0), one node of 8 MI355X.
#
#   DATA_ROOT=... RL_ROOT=... bash examples/DSv41RL/kl0/run_kl0.sh
#
# Runs inside the AtomRL image like ../run_dsv41.sh, which it calls. Before the run it builds the two native
# libraries (runtime/native/build_native.sh, once) and runs the startup self-check (selfcheck/selfcheck.sh,
# ~16 s, GPUs must be idle). Variables (defaults in brackets):
#   MODEL_PATH   the released DeepSeek-V4.1-Flash checkpoint (FP8/FP4, not the BF16-expert conversion)
#                [$DATA_ROOT/models/DeepSeek-V4.1-Flash]
#   TRAIN_FILE / VAL_FILE   from ../prepare_data.py [dapo17k_train.parquet / dapo17k_heldout128.parquet]
#   RUN_DIR      where the log, the parity trace and the self-check go [$DATA_ROOT/kl0/<date>]
#   STEPS        [4]; LONG=1 adds validation at step 0 and every VAL_EVERY [10] steps, and with CKPT [1] resumable
#                checkpoints every 10 steps (100-step runs: LONG=1 STEPS=100; 25-step runs: LONG=1 STEPS=25
#                VAL_EVERY=25 CKPT=0)
#   STANDARD     1 = the standard configuration on the same code, for the comparisons: the original config
#                (../configs/dapo_dsv41_flash_lora_routed_1node.yaml), none of the KL=0 switches, no native build or
#                self-check; the trace is still written so repro/ can measure the mismatch [0]
#   KL_TRACE     per-rank log-prob trace for the parity check [$RUN_DIR/trace]. Always on for KL=0: every validated run
#                had it, and the trainer releases the per-step cache of frozen experts at the trace's step end
#   NO_TRACE     1 = no trace; only with STANDARD=1, for the collapse-study arms whose PPO ratio is pinned to 1
#                (algorithm.old_log_prob_from_update / force_on_policy_ratio), which the trace refuses [0]
#   EVID         1 = also load repro/evid (module / parameter-checksum records the 25- and 100-step judges read) [0]
# Writes $RUN_DIR/train.log, trace/, selfcheck/, evid/ (EVID=1) and exit (`exit=<rc>`); repro/ audits that directory.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EX="$(dirname "$HERE")"
RT="$HERE/runtime"
: "${DATA_ROOT:?}"
export MODEL_PATH="${MODEL_PATH:-$DATA_ROOT/models/DeepSeek-V4.1-Flash}"
export TRAIN_FILE="${TRAIN_FILE:-$DATA_ROOT/data/dsv41rl/dapo17k_train.parquet}"
export VAL_FILE="${VAL_FILE-$DATA_ROOT/data/dsv41rl/dapo17k_heldout128.parquet}"
RUN_DIR="${RUN_DIR:-$DATA_ROOT/kl0/$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$RUN_DIR"
export STEPS="${STEPS:-4}"
export LOG="${LOG:-$RUN_DIR/train.log}"
export ATOM_AITER_FLYDSL_MOE_KERNELS="$EX/aiter_patch/moe_kernels.py"
if [ "${STANDARD:-0}" = 1 ]; then
  export CONFIG="${CONFIG:-$EX/configs/dapo_dsv41_flash_lora_routed_1node.yaml}"
else
  export CONFIG="${CONFIG:-$HERE/configs/dapo_dsv41_flash_lora_routed_1node_kl0.yaml}"

  # 1. native libraries
  [ -f "$RT/build/slot34c_v2_ext.so" ] && [ -f "$RT/native/libmhc_k12.so" ] || bash "$RT/native/build_native.sh"
  export KL_SLOT34C_SO="$RT/build/slot34c_v2_ext.so" K12_LIB="$RT/native/libmhc_k12.so"

  # 2. startup self-check (refuse to start without it)
  bash "$HERE/selfcheck/selfcheck.sh" "$RUN_DIR/selfcheck"
  export KL_X74_FP="$RUN_DIR/selfcheck/selfcheck-fp.json"

  # 3. the KL=0 switches (README.md lists what each one does)
  export AITER_CUSTOM_AR_MAX_SIZE=100663296          # 80 MiB prefill all-reduce keeps the same algorithm
  export KL_EXACT=1 KL_MHC_SPLIT=8 KL_CSA_SPLITS=1 KL_WOA_ROWS=128 KL_L0_MODEL="$MODEL_PATH"
  export KL_CSA_PF=1 KL_MHC_K12=1                       # faster byte-equal decode kernels
  export KL_C1=1 KL_C1_PRIO=0 KL_C1_DEFER=1 KL_C36=c3,c4,c5
  export KL_SLOT34_STREAMS=8 KL_SLOT34C_WARM=1 KL_SLOT34C_SERIAL=0 KL_SLOT34C_HOSTSERIAL=0
fi
if [ "${NO_TRACE:-0}" = 1 ]; then
  [ "${STANDARD:-0}" = 1 ] || { echo "NO_TRACE=1 needs STANDARD=1" >&2; exit 2; }
  unset KL_TRACE
else
  export KL_TRACE="${KL_TRACE:-$RUN_DIR/trace}"
  mkdir -p "$KL_TRACE"
fi
export PYTHONPATH="$RT${PYTHONPATH:+:$PYTHONPATH}"
if [ "${EVID:-0}" = 1 ] && [ "${STANDARD:-0}" != 1 ]; then
  export KL_C37_EVID="$RUN_DIR/evid" KL_C37_LOG="$RUN_DIR/evid"
  mkdir -p "$KL_C37_EVID"
  export PYTHONPATH="$HERE/repro/evid:$PYTHONPATH"
fi

over="policy.train_global_batch_size=1024 policy.gen_batch_size=128 policy.training.megatron_cfg.enable_dynamic_batch=true"
if [ "${LONG:-0}" = 1 ]; then
  over+=" val_before_train=true val_steps=${VAL_EVERY:-10} val_batch_size=0 eval.num_samples=0 eval.num_generations=8"
  over+=" eval.temperature=1.0 eval.top_p=1.0"
  if [ "${CKPT:-1}" = 1 ]; then
    over+=" checkpointing.checkpoint_dir=$RUN_DIR/ckpt checkpointing.save_steps=10"
    over+=" checkpointing.save_total_limit=2 checkpointing.resume=true"
  fi
fi
export EXTRA_OVERRIDE="$over${EXTRA_OVERRIDE:+ $EXTRA_OVERRIDE}"
rc=0
bash "$EX/run_dsv41.sh" || rc=$?
echo "exit=$rc" > "$RUN_DIR/exit"
exit "$rc"
