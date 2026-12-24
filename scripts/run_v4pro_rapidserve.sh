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

# Speculative decoding, overridable so a run can drop it entirely:
#   SPEC_ARGS="" bash scripts/run_v4pro_rapidserve.sh
# which serves q=1 decodes with no drafter at all -- the A/B that says
# whether a fault needs the draft path.
SPEC_ARGS="${SPEC_ARGS---method dspark --num-speculative-tokens 6}"

# Intra-GPU prefill/decode disaggregation, on by default -- it is what this
# script is for. RAPIDSERVE=0 drops the flag and serves the SAME model and the
# same everything else the ordinary way: one engine per GPU, prefill and decode
# interleaved on it rather than split across a paired pair of processes.
#
#   RAPIDSERVE=0 bash scripts/run_v4pro_rapidserve.sh
#
# That is the baseline a rapidserve measurement is read against, and it is also
# the baseline for ATOM_DP_RAGGED_DECODE: ragged decode only ever engages on
# the rapidserve DECODE half (`RapidServeModelRunner._ragged_decode_allowed`),
# so RAPIDSERVE=0 turns both off at once, whatever the env says.
RAPIDSERVE="${RAPIDSERVE:-1}"
if [ "$RAPIDSERVE" = "1" ]; then
    RAPIDSERVE_ARG="--enable-rapidserve"
else
    RAPIDSERVE_ARG=""
    echo "RAPIDSERVE=0: serving WITHOUT intra-GPU disaggregation (baseline)."
fi

# Ragged decode: each DP rank sizes its decode step on its OWN batch rather
# than the group's maximum, and still replays a CUDA graph on it.
#
#   RAGGED=1 bash scripts/run_v4pro_rapidserve.sh      # on
#   bash scripts/run_v4pro_rapidserve.sh               # off (ATOM's default)
#
# One switch for both halves, because the second is not really optional: the
# EAGER form of ragged measured 28044 tok/s against 46206 for unified+graphs,
# a 39% loss that eats the padding saving several times over. Set
# ATOM_DP_RAGGED_DECODE_GRAPHS explicitly to take them apart anyway -- it wins
# over RAGGED, which is what an eager-vs-replay A/B needs:
#
#   RAGGED=1 ATOM_DP_RAGGED_DECODE_GRAPHS=0 bash scripts/run_v4pro_rapidserve.sh
#
# Only the rapidserve DECODE half ever engages it
# (`RapidServeModelRunner._ragged_decode_allowed`, which also proves the MoE
# transport is MoRI), so RAPIDSERVE=0 above turns it off whatever is set here.
# Confirm it is live in the log rather than assuming: every decode rank prints
# "ATOM_DP_RAGGED_DECODE active" once, and `[sched]` CANNOT tell you -- that
# line carries each rank's SCHEDULED count, which is ragged either way.
RAGGED="${RAGGED:-${ATOM_DP_RAGGED_DECODE:-0}}"
export ATOM_DP_RAGGED_DECODE="$RAGGED"
export ATOM_DP_RAGGED_DECODE_GRAPHS="${ATOM_DP_RAGGED_DECODE_GRAPHS:-$RAGGED}"
if [ "$RAGGED" = "1" ]; then
    echo "RAGGED=1: per-rank decode batches, graph replay=${ATOM_DP_RAGGED_DECODE_GRAPHS}."
fi

# Let the DECODE half sample the first generated token instead of prefill.
#
#   DECODE_T0=1 bash scripts/run_v4pro_rapidserve.sh
#
# Prefill then writes KV and replies, shedding its LM head, its sampler, its
# one synchronous host copy and its drafter -- four of the seven phases the
# prefill timer reports. Decode samples T0 from the last prompt position on
# its first decode step for each request.
#
# Costs one UNSPECULATED step per request (that first step verifies EOS
# placeholders and emits a single token) and moves T0 one decode step later,
# so TTFT pays for what prefill saves. Measure both.
#
# CHANGES WHICH TOKEN A REQUEST EMITS FIRST, so check accuracy before
# throughput -- a silent off-by-one here reads as a plausible answer, not as
# a crash.
DECODE_T0="${DECODE_T0:-${ATOM_RS_DECODE_SAMPLES_T0:-0}}"
export ATOM_RS_DECODE_SAMPLES_T0="$DECODE_T0"
if [ "$DECODE_T0" = "1" ]; then
    echo "DECODE_T0=1: prefill writes KV only; decode samples T0 (one unspeculated first step)."
fi

# Straggler decode cap: on the rank holding the most prefill tokens in flight
# on its paired engine, cap the decode batch to this many SEQUENCES. A depth,
# not a flag -- 1 is the shape it was built for, 0 is off.
#
#   STRAGGLER_CAP=1 RAGGED=1 bash scripts/run_v4pro_rapidserve.sh
#
# Two gates stand in front of it, each its own knob:
#
#   STRAGGLER_MARGIN=1.5     the leader must hold this MULTIPLE of the
#                            runner-up, not merely more than it. A multiple
#                            rather than a token gap, so it does not need
#                            retuning when max_num_batched_tokens changes.
#                            1.0 disables the gate and caps whoever is ahead
#                            by a single token -- which is what measured
#                            neutral-to-negative, so treat 1.0 as "off".
#   STRAGGLER_MIN_RANKS=3    this many ranks must really be prefilling before
#                            the cap applies at all. A rank the decode half
#                            dispatched nothing for contributes 0 and its
#                            prefill engine runs a DUMMY, so dummies count for
#                            none. With only a couple truly prefilling the
#                            step is set by those and shrinking one rank's
#                            decode just decodes less.
#
#   STRAGGLER_CAP=1 STRAGGLER_MARGIN=1.2 STRAGGLER_MIN_RANKS=4 RAGGED=1 \
#     bash scripts/run_v4pro_rapidserve.sh
#
# On THIS deployment it declines everywhere and that is correct, not broken:
# rapidserve locksteps prefill, so all eight ranks chunk at the same ceiling --
# measured (16202, 16306, 16221, 16382, 16208, 16171, 16256, 16255), a 1.3%
# spread -- and 2501 considered ticks produced 0 caps, 64% refused on the
# margin and 36% on too few active ranks. It is there for a workload that does
# produce an outlier. The log says which gate declined, periodically, so a
# silent run can be told apart from a broken one.
STRAGGLER_CAP="${STRAGGLER_CAP:-${ATOM_RS_PREFILL_STRAGGLER_DECODE_CAP:-0}}"
export ATOM_RS_PREFILL_STRAGGLER_DECODE_CAP="$STRAGGLER_CAP"
# Exported whether or not the cap is on -- they are read only when it is, and
# pinning them here keeps the three numbers that define the policy visible in
# one place instead of two of them defaulting invisibly inside envs.py.
STRAGGLER_MARGIN="${STRAGGLER_MARGIN:-${ATOM_RS_PREFILL_STRAGGLER_MARGIN:-1.5}}"
export ATOM_RS_PREFILL_STRAGGLER_MARGIN="$STRAGGLER_MARGIN"
STRAGGLER_MIN_RANKS="${STRAGGLER_MIN_RANKS:-${ATOM_RS_PREFILL_STRAGGLER_MIN_RANKS:-3}}"
export ATOM_RS_PREFILL_STRAGGLER_MIN_RANKS="$STRAGGLER_MIN_RANKS"
if [ "$STRAGGLER_CAP" != "0" ]; then
    echo "STRAGGLER_CAP=${STRAGGLER_CAP}: busiest-prefill rank decodes at most" \
         "${STRAGGLER_CAP} seq(s), when it holds >= ${STRAGGLER_MARGIN}x the" \
         "runner-up and >= ${STRAGGLER_MIN_RANKS} ranks are really prefilling."
    if [ "$RAGGED" != "1" ]; then
        # Not enforceable in the engine -- the scheduler sees the env but not
        # the runner's MoRI verdict, in another process -- so it is checked
        # where both are known. Without ragged the capped rank pads back up to
        # the group maximum and runs the group's rows anyway: identical work,
        # fewer tokens decoded, a strict loss.
        echo "WARNING: STRAGGLER_CAP needs RAGGED=1 to save anything; without" >&2
        echo "         it the capped rank pads back to the group maximum and" >&2
        echo "         simply decodes less for the same work." >&2
    fi
fi

# The model directory, as requested. Must be exported before the server starts:
# transformers resolves the snapshot at import time of the tokenizer.
export HF_HOME="${HF_HOME:-/workspace/hf_cache}"

# --- Environment -----------------------------------------------------------
# The run's own knobs, verbatim from the command this script encodes.
export ATOM_DP_SESSION_AFFINITY=1     # sticky session -> one DP rank, for prefix reuse
export ATOM_DP_LB_REQ_EQUIV=512       # token-equivalent decode pressure per in-flight req
export ATOM_ENABLE_PREFILL_DELAYER=1  # coalesce waiting prefills (on by default under DPA)
# EP all-to-all transport. MoRI is ON (the default): the hang that forced
# ATOM_DISABLE_MORI_ALL2ALL=1 here is fixed in ATOM, not worked around.
#
# What it was: mori's IntraNode dispatch/combine spin on a grid-wide barrier
# that completes only once EVERY block is co-resident, so
# `MoriPrepareAndFinalize._get_dispatch_config` caps block_num at the device's
# CU count -- a cap written assuming the grid owns the whole GPU. Rapidserve
# puts TWO EP groups on every GPU (the pair's prefill rank and its decode
# rank), which together asked for up to 128+256 blocks at ~1 block/CU on a
# 256-CU MI355X. The surplus is never scheduled, the barrier never completes,
# and ranks park forever in EpDispatchIntraNodeKernel / EpCombineIntraNodeKernel.
# It needs BOTH halves in MoRI at once, which is why a single request or an
# output_len=1 probe always passed and why it looked like a load/size threshold.
#
# The fix: ATOM_MORI_DEVICE_GROUPS (envs.py) divides that block count;
# RapidServeModelRunner.__init__ sets it to 2, giving prefill 64 and decode
# 64/128 where one group would take 128 and 128/256, so a GPU's two grids sum
# to 192 of its 256 CUs instead of 384. Off rapidserve the default of 1 leaves
# the geometry byte-identical (128/128/256).
#
# Measured on 8xMI355X, DeepSeek-V4-Pro, 8192/1024 c=128, budget 16384,
# 1280 prompts, after the fix. ALWAYS DISCARD THE FIRST RUN AFTER A RESTART:
# it is systematically fast on both transports (cold KV / prefix cache), and
# comparing a cold run against a warm one is what made an earlier reading of
# these two look like parity. Repeats after that are stable to ~0.02% (MoRI)
# and ~2.4% (fallback).
#
#                                  cold     warm    warm    steady
#   MoRI off (DP all_gather)  ->  46731   42707   43724   ~43200
#   MoRI on,  blocks 64/64/128 ->  47089   38741   38754   ~38750
#   MoRI on,  blocks  128 each ->  44504   37153   37161   ~37160
#   MoRI on,  64/64/128, RAGGED   46343   38430   39161   ~38800
#     decode + graphs (ATOM_DP_RAGGED_DECODE[_GRAPHS]=1)
#
# Ragged is PARITY here, not a win: at concurrency 128 over 8 DP ranks every
# rank holds ~16 sequences, so there is little per-rank skew to recover.
#
# A SKEWED config was then measured directly -- the same workload at
# concurrency 32, where the ranks really do split 1/2/3/4/5 sequences per
# step (counted off `[sched]`: 570/593/526/2180/131 steps). Three runs each
# arm, same server config, ragged flags the only difference, and TPOT rather
# than total throughput because at ISL 8192 / OSL 1024 roughly 89% of "total
# tokens" are PREFILL and a decode-only change barely moves that number:
#
#                mean TPOT   median TPOT        range (median)
#   unified        6.73 ms      6.49 ms         6.27 - 6.81
#   ragged         6.58 ms      6.26 ms         5.86 - 6.49
#
# ~3.5% better median TPOT, and NOT a result to lean on: the ranges overlap
# almost completely and n=3. Read it as "no regression, slight trend", not as
# a win. The reason the skew does not pay here is absolute size, not ratio --
# a rank at 1 beside peers at 5 pads 4 rows, and a decode step that small is
# launch-bound rather than FLOP-bound, so the padded rows are nearly free.
#
# AGENTX (`/app/InferenceX/agentx-c128.sh --fast`, c=128, 1200s window) is the
# workload with the skew that matters, and it was run against ragged + graphs:
# 2976 requests, 0.00% error rate, no GPU fault. 1664.6 output tok/s,
# 195705 input tok/s, 1.95 req/s, ITL 43.91 ms avg / 43.05 p50, TTFT 12803 ms
# avg / 9159 p50, prefix cache hit 95.5%, ISL avg 100615 / OSL avg 856.
#
# Its per-rank decode batches, counted off `[sched]` over 12000 steps INSIDE
# the measured window (not warmup, whose batches are far smaller):
#
#   seqs  1   2   3   4   5   6   7   8   9  10  11  12  13   14   15   16
#   step 73  67  97  86  53  32  29  54 141 332 523 575 1095 1338 1452 1493
#   seqs 17  18  19  20  21  22  23  24  25  26  27  28
#   step 1431 1129 709 631 338 130 123  46   2   4  12   5
#
# Spread 1..28, massed at 13..18 -- and that straddles the LADDER's sparse
# region. At `capture_sizes` [1..16, 32, 48, 64, 128] a group max anywhere in
# 17..28 rounds EVERY rank to 32 under unified, the ranks holding 1..9
# included. That is the regime this feature was built for, and it is a
# different one from the c=32 test above.
#
# Three arms were then run, one `--fast` profile each, same client config,
# server restarted between them. 0.00% error rate and no GPU fault in all
# three:
#
#                              baseline   rapidserve   rapidserve
#                            (no rs, no    ragged OFF   ragged ON
#                               ragged)
#   output tok/s                2175.8       1601.9       1664.6
#   requests/s                    2.35         1.90         1.95
#   requests                      3588         2902         2976
#   ITL avg (ms)                 34.78        43.85        43.91
#   TTFT avg (ms)                 8576        13384        12803
#   tok/s/user                   36.14        25.88        25.76
#
#   rapidserve vs baseline:   out tok/s -26.4%, req/s -19.1%, ITL +26.1%,
#                             TTFT +56.1%
#   ragged vs unified (rs):   out tok/s  +3.9%, req/s  +2.5%, ITL  +0.1%,
#                             TTFT  -4.3%
#
# Read it this way. RAGGED DECODE IS A SMALL POSITIVE, not the problem: a few
# percent of throughput and a better TTFT, consistent in SIGN across every
# metric, but n=1 an arm in a mode its own help calls "not a publishable
# point", and the 1280-prompt runs above spread 1.9% run to run. Close to the
# noise floor; do not quote +3.9% as established.
#
# What the three arms actually establish is that the whole agentx deficit is
# RAPIDSERVE's, -26% against plain serving, and that it has nothing to do with
# ragged decode -- it shows up just as strongly with the flags off, and in
# warmup too (900s rapidserve vs 542s baseline). It is consistent with the
# ~11% MoRI-vs-fallback gap measured on 8192/1024 further up. That is the
# number worth chasing on this deployment.
#
# Both ragged flags stay off by default: a few percent inside a configuration
# that is itself 26% down is not a case for changing a default.
#
# A fourth arm swept the EP grid itself: rapidserve + ragged with
# ATOM_MORI_EP_BLOCK_NUM=16 (a.k.a. MORI_EP_BLOCK_NUM), forcing 16 blocks on
# every dispatch/combine in place of the 64 prefill / 128 decode this script
# otherwise picks. 2944 requests, 0.00% errors, no fault. Against the same
# config at 64/128:
#
#   out tok/s 1638.0 (-1.6%)   req/s 1.92 (-1.1%)   ITL 40.11 ms (-8.6%)
#   TTFT 15182 ms (+18.6%)     tok/s/user 27.19 (+5.6%)
#
# A TRADE, not a win, and the shape is consistent: a narrower all-to-all grid
# leaves CUs for concurrent work, which helps the latency-bound decode half
# (best ITL and best tok/s/user of any rapidserve arm here) and hurts the
# bandwidth-bound prefill half. Warmup showed it first -- 1020s against ~900s
# for the 64/128 arms. The -1.6% on aggregate throughput is inside the 1.9%
# run-to-run spread; the -8.6% ITL probably is not.
#
# Trust the TTFT column least. Under agentx it includes queueing behind a
# saturated server, so a slower arm inflates TTFT partly BECAUSE it is slower,
# not only because its prefill got worse. ITL and tok/s/user are the clean
# decode signals.
#
# Every agentx number on this page is one `--fast` run an arm. Treat the
# small deltas as directional and the 24-27% rapidserve deficit as the finding.
#
# Note the spread: ragged's two warm runs differ by 1.9%, against ~0.02% for
# unified MoRI. Per-rank shapes mean the bucket a rank replays now depends on
# how the load balancer happened to split the requests, so run-to-run
# variance is structural here, not noise in the measurement.
#
# All 1280/1280, accept 6.16-6.20, no watchdog in any of the nine runs.
# Two conclusions:
#  1. The DP fallback is the fastest option on this config -- ~11% over the
#     best MoRI geometry. The fix makes MoRI usable under rapidserve; it is
#     NOT a throughput win. Set ATOM_DISABLE_MORI_ALL2ALL=1 if throughput is
#     what you want here.
#  2. Among MoRI geometries, LESS is more, and 64/64/128 is what ships:
#     it beat 128-everywhere by ~4.3% (38741/38754 against 37153/37161, warm
#     runs both). 128 each makes a GPU's two groups sum to exactly its 256
#     CUs, leaving the all-to-all nothing to overlap with; 64/64/128 sums to
#     192 and leaves headroom.
export ATOM_DISABLE_MORI_ALL2ALL="${ATOM_DISABLE_MORI_ALL2ALL:-0}"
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

# The run's own configuration, INTO THE LOG. The toggles above echo to the
# launcher's stdout, which is before this redirect and is usually /dev/null --
# so the lines that exist to record how a run was configured never reached the
# artifact anyone reads afterwards. Found the hard way: proving DECODE_T0 was
# actually on meant reading /proc/<pid>/environ, because the log said nothing.
#
# Restated here rather than moved, because the echoes above are also useful on
# a foreground launch, where they appear immediately instead of inside a file.
echo "run config: RAPIDSERVE=${RAPIDSERVE} RAGGED=${RAGGED}" \
     "GRAPHS=${ATOM_DP_RAGGED_DECODE_GRAPHS} DECODE_T0=${DECODE_T0}" \
     "STRAGGLER_CAP=${STRAGGLER_CAP} MARGIN=${STRAGGLER_MARGIN}" \
     "MIN_RANKS=${STRAGGLER_MIN_RANKS}" \
     "NO_DECODE_DURING_PREFILL=${ATOM_RS_NO_DECODE_DURING_PREFILL:-0}" \
     "SPEC_ARGS='${SPEC_ARGS}'"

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
    ${SPEC_ARGS} \
    --max-num-seqs 128 \
    --kv-cache-dtype fp8 \
    --enable-expert-parallel \
    --enable-dp-attention \
    --dp-load-balance least_tokens \
    --cudagraph-capture-sizes '[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,32,48,64,128]' \
    --server-port="$PORT" \
    ${RAPIDSERVE_ARG} \
    "$@"
