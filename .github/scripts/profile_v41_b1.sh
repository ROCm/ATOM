#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Invoked inside the restarted CI container only after normal scoring.
set -euo pipefail

export ATOM_PR_SHAPES=true
export ATOM_PROFILER_WITH_STACK=0 ATOM_PROFILER_PROFILE_MEMORY=0
export ATOM_MONO_ENABLE=0 ATOM_DSV41_MONO_HI=0 ATOM_DSV41_MONO_INDEXER=0
export ATOM_DSV41_PROFILE_SPLIT=1
export ATOM_DSV41_MHC_BACKEND=triton ATOM_DSV41_FUSE_WEIGHTS_PROJ=0
export ATOM_DSV41_SIDE_STREAMS=0 ATOM_ENGRAM_FUSED_GATE=0
export ATOM_DSPARK_FUSED_MARKOV_SAMPLE=0 ATOM_DSPARK_MARKOV_PERSISTENT=0
export ATOM_FUSE_SHARED_EXPERT=0

# --enforce-eager disables graph replay. Level 0 also turns off the
# target and draft torch.compile wrappers.
echo "V4.1 B1 split profiling: TP4, DSpark 5, FP8 KV, FP4 index, level 0, eager, Mono off"
exec .github/scripts/atom_test.sh launch "$1" \
  --kv_cache_dtype fp8 --index_cache_dtype fp4 -tp 4 \
  --method dspark --num-speculative-tokens 5 --enforce-eager --level 0
