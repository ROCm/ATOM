#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Runs inside this job's restarted container only after normal scoring.
set -euo pipefail
if [[ -d /app/trace && -n "$(ls -A /app/trace)" ]]; then
  echo "Refusing to mix profiler output with a previous run."
  exit 1
fi
export ATOM_PR_SHAPES=true ATOM_R1_TRACE_C32=1 ATOM_MONO_ENABLE=0
export ATOM_PROFILER_WITH_STACK=0 ATOM_PROFILER_PROFILE_MEMORY=0
extra=()
if [[ "$R1_MTP" == true ]]; then
  extra+=(--method mtp --num-speculative-tokens 3)
fi
.github/scripts/atom_test.sh launch "$1" -tp 4 --kv_cache_dtype fp8 \
  --enforce-eager --level 0 "${extra[@]}"
python3 .github/scripts/probe_shapes.py --r1-c32
