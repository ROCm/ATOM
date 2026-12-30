#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# An isolated second launch. No graph or compile wrapper in the shape trace.
set -euo pipefail
if [[ -d /app/trace && -n "$(ls -A /app/trace)" ]]; then
  echo "Refusing to mix profiler output with stale files."
  exit 1
fi
export ATOM_PR_SHAPES=true ATOM_V4P_TRACE_C256=1 ATOM_MONO_ENABLE=0
export ATOM_PROFILER_WITH_STACK=0 ATOM_PROFILER_PROFILE_MEMORY=0
export AITER_BF16_FP8_MOE_BOUND=0 ATOM_MOE_GU_ITLV=1
extra=()
case "$2" in
  tp8) ;;
  dpa) extra+=(--enable-dp-attention) ;;
  dspark)
    extra+=(--enable-dp-attention --method dspark --num-speculative-tokens 7
      --dspark-config '{"confidence_schedule":true,"ragged":true,"ragged_graph_sizes":"8"}')
    ;;
  *) echo "Unknown V4-Pro trace variant" >&2; exit 2 ;;
esac
.github/scripts/atom_test.sh launch "$1" -tp 8 --kv_cache_dtype fp8 \
  --index_cache_dtype fp4 --no-enable_prefix_caching --enforce-eager --level 0 "${extra[@]}"
python3 .github/scripts/probe_shapes.py --v4p-c256 "$2"
