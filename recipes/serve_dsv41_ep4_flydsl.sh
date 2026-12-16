#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="${AITER_ROOT:-/app/aiter}${PYTHONPATH:+:$PYTHONPATH}"
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0,1,2,3}" OMP_NUM_THREADS=4
export HF_HUB_OFFLINE=1 ATOM_DISABLE_MMAP=true AITER_REUSE_IDENTICAL_COMM_GROUPS=1
export MORI_GPU_ARCHS=gfx1250 FLYDSL_GPU_ARCH=gfx1250 MORI_SHMEM_HEAP_SIZE=16G
export ATOM_MORI_V2=1 ATOM_MOE_GU_ITLV=1 ATOM_DP_LM_HEAD_MODE=allgather
export MEGA_DISPATCH_WIRE=fp4 ATOM_MEGA_COMBINE_WIRE=fp4
export ATOM_MEGA_STAGE1_FUSED=1 ATOM_MEGA_STAGE2_FUSED=1 AITER_MEGA_S1F=1
export AITER_PREFER_FLYDSL_BF16=1
export AITER_FLYDSL_MHC_POST=1
export AITER_V41_FLYDSL_TOPK=1
export ATOM_FLYDSL_DUAL_RMSNORM_MXFP8=1
export ATOM_V41_FLYDSL_CACHED_ROPE=1
export AITER_FLYDSL_INVERSE_ROPE_MXFP8=1
export ATOM_FLYDSL_ROWWISE_FP8=1
export AITER_FLYDSL_STANDARD_RMSNORM=1
export AITER_FLYDSL_SPARSE_MLA=1
export AITER_FLYDSL_MHC_WAVE32=1
export AITER_FLYDSL_PEER_GATHER=1
export AITER_FLYDSL_SILU_MUL=1
export ATOM_DSV41_FLYDSL_UNIT_TABLE=1
profile_args=()
if [[ ${TRACE:-0} == 1 || -n ${ATOM_TORCH_PROFILER_DIR:-} ]]; then
  trace_dir=${TRACE_DIR:-${ATOM_TORCH_PROFILER_DIR:-/app/traces}}
  mkdir -p "$trace_dir"
  profile_args=(--torch-profiler-dir "$trace_dir" --mark-trace)
fi
exec python3 -m atom.entrypoints.openai_server \
  "${profile_args[@]}" \
  --model "${1:-/data/models/DeepSeek-V4.1-Flash}" --trust-remote-code \
  --host 127.0.0.1 --server-port 8000 -tp 4 --enable-expert-parallel --enable-dp-attention \
  --kv_cache_dtype bf16 --index-cache-dtype fp8 --gpu-memory-utilization 0.9 \
  --max-num-batched-tokens 16384 --attn-prefill-chunk-size 16384 \
  --block-size 16 --level 0 --max-num-seqs 512 \
  --cudagraph-capture-sizes '[1,2,4,8,16,32,48,64,96,128,192,256,320,384,448,512]'
