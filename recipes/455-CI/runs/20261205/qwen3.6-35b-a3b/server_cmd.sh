#!/bin/bash
export AITER_LOG_LEVEL=WARNING
export HIP_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=4 AITER_LOG_LEVEL=WARNING HF_HUB_OFFLINE=1 PYTHONFAULTHANDLER=1
export MORI_AMD_SMI_PATH=/opt/rocm/lib/libamd_smi.so.27 MORI_GPU_ARCHS=gfx1250 FLYDSL_GPU_ARCH=gfx1250
export HIP_FORCE_DEV_KERNARG=1 HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0 HSA_ENABLE_SDMA=1 HSA_USE_SVM=1 HSA_XNACK=1
export TRITON_CACHE_AUTOTUNING=1 ATOM_GC_THRESHOLD=20000,50,50 AITER_CUSTOM_AR_MAX_SIZE=0
export ATOM_DISABLE_MORI_EP=1
export ATOM_USE_UNIFIED_ATTN=1 ATOM_GDN_STATE_MIDSTEP=1 ATOM_PA_FLYDSL=1
export ATOM_DP_SESSION_AFFINITY=1 ATOM_DP_LM_HEAD_MODE=default ATOM_DP_DRAFT_ARGMAX=0
export ATOM_DP_PREFILL_BALANCE_SLACK=0.02 ATOM_DP_PREFILL_BALANCE_TOKEN_WEIGHT=53000
export ATOM_PREFILL_DECODE_INTERVAL=8 ATOM_PREFILL_DELAYER_STALL_TICKS=1 ATOM_TOKENIZE_CACHE_MB=0
export ATOM_TOKEN_GRAPH_SIZES=256,512,1024,1536,2048,3072,4096,6144,8192,12288,16384
python3 -u -m atom.entrypoints.openai_server --model /models/Qwen3.6-35B-A3B-MXFP4 --trust-remote-code \
  --host 0.0.0.0 --server-port 8000 -tp 4 --enable-dp-attention \
  --kv_cache_dtype fp8 --block-size 128 --gpu-memory-utilization 0.9 \
  --max-model-len 262144 --max-num-batched-tokens 16384 --attn-prefill-chunk-size 16384 \
  --level 0 --max-num-seqs 20 --cudagraph-capture-sizes "[1,2,3,4,5,6,7,8,12,16,20]" \
  --method mtp --num-speculative-tokens 3 \
  --online_quant_config '{"layer_quant_config":{"mtp.layers.*.mlp.experts":"mxfp4"}}' \
  --disable-uvicorn-access-log
