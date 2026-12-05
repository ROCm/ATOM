# MiniMax-M3.1-Flash DFlash2

This recipe compares target-only decoding, the checkpoint's DSpark7 baseline,
and the public DFlash2-7 draft on the same native ATOM target configuration.
DFlash2 is text-only. The initial validated topology is TP4 on gfx950 with PP1,
PCP1, DCP1, expert parallelism off, mixed prefill/decode off, and MiniMax Mono
disabled.

No ATOM result has been measured yet. Do not use the acceptance procedure below
as a source of expected result numbers; it defines how to produce them.

## Checkpoints and environment

```bash
export TARGET_MODEL="MiniMaxAI/MiniMax-M3.1-Flash"
export TARGET_DIR="/models/MiniMax-M3.1-Flash"
export DSPARK_MODEL="${TARGET_DIR}/dspark"
export DFLASH_MODEL="incoai/MiniMax-M3.1-Flash-DFlash2"
export ATOM_MONO_ENABLE=0
export AITER_LOG_LEVEL=WARNING
export ATOM_FORCE_ATTN_TRITON=1
export AITER_QUICK_REDUCE_QUANTIZATION=INT4
export ATOM_FUSE_MXFP8_SHARED_INTO_MXFP4=1
```

Download the target into `TARGET_DIR` so its bundled `dspark/` directory is
available. DFlash2 also requires the AIter block-local convolution and unified
attention operations documented by `recipes/Qwen3.8-DFlash2.md`.

All three launches use the same target settings:

```bash
COMMON_ARGS=(
  --model "${TARGET_DIR}"
  --served-model-name "${TARGET_MODEL}"
  --tensor-parallel-size 4
  --trust-remote-code
  --default-chat-template-kwargs '{"thinking_mode":"enabled"}'
  --gpu-memory-utilization 0.85
  --block-size 128
  --max-model-len 131072
  --max-num-seqs 128
  --max-num-batched-tokens 32768
  --kv_cache_dtype fp8
  --index-cache-dtype fp8
  --online_quant_config '{"global_quant_config":"ptpc_fp8","layer_quant_config":{"*block_sparse_moe.experts":"mxfp4"},"exclude_layer":["lm_head","model.embed_tokens","vision_tower","multi_modal_projector","patch_merge_mlp"]}'
  --no-enable_prefix_caching
  --server-port 8000
)
```

Run one server at a time from a fresh process and preserve its log and
`/debug/mtp_stats` response.

### Target-only

```bash
python -m atom.entrypoints.openai_server \
  "${COMMON_ARGS[@]}" 2>&1 | tee minimax-m31-target.log
```

### DSpark7 baseline

```bash
python -m atom.entrypoints.openai_server \
  "${COMMON_ARGS[@]}" \
  --method dspark \
  --draft-model "${DSPARK_MODEL}" \
  --num-speculative-tokens 7 \
  --spec-decode-kv-cache-dtype fp8 \
  2>&1 | tee minimax-m31-dspark7.log
```

### DFlash2-7

For sampled requests, `ATOM_SPEC_LOSSLESS_SAMPLING=1` publishes the draft's
top-k32 distribution for probability-ratio verification.

```bash
export ATOM_SPEC_LOSSLESS_SAMPLING=1
python -m atom.entrypoints.openai_server \
  "${COMMON_ARGS[@]}" \
  --method dflash \
  --draft-model "${DFLASH_MODEL}" \
  --num-speculative-tokens 7 \
  --spec-decode-kv-cache-dtype fp8 \
  2>&1 | tee minimax-m31-dflash2-7.log
```

Do not add `--spec-decode-acceptance-length` or an acceptance-rate override:
the comparison must measure the real drafts.

## Five-task acceptance comparison

Use the same prompts, tokenizer, chat template, reasoning effort, sampling
parameters, maximum output length, and concurrency for all three fresh
servers. Record exact checkpoint revisions and the ATOM/AIter commits.

Run these five task sets:

1. GSM8K
2. MATH-500
3. HumanEval
4. MBPP
5. MT-Bench first turn

For the greedy arm, compare target-only, DSpark7, and DFlash2-7 output token
IDs exactly. For sampled evaluation, use MiniMax's `temperature=1.0` and
`top_p=0.95`; compare task scores and output distributions rather than
request-by-request text.

After each task, save cumulative speculative statistics:

```bash
curl --fail http://127.0.0.1:8000/debug/mtp_stats \
  | tee "${RUN_NAME}-${TASK}-mtp-stats.json"
curl --fail http://127.0.0.1:8000/metrics \
  | grep -E 'atom:mtp_(draft_tokens_total|accepted_tokens_total|acceptance_rate|average_tokens_per_forward)'
```

Report, per task and concurrency:

- completed and failed requests;
- task score or pass rate;
- proposed and accepted draft tokens;
- `acceptance_rate`;
- `average_tokens_per_forward` (acceptance length);
- accepted-token distribution for positions 0 through 7;
- output tokens/s, TPOT, TTFT, and end-to-end latency.

Run concurrency 1 first to compare acceptance independently of batching, then
repeat at concurrency 8 and 32 for throughput. Restart the server between
target-only, DSpark7, and DFlash2-7 so every metric covers only one arm.

## Width and dtype checks

Before the full comparison, smoke-test DFlash widths 1, 3, and 7. For FP4 or
NVFP4 target KV experiments, keep the draft in its own supported pool:
implicit/explicit BF16 or explicit FP8 via
`--spec-decode-kv-cache-dtype`. The vLLM plugin does not support MiniMax FP4
KV/index caches; this recipe does not broaden that path.

## TP-global candidate memory

DFlash2 reduces each TP rank's vocabulary shard to 32 candidates before its
collective. At TP4 and the MiniMax vocabulary of 200,064 tokens, a 56-row draft
step all-gathers 56 × 4 × 32 `(fp32 value, exact token id)` pairs: 57,344
payload bytes. A BF16 full-vocabulary tensor for the same rows is 22,407,168
bytes before collective duplication. Inspect traces for the candidate payload
shape `[56, 32, 2]` per rank; a `[56, 200064]` gathered tensor is a regression.

## Opt-in real TP4 lifecycle deployment gate

The real integration test starts target-only and DFlash vLLM servers with the
ATOM plugin for every width, private draft-KV dtype, and forced accepted count.
It validates exact greedy output and next-step state against target-only,
prefix restoration, sparse target KV/index activity, proposal KV binding,
rejection/commit relocation, six taps, top-k32 proposals, and one natural
sampled request. Natural acceptance is printed for diagnostics only. Real
execution is a deployment gate, not a measured result.

vLLM owns the TP4 workers; do not wrap this server test in an outer `torchrun`
because that would create four independent TP4 servers. Run the matrix directly
on a four-GPU host, or allocate that host with `srun`:

```bash
srun --gres=gpu:gfx950-mi355x:4 --cpus-per-task=32 --mem=0 --time=24:00:00 \
  bash -lc '
    set -euo pipefail
    for draft_kv in bf16 fp8; do
      for width in 1 3 7; do
        for accepted in $(seq 0 "${width}") real; do
          ATOM_RUN_MINIMAX_M31_DFLASH2_TP4_INTEGRATION=1 \
          ATOM_MINIMAX_M31_TARGET_MODEL="${TARGET_MODEL}" \
          ATOM_MINIMAX_M31_DFLASH2_MODEL="${DFLASH_MODEL}" \
          ATOM_MINIMAX_M31_DFLASH2_WIDTH="${width}" \
          ATOM_MINIMAX_M31_DFLASH2_DRAFT_KV_DTYPE="${draft_kv}" \
          ATOM_MINIMAX_M31_DFLASH2_ACCEPTED_DRAFTS="${accepted}" \
          ATOM_MINIMAX_M31_DFLASH2_TIMEOUT=2400 \
          python -m pytest -q -s \
            tests/plugin/test_vllm_minimax_m31_dflash2_tp4_integration.py
        done
      done
    done
  '
```

Each of the 34 matrix cells starts fresh servers because forced acceptance and
draft KV dtype are startup contracts. Keep all server logs. The test forces
`ATOM_MONO_ENABLE=0`, TP4, EP off and DCP1; admission fails before model loading
if an unsafe topology is requested.
