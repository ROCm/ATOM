# GLM-5.3 DFlash2

This recipe compares target-only decoding, ATOM's production MTP3 setting, a
width-matched MTP7 arm, and the public DFlash2-7 draft under the same
`zai-org/GLM-5.3` target settings.

No ATOM DFlash2 result has been measured yet. This is the measurement contract,
not a claim about acceptance or throughput.

Initial support is text-only TP4 on gfx950: PP1, PCP1, DCP1, EP off
(expert parallelism off), TBO off, mixed prefill/decode off,
KV transfer/offload off, and Mono off.
TP8 remains opt-in until it receives the same lifecycle coverage.

## Checkpoints and common target recipe

```bash
export TARGET_MODEL="zai-org/GLM-5.3"
export DFLASH_MODEL="incoai/GLM-5.3-DFlash2"
export API_PORT=8000
export ENGINE_PORT=8006
export AITER_LOG_LEVEL=WARNING
export AITER_QUICK_REDUCE_QUANTIZATION=INT4
export AITER_USE_FLYDSL_MOE_SORTING=1

ONLINE_QUANT='{"online_quant_config":{"global_quant_config":"ptpc_fp8","layer_quant_config":{"model.layers.*.mlp.experts":"per_block_fp8"},"exclude_layer":["lm_head","model.embed_tokens","*.mlp.gate"]}}'

COMMON_ARGS=(
  --model "${TARGET_MODEL}"
  --trust-remote-code
  --host 0.0.0.0
  --server-port "${API_PORT}"
  --port "${ENGINE_PORT}"
  --tensor-parallel-size 4
  --kv_cache_dtype fp8
  --max-model-len 16384
  --max-num-batched-tokens 16384
  --max-num-seqs 64
  --gpu-memory-utilization 0.90
  --block-size 64
  --enable_prefix_caching
  --additional-config "${ONLINE_QUANT}"
)
```

Run every arm in a fresh process. Never combine these measurements with
synthetic acceptance controls.

### Target-only

```bash
python -m atom.entrypoints.openai_server \
  "${COMMON_ARGS[@]}" 2>&1 | tee glm53-target.log
```

### Production MTP3

```bash
python -m atom.entrypoints.openai_server \
  "${COMMON_ARGS[@]}" \
  --method mtp \
  --num-speculative-tokens 3 \
  2>&1 | tee glm53-mtp3.log
```

### Width-matched MTP7

```bash
python -m atom.entrypoints.openai_server \
  "${COMMON_ARGS[@]}" \
  --method mtp \
  --num-speculative-tokens 7 \
  2>&1 | tee glm53-mtp7.log
```

### DFlash2-7

The first correctness baseline keeps the private six-layer GQA draft KV in
BF16 while the target MLA and DSA index caches remain FP8.

```bash
export ATOM_SPEC_LOSSLESS_SAMPLING=1
python -m atom.entrypoints.openai_server \
  "${COMMON_ARGS[@]}" \
  --method dflash \
  --draft-model "${DFLASH_MODEL}" \
  --num-speculative-tokens 7 \
  --spec-decode-kv-cache-dtype bf16 \
  2>&1 | tee glm53-dflash2-7-bf16.log
```

After BF16 correctness, rerun by changing only the following option and report
it separately as the **FP8 draft-KV variant**:

```bash
--spec-decode-kv-cache-dtype fp8
```

## State and width validation

Restart DFlash2 for runtime widths `S=1`, `S=3`, and `S=7`. For each width,
run fresh servers with accepted draft counts `0..S` plus `real`; no cell asks
the sampler to accept more drafts than that runtime launches. The forced runs
validate accepted-prefix commit and rejection; the natural run validates real
sampling. Run that whole matrix for both explicit private draft KV settings:
`--spec-decode-kv-cache-dtype bf16` and
`--spec-decode-kv-cache-dtype fp8`.

Every run must issue two requests sharing a prompt longer than `index_topk=2048`.
The first request crosses DSA index selection, all 78 MLA cache rows, and shared
IndexShare selections. The second request validates next-step state parity,
prefix-cache restoration, and state/block relocation after the first request's
accepted prefix. Inspect the private six-layer GQA draft pool separately.

The opt-in test starts a target-only reference server, records greedy token and
logprob continuations, then starts DFlash2 and compares both the full output and
the next continuation at the same committed token prefix. Forced runs use a
test-only rejection-sampler probe that preserves the target's greedy token IDs
while forcing only the accepted length; no public debug API is added. Startup
must log `DFlash2 private KV bound` with six layers and the requested dtype,
proving allocator and reader binding agree.

## Five-task acceptance and performance procedure

Use identical tokenizer revision, prompts, reasoning effort, output limits,
sampling, and concurrency for all four arms:

1. GSM8K
2. MATH-500
3. HumanEval
4. MBPP
5. MT-Bench first turn

Run greedy equivalence first. Then use `temperature=1.0`, `top_p=0.95` for
sampled requests and compare aggregate task scores rather than individual text.
Run concurrency 1, 8, and 32, restarting between arms.

For every task and concurrency report:

- completed/failed requests and task score;
- proposed and accepted draft tokens;
- `acceptance_rate` and `average_tokens_per_forward`;
- per-position acceptance for every configured draft position;
- output tokens/s, TPOT, TTFT, and end-to-end latency;
- target/draft KV dtype, peak VRAM, prefix hits, and preemptions.

Collect native statistics with:

```bash
curl --fail "http://127.0.0.1:${API_PORT}/debug/mtp_stats"
curl --fail "http://127.0.0.1:${API_PORT}/metrics" | \
  grep -E 'atom:mtp_(draft_tokens_total|accepted_tokens_total|acceptance_rate|average_tokens_per_forward)'
```

## Focused tests

```bash
pytest -q tests/test_glm53_dflash2.py
pytest -q tests/test_glm53_dflash2_recipe.py
pytest -q tests/test_dflash2_profiles.py
pytest -q tests/test_qwen38_dflash2.py
pytest -q tests/test_minimax_m31_dflash2.py
pytest -q tests/test_glm53_flash_dflash2.py
pytest -q tests/plugin/test_vllm_glm_dsa_kv_cache_layout.py
pytest -q tests/plugin/test_vllm_dflash2.py
pytest -q tests/model_ops/test_dflash2_conv.py
pytest -q tests/model_ops/test_dflash2_unified_attention.py
```

## Opt-in real TP4 lifecycle

Each accepted-count and draft-KV combination needs a fresh server because
synthetic acceptance and cache dtype are startup contracts. The final `real`
run for each dtype uses natural acceptance and sets no floor.

```bash
srun --gres=gpu:gfx950-mi355x:4 --cpus-per-task=32 --mem=0 --time=12:00:00 \
  bash -lc '
    set -euo pipefail
    for draft_kv in bf16 fp8; do
      for width in 1 3 7; do
        for accepted in $(seq 0 "${width}") real; do
          ATOM_RUN_GLM53_DSA_DFLASH2_TP4_INTEGRATION=1 \
          ATOM_GLM53_DSA_TARGET_MODEL="${TARGET_MODEL}" \
          ATOM_GLM53_DSA_DFLASH2_MODEL="${DFLASH_MODEL}" \
          ATOM_GLM53_DSA_DFLASH2_WIDTH="${width}" \
          ATOM_GLM53_DSA_DFLASH2_DRAFT_KV_DTYPE="${draft_kv}" \
          ATOM_GLM53_DSA_DFLASH2_ACCEPTED_DRAFTS="${accepted}" \
          python -m pytest -q -s \
            tests/plugin/test_vllm_glm53_dsa_dflash2_tp4_integration.py
        done
      done
    done
  '
```

The initial surface deliberately refuses PP, PCP, DCP, EP, TBO, mixed
prefill/decode, KV transfer/offload, Mono, and multimodal requests.
