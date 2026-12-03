# GLM-5.3-Flash DFlash2

This recipe compares target-only decoding, ATOM's production MTP3 setting, a
width-matched MTP7 arm, and the public DFlash2-7 draft under the same
GLM-5.3-Flash target settings.

No ATOM DFlash2 result has been measured yet. The procedure below defines the
first measurement; it does not claim acceptance or throughput results.

The initial production surface is text-only TP4 on gfx950: PP1, PCP1, DCP1,
expert parallelism off, TBO off, mixed prefill/decode off, KV transfer/offload
off, and Mono off. TP8 and expert-parallel deployments are unvalidated and
fail admission rather than silently changing target or draft state semantics.

## Checkpoints and dependencies

```bash
export TARGET_MODEL="zai-org/GLM-5.3-Flash"
export DFLASH_MODEL="incoai/GLM-5.3-Flash-DFlash2"
export API_PORT=8000
export ENGINE_PORT=8006
export AITER_LOG_LEVEL=WARNING
```

DFlash2 requires AIter's block-local dynamic convolution and unified-attention
operations documented in `recipes/Qwen3.8-DFlash2.md`. The target additionally
needs the GLM KDA and causal MLA support documented in
`recipes/GLM-5.3-Flash.md`.

All four arms use the actual TP4 GLM recipe shape. Target KV remains FP8.
Prefix caching is enabled so KDA state, MLA pages, pooled index pages, and the
k-pool tail are exercised together.

```bash
COMMON_ARGS=(
  --model "${TARGET_MODEL}"
  --trust-remote-code
  --host 0.0.0.0
  --server-port "${API_PORT}"
  --port "${ENGINE_PORT}"
  --tensor-parallel-size 4
  --kv_cache_dtype fp8
  --max-model-len 16384
  --max-num-batched-tokens 8192
  --max-num-seqs 64
  --gpu-memory-utilization 0.85
  --enable_prefix_caching
)
```

Run one arm at a time in a fresh process. Do not use synthetic acceptance
length/rate controls.

### Target-only

```bash
python -m atom.entrypoints.openai_server \
  "${COMMON_ARGS[@]}" 2>&1 | tee glm53-flash-target.log
```

### Production MTP3

```bash
python -m atom.entrypoints.openai_server \
  "${COMMON_ARGS[@]}" \
  --method mtp \
  --num-speculative-tokens 3 \
  2>&1 | tee glm53-flash-mtp3.log
```

### Width-matched MTP7

```bash
python -m atom.entrypoints.openai_server \
  "${COMMON_ARGS[@]}" \
  --method mtp \
  --num-speculative-tokens 7 \
  2>&1 | tee glm53-flash-mtp7.log
```

### DFlash2-7

BF16 is the first draft-KV correctness baseline. The target remains FP8.
`ATOM_SPEC_LOSSLESS_SAMPLING=1` enables probability-ratio verification for
sampled requests.

```bash
export ATOM_SPEC_LOSSLESS_SAMPLING=1
python -m atom.entrypoints.openai_server \
  "${COMMON_ARGS[@]}" \
  --method dflash \
  --draft-model "${DFLASH_MODEL}" \
  --num-speculative-tokens 7 \
  --spec-decode-kv-cache-dtype bf16 \
  2>&1 | tee glm53-flash-dflash2-7-bf16.log
```

After BF16 passes correctness and acceptance validation, run the FP8 draft-KV
variant by changing only:

```bash
--spec-decode-kv-cache-dtype fp8
```

Label this separately as the **FP8 draft-KV variant**. The private GQA draft
pool's allocated dtype and unified-attention reader must both resolve from that
same option.

## Width smoke matrix

Before the full run, restart DFlash2 for `S=1`, `S=3`, and `S=7`. For every
width:

1. check `/health`;
2. run one greedy and one sampled text request;
3. confirm proposed and accepted draft counters increase;
4. force or observe accepted lengths from zero through S in synthetic state
   tests, then run a natural rejection followed by another decode step;
5. inspect logs for KDA, MLA, index-cache, and k-pool errors.

The draft owns a separate paged GQA KV pool. The context anchor is target-owned;
the draft writes only proposal rows.

## Five-task acceptance procedure

Use the same prompts, tokenizer revision, chat template, reasoning effort,
sampling parameters, maximum output length, and concurrency for every arm.
Record exact target, draft, ATOM, and AIter revisions.

Run:

1. GSM8K
2. MATH-500
3. HumanEval
4. MBPP
5. MT-Bench first turn

For greedy requests, compare target-only, MTP3, MTP7, and DFlash2-7 output
token IDs exactly. For sampled requests use the model's recommended
`temperature=1.0`, `top_p=0.95`, and default maximum reasoning effort; compare
task scores and distributions, not request-by-request text.

After each task, save cumulative speculative statistics:

```bash
curl --fail "http://127.0.0.1:${API_PORT}/debug/mtp_stats" \
  | tee "${RUN_NAME}-${TASK}-mtp-stats.json"
curl --fail "http://127.0.0.1:${API_PORT}/metrics" \
  | tee "${RUN_NAME}-${TASK}-metrics.txt" \
  | grep -E 'atom:mtp_(draft_tokens_total|accepted_tokens_total|acceptance_rate|average_tokens_per_forward)'
```

Report per task and concurrency:

- completed and failed requests;
- task score or pass rate;
- proposed and accepted drafts;
- `acceptance_rate`;
- `average_tokens_per_forward` acceptance length;
- per-position acceptance for all configured draft positions;
- output tokens/s, TPOT, TTFT, and end-to-end latency;
- prefix-cache hits and any preemption.

Run concurrency 1 first, then 8 and 32. Restart between arms so metrics never
mix target-only, MTP, and DFlash2 traffic. A lossless accuracy match is not an
acceptance test: a wrong mHC tap can preserve target output while reducing
accepted drafts to nearly zero.

## Focused validation

```bash
pytest -q tests/test_glm53_flash_dflash2.py
pytest -q tests/test_glm53_flash_dflash2_recipe.py
pytest -q tests/test_dflash2_profiles.py
pytest -q tests/test_gdn_num_accepted_tokens.py
pytest -q tests/test_glm5_next_kpool_state.py
pytest -q tests/model_ops/test_dflash2_unified_attention.py
pytest -q tests/plugin/test_vllm_glm5_next.py
pytest -q tests/plugin/test_vllm_dflash2.py
```

On gfx950, also run the AIter block-local convolution and unified-attention
tests from `recipes/Qwen3.8-DFlash2.md`.

## Opt-in real TP4 lifecycle validation

The real integration test starts fresh target-only and DFlash vLLM servers with
ATOM's plugin for every runtime width, private draft-KV dtype, and forced
accepted count. It validates the exact five taps, target-only greedy token and logprob
parity, next-step state parity at the same committed prefix, KDA
recurrent state, MLA pages, k-pool index/tail state, proposal KV, rejection and
relocation, and prefix restoration. Forced runs use the test-only
target-preserving rejection launcher, so forcing the accepted length never
changes committed target tokens.

The final `real` cell for each width and dtype uses natural proposals and
records metrics only for diagnostics. This is a deployment gate, not a measured result;
it sets no acceptance floor and updates no published baseline.

vLLM owns the TP4 workers; do not wrap this test in an outer `torchrun`, which
would create four independent TP4 servers. Use a four-GPU host directly or the
`srun` allocation below.

Set `TARGET_MODEL` and `DFLASH_MODEL` to mounted local paths when deployment
nodes cannot access Hugging Face directly:

```bash
srun --gres=gpu:gfx950-mi355x:4 --cpus-per-task=32 --mem=0 --time=24:00:00 \
  bash -lc '
    set -euo pipefail
    for draft_kv in bf16 fp8; do
      for width in 1 3 7; do
        for accepted in $(seq 0 "${width}") real; do
          ATOM_RUN_GLM53_DFLASH2_TP4_INTEGRATION=1 \
          ATOM_GLM53_TARGET_MODEL="${TARGET_MODEL}" \
          ATOM_GLM53_DFLASH2_MODEL="${DFLASH_MODEL}" \
          ATOM_GLM53_DFLASH2_WIDTH="${width}" \
          ATOM_GLM53_DFLASH2_DRAFT_KV_DTYPE="${draft_kv}" \
          ATOM_GLM53_DFLASH2_ACCEPTED_DRAFTS="${accepted}" \
          ATOM_GLM53_DFLASH2_TIMEOUT=2400 \
          python -m pytest -q -s \
            tests/plugin/test_vllm_glm53_dflash2_tp4_integration.py
        done
      done
    done
  '
```

The 34 cells each start fresh servers because forced acceptance and draft KV
dtype are startup contracts. Keep every log. Startup must report
`DFlash2 private KV bound` with profile `glm53_flash`, five layers, and the
requested exact dtype; same-itemsize substitutes are rejected by focused tests.

## Refused combinations

- multimodal/image/video requests: the ATOM GLM path and this draft are
  text-only.
- PP, PCP, DCP, TBO, mixed prefill/decode, and KV transfer/offload: recurrent
  KDA state, MLA pages, pooled index state, and tail restoration are not
  collectively covered there.
- TP8 and expert parallelism: unvalidated for this pair.
- Mono: the DFlash tap contract is the production GLM decoder ABI.
