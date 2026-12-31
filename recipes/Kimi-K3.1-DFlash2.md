# Kimi-K3.1-Pro DFlash2

This recipe serves Kimi-K3.1-Pro with the RadixArk DFlash2 preview draft on
eight MI355X GPUs (TP8, DCP8) and compares it with target-only decoding on the
same target configuration. DFlash2 is text-only.

The draft is trained at block size 5 (4 proposals); its model card serves the
same weights at block size 8 (7 proposals). ATOM admits 1 to 7 proposals.

## Checkpoints and environment

```bash
export TARGET_MODEL="moonshotai/Kimi-K3.1-Pro"
export TARGET_DIR="/path/to/Kimi-K3.1-Pro"
export DFLASH_MODEL="RadixArk/Kimi-K3.1-Dflash2-Preview"
export AITER_LOG_LEVEL=WARNING
export ATOM_ENABLE_REPLAYSSM=1
```

The draft is five absorbed-MLA layers (96 heads over one 512 + 64 latent KV
row per token), block-causal over a 1024-token window. It reads the target's
attention-residual mixture after layers 7, 23, 51, 67, 83 and 91, and shares
the target's embedding and LM head. DFlash2 also requires the AIter
block-local convolution and unified attention operations documented by
`recipes/Qwen3.8-DFlash2.md`.

Both launches use the target settings of `recipes/Kimi-K3.1.md`:

```bash
COMMON_ARGS=(
  --model "${TARGET_DIR}"
  --served-model-name "${TARGET_MODEL}"
  --trust-remote-code
  -tp 8
  --decode-context-parallel-size 8
  --kv_cache_dtype bf16
  --index-cache-dtype fp8
  --max-model-len 131072
  --max-num-seqs 64
  --block-size 128
  --server-port 8000
)
```

Run one server at a time from a fresh process and keep its log and
`/debug/mtp_stats` response.

### Target-only

```bash
python -m atom.entrypoints.openai_server \
  "${COMMON_ARGS[@]}" 2>&1 | tee kimi-k31-target.log
```

### DFlash2

`ATOM_SPEC_LOSSLESS_SAMPLING=1` verifies sampled requests by probability ratio
against the draft's top-k32 distribution. Use `--num-speculative-tokens 4` for
the trained block size 5 or `7` for block size 8:

```bash
export ATOM_SPEC_LOSSLESS_SAMPLING=1
python -m atom.entrypoints.openai_server \
  "${COMMON_ARGS[@]}" \
  --method dflash \
  --draft-model "${DFLASH_MODEL}" \
  --num-speculative-tokens 7 \
  --spec-decode-kv-cache-dtype bf16 \
  2>&1 | tee kimi-k31-dflash2-7.log
```

- Kimi Mono decode (on by default) serves DFlash2 steps of up to 64 rows,
  running requests x (proposals + 1); a wider step runs the regular path.
- Under DCP every rank takes rank 0's accept count, so the ranks' contexts
  never drift apart.
- At batch 8 or less the draft's window read runs faster on AIter's split
  grid. The results below include an AIter change that routes it there
  (`AITER_UA_WIDE_SPLIT_MAX_PRGMS=64`, not yet in AIter); without it a step at
  concurrency 1 is 1-6% slower.

## Results

8 x MI355X, TP8 + DCP8, Mono on. GSM8K, MATH-500, HumanEval, MBPP and MT-Bench
(first turn), 128 prompts each, `temperature=1.0`, `top_p=0.95`, at most 4096
new tokens. Output tokens/s and acceptance length (tokens per verify step) at
concurrency 1:

| Task | Target-only | DFlash2-4 | Acceptance | DFlash2-7 | Acceptance |
|---|---|---|---|---|---|
| GSM8K | 104.6 | 263.2 (2.52x) | 4.22 | 300.9 (2.88x) | 5.59 |
| MATH-500 | 108.0 | 251.7 (2.33x) | 3.86 | 274.1 (2.54x) | 4.87 |
| HumanEval | 108.6 | 239.2 (2.20x) | 3.48 | 256.1 (2.36x) | 4.09 |
| MBPP | 108.9 | 249.4 (2.29x) | 3.62 | 274.9 (2.53x) | 4.37 |
| MT-Bench | 108.4 | 205.2 (1.89x) | 3.23 | 207.7 (1.92x) | 3.78 |

Over target-only on GSM8K, MATH-500, HumanEval and MBPP, DFlash2-4 is
1.60-1.71x at concurrency 8 and 1.38-1.48x at concurrency 32; DFlash2-7 is
1.55-1.81x and 1.34-1.51x. GSM8K at concurrency 1 matches the model card's
acceptance (SGLang on B300: 4.26 at block size 5, 5.78 at block size 8).

One draft layer matches an fp32, unabsorbed reference within a relative error
of 7.4e-3 over contexts of 3 to 2,300 tokens, across the window boundary.
