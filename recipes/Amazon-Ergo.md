# Amazon Ergo Usage Guide

[Amazon Ergo](https://huggingface.co/Amazon-FMR/Ergo) is a 1.1T-parameter mixture-of-experts model with 55B active
parameters and a 1M-token context. ATOM serves its MXFP4 checkpoint (`Amazon-FMR/Ergo`, 626 GB) as stored: the
256 routed experts are MXFP4, and the rest is BF16 or FP32. The text path only.

## Launch

```bash
python -m atom.entrypoints.openai_server --model Amazon-FMR/Ergo -tp 4 --kv_cache_dtype fp8
python -m atom.entrypoints.openai_server --model Amazon-FMR/Ergo -tp 8 --kv_cache_dtype fp8
```

The checkpoint fits 4 x MI355X (about 157 GB of weights a GPU); TP8 halves that and leaves more room for the KV
cache. The 256 routed experts are split across the ranks whole (expert parallel): 64 a rank at TP4, 32 at TP8.
`--kv_cache_dtype bf16` works as well.
transformers does not need Ergo support: ATOM loads `model_type: ergo` itself (`atom/models/ergo_config.py`).

## Validation

MI355X, CUDA graphs, `rocm/atom-dev:nightly_202612011644`:

| TP | KV cache | gsm8k, 3-shot, flexible-extract (1319) | strict-match |
|---|---|---|---|
| 4 | FP8 | 0.9310 +- 0.0070 | 0.9287 |
| 4 | BF16 | 0.9340 +- 0.0068 | 0.9318 |
| 8 | FP8 | 0.9265 +- 0.0072 | 0.9234 |

The same as CI's accuracy job: `lm_eval --model local-completions --tasks gsm8k --num_fewshot 3`. A long-context
needle beyond the 512-token sliding window is found in every row.

## Not supported yet

- The DSpark drafter (`Amazon-FMR/Ergo-dspark`).
- The reasoning and tool-call parsers: Ergo always reasons, and its reasoning comes back inline in `content`.
- Pipeline parallelism and `torch.compile` of the model; CUDA graphs work.
