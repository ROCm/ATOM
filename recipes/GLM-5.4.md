# GLM-5.4 Usage Guide

[GLM-5.4](https://huggingface.co/zai-org/GLM-5.4) (`glm_loop`,
`GlmLoopForConditionalGeneration`) keeps GLM-5.2's MLA + DSA + MoE layers and
runs the middle ones twice. ATOM serves its text decoder; the vision tower is
not loaded.

## Architecture

| | |
| --- | --- |
| Layers | 78 with weights: 26 prelude, 28 looped, 24 coda, plus one MTP layer |
| KV rows | 106 (a looped layer has one per cycle), plus the MTP layer's |
| Attention | MLA, `kv_lora_rank` 512, 64 heads; DSA with `index_topk` 2048 and IndexShare |
| MoE | 256 experts, top-8, one shared expert, fp32 router |

The second cycle runs the looped layers' weights again with no indexer. Each
token attends to the KV the first cycle wrote at the first cycle's selection,
and to the last 128 tokens of the second cycle's own KV, under one softmax. A
per-token gate damps each cycle's output back towards its input.

ATOM keeps a looped layer's two KV rows next to each other in the pool, so the
second cycle is one sparse MLA call over both
(`atom/model_ops/attentions/loop_mla.py`).

## Checkpoints

| Checkpoint | Format | Status |
| --- | --- | --- |
| [OneNexus/GLM-5.4-MXFP4](https://huggingface.co/OneNexus/GLM-5.4-MXFP4) | MXFP4 experts, the rest BF16 | Full model, accuracy below |
| [zai-org/GLM-5.4](https://huggingface.co/zai-org/GLM-5.4) | MXFP8 (1x32 blocks) | Seven of the 78 layers, TP1 and TP2, against the transformers reference; never run in full |
| [zai-org/GLM-5.4-FP8](https://huggingface.co/zai-org/GLM-5.4-FP8) | FP8 (128x128 blocks) | As above |

## Launching the server

MXFP4 on four MI355X (`-tp 8` for eight):

```bash
export AITER_LOG_LEVEL=WARNING
python -m atom.entrypoints.openai_server --model OneNexus/GLM-5.4-MXFP4 \
  -tp 4 --kv_cache_dtype fp8 --max-model-len 32768 --max-num-seqs 64
```

Add `--method mtp --num-speculative-tokens 3` for the MTP draft.

By default ATOM quantizes the absorbed MLA projections to FP8, as for every MLA
model. `ATOM_MLA_ABSORB_BF16=1` keeps them in BF16, which brings the hidden
states closer to the reference; the accuracy below is with the default.

## Accuracy

GSM8K, all 1319 questions, 5-shot chat, temperature 0, `max_tokens` 16384, 64
concurrent requests, OneNexus/GLM-5.4-MXFP4 on MI355X:

| Configuration | flexible-extract | strict-match | Draft acceptance |
| --- | --- | --- | --- |
| TP4 | 0.9780 | 0.9788 | |
| TP4, MTP 3 | 0.9780 | 0.9788 | 83.7% |
| TP8, MTP 3 | 0.9788 | 0.9795 | 83.8% |

Run it as chat: the template ends in an open `<think>`, and raw completions
suppress the reasoning.

```bash
lm_eval --model local-chat-completions \
  --model_args model=OneNexus/GLM-5.4-MXFP4,base_url=http://localhost:8000/v1/chat/completions,api_key=EMPTY,num_concurrent=64,max_retries=5,timeout=1800,tokenized_requests=False \
  --apply_chat_template --tasks gsm8k --num_fewshot 5 \
  --gen_kwargs max_tokens=16384,temperature=0
```

## Performance

FP8 KV, random prompts, MI355X, one run each:

| Configuration | Input / output | Concurrency | Total tok/s | Mean TTFT | Mean TPOT |
| --- | --- | --- | --- | --- | --- |
| TP4 | 1024 / 1024 | 64 | 3,082 | 1,356 ms | 38.0 ms |
| TP4 | 8192 / 1024 | 32 | 6,383 | 4,691 ms | 38.4 ms |
| TP8, MTP 3 | 1024 / 1024 | 64 | 5,207 | 1,075 ms | 21.4 ms |

## KV offload to host memory

LMCache offload stores a block of every KV row, both of a looped layer's
included:

```bash
export PYTHONHASHSEED=0 LMCACHE_LOCAL_CPU=True LMCACHE_NUMA_MODE=auto
export LMCACHE_MAX_LOCAL_CPU_SIZE=256   # GB per rank
export LMCACHE_CHUNK_SIZE=256 OFFLOAD_MIN_LOAD_TOKENS=8192
# add to the server command
--kv-transfer-config '{"kv_connector":"lmcache_offload","kv_role":"offload"}'
```

A token takes 63 KB a rank with an FP4 index cache and MTP, on every TP rank
alike, so 256 GB a rank holds about 4 million tokens. On TP4, prompts of 118K
tokens evicted from the GPU came back in about 0.6 s to the first token, against
6.7 s to recompute them.

## Not supported

Refused at startup: pipeline parallel, prefill and decode context parallel,
TBO, KV transfer other than `lmcache_offload` (P/D among it), and the vLLM and
SGLang plugins. Image input is not served.
