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

A token takes 63 KB on each GPU with an FP4 index cache and MTP, so long
conversations outgrow the GPU cache quickly: TP4 holds about 2.2 million tokens.
LMCache offload keeps evicted blocks in host memory, both KV rows of a looped
layer included. Two connectors serve it:

| Connector | Where the host copy lives | Use |
| --- | --- | --- |
| `lmcache_mp` | A separate `lmcache server`, one copy for the TP group | Recommended: 900 GB holds about 14 million tokens |
| `lmcache_offload` | In each worker, one copy a rank | No extra process, but at TP4 the same memory holds a quarter of the tokens |

On TP4 with `lmcache_mp`, prompts of 140K tokens evicted from the GPU came back
in about 0.5 s to the first token, against about 8 s to recompute them.

### Shared host copy (`lmcache_mp`)

Start the cache server first, on the same host, then ATOM. Restart the two
together: the cache server keeps a stopped worker's GPU memory mapped.

```bash
export PYTHONHASHSEED=0   # both processes
lmcache server --host 127.0.0.1 --port 5555 \
  --chunk-size 256 --null-block-id -1 --separate-object-groups \
  --supported-transfer-mode lmcache_driven \
  --l1-size-gb 838 --l1-use-lazy --l1-read-ttl-seconds 900 \
  --eviction-policy LRU --eviction-trigger-watermark 0.98 --max-cpu-workers 4
```

```bash
export LMCACHE_CHUNK_SIZE=256 OFFLOAD_MIN_LOAD_TOKENS=8192 OFFLOAD_MAX_PENDING_SAVES=8
# add to the server command
--kv-transfer-config '{"kv_connector":"lmcache_mp","kv_role":"offload","kv_connector_extra_config":{"lmcache.mp.host":"tcp://127.0.0.1","lmcache.mp.port":5555,"lmcache.mp.read_ttl_seconds":900,"lmcache.mp.transfer_deadline_s":180}}'
```

The server log reads `tp_replication=4` where the group shares one copy. The
[offload README](../atom/kv_transfer/offload/README.md) explains the cache
server's flags.

### One copy a rank (`lmcache_offload`)

```bash
export PYTHONHASHSEED=0 LMCACHE_LOCAL_CPU=True LMCACHE_NUMA_MODE=auto
export LMCACHE_MAX_LOCAL_CPU_SIZE=256   # GB per rank
export LMCACHE_CHUNK_SIZE=256 OFFLOAD_MIN_LOAD_TOKENS=8192
# add to the server command
--kv-transfer-config '{"kv_connector":"lmcache_offload","kv_role":"offload"}'
```

## Agentic workloads (AgentX)

InferenceX's AgentX replay (`inferencex-agentx-mvp`, dataset
`semianalysis_cc_traces_weka_062126`) of long coding conversations with
sub-agents. Every point adds:

```bash
export AITER_QUICK_REDUCE_QUANTIZATION=INT4 AITER_USE_FLYDSL_MOE_SORTING=1
--kv_cache_dtype fp8 --index_cache_dtype fp4 --block-size 64 --max-num-batched-tokens 16384 \
  --method mtp --num-speculative-tokens <depth> --spec-decode-acceptance-length <length>
```

| Concurrency | GPUs | Parallelism | MTP depth / forced length | `--max-num-seqs` | GPU memory | Host cache |
| --- | --- | --- | --- | --- | --- | --- |
| 1, 2, 4 | 4 or 8 | TP | 5 / 3.60 | 8 | 0.95 | None |
| 8 | 4 or 8 | TP | 3 / 2.98 | 16 | 0.95 | None |
| 12 to 32 | 4 | TP | 3 / 2.98 | 2x concurrency | 0.95 | `lmcache_mp`, 900 GB |
| 48, 64 | 4 | DP attention + EP | 3 / 2.98 | 48 | 0.93 | `lmcache_mp`, 900 GB |

Sub-agents put more requests in flight than the concurrency, so keep
`--max-num-seqs` at 8 or more even at concurrency 1.

`--spec-decode-acceptance-length` fixes the acceptance length to InferenceX's
reference value for the depth (2.98 at 3, 3.60 at 5). It is for performance runs
only: the server then answers with placeholder text. Leave it out for accuracy.

### DP attention

TP4 holds the same KV on all four GPUs. DP attention gives each GPU its own
conversations, 2.4 times the tokens in GPU memory, at about half the speed per
user. It pays off from concurrency 48.

```bash
export ATOM_FUSE_SHARED_EXPERT=0       # the MTP layer's experts are BF16
export ATOM_DP_SESSION_AFFINITY=1      # a conversation stays on its GPU
export MORI_SHMEM_HEAP_SIZE=16G
# add to the server command
--enable-dp-attention --enable-expert-parallel
```

### Results

MI355X, OneNexus/GLM-5.4-MXFP4, 3,600 s a point, one run each, no failed
requests. Throughput counts input and output tokens, cached input included.

| Concurrency | GPUs | tok/s/GPU | tok/s/user, p50 / p90 | TTFT, p50 / p90 (s) |
| --- | --- | --- | --- | --- |
| 1 | 8 | 1,977 | 200 / 179 | 0.21 / 0.84 |
| 2 | 8 | 2,118 | 196 / 166 | 0.21 / 0.75 |
| 4 | 8 | 3,233 | 185 / 158 | 0.20 / 0.61 |
| 8 | 8 | 5,836 | 142 / 107 | 0.21 / 0.52 |
| 1 | 4 | 3,726 | 186 / 153 | 0.25 / 0.81 |
| 2 | 4 | 3,894 | 176 / 134 | 0.36 / 0.97 |
| 4 | 4 | 6,216 | 160 / 127 | 0.23 / 0.62 |
| 8 | 4 | 10,188 | 113 / 79 | 0.24 / 0.85 |
| 12 | 4 | 13,151 | 97 / 69 | 0.28 / 0.97 |
| 16 | 4 | 18,143 | 79 / 52 | 0.34 / 2.76 |
| 20 | 4 | 22,006 | 69 / 50 | 0.76 / 8.74 |
| 24 | 4 | 23,389 | 64 / 43 | 6.59 / 19.3 |
| 32 | 4 | 22,493 | 66 / 41 | 21.6 / 44.6 |
| 48 | 4, DP attention | 24,690 | 34 / 18 | 7.99 / 45.9 |
| 64 | 4, DP attention | 16,355 | 29 / 10 | 66.4 / 208 |

Without the host cache, concurrency 16 on four GPUs reached 4,880 tok/s/GPU with
a median TTFT of 45 s (`--max-num-seqs 16`). From concurrency 24 up requests
queue for KV, and past 64 the server is overloaded: median TTFT was over six
minutes at 96 and above.

## Not supported

Refused at startup: pipeline parallel, prefill and decode context parallel,
TBO, KV transfer other than `lmcache_mp` and `lmcache_offload` (P/D among it),
and the vLLM and SGLang plugins. Image input is not served.
