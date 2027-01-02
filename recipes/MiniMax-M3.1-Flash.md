# MiniMax-M3.1-Flash on MI355X (single node, TP4, DSpark)

This recipe serves
[amd/MiniMax-M3.1-Flash-Quark-MXFP4](https://huggingface.co/amd/MiniMax-M3.1-Flash-Quark-MXFP4)
with its DSpark draft (`dspark/` in the checkpoint) as **one TP4 instance on 4
GPUs**, with the TP4 decode paths in ATOM and aiter main: TP MegaMoE with the small-M MoE chain,
the pull all-reduce + Gemma RMSNorm with MXFP8 output, the split4 indexer
scorer, and MXFP8 hand-offs into the decode GEMMs. For 1P2D
disaggregated serving with TP4 decodes see
[MiniMax-M3.1-Flash-PD.md](MiniMax-M3.1-Flash-PD.md).

## Launching Server

```bash
MODEL=/models/MiniMax-M3.1-Flash-Quark-MXFP4   # includes dspark/
HIP_VISIBLE_DEVICES=0,1,2,3 \
AITER_LOG_LEVEL=WARNING AITER_FLY_AR_PULL_MXFP8=1 ATOM_TOKENIZE_CACHE_MB=2048 \
ATOM_M3_SP_PREFILL=1 \
HSA_ENABLE_IPC_MODE_LEGACY=1 \
python3 -m atom.entrypoints.openai_server \
  --model $MODEL --trust-remote-code -tp 4 --server-port 8000 \
  --kv_cache_dtype nvfp4 --index-cache-dtype nvfp4 --block-size 128 \
  --gpu-memory-utilization 0.9 --max-model-len 1048576 \
  --max-num-seqs 256 --max-num-batched-tokens 8192 \
  --method dspark --draft-model $MODEL/dspark --num-speculative-tokens 7 \
  --spec-decode-kv-cache-dtype fp8 \
  --cudagraph-capture-sizes \
    "[1,2,3,4,5,6,7,8,10,12,14,16,20,24,28,32,40,48,56,64,80,96,112,128,144,160,176,192,208,224,240,256]" \
  --moe-backend mega --prefill-admit-policy adaptive \
  --default-chat-template-kwargs '{"thinking_mode":"enabled"}' \
  2>&1 | tee server.log
```

On machines where HIP numbers GPUs differently from `rocm-smi`, select the GPUs
with `ROCR_VISIBLE_DEVICES` by GPU UUID (`GPU-<hex>` from
`rocm-smi --showuniqueid`) instead of `HIP_VISIBLE_DEVICES`. `HSA_ENABLE_IPC_MODE_LEGACY=1` is needed by
aiter's TP MegaMoE in a host-network container.

- **`--moe-backend mega`** selects TP MegaMoE for the routed experts; decode
  steps of 8-128 rows (1-16 requests of a DSpark k=7 step) that mono decode
  (below, up to 12 rows) does not take run the small-M chain. `ATOM_M3_TP_SMALL_MOE=0` keeps MegaMoE on every step. Without
  `--moe-backend mega` the MoE runs the standard path.
- **`AITER_FLY_AR_PULL_MXFP8=1`** (off by default) builds the pull
  all-reduce's MXFP8-output kernels, so the all-reduce + norm writes QKV's
  MXFP8 input and the draft folds its all-reduce into the next MXFP8
  norm. It doubles the pull engine's cold JIT builds at startup. Unset,
  those GEMMs quantize their bf16 input themselves.
- **On by default, no flag**: the pull all-reduce + residual add + Gemma
  RMSNorm (ATOM sets `AITER_FLY_AR_PULL=1` at TP4 on gfx950), the split4
  indexer scorer, the attention's MXFP8 o_proj input (used with NVFP4
  KV at TP4 on gfx950 and without indexer CP), and mono decode for decode
  steps of up to 12 rows (`ATOM_MONO_ENABLE=1`). Indexer-only context parallelism
  (`ATOM_M3_INDEXER_CP`) is off by default; leave it off, the o_proj hand-off
  is not taken with it.
- **`ATOM_M3_SP_PREFILL=1`** (off by default) runs sequence-parallel prefill:
  a prefill step of at least 4096 tokens (`ATOM_M3_SP_MIN_TOKENS`) keeps a
  quarter of its tokens on each rank, and each layer's two TP all-reduces
  become an all-to-all, a reduce-scatter and all-gathers. With
  `--moe-backend mega` its MoE layers run MegaMoE's sequence-parallel mode.
  It costs an unsharded `o_proj`, about 3.1 GB per rank, and needs native
  MXFP8 attention and dense-MLP linears (no `--online_quant_config`).
  The startup log shows `MiniMax-M3 sequence-parallel prefill (...): on`.
- **`--prefill-admit-policy adaptive`** (default `interval`) decides when
  new prefills interrupt decoding from measured step times instead of the
  fixed `ATOM_PREFILL_DECODE_INTERVAL`: held requests are admitted once their
  accumulated waiting cost reaches one prefill pass's cost times the decode
  batch. It has nothing to tune, and on DP=1, PP=1 it turns the prefill
  delayer on as a positive interval does. Check for
  `'prefill_admit_policy': 'adaptive'` in the `Engine kwargs` line.
- **NVFP4 KV and index cache, FP8 draft KV.** `--kv_cache_dtype nvfp4` needs
  `--index-cache-dtype nvfp4`; `--spec-decode-kv-cache-dtype fp8` keeps the
  DSpark draft's KV in FP8. `--block-size 128` is required with DSpark.
- **CUDA graphs** are captured for every batch size up to `--max-num-seqs`
  (256 requests), as in the decode instances of
  [MiniMax-M3.1-Flash-PD.md](MiniMax-M3.1-Flash-PD.md). The decode-step benchmark below
  only needs 1, 8, 16, 32 and 64.
- `--default-chat-template-kwargs '{"thinking_mode":"enabled"}'` turns thinking
  on for chat requests, for the GSM8K run below. The decode-step benchmark sends
  token ids to `/v1/completions` and is not affected.

Quick check:

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"'$MODEL'","messages":[{"role":"user","content":"What is 17*23? Answer with just the number."}],"max_tokens":800,"temperature":0}'
# expect 391
```

## Accuracy Test

```bash
lm_eval \
  --model local-chat-completions \
  --model_args "model=$MODEL,base_url=http://127.0.0.1:8000/v1/chat/completions,tokenizer=$MODEL,tokenized_requests=False,num_concurrent=16,max_gen_toks=16384" \
  --tasks gsm8k \
  --num_fewshot 5 \
  --apply_chat_template \
  --fewshot_as_multiturn \
  --gen_kwargs "temperature=0,reasoning_effort=max,max_gen_toks=16384,until=<|no_stop_string|>" \
  --log_samples \
  --output_path ./gsm8k-m31-tp4 2>&1 | tee gsm8k-m31-tp4.log
```

Measured with the server command above on 4x MI355X (ATOM main `fce1aa5f3`,
image `rocm/atom-dev:nightly_202612061623`), 1319 questions:

| flexible-extract | strict-match | DSpark acceptance | Tokens per forward |
|---:|---:|---:|---:|
| 0.9553 ± 0.0057 | 0.9121 ± 0.0078 | 52.50% | 4.67 |

M3.1 usually states its final answer as `\boxed{\$70{,}000}` or
`**Answer: 12 years**` instead of M3's `#### 70000`, which lm-eval's regex
extractors partly misread (hence a lower `strict-match`). To re-score from the
logged samples (`samples_gsm8k_*.jsonl`, the `flexible-extract` rows): drop the
`<mm:think>` block; take the number inside the last `\boxed{}`, else after the
last `####`, else after the last `Answer:`, else in the last `**bold**` span,
else the last number of the response; remove `$`, `\$`, LaTeX `{,}` and
thousands separators first; count the question correct when that number equals
the GSM8K target numerically.

## Decode step benchmark

This measures the time of one decode step at a fixed batch of requests. It
needs a server started as above **plus**
`--spec-decode-acceptance-length 4.04`, which forces DSpark's mean acceptance
length to 4.04 tokens per step regardless of the draft's real agreement, so
every run has the same step shape (see
[Forced acceptance length](../docs/forced_acceptance_length.md)). It is for
timing only: leave it out for real traffic and for the accuracy test. One
server serves every batch size.

The client below:

1. Sends one 142,000-token prefix (random token ids, fixed seed) so it is in the
   prefix cache.
2. For each batch size B, starts B concurrent streams on that prefix plus two
   distinct tokens each (`ignore_eos`, `temperature=0`). The first pass is a
   warm-up and is discarded; the second is timed.
3. Takes the window in which all B streams are decoding and reports the
   **median gap between streamed chunks** inside it as the decode step time
   (`step_ms` in each JSON line), plus tokens per second in the window.

```bash
python3 client.py localhost:8000 142000 1,8,16,32 96 tp4   # B = 1, 8, 16, 32: max_tokens 96
python3 client.py localhost:8000 142000 64 200 tp4         # B = 64: max_tokens 200 (96 leaves too short a window)
```

Run it twice per server launch and average. The measured runs also set
`ATOM_ENABLE_METRICS_DEVICE_TIMER=1` on the server (GPU forward timing in the
metrics only).

`client.py`:

```python
#!/usr/bin/env python3
"""Decode step bench: shared CTX-token prefix (prefix-cached), B concurrent streams, ignore_eos.
usage: client.py <host:port> <ctx> <batches comma> <max_tokens> <tag>"""
import http.client, json, random, sys, threading, time, statistics
hp, CTX, BS, MT, TAG = sys.argv[1], int(sys.argv[2]), [int(x) for x in sys.argv[3].split(",")], int(sys.argv[4]), sys.argv[5]
host, port = hp.split(":")
rng = random.Random(1234)
PREFIX = [rng.randrange(1000, 150000) for _ in range(CTX)]
def model():
    c = http.client.HTTPConnection(host, int(port), timeout=60); c.request("GET", "/v1/models"); return json.loads(c.getresponse().read())["data"][0]["id"]
M = model()
def one(i, out, mt):
    body = json.dumps({"model": M, "prompt": PREFIX + [7000 + i, 7001 + i], "max_tokens": mt, "temperature": 0,
                       "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True}})
    c = http.client.HTTPConnection(host, int(port), timeout=3600)
    t0 = time.time(); c.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
    r = c.getresponse(); ev = []
    buf = b""
    while True:
        ch = r.read1(65536) if hasattr(r, "read1") else r.read(1)
        if not ch: break
        buf += ch
        while b"\n\n" in buf:
            line, buf = buf.split(b"\n\n", 1)
            line = line.strip()
            if not line.startswith(b"data:"): continue
            d = line[5:].strip()
            if d == b"[DONE]": continue
            j = json.loads(d); now = time.time()
            if j.get("choices") and j["choices"][0].get("text") is not None:
                ev.append(now)
            if j.get("usage"): out[i] = (t0, ev, j["usage"].get("completion_tokens"))
    out.setdefault(i, (t0, ev, None))
o = {}; t = time.time(); one(0, o, 2); print(f"[{TAG}] prefix warm ({CTX} tok) {time.time()-t:.1f}s", flush=True)
res = []
for B in BS:
    for rep in range(2):  # rep 0 = warm (graph/alloc), rep 1 = measured
        o = {}; th = [threading.Thread(target=one, args=(i + 1000 * B + 100 * rep, o, MT)) for i in range(B)]
        T0 = time.time(); [x.start() for x in th]; [x.join() for x in th]; T1 = time.time()
        if rep == 0: continue
        firsts = [v[1][0] for v in o.values() if v[1]]; lasts = [v[1][-1] for v in o.values() if v[1]]
        toks = sum((v[2] or 0) for v in o.values())
        w0, w1 = max(firsts), min(lasts)            # window where all B streams are decoding
        nwin = 0; gaps = []
        for v in o.values():
            e = v[1]; nwin += sum(1 for x in e if w0 < x <= w1)
            gaps += [b - a for a, b in zip(e, e[1:]) if w0 < a and b <= w1]
        chunks_per_tok = sum(len(v[1]) for v in o.values()) / max(toks, 1)
        step = statistics.median(gaps) if gaps else float("nan")
        tps = (nwin / chunks_per_tok) / (w1 - w0) if w1 > w0 else float("nan")
        row = dict(tag=TAG, B=B, ctx=CTX, out_tok=toks, steps_in_window=len(gaps) // max(B, 1), step_ms=round(step * 1e3, 2),
                   tok_s=round(tps, 1), tok_per_step_per_seq=round(1 / chunks_per_tok, 2), wall_s=round(T1 - T0, 1))
        print(json.dumps(row), flush=True); res.append(row)
json.dump(res, open(f"result_{TAG}.json", "w"), indent=1)
```

## DSpark draft

The DSpark draft in `dspark/` (`architectures: ["DSparkMiniMaxDraftModel"]`, MXFP8 linears,
2.3 GB) is a parallel *block* drafter: one backbone pass drafts 7 tokens, a low-rank Markov head
samples them left to right, and the target verifies the block in one forward. It needs no
conversion — point `--draft-model` at that directory.

| Draft component | Shape |
|---|---|
| Context | target hidden states of layers 3, 17, 31, 45, 59 (each layer's output, before the final norm) → `fc` [6144, 5 × 6144] → `hidden_norm` |
| Backbone | 5 layers: GQA attention (64 q / 4 kv heads, head_dim 128, per-head Gemma q/k norm, partial RoPE 64 of 128, θ 10M, sliding window 4096) + dense SwiGLU-OAI MLP (12288) |
| Block | `[anchor, MASK × 6]`, non-causal over `[context \| block]`; embedding and LM head shared with the target |
| Heads | Markov head (rank 256); confidence head (loaded, used only with `--dspark-config '{"confidence_schedule": true}'`) |

How ATOM runs it:

- The draft's KV is a pool of its own (5 layers), not the target's NVFP4 pages. Its dtype is
  `--spec-decode-kv-cache-dtype`: FP8 in the command above; without the flag the draft's KV
  is BF16 under an NVFP4 target. Each target forward writes the context K/V rows for the
  tokens it processed; the block attends that context plus its own K/V.
- With `--dspark-config '{"draft_window_state": true}'` the draft keeps only its 4,096-row
  window: one ring of 33 128-token entries per request (35 on a P/D pair, 2 more for the
  prefill server's late prompt-end anchor), held as per-request state
  (`atom/spec_decode/draft_window_state.py`), which frees the draft's 16.5% of every KV block
  at TP4. See [DSpark](DSpark.md) for its cost and refusals.
- The target layers' outputs are tapped with forward hooks (all-reduced across TP, plus the
  residual). Mono decode, which replaces those layers, writes the same taps from its own
  layer outputs, so it serves DSpark too (fixed blocks: not `confidence_schedule` or ragged).
- The context is each tapped layer's output before the final norm, as the checkpoint was trained:
  feeding the last tap through the target's final norm instead (the NeMo recipe's post-norm
  feature) dropped GSM8K acceptance from 51% to 39%.
- Block attention. The block's K/V are written into the draft cache at the block's slots and
  the non-causal `[context | block]` attention runs as one q_len = 1 paged decode row per block
  token (the per-row decode the target's sparse layers use), through page tables built outside
  the graph in pre-allocated buffers. The block pass therefore has fixed shapes and is
  CUDA-graph captured for every batch size up to `--max-num-seqs`. The per-row decode takes one
  KV head a row; a rank that holds several decodes each block position as a row per KV head. DSpark
  runs at any TP that divides the draft's 64 attention heads: TP1 holds all 4 of its KV heads on
  the rank (e.g. under DP + EP), TP2 two, TP ≥ 4 one.
