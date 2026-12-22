# Kimi-K3.1 original checkpoint

Native ATOM path for the original Kimi-K3.1 checkpoint
(`moonshotai/Kimi-K3.1-Pro`) on gfx950 / MI355X. The launch below scores
97.65% on GSM8K (5-shot, full set, mono on; see Validated scope).

## Precision

- Routed expert matrices keep the checkpoint's MXFP4. Attention, the dense MLP
  and the latent MoE down/up matrices keep their BF16 weights; KDA recurrence
  controls, convolutions and output norms keep their FP32 storage.
- MLA KV is BF16 (`--kv_cache_dtype bf16`; FP8 in the validated P/D topology
  below). MLA K/V projections stay BF16; the absorbed BMM weights are FP8
  unless `ATOM_MLA_ABSORB_BF16=1` keeps them BF16.
- Pass `--index-cache-dtype fp8` for the DSA index cache. Left unset it follows
  the KV cache dtype (BF16), which the NoPE index writer does not support.
  `fp4` needs `--index-cache-layout mfma` and `--block-size 64` (the launch
  below uses 128); otherwise it is rejected while the model is built. It then
  works only without a cache transfer connector or with `lmcache_mp`. FP8
  applies to the indexer's Q/K activations for MQA scoring, not to weights.

## Model wiring

- `flatten_dsa_config` (`atom/config.py`) flattens the nested `dsa_config`
  before attention pools are chosen; only the `dsa_layers` own index planes.
- All 24 MLA layers carry a NoPE indexer: 32 heads, head dimension 128, causal
  top-k 2048, no index sharing. Queries come from the normalized q-lora latent.
- `FusedIndexerProjection` concatenates q_a, kv_a, index K and index head
  weights in one BF16 projection; all four checkpoint regions must load, and a
  quantization scheme (checkpoint or online) that would quantize it is
  rejected while the model is built.
- Loading rejects incomplete expert regions (unless
  `ATOM_LOADER_STRICT_COVERAGE=false`) and warns about parameters nothing
  loaded, checkpoint tensors nothing took, and float tensors converted to
  another dtype. Check the load log: a missed parameter keeps its init value
  and fails silently.

## AITER requirements

Needs AITER `main` with [ROCm/aiter#7171](https://github.com/ROCm/aiter/pull/7171)
(the MLA absorb op ATOM imports) and, for the FP8-KV DCP decode switches under
Launch, [ROCm/aiter#7458](https://github.com/ROCm/aiter/pull/7458); those
switches were measured at `4891e69e1`. The results under Validated scope
before them were taken at `dbaffe23ed` plus
[ROCm/aiter#7067](https://github.com/ROCm/aiter/pull/7067). K3.1 relies on:

- With FP8 KV under DCP (see Launch), the fused BF16 BMM, RoPE and KV-cache
  MLA decode op of ROCm/aiter#7458.
- Custom all-reduce summing ranks in a fixed order on every reduce path
  (#6954), so a token's sum does not depend on its row offset or the receiving
  rank.
- The D192/V128 OPUS attention scanning KV forward on both passes, so batch
  composition does not change BF16 attention order.
- The gfx950 BF16 MLA prefill code objects waiting for the first KV/index
  prefetch before reading it.
- From #7067: the register top-k path taking the FP32 `e_score_correction_bias`
  with BF16 router logits, and the MXFP4 MoE stage2 honoring the tuned reduce
  mode (bit-reproducible routed-expert output). Use AITER's normal merged
  tuning tables; pointing `AITER_CONFIG_FMOE` at a single CSV drops required
  shared entries.
- The KDA prefill: the token x channel tile conv
  (`causal_conv1d_split_qkv_triton_tile_fn`, ROCm/aiter#3803) and FlashKDA on a
  paged `state_cache`/`out` (`chunk_kimi_delta_attn`,
  [ROCm/aiter#9375](https://github.com/ROCm/aiter/pull/9375)).
- The DSpark block read: aiter's Gluon gate `unified_attention_gluon_supported`
  ([ROCm/aiter#8478](https://github.com/ROCm/aiter/pull/8478), in aiter main
  since 2026-12-04). ATOM calls it directly; an older aiter raises
  `AttributeError` on the first DSpark verify step.
- Any stage at TP <= 2, such as the P/D prefill below:
  [ROCm/aiter#8297](https://github.com/ROCm/aiter/pull/8297). It re-bases
  each expert of a stacked MXFP4 MoE weight larger than 4 GiB; K3.1's w1 is
  9.9 GB at TP1 and 4.9 GB at TP2. Without it, experts that start past 4 GiB
  read the wrong weights.

After updating AITER, rebuild its JIT modules before starting the server: an
existing `aiter/jit/module_*.so` is loaded without being compared to its
sources. Clear `aiter/jit/` (modules and `build/`) and let the first start
rebuild them, or rebuild them in one process. Do not set `AITER_REBUILD=1` on
the TP server: every rank would rebuild every module it uses.

## Launch

TP4 cannot hold the resident checkpoint; use TP8.

```bash
export AITER_LOG_LEVEL=WARNING

python -m atom.entrypoints.openai_server \
  --model /data/Kimi-K3.1-Pro --trust-remote-code -tp 8 \
  --decode-context-parallel-size 8 \
  --kv_cache_dtype bf16 --index-cache-dtype fp8 \
  --max-model-len 131072 --max-num-seqs 64 --block-size 128
```

- Mono decode is on by default (`ATOM_MONO_ENABLE=1`; set it to 0 to run
  the original decode path). It serves decode steps of up to 64 rows, a plain
  decode or a speculative verify (16-row token groups past 16): the 69 KDA
  layers run K1 (the attention seam through the KDA recurrence) and K2
  (`o_proj` plus the latent MoE), the 24 MLA layers keep their attention and
  run K2, and their DSA indexer runs as one mono launch: under DCP equal to TP
  over the ranks' own keys, without DCP over the replicated cache (a request's
  rows owned by one rank, a long one's keys split; not yet validated on
  K3.1). A wider step runs the
  original path. It works with ReplaySSM (`ATOM_ENABLE_REPLAYSSM=1`) and with
  a DSpark drafter (`--method dspark --draft-model /data/Kimi-K3-DSpark
  --num-speculative-tokens 7`, at `--max-num-seqs 8` so a step stays within 64
  rows). The kernels compile on each width's first step (each rank compiles
  its share); a cold FlyDSL cache adds a few minutes to the first requests.
- DCP is optional (`--decode-context-parallel-size`); it uses the shared FP8
  index-key exchange for prefill and the score-only candidate merge
  (`flydsl_dcp_topk_merge`) for decode. KDA keeps the complete token sequence
  on every rank.
- With DCP and an FP8 KV cache (`--kv_cache_dtype fp8`), set
  `ATOM_MLA_ABSORB_BF16=1` (BF16 W_K/W_V absorb weights): the MLA layers'
  decode query absorb, quantization and K write then run as one AITER kernel
  (bit-identical). Also set `ATOM_MLA_DCP_DECODE_HEAD_SPLIT=1`: their decode
  attention plans small batches as 16-head rows (changes rounding). On MI355X
  at DCP8 with 4 draft tokens the split saved a further 0.12 to 0.46 ms a step
  at 4 to 8 requests and nothing measurable elsewhere. Neither variable has
  been run in the P/D topology below.
  With that FP8 KV cache, also set
  `ATOM_MLA_DCP_DECODE_TEMPLATE_MIN_ROWS_FP8=1`: a decode step of fewer than
  16 rows (B=1 with 4-7 draft tokens) then takes the whole-row template instead
  of rebuilding each indexer-owner layer's plan. At DCP8 with
  `--index-cache-dtype fp4 --index-cache-layout mfma`, the step took 12.46 vs
  12.95 ms at 8 rows, 12.70 vs 13.09 at 6 and 14.80 vs 15.17 at 12; GSM8K
  95.45% vs 95.53%.
- With a speculative method (DSpark or MTP), set
  `ATOM_MLA_SKIP_UNREAD_DENSE_PLAN=1` and, under DCP,
  `ATOM_MLA_SPARSE_MTP_PLAN_REUSE=1`: a verify step skips the dense MLA plan
  no K3.1 layer reads and reuses its sparse plan template (bit-identical). At
  DCP8 the step took 0.55 to 1.7% less at 1 to 16 requests.
- Local prefix caching (`--enable_prefix_caching`) reuses KDA's PAGE-backed
  state checkpoints. MLA and index keys share scheduler block identity, and a
  hit requires a restorable recurrent checkpoint.
- With DCP and an FP4 index cache in the MFMA layout (`--index-cache-dtype fp4
  --index-cache-layout mfma`, which needs `--block-size 64`), set
  `ATOM_DCP_FP4_INDEX_STAGE_FUSED=1`: each
  indexer layer stages a prefill's gathered index keys in two kernels
  (bit-identical). On MI355X at TP8/DCP8 it cut 1.9 ms of GPU kernel time from
  a 128K + 2K-token prefill step, and 0.6 ms from a step without a cached
  prefix.
- With an FP4 index cache at TP > 1, set `ATOM_DSA_PREFILL_TOPK_SAMPLED=1`:
  a wide stable prefill band (at least 384 rows over at least 81920 columns)
  selects its top-k through AITER's sampled selector, with the one-block
  kernel's ids. On MI355X (FP4 MFMA index cache, whole-context prefill + 16K
  new tokens) it cut 74 ms at 384K context and 392 ms at 576K, and changed
  nothing at 0K. An FP8 index cache scores prefill rows packed and never
  takes it.

## Validated scope

`moonshotai/Kimi-K3.1-Pro` (the checkpoint now published; same tensors as the
first K3.1 release, new values): GSM8K 5-shot on the full set (1319 questions)
with the launch above, mono on: flexible-extract 97.65%, strict-match 97.65%
(±0.42), no fault. The results below are from the first K3.1 release.

GSM8K 5-shot on the full set (1319 questions) with the launch above and mono
off: flexible-extract 97.19%, strict-match 97.19% (±0.45), no fault.

Mono, paired against the original path on the same runs (TP8 DCP8, ISL / OSL
1024): GSM8K 96.66% vs 96.13–96.51% at concurrency 16, disagreements within
the same-code band; throughput at concurrency 64 2713 -> 3038 tok/s (+12%).
With DSpark (pinned acceptance length 4.59) and ReplaySSM, concurrency 1 / 4 /
8: 321 -> 562, 919 -> 1354, 1656 -> 1931 tok/s; GSM8K mono with ReplaySSM
96.21%, the original path with ReplaySSM 96.21%; 5-shot with mono, DSpark
(no pinned acceptance) and ReplaySSM at `--max-num-seqs 8`: 96.97% (±0.47).

Only that configuration has been validated: TP8 with DCP8,
`--kv_cache_dtype bf16`, `--index-cache-dtype fp8`, CUDA graphs on, with mono
on or off, and with the DSpark drafter and ReplaySSM above, plus the P/D
topology in the next section. Also run: TP8 with DCP8, `--kv_cache_dtype fp8`,
`--index-cache-dtype fp4 --index-cache-layout mfma`, mono on, the released DSpark drafter at 4 draft tokens, with
`ATOM_MLA_ABSORB_BF16=1` and `ATOM_MLA_DCP_DECODE_HEAD_SPLIT=1`: GSM8K 5-shot
strict-match 97.12% (1319 questions, 8 concurrent), against 97.88% and 97.04%
on two runs of main.
PCP is rejected while the model is built (the indexer's projections live in
the fused q_a projection, and the PCP indexer projects k itself). At startup,
TBO is rejected, PP rejects any speculative method but DSpark, and P/D rejects
a PP decode (a kv_consumer with PP > 1) and a PP prefill over MoRIIO. The
released DSpark drafter (`Inferact/Kimi-K3.1-Pro-DSpark`, whose window ring
lives in the KDA state slot) is rejected under PP, PCP or P/D; the P/D launch
below uses the DSpark-preview drafter. K3.1 P/D needs Mooncake: MoRIIO moves
neither the DSA index cache nor a DCP decode's KV
shard, so its output is wrong even when it starts. Online quantization of the
other layers, other PP or Mooncake topologies, expert parallelism, DP
attention, other speculative methods and plugins are untested. The vision wrapper is registered, but image inference has not
been validated.

## P/D: PP prefill into a DCP decode

Validated over Mooncake on two MI355X nodes: a PP8 x TP1 prefill into a TP8 x
DCP8 decode, with FP8 MLA KV (`--kv_cache_dtype fp8`; the index cache is FP8
as always), block size 128, prefix caching, DSpark4 with ReplaySSM
(`ATOM_ENABLE_REPLAYSSM=1`) and mono off (`ATOM_MONO_ENABLE=0`). The TP1
stages need ROCm/aiter#8297 (see AITER requirements). The decode cannot use
PP: a kv_consumer with PP > 1 is rejected at startup.

```bash
# On both nodes: the validated run had mono off and ReplaySSM on.
# --max-num-seqs 64: at the default 512 the per-request caches (~35 GB) do not fit.
export AITER_LOG_LEVEL=WARNING ATOM_MONO_ENABLE=0 ATOM_ENABLE_REPLAYSSM=1

# Prefill (producer)
python -m atom.entrypoints.openai_server \
  --model /data/Kimi-K3.1-Pro --trust-remote-code \
  -tp 1 --pipeline-parallel-size 8 --enforce-eager \
  --kv_cache_dtype fp8 --block-size 128 --enable_prefix_caching \
  --state-checkpoint-interval-tokens -1 --max-num-batched-tokens 8192 \
  --max-num-seqs 64 \
  --method dspark --draft-model /data/Kimi-K3.1-Pro-DSpark-preview \
  --num-speculative-tokens 4 --server-port 8010 \
  --kv-transfer-config '{"kv_connector":"mooncake","kv_role":"kv_producer",
    "proxy_ip":"<prefill IP>","handshake_port":6301,"protocol":"rdma"}'

# Decode (consumer)
python -m atom.entrypoints.openai_server \
  --model /data/Kimi-K3.1-Pro --trust-remote-code \
  -tp 8 --decode-context-parallel-size 8 \
  --kv_cache_dtype fp8 --block-size 128 --enable_prefix_caching \
  --state-checkpoint-interval-tokens -1 --max-num-batched-tokens 2048 \
  --max-num-seqs 64 \
  --method dspark --draft-model /data/Kimi-K3.1-Pro-DSpark-preview \
  --num-speculative-tokens 4 --server-port 8020 \
  --kv-transfer-config '{"kv_connector":"mooncake","kv_role":"kv_consumer",
    "proxy_ip":"<decode IP>","handshake_port":6401,"protocol":"rdma"}'

# Router
atomesh launch --port 8000 --pd-disaggregation --backend atom \
  --prefill http://<prefill IP>:8010 --decode http://<decode IP>:8020
```

What was checked, on each of the eight decode ranks:

- Every transferred PAGE region, the MLA rows and the DSA index pages,
  matched the bytes rebuilt from the prefill's (4 requests of 3.6K to 72K
  tokens; 29 MLA and 24 index regions a rank). The KDA state moves as slot
  regions and was not byte-checked.
- 8 of 8 prompts of 3.6K to 72K tokens retrieved the code hidden in them, so
  the decode's indexer picked its keys from the transferred index cache.

Transfer cost: the DSA index pages are gathered onto each decode rank's shard
before they are written. By default (`ATOM_PD_MLA_STAGING=1`) the MLA rows are
gathered into the KV staging pool and written as one descriptor per run of
adjacent destination pages, per MLA region and staging slot, instead of one
per token. The count still grows with the prompt, but far slower. The pool
takes 8 MiB per send worker (128 MiB at the default 16) from each Kimi
prefill GPU's KV budget; `ATOM_PD_MLA_STAGING=0` turns staging off and gives
the memory back. The KDA state is written direct.
