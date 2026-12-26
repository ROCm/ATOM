# Kimi-K3.1 original checkpoint

Native ATOM path for the original Kimi-K3.1 checkpoint
(`moonshotai/Kimi-K3.1-Pro`) on gfx950 / MI355X. The launch below scores
97.65% on GSM8K (5-shot, full set, mono on; see Validated scope).

## Precision

- Routed expert matrices keep the checkpoint's MXFP4. Attention, the dense MLP
  and the latent MoE down/up matrices keep their BF16 weights; KDA recurrence
  controls, convolutions and output norms keep their FP32 storage.
- MLA KV is BF16 (`--kv_cache_dtype bf16`; FP8 in the validated P/D topology
  below). MLA K/V projections and the absorbed BMM weights stay BF16.
- Pass `--index-cache-dtype fp8` for the DSA index cache. Left unset it
  follows the KV cache dtype (BF16), which the NoPE index writer does not
  support. `fp4` needs `--index-cache-layout mfma` and `--block-size 64`, and
  runs only standalone or with the `lmcache_mp` connector: Mooncake P/D and the
  vLLM/SGLang plugins refuse it at startup (the plugin_poc setup below uses it).
  FP8 applies to the indexer's Q/K activations for MQA scoring, not to weights.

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

Needs AITER `main` with [ROCm/aiter#9375](https://github.com/ROCm/aiter/pull/9375)
(`0832c584e`) or later (the KDA prefill below). The results under Validated
scope were taken at `dbaffe23ed` plus
[ROCm/aiter#7067](https://github.com/ROCm/aiter/pull/7067). K3.1 relies on:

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
- Any stage at TP <= 2, such as the P/D prefill below:
  [ROCm/aiter#8297](https://github.com/ROCm/aiter/pull/8297). It re-bases
  each expert of a stacked MXFP4 MoE weight larger than 4 GiB; K3.1's w1 is
  9.9 GB at TP1 and 4.9 GB at TP2. Without it, experts that start past 4 GiB
  read the wrong weights.
- The KDA prefill: aiter's `causal_conv1d_split_qkv_triton_tile_fn`, and
  `chunk_kimi_delta_attn` taking `out`, `state_cache`, `state_indices`,
  `has_initial_state` and `cu_seqlens_cpu` on FlashKDA and off it:
  [ROCm/aiter#9375](https://github.com/ROCm/aiter/pull/9375) (`0832c584e`) or
  later.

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
- Local prefix caching (`--enable_prefix_caching`) reuses KDA's PAGE-backed
  state checkpoints. MLA and index keys share scheduler block identity, and a
  hit requires a restorable recurrent checkpoint.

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
topology below. The plugin_poc setup below states its own results.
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
attention, other speculative methods, plugins, and extensions other than the
plugin_poc setup below are untested. The vision wrapper is registered, but image inference has not
been validated.

## Best single-node serving (8x MI355X, plugin_poc)

The fastest single-node setup measured: TP8 with DCP8, FP8 KV, FP4 index
cache, DSpark, LMCache MP offload to host RAM, and the Kimi-K3 kernels of
plugin_poc loaded as an ATOM extension (`ATOM_EXTENSIONS=plugin_poc`, see
[extensions.md](../docs/extensions.md)). Each load band has its own recipe.
To change band, start a new server.

The numbers below were taken on the software in the next table, and the
options need it. Several are not on main yet: there, ATOM ignores the
switches of #4579.

| Part | Version |
|---|---|
| Image | `rocm/atom-dev:nightly_202612141535` |
| ATOM | main with [#3896](https://github.com/ROCm/ATOM/pull/3896) and [#4579](https://github.com/ROCm/ATOM/pull/4579) (open) |
| AITER | main with [#8763](https://github.com/ROCm/aiter/pull/8763), [#9842](https://github.com/ROCm/aiter/pull/9842), [#9977](https://github.com/ROCm/aiter/pull/9977) and [#9994](https://github.com/ROCm/aiter/pull/9994) (open) |
| plugin_poc | `aifw-kernel-poc/plugin_poc` (AMD internal) main at `5f7712db`, its `recipes/kimi_k3/<band>` |
| Target | `moonshotai/Kimi-K3.1-Pro`, revision `80aff651e9b2` |
| Draft | `Inferact/Kimi-K3.1-Pro-DSpark`, revision `e4e6e6261e9f`, BF16. The `-preview` and `-LithosAI` drafters are other models. |
| Host | about 2 TB free RAM for the 1600 GB LMCache pool |

Install inside the image. The aiter JIT modules build on the first start
(see AITER requirements):

```bash
git clone https://github.com/ROCm/ATOM.git /work/ATOM
git clone https://github.com/ROCm/aiter.git /work/aiter
# Until the PRs in the table merge: ATOM at #4579's head (it carries #3896),
# aiter main with the four aiter PRs merged in.
git -C /work/ATOM fetch origin pull/4579/head && git -C /work/ATOM checkout FETCH_HEAD
for pr in 8763 9842 9977 9994; do
  git -C /work/aiter fetch origin pull/$pr/head && git -C /work/aiter merge --no-edit FETCH_HEAD
done
git -C /work/aiter submodule update --init 3rdparty/composable_kernel
git clone https://github.com/aifw-kernel-poc/plugin_poc.git /work/plugin_poc
git -C /work/plugin_poc checkout 5f7712db
pip install --no-deps /work/plugin_poc   # registers the plugin_poc extension
export PYTHONPATH=/work/ATOM:/work/aiter
```

Launch one band:

```bash
BAND=c48   # a row of the tables below
case $BAND in
  c4-mns1)  MNS=1  K=7 GMU=0.92 ;;
  c14-mns5) MNS=5  K=5 GMU=0.92 ;;
  c24)      MNS=10 K=5 GMU=0.92 ;;
  c32)      MNS=20 K=5 GMU=0.92 ;;
  c48)      MNS=42 K=5 GMU=0.92 ;;
  c64)      MNS=50 K=4 GMU=0.93 ;;
esac
unset AITER_QUICK_REDUCE_QUANTIZATION AITER_FLYDSL_STAGE2_FP8 \
  PYTORCH_HIP_ALLOC_CONF PYTORCH_CUDA_ALLOC_CONF
# ATOM_EXTENSIONS, PLUGIN_POC_RECIPE and the recipe's env
export $(python3 /work/plugin_poc/core/host/launch.py env /work/ATOM \
  /work/plugin_poc/recipes/kimi_k3/$BAND)
export PYTHONHASHSEED=0 LMCACHE_CHUNK_SIZE=1024 OFFLOAD_MP_LOOKUP_THREAD=1 \
  OFFLOAD_MP_KEY_TUPLE_REUSE=1 ATOM_LMCACHE_PRODUCER_READY=1
[ $BAND != c4-mns1 ] || export OFFLOAD_MP_DEFER_DECODE_SAVE=1

OMP_NUM_THREADS=4 python3 -m atom.entrypoints.openai_server \
  --model /data/Kimi-K3.1-Pro --served-model-name kimi-k3.1-pro \
  --trust-remote-code --server-port 8000 --timeout-keep-alive 900 \
  --tool-call-parser kimi_k3 -tp 8 --decode-context-parallel-size 8 \
  --kv_cache_dtype fp8 --index-cache-dtype fp4 --index-cache-layout mfma \
  --block-size 64 --enable_prefix_caching --state-checkpoint-interval-tokens -1 \
  --max-num-seqs $MNS --max-num-batched-tokens 16384 --gpu-memory-utilization $GMU \
  --level 3 --cudagraph-mode FULL --cudagraph-capture-sizes "[$(seq -s, 1 128)]" \
  --method dspark --draft-model /data/Kimi-K3.1-Pro-DSpark --num-speculative-tokens $K \
  --kv-transfer-config '{"kv_connector":"lmcache_mp","kv_role":"offload","kv_connector_extra_config":{"lmcache.mp.host":"tcp://127.0.0.1","lmcache.mp.port":5585,"lmcache.mp.read_ttl_seconds":900,"lmcache.mp.transfer_deadline_s":300}}' \
  > server.log 2>&1 &

# Start LMCache only once all 8 ranks have loaded the target, with the checkpoint
# dropped from the page cache: a pool pinned against a full page cache stalls the
# GPUs. ATOM_LMCACHE_PRODUCER_READY is read by plugin_poc's producer-ready gate
# on LMCache's PYTHONPATH, which keeps its fence wait off the CUs mono kernels hold.
until [ "$(grep -c 'Loading drafter model' server.log)" -ge 8 ]; do sleep 10; done
python3 -c 'import os, sys
for r, _, fs in os.walk(sys.argv[1]):
    for f in fs:
        fd = os.open(os.path.join(r, f), os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)' /data/Kimi-K3.1-Pro
PYTHONPATH=/work/plugin_poc/benchmarks/e2e/kimi_k3/lmcache_producer_ready \
  lmcache server --host 127.0.0.1 --port 5585 --chunk-size 1024 \
  --null-block-id -1 --separate-object-groups --supported-transfer-mode lmcache_driven \
  --l1-size-gb 1600 --l1-use-lazy --eviction-policy LRU --l1-read-ttl-seconds 900 \
  --eviction-trigger-watermark 0.98 &
```

The recipes set these ATOM and aiter switches in every band:
`ATOM_MONO_ENABLE=1`, `ATOM_ENABLE_REPLAYSSM=1`, `ATOM_GDN_SSM_DTYPE=fp32`,
`ATOM_MLA_ABSORB_BF16=1`, `ATOM_MLA_DCP_DECODE_HEAD_SPLIT=1`,
`ATOM_MLA_DCP_DECODE_TEMPLATE_MIN_ROWS_FP8=1`, `ATOM_DSA_ROW_PARALLEL_PREFILL=1`,
`ATOM_MLA_SKIP_UNREAD_DENSE_PLAN=1`, `ATOM_MLA_SPARSE_MTP_PLAN_REUSE=1`,
`ATOM_DCP_PREFILL_QREP=1`, `ATOM_USE_FLYDSL_FP8_PREFILL_ATTN=1`,
`ATOM_TORCH_CAP_HEADROOM_GIB=6`, `ATOM_NUMA_BIND=0`, `ATOM_TOOL_CALL_GRAMMAR=1`,
the scheduler switches `ATOM_SCHED_SHORTEST_FIRST_AGE_S=3`,
`ATOM_SCHED_PARTIAL_RESERVE_TOKENS=12288`, `ATOM_PREFILL_DELAYER_STALL_TICKS=3`,
`ATOM_SCHED_RETAIN_WAITING_PREFIX=1`, `ATOM_SCHED_ANCHOR_TIER_CHUNK=1`,
`ATOM_SCHED_SAVE_PENDING_CKPT=1`, `ATOM_SCHED_DROP_SUPERSEDED_CKPT=1`,
`ATOM_STATE_CHECKPOINT_DEMAND=0`, `HSA_ENABLE_IPC_MODE_LEGACY=1`, and aiter's
`AITER_SITUV2_A4W4=1`, `AITER_FLYDSL_USE_HERD=1`, `AITER_FLYDSL_HERD_MIN_M=64`,
`AITER_CUSTOM_AR_DISABLE_LAMPORT=1`. The recipes also still name
`ATOM_KV_RECLAIM`, `ATOM_DSA_PREFILL_TOPK_SAMPLED` and
`ATOM_DCP_FP4_INDEX_STAGE_FUSED`. #4579 removed these switches, and ATOM
ignores them.

The bands differ in these settings. Interval is `ATOM_PREFILL_DECODE_INTERVAL` /
`ATOM_PREFILL_DECODE_INTERVAL_WHEN_QUEUED`. Graphs is the largest
`ATOM_TOKEN_GRAPH_SIZES` bucket. Async save is `ATOM_OFFLOAD_ASYNC_PREFILL_SAVE`, dual stream is
`ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD` and reuse is
`AITER_REUSE_IDENTICAL_COMM_GROUPS`.

| Band | `--max-num-seqs` | DSpark k | interval | graphs | async save | dual stream | reuse |
|---|---:|---:|---|---:|---|---|---|
| c4-mns1 | 1 | 7 | - | 3072 | - | 0 | 0 |
| c14-mns5 | 5 | 5 | 32 / - | 3072 | 1 | 0 | 0 |
| c24 | 10 | 5 | 24 / - | 3072 | 1 | 0 | 0 |
| c32 | 20 | 5 | 32 / 24 | 4096 | 1 | 1 | 0 |
| c48 | 42 | 5 | 24 / 16 | 3072 | 1 | 1 | 1 |
| c64 | 50 | 4 | 24 / 16 | 3072 | 1 | 1 | 1 |

### Measured performance

AgentX (`semianalysis_cc_traces_weka_062126`, agentx-harness 1.0.13), 3600 s,
one run per band. A band name gives the client concurrency, so at c4-mns1, 4
sessions share one running slot and TTFT includes the queue. These runs forced
the draft acceptance with `--spec-decode-acceptance-length` (3.957 at k=7, 3.671
at k=5, 3.363 at k=4, the InferenceX #5335 golden table). Real traffic gets the
drafter's own acceptance, so throughput scales with it. Do not pass the flag
when serving.

| Band | tok/s/GPU | P90 interactivity (tok/s/user) | TTFT P90 (s) |
|---|---:|---:|---:|
| c4-mns1 | 3366 | 304 | 17.3 |
| c14-mns5 | 9002 | 138 | 7.9 |
| c24 | 15931 | 93.8 | 11.6 |
| c32 | 19992 | 66.8 | 9.0 |
| c48 | 24599 | 46.1 | 6.0 |
| c64 | 24496 | 36.8 | 19.6 |

The stack was ATOM `4ae347209` (an earlier #4579 head that carries #3896) and aiter
`90d5bdbaf` (main `552318943` with the four PRs above, #9838 and #9488 merged in
locally). The plugin_poc recipes resolve to the same plans at `5f7712db`.

### Accuracy

GSM8K on the c48 server, with the drafter's own acceptance (no forced
acceptance length): 0.962 flexible-extract and 0.960 strict-match. The run
used all 1319 questions, 3-shot on `/v1/completions`, 48 at a time. The client
was plugin_poc's `gsm8k_dspark`. Like ATOM CI it runs lm-eval's `gsm8k` task,
but always with the first three training questions as shots. The closest
lm-eval run:

```bash
lm_eval --model local-completions --tasks gsm8k --num_fewshot 3 \
  --model_args "model=kimi-k3.1-pro,tokenizer=/data/Kimi-K3.1-Pro,base_url=http://localhost:8000/v1/completions,num_concurrent=48,max_retries=3,tokenized_requests=False,trust_remote_code=True"
```

### Limits

- The numbers above come from ATOM `4ae347209`, where `ATOM_KV_RECLAIM`,
  `ATOM_DSA_PREFILL_TOPK_SAMPLED` and `ATOM_DCP_FP4_INDEX_STAGE_FUSED` still
  acted, and the recipes set them. #4579 later removed them and
  changed the measured paths further. The bands have not been rerun at its
  current head or on main.
- The current head of aiter #9994 no longer exports `ASM_OUT_ROW_STRIDE`.
  plugin_poc `5f7712db` looks for it, so on that aiter its asm GEMM for the KDA
  `in_proj` (c48, c64) writes to a scratch buffer and copies it out, one extra copy per call,
  until plugin_poc detects the new interface. Its step cost on that aiter has
  not been measured.
- One node, TP8 with DCP8 only. P/D, expert parallelism and other TP sizes
  have not been run with these recipes. Without LMCache (no
  `--kv-transfer-config`), prefix KV lives in HBM only; that setup was not
  measured.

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
