# MiniMax-M3.1 P/D disaggregation on MI355X (1P2D, AgentX)

**Naming.** `xPyD` counts instances, not GPUs: x prefill (P) instances and y
decode (D) instances. Each instance's shape and GPU count are written next to
it.

This recipe serves
[amd/MiniMax-M3.1-Flash-Quark-MXFP4](https://huggingface.co/amd/MiniMax-M3.1-Flash-Quark-MXFP4)
with its DSpark draft (`dspark/` in the checkpoint) as **1P2D on two nodes,
12 GPUs**: P PP4 x TP1 (4 GPUs) + 2x D TP4 (4 GPUs each). KV moves over the
Mooncake P/D connector, P keeps a Mooncake Store offload tier whose owners run
on both nodes, and the atomesh router routes with `cache_aware`. It is tuned
for the AgentX agentic trace at concurrency 240. For MiniMax-M3 1P1D and 2P1D
see [mesh/MiniMax-M3.md](mesh/MiniMax-M3.md); for single-instance M3.1 see
[MiniMax-M3.md](MiniMax-M3.md#minimax-m31-flash-on-4xmi355-gpus).

| Instance | Node | GPUs | Parallelism | Port | Mooncake handshake |
|---|---|---|---|---|---|
| P | A | 0-3 | PP4 x TP1, eager | 8010 | 6301 |
| D0 | A | 4-7 | TP4, CUDA graphs, MegaMoE | 8020 | 6305 |
| D1 | B | 4-7 | TP4, CUDA graphs, MegaMoE | 8020 | 6301 |
| Mooncake Store | A (masters), A + B (owners) | none | 4 pools, one per NIC `rdma0`-`rdma3` | 26051 + 100 x pool | |
| atomesh router | A | none | `cache_aware` | 8000 | |

## Software

- **ATOM**: main at or after `afd9fd095`
  ([#4243](https://github.com/ROCm/ATOM/pull/4243), draft window state with
  landing and the send process). It contains the other merged PRs this recipe
  relies on: TP MegaMoE ([#3512](https://github.com/ROCm/ATOM/pull/3512)),
  the send process ([#3866](https://github.com/ROCm/ATOM/pull/3866),
  [#4152](https://github.com/ROCm/ATOM/pull/4152)), the draft window as
  per-request state ([#3903](https://github.com/ROCm/ATOM/pull/3903)), the
  M3.1 TP1 decoder layer ([#4069](https://github.com/ROCm/ATOM/pull/4069)),
  and the TP4 decode changes [#4189](https://github.com/ROCm/ATOM/pull/4189),
  [#4227](https://github.com/ROCm/ATOM/pull/4227) and
  [#4229](https://github.com/ROCm/ATOM/pull/4229).
- **aiter**: main at or after `28e877d5d`
  ([aiter#9250](https://github.com/ROCm/aiter/pull/9250), the MegaMoE TP
  small-M route), which includes
  [aiter#9260](https://github.com/ROCm/aiter/pull/9260) (MXFP8 output of the
  pull all-reduce + Gemma RMSNorm),
  [aiter#9258](https://github.com/ROCm/aiter/pull/9258) and
  [aiter#8575](https://github.com/ROCm/aiter/pull/8575).
- **Image**: `rocm/atom-dev:latest`, provided its ATOM and aiter are at or
  after the commits above; otherwise install both trees in the container.

## Why this layout

- **P is PP4 x TP1, D is TP4.** On a TP1 P the M3.1 decoder layers run the
  fused TP1 prefill kernels (`ATOM_M3_TP1_PREFILL`, on by default) with no
  all-reduce per layer, and PP4 spreads the 60 layers over four GPUs
  (`VLLM_PP_LAYER_PARTITION=16,16,16,12`; the last stage also runs the DSpark
  draft and the LM head). The stage boundary goes over HIP IPC (`ATOM_PP_IPC`,
  on by default at PP4 x TP1 on gfx950), and the PP head keeps up to 8 batches
  in flight (the `ATOM_PP_MAX_INFLIGHT` default there). D runs TP4 because the
  M3 decode paths below (mono, pull all-reduce, TP MegaMoE, the MXFP8 hand-offs)
  are TP4 paths, and `draft_window_state` refuses a P/D TP above the draft's 4
  KV heads.
- **Landing and the send process need early handoff off.**
  `ATOM_PD_MINIMAX_LANDING=1` (on P and D) has the TP1 P gather each D rank's
  heads of every PAGE into a staging slot, which D lands in a GPU pool and
  scatters into its paged KV. `ATOM_PD_SEND_PROCESS=1` (P only) moves each PP
  stage's whole send path into its own process, `pd-send-ppK`. The send process
  serves no chunked transfer and refuses an early-handoff producer at startup;
  `ATOM_PD_EARLY_HANDOFF` is on by default, so P sets
  `ATOM_PD_EARLY_HANDOFF=0`.
- **`draft_window_state`.** `--dspark-config '{"draft_window_state":true}'`
  keeps the draft's sliding-window KV as one per-request ring instead of pages
  beside every target block (see [DSpark.md](DSpark.md)). Since #4243 it works
  with landing and the send process: the PAGEs are landed and the ring is
  written straight into D's ring. Set it on P and D, together with
  `--state-checkpoint-interval-tokens -1` (prefix caching is on). With the
  Mooncake Store, it switches M3's tier to the state tier: no early load, no
  early block release and no async renew.
- **Store objects of the last PP stage.** The Store keys each PP stage's chunks
  separately. The last stage hosts the draft, so without `draft_window_state`
  its objects also carry the draft's pages. With it they do not: measured
  1.991 MB per key on the last stage, against 3.342 MB without it (20-minute
  AgentX runs on development builds that also carried open PRs).
- **D: `--moe-backend mega`** selects TP MegaMoE (#3512) for the routed
  experts. The TP4 decode defaults on gfx950 need no flag: the pull
  all-reduce + residual add + Gemma RMSNorm (#4189), the persistent Markov
  draft block and SwiGLU + MXFP8 draft MLPs (#4229), and the sparse NVFP4
  decode attention writing o_proj's MXFP8 input (#4227). Two hand-offs are
  opt-in through `AITER_FLY_AR_PULL_MXFP8=1` (aiter#9260): the pull
  all-reduce + norm then writes QKV's MXFP8 input (#4227), and the draft folds
  its all-reduce into the next MXFP8 norm (#4229). The recipe sets it on D.
- **Decode admission.** D's `pd_admission` (`max_pending_kv_fraction` 0.15,
  `num_reserved_decode_tokens` 512) defers a new receive while pending
  receives would hold more than 15% of a D rank's KV pool, and keeps 512
  tokens of room per admitted request; see
  [pd_disaggregation_guide.md](pd_disaggregation_guide.md#decode-admission).
- **Mooncake Store sizing.** 3392 GiB in four pools, one per NIC `rdma0`-`rdma3`
  (`mooncake_store.pools`): each P stage uses the pool of its own NIC, and
  every pool has one master and four owners (848 GiB per pool). Node A holds
  1408 GiB (4 x 128 GiB on NUMA 0, 4 x 224 GiB on NUMA 1), node B 1984 GiB
  (4 x 272 GiB on NUMA 0, 4 x 224 GiB on NUMA 1). The split keeps each owner
  small and each NIC's registration bounded; the Store's general deployment
  rules (one QP per endpoint, huge pages, leases) are in
  [atom/kv_transfer/offload/README.md](../atom/kv_transfer/offload/README.md#deployment-notes).
  `OFFLOAD_LOAD_WORKERS=2` runs two load threads per P worker, and
  `OFFLOAD_MIN_LOAD_TOKENS=0` loads every Store hit instead of recomputing
  hits under 512 tokens.
- **Router.** `cache_aware` for P and D, with `--cache-threshold 0.8`,
  `--balance-abs-threshold 2`, `--balance-rel-threshold 2.0` and
  `--eviction-interval 300`. With one P the prefill policy only picks that P.
  For D, a request whose prefix matches more than 80% of what a D has served
  goes to that D, others to the less loaded D. When the two D loads differ by
  more than 2 requests and the larger is more than twice the smaller, every
  request goes to the less loaded D. The router's prefix trees are trimmed
  every 300 s.

## Setup

Start a container on each node with
[`atom/mesh/scripts/docker_start.sh`](../atom/mesh/scripts/docker_start.sh)
(host network, privileged, RDMA libraries mounted), as in
[pd_disaggregation_guide.md](pd_disaggregation_guide.md#setup). All commands
below run inside the containers.

```bash
# Both nodes
A_IP=<node A IP>          # P, D0, Store masters, router
B_IP=<node B IP>          # D1
MODEL=/models/MiniMax-M3.1-Flash-Quark-MXFP4   # same path on both nodes
NUMA_EXEC="python3 /app/ATOM/.github/scripts/atomesh/numa_exec.py"   # numactl -N n -m n

export AITER_LOG_LEVEL=WARNING
export MC_NUM_QP_PER_EP=1            # every Mooncake process: owners, masters, P and D
export MC_DISABLE_HIP=1              # Mooncake: no HIP IPC transport between P and D0 on node A
export MOONCAKE_DISABLE_HIP_DMABUF=1 # matches the measured AMD Pensando (ionic) NICs; adjust to yours
export HSA_ENABLE_IPC_MODE_LEGACY=1  # aiter's TP MegaMoE in a host-network container
```

Owners need transparent huge pages. Drop the page cache and compact memory on
both nodes before starting them (the atomesh launcher does this with
`.github/scripts/atomesh/drop_page_cache.py` and `compact_huge_pages.py`).

### Step 1: Mooncake Store

```bash
# Node A: one master per pool (rdma0-rdma3), bound to NUMA 1.
for i in 0 1 2 3; do
  HIP_VISIBLE_DEVICES=-1 $NUMA_EXEC 1 mooncake_master \
    --rpc_port=$((26051 + 100 * i)) --rpc_thread_num=32 \
    --enable_http_metadata_server=true --http_metadata_server_host=$A_IP \
    --http_metadata_server_port=$((26080 + 100 * i)) --metrics_port=$((26090 + 100 * i)) \
    --default_kv_lease_ttl=10000 --eviction_high_watermark_ratio=0.89 --eviction_ratio=0.02 \
    --allocation_strategy=random --memory_allocator=offset --client_ttl=10 \
    > master-rdma$i.log 2>&1 &
done
```

```bash
# owner HOST NUMA POOL GIB PORT: one owner on NIC rdma<POOL>, registered with that pool's master.
owner() {
  HIP_VISIBLE_DEVICES=-1 GLIBC_TUNABLES=glibc.malloc.hugetlb=1 \
  MC_MAX_MR_SIZE=68719476736 MC_TCP_BIND_ADDRESS=$1 \
  $NUMA_EXEC $2 mooncake_client --host=$1 --port=$5 \
    --master_server_address=$A_IP:$((26051 + 100 * $3)) \
    --metadata_server=http://$A_IP:$((26080 + 100 * $3))/metadata \
    --protocol=rdma --device_names=rdma$3 --global_segment_size=$(($4 << 30)) \
    --local_buffer_size=0 --threads=4 > owner-numa$2-rdma$3.log 2>&1 &
}

# Node A: 1408 GiB
for i in 0 1 2 3; do owner $A_IP 0 $i 128 $((26052 + i)); owner $A_IP 1 $i 224 $((26056 + i)); done
# Node B: 1984 GiB
for i in 0 1 2 3; do owner $B_IP 0 $i 272 $((26052 + i)); owner $B_IP 1 $i 224 $((26056 + i)); done
```

### Step 2: Server arguments shared by P and D

```bash
COMMON_ARGS=(
  --model $MODEL --host 0.0.0.0 --trust-remote-code
  --kv_cache_dtype nvfp4 --index-cache-dtype nvfp4 --block-size 128
  --gpu-memory-utilization 0.9 --max-model-len 1048576
  --method dspark --draft-model $MODEL/dspark --num-speculative-tokens 7
  --spec-decode-kv-cache-dtype fp8
  --dspark-config '{"draft_window_state":true}' --state-checkpoint-interval-tokens -1
  --default-chat-template-kwargs '{"thinking_mode":"enabled"}'
  --timeout-keep-alive 900
)
```

### Step 3: Prefill (node A, GPUs 0-3)

```bash
POOLS=$(for i in 0 1 2 3; do
  printf '"rdma%d":{"master":"%s:%d","metadata":"http://%s:%d/metadata"},' \
    $i $A_IP $((26051 + 100 * i)) $A_IP $((26080 + 100 * i)); done)

HIP_VISIBLE_DEVICES=0,1,2,3 \
ATOM_HOST_IP=$A_IP \
VLLM_PP_LAYER_PARTITION=16,16,16,12 \
ATOM_PD_MINIMAX_LANDING=1 ATOM_PD_SEND_PROCESS=1 ATOM_PD_EARLY_HANDOFF=0 \
ATOM_FORCE_ATTN_TRITON=1 ATOM_TOKENIZE_CACHE_MB=2048 \
ATOM_KV_OFFLOAD=mooncake_store \
ATOM_KV_OFFLOAD_EXTRA_CONFIG="{\"mooncake_store.local_hostname\":\"$A_IP\",\"mooncake_store.protocol\":\"rdma\",\"mooncake_store.pools\":{${POOLS%,}}}" \
OFFLOAD_LOAD_WORKERS=2 OFFLOAD_MIN_LOAD_TOKENS=0 \
MC_MAX_MR_SIZE=1073741824 MC_TCP_BIND_ADDRESS=$A_IP \
python3 -m atom.entrypoints.openai_server "${COMMON_ARGS[@]}" \
  --server-port 8010 -tp 1 --pipeline-parallel-size 4 --enforce-eager \
  --max-num-seqs 24 --max-num-batched-tokens 8192 \
  --kv-transfer-config "{\"kv_connector\":\"mooncake\",\"kv_role\":\"kv_producer\",\"proxy_ip\":\"$A_IP\",\"handshake_port\":6301,\"protocol\":\"rdma\"}" \
  2>&1 | tee prefill.log
```

At startup every P worker puts and gets one chunk through its pool; a
misrouted NIC or an unreachable owner fails startup here.

### Step 4: Decode (D0 on node A, D1 on node B, GPUs 4-7)

```bash
D_CUDAGRAPH="[1,2,3,4,5,6,7,8,10,12,14,16,20,24,28,32,40,48,56,64,80,96,112,128,144,160,176,192,208,224,240,256]"
# decode HOST HANDSHAKE_PORT
decode() {
  HIP_VISIBLE_DEVICES=4,5,6,7 \
  ATOM_HOST_IP=$1 \
  ATOM_PD_MINIMAX_LANDING=1 ATOM_TOKENIZE_CACHE_MB=2048 \
  AITER_FLY_AR_PULL_MXFP8=1 \
  python3 -m atom.entrypoints.openai_server "${COMMON_ARGS[@]}" \
    --server-port 8020 -tp 4 --moe-backend mega \
    --max-num-seqs 256 --max-num-batched-tokens 16384 \
    --cudagraph-capture-sizes "$D_CUDAGRAPH" \
    --kv-transfer-config "{\"kv_connector\":\"mooncake\",\"kv_role\":\"kv_consumer\",\"proxy_ip\":\"$1\",\"handshake_port\":$2,\"protocol\":\"rdma\",\"ib_device\":\"rdma4,rdma5,rdma6,rdma7\",\"pd_admission\":{\"enabled\":true,\"max_pending_kv_fraction\":0.15,\"num_reserved_decode_tokens\":512}}" \
    2>&1 | tee decode.log
}

# Node A (D0): P already uses handshake 6301 and the default DP ports there.
ATOM_DP_MASTER_PORT=29700 ATOM_DP_BASE_PORT=29800 decode $A_IP 6305
# Node B (D1)
decode $B_IP 6301
```

D registers its P/D KV on the NICs of GPUs 4-7 (`ib_device`), so P's sends
and the Store traffic on `rdma0`-`rdma3` do not share a NIC with D's receives.

On machines where HIP numbers GPUs differently from `rocm-smi`, select the GPUs
of P and D with `ROCR_VISIBLE_DEVICES` by GPU UUID (`GPU-<hex>` from
`rocm-smi --showuniqueid`) instead of `HIP_VISIBLE_DEVICES`.

### Step 5: Router (node A)

```bash
atomesh launch \
  --host 0.0.0.0 --port 8000 \
  --pd-disaggregation \
  --prefill "http://$A_IP:8010" \
  --decode "http://$A_IP:8020" \
  --decode "http://$B_IP:8020" \
  --policy cache_aware --prefill-policy cache_aware --decode-policy cache_aware \
  --cache-threshold 0.8 --balance-abs-threshold 2 --balance-rel-threshold 2.0 \
  --eviction-interval 300 \
  --backend atom --log-level info \
  --disable-circuit-breaker \
  --prometheus-port 29100
```

## Verify

```bash
curl -sS http://$A_IP:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"'$MODEL'","messages":[{"role":"user","content":"Hello"}],"max_tokens":64,"temperature":0}'
```

Look for these in the logs:

- P: `[pd-send ppK]` lines from the four send processes; no startup refusal
  about early handoff.
- P and D: `draft_window_state=True` in the `Engine kwargs` line.
- P: the Store's startup put/get check passing on every worker.
- D: `moe_backend': 'mega'` in the `Engine kwargs` line and a captured graph
  for every size in `$D_CUDAGRAPH`.

GSM8K through the router:

```bash
lm_eval --model local-chat-completions \
  --model_args "model=$MODEL,base_url=http://$A_IP:8000/v1/chat/completions,num_concurrent=64,max_retries=3,max_gen_toks=16384" \
  --tasks gsm8k --num_fewshot 5 --batch_size 64 \
  --apply_chat_template --fewshot_as_multiturn
```

## Benchmark (AgentX)

The measured runs used aiperf's AgentX scenario against the router, for 3600 s
at concurrency 240, with the same trace and seed on every run. They also
passed `--spec-decode-acceptance-length 4.04` to P and D: a benchmark knob that
forces DSpark's mean acceptance length to 4.04 regardless of the draft's real
agreement. Leave it out for real traffic.

```bash
aiperf profile --scenario agentx --url http://$A_IP:8000 \
  --endpoint /v1/chat/completions --endpoint-type chat --streaming \
  --model $MODEL --tokenizer $MODEL --tokenizer-trust-remote-code \
  --apply-chat-template --max-context-length 1048576 \
  --concurrency 240 --benchmark-duration 3600 --stats-interval 30 --random-seed 42 \
  --failed-request-threshold 0.1 --trajectory-start-min-ratio 0.25 --trajectory-start-max-ratio 0.75 \
  --warmup-requests-per-lane 10 --trace-idle-gap-cap-seconds 300 --warmup-grace-period 1800 \
  --use-server-token-count --no-gpu-telemetry --num-dataset-entries 393 --slice-duration 1.0 \
  --public-dataset semianalysis_cc_traces_weka_062126 \
  --output-artifact-dir ./agentx-c240
```

### Measured results

1 h AgentX at concurrency 240 on 12 GPUs. Throughput is total (input +
output) tokens per second divided by all 12 GPUs, P included.

**These runs were not on ATOM and aiter main alone.** Both builds added the
still-open PRs [ATOM#4070](https://github.com/ROCm/ATOM/pull/4070),
[ATOM#4095](https://github.com/ROCm/ATOM/pull/4095),
[ATOM#3930](https://github.com/ROCm/ATOM/pull/3930) and
[aiter#9320](https://github.com/ROCm/aiter/pull/9320); run B also added
[aiter#8922](https://github.com/ROCm/aiter/pull/8922). None of them has a
setting in this recipe. Main without them has not been measured.

| Run | Nodes | tok/s/GPU | TTFT p50 / p90 | P90 TPOT |
|---|---|---|---|---|
| A | two nodes | 122,114 | 1.03 s / 5.90 s | 6.66 ms |
| B | two other nodes | 119,024 | 1.00 s / 5.92 s | 7.54 ms |

Run B's D1 ran on a node measured to decode about 0.5-0.85 ms per step slower
than other nodes (its D1 generated 12% fewer tokens per second than its D0);
prefill and the P-to-D path measured the same as run A.
