# PD Disaggregation with Mooncake (RDMA)

Prefill-Decode disaggregation splits inference into two stages on separate nodes:
- **Producer** (prefill): runs prompt prefill, pushes KV cache via RDMA
- **Consumer** (decode): receives KV cache, runs autoregressive decode

Routing between clients and the P/D instances is handled by **atomesh**, a
lightweight Rust router that replaces the legacy Python proxy.

## Chunked KV transfer (including PP prefill)

To transfer completed prefill chunks while subsequent chunks compute, add
`"enable_chunked_transfer": true` to the producer's Mooncake
`--kv-transfer-config`. Keep chunked prefill enabled and choose its compute
budget with `--max-num-batched-tokens`. Upgrade the producer, consumer and
atomesh together: atomesh discovers the capability via `/kv_transfer_info`
and submits P/D requests concurrently. The option defaults to `false`.

PP producers use the same option with `--pipeline-parallel-size N`. Each stage
publishes its own completed KV; Decode waits for every stage, and source blocks
remain pinned until all TP/PP readers finish. Existing topology/layout limits
still apply. See [the implementation and CPU verification notes](../docs/pd_chunked_kv_transfer_zh.md).

## A prefill whose decode never comes

A finished prefill keeps its KV pages and its state slot until decode has read
them. When the decode request is gone before it asks (its client or the router
cancelled it), nothing reads them, and enough such requests leave a prefill rank
no state slot to admit with. The producer therefore gives a source back when no
consumer has asked for it for `unpulled_source_timeout_s` seconds (default
`300`; `0` waits for ever), and at once when a write of it failed. Set it in the
producer's Mooncake config: the top level of `--kv-transfer-config` when
`kv_connector` is `mooncake`,

```json
{"kv_connector": "mooncake", "kv_role": "kv_producer", "unpulled_source_timeout_s": 60}
```

and the Mooncake entry of `connectors` under `multi`. The Mooncake connector
reads its own entry only, so the key next to `connectors` is not read and the
default stays in force:

```json
{"kv_connector": "multi", "connectors": [
  {"kv_connector": "mooncake", "kv_role": "kv_producer", "unpulled_source_timeout_s": 60},
  {"kv_connector": "mooncake_store"}
]}
```

The other keys of each entry are left out here.

A decode that asks for a source after it was given back fails its request: its
write request is refused, decode aborts the request, and the prefill is lost.
Without the bound a whole-prompt transfer is served however late decode asks,
so keep the value above the longest time a request may wait between the end of
its prefill and decode's write request. In the DeepSeek-V4.1-Flash P/D runs
that wait is a second or two; once the load had started the longest were 18 s
at concurrency 2048 and 24 s in a run whose prefill tier was degraded (in a
run's first minute a few requests waited up to 73 s). A deployment whose
decode takes minutes to reach a queued request (long generations at full
decode concurrency) should raise it towards the router's request timeout, or
set `0`. Past the bound the prefill rank is also no longer held back by
decode: it has the slot of the request it gave back and admits the next one.

`atom:requests_deferred_free` on the prefill counts the finished requests still
waiting. The bound covers whole-prompt (non-chunked) transfers at PP=1: those
of a prefill that does not hand off early (`ATOM_PD_EARLY_HANDOFF=0`, or a
decode that cannot take it) and is not asked for chunked transfers. A chunked
transfer gives its source back 60 s after it finished with no reader left, and
a PP prefill is not covered.

## Decode admission

Mooncake reserves D's destination KV blocks before P writes them, so a backlog
of pending receives can hold most of D's KV pool while few requests decode.
The opt-in `pd_admission` policy defers a new receive while the receive targets
already pending would exceed a per-rank byte budget, and can keep room free for
the admitted requests to keep decoding. Set it in the consumer's
top-level `--kv-transfer-config`; with `multi`, put it next to `connectors` and
list the Mooncake consumer first:

```json
"pd_admission": {"enabled": true, "max_pending_kv_fraction": 0.15}
```

Each limit applies only when set; with none set, the byte budget defaults to
`max_pending_kv_fraction: 0.15`. Omit a limit to turn it off; `null` is
rejected.

| Option | Meaning |
| --- | --- |
| `max_pending_kv_fraction` | Fraction of each D rank's paged KV pool, converted to bytes at startup. |
| `max_pending_kv_bytes` | Bytes per D rank, instead of a fraction. |
| `num_reserved_decode_tokens` | Decode tokens kept free for each admitted request to grow by, for example `512`. A new receive is deferred if, after it takes its blocks, the free pool could not grow every receiving, ready and running request and itself by that many tokens, each capped by what it may still generate but never below what a P/D receive's first decode takes. Reusable cached blocks count as free, and a local prefix hit on a block another request holds takes nothing. That first decode appends the first token and `num_speculative_tokens` verify slots, then needs room for one decode step past them: `2 × (num_speculative_tokens + 1)` tokens with speculative decoding, 2 without. Startup rejects a smaller value. |

The byte budget charges the blocks Mooncake writes: a local prefix hit is
charged only on a full transfer (offset 0). Whole-prompt and chunked receives
share the budget. A request
holds its credit until its first local forward; preemption, a failed receive
and a cancelled one (once its writes drain) return it. With nothing pending,
one request may exceed the byte budget, so long prompts are not starved. The
decode reserve covers every admitted request, including one past its first
forward, so it holds while any request runs on D; only an idle D admits below
it. Falling below it defers admission only and never preempts. Both limits
apply to Mooncake P/D receives only: a request parked for a tier or replay KV
load through an offload connector is not checked, and holds its blocks outside
the reserve until its load lands and it runs. D must have PP=1, DCP=1, PCP=1,
SP=1 and a single paged KV pool. Metrics are listed under `atom:pd_admission_*`
in the [metrics guide](../docs/metrics_guide.md#scheduler).

## Producer state transfer slots

A producer of a KDA/GDN model (Kimi-K3, Qwen3-Next) holds a
finished request's state slots until the decode takes its KV, which can fill
P's state pool and block new prefills when D is full. Set the key in a MoRIIO
producer's top-level `--kv-transfer-config`:

| Option | Meaning |
| --- | --- |
| `state_transfer_slots` | State slots per rank kept past the live ones. A finished request's state moves to one and its live slots return to admission. Each costs one state slot's bytes from the KV budget. Only a MoRIIO producer of a KDA/GDN model, as the only connector, uses them; set anywhere else, the key sizes nothing and logs a warning. A non-negative integer; default `0`. |

See the [scheduling guide](../docs/scheduling_kv_cache_guide.md#pd-producer-state-transfer-slots).

## Prerequisites

- Two nodes with AMD MI300X GPUs (8 GPUs each for TP=8)
- RDMA network connectivity between nodes (RoCE or InfiniBand)
- Docker installed on both nodes
- Producer and consumer should be in the **same network partition** for best accuracy

## Setup

### 1. Pull Docker Image

Pre-built images include ATOM, Mooncake, atomesh, and all RDMA dependencies:

```bash
docker pull rocm/atom-dev:latest
```

### 2. Start Container

On **each node**, use the provided script which auto-detects the RDMA NIC type
(bnxt/ionic/mlx5) and mounts the correct host ibverbs provider libraries:

```bash
DOCKER_IMAGE=rocm/atom-dev:latest bash atom/mesh/scripts/docker_start.sh
```

Then enter the container:

```bash
docker exec -it atom_mesh bash
```

All remaining commands are run **inside the container**.

## RDMA rails and HCA registration

By default, each Mooncake worker registers GPU memory on its GPU-local HCA.
Keep this default when the producer and consumer use matching, mutually
reachable rails, as in a two-node deployment with same-index GPU rank mapping.

For cross-rail transfers, such as prefill on physical GPUs `0,1` and decode on
`4,5` on a rail-separated fabric, enable alternate HCA registration on the
**decode** workers. Add these fields to the consumer's Mooncake
`--kv-transfer-config`:

```json
{
  "kv_role": "kv_consumer",
  "kv_connector": "mooncake",
  "handshake_port": 6301,
  "ib_enable_alternate_hca": true,
  "ib_hca_count": 8
}
```

Set `MC_ENABLE_DEST_DEVICE_AFFINITY=1` in both server environments before
starting them, as shown below. It lets the Mooncake initiator select a
destination HCA reachable from its local rail. The router does not register
GPU memory and does not need this setting.

- `ib_enable_alternate_hca` defaults to `false`. When enabled, ATOM keeps the
  GPU-local HCA first and adds available HCAs from indices `0` through
  `ib_hca_count - 1`, skipping missing devices and duplicates.
- `ib_hca_count` defaults to `8` and must be positive when automatic alternate
  HCA selection is enabled. It is an index range to scan, not a guarantee that
  eight HCAs will be selected. The scan checks `rdmaN`, then `ionic_N`, for
  each index. Other names, such as `mlx5_N`, are not scanned, so on those nodes
  alternate-HCA mode adds nothing to the GPU-local HCA.
- The GPU-local HCA is the ACTIVE HCA sharing the GPU's PCIe switch in sysfs,
  found from the PCI address of the GPU the rank drives, so `*_VISIBLE_DEVICES`
  masks need no mapping. It is not `rdma<GPU index>`: HIP numbers GPUs in KFD
  order, not PCI order (HIP GPU 0 of an MI355X node can be bus `0x75`, behind
  `rdma3`). Where the topology names no single ACTIVE HCA behind the GPU's
  switch, or the closest one is closer to another GPU (the GPU's own HCA is
  down or missing), startup fails and asks for `ib_device` rather than taking
  another GPU's HCA.
- An explicit `ib_device` in the connector config, or
  `ATOM_MOONCAKE_IB_DEVICE` in the environment, overrides automatic selection.
  Comma-separated lists are trimmed and deduplicated; the first device is used
  for RDMA-local IP selection. Use device names and a GPU/HCA mapping appropriate
  to your fabric.
- Alternate registration requires GPU memory to be registrable on the selected
  HCAs. It does not fix driver-level GPU memory registration failures.
  `protocol: "tcp"` bypasses RDMA device selection entirely.

## Quick Start

### Step 1: Start Producer (prefill node)

```bash
AITER_LOG_LEVEL=WARNING \
MC_ENABLE_DEST_DEVICE_AFFINITY=1 \
python -m atom.entrypoints.openai_server \
  --model /data/models/DeepSeek-R1/ \
  --kv_cache_dtype fp8 \
  -tp 8 \
  --server-port 8010 \
  --kv-transfer-config '{
    "kv_role": "kv_producer",
    "kv_connector": "mooncake",
    "handshake_port": 6301
  }' \
  2>&1 | tee producer.log
```

### Step 2: Start Consumer (decode node)

```bash
AITER_LOG_LEVEL=WARNING \
MC_ENABLE_DEST_DEVICE_AFFINITY=1 \
python -m atom.entrypoints.openai_server \
  --model /data/models/DeepSeek-R1/ \
  --kv_cache_dtype fp8 \
  -tp 8 \
  --server-port 8020 \
  --kv-transfer-config '{
    "kv_role": "kv_consumer",
    "kv_connector": "mooncake",
    "handshake_port": 6301
  }' \
  2>&1 | tee consumer.log
```

### Step 3: Start Router (atomesh)

Once both servers are healthy, start the atomesh router on either node:

```bash
export PREFILL_IP=<prefill-node-ip>
export DECODE_IP=<decode-node-ip>

atomesh launch \
    --host 0.0.0.0 --port 8000 \
    --pd-disaggregation \
    --prefill "http://${PREFILL_IP}:8010" \
    --decode  "http://${DECODE_IP}:8020" \
    --policy random \
    --backend atom \
    --log-level info \
    --disable-health-check \
    --disable-circuit-breaker
```

Send requests to the router at `http://<router-ip>:8000`.

## DeepSeek V4-Pro

V4-Pro requires additional env vars for its hash-routed MoE to work correctly in PD mode.

### Step 1: Start Producer (prefill node)

```bash
export LOCAL_IP=<this-node-ip>

AITER_BF16_FP8_MOE_BOUND=0 \
ATOM_MOE_GU_ITLV=1 \
AITER_LOG_LEVEL=WARNING \
MC_ENABLE_DEST_DEVICE_AFFINITY=1 \
python -m atom.entrypoints.openai_server \
  --model /data/models/DeepSeek-V4-Pro/ \
  --kv_cache_dtype fp8 \
  -tp 8 \
  --server-port 8010 \
  --kv-transfer-config '{
    "kv_role": "kv_producer",
    "kv_connector": "mooncake",
    "handshake_port": 6301
  }' \
  2>&1 | tee producer.log
```

### Step 2: Start Consumer (decode node)

```bash
AITER_BF16_FP8_MOE_BOUND=0 \
ATOM_MOE_GU_ITLV=1 \
AITER_LOG_LEVEL=WARNING \
MC_ENABLE_DEST_DEVICE_AFFINITY=1 \
python -m atom.entrypoints.openai_server \
  --model /data/models/DeepSeek-V4-Pro/ \
  --kv_cache_dtype fp8 \
  -tp 8 \
  --server-port 8020 \
  --kv-transfer-config '{
    "kv_role": "kv_consumer",
    "kv_connector": "mooncake",
    "handshake_port": 6301
  }' \
  2>&1 | tee consumer.log
```

### Step 3: Start Router (atomesh)

```bash
export PREFILL_IP=<prefill-node-ip>
export DECODE_IP=<decode-node-ip>

atomesh launch \
    --host 0.0.0.0 --port 8000 \
    --pd-disaggregation \
    --prefill "http://${PREFILL_IP}:8010" \
    --decode  "http://${DECODE_IP}:8020" \
    --policy random \
    --backend atom \
    --log-level info \
    --disable-health-check \
    --disable-circuit-breaker
```

V4-specific env vars:
- `AITER_BF16_FP8_MOE_BOUND=0` — disables the BF16↔FP8 MoE boundary optimization (required for PD correctness)
- `ATOM_MOE_GU_ITLV=1` — enables MoE gate-up interleaving for V4's hash-routed expert selection

## DeepSeek V4.1-Flash

V4.1 hands each request's PAGE units (main KV + index planes) plus its whole
STATE slot to the decode node: every layer's window ring (including the
decoder's bounded-replay tail and the DSpark context layers), the compressor
rings and the cursor, written straight into the consumer's slot. Mooncake and
standalone MoRIIO over the scale-up fabric (`"moriio_backend": "fabric"`, equal
TP on prefill and decode, and `"moriio_mode": "write"` on the consumer; RDMA
MoRIIO and `multi` with MoRIIO are refused) are admitted, and `kv_role` must be
explicit on both sides. Prefill and decode must run the same model and spec
config (DSpark widens the rings): on Mooncake, the consumer validates the
peer's PAGE/SLOT layout on first contact; on MoRIIO fabric write mode, the
producer (`MoRIIOFabricConnector._execute_handshake`) validates the peer's
descriptor, vPOD, and PAGE/SLOT layout on first contact and caches an
incompatible or RDMA peer for `ATOM_MORIIO_HANDSHAKE_TIMEOUT_S` (default 300 s)
so consecutive requests refuse without re-handshaking before anything is
written, while a peer restarted with a fixed config on the same host:port can
recover once the window expires. An RDMA producer facing a fabric consumer
still handshakes, fails the write with a `ValueError` on missing RDMA
descriptors, forgets the peer, and retries on subsequent requests.

Both Mooncake and MoRIIO fabric consumers ask the producer to write only after
their own device has finished everything already launched (all models): with
deferred output the step after a request's last one is still running and writes
the slot and blocks it just freed, and an RDMA or fabric copy into them is
ordered against no stream. Measured on DeepSeek-V4-Flash 1P1D over Mooncake
(gsm8k, each received slot compared with what the producer sent): 33 of 1231
transfers arrived partly overwritten without the wait, 0 of 1225 with it.
Mooncake polls per-request stream events off the engine loop
(`_record_write_fence` / `_post_queued_write_requests`); MoRIIO fabric records
one event per step on the runner's stream in `start_load_kv`
(`record_stream_fence` / `MoRIIOFabricConnector._start_gated_recvs`, leaving
RDMA MoRIIO consumers unchanged) and dispatches each queued batch of `WRITE_REQ`
messages once it completes.

Validated 1P1D setups:
- **Mooncake (RDMA):** each side one TP2 instance on MI355X,
  DeepSeek-V4.1-Flash-1017, bf16 KV, fp4 index, decoder and encoder SWA bounded
  replay on, DSpark 5.
- **MoRIIO fabric (UALoE):** two MI455X nodes, each side one DEP4 instance
  (TP1 DP4 EP4, `-tp 4 --enable-dp-attention --enable-expert-parallel`),
  DeepSeek-V4.1-Flash, fp4 KV, fp4 index, CUDA graphs (`--level 0` with
  `--cudagraph-capture-sizes`), `ATOM_MORI_V2=1`, DSpark 5 (`--method dspark
  --num-speculative-tokens 5`), `ATOM_ENGRAM_UVA=0` (uses host Engram gather to
  skip memfd page-locking during accuracy validation; not required by MoRIIO
  fabric), decoder and encoder SWA bounded replay on, GSM8K 3-shot 0.9227
  strict / 0.9227 flexible (± 0.0074). Producer uses
  `{"kv_role": "kv_producer", "kv_connector": "moriio", "moriio_backend": "fabric", "handshake_port": 7301}`
  and consumer uses
  `{"kv_role": "kv_consumer", "kv_connector": "moriio", "moriio_backend": "fabric", "moriio_mode": "write", "handshake_port": 7301}`.

### Step 1: Start Producer (prefill node)

```bash
export LOCAL_IP=<this-node-ip>
export MODEL=/data/models/DeepSeek-V4.1-Flash-1017

HIP_VISIBLE_DEVICES=0,1 \
ATOM_HOST_IP=$LOCAL_IP MC_GID_INDEX=1 ATOM_MOONCAKE_MATCHED_RAILS=auto \
NCCL_IB_DISABLE=1 MOONCAKE_DISABLE_HIP_DMABUF=0 \
ATOM_DISABLE_MMAP=true AITER_LOG_LEVEL=WARNING OMP_NUM_THREADS=4 \
python -m atom.entrypoints.openai_server \
  --model $MODEL --trust-remote-code -tp 2 --server-port 8010 \
  --kv_cache_dtype bf16 --index-cache-dtype fp4 --gpu-memory-utilization 0.7 \
  --max-num-seqs 128 --max-num-batched-tokens 16384 --attn-prefill-chunk-size 16384 \
  --enable_prefix_caching --block-size 16 --state-checkpoint-interval-tokens 8192 \
  --level 3 --cudagraph-mode FULL \
  --cudagraph-capture-sizes '[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,24,32,48,64,128]' \
  --method dspark --num-speculative-tokens 5 --tool-call-parser dsml_v41 \
  --kv-transfer-config "{\"kv_role\": \"kv_producer\", \"kv_connector\": \"mooncake\", \"proxy_ip\": \"$LOCAL_IP\", \"handshake_port\": 6301, \"protocol\": \"rdma\"}" \
  2>&1 | tee producer.log
```

### Step 2: Start Consumer (decode node)

Same command with `--server-port 8020` and `"kv_role": "kv_consumer"`
(`proxy_ip` is the decode node's own IP).

### Step 3: Start Router (atomesh)

```bash
atomesh launch --host 0.0.0.0 --port 8000 --pd-disaggregation \
  --prefill "http://${PREFILL_IP}:8010" --decode "http://${DECODE_IP}:8020" \
  --prefill-policy round_robin --decode-policy round_robin \
  --atom-pd-rank-mapping-policy none --backend atom --model-path $MODEL \
  --disable-circuit-breaker --request-timeout-secs 1800
```

V4.1 notes:
- `MOONCAKE_DISABLE_HIP_DMABUF=0`: on clusters where `ibv_reg_mr` on GPU memory
  fails (`RDMA context setup failed: fork compatibility: Invalid argument`,
  then `Mooncake register_memory failed`), register through HIP dma-buf.
- `--gpu-memory-utilization 0.7` matches the Crusoe MI355X limit noted in
  [the V4 PD recipe](DeepSeek-V4-Agentic-PD-Max.md); it also sizes the
  producer's prefix cache, which is what limits a single producer under
  high concurrency (at c128 its hit rate fell to 6–18% from eviction; at c32
  it held 97–98%). Raise it where the cluster allows, or add producers.
- With `--method dspark`, startup can spend a long time in inductor on a
  fallback-op log line; `ATOM_DSPARK_DISABLE_COMPILE=1` runs the draft eager.

Measured (1P1D TP2+TP2 vs single-node TP2, AgentX c32, 900 s, synthetic
AL 3.51):

| | 1P1D | Single-node TP2 |
|---|---|---|
| TTFT p50 / p90 / p99 | 0.44 / 1.14 / 4.14 s | 0.30 / 0.72 / 2.65 s |
| ITL p50 / p90 | 5.2 / 6.4 ms | 7.0 / 11.1 ms |
| Output throughput | 1,615 tok/s | 1,473 tok/s |
| gsm8k 3-shot (DSpark 5, real acceptance) | 0.923 | 0.930 |

---

## Single-Node PD: NUMA Binding

When prefill and decode run on the **same** node — each a separate process pinned
to a GPU subset via `HIP_VISIBLE_DEVICES` — bind every worker's CPU threads
(especially mooncake's native RDMA threads) and its memory to the GPU's **local
NUMA node**. On a 2-socket box this removes the cross-socket GPU launch bubbles
that otherwise dominate prefill.

### Mechanism

`ATOM_NUMA_BIND` runs at the top of `AsyncIOProc.__init__` — before any large
allocation or native (mooncake) thread spawn — calling `sched_setaffinity` on
every thread of the worker + libnuma `numa_set_preferred`. Later threads
inherit the mask and Linux first-touch lands memory on the local node. See `atom/utils/numa_utils.py` and
`atom/model_engine/async_proc.py`. This replaces hand-rolled `taskset` / the old
NUMA-blind `ATOM_CPU_AFFINITY` linear slice.

### Env vars

| Variable | Default | Meaning |
|---|---|---|
| `ATOM_NUMA_BIND` | `1` (on) | Master switch; `=0` disables binding |
| `ATOM_NUMA_NODE` | empty (auto) | Explicit node id(s) by local GPU index; empty = the node of the GPU's PCI address (sysfs) |

A failed bind warns and leaves the worker unbound.

### Check the topology first

```bash
# HIP GPU index (under this shell's HIP_VISIBLE_DEVICES) -> PCI address -> NUMA node
python -c "
from atom.utils.numa_utils import pci_numa_node
from atom.utils.pci_topology import gpu_pci_bdf
import torch
for i in range(torch.cuda.device_count()):
    print(i, gpu_pci_bdf(i), 'node', pci_numa_node(gpu_pci_bdf(i)))"
# cpus per node
for n in /sys/devices/system/node/node*/cpulist; do echo "$n: $(cat $n)"; done
```

HIP numbers GPUs in KFD order, not in PCI order (`rocm-smi`, `/sys/class/drm`),
so read the node by HIP index as above, not from a PCI-sorted card list.
Example (an 8-GPU MI355X box): HIP 0–3 are buses 0x75, 0x05, 0x65, 0x15, all on
node 0; HIP 4–7 are 0xF5, 0x85, 0xE5, 0x95, all on node 1.

### Per-process configuration

Set a single node id per process (it broadcasts to all `tp` ranks in that
process):

| Process | `HIP_VISIBLE_DEVICES` | node | Config |
|---|---|---|---|
| prefill #1 | `0,1` | 0 | `ATOM_NUMA_BIND=1 ATOM_NUMA_NODE="0"` |
| prefill #2 | `2,3` | 0 | `ATOM_NUMA_BIND=1 ATOM_NUMA_NODE="0"` |
| decode #1 | `4,5` | 1 | `ATOM_NUMA_BIND=1 ATOM_NUMA_NODE="1"` |
| decode #2 | `6,7` | 1 | `ATOM_NUMA_BIND=1 ATOM_NUMA_NODE="1"` |

```bash
export ATOM_NUMA_BIND=1
export ATOM_NUMA_NODE="0"          # node of this process's GPUs
export HIP_VISIBLE_DEVICES=0,1
python -m atom.entrypoints.openai_server ... -tp 2 ...
```

### Full launch scripts (1P1D example)

Set `NODE_IP` to this node's address. Prefill is the `kv_producer`, decode the
`kv_consumer`; they coordinate through mooncake on the shared `handshake_port`.

The decode example enables alternate HCA registration for the cross-rail
GPU `0,1` → GPU `4,5` layout described in
[RDMA rails and HCA registration](#rdma-rails-and-hca-registration).
If the GPU-local HCAs are already mutually reachable, omit
`ib_enable_alternate_hca` and `ib_hca_count` to keep local-only registration.
NUMA binding controls CPU and memory locality; it does not select RDMA rails.

**Prefill (GPU 0,1 → node 0):**

```bash
export NODE_IP=<this-node-ip>

export ATOM_NUMA_BIND=1
export ATOM_NUMA_NODE="0"
export ATOM_ENABLE_QK_NORM_ROPE_CACHE_QUANT_FUSION=1
export HIP_VISIBLE_DEVICES=0,1
export MC_ENABLE_DEST_DEVICE_AFFINITY=1
export PYTHONUNBUFFERED=1
export ATOM_HOST_IP=${NODE_IP}
export LD_LIBRARY_PATH=/opt/venv/lib/python3.10/site-packages/mooncake:/opt/rocm/lib:${LD_LIBRARY_PATH:-}
export ATOM_DISABLE_MMAP=true
rm -rf /root/.cache/atom/* 2>/dev/null || true

python3 -m atom.entrypoints.openai_server \
    --model /data/models/MiniMax-M2.7/ \
    --host 0.0.0.0 --server-port 8010 \
    --trust-remote-code \
    -tp 2 \
    --kv_cache_dtype fp8 \
    --gpu-memory-utilization 0.75 \
    --kv-transfer-config '{"kv_role":"kv_producer","kv_connector":"mooncake","handshake_port":6301}'
```

**Decode (GPU 4,5 → node 1):**

```bash
export NODE_IP=<this-node-ip>

export ATOM_NUMA_BIND=1
export ATOM_NUMA_NODE="1"
export ATOM_ENABLE_QK_NORM_ROPE_CACHE_QUANT_FUSION=1
export HIP_VISIBLE_DEVICES=4,5
export MC_ENABLE_DEST_DEVICE_AFFINITY=1
export PYTHONUNBUFFERED=1
export ATOM_HOST_IP=${NODE_IP}
export LD_LIBRARY_PATH=/opt/venv/lib/python3.10/site-packages/mooncake:/opt/rocm/lib:${LD_LIBRARY_PATH:-}
export ATOM_DISABLE_MMAP=true
rm -rf /root/.cache/atom/* 2>/dev/null || true

python3 -m atom.entrypoints.openai_server \
    --model /data/models/MiniMax-M2.7/ \
    --host 0.0.0.0 --server-port 8020 \
    --trust-remote-code \
    -tp 2 \
    --kv_cache_dtype fp8 \
    --gpu-memory-utilization 0.75 \
    --kv-transfer-config '{"kv_role":"kv_consumer","kv_connector":"mooncake","handshake_port":6301,"ib_enable_alternate_hca":true,"ib_hca_count":8}'
```

**Router (atomesh):**

```bash
atomesh launch \
    --host 0.0.0.0 --port 8000 \
    --pd-disaggregation \
    --prefill "http://${NODE_IP}:8010" \
    --decode  "http://${NODE_IP}:8020" \
    --policy random \
    --backend atom \
    --log-level info \
    --disable-health-check \
    --disable-circuit-breaker
```

> Each process pins to the NUMA node local to its GPUs (`0,1`/`2,3` → node 0;
> `4,5`/`6,7` → node 1). For a 2P1D / 1P2D mesh, bump every deterministic id
> (`server-port`, `handshake_port`) per extra process so they don't collide.
> Send all client requests to the **router** endpoint (`http://<node-ip>:8000`).

### Indexing rule (important under HIP_VISIBLE_DEVICES masking)

- **auto** (no `ATOM_NUMA_NODE`): the node sysfs gives the PCI address HIP
  itself reports for the worker's device (`atom.utils.pci_topology.gpu_pci_bdf`
  -> `/sys/bus/pci/devices/<BDF>/numa_node`). No ordinal is translated, so any
  `HIP_VISIBLE_DEVICES` / `ROCR_VISIBLE_DEVICES` mask is handled. **Prefer
  auto: it is portable and zero-config.** A GPU sysfs reports no node for
  (`-1`) is left unbound.
- **explicit** `ATOM_NUMA_NODE`: indexed by the **process-local GPU index**
  (`0..tp-1`, HIP's numbering under the masks). Write the node(s) of the GPUs
  visible to *this* process, in that order. A single value applies to all
  ranks — convenient when a process's GPUs are all on one node.

### Verify

Each process logs one line per worker:

```
NUMA bind (ModelRunner0/2): gpu=0 -> node 0 (64 cores)
```

`tp2` → 2 lines with the expected node ids. A failure logs
`NUMA bind ... failed ...` — in Docker add `--cap-add SYS_NICE`, or set
`ATOM_NUMA_NODE` explicitly.

### CI / portability

When the target topology is unknown (e.g. a CI runner), set **only**
`ATOM_NUMA_BIND=1` and let auto-detect pick the node per machine — do not
hardcode `ATOM_NUMA_NODE`.

---

## Accuracy Validation

### DeepSeek-R1

### Step 4: Validate Accuracy

Run GSM8K evaluation against the **router** endpoint:

```bash
lm_eval --model local-chat-completions \
  --model_args "model=DeepSeek-R1,base_url=http://${ROUTER_IP}:8000/v1,tokenizer_backend=huggingface,pretrained=/data/models/DeepSeek-R1/" \
  --tasks gsm8k_cot \
  --batch_size 1 \
  --limit 100 \
  --apply_chat_template \
  --fewshot_as_multiturn \
  --predict_only \
  --log_samples \
  --output_path results/ \
  --gen_kwargs "max_tokens=8192,temperature=0.6"
```

Expected accuracy: ~0.95-0.96 (matching non-PD baseline).
```
ewshot: None, batch_size: 1
|Tasks|Version|     Filter     |n-shot|  Metric   |   |Value|   |Stderr|
|-----|------:|----------------|-----:|-----------|---|----:|---|-----:|
|gsm8k|      3|flexible-extract|     5|exact_match|↑  | 0.96|±  | 0.028|
|     |       |strict-match    |     5|exact_match|↑  | 0.96|±  | 0.028|
```
