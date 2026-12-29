# ATOM Distributed Inference Guide

ATOM (AiTer Optimized Model) supports three parallelism strategies for distributed LLM inference on AMD ROCm/HIP GPUs: Tensor Parallelism (TP), Data Parallelism (DP), and Expert Parallelism (EP). These can be combined to scale across multiple GPUs for large model serving.

## Quick Reference

| Parallelism | CLI Flag | Purpose | Communication |
|-------------|----------|---------|---------------|
| Tensor Parallel (TP) | `-tp N` / `--tensor-parallel-size N` | Shard weights across GPUs | NCCL AllReduce |
| Data Parallel (DP) | `-dp N` / `--data-parallel-size N` | Replicate model, split requests | Gloo AllReduce (CPU) |
| Sequence Parallel (SP) | `-sp N` / `--sequence-parallel-size N` | Split each batch's tokens across GPUs (Ulysses; `-tp 1`, `-pp 1`, DP1, no EP / TBO / speculative decoding / KV transfer / RapidServe / image input, MHA with heads divisible across the ranks; validated only on MiniMax-M3 MXFP4 at SP4; KV replication, i.e. fewer KV heads than SP ranks, untested) | NCCL All-to-All, AllGather/ReduceScatter |
| Expert Parallel (EP) | `--enable-expert-parallel` | Distribute MoE experts across GPUs | MORI All-to-All |
| DP Attention | `--enable-dp-attention` | Flatten DP into TP for MoE layers | NCCL AllGather/ReduceScatter |
| Distributed Weight DP (DWDP) | `--enable-dwdp` with `-dp N` | Each DP engine keeps 1/N of every MoE layer's routed experts and copies the rest from its peers before the layer runs; the engines step alone, with no collective in the forward. Needs `--enforce-eager`, `-tp 1`, every engine on one node, gfx950 with MXFP4 experts, and a P/D prefill instance (`kv_role` `kv_producer`, optionally with a dense DSpark drafter) or `ATOM_DWDP_AGGREGATED=1`; `--max-num-batched-tokens` of at least 65536 recommended | CUDA IPC peer copies; Gloo once at startup |

**Common configurations:**

| Model Type | Configuration | Example |
|-----------|---------------|---------|
| Dense (Llama, Qwen3) | TP only | `-tp 8` |
| MoE (Qwen3-235B) | TP + EP | `-tp 8 --enable-expert-parallel` |
| MoE throughput scaling | TP + DP + EP | `-tp 4 -dp 2 --enable-expert-parallel` |
| Dense throughput scaling | TP + DP | `-tp 4 -dp 2` |

## Tensor Parallelism (TP)

Tensor Parallelism shards model weights across GPUs so each GPU holds a slice of every layer. ATOM uses AITER's `init_dist_env()` to initialize NCCL process groups.

### Weight Sharding

ATOM provides parallel linear layer classes in `atom/model_ops/linear.py`:

- **`ColumnParallelLinear`** — splits the output dimension (dim 0) across TP ranks. Each GPU computes a shard of the output independently.
- **`RowParallelLinear`** — splits the input dimension (dim 1) across TP ranks. After the local matmul, an AllReduce across the TP group aggregates partial results.
- **`QKVParallelLinear`** — extends `ColumnParallelLinear` for attention Q/K/V projections. Partitions heads across TP ranks, replicating KV heads when `num_kv_heads < tp_size`.
- **`MergedColumnParallelLinear`** — merges multiple column-parallel outputs (e.g., gate and up projections) into a single weight tensor, sharded along dim 0.
- **`ReplicatedLinear`** — no sharding; weight is replicated on every rank.

### Process Group Initialization

In `init_model_env()` (`atom/model_engine/model_setup.py`, called from `ModelRunner.__init__()`), the distributed environment is set up via AITER:

```python
from aiter import init_dist_env
from aiter.dist.parallel_state import get_tp_group, get_dp_group, get_pp_group

init_dist_env(
    config.tensor_parallel_size,
    rankID=rank,
    backend="nccl",
    distributed_init_method=distributed_init_method,
    data_parallel_size=config.parallel_config.data_parallel_size,
    data_parallel_rank=config.parallel_config.data_parallel_rank,
)
```

After initialization, `get_tp_group()`, `get_dp_group()`, and `get_pp_group()` provide the respective process groups for collective operations.

### AllReduce

The AllReduce happens inside `LinearBase.forward()` when `tp_dim == 1` (row-parallel):

```python
if self.tp_dim == 1 and self.tp_size > 1 and self.reduce_results:
    y = get_tp_group().all_reduce(y, ca_fp8_quant=False)
```

### Configuration

- `Config.tensor_parallel_size` (int, default `1`): Number of TP ranks. Must satisfy `1 <= tensor_parallel_size <= 8`.
- CLI: `--tensor-parallel-size N` or `-tp N`

## Data Parallelism (DP)

Data Parallelism runs multiple independent engine replicas, each handling a subset of incoming requests. DP is coordinated at the scheduling level rather than the model level — each DP rank has its own `EngineCore`, scheduler, and model runner.

### Architecture

When `data_parallel_size > 1`, `EngineCore.run_engine()` instantiates a `DPEngineCoreProc` instead of a plain `EngineCore`. The exception is `--enable-dwdp`: its engines never run a collective together, so each is a plain `EngineCore` that steps on its own (`dp_lockstep` in `atom/model_engine/capabilities.py`).

```python
# atom/model_engine/engine_core.py (simplified)
@staticmethod
def run_engine(config, input_address, output_address):
    # data_parallel_size > 1, except under --enable-dwdp
    if dp_lockstep(config):
        engine = DPEngineCoreProc(config, input_address, output_address)
    else:
        engine = EngineCore(config, input_address, output_address)
    engine.busy_loop()
```

### DP Process Group Initialization

`DPEngineCoreProc._init_data_parallel()` creates a Gloo-based process group for CPU-side coordination:

```python
def _init_data_parallel(self, config):
    dp_rank = config.parallel_config.data_parallel_rank
    dp_size = config.parallel_config.data_parallel_size
    local_dp_rank = config.parallel_config.data_parallel_rank_local

    assert dp_size > 1
    assert local_dp_rank is not None

    self.dp_rank = dp_rank
    self.dp_group = config.parallel_config.stateless_init_dp_group()
```

The `stateless_init_dp_group()` method (in `ParallelConfig`) calls `stateless_init_torch_distributed_process_group()` with the `gloo` backend, creating an isolated process group that does not interfere with the NCCL TP group.

### Synchronized busy loop

The DP busy loop overrides the base `EngineCore.busy_loop()` to synchronize state across DP ranks: every round by default, every N paired rounds after a busy sync with `ATOM_DP_SYNC_INTERVAL` (see [DP state sync interval](#dp-state-sync-interval)). The `_sync_dp_state()` method packs eight signals into an int64 tensor and performs a single `AllReduce(MAX)`:

```python
# State synced: [has_unfinished, shutdown, held, hidden, decoding, ready_id, -ready_id, expired]
state_tensor = torch.tensor(
    [
        int(local_has_unfinished),
        int(local_shutdown),
        int(local_held),
        int(local_hidden),  # ATOM_DP_IDLE_WHEN_BLOCKED: work the vote left out
        int(local_decoding),  # Scheduler.has_running_decode()
        ready_id,  # dp_sync command id when held and ready, else 0
        -ready_id,
        dp_id if slot and time.time() >= slot[2]["deadline"] else 0,
    ],
    dtype=torch.int64, device="cpu",
)
torch.distributed.all_reduce(
    state_tensor, op=torch.distributed.ReduceOp.MAX, group=self.dp_group
)
```

This ensures:
- **All ranks run a step together**: when any rank has unfinished work, every rank steps, an idle one with a dummy batch. The step's phase and padded shape are agreed per step by `ForwardMode.decide`.
- **Graceful shutdown**: all ranks must agree before exiting.
- **One hold holds the group**: a rank paused, offloaded or fenced for a weight sync holds every rank, so their forwards stay paired.
- **The group's decodes are visible to every rank**: `dp_group_decoding` is set when any rank has a running decode, so a rank that would delay its next forward (the offload load-wait hold, `ATOM_OFFLOAD_LOAD_WAIT_HOLD`) does not add to a peer's ITL.

### Dummy batch execution

When a DP rank has no real work but other ranks do, it executes dummy batches to participate in collective operations:

- **`_execute_dummy_batch()`** — runs `ModelRunner.dummy_execution`, a batch with no request, through the model, triggering AllReduce and MORI collectives so other ranks are not blocked. `ForwardMode.decide` gives it the group's phase (prefill when any peer prefills) and its width: the group's `running_bs` / `running_tokens` on a decode or a token-graph prefill, one running token on a ragged step (two under TBO, so it splits). Its rows have batch id -1, slot -1 and position 0. It runs everything its peers run, the LM head included (its collective under the DP-sharded head), and samples nothing: `postprocess` cuts the head output (the logits, or the greedy ids under `ATOM_DP_LM_HEAD_MODE=argmax`) to its zero scheduled rows. A pass where no rank has a request runs nothing: the busy loop skips it (every round by default; with `ATOM_DP_SYNC_INTERVAL=N`, up to N-1 dummy rounds still run after a drain, see [DP state sync interval](#dp-state-sync-interval)). A step that reaches the runner with no rank scheduling a request (requests exist but none could be scheduled) runs the same way on every rank, at the smallest captured `running_bs` (one request with none captured).
- **Yielding a decode** — With separate prefill/decode scheduling and recorded prefill token graphs, a decode-only rank runs a dummy batch when the group prefill delayer admits a peer's prefill (`Scheduler._should_yield_decode_to_group_prefill`). Its dummy brings back the tokens its last decode sampled (deferred output), which `_execute_dummy_batch` postprocesses like any step's whenever the rank has running requests. With mixed scheduling, a decode-only rank runs its own decode alongside the prefilling peer. When the group replays a prefill graph, `ForwardMode._pad_to_token_graph` pads every rank to the same bucket.

### Device assignment

When DP is enabled on a single node, each DP rank uses a different set of GPUs. `init_model_env()` (`atom/model_engine/model_setup.py`) takes the device from `local_device_index()` (`atom/config.py`):

```python
local_device_rank = local_device_index(config, rank)
device = torch.device(f"cuda:{local_device_rank}")
```

With DP and TP only, that is `dp_rank_local * tensor_parallel_size + rank`. For example, with DP=2 and TP=4:
- DP rank 0: GPUs 0, 1, 2, 3
- DP rank 1: GPUs 4, 5, 6, 7

### DPMetadata

The `DPMetadata` dataclass (in `atom/utils/forward_context.py`) tracks token distribution across DP ranks for padding and collective operations:

```python
@dataclass(frozen=True)
class DPMetadata:
    running_tokens_per_dp_rank: np.ndarray   # [dp_size] int32: the rows each rank's forward runs
    # max_tokens_across_dp / get_sizes_across_dp() are read off it
```

`set_forward_context` takes `running_tokens_per_dp_rank` as a required argument, wraps it in `DPMetadata` when DP is on (not under `--enable-dwdp`, whose forwards are DP 1: `forward_dp_size`), and mirrors it onto `context.running_tokens_across_dp` as Python ints. The engine's table is one `[dp_size]` numpy buffer the runner owns: `ForwardMode.decide` settles it in place each step from the scheduled tokens exchanged in the step's one DP sync (a padding prefill rank raised to its token-graph bucket, every rank set to the group height on a unified step), and the capture loops fill the same buffer. A caller that knows only its own count uses `DPMetadata.gather_running_tokens(parallel_config, running_tokens)`, one AllReduce on the DP CPU group (skipped for a group of one):

```python
table = np.zeros(dp_size, dtype=np.int32)
table[dp_rank] = running_tokens
dist.all_reduce(torch.from_numpy(table), group=get_dp_group().cpu_group)
```

### CoreManager (DP orchestration)

`CoreManager` (in `atom/model_engine/engine_core_mgr.py`) manages multiple DP engine processes:

1. For each DP rank, it creates a `Config` copy with the appropriate `data_parallel_rank` and `data_parallel_rank_local`.
2. Launches each `EngineCore` in a separate `multiprocessing.Process`.
3. Uses ZMQ (ROUTER/DEALER) sockets for input distribution and ZMQ (PUSH/PULL) for output collection.
4. Distributes incoming requests across DP ranks via a configurable load-balancing strategy (see [DP request load balancing](#dp-request-load-balancing)).
5. Waits for READY signals from all ranks before accepting requests.

When `enable_dp_attention` is set, `CoreManager` flattens TP into DP:

```python
if config.enable_dp_attention:
    self.local_engine_count = config.tensor_parallel_size * config.parallel_config.data_parallel_size
    config.parallel_config.data_parallel_size = self.local_engine_count
    config.tensor_parallel_size = 1
```

### DP request load balancing

Because the DP busy loop is **lockstep** (all ranks `AllReduce` `has_unfinished`
every round by default, see [DP state sync interval](#dp-state-sync-interval), and an idle rank runs `_execute_dummy_batch()` when any other rank is
busy), an unbalanced request distribution directly wastes GPU: the step time is
bounded by the busiest rank while lighter ranks burn cycles on dummy batches.
`CoreManager` therefore routes each request to the *least-loaded* rank rather
than blindly rotating.

The strategy is selected with `--dp-load-balance` (`Config.dp_load_balance`):

| Strategy | Signal | Selection |
|----------|--------|-----------|
| `round_robin` | none | Load-agnostic rotation (`cursor % n`). |
| `least_requests` **(default)** | in-flight request count, then prompt-token load | `argmin((num_in_flight_reqs, in_flight_prompt_tokens))` — request count is primary; ties broken by the lighter prompt-token load, then the rotation cursor. |
| `least_tokens` | combined token load per rank | `argmin(sum_prompt_tokens + ATOM_DP_LB_REQ_EQUIV * num_reqs)`. |
| `share_cache` | prefill each rank reports it has left, in-flight requests, this request's own work and tier load | Needs an offload tier every rank shares (`mooncake_store`, `lmcache_mp`, `umbp_pool` with `share_ratio` 0 on one node) or a pool the ranks share (`umbp_pool` with `share_ratio` above 0). Default: `argmin(rank_backlog + (prompt - shared_prefix_hit) + ATOM_DP_LB_REQ_EQUIV * num_reqs)` (`SharedWorkPlacement`). Opt-in with `--dp-share-cache-lockstep`, for a loading Mooncake Store (`kv_role` `offload` or `kv_both`) on an aggregated engine: the lockstep step time the request adds, i.e. rise of the smooth max of `rank_backlog` by `prompt - shared_prefix_hit`, rise of the smooth max of `num_reqs` by one, plus its own wait (tier load and the prefill queued on that rank) shared by the in-flight requests (`LockstepCostPlacement`). See below. |
| `prefix_spread` | prompt-prefix location, queued prefill per rank | Keep a request on the rank holding its prefix unless that rank has over `2 x ATOM_DP_PREFIX_IDLE_TOKENS` queued prefill and another has under `ATOM_DP_PREFIX_IDLE_TOKENS`; then move it there (it loads the prefix from the offload tier). New prefixes: `least_tokens`. See below. |

`least_requests` (the default) keeps the number of in-flight requests even
across ranks — the dominant lever for DP-lockstep efficiency (equal request
counts keep ranks in prefill/decode phase). When ranks are tied on request
count (the common case under saturation), it breaks the tie by the lighter
in-flight prompt-token load, so pending prefill work is packed evenly across the
equal-request ranks. `least_tokens`
additionally weights by prompt-token load across *all* ranks, mirroring production guidance from the
[DeepSeek-V3/R1 inference system](https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md)
(prefill balances on input-token count, decode balances on request count) the `ATOM_DP_LB_REQ_EQUIV` request-equivalent term captures
decode-slot pressure. It helps most with heterogeneous prompt lengths under
moderate load; with uniform-length requests it degenerates to `least_requests`.
All strategies break ties with a round-robin cursor.

`share_cache` is for deployments whose offload tier is shared by every DP
rank (one Mooncake Store, one LMCache MP server, or a pool the ranks share
such as `umbp_pool`). Any rank can then load a prefix another rank computed,
so a request's prefill work does not depend on where it lands. Two rules
can place it:

- **Default, every tier and engine**: the backlog rule `SharedWorkPlacement`
  (below).
- **Opt-in `--dp-share-cache-lockstep`, loading Mooncake Store, aggregated
  engine** (a `mooncake_store` connector with `kv_role` `offload` or
  `kv_both`, alone or inside `multi`, on an engine that is not a P/D prefill
  or decode engine): the lockstep step time the request adds
  (`LockstepCostPlacement`, below). Its constants were fitted on
  DeepSeek-V4.1-Flash DEP8 with a shared Mooncake Store (the tier load cost
  is that model's KV bytes per token); other models are unvalidated. With the
  flag set, any other tier (`lmcache_mp`, a `umbp_pool` shared pool, a
  Mooncake Store that only saves beside another loading tier, ...) and P/D
  engines still use the backlog rule. `share_cache.LOCKSTEP_TIERS` lists the
  tiers the lockstep rule applies to.

Both rules share the request cost and rank backlog below:

- **Request cost**: the common compressed prefix index in
  `atom/model_engine/dp_routing/prefix_spread.py` retains exact complete-block
  matches and producer ownership for both `prefix_spread` and `share_cache`.
  `share_cache` adds its work score through a placement adapter; it does not
  maintain a second sampled index. A rank receives credit for its local
  prefix and for the completed remote prefix that the shared offload tier can
  load, using the same chunk alignment and `OFFLOAD_MIN_LOAD_TOKENS` contract
  as `prefix_spread`. For a model with per-request state, both count only as
  far as a resume restores the state (the paragraph "A model whose
  per-request state is the request's history" below). An in-flight producer
  only credits its own rank. The history is a hint rather than proof of a
  completed publication or current residency. Admission reports actual
  reuse. A smaller hit invalidates the target's stale suffix and its
  remote-tier hint, while preserving other ranks' confirmed local prefixes
  and active producers. The request that recomputes the suffix becomes its
  producer, and `atom:dp_share_cache_stale` counts the correction.
- **Rank backlog**: each DP engine core reports `(requests ingested, prefill
  tokens left)` when it changed, at most every 10 ms
  (`EngineCoreRequestType.PREFILL_BACKLOG`). The reuse reports above go on
  their own (`DP_REUSE`), queued ahead of the request's first output.
  A started request counts `prompt - num_cached_tokens`, so HBM hits and
  finished chunks shrink it as they happen. A tier load is credited at its
  planned boundary as soon as the request parks, while the load is still in
  flight; if the load fails, the credit reverts to the HBM hit. A request not
  yet allocated counts the router's estimate. The CoreManager adds the
  charges of requests sent after the rank's last report.
- **Lockstep placement** (`LockstepCostPlacement` in
  `dp_routing/share_cache.py`; `--dp-share-cache-lockstep`, loading Mooncake
  Store on an aggregated engine only): DP ranks step together, so a step lasts as long as its busiest rank. Each rank
  is scored in milliseconds of group step time: the rise of the smooth max of
  the ranks' prefill backlogs when the request's cost there is added, the rise
  of the smooth max of in-flight requests by one times the decode steps a
  request lives, and the request's own wait before its prefill -- its tier
  load plus the prefill already queued on that rank -- spread over the
  in-flight requests. Both balance terms follow the busiest rank: a placement
  that does not raise it costs almost nothing, so ranks well below it are not
  pulled level with each other, and a request stays on the rank holding its
  prefix in HBM unless that rank is near the busiest or the queue there costs
  it more than loading the prefix elsewhere. Ties go to the prefix owner,
  then round-robin. `ATOM_DP_LB_REQ_EQUIV` is not read by this rule; it still
  weighs in-flight requests in the backlog rule below.
- **Backlog placement** (`SharedWorkPlacement`): `argmin(rank_backlog +
  (prompt - shared_prefix_hit) + ATOM_DP_LB_REQ_EQUIV * num_reqs)`, ties to
  the prefix owner, then round-robin. The default. With
  `--dp-share-cache-lockstep` it is still used for every tier other than a
  loading Mooncake Store (`lmcache_mp`, `umbp_pool`, ...), whose load
  bandwidth and HBM-hit behaviour the lockstep constants were not fitted on,
  and on a prefill or decode engine of a P/D deployment (a `mooncake` / `moriio`
  connector with `kv_role` `kv_producer` or `kv_consumer`, directly or inside
  `multi`), even with a Mooncake Store: such an engine does not run both the
  prefill and the decode of a request, which the lockstep costs assume. An
  offload tier's own `kv_role` does not make an engine P/D.

With a Mooncake Store, `share_cache` likewise refuses distinct per-NIC
`mooncake_store.pools` pairs (see the `prefix_spread` section below); aliases
that all name one master/metadata pair are accepted.

It needs `--enable_prefix_caching` and `ATOM_FRONTEND_PREFIX_HASH=1`, and is
mutually exclusive with `ATOM_DP_SESSION_AFFINITY=1`. With a Mooncake Store
or `umbp_pool` at `share_ratio` 0, `OFFLOAD_MIN_LOAD_TOKENS` defaults to 512. Its UMBP server is a
per-node server, so shared-prefix routing with it is refused when DP spans
nodes. With `lmcache_mp` set
`OFFLOAD_MIN_LOAD_TOKENS` and `OFFLOAD_MIN_SAVE_TOKENS` low yourself (e.g.
256-1024), so the tier holds what HBM holds.

**`prefix_spread`.** The router remembers which ranks ran each prompt prefix (every complete block in the frontend prompt block-hash chain) and keeps a request on its prefix's rank, unless another rank has under `ATOM_DP_PREFIX_IDLE_TOKENS` queued prefill and a free request slot (about to idle) while the prefix's rank has over twice that, or has every request slot taken. Then the request goes to an idle rank, chosen by queued prefill -- with more than two ranks, among those within `ATOM_DP_PREFIX_IDLE_TOKENS / 2` of the least queued, the one holding the most of its prefix, or, for a model whose state a resume restores only part of the way, the one credited the most (the prefix-resume paragraph below) -- and loads the prefix from the offload tier. While both ranks have queued prefill a move adds no capacity under lockstep DP, so the request stays. New prefixes go to the lightest rank (`least_tokens` score). A request whose prefix source is still prefilling stays on the prefix's rank to reuse it from HBM unless that rank is backlogged and another is idle; then it moves and is credited what the target holds plus the longest part of the prefix some request already finished prefilling on any rank (which the tier can load); the rest of its prompt is charged as prefill. If the source leaves before finishing its prefill, the parts it was computing go to the earliest request still waiting on them on that rank, which is charged for recomputing them; with no such request they are forgotten. Another rank's part of the prefix counts as a local hit only once its source finished prefilling it. A load threshold applies to the missing transferable prefix beyond the target's local hit, after chunk alignment, rather than to the prompt length or prefix indexing. If that difference is below `OFFLOAD_MIN_LOAD_TOKENS`, the request still goes to the selected idle rank, reuses its local prefix and recomputes the remainder. Prompts shorter than 4096 tokens participate in prefix routing whenever they contain complete hash blocks. The index stores compressed intervals of consecutive chained hashes, retaining exact complete-block prefix lengths without one dictionary entry per block. Its unique-edge token budget is `PrefixSpreadRouter.CAP` tokens (a class attribute); active producer intervals are pinned and can exceed this history budget until their requests finish. Past the budget, finished history is shed oldest interval first. An overage of at most an eighth of that interval (at least one block) is cut from its tail, so a long session keeps its head and its rank, and the interval then queues behind the others; a larger overage, or one that covers the whole interval (a one-block interval is always dropped, never shortened), drops the interval whole, so one placement never takes more eviction passes than whole-interval eviction would. Eviction is therefore only approximately least-recently-used: a hot interval can lose part of its tail while an older one is still held. When a request finishes its prefill, the intervals along its chain that are finished, held by the same ranks in the same recency order and have no other child are merged back; so a session that keeps extending its own history stays a few intervals rather than one more per turn. Intervals that were split by a request ending mid-interval are merged back only by a later completion along the same chain, not eagerly, and divergent branches stay separate. Active requests keep one continuous prefix dependency record, so history eviction cannot hide a still-prefilling producer from new followers. A moved request is credited its prefix only if an offload tier shared by the DP ranks (`lmcache_mp`, `mooncake_store`, `umbp_pool` at `share_ratio` 0 on one node; not the per-rank `lmcache_offload`), with a role that both saves and loads (`offload`, `kv_both`), can load it (at least `OFFLOAD_MIN_LOAD_TOKENS`); otherwise only its local part. Needs `--enable_prefix_caching` and `ATOM_FRONTEND_PREFIX_HASH=1`, and excludes `ATOM_DP_SESSION_AFFINITY` (startup fails otherwise); bypasses the offline backpressure dispatch. Tuning: `ATOM_DP_PREFIX_IDLE_TOKENS` (default 32768).

The compressed prefix index stores consecutive chained-hash intervals, retaining exact complete-block matches without a dictionary entry for every hash block. Its history budget counts unique indexed tokens, independent of hash-block granularity; it is not a limit on all router memory. Active producer intervals are pinned so history eviction cannot hide them from new followers. Active request hash chains and dependencies remain until completion, cancellation or reset releases them, and may exceed the history budget.

**Index budget trade-off and how to see it.** The index is bounded (`PrefixSpreadRouter.CAP` tokens of unique intervals; how many hash blocks that is depends on the hash block size, which is `block_size` times the DCP size), and over that budget the router sheds finished history oldest interval first, shortening an interval from its tail when the overage is small. To see whether it runs, read `atom:dp_prefix_index_events_total` (or the Python dict `LLMEngine.get_metrics_statistics()["dp_router"]["prefix_index"]`; there is no HTTP JSON endpoint for it): `tail_trim` and `leaf_evict` both 0 and `atom:dp_prefix_index_tokens` well under `CAP` mean the trade-off never applied. Nonzero counters mean old history was shed, not that hot prefixes were lost -- cold one-shot history is shed the same way; a rising `tail_trim` / `leaf_evict` rate together with a falling `atom:dp_prefix_route_total{decision="owner"}` share and `atom:dp_prefix_moved_tokens_total` is the pattern to look into. `blocked` rising means the index is still over budget after eviction ran out of evictable history: what is left is still-prefilling history and the finished ancestors of it, which cannot be shed while they have children. If it matters, raise `PrefixSpreadRouter.CAP` (there is no environment variable).

With one routable engine, pipeline parallelism or RapidServe, `prefix_spread` and `share_cache` have no effect and their routing requirements are not enforced. LMCache MP requires the configured chunk to match the server when this router is active; PAGE-only single-engine runs use the server's chunk. Native-state transfers retain their own chunk-matching requirement.

When `prefix_spread` or `share_cache` is active, Mooncake Store must expose one shared `(master, metadata)` pair to all DP ranks. Per-NIC aliases in `mooncake_store.pools` are accepted only when every alias names that same pair. Distinct per-NIC pools are rejected at router startup because a worker can load only from its selected NIC's pool; a scheduler lookup across pools does not make those prefixes transferable. A set `mooncake_store.session_migrate_margin` with `kv_role` `offload` or `kv_both` has the same requirement and refuses distinct pools at startup under any routing policy: a moved session loads its history from the pool its new rank reads (with another role the margin is ignored, with a warning). Distinct pools remain available when neither router is active and no such margin is set.

Choose `OFFLOAD_MIN_LOAD_TOKENS` for the model and backend. It measures the aligned missing prefix, so an owner with 16384 tokens and an idle target with 13312 tokens still sends the request to the target when the 3072-token difference is below the minimum; the target recomputes that difference. A warmed Qwen3-0.6B DP2/TP1 LMCache MP probe on MI355X, with a 512-token chunk and 13312 local tokens, favored recomputation at an 8192-token difference (median TTFT 102.2 ms versus 134.7 ms with loading), was near break-even at 12288, and favored loading at 16384 (150.6 ms versus 198.2 ms). Each arm used four samples. For that configuration, 16384 is a conservative minimum; it is not a measured default for other models, backends or decode load. Include restoration, replay and prefill scheduling in the comparison, rather than timing the copy alone.

For Mooncake Store, routing and the connector share `mooncake_store.chunk_tokens`: only complete chunks beyond the local prefix are credited, and the minimum load applies to that aligned remainder. An unaligned head and tail remain prefill work. The index records execution history, not current HBM residency or completed Store publication. Admission performs an authoritative lookup and falls back to recomputation on a miss; placement estimates and `dp_prefix_moved_tokens` can still overestimate cache reuse after eviction or while a save is pending.

A model whose per-request state is the request's history (Kimi-K3's KDA, Qwen GDN, DeepSeek-V4 without bounded replay) resumes a cached prefix, local or loaded, only at a state checkpoint. Each engine reports at READY what its `BlockManager` needs for that (`BlockManager.prefix_resume`), and both routers credit by it (`OffloadTierProfile.with_prefix_resume`), as does session affinity (`ATOM_DP_SESSION_AFFINITY`, a returning session and one following a prefix owner) through the local-hit rule below, and a session moved off a crowded owner (`mooncake_store.session_migrate_margin`) through the tier rule too. Every rank must report the same, or startup fails. With checkpointing off (`--state-checkpoint-interval-tokens` resolving to 0) no prefix a rank holds is credited, and no tier load either unless the state is rebuilt on the load (a DSpark draft window on the Store, credited up to the ring's length before the prompt's end, where that lies past the rank's own HBM hit); `prefix_spread` placement still keeps a request on its prefix's rank, so without such a rebuild prefer `least_tokens` there (`share_cache` then places by backlog and requests in flight). Otherwise a hit, local or loaded, is credited up to its producer's prompt-end anchor: the hit backed off by the anchor's step-back (a hash block, or the largest of the widest state class's successor room, `min_final_prefill_rows` and `ATOM_STATE_CHECKPOINT_END_MARGIN`, plus a readable forward's midstep snap) and floored to the anchor grid (a local hit only once it reaches one grid step: the engine leaves an anchor under one step on its hash block; a tier load always needs whole chunks). The anchor grid is the one the engine floors anchors to: a Store state tier's chunk, or with `ATOM_SCHED_ANCHOR_TIER_CHUNK=1` the LMCache MP server's. A tier whose chunk grid the anchors are still off (LMCache MP without that switch, which saves a state image only at a chunk boundary holding a checkpoint) never stores an anchor, so its credit floors to the interval rung, and to nothing with `--state-checkpoint-interval-tokens -1`. With checkpointing on, a rebuilt state's tier credit is the larger of the anchor bound and the rebuild bound; its local credit follows the checkpoint rules. A replayed state (DeepSeek-V4.1's replay state transfer, DeepSeek-V4's bounded replay) needs no checkpoint, but its prefill starts below the hit (`BlockManager.replay_start`): a hash block, or `state_replay_tokens`, is taken off every hit, local or loaded. A bounded replay's tier load brings KV alone and is refused at an HBM hit off the chunk grid of a tier that keeps the hit (LMCache MP): such a rank is credited its own hit less the replay. Known gap: a hit that ends where two prompts diverge (a shared system prompt fanned out), not where a prompt ended, has no anchor and can still be over-credited.

For V4.1, use the [native Mooncake Store recipe](../recipes/DeepSeek-V4.1-Prefix-Spread-Store.md)
to recover shared PAGEs without LMCache MP. Local HBM hits remain local. V4.1
needs bounded replay on the Store (the default; refused at startup without it);
this does not enable other hybrid models that require an independent state tier.
The final recipe uses a configurable 4096-token minimum, an unmeasured policy
cutoff rather than a measured optimum. It permits the 6144-token load that was
slower than recomputation in the measured idle case; use 8192 if prioritizing
that measured idle-case latency. The recipe bounds both waiting-queue
coalescing and running partial-prefill coalescing. A queue-age bound alone
does not limit a partial request already in the running list. Its measured
latency results and configuration limits are recorded in the recipe.


When `ATOM_DP_SESSION_AFFINITY=1`, session routing adds a cache-locality layer
above the configured fallback strategy. A new correlation/session ID is placed
on the rank minimizing
`estimated_uncached_prefill_tokens + ATOM_DP_LB_REQ_EQUIV * in_flight_requests`;
rendezvous hashing only breaks exact ties. With
`ATOM_DP_SESSION_PREFIX_OWNER_TOKENS` set (off by default) a new session goes
instead to the rank whose completed prefills cover the longest prefix of its
prompt, where that rank holds enough more of it and is not too loaded
(`docs/environment_variables.md`); for a model whose state resumes only at a
checkpoint or replays below the hit, a prefix counts only up to where a resume
can restore it (see the prefix-resume paragraph above). That owner is then
kept for the life of the process, so a busy owner never causes a later turn to lose its
prefix-cache locality. The exception is a KV connector whose ranks share a pool
and that sets `session_migrate_margin` (`umbp_pool`, or `mooncake_store` as
`mooncake_store.session_migrate_margin`, see the offload README's settings
table): the session's history follows it, so a session may move off a crowded
owner to the emptiest rank. Child correlation IDs are independent sessions and do
not inherit the parent's rank. A later turn is credited the part of the old
prompt the new one still starts with, compared by prompt hash chain (the last
chain of the most recent sessions is kept): when it only grows the old prompt,
that is the old prompt, so only the growth is charged; a compacted or
rewritten prompt is charged what no longer matches, and one whose media cache
seed changed (other images, for example) is charged in full; without chains, a prompt
shorter than the last one counts as rewritten and is credited none. On the
owner, with or without a margin and whatever the connector, that credit is
all; for a state resumed only at a checkpoint, or replayed below the hit, only
the part of it a resume can restore (the prefix-resume paragraph above). A
moved session is charged on its new rank its prompt less an estimate of what
that rank need not prefill: the prefix the rank already holds where the router
knows it (its prefix index, with `ATOM_DP_SESSION_PREFIX_OWNER_TOKENS`), and
that matching history, each up to where a resume can restore it. With
`umbp_pool` all of that history is credited, a routing estimate: only blocks
that reached the shared part of the pool can be copied, and blocks still in the
old owner's private part are recomputed. With `mooncake_store` it is credited
as the Store tier loads it: whole chunks past the rank's own prefix, at least
`OFFLOAD_MIN_LOAD_TOKENS`, and only up to where the load can restore the
request's state, as shared-prefix routing credits a tier hit (with
checkpointing off on a checkpoint-only state, nothing beyond a rebuild on the
load).

The OpenAI server reads the session ID from `X-Dynamo-Session-ID`, falling back
to `X-Correlation-ID`; `X-Dynamo-Parent-Session-ID` is retained for routing
observability. For AIPerf agentic workloads, the normal correlation header is
therefore sufficient. `AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=1`
can also be used when parent-session telemetry is desired.

Bookkeeping is maintained entirely inside `CoreManager` (no engine-core protocol
change): for the load-aware strategies, load is charged on dispatch and released
when a sequence finishes (STREAM `finished` / offline `ADD` output) or is aborted
— all idempotent under `_lb_lock`, since dispatch runs on the request thread and
release on the per-rank output threads. Explicit `data_parallel_rank` hints are
validated up front (a bad hint rejects the whole batch before any charge, so no
partial load leaks) and, when valid, take priority but are still charged so they
participate in balancing. `round_robin` skips this bookkeeping unless session
affinity is enabled, because new-session placement still needs the token-load
counters. An invalid `dp_load_balance` value fails fast at `CoreManager`
construction rather than silently defaulting. `reset_dp_router()` (called at
the start of an offline `generate()` batch) assumes the previous batch has
drained and warns if it is invoked while requests are still charged.

### Configuration

- `ParallelConfig.data_parallel_size` (int, default `1`): Number of DP replicas.
- `ParallelConfig.data_parallel_rank` (int, default `0`): This rank's DP index.
- `ParallelConfig.data_parallel_rank_local` (int, default `None`): Local DP rank on this node.
- `Config.dp_load_balance` (str, default `"least_requests"`): DP routing strategy.
- CLI: `--data-parallel-size N` or `-dp N`; `--dp-load-balance {round_robin,least_requests,least_tokens,prefix_spread,share_cache}`; `--dp-share-cache-lockstep` (opt-in lockstep rule for `share_cache` on a loading Mooncake Store)
- Env: `ATOM_DP_LB_REQ_EQUIV` (int, default `512`): token-equivalent cost of one in-flight request for `least_tokens`, for new-session placement under `ATOM_DP_SESSION_AFFINITY`, and for the `share_cache` backlog rule (`SharedWorkPlacement`: tiers other than a loading Mooncake Store, and P/D engines). The `share_cache` lockstep rule (loading Mooncake Store, aggregated engine) does not read it.
- Env: `ATOM_DP_DISPATCH_DEPTH` (int, default `0`): per-rank in-flight cap for lazy dispatch of an offline batch (`LLMEngine.generate` / `generate_multimodal`). Online API admission is unchanged. While it is positive, that offline routing balances on in-flight request count and ignores `round_robin` and `least_tokens`; init warns when `dp_load_balance` is not `least_requests`. Under `prefix_spread` and `share_cache` the depth is ignored (init warns). A failed send returns the requests to the pending pool. `abort_request` removes a request that has not been sent yet.
- Env: `ATOM_DP_SESSION_AFFINITY` (bool, default `0`): load-place each new
  session once, then keep all later turns on its cache owner; it spills only
  when the KV connector sets `session_migrate_margin` (see above).

## Expert Parallelism (EP)

Expert Parallelism distributes MoE experts across GPUs so that each GPU owns a subset of experts. Tokens are routed to the correct GPU via all-to-all communication.

### FusedMoEParallelConfig

The `FusedMoEParallelConfig` dataclass (in `atom/model_ops/moe.py`) determines how MoE layers are parallelized:

```python
@dataclass
class FusedMoEParallelConfig:
    tp_size: int        # Tensor parallel size (1 when EP is active)
    dp_size: int        # Data parallel size
    ep_size: int        # Expert parallel size
    tp_rank: int
    dp_rank: int
    ep_rank: int
    use_ep: bool        # Whether EP is enabled
    local_ep_size: int  # Number of EP ranks on this node
```

Key properties:

- **`use_all2all_kernels`**: returns `True` when `dp_size > 1 and use_ep and mori is available`. This activates the MORI all-to-all dispatch/combine kernels.
- When EP is enabled, `tp_size` is set to 1 and `ep_size = dp_size * tp_size` (the original TP size). Each device fully owns its assigned experts.

The `FusedMoEParallelConfig.make()` static method constructs the config:

```python
use_ep = dp_size_ * tp_size_ > 1 and parallel_config.enable_expert_parallel

if enable_dp_attention:
    # Flatten DP into TP: effective tp_size = dp_size * tp_size
    tp_size, tp_rank = flatten_tp_across_dp(dp_rank)

if use_ep:
    ep_size = tp_size
    ep_rank = tp_rank
    # Each device owns experts fully -- no intra-expert tensor parallelism
    return FusedMoEParallelConfig(tp_size=1, tp_rank=0, ep_size=ep_size, ...)
```

### Expert distribution

In `FusedMoE.__init__()`, when EP is active, the global experts are partitioned:

```python
if self.use_ep:
    self.local_num_experts, self.expert_map = determine_expert_map(
        ep_size=self.ep_size,
        ep_rank=self.ep_rank,
        global_num_experts=self.global_num_experts,
    )
else:
    self.local_num_experts = self.global_num_experts
    self.expert_map = None
```

Each GPU only loads weights for its assigned experts, reducing per-GPU memory usage proportionally.

### MORI communication

When `use_all2all_kernels` is `True`, the `MoriPrepareAndFinalize` class (in `atom/model_ops/fused_moe/mori_prepare_finalize.py`) handles token routing:

**Dispatch phase** (`prepare()`):
1. Receives input activations, top-k weights, and top-k expert IDs.
2. Calls `self.mori_op.dispatch()` to send each token to the GPU that owns its selected expert.
3. Returns dispatched activations, scales, expert IDs, weights, and per-expert token counts.

```python
(dispatch_a1, dispatch_weights, dispatch_scale, dispatch_ids, dispatch_recv_token_num
) = self.mori_op.dispatch(a1, topk_weights, scale, topk_ids, block_num, warp_per_block)
```

**Combine phase** (`finalize()`):
1. After expert computation, calls `self.mori_op.combine()` to route results back to the originating GPU.
2. Copies the combined result into the output tensor.

```python
result = self.mori_op.combine(fused_expert_output, None, topk_ids, block_num, warp_per_block)[0]
output.copy_(result[:num_token])
```

The block configuration adapts to the batch type: prefill uses `block_num=128, warp_per_block=16`, while decode uses `block_num=64, warp_per_block=4`.

### Configuration

- `Config.enable_expert_parallel` (bool, default `False`): Activates EP for MoE layers.
- `Config.enable_dp_attention` (bool, default `False`): Flattens DP ranks into the TP/EP dimension for MoE, while using per-rank attention for non-MoE layers.
- CLI: `--enable-expert-parallel`, `--enable-dp-attention`

## Environment variables

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `ATOM_DP_RANK` | int | `0` | Data parallel rank index |
| `ATOM_DP_RANK_LOCAL` | int | `0` | Local data parallel rank on this node |
| `ATOM_DP_SIZE` | int | `1` | Total number of data parallel replicas |
| `ATOM_DP_MASTER_IP` | str | `127.0.0.1` | IP address for DP Gloo rendezvous |
| `ATOM_DP_MASTER_PORT` | int | `29500` | Port for DP Gloo rendezvous |
| `ATOM_DP_LB_REQ_EQUIV` | int | `512` | Token-equivalent cost of one in-flight request for the `least_tokens` DP load-balance strategy, new-session placement under `ATOM_DP_SESSION_AFFINITY`, and the `share_cache` backlog rule (the default); not read by the opt-in `share_cache` lockstep rule (`--dp-share-cache-lockstep`) |
| `ATOM_DP_SESSION_AFFINITY` | bool | `0` | Load-place a new session, then keep later turns on its prefix-cache owner (moved off a crowded owner only when the KV connector sets `session_migrate_margin`) |
| ~~`ATOM_ENFORCE_EAGER`~~ | | | Removed. Use CLI flag `--enforce-eager` instead. |
| `ATOM_ENABLE_QK_NORM_ROPE_CACHE_QUANT_FUSION` | bool | `False` | Fuse QK-norm + RoPE + cache quant for Qwen3 dense and MoE models |

Environment variables in `atom/utils/envs.py` are evaluated lazily via `__getattr__`. If `ATOM_DP_SIZE`, `ATOM_DP_RANK`, or `ATOM_DP_RANK_LOCAL` are set in the environment, they override programmatic `ParallelConfig` defaults in `ParallelConfig.__post_init__()`.

**AITER environment variable (not in envs.py):**

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `AITER_QUICK_REDUCE_QUANTIZATION` | str | -- | Set to `INT4` to enable quantized AllReduce for prefill (read by AITER's AllReduce kernel) |

## Multi-GPU deployment examples

### DeepSeek-R1 on 8 GPUs (TP8)

From the project README — a dense MLA model deployed with pure tensor parallelism:

```bash
python -m atom.entrypoints.openai_server \
    --kv_cache_dtype fp8 \
    -tp 8 \
    --model deepseek-ai/DeepSeek-R1
```

### Qwen3-235B-A22B on 8 GPUs (TP8 + EP)

From `recipes/Qwen3-235b.md` — a MoE model with 128 experts, deployed with tensor parallelism and expert parallelism:

```bash
export AITER_QUICK_REDUCE_QUANTIZATION=INT4
export ATOM_ENABLE_QK_NORM_ROPE_CACHE_QUANT_FUSION=1

python -m atom.entrypoints.openai_server \
    --model Qwen/Qwen3-235B-A22B-Instruct-2507-FP8 \
    -tp 8 \
    --kv_cache_dtype fp8 \
    --enable-expert-parallel \
    --max-model-len 16384 \
    --max-num-batched-tokens 20000
```

Tips from the recipe:
- Use FP8 KV cache (`--kv_cache_dtype fp8`) for memory efficiency.
- Quick AllReduce with INT4 quantization reduces prefill TTFT.
- QK-norm + RoPE + cache quant fusion improves Qwen3-MoE kernel performance.

### Kimi-K2-Thinking on 4 GPUs (TP4)

From `recipes/Kimi-K2-Thinking.md` — an MXFP4 MoE model:

```bash
export HIP_VISIBLE_DEVICES=0,1,2,3

python -m atom.entrypoints.openai_server \
    --model amd/Kimi-K2-Thinking-MXFP4 \
    --trust-remote-code \
    -tp 4 \
    --kv_cache_dtype fp8
```

## Combined parallelism strategies

### TP only (dense models)

For dense models like Llama and Qwen3 (non-MoE), use pure tensor parallelism:

```bash
python -m atom.entrypoints.openai_server --model meta-llama/Meta-Llama-3-8B -tp 8
```

All weights are sharded across GPUs. AllReduce collectives synchronize after each `RowParallelLinear`.

### TP + EP (MoE models)

For MoE models, enable expert parallelism so each GPU holds a subset of experts:

```bash
python -m atom.entrypoints.openai_server --model Qwen/Qwen3-235B-A22B-Instruct-2507-FP8 -tp 8 --enable-expert-parallel
```

Dense layers (attention, norms) remain tensor-parallel. MoE layers distribute experts across the `ep_size = tp_size` GPUs. MORI all-to-all routes tokens to the correct expert owner.

### TP + DP (dense throughput)

For throughput scaling with dense models, run multiple DP replicas:

```bash
# On a node with 8 GPUs: 2 replicas, each using 4 GPUs
python -m atom.entrypoints.openai_server --model meta-llama/Meta-Llama-3-8B -tp 4 -dp 2
```

Each DP replica independently processes a subset of requests. The `CoreManager` distributes requests via a configurable load-balancing strategy (`least_requests` by default; see [DP Request Load Balancing](#dp-request-load-balancing)). Device mapping:
- DP rank 0, TP ranks 0-3 --> GPUs 0-3
- DP rank 1, TP ranks 0-3 --> GPUs 4-7

Formula: `local_device_rank = dp_rank_local * tp_size + tp_rank`

### TP + DP + EP (MoE throughput)

For MoE models with DP + EP, the expert parallel dimension spans all `tp_size * dp_size` devices:

```bash
python -m atom.entrypoints.openai_server \
    --model Qwen/Qwen3-235B-A22B-Instruct-2507-FP8 \
    -tp 4 -dp 2 \
    --enable-expert-parallel
```

In this configuration:
- Dense layers: each DP replica has TP=4 for sharding.
- MoE layers: EP size = `dp_size * tp_size = 8`, spreading experts across all 8 GPUs.
- MORI all-to-all crosses DP boundaries to route tokens to the correct expert owner.

### DP attention mode

When `--enable-dp-attention` is set, `CoreManager` flattens the TP dimension into DP:

```python
local_engine_count = tensor_parallel_size * data_parallel_size
data_parallel_size = local_engine_count
tensor_parallel_size = 1
```

This means each GPU runs an independent attention computation (no TP AllReduce for attention), while MoE layers still use the full EP group across all GPUs. This can reduce communication overhead for attention-heavy workloads.

## Source files

| File | Description |
|------|-------------|
| `atom/config.py` | `ParallelConfig`, `Config.tensor_parallel_size`, `enable_expert_parallel`, `enable_dp_attention` |
| `atom/utils/envs.py` | `ATOM_DP_*` environment variables (lazy evaluation) |
| `atom/model_engine/engine_core.py` | `EngineCore`, `DPEngineCoreProc` (DP busy loop, sync, dummy batches) |
| `atom/model_engine/engine_core_mgr.py` | `CoreManager` (multi-process DP orchestration, ZMQ IPC) |
| `atom/model_engine/model_setup.py` | `init_model_env` (`init_dist_env`, device assignment) |
| `atom/model_engine/model_runner.py` | `ModelRunner` (`DPMetadata` usage) |
| `atom/model_engine/arg_utils.py` | `EngineArgs` CLI argument definitions |
| `atom/utils/distributed/utils.py` | `stateless_init_torch_distributed_process_group()` (Gloo PG creation) |
| `atom/utils/forward_context.py` | `DPMetadata`, `ForwardContext` (per-step DP token metadata) |
| `atom/model_ops/linear.py` | `ColumnParallelLinear`, `RowParallelLinear`, `QKVParallelLinear`, `MergedColumnParallelLinear` |
| `atom/model_ops/moe.py` | `FusedMoE`, `FusedMoEParallelConfig` (EP configuration and expert distribution) |
| `atom/model_ops/fused_moe/mori_prepare_finalize.py` | `MoriPrepareAndFinalize` (MORI dispatch/combine for EP) |
| `atom/model_engine/pp_engine_core.py` | Pipeline-parallel stage loops (head / downstream) |
| `atom/distributed/pp_comm.py` | What crosses a PP stage boundary: `_PP_PROXY_KEYS` (`hidden_states`, `residual`, `block_residual`, ...) plus `PP_AUX_KEY` (`pp_aux`) |
| `atom/spec_decode/pp_aux_relay.py` | `PPAuxRelay`: speculative decoding under PP. The drafter lives on the last stage; earlier stages capture the target aux hidden states they own and send them on under `pp_aux` |

---

## 8. Multi-node data parallelism

Global DP ranks may span nodes. The node holding global DP rank 0 is the
**coordinator**: it runs the API server and routes requests to every rank in
the group, so the load balancer stays a single global scheduler rather than one
independent balancer per node. Every other node hosts only its own engines and
connects back.

Multi-node is inferred from the topology — `data_parallel_size_local <
data_parallel_size`, or `data_parallel_rank > 0` (`ParallelConfig.is_multinode_dp`).
There is no enable flag.

### Flags

| Flag | Meaning |
|---|---|
| `--data-parallel-size` / `-dp` | Global DP ranks across all nodes |
| `--data-parallel-size-local` | DP ranks on **this** node (default: the global size) |
| `--data-parallel-rank` | First global rank this node owns |
| `--data-parallel-master-ip` | Coordinator IP |
| `--data-parallel-master-port` | DP rendezvous port |
| `--data-parallel-base-port` | Model-runner rendezvous port |

Each has an `ATOM_DP_*` environment equivalent (`ATOM_DP_SIZE_LOCAL`,
`ATOM_DP_RANK`, …) for launch scripts; explicit flags win.

Set the same nonzero `--data-parallel-base-port` on every node. The coordinator
binds and holds the model-runner TCPStore before spawning workers; all model
runners connect as clients. On a single node, the default `0` lets the OS
allocate the port when the store starts, so there is no probe-and-release gap.

### Example — 2 nodes, 4 DP ranks each, TP2

```bash
# Node 0 (coordinator, 10.0.0.1) — serves the API
python -m atom.entrypoints.openai_server --model <model> -tp 2 \
  --data-parallel-size 8 --data-parallel-size-local 4 --data-parallel-rank 0 \
  --data-parallel-master-ip 10.0.0.1 --data-parallel-master-port 29500 \
  --data-parallel-base-port 29501

# Node 1 — engines only, no API server
python -m atom.entrypoints.openai_server --model <model> -tp 2 \
  --data-parallel-size 8 --data-parallel-size-local 4 --data-parallel-rank 4 \
  --data-parallel-master-ip 10.0.0.1 --data-parallel-master-port 29500 \
  --data-parallel-base-port 29501
```

Node 0 owns global DP ranks 0-3, node 1 owns 4-7. Each node's *local* ranks
start at 0 and index its own GPUs; the global rank identifies the engine within
the whole group. Conflating the two is the classic multi-node bug — global ranks
drive process groups and expert sharding, local ranks drive GPU index, NUMA
binding, and MoRI's `gpu_per_node`.

Collectives between nodes go through RCCL, with MoRI too. Where a node has an
active RDMA NIC its workers therefore keep userptr-backed pinned memory: the NIC
cannot register ATOM's single-node default, which avoids GPU queue evictions
([`HSA_USERPTR_FOR_PAGED_MEM`](environment_variables.md#worker-placement-numa)).
The exception is DeepSeek-V4.1 at TP8 on gfx1250 where its [single-launch
step](../recipes/DeepSeek-V4.1-Flash.md) serves the deployment (DSpark, BF16 KV and FP4
index cache), because an eviction can hang that kernel: ATOM warns, and the
launcher has to set `HSA_USERPTR_FOR_PAGED_MEM=1` and accept that, or keep RCCL
off the NIC (`NCCL_IB_DISABLE=1` or `NCCL_NET=Socket`).

### DP state sync interval

`ATOM_DP_SYNC_INTERVAL=N` reduces CPU Gloo state synchronization to once per
N paired engine rounds after a sync that found unfinished work in the DP
group. It applies to every DP > 1 run, single-node included; pipeline parallel
uses its own stage loops and does not read it, and neither do `--enable-dwdp`
engines, which step alone. A rank with no local batch
completes a dummy step alongside its peers. The default `1` keeps per-round
synchronization; `0` and negative values also mean `1`.

Set the same value on every node before starting the engines. One startup
collective checks the minimum and maximum interval and any invalid input.
Every rank raises on a mismatch, a non-integer value or a value above 16 before
entering the busy loop. Restart to change the interval.

The rounds after such a sync run paired without looking at the group's state,
so once the group drains every rank still runs up to N-1 dummy rounds before
the next sync sees it idle; only then do idle and held phases synchronize every
round. Utility commands are applied on sync rounds, so a command queued just
after a sync can wait through the next N-1 paired rounds. That includes
`abort_request`: an aborted request keeps decoding and holding its KV until
then. This is a bound in engine rounds, not seconds, and includes the time to
finish the current forward. Shutdown is observed on a sync round and still
drains unfinished work before exit. Validate command latency and multi-node
correctness before selecting N.

### Ports

Engine sockets are derived from the DP master port; both ends compute them
independently and must agree. With `base = master_port + 100`, DP rank `r` uses:

| Port | Purpose |
|---|---|
| `base + 3r` | requests (ROUTER/DEALER) |
| `base + 3r + 1` | outputs (PULL/PUSH) |
| `base + 3r + 2` | control — utility commands, abort, shutdown |

All must be reachable from every node, plus the master and base rendezvous
ports. The coordinator binds `0.0.0.0` **without authentication** — run it only
on a trusted cluster fabric.

Mismatched `--data-parallel-master-port` between nodes yields disjoint port
plans and a startup that hangs rather than errors: the coordinator waits
indefinitely for an identity handshake that never arrives.

### Restrictions

- **Multi-node DP + pipeline parallel is rejected** with a `ValueError`. The
  engine-index space folds PP stages into DP ranks and the two mappings are not
  reconciled across nodes.
- PP + DP is separately unsupported (single-node assertion, pre-existing).

## 9. Wide expert parallelism (multi-node EP)

EP spans `dp_size * tp_size` ranks globally, so a multi-node DP run produces a
multi-node EP group automatically. Requirements:

- **Set `--data-parallel-size-local` correctly.** It reaches MoRI as
  `gpu_per_node` via `FusedMoEParallelConfig.local_ep_size`. A wrong value
  describes the wrong node topology to the all-to-all kernels.
- **Choose the all-to-all backend.** MoRI, the default, runs over nodes in the
  ATOMesh DPA16 + EP16 cells, whose launcher sets `MORI_ENABLE_HOST_PROXY=1` on
  every node of such a worker; without that setting it did not get through
  warm-up on two MI355X hosts (see the status below). `--all2all-backend rccl`
  ran on those two hosts. It is experimental, runs without TBO (`--enable-tbo` is
  turned off with a warning) and is refused with `--moe-backend mega`. The FlyDSL
  backend raises on internode.
- Kernel selection follows aiter's shared-memory topology probe
  (`all2all_manager.internode`): `IntraNode` within a node, `InterNodeV1` with
  RDMA across nodes. Both the synchronous prefill handle and the TBO decode path
  read the *same* probe — previously the TBO path inferred it from
  `world_size <= 8`, which reads 2 nodes × 4 GPUs as intra-node and would run
  IntraNode kernels across a boundary with no P2P mapping.

### Status and validation

> **Multi-node DP has run over two hosts with RCCL over RDMA: a dense model
> (Qwen3-8B, DP4), and wide EP with `--all2all-backend rccl` (Qwen3-30B-A3B, DP4).
> The default MoRI path (`InterNodeV1`) did NOT get through warm-up on the same two
> MI355X hosts, where `MORI_ENABLE_HOST_PROXY` was not set. With it set to 1, MoRI
> serves the two-node DPA16 + EP16 workers of the ATOMesh accuracy cells
> (`.github/benchmark/models_atomesh.yaml`).** Validate in your cluster before
> production use.

What *is* verified: single-node behavior is unchanged (global == local, IPC
sockets, coordinator path), and the rank arithmetic, port planning, routing, and
shutdown paths are covered by CPU tests.

`atom/benchmarks/internode_dp_ep_smoke.py` checks that a cross-node DP/EP
process group forms and all-reduces. It does **not** exercise MoRI kernels:

```bash
# On each node, with matching global parameters
python atom/benchmarks/internode_dp_ep_smoke.py \
  --data-parallel-size 2 --data-parallel-size-local 1 \
  --data-parallel-rank <0 or 1> --tensor-parallel-size 1 \
  --data-parallel-master-ip <coordinator-ip>
```

Expect both nodes to report an EP group spanning all global ranks and an
`ep_all_reduce_sum` equal to the sum of those ranks.

## 10. Tensor parallelism across nodes

One TP group may span nodes, for a model too large for one node's GPUs at the
TP size it needs. The node that runs TP rank 0 runs the engine, the API server
and its own ranks' workers; every other node runs only its workers
(`atom/model_engine/tp_multinode.py`). The engine reaches them through the same
broadcast queue and reply channels as local ranks, over TCP, and finds them
through the model-runner TCPStore on `--data-parallel-master-ip` /
`--data-parallel-base-port`.

### Flags

| Flag | Meaning |
|---|---|
| `--tensor-parallel-size-local` | TP ranks on **this** node (default: `-tp`) |
| `--tensor-parallel-rank` | First TP rank this node owns; a multiple of the local size |
| `--data-parallel-master-ip` | Address of the node that runs TP rank 0 |
| `--data-parallel-base-port` | Model-runner rendezvous port, the same nonzero value on every node |

### Example — TP8 over 2 nodes of 4 GPUs

```bash
# Node 0 (10.0.0.1): engine, API server, TP ranks 0-3
python -m atom.entrypoints.openai_server --model <model> -tp 8 \
  --tensor-parallel-size-local 4 --tensor-parallel-rank 0 \
  --data-parallel-master-ip 10.0.0.1 --data-parallel-base-port 29501

# Node 1: TP ranks 4-7 only
python -m atom.entrypoints.openai_server --model <model> -tp 8 \
  --tensor-parallel-size-local 4 --tensor-parallel-rank 4 \
  --data-parallel-master-ip 10.0.0.1 --data-parallel-base-port 29501
```

Start the nodes in either order. Every node must set `AITER_MLA_DECODE_PS1_FLYDSL`
alike; a worker node refuses a mismatch. A failed worker on either side stops
the whole group.

### Timeouts

- `ATOM_MULTINODE_TP_TIMEOUT_S` (1800): startup waits, e.g. a worker node for
  the engine's endpoints and the engine for every remote rank to subscribe.
- `ATOM_MULTINODE_PG_TIMEOUT_S` (7200): floor for the process groups' gloo and
  NCCL timeouts, so a slow node's weight load does not time them out.

### Restrictions

- Rejected with a `ValueError`: DP, `--enable-dp-attention`, PP, prefill
  context parallelism, `--fake-eplb`, RapidServe.
- Mono decode is refused (its peer memory is HIP IPC, which cannot reach another
  node), except DeepSeek-V4.1's single-launch step at TP8 on gfx1250, whose peer
  memory is fabric handles.
- Barrier RPCs are refused (the TP barrier is a local multiprocessing one).
- The custom all-reduce is node-local, so collectives between nodes go through
  RCCL. On gfx950 also set `ATOM_USE_CUSTOM_ALL_GATHER=0`. With an active RDMA
  NIC the workers keep userptr-backed pinned memory; where that single-launch
  step serves the group the launcher has to choose, as in section 8.
