# EPLB guide

Expert Parallel Load Balancing (EPLB) re-places the routed experts of an
expert-parallel (EP) MoE layer over the EP ranks' physical slots, optionally
replicating hot experts onto extra slots, so that no rank becomes the straggler
the others wait on at the dispatch / combine barrier. This guide covers how
EPLB measures load, when it rebalances, the placement policies, which one to
use where, and measured cases.

## Enabling it

EPLB needs `--enable-expert-parallel`; without EP every expert is sharded over
all ranks and there is nothing to place.

```bash
--enable-expert-parallel --enable-eplb \
--eplb-config '{"num_redundant_experts":0,"placement_policy":"naive","rebalance_interval":512,"load_window_size":128}'
```

`--enable-eplb` (alias `--eplb-enable`) is the switch; `--eplb-config` is one
JSON dict parsed into `EPLBConfig`, and unknown keys fail at startup.

| Key | Default | Meaning |
|---|---|---|
| `num_redundant_experts` | `0` | Extra physical slots a layer for replicas; a multiple of the GPU count. `0` re-places only (no extra memory). |
| `placement_policy` | `"naive"` | `naive`, `biased`, `swap` or `node_swap` (below). |
| `slot_order` | `"none"` | The order of each GPU's slots on top of `naive` or `biased`, MegaMoE only: `none` (the policy's) or `remote_first` (below). Refused with `swap`, `node_swap` and on other MoE backends. |
| `rebalance_interval` | `3000` | Steps between rebalance attempts. Only steps in which some rank of the migration group prefills count; pure-decode steps do not advance it. |
| `load_window_size` | `1000` | Pure-prefill, non-dummy forward passes whose load the window holds for a decision; decode and mixed passes are not recorded into it. Must be `<= rebalance_interval`. |
| `rebalance_min_balancedness` | `2.0` | Skip a rebalance when the measured balancedness is already at least this. Balancedness is at most about 1, so the default never skips; `0.85`-`0.9` lets balanced layers skip. |
| `rebalance_balancedness_agg` | `"min"` | How per-layer balancedness is aggregated for that gate (`min` / `mean`). |
| `rebalance_layers_per_chunk` | `64` | MoE layers migrated per chunk (ignored when `use_async` is `true`, which commits 1 layer per step). |
| `p2p_batch_chunk_size` | `32` | P2P batch size while migrating expert weights (`communicator="rccl"` only). |
| `include_draft_layers` | `false` | Also place the drafter's EP MoE layers (DSpark / MTP draft models only): a second placement with its own load window and count, at the target's rebalance points, by the same gate. A draft placement is a permutation of the draft's experts over the slots it was loaded into (`naive` packing, whatever `placement_policy` says): no redundant slots and no routed shared expert in a draft layer (refused at startup, as are no drafter, a drafter without EP MoE layers, and draft layer ids shared with the target's EPLB layers). Turns DeepSeek-V4.1 mono decode off. |
| `communicator` | `"rccl"` | Weight-migration transport. `rccl`: `batch_isend_irecv` on a dedicated RCCL group of the EP ranks, synchronous only. The others need MoRI installed and allocate their buffers before KV cache sizing, per placement: `mori_cco` one layer (two with `use_async`) plus a 2 MiB granule, `mori_io_fabric` / `mori_io_rdma` two layers (three with `use_async`). When any EPLB layer has IOD-placed experts (the default for MXFP4 MoE on `gfx1250`), `bind_staging` reserves one additional layer of send staging buffers per placement regardless of transport. `mori_cco` copies rows straight into the peers' CCO windows and needs every EP rank in one LSA domain (one node, or one scale-up fabric); `mori_io_fabric` needs fabric-capable GPUs (refused on MI355X); `mori_io_rdma` needs RDMA NICs and keeps one CPU core per rank busy polling its completion queue for the server's lifetime. `symm_mem` takes the first of `mori_cco` -> `mori_io_fabric` -> `mori_io_rdma` every EP rank can build, agreed in lockstep; multi-node EP without one fabric domain lands on `mori_io_rdma`. A failure inside a MoRI collective (`mori_cco` init, window registration, DevComm) fails startup instead of falling back. |
| `use_async` | `false` | Run weight transfers on a background thread/stream with 2-slot ping-pong pipelining and commit in-place on the main thread (1 layer/step). Requires a non-`rccl` communicator. |

Startup refuses a layer EPLB would place, the target's or the draft's, whose
MoE method does not place experts (only the MXFP4 method maps routes to the
placement and records their load; an FP8 or BF16 layer would never be
balanced).

`ATOM_EPLB_MAX_REBALANCES` stops rebalancing after that many rebalances and
keeps the placement from then on (see
[environment variables](environment_variables.md#eplb)). With
`include_draft_layers`, the draft layers keep their own count against the same
limit, and rebalancing stops only once both the target and the draft have
reached it.

Once a placement rebalances no more (that limit, or `swap` finding nothing to
gain), no plan reads its load again, so its routes stop recording it: its
window's fixed-address device flag, which the route kernels read before they
record (captured CUDA graphs follow it), is switched off, and the per-pass
clear and the window commit stop with it. The target and the draft each have
their own flag, so a draft still placing keeps recording after the target is
done. Starting the statistics again (a placement reset or restore) switches
them back on. During an [EP expert load dump](environment_variables.md#ep-expert-load-dump)
the profiler also reads the target's per-pass table. An open window keeps
that table recording even after the placement freezes. EPLB's window commits
and rebalance schedule stay stopped. This uses the existing fused counter
on every placed layer. The header and startup log list unplaced EP layers;
these have no rows in the CSV. When both snapshot buffers are busy the dump
stops for the window, so migrations never wait for the writer. Asynchronous
migrations disable the dump. Without a profiler directory, no dump hooks are
installed.

## When it measures and rebalances

- Each MoE layer's router records the tokens routed to each physical slot
  (padding rows route to no slot and are not counted).
- By default, for `naive` and `biased`, the load window takes only
  pure-prefill passes and decode load does not move the placement. `swap`
  keeps its own counts (below).
- By default the rebalance clock advances only on steps where some rank of
  the group prefills, in lockstep on every rank. The first rebalance comes
  after a quarter of `rebalance_interval`, and one whose window holds no load
  is skipped. A decode-only instance (the D of a P/D pair) then never
  rebalances.
- **Decode load (`ATOM_EPLB_DECODE_STATS=1`)**: every forward in which the DP
  group ran real tokens, decode included, commits each rank's load (an idle
  rank its zero pass) and advances the clock, read off the step's existing DP
  all_gather, so a decode-only instance rebalances too. Dummy forwards
  (warm-up, chunk-size sweep) neither commit nor advance.
  `ATOM_EPLB_DECODE_ARM_TOKENS` / `_FORWARDS` hold the clock until the group
  has run that many real tokens or forwards, then drop the window and start,
  keeping start-up and the load ramp out of the placement. It needs DP
  attention with TP=1 per DP rank and EP over the same ranks, and an
  all-to-all MoE backend (MoRI or `--all2all-backend rccl`) or layers whose
  experts [an extension's launch runs](#layers-an-extensions-launch-runs);
  start-up refuses other layouts. It turns DeepSeek-V4.1 mono decode off (its
  MoE records no load); `include_draft_layers` turns it off as well, with or
  without decode load (the mono draft MoE routes to the draft's experts in load
  order). `ATOM_EPLB_DECODER_LAYERS=1` makes V4.1 with decoder bounded replay
  place its decoder layers too. `swap` still plans only after new prefill
  load, so it does not plan on a decode-only instance. See
  [environment variables](environment_variables.md#eplb).
- A rebalance computes the new placement on every rank alike from all-reduced
  counts (`node_swap`: each layer on one rank, for all ranks), then migrates
  the moved experts' weights in place (fixed addresses, so captured graphs read
  the new placement) layer by layer between forwards.

## Placement policies

| Policy | What a rebalance does | Needs |
|---|---|---|
| `naive` | Re-places every expert from the window's load (greedy replication plus balanced packing, the DeepSeek reference algorithm). With `num_redundant_experts=0` it permutes the experts. | Any EP layout. |
| `biased` | Like `naive`, but replicates the K hottest experts onto every GPU (K = `num_redundant_experts / GPUs`), trading memory for their cross-GPU traffic. With `num_redundant_experts=0`, K is 0 and it behaves as `naive`. | `num_redundant_experts > 0` to differ from `naive`. |
| `swap` | Makes at most 16 cross-rank expert swaps a layer from the live placement, then re-sorts a moved layer's ranks cold first. It plans on the load since the start (every pure-prefill pass and one pure-decode pass a rank in 8, never decayed), plans only after new prefill load, and freezes the placement for good at the first plan in which no swap gains. It places every EP MoE layer (not a model's `eplb_layer_end`) and does not read `load_window_size` or `rebalance_min_balancedness`. | `num_redundant_experts=0`, `dp_size == ep_size`, the EP group on one host (not checked). |
| `node_swap` | Makes `swap`'s greedy swaps, at most 16 a node and layer, between ranks of the same node only. An expert weighs its rows in a forward, averaged over the load window, and the M-tiles they are expected to fill. A layer that would gain next to nothing stays as it is. The policy never stops by itself; a rebalance that moves no layer is not counted. | `num_redundant_experts=0`, `dp_size == ep_size`, `ATOM_EPLB_DECODE_STATS=1`. The EP group may span nodes of the same size (`--data-parallel-size-local`), two GPUs or more each. |

Memory: redundant slots each hold one more expert's weights; `0` costs nothing.

### Layers an extension's launch runs

An [extension](extensions.md) can run a layer's experts by one launch of its
own, which every EP rank joins with its own rows, in place of ATOM's dispatch,
experts and combine. EPLB places such a layer with `node_swap` alone (start-up
refuses the other policies) and needs no all-to-all backend for it. The extension

- calls `atom.model_ops.eplb.own_expert_launch(layer)` before the EPLB runtime
  starts;
- takes the routes of `quant_method.select_experts` (`place_experts` would map
  and count them). A padding row's routes are -1: the launch neither runs nor
  counts them. Where the layout routes the fused shared experts too
  (`layer.expert_layout.shared_is_routed`) they are not among these routes: the
  launch adds them to every row that is no padding, at their logical ids, which
  follow the routed experts', with the weight `layer.shared_expert_weight`, and
  counts them;
- reads the tables of `eplb_route_tables(layer, device)`. The launch puts an
  expert on the slot in its row of `l2p`; with `n` slots a rank, rank `r` holds
  `r * n` to `(r + 1) * n - 1`. While `record_on` is 1 it adds 1 to the slot's
  `load` for each route, once over the group. The tables keep their addresses and
  change only between forwards, so a captured launch follows them;
- reads in place the weights EPLB moves: the layer's own, or those that
  `quant_method.get_eplb_weight_views` returns;
- answers `quant_method.decode_m_tile` with the rows of an expert that share one
  read of its weights. Without an answer `node_swap` balances rows only.

In a step the launch does not take, ATOM's path runs the experts and counts the
routes once over the group too.

### Slot order within a GPU

A policy decides which experts a GPU holds and how many replicas each has; the
order of a GPU's slots is free, and AITER's MegaMoEV2 large-input kernel
(gfx950) reads it: a rank sends a destination's rows by their lowest expert
there, and GEMM1 claims the m-tiles in slot order and waits for a claimed
tile's rows. Two things decide the time:

- A hot expert has many m-tiles. Claimed late, they end the GEMMs. At decode
  size, where every row is sent before the GEMMs start, this one decides.
- A GPU that holds a replica sends that expert's rows to itself. An expert with
  a replica on most GPUs so gets its rows from its own GPU alone; in the first
  slots, GEMM1 waits for that one sender while the other GPUs' rows are there.

`"slot_order": "remote_first"` weighs both: it sorts each GPU's slots by
per-replica load times `GPUs / 2` + the GPUs without a replica, most first. An
expert on every GPU counts for a half (two GPUs) to a third (many) of its load.
That a GPU's slot order is worth choosing was first proposed in ROCm/ATOM#4770.

- It wraps `naive` and `biased`: which GPU holds an expert and its replica
  counts stay the policy's (a kept layer keeps its live replica map). The load
  is the plan's own. Only the layers EPLB places are ordered. `swap` keeps its
  own order (a moved layer's ranks cold first) and `node_swap` the slots it
  finds; both refuse the key. A draft placement (`include_draft_layers`) has no
  replicas, and `naive` already writes it in this order.
- Only a MoE method whose kernel reads the order takes the key (MegaMoE,
  `reads_slot_order`); EPLB refuses it at startup on any other.
- Without replicas the order is `naive`'s own, so there it changes nothing.
- Keep `"none"` on an EP8 decode instance. AITER's EP8 decode schedule for
  V4.1-Flash (up to 1024 rows a rank) sends every row before the GEMMs start,
  so there is no sender to wait for, and the order can only put a hot expert
  later than the policy did: +1.7% at 512 rows with `biased` and A4W4 (below).
  Whether to set it is the deployment's choice; ATOM does not decide it
  per launch. With EP2 the order also makes decode sizes faster.
- A layer whose GPUs keep the same experts keeps its live order, so a load
  change moves no expert within a GPU; a layer not yet ordered is ordered
  once, by local copies only (no P2P).

Measured on MI355X with V4.1-Flash, the MoE layer alone (recorded decode
popularity, A4W4 and A8W4, AITER `012376cd0`): the change of the layer's time
from the policy's own order, with bit-identical outputs.

| Placement | EP8, 512-1024 rows a rank | EP8, 1536-8192 | EP2, 512-1024 | EP2, 1536-8192 |
|---|---|---|---|---|
| `naive`, 8 redundant | -0.8% to +0.1% | -0.2% to +0.2% | -1.0% to -8.5% | -8.4% to -11.9% |
| `naive`, 32 redundant | -0.8% to +0.1% | -2.1% to -5.7% | -0.2% to -2.5% | -3.1% to -5.2% |
| `biased`, 8 redundant | -2.5% to +0.1%, but +1.7% at 512 rows with A4W4 | -5.4% to -10.8% | -1.2% to -8.8% | -7.9% to -11.8% |

The 1.7% is a decode size at which `biased`'s own order, its replicated experts
first, is the faster one; the same order costs 5% at 4096 rows. An EP8
decode instance keeps `"none"` (above). A server that also prefills and runs
`biased` has one order for both sizes; use `naive` there, which is not slower
at either.

## Which policy where

| Deployment | Setting | Why |
|---|---|---|
| One node, DP attention over EP, aggregated serving | `naive`, `{"num_redundant_experts":0,"rebalance_interval":512,"load_window_size":128}` | No extra memory; measured +2.5% in the V4.1-Flash case below. |
| Same, stopping on its own | `swap`, `{"num_redundant_experts":0,"rebalance_interval":200,"load_window_size":200}` | Converges early and freezes, no rebalance count to tune; +1.5% P90 interactivity over `naive` at the same interval in the V4.1-Flash case below. With interval 800 it did not converge within a 900 s run. |
| Prefill instance of a P/D pair | `naive`, plus `ATOM_EPLB_MAX_REBALANCES` (the case below used `1`); with MegaMoE and redundant experts `"slot_order":"remote_first"` (measured: P 4 x DEP2, `naive` with 32 redundant experts learned once, A8W4) | Balances on early traffic, then keeps that placement and pays no further migrations. The slot order made that P +1.6% prefill throughput, TTFT P50 -1.8% (see [Slot order within a GPU](#slot-order-within-a-gpu)). |
| Decode instance of a P/D pair | `naive` with redundant experts (the case below: `num_redundant_experts` 8), `ATOM_EPLB_DECODE_STATS=1`, `ATOM_EPLB_MAX_REBALANCES=1` and an arm point | Learns once on serving decode load: +12.0% P90 interactivity and +3.7% throughput in the V4.1-Flash P/D case below. Re-placing without redundant slots had no effect on the D step there. |
| Decode instance whose EP group spans nodes | `node_swap`, `{"placement_policy":"node_swap","rebalance_interval":512,"load_window_size":128,"rebalance_layers_per_chunk":1}`, and `ATOM_EPLB_DECODE_STATS=1` | Follows the decode load with few moves, none across nodes, one layer between two forwards, and no memory for replicas. Not measured. |
| Several nodes, or hot-expert replicas | `naive` or `biased` with `num_redundant_experts > 0` | Replicas spread or copy the hot experts; see the V4-Pro case below. |
| Short or prefill-light runs | any policy with a small `rebalance_interval` (e.g. `200`) | Without decode statistics the clock only counts prefill steps; a large interval is never reached. |

## Cases

### DeepSeek-V4-Pro, prefill throughput (one node)

8xMI355X, EP + DP attention, 8k-in / 1-out, `mnbt=8192`, 128 concurrent:

| `eplb-config` | req/s | vs off |
|---|---|---|
| off | 6.48 | - |
| `{"num_redundant_experts": 0, "placement_policy": "naive"}` | 7.56 | +16.7% |
| `{"num_redundant_experts": 64, "placement_policy": "naive"}` | 8.06 | +24.4% |
| `{"num_redundant_experts": 64, "placement_policy": "biased"}` | 8.68 | +34.0% |

GSM8K 5-shot with 4 rebalances during the eval: 0.956 for each of the three,
matching EPLB off (CI cases `DeepSeek-V4-Pro EPLB r0` / `r64 naive` /
`r64 biased` in [`models_accuracy.json`](../.github/benchmark/models_accuracy.json)).

### DeepSeek-V4.1-Flash, agentic serving (aggregated and P/D)

MI355X, `--moe-backend mega`, DSpark, AgentX trace replay, 900 s, one run each,
total tok/s per GPU:

| Deployment | off | `naive` |
|---|---|---|
| One node DEP8, 512 sessions | 135.1k | 138.5k |
| 1P1D (P DEP4, D DEP8), EPLB on P only, 768 sessions | 116.1k | 121.6k |

`naive` on the P instance ran with `{"load_window_size":128,"rebalance_interval":512}`
and `ATOM_EPLB_MAX_REBALANCES=1`.

### DeepSeek-V4.1-Flash, `swap` vs `naive` (one node)

One MI355X node, DEP8 + DSpark + MegaMoE, AgentX, 512 sessions, 900 s, three
runs an arm interleaved, `num_redundant_experts` 0, `load_window_size` 200:

| `rebalance_interval` | Policy | 1000 / P90 ITL | tok/s per GPU |
|---|---|---|---|
| 200 | `naive` | 148.1 | 310.9k |
| 200 | `swap` | 150.3 | 311.4k |
| 800 | `naive` | 148.1 | 311.0k |
| 800 | `swap` | 146.9 | 310.2k |

At interval 200 `swap` makes about 10 plans and its swaps a plan fall from 332
to 42; at 800 it gets 3 plans, each at the 16-swap cap. Each plan stalls the
group for 0.6-0.8 s of host time.

### DeepSeek-V4.1-Flash, decode instance

The D of the 1P1D case above (768 sessions, about 9 requests a rank). A
single-kernel benchmark of the MegaMoE decode kernel (EP8, 64 rows a rank,
top-6 of 384 experts) gives about 43 us plus about 2.5 us for each 32-row
expert tile of the busiest rank (linear fit; the Zipf row is ~7 us above it):

| Routing | Experts active a rank | Max tiles a rank | Kernel |
|---|---|---|---|
| every rank uses 24 experts | 24 | 24 | 103.8 us |
| every rank uses 48 experts (uniform) | 48 | 48 | 164.1 us |
| rank 0 uses 48, the others 24 | 24-48 | 48 | 161.8 us |
| uniform, rank 0 receives 3x the tokens | 48 | 48 | 167.0 us |
| Zipf 1.0 expert popularity | 43-46 | 55 | 188.8 us |

The busiest rank's tiles set the time and the token split barely matters, but
every rank already activates nearly all of its experts in a step, so moving
experts can only trim the hot experts' extra tiles. In serving, re-placing
experts to balance either the tokens or the active experts of each rank
(experimental decode policies, no redundant experts, without decode statistics)
left the kernel at 177 us a call (trace before and after) and the D step time
within run-to-run noise. That kernel is the decode CUDA graph's MegaMoE
small-input staged route (`megamoe_small_stage1_t32x256x256...fused256`,
`--moe-backend mega`, AITER `7ecd46b07` with 32-row tiles; AITER main now
picks 64-row tiles there), about 53% of D's GPU time.

### DeepSeek-V4.1-Flash, decode instance with decode statistics

MI355X, P/D at 2048 sessions (two DEP4 P, one DEP8 D, 16 GPUs, 3600 s), DSpark;
EPLB on D only, `num_redundant_experts` 8, `ATOM_EPLB_DECODE_STATS=1`, one
rebalance on serving load (#4178):

| | off | D-side EPLB | Change |
|---|---|---|---|
| 1000 / P90 ITL | 83.7 | 93.7 | +12.0% |
| Output tok/s per GPU | 644.3k | 667.9k | +3.7% |
| TTFT mean / P90 | 1,753 / 2,822 ms | 1,792 / 2,877 ms | +2.2% / +1.9% |
| D step at 120-129 rows a rank | 41.3 ms | 37.4 ms | -9% |

Per-layer GPU load max/mean went from 1.6 to 1.0. GSM8K (200 questions, 5-shot,
through the P/D router) was 0.945 off and 0.950 / 0.955 after the D rebalance.
The eight redundant slots cost 1.8% of D's KV blocks. The D-side EPLB arm ran
on ROCm/aiter#9148 (fused MegaMoE routes for redundant layouts), now in AITER main.
