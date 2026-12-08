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
| `placement_policy` | `"naive"` | `naive`, `biased` or `swap` (below). |
| `rebalance_interval` | `3000` | Steps between rebalance attempts. Only steps in which some rank of the migration group prefills count; pure-decode steps do not advance it. |
| `load_window_size` | `1000` | Pure-prefill, non-dummy forward passes whose load the window holds for a decision; decode and mixed passes are not recorded into it. Must be `<= rebalance_interval`. |
| `rebalance_min_balancedness` | `2.0` | Skip a rebalance when the measured balancedness is already at least this. Balancedness is at most about 1, so the default never skips; `0.85`-`0.9` lets balanced layers skip. |
| `rebalance_balancedness_agg` | `"min"` | How per-layer balancedness is aggregated for that gate (`min` / `mean`). |
| `rebalance_layers_per_chunk` | `64` | MoE layers migrated per chunk. |
| `p2p_batch_chunk_size` | `32` | P2P batch size while migrating expert weights. |

`ATOM_EPLB_MAX_REBALANCES` stops rebalancing after that many rebalances and
keeps the placement from then on (see
[environment variables](environment_variables.md#eplb)).

## When it measures and rebalances

- Each MoE layer's router records the tokens routed to each physical slot
  (padding rows route to no slot and are not counted).
- For `naive` and `biased`, the load window takes only pure-prefill passes.
  Decode load does not move the placement. `swap` keeps its own counts (below).
- The rebalance clock advances only on steps where some rank of the group
  prefills, in lockstep on every rank. The first rebalance comes after a
  quarter of `rebalance_interval`, and one whose window holds no load is
  skipped. **A decode-only instance (the D of a P/D pair) never rebalances.**
- A rebalance computes the new placement on every rank alike from all-reduced
  counts, then migrates the moved experts' weights in place (fixed addresses,
  so captured graphs read the new placement) layer by layer between forwards.

## Placement policies

| Policy | What a rebalance does | Needs |
|---|---|---|
| `naive` | Re-places every expert from the window's load (greedy replication plus balanced packing, the DeepSeek reference algorithm). With `num_redundant_experts=0` it permutes the experts. | Any EP layout. |
| `biased` | Like `naive`, but replicates the K hottest experts onto every GPU (K = `num_redundant_experts / GPUs`), trading memory for their cross-GPU traffic. With `num_redundant_experts=0`, K is 0 and it behaves as `naive`. | `num_redundant_experts > 0` to differ from `naive`. |
| `swap` | Makes at most 16 cross-rank expert swaps a layer from the live placement, then re-sorts a moved layer's ranks cold first. It plans on the load since the start (every pure-prefill pass and one pure-decode pass a rank in 8, never decayed), plans only after new prefill load, and freezes the placement for good at the first plan in which no swap gains. It places every EP MoE layer (not a model's `eplb_layer_end`) and does not read `load_window_size` or `rebalance_min_balancedness`. | `num_redundant_experts=0`, `dp_size == ep_size`, the EP group on one host (not checked). |

Memory: redundant slots each hold one more expert's weights; `0` costs nothing.

## Which policy where

| Deployment | Setting | Why |
|---|---|---|
| One node, DP attention over EP, aggregated serving | `naive`, `{"num_redundant_experts":0,"rebalance_interval":512,"load_window_size":128}` | No extra memory; measured +2.5% in the V4.1-Flash case below. |
| Same, stopping on its own | `swap`, `{"num_redundant_experts":0,"rebalance_interval":200}` | Converges early and freezes, no rebalance count to tune; +1.5% P90 interactivity over `naive` at the same interval in the V4.1-Flash case below. With interval 800 it did not converge within a 900 s run. |
| Prefill instance of a P/D pair | same `naive` setting, plus `ATOM_EPLB_MAX_REBALANCES` (the case below used `1`) | Balances on early traffic, then keeps that placement and pays no further migrations. |
| Decode instance of a P/D pair | off | It never rebalances, and placement had no effect on the decode MoE time in the case below. |
| Several nodes, or hot-expert replicas | `naive` or `biased` with `num_redundant_experts > 0` | Replicas spread or copy the hot experts; see the V4-Pro case below. |
| Short or prefill-light runs | any policy with a small `rebalance_interval` (e.g. `200`) | The clock only counts prefill steps; a large interval is never reached. |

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
(experimental decode policies) left the kernel at 177 us a call (trace before and after) and the D step time within run-to-run
noise.
