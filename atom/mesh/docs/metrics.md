# ATOMesh Routing Metrics

What the routing decision metrics measure, how to read them when analyzing
routing behavior and benchmark results, and how to collect them. The other
`mesh_*` families are summarized in the
[README](../README.md#prometheus-metrics).

## Contents

- [Collecting](#collecting)
- [Metric reference](#metric-reference)
- [Branches](#branches)
- [Reading the values](#reading-the-values)
- [Example queries](#example-queries)
- [Sample output](#sample-output)

## Collecting

Two endpoints render the same registry:

- the Prometheus exporter, `0.0.0.0:29000` by default (`--prometheus-host`,
  `--prometheus-port`);
- `GET /metrics` on the router port, which returns 503 when the exporter is not
  running.

```bash
curl -s http://<router-host>:<router-port>/metrics \
  | grep -E '^mesh_(route|session|selected_dp_rank)'
```

Values accumulate from router start. Use `rate()` or `increase()` in
Prometheus, or subtract a scrape taken before a benchmark from one taken after
it. A series appears once it has a sample, so a policy or branch that never ran
has no line. `--route-log-sample-rate` logs individual decisions with the same
fields (see [Logging](../README.md#logging)).

Agentic PD CI runs every concurrency level against one router and saves three
files per level under `metrics/` in the run artifact:

- `router-metrics-before.prom`: the router port's `/metrics` just before aiperf
  starts;
- `router-metrics.prom`: the same just after aiperf exits, which still includes
  the earlier levels;
- `router-metrics-delta.prom`: the level's own increase of every counter and
  histogram series, buckets, sums and counts included, computed by
  [`router_metrics_delta.py`](../../../.github/scripts/atomesh/observability/router_metrics_delta.py).

Both snapshots start with a `# scraped_at` line, and the window covers the whole
aiperf run, warmup included. A counter that went down means the router
restarted during the level; the delta then counts from the restart, and its
header says `counter reset: yes`.

## Metric reference

Counters carry the `_total` suffix; histograms expose `_bucket`, `_sum` and
`_count`. `pool` is the worker pool the selection was made in: `regular`
without PD disaggregation, otherwise `prefill` or `decode`. `policy` is one of
`random`, `round_robin`, `power_of_two`, `cache_aware`, `prefix_hash` and
`dp_sticky`.
Decisions are counted per attempt: a PD request adds one per pool, and a retry
adds another. Dispatches count the requests actually sent, so a decode worker
skipped after a failed prefill adds none.

| Metric | Type / unit | Labels | Recorded when |
| --- | --- | --- | --- |
| `mesh_route_branch_total` | Counter, decisions | `pool`, `policy`, `branch` (see [Branches](#branches)) | Every selection, including one in a pool without candidates. |
| `mesh_route_prefix_match_ratio` | Histogram, ratio 0 to 1 | `pool`, `policy` | `cache_aware` branches `affinity` and `relocate`; every `agentic` and `share_cache` branch except `unmatched`; `pull` with `--pull-affinity`, for a prompt it can match (tokens, no media). |
| `mesh_route_selected_worker_active_requests` | Histogram, active requests | `pool`, `policy`, `branch` | Every selection that picks a worker, before the router adds the request (see [below](#selected-workers-active-requests)). |
| `mesh_session_worker_change_total` | Counter, requests | `pool`, `reason`: `rebind`, `expired`, `rebalance`, `rank_mapping` | A `dp_sticky` session request is sent to a different worker (URL and DP rank) than the session's previous request (see [below](#worker-changes)). |
| `mesh_selected_dp_rank_total` | Counter, dispatches | `pool`, `worker` (base URL), `dp_rank` (rank or `none`) | HTTP routers send a request, after DP rank mapping (see [below](#dp-ranks)). |
| `mesh_route_cache_tokens_total` | Counter, tokens | `pool` (`regular` or `prefill`), `kind`: `prompt`, `cached` | HTTP routers; the response reported cached tokens. Any policy (see [below](#router-estimate-and-engine-reported-cached-tokens)). |
| `mesh_route_cache_estimate_tokens_total` | Counter, tokens | `pool`, `kind`: `prompt`, `estimated`, `actual` | The same, when the policy also estimated a hit on the worker the prompt ran on: `cache_aware`, `agentic`, `share_cache`, and `pull` with `--pull-affinity`. |
| `mesh_route_cache_estimate_error_ratio` | Histogram, ratio -1 to 1 | `pool` | Same requests: (estimated - actual) / prompt tokens. |
| `mesh_kv_events_dropped_predictions_total` | Counter, prompts | `model`, `pool` | `--kv-events`: a prompt routed to a worker is left out of the KV index's predictions, as the writer of its partition is behind. The first drop in a partition also logs a warning. |
| `mesh_share_cache_backlog_total` | Counter, selections | `source` | `share_cache` selections by where the workers' prefill backlog came from: `rank` (the ranks' reports, `--share-cache-backlog rank`) or `router` (the router's own record; also while a candidate's report is missing or older than 3 seconds). |
| `mesh_share_cache_rank_backlog_tokens` | Gauge, tokens | `worker`, `part` | With `--share-cache-backlog rank`: the prefill tokens a worker has left as its last selection counted them, `reported` by its rank and `unseen` (charged by the router to requests the rank's report does not count yet). Compare with `mesh_worker_prefill_tokens`, the router's own record. |
| `mesh_share_cache_reuse_reports_total` | Counter, reports | `result` | Prefix reuse reports of the ranks (`ATOM_KV_EVENTS_REUSE=1`) by result: `stale` (less reuse than the placement counted on; the prefix record was corrected), `short` (less, nothing to correct), `met`, `unknown` (no request in flight by that id). |
| `mesh_share_cache_raised_tokens_total` | Counter, tokens | `cause` | Prefill tokens charged to a worker after a placement: `inherited` (the request waited for a prefix whose producer left before prefilling it) or `reuse` (the rank reported less reuse than the placement counted on). |
| `mesh_pull_queue_requests` | Gauge, requests | `model`, `lane` | `pull`: the requests waiting in the router for a prefill worker with room. `lane` is the longest prompt the [lane](pull.md#lanes) holds, in tokens, and `inf` for the last one, the only one without `--pull-lanes`. |
| `mesh_pull_queue_wait_duration_seconds` | Histogram, seconds | `branch`: `pulled`, `window`, `preload` | `pull`: how long a request waited in the queue before a worker took it: a rank that says what it can take (`pulled`) or a worker bounded by the fallback window (`window`), whatever the route branch, or a rank granted it ahead of its room with [`--pull-preload`](pull.md#preload) (`preload`). A request that left the queue without a worker records none. |
| `mesh_pull_preload_requests` | Gauge, requests | `worker` (url@rank) | `pull` with [`--pull-preload`](pull.md#preload): the requests granted to the worker ahead of its room that it has not started to prefill. |
| `mesh_pull_reuse_reports_total` | Counter, reports | `result` | `pull` with [`--pull-affinity`](pull.md#affinity): the prefix reuse reports of the ranks (`ATOM_KV_EVENTS_REUSE=1`) by result: `stale` (less reuse than the grant counted on; the prefix record was corrected), `short` (less, with nothing to correct), `met` (at least as much), `unknown` (no granted request in flight by that id). |
| `mesh_pull_reuse_tokens_total` | Counter, tokens | `branch`, `kind`: `estimated`, `actual` | `pull` with `--pull-affinity`: for the requests whose rank reported its reuse, the reuse the grant counted on (`estimated`) and the reuse reported (`actual`), by the grant's branch. |
| `mesh_pull_raised_tokens_total` | Counter, tokens | `cause` | `pull` with `--pull-affinity`: prefill tokens charged to a worker after a grant: `inherited` (the request waited for a prefix whose producer left before prefilling it), `reuse` (the rank reported less reuse than the grant counted on). |
| `mesh_pull_rank_tokens` | Gauge, tokens | `worker` (base URL), `dp_rank`, `part` | `pull`: a prefill rank's figures as last read on its instance's Session: `want` (what it said it can take), `granted` (granted to it since, which those figures do not count yet), `backlog` (what it said it has not computed). `want` minus `granted` is its [room](pull.md). |
| `mesh_kv_storage_lookups_total` | Counter, lookups | `source` (a store of `/kv_storage/sources`), `result`: `hit`, `miss`, `skipped`, `timeout`, `error`, `breaker_open`, `overloaded`, `unreadable` | `--kv-storage-weight` above 0: a request asks a store its candidate workers read what it holds of the prompt (see [below](#store-lookups)). |
| `mesh_kv_storage_lookup_duration_seconds` | Histogram, seconds | `source` | The same, for each lookup sent to the store's pools: from its first request to its last answer, or to `--kv-storage-deadline-ms`. |
| `mesh_prefix_hash_policy_branch_total` | Counter, decisions | `branch` | `prefix_hash`, the same branches without `pool`. Deprecated by [#3141] for `mesh_route_branch_total{policy="prefix_hash"}`. |

Histogram buckets:

- prefix match ratio: 0, 0.1, 0.2, ..., 0.9, 0.95, 1;
- selected worker's active requests: 0, 1, 2, 4, ..., 4096;
- estimate error ratio: -1, -0.5, -0.25, -0.1, -0.05, -0.01, 0, 0.01, 0.05,
  0.1, 0.25, 0.5, 1;
- store lookup duration: `--prometheus-duration-buckets`, by default 0.001 to
  240 s.

## Branches

`no_healthy_workers` exists for every policy: no candidate is healthy, so no
worker is selected. A policy returns it when none of its candidates is
healthy. The router counts it once, under the pool's policy, when the health
filter leaves no candidate or the pool has no worker, since the policy then
never runs. Every branch that selects a worker also records the
[selected worker's active requests](#selected-workers-active-requests);
"Samples" lists what else the decision adds beyond `mesh_route_branch_total`.
Defaults are the CLI defaults.

| Policy | Branch | Selected worker | Samples |
| --- | --- | --- | --- |
| `random` | `random` | A random healthy candidate. | |
| `round_robin` | `round_robin` | The next healthy candidate. | |
| `power_of_two` | `single_worker` | The only healthy candidate. | |
| | `token_load` | The lower of two random workers by the token load the load monitor last reported. | |
| | `request_load` | The same by active requests, when either worker has no token load. | |
| `cache_aware` | `affinity` | The longest match a healthy candidate holds has a ratio above `--cache-threshold` (0.3): that candidate. | ratio |
| | `relocate` | That ratio is at or below the threshold: the least-loaded worker, ties broken at random. Workers outside the candidates keep their matches in the tree. | ratio |
| | `imbalanced` | The max minus min load exceeds `--balance-abs-threshold` (64) and the max exceeds `--balance-rel-threshold` (1.5) times the min: the least-loaded worker, without a tree lookup. | |
| | `no_tree` | No tree for the model and pool: a random healthy worker. | |
| `prefix_hash` | `ring_hit` | The hash ring owner of the first `--prefix-token-count` (256) tokens, when its load is at most `--prefix-hash-load-factor` (1.25) times the average load including this request. | |
| | `load_balance_walk` | The owner is over that bound: the least-loaded worker within it, or the owner if none is. | |
| | `fallback_least_load` | No ring, or the owner is not healthy: the least-loaded worker. | |
| | `no_tokens` | The request has no tokens: no worker. | |
| `dp_sticky` | `hit`, `new`, `inherit`, `rebind`, `expired`, `rebalance` | See [session affinity](#session-affinity). | |
| | `no_session` | No `x-session-id` header: the least-loaded worker (in a prefill pool, the least prefill load). | |
| `agentic` | `hit` | The lowest [prefill cost](agentic_cost.md); the KV event index says it holds the longest prefix. | ratio, estimate |
| | `relocate` | The lowest cost, though the index says another worker holds a longer prefix: that worker's queue outweighs the reuse. | ratio, estimate when the index knows the worker |
| | `miss` | The lowest cost; by the index, no candidate holds any of the prompt. | ratio, estimate when the index knows the worker |
| | `text_hit` | The request cannot match the index (no tokens, media, or no candidate's events indexed): the lowest cost, crediting the healthy candidate holding the longest match in the text tree. | ratio, estimate |
| | `text_relocate` | The same, but another worker holds the longest text match. | ratio |
| | `text_miss` | The same; nothing in the text tree matches. | ratio |
| | `unmatched` | Neither tokens nor text: the lowest cost by load. | |
| `share_cache` | `source_rank` | The lowest [prefill cost](share_cache.md), on the worker that holds the prefix, part of it still being prefilled there. | ratio, estimate |
| | `hit` | The lowest cost, on a prefix the worker holds or loads from the store the workers share. | ratio, estimate |
| | `cold` | The lowest cost; the worker reuses nothing of the prompt. | ratio, estimate |
| | `unmatched` | No tokens, or media: the lowest cost by load. | |
| `pull` | `pulled` | The request waited in the [queue](pull.md) until it was its turn (the head of the queue; with `--pull-lanes`, of the lane granted the fewest tokens) and a rank had room: the rank with the most room, by what it said it can take. | |
| | `window` | The same, on a worker whose instance does not pull: the one furthest under `--pull-fallback-window-tokens` (32768) in prefill tokens in flight. | |
| | `holder` | With `--pull-affinity`, in place of `pulled` and `window`: the rank where the request's [prefill would end soonest](pull.md#affinity) holds its prefix, and had room. | ratio, estimate |
| | `hit` | The same on another rank, which reuses part of the prompt from its own cache or loads it from the store: the holder has too much ahead. | ratio, estimate |
| | `cold` | The same on a rank that reuses nothing of the prompt. | ratio, estimate |
| | `overdue` | The request waited `--pull-affinity-max-wait-ms` (1000) for its best rank: the rank with the most room. | ratio, estimate |
| | `preload` | With `--pull-preload`: the request's best rank had no room, loads at least `--pull-preload-min-tokens` (4096) of its prefix from the store, and had a slot: granted there [ahead of its room](pull.md#preload). | ratio, estimate |
| | `queue_full` | `--pull-queue-size` (4096) requests already wait: no worker, `429 queue_full`. | |
| | `queue_timeout` | No worker had room within `--pull-queue-timeout-ms` (30000): no worker, `503 queue_timeout`. | |

## Reading the values

### Prefix match ratio

`cache_aware` keeps a character tree of the request texts it routed, per model
and pool, and records matched characters over input characters for the longest
match a healthy candidate holds. It counts characters of the prompt text, not tokens or KV blocks. The
router prunes the tree on its own schedule (`--eviction-interval`,
`--max-tree-size`) and does not see engine eviction, so the ratio estimates
reuse rather than measuring it. `imbalanced` and `no_tree` skip the lookup, so
neither records a ratio and the histogram count can be lower than the
`cache_aware` decision count. Mass above the threshold corresponds to `affinity`;
mass near 0 comes from first turns and unrelated prompts.

### Selected worker's active requests

`mesh_route_selected_worker_active_requests` samples the requests this router
has in flight on the selected worker (`Worker::load()`). It is read when the
policy returns, before the router adds the request, so a worker with nothing
else in flight reads 0. Other routers and the engine's own queue are not
included. Every selection that picks a worker records one sample under its
branch, so the `_count` of a branch equals its `mesh_route_branch_total`;
`no_healthy_workers`, `no_tokens`, `queue_full` and `queue_timeout` select no
worker and record none. Compare
values within a branch: high values on `relocate` mean cache misses land on busy
workers, and on `affinity` that cache hits queue behind other requests.

### Session affinity

`dp_sticky` pins a session, identified by a non-empty `x-session-id` header,
to a worker (URL and DP rank) in router memory:

- `hit`: the pinned worker is healthy and its circuit breaker admits requests,
  and no request of the session has failed since it was last placed;
- `new`: first request of the session. In a prefill pool it goes to the worker
  with the least prefill load, ties broken by the fewest live sessions; in a
  decode or regular pool to the worker with the fewest live sessions, ties
  broken by load. A worker's prefill load is the prompt tokens charged to it
  whose prefill has not finished (`mesh_worker_prefill_tokens`) plus
  `--agentic-request-token-equivalent` (512) per request it is prefilling
  (`mesh_worker_requests_active`). `dp_sticky` charges a placement (`new`,
  `inherit`, `rebind`, `expired`, `rebalance`) or a request without a session
  its whole prompt, in tokens or its routing text at 4 bytes a token, and a
  `hit` only what its prompt grew by since the session's previous request (a
  prompt that shrank is charged whole). The PD routers charge these tokens to
  the prefill worker and release them when the prefill leg ends;
- `inherit`: first request of a session whose `x-dynamo-parent-session-id`
  header names another session that is pinned, not idle for too long, has no
  failed request since it was placed, and whose worker is a usable candidate:
  the session goes to its parent's worker, so a subagent reuses its parent's
  prefix cache, and is pinned there like a `new` one. Nested subagents chain
  through their direct parent. The parent's worker must hold at most the
  fewest live sessions of any usable candidate plus `max(1, 10% of their
  mean)`; a parent's worker above that bound places the subagent as `new`, so
  an agent with many subagents does not pile its whole tree on one rank.
  Otherwise the session is `new`; the header is ignored for an established,
  rebound or expired session. The client must send the header: aiperf's
  agentic mode sends it with
  `AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID`, not with the
  X-Session-ID option alone, and without it `inherit` never fires;
- `rebind`: the pinned worker is unhealthy, removed or circuit-open, or under
  idx2idx not among the prefill candidates the decode's rank leaves, or a
  request of the session failed on the pinned worker with a server error or got
  no response, so the session's next request (a retry included) is placed again
  like a new one, away from every worker it failed on since its last hit while
  another one is healthy. A late failure on a worker the session has left does
  not count; one from an older placement on the worker the session is pinned to
  again does, and places it once more. Under `--atom-pd-rank-mapping-policy
  idx2idx`, a failed prefill also releases the decode pin, although the decode
  was never sent. HTTP, PD and ext_proc routing report failures; gRPC does not.
  For HTTP and PD routing a body that breaks after a successful status is not a
  failure; ext_proc also reports an upstream reset or timeout after the response
  started;
- `expired`: the session was idle for more than 120 minutes and is reassigned,
  still away from the workers it failed on since its last hit;
- `rebalance`: only with `--dp-sticky-rebalance-factor` F, in a prefill pool:
  the pinned worker's prefill load exceeds the least load times F plus
  `--dp-sticky-rebalance-slack`, so a session not placed by `inherit` moves to
  the least-loaded worker at this request, leaving its prefix cache behind.

With N turns per session and stable workers, the hit rate approaches
(N - 1) / N, and `rebind` points at worker churn or failing requests. Under
idx2idx a prefill pin holds only while decode lands on its rank: with a decode
policy that does not follow the session, about (D - 1) / D of turns rebind, D
being the decode's DP size. A rebind places the session like a new one among the
prefills on the decode's rank, which can be another instance than the old
pin's, where `main` kept the instance and remapped only the rank. A router
restart makes every session `new` again. Each pool that runs `dp_sticky`
records its own branches.

### Worker changes

`mesh_session_worker_change_total` counts the session requests that run on a
different worker than the previous request of the same session. The worker is
the one the request is sent to, after DP rank mapping, so ranks behind one URL
are different workers. It is counted when the request is sent: a reserved
worker that receives nothing, such as the decode worker after a failed prefill
or an unexecuted external-processing reservation, neither counts nor becomes
the session's previous worker. `rebind`, `expired` and `rebalance` name the affinity result
that moved the session; an expired session reassigned to its old worker counts
nothing. `rank_mapping` means the pin held, but
`--atom-pd-rank-mapping-policy idx2idx` mapped the prefill request to a
different DP rank than the previous one. Under idx2idx the planner selects
decode first and offers prefill the workers idx2idx keeps for the decode: those
on its rank, and those it does not move (no DP size, or one the decode's rank
is outside). A session pinned to another rank is re-pinned and counts as
`rebind`. Only when idx2idx would move every healthy prefill are all of them
offered, and then the remap leaves the selected one in place, as its target on
the decode's rank is unavailable; a remap therefore takes a health or
membership change between planning and reservation. Two in-flight requests of
one session also record `rank_mapping` without a remap when either of them
rebinds the pin: the one dispatched second finds the reassignment taken. A
session that moves leaves its KV cache on the old worker. The HTTP routers and the
external-processing PD executor record it when they send the request, and
external-processing single-worker routes when they hand the route to Envoy;
gRPC routers do not.

### DP ranks

`mesh_selected_dp_rank_total` counts the requests the router sends, after it
maps the selection to a DP rank. `worker` is the base URL, which ranks behind
one endpoint share; `dp_rank` is `none` for workers without ranks. Uneven
counts across ranks of one endpoint show rank skew.

### Router estimate and engine-reported cached tokens

`kind="cached"` is the engine's own count, read from the response usage
(`usage.prompt_tokens_details.cached_tokens`,
`usage.input_tokens_details.cached_tokens`, `usage.cache_read_input_tokens`, or
`meta_info.cached_tokens` from `/generate`).
A streaming response carries usage only if the client asks for it, for example
`stream_options.include_usage`; requests without a cached count are not
recorded. Each request is recorded once, after its last attempt, on the pool
that ran the prompt: `regular`, or `prefill` in PD. A PD response comes from
decode, but its cached count is prefill's: in a Kimi-K3 1P1D run, every one of
226 responses matched the tokens prefill had cached, while decode's own prefix
cache hit rate stayed at 0 ([#3142](https://github.com/ROCm/ATOM/pull/3142)).

`kind="estimated"` is the router's guess at selection time:
round(estimated hit ratio x prompt tokens). `cache_aware` estimates its prefix
match ratio only when it picked the worker holding the best match, which covers
every `affinity` decision and any `relocate` that happened to pick it. With
`--kv-events`, its `kv_affinity` decisions estimate the selection from the KV
event index, short of the block of the prompt's last token, which the engine
always computes. With `--kv-storage-weight`, they add what the engine will load
from the Mooncake Store the worker reads, by ATOM's load rule. When that store
does not answer, the match rate counts the device cache alone and the decision
has no estimate. The
router drops the estimate when it sends the prompt to a different worker than
the policy chose, because DP ranks keep separate KV caches; under
`--atom-pd-rank-mapping-policy idx2idx` that takes a health or membership change
between planning and reservation.
`kind="actual"` repeats the engine count for exactly those requests, so
`estimated` and `actual` compare like for like.

On the tree's branches, the two differ because the ratio counts characters
while the engine counts tokens in blocks, and the tree does not see engine
eviction, chat templates or KV offload. `kv_affinity` counts tokens: the
blocks the index matches, short of the last token's block, and with
`--kv-storage-weight` what the engine will load from the store, over the
prompt's tokens. It differs where the index is not the engine's cache at that
moment: batches not applied yet, blocks evicted since, and predictions for a
worker without exact events. A positive error means the router overestimated; a
negative one means the engine reused more than predicted.

### Store lookups

With `--kv-storage-weight` above 0, `cache_aware` asks each Mooncake Store its
candidate workers read what it holds of the prompt, by ATOM's keys, before
choosing. `result` says how a lookup ended:

- `skipped`: not asked, as the engine would load nothing past the device
  cache's hit even if the store held the whole prompt.
- `hit` or `miss`: the pools' answers say the store holds the prompt's first
  chunks, or not its first one.
- `timeout`: a request to the pools was still out at
  `--kv-storage-deadline-ms`. The lookup has no answer at all, not even from
  the pools that answered in time.
- `error`: no pool answered for the first chunk past those held.
- `breaker_open`: not asked, as 5 `timeout` or `error` lookups in a row opened
  the store's breaker; after 10 s one lookup probes the store again.
- `overloaded`: not asked, as its requests would take the store's lookups past
  256 requests out to its pools.
- `unreadable`: not asked, as the store failed ATOM's chain check.

A lookup without an answer gives the workers that read the store no store hit.

## Example queries

Branch share per policy and pool:

```promql
sum by (pool, policy, branch) (rate(mesh_route_branch_total[5m]))
  / ignoring (branch) group_left
    sum by (pool, policy) (rate(mesh_route_branch_total[5m]))
```

Session affinity hit rate, over the `dp_sticky` decisions of requests with a
session ID:

```promql
sum by (pool) (rate(mesh_route_branch_total{policy="dp_sticky",branch="hit"}[5m]))
  / sum by (pool) (rate(mesh_route_branch_total{policy="dp_sticky",branch=~"hit|new|inherit|rebind|expired|rebalance"}[5m]))
```

Session worker changes per session request:

```promql
sum by (pool, reason) (rate(mesh_session_worker_change_total[5m]))
  / ignoring (reason) group_left
    sum by (pool) (rate(mesh_route_branch_total{policy="dp_sticky",branch=~"hit|new|inherit|rebind|expired|rebalance"}[5m]))
```

Engine-reported cache hit rate, and the router's estimate bias:

```promql
sum by (pool) (rate(mesh_route_cache_tokens_total{kind="cached"}[5m]))
  / sum by (pool) (rate(mesh_route_cache_tokens_total{kind="prompt"}[5m]))

(sum by (pool) (rate(mesh_route_cache_estimate_tokens_total{kind="estimated"}[5m]))
  - sum by (pool) (rate(mesh_route_cache_estimate_tokens_total{kind="actual"}[5m])))
  / sum by (pool) (rate(mesh_route_cache_estimate_tokens_total{kind="prompt"}[5m]))
```

Median prefix match ratio:

```promql
histogram_quantile(0.5,
  sum by (le) (rate(mesh_route_prefix_match_ratio_bucket{policy="cache_aware"}[5m])))
```

With two snapshots instead of Prometheus, apply the same ratios to counter
differences, for example hit rate = increase of `hit` / increase of all results.

## Sample output

An excerpt of `/metrics` from a local run: 2 prefill and 2 decode mock
workers, `--prefill-policy cache_aware --decode-policy dp_sticky`, 3 sessions
of 4 chat turns with a growing prompt.

```text
mesh_route_branch_total{pool="prefill",policy="cache_aware",branch="relocate"} 3
mesh_route_branch_total{pool="prefill",policy="cache_aware",branch="affinity"} 9
mesh_route_branch_total{pool="decode",policy="dp_sticky",branch="new"} 3
mesh_route_branch_total{pool="decode",policy="dp_sticky",branch="hit"} 9
mesh_route_prefix_match_ratio_bucket{pool="prefill",policy="cache_aware",le="0.2"} 3
mesh_route_prefix_match_ratio_bucket{pool="prefill",policy="cache_aware",le="0.8"} 9
mesh_route_prefix_match_ratio_bucket{pool="prefill",policy="cache_aware",le="+Inf"} 12
mesh_route_prefix_match_ratio_sum{pool="prefill",policy="cache_aware"} 7.276585578918457
mesh_route_prefix_match_ratio_count{pool="prefill",policy="cache_aware"} 12
mesh_route_selected_worker_active_requests_sum{pool="prefill",policy="cache_aware",branch="affinity"} 0
mesh_route_selected_worker_active_requests_count{pool="prefill",policy="cache_aware",branch="affinity"} 9
mesh_route_selected_worker_active_requests_count{pool="prefill",policy="cache_aware",branch="relocate"} 3
mesh_selected_dp_rank_total{pool="decode",worker="http://127.0.0.1:20832",dp_rank="none"} 8
mesh_selected_dp_rank_total{pool="decode",worker="http://127.0.0.1:20833",dp_rank="none"} 4
```

Reading it:

- `cache_aware` sent 9 of 12 prefill decisions to the worker holding the
  prefix. The 3 relocations are the first turns, with ratios at or below 0.2;
  the later turns fall between 0.7 and 0.9.
- `mesh_route_selected_worker_active_requests` has one sample per decision, so
  each branch's `_count` matches its decision count. All values are 0 because
  requests ran one at a time.
- The `dp_sticky` hit rate is 9 / 12 = 75%: each session's first turn is `new`.
  No session changed workers, so `mesh_session_worker_change_total` has no
  line.
- Decode sent two sessions, 8 requests, to one worker and the third session to
  the other. The mock workers have no DP ranks, so `dp_rank` is `none`.

[#3141]: https://github.com/ROCm/ATOM/pull/3141
