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
| `mesh_route_prefix_match_ratio` | Histogram, ratio 0 to 1 | `pool`, `policy` | `cache_aware` branches `affinity` and `relocate`; every `agentic` branch except `unmatched`. |
| `mesh_route_selected_worker_active_requests` | Histogram, active requests | `pool`, `policy`, `branch` | Every selection that picks a worker, before the router adds the request (see [below](#selected-workers-active-requests)). |
| `mesh_session_affinity_entries` | Gauge, bindings | `scope`: `regular`, `prefill`, `decode`, `encode` | A session table is swept; the sum over the scope's tables (see [session affinity](#session-affinity)). |
| `mesh_session_affinity_evicted_total` | Counter, bindings | `scope` | A sweep finds its table over `--session-affinity-max-entries`. |
| `mesh_worker_decode_kv_tokens` | Gauge, tokens | `worker` (`url@rank`) | PD routers, whatever the decode policy: a decode worker's charge rises by the prompt tokens when the request is placed and falls when its decode response ends. Only requests the router tokenized add to it. gRPC PD tokenizes every request; HTTP PD tokenizes only when the prefill or the decode policy uses tokens (`least_load` does), so on HTTP with `round_robin` on both pools it stays 0. `least_load` ranks decode workers by it, first under `--least-load-order tokens` and among equal in-flight counts under `requests`, unless a request without a token count is in play (see [Branches](#branches)). |
| `mesh_session_worker_change_total` | Counter, requests | `pool`, `reason`: `rebind`, `expired`, `rebalance`, `rank_mapping` | A `dp_sticky` session request is sent to a different worker (URL and DP rank) than the session's previous request (see [below](#worker-changes)). |
| `mesh_session_rebalance_prompt_tokens_total` | Counter, tokens | `pool` | HTTP routers (like `mesh_session_worker_change_total`, it is counted at the policy's dispatch hook). Prompt tokens of `dp_sticky` session requests a load rebalance moved to another worker (`--dp-sticky-migrate-gap` in a decode or regular pool): the moved request's prompt tokens, which can be fewer than the prefix left behind. Counted when the session's first request on its new worker is sent: a move whose request is never sent counts nothing only when the session is placed again first (a failure reported on its new worker, or under idx2idx a failed prefill); otherwise it counts, with that request's prompt tokens, when the session's next request is sent to its new worker. Only when the request carries tokens or routing text. |
| `mesh_selected_dp_rank_total` | Counter, dispatches | `pool`, `worker` (base URL), `dp_rank` (rank or `none`) | The HTTP and gRPC routers send a request to a worker, after DP rank mapping (see [below](#dp-ranks)). |
| `mesh_route_cache_tokens_total` | Counter, tokens | `pool` (`regular` or `prefill`), `kind`: `prompt`, `cached` | HTTP routers: the response reported cached tokens. gRPC routers: an ATOM worker's answer, which always reports them. Any policy (see [below](#router-estimate-and-engine-reported-cached-tokens)). |
| `mesh_route_cache_estimate_tokens_total` | Counter, tokens | `pool`, `kind`: `prompt`, `estimated`, `actual` | The same, when the policy also estimated a hit on the worker the prompt ran on: `cache_aware` and `agentic`. |
| `mesh_route_cache_estimate_error_ratio` | Histogram, ratio -1 to 1 | `pool` | Same requests: (estimated - actual) / prompt tokens. |
| `mesh_kv_events_dropped_predictions_total` | Counter, prompts | `model`, `pool` | `--kv-events`: a prompt routed to a worker is left out of the KV index's predictions, as the writer of its partition is behind. The first drop in a partition also logs a warning. |
| `mesh_kv_storage_lookups_total` | Counter, lookups | `source` (a store of `/kv_storage/sources`), `result`: `hit`, `miss`, `skipped`, `timeout`, `error`, `breaker_open`, `overloaded`, `unreadable` | `--kv-storage-weight` above 0: a request asks a store its candidate workers read what it holds of the prompt (see [below](#store-lookups)). |
| `mesh_kv_storage_lookup_duration_seconds` | Histogram, seconds | `source` | The same, for each lookup sent to the store's pools: from its first request to its last answer, or to `--kv-storage-deadline-ms`. |
| `mesh_kv_storage_rule_checks_total` | Counter, chain starts | `source` (a store declared with `--kv-storage-source`), `result`: `agreed`, `disagreed` | `--kv-events`: the device of a worker that reads the store took in a prompt from its first token, computed or loaded, and the router hashed its first blocks by the store's key rule: to the hashes the engine's KV events carry, or not. Counted each time the batch is applied, a replayed one again. Not counted for a chain of the stream a worker had before it was removed or registered again. A worker whose latest chain disagreed is left out of the store's lookups (`rule_check` of `/kv_storage/sources`), until one agrees, its stream starts over or it is registered again. |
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
| | `token_load` | The lower of two random workers by the load the load monitor last sampled from each: tokens for SGLang, requests for ATOM and vLLM. A sampled request count (ATOM, vLLM) is held to at least this router's own in-flight requests on that worker; SGLang's token count is compared as sampled. | |
| | `request_load` | The same by active requests, when either worker has no sampled load. | |
| `cache_aware` | `affinity` | The longest match a healthy candidate holds has a ratio above `--cache-threshold` (0.3): that candidate. A request with a vLLM `cache_salt` is matched to the texts of its salt alone. | ratio |
| | `relocate` | That ratio is at or below the threshold: the least-loaded worker, ties broken at random. Workers outside the candidates keep their matches in the tree. So goes a request a vLLM engine reads no cached block for (prompt logprobs), whose match is not looked for. | ratio |
| | `imbalanced` | The max minus min load exceeds `--balance-abs-threshold` (64) and the max exceeds `--balance-rel-threshold` (1.5) times the min: the least-loaded worker, without a tree lookup. | |
| | `no_tree` | No tree for the model and pool: a random healthy worker. | |
| | `kv_affinity` | With `--kv-events`: the worker with the largest match rate over the KV tiers (its device cache, and its store at `--kv-storage-weight` per token), above the threshold, then the least loaded, at equal load one at random. | ratio |
| | `kv_shared` | The same, where that worker's match rate counts what its engine will copy in from the device pools of its share group, at `--kv-share-weight` per token (0 by default, so the branch appears only once the flag is set). | ratio |
| `prefix_hash` | `ring_hit` | The hash ring owner of the first `--prefix-token-count` (256) tokens, when its load is at most `--prefix-hash-load-factor` (1.25) times the average load including this request. | |
| | `load_balance_walk` | The owner is over that bound: the least-loaded worker within it, or the owner if none is. | |
| | `fallback_least_load` | No ring, or the owner is not healthy: the least-loaded worker. | |
| | `no_tokens` | The request has no tokens: no worker. | |
| `dp_sticky` | `hit`, `new`, `inherit`, `rebind`, `expired`, `rebalance` | See [session affinity](#session-affinity). | |
| | `no_session` | No session key: the least-loaded worker (in a prefill pool, the least prefill load). | |
| `agentic` | `hit` | The lowest [prefill cost](agentic_cost.md); by the KV event index no other worker costs less by its cache alone: what it would compute, what its engine will load from its store counted at `--kv-storage-weight`, plus `--agentic-store-load-cost` for a load. | ratio, estimate unless a store the worker reads that could add to its device gave no answer, and none before it adds |
| | `relocate` | The lowest cost, though by the index another worker costs less by its cache alone, or another worker's device holds what the selected one loads from its store: that worker's queue outweighs the difference, whatever the selected worker loads. | ratio, estimate when the index knows the worker, unless a store it reads that could add to its device gave no answer, and none before it adds |
| | `miss` | The lowest cost; no candidate holds anything that counts, on its device or in its store. | ratio, estimate when the index knows the worker, unless a store it reads that could add to its device gave no answer, and none before it adds |
| | `text_hit` | The request cannot match the index (no tokens, media, a vLLM `cache_salt`, or no candidate's events indexed): the lowest cost, crediting the healthy candidate holding the longest match in the text tree; a request with a `cache_salt` is matched to the texts of its salt alone. | ratio, estimate |
| | `text_relocate` | The same, but another worker holds the longest text match. | ratio |
| | `text_miss` | The same; nothing in the text tree matches. | ratio |
| | `unmatched` | Neither tokens nor text, or a request a vLLM engine reads no cached block for (prompt logprobs), which is credited nothing: the lowest cost by load. | |
| `least_load` | `least_load` | PD decode only, by `--least-load-order`. `tokens` (default): the lowest `mesh_worker_decode_kv_tokens` plus `--agentic-request-token-equivalent` (512) per in-flight request. `requests`: the fewest in-flight requests, then the lowest `mesh_worker_decode_kv_tokens` among workers with equal counts. Under either order, while this request or a healthy candidate's in-flight request has no token count, the gauge is left out: the fewest in-flight requests, and the first of the workers that tie. | |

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
`no_healthy_workers` and `no_tokens` select no worker and record none. Compare
values within a branch: high values on `relocate` mean cache misses land on busy
workers, and on `affinity` that cache hits queue behind other requests.

### Session affinity

`dp_sticky` pins a session to a worker (URL and DP rank) in router memory. The
session key is the first non-empty header of `--session-id-headers`
(`x-dynamo-session-id`, `x-session-id`, `x-smg-routing-key`,
`x-session-affinity`); an empty list, or `grpc://` workers, key on
`x-session-id` only, without parent groups. A request without a key goes to
the least-loaded worker (`no_session`). Its branches:

- `hit`: the pinned worker is healthy and its circuit breaker admits requests,
  and no request of the session has failed since it was last placed;
- `new`: first request of the session. In a prefill pool it goes to the worker
  with the least prefill load, ties broken by the fewest session bindings; in a
  regular, decode or encode pool to the worker with the fewest in-flight requests,
  ties broken by the fewest bindings. An idle binding still counts until the
  next sweep drops it. A worker's prefill load is the prompt tokens charged to it whose
  prefill has not finished (`mesh_worker_prefill_tokens`) plus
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
  fewest session bindings of any usable candidate plus `max(1, 10% of their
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
  was never sent. HTTP, PD and ext_proc routing report failures. gRPC routing
  reports a worker no connection can be made to and a worker's failure up to
  its first answer; an ATOM prefill that answered its handoff early and then
  fails is reported until its decode's first answer, after which its failure
  ends the stream. With `--atom-grpc-session` an instance's Session that
  ends fails every request open on it, and each it had not answered yet
  releases its session's pin: an engine that dies shows that way. A vLLM or
  SGLang worker fails a call by its gRPC status, SGLang also by an error
  message. A status that stands for a server error (`UNKNOWN`,
  `DEADLINE_EXCEEDED`, `UNIMPLEMENTED`, `INTERNAL`, `UNAVAILABLE`, `DATA_LOSS`)
  and an error message that names no client error are failures; any other is
  the request's own, answered 400 or with the status the message names: the
  session stays, and of these answers only a 408 or 429 is retried, as over
  HTTP. Of a vLLM or SGLang P/D pair, a leg whose call does not open is
  reported, and what fails after it opened arrives in the stream. For HTTP and
  PD routing a body that breaks after a successful status is not a failure, nor
  for gRPC a stream that breaks after its first answer; ext_proc also reports
  an upstream reset or timeout after the response started;
- `expired`: the session was idle for more than `--session-affinity-ttl-secs`
  (120 minutes) and is placed again, still away from the workers it failed on
  since its last hit;
- `rebalance`: in a prefill pool with `--dp-sticky-rebalance-factor` F, or in a
  decode or regular pool with `--dp-sticky-migrate-gap` N. In a prefill pool:
  the pinned worker's prefill load exceeds the least load times F plus
  `--dp-sticky-rebalance-slack`, so a session not placed by `inherit` moves to
  the least-loaded worker at this request, leaving its prefix cache behind.
  In a decode or regular pool, only with `--dp-sticky-migrate-gap` N (unset:
  off): the pinned worker carries at least N in-flight requests more than the
  least-loaded usable worker, so the session (`inherit` ones too) moves there.
  With `--dp-sticky-migrate-prefix-tokens` T, a session's N grows by one for
  every T tokens of the prefix its worker caches, taken to be the longest
  prompt the session has sent to that worker since it was placed there (a
  shorter request does not lower it; a session placed again starts from the
  request that is placed; a prompt that comes without tokens is sized from the
  routing text at 4 bytes a token): the longer the prefix a move leaves
  behind, the larger the difference the session stays through. The routing
  text of `/v1/messages` and `/v1/responses` is the request's JSON with inline
  media as it was sent, so base64 media is sized at 4 bytes a token too: an
  inline image of 3 MB of base64 counts as about 750,000 tokens and adds 45 to
  the gap at T = 16384 until the session is placed again. A chat completion
  carries a short digest in place of each image or video.
  `mesh_session_rebalance_prompt_tokens_total` counts the moved request's
  prompt tokens when it is sent, which can be fewer than the prefix left
  behind: a session that sent 8,000 tokens and moves on a 2,000-token request
  adds 2,000. A move whose request is never sent counts nothing only when
  the session is placed again first: a failure reported on its new worker
  releases the binding as any failure does (and the session can go back to its
  old worker), as does a failed prefill under idx2idx. Otherwise (a failed
  prefill under the default rank mapping, which leaves the decode binding) it
  counts, with that request's prompt tokens, when the session's next request
  is sent to its new worker.

With N turns per session and stable workers, the hit rate approaches
(N - 1) / N, and `rebind` points at worker churn or failing requests. Under
idx2idx a prefill pin holds only while decode lands on its rank: with a decode
policy that does not follow the session, about (D - 1) / D of turns rebind, D
being the decode's DP size. A rebind places the session like a new one among the
prefills on the decode's rank, which can be another instance than the old
pin's, where `main` kept the instance and remapped only the rank. A router
restart makes every session `new` again. Each pool that runs `dp_sticky` keeps
its own table. A background sweep, every 30 seconds (or the TTL if shorter),
drops idle bindings, so a session that returns after that counts as `new`, not
`expired`, and its move to another worker is not counted in
`mesh_session_worker_change_total`. A table over
`--session-affinity-max-entries` bindings (1,000,000) at a sweep also evicts the
least recently used bindings down to 90% of the bound; between sweeps it can
exceed the bound.
A steadily rising `mesh_session_affinity_evicted_total` means the key is not
stable per session.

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
session that moves leaves its KV cache on the old worker. The HTTP and gRPC
routers and the external-processing PD executor record it when they send the
request, and external-processing single-worker routes when they hand the route
to Envoy.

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

Over gRPC the count comes with the engine's answer, and only ATOM workers are
recorded, when the answer completes: one sample for the prompt, also for a
request sampling `n` above 1. A regular worker's answer is recorded on
`regular`. An ATOM pair's answer is its decode's, and the `cached_tokens` of
that Complete is what prefill reused, as in an HTTP PD response: it is recorded
on `prefill`, whatever the prefill's own Complete says. Either is recorded as
the answer completes, not after the last attempt: a request retried after its
answer completed adds a sample for each such attempt; a pair whose decode fails
is not recorded; and a streamed answer is recorded whether or not the client
asked for usage.

`kind="estimated"` is the router's guess at selection time:
round(estimated hit ratio x prompt tokens). `cache_aware` estimates its prefix
match ratio only when it picked the worker holding the best match, which covers
every `affinity` decision and any `relocate` that happened to pick it. With
`--kv-events`, its `kv_affinity` decisions estimate the selection from the KV
event index, short of the block of the prompt's last token, which the engine
always computes. `kv_shared` decisions add what the engine will copy in from
the device pools of its share group, which it reports cached as well. With
`--kv-storage-weight`, they add what the engine will load from the Mooncake
Store the worker reads, by ATOM's load rule or, of a declared store, by that of
vLLM's connector, whose loads a vLLM engine reports cached too. Where a store
the selected worker reads that could add to its device gave no answer, and none
before it adds, the match rate leaves the worker's stores out and the decision
has no estimate. The
router drops the estimate when it sends the prompt to a different worker than
the policy chose, because DP ranks keep separate KV caches; under
`--atom-pd-rank-mapping-policy idx2idx` that takes a health or membership change
between planning and reservation.
`kind="actual"` repeats the engine count for exactly those requests, so
`estimated` and `actual` compare like for like.
`agentic` estimates what the selected worker holds on its device and loads
from its store, at one token each whatever the store's weight: the weight
ranks the workers, and an engine reports a token it loaded cached like any
other. Where a store the selected worker reads that could add to its device gave
no answer, and none before it adds, the decision has no estimate, as
`cache_aware`'s.

On the tree's branches, the two differ because the ratio counts characters
while the engine counts tokens in blocks, and the tree does not see engine
eviction, chat templates or KV offload. `kv_affinity` counts tokens: the
blocks the index matches, short of the last token's block, and with
`--kv-storage-weight` what the engine will load from the store, over the
prompt's tokens; `kv_shared` also counts what the engine will copy in from its
share group. It differs where the index is not the engine's cache at that
moment: batches not applied yet, blocks evicted since, and predictions for a
worker without exact events. A positive error means the router overestimated; a
negative one means the engine reused more than predicted.

### Store lookups

With `--kv-storage-weight` above 0, `cache_aware` and `agentic` ask each Mooncake
Store their candidate workers read what it holds of the prompt, before choosing:
by ATOM's keys of a store its workers report, and by the keys of vLLM's Mooncake
Store connector of one declared with `--kv-storage-source`. `result` says how a
lookup ended:

- `skipped`: not asked, as the engine would load nothing past the device
  cache's hit even if the store held every block of the prompt that has a key.
  A prompt shorter than a block and the lookahead tokens of its key rule has
  none, nor has one with a token id an engine cannot hold.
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
- `unreadable`: not asked, as the store failed ATOM's chain check. A declared
  store's rule is held to each reader's own block hashes instead
  (`mesh_kv_storage_rule_checks_total`): a reader whose engine hashes otherwise
  is left out of the lookup, which is not counted when no other reader is asked
  for. A `key_prefix` the engines do not write under, or a `block_size` that
  is no multiple of their stored block, still shows as `miss` on prompts they
  have stored, and as `written.missing` in `/kv_storage/sources`.

A lookup without an answer gives the workers that read the store no store hit.

## Example queries

Branch share per policy and pool:

```promql
sum by (pool, policy, branch) (rate(mesh_route_branch_total[5m]))
  / ignoring (branch) group_left
    sum by (pool, policy) (rate(mesh_route_branch_total[5m]))
```

Session affinity hit rate, over the `dp_sticky` decisions of requests with a
session key:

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
