# doctor analyze: the routing scorecard

`doctor analyze <run dir>` reads the run directory of an ATOMesh routing test
and says how much of the time to first token routing can move, how much prompt
reuse the run got against what the same requests could get, where the rest was
lost, and how evenly the load was spread; and, for a run whose router asked a
shadow policy, what that policy would have done differently. It writes
`scorecard.json`, `scorecard.txt` and `scorecard.html` and prints the text. It
runs on Python 3.10 with the standard library.

```bash
python .github/scripts/atomesh/observability/doctor analyze run_agentx_agentic
python .github/scripts/atomesh/observability/doctor analyze <run dir> --output <dir> --jobs 6
```

`--output` puts the three files elsewhere than the run directory. `--jobs` runs
the replay's levels in that many processes. The replay visits every block of
every request once per level: an hour at 53 requests a second with 142K-token
prompts took 21 minutes of CPU, and 7 minutes with `--jobs 6`.

Every command ends with exit status 2 and one line, `doctor <command>:
<what is wrong>`, when it cannot read what it was given: a missing file, a
row that is not JSON (with its file and line), a compressed file that ends
early, a plan, a scorecard or a baseline file of no known form.

## The run directory

```
run_<scene>_<policy>/
  config.md      free text, and one fenced `run` block the tool reads
  metrics/       <name>.prom[.gz]: the scrapes of one endpoint each
  bench/         requests.jsonl[.gz], and chains.jsonl[.gz] when there is one
  router/        decisions-*.ndjson[.gz]: the router's decision records, or
                 route.log[.gz]: its log at --route-log-sample-rate 1.0
```

### What writes each input

The card is made from whatever of these the run directory has; a number whose
input is missing is left out and named in `validity.reasons`.

| Input | Written by |
| --- | --- |
| `config.md`, `bench/requests.jsonl`, `bench/chains.jsonl`, `metrics/` | The run's driver. `atomesh-mocker replay` and `scenario` write all four (the mocker README, "Run directory"); for a run on real engines a scrape loop writes `metrics/` and `doctor import`, `chains` and `scrapes` build the rest from the client's output (see Building a run directory). |
| The router's `mesh_*` series in `metrics/` | The router of this tree, except `mesh_route_miss_tokens_total` and `mesh_router_dispatch_wait_seconds`, which a router built with the decision record exports, and `mesh_route_shadow_total`, which a router built with the shadow policy exports. |
| `router/route.log` | The router of this tree, started with `--route-log-sample-rate 1.0`. |
| `router/decisions-*.ndjson` | A router built with the decision record (`--decision-record-dir`). The router of this tree does not write them: until it does, L3 comes from the route log, and the numbers marked "decision records" below are left out. |
| The `shadow` object of the decision rows | A router built with the decision record and the shadow policy (`--shadow-prefill-policy`). Without it the card has no `shadow` section. |

No router of this tree writes the last two inputs or exports the three
series named above. The change that adds the router's decision record
(`--decision-record-dir`, with `mesh_route_miss_tokens_total` and
`mesh_router_dispatch_wait_seconds`) writes the files, and the change that
adds the shadow policy (`--shadow-prefill-policy`, with
`mesh_route_shadow_total`) writes the `shadow` object; each brings the
writer's own document. Until then the section "router/decisions-*.ndjson"
below is the specification of what this tool reads: every key, its type and
unit, and what the tool does without it. The readers are tested against it:
the example of that section is read from this file by the tests, which hold
it to the tables, beside synthetic rows and four run directories recorded on
the mocker with such a router (`tests/fixtures/mesh_doctor`). A writer that
departs from the section has to change it, the readers and those tests.

### config.md

The `run` block holds `key: value` lines. A required key that is missing
stops the tool with its name.

| Key | Meaning |
| --- | --- |
| `scene`, `policy`, `model` | Required. Names for the card. |
| `backend` | Required. `atom`, `vllm`, `sglang` or `mocker`: which engine metrics to read. `mocker` reads ATOM's names; `sglang` has none mapped yet, so the engine numbers are left out. |
| `bench_start_utc`, `bench_end_utc` | Required. ISO 8601 with a time zone, or unix seconds. |
| `warmup_s` | Required. The window is bench start plus this, to bench end. |
| `units` | The units of the pool that computes the prompt, as the router names them: `url@rank`, or `url` without DP ranks. Separated by spaces or commas. |
| `kv_capacity_blocks` | KV blocks of a unit's device tier: one number for every unit, `unit=blocks` pairs for all of them, or `unbounded`. |
| `block_tokens` | Tokens in one of those KV blocks. |
| `lower_tier_blocks` | Blocks of the tier below the device tier (host memory, a Store): `<blocks>` for a tier per unit, `<blocks> shared` for one tier all units use; `unbounded` for either. |
| `share_groups` | Units whose device tiers see each other, joined by `+`; groups separated by spaces. |
| `max_num_seqs` | Requests a unit runs at once. Without it a unit counts as idle whenever nothing waits on it. |
| `targets` | `<file name>=<role>` pairs for the files of `metrics/` whose name does not start with their role. |
| `config` | The name of the configuration the run is a round of, for `doctor compare`. Default: `<scene>_<policy>`. |
| `commit`, `nodes` | What ran and where, as free text (the router's and the engines' commits; the nodes). `doctor compare` flags runs whose values differ. |
| `notes` | Free text. |

`units`, `kv_capacity_blocks` and `block_tokens` are needed for every level
of the ladder but L0. The mocker's `replay` and `scenario` write the
required keys and what they know of the deployment; any key can be given by
hand or with `doctor import --set`.

### metrics/

One file per endpoint, written by a loop such as

```bash
{ echo "# scrape_ts_ms $(date +%s%3N)"; curl -s -m 2 "$url"; } >> "$out/$name.prom"
```

every 2 s for the whole bench: a line `# scrape_ts_ms <unix ms>`, then the
endpoint's `/metrics` text as it came, `# TYPE` lines included. A line
`# scraped_at <ISO 8601>`, as the CI's router snapshots have it, is read too.
A scrape that is empty or cut short (it does not end with a newline) is
skipped and counted. The router's file is the one with `mesh_` series; the
counters of several such files are added, as those of several routers, and
the card names them: `doctor scrapes` also writes a file for a router the
client scraped, which must not stay beside the run's own scrapes of it. An
engine's file is `prefill`, `decode` or `regular` by `targets`, or by the
start of its name. A file with neither is not read and is named in
`validity.reasons`.

Counters and histograms are read as their increase between the first and the
last scrape inside the window, with `router_metrics_delta.py` of this
directory; gauges are read at every scrape. A unit of the pool is a scrape
target, or one `dp_rank` (or `rank`) label value inside a target that serves
several ranks.

The load numbers set the units' gauges side by side scrape by scrape. The
scrapes of different targets are taken at different instants, so the window
is cut into ticks of one scrape interval (the median over the targets),
counted for each target from its own first scrape: a tick holds one scrape
of each target, the later one where two fall into it, and a tick counts
when every unit has a sample in it. Two gauges (waiting and running
requests) are paired by tick.

### bench/requests.jsonl

One JSON object per request: `request_id`,
`session`, `turn`, `parent_session`, `t_start_ms`, `ttft_ms`, `e2e_ms`,
`prompt_tokens`, `cached_tokens`, `output_tokens`, `status`. A request without
`request_id` is called `#<n>`, its place among the requests in the order of
their `t_start_ms`. A request belongs to the window when
its first token (`t_start_ms + ttft_ms`; its start when it has none) falls
inside.

### bench/chains.jsonl

The requests' chains of block hashes, which the replay needs; an addition of
this tool for runs without decision records. A first row `{"hash": {"scheme":
str, "block": int}}`, then one row per request, `{"request_id": str, "blocks":
{"after": request_id, "keep": int, "append": [u64, ...]}}`, with `blocks` as
in a decision record: the first `keep` blocks of request `after`, then
`append`. `"range": [first, count]` stands for `append` of `count` consecutive
numbers from `first`. Without `hash.block` a block is worth the request's
prompt tokens divided by its chain length; the device capacity is then
converted with the run's mean.

### router/decisions-*.ndjson

The decision records of a router built with them (`--decision-record-dir`).
When they are there the tool takes from them, by request id and last attempt:
the unit each request's prompt was dispatched to, which makes L3 exact; the
requests' block chains; and the numbers of the scorecard that need the
candidates of each decision. Rows of an earlier attempt of a request are not
used. The files are read in the order of their names.

#### What is read

Files `router/decisions-<anything>.ndjson`, also `.gz`: one JSON object per
line, UTF-8. A line that is not JSON is taken for the line the router was
writing when it stopped and is skipped; a file whose last row is not `stats`
fails a check. Every row has `row`, its kind: `meta` (first row of a file),
`decision`, `end`, `stats` (last row of a file); rows of another kind and
keys not listed here are ignored. A value the writer does not know is left
out of the row: it is never 0, an empty string or null, and the tool reads
an absent key as "not known", as the last column says. Tokens are prompt
tokens. A unit is written as in `units` of config.md and in the router's
metrics: `<worker URL>@<DP rank>` for a worker with DP ranks, else the URL.
Block hashes are unsigned 64-bit integers written as JSON numbers.

`meta`:

| Key | Type | Meaning | Without it |
| --- | --- | --- | --- |
| `capture.sample` | number, 0 to 1 | Share of the sessions the capture took. | 1: every session. |
| `capture.max_candidates` | integer | The most candidates a `decision` row lists; 0 for all. | Only named in a reason of the card. |
| `policies.<pool>.name` | string | The pool's policy; `<pool>` is `regular`, `prefill` or `decode`. | No sensitivity. |
| `policies.<pool>.params.request_token_equivalent` | number, tokens | `agentic`: the tokens one request in flight counts as. | No sensitivity. |
| `hash` | object | `{"scheme": <string>, "block": <integer, tokens per block>}` of the `blocks` of the file's rows that carry no `hash` of their own. | Each row with `blocks` needs its own. |

`decision`, one per pool leg of a request and attempt:

| Key | Type | Meaning | Without it |
| --- | --- | --- | --- |
| `request_id` | string | Joins the row with `request_id` of `bench/requests.jsonl` and with the `end` row. | The row is ignored. |
| `attempt` | integer | 0, then 1 for the first retry, and so on. Only the rows of a request's last attempt are used. | 0. |
| `pool` | string | `regular`, `prefill` or `decode`. The card reads the rows of the pool that computes the prompt: `prefill` in a P/D run, else `regular`. | The row places nothing. |
| `ts_ms` | integer, unix milliseconds | The time of the selection. Only orders the rows that carry `shadow` against the router's counter. | 0. |
| `policy`, `branch` | string | As in `mesh_route_branch_total`. | Counted under no name. |
| `prompt_tokens` | integer, tokens | The prompt's tokens as the router counted them. | `prompt_tokens_est`. |
| `prompt_tokens_est` | integer, tokens | Instead of `prompt_tokens`: the router's estimate from the text. | The client's `prompt_tokens` of the request, which the card says; with none of the three the row gives no miss, regret or sensitivity. |
| `candidates` | array of objects | The units the policy could pick, below. | No miss by reason, regret, sensitivity or shadow load. |
| `candidates_total` | integer | Only when `candidates` lists a part: how many the policy weighed. | The list is whole. |
| `chosen` | string, unit | The unit the policy picked. | No regret or sensitivity; a `shadow` pick counts as another unit. |
| `dispatched` | string, unit | The unit the leg was sent to, after DP rank mapping. | The request has no placement: L3 lacks it. |
| `est_cached_tokens` | integer, tokens | The router's estimate of what `dispatched` reuses. Only its presence is read. | Not comparable (`info.not_comparable.no_estimate`). |
| `hash`, `blocks` | object | The prompt's chain: `hash` as in `meta`; `blocks` is `{"after": <request id>, "keep": <integer>, "append": [<hash>, ...]}`: the first `keep` hashes of the chain of request `after`, then `append`; `after` is absent and `keep` 0 for a chain that continues none. Taken from the first row of a request that has `blocks`. | The request has no chain (`window.untokenized`). |
| `shadow` | object | The shadow policy's pick, below. | No `shadow` section. |

Each of `candidates`:

| Key | Type | Meaning | Without it |
| --- | --- | --- | --- |
| `unit` | string, unit | | The candidate matches no unit. |
| `healthy` | boolean | Whether the policy could pick it. | true. |
| `active` | integer, requests | Requests in flight on it at the selection. | 0; no shadow load by requests. |
| `inflight_prefill` | integer, tokens | Prompt tokens sent to it whose prefill has not finished. | 0; no shadow load by tokens. |
| `gpu`, `group`, `store`, `predicted` | integer, tokens | Prompt tokens the policy counts as reusable on it, by tier: its device cache, a cache it shares with other ranks, the store its engine loads from, the router's prediction from the prompts it sent there. Their sum is what the unit could reuse. | 0 each; a candidate with none of the four is one the router knows nothing of (`unknown` in the miss by reason). |

`shadow` (rows of the pool that has a shadow policy):

| Key | Type | Meaning | Without it |
| --- | --- | --- | --- |
| `shadow.policy` | string | The shadow policy. | Named as null. |
| `shadow.chosen` | string, unit | The unit it would have selected. | Outcome `no_pick`. |
| `shadow.branch` | string | The shadow policy's own branch for the request. | Counted under no name. |

`end`, one per request and attempt:

| Key | Type | Meaning | Without it |
| --- | --- | --- | --- |
| `request_id`, `attempt` | string, integer | As in `decision`. | The row is ignored; 0. |
| `engine_cached_tokens` | integer, tokens | What the engine that computed the prompt reported as reused. Only its presence is read: L5 comes from the engines' counters. | Not comparable (`info.not_comparable.no_engine_count`). |
| `t_dispatch_ms` | number, milliseconds | From the request's entry into the router to the first leg of the attempt being sent. | No `decision.cost_model_error` from the row; no `overhead.dispatch_wait_ms` from the rows. |
| `t_first_byte_ms` | number, milliseconds | From the same entry to the first bytes of the response. | No `decision.cost_model_error` from the row. |

`stats`:

| Key | Type | Meaning | Without it |
| --- | --- | --- | --- |
| `dropped` | integer, rows | Rows the writer lost while the file was open. Above 0 fails a check. | 0. |
| `stopped` | string | Why the file ended: `max_seconds` and `max_bytes` are named when the records cover too little of the window; any other value is not read. | Not named. |

The three series of the router that come with these changes:

| Series | Type and unit | Labels read |
| --- | --- | --- |
| `mesh_route_miss_tokens_total` | counter, tokens | `pool`, `reason` (any value; each is a share of the counter). |
| `mesh_router_dispatch_wait_seconds` | histogram, seconds | none: `_sum` and `_count` of all series. |
| `mesh_route_shadow_total` | counter, selections | `pool`, `outcome`: `agreed`, `other_target`, `no_pick`. |

#### Example

A request of a P/D run with a shadow policy, complete in the keys above:

```json
{"row": "meta", "ts_ms": 1796000000000, "capture": {"sample": 1.0, "max_candidates": 16}, "policies": {"prefill": {"name": "agentic", "params": {"request_token_equivalent": 256}}, "decode": {"name": "dp_sticky", "params": {}}}, "hash": {"scheme": "router", "block": 16}}
{"row": "decision", "ts_ms": 1796000020010, "request_id": "r1", "attempt": 0, "pool": "prefill", "policy": "agentic", "branch": "hit", "prompt_tokens": 64, "candidates": [{"unit": "http://p:1@0", "healthy": true, "active": 1, "inflight_prefill": 300, "gpu": 32, "group": 0, "store": 16, "predicted": 0}, {"unit": "http://p:1@1", "healthy": true, "active": 0, "inflight_prefill": 0, "gpu": 0}], "candidates_total": 8, "chosen": "http://p:1@0", "dispatched": "http://p:1@0", "est_cached_tokens": 32, "hash": {"scheme": "router", "block": 16}, "blocks": {"keep": 0, "append": [9223372036854775809, 9223372036854775810, 9223372036854775811, 9223372036854775812]}, "shadow": {"policy": "prefix_hash", "chosen": "http://p:1@1", "branch": "ring_hit"}}
{"row": "decision", "ts_ms": 1796000020010, "request_id": "r1", "attempt": 0, "pool": "decode", "policy": "dp_sticky", "branch": "new", "prompt_tokens": 64, "candidates": [{"unit": "http://d:1", "healthy": true, "active": 3, "inflight_prefill": 0}], "chosen": "http://d:1", "dispatched": "http://d:1"}
{"row": "decision", "ts_ms": 1796000030010, "request_id": "r2", "attempt": 0, "pool": "prefill", "policy": "agentic", "branch": "relocate", "prompt_tokens_est": 80, "candidates": [{"unit": "http://p:1@1", "healthy": true, "active": 0, "inflight_prefill": 0, "gpu": 48}], "chosen": "http://p:1@1", "dispatched": "http://p:1@1", "blocks": {"after": "r1", "keep": 3, "append": [9223372036854775900, 9223372036854775901]}, "shadow": {"policy": "prefix_hash", "branch": "no_tokens"}}
{"row": "end", "ts_ms": 1796000022500, "request_id": "r1", "attempt": 0, "engine_cached_tokens": 32, "t_dispatch_ms": 10.0, "t_first_byte_ms": 410.0}
{"row": "stats", "ts_ms": 1796000120000, "dropped": 0, "stopped": "shutdown"}
```

#### How the rows are used

A request's chain is taken from the first of its rows that has `blocks`, with
the `hash` of that row or of the file's `meta` row. A router that writes
`hash` and `blocks` on every row of a request (both P/D legs, a retry) is read
the same way. Requests whose hashes have another scheme or block size than
most of the run's are not replayed and are named, as such hashes do not
compare. Rows have no chain when the router's policies route without tokens
(`dp_sticky`, `round_robin`, `cache_aware` without `--kv-events`, ...): the
chains of `bench/chains.jsonl` are then used, and whenever they cover more of
the run's requests than the records' do. A row with `prompt_tokens_est` in
place of `prompt_tokens` counts its prompt by that estimate in the numbers
taken from the candidates, and a row with neither by the client's count of
the request; their `source` says how many decisions did. The miss by reason
is left out for a policy whose candidates carry no reusable tokens by tier
(`round_robin`, `dp_sticky`). Rows with a `shadow` object give the card its
`shadow` section (see The shadow policy).

A row lists at most `capture.max_candidates` of the candidates its policy
weighed (`--decision-record-max-candidates`, 16 by default) and then says how
many there were, with `candidates_total`. The chosen and the dispatched unit,
the shadow's pick, the candidate with the most reusable tokens and the
lowest-cost ones (the least loaded ones, for a policy without costs) are
always listed. The numbers that go by these units are computed from such
rows, and their `source` says how many there were: the miss by reason, the
regret, the shadow's load. On such a row the tokens a request could have
reused somewhere, and so `uncached`, are what the full list gives; their
split between another unit's device tier and its lower tiers can shift where
the unit with the longest device hit is neither the one with the most
reusable tokens nor among the lowest-cost ones; and the regret is against the
best of the listed candidates. The sensitivity needs every candidate, as
another weight may favour one the row leaves out: it is computed from the
rows that list them all, says how many it left out, and is absent when no row
does.

A request whose tokens the router did not have in time is recorded without
its chain: the capture never delays a request. `window.untokenized` counts
them. They fail no check. The levels are replayed on the other requests,
which the card says; with more of them than 2% of the window L3 is left out,
as the units' caches need the blocks of every request.

A `stats` row that counts dropped rows, a file without a last `stats` row, and
records that cover fewer than 98% of the window's requests each fail a check;
the last says so when the capture stopped at its time or byte limit
(`--decision-record-max-seconds`: set it so that the capture lasts past the
bench's end). The route log is then not read.

A capture that sampled the sessions (`--decision-record-sample-rate` below 1)
fails no check. L3 is left out, as it needs the unit of every request; the
numbers taken from the decision rows are of the recorded requests of the
window; and when the run has no `bench/chains.jsonl` the other levels are
replayed on the recorded sessions alone, which the card says. Without scrapes
of the router the branch shares are counted from the rows.

### router/route.log

Lines of `mesh::route` with `Selected worker` (see the README of `atom/mesh`,
Logging). A line gives the unit a request was sent to, and joins the client's
request of the request id in the log line's span; L3 from a route log is
marked approximate, and left out when fewer than 98% of the window's requests
have a line.

When the lines carry no request id the client's requests have, they can only
be matched by time: each line takes the oldest request that had started by
then and has no line yet. That is a guess, not a join, and under load it
pairs requests with other requests' units. The card then has no
`window.joined`, gives the matched share as `window.matched_by_time`, names
it in `validity.reasons`, and leaves L3 out.

## scorecard.json

Every number is `{"value": float, "n": int, "source": str}`: `n` counts the
samples behind it (requests, scrapes or decisions, as `source` says). Rates
and shares are fractions of 1, losses are differences of such fractions. A
number that cannot be computed is absent and named in `validity.reasons`.

| Key | Definition |
| --- | --- |
| `run` | `scene`, `policy`, `backend`, `model` of config.md and `pool`: `prefill` when the run has a prefill pool, else `regular`. Everything below is about that pool. Also `units` as a list, and `config`, `commit`, `nodes` when config.md has them. |
| `window.start_utc`, `.warmup_s`, `.end_utc` | As in config.md. |
| `window.seconds` | Length of the window. |
| `window.requests` | Requests of the window. |
| `window.joined` | Share of them with a decision row for the pool, or a line of the route log with their request id; `source` says which. |
| `window.matched_by_time` | In place of `window.joined` for a route log without request ids: the share of the window's requests a line was matched to by time and arrival order. Not a join. |
| `window.untokenized` | Where the chains are the decision records': the share of the window's requests that have a decision row and no chain, as the router did not have their tokens in time for the record; `n` is their number. |
| `controllable_share` | (mean prefill queue time + mean prefill compute time) / mean time to first token. Engine histograms of the pool: `atom:request_queue_time_seconds` and `atom:prefill_request_gpu_forward_seconds` (its `pp_rank` stages added up), or `vllm:request_queue_time_seconds` and `vllm:request_prefill_time_seconds`. Time to first token from the client, else `mesh_router_ttft_seconds`. Means, not sums, so that scrapes and client output need not cover the same instants. |
| `cache.L0` | Tokens reused / prompt tokens when all requests share one cache without bound, replayed in start order. As in every level but the next, the blocks a request computes enter the cache at its first token, and the block that holds the prompt's last token never counts as reused (see The cache model). |
| `cache.L0_at_start` | L0 with each request's whole chain in the cache from its start, as a replay of the dataset alone, without times, has it. L0_at_start - L0 is the reuse lost because requests with the same prefix overlap. An engine looks a prompt up when it schedules it, after its queue, not at the request's start, so with long queues its count lies nearer this bound than L0: differences between levels smaller than L0_at_start - L0 are within what the times leave open. |
| `cache.L1` | The same with one cache holding the capacity of all units together, and all lower tiers as one. |
| `cache.L2` | The same with a cache per unit, under the better of two placements; `reference` names it and `references` has both. `longest_prefix`: each request goes to the unit that reuses most of it, ties to the unit holding the fewest blocks. `session_sticky`: a session stays on one unit, its parent's when the parent is placed, else the one with the fewest sessions. |
| `cache.L3` | The same caches, each request on the unit it was dispatched to by the decision records, or sent to by the route log; `source` says which, and calls the second approximate. |
| `cache.rr` | The same caches, requests dealt to the units in turn. |
| `cache.L1_gpu`, `.L2_gpu`, `.L3_gpu`, `.rr_gpu` | The device tier's part of the level; only with a lower tier or share groups. |
| `cache.L4` | The router's estimate: `estimated` / `prompt` of `mesh_route_cache_estimate_tokens_total`. |
| `cache.L5` | What the engines of the pool reused: `atom:prefix_cache_cached_tokens_total` + `atom:prefix_cache_offload_tokens_total` over `atom:prefix_cache_full_tokens_total`, or `vllm:prefix_cache_hits_total` + `vllm:external_prefix_cache_hits_total` over `vllm:prefix_cache_queries_total`. Without engine counters: `L5_router`, else `L5_client`. |
| `cache.L5_gpu` | The device tier's part of L5. |
| `cache.L5_router` | `cached` / `prompt` of `mesh_route_cache_tokens_total`. |
| `cache.L5_client` | `cached_tokens` / `prompt_tokens` of the client's requests that have both. |
| `cache.capacity_loss`, `.partition_loss`, `.routing_loss` | L0 - L1, L1 - L2, L2 - L3. |
| `cache.model_gap` | L3 - L5. |
| `cache.estimate_error` | (`estimated` - `actual`) / `prompt` of `mesh_route_cache_estimate_tokens_total`: L4 against the engines' count on the same requests. |
| `cache.efficiency` | (L3 - rr) / (L2 - rr). |
| `cache.efficiency_observed`, `.efficiency_observed_gpu` | (L5 - rr) / (L2 - rr), and the same with the device tier's part of each: where the engines' reuse lies between round-robin and the reference. L5 stands in for L3, so the model gap is in it. Left out when round-robin reuses as much as the reference (their difference is not large, see Verdict). |
| `cache.rr_measured`, `.efficiency_measured` | When `run_<scene>_round_robin` lies beside `run_<scene>_<policy>` (or beside its retry, `run_<scene>_<policy>.retry<n>`): its L5, and (L5 - rr_measured) / (L2 - rr_measured). Measured in another run, not replayed, so these two numbers depend on the directory's name and neighbour; nothing else on the card does. A round-robin run that cannot be read leaves them out, with the reason in `validity.reasons`, and fails nothing. |
| `cache.miss_per_request.<level>` | Prompt tokens a request computes on average at that level. |
| `cache.covered` | Only when the levels were replayed on fewer than 98% of the window's requests: that share, `n` the requests replayed, and `why` in words (a capture that sampled the sessions, requests recorded without their chain). The verdict then says nothing of the cache side. |
| `load.queue_share` | Mean prefill queue time / mean time to first token. |
| `load.ttft_s`, `.queue_s`, `.compute_s` | The three means behind the shares, in seconds. |
| `load.idle_while_waiting` | Share of scrapes at which one unit of the pool has waiting requests while another has none (and runs fewer than `max_num_seqs`). A scrape counts when the pool's waiting requests add up to one or more: the floor of work of the load numbers. |
| `load.empty_while_waiting` | The same with the stricter idle unit: nothing waits on it and nothing runs. A prefill rank in the middle of a step counts as idle above although it takes no request before the step ends; here it does not. |
| `load.imbalance_p50`, `.imbalance_p90` | Over the scrapes, max / mean over the units of `atom:dp_queued_prefill_tokens`, or of the waiting requests where the engine has no such gauge. Scrapes where it is 0 on every unit do not count, nor those without a queue (under one waiting request in the pool): one unit in the middle of a prefill beside idle ones is a light run, not an imbalance. Left out, and named, when no scrape shows a queue. |
| `load.max_over_mean.<gauge>.p50`, `.p90` | The same for `waiting`, `running` and `queued_prefill_tokens`. |
| `load.forward_max_over_mean` | max / mean over the units of their mean `atom:gpu_forward_seconds`. |
| `load.view_gap_tokens`, `.view_gap_share`, `.view_correlation` | The router's view of the load against the engines': per unit and scrape, `mesh_worker_prefill_tokens` of the router beside the engine's `atom:dp_queued_prefill_tokens`. The mean absolute difference in tokens, that over the engines' mean, and the Pearson correlation. Units are matched by DP rank, so this is given for one prefill engine with DP ranks; a low correlation or a large gap says the router places by a load the engines do not have. |
| `info.estimate_exact`, `.estimate_under`, `.estimate_over` | Shares of requests whose `mesh_route_cache_estimate_error_ratio` is within 1% of the prompt, below -1%, above 1%. The histogram's buckets cannot tell an exact estimate from one within 1%. |
| `decision.policy` | The pool's policy by `mesh_route_branch_total`. |
| `decision.branches.<branch>` | Share of the pool's decisions; `n` is their number. From `mesh_route_branch_total`, or from the decision rows of the window's requests when the run has no scrapes of the router. |
| `decision.selected_active_requests.<branch>` | Mean of `mesh_route_selected_worker_active_requests`. |
| `decision.prefix_match_ratio` | Mean of `mesh_route_prefix_match_ratio`. |
| `decision.session_switch_rate` | `dp_sticky`: `mesh_session_worker_change_total` of the pool over its session requests (`mesh_route_branch_total` of the branches `hit`, `new`, `inherit`, `rebind`, `expired`, `rebalance`). Left out when the counter has no series: no session request changed its worker, or the router does not count it. |
| `decision.session_switches.<reason>` | The same per `reason` of the counter. |
| `decision.prefill_tokens_per_s` | Tokens the engines computed per request / `load.compute_s`: the prefill speed the regret is counted with. |
| `info.comparable_coverage` | Decision records: share of the window's requests whose decision row has `est_cached_tokens` and whose end row has `engine_cached_tokens`. |
| `info.not_comparable.<reason>` | The others, by the first that applies: `no_record`, `no_end`, `no_estimate`, `no_engine_count`. |
| `info.miss_by_reason.<reason>` | Decision records: the prompt tokens the dispatched unit's device tier lacked, over the prompt tokens, by where the router saw them. Walking the prompt from the unit's own device hit: `elsewhere_device` up to the longest device hit of another healthy candidate, `lower_tier` up to what the unit reuses with its share group and store, `peer_lower_tier` up to what another healthy candidate reuses in all tiers, `filtered` up to what an unhealthy candidate reuses, `uncached` the rest; `unknown` the whole prompt when the candidate has no hit key. `agentic`'s device hit of a unit without exact KV events includes the router's prediction. |
| `info.router_miss_by_reason.<reason>` | The router's own count of those tokens, without decision records: each `reason` of `mesh_route_miss_tokens_total` of the pool as a share of the counter's tokens; `n` is the reason's tokens. |
| `decision.regret_p50_ms`, `.regret_p90_ms` | Decision records: over the decisions, estimated prefill completion of the chosen candidate less the best healthy candidate's, where a candidate's is (its in-flight prefill tokens + the prompt tokens it would not reuse) / `prefill_tokens_per_s`. By the router's inputs; the time to load from a lower tier is not counted. |
| `decision.cost_model_error` | Median of abs(estimated - measured) / measured for the chosen candidate, measured = `t_first_byte_ms - t_dispatch_ms` of the end row. Read the regret with it: a large error means the estimate is not the run. |
| `decision.ttft_by_branch.<branch>.mean_s`, `.p50_s`, `.p90_s` | Decision records: the client's time to first token of the window's requests, by the branch that placed their prompt; `n` is their number. Whether the requests a policy sent away from their blocks for a shorter queue (`relocate`) got their first token sooner than those it kept (`hit`) is read here. |
| `decision.sensitivity.reproduced` | `agentic` only: share of the decisions with two or more healthy candidates whose recorded choice has the least cost by the formula of `agentic_cost.md` on the recorded candidates. |
| `decision.sensitivity.<term>_dropped`, `.<term>_doubled` | Share of those decisions whose choice no longer has the least cost when the term is left out or counted twice; terms `inflight`, `miss`, `active`. A term that flips nothing does no work; one that flips much is worth a sweep. Decisions whose rows list a part of their candidates are left out. |
| `overhead.dispatch_wait_ms` | From a request's entry into the router to its first dispatch: the mean of `mesh_router_dispatch_wait_seconds`, or, where the router has no such series (it is not on every route), the mean `t_dispatch_ms` of the decision records' end rows; `source` says which. |
| `overhead.dispatch_wait_share` | That mean / the client's mean time to first token: the router's own part of the time to first token, which is outside `controllable_share`. |
| `shadow` | Only when the decision rows carry a shadow policy's picks: see The shadow policy. |
| `series` | For the page's charts, the three load numbers over the window in at most 60 buckets of whole scrape intervals: `seconds` (the buckets' middles, from the window's start), `idle_while_waiting` (share of the bucket's scrapes), `imbalance` (median of max / mean), `queue_share` (mean prefill queue time over the mean time to first token of the requests whose first token fell in the bucket), each null where a bucket has no value; `bucket_s`; `source`. |
| `validity.ok`, `validity.reasons` | See below. |
| `verdict` | One sentence, see below. |
| `thresholds` | What the verdict calls small or large: `min_controllable_share`, `large_loss_of_computed`, `model_gap_points`, `model_gap_of_computed`, `high_idle_while_waiting`, `high_imbalance_p90` as plain numbers, and `said`, the same in a sentence, which the text form and the page print under the verdict. |

The numbers marked "decision records" are left out, and named, for a run
without them. The regret by the true state of the caches and queues, and
moving a threshold by one step, are not computed yet.

### Validity

`validity.reasons` lists, as `<key>: <why>`, every number that was left out
or should not be relied on, and, as `check: <what>`, every check on the data
that failed. `validity.ok` is false when a check failed; the verdict then
only says so. The checks:

- the window has requests, and at most 5% of them failed;
- every scrape target has two scrapes or more in the window, covers 90% of
  it, has no gap longer than three scrape intervals, and no counter that
  went down;
- a route log covers 98% of the window's requests, and at most 2% of them
  lack a block chain;
- the prefill queue histogram has as many samples as there are times to
  first token, within 5%;
- the ladder is in order: L1 is not above L0, nor L2 above L1, by more than
  5% of what the upper level computes. L0 >= L1 >= L2 holds by what the levels
  are; an inversion is the replay failing on the run, not a result. L3 may be
  above L2, which is the better of two placement rules and no bound: a
  negative routing loss is named, and fails nothing.

Named without failing a check: scrapes that were skipped; fewer than 100
scrapes of the engines' gauges in the window, which make the load numbers a
coarse sample; engines that report more reuse than L0, with the bound of
`L0_at_start` beside it; router or client counts of reused tokens that differ
from the engines' by more than a point; requests left out of the replay
because their hashes have another scheme or block size than most; requests
recorded without their chain, and decision rows that list a part of their
candidates; and what the `shadow` section leaves out or finds different from
the router's counter.

### Verdict

The first of these that applies:

| Condition | Verdict |
| --- | --- |
| `controllable_share` below 25% | The system's bottleneck is not routing. Without `controllable_share` the queue share stands in when it alone reaches 25%; else there is no verdict. |
| The levels were replayed on fewer than 98% of the window's requests (`cache.covered`) | No verdict on the cache side. The engines count the reuse of every request, and levels of a part of them, which also miss what the others left in the caches, do not compare with it: read as they stand they would call the replay model wrong. The verdict names the share, why, and the load numbers, which need no chain. |
| L3 and L5 differ by more than 3 points, or by more than 10% of what the engines compute (1 - L5) | Fix the replay model first. Without L3: L5 above L0 by that much. |
| L0 - L1 large | Capacity is short. |
| L1 - L2 large | The cache is cut into too many units. |
| L2 - L3 large, and L4 off L5 as in the second row | The router's view is off. |
| L2 - L3 large | Affinity is too weak. |
| L2_gpu - L5_gpu large | The reading hangs on what a load costs: the engines load from a peer or a lower tier what the reference placement reuses in place. |
| `idle_while_waiting` above 10%, or `imbalance_p90` above 2 | Affinity is too strong, or the load view is stale. |
| otherwise | Routing is close to the reference. |

A loss is large when the upper level would spare more than 5% of the tokens
the lower level computes: (upper - lower) > 0.05 x (1 - lower). Agentic
prompts reuse 95% and more, so a fixed number of points would hide a routing
change that doubles the prefill work. Without L3 the engines' L5 stands in
for it in L2 - L3, and the verdict says that this difference holds the
routing loss and the model gap together. The levels count a hit in a peer or
a lower tier as reuse, though the engine has to load it. The card does not
know what a load costs against computing the block (a lower-tier hit would
have to be weighed by 1 - load time / compute time, neither of which the run
directory holds), so when the
engines' device tier is far below the reference's it says that, with both
figures, instead of calling the affinity too strong or the routing close.

### The shadow policy

With `--shadow-prefill-policy` the router asks a second policy beside the
prefill policy on every selection, and that policy decides nothing (the flag
comes with the router's shadow policy; what the tool reads of it is in
"router/decisions-*.ndjson", What is read).
The decision rows of the prefill pool
then carry a `shadow` object with its pick, and the card has a `shadow`
section: what that policy would have done differently, over the requests of
the window, by the last attempt of each. A card whose rows have no such
object has no section. Nothing of the section is read by the verdict or
counts for `validity.ok`, and none of its numbers is compared by `doctor
compare` or judged by the gate: what the run measured is the live routing.

| Key | Definition |
| --- | --- |
| `shadow.policy`, `.live_policy` | The shadow policy, and the policy it was asked beside, as the rows name them. |
| `shadow.selections` | The window's requests whose decision row of the pool has the object. |
| `shadow.agreement.agreed`, `.other_target`, `.no_pick` | Shares of them, by the outcomes of `mesh_route_shadow_total`: the shadow picked the unit the live policy selected, another unit, none. `n` is their number. |
| `shadow.agreement.by_live_branch.<branch>.<outcome>`, `.by_shadow_branch.<branch>.<outcome>` | The same shares within the selections of one branch of the live policy, and of one branch of the shadow; the largest branch first. Where both policies keep a session with its prefix, established sessions agree by construction: the live policy's branch tells them from new ones. The shadow's branch says what it picked by. |
| `shadow.agreement.counter.<outcome>` | The router's own count: the growth of `mesh_route_shadow_total` of the pool between its first and its last scrape of the window, as shares; `n` is the count. Left out when `metrics/` has more than one file of router scrapes. |
| `shadow.one_step.tokens_saved`, `.tokens_saved_per_request`, `.share_of_computed` | One step ahead: the prefill tokens the shadow's picks would have saved, or with a minus sign cost, had each been followed alone. Per request with a pick: the prompt tokens it would have reused on the shadow's unit less those it reused on its own, both in the replay of the router's placements (L3); the other unit is looked at when the request looks its chain up, and nothing is changed by it. The sum, the sum per request, and the sum over the tokens these requests computed on their own units. |
| `shadow.one_step.agreed.*`, `.other_target.*` | The same three over the requests on whose unit the shadow agreed, which is 0, and over those it would have sent elsewhere. |
| `shadow.one_step.other_target.reuses_more`, `.reuses_less` | Shares of the latter that would have reused more, and less, on the shadow's unit; `n` is their number. |
| `shadow.one_step.other_target.by_shadow_branch.<branch>.tokens_saved` | Their sum by the shadow's branch. A branch that leaves a request's blocks for a shorter queue (`agentic`'s `relocate`) costs tokens by its nature; what the shorter queue is worth is not in a count of tokens. |
| `shadow.one_step.said` | What the comparison is not, in a sentence. The text form and the page print it under the figure, and the `source` of each number says it in short. |
| `shadow.load.active.busier`, `.idler`, `.same` | Of the selections where the shadow picked another unit: the shares where that unit had more, fewer and as many requests in flight as the live policy's unit, by `active` of the row's candidates, which is what the selection read. `n` is their number. |
| `shadow.load.inflight_prefill.busier`, `.idler`, `.same` | The same by the prefill tokens in flight. |

One step ahead is not a run. Every request went where the live policy sent
it, so each pick of the shadow is set against the caches the live placements
left. Had its earlier picks been followed, its later ones would have met
other caches and other queues: the figure is not what a run under the shadow
policy gives. That is measured by replaying the same trace with the shadow as
the live policy. Left out of the comparison, and named: a request the router
sent to another unit than the live policy selected (DP rank mapping would
have moved the shadow's pick too, and where to is not recorded), and a
request without a chain or whose shadow unit is not one of `units`. Without
L3 there is no comparison.

The rows are set against the router's counter by count, not by time. The
counter's total at a scrape says how many selections the router had counted
by then, and the rows of the pool that carry the object, retried attempts
included, in the order of their `ts_ms`, are those selections: the rows from
the total at the window's first scrape to the total at its last are counted
by outcome and set against the counter's growth. No clock but the router's
is read, so a scrape taken in the middle of the traffic cuts the rows where
it cut the counter. When the two differ, `validity.reasons` names both
counts under `shadow.agreement`, and no check fails: the counter also has
selections that leave no row (one made again before its leg was sent, one
that selected no unit, those of requests the capture left out). A capture
that sampled the sessions is not set against the counter, nor is a run
without scrapes of the router; both are named. The records are read from the
router's start, as the router writes them.

The object's two costs, `cost_live` and `cost_shadow`, are each in its own
policy's unit and are not read.

## scorecard.html

The card as one page, for people: the verdict, four headline numbers, the
ladder as bars of the prompt tokens a request computes at each level (one
axis from zero, the losses named between the bars, the engines' own count in
a second colour), the device tier's part of each level when the run has
tiers, the three load numbers over the window, what a shadow policy would
have done differently when the records carry its picks, what was left out,
and every number with its samples and its source. The file is self-contained: style
and charts are inline, it loads nothing and runs no script; a mark's figures
show when it is pointed at.

## Comparing runs

```bash
doctor compare [<config>=]<dir> [<config>=]<dir> ... [--output <dir>] [--json]
```

Each `<dir>` holds a `scorecard.json`: a run directory `analyze` wrote into,
or its `--output`. Runs of one configuration are its rounds. The
configuration is the name before `=`, else `config` of the run block, else
`<scene>_<policy>`; the first one is the baseline. The command prints the
text form, or the JSON with `--json`, and writes `comparison.json` and
`comparison.txt` with `--output`.

| Key | Meaning |
| --- | --- |
| `baseline` | The first configuration. |
| `configs.<config>.runs[]` | Per round: `name` (its directory), `ok` (the card's `validity.ok`) and `verdict`; and `shadow` when the card has that section: the shadow `policy`, its `agreed`, `other_target` and `no_pick` shares and `tokens_saved_per_request`. |
| `configs.<config>.run` | `backend`, `model`, `commit`, `nodes` of the first round's card, and `hosts`: the hosts of its units. |
| `flags[]` | `not comparable: ...` for a round whose card has no verdict, and for runs that differ in backend, model, hosts, commit or nodes: a difference between such runs is not the configuration's. `note: ...` for scenes that differ, and for cards with a shadow policy, with the policy of each configuration. |
| `comparable` | False when a flag says `not comparable`. The numbers are given all the same. |
| `metrics.<path>.configs.<config>.values[]` | The number at `<path>` of each round's card, in the order of `runs`; null where a card lacks it. `<path>` is the number's key path in `scorecard.json`, and every number of a card is compared but those of its `shadow` section. |
| `metrics.<path>.configs.<config>.mean`, `.spread` | The mean of the rounds that have the number, and max - min of them when there are two or more. |
| `metrics.<path>.noise`, `.noise_from` | The widest `spread` among the configurations, and whose it is. Absent when no configuration has two rounds. |
| `metrics.<path>.configs.<config>.diff` | For a configuration other than the baseline: its mean less the baseline's. |
| `metrics.<path>.configs.<config>.ratio` | `diff` / `noise`, when the noise is not 0. Below 1 the difference is inside what rounds of one configuration differ by. |
| `metrics.<path>.configs.<config>.round_diffs[]` | When the configuration has as many rounds as the baseline: round by round, its number less the baseline's. |

The text form gives, per number of the scorecard's text, the noise and one
line per configuration: the mean, the rounds in brackets, the difference
and its multiple of the noise. Two rounds are the least that give a noise;
it says how far two runs of one configuration lie apart, not how a mean of
many would.

A shadow policy decides nothing, so two runs that differ in their shadow
sections alone are the same live routing. The section's numbers are not
among `metrics` and add nothing to the noise; the text form gives them under
their run, marked as not compared.

## Running an A/B plan

```bash
doctor ab <plan.json> [--dry-run] [--jobs N]
```

An A/B protocol as a runner: two runs of one
configuration first, to measure the noise; then the configurations in
alternation, three rounds each at least; `analyze` after every run and
`compare` at the end. The runner starts no engine and takes no GPU. A lease,
a launcher or the mocker's scenario runner is the business of the command
the plan names. The plan is a JSON file:

| Key | Meaning |
| --- | --- |
| `configs` | Required: `{<name>: {"command": <template>}}`, two or more; the first is the baseline. The shell runs the command in the plan's directory, and it must leave a run directory at `{run}`; `{config}`, `{round}` and `{name}` are filled in too, and any other brace is left to the shell (`${HOME}`). With `"import": {"set": {<key>: <value>}, "requests": <file>}` beside the command, what it leaves at `{run}` is a delivered directory, and the runner builds the run directory from it as `doctor import` does. |
| `rounds` | Rounds of each configuration: 3, the least, by default. |
| `order` | The rounds as a list of configuration names, each equally often. Without it each round reverses the one before (A B, B A, A B), so that a drift over the session does not favour one side. |
| `noise` | The configuration that is run twice first; the baseline by default. |
| `out` | Where the run directories go, relative to the plan; `<plan name>_runs` by default. |
| `jobs` | Processes for each replay. |

`--dry-run` prints the schedule, a run and its command per line, and runs
nothing. Every run directory is kept, with its three scorecard files. The
runner writes `ab_report.json` and `ab_report.txt` at the end, also when it
is interrupted. Run the plan again
to resume it: a run that has a scorecard is kept, one that failed or was not
reached is run, and what a failed attempt left is renamed
`<run>.failed-<n>`. The exit status is 0 with a conclusion, 1 without one,
2 for a plan that cannot be read.

| Key of `ab_report.json` | Meaning |
| --- | --- |
| `plan`, `baseline` | The plan's name and its first configuration. |
| `schedule[]` | Per run, in order: `run` (its directory), `kind` (`noise` or `round`), `config`, `round`, `command`, and once it ran `status` (`done` or `failed`), `ok` (the card's `validity.ok`), `kept` (analyzed by an earlier invocation), `why` (of a failure). |
| `comparison` | As `comparison.json` above, of the rounds, with the noise pair as the configuration `noise`. |
| `controllable_share.<config>[]` | The controllable share of each round, to read the result by: with a small share a difference has no room. |
| `cards.<run>` | The path of each run's `scorecard.json`. |
| `rounds_won.<path>.<config>` | `won` of `of`: the rounds in which the configuration's number is better than the baseline's of the same round. For the numbers that have a better side: more reuse (L3, L5, the device tier, the efficiency, exact estimates), less time, queue, idleness, imbalance and regret. |
| `conclusion.<path>.<config>` | `better` or `worse` when every round agrees and the difference of the means is beyond the noise; else `within the noise`, which says the system has no margin there, not that the configuration does nothing. |
| `why_no_conclusion[]` | Present, with `conclusion` null, when a run failed or was not run, a card has no verdict (requests failed, records dropped, scrapes with gaps), or the runs differ in backend, model, hosts, commit or nodes. The numbers are given all the same. |

## The gate

```bash
doctor gate <dir> [<dir> ...] --baseline <file> [--output <dir>] [--json]
doctor gate <dir> [<dir> ...] --baseline <file> --update-baseline
```

The judgment of the routing gate: the scorecards of a scenario-by-policy
matrix against a baseline file kept in the repository. A cell is a `scene`
and a `policy` of the cards' `run`. Several cards of one cell are its first
measurement and its retries, in the order given: the gate runs nothing and
retries nothing, that is its caller's. An attempt passes when its card has a
verdict (`validity.ok`) and every number that judges is within its
tolerance; a cell passes when any attempt does; the gate passes when every
cell of the baseline does. A cell of the baseline without a card fails; a
card without a baseline is listed and fails nothing. The command prints
markdown fit for an issue body, or the JSON with `--json`, writes `gate.json`
and `gate.md` with `--output`, and exits with 0 for a pass and 1 for a fail.

The baseline file:

```json
{"format": 1, "cells": {"<scene>": {"<policy>": {
  "cache.L5": {"baseline": 0.967, "direction": "higher", "tolerance": {"points": 0.5}, "judges": true},
  "load.ttft_s": {"baseline": 1.2, "direction": "lower", "tolerance": {"share": 0.2}, "judges": false}
}}}}
```

Per number of the scorecard, by its key path: the `baseline`; the
`direction` that is better, `higher` or `lower`, where only the other side
is out of tolerance, or `equal`, where both are; the `tolerance`, as
`points` (hundredths of the number, for shares of 1) or as a `share` of the
baseline; and whether the number `judges` (the default) or only informs.
Numbers that do not depend on the machine's load should judge: the levels,
the shares of the branches, the estimate's exactness. Times and the load
numbers should only inform.

`--update-baseline` writes the file from the cards, a cell's first card
giving the values, for a person to review before it is committed. An entry
that exists keeps its direction, tolerance and `judges`; a number without
one gets the entry `DEFAULTS` of `gate.py` has for it: the levels, the
efficiency, the estimate's exactness and the shares of the branches judge,
the controllable share, the time to first token and the load numbers inform.
Nothing of the file is dropped: a cell that has no card this time, and an
entry whose number the card lacks, stay as they were. A first card without a
verdict is not a reference: the update is refused with exit status 2, names
the card, and leaves the file as it was. The command prints one line per
cell: the card it took, the entries it added and changed, and in capitals
what it kept without a card or a number.
No number of a card's `shadow` section is
judged or written into a baseline, and a baseline with an entry for one is
refused with exit status 2: a shadow policy decides nothing.

The workflow `.github/workflows/atomesh-routing-gate.yaml` runs the gate by
hand (`workflow_dispatch`), on a hosted runner without a GPU: it builds the
router and the mocker, runs the scenario matrix, analyzes each run, judges
the cards against `.github/scripts/atomesh/routing_gate_baseline.json`, and
uploads the cards, their pages and the judgment. It calls the mocker's
scenario runner, `atomesh-mocker scenario <file> --out <dir> [--policy
<name>] --atomesh <router>`, for every file of `atom/mesh/mocker/scenarios/`,
and again, by policy, for the cells that are out of tolerance
(`run_<scene>_<policy>.retry<n>`). A scenario runner that exits non-zero
fails the job once the baseline has cells, unless a cell of its file was run
again and that runner ended with 0. The baseline file has no cell yet, so
nothing is judged and nothing fails but a run that leaves no scorecard: a run
with `update_baseline` gives the file to review and commit. The workflow has
no schedule until a reviewed baseline is committed; its header says so.

| Key of `gate.json` | Meaning |
| --- | --- |
| `pass` | Whether every cell of the baseline passed. |
| `cells[]` | Per cell of the baseline: `scene`, `policy`, `pass`, `attempts[]`, and for a failed cell `why` and `offending[]`, the judging numbers out of tolerance in every attempt. |
| `cells[].attempts[]` | Per card: `card` (its directory), `valid`, `pass`, `out[]` (judging numbers out of tolerance), `informs_out[]`, and `metrics.<path>`: `value` (null when the card lacks it), `baseline`, `allowed` (the tolerance as a difference), `direction`, `unit` (`points` or `share`), `judges`, `within`. |
| `unjudged[]` | `<scene>/<policy>` of the cards that have no baseline. |

## The cache model

`cache_model.py` is the model the replay runs, and
`atom/mesh/mocker/fixtures/cache_model_vectors.json` states its rules and the cases an implementation must pass; the mocker's
virtual workers implement the same model in Rust. The replay uses it as a
caller that knows the run's times (rules 9 to 11 of the vectors): a request
looks its chain up and takes hold of the prefix it reuses when the engine
admits it, and the blocks it computes enter the cache at its first token,
since an engine has a block only once its prefill ran; a request without a
first-token time adds them at its start. The admission is the first token
less the request's prefill: the tokens it computed (the client's count, where
that is the engines' own; else the engines' mean) at the engines' prefill
speed, which is what they computed a request over their mean prefill time.
Requests take their turn in the order of their admissions, and hold nothing
while they queue. Where the engines' prefill time is not known the lookup is
at the request's start, which under a queue reads low, and the card says so;
every level's `source` says which rule it was replayed by. The
block that holds the prompt's last token is never counted as reused, as an
engine computes that token again; which block that is goes by the token count
the chain was hashed from, the router's for a chain of its records, else the
client's. For a prefill pool a unit lets go of a
request's blocks at its first token, for a regular pool at its end, after the
output's blocks joined the chain. The first-token times are the run's own:
under a reference placement the requests would have queued differently.

## Building a run directory

```bash
doctor import <delivered dir> --out run_<scene>_<policy> [--requests <file>] [--set key=value ...]
doctor chains run_<scene>_<policy> --dataset <directory of the AgentX dataset's .arrow files>
doctor scrapes <server_metrics_export.json> --out <dir>/metrics [--name <endpoint URL>=<file name> ...]
```

`import` links `metrics/` and `router/` of a delivered directory into a new
one, converts the client's per-request output to `bench/requests.jsonl.gz`,
and writes `config.md`: the delivered text, and a `run` block with what the
data says. It takes scene and policy from the directory name and the router's
branch counters, bench start, end and warm-up from the client output, model
and units from the router's counters, backend, `targets` and the KV capacity
from the engines' scrapes (ATOM: `atom:scheduler_kv_cache_blocks`; vLLM: the
block pool, `num_gpu_blocks` and `block_size` of `vllm:cache_config_info`, and
the host tier of `vllm:simple_kv_offload_info`; ATOM does not export its
block size, so `block_tokens` has to be given). `--set` gives or overrides a key. When a required
key is still missing it says which and exits with 2; it writes nothing into
the delivered directory. Client outputs it reads: aiperf's and AgentX's
`profile_export.jsonl` (also `.gz`, and `.zst` with the `zstd` command), and
the JSON of `vllm bench serve --save-result --save-detailed`, which has no
wall-clock times and needs `--set bench_end_utc=`.

`chains` writes `bench/chains.jsonl.gz` for requests replayed from the AgentX
trace dataset, whose requests carry hash ids of 64-token blocks. It follows
the message layout the client sends: a session's first request is one user
message and later turns append messages, so two sessions share KV only inside
their first messages, however many hash ids they have in common. This is the
only command that needs a package, `pyarrow`, to read the dataset.

`scrapes` turns the server metrics export of an aiperf run (`--server-metrics`)
into scrape files, one per endpoint, with running totals from the export's
first second.
