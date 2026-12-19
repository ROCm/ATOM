# doctor analyze: the routing scorecard

`doctor analyze <run dir>` reads the run directory of an ATOMesh routing test
and says how much of the time to first token routing can move, how much prompt
reuse the run got against what the same requests could get, where the rest was
lost, and how evenly the load was spread; what the system leaves to routing
(whether the queue is capacity, where the time to first token goes, what the
decode side does with its batch); and, for a run whose router asked a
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

## Exit statuses

| Status | Meaning |
| --- | --- |
| 0 | Done. For `gate`: every cell of the baseline passed. For `ab`: the report has a conclusion. |
| 1 | A judgment that is not met. `gate`: a cell failed; with `--update-baseline`, the file is written without a cell whose cards have no verdict. `ab`: no conclusion. |
| 2 | An input cannot be read: one line on standard error, `doctor <command>: <what is wrong>`, with the file's name where a file is at fault and the line's number where a line is. The inputs this holds for are listed below. A command line that cannot be read ends with 2 as well, under the usage text. |
| 3 | A fault of the tool, under Python's traceback: every error that is not listed below. It is never 1, so that no fault reads as a judgment. |

Status 2 is what these end with, and nothing else of what a command reads:

- `config.md` that is missing, has no `run` block, lacks a required key, has
  a time or a warm-up that is no number of seconds, leaves no window, or has
  a `max_num_seqs` that is no number of requests or a `block_tokens` that is
  no number of tokens;
- `bench/requests.jsonl` that is missing, has a request without
  `t_start_ms`, or has one whose `t_start_ms` or `ttft_ms` is NaN or
  infinite; a line of it or of `bench/chains.jsonl` that is not a JSON
  object; a chain that cannot be built, as it continues itself or a request
  that is not there, or keeps more blocks than that request has;
- a file of `metrics/` without the header line of a scrape, with a header
  whose stamp is no time, or with a sample the tool reads whose value is no
  number, or is NaN or infinite;
- a number of the card that comes out NaN or infinite, as an `e2e_ms` of
  `bench/requests.jsonl` that is NaN makes it (see Validity): no card is
  written;
- a line of a file of decision records that is JSON and no object (a line
  that is not JSON is skipped, see "What is read");
- a line of `router/route.log` whose time is no time;
- any of these files that cannot be opened, and a compressed one (`.gz`) that
  ends early, is not gzip or is damaged;
- a `scorecard.json` that is missing, is not JSON or is no JSON object; for
  `gate` one without `run.scene` and `run.policy`; for `compare` one without
  `validity` or `verdict`, and fewer than two of them;
- a baseline file that is missing, is not JSON, has no `cells`, states
  another `format` than 1, or has an entry of another form than "The gate"
  gives (a `baseline` that is NaN or infinite among them), or one for a
  number of the `shadow` section;
- a plan that is missing, is not JSON or is no JSON object; one with a key
  of another form than "Running an A/B plan" gives (`configs` that is no
  object, `rounds` or `jobs` that is no whole number, an `order` that is no
  list, `noise` or `out` that is no text; a key that is null counts as not
  given); one with fewer than two configurations, with a configuration that
  has no command or is called `noise`, with a `noise` key that names none
  of them, with fewer than three rounds, or with an `order` that does not
  name every configuration equally often;
- for `import`, no client output under the delivered directory, one without
  wall-clock times, a `.zst` one without the `zstd` command, one that cannot
  be opened or read to its end, a line of it that is not JSON (the whole
  file, for the JSON of `vllm bench serve`), and a required key that is
  still missing; for `scrapes`, an export that cannot be opened or read to
  its end, or is no JSON object; for `chains`, no `pyarrow`; a `--set` or a
  `--name` that is no pair with `=`.

Status 3 is what the rest ends with. Known of it: a value of another type
than this document gives (in the decision records a `candidates` that is no
array or a `capture` that is null; in `bench/chains.jsonl` a `hash` that is
no object; in `bench/requests.jsonl` a time that is null), and a client
output or an export whose JSON is of another form than its writer gives it.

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
| `block_tokens` | Tokens in one of those KV blocks. A value that is no number of tokens stops the tool. |
| `lower_tier_blocks` | Blocks of the tier below the device tier (host memory, a Store): `<blocks>` for a tier per unit, `<blocks> shared` for one tier all units use; `unbounded` for either. |
| `share_groups` | Units whose device tiers see each other, joined by `+`; groups separated by spaces. |
| `max_num_seqs` | Requests a unit runs at once. Without it a unit counts as idle whenever nothing waits on it, and nothing says that requests wait for a slot (`load.misplaced_wait`). A value that is no number of requests stops the tool. |
| `sessions` | The sessions the client holds at a time (its concurrency), for a client that sends a session's next request when the last has ended. With it the card says how many of them are between two requests (`client.between_requests`). |
| `pd_dispatch` | P/D only: when the router sends the decode request. `together`: with the prefill request, so the decode engine holds the request while the prefill engine works (the default for `vllm`). `after_prefill`: once the prefill engine has answered (the default for `atom` and `mocker`). `path.handover_s` and `path.outside_engines_s` go by it. A pair that sends the decode request while the prefill engine computes (ATOM's early handoff) is neither order: such a run has no hand-over figure, and on ATOM no `path` section at all (see `path.engine_ttft_s`). |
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
skipped and counted; a header line whose stamp is no time, and a sample the
tool reads whose value is no number, end the command (see Exit statuses).
The router's file is the one with `mesh_` series; the
counters of several such files are added, as those of several routers, and
the card names them: `doctor scrapes` also writes a file for a router the
client scraped, which must not stay beside the run's own scrapes of it. An
engine's file is `prefill`, `decode` or `regular` by `targets`, or by the
start of its name. A file with neither is not read and is named in
`validity.reasons`.

Counters and histograms are read as their increase between the first and the
last scrape inside the window, with `router_metrics_delta.py` of this
directory; gauges are read at every scrape. A unit of the pool is a scrape
target, or one `dp_rank` (or `rank`) label value inside an ATOM target that
serves several ranks, or one `engine` label value inside a vLLM target that
serves several engines.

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
fails a check. A line that is JSON and no object, and a compressed file that
ends early or is damaged, are not what a router that stopped leaves: they
end the command (see Exit statuses). Every row has `row`, its kind: `meta`
(first row of a file),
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
| `policy`, `branch` | string | As in `mesh_route_branch_total`. | Without `branch` the row is counted under the branch `unnamed`. Without `policy` the policy is named as null. |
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
| `unit` | string, unit | The candidate's unit. | The candidate matches no unit: it is not the chosen, the dispatched or the shadow's unit of any row, also not of a row that names none. |
| `healthy` | boolean | Whether the policy could pick it. | true. |
| `active` | integer, requests | Requests in flight on it at the selection. | 0; no shadow load by requests. |
| `inflight_prefill` | integer, tokens | Prompt tokens sent to it whose prefill has not finished. | 0; no shadow load by tokens. |
| `gpu`, `group`, `store`, `predicted` | integer, tokens | Prompt tokens the policy counts as reusable on it, by tier: its device cache, a cache it shares with other ranks, the store its engine loads from, the router's prediction from the prompts it sent there. Their sum is what the unit could reuse. | 0 each; a candidate with none of the four is one the router knows nothing of (`unknown` in the miss by reason). |

`shadow` (rows of the pool that has a shadow policy):

| Key | Type | Meaning | Without it |
| --- | --- | --- | --- |
| `shadow.policy` | string | The shadow policy. | Named as null. |
| `shadow.chosen` | string, unit | The unit it would have selected. | Outcome `no_pick`. |
| `shadow.branch` | string | The shadow policy's own branch for the request. | Counted under the branch `unnamed`. |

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

Two requests of a P/D run with a shadow policy, complete in the keys above.
The capture lists two candidates a row at most: for the first request the
prefill policy weighed eight, so the row lists two and says `candidates_total`;
the rows that list all their policy weighed say none.

```json
{"row": "meta", "ts_ms": 1796000000000, "capture": {"sample": 1.0, "max_candidates": 2}, "policies": {"prefill": {"name": "agentic", "params": {"request_token_equivalent": 256}}, "decode": {"name": "dp_sticky", "params": {}}}, "hash": {"scheme": "router", "block": 16}}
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
weighed (`--decision-record-max-candidates`, 16 by default). A row that lists
a part of them lists as many as it may and says how many there were, with
`candidates_total`; a row that lists them all has no `candidates_total`. The
chosen and the dispatched unit,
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
number that cannot be computed is absent and named in `validity.reasons`;
without scrapes of the pool's engines, or for a backend whose metric names
are not mapped, that is `controllable_share` and the sections `load`,
`capacity`, `path` and `decode`.

| Key | Definition |
| --- | --- |
| `run` | `scene`, `policy`, `backend`, `model` of config.md and `pool`: `prefill` when the run has a prefill pool, else `regular`. Everything below is about that pool. Also `units` as a list, and `config`, `commit`, `nodes` when config.md has them. |
| `window.start_utc`, `.warmup_s`, `.end_utc` | As in config.md. |
| `window.seconds` | Length of the window. |
| `window.requests` | Requests of the window. |
| `window.joined` | Share of them with a decision row for the pool, or a line of the route log with their request id; `source` says which. |
| `window.matched_by_time` | In place of `window.joined` for a route log without request ids: the share of the window's requests a line was matched to by time and arrival order. Not a join. |
| `window.untokenized` | Where the chains are the decision records': the share of the window's requests that have a decision row and no chain, as the router did not have their tokens in time for the record; `n` is their number. |
| `controllable_share` | (mean prefill queue time + mean prefill compute time) / mean time to first token. Engine histograms of the pool: `atom:request_queue_time_seconds` and `atom:prefill_request_gpu_forward_seconds`, or `vllm:request_queue_time_seconds` and `vllm:request_prefill_time_seconds`. Time to first token from the client, else `mesh_router_ttft_seconds`. Means, not sums, so that scrapes and client output need not cover the same instants. An engine with pipeline stages (`pp_rank`) records the compute time once per stage, and the stages work on the chunks of one request at the same time: their means together are the most the compute took, the longest stage's mean the least. The compute time is then the engines' own mean `atom:time_to_first_token_seconds` less their mean queue time, kept between those two ends; where the engines record no time to first token for about as many requests (within 5%), `load.compute_s` and the share are left out, and the two ends named. A share above 1 is left out and named: the engines' times are a part of the time to first token. |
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
| `cache.rr_measured`, `.efficiency_measured` | When `run_<scene>_round_robin` lies beside `run_<scene>_<policy>` (or beside its retry, `run_<scene>_<policy>.retry<n>`): its L5, and (L5 - rr_measured) / (L2 - rr_measured). Measured in another run, not replayed, so these two numbers depend on the directory's name and neighbour; nothing else on the card does. The round-robin run itself and its retries have neither: a retry is not measured against the attempt it replaces. A round-robin run that cannot be read leaves them out, with the reason in `validity.reasons`, and fails nothing. |
| `cache.miss_per_request.<level>` | Prompt tokens a request computes on average at that level. |
| `cache.headroom` | (`miss_per_request.L5` - `miss_per_request.L2`) / `miss_per_request.L5`: the share of the tokens the engines compute that the reference placement would not compute. It holds two things together: what routing could still gain on the cache side, which is the router's placements against the reference (L3 against L2), and the replay's model gap, the engines against the replay of those placements (L5 against L3). On a card whose verdict is to fix the replay model first it is mostly the second, and says little of routing. Negative where the router reuses more than the reference: L2 is a reference and no bound. What routing could gain on the load side lies between `load.misplaced_wait` and `load.misplaced_wait_bound`, within what `capacity.utilization` leaves. |
| `cache.headroom_routing` | (`miss_per_request.L3` - `miss_per_request.L2`) / `miss_per_request.L5`: the first of the two parts alone. Only with L3. |
| `cache.block_tokens`, `.resolution` | The tokens of one block of the requests' chains, and that over `miss_per_request.L5`. A level counts what a request computes in whole blocks, and the block of the prompt's last token always: it is no nearer the engines' count than one block a request. A headroom, or a difference between a level and L5, below `resolution` is not a finding; this is why the engines can report a little more reuse than L0. |
| `cache.headroom_gpu` | L2_gpu - L5_gpu: the same question in points of the device tier, with the model gap in it as well; only with a lower tier or share groups. |
| `cache.covered` | Only when the levels were replayed on fewer than 98% of the window's requests: that share, `n` the requests replayed, and `why` in words (a capture that sampled the sessions, requests recorded without their chain). The verdict then says nothing of the cache side, and the numbers that set a level against the engines' count are left out, and named: `cache.model_gap`, `cache.headroom`, `cache.headroom_routing`, `cache.headroom_gpu`, `cache.efficiency_observed`, `cache.efficiency_observed_gpu` and `cache.efficiency_measured`. |
| `load.queue_share` | Mean prefill queue time / mean time to first token. |
| `load.ttft_s`, `.queue_s`, `.compute_s` | The three means behind the shares, in seconds. |
| `load.queued` | Share of the scrapes at which a request waits in the pool: its waiting requests add up to one or more, the floor of work of the load numbers. |
| `load.idle_while_waiting` | Share of all scrapes at which one unit of the pool has waiting requests while another has none (and runs fewer than `max_num_seqs`); the pool's waiting requests add up to one or more at such a scrape. It is a share of all scrapes, so a run that seldom queues reads low whatever its placement: divide by `load.queued` for the share among the scrapes with a queue, or compare runs of different load by `load.misplaced_wait`. |
| `load.empty_while_waiting` | The same with the stricter idle unit: nothing waits on it and nothing runs. A prefill rank in the middle of a step counts as idle above although it takes no request before the step ends; here it does not. |
| `load.misplaced_wait` | Of the requests waiting at the scrapes that show a queue, the least a placement loses: those a unit could have taken at once. A unit that has none waiting and runs none takes one request. With `max_num_seqs`, a unit that has none waiting also takes one request for each slot it has free, of the requests that wait on a unit that runs `max_num_seqs` (those wait for a slot); the figure is the larger of the two counts. `n` is the waiting requests summed over those scrapes. |
| `load.misplaced_wait_bound` | The most: every request that waited at a scrape where a unit had none waiting and ran none; else, with `max_num_seqs`, the requests that waited on a unit that ran `max_num_seqs` at a scrape where a unit with none waiting ran fewer. What a better placement spares lies between the two figures; the rest of the queue is capacity, or the order of service. Both go by one rule, which the card cannot check: a unit that runs something takes no request sooner for being sent one (it is in the middle of a step), unless requests wait for a slot and it has one free. Without `max_num_seqs` nothing says that a unit is full, and a queue for a slot beside free slots is not seen. Left out, with `load.misplaced_wait`, and named: when no scrape shows a queue, when a scrape target of the pool lacks one of the two gauges, when a unit inside a target (a DP rank of an engine) reports its waiting requests and never its running ones beside ranks that report both, when the scrapes hold fewer units than `units` names, and with one unit. Where a gauge is not the pool's (a target or a rank without it, or fewer units than `units` names), its mean is left out as well (`load.waiting_requests`, `load.running_requests`). The reason names the file that lacks the gauge, and a rank by the label of its series (`dp_rank 1`). |
| `load.units_in_step` | Only for a pool whose units inside one scrape target run their batches in one step (the DP ranks of an ATOM engine): the most such units in a target, `n` the targets. A rank with nothing waiting steps when its engine's busiest rank does, and a request waits for that step. The four numbers above are then of the run they are read on: `validity.reasons` says so, `doctor compare` flags it, and `doctor ab` judges no round by them. |
| `load.imbalance_p50`, `.imbalance_p90` | Over the scrapes, max / mean over the units of `atom:dp_queued_prefill_tokens`, or of the waiting requests where the engine has no such gauge. Scrapes where it is 0 on every unit do not count, nor those without a queue (under one waiting request in the pool): one unit in the middle of a prefill beside idle ones is a light run, not an imbalance. Left out, and named, when no scrape shows a queue. With fewer requests waiting than units it reads units / requests at the least, however they are placed: the verdict prints it and decides nothing by it. |
| `load.max_over_mean.<gauge>.p50`, `.p90` | The same for `waiting`, `running` and `queued_prefill_tokens`. |
| `load.forward_max_over_mean` | max / mean over the units of their mean `atom:gpu_forward_seconds`. |
| `load.queue_slowest_s`, `.queue_fastest_s`, `.queue_slowest_over_fastest` | The largest and the smallest of the units' mean queue times over the window, and their ratio: whether the requests of one unit wait longer than those of another over the whole run, which the spread of the queues at the scrapes does not say. A unit is a scrape target, or a unit label of its queue-time histogram where the engine has one; a unit with fewer than 30 requests does not count, and with fewer than two units the three are absent. |
| `load.waiting_requests`, `.running_requests` | The requests waiting and running in the pool, its units together: the mean over the scrapes. A waiting request of an ATOM engine is one in either of the states `waiting` and `waiting_kv` of `atom:scheduler_requests`. The second holds the requests that wait for KV from elsewhere: on a prefill engine the load from a store its ranks share, on a decode engine the prefill's hand-over. Such a request has its unit and goes into one of its next batches, so a unit that holds one is not a unit without a queue, and every number made of the waiting requests counts both states. The two are not told apart: a unit whose requests all wait for a load reads as one with work waiting. |
| `capacity.computed_tokens_per_s`, `.computed_tokens_per_s_per_unit` | Prompt tokens the pool's engines computed (their prompt counter less the two reuse counters of L5): each scrape target's increase over the seconds between its own first and last scrape of the window, the targets added up; and that per unit. The increase is read of a series that a `# TYPE` line calls a counter (see metrics/): a file whose prompt counter has no such line in its first and in its last scrape of the window has none. It is named, its tokens are not in the two rates, and where no file has an increase the two and `capacity.utilization` are left out. |
| `capacity.backlogged_tokens_per_s_per_unit` | What a unit computes with work waiting: the prompt tokens computed over the scrape intervals at both ends of which every unit of a scrape target has a request waiting, per unit and second. The rule asks for every unit of a target because an engine's token counters are of its ranks together. It is the run's own measure of a unit's capacity, and is left out, and named, with fewer than 60 unit-seconds of such intervals. An engine counts a request's tokens when it admits the request, and a unit computes more a second the more requests it has to fill its steps with: on a lightly loaded run the figure reads below what the same unit computes under a standing queue, on a saturated run it is the capacity. |
| `capacity.backlogged_share` | The share of their time the units have a request waiting: of a unit's own ticks, those at which its gauge of waiting requests is 1 or more (for a gauge that is the mean of a slice: one or more on average), and the mean of that over the units. A tick is one scrape interval (see metrics/) and holds one scrape of a unit, the later one where two fall into it: with a scrape loop that jitters a unit has a few ticks fewer than scrapes. Every unit is read by its own gauge, whether it is a scrape target or one rank of an engine, so one pool reads the same on either backend, and at any scrape interval. `n` is the ticks of the units together; fewer than 100 of them for a unit are named as a coarse sample. Left out, and named, when a scrape target of the pool has no such gauge. At 0.9 and above the verdict calls the pool saturated: a request waits on its units nearly all the time, so its queue is capacity, which no placement removes. |
| `capacity.utilization` | `computed_tokens_per_s_per_unit` / `backlogged_tokens_per_s_per_unit`: what the units computed over the window against what they compute with work waiting. |
| `capacity.queue_over_compute` | `load.queue_s` / `load.compute_s`. |
| `path.engine_ttft_s`, `.render_s`, `.engine_other_s` | Of the engines that compute the prompt: the mean of their own time to first token (`atom:time_to_first_token_seconds`, `vllm:time_to_first_token_seconds`); of their rendering of the request (`vllm:request_render_duration_seconds`; ATOM has no such histogram); and what of the first is neither rendering, `load.queue_s` nor `load.compute_s`. The whole `path` section needs that time to first token of the engines. ATOM records it in its HTTP entry point, for the requests whose first token it sends itself: a run over the gRPC link has no such series, and neither has an ATOM prefill engine that hands over early, which answers before it records the time. Such a run has no `path` section, and the card names the series; nor has a run on the mocker, whose virtual workers export none. |
| `path.decode_ttft_s`, `.decode_render_s`, `.decode_queue_s`, `.decode_compute_s` | P/D: the same means of the decode engines. |
| `path.handover_s` | P/D: from the prefill engine's answer to the decode engine admitting the request. The decode engines' mean rendering and queue time, less `path.engine_ttft_s` where the decode request is sent together with the prefill request (`pd_dispatch` of config.md). |
| `path.decode_first_s` | P/D: `path.decode_ttft_s` less the decode engines' rendering and queue time: the decode engine's prefill of what the hand-over left it, and its first step. |
| `path.outside_engines_s` | The mean time to first token less `path.engine_ttft_s`, and for P/D less `path.handover_s` and `path.decode_first_s`: the router's preparation and selection, and the network. With it the parts add up to the time to first token: outside the engines, rendering, queue, compute, the engines' other, and for P/D the hand-over and the decode engine's first step. When the parts overlap by more than 5% of the time to first token, the decode request is not sent as `pd_dispatch` says: this number and `path.handover_s` are left out, and named. |
| `decode.batch` | The requests a decode unit decodes at once: the mean of the running-requests gauge over the scrapes and the decode units. The decode units are those of the files of `metrics/` with the role `decode`, and for a regular pool the pool's own. The running requests of a regular pool are in prefill as well as in decode: there the batch is the requests a unit runs, not those it decodes at once, `decode.token_interval_ms` and `decode.step_fit` are left out, and named, and ATOM's `decode.step_ms` holds the prefill forwards too. |
| `decode.batch_max_over_min` | Max / min over the decode units of their mean batch. Ranks that step together run at the pace of the fullest. |
| `decode.output_tokens_per_s_per_unit` | `atom:generation_tokens_total` or `vllm:generation_tokens_total` of the decode engines over the seconds between the window's first and last scrape, per unit. |
| `decode.token_interval_ms` | `decode.batch` / `decode.output_tokens_per_s_per_unit`: the mean time between two tokens of a request. |
| `decode.step_ms` | The mean of `vllm:inter_token_latency_seconds` of the decode engines (the time between two outputs of a request, which is one step of its engine), or of their `atom:gpu_forward_seconds` (one forward; the `pp_rank` stages of a pipeline added up). |
| `decode.step_fit.intercept_ms`, `.per_request_ms`, `.r2` | Least squares of the step on the batch over at most 60 buckets of the window: a step with nobody decoding, what each request of the batch adds to it, and the share of the variance the line explains. The step of a bucket is made as `decode.step_ms`, its stages added up. Left out, and named, with fewer than 10 buckets or with a batch that varies by less than 20% of its mean. |
| `decode.reused_in_place`, `.loaded` | P/D: of the prompt tokens the decode engines looked up, the share their own device tier held, and the share they loaded: the KV the prefill engines handed over, or a lower tier. The second is given for vLLM, whose `vllm:external_prefix_cache_hits_total` counts both. ATOM's `atom:prefix_cache_offload_tokens_total` counts the reuse from a lower tier and not what was handed over, so on `atom` and `mocker` it is left out, and named: the two shares would not add up to what the engines did not compute. |
| `client.ttft_s`, `.ttft_p50_s`, `.ttft_p90_s` | Mean, P50 and P90 of the time to first token of the window's requests, from `bench/requests.jsonl`, in seconds. They need no engine scrapes. |
| `client.itl_ms`, `.itl_p90_ms` | The time between two tokens of an answer, (`e2e_ms` - `ttft_ms`) / (`output_tokens` - 1) of each of the window's answers of two tokens or more: the mean and the P90 over the answers, in milliseconds. |
| `client.interactivity_p90` | 1000 / `client.itl_p90_ms`: tokens a second. |
| `client.request_s` | Mean `e2e_ms` of the window's answers, in seconds. |
| `client.before_first_token`, `.after_first_token` | Where the client's requests are at a time, as means over the window: the answers' `ttft_ms`, and their `e2e_ms` - `ttft_ms`, each summed over the window's answers and divided by the window's seconds. The first is the requests that wait for their first token at a time, the second those that are being answered. |
| `client.between_requests` | `sessions` of the run block less the two: the sessions that have no request in flight. With a client that holds a fixed number of sessions, a queue that grows moves sessions from here to `before_first_token`, and the rate of requests falls with it. Absent without `sessions`; left out, and named, where `sessions` is no finite number or is smaller than the requests in flight. |
| `client.output_tokens_per_s` | Output tokens of the answers that ended in the window, whenever they began, over the seconds from the window's start to the last of them (the client stops sending at the window's end and the rest drains); `n` is the answers. For the whole deployment: divide by its GPUs for a rate per GPU. Left out, and named, when one of those answers has no `output_tokens`: an answer without its count is not an answer of no tokens. |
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
| `series` | For the page's charts, the three load numbers over the window in at most 60 buckets of whole scrape intervals: `seconds` (the buckets' middles, from the window's start), `idle_while_waiting` (share of the bucket's scrapes), `imbalance` (median of max / mean), `queue_share` (mean prefill queue time over the mean time to first token of the requests whose first token fell in the bucket), `ttft_s` (that mean time to first token), each null where a bucket has no value; `requests` (how many they are); `bucket_s`; `source`. The buckets are cut on the grid of the scrape interval, not at the scrapes' own stamps: a scrape has its tick (see metrics/), a whole number of median scrape intervals after the engines' first scrape of the window, and a bucket runs from the tick of its first scrape to the tick of the next bucket's first scrape, `bucket_s` seconds. A first token that falls between a scrape's stamp and its tick is counted by the tick. The last bucket holds the scrapes that are left over and runs from the tick of its first scrape to the window's end: it is `last_bucket_s` long, which may be 0 with a scrape to a bucket, and its `requests` are those of that length, not of a whole bucket. |
| `validity.ok`, `validity.reasons` | See below. |
| `verdict` | One sentence, see below. |
| `thresholds` | What the verdict calls small or large: `min_controllable_share`, `large_loss_of_computed`, `model_gap_points`, `model_gap_of_computed`, `high_misplaced_wait`, `queue_floor_requests`, `saturated_backlogged_share` as plain numbers, and `said`, the same in a sentence, which the text form and the page print under the verdict. And the limits that decide whether a number is on the card: `min_load_scrapes`, `min_backlogged_unit_seconds`, `min_unit_queue_samples`, `fit_buckets`, `min_fit_buckets`, `min_fit_batch_spread`, `max_stage_overlap`, `max_stage_count_spread` (see below). |

The numbers marked "decision records" are left out, and named, for a run
without them. The regret by the true state of the caches and queues, and
moving a threshold by one step, are not computed yet.

The limits below which a number is left out, or named as a coarse sample,
are the card's own choices, not measured limits, and each card carries them
under `thresholds`: 100 scrapes of the gauges for the load numbers and
`capacity.backlogged_share`; 60 unit-seconds of scrape intervals with work
waiting for `capacity.backlogged_tokens_per_s_per_unit`, which is a minute
of one unit and asks the same of a rank server scraped every 2 s as of an
engine of four ranks scraped once a minute; 30 requests of a unit for
`load.queue_slowest_s`; 10 of at most 60 buckets, and a batch that varies
by 20% of its mean, for `decode.step_fit`; an overlap of the stages of 5%
of the time to first token for `path.handover_s`; 5% between the samples of
the engines' time to first token and those of their pipeline stages, for the
compute time of a pipeline. So is the 0.9 of
`capacity.backlogged_share` from which the verdict calls a pool saturated.

A scrape of an engine is an instant, and the load numbers read it as one.
A scrape file of `doctor scrapes` is not: its gauge is the mean of one slice
of the client's export, over the samples the client took in it. A mean of 0
says that the unit had nothing through the slice; any other mean does not
say whether it had nothing at one of the samples. Those files therefore carry,
for the waiting and the running requests, the slice's lowest and highest
sample (`<name>:slice_min`, `<name>:slice_max`), and the two misplaced-wait
figures go by them. `load.misplaced_wait` counts a unit that was empty, or
had a slot free, through the slice, and the waiting requests by the least
that their lowest sample, their mean and their highest allow: a slice in
which 0, 0 and 3 requests wait beside one empty unit loses one request of
three, not the one request of its mean. `load.misplaced_wait_bound` counts a
unit whose lowest samples are 0, as it may have been empty at an instant.
`load.idle_while_waiting` and `load.empty_while_waiting` count a unit that
was so through the slice.

Scrape files with means alone, as `doctor scrapes` wrote them before it
carried the two samples, are known by a gauge of waiting or running requests
that is no whole number. From them `load.misplaced_wait` is an estimate,
neither the least nor the most a placement loses: it counts the units that
were empty through a whole slice. There is no `load.misplaced_wait_bound`,
and `validity.reasons` names the files. The text form and the page give the
one figure and call it an estimate, not the lower end of two, and the
verdict calls the load neither uneven nor even by it. Run `doctor scrapes`
on the export again for both figures.

### Validity

`validity.reasons` lists, as `<key>: <why>`, every number that was left out
or should not be relied on, and, as `check: <what>`, every check on the data
that failed. `validity.ok` is false when a check failed; the verdict then
only says so. The checks:

- the window has requests, and at most 5% of them failed;
- every scrape target has two scrapes or more in the window, covers 90% of
  it, has no gap longer than three scrape intervals, no counter that went
  down (from its first scrape to its last; and from one scrape to the next
  for the counters that are read scrape by scrape, as a process that was
  fresh at the window's start and restarts in it ends above where it
  began), and scrapes that their time stamps tell apart (a median scrape
  interval above 0);
- a route log covers 98% of the window's requests, and at most 2% of them
  lack a block chain;
- the prefill queue histogram has as many samples as there are times to
  first token, within 5%;
- the ladder is in order: L1 is not above L0, nor L2 above L1, by more than
  5% of what the upper level computes. L0 >= L1 >= L2 holds by what the levels
  are; an inversion is the replay failing on the run, not a result. L3 may be
  above L2, which is the better of two placement rules and no bound: a
  negative routing loss is named, and fails nothing.

A sample that is NaN or infinite, which the exposition format allows, in a
series the tool reads is no number to count with: the command names the
file and the series and ends with exit status 2. So does a number of the
card that is not finite, and a `t_start_ms` or a `ttft_ms` of
`bench/requests.jsonl` that is not, with the file and the line: such a time
compares with no edge of the window, and its request would be in no window
without a word. No card is written then, and no card directory is
made: a reader of card directories, as the gate, finds none of a run that
could not be analyzed.

Named without failing a check: scrapes that were skipped; fewer than 100
scrapes of the engines' gauges in the window, which make the load numbers a
coarse sample; engines that report more reuse than L0, with the bound of
`L0_at_start` beside it, or, where the levels are replayed on a part of the
window's requests, with that part: the engines count all of them; router or client counts of reused tokens that differ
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
| L2_gpu - L5_gpu large | The reading hangs on what a load costs: the engines load from a peer or a lower tier what the reference placement reuses in place. A saturated pool is named after it. |
| `load.misplaced_wait` above 10%, and `capacity.backlogged_share` at 0.9 or above | The pool is saturated and its queues are uneven: the load term moves who waits, more prefill capacity or less prefill work moves how long. |
| `load.misplaced_wait` above 10% | Affinity is too strong, or the load view is stale. |
| `capacity.backlogged_share` at 0.9 or above | The pool is saturated: the queue is capacity. Add prefill capacity, or spare prefill work. |
| `load.misplaced_wait_bound` above 10%, or one of the two figures not on the card | No verdict on the load side: what a placement could have spared lies on both sides of 10% of the waiting, or is not known. |
| otherwise | Routing is close to the reference. |

The load side goes by the requests a unit could have taken at once
(`load.misplaced_wait` and its bound), not by the scrapes at which some unit
had nothing waiting: an engine that has no request waiting may be in the
middle of a step, and takes no other one sooner for being asked. The verdict
claims no more than the two figures hold. A placement lost what
`load.misplaced_wait` counts for certain, so the load is uneven when that is
above 10%. It could not have spared more than `load.misplaced_wait_bound`,
so the load is even when that is at or below 10%. Between the two the
verdict gives both figures and no reading of the load side. It gives none
either without the bound (scrape files with means alone) or without both
figures (one unit; a scrape target or a unit without one of the two gauges):
`load.idle_while_waiting` does not stand in for them. A run in which no
request waits at any scrape has nothing to place, and is even.

The imbalance is printed beside the two figures and decides nothing. With
fewer requests waiting than units no placement reads below units / requests
(three requests on three of eight busy units read 2.67), and a spread of the
queues among busy units moves who waits, not how long the pool's requests
wait.

A pool is saturated when a request waits on its units at nine tenths of
their scrapes or more (`capacity.backlogged_share`): a queue in such a pool
is not a placement's doing, and the verdict says so before it calls the
routing close to the reference. Without that share the verdict says that
whether the pool is saturated is unknown; a pool whose backlog is not known
is not read as one that is not saturated.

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

The card as one page, for people: the verdict, four headline numbers (the
controllable share, the engines' reuse, the queue share of the time to first
token, and the misplaced wait from its least to its most, the two figures
the verdict's load side goes by; one figure, named an estimate, for scrape
files with means alone), the ladder as bars of the prompt tokens a request
computes at each level (one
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
`<scene>_<policy>`; the first one is the baseline. An argument that is a
path as it stands is taken whole, also with a `=` in it; otherwise the name
ends at the first `=`. The command prints the
text form, or the JSON with `--json`, and writes `comparison.json` and
`comparison.txt` with `--output`.

| Key | Meaning |
| --- | --- |
| `baseline` | The first configuration. |
| `configs.<config>.runs[]` | Per round: `name` (its directory), `ok` (the card's `validity.ok`) and `verdict`; and `shadow` when the card has that section: the shadow `policy`, its `agreed`, `other_target` and `no_pick` shares and `tokens_saved_per_request`. |
| `configs.<config>.run` | `backend`, `model`, `commit`, `nodes` of the first round's card, and `hosts`: the hosts of its units. |
| `flags[]` | `not comparable: ...` for a round whose card has no verdict, and for runs that differ in backend, model, hosts, commit or nodes: a difference between such runs is not the configuration's. `note: ...` for scenes that differ, for cards with a shadow policy, with the policy of each configuration, and for a round that `paired` leaves out, with the reason. |
| `comparable` | False when a flag says `not comparable`. The numbers are given all the same. |
| `metrics.<path>.configs.<config>.values[]` | The number at `<path>` of each round's card, in the order of `runs`; null where a card lacks it. `<path>` is the number's key path in `scorecard.json`, and every number of a card is compared but those of its `shadow` section. |
| `metrics.<path>.configs.<config>.mean`, `.spread` | The mean of the rounds that have the number, and max - min of them when there are two or more. |
| `metrics.<path>.noise`, `.noise_from` | The widest `spread` among the configurations, and whose it is. Absent when no configuration has two rounds. In an A/B report the pair and the rounds of the noise configuration count together where they spread wider (`noise_from` is then `all runs of <config>`): a pair alone understates what runs of one configuration differ by. |
| `metrics.<path>.configs.<config>.diff` | For a configuration other than the baseline: its mean less the baseline's. |
| `metrics.<path>.configs.<config>.ratio` | `diff` / `noise`, when the noise is not 0. Below 1 the difference is inside what rounds of one configuration differ by. |
| `metrics.<path>.configs.<config>.round_diffs[]` | When the configuration has as many rounds as the baseline: round by round, its number less the baseline's. |
| `paired.ttft_s.<config>.rounds[]` | For a configuration other than the baseline, round by round: its run against the baseline's run of that round (the first against the first, and so on), bucket by bucket of the window. `runs` names the two. Then `bucket_s`, `of`, `buckets`, `lower`, `higher` and `median_diff_s`, or `left_out`: see below. The rounds are not added up. As for `round_diffs`, the rounds of a configuration that has another number of them than the baseline do not pair up: each is left out, with that reason. `paired.ttft_s` is empty when no card has a `series`. |
| `paired.ttft_s_same.<config>[]` | For a configuration with two runs or more: every two of them against each other, in the same form. This is what the counts are when nothing was changed, to read a round's counts against. In an A/B report the noise pair is not a configuration here: its two runs count among the runs of the noise configuration. |

The buckets of `paired` are fixed by the window, not by the scrapes. The
seconds that both windows have are cut, from the window's start, into `of`
buckets of `bucket_s` seconds: 30, or as many of the wider card's own
buckets (`series.bucket_s`) as those seconds hold when that is fewer. A
card with more than 60 scrapes cuts its series into buckets of at most a
30th of what its scrapes cover, so two runs of one length are read in the
same 30 buckets whatever their scrape counts, and a bucket is the same
seconds of both wherever their scrapes begin. A card's own buckets
(`series.seconds`, `series.ttft_s`, `series.requests`; the last one as long
as `series.last_bucket_s` says, or on a card without that key up to where
its scrapes end) are spread over
these by the time they have in common with them, each with its requests, as
if its first tokens came evenly inside it: an estimate where a bucket of the
card lies across two of the grid, exact where it lies in one. A bucket is
compared when the scrapes of both runs cover it whole (to the 0.11 s that
the rounding of `series` leaves open) and each run has a request or more in
it, the least a mean can be of. `buckets` is how many were; `lower` and
`higher` are in how many of them the first run's mean time to first token is
below and above the second's; `median_diff_s` is the median of the
differences. A pair that cannot be read this way has `left_out` in their
place, with the reason: a card without `series`, windows shorter than a
bucket, no bucket that both runs cover, rounds that do not pair up.

A difference of the whole run shows in most buckets, one that a burst made in
few. The counts are no more than that: the buckets of a run share the run's
level, so they are not that many independent agreements, and two runs of one
configuration differ bucket by bucket as well, which `paired.ttft_s_same`
shows. A bucket of one run is that bucket of the other only when both replay
one trace on one schedule.

The text form gives the buckets in a line per round of a configuration and
one per configuration for its own runs against each other (the share of the
buckets on the larger side, from the pair where it is smallest to the one
where it is largest), then, per
number of the scorecard's text, the noise and one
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
| `configs` | Required: `{<name>: {"command": <template>}}`, two or more; the first is the baseline. No configuration can be named `noise`: the report gives the noise pair under that name. The shell runs the command in the plan's directory, and it must leave a run directory at `{run}`; `{config}`, `{round}` and `{name}` are filled in too, and any other brace is left to the shell (`${HOME}`). With `"import": {"set": {<key>: <value>}, "requests": <file>}` beside the command, what it leaves at `{run}` is a delivered directory, and the runner builds the run directory from it as `doctor import` does. |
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
| `comparison` | As `comparison.json` above, of the rounds, with the noise pair as the configuration `noise`. In its `paired` the pair is not set against the baseline: its two runs are two more runs of the noise configuration, in `paired.ttft_s_same`. |
| `controllable_share.<config>[]` | The controllable share of each round, to read the result by: with a small share a difference has no room. |
| `cards.<run>` | The path of each run's `scorecard.json`. |
| `rounds_won.<path>.<config>` | `won` of `of`: the rounds in which the configuration's number is better than the baseline's of the same round. For the numbers that have a better side (the client's P50 and P90 of the time to first token and its output tokens per second among them): more reuse (L3, L5, the device tier, the efficiency, exact estimates), less time, queue, idleness, misplaced wait (both `load.misplaced_wait` and its bound, the two figures the verdict's load side goes by), imbalance and regret, and less of the router's own time (`overhead.dispatch_wait_ms`, `path.outside_engines_s`). |
| `conclusion.<path>.<config>` | `better` or `worse` when every round agrees and the difference of the means is beyond the noise; else `within the noise`, which says the system has no margin there, not that the configuration does nothing. |
| `one_sided.<config>` | With a conclusion, for a configuration that has a judged number: the one-sided reading, for a change that must cost nothing (a capture, a shadow policy). `numbers.<path>`, for each number of `rounds_won`: `cost`, how far the configuration's mean lies from the baseline's toward the worse side, in the number's unit (negative when it is better); `spread`, max - min of the number over the baseline's own runs, `runs` of them (its rounds, and the noise pair when the pair is the baseline's); `worse`, true when the cost is above that spread and the configuration won no round; `excludes_above`, the least cost the A/B can exclude: `cost` + `spread`, and 0 at the least; `cost_share` and `excludes_above_share`, the two as shares of the baseline's mean, absent when that mean is 0. `worse[]` lists the numbers that are worse. A number that is not is not shown worse, which says less than that the change costs nothing there: a cost up to `excludes_above` could have given the same rounds. The configuration's own runs are left out of the spread, unlike in the noise of `conclusion`: a configuration whose results scatter would raise the bar it is held to. The text form has a line `ONE-SIDED` and a line per number. |
| `why_no_conclusion[]` | Present, with `conclusion` null, when a run failed or was not run, a card has no verdict (requests failed, records dropped, scrapes with gaps), the runs differ in backend, model, hosts, commit or nodes, or no number was judged. The numbers are given all the same. |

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
and `gate.md` with `--output`, and exits with 0 for a pass and 1 for a fail;
with 2 it could not judge, as a card or the baseline cannot be read (see
Exit statuses), and wrote nothing.

The baseline file:

```json
{"format": 1, "cells": {"<scene>": {"<policy>": {
  "cache.L5": {"baseline": 0.967, "direction": "higher", "tolerance": {"points": 0.5}, "judges": true},
  "load.ttft_s": {"baseline": 1.2, "direction": "lower", "tolerance": {"share": 0.2}, "judges": false}
}}}}
```

Per number of the scorecard, by its key path: the `baseline`, a number
(NaN and Infinity, which the reader takes for JSON, are none); the
`direction` that is better, `higher` or `lower`, where only the other side
is out of tolerance, or `equal`, where both are; the `tolerance`, a number
of `points` (hundredths of the number, for shares of 1) or a `share` of the
baseline; and whether the number `judges` (the default) or only informs.
Numbers that do not depend on the machine's load should judge:
the levels, the shares of the branches, the estimate's exactness. Times and
the load numbers should only inform. A file without `cells`, one that states
another `format` than 1, and an entry of another form are refused with exit
status 2: a key that is misspelled would judge nothing and pass.

`--update-baseline` writes the file from the cards, for a person to review
before it is committed. A card without a verdict is not a reference: a
cell's first card that has one gives the values, which is its first
measurement or, where that has none, the first retry that has. An entry
that exists keeps its direction, tolerance and `judges`; a number without
one gets the entry `DEFAULTS` of `gate.py` has for it, and a number that has
none there gets no entry, so the gate neither judges it nor informs on it
until one is written by hand:

| Numbers | Entry |
| --- | --- |
| `cache.L0`, `.L1`, `.L2` | judge, `equal` within 0.5 point |
| `cache.L3`, `.L5` | judge, `higher` within 0.5 point |
| `cache.L5_gpu`, `info.estimate_exact` | judge, `higher` within 2 points |
| `cache.efficiency` | judges, `higher` within 5 points |
| `decision.branches.<branch>` | judge, `equal` within 5 points |
| `controllable_share` | informs, `equal` within 10 points |
| `load.ttft_s`, `client.ttft_p50_s`, `.ttft_p90_s`, `load.imbalance_p90` | inform, `lower` within 20% |
| `client.output_tokens_per_s` | informs, `higher` within 20% |
| `load.queue_share`, `.idle_while_waiting`, `.misplaced_wait`, `.misplaced_wait_bound` | inform, `lower` within 10 points |

The tolerances are this tool's own first values, not measured on the
scenarios: the reviewer of a baseline sets them.

Nothing of the file is dropped: a cell that has no card this time, and an
entry whose number the card lacks, stay as they were. A cell none of whose
cards has a verdict is not taken either: where the old file has the cell it
stays as it was, where it has not the cell is not written. The file is
written all the same, and the command names the cell and ends with exit
status 1. An old file that `gate` would refuse is refused here too, with
exit status 2 and the file as it was. The command prints one line per cell:
the card it took, the entries it added and changed, and in capitals the
cards without a verdict it passed over and what it kept without a card, a
verdict or a number.
No number of a card's `shadow` section is
judged or written into a baseline, and a baseline with an entry for one is
refused with exit status 2 (the update takes such an entry out, and says
so): a shadow policy decides nothing.

The workflow `.github/workflows/atomesh-routing-gate.yaml` runs the gate by
hand (`workflow_dispatch`), on a hosted runner without a GPU: it builds the
router and the mocker, runs the scenario matrix, analyzes each run, judges
the cards against `.github/scripts/atomesh/routing_gate_baseline.json`, and
uploads the cards, their pages and the judgment. It calls the mocker's
scenario runner, `atomesh-mocker scenario <file> --out <dir> [--policy
<name>] --atomesh <router>`, for every file of `atom/mesh/mocker/scenarios/`,
and again, by policy, for the cells that fail the judgment
(`run_<scene>_<policy>.retry<n>`): those out of tolerance, without a verdict
or without a card. Which file has which cell it reads from the files, their
`scene` and `router.policies[].name` (`scenario_of.tsv` of the artifact), so
that a cell is run again also when the first pass left no run of it: the
runner runs no policy of a file after one whose run failed. A run whose
analysis fails has no card, whatever the analysis left behind: its cell
fails, is run again like any other, and the judgment is written all the
same. A scenario runner that exits non-zero is held against the run that
ended it, which is the last run its file left, or the file's first run when
it left none: that run fails the job once the baseline has cells, unless it
was run again and that runner ended with 0. Only cells that fail the
judgment are run again: when the run that ended the runner has a card that
passes all the same (a failed request among thousands keeps a card's
verdict), it is not run again and the job fails. The baseline file has no
cell yet, so nothing is judged and nothing is run again, and of the runs
only this fails the job: that none leaves a scorecard. A run with
`update_baseline` gives the file to review and commit; that step fails, with
the file in the artifact, when a cell is not in it for want of a card with a
verdict. The workflow has no schedule until a reviewed baseline is
committed; its header says so.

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
wall-clock times and needs `--set bench_end_utc=`. An output that cannot be
read to its end (a compressed one that is cut or damaged), or that has a
line that is not JSON, is named and ends the command: the requests up to
there are not the run's.

`chains` writes `bench/chains.jsonl.gz` for requests replayed from the AgentX
trace dataset, whose requests carry hash ids of 64-token blocks. It follows
the message layout the client sends: a session's first request is one user
message and later turns append messages, so two sessions share KV only inside
their first messages, however many hash ids they have in common. This is the
only command that needs a package, `pyarrow`, to read the dataset. The file
is written beside the run's and moved over it at the end: a dataset that
cannot be read leaves the chains the run has as they were.

`scrapes` turns the server metrics export of an aiperf run (`--server-metrics`;
`.json`, also `.gz`, and `.zst` with the `zstd` command) into scrape files,
one per endpoint, with running totals from the export's first second. An
export that cannot be read to its end writes none. A gauge of such a file is
the mean of a slice of the export,
the last that ended by the scrape, not an instant: the engines' waiting and
running requests come with that slice's lowest and highest sample, as the
series `<name>:slice_min` and `<name>:slice_max` with the gauge's labels,
which `load.misplaced_wait` and its bound read (see scorecard.json).
