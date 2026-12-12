# ATOMesh decision record

The decision record is a file trace of what the router decided for each request
and how the request ended: the candidates each policy weighed, the worker it
chose, the worker the request went to, the blocks of the prompt, and what the
engine reported afterwards. An offline analyzer rebuilds cache hit rates and
decision quality from it; the mocker's replayer writes the same rows, as it runs
the same router.

It is off by default. The HTTP regular router and the HTTP P/D router write it;
the gRPC routers, Envoy external processing and ATOM standalone do not. A router
of gRPC workers, and ATOM standalone, refuse `--decision-record-dir` at their
start, as they would write no row.

## Contents

- [Turning it on](#turning-it-on)
- [Files](#files)
- [Rows](#rows)
- [Block hashes](#block-hashes)
- [Sampling and limits](#sampling-and-limits)
- [Privacy](#privacy)
- [What it costs](#what-it-costs)
- [What is not recorded](#what-is-not-recorded)

## Turning it on

| Flag | Default | Meaning |
| --- | --- | --- |
| `--decision-record-dir <dir>` | unset: off | Directory the router writes `decisions-*.ndjson` to; created if missing. A directory that cannot be written fails the start, and so does the flag on a router of gRPC workers or in ATOM standalone mode, which write no record. |
| `--decision-record-sample-rate <0..1>` | `1` | Fraction of sessions captured (see [sampling](#sampling-and-limits)). |
| `--decision-record-max-seconds <n>` | `3600` | The capture stops this long after its first row: the first request it captures, not the router's start. |
| `--decision-record-max-bytes <n>` | `4294967296` (4 GiB) | The capture stops before its files together pass this size. |
| `--decision-record-tokenize` | off | Tokenizes a captured request whose policies route without tokens, on threads of the record's own, so that its rows have the prompt's [block hashes](#tokenizing-for-the-record). |
| `--decision-record-max-candidates <n>` | `16` | The most candidates a `decision` row lists of a larger pool (see [which candidates](#which-candidates-a-row-lists)); `0` lists them all. |

Both stop limits are always in force: neither can be 0.

```sh
atomesh launch --pd-disaggregation --prefill http://p:8000 --decode http://d:8000 \
  --prefill-policy agentic --decode-policy dp_sticky --kv-events --model-path <model> \
  --decision-record-dir /runs/run_agentx_agentic/router \
  --decision-record-max-seconds 1800
```

Send `x-request-id` from the benchmark client: the router writes that ID in every
row of the request, so the rows join with the client's own output. Without the
header the router makes an ID, which the response returns as `x-request-id`.

`mesh_decision_record_rows_total{result}` counts the rows `written` and
`dropped` (see [limits](#sampling-and-limits)).

## Files

`decisions-<start>-<seq>.ndjson`, where `<start>` is the router's start in UTC
as `YYYYMMDDTHHMMSSmmmZ`, when it opens the first file and writes its `meta`
row, and `<seq>` counts the files from `0000`. The first request the router
captures may come much later: the first `decision` row's `ts_ms` says when. A
file that reaches 256 MiB is closed and the next one begun. One JSON object per
line, UTF-8. Every file can be read by itself:

- its first row is `meta`;
- its last row is `stats`. A file without one was cut off: the router was
  killed, or its disk could not be written;
- a request's chain of block hashes is in the file with its rows, and refers
  only to a request of the same file.

Several routers each write their own files; rows carry unix milliseconds
(`ts_ms`) to merge them by.

## Rows

Every row has `"v": 1`, `"row"` and `"ts_ms"`. **A value that is not known is
left out**: it is never written as 0, as an empty string or as null. Readers
should ignore keys they do not know. Block hashes are unsigned 64-bit integers
written as JSON numbers: read them with a parser that keeps 64 bits (Python
does, `jq` does not).

### `meta`

| Key | Meaning |
| --- | --- |
| `router` | `{ "version", "commit" }` of the binary; `commit` is left out of a build that does not know it. |
| `capture` | `{ "sample", "max_seconds", "max_bytes", "tokenize", "max_candidates" }`: the limits in force, whether `--decision-record-tokenize` is set, and the most candidates a row lists (0: all). |
| `policies` | Per pool (`regular`, or `prefill` and `decode`): `{ "name", "params" }`, the policy's configuration. `cache_aware` and `agentic` also say whether they read `kv_events`, and `cache_aware` its `kv_storage_weight` when they do. |
| `hash` | `{ "scheme", "block" }` when one holds for the whole file: without `--kv-events`. |

### `decision`

One per pool leg of a request, queued right before the leg is sent. A P/D
request writes a `prefill` and a `decode` row; a leg that is never sent, such as
the decode of a request whose prefill failed, writes none. `ts_ms` is the time
of the selection.

| Key | Type | Meaning |
| --- | --- | --- |
| `request_id` | string | The router's request ID. |
| `attempt` | int | 0, then 1 for the first retry, and so on. |
| `session`, `parent_session` | string | `h:` and 16 hex digits: a salted hash of the request's `x-session-id` and `x-dynamo-parent-session-id` (see [privacy](#privacy)). |
| `model` | string | The model of the worker the leg goes to; left out for a worker that names none. |
| `pool` | string | `regular`, `prefill` or `decode`. |
| `policy`, `branch` | string | As in `mesh_route_branch_total` ([routing metrics](metrics.md#branches)). |
| `prompt_tokens` | int | The prompt's tokens, when the router has them: it tokenized the request for its policies, or for the record alone with `--decision-record-tokenize` (the policies then did not see them and placed the request by `prompt_tokens_est`, which is not written). |
| `prompt_tokens_est` | int | Written instead of `prompt_tokens` when nothing tokenized the request: the policies' estimate of its tokens, the routing text's bytes / 4. A row has one of the two keys, or neither when the router has neither tokens nor a text of the prompt. |
| `candidates` | array | The workers the policy could pick: all of them, or of a pool above `capture.max_candidates` at most that many. See below. |
| `candidates_total` | int | Written when `candidates` was cut: how many candidates the policy weighed, which are the healthy ones; for a policy that weighs none, how many it was given. |
| `chosen` | string | The unit the policy picked. |
| `dispatched` | string | The unit the leg is sent to, after DP rank mapping. |
| `est_cached_tokens` | int | The router's estimate of the prompt tokens `dispatched` reuses: the policy's estimated hit ratio, as `mesh_route_cache_estimate_tokens_total` reconciles it, times the row's `prompt_tokens` or `prompt_tokens_est`. It is in the unit of the one the row has: divide by that one for a hit share. Left out when the policy made no estimate, or made it for another rank than the one dispatched. |
| `shadow` | object | Only in a pool with a shadow policy (`--shadow-prefill-policy`, `prefill` rows): what that policy would have selected. See below. |
| `hash`, `blocks` | object | The prompt's chain of block hashes, in the first row of the request only. See [block hashes](#block-hashes). |

A unit is written as the router's logs and metrics write it: `url@rank` for a
worker with DP ranks, else `url`.

Each of `candidates` is one worker the policy could pick:

| Key | Type | Meaning |
| --- | --- | --- |
| `unit` | string | |
| `healthy` | bool | Healthy and its circuit not open, when the policy weighed it. |
| `active` | int | Requests in flight on it. |
| `inflight_prefill` | int | Prompt tokens charged to it whose prefill has not finished. |
| `cost` | float | The policy's own cost of it; lower is better. |
| `gpu`, `store`, `predicted` | int | Prompt tokens the policy counts as reusable there, by tier: the unit's device cache, the store its engine loads from, and what the router predicts from the prompts it sent there. |

What the policies leave:

| Policy | Candidates |
| --- | --- |
| `agentic` | `active` and `inflight_prefill` as the selection read them, `cost` (see [agentic routing](agentic_cost.md)), and the hit: `gpu` from the KV event index, which for a unit without exact events includes the router's prediction, or `predicted` from the text tree. No hit key for a unit the index knows nothing of. |
| `cache_aware` | Branch `imbalanced`: `cost` is the load. Branch `kv_affinity`: `gpu`, `store` (the tokens the engine would load, when `--kv-storage-weight` asks the stores) and `cost`, the prompt tokens the unit would not reuse, a stored token counting as the weight says. Branches `affinity` and `relocate`: `predicted` on the one candidate the tree credits, its share of the prompt; no `cost`. |
| `dp_sticky` | A request the pool places (a session's first, a session that moves, a request without a session): in a prefill pool `cost` is the prefill load (`inflight_prefill` + the request token equivalent × `active`); in a decode or regular pool `cost` is the live sessions on the unit, and `active` breaks ties. A request of a session that stays on its worker (`hit`), or goes to its parent's (`inherit`), weighs no one. |
| others | `unit`, `healthy`, `active` and `inflight_prefill` only. |

Recording the candidates never changes which worker a policy selects.

`agentic` leaves the load its cost was computed from. `cache_aware` and
`dp_sticky` read `healthy`, `active` and `inflight_prefill` once more right
after they picked, and `dp_sticky`'s `cost` is computed from that second
reading: another request that is charged or finishes between the two can leave
a row whose loads do not order the candidates as the policy did. The two
readings are a few statements apart on one task, so such rows are rare; an
analysis that derives the choice again from a row's loads should expect them.

#### Which candidates a row lists

A pool of up to `capture.max_candidates` units (16 unless
`--decision-record-max-candidates` says otherwise) is listed whole. Of a larger
pool a row lists at most that many and says in `candidates_total` how many
there were:

- in any case the unit the policy chose, the unit the leg was sent to, the
  unit the pool's [shadow policy](#the-shadow-policys-pick) would have
  selected, the candidate the policy counts the most reusable tokens for (the
  sum of `gpu`, `store` and `predicted`), and the healthy candidate with the
  largest `gpu`, the longest hit on a device, if the policy counts any tokens.
  With one tier the last two are the same unit; with a store they can differ;
- then, of a policy that weighs a `cost`, the candidates of the lowest cost, of
  equals the earlier in the pool.

Of a policy that weighs no cost, the row of a large pool lists the units of the
first point and no more: the chosen unit, the unit the leg was sent to where
that is another, the shadow policy's where that is another, and the candidate
the policy credits with tokens where it credits one, as `cache_aware` does by
its tree. Nothing reads the others. For a policy that weighs nothing at all, as
`round_robin`, the router reads the load of the units the row lists and of no
other, and `candidates_total` is the number of candidates the policy was given,
healthy or not.

A cap below the number of candidates kept in any case lists those all the same.

The list keeps the pool's order; a unit that only the DP rank mapping brought in
comes last. So the chosen unit and the shadow policy's are always there, and of
a policy that weighs costs the best one and the cheapest ones to compare them
with; a figure over the whole pool, such as the spread of its load, cannot be
had from a row that has `candidates_total`.

#### The shadow policy's pick

`shadow` is the pick of the pool's [shadow policy](shadow_policy.md), which is
asked on the same candidates and decides nothing; the row's other keys are the
live policy's:

| Key | Type | Meaning |
| --- | --- | --- |
| `policy` | string | The shadow policy. |
| `chosen` | string | The unit it would have selected; left out when it selected none. |
| `branch` | string | The shadow policy's own branch for the request, by the names of [routing metrics](metrics.md#branches). It tells a pick by the KV event index (`agentic`: `hit`, `relocate`, `miss`; `cache_aware`: `kv_affinity`) from one by the text tree (`text_hit`, `text_relocate`, `text_miss`; `affinity`, `relocate`), and a policy that was asked without what it routes by (`unmatched`, `no_tokens`). |
| `cost_live`, `cost_shadow` | float | The live policy's own cost of the unit it selected, and the shadow policy's own cost of the unit it would have selected: the `cost` each left with its candidates. Each is in its own policy's unit, so one is never subtracted from the other across two different policies. Left out for a policy that weighed no one: a `dp_sticky` session that stays on its unit, a `cache_aware` pick by its tree, any `round_robin` pick. |

`chosen` equal to the row's `chosen` is what `mesh_route_shadow_total` counts
as `agreed`. The unit `chosen` names is among the row's `candidates` whatever
the cap, listed as the live policy weighed it, or with its load alone where the
live policy weighed no one: where the live policy weighs a `cost`, its cost of
the shadow's unit stands beside its cost of its own (`cost_live`).

### `end`

One per `request_id` and `attempt`, when the attempt is over.

| Key | Type | Meaning |
| --- | --- | --- |
| `request_id`, `attempt` | | Join keys to the `decision` rows. |
| `status` | int | The HTTP status the client got; 0 when it went away before the response ended. For an attempt the router retried: the status that attempt ended with, which the client did not see. |
| `engine_cached_tokens` | int | The prompt tokens that the engine which computed the prompt reported as reused from its prefix cache: the value `mesh_route_cache_tokens_total` counts. Left out when that engine reported none; a reported 0 is written. For a P/D request it is the prefill engine's count, never the decode engine's own (see below). |
| `engine_prompt_tokens` | int | The prompt tokens in the usage that reports `engine_cached_tokens`; where that usage is missing, the ones in the response's usage. |
| `t_dispatch_ms` | float | From the request's entry to the first leg of this attempt being sent. |
| `t_first_byte_ms` | float | From the request's entry to the first body bytes of the response leaving for the client. |

The request's entry is the router's request ID layer, before admission and the
upload of the body. A retried attempt has neither usage nor first byte.

An `end` row is written at the end of the response, but for a vLLM P/D request
whose response ends before the router has read its prefill worker's answer: no
response waits for that answer, and the row is written when the answer is read,
with its count, or 5 seconds after the response's end without one. Its `ts_ms`
is the time it is written, so for such a request up to 5 seconds after the
response; `t_first_byte_ms` is not affected. A capture that stops in between
has the request's `decision` rows and no `end` row.

Where the cached tokens of a P/D request come from depends on the backend, as
the response is the decode engine's:

| Backend | `engine_cached_tokens` |
| --- | --- |
| ATOM | The response's count, which an ATOM decode engine reports as the tokens its prefill engine reused ([routing metrics](metrics.md#router-estimate-and-engine-reported-cached-tokens)). |
| vLLM, every KV connector | The count in the usage of the prefill worker's own answer. A vLLM decode engine reports its own cache, which holds nearly the whole prompt once the prefill's KV has arrived; that count is not written. A usage without the count is written as 0, as it is reconciled (`mesh_route_cache_unreported_total{reason="no_cached_count"}` counts it: a vLLM server reports the count only with `--enable-prompt-tokens-details`). Left out when the answer has no usage, when it is not read within 5 seconds of the response's end, and for a request that failed. |
| SGLang | The response's count, as for ATOM. Whether an SGLang decode engine reports its prefill's count has not been measured. |

### `stats`

The last row of a file: `{ "written", "dropped", "stopped" }`.

| Key | Meaning |
| --- | --- |
| `written` | The `decision` and `end` rows of this file. |
| `dropped` | Rows lost while this file was open, as the writer's queue was full. |
| `stopped` | `rotated`: the file was full and the capture goes on in the next. `max_seconds`, `max_bytes`, `shutdown`: the capture ended, for this reason. |

## Block hashes

`hash` is `{ "scheme", "block" }`: how the hashes were made, and the tokens per
block. Each hash covers one full block of the prompt's tokens and is chained to
the block before it, so equal hashes mean equal prompts up to that block. Hashes
compare only between rows of the same `scheme` and `block`. A chain holds every
full block of the prompt, the one with its last token too: an engine computes
that token again, so the router's index never counts its block as reused, and a
reader that models reuse should not either.

| Scheme | When | Block |
| --- | --- | --- |
| `engine` | With `--kv-events`: the hashes the router's KV event index matches a prompt with, so a row lines up with the KV events block by block. | What the ranks of the pool that computes the prompt report (`regular`, or `prefill` for a P/D request; the smallest, if they differ); 16 while none has reported. |
| `router` | Without `--kv-events`, and for tokens the index does not match (`prefix_hash` alone routes by tokens without the tokenizer's special tokens). The same chain, for analysis only. | 16 |

`blocks` is `{ "after", "keep", "append" }`: the request's chain is the first
`keep` hashes of the chain of request `after`, followed by `append`. A chain that
continues none the file holds has no `after` and `keep` 0, so `append` is the
whole chain: a session's first request in a file, a request without a session, a
prompt that shares no block with the session's last one, and a session the
writer no longer remembers.

**A request writes its chain once.** Of the `decision` rows of one `request_id`
in a file, only the first that is written has `hash` and `blocks`; the request's
other rows (the other P/D leg, a retry) have neither, and their chain is the one
of that first row. A request whose rows are in two files writes its chain in
each. To rebuild the chains of a file, in the order of its rows:

```python
import json

chains = {}
for line in open(path):
    row = json.loads(line)
    if row["row"] != "decision":
        continue
    blocks = row.get("blocks")
    if blocks is not None:
        kept = chains[blocks["after"]][: blocks["keep"]] if "after" in blocks else []
        chains[row["request_id"]] = kept + blocks["append"]
    chain = chains.get(row["request_id"])  # of this row; None: the request has none
```

A request has no chain when the router has no tokens to hash: its
policies route without them (`round_robin`, `random`, `power_of_two`,
`dp_sticky`; `cache_aware` without `--kv-events`), it cannot tokenize the request
(no tokenizer for the model, a prompt above `--prepare-max-tokenize-bytes`, the
Messages and Responses APIs), or the request carries media, whose blocks an
engine keys by the media too.

### Tokenizing for the record

A run of policies that route without tokens, such as a `dp_sticky` baseline, is
the run a cache analysis most needs chains of. With
`--decision-record-tokenize` the router tokenizes each captured request whose
policies have no tokens, as it would for a policy that matches the KV event
index (the chat template, then the tokenizer with its special tokens; a
`/generate` request's `input_ids` as they are), hashes the tokens and drops
them. The chain is written under the scheme the table above gives: `router`
without `--kv-events`, `engine` with it, and the row has the count of these
tokens as `prompt_tokens`, in place of the `prompt_tokens_est` it has without
the flag. The policies never see the tokens: no selection changes, they size
the prompt by its text as before (the `inflight_prefill` of a `dp_sticky`
candidate is still charged in bytes / 4), and the rest of each row is what it
is without the flag. It needs what token routing needs:
a tokenizer for the model (`--model-path`, or one the workers' model is found
under), or `input_ids` in the request.

**No request fails or waits for these tokens.** The request's preparation
only hands the request's body to threads that the record starts for this flag
(one for every eight CPUs, at most eight) and goes on; the request is routed
and sent as without the flag, and no preparation thread works for the record.
These threads parse the body again, tokenize it and hash the tokens. The rows
of the request wait in memory meanwhile and are written when its tokens are
there, the request's `end` row after its `decision` rows; a tokenizer that
panics there ends that one tokenization and nothing else. So a file is not
strictly in the order of its rows' `ts_ms`, and the rows of a request that is
answered before its tokens are there come that much later.

A request is recorded without its chain, and counted in
`mesh_decision_record_rows_total{result="untokenized"}`, when its tokens are not
to be had:

- the router cannot tokenize it: no tokenizer is registered for its model yet,
  as in the first moments of a router that learns its models from its workers,
  or the prompt is above `--prepare-max-tokenize-bytes` (the router warns once
  per reason);
- the record's threads are behind: 256 requests already wait for them.

At shutdown the router waits up to 5 seconds for the prompts still being
tokenized; the rows of requests that take longer are left out.

The flag has a cost that the policies do not have without it: the template and
the encoding of every captured prompt, and a second parse of its body, as CPU
time of the record's threads beside the router's. It is the work `agentic`,
`prefix_hash` and `cache_aware` with `--kv-events` always do in the request's
preparation, and `mesh_prepare_stage_seconds{stage="template"}` and
`{stage="encode"}` count it here too. The threads encode with the tokenizer
instance the registry holds, not with the preparation threads' copies.
**Run both arms of an A/B with the same setting**: set it in both, where it
changes nothing in the arm whose policies tokenize anyway, or in neither. An arm
that alone tokenizes spends CPU time the other does not, and on a host without
spare CPUs the latencies of the two no longer compare.

## Sampling and limits

- **Sampling by session.** A session (`x-session-id`) is captured whole or not
  at all: sampling single requests would cut its chain of blocks, and every cache
  level rebuilt from the record would read low. The choice is a hash of the
  session ID, so all routers at one rate capture the same sessions. A request
  without a session is sampled on its own, by its request ID.
- **Time and bytes.** At the first of the two limits the capture stops for
  good and says so in its last `stats` row; it does not resume, so a file has no
  gap but the rows it counts as dropped. The time limit counts from the first
  row the capture is offered, so a router that waits for its engines or for the
  run to begin loses none of it. A warm-up that sends requests is captured and
  counts: set `--decision-record-max-seconds` to the length of the run with its
  warm-up. Rows queued before the stop are still written, and all files together
  never pass the byte limit. Requests in flight at the stop have their
  `decision` rows but no `end` row.
- **A full queue drops.** The request path never waits for the record. It
  offers each row to a queue of 8,192 rows that together hold at most 64 MiB,
  in candidates, names and block hashes; a row that does not fit is dropped and
  counted in `stats` and
  in `mesh_decision_record_rows_total{result="dropped"}`. A chain never refers
  to a dropped row. A directory that is slow to write, such as a network file
  system that stalls, shows as dropped rows and never as slower requests. At
  shutdown the router waits up to 5 seconds for the writer to take its stop and
  as long again for it to end; a writer that is stalled for longer is left
  behind, with an error in the log and a last file that has no `stats` row.

## Privacy

The record holds no prompt text, no request headers and no session key. Session
IDs are written as a keyed BLAKE3 hash, cut to 64 bits; the key is random per
router process and written nowhere, so the same session has another hash after a
restart and in another router. Request IDs, model names and worker URLs are
written as they are, and block hashes are hashes of token IDs: someone who has
the tokenizer and a candidate prompt can test whether a row is that prompt.

## What it costs

Off, the router installs nothing: no middleware and no thread. The hooks that
remain on the request path (one in request preparation, one per attempt, one per
policy selection, one per dispatch, one when the response is wrapped) each read
a task-local that is not set: they allocate nothing, take no lock and read no
clock. A router without `--decision-record-dir` allocates as often per request
as one built without the record ([below](#measured-on-the-mocker)).

The two metrics that came with the record do not depend on it and are always
on. `mesh_router_dispatch_wait_seconds` costs a request one clock read at its
first dispatch and a streamed response one histogram sample.
`mesh_route_miss_tokens_total` costs only the policies that read the KV event
index (`agentic` and `cache_aware` with `--kv-events`): one pass over the
healthy candidates per selection, four counter increments per dispatch, and for
a pool above 64 workers one allocation of a bit per worker. See
[metrics](metrics.md).

On, for a captured request:

- the request task builds each row and sends it to the queue; it writes no
  file and takes no lock shared with other requests. Of a pool above the cap
  it picks the [candidates the row lists](#which-candidates-a-row-lists) in one
  pass over what the policy weighed, and names only those; of a pool that no
  policy weighed it reads the units the row lists and no other;
- the block hashes are computed in the preparation pool, in the job that
  tokenized the prompt, never where a worker is selected: one xxh3 pass over the
  prompt's tokens. With `--decision-record-tokenize` the prompts the policies do
  not tokenize are tokenized and hashed on the record's own threads, and the job
  only hands them the request's body (see [above](#tokenizing-for-the-record));
- a captured request keeps its chain, 8 bytes a block, until it ends;
- one writer thread serializes and writes; it remembers each session's last
  chain, up to 16,777,216 hashes (128 MiB), the least recently used forgotten
  first. A forgotten session's next chain is written whole.

On disk a `decision` row is a few hundred bytes plus about 80 bytes per
candidate it lists and up to 21 bytes per appended block hash; an `end` row is
about 200 bytes. A session's chains take about as much as its longest prompt, as
each request appends only its new blocks, once. The rows that wait for the
writer hold at most 64 MiB.

### Measured on the mocker

[`scripts/decision_record_overhead.py`](../scripts/decision_record_overhead.py)
counts the router's allocations per request. It runs the router as a P/D
router between the mocker's virtual workers and its `benchmark-request` client,
one request at a time: `round_robin` pools of 8 to 512 workers, a completion of
a 512-word prompt, and the router three ways: without the capture (`off`), with
it (`on`), and with `--decision-record-tokenize` (`tokenize`). The allocations
are counted with glibc's `libmemusage` as the difference between a short and a
long run, and do not depend on the load of the host:

```bash
cargo build --release --manifest-path atom/mesh/Cargo.toml
cargo build --release --manifest-path atom/mesh/mocker/Cargo.toml
python3 atom/mesh/scripts/decision_record_overhead.py --model <tokenizer directory>
```

`512, all listed` is the pool of 512 with `--decision-record-max-candidates 0`
(`--router-arg`). `no record` is a router built without the decision record and
its two metrics, counted the same way (`--captures off`):

| Workers a pool | no record | `off` | `on` | File bytes a request: `on` | `tokenize` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 381 | 381 | 436 | 2.1 KB | 4.1 KB |
| 16 | | 383 | 454 | 3.4 KB | 5.4 KB |
| 64 | 387 | 387 | 430 | 1.0 KB | 3.0 KB |
| 512 | | 393 | 436 | 1.0 KB | 3.0 KB |
| 512, all listed | | 393 | 1,456 | 84 KB | 86 KB |

The table has no allocation count for `tokenize`: the script prints one, which
now includes what the record's own threads allocate as they parse and tokenize
each prompt, and it has not been taken since that work left the request's
preparation. The chain of this prompt adds 2.0 KB to a request's rows.

A captured P/D request writes two `decision` rows. A candidate a row lists
costs one allocation, for its unit name, and about 80 bytes of file with its
load alone. A pool within the cap is listed whole, so a request costs the most
at 16 workers a pool: 71 allocations and 3.4 KB besides its chain. Above the
cap a row of `round_robin`, which weighs nothing, lists the chosen unit alone,
and the capture's cost does not grow with the pool: 43 allocations and 1.0 KB
a request at 64 and at 512 workers. The default `--decision-record-max-bytes`
holds about 4.3 million requests of 1.0 KB and about 1.3 million of 3.4 KB;
with every candidate of 512 workers a pool listed, a request writes 84 KB and
the same limit holds about 51,000.

The workers answer at once and from memory, so the figures are the router's own
work and say nothing of a request to an engine. Not counted here: a policy that
weighs costs on a pool above the cap, whose rows list 16 candidates with their
cost and their hits after a pass over what the policy weighed, and a router
with `--kv-events`, where `mesh_route_miss_tokens_total` does its counting.

## What is not recorded

- Requests of the gRPC routers, Envoy external processing and ATOM standalone.
- A request the router answers before it places it (a body it cannot parse, an
  API the topology does not serve): no row at all. A request no worker could be
  selected for has an `end` row and no `decision` row.
- The encode leg of a P/D request with media.
- The shadow policy's own candidates: a `shadow` object has its pick and the
  cost of that pick, not what it weighed of the others.
- `reuse` (the engine's reuse by tier) is a reserved key that this version does
  not write.
