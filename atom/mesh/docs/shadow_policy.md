# Shadow Policy

A shadow policy is a second routing policy that is asked for its pick on every
selection of the prefill pool and decides nothing. It answers one question: on
the state the router is really in, whom would another policy have chosen? A
policy can so be compared with the one in use before it serves a request.

It is a single-step answer. Every request still goes where the live policy
sends it, and the shadow's own state follows that placement, so the shadow
never shows what the caches and queues would have become had it been routing.

## Contents

- [Enabling](#enabling)
- [What the shadow sees](#what-the-shadow-sees)
- [What the shadow does not do](#what-the-shadow-does-not-do)
- [How its state follows the live placement](#how-its-state-follows-the-live-placement)
- [Reading the result](#reading-the-result)
- [Cost](#cost)
- [Scope](#scope)

## Enabling

```bash
atomesh launch --pd-disaggregation \
  --prefill http://127.0.0.1:30001 --decode http://127.0.0.1:30003 \
  --prefill-policy dp_sticky --decode-policy dp_sticky \
  --shadow-prefill-policy agentic
```

`--shadow-prefill-policy <policy>` takes the names `--prefill-policy` takes and
needs `--pd-disaggregation`. The shadow is a policy instance of its own, built
as the prefill policy of that name would be, from the same parameter flags
(`--cache-threshold`, `--agentic-request-token-equivalent`,
`--dp-sticky-rebalance-factor` and so on). Two policies of one name therefore
share their parameters; a shadow cannot yet try other values of the live
policy's own flags.

Without the flag the prefill pool's policy is the live policy itself, and a
selection does what it did before.

## What the shadow sees

The shadow is asked before the live policy selects, with what the live policy
is given:

- the same candidates: the available prefill workers, and under
  `--atom-pd-rank-mapping-policy idx2idx` those on the decode's DP rank;
- the same loads, read from the same workers;
- the same headers of the request (`x-session-id`,
  `x-dynamo-parent-session-id`);

and with the routing text and the tokens the live policies were prepared.
Nothing is prepared for the shadow alone: a request is parsed, rendered and
tokenized as without a shadow, costs its preparation what it costs without
one, and neither waits for the shadow nor fails on its account.

So the shadow has what it routes by only where a live policy of the request
(the prefill policy or the decode policy) routes by it too:

| Shadow | Routes by | Has it when |
| --- | --- | --- |
| `agentic` | the tokens, as the KV event index matches them; else the text | a live policy is `agentic` or `cache_aware` with `--kv-events` (tokens); a live policy routes by the text (`cache_aware`, `agentic`, `dp_sticky`) |
| `cache_aware` | the text; with `--kv-events` the tokens | as `agentic` |
| `dp_sticky` | the session headers; the text for the prompt's size | always (headers); a live policy routes by the text |
| `prefix_hash` | the tokens, without the tokenizer's special tokens | the live policies that route by tokens are all `prefix_hash` |
| `round_robin`, `random`, `power_of_two` | nothing of the request | always |

The router encodes a request's tokens one way: with the tokenizer's special
tokens when a live policy matches the KV event index, without them when
`prefix_hash` alone routes by tokens. A shadow that routes by the other
encoding is asked without tokens, never with tokens that are not its own.

Beside a `dp_sticky` prefill policy and a `dp_sticky` or `round_robin` decode
policy, which are prepared the text or nothing, an `agentic` shadow is
therefore asked without tokens and answers by its text tree, not by the KV
event index. To shadow by the index, a live policy has to be prepared tokens:
`agentic`, or `cache_aware` with `--kv-events`, as the prefill or the decode
policy makes the router tokenize the requests it can (a `dp_sticky` prefill
policy then sizes a prompt by its tokens instead of its text's bytes / 4).

A selection beside which the shadow was asked without an input it routes by
is counted in `mesh_route_shadow_unprepared_total{pool, input}` (`input`:
`tokens`, else `text`), once, with the tokens first. What the shadow goes by
then, and the `branch` that shows it:

| Shadow | Asked without | Goes by | `branch` |
| --- | --- | --- | --- |
| `agentic` | the tokens | its text tree | `text_hit`, `text_relocate`, `text_miss` |
| | the tokens and the text | the load | `unmatched` |
| `cache_aware` with `--kv-events` | the tokens | its text tree | `affinity`, `relocate`, in place of `kv_affinity` |
| `cache_aware` | the text | the load: the least loaded worker | `relocate` |
| `prefix_hash` | the tokens | nothing: it picks no worker | `no_tokens` |
| `dp_sticky` | the text | the session headers, as with it; it sizes no prompt | as with it |

So the picks of a shadow that matches the KV event index are compared over the
rows whose `shadow.branch` is one of the index's (`agentic`: `hit`, `relocate`,
`miss`; `cache_aware`: `kv_affinity`). On the other rows the shadow went
without tokens, or the index had the events of none of the candidates.

The gRPC routers tokenize every request themselves, so a shadow there is given
the tokens the live policy is. Envoy external processing passes the live
policies' text and tokens as they are.

## What the shadow does not do

Asking the shadow writes nothing the live policy, the planner or a metric of
the live side reads:

- no load and no prefill tokens are charged to the worker it picks, and the
  worker counts no request;
- no session is bound, refreshed or released by its pick;
- nothing is predicted in the KV event index;
- no round-robin position is taken;
- no text is inserted into a prefix tree, and a tree match refreshes no
  timestamp;
- `mesh_route_branch_total`, `mesh_session_worker_change_total` and the other
  routing metrics count the live policy's selections only;
- the Mooncake Store is not asked, as a lookup counts toward the store's
  breaker and its metrics: a `cache_aware` shadow under `--kv-storage-weight`
  goes by the device caches alone.

Two things an evaluation does share with the live side:

- the thread's random generator: a policy that breaks ties at random (`agentic`
  on equal costs, `cache_aware` on equal loads, `power_of_two`, `random`)
  draws when it is asked as a shadow too, so a policy shadowing itself does
  not agree on every request;
- the workers: a `power_of_two` shadow makes the load monitor poll the
  workers' loads, as a live `power_of_two` does.

The prefix trees of `cache_aware` and `agentic` count their LRU epochs per
tree (one in eight matches of a tree refreshes the timestamp of the worker it
credits, by the tree's own count of inserts and matches), so the shadow's tree
does not decide which matches of the live tree refresh. This holds without a
shadow as well: with several trees in one router (`cache_aware` in both pools
of a PD deployment, `agentic` with several models) the matches that refresh
are every eighth of each tree's own epochs, where they were every eighth of
all trees' epochs together. The refresh rate is the same; which worker a match
credits on a node several workers hold, and what eviction drops first, can
differ from a router before this change in the order of recent accesses.

## How its state follows the live placement

The shadow hears every selection, dispatch, failure and completion of the live
policy's requests, and takes the placement for its own. Only its own state
changes by that.

| Shadow | State of its own | How it follows |
| --- | --- | --- |
| `dp_sticky` | The session table. | A session is bound to the worker the live policy selected, and moved to the worker the request was sent to when DP rank mapping changed it. A request that stays on the session's worker counts as a hit: it refreshes the idle timeout and forgets the workers the session failed on. A request that failed releases the binding, as on the live table, so the shadow would place the retry again, away from the failed worker; it then follows wherever the live policy sent the retry. A new session placed on its parent's worker counts as inherited. No worker change is counted. |
| `cache_aware` | The pool's text tree. | The request's text is learned on the worker the live policy selected. The tree is seeded with the pool's workers and forgets removed ones, as a live policy's. |
| `agentic` | The model's text tree. | The same. It predicts nothing: the KV event index shows it what the engines' events and the live policy's predictions say. |
| `round_robin` | The position of each candidate set. | One step for each request placed among more than one healthy candidate. |
| `power_of_two` | The loads the load monitor reports. | The monitor updates it, and so polls the workers' loads as it does for a live `power_of_two`. |
| `random`, `prefix_hash` | None. | |

So a `dp_sticky` shadow answers `hit` on the worker the live policy last sent
the session to, and differs where it would have placed a new, failed or expired
session elsewhere. A tree-based shadow credits the worker that really holds
the session's prefix.

## Reading the result

`mesh_route_shadow_total{pool, outcome}` counts every selection the shadow was
asked beside:

- `agreed`: it would have selected the worker the live policy selected;
- `other_target`: it would have selected another worker;
- `no_pick`: it selected none;
- `single_candidate`: the selection had fewer than two candidates, so the pick
  compares nothing. Under `--atom-pd-rank-mapping-policy idx2idx` with one
  prefill endpoint every prefill selection has one candidate, the rank on the
  decode's DP rank: all of them are counted here, and the counter says nothing
  about the shadow on such a deployment.

```promql
sum by (outcome) (rate(mesh_route_shadow_total{pool="prefill",outcome!="single_candidate"}[5m]))
  / ignoring (outcome) group_left
    sum(rate(mesh_route_shadow_total{pool="prefill",outcome!="single_candidate"}[5m]))
```

With `--route-log-sample-rate`, the `Selected worker` line of a sampled prefill
request carries `shadow_policy`, `shadow_worker`, the worker the shadow would
have selected (left out when it selected none), and `shadow_branch`, the
shadow's own branch for the request: what it picked by, as the live policy's
`branch` says of the live pick. It tells an `agentic` pick by the KV event
index (`hit`, `relocate`, `miss`) from one by its text tree (`text_hit`,
`text_relocate`, `text_miss`), and likewise `cache_aware`'s `kv_affinity` from
`affinity` and `relocate`.

While a request's decisions are recorded ([decision record](decision_record.md)),
the policies keep the cost of every candidate they weigh, and the shadow's pick
carries two of them: `cost_live`, the live policy's cost of the worker it
selected, and `cost_shadow`, the shadow's cost of the worker it would have
selected. Each is in its own policy's units (see the `cost` of a candidate in
the decision record), so they say how sure each policy was of its own choice
and are not to be subtracted from one another across two different policies.
A selection that weighs no one has no cost: a `dp_sticky` session that stays
on its worker, a `cache_aware` pick by its tree, any `round_robin` pick. The
route log line carries both when the pick has them.

The decision record writes the pick into the `shadow` object of each `prefill`
row: the shadow's `policy`, the unit it would have `chosen` (left out when it
selected none), its `branch` and the two costs
([decision record](decision_record.md#decision)). An analyzer reads from it,
request by request, where the shadow would have gone, by what, and at what
cost of its own. The unit it names is among the row's `candidates` as the live
policy weighed it, also in a pool of which a row lists only some
(`--decision-record-max-candidates`): what the live policy made of the worker
the shadow preferred is there to read.

A high `agreed` share does not by itself say the two policies are alike:
established sessions agree by construction when both policies keep a session
where its prefix is. The counter does not tell a new session from an
established one; the route log line and the decision record, which carry the
live policy's `branch` beside the shadow's pick, do.

## Cost

The shadow adds one evaluation and one update of its own state to every
prefill selection, on the request path. `tests/shadow_overhead.rs` is a
benchmark (`#[ignore]`, not run with the tests) that measures a selection
through the placement layer without a shadow and with one, as pairs of runs
made one after the other and in turn:

```bash
cargo test --release --test shadow_overhead -- --ignored --nocapture --test-threads=1
```

It routes 256 sessions of 8 turns (4 to 18 KiB of routing text, 1,024 to 4,608
tokens, no KV event index) among 8, 64 and 512 prefill workers, with the
metrics recorded. What the shadow adds to a selection at the median, in
microseconds (indicative: the median of 7 pairs for each live policy it was
measured beside, on one thread of an EPYC 9575F, in a container of 8 CPUs on a
busy node; a single pair lay within 2 microseconds of its median in 22 of the 27
cells measured, and within 5 in all):

| Shadow | 8 candidates | 64 | 512 | What it spends it on |
| --- | --- | --- | --- | --- |
| `round_robin` | 0.3 | 0.8 to 0.9 | 5.7 to 6.2 | Hashing the candidates' URLs into the key of their set. |
| `dp_sticky` | 0.6 to 1.9 | 0.9 to 2.3 | 1.4 to 2.8 | Looking the session up, and binding it where it went. |
| `agentic` | 9.2 to 9.9 | 10 to 11 | 15.5 | Its text tree: one match and one insertion of the routing text. |
| `cache_aware` | 8.4 to 11.5 | 10 to 11.2 | 11.9 to 14.4 | The same. |

For comparison, a selection without a shadow took 0.3 (`round_robin`, 8
candidates) to 3.9 microseconds (512), 0.5 to 0.8 for an established
`dp_sticky` session, and 9 to 15 for `cache_aware` and `agentic`: a shadow
costs about what a selection by its policy costs. It adds 6 to 23 allocations
to a selection, a `dp_sticky` shadow 26 to 91 on average.

A `dp_sticky` shadow costs more on average than at the median: 1.4 to 2.0
microseconds at 8 candidates, 2.3 to 3.5 at 64 and 4.0 to 9.8 at 512. The
difference is the sessions it would place, an eighth of this bench's
selections: a session's first turn costs it 8 microseconds at 8 candidates,
10 to 22 at 64 and 25 to 70 at 512, a later turn 0.6 to 1.6. To place a
session `dp_sticky` counts the live sessions of every worker, which walks its
whole session table and every candidate, as it does when it is the live
policy. The table of this bench holds no more than 256 sessions; a larger
table makes a placement cost more.

Without `--shadow-prefill-policy` nothing stands between the router and the
live policy: the pool's policy is the live policy object itself.

With `--kv-events`, a `cache_aware` or `agentic` shadow that has the tokens
hashes the prompt's blocks for the index a second time, which for long
prompts is most of what such a selection costs (see the benches of
`kv_index`).

A tree-based shadow keeps its own text tree and eviction thread, a `dp_sticky`
shadow its own session table: about the memory the same policy takes live.

## Scope

- The prefill pool of a PD deployment. Regular and decode pools have no
  shadow.
- The HTTP PD router and the Envoy ext_proc PD executor report selections,
  dispatches, failures and completions to the shadow as they do to the live
  policy. The gRPC PD router asks the shadow on every selection and tells it
  where the request was placed, but, as for the live policy, reports no
  dispatch and no failure: a `dp_sticky` shadow there follows the selections
  alone.
