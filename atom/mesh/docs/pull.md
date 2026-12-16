# pull routing

`pull` (`--prefill-policy pull`, PD prefill only) binds a request to a prefill
worker late. The prefill requests of a model wait in a queue in the router,
and the queue's head goes to a worker when that worker has room for it. Every
other policy places a request the moment it arrives, on what the router knows
of the workers then; a request placed on a rank that turns out slow waits there
while another rank idles.

Cache hits play no part in the choice: `pull` balances what the prefill ranks
compute. With [`--pull-affinity`](#affinity) they do: a rank that has room
takes a request whose prefix it holds.

```text
request -> queue (per model, first in first out; one lane per prompt length with --pull-lanes)
               |  head goes to the worker with the most room, if any has room
               v
           url@rank   <- "I can take N more prefill tokens" (PrefillPull, on the Session)
```

## A rank's room

An ATOM rank started with `ATOM_PREFILL_PULL=1` says, each time its scheduler
ran, how much prefill it can take before its next steps are full:

| Figure | Meaning |
| --- | --- |
| `want_tokens` | Prefill tokens it can take: `ATOM_PREFILL_PULL_HORIZON` (1.0) steps of `max_num_batched_tokens`, less the prefill it has left after the step it just scheduled. At 1.0 it asks for what fills its next step. 0 while the engine holds its requests. |
| `want_requests` | Requests its scheduler has room for: `max_num_seqs` less those running and waiting. |
| `backlog_tokens` | Prefill tokens it has not computed. |

The instance's Session carries the figures of all its ranks (engine_v1's
`PrefillPull`) when they change and once a second at least, to a router that
asks for them; the router asks when the prefill policy is `pull`
(`--atom-grpc-session`). Each `PrefillPull` names how many requests the instance
had read on the Session when the figures were taken.

The router gives a rank no more than it asked for:

```text
room(rank) = want_tokens - tokens granted to the rank that its figures do not count yet
             (0 when want_requests, less the requests granted since, is 0)
```

A request counts against its rank from its grant, in the router, until the
figures were taken with it read, or its prefill ended. A rank with any room
takes a whole request, so it can owe: the next figures make up for it. Figures
older than 5 seconds give the rank no room.

The head goes to the worker with the most room; equal ones take turns. It
waits while no worker of its own candidates has room, and the requests behind
it wait for it.

## Lanes

In one queue, a long prompt at the head holds up every request behind it until
a rank has room. `--pull-lanes 16384,65536,262144` splits the queue by prompt
length into four lanes: up to 16384 tokens, up to 65536, up to 262144, and
longer. Within a lane the requests go first come first served; between lanes,
the next request is the head of the lane that was granted the fewest tokens
(of equal ones, the lane of the shorter prompts). The lanes that have requests
waiting thus share the tokens granted equally, whatever the prompt lengths: one
300k prompt for about every thirty 10k ones.

A lane with no request waiting is owed nothing for that time: it starts again
from where the lane last granted stood. A lane whose head no worker can take
passes its turn.

## Affinity

Without it, a session's next turn goes to whichever rank has the most room, and
that rank loads the prefix from the store the workers share, or computes it
again. `--pull-affinity` keeps the late binding and gives every waiting request
the rank where its prefill would end soonest:

```text
cost(request, rank) = ahead(rank) + (prompt_tokens - hit) + load_cost * loaded

ahead  = the prefill the rank has not computed: what it said (backlog_tokens),
         what was granted to it since, and what the requests before this one
         wait to bring it
hit    = the prompt tokens the rank reuses: the prefix it holds or is still
         prefilling, plus what it loads of the rest from the store
loaded = of hit, the tokens it loads; one costs --pull-load-cost (0.2) of a
         token computed
```

`hit` and `loaded` are those of [`share_cache`](share_cache.md): the router's
own record of the requests it granted, as chained hashes of 16-token blocks,
with each worker's device cache from `--kv-events` when the router follows
them, and the store described by `--share-cache-store-chunk-tokens` and
`--share-cache-store-min-load-tokens`. Of equal ranks, the one that holds the
prefix, then the one with the most room.

At each grant the router looks at the oldest `--pull-scan` (64) requests of
each lane, in two passes: first those whose best rank holds their prefix, then
the others. A request with no prefix anywhere loses nothing by waiting a little
longer; one moved off its prefix loads or computes it again.

| The request's best rank | What happens | Branch |
| --- | --- | --- |
| Holds its prefix and has room | Granted there. | `holder` |
| Is another rank, which reuses part of it (its own cache, or a load from the store): the holder has too much ahead | Granted there, if it has room. | `hit` |
| Reuses nothing: no worker holds any of the prompt, or no store has it and the holder has too much ahead | Granted there, if it has room. | `cold` |
| Has no room | It stays in the queue and counts in that rank's `ahead` for the requests behind it, which go to another rank once enough waits for this one. | |
| Has had no room for `--pull-affinity-max-wait-ms` (1000) | Granted to the rank with the most room, as without affinity. | `overdue` |

The worker is charged the tokens it does not reuse, and a rank that pulls is
sent the reuse expected of it (`est_cached_tokens`), by which it counts the
request until it has scheduled it. A request that leaves before its prefill
ends takes its prefix out of the record: a request that waited for that prefix
on the same rank is charged it.

Run it with `--kv-events`. The router's own record cannot tell that a rank
evicted a prefix or that the store no longer has it; the ranks' KV events can:

| On each prefill instance | The router then |
| --- | --- |
| `ATOM_KV_EVENTS_ENABLE=1` | Takes each rank's device cache from its KV events, and keeps its own record for the prefixes still being prefilled. |
| `ATOM_KV_EVENTS_REUSE=1` | Reads what each request reused when its prefill started. Less than its grant counted on: the rank's finished record and the store's copy past the actual reuse are dropped, and the request is charged the difference (`mesh_pull_raised_tokens_total{cause="reuse"}`). |

`mesh_pull_reuse_tokens_total{branch,kind}` sets the reuse the grants counted
on (`estimated`) against what the ranks reported (`actual`), by branch, and
`mesh_pull_reuse_reports_total{result}` counts the reports. Without
`--kv-events` the router warns once per model and counts on its record alone.

With `--pull-lanes`, the lanes are looked at in their turn, and a lane moves up
by the tokens its request is charged.

### Preload

An engine starts a request's load from the store when the request reaches it:
it looks the prefix up at once and loads it while the request waits in the
rank's own queue. A request that waits in the router's queue for its rank's
room has nothing loading for it, and its load starts only once the rank has
room: when the ranks are behind, every load then sits between the grant and
the prefill.

`--pull-preload` grants such a request ahead of the room. A waiting request
goes to its best rank at once, with branch `preload`, when all of these hold:

| | |
| --- | --- |
| The rank has no room | With room it is granted as above. |
| It loads at least `--pull-preload-min-tokens` (4096) there | `loaded` of the cost above: a request that reuses the rank's own cache, or computes its prompt, has no load to start. |
| The rank pulls and has a slot | `want_requests`, less the requests granted since. |
| The rank has fewer than `--pull-preload-requests` (4) such requests it has not started to prefill | A request counts from its grant until its rank reports its reuse (`ATOM_KV_EVENTS_REUSE`), which it does when the prefill starts; without the reports, until the prefill ends. |

It is then a granted request like any other: charged to the rank, counted
against its room and in its `ahead` for the requests behind it. The engine
loads its prefix on the ticks before its turn (the early tier load; with
`ATOM_OFFLOAD_MIDFORWARD_LOAD=1` on a prefill instance, also while a forward
runs). What it gives up is the late binding of that request: it no longer goes
to whichever rank is free after `--pull-affinity-max-wait-ms`.
`mesh_pull_preload_requests` shows the requests so held on each worker.

## A worker that does not pull

A worker whose instance has no Session that pulls is bounded by a window
instead: the prefill tokens the router has in flight on it stay under
`--pull-fallback-window-tokens` (branch `window`). That is an engine without
`ATOM_PREFILL_PULL`, a router without `--atom-grpc-session`, an HTTP worker, a
backend that is not ATOM, and an ATOM instance before its first request: the
Session opens with it.

## The queue

| Flag | Default | Meaning |
| --- | --- | --- |
| `--pull-queue-size` | 4096 | Requests that may wait, per model. One more is answered `429 queue_full`. |
| `--pull-queue-timeout-ms` | 30000 | How long a request may wait. Past it, `503 queue_timeout`. |
| `--pull-fallback-window-tokens` | 32768 | Prefill tokens in flight on a worker that does not pull. |
| `--pull-lanes` | none (one lane) | Prompt lengths in tokens, increasing, that split the queue into [lanes](#lanes). `--pull-queue-size` bounds the lanes together. |
| `--pull-affinity` | off | A rank that has room takes a request whose prefix it holds: [affinity](#affinity). |
| `--pull-load-cost` | 0.2 | With affinity: what a prompt token loaded from the store costs, in tokens computed. 0 counts a load as free, as `share_cache` does. |
| `--pull-scan` | 64 | With affinity: the waiting requests looked at for a grant, the oldest of each lane. |
| `--pull-affinity-max-wait-ms` | 1000 | With affinity: how long a request waits for the rank it is best on. |
| `--pull-preload` | off | With affinity: a request that loads its prefix from the store goes to its best rank ahead of the rank's room: [preload](#preload). |
| `--pull-preload-min-tokens` | 4096 | With preload: the fewest tokens such a request loads there. |
| `--pull-preload-requests` | 4 | With preload: the most such requests a rank has not started to prefill. |

The router does not retry either answer: the request would queue again behind
those that came since. A client that goes away while its request waits frees
its place at once.

A request counts on its worker (`mesh_worker_requests_active`,
`mesh_worker_prefill_tokens`) from its grant, not while it waits. The time
waiting is in `mesh_pull_queue_wait_duration_seconds`, and in the router's time
to first token.

## Setup

```bash
# each prefill instance
ATOM_PREFILL_PULL=1 python -m atom.entrypoints.openai_server ... --grpc-port 31001

# the router
atomesh launch --pd-disaggregation --backend atom \
  --prefill grpc://P:31001 --decode grpc://D:31001 \
  --atom-grpc-session --dp-aware --prefill-policy pull ...
```

- Register the prefill workers DP-aware (`--dp-aware`), so that each rank is a
  worker and the engine runs a request on the rank the router granted it to.
  Without it the router reads an instance's ranks as one worker, and the engine
  picks the rank.
- Leave the engine's own held dispatch off on prefill instances
  (`ATOM_DP_DISPATCH_DEPTH` unset): a request it holds back is in no rank's
  figures.
- One router per prefill instance reads true figures. With several routers on
  one instance, the instance shares each rank's room between their Sessions.

The engine's `GetServerInfo` (`prefill_pull_ranks` in `server_info_json`) and
the router's `mesh_pull_rank_tokens` show the figures from either end.
