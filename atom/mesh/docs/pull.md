# pull routing

`pull` (`--prefill-policy pull`, PD prefill only) binds a request to a prefill
worker late. The prefill requests of a model wait in a queue in the router,
and the queue's head goes to a worker when that worker has room for it. Every
other policy places a request the moment it arrives, on what the router knows
of the workers then; a request placed on a rank that turns out slow waits there
while another rank idles.

Cache hits play no part in the choice: `pull` balances what the prefill ranks
compute.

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
