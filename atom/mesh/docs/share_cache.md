# share_cache routing

`share_cache` is ATOM's `share_cache` DP routing (`--dp-load-balance share_cache`,
`atom/model_engine/dp_routing/`), across every worker (`url@rank`) of a model
instead of the ranks of one engine. Each request goes to the worker with the
lowest prefill cost:

```text
cost = inflight_prefill_tokens + (prompt_tokens - reused_tokens)
     + request_token_equivalent * inflight_requests
```

Ties go to the worker that holds the prefix, then round-robin. A worker's
`reused_tokens` are:

- the prefix it holds, or that a request placed on it is still prefilling: a
  later request there reuses it from the device cache once it is computed;
- plus what its engine loads of the rest from the store the workers share, once
  a request finished prefilling it on any worker. The load follows the
  engine's arithmetic (`atom/kv_transfer/offload/load_math.py`): whole chunks,
  from the chunk boundary under the device hit, at least the minimum load, and
  never the prompt's last token.

| Input | Source |
| --- | --- |
| `prompt_tokens` | The request's tokens (`--model-path` or `--tokenizer-path`). A request without tokens, or with media, is placed by load alone. |
| Held and pending prefixes | The router's own record of the requests it placed, as chained hashes of `--share-cache-block-tokens` (16) token blocks; 2^29 tokens at most, the least recently used leaves evicted first. A hit is whole blocks, as in the engine: set it to the engines' prefix cache hash block, their KV cache block size times the DCP world size (16 unless the model sets its own: DeepSeek-V4.1 128, DeepSeek-V4 256). Left smaller, a hit counts up to one engine block more than the engine reuses. |
| Device cache | With `--kv-events`, what each worker's KV events show replaces the finished part of that record for the worker; prefixes still being prefilled are added from the record. |
| Store | `--share-cache-store-chunk-tokens` (256, the engines' `mooncake_store.chunk_tokens`; 0 if the workers share no store) and `--share-cache-store-min-load-tokens` (512). |
| `inflight_prefill_tokens` | `--share-cache-backlog router` (default): tokens charged to the worker whose prefill has not finished, `mesh_worker_prefill_tokens{worker}`. `--share-cache-backlog rank`: what the worker's rank reports it has left, see [The ranks' reports](#the-ranks-reports). |
| `inflight_requests` | `mesh_worker_requests_active{worker}`. |
| `request_token_equivalent` | `--share-cache-request-token-equivalent` (512). Keep it equal to the engine's `ATOM_DP_LB_REQ_EQUIV`. |

## A request in the record

A placement is pending until the router sees the request's prefill end, and
then counts as held by the worker and present in the store. A request that
leaves before that (an error, a cancellation, a prefill moved to another rank by
ATOM's rank mapping) is withdrawn: the next request waiting for its prefix on
that worker inherits it, and nothing is left if none waits.

A request counts on its worker from its selection, under the lock that selected
it, so that the next selection sees it: one more request in flight, and the
prompt tokens the placement leaves to prefill, until the prefill ends. The
router that follows the request counts neither again. The charge is raised
while the request prefills when it turns out to prefill more
(`mesh_share_cache_raised_tokens_total{cause}`): it waited for a prefix whose
producer left before prefilling it (`inherited`), or its rank reports less
reuse than the placement counted on (`reuse`).

| Path | The prefill's end |
| --- | --- |
| HTTP P/D | The prefill response completed with success; under early handoff, the prefill's end line. |
| HTTP regular | The first frame of a successful response (a non-streaming response sends it after decoding). |
| gRPC, an ATOM P/D pair | The prefill worker's Complete, over a Generate call or its instance's Session. The prefill worker is charged the prompt's tokens it has to prefill until then, as over HTTP. |
| gRPC, an SGLang or vLLM P/D pair | The prefill leg's Complete, or its close; an error withdraws the placement. |
| gRPC, one worker | The first output of the worker's stream. |
| ext-proc | Not followed: a placement counts as held at once. |

## The ranks' reports

With `--kv-events`, an ATOM rank can report on its KV event stream what a
router that picks the rank cannot see from outside. Both are off in the engine
by default; `/kv_events/sources` shows what each stream carried
(`backlog_snapshots`, `backlog_left`, `reuse_reports`).

| Engine | Report | What the policy does with it |
| --- | --- | --- |
| `ATOM_KV_EVENTS_REUSE=1` | Each request's reused prompt tokens, when its prefill starts. | Less than the placement counted on: the worker's finished record past the actual reuse is dropped, the store's copy is no longer counted on, and the request is charged the difference (`mesh_share_cache_reuse_reports_total{result}`). Needs a path that tells the policy the id a request is sent under: gRPC ATOM P/D pairs. |
| `ATOM_KV_EVENTS_BACKLOG=1` | The rank's prefill backlog: the tokens it has left, and the ids of the last requests it took from its input queue. On change, at most every 10 ms, and once a second otherwise. | With `--share-cache-backlog rank`, a worker's `inflight_prefill_tokens` is the rank's number plus the charges of the requests the report does not count yet: those not sent, and those sent that no report has named. A rank need not take its requests in the order they were sent, so a request counts as taken when a report names it; only when the rank took more requests between two reports than one report names (its `ingested` count) are the requests sent before the oldest one named taken too. The prefill request of a gRPC ATOM P/D pair carries the placement's `reused_tokens` (`kv_transfer_params.est_cached_tokens`), by which the rank counts the request while it waits there. Every candidate goes by the router's record (`mesh_share_cache_backlog_total{source}`) while any candidate has no report of the last 3 seconds, or has a request in prefill that was sent under no id the router knows: every path but a gRPC ATOM P/D pair. The rank counts such a request and no report can tell so, and added to the report its tokens would count twice. |

`ATOM_KV_EVENTS_BLOCKS=0` leaves the block events out of a stream that is
followed for these reports alone: the router then knows nothing of the rank's
device cache from it, predicts nothing either, and the policy's own record
stands, as without `--kv-events`.

With several routers, each one reads only the reports that name its own
requests: a rank's backlog is right for all of them, what it has not taken yet
is each router's own.

## Branches

| Branch | Meaning |
| --- | --- |
| `source_rank` | On the worker that holds the prefix, part of it still being prefilled there. |
| `hit` | On a prefix the worker holds or loads from the store. |
| `cold` | The worker reuses nothing. |
| `unmatched` | No tokens, or media: by load alone. |

`mesh_route_prefix_match_ratio` is the longest reuse any candidate offered over
the prompt; the estimated hit ratio is the selected worker's `reused_tokens`
over the prompt, loaded tokens included.

## Requirements and limits

- Prefill and regular pools only: configuration rejects `share_cache` for
  decode, including `--policy share_cache` in P/D mode without `--decode-policy`.
- DP engines need `--dp-aware`, so that each rank is a worker and the engine
  runs the request on the rank the router selected.
  With `--dp-aware-pools prefill` this holds for the prefill pool only: a decode
  instance stays one worker, its requests carry no rank, and the engine's
  `--dp-load-balance` places each one when it arrives there.
- The prefill workers of a model are taken to share one store.
- Not ported from the engine: the lockstep placement rule.
- A request that waits on a rank is counted there by an estimate, the router's
  or, without `--share-cache-backlog rank`, none: the rank knows what a
  request reuses only when it admits it.

The decode pool takes its own policy:

```sh
atomesh launch --pd-disaggregation --prefill http://p:8000 --decode http://d:8000 \
  --model-path <model> --dp-aware --prefill-policy share_cache \
  --decode-policy round_robin
```

## Parity with the engine

`scripts/share_cache_parity.py` drives ATOM's `ShareCacheRouter` through seeded
request lifecycles and records every call and result in
`tests/fixtures/share_cache/parity.json`; the policy's index replays the file in
its unit tests and must decide alike (rank, outcome, reused and loaded tokens,
inherited prefixes, index size and evictions). Run the script again whenever
the engine's router changes.
