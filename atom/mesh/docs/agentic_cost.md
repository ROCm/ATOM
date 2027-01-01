# Agentic routing

`agentic` places each request on the worker (`url@rank`) with the lowest
prefill cost, so a long multi-turn prompt stays where its KV lives until that
worker's queue costs more than prefilling the prompt elsewhere:

```text
cached_tokens   = device + storage_weight * stored
uncached_tokens = max(prompt_tokens - cached_tokens, 0)
cost = inflight_prefill_tokens + uncached_tokens
     + request_token_equivalent * inflight_requests
     + store_load_cost            (only where stored > 0)
```

The minimum cost wins, ties at random. A hit saves only the prefill it covers,
with no extra bonus, as in the engine's `least_tokens` DP balancer.

`device` is what the worker's GPU cache holds of the prompt, and `stored` what
its engine will load from the store it reads, past that. A stored token counts
at `--kv-storage-weight`, from 0 to 1, against 1 for a token on the device: at
1 a load is as good as a device hit, and at 0, the default, no store is asked
and the cost is that of the device alone. `cached_tokens` is rounded to a whole
token, and a hit that counts for anything is credited one token at least.

A worker whose engine would load anything is also charged `store_load_cost`,
once a request whatever the load's size: the engine fetches the blocks before
it schedules the request. With a store every worker reads and a weight of 1,
all of them are credited alike and a queued token is enough to move a request
off the worker whose device holds its prefix; with a load cost it moves only
for a queue longer than a load. That holds for a worker whose device holds all
the store does of the prefix. One whose device holds less loads the rest and is
charged the load like any other. 0, the default, charges none.

| Input | Source |
| --- | --- |
| `prompt_tokens` | The request's tokens (`--model-path` or `--tokenizer-path`, prompts up to `--prepare-max-tokenize-bytes`); without them, its text bytes / 4. |
| `cached_tokens` | The KV event index (`--kv-events`): the leading prompt tokens each worker's GPU cache holds, and with `--kv-storage-weight` what its engine will load from the stores it reads. Where a store that could add to a worker's device gives no answer (past its deadline, its pools not answering, its breaker open, too many requests out, or unreadable), and none before it adds, the worker's stores count for nothing in that decision. A request the index cannot match (no tokens, media, a vLLM `cache_salt`, or no candidate's events indexed) uses a text tree of past placements: the healthy candidate with the longest text match is credited `prompt_tokens` times the share of the text it matched. A request with a `cache_salt` is matched to the texts of its salt alone, counted from after the salt's digest in front of them. A request a vLLM engine reads no cached block for (prompt logprobs) is credited nothing by either. The tree shares `--eviction-interval` and `--max-tree-size` (a per-worker cap) with `cache_aware`. |
| `inflight_prefill_tokens` | Tokens charged to the worker whose prefill has not finished, `mesh_worker_prefill_tokens{worker}`. |
| `inflight_requests` | `mesh_worker_requests_active{worker}`. |
| `request_token_equivalent` | `--agentic-request-token-equivalent` (512). Keep it equal to the engine's `ATOM_DP_LB_REQ_EQUIV`. |
| `store_load_cost` | `--agentic-store-load-cost` (0), in tokens: what a request waits for a load in prefill queue, a step or two of the engine's token budget. |

The selected worker is charged what it computes: the prompt less its `device`
tokens and less every token its engine loads from its store, whatever the
store's weight, since a load waits on a store while the GPU serves other
requests. At a weight of 0 that is its `uncached_tokens`. With
`--agentic-prefill-charge-cap` the charge of one request stops at the cap: an
engine that prefills a long prompt in chunks (vLLM's
`--long-prefill-token-threshold`) gives it that many tokens of a step, so what
it computes past them is not ahead of the requests that follow, and uncapped a
few long prompts make a worker look loaded when nothing waits on it. 0, the
default, charges all the request computes. The charge is released
when its P/D prefill response completes or at a streaming response's first frame.
Non-streaming regular, gRPC and ext-proc single-worker requests are not
charged, so their prefills weigh only through `inflight_requests`. Under
idx2idx the planner selects decode first, so `agentic` chooses among the
prefill workers on its rank. For a request the index can match, `agentic`
predicts the selected worker's blocks (`on_routed`) and reports an estimated
hit ratio, reconciled with the cached tokens the engine reports: what the
worker holds and loads, over the prompt. Where a store the selected worker reads
that could add to its device gave no answer, and none before it adds, what its
engine loads is not known and the decision carries no estimate.

## Branches

| Branch | Meaning |
| --- | --- |
| `hit`, `relocate`, `miss` | By the index: no other worker costs less by its cache alone, which is what it would compute, its store's tokens counted at their weight, plus the cost of a load; another worker costs less by its cache alone, or holds on its device what the selected one loads from its store, but its queue outweighs that, whatever the selected one loads; no candidate holds anything that counts. |
| `text_hit`, `text_relocate`, `text_miss` | The same, by the text tree. |
| `unmatched` | Neither tokens nor text, or a request a vLLM engine reads no cached block for (prompt logprobs): nothing is credited, and the whole prompt is charged. |

## Requirements and limits

- Prefill and regular pools only: configuration rejects `agentic` for decode,
  including `--policy agentic` in P/D mode without `--decode-policy`.
- DP engines need `--dp-aware` for their KV events to be followed. With
  `--dp-aware-pools` (say `prefill`) an engine of a pool left out stays one worker and
  places requests on its own ranks: where it has several, none of their KV events is
  followed (a worker follows one rank; an engine of a single rank still is). Messages and
  Responses requests carry `data_parallel_rank` only with the `mesh.apis` label;
  otherwise the engine picks a rank and the router charges `agentic`'s choice.
- Token routing wants `--prepare-max-tokenize-bytes` around 4 MiB and
  `--tokenizer-cache-enable-l1`; longer prompts use the text tree.
- Not covered: an LMCache tier (of the stores an engine offloads to, only a
  Mooncake Store is asked), atomic selection and charge, and a session-owner
  layer.

```sh
atomesh launch --pd-disaggregation --prefill http://p:8000 --decode http://d:8000 \
  --model-path <model> --kv-events --prepare-max-tokenize-bytes 4194304 \
  --tokenizer-cache-enable-l1 --prefill-policy agentic --decode-policy dp_sticky
```
