# Agentic routing

`agentic` places each request on the worker (`url@rank`) with the lowest
prefill cost, so a long multi-turn prompt stays where its KV lives until that
worker's queue costs more than prefilling the prompt elsewhere:

```text
cached_tokens   = device + storage_weight * stored
uncached_tokens = max(prompt_tokens - cached_tokens, 0)
cost = inflight_prefill_tokens + uncached_tokens
     + request_token_equivalent * inflight_requests
```

The minimum cost wins, ties at random. A hit saves only the prefill it covers,
with no extra bonus, as in the engine's `least_tokens` DP balancer.

`device` is what the worker's GPU cache holds of the prompt, and `stored` what
its engine will load from the store it reads, past that. A stored token counts
at `--kv-storage-weight`, from 0 to 1, against 1 for a token on the device: at
1 a load is as good as a device hit, and at 0, the default, no store is asked
and the cost is that of the device alone. `cached_tokens` is rounded to a whole
token, and a hit that counts for anything is credited one token at least.

`stored` is the router's count, by one rule for every engine: the run of chunks
the store holds past the device's tokens. An engine that resumes from a store
only at a boundary of its own loads less than that, or nothing: Muse Spark's
hybrid KV resumes at a chunk boundary whose sliding-window tail is stored, and a
layout with per-request state where its state can resume. Such a worker is
credited tokens that it computes, and its queue is charged too few: keep
`--kv-storage-weight` at 0 for those engines.

| Input | Source |
| --- | --- |
| `prompt_tokens` | The request's tokens (`--model-path` or `--tokenizer-path`, prompts up to `--prepare-max-tokenize-bytes`); without them, its text bytes / 4. |
| `cached_tokens` | The KV event index (`--kv-events`): the leading prompt tokens each worker's GPU cache holds, and with `--kv-storage-weight` what its engine will load from the store it reads. Where that is not known, as when the store gives no answer (past its deadline, its pools not answering, its breaker open, too many requests out, or unreadable), the store counts for nothing in that decision. A request the index cannot match (no tokens, media, or no candidate's events indexed) uses a text tree of past placements: the healthy candidate with the longest text match is credited `prompt_tokens` times the share of the text it matched. The tree shares `--eviction-interval` and `--max-tree-size` (a per-worker cap) with `cache_aware`. |
| `inflight_prefill_tokens` | Tokens charged to the worker whose prefill has not finished, `mesh_worker_prefill_tokens{worker}`. |
| `inflight_requests` | `mesh_worker_requests_active{worker}`. |
| `request_token_equivalent` | `--agentic-request-token-equivalent` (512). Keep it equal to the engine's `ATOM_DP_LB_REQ_EQUIV`. |

The selected worker is charged what it computes by that count: the prompt less
its `device` tokens and less its `stored` tokens, whatever the store's weight,
since a load waits on a store while the GPU serves other requests. At a weight of 0 that is its `uncached_tokens`. The charge is released
when its P/D prefill response completes or at a streaming response's first frame.
Non-streaming regular, gRPC and ext-proc single-worker requests are not
charged, so their prefills weigh only through `inflight_requests`. Under
idx2idx the planner selects decode first, so `agentic` chooses among the
prefill workers on its rank. For a request the index can match, `agentic`
predicts the selected worker's blocks (`on_routed`) and reports an estimated
hit ratio, reconciled with the cached tokens the engine reports: what the
worker holds and loads, over the prompt. Where what its engine loads from its
store is not known, the decision carries no estimate.

## Branches

| Branch | Meaning |
| --- | --- |
| `hit`, `relocate`, `miss` | By the index: the selected worker is credited the most, its store's tokens counted at their weight; another worker is credited more but its queue outweighs the reuse, whatever the selected one loads; no candidate holds anything that counts. |
| `text_hit`, `text_relocate`, `text_miss` | The same, by the text tree. |
| `unmatched` | Neither tokens nor text. |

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
  Mooncake Store is asked), an engine's own rule for what it loads from a store
  (`stored` above), atomic selection and charge, and a session-owner layer.

```sh
atomesh launch --pd-disaggregation --prefill http://p:8000 --decode http://d:8000 \
  --model-path <model> --kv-events --prepare-max-tokenize-bytes 4194304 \
  --tokenizer-cache-enable-l1 --prefill-policy agentic --decode-policy dp_sticky
```
