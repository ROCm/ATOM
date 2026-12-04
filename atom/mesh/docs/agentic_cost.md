# Agentic routing

`agentic` places each request on the worker (`url@rank`) with the lowest
prefill cost, so a long multi-turn prompt stays where its KV lives until that
worker's queue costs more than prefilling the prompt elsewhere:

```text
cached_tokens   = device + share_weight * shared + host_weight * host
                + storage_weight * stored
uncached_tokens = max(prompt_tokens - cached_tokens, 0)
cost = inflight_prefill_tokens + uncached_tokens
     + request_token_equivalent * inflight_requests
```

The minimum cost wins, ties at random. A hit saves only the prefill it covers,
with no extra bonus, as in the engine's `least_tokens` DP balancer.

`device` is what the worker's GPU cache holds of the prompt. The other three
are what its engine takes from the tiers below it, each past the one before:
`shared` copied in from the device pools of its share group, `host` restored
from its own host memory, `stored` loaded from the store it reads. A token of
a tier counts at the tier's weight, from 0 to 1, against 1 for a token on the
device: at 1 a restore is as good as a device hit, and at 0, the default of
all three, the tier is not asked and the cost is that of the device alone.

| Input | Source |
| --- | --- |
| `prompt_tokens` | The request's tokens (`--model-path` or `--tokenizer-path`, prompts up to `--prepare-max-tokenize-bytes`); without them, its text bytes / 4. |
| `cached_tokens` | The KV tiers (`--kv-events`): the leading prompt tokens each worker's GPU cache holds by the KV event index, and what its engine takes from the tiers below it, at `--kv-share-weight`, `--kv-host-weight` and `--kv-storage-weight`. A store that gives no answer (past its deadline, its breaker open, too many requests out, or unreadable) counts for nothing in that decision. A request the index cannot match (no tokens, media, or no candidate's events indexed) uses a text tree of past placements: the healthy candidate with the longest text match is credited `prompt_tokens` times the share of the text it matched. The tree shares `--eviction-interval` and `--max-tree-size` (a per-worker cap) with `cache_aware`. |
| `inflight_prefill_tokens` | Tokens charged to the worker whose prefill has not finished, `mesh_worker_prefill_tokens{worker}`. |
| `inflight_requests` | `mesh_worker_requests_active{worker}`. |
| `request_token_equivalent` | `--agentic-request-token-equivalent` (512). Keep it equal to the engine's `ATOM_DP_LB_REQ_EQUIV`. |

The selected worker is charged what it computes: the prompt less its `device`
tokens and less every token its engine takes from a tier below, whatever the
tier's weight, since a restore, a copy or a load waits on memory or a store
while the GPU serves other requests. With the weights at 0 that is its
`uncached_tokens`. The charge is released when its P/D
prefill response completes or at a streaming response's first frame.
Non-streaming regular, gRPC and ext-proc single-worker requests are not
charged, so their prefills weigh only through `inflight_requests`. Under
idx2idx the planner selects decode first, so `agentic` chooses among the
prefill workers on its rank. For a request the index can match, `agentic`
predicts the selected worker's blocks (`on_routed`) and reports an estimated
hit ratio, reconciled with the cached tokens the engine reports: what the
worker holds and takes from every tier, over the prompt. Where the store the
selected worker reads gave no answer, what its engine loads is not known and
the decision carries no estimate.

## Branches

| Branch | Meaning |
| --- | --- |
| `hit`, `relocate`, `miss` | By the index: the selected worker holds the longest prefix, the tiers below its device counted at their weights; another worker holds a longer one but its queue outweighs the reuse; no candidate holds anything that counts. |
| `shared`, `host` | A `hit` whose worker's engine copies part of the prefix in from its share group; else, one whose engine restores part of it from its own host memory. A worker selected over one that holds more is a `relocate`, whatever it copies or restores. |
| `text_hit`, `text_relocate`, `text_miss` | The same, by the text tree. |
| `unmatched` | Neither tokens nor text. |

## Requirements and limits

- Prefill and regular pools only: configuration rejects `agentic` for decode,
  including `--policy agentic` in P/D mode without `--decode-policy`.
- DP engines need `--dp-aware` for their KV events to be followed. Messages and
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
