# kv_aware routing

`kv_aware` places each request on the worker (`url@rank`) with the lowest cost
of Dynamo's default KV router: what the worker would have to prefill with this
prompt on top of its queue, less a credit for the prefix its engine already
holds, plus a charge per in-flight request.

```text
decay   = 1 / (1 + overlap_credit_decay
                 * (inflight_prefill_tokens - the least of the candidates') / prompt_tokens)
credit  = overlap_credit * decay * device_tokens
        + kv_share_weight   * shared_tokens
        + kv_storage_weight * stored_tokens
prefill = max(0, inflight_prefill_tokens + prompt_tokens - credit)
cost    = prefill_load_scale * prefill + request_tokens * inflight_requests
```

The cost is in tokens where Dynamo's is in blocks: the two rank workers alike
(divide by the block size), and the router need not know an engine's block size.
With the defaults the cost is `inflight_prefill_tokens` plus the prompt tokens
the worker's device cache does not hold.

| Input | Source |
| --- | --- |
| `prompt_tokens` | The request's tokens (`--model-path` or `--tokenizer-path`, prompts up to `--prepare-max-tokenize-bytes`); without them, its text bytes / 4. |
| `device_tokens` | The KV event index (`--kv-events`): the leading prompt tokens the worker's device cache holds. |
| `shared_tokens` | Past those, what its engine will copy in from the device pools of its share group. Counted only with `--kv-share-weight` above 0. |
| `stored_tokens` | Past those, what its engine will load from the store it reads. Asked only with `--kv-storage-weight` above 0; a store that does not answer adds none. |
| `inflight_prefill_tokens` | Tokens charged to the worker whose prefill has not finished, `mesh_worker_prefill_tokens{worker}`. |
| `inflight_requests` | `mesh_worker_requests_active{worker}`. |

| Weight | Flag (default) | Dynamo |
| --- | --- | --- |
| `overlap_credit` | `--kv-aware-overlap-credit` (1) | `overlap_score_credit` |
| `overlap_credit_decay` | `--kv-aware-overlap-credit-decay` (0) | `overlap_score_credit_decay` |
| `prefill_load_scale` | `--kv-aware-prefill-load-scale` (1) | `prefill_load_scale` |
| `request_tokens` | `--kv-aware-request-tokens` (0) | `decode_active_request_weight` times the block size |
| temperature | `--kv-aware-temperature` (0) | `router_temperature` |
| `kv_share_weight` | `--kv-share-weight` (0), the router's | `shared_cache_multiplier` |
| `kv_storage_weight` | `--kv-storage-weight` (0), the router's | `host_cache_hit_weight`, `disk_cache_hit_weight` |

At temperature 0 the lowest cost wins, ties at random. Above 0 the worker is a
softmax sample: each cost's distance from the lowest, over the costs' range and
the temperature, is its negative logit, so a higher temperature spreads requests
further from the lowest cost.

A request the tiers cannot match (no tokens, media, or no candidate's events
indexed) is credited nothing and placed by load alone; there is no text tree.
The selected worker is charged the prompt tokens its engine will not reuse,
where and for as long as [`agentic`](agentic_cost.md) charges its own, and a
request the tiers can match predicts its blocks on that worker (`on_routed`).

## Branches

| Branch | Meaning |
| --- | --- |
| `hit`, `relocate`, `miss` | By the tiers: no candidate's engine holds a longer prefix than the selected worker's; another does; no candidate holds any. |
| `unmatched` | The tiers cannot match the request. |

## Requirements and limits

- `--kv-events`: configuration rejects `kv_aware` without it.
- Prefill and regular pools only: configuration rejects `kv_aware` for decode,
  including `--policy kv_aware` in P/D mode without `--decode-policy`. Dynamo's
  cost for decode workers, and its decode-load term, are not carried over: the
  router does not charge decode load to the workers of these pools, so a
  worker's decode weighs through `request_tokens` alone.
- DP engines need `--dp-aware` for their KV events to be followed, as for
  `agentic`.
- A rank whose KV event stream lost batches is credited its events raised to
  the prompts routed to it, as for every policy that reads the index.

```sh
atomesh launch --pd-disaggregation --prefill http://p:8000 --decode http://d:8000 \
  --model-path <model> --kv-events --prepare-max-tokenize-bytes 4194304 \
  --tokenizer-cache-enable-l1 --prefill-policy kv_aware --decode-policy dp_sticky
```
