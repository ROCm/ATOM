# Agentic routing

`agentic` places each request on the worker (`url@rank`) with the lowest
prefill cost, so a long multi-turn prompt stays where its KV lives until that
worker's queue costs more than prefilling the prompt elsewhere:

```text
uncached_tokens = max(prompt_tokens - cached_tokens, 0)
cost = inflight_prefill_tokens + uncached_tokens
     + request_token_equivalent * inflight_requests
```

The minimum cost wins, ties at random. A hit saves only the prefill it covers,
with no extra bonus, as in the engine's `least_tokens` DP balancer.

| Input | Source |
| --- | --- |
| `prompt_tokens` | The request's tokens (`--model-path` or `--tokenizer-path`, prompts up to `--prepare-max-tokenize-bytes`); without them, its text bytes / 4. |
| `cached_tokens` | The KV event index (`--kv-events`): the leading prompt tokens each worker's GPU cache holds. A request the index cannot match (no tokens, media, or no candidate's events indexed) uses a text tree of past placements: the healthy candidate with the longest text match is credited `prompt_tokens` times the share of the text it matched. The tree shares `--eviction-interval` and `--max-tree-size` (a per-worker cap) with `cache_aware`. |
| `inflight_prefill_tokens` | Tokens charged to the worker whose prefill has not finished, `mesh_worker_prefill_tokens{worker}`. |
| `inflight_requests` | `mesh_worker_requests_active{worker}`. |
| `request_token_equivalent` | `--agentic-request-token-equivalent` (512). Keep it equal to the engine's `ATOM_DP_LB_REQ_EQUIV`. |

The selected worker is charged its `uncached_tokens`, released when its P/D
prefill response completes or at a single-worker response's first chunk: the
first HTTP frame, the first ext-proc response body message, or the first gRPC
engine chunk. A non-streaming single-worker request stays charged only on an
ATOM backend (`--backend atom`), for a single prompt (not a `/v1/completions`
prompt array or a `/generate` batch) without media whose routing tokens are its
`input_ids`, the gRPC engine's, or encoded with the special tokens (as `agentic`,
and `cache_aware` with `--kv-events`, encode them; `prefix_hash` alone encodes
without them), with a full block, where the selected rank's KV events
(`--kv-events`) are followed; it is released when the rank stores the last full
block. Everything else, vLLM and SGLang backends included, is not
charged, as its first chunk comes only after decoding, and its prefill weighs
only through `inflight_requests`. A cancelled or failed request releases it
when its load guard drops. Under
idx2idx the planner selects decode first, so `agentic` chooses among the
prefill workers on its rank. For a request the index can match, `agentic`
predicts the selected worker's blocks (`on_routed`) and reports an estimated
hit ratio, reconciled with the cached tokens the engine reports.

## Branches

| Branch | Meaning |
| --- | --- |
| `hit`, `relocate`, `miss` | By the index: the selected worker holds the longest prefix; another worker holds a longer one but its queue outweighs the reuse; no candidate holds any. |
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
- Not covered: cache tiers below the GPU (Mooncake Store, LMCache), atomic
  selection and charge, and a session-owner layer.

```sh
atomesh launch --pd-disaggregation --prefill http://p:8000 --decode http://d:8000 \
  --model-path <model> --kv-events --prepare-max-tokenize-bytes 4194304 \
  --tokenizer-cache-enable-l1 --prefill-policy agentic --decode-policy dp_sticky
```
