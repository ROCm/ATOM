# Atomesh Mocker

`atom/mesh/mocker` is a standalone crate for fixture-driven Atomesh mock and benchmark workflows.

## Build

From `atom/mesh/mocker`:

```bash
cargo build
```

From `atom/mesh`:

```bash
cargo build --manifest-path mocker/Cargo.toml
```

## Workflow

Run the workflow in three terminals.

### 1. Start Virtual Workers

Start one or more virtual backend workers first:

```bash
cd ATOM/atom/mesh/mocker && ./target/debug/atomesh-mocker virtual-workers \
  --ip 127.0.0.1 \
  --base-port 30010 \
  --workers 1 \
  fixtures/http_regular_chat.json
```

Workers bind to `base-port + worker_index`. For example, `--base-port 30010 --workers 2` starts workers on `30010` and `30011`.

### 2. Start Atomesh

Start Atomesh and point it at the virtual worker URL:

```bash
cd ATOM/atom/mesh && cargo run -- launch \
  --host 127.0.0.1 \
  --port 30000 \
  --worker-urls http://127.0.0.1:30010
```

To enable TLS on Atomesh, add the certificate and private key paths:

```bash
cd ATOM/atom/mesh && cargo run -- launch \
  --host 127.0.0.1 \
  --port 30000 \
  --tls-cert-path ./fullchain.pem \
  --tls-key-path ./privkey.pem \
  --worker-urls http://127.0.0.1:30010
```

Adjust the Atomesh launch arguments to match the router mode you want to test. For PD mode, start multiple virtual workers and pass the corresponding prefill/decode worker URLs to Atomesh.

### 3. Start Benchmark Requests

Run the benchmark request producer/consumer pipeline against Atomesh:

```bash
cd ATOM/atom/mesh/mocker && ./target/debug/atomesh-mocker benchmark-request \
  --base-url http://127.0.0.1:30000 \
  --producer-threads 1 \
  --consumer-threads 4 \
  fixtures/http_regular_chat.json
```

For TLS, use an `https://` base URL and either trust the server certificate or
skip validation for local debugging:

```bash
cd ATOM/atom/mesh/mocker && ./target/debug/atomesh-mocker benchmark-request \
  --base-url https://127.0.0.1:30000 \
  --producer-threads 1 \
  --consumer-threads 4 \
  --tls-ca-cert-path ../fullchain.pem \
  fixtures/http_regular_chat.json

cd ATOM/atom/mesh/mocker && ./target/debug/atomesh-mocker benchmark-request \
  --base-url https://127.0.0.1:30000 \
  --producer-threads 1 \
  --consumer-threads 4 \
  --tls-accept-invalid-certs \
  fixtures/http_regular_chat.json
```

`benchmark-request` keeps producing requests until `Ctrl-C`. Metrics are printed every 5 seconds.

## Test Harness

`test_harness.rs` provides fixture-driven integration tests for the mocker crate. It starts virtual workers, creates an in-process Atomesh app/router, sends the fixture request through Atomesh, and validates the response plus runtime routing state.

Run all harness cases from `atom/mesh/mocker`:

```bash
cargo test test_atomesh_harness
```

Run one focused case:

```bash
cargo test test_atomesh_harness_http_regular_chat
```

From `atom/mesh`, use the mocker manifest explicitly:

```bash
cargo test --manifest-path mocker/Cargo.toml test_atomesh_harness
```

The harness does not require a separately running Atomesh server or virtual worker process; it owns those resources inside the test.

A worker notes the endpoints it is asked on, which a harness case checks with `assert_worker_path_contains`. It keeps the last 1,024 of them: a worker that serves a long run holds no more.

## Fixtures

Fixture JSON files live directly under `fixtures/`. Pass fixture paths explicitly:

```bash
./target/debug/atomesh-mocker benchmark-request \
  --base-url http://127.0.0.1:3000 \
  fixtures/http_regular_chat.json \
  fixtures/http_regular_generate.json
```

## Cache mode

A virtual worker answers the prompt of its fixture with the fixture's answer and keeps no
state. With `--cache-model` each worker also models a KV cache, so that cache-aware
routing can be exercised without GPUs:

```bash
./target/debug/atomesh-mocker virtual-workers \
  --base-port 30010 --workers 2 \
  --cache-model --block-tokens 16 --kv-capacity-blocks 4096 \
  fixtures/http_regular_generate.json
```

These workers model `/generate` requests that carry `input_ids`; with `--tokenizer-path`
they model text prompts and chats too (see below).

In cache mode a worker answers every prompt whose tokens it knows, sent to an endpoint
it has a fixture for, with that fixture's answer, and reports the prompt tokens it
reused where an engine reports them:

| Request | Reused tokens |
|---------|---------------|
| `/generate` | `meta_info.cached_tokens`, with `meta_info.prompt_tokens` and `completion_tokens` |
| `/v1/completions`, `/v1/chat/completions` | `usage.prompt_tokens_details.cached_tokens` |
| gRPC `Generate` | `GenerateComplete.cached_tokens` |

The model (`cache_model.rs`) passes `fixtures/cache_model_vectors.json`, whose `rules`
state it in full:

- Each DP rank of a worker is a unit (`url@rank` in the router) with a device tier of
  `--kv-capacity-blocks` blocks of `--block-tokens` tokens. A request holds the blocks
  of its prompt while it runs; when it finishes they become evictable from the tail of
  the prompt first.
- The answer extends the request's chain: every full block of output is one more
  block, so a next turn that goes on with the answer's ids reuses the prompt and the
  answer of the turn before. The block that holds a prompt's last token is always
  computed.
- With `--shared-group` the DP ranks of a worker see each other's device tiers.
- With `--lower-capacity-blocks` the blocks a worker's units evict fall into a lower
  tier, which all of them read.

The reuse is only right if the worker's tokens of a prompt are the tokens the router
routes the request by:

| Prompt | The worker's tokens |
|--------|---------------------|
| `/generate` with `input_ids` | the ids |
| `/generate` with `text`, `/v1/completions` with a `prompt` string | encoded with `--tokenizer-path`, with the special tokens |
| `/v1/chat/completions` | the chat rendered with the template of `--tokenizer-path`, or with `--chat-template`, then encoded with the special tokens |
| gRPC | the ids the router sends |
| `/v1/responses`, `/v1/messages` | none: the router has no template to route these APIs by tokens and places them by their text, so the request is answered from the fixture alone |

Without `--tokenizer-path` the workers know the tokens of `/generate` requests with
`input_ids` and of gRPC requests only, as the workers of the example above. A text
prompt or a chat is then refused with 422, and so is, with a tokenizer, a request that
names another model than the fixture's or carries media: the fixture's answer, in no
time and without a usage, would pass for a unit's, and the request would be missing
from `/cache_stats`. Only `/v1/responses` is answered from the fixture in cache mode.

A request the router refuses is refused by the worker with the router's status and
reason, as a chat without `messages` or one that asks for no token (`max_tokens: 0`; the
router's chat API wants 1 at least, SGLang's `/generate` serves `max_new_tokens: 0`).
Such a request does not come through a router; one sent to a worker directly gets the
400 instead of the fixture's answer without a usage.

These are not a copy of the router's rules. An HTTP worker calls the router's own
`routing_tokens` (`src/routers/ingress.rs`), which returns the tokens the HTTP and PD
routers hand to a policy that wants them, over a tokenizer registry of the worker's
side in which `--tokenizer-path` is registered by the workflow the router registers a
worker's tokenizer with. For both sides to load the same tokenizer:

- A request names the fixture's model (`"model"`): the router finds a tokenizer by it.
- The worker names `--tokenizer-path` to the router: at `/get_model_info`
  (`tokenizer_path`, which a router reads under `--backend sglang`) and in its
  `/v1/models` card (`root`, read under `--backend vllm` and `atom`).
- A router started with a `--tokenizer-path` or a `--chat-template` of its own uses
  those instead: give the workers the same files.
- The path is a local `tokenizer.json` or the directory of one. A model whose chats
  the router renders with the model's own encoder (the `model_type` in the
  `config.json` beside the tokenizer) is rendered so by the workers too.

For a real model, name the directory the engines serve, as
`--tokenizer-path /models/deepseek-ai/DeepSeek-V4.1-Flash`: a router that is given no
`--model-path` loads its tokenizer from there as well, from the `root` of the workers'
model cards. `cache_routing_tests/checkpoint.rs` runs DeepSeek-V4.1-Flash's own examples
of chats (a system prompt, tools, tool results, reasoning) through the router and the
workers, behind the HTTP router and over vLLM pairs. It runs where
`ATOMESH_MOCKER_CHECKPOINT` names the directory of the checkpoint's files and says
`SKIPPED` where it does not. What it holds the workers to:

- The router's tokens of a request are the checkpoint's own rendering of it, and the
  workers count the same tokens, on every leg.
- With tools in the request the model's encoder keeps the reasoning of every answer,
  so a turn's prompt begins with the whole prompt of the turn before, and a unit reuses
  it all but for the block of its last token. Without tools the encoder drops the
  reasoning of a finished answer: the next question's prompt then lacks the one token
  that opened it.
- A tool call needs its `id`; the router refuses a chat without it.

A worker tokenizes every leg it gets, on one of at most 16 threads, each with a copy
of the tokenizer that it loads when the worker starts.

The answer has as many tokens as the request allows (`max_tokens`,
`max_completion_tokens`, `sampling_params.max_new_tokens`), else `--output-tokens`, and
ends where the context does: prompt and answer have `--context-length` tokens at most,
which the worker reports as `context_length` at `/get_server_info`. A prompt longer than
that is refused with 400. The answer's ids are a function of the prompt. `/generate`
returns them as `output_ids`: the next
turn's `input_ids` are the prompt, these ids and the new tokens. A chat's next turn
carries the answer as the client sends it back, in the client's words: it reuses the
blocks the prompt of the turn before filled, and the blocks of that turn's answer stay
in the unit unused, as they do in an engine a recorded conversation is replayed to. A
gRPC worker answers with its fixture's ids.

A request is served by the DP rank it names (`data_parallel_rank`), else by the next
rank in turn. One that names a rank the worker does not have is refused (400, gRPC
`INVALID_ARGUMENT`): served by another rank, a request the router sent astray would
pass for one it placed. An SGLang gRPC request always names one: its field is a plain
integer, so a request whose router sets none is served by rank 0. It is answered as a
stream when it asks for one (`"stream": true`),
whatever its fixture: with the fixture's chunks, then its usage, which comes with the
last chunk of `/generate`, sent again, and for an OpenAI API in a chunk of its own if
the request asks for it (`"stream_options": {"include_usage": true}`), as an engine
sends it. A chat fixture's answer is sent in the shape the request asks for: as the
`delta` of a `chat.completion.chunk`, or whole as the `message` of a
`chat.completion`. `GET /cache_stats` shows, per rank, the requests served, their
prompt and reused tokens, and the blocks held.

| Flag | Default | |
|------|---------|---|
| `--cache-model` | off | Serve in cache mode |
| `--block-tokens` | 16 | Tokens per block |
| `--kv-capacity-blocks` | 0 | Blocks the device tier of a unit holds; 0 holds every block |
| `--lower-capacity-blocks` | 0 | Blocks the lower tier of a worker holds; 0 for no lower tier |
| `--dp-size` | 1 | DP ranks of each worker, reported as `dp_size` at `/get_server_info` |
| `--shared-group` | off | The DP ranks of a worker see each other's device tiers |
| `--output-tokens` | 16 | Tokens of the answer to a request that allows any number |
| `--context-length` | 1048576 | Tokens of a prompt and its answer at most |
| `--tokenizer-path` | none | The `tokenizer.json`, or its directory, the workers name to the router: both sides encode prompts and render chats with it |
| `--chat-template` | none | The chat template file the router is started with, in place of the tokenizer's own |

The flags of a mode are refused without the flag that turns the mode on: those above
and the P/D flags without `--cache-model`, the `--kv-event-*` flags without
`--kv-events`, the service-time flags without `--service-calibration`.

### KV events

With `--kv-events` every change of a unit's device tier is published as a KV event, as
an ATOM engine publishes its own, so a router started with `--kv-events` follows a
virtual worker by the path it follows a real one by:

- The worker reports at `/kv_event_sources` where each DP rank publishes: a ZMQ PUB
  endpoint and a replay endpoint, and the block size. The ports are of the system's
  choice.
- A batch is `[topic, seq, payload]`, the payload ATOM's msgpack `[ts, events, rank]`
  with `BlockStored` (hashes, parent hash and the blocks' tokens), `BlockRemoved` and,
  as seq 0, `AllBlocksCleared`. The hashes are the router's own prefix hashes of the
  same tokens.
- A request publishes one batch for the blocks of its prompt, one for each block its
  answer fills, and one for what the unit evicts when it finishes.
- A unit keeps its last batches for a router that asks to have them replayed: 10,000
  of them, as an ATOM engine does by default, and no more than 16 MiB, a bound an
  engine does not have. The batch of a step of thousands of tokens is some 30 KB, and a
  fleet of virtual units would else keep 300 MB each. The last batch is kept whatever
  its size.
- `--kv-event-delay-ms` publishes each batch that long after its change; the batch's
  `ts` stays the time of the change, so `/kv_events/sources` on the router shows the
  delay as `lag_secs`.
- `--kv-event-drop-rate` loses that share of the batches, chosen by `--kv-event-seed`.
  A lost batch takes its sequence number, is not sent and cannot be replayed, as a
  batch an engine's send queue had no room for: the router clears what it indexed of
  the rank and takes the stream as partial from then on.

The lower tier publishes nothing: the router reads a store from the store, not from
events. A gRPC worker publishes as an HTTP one, but a router follows only HTTP
workers, which it can ask for their sources.

Workers that take `/generate` requests with `input_ids` (add `--tokenizer-path` for
text prompts and chats), and a router that follows their events:

```bash
./target/debug/atomesh-mocker virtual-workers \
  --base-port 30010 --workers 2 --cache-model --kv-capacity-blocks 4096 \
  --kv-events --kv-event-delay-ms 200 \
  fixtures/http_regular_generate.json

./target/debug/atomesh launch --port 30000 --policy agentic --kv-events \
  --worker-urls http://127.0.0.1:30010 http://127.0.0.1:30011
```

| Flag | Default | |
|------|---------|---|
| `--kv-events` | off | Publish the units' KV events; needs `--cache-model` |
| `--kv-event-delay-ms` | 0 | Milliseconds from a change to its batch |
| `--kv-event-drop-rate` | 0 | Share of the batches lost, 0 to 1 |
| `--kv-event-seed` | 0 | Decides which batches are lost |

### Service time

In cache mode a request takes no time unless the workers are given a calibration table
(`--service-calibration`). With one, each unit takes the time over a request that the
table gives for the work, so the time to first token depends on the unit's queue and on
the prompt tokens its cache did not hold:

- A request is read first, which is what a server does before its engine sees the
  prompt and takes no place in the unit. What the worker itself spent on the request,
  as on tokenizing it, counts as part of that time.
- A unit runs `--max-num-seqs` requests at once; the others wait in the order they came.
- A request that runs restores what it reuses of the lower tier, and prefills
  the prompt tokens it missed in the unit's steps. A step prefills at most
  `--max-num-batched-tokens` tokens, taken from the running requests in the order they
  were admitted: a long prompt takes several steps, and a later request waits for its
  share of a step.
- With `--long-prefill-token-threshold` a prompt gets at most that many tokens of a
  step while its unit has other requests, as in a vLLM engine: a long prompt then
  leaves the rest of every step to the requests behind it, and takes more steps
  itself. A prompt that is the unit's only request gets the steps whole.
- With `--step-group-units N` the units step together, `N` in a row counted over the
  workers of the process and their DP ranks, as the DP ranks of one engine that run
  every step in lockstep. A step then lasts as long as the longest of the units'
  batches: a unit with a short batch waits for the others, and a request that comes
  to a unit with nothing to do while the others' step runs waits for the step's end.
- A unit whose table has `"schedules_ahead": true` schedules the next step when a step
  begins to run, from the requests it knows then, as a vLLM engine does with its queue
  of two batches. A request that comes while a step runs and another is scheduled is
  put into the step after those: the engine counts it as scheduled from then, so that
  its prefill time is the scheduled step and its own. Where nothing was scheduled
  ahead, a request's step runs as soon as the step before it ends.
- After the hand-off and its first decode step the request's first token is out; each
  further token takes one decode step. The request keeps its slot until its last token.
- The request reuses what its unit holds when it starts to run. What it misses enters
  the cache, and is published, as it is computed: after each step, and when a block of
  the answer is full.
- A stream gets the fixture's chunks when the request's first token is out and its
  usage when the last is. Without a stream the whole answer comes with the last token.
- A request whose client closes the connection is aborted where it is: its slot is
  free for the next request, the unit's steps compute no more of its prompt, and what
  it held of the cache is given back as a finished request's is. The unit does not
  count it among the requests it served.

A table is JSON:

```json
{
  "fingerprint": {"model": "...", "backend": "vllm", "parallelism": "TP8",
                  "max_num_seqs": 64, "max_num_batched_tokens": 8192, "block_tokens": 16},
  "prefill_step_ms": [[256, 4.0], [1024, 12.0], [2048, 20.0]],
  "per_request_ms": 0.25,
  "schedules_ahead": false,
  "read_prompt_ms": 1.0,
  "restore_ms_per_token": 0.002,
  "handoff_ms": 0.0,
  "decode_first_step_ms": 8.0,
  "decode_step_ms": 4.0
}
```

`prefill_step_ms` gives a step's time by the tokens of its batch, interpolated between
the points and held past the last; a step takes `per_request_ms` more for each running
request. The other times are, per request: reading it, restoring one token from the
lower tier, the hand-off from prefill to decode, its first decode step, and each later
one. They are measured on an engine without competing requests. An optional
`handoff_ms_per_token` (0 if left out) adds to the hand-off for each token whose blocks
the decode unit of a P/D pair receives. `schedules_ahead` may be left out too, for an
engine that schedules a step when the one before has ended.

The `fingerprint` names the serving configuration the table was measured on. The
workers refuse to start with a table whose fingerprint is not the configuration they
stand for: the fixture's `model`, `--backend`, `--parallelism`, `--max-num-seqs`,
`--max-num-batched-tokens`, `--long-prefill-token-threshold` (in the table as
`long_prefill_token_threshold`, left out for 0) and `--block-tokens`. A table without a `backend` is for
any.

`fixtures/service_calibration.json` is a table for tests, whose times are made up; it
fits the fixtures and the defaults of the flags.

| Flag | Default | |
|------|---------|---|
| `--service-calibration` | none | The calibration table; needs `--cache-model` |
| `--max-num-seqs` | 8 | Requests a unit runs at once |
| `--max-num-batched-tokens` | 2048 | Prompt tokens a step prefills at most |
| `--long-prefill-token-threshold` | 0 | Tokens of a step one prompt gets at most beside others; 0 for no bound |
| `--step-group-units` | 1 | Units in a row that run their steps together |
| `--parallelism` | `virtual` | How the model is spread over devices, as `TP8` |

### P/D pairs

With `--backend vllm` or `--backend atom` a worker in cache mode serves the legs the PD
router makes of a request as that backend's prefill and decode servers do, so a router
started with `--pd-disaggregation` and the same `--backend` runs its own pairing
against virtual workers. A request that carries `kv_transfer_params` is a leg: the
prefill leg with `do_remote_decode`, the decode leg with `do_remote_prefill`. Each
server is a unit (or one per DP rank) with a cache of its own.

- A prefill unit looks the prompt up in its cache, computes what it missed, under the
  service-time model in its slots and steps, and answers with the one token the router
  caps the leg at, when the prompt is computed. It reports its own reuse in `usage`
  and publishes its KV events as any unit.
- A decode unit computes nothing of the prompt. It holds what its cache has of it,
  waits until the prefill unit has computed the prompt, takes the hand-off time of the
  tokens whose blocks it receives (`handoff_ms + handoff_ms_per_token * tokens`), then
  a slot of its own, and decodes: `decode_first_step_ms` to the first token and
  `decode_step_ms` for each further one. It waits for the prefill and for the hand-off
  without a slot. The blocks of the prompt are in its cache from the hand-off on, with
  those of its answer as they fill, and are published: the router indexes the decode
  pool too.
- Without a calibration table neither leg takes time, and the decode unit waits for
  nothing.
- A vLLM decode leg whose prefill leg never ends on the prefill server it names (the
  leg was refused, aborted, or sent elsewhere) waits for it for 600 s and then fails
  with 502.

The two backends differ in what the legs carry and in what the decode server reports:

| | `--backend vllm` | `--backend atom` |
|---|---|---|
| The router sends | both legs at once, and drops the prefill server's answer | the prefill leg, then the decode leg with the `kv_transfer_params` of the prefill server's answer (the relay) |
| The router reads of a prefill server | `GET /query` at its bootstrap port: an engine id per DP rank. A virtual server answers it at its own port, so give the router that port: `--prefill URL PORT` | `GET /kv_transfer_info`: `kv_producer` and a `tp_size`, which `--pd-role prefill` states |
| The prefill server's answer | its `usage` | its `usage`, the hand-off as `kv_transfer_params` (an id of the transfer, the server's address, its rank and its reuse as `prefix_cache_hit_tokens`) and, when the router asks with `return_token_ids`, the `prompt_token_ids` |
| The decode server's prompt | tokenized as the router's | the `prompt_token_ids` of the hand-off, else tokenized as the router's |
| The decode server waits for the prefill | by asking the prefill server at the `remote_bootstrap_addr` of its leg (`GET /kv_transfer/{transfer_id}`, a protocol of the virtual workers in place of the engines' transfer); a prefill server it cannot reach fails the request with 502 | not at all: the router sends its leg when the prefill server has answered |
| The decode unit receives | the blocks it does not hold, but for the last token, which it computes | every block of the prompt |
| `cached_tokens` in the decode server's `usage`, which the client reads | the prompt but for its last token: a vLLM decode engine counts every token it did not compute | the prefill unit's reuse, from the hand-off |

Over vLLM the client's `cached_tokens` is therefore not the reuse of the prefill pool,
with virtual workers as with real ones. The router reconciles a vLLM pair with the usage
of the prefill server's answer, so its `mesh_route_cache_tokens_total{pool="prefill",kind="cached"}`
and the `actual` of `mesh_route_cache_estimate_tokens_total` are that reuse, as the prefill
servers' `/cache_stats` shows it: `cached_tokens` is what a unit held of its prompts and
`received_tokens` what a decode unit received.

Not modelled: SGLang's dual dispatch (under `--backend sglang`, the default, both
servers of a pair would serve the request whole), ATOM's early handoff, chunked
transfer and concurrent dispatch (`--atom-pd-concurrent`: a virtual decode server has
no late-kv route, so the router falls back to the relay), vLLM's MoRI-IO connectors,
encode servers, and a transfer that fails once the prefill has ended.

Each prefill rank a server of its own, and each pool with the table measured on its
engines:

```bash
./target/debug/atomesh-mocker virtual-workers --base-port 30010 --workers 4 \
  --cache-model --kv-events --backend vllm --pd-role prefill \
  --tokenizer-path /models/tokenizer --service-calibration prefill.json \
  fixtures/http_pd_chat.json
./target/debug/atomesh-mocker virtual-workers --base-port 30020 --workers 2 \
  --cache-model --kv-events --backend vllm --pd-role decode \
  --tokenizer-path /models/tokenizer --service-calibration decode.json \
  fixtures/http_pd_chat.json

./target/debug/atomesh launch --port 30000 --backend vllm --pd-disaggregation \
  --prefill http://127.0.0.1:30010 30010 --prefill http://127.0.0.1:30011 30011 \
  --prefill http://127.0.0.1:30012 30012 --prefill http://127.0.0.1:30013 30013 \
  --decode http://127.0.0.1:30020 --decode http://127.0.0.1:30021 \
  --prefill-policy agentic --decode-policy dp_sticky --kv-events
```

| Flag | Default | |
|------|---------|---|
| `--backend` | `sglang` | The engine the workers stand for in a P/D pair: `sglang`, `vllm` or `atom` |
| `--pd-role` | none | The workers' part in a pair, `prefill` or `decode`, which an ATOM server states at `/kv_transfer_info` |

### Metrics

A worker in cache mode serves `GET /metrics`: what its units did, under the names and
labels an ATOM engine exports (`docs/metrics_guide.md`), so that a run on virtual workers
is read by the tools that read a run on engines.

| Series | Labels | |
|--------|--------|---|
| `atom:prefix_cache_requests_total` | | Requests the worker's units started to serve |
| `atom:prefix_cache_full_tokens_total` | | Their prompt tokens |
| `atom:prefix_cache_cached_tokens_total` | | Of those, the tokens a unit held in its own device tier |
| `atom:prefix_cache_offload_tokens_total` | | Of those, the tokens a unit loaded: from another unit of its group or from the lower tier |
| `atom:request_queue_time_seconds` | `dp_rank`, `engine_role` | Histogram: a request's time in the engine's queue as the engine measures it, from its sight of the prompt, when the request is read, to the first step scheduled for it: the wait for a slot, the restore, and the wait for its share of a step. Of a decode unit: the wait for the prefill unit, the hand-off and a slot |
| `atom:prefill_request_gpu_forward_seconds` | `dp_rank`, `pp_rank`, `tp_rank`, `engine_role` | Histogram: from that step's start to the end of the request's prefill, of a request a step prefilled |
| `atom:scheduler_requests` | `dp_rank`, `engine_role`, `state` | Requests of a unit that wait for a slot (`waiting`) and that have one (`running`) |
| `atom:dp_queued_prefill_tokens` | `rank` | Prompt tokens the running requests of a unit have yet to prefill |

The counters are the worker's, without labels, as an engine's are; the others are per DP
rank. `engine_role` is `default`, `pp_rank` and `tp_rank` are 0, and the histograms have
ATOM's latency buckets. Without a calibration table a request takes no time: its queue
time is 0 and it has no prefill time. Not exported, as the workers do not model them:
`atom:gpu_forward_seconds`, the `waiting_kv` state, `atom:scheduler_kv_cache_blocks`.

## Trace replay

The commands above answer one fixture over and over. To see what a routing policy does
with a workload, play a trace of it against the router in front of virtual workers in
cache mode: the router is the real binary with the flags of a deployment, the workers'
caches hold what the router's own placement put there, and every request is timed by the
service-time model. These commands do this:

| Command | |
|---------|---|
| `trace-gen` | Writes a synthetic multi-turn trace from a preset, parameters and a seed |
| `trace-import` | Writes a recording as a trace: `agentx` for the traces AgentX replays |
| `trace-stat` | Prints what a trace holds: sessions, turns, prompt lengths, and the reuse it allows |
| `replay` | Plays a trace against a router that is running, and leaves a run directory |
| `scenario` | Starts the workers and the router itself, plays a trace once per policy, and leaves a run directory per policy |

### Trace format

A trace is JSON lines, gzipped if the file's name ends in `.gz`. The first line is the
header, every other line one turn: one request of a session.

```json
{"trace":1,"vocab":32000,"source":{"generator":{"seed":0}}}
{"session":"s00000","turn":0,"at_ms":45,"append":[{"shared":{"seed":4964578127960768432,"tokens":2048}},{"seed":5318871231328697294,"tokens":2159}],"output_tokens":247}
{"session":"s00000","turn":1,"think_ms":919,"append":[{"seed":484296276284611356,"tokens":490}],"output_tokens":151}
{"session":"s00000-a0","turn":0,"parent":"s00000","parent_turn":1,"think_ms":300,"append":[[17,4,2301]],"output_tokens":64}
{"session":"s00000","turn":2,"think_ms":6977,"keep":4500,"append":[{"seed":6062982156884567054,"tokens":527}],"output_tokens":254}
```

| Header key | |
|------------|---|
| `trace` | The format's version, 1 |
| `vocab` | The token ids of a seeded run are below this |
| `source` | What made the trace: the generator's parameters with its seed, or an importer's source; optional |

| Turn key | |
|----------|---|
| `session` | The session's name, visible ASCII. Sent as `x-session-id` and `x-dynamo-session-id` |
| `turn` | 0 for the session's first turn; a session's turns are in order |
| `parent`, `parent_turn` | On the first turn of a sub-agent session: the session that spawns it, earlier in the file, and the turn of it that does so. Sent as `x-dynamo-parent-session-id` with every request of the sub-agent |
| `beside` | With `parent`, `true`: the session begins when the parent's turn is sent, not when it is answered |
| `join_turn` | With `parent`: the parent's turn that waits for the session to end, when it is not the turn after `parent_turn` |
| `detached` | With `parent`, `true`: no turn of the parent waits for the session |
| `at_ms` | Milliseconds from the start of the trace to the turn's start. On the first turn of a session without a parent it is when the session arrives. On any other turn it holds in an open loop only |
| `think_ms` | Milliseconds from the end of what the turn follows to its start |
| `after` | Turns of other sessions of the same tree that have their answers before the turn leaves: a list of `["<session>", <turn>]` |
| `keep` | Tokens the prompt keeps of the context it starts from; all of them when absent |
| `append` | The tokens the prompt adds to what it keeps: a list of parts, each an array of token ids, a run `{"seed": s, "tokens": n}`, a range of runs `{"seed": s, "first": a, "count": c, "tokens": n}`, or one of these as what every play shares, `{"shared": part}` |
| `output_tokens` | Tokens of the answer the turn asks for |

A turn does not repeat its session's context. Its prompt is the first `keep` tokens of the
context it starts from, followed by what it appends. That context is the prompt of the
turn before it followed by the answer that turn got from the worker: of the session's own
last turn, or, for the first turn of a sub-agent, of its parent's turn `parent_turn`. A
session without a parent starts from nothing. So `keep` absent goes on with the whole
conversation, `keep` equal to the length of the last prompt drops the answer (a client
that sends a recorded answer instead of the engine's appends it), and a smaller `keep`
cuts the context back, as a compaction does.

A run `{"seed": s, "tokens": n}` stands for `n` token ids that are a function of the seed:
the splitmix64 sequence that starts at state `s`, each number modulo `vocab`. Two prompts
that start with the same run share that prefix, which is how a trace states a system
prompt, or a block of a recorded trace whose text is not known, without carrying it.

A range of runs `{"seed": s, "first": a, "count": c, "tokens": n}` stands for `c` runs of
`n` ids each: the runs `a`, `a + 1`, and so on of the family `s`. Run `k` of a family is
the run whose seed is the first splitmix64 number of the state `s XOR k *
0xd6e8feb86659fd93` (the product modulo 2^64), so it is the same wherever it stands in
the trace. This is how an import states a recording that knows a prompt as a list of
block numbers: two prompts share the blocks that both name.

A part `{"shared": part}` has the ids of the part it holds, and has them in every play
of the trace: a replay that plays a session again (`replay`, "Repeating the trace")
gives every other run ids of the play's own. It is how a trace states what a second
client of the same kind would send again, a system prompt, apart from what it would not.
`trace-gen` marks the system prefix and the tenants' prefixes so, and an import the
blocks a recording declares as its tool definitions and system prompt.

What orders the turns of a trace:

- A turn follows the turn before it in its session: it leaves its `think_ms` after
  that turn has its answer.
- A session that a turn spawns begins when that turn has its answer, and its first turn
  leaves `think_ms` later. With `beside` it begins when the turn is sent, and starts
  from the turn's prompt, which has no answer yet.
- The parent's next turn waits for the sessions that the turn before it spawned, and its
  `think_ms` counts from the end of the last of them. A session can name a later turn
  of its parent to wait for it instead (`join_turn`), or have none wait (`detached`):
  it then runs beside its parent's turns. A session is played to its end with every
  session it spawned either way.
- A turn does not leave before the turns it names in `after` have their answers, or
  will get none because their session ended before them or is not played. No time is
  added to that. It keeps sessions that run beside each other in an order, as that of
  a recording, when the answers take longer than they did there. A trace in which two
  turns would wait for each other is refused.

Nothing else orders the turns of a trace; when each leaves is the pace of the replay
(see `replay`).

### `trace-gen`

```bash
./target/debug/atomesh-mocker trace-gen --preset agentic --set seed=7 --set sessions=128 \
  --out agentic.jsonl.gz
```

It prints the trace's SHA-256, which is `sha256sum` of the file written without `.gz`.
The same preset and `--set` values give the same bytes on every host.

Sessions without a parent arrive by a Poisson process. Each belongs to a tenant, picked
by a Zipf law. Its first prompt is the system prefix all sessions share, its tenant's own
prefix, and new tokens of its own; each later turn follows a think time and adds new
tokens to the context, which so grows by them and by the answers. Sub-agents are spawned
by a turn of a session without a parent and start from that session's context.

| Parameter | Default | |
|-----------|---------|---|
| `seed` | 0 | Another seed gives another trace of the same kind |
| `vocab` | 32000 | Token ids are below this |
| `sessions` | 64 | Sessions without a parent |
| `session_rate` | 4.0 | Those sessions arriving per second; 0 for all at the start |
| `system_tokens` | 2048 | Tokens of the prefix every such session starts with |
| `tenants` | 8 | Tenants; 0 for none |
| `tenant_zipf` | 1.1 | A tenant's weight is its rank to the power of minus this |
| `tenant_tokens` | 512 | Tokens of a tenant's own prefix |
| `turns` | [6, 14] | Turns of a session |
| `first_turn_tokens` | [1024, 6144] | New tokens of a session's first turn |
| `turn_tokens` | [128, 1536] | New tokens of each later turn |
| `output_tokens` | [32, 256] | Tokens of a turn's answer |
| `think_ms` | 2000 | The mean think time, in milliseconds; the times are exponential |
| `subagent_share` | 0 | Of all sessions, the share that are sub-agents |
| `subagent_turns` | [2, 5] | Turns of a sub-agent |
| `hot_share` | 0 | The share of the sessions without a parent that are hot |
| `hot_scale` | 1 | A hot session's turns add this many times the new tokens |

A range is `[least, most]`, drawn uniformly. The presets are these parameters with:

| Preset | Changes | What it is for |
|--------|---------|----------------|
| `agentic` | `subagent_share` 0.2 | Multi-turn sessions over shared prefixes, a fifth of them sub-agents: session affinity and cache awareness |
| `burst` | 256 sessions, all at the start, on one prefix of 8192 tokens, without tenants; 1 or 2 short turns | Many new sessions at once on one prefix: when to stay with the unit that holds it and when to spread |
| `hot` | `hot_share` 0.1, `hot_scale` 16; 8 to 16 turns of shorter prompts, 4 tenants | A tenth of the sessions with prompts 16 times as long: whether a policy sees the load they put on a unit |
| `churn` | 256 sessions at 8 a second, first turns of 4096 to 12288 tokens, 3 to 6 turns, 4 s to think, a prefix of 256 tokens | Over two million tokens of context no two sessions share, revisited after long think times: run it on units that hold less |
| `no-reuse` | 512 sessions at 16 a second, one turn of 1024 to 8192 tokens, no prefix | Prompts with nothing in common: routing by load alone |

### `trace-import`

```bash
./target/debug/atomesh-mocker trace-import agentx --input traces.jsonl \
  --out cc-traces.jsonl.gz
```

`agentx` reads the traces AgentX replays (aiperf's `weka_trace` format): the
`traces.jsonl` of a `semianalysisai/cc-traces-weka-*` dataset with one recording a line,
a recording's own JSON file, or a directory of such files. A recording is the requests a
coding agent made, with the sub-agents it spawned and theirs. It holds no text: a prompt
is `in` tokens long and a list of block numbers (`hash_ids`), each a block of
`block_size` tokens, and two prompts share a prefix where their lists start alike. The
import keeps that, the times, and the sessions AgentX sends a recording as, so that a
router sees of an import the sessions it sees of an AgentX run:

- **Sessions.** Not every request of a recording is of its agent's own conversation:
  there are calls with a prompt of their own (a title, a summary of a page), agents that
  work beside it on a fork of its context, and the agent's other conversations. AgentX
  tells them apart by the block numbers, and the import does the same, by the same
  names (`agentx_chains.rs` states the rule and where aiperf has it). The recording's
  own session is `<id>`. A session beside it is `<id>::aux:NNN` (one request to another
  model, with a small prompt, or with a long prompt and a short answer),
  `<id>::wg:GGG_MMM` (one of three or more agents forked from one request that ran
  beside each other) or `<id>::fa:NNN` (any other). A sub-agent is
  `<id>::sa:<agent_id>`, and its requests are split in the same way, into
  `<id>::sa:<agent_id>:aux:NNN` and so on.
- **Spawning and waiting.** Every session but the recording's own has that one as its
  parent, as in AgentX. The last of its turns recorded before the session spawns it
  (for a session that is not a sub-agent's: the last of them that had begun when the
  session did, so that a recording whose requests are not listed in the order of their
  times is imported too), `beside` if the session began before that turn had its answer. The first turn
  recorded after the session that began no earlier than the session ended waits for it
  (`join_turn`, where that is not the next turn); if there is none the session is
  `detached`. A sub-agent ends `duration_ms` after its `t`, any other session with the
  last of its requests.
- **Order.** A turn comes `after` the last request of each other session that the
  recording shows complete before it began: among the recording's own session and the
  sessions beside it, and among the sessions of each sub-agent. AgentX holds its
  requests back in the same way. What was one after the other in the recording is so
  not sent at once when the answers take longer than they did there.
- **Tokens.** A block is a run of the recording's own family, whose seed is the XXH3-64
  of the recording's `id`: block number `k` is run `k`. Prompts so share exactly the
  blocks the recording says they share, whichever sessions they are of, and nothing
  with another recording (`hash_id_scope` `local`). A prompt shorter than its blocks
  ends in a part of its last block; one that is longer ends in a run of its own.
- `keep` is the whole blocks the prompt starts with in common with the prompt before it
  in its session. It never reaches into the answer: the recording's next prompt goes on
  with the recorded answer, not with the one a replay gets, as in an AgentX run. The
  first turn of a session with a parent has `keep` 0: it starts from nothing, and what
  it has of its parent's prompt is in the blocks both name.
- `output_tokens` is the recorded `out`, and 1 where that is 0.
- `think_ms` is the time from the end of what the turn follows to its start, and 0 when
  it started before that end: for a session's first turn, the time from when the first
  of the sessions began that its turn spawns and one turn waits for, as AgentX starts
  those together, or, `beside`, from the sending of the turn that spawns it. A request
  ends `api_time` after its `t`. No think time is longer than `--idle-gap-cap-s`.
- `at_ms` is the recorded `t`, counted from the recording's earliest request.

What an AgentX run does and a replay of the import does not:

- AgentX keeps the recorded time between two requests of a session however long it is,
  and as it replays cuts the time in which a whole tree of sessions has no request in
  flight to 300 s (`--trace-idle-gap-cap-seconds`). The import cuts every think time to
  `--idle-gap-cap-s` instead, and `after` keeps the order: a turn leaves at most the
  cap after what it follows and comes after have ended, where AgentX may hold it longer
  while other sessions of the tree are busy.
- AgentX lets a turn that waits for sessions leave when they have ended and its own
  recorded time after the turn before it has passed. The import states the time after
  the last of what the turn follows, which is the same instant when every request
  takes its recorded time.
- The recorded model names, times to first token and content types are not kept.

A run shaped like an AgentX run plays the import with as many lanes as AgentX has
concurrency, each starting within its first recording and taking the next when one
ends (`replay`, "Repeating the trace" and "Starting within the sessions"):

```json
"workload": {"trace": "cc-traces.jsonl.gz"},
"driver": {"lanes": 2048, "duration_s": 3600, "repeat": true, "start": [0.25, 0.75],
           "chains": false}
```

`chains` is off because the chains of such prompts are some 20 KB a request, which the
driver would hash and write for every request of the run.

It differs from AgentX's run in this: AgentX draws the point of a start over the times
of all the sessions of a recording and goes on with each that was running at it, after
a warm-up request of its own, where the replay draws it over the turns of the
recording's own session and does not play the sessions that the turns before the point
spawned; and after the warm-up requests AgentX sends ten more requests a lane before it measures,
for which `driver.warmup_s` stands.

| Flag | Default | |
|------|---------|---|
| `--input` | | A `.jsonl` file with a recording a line, a `.json` file, or a directory of such files, taken in the order of their names |
| `--out` | | The trace to write; gzipped if it ends in `.gz` |
| `--vocab` | 32000 | Token ids are below this |
| `--idle-gap-cap-s` | 300 | Seconds no think time exceeds; AgentX runs with 300 for the time a session tree is idle (`--trace-idle-gap-cap-seconds`). 0 keeps the recorded times |
| `--max-context` | none | Leave out the recordings with a request whose prompt and answer exceed this many tokens, as AgentX does for the context window of the model it runs against |
| `--limit` | none | Take the first so many recordings |

It prints the trace's SHA-256, how many recordings it took and left out, how many
sessions are beside a recording's or a sub-agent's own (`side_sessions`) and how many
sessions with a parent begin `beside` their turn, are waited for by a later turn than
the next (`joined_later`) or by none (`detached`). The same input and flags give the
same bytes; `trace-stat` prints what the trace holds.

### `trace-stat`

```bash
./target/debug/atomesh-mocker trace-stat cc-traces.jsonl.gz --block-tokens 64
```

```
sessions=9843 subagents=9450 turns=98827 subagent_turns=69918 (70.7%)
prompt_tokens=21635381376 p50=142016 p90=549504 max=989824 subagent_prompt_tokens=14214585536 (65.7%)
output_tokens=106474539 unbounded_cache_reuse=98.31% reused_tokens=21269380800 block_tokens=64
```

The numbers are read from the trace alone, by playing it without a router: the sessions
without a parent one after the other, each to its end with the sessions it spawns. `p50`
and `p90` are the prompt lengths that half and nine in ten of the turns do not exceed.
`unbounded_cache_reuse` is the share of the prompt tokens a cache that drops nothing
would reuse: of each prompt the whole blocks at its start that an earlier turn left, as
its prompt or as its answer, without the block that holds the prompt's last token. A
replay that sends the turns in this order reuses no more; the answers count as they do
for `/generate`, where the next prompt goes on with the worker's own answer.

What an earlier turn is: where every turn of a session without a parent and of the
sessions it spawns has an `at_ms`, they count in the order of those times, no turn
before what it follows. The requests of a recording so count as they were made, however
an import groups them into sessions. Where a turn has no `at_ms`, a spawned session
counts to its end before the turn that spawned it is followed by the next.

### `replay`

```bash
./target/debug/atomesh-mocker replay --url http://127.0.0.1:30000 \
  --trace agentic.jsonl.gz --lanes 16 --speedup 10 --block-tokens 16 \
  --set scene=agentic --set policy=agentic --set model=virtual \
  --scrape router=http://127.0.0.1:30000/metrics \
  --scrape regular-0=http://127.0.0.1:30010/metrics \
  --out runs/run_agentic_agentic
```

Every turn is a `POST /generate` with the prompt as `input_ids` and
`sampling_params.max_new_tokens` of the turn's `output_tokens`. It carries
`x-request-id`, which is `<session>.<turn>`, and the session headers of the table above.
The answer's `output_ids` go into the session's next prompt, and `meta_info` gives the
row's token counts. A request asks for a stream unless `--no-stream` is given: only a
stream has a time to first token, the time to its first event.

The pace decides when a turn leaves, beside the turn it follows:

- Closed loop (`--lanes N`, the default): a lane takes the next session without a parent
  that has arrived, in the order of their `at_ms`, and plays it and the sessions it
  spawns to the end. A turn leaves its `think_ms` after what it follows has ended, and
  not before the turns it comes `after` have their answers, so its arrival depends on
  how fast the router and the workers answered. The sessions a session spawns run in
  its lane beside each other, and beside it where no turn of it waits for them: more
  requests than lanes can be in flight.
- Open loop (`--open`): every session without a parent starts at its `at_ms`, however
  many are in flight. A later turn that has an `at_ms` leaves then, or as soon after as
  the turn it follows has ended; one without leaves its `think_ms` after that.

`--speedup` divides the trace's think times and offsets. It does not change what the
workers take over a request: with a speed-up alone the workers see the sessions of the
trace so many times as fast, which is another workload, that of clients who think that
much faster in front of engines that are no faster. Queues are longer, more requests
are in flight, and a prompt comes back before the events of the turn before it have
reached the router more often than in the trace's own time. A scenario can divide the
workers' times as well (`driver.scale_service`): the run is then the trace's workload
in less time, as far as the time the router and the driver take themselves is small
against a request.

**Repeating the trace** (`--repeat`, with `--duration-secs`). A benchmark of a
deployment keeps its concurrency for as long as it runs. With `--repeat` a lane that
finds every session taken plays the first one again, and so on, until the duration
ends; with more lanes than sessions the lanes beyond the last session start that way.
A play of a session after its first is of new sessions. Their names end in `~<play>`
(`s00003~2`, and its sub-agent `s00003-a0~2`), so the router sees sessions it has not
seen. And every run of their prompts that the trace does not mark as shared is drawn
with the play's salt, the run's seed XOR the XXH3-64 of `<session>~<play>`, the session
being the one without a parent. A later play so finds in the workers' caches what all
plays share and nothing of the plays before it. AgentX gets the same with a marker of
the play at the start of a session's first user message. A session whose next turn
would leave after the duration keeps its lane to the end: the lane takes no other, so
a run does not end in a burst of first turns.

**Starting within the sessions** (`--start LEAST MOST`). A run in which every session
starts at its first turn measures empty caches and short prompts first. With a start,
each lane's first session begins at a point drawn uniformly between the two shares of
the session (AgentX: 0.25 and 0.75): of its span in time where each of its turns has an
`at_ms`, else of its turns by number. The turn before the point is sent first, with the
prompt it has in the trace and for one token. This warm-up request leaves the prompt in
a worker's cache as the session would have left it; the answers of the turns that were
not sent are the client's own, as for a chat. When every lane has the answer to its
warm-up request the sessions go on with their next turns, each after the share of its
think time that was left at the point. The turns before the warm-up request are not
sent, nor are the sessions that the turns up to it spawn. `--duration-secs` counts from
the answers to the warm-up requests, and the run block's `warmup_s` is raised by the
time to them, so that the readers of the run leave the warm-up requests out. `--seed`
changes what is drawn. A session a lane takes later starts at its first turn.

With `--chat <model>` a turn is a `POST /v1/chat/completions` instead, which the router
renders and tokenizes itself, as for the clients of a deployment. Each token id is sent
as a word, `w<id>`; the session's context is the conversation, what the client said as
`user` messages and the answers as `assistant` messages; `max_tokens` is the turn's
`output_tokens`, and a stream is asked to include its usage, which gives the row's token
counts. The workers and the router need a tokenizer in which every such word is one
token: `scenario` writes one (`chat::write_tokenizer`: a WordLevel vocabulary of the
trace's ids, and a template that puts each message's role before its words), and the
workers are started with it as `--tokenizer-path`. A worker answers a chat with its
fixture's text, not with token ids, so the session's next prompt goes on with an answer
the client makes up, a run of the turn's `output_tokens` ids seeded by the request's id:
a unit reuses the prompt of the turn before, and computes the answer as part of the next
prompt. A chat's `prompt_tokens` are the rendered prompt's: the words, a role for each
message, `<s>` and the `assistant` that asks for the answer. `bench/chains.jsonl.gz` is
not written for chats: the driver does not know the tokens the router renders.

A turn that is not answered with status 200 and an answer ends its session: its later
turns are not sent, nor are the sessions they would spawn; those it has spawned go on.
The command then exits with an error that names the first such request.

| Flag | Default | |
|------|---------|---|
| `--url` | | The router's base URL |
| `--trace` | | The trace to play |
| `--out` | | The run directory to leave; one that holds a run already is refused |
| `--lanes` | 16 | Lanes of the closed loop |
| `--open` | off | Play an open loop |
| `--speedup` | 1 | Divides the trace's think times and start offsets |
| `--no-stream` | off | Ask for plain responses; their rows have no `ttft_ms` |
| `--duration-secs` | none | No turn leaves later than this after the start; the turns in flight are finished |
| `--repeat` | off | When every session is taken, play the first again, as a new one, until the duration ends; needs `--duration-secs` |
| `--start LEAST MOST` | none | Start each lane's first session within it, between these two shares of it, after a warm-up request |
| `--seed` | 0 | The seed of what the replay draws: where the lanes start |
| `--timeout-secs` | 600 | How long a request may take |
| `--block-tokens` | none | Tokens per KV block of the workers; with it the run has `bench/chains.jsonl.gz` |
| `--no-chains` | off | Do not write `bench/chains.jsonl.gz`, whatever `--block-tokens` says |
| `--chat MODEL` | none | Send the turns as chats of this model, the workers' fixture's; not with `--block-tokens` |
| `--scrape NAME=URL` | none | A `/metrics` endpoint to scrape over the run, into `metrics/NAME.prom.gz`; may be given more than once |
| `--scrape-interval-ms` | 2000 | Milliseconds from one scrape to the next |
| `--set KEY=VALUE` | | A key of config.md's run block. `scene`, `policy` and `model` are needed; `backend` is `mocker` and `warmup_s` 0 unless set |

### Run directory

`replay` and `scenario` leave a directory that a tool can read without the processes
that made it:

```
run_<scene>_<policy>/
  config.md                 what ran, and a fenced `run` block of `key: value` lines
  bench/requests.jsonl      one row per request, as the client saw it
  bench/chains.jsonl.gz     each request's chain of KV block hashes (run block: chains: on)
  bench/trace.jsonl.gz      the trace that was played, whose header has what generated it
  bench/command.txt         the command; of a scenario also the workers' and the router's
  metrics/<name>.prom.gz    the scrapes of one /metrics endpoint each
  router/route.log.gz       the router's log (scenario)
  router/kv_event_sources.json  how the router followed each unit's KV events (scenario)
  logs/                     the workers' output and fixture (scenario)
```

`router/kv_event_sources.json` is the router's `/kv_events/sources` when the last
request has been answered, for a router that follows the units' KV events: for each
unit whether the router's view of it is still `exact`, and how often the router lost
batches it could not get again (`failed_replays`) and started its view of the unit anew
(`resets`). A run with a view that is `partial` is one whose router placed requests on
less than the units published.

A row of `bench/requests.jsonl`:

| Key | |
|-----|---|
| `request_id` | The id sent as `x-request-id`: `<session>.<turn>` |
| `session`, `turn` | As in the trace; the sessions of a later play of a session are `<session>~<play>`. The first row of a session that started within it is its warm-up request, for one token |
| `parent_session` | For a sub-agent's requests |
| `t_start_ms` | Unix milliseconds when the request was sent |
| `ttft_ms` | Milliseconds to the first event of a stream; absent for a plain response and for a request that failed before it |
| `e2e_ms` | Milliseconds to the end of the response; absent for a request that failed |
| `prompt_tokens`, `cached_tokens`, `output_tokens` | From the answer's `meta_info`; `cached_tokens` are the prompt tokens the worker reused |
| `status` | The HTTP status; 0 when the request was not sent, when its response broke off, and when a response of status 200 ended without an answer (a stream that ends with an error, a chat without usage). Only an answered request has 200 |

`bench/chains.jsonl.gz` has a first row `{"hash": {"scheme": "engine", "block": N}}` and a
row `{"request_id", "blocks": {"after", "keep", "append"}}` per request: the hashes the
router's KV index gives the full blocks of the prompt, as the first `keep` hashes of the
chain of request `after` followed by `append`. The driver writes it when it knows the
block size and the tokens it sends (`/generate`, not chats), unless it is told not to
(`replay --no-chains`, `driver.chains` of a scenario): the file grows by the prompts'
blocks, tens of megabytes for a run of long prompts, and a run whose router writes
decision records has the chains in them. The run block says `chains: on` or
`chains: off`, and the check of a run directory holds it to that: with `on` the file
has the chain of every request of `bench/requests.jsonl`, with `off` it is not there.

A file of `metrics/` holds a line `# scrape_ts_ms <unix ms>` before each scrape, then the
text of the endpoint's `/metrics` as it came. The first scrape is from before the first
request and the last from after the last, and `bench_start_utc` and `bench_end_utc` of
the run block lie outside them, so the counters' increase over the bench counts every
request. A target that does not answer leaves its stamp alone. Each scrape is a gzip
member of its own: a run that is cut off keeps what it scraped.

The run block has `scene`, `policy`, `backend`, `model`, `warmup_s`, `chains`,
`bench_start_utc` and `bench_end_utc`, and from a scenario also `units` (as the router
names them, `url` or `url@rank`), `kv_capacity_blocks`, `block_tokens`, `speedup`, and
where they apply `scale_service`, `max_num_seqs`, `share_groups` and
`lower_tier_blocks`.

### `scenario`

```bash
./target/debug/atomesh-mocker scenario scenarios/agentic.json --out runs
./target/debug/atomesh-mocker scenario scenarios/agentic.json --out runs --policy agentic
```

A scenario file names virtual workers, the router's flags for each policy to run, a
workload and how to play it:

```json
{
  "scene": "agentic",
  "workers": {
    "count": 2,
    "dp_size": 2,
    "kv_capacity_blocks": 8192,
    "service_calibration": "../fixtures/service_calibration.json"
  },
  "router": {
    "args": ["--disable-retries"],
    "policies": [
      {"name": "agentic", "args": ["--policy", "agentic", "--kv-events"]},
      {"name": "round_robin", "args": ["--policy", "round_robin"]}
    ]
  },
  "workload": {"preset": "agentic", "set": {"seed": 1}},
  "driver": {"lanes": 16, "speedup": 10}
}
```

For each policy, or for those given with `--policy`, the command:

1. starts `atomesh-mocker virtual-workers` in cache mode and `atomesh launch` over them,
   on free local ports, each a process of its own;
2. waits until the router has every unit healthy and, when its flags have `--kv-events`,
   until it follows every unit's KV events. A unit publishes with its first change, so
   each unit is sent one block of its own before the trace, and the router's view of
   every unit is exact when the first request leaves (not with a `kv_event_drop_rate`);
3. plays the trace as `replay` does, scraping the router and every worker
   (`router`, `regular-<n>`, or `prefill-<n>` and `decode-<n>` of P/D pairs);
4. stops the router and the workers, leaves `<out>/run_<scene>_<policy>`, and prints
   what the run did: `run=<dir> sent=686 failed=0 unsent=0 prompt_tokens=7816806
   cached_tokens=7006704 reused=89.6% plays=64`, the tokens as the workers reported
   them and the sessions without a parent that were begun.

The trace is generated, or read, once, and every policy plays the same one; the command
prints its SHA-256 first. It fails, with the reason, when a process ends before the run
does, when a request is not answered, when the run directory lacks something its readers
rely on, and when the run directory is there already. The directory of a failed run is
left for a look, without `config.md` if the run did not get to its end. A run that is
given up, because a process ended or the command was interrupted, sends no request more
and writes no row more while its processes are stopped.

The router's binary is `--atomesh`, else `$ATOMESH_BIN`, else the `atomesh` beside
`atomesh-mocker`. Paths in a scenario file are relative to the file.

| Key | Default | |
|-----|---------|---|
| `scene` | | The scene's name: a run is `run_<scene>_<policy>` |
| `workers.count` | 2 | Virtual workers |
| `workers.dp_size` | 1 | DP ranks of each worker, the units the router places requests on; above 1 the router is started with `--dp-aware` |
| `workers.decode` | 0 | Decode workers. With them the run is of P/D pairs (see "P/D pairs"): `count` are the prefill workers, started as `--pd-role prefill` in a process of their own, the decode workers as `--pd-role decode` in another, and the router with `--pd-disaggregation`, `--prefill <url> <port>` for each prefill worker and `--decode <url>` for each decode worker |
| `workers.backend` | `sglang` | The engine the workers stand for; `vllm` or `atom` with decode workers, and only then |
| `workers.fixture` | built in | The fixture whose `model` the workers serve at the endpoint of the run's requests; without it `fixtures/http_regular_generate.json`, for chats `http_regular_chat.json`, for P/D pairs `http_pd_chat.json` |
| `workers.block_tokens`, `.kv_capacity_blocks`, `.lower_capacity_blocks`, `.shared_group` | 16, 0, 0, false | As the flags of cache mode |
| `workers.kv_events`, `.kv_event_delay_ms`, `.kv_event_drop_rate`, `.kv_event_seed` | true, 0, 0, 0 | As the flags of KV events |
| `workers.service_calibration`, `.max_num_seqs`, `.max_num_batched_tokens`, `.parallelism` | none, 8, 2048, `virtual` | As the flags of the service-time model; without a table a request takes no time |
| `workers.args` | [] | Further flags of `virtual-workers` |
| `router.args` | [] | Flags of `atomesh launch` for every policy; `{run_dir}` in a flag is the run directory of the policy the router is started for |
| `router.policies` | | The runs: for each a `name` and the `args` that make the policy (`{run_dir}` as above) |
| `workload` | | `{"preset": name, "set": {parameter: value}}` for a generated trace, or `{"trace": file}` |
| `driver.lanes` | 16 | Lanes of the closed loop; 0 plays an open loop |
| `driver.speedup` | 1 | Divides the trace's think times and offsets |
| `driver.scale_service` | false | With a speed-up, divide the workers' times by it too: the workers are started with a copy of the calibration table whose times are divided (`logs/service_calibration.json` of the run), and with the delay of the KV events divided, to the millisecond. Latencies of such a run are the trace's divided by the speed-up; the run block says `scale_service: true` |
| `driver.stream` | true | Whether the requests ask for a stream |
| `driver.chat` | false | Send the turns as chats, as `replay --chat`; P/D pairs are sent chats either way. The run's directory has the tokenizer in `logs/tokenizer/` |
| `driver.chains` | true | Keep each request's chain of block hashes in `bench/chains.jsonl.gz`; `false` for a run that does not need them, as one whose router writes decision records. A chat has none either way |
| `driver.duration_s` | 0 | Seconds after which no further turn is sent; 0 plays the whole trace |
| `driver.repeat` | false | Play the sessions again when all are taken, as `replay --repeat`; needs `duration_s` |
| `driver.start` | none | `[least, most]`: start each lane's first session within it, as `replay --start` |
| `driver.seed` | 0 | The seed of what the replay draws |
| `driver.warmup_s` | 0 | Seconds from the bench's start that the run's readers leave out; with `start`, from the answers to the warm-up requests |
| `driver.scrape_interval_ms` | 2000 | Milliseconds from one scrape to the next |
| `driver.timeout_s` | 600 | Seconds a request may take |

The router is started with `--route-log-sample-rate 1.0`, and with `RUST_LOG` unset its
log is filtered to the routing decisions and to warnings
(`mesh=warn,mesh::route=info,mesh::middleware=info`), so `router/route.log.gz` has a
`Selected worker` line for every request, in the span that names its `request_id`. A flag
the scenario gives takes the place of the run's own. A router that writes files of its own
for a run is pointed at the run directory with `{run_dir}`: `"--log-dir",
"{run_dir}/router"` puts the router's log files into the run's `router/`.

`router.args` are the flags of the deployment the run stands for. The files in
`scenarios/` (agentic, burst, hot, churn, no-reuse, lossy-events, pd-agentic) have the queues of the
P/D recipes (`--queue-size 16384`, `--prepare-queue-capacity 16384` and its timeouts).
With the router's defaults, 100 requests waiting for admission and 10 per preparation
thread, a burst of new sessions is answered `429 admission_full` or `503
prepare_queue_full` in part, and the run fails.

P/D pairs of the ATOM kind can have DP ranks (`workers.dp_size`), as ATOM engines do.
Those of the vLLM kind are units with a URL of their own each: with DP ranks the router
does not start, because it reads the host of a prefill server's bootstrap address from
the unit's name, `url@rank` (`src/routers/http_pd_router.rs`, `fetch_vllm_prefill_info`).

A run of P/D pairs names its policies with `--prefill-policy` and `--decode-policy`
(`scenarios/pd-agentic.json`: 8 prefill and 8 decode workers of the vLLM kind, each a
unit with a URL of its own). Its run block's `units` are the prefill workers, which
compute the prompts. With `backend` `vllm` the client is told the decode server's reuse,
all of the prompt but one token, so `cached_tokens` of `bench/requests.jsonl` and the
`reused` the command prints say nothing of the placement: what the prefill units held is
`atom:prefix_cache_cached_tokens_total` of `metrics/prefill-<n>.prom.gz`.

The same trace, workers and flags do not give the same run twice: when a turn leaves
depends on the times the processes took, and the router breaks ties between units at
random.

### Tests

`cargo test` runs the driver against servers in the test process. The scenario tests
start the real binaries, and so need the router's, which a build of the mocker does not
make:

```bash
cargo build --bin atomesh                                              # from atom/mesh
cargo test --manifest-path mocker/Cargo.toml --test scenario -- --ignored
```

They look for `atomesh` beside `atomesh-mocker` in the target directory, or at
`$ATOMESH_BIN`.

## Calibration from a recorded run

`atomesh-mocker calibrate` fits the calibration tables of a P/D pair, or the table of
regular workers ([service time](#service-time)), from the run directory of a recorded
run, and replays the run through them to say how far the tables are from it.

```bash
./target/release/atomesh-mocker calibrate <run directory> --out <directory>
```

What it reads of the run directory, each file plain or gzipped:

| File | | Needed |
|------|---|--------|
| `config.md` | The `run` block: `backend` (`vllm`, `atom` or `mocker`), `model`, `bench_start_utc` and `bench_end_utc` (UTC as `2026-12-03T03:34:24.558Z`, or unix seconds; a time of another form is refused), `warmup_s`, `block_tokens`; the engines' limits in the table below; for the replay the caches of each unit that computes the prompt: `kv_capacity_blocks`, its device tier, a number or `unbounded`, without a bound where absent, and `lower_tier_blocks`, the tier below it, a number or `unbounded`, none where absent. The replay gives every unit a lower tier of its own: one that units share, which a scenario writes as `<n> shared`, is refused | always; the limits here or as flags |
| `metrics/<target>.prom` | The scrapes of one engine's `/metrics`, each after a line `# scrape_ts_ms <unix ms>`. The target's name begins with its role: `prefill`, `decode` or `regular`; other files are not read | always |
| `bench/requests.jsonl` | The client's rows: `request_id`, `session`, `parent_session`, `t_start_ms`, `ttft_ms`, `e2e_ms`, `prompt_tokens`, `output_tokens`, `status` | always |
| `bench/chains.jsonl` | Each request's chain of block hashes, as `replay` or `doctor chains` writes it (the blocks a request adds as `append`, or as `"range": [first, count]`) | for the replay, unless the decision records carry the chains |
| `router/decisions-*.ndjson` | The router's decision records (`atom/mesh/docs/decision_record.md`) | no: without them the replay places requests by a rule of its own |
| `engine/steplog-<unit>.jsonl` | The steps a prefill unit ran, see below | no: without them the step is fitted from the series |

`replay` and `scenario` write `config.md`, `metrics/` and `bench/` of a [run
directory](#run-directory) in this form, and a router started with
`--decision-record-dir` writes the records. Nothing in this repository writes the
engines' limits into a run block or an engine's step log: a run of real engines has to
be laid out as such a directory by whoever recorded it, the limits given in the run
block or as flags, and the step logs taken from the engines if the step is to be theirs.

It writes `calibration_prefill.json` for the prefill units and
`calibration_decode.json` for the decode units, and beside them `calibration.md`: what
every number was taken from, what was assumed, and the residual. A run whose scrape
targets have the role `regular` and none `prefill` or `decode` is a run of regular
workers: its units serve a request whole, and the tool writes one table,
`calibration_regular.json`. The tables are written with their notes, when the replay
is done: a run that cannot be replayed leaves none (`--no-residual` writes them without
the replay). A table's fingerprint names the run's `model` and `block_tokens`, the
engine a virtual worker that serves with it is started as (`--backend`: the run's
`vllm` or `atom`; of a run of virtual workers, `mocker`, `vllm` where its legs were
sent at once and `atom` where they were relayed; none for regular workers, whose table
is for any), and the engines' parallelism and scheduler limits. Those the run
block says in the keys below; a flag of the same name says one the run block lacks, and
wins over it. The tool asks for what neither gives. The units of a run of regular
workers take the prefill units' keys and flags, and the decode units' are not asked
for.

| Run block key | Flag | |
|---------------|------|---|
| `prefill_parallelism`, `decode_parallelism` | `--prefill-parallelism`, `--decode-parallelism` | How the units spread the model over devices, as `dep2x4r` |
| `prefill_max_num_seqs`, `decode_max_num_seqs`, else `max_num_seqs` | `--prefill-max-num-seqs`, `--decode-max-num-seqs` | Requests a unit runs at once |
| `prefill_max_num_batched_tokens`, `decode_max_num_batched_tokens` | `--prefill-max-num-batched-tokens`, `--decode-max-num-batched-tokens` | Prompt tokens a unit computes in one step at most |
| `prefill_long_prefill_token_threshold` | `--prefill-long-prefill-token-threshold` | Tokens of a step one prompt gets at most in a prefill unit; 0 or absent for no bound |
| `step_groups` | `--step-groups` | The prefill units that step together, as `prefill-0+prefill-1 prefill-2+prefill-3`: a unit by the name the residual gives it, or by its scrape target where the target is one unit |

The prefill step comes from the engines' step logs where the run has them, and is
fitted from their series where it has none. A step log is `engine/steplog-<unit>.jsonl`, plain or gzipped, one for every
prefill unit, `<unit>` being the unit's name with its `/` written `@`, or its scrape
target where the target is one unit. Its first line describes it (`{"steplog": 1,
...}`); every other line is a step that carried tokens:

```json
{"t_sched_ms": 1796268864815.8, "t_out_ms": 1796268865117.6, "tokens": 16384, "running": 3}
```

`t_sched_ms` and `t_out_ms` are the unix ms at which the engine scheduled the step and
at which it took the step's output, `tokens` the prompt tokens of its batch, `running`
the requests the engine ran when it scheduled the step (optional): those the step
computes and those of the step that ran then, not the ones that wait in its queue. A
virtual worker counts the same requests for `per_request_ms`: of a unit with a backlog,
the requests that wait for their first step hold its slots and do not lengthen its
steps. The steps are in the order of their times. A
run with a log of some of its prefill units and not of the others is refused. Files
of `engine/` that are named `steplog-*` and are of no prefill unit are not read: the
notes and the terminal name them and the names that were looked for, and the step is
then fitted from the series. A step runs from the later of its scheduling and the
output of the unit's step before it. From the logs the tables get a step's time by
the size of its batch, the median of the steps of sixteen bins of batch sizes, and
`per_request_ms`, the line through the requests a unit ran and its step's time within
the bins. A step that ended together with a larger batch of a unit of its step group
lasted as long as that batch, and is left out. A bin gives a point when it has twenty
steps. Logs with fewer than two such bins are refused, and so are logs whose points
end below half of the tokens a step may carry: a table holds a step flat past its last
point, and would time a full step as a small one. Refused too are points that are no
step of the run: a point of no time, a cost of a running request that is most of a
step, and points that explain less than half of the variance of the steps' own times.
The last is what a run gives that is too short or too lightly loaded: its steps last
for something else than their batches, and the message says how many steps last more than twice what the points give them.

Without step logs the tool fits what the engines' series carry, and nothing else:

| Entry | Taken from |
|-------|------------|
| `prefill_step_ms` | The prefill units' histogram of a request's prefill time and their counters of prompt tokens looked up and found, in bins of `--bin-secs`: with a step of `c0 + c1 * tokens` that carries the tokens a unit missed since the step before, a request's prefill time `t` and the tokens missed a second `R` lie on the line `1 / t = 1 / c0 - (c1 / c0) * R`. Of an engine that schedules ahead `t` is two steps, and `c0` half of that |
| `schedules_ahead` | The backend: true for vLLM |
| `read_prompt_ms` | What is left of the client's mean time to first token: the time before an engine sees the prompt, with the answer's way back. Where the run has decision records, without the time the router took to send a request on, which the records have request by request |
| `handoff_ms` | vLLM, whose decode engine gets its leg with the prefill engine's and counts the wait for the blocks as its queue: the decode units' queue time less the prefill units' queue and prefill time. ATOM, whose decode leg is sent when the prefill engine has answered: the decode units' queue time. A run of virtual workers (`backend: mocker`) does not say which of the two its pairs were: `--legs at-once` or `--legs relayed` tells it. Regular workers: 0 |
| `decode_first_step_ms` | The decode units' time from scheduling a request to its first token. 0 where they time it for fewer than half of their requests, as virtual workers do, and for regular workers: it is then part of `read_prompt_ms` |
| `decode_step_ms` | The time the client's answers took after their first tokens over the tokens they had after the first, under the run's own load. Not the mean of the requests' rates, which on the three recorded runs is 5% higher: a short answer's few tokens carry what an answer costs once |
| `per_request_ms`, `restore_ms_per_token`, `handoff_ms_per_token` | 0: the series do not tell them |

The tool makes no table of too little: it refuses, by name, a run with bins at fewer
than eight times of it to fit the step from, a line through the bins that does not fall
or explains less than a tenth of their variance (a request's prefill time then does not
grow with the tokens missed, and the series give no step: it takes step logs, or
`--prefill-step-ms`), a hand-off or a time before the engines that comes out negative,
and a run without an answered request that has `ttft_ms`, `e2e_ms` and more than one
of `output_tokens`, from which no decode step can be read. The notes say how many
answers and tokens the decode step rests on, and how many of the client's rows were
left out: those of another status than 200, and those without `t_start_ms` or
`prompt_tokens`.

The series read are, of a vLLM engine, `vllm:request_queue_time_seconds`,
`vllm:request_prefill_time_seconds`, `vllm:prefix_cache_queries_total`,
`vllm:prefix_cache_hits_total`, `vllm:external_prefix_cache_hits_total` and
`vllm:num_requests_waiting`; of an ATOM engine or a virtual worker,
`atom:request_queue_time_seconds`, `atom:prefill_request_gpu_forward_seconds`, the
`atom:prefix_cache_*_tokens_total` counters and `atom:scheduler_requests` of the state
`waiting`. An ATOM engine exports a request's prefill time only when it is started with
`ATOM_ENABLE_METRICS_DEVICE_TIMER=1`; a run without it is refused, with that advice. A
unit is a scrape target, or each `engine`, `dp_rank` or `rank` of one, in the order of
their names with the numbers in them read as numbers; of a series an engine keeps per
worker (`tp_rank`, `pp_rank`) the first worker's is read, and a counter a server keeps
for all its ranks together is given to them in even parts. A series that a target's
first scrape already has counts from that scrape where the window begins before it:
what a server counted before, as the probes of its start, is not the window's.

The residual is the run's own requests replayed through the tables on the workers'
cache and service-time models, on a clock that does not wait. A request is sent when
the run sent it, or later where the replay is slower than the run was: as the run's
client did, not before the answer it had last of its session tree is whole, and then
after the client's pause. That is what a client does that keeps its think time, and
the clients of the recorded runs do: of a turn that a run played several times, the
pause after the answer before it is the same to 5 ms nine times in ten, while the time
from the turn before to it differs by seconds.

A replay that answers later than the run so sends later, turn after turn of a session,
and offers its engines less than the run offered: its queues are then those of a
lighter load, and flatter it. The notes say how far the replay ran behind: the requests
it sent later than the run and by how much, for all, for those the run sent in the
first and in the last tenth of the window and for each unit that computes the prompt,
and the requests and prompt tokens a second it sent in the window beside the run's. A
lag that is as long at the window's start as at its end was brought into it; one that
grows is run up in it. Read the residual with them.

Where the run has decision records, each leg of a request goes to the unit its rows
name as `dispatched`: the row of the request's id and the leg's pool (`prefill`,
`decode`, or `regular`), the last attempt's of a request that was tried again. The
records name a unit by its worker's URL and DP rank, the scrapes by their target. The
run block's `unit_targets` says which target a unit of the records is, as
`<unit>=<target>` pairs; without it the two are matched in the order of their names,
unit by unit where they are as many, and a unit of the records with a scrape target
where those are as many. A unit of the records that is a target of several units, as a
server whose DP ranks its router does not tell apart, has its legs given to them one
by one, so that each serves the share of the requests it served in the run. The notes
say how each pool was matched, and set, unit by unit, the requests the records
dispatch to it beside those its engine counted, to check the match by, and say so
where the two are more than a fifth apart on a unit. Records that name another number
of units of a pool than the scrapes have units or targets place nothing. A request without rows, and every request of a run without records, is
placed by the rule: a session's prefill legs on one unit,
its parent's if it has one, and the decode legs one by one, so that every unit serves
the share of the requests it served in the run. The notes say which placement was
used, and for how many requests.

The records also say when the router sent a request on: the `ts_ms` of its row of the
pool that computes the prompt. A replayed request reaches its engine that much after
it is sent, less the least such time of the run's requests, so that a difference
between the router's clock and the client's is no part of it; a request without a row
takes the mean. Where a router holds requests back, as when a burst of long prompts
waits for its tokenizer, the engines see them later and in another order than the
client sent them, and a replay that passes them on at once answers them in another
order than the run did.

`calibration.md` then sets, unit by unit, the replay's queue and prefill times against
the engines' histograms (mean, P50, P90, P99, both read from the same buckets), the
replay's time to first token against the client's, the tokens a request misses, and
how uneven the units' queues are. The chains are those of `bench/chains.jsonl` or,
where a run has none, those its decision records carry; `--no-residual` writes the
tables without the replay. `--replay-prefill-table` and `--replay-decode-table` replay
the run through tables given in place of the fitted ones, as the tables the virtual
workers of a run were served with: the residual is then of the replay alone, without
the fit. A table of another serving configuration than the run's is refused.

The replay takes time and memory with the run. It prints a line to the terminal for
every tenth of the requests (how far into the run it is, the requests sent on and
answered, the seconds so far), and ends with an error, not a table, when a request's
task fails or when no request is answered within 24 hours of its own clock, which is
what a replay that waits for nothing any more comes to. Of the three older recorded runs
below (127,148 to 204,725 answered requests each, 4 and 8 prefill units with a device
tier of 724,034 blocks and a lower tier of 1,609,718 blocks each, decode units without
a bound), a replay took 5 to 10 minutes on one core in a release build and 8.0 to 10.7
GB of resident memory at its peak: the memory is not bounded by anything but the run,
and was not broken down.

Read the residual before using a table: it says, quantity by quantity, how far the
replay of the run is from the run. The step read from step logs is the engines' own.
The step fitted from the series rests on the assumption that the units are busy, a
request's prefill being one of a unit's steps, or two of an engine that schedules
ahead: the notes say how busy the units of the run were and what share of a step a
request misses, and where units mostly wait for requests, or requests miss more than
half a step, that the fitted step is not the engines'. Such a step already holds a
unit's wait for the units it steps with: with a step fitted from the series the
replay leaves the run's step groups out, and says so. `--prefill-step-ms
1:45,16384:317` puts a step known otherwise into the tables.

How near a replay comes was measured on five recorded vLLM P/D runs of
DeepSeek-V4.1-Flash. Three, of 768, 1,024 and 1,280 concurrent sessions, have 4, 8 and
8 prefill ranks in pairs that step together, 8,192 tokens of a step for a prompt at
most, and 118,680, 160,104 and 190,598 requests in a window of an hour; they have no
decision records, and their requests were placed by the rule. Two, A and B, are of 768
sessions on 4 prefill ranks in two pairs and one decode server of 8 ranks, with 30,683
and 30,705 requests in windows of about 930 s in which the prefill ranks of A were
busy 97% of the time; A has decision records, which placed every leg, and B has none. The step was
read from the engines' step logs and the pairs were step groups in all five. Replayed
over measured:

| | 768 | 1,024 | 1,280 | A, by its records | B, by the rule |
|---|---|---|---|---|---|
| Mean time to first token, replayed / measured, s | 2.680 / 2.561 | 1.193 / 1.204 | 1.617 / 1.575 | 4.068 / 4.124 | 4.822 / 4.043 |
| Mean prefill queue, replayed / measured, s | 1.560 / 1.425 | 0.309 / 0.279 | 0.591 / 0.511 | 1.874 / 1.950 | 2.747 / 1.919 |
| Tokens a request misses, replayed / measured | 4,706 / 4,720 | 4,665 / 4,628 | 4,685 / 4,684 | 4,629 / 4,668 | 4,601 / 4,598 |
| Tokens a request misses in its prefill unit | 1.00 | 1.01 | 1.00 | 0.99 | 1.00 |
| A request's prefill time: mean | 0.97 | 0.90 | 0.92 | 1.01 | 0.97 |
| P50 | 0.99 | 0.76 | 0.90 | 1.13 | 1.08 |
| P90 | 0.97 | 0.98 | 0.97 | 1.00 | 0.98 |
| P99 | 1.12 | 1.10 | 1.03 | 1.02 | 1.02 |
| Prefill queue: mean | 1.09 | 1.11 | 1.16 | 0.96 | 1.43 |
| P50 | 0.91 | 0.96 | 0.94 | 0.93 | 0.90 |
| P90 | 1.10 | 0.93 | 1.27 | 0.99 | 1.54 |
| P99 | 1.05 | 1.02 | 1.08 | 1.01 | 2.33 |
| Time to first token: mean | 1.05 | 0.99 | 1.03 | 0.99 | 1.19 |
| P50 | 0.93 | 0.92 | 0.95 | 0.98 | 0.97 |
| P90 | 1.10 | 0.96 | 1.10 | 1.00 | 1.25 |
| P99 | 1.05 | 0.93 | 1.06 | 1.02 | 1.96 |
| Unevenness of the prefill ranks' queues, P90 | 1.02 | 0.86 | 0.96 | 0.95 | 1.33 |

With the run's decision records (A) every figure is within 7% of the run but the
median prefill time, 13% long, and the replay's prefill ranks do what the engines' step logs say theirs
did: 1.42 to 1.59 steps a second against 1.40 to 1.55, 24,700 to 28,200 tokens a step
against 25,300 to 29,500, 12.2 to 15.0 requests running against 12.2 to 15.2. Without
records the tokens a request misses and the medians agree as well, and what does not is
the queue and what follows from it: the rule shares the requests out by their number,
not by their tokens, and a rank near its limit queues for every token more. On B the
rule gave the four ranks 33,900 to 44,000 missed tokens a second where the run's
router had given them 38,000 to 38,800, and the rank with the most has a mean queue of
5.3 s for the run's 1.8 s. On the three older runs the mean queue is 9 to 16% too long
and its P90 up to 27%, the mean time to first token within 5%, its P90 within 10%. A
quantile of a queue or prefill time is read from the engines' histogram buckets on
both sides, so a median below the first bound of vLLM's buckets, 0.3 s, says little:
that is where the queue's medians of the three older runs lie.

These times count from when the replay sent a request, and a replay sends later than
its run wherever it answers later: 84 to 90% of the requests of the three older runs,
by 57 to 99 s a request over all (P90 201 to 344 s), and 86% of A's, by 14 s (P90
36 s). The requests sent within the window were 101% of the run's on these four, and
99% on B. A table is good for what a policy does to the tokens missed, to medians and,
where the replay has the run's placement, to the queue; a replay placed by the rule is
not good for conclusions on the queue of a run near its limit.

Placement by the decision records has been checked only on runs of the virtual workers
themselves, each replayed through the table its workers were served with. Tokens a
request misses, replayed over measured:

| Run | Requests | By the records | By the rule |
|---|---|---|---|
| Regular workers, 2 x 4 DP ranks, `agentic` | 16,354 | 1.01 | 0.71 |
| Regular workers, 2 x 2 DP ranks, `agentic` | 686 | 1.10 | 1.10 |
| The same, `dp_sticky` | 686 | 1.10 | 1.09 |
| The same, `round_robin` | 686 | 1.01 | 0.30 |
| P/D, 8 + 8 units, `agentic` | 686 | 0.99 | no chains but the records' |
| The same, `dp_sticky` | 686 | 0.99 | |
| The same, `round_robin` | 686 | 1.00 | |

The rule keeps a session on one unit: where the run's router did not, it misses 29 to
70% fewer tokens than the run, and the records put that right. The 10% too many on
two runs of regular workers were not traced; one known difference is that the chains
hold a prompt's blocks alone, so a replayed unit computes an answer's blocks again
with the session's next prompt, which the run's worker held.

`calibrate` is a subcommand and not a script because the residual has to run the
models the workers run, not a second copy of them.

| Flag | Default | |
|------|---------|---|
| `--out` | required | Where the tables and `calibration.md` are written |
| the engines' limits | the run block's | See the table above |
| `--prefill-step-ms` | none | The points of a prefill step, `tokens:ms,...`, in place of the step logs' or the series' |
| `--bin-secs` | 60 | Seconds of a bin of the step's fit from the series; fewer for a run of a few minutes |
| `--no-residual` | off | Write the tables without the residual |
| `--legs` | by the backend | How the router sent the two legs of a request: `at-once`, as to vLLM engines, or `relayed`, as to ATOM engines. Needed for a P/D run of virtual workers |
| `--replay-prefill-table`, `--replay-decode-table` | the fitted tables | Tables to replay the run through, in place of the fitted ones; the first is the table of the units of a run of regular workers |

## Commands

```bash
./target/debug/atomesh-mocker virtual-workers --help
./target/debug/atomesh-mocker benchmark-request --help
./target/debug/atomesh-mocker trace-gen --help
./target/debug/atomesh-mocker trace-import agentx --help
./target/debug/atomesh-mocker trace-stat --help
./target/debug/atomesh-mocker replay --help
./target/debug/atomesh-mocker scenario --help
./target/debug/atomesh-mocker calibrate --help
```
