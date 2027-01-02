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
| `cached_tokens` in the decode server's `usage`, which the client and the router read | the prompt but for its last token: a vLLM decode engine counts every token it did not compute | the prefill unit's reuse, from the hand-off |

So over vLLM the router's `mesh_route_cache_tokens_total{pool="prefill",kind="cached"}`
and the `actual` of `mesh_route_cache_estimate_tokens_total` are not the reuse of the
prefill pool, with virtual workers as with real ones: read that at the prefill servers'
`/cache_stats`, where `cached_tokens` is what a unit held of its prompts and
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

## Commands

```bash
./target/debug/atomesh-mocker virtual-workers --help
./target/debug/atomesh-mocker benchmark-request --help
```
