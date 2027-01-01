# Atomesh

High-performance model routing gateway for **PD (Prefill–Decode) disaggregated** LLM serving. It routes inference across heterogeneous worker fleets with cache-aware load balancing, a gRPC pipeline that keeps tokenization in Rust, and built-in reliability primitives.

Atomesh can also run in an **ATOM standalone** mode. In this mode, Python owns the ATOM engine (LLMEngine and its CoreManager), while Atomesh serves the OpenAI API itself: it renders the chat template, tokenizes, detokenizes, runs the reasoning and tool-call parsers and writes the SSE, and hands token ids to the engine through a PyO3 token bridge (`routers/atom_bridge`, see `docs/atomesh_rust_frontend.md`). This allows the same Atomesh serving layer to support both distributed worker routing and a single-process ATOM deployment path.

## Features

- **PD disaggregation**: Separate prefill and decode workers, independent routing policies, and optional bootstrap ports for KV transfer
- **Regular mode**: Single-pool routing as a performance baseline
- **Dual protocol**: HTTP and gRPC through a shared reliability layer
- **gRPC pipeline**: Rust-side tokenization, reasoning parsing, and tool-call execution for high throughput
- **Load balancing**: Random, round-robin, cache-aware (prefix tree), power-of-two, prefix-hash, and PD-decode least-load strategies, with DP-aware scheduling where applicable
- **Reliability**: Retries with exponential backoff, per-worker circuit breakers, rate limiting, and request queuing
- **Observability**: 40+ Prometheus metrics and structured logging
- **Multi-backend**: SGLang worker backend

### Supported Endpoints

| Endpoint | Description |
|----------|-------------|
| `POST /v1/chat/completions` | Chat completions with streaming and tool calls |
| `POST /v1/completions` | Text completions |
| `POST /generate` | SGLang generate API |
| `POST /v1/messages` | HTTP-backend Messages proxy, JSON and SSE |
| `POST /v1/responses` | HTTP-backend Responses proxy, JSON and SSE; existing background/query support |
| `POST /v1/tokenize` / `/v1/detokenize` | Tokenization with batch support |
| `POST /parse/reasoning` / `/parse/function_call` | Reasoning and tool-call parsing |
| `GET /health` / `/readiness` / `/liveness` | Health probes |
| `GET /engine_metrics` | Aggregated worker engine Prometheus metrics |
| `GET /metrics` | Mesh self metrics, the same registry as the Prometheus exporter |
| `GET /v1/models` | Model metadata |

Responses resource operations (GET, DELETE, cancel and input_items) probe regular
HTTP backends that support `/v1/responses`. A `mesh.apis` label restricts supported
APIs using comma-separated paths, such as `/v1/chat/completions,/v1/responses`;
omitting the label preserves the default of accepting all supported API routes.

A Responses request that refers to stored state (`previous_response_id`,
`conversation`, or an `item_reference` input item) must reach the backend that
holds that state. When all candidate workers share one backend address, it is
routed normally. When candidates span several addresses, every candidate must
carry the `mesh.responses_state=shared` label, which declares that those backends
read one shared state store; otherwise Mesh returns
`501 stateful_routing_unsupported`. Unhealthy candidates count too, so failover
cannot move a request to a different state store. Requests without these fields
need no label.

A configured worker API key replaces client credentials and is sent as
`authorization: Bearer <key>`; Messages requests also carry it as `x-api-key`.
Backends without a worker key receive the client's `authorization` and
`x-api-key` headers. Resource operations use the same credential rules as
inference.
Workers sharing one backend address must have matching credential configuration.
The first successful probe is returned immediately. If all probes fail, non-404
client errors take precedence over server errors and unreachable backends
(`502 backend_unreachable`), which outrank 404 because such a backend may own the
resource. 405 and 501 from backends without these routes rank last. Errors with
equal priority are selected by backend address order.

DP-aware forwarding writes the selected worker's rank to `data_parallel_rank` in
the request body for Chat Completions, Completions and Generate, overriding any
client value. With `--backend vllm` the rank goes in the `X-data-parallel-rank`
header instead, the only place native vLLM reads it, and the body is forwarded as
the client sent it; a client's own `X-data-parallel-rank` is never forwarded. Messages and Responses receive the rank only when the DP worker's
`mesh.apis` label explicitly lists `/v1/messages` or `/v1/responses`; without the
label they are forwarded unchanged, so the backend chooses the rank and DP
placement is only a load-balancing estimate. The backend must consume the field
to route to the selected rank. Verify support for each backend and API before
listing it; accepting an unknown JSON field does not establish rank-routing support.

## Installation

### Install the wheel

Releases of Atomesh are on the [ATOM releases page](https://github.com/ROCm/ATOM/releases),
under tags of their own, `atomesh-v<version>`. The wheel is the `atomesh`
executable alone, with no Python dependency: installing it into another
server's image (vLLM's, SGLang's) changes no other package there.

```bash
pip install atomesh==<version> --no-index \
  --find-links https://github.com/ROCm/ATOM/releases/expanded_assets/atomesh-v<version>
atomesh --version    # atomesh <version> (<commit>)
```

- One wheel, `atomesh-<version>-py3-none-manylinux_2_34_x86_64.whl`, for every
  Python 3: the executable links no libpython, so it runs beside any Python, or
  none. Linux x86_64, glibc 2.34 or later (Ubuntu 22.04's is 2.35).
- `--no-index` keeps pip to the release page. To pin the files as well, pass the
  hashes in the release's `SHA256SUMS` with `--require-hashes`.
- A build of a commit between releases is `<version>.dev<the commit's minute, UTC>`,
  published as a pre-release.
- The wheel is the router: every default feature but `python`, the token bridge
  of ATOM standalone (`USE_ATOMESH_ENTRYPOINTS=1`). That is `libmesh.so`'s to
  serve, which is built with ATOM (below), not shipped here; `atomesh launch`
  routes to ATOM, vLLM and SGLang workers alike.
- A maintainer publishes with the `ATOMesh Release Package` workflow
  (`.github/workflows/atomesh-release.yaml`): `release_type` `release` for the
  version in `Cargo.toml`, `dev` for any other commit. A published version is
  never replaced; bump `Cargo.toml` after a release.

### Prerequisites

- **Rust and Cargo**
  ```bash
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
  source "$HOME/.cargo/env"
  ```

- **Protocol Buffers compiler (`protoc`)**, for every build: the `smg-grpc-client`
  dependency's build script runs it (this crate's own protos, including the optional
  `ext-proc` Envoy bindings, are compiled in-process by protox):
  ```bash
  sudo apt-get install protobuf-compiler
  ```
- **Python development libraries** for the existing PyO3 bridge; select the interpreter
  with `PYO3_PYTHON` when needed.

### Build from source

```bash
# Debug build
cargo build

# Release build (optimized)
cargo build --release

# Release build with optional Envoy ext-proc support
cargo build --release --features ext-proc

# The router alone, as the wheel is built: no token bridge, no libpython
cargo build --release --no-default-features --features grpc-client --bin atomesh
```

The `python` feature, on by default, is ATOM standalone's token bridge
(`routers::atom_bridge`) and the `atomesh_runner` module Python starts Atomesh
through. Its pyo3 links libpython into `libmesh.so` and into `atomesh`, which
then start only where that CPython's `libpython3.X.so.1.0` is found. Code
outside those two modules compiles without it; CI checks that it does.

Default builds exclude ext-proc code, its protobuf generation step, and the
`--ext-proc*` CLI options. Enabling the Cargo feature makes those options
available; pass `--ext-proc` at runtime to start the listener.

Artifacts: `target/release/atomesh`, `target/release/libmesh.so`.

### Build during ATOM package install

ATOM package installation does not build Atomesh by default. To compile Atomesh during
package installation and include `libmesh.so` in the installed package, enable
the Atomesh build hook:

```bash
ATOM_MESH_BUILD=1 python -m pip install .
```

For editable installs:

```bash
ATOM_MESH_BUILD=1 python -m pip install -e .
```

The hook runs `cargo build --release` under `atom/mesh` before Python package
files are collected. To include ext-proc, pass its Cargo feature explicitly:

```bash
ATOM_MESH_BUILD=1 ATOM_MESH_FEATURES=ext-proc python -m pip install -e .
```

`ATOM_MESH_FEATURES` accepts Cargo's comma- or space-separated feature list and
defaults to empty. `docker/atom_release.dockerfile` accepts
`--build-arg ATOM_MESH_FEATURES=ext-proc` for the same opt-in. The build image
must provide `protoc`, for `smg-grpc-client`.

## Usage

### ATOM standalone

ATOM standalone mode starts the ATOM engine in Python, while Rust Mesh serves
the OpenAI API (template, tokenizer, parsers, SSE) and hands each request's
token ids to the engine through the token bridge. A model whose chat template
is Python (DeepSeek-V3.2's, V4's and V4.1's encoders, Kimi-K3's tokenizer) is
rendered in Rust too, as ATOM renders it (see below). Enable the Atomesh
entrypoint through
`USE_ATOMESH_ENTRYPOINTS=1`:

```bash
USE_ATOMESH_ENTRYPOINTS=1 python -m atom.entrypoints.openai_server \
  --model /path/to/model \
  --host 0.0.0.0 \
  --port 30000
```

Do not pass `mesh-only` for standalone mode. The `mesh-only` subcommand is only
used when the Python entrypoint should run Atomesh as a router for external
workers.


### Regular HTTP routing

Routing mode can be started through either the Rust binary or the Python
entrypoint. For the Python entrypoint, `mesh-only` selects Atomesh routing;
without `mesh-only`, it defaults to ATOM standalone mode.

```bash
./target/release/atomesh launch \
  --worker-urls http://worker1:8000 http://worker2:8000 \
  --policy cache_aware \
  --backend atom

USE_ATOMESH_ENTRYPOINTS=1 python -m atom.entrypoints.openai_server mesh-only \
  --worker-urls http://worker1:8000 http://worker2:8000 \
  --policy cache_aware
```

`--policy dp_sticky` (or `--decode-policy dp_sticky` in PD mode) pins each
session to a DP worker, placing a new session on the worker with the fewest
in-flight requests. `--dp-sticky-migrate-gap N` (unset: off) also moves an
established session to the least-loaded worker once its own worker carries N
or more in-flight requests more, at the cost of the prefix its old worker
cached; see [session affinity](docs/metrics.md#session-affinity). With
`--dp-sticky-migrate-prefix-tokens T`, every T tokens of that prefix (the
longest prompt the session has sent to its worker) raise the session's gap by
one, so a long session stays through a load difference that moves a short
one. A `dp_sticky` that a worker's `policy` label selects takes the gap and
the prefix tokens only when the main `--policy` is `dp_sticky`; under another
main policy it never moves sessions.

ATOM workers need `--backend atom`, in regular mode as in PD mode. Without it
the router keys an image chat as it would for SGLang: two chats that differ only
in an image past `prefix_hash`'s token window, or after a long shared text, get
the same `cache_aware` or `prefix_hash` key, though ATOM keys every KV block of
a media prompt by all its media and shares no block between them. The binary
defaults to `--backend sglang`; the Python entrypoint's `mesh-only` passes
`--backend atom` unless the command line sets `--backend` (or its alias
`--runtime`) itself, so put `--backend sglang` there to route to SGLang workers.

`--backend atom` also changes how the router discovers an HTTP worker's model:
it reads `/v1/models` instead of SGLang's `/server_info` and `/model_info`, and
the model id it returns names the worker's model. For a worker serving under an
alias (`--served-model-name`) that id is the alias, so the router loads the
worker's tokenizer from `--tokenizer-path` or `--model-path` when either is
set, and from the model id only otherwise.

### Envoy external processing

Build with `--features ext-proc`, then add `--ext-proc` at runtime to use the
tonic ext-proc gRPC listener for inference. The Axum
HTTP port retains management, health and auxiliary APIs; direct HTTP inference
routes are disabled. Envoy forwards Regular requests directly to selected HTTP
workers; Prefill/Decode mode uses a separate execution listener for the selected
pair. See [the ext-proc smoke test guide](scripts/ext-proc/README.md) for image
build and integration test instructions, and the
[complete Envoy configuration](tests/fixtures/ext-proc/envoy.yaml).

### Prefill / decode disaggregation

```bash
./target/release/atomesh launch --pd-disaggregation \
  --prefill http://prefill1:30001 9001 \
  --prefill http://prefill2:30002 \
  --decode http://decode1:30011 \
  --decode http://decode2:30012 \
  --prefill-policy cache_aware --decode-policy power_of_two

USE_ATOMESH_ENTRYPOINTS=1 python -m atom.entrypoints.openai_server mesh-only \
  --pd-disaggregation \
  --prefill http://prefill1:30001 9001 \
  --prefill http://prefill2:30002 \
  --decode http://decode1:30011 \
  --decode http://decode2:30012 \
  --prefill-policy cache_aware --decode-policy power_of_two
```

Prefill entries may include an optional bootstrap port (e.g. for Mooncake KV cache transfer).

For E/P/D, add encode-only ATOM workers with `--encode <url>` (repeatable) and
pick their policy with `--encode-policy` (defaults to `--policy`). Encode
workers need HTTP workers and `--backend atom`, whose PD router is the only
one that sends to them:

```bash
./target/release/atomesh launch --pd-disaggregation --backend atom \
  --prefill http://prefill1:30001 \
  --decode http://decode1:30011 \
  --encode http://encode1:30021 \
  --encode http://encode2:30022 \
  --encode-policy round_robin
```

Startup waits for encode workers like prefill and decode, and `/workers`
counts them as `encode_count`.

For an image chat request, prefill waits at most `--encode-timeout-secs`
(default 30) for an encode worker, then encodes the media itself.

Start each prefill ATOM server with `--accept-ec-transfer-params`. Without it,
prefill drops the encode worker's `ec_transfer_params` and runs its own vision
tower, so every request is encoded twice and E/P/D serves like PD.

With `--backend atom`, `--atom-pd-concurrent` (default off) sends a relay-mode
`/v1/chat/completions` request to decode while prefill runs, as a two-line body
on `/v1/pd/late_kv/chat/completions`: the request, then prefill's
`kv_transfer_params` once prefill answers. Decode needs `ATOM_PD_LATE_KV=1`; a
decode that answers 404 gets the serial relay's request instead (logged once).
A prefill failure aborts decode's body before the second line, so decode
enqueues nothing.

For native vLLM MoRI-IO READ, select `--backend vllm --vllm-kv-connector moriio-read`
with `--pd-disaggregation --prefill http://P:8000 --decode http://D:8000`.
Configure both workers with `MoRIIOConnector`, `read_mode: true`, empty `proxy_ip`,
and distinct routable handshake/notify listeners. This mode uses static URLs,
equal TP and DP=1; it does not query Mooncake bootstrap or implement ZMQ discovery.
The default vLLM connector remains Mooncake.

READ runs prefill non-streaming for one token, then validates and relays its
`kv_transfer_params` to decode along with the original generation request. The
worker contract is [vLLM 4fab5a0's explicit READ metadata](https://github.com/vllm-project/vllm/blob/4fab5a07475822c6eaa971dceb2e2220d0446808/vllm/distributed/kv_transfer/kv_connector/v1/moriio/moriio_connector.py):
grouped block IDs, peer engine/address/ports, TP and DP metadata, actual rank
ownership, and the matching transfer ID. Unknown metadata fields are preserved.
Missing or invalid metadata fails before decode with `502`
(`prefill_missing_kv_transfer_params` or `invalid_kv_transfer_params`), with no
local-prefill fallback. Each request must contain one prompt and request one
completion, without `prompt_embeds`; other requests get `400 unsupported_request`
in READ and WRITE.
The router assigns both worker request IDs (body and `X-Request-ID`) from its
transfer ID; session-affinity headers still follow the incoming request.

Deploy one router with static workers and no automatic restart. Verify all workers'
health and matching READ/TP configuration before sending traffic; the HTTP API
does not expose the decoder's connector configuration. Worker images must implement
the linked metadata and abort contract. The router never fabricates a transport
ACK: vLLM handles consumer abort notifications and producer deferred release.
Size producer `defer_timeout` to cover decoder admission plus transfer under load.
Real RDMA, KV layout, offload and speculative decoding require GPU validation.

For native vLLM **MoRI-IO WRITE**, use `--vllm-kv-connector moriio-write` and
provide `--vllm-moriio-peers` as a JSON array covering every configured HTTP
worker. Each entry supplies its exact advertised MoRI host, base handshake and
notify ports, TP size and node-local DP size (a pair with a worker missing from
them is refused with `500 unsupported_topology`):

```sh
atomesh launch --backend vllm --pd-disaggregation \
  --prefill http://p:8000 --decode http://d:8000 \
  --vllm-kv-connector moriio-write \
  --vllm-moriio-peers '[{"url":"http://p:8000","host":"p","handshake_port":6300,"notify_port":6400,"tp_size":1,"dp_size":1},{"url":"http://d:8000","host":"d","handshake_port":6308,"notify_port":6408,"tp_size":1,"dp_size":4}]'
```

Both workers must use `read_mode: false` and an empty `proxy_ip`. Each HTTP
worker must own a single-node DP pool; prefill DP must be 1 and P/D TP sizes must
match. Decode uses its native internal DP load balancing; leave `--dp-aware`
disabled. Use allocator-provided ports, including space for every PP/TP/DP
rank, and a worker version supporting PP producers (vLLM #64693) when using PP.

WRITE starts both HTTP legs concurrently with explicit peer metadata and a
shared router-owned transfer ID. Decode allocates its blocks and reports its
actual DP rank to prefill; the producer writes KV and the worker completion
protocol waits for all PP stages. The router does not wait for READ metadata in
the prefill response or synthesize completion ACKs. Original decode generation,
tools and streaming fields are preserved. Static workers must remain on the
declared listeners throughout a run; automatic worker restart is unsupported.

Messages and Responses have no PD adapter: in PD mode `/v1/messages` and
`/v1/responses` return `501 unsupported_api_topology`. Serve them from regular
HTTP workers.

### gRPC routing

```bash
./target/release/atomesh launch \
  --worker-urls grpc://worker1:31001 grpc://worker2:31002 \
  --tokenizer-path /path/to/tokenizer.json \
  --reasoning-parser deepseek-r1 \
  --tool-call-parser json

USE_ATOMESH_ENTRYPOINTS=1 python -m atom.entrypoints.openai_server mesh-only \
  --worker-urls grpc://worker1:31001 grpc://worker2:31002 \
  --tokenizer-path /path/to/tokenizer.json \
  --reasoning-parser deepseek-r1 \
  --tool-call-parser json
```

Supported reasoning parsers: `deepseek-r1`, `qwen3`, `qwen3-thinking`, `kimi`, `glm45`, `glm47`, `step3`, `minimax`.  
Supported tool parsers: `json`, `python`, `xml`.

#### ATOM gRPC workers

An ATOM instance started with `--grpc-port` serves its own gRPC service,
`atom.grpc.v1.AtomEngine` (`atom/entrypoints/grpc/atom_grpc.proto`). atomesh detects it
without a runtime flag (probing SGLang, then vLLM, then ATOM) and reads its model,
tokenizer path, chat template, default template kwargs and reasoning markers from
GetModelInfo; with `--dp-aware`, its DP size from GetServerInfo; with `--kv-events`,
where each of its ranks publishes KV events, also from GetServerInfo (an instance of
several ranks is followed rank by rank when registered with `--dp-aware`, as over HTTP).
An SGLang or vLLM gRPC worker reports no KV event sources over gRPC: it is followed where
`--kv-event-source` declares them (see [Load balancing](#load-balancing)); with none
declared it registers, is not followed, and the log says so.

```bash
python -m atom.entrypoints.openai_server --model <model> --server-port 8000 --grpc-port 31001
./target/release/atomesh launch --worker-urls grpc://worker1:31001
```

atomesh renders and tokenizes each chat and sends ATOM token ids, the stop strings as
token ids and the chat's structured-output fields; ATOM P/D pairs keep ATOM's relay or
chunked KV transfer. Image, video, audio and embedding input is refused for ATOM
workers, as is `/v1/responses`. Each request is one Generate call; with
`--atom-grpc-session`, the requests to an instance share one Session stream instead,
one message per engine step; one sampling `n` above 1 keeps its Generate call, which ATOM
serves and its Session refuses. Over a Session, atomesh also hashes each prompt's prefix
block chain for an instance that asks for it: one started with
`ATOM_GRPC_ROUTER_PREFIX_HASH=1`, which is off by default and for an instance whose gRPC
port only atomesh can reach (see `docs/environment_variables.md`).

## Architecture

### Control plane

- **Worker registry**: Central registration with model-based indexing and a consistent hash ring
- **Worker manager**: Validates workers, discovers capabilities, tracks load
- **Job queue**: Async add/remove with status via `/workers/{id}`
- **Health checker**: Background probes feeding circuit breakers and policies

### Data plane

- **HTTP router**: Regular and PD routing with per-model policy overrides
- **gRPC router**: Rust-native tokenizer, reasoning parser, and tool parser pipeline
- **Resilience layer**: Rate limiting, queuing, retries, circuit breakers

### Worker APIs

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/workers` | Register worker (async, returns 202) |
| `GET` | `/workers` | List workers with health and load |
| `GET` / `PUT` / `DELETE` | `/workers/{id}` | Inspect, update, or remove worker |
| `POST` | `/flush_cache` | Flush cache across HTTP workers |
| `GET` | `/get_loads` | Sample current worker loads |
| `GET` | `/kv_events/sources` | With `--kv-events`: each followed worker rank's KV event stream and what it carried. A worker not followed, as with the engine's KV events off (`ATOM_KV_EVENTS_ENABLE`), sources that cannot be read, or a gRPC worker that reports none (vLLM, SGLang) with no `--kv-event-source`, has no row, as if not registered; the log says why |
| `GET` | `/kv_storage/sources` | With `--kv-events`: each Mooncake Store the workers report offloading to and each store declared with `--kv-storage-source`, its readers, and each pool master's answer, asked meanwhile at `--mooncake-admin-port` or at the declared admin URL: tainted or not. Also whether the store's lookup breaker is open (`breaker_open`) and how long its last lookup took (`last_lookup_us`): `false` and `null` until a lookup, as at `--kv-storage-weight` 0. Of a declared store also `rule_check`: its key rule against the block hashes its readers' engines publish, and the store asked for the blocks they stored |

## Load balancing

| Policy | Description |
|--------|-------------|
| `random` | Uniform random selection |
| `round_robin` | Sequential rotation with atomic counters |
| `cache_aware` | Prefix-tree matching for cache reuse, with configurable balance thresholds; with `--kv-events`, a request the router can tokenize goes by the blocks each worker's device cache holds, by what its engine will copy in from the device pools of its share group (ATOM's `umbp_pool`) at `--kv-share-weight` per token (0 by default: share groups are not counted until the flag is set), and with `--kv-storage-weight` by what its engine will load from the Mooncake Store it reads, at that weight per token, once one holds more of it than `cache_threshold`. Requests with media or a vLLM `cache_salt`, imbalanced load and workers without indexed events stay on the tree; a request a vLLM engine reads no cached block for (prompt logprobs) goes by load |
| `power_of_two` | Chooses the lighter of two randomly sampled workers, by the load the monitor samples from each worker: `num_tokens` from `/get_load` for SGLang, `/metrics` requests for ATOM, and `/metrics` requests with the KV cache usage as a tie-break for vLLM, per `url@rank`. A worker whose read fails falls back, with its pair, to the router's in-flight request counts. A sampled request count (ATOM, vLLM) is held to at least the router's own in-flight requests on that worker, so between two reads, or while an engine hangs and keeps reporting its last value, a worker cannot read lighter than what this router has outstanding on it; vLLM's KV usage stays the tie-break of a load held up this way, and SGLang's token count is compared as sampled. The bound is this router's alone: with several routers in front of one pool a sample counts every router's requests and the floor only this one's. A sample is not aged either: a worker that drained since its read keeps the higher sample until the next read |
| `prefix_hash` | Consistent prefix hashing |
| `agentic` | Prefill and regular pools. Lowest prefill cost: queued prefill tokens, plus the prompt tokens the worker's GPU cache does not hold (from `--kv-events`, or a text tree for requests the index cannot match), plus `--agentic-request-token-equivalent` (512) per in-flight request. With `--kv-storage-weight`, a token its engine will load from the Mooncake Store it reads counts as held at that weight (0 by default), and a worker that would load is charged `--agentic-store-load-cost` (0) for the load. `--agentic-prefill-charge-cap` (0, none) bounds what one request is charged to its worker's queue. See [agentic routing](docs/agentic_cost.md) |
| `least_load` | PD decode only. Lowest outstanding load at `url@rank`, by `--least-load-order`. `tokens` (default, the engine's `least_tokens`): the prompt tokens charged to its decode (`mesh_worker_decode_kv_tokens`, from placement until the decode response ends; it uses tokens, so the router tokenizes each request it can), plus `--agentic-request-token-equivalent` (512, shared with `agentic`) per in-flight request; with prompts far longer than that weight it evens the ranks' tokens and leaves their request counts apart (ITL +3.1 to 3.6% at AgentX C512 against the engine's own `least_requests` balancer). `requests` (the engine's `least_requests`): in-flight requests first, charged prompt tokens among ranks with equal counts; use it for the DP ranks of one decode engine, which step together, so the rank with the most rows sets every rank's decode step. While this request or a healthy candidate's in-flight request has no token count, the choice compares in-flight counts |

In PD mode, use `--prefill-policy`, `--decode-policy` and `--encode-policy` for per-mode overrides.

`--kv-events` follows each worker's DP ranks at the KV event sources the worker
reports at `/kv_event_sources`. ATOM and vLLM serve it. Start vLLM with KV events
on and its stats on (no `--disable-log-stats`): the router reads the block size from
`vllm:cache_config_info` on `/metrics`. Choose the ports you like (`tcp://*:0` too);
the router reads them from the server. Keep the wildcard host: vLLM binds only a
wildcard endpoint and connects out to any other. Give it a `replay_endpoint`: a
router that joins a rank after its first batch has the earlier batches replayed
while the engine still keeps them (`buffer_steps`). Otherwise, as without the
endpoint, it holds only a lower bound of the rank's cache (`trust` `partial`)
until the rank next clears its cache or restarts. A vLLM rank's first batch
holds its first events, where ATOM's is its publisher's startup clear. For
example:

```bash
vllm serve <model> --enable-prefix-caching --kv-events-config \
  '{"enable_kv_cache_events": true, "publisher": "zmq", "endpoint": "tcp://*:5557", "replay_endpoint": "tcp://*:5567", "topic": "kv"}'
atomesh launch --backend vllm --policy cache_aware --kv-events --worker-urls http://<host>:8000
```

The router reaches a source that names a wildcard host (`*`, `0.0.0.0`, `[::]`) at the
host of the worker's URL, which is right for a rank whose engine runs on its API
server's node. A rank on another node than its API server (vLLM
`--data-parallel-size-local` below `--data-parallel-size` with headless engines on the
other nodes) has to report an address of its own: give such a deployment
`tcp://*:0` for `endpoint` and `replay_endpoint`, which each engine binds on its node's
IP (`VLLM_HOST_IP` where vLLM cannot tell it) and reports as bound. With a fixed port
and a wildcard host the router would look for that rank on the API server's host,
where nothing publishes its events. The router must reach those addresses and ports.

vLLM sends a block hash as an integer (`VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES`, on by
default) or, with the variable at `0`, as the hash's bytes. The router reads both: of
bytes it takes the last 8, big-endian, which is the integer vLLM would have sent.

A server with several DP ranks (vLLM `--data-parallel-size`) needs `--dp-aware` on the
router, which follows each rank as `url@rank` at its own source: without it the router
warns to register the worker DP-aware and follows none of its ranks. A request for
`url@rank` carries the rank in vLLM's `X-data-parallel-rank` header, so the engine
runs it on the rank the router chose. Where each node of a vLLM deployment runs an API
server for its own engines (`--data-parallel-size-local` with
`--data-parallel-start-rank`), register every API server: its workers are the ranks
its `/metrics` names, such as `url@2` and `url@3` on the second node of four ranks,
and the header carries the rank's index among them (0 and 1), which is what that API
server takes. The router asks a worker for its rank count
where `--backend` says the engine serves it: vLLM's `/metrics`, ATOM's
`/kv_transfer_info` otherwise.

A worker that cannot report its sources is followed where the router is told its ranks
publish, with `--kv-event-source`, once per DP rank. That is a vLLM worker reached over
gRPC (an ATOM gRPC worker reports its own in GetServerInfo): `vllm serve --grpc` starts no
HTTP server, so the router can read neither `/kv_event_sources` nor the block size on
`/metrics`. The engine publishes as it does
behind HTTP. Give the router the port each rank binds (vLLM adds a rank's number to the
port of its `--kv-events-config`), the rank as its batches name it (the engine's
`--data-parallel-rank`; 0, the default, without DP) and the tokens of a hashed block
(`--block-size`, times the DCP world size):

```bash
vllm serve <model> --grpc --port 31001 --enable-prefix-caching --block-size 128 --kv-events-config \
  '{"enable_kv_cache_events": true, "publisher": "zmq", "endpoint": "tcp://*:5557", "replay_endpoint": "tcp://*:5567", "topic": "kv"}'
atomesh launch --policy cache_aware --kv-events --worker-urls grpc://<host>:31001 --kv-event-source \
  '{"worker": "grpc://<host>:31001", "rank": 0, "endpoint": "tcp://*:5557", "block_size": 128,
    "replay_endpoint": "tcp://*:5567", "topic": "kv"}'
```

`worker` is the worker's URL as it is registered, without a DP rank; a wildcard host in
an endpoint stands for the worker's. A worker a `--kv-event-source` names is not asked
for its sources, an HTTP or ATOM gRPC one neither: the declaration stands for its report,
and with the report goes what only it carries, the store an ATOM engine names in it. A
vLLM or SGLang gRPC worker with none declared is registered and not followed, and the log
says so. A store
the worker reads is declared as for an HTTP worker (`--kv-storage-source`, below), with
the worker's `grpc://` URL among its `readers`.

A declared `block_size` or `rank` that is not the engine's leaves the rank connected and
indexing nothing. `/kv_events/sources` shows it: `stored_blocks` stays 0 while
`dropped_events` counts `block_size` (for a hybrid model `group`, with `kv_cache_group`
null), or `dropped_batches` counts the batches of another rank. The log warns at the
first of either.

Of a hybrid model, whose KV cache has several groups (DeepSeek-V4.1 on vLLM has six),
the router follows the full-attention group: the first group a store names with a
full-attention kind (`full_attention`, `mla_attention` or `sink_full_attention`) and
blocks of the size the server reports, or the one declared for it. A store that is left
out, as a malformed one or one of a LoRA adapter, names none. `/kv_events/sources` shows it as
`kv_cache_group`, and counts the other groups' events in `dropped_events` as `group`.
Until a store has named it, `kv_cache_group` is null and group 0 is followed, as of a
server that names no kinds. A rank that starts over, after a restart, a lost connection
or lost batches, names it anew.

A store the engines share is not followed by events: the router asks the store what it
holds of a prompt, by the keys its writer gives them. ATOM reports its Mooncake Store
at `/kv_event_sources`. A vLLM engine does not report the store of its Mooncake Store
connector, so the router is told of it with `--kv-storage-source`, once per store:

```bash
atomesh launch --backend vllm --kv-events --kv-storage-weight 0.9 --kv-storage-source \
  '{"id": "p-store", "model": "<served model name>",
    "backend": {"mooncake_admin": ["http://<master host>:<master --metrics_port>"]},
    "key_rule": {"vllm_block": {"key_prefix": "<model dir>@tp_rank:0@pcp0@dcp0@pp_rank:0@group:<n>",
                                "hash_algo": "sha256", "seed": "<PYTHONHASHSEED>",
                                "hash_block_size": <h>, "block_size": <b>}},
    "readers": ["http://<prefill host>:*"]}' ...
```

The key rule is the engines': `key_prefix` is a key of the connector up to its last `@`
(`[<cache_prefix>@]<model dir>@tp_rank:0@pcp0@dcp0@pp_rank:0@group:<n>`, `<model dir>`
the last component of the model's path and `<n>` the stored group's number among those
the connector stores), `hash_algo` is `--prefix-caching-hash-algo` (`sha256`, vLLM's
default, or `sha256_cbor`), `seed` the engines' `PYTHONHASHSEED` (leave it out where they
set none), `block_size` the stored group's block size and `hash_block_size` the engine's
hash block size: the same, unless the engine sets a `prefix_match_unit`. DeepSeek-V4.1
with vLLM's defaults caches the prefix of one group, the fifth of its six: blocks and
hash blocks of 128 tokens, and `group:0` in its keys. `num_lookahead_tokens`, 0 by
default, is vLLM's `num_hash_lookahead_tokens`, where the revision has one. `readers`
lists the workers that read the store, by URL, `*` standing for any run of characters; a
rank of a DP-aware worker is named by
the worker's URL or by its own, `<url>@<rank>`; only prefill and regular workers of the
model are asked for. An admin URL carries no user, password, query or fragment, and
`key_prefix` no comma: the admin service is asked for `keys=k1,k2`, without
credentials, and a source that has either is refused at startup. A text prompt's keys
follow from its tokens; the engines must hash
alike, so every one sets the same `PYTHONHASHSEED` or none. The rule is verified for
vLLM `8a13616`, the DeepSeek-V4.1 image's, and for vLLM 0.31.0 (`db9527a`, which
`atom/plugin/vllm/vllm-version.env` pins as this is written) with `num_lookahead_tokens`
left at 0: that revision hashes no lookahead tokens, and with more the rule gives keys
none of its engines writes. The connector of another revision can key otherwise: vLLM
0.22.0 (`0b3ba88`) keys a stored block longer than a hash block by its hash blocks'
hashes concatenated and, without `PYTHONHASHSEED`, starts the hash chain from random
bytes of each process: such engines' blocks are not found by this rule, and nothing
reports an error. The connector's
own events,
of `medium` `cpu`, do not reach an engine's stream where it runs beside another
connector, as the prefill engines of a P/D deployment have it; where they do, they stay
dropped as `tier`.

A declared store answers for engines whose KV neither ranks nor Store shards split and
that cache the prefix of one group, as DeepSeek-V4.1 at TP1: such an engine writes one
object a block, under one prefix. An engine with a Store TP, a TP-sharded model or
several prefix-cacheable groups loads a block only when every one of its prefixes holds
it, and a rule names one: the router would count blocks that engine does not load.
Two kinds of request to a vLLM backend (`--backend vllm`) are matched against neither the
index nor the stores. One with a `cache_salt`: the engine hashes its first block with the
salt and each later block with the hash before it, so no block of it has the key its
tokens give. It is placed by the text tree, where its text follows a digest of its salt
and a match counts from after the digest: a request is matched to what the requests of
its salt left, and to no other's. One that asks for prompt logprobs (`prompt_logprobs`,
a chat's `echo`, or a completion's `echo` with `logprobs`): the engine reads no cached
block for it, on its device or from a store. `cache_aware` and `agentic` credit it
nothing a worker holds, place it by load and charge its whole prompt; the tree learns
where its text went, behind its salt's digest where it has a salt too. Both keep their
tokens, which size them. The router reads these fields from a request as it is sent over
HTTP; over gRPC it sends an engine none of them. A worker that reads several stores, the
one it reports and those declared that name it, is counted what the first of them that
adds to its device gives it, in the order they are declared, as vLLM's `MultiConnector`
loads from the first of its connectors with a hit: declare an engine's stores in its
connectors' order. Where a store that could add gives no answer before one that adds,
what the engine loads is not known and the request has no estimate. An engine may
also let a short hit go: DeepSeek-V4.1's recomputes a hit, its device's and the store's
together, that is no longer than the 128 tokens its sliding-window groups replay, and
reports none of it cached, while the router counts that one block.

A declared rule is held to the engines. The KV events of a prompt a reader's device
takes in from its first token, computed or loaded from the store, carry the engine's own
hashes of its blocks, and the router hashes the first four by the rule, with as many
blocks more as hold the fourth's lookahead tokens. A reader whose
engine hashed them otherwise, as with another `seed`, `hash_algo`, `hash_block_size` or
`num_lookahead_tokens`, asks the store for other keys than the rule's: the store is not
asked for it, and it counts as reading none, until a chain of its agrees again.
`/kv_storage/sources` shows the store's `rule_check`: the chain starts that `agreed` and
`disagreed`, one counted each time its batch is applied, a replayed one again, and the
`disagreeing_readers`. Until a reader has taken in such a prompt its engine has told
nothing, and the store is asked for it. A chain shorter than a hash block with its
lookahead tokens tells nothing either.

What a reader's engine told holds for one registration of the worker and one run of its
stream. A worker removed, registered again or registered under another model starts as
a reader that has told nothing, and the chains of the stream it had before count for
nothing. So does a reader whose stream starts over, after lost batches, a lost
connection or seqs that start again: its engine may be another, restarted at the same
address, and the store is asked for it until that one starts a chain. Only the streams
of the workers that read a declared store are read for chain starts.

Hashes that agree say nothing of `key_prefix` or `block_size`, nor of the engines'
writes reaching the store. So `rule_check.written` gives, as the endpoint is read, what
the store's pools say of the first blocks of the chains the rule agreed with lately:
16 chains at most, each from 5 s to 10 minutes after it first arrived, and none from a
batch that was more than 10 minutes old as it arrived, as a replay's. Once 16 are kept a
new chain takes the oldest one's place no sooner than a second after the last, so that
under chain starts that never pause some are always old enough to ask for. A first
stored block that comes in several stores, as one larger than the engine's blocks, is
kept once the stores that continue the chain hold its tokens. Each pool is asked in
requests of as many keys as a URL takes, each with a second to answer. Of the blocks
asked for, `held` are those a pool holds, `missing` those every pool answered for and
none holds, and `unanswered` those no pool that answered holds while a pool did not
answer, all of them when none did: the store is not known to lack them. `asked` are
those a pool answered for. `missing` growing with `agreed` while `held` stays at 0
means the store does not hold what its readers take in: they write under another prefix
or in blocks of another size, their writes fail, or they do not write. `written` is
`null` with nothing to ask for.

`prefix_hash` routes on exact request tokens. Messages and Responses have no
registered token-routing template, so under `prefix_hash` they return
`501 token_routing_unsupported`. Use a policy that does not need tokens, such
as `cache_aware` or `round_robin`, for these APIs.

The router renders a chat it tokenizes with the model's chat template and the
request's `reasoning_effort` and `chat_template_kwargs`. A checkpoint whose
`config.json` has `model_type` `deepseek_v32`, `deepseek_v4`, `deepseek_v41`
(or its `deepseek_v41_text` / `deepseek_v41_dspark`), `kimi_k3` or `kimi_k31`
renders with llm-tokenizer's port of the model's encoder instead,
given the chat as ATOM's server gives it (`routers/prepare/chat_render.rs`):
the body as sent, `thinking` and `reasoning_effort` resolved by ATOM's
reasoning controls (for V4.1, `minimal` as `low`, `medium` and `xhigh` as
`high`, `none` as chat mode), and the prompt's text encoded as ATOM encodes
it, so its tokens are ATOM's (`test_requests_tokenize_as_on_atom`). The
same render prepares the chats of the gRPC and ATOM standalone routers. A
tokenizer llm-tokenizer renders with a built-in encoder chosen from
`config.json`, whose `model_type` is none of these, is refused at registration
([#3377](https://github.com/ROCm/ATOM/issues/3377)): its chats would render
otherwise than ATOM renders them.

## Tokenization

The router tokenizes requests with their model's HuggingFace tokenizer, or with
[fastokens](https://github.com/crusoecloud/fastokens) for the models listed in
`--fastokens-models`, by the name or source their tokenizer registers under, or
`*` for every model. fastokens encodes a `tokenizer.json` BPE faster than
HuggingFace `tokenizers`, and splits a long text between special tokens across
a pool of its own threads (one per logical core up to 32;
`FASTOKENS_BPE_THREADS` sets the number). Decoding, chat templates and vocabulary lookups stay with the
HuggingFace tokenizer.

A model encodes with fastokens only if fastokens encodes a set of probe texts
exactly as its HuggingFace tokenizer does, with special tokens and without. The
probe covers added tokens, digits, whitespace, several scripts, a chat, a 1 MiB
text and a 256 KiB one with no newline. A model that fails the probe keeps
HuggingFace, with a warning, or under `--fastokens-strict` its tokenizer fails
to register, with no retries. A `tokenizer.json` that fastokens cannot find or
download fails no probe: the model keeps HuggingFace, with a warning, or under
`--fastokens-strict` its registration fails and is retried.

fastokens loads `tokenizer.json` alone, as HuggingFace `tokenizers` does, so
both encode the tokens only `tokenizer_config.json` declares (Qwen3.5's audio
tokens, for one) as text, where `transformers`, and so the engine, encodes them
as tokens. With gRPC workers the router sends
the ids it encodes as the prompt, so the model runs on fastokens' ids, not only
routes by them. `mesh_fastokens_tokenizers_total{outcome}` counts tokenizers as
`loaded`, `fallback` or `refused`.

The prompts of these models tokenize up to `--fastokens-max-tokenize-bytes`
(default: the larger of 64 MiB and the other models' limit), and so do their
`/v1/tokenize` batches. `--fastokens-segment-cache-mb` sizes
fastokens' cache of the ids of the text between special tokens, per tokenizer
(default: 1024; 0 turns it off). An agent re-sends its history with each
request, and the cache keeps the router from encoding it again. It replaces
`--tokenizer-cache-*`, which does not apply to these models.

`test_requests_tokenize_as_on_atom` checks that requests tokenize for routing as
on ATOM, with either backend, and times encoding. `scripts/atom_token_parity.py`
tokenizes a set of requests, or recorded ones, with ATOM's own chat and
completion endpoints, in process and without a GPU, and the test compares the
router's tokens with those, in the file `$ATOM_TOKEN_PARITY` names, so it runs
only when asked for. CI's mesh unit tests run the two for a DeepSeek-V4.1-Flash
revision, whose tokenizer files and chat encoder the script downloads from
HuggingFace, or `$HF_ENDPOINT`, and the test with
`cargo test --lib -- --ignored routers::ingress::token_parity`. The script's
docstring shows how to run them for another checkpoint.

## Reliability

- **Request preparation**: Parsing, template rendering and tokenization use a fixed
  thread pool. By default, Mesh splits Rust's `available_parallelism()` count
  between preparation and Tokio: 224 available CPUs give 112 preparation threads
  and 112 Tokio workers. An odd spare CPU goes to Tokio; with one available CPU,
  each pool still has one worker. `--prepare-workers` and `TOKIO_WORKER_THREADS`
  independently override their respective defaults. The OS chooses CPU placement,
  and auxiliary threads may also exist.
  The waiting queue defaults to 10 jobs per resolved preparation thread: 1120 jobs
  with 112 threads, or 20 with `--prepare-workers 2`.
  `--prepare-queue-capacity` overrides that limit. Queued jobs still have a
  `--prepare-queue-timeout-ms` deadline (default: 250 ms); canceled waiters release
  their slot immediately. All request parsing runs on this pool. Each request's
  preparation shares one `--prepare-timeout-ms` deadline (default: 5000 ms), and
  tokenization input is limited by `--prepare-max-tokenize-bytes` (default: 1 MiB),
  or for the models fastokens encodes by `--fastokens-max-tokenize-bytes`
  (default: the larger of that limit and 64 MiB).
  When ext-proc is enabled, the legacy `--ext-proc-parser-concurrency` and
  `--ext-proc-max-tokenize-bytes` options apply only if the corresponding
  `--prepare-*` option is unset; neither has a default of its own. On shutdown,
  Mesh waits up to 5 seconds for preparation threads after transport draining.
  Ext-proc's separate `--ext-proc-max-buffered-bytes` limit covers its request
  buffers through rewriting and dispatch.
- **Retries**: Up to 5 attempts with exponential backoff and jitter (`--retry-max-retries`, `--retry-initial-backoff-ms`)
- **Circuit breakers**: Per-worker failure/success thresholds (`--cb-failure-threshold`, `--cb-timeout-duration-secs`)
- **Rate limiting**: Token bucket via `--max-concurrent-requests`, optional queue (`--queue-size`, `--queue-timeout-secs`)
- **Health checks**: Configurable interval, timeout, and failure thresholds (`--health-check-interval-secs`)

## Observability

### Prometheus metrics

Default bind: `0.0.0.0:29000` (`--prometheus-host` / `--prometheus-port`)

Mesh self metrics are exposed by the Prometheus exporter above and by the
router's own `/metrics` endpoint, which returns 503 when the exporter is not
running. The router port serves the whole registry whatever `--prometheus-host`
is set to, so binding the exporter to a private address does not hide these
metrics from clients that can reach the router. Worker engine metrics remain
available through the router's `/engine_metrics` endpoint, which scrapes the
`/metrics` of each worker instance once (the DP ranks of an instance, registered
as `url@rank`, share it), injects `worker_addr`, the instance's URL, and merges
the Prometheus text without changing worker metric names: `vllm:...`,
`atom:...` and `sglang:...` keep their colons, and a sample keeps its name, its
label values and its value as the engine wrote them. Each metric family is
listed once, with every instance's samples. A sample that already has a
`worker_addr` label keeps it as `exported_worker_addr`.

| Layer | Prefix | Description |
|-------|--------|-------------|
| HTTP | `mesh_http_*` | Request counts, duration, connections, rate limiting |
| Router | `mesh_router_*` | Requests by model/endpoint, latency, errors |
| Inference | `mesh_router_ttft/tpot/tokens_*` | TTFT, TPOT, token counts (gRPC) |
| Worker | `mesh_worker_*` | Pool size, connections, health, selection |
| Routing | `mesh_route_*`, `mesh_session_*` | Policy decisions, session worker changes, engine-reported cached tokens against the router estimate |
| Circuit breaker | `mesh_worker_cb_*` | State, transitions, outcomes |
| Retry | `mesh_worker_retries_*` | Attempts, exhaustion, backoff |
| Tokenization | `mesh_fastokens_*` | Tokenizers that encode with fastokens, keep HuggingFace or fail to register |

[Routing metrics](docs/metrics.md) covers each routing metric's labels, the
policies and branches that record it, how to read the values, and example
queries.

### Logging

Structured logging via `tracing`, optional file sink (`--log-dir`), and log level (`--log-level`).

`--route-log-sample-rate` (0 to 1, default 0 = off) logs the routing decisions of
that fraction of inference requests at info level under target `mesh::route`.
While it is above 0, a request carrying the `x-mesh-route-trace` header is always
logged. The HTTP and gRPC routers emit these logs; Envoy external processing
does not.

## Security

### TLS

Enable HTTPS by providing both a PEM certificate chain and a PEM private key:

```bash
./target/release/atomesh launch \
  --tls-cert-path /path/to/fullchain.pem \
  --tls-key-path /path/to/privkey.pem \
  --worker-urls http://worker1:8000 http://worker2:8000

USE_ATOMESH_ENTRYPOINTS=1 python -m atom.entrypoints.openai_server mesh-only \
  --tls-cert-path /path/to/fullchain.pem \
  --tls-key-path /path/to/privkey.pem \
  --worker-urls http://worker1:8000 http://worker2:8000
```

`--tls-cert-path` and `--tls-key-path` must be provided together. When TLS is
enabled, the router serves HTTPS on the configured `--host` and `--port`.

### API key

Set `ATOM_MESH_API_KEY` in your environment, then pass it to the router:

```bash
./target/release/atomesh launch --api-key "${ATOM_MESH_API_KEY:?Set ATOM_MESH_API_KEY}" \
  --worker-urls http://worker1:8000 http://worker2:8000

USE_ATOMESH_ENTRYPOINTS=1 python -m atom.entrypoints.openai_server mesh-only --api-key "${ATOM_MESH_API_KEY:?Set ATOM_MESH_API_KEY}" \
  --worker-urls http://worker1:8000 http://worker2:8000
```

Clients send `Authorization: Bearer <key>`. Workers declared on the CLI inherit the router key.

## Acknowledgments

Atomesh was derived from [sgl-model-gateway](https://github.com/sgl-project/sglang/tree/main/sgl-model-gateway) and has since been substantially reworked into an independent serving layer for the **ATOM** stack and **AMD** hardware. Its routing, scheduling, runtime integration, and performance-sensitive paths are designed around AMD accelerator deployments and ATOM-specific serving requirements.
