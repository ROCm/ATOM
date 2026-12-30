# ATOM standalone with a Rust frontend

ATOM standalone (`USE_ATOMESH_ENTRYPOINTS=1`) serves ATOM's OpenAI API from
the mesh router (Rust) and stops at **LLMEngine**: Rust renders the chat template, tokenizes,
detokenizes, runs the reasoning and tool-call parsers and writes the SSE;
Python takes the prompt's token ids into `LLMEngine.io_processor` and
`CoreManager` exactly as the OpenAI server does, and hands each engine step's
tokens back. LLMEngine, CoreManager and the EngineCores are unchanged.

```bash
USE_ATOMESH_ENTRYPOINTS=1 python -m atom.entrypoints.openai_server \
    --model <model> --kv-cache-dtype fp8 -tp 8 --port 8000
```

It replaces the Python standalone service (`AtomStandaloneService`), which
served the API in Python behind the same HTTP server. This page is the plan
for the frontend (scheme A in the design discussion), what is implemented
now, and what is left.

## Why

The OpenAI server's per-request work grows with the context: JSON and
pydantic, the chat template, tokenizing, detokenizing, SSE. It runs on one
event loop and one GIL (`frontend_workers.py` exists because of it). Moving
that work to Rust removes the bulk of the frontend's cost while keeping
everything below the frontend -- DP routing, back-pressure, the schedulers --
as it is. What a request carries to it that the bridge does not pass yet
(grammars, media) is refused, not dropped (see Status).

Two ways to do it were weighed:

| | A: Rust -> LLMEngine / CoreManager (this page) | B: Rust -> EngineCore (`engine_v1`) |
|---|---|---|
| Python on the data path | one admission per request (`Sequence`, pickle), one output pass per step | none |
| CoreManager's features (DP router, prefix_spread / share_cache, session affinity, back-pressure, PP, multi-node, metrics) | all of them, unchanged, P/D's `kv_transfer_params` included; structured output is not carried yet (P2) | re-implemented in Rust, or refused |
| Python changes | a ~200-line adapter | the Core / CoreManager protocol (pickle -> `engine_v1`) |
| Effect on the OpenAI server | none | it shares the new protocol |
| Ceiling | the frontend-workers hub's: Python admission and output threads | the EngineCores' |

A is taken first: it gets the frontend's gain at a fraction of the change and
risk. Its Rust half is written so that B can replace only the backend (see
[Moving to B](#moving-to-b)), once measurements show the remaining Python is
the bottleneck.

## How it works

```
 client ─HTTP─► mesh ingress ─► AtomBridgeRouter
                                  │ prepare (template, tokenize)         Rust
                                  │ BridgeDispatcher.dispatch (prompt hash chain) ───┐
                                  │                                                  │ submit thread
                                  │                                                  ▼ + GIL, per batch
                                  │                        TokenBridge.submit_batch([(key, token_ids, params, hashes)])
                                  │                          io_processor.preprocess_fanout, each request
                                  │                          CoreManager.add_request, once ──► EngineCores
                                  │                                                         │
                                  │                        per-seq callback: buffer (key, tokens, ...)
                                  │                        _flush_stream_batch_fn: StepSink.push(step)
                                  ▼                                                  ◄──────┘ one call per step
 client ◄─SSE── render (detokenize, parsers) ◄─ SeqEventSource ◄─ EventRegistry[key]
```

* **Keys, not sequence ids.** Rust registers a request under a key before it
  submits it; Python tags every output with that key. No output can arrive
  for a request Rust does not know yet, and Python's sequence ids never cross.
* **One push per step.** A sequence's callback only appends to a thread-local
  buffer; CoreManager's `_flush_stream_batch_fn` hook pushes the whole step in
  one PyO3 call, as the frontend-workers hub does. Each output thread (one per
  DP rank) flushes its own buffer.
* **Little under the GIL.** Everything Python does per request runs under the
  process's one GIL, so that time per request is the frontend's ceiling at
  high concurrency. One submit thread hands Python whatever has queued (up to
  32 requests) in one `submit_batch`, which admits each and adds them all in
  one `add_request`: a blocking thread per request spent much of the GIL
  handing it from thread to thread. The prompt goes as its native-endian
  32-bit ints in one `bytes`, read into the `array("i")` a `Sequence` keeps
  (a `list` is a Python int per token, built and unboxed again), and with its
  prefix-cache hash chain, which Rust hashes off the GIL
  (`prompt_block_hashes`, `prefix_hash.chained_block_hashes`' chain).
  A request CoreManager refuses (`ValueError`, before anything is sent) is
  added again on its own, so only it fails.
* **Abort on drop.** `Admission` stops a request whose client went away,
  whichever side of the submit that happens on: dropped after the submit, it
  calls `TokenBridge.abort`; dropped while the submit is still running, the
  submit aborts it as it returns. A request that finished is never aborted.
* **Errors keep their meaning.** A `ValueError` from Python (sampling values,
  `max_tokens` over the deployment cap, a context or KV pool overflow) is a
  400; anything else is a 503, and `TokenBridge` logs it with its traceback.
* **Admission as the OpenAI server's.** `TokenBridge` builds `SamplingParams`
  with the same defaults (`protocol.py`), caps `max_tokens` by
  `deployment_metadata`, shrinks a defaulted `max_tokens` to the context left
  and refuses what `_validate_context_length` / `_validate_pool_capacity`
  refuse. These are copies of the OpenAI server's admission for now; a later
  PR moves that admission out of FastAPI so the OpenAI routes, the gRPC
  servicer (#3673) and `TokenBridge` call one implementation.
* **Output read as the OpenAI server reads it** (`ModelProfile::bridge`, its
  `ReplyDialect`).
  Stop strings go to the engine, which ends the output where their ids
  match; as on the OpenAI server's `/v1/completions`, the text is not cut
  at them again (its chat, Messages and Responses routes differ, see Known
  differences). The
  model's end-of-sequence ids are left out of the text (the tiktoken
  decoder ignores `skip_special_tokens`).
* **One model.** The router loads the model's tokenizer (`--model-path` is
  added unless `--model-path` / `--tokenizer-path` is given) under the served
  model name, and prepares every request for it whatever `model` the client
  sent, as the OpenAI server does.
* **Parsers as ATOM picks them.** The launcher reads the tool-call format and
  the reasoning dialect off the model as ATOM's server does and hands the
  router the same choice (`--tool-call-parser`, `--reasoning-parser`, in the
  router's names: `MESH_TOOL_CALL_PARSERS`; MiniMax-M3's reasoning as
  `atom_markers:</mm:think>`, the parser the router reads from the closer),
  unless the launch named one. A prompt that ends by opening a channel (one
  of ATOM's `_REASONING_OPEN_MARKERS`, which the bridge hands the router as
  `TokenBridge.reasoning_open_markers`: K3's think, `<mm:think>`, `<think>`;
  or K3's response)
  has the parser read that opener first (`ResponseContext.prompt_opener`),
  on this router only (`Pipeline::reading_prompt_opener`): gRPC routing keeps
  its parsers' own start.
* **One render, in Rust.** Every chat prompt is rendered and tokenized by
  `routers/prepare/chat_render.rs`, the one place the router renders a chat
  for HTTP routing, gRPC and this bridge alike; Python takes token ids only.
  A Jinja template renders as the gRPC router renders it. A model ATOM renders
  with an encoder of its own -- DeepSeek-V3.2's, V4's and V4.1's message
  encoders, Kimi-K3's and K3.1's code template, picked by the `model_type` in
  `config.json` (`deepseek_v32`, `deepseek_v4`, `deepseek_v41` and its
  `deepseek_v41_text` / `deepseek_v41_dspark`, `kimi_k3`, `kimi_k31`) --
  renders with llm-tokenizer's port of that encoder, given the chat
  as ATOM's server gives it: the body as sent (`thinking`, a system message's
  `tools`, the `tool_choice` before the bridge reads it as `auto`), messages
  as `ChatMessage.to_template_dict` writes them, `thinking` /
  `reasoning_effort` through ATOM's reasoning controls and V4.1's effort rules,
  V4.1's refusal of a forced `tool_choice` in thinking mode, V3.2's and V4's
  ports called as ATOM's adapter calls their checkpoints' `encode_messages`,
  and the prompt's text encoded as ATOM encodes it. The gRPC routers keep the
  chat's body as sent for these models too (`prepare::sent_chat_body`), and
  their `/v1/responses` renders the chat it builds with `reasoning.effort` as
  ATOM's `/v1/responses` gives it (`thinking_effort`; an unstated effort stays
  unset, not the typed request's `medium`). A
  tokenizer llm-tokenizer renders with a built-in encoder, whose `model_type`
  is none of these, is refused at registration. `src/reasoning` adds the `kimi_k3`
  reasoning parser the `reasoning-parser` crate lacks.

### Code

| Where | What |
|---|---|
| `atom/entrypoints/atomesh/token_bridge.py` | `TokenBridge`: `submit_batch`, `abort`, `is_healthy`, the step flush; `ChatFormat` (the encoder's output cap, the tool-call format and its grammar check) |
| `atom/mesh/src/routers/prepare/chat_render.rs` | `render_chat`: every chat's prompt and token ids; `ChatControls` (DeepSeek-V3.2, V4, V4.1, Kimi-K3 / K3.1) |
| `atom/entrypoints/atomesh/server.py` | builds the bridge, picks the router's parsers, hands both to `launch_mesh` |
| `atom/mesh/src/routers/atom_bridge/mod.rs` | `AtomBridgeRouter` (`RouterTrait`), `AtomBridgeRuntime`, the one-engine planner |
| `atom/mesh/src/routers/atom_bridge/events.rs` | backend-neutral: `EventRegistry`, `SeqEventSource` (events -> `TokenChunk`), `Admission` |
| `atom/mesh/src/routers/atom_bridge/py_bridge.rs` | `StepSink` (PyO3), `BridgeDispatcher`, what a request may carry (`BridgeRequest`) |
| `atom/mesh/src/python.rs` | `launch_mesh(token_bridge=..., served_model_name=..., default_chat_template_kwargs=...)`, exports `StepSink` |
| `atom/mesh/src/reasoning/` | reasoning parsers the `reasoning-parser` crate lacks (`kimi_k3`) |

The router is the gRPC router's pipeline (`routers/grpc/pipeline.rs`) with
its `Dispatcher` and planner injected, so prepare and render are the code the
mesh's gRPC routing already runs.

## Status

### Implemented

* `/v1/chat/completions`, `/v1/completions`, `/generate`, streaming and not.
* `/v1/models`, `/get_model_info`, `/get_server_info`; `/health_generate`
  reports `CoreManager.is_healthy()`.
* Sampling: `temperature`, `top_p`, `top_k`, `max_tokens`, `stop`,
  `ignore_eos`, `n` (greedy sampling collapses it to 1, as on the OpenAI
  server, streamed or not; an `n` still above 1 after that is not
  streamed). Penalties and `min_p` are ignored, as the OpenAI server
  ignores them.
* `data_parallel_rank` in the body, `--default-chat-template-kwargs` under a
  request's `chat_template_kwargs`.
* A P/D leg behind the Atomesh router (`--pd-disaggregation --backend atom`),
  on `/v1/chat/completions` and `/v1/completions`, legacy and chunked, as the
  OpenAI server serves it: `kv_transfer_params` reach `preprocess_fanout`
  (refused as `_validate_kv_transfer_params` refuses them, from
  `openai/pd_handoff.py`, which both frontends call); a decode submits the
  prompt its prefill ran in place of its own render, and its reply's
  channel is the opener those ids end on (`prompt_ids_opener`, as
  `prompt_tokens_start_in_reasoning` reads it, among the same markers as a
  rendered prompt's): the ids sent top-level (`prompt_token_ids`, a chat's
  `prompt_token_ids_b64` under `ATOM_PROMPT_IDS_B64`, as the router's
  concurrent and chunked relays send them) or in
  `kv_transfer_params.prompt_token_ids`, resolved as
  `resolve_prompt_token_ids` resolves them (two forms that disagree are a
  400; any request may send them, P/D or not); a prefill's response
  carries its `kv_transfer_params_output` as `kv_transfer_params`, and with
  `return_token_ids` its `prompt_token_ids`, unless it was sent them as
  `prompt_token_ids_b64` (the router forwards that field to the decode
  itself; the OpenAI server's `echo_ids`); `/kv_transfer_info` and
  `/server_info` answer the router's registration and dp-aware discovery,
  and `/kv_event_sources` its `--kv-events` (`CoreManager.kv_event_sources`,
  as the OpenAI server answers it).
  A P/D leg with `n > 1` (sampled; greedy collapses it to 1) is refused: each
  sibling would hold a transfer of its own and the response names one
  handoff (the OpenAI server answers it with one, leaving the others' KV
  waiting). A prefill leg is served without streaming (the router never streams one),
  and `/generate` takes no P/D request: its response, a list, has no place
  for the handoff. What the router reads of an OpenAI-server worker and
  does not get here is under [Behind the Atomesh router](#behind-the-atomesh-router).
* DP session affinity: with `ATOM_DP_SESSION_AFFINITY`, the session and its
  parent come from the headers the OpenAI server reads
  (`x-dynamo-session-id` / `x-session-id` / `x-correlation-id`,
  `x-dynamo-parent-session-id`) and reach CoreManager's `SessionPolicy`.
* `tool_choice`: `required`, a named function and `allowed_tools` are read
  with the model's own tool parser, as the Python standalone service read
  them; `required` holds the output to the format's tool-call channel where
  it has one (Kimi-K3's `required_channel`).
* Reasoning read from a prompt that opened it; a non-streamed reply over the
  parser's 64 KiB buffer is split rather than refused.
* Models with a Python chat template (DeepSeek-V3.2 / V4 / V4.1, Kimi-K3), with
  `thinking` / `reasoning_effort` resolved by the encoder's own rules
  (V4.1's effort aliases and budgets) and a string `tool_choice` passed to
  the template, as `_chat_completions` does.
* Usage with `cached_tokens` (the engine's prefix-cache hit); a chat's also
  with `prompt_tokens_details.cached_tokens` and, not streamed, `ttft_s` /
  `tpot_s` / `latency_s` (`num_choices` past one), timed as `api_server.py`
  times them (`render/atom_usage.rs`).
* Client disconnect aborts the request.

Refused with a 400 until they are built: image, video or audio content
(the engine is handed token ids only, so it would be dropped silently),
P/D over `/generate` (`kv_transfer_params`, or its bootstrap fields), a chat whose
tool calls the OpenAI server would hold to their schemas (Kimi-K3's
tool-call grammar, with `ATOM_TOOL_CALL_GRAMMAR` and the structured-output
backend; unconstrained, K3 can copy an empty call out of its history),
streaming with a sampled `n > 1` (`TokenBridge` refuses it on the `n` left
once greedy sampling has collapsed it, so a streamed decode leg runs what
its unstreamed prefill ran), `return_token_ids` with `stream: true` (as the
OpenAI server: the ids go in the response body, which a stream lacks),
logprobs,
`stop_token_ids`, structured output (`response_format` `json_object` /
`json_schema`, `regex`, `ebnf`, `json_schema`), `return_hidden_states`, and
an empty prompt. The structured-output refusal sits in the router, not the
bridge: the shared prepare step drops those fields before a payload exists,
so passing them through would answer unconstrained without saying so.

### Behind the Atomesh router

A P/D leg is served as the OpenAI server serves it, but the router reads
more of an ATOM worker than its handoff, and a prefill here has one relay
less:

| The router reads | For | Here |
|---|---|---|
| `GET /kv_transfer_info`, `GET /server_info` | registration, `--dp-aware` | served |
| `GET /kv_event_sources` | `--kv-events`: each DP rank's event stream, its Store and shared pool | served |
| `GET /metrics`, `atom:scheduler_requests` | the load `power_of_two` samples for `--backend atom` | not served: `/metrics` is the mesh's own series (P1), so no load is read and the policy goes by the router's in-flight counts alone |
| `POST /v1/pd/late_kv/chat/completions` | `--atom-pd-concurrent` | 404: the router warns once and takes the serial relay, as for a decode with `ATOM_PD_LATE_KV` off |
| `early_handoff` in `/kv_transfer_info` | early handoff, the OpenAI server's default relay (`ATOM_PD_EARLY_HANDOFF`) | not offered, so the router never asks: every pair takes the legacy relay, where the decode is sent once the prefill has answered, unless the prefill's connector sets `enable_chunked_transfer` |

* **No early handoff.** Against the OpenAI server's default, a Rust prefill
  leg starts behind on time to first token: on OpenAI-server legs #3773
  measured the legacy relay about 10 % above early handoff in mean TTFT and
  16 % at p50 (1P1D at 256 concurrent, one run per arm; p99 went the other
  way). Set `enable_chunked_transfer` on the prefill's connector to have the
  decode sent beside the prefill. Answering early, as the gRPC Session does
  (#4270), is not built.
* **A decode renders the prompt it does not run.** A decode leg handed its
  prefill's ids submits those, but only after it has rendered and tokenized
  the chat itself; the OpenAI server skips both. With the default
  (HuggingFace) tokenizer that is time between the prefill's answer and the
  decode's submit that grows with the prompt, so start both legs with
  `--fastokens-models` where prompts are long. The skip is P4.
* **Mixing the two frontends in one pair.** On the relay the decode runs the
  ids its prefill hands back, whichever frontend rendered them (an
  OpenAI-server prefill's early answer carries them too). Under chunked
  transfer the router sends the decode before the prefill has answered, so
  each leg tokenizes its own copy of the request unless the client sent the
  ids: a pair on two frontends then agrees only for a model whose render
  here is checked token for token against the OpenAI server's (below), and
  a Jinja-rendered model's is not.

Checked: GSM8K (3-shot, `local-completions`) on Qwen3-30B-A3B, TP 1, against
the Python standalone service on the same build: 0.6876 / 0.8901
(flexible / strict) against 0.6808 / 0.8825. Models whose prompt ATOM
renders with an encoder of its own are checked token for token against the
OpenAI server (`scripts/atom_token_parity.py`, then
`test_requests_tokenize_as_on_atom`, which tokenizes each request for HTTP
routing and as this bridge prepares it): its 34 requests (efforts and their
aliases, `thinking`, thinking switched off through each control, tools with
`tool_choice` auto, none and required, tools on a system message, content
lists, multi-turn tool calls with `reasoning_content`, control tokens in a
message's text, a 2 MiB agent history) match on DeepSeek-V4.1-Flash,
Kimi-K3 and DeepSeek-V4-Flash, and on DeepSeek-V3.2 but for a system message's
tools, since rendered as the checkpoint's encoder renders them (below). These models still need
a GPU run: V4.1 on gfx942 needs the FP4PTPC checkpoint.

Tests: `tests/entrypoints/test_token_bridge.py` (admission, batched submits
and a refusal failing alone, a server's failure logged, the per-step push, abort, a lost step, the rendered prompt's encoding, session
affinity, a P/D leg's refusals, the K3 tool-call refusal); `events.rs` (a request's steps as its
`TokenChunk` stream, siblings in index order, the abort on either side of the
submit, the finish-reason mapping); `py_bridge.rs` (the prompt hash chain is
Python's; over a fake `TokenBridge`, a request whose client left in the queue
or during the submit); `atom_bridge/mod.rs` (through the router, its
dispatcher and sink over the same fake bridge: a decode's reply read after
the opener its sent ids end on, what a prefill's response names, a streamed
`n > 1` refused only where sampling leaves it, the hash chain a prompt is
submitted with, `/server_info`, `/kv_event_sources`); `reasoning/kimi_k3.rs` (the K3 channels);
`render/chat_aggregator.rs` (`split_reasoning`); the rest end to end on a GPU.

### Not yet

| Phase | Work |
|---|---|
| P1 | `/health` and `/metrics` with the engine's state and series (`get_metrics_statistics`, same metric names; the Atomesh router reads a worker's load there, `atom:scheduler_requests`); `/start_profile`, `/stop_profile`, `/debug/mtp_stats`, `/debug/cache_stats` through the bridge; wait for the tokenizer before reporting ready; `ttft_s` / `tpot_s` / `latency_s` in a completion's `usage` (its render is the generate one, re-wrapped); ATOM's reasoning controls as `_chat_completions` resolves them (`thinking`, `reasoning_effort`) |
| P2 | logprobs and streaming `n > 1` (the streamed chat render writes one choice); structured output (`json_schema` to `SamplingParams`), and with it Kimi-K3's tool-call grammar (`configure_tool_call_grammar` -> `SamplingParams.structured_tool_format`), refused until then; OpenAI error bodies as the OpenAI server writes them |
| P3 | `/v1/messages` (Anthropic), `/v1/responses` checked against the OpenAI server, FIM and prefix completion |
| P4 | multimodal (images to `preprocess_fanout(multimodal_data=...)`), and its P/D handoff (`cache_seed`, `mrope_position_delta`); a decode that skips its render where it is handed its prefill's ids; a prefill's early handoff, answered when its scheduler takes the request as the gRPC Session answers it (#4270); the decode's late-KV route (`/v1/pd/late_kv/chat/completions`) |

Each model served this way is checked against the OpenAI server: the prompt
tokens (`atom/mesh/scripts/atom_token_parity.py`, #3596), the SSE and JSON of
every endpoint, GSM8K, and a concurrency sweep.

### Known differences from the Python standalone service

* Chat rendering (Jinja models) and all output parsing are the mesh's
  (`routers/prepare`, `reasoning_parser`, `tool_parser`), not ATOM's Python
  ones; a model whose template or parser differs between the two can render
  or parse differently.
* Streaming with a sampled `n > 1` is refused; the Python service streamed it.
* P/D legs are served as the OpenAI server serves them; the Python service
  served them as plain requests.
* With `ATOM_TOOL_CALL_GRAMMAR`, a Kimi-K3 chat with tools is refused (P2):
  the OpenAI server holds its calls to their schemas, the Python service did
  not.
* `/v1/completions` requires `model` in the body, as the mesh's typed
  request does.
* `ATOM_FIXED_SAMPLING_PARAMS` is not applied: the mesh serves the sampling
  parameters the OpenAI server would refuse.
* DeepSeek V3.2 / V4 render a history tool call's arguments as the JSON
  string their checkpoints' encoders take, on both sides: ATOM's adapter for
  these encoders (`preserve_tool_call_arguments`) hands them over undecoded.
* DeepSeek-V3.2's tools block renders as the checkpoint's `encoding_dsv32.py`
  writes it, blank lines between its paragraphs: llm-tokenizer's port writes
  the serving engines' copy of the encoder, without them, and `chat_render`
  puts them back (`tests/fixtures/chat_render/deepseek_v32_tools.json`, from
  the checkpoint's own encoder).
* `thinking` / `reasoning_effort` reach DeepSeek V3.2 / V4 / V4.1 and Kimi-K3
  as ATOM resolves them; a Jinja-rendered model (Qwen3, ...) takes its switch through
  `chat_template_kwargs`. `reasoning_effort` is a string in the mesh's typed
  request, so an integer budget goes through `thinking.effort`.
* The mesh's typed request refuses what the OpenAI server accepts: an
  integer `reasoning_effort`, `top_k: 0`, a tool without `parameters`.
* Kimi-K3 output parsing: a reply that skips the think channel is read as
  reasoning with no content; a literal `<|open|>think<|sep|>` inside the
  answer re-enters reasoning; a thinking-off reply over 64 KiB keeps
  `<|close|>response<|sep|>` in its content.
* `/health` is the router's liveness, not the engine's (P1).
* A chat's stop strings end the output where their ids match, in the
  reasoning too, and stay in the text; the OpenAI server's chat, Messages and
  Responses routes match them on the answer's text before its first tool
  call, and cut them off (a stop holding a special token still goes to the
  engine).

## Moving to B

Only the backend changes. `events.rs` and the router know nothing of Python:
a dispatcher that sends `engine_v1` `SubmitBatch` to the EngineCores
(`atom/mesh/src/atom_engine`) turns their stream and completion frames into
`SeqEvent`s, aborts through an `engine_v1` abort frame (`Aborter`), and
replaces `BridgeDispatcher`. What then has to move from Python into Rust is
what `TokenBridge` delegates today: `SamplingParams` validation, the context
and pool checks, stop strings to token sequences, the prompt hash chain, and
CoreManager's DP routing.
