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
(media) is refused, not dropped (see Status).

Two ways to do it were weighed:

| | A: Rust -> LLMEngine / CoreManager (this page) | B: Rust -> EngineCore (`engine_v1`) |
|---|---|---|
| Python on the data path | one admission per request (`Sequence`, pickle), one output pass per step | none |
| CoreManager's features (DP router, prefix_spread / share_cache, session affinity, back-pressure, PP, multi-node, metrics) | all of them, unchanged, P/D's `kv_transfer_params` and structured output included | re-implemented in Rust, or refused |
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
* **Errors as the OpenAI server writes them.** A `ValueError` from Python
  (sampling values, `max_tokens` over the deployment cap) is a 400, a
  `ContextLengthError` (a context or KV pool overflow) a 400 with OpenAI's
  `context_length_exceeded` code; anything else is a 500. On
  `/v1/chat/completions` and `/v1/completions` every error the router answers
  itself is written in the OpenAI server's envelope, `{"error": {"message",
  "type": "invalid_request_error" | "internal_server_error", "code": <status>
  | "context_length_exceeded"}}` (`RouterTrait::format_local_error`); other
  routes keep the mesh's.
* **Admission as the OpenAI server's.** `TokenBridge` builds `SamplingParams`
  with the same defaults (`protocol.py`), caps `max_tokens` by
  `deployment_metadata`, shrinks a defaulted `max_tokens` to the context left
  and refuses what `_validate_context_length` / `_validate_pool_capacity`
  refuse. These are copies of the OpenAI server's admission for now; a later
  PR moves that admission out of FastAPI so the OpenAI routes, the gRPC
  servicer (#3673) and `TokenBridge` call one implementation.
* **Output read as the OpenAI server reads it** (`pipeline::AtomOutput`).
  Stop strings go to the engine, which ends the output where their ids
  match; like the OpenAI server, the text is not cut at them again. The
  model's end-of-sequence ids are left out of the text (the tiktoken
  decoder ignores `skip_special_tokens`).
* **One model.** The router loads the model's tokenizer (`--model-path` is
  added unless `--model-path` / `--tokenizer-path` is given) under the served
  model name, and prepares every request for it whatever `model` the client
  sent, as the OpenAI server does.
* **Parsers as ATOM picks them.** The launcher reads the tool-call format and
  the reasoning dialect off the model as ATOM's server does and hands the
  router the same choice (`--tool-call-parser`, `--reasoning-parser`, in the
  router's names: `MESH_TOOL_CALL_PARSERS`), unless the launch named one. A
  prompt that ends by opening a channel (`<think>`, K3's think or response)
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
| `atom/entrypoints/atomesh/token_bridge.py` | `TokenBridge`: `submit_batch`, `abort`, `is_healthy`, `metrics`, `engine_route`, the step flush and the per-request series; `ChatFormat` (the encoder's output cap, the tool-call format, the output's grammar: `hold_output`, a Jinja template's reasoning switch) |
| `atom/mesh/src/routers/prepare/chat_render.rs` | `render_chat`: every chat's prompt and token ids; `ChatControls` (DeepSeek-V3.2, V4, V4.1, Kimi-K3 / K3.1) |
| `atom/entrypoints/atomesh/server.py` | builds the bridge, picks the router's parsers, hands both to `launch_mesh` |
| `atom/mesh/src/routers/atom_bridge/mod.rs` | `AtomBridgeRouter` (`RouterTrait`), `AtomBridgeRuntime`, the one-engine planner |
| `atom/mesh/src/routers/atom_bridge/events.rs` | backend-neutral: `EventRegistry`, `SeqEventSource` (events -> `TokenChunk`), `Admission` |
| `atom/mesh/src/routers/atom_bridge/responses.rs` | `/v1/responses`: a request as the chat the bridge serves, the chat's reply as the Responses object or event stream |
| `atom/mesh/src/routers/atom_bridge/chat_reply.rs` | a chat's reply read back for another API: its usage, its SSE rewritten as that API's events |
| `atom/mesh/src/routers/atom_bridge/messages.rs` | `/v1/messages`: a message as the chat the bridge serves, the chat's reply as Anthropic's message or event stream |
| `atom/mesh/src/routers/atom_bridge/py_bridge.rs` | `StepSink` (PyO3), `BridgeDispatcher`, what a request may carry (`BridgeRequest`) |
| `atom/mesh/src/python.rs` | `launch_mesh(token_bridge=..., served_model_name=..., default_chat_template_kwargs=...)`, exports `StepSink` |
| `atom/mesh/src/reasoning/` | reasoning parsers the `reasoning-parser` crate lacks (`kimi_k3`) |

The router is the gRPC router's pipeline (`routers/grpc/pipeline.rs`) with
its `Dispatcher` and planner injected, so prepare and render are the code the
mesh's gRPC routing already runs.

## Status

### Implemented

* `/v1/chat/completions`, `/v1/completions`, `/generate`, streaming and not.
* `/v1/messages` (Anthropic), streaming and not, as `serving_anthropic.py`
  and the OpenAI server's route serve it: the message becomes a chat
  (system blocks, text / thinking / tool_use / tool_result blocks, tool
  results ahead of the text sent with them, mid-conversation system messages
  folded into user turns where the template cannot take them
  (`template_takes_mid_system`), tools, `tool_choice: none`, `stop_sequences`,
  sampling falling back on the model's `generation_config`), `thinking`
  answered in the prompt (the template's switch, `resolve_reasoning_toggle`,
  or the encoder's `thinking`; V4.1's `output_config.effort`) and reasoning
  withheld unless asked for; the reply as thinking, text and tool_use blocks
  (a tool_use block opened when its arguments arrive, a final text block
  where no tool was called), `stop_reason` (`max_tokens` over `tool_use` over
  `stop_sequence` / `end_turn`, read off the engine's own reason, which the
  chat's `stop` folds away: `Returned::leave_reason`), usage with
  `cache_read_input_tokens`, pings in place of withheld reasoning, errors in
  Anthropic's shape. What the chat route refuses (images; regex and EBNF
  grammars) is refused here too.
* `/v1/responses`, streaming and not, as `serving_responses.py` and the
  OpenAI server's route serve it, not as the mesh's own Responses
  (`routers/openai/responses`, the gRPC routers'): the request is read as
  loosely as there (Codex's history: items without `id`, `call_id` as the
  call's id, assistant `output_text`, reasoning summaries and text,
  `developer` as user, unknown items skipped, built-in tools left out,
  any `reasoning.effort` as `thinking_effort`, `stop`, `top_k`, sampling
  falling back on `generation_config`) and served as a chat; the reply comes
  back with the OpenAI server's items, ids, `status` (`incomplete` with
  `incomplete_details` at the length cap, `failed` with an `error`, the
  engine's `aborted`, `rejected` or `unschedulable: ...` included, read off
  `Returned::leave_reason`), usage
  (`input_tokens_details.cached_tokens`), echoed request fields, and its
  event sequence (reasoning items with `response.reasoning_text.*`, message
  and function_call items added, streamed and done in turn, a
  `response.completed` / `incomplete` / `failed` terminal, no `[DONE]`). As
  there, nothing is stored: `previous_response_id`, `conversation` and
  `background` are refused (`unsupported_parameter`), `store` echoes
  `false`, and `GET` / `DELETE` / `cancel` / `input_items` of a response
  answer 404. Codex's `custom`, `namespace` and `tool_search` tools and
  their items, which the OpenAI server rewrites into function calls, are
  refused; `text.format` holds the reply to its schema as a chat's
  `response_format` does.
* `/beta/chat/completions` and `/beta/completions`, DeepSeek's beta contract
  as the OpenAI server serves it (`prefix_completion.py`, `fim.py`): a chat
  whose last message is an assistant message with `prefix: true` is rendered
  without it and continued by its text (`prepare/prefix_completion.rs`), for
  Jinja templates and ATOM's encoders alike -- in thinking mode its
  `reasoning_content` continues the chain of thought and its `content`
  closes it first (and opens Kimi-K3's answer channel), and a reply that
  continues the answer is read as answer only; a completion's `suffix` is
  written into the model's fill-in-the-middle prompt with the markers
  `resolve_fim_format` finds (`TokenBridge.fim_markers`). Refused as there:
  a misplaced or malformed prefix, a prefix on a decode leg, `echo` with a
  `suffix`, a model without FIM markers, an assistant prefix with a
  `response_format` (its grammar would start a fresh object after the
  prefix); strict function tools (only `/beta` holds them to their schemas,
  which `TokenBridge.hold_output` does not yet); and, here only, an
  assistant prefix on a template that begins inside reasoning without an
  opener (`model_starts_in_reasoning`), where the reply's channel is not
  read off the prompt.
  Other routers answer the `/beta` paths with a 404.
* `/v1/models`, `/get_model_info`, `/get_server_info`; `/health_generate`
  reports `CoreManager.is_healthy()`.
* `/health` and `/readiness` as the OpenAI server's `/health`: `{"status":
  "ok"}` once the router has the model's tokenizer (it loads in the
  background, and until then no request can be prepared) and
  `CoreManager.is_healthy()`, else 503 with the reason as `detail`.
  `/liveness` stays the router process's own.
* `/start_profile`, `/stop_profile`, `/debug/mtp_stats` and
  `/debug/cache_stats` through the bridge (`TokenBridge.engine_route`), with
  the OpenAI server's bodies and statuses: a failure is a 500 with its
  `detail` (`Failed to start profiling: ...`).
* `/metrics` with the OpenAI server's series under the same names (see
  [Metrics](#metrics)).
* Sampling: `temperature`, `top_p`, `top_k`, `max_tokens`, `stop`,
  `ignore_eos`, `n` (greedy sampling collapses it to 1, as on the OpenAI
  server). A streamed chat with `n > 1` writes each sibling's deltas under
  its `index` as they come and every finish once all have ended, as
  `stream_chat_response_fanout` does (`SeqEventSource` names each chunk's
  sibling, `TokenSource::choice_index`). Penalties and `min_p` are ignored, as the OpenAI
  server ignores them.
* `data_parallel_rank` in the body, `--default-chat-template-kwargs` under a
  request's `chat_template_kwargs`.
* A P/D leg behind the Atomesh router (`--pd-disaggregation --backend atom`),
  on `/v1/chat/completions` and `/v1/completions`, legacy and chunked, as the
  OpenAI server serves it: `kv_transfer_params` reach `preprocess_fanout`
  (refused as `_validate_kv_transfer_params` refuses them, from
  `openai/pd_handoff.py`, which both frontends call); a decode submits the
  prompt its prefill ran in place of its own render, and its reply's
  channel is the opener those ids end on (`prompt_ids_opener`, as
  `prompt_tokens_start_in_reasoning` reads it): the ids sent top-level (`prompt_token_ids`, a chat's
  `prompt_token_ids_b64` under `ATOM_PROMPT_IDS_B64`, as the router's
  concurrent and chunked relays send them) or in
  `kv_transfer_params.prompt_token_ids`, resolved as
  `resolve_prompt_token_ids` resolves them (two forms that disagree are a
  400; any request may send them, P/D or not); a prefill's response
  carries its `kv_transfer_params_output` as `kv_transfer_params`, and with
  `return_token_ids` its `prompt_token_ids`; `/kv_transfer_info` and
  `/server_info` answer the router's registration and dp-aware discovery.
  A P/D leg with `n > 1` (sampled; greedy collapses it to 1) is refused: each
  sibling would hold a transfer of its own and the response names one
  handoff (the OpenAI server answers it with one, leaving the others' KV
  waiting). A prefill leg is served without streaming (the router never streams one),
  and `/generate` takes no P/D request: its response, a list, has no place
  for the handoff.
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
* Jinja-rendered models (Qwen3, MiniMax, ...) take `thinking` /
  `reasoning_effort` as `_chat_completions` hands them over under the chat
  rules: on or off under the template's own switch, which `TokenBridge`
  finds at startup as the OpenAI server does (`resolve_reasoning_toggle`:
  `enable_thinking` for Qwen3, `thinking_mode` for MiniMax-M3), a named
  effort or budget as `thinking_effort`, and a string `tool_choice` as a
  template kwarg (`chat_render::apply_template_controls`). The request's
  `reasoning_effort` no longer reaches the template as it is, as on the
  OpenAI server.
* Logprobs: a chat's `logprobs` / `top_logprobs` reach `SamplingParams` and
  are refused where the OpenAI server refuses them (`validate_logprob_options`:
  P/D, RapidServe, forced acceptance; a tokenizer `TokenBytes` cannot read).
  The engine's records come back with each step and are written as
  `logprobs.py` writes them (`render/atom_logprobs.rs`): per visible field
  (`content`, `reasoning_content`), each token's own bytes, special tokens
  left out, a token past rank 20 at -9999. `/generate`'s `return_logprob`
  returns `output_token_logprobs`; a completion's `logprobs` is ignored, as
  the OpenAI server's completion request ignores it.
* Usage with `cached_tokens` (the engine's prefix-cache hit); a chat's also
  with `prompt_tokens_details.cached_tokens` and, not streamed, `ttft_s` /
  `tpot_s` / `latency_s` (`num_choices` past one), timed as `api_server.py`
  times them (`render/atom_usage.rs`); a completion's, not streamed, with
  `ttft_s` / `tpot_s` / `latency_s` (`num_choices` past one) as
  `serving_completion.py` writes them. A completion is rendered as a generate
  and re-wrapped, so its timing rides the generate's response as an
  extension, leaving `/generate`'s own body as it was.
* Structured output as `_chat_completions` holds it (`ChatFormat.hold_output`,
  over `apply_structured_output` / `apply_tool_call_grammar`, the blocking
  halves of `configure_request` / `configure_tool_call_grammar`): a chat's
  `response_format` (`json_object`, `json_schema`) to its schema after the
  reasoning the prompt opened, its refusals included (no backend, PP, P/D,
  stop strings, a framed reasoning channel; a template that begins inside
  reasoning does not where the merged kwargs switch it off, as
  `reasoning_channel` reads them); a `/generate`'s `json_schema` from the
  first token (a completion's `json_schema`, `regex` and `ebnf` are ignored,
  as the OpenAI server's completion request ignores them); otherwise
  Kimi-K3's tool calls to their
  schemas (`SamplingParams.structured_tool_format`, with
  `ATOM_TOOL_CALL_GRAMMAR` and the backend). The router carries the fields
  the shared prepare step drops in `RequestExtras` (a chat's body, a
  `json_schema`); the encoder templates get `response_format` as ATOM's
  server gives it. An engine `structured_output_error` fails the request.
  Preparing a grammar and binding it wait on the workers, which the OpenAI
  server runs off its event loop: here a request that may be held (a chat
  `TokenBridge` reads, a `json_schema`) is submitted alone on a thread of
  its own rather than on the batched submit thread, and its sequences are
  bound (`CoreManager.bind_structured`) outside the bridge's engine lock,
  so neither other requests' submits nor aborts wait on them.
* Client disconnect aborts the request.

Refused with a 400 until they are built: image, video or audio content
(the engine is handed token ids only, so it would be dropped silently),
P/D over `/generate` (`kv_transfer_params`, or its bootstrap fields),
streaming a completion or `/generate` with `n > 1`, prompt logprobs (`logprob_start_len`,
`token_ids_logprob`) and `/generate`'s `top_logprobs_num`,
`stop_token_ids`, `regex` and `ebnf` (the engine holds output to a JSON
Schema only), `return_hidden_states`, and an empty prompt.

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
and a refusal failing alone, the per-step push, abort, a lost step, the rendered prompt's encoding, session
affinity, the output held to a grammar, logprob refusals, the engine routes, the per-request
series, `/metrics`); `atom_bridge/mod.rs` (`/health`, `/metrics` and an
engine route against a Python bridge); `chat_render.rs` (a Jinja chat's
controls); `render/tests.rs` (a completion's usage); `events.rs` (a request's steps as its
`TokenChunk` stream, siblings in index order, streamed
siblings through the chat render, the abort on either side of the
submit, the finish-reason mapping, an engine end that fails the request);
`py_bridge.rs` (the prompt hash chain is Python's);
`render/atom_logprobs.rs` (a chat's logprobs per field); `reasoning/kimi_k3.rs` (the K3 channels);
`render/chat_aggregator.rs` (`split_reasoning`); `messages.rs` and
`responses.rs` (a request as its chat, a chat reply and stream as the API's);
`prepare/prefix_completion.rs` (taking and continuing a prefix); the rest end
to end on a GPU.

### Not yet

| Phase | Work |
|---|---|
| P2 | streaming a completion with `n > 1` (the completion and generate renders write one choice) |
| P3 | Codex's `custom`, `namespace` and `tool_search` tools on `/v1/responses` (`normalize_codex_request` and its restore), refused until then |
| P4 | multimodal (images to `preprocess_fanout(multimodal_data=...)`), and its P/D handoff (`cache_seed`, `mrope_position_delta`); a decode that skips its render where it is handed its prefill's ids |

Each model served this way is checked against the OpenAI server: the prompt
tokens (`atom/mesh/scripts/atom_token_parity.py`, #3596), the SSE and JSON of
every endpoint, GSM8K, and a concurrency sweep.

### Known differences from the Python standalone service

* Chat rendering (Jinja models) and all output parsing are the mesh's
  (`routers/prepare`, `reasoning_parser`, `tool_parser`), not ATOM's Python
  ones; a model whose template or parser differs between the two can render
  or parse differently.
* Streaming a completion with `n > 1` is refused; the Python service and the
  OpenAI server stream it.
* In a streamed chat with `n > 1`, an engine `logprob_error` on one sibling
  fails the whole request (`SeqEventSource::step`); the OpenAI server ends
  only that sibling with an error frame and streams the others on.
* P/D legs are served as the OpenAI server serves them; the Python service
  served them as plain requests.
* Structured output: the OpenAI server also checks a finished reply against
  its schema (`validate_output`) and fails one that does not match; here the
  grammar alone holds it. Its reasoning parser reads a held answer literally
  (`structured_response_channel`); the mesh's does not. Its chat and
  completion requests ignore `regex` / `ebnf` (and a completion's
  `json_schema`); here those are refused, or held. A Jinja template is not
  handed `response_format` among its kwargs, as ATOM's server hands it.
* `/v1/completions` requires `model` in the body, as the mesh's typed
  request does.
* A body the typed request cannot read is a 400, with serde's message; the
  OpenAI server's is a 422 naming each field pydantic refused. An error
  after a stream has started is written as the mesh's renders write it
  (`{"error": {"message", "type"}}`, then `[DONE]`); the OpenAI server writes
  a `logprob_error` frame, and ends the stream on any other.
* DeepSeek V3.2 / V4 render a history tool call's arguments as the JSON
  string their checkpoints' encoders take, on both sides: ATOM's adapter for
  these encoders (`preserve_tool_call_arguments`) hands them over undecoded.
* DeepSeek-V3.2's tools block renders as the checkpoint's `encoding_dsv32.py`
  writes it, blank lines between its paragraphs: llm-tokenizer's port writes
  the serving engines' copy of the encoder, without them, and `chat_render`
  puts them back (`tests/fixtures/chat_render/deepseek_v32_tools.json`, from
  the checkpoint's own encoder).
* `reasoning_effort` is a string in the mesh's typed request, so an integer
  budget goes through `thinking.effort`.
* The mesh's typed request refuses what the OpenAI server accepts: an
  integer `reasoning_effort`, `top_k: 0`, a tool without `parameters`.
* `/metrics`: see [Metrics](#metrics) for what is timed differently.
* Kimi-K3 output parsing: a reply that skips the think channel is read as
  reasoning with no content; a literal `<|open|>think<|sep|>` inside the
  answer re-enters reasoning; a thinking-off reply over 64 KiB keeps
  `<|close|>response<|sep|>` in its content.
* A chat's logprobs: the OpenAI server follows each byte through its
  parsers; the mesh's parsers do not say where their text came from, so a
  field's text claims the tokens it is found in, searching on from the last
  claim. Text a parser rewrites (a tool call) claims nothing on either side;
  text it inserts, or a delta whose text the reply does not hold as bytes (a
  replacement character), claims nothing here. A streamed delta's logprobs
  go out with it, not held back while the tool parser holds earlier text.
* `/v1/responses`: Codex's `custom`, `namespace` and `tool_search` tools are
  refused (the OpenAI server rewrites them into function calls and back);
  output items come in the order reasoning, message, function_call, not the
  order the model wrote them; a response without `max_output_tokens` takes
  the bridge's default (8192, fitted to the context) rather than 4096; the
  error body is the mesh's (`code` a string). The mesh's own Responses,
  which the gRPC routers serve, still differs from the OpenAI server in what
  this one fixes (strict typed request, stored state, no reasoning events,
  `text` parts, an always-`completed` terminal and `[DONE]`), and is left
  as it is.
* `/beta/completions` takes what `/v1/completions` takes on this router:
  `echo` is refused, `max_tokens: 0` is not answered with the prompt alone,
  and `stream_options.include_usage` is not written as DeepSeek's contract
  writes it (usage on every chunk). An assistant prefix's
  continuation is read as answer by leaving the reasoning parser out, so a
  model whose answer has framing of its own other than Kimi-K3's keeps it.
* `/v1/messages`: a reply's blocks come in the order thinking, text, tool_use
  (the chat's fields), not the order the model wrote them; `message_start`
  names the prompt's tokens without the prefix-cache hit, which
  `message_delta`'s usage then adds (with `input_tokens` and
  `cache_read_input_tokens`); `tool_choice: none` leaves a call the model
  writes anyway in the text, where the OpenAI server's parser drops it; a
  message without `max_tokens` takes the bridge's default (8192, fitted to
  the context) rather than 4096; an over-long prompt is refused in the
  bridge's words, not Anthropic's `prompt is too long`.

## Metrics

`GET /metrics` on the router's port answers what the OpenAI server's does,
then the router's own series:

* **The engine's and the process's series** are rendered by the same
  `AtomMetricsExporter` instance the OpenAI server builds
  (`api_server._metrics_exporter`, so the same names, help and
  `PROMETHEUS_MULTIPROC_DIR` handling), through `TokenBridge.metrics`. Its
  engine snapshot (`get_metrics_statistics`, a local read of what the
  EngineCores push) is taken as the scrape comes rather than every
  `ATOM_METRICS_UPDATE_INTERVAL_S`, so `atom:metrics_last_refresh_timestamp_seconds`
  is the scrape's time; a failed read counts in `atom:metrics_refresh_errors`
  and the previous snapshot is served.
* **The per-request series** (`atom:time_to_first_token_seconds{streaming}`,
  `atom:inter_token_latency_seconds`) are the OpenAI server's own
  instruments (`RequestMetrics`, `StreamMetrics`), recorded by `TokenBridge`
  in the step callback it already runs per sequence: time to first token
  once a request, from its arrival at the router (Rust hands `submit` the
  seconds since, `seconds_since_arrival`), and for a streamed request the
  interval between its steps over their token count, the first step
  excluded (`StreamDeliveryTiming`). Recording them in Rust instead would
  need a second exposition of the same families, kept in step with Python's
  buckets and help by hand; this way there is one registry.
* **The router's own series** (`mesh_*`) follow, as this port served them
  before; the Prometheus port (`--prometheus-port`) still serves them alone.

What reads differently from the OpenAI server: a step is timed as it leaves
for Rust, before Rust detokenizes, parses and writes it, so a streamed time
to first token does not wait for the first SSE frame with text (a token the
parser holds, such as a tool-call opener, counts here); the time runs from
the router taking the request, after the body is read and parsed;
`atom:stream_longest_silence_seconds` reads 0, since no Python stream
dispatcher runs (Rust writes the SSE).

## Moving to B

Only the backend changes. `events.rs` and the router know nothing of Python:
a dispatcher that sends `engine_v1` `SubmitBatch` to the EngineCores
(`atom/mesh/src/atom_engine`) turns their stream and completion frames into
`SeqEvent`s, aborts through an `engine_v1` abort frame (`Aborter`), and
replaces `BridgeDispatcher`. What then has to move from Python into Rust is
what `TokenBridge` delegates today: `SamplingParams` validation, the context
and pool checks, stop strings to token sequences, the prompt hash chain, and
CoreManager's DP routing.
