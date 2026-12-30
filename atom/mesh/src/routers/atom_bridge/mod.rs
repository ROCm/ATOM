//! `AtomBridgeRouter`: ATOM standalone with the OpenAI API served by Rust.
//!
//! The gRPC router's pipeline end to end -- prepare (chat template,
//! tokenize), dispatch, render (detokenize, reasoning and tool parsers, SSE)
//! -- with the engine behind `Dispatcher` being ATOM's own LLMEngine, reached
//! through the token bridge (`py_bridge`). The request-level parts here and
//! in `events` know nothing of Python; a dispatcher that speaks to the
//! EngineCores directly can take `BridgeDispatcher`'s place.
//!
//! Python starts it from `atom/entrypoints/atomesh/server.py` with
//! `USE_ATOMESH_ENTRYPOINTS=1`; see `docs/atomesh_rust_frontend.md`.
//!
//! It serves a P/D leg behind the Atomesh router as the OpenAI server does:
//! a chat's or completion's `kv_transfer_params` go to the engine, a decode
//! submits the prompt its prefill ran, and the response carries a prefill's
//! handoff back (`Returned`); `kv_transfer_info` / `server_info` /
//! `kv_event_sources` answer the router's registration.

pub(crate) mod events;
pub mod py_bridge;

use std::sync::Arc;

use async_trait::async_trait;
use axum::{
    body::Body,
    extract::Request,
    http::{header, HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use pyo3::prelude::*;
use serde_json::{json, Map, Value};

use self::{
    events::{EventRegistry, Returned},
    py_bridge::BridgeDispatcher,
};
use crate::{
    app_context::AppContext,
    core::{
        model_profile::ModelProfile,
        placement::{
            traits::PdPlanner,
            types::{PlacementError, PlacementPlan, RequestDescriptor},
        },
        BasicWorkerBuilder, Worker,
    },
    observability::metrics::metrics_labels,
    protocols::{
        chat::ChatCompletionRequest,
        common::{ResponseFormat, ToolChoice, ToolChoiceValue},
        completion::CompletionRequest,
        generate::GenerateRequest,
    },
    routers::{
        atom_worker::{session_ids, unserved},
        comm::error::{self, IngressError},
        grpc::{
            completion_adapter::{
                completion_to_generate, wrap_generate_response_as_completion,
                wrap_streaming_generate_as_completion,
            },
            pipeline::Pipeline,
        },
        ingress::InferenceEnvelope,
        prepare::inference::ParsedInference,
        RouterTrait,
    },
};

/// What Python hands Rust at launch: its `TokenBridge`, the sink that bridge
/// pushes engine steps into, and the name the model is served as (which is
/// also the name its tokenizer is registered under).
pub struct AtomBridgeRuntime {
    pub(crate) bridge: Arc<Py<PyAny>>,
    pub(crate) registry: Arc<EventRegistry>,
    pub served_model_name: String,
    /// `--default-chat-template-kwargs`: under every chat request's own.
    pub(crate) default_chat_template_kwargs: Map<String, Value>,
    /// The bridge checks a chat's tool calls against the grammar the OpenAI
    /// server would hold them to (`TokenBridge.checks_tool_call_grammar`),
    /// and so takes the chat's body.
    pub(crate) checks_tool_call_grammar: bool,
    /// Every id that ends the model's output (`TokenBridge.end_token_ids`).
    pub(crate) end_token_ids: Vec<u32>,
    /// The markers a prompt that opens reasoning ends on, any dialect's
    /// (`TokenBridge.reasoning_open_markers`): a reply is read after the one
    /// its prompt ends on, rendered here or sent as ids.
    pub(crate) reasoning_open_markers: Vec<String>,
    /// Tokens per block of the prompt hash chain submitted with each prompt
    /// (`TokenBridge.prompt_hash_block_size`); 0, none.
    pub(crate) prompt_hash_block_size: usize,
}

impl AtomBridgeRuntime {
    /// `bridge.sink` must be the `StepSink` the bridge pushes into;
    /// `default_chat_template_kwargs` is a JSON object, or empty.
    pub fn from_bridge(
        bridge: Bound<'_, PyAny>,
        served_model_name: String,
        default_chat_template_kwargs: Option<&str>,
    ) -> PyResult<Self> {
        let sink = bridge.getattr("sink")?;
        let sink: PyRef<'_, py_bridge::StepSink> = sink.extract()?;
        let registry = Arc::clone(&sink.registry);
        let checks_tool_call_grammar = bridge
            .getattr("checks_tool_call_grammar")?
            .extract::<bool>()?;
        let end_token_ids = bridge.getattr("end_token_ids")?.extract::<Vec<u32>>()?;
        let reasoning_open_markers = bridge
            .getattr("reasoning_open_markers")?
            .extract::<Vec<String>>()?;
        let prompt_hash_block_size = bridge
            .getattr("prompt_hash_block_size")?
            .extract::<usize>()?;
        let default_chat_template_kwargs = match default_chat_template_kwargs {
            None | Some("") => Map::new(),
            Some(raw) => serde_json::from_str(raw).map_err(|e| {
                pyo3::exceptions::PyValueError::new_err(format!(
                    "default_chat_template_kwargs must be a JSON object: {e}"
                ))
            })?,
        };
        Ok(Self {
            bridge: Arc::new(bridge.unbind()),
            registry,
            served_model_name,
            default_chat_template_kwargs,
            checks_tool_call_grammar,
            end_token_ids,
            reasoning_open_markers,
            prompt_hash_block_size,
        })
    }

    /// What the bridge's `method` answers, which is JSON: what the Atomesh
    /// router reads of this worker as it registers it.
    async fn read(&self, method: &'static str) -> Result<Value, String> {
        let bridge = Arc::clone(&self.bridge);
        let read = tokio::task::spawn_blocking(move || {
            Python::attach(|py| bridge.bind(py).call_method0(method)?.extract::<String>())
        })
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
        serde_json::from_str(&read).map_err(|e| e.to_string())
    }

    /// `GET /kv_transfer_info`, as the OpenAI server answers it
    /// (`pd_handoff.kv_transfer_info`): the engine's P/D role, its TP and DP
    /// sizes, and a chunked prefill's endpoint.
    async fn kv_transfer_info(&self) -> Result<Value, String> {
        self.read("kv_transfer_info").await
    }
}

fn answered(read: Result<Value, String>) -> Response {
    match read {
        Ok(read) => Json(read).into_response(),
        Err(e) => (StatusCode::SERVICE_UNAVAILABLE, e).into_response(),
    }
}

/// `GET /kv_transfer_info`.
pub(crate) async fn kv_transfer_info(runtime: &AtomBridgeRuntime) -> Response {
    answered(runtime.kv_transfer_info().await)
}

/// `GET /kv_event_sources`, as the OpenAI server answers it
/// (`CoreManager.kv_event_sources`): where each DP rank publishes its KV
/// events, and the Store and shared pool it reports, for the router's
/// `--kv-events` to follow the ranks it registers. Empty with events off.
pub(crate) async fn kv_event_sources(runtime: &AtomBridgeRuntime) -> Response {
    answered(runtime.read("kv_event_sources").await)
}

/// `GET /server_info`, as the OpenAI server answers it: the router's
/// dp-aware discovery reads `dp_size` here.
pub(crate) async fn server_info(runtime: &AtomBridgeRuntime) -> Response {
    match runtime.kv_transfer_info().await {
        Ok(info) => Json(json!({
            "model_id": runtime.served_model_name,
            "served_model_name": runtime.served_model_name,
            "tp_size": info["tp_size"],
            "dp_size": info["dp_size"],
        }))
        .into_response(),
        Err(e) => (StatusCode::SERVICE_UNAVAILABLE, e).into_response(),
    }
}

/// The keys `RequestExtras::read` looks for, as they appear in a JSON body:
/// a body naming none of them is not parsed again.
const RAW_KEYS: [&[u8]; 4] = [
    b"\"data_parallel_rank\"",
    b"\"kv_transfer_params\"",
    b"\"return_token_ids\"",
    // `prompt_token_ids` and `prompt_token_ids_b64` alike.
    b"\"prompt_token_ids",
];

/// The prompt ids the request in hand was sent (`RequestExtras`), which run
/// in place of its render; None outside a bridge request.
pub(crate) fn sent_prompt_token_ids() -> Option<Arc<Vec<u32>>> {
    REQUEST_EXTRAS
        .try_with(|extras| extras.prompt_token_ids.clone())
        .ok()
        .flatten()
}

tokio::task_local! {
    /// What a request carries besides its typed body, for the dispatcher.
    /// Set around each request's pipeline, which dispatches on the same task.
    pub(crate) static REQUEST_EXTRAS: RequestExtras;
}

/// Request fields the typed chat and completion bodies drop.
#[derive(Debug, Clone, Default)]
pub(crate) struct RequestExtras {
    /// The DP rank a router pinned the request to; CoreManager checks it.
    pub data_parallel_rank: Option<i64>,
    /// A chat's `tool_choice: "required"` with tools: the engine holds its
    /// output to the tool-call channel where the format defines one.
    pub tool_choice_required: bool,
    /// The request's DP session and its parent, from the same headers the
    /// OpenAI server reads (`_get_dp_session_affinity_ids`). CoreManager
    /// routes on them only with `ATOM_DP_SESSION_AFFINITY`, which Python
    /// checks.
    pub dp_session_id: Option<String>,
    pub dp_parent_session_id: Option<String>,
    /// A chat's body as the client sent it, for a model that renders with an
    /// encoder of its own (`chat_render`): the typed request drops fields the
    /// encoder reads (`thinking`, a system message's `tools`, a tool message's
    /// `name`) and normalizes others (`tool_choice`).
    pub chat_body: Option<Arc<Map<String, Value>>>,
    /// The chat's body as JSON, for `TokenBridge.submit_batch` to check its tool
    /// calls against the grammar (`checks_tool_call_grammar`).
    pub chat_json: Option<String>,
    /// A P/D leg's `kv_transfer_params` as JSON, for `TokenBridge.submit_batch`,
    /// without the prompt ids a prefill handed its decode (`prompt_token_ids`).
    pub kv_transfer_params: Option<String>,
    /// The prompt ids the request was sent (`prompt_token_ids`,
    /// `prompt_token_ids_b64`, or a decode leg's prefill's in
    /// `kv_transfer_params`), submitted in place of its own render, as the
    /// OpenAI server does (`resolve_prompt_token_ids`).
    pub prompt_token_ids: Option<Arc<Vec<u32>>>,
    /// What the response carries back besides its render.
    pub returned: Option<Arc<Returned>>,
}

impl RequestExtras {
    pub(crate) fn current() -> Self {
        REQUEST_EXTRAS.try_with(Clone::clone).unwrap_or_default()
    }

    /// The extras of a request: its session headers, and the body fields the
    /// typed request drops -- a chat's whole body with `keeps_chat_body`, a
    /// P/D leg's `kv_transfer_params`. A `/generate` P/D request is refused:
    /// its response (a list) has no place for a prefill's handoff, and served
    /// plainly its peer waits for nothing.
    fn read(request: &InferenceEnvelope, keeps_chat_body: bool) -> Result<Self, Response> {
        let (dp_session_id, dp_parent_session_id) = session_ids(&request.headers);
        let mut extras = Self {
            dp_session_id,
            dp_parent_session_id,
            ..Self::default()
        };
        if let ParsedInference::Generate(body) = &request.parsed {
            if requests_pd_bootstrap(body) {
                return Err(pd_refused());
            }
            extras.data_parallel_rank = body.data_parallel_rank.map(i64::from);
        }
        let keeps_chat_body = keeps_chat_body && matches!(request.parsed, ParsedInference::Chat(_));
        if !keeps_chat_body
            && !RAW_KEYS
                .iter()
                .any(|key| memchr::memmem::find(&request.body, key).is_some())
        {
            return Ok(extras);
        }
        let raw = serde_json::from_slice::<Map<String, Value>>(&request.body)
            .map_err(|e| error::bad_request("invalid_request", e.to_string()))?;
        let field = |name: &str| raw.get(name).filter(|v| !v.is_null());
        let mut from_kv = None;
        let (mut prefill_leg, mut sent_as_b64) = (false, false);
        if let Some(sent) = field("kv_transfer_params") {
            if matches!(request.parsed, ParsedInference::Generate(_)) {
                return Err(pd_refused());
            }
            let mut params = sent.as_object().cloned().ok_or_else(|| {
                error::bad_request("invalid_request", "kv_transfer_params must be an object")
            })?;
            if let Some(ids) = params.remove("prompt_token_ids").filter(|v| !v.is_null()) {
                from_kv = Some(prompt_token_ids(&ids, KV_PROMPT_TOKEN_IDS)?);
            }
            prefill_leg = params.get("do_remote_decode") == Some(&Value::Bool(true));
            // Its handoff goes in the response body, which a stream has not.
            if prefill_leg && field("stream") == Some(&Value::Bool(true)) {
                return Err(error::bad_request(
                    "invalid_request",
                    "a prefill leg (do_remote_decode) is served without streaming",
                ));
            }
            extras.kv_transfer_params = Some(Value::Object(params).to_string());
        }
        // The OpenAI server's routes, whose fields these are; `/generate` has neither.
        let openai = matches!(
            request.parsed,
            ParsedInference::Chat(_) | ParsedInference::Completion(_)
        );
        if openai {
            let chat = matches!(request.parsed, ParsedInference::Chat(_));
            let encoded = field("prompt_token_ids_b64").filter(|_| chat && prompt_ids_b64_read());
            sent_as_b64 = encoded.is_some();
            extras.prompt_token_ids =
                resolve_prompt_token_ids(field("prompt_token_ids"), encoded, from_kv)?
                    .map(Arc::new);
        }
        let asks_token_ids = openai && field("return_token_ids") == Some(&Value::Bool(true));
        // As the OpenAI server's `_validate_return_token_ids`: refused, where
        // `attach` would leave the stream without them and say nothing.
        if asks_token_ids && field("stream") == Some(&Value::Bool(true)) {
            return Err(error::bad_request(
                "invalid_request",
                "return_token_ids is not supported with stream=true; the ids are returned on \
                 the response body, which a stream does not have",
            ));
        }
        // As the OpenAI server's `echo_ids`: a prefill leg that was sent its
        // ids as `prompt_token_ids_b64` is not handed them back. The router
        // forwards that field to the decode, and an echo would be a second
        // copy, a JSON list, for it to carry, and the decode to parse and
        // compare. Any other chat or completion that asks gets the ids it
        // ran. (The OpenAI server also echoes to a multimodal prefill, whose
        // ids it expanded; no chat with media is served here, `media_in`.)
        let return_token_ids = asks_token_ids && !(prefill_leg && sent_as_b64);
        if extras.kv_transfer_params.is_some() || return_token_ids {
            extras.returned = Some(Arc::new(Returned::new(return_token_ids)));
        }
        if let Some(rank) = field("data_parallel_rank") {
            extras.data_parallel_rank =
                Some(rank.as_i64().filter(|r| *r >= 0).ok_or_else(|| {
                    error::bad_request(
                        "invalid_request",
                        format!("data_parallel_rank must be a non-negative integer, got {rank}"),
                    )
                })?);
        }
        if keeps_chat_body {
            extras.chat_body = Some(Arc::new(raw));
        }
        Ok(extras)
    }
}

/// A `/generate` body naming a P/D bootstrap peer.
fn requests_pd_bootstrap(body: &GenerateRequest) -> bool {
    body.bootstrap_host.is_some()
        || body.bootstrap_port.is_some()
        || body.bootstrap_room.is_some()
        || body.bootstrap_pair_key.is_some()
}

fn pd_refused() -> Response {
    error::bad_request(
        "pd_unsupported",
        "P/D over /generate (kv_transfer_params, bootstrap fields) is not supported by the \
         ATOM Rust frontend; send P/D legs to /v1/chat/completions or /v1/completions",
    )
}

const KV_PROMPT_TOKEN_IDS: &str = "kv_transfer_params['prompt_token_ids']";

/// A request's pre-tokenized prompt, resolved as `resolve_prompt_token_ids`
/// and the chat request's `_decode_prompt_token_ids_b64` resolve it: the
/// top-level ids (`prompt_token_ids_b64` where sent, else
/// `prompt_token_ids`; the two must agree) or a decode leg's
/// `kv_transfer_params.prompt_token_ids`, which must agree with them where
/// both are sent. None: the prompt is rendered and tokenized here.
///
/// A decode leg's prefill may hand its prompt either way (the router's
/// concurrent and chunked relays send it top-level), and the decode must run
/// the prompt whose KV it receives, not its own render.
fn resolve_prompt_token_ids(
    top: Option<&Value>,
    top_b64: Option<&Value>,
    from_kv: Option<Vec<u32>>,
) -> Result<Option<Vec<u32>>, Response> {
    let refuse = |message: String| Err(error::bad_request("invalid_request", message));
    let listed = top
        .map(|ids| prompt_token_ids(ids, "prompt_token_ids"))
        .transpose()?;
    let encoded = top_b64.map(prompt_token_ids_b64).transpose()?;
    let top = match (listed, encoded) {
        (Some(listed), Some(encoded)) if listed != encoded => {
            return refuse(
                "prompt_token_ids and prompt_token_ids_b64 disagree; a request cannot carry \
                 two different prompts"
                    .into(),
            )
        }
        (listed, encoded) => encoded.or(listed),
    };
    match (top, from_kv) {
        (Some(top), Some(from_kv)) if top != from_kv => refuse(format!(
            "prompt_token_ids and {KV_PROMPT_TOKEN_IDS} disagree; a request cannot carry two \
             different prompts"
        )),
        (top, from_kv) => Ok(top.or(from_kv)),
    }
}

/// A list of token ids named `what`, each at most `i32::MAX`, as
/// `decode_prompt_token_ids_b64` bounds them (the bridge hands Python the
/// ids as 32-bit ints, `array("i")`).
fn prompt_token_ids(ids: &Value, what: &str) -> Result<Vec<u32>, Response> {
    ids.as_array()
        .filter(|ids| !ids.is_empty())
        .and_then(|ids| {
            ids.iter()
                .map(|id| {
                    id.as_u64()
                        .and_then(|id| i32::try_from(id).ok())
                        .map(|id| id as u32)
                })
                .collect()
        })
        .ok_or_else(|| {
            error::bad_request(
                "invalid_request",
                format!("{what} must be a non-empty list of token ids"),
            )
        })
}

/// `prompt_token_ids_b64` (base64 of little-endian uint32 ids), refused as
/// `decode_prompt_token_ids_b64` refuses it.
fn prompt_token_ids_b64(text: &Value) -> Result<Vec<u32>, Response> {
    use base64::Engine as _;
    let refuse = |message: &str| error::bad_request("invalid_request", message.to_string());
    let text = text
        .as_str()
        .ok_or_else(|| refuse("prompt_token_ids_b64 must be a base64 string"))?;
    let raw = base64::engine::general_purpose::STANDARD
        .decode(text)
        .map_err(|e| refuse(&format!("prompt_token_ids_b64 is not valid base64: {e}")))?;
    if raw.is_empty() || raw.len() % 4 != 0 {
        return Err(refuse(
            "prompt_token_ids_b64 must encode a non-empty whole number of uint32 ids",
        ));
    }
    let ids: Vec<u32> = raw
        .chunks_exact(4)
        .map(|id| u32::from_le_bytes(id.try_into().expect("four bytes")))
        .collect();
    if ids.iter().any(|&id| id > i32::MAX as u32) {
        return Err(refuse("prompt_token_ids_b64 holds an id above int32"));
    }
    Ok(ids)
}

/// `ATOM_PROMPT_IDS_B64` as the OpenAI server reads it: on when `"1"`, its
/// default; otherwise `prompt_token_ids_b64` is ignored.
fn prompt_ids_b64_read() -> bool {
    std::env::var("ATOM_PROMPT_IDS_B64").map_or(true, |v| v == "1")
}

/// `response` with what `returned` holds, at the top of its JSON body, as the
/// OpenAI server writes it: a prefill's `kv_transfer_params` and, asked for,
/// the `prompt_token_ids` it ran. A stream or an error is left as it is:
/// `RequestExtras::read` has refused the stream that would carry either (a
/// streamed prefill leg, `return_token_ids`).
async fn attach(returned: &Returned, response: Response) -> Response {
    let handoff = returned.kv_transfer_params.get();
    let ids = returned.prompt_token_ids.get();
    let is_json = response
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.starts_with("application/json"));
    if !response.status().is_success() || !is_json || (handoff.is_none() && ids.is_none()) {
        return response;
    }
    let (mut parts, body) = response.into_parts();
    let body = match axum::body::to_bytes(body, usize::MAX).await {
        Ok(body) => body,
        Err(e) => return error::internal_error("response_read_failed", e.to_string()),
    };
    let Ok(Value::Object(mut object)) = serde_json::from_slice::<Value>(&body) else {
        return Response::from_parts(parts, Body::from(body));
    };
    if let Some(handoff) = handoff {
        match serde_json::from_str(handoff) {
            Ok(handoff) => object.insert("kv_transfer_params".into(), handoff),
            Err(e) => return error::internal_error("invalid_kv_transfer_params", e.to_string()),
        };
    }
    if let Some(ids) = ids {
        object.insert("prompt_token_ids".into(), json!(ids));
    }
    parts.headers.remove(header::CONTENT_LENGTH);
    Response::from_parts(parts, Body::from(Value::Object(object).to_string()))
}

/// Every request goes to the one local engine; CoreManager picks its DP rank.
struct LocalPlanner {
    worker: Arc<dyn Worker>,
}

#[async_trait]
impl PdPlanner for LocalPlanner {
    async fn plan(&self, _req: &RequestDescriptor<'_>) -> Result<PlacementPlan, PlacementError> {
        Ok(PlacementPlan::Single {
            worker: Arc::clone(&self.worker),
            policy_name: "atom_local",
            prefill_tokens: 0,
        })
    }
}

pub struct AtomBridgeRouter {
    runtime: Arc<AtomBridgeRuntime>,
    pipeline: Pipeline,
    app_context: Arc<AppContext>,
}

/// Registers the reasoning parser the launch named where it is one read from its
/// closer (`atom_markers:</mm:think>`, which ATOM's launcher names for MiniMax-M3),
/// as a gRPC worker's profile registers its own (`reasoning::register_marker_parser`).
fn register_named_marker_parser(ctx: &AppContext) {
    let name = ctx.configured_reasoning_parser.as_deref();
    if let (Some(factory), Some(name)) = (&ctx.reasoning_parser_factory, name) {
        crate::reasoning::register_marker_parser(factory, name);
    }
}

impl AtomBridgeRouter {
    pub fn new(ctx: &Arc<AppContext>, runtime: Arc<AtomBridgeRuntime>) -> Result<Self, String> {
        if ctx.reasoning_parser_factory.is_none() || ctx.tool_parser_factory.is_none() {
            return Err("ATOM Rust frontend requires the parser factories".to_string());
        }
        register_named_marker_parser(ctx);
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("atom://local")
                .model_id(runtime.served_model_name.clone())
                .build(),
        );
        // The served model's profile, which no worker registers: read as ATOM's servers read it.
        let profile = ModelProfile::bridge(
            ctx,
            runtime.end_token_ids.clone(),
            runtime.reasoning_open_markers.clone(),
        );
        ctx.model_profiles
            .insert(&runtime.served_model_name, profile);
        let pipeline = Pipeline::with_injected(
            Arc::new(LocalPlanner { worker }),
            Arc::new(
                BridgeDispatcher::new(
                    Arc::clone(&runtime.bridge),
                    Arc::clone(&runtime.registry),
                    runtime.prompt_hash_block_size,
                )
                .map_err(|e| format!("the token bridge's submit thread: {e}"))?,
            ),
            metrics_labels::BACKEND_REGULAR,
        );
        Ok(Self {
            runtime,
            pipeline,
            app_context: Arc::clone(ctx),
        })
    }

    /// The model every request is prepared for: there is one, whatever name
    /// the client sent.
    fn model_id(&self) -> Option<String> {
        Some(self.runtime.served_model_name.clone())
    }

    /// The served model renders its chats with an encoder of its own, which
    /// reads them as sent (`chat_render`).
    fn renders_with_encoder(&self) -> bool {
        self.app_context
            .chat_controls_of(&self.runtime.served_model_name)
            .is_some()
    }

    /// A chat's body as sent is read: by an encoder, or by `submit_batch`'s tool-call check.
    fn keeps_chat_body(&self) -> bool {
        self.renders_with_encoder() || self.runtime.checks_tool_call_grammar
    }

    async fn call_bridge(&self, method: &'static str) -> PyResult<bool> {
        let bridge = Arc::clone(&self.runtime.bridge);
        tokio::task::spawn_blocking(move || {
            Python::attach(|py| bridge.bind(py).call_method0(method)?.extract::<bool>())
        })
        .await
        .unwrap_or_else(|e| Err(pyo3::exceptions::PyRuntimeError::new_err(e.to_string())))
    }
}

/// Constrained output is the OpenAI server's to serve for now: the shared
/// prepare step does not carry a grammar to the engine, so serving these here
/// would answer unconstrained without saying so.
fn structured_output_refused() -> Response {
    error::bad_request(
        "structured_output_unsupported",
        "response_format, json_schema, regex and ebnf are not supported by the ATOM Rust \
         frontend yet; use the OpenAI server (USE_ATOMESH_ENTRYPOINTS=0)",
    )
}

fn chat_wants_structured_output(body: &ChatCompletionRequest) -> bool {
    matches!(
        body.response_format,
        Some(ResponseFormat::JsonObject | ResponseFormat::JsonSchema { .. })
    ) || body.regex.is_some()
        || body.ebnf.is_some()
}

/// The kind of the first non-text part in a chat's messages: the engine is
/// handed token ids only, so an image would be dropped without a word.
fn media_in(body: &ChatCompletionRequest) -> Option<String> {
    body.messages.iter().find_map(|message| {
        let message = serde_json::to_value(message).ok()?;
        message
            .get("content")?
            .as_array()?
            .iter()
            .filter_map(|part| part.get("type")?.as_str())
            .find(|kind| *kind != "text")
            .map(str::to_string)
    })
}

fn generate_wants_structured_output(body: &GenerateRequest) -> bool {
    body.sampling_params
        .as_ref()
        .is_some_and(|p| p.json_schema.is_some() || p.regex.is_some() || p.ebnf.is_some())
}

impl std::fmt::Debug for AtomBridgeRouter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AtomBridgeRouter")
            .field("served_model_name", &self.runtime.served_model_name)
            .finish()
    }
}

#[async_trait]
impl RouterTrait for AtomBridgeRouter {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    async fn shutdown(&self) {
        self.runtime.registry.fail_all("server is shutting down");
        if let Err(e) = self.call_bridge("close").await {
            tracing::warn!(error = %e, "TokenBridge.close failed");
        }
    }

    /// The typed routes, each inside its `RequestExtras`.
    async fn route_inference(
        &self,
        request: InferenceEnvelope,
        _app: &Arc<AppContext>,
    ) -> Response {
        let extras = match RequestExtras::read(&request, self.keeps_chat_body()) {
            Ok(extras) => extras,
            Err(response) => return response,
        };
        let returned = extras.returned.clone();
        let (uri, headers, parsed, metadata) = request.into_native_parts();
        let headers = Some(&headers);
        let model = metadata.model.as_deref();
        let response = REQUEST_EXTRAS
            .scope(extras, async move {
                match parsed {
                    ParsedInference::Chat(body) => self.route_chat(headers, &body, model).await,
                    ParsedInference::Completion(body) => {
                        self.route_completion(headers, &body, model).await
                    }
                    ParsedInference::Generate(body) => {
                        self.route_generate(headers, &body, model).await
                    }
                    ParsedInference::Messages(_) | ParsedInference::Responses(_) => {
                        IngressError::new(
                            StatusCode::NOT_IMPLEMENTED,
                            "unsupported_api",
                            "not served by the ATOM Rust frontend yet",
                        )
                        .response(uri.path())
                    }
                }
            })
            .await;
        match returned {
            Some(returned) => attach(&returned, response).await,
            None => response,
        }
    }

    async fn health_generate(&self, _req: Request<Body>) -> Response {
        match self.call_bridge("is_healthy").await {
            Ok(true) => (StatusCode::OK, "OK").into_response(),
            Ok(false) => (StatusCode::SERVICE_UNAVAILABLE, "engine unhealthy").into_response(),
            Err(e) => (StatusCode::SERVICE_UNAVAILABLE, e.to_string()).into_response(),
        }
    }

    async fn get_server_info(&self, _req: Request<Body>) -> Response {
        Json(json!({
            "router_type": self.router_type(),
            "served_model_name": self.runtime.served_model_name,
        }))
        .into_response()
    }

    async fn get_models(&self, _req: Request<Body>) -> Response {
        Json(json!({
            "object": "list",
            "data": [{
                "id": self.runtime.served_model_name,
                "object": "model",
                "owned_by": "atom",
            }],
        }))
        .into_response()
    }

    async fn get_model_info(&self, _req: Request<Body>) -> Response {
        Json(json!({ "model_path": self.runtime.served_model_name })).into_response()
    }

    async fn route_chat(
        &self,
        headers: Option<&HeaderMap>,
        body: &ChatCompletionRequest,
        _model_id: Option<&str>,
    ) -> Response {
        if chat_wants_structured_output(body) {
            return structured_output_refused();
        }
        if let Some(kind) = media_in(body) {
            return error::bad_request(
                "multimodal_unsupported",
                format!("{kind} content is not supported by the ATOM Rust frontend yet"),
            );
        }
        let mut body = body.clone();
        // The served model, whatever name the client sent: the parsers are
        // looked up by it, streamed or not.
        body.model = self.runtime.served_model_name.clone();
        let defaults = &self.runtime.default_chat_template_kwargs;
        if !defaults.is_empty() {
            let kwargs = body
                .chat_template_kwargs
                .get_or_insert_with(Default::default);
            for (key, value) in defaults {
                kwargs.entry(key.clone()).or_insert_with(|| value.clone());
            }
        }
        // The engine does not hold a reply to a JSON schema of the tool, so
        // a tool_choice that asks for one is read as the model writes calls,
        // with the format's own parser, as the Python standalone service
        // reads it; "required" holds the output to the tool-call channel
        // instead, where the format has one.
        let mut extras = RequestExtras::current();
        // The chat as the client sent it, tool_choice included (K3's template
        // reads it), before the rewrite below. A chat reaching here without
        // its body (not through `route_inference`) is read from the typed one.
        let chat_body = extras.chat_body.take().or_else(|| {
            if !self.keeps_chat_body() {
                return None;
            }
            let typed = serde_json::to_value(&body).ok()?;
            typed.as_object().cloned().map(Arc::new)
        });
        // Every chat goes to `submit_batch`'s check, whose `request_tools` also reads
        // the tools a message declares (K3's dynamic tools).
        if self.runtime.checks_tool_call_grammar {
            extras.chat_json = chat_body
                .as_deref()
                .map(|chat| Value::Object(chat.clone()).to_string());
        }
        let sent = chat_body.filter(|_| self.renders_with_encoder());
        extras.tool_choice_required = matches!(
            body.tool_choice,
            Some(ToolChoice::Value(ToolChoiceValue::Required))
        ) && body.tools.as_ref().is_some_and(|t| !t.is_empty());
        if matches!(
            body.tool_choice,
            Some(
                ToolChoice::Value(ToolChoiceValue::Required)
                    | ToolChoice::Function { .. }
                    | ToolChoice::AllowedTools { .. }
            )
        ) {
            body.tool_choice = Some(ToolChoice::Value(ToolChoiceValue::Auto));
        }
        let pipeline = self.pipeline.execute_chat_with(
            Arc::new(body),
            headers.cloned(),
            self.model_id(),
            Arc::clone(&self.app_context),
            sent,
        );
        REQUEST_EXTRAS.scope(extras, pipeline).await
    }

    async fn route_generate(
        &self,
        headers: Option<&HeaderMap>,
        body: &GenerateRequest,
        _model_id: Option<&str>,
    ) -> Response {
        // Completions arrive here too, converted to a generate.
        if generate_wants_structured_output(body) {
            return structured_output_refused();
        }
        self.pipeline
            .execute_generate(
                Arc::new(body.clone()),
                headers.cloned(),
                self.model_id(),
                Arc::clone(&self.app_context),
            )
            .await
    }

    async fn route_completion(
        &self,
        headers: Option<&HeaderMap>,
        body: &CompletionRequest,
        model_id: Option<&str>,
    ) -> Response {
        let synthetic = match completion_to_generate(body) {
            Ok(g) => g,
            Err(msg) => return error::bad_request("completion_unsupported_field", msg),
        };
        let upstream = self.route_generate(headers, &synthetic, model_id).await;
        let model = self.runtime.served_model_name.clone();
        if body.stream {
            wrap_streaming_generate_as_completion(upstream, model).await
        } else {
            wrap_generate_response_as_completion(upstream, model).await
        }
    }

    fn router_type(&self) -> &'static str {
        "atom_bridge"
    }

    fn is_pd_mode(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        routers::{
            prepare::generation_payload::GenerationPayload,
            test_mocks::{
                app_context::app_context_with_router_config, tokenizer::byte_level_tokenizer_dir,
            },
        },
        tokenizer::{
            huggingface::HuggingFaceTokenizer, registry::TokenizerRegistry, traits::Tokenizer,
        },
    };

    fn headers(pairs: &[(&'static str, &'static str)]) -> HeaderMap {
        let mut map = HeaderMap::new();
        for (name, value) in pairs {
            map.insert(*name, value.parse().unwrap());
        }
        map
    }

    /// An app, and the prepare pool it parses on (closed when dropped).
    pub(super) async fn app() -> (
        crate::core::prepare_pool::PreparePoolRuntime,
        Arc<AppContext>,
    ) {
        let pool = crate::core::prepare_pool::PreparePoolRuntime::new(
            crate::config::RouterConfig::default()
                .resolved_prepare_pool()
                .unwrap(),
        )
        .unwrap();
        let app = AppContext::from_config(Default::default(), 5, pool.handle())
            .await
            .unwrap();
        (pool, Arc::new(app))
    }

    async fn parsed(app: &Arc<AppContext>, path: &str, body: &Value) -> InferenceEnvelope {
        InferenceEnvelope::parse(
            path.parse().unwrap(),
            headers(&[("content-type", "application/json")]),
            serde_json::to_vec(body).unwrap().into(),
            app,
        )
        .await
        .unwrap()
    }

    pub(super) async fn extras(
        app: &Arc<AppContext>,
        path: &str,
        body: Value,
    ) -> Result<RequestExtras, u16> {
        let request = parsed(app, path, &body).await;
        RequestExtras::read(&request, false).map_err(|r| r.status().as_u16())
    }

    /// Token ids as `prompt_token_ids_b64` carries them.
    fn b64(ids: &[u32]) -> String {
        use base64::Engine as _;
        let bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
        base64::engine::general_purpose::STANDARD.encode(bytes)
    }

    /// A `TokenBridge` as Rust sees one. `submit_batch` notes each request
    /// in `submitted` (its key, prompt ids and `kv_transfer_params`) and its
    /// prompt hash chain in `hashes`, and admits it as `TokenBridge._admit`
    /// does: as its `n` sequences, one where its sampling is greedy, and not
    /// at all (a `ValueError`) where it is streamed and left more than one.
    /// It calls `admitting(key)` where one is set, and answers each sequence
    /// with `reply` in one finished step, a prefill leg's with its handoff;
    /// `abort` notes its keys in `aborted`.
    const FAKE_BRIDGE: &std::ffi::CStr = cr#"
import array
import json


class Bridge:
    checks_tool_call_grammar = False
    end_token_ids = []
    reasoning_open_markers = ["<think>"]
    prompt_hash_block_size = 0

    def __init__(self, sink, reply):
        self.sink = sink
        self.reply = reply
        self.submitted = []
        self.hashes = []
        self.aborted = []
        self.admitting = None
        self.info = {"tp_size": 2, "dp_size": 4, "kv_role": "kv_producer"}
        self.sources = {}

    def submit_batch(self, requests):
        steps, results = [], []
        for key, token_ids, params, block_hashes in requests:
            ids = array.array("i")
            ids.frombytes(token_ids)
            leg = params["kv_transfer_params"]
            self.submitted.append((key, ids.tolist(), leg))
            self.hashes.append(block_hashes)
            siblings = params["n"] if params["temperature"] > 0 else 1
            if params["stream"] and siblings > 1:
                results.append(ValueError("streaming with n > 1 is not supported"))
                continue
            if self.admitting is not None:
                self.admitting(key)
            prefill = leg is not None and json.loads(leg).get("do_remote_decode")
            handoff = json.dumps({"remote_host": "h", "dp_rank": 1}) if prefill else None
            for index in range(siblings):
                steps.append((key, index, self.reply, True, "eos", 0, handoff))
            results.append(siblings)
        if steps:
            self.sink.push(steps)
        return results

    def abort(self, keys):
        self.aborted.extend(keys)

    def kv_transfer_info(self):
        return json.dumps(self.info)

    def kv_event_sources(self):
        return json.dumps(self.sources)
"#;

    /// The name the tests' model is served as.
    const MODEL: &str = "m";

    /// A fake bridge (`FAKE_BRIDGE`) pushing into a `StepSink` of its own,
    /// every request's reply `reply`.
    pub(super) fn fake_bridge(reply: &[u32]) -> Arc<Py<PyAny>> {
        let built = Python::attach(|py| {
            let module = PyModule::from_code(py, FAKE_BRIDGE, c"fake_bridge.py", c"fake_bridge")?;
            let sink = Py::new(py, py_bridge::StepSink::new())?;
            let bridge = module.getattr("Bridge")?.call1((sink, reply.to_vec()))?;
            PyResult::Ok(bridge.unbind())
        });
        Arc::new(built.unwrap())
    }

    /// What Rust reads off `bridge` at launch.
    pub(super) fn runtime(bridge: &Py<PyAny>) -> AtomBridgeRuntime {
        Python::attach(|py| {
            AtomBridgeRuntime::from_bridge(bridge.bind(py).clone(), MODEL.to_string(), None)
        })
        .unwrap()
    }

    /// Each request `bridge` was submitted: its key, prompt ids and `kv_transfer_params`.
    pub(super) fn submitted(bridge: &Py<PyAny>) -> Vec<(u64, Vec<u32>, Option<String>)> {
        Python::attach(|py| bridge.bind(py).getattr("submitted")?.extract()).unwrap()
    }

    /// The prompt hash chain `bridge` was submitted with each request; None, none.
    fn hashes(bridge: &Py<PyAny>) -> Vec<Option<Vec<u8>>> {
        Python::attach(|py| bridge.bind(py).getattr("hashes")?.extract()).unwrap()
    }

    /// The keys `bridge` was told to abort, in order.
    pub(super) fn aborted(bridge: &Py<PyAny>) -> Vec<u64> {
        Python::attach(|py| bridge.bind(py).getattr("aborted")?.extract()).unwrap()
    }

    /// The router serving `MODEL` over a fake bridge: its dispatcher, submit
    /// thread and sink are the real ones. A chat renders to its first
    /// message's content, a token a byte, and a reply is read by the parser
    /// ATOM's launcher names from the closer (`atom_markers:</think>`).
    struct Served {
        router: AtomBridgeRouter,
        bridge: Arc<Py<PyAny>>,
        tokenizer: Arc<dyn Tokenizer>,
        /// Requests are parsed on this app's prepare pool.
        ingress: Arc<AppContext>,
        _pool: crate::core::prepare_pool::PreparePoolRuntime,
        _dir: tempfile::TempDir,
    }

    impl Served {
        /// Every request is answered `reply`.
        async fn answering(reply: &str) -> Self {
            Self::hashing(reply, 0).await
        }

        /// As `answering`, over a bridge that asks for each prompt's hash
        /// chain in blocks of `block_size` tokens (0: for none).
        async fn hashing(reply: &str, block_size: usize) -> Self {
            let template = json!({"chat_template": "{{ messages[0]['content'] }}"});
            let dir = byte_level_tokenizer_dir(&[], false, template);
            let path = dir.path().join("tokenizer.json");
            let path = path.to_str().unwrap();
            let tokenizer: Arc<dyn Tokenizer> =
                Arc::new(HuggingFaceTokenizer::from_file(path).unwrap());
            let config = crate::config::RouterConfig {
                reasoning_parser: Some("atom_markers:</think>".to_string()),
                tokenizer_path: Some(path.to_string()),
                ..Default::default()
            };
            let ctx = app_context_with_router_config(config);
            let (id, loaded) = (TokenizerRegistry::generate_id(), Arc::clone(&tokenizer));
            let load = ctx
                .tokenizer_registry
                .load(&id, MODEL, path, || async { Ok(loaded) });
            load.await.unwrap();
            let reply = tokenizer.encode(reply, false).unwrap();
            let bridge = fake_bridge(reply.token_ids());
            Python::attach(|py| {
                bridge
                    .bind(py)
                    .setattr("prompt_hash_block_size", block_size)
            })
            .unwrap();
            let router = AtomBridgeRouter::new(&ctx, Arc::new(runtime(&bridge))).unwrap();
            let (pool, ingress) = app().await;
            Self {
                router,
                bridge,
                tokenizer,
                ingress,
                _pool: pool,
                _dir: dir,
            }
        }

        fn ids(&self, text: &str) -> Vec<u32> {
            let encoding = self.tokenizer.encode(text, false).unwrap();
            encoding.token_ids().to_vec()
        }

        /// What `body` on `path` is answered, through `route_inference`.
        async fn respond(&self, path: &str, body: &Value) -> (StatusCode, String) {
            let request = parsed(&self.ingress, path, body).await;
            let response = self.router.route_inference(request, &self.ingress).await;
            let status = response.status();
            let answer = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            (status, String::from_utf8(answer.to_vec()).unwrap())
        }

        /// The body answered to `body` on `path`, which is served.
        async fn answer(&self, path: &str, body: &Value) -> String {
            let (status, answer) = self.respond(path, body).await;
            assert_eq!(status, StatusCode::OK, "{body}: {answer}");
            answer
        }

        async fn json(&self, path: &str, body: &Value) -> Value {
            serde_json::from_str(&self.answer(path, body).await).unwrap()
        }

        /// A chat's reply: its reasoning and its answer, streamed or whole.
        async fn reply(&self, body: &Value) -> (String, String) {
            let answer = self.answer("/v1/chat/completions", body).await;
            let text = |part: &Value, field: &str| part[field].as_str().unwrap_or("").to_string();
            if body["stream"] != true {
                let answer: Value = serde_json::from_str(&answer).unwrap();
                let message = &answer["choices"][0]["message"];
                return (text(message, "reasoning_content"), text(message, "content"));
            }
            let (mut reasoning, mut content) = (String::new(), String::new());
            let events = answer
                .lines()
                .filter_map(|line| line.strip_prefix("data: "));
            for event in events.filter(|event| *event != "[DONE]") {
                let chunk: Value = serde_json::from_str(event).unwrap();
                let delta = &chunk["choices"][0]["delta"];
                reasoning.push_str(&text(delta, "reasoning_content"));
                content.push_str(&text(delta, "content"));
            }
            (reasoning, content)
        }
    }

    /// `body` with the fields of `extra`.
    fn with(body: &Value, extra: Value) -> Value {
        let mut body = body.clone();
        let fields = body.as_object_mut().unwrap();
        fields.extend(extra.as_object().unwrap().clone());
        body
    }

    #[tokio::test]
    async fn a_pd_legs_handoff_is_read_and_a_decode_takes_its_prefills_prompt() {
        let (_pool, app) = app().await;
        let chat = |kv: Value, extra: Value| {
            let mut body = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
            body["kv_transfer_params"] = kv;
            body.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            body
        };
        let path = "/v1/chat/completions";
        let decode = json!({"do_remote_prefill": true, "prompt_token_ids": [5, 6]});
        let read = extras(&app, path, chat(decode, json!({"stream": true})))
            .await
            .unwrap();
        assert_eq!(read.prompt_token_ids.as_deref(), Some(&vec![5, 6]));
        assert_eq!(
            read.kv_transfer_params.as_deref(),
            Some(r#"{"do_remote_prefill":true}"#)
        );
        let prefill = json!({"do_remote_decode": true});
        let read = extras(
            &app,
            path,
            chat(prefill.clone(), json!({"return_token_ids": true})),
        )
        .await
        .unwrap();
        assert!(read.returned.unwrap().wants_prompt_token_ids());
        // Refused: a streamed prefill (its handoff has nowhere to go), prompt
        // ids that are not ids, and P/D over /generate.
        for (path, body) in [
            (path, chat(prefill, json!({"stream": true}))),
            (path, chat(json!({"prompt_token_ids": [-1]}), json!({}))),
            (
                path,
                chat(json!({"prompt_token_ids": [2147483648_u64]}), json!({})),
            ),
            (
                path,
                chat(json!({"prompt_token_ids": [4294967295_u64]}), json!({})),
            ),
            ("/generate", json!({"text": "hi", "kv_transfer_params": {}})),
        ] {
            assert_eq!(extras(&app, path, body).await.unwrap_err(), 400);
        }
    }

    /// A decode leg's prefill may hand its prompt top-level (the router's
    /// concurrent and chunked relays), as a list or base64: the decode runs
    /// it, as `resolve_prompt_token_ids` resolves it, and two prompts that
    /// disagree are refused.
    #[tokio::test]
    async fn top_level_prompt_ids_are_resolved_as_the_openai_server_resolves_them() {
        let (_pool, app) = app().await;
        let decode = json!({"do_remote_prefill": true});
        let chat = |extra: Value| {
            let mut body = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}],
                                  "kv_transfer_params": decode});
            body.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            body
        };
        let path = "/v1/chat/completions";
        let ids = |body: Value| async {
            extras(&app, path, body)
                .await
                .map(|e| e.prompt_token_ids.map(|ids| ids.to_vec()))
        };
        assert_eq!(
            ids(chat(json!({"prompt_token_ids": [5, 6]}))).await,
            Ok(Some(vec![5, 6]))
        );
        assert_eq!(
            ids(chat(json!({"prompt_token_ids_b64": b64(&[7, 8])}))).await,
            Ok(Some(vec![7, 8]))
        );
        // Agreeing forms are taken; a request without any is rendered.
        let agreeing = json!({"prompt_token_ids": [7, 8], "prompt_token_ids_b64": b64(&[7, 8]),
                              "kv_transfer_params": {"do_remote_prefill": true,
                                                     "prompt_token_ids": [7, 8]}});
        assert_eq!(ids(chat(agreeing)).await, Ok(Some(vec![7, 8])));
        assert_eq!(ids(chat(json!({}))).await, Ok(None));
        for refused in [
            json!({"prompt_token_ids": [5], "prompt_token_ids_b64": b64(&[6])}),
            json!({"prompt_token_ids": [5],
                   "kv_transfer_params": {"do_remote_prefill": true, "prompt_token_ids": [6]}}),
            json!({"prompt_token_ids": []}),
            json!({"prompt_token_ids_b64": "not base64!"}),
            json!({"prompt_token_ids_b64": b64(&[1 << 31])}),
            json!({"prompt_token_ids_b64": "AAA="}),
        ] {
            assert_eq!(ids(chat(refused.clone())).await, Err(400), "{refused}");
        }
        // A completion takes `prompt_token_ids`; it has no `prompt_token_ids_b64`.
        let completion = json!({"model": "m", "prompt": "hi", "prompt_token_ids": [3, 4],
                                "prompt_token_ids_b64": b64(&[9])});
        let read = extras(&app, "/v1/completions", completion).await.unwrap();
        assert_eq!(read.prompt_token_ids.as_deref(), Some(&vec![3, 4]));
    }

    /// A prefill's response, as the Atomesh router reads it into its decode's
    /// request (`AtomAdapter::carry_prompt_token_ids`).
    #[tokio::test]
    async fn a_prefills_response_carries_what_the_router_hands_its_decode() {
        use crate::core::placement::backend::atom::AtomAdapter;
        let returned = Returned::new(true);
        returned.prompt_token_ids.set(vec![1, 2, 3]).unwrap();
        returned
            .kv_transfer_params
            .set(r#"{"remote_host":"h","dp_rank":1}"#.into())
            .unwrap();
        let response = attach(
            &returned,
            Json(json!({"id": "c", "choices": []})).into_response(),
        )
        .await;
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let body: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["id"], "c");
        let mut decode_kv = body["kv_transfer_params"].clone();
        assert_eq!(decode_kv["remote_host"], "h");
        assert_eq!(
            AtomAdapter::carry_prompt_token_ids(&body, &mut decode_kv),
            3
        );
        assert_eq!(decode_kv["prompt_token_ids"], json!([1, 2, 3]));
        // An error, or a stream, is left as it is.
        let error = attach(&returned, error::bad_request("x", "y")).await;
        assert_eq!(error.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn an_encoder_rendered_chat_keeps_the_fields_its_typed_body_drops() {
        let (_pool, app) = app().await;
        let body = serde_json::json!({
            "model": "m",
            "messages": [
                {"role": "system", "content": "s", "tools": [{"type": "function",
                    "function": {"name": "f", "parameters": {}}}]},
                {"role": "tool", "content": "r", "tool_call_id": "c", "name": "f"},
            ],
            "tools": [],
        });
        let parse = |keeps: bool| {
            let body = serde_json::to_vec(&body).unwrap();
            let app = Arc::clone(&app);
            async move {
                let request = InferenceEnvelope::parse(
                    "/v1/chat/completions".parse().unwrap(),
                    headers(&[("content-type", "application/json")]),
                    body.into(),
                    &app,
                )
                .await
                .unwrap();
                RequestExtras::read(&request, keeps).unwrap()
            }
        };
        assert!(parse(false).await.chat_body.is_none());
        let kept = parse(true).await.chat_body.unwrap();
        assert_eq!(kept["messages"][0]["tools"][0]["function"]["name"], "f");
        assert_eq!(kept["messages"][1]["name"], "f");
        // As sent: an empty tool list is not read as `tool_choice: "none"`.
        assert!(kept.get("tool_choice").is_none());
    }

    #[test]
    fn a_generate_naming_a_bootstrap_peer_is_a_pd_request() {
        let body = |json: &str| serde_json::from_str::<GenerateRequest>(json).unwrap();
        assert!(!requests_pd_bootstrap(&body(r#"{"text": "hi"}"#)));
        for field in [
            r#""bootstrap_host": "10.0.0.1""#,
            r#""bootstrap_port": 8998"#,
            r#""bootstrap_room": 7"#,
            r#""bootstrap_pair_key": "k""#,
        ] {
            let json = format!(r#"{{"text": "hi", {field}}}"#);
            assert!(requests_pd_bootstrap(&body(&json)), "{field}");
        }
    }

    /// Each condition alone is refused, by `unserved` and so by the bridge.
    #[test]
    fn what_an_atom_worker_cannot_serve_is_refused() {
        let payload = || {
            let body = serde_json::from_value(json!({"input_ids": [7, 8, 9]})).unwrap();
            crate::routers::prepare::build_generate_payload("r".into(), &body, None, vec![7])
        };
        assert_eq!(unserved(&payload()), None);
        let refused: [fn(&mut GenerationPayload); 7] = [
            |p| p.logprob.return_logprob = true,
            |p| p.logprob.logprob_start_len = 0,
            |p| p.logprob.top_logprobs_num = 2,
            |p| p.logprob.token_ids_logprob = vec![42],
            |p| p.stop.stop_token_ids = Some(vec![42]),
            |p| p.tool_constraints = Some(("json_schema".into(), "{}".into())),
            |p| p.return_hidden_states = true,
        ];
        for (condition, refuse) in refused.into_iter().enumerate() {
            let mut request = payload();
            refuse(&mut request);
            let reason = unserved(&request);
            assert!(reason.is_some(), "condition {condition}");
            let bridge =
                py_bridge::BridgeRequest::from_payload(&request, &RequestExtras::default());
            assert_eq!(bridge.err().as_deref(), reason, "condition {condition}");
        }
    }

    #[test]
    fn session_ids_come_from_the_openai_servers_headers_in_its_order() {
        assert_eq!(session_ids(&headers(&[])), (None, None));
        assert_eq!(
            session_ids(&headers(&[
                ("x-correlation-id", "c"),
                ("x-session-id", "s")
            ])),
            (Some("s".into()), None)
        );
        assert_eq!(
            session_ids(&headers(&[
                ("x-session-id", "s"),
                ("x-dynamo-session-id", "d"),
                ("x-dynamo-parent-session-id", "p"),
            ])),
            (Some("d".into()), Some("p".into()))
        );
        assert_eq!(
            session_ids(&headers(&[("x-correlation-id", "c")])),
            (Some("c".into()), None)
        );
    }

    /// A decode runs the prompt its prefill ran, and its reply's channel is the
    /// opener those ids end on, which its own render does not: the pipeline
    /// reads the sent ids inside the request's `REQUEST_EXTRAS`
    /// (`read_after_sent_prompt_ids`), where the dispatcher reads them too.
    #[tokio::test]
    async fn a_decodes_reply_is_read_after_the_opener_its_sent_prompt_ends_on() {
        let served = Served::answering("17*23</think>391").await;
        let chat = json!({"model": "x", "messages": [{"role": "user", "content": "hi"}]});
        let (rendered, sent) = (served.ids("hi"), served.ids("hi<think>"));
        let leg = r#"{"do_remote_prefill":true}"#;
        // The prefill's prompt, top-level (as a list, or base64) or in the handoff.
        let top_level = json!({"kv_transfer_params": {"do_remote_prefill": true},
                               "prompt_token_ids": sent});
        let encoded = json!({"kv_transfer_params": {"do_remote_prefill": true},
                             "prompt_token_ids_b64": b64(&sent)});
        let kv_carried = json!({"kv_transfer_params": {"do_remote_prefill": true,
                                                       "prompt_token_ids": sent}});
        for decode in [top_level, encoded, kv_carried] {
            for stream in [false, true] {
                let body = with(&with(&chat, decode.clone()), json!({"stream": stream}));
                let (reasoning, answer) = served.reply(&body).await;
                assert_eq!(
                    (reasoning.as_str(), answer.as_str()),
                    ("17*23", "391"),
                    "{body}"
                );
                let (_, ran, handed) = submitted(&served.bridge).pop().unwrap();
                assert_eq!(
                    (ran, handed.as_deref()),
                    (sent.clone(), Some(leg)),
                    "{body}"
                );
            }
        }
        // Its own render opens no reasoning: the closer is the model's words.
        for stream in [false, true] {
            let body = with(&chat, json!({"stream": stream}));
            let (reasoning, answer) = served.reply(&body).await;
            assert_eq!(
                (reasoning.as_str(), answer.as_str()),
                ("", "17*23</think>391")
            );
            let (_, ran, handed) = submitted(&served.bridge).pop().unwrap();
            assert_eq!((ran, handed), (rendered.clone(), None));
        }
    }

    /// A prefill's response names its handoff and, asked, the prompt it ran,
    /// for the router to hand its decode; but not ids it was sent as
    /// `prompt_token_ids_b64`, which the router forwards itself (the OpenAI
    /// server's `echo_ids`). Any other request that asks is named its ids.
    #[tokio::test]
    async fn a_prefill_names_the_prompt_it_ran_unless_it_was_sent_it_as_base64() {
        let served = Served::answering("ok").await;
        let path = "/v1/chat/completions";
        let chat = json!({"model": "x", "messages": [{"role": "user", "content": "hi"}],
                          "return_token_ids": true});
        let (rendered, sent) = (served.ids("hi"), served.ids("hi<think>"));
        let prefill = json!({"do_remote_decode": true});
        let handoff = json!({"remote_host": "h", "dp_rank": 1});
        for (extra, ran, named) in [
            (json!({"kv_transfer_params": prefill}), &rendered, true),
            (
                json!({"kv_transfer_params": prefill, "prompt_token_ids": sent}),
                &sent,
                true,
            ),
            (
                json!({"kv_transfer_params": prefill, "prompt_token_ids_b64": b64(&sent)}),
                &sent,
                false,
            ),
            (
                json!({"kv_transfer_params": prefill, "prompt_token_ids": sent,
                       "prompt_token_ids_b64": b64(&sent)}),
                &sent,
                false,
            ),
            // Not a prefill leg: a single server's request, and a decode.
            (json!({"prompt_token_ids_b64": b64(&sent)}), &sent, true),
            (
                json!({"kv_transfer_params": {"do_remote_prefill": true},
                       "prompt_token_ids_b64": b64(&sent)}),
                &sent,
                true,
            ),
        ] {
            let is_prefill = extra["kv_transfer_params"] == prefill;
            let answer = served.json(path, &with(&chat, extra.clone())).await;
            assert_eq!(submitted(&served.bridge).pop().unwrap().1, *ran, "{extra}");
            let ids = named.then(|| json!(ran));
            assert_eq!(answer.get("prompt_token_ids"), ids.as_ref(), "{extra}");
            let handed = is_prefill.then_some(&handoff);
            assert_eq!(answer.get("kv_transfer_params"), handed, "{extra}");
        }
        // Unasked, none; and a completion has no `prompt_token_ids_b64` to be sent.
        let unasked = with(&chat, json!({"return_token_ids": false}));
        let answer = served.json(path, &unasked).await;
        assert!(answer.get("prompt_token_ids").is_none());
        let completion = json!({"model": "x", "prompt": "hi", "return_token_ids": true,
                                "kv_transfer_params": prefill, "prompt_token_ids": sent,
                                "prompt_token_ids_b64": b64(&rendered)});
        let answer = served.json("/v1/completions", &completion).await;
        assert_eq!(answer["prompt_token_ids"], json!(sent));
        assert_eq!(answer["kv_transfer_params"], handoff);
        // A stream has no body for the ids: a chat or a completion that asks
        // for them streamed is refused before it runs, as the OpenAI server
        // refuses it (`_validate_return_token_ids`), not served without them.
        let ran = submitted(&served.bridge).len();
        let completion = json!({"model": "x", "prompt": "hi", "return_token_ids": true});
        for (path, body) in [(path, &chat), ("/v1/completions", &completion)] {
            let streamed = with(body, json!({"stream": true}));
            let (status, answer) = served.respond(path, &streamed).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{streamed}: {answer}");
            assert!(answer.contains("return_token_ids is not supported with stream=true"));
        }
        assert_eq!(submitted(&served.bridge).len(), ran);
        // `/generate` has no such field: the key is not one of its own.
        let generate = json!({"text": "hi", "return_token_ids": true, "stream": true});
        assert_eq!(
            served.respond("/generate", &generate).await.0,
            StatusCode::OK
        );
    }

    /// A streamed `n > 1` is refused where sampling leaves it more than one
    /// sequence, which Python decides (`TokenBridge._admit`, after
    /// `_coerce_n`), not on the `n` as sent: greedy sampling collapses it to
    /// one, streamed or not. A decode leg depends on it. Its prefill, which
    /// the router sends unstreamed, has run the request with its `n`
    /// collapsed, and a decode refused then would leave the prefill holding
    /// the KV it computed for it.
    #[tokio::test]
    async fn a_streamed_n_above_one_is_refused_only_where_sampling_leaves_it() {
        let served = Served::answering("391").await;
        let path = "/v1/chat/completions";
        let chat = json!({"model": "x", "messages": [{"role": "user", "content": "hi"}], "n": 2});
        let prompt = served.ids("hi");
        let decode = json!({"kv_transfer_params": {"do_remote_prefill": true},
                            "prompt_token_ids": prompt, "temperature": 0});
        // Every choice a response names, streamed or whole, by its index.
        let choices = |stream: bool, answer: &str| -> Vec<u64> {
            let index = |part: &Value| part["choices"].as_array().unwrap().clone();
            let parts: Vec<Value> = match stream {
                false => vec![serde_json::from_str(answer).unwrap()],
                true => answer
                    .lines()
                    .filter_map(|line| line.strip_prefix("data: "))
                    .filter(|event| *event != "[DONE]")
                    .map(|event| serde_json::from_str(event).unwrap())
                    .collect(),
            };
            let mut named: Vec<u64> = parts
                .iter()
                .flat_map(index)
                .map(|choice| choice["index"].as_u64().unwrap())
                .collect();
            named.sort_unstable();
            named.dedup();
            named
        };
        for stream in [true, false] {
            let body = with(&with(&chat, decode.clone()), json!({"stream": stream}));
            let answer = served.answer(path, &body).await;
            assert_eq!(choices(stream, &answer), [0], "{body}");
            let (_, ran, leg) = submitted(&served.bridge).pop().unwrap();
            assert_eq!(ran, prompt, "{body}");
            assert_eq!(leg.as_deref(), Some(r#"{"do_remote_prefill":true}"#));
            let (reasoning, content) = served.reply(&body).await;
            assert_eq!(
                (reasoning.as_str(), content.as_str()),
                ("", "391"),
                "{body}"
            );
        }
        // Sampled, each of its two sequences is a choice; streamed, the
        // render writes one choice, and the request is refused.
        let sampled = with(&chat, json!({"temperature": 0.7}));
        let answer = served.answer(path, &sampled).await;
        assert_eq!(choices(false, &answer), [0, 1]);
        let streamed = with(&sampled, json!({"stream": true}));
        let (status, answer) = served.respond(path, &streamed).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{answer}");
        assert!(answer.contains("streaming with n > 1"), "{answer}");
    }

    /// A bridge that has Rust hash each prompt's chain
    /// (`TokenBridge.prompt_hash_block_size` above 0, which the runtime reads
    /// at launch) is submitted it with the prompt, off the ids that run; one
    /// that does not is submitted none, and Python hashes the prompt under
    /// the GIL. The chain is Python's
    /// (`the_prompt_chain_is_pythons_and_skips_the_partial_block`).
    #[tokio::test]
    async fn a_prompt_is_submitted_with_its_hash_chain_to_a_bridge_that_asks_for_it() {
        let ids: Vec<u32> = (0..50).map(|i| (i * 7919) % 151_936).collect();
        let chain: [u64; 3] = [0x3131c3e40967a98c, 0xd8bbf61ac1972059, 0xd4358361540138e4];
        let chain: Vec<u8> = chain.iter().flat_map(|hash| hash.to_le_bytes()).collect();
        let body = json!({"model": "x", "prompt": "hi", "prompt_token_ids": ids});
        for (block_size, hashed) in [(16, Some(chain)), (0, None)] {
            let served = Served::hashing("ok", block_size).await;
            served.answer("/v1/completions", &body).await;
            assert_eq!(submitted(&served.bridge).pop().unwrap().1, ids);
            assert_eq!(hashes(&served.bridge), [hashed], "blocks of {block_size}");
        }
    }

    /// `/server_info` as the OpenAI server answers it (`pd_handoff.server_info`),
    /// the sizes from the bridge's `kv_transfer_info`; the router's dp-aware
    /// discovery reads `dp_size` there.
    #[tokio::test]
    async fn server_info_names_the_model_and_the_sizes_the_bridge_reports() {
        let bridge = fake_bridge(&[]);
        let runtime = runtime(&bridge);
        let read = |response: Response| async {
            let status = response.status();
            let body = axum::body::to_bytes(response.into_body(), usize::MAX).await;
            (status, serde_json::from_slice::<Value>(&body.unwrap()).ok())
        };
        let info = json!({"model_id": MODEL, "served_model_name": MODEL,
                          "tp_size": 2, "dp_size": 4});
        let answered = read(server_info(&runtime).await).await;
        assert_eq!(answered, (StatusCode::OK, Some(info)));
        let info = json!({"tp_size": 2, "dp_size": 4, "kv_role": "kv_producer"});
        let answered = read(kv_transfer_info(&runtime).await).await;
        assert_eq!(answered, (StatusCode::OK, Some(info)));
        // A bridge that cannot answer is not a server of one rank.
        Python::attach(|py| bridge.bind(py).delattr("info")).unwrap();
        for response in [
            server_info(&runtime).await,
            kv_transfer_info(&runtime).await,
        ] {
            assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        }
    }

    /// `/kv_event_sources` as the OpenAI server answers it: what the bridge
    /// reports (`CoreManager.kv_event_sources`), which the router's
    /// `--kv-events` reads each DP rank's source from as it registers the
    /// worker (`kv_events::source`).
    #[tokio::test]
    async fn kv_event_sources_are_the_bridges_as_the_router_reads_them() {
        use crate::kv_events::source::from_body;
        let bridge = fake_bridge(&[]);
        let runtime = runtime(&bridge);
        let read = |response: Response| async {
            let status = response.status();
            let body = axum::body::to_bytes(response.into_body(), usize::MAX).await;
            (status, String::from_utf8(body.unwrap().to_vec()).unwrap())
        };
        let worker = "http://10.0.0.7:8010";
        // KV events off: no rank to follow.
        let (status, body) = read(kv_event_sources(&runtime).await).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(from_body(&body, worker), Ok(Default::default()));
        let sources = json!({"1": {"endpoint": "tcp://*:5558", "topic": "kv-events",
                                   "block_size": 16, "replay_endpoint": "tcp://*:5568"}});
        Python::attach(|py| {
            let sources = (sources.to_string(),);
            let sources = py.import("json")?.call_method1("loads", sources)?;
            bridge.bind(py).setattr("sources", sources)
        })
        .unwrap();
        let (status, body) = read(kv_event_sources(&runtime).await).await;
        assert_eq!(status, StatusCode::OK);
        let read_by_router = from_body(&body, worker).unwrap();
        assert_eq!(read_by_router.keys().collect::<Vec<_>>(), [&1]);
        let source = &read_by_router[&1];
        assert_eq!(source.endpoint, "tcp://10.0.0.7:5558");
        assert_eq!(
            source.replay_endpoint.as_deref(),
            Some("tcp://10.0.0.7:5568")
        );
        assert_eq!(
            (source.topic.as_str(), source.block_size),
            ("kv-events", 16)
        );
        // A bridge that cannot answer does not pass for a worker with events off.
        Python::attach(|py| bridge.bind(py).delattr("sources")).unwrap();
        let response = kv_event_sources(&runtime).await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    }

    /// MiniMax-M3's parser, as ATOM's launcher names it (`_mesh_reasoning_parser`):
    /// read after the opener the prompt ended on, rendered or sent as ids.
    #[test]
    fn a_reasoning_parser_named_by_its_closer_reads_a_reply_after_its_opener() {
        let name = "atom_markers:</mm:think>";
        let config = crate::config::RouterConfig {
            reasoning_parser: Some(name.to_string()),
            ..Default::default()
        };
        let app = app_context_with_router_config(config);
        register_named_marker_parser(&app);
        let registry = app.reasoning_parser_factory.as_ref().unwrap().registry();
        let mut parser = registry.create_parser(name).expect("registered");
        let (mut reasoning, mut answer) = (String::new(), String::new());
        for piece in ["<mm:think>", "17*23", "=391.", "</mm:think>", "391"] {
            let read = parser.parse_reasoning_streaming_incremental(piece).unwrap();
            reasoning.push_str(&read.reasoning_text);
            answer.push_str(&read.normal_text);
        }
        assert_eq!((reasoning.as_str(), answer.as_str()), ("17*23=391.", "391"));

        // Any other name is the factory's own to find.
        let config = crate::config::RouterConfig {
            reasoning_parser: Some("qwen3".to_string()),
            ..Default::default()
        };
        let app = app_context_with_router_config(config);
        register_named_marker_parser(&app);
        let registry = app.reasoning_parser_factory.as_ref().unwrap().registry();
        assert!(registry.has_parser("qwen3"));
    }
}
