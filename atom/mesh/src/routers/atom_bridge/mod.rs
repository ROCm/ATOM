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
//! handoff back (`Returned`); `kv_transfer_info` / `server_info` answer the
//! router's registration.

pub(crate) mod chat_reply;
pub(crate) mod events;
pub(crate) mod messages;
pub mod py_bridge;
pub(crate) mod responses;

use std::{sync::Arc, time::Instant};

use async_trait::async_trait;
use axum::{
    body::Body,
    extract::Request,
    http::{header, HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use metrics_exporter_prometheus::PrometheusHandle;
use pyo3::prelude::*;
use serde_json::{json, Map, Value};

use self::{
    events::{EventRegistry, Returned},
    messages::{MessagesChat, ModelDefaults},
    py_bridge::BridgeDispatcher,
};
use crate::{
    app_context::AppContext,
    core::{
        placement::{
            traits::PdPlanner,
            types::{PlacementError, PlacementPlan, RequestDescriptor},
        },
        BasicWorkerBuilder, Worker,
    },
    observability::metrics::metrics_labels,
    protocols::{
        chat::ChatCompletionRequest,
        common::{ResponseFormat, StringOrArray, ToolChoice, ToolChoiceValue},
        completion::CompletionRequest,
        generate::GenerateRequest,
        validated::Normalizable,
    },
    routers::{
        comm::error::{self, MeshLocalError},
        grpc::{
            completion_adapter::{
                completion_to_generate, wrap_generate_response_as_completion,
                wrap_streaming_generate_as_completion,
            },
            pipeline::{AtomOutput, Pipeline},
        },
        ingress::InferenceEnvelope,
        prepare::{
            chat_render::{apply_template_controls, ChatControls, ReasoningToggle},
            generation_payload::GenerationPayload,
            inference::ParsedInference,
            prefix_completion::{take_assistant_prefix, AssistantPrefix},
        },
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
    /// Tokens per block of the prompt hash chain submitted with each prompt
    /// (`TokenBridge.prompt_hash_block_size`); 0, none.
    pub(crate) prompt_hash_block_size: usize,
    /// The `Content-Type` of the engine's `/metrics` (`TokenBridge.metrics`).
    pub(crate) metrics_content_type: String,
    /// The kwarg that switches a Jinja template's reasoning
    /// (`TokenBridge.reasoning_toggle`), if it has one.
    pub(crate) reasoning_toggle: Option<ReasoningToggle>,
    /// The ids a chat's logprobs leave out (`TokenBridge.special_token_ids`).
    pub(crate) special_token_ids: Vec<u32>,
    /// The model's fill-in-the-middle markers (`TokenBridge.fim_markers`):
    /// what opens the prefix, the hole and the end.
    pub(crate) fim_markers: Option<[String; 3]>,
    /// What `/v1/messages` and `/v1/responses` read of the model
    /// (`TokenBridge.model_defaults`).
    pub(crate) model_defaults: ModelDefaults,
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
        let prompt_hash_block_size = bridge
            .getattr("prompt_hash_block_size")?
            .extract::<usize>()?;
        let metrics_content_type = bridge
            .getattr("metrics_content_type")?
            .extract::<String>()?;
        let reasoning_toggle = bridge
            .getattr("reasoning_toggle")?
            .extract::<Option<String>>()?
            .map(|raw| {
                serde_json::from_str::<(String, Value, Value)>(&raw)
                    .map(|(name, off, on)| ReasoningToggle { name, off, on })
                    .map_err(|e| {
                        pyo3::exceptions::PyValueError::new_err(format!(
                            "reasoning_toggle must be JSON [name, off, on]: {e}"
                        ))
                    })
            })
            .transpose()?;
        let special_token_ids = bridge.getattr("special_token_ids")?.extract::<Vec<u32>>()?;
        let fim_markers = bridge
            .getattr("fim_markers")?
            .extract::<Option<(String, String, String)>>()?
            .map(|(begin, hole, end)| [begin, hole, end]);
        let model_defaults = bridge.getattr("model_defaults")?.extract::<String>()?;
        let model_defaults = ModelDefaults::from_json(&model_defaults)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("model_defaults: {e}")))?;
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
            prompt_hash_block_size,
            metrics_content_type,
            reasoning_toggle,
            special_token_ids,
            fim_markers,
            model_defaults,
        })
    }

    /// `GET /kv_transfer_info`, as the OpenAI server answers it
    /// (`pd_handoff.kv_transfer_info`): the engine's P/D role, its TP and DP
    /// sizes, and a chunked prefill's endpoint.
    async fn kv_transfer_info(&self) -> Result<Value, String> {
        let bridge = Arc::clone(&self.bridge);
        let info = tokio::task::spawn_blocking(move || {
            Python::attach(|py| {
                bridge
                    .bind(py)
                    .call_method0("kv_transfer_info")?
                    .extract::<String>()
            })
        })
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
        serde_json::from_str(&info).map_err(|e| e.to_string())
    }

    /// `TokenBridge.<method>()`, which answers a bool, off the async workers.
    async fn call_bool(&self, method: &'static str) -> PyResult<bool> {
        let bridge = Arc::clone(&self.bridge);
        tokio::task::spawn_blocking(move || {
            Python::attach(|py| bridge.bind(py).call_method0(method)?.extract::<bool>())
        })
        .await
        .unwrap_or_else(|e| Err(pyo3::exceptions::PyRuntimeError::new_err(e.to_string())))
    }
}

/// `GET /metrics`: the OpenAI server's series (`TokenBridge.metrics`), then
/// the router's own (`router`), which this port served before and which
/// the Prometheus port still serves alone.
pub(crate) async fn metrics(
    runtime: &AtomBridgeRuntime,
    router: Option<&PrometheusHandle>,
) -> Response {
    let bridge = Arc::clone(&runtime.bridge);
    let engine = tokio::task::spawn_blocking(move || {
        Python::attach(|py| {
            let text = bridge.bind(py).call_method0("metrics")?;
            Ok::<_, PyErr>(text.extract::<std::borrow::Cow<[u8]>>()?.into_owned())
        })
    })
    .await;
    let mut body = match engine {
        Ok(Ok(body)) => body,
        Ok(Err(e)) => return (StatusCode::SERVICE_UNAVAILABLE, e.to_string()).into_response(),
        Err(e) => return (StatusCode::SERVICE_UNAVAILABLE, e.to_string()).into_response(),
    };
    if let Some(router) = router {
        body.extend_from_slice(router.render().as_bytes());
    }
    (
        [(header::CONTENT_TYPE, runtime.metrics_content_type.clone())],
        body,
    )
        .into_response()
}

/// One of the OpenAI server's routes that read the engine (`/start_profile`,
/// `/stop_profile`, `/debug/mtp_stats`, `/debug/cache_stats`), answered by
/// `TokenBridge.engine_route` with the status and JSON body it answers.
pub(crate) async fn engine_route(runtime: &AtomBridgeRuntime, path: String) -> Response {
    let bridge = Arc::clone(&runtime.bridge);
    let answer = tokio::task::spawn_blocking(move || {
        Python::attach(|py| {
            bridge
                .bind(py)
                .call_method1("engine_route", (path,))?
                .extract::<(u16, String)>()
        })
    })
    .await;
    match answer {
        Ok(Ok((status, body))) => (
            StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
            [(header::CONTENT_TYPE, "application/json")],
            body,
        )
            .into_response(),
        Ok(Err(e)) => (StatusCode::SERVICE_UNAVAILABLE, e.to_string()).into_response(),
        Err(e) => (StatusCode::SERVICE_UNAVAILABLE, e.to_string()).into_response(),
    }
}

/// `GET /health` and `/readiness`, as the OpenAI server answers `/health`:
/// ready once the router can prepare a request (the served model's
/// tokenizer is loaded) and every engine worker is up
/// (`CoreManager.is_healthy`); 503 with the reason otherwise.
pub(crate) async fn health(runtime: &AtomBridgeRuntime, context: &AppContext) -> Response {
    let unavailable = |detail: &str| {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "detail": detail })),
        )
            .into_response()
    };
    if !context
        .tokenizer_registry
        .contains(&runtime.served_model_name)
    {
        return unavailable("Tokenizer is not loaded yet");
    }
    match runtime.call_bool("is_healthy").await {
        Ok(true) => Json(json!({ "status": "ok" })).into_response(),
        Ok(false) => unavailable("Engine workers unavailable"),
        Err(e) => unavailable(&e.to_string()),
    }
}

/// `GET /kv_transfer_info`.
pub(crate) async fn kv_transfer_info(runtime: &AtomBridgeRuntime) -> Response {
    match runtime.kv_transfer_info().await {
        Ok(info) => Json(info).into_response(),
        Err(e) => (StatusCode::SERVICE_UNAVAILABLE, e).into_response(),
    }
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

/// The chat fields ATOM's server hands a Jinja template besides its
/// `chat_template_kwargs` (`apply_template_controls`), as they appear in a
/// JSON body: a chat naming one is read as sent.
const TEMPLATE_CONTROL_KEYS: [&[u8]; 3] =
    [b"\"thinking\"", b"\"reasoning_effort\"", b"\"tool_choice\""];

fn names_any(body: &[u8], keys: &[&[u8]]) -> bool {
    keys.iter()
        .any(|key| memchr::memmem::find(body, key).is_some())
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
    /// The chat's body as JSON, for `TokenBridge.submit` to hold its output
    /// as the OpenAI server does: to its `response_format`'s schema, or its
    /// tool calls to theirs (`checks_tool_call_grammar`).
    pub chat_json: Option<String>,
    /// A `/generate`'s (or completion's) `json_schema`, which the engine
    /// holds its output to.
    pub json_schema: Option<String>,
    /// A Jinja chat's merged template kwargs carry its template's reasoning
    /// switch at off (`thinking_switched_off`): a template that begins
    /// inside reasoning does not, for the grammar's reasoning channel.
    pub thinking_switched_off: bool,
    /// A P/D leg's `kv_transfer_params` as JSON, for `TokenBridge.submit`,
    /// without the prompt ids a prefill handed its decode (`prompt_token_ids`).
    pub kv_transfer_params: Option<String>,
    /// The request is a chat: its logprobs are written against its reply's
    /// text, as the OpenAI server writes them, which `TokenBridge.submit`
    /// checks the tokenizer can (`TokenBytes`), and its siblings stream side
    /// by side (`chat_streaming`).
    pub is_chat: bool,
    /// The prompt ids the request was sent (`prompt_token_ids`,
    /// `prompt_token_ids_b64`, or a decode leg's prefill's in
    /// `kv_transfer_params`), submitted in place of its own render, as the
    /// OpenAI server does (`resolve_prompt_token_ids`).
    pub prompt_token_ids: Option<Arc<Vec<u32>>>,
    /// What the response carries back besides its render.
    pub returned: Option<Arc<Returned>>,
    /// When the router took the request: its time to first token runs from
    /// here, as the OpenAI server's runs from its arrival.
    pub arrived_at: Option<Instant>,
    /// It came through ATOM's `/beta` route, DeepSeek's beta contract: a
    /// chat's assistant prefix is continued, a completion's `suffix` filled in.
    pub beta: bool,
}

/// The session headers, in the OpenAI server's order of preference.
const SESSION_HEADERS: [&str; 3] = ["x-dynamo-session-id", "x-session-id", "x-correlation-id"];
const PARENT_SESSION_HEADER: &str = "x-dynamo-parent-session-id";

/// A request's DP session and parent session ids from its headers.
pub(crate) fn session_ids(headers: &HeaderMap) -> (Option<String>, Option<String>) {
    let header = |name: &str| {
        headers
            .get(name)
            .and_then(|v| v.to_str().ok())
            .filter(|v| !v.is_empty())
            .map(str::to_string)
    };
    (
        SESSION_HEADERS.iter().find_map(|name| header(name)),
        header(PARENT_SESSION_HEADER),
    )
}

/// Why an ATOM gRPC worker cannot serve `payload`, rather than drop what it
/// asks for: logprobs, which only the bridge carries, and what no ATOM worker
/// serves (`unserved_besides_logprobs`).
pub(crate) fn unserved(payload: &GenerationPayload) -> Option<&'static str> {
    let logprob = &payload.logprob;
    let asks_logprobs = logprob.return_logprob
        || logprob.logprob_start_len >= 0
        || logprob.top_logprobs_num > 0
        || !logprob.token_ids_logprob.is_empty();
    asks_logprobs
        .then_some("logprobs are not served by ATOM gRPC workers yet")
        .or_else(|| unserved_besides_logprobs(payload))
}

/// Why no ATOM worker can serve `payload`, over the bridge or gRPC alike,
/// logprobs aside: the bridge carries those and refuses its own
/// (`BridgeRequest::from_payload`).
pub(crate) fn unserved_besides_logprobs(payload: &GenerationPayload) -> Option<&'static str> {
    let refused = [
        (
            (payload.stop.stop_token_ids.as_ref()).is_some_and(|ids| !ids.is_empty()),
            "stop_token_ids is not supported by ATOM workers",
        ),
        (
            payload.tool_constraints.is_some(),
            "tool_choice that constrains the output is not supported by ATOM workers yet",
        ),
        (
            payload.return_hidden_states,
            "return_hidden_states is not supported by ATOM workers",
        ),
    ];
    (refused.into_iter()).find_map(|(refuse, reason)| refuse.then_some(reason))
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
            beta: request.uri.path().starts_with("/beta/"),
            ..Self::default()
        };
        if let ParsedInference::Generate(body) = &request.parsed {
            if requests_pd_bootstrap(body) {
                return Err(pd_refused());
            }
            extras.data_parallel_rank = body.data_parallel_rank.map(i64::from);
        }
        // A beta chat's prefix is read off its body as sent.
        let keeps_chat_body = match &request.parsed {
            ParsedInference::Chat(body) => {
                keeps_chat_body || extras.beta || holds_to_response_format(body)
            }
            _ => false,
        };
        if !keeps_chat_body && !names_any(&request.body, &RAW_KEYS) {
            return Ok(extras);
        }
        let raw = serde_json::from_slice::<Map<String, Value>>(&request.body)
            .map_err(|e| error::bad_request("invalid_request", e.to_string()))?;
        let field = |name: &str| raw.get(name).filter(|v| !v.is_null());
        let mut from_kv = None;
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
            // Its handoff goes in the response body, which a stream has not.
            if params.get("do_remote_decode") == Some(&Value::Bool(true))
                && field("stream") == Some(&Value::Bool(true))
            {
                return Err(error::bad_request(
                    "invalid_request",
                    "a prefill leg (do_remote_decode) is served without streaming",
                ));
            }
            extras.kv_transfer_params = Some(Value::Object(params).to_string());
        }
        if matches!(
            request.parsed,
            ParsedInference::Chat(_) | ParsedInference::Completion(_)
        ) {
            let chat = matches!(request.parsed, ParsedInference::Chat(_));
            extras.prompt_token_ids = resolve_prompt_token_ids(
                field("prompt_token_ids"),
                field("prompt_token_ids_b64").filter(|_| chat && prompt_ids_b64_read()),
                from_kv,
            )?
            .map(Arc::new);
        }
        let return_token_ids = field("return_token_ids") == Some(&Value::Bool(true));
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
/// the `prompt_token_ids` it ran. A stream or an error is left as it is.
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

fn response_not_stored(id: &str) -> Response {
    error::not_found(
        "response_not_found",
        format!("Response with id '{id}' not found: the ATOM server stores no responses"),
    )
}

/// A chat's JSON response body.
async fn read_json(response: Response) -> Result<Value, Response> {
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .map_err(|e| error::internal_error("response_read_failed", e.to_string()))?;
    serde_json::from_slice(&bytes)
        .map_err(|e| error::internal_error("invalid_chat_response", e.to_string()))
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

impl AtomBridgeRouter {
    pub fn new(ctx: &Arc<AppContext>, runtime: Arc<AtomBridgeRuntime>) -> Result<Self, String> {
        if ctx.reasoning_parser_factory.is_none() || ctx.tool_parser_factory.is_none() {
            return Err("ATOM Rust frontend requires the parser factories".to_string());
        }
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("atom://local")
                .model_id(runtime.served_model_name.clone())
                .build(),
        );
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
        )
        .reading_output_as_atom(AtomOutput::new(
            runtime.end_token_ids.clone(),
            &runtime.special_token_ids,
        ));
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

    /// A chat's body as sent is read: by an encoder, or by `submit`'s tool-call check.
    fn keeps_chat_body(&self) -> bool {
        self.renders_with_encoder() || self.runtime.checks_tool_call_grammar
    }

    /// `/v1/messages`: the message as a chat (`messages::to_chat`), served by
    /// `route_chat`, its reply as Anthropic's (`to_message`, `MessageStream`).
    /// An error keeps its status and reaches the client in Anthropic's shape.
    async fn route_messages(
        &self,
        headers: Option<&HeaderMap>,
        body: &Value,
        model: Option<&str>,
    ) -> Response {
        let controls = self
            .app_context
            .chat_controls_of(&self.runtime.served_model_name);
        let renderer = messages::Renderer {
            encoder: controls.is_some(),
            output_effort: controls == Some(ChatControls::DeepseekV41),
        };
        let MessagesChat { chat, mut reply } = match messages::to_chat(
            body,
            &self.runtime.model_defaults,
            renderer,
            &self.runtime.served_model_name,
        ) {
            Ok(converted) => converted,
            Err(e) => return error::bad_request("invalid_request", e),
        };
        let returned = Arc::new(Returned::new(false));
        let mut extras = RequestExtras::current();
        let returned = Arc::clone(extras.returned.get_or_insert(returned));
        reply.leave_reason = Arc::clone(&returned.leave_reason);
        let stream = chat.get("stream") == Some(&Value::Bool(true));
        let response = REQUEST_EXTRAS
            .scope(extras, self.route_converted_chat(headers, chat, model))
            .await;
        let response = match response {
            Ok(response) if response.status().is_success() => response,
            Ok(response) | Err(response) => return response,
        };
        if stream {
            let prompt_tokens = returned.prompt_tokens.get().copied().unwrap_or(0) as u64;
            let mut response = chat_reply::read_chat_stream(
                response,
                messages::MessageStream::new(reply, prompt_tokens),
            );
            response.headers_mut().insert(
                "anthropic-version",
                header::HeaderValue::from_static("2023-06-01"),
            );
            return response;
        }
        match read_json(response).await {
            Ok(chat) => Json(messages::to_message(&chat, &reply)).into_response(),
            Err(response) => response,
        }
    }

    /// A `/beta` chat's trailing assistant prefix (`prefix_completion`), taken
    /// off its messages, typed and as sent, to be continued after the render.
    /// Refused where the render is not this chat's (a decode leg's prompt ids)
    /// or a grammar would constrain the reply from its first token (strict
    /// tools, which only `/beta` holds to their schemas).
    fn take_assistant_prefix(
        &self,
        body: &mut ChatCompletionRequest,
        mut chat_body: Option<Arc<Map<String, Value>>>,
        extras: &RequestExtras,
    ) -> Result<(Option<AssistantPrefix>, Option<Arc<Map<String, Value>>>), String> {
        let Some(sent) = chat_body.as_mut().filter(|_| extras.beta) else {
            return Ok((None, chat_body));
        };
        let strict = sent
            .get("tools")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .any(|tool| tool.pointer("/function/strict") == Some(&Value::Bool(true)));
        if strict && sent.get("tool_choice") != Some(&json!("none")) {
            return Err("strict function tools are not supported by the ATOM Rust \
                 frontend yet; use the OpenAI server (USE_ATOMESH_ENTRYPOINTS=0)"
                .into());
        }
        let messages = sent.get("messages").and_then(Value::as_array);
        let controls = self
            .app_context
            .chat_controls_of(&self.runtime.served_model_name);
        let Some(prefix) = take_assistant_prefix(messages.map_or(&[], Vec::as_slice), controls)?
        else {
            return Ok((None, chat_body));
        };
        if let Some(refusal) = prefix_refusal(body, self.runtime.model_defaults.starts_in_reasoning)
        {
            return Err(refusal.into());
        }
        if extras.prompt_token_ids.is_some() {
            return Err(
                "an assistant prefix cannot be combined with image input or prompt_token_ids"
                    .into(),
            );
        }
        body.messages.pop();
        if let Some(Value::Array(messages)) = Arc::make_mut(sent).get_mut("messages") {
            messages.pop();
        }
        Ok((Some(prefix), chat_body))
    }

    /// `/v1/responses`: the request as a chat (`responses::to_chat`), served
    /// by `route_chat`, its reply as the Responses object or event stream.
    async fn route_responses_body(
        &self,
        headers: Option<&HeaderMap>,
        body: &Value,
        model: Option<&str>,
    ) -> Response {
        let converted = responses::to_chat(
            body,
            &self.runtime.model_defaults,
            &self.runtime.served_model_name,
        );
        let responses::ResponsesChat { chat, mut echo } = match converted {
            Ok(converted) => converted,
            Err(refusal) => return error::bad_request(refusal.code, refusal.message),
        };
        let mut extras = RequestExtras::current();
        let returned = extras
            .returned
            .get_or_insert_with(|| Arc::new(Returned::new(false)));
        echo.leave_reason = Arc::clone(&returned.leave_reason);
        let stream = chat.get("stream") == Some(&Value::Bool(true));
        let response = REQUEST_EXTRAS
            .scope(extras, self.route_converted_chat(headers, chat, model))
            .await;
        let response = match response {
            Ok(response) if response.status().is_success() => response,
            Ok(response) | Err(response) => return response,
        };
        if stream {
            return chat_reply::read_chat_stream(response, responses::ResponseStream::new(echo));
        }
        match read_json(response).await {
            Ok(chat) => Json(responses::to_response(&chat, &echo)).into_response(),
            Err(response) => response,
        }
    }

    /// A chat another API was converted to, typed as an ingress types a
    /// chat's body and served by `route_chat` with that body as sent.
    async fn route_converted_chat(
        &self,
        headers: Option<&HeaderMap>,
        chat: Map<String, Value>,
        model: Option<&str>,
    ) -> Result<Response, Response> {
        let mut typed: ChatCompletionRequest = serde_json::from_value(Value::Object(chat.clone()))
            .map_err(|e| error::bad_request("invalid_request", e.to_string()))?;
        typed.normalize();
        validator::Validate::validate(&typed)
            .map_err(|e| error::bad_request("invalid_request", e.to_string()))?;
        let mut extras = RequestExtras::current();
        extras.chat_body = Some(Arc::new(chat));
        Ok(REQUEST_EXTRAS
            .scope(extras, self.route_chat(headers, &typed, model))
            .await)
    }
}

/// The routes this router serves whose errors the OpenAI server writes in
/// the OpenAI envelope (`_OPENAI_ERROR_ROUTES`).
const OPENAI_ERROR_ROUTES: [&str; 2] = ["/v1/chat/completions", "/v1/completions"];

/// A mesh-local error on an OpenAI route, written as the OpenAI server's
/// handlers write theirs (`openai_http_error_handler`, `value_error_handler`):
/// `type` by the status' class, `code` the status itself or OpenAI's
/// `context_length_exceeded`. Other routes keep the mesh's envelope.
fn as_openai_server_error(path: &str, response: Response) -> Response {
    let route = path.split('?').next().unwrap_or(path);
    let error = response.extensions().get::<MeshLocalError>().cloned();
    let Some(error) = error.filter(|_| OPENAI_ERROR_ROUTES.contains(&route)) else {
        return MeshLocalError::format_response(path, response);
    };
    let (mut parts, _) = response.into_parts();
    let status = parts.status;
    let code = match error.code() {
        code @ "context_length_exceeded" => json!(code),
        _ => json!(status.as_u16()),
    };
    let kind = if status.is_server_error() {
        "internal_server_error"
    } else {
        "invalid_request_error"
    };
    let body = json!({"error": {"message": error.message(), "type": kind, "code": code}});
    parts.headers.remove(header::CONTENT_LENGTH);
    parts.headers.insert(
        header::CONTENT_TYPE,
        header::HeaderValue::from_static("application/json"),
    );
    Response::from_parts(parts, Body::from(body.to_string()))
}

/// The engine holds output to a JSON Schema only: a regex or EBNF grammar
/// would be answered unconstrained without a word.
fn grammar_refused() -> Response {
    error::bad_request(
        "structured_output_unsupported",
        "regex and ebnf are not supported by the ATOM engine; use response_format \
         (json_object, json_schema) or json_schema",
    )
}

/// A chat whose `response_format` the engine holds its reply to.
/// Why a `/beta` chat's assistant prefix cannot be continued, besides its own
/// shape: a response format, whose grammar would start a fresh object after
/// the prefix (as `_chat_completions` refuses it); or a template that begins
/// inside reasoning with no opener (`starts_in_reasoning`), whose reply's
/// channel this frontend reads off the prompt, which opens none.
fn prefix_refusal(body: &ChatCompletionRequest, starts_in_reasoning: bool) -> Option<&'static str> {
    if holds_to_response_format(body) {
        return Some(
            "an assistant prefix cannot be combined with structured output or strict tools",
        );
    }
    starts_in_reasoning.then_some(
        "an assistant prefix is not supported by the ATOM Rust frontend on a template that \
         begins inside reasoning without an opener; use the OpenAI server \
         (USE_ATOMESH_ENTRYPOINTS=0)",
    )
}

fn holds_to_response_format(body: &ChatCompletionRequest) -> bool {
    matches!(
        body.response_format,
        Some(ResponseFormat::JsonObject | ResponseFormat::JsonSchema { .. })
    )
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

fn generate_wants_grammar(body: &GenerateRequest) -> bool {
    body.sampling_params
        .as_ref()
        .is_some_and(|p| p.regex.is_some() || p.ebnf.is_some())
}

/// A `/beta` completion's `suffix` as the model's fill-in-the-middle prompt
/// (`_fill_in_the_middle_prompt`), written with its `markers`, refused as the
/// OpenAI server refuses it; `None` where there is nothing to fill.
fn fill_in_the_middle(
    body: &CompletionRequest,
    markers: Option<&[String; 3]>,
) -> Result<Option<CompletionRequest>, String> {
    let Some(suffix) = body.suffix.as_ref() else {
        return Ok(None);
    };
    if body.echo {
        return Err("echo cannot be combined with suffix".into());
    }
    let [begin, hole, end] = markers.ok_or("this model has no fill-in-the-middle format")?;
    let StringOrArray::String(prompt) = &body.prompt else {
        return Err("fill-in-the-middle needs 'prompt' as text, not token IDs".into());
    };
    let mut filled = body.clone();
    filled.prompt = StringOrArray::String(format!("{begin}{prompt}{hole}{suffix}{end}"));
    filled.suffix = None;
    Ok(Some(filled))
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
        if let Err(e) = self.runtime.call_bool("close").await {
            tracing::warn!(error = %e, "TokenBridge.close failed");
        }
    }

    /// The typed routes, each inside its `RequestExtras`.
    async fn route_inference(
        &self,
        request: InferenceEnvelope,
        _app: &Arc<AppContext>,
    ) -> Response {
        let arrived_at = Instant::now();
        let keeps_chat_body = self.keeps_chat_body()
            || (!self.renders_with_encoder() && names_any(&request.body, &TEMPLATE_CONTROL_KEYS));
        let extras = match RequestExtras::read(&request, keeps_chat_body) {
            Ok(extras) => RequestExtras {
                arrived_at: Some(arrived_at),
                ..extras
            },
            Err(response) => return response,
        };
        let returned = extras.returned.clone();
        let (_, headers, parsed, metadata) = request.into_native_parts();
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
                    ParsedInference::Messages(body) => {
                        self.route_messages(headers, &body, model).await
                    }
                    ParsedInference::Responses(body) => {
                        self.route_responses_body(headers, &body, model).await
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
        match self.runtime.call_bool("is_healthy").await {
            Ok(true) => (StatusCode::OK, "OK").into_response(),
            Ok(false) => (StatusCode::SERVICE_UNAVAILABLE, "engine unhealthy").into_response(),
            Err(e) => (StatusCode::SERVICE_UNAVAILABLE, e.to_string()).into_response(),
        }
    }

    /// The OpenAI server stores no response: there is none to read or cancel.
    async fn get_response(&self, _: Option<&HeaderMap>, id: &str, _: Option<&str>) -> Response {
        response_not_stored(id)
    }

    async fn cancel_response(&self, _: Option<&HeaderMap>, id: &str, _: Option<&str>) -> Response {
        response_not_stored(id)
    }

    async fn delete_response(&self, _: Option<&HeaderMap>, id: &str, _: Option<&str>) -> Response {
        response_not_stored(id)
    }

    async fn list_response_input_items(
        &self,
        _: Option<&HeaderMap>,
        id: &str,
        _: Option<&str>,
    ) -> Response {
        response_not_stored(id)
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
        if body.regex.is_some() || body.ebnf.is_some() {
            return grammar_refused();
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
        // its body (not through `route_inference`) is read from the typed one
        // where it names `reasoning_effort`. Not for its `tool_choice`: the
        // parse's `normalize()` writes one into every chat with tools, which
        // `_chat_completions` would not hand the template, and a chat whose
        // client sent one kept its body in `route_inference`.
        let names_template_controls =
            !self.renders_with_encoder() && body.reasoning_effort.is_some();
        let holds_output = holds_to_response_format(&body);
        let chat_body = extras.chat_body.take().or_else(|| {
            if !self.keeps_chat_body() && !names_template_controls && !holds_output {
                return None;
            }
            let typed = serde_json::to_value(&body).ok()?;
            typed.as_object().cloned().map(Arc::new)
        });
        let (prefix, chat_body) = match self.take_assistant_prefix(&mut body, chat_body, &extras) {
            Ok(taken) => taken,
            Err(e) => return error::bad_request("invalid_assistant_prefix", e),
        };
        // A chat with a response format goes to `submit`, and every chat
        // where tool calls may be held, whose `request_tools` also reads the
        // tools a message declares (K3's dynamic tools).
        if self.runtime.checks_tool_call_grammar || holds_output {
            extras.chat_json = chat_body
                .as_deref()
                .map(|chat| Value::Object(chat.clone()).to_string());
        }
        if !self.renders_with_encoder() {
            // The template takes `thinking` / `reasoning_effort` as ATOM's
            // server hands them over (`thinking_effort`, under its switch),
            // not the request's `reasoning_effort` as it is.
            if let Some(sent) = chat_body.as_deref() {
                let kwargs = body
                    .chat_template_kwargs
                    .get_or_insert_with(Default::default);
                if let Err(e) =
                    apply_template_controls(kwargs, sent, self.runtime.reasoning_toggle.as_ref())
                {
                    return error::bad_request("invalid_request", e);
                }
            }
            body.reasoning_effort = None;
            extras.thinking_switched_off = match (
                self.runtime.reasoning_toggle.as_ref(),
                body.chat_template_kwargs.as_ref(),
            ) {
                (Some(toggle), Some(kwargs)) => kwargs.get(&toggle.name) == Some(&toggle.off),
                _ => false,
            };
        }
        let sent = chat_body.filter(|_| self.renders_with_encoder());
        extras.is_chat = true;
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
        let pipeline = self.pipeline.execute_chat_continuing(
            Arc::new(body),
            headers.cloned(),
            self.model_id(),
            Arc::clone(&self.app_context),
            sent,
            prefix,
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
        if generate_wants_grammar(body) {
            return grammar_refused();
        }
        let mut extras = RequestExtras::current();
        extras.json_schema = body
            .sampling_params
            .as_ref()
            .and_then(|p| p.json_schema.clone());
        let pipeline = self.pipeline.execute_generate(
            Arc::new(body.clone()),
            headers.cloned(),
            self.model_id(),
            Arc::clone(&self.app_context),
        );
        REQUEST_EXTRAS.scope(extras, pipeline).await
    }

    async fn route_completion(
        &self,
        headers: Option<&HeaderMap>,
        body: &CompletionRequest,
        model_id: Option<&str>,
    ) -> Response {
        let filled;
        // `/v1/completions` refuses a `suffix` (`completion_to_generate`).
        let markers = self.runtime.fim_markers.as_ref();
        let fim = match RequestExtras::current().beta {
            true => fill_in_the_middle(body, markers),
            false => Ok(None),
        };
        let body = match fim {
            Ok(None) => body,
            Ok(Some(fim)) => {
                filled = fim;
                &filled
            }
            Err(e) => return error::bad_request("invalid_request", e),
        };
        let mut synthetic = match completion_to_generate(body) {
            Ok(g) => g,
            Err(msg) => return error::bad_request("completion_unsupported_field", msg),
        };
        // The OpenAI server's completion takes no `logprobs` (its request
        // ignores the field) and answers `logprobs: null`, as the wrapper does.
        synthetic.return_logprob = None;
        synthetic.top_logprobs_num = None;
        // Nor `json_schema`, `regex` or `ebnf`: its output is not held.
        if let Some(sampling) = synthetic.sampling_params.as_mut() {
            sampling.json_schema = None;
            sampling.regex = None;
            sampling.ebnf = None;
        }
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

    fn format_local_error(&self, path: &str, response: Response) -> Response {
        as_openai_server_error(path, response)
    }

    fn is_pd_mode(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    pub(super) async fn extras(
        app: &Arc<AppContext>,
        path: &str,
        body: Value,
    ) -> Result<RequestExtras, u16> {
        let request = InferenceEnvelope::parse(
            path.parse().unwrap(),
            headers(&[("content-type", "application/json")]),
            serde_json::to_vec(&body).unwrap().into(),
            app,
        )
        .await
        .unwrap();
        RequestExtras::read(&request, false).map_err(|r| r.status().as_u16())
    }

    /// A `TokenBridge` as Rust reads it, its engine routes answering as a
    /// failing engine would.
    const FAKE_BRIDGE: &std::ffi::CStr = c"
class Bridge:
    checks_tool_call_grammar = False
    end_token_ids = []
    special_token_ids = []
    prompt_hash_block_size = 0
    model_defaults = '{}'
    fim_markers = None
    metrics_content_type = 'text/plain; version=0.0.4; charset=utf-8'
    reasoning_toggle = '[\"enable_thinking\", false, true]'
    healthy = True

    def is_healthy(self):
        return self.healthy

    def metrics(self):
        return b'atom:requests_running 1.0\\n'

    def engine_route(self, path):
        return 500, '{\"detail\": \"Failed to get cache statistics: ' + path + '\"}'
";

    /// What the router answers for the engine: `/health` (ready only once
    /// the tokenizer is loaded), `/metrics` (the engine's series, then the
    /// router's) and an engine route's status and body, all as Python's.
    #[tokio::test]
    async fn the_engines_routes_answer_as_the_openai_server() {
        let (_pool, app) = app().await;
        let runtime = Python::attach(|py| {
            let module = PyModule::from_code(py, FAKE_BRIDGE, c"fake_bridge.py", c"fake_bridge")?;
            let bridge = module.getattr("Bridge")?.call0()?;
            bridge.setattr("sink", Py::new(py, py_bridge::StepSink::new())?)?;
            AtomBridgeRuntime::from_bridge(bridge, "m".into(), None)
        })
        .unwrap();
        assert_eq!(
            runtime.reasoning_toggle,
            Some(ReasoningToggle::new(
                "enable_thinking",
                json!(false),
                json!(true)
            ))
        );
        let answer = |response: Response| async move {
            let status = response.status().as_u16();
            let body = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            (status, String::from_utf8(body.to_vec()).unwrap())
        };

        let not_loaded = answer(health(&runtime, &app).await).await;
        assert_eq!(
            not_loaded,
            (503, r#"{"detail":"Tokenizer is not loaded yet"}"#.into())
        );
        app.tokenizer_registry
            .load("id", "m", "src", || async {
                Ok(Arc::new(crate::tokenizer::MockTokenizer::new())
                    as Arc<dyn crate::tokenizer::traits::Tokenizer>)
            })
            .await
            .unwrap();
        assert_eq!(
            answer(health(&runtime, &app).await).await,
            (200, r#"{"status":"ok"}"#.into())
        );
        Python::attach(|py| runtime.bridge.bind(py).setattr("healthy", false)).unwrap();
        let unhealthy = answer(health(&runtime, &app).await).await;
        assert_eq!(
            unhealthy,
            (503, r#"{"detail":"Engine workers unavailable"}"#.into())
        );

        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        ::metrics::with_local_recorder(&recorder, || {
            ::metrics::counter!("mesh_route_branch_total").increment(2);
        });
        let response = metrics(&runtime, Some(&recorder.handle())).await;
        assert_eq!(
            response.headers()[header::CONTENT_TYPE],
            "text/plain; version=0.0.4; charset=utf-8"
        );
        let (status, body) = answer(response).await;
        assert_eq!(status, 200);
        assert!(body.starts_with("atom:requests_running 1.0\n"), "{body}");
        assert!(body.contains("mesh_route_branch_total 2"), "{body}");

        let failed = answer(engine_route(&runtime, "/debug/cache_stats".into()).await).await;
        assert_eq!(
            failed,
            (
                500,
                r#"{"detail": "Failed to get cache statistics: /debug/cache_stats"}"#.into()
            )
        );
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
        use base64::Engine as _;
        let (_pool, app) = app().await;
        let b64 = |ids: &[u32]| {
            let bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
            base64::engine::general_purpose::STANDARD.encode(bytes)
        };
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

        // A response format's chat goes to `submit` whatever renders it.
        let held = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}],
            "response_format": {"type": "json_object"}});
        let read = extras(&app, "/v1/chat/completions", held).await.unwrap();
        assert_eq!(
            read.chat_body.unwrap()["response_format"]["type"],
            "json_object"
        );
    }

    #[tokio::test]
    async fn errors_on_openai_routes_are_written_as_the_openai_server_writes_them() {
        let body = |response: Response| async {
            let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            serde_json::from_slice::<Value>(&bytes).unwrap()
        };
        let chat = "/v1/chat/completions";
        for (response, code, kind) in [
            (
                error::bad_request("x", "bad"),
                json!(400),
                "invalid_request_error",
            ),
            (
                error::bad_request("context_length_exceeded", "bad"),
                json!("context_length_exceeded"),
                "invalid_request_error",
            ),
            (
                error::internal_error("y", "bad"),
                json!(500),
                "internal_server_error",
            ),
        ] {
            let error = body(as_openai_server_error(chat, response)).await["error"].clone();
            assert_eq!(error, json!({"message": "bad", "type": kind, "code": code}));
        }
        // `/generate` is not one of the OpenAI server's: the mesh's envelope.
        let error = body(as_openai_server_error(
            "/generate",
            error::bad_request("x", "bad"),
        ))
        .await;
        assert_eq!(error["error"]["code"], "x");
    }

    #[tokio::test]
    async fn a_beta_request_keeps_its_chat_and_fills_its_completions_middle() {
        let (_pool, app) = app().await;
        let chat = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
        let read = extras(&app, "/beta/chat/completions", chat.clone())
            .await
            .unwrap();
        assert!(read.beta && read.chat_body.is_some());
        // A prefix is refused with a response format, or on a template that
        // begins inside reasoning unopened; a plain chat is not.
        let typed = |body: Value| serde_json::from_value::<ChatCompletionRequest>(body).unwrap();
        assert!(prefix_refusal(&typed(chat.clone()), false).is_none());
        assert!(prefix_refusal(&typed(chat.clone()), true).is_some());
        let mut held = chat.clone();
        held["response_format"] = json!({"type": "json_object"});
        assert!(
            prefix_refusal(&typed(held), false).is_some_and(|e| e.contains("structured output"))
        );

        let markers = ["<b>".to_string(), "<h>".to_string(), "<e>".to_string()];
        let completion = |body: Value| serde_json::from_value::<CompletionRequest>(body).unwrap();
        let fim = completion(json!({"model": "m", "prompt": "def f(", "suffix": "\n"}));
        let filled = fill_in_the_middle(&fim, Some(&markers)).unwrap().unwrap();
        assert!(matches!(filled.prompt, StringOrArray::String(p) if p == "<b>def f(<h>\n<e>"));
        assert!(filled.suffix.is_none());
        let plain = completion(json!({"model": "m", "prompt": "x"}));
        assert!(fill_in_the_middle(&plain, None).unwrap().is_none());
        for (body, markers) in [
            (json!({"model": "m", "prompt": "x", "suffix": "y"}), None),
            (
                json!({"model": "m", "prompt": ["x"], "suffix": "y"}),
                Some(&markers),
            ),
            (
                json!({"model": "m", "prompt": "x", "suffix": "y", "echo": true}),
                Some(&markers),
            ),
        ] {
            assert!(fill_in_the_middle(&completion(body), markers).is_err());
        }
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

    /// Each condition alone is refused by a gRPC worker (`unserved`). The
    /// bridge refuses what no ATOM worker serves for the same reason, and of
    /// the logprobs only the prompt's: it carries the output's.
    #[test]
    fn what_an_atom_worker_cannot_serve_is_refused() {
        let payload = || {
            let body = serde_json::from_value(json!({"input_ids": [7, 8, 9]})).unwrap();
            crate::routers::prepare::build_generate_payload("r".into(), &body, None, vec![7])
        };
        let bridge = |request: &GenerationPayload| {
            py_bridge::BridgeRequest::from_payload(request, &RequestExtras::default()).err()
        };
        assert_eq!(unserved(&payload()), None);
        assert_eq!(bridge(&payload()), None);
        let logprobs: [(fn(&mut GenerationPayload), bool); 4] = [
            (|p| p.logprob.return_logprob = true, false),
            (|p| p.logprob.top_logprobs_num = 2, false),
            (|p| p.logprob.logprob_start_len = 0, true),
            (|p| p.logprob.token_ids_logprob = vec![42], true),
        ];
        for (condition, (refuse, bridge_refuses)) in logprobs.into_iter().enumerate() {
            let mut request = payload();
            refuse(&mut request);
            assert!(unserved(&request).is_some(), "logprobs {condition}");
            assert_eq!(unserved_besides_logprobs(&request), None);
            assert_eq!(
                bridge(&request).is_some(),
                bridge_refuses,
                "logprobs {condition}"
            );
        }
        let refused: [fn(&mut GenerationPayload); 3] = [
            |p| p.stop.stop_token_ids = Some(vec![42]),
            |p| p.tool_constraints = Some(("json_schema".into(), "{}".into())),
            |p| p.return_hidden_states = true,
        ];
        for (condition, refuse) in refused.into_iter().enumerate() {
            let mut request = payload();
            refuse(&mut request);
            let reason = unserved(&request);
            assert!(reason.is_some(), "condition {condition}");
            assert_eq!(bridge(&request).as_deref(), reason, "condition {condition}");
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
}
