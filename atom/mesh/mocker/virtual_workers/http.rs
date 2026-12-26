//! Axum-based virtual backend worker for Atomesh integration tests.
//!
//! This worker exposes the same HTTP endpoints Atomesh expects from an
//! inference backend, but it does not load a model or run inference. It matches
//! forwarded requests against fixture cases and returns the fixture's mock
//! response, which keeps tests deterministic and GPU-free. With an engine
//! (`with_engine`, cache mode) it answers every prompt sent to an endpoint it
//! has a fixture for, and reports the prompt tokens its cache model reused.

use std::{
    convert::Infallible,
    net::SocketAddr,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};

use axum::{
    extract::{DefaultBodyLimit, Json, Path, State},
    http::StatusCode,
    response::{
        sse::{Event, KeepAlive},
        IntoResponse, Response, Sse,
    },
    routing::{get, post},
    Router,
};
use bytes::Bytes;
use futures_util::{future::BoxFuture, stream, StreamExt};
use serde_json::{json, Value};
use tokio::sync::oneshot;

use super::{
    engine::{
        answer, Answering, Backend, EngineConfig, Handoff, Leg, PdRole, Request, Served,
        VirtualEngine,
    },
    request_log::RequestLog,
    router_tokens::{ModelTokenizer, RouterTokens},
    MockCase, ReplayCaseStore,
};

/// What a worker in cache mode answers a request with whose prompt it has no tokens of.
const UNMODELLED: &str = "cache mode: the tokens of the prompt are not known, so the \
    request cannot be modelled; send `input_ids` to /generate, or start the workers with \
    --tokenizer-path and name the fixture's model";

/// The longest request body a worker takes, as the router by default: a prompt of a
/// million token ids is 7 MB of JSON, more than the 2 MB a server takes unasked.
const MAX_BODY_BYTES: usize = 512 << 20;

/// How long a prefill worker lets a decode worker wait for the end of a prefill.
const PREFILL_WAIT: Duration = Duration::from_secs(600);

#[derive(Clone)]
struct VirtualWorkerState {
    replay_case_store: Arc<ReplayCaseStore>,
    request_log: Arc<Mutex<RequestLog>>,
    engine: Option<Arc<VirtualEngine>>,
    /// In cache mode, the router's tokens of the requests the worker gets.
    tokens: Option<Arc<RouterTokens>>,
    /// Where the worker listens.
    addr: SocketAddr,
    /// Asks a prefill worker for the end of a prefill.
    client: reqwest::Client,
    /// The transfers an ATOM prefill worker has named.
    transfers: Arc<AtomicU64>,
}

pub struct VirtualWorker {
    replay_case_store: Arc<ReplayCaseStore>,
    request_log: Arc<Mutex<RequestLog>>,
    engine_config: Option<EngineConfig>,
    engine: Option<Arc<VirtualEngine>>,
    tokens: Option<Arc<RouterTokens>>,
    shutdown_tx: Option<oneshot::Sender<()>>,
    shutdown_handle: Option<tokio::task::JoinHandle<()>>,
    pub url: Option<String>,
}

impl VirtualWorker {
    /// Create a worker that can replay a single fixture case.
    pub fn new(case: MockCase) -> Self {
        Self::with_replay_case_store(ReplayCaseStore::new(vec![case]))
    }

    /// Create a worker that can replay multiple fixture cases.
    pub fn with_replay_case_store(replay_case_store: ReplayCaseStore) -> Self {
        Self {
            replay_case_store: Arc::new(replay_case_store),
            request_log: Arc::default(),
            engine_config: None,
            engine: None,
            tokens: None,
            shutdown_tx: None,
            shutdown_handle: None,
            url: None,
        }
    }

    /// Serve in cache mode: an engine models the worker's cache, and the worker answers
    /// every prompt sent to an endpoint it has a fixture for, with what it reused of it.
    pub fn with_engine(mut self, config: EngineConfig) -> Self {
        self.engine_config = Some(config);
        self
    }

    /// The engine of a worker started in cache mode.
    pub fn engine(&self) -> Option<&Arc<VirtualEngine>> {
        self.engine.as_ref()
    }

    /// Start the HTTP worker on a random local port and wait for readiness.
    pub async fn start(&mut self) -> Result<String, Box<dyn std::error::Error>> {
        self.start_with_bind_addr(("127.0.0.1", 0)).await
    }

    /// Start the HTTP worker on a deterministic host and port.
    pub async fn start_on(
        &mut self,
        host: &str,
        port: u16,
    ) -> Result<String, Box<dyn std::error::Error>> {
        self.start_with_bind_addr((host, port)).await
    }

    async fn start_with_bind_addr(
        &mut self,
        bind_addr: (&str, u16),
    ) -> Result<String, Box<dyn std::error::Error>> {
        if let Some(config) = self.engine_config.clone() {
            // The router loads the tokenizer the worker names, under the worker's model.
            let path = |path: &std::path::PathBuf| path.to_string_lossy().into_owned();
            let named = config.tokenizer.as_ref().map(|source| ModelTokenizer {
                model: model(&self.replay_case_store),
                source: path(source),
                chat_template: config.chat_template.as_ref().map(path),
            });
            self.tokens = Some(RouterTokens::shared(named).await?);
            let engine = VirtualEngine::start(config)?
                .publish_at(bind_addr.0)
                .await?;
            self.engine = Some(Arc::new(engine));
        }
        let listener = tokio::net::TcpListener::bind(bind_addr).await?;
        let addr = listener.local_addr()?;
        self.start_with_listener(listener, addr).await
    }

    async fn start_with_listener(
        &mut self,
        listener: tokio::net::TcpListener,
        addr: SocketAddr,
    ) -> Result<String, Box<dyn std::error::Error>> {
        let url = format!("http://{}", addr);
        let state = VirtualWorkerState {
            replay_case_store: Arc::clone(&self.replay_case_store),
            request_log: Arc::clone(&self.request_log),
            engine: self.engine.clone(),
            tokens: self.tokens.clone(),
            addr,
            client: reqwest::Client::new(),
            transfers: Arc::default(),
        };

        let mut app = Router::new()
            .route("/health", get(health_handler))
            .route("/health_generate", get(health_generate_handler))
            .route("/get_server_info", get(server_info_handler))
            .route("/get_model_info", get(model_info_handler))
            .route("/v1/models", get(models_handler))
            .route("/generate", post(generate_handler))
            .route("/v1/chat/completions", post(chat_handler))
            .route("/v1/completions", post(completion_handler))
            .route("/v1/responses", post(responses_handler));
        if state.engine.is_some() {
            app = app
                .route("/cache_stats", get(cache_stats_handler))
                .route("/kv_event_sources", get(kv_event_sources_handler))
                .route("/query", get(engine_ids_handler))
                .route("/kv_transfer_info", get(kv_transfer_info_handler))
                .route("/kv_transfer/{transfer}", get(prefilled_handler))
                .route("/metrics", get(metrics_handler));
        }
        let app = app
            .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
            .with_state(state);

        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
        let handle = tokio::spawn(async move {
            let server = axum::serve(listener, app).with_graceful_shutdown(async move {
                let _ = shutdown_rx.await;
            });
            if let Err(error) = server.await {
                eprintln!("virtual worker error on {}: {}", addr, error);
            }
        });

        self.shutdown_tx = Some(shutdown_tx);
        self.shutdown_handle = Some(handle);
        self.url = Some(url.clone());
        wait_until_ready(&url).await?;
        Ok(url)
    }

    /// The endpoints the worker was asked on last, oldest first.
    pub fn request_log(&self) -> Vec<String> {
        self.request_log.lock().unwrap().entries()
    }

    /// Stop the worker and wait briefly for the server task to exit.
    pub async fn stop(&mut self) {
        if let Some(shutdown_tx) = self.shutdown_tx.take() {
            let _ = shutdown_tx.send(());
        }

        if let Some(handle) = self.shutdown_handle.take() {
            let _ = tokio::time::timeout(tokio::time::Duration::from_secs(5), handle).await;
        }
    }
}

impl Drop for VirtualWorker {
    fn drop(&mut self) {
        if let Some(shutdown_tx) = self.shutdown_tx.take() {
            let _ = shutdown_tx.send(());
        }
    }
}

async fn wait_until_ready(url: &str) -> Result<(), Box<dyn std::error::Error>> {
    let client = reqwest::Client::new();
    let deadline = tokio::time::Instant::now() + tokio::time::Duration::from_secs(3);

    loop {
        if let Ok(response) = client.get(format!("{}/health", url)).send().await {
            if response.status().is_success() {
                return Ok(());
            }
        }

        if tokio::time::Instant::now() > deadline {
            return Err(format!("virtual worker at {} did not become ready", url).into());
        }

        tokio::time::sleep(tokio::time::Duration::from_millis(20)).await;
    }
}

async fn health_handler(State(state): State<VirtualWorkerState>) -> Response {
    state
        .request_log
        .lock()
        .unwrap()
        .push("/health".to_string());
    Json(json!({ "status": "healthy" })).into_response()
}

async fn health_generate_handler(State(state): State<VirtualWorkerState>) -> Response {
    state
        .request_log
        .lock()
        .unwrap()
        .push("/health_generate".to_string());
    Json(json!({ "status": "ok", "queue_length": 0 })).into_response()
}

async fn server_info_handler(State(state): State<VirtualWorkerState>) -> Response {
    state
        .request_log
        .lock()
        .unwrap()
        .push("/get_server_info".to_string());
    let mut info = json!({
        "model_path": model(&state.replay_case_store),
        "tokenizer_path": "virtual-tokenizer",
        "context_length": 32768,
        "version": "virtual-worker"
    });
    if let Some(engine) = &state.engine {
        info["dp_size"] = json!(engine.config().dp_size);
        info["context_length"] = json!(engine.config().context_length);
    }
    Json(info).into_response()
}

/// Where each DP rank of a worker in cache mode publishes its KV events, which the
/// router reads to follow them.
async fn kv_event_sources_handler(State(state): State<VirtualWorkerState>) -> Response {
    let sources = state.engine.map(|engine| engine.kv_event_sources());
    Json(sources.unwrap_or_default()).into_response()
}

/// The engine id of each DP rank, which the router reads from the bootstrap port of a vLLM
/// prefill server and hands to the decode server of a pair.
async fn engine_ids_handler(State(state): State<VirtualWorkerState>) -> Response {
    let ranks = state.engine.map_or(0, |engine| engine.config().dp_size);
    let id = |rank: usize| json!({"engine_id": format!("http://{}#{rank}", state.addr)});
    let ids: serde_json::Map<String, Value> = (0..ranks)
        .map(|rank| (rank.to_string(), id(rank)))
        .collect();
    Json(ids).into_response()
}

/// A worker's part in a P/D pair as an ATOM server states it, which the router reads
/// before it pairs the worker.
async fn kv_transfer_info_handler(State(state): State<VirtualWorkerState>) -> Response {
    let role = state.engine.and_then(|engine| engine.config().role);
    let role = match role {
        Some(PdRole::Prefill) => "kv_producer",
        Some(PdRole::Decode) => "kv_consumer",
        None => return StatusCode::NOT_FOUND.into_response(),
    };
    Json(json!({"kv_role": role, "tp_size": 1})).into_response()
}

/// Answers when the prefill of a transfer has ended on this worker: what the decode worker
/// of the pair waits for before it takes the hand-off. A virtual worker's own protocol, in
/// place of the engines' transfer of the blocks.
async fn prefilled_handler(
    State(state): State<VirtualWorkerState>,
    Path(transfer): Path<String>,
) -> Response {
    let Some(engine) = state.engine else {
        return StatusCode::NOT_FOUND.into_response();
    };
    match tokio::time::timeout(PREFILL_WAIT, engine.prefilled(&transfer)).await {
        Ok(true) => Json(json!({"prefilled": true})).into_response(),
        _ => StatusCode::GATEWAY_TIMEOUT.into_response(),
    }
}

/// What the units of a worker in cache mode did, under the names of an ATOM engine's
/// `/metrics`.
async fn metrics_handler(State(state): State<VirtualWorkerState>) -> Response {
    let metrics = state.engine.map(|engine| engine.metrics().render());
    metrics.unwrap_or_default().into_response()
}

/// What each unit of a worker in cache mode served and holds, by DP rank.
async fn cache_stats_handler(State(state): State<VirtualWorkerState>) -> Response {
    let stats = state.engine.map(|engine| engine.stats());
    Json(json!({ "units": stats })).into_response()
}

async fn model_info_handler(State(state): State<VirtualWorkerState>) -> Response {
    state
        .request_log
        .lock()
        .unwrap()
        .push("/get_model_info".to_string());
    let mut info = json!({
        "model_path": model(&state.replay_case_store),
        "is_generation": true
    });
    // The router loads the tokenizer a worker names, and so encodes prompts as it does.
    if let Some(tokenizer) = tokenizer(&state) {
        info["tokenizer_path"] = json!(tokenizer);
    }
    Json(info).into_response()
}

/// The tokenizer a worker in cache mode names to the router.
fn tokenizer(state: &VirtualWorkerState) -> Option<&std::path::PathBuf> {
    let engine = state.engine.as_ref()?;
    engine.config().tokenizer.as_ref()
}

async fn models_handler(State(state): State<VirtualWorkerState>) -> Response {
    state
        .request_log
        .lock()
        .unwrap()
        .push("/v1/models".to_string());
    let mut card = json!({
        "id": model(&state.replay_case_store),
        "object": "model",
        "owned_by": "virtual-worker"
    });
    // A vLLM server's card names where the model was loaded from, which is where the
    // router then loads its tokenizer from.
    if let Some(tokenizer) = tokenizer(&state) {
        card["root"] = json!(tokenizer);
    }
    Json(json!({"object": "list", "data": [card]})).into_response()
}

async fn generate_handler(
    State(state): State<VirtualWorkerState>,
    Json(body): Json<Value>,
) -> Response {
    replay("/generate", state, body).await
}

async fn chat_handler(
    State(state): State<VirtualWorkerState>,
    Json(body): Json<Value>,
) -> Response {
    replay("/v1/chat/completions", state, body).await
}

async fn completion_handler(
    State(state): State<VirtualWorkerState>,
    Json(body): Json<Value>,
) -> Response {
    replay("/v1/completions", state, body).await
}

async fn responses_handler(
    State(state): State<VirtualWorkerState>,
    Json(body): Json<Value>,
) -> Response {
    replay("/v1/responses", state, body).await
}

async fn replay(endpoint: &str, state: VirtualWorkerState, body: Value) -> Response {
    let arrived = std::time::Instant::now();
    state.request_log.lock().unwrap().push(endpoint.to_string());

    // A miss means Atomesh sent a request this fixture set does not describe,
    // which should be visible as a backend error in the calling test. In cache
    // mode the fixture of an endpoint answers every prompt sent to it.
    let store = &state.replay_case_store;
    let engine = state.engine.as_ref();
    let matched = store.match_request(endpoint, &body);
    let Some(case) = matched.or_else(|| engine.and_then(|_| store.for_endpoint(endpoint))) else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({
                "error": format!("no replay fixture matched {}", endpoint)
            })),
        )
            .into_response();
    };

    // An OpenAI API ends a stream with the usage only if the request asks for it.
    let asked = body.pointer("/stream_options/include_usage");
    let usage = endpoint == "/generate" || asked.and_then(Value::as_bool) == Some(true);
    // A fixture is answered as it asks to be; in cache mode a request, as it asks itself.
    let (answering, streams) = match engine {
        Some(engine) => {
            let streams = body.get("stream").and_then(Value::as_bool);
            // The body is given up there: a unit can take minutes to get to a request,
            // and a prompt of 100,000 ids is megabytes as parsed JSON.
            match serve(&state, engine, endpoint, body, arrived).await {
                Ok(serving) => (serving, streams.unwrap_or(false)),
                Err((status, reason)) => {
                    return (status, Json(json!({"error": reason}))).into_response();
                }
            }
        }
        None => (None, case.is_streaming()),
    };
    let mut answered = case.expected_response.body.clone();
    if answering.is_some() && endpoint == "/v1/chat/completions" {
        answered = chat_shape(answered, streams);
    }
    if streams {
        return streaming_response(answered, endpoint, answering, usage);
    }

    let status = StatusCode::from_u16(case.expected_response.status)
        .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    if let Some(Serving { answering, says }) = answering {
        report(endpoint, &mut answered, &answering.finish().await, &says);
    }
    (status, Json(answered)).into_response()
}

/// A chat fixture's answer in the shape a request asks for: the chunks of a stream carry
/// each choice's message as its `delta`, an answer sent whole as its `message`.
fn chat_shape(mut answer: Value, stream: bool) -> Value {
    let (from, to, object) = match stream {
        true => ("message", "delta", "chat.completion.chunk"),
        false => ("delta", "message", "chat.completion"),
    };
    let reshape = |answer: &mut Value| {
        let choices = answer.get_mut("choices").and_then(Value::as_array_mut);
        for choice in choices.into_iter().flatten() {
            let Some(choice) = choice.as_object_mut() else {
                continue;
            };
            if let Some(mut message) = choice.remove(from) {
                if !stream && message.get("role").is_none() && message.is_object() {
                    message["role"] = json!("assistant");
                }
                choice.insert(to.into(), message);
            }
        }
        if answer.get("object").is_some() {
            answer["object"] = json!(object);
        }
    };
    match answer.as_array_mut() {
        Some(chunks) => chunks.iter_mut().for_each(reshape),
        None => reshape(&mut answer),
    }
    answer
}

/// A request a worker in cache mode is answering, and what the engine the worker stands for
/// says of it beside the counts of the unit that serves it.
struct Serving {
    answering: Answering,
    says: Says,
}

enum Says {
    /// The unit's own reuse: a request served whole, and a vLLM prefill engine's leg.
    Own,
    /// An ATOM prefill engine answers with the hand-off for the decode engine: its
    /// `kv_transfer_params`, with its reuse, and the prompt's ids when the router asks
    /// for them.
    Handoff {
        kv_transfer_params: Value,
        prompt: Option<Vec<u32>>,
    },
    /// A vLLM decode engine counts as cached every prompt token it did not compute, and it
    /// computes the last one alone.
    AllButLast,
    /// An ATOM decode engine reports the reuse of the prefill engine, which the hand-off
    /// told it.
    Prefills(u64),
}

/// The token ids in a JSON array.
fn ids(ids: &Value) -> Option<Vec<u32>> {
    let id = |id: &Value| id.as_u64().and_then(|id| u32::try_from(id).ok());
    ids.as_array()?.iter().map(id).collect()
}

/// Starts to serve a request in cache mode by its prompt's tokens, which are the tokens
/// the router routes it by: with the answer of as many tokens as it asks for at most, on
/// the DP rank it names. Returns when the first token of the answer is out. A request
/// whose tokens the worker cannot derive (a text or a chat without a tokenizer, a model
/// other than the worker's, media) is refused with 422; only `/v1/responses`, which the
/// router places by its text, is left to the fixture (None).
///
/// A request that carries `kv_transfer_params` is one leg of a P/D pair, as the router
/// sends them to the workers of a vLLM or an ATOM backend: the prefill leg
/// (`do_remote_decode`) or the decode leg (`do_remote_prefill`). A decode leg whose blocks
/// do not come is an error, and so is a request the router would have refused, with the
/// router's status and reason: its tokens are not known, and the fixture's answer without
/// a usage would pass for an engine's.
///
/// The request `arrived` at the worker a while ago: what tokenizing it took counts, under
/// the service-time model, as part of the time a server reads a request in.
async fn serve(
    state: &VirtualWorkerState,
    engine: &Arc<VirtualEngine>,
    endpoint: &str,
    body: Value,
    arrived: std::time::Instant,
) -> Result<Option<Serving>, (StatusCode, String)> {
    // The body is read for what the request asks and then given up, before the prompt
    // is tokenized and before the unit is waited for: as parsed JSON a token id of a
    // prompt takes some twenty times the memory it takes as an id.
    let config = engine.config();
    let kv = body.get("kv_transfer_params");
    let kv = kv.filter(|kv| kv.is_object() && config.backend != Backend::Sglang);
    let flag = |name: &str| kv.is_some_and(|kv| kv[name] == true);
    let (prefills, decodes) = (flag("do_remote_decode"), flag("do_remote_prefill"));
    // An ATOM decode engine takes the prompt's ids from the hand-off when they come with it.
    let carried = kv.filter(|_| decodes && !prefills);
    let carried = carried.and_then(|kv| ids(&kv["prompt_token_ids"]));
    let asked = [
        "/max_tokens",
        "/max_completion_tokens",
        "/sampling_params/max_new_tokens",
    ]
    .iter()
    .find_map(|at| body.pointer(at)?.as_u64());
    let rank = body.get("data_parallel_rank").and_then(Value::as_u64);
    let rank = rank.map(|rank| usize::try_from(rank).unwrap_or(usize::MAX));
    let returns_ids = body.get("return_token_ids").and_then(Value::as_bool) == Some(true);
    let (leg, mut says) = match kv {
        Some(kv) if prefills => prefill_leg(state, config.backend, kv),
        Some(kv) if decodes => decode_leg(state, config, kv),
        _ => (Leg::Whole, Says::Own),
    };
    // What the router's tokenizer is given of the request, where its ids did not come.
    let text = match (&carried, &state.tokens) {
        (None, Some(_)) => Some(Bytes::from(serde_json::to_vec(&body).unwrap_or_default())),
        _ => None,
    };
    drop(body);
    let prompt = match (carried, &state.tokens, text) {
        (Some(prompt), ..) => Some(prompt),
        (None, Some(tokens), Some(text)) => {
            tokens.of_bytes(endpoint, text).await.map_err(|refused| {
                let status = StatusCode::from_u16(refused.status);
                (status.unwrap_or(StatusCode::BAD_REQUEST), refused.reason)
            })?
        }
        _ => None,
    };
    let Some(prompt) = prompt else {
        // The router routes `/v1/responses` by its text: the fixture answers it. A request
        // of the other APIs without tokens cannot be modelled, and the fixture's answer in
        // no time and without a usage would pass for a unit's.
        return match endpoint {
            "/v1/responses" => Ok(None),
            _ => Err((StatusCode::UNPROCESSABLE_ENTITY, UNMODELLED.into())),
        };
    };
    // As an engine, a unit serves no prompt past its context and ends the answer where
    // the context does, whatever the request asks for: the answer's ids are allocated.
    let context = config.context_length;
    if prompt.len() > context {
        let long = format!(
            "the prompt has {} tokens, the context length is {context}",
            prompt.len()
        );
        return Err((StatusCode::BAD_REQUEST, long));
    }
    let asked = asked.map(|asked| usize::try_from(asked).unwrap_or(usize::MAX));
    let tokens = asked.unwrap_or(config.output_tokens);
    let tokens = tokens.min(context - prompt.len());
    if let Some(rank) = rank.filter(|rank| *rank >= config.dp_size) {
        let ranks = config.dp_size;
        let unknown = format!("data_parallel_rank {rank}: the worker has {ranks} DP ranks");
        return Err((StatusCode::BAD_REQUEST, unknown));
    }
    let output = answer(&prompt, tokens);
    let request = Request::of_tokens(&prompt, output, config.block_tokens);
    let request = request.spent(arrived.elapsed());
    // The engine has the prompt in the request: the worker keeps its ids only for the
    // hand-off that is to carry them.
    if let Says::Handoff { prompt: ids, .. } = &mut says {
        *ids = returns_ids.then_some(prompt);
    }
    let answering = engine.run_request(rank, request, leg).await;
    let answering = answering.map_err(|reason| (StatusCode::BAD_GATEWAY, reason))?;
    Ok(Some(Serving { answering, says }))
}

/// The prefill leg of a pair, which the router caps at one token. A vLLM engine is told
/// the id of the transfer by the router; an ATOM engine names it itself, in the hand-off
/// it answers with, which the router passes on to the decode engine.
fn prefill_leg(state: &VirtualWorkerState, backend: Backend, kv: &Value) -> (Leg, Says) {
    if backend != Backend::Atom {
        let transfer = kv["transfer_id"].as_str().map(str::to_string);
        return (Leg::Prefill { transfer }, Says::Own);
    }
    let transfer = state.transfers.fetch_add(1, Ordering::Relaxed);
    let transfer = format!("virtual-{}-{transfer}", state.addr.port());
    let kv_transfer_params = json!({"do_remote_prefill": true, "do_remote_decode": false,
        "remote_engine_id": format!("http://{}", state.addr),
        "remote_host": state.addr.ip().to_string(), "remote_port": state.addr.port(),
        "tp_size": 1, "transfer_id": transfer});
    // The prompt's ids, if the request asks for them, are added when they are known.
    let says = Says::Handoff {
        kv_transfer_params,
        prompt: None,
    };
    let transfer = Some(transfer);
    (Leg::Prefill { transfer }, says)
}

/// The decode leg of a pair. A vLLM engine receives the blocks it does not hold from the
/// prefill engine at the bootstrap address the router names, when that engine has
/// computed them; an ATOM engine gets the request after the prefill engine has answered,
/// with its hand-off, and receives every block.
fn decode_leg(state: &VirtualWorkerState, config: &EngineConfig, kv: &Value) -> (Leg, Says) {
    if config.backend == Backend::Atom {
        let reused = kv["prefix_cache_hit_tokens"].as_u64().unwrap_or(0);
        return (Leg::Decode(Handoff::ready(false)), Says::Prefills(reused));
    }
    // Without the service-time model nothing takes time, and nothing is waited for.
    let handoff = match config.service {
        Some(_) => Handoff {
            prefilled: prefilled(&state.client, kv),
            reuses_own: true,
        },
        None => Handoff::ready(true),
    };
    (Leg::Decode(handoff), Says::AllButLast)
}

/// Waits for the prefill engine of a vLLM pair to have computed the blocks of a transfer.
fn prefilled(client: &reqwest::Client, kv: &Value) -> BoxFuture<'static, Result<(), String>> {
    let named = kv["remote_bootstrap_addr"]
        .as_str()
        .zip(kv["transfer_id"].as_str());
    let Some((prefill, transfer)) = named else {
        let unnamed = format!("no remote_bootstrap_addr and transfer_id in {kv}");
        return Box::pin(std::future::ready(Err(unnamed)));
    };
    let url = format!("{}/kv_transfer/{transfer}", prefill.trim_end_matches('/'));
    let request = client.get(&url);
    Box::pin(async move {
        let answered = request.send().await;
        let answered = answered.map_err(|error| format!("{url}: {error}"))?;
        match answered.status().is_success() {
            true => Ok(()),
            false => Err(format!("{url}: {}", answered.status())),
        }
    })
}

/// Adds what the engine reused to a response, where an engine behind `endpoint` reports
/// it: SGLang's `/generate` in `meta_info`, beside the answer's ids, and the OpenAI APIs
/// in `usage`; and what the engine `says` of a leg of a P/D pair.
fn report(endpoint: &str, answered: &mut Value, served: &Served, says: &Says) {
    let (prompt, completion) = (served.prompt_tokens, served.output_ids.len());
    let cached = match says {
        Says::Own | Says::Handoff { .. } => served.cached_tokens,
        Says::AllButLast => prompt.saturating_sub(1),
        Says::Prefills(reused) => *reused as usize,
    };
    let Some(answered) = answered.as_object_mut() else {
        return;
    };
    if let Says::Handoff {
        kv_transfer_params,
        prompt,
    } = says
    {
        let mut handoff = kv_transfer_params.clone();
        handoff["dp_rank"] = json!(served.rank);
        handoff["prefix_cache_hit_tokens"] = json!(served.cached_tokens);
        answered.insert("kv_transfer_params".into(), handoff);
        if let Some(prompt) = prompt {
            answered.insert("prompt_token_ids".into(), json!(prompt));
        }
    }
    if endpoint != "/generate" {
        let usage = json!({"prompt_tokens": prompt, "completion_tokens": completion,
            "total_tokens": prompt + completion,
            "prompt_tokens_details": {"cached_tokens": cached}});
        answered.insert("usage".into(), usage);
        return;
    }
    answered.insert("output_ids".into(), json!(served.output_ids));
    let meta_info = answered.entry("meta_info").or_insert_with(|| json!({}));
    if let Some(meta_info) = meta_info.as_object_mut() {
        meta_info.insert("prompt_tokens".into(), json!(prompt));
        meta_info.insert("completion_tokens".into(), json!(completion));
        meta_info.insert("cached_tokens".into(), json!(cached));
    }
}

/// A fixture's answer as server-sent events. In cache mode its chunks are sent when the
/// first token is out and the stream ends when the last is, with the `usage` before its
/// end where an engine reports it: with the last chunk of `/generate`, sent again, and in
/// a chunk of its own after the last of an OpenAI API.
fn streaming_response(
    answer: Value,
    endpoint: &str,
    answering: Option<Serving>,
    usage: bool,
) -> Response {
    let items = match answer {
        Value::Array(items) => items,
        body => vec![body],
    };
    let event = |item: &Value| Ok::<_, Infallible>(Event::default().data(item.to_string()));
    let last = answering.map(|Serving { answering, says }| {
        let (endpoint, generate) = (endpoint.to_string(), endpoint == "/generate");
        let last = items.last().filter(|_| generate).cloned();
        let mut last = last.unwrap_or_else(|| json!({"choices": []}));
        async move {
            let served = answering.finish().await;
            usage.then(|| {
                report(&endpoint, &mut last, &served, &says);
                event(&last)
            })
        }
    });
    let chunks: Vec<_> = items.iter().map(event).collect();
    let usage = stream::iter(last).then(|last| last);
    let usage = usage.filter_map(|usage| async move { usage });
    let done = stream::iter([Ok(Event::default().data("[DONE]"))]);

    Sse::new(stream::iter(chunks).chain(usage).chain(done))
        .keep_alive(KeepAlive::default())
        .into_response()
}

fn model(replay_case_store: &ReplayCaseStore) -> String {
    replay_case_store
        .first()
        .map(|case| case.model.clone())
        .unwrap_or_else(|| "virtual-model".to_string())
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use std::time::{Duration, Instant};

    use super::*;
    use crate::{
        service_model::Calibration,
        virtual_workers::{engine::tests::word_tokenizer, KvEventConfig, ServiceConfig},
    };

    fn fixture(name: &str) -> MockCase {
        let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures");
        MockCase::from_fixture(fixtures.join(name)).unwrap()
    }

    async fn answer_of(request: reqwest::RequestBuilder) -> (u16, Value) {
        let response = request.send().await.unwrap();
        let status = response.status().as_u16();
        (status, response.json().await.unwrap_or(Value::Null))
    }

    async fn post(url: &str, endpoint: &str, body: &Value) -> (u16, Value) {
        let client = reqwest::Client::new();
        answer_of(client.post(format!("{url}{endpoint}")).json(body)).await
    }

    async fn get(url: &str, path: &str) -> (u16, Value) {
        answer_of(reqwest::Client::new().get(format!("{url}{path}"))).await
    }

    /// A worker takes a prompt of hundreds of thousands of tokens, whose request is
    /// longer than the 2 MB a server takes unasked.
    #[tokio::test]
    async fn a_worker_takes_a_prompt_of_megabytes() {
        let config = EngineConfig::default();
        let mut worker =
            VirtualWorker::new(fixture("http_regular_generate.json")).with_engine(config);
        let url = worker.start().await.unwrap();
        let prompt: Vec<u32> = (0..400_000).map(|id| 10_000 + id % 20_000).collect();
        let request = json!({"input_ids": prompt, "sampling_params": {"max_new_tokens": 1}});
        assert!(request.to_string().len() > 2 << 20);
        let (status, answer) = post(&url, "/generate", &request).await;
        assert_eq!(status, 200, "{answer}");
        assert_eq!(answer["meta_info"]["prompt_tokens"], 400_000);
        worker.stop().await;
    }

    /// A `/generate` request's `input_ids` are its prompt: the worker answers with the
    /// fixture, and reports as an SGLang engine does what the DP rank the request names
    /// reused of them, with the answer's ids, which the next turn's prompt goes on with.
    #[tokio::test]
    async fn a_worker_in_cache_mode_reports_what_it_reused_of_a_prompt() {
        let config = EngineConfig {
            block_tokens: 4,
            dp_size: 2,
            ..Default::default()
        };
        let mut worker =
            VirtualWorker::new(fixture("http_regular_generate.json")).with_engine(config);
        let url = worker.start().await.unwrap();
        let request = |ids: &[u32], rank: u32| {
            json!({"input_ids": ids, "sampling_params": {"max_new_tokens": 7},
                "data_parallel_rank": rank})
        };
        let prompt: Vec<u32> = (100..110).collect();
        let (status, first) = post(&url, "/generate", &request(&prompt, 1)).await;
        assert_eq!(status, 200);
        assert_eq!(first["text"], "Hello from the virtual worker.");
        let usage = json!({"finish_reason": {"type": "stop", "reason": "length"},
            "prompt_tokens": 10, "completion_tokens": 7, "cached_tokens": 0});
        assert_eq!(first["meta_info"], usage);
        let output: Vec<u32> = serde_json::from_value(first["output_ids"].clone()).unwrap();
        assert_eq!(output.len(), 7);

        // The 10 + 7 tokens of the first turn fill 4 blocks of 4.
        let next = [prompt.as_slice(), &output, &[1, 2, 3]].concat();
        let (_, second) = post(&url, "/generate", &request(&next, 1)).await;
        let reused = |answer: &Value| answer["meta_info"]["cached_tokens"].clone();
        assert_eq!(
            (reused(&second), &second["meta_info"]["prompt_tokens"]),
            (json!(16), &json!(20))
        );
        let (_, other_rank) = post(&url, "/generate", &request(&next, 0)).await;
        assert_eq!(reused(&other_rank), 0);

        let (_, info) = get(&url, "/get_server_info").await;
        assert_eq!(info["dp_size"], 2);
        let (_, stats) = get(&url, "/cache_stats").await;
        let served = json!({"requests": 2, "prompt_tokens": 30, "cached_tokens": 16,
            "received_tokens": 0, "device_blocks": 6, "lower_blocks": 0});
        assert_eq!(stats["units"][1], served);

        // A rank the worker does not have is refused, not served by another.
        let (status, astray) = post(&url, "/generate", &request(&next, 2)).await;
        assert_eq!(status, 400, "{astray}");
        let reason = astray["error"].as_str().unwrap();
        assert!(reason.contains("data_parallel_rank 2"), "{reason}");
        let (_, after) = get(&url, "/cache_stats").await;
        assert_eq!(after, stats);
        worker.stop().await;
    }

    /// A unit has a context: the worker reports it, refuses a prompt past it, and ends an
    /// answer where it ends, however many tokens the request asks for.
    #[tokio::test]
    async fn an_answer_ends_with_the_context() {
        let config = EngineConfig {
            block_tokens: 4,
            context_length: 20,
            ..Default::default()
        };
        let mut worker =
            VirtualWorker::new(fixture("http_regular_generate.json")).with_engine(config);
        let url = worker.start().await.unwrap();
        let (_, info) = get(&url, "/get_server_info").await;
        assert_eq!(info["context_length"], 20);
        let request = |tokens: u32, most: u64| {
            let ids: Vec<u32> = (0..tokens).collect();
            json!({"input_ids": ids, "sampling_params": {"max_new_tokens": most}})
        };
        // The most the router's own reading of a request lets through.
        let all = u64::from(u32::MAX);
        for (prompt, most, answered) in [(12, all, 8), (12, 3, 3), (20, all, 0)] {
            let (status, served) = post(&url, "/generate", &request(prompt, most)).await;
            assert_eq!(status, 200, "{served}");
            assert_eq!(served["meta_info"]["completion_tokens"], answered);
            assert_eq!(served["output_ids"].as_array().unwrap().len(), answered);
        }
        let (status, long) = post(&url, "/generate", &request(21, 1)).await;
        assert_eq!(status, 400, "{long}");
        let reason = long["error"].as_str().unwrap();
        assert!(reason.contains("context length is 20"), "{reason}");
        let (_, stats) = get(&url, "/cache_stats").await;
        assert_eq!(stats["units"][0]["requests"], 3);
        worker.stop().await;
    }

    /// A prompt sent as text is encoded as the router encodes it, with the special tokens,
    /// and a chat is rendered with the tokenizer's template first; an OpenAI API reports
    /// the reuse in `usage`. Without a tokenizer the worker knows the tokens of neither
    /// and refuses both: the fixture's answer would pass for a unit's. So it refuses a
    /// chat of a model it has no tokenizer of.
    #[tokio::test]
    async fn a_text_prompt_and_a_chat_are_tokenized_as_the_router_tokenizes_them() {
        let cases = ["http_regular_completion.json", "http_regular_chat.json"].map(fixture);
        let model = cases[0].model.as_str();
        for tokenizer in [Some(word_tokenizer("http")), None] {
            let config = EngineConfig {
                block_tokens: 4,
                output_tokens: 3,
                tokenizer: tokenizer.clone(),
                ..Default::default()
            };
            let store = ReplayCaseStore::new(cases.to_vec());
            let mut worker = VirtualWorker::with_replay_case_store(store).with_engine(config);
            let url = worker.start().await.unwrap();
            let usage = |prompt: u64, cached: u64| {
                json!({"prompt_tokens": prompt, "completion_tokens": 3,
                    "total_tokens": prompt + 3, "prompt_tokens_details": {"cached_tokens": cached}})
            };
            let completion = json!({"model": model, "prompt": "a b c d e f g h i"});
            let turn = json!({"role": "user", "content": "a b c d e f g"});
            let chat = json!({"model": model, "messages": [turn]});
            if tokenizer.is_none() {
                let both = [
                    ("/v1/completions", &completion),
                    ("/v1/chat/completions", &chat),
                ];
                for (endpoint, body) in both {
                    let (status, refused) = post(&url, endpoint, body).await;
                    assert_eq!(status, 422, "{endpoint} {refused}");
                    assert_eq!(refused["error"], UNMODELLED);
                }
                let (_, stats) = get(&url, "/cache_stats").await;
                assert_eq!(stats["units"][0]["requests"], 0);
                worker.stop().await;
                continue;
            }
            post(&url, "/v1/completions", &completion).await;
            let (status, again) = post(&url, "/v1/completions", &completion).await;
            assert_eq!(status, 200);
            assert_eq!(again["choices"], cases[0].expected_response.body["choices"]);
            // `<s>` and the nine words: 10 tokens, 8 of them in the 2 blocks reused.
            assert_eq!(again["usage"], usage(10, 8));

            // `<s> user a b c d e f g assistant`, 10 tokens: no block of the completion.
            let (status, first) = post(&url, "/v1/chat/completions", &chat).await;
            assert_eq!(status, 200);
            assert_eq!(first["choices"], cases[1].expected_response.body["choices"]);
            assert_eq!(first["usage"], usage(10, 0));
            // The next turn goes on with the answer the client keeps, `h i`, not with the
            // ids the engine answered: of its 15 tokens the unit holds the first 2 blocks.
            let next = json!({"model": model, "messages": [turn,
                {"role": "assistant", "content": "h i"}, {"role": "user", "content": "a"}]});
            let (_, second) = post(&url, "/v1/chat/completions", &next).await;
            assert_eq!(second["usage"], usage(15, 8));
            // Another model's chat has no tokens here.
            let other = json!({"model": "other", "messages": [turn]});
            let (status, unknown) = post(&url, "/v1/chat/completions", &other).await;
            assert_eq!((status, &unknown["error"]), (422, &json!(UNMODELLED)));

            // The worker names its tokenizer, for the router to load: as an SGLang server
            // and as a vLLM server do.
            let named = tokenizer.as_ref().map(|path| json!(path));
            let (_, info) = get(&url, "/get_model_info").await;
            assert_eq!(info.get("tokenizer_path"), named.as_ref());
            let (_, models) = get(&url, "/v1/models").await;
            assert_eq!(models["data"][0]["id"], model);
            assert_eq!(models["data"][0].get("root"), named.as_ref());
            worker.stop().await;
        }
    }

    /// A chat the router would have refused, as one that asks for no token, is refused by
    /// a worker in cache mode with the router's status and reason, not answered from the
    /// fixture as if an engine had served it. An SGLang `/generate` that asks for none is
    /// served, with no token of an answer.
    #[tokio::test]
    async fn a_request_the_router_refuses_is_refused_by_a_worker_in_cache_mode() {
        let cases = ["http_regular_generate.json", "http_regular_chat.json"].map(fixture);
        let config = EngineConfig {
            block_tokens: 4,
            tokenizer: Some(word_tokenizer("refused_http")),
            ..Default::default()
        };
        let store = ReplayCaseStore::new(cases.to_vec());
        let mut worker = VirtualWorker::with_replay_case_store(store).with_engine(config);
        let url = worker.start().await.unwrap();
        let turn = json!({"role": "user", "content": "a b c"});
        for model in cases.iter().map(|case| case.model.as_str()) {
            let chat = json!({"model": model, "max_tokens": 0, "messages": [turn]});
            let (status, refused) = post(&url, "/v1/chat/completions", &chat).await;
            assert_eq!(status, 400, "{refused}");
            let reason = refused["error"].as_str().unwrap();
            assert!(reason.contains("tokens"), "{reason}");
        }
        let none = json!({"input_ids": [1, 2, 3, 4, 5],
            "sampling_params": {"max_new_tokens": 0}});
        let (status, served) = post(&url, "/generate", &none).await;
        assert_eq!(status, 200);
        let counts = |name: &str| served["meta_info"][name].clone();
        assert_eq!(
            (counts("prompt_tokens"), counts("completion_tokens")),
            (json!(5), json!(0))
        );
        // The refused chats reached no unit.
        let (_, stats) = get(&url, "/cache_stats").await;
        assert_eq!(stats["units"][0]["requests"], 1);
        worker.stop().await;
    }

    /// A client that closes its connection aborts its request: the one slot of the unit
    /// is free for the next request long before the first would have ended.
    #[tokio::test]
    async fn a_request_is_aborted_when_its_client_goes_away() {
        // A step of 1000 tokens takes a second here: 30,000 tokens, half a minute.
        let mut table = crate::service_model::tests::table();
        table.fingerprint.max_num_seqs = 1;
        table.prefill_step_ms = vec![(1000, 1000.0)];
        let service = ServiceConfig {
            serving: table.fingerprint.clone(),
            table,
        };
        let config = EngineConfig {
            service: Some(service),
            ..Default::default()
        };
        let case = fixture("http_regular_generate.json");
        let mut worker = VirtualWorker::new(case).with_engine(config);
        let url = worker.start().await.unwrap();
        let request =
            |ids: &[u32]| json!({"input_ids": ids, "sampling_params": {"max_new_tokens": 1}});
        let long: Vec<u32> = (0..30_000).collect();
        let impatient = reqwest::Client::builder().timeout(Duration::from_millis(300));
        let sent = impatient.build().unwrap().post(format!("{url}/generate"));
        let gone = sent.json(&request(&long)).send().await;
        assert!(gone.unwrap_err().is_timeout());
        // The next request waits for the step in flight, a second at most, not for the
        // half minute the unit's one slot would have been taken.
        let sent = Instant::now();
        let (status, served) = post(&url, "/generate", &request(&[1, 2, 3, 4])).await;
        let took = sent.elapsed();
        assert_eq!(status, 200, "{served}");
        assert!(took < Duration::from_secs(15), "{took:?}");
        // The unit served one request: the one that was aborted is not counted.
        let (_, stats) = get(&url, "/cache_stats").await;
        assert_eq!(stats["units"][0]["requests"], 1);
        worker.stop().await;
    }

    /// The data of the events of a stream.
    async fn events(url: &str, endpoint: &str, body: &Value) -> Vec<Value> {
        let request = reqwest::Client::new().post(format!("{url}{endpoint}"));
        let events = request
            .json(body)
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        let data = events
            .lines()
            .filter_map(|line| line.strip_prefix("data: "));
        data.map(|data| serde_json::from_str(data).unwrap_or(json!(data)))
            .collect()
    }

    /// A chat that asks for a stream gets the fixture's answer as a chunk, then the usage
    /// in a chunk of its own if it asks for it, as an OpenAI API sends it; whichever of the
    /// two shapes the fixture has.
    #[tokio::test]
    async fn a_chat_is_streamed_in_chunks_with_the_usage_it_asks_for() {
        let fixtures = ["http_regular_chat.json", "http_regular_chat_streaming.json"];
        for (fixture_name, content) in fixtures.into_iter().zip([
            "I am your father",
            "Hello from the streaming virtual worker.",
        ]) {
            let case = fixture(fixture_name);
            let config = EngineConfig {
                block_tokens: 4,
                output_tokens: 3,
                tokenizer: Some(word_tokenizer("stream")),
                ..Default::default()
            };
            let mut worker = VirtualWorker::new(case.clone()).with_engine(config);
            let url = worker.start().await.unwrap();
            let chat = |stream: bool, usage: bool| {
                let mut chat = json!({"model": case.model, "stream": stream, "messages":
                    [{"role": "user", "content": "a b c d e f g"}]});
                if usage {
                    chat["stream_options"] = json!({"include_usage": true});
                }
                chat
            };
            let endpoint = "/v1/chat/completions";
            let streamed = events(&url, endpoint, &chat(true, true)).await;
            let [chunk, usage, done] = &streamed[..] else {
                panic!("{streamed:?}");
            };
            assert_eq!(chunk["object"], "chat.completion.chunk");
            assert_eq!(chunk["choices"][0]["delta"]["content"], content);
            assert_eq!(chunk["choices"][0].get("message"), None);
            let counted = json!({"prompt_tokens": 10, "completion_tokens": 3,
                "total_tokens": 13, "prompt_tokens_details": {"cached_tokens": 0}});
            assert_eq!(usage, &json!({"choices": [], "usage": counted}));
            assert_eq!(done, "[DONE]");
            // The same chat again reuses the 2 blocks of its prompt; it asks for no usage.
            let streamed = events(&url, endpoint, &chat(true, false)).await;
            assert_eq!(streamed.len(), 2, "{streamed:?}");
            assert_eq!(streamed[0]["choices"][0]["delta"]["content"], content);
            // Not streamed, the answer is whole, with the usage.
            let (_, whole) = post(&url, endpoint, &chat(false, false)).await;
            assert_eq!(whole["object"], "chat.completion");
            let message = &whole["choices"][0]["message"];
            assert_eq!(
                (&message["role"], &message["content"]),
                (&json!("assistant"), &json!(content))
            );
            assert_eq!(whole["usage"]["prompt_tokens_details"]["cached_tokens"], 8);
            worker.stop().await;
        }
    }

    /// With the service-time model a request that asks for a stream gets the fixture's
    /// chunk when its first token is out, which takes the steps of the prompt it missed,
    /// and its usage when the last is.
    #[tokio::test]
    async fn a_timed_worker_streams_the_answer_as_its_tokens_come() {
        let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures");
        let table = Calibration::load(fixtures.join("service_calibration.json")).unwrap();
        let service = ServiceConfig {
            serving: table.fingerprint.clone(),
            table,
        };
        let config = EngineConfig {
            service: Some(service),
            ..Default::default()
        };
        let case = fixture("http_regular_generate.json");
        let mut worker = VirtualWorker::new(case.clone()).with_engine(config);
        let url = worker.start().await.unwrap();
        let prompt: Vec<u32> = (0..4096).collect();
        let request = json!({"input_ids": prompt, "stream": true,
            "sampling_params": {"max_new_tokens": 3}});
        let client = reqwest::Client::new();
        // The first token: read 1, two steps of 2048 tokens 40.5, first decode step 8.
        // The last: two decode steps of 4 more. Then the 16 tokens missed take 0.5.
        for (first_token, last_token, cached) in [(49, 57, 0), (9, 17, 4080)] {
            let sent = Instant::now();
            let request = client.post(format!("{url}/generate")).json(&request);
            let response = request.send().await.unwrap();
            let first = sent.elapsed();
            let events = response.text().await.unwrap();
            let last = sent.elapsed();
            assert!(first >= Duration::from_millis(first_token), "{first:?}");
            assert!(last >= Duration::from_millis(last_token), "{last:?}");
            let events: Vec<&str> = events
                .lines()
                .filter_map(|l| l.strip_prefix("data: "))
                .collect();
            let [chunk, usage, "[DONE]"] = events[..] else {
                panic!("{events:?}");
            };
            let chunk: Value = serde_json::from_str(chunk).unwrap();
            assert_eq!(chunk, case.expected_response.body);
            let usage: Value = serde_json::from_str(usage).unwrap();
            assert_eq!(usage["text"], case.expected_response.body["text"]);
            let reported = &usage["meta_info"];
            let counts = ["prompt_tokens", "completion_tokens", "cached_tokens"];
            let counts = counts.map(|count| reported[count].as_u64().unwrap());
            assert_eq!(counts, [4096, 3, cached]);
        }
        worker.stop().await;
    }

    /// A stream that asks for no usage ends all the same when its last token is out, not
    /// with its first chunk.
    #[tokio::test]
    async fn a_stream_without_usage_ends_when_its_last_token_is_out() {
        let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures");
        let table = Calibration::load(fixtures.join("service_calibration.json")).unwrap();
        let service = ServiceConfig {
            serving: table.fingerprint.clone(),
            table,
        };
        let config = EngineConfig {
            tokenizer: Some(word_tokenizer("timed")),
            service: Some(service),
            ..Default::default()
        };
        let case = fixture("http_regular_chat.json");
        let mut worker = VirtualWorker::new(case.clone()).with_engine(config);
        let url = worker.start().await.unwrap();
        // `<s> user`, 4093 words and `assistant`: 4096 tokens, answered with 13.
        let asked = json!({"role": "user", "content": vec!["a"; 4093].join(" ")});
        let chat = json!({"model": case.model, "stream": true, "max_tokens": 13,
            "messages": [asked]});
        let sent = Instant::now();
        let request = reqwest::Client::new().post(format!("{url}/v1/chat/completions"));
        let response = request.json(&chat).send().await.unwrap();
        let first = sent.elapsed();
        let events = response.text().await.unwrap();
        let last = sent.elapsed();
        // The first token after 49.5 ms, as a `/generate` request's; 12 more take 48.
        assert!(first >= Duration::from_millis(49), "{first:?}");
        assert!(last >= Duration::from_millis(97), "{last:?}");
        let events: Vec<&str> = events
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .collect();
        let [chunk, "[DONE]"] = events[..] else {
            panic!("{events:?}");
        };
        let chunk: Value = serde_json::from_str(chunk).unwrap();
        assert_eq!(chunk["choices"][0]["delta"]["content"], "I am your father");
        worker.stop().await;
    }

    /// A chat of `<s> user`, seven words and `assistant`, 10 tokens, that asks for 5.
    fn pair_chat(model: &str) -> Value {
        json!({"model": model, "max_tokens": 5, "messages":
            [{"role": "user", "content": "a b c d e f g"}]})
    }

    /// A prefill and a decode worker that stand for `backend`, with blocks of 4 tokens.
    async fn pair(backend: Backend, name: &str) -> ([VirtualWorker; 2], [String; 2], MockCase) {
        let case = fixture("http_pd_chat.json");
        let mut workers = [PdRole::Prefill, PdRole::Decode].map(|role| {
            let config = EngineConfig {
                block_tokens: 4,
                tokenizer: Some(word_tokenizer(name)),
                backend,
                role: Some(role),
                ..Default::default()
            };
            VirtualWorker::new(case.clone()).with_engine(config)
        });
        let prefill = workers[0].start().await.unwrap();
        let decode = workers[1].start().await.unwrap();
        (workers, [prefill, decode], case)
    }

    fn usage(prompt: u64, completion: u64, cached: u64) -> Value {
        json!({"prompt_tokens": prompt, "completion_tokens": completion,
            "total_tokens": prompt + completion,
            "prompt_tokens_details": {"cached_tokens": cached}})
    }

    /// What the unit of a worker served: its requests, and their prompt tokens, those it
    /// held and those it received.
    async fn unit_counts(url: &str) -> [u64; 4] {
        let (_, stats) = get(url, "/cache_stats").await;
        [
            "requests",
            "prompt_tokens",
            "cached_tokens",
            "received_tokens",
        ]
        .map(|count| stats["units"][0][count].as_u64().unwrap())
    }

    /// The legs of a pair as the router's vLLM adapter writes them. The prefill server
    /// answers its leg with one token and its own reuse. The decode server computes
    /// nothing of the prompt and reports it all as cached but the last token, whatever it
    /// held of it, as a vLLM decode engine does.
    #[tokio::test]
    async fn the_servers_of_a_vllm_pair_serve_the_legs_of_a_request() {
        let (mut workers, [prefill, decode], case) = pair(Backend::Vllm, "vllm-pair").await;
        // The router reads a prefill server's engine ids at its bootstrap port.
        let (_, engine_ids) = get(&prefill, "/query").await;
        assert_eq!(
            engine_ids,
            json!({"0": {"engine_id": format!("{prefill}#0")}})
        );
        let chat = pair_chat(&case.model);
        let endpoint = "/v1/chat/completions";
        for (turn, held) in [0, 8].into_iter().enumerate() {
            let transfer = format!("xfer-{turn}");
            let mut leg = chat.clone();
            leg["kv_transfer_params"] = json!({"do_remote_decode": true,
                "do_remote_prefill": false, "transfer_id": transfer});
            leg["stream"] = json!(false);
            leg["max_tokens"] = json!(1);
            let (status, prefilled) = post(&prefill, endpoint, &leg).await;
            assert_eq!(status, 200);
            assert_eq!(prefilled["usage"], usage(10, 1, held), "turn {turn}");
            assert_eq!(prefilled.get("kv_transfer_params"), None);
            let mut leg = chat.clone();
            leg["kv_transfer_params"] = json!({"do_remote_decode": false,
                "do_remote_prefill": true, "remote_bootstrap_addr": prefill,
                "remote_engine_id": format!("{prefill}#0"), "transfer_id": transfer});
            let (status, answered) = post(&decode, endpoint, &leg).await;
            assert_eq!(status, 200);
            assert_eq!(answered["usage"], usage(10, 5, 9), "turn {turn}");
            assert_eq!(answered["choices"], case.expected_response.body["choices"]);
        }
        // The prefill unit held 2 blocks of the second prompt; so did the decode unit,
        // which received the 9 tokens of the first prompt it did not compute, then 1.
        assert_eq!(unit_counts(&prefill).await, [2, 20, 8, 0]);
        assert_eq!(unit_counts(&decode).await, [2, 20, 8, 10]);
        for worker in &mut workers {
            worker.stop().await;
        }
    }

    /// The legs of a pair as the router's ATOM adapter writes them. The prefill server
    /// answers with the hand-off for the decode server, which carries its reuse, and with
    /// the prompt's ids when the router asks for them. The decode server serves the ids
    /// of the hand-off, receives every block, and reports the prefill server's reuse.
    #[tokio::test]
    async fn the_servers_of_an_atom_pair_serve_the_legs_of_a_request() {
        let (mut workers, [prefill, decode], case) = pair(Backend::Atom, "atom-pair").await;
        // The router pairs a server by the part it states.
        for (url, role) in [(&prefill, "kv_producer"), (&decode, "kv_consumer")] {
            let (_, stated) = get(url, "/kv_transfer_info").await;
            assert_eq!(stated, json!({"kv_role": role, "tp_size": 1}));
        }
        let chat = pair_chat(&case.model);
        let endpoint = "/v1/chat/completions";
        let port = prefill.rsplit(':').next().unwrap().parse::<u16>().unwrap();
        let prompt = json!([0, 11, 2, 3, 4, 5, 6, 7, 8, 12]);
        for (turn, held) in [0, 8].into_iter().enumerate() {
            let mut leg = chat.clone();
            leg["kv_transfer_params"] =
                json!({"do_remote_decode": true, "do_remote_prefill": false});
            leg["stream"] = json!(false);
            leg["max_tokens"] = json!(1);
            leg["return_token_ids"] = json!(turn == 0);
            let (status, prefilled) = post(&prefill, endpoint, &leg).await;
            assert_eq!(status, 200);
            assert_eq!(prefilled["usage"], usage(10, 1, held), "turn {turn}");
            let handoff = json!({"do_remote_prefill": true, "do_remote_decode": false,
                "remote_engine_id": prefill, "remote_host": "127.0.0.1", "remote_port": port,
                "tp_size": 1, "transfer_id": format!("virtual-{port}-{turn}"), "dp_rank": 0,
                "prefix_cache_hit_tokens": held});
            assert_eq!(prefilled["kv_transfer_params"], handoff);
            let echoed = prefilled.get("prompt_token_ids");
            assert_eq!(echoed, (turn == 0).then_some(&prompt), "turn {turn}");

            // The router adds what it knows of the prefill server, and the ids it echoed.
            let mut leg = chat.clone();
            leg["kv_transfer_params"] = handoff;
            leg["kv_transfer_params"]["remote_dp_size"] = json!(1);
            if let Some(echoed) = echoed {
                leg["kv_transfer_params"]["prompt_token_ids"] = echoed.clone();
            }
            let (status, answered) = post(&decode, endpoint, &leg).await;
            assert_eq!(status, 200);
            assert_eq!(answered["usage"], usage(10, 5, held), "turn {turn}");
        }
        assert_eq!(unit_counts(&prefill).await, [2, 20, 8, 0]);
        assert_eq!(unit_counts(&decode).await, [2, 20, 8, 20]);
        // The reuse reported is the one the hand-off states, not what the decode unit
        // held, 8 tokens here; and the ids of a hand-off are the prompt it serves.
        let mut leg = chat.clone();
        leg["kv_transfer_params"] = json!({"do_remote_prefill": true,
            "do_remote_decode": false, "prefix_cache_hit_tokens": 4});
        let (_, answered) = post(&decode, endpoint, &leg).await;
        assert_eq!(answered["usage"], usage(10, 5, 4));
        leg["kv_transfer_params"]["prompt_token_ids"] = json!([5, 6, 7]);
        let (_, answered) = post(&decode, endpoint, &leg).await;
        assert_eq!(answered["usage"], usage(3, 5, 4));
        for worker in &mut workers {
            worker.stop().await;
        }
    }

    /// A worker that stands for no engine of a pair serves a request whole whatever it
    /// carries, and states no part in a pair.
    #[tokio::test]
    async fn a_worker_of_no_pair_serves_every_request_whole() {
        let case = fixture("http_pd_chat.json");
        let config = EngineConfig {
            block_tokens: 4,
            tokenizer: Some(word_tokenizer("no-pair")),
            ..Default::default()
        };
        let mut worker = VirtualWorker::new(case.clone()).with_engine(config);
        let url = worker.start().await.unwrap();
        let mut leg = pair_chat(&case.model);
        leg["kv_transfer_params"] = json!({"do_remote_decode": false,
            "do_remote_prefill": true, "prefix_cache_hit_tokens": 4});
        for held in [0, 8] {
            let (_, answered) = post(&url, "/v1/chat/completions", &leg).await;
            assert_eq!(answered["usage"], usage(10, 5, held));
        }
        assert_eq!(unit_counts(&url).await, [2, 20, 8, 0]);
        assert_eq!(get(&url, "/kv_transfer_info").await.0, 404);
        worker.stop().await;
    }

    /// With the service-time model the decode server of a vLLM pair waits for the prefill
    /// server to have computed the prompt, whichever of the two gets its leg first, and
    /// computes nothing of it itself: its own steps would take seconds here.
    #[tokio::test]
    async fn a_timed_decode_server_waits_for_the_prefill_server() {
        let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures");
        let table = Calibration::load(fixtures.join("service_calibration.json")).unwrap();
        let slow = Calibration {
            prefill_step_ms: vec![(2048, 3000.0)],
            ..table.clone()
        };
        let case = fixture("http_pd_chat.json");
        let mut workers = [table, slow].map(|table| {
            let service = ServiceConfig {
                serving: table.fingerprint.clone(),
                table,
            };
            let config = EngineConfig {
                tokenizer: Some(word_tokenizer("timed-pair")),
                service: Some(service),
                backend: Backend::Vllm,
                ..Default::default()
            };
            VirtualWorker::new(case.clone()).with_engine(config)
        });
        let prefill = workers[0].start().await.unwrap();
        let decode = workers[1].start().await.unwrap();
        // `<s> user`, 4093 words and `assistant`: 4096 tokens, which the prefill server
        // computes in 1 + 2 * 20.25 ms; the decode server's first step takes 8 more.
        let chat = |words: &str, transfer: &str, decodes: bool| {
            let content = vec![words; 4093].join(" ");
            json!({"model": case.model, "max_tokens": if decodes { 3 } else { 1 },
                "messages": [{"role": "user", "content": content}],
                "kv_transfer_params": {"do_remote_decode": !decodes,
                    "do_remote_prefill": decodes, "remote_bootstrap_addr": prefill,
                    "transfer_id": transfer}})
        };
        let endpoint = "/v1/chat/completions";
        for (words, transfer, prefill_after) in [("a", "one", 0), ("b", "two", 60)] {
            let sent = Instant::now();
            let prefills = async {
                tokio::time::sleep(Duration::from_millis(prefill_after)).await;
                let answered = post(&prefill, endpoint, &chat(words, transfer, false)).await;
                (answered, sent.elapsed())
            };
            let decodes = async {
                let answered = post(&decode, endpoint, &chat(words, transfer, true)).await;
                (answered, sent.elapsed())
            };
            let legs = async { tokio::join!(prefills, decodes) };
            let legs = tokio::time::timeout(Duration::from_secs(30), legs).await;
            let (((_, prefilled), computed), ((status, answered), decoded)) =
                legs.expect("the legs of a pair end");
            assert_eq!(status, 200, "{answered}");
            assert_eq!(prefilled["usage"], usage(4096, 1, 0));
            assert_eq!(answered["usage"], usage(4096, 3, 4095));
            let after = |ms: u64| Duration::from_millis(prefill_after + ms);
            assert!(computed >= after(41), "{computed:?}");
            // The first decode step and two more: 8 + 2 * 4 after the prefill.
            assert!(decoded >= after(57), "{decoded:?}");
            // And not the time a decode server waits for blocks that do not come.
            assert!(decoded < after(60_000), "{decoded:?}");
        }
        // A decode server that cannot reach the prefill server fails the request.
        let unbound = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let nowhere = format!("http://{}", unbound.local_addr().unwrap());
        drop(unbound);
        let mut leg = chat("c", "three", true);
        leg["kv_transfer_params"]["remote_bootstrap_addr"] = json!(nowhere);
        let (status, refused) = post(&decode, endpoint, &leg).await;
        assert_eq!(status, 502);
        let reason = refused["error"].as_str().unwrap();
        assert!(reason.contains(&nowhere), "{reason}");
        for worker in &mut workers {
            worker.stop().await;
        }
    }

    /// Without an engine a worker answers from its fixtures alone, as it always did: only
    /// the prompt of a fixture, with the fixture's answer and nothing added, and it has
    /// neither DP ranks nor cache counts to show.
    #[tokio::test]
    async fn a_worker_without_an_engine_answers_from_its_fixtures_alone() {
        let case = fixture("http_regular_generate.json");
        let mut worker = VirtualWorker::new(case.clone());
        let url = worker.start().await.unwrap();
        let (status, answered) = post(&url, "/generate", &case.request).await;
        assert_eq!((status, &answered), (200, &case.expected_response.body));
        let (status, _) = post(&url, "/generate", &json!({"input_ids": [1, 2, 3]})).await;
        assert_eq!(status, 404);
        let (_, info) = get(&url, "/get_server_info").await;
        assert_eq!(info.get("dp_size"), None);
        for route in [
            "/cache_stats",
            "/kv_event_sources",
            "/query",
            "/kv_transfer_info",
            "/kv_transfer/any",
        ] {
            assert_eq!(get(&url, route).await.0, 404, "{route}");
        }
        worker.stop().await;
    }

    /// The router reads at `/kv_event_sources` where each DP rank of a worker publishes
    /// its KV events and replays them; a worker with KV events off reports no rank.
    #[tokio::test]
    async fn a_worker_reports_where_its_ranks_publish_their_kv_events() {
        for kv_events in [Some(KvEventConfig::default()), None] {
            let config = EngineConfig {
                dp_size: 2,
                kv_events,
                ..Default::default()
            };
            let case = fixture("http_regular_generate.json");
            let mut worker = VirtualWorker::new(case).with_engine(config);
            let url = worker.start().await.unwrap();
            let client = reqwest::Client::new();
            let sources = mesh::kv_events::source::fetch(&client, &url, None).await;
            let sources: Vec<_> = sources.unwrap().into_iter().collect();
            let ranks: Vec<u32> = sources.iter().map(|(rank, _)| *rank).collect();
            assert_eq!(
                ranks,
                if kv_events.is_some() {
                    vec![0, 1]
                } else {
                    vec![]
                }
            );
            let mut endpoints = Vec::new();
            for (_, source) in sources {
                assert_eq!((source.block_size, source.topic.as_str()), (16, ""));
                endpoints.extend([source.endpoint, source.replay_endpoint.unwrap()]);
            }
            let local = |endpoint: &String| endpoint.starts_with("tcp://127.0.0.1:");
            assert!(endpoints.iter().all(local), "{endpoints:?}");
            endpoints.sort();
            endpoints.dedup();
            assert_eq!(endpoints.len(), 2 * ranks.len());
            worker.stop().await;
        }
    }
}
