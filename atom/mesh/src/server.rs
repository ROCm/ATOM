use std::{
    io,
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Duration,
};

use axum::{
    extract::{Path, Query, Request, State},
    http::{StatusCode, Uri},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use axum_server::{accept::NoDelayAcceptor, tls_rustls::RustlsAcceptor};
use serde::Deserialize;
use serde_json::Value;
use tokio::signal;
use tracing::{debug, info, warn, Level};
use wfaas::LoggingSubscriber;

use crate::{
    app_context::AppContext,
    config::{RouterConfig, RoutingMode},
    core::{
        job_queue::{JobQueue, JobQueueConfig},
        steps::{TokenizerConfigRequest, WorkflowEngines},
        worker_manager::WorkerManager,
        Job,
    },
    middleware,
    observability::{
        logging::{self, LoggingConfig},
        metrics::{self, MetricsRouteFactory, PrometheusConfig},
    },
    protocols::{
        parser::{ParseFunctionCallRequest, SeparateReasoningRequest},
        tokenize::AddTokenizerRequest,
        worker_spec::{WorkerConfigRequest, WorkerUpdateRequest},
    },
    routers::{
        atom_bridge::{self, AtomBridgeRuntime},
        comm::{conversations, parse, tokenize},
        ingress::{EndpointSpec, ATOM_BETA_PATHS},
        router_manager::RouterManager,
        RouterTrait,
    },
    tokenizer::TokenizerRegistry,
};

#[derive(Clone)]
pub struct AppState {
    pub router: Arc<dyn RouterTrait>,
    pub context: Arc<AppContext>,
    pub router_manager: Option<Arc<RouterManager>>,
}

fn configured_worker_urls(config: &RouterConfig) -> Vec<String> {
    match &config.mode {
        RoutingMode::Regular { worker_urls } => worker_urls.clone(),
        RoutingMode::PrefillDecode {
            prefill_urls,
            decode_urls,
            encode,
            ..
        } => prefill_urls
            .iter()
            .map(|(url, _)| url.clone())
            .chain(decode_urls.iter().cloned())
            .chain(encode.urls.iter().cloned())
            .collect(),
    }
}

fn has_registered_worker_for_url(registered_urls: &[String], configured_url: &str) -> bool {
    let configured = configured_url.trim_end_matches('/');
    registered_urls.iter().any(|url| {
        let registered = url.trim_end_matches('/');
        registered == configured
            || registered
                .strip_prefix(configured)
                .map_or(false, |suffix| suffix.starts_with('@'))
    })
}

async fn parse_function_call(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ParseFunctionCallRequest>,
) -> Response {
    parse::parse_function_call(&state.context, &req).await
}

async fn parse_reasoning(
    State(state): State<Arc<AppState>>,
    Json(req): Json<SeparateReasoningRequest>,
) -> Response {
    parse::parse_reasoning(&state.context, &req).await
}

async fn sink_handler() -> Response {
    StatusCode::NOT_FOUND.into_response()
}

async fn get_server_info(State(state): State<Arc<AppState>>, req: Request) -> Response {
    state.router.get_server_info(req).await
}

/// The OpenAI server's `/kv_transfer_info`, which the Atomesh router reads of
/// a P/D worker: served by ATOM standalone's Rust frontend only.
async fn kv_transfer_info(State(state): State<Arc<AppState>>) -> Response {
    match &state.context.atom_bridge_runtime {
        Some(runtime) => atom_bridge::kv_transfer_info(runtime).await,
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

/// The OpenAI server's `/server_info` (dp-aware discovery): ATOM standalone only.
async fn server_info(State(state): State<Arc<AppState>>) -> Response {
    match &state.context.atom_bridge_runtime {
        Some(runtime) => atom_bridge::server_info(runtime).await,
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

/// The OpenAI server's routes that read the engine (profiling, the MTP and
/// prefix-cache statistics): ATOM standalone only.
async fn atom_engine_route(State(state): State<Arc<AppState>>, uri: Uri) -> Response {
    match &state.context.atom_bridge_runtime {
        Some(runtime) => atom_bridge::engine_route(runtime, uri.path().to_string()).await,
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

/// ATOM's `/beta/chat/completions` and `/beta/completions`, parsed as their
/// `/v1` APIs' bodies: ATOM standalone only.
async fn atom_beta_inference(State(state): State<Arc<AppState>>, req: Request) -> Response {
    if state.context.atom_bridge_runtime.is_none() {
        return StatusCode::NOT_FOUND.into_response();
    }
    EndpointSpec::inference(State(state), req).await
}

async fn v1_models(State(state): State<Arc<AppState>>, req: Request) -> Response {
    state.router.get_models(req).await
}

async fn get_model_info(State(state): State<Arc<AppState>>, req: Request) -> Response {
    state.router.get_model_info(req).await
}

async fn v1_conversations_create(
    State(state): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Response {
    conversations::create_conversation(&state.context.conversation_storage, body).await
}

async fn v1_conversations_get(
    State(state): State<Arc<AppState>>,
    Path(conversation_id): Path<String>,
) -> Response {
    conversations::get_conversation(&state.context.conversation_storage, &conversation_id).await
}

async fn v1_conversations_update(
    State(state): State<Arc<AppState>>,
    Path(conversation_id): Path<String>,
    Json(body): Json<Value>,
) -> Response {
    conversations::update_conversation(&state.context.conversation_storage, &conversation_id, body)
        .await
}

async fn v1_conversations_delete(
    State(state): State<Arc<AppState>>,
    Path(conversation_id): Path<String>,
) -> Response {
    conversations::delete_conversation(&state.context.conversation_storage, &conversation_id).await
}

#[derive(Deserialize, Default)]
struct ListItemsQuery {
    limit: Option<usize>,
    order: Option<String>,
    after: Option<String>,
}

async fn v1_conversations_list_items(
    State(state): State<Arc<AppState>>,
    Path(conversation_id): Path<String>,
    Query(ListItemsQuery {
        limit,
        order,
        after,
    }): Query<ListItemsQuery>,
) -> Response {
    conversations::list_conversation_items(
        &state.context.conversation_storage,
        &state.context.conversation_item_storage,
        &conversation_id,
        limit,
        order.as_deref(),
        after.as_deref(),
    )
    .await
}

#[derive(Deserialize, Default)]
struct GetItemQuery {
    /// Additional fields to include in response (not yet implemented)
    include: Option<Vec<String>>,
}

async fn v1_conversations_create_items(
    State(state): State<Arc<AppState>>,
    Path(conversation_id): Path<String>,
    Json(body): Json<Value>,
) -> Response {
    conversations::create_conversation_items(
        &state.context.conversation_storage,
        &state.context.conversation_item_storage,
        &conversation_id,
        body,
    )
    .await
}

async fn v1_conversations_get_item(
    State(state): State<Arc<AppState>>,
    Path((conversation_id, item_id)): Path<(String, String)>,
    Query(query): Query<GetItemQuery>,
) -> Response {
    conversations::get_conversation_item(
        &state.context.conversation_storage,
        &state.context.conversation_item_storage,
        &conversation_id,
        &item_id,
        query.include,
    )
    .await
}

async fn v1_conversations_delete_item(
    State(state): State<Arc<AppState>>,
    Path((conversation_id, item_id)): Path<(String, String)>,
) -> Response {
    conversations::delete_conversation_item(
        &state.context.conversation_storage,
        &state.context.conversation_item_storage,
        &conversation_id,
        &item_id,
    )
    .await
}

async fn flush_cache(State(state): State<Arc<AppState>>, _req: Request) -> Response {
    WorkerManager::flush_cache_all(&state.context.worker_registry, &state.context.client)
        .await
        .into_response()
}

async fn get_loads(State(state): State<Arc<AppState>>, _req: Request) -> Response {
    WorkerManager::get_all_worker_loads(&state.context.worker_registry, &state.context.client)
        .await
        .into_response()
}

async fn create_worker(
    State(state): State<Arc<AppState>>,
    Json(config): Json<WorkerConfigRequest>,
) -> Response {
    match state.context.worker_service.create_worker(config).await {
        Ok(result) => result.into_response(),
        Err(err) => err.into_response(),
    }
}

async fn list_workers_rest(State(state): State<Arc<AppState>>) -> Response {
    state.context.worker_service.list_workers().into_response()
}

async fn kv_event_sources(State(state): State<Arc<AppState>>) -> Response {
    match &state.context.kv_event_monitor {
        Some(monitor) => Json(monitor.sources()).into_response(),
        None => (StatusCode::NOT_FOUND, "KV events are off (--kv-events)").into_response(),
    }
}

async fn kv_storage_sources(State(state): State<Arc<AppState>>) -> Response {
    match &state.context.kv_storage {
        Some(storage) => Json(storage.status().await).into_response(),
        None => (StatusCode::NOT_FOUND, "KV events are off (--kv-events)").into_response(),
    }
}

async fn get_worker(
    State(state): State<Arc<AppState>>,
    Path(worker_id_raw): Path<String>,
) -> Response {
    match state.context.worker_service.get_worker(&worker_id_raw) {
        Ok(result) => result.into_response(),
        Err(err) => err.into_response(),
    }
}

async fn delete_worker(
    State(state): State<Arc<AppState>>,
    Path(worker_id_raw): Path<String>,
) -> Response {
    match state
        .context
        .worker_service
        .delete_worker(&worker_id_raw)
        .await
    {
        Ok(result) => result.into_response(),
        Err(err) => err.into_response(),
    }
}

async fn update_worker(
    State(state): State<Arc<AppState>>,
    Path(worker_id_raw): Path<String>,
    Json(update): Json<WorkerUpdateRequest>,
) -> Response {
    match state
        .context
        .worker_service
        .update_worker(&worker_id_raw, update)
        .await
    {
        Ok(result) => result.into_response(),
        Err(err) => err.into_response(),
    }
}

// ============================================================================
// Tokenize / Detokenize Handlers
// ============================================================================

async fn v1_tokenize(State(state): State<Arc<AppState>>, request: Request) -> Response {
    tokenize::tokenize(&state.context, request).await
}

async fn v1_detokenize(State(state): State<Arc<AppState>>, request: Request) -> Response {
    tokenize::detokenize(&state.context, request).await
}

async fn v1_tokenizers_add(
    State(state): State<Arc<AppState>>,
    Json(request): Json<AddTokenizerRequest>,
) -> Response {
    tokenize::add_tokenizer(&state.context, request).await
}

async fn v1_tokenizers_list(State(state): State<Arc<AppState>>) -> Response {
    tokenize::list_tokenizers(&state.context.tokenizer_registry).await
}

async fn v1_tokenizers_get(
    State(state): State<Arc<AppState>>,
    Path(tokenizer_id): Path<String>,
) -> Response {
    tokenize::get_tokenizer_info(&state.context, &tokenizer_id).await
}

async fn v1_tokenizers_status(
    State(state): State<Arc<AppState>>,
    Path(tokenizer_id): Path<String>,
) -> Response {
    tokenize::get_tokenizer_status(&state.context, &tokenizer_id).await
}

async fn v1_tokenizers_remove(
    State(state): State<Arc<AppState>>,
    Path(tokenizer_id): Path<String>,
) -> Response {
    tokenize::remove_tokenizer(&state.context, &tokenizer_id).await
}

#[derive(Clone, Debug)]
pub struct ServerTlsConfig {
    pub cert_path: PathBuf,
    pub key_path: PathBuf,
}

pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub router_config: RouterConfig,
    pub max_payload_size: usize,
    pub log_dir: Option<String>,
    pub log_level: Option<String>,
    pub json_log: bool,
    pub route_log_sample_rate: f64,
    pub prometheus_config: Option<PrometheusConfig>,
    pub request_timeout_secs: u64,
    pub request_id_headers: Option<Vec<String>>,
    pub shutdown_grace_period_secs: u64,
    pub tls: Option<ServerTlsConfig>,
    pub atom_bridge_runtime: Option<Arc<AtomBridgeRuntime>>,
}

pub fn build_app(
    app_state: Arc<AppState>,
    max_payload_size: usize,
    request_id_headers: Vec<String>,
) -> Router {
    #[cfg(feature = "ext-proc")]
    let ext_proc_enabled = app_state.context.router_config.ext_proc.enabled;
    #[cfg(not(feature = "ext-proc"))]
    let ext_proc_enabled = false;

    // In ext-proc mode Envoy is the only inference entrypoint.
    let inference_routes = if ext_proc_enabled {
        Router::new()
    } else {
        EndpointSpec::ALL
            .iter()
            .fold(Router::new(), |router, spec| spec.register(router))
    };
    let protected_routes = ATOM_BETA_PATHS
        .iter()
        .fold(inference_routes, |router, (beta, _)| {
            router.route(beta, post(atom_beta_inference))
        })
        .route("/v1/conversations", post(v1_conversations_create))
        .route(
            "/v1/conversations/{conversation_id}",
            get(v1_conversations_get)
                .post(v1_conversations_update)
                .delete(v1_conversations_delete),
        )
        .route(
            "/v1/conversations/{conversation_id}/items",
            get(v1_conversations_list_items).post(v1_conversations_create_items),
        )
        .route(
            "/v1/conversations/{conversation_id}/items/{item_id}",
            get(v1_conversations_get_item).delete(v1_conversations_delete_item),
        )
        // Tokenize / Detokenize endpoints
        .route("/v1/tokenize", post(v1_tokenize))
        .route("/v1/detokenize", post(v1_detokenize))
        .route_layer(axum::middleware::from_fn_with_state(
            app_state.clone(),
            middleware::concurrency_limit_middleware,
        ));

    let public_routes = MetricsRouteFactory
        .get(app_state.clone())
        .route("/v1/models", get(v1_models))
        .route("/get_model_info", get(get_model_info))
        .route("/get_server_info", get(get_server_info))
        .route("/kv_transfer_info", get(kv_transfer_info))
        .route("/server_info", get(server_info))
        .route("/start_profile", post(atom_engine_route))
        .route("/stop_profile", post(atom_engine_route))
        .route("/debug/mtp_stats", get(atom_engine_route))
        .route("/debug/cache_stats", get(atom_engine_route));

    // Build admin routes with control plane auth if configured, otherwise use simple API key auth
    let admin_routes = Router::new()
        .route("/flush_cache", post(flush_cache))
        .route("/get_loads", get(get_loads))
        .route("/kv_events/sources", get(kv_event_sources))
        .route("/kv_storage/sources", get(kv_storage_sources))
        .route("/parse/function_call", post(parse_function_call))
        .route("/parse/reasoning", post(parse_reasoning))
        // Tokenizer management endpoints
        .route(
            "/v1/tokenizers",
            post(v1_tokenizers_add).get(v1_tokenizers_list),
        )
        .route(
            "/v1/tokenizers/{tokenizer_id}",
            get(v1_tokenizers_get).delete(v1_tokenizers_remove),
        )
        .route(
            "/v1/tokenizers/{tokenizer_id}/status",
            get(v1_tokenizers_status),
        );

    // Build worker routes
    let worker_routes = Router::new()
        .route("/workers", post(create_worker).get(list_workers_rest))
        .route(
            "/workers/{worker_id}",
            get(get_worker).put(update_worker).delete(delete_worker),
        );

    Router::new()
        .merge(protected_routes)
        .merge(public_routes)
        .merge(admin_routes)
        .merge(worker_routes)
        .layer(axum::extract::DefaultBodyLimit::max(max_payload_size))
        .layer(axum::middleware::from_fn_with_state(
            max_payload_size,
            middleware::payload_limit_middleware,
        ))
        .layer(middleware::create_logging_layer())
        .layer(axum::middleware::from_fn_with_state(
            crate::observability::ttft::http_backend_type(&app_state.context.router_config),
            crate::observability::ttft::track_http_ttft,
        ))
        .layer(middleware::HttpMetricsLayer::new(
            app_state.context.inflight_tracker.clone(),
        ))
        .layer(middleware::RequestIdLayer::new(request_id_headers))
        .fallback(sink_handler)
        .with_state(app_state)
}

pub async fn startup(config: ServerConfig) -> Result<(), Box<dyn std::error::Error>> {
    static LOGGING_INITIALIZED: AtomicBool = AtomicBool::new(false);

    let _log_guard = if !LOGGING_INITIALIZED.swap(true, Ordering::SeqCst) {
        Some(logging::init_logging(LoggingConfig {
            level: config
                .log_level
                .as_deref()
                .and_then(|s| match s.to_uppercase().parse::<Level>() {
                    Ok(l) => Some(l),
                    Err(_) => {
                        warn!("Invalid log level string: '{s}'. Defaulting to INFO.");
                        None
                    }
                })
                .unwrap_or(Level::INFO),
            json_format: config.json_log,
            log_dir: config.log_dir.clone(),
            colorize: true,
            log_file_name: "mesh".to_string(),
            log_targets: None,
        }))
    } else {
        None
    };

    let http_address = std::net::SocketAddr::new(config.host.parse()?, config.port);
    let mut listeners = vec![("HTTP", http_address)];
    if let Some(metrics) = &config.prometheus_config {
        listeners.push((
            "metrics",
            std::net::SocketAddr::new(metrics.host.parse()?, metrics.port),
        ));
    }
    #[cfg(feature = "ext-proc")]
    if config.router_config.ext_proc.enabled {
        listeners.push(("ext-proc", config.router_config.ext_proc.listen));
        if config.router_config.mode.is_pd_mode() {
            listeners.push(("PD executor", config.router_config.ext_proc.executor_listen));
        }
    }
    crate::core::validate_listeners(&listeners)?;

    if let Some(prometheus_config) = &config.prometheus_config {
        metrics::start_prometheus(prometheus_config.clone());
    }

    info!(
        "Starting router on {}:{} | mode: {:?} | policy: {:?} | max_payload: {}MB",
        config.host,
        config.port,
        config.router_config.mode,
        config.router_config.policy,
        config.max_payload_size / (1024 * 1024)
    );

    let prepare_config = config.router_config.resolved_prepare_pool()?;
    let mut prepare_runtime =
        crate::core::prepare_pool::PreparePoolRuntime::new(prepare_config.clone())?;
    info!(
        workers = prepare_config.workers,
        tokio_workers = tokio::runtime::Handle::current().metrics().num_workers(),
        queue_capacity = prepare_config.queue_capacity,
        max_tokenize_bytes = config.router_config.resolved_max_tokenize_bytes(),
        "Request preparation pool started"
    );
    // Drain the pool on both normal shutdown and startup failure.
    let result = serve_with_prepare_pool(&config, http_address, prepare_runtime.handle()).await;
    // Keep submissions open until transport drain ends.
    let remaining_workers = prepare_runtime.shutdown().await;
    if remaining_workers != 0 {
        warn!(
            remaining_workers,
            "Preparation shutdown deadline reached; synchronous jobs are still finishing"
        );
    }
    result
}

async fn serve_with_prepare_pool(
    config: &ServerConfig,
    http_address: std::net::SocketAddr,
    prepare_pool: crate::core::prepare_pool::PrepareHandle,
) -> Result<(), Box<dyn std::error::Error>> {
    // Drop aborts the signal listener on any exit.
    let mut signal_tasks = tokio::task::JoinSet::new();
    let app_context = Arc::new(
        crate::app_context::AppContextBuilder::from_config(
            config.router_config.clone(),
            config.request_timeout_secs,
        )
        .await?
        .prepare_pool(prepare_pool)
        .atom_bridge_runtime(config.atom_bridge_runtime.clone())
        .build()
        .map_err(|e| e.to_string())?,
    );

    if config.prometheus_config.is_some() {
        app_context.inflight_tracker.start_sampler(20);
    }

    let weak_context = Arc::downgrade(&app_context);
    let worker_job_queue = JobQueue::new(JobQueueConfig::default(), weak_context);
    app_context
        .worker_job_queue
        .set(worker_job_queue)
        .expect("JobQueue should only be initialized once");

    // Initialize typed workflow engines
    let engines = WorkflowEngines::new(&config.router_config);

    // Subscribe logging to all workflow engines
    engines.subscribe_all(Arc::new(LoggingSubscriber)).await;

    app_context
        .workflow_engines
        .set(engines)
        .expect("WorkflowEngines should only be initialized once");
    debug!(
        "Workflow engines initialized (health check timeout: {}s)",
        config.router_config.health_check.timeout_secs
    );

    // Submit startup tokenizer job if tokenizer path is configured
    // This runs before worker initialization to ensure tokenizer is available
    if let Some(tokenizer_source) = config
        .router_config
        .tokenizer_path
        .as_ref()
        .or(config.router_config.model_path.as_ref())
    {
        info!("Loading startup tokenizer from: {}", tokenizer_source);

        let job_queue = app_context
            .worker_job_queue
            .get()
            .expect("JobQueue should be initialized");

        // The Rust frontend prepares every request for the one served model,
        // by that name.
        let name = config
            .atom_bridge_runtime
            .as_ref()
            .map_or_else(|| tokenizer_source.clone(), |r| r.served_model_name.clone());
        let tokenizer_config = TokenizerConfigRequest {
            id: TokenizerRegistry::generate_id(),
            name,
            source: tokenizer_source.clone(),
            chat_template_path: config.router_config.chat_template.clone(),
            cache_config: config.router_config.tokenizer_cache.to_option(),
            fail_on_duplicate: false,
        };

        let job = Job::AddTokenizer {
            config: Box::new(tokenizer_config),
        };

        job_queue
            .submit(job)
            .await
            .map_err(|e| format!("Failed to submit startup tokenizer job: {}", e))?;

        info!("Startup tokenizer job submitted (will complete in background)");
    }

    info!(
        "Initializing workers for routing mode: {:?}",
        config.router_config.mode
    );

    // Submit worker initialization job to queue
    let job_queue = app_context
        .worker_job_queue
        .get()
        .expect("JobQueue should be initialized");
    let job = Job::InitializeWorkersFromConfig {
        router_config: Box::new(config.router_config.clone()),
    };
    job_queue
        .submit(job)
        .await
        .map_err(|e| format!("Failed to submit worker initialization job: {}", e))?;

    info!("Worker initialization job submitted (will complete in background)");

    // Wait for workers to be registered before creating the router.
    // The InitializeWorkersFromConfig job spawns AddWorker sub-jobs asynchronously,
    // so we poll until all expected workers appear in the registry.
    let expected_workers = config.router_config.mode.worker_count();
    if expected_workers > 0 {
        let expected_worker_urls = configured_worker_urls(&config.router_config);
        let max_wait = Duration::from_secs(config.router_config.worker_startup_timeout_secs + 60);
        let poll_interval = Duration::from_millis(500);
        let start = std::time::Instant::now();
        loop {
            let current = app_context.worker_registry.len();
            let registered_urls = app_context.worker_registry.get_all_urls();
            let missing_worker_urls: Vec<&str> = expected_worker_urls
                .iter()
                .map(String::as_str)
                .filter(|url| !has_registered_worker_for_url(&registered_urls, url))
                .collect();
            if current >= expected_workers && missing_worker_urls.is_empty() {
                info!(
                    "All {} expected worker endpoint(s) registered as {} worker(s) (took {:?})",
                    expected_workers,
                    current,
                    start.elapsed()
                );
                break;
            }
            if start.elapsed() > max_wait {
                warn!(
                    "Timed out waiting for workers: {} worker(s) registered, expected {} endpoint(s), missing {:?} after {:?}",
                    current, expected_workers, missing_worker_urls, max_wait
                );
                break;
            }
            tokio::time::sleep(poll_interval).await;
        }
    }

    let worker_stats = app_context.worker_registry.stats();
    info!(
        "Workers initialized: {} total, {} healthy",
        worker_stats.total_workers, worker_stats.healthy_workers
    );

    let router_manager = RouterManager::from_config(&config, &app_context).await?;
    let router: Arc<dyn RouterTrait> = router_manager.clone();

    if !config.router_config.health_check.disable_health_check {
        let _health_checker = app_context
            .worker_registry
            .start_health_checker(config.router_config.health_check.check_interval_secs);
        debug!(
            "Started health checker for workers with {}s interval",
            config.router_config.health_check.check_interval_secs
        );
    } else {
        info!("Global health checks disabled via CLI/config; skipping health checker");
    }

    if let Some(ref load_monitor) = app_context.load_monitor {
        load_monitor.start().await;
        debug!("Started LoadMonitor for PowerOfTwo policies");
    }

    let app_state = Arc::new(AppState {
        router,
        context: app_context.clone(),
        router_manager: Some(router_manager),
    });
    info!(
        "Router ready | workers: {:?}",
        WorkerManager::get_worker_urls(&app_state.context.worker_registry)
    );

    let request_id_headers =
        crate::observability::request_id::header_names(config.request_id_headers.as_deref());

    let app = build_app(
        app_state.clone(),
        config.max_payload_size,
        request_id_headers,
    );
    let app = if config.route_log_sample_rate > 0.0 {
        app.layer(axum::middleware::from_fn_with_state(
            config.route_log_sample_rate,
            crate::observability::route_trace::scope,
        ))
    } else {
        app
    };

    let listener = std::net::TcpListener::bind(http_address).map_err(|error| {
        io::Error::new(
            error.kind(),
            format!("HTTP listener {http_address}: {error}"),
        )
    })?;
    let address = listener.local_addr()?;
    listener.set_nonblocking(true)?;
    info!(%address, "HTTP listener bound");

    let handle = axum_server::Handle::new();
    #[cfg(feature = "ext-proc")]
    let ext_proc = if config.router_config.ext_proc.enabled {
        Some(
            crate::ext_proc::ExtProcRuntime::start(app_context.clone())
                .await
                .map_err(|e| e as Box<dyn std::error::Error>)?,
        )
    } else {
        None
    };
    #[cfg(feature = "ext-proc")]
    let ext_proc_shutdown = ext_proc.as_ref().map(|runtime| runtime.shutdown_handle());
    let handle_clone = handle.clone();
    let app_state_clone = app_state.clone();
    let grace_period = Duration::from_secs(config.shutdown_grace_period_secs);
    signal_tasks.spawn(async move {
        shutdown_signal().await;
        #[cfg(feature = "ext-proc")]
        if let Some(shutdown) = ext_proc_shutdown {
            shutdown();
        }
        handle_clone.graceful_shutdown(Some(grace_period));
        app_state_clone.router.shutdown().await;
    });

    let http = serve_http(listener, app, handle.clone(), config.tls.as_ref());
    #[cfg(feature = "ext-proc")]
    if let Some(mut runtime) = ext_proc {
        // HTTP exposes management and health routes; inference goes through Envoy.
        // Coordinate listener failures here, independently of the ext-proc runtime.
        tokio::pin!(http);
        tokio::select! {
            result = &mut http => {
                let grpc = runtime.shutdown().await;
                result?;
                grpc.map_err(|e| e as Box<dyn std::error::Error>)?;
            }
            result = runtime.wait() => {
                if let Err(error) = result {
                    handle.shutdown();
                    return Err(error as Box<dyn std::error::Error>);
                }
                // SIGTERM also starts HTTP's graceful shutdown. Let it finish.
                http.await?;
            }
        }
    } else {
        http.await?;
    }

    #[cfg(not(feature = "ext-proc"))]
    http.await?;

    Ok(())
}

/// Accepted connections get `TCP_NODELAY`: a stream writes its response
/// headers and then each SSE event as small segments, and with Nagle on a
/// segment waits for the ACK of the one before it, which a client's delayed
/// ACK holds back up to 40 ms.
async fn serve_http(
    listener: std::net::TcpListener,
    app: Router,
    handle: axum_server::Handle<std::net::SocketAddr>,
    tls: Option<&ServerTlsConfig>,
) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(tls) = tls {
        let material = crate::core::tls::TlsMaterial::load(&tls.cert_path, &tls.key_path).await?;
        let tls_config = axum_server::tls_rustls::RustlsConfig::from_pem(
            material.certificate,
            material.private_key,
        )
        .await
        .map_err(|error| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "TLS certificate '{}' and key '{}': {error}",
                    tls.cert_path.display(),
                    tls.key_path.display()
                ),
            )
        })?;
        info!("TLS enabled");
        axum_server::from_tcp(listener)?
            .acceptor(RustlsAcceptor::new(tls_config).acceptor(NoDelayAcceptor::new()))
            .handle(handle)
            .serve(app.into_make_service())
            .await?;
    } else {
        axum_server::from_tcp(listener)?
            .acceptor(NoDelayAcceptor::new())
            .handle(handle)
            .serve(app.into_make_service())
            .await?;
    }

    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        signal::ctrl_c()
            .await
            .expect("failed to install Ctrl+C handler");
    };

    #[cfg(unix)]
    let terminate = async {
        signal::unix::signal(signal::unix::SignalKind::terminate())
            .expect("failed to install signal handler")
            .recv()
            .await;
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {
            info!("Received Ctrl+C, starting graceful shutdown");
        },
        _ = terminate => {
            info!("Received terminate signal, starting graceful shutdown");
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn configured_worker_urls_include_encode_workers_in_pd_mode() {
        let config = RouterConfig::builder()
            .mode(RoutingMode::PrefillDecode {
                prefill_urls: vec![("http://prefill:8000".to_string(), None)],
                decode_urls: vec!["http://decode:8000".to_string()],
                prefill_policy: None,
                decode_policy: None,
                encode: crate::config::EncodeConfig {
                    urls: vec!["http://encode:8000".to_string()],
                    policy: None,
                },
            })
            .build_unchecked();

        let urls = configured_worker_urls(&config);
        assert_eq!(
            urls,
            vec![
                "http://prefill:8000".to_string(),
                "http://decode:8000".to_string(),
                "http://encode:8000".to_string(),
            ]
        );
        // Startup waits for this many workers before building the router.
        assert_eq!(config.mode.worker_count(), urls.len());
    }
}
