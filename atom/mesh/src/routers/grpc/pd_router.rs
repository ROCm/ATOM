//! gRPC router for prefill/decode (PD) dual-dispatch chat/generate paths.

use std::sync::Arc;

use async_trait::async_trait;
use axum::{http::HeaderMap, response::Response};
use tracing::debug;

use super::engine::{atom::pair::AtomPairs, GrpcEngine, PairMode};
use super::{
    completion_adapter::{
        completion_to_generate_for, wrap_generate_response_as_completion,
        wrap_streaming_generate_as_completion,
    },
    pipeline::Pipeline,
};
use crate::{
    app_context::AppContext,
    config::types::{BackendType, RetryConfig},
    core::{
        is_retryable_status, placement::backend::VllmPdAdapter, ConnectionMode, RetryExecutor,
        RuntimeType, Worker, WorkerRegistry, WorkerType, UNKNOWN_MODEL_ID,
    },
    observability::metrics::{metrics_labels, MeshMetrics},
    protocols::{
        chat::ChatCompletionRequest, completion::CompletionRequest, generate::GenerateRequest,
    },
    routers::{
        comm::error,
        prepare::{self, capabilities::Capabilities},
        RouterTrait, SentChatBody,
    },
};

#[derive(Clone)]
pub struct GrpcPDRouter {
    worker_registry: Arc<WorkerRegistry>,
    pipeline: Pipeline,
    app_context: Arc<AppContext>,
    retry_config: RetryConfig,
}

/// Whether a gRPC P/D router whose pairs are vLLM Mooncake pairs
/// (`vllm_mooncake`, `--backend vllm`) or not can pair `worker`: a vLLM worker
/// only under `--backend vllm`, and only vLLM workers there. Checked for the
/// workers present when the router is built and for each registered after.
fn admit_pd_worker(vllm_mooncake: bool, worker: &dyn Worker) -> Result<(), String> {
    if !matches!(
        worker.worker_type(),
        WorkerType::Prefill { .. } | WorkerType::Decode
    ) {
        return Ok(());
    }
    let runtime = &worker.metadata().runtime_type;
    match (vllm_mooncake, *runtime == RuntimeType::Vllm) {
        (false, true) => Err(format!(
            "{} is a vLLM gRPC worker, but the router routes vLLM P/D only with --backend vllm",
            worker.url()
        )),
        (true, false) => Err(format!(
            "{} is a {runtime} gRPC worker, but the router routes vLLM P/D (--backend vllm)",
            worker.url()
        )),
        _ => Ok(()),
    }
}

/// [`admit_pd_worker`] for a worker registered after the router read the
/// registry. A vLLM Mooncake pair's prefill is refused too: the pairs'
/// bootstrap data (each prefill's DP ranks and engine ids) is read once, when
/// the router is built, so the prefills are the ones registered by then.
fn admit_registered_pd_worker(vllm_mooncake: bool, worker: &dyn Worker) -> Result<(), String> {
    admit_pd_worker(vllm_mooncake, worker)?;
    if vllm_mooncake && matches!(worker.worker_type(), WorkerType::Prefill { .. }) {
        return Err(format!(
            "{} is a vLLM prefill registered after the router started: vLLM P/D pairs the \
             prefills registered at startup only (their bootstrap data is read then)",
            worker.url()
        ));
    }
    Ok(())
}

impl GrpcPDRouter {
    pub async fn new(ctx: &Arc<AppContext>) -> Result<Self, String> {
        if ctx.reasoning_parser_factory.is_none() {
            return Err("gRPC PD router requires reasoning parser factory".to_string());
        }
        if ctx.tool_parser_factory.is_none() {
            return Err("gRPC PD router requires tool parser factory".to_string());
        }

        let worker_registry = ctx.worker_registry.clone();
        let pairs = Self::pair_mode(ctx).await?;
        let pipeline = Pipeline::new_pd(
            worker_registry.clone(),
            ctx.policy_registry.clone(),
            ctx.router_config.prefill_on_decode_rank(),
        );
        let pipeline = {
            let engine = GrpcEngine::with_pairs(pairs);
            let sessions = (ctx.router_config.atom_grpc_session).then(|| worker_registry.clone());
            pipeline.with_engine(engine.with_atom_session(sessions))
        };

        Ok(GrpcPDRouter {
            worker_registry,
            pipeline,
            app_context: ctx.clone(),
            retry_config: ctx.router_config.effective_retry_config(),
        })
    }

    /// How the router's pairs are sent, decided here, once: with `--backend
    /// vllm`, as vLLM Mooncake pairs, through the vLLM adapter the HTTP P/D
    /// router builds (each prefill's DP ranks and engine ids, read from its
    /// bootstrap `/query`; a gRPC worker has no HTTP server, but the bootstrap
    /// server is the KV connector's own); otherwise ATOM pairs through
    /// `AtomPairs` and SGLang pairs by bootstrap. The workers registered by
    /// now must be ones the mode can pair ([`admit_pd_worker`]), and so must
    /// every one registered later ([`admit_registered_pd_worker`], which also
    /// refuses a later vLLM Mooncake prefill). The check is installed before
    /// the registry is read, and registration checks and inserts a worker
    /// under it, so a worker registered beside startup is either read here or
    /// meets the check at registration.
    async fn pair_mode(ctx: &Arc<AppContext>) -> Result<PairMode, String> {
        let config = &ctx.router_config;
        let vllm_mooncake = config.backend == BackendType::Vllm;
        let registry = &ctx.worker_registry;
        let admit =
            Arc::new(move |worker: &dyn Worker| admit_registered_pd_worker(vllm_mooncake, worker));
        ctx.set_worker_admission(admit);
        let (prefills, decodes) = (
            registry.get_prefill_workers(),
            registry.get_decode_workers(),
        );
        for worker in prefills.iter().chain(&decodes) {
            admit_pd_worker(vllm_mooncake, worker.as_ref())?;
        }
        let pairs = if vllm_mooncake {
            // Addressing a DP rank through `GenerateRequest.data_parallel_rank`
            // is not yet validated with smg-grpc-servicer (0.5.5 ignored the
            // field; 0.15.0 reads it): a follow-up lifts this.
            let can_address_dp_rank = false;
            match VllmPdAdapter::build(config, &prefills, &ctx.client, can_address_dp_rank).await? {
                VllmPdAdapter::Mooncake(adapter) => PairMode::VllmMooncake(adapter),
                VllmPdAdapter::MoriioRead(_) | VllmPdAdapter::MoriioWrite(_) => {
                    return Err("vLLM P/D over gRPC runs the Mooncake connector only".to_string());
                }
            }
        } else {
            let mapping = config.atom_pd_rank_mapping_policy;
            PairMode::AtomPairs(Arc::new(AtomPairs::new(registry.clone(), mapping)))
        };
        Ok(pairs)
    }

    async fn route_generate_impl(
        &self,
        headers: Option<&HeaderMap>,
        body: &GenerateRequest,
        model_id: Option<&str>,
    ) -> Response {
        debug!(
            "Processing generate request for model: {} (PD mode)",
            model_id.unwrap_or(UNKNOWN_MODEL_ID)
        );

        let request = Arc::new(body.clone());
        let headers_cloned = headers.cloned();
        let model_id_cloned = model_id.map(|s| s.to_string());
        let components = self.app_context.clone();
        let pipeline = &self.pipeline;

        RetryExecutor::execute_response_with_retry(
            &self.retry_config,
            |_attempt| {
                let request = Arc::clone(&request);
                let headers = headers_cloned.clone();
                let model_id = model_id_cloned.clone();
                let components = Arc::clone(&components);
                async move {
                    pipeline
                        .execute_generate(request, headers, model_id, components)
                        .await
                }
            },
            |res, _attempt| is_retryable_status(res.status()),
            |delay, attempt| {
                MeshMetrics::record_worker_retry(
                    metrics_labels::WORKER_PREFILL,
                    metrics_labels::ENDPOINT_GENERATE,
                );
                MeshMetrics::record_worker_retry(
                    metrics_labels::WORKER_DECODE,
                    metrics_labels::ENDPOINT_GENERATE,
                );
                MeshMetrics::record_worker_retry_backoff(attempt, delay);
            },
            || {
                MeshMetrics::record_worker_retries_exhausted(
                    metrics_labels::WORKER_PREFILL,
                    metrics_labels::ENDPOINT_GENERATE,
                );
                MeshMetrics::record_worker_retries_exhausted(
                    metrics_labels::WORKER_DECODE,
                    metrics_labels::ENDPOINT_GENERATE,
                );
            },
        )
        .await
    }

    /// Route a chat, its prompt rendered from its body as `sent` where the
    /// caller has it (`prepare::sent_chat_body`).
    async fn route_chat_impl(
        &self,
        headers: Option<&HeaderMap>,
        body: &ChatCompletionRequest,
        model_id: Option<&str>,
        sent: Option<SentChatBody>,
    ) -> Response {
        debug!(
            "Processing chat completion request for model: {} (PD mode)",
            model_id.unwrap_or(UNKNOWN_MODEL_ID)
        );

        let request = Arc::new(body.clone());
        let headers_cloned = headers.cloned();
        let model_id_cloned = model_id.map(|s| s.to_string());
        let components = self.app_context.clone();
        let pipeline = &self.pipeline;

        RetryExecutor::execute_response_with_retry(
            &self.retry_config,
            |_attempt| {
                let request = Arc::clone(&request);
                let headers = headers_cloned.clone();
                let model_id = model_id_cloned.clone();
                let components = Arc::clone(&components);
                let sent = sent.clone();
                async move {
                    pipeline
                        .execute_chat_with(request, headers, model_id, components, sent)
                        .await
                }
            },
            |res, _attempt| is_retryable_status(res.status()),
            |delay, attempt| {
                MeshMetrics::record_worker_retry(
                    metrics_labels::WORKER_PREFILL,
                    metrics_labels::ENDPOINT_CHAT,
                );
                MeshMetrics::record_worker_retry(
                    metrics_labels::WORKER_DECODE,
                    metrics_labels::ENDPOINT_CHAT,
                );
                MeshMetrics::record_worker_retry_backoff(attempt, delay);
            },
            || {
                MeshMetrics::record_worker_retries_exhausted(
                    metrics_labels::WORKER_PREFILL,
                    metrics_labels::ENDPOINT_CHAT,
                );
                MeshMetrics::record_worker_retries_exhausted(
                    metrics_labels::WORKER_DECODE,
                    metrics_labels::ENDPOINT_CHAT,
                );
            },
        )
        .await
    }
}

impl std::fmt::Debug for GrpcPDRouter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let prefill_workers = self.worker_registry.get_workers_filtered(
            None,
            Some(WorkerType::Prefill {
                bootstrap_port: None,
            }),
            Some(ConnectionMode::Grpc { port: None }),
            None,
            false,
        );
        let decode_workers = self.worker_registry.get_workers_filtered(
            None,
            Some(WorkerType::Decode),
            Some(ConnectionMode::Grpc { port: None }),
            None,
            false,
        );
        f.debug_struct("GrpcPDRouter")
            .field("prefill_workers_count", &prefill_workers.len())
            .field("decode_workers_count", &decode_workers.len())
            .finish()
    }
}

#[async_trait]
impl RouterTrait for GrpcPDRouter {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    async fn route_generate(
        &self,
        headers: Option<&HeaderMap>,
        body: &GenerateRequest,
        model_id: Option<&str>,
    ) -> Response {
        self.route_generate_impl(headers, body, model_id).await
    }

    fn sent_chat_body(
        &self,
        sent: &[u8],
        model_id: Option<&str>,
    ) -> Result<Option<SentChatBody>, Response> {
        let route = self.pipeline.route_capabilities();
        prepare::sent_chat_body(sent, model_id, &self.app_context, route)
    }

    async fn route_chat_as_sent(
        &self,
        headers: Option<&HeaderMap>,
        body: &ChatCompletionRequest,
        sent: Option<SentChatBody>,
        model_id: Option<&str>,
    ) -> Response {
        self.route_chat_impl(headers, body, model_id, sent).await
    }

    async fn route_chat(
        &self,
        headers: Option<&HeaderMap>,
        body: &ChatCompletionRequest,
        model_id: Option<&str>,
    ) -> Response {
        self.route_chat_impl(headers, body, model_id, None).await
    }

    async fn route_completion(
        &self,
        headers: Option<&HeaderMap>,
        body: &CompletionRequest,
        model_id: Option<&str>,
    ) -> Response {
        let caps = Capabilities::of(&self.app_context, model_id);
        let synthetic = match completion_to_generate_for(body, &caps) {
            Ok(g) => g,
            Err(msg) => return error::bad_request("completion_unsupported_field", msg),
        };

        let is_stream = body.stream;
        debug!(
            "Routing /v1/completions via synthetic generate (stream={}) for model: {}",
            is_stream,
            model_id.unwrap_or(UNKNOWN_MODEL_ID)
        );

        let upstream = self
            .route_generate_impl(headers, &synthetic, model_id)
            .await;

        if is_stream {
            wrap_streaming_generate_as_completion(upstream, body.model.clone()).await
        } else {
            wrap_generate_response_as_completion(upstream, body.model.clone()).await
        }
    }

    fn router_type(&self) -> &'static str {
        "grpc_pd"
    }
}
