//! gRPC router for prefill/decode (PD) dual-dispatch chat/generate paths.

use std::sync::Arc;

use async_trait::async_trait;
use axum::{http::HeaderMap, response::Response};
use tracing::debug;

use super::engine::{atom::pair::AtomPairs, GrpcEngine};
use super::{
    completion_adapter::{
        completion_to_generate_for, wrap_generate_response_as_completion,
        wrap_streaming_generate_as_completion,
    },
    pipeline::Pipeline,
};
use crate::{
    app_context::AppContext,
    config::types::{BackendType, PolicyConfig, RetryConfig},
    core::{
        is_retryable_status,
        placement::backend::vllm::{fetch_vllm_prefill_info, PrefillTransport, VllmAdapter},
        ConnectionMode, RetryExecutor, RuntimeType, WorkerRegistry, WorkerType, UNKNOWN_MODEL_ID,
    },
    observability::metrics::{metrics_labels, MeshMetrics},
    policies::DecodePolicyBinder,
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

impl GrpcPDRouter {
    pub async fn new(ctx: &Arc<AppContext>) -> Result<Self, String> {
        if ctx.reasoning_parser_factory.is_none() {
            return Err("gRPC PD router requires reasoning parser factory".to_string());
        }
        if ctx.tool_parser_factory.is_none() {
            return Err("gRPC PD router requires tool parser factory".to_string());
        }

        let worker_registry = ctx.worker_registry.clone();
        let mapping = ctx.router_config.atom_pd_rank_mapping_policy;
        let vllm_mooncake = Self::vllm_mooncake(ctx).await?;
        let pipeline = Pipeline::new_pd(
            worker_registry.clone(),
            ctx.policy_registry.clone(),
            ctx.router_config.grpc_prefill_on_decode_rank(),
        );
        let decode_policy = (ctx.router_config.mode).get_decode_policy(&ctx.router_config.policy);
        let late_bind = matches!(
            decode_policy,
            PolicyConfig::DpSession {
                late_bind: true,
                ..
            }
        );
        let group_all = matches!(
            decode_policy,
            PolicyConfig::DpSession { cache: Some(cache), .. } if cache.group_all
        );
        let pipeline = {
            let mut pairs = AtomPairs::new(worker_registry.clone(), mapping);
            // Also binds a vLLM Mooncake pair's decode rank late (`vllm_pd`).
            if late_bind {
                let binder = DecodePolicyBinder(ctx.policy_registry.clone());
                pairs = pairs
                    .with_late_binder(Arc::new(binder))
                    .with_late_group_all(group_all);
            }
            let mut engine = GrpcEngine::with_atom_pairs(pairs);
            if let Some(adapter) = vllm_mooncake {
                engine = engine.with_vllm_mooncake(adapter);
            }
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

    /// With `--backend vllm` (Mooncake), the pair context P/D pairs are sent
    /// with as vLLM Mooncake pairs: each prefill's DP ranks and engine ids,
    /// read from its bootstrap `/query` here, once, as the HTTP PD router reads
    /// them (a gRPC worker has no HTTP server, but the bootstrap server is the
    /// KV connector's own). Other backends keep SGLang's bootstrap pairing;
    /// their vLLM workers are refused.
    async fn vllm_mooncake(ctx: &Arc<AppContext>) -> Result<Option<Arc<VllmAdapter>>, String> {
        let config = &ctx.router_config;
        if config.backend != BackendType::Vllm {
            let workers = [
                ctx.worker_registry.get_prefill_workers(),
                ctx.worker_registry.get_decode_workers(),
            ]
            .concat();
            if let Some(worker) = workers
                .iter()
                .find(|w| w.metadata().runtime_type == RuntimeType::Vllm)
            {
                return Err(format!(
                    "{} is a vLLM gRPC worker, but the router routes {:?} P/D: pass --backend vllm",
                    worker.url(),
                    config.backend
                ));
            }
            return Ok(None);
        }
        let info = fetch_vllm_prefill_info(
            &ctx.worker_registry.get_prefill_workers(),
            &ctx.client,
            PrefillTransport::Grpc,
        )
        .await?;
        Ok(Some(Arc::new(VllmAdapter::new(Arc::new(info)))))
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
        prepare::sent_chat_body(sent, model_id, &self.app_context)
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
