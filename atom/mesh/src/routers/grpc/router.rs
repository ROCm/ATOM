//! gRPC router for regular (single-worker) chat/generate/completion paths.

use std::sync::Arc;

use async_trait::async_trait;
use axum::{http::HeaderMap, response::Response};
use tracing::debug;

use super::engine::GrpcEngine;
use super::{
    completion_adapter::{
        completion_to_generate, without_logprobs, wrap_generate_response_as_completion,
        wrap_streaming_generate_as_completion,
    },
    pipeline::Pipeline,
};
use crate::{
    app_context::AppContext,
    config::types::RetryConfig,
    core::{is_retryable_status, RetryExecutor, WorkerRegistry, UNKNOWN_MODEL_ID},
    observability::metrics::{metrics_labels, MeshMetrics},
    protocols::{
        chat::{ChatCompletionRequest, ChatMessage},
        completion::CompletionRequest,
        generate::GenerateRequest,
        responses::ResponsesRequest,
    },
    routers::{
        comm::error,
        openai::responses::{
            context::ResponsesContext,
            handlers as responses_handlers,
            retrieve::{cancel_response_impl, get_response_impl},
        },
        prepare::{self, inference::ParsedInference},
        RouterTrait, SentChatBody,
    },
};

#[derive(Clone)]
pub struct GrpcRouter {
    worker_registry: Arc<WorkerRegistry>,
    pipeline: Pipeline,
    app_context: Arc<AppContext>,
    responses_context: ResponsesContext,
    retry_config: RetryConfig,
}

impl GrpcRouter {
    pub async fn new(ctx: &Arc<AppContext>) -> Result<Self, String> {
        if ctx.reasoning_parser_factory.is_none() {
            return Err("gRPC router requires reasoning parser factory".to_string());
        }
        if ctx.tool_parser_factory.is_none() {
            return Err("gRPC router requires tool parser factory".to_string());
        }

        let pipeline =
            Pipeline::new_regular(ctx.worker_registry.clone(), ctx.policy_registry.clone());
        let pipeline = {
            let sessions = ctx.router_config.atom_grpc_session;
            let sessions = sessions.then(|| ctx.worker_registry.clone());
            pipeline.with_engine(GrpcEngine::new().with_atom_session(sessions))
        };
        Ok(Self::with_pipeline(ctx, pipeline))
    }

    /// The router over `pipeline`; `new` gives it the pipeline over `ctx`'s registries.
    pub(super) fn with_pipeline(ctx: &Arc<AppContext>, pipeline: Pipeline) -> Self {
        let responses_context = ResponsesContext::new(
            Arc::new(pipeline.clone()),
            ctx.clone(),
            ctx.response_storage.clone(),
            ctx.conversation_storage.clone(),
            ctx.conversation_item_storage.clone(),
        );

        GrpcRouter {
            worker_registry: ctx.worker_registry.clone(),
            pipeline,
            app_context: ctx.clone(),
            responses_context,
            retry_config: ctx.router_config.effective_retry_config(),
        }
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
            "Processing chat completion request for model: {}",
            model_id.unwrap_or(UNKNOWN_MODEL_ID),
        );

        let pipeline = &self.pipeline;

        let request = Arc::new(body.clone());
        let headers_cloned = headers.cloned();
        let model_id_cloned = model_id.map(|s| s.to_string());
        let components = self.app_context.clone();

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
                    metrics_labels::WORKER_REGULAR,
                    metrics_labels::ENDPOINT_CHAT,
                );
                MeshMetrics::record_worker_retry_backoff(attempt, delay);
            },
            || {
                MeshMetrics::record_worker_retries_exhausted(
                    metrics_labels::WORKER_REGULAR,
                    metrics_labels::ENDPOINT_CHAT,
                );
            },
        )
        .await
    }

    async fn route_generate_impl(
        &self,
        headers: Option<&HeaderMap>,
        body: &GenerateRequest,
        model_id: Option<&str>,
    ) -> Response {
        debug!(
            "Processing generate request for model: {}",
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
                    metrics_labels::WORKER_REGULAR,
                    metrics_labels::ENDPOINT_GENERATE,
                );
                MeshMetrics::record_worker_retry_backoff(attempt, delay);
            },
            || {
                MeshMetrics::record_worker_retries_exhausted(
                    metrics_labels::WORKER_REGULAR,
                    metrics_labels::ENDPOINT_GENERATE,
                );
            },
        )
        .await
    }

    async fn route_responses_impl(
        &self,
        headers: Option<&HeaderMap>,
        body: &ResponsesRequest,
        model_id: Option<&str>,
    ) -> Response {
        responses_handlers::route_responses(
            &self.responses_context,
            Arc::new(body.clone()),
            headers.cloned(),
            model_id.map(|s| s.to_string()),
        )
        .await
    }
}

/// Whether `model_id`'s workers are ATOM's (`ModelRendering::atom`); those serve neither
/// media nor Responses.
pub(super) fn atom_serves(context: &AppContext, model_id: Option<&str>) -> bool {
    model_id.is_some_and(|model| context.model_rendering(model).is_some_and(|r| r.atom))
}

/// Why an ATOM gRPC worker of `model_id` cannot serve the chat `body`, as `sent` where
/// the caller has it, if it cannot.
pub(super) fn atom_chat_refusal(
    context: &AppContext,
    body: &ChatCompletionRequest,
    sent: Option<&SentChatBody>,
    model_id: Option<&str>,
) -> Option<Response> {
    if !atom_serves(context, model_id) {
        return None;
    }
    if ParsedInference::chat_carries_media(body) {
        return Some(media_refused());
    }
    if declares_message_tools(body, sent) {
        return Some(error::bad_request(
            "unsupported_message_tools",
            "ATOM gRPC workers are not sent the tools a message declares; route such chats \
             to ATOM over HTTP",
        ));
    }
    let sent_field = |key: &str| {
        sent.and_then(|sent| sent.get(key))
            .is_some_and(|v| !v.is_null())
    };
    if sent_field("functions") || sent_field("function_call") {
        return Some(error::bad_request(
            "unsupported_functions",
            "ATOM gRPC workers take `tools` and `tool_choice`, not the deprecated `functions` \
             and `function_call`",
        ));
    }
    if declares_namespaced_tools(sent) {
        return Some(error::bad_request(
            "unsupported_namespaced_tools",
            "ATOM gRPC workers are not sent a tool's namespace; route chats with namespaced \
             tools to ATOM over HTTP",
        ));
    }
    None
}

/// Whether a tool, or the tool choice, of the chat as `sent` names a namespace, beside or
/// inside its function.
fn declares_namespaced_tools(sent: Option<&SentChatBody>) -> bool {
    let named = |v: Option<&serde_json::Value>| v.is_some_and(|v| !v.is_null());
    let namespaced = |tool: &serde_json::Value| {
        named(tool.get("namespace")) || named(tool.get("function").and_then(|f| f.get("namespace")))
    };
    let tools = sent.and_then(|sent| sent.get("tools")?.as_array());
    let choice = sent.and_then(|sent| sent.get("tool_choice"));
    tools.is_some_and(|tools| tools.iter().any(namespaced)) || choice.is_some_and(namespaced)
}

/// Whether a message of the chat declares tools of its own, on any role as `sent`.
fn declares_message_tools(body: &ChatCompletionRequest, sent: Option<&SentChatBody>) -> bool {
    let declared = |tools: Option<&serde_json::Value>| {
        tools
            .and_then(serde_json::Value::as_array)
            .is_some_and(|t| !t.is_empty())
    };
    let sent_messages = sent.and_then(|sent| sent.get("messages")?.as_array());
    let typed = body.messages.iter().any(|message| {
        matches!(message, ChatMessage::Developer { tools: Some(tools), .. } if !tools.is_empty())
    });
    typed || sent_messages.is_some_and(|messages| messages.iter().any(|m| declared(m.get("tools"))))
}

/// ATOM gRPC workers take token ids alone, so a request's media would be dropped.
pub(super) fn media_refused() -> Response {
    error::bad_request(
        "unsupported_media",
        "ATOM gRPC workers serve no image, video, audio or embedding input",
    )
}

impl std::fmt::Debug for GrpcRouter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let stats = self.worker_registry.stats();
        f.debug_struct("GrpcRouter")
            .field("workers_count", &stats.total_workers)
            .finish()
    }
}

#[async_trait]
impl RouterTrait for GrpcRouter {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    async fn route_generate(
        &self,
        headers: Option<&HeaderMap>,
        body: &GenerateRequest,
        model_id: Option<&str>,
    ) -> Response {
        if atom_serves(&self.app_context, model_id) && ParsedInference::generate_carries_media(body)
        {
            return media_refused();
        }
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
        let refused = atom_chat_refusal(&self.app_context, body, sent.as_ref(), model_id);
        if let Some(refused) = refused {
            return refused;
        }
        self.route_chat_impl(headers, body, model_id, sent).await
    }

    async fn route_chat(
        &self,
        headers: Option<&HeaderMap>,
        body: &ChatCompletionRequest,
        model_id: Option<&str>,
    ) -> Response {
        if let Some(refused) = atom_chat_refusal(&self.app_context, body, None, model_id) {
            return refused;
        }
        self.route_chat_impl(headers, body, model_id, None).await
    }

    async fn route_completion(
        &self,
        headers: Option<&HeaderMap>,
        body: &CompletionRequest,
        model_id: Option<&str>,
    ) -> Response {
        let synthetic = match completion_to_generate(body) {
            Ok(g) if atom_serves(&self.app_context, model_id) => without_logprobs(g),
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

    async fn route_responses(
        &self,
        headers: Option<&HeaderMap>,
        body: &ResponsesRequest,
        model_id: Option<&str>,
    ) -> Response {
        if atom_serves(&self.app_context, model_id) {
            return error::not_implemented(
                "unsupported_api",
                "Responses requires an HTTP backend for ATOM workers",
            );
        }
        self.route_responses_impl(headers, body, model_id).await
    }

    async fn get_response(
        &self,
        _headers: Option<&HeaderMap>,
        response_id: &str,
        _query: Option<&str>,
    ) -> Response {
        get_response_impl(&self.responses_context, response_id).await
    }

    async fn cancel_response(
        &self,
        _headers: Option<&HeaderMap>,
        response_id: &str,
        _query: Option<&str>,
    ) -> Response {
        cancel_response_impl(&self.responses_context, response_id).await
    }

    fn router_type(&self) -> &'static str {
        "grpc"
    }
}
