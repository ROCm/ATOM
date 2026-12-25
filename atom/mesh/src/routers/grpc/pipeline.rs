//! Transport-neutral 4-step gRPC pipeline: prepare → plan → engine.dispatch → render.

use std::{sync::Arc, time::Instant};

use axum::response::Response;
use http::HeaderMap;
use tracing::error;

use super::engine::{DispatchContext, Dispatcher, GrpcEngine, PlanLoads};
use crate::{
    app_context::AppContext,
    core::{
        placement::{
            planner::DefaultPlanner,
            registry_adapters::{PolicyRegistryAdapter, WorkerRegistryAdapter},
            traits::{PdPlanner, PolicySource},
            types::{PlacementError, PlacementPlan, Protocol, RequestDescriptor},
        },
        WorkerRegistry, UNKNOWN_MODEL_ID,
    },
    observability::{
        metrics::{bool_to_static_str, metrics_labels, MeshMetrics},
        route_trace,
    },
    policies::PolicyRegistry,
    protocols::{
        chat::{ChatCompletionRequest, ChatCompletionResponse},
        generate::GenerateRequest,
    },
    routers::{
        comm::{
            error, metrics_utils::error_type_from_status,
            placement_response::placement_err_to_response,
        },
        prepare::{
            self, capabilities::Capabilities, generation_payload::GenerationPayload,
            response_context::ResponseContext,
        },
        render,
        token_handle::token_handle::TokenHandle,
    },
};

#[derive(Clone)]
pub(crate) struct Pipeline {
    planner: Arc<dyn PdPlanner>,
    engine: Arc<dyn Dispatcher>,
    backend_label: &'static str,
    /// The policies its planner places with, which a dispatch tells of the request it
    /// sends and of a worker that fails it; none with an injected planner.
    policies: Option<Arc<dyn PolicySource>>,
}

impl Pipeline {
    // The token bridge's: unused in a build without it (the `python` feature).
    #[cfg_attr(not(feature = "python"), allow(dead_code))]
    pub(crate) fn with_injected(
        planner: Arc<dyn PdPlanner>,
        engine: Arc<dyn Dispatcher>,
        backend_label: &'static str,
    ) -> Self {
        Self {
            planner,
            engine,
            backend_label,
            policies: None,
        }
    }
}

impl Pipeline {
    pub fn new_regular(
        worker_registry: Arc<WorkerRegistry>,
        policy_registry: Arc<PolicyRegistry>,
    ) -> Self {
        Self::with_label(
            worker_registry,
            policy_registry,
            metrics_labels::BACKEND_REGULAR,
            false,
        )
    }

    /// With `prefill_on_decode_rank`, decode is planned first and its prefill on its DP
    /// rank (`DefaultPlanner::with_prefill_on_decode_rank`), as `AtomPairs` maps it.
    pub fn new_pd(
        worker_registry: Arc<WorkerRegistry>,
        policy_registry: Arc<PolicyRegistry>,
        prefill_on_decode_rank: bool,
    ) -> Self {
        Self::with_label(
            worker_registry,
            policy_registry,
            metrics_labels::BACKEND_PD,
            prefill_on_decode_rank,
        )
    }

    /// Dispatches through `engine`, which the router built from its config.
    pub(crate) fn with_engine(self, engine: GrpcEngine) -> Self {
        Self {
            engine: Arc::new(engine),
            ..self
        }
    }

    fn with_label(
        worker_registry: Arc<WorkerRegistry>,
        policy_registry: Arc<PolicyRegistry>,
        backend_label: &'static str,
        prefill_on_decode_rank: bool,
    ) -> Self {
        let policies: Arc<dyn PolicySource> = Arc::new(PolicyRegistryAdapter::new(policy_registry));
        let planner = DefaultPlanner::new(
            Arc::new(WorkerRegistryAdapter::new(worker_registry)),
            policies.clone(),
        )
        .with_prefill_on_decode_rank(prefill_on_decode_rank);
        Self {
            planner: Arc::new(planner),
            engine: Arc::new(GrpcEngine::new()),
            backend_label,
            policies: Some(policies),
        }
    }

    pub async fn execute_chat(
        &self,
        req: Arc<ChatCompletionRequest>,
        headers: Option<HeaderMap>,
        model_id: Option<String>,
        components: Arc<AppContext>,
    ) -> Response {
        self.execute_chat_with(req, headers, model_id, components, None)
            .await
    }

    /// `execute_chat`, rendering the prompt with the chat's body as `sent`
    /// where the caller has it (`prepare::prepare_chat_with`). A chat the model's
    /// workers cannot take is refused (`Capabilities::refuse_chat`).
    pub async fn execute_chat_with(
        &self,
        req: Arc<ChatCompletionRequest>,
        headers: Option<HeaderMap>,
        model_id: Option<String>,
        components: Arc<AppContext>,
        sent: Option<Arc<serde_json::Map<String, serde_json::Value>>>,
    ) -> Response {
        let caps = Capabilities::of(&components, model_id.as_deref());
        if let Some(refused) = caps.refuse_chat(&req, sent.as_deref()) {
            return refused;
        }
        let start = Instant::now();
        let model = req.model.clone();
        let streaming = req.stream;
        MeshMetrics::record_router_request(
            metrics_labels::ROUTER_GRPC,
            self.backend_label,
            metrics_labels::CONNECTION_GRPC,
            &model,
            metrics_labels::ENDPOINT_CHAT,
            bool_to_static_str(streaming),
        );

        let (mut payload, mut resp_ctx) = match prepare::prepare_chat_with(
            req,
            headers,
            model_id,
            &components,
            sent.as_deref(),
        ) {
            Ok(t) => t,
            Err(e) => return self.record_chat_err(&model, start, e),
        };
        read_after_sent_prompt_ids(&mut resp_ctx);
        let stream = match self.dispatch(&mut payload, &resp_ctx).await {
            Ok(dispatched) => dispatched,
            Err(e) => return self.record_chat_err(&model, start, e),
        };

        let is_stream = resp_ctx.original.is_streaming();
        let response = if is_stream {
            render::chat_streaming::process(stream, resp_ctx, self.backend_label)
        } else {
            render::chat_aggregator::process(stream, resp_ctx).await
        };

        MeshMetrics::record_router_duration(
            metrics_labels::ROUTER_GRPC,
            self.backend_label,
            metrics_labels::CONNECTION_GRPC,
            &model,
            metrics_labels::ENDPOINT_CHAT,
            start.elapsed(),
        );
        response
    }

    /// A `/generate` the model's workers cannot take is refused
    /// (`Capabilities::refuse_generate`).
    pub async fn execute_generate(
        &self,
        req: Arc<GenerateRequest>,
        headers: Option<HeaderMap>,
        model_id: Option<String>,
        components: Arc<AppContext>,
    ) -> Response {
        let caps = Capabilities::of(&components, model_id.as_deref());
        if let Some(refused) = caps.refuse_generate(&req) {
            return refused;
        }
        let start = Instant::now();
        let model_for_metric = model_id
            .clone()
            .unwrap_or_else(|| UNKNOWN_MODEL_ID.to_string());
        let streaming = req.stream;
        MeshMetrics::record_router_request(
            metrics_labels::ROUTER_GRPC,
            self.backend_label,
            metrics_labels::CONNECTION_GRPC,
            &model_for_metric,
            metrics_labels::ENDPOINT_GENERATE,
            bool_to_static_str(streaming),
        );

        let (mut payload, resp_ctx) =
            match prepare::prepare_generate(req, headers, model_id, &components) {
                Ok(t) => t,
                Err(e) => return self.record_generate_err(&model_for_metric, start, e),
            };
        let stream = match self.dispatch(&mut payload, &resp_ctx).await {
            Ok(dispatched) => dispatched,
            Err(e) => return self.record_generate_err(&model_for_metric, start, e),
        };

        let is_stream = resp_ctx.original.is_streaming();
        let response = if is_stream {
            render::generate_streaming::process(stream, resp_ctx, self.backend_label)
        } else {
            render::generate_aggregator::process(stream, resp_ctx).await
        };

        MeshMetrics::record_router_duration(
            metrics_labels::ROUTER_GRPC,
            self.backend_label,
            metrics_labels::CONNECTION_GRPC,
            &model_for_metric,
            metrics_labels::ENDPOINT_GENERATE,
            start.elapsed(),
        );
        response
    }

    pub async fn execute_chat_for_responses(
        &self,
        req: Arc<ChatCompletionRequest>,
        headers: Option<HeaderMap>,
        model_id: Option<String>,
        components: Arc<AppContext>,
    ) -> Result<ChatCompletionResponse, Response> {
        if req.stream {
            return Err(error::bad_request(
                "streaming_not_supported",
                "Streaming is not supported in this context".to_string(),
            ));
        }

        let (mut payload, resp_ctx) = prepare::prepare_chat(req, headers, model_id, &components)?;
        let stream = self.dispatch(&mut payload, &resp_ctx).await?;

        render::chat_aggregator::process_typed(stream, resp_ctx).await
    }

    /// Plan the request and dispatch it with the plan's loads, which its stream holds.
    async fn dispatch(
        &self,
        payload: &mut GenerationPayload,
        ctx: &ResponseContext,
    ) -> Result<TokenHandle, Response> {
        // The selection's cache estimate lives as long as the attempt: the dispatch reads
        // it for the cached tokens the engine will report (`route_trace::estimate`).
        let attempt = async {
            let placement = self.plan_for(payload, ctx).await?;
            let loads = PlanLoads::reserve(&placement, ctx.headers.as_ref());
            let dispatch = DispatchContext {
                policies: self.policies.as_deref(),
                ..DispatchContext::of(ctx)
            };
            self.engine
                .dispatch(&placement, loads, payload, dispatch)
                .await
                .map_err(Response::from)
        };
        route_trace::estimated(attempt).await.0
    }

    async fn plan_for(
        &self,
        payload: &GenerationPayload,
        resp_ctx: &ResponseContext,
    ) -> Result<PlacementPlan, Response> {
        let tokens = if payload.token_ids.is_empty() {
            None
        } else {
            Some(payload.token_ids.as_slice())
        };
        let descriptor = RequestDescriptor {
            model_id: resp_ctx.model_id.as_deref(),
            protocol: Some(Protocol::Grpc),
            text: resp_ctx.original_text.as_deref(),
            tokens,
            headers: resp_ctx.headers.as_ref(),
            stream: resp_ctx.original.is_streaming(),
            // Image routing keys are HTTP chat only: this path routes on
            // the text and tokens alone.
            media_count: 0,
        };
        self.planner
            .plan(&descriptor)
            .await
            .map_err(|e| placement_err_to_response_log(e, resp_ctx.model_id.as_deref()))
    }

    fn record_chat_err(&self, model: &str, _start: Instant, resp: Response) -> Response {
        MeshMetrics::record_router_error(
            metrics_labels::ROUTER_GRPC,
            self.backend_label,
            metrics_labels::CONNECTION_GRPC,
            model,
            metrics_labels::ENDPOINT_CHAT,
            error_type_from_status(resp.status()),
        );
        resp
    }

    fn record_generate_err(&self, model: &str, _start: Instant, resp: Response) -> Response {
        MeshMetrics::record_router_error(
            metrics_labels::ROUTER_GRPC,
            self.backend_label,
            metrics_labels::CONNECTION_GRPC,
            model,
            metrics_labels::ENDPOINT_GENERATE,
            error_type_from_status(resp.status()),
        );
        resp
    }
}

/// Prompt ids a token bridge request was sent run in place of its render, so the
/// reply's channel is the one they open, as on the OpenAI server
/// (`prompt_tokens_start_in_reasoning`), not the render's: among the markers
/// the render's opener is read from, the model's profile's.
#[cfg(feature = "python")]
fn read_after_sent_prompt_ids(ctx: &mut ResponseContext) {
    if let Some(ids) = crate::routers::atom_bridge::sent_prompt_token_ids() {
        let markers = &ctx.dialect.reasoning.open_markers;
        ctx.prompt_opener = prepare::chat_render::prompt_ids_opener(&ids, &*ctx.tokenizer, markers);
    }
}

/// No token bridge in a build without the `python` feature, and so no sent ids.
#[cfg(not(feature = "python"))]
fn read_after_sent_prompt_ids(_ctx: &mut ResponseContext) {}

fn placement_err_to_response_log(err: PlacementError, model_id: Option<&str>) -> Response {
    error!(
        function = "Pipeline::plan_for",
        model_id = %model_id.unwrap_or(UNKNOWN_MODEL_ID),
        error = %err,
        "Placement planner returned error"
    );
    placement_err_to_response(err, model_id)
}
