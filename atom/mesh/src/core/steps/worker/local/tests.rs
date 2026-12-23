// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! gRPC workers through the local worker registration workflow and its tokenizer job:
//! an ATOM worker's detection, labels, chat template, DP ranks and KV event sources;
//! vLLM's.

use std::{
    sync::{Arc, Mutex},
    time::Duration,
};

use mesh_grpc::vllm_proto as vllm;
use serde_json::{json, Value};
use tonic::{
    transport::{server::Router, server::TcpIncoming, Server},
    Request, Response, Status, Streaming,
};
use wfaas::WorkflowId;

use super::{create_local_worker_workflow_data, follow_kv_events::read_sources, get_dp_info};
use crate::{
    app_context::AppContext,
    atom_engine::grpc::{
        atom_engine_server::{AtomEngine, AtomEngineServer},
        generate_response, AbortRequest, AbortResponse, Frames, GenerateComplete, GenerateRequest,
        GenerateResponse, GetModelInfoRequest, GetModelInfoResponse, GetServerInfoRequest,
        GetServerInfoResponse, HealthCheckRequest, HealthCheckResponse,
        PrepareStructuredOutputRequest, PrepareStructuredOutputResponse,
    },
    config::RouterConfig,
    core::{
        backend_profile::DpSizeSource, placement::PlacementPlan, steps::WorkflowEngines,
        worker::RuntimeType, JobQueue, JobQueueConfig,
    },
    protocols::{
        chat::ChatCompletionRequest, generate::GenerateRequest as GenerateBody,
        worker_spec::WorkerConfigRequest,
    },
    routers::{
        grpc::engine::{DispatchContext, GrpcEngine, PlanLoads},
        prepare::{build_generate_payload, prepare_chat, prepare_generate},
        test_mocks::{app_context::app_context_with_router_config, tokenizer::hf_tokenizer_path},
    },
    tokenizer::{registry::TokenizerRegistry, traits::Tokenizer, MockTokenizer},
};

type Empty<T> = tokio_stream::Empty<Result<T, Status>>;
type VllmStream =
    std::pin::Pin<Box<dyn futures::Stream<Item = Result<vllm::GenerateResponse, Status>> + Send>>;

/// An ATOM instance as registration sees it: its model info and DP size. Each Generate
/// records its DP rank and completes.
#[derive(Default)]
struct FakeAtom {
    info: GetModelInfoResponse,
    dp_size: usize,
    ranks: Mutex<Vec<Option<i32>>>,
    /// HealthCheck answers unhealthy.
    unhealthy: bool,
    /// GetServerInfo's `kv_event_sources_json`: the body of ATOM's /kv_event_sources.
    kv_event_sources: String,
}

#[tonic::async_trait]
impl AtomEngine for FakeAtom {
    type GenerateStream = tokio_stream::Once<Result<GenerateResponse, Status>>;
    type SessionStream = Empty<Frames>;

    async fn generate(
        &self,
        request: Request<GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        let rank = request.into_inner().data_parallel_rank;
        self.ranks.lock().unwrap().push(rank);
        let complete = generate_response::Response::Complete(GenerateComplete::default());
        Ok(Response::new(tokio_stream::once(Ok(GenerateResponse {
            response: Some(complete),
        }))))
    }

    async fn abort(&self, _: Request<AbortRequest>) -> Result<Response<AbortResponse>, Status> {
        Err(Status::unimplemented("abort"))
    }

    async fn get_model_info(
        &self,
        _: Request<GetModelInfoRequest>,
    ) -> Result<Response<GetModelInfoResponse>, Status> {
        Ok(Response::new(self.info.clone()))
    }

    async fn get_server_info(
        &self,
        _: Request<GetServerInfoRequest>,
    ) -> Result<Response<GetServerInfoResponse>, Status> {
        // As ATOM's /server_info body names them.
        let server_info =
            json!({ "model_id": self.info.served_model_name, "dp_size": self.dp_size });
        Ok(Response::new(GetServerInfoResponse {
            server_info_json: server_info.to_string(),
            kv_event_sources_json: self.kv_event_sources.clone(),
            ..Default::default()
        }))
    }

    async fn health_check(
        &self,
        _: Request<HealthCheckRequest>,
    ) -> Result<Response<HealthCheckResponse>, Status> {
        Ok(Response::new(HealthCheckResponse {
            healthy: !self.unhealthy,
            message: if self.unhealthy {
                "engine core died".into()
            } else {
                String::new()
            },
        }))
    }

    async fn session(
        &self,
        _: Request<Streaming<Frames>>,
    ) -> Result<Response<Self::SessionStream>, Status> {
        Err(Status::unimplemented("session"))
    }

    async fn prepare_structured_output(
        &self,
        _: Request<PrepareStructuredOutputRequest>,
    ) -> Result<Response<PrepareStructuredOutputResponse>, Status> {
        Err(Status::unimplemented("prepare_structured_output"))
    }
}

/// A vLLM instance that answers HealthCheck and GetModelInfo. With `completes`, a Generate
/// answers its Complete at once; else its call never opens.
#[derive(Default)]
struct FakeVllm {
    completes: bool,
}

#[tonic::async_trait]
impl vllm::vllm_engine_server::VllmEngine for FakeVllm {
    type GenerateStream = VllmStream;

    async fn generate(
        &self,
        _: Request<vllm::GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        let complete = vllm::generate_response::Response::Complete(Default::default());
        let complete = vllm::GenerateResponse {
            response: Some(complete),
        };
        if !self.completes {
            futures::future::pending::<()>().await;
        }
        let stream: VllmStream = Box::pin(futures::stream::iter([Ok(complete)]));
        Ok(Response::new(stream))
    }

    async fn embed(
        &self,
        _: Request<vllm::EmbedRequest>,
    ) -> Result<Response<vllm::EmbedResponse>, Status> {
        Err(Status::unimplemented("embed"))
    }

    async fn health_check(
        &self,
        _: Request<vllm::HealthCheckRequest>,
    ) -> Result<Response<vllm::HealthCheckResponse>, Status> {
        Ok(Response::new(vllm::HealthCheckResponse {
            healthy: true,
            message: String::new(),
        }))
    }

    async fn abort(
        &self,
        _: Request<vllm::AbortRequest>,
    ) -> Result<Response<vllm::AbortResponse>, Status> {
        Err(Status::unimplemented("abort"))
    }

    async fn get_model_info(
        &self,
        _: Request<vllm::GetModelInfoRequest>,
    ) -> Result<Response<vllm::GetModelInfoResponse>, Status> {
        Ok(Response::new(vllm::GetModelInfoResponse {
            model_path: hf_tokenizer_path().into(),
            max_context_length: 2048,
            ..Default::default()
        }))
    }

    async fn get_server_info(
        &self,
        _: Request<vllm::GetServerInfoRequest>,
    ) -> Result<Response<vllm::GetServerInfoResponse>, Status> {
        Err(Status::unimplemented("get_server_info"))
    }
}

/// Serves `router` on a free local port and returns its `grpc://` URL.
async fn serve(router: Router) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("grpc://{}", listener.local_addr().unwrap());
    tokio::spawn(router.serve_with_incoming(TcpIncoming::from(listener)));
    url
}

async fn serve_atom(info: GetModelInfoResponse) -> String {
    let fake = FakeAtom {
        info,
        ..Default::default()
    };
    serve(Server::builder().add_service(AtomEngineServer::new(fake))).await
}

/// GetModelInfo of model `name`, whose tokenizer is the HF test fixture.
fn model_info(name: &str, chat_template: &str, default_kwargs: &str) -> GetModelInfoResponse {
    GetModelInfoResponse {
        model_path: format!("/models/{name}"),
        tokenizer_path: hf_tokenizer_path().into(),
        served_model_name: name.into(),
        max_context_length: 4096,
        eos_token_ids: vec![2, 7],
        chat_template: Some(chat_template.into()),
        default_chat_template_kwargs_json: default_kwargs.into(),
        reasoning_open_markers: Vec::new(),
        ..Default::default()
    }
}

/// A router context with the job queue and workflow engines that registration uses.
fn context() -> Arc<AppContext> {
    context_with(RouterConfig::default())
}

fn context_with(config: RouterConfig) -> Arc<AppContext> {
    let ctx = app_context_with_router_config(config);
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&ctx));
    ctx.worker_job_queue.set(queue).unwrap();
    let engines = WorkflowEngines::new(&ctx.router_config);
    ctx.workflow_engines.set(engines).unwrap();
    ctx
}

/// Runs the local worker registration workflow on `config`, as an AddWorker job does.
async fn register(ctx: &Arc<AppContext>, config: Value) -> Result<String, String> {
    let config: WorkerConfigRequest = serde_json::from_value(config).unwrap();
    let url = config.url.clone();
    let engine = &ctx.workflow_engines.get().unwrap().local_worker;
    let data = create_local_worker_workflow_data(config, ctx.clone());
    let id = engine
        .start_workflow(WorkflowId::new("local_worker_registration"), data)
        .await
        .unwrap();
    engine
        .wait_for_completion(id, &url, Duration::from_secs(60))
        .await
}

/// The prompt the gRPC pipeline renders for a user's "hi" once the tokenizer job
/// has registered `model`'s tokenizer.
async fn render(ctx: &Arc<AppContext>, model: &str, kwargs: Value) -> String {
    wait_for_tokenizer(ctx, model).await;
    let body = json!({
        "model": model,
        "messages": [{"role": "user", "content": "hi"}],
        "chat_template_kwargs": kwargs,
    });
    let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
    let (_, resp) = prepare_chat(Arc::new(request), None, Some(model.into()), ctx).unwrap();
    resp.original_text.unwrap()
}

#[tokio::test]
async fn an_atom_worker_registers_as_atom_with_its_model_info_labels() {
    let info = GetModelInfoResponse {
        usage_on_finish: true,
        ..model_info("atom-labels", "label: {{ messages[0].content }}", "{}")
    };
    let url = serve_atom(info).await;
    let ctx = context();
    register(&ctx, json!({ "url": url })).await.unwrap();

    let worker = ctx.worker_registry.get_by_url(&url).unwrap();
    assert_eq!(worker.metadata().runtime_type, RuntimeType::Atom);
    assert_eq!(worker.model_id(), "atom-labels");
    let labels = &worker.metadata().labels;
    for (key, value) in [
        ("model_path", "/models/atom-labels"),
        ("tokenizer_path", hf_tokenizer_path()),
        ("served_model_name", "atom-labels"),
        ("max_context_length", "4096"),
        ("eos_token_ids", "[2,7]"),
        ("chat_template", "label: {{ messages[0].content }}"),
        ("default_chat_template_kwargs_json", "{}"),
        ("usage_on_finish", "true"),
    ] {
        assert_eq!(labels.get(key).map(String::as_str), Some(value), "{key}");
    }
}

#[tokio::test]
async fn an_atom_workers_parsers_come_from_its_model_info_unless_configured() {
    // ATOM's own names, which atomesh maps to its parsers.
    let info = GetModelInfoResponse {
        tool_call_format: Some("qwen".into()),
        reasoning_end_marker: Some("</think>".into()),
        ..model_info("atom-parsers", "", "{}")
    };
    let labelled = serve_atom(info.clone()).await;
    let configured = serve_atom(info).await;
    let unformatted = serve_atom(model_info("atom-no-format", "", "{}")).await;
    let ctx = context();
    register(&ctx, json!({ "url": labelled })).await.unwrap();
    register(&ctx, json!({ "url": configured, "tool_parser": "kimik2" }))
        .await
        .unwrap();
    register(&ctx, json!({ "url": unformatted })).await.unwrap();

    let think = Some("atom_markers:</think>");
    let worker = ctx.worker_registry.get_by_url(&labelled).unwrap();
    assert_eq!(worker.tool_parser(), Some("qwen_xml"));
    assert_eq!(worker.reasoning_parser(), think);
    let worker = ctx.worker_registry.get_by_url(&configured).unwrap();
    assert_eq!(worker.tool_parser(), Some("kimik2"));
    assert_eq!(worker.reasoning_parser(), think);
    // No format: ATOM parses no tool calls, nor does atomesh by the model name.
    let worker = ctx.worker_registry.get_by_url(&unformatted).unwrap();
    assert_eq!(worker.tool_parser(), Some("passthrough"));
}

#[test]
fn atom_format_names_map_to_atomeshs_parsers() {
    use crate::routers::grpc::engine::atom::{reasoning_parser, tool_call_parser};
    for (format, parser) in [
        ("dsml_v41", Some("dsml_v41")),
        ("kimi", Some("kimik2")),
        ("qwen", Some("qwen_xml")),
        ("minimax", Some("minimax")),
        ("glm", None), // atomesh's model-name mapping tells GLM's dialects apart
    ] {
        assert_eq!(tool_call_parser(format), parser, "{format}");
    }
    let think = reasoning_parser("</think>");
    assert_eq!(think.as_deref(), Some("atom_markers:</think>"));
    let k3 = reasoning_parser("<|close|>think<|sep|>");
    assert_eq!(k3.as_deref(), Some("kimi_k3"));
    // A closer atomesh names no parser for is read from the marker itself, not by the
    // model name, whose MiniMax-M2 parser never sees M3.1's `</mm:think>`.
    let m3 = reasoning_parser("</mm:think>");
    assert_eq!(m3.as_deref(), Some("atom_markers:</mm:think>"));
}

#[tokio::test]
async fn an_atom_model_without_a_chat_template_answers_chats_with_501() {
    let info = GetModelInfoResponse {
        chat_template: None,
        ..model_info("atom-encoder", "", "{}")
    };
    let url = serve_atom(info).await;
    let ctx = context();
    register(&ctx, json!({ "url": url })).await.unwrap();
    wait_for_tokenizer(&ctx, "atom-encoder").await;

    let model = || Some("atom-encoder".to_string());
    let chat = json!({"model": "atom-encoder", "messages": [{"role": "user", "content": "hi"}]});
    let chat: ChatCompletionRequest = serde_json::from_value(chat).unwrap();
    let Err(refused) = prepare_chat(Arc::new(chat), None, model(), &ctx) else {
        panic!("a chat atomesh cannot render as ATOM does is refused");
    };
    assert_eq!(refused.status(), http::StatusCode::NOT_IMPLEMENTED);
    let completion: GenerateBody = serde_json::from_value(json!({"text": "hi"})).unwrap();
    assert!(prepare_generate(Arc::new(completion), None, model(), &ctx).is_ok());
}

/// A DeepSeek V4 tokenizer renders with its encoder as ATOM does (`ChatControls`),
/// whatever template the ATOM worker advertises.
#[tokio::test]
async fn an_atom_model_whose_tokenizer_renders_with_its_encoder_serves_chats() {
    let dir = tempfile::TempDir::new().unwrap();
    std::fs::copy(hf_tokenizer_path(), dir.path().join("tokenizer.json")).unwrap();
    let config = json!({"architectures": ["DeepseekV4ForCausalLM"], "model_type": "deepseek_v4"});
    std::fs::write(dir.path().join("config.json"), config.to_string()).unwrap();
    let info = GetModelInfoResponse {
        tokenizer_path: dir.path().to_str().unwrap().into(),
        ..model_info("atom-deepseek", "atom: {{ messages[0].content }}", "{}")
    };
    let url = serve_atom(info).await;
    let ctx = context();
    register(&ctx, json!({ "url": url })).await.unwrap();
    wait_for_tokenizer(&ctx, "atom-deepseek").await;
    let chat = json!({"model": "atom-deepseek", "messages": [{"role": "user", "content": "hi"}]});
    let chat: ChatCompletionRequest = serde_json::from_value(chat).unwrap();
    prepare_chat(Arc::new(chat), None, Some("atom-deepseek".into()), &ctx)
        .expect("a chat rendered with the model's encoder is served");
}

/// Waits for the tokenizer job to register `model`'s tokenizer.
async fn wait_for_tokenizer(ctx: &Arc<AppContext>, model: &str) {
    let registered = async {
        while !ctx.tokenizer_registry.contains(model) {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    };
    tokio::time::timeout(Duration::from_secs(60), registered)
        .await
        .expect("the tokenizer job registers the model's tokenizer");
}

/// An ATOM worker whose HealthCheck reports it unhealthy is not registered, as an HTTP
/// worker whose /health fails is not.
#[tokio::test]
async fn an_atom_worker_reporting_unhealthy_is_not_registered() {
    let fake = FakeAtom {
        info: model_info("atom-down", "", "{}"),
        unhealthy: true,
        ..Default::default()
    };
    let url = serve(Server::builder().add_service(AtomEngineServer::new(fake))).await;
    let ctx = context_with(RouterConfig {
        worker_startup_timeout_secs: 2,
        ..Default::default()
    });
    let error = register(&ctx, json!({ "url": url })).await.unwrap_err();

    assert!(error.contains("engine core died"), "{error}");
    assert!(ctx.worker_registry.get_by_url(&url).is_none());
}

#[tokio::test]
async fn the_tokenizer_job_renders_with_the_label_template_without_a_flag() {
    let info = model_info("atom-template", "label: {{ messages[0].content }}", "{}");
    let url = serve_atom(info).await;
    let ctx = context();
    register(&ctx, json!({ "url": url })).await.unwrap();

    // The fixture's own template would render "user: hi".
    let rendered = render(&ctx, "atom-template", Value::Null).await;
    assert_eq!(rendered, "label: hi");
}

/// Runs the worker removal workflow on `url`, as a RemoveWorker job does.
async fn remove(ctx: &Arc<AppContext>, url: &str) {
    let engine = &ctx.workflow_engines.get().unwrap().worker_removal;
    let data = super::create_worker_removal_workflow_data(url.into(), ctx.clone());
    let id = engine
        .start_workflow(WorkflowId::new("worker_removal"), data)
        .await
        .unwrap();
    let done = engine.wait_for_completion(id, url, Duration::from_secs(30));
    done.await.unwrap();
}

/// A model's workers are one build: a worker advertising another template is refused
/// while one is registered; once the last leaves, the model is forgotten and the next
/// worker renders with its own template.
#[tokio::test]
async fn a_worker_with_another_template_is_refused_until_the_model_s_last_worker_leaves() {
    let ctx = context();
    let worker = |template: &str| {
        let template = format!("{template}: {{{{ messages[0].content }}}}");
        serve_atom(model_info("atom-retemplate", &template, "{}"))
    };
    let first = worker("first").await;
    register(&ctx, json!({ "url": first })).await.unwrap();
    assert_eq!(
        render(&ctx, "atom-retemplate", Value::Null).await,
        "first: hi"
    );

    let second = worker("second").await;
    let refused = register(&ctx, json!({ "url": second })).await.unwrap_err();
    assert!(refused.contains("differ from those"), "{refused}");
    assert!(ctx.worker_registry.get_by_url(&second).is_none());

    remove(&ctx, &first).await;
    register(&ctx, json!({ "url": second })).await.unwrap();
    assert_eq!(
        render(&ctx, "atom-retemplate", Value::Null).await,
        "second: hi"
    );
}

/// A vLLM worker of `model`, which advertises no rendering, as its registration asks.
async fn vllm_worker(model: &str) -> Value {
    let service = vllm::vllm_engine_server::VllmEngineServer::new(FakeVllm::default());
    let url = serve(Server::builder().add_service(service)).await;
    json!({ "url": url, "model_id": model })
}

/// A model's first worker sets its rendering, none included: a vLLM worker, which
/// advertises none, joins no ATOM model, nor an ATOM worker a vLLM one's until it leaves.
#[tokio::test]
async fn a_model_s_workers_advertise_one_rendering() {
    let ctx = context();
    let templated =
        |model: &str| serve_atom(model_info(model, "t: {{ messages[0].content }}", "{}"));
    let atom = templated("atom-set").await;
    register(&ctx, json!({ "url": atom })).await.unwrap();
    let refused = register(&ctx, vllm_worker("atom-set").await).await;
    assert!(refused.unwrap_err().contains("differ from those"));

    let vllm = vllm_worker("vllm-set").await;
    register(&ctx, vllm.clone()).await.unwrap();
    wait_for_tokenizer(&ctx, "vllm-set").await;
    let atom = templated("vllm-set").await;
    let refused = register(&ctx, json!({ "url": atom })).await;
    assert!(refused.unwrap_err().contains("differ from those"));
    remove(&ctx, vllm["url"].as_str().unwrap()).await;
    register(&ctx, json!({ "url": atom })).await.unwrap();
    // The tokenizer the vLLM worker left is loaded again with the ATOM worker's template.
    assert_eq!(render(&ctx, "vllm-set", Value::Null).await, "t: hi");
}

/// Workers of one model registering together with different templates: one is admitted.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn workers_registering_together_with_different_templates_admit_one() {
    let ctx = context();
    let mut urls = Vec::new();
    for n in 0..4 {
        let template = format!("{n}: {{{{ messages[0].content }}}}");
        urls.push(serve_atom(model_info("atom-race", &template, "{}")).await);
    }
    let registering = urls.iter().map(|url| register(&ctx, json!({ "url": url })));
    let results = futures::future::join_all(registering).await;
    let admitted = results.iter().filter(|result| result.is_ok()).count();
    assert_eq!(admitted, 1, "{results:?}");
    assert_eq!(ctx.worker_registry.get_by_model("atom-race").len(), 1);
}

/// A rendering label that does not parse is refused at registration, not at each chat.
#[tokio::test]
async fn a_worker_whose_default_template_kwargs_do_not_parse_is_refused() {
    let url = serve_atom(model_info("atom-bad-kwargs", "{{ messages }}", "not json")).await;
    let ctx = context();
    let refused = register(&ctx, json!({ "url": url })).await.unwrap_err();
    let expected = "Invalid default_chat_template_kwargs_json label not json";
    assert!(refused.contains(expected), "{refused}");
    assert!(ctx.worker_registry.get_by_url(&url).is_none());
}

/// Runs the worker update workflow on `url`, as an UpdateWorker job does.
async fn update(ctx: &Arc<AppContext>, url: &str, update: Value) -> Result<String, String> {
    let update = serde_json::from_value(update).unwrap();
    let engine = &ctx.workflow_engines.get().unwrap().worker_update;
    let data = super::create_worker_update_workflow_data(url.into(), update, ctx.clone());
    let id = engine
        .start_workflow(WorkflowId::new("worker_update"), data)
        .await
        .unwrap();
    engine
        .wait_for_completion(id, url, Duration::from_secs(30))
        .await
}

/// A worker's rendering labels are fixed while it is registered; its other labels are not.
#[tokio::test]
async fn an_update_cannot_change_a_workers_rendering_labels() {
    let url = serve_atom(model_info("atom-update", "{{ messages }}", "{}")).await;
    let ctx = context();
    register(&ctx, json!({ "url": url })).await.unwrap();

    let relabel = json!({"labels": {"default_chat_template_kwargs_json": r#"{"flag": 1}"#}});
    let refused = update(&ctx, &url, relabel).await.unwrap_err();
    assert!(
        refused.contains("is fixed while it is registered"),
        "{refused}"
    );
    update(&ctx, &url, json!({"labels": {"zone": "a"}}))
        .await
        .unwrap();
    let labels = ctx
        .worker_registry
        .get_by_url(&url)
        .unwrap()
        .metadata()
        .labels
        .clone();
    let kept = ["default_chat_template_kwargs_json", "zone"].map(|label| labels[label].clone());
    assert_eq!(kept, ["{}", "a"]);
}

#[tokio::test]
async fn default_template_kwargs_join_the_request_kwargs_the_request_winning() {
    let template = "{{ greeting }} {{ flag }}: {{ messages[0].content }}";
    let defaults = r#"{"greeting": "hello", "flag": "default"}"#;
    let url = serve_atom(model_info("atom-kwargs", template, defaults)).await;
    let ctx = context();
    register(&ctx, json!({ "url": url })).await.unwrap();

    let rendered = render(&ctx, "atom-kwargs", Value::Null).await;
    assert_eq!(rendered, "hello default: hi");
    let rendered = render(&ctx, "atom-kwargs", json!({ "flag": "request" })).await;
    assert_eq!(rendered, "hello request: hi");
}

/// The router's own tokenizer, named by its `--model-path` as its startup job names it,
/// stays for the model's first ATOM worker while the router's `--chat-template` renders
/// it, the worker's config carrying that template too; a worker bringing its own template
/// has it loaded again from the router's source,
/// even where the worker's own tokenizer path is one the router cannot read.
#[tokio::test]
async fn the_routers_own_tokenizer_keeps_its_source_for_a_models_first_worker() {
    let source = hf_tokenizer_path().to_string();
    let dir = tempfile::TempDir::new().unwrap();
    let router_template = dir.path().join("router.jinja");
    std::fs::write(&router_template, "router: {{ messages[0].content }}").unwrap();
    for configured in [Some(router_template.to_str().unwrap().to_string()), None] {
        let ctx = context_with(RouterConfig {
            model_path: Some(source.clone()),
            chat_template: configured.clone(),
            ..Default::default()
        });
        let id = TokenizerRegistry::generate_id();
        let own: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new());
        let loaded = ctx
            .tokenizer_registry
            .load(&id, &source, &source, || async { Ok(own) });
        loaded.await.unwrap();
        let info = GetModelInfoResponse {
            tokenizer_path: "/not/on/the/router".into(),
            ..model_info("atom-own", "worker: {{ messages[0].content }}", "{}")
        };
        let url = serve_atom(info).await;
        // A startup worker's config carries the router's own `--chat-template`.
        let registration = json!({ "url": url, "model_id": source, "chat_template": configured });
        register(&ctx, registration).await.unwrap();
        if configured.is_some() {
            let kept = ctx.tokenizer_registry.get_by_name(&source).map(|e| e.id);
            assert_eq!(kept, Some(id));
            continue;
        }
        assert_eq!(render(&ctx, &source, Value::Null).await, "worker: hi");
        let entry = ctx.tokenizer_registry.get_by_name(&source).unwrap();
        assert_eq!(
            (entry.source.as_str(), entry.id != id),
            (source.as_str(), true)
        );
    }
}

#[tokio::test]
async fn a_vllm_worker_is_still_detected_as_vllm() {
    let service = vllm::vllm_engine_server::VllmEngineServer::new(FakeVllm::default());
    let url = serve(Server::builder().add_service(service)).await;
    let ctx = context();
    register(&ctx, json!({ "url": url })).await.unwrap();

    let worker = ctx.worker_registry.get_by_url(&url).unwrap();
    assert_eq!(worker.metadata().runtime_type, RuntimeType::Vllm);
    let labels = &worker.metadata().labels;
    assert_eq!(labels.get("max_context_length").unwrap(), "2048");
}

/// A vLLM gRPC worker reports no KV event sources: the source declared to the router for
/// it (`--kv-event-source`) is followed from its registration, under the rank and the
/// block size declared, and the worker reads the store declared for its URL. One with none
/// declared registers and is not followed.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_grpc_worker_is_followed_at_the_kv_event_source_declared_for_it() {
    use zeromq::Socket;
    let mut publisher = zeromq::PubSocket::new();
    let bound = publisher.bind("tcp://127.0.0.1:0").await.unwrap();
    let port = bound.to_string().rsplit_once(':').unwrap().1.to_string();
    let declared = vllm_worker("vllm-events").await;
    let undeclared = vllm_worker("vllm-events").await;
    let url = |worker: &Value| worker["url"].as_str().unwrap().to_string();
    let source = json!({"worker": url(&declared), "rank": 1, "endpoint": format!("tcp://*:{port}"),
        "block_size": 128, "topic": "kv"});
    let rule = json!({"key_prefix": "vllm-events@tp_rank:0@pcp0@dcp0@pp_rank:0@group:0",
        "hash_block_tokens": 128, "block_tokens": 128});
    let store = json!({"id": "p-store", "model": "vllm-events",
        "backend": {"mooncake_admin": ["http://127.0.0.1:9"]}, "key_rule": {"vllm_block": rule},
        "readers": ["grpc://127.0.0.1:*"]});
    // The router is started for no backend: the worker's service is detected as vLLM's.
    let ctx = context_with(RouterConfig {
        kv_events: true,
        kv_event_sources: vec![serde_json::from_value(source).unwrap()],
        kv_storage_sources: vec![serde_json::from_value(store).unwrap()],
        ..Default::default()
    });
    register(&ctx, declared.clone()).await.unwrap();
    register(&ctx, undeclared.clone()).await.unwrap();
    for worker in [&declared, &undeclared] {
        assert!(ctx.worker_registry.get_by_url(&url(worker)).is_some());
    }

    let monitor = ctx.kv_event_monitor.as_ref().unwrap();
    let followed = monitor.sources();
    assert_eq!(followed.len(), 1, "{followed:?}");
    let source = &followed[0].source;
    assert_eq!(
        (followed[0].worker.as_str(), followed[0].dp_rank),
        (url(&declared).as_str(), 1)
    );
    assert_eq!(source.endpoint, format!("tcp://127.0.0.1:{port}"));
    assert_eq!((source.block_size, source.topic.as_str()), (128, "kv"));
    // A vLLM publisher's first batch holds events: so the stream is read.
    assert!(source.first_batch_holds_events);
    for _ in 0..500 {
        if monitor.sources()[0].connected {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(monitor.sources()[0].connected);
    // The declared store names both workers' URLs: the one followed reads it.
    let stores = ctx.kv_storage.as_ref().unwrap().status().await;
    let readers: Vec<&str> = (stores[0].source.readers.iter())
        .map(String::as_str)
        .collect();
    assert_eq!(readers, [url(&declared).as_str()]);
}

/// A model whose workers advertise no rendering keeps its tokenizer when its last worker
/// leaves, as on main, so its next worker's chats need no reload.
#[tokio::test]
async fn a_model_without_a_rendering_keeps_its_tokenizer_when_its_last_worker_leaves() {
    let service = vllm::vllm_engine_server::VllmEngineServer::new(FakeVllm::default());
    let url = serve(Server::builder().add_service(service)).await;
    let ctx = context();
    register(&ctx, json!({ "url": url })).await.unwrap();
    let model = ctx
        .worker_registry
        .get_by_url(&url)
        .unwrap()
        .model_id()
        .to_string();
    wait_for_tokenizer(&ctx, &model).await;
    let loaded = ctx.tokenizer_registry.get_by_name(&model).map(|e| e.id);
    remove(&ctx, &url).await;
    assert!(ctx.worker_registry.get_by_model(&model).is_empty());
    assert_eq!(
        ctx.tokenizer_registry.get_by_name(&model).map(|e| e.id),
        loaded
    );
}

/// A vLLM pair's dual dispatch ends P's load and prefill charge at P's Complete, while D's
/// call has not even opened.
#[tokio::test]
async fn a_vllm_pair_s_prefill_load_ends_at_p_s_complete() {
    use crate::core::{worker::ConnectionMode, BasicWorkerBuilder, Worker, WorkerType};

    let worker = |url: String, worker_type| -> Arc<dyn Worker> {
        let builder = BasicWorkerBuilder::new(url)
            .worker_type(worker_type)
            .connection_mode(ConnectionMode::Grpc { port: None })
            .runtime_type(RuntimeType::Vllm);
        Arc::new(builder.build())
    };
    let server = |completes| {
        let service = vllm::vllm_engine_server::VllmEngineServer::new(FakeVllm { completes });
        serve(Server::builder().add_service(service))
    };
    let prefill = worker(
        server(true).await,
        WorkerType::Prefill {
            bootstrap_port: None,
        },
    );
    let decode = worker(server(false).await, WorkerType::Decode);
    let plan = PlacementPlan::Pair {
        prefill: prefill.clone(),
        decode: decode.clone(),
        prefill_policy: "rr",
        decode_policy: "rr",
        prefill_tokens: 7,
        decode_tokens: None,
    };
    let body: GenerateBody = serde_json::from_value(json!({ "input_ids": [7, 8, 9] })).unwrap();
    let mut payload = build_generate_payload("r".into(), &body, None, vec![7, 8, 9]);
    let tokenizer = MockTokenizer::new();
    let dispatch = DispatchContext {
        tokenizer: &tokenizer,
        headers: None,
        model_id: None,
        policies: None,
    };
    let loads = PlanLoads::reserve(&plan, None);
    assert_eq!((prefill.load(), prefill.prefill_tokens()), (1, 7));
    let engine = GrpcEngine::new();
    let dispatching = engine.dispatch(&plan, loads, &mut payload, dispatch);
    tokio::pin!(dispatching);
    let released = async {
        while prefill.load() > 0 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    };
    tokio::select! {
        _ = &mut dispatching => panic!("D's call never opens"),
        released = tokio::time::timeout(Duration::from_secs(5), released) => {
            released.expect("P's load ends at its Complete");
        }
    }
    assert_eq!((prefill.load(), prefill.prefill_tokens()), (0, 0));
    assert_eq!(decode.load(), 1);
}

#[tokio::test]
async fn an_atom_worker_reporting_dp_size_4_registers_four_ranks_each_sending_its_own() {
    let fake = Arc::new(FakeAtom {
        info: model_info("atom-dp", "", "{}"),
        dp_size: 4,
        ..Default::default()
    });
    let url = serve(Server::builder().add_service(AtomEngineServer::from_arc(fake.clone()))).await;
    let info = get_dp_info(&url, None, Some(10), DpSizeSource::AtomKvTransferInfo)
        .await
        .unwrap();
    assert_eq!((info.dp_size, info.model_id.as_str()), (4, "atom-dp"));

    // The router's own setting decides whether a worker is registered as its DP ranks.
    let ctx = context_with(RouterConfig {
        dp_aware: true,
        ..Default::default()
    });
    register(&ctx, json!({ "url": url })).await.unwrap();
    assert_eq!(ctx.worker_registry.get_all().len(), 4);
    let body: GenerateBody = serde_json::from_value(json!({ "input_ids": [7, 8, 9] })).unwrap();
    let tokenizer = MockTokenizer::new();
    let dispatch = DispatchContext {
        tokenizer: &tokenizer,
        headers: None,
        model_id: None,
        policies: None,
    };
    for rank in 0..4 {
        let worker = ctx.worker_registry.get_by_url(&format!("{url}@{rank}"));
        let worker = worker.unwrap_or_else(|| panic!("no worker {url}@{rank}"));
        assert_eq!(worker.metadata().runtime_type, RuntimeType::Atom);
        assert_eq!((worker.dp_rank(), worker.dp_size()), (Some(rank), Some(4)));

        // Through the gRPC engine, as the router sends a request to the worker it chose.
        let plan = PlacementPlan::Single {
            worker,
            policy_name: "random",
            prefill_tokens: 0,
        };
        let mut payload = build_generate_payload(format!("r{rank}"), &body, None, vec![7, 8, 9]);
        GrpcEngine::new()
            .dispatch(
                &plan,
                PlanLoads::reserve(&plan, None),
                &mut payload,
                dispatch,
            )
            .await
            .unwrap();
    }
    assert_eq!(
        *fake.ranks.lock().unwrap(),
        [Some(0), Some(1), Some(2), Some(3)]
    );
}

/// A router context that follows KV events (`--kv-events`).
fn kv_events_context() -> Arc<AppContext> {
    context_with(RouterConfig {
        kv_events: true,
        ..Default::default()
    })
}

/// An ATOM instance of `dp_size` ranks whose GetServerInfo carries `sources`.
async fn serve_atom_with_sources(name: &str, dp_size: usize, sources: &str) -> String {
    let fake = FakeAtom {
        info: model_info(name, "", "{}"),
        dp_size,
        kv_event_sources: sources.into(),
        ..Default::default()
    };
    serve(Server::builder().add_service(AtomEngineServer::new(fake))).await
}

/// The streams `ctx` follows: each one's worker, DP rank, endpoint and replay endpoint.
fn followed(ctx: &Arc<AppContext>) -> Vec<(String, u32, String, Option<String>)> {
    let monitor = ctx.kv_event_monitor.as_ref().unwrap();
    let stream = |s: crate::kv_events::SourceStatus| {
        let source = s.source;
        (s.worker, s.dp_rank, source.endpoint, source.replay_endpoint)
    };
    monitor.sources().into_iter().map(stream).collect()
}

#[tokio::test]
async fn an_atom_grpc_worker_s_kv_events_are_followed_where_its_server_info_names_them() {
    // With the Mooncake Store the rank offloads to, as ATOM reports one.
    let store = json!({
        "backend": "mooncake_store", "masters": ["127.0.0.1:26051"],
        "namespace": "atomkv1-5f0e3c9a2b7d41e6a8c3f1d2", "chunk_tokens": 256, "world": 2,
        "min_load_tokens": 8192, "chain_check": "368bbb8bdb74a66c980c2a9762fef7fa",
    });
    let sources = json!({"0": {
        "endpoint": "tcp://*:5557", "topic": "kv", "block_size": 16,
        "replay_endpoint": "tcp://0.0.0.0:5600", "offload": store,
    }});
    let url = serve_atom_with_sources("atom-kv", 1, &sources.to_string()).await;
    let ctx = kv_events_context();
    register(&ctx, json!({ "url": url })).await.unwrap();
    let readers = || async {
        let stores = ctx.kv_storage.as_ref().unwrap().status().await;
        let readers = stores.into_iter().flat_map(|store| store.source.readers);
        readers.collect::<Vec<_>>()
    };

    // Its one rank's stream, a wildcard host read as the worker's own.
    let stream = (
        url.clone(),
        0,
        "tcp://127.0.0.1:5557".to_string(),
        Some("tcp://127.0.0.1:5600".to_string()),
    );
    assert_eq!(followed(&ctx), [stream]);
    // And the store it reports is read for it.
    assert_eq!(readers().await, std::slice::from_ref(&url));

    remove(&ctx, &url).await;
    assert!(followed(&ctx).is_empty());
    assert!(readers().await.is_empty());
}

#[tokio::test]
async fn each_rank_of_a_dp_aware_atom_grpc_worker_follows_its_own_stream() {
    let sources = json!({
        "0": {"endpoint": "tcp://*:5557", "block_size": 16},
        "1": {"endpoint": "tcp://*:5558", "block_size": 16},
    });
    let url = serve_atom_with_sources("atom-kv-dp", 2, &sources.to_string()).await;
    // The router's own setting registers the worker as its DP ranks.
    let ctx = context_with(RouterConfig {
        kv_events: true,
        dp_aware: true,
        ..Default::default()
    });
    register(&ctx, json!({ "url": url })).await.unwrap();

    let stream = |rank: u32| {
        let endpoint = format!("tcp://127.0.0.1:{}", 5557 + rank);
        (format!("{url}@{rank}"), rank, endpoint, None)
    };
    assert_eq!(followed(&ctx), [stream(0), stream(1)]);
}

#[tokio::test]
async fn an_atom_grpc_worker_that_names_no_kv_event_source_registers_and_follows_none() {
    // KV events off at the engine, and a server that fills no sources in.
    for (name, sources) in [("atom-kv-off", "{}"), ("atom-kv-unset", "")] {
        let url = serve_atom_with_sources(name, 1, sources).await;
        let ctx = kv_events_context();
        register(&ctx, json!({ "url": url })).await.unwrap();
        assert!(ctx.worker_registry.get_by_url(&url).is_some(), "{name}");
        assert!(followed(&ctx).is_empty(), "{name}");
    }
}

#[tokio::test]
async fn an_atom_grpc_worker_whose_kv_event_sources_do_not_read_still_registers() {
    let url = serve_atom_with_sources("atom-kv-bad", 1, r#"{"rank0": {}}"#).await;
    let ctx = kv_events_context();
    register(&ctx, json!({ "url": url })).await.unwrap();
    let worker = ctx.worker_registry.get_by_url(&url).unwrap();
    assert!(followed(&ctx).is_empty());
    // Its sources were asked for, and the answer did not read.
    assert!(matches!(read_sources(&ctx, &worker).await, Some(Err(_))));
}

/// A source declared for an ATOM gRPC worker (`--kv-event-source`) stands for the report
/// in its GetServerInfo, as for an HTTP worker's: the rank is followed where declared, and
/// the store only the report names is not read.
#[tokio::test]
async fn a_declared_kv_event_source_stands_for_an_atom_grpc_worker_s_own_report() {
    let store = json!({
        "backend": "mooncake_store", "masters": ["127.0.0.1:26051"],
        "namespace": "atomkv1-5f0e3c9a2b7d41e6a8c3f1d2", "chunk_tokens": 256, "world": 2,
        "min_load_tokens": 8192, "chain_check": "368bbb8bdb74a66c980c2a9762fef7fa",
    });
    let reported = json!({"0": {"endpoint": "tcp://*:5557", "block_size": 16, "offload": store}});
    let url = serve_atom_with_sources("atom-kv-declared", 1, &reported.to_string()).await;
    let declared = json!({"worker": url, "endpoint": "tcp://*:6001", "block_size": 32});
    let ctx = context_with(RouterConfig {
        kv_events: true,
        kv_event_sources: vec![serde_json::from_value(declared).unwrap()],
        ..Default::default()
    });
    register(&ctx, json!({ "url": url })).await.unwrap();

    let stream = (url.clone(), 0, "tcp://127.0.0.1:6001".to_string(), None);
    assert_eq!(followed(&ctx), [stream]);
    let monitor = ctx.kv_event_monitor.as_ref().unwrap();
    let source = monitor.sources().remove(0).source;
    // An ATOM publisher's seq 0 is its startup clear, declared or reported.
    assert_eq!(
        (source.block_size, source.first_batch_holds_events),
        (32, false)
    );
    // The store is in the report alone.
    let stores = ctx.kv_storage.as_ref().unwrap().status().await;
    assert!(stores.is_empty(), "{stores:?}");
}

#[tokio::test]
async fn a_vllm_grpc_worker_registers_and_is_not_followed() {
    // vLLM's gRPC service reports no KV event sources to the router.
    let service = vllm::vllm_engine_server::VllmEngineServer::new(FakeVllm::default());
    let url = serve(Server::builder().add_service(service)).await;
    let ctx = kv_events_context();
    register(&ctx, json!({ "url": url })).await.unwrap();

    let worker = ctx.worker_registry.get_by_url(&url).unwrap();
    assert_eq!(worker.metadata().runtime_type, RuntimeType::Vllm);
    assert!(followed(&ctx).is_empty());
    // And its sources are not asked for. Asked as ATOM's are, the read fails and the step
    // retries it for seconds, after which the worker registers all the same.
    assert!(read_sources(&ctx, &worker).await.is_none());
}
