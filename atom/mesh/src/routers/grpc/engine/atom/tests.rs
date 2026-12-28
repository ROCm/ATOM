// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! ATOM workers against an in-process `AtomEngine`: the request a payload becomes,
//! the stream's `TokenChunk`s, an error's HTTP status, and cancel on drop.

use std::collections::VecDeque;
use std::sync::{Arc, LazyLock, Mutex};
use std::time::Duration;

use futures::StreamExt;
use http::StatusCode;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tonic::transport::{server::TcpIncoming, Server};
use tonic::{Request, Response, Status, Streaming};

use super::request::generate_request;
use super::AtomClient;
use crate::atom_engine::grpc::{
    atom_engine_server::{AtomEngine, AtomEngineServer},
    generate_response, AbortRequest, AbortResponse, Frames, GenerateComplete, GenerateError,
    GenerateRequest, GenerateResponse, GenerateStreamChunk, GetModelInfoRequest,
    GetModelInfoResponse, GetServerInfoRequest, GetServerInfoResponse, HealthCheckRequest,
    HealthCheckResponse, PrepareStructuredOutputRequest, PrepareStructuredOutputResponse, Sampling,
};
use crate::atom_engine::wire::pb::TokenIds;
use crate::core::placement::traits::PdPlanner;
use crate::core::placement::types::{PlacementError, RequestDescriptor};
use crate::core::placement::PlacementPlan;
use crate::core::worker::{ConnectionMode, RuntimeType, Worker};
use crate::core::{BasicWorkerBuilder, DPAwareWorkerBuilder};
use crate::observability::metrics::metrics_labels;
use crate::observability::route_trace;
use crate::protocols::generate::GenerateRequest as GenerateBody;
use crate::routers::grpc::engine::{
    worker_client_cache::GrpcClient, DispatchContext, GrpcEngine, PlanLoads,
};
use crate::routers::prepare::{build_generate_payload, generation_payload::GenerationPayload};
use crate::routers::test_mocks::{self, sticky_grpc_router as sticky_router};
use crate::routers::token_handle::engine_error::EngineError;
use crate::routers::token_handle::token_chunk::{FinishReason, SeqTiming, TokenChunk};
use crate::routers::RouterTrait;
use crate::tokenizer::{MockTokenizer, TokenizerRegistry};

type Reply = Result<GenerateResponse, Status>;

/// Each Generate call sends the next scripted replies, then ends its stream,
/// or with `hold` keeps it open and its sender in `held`.
#[derive(Default)]
struct FakeAtom {
    scripts: Mutex<VecDeque<Vec<GenerateResponse>>>,
    hold: bool,
    requests: Mutex<Vec<GenerateRequest>>,
    held: Mutex<Option<mpsc::Sender<Reply>>>,
    /// GetServerInfo's `kv_transfer_info_json`; `{"tp_size":1}` when unset.
    kv_transfer_info: Option<String>,
    /// GetServerInfo never answers.
    stall_server_info: bool,
    /// How many more GetServerInfo calls fail.
    failing_server_info: Mutex<usize>,
    chat_template: Option<String>,
}

impl FakeAtom {
    fn new(scripts: Vec<Vec<GenerateResponse>>) -> Arc<Self> {
        Arc::new(Self {
            scripts: Mutex::new(scripts.into()),
            ..Default::default()
        })
    }
}

#[tonic::async_trait]
impl AtomEngine for FakeAtom {
    type GenerateStream = ReceiverStream<Reply>;
    type SessionStream = ReceiverStream<Result<Frames, Status>>;

    async fn generate(
        &self,
        request: Request<GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        self.requests.lock().unwrap().push(request.into_inner());
        let replies = self.scripts.lock().unwrap().pop_front().unwrap_or_default();
        let (tx, rx) = mpsc::channel(replies.len() + 1);
        for reply in replies {
            tx.try_send(Ok(reply)).unwrap();
        }
        if self.hold {
            *self.held.lock().unwrap() = Some(tx);
        }
        Ok(Response::new(ReceiverStream::new(rx)))
    }

    async fn abort(&self, _: Request<AbortRequest>) -> Result<Response<AbortResponse>, Status> {
        Err(Status::unimplemented("abort"))
    }

    async fn get_model_info(
        &self,
        _: Request<GetModelInfoRequest>,
    ) -> Result<Response<GetModelInfoResponse>, Status> {
        Ok(Response::new(GetModelInfoResponse {
            model_path: "/models/m".into(),
            tokenizer_path: "/models/m-tokenizer".into(),
            served_model_name: "m".into(),
            max_context_length: 4096,
            eos_token_ids: vec![2, 7],
            usage_on_finish: true,
            chat_template: self.chat_template.clone(),
            ..Default::default()
        }))
    }

    async fn get_server_info(
        &self,
        _: Request<GetServerInfoRequest>,
    ) -> Result<Response<GetServerInfoResponse>, Status> {
        if self.stall_server_info {
            std::future::pending::<()>().await;
        }
        {
            let mut failing = self.failing_server_info.lock().unwrap();
            if *failing > 0 {
                *failing -= 1;
                return Err(Status::unavailable("not yet"));
            }
        }
        Ok(Response::new(GetServerInfoResponse {
            protocol_version: 1,
            kv_transfer_info_json: self
                .kv_transfer_info
                .clone()
                .unwrap_or_else(|| r#"{"tp_size":1}"#.into()),
            server_info_json: r#"{"dp_size":2}"#.into(),
            ..Default::default()
        }))
    }

    async fn health_check(
        &self,
        _: Request<HealthCheckRequest>,
    ) -> Result<Response<HealthCheckResponse>, Status> {
        Ok(Response::new(HealthCheckResponse {
            healthy: false,
            message: "engine core died".into(),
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

/// Serves `fake` on a free local port and returns its `grpc://` URL.
async fn serve(fake: Arc<FakeAtom>) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("grpc://{}", listener.local_addr().unwrap());
    let router = Server::builder().add_service(AtomEngineServer::from_arc(fake));
    tokio::spawn(router.serve_with_incoming(TcpIncoming::from(listener)));
    url
}

fn atom_worker(url: &str) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .connection_mode(ConnectionMode::Grpc { port: None })
            .runtime_type(RuntimeType::Atom)
            .build(),
    )
}

fn single(worker: Arc<dyn Worker>) -> PlacementPlan {
    PlacementPlan::Single {
        worker,
        policy_name: "random",
        prefill_tokens: 0,
    }
}

/// A /generate body for prompt [7, 8, 9]; `sampling` is its `sampling_params`.
fn generate_body(stream: bool, sampling: serde_json::Value) -> Arc<GenerateBody> {
    let body = serde_json::json!({
        "rid": "atom-req", "input_ids": [7, 8, 9], "stream": stream, "sampling_params": sampling,
    });
    Arc::new(serde_json::from_value(body).unwrap())
}

fn payload(stream: bool) -> GenerationPayload {
    let body = generate_body(stream, serde_json::json!({}));
    build_generate_payload("atom-req".to_string(), &body, None, vec![7, 8, 9])
}

/// The mock tokenizer, and no headers.
fn context() -> DispatchContext<'static> {
    static TOKENIZER: LazyLock<MockTokenizer> = LazyLock::new(MockTokenizer::new);
    DispatchContext {
        tokenizer: &*TOKENIZER,
        headers: None,
        model_id: None,
        policies: None,
    }
}

async fn collect(plan: &PlacementPlan, stream: bool) -> Vec<Result<TokenChunk, EngineError>> {
    let handle = GrpcEngine::new()
        .dispatch(
            plan,
            PlanLoads::reserve(plan, None),
            &mut payload(stream),
            context(),
        )
        .await;
    handle.unwrap().collect().await
}

fn chunk(token_ids: &[u32]) -> GenerateResponse {
    GenerateResponse {
        response: Some(generate_response::Response::Chunk(GenerateStreamChunk {
            token_ids: token_ids.to_vec(),
            ..Default::default()
        })),
    }
}

fn complete(output_ids: &[u32], finish_reason: &str) -> GenerateResponse {
    GenerateResponse {
        response: Some(generate_response::Response::Complete(GenerateComplete {
            output_ids: output_ids.to_vec(),
            finish_reason: finish_reason.to_string(),
            prompt_tokens: 3,
            completion_tokens: 3,
            cached_tokens: 2,
            kv_transfer_params_json: None,
            ttft_s: 0.25,
            tpot_s: 0.125,
            latency_s: 0.5,
            ..Default::default()
        })),
    }
}

fn error(message: &str, http_status: u32) -> GenerateResponse {
    GenerateResponse {
        response: Some(generate_response::Response::Error(GenerateError {
            message: message.to_string(),
            http_status,
        })),
    }
}

/// A /generate request through atomesh's gRPC pipeline to `worker`, with the
/// mock tokenizer registered for model "m".
async fn route_generate(worker: Arc<dyn Worker>, stream: bool) -> axum::response::Response {
    route_generate_with(worker, stream, None).await
}

async fn route_generate_with(
    worker: Arc<dyn Worker>,
    stream: bool,
    headers: Option<http::HeaderMap>,
) -> axum::response::Response {
    let planner = test_mocks::MockPdPlanner::repeat_single(worker, "random");
    route_planned_generate(planner, GrpcEngine::new(), stream, headers).await
}

async fn route_planned_generate(
    planner: test_mocks::MockPdPlanner,
    engine: GrpcEngine,
    stream: bool,
    headers: Option<http::HeaderMap>,
) -> axum::response::Response {
    let pipeline = test_mocks::pipeline_with(
        Arc::new(planner),
        Arc::new(engine),
        metrics_labels::BACKEND_REGULAR,
    );
    let context =
        test_mocks::app_context_with_tokenizer_registry(test_mocks::tokenizer_registry_with("m"));
    let sampling = serde_json::json!({
        "temperature": 0.7, "top_p": 0.9, "top_k": 20, "max_new_tokens": 16, "ignore_eos": true,
        "stop": ["Hello world", "<|im_end|>", "unseen"],
    });
    let body = generate_body(stream, sampling);
    pipeline
        .execute_generate(body, headers, Some("m".to_string()), context)
        .await
}

#[tokio::test]
async fn a_payload_becomes_the_generate_request_atom_receives() {
    let fake = FakeAtom::new(vec![vec![complete(&[4], "eos")]]);
    let url = serve(fake.clone()).await;

    let response = route_generate(atom_worker(&url), false).await;
    assert_eq!(response.status(), StatusCode::OK);

    let expected = GenerateRequest {
        request_id: "atom-req".to_string(),
        prompt_token_ids: vec![7, 8, 9],
        sampling: Some(Sampling {
            temperature: Some(0.7),
            top_k: Some(20),
            top_p: Some(0.9),
            max_tokens: Some(16),
            ignore_eos: true,
            n: Some(1),
        }),
        // The mock tokenizer's ids; "unseen" encodes to nothing and is dropped.
        stop_token_sequences: vec![TokenIds { ids: vec![1, 2] }, TokenIds { ids: vec![1002] }],
        kv_transfer_params_json: None,
        data_parallel_rank: None,
        stream: false,
        structured_output: None,
        ..Default::default()
    };
    assert_eq!(*fake.requests.lock().unwrap(), vec![expected]);
}

#[tokio::test]
async fn session_headers_reach_the_generate_request() {
    let fake = FakeAtom::new(vec![vec![complete(&[4], "eos")]]);
    let url = serve(fake.clone()).await;
    let mut headers = http::HeaderMap::new();
    headers.insert("x-session-id", "turns".parse().unwrap());
    headers.insert("x-dynamo-parent-session-id", "root".parse().unwrap());

    let response = route_generate_with(atom_worker(&url), false, Some(headers)).await;
    assert_eq!(response.status(), StatusCode::OK);
    let requests = fake.requests.lock().unwrap();
    assert_eq!(requests[0].dp_session_id.as_deref(), Some("turns"));
    assert_eq!(requests[0].dp_parent_session_id.as_deref(), Some("root"));
}

#[test]
fn a_dp_worker_sends_its_rank_and_an_absent_max_tokens_stays_absent() {
    let worker = DPAwareWorkerBuilder::new("grpc://atom:1", 3, 4)
        .connection_mode(ConnectionMode::Grpc { port: None })
        .runtime_type(RuntimeType::Atom)
        .build();
    let request = generate_request(&payload(true), &worker, context()).unwrap();
    assert_eq!(request.data_parallel_rank, Some(3));
    assert_eq!(request.sampling.unwrap().max_tokens, None);
    assert!(request.stream);
}

/// What the bridge refuses (`atom_worker::unserved`) fails before the call too.
#[tokio::test]
async fn what_atom_cannot_serve_fails_before_the_call() {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _recorder = metrics::set_default_local_recorder(&recorder);
    let fake = FakeAtom::new(vec![vec![complete(&[4], "eos")]]);
    let url = serve(fake.clone()).await;
    let mut request = payload(false);
    request.stop.stop_token_ids = Some(vec![42]);
    let plan = single(atom_worker(&url));
    let result = GrpcEngine::new()
        .dispatch(
            &plan,
            PlanLoads::reserve(&plan, None),
            &mut request,
            context(),
        )
        .await;
    assert!(matches!(result, Err(EngineError::RequestBuildFailed(_))));
    assert!(fake.requests.lock().unwrap().is_empty());
    // Not sent, so not counted as a dispatch.
    let rendered = handle.render();
    assert!(
        !rendered.contains("mesh_selected_dp_rank_total"),
        "{rendered}"
    );
}

#[tokio::test]
async fn a_stream_becomes_token_chunks_in_order() {
    let fake = FakeAtom::new(vec![
        vec![chunk(&[11, 12]), chunk(&[13]), complete(&[], "stop_13")],
        vec![complete(&[11, 12, 13], "max_tokens")],
        vec![chunk(&[11])],
    ]);
    let plan = single(atom_worker(&serve(fake).await));

    let streamed = collect(&plan, true).await;
    assert!(
        matches!(&streamed[..], [
            Ok(TokenChunk::Partial { token_ids: first, .. }),
            Ok(TokenChunk::Partial { token_ids: second, .. }),
            Ok(TokenChunk::Complete {
                finish_reason: FinishReason::Stop,
                matched_stop: None,
                ..
            }),
        ] if *first == [11, 12] && *second == [13]),
        "{streamed:?}"
    );

    let whole = collect(&plan, false).await;
    let [Ok(TokenChunk::Complete {
        token_ids,
        finish_reason: FinishReason::Length,
        matched_stop: None,
        usage,
        meta,
        ..
    })] = &whole[..]
    else {
        panic!("expected one Complete, got {whole:?}");
    };
    assert_eq!(*token_ids, [11, 12, 13]);
    let counts = (
        usage.prompt_tokens,
        usage.completion_tokens,
        usage.total_tokens,
    );
    assert_eq!((counts, meta.cached_tokens), ((3, 3, 6), 2));
    let timing = SeqTiming {
        ttft: 0.25,
        tpot: 0.125,
        latency: 0.5,
    };
    assert_eq!(meta.timing, Some(timing));

    // A stream that ends before its Complete fails rather than ending short.
    let cut = collect(&plan, true).await;
    assert!(
        matches!(
            &cut[..],
            [
                Ok(TokenChunk::Partial { .. }),
                Err(EngineError::DecodeIncomplete)
            ]
        ),
        "{cut:?}"
    );
}

#[tokio::test]
async fn a_reply_past_4_mib_reaches_the_router() {
    let ids = vec![1 << 22; 1 << 20]; // 4-byte varints: 4 MiB and more
    let fake = Arc::new(FakeAtom {
        scripts: Mutex::new(vec![vec![complete(&ids, "max_tokens")]].into()),
        chat_template: Some("x".repeat(5 << 20)),
        ..Default::default()
    });
    let url = serve(fake).await;

    let whole = collect(&single(atom_worker(&url)), false).await;
    assert!(
        matches!(&whole[..], [Ok(TokenChunk::Complete { token_ids, .. })] if *token_ids == ids),
        "the 4 MiB Complete failed its call"
    );
    let client = AtomClient::connect(&url).await.unwrap();
    let info = client.get_model_info().await.unwrap();
    assert_eq!(info.chat_template.map(|t| t.len()), Some(5 << 20));
}

/// Asserts each of `lines` is a sample of `rendered`, a Prometheus rendering.
fn assert_samples(rendered: &str, lines: &[String]) {
    for line in lines {
        assert!(
            rendered.contains(line.as_str()),
            "missing {line} in\n{rendered}"
        );
    }
}

#[tokio::test]
async fn a_dispatch_is_counted_and_the_cached_tokens_atom_reports_reconciled() {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _recorder = metrics::set_default_local_recorder(&recorder);
    // Two siblings complete for one prompt of 3 tokens, 2 of them cached.
    let script = vec![sibling(&[11], 0), sibling(&[12], 1)];
    let url = serve(FakeAtom::new(vec![script])).await;
    let worker = atom_worker(&url);
    let plan = single(worker.clone());

    // The attempt, as the pipeline runs it: its selection expected half the prompt.
    let (dispatched, _) = route_trace::estimated(async {
        route_trace::record_estimate(metrics_labels::WORKER_REGULAR, Some(&worker), Some(0.5));
        let loads = PlanLoads::reserve(&plan, None);
        let engine = GrpcEngine::new();
        engine
            .dispatch(&plan, loads, &mut payload(false), context())
            .await
    })
    .await;
    // The answer is read once the attempt is over.
    let chunks: Vec<_> = dispatched.unwrap().collect().await;
    assert_eq!(chunks.len(), 2, "{chunks:?}");

    let sample = |name: &str, labels: &str, value: u64| format!("{name}{{{labels}}} {value}");
    let rank = format!(r#"pool="regular",worker="{url}",dp_rank="none""#);
    let lines = [
        sample("mesh_selected_dp_rank_total", &rank, 1),
        // Once, though both siblings completed.
        sample(
            "mesh_route_cache_tokens_total",
            r#"pool="regular",kind="prompt""#,
            3,
        ),
        sample(
            "mesh_route_cache_tokens_total",
            r#"pool="regular",kind="cached""#,
            2,
        ),
        sample(
            "mesh_route_cache_estimate_tokens_total",
            r#"pool="regular",kind="estimated""#,
            2,
        ),
        sample(
            "mesh_route_cache_estimate_tokens_total",
            r#"pool="regular",kind="actual""#,
            2,
        ),
    ];
    assert_samples(&handle.render(), &lines);
}

/// Plans every request on one worker, expecting half its prompt cached there, as a
/// policy's selection records it.
struct EstimatingPlanner(Arc<dyn Worker>);

#[async_trait::async_trait]
impl PdPlanner for EstimatingPlanner {
    async fn plan(&self, _: &RequestDescriptor<'_>) -> Result<PlacementPlan, PlacementError> {
        let pool = metrics_labels::WORKER_REGULAR;
        route_trace::record_estimate(pool, Some(&self.0), Some(0.5));
        Ok(single(self.0.clone()))
    }
}

#[tokio::test]
async fn the_pipeline_keeps_a_selection_s_estimate_for_the_count_atom_reports() {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _recorder = metrics::set_default_local_recorder(&recorder);
    // The answer reports 2 of its 3 prompt tokens cached.
    let url = serve(FakeAtom::new(vec![vec![complete(&[11], "eos")]])).await;
    let planner = Arc::new(EstimatingPlanner(atom_worker(&url)));
    let engine = Arc::new(GrpcEngine::new());
    let pipeline = test_mocks::pipeline_with(planner, engine, metrics_labels::BACKEND_REGULAR);
    let context =
        test_mocks::app_context_with_tokenizer_registry(test_mocks::tokenizer_registry_with("m"));
    let body = generate_body(false, serde_json::json!({"max_new_tokens": 8}));
    let response = pipeline
        .execute_generate(body, None, Some("m".to_string()), context)
        .await;
    assert_eq!(response.status(), StatusCode::OK);

    let sample = |name: &str, labels: &str, value: u64| format!("{name}{{{labels}}} {value}");
    let lines = [
        sample(
            "mesh_route_cache_tokens_total",
            r#"pool="regular",kind="cached""#,
            2,
        ),
        sample(
            "mesh_route_cache_estimate_tokens_total",
            r#"pool="regular",kind="estimated""#,
            2,
        ),
        sample(
            "mesh_route_cache_estimate_tokens_total",
            r#"pool="regular",kind="actual""#,
            2,
        ),
    ];
    assert_samples(&handle.render(), &lines);
}

/// A token stream nobody reads for a moment: h2 charges each unread DATA frame smaller
/// than 256 bytes, which a token chunk is, against a budget of half the connection's
/// window, and past it ends the connection for every request on it (GOAWAY
/// too_many_data_frames). The client's window leaves room for them: with the 65,535
/// bytes of an adaptive window the read below ends in that GOAWAY.
#[tokio::test]
async fn token_chunks_left_unread_for_a_moment_do_not_end_the_connection() {
    const CHUNKS: u32 = 600;
    let fake = Arc::new(FakeAtom {
        hold: true,
        ..Default::default()
    });
    let plan = single(atom_worker(&serve(fake.clone()).await));
    // The engine's side: one-token chunks, each sent once the one before it has gone
    // out, so each is a frame of its own; then the complete.
    let sending = tokio::spawn(async move {
        let call = loop {
            let held = fake.held.lock().unwrap().take();
            match held {
                Some(call) => break call,
                None => tokio::task::yield_now().await,
            }
        };
        // Until the call is gone: a connection that ended closes its reply channel.
        for id in 0..CHUNKS {
            if call.send(Ok(chunk(&[id]))).await.is_err() {
                return;
            }
        }
        let _ = call.send(Ok(complete(&[], "eos"))).await;
    });
    let loads = PlanLoads::reserve(&plan, None);
    let (engine, mut request) = (GrpcEngine::new(), payload(true));
    let dispatched = engine.dispatch(&plan, loads, &mut request, context());
    let handle = dispatched.await.unwrap();
    // Nobody reads until every chunk is sent and has had time to arrive.
    sending.await.unwrap();
    tokio::time::sleep(Duration::from_millis(100)).await;

    let read: Vec<_> = handle.collect().await;
    let failed = read.iter().find_map(|item| item.as_ref().err());
    assert!(failed.is_none(), "{failed:?}");
    let ids: Vec<u32> = read
        .into_iter()
        .flat_map(|item| match item {
            Ok(TokenChunk::Partial { token_ids, .. }) => token_ids,
            _ => Vec::new(),
        })
        .collect();
    assert_eq!(ids, (0..CHUNKS).collect::<Vec<u32>>());
}

/// `complete`, answering sibling `index`.
fn sibling(output_ids: &[u32], index: u32) -> GenerateResponse {
    let mut response = complete(output_ids, "eos");
    if let Some(generate_response::Response::Complete(c)) = response.response.as_mut() {
        c.index = index;
    }
    response
}

#[tokio::test]
async fn an_unstreamed_call_yields_every_siblings_complete_in_order() {
    let fake = FakeAtom::new(vec![vec![sibling(&[10], 0), sibling(&[21], 1)]]);
    let plan = single(atom_worker(&serve(fake).await));
    let ids: Vec<_> = collect(&plan, false)
        .await
        .into_iter()
        .map(|item| match item {
            Ok(TokenChunk::Complete { token_ids, .. }) => token_ids,
            other => panic!("expected a Complete, got {other:?}"),
        })
        .collect();
    assert_eq!(ids, [vec![10], vec![21]]);
}

#[tokio::test]
async fn an_error_keeps_its_http_status() {
    let fake = FakeAtom::new(vec![
        vec![error("max_tokens must be at least 1", 400)],
        vec![error("engine overloaded", 503)],
        vec![chunk(&[11]), error("engine failed", 500)],
    ]);
    let url = serve(fake).await;

    assert_eq!(
        route_generate(atom_worker(&url), false).await.status(),
        StatusCode::BAD_REQUEST
    );
    // A streamed request's error arrives before its response begins.
    assert_eq!(
        route_generate(atom_worker(&url), true).await.status(),
        StatusCode::SERVICE_UNAVAILABLE
    );

    let failed = collect(&single(atom_worker(&url)), true).await;
    assert!(
        matches!(&failed[..], [
            Ok(TokenChunk::Partial { .. }),
            Err(EngineError::Http { status: StatusCode::INTERNAL_SERVER_ERROR, message }),
        ] if message == "engine failed"),
        "{failed:?}"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn a_streamed_ttft_includes_the_wait_for_the_first_token() {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let metrics = recorder.handle();
    let _guard = metrics::set_default_local_recorder(&recorder);
    let fake = answering_after_300_ms(vec![chunk(&[11]), complete(&[], "eos")]);
    let response = route_generate(atom_worker(&serve(fake).await), true).await;
    assert_ttft_at_least_300_ms(response, &metrics).await;
}

/// A held call that sends `replies` 300 ms after it opens.
fn answering_after_300_ms(replies: Vec<GenerateResponse>) -> Arc<FakeAtom> {
    let fake = Arc::new(FakeAtom {
        scripts: Mutex::new(vec![Vec::new()].into()),
        hold: true,
        ..Default::default()
    });
    let held = fake.clone();
    tokio::spawn(async move {
        let sender = loop {
            if let Some(sender) = held.held.lock().unwrap().take() {
                break sender;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        };
        tokio::time::sleep(Duration::from_millis(300)).await;
        for reply in replies {
            sender.send(Ok(reply)).await.unwrap();
        }
    });
    fake
}

async fn assert_ttft_at_least_300_ms(
    response: axum::response::Response,
    metrics: &metrics_exporter_prometheus::PrometheusHandle,
) {
    assert_eq!(response.status(), StatusCode::OK);
    axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let rendered = metrics.render();
    let ttft: f64 = rendered
        .lines()
        .find(|line| line.starts_with("mesh_router_ttft_seconds_sum{"))
        .and_then(|line| line.rsplit_once(' ')?.1.parse().ok())
        .unwrap_or_else(|| panic!("no TTFT recorded: {rendered}"));
    assert!(
        ttft >= 0.3,
        "TTFT {ttft} s misses the wait for the first token"
    );
}

async fn assert_e2e_latency_at_least_300_ms(response: axum::response::Response) {
    assert_eq!(response.status(), StatusCode::OK);
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
    let latency = body[0]["meta_info"]["e2e_latency"].as_f64().unwrap();
    assert!(
        latency >= 0.3,
        "e2e_latency {latency} s misses the generation"
    );
}

#[tokio::test]
async fn an_unstreamed_e2e_latency_includes_the_wait_for_the_complete() {
    let fake = answering_after_300_ms(vec![complete(&[4], "eos")]);
    let response = route_generate(atom_worker(&serve(fake).await), false).await;
    assert_e2e_latency_at_least_300_ms(response).await;
}

/// A pair placement: P answers at once, D 300 ms after its call opens.
async fn route_pair_generate(
    stream: bool,
    decode_replies: Vec<GenerateResponse>,
) -> axum::response::Response {
    let mut prefill_done = complete(&[], "eos");
    if let Some(generate_response::Response::Complete(c)) = prefill_done.response.as_mut() {
        c.kv_transfer_params_json = Some("{}".into());
    }
    let prefill = Arc::new(FakeAtom {
        scripts: Mutex::new(vec![vec![prefill_done]].into()),
        kv_transfer_info: Some(r#"{"tp_size":1,"kv_role":"kv_producer"}"#.into()),
        ..Default::default()
    });
    let decode = answering_after_300_ms(decode_replies);
    let planner = test_mocks::MockPdPlanner::repeat_pair(
        atom_worker(&serve(prefill).await),
        atom_worker(&serve(decode).await),
        "random",
        "random",
    );
    let pairs = super::pair::AtomPairs::new(
        Arc::new(crate::core::WorkerRegistry::new()),
        crate::config::types::AtomPdRankMappingPolicy::Idx2Idx,
    );
    let engine = GrpcEngine::with_atom_pairs(pairs);
    route_planned_generate(planner, engine, stream, None).await
}

#[tokio::test(flavor = "current_thread")]
async fn a_pairs_streamed_ttft_includes_the_wait_for_the_first_token() {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let metrics = recorder.handle();
    let _guard = metrics::set_default_local_recorder(&recorder);
    let response = route_pair_generate(true, vec![chunk(&[11]), complete(&[], "eos")]).await;
    assert_ttft_at_least_300_ms(response, &metrics).await;
}

#[tokio::test]
async fn a_pairs_unstreamed_e2e_latency_includes_the_wait_for_the_complete() {
    let response = route_pair_generate(false, vec![complete(&[4], "eos")]).await;
    assert_e2e_latency_at_least_300_ms(response).await;
}

/// Without `AtomPairs`, an ATOM pair is refused before either call: the dual dispatch
/// would send both legs one GenerateRequest.
#[tokio::test]
async fn an_atom_pair_is_refused_before_any_call() {
    let (prefill, decode) = (FakeAtom::new(Vec::new()), FakeAtom::new(Vec::new()));
    let plan = PlacementPlan::Pair {
        prefill: atom_worker(&serve(prefill.clone()).await),
        decode: atom_worker(&serve(decode.clone()).await),
        prefill_policy: "random",
        decode_policy: "random",
        prefill_tokens: 0,
        decode_tokens: None,
    };
    let result = GrpcEngine::new()
        .dispatch(
            &plan,
            PlanLoads::reserve(&plan, None),
            &mut payload(true),
            context(),
        )
        .await;
    assert!(matches!(result, Err(EngineError::RequestBuildFailed(_))));
    assert!(prefill.requests.lock().unwrap().is_empty());
    assert!(decode.requests.lock().unwrap().is_empty());
}

#[tokio::test]
async fn dropping_the_handle_cancels_the_call() {
    let fake = Arc::new(FakeAtom {
        scripts: Mutex::new(vec![vec![chunk(&[11])]].into()),
        hold: true,
        ..Default::default()
    });
    let plan = single(atom_worker(&serve(fake.clone()).await));
    let mut handle = GrpcEngine::new()
        .dispatch(
            &plan,
            PlanLoads::reserve(&plan, None),
            &mut payload(true),
            context(),
        )
        .await
        .unwrap();
    assert!(matches!(
        handle.next().await,
        Some(Ok(TokenChunk::Partial { .. }))
    ));
    let sender = fake.held.lock().unwrap().take().unwrap();
    assert!(!sender.is_closed());

    drop(handle);
    // The server drops the call's stream once the client cancels it; the bound only stops a hang.
    tokio::time::timeout(Duration::from_secs(60), sender.closed())
        .await
        .expect("the call was not cancelled");
}

#[tokio::test]
async fn the_client_connects_and_reads_health_and_model_and_server_info() {
    let url = serve(FakeAtom::new(Vec::new())).await;
    assert_eq!("ATOM".parse::<RuntimeType>(), Ok(RuntimeType::Atom));

    let client = GrpcClient::connect(&url, &RuntimeType::Atom.to_string())
        .await
        .unwrap();
    let health = client.health_check().await.unwrap();
    assert_eq!(
        (health.healthy, health.message.as_str()),
        (false, "engine core died")
    );

    // The response's non-empty fields, by their proto names, as for SGLang and vLLM.
    let labels = client.get_model_info().await.unwrap().to_labels();
    let expected = [
        ("model_path", "/models/m"),
        ("tokenizer_path", "/models/m-tokenizer"),
        ("served_model_name", "m"),
        ("max_context_length", "4096"),
        ("eos_token_ids", "[2,7]"),
        ("usage_on_finish", "true"),
        // No tool-call format: ATOM parses none, and neither does atomesh.
        ("tool_call_parser", "passthrough"),
    ];
    assert_eq!(
        labels,
        expected.map(|(k, v)| (k.to_string(), v.to_string())).into()
    );

    let GrpcClient::Atom(atom) = &client else {
        panic!("expected an ATOM client");
    };
    let info = atom.get_server_info().await.unwrap();
    assert_eq!(
        (info.protocol_version, info.server_info_json.as_str()),
        (1, r#"{"dp_size":2}"#)
    );
}

/// A regular ATOM worker of model "m" at `url`.
fn regular_worker(url: &str) -> Arc<dyn Worker> {
    let worker = BasicWorkerBuilder::new(url)
        .connection_mode(ConnectionMode::Grpc { port: None })
        .runtime_type(RuntimeType::Atom)
        .model_id("m")
        .build();
    Arc::new(worker)
}

/// A local address that takes no connection while the returned socket lives: bound,
/// not listening. (An address freed for the purpose could be taken by another test.)
fn refusing() -> (tokio::net::TcpSocket, String) {
    let socket = tokio::net::TcpSocket::new_v4().unwrap();
    socket.bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let url = format!("grpc://{}", socket.local_addr().unwrap());
    (socket, url)
}

/// A /generate request of `session` through `router`, to its response.
async fn generate_in_session(router: &dyn RouterTrait, session: &str) -> axum::response::Response {
    let mut headers = http::HeaderMap::new();
    headers.insert("x-session-id", session.parse().unwrap());
    let body = generate_body(false, serde_json::json!({"max_new_tokens": 8}));
    let request = router.route_generate(Some(&headers), &body, Some("m"));
    let answered = tokio::time::timeout(Duration::from_secs(60), request).await;
    answered.expect("the request hung")
}

/// The Generate calls each of `fakes` has received.
fn calls_received<const N: usize>(fakes: [&FakeAtom; N]) -> [usize; N] {
    fakes.map(|fake| fake.requests.lock().unwrap().len())
}

#[tokio::test]
async fn a_session_leaves_the_worker_that_fails_its_request_before_answering() {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _recorder = metrics::set_default_local_recorder(&recorder);
    // The first worker's answer is its engine's 500; the second serves.
    let failing = FakeAtom::new(vec![vec![error("engine core died", 500)]]);
    let serving = FakeAtom::new(vec![vec![complete(&[4], "eos")]]);
    let workers = [
        regular_worker(&serve(failing.clone()).await),
        regular_worker(&serve(serving.clone()).await),
    ];
    // A new session goes to the worker with the least load: the failing one.
    workers[1].increment_load();
    let router = sticky_router(&workers).await;

    // The retry is placed again, away from the worker that failed the session.
    let response = generate_in_session(&router, "s").await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(calls_received([&failing, &serving]), [1, 1]);
    // The policy heard of both sends: the session's request ran on another worker.
    let moved = r#"mesh_session_worker_change_total{pool="regular",reason="rebind"} 1"#;
    let rendered = handle.render();
    assert!(rendered.contains(moved), "{rendered}");
}

#[tokio::test]
async fn a_session_leaves_a_worker_that_cannot_be_reached() {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _recorder = metrics::set_default_local_recorder(&recorder);
    // The first worker's address takes no connection.
    let (_bound, closed) = refusing();
    let serving = FakeAtom::new(vec![vec![complete(&[4], "eos")]]);
    let workers = [
        regular_worker(&closed),
        regular_worker(&serve(serving.clone()).await),
    ];
    workers[1].increment_load();
    let router = sticky_router(&workers).await;

    let response = generate_in_session(&router, "s").await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(calls_received([&serving]), [1]);
    // The session was placed twice: on the worker that takes no connection, then again.
    let rendered = handle.render();
    for branch in ["new", "rebind"] {
        let placed = format!(
            r#"mesh_route_branch_total{{pool="regular",policy="dp_sticky",branch="{branch}"}} 1"#
        );
        assert!(rendered.contains(&placed), "{branch}: {rendered}");
    }
}

#[tokio::test]
async fn a_request_s_own_error_keeps_its_session_on_the_worker() {
    // The worker refuses the session's first request as the request's own, a 400.
    let refusing = FakeAtom::new(vec![
        vec![error("bad sampling", 400)],
        vec![complete(&[4], "eos")],
    ]);
    let other = FakeAtom::new(vec![vec![complete(&[5], "eos")]]);
    let workers = [
        regular_worker(&serve(refusing.clone()).await),
        regular_worker(&serve(other.clone()).await),
    ];
    workers[1].increment_load();
    let router = sticky_router(&workers).await;

    let refused = generate_in_session(&router, "s").await;
    assert_eq!(refused.status(), StatusCode::BAD_REQUEST);
    // Not the worker's failure: the session's next request is still its.
    let served = generate_in_session(&router, "s").await;
    assert_eq!(served.status(), StatusCode::OK);
    assert_eq!(calls_received([&refusing, &other]), [2, 0]);
}

/// ATOM pairs through the gRPC P/D router against in-process P and D instances,
/// run as ATOM's HTTP P/D router runs them.
mod pairs {
    use axum::body::to_bytes;
    use axum::response::Response as HttpResponse;
    use serde_json::{json, Value};
    use tokio::task::JoinHandle;
    use tokio::time::timeout;

    use super::*;
    use crate::config::types::{AtomPdRankMappingPolicy, RetryConfig, RouterConfig};
    use crate::core::{HealthConfig, WorkerRegistry, WorkerType};
    use crate::policies::{
        LoadBalancingPolicy, RoundRobinPolicy, RouteDecision, SelectWorkerInfo,
        SessionAffinityPolicy,
    };
    use crate::routers::grpc::engine::atom::pair::AtomPairs;
    use crate::routers::grpc::pd_router::GrpcPDRouter;

    const PREFILL: WorkerType = WorkerType::Prefill {
        bootstrap_port: None,
    };
    /// Bounds the waits that only stop a hang.
    const HANG: Duration = Duration::from_secs(60);

    fn template() -> Value {
        json!({"remote_host": "10.0.0.1", "remote_handshake_port": 6301, "block_size": 16})
    }

    /// A P instance's `kv_transfer_info`: `tp_size`, and `template` for chunked transfer.
    fn prefill_info(tp_size: u32, template: Option<Value>) -> Option<Value> {
        let mut info = json!({"tp_size": tp_size, "kv_role": "kv_producer"});
        if let Some(template) = template {
            info["chunked_transfer"] = template;
        }
        Some(info)
    }

    /// A served instance replying with `scripts`, each call held open when `hold`.
    async fn instance(
        scripts: Vec<Vec<GenerateResponse>>,
        hold: bool,
        info: Option<Value>,
    ) -> (Arc<FakeAtom>, String) {
        let fake = Arc::new(FakeAtom {
            scripts: Mutex::new(scripts.into()),
            hold,
            kv_transfer_info: info.map(|info| info.to_string()),
            ..Default::default()
        });
        let url = serve(fake.clone()).await;
        (fake, url)
    }

    fn worker(url: &str, kind: WorkerType) -> Arc<dyn Worker> {
        let worker = BasicWorkerBuilder::new(url)
            .worker_type(kind)
            .connection_mode(ConnectionMode::Grpc { port: None })
            .runtime_type(RuntimeType::Atom)
            .model_id("m")
            .build();
        Arc::new(worker)
    }

    /// Two url@rank workers of model "m"'s instance at `url`, sharing one client to it.
    async fn ranks(url: &str, kind: WorkerType) -> Vec<Arc<dyn Worker>> {
        let client = GrpcClient::connect(url, "atom").await.unwrap();
        (0..2)
            .map(|rank| {
                let worker = DPAwareWorkerBuilder::new(url, rank, 2)
                    .worker_type(kind.clone())
                    .connection_mode(ConnectionMode::Grpc { port: None })
                    .runtime_type(RuntimeType::Atom)
                    .model_id("m")
                    .grpc_client(client.clone())
                    .build();
                Arc::new(worker) as Arc<dyn Worker>
            })
            .collect()
    }

    /// The gRPC P/D router over `workers`, picking P round robin.
    async fn router(workers: &[Arc<dyn Worker>]) -> GrpcPDRouter {
        router_placing_prefill_by(Arc::new(RoundRobinPolicy::new()), workers).await
    }

    /// Picks the first candidate, expecting half the prompt cached there.
    #[derive(Debug)]
    struct EstimatingPolicy;

    #[async_trait::async_trait]
    impl LoadBalancingPolicy for EstimatingPolicy {
        async fn select_with_decision(
            &self,
            _: &[Arc<dyn Worker>],
            _: &SelectWorkerInfo<'_>,
        ) -> (Option<usize>, RouteDecision) {
            let decision = RouteDecision {
                estimated_hit_ratio: Some(0.5),
                ..RouteDecision::branch("affinity")
            };
            (Some(0), decision)
        }

        fn name(&self) -> &'static str {
            "estimating-test"
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    async fn router_placing_prefill_by(
        prefill_policy: Arc<dyn LoadBalancingPolicy>,
        workers: &[Arc<dyn Worker>],
    ) -> GrpcPDRouter {
        let context = context_over(workers, AtomPdRankMappingPolicy::None).await;
        context.policy_registry.set_prefill_policy(prefill_policy);
        GrpcPDRouter::new(&context).await.unwrap()
    }

    /// The gRPC P/D router over `workers` under `mapping`, `dp_sticky` placing P and D.
    async fn sticky_pd_router(
        workers: &[Arc<dyn Worker>],
        mapping: AtomPdRankMappingPolicy,
    ) -> GrpcPDRouter {
        let context = context_over(workers, mapping).await;
        let policies = &context.policy_registry;
        policies.set_prefill_policy(Arc::new(SessionAffinityPolicy::dp_sticky()));
        policies.set_decode_policy(Arc::new(SessionAffinityPolicy::dp_sticky()));
        GrpcPDRouter::new(&context).await.unwrap()
    }

    /// An app context with `workers` registered and the mock tokenizer loaded for "m".
    async fn context_over(
        workers: &[Arc<dyn Worker>],
        mapping: AtomPdRankMappingPolicy,
    ) -> Arc<crate::app_context::AppContext> {
        let config = RouterConfig {
            atom_pd_rank_mapping_policy: mapping,
            ..Default::default()
        };
        let context = test_mocks::app_context::app_context_with_router_config(config);
        let id = TokenizerRegistry::generate_id();
        let tokenizer = || async { Ok(test_mocks::tokenizer()) };
        let loaded = context.tokenizer_registry.load(&id, "m", "mock", tokenizer);
        loaded.await.unwrap();
        for worker in workers {
            context.worker_registry.register(worker.clone());
        }
        context
    }

    /// A /generate request for prompt [7, 8, 9] with `max_new_tokens` 8, under way.
    fn start(router: GrpcPDRouter, stream: bool) -> JoinHandle<HttpResponse> {
        tokio::spawn(async move {
            let body = generate_body(stream, json!({"max_new_tokens": 8}));
            router.route_generate(None, &body, Some("m")).await
        })
    }

    async fn finish(request: JoinHandle<HttpResponse>) -> HttpResponse {
        timeout(HANG, request)
            .await
            .expect("the request hung")
            .unwrap()
    }

    /// Waits for `fake`'s `n`th call, and takes a held call's sender.
    async fn calls(fake: &FakeAtom, n: usize) -> Option<mpsc::Sender<Reply>> {
        let arrived = async {
            while fake.requests.lock().unwrap().len() < n
                || (fake.hold && fake.held.lock().unwrap().is_none())
            {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
            fake.held.lock().unwrap().take()
        };
        timeout(HANG, arrived).await.expect("the call never came")
    }

    /// P's Complete, with `kv` as its kv_transfer_params.
    fn prefill_done(kv: Value) -> GenerateResponse {
        let complete = GenerateComplete {
            output_ids: vec![5],
            finish_reason: "max_tokens".into(),
            kv_transfer_params_json: Some(kv.to_string()),
            ..Default::default()
        };
        GenerateResponse {
            response: Some(generate_response::Response::Complete(complete)),
        }
    }

    fn first(fake: &FakeAtom) -> GenerateRequest {
        fake.requests.lock().unwrap()[0].clone()
    }

    fn kv(request: &GenerateRequest) -> Value {
        serde_json::from_str(request.kv_transfer_params_json.as_deref().unwrap()).unwrap()
    }

    fn stream_and_max_tokens(request: &GenerateRequest) -> (bool, Option<i64>) {
        (
            request.stream,
            request.sampling.as_ref().unwrap().max_tokens,
        )
    }

    async fn output_ids(response: HttpResponse) -> Value {
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        serde_json::from_slice::<Value>(&body).unwrap()[0]["output_ids"].clone()
    }

    /// Places on its first worker, follows every request it places, and records what
    /// it is told of each.
    #[derive(Debug, Default)]
    struct Following {
        placed: std::sync::atomic::AtomicU64,
        told: Arc<Told>,
        /// The reuse it expects of every request, if any.
        cached: Option<u32>,
    }

    /// What it is told of each request, and the key of each request sent.
    #[derive(Debug, Default)]
    struct Told(Mutex<Vec<(&'static str, u64)>>, Mutex<Vec<(u64, u64)>>);

    impl crate::policies::RouteTracker for Told {
        fn prefill_complete(&self, request: u64) {
            self.0.lock().unwrap().push(("prefilled", request));
        }
        fn released(&self, request: u64) {
            self.0.lock().unwrap().push(("released", request));
        }
        fn sent(&self, request: u64, key: u64) {
            self.1.lock().unwrap().push((request, key));
        }
    }

    #[async_trait::async_trait]
    impl LoadBalancingPolicy for Following {
        async fn select_with_decision(
            &self,
            _: &[Arc<dyn Worker>],
            _: &SelectWorkerInfo<'_>,
        ) -> (Option<usize>, RouteDecision) {
            (Some(0), RouteDecision::branch("followed"))
        }
        async fn select_tracked(
            &self,
            workers: &[Arc<dyn Worker>],
            info: &SelectWorkerInfo<'_>,
        ) -> (
            Option<usize>,
            RouteDecision,
            Option<crate::policies::RouteLease>,
        ) {
            let (selected, decision) = self.select_with_decision(workers, info).await;
            let request = self
                .placed
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let mut lease = crate::policies::RouteLease::new(self.told.clone(), request);
            if let Some(cached) = self.cached {
                lease = lease.with_cached_tokens(cached);
            }
            (selected, decision, Some(lease))
        }
        fn name(&self) -> &'static str {
            "following-test"
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    /// The gRPC P/D router over a P and a D, with a prefill policy that follows its
    /// requests: what that policy is told.
    async fn followed_router(
        p: &Arc<dyn Worker>,
        d: &Arc<dyn Worker>,
    ) -> (GrpcPDRouter, Arc<Told>) {
        followed_router_expecting(p, d, None).await
    }

    /// [`followed_router`], its prefill policy expecting `cached` tokens reused.
    async fn followed_router_expecting(
        p: &Arc<dyn Worker>,
        d: &Arc<dyn Worker>,
        cached: Option<u32>,
    ) -> (GrpcPDRouter, Arc<Told>) {
        let config = RouterConfig::default();
        let context = test_mocks::app_context::app_context_with_router_config(config);
        let id = TokenizerRegistry::generate_id();
        let tokenizer = || async { Ok(test_mocks::tokenizer()) };
        let loaded = context.tokenizer_registry.load(&id, "m", "mock", tokenizer);
        loaded.await.unwrap();
        for worker in [p, d] {
            context.worker_registry.register(worker.clone());
        }
        let following = Arc::new(Following {
            cached,
            ..Default::default()
        });
        let told = following.told.clone();
        context.policy_registry.set_prefill_policy(following);
        (GrpcPDRouter::new(&context).await.unwrap(), told)
    }

    /// What `worker` holds: requests, and prefill tokens charged.
    fn held(worker: &Arc<dyn Worker>) -> (usize, usize) {
        (worker.load(), worker.prefill_tokens())
    }

    #[tokio::test]
    async fn a_pair_is_followed_for_the_policy_that_placed_its_prefill() {
        let (p, p_url) = instance(vec![vec![]], true, prefill_info(2, None)).await;
        let (_, d_url) = instance(vec![vec![complete(&[21], "eos")]], false, None).await;
        let (pw, dw) = (worker(&p_url, PREFILL), worker(&d_url, WorkerType::Decode));
        let (router, told) = followed_router(&pw, &dw).await;
        let request = start(router, false);

        // While P prefills the prompt [7, 8, 9]: P is charged it, and D holds the
        // request.
        let prefill_call = calls(&p, 1).await.unwrap();
        assert_eq!((held(&pw), held(&dw)), ((1, 3), (1, 0)));
        assert!(told.0.lock().unwrap().is_empty());
        prefill_call
            .send(Ok(prefill_done(json!({}))))
            .await
            .unwrap();
        drop(prefill_call);
        let response = finish(request).await;
        assert_eq!(response.status(), StatusCode::OK);
        to_bytes(response.into_body(), usize::MAX).await.unwrap();
        // The prefill policy heard of the prefill, then that the request left P.
        assert_eq!(*told.0.lock().unwrap(), [("prefilled", 0), ("released", 0)]);
        assert_eq!((held(&pw), held(&dw)), ((0, 0), (0, 0)));
    }

    #[tokio::test]
    async fn a_prefill_carries_the_reuse_expected_of_it_and_its_policy_hears_its_id() {
        let p_script = vec![vec![prefill_done(json!({}))]];
        let (p, p_url) = instance(p_script, false, prefill_info(2, None)).await;
        let (d, d_url) = instance(vec![vec![complete(&[21], "eos")]], false, None).await;
        let (pw, dw) = (worker(&p_url, PREFILL), worker(&d_url, WorkerType::Decode));
        let (router, told) = followed_router_expecting(&pw, &dw, Some(96)).await;
        let response = finish(start(router, false)).await;
        assert_eq!(response.status(), StatusCode::OK);
        to_bytes(response.into_body(), usize::MAX).await.unwrap();

        // P reads the expected reuse beside its own params; D is sent none.
        let (prefill, decode) = (first(&p), first(&d));
        let prefill_params = json!({
            "do_remote_decode": true, "do_remote_prefill": false, "est_cached_tokens": 96,
        });
        assert_eq!(kv(&prefill), prefill_params);
        assert_eq!(kv(&decode).get("est_cached_tokens"), None);
        // The policy hears the id P's rank will report the request by.
        let key = crate::kv_events::model::request_key(&prefill.request_id);
        assert_eq!(*told.1.lock().unwrap(), [(0, key)]);
        assert_eq!(*told.0.lock().unwrap(), [("prefilled", 0), ("released", 0)]);
    }

    #[tokio::test]
    async fn a_pair_whose_prefill_fails_is_released_unprefilled() {
        // Every call ends before P's Complete, on every retry.
        let (_, p_url) = instance(Vec::new(), false, prefill_info(2, None)).await;
        let (_, d_url) = instance(Vec::new(), false, None).await;
        let (pw, dw) = (worker(&p_url, PREFILL), worker(&d_url, WorkerType::Decode));
        let (router, told) = followed_router(&pw, &dw).await;
        let response = finish(start(router, false)).await;
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        let retries = RetryConfig::default().max_retries as u64;
        let released: Vec<_> = (0..retries).map(|request| ("released", request)).collect();
        assert_eq!(*told.0.lock().unwrap(), released);
        assert_eq!((held(&pw), held(&dw)), ((0, 0), (0, 0)));
    }

    #[tokio::test]
    async fn relay_sends_decode_once_prefill_completes_with_its_params_enriched() {
        let params = json!({"remote_host": "10.0.0.1", "remote_block_ids": [3, 4]});
        let p_script = vec![vec![prefill_done(params)]];
        let (p, p_url) = instance(p_script, false, prefill_info(2, None)).await;
        let (d, d_url) = instance(vec![vec![]], true, None).await;
        let (pw, dw) = (worker(&p_url, PREFILL), worker(&d_url, WorkerType::Decode));
        let request = start(router(&[pw.clone(), dw.clone()]).await, true);

        let decode_call = calls(&d, 1).await.unwrap();
        // P's load ended at its Complete, before D was sent.
        assert_eq!((pw.load(), dw.load()), (0, 1));
        for reply in [chunk(&[21]), complete(&[], "stop_21")] {
            decode_call.send(Ok(reply)).await.unwrap();
        }
        drop(decode_call);
        let response = finish(request).await;
        assert_eq!(response.status(), StatusCode::OK);
        to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert_eq!((pw.load(), dw.load()), (0, 0));

        let (prefill, decode) = (first(&p), first(&d));
        assert_eq!(stream_and_max_tokens(&prefill), (false, Some(1)));
        let prefill_params = json!({"do_remote_decode": true, "do_remote_prefill": false});
        assert_eq!(kv(&prefill), prefill_params);
        assert_eq!(stream_and_max_tokens(&decode), (true, Some(8)));
        // D has the prompt in its request, so P's enriched params carry no prompt ids.
        assert_eq!(decode.prompt_token_ids, [7, 8, 9]);
        let enriched = json!({
            "remote_host": "10.0.0.1", "remote_block_ids": [3, 4],
            "remote_dp_size": 1, "remote_tp_size": 2,
        });
        assert_eq!(kv(&decode), enriched);
    }

    /// A P instance's info that offers a v1 early handoff, and a D instance's that
    /// accepts a chunked receive (or does not).
    fn early_prefill_info() -> Option<Value> {
        let mut info = prefill_info(2, None).unwrap();
        info["early_handoff"] = json!({"version": 1});
        Some(info)
    }

    fn decode_info(accepts: bool) -> Option<Value> {
        Some(json!({
            "kv_role": "kv_consumer",
            "chunked_receive": {"version": 1, "accepts": accepts, "tp_size": 2},
        }))
    }

    /// P's early answer: a chunk carrying its handoff, no ids.
    fn handoff(kv: Value) -> GenerateResponse {
        GenerateResponse {
            response: Some(generate_response::Response::Chunk(GenerateStreamChunk {
                kv_transfer_params_json: Some(kv.to_string()),
                ..Default::default()
            })),
        }
    }

    #[tokio::test]
    async fn early_handoff_sends_decode_at_the_handoff_and_holds_prefill_until_its_end() {
        let (p, p_url) = instance(vec![vec![]], true, early_prefill_info()).await;
        let (d, d_url) = instance(vec![vec![]], true, decode_info(true)).await;
        let (pw, dw) = (worker(&p_url, PREFILL), worker(&d_url, WorkerType::Decode));
        let request = start(router(&[pw.clone(), dw.clone()]).await, true);

        let prefill_call = calls(&p, 1).await.unwrap();
        let asked = kv(&first(&p));
        assert_eq!(asked["early_handoff"], json!(true));
        let answer = json!({
            "remote_host": "10.0.0.1", "chunked_transfer": true,
            "transfer_id": "early-1", "dp_rank": 3,
        });
        prefill_call.send(Ok(handoff(answer))).await.unwrap();

        // D is sent at the handoff, while P still prefills and stays loaded.
        let decode_call = calls(&d, 1).await.unwrap();
        assert_eq!((pw.load(), dw.load()), (1, 1));
        let relayed = kv(&first(&d));
        assert_eq!(relayed["transfer_id"], json!("early-1"));
        assert_eq!(relayed["remote_dp_rank"], json!(3));
        assert_eq!(relayed["remote_tp_size"], json!(2));

        // P's end releases P alone.
        prefill_call
            .send(Ok(prefill_done(json!({}))))
            .await
            .unwrap();
        drop(prefill_call);
        let released = async {
            while pw.load() != 0 {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        };
        timeout(HANG, released).await.expect("P stayed loaded");
        assert_eq!(dw.load(), 1);
        for reply in [chunk(&[21]), complete(&[], "stop_21")] {
            decode_call.send(Ok(reply)).await.unwrap();
        }
        drop(decode_call);
        let response = finish(request).await;
        assert_eq!(response.status(), StatusCode::OK);
        to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert_eq!((pw.load(), dw.load()), (0, 0));
    }

    #[tokio::test]
    async fn a_prefill_that_fails_after_its_handoff_ends_the_pair_and_hangs_up_on_decode() {
        let (p, p_url) = instance(vec![vec![]], true, early_prefill_info()).await;
        let (d, d_url) = instance(vec![vec![]], true, decode_info(true)).await;
        let (pw, dw) = (worker(&p_url, PREFILL), worker(&d_url, WorkerType::Decode));
        let request = start(router(&[pw.clone(), dw.clone()]).await, false);

        let prefill_call = calls(&p, 1).await.unwrap();
        let answer = json!({"chunked_transfer": true, "transfer_id": "early-1", "dp_rank": 0});
        prefill_call.send(Ok(handoff(answer))).await.unwrap();
        let decode_call = calls(&d, 1).await.unwrap();
        // A status no retry follows, which would plan the pair again.
        prefill_call.send(Ok(error("refused", 400))).await.unwrap();
        drop(prefill_call);

        let response = finish(request).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let cancelled = timeout(HANG, decode_call.closed()).await;
        cancelled.expect("D's call was not cancelled");
        assert_eq!((pw.load(), dw.load()), (0, 0));
    }

    #[tokio::test]
    async fn a_decode_that_fails_after_the_handoff_ends_the_pair_and_hangs_up_on_prefill() {
        let (p, p_url) = instance(vec![vec![]], true, early_prefill_info()).await;
        // A status no retry follows, which would plan the pair again.
        let d_script = vec![vec![error("no room", 400)]];
        let (_d, d_url) = instance(d_script, false, decode_info(true)).await;
        let (pw, dw) = (worker(&p_url, PREFILL), worker(&d_url, WorkerType::Decode));
        let request = start(router(&[pw.clone(), dw.clone()]).await, false);

        let prefill_call = calls(&p, 1).await.unwrap();
        let answer = json!({"chunked_transfer": true, "transfer_id": "early-1", "dp_rank": 0});
        prefill_call.send(Ok(handoff(answer))).await.unwrap();

        let response = finish(request).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        // P still prefilled: its call is dropped, which aborts it, and its load ends.
        let cancelled = timeout(HANG, prefill_call.closed()).await;
        cancelled.expect("P's call was not cancelled");
        let released = async {
            while (pw.load(), dw.load()) != (0, 0) {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        };
        timeout(HANG, released)
            .await
            .expect("a worker stayed loaded");
    }

    #[tokio::test]
    async fn a_client_that_leaves_after_the_handoff_hangs_up_on_prefill_and_decode() {
        let (p, p_url) = instance(vec![vec![]], true, early_prefill_info()).await;
        let (d, d_url) = instance(vec![vec![]], true, decode_info(true)).await;
        let (pw, dw) = (worker(&p_url, PREFILL), worker(&d_url, WorkerType::Decode));
        let request = start(router(&[pw.clone(), dw.clone()]).await, true);

        let prefill_call = calls(&p, 1).await.unwrap();
        let answer = json!({"chunked_transfer": true, "transfer_id": "early-1", "dp_rank": 0});
        prefill_call.send(Ok(handoff(answer))).await.unwrap();
        let decode_call = calls(&d, 1).await.unwrap();
        decode_call.send(Ok(chunk(&[21]))).await.unwrap();
        // The client reads the answer's start and leaves while P still prefills.
        let response = finish(request).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!((pw.load(), dw.load()), (1, 1));
        drop(response);

        for (call, name) in [(&prefill_call, "P"), (&decode_call, "D")] {
            let cancelled = timeout(HANG, call.closed()).await;
            assert!(cancelled.is_ok(), "{name}'s call was not cancelled");
        }
        let released = async {
            while (pw.load(), dw.load()) != (0, 0) {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        };
        timeout(HANG, released)
            .await
            .expect("a worker stayed loaded");
    }

    #[tokio::test]
    async fn a_decode_whose_info_could_not_be_read_is_read_again_by_the_next_pair() {
        // P's first call is a relay's; its second answers an early handoff, then ends.
        let answer = json!({"chunked_transfer": true, "transfer_id": "early-1", "dp_rank": 0});
        let p_script = vec![
            vec![prefill_done(json!({"remote_host": "10.0.0.1"}))],
            vec![handoff(answer), prefill_done(json!({}))],
        ];
        let (p, p_url) = instance(p_script, false, early_prefill_info()).await;
        let d_script = vec![vec![complete(&[21], "eos")], vec![complete(&[22], "eos")]];
        let (d, d_url) = instance(d_script, false, decode_info(true)).await;
        let (pw, dw) = (worker(&p_url, PREFILL), worker(&d_url, WorkerType::Decode));
        let router = Arc::new(router(&[pw, dw]).await);
        *d.failing_server_info.lock().unwrap() = 1;
        let generate = |router: Arc<GrpcPDRouter>| {
            tokio::spawn(async move {
                let body = generate_body(false, json!({"max_new_tokens": 8}));
                router.route_generate(None, &body, Some("m")).await
            })
        };

        // D could not be read: this pair keeps the relay, and completes.
        let response = finish(generate(router.clone())).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(*d.failing_server_info.lock().unwrap(), 0);
        assert_eq!(kv(&first(&p)).get("early_handoff"), None);
        // The next pair reads D again: its prefill is asked for an early handoff, and
        // D is sent the handoff it answers.
        let response = finish(generate(router)).await;
        assert_eq!(response.status(), StatusCode::OK);
        let asked = p.requests.lock().unwrap()[1].clone();
        assert_eq!(kv(&asked)["early_handoff"], json!(true));
        let relayed = d.requests.lock().unwrap()[1].clone();
        assert_eq!(kv(&relayed)["transfer_id"], json!("early-1"));
    }

    #[tokio::test]
    async fn a_decode_that_accepts_no_chunked_receive_keeps_the_relay() {
        let params = json!({"remote_host": "10.0.0.1"});
        let p_script = vec![vec![prefill_done(params)]];
        let (p, p_url) = instance(p_script, false, early_prefill_info()).await;
        let d_script = vec![vec![complete(&[21], "eos")]];
        let (d, d_url) = instance(d_script, false, decode_info(false)).await;
        let (pw, dw) = (worker(&p_url, PREFILL), worker(&d_url, WorkerType::Decode));
        let response = finish(start(router(&[pw, dw]).await, false)).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(kv(&first(&p)).get("early_handoff"), None);
        assert_eq!(kv(&first(&d))["remote_host"], json!("10.0.0.1"));
    }

    /// `response`, a Complete, reporting `cached` of its `prompt` prompt tokens reused.
    fn reporting(mut response: GenerateResponse, prompt: u32, cached: u32) -> GenerateResponse {
        if let Some(generate_response::Response::Complete(complete)) = &mut response.response {
            (complete.prompt_tokens, complete.cached_tokens) = (prompt, cached);
        }
        response
    }

    #[tokio::test]
    async fn a_pair_counts_both_legs_and_reconciles_the_cached_tokens_its_answer_reports() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        // The answer, D's, says 40 of the 100 prompt tokens were reused; P's own Complete
        // says another count, which is not the one recorded.
        let p_done = reporting(prefill_done(json!({"remote_host": "10.0.0.1"})), 100, 7);
        let (_, p_url) = instance(vec![vec![p_done]], false, prefill_info(2, None)).await;
        let d_script = vec![vec![reporting(complete(&[21], "eos"), 100, 40)]];
        let (_, d_url) = instance(d_script, false, None).await;
        let (pw, dw) = (worker(&p_url, PREFILL), worker(&d_url, WorkerType::Decode));
        let response = finish(start(router(&[pw, dw]).await, false)).await;
        assert_eq!(response.status(), StatusCode::OK);
        to_bytes(response.into_body(), usize::MAX).await.unwrap();

        let sample = |name: &str, labels: &str, value: u64| format!("{name}{{{labels}}} {value}");
        let rank =
            |pool: &str, url: &str| format!(r#"pool="{pool}",worker="{url}",dp_rank="none""#);
        let lines = [
            sample("mesh_selected_dp_rank_total", &rank("prefill", &p_url), 1),
            sample("mesh_selected_dp_rank_total", &rank("decode", &d_url), 1),
            sample(
                "mesh_route_cache_tokens_total",
                r#"pool="prefill",kind="prompt""#,
                100,
            ),
            sample(
                "mesh_route_cache_tokens_total",
                r#"pool="prefill",kind="cached""#,
                40,
            ),
        ];
        let rendered = handle.render();
        assert_samples(&rendered, &lines);
        // The count is recorded on the pool that computed the prompt, and round robin
        // estimates nothing.
        assert!(!rendered.contains(r#"pool="decode",kind="#), "{rendered}");
        assert!(
            !rendered.contains("mesh_route_cache_estimate_tokens_total"),
            "{rendered}"
        );
    }

    #[tokio::test]
    async fn a_chunked_pair_counts_both_legs_and_reconciles_its_answer() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        // Chunked, both legs go out at once: D's is not the relay's leg.
        let p_done = reporting(prefill_done(json!({})), 100, 7);
        let p_info = prefill_info(4, Some(template()));
        let (_, p_url) = instance(vec![vec![p_done]], false, p_info).await;
        let d_script = vec![vec![reporting(complete(&[21], "eos"), 100, 40)]];
        let (d, d_url) = instance(d_script, false, None).await;
        let (pw, dw) = (worker(&p_url, PREFILL), worker(&d_url, WorkerType::Decode));
        let response = finish(start(router(&[pw, dw]).await, false)).await;
        assert_eq!(response.status(), StatusCode::OK);
        to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert_eq!(kv(&first(&d))["chunked_transfer"], json!(true));

        let sample = |name: &str, labels: &str, value: u64| format!("{name}{{{labels}}} {value}");
        let rank =
            |pool: &str, url: &str| format!(r#"pool="{pool}",worker="{url}",dp_rank="none""#);
        let lines = [
            sample("mesh_selected_dp_rank_total", &rank("prefill", &p_url), 1),
            sample("mesh_selected_dp_rank_total", &rank("decode", &d_url), 1),
            sample(
                "mesh_route_cache_tokens_total",
                r#"pool="prefill",kind="prompt""#,
                100,
            ),
            sample(
                "mesh_route_cache_tokens_total",
                r#"pool="prefill",kind="cached""#,
                40,
            ),
        ];
        assert_samples(&handle.render(), &lines);
    }

    #[tokio::test]
    async fn a_pair_s_estimate_reaches_the_count_its_answer_reports_through_the_pipeline() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let p_done = reporting(prefill_done(json!({"remote_host": "10.0.0.1"})), 100, 7);
        let (_, p_url) = instance(vec![vec![p_done]], false, prefill_info(2, None)).await;
        let d_script = vec![vec![reporting(complete(&[21], "eos"), 100, 40)]];
        let (_, d_url) = instance(d_script, false, None).await;
        let workers = [worker(&p_url, PREFILL), worker(&d_url, WorkerType::Decode)];
        // The prefill policy expects half the prompt cached where it places it.
        let router = router_placing_prefill_by(Arc::new(EstimatingPolicy), &workers).await;
        let response = finish(start(router, false)).await;
        assert_eq!(response.status(), StatusCode::OK);
        to_bytes(response.into_body(), usize::MAX).await.unwrap();

        let sample = |kind: &str, value: u64| {
            let name = "mesh_route_cache_estimate_tokens_total";
            format!(r#"{name}{{pool="prefill",kind="{kind}"}} {value}"#)
        };
        let lines = [
            sample("prompt", 100),
            sample("estimated", 50),
            sample("actual", 40),
        ];
        assert_samples(&handle.render(), &lines);
    }

    #[tokio::test]
    async fn an_early_handoff_pair_is_counted_once_and_reconciled_from_its_answer() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        // P answers its handoff, then ends with a Complete that says nothing was reused,
        // as an early handoff's does; the answer, D's, says 40 of 100 tokens were.
        let answer = json!({"chunked_transfer": true, "transfer_id": "early-1", "dp_rank": 0});
        let p_done = reporting(prefill_done(json!({})), 100, 0);
        let p_script = vec![vec![handoff(answer), p_done]];
        let (_, p_url) = instance(p_script, false, early_prefill_info()).await;
        let d_script = vec![vec![reporting(complete(&[21], "eos"), 100, 40)]];
        let (_, d_url) = instance(d_script, false, decode_info(true)).await;
        let workers = [worker(&p_url, PREFILL), worker(&d_url, WorkerType::Decode)];
        // The prefill policy expects half the prompt cached where it places it.
        let router = router_placing_prefill_by(Arc::new(EstimatingPolicy), &workers).await;
        let response = finish(start(router, false)).await;
        assert_eq!(response.status(), StatusCode::OK);
        to_bytes(response.into_body(), usize::MAX).await.unwrap();

        let estimate = |kind: &str, value: u64| {
            let name = "mesh_route_cache_estimate_tokens_total";
            format!(r#"{name}{{pool="prefill",kind="{kind}"}} {value}"#)
        };
        let rank = |pool: &str, url: &str| {
            let labels = format!(r#"pool="{pool}",worker="{url}",dp_rank="none""#);
            format!("mesh_selected_dp_rank_total{{{labels}}} 1")
        };
        let lines = [
            rank("prefill", &p_url),
            rank("decode", &d_url),
            estimate("prompt", 100),
            estimate("estimated", 50),
            estimate("actual", 40),
        ];
        assert_samples(&handle.render(), &lines);
    }

    #[tokio::test]
    async fn chunked_sends_both_at_once_and_answers_once_prefill_completes() {
        let (p, p_url) = instance(vec![vec![]], true, prefill_info(4, Some(template()))).await;
        let d_script = vec![vec![complete(&[21, 22], "stop_22")]];
        let (d, d_url) = instance(d_script, false, None).await;
        let (pw, dw) = (worker(&p_url, PREFILL), worker(&d_url, WorkerType::Decode));
        let request = start(router(&[pw.clone(), dw.clone()]).await, false);

        // D is sent and answers while P still runs.
        let prefill_call = calls(&p, 1).await.unwrap();
        calls(&d, 1).await;
        assert_eq!((pw.load(), dw.load()), (1, 1));
        prefill_call
            .send(Ok(prefill_done(json!({}))))
            .await
            .unwrap();
        assert_eq!(output_ids(finish(request).await).await, json!([21, 22]));
        assert_eq!((pw.load(), dw.load()), (0, 0));

        let (prefill, decode) = (first(&p), first(&d));
        let transfer_id = kv(&prefill)["transfer_id"].clone();
        assert!(transfer_id
            .as_str()
            .is_some_and(|id| id.starts_with("xfer-")));
        let prefill_params = json!({
            "do_remote_decode": true, "do_remote_prefill": false,
            "chunked_transfer": true, "transfer_id": transfer_id,
        });
        assert_eq!(stream_and_max_tokens(&prefill), (false, Some(1)));
        assert_eq!(kv(&prefill), prefill_params);
        // D's params are P's template for the same transfer, enriched.
        let mut decode_params = template();
        for (key, value) in [
            ("chunked_transfer", json!(true)),
            ("do_remote_prefill", json!(true)),
            ("do_remote_decode", json!(false)),
            ("transfer_id", transfer_id),
            ("remote_dp_size", json!(1)),
            ("remote_tp_size", json!(4)),
        ] {
            decode_params[key] = value;
        }
        assert_eq!(kv(&decode), decode_params);
        assert_eq!(stream_and_max_tokens(&decode), (false, Some(8)));
        assert_eq!(decode.prompt_token_ids, [7, 8, 9]);
    }

    #[tokio::test]
    async fn a_relay_prefill_failure_sends_no_decode_and_ends_as_over_http() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        // Every call ends before P's Complete: the HTTP router's 502, after every retry.
        let (p, p_url) = instance(Vec::new(), false, prefill_info(2, None)).await;
        let (d, d_url) = instance(Vec::new(), false, None).await;
        let (pw, dw) = (worker(&p_url, PREFILL), worker(&d_url, WorkerType::Decode));
        let response = finish(start(router(&[pw.clone(), dw.clone()]).await, false)).await;
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        let sent = (
            p.requests.lock().unwrap().len(),
            d.requests.lock().unwrap().len(),
        );
        assert_eq!(sent, (RetryConfig::default().max_retries as usize, 0));
        assert_eq!((pw.load(), dw.load()), (0, 0));
        // Dispatches count what was sent: each prefill attempt, and no decode.
        let rendered = handle.render();
        let prefills = format!(
            r#"mesh_selected_dp_rank_total{{pool="prefill",worker="{p_url}",dp_rank="none"}} {}"#,
            sent.0
        );
        assert!(rendered.contains(&prefills), "{rendered}");
        let decodes = r#"mesh_selected_dp_rank_total{pool="decode""#;
        assert!(!rendered.contains(decodes), "{rendered}");
    }

    #[tokio::test]
    async fn a_prefill_whose_server_info_never_answers_times_out_with_no_load_left() {
        let stalled = Arc::new(FakeAtom {
            stall_server_info: true,
            ..Default::default()
        });
        let p_url = serve(stalled).await;
        let health = HealthConfig {
            timeout_secs: 1,
            ..Default::default()
        };
        let pw: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(&p_url)
                .worker_type(PREFILL)
                .connection_mode(ConnectionMode::Grpc { port: None })
                .runtime_type(RuntimeType::Atom)
                .model_id("m")
                .health_config(health)
                .build(),
        );
        let (_, d_url) = instance(Vec::new(), false, None).await;
        let dw = worker(&d_url, WorkerType::Decode);
        let response = finish(start(router(&[pw.clone(), dw.clone()]).await, false)).await;
        assert_eq!(response.status(), StatusCode::GATEWAY_TIMEOUT);
        assert_eq!((pw.load(), dw.load()), (0, 0));
    }

    #[tokio::test]
    async fn a_relay_decode_that_ends_unanswered_ends_as_over_http() {
        // P completes; each D call ends before its first message: a 502, as for P.
        let attempts =
            vec![vec![prefill_done(json!({}))]; RetryConfig::default().max_retries as usize];
        let (_, p_url) = instance(attempts, false, prefill_info(2, None)).await;
        let (_, d_url) = instance(Vec::new(), false, None).await;
        let (pw, dw) = (worker(&p_url, PREFILL), worker(&d_url, WorkerType::Decode));
        let response = finish(start(router(&[pw, dw]).await, false)).await;
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    }

    /// Dropping a relay request while P runs, as a client disconnect does, cancels P's call
    /// and ends both loads; D is never sent.
    #[tokio::test]
    async fn a_relay_request_dropped_while_prefill_runs_cancels_its_call() {
        let (p, p_url) = instance(vec![vec![]], true, prefill_info(2, None)).await;
        let (d, d_url) = instance(Vec::new(), false, None).await;
        let (pw, dw) = (worker(&p_url, PREFILL), worker(&d_url, WorkerType::Decode));
        let request = start(router(&[pw.clone(), dw.clone()]).await, true);

        let prefill_call = calls(&p, 1).await.unwrap();
        assert_eq!((pw.load(), dw.load()), (1, 1));
        request.abort();
        let cancelled = timeout(HANG, prefill_call.closed()).await;
        cancelled.expect("P's call was not cancelled");
        assert_eq!((pw.load(), dw.load()), (0, 0));
        assert!(d.requests.lock().unwrap().is_empty());
    }

    /// A pair of an ATOM worker and another runtime's is refused before either call, either
    /// way round: both legs would run one request whole, D without P's KV.
    #[tokio::test]
    async fn a_mixed_pair_is_refused_before_any_call_either_way_round() {
        let (atom, atom_url) = instance(Vec::new(), false, None).await;
        let sglang_url = "grpc://127.0.0.1:9";
        let sglang = |kind: WorkerType| -> Arc<dyn Worker> {
            let worker = BasicWorkerBuilder::new(sglang_url)
                .worker_type(kind)
                .connection_mode(ConnectionMode::Grpc { port: None })
                .runtime_type(RuntimeType::Sglang)
                .model_id("m")
                .build();
            Arc::new(worker)
        };
        let pairs = AtomPairs::new(
            Arc::new(WorkerRegistry::new()),
            AtomPdRankMappingPolicy::Idx2Idx,
        );
        let engine = GrpcEngine::with_atom_pairs(pairs);
        let atom_p = format!("atom prefill {atom_url} with sglang decode {sglang_url}");
        let atom_d = format!("sglang prefill {sglang_url} with atom decode {atom_url}");
        for (prefill, decode, named) in [
            (
                worker(&atom_url, PREFILL),
                sglang(WorkerType::Decode),
                atom_p,
            ),
            (
                sglang(PREFILL),
                worker(&atom_url, WorkerType::Decode),
                atom_d,
            ),
        ] {
            let plan = PlacementPlan::Pair {
                prefill,
                decode,
                prefill_policy: "random",
                decode_policy: "random",
                prefill_tokens: 0,
                decode_tokens: None,
            };
            let refused = engine
                .dispatch(
                    &plan,
                    PlanLoads::reserve(&plan, None),
                    &mut payload(false),
                    context(),
                )
                .await;
            let Err(EngineError::RequestBuildFailed(message)) = refused else {
                panic!("a mixed pair was not refused");
            };
            assert_eq!(message, format!("P/D over gRPC cannot pair {named}"));
        }
        assert!(atom.requests.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn in_chunked_a_prefill_failure_cancels_decode_and_a_decode_refusal_cancels_prefill() {
        // P fails after D's first token, then while D still waits; then D refuses.
        for (prefill_fails, d_script) in [
            (true, vec![chunk(&[21])]),
            (true, Vec::new()),
            (false, Vec::new()),
        ] {
            let (p, p_url) = instance(vec![vec![]], true, prefill_info(2, Some(template()))).await;
            let (d, d_url) = instance(vec![d_script], true, None).await;
            let (pw, dw) = (worker(&p_url, PREFILL), worker(&d_url, WorkerType::Decode));
            let request = start(router(&[pw.clone(), dw.clone()]).await, true);

            let prefill_call = calls(&p, 1).await.unwrap();
            let decode_call = calls(&d, 1).await.unwrap();
            let (failing, other) = if prefill_fails {
                (prefill_call, decode_call)
            } else {
                (decode_call, prefill_call)
            };
            failing.send(Ok(error("refused", 400))).await.unwrap();
            assert_eq!(finish(request).await.status(), StatusCode::BAD_REQUEST);
            let cancelled = timeout(HANG, other.closed()).await;
            cancelled.expect("the other call was not cancelled");
            assert_eq!((pw.load(), dw.load()), (0, 0));
        }
    }

    #[tokio::test]
    async fn idx2idx_runs_prefill_on_decodes_rank_with_its_instances_info() {
        let (p, p_url) = instance(vec![vec![]], true, prefill_info(4, Some(template()))).await;
        let (d, d_url) = instance(vec![vec![complete(&[21], "eos")]], false, None).await;
        let (prefill, decode) = (
            ranks(&p_url, PREFILL).await,
            ranks(&d_url, WorkerType::Decode).await,
        );
        let registry = Arc::new(WorkerRegistry::new());
        for worker in prefill.iter().chain(&decode) {
            registry.register(worker.clone());
        }
        let pairs = AtomPairs::new(registry, AtomPdRankMappingPolicy::Idx2Idx);
        let engine = GrpcEngine::with_atom_pairs(pairs);
        // An SGLang pair keeps the dual dispatch and the pipeline's load guards.
        let sglang = PlacementPlan::Pair {
            prefill: test_mocks::mock_http_only_worker("http://p:8000"),
            decode: test_mocks::mock_http_only_worker("http://d:8000"),
            prefill_policy: "random",
            decode_policy: "random",
            prefill_tokens: 0,
            decode_tokens: None,
        };
        let dual = engine
            .dispatch(
                &sglang,
                PlanLoads::reserve(&sglang, None),
                &mut payload(false),
                context(),
            )
            .await;
        assert!(matches!(dual, Err(EngineError::ConnectionAcquireFailed(_))));

        let plan = PlacementPlan::Pair {
            prefill: prefill[0].clone(),
            decode: decode[1].clone(),
            prefill_policy: "random",
            decode_policy: "random",
            prefill_tokens: 0,
            decode_tokens: None,
        };
        let run = tokio::spawn(async move {
            let handle = engine
                .dispatch(
                    &plan,
                    PlanLoads::reserve(&plan, None),
                    &mut payload(false),
                    context(),
                )
                .await
                .unwrap();
            handle.collect::<Vec<_>>().await
        });
        // Idx2idx moved P to rank 1, decode's, and the dispatch holds that rank's load.
        let prefill_call = calls(&p, 1).await.unwrap();
        let loads = [&prefill[0], &prefill[1], &decode[1]].map(|w| w.load());
        assert_eq!(loads, [0, 1, 1]);
        prefill_call
            .send(Ok(prefill_done(json!({}))))
            .await
            .unwrap();
        let chunks = timeout(HANG, run)
            .await
            .expect("the dispatch hung")
            .unwrap();
        assert!(
            matches!(&chunks[..], [Ok(TokenChunk::Complete { .. })]),
            "{chunks:?}"
        );
        assert!(prefill.iter().chain(&decode).all(|w| w.load() == 0));

        let dp_ranks = (first(&p).data_parallel_rank, first(&d).data_parallel_rank);
        assert_eq!(dp_ranks, (Some(1), Some(1)));
        let params = kv(&first(&d));
        let remote = ["remote_dp_rank", "remote_dp_size", "remote_tp_size"].map(|k| &params[k]);
        assert_eq!(remote, [&json!(1), &json!(2), &json!(4)]);
    }

    /// P's Complete of a relay, as each attempt's script.
    fn relay_prefill_done() -> Vec<GenerateResponse> {
        vec![prefill_done(json!({"remote_host": "10.0.0.1"}))]
    }

    /// The series that counts `pool`'s sessions placed again after a failure, which
    /// every selection of that kind adds to.
    fn rebound(pool: &str) -> String {
        format!(r#"mesh_route_branch_total{{pool="{pool}",policy="dp_sticky",branch="rebind"}}"#)
    }

    #[tokio::test]
    async fn a_session_leaves_the_prefill_that_fails_its_request() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        // The first prefill ends each call before its Complete, a 502; the second completes.
        let (failing, failing_url) = instance(Vec::new(), false, prefill_info(2, None)).await;
        let (serving, serving_url) =
            instance(vec![relay_prefill_done()], false, prefill_info(2, None)).await;
        // Two decodes, either of which answers.
        let d_script = || vec![vec![complete(&[21], "eos")]];
        let (d, d_url) = instance(d_script(), false, None).await;
        let (other_d, other_d_url) = instance(d_script(), false, None).await;
        let workers = [
            worker(&failing_url, PREFILL),
            worker(&serving_url, PREFILL),
            worker(&d_url, WorkerType::Decode),
            worker(&other_d_url, WorkerType::Decode),
        ];
        // A new session goes to its pool's worker with the least load: the failing
        // prefill, the first decode.
        workers[1].increment_load();
        workers[3].increment_load();
        let router = sticky_pd_router(&workers, AtomPdRankMappingPolicy::None).await;

        // The retry's prefill is placed again, away from the one that failed the session.
        // Its decode, never sent the first attempt, did not fail and is the session's still.
        let response = generate_in_session(&router, "s").await;
        assert_eq!(response.status(), StatusCode::OK);
        let received = calls_received([&failing, &serving, &d, &other_d]);
        assert_eq!(received, [1, 1, 1, 0]);
        // P's policy heard of both sends, and D's of no failure.
        let rendered = handle.render();
        let moved = r#"mesh_session_worker_change_total{pool="prefill",reason="rebind"} 1"#;
        assert!(rendered.contains(moved), "{rendered}");
        assert!(!rendered.contains(&rebound("decode")), "{rendered}");
    }

    #[tokio::test]
    async fn a_session_leaves_the_prefill_that_fails_after_its_early_handoff() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let answer = || json!({"chunked_transfer": true, "transfer_id": "early-1", "dp_rank": 0});
        // The first prefill's call is held: it answers its handoff, and fails once its
        // decode has been sent. The second answers its handoff and ends.
        let (failing, failing_url) = instance(vec![vec![]], true, early_prefill_info()).await;
        let serving_script = vec![vec![handoff(answer()), prefill_done(json!({}))]];
        let (serving, serving_url) = instance(serving_script, false, early_prefill_info()).await;
        // The session's decode holds each call open: it has not answered when the first
        // prefill fails.
        let (d, d_url) = instance(vec![vec![], vec![]], true, decode_info(true)).await;
        let other_script = vec![vec![complete(&[21], "eos")]];
        let (other_d, other_d_url) = instance(other_script, false, decode_info(true)).await;
        let workers = [
            worker(&failing_url, PREFILL),
            worker(&serving_url, PREFILL),
            worker(&d_url, WorkerType::Decode),
            worker(&other_d_url, WorkerType::Decode),
        ];
        workers[1].increment_load();
        workers[3].increment_load();
        let router = sticky_pd_router(&workers, AtomPdRankMappingPolicy::None).await;
        let request = tokio::spawn(async move { generate_in_session(&router, "s").await });

        // The first attempt: the decode is sent at the handoff, then the prefill fails
        // with its engine's 500, which hangs up on the decode.
        let prefill_call = calls(&failing, 1).await.unwrap();
        prefill_call.send(Ok(handoff(answer()))).await.unwrap();
        let first_decode = calls(&d, 1).await.unwrap();
        let failed = prefill_call.send(Ok(error("prefill broke", 500))).await;
        failed.unwrap();
        drop(prefill_call);
        let cancelled = timeout(HANG, first_decode.closed()).await;
        cancelled.expect("the first attempt's decode was not hung up on");
        // The retry's prefill is placed again, away from the one that failed the session;
        // its decode did not fail and is the session's still.
        let second_decode = calls(&d, 2).await.unwrap();
        let answered = second_decode.send(Ok(complete(&[21], "eos"))).await;
        answered.unwrap();
        drop(second_decode);
        let response = finish(request).await;
        assert_eq!(response.status(), StatusCode::OK);
        let received = calls_received([&failing, &serving, &d, &other_d]);
        assert_eq!(received, [1, 1, 2, 0]);
        let rendered = handle.render();
        let moved = r#"mesh_session_worker_change_total{pool="prefill",reason="rebind"} 1"#;
        assert!(rendered.contains(moved), "{rendered}");
        assert!(!rendered.contains(&rebound("decode")), "{rendered}");
    }

    #[tokio::test]
    async fn a_session_leaves_the_decode_that_fails_its_request() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        // Two prefills, either of which completes each attempt; the first decode ends its
        // call unanswered, a 502.
        let attempts = || vec![relay_prefill_done(); 2];
        let (p, p_url) = instance(attempts(), false, prefill_info(2, None)).await;
        let (other_p, other_p_url) = instance(attempts(), false, prefill_info(2, None)).await;
        let (failing, failing_url) = instance(Vec::new(), false, None).await;
        let d_script = vec![vec![complete(&[21], "eos")]];
        let (serving, serving_url) = instance(d_script, false, None).await;
        let workers = [
            worker(&p_url, PREFILL),
            worker(&other_p_url, PREFILL),
            worker(&failing_url, WorkerType::Decode),
            worker(&serving_url, WorkerType::Decode),
        ];
        workers[1].increment_load();
        workers[3].increment_load();
        let router = sticky_pd_router(&workers, AtomPdRankMappingPolicy::None).await;

        // The retry's decode is placed again; its prefill, which completed, is the
        // session's still.
        let response = generate_in_session(&router, "s").await;
        assert_eq!(response.status(), StatusCode::OK);
        let received = calls_received([&p, &other_p, &failing, &serving]);
        assert_eq!(received, [2, 0, 1, 1]);
        let rendered = handle.render();
        let moved = r#"mesh_session_worker_change_total{pool="decode",reason="rebind"} 1"#;
        assert!(rendered.contains(moved), "{rendered}");
        assert!(!rendered.contains(&rebound("prefill")), "{rendered}");
    }

    /// A chunked pair sends both legs at once. Its prefill failing is told as a relay's
    /// is: the retry's prefill is the other one, and the decode, which did not fail, is
    /// the session's still.
    #[tokio::test]
    async fn a_session_leaves_the_chunked_prefill_that_fails_its_request() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let chunked = || prefill_info(2, Some(template()));
        // The first prefill's call is held, and ends before its Complete, a 502; the
        // second completes.
        let (failing, failing_url) = instance(vec![vec![]], true, chunked()).await;
        let serving_script = vec![vec![prefill_done(json!({}))]];
        let (serving, serving_url) = instance(serving_script, false, chunked()).await;
        // The session's decode answers both attempts.
        let d_script = vec![vec![complete(&[21], "eos")]; 2];
        let (d, d_url) = instance(d_script, false, None).await;
        let other_script = vec![vec![complete(&[21], "eos")]];
        let (other_d, other_d_url) = instance(other_script, false, None).await;
        let workers = [
            worker(&failing_url, PREFILL),
            worker(&serving_url, PREFILL),
            worker(&d_url, WorkerType::Decode),
            worker(&other_d_url, WorkerType::Decode),
        ];
        workers[1].increment_load();
        workers[3].increment_load();
        let router = sticky_pd_router(&workers, AtomPdRankMappingPolicy::None).await;
        let request = tokio::spawn(async move { generate_in_session(&router, "s").await });

        // The first attempt: both legs are sent, then the prefill ends unanswered.
        let prefill_call = calls(&failing, 1).await.unwrap();
        calls(&d, 1).await;
        drop(prefill_call);
        let response = finish(request).await;
        assert_eq!(response.status(), StatusCode::OK);
        let received = calls_received([&failing, &serving, &d, &other_d]);
        assert_eq!(received, [1, 1, 2, 0]);
        let rendered = handle.render();
        let moved = r#"mesh_session_worker_change_total{pool="prefill",reason="rebind"} 1"#;
        assert!(rendered.contains(moved), "{rendered}");
        assert!(!rendered.contains(&rebound("decode")), "{rendered}");
    }

    /// A chunked pair's decode ending unanswered is told as a relay's is: the retry's
    /// decode is the other one, and the prefill, which did not fail, is the session's
    /// still.
    #[tokio::test]
    async fn a_session_leaves_the_chunked_decode_that_fails_its_request() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let chunked = || prefill_info(2, Some(template()));
        // Two prefills, either of which completes each attempt.
        let attempts = || vec![vec![prefill_done(json!({}))]; 2];
        let (p, p_url) = instance(attempts(), false, chunked()).await;
        let (other_p, other_p_url) = instance(attempts(), false, chunked()).await;
        // The first decode's call is held, and ends unanswered, a 502; the second answers.
        let (failing, failing_url) = instance(vec![vec![]], true, None).await;
        let d_script = vec![vec![complete(&[21], "eos")]];
        let (serving, serving_url) = instance(d_script, false, None).await;
        let workers = [
            worker(&p_url, PREFILL),
            worker(&other_p_url, PREFILL),
            worker(&failing_url, WorkerType::Decode),
            worker(&serving_url, WorkerType::Decode),
        ];
        workers[1].increment_load();
        workers[3].increment_load();
        let router = sticky_pd_router(&workers, AtomPdRankMappingPolicy::None).await;
        let request = tokio::spawn(async move { generate_in_session(&router, "s").await });

        // The first attempt: both legs are sent, then the decode ends unanswered.
        calls(&p, 1).await;
        let decode_call = calls(&failing, 1).await.unwrap();
        drop(decode_call);
        let response = finish(request).await;
        assert_eq!(response.status(), StatusCode::OK);
        let received = calls_received([&p, &other_p, &failing, &serving]);
        assert_eq!(received, [2, 0, 1, 1]);
        let rendered = handle.render();
        let moved = r#"mesh_session_worker_change_total{pool="decode",reason="rebind"} 1"#;
        assert!(rendered.contains(moved), "{rendered}");
        assert!(!rendered.contains(&rebound("prefill")), "{rendered}");
    }

    /// A prefill whose instance takes no connection fails the request before anything
    /// is sent: the retry's prefill is the other one, and the decode is the session's
    /// still.
    #[tokio::test]
    async fn a_session_leaves_a_prefill_that_cannot_be_reached() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let (_bound, closed_url) = refusing();
        let (serving, serving_url) =
            instance(vec![relay_prefill_done()], false, prefill_info(2, None)).await;
        let d_script = || vec![vec![complete(&[21], "eos")]];
        let (d, d_url) = instance(d_script(), false, None).await;
        let (other_d, other_d_url) = instance(d_script(), false, None).await;
        let workers = [
            worker(&closed_url, PREFILL),
            worker(&serving_url, PREFILL),
            worker(&d_url, WorkerType::Decode),
            worker(&other_d_url, WorkerType::Decode),
        ];
        workers[1].increment_load();
        workers[3].increment_load();
        let router = sticky_pd_router(&workers, AtomPdRankMappingPolicy::None).await;

        let response = generate_in_session(&router, "s").await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(calls_received([&serving, &d, &other_d]), [1, 1, 0]);
        // The prefill pool placed the session again, the decode pool did not.
        let rendered = handle.render();
        let again = format!("{} 1", rebound("prefill"));
        assert!(rendered.contains(&again), "{rendered}");
        assert!(!rendered.contains(&rebound("decode")), "{rendered}");
    }

    /// A decode whose instance takes no connection fails the request before anything is
    /// sent: the retry's decode is the other one, and the prefill is the session's still.
    #[tokio::test]
    async fn a_session_leaves_a_decode_that_cannot_be_reached() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let p_script = || vec![relay_prefill_done()];
        let (p, p_url) = instance(p_script(), false, prefill_info(2, None)).await;
        let (other_p, other_p_url) = instance(p_script(), false, prefill_info(2, None)).await;
        let (_bound, closed_url) = refusing();
        let d_script = vec![vec![complete(&[21], "eos")]];
        let (serving, serving_url) = instance(d_script, false, None).await;
        let workers = [
            worker(&p_url, PREFILL),
            worker(&other_p_url, PREFILL),
            worker(&closed_url, WorkerType::Decode),
            worker(&serving_url, WorkerType::Decode),
        ];
        workers[1].increment_load();
        workers[3].increment_load();
        let router = sticky_pd_router(&workers, AtomPdRankMappingPolicy::None).await;

        let response = generate_in_session(&router, "s").await;
        assert_eq!(response.status(), StatusCode::OK);
        // The first attempt sent nothing: the prefill's one call is the retry's.
        assert_eq!(calls_received([&p, &other_p, &serving]), [1, 0, 1]);
        let rendered = handle.render();
        let again = format!("{} 1", rebound("decode"));
        assert!(rendered.contains(&again), "{rendered}");
        assert!(!rendered.contains(&rebound("prefill")), "{rendered}");
    }

    /// The prefills' info is read once an instance, and each rank connects on its first
    /// use. A rank of a known instance whose connection cannot be made fails the request
    /// as its prefill: the retry runs on the instance's other rank.
    #[tokio::test]
    async fn a_session_leaves_a_prefill_rank_whose_connection_cannot_be_made() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        // One prefill instance of two ranks. Rank 0 holds a connection made while the
        // instance took connections; its address takes none now, and rank 1 has none.
        let p_script = vec![relay_prefill_done(); 2];
        let (p, p_url) = instance(p_script, false, prefill_info(2, None)).await;
        let (_bound, closed_url) = refusing();
        let connected = GrpcClient::connect(&p_url, "atom").await.unwrap();
        let rank = |rank| {
            DPAwareWorkerBuilder::new(&closed_url, rank, 2)
                .worker_type(PREFILL)
                .connection_mode(ConnectionMode::Grpc { port: None })
                .runtime_type(RuntimeType::Atom)
                .model_id("m")
        };
        let prefill: [Arc<dyn Worker>; 2] = [
            Arc::new(rank(0).grpc_client(connected).build()),
            Arc::new(rank(1).build()),
        ];
        let d_script = vec![vec![complete(&[21], "eos")]; 2];
        let (_, d_url) = instance(d_script, false, None).await;
        let workers = [
            prefill[0].clone(),
            prefill[1].clone(),
            worker(&d_url, WorkerType::Decode),
        ];
        // Session "a" goes to the rank with the least load, rank 0, which reads the
        // instance's info.
        prefill[1].increment_load();
        let router = sticky_pd_router(&workers, AtomPdRankMappingPolicy::None).await;
        let response = generate_in_session(&router, "a").await;
        assert_eq!(response.status(), StatusCode::OK);
        // Session "s" goes to rank 1, now the rank with the least load, and its retry
        // to rank 0.
        prefill[0].increment_load();
        prefill[0].increment_load();
        let response = generate_in_session(&router, "s").await;
        assert_eq!(response.status(), StatusCode::OK);
        let prefill_ranks: Vec<_> = {
            let requests = p.requests.lock().unwrap();
            requests.iter().map(|r| r.data_parallel_rank).collect()
        };
        assert_eq!(prefill_ranks, [Some(0), Some(0)]);
        let rendered = handle.render();
        let again = format!("{} 1", rebound("prefill"));
        assert!(rendered.contains(&again), "{rendered}");
        assert!(!rendered.contains(&rebound("decode")), "{rendered}");
    }

    /// Under idx2idx the prefill runs on the decode's rank: a session whose decode stayed
    /// would have every retry's prefill on the rank that failed. Without idx2idx the
    /// decode, which did not fail, stays, though the prefill was on its rank.
    #[tokio::test]
    async fn a_failed_prefill_moves_the_session_s_decode_under_idx2idx_alone() {
        for (mapping, retried_decode_rank) in [
            (AtomPdRankMappingPolicy::Idx2Idx, Some(1)),
            (AtomPdRankMappingPolicy::None, Some(0)),
        ] {
            // One instance of two ranks a side. P's first call ends before its Complete.
            let p_script = vec![Vec::new(), relay_prefill_done()];
            let (p, p_url) = instance(p_script, false, prefill_info(2, None)).await;
            let (d, d_url) = instance(vec![vec![complete(&[21], "eos")]], false, None).await;
            let (prefill, decode) = (
                ranks(&p_url, PREFILL).await,
                ranks(&d_url, WorkerType::Decode).await,
            );
            // A new session goes to the rank with the least load on either side: rank 0.
            prefill[1].increment_load();
            decode[1].increment_load();
            let workers: Vec<_> = prefill.iter().chain(&decode).cloned().collect();
            let router = sticky_pd_router(&workers, mapping).await;

            let response = generate_in_session(&router, "s").await;
            assert_eq!(response.status(), StatusCode::OK, "{mapping}");
            // The retry's prefill left rank 0 either way.
            let prefill_ranks: Vec<_> = {
                let requests = p.requests.lock().unwrap();
                requests.iter().map(|r| r.data_parallel_rank).collect()
            };
            assert_eq!(prefill_ranks, [Some(0), Some(1)], "{mapping}");
            assert_eq!(calls_received([&d]), [1], "{mapping}");
            let decode_rank = first(&d).data_parallel_rank;
            assert_eq!(decode_rank, retried_decode_rank, "{mapping}");
        }
    }
}
