// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! vLLM Mooncake P/D over gRPC against in-process mock vLLM workers: a tonic
//! server implementing `VllmEngine` (shaped as smg-grpc-servicer answers)
//! and a mock Mooncake bootstrap `/query` per prefill.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::StreamExt;
use serde_json::{json, Value};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tonic::{Request, Response, Status};

use crate::config::{BackendType, RouterConfig};
use crate::core::placement::backend::vllm::{
    fetch_vllm_prefill_info, inject_prefill, VllmAdapter, VllmPrefillInfo,
};
use crate::core::placement::backend::PushPairPolicy;
use crate::core::placement::PlacementPlan;
use crate::core::{BasicWorkerBuilder, ConnectionMode, RuntimeType, Worker, WorkerType};
use crate::policies::RoundRobinPolicy;
use crate::protocols::chat::ChatCompletionRequest;
use crate::protocols::common::StringOrArray;
use crate::protocols::completion::CompletionRequest;
use crate::protocols::generate::GenerateRequest as GenerateBody;
use crate::routers::grpc::engine::payload_to_proto::to_vllm_prefill_leg;
use crate::routers::grpc::engine::vllm_engine::proto::{
    self, generate_response,
    vllm_engine_server::{VllmEngine, VllmEngineServer},
};
use crate::routers::grpc::engine::vllm_engine::{is_transport_failure, VllmEngineClient};
use crate::routers::grpc::engine::{DispatchContext, GrpcEngine, PairMode, PlanLoads};
use crate::routers::grpc::pd_router::GrpcPDRouter;
use crate::routers::prepare::generation_payload::{
    GenerationPayload, LogprobConfig, SamplingParams, StopConfig,
};
use crate::routers::token_handle::engine_error::EngineError;
use crate::routers::token_handle::token_chunk::{FinishReason, TokenChunk};
use crate::routers::token_handle::token_handle::TokenHandle;
use crate::routers::{test_mocks, RouterTrait};
use crate::tokenizer::{MockTokenizer, TokenizerRegistry};

// ---------------------------------------------------------------- mock worker

/// What a mock worker does with a Generate.
#[derive(Clone)]
enum Behavior {
    /// Prefill: answer (headers and the one `Complete`) after `delay_ms`, as a
    /// Python servicer does for a non-streamed request.
    Prefill {
        delay_ms: u64,
        finish_reason: &'static str,
    },
    /// Prefill: an error status after `delay_ms`, before any message.
    PrefillStatus { delay_ms: u64 },
    /// Prefill: the servicer's INVALID_ARGUMENT (a request it refuses).
    PrefillInvalid,
    /// Prefill: headers at once, then an error status in the stream.
    PrefillStreamError { delay_ms: u64 },
    /// Never answer.
    Hang,
    /// Decode: `tokens` after `delay_ms`, streamed (a chunk per token, then a
    /// `Complete` repeating the last chunk) or in one `Complete`; with
    /// `then_hang`, stop after the first chunk and never finish.
    Decode {
        tokens: Vec<u32>,
        delay_ms: u64,
        then_hang: bool,
    },
    /// Decode: an error after admission (`Internal`, as smg-grpc-servicer
    /// answers one) after `delay_ms`.
    DecodeStatus { delay_ms: u64 },
    /// Decode: refuses the request before admitting it with `Unavailable`
    /// (vLLM's admission control, a 503) after `delay_ms`.
    DecodeUnavailable { delay_ms: u64 },
    /// Decode: refuses the request (`InvalidArgument`, as vLLM's
    /// `SamplingParams` checks do) after `delay_ms`.
    DecodeRefused { delay_ms: u64 },
    /// Decode: `count` one-token chunks, each sent on its own (one small DATA
    /// frame each), then a `Complete`.
    SmallChunks { count: u32 },
}

type ResponseSender = mpsc::Sender<Result<proto::GenerateResponse, Status>>;

#[derive(Clone)]
struct MockVllm {
    behavior: Behavior,
    requests: Arc<Mutex<Vec<proto::GenerateRequest>>>,
    aborts: Arc<Mutex<Vec<String>>>,
    /// Streams the mock handed out, held so a hung one stays open.
    held: Arc<Mutex<Vec<ResponseSender>>>,
}

fn complete(ids: Vec<u32>, finish_reason: &str, prompt: u32) -> proto::GenerateResponse {
    proto::GenerateResponse {
        response: Some(generate_response::Response::Complete(
            proto::GenerateComplete {
                completion_tokens: ids.len() as u32,
                output_ids: ids,
                finish_reason: finish_reason.to_string(),
                prompt_tokens: prompt,
                ..Default::default()
            },
        )),
    }
}

fn chunk(ids: Vec<u32>, prompt: u32) -> proto::GenerateResponse {
    proto::GenerateResponse {
        response: Some(generate_response::Response::Chunk(
            proto::GenerateStreamChunk {
                completion_tokens: ids.len() as u32,
                token_ids: ids,
                prompt_tokens: prompt,
                ..Default::default()
            },
        )),
    }
}

type GenerateStream = tonic::codegen::BoxStream<proto::GenerateResponse>;

#[tonic::async_trait]
impl VllmEngine for MockVllm {
    async fn generate(
        &self,
        request: Request<proto::GenerateRequest>,
    ) -> Result<Response<GenerateStream>, Status> {
        let req = request.into_inner();
        let prompt = match &req.input {
            Some(proto::generate_request::Input::Tokenized(t)) => t.input_ids.len() as u32,
            _ => 0,
        };
        let stream = req.stream;
        self.requests.lock().unwrap().push(req);
        let (tx, rx) = mpsc::channel(16);
        let sleep = |ms| tokio::time::sleep(Duration::from_millis(ms));
        match self.behavior.clone() {
            Behavior::Prefill {
                delay_ms,
                finish_reason,
            } => {
                sleep(delay_ms).await;
                tx.send(Ok(complete(vec![7], finish_reason, prompt)))
                    .await
                    .unwrap();
            }
            Behavior::PrefillStatus { delay_ms } => {
                sleep(delay_ms).await;
                return Err(Status::internal("prefill engine failed"));
            }
            Behavior::PrefillInvalid => {
                return Err(Status::invalid_argument("prompt too long"));
            }
            Behavior::PrefillStreamError { delay_ms } => {
                tokio::spawn(async move {
                    tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                    let _ = tx.send(Err(Status::internal("prefill died"))).await;
                });
                return Ok(Response::new(Box::pin(ReceiverStream::new(rx))));
            }
            Behavior::Hang => {
                std::future::pending::<()>().await;
            }
            Behavior::Decode {
                tokens,
                delay_ms,
                then_hang,
            } => {
                sleep(delay_ms).await;
                if stream {
                    for (i, id) in tokens.iter().enumerate() {
                        tx.send(Ok(chunk(vec![*id], prompt))).await.unwrap();
                        if then_hang {
                            break;
                        }
                        if i + 1 == tokens.len() {
                            // The servicer's Complete repeats the last delta.
                            tx.send(Ok(complete(vec![*id], "stop", prompt)))
                                .await
                                .unwrap();
                        }
                    }
                } else {
                    tx.send(Ok(complete(tokens, "stop", prompt))).await.unwrap();
                }
            }
            Behavior::DecodeStatus { delay_ms } => {
                sleep(delay_ms).await;
                return Err(Status::internal("decode engine failed"));
            }
            Behavior::DecodeUnavailable { delay_ms } => {
                sleep(delay_ms).await;
                return Err(Status::unavailable(
                    "server is overloaded: request queue is full",
                ));
            }
            Behavior::DecodeRefused { delay_ms } => {
                sleep(delay_ms).await;
                return Err(Status::invalid_argument(
                    "max_tokens must be at least 1, got 0.",
                ));
            }
            Behavior::SmallChunks { count } => {
                tokio::spawn(async move {
                    for id in 0..count {
                        if tx.send(Ok(chunk(vec![id], prompt))).await.is_err() {
                            return;
                        }
                        // Let each message go out as its own DATA frame.
                        tokio::time::sleep(Duration::from_micros(200)).await;
                    }
                    let _ = tx.send(Ok(complete(vec![count], "stop", prompt))).await;
                });
                return Ok(Response::new(Box::pin(ReceiverStream::new(rx))));
            }
        }
        self.held.lock().unwrap().push(tx);
        Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
    }

    async fn abort(
        &self,
        request: Request<proto::AbortRequest>,
    ) -> Result<Response<proto::AbortResponse>, Status> {
        self.aborts
            .lock()
            .unwrap()
            .extend(request.into_inner().request_ids);
        Ok(Response::new(proto::AbortResponse::default()))
    }

    async fn health_check(
        &self,
        _request: Request<proto::HealthCheckRequest>,
    ) -> Result<Response<proto::HealthCheckResponse>, Status> {
        Ok(Response::new(proto::HealthCheckResponse {
            healthy: true,
            ..Default::default()
        }))
    }
}

struct Mock {
    url: String,
    requests: Arc<Mutex<Vec<proto::GenerateRequest>>>,
    aborts: Arc<Mutex<Vec<String>>>,
}

impl Mock {
    fn request(&self, i: usize) -> proto::GenerateRequest {
        self.requests.lock().unwrap()[i].clone()
    }

    fn request_count(&self) -> usize {
        self.requests.lock().unwrap().len()
    }

    /// Wait (bounded) until `request_id` was aborted on this worker.
    async fn aborted(&self, request_id: &str) -> bool {
        for _ in 0..200 {
            if self
                .aborts
                .lock()
                .unwrap()
                .iter()
                .any(|id| id == request_id)
            {
                return true;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        false
    }

    fn abort_count(&self) -> usize {
        self.aborts.lock().unwrap().len()
    }
}

async fn spawn_mock(behavior: Behavior) -> Mock {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let mock = MockVllm {
        behavior,
        requests: Arc::default(),
        aborts: Arc::default(),
        held: Arc::default(),
    };
    let handle = Mock {
        url: format!("grpc://{addr}"),
        requests: mock.requests.clone(),
        aborts: mock.aborts.clone(),
    };
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(VllmEngineServer::new(mock))
            .serve_with_incoming(tonic::transport::server::TcpIncoming::from(listener))
            .await
            .unwrap();
    });
    handle
}

/// A Mooncake bootstrap server answering `/query` with `ranks`
/// (`{"<rank>": {"engine_id": .., "worker_addr": {}}}`); its port.
async fn spawn_bootstrap(ranks: &[(usize, &str)]) -> u16 {
    let body: serde_json::Map<String, Value> = ranks
        .iter()
        .map(|(rank, id)| {
            (
                rank.to_string(),
                json!({"engine_id": id, "worker_addr": {"0": {"0": "x:1"}}}),
            )
        })
        .collect();
    let body = Value::Object(body);
    let app = axum::Router::new().route(
        "/query",
        axum::routing::get(move || {
            let body = body.clone();
            async move { axum::Json(body) }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    port
}

fn grpc_worker(url: &str, worker_type: WorkerType) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(worker_type)
            .connection_mode(ConnectionMode::Grpc { port: None })
            .runtime_type(RuntimeType::Vllm)
            .model_id("m")
            .build(),
    )
}

fn prefill_worker(mock: &Mock, bootstrap_port: u16) -> Arc<dyn Worker> {
    grpc_worker(
        &mock.url,
        WorkerType::Prefill {
            bootstrap_port: Some(bootstrap_port),
        },
    )
}

fn decode_worker(mock: &Mock) -> Arc<dyn Worker> {
    grpc_worker(&mock.url, WorkerType::Decode)
}

/// `prefills`' prefill info, read as the gRPC router reads it.
async fn grpc_prefill_info(prefills: &[Arc<dyn Worker>]) -> Arc<VllmPrefillInfo> {
    let client = reqwest::Client::new();
    Arc::new(
        fetch_vllm_prefill_info(prefills, &client, false)
            .await
            .unwrap(),
    )
}

async fn engine_for(prefills: &[Arc<dyn Worker>]) -> GrpcEngine {
    let adapter = VllmAdapter::new(grpc_prefill_info(prefills).await);
    GrpcEngine::with_pairs(PairMode::VllmMooncake(Arc::new(adapter)))
}

fn pair(prefill: &Arc<dyn Worker>, decode: &Arc<dyn Worker>) -> PlacementPlan {
    PlacementPlan::Pair {
        prefill: prefill.clone(),
        decode: decode.clone(),
        prefill_policy: "test",
        decode_policy: "test",
        prefill_tokens: 0,
        decode_tokens: None,
    }
}

/// `engine.dispatch` with the plan's loads, the mock tokenizer and no headers.
async fn dispatch(
    engine: &GrpcEngine,
    plan: &PlacementPlan,
    payload: &mut GenerationPayload,
) -> Result<TokenHandle, EngineError> {
    static TOKENIZER: std::sync::LazyLock<MockTokenizer> =
        std::sync::LazyLock::new(MockTokenizer::new);
    let ctx = DispatchContext {
        tokenizer: &*TOKENIZER,
        headers: None,
        model_id: None,
        policies: None,
    };
    engine
        .dispatch(plan, PlanLoads::reserve(plan, None), payload, ctx)
        .await
}

fn payload(stream: bool) -> GenerationPayload {
    GenerationPayload {
        request_id: "req-1".to_string(),
        text: "hello".to_string(),
        token_ids: vec![11, 12, 13, 14],
        sampling: SamplingParams {
            temperature: 0.5,
            top_p: 1.0,
            top_k: -1,
            min_p: 0.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            repetition_penalty: 1.0,
            max_new_tokens: Some(64),
            min_new_tokens: 0,
            n: 1,
            ignore_eos: false,
        },
        stop: StopConfig {
            stop: Some(StringOrArray::Array(vec!["\n\n".to_string()])),
            stop_token_ids: Some(vec![99]),
            skip_special_tokens: true,
            no_stop_trim: false,
        },
        logprob: LogprobConfig {
            return_logprob: false,
            top_logprobs_num: 0,
            logprob_start_len: -1,
            token_ids_logprob: Vec::new(),
            input_logprobs: false,
        },
        tool_constraints: None,
        structured_output: None,
        pd_metadata: None,
        stream,
        return_hidden_states: false,
        log_metrics: false,
    }
}

fn kv(req: &proto::GenerateRequest) -> Value {
    serde_json::from_str(req.kv_transfer_params_json.as_deref().expect("kv params")).unwrap()
}

async fn collect(mut handle: TokenHandle) -> Vec<Result<TokenChunk, EngineError>> {
    let mut items = Vec::new();
    while let Some(item) = handle.next().await {
        items.push(item);
    }
    items
}

fn partial_ids(items: &[Result<TokenChunk, EngineError>]) -> Vec<u32> {
    items
        .iter()
        .filter_map(|i| match i {
            Ok(TokenChunk::Partial { token_ids, .. }) => Some(token_ids.clone()),
            _ => None,
        })
        .flatten()
        .collect()
}

/// Wait (bounded) until `cond` holds.
async fn wait_until(cond: impl Fn() -> bool) {
    for _ in 0..300 {
        if cond() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("condition not met within 3 s");
}

/// A TCP proxy in front of a mock worker whose connections can be cut, as a
/// connection that goes away under its calls (a GOAWAY, a reset).
struct Proxy {
    url: String,
    conns: Arc<Mutex<Vec<tokio::task::AbortHandle>>>,
    accepted: Arc<std::sync::atomic::AtomicUsize>,
    listener: tokio::task::AbortHandle,
}

impl Proxy {
    async fn spawn(upstream_url: &str) -> Self {
        let upstream = upstream_url.trim_start_matches("grpc://").to_string();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let conns: Arc<Mutex<Vec<tokio::task::AbortHandle>>> = Arc::default();
        let accepted: Arc<std::sync::atomic::AtomicUsize> = Arc::default();
        let (c, a) = (conns.clone(), accepted.clone());
        let listener = tokio::spawn(async move {
            loop {
                let Ok((mut inbound, _)) = listener.accept().await else {
                    return;
                };
                a.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let upstream = upstream.clone();
                let task = tokio::spawn(async move {
                    let mut outbound = tokio::net::TcpStream::connect(upstream).await.unwrap();
                    let _ = tokio::io::copy_bidirectional(&mut inbound, &mut outbound).await;
                });
                c.lock().unwrap().push(task.abort_handle());
            }
        });
        Self {
            url: format!("grpc://{addr}"),
            conns,
            accepted,
            listener: listener.abort_handle(),
        }
    }

    /// Stop listening and close every connection: the worker is gone, and
    /// a new connection to it is refused.
    fn close(&self) {
        self.listener.abort();
        self.cut();
    }

    /// Close every connection through the proxy.
    fn cut(&self) {
        for conn in self.conns.lock().unwrap().drain(..) {
            conn.abort();
        }
    }

    fn accepted(&self) -> usize {
        self.accepted.load(std::sync::atomic::Ordering::SeqCst)
    }
}

// ---------------------------------------------------------------- tests

/// The prefill leg's edits are the HTTP path's (`inject_prefill`).
#[test]
fn prefill_leg_makes_the_http_prefill_edits() {
    let mut body = json!({"stream": true, "max_tokens": 64, "stop": ["\n\n"],
        "stop_token_ids": [99], "ignore_eos": false});
    inject_prefill(&mut body, "xfer-1").unwrap();
    let req = to_vllm_prefill_leg(&payload(true), &body["kv_transfer_params"], None);
    let params = req.sampling_params.as_ref().unwrap();
    assert_eq!(req.stream, body["stream"].as_bool().unwrap());
    assert_eq!(
        params.max_tokens,
        Some(body["max_tokens"].as_u64().unwrap() as u32)
    );
    assert_eq!(
        params.min_tokens as u64,
        body["min_tokens"].as_u64().unwrap()
    );
    assert_eq!(params.ignore_eos, body["ignore_eos"].as_bool().unwrap());
    assert!(body.get("stop").is_none() && params.stop.is_empty());
    assert!(body.get("stop_token_ids").is_none() && params.stop_token_ids.is_empty());
    assert_eq!(kv(&req), body["kv_transfer_params"]);
    assert_eq!(req.data_parallel_rank, None);
    // The rest of the request is the client's.
    assert_eq!(params.temperature, Some(0.5));
}

#[tokio::test]
async fn streamed_pair_carries_the_mooncake_fields_and_merges_decode_output() {
    let p = spawn_mock(Behavior::Prefill {
        delay_ms: 20,
        finish_reason: "length",
    })
    .await;
    let d = spawn_mock(Behavior::Decode {
        tokens: vec![21, 22, 23],
        delay_ms: 60,
        then_hang: false,
    })
    .await;
    let bport = spawn_bootstrap(&[(0, "eng-p")]).await;
    let (pw, dw) = (prefill_worker(&p, bport), decode_worker(&d));
    let engine = engine_for(std::slice::from_ref(&pw)).await;

    let handle = dispatch(&engine, &pair(&pw, &dw), &mut payload(true))
        .await
        .unwrap();
    let items = collect(handle).await;

    let (preq, dreq) = (p.request(0), d.request(0));
    let (pkv, dkv) = (kv(&preq), kv(&dreq));
    let transfer_id = pkv["transfer_id"].as_str().unwrap();
    assert!(transfer_id.starts_with("xfer-"));
    assert_eq!(
        pkv,
        json!({"do_remote_decode": true, "do_remote_prefill": false, "transfer_id": transfer_id})
    );
    assert_eq!(
        dkv,
        json!({"do_remote_decode": false, "do_remote_prefill": true,
            "remote_bootstrap_addr": format!("http://127.0.0.1:{bport}"),
            "remote_engine_id": "eng-p", "transfer_id": transfer_id})
    );
    // Prefill: one length-capped token, not streamed. Decode: the client's request.
    let pparams = preq.sampling_params.unwrap();
    assert!(!preq.stream);
    assert_eq!(
        (pparams.max_tokens, pparams.min_tokens, pparams.ignore_eos),
        (Some(1), 1, true)
    );
    assert!(pparams.stop.is_empty() && pparams.stop_token_ids.is_empty());
    let dparams = dreq.sampling_params.unwrap();
    assert!(dreq.stream);
    assert_eq!(dparams.max_tokens, Some(64));
    assert_eq!(dparams.stop, vec!["\n\n".to_string()]);
    assert_eq!(dparams.stop_token_ids, vec![99]);
    // No rank to pin: one rank per server.
    assert_eq!(
        (preq.data_parallel_rank, dreq.data_parallel_rank),
        (None, None)
    );
    assert_eq!(preq.request_id, "req-1");

    // Decode's deltas, then a Complete with the whole output and its count.
    assert_eq!(partial_ids(&items), vec![21, 22, 23]);
    match items.last().unwrap() {
        Ok(TokenChunk::Complete {
            token_ids, usage, ..
        }) => {
            assert_eq!(token_ids, &vec![21, 22, 23]);
            assert_eq!(usage.completion_tokens, 3);
            assert_eq!(usage.prompt_tokens, 4);
            assert_eq!(usage.total_tokens, 7);
        }
        other => panic!("expected Complete, got {other:?}"),
    }
    assert_eq!(items.len(), 4);
    // Nothing was aborted.
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!((p.abort_count(), d.abort_count()), (0, 0));
}

#[tokio::test]
async fn non_streamed_pair_returns_decodes_complete() {
    let p = spawn_mock(Behavior::Prefill {
        delay_ms: 0,
        finish_reason: "length",
    })
    .await;
    let d = spawn_mock(Behavior::Decode {
        tokens: vec![5, 6],
        delay_ms: 30,
        then_hang: false,
    })
    .await;
    let bport = spawn_bootstrap(&[(0, "eng-p")]).await;
    let (pw, dw) = (prefill_worker(&p, bport), decode_worker(&d));
    let engine = engine_for(std::slice::from_ref(&pw)).await;

    let items = collect(
        dispatch(&engine, &pair(&pw, &dw), &mut payload(false))
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(items.len(), 1);
    match &items[0] {
        Ok(TokenChunk::Complete {
            token_ids,
            usage,
            finish_reason,
            ..
        }) => {
            assert_eq!(token_ids, &vec![5, 6]);
            assert_eq!(usage.completion_tokens, 2);
            assert!(matches!(finish_reason, FinishReason::Stop));
        }
        other => panic!("expected Complete, got {other:?}"),
    }
    assert!(!d.request(0).stream);
    assert!(!p.request(0).stream);
}

/// Four prefill DP ranks, one server each (external LB), each with its own
/// bootstrap: decode is told the engine and bootstrap of the prefill it is
/// paired with.
#[tokio::test]
async fn dp_ranks_zero_to_three_pair_decode_with_their_own_engine() {
    let d = spawn_mock(Behavior::Decode {
        tokens: vec![1],
        delay_ms: 0,
        then_hang: false,
    })
    .await;
    let dw = decode_worker(&d);
    let mut prefills = Vec::new();
    let mut mocks = Vec::new();
    for rank in 0..4 {
        let p = spawn_mock(Behavior::Prefill {
            delay_ms: 0,
            finish_reason: "length",
        })
        .await;
        // An external-LB rank server lists its own engine as local rank 0.
        let bport = spawn_bootstrap(&[(0, &format!("eng-dp{rank}"))]).await;
        prefills.push(prefill_worker(&p, bport));
        mocks.push((p, bport));
    }
    let engine = engine_for(&prefills).await;
    for (rank, pw) in prefills.iter().enumerate() {
        let items = collect(
            dispatch(&engine, &pair(pw, &dw), &mut payload(false))
                .await
                .unwrap(),
        )
        .await;
        assert!(matches!(
            items.last(),
            Some(Ok(TokenChunk::Complete { .. }))
        ));
        let dkv = kv(&d.request(rank));
        let (p, bport) = &mocks[rank];
        assert_eq!(dkv["remote_engine_id"], format!("eng-dp{rank}"));
        assert_eq!(
            dkv["remote_bootstrap_addr"],
            format!("http://127.0.0.1:{bport}")
        );
        assert_eq!(dkv["transfer_id"], kv(&p.request(0))["transfer_id"]);
        assert_eq!(p.request_count(), 1);
    }
}

/// D as one server per DP rank (a DP8 decode run as eight single-rank
/// servers): the router lists
/// each as a decode worker; a pair goes to the decode the plan picked, with
/// the prefill's engine and no DP rank (the server is that rank).
#[tokio::test]
async fn decode_rank_servers_each_take_their_own_pairs() {
    let p = spawn_mock(Behavior::Prefill {
        delay_ms: 0,
        finish_reason: "length",
    })
    .await;
    let bport = spawn_bootstrap(&[(0, "eng-p")]).await;
    let pw = prefill_worker(&p, bport);
    let engine = engine_for(std::slice::from_ref(&pw)).await;
    let mut decodes = Vec::new();
    for _ in 0..3 {
        decodes.push(
            spawn_mock(Behavior::Decode {
                tokens: vec![1],
                delay_ms: 0,
                then_hang: false,
            })
            .await,
        );
    }
    for (i, d) in decodes.iter().enumerate() {
        let dw = decode_worker(d);
        let mut body = payload(false);
        body.request_id = format!("req-{i}");
        let items = collect(dispatch(&engine, &pair(&pw, &dw), &mut body).await.unwrap()).await;
        assert!(matches!(
            items.last(),
            Some(Ok(TokenChunk::Complete { .. }))
        ));
        assert_eq!(d.request_count(), 1);
        let dreq = d.request(0);
        assert_eq!(dreq.request_id, format!("req-{i}"));
        assert_eq!(dreq.data_parallel_rank, None);
        assert_eq!(kv(&dreq)["remote_engine_id"], "eng-p");
        assert_eq!(kv(&dreq)["transfer_id"], kv(&p.request(i))["transfer_id"]);
    }
}

/// `dispatch_vllm_mooncake` for one pair, under a pair policy with the KV
/// wait limit given, pulling after prefill when `pull`.
async fn dispatch_with_kv_wait(
    prefill: &Arc<dyn Worker>,
    decode: &Arc<dyn Worker>,
    stream: bool,
    kv_wait: Duration,
    pull: bool,
) -> Result<TokenHandle, EngineError> {
    let policy = PushPairPolicy {
        kv_wait: Some(kv_wait),
        abort_released_prefill: false,
    };
    let adapter = VllmAdapter::new(grpc_prefill_info(std::slice::from_ref(prefill)).await)
        .with_pair_policy(policy)
        .with_pull_after_prefill(pull);
    static TOKENIZER: std::sync::LazyLock<MockTokenizer> =
        std::sync::LazyLock::new(MockTokenizer::new);
    let ctx = DispatchContext {
        tokenizer: &*TOKENIZER,
        headers: None,
        model_id: None,
        policies: None,
    };
    super::dispatch_vllm_mooncake(&adapter, prefill, decode, &payload(stream), None, ctx).await
}

/// A streamed decode that has not answered within the KV wait limit after
/// its prefill finished is aborted, and the request fails, pushed or pulled
/// after prefill (decode sent only once prefill finished).
#[tokio::test]
async fn kv_wait_limit_aborts_a_streamed_decode_that_never_answers() {
    for pull in [false, true] {
        let p = spawn_mock(Behavior::Prefill {
            delay_ms: 0,
            finish_reason: "length",
        })
        .await;
        let d = spawn_mock(Behavior::Hang).await;
        let bport = spawn_bootstrap(&[(0, "eng-p")]).await;
        let (pw, dw) = (prefill_worker(&p, bport), decode_worker(&d));

        let dispatched = dispatch_with_kv_wait(&pw, &dw, true, Duration::from_millis(100), pull);
        match tokio::time::timeout(Duration::from_secs(5), dispatched)
            .await
            .unwrap_or_else(|_| panic!("the KV wait limit never fired, pull={pull}"))
        {
            Err(EngineError::DecodeError(m)) => {
                assert!(m.contains("did not answer within"), "{m}")
            }
            Err(other) => panic!("expected the KV wait error, got {other:?}"),
            Ok(_) => panic!("decode never answers"),
        }
        assert!(
            d.aborted("req-1").await,
            "decode must be aborted, pull={pull}"
        );
        assert_eq!(d.request_count(), 1, "pull={pull}");
    }
}

/// A non-streamed decode answers only with its whole reply, so a reply
/// that takes longer than the KV wait limit is not cut.
#[tokio::test]
async fn kv_wait_limit_does_not_cut_a_long_non_streamed_decode() {
    let p = spawn_mock(Behavior::Prefill {
        delay_ms: 0,
        finish_reason: "length",
    })
    .await;
    let d = spawn_mock(Behavior::Decode {
        tokens: vec![5, 6],
        delay_ms: 400,
        then_hang: false,
    })
    .await;
    let bport = spawn_bootstrap(&[(0, "eng-p")]).await;
    let (pw, dw) = (prefill_worker(&p, bport), decode_worker(&d));

    let handle = dispatch_with_kv_wait(&pw, &dw, false, Duration::from_millis(100), false)
        .await
        .expect("a long non-streamed decode must not be cut by the KV wait limit");
    let items = collect(handle).await;
    assert!(
        matches!(items.as_slice(), [Ok(TokenChunk::Complete { token_ids, .. })] if token_ids == &vec![5, 6]),
        "{items:?}"
    );
    assert_eq!(d.abort_count(), 0);
}

/// Ranks 0..3 behind one gRPC endpoint are not pinned (addressing a rank
/// through data_parallel_rank is not yet validated over gRPC): refused at
/// startup. HTTP pins them.
#[tokio::test]
async fn multi_rank_prefill_behind_one_grpc_endpoint_is_refused() {
    let p = spawn_mock(Behavior::Hang).await;
    let ranks = [
        (0, "eng-dp0"),
        (1, "eng-dp1"),
        (2, "eng-dp2"),
        (3, "eng-dp3"),
    ];
    let bport = spawn_bootstrap(&ranks).await;
    let pw = prefill_worker(&p, bport);
    let client = reqwest::Client::new();
    let error = fetch_vllm_prefill_info(std::slice::from_ref(&pw), &client, false)
        .await
        .unwrap_err();
    assert!(error.contains("data_parallel_rank"), "{error}");
    assert!(
        error.contains("one vLLM server per prefill DP rank"),
        "{error}"
    );
    let info = fetch_vllm_prefill_info(std::slice::from_ref(&pw), &client, true)
        .await
        .unwrap();
    assert_eq!(info.engine_ids[pw.url()].len(), 4);
}

#[tokio::test]
async fn prefill_failure_before_decode_answers_fails_and_aborts_decode() {
    let p = spawn_mock(Behavior::PrefillStatus { delay_ms: 20 }).await;
    // Decode waits for KV and never answers.
    let d = spawn_mock(Behavior::Hang).await;
    let bport = spawn_bootstrap(&[(0, "eng-p")]).await;
    let (pw, dw) = (prefill_worker(&p, bport), decode_worker(&d));
    let engine = engine_for(std::slice::from_ref(&pw)).await;

    let error = match dispatch(&engine, &pair(&pw, &dw), &mut payload(true)).await {
        Err(e) => e,
        Ok(_) => panic!("prefill failure must fail the dispatch"),
    };
    match &error {
        EngineError::Prefill(m) => assert!(m.contains("prefill engine failed"), "{m}"),
        other => panic!("expected Prefill, got {other:?}"),
    }
    assert!(d.aborted("req-1").await, "decode must be aborted");
    assert_eq!(p.abort_count(), 0);
}

#[tokio::test]
async fn prefill_refusing_the_request_is_a_client_error() {
    let p = spawn_mock(Behavior::PrefillInvalid).await;
    let d = spawn_mock(Behavior::Hang).await;
    let bport = spawn_bootstrap(&[(0, "eng-p")]).await;
    let (pw, dw) = (prefill_worker(&p, bport), decode_worker(&d));
    let engine = engine_for(std::slice::from_ref(&pw)).await;

    match dispatch(&engine, &pair(&pw, &dw), &mut payload(false)).await {
        Err(EngineError::RequestBuildFailed(m)) => assert!(m.contains("prompt too long"), "{m}"),
        Err(other) => panic!("expected RequestBuildFailed, got {other:?}"),
        Ok(_) => panic!("a refused prefill must fail the dispatch"),
    }
    assert!(d.aborted("req-1").await, "decode must be aborted");
}

#[tokio::test]
async fn prefill_failure_after_decode_answered_fails_the_stream_and_aborts_decode() {
    let p = spawn_mock(Behavior::PrefillStreamError { delay_ms: 50 }).await;
    // Decode answers with one token, then waits.
    let d = spawn_mock(Behavior::Decode {
        tokens: vec![1, 2],
        delay_ms: 0,
        then_hang: true,
    })
    .await;
    let bport = spawn_bootstrap(&[(0, "eng-p")]).await;
    let (pw, dw) = (prefill_worker(&p, bport), decode_worker(&d));
    let engine = engine_for(std::slice::from_ref(&pw)).await;

    let items = collect(
        dispatch(&engine, &pair(&pw, &dw), &mut payload(true))
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(partial_ids(&items), vec![1]);
    match items.last().unwrap() {
        Err(EngineError::Prefill(m)) => assert!(m.contains("prefill died"), "{m}"),
        other => panic!("expected a prefill error, got {other:?}"),
    }
    assert!(d.aborted("req-1").await, "decode must be aborted");
}

#[tokio::test]
async fn prefill_that_is_not_length_capped_fails_the_pair() {
    let p = spawn_mock(Behavior::Prefill {
        delay_ms: 30,
        finish_reason: "stop",
    })
    .await;
    let d = spawn_mock(Behavior::Decode {
        tokens: vec![1, 2],
        delay_ms: 0,
        then_hang: true,
    })
    .await;
    let bport = spawn_bootstrap(&[(0, "eng-p")]).await;
    let (pw, dw) = (prefill_worker(&p, bport), decode_worker(&d));
    let engine = engine_for(std::slice::from_ref(&pw)).await;

    let items = collect(
        dispatch(&engine, &pair(&pw, &dw), &mut payload(true))
            .await
            .unwrap(),
    )
    .await;
    match items.last().unwrap() {
        Err(EngineError::Prefill(m)) => assert!(m.contains("length cap"), "{m}"),
        other => panic!("expected a prefill error, got {other:?}"),
    }
    assert!(d.aborted("req-1").await);
}

/// A decode that fails leaves its prefill to finish: aborting a prefill whose
/// KV decode may be pulling parks a Mooncake sender task on the producer
/// (`vllm_pd` module docs).
#[tokio::test]
async fn decode_failure_fails_and_releases_the_running_prefill() {
    let p = spawn_mock(Behavior::Prefill {
        delay_ms: 150,
        finish_reason: "length",
    })
    .await;
    let d = spawn_mock(Behavior::DecodeStatus { delay_ms: 20 }).await;
    let bport = spawn_bootstrap(&[(0, "eng-p")]).await;
    let (pw, dw) = (prefill_worker(&p, bport), decode_worker(&d));
    let engine = engine_for(std::slice::from_ref(&pw)).await;

    match dispatch(&engine, &pair(&pw, &dw), &mut payload(false)).await {
        Err(EngineError::DecodeError(m)) => assert!(m.contains("decode engine failed"), "{m}"),
        Err(other) => panic!("expected DecodeError, got {other:?}"),
        Ok(_) => panic!("decode failure must fail the dispatch"),
    }
    // Decode's failure is not held up by the prefill still running.
    assert_eq!(pw.load(), 1, "the released prefill still runs");
    wait_until(|| pw.load() == 0).await;
    assert_eq!(p.abort_count(), 0, "a released prefill is not aborted");
}

/// Under a pair policy that aborts (`ATOMESH_VLLM_PD_ABORT_RELEASED_PREFILL=1`),
/// a decode that fails aborts its running prefill instead.
#[tokio::test]
async fn decode_failure_aborts_the_running_prefill_when_the_policy_says_so() {
    let p = spawn_mock(Behavior::Prefill {
        delay_ms: 2000,
        finish_reason: "length",
    })
    .await;
    let d = spawn_mock(Behavior::DecodeStatus { delay_ms: 20 }).await;
    let bport = spawn_bootstrap(&[(0, "eng-p")]).await;
    let (pw, dw) = (prefill_worker(&p, bport), decode_worker(&d));
    let policy = PushPairPolicy {
        abort_released_prefill: true,
        kv_wait: None,
    };
    let adapter = VllmAdapter::new(grpc_prefill_info(std::slice::from_ref(&pw)).await)
        .with_pair_policy(policy);
    let engine = GrpcEngine::with_pairs(PairMode::VllmMooncake(Arc::new(adapter)));

    match dispatch(&engine, &pair(&pw, &dw), &mut payload(false)).await {
        Err(EngineError::DecodeError(_)) => {}
        Err(other) => panic!("expected DecodeError, got {other:?}"),
        Ok(_) => panic!("decode failure must fail the dispatch"),
    }
    assert!(p.aborted("req-1").await, "the prefill must be aborted");
    wait_until(|| pw.load() == 0).await;
}

/// A decode the router cannot connect to (its connection went away and it no
/// longer accepts one) never got the request, so nothing will pull P's KV:
/// P is aborted at once, under the default policy too, which releases a P
/// whose decode may have the request.
#[tokio::test]
async fn decode_that_refuses_the_connection_aborts_the_running_prefill_under_any_policy() {
    let p = spawn_mock(Behavior::Prefill {
        delay_ms: 5000,
        finish_reason: "length",
    })
    .await;
    let d = spawn_mock(Behavior::Hang).await;
    let proxy = Proxy::spawn(&d.url).await;
    let bport = spawn_bootstrap(&[(0, "eng-p")]).await;
    let pw = prefill_worker(&p, bport);
    let dw = grpc_worker(&proxy.url, WorkerType::Decode);
    let engine = engine_for(std::slice::from_ref(&pw)).await;
    // The worker's decode client is had (connected), then decode goes away.
    super::vllm_client(&dw, "decode").await.unwrap();
    proxy.close();
    tokio::time::sleep(Duration::from_millis(200)).await;

    match dispatch(&engine, &pair(&pw, &dw), &mut payload(true)).await {
        Err(EngineError::DecodeError(m)) => assert!(m.contains("connection"), "{m}"),
        Err(other) => panic!("expected DecodeError, got {other:?}"),
        Ok(_) => panic!("a decode that cannot be reached must fail the dispatch"),
    }
    // Released, P would hold its load for its whole 5 s.
    tokio::time::timeout(Duration::from_secs(2), async {
        while pw.load() != 0 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the prefill was not aborted");
    if p.request_count() == 1 {
        assert!(p.aborted("req-1").await, "the prefill must be aborted");
    }
}

/// A decode that refuses the request (`InvalidArgument`, as for sampling
/// parameters vLLM rejects) never admitted it, and a vLLM gRPC servicer
/// sends prefill no rejection notice: nothing will pull P's KV, so P is
/// aborted under the default policy too, which releases a P whose decode
/// may have the request.
#[tokio::test]
async fn decode_refusing_the_request_aborts_the_running_prefill_under_any_policy() {
    let p = spawn_mock(Behavior::Prefill {
        delay_ms: 5000,
        finish_reason: "length",
    })
    .await;
    let d = spawn_mock(Behavior::DecodeRefused { delay_ms: 50 }).await;
    let bport = spawn_bootstrap(&[(0, "eng-p")]).await;
    let (pw, dw) = (prefill_worker(&p, bport), decode_worker(&d));
    let engine = engine_for(std::slice::from_ref(&pw)).await;

    match dispatch(&engine, &pair(&pw, &dw), &mut payload(false)).await {
        Err(EngineError::RequestBuildFailed(m)) => assert!(m.contains("refused"), "{m}"),
        Err(other) => panic!("expected RequestBuildFailed, got {other:?}"),
        Ok(_) => panic!("a refused decode must fail the dispatch"),
    }
    assert!(p.aborted("req-1").await, "the prefill must be aborted");
    tokio::time::timeout(Duration::from_secs(2), async {
        while pw.load() != 0 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the prefill still holds its load");
}

/// A decode that answers `Unavailable` itself (vLLM's admission control
/// refusing the request, e.g. a full queue) never admitted it either: P is
/// aborted under the default policy too.
#[tokio::test]
async fn decode_unavailable_before_admission_aborts_the_running_prefill_under_any_policy() {
    let p = spawn_mock(Behavior::Prefill {
        delay_ms: 5000,
        finish_reason: "length",
    })
    .await;
    let d = spawn_mock(Behavior::DecodeUnavailable { delay_ms: 50 }).await;
    let bport = spawn_bootstrap(&[(0, "eng-p")]).await;
    let (pw, dw) = (prefill_worker(&p, bport), decode_worker(&d));
    let engine = engine_for(std::slice::from_ref(&pw)).await;

    match dispatch(&engine, &pair(&pw, &dw), &mut payload(false)).await {
        Err(EngineError::DecodeError(m)) => assert!(m.contains("overloaded"), "{m}"),
        Err(other) => panic!("expected DecodeError, got {other:?}"),
        Ok(_) => panic!("a refused decode must fail the dispatch"),
    }
    assert!(p.aborted("req-1").await, "the prefill must be aborted");
    tokio::time::timeout(Duration::from_secs(2), async {
        while pw.load() != 0 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the prefill still holds its load");
}

/// Only a status the worker sent counts as a refusal before admission: the
/// same `Unavailable` or `InvalidArgument` carrying a transport error as its
/// source came from the connection (a keep-alive timeout, a reset), after
/// which decode may have the request, so its prefill follows the policy.
#[test]
fn only_the_workers_own_refusal_counts_as_never_admitted() {
    for code in [tonic::Code::Unavailable, tonic::Code::InvalidArgument] {
        let answered = Status::new(code, "refused");
        assert!(super::decode_never_admitted(&answered), "{code:?}");
        let mut lost = Status::new(code, "connection lost");
        lost.set_source(Arc::new(std::io::Error::other("keep-alive timed out")));
        assert!(
            !super::decode_never_admitted(&lost),
            "{code:?} from the connection"
        );
    }
    assert!(!super::decode_never_admitted(&Status::internal(
        "failed after admission"
    )));
}

/// A decode whose client cannot be had (nothing listens there) fails the
/// pair before prefill is sent.
#[tokio::test]
async fn decode_without_a_client_fails_the_pair_before_prefill_is_sent() {
    let p = spawn_mock(Behavior::Prefill {
        delay_ms: 0,
        finish_reason: "length",
    })
    .await;
    let bport = spawn_bootstrap(&[(0, "eng-p")]).await;
    let closed = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap()
        .local_addr()
        .unwrap();
    let pw = prefill_worker(&p, bport);
    let dw = grpc_worker(&format!("grpc://{closed}"), WorkerType::Decode);
    let engine = engine_for(std::slice::from_ref(&pw)).await;

    match dispatch(&engine, &pair(&pw, &dw), &mut payload(true)).await {
        Err(EngineError::ConnectionAcquireFailed(url)) => {
            assert!(url.contains(&closed.to_string()))
        }
        Err(other) => panic!("expected ConnectionAcquireFailed, got {other:?}"),
        Ok(_) => panic!("a decode without a client must fail the dispatch"),
    }
    assert_eq!(p.request_count(), 0, "prefill must not be sent");
    assert_eq!((pw.load(), dw.load()), (0, 0));
}

/// A vLLM pair's decode carries the plan's prompt tokens (the decode charge
/// every P/D pair takes) until its reply ends; P's load ends with P.
#[tokio::test]
async fn vllm_pair_charges_decode_the_prompt_until_its_reply_ends() {
    let p = spawn_mock(Behavior::Prefill {
        delay_ms: 0,
        finish_reason: "length",
    })
    .await;
    let d = spawn_mock(Behavior::Decode {
        tokens: vec![1, 2],
        delay_ms: 0,
        then_hang: true,
    })
    .await;
    let bport = spawn_bootstrap(&[(0, "eng-p")]).await;
    let (pw, dw) = (prefill_worker(&p, bport), decode_worker(&d));
    let engine = engine_for(std::slice::from_ref(&pw)).await;
    let plan = match pair(&pw, &dw) {
        PlacementPlan::Pair {
            prefill,
            decode,
            prefill_policy,
            decode_policy,
            ..
        } => PlacementPlan::Pair {
            prefill,
            decode,
            prefill_policy,
            decode_policy,
            prefill_tokens: 3,
            decode_tokens: Some(3),
        },
        single => single,
    };

    let mut handle = dispatch(&engine, &plan, &mut payload(true)).await.unwrap();
    assert!(matches!(
        handle.next().await,
        Some(Ok(TokenChunk::Partial { .. }))
    ));
    wait_until(|| pw.load() == 0).await;
    assert_eq!(pw.prefill_tokens(), 0);
    assert_eq!((dw.load(), dw.decode_kv_tokens()), (1, 3));
    drop(handle);
    wait_until(|| dw.load() == 0).await;
    assert_eq!(dw.decode_kv_tokens(), 0);
}

/// The client going away mid-reply aborts decode and releases prefill.
#[tokio::test]
async fn client_cancel_aborts_decode_and_releases_prefill() {
    // Prefill still running; decode streamed a token and waits.
    let p = spawn_mock(Behavior::Prefill {
        delay_ms: 150,
        finish_reason: "length",
    })
    .await;
    let d = spawn_mock(Behavior::Decode {
        tokens: vec![1, 2],
        delay_ms: 0,
        then_hang: true,
    })
    .await;
    let bport = spawn_bootstrap(&[(0, "eng-p")]).await;
    let (pw, dw) = (prefill_worker(&p, bport), decode_worker(&d));
    let engine = engine_for(std::slice::from_ref(&pw)).await;

    let mut handle = dispatch(&engine, &pair(&pw, &dw), &mut payload(true))
        .await
        .unwrap();
    assert!(matches!(
        handle.next().await,
        Some(Ok(TokenChunk::Partial { .. }))
    ));
    drop(handle);
    assert!(d.aborted("req-1").await, "decode must be aborted");
    wait_until(|| pw.load() == 0).await;
    assert_eq!(p.abort_count(), 0, "a released prefill is not aborted");
}

/// The client going away before decode answers (the dispatch dropped while
/// decode waits for its KV) aborts decode and releases prefill.
#[tokio::test]
async fn client_cancel_before_decode_answers_aborts_decode_and_releases_prefill() {
    let p = spawn_mock(Behavior::Prefill {
        delay_ms: 150,
        finish_reason: "length",
    })
    .await;
    let d = spawn_mock(Behavior::Hang).await;
    let bport = spawn_bootstrap(&[(0, "eng-p")]).await;
    let (pw, dw) = (prefill_worker(&p, bport), decode_worker(&d));
    let engine = engine_for(std::slice::from_ref(&pw)).await;

    let plan = pair(&pw, &dw);
    let mut payload = payload(false);
    let mut dispatched = Box::pin(dispatch(&engine, &plan, &mut payload));
    tokio::select! {
        _ = &mut dispatched => panic!("decode never answers"),
        () = wait_until(|| d.request_count() == 1 && p.request_count() == 1) => {}
    }
    // The client went away: the dispatch is dropped with it.
    drop(dispatched);
    assert!(d.aborted("req-1").await, "decode must be aborted");
    wait_until(|| pw.load() == 0).await;
    assert_eq!(p.abort_count(), 0, "a released prefill is not aborted");
}

/// A prefill leg the pair no longer needs is aborted on drop exactly when
/// `ATOMESH_VLLM_PD_ABORT_RELEASED_PREFILL` asks for it, however the pair
/// ended: here the leg is simply dropped while P still works on it.
#[tokio::test]
async fn dropped_prefill_leg_is_aborted_only_when_so_configured() {
    for abort_on_release in [false, true] {
        let p = spawn_mock(Behavior::Hang).await;
        let client = VllmEngineClient::connect_with(&p.url, 1).await.unwrap();
        let req = to_vllm_prefill_leg(&payload(false), &json!({}), None);
        let request_id = req.request_id.clone();
        let leg = super::PrefillTask::spawn(
            super::VllmCall::new(client, req),
            p.url.clone(),
            None,
            request_id.clone(),
            abort_on_release,
            crate::core::placement::backend::RELEASED_PREFILL_DEADLINE,
        );
        wait_until(|| p.request_count() == 1).await;
        drop(leg);
        assert_eq!(
            p.aborted(&request_id).await,
            abort_on_release,
            "abort_on_release = {abort_on_release}"
        );
    }
}

/// A released leg whose worker never answers is aborted once its release
/// deadline passes (`RELEASED_PREFILL_DEADLINE` in production, a short one
/// here), and P's load ends then.
#[tokio::test]
async fn released_prefill_leg_is_aborted_at_its_deadline() {
    let p = spawn_mock(Behavior::Hang).await;
    let pw = prefill_worker(&p, 1);
    let client = VllmEngineClient::connect_with(&p.url, 1).await.unwrap();
    let req = to_vllm_prefill_leg(&payload(false), &json!({}), None);
    let request_id = req.request_id.clone();
    let load = crate::core::WorkerLoadGuard::new(pw.clone(), None);
    let leg = super::PrefillTask::spawn(
        super::VllmCall::new(client, req),
        p.url.clone(),
        Some(load),
        request_id.clone(),
        false,
        Duration::from_millis(400),
    );
    wait_until(|| p.request_count() == 1).await;
    // Released: it keeps running, and P keeps its load, until the deadline.
    drop(leg);
    tokio::time::sleep(Duration::from_millis(150)).await;
    assert_eq!(
        (p.abort_count(), pw.load()),
        (0, 1),
        "released before the deadline"
    );
    assert!(p.aborted(&request_id).await, "not aborted at the deadline");
    wait_until(|| pw.load() == 0).await;
}

/// The prefill reply is read as soon as it comes, while decode still waits
/// for the KV: P's load ends with it, and nothing of it waits unread in h2.
#[tokio::test]
async fn prefill_reply_is_read_while_decode_waits_for_kv() {
    let p = spawn_mock(Behavior::Prefill {
        delay_ms: 0,
        finish_reason: "length",
    })
    .await;
    let d = spawn_mock(Behavior::Decode {
        tokens: vec![1],
        delay_ms: 400,
        then_hang: false,
    })
    .await;
    let bport = spawn_bootstrap(&[(0, "eng-p")]).await;
    let (pw, dw) = (prefill_worker(&p, bport), decode_worker(&d));
    let engine = engine_for(std::slice::from_ref(&pw)).await;

    let plan = pair(&pw, &dw);
    let mut body = payload(false);
    let (handle, ()) = tokio::join!(dispatch(&engine, &plan, &mut body), async {
        wait_until(|| p.request_count() == 1).await;
        // Decode has not answered yet.
        wait_until(|| pw.load() == 0).await;
        assert_eq!(dw.load(), 1);
    });
    let items = collect(handle.unwrap()).await;
    assert!(matches!(
        items.last(),
        Some(Ok(TokenChunk::Complete { .. }))
    ));
    assert_eq!((p.abort_count(), d.abort_count()), (0, 0));
}

/// The prefill connection going away mid-call (as when h2 sends GOAWAY)
/// fails the pair at once and aborts decode, which would otherwise wait for
/// KV; the next pair reconnects.
#[tokio::test]
async fn prefill_connection_lost_fails_fast_aborts_decode_and_reconnects() {
    let p = spawn_mock(Behavior::Hang).await;
    let proxy = Proxy::spawn(&p.url).await;
    let d = spawn_mock(Behavior::Hang).await;
    let bport = spawn_bootstrap(&[(0, "eng-p")]).await;
    let pw = grpc_worker(
        &proxy.url,
        WorkerType::Prefill {
            bootstrap_port: Some(bport),
        },
    );
    let dw = decode_worker(&d);
    let engine = engine_for(std::slice::from_ref(&pw)).await;

    let plan = pair(&pw, &dw);
    let mut body = payload(true);
    let (result, ()) = tokio::join!(dispatch(&engine, &plan, &mut body), async {
        wait_until(|| p.request_count() == 1 && d.request_count() == 1).await;
        proxy.cut();
    });
    match result {
        Err(EngineError::Prefill(m)) => assert!(m.contains("connection"), "{m}"),
        Err(other) => panic!("expected a prefill error, got {other:?}"),
        Ok(_) => panic!("a lost prefill connection must fail the pair"),
    }
    assert!(d.aborted("req-1").await, "decode must be aborted");

    // The worker's client dials again for the next pair.
    let mut body = payload(true);
    body.request_id = "req-2".into();
    let (result, ()) = tokio::join!(
        tokio::time::timeout(Duration::from_secs(5), dispatch(&engine, &plan, &mut body)),
        async {
            wait_until(|| p.request_count() == 2).await;
            proxy.cut();
        }
    );
    assert!(
        matches!(result, Ok(Err(EngineError::Prefill(_)))),
        "the second pair reached prefill over a new connection"
    );
}

/// Decode streams of many small chunks the router does not read for a while
/// (a slow client) do not exhaust h2's small-frame budget (`GOAWAY
/// ENHANCE_YOUR_CALM too_many_data_frames`), with the client's windows; with
/// smg-grpc-client 1.0.0's adaptive window they do.
#[tokio::test]
async fn unread_small_frames_do_not_close_the_connection() {
    let d = spawn_mock(Behavior::SmallChunks { count: 400 }).await;
    let read_late = |client: VllmEngineClient| async move {
        let mut req = to_vllm_prefill_leg(&payload(true), &json!({}), None);
        req.stream = true;
        let mut stream = client.generate(req).await?;
        // Leave the chunks unread in h2 while the worker sends them all.
        tokio::time::sleep(Duration::from_millis(700)).await;
        let mut chunks = 0;
        while let Some(item) = stream.next().await {
            item?;
            chunks += 1;
        }
        stream.mark_completed();
        Ok::<_, Status>(chunks)
    };

    let client = VllmEngineClient::connect_with(&d.url, 1).await.unwrap();
    assert_eq!(read_late(client).await.unwrap(), 401);

    // smg-grpc-client 1.0.0's channel: adaptive window on, which resets the
    // windows to 64 KiB, so the budget is ~32 KiB for the whole connection.
    let old = tonic::transport::Channel::from_shared(d.url.replace("grpc://", "http://"))
        .unwrap()
        .http2_adaptive_window(true)
        .initial_stream_window_size(Some(16 * 1024 * 1024))
        .initial_connection_window_size(Some(32 * 1024 * 1024))
        .connect()
        .await
        .unwrap();
    let error = read_late(VllmEngineClient::from_channels(vec![old]))
        .await
        .unwrap_err();
    assert!(is_transport_failure(&error), "{error:?}");
    assert!(
        format!("{error:?}").contains("too_many_data_frames"),
        "{error:?}"
    );
}

/// Calls go to the client's connections in turn.
#[tokio::test]
async fn calls_spread_over_the_workers_connections() {
    let d = spawn_mock(Behavior::Decode {
        tokens: vec![1],
        delay_ms: 0,
        then_hang: false,
    })
    .await;
    let proxy = Proxy::spawn(&d.url).await;
    let client = VllmEngineClient::connect_with(&proxy.url, 3).await.unwrap();
    assert_eq!(client.connections(), 3);
    // One connection is dialled up front, the others on their first call.
    wait_until(|| proxy.accepted() == 1).await;
    for _ in 0..6 {
        let mut stream = client
            .generate(to_vllm_prefill_leg(&payload(false), &json!({}), None))
            .await
            .unwrap();
        // The mock keeps the call open after its one Complete.
        assert!(stream.next().await.unwrap().is_ok());
        stream.mark_completed();
    }
    // Each connection carried calls; no more than the client's three.
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(proxy.accepted(), 3);
}

/// A single (non-P/D) vLLM stream also gets its Complete accumulated.
#[tokio::test]
async fn single_vllm_stream_complete_carries_the_whole_output() {
    let w = spawn_mock(Behavior::Decode {
        tokens: vec![3, 4, 5],
        delay_ms: 0,
        then_hang: false,
    })
    .await;
    let worker = grpc_worker(&w.url, WorkerType::Regular);
    let plan = PlacementPlan::Single {
        worker,
        policy_name: "test",
        prefill_tokens: 0,
    };
    let items = collect(
        dispatch(&GrpcEngine::new(), &plan, &mut payload(true))
            .await
            .unwrap(),
    )
    .await;
    match items.last().unwrap() {
        Ok(TokenChunk::Complete {
            token_ids, usage, ..
        }) => {
            assert_eq!(token_ids, &vec![3, 4, 5]);
            assert_eq!(usage.completion_tokens, 3);
        }
        other => panic!("expected Complete, got {other:?}"),
    }
}

/// A single (non-P/D) vLLM worker is not sent a request for several
/// completions either: its stream is read as one choice.
#[tokio::test]
async fn single_vllm_worker_refuses_several_completions_before_dispatch() {
    let w = spawn_mock(Behavior::Decode {
        tokens: vec![3],
        delay_ms: 0,
        then_hang: false,
    })
    .await;
    let worker = grpc_worker(&w.url, WorkerType::Regular);
    let plan = PlacementPlan::Single {
        worker,
        policy_name: "test",
        prefill_tokens: 0,
    };
    let mut several = payload(true);
    several.sampling.n = 2;
    match dispatch(&GrpcEngine::new(), &plan, &mut several).await {
        Err(EngineError::RequestBuildFailed(message)) => {
            assert!(message.contains("not n = 2"), "{message}")
        }
        Err(other) => panic!("expected a refusal, got {other:?}"),
        Ok(_) => panic!("several completions were sent"),
    }
    assert_eq!(w.request_count(), 0);
}

/// A vLLM Mooncake pair counts both its legs as sent, as every other pair
/// does (`route_trace::record_dispatch`).
/// A policy that records the dispatch hooks it is told of, by worker URL.
#[derive(Debug, Default)]
struct Hooks {
    told: Mutex<Vec<(&'static str, String)>>,
}

impl Hooks {
    fn told(&self) -> Vec<(&'static str, String)> {
        self.told.lock().unwrap().clone()
    }
}

#[async_trait::async_trait]
impl crate::policies::LoadBalancingPolicy for Hooks {
    async fn select_with_decision(
        &self,
        workers: &[Arc<dyn Worker>],
        _info: &crate::policies::SelectWorkerInfo<'_>,
    ) -> (Option<usize>, crate::policies::RouteDecision) {
        (
            (!workers.is_empty()).then_some(0),
            crate::policies::RouteDecision::branch("hooks"),
        )
    }

    fn on_dispatch(
        &self,
        _pool: &'static str,
        _headers: Option<&http::HeaderMap>,
        worker: &Arc<dyn Worker>,
    ) {
        self.told
            .lock()
            .unwrap()
            .push(("sent", worker.url().to_string()));
    }

    fn on_dispatch_failed(&self, _headers: Option<&http::HeaderMap>, worker: &Arc<dyn Worker>) {
        self.told
            .lock()
            .unwrap()
            .push(("failed", worker.url().to_string()));
    }

    fn name(&self) -> &'static str {
        "hooks"
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// Each leg's policy is told as the leg goes out, and of a leg that fails
/// the pair before it answers, as over HTTP (#4370): a prefill that fails
/// before its Complete, a decode whose call ends with a server's status. A
/// leg the request's own error refused (`InvalidArgument`) is not a failure.
#[tokio::test]
async fn a_vllm_pair_tells_each_leg_s_policy_of_its_send_and_its_failure() {
    use crate::core::placement::test_support::MockPolicySource;

    static TOKENIZER: std::sync::LazyLock<MockTokenizer> =
        std::sync::LazyLock::new(MockTokenizer::new);
    let prefill_ok = || Behavior::Prefill {
        delay_ms: 0,
        finish_reason: "length",
    };
    let decode_ok = || Behavior::Decode {
        tokens: vec![7, 8],
        delay_ms: 20,
        then_hang: false,
    };
    let cases = [
        ("both answer", prefill_ok(), decode_ok(), false, false),
        (
            "prefill fails before its Complete",
            Behavior::PrefillStatus { delay_ms: 20 },
            Behavior::Hang,
            true,
            false,
        ),
        (
            "decode fails with a server's status",
            prefill_ok(),
            Behavior::DecodeStatus { delay_ms: 20 },
            false,
            true,
        ),
        (
            "decode refuses the request",
            prefill_ok(),
            Behavior::DecodeRefused { delay_ms: 20 },
            false,
            false,
        ),
    ];
    for (case, prefill_behavior, decode_behavior, prefill_failed, decode_failed) in cases {
        let p = spawn_mock(prefill_behavior).await;
        let d = spawn_mock(decode_behavior).await;
        let bport = spawn_bootstrap(&[(0, "eng-p")]).await;
        let (pw, dw) = (prefill_worker(&p, bport), decode_worker(&d));
        let engine = engine_for(std::slice::from_ref(&pw)).await;
        let (prefill_hooks, decode_hooks) =
            (Arc::new(Hooks::default()), Arc::new(Hooks::default()));
        let policies = MockPolicySource::new()
            .with_prefill(prefill_hooks.clone())
            .with_decode(decode_hooks.clone());
        let plan = pair(&pw, &dw);
        let ctx = DispatchContext {
            tokenizer: &*TOKENIZER,
            headers: None,
            model_id: None,
            policies: Some(&policies),
        };
        let mut payload = payload(false);
        let result = engine
            .dispatch(&plan, PlanLoads::reserve(&plan, None), &mut payload, ctx)
            .await;
        if let Ok(handle) = result {
            collect(handle).await;
        }
        let told = |failed: bool, url: &str| {
            let mut expected = vec![("sent", url.to_string())];
            if failed {
                expected.push(("failed", url.to_string()));
            }
            expected
        };
        assert_eq!(
            prefill_hooks.told(),
            told(prefill_failed, pw.url()),
            "{case}: prefill"
        );
        assert_eq!(
            decode_hooks.told(),
            told(decode_failed, dw.url()),
            "{case}: decode"
        );
    }
}

/// Pulling after prefill, a prefill that fails before D's leg is sent is told to its
/// policy as on the push path; D's policy hears nothing, as D was never sent.
#[tokio::test]
async fn pulling_after_prefill_a_failed_prefill_is_told_to_its_policy() {
    use crate::core::placement::test_support::MockPolicySource;

    let p = spawn_mock(Behavior::PrefillStatus { delay_ms: 20 }).await;
    let d = spawn_mock(Behavior::Hang).await;
    let bport = spawn_bootstrap(&[(0, "eng-p")]).await;
    let (pw, dw) = (prefill_worker(&p, bport), decode_worker(&d));
    let engine = engine_pulling_after_prefill(std::slice::from_ref(&pw)).await;
    let (prefill_hooks, decode_hooks) = (Arc::new(Hooks::default()), Arc::new(Hooks::default()));
    let policies = MockPolicySource::new()
        .with_prefill(prefill_hooks.clone())
        .with_decode(decode_hooks.clone());
    let plan = pair(&pw, &dw);
    let tokenizer = MockTokenizer::new();
    let ctx = DispatchContext {
        tokenizer: &tokenizer,
        headers: None,
        model_id: None,
        policies: Some(&policies),
    };
    let result = engine
        .dispatch(
            &plan,
            PlanLoads::reserve(&plan, None),
            &mut payload(true),
            ctx,
        )
        .await;
    assert!(result.is_err());
    assert_eq!(
        prefill_hooks.told(),
        vec![
            ("sent", pw.url().to_string()),
            ("failed", pw.url().to_string())
        ]
    );
    assert_eq!(decode_hooks.told(), Vec::new());
    assert_eq!(d.request_count(), 0);
}

#[tokio::test]
async fn a_vllm_pair_counts_both_legs_as_sent() {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _recorder = metrics::set_default_local_recorder(&recorder);
    let p = spawn_mock(Behavior::Prefill {
        delay_ms: 0,
        finish_reason: "length",
    })
    .await;
    let d = spawn_mock(Behavior::Decode {
        tokens: vec![5, 6],
        delay_ms: 0,
        then_hang: false,
    })
    .await;
    let bport = spawn_bootstrap(&[(0, "eng-p")]).await;
    let workers = [prefill_worker(&p, bport), decode_worker(&d)];
    let (router, _) = router_over(BackendType::Vllm, &workers).await;
    let router = router.expect("a vLLM gRPC P/D router");
    let body = json!({"input_ids": [11, 12, 13], "sampling_params": {"max_new_tokens": 8}});
    let body: GenerateBody = serde_json::from_value(body).unwrap();
    let response = router.route_generate(None, &body, Some("m")).await;
    assert_eq!(response.status(), http::StatusCode::OK);
    axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();

    let rendered = handle.render();
    for (pool, worker) in [("prefill", &workers[0]), ("decode", &workers[1])] {
        let labels = format!(
            r#"pool="{pool}",worker="{}",dp_rank="none""#,
            worker.base_url()
        );
        let line = format!("mesh_selected_dp_rank_total{{{labels}}} 1");
        assert!(rendered.contains(&line), "{line}\n{rendered}");
    }
}

// ------------------------------------------------------------ router wiring

/// The gRPC P/D router of model "m" over `workers`, with `backend`, as
/// `GrpcPDRouter::new` builds it.
async fn router_over(
    backend: BackendType,
    workers: &[Arc<dyn Worker>],
) -> (
    Result<GrpcPDRouter, String>,
    Arc<crate::app_context::AppContext>,
) {
    let config = RouterConfig {
        backend,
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
    let round_robin = Arc::new(RoundRobinPolicy::new());
    context.policy_registry.set_prefill_policy(round_robin);
    (GrpcPDRouter::new(&context).await, context)
}

fn refusal(router: Result<GrpcPDRouter, String>) -> String {
    match router {
        Ok(_) => panic!("the router was built"),
        Err(error) => error,
    }
}

/// `--backend vllm` with gRPC vLLM workers: the router reads the prefill's
/// bootstrap `/query` and sends a pair down the Mooncake path, prefill and
/// decode each with their `kv_transfer_params`.
#[tokio::test]
async fn backend_vllm_router_sends_grpc_vllm_pairs_as_mooncake_pairs() {
    let p = spawn_mock(Behavior::Prefill {
        delay_ms: 0,
        finish_reason: "length",
    })
    .await;
    let d = spawn_mock(Behavior::Decode {
        tokens: vec![5, 6],
        delay_ms: 0,
        then_hang: false,
    })
    .await;
    let bport = spawn_bootstrap(&[(0, "eng-p")]).await;
    let workers = [prefill_worker(&p, bport), decode_worker(&d)];
    let (router, _) = router_over(BackendType::Vllm, &workers).await;
    let router = router.expect("a vLLM gRPC P/D router");

    let body = json!({"input_ids": [11, 12, 13], "sampling_params": {"max_new_tokens": 8}});
    let body: GenerateBody = serde_json::from_value(body).unwrap();
    let response = router.route_generate(None, &body, Some("m")).await;
    assert_eq!(response.status(), http::StatusCode::OK);
    let (prefill, decode) = (p.request(0), d.request(0));
    assert_eq!(kv(&prefill)["do_remote_decode"], true);
    assert_eq!(kv(&decode)["do_remote_prefill"], true);
    assert_eq!(kv(&decode)["remote_engine_id"], "eng-p");
    assert_eq!(kv(&decode)["transfer_id"], kv(&prefill)["transfer_id"]);
}

/// A vLLM gRPC worker without `--backend vllm` is refused: when the router
/// is built, and when it registers later.
#[tokio::test]
async fn vllm_worker_without_backend_vllm_is_refused() {
    let p = spawn_mock(Behavior::Hang).await;
    let d = spawn_mock(Behavior::Hang).await;
    let workers = [prefill_worker(&p, 1), decode_worker(&d)];
    let error = refusal(router_over(BackendType::Sglang, &workers).await.0);
    assert!(error.contains("only with --backend vllm"), "{error}");

    let (router, context) = router_over(BackendType::Sglang, &[]).await;
    router.expect("a router without workers");
    let late = context.admit_worker(workers[1].as_ref()).unwrap_err();
    assert!(late.contains("only with --backend vllm"), "{late}");
}

/// A non-vLLM gRPC worker under `--backend vllm` is refused: when the router
/// is built, and when it registers later.
#[tokio::test]
async fn non_vllm_worker_under_backend_vllm_is_refused() {
    let p = spawn_mock(Behavior::Hang).await;
    let bport = spawn_bootstrap(&[(0, "eng-p")]).await;
    let sglang_decode: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:1")
            .worker_type(WorkerType::Decode)
            .connection_mode(ConnectionMode::Grpc { port: None })
            .runtime_type(RuntimeType::Sglang)
            .model_id("m")
            .build(),
    );
    let prefill = prefill_worker(&p, bport);
    let workers = [prefill.clone(), sglang_decode.clone()];
    let error = refusal(router_over(BackendType::Vllm, &workers).await.0);
    assert!(
        error.contains("routes vLLM P/D (--backend vllm)"),
        "{error}"
    );

    let (router, context) = router_over(BackendType::Vllm, &[prefill]).await;
    router.expect("a router of one vLLM prefill");
    let late = context.admit_worker(sglang_decode.as_ref()).unwrap_err();
    assert!(late.contains("routes vLLM P/D (--backend vllm)"), "{late}");
}

/// Under `--backend vllm`, a prefill registered after the router started is
/// refused (the pairs' bootstrap data is read at startup only), a later decode
/// is admitted, and the startup pair keeps serving. A late SGLang prefill,
/// which pairs by bootstrap per request, is still admitted.
#[tokio::test]
async fn vllm_prefill_registered_after_startup_is_refused() {
    let p = spawn_mock(Behavior::Prefill {
        delay_ms: 0,
        finish_reason: "length",
    })
    .await;
    let d = spawn_mock(Behavior::Decode {
        tokens: vec![5, 6],
        delay_ms: 0,
        then_hang: false,
    })
    .await;
    let bport = spawn_bootstrap(&[(0, "eng-p")]).await;
    let workers = [prefill_worker(&p, bport), decode_worker(&d)];
    let (router, context) = router_over(BackendType::Vllm, &workers).await;
    let router = router.expect("a vLLM gRPC P/D router");

    let (p2, d2) = (
        spawn_mock(Behavior::Hang).await,
        spawn_mock(Behavior::Hang).await,
    );
    let bport2 = spawn_bootstrap(&[(0, "eng-p2")]).await;
    let late = context.admit_worker(prefill_worker(&p2, bport2).as_ref());
    let late = late.unwrap_err();
    assert!(
        late.contains("registered after the router started"),
        "{late}"
    );
    let late_decode = context.admit_worker(decode_worker(&d2).as_ref());
    late_decode.expect("a vLLM decode registered later");

    let body = json!({"input_ids": [11, 12, 13], "sampling_params": {"max_new_tokens": 8}});
    let body: GenerateBody = serde_json::from_value(body).unwrap();
    let response = router.route_generate(None, &body, Some("m")).await;
    assert_eq!(response.status(), http::StatusCode::OK);
    assert_eq!(kv(&d.request(0))["remote_engine_id"], "eng-p");

    let (router, context) = router_over(BackendType::Sglang, &[]).await;
    router.expect("a router without workers");
    let sglang_prefill: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:1")
            .worker_type(WorkerType::Prefill {
                bootstrap_port: Some(1),
            })
            .connection_mode(ConnectionMode::Grpc { port: None })
            .runtime_type(RuntimeType::Sglang)
            .model_id("m")
            .build(),
    );
    let sglang = context.admit_worker(sglang_prefill.as_ref());
    sglang.expect("an SGLang prefill registered later");
}

/// What neither leg of a vLLM Mooncake pair carries is refused with a 400
/// before either leg is sent: media and a sampling seed (the route's
/// `Capabilities`), on `/generate`, chat and `/v1/completions`, and log
/// probabilities.
#[tokio::test]
async fn inputs_the_legs_do_not_carry_are_refused_before_dispatch() {
    let p = spawn_mock(Behavior::Prefill {
        delay_ms: 0,
        finish_reason: "length",
    })
    .await;
    let d = spawn_mock(Behavior::Decode {
        tokens: vec![5, 6],
        delay_ms: 0,
        then_hang: false,
    })
    .await;
    let bport = spawn_bootstrap(&[(0, "eng-p")]).await;
    let workers = [prefill_worker(&p, bport), decode_worker(&d)];
    let (router, _) = router_over(BackendType::Vllm, &workers).await;
    let router = router.expect("a vLLM gRPC P/D router");
    async fn refusal(response: axum::response::Response) -> String {
        assert_eq!(response.status(), http::StatusCode::BAD_REQUEST);
        let body = axum::body::to_bytes(response.into_body(), 1 << 16).await;
        String::from_utf8_lossy(&body.unwrap()).into_owned()
    }

    let sampling = json!({"max_new_tokens": 8});
    let seeded = json!({"max_new_tokens": 8, "sampling_seed": 7});
    let generates = [
        (
            json!({"image_data": "https://x/cat.png", "sampling_params": sampling}),
            "unsupported_media",
        ),
        (json!({"sampling_params": seeded}), "unsupported_seed"),
        (
            json!({"return_logprob": true, "sampling_params": sampling}),
            "log probabilities",
        ),
    ];
    for (mut body, expected) in generates {
        body["input_ids"] = json!([11, 12, 13]);
        let body: GenerateBody = serde_json::from_value(body).unwrap();
        let body = refusal(router.route_generate(None, &body, Some("m")).await).await;
        assert!(body.contains(expected), "{expected}: {body}");
    }
    let image = json!({"type": "image_url", "image_url": {"url": "https://x/cat.png"}});
    let content = json!([{"type": "text", "text": "hi"}, image]);
    let hi = json!([{"role": "user", "content": "hi"}]);
    let chats = [
        (
            json!({"messages": [{"role": "user", "content": content}]}),
            "unsupported_media",
        ),
        (json!({"messages": hi, "seed": 7}), "unsupported_seed"),
        (
            json!({"messages": hi, "sampling_seed": 7}),
            "unsupported_seed",
        ),
    ];
    for (mut chat, expected) in chats {
        chat["model"] = json!("m");
        // As ingress routes a chat: with its body as sent, where the route keeps it.
        let sent = router.sent_chat_body(&serde_json::to_vec(&chat).unwrap(), Some("m"));
        let chat: ChatCompletionRequest = serde_json::from_value(chat).unwrap();
        let routed = router.route_chat_as_sent(None, &chat, sent.unwrap(), Some("m"));
        let body = refusal(routed.await).await;
        assert!(body.contains(expected), "{expected}: {body}");
    }
    let completion = json!({"model": "m", "prompt": "hi", "max_tokens": 8, "seed": 7});
    let completion: CompletionRequest = serde_json::from_value(completion).unwrap();
    let body = refusal(router.route_completion(None, &completion, Some("m")).await).await;
    assert!(body.contains("unsupported_seed"), "{body}");
    assert_eq!((p.request_count(), d.request_count()), (0, 0));
}

/// A request for several completions (`n` > 1) is refused with a 400 before
/// either leg is sent: decode's output is read as one choice.
#[tokio::test]
async fn several_completions_are_refused_before_dispatch() {
    let p = spawn_mock(Behavior::Prefill {
        delay_ms: 0,
        finish_reason: "length",
    })
    .await;
    let d = spawn_mock(Behavior::Decode {
        tokens: vec![5, 6],
        delay_ms: 0,
        then_hang: false,
    })
    .await;
    let bport = spawn_bootstrap(&[(0, "eng-p")]).await;
    let workers = [prefill_worker(&p, bport), decode_worker(&d)];
    let (router, _) = router_over(BackendType::Vllm, &workers).await;
    let router = router.expect("a vLLM gRPC P/D router");

    let sampling = json!({"max_new_tokens": 8, "n": 2});
    let body = json!({"input_ids": [11, 12, 13], "sampling_params": sampling});
    let body: GenerateBody = serde_json::from_value(body).unwrap();
    let response = router.route_generate(None, &body, Some("m")).await;
    assert_eq!(response.status(), http::StatusCode::BAD_REQUEST);
    assert_eq!((p.request_count(), d.request_count()), (0, 0));
}

async fn engine_pulling_after_prefill(prefills: &[Arc<dyn Worker>]) -> GrpcEngine {
    let adapter = VllmAdapter::new(grpc_prefill_info(prefills).await).with_pull_after_prefill(true);
    GrpcEngine::with_pairs(PairMode::VllmMooncake(Arc::new(adapter)))
}

/// With `pull_after_prefill`, decode gets its request only once prefill
/// finished; without it, beside prefill.
#[tokio::test]
async fn pull_after_prefill_sends_decode_only_once_prefill_finished() {
    for pull in [false, true] {
        let p = spawn_mock(Behavior::Prefill {
            delay_ms: 200,
            finish_reason: "length",
        })
        .await;
        let d = spawn_mock(Behavior::Decode {
            tokens: vec![1, 2],
            delay_ms: 0,
            then_hang: false,
        })
        .await;
        let bport = spawn_bootstrap(&[(0, "eng-p")]).await;
        let (pw, dw) = (prefill_worker(&p, bport), decode_worker(&d));
        let pws = [pw.clone()];
        let engine = if pull {
            engine_pulling_after_prefill(&pws).await
        } else {
            engine_for(&pws).await
        };

        let run = tokio::spawn(async move {
            let handle = dispatch(&engine, &pair(&pw, &dw), &mut payload(true)).await?;
            Ok::<_, EngineError>(collect(handle).await)
        });
        wait_until(|| p.request_count() == 1).await;
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(d.request_count(), usize::from(!pull), "pull={pull}");
        let items = run.await.unwrap().unwrap();
        assert_eq!(partial_ids(&items), vec![1, 2]);
        assert_eq!(d.request_count(), 1);
        assert_eq!(
            kv(&d.request(0))["transfer_id"],
            kv(&p.request(0))["transfer_id"]
        );
        assert_eq!((p.abort_count(), d.abort_count()), (0, 0));
    }
}

/// A client that goes away while prefill runs aborts it: decode was never sent,
/// so nothing will pull its KV.
#[tokio::test]
async fn pull_after_prefill_aborts_prefill_when_the_client_leaves_before_decode() {
    let p = spawn_mock(Behavior::Hang).await;
    let d = spawn_mock(Behavior::Hang).await;
    let bport = spawn_bootstrap(&[(0, "eng-p")]).await;
    let (pw, dw) = (prefill_worker(&p, bport), decode_worker(&d));
    let engine = engine_pulling_after_prefill(std::slice::from_ref(&pw)).await;
    let plan = pair(&pw, &dw);
    let run = tokio::spawn(async move {
        let _ = dispatch(&engine, &plan, &mut payload(true)).await;
    });
    wait_until(|| p.request_count() == 1).await;
    run.abort();
    assert!(p.aborted("req-1").await, "prefill must be aborted");
    wait_until(|| pw.load() == 0).await;
    assert_eq!(d.request_count(), 0);
}

#[tokio::test]
async fn pull_after_prefill_never_sends_decode_after_prefill_failed() {
    let p = spawn_mock(Behavior::PrefillStatus { delay_ms: 20 }).await;
    let d = spawn_mock(Behavior::Hang).await;
    let bport = spawn_bootstrap(&[(0, "eng-p")]).await;
    let (pw, dw) = (prefill_worker(&p, bport), decode_worker(&d));
    let engine = engine_pulling_after_prefill(std::slice::from_ref(&pw)).await;

    match dispatch(&engine, &pair(&pw, &dw), &mut payload(true)).await {
        Err(EngineError::Prefill(m)) => assert!(m.contains("prefill engine failed"), "{m}"),
        Err(other) => panic!("expected Prefill, got {other:?}"),
        Ok(_) => panic!("prefill failure must fail the dispatch"),
    }
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!((d.request_count(), d.abort_count()), (0, 0));
}
