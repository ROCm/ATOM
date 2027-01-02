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
use tonic::{Code, Request, Response, Status};

use crate::config::{BackendType, RouterConfig};
use crate::core::placement::backend::vllm::{fetch_vllm_prefill_info, inject_prefill, VllmAdapter};
use crate::core::placement::backend::PushPairPolicy;
use crate::core::placement::{PlacementPlan, PolicySource};
use crate::core::{BasicWorkerBuilder, ConnectionMode, RuntimeType, Worker, WorkerType};
use crate::policies::{LoadBalancingPolicy, RoundRobinPolicy, RouteDecision, SelectWorkerInfo};
use crate::protocols::chat::ChatCompletionRequest;
use crate::protocols::completion::CompletionRequest;
use crate::protocols::generate::GenerateRequest as GenerateBody;
use crate::routers::grpc::engine::payload_to_proto::to_vllm_prefill_leg;
use crate::routers::grpc::engine::vllm_engine::proto::{
    self, generate_response,
    vllm_engine_server::{VllmEngine, VllmEngineServer},
};
use crate::routers::grpc::engine::vllm_engine::VllmEngineClient;
use crate::routers::grpc::engine::{
    is_transport_failure, DispatchContext, GrpcEngine, PairMode, PlanLoads,
};
use crate::routers::grpc::pd_router::GrpcPDRouter;
use crate::routers::prepare::build_generate_payload;
use crate::routers::prepare::generation_payload::GenerationPayload;
use crate::routers::token_handle::engine_error::EngineError;
use crate::routers::token_handle::token_chunk::{FinishReason, TokenChunk};
use crate::routers::token_handle::token_handle::TokenHandle;
use crate::routers::{test_mocks, RouterTrait};
use crate::tokenizer::{MockTokenizer, TokenizerRegistry};

// ---------------------------------------------------------------- mock worker

/// What a mock worker does with a Generate.
#[derive(Clone)]
enum Behavior {
    /// Prefill: answer (headers and the one `Complete`, with this finish
    /// reason) after the delay in ms, as a Python servicer does for a
    /// non-streamed request.
    Prefill(u64, &'static str),
    /// Answer `code` and `message` after `delay_ms`, before any message:
    /// `Internal` for a failure after admission (as smg-grpc-servicer answers
    /// one), `InvalidArgument` for a request vLLM refuses (its
    /// `SamplingParams` checks), `Unavailable` for its admission control.
    Status(Code, &'static str, u64),
    /// Prefill: headers at once, then an error status in the stream after the
    /// delay in ms.
    PrefillStreamError(u64),
    /// Never answer.
    Hang,
    /// Nothing listens at the worker's address.
    Closed,
    /// Decode: these tokens after the delay in ms, streamed (a chunk per
    /// token, then a `Complete` repeating the last chunk) or in one
    /// `Complete`; if the flag is set, stop after the first chunk and never
    /// finish.
    Decode(Vec<u32>, u64, bool),
    /// Decode: this many one-token chunks, each sent on its own (one small
    /// DATA frame each), then a `Complete`.
    SmallChunks(u32),
}

/// A prefill that finishes by the length cap after `delay_ms`.
fn prefill(delay_ms: u64) -> Behavior {
    Behavior::Prefill(delay_ms, "length")
}

/// A decode that answers `tokens` after `delay_ms` and completes.
fn decode(tokens: &[u32], delay_ms: u64) -> Behavior {
    Behavior::Decode(tokens.to_vec(), delay_ms, false)
}

/// A decode that streams its first token at once, then waits.
fn decode_then_hang() -> Behavior {
    Behavior::Decode(vec![1, 2], 0, true)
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
        let tokenized = |input: &_| match input {
            proto::generate_request::Input::Tokenized(t) => t.input_ids.len() as u32,
            _ => 0,
        };
        let prompt = req.input.as_ref().map_or(0, tokenized);
        let stream = req.stream;
        self.requests.lock().unwrap().push(req);
        let (tx, rx) = mpsc::channel(16);
        let sleep = |ms| tokio::time::sleep(Duration::from_millis(ms));
        match self.behavior.clone() {
            Behavior::Prefill(delay_ms, finish_reason) => {
                sleep(delay_ms).await;
                let reply = complete(vec![7], finish_reason, prompt);
                tx.send(Ok(reply)).await.unwrap();
            }
            Behavior::Status(code, message, delay_ms) => {
                sleep(delay_ms).await;
                return Err(Status::new(code, message));
            }
            Behavior::PrefillStreamError(delay_ms) => {
                tokio::spawn(async move {
                    tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                    let _ = tx.send(Err(Status::internal("prefill died"))).await;
                });
                return Ok(Response::new(Box::pin(ReceiverStream::new(rx))));
            }
            Behavior::Hang | Behavior::Closed => {
                std::future::pending::<()>().await;
            }
            Behavior::Decode(tokens, delay_ms, then_hang) => {
                sleep(delay_ms).await;
                if stream {
                    for (i, id) in tokens.iter().enumerate() {
                        tx.send(Ok(chunk(vec![*id], prompt))).await.unwrap();
                        if then_hang {
                            break;
                        }
                        if i + 1 == tokens.len() {
                            // The servicer's Complete repeats the last delta.
                            let last = complete(vec![*id], "stop", prompt);
                            tx.send(Ok(last)).await.unwrap();
                        }
                    }
                } else {
                    tx.send(Ok(complete(tokens, "stop", prompt))).await.unwrap();
                }
            }
            Behavior::SmallChunks(count) => {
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
        let ids = request.into_inner().request_ids;
        self.aborts.lock().unwrap().extend(ids);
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
    let url = format!("grpc://{}", listener.local_addr().unwrap());
    let (requests, aborts): (Arc<Mutex<Vec<_>>>, Arc<Mutex<Vec<_>>>) = Default::default();
    let handle = Mock {
        url,
        requests: requests.clone(),
        aborts: aborts.clone(),
    };
    if let Behavior::Closed = behavior {
        // The port is let go with the listener: connecting to it is refused.
        return handle;
    }
    let held = Arc::default();
    let mock = MockVllm {
        behavior,
        requests,
        aborts,
        held,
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
    let rank = |(rank, id): &(usize, &str)| {
        let engine = json!({"engine_id": id, "worker_addr": {"0": {"0": "x:1"}}});
        (rank.to_string(), engine)
    };
    let body = Value::Object(ranks.iter().map(rank).collect());
    let query = axum::routing::get(move || std::future::ready(axum::Json(body.clone())));
    let app = axum::Router::new().route("/query", query);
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

/// A prefill worker's type, with its bootstrap port.
fn prefill_at(port: u16) -> WorkerType {
    let bootstrap_port = Some(port);
    WorkerType::Prefill { bootstrap_port }
}

fn prefill_worker(mock: &Mock, bootstrap_port: u16) -> Arc<dyn Worker> {
    grpc_worker(&mock.url, prefill_at(bootstrap_port))
}

fn decode_worker(mock: &Mock) -> Arc<dyn Worker> {
    grpc_worker(&mock.url, WorkerType::Decode)
}

/// The engine pairing `prefills` under the default pair policy or `policy`.
async fn engine_for(prefills: &[Arc<dyn Worker>], policy: Option<PushPairPolicy>) -> GrpcEngine {
    let client = reqwest::Client::new();
    let info = fetch_vllm_prefill_info(prefills, &client, false).await;
    let adapter = VllmAdapter::new(Arc::new(info.unwrap()));
    let adapter = match policy {
        Some(policy) => adapter.with_pair_policy(policy),
        None => adapter,
    };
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

/// `engine.dispatch` with the plan's loads, the mock tokenizer, no headers
/// and `policies` to tell of each leg.
async fn dispatch_told(
    engine: &GrpcEngine,
    plan: &PlacementPlan,
    payload: &mut GenerationPayload,
    policies: Option<&dyn PolicySource>,
) -> Result<TokenHandle, EngineError> {
    static TOKENIZER: std::sync::LazyLock<MockTokenizer> =
        std::sync::LazyLock::new(MockTokenizer::new);
    let (tokenizer, headers, model_id) = (&*TOKENIZER, None, None);
    let ctx = DispatchContext {
        tokenizer,
        headers,
        model_id,
        policies,
    };
    let loads = PlanLoads::reserve(plan, None);
    engine.dispatch(plan, loads, payload, ctx).await
}

async fn dispatch(
    engine: &GrpcEngine,
    plan: &PlacementPlan,
    payload: &mut GenerationPayload,
) -> Result<TokenHandle, EngineError> {
    dispatch_told(engine, plan, payload, None).await
}

/// The client's request: four prompt tokens, a stop string and token, and
/// sampling of its own.
fn payload(stream: bool) -> GenerationPayload {
    let sampling = json!({"temperature": 0.5, "max_new_tokens": 64,
        "stop": ["\n\n"], "stop_token_ids": [99]});
    let ids = vec![11, 12, 13, 14];
    let body = json!({"input_ids": ids, "stream": stream, "sampling_params": sampling});
    let body: GenerateBody = serde_json::from_value(body).unwrap();
    build_generate_payload("req-1".into(), &body, Some("hello".into()), ids)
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

/// `error` is a `kind` of error that says `text`.
fn assert_error(error: &EngineError, kind: &EngineError, text: &str, case: &str) {
    let same = std::mem::discriminant(error) == std::mem::discriminant(kind);
    let says = format!("{error:?}").contains(text);
    assert!(same && says, "{case}: {error:?}");
}

/// A vLLM Mooncake pair over mock workers: P with its bootstrap, D, and an
/// engine pairing them under the default pair policy or `policy`.
struct Pair {
    p: Mock,
    d: Mock,
    pw: Arc<dyn Worker>,
    dw: Arc<dyn Worker>,
    engine: GrpcEngine,
}

impl Pair {
    async fn spawn(p: Behavior, d: Behavior) -> Self {
        Self::under(p, d, None).await
    }

    async fn under(p: Behavior, d: Behavior, policy: Option<PushPairPolicy>) -> Self {
        let (p, d) = (spawn_mock(p).await, spawn_mock(d).await);
        let bport = spawn_bootstrap(&[(0, "eng-p")]).await;
        let (pw, dw) = (prefill_worker(&p, bport), decode_worker(&d));
        let engine = engine_for(std::slice::from_ref(&pw), policy).await;
        Self {
            p,
            d,
            pw,
            dw,
            engine,
        }
    }

    async fn dispatch(&self, stream: bool) -> Result<TokenHandle, EngineError> {
        let plan = pair(&self.pw, &self.dw);
        dispatch(&self.engine, &plan, &mut payload(stream)).await
    }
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
    let pair = Pair::spawn(prefill(20), decode(&[21, 22, 23], 60)).await;
    let items = collect(pair.dispatch(true).await.unwrap()).await;

    let (preq, dreq) = (pair.p.request(0), pair.d.request(0));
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
            "remote_bootstrap_addr": format!("http://127.0.0.1:{}", pair.pw.bootstrap_port().unwrap()),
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
    assert_eq!((pair.p.abort_count(), pair.d.abort_count()), (0, 0));
}

#[tokio::test]
async fn non_streamed_pair_returns_decodes_complete() {
    let pair = Pair::spawn(prefill(0), decode(&[5, 6], 30)).await;
    let items = collect(pair.dispatch(false).await.unwrap()).await;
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
    assert!(!pair.d.request(0).stream);
    assert!(!pair.p.request(0).stream);
}

/// Four prefill DP ranks, one server each (external LB), each with its own
/// bootstrap: decode is told the engine and bootstrap of the prefill it is
/// paired with.
#[tokio::test]
async fn dp_ranks_zero_to_three_pair_decode_with_their_own_engine() {
    let d = spawn_mock(decode(&[1], 0)).await;
    let dw = decode_worker(&d);
    let mut prefills = Vec::new();
    let mut mocks = Vec::new();
    for rank in 0..4 {
        let p = spawn_mock(prefill(0)).await;
        // An external-LB rank server lists its own engine as local rank 0.
        let bport = spawn_bootstrap(&[(0, &format!("eng-dp{rank}"))]).await;
        prefills.push(prefill_worker(&p, bport));
        mocks.push((p, bport));
    }
    let engine = engine_for(&prefills, None).await;
    for (rank, pw) in prefills.iter().enumerate() {
        let handle = dispatch(&engine, &pair(pw, &dw), &mut payload(false)).await;
        let items = collect(handle.unwrap()).await;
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
/// servers): the router lists each as a decode worker; a pair goes to the
/// decode the plan picked, with the prefill's engine and no DP rank (the
/// server is that rank).
#[tokio::test]
async fn decode_rank_servers_each_take_their_own_pairs() {
    let p = spawn_mock(prefill(0)).await;
    let bport = spawn_bootstrap(&[(0, "eng-p")]).await;
    let pw = prefill_worker(&p, bport);
    let engine = engine_for(std::slice::from_ref(&pw), None).await;
    let mut decodes = Vec::new();
    for _ in 0..3 {
        decodes.push(spawn_mock(decode(&[1], 0)).await);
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

/// Under a KV wait limit, a streamed decode that has not answered that long
/// after its prefill finished is aborted and the request fails. A
/// non-streamed decode answers only with its whole reply, so a reply that
/// takes longer than the limit is not cut.
#[tokio::test]
async fn kv_wait_limit_aborts_a_streamed_decode_that_never_answers_only() {
    let limited = PushPairPolicy {
        kv_wait: Some(Duration::from_millis(100)),
        abort_released_prefill: false,
    };
    for stream in [true, false] {
        let d = if stream {
            Behavior::Hang
        } else {
            decode(&[5, 6], 400)
        };
        let pair = Pair::under(prefill(0), d, Some(limited)).await;
        let dispatched = tokio::time::timeout(Duration::from_secs(5), pair.dispatch(stream));
        match dispatched.await.expect("the KV wait limit never fired") {
            Err(error) if stream => {
                let kind = EngineError::DecodeError(String::new());
                assert_error(&error, &kind, "did not answer within", "streamed");
                assert!(pair.d.aborted("req-1").await, "decode must be aborted");
            }
            Ok(handle) if !stream => {
                let items = collect(handle).await;
                let whole = matches!(items.as_slice(),
                    [Ok(TokenChunk::Complete { token_ids, .. })] if token_ids == &vec![5, 6]);
                assert!(whole, "{items:?}");
                assert_eq!(pair.d.abort_count(), 0);
            }
            other => panic!("stream {stream}: {:?}", other.map(|_| ())),
        }
    }
}

/// A prefill that fails before the pair ends fails it and aborts decode,
/// which would otherwise wait for KV that never comes: before decode answered
/// the dispatch fails, after it decode's stream ends with the error. So does
/// a prefill that finishes other than by the length cap (Mooncake sends KV
/// only for one). A prefill whose call failed, or that completed, is not
/// aborted.
#[tokio::test]
async fn a_prefill_that_fails_fails_the_pair_and_aborts_decode() {
    let failed = EngineError::Prefill(String::new());
    let refused = EngineError::RequestBuildFailed(String::new());
    let status = Behavior::Status(Code::Internal, "prefill engine failed", 20);
    let invalid = Behavior::Status(Code::InvalidArgument, "prompt too long", 0);
    let died = Behavior::PrefillStreamError(50);
    let stopped = Behavior::Prefill(30, "stop");
    let (hang, answer) = (|| Behavior::Hang, decode_then_hang);
    // The prefill, decode, the error and what it says, whether P is kept.
    let cases = [
        (status, hang(), &failed, "engine failed", true),
        (invalid, hang(), &refused, "prompt too long", true),
        (died, answer(), &failed, "prefill died", false),
        (stopped, answer(), &failed, "length cap", true),
    ];
    for (p, d, kind, text, p_kept) in cases {
        let answers = matches!(d, Behavior::Decode(..));
        let pair = Pair::spawn(p, d).await;
        let (error, dispatch_failed) = match pair.dispatch(true).await {
            Err(error) => (error, true),
            Ok(handle) => {
                let items = collect(handle).await;
                assert_eq!(partial_ids(&items), vec![1], "{text}");
                (items.into_iter().last().unwrap().unwrap_err(), false)
            }
        };
        assert_eq!(dispatch_failed, !answers, "{text}");
        assert_error(&error, kind, text, text);
        assert!(pair.d.aborted("req-1").await, "{text}: abort decode");
        if p_kept {
            assert_eq!(pair.p.abort_count(), 0, "{text}");
        }
    }
}

/// A pair that ends before its prefill does (decode fails before it answers,
/// or the client leaves before or after decode answered, which aborts decode)
/// releases that prefill by default: it runs to its one token (see the module
/// docs). It is aborted at once under a pair policy that aborts, and under
/// any policy when decode never got the request, as nothing will pull P's
/// KV: a decode the router cannot connect to, or one that refuses the request
/// itself (`InvalidArgument`, or `Unavailable`: vLLM's admission control).
#[tokio::test]
async fn a_pair_that_ends_early_releases_or_aborts_its_running_prefill() {
    let aborting = PushPairPolicy {
        abort_released_prefill: true,
        kv_wait: None,
    };
    let failed = Behavior::Status(Code::Internal, "decode engine failed", 20);
    let (released, refused, overloaded) = (
        failed.clone(),
        Behavior::Status(Code::InvalidArgument, "max_tokens must be at least 1", 50),
        Behavior::Status(Code::Unavailable, "server is overloaded", 50),
    );
    let decode_error = EngineError::DecodeError(String::new());
    let refusal = EngineError::RequestBuildFailed(String::new());
    let failing = |text| Some((&decode_error, text));
    let (by_default, by_policy) = (None, Some(aborting));
    let (hang, answers_then_hangs) = (Some(Behavior::Hang), Some(decode_then_hang()));
    // Decode's answer (`None`: its connection is gone), the pair policy, the
    // error and what it says (`None`: the client goes away), P aborted.
    let cases = [
        (Some(released), by_default, failing("engine failed"), false),
        (Some(failed), by_policy, failing("engine failed"), true),
        (None, by_default, failing("connection"), true),
        (Some(refused), by_default, Some((&refusal, "refused")), true),
        (Some(overloaded), by_default, failing("overloaded"), true),
        (hang, by_default, None, false),
        (answers_then_hangs, by_default, None, false),
    ];
    for (answer, policy, fails, aborted) in cases {
        let case = format!("{fails:?} under {policy:?}");
        // A released prefill ends soon; one aborted would otherwise run 5 s.
        let p_delay = if aborted { 5000 } else { 150 };
        let d = answer.clone().unwrap_or(Behavior::Hang);
        let answers = matches!(d, Behavior::Decode(..));
        let mut pair = Pair::under(prefill(p_delay), d, policy).await;
        if answer.is_none() {
            // The worker's decode client is had (connected), then decode goes away.
            let proxy = Proxy::spawn(&pair.d.url).await;
            pair.dw = grpc_worker(&proxy.url, WorkerType::Decode);
            super::vllm_client(&pair.dw, "decode").await.unwrap();
            proxy.close();
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
        if let Some((kind, text)) = fails {
            let error = pair.dispatch(false).await.err().expect(&case);
            assert_error(&error, kind, text, &case);
        } else {
            let mut dispatched = Box::pin(pair.dispatch(true));
            if answers {
                let mut handle = dispatched.await.unwrap();
                let first = handle.next().await;
                assert!(matches!(first, Some(Ok(TokenChunk::Partial { .. }))));
            } else {
                let sent = || pair.d.request_count() == 1 && pair.p.request_count() == 1;
                tokio::select! {
                    _ = &mut dispatched => panic!("decode never answers"),
                    () = wait_until(sent) => {}
                }
                // The client went away: the dispatch is dropped with it.
                drop(dispatched);
            }
            assert!(pair.d.aborted("req-1").await, "{case}: abort decode");
        }
        if aborted {
            // Released, P would hold its load for its whole 5 s.
            wait_until(|| pair.pw.load() == 0).await;
            if answer.is_some() || pair.p.request_count() == 1 {
                assert!(pair.p.aborted("req-1").await, "{case}: P must be aborted");
            }
        } else {
            // A decode's failure is not held up by the prefill still running.
            if fails.is_some() {
                assert_eq!(pair.pw.load(), 1, "{case}: the released prefill runs");
            }
            wait_until(|| pair.pw.load() == 0).await;
            let aborts = pair.p.abort_count();
            assert_eq!(aborts, 0, "{case}: a released P is not aborted");
        }
    }
}

/// Only a status the worker sent counts as a refusal before admission: the
/// same `Unavailable` or `InvalidArgument` carrying a transport error as its
/// source came from the connection (a keep-alive timeout, a reset), after
/// which decode may have the request, so its prefill follows the policy.
#[test]
fn only_the_workers_own_refusal_counts_as_never_admitted() {
    for code in [Code::Unavailable, Code::InvalidArgument] {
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

/// The prefill reply is read as soon as it comes, while decode still waits
/// for the KV: P's load and the plan's prefill tokens end with it, and
/// nothing of it waits unread in h2. Decode carries the plan's prompt tokens
/// (the decode charge every P/D pair takes) until its reply ends.
#[tokio::test]
async fn prefill_s_load_ends_with_its_reply_and_decode_s_with_its_own() {
    let legs = Pair::spawn(prefill(0), decode(&[1, 2], 400)).await;
    let mut plan = pair(&legs.pw, &legs.dw);
    if let PlacementPlan::Pair {
        prefill_tokens,
        decode_tokens,
        ..
    } = &mut plan
    {
        (*prefill_tokens, *decode_tokens) = (3, Some(3));
    }
    let (pw, dw) = (&legs.pw, &legs.dw);
    let mut body = payload(true);
    let (handle, ()) = tokio::join!(dispatch(&legs.engine, &plan, &mut body), async {
        // Decode has not answered yet.
        wait_until(|| legs.p.request_count() == 1 && pw.load() == 0).await;
        assert_eq!(
            (pw.prefill_tokens(), dw.load(), dw.decode_kv_tokens()),
            (0, 1, 3)
        );
    });
    let handle = handle.unwrap();
    assert_eq!(
        (dw.load(), dw.decode_kv_tokens()),
        (1, 3),
        "its reply still runs"
    );
    let items = collect(handle).await;
    assert!(matches!(
        items.last(),
        Some(Ok(TokenChunk::Complete { .. }))
    ));
    wait_until(|| dw.load() == 0).await;
    assert_eq!(dw.decode_kv_tokens(), 0);
    assert_eq!((legs.p.abort_count(), legs.d.abort_count()), (0, 0));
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

/// The prefill connection going away mid-call (as when h2 sends GOAWAY)
/// fails the pair at once and aborts decode, which would otherwise wait for
/// KV; the next pair reconnects.
#[tokio::test]
async fn prefill_connection_lost_fails_fast_aborts_decode_and_reconnects() {
    let p = spawn_mock(Behavior::Hang).await;
    let proxy = Proxy::spawn(&p.url).await;
    let d = spawn_mock(Behavior::Hang).await;
    let bport = spawn_bootstrap(&[(0, "eng-p")]).await;
    let pw = grpc_worker(&proxy.url, prefill_at(bport));
    let dw = decode_worker(&d);
    let engine = engine_for(std::slice::from_ref(&pw), None).await;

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
    let d = spawn_mock(Behavior::SmallChunks(400)).await;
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
    let d = spawn_mock(decode(&[1], 0)).await;
    let proxy = Proxy::spawn(&d.url).await;
    let client = VllmEngineClient::connect_with(&proxy.url, 3).await.unwrap();
    assert_eq!(client.connections(), 3);
    // One connection is dialled up front, the others on their first call.
    wait_until(|| proxy.accepted() == 1).await;
    for _ in 0..6 {
        let leg = to_vllm_prefill_leg(&payload(false), &json!({}), None);
        let mut stream = client.generate(leg).await.unwrap();
        // The mock keeps the call open after its one Complete.
        assert!(stream.next().await.unwrap().is_ok());
        stream.mark_completed();
    }
    // Each connection carried calls; no more than the client's three.
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(proxy.accepted(), 3);
}

/// A single (non-P/D) vLLM worker is not sent a request for several
/// completions either: its stream is read as one choice.
#[tokio::test]
async fn single_vllm_worker_refuses_several_completions_before_dispatch() {
    let w = spawn_mock(decode(&[3], 0)).await;
    let worker = grpc_worker(&w.url, WorkerType::Regular);
    let (policy_name, prefill_tokens) = ("test", 0);
    let plan = PlacementPlan::Single {
        worker,
        policy_name,
        prefill_tokens,
    };
    let mut several = payload(true);
    several.sampling.n = 2;
    let refused = dispatch(&GrpcEngine::new(), &plan, &mut several).await;
    let kind = EngineError::RequestBuildFailed(String::new());
    assert_error(&refused.err().unwrap(), &kind, "not n = 2", "n = 2");
    assert_eq!(w.request_count(), 0);
}

/// A policy that records the dispatch hooks it is told of, by worker URL.
#[derive(Debug, Default)]
struct Hooks {
    told: Mutex<Vec<(&'static str, String)>>,
}

impl Hooks {
    fn tell(&self, hook: &'static str, worker: &Arc<dyn Worker>) {
        let url = worker.url().to_string();
        self.told.lock().unwrap().push((hook, url));
    }

    fn told(&self) -> Vec<(&'static str, String)> {
        self.told.lock().unwrap().clone()
    }
}

#[async_trait::async_trait]
impl LoadBalancingPolicy for Hooks {
    async fn select_with_decision(
        &self,
        workers: &[Arc<dyn Worker>],
        _info: &SelectWorkerInfo<'_>,
    ) -> (Option<usize>, RouteDecision) {
        let first = (!workers.is_empty()).then_some(0);
        (first, RouteDecision::branch("hooks"))
    }

    fn on_dispatch(
        &self,
        _pool: &'static str,
        _headers: Option<&http::HeaderMap>,
        worker: &Arc<dyn Worker>,
    ) {
        self.tell("sent", worker);
    }

    fn on_dispatch_failed(&self, _headers: Option<&http::HeaderMap>, worker: &Arc<dyn Worker>) {
        self.tell("failed", worker);
    }

    fn name(&self) -> &'static str {
        "hooks"
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// Each leg's policy is told as the leg goes out, and of a leg that fails
/// the pair before it answers, as over HTTP (#4370): a leg with no client
/// (nothing listens there; neither leg is sent, prefill not even for a
/// decode's), a prefill that fails before its Complete, a decode whose call
/// ends with a server's status; not of the request's own refusal. No leg
/// keeps a load.
#[tokio::test]
async fn a_vllm_pair_tells_each_leg_s_policy_of_its_send_and_its_failure() {
    use crate::core::placement::test_support::MockPolicySource;

    // What each leg's policy is told, in order.
    const SENT: &[&str] = &["sent"];
    const FAILED: &[&str] = &["sent", "failed"];
    const UNSENT: &[&str] = &["failed"];
    const NOTHING: &[&str] = &[];
    let (p_ok, d_ok) = (|| prefill(0), || decode(&[7, 8], 20));
    let p_fails = Behavior::Status(Code::Internal, "prefill engine failed", 20);
    let d_fails = Behavior::Status(Code::Internal, "decode engine failed", 20);
    let d_refuses = Behavior::Status(Code::InvalidArgument, "max_tokens < 1", 20);
    let (hang, closed) = (Behavior::Hang, || Behavior::Closed);
    // Each leg's mock and what its policy is told.
    let cases = [
        ("both answer", p_ok(), d_ok(), SENT, SENT),
        ("prefill fails", p_fails, hang, FAILED, SENT),
        ("decode fails", p_ok(), d_fails, SENT, FAILED),
        ("decode refuses the request", p_ok(), d_refuses, SENT, SENT),
        ("no prefill listener", closed(), d_ok(), UNSENT, NOTHING),
        ("no decode listener", p_ok(), closed(), NOTHING, UNSENT),
    ];
    for (case, p, d, prefill_told, decode_told) in cases {
        let decode_listens = !matches!(d, Behavior::Closed);
        let legs = Pair::spawn(p, d).await;
        let hooks = [Arc::new(Hooks::default()), Arc::new(Hooks::default())];
        let policies = MockPolicySource::new().with_prefill(hooks[0].clone());
        let policies = policies.with_decode(hooks[1].clone());
        let plan = pair(&legs.pw, &legs.dw);
        let mut body = payload(false);
        match dispatch_told(&legs.engine, &plan, &mut body, Some(&policies)).await {
            Ok(handle) => drop(collect(handle).await),
            Err(error) if !decode_listens => {
                let kind = EngineError::ConnectionAcquireFailed(String::new());
                assert_error(&error, &kind, legs.dw.url(), case);
                let sent = legs.p.request_count();
                assert_eq!(sent, 0, "{case}: prefill must not be sent");
            }
            Err(_) => {}
        }
        wait_until(|| (legs.pw.load(), legs.dw.load()) == (0, 0)).await;
        let told = |hooks: &Hooks, expected: &[&'static str], url: &str| {
            let expected: Vec<_> = expected.iter().map(|h| (*h, url.to_string())).collect();
            assert_eq!(hooks.told(), expected, "{case}: {url}");
        };
        told(&hooks[0], prefill_told, legs.pw.url());
        told(&hooks[1], decode_told, legs.dw.url());
    }
}

/// A vLLM Mooncake pair counts both its legs as sent, as every other pair
/// does (`route_trace::record_dispatch`).
#[tokio::test]
async fn a_vllm_pair_counts_both_legs_as_sent() {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _recorder = metrics::set_default_local_recorder(&recorder);
    let (_p, _d, workers, router) = vllm_router().await;
    let body = json!({"input_ids": [11, 12, 13], "sampling_params": {"max_new_tokens": 8}});
    let body: GenerateBody = serde_json::from_value(body).unwrap();
    let response = router.route_generate(None, &body, Some("m")).await;
    assert_eq!(response.status(), http::StatusCode::OK);
    let body = response.into_body();
    axum::body::to_bytes(body, usize::MAX).await.unwrap();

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

/// A `--backend vllm` gRPC P/D router over a prefill and a decode that
/// answer: their mocks, the workers and the router.
async fn vllm_router() -> (Mock, Mock, [Arc<dyn Worker>; 2], GrpcPDRouter) {
    let p = spawn_mock(prefill(0)).await;
    let d = spawn_mock(decode(&[5, 6], 0)).await;
    let bport = spawn_bootstrap(&[(0, "eng-p")]).await;
    let workers = [prefill_worker(&p, bport), decode_worker(&d)];
    let router = router_over(BackendType::Vllm, &workers).await.0;
    (p, d, workers, router.expect("a vLLM gRPC P/D router"))
}

/// Which gRPC workers each `--backend` admits, at startup and registered
/// later (`admit_worker`): vLLM workers only under `--backend vllm`, and
/// there no other runtime, nor ranks 0..3 behind one prefill endpoint (not
/// yet validated over gRPC; HTTP pins them), nor a prefill after startup (its
/// bootstrap data is read at startup only). A late decode is admitted, as is a
/// late SGLang prefill. A `--backend vllm` router sends its startup pair down
/// the Mooncake path, a late worker or not.
#[tokio::test]
async fn each_backend_admits_only_the_grpc_workers_it_routes() {
    use BackendType::{Sglang, Vllm};
    let (p, d, [vp, vd], _) = vllm_router().await;
    let ranks = [(0, "eng-0"), (1, "eng-1"), (2, "eng-2"), (3, "eng-3")];
    let multi = prefill_worker(&p, spawn_bootstrap(&ranks).await);
    let late_bport = spawn_bootstrap(&[(0, "eng-p2")]).await;
    let late_p = grpc_worker("grpc://127.0.0.1:2", prefill_at(late_bport));
    let late_d = grpc_worker("grpc://127.0.0.1:3", WorkerType::Decode);
    let sglang = |worker_type| -> Arc<dyn Worker> {
        let builder = BasicWorkerBuilder::new("grpc://127.0.0.1:4").worker_type(worker_type);
        let builder = builder.connection_mode(ConnectionMode::Grpc { port: None });
        Arc::new(
            builder
                .runtime_type(RuntimeType::Sglang)
                .model_id("m")
                .build(),
        )
    };
    let (sd, sp) = (sglang(WorkerType::Decode), sglang(prefill_at(1)));
    const ONLY: &str = "only with --backend vllm";
    const PD: &str = "routes vLLM P/D (--backend vllm)";
    const RANK: &str = "one vLLM server per prefill DP rank";
    const LATE: &str = "registered after the router started";
    let both = || vec![vp.clone(), vd.clone()];
    // The backend, its workers at startup and the router's refusal, and a
    // worker registered later and its refusal (`None`: admitted).
    let cases = [
        (Sglang, both(), Some(ONLY), None),
        (Sglang, vec![], None, Some((vd.clone(), Some(ONLY)))),
        (Vllm, vec![vp.clone(), sd.clone()], Some(PD), None),
        (Vllm, vec![vp.clone()], None, Some((sd, Some(PD)))),
        (Vllm, vec![multi.clone(), vd.clone()], Some(RANK), None),
        (Sglang, vec![], None, Some((sp, None))),
        (Vllm, both(), None, Some((late_p, Some(LATE)))),
        (Vllm, both(), None, Some((late_d, None))),
    ];
    for (i, (backend, workers, refusal, late)) in cases.into_iter().enumerate() {
        let (router, context) = router_over(backend, &workers).await;
        let router = match (router, refusal) {
            (Err(error), Some(refusal)) => {
                assert!(error.contains(refusal), "{i}: {error}");
                continue;
            }
            (Ok(router), None) => router,
            (router, _) => panic!("case {i}: {:?}", router.err()),
        };
        if let Some((worker, refusal)) = late {
            match (context.admit_worker(worker.as_ref()), refusal) {
                (Err(error), Some(refusal)) => assert!(error.contains(refusal), "{i}: {error}"),
                (Ok(_), None) => {}
                (admitted, _) => panic!("case {i}: {:?}", admitted.err()),
            }
        }
        if backend == Vllm && workers.len() == 2 {
            let body = json!({"input_ids": [11, 12, 13], "sampling_params": {"max_new_tokens": 8}});
            let body: GenerateBody = serde_json::from_value(body).unwrap();
            let response = router.route_generate(None, &body, Some("m")).await;
            assert_eq!(response.status(), http::StatusCode::OK, "{i}");
            let prefill = kv(&p.request(p.request_count() - 1));
            let decode = kv(&d.request(d.request_count() - 1));
            assert_eq!(prefill["do_remote_decode"], true);
            assert_eq!(decode["do_remote_prefill"], true);
            assert_eq!(decode["remote_engine_id"], "eng-p");
            assert_eq!(decode["transfer_id"], prefill["transfer_id"]);
        }
    }
    let client = reqwest::Client::new();
    let pinned = fetch_vllm_prefill_info(std::slice::from_ref(&multi), &client, true);
    assert_eq!(pinned.await.unwrap().engine_ids[multi.url()].len(), 4);
}

/// What neither leg of a vLLM Mooncake pair carries is refused with a 400
/// before either leg is sent: media and a sampling seed (the route's
/// `Capabilities`), on `/generate`, chat and `/v1/completions`, log
/// probabilities, and several completions (`n` > 1: decode's output is read
/// as one choice).
#[tokio::test]
async fn inputs_the_legs_do_not_carry_are_refused_before_dispatch() {
    let (p, d, _, router) = vllm_router().await;
    async fn refusal(response: axum::response::Response) -> String {
        assert_eq!(response.status(), http::StatusCode::BAD_REQUEST);
        let body = axum::body::to_bytes(response.into_body(), 1 << 16).await;
        String::from_utf8_lossy(&body.unwrap()).into_owned()
    }

    let (cat, seven) = ("https://x/cat.png", 7);
    let sampling = json!({"max_new_tokens": 8});
    let (seeded, several) = (json!({"sampling_seed": seven}), json!({"n": 2}));
    let (media, seed) = ("unsupported_media", "unsupported_seed");
    let logprobs = "log probabilities";
    let generates = [
        (
            json!({"image_data": cat, "sampling_params": sampling}),
            media,
        ),
        (json!({"sampling_params": seeded}), seed),
        (
            json!({"return_logprob": true, "sampling_params": sampling}),
            logprobs,
        ),
        (json!({"sampling_params": several}), ""),
    ];
    for (mut body, expected) in generates {
        body["input_ids"] = json!([11, 12, 13]);
        let body: GenerateBody = serde_json::from_value(body).unwrap();
        let body = refusal(router.route_generate(None, &body, Some("m")).await).await;
        assert!(body.contains(expected), "{expected}: {body}");
    }
    let image = json!({"type": "image_url", "image_url": {"url": cat}});
    let content = json!([{"type": "text", "text": "hi"}, image]);
    let hi = json!([{"role": "user", "content": "hi"}]);
    let chats = [
        (
            json!({"messages": [{"role": "user", "content": content}]}),
            media,
        ),
        (json!({"messages": hi, "seed": seven}), seed),
        (json!({"messages": hi, "sampling_seed": seven}), seed),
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
