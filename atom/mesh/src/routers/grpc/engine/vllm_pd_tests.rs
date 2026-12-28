//! vLLM Mooncake P/D over gRPC against in-process mock vLLM workers: a tonic
//! server implementing `VllmEngine` (shaped as smg-grpc-servicer 0.5.5
//! answers) and a mock Mooncake bootstrap `/query` per prefill.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::StreamExt;
use serde_json::{json, Value};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tonic::{Request, Response, Status};

use crate::core::placement::backend::vllm::{
    fetch_vllm_prefill_info, inject_prefill, PrefillTransport, VllmAdapter,
};
use crate::core::placement::PlacementPlan;
use crate::core::{BasicWorkerBuilder, ConnectionMode, RuntimeType, Worker, WorkerType};
use crate::protocols::common::StringOrArray;
use crate::routers::grpc::engine::payload_to_proto::to_vllm_prefill_leg;
use crate::routers::grpc::engine::vllm_engine::proto::{
    self, generate_response,
    vllm_engine_server::{VllmEngine, VllmEngineServer},
};
use crate::routers::grpc::engine::vllm_engine::{is_transport_failure, VllmEngineClient};
use crate::routers::grpc::engine::{DispatchContext, GrpcEngine, PlanLoads};
use crate::routers::prepare::generation_payload::{
    GenerationPayload, LogprobConfig, SamplingParams, StopConfig,
};
use crate::routers::token_handle::engine_error::EngineError;
use crate::routers::token_handle::token_chunk::{FinishReason, TokenChunk};
use crate::routers::token_handle::token_handle::TokenHandle;
use crate::tokenizer::MockTokenizer;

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
    /// Decode: an error status after `delay_ms`.
    DecodeStatus { delay_ms: u64 },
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
                return Err(Status::unavailable("decode engine failed"));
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

async fn engine_for(prefills: &[Arc<dyn Worker>]) -> GrpcEngine {
    let info = fetch_vllm_prefill_info(prefills, &reqwest::Client::new(), PrefillTransport::Grpc)
        .await
        .unwrap();
    GrpcEngine::new().with_vllm_mooncake(Arc::new(VllmAdapter::new(Arc::new(info))))
}

fn pair(prefill: &Arc<dyn Worker>, decode: &Arc<dyn Worker>) -> PlacementPlan {
    PlacementPlan::Pair {
        prefill: prefill.clone(),
        decode: decode.clone(),
        prefill_policy: "test",
        decode_policy: "test",
        prefill_tokens: 0,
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
}

impl Proxy {
    async fn spawn(upstream_url: &str) -> Self {
        let upstream = upstream_url.trim_start_matches("grpc://").to_string();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let conns: Arc<Mutex<Vec<tokio::task::AbortHandle>>> = Arc::default();
        let accepted: Arc<std::sync::atomic::AtomicUsize> = Arc::default();
        let (c, a) = (conns.clone(), accepted.clone());
        tokio::spawn(async move {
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
        }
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

/// D as one server per DP rank (run_1p1d `--d-mode dep8r`): the router lists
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

/// Ranks 0..3 behind one gRPC endpoint cannot be pinned (servicer 0.5.5
/// ignores data_parallel_rank): refused at startup. HTTP pins them.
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
    let error = fetch_vllm_prefill_info(std::slice::from_ref(&pw), &client, PrefillTransport::Grpc)
        .await
        .unwrap_err();
    assert!(error.contains("data_parallel_rank"), "{error}");
    assert!(
        error.contains("one vLLM server per prefill DP rank"),
        "{error}"
    );
    let info = fetch_vllm_prefill_info(std::slice::from_ref(&pw), &client, PrefillTransport::Http)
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

    let started = std::time::Instant::now();
    match dispatch(&engine, &pair(&pw, &dw), &mut payload(false)).await {
        Err(EngineError::DecodeError(m)) => assert!(m.contains("decode engine failed"), "{m}"),
        Err(other) => panic!("expected DecodeError, got {other:?}"),
        Ok(_) => panic!("decode failure must fail the dispatch"),
    }
    // Decode's failure is not held up by the prefill still running.
    assert!(started.elapsed() < Duration::from_millis(140));
    assert_eq!(pw.load(), 1, "the released prefill still runs");
    wait_until(|| pw.load() == 0).await;
    assert_eq!(p.abort_count(), 0, "a released prefill is not aborted");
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

async fn engine_pulling_after_prefill(prefills: &[Arc<dyn Worker>]) -> GrpcEngine {
    let info = fetch_vllm_prefill_info(prefills, &reqwest::Client::new(), PrefillTransport::Grpc)
        .await
        .unwrap();
    let mut adapter = VllmAdapter::new(Arc::new(info));
    adapter.pull_after_prefill = true;
    GrpcEngine::new().with_vllm_mooncake(Arc::new(adapter))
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

/// With `pull_after_prefill`, D's request counts as unsent from the start, while the
/// router is still connecting to D, and stops counting once the request fails there.
#[tokio::test]
async fn pull_after_prefill_counts_decode_unsent_while_connecting() {
    let p = spawn_mock(Behavior::Prefill {
        delay_ms: 0,
        finish_reason: "length",
    })
    .await;
    // A listener that never accepts, its one-slot backlog filled: a further
    // connect hangs (its SYN is dropped) until the listener closes.
    let socket = tokio::net::TcpSocket::new_v4().unwrap();
    socket.bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let listener = socket.listen(0).unwrap();
    let addr = listener.local_addr().unwrap();
    let mut fillers = Vec::new();
    for _ in 0..2 {
        if let Ok(Ok(stream)) = tokio::time::timeout(
            Duration::from_millis(200),
            tokio::net::TcpStream::connect(addr),
        )
        .await
        {
            fillers.push(stream);
        }
    }
    let bport = spawn_bootstrap(&[(0, "eng-p")]).await;
    let pw = prefill_worker(&p, bport);
    let dw = grpc_worker(&format!("grpc://{addr}"), WorkerType::Decode);
    let engine = engine_pulling_after_prefill(std::slice::from_ref(&pw)).await;

    let plan = pair(&pw, &dw);
    let run = tokio::spawn(async move {
        let ctx = DispatchContext {
            tokenizer: &MockTokenizer::new(),
            headers: None,
        };
        let mut payload = payload(true);
        let loads = PlanLoads::reserve(&plan, None).with_decode_kv_tokens(4);
        engine
            .dispatch(&plan, loads, &mut payload, ctx)
            .await
            .map(|_| ())
    });
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(!run.is_finished(), "the connect to D did not hang");
    assert_eq!((dw.load(), dw.kv_tokens(), dw.unsent()), (1, 4, (1, 4)));
    assert_eq!(p.request_count(), 0);

    drop((listener, fillers));
    let outcome = tokio::time::timeout(Duration::from_secs(15), run)
        .await
        .expect("the connect to D never ended")
        .unwrap();
    assert!(outcome.is_err());
    assert_eq!((dw.load(), dw.kv_tokens(), dw.unsent()), (0, 0, (0, 0)));
}

/// With `pull_after_prefill`, D's load counts its request, with the prompt's KV, as unsent
/// while P runs (`dp_session`'s sent room), and as sent once D's leg is; without it,
/// never as unsent.
#[tokio::test]
async fn pull_after_prefill_counts_decode_unsent_until_its_leg_is_sent() {
    for pull in [false, true] {
        let p = spawn_mock(Behavior::Prefill {
            delay_ms: 200,
            finish_reason: "length",
        })
        .await;
        let d = spawn_mock(Behavior::Decode {
            tokens: vec![1, 2],
            delay_ms: 300,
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

        let plan = pair(&pw, &dw);
        let run = tokio::spawn(async move {
            let ctx = DispatchContext {
                tokenizer: &MockTokenizer::new(),
                headers: None,
            };
            let mut payload = payload(true);
            let loads = PlanLoads::reserve(&plan, None).with_decode_kv_tokens(4);
            let handle = engine.dispatch(&plan, loads, &mut payload, ctx).await?;
            Ok::<_, EngineError>(collect(handle).await)
        });
        wait_until(|| p.request_count() == 1).await;
        if pull {
            assert_eq!((dw.load(), dw.kv_tokens(), dw.unsent()), (1, 4, (1, 4)));
        } else {
            // D was sent beside P; it may even have answered already.
            assert_eq!(dw.unsent(), (0, 0));
        }
        // D got Generate and answers 300 ms later: sent, still loaded with its KV.
        wait_until(|| d.request_count() == 1).await;
        wait_until(|| dw.unsent() == (0, 0)).await;
        assert_eq!((dw.load(), dw.kv_tokens()), (1, 4));
        let items = run.await.unwrap().unwrap();
        assert_eq!(partial_ids(&items), vec![1, 2]);
        assert_eq!((dw.load(), dw.kv_tokens(), dw.unsent()), (0, 0, (0, 0)));
    }
}

/// The generic pair's decode lease counts as sent only once D's call starts: a decode
/// that cannot be reached leaves the cache model untrusted and caching nothing.
#[tokio::test]
async fn a_generic_pairs_decode_lease_is_sent_only_with_its_call() {
    use crate::core::steps::worker::local::MAX_POOL_TOKENS_LABEL;
    use crate::policies::DecodeCacheModel;

    let tokens = payload(true).token_ids;
    let labels = [(MAX_POOL_TOKENS_LABEL.to_string(), tokens.len().to_string())].into();
    let modelled: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://modelled:8000")
            .worker_type(WorkerType::Decode)
            .labels(labels)
            .build(),
    );
    for reachable in [false, true] {
        let p = spawn_mock(Behavior::Prefill {
            delay_ms: 0,
            finish_reason: "length",
        })
        .await;
        let d = spawn_mock(Behavior::Decode {
            tokens: vec![1],
            delay_ms: 0,
            then_hang: false,
        })
        .await;
        let pw = prefill_worker(&p, spawn_bootstrap(&[(0, "eng-p")]).await);
        let dw = if reachable {
            decode_worker(&d)
        } else {
            grpc_worker("grpc://127.0.0.1:1", WorkerType::Decode)
        };
        let model = DecodeCacheModel::new(crate::config::DpSessionCacheConfig {
            unit_tokens: 1,
            ..Default::default()
        });
        let mut lease = model.lease(&tokens, &modelled).unwrap();
        lease.claim_on(modelled.as_ref());
        let plan = pair(&pw, &dw);
        let loads = PlanLoads::reserve(&plan, None).attach_decode_lease(Some(lease));
        let ctx = DispatchContext {
            tokenizer: &MockTokenizer::new(),
            headers: None,
        };
        let outcome = GrpcEngine::new()
            .dispatch(&plan, loads, &mut payload(true), ctx)
            .await;
        if let Ok(handle) = outcome {
            collect(handle).await;
        }
        let units = model.units(&tokens);
        let held = model.held(std::slice::from_ref(&modelled), &[0], &units, tokens.len());
        assert_eq!(held, reachable.then(|| vec![tokens.len()]), "{reachable}");
    }
}

/// A single worker and both legs of a generic pair are each counted once their call
/// reaches the worker.
#[tokio::test(flavor = "current_thread")]
async fn dispatch_counts_each_worker_its_calls_reach() {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _recorder = metrics::set_default_local_recorder(&recorder);
    let p = spawn_mock(Behavior::Prefill {
        delay_ms: 0,
        finish_reason: "length",
    })
    .await;
    let d = spawn_mock(Behavior::Decode {
        tokens: vec![1],
        delay_ms: 0,
        then_hang: false,
    })
    .await;
    let pw = prefill_worker(&p, spawn_bootstrap(&[(0, "eng-p")]).await);
    let (dw, single) = (decode_worker(&d), grpc_worker(&d.url, WorkerType::Regular));
    let plans = [
        PlacementPlan::Single {
            worker: single,
            policy_name: "test",
            prefill_tokens: 0,
        },
        pair(&pw, &dw),
    ];
    for plan in &plans {
        collect(
            dispatch(&GrpcEngine::new(), plan, &mut payload(true))
                .await
                .unwrap(),
        )
        .await;
    }
    let rendered = handle.render();
    for (pool, url) in [("regular", &d.url), ("prefill", &p.url), ("decode", &d.url)] {
        let line = format!(
            r#"mesh_selected_dp_rank_total{{pool="{pool}",worker="{url}",dp_rank="none"}} 1"#
        );
        assert!(rendered.contains(&line), "missing {line} in\n{rendered}");
    }
}

mod late_bind {
    use super::*;
    use crate::config::types::AtomPdRankMappingPolicy;
    use crate::core::{DPAwareWorkerBuilder, WorkerRegistry};
    use crate::policies::{CacheLease, LateDecodeBinder};
    use crate::routers::grpc::engine::atom::pair::AtomPairs;

    /// A late binder that answers `pick` and records how many ranks it was offered.
    struct FixedBinder {
        pick: Option<usize>,
        offered: Mutex<Vec<usize>>,
    }

    #[async_trait::async_trait]
    impl LateDecodeBinder for FixedBinder {
        async fn rebind(
            &self,
            ranks: &[Arc<dyn Worker>],
            _planned: &Arc<dyn Worker>,
            _tokens: &[u32],
            _headers: Option<&http::HeaderMap>,
            _lease: Option<&mut CacheLease>,
        ) -> Option<usize> {
            self.offered.lock().unwrap().push(ranks.len());
            self.pick
        }
    }

    /// A DP 2 vLLM decode behind `d`, both ranks registered; P on `p`; the engine with
    /// `binder` and `pull` (pull-after-prefill).
    async fn setup(
        p: &Mock,
        d: &Mock,
        binder: Option<Arc<FixedBinder>>,
        pull: bool,
    ) -> (
        GrpcEngine,
        Arc<dyn Worker>,
        Vec<Arc<dyn Worker>>,
        Arc<WorkerRegistry>,
    ) {
        let bport = spawn_bootstrap(&[(0, "eng-p")]).await;
        let pw = prefill_worker(p, bport);
        let dw: Vec<Arc<dyn Worker>> = (0..2)
            .map(|rank| {
                let worker =
                    DPAwareWorkerBuilder::new_with_type(&d.url, rank, 2, WorkerType::Decode)
                        .connection_mode(ConnectionMode::Grpc { port: None })
                        .runtime_type(RuntimeType::Vllm)
                        .build();
                Arc::new(worker) as Arc<dyn Worker>
            })
            .collect();
        let registry = Arc::new(WorkerRegistry::new());
        for rank in &dw {
            registry.register(rank.clone());
        }
        let mut pairs = AtomPairs::new(registry.clone(), AtomPdRankMappingPolicy::None);
        if let Some(binder) = binder {
            pairs = pairs.with_late_binder(binder);
        }
        let info = fetch_vllm_prefill_info(
            std::slice::from_ref(&pw),
            &reqwest::Client::new(),
            PrefillTransport::Grpc,
        )
        .await
        .unwrap();
        let mut adapter = VllmAdapter::new(Arc::new(info));
        adapter.pull_after_prefill = pull;
        let engine = GrpcEngine::with_atom_pairs(pairs).with_vllm_mooncake(Arc::new(adapter));
        (engine, pw, dw, registry)
    }

    /// Pull-after-prefill: D's leg, sent after P finished, goes to the rank the binder
    /// picks among the instance's ranks, with D's load and KV charge; the pair context
    /// (P's engine and transfer id) is unchanged.
    #[tokio::test]
    async fn pull_after_prefill_sends_decode_to_the_late_bound_rank() {
        let p = spawn_mock(Behavior::Prefill {
            delay_ms: 50,
            finish_reason: "length",
        })
        .await;
        let d = spawn_mock(Behavior::Decode {
            tokens: vec![1, 2],
            delay_ms: 200,
            then_hang: false,
        })
        .await;
        let binder = Arc::new(FixedBinder {
            pick: Some(1),
            offered: Mutex::default(),
        });
        let (engine, pw, dw, _) = setup(&p, &d, Some(binder.clone()), true).await;
        let plan = pair(&pw, &dw[0]);
        let run = tokio::spawn(async move {
            let ctx = DispatchContext {
                tokenizer: &MockTokenizer::new(),
                headers: None,
            };
            let loads = PlanLoads::reserve(&plan, None).with_decode_kv_tokens(4);
            let handle = engine
                .dispatch(&plan, loads, &mut payload(true), ctx)
                .await?;
            Ok::<_, EngineError>(collect(handle).await)
        });
        wait_until(|| d.request_count() == 1).await;
        assert_eq!(d.request(0).data_parallel_rank, Some(1));
        assert_eq!(*binder.offered.lock().unwrap(), [2]);
        let counts = |w: &Arc<dyn Worker>| (w.load(), w.kv_tokens(), w.unsent());
        assert_eq!(
            (counts(&dw[0]), counts(&dw[1])),
            ((0, 0, (0, 0)), (1, 4, (0, 0)))
        );
        let items = run.await.unwrap().unwrap();
        assert_eq!(partial_ids(&items), vec![1, 2]);
        assert_eq!(kv(&d.request(0))["remote_engine_id"], "eng-p");
        assert_eq!(
            kv(&d.request(0))["transfer_id"],
            kv(&p.request(0))["transfer_id"]
        );
        assert!(dw.iter().all(|w| w.load() == 0 && w.kv_tokens() == 0));
    }

    /// The planned rank going down while P runs, and the binder picking none (its model
    /// still cold): D's leg goes nowhere, the request fails, and D's loads are released.
    #[tokio::test]
    async fn a_planned_rank_gone_during_prefill_with_no_pick_fails_without_sending_decode() {
        let p = spawn_mock(Behavior::Prefill {
            delay_ms: 200,
            finish_reason: "length",
        })
        .await;
        let d = spawn_mock(Behavior::Decode {
            tokens: vec![1],
            delay_ms: 0,
            then_hang: false,
        })
        .await;
        let binder = Arc::new(FixedBinder {
            pick: None,
            offered: Mutex::default(),
        });
        let (engine, pw, dw, _) = setup(&p, &d, Some(binder.clone()), true).await;
        let plan = pair(&pw, &dw[0]);
        let run = tokio::spawn(async move {
            let ctx = DispatchContext {
                tokenizer: &MockTokenizer::new(),
                headers: None,
            };
            let loads = PlanLoads::reserve(&plan, None).with_decode_kv_tokens(4);
            engine
                .dispatch(&plan, loads, &mut payload(true), ctx)
                .await
                .map(|_| ())
        });
        wait_until(|| p.request_count() == 1).await;
        dw[0].set_healthy(false);
        let outcome = run.await.unwrap();
        assert!(
            matches!(outcome, Err(EngineError::Http { status, .. }) if status == http::StatusCode::SERVICE_UNAVAILABLE),
            "{outcome:?}"
        );
        assert_eq!(d.request_count(), 0, "D's leg went to the rank that left");
        assert_eq!(
            *binder.offered.lock().unwrap(),
            [1],
            "only the live rank offered"
        );
        assert!(dw
            .iter()
            .all(|w| w.load() == 0 && w.kv_tokens() == 0 && w.unsent() == (0, 0)));
    }

    /// The planned rank's worker replaced at its URL while P runs: D goes to the
    /// replacement, its client and load, never to the removed worker.
    #[tokio::test]
    async fn a_decode_replaced_at_its_url_during_prefill_is_sent_to_the_replacement() {
        let p = spawn_mock(Behavior::Prefill {
            delay_ms: 200,
            finish_reason: "length",
        })
        .await;
        let d = spawn_mock(Behavior::Decode {
            tokens: vec![1],
            delay_ms: 200,
            then_hang: false,
        })
        .await;
        let binder = Arc::new(FixedBinder {
            pick: Some(0),
            offered: Mutex::default(),
        });
        let (engine, pw, dw, registry) = setup(&p, &d, Some(binder), true).await;
        let plan = pair(&pw, &dw[0]);
        let run = tokio::spawn(async move {
            let ctx = DispatchContext {
                tokenizer: &MockTokenizer::new(),
                headers: None,
            };
            let loads = PlanLoads::reserve(&plan, None).with_decode_kv_tokens(4);
            let handle = engine
                .dispatch(&plan, loads, &mut payload(true), ctx)
                .await?;
            Ok::<_, EngineError>(collect(handle).await)
        });
        wait_until(|| p.request_count() == 1).await;
        registry.remove(&registry.reserve_id_for_url(dw[0].url()));
        let replacement: Arc<dyn Worker> = Arc::new(
            DPAwareWorkerBuilder::new_with_type(&d.url, 0, 2, WorkerType::Decode)
                .connection_mode(ConnectionMode::Grpc { port: None })
                .runtime_type(RuntimeType::Vllm)
                .build(),
        );
        registry.register(replacement.clone());
        wait_until(|| d.request_count() == 1).await;
        assert_eq!(d.request(0).data_parallel_rank, Some(0));
        let counts = |w: &Arc<dyn Worker>| (w.load(), w.kv_tokens());
        assert_eq!((counts(&dw[0]), counts(&replacement)), ((0, 0), (1, 4)));
        let items = run.await.unwrap().unwrap();
        assert_eq!(partial_ids(&items), vec![1]);
        assert_eq!(counts(&replacement), (0, 0));
    }

    /// Late binding on a pair outside the ATOM and vLLM Mooncake paths: D keeps its
    /// planned rank and its lease is claimed and sent there.
    #[tokio::test]
    async fn a_generic_pair_under_late_binding_claims_its_lease_on_the_planned_rank() {
        use crate::core::steps::worker::local::MAX_POOL_TOKENS_LABEL;
        use crate::policies::{LoadBalancingPolicy, SessionAffinityPolicy};

        let p = spawn_mock(Behavior::Prefill {
            delay_ms: 0,
            finish_reason: "length",
        })
        .await;
        let d = spawn_mock(Behavior::Decode {
            tokens: vec![1],
            delay_ms: 0,
            then_hang: false,
        })
        .await;
        let pw = prefill_worker(&p, spawn_bootstrap(&[(0, "eng-p")]).await);
        let tokens = payload(true).token_ids;
        let labels: std::collections::HashMap<_, _> =
            [(MAX_POOL_TOKENS_LABEL.to_string(), tokens.len().to_string())].into();
        let dw: Arc<dyn Worker> = Arc::new(
            DPAwareWorkerBuilder::new_with_type(&d.url, 0, 1, WorkerType::Decode)
                .connection_mode(ConnectionMode::Grpc { port: None })
                .runtime_type(RuntimeType::Vllm)
                .labels(labels)
                .build(),
        );
        let registry = Arc::new(WorkerRegistry::new());
        registry.register(dw.clone());
        let cfg = crate::config::DpSessionCacheConfig {
            unit_tokens: 1,
            ..Default::default()
        };
        let policy = Arc::new(SessionAffinityPolicy::dp_session_with(
            true,
            0,
            Some(cfg),
            true,
        ));
        let pairs = AtomPairs::new(registry, AtomPdRankMappingPolicy::None)
            .with_late_binder(policy.clone());
        let lease = policy.decode_lease(&tokens, &dw);
        assert_eq!(lease.as_ref().and_then(CacheLease::rank), None);
        let plan = pair(&pw, &dw);
        let loads = PlanLoads::reserve(&plan, None).attach_decode_lease(lease);
        let ctx = DispatchContext {
            tokenizer: &MockTokenizer::new(),
            headers: None,
        };
        let handle = GrpcEngine::with_atom_pairs(pairs)
            .dispatch(&plan, loads, &mut payload(true), ctx)
            .await
            .unwrap();
        collect(handle).await;
        let model = policy.decode_cache().unwrap();
        let units = model.units(&tokens);
        assert_eq!(
            model.held(std::slice::from_ref(&dw), &[0], &units, tokens.len()),
            Some(vec![tokens.len()])
        );
    }

    /// The late binder offers the policy the instance's available ranks: the context term's
    /// maximum is over them. Busy rank 2 left: without it rank 0 looks the busiest, and a
    /// move to rank 1 is worth rank 0's two cached rows.
    #[tokio::test]
    async fn the_late_binder_s_context_maximum_is_over_the_available_ranks() {
        use crate::core::steps::worker::local::MAX_POOL_TOKENS_LABEL;
        use crate::core::WorkerLoadGuard;
        use crate::policies::{DecodeCacheModel, LoadBalancingPolicy, SessionAffinityPolicy};

        let labels: std::collections::HashMap<_, _> =
            [(MAX_POOL_TOKENS_LABEL.to_string(), "20000000".to_string())].into();
        let ranks: Vec<Arc<dyn Worker>> = (0..3)
            .map(|rank| {
                let worker = DPAwareWorkerBuilder::new_with_type(
                    "grpc://decode:8000",
                    rank,
                    3,
                    WorkerType::Decode,
                )
                .connection_mode(ConnectionMode::Grpc { port: None })
                .runtime_type(RuntimeType::Vllm)
                .labels(labels.clone())
                .build();
                Arc::new(worker) as Arc<dyn Worker>
            })
            .collect();
        let registry = Arc::new(WorkerRegistry::new());
        for rank in &ranks {
            registry.register(rank.clone());
        }
        let cfg = crate::config::DpSessionCacheConfig {
            ctx_weight: 200.0,
            ctx_temp_ms: 0.5,
            ctx_ms_per_mtok: 1.0,
            ..Default::default()
        };
        let model = DecodeCacheModel::new(cfg).without_trust_gate();
        let policy = Arc::new(
            SessionAffinityPolicy::dp_session(true, 4).with_decode_cache(Arc::new(model), true),
        );
        let pairs = AtomPairs::new(registry, AtomPdRankMappingPolicy::None)
            .with_late_binder(policy.clone());
        let mut request = payload(true);
        request.token_ids = (0..32_768).map(|token| token + 1_000).collect();
        let tokens = &request.token_ids;
        // Rank 0 caches the prompt.
        let mut cached = policy.decode_lease(tokens, &ranks[0]).unwrap();
        cached.claim(0);
        cached.sent();
        drop(cached);
        let _running: Vec<_> = [2_500_000, 1_500_000, 3_500_000]
            .iter()
            .zip(&ranks)
            .map(|(&kv, rank)| WorkerLoadGuard::new(rank.clone(), None).with_kv_tokens(kv))
            .collect();
        ranks[2].set_healthy(false);
        let mut load = WorkerLoadGuard::new(ranks[0].clone(), None)
            .unsent()
            .with_lease(policy.decode_lease(tokens, &ranks[0]));
        let ctx = DispatchContext {
            tokenizer: &MockTokenizer::new(),
            headers: None,
        };
        let moved = pairs
            .bind_late(&ranks[0], false, &request, ctx, &mut load)
            .await
            .unwrap();
        assert_eq!(moved.and_then(|rank| rank.dp_rank()), Some(1));
    }

    /// D sent beside P offers the binder only its planned rank; no binder, or no pick,
    /// keeps the planned rank.
    #[tokio::test]
    async fn decode_keeps_its_planned_rank_unless_bound_after_prefill() {
        for (pick, pull) in [(Some(1), false), (None, true)] {
            let p = spawn_mock(Behavior::Prefill {
                delay_ms: 0,
                finish_reason: "length",
            })
            .await;
            let d = spawn_mock(Behavior::Decode {
                tokens: vec![1],
                delay_ms: 0,
                then_hang: false,
            })
            .await;
            let binder = Arc::new(FixedBinder {
                pick,
                offered: Mutex::default(),
            });
            let (engine, pw, dw, _) = setup(&p, &d, Some(binder.clone()), pull).await;
            let items = collect(
                dispatch(&engine, &pair(&pw, &dw[0]), &mut payload(false))
                    .await
                    .unwrap(),
            )
            .await;
            assert!(matches!(
                items.last(),
                Some(Ok(TokenChunk::Complete { .. }))
            ));
            assert_eq!(d.request(0).data_parallel_rank, Some(0), "pull={pull}");
            let offered = if pull { 2 } else { 1 };
            assert_eq!(*binder.offered.lock().unwrap(), [offered]);
        }
        let p = spawn_mock(Behavior::Prefill {
            delay_ms: 0,
            finish_reason: "length",
        })
        .await;
        let d = spawn_mock(Behavior::Decode {
            tokens: vec![1],
            delay_ms: 0,
            then_hang: false,
        })
        .await;
        let (engine, pw, dw, _) = setup(&p, &d, None, true).await;
        dispatch(&engine, &pair(&pw, &dw[1]), &mut payload(false))
            .await
            .unwrap();
        assert_eq!(d.request(0).data_parallel_rank, Some(1));
    }

    /// The route log and mesh_selected_dp_rank_total name the rank each leg is sent to:
    /// for a decode moved by its late binder, the bound rank, once.
    #[tokio::test]
    async fn a_pair_records_the_ranks_its_legs_are_sent_to() {
        #[derive(Clone, Default)]
        struct Lines(Arc<Mutex<Vec<u8>>>);
        impl std::io::Write for Lines {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let lines = Lines::default();
        let writer = lines.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_writer(move || writer.clone())
            .with_ansi(false)
            .finish();
        let _subscriber = tracing::subscriber::set_default(subscriber);

        let p = spawn_mock(Behavior::Prefill {
            delay_ms: 0,
            finish_reason: "length",
        })
        .await;
        let d = spawn_mock(Behavior::Decode {
            tokens: vec![1],
            delay_ms: 0,
            then_hang: false,
        })
        .await;
        let binder = Arc::new(FixedBinder {
            pick: Some(1),
            offered: Mutex::default(),
        });
        let (engine, pw, dw, _) = setup(&p, &d, Some(binder), true).await;
        let plan = pair(&pw, &dw[0]);
        crate::observability::route_trace::sampled(async {
            let handle = dispatch(&engine, &plan, &mut payload(false)).await.unwrap();
            collect(handle).await;
        })
        .await;

        let rendered = handle.render();
        let counted = |pool: &str, url: &str, rank: &str| {
            let line = format!(
                r#"mesh_selected_dp_rank_total{{pool="{pool}",worker="{url}",dp_rank="{rank}"}} "#
            );
            rendered
                .lines()
                .find_map(|l| l.strip_prefix(line.as_str()))
                .map(str::to_owned)
        };
        assert_eq!(
            counted("prefill", &p.url, "none").as_deref(),
            Some("1"),
            "{rendered}"
        );
        assert_eq!(
            counted("decode", &d.url, "1").as_deref(),
            Some("1"),
            "{rendered}"
        );
        assert_eq!(counted("decode", &d.url, "0"), None, "{rendered}");
        let text = String::from_utf8(lines.0.lock().unwrap().clone()).unwrap();
        let decode_line =
            regex::Regex::new(r#"Selected worker.*\bpool="decode".*\bdp_rank=(\d+)"#).unwrap();
        let bound: Vec<_> = (text.lines())
            .filter_map(|line| decode_line.captures(line))
            .map(|c| c[1].to_string())
            .collect();
        assert_eq!(bound, ["1"], "{text}");
    }

    /// With the instance group, the binder is offered every decode URL's ranks, and D's leg
    /// goes to the picked worker's own URL with its per-URL rank.
    #[tokio::test]
    async fn the_instance_group_all_sends_decode_to_another_url() {
        let p = spawn_mock(Behavior::Prefill {
            delay_ms: 0,
            finish_reason: "length",
        })
        .await;
        let mut decodes = Vec::new();
        for _ in 0..2 {
            let d = spawn_mock(Behavior::Decode {
                tokens: vec![1],
                delay_ms: 0,
                then_hang: false,
            })
            .await;
            decodes.push(d);
        }
        let bport = spawn_bootstrap(&[(0, "eng-p")]).await;
        let pw = prefill_worker(&p, bport);
        let registry = Arc::new(WorkerRegistry::new());
        let mut dw: Vec<Arc<dyn Worker>> = Vec::new();
        for d in &decodes {
            for rank in 0..2 {
                let worker =
                    DPAwareWorkerBuilder::new_with_type(&d.url, rank, 2, WorkerType::Decode)
                        .connection_mode(ConnectionMode::Grpc { port: None })
                        .runtime_type(RuntimeType::Vllm)
                        .build();
                let worker = Arc::new(worker) as Arc<dyn Worker>;
                registry.register(worker.clone());
                dw.push(worker);
            }
        }
        dw.sort_by_key(|w| (w.base_url().to_string(), w.dp_rank()));
        // Another model's decode and an HTTP decode are not in this request's pool.
        for (url, model, mode) in [
            (
                "grpc://other:1",
                "other-model",
                ConnectionMode::Grpc { port: None },
            ),
            ("http://http-decode:1", "", ConnectionMode::Http),
        ] {
            let mut builder = DPAwareWorkerBuilder::new_with_type(url, 0, 1, WorkerType::Decode)
                .connection_mode(mode)
                .runtime_type(RuntimeType::Vllm);
            if !model.is_empty() {
                builder = builder.model_id(model);
            }
            registry.register(Arc::new(builder.build()) as Arc<dyn Worker>);
        }
        let binder = Arc::new(FixedBinder {
            pick: Some(3),
            offered: Mutex::default(),
        });
        let pairs = AtomPairs::new(registry, AtomPdRankMappingPolicy::None)
            .with_late_binder(binder.clone())
            .with_late_group_all(true);
        let info = fetch_vllm_prefill_info(
            std::slice::from_ref(&pw),
            &reqwest::Client::new(),
            PrefillTransport::Grpc,
        )
        .await
        .unwrap();
        let mut adapter = VllmAdapter::new(Arc::new(info));
        adapter.pull_after_prefill = true;
        let engine = GrpcEngine::with_atom_pairs(pairs).with_vllm_mooncake(Arc::new(adapter));
        let plan = pair(&pw, &dw[0]);
        let items = collect(dispatch(&engine, &plan, &mut payload(false)).await.unwrap()).await;
        assert!(matches!(
            items.last(),
            Some(Ok(TokenChunk::Complete { .. }))
        ));
        assert_eq!(*binder.offered.lock().unwrap(), [4]);
        let (planned, picked) = if dw[0].base_url() == decodes[0].url {
            (&decodes[0], &decodes[1])
        } else {
            (&decodes[1], &decodes[0])
        };
        assert_eq!(planned.request_count(), 0);
        assert_eq!(picked.request(0).data_parallel_rank, Some(1));
        assert_eq!(
            kv(&picked.request(0))["transfer_id"],
            kv(&p.request(0))["transfer_id"]
        );
        assert!(dw.iter().all(|w| w.load() == 0));
    }
    /// With the instance group, the planned URL going down while P runs and the cache
    /// model still cold: D's leg goes to a live rank of the remaining URL, never back to
    /// the planned one, even when another model's worker is registered at the planned
    /// rank's address meanwhile; with no rank of the request's model left, a 503.
    #[tokio::test]
    async fn the_instance_group_moves_decode_off_a_planned_url_that_left_during_prefill() {
        // (another model at the planned address, the remaining URL up)
        for (reused, remaining_up) in [(false, true), (true, true), (true, false)] {
            planned_url_leaves_during_prefill(reused, remaining_up).await;
        }
    }

    async fn planned_url_leaves_during_prefill(reused: bool, remaining_up: bool) {
        use crate::config::DpSessionCacheConfig;
        use crate::core::steps::worker::local::MAX_POOL_TOKENS_LABEL;
        use crate::policies::{LoadBalancingPolicy, SessionAffinityPolicy};

        let case = (reused, remaining_up);
        let p = spawn_mock(Behavior::Prefill {
            delay_ms: 200,
            finish_reason: "length",
        })
        .await;
        let mut decodes = Vec::new();
        for _ in 0..2 {
            decodes.push(
                spawn_mock(Behavior::Decode {
                    tokens: vec![1],
                    delay_ms: 0,
                    then_hang: false,
                })
                .await,
            );
        }
        let bport = spawn_bootstrap(&[(0, "eng-p")]).await;
        let pw = prefill_worker(&p, bport);
        let registry = Arc::new(WorkerRegistry::new());
        let labels: std::collections::HashMap<_, _> =
            [(MAX_POOL_TOKENS_LABEL.to_string(), "1000000".to_string())].into();
        let decode_rank = |url: &str, rank: usize, model: &str| -> Arc<dyn Worker> {
            Arc::new(
                DPAwareWorkerBuilder::new_with_type(url, rank, 2, WorkerType::Decode)
                    .connection_mode(ConnectionMode::Grpc { port: None })
                    .runtime_type(RuntimeType::Vllm)
                    .model_id(model)
                    .labels(labels.clone())
                    .build(),
            )
        };
        let mut dw: Vec<Arc<dyn Worker>> = Vec::new();
        for d in &decodes {
            for rank in 0..2 {
                let worker = decode_rank(&d.url, rank, "a");
                registry.register(worker.clone());
                dw.push(worker);
            }
        }
        dw.sort_by_key(|w| (w.base_url().to_string(), w.dp_rank()));
        // A cold model: the trust gate is on and nothing was claimed yet.
        let policy = Arc::new(SessionAffinityPolicy::dp_session_with(
            true,
            4,
            Some(DpSessionCacheConfig::default()),
            true,
        ));
        let pairs = AtomPairs::new(registry.clone(), AtomPdRankMappingPolicy::None)
            .with_late_binder(policy.clone())
            .with_late_group_all(true);
        let info = fetch_vllm_prefill_info(
            std::slice::from_ref(&pw),
            &reqwest::Client::new(),
            PrefillTransport::Grpc,
        )
        .await
        .unwrap();
        let mut adapter = VllmAdapter::new(Arc::new(info));
        adapter.pull_after_prefill = true;
        let engine = GrpcEngine::with_atom_pairs(pairs).with_vllm_mooncake(Arc::new(adapter));
        let plan = pair(&pw, &dw[0]);
        let mut request = payload(false);
        request.token_ids = (0..4_096).collect();
        let lease = policy.decode_lease(&request.token_ids, &dw[0]);
        assert!(lease.is_some());
        let run = tokio::spawn(async move {
            let ctx = DispatchContext {
                tokenizer: &MockTokenizer::new(),
                headers: None,
            };
            let loads = PlanLoads::reserve(&plan, None)
                .with_decode_kv_tokens(4)
                .attach_decode_lease(lease);
            let handle = engine.dispatch(&plan, loads, &mut request, ctx).await?;
            Ok::<_, EngineError>(collect(handle).await)
        });
        wait_until(|| p.request_count() == 1).await;
        // The planned URL's ranks leave while P runs.
        dw[0].set_healthy(false);
        dw[1].set_healthy(false);
        let mut other_model = None;
        if reused {
            // Another model comes up at the planned rank's address.
            registry.remove(&registry.reserve_id_for_url(dw[0].url()));
            let worker = decode_rank(dw[0].base_url(), 0, "b");
            registry.register(worker.clone());
            other_model = Some(worker);
        }
        if !remaining_up {
            dw[2].set_healthy(false);
            dw[3].set_healthy(false);
        }
        let outcome = run.await.unwrap();
        let (planned, remaining) = if dw[0].base_url() == decodes[0].url {
            (&decodes[0], &decodes[1])
        } else {
            (&decodes[1], &decodes[0])
        };
        assert_eq!(
            planned.request_count(),
            0,
            "{case:?}: D's leg went to a URL that left, or to another model there"
        );
        if remaining_up {
            let items = outcome.unwrap();
            assert!(
                matches!(items.last(), Some(Ok(TokenChunk::Complete { .. }))),
                "{case:?}"
            );
            assert_eq!(remaining.request_count(), 1, "{case:?}");
        } else {
            assert!(
                matches!(outcome, Err(EngineError::Http { status, .. }) if status == http::StatusCode::SERVICE_UNAVAILABLE),
                "{case:?}: {outcome:?}"
            );
            assert_eq!(remaining.request_count(), 0, "{case:?}");
        }
        assert!(dw.iter().all(|w| w.load() == 0 && w.kv_tokens() == 0));
        assert!(other_model.is_none_or(|w| w.load() == 0));
    }
}
