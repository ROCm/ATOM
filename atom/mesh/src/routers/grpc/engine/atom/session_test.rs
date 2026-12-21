// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! The Session against an in-process `AtomEngine` whose Session calls the test
//! answers: per-seq_id splitting, Abort on drop, failure and reopening, Ready's version.

use std::future::Future;
use std::time::Duration;

use tokio::time::timeout;
use tokio_stream::wrappers::UnboundedReceiverStream;
use tonic::transport::{server::TcpIncoming, Server};
use tonic::{Request, Response as RpcResponse};

use super::*;
use crate::atom_engine::grpc::atom_engine_server::{AtomEngine, AtomEngineServer};
use crate::atom_engine::grpc::{
    prepare_structured_output_response::Response as Derived, AbortRequest, AbortResponse,
    GenerateError, GenerateRequest, GetModelInfoRequest, GetModelInfoResponse,
    GetServerInfoRequest, GetServerInfoResponse, HealthCheckRequest, HealthCheckResponse,
    PrepareStructuredOutputRequest, PrepareStructuredOutputResponse,
};
use crate::atom_engine::wire::PROTOCOL_VERSION;
use crate::core::worker::{ConnectionMode, RuntimeType};
use crate::core::{DPAwareWorkerBuilder, WorkerRegistry};
use crate::routers::grpc::engine::atom::stream::AtomStream;
use crate::routers::grpc::engine::atom::{request, PACKED_INTS_METADATA};
use crate::routers::grpc::engine::worker_client_cache::GrpcClient;
use crate::routers::token_handle::token_chunk::{FinishReason, SeqTiming, TokenChunk};

/// Bounds the waits that only stop a hang.
const HANG: Duration = Duration::from_secs(60);

/// A Session call as the server sees it: the client's metadata and messages, and a
/// sender for its own.
struct Call {
    metadata: tonic::metadata::MetadataMap,
    inbound: Streaming<Frames>,
    outbound: mpsc::UnboundedSender<Result<Frames, Status>>,
}

/// Hands each Session call to the test, answers GetServerInfo with its
/// `kv_transfer_info` and `server_info`, PrepareStructuredOutput with `derived()`, or as
/// `refusal`, `failure` and `hold` say, and Generate with one Complete per sibling; serves
/// no other RPC.
struct FakeAtom {
    calls: mpsc::UnboundedSender<Call>,
    kv_transfer_info: String,
    /// GetServerInfo's server_info_json; `{}` until a test sets it.
    server_info: Mutex<String>,
    /// What PrepareStructuredOutput was asked.
    asked: Mutex<Vec<PrepareStructuredOutputRequest>>,
    /// Set, PrepareStructuredOutput refuses with this message and a 400.
    refusal: Mutex<Option<String>>,
    /// Set, PrepareStructuredOutput fails with this message, as a server that is down.
    failure: Mutex<Option<String>>,
    /// Set, PrepareStructuredOutput answers only once it is notified.
    hold: Mutex<Option<Arc<tokio::sync::Notify>>>,
    /// The Generate calls' requests.
    generated: Mutex<Vec<GenerateRequest>>,
}

#[tonic::async_trait]
impl AtomEngine for FakeAtom {
    type GenerateStream = UnboundedReceiverStream<Output>;
    type SessionStream = UnboundedReceiverStream<Result<Frames, Status>>;

    async fn session(
        &self,
        request: Request<Streaming<Frames>>,
    ) -> Result<RpcResponse<Self::SessionStream>, Status> {
        let (outbound, frames) = mpsc::unbounded_channel();
        let call = Call {
            metadata: request.metadata().clone(),
            inbound: request.into_inner(),
            outbound,
        };
        self.calls
            .send(call)
            .map_err(|_| Status::internal("test over"))?;
        Ok(RpcResponse::new(UnboundedReceiverStream::new(frames)))
    }

    async fn generate(
        &self,
        request: Request<GenerateRequest>,
    ) -> Result<RpcResponse<Self::GenerateStream>, Status> {
        use crate::atom_engine::grpc::{GenerateComplete, GenerateResponse};
        let request = request.into_inner();
        let n = request.sampling.as_ref().and_then(|s| s.n).unwrap_or(1);
        self.generated.lock().push(request);
        let (replies, stream) = mpsc::unbounded_channel();
        for index in 0..n {
            let complete = GenerateComplete {
                output_ids: vec![11],
                finish_reason: "eos".into(),
                prompt_tokens: 1,
                completion_tokens: 1,
                index,
                ..Default::default()
            };
            let response = Some(Response::Complete(complete));
            replies.send(Ok(GenerateResponse { response })).unwrap();
        }
        Ok(RpcResponse::new(UnboundedReceiverStream::new(stream)))
    }

    async fn abort(&self, _: Request<AbortRequest>) -> Result<RpcResponse<AbortResponse>, Status> {
        Err(Status::unimplemented("abort"))
    }

    async fn get_model_info(
        &self,
        _: Request<GetModelInfoRequest>,
    ) -> Result<RpcResponse<GetModelInfoResponse>, Status> {
        Err(Status::unimplemented("get_model_info"))
    }

    async fn get_server_info(
        &self,
        _: Request<GetServerInfoRequest>,
    ) -> Result<RpcResponse<GetServerInfoResponse>, Status> {
        Ok(RpcResponse::new(GetServerInfoResponse {
            protocol_version: PROTOCOL_VERSION,
            kv_transfer_info_json: self.kv_transfer_info.clone(),
            server_info_json: self.server_info.lock().clone(),
            ..Default::default()
        }))
    }

    async fn health_check(
        &self,
        _: Request<HealthCheckRequest>,
    ) -> Result<RpcResponse<HealthCheckResponse>, Status> {
        Err(Status::unimplemented("health_check"))
    }

    async fn prepare_structured_output(
        &self,
        request: Request<PrepareStructuredOutputRequest>,
    ) -> Result<RpcResponse<PrepareStructuredOutputResponse>, Status> {
        self.asked.lock().push(request.into_inner());
        let hold = self.hold.lock().clone();
        if let Some(hold) = hold {
            hold.notified().await;
        }
        if let Some(message) = self.failure.lock().clone() {
            return Err(Status::unavailable(message));
        }
        let response = match self.refusal.lock().clone() {
            Some(message) => Derived::Error(GenerateError {
                message,
                http_status: 400,
            }),
            None => Derived::Sampling(derived()),
        };
        Ok(RpcResponse::new(PrepareStructuredOutputResponse {
            response: Some(response),
        }))
    }
}

/// The structured-output fields the fake's PrepareStructuredOutput derives.
fn derived() -> pb::SamplingParams {
    pb::SamplingParams {
        required_channel: Some(pb::RequiredChannel {
            after: vec![1],
            opening: vec![2],
            opens_at: 3,
            end_ids: vec![4],
        }),
        json_schema: Some(r#"{"type":"object"}"#.into()),
        structured_tool_format: Some("dsml".into()),
        structured_reasoning_end: "</think>".into(),
        ..Default::default()
    }
}

/// Serves a fake instance on a free local port, its GetServerInfo answering
/// `kv_transfer_info`: its URL, the fake and its Session calls.
async fn serve(kv_transfer_info: &str) -> (String, Arc<FakeAtom>, mpsc::UnboundedReceiver<Call>) {
    let (calls, received) = mpsc::unbounded_channel();
    let fake = Arc::new(FakeAtom {
        calls,
        kv_transfer_info: kv_transfer_info.to_string(),
        server_info: Mutex::new("{}".to_string()),
        asked: Mutex::default(),
        refusal: Mutex::default(),
        failure: Mutex::default(),
        hold: Mutex::default(),
        generated: Mutex::default(),
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("grpc://{}", listener.local_addr().unwrap());
    let router = Server::builder().add_service(AtomEngineServer::from_arc(fake.clone()));
    tokio::spawn(router.serve_with_incoming(TcpIncoming::from(listener)));
    (url, fake, received)
}

/// Serves a fake instance on a free local port: two url@rank workers of it,
/// sharing one client, and its Session calls.
async fn instance() -> ([Arc<dyn Worker>; 2], mpsc::UnboundedReceiver<Call>) {
    instance_with("{}").await
}

/// `instance()`, its GetServerInfo answering `server_info`.
async fn instance_with(server_info: &str) -> ([Arc<dyn Worker>; 2], mpsc::UnboundedReceiver<Call>) {
    let (url, fake, received) = serve("{}").await;
    *fake.server_info.lock() = server_info.to_string();
    let client = GrpcClient::connect(&url, "atom").await.unwrap();
    let ranks = [0, 1].map(|rank| {
        let worker = DPAwareWorkerBuilder::new(&url, rank, 2)
            .connection_mode(ConnectionMode::Grpc { port: None })
            .runtime_type(RuntimeType::Atom)
            .grpc_client(client.clone())
            .build();
        Arc::new(worker) as Arc<dyn Worker>
    });
    (ranks, received)
}

/// Runs `submit`, which opens a Session, answering the call it opens with a
/// Ready of `version`.
async fn opening(
    calls: &mut mpsc::UnboundedReceiver<Call>,
    version: u32,
    submit: impl Future<Output = Result<SessionStream, EngineError>>,
) -> (Call, Result<SessionStream, EngineError>) {
    tokio::join!(accept(calls, version), submit)
}

/// The next Session call, answered with a Ready of `version`.
async fn accept(calls: &mut mpsc::UnboundedReceiver<Call>, version: u32) -> Call {
    let call = timeout(HANG, calls.recv()).await.expect("no Session call");
    let call = call.unwrap();
    let ready = pb::Envelope {
        protocol_version: version,
        body: Some(Body::Ready(pb::Ready::default())),
    };
    call.outbound
        .send(Ok(Frames {
            frames: vec![ready.encode_to_vec()],
        }))
        .unwrap();
    call
}

/// A request named `id`; the Session sets its seq_id and prompt reference.
fn spec(id: &str) -> pb::RequestSpec {
    pb::RequestSpec {
        external_request_id: Some(id.to_string()),
        sampling: Some(pb::SamplingParams {
            max_tokens: Some(8),
            ..Default::default()
        }),
        data_parallel_rank: Some(1),
        ..Default::default()
    }
}

/// `submit` on a Session already open.
async fn submit(
    sessions: &AtomSessions,
    worker: &Arc<dyn Worker>,
    name: &str,
    prompt: Vec<u32>,
    stream: bool,
) -> SessionStream {
    let submitted = sessions.submit(worker, spec(name), prompt, stream);
    timeout(HANG, submitted)
        .await
        .expect("the submit hung")
        .unwrap()
}

/// The client's next message on `call`.
async fn next(call: &mut Call) -> Inbound<Vec<u8>> {
    let message = timeout(HANG, call.inbound.message())
        .await
        .expect("no message");
    Inbound::decode(message.unwrap().expect("the call ended").frames).unwrap()
}

/// Reads SubmitBatches until `n` requests have come: each one's spec and
/// prompt, by its name.
async fn submitted(call: &mut Call, n: usize) -> HashMap<String, (pb::RequestSpec, Vec<u32>)> {
    let mut requests = HashMap::new();
    while requests.len() < n {
        let message = next(call).await;
        let Body::Submit(batch) = &message.body else {
            panic!("expected a SubmitBatch, got {:?}", message.body);
        };
        for spec in &batch.requests {
            let prompt = message.tokens(spec.prompt_token_ids.as_ref()).unwrap();
            let id = spec.external_request_id.clone().unwrap();
            requests.insert(id, (spec.clone(), prompt));
        }
    }
    requests
}

fn frames(body: Body, data: Vec<Vec<u8>>) -> Result<Frames, Status> {
    Ok(Frames {
        frames: wire::encode(body, data),
    })
}

/// One engine step: each entry's seq_id, its ids and its prefix-cache hit.
fn step(entries: &[(u64, Vec<i32>, i64)]) -> Result<Frames, Status> {
    let batch = pb::StreamBatch {
        seq_ids: entries.iter().map(|e| e.0).collect(),
        token_counts: entries.iter().map(|e| e.1.len() as u32).collect(),
        tokens: entries.iter().flat_map(|e| e.1.iter().copied()).collect(),
        finished: vec![false; entries.len()],
        num_cached_tokens: entries.iter().map(|e| e.2).collect(),
        ..Default::default()
    };
    frames(Body::Stream(batch), Vec::new())
}

/// A Completion of `seq_id` for `reason`, its prompt 3 tokens long.
fn completion(seq_id: u64, reason: &str) -> pb::Completion {
    pb::Completion {
        seq_id,
        num_prompt_tokens: 3,
        leave_reason: reason.to_string(),
        ..Default::default()
    }
}

/// One Completions message: each completion with every output id listed beside it.
fn done(items: Vec<(pb::Completion, Vec<u32>)>) -> Result<Frames, Status> {
    let mut data = Vec::new();
    let items = items
        .into_iter()
        .map(|(mut completion, ids)| {
            data.push(wire::token_frame(&ids));
            completion.completion_token_ids = Some(pb::BufferRef {
                frame: data.len() as u32,
                offset: 0,
                nbytes: 4 * ids.len() as u64,
            });
            completion
        })
        .collect();
    frames(Body::Completions(pb::Completions { items }), data)
}

/// Every TokenChunk of `stream`, read as a Generate stream is read.
async fn chunks(stream: SessionStream) -> Vec<Result<TokenChunk, EngineError>> {
    let read = async {
        match AtomStream::start(stream, true).await {
            Ok(stream) => stream.collect().await,
            Err(e) => vec![Err(e)],
        }
    };
    timeout(HANG, read).await.expect("the stream hung")
}

#[tokio::test]
async fn one_session_serves_both_ranks_and_each_request_gets_only_its_outputs_in_order() {
    let (ranks, mut calls) = instance().await;
    let sessions = AtomSessions::default();
    let first = sessions.submit(&ranks[0], spec("a"), vec![1, 2, 3], true);
    let (mut call, a) = opening(&mut calls, PROTOCOL_VERSION, first).await;
    let b = submit(&sessions, &ranks[1], "b", vec![4, 5], false).await;

    // Each request keeps its spec and prompt, under its own seq_id below 2^24.
    let sent = submitted(&mut call, 2).await;
    let (a_id, b_id) = (sent["a"].0.seq_id, sent["b"].0.seq_id);
    assert!(a_id != b_id && a_id < SEQ_IDS && b_id < SEQ_IDS);
    for (name, prompt) in [("a", vec![1, 2, 3]), ("b", vec![4, 5])] {
        let (mut received, ids) = sent[name].clone();
        (received.seq_id, received.prompt_token_ids) = (0, None);
        assert_eq!((received, ids), (spec(name), prompt));
    }

    let string = |s: &str| pb::Value {
        kind: Some(Kind::StringValue(s.to_string())),
    };
    let entry = pb::MapEntry {
        key: Some(string("remote_host")),
        value: Some(string("10.0.0.1")),
    };
    let kv = pb::Value {
        kind: Some(Kind::MapValue(pb::ValueMap {
            entries: vec![entry],
        })),
    };
    let b_done = pb::Completion {
        kv_transfer_params_output: Some(kv),
        ..completion(b_id, "max_tokens")
    };
    for message in [
        step(&[(a_id, vec![11], 2), (b_id, vec![21], 0)]),
        step(&[(b_id, vec![22], 0), (a_id, vec![12, 13], 0)]),
        done(vec![
            (b_done, vec![21, 22]),
            (completion(a_id, "stop_13"), vec![11, 12, 13]),
        ]),
    ] {
        call.outbound.send(message).unwrap();
    }

    // a streams its own ids, step by step; its Complete carries none, as Generate's does.
    let a = chunks(a.unwrap()).await;
    assert!(
        matches!(&a[..], [
            Ok(TokenChunk::Partial { token_ids: first, .. }),
            Ok(TokenChunk::Partial { token_ids: second, .. }),
            Ok(TokenChunk::Complete {
                token_ids,
                finish_reason: FinishReason::Stop,
                matched_stop: None,
                usage,
                meta,
                ..
            }),
        ] if *first == [11] && *second == [12, 13] && token_ids.is_empty()
            && (usage.prompt_tokens, usage.completion_tokens, meta.cached_tokens) == (3, 3, 2)),
        "{a:?}"
    );
    // b does not stream: one Complete with every id and P's params, as Generate answers.
    let b: Vec<_> = timeout(HANG, b.collect()).await.unwrap();
    let complete = GenerateComplete {
        output_ids: vec![21, 22],
        finish_reason: "max_tokens".to_string(),
        prompt_tokens: 3,
        completion_tokens: 2,
        cached_tokens: 0,
        kv_transfer_params_json: Some(r#"{"remote_host":"10.0.0.1"}"#.to_string()),
        ..Default::default()
    };
    let expected = GenerateResponse {
        response: Some(Response::Complete(complete)),
    };
    assert!(
        matches!(&b[..], [Ok(response)] if *response == expected),
        "{b:?}"
    );
    assert!(calls.try_recv().is_err(), "a second Session call opened");
}

#[tokio::test]
async fn an_entry_with_kv_transfer_params_before_its_end_is_the_prefills_early_handoff() {
    let (ranks, mut calls) = instance().await;
    let sessions = AtomSessions::default();
    let prefill = sessions.submit(&ranks[0], spec("p"), vec![1, 2], false);
    let (mut call, stream) = opening(&mut calls, PROTOCOL_VERSION, prefill).await;
    let mut stream = stream.unwrap();
    let seq_id = submitted(&mut call, 1).await["p"].0.seq_id;

    let handoff = serde_json::json!({"transfer_id": "early-1", "dp_rank": 3});
    let carried = request::value(&handoff).unwrap();
    let batch = pb::StreamBatch {
        seq_ids: vec![seq_id],
        token_counts: vec![0],
        finished: vec![false],
        num_cached_tokens: vec![0],
        kv_transfer_params_outputs: HashMap::from([(0, carried)]),
        ..Default::default()
    };
    call.outbound
        .send(frames(Body::Stream(batch), Vec::new()))
        .unwrap();
    // A request that does not stream reads it too, before its Complete.
    let first = timeout(HANG, stream.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    let Some(Response::Chunk(chunk)) = first.response else {
        panic!("the handoff is a chunk");
    };
    assert!(chunk.token_ids.is_empty());
    let read: Json = serde_json::from_str(&chunk.kv_transfer_params_json.unwrap()).unwrap();
    assert_eq!(read, handoff);

    let ended = done(vec![(completion(seq_id, "length"), Vec::new())]);
    call.outbound.send(ended).unwrap();
    let last = timeout(HANG, stream.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert!(matches!(last.response, Some(Response::Complete(_))));
}

#[tokio::test]
async fn a_request_that_does_not_stream_completes_with_the_ids_its_entries_carried() {
    let (ranks, mut calls) = instance().await;
    let sessions = AtomSessions::default();
    let first = sessions.submit(&ranks[0], spec("whole"), vec![1, 2, 3], false);
    let (mut call, whole) = opening(&mut calls, PROTOCOL_VERSION, first).await;
    let id = submitted(&mut call, 1).await["whole"].0.seq_id;
    for message in [
        step(&[(id, vec![31], 4)]),
        step(&[(id, vec![32, 33], 0)]),
        // As ATOM sends it: the item carries none of the ids the entries did.
        done(vec![(completion(id, "max_tokens"), Vec::new())]),
    ] {
        call.outbound.send(message).unwrap();
    }

    let whole: Vec<_> = timeout(HANG, whole.unwrap().collect()).await.unwrap();
    let complete = GenerateComplete {
        output_ids: vec![31, 32, 33],
        finish_reason: "max_tokens".to_string(),
        prompt_tokens: 3,
        completion_tokens: 3,
        cached_tokens: 4,
        kv_transfer_params_json: None,
        ..Default::default()
    };
    let expected = GenerateResponse {
        response: Some(Response::Complete(complete)),
    };
    assert!(
        matches!(&whole[..], [Ok(response)] if *response == expected),
        "{whole:?}"
    );
}

/// The Completion's prefix-cache hit counts where no entry carried one, as a tokenless
/// last output's hit reaches only the Completion.
#[tokio::test]
async fn a_completion_s_cache_hit_counts_where_no_entry_carried_one() {
    let (ranks, mut calls) = instance().await;
    let sessions = AtomSessions::default();
    let first = sessions.submit(&ranks[0], spec("hit"), vec![1, 2, 3], false);
    let (mut call, whole) = opening(&mut calls, PROTOCOL_VERSION, first).await;
    let id = submitted(&mut call, 1).await["hit"].0.seq_id;
    let hit = pb::Completion {
        num_cached_tokens: 2,
        ..completion(id, "stop")
    };
    for message in [step(&[(id, vec![31], 0)]), done(vec![(hit, Vec::new())])] {
        call.outbound.send(message).unwrap();
    }

    let whole: Vec<_> = timeout(HANG, whole.unwrap().collect()).await.unwrap();
    let [Ok(GenerateResponse {
        response: Some(Response::Complete(complete)),
    })] = &whole[..]
    else {
        panic!("{whole:?}")
    };
    assert_eq!(complete.cached_tokens, 2);
}

#[tokio::test]
async fn a_completion_reports_its_ttft_tpot_and_latency_from_its_times() {
    let (ranks, mut calls) = instance().await;
    let sessions = AtomSessions::default();
    let first = sessions.submit(&ranks[0], spec("streamed"), vec![1], true);
    let (mut call, streamed) = opening(&mut calls, PROTOCOL_VERSION, first).await;
    let whole = submit(&sessions, &ranks[0], "whole", vec![2], false).await;
    let sent = submitted(&mut call, 2).await;
    let (streamed_id, whole_id) = (sent["streamed"].0.seq_id, sent["whole"].0.seq_id);
    // Three tokens each: the first 0.25 s after arrival, the last 1 s after it.
    let timed = |seq_id| pb::Completion {
        arrive_time: 100.0,
        first_token_time: 100.25,
        leave_time: 101.25,
        ..completion(seq_id, "max_tokens")
    };
    for message in [
        step(&[(streamed_id, vec![11], 0), (whole_id, vec![21], 0)]),
        step(&[(streamed_id, vec![12, 13], 0), (whole_id, vec![22, 23], 0)]),
        done(vec![
            (timed(streamed_id), Vec::new()),
            (timed(whole_id), Vec::new()),
        ]),
    ] {
        call.outbound.send(message).unwrap();
    }

    let timing = SeqTiming {
        ttft: 0.25,
        tpot: 0.5,
        latency: 1.25,
    };
    let streamed = chunks(streamed.unwrap()).await;
    assert!(
        matches!(streamed.last(), Some(Ok(TokenChunk::Complete { meta, .. }))
            if meta.timing == Some(timing)),
        "{streamed:?}"
    );
    let whole = chunks(whole).await;
    assert!(
        matches!(&whole[..], [Ok(TokenChunk::Complete { meta, .. })] if meta.timing == Some(timing)),
        "{whole:?}"
    );
}

#[tokio::test]
async fn a_message_past_4_mib_reaches_its_request() {
    let (ranks, mut calls) = instance().await;
    let sessions = AtomSessions::default();
    let first = sessions.submit(&ranks[0], spec("large"), vec![1], false);
    let (mut call, large) = opening(&mut calls, PROTOCOL_VERSION, first).await;
    let id = submitted(&mut call, 1).await["large"].0.seq_id;
    let blob = "x".repeat(5 << 20);
    let params = pb::Value {
        kind: Some(Kind::StringValue(blob.clone())),
    };
    let item = pb::Completion {
        kv_transfer_params_output: Some(params),
        ..completion(id, "max_tokens")
    };
    call.outbound.send(done(vec![(item, Vec::new())])).unwrap();

    let large: Vec<_> = timeout(HANG, large.unwrap().collect()).await.unwrap();
    let kv = Json::String(blob).to_string();
    assert!(
        matches!(&large[..], [Ok(GenerateResponse { response: Some(Response::Complete(complete)) })]
            if complete.kv_transfer_params_json.as_ref() == Some(&kv)),
        "the 5 MiB Completions failed the Session"
    );
}

#[tokio::test]
async fn a_rejected_request_fails_with_the_http_status_its_code_reads_back_to() {
    let (ranks, mut calls) = instance().await;
    let sessions = AtomSessions::default();
    let cases = [
        ("invalid", Code::Invalid, 400),
        ("overloaded", Code::Overloaded, 503),
        ("internal", Code::Internal, 500),
    ];
    let first = sessions.submit(&ranks[0], spec("invalid"), vec![1], true);
    let (mut call, invalid) = opening(&mut calls, PROTOCOL_VERSION, first).await;
    let mut streams = vec![invalid.unwrap()];
    for (name, ..) in &cases[1..] {
        streams.push(submit(&sessions, &ranks[0], name, vec![1], true).await);
    }
    let sent = submitted(&mut call, 3).await;
    let items = cases
        .iter()
        .map(|&(name, code, _)| pb::RejectedRequest {
            seq_id: sent[name].0.seq_id,
            reason: format!("{name} refused"),
            code: code as i32,
        })
        .collect();
    let rejected = frames(Body::Rejected(pb::Rejected { items }), Vec::new());
    call.outbound.send(rejected).unwrap();

    for (stream, (name, _, expected)) in streams.into_iter().zip(cases) {
        let failed = chunks(stream).await;
        assert!(
            matches!(&failed[..], [Err(EngineError::Http { status, message })]
                if status.as_u16() == expected && *message == format!("{name} refused")),
            "{name}: {failed:?}"
        );
    }
}

#[tokio::test]
async fn dropping_an_unfinished_request_aborts_it_and_a_finished_one_sends_nothing() {
    let (ranks, mut calls) = instance().await;
    let sessions = AtomSessions::default();
    let first = sessions.submit(&ranks[0], spec("finished"), vec![1], true);
    let (mut call, finished) = opening(&mut calls, PROTOCOL_VERSION, first).await;
    let running = submit(&sessions, &ranks[0], "running", vec![2], true).await;
    let sent = submitted(&mut call, 2).await;
    let (finished_id, running_id) = (sent["finished"].0.seq_id, sent["running"].0.seq_id);
    call.outbound
        .send(step(&[(running_id, vec![31], 0)]))
        .unwrap();
    let ended = done(vec![(completion(finished_id, "eos"), Vec::new())]);
    call.outbound.send(ended).unwrap();

    // The finished request is read to its Complete, then dropped.
    let finished = chunks(finished.unwrap()).await;
    assert!(
        matches!(&finished[..], [Ok(TokenChunk::Complete { .. })]),
        "{finished:?}"
    );
    let started = timeout(HANG, AtomStream::start(running, true))
        .await
        .unwrap();
    let mut running = started.unwrap();
    let first = running.next().await;
    assert!(
        matches!(&first, Some(Ok(TokenChunk::Partial { token_ids, .. })) if *token_ids == [31]),
        "{first:?}"
    );
    drop(running);

    // The next message is the running request's Abort, naming it alone.
    let message = next(&mut call).await;
    assert!(
        matches!(&message.body, Body::Abort(abort) if abort.seq_ids == [running_id]),
        "{:?}",
        message.body
    );
}

#[tokio::test]
async fn a_broken_session_fails_its_requests_and_the_next_request_reopens_it() {
    let (ranks, mut calls) = instance().await;
    let sessions = AtomSessions::default();
    // The call fails, ends, or sends a StreamBatch whose columns disagree.
    for (case, reason) in [
        (0, "engine died"),
        (1, "the ATOM Session ended"),
        (2, "StreamBatch columns disagree in length"),
    ] {
        let first = sessions.submit(&ranks[0], spec("started"), vec![1], true);
        let (mut call, started) = opening(&mut calls, PROTOCOL_VERSION, first).await;
        let waiting = submit(&sessions, &ranks[1], "waiting", vec![2], true).await;
        let started_id = submitted(&mut call, 2).await["started"].0.seq_id;
        call.outbound
            .send(step(&[(started_id, vec![11], 0)]))
            .unwrap();
        let started = timeout(HANG, AtomStream::start(started.unwrap(), true)).await;
        let mut started = started.unwrap().unwrap();
        let chunk = started.next().await;
        assert!(matches!(chunk, Some(Ok(TokenChunk::Partial { .. }))));

        match case {
            0 => call.outbound.send(Err(Status::internal(reason))).unwrap(),
            1 => drop(call.outbound),
            _ => {
                let batch = pb::StreamBatch {
                    seq_ids: vec![started_id],
                    token_counts: vec![2],
                    tokens: vec![12],
                    num_cached_tokens: vec![0],
                    ..Default::default()
                };
                call.outbound
                    .send(frames(Body::Stream(batch), Vec::new()))
                    .unwrap();
            }
        }
        let rest: Vec<_> = timeout(HANG, started.collect()).await.unwrap();
        let waited = chunks(waiting).await;
        for failed in [&rest, &waited] {
            assert!(
                matches!(&failed[..], [Err(EngineError::Transport(status))]
                    if status.message().contains(reason)),
                "{reason}: {failed:?}"
            );
        }
    }
    // After the last failure too, the next request opens a new call and runs on it.
    let last = sessions.submit(&ranks[0], spec("after"), vec![3], false);
    let (mut call, after) = opening(&mut calls, PROTOCOL_VERSION, last).await;
    let after_id = submitted(&mut call, 1).await["after"].0.seq_id;
    call.outbound
        .send(step(&[(after_id, vec![41], 0)]))
        .unwrap();
    let ended = done(vec![(completion(after_id, "eos"), Vec::new())]);
    call.outbound.send(ended).unwrap();
    let after = chunks(after.unwrap()).await;
    assert!(
        matches!(&after[..], [Ok(TokenChunk::Complete { token_ids, .. })] if *token_ids == [41]),
        "{after:?}"
    );
}

#[tokio::test]
async fn a_ready_of_another_protocol_version_is_refused() {
    let (ranks, mut calls) = instance().await;
    let sessions = AtomSessions::default();
    let first = sessions.submit(&ranks[0], spec("refused"), vec![1], true);
    let (mut call, refused) = opening(&mut calls, PROTOCOL_VERSION + 1, first).await;
    let expected = format!("protocol version {}, expected 1", PROTOCOL_VERSION + 1);
    assert!(
        matches!(&refused, Err(EngineError::Transport(status))
            if status.message().contains(&expected)),
        "{:?}",
        refused.err()
    );
    // Nothing was sent on the refused call, and the next request opens another.
    let sent = timeout(HANG, call.inbound.message()).await.unwrap();
    assert!(!matches!(sent, Ok(Some(_))), "{sent:?}");
    let next_request = sessions.submit(&ranks[0], spec("accepted"), vec![1], true);
    let (mut call, accepted) = opening(&mut calls, PROTOCOL_VERSION, next_request).await;
    assert!(accepted.is_ok());
    assert!(submitted(&mut call, 1).await.contains_key("accepted"));
}

/// Waits for the client to drop `call`: it stops reading ATOM's half as well as
/// sending its own.
async fn assert_ends(mut call: Call) {
    let ended = timeout(Duration::from_secs(5), call.inbound.message()).await;
    let ended = ended.expect("the client kept sending on the call");
    assert!(!matches!(ended, Ok(Some(_))), "{ended:?}");
    let dropped = timeout(Duration::from_secs(5), call.outbound.closed()).await;
    dropped.expect("the client kept reading the call");
}

#[tokio::test]
async fn an_opening_without_ready_is_bounded_and_one_no_request_waits_for_ends() {
    let (ranks, mut calls) = instance().await;
    let sessions = AtomSessions {
        opening: Duration::from_millis(300),
        ..Default::default()
    };
    // ATOM accepts the call but never sends Ready: the request fails, the call ends.
    let first = sessions.submit(&ranks[0], spec("first"), vec![1], true);
    let (call, refused) = tokio::join!(
        async { timeout(HANG, calls.recv()).await.unwrap().unwrap() },
        timeout(Duration::from_secs(5), first)
    );
    let refused = refused.expect("the opening was not bounded");
    assert!(
        matches!(&refused, Err(EngineError::Transport(status))
            if status.code() == tonic::Code::DeadlineExceeded),
        "{:?}",
        refused.err()
    );
    assert_ends(call).await;

    // A request that gives up while its Session opens ends that call, long before
    // the bound.
    let patient = AtomSessions::default();
    let abandoned = patient.submit(&ranks[1], spec("abandoned"), vec![1], true);
    let call = tokio::select! {
        _ = abandoned => panic!("opened without Ready"),
        call = calls.recv() => call.unwrap(),
    };
    assert_ends(call).await;

    // The next request opens a new call and runs on it.
    let next = sessions.submit(&ranks[0], spec("next"), vec![1], true);
    let (mut call, opened) = opening(&mut calls, PROTOCOL_VERSION, next).await;
    assert!(opened.is_ok());
    assert!(submitted(&mut call, 1).await.contains_key("next"));
}

#[tokio::test]
async fn a_session_is_released_once_no_worker_of_its_instance_is_registered() {
    let (ranks, mut calls) = instance().await;
    let workers = Arc::new(WorkerRegistry::new());
    for rank in &ranks {
        workers.register(rank.clone());
    }
    let sessions = AtomSessions {
        sweep: Duration::ZERO,
        ..AtomSessions::releasing_removed(workers.clone())
    };
    let first = sessions.submit(&ranks[0], spec("running"), vec![1], false);
    let (mut call, running) = opening(&mut calls, PROTOCOL_VERSION, first).await;
    let running_id = submitted(&mut call, 1).await["running"].0.seq_id;

    // Both ranks are removed; the next request, to another instance, releases the Session.
    for rank in &ranks {
        workers.remove_by_url(rank.url());
    }
    let (others, mut other_calls) = instance().await;
    workers.register(others[0].clone());
    let next = sessions.submit(&others[0], spec("next"), vec![2], false);
    let (_other_call, next) = opening(&mut other_calls, PROTOCOL_VERSION, next).await;
    assert!(next.is_ok());

    // The running request keeps its Session to its end; then the client ends the call,
    // though ATOM keeps its half open.
    let ended = done(vec![(completion(running_id, "eos"), Vec::new())]);
    call.outbound.send(ended).unwrap();
    let running: Vec<_> = timeout(HANG, running.unwrap().collect()).await.unwrap();
    assert!(matches!(&running[..], [Ok(_)]), "{running:?}");
    assert_ends(call).await;
}

#[test]
fn seq_ids_stay_below_2_24_and_skip_those_open_requests_hold() {
    let mut routes = Routes {
        next_seq_id: SEQ_IDS - 2,
        ..Default::default()
    };
    for held in [SEQ_IDS - 1, 0] {
        let (tx, _) = mpsc::channel(1);
        let route = Route {
            tx,
            overflowed: false,
            stream: false,
            prompt_tokens: 0,
            completion_tokens: 0,
            cached_tokens: 0,
            ids: Vec::new(),
        };
        routes.open.insert(held, route);
    }
    // The second search passes the held 2^24 - 1 and 0, wrapping below 2^24.
    let ids = [routes.free_seq_id(), routes.free_seq_id()];
    assert_eq!(ids, [Some(SEQ_IDS - 2), Some(1)]);
}

#[test]
fn a_submit_queued_after_an_abort_goes_out_after_it() {
    let submit = |id: u64| {
        let mut spec = spec("r");
        spec.seq_id = id;
        Command::Submit(Box::new(spec), vec![1], Vec::new())
    };
    // The Abort of seq_id 1 was queued before seq_id 1 was submitted again.
    let commands = vec![submit(1), Command::Abort(1), submit(1), submit(2)];
    let messages = encode(commands, false);
    let bodies: Vec<_> = messages
        .into_iter()
        .map(
            |message| match Inbound::decode(message.frames).unwrap().body {
                Body::Submit(batch) => {
                    ("submit", batch.requests.iter().map(|r| r.seq_id).collect())
                }
                Body::Abort(abort) => ("abort", abort.seq_ids),
                body => panic!("{body:?}"),
            },
        )
        .collect();
    let expected = [
        ("submit", vec![1]),
        ("abort", vec![1]),
        ("submit", vec![1, 2]),
    ];
    assert_eq!(bodies, expected);
}

/// Each request of the SubmitBatches read until `n` have come: its prompt, and its
/// hash chain with the hashes the chain's ref names.
async fn chained(
    call: &mut Call,
    n: usize,
) -> HashMap<String, (Vec<u32>, Option<(pb::PromptHashChain, Vec<u8>)>)> {
    let mut requests = HashMap::new();
    while requests.len() < n {
        let message = next(call).await;
        let Body::Submit(batch) = &message.body else {
            panic!("expected a SubmitBatch, got {:?}", message.body);
        };
        for spec in &batch.requests {
            let prompt = message.tokens(spec.prompt_token_ids.as_ref()).unwrap();
            let chain = spec.prompt_hash_chain.map(|chain| {
                let hashes = message.buffer(chain.hashes.as_ref()).unwrap().to_vec();
                (chain, hashes)
            });
            let id = spec.external_request_id.clone().unwrap();
            requests.insert(id, (prompt, chain));
        }
    }
    requests
}

#[tokio::test]
async fn a_prompt_goes_with_its_hash_chain_to_an_instance_that_names_a_block_size() {
    let info = r#"{"dp_size": 2, "prefix_hash_block_size": 2}"#;
    let (ranks, mut calls) = instance_with(info).await;
    let sessions = AtomSessions::default();
    let long = vec![5, 6, 7, 8, 9];
    let first = sessions.submit(&ranks[0], spec("long"), long.clone(), true);
    let (mut call, _long) = opening(&mut calls, PROTOCOL_VERSION, first).await;
    let _short = submit(&sessions, &ranks[1], "short", vec![4], false).await;
    let _even = submit(&sessions, &ranks[0], "even", vec![1, 2, 3, 4], true).await;

    let sent = chained(&mut call, 3).await;
    // Two full blocks of the five ids, hashed as ATOM hashes them; the fifth is in none.
    let (prompt, chain) = &sent["long"];
    let (chain, hashes) = chain.as_ref().expect("a chain");
    assert_eq!(prompt, &long);
    assert_eq!(hashes, &hash_chain::block_hashes(&long, 2));
    assert_eq!(hashes.len(), 16);
    let expected = pb::PromptHashChain {
        hash_block_size: 2,
        cache_seed: None,
        num_prompt_tokens: 5,
        fingerprint: hash_chain::fingerprint(&long),
        hashes: chain.hashes,
    };
    assert_eq!(chain, &expected);
    let (prompt, chain) = &sent["even"];
    assert_eq!(prompt, &vec![1, 2, 3, 4]);
    let (chain, hashes) = chain.as_ref().expect("a chain");
    assert_eq!(hashes, &hash_chain::block_hashes(&[1, 2, 3, 4], 2));
    assert_eq!((chain.num_prompt_tokens, hashes.len()), (4, 16));
    // A prompt that fills no block goes with a chain of no hashes: its fingerprint alone.
    let (prompt, chain) = &sent["short"];
    let (chain, hashes) = chain.as_ref().expect("a chain");
    assert_eq!((prompt, hashes.len()), (&vec![4], 0));
    let expected = pb::PromptHashChain {
        hash_block_size: 2,
        cache_seed: None,
        num_prompt_tokens: 1,
        fingerprint: hash_chain::fingerprint(&[4]),
        hashes: None,
    };
    assert_eq!(chain, &expected);
}

#[tokio::test]
async fn no_hash_chain_goes_to_an_instance_that_names_no_block_size() {
    for info in [
        "{}",
        r#"{"prefix_hash_block_size": 0}"#,
        "not json",
        r#"{"prefix_hash_block_size": "2"}"#,
    ] {
        let (ranks, mut calls) = instance_with(info).await;
        let sessions = AtomSessions::default();
        let first = sessions.submit(&ranks[0], spec("a"), vec![5, 6, 7, 8, 9], true);
        let (mut call, _a) = opening(&mut calls, PROTOCOL_VERSION, first).await;
        let sent = chained(&mut call, 1).await;
        assert_eq!(sent["a"], (vec![5, 6, 7, 8, 9], None), "{info}");
    }
}

/// What `server_info` warns of: without it the Session sends neither hash chains nor
/// packed block ids.
#[test]
fn server_info_that_cannot_be_asked_or_read_says_why() {
    let answered = |json: &str| {
        Ok(GetServerInfoResponse {
            server_info_json: json.to_string(),
            ..Default::default()
        })
    };
    let read = read_server_info(answered(r#"{"packed_int_lists": true}"#));
    assert_eq!(read, Ok(serde_json::json!({"packed_int_lists": true})));
    let unread = read_server_info(answered("not json")).unwrap_err();
    assert!(unread.contains("not JSON"), "{unread}");
    let failed = read_server_info(Err(Status::unavailable("gone"))).unwrap_err();
    assert!(failed.contains("gone"), "{failed}");
}

#[test]
fn hash_chains_ride_in_the_frame_after_their_prompt() {
    let submit = |id: u64, prompt: Vec<u32>, block: u32| {
        let mut spec = spec("r");
        spec.seq_id = id;
        let hashes = match hash_chain::prompt_hash_chain(&prompt, block) {
            Some((chain, hashes)) => {
                spec.prompt_hash_chain = Some(chain);
                hashes
            }
            None => Vec::new(),
        };
        Command::Submit(Box::new(spec), prompt, hashes)
    };
    // One SubmitBatch: a chained request, one without a chain, another chained, and
    // one whose prompt fills no block: its chain has no hashes, and takes no frame.
    let commands = vec![
        submit(1, vec![1, 2, 3], 1),
        submit(2, vec![4, 5], 0),
        submit(3, vec![6, 7, 8, 9], 2),
        submit(4, vec![10], 2),
    ];
    let [message]: [Frames; 1] = encode(commands, false).try_into().expect("one message");
    assert_eq!(message.frames.len(), 1 + 4 + 2);
    let message = Inbound::decode(message.frames).unwrap();
    let Body::Submit(batch) = &message.body else {
        panic!("{:?}", message.body);
    };
    let read: Vec<_> = batch
        .requests
        .iter()
        .map(|spec| {
            let chain = spec.prompt_hash_chain.as_ref();
            (
                message.tokens(spec.prompt_token_ids.as_ref()).unwrap(),
                chain.map(|chain| message.buffer(chain.hashes.as_ref()).unwrap().to_vec()),
            )
        })
        .collect();
    let expected = [
        (vec![1, 2, 3], Some(hash_chain::block_hashes(&[1, 2, 3], 1))),
        (vec![4, 5], None),
        (
            vec![6, 7, 8, 9],
            Some(hash_chain::block_hashes(&[6, 7, 8, 9], 2)),
        ),
        (vec![10], Some(Vec::new())),
    ];
    assert_eq!(read, expected);
    assert_eq!(batch.requests[3].prompt_hash_chain.unwrap().hashes, None);
    assert_eq!(read[0].1.as_ref().unwrap().len(), 24);
}

/// The value under `key` in `map`, a map Value.
fn entry<'a>(map: &'a mut pb::Value, key: &str) -> &'a mut pb::Value {
    let Some(Kind::MapValue(map)) = &mut map.kind else {
        panic!("not a map");
    };
    let named = |e: &&mut pb::MapEntry| {
        matches!(e.key.as_ref().and_then(|k| k.kind.as_ref()),
            Some(Kind::StringValue(name)) if name == key)
    };
    let found = map.entries.iter_mut().find(named).expect("no such key");
    found.value.as_mut().expect("an entry with no value")
}

#[tokio::test]
async fn block_ids_go_packed_only_to_an_instance_that_reads_them() {
    let kv = serde_json::json!({"do_remote_prefill": true, "remote_block_ids": [7, 8, 9]});
    for (info, packed) in [
        (r#"{"packed_int_lists": true}"#, true),
        ("{}", false), // an ATOM that reads none
        (r#"{"packed_int_lists": false}"#, false),
        (r#"{"packed_int_lists": 1}"#, false),
    ] {
        let (ranks, mut calls) = instance_with(info).await;
        let sessions = AtomSessions::default();
        let mut sent = spec("a");
        sent.kv_transfer_params = Some(request::value(&kv).unwrap());
        let first = sessions.submit(&ranks[0], sent, vec![1, 2], true);
        let (mut call, _a) = opening(&mut calls, PROTOCOL_VERSION, first).await;
        // Whatever the instance reads, the call says it reads them.
        let says = call
            .metadata
            .get(PACKED_INTS_METADATA)
            .map(|v| v.to_str().unwrap());
        assert_eq!(says, Some("1"));
        let message = next(&mut call).await;
        let Body::Submit(batch) = &message.body else {
            panic!("expected a SubmitBatch, got {:?}", message.body);
        };
        let mut read = batch.requests[0].kv_transfer_params.clone().unwrap();
        assert_eq!(json(&read, &message).unwrap(), kv, "{info}");
        let ids = &entry(&mut read, "remote_block_ids").kind;
        assert_eq!(matches!(ids, Some(Kind::IntListValue(_))), packed, "{info}");
    }
}

#[test]
fn block_ids_ride_packed_in_the_frames_after_their_prompt() {
    let submit = |id: u64, prompt: Vec<u32>, block: u32, kv: Json| {
        let mut spec = spec("r");
        spec.seq_id = id;
        spec.kv_transfer_params = Some(request::value(&kv).unwrap());
        let (chain, hashes) = hash_chain::prompt_hash_chain(&prompt, block).unzip();
        spec.prompt_hash_chain = chain;
        Command::Submit(Box::new(spec), prompt, hashes.unwrap_or_default())
    };
    let first = serde_json::json!({
        "remote_block_ids": [3, -4, 1_i64 << 40],
        "remote_swa_block_ids": [],
        "draft_token_ids": [8],
        "endpoint": {"remote_block_ids": [5], "ports": [1, 2]},
        "remote_engine_id": "p0",
    });
    let second = serde_json::json!({"remote_block_ids": [6], "remote_swa_block_ids": [1, "x"]});
    let commands = || {
        vec![
            submit(1, vec![1, 2], 1, first.clone()),
            submit(2, vec![4], 0, second.clone()),
        ]
    };
    let [message]: [Frames; 1] = encode(commands(), true).try_into().expect("one message");
    // First's prompt, hashes, two lists; second's prompt, one list.
    assert_eq!(message.frames.len(), 1 + 4 + 2);
    assert_eq!(
        message.frames[3],
        [3_i64, -4, 1 << 40].map(i64::to_le_bytes).concat()
    );
    let message = Inbound::decode(message.frames).unwrap();
    let Body::Submit(batch) = &message.body else {
        panic!("{:?}", message.body);
    };
    let [one, two] = &batch.requests[..] else {
        panic!("{batch:?}");
    };
    assert_eq!(
        message.tokens(one.prompt_token_ids.as_ref()).unwrap(),
        [1, 2]
    );
    assert_eq!(message.tokens(two.prompt_token_ids.as_ref()).unwrap(), [4]);
    for (spec, kv) in [(one, &first), (two, &second)] {
        assert_eq!(
            &json(spec.kv_transfer_params.as_ref().unwrap(), &message).unwrap(),
            kv
        );
    }
    let (mut one, mut two) = (one.clone(), two.clone());
    let one = one.kv_transfer_params.as_mut().unwrap();
    let kind = |value: &pb::Value| match &value.kind {
        Some(Kind::IntListValue(r)) => format!("frame {}", r.frame),
        Some(Kind::ListValue(_)) => "list".to_string(),
        other => format!("{other:?}"),
    };
    assert_eq!(kind(entry(one, "remote_block_ids")), "frame 3");
    assert_eq!(kind(entry(one, "remote_swa_block_ids")), "list"); // empty
    assert_eq!(kind(entry(one, "draft_token_ids")), "list");
    let endpoint = entry(one, "endpoint");
    assert_eq!(kind(entry(endpoint, "remote_block_ids")), "frame 4");
    assert_eq!(kind(entry(endpoint, "ports")), "list");
    let two = two.kv_transfer_params.as_mut().unwrap();
    assert_eq!(kind(entry(two, "remote_block_ids")), "frame 6");
    assert_eq!(kind(entry(two, "remote_swa_block_ids")), "list"); // not all ints

    // An instance that does not read them gets each id as a Value.
    let [message]: [Frames; 1] = encode(commands(), false).try_into().expect("one message");
    assert_eq!(message.frames.len(), 1 + 3);
}

#[test]
fn packed_ids_in_a_completion_read_back_as_the_json_list_they_stand_for() {
    let (commands, _queued) = mpsc::unbounded_channel();
    let (session, _) = Session::new(Arc::new(Mutex::new(Routes::default())), commands);
    let completed = |ids: pb::BufferRef| {
        let mut stream = session.submit(spec("p"), vec![1], false).unwrap();
        let kv = serde_json::json!({"remote_block_ids": [], "remote_engine_id": "p0"});
        let mut kv = request::value(&kv).unwrap();
        entry(&mut kv, "remote_block_ids").kind = Some(Kind::IntListValue(ids));
        let item = pb::Completion {
            kv_transfer_params_output: Some(kv),
            ..completion(stream.seq_id, "stop")
        };
        let ids = [3_i64, -4, 1 << 40].map(i64::to_le_bytes).concat();
        let body = Body::Completions(pb::Completions { items: vec![item] });
        let message = Inbound::decode(wire::encode(body, vec![ids])).unwrap();
        let routed = session.routes.lock().route(&message);
        routed.map(|_| match stream.rx.try_recv() {
            Ok(Ok(GenerateResponse {
                response: Some(Response::Complete(complete)),
            })) => complete.kv_transfer_params_json.unwrap(),
            other => panic!("{other:?}"),
        })
    };
    let ids = |frame, offset, nbytes| pb::BufferRef {
        frame,
        offset,
        nbytes,
    };
    let kv = completed(ids(1, 8, 16)).unwrap();
    let expected = serde_json::json!({
        "remote_block_ids": [-4, 1_i64 << 40],
        "remote_engine_id": "p0",
    });
    assert_eq!(serde_json::from_str::<Json>(&kv).unwrap(), expected);
    // One it cannot read fails the Session, as any message it cannot read does.
    assert!(completed(ids(2, 0, 8))
        .unwrap_err()
        .contains("missing frame 2"));
    assert!(completed(ids(1, 0, 12))
        .unwrap_err()
        .contains("multiple of 8"));
}

#[test]
fn a_hash_chain_counts_in_the_bytes_a_request_holds_unsent() {
    let (commands, _queued) = mpsc::unbounded_channel();
    let (mut session, _) = Session::new(Arc::new(Mutex::new(Routes::default())), commands);
    session.offers.hash_block_size = 2;
    let prompt = vec![1, 2, 3, 4, 5];
    let (chain, hashes) = hash_chain::prompt_hash_chain(&prompt, 2).unwrap();
    let mut sent = spec("a");
    sent.prompt_hash_chain = Some(chain);
    let _stream = session.submit(spec("a"), prompt, true).unwrap();
    assert_eq!(hashes.len(), 16);
    let held = session.routes.lock().unsent_bytes;
    assert_eq!(held, 4 * 5 + 16 + sent.encoded_len());
}

#[test]
fn a_finished_stream_dropped_after_its_seq_id_is_reused_aborts_nothing() {
    let (commands, mut queued) = mpsc::unbounded_channel();
    let routes = Arc::new(Mutex::new(Routes::default()));
    let (session, _) = Session::new(routes, commands);
    // What the writer sends of the queue, taking each prompt.
    let mut sent = || {
        let queued: Vec<_> = std::iter::from_fn(|| queued.try_recv().ok()).collect();
        session.routes.lock().take_unsent(queued)
    };
    let finished = session.submit(spec("finished"), vec![1], true).unwrap();
    assert!(matches!(&sent()[..], [Command::Submit(..)]));
    let ended = done(vec![(completion(finished.seq_id, "eos"), Vec::new())]);
    let ended = Inbound::decode(ended.unwrap().frames).unwrap();
    session.routes.lock().route(&ended).unwrap();
    // The allocator has wrapped around to the finished request's seq_id.
    session.routes.lock().next_seq_id = finished.seq_id;
    let reused = session.submit(spec("reused"), vec![2], true).unwrap();
    assert_eq!(reused.seq_id, finished.seq_id);
    assert!(matches!(&sent()[..], [Command::Submit(..)]));

    drop(finished);
    assert!(sent().is_empty());
    // Dropped unfinished, the request now holding the seq_id is aborted.
    drop(reused);
    assert!(matches!(&sent()[..], [Command::Abort(0)]));
}

/// The budget bytes a request with `spec(name)` and an `ids`-long prompt holds unsent.
fn unsent_bytes(name: &str, ids: usize) -> usize {
    4 * ids + spec(name).encoded_len()
}

#[test]
fn unsent_requests_are_bounded_and_a_dropped_unsent_request_is_not_sent() {
    let (commands, mut queued) = mpsc::unbounded_channel();
    let routes = Routes {
        unsent_budget: unsent_bytes("first", 2) + unsent_bytes("secnd", 2),
        ..Default::default()
    };
    let (session, _) = Session::new(Arc::new(Mutex::new(routes)), commands);
    // ATOM reads nothing: two requests fill the budget, a third is refused.
    let first = session.submit(spec("first"), vec![1, 2], true).unwrap();
    let second = session.submit(spec("secnd"), vec![3, 4], true).unwrap();
    let refused = session.submit(spec("third"), vec![5], true);
    assert!(
        matches!(&refused, Err(EngineError::Http { status, .. }) if status.as_u16() == 503),
        "{:?}",
        refused.err()
    );

    // Dropped unsent, a request frees its prompt and seq_id and sends no Abort...
    let first_id = first.seq_id;
    drop(first);
    assert!(!session.routes.lock().open.contains_key(&first_id));
    // ...but its spec is still queued, so its bytes stay held until the writer runs.
    assert!(session.submit(spec("third"), vec![5], true).is_err());
    let waiting: Vec<_> = std::iter::from_fn(|| queued.try_recv().ok()).collect();
    let sent = session.routes.lock().take_unsent(waiting);
    let third = session.submit(spec("third"), vec![5], true).unwrap();
    let waiting: Vec<_> = std::iter::from_fn(|| queued.try_recv().ok()).collect();
    let sent: Vec<_> = sent
        .into_iter()
        .chain(session.routes.lock().take_unsent(waiting))
        .map(|command| match command {
            Command::Submit(spec, prompt, _) => (spec.seq_id, prompt),
            _ => panic!("only Submits were queued"),
        })
        .collect();
    // The writer sends only the requests still waiting, with their prompts.
    assert_eq!(sent, [(second.seq_id, vec![3, 4]), (third.seq_id, vec![5])]);
    assert_eq!(session.routes.lock().unsent_bytes, 0);
}

#[test]
fn a_first_request_larger_than_the_budget_is_refused() {
    let (commands, _queued) = mpsc::unbounded_channel();
    let routes = Routes {
        unsent_budget: unsent_bytes("big", 2) - 1,
        ..Default::default()
    };
    let (session, _) = Session::new(Arc::new(Mutex::new(routes)), commands);
    let refused = session.submit(spec("big"), vec![1, 2], true);
    assert!(
        matches!(&refused, Err(EngineError::Http { status, .. }) if status.as_u16() == 400),
        "{:?}",
        refused.err()
    );
    assert_eq!(session.routes.lock().unsent_bytes, 0);
    assert!(session.submit(spec("big"), vec![1], true).is_ok());
}

#[test]
fn requests_cancelled_while_the_writer_stalls_cannot_queue_without_bound() {
    let (commands, mut queued) = mpsc::unbounded_channel();
    let routes = Routes {
        unsent_budget: 2 * unsent_bytes("r", 1),
        ..Default::default()
    };
    let (session, _) = Session::new(Arc::new(Mutex::new(routes)), commands);
    // The writer stalls; each request is cancelled at once, its spec left queued.
    let cancelled = (0..10)
        .take_while(|_| session.submit(spec("r"), vec![1], true).is_ok())
        .count();
    assert_eq!(cancelled, 2);
    // Once the writer discards them, requests are taken again.
    let waiting: Vec<_> = std::iter::from_fn(|| queued.try_recv().ok()).collect();
    assert_eq!(waiting.len(), 2);
    assert!(session.routes.lock().take_unsent(waiting).is_empty());
    assert!(session.submit(spec("r"), vec![1], true).is_ok());
}

#[test]
fn a_dropped_request_that_does_not_stream_keeps_its_seq_id_but_no_ids() {
    let (commands, mut queued) = mpsc::unbounded_channel();
    let (session, _) = Session::new(Arc::new(Mutex::new(Routes::default())), commands);
    let dropped = session.submit(spec("dropped"), vec![1], false).unwrap();
    let waiting: Vec<_> = std::iter::from_fn(|| queued.try_recv().ok()).collect();
    session.routes.lock().take_unsent(waiting);
    let seq_id = dropped.seq_id;
    let deliver = |ids| {
        let message = Inbound::decode(step(&[(seq_id, ids, 0)]).unwrap().frames);
        session.routes.lock().route(&message.unwrap()).unwrap();
    };
    deliver(vec![7; 64]);
    drop(dropped);
    // Its drop frees the ids it collected, with no step after it.
    assert_eq!(session.routes.lock().open[&seq_id].ids.capacity(), 0);

    // Its Abort is not yet read: the steps before it still reach the request.
    deliver(vec![7; 64]);
    let routes = session.routes.lock();
    assert!(routes.open[&seq_id].ids.is_empty());
    assert_eq!(routes.open[&seq_id].completion_tokens, 128);
}

#[test]
fn a_stream_left_unread_fails_alone_and_is_aborted_once_keeping_its_seq_id() {
    let (commands, mut queued) = mpsc::unbounded_channel();
    let routes = Arc::new(Mutex::new(Routes::default()));
    let (session, _) = Session::new(routes, commands);
    let mut unread = session.submit(spec("unread"), vec![1], true).unwrap();
    let mut read = session.submit(spec("read"), vec![2], true).unwrap();
    let (unread_id, read_id) = (unread.seq_id, read.seq_id);
    let decoded = |message: Result<Frames, Status>| Inbound::decode(message.unwrap().frames);

    // Each step reaches both; only `read` is read.
    let mut aborted = Vec::new();
    for _ in 0..ROUTE_BUFFER + 10 {
        let message = decoded(step(&[(unread_id, vec![7], 0), (read_id, vec![8], 0)]));
        aborted.extend(session.routes.lock().route(&message.unwrap()).unwrap());
        assert!(matches!(read.rx.try_recv(), Ok(Ok(_))));
    }
    assert_eq!(aborted, [unread_id]);
    let outputs: Vec<_> = std::iter::from_fn(|| unread.rx.try_recv().ok()).collect();
    assert_eq!(outputs.len(), ROUTE_BUFFER);
    assert!(outputs[..ROUTE_BUFFER - 1].iter().all(Result::is_ok));
    assert!(
        matches!(outputs.last(), Some(Err(status)) if status.code() == tonic::Code::ResourceExhausted)
    );

    // Its seq_id is held until its Completion, which it is not sent; dropped, it sends
    // no second Abort.
    assert!(session.routes.lock().open.contains_key(&unread_id));
    let ended = decoded(done(vec![(completion(unread_id, "abort"), Vec::new())]));
    session.routes.lock().route(&ended.unwrap()).unwrap();
    assert!(!session.routes.lock().open.contains_key(&unread_id));
    assert!(unread.rx.try_recv().is_err());
    let _ = std::iter::from_fn(|| queued.try_recv().ok()).count();
    drop(unread);
    assert!(queued.try_recv().is_err());
}

/// The next request `call` is sent, alone in its SubmitBatch, and its prompt.
async fn sent(call: &mut Call) -> (pb::RequestSpec, Vec<u32>) {
    let message = next(call).await;
    let Body::Submit(batch) = &message.body else {
        panic!("expected a SubmitBatch, got {:?}", message.body);
    };
    let [spec] = &batch.requests[..] else {
        panic!("expected one request, got {batch:?}");
    };
    let prompt = message.tokens(spec.prompt_token_ids.as_ref()).unwrap();
    (spec.clone(), prompt)
}

#[tokio::test]
async fn a_preload_is_an_instruction_to_the_rank_answered_with_what_its_cache_holds() {
    let (ranks, mut calls) = instance_with(r#"{"preload": true}"#).await;
    let sessions = AtomSessions::default();
    let (mut call, held) = tokio::join!(
        async {
            let mut call = accept(&mut calls, PROTOCOL_VERSION).await;
            let (spec, prompt) = sent(&mut call).await;
            // The rank it is for, and nothing of a request to generate.
            assert!(spec.preload);
            assert_eq!(spec.data_parallel_rank, Some(1));
            assert_eq!((spec.sampling, spec.kv_transfer_params), (None, None));
            assert_eq!(prompt, vec![7, 8, 9, 10]);
            let answer = pb::Completion {
                num_cached_tokens: 3,
                ..completion(spec.seq_id, "preload")
            };
            call.outbound
                .send(done(vec![(answer, Vec::new())]))
                .unwrap();
            call
        },
        sessions.preload(&ranks[1], vec![7, 8, 9, 10]),
    );
    assert_eq!(held.unwrap(), Some(3));

    // One the rank refuses fails, as a request it refuses does.
    let (refused, _) = tokio::join!(sessions.preload(&ranks[0], vec![7, 8]), async {
        let (spec, _) = sent(&mut call).await;
        assert_eq!(spec.data_parallel_rank, Some(0));
        let item = pb::RejectedRequest {
            seq_id: spec.seq_id,
            reason: "a Preload instruction carries no grammar".into(),
            code: Code::Invalid as i32,
        };
        let rejected = pb::Rejected { items: vec![item] };
        call.outbound
            .send(frames(Body::Rejected(rejected), Vec::new()))
            .unwrap();
    });
    assert!(
        matches!(refused, Err(EngineError::Http { .. })),
        "{refused:?}"
    );
}

#[tokio::test]
async fn no_preload_goes_to_an_instance_that_does_not_say_it_reads_one() {
    for info in ["{}", r#"{"preload": false}"#, r#"{"preload": "true"}"#] {
        let (ranks, mut calls) = instance_with(info).await;
        let sessions = AtomSessions::default();
        let (mut call, held) = tokio::join!(
            accept(&mut calls, PROTOCOL_VERSION),
            timeout(HANG, sessions.preload(&ranks[0], vec![7, 8, 9])),
        );
        let held = held.expect("the preload waited for an answer");
        assert_eq!(held.unwrap(), None, "{info}");
        // The Session is open and has sent nothing: the next request is its first.
        let _stream = submit(&sessions, &ranks[0], "after", vec![1], true).await;
        let (spec, _) = sent(&mut call).await;
        assert_eq!(spec.external_request_id.as_deref(), Some("after"));
    }
}

/// Requests through the gRPC routers built from a config with `atom_grpc_session`:
/// a chat alone, then ATOM pairs in relay and in chunked transfer.
mod routed {
    use axum::body::to_bytes;
    use axum::response::Response as HttpResponse;
    use serde_json::json;
    use tokio::task::JoinHandle;

    use super::*;
    use crate::app_context::AppContext;
    use crate::config::types::AtomPreloadConfig;
    use crate::core::{BasicWorkerBuilder, WorkerType};
    use crate::protocols::chat::ChatCompletionRequest;
    use crate::routers::grpc::{
        engine::atom::request::value, pd_router::GrpcPDRouter, router::GrpcRouter,
    };
    use crate::routers::{test_mocks, RouterTrait};

    const PREFILL: WorkerType = WorkerType::Prefill {
        bootstrap_port: None,
    };

    fn worker(url: &str, kind: WorkerType) -> Arc<dyn Worker> {
        let worker = BasicWorkerBuilder::new(url)
            .worker_type(kind)
            .connection_mode(ConnectionMode::Grpc { port: None })
            .runtime_type(RuntimeType::Atom)
            .model_id("m")
            // An ATOM worker reporting none has its chats refused.
            .label("chat_template", "{{ messages }}")
            .build();
        Arc::new(worker)
    }

    /// `context` with `--atom-grpc-session`, `workers` registered.
    fn over_sessions(context: Arc<AppContext>, workers: &[&Arc<dyn Worker>]) -> Arc<AppContext> {
        preloading(context, workers, None)
    }

    /// `over_sessions`, with `--atom-prefill-preload` as `preload` says.
    fn preloading(
        mut context: Arc<AppContext>,
        workers: &[&Arc<dyn Worker>],
        preload: Option<AtomPreloadConfig>,
    ) -> Arc<AppContext> {
        let config = &mut Arc::get_mut(&mut context).unwrap().router_config;
        config.atom_grpc_session = true;
        config.atom_prefill_preload = preload;
        for worker in workers {
            test_mocks::app_context::register_worker(&context, Arc::clone(worker));
        }
        context
    }

    /// A /generate request for prompt [7, 8, 9] with `max_new_tokens` 8 through the
    /// gRPC P/D router over `workers`, under way.
    async fn generate(workers: &[&Arc<dyn Worker>], stream: bool) -> JoinHandle<HttpResponse> {
        generate_preloading(workers, stream, None).await
    }

    /// `generate`, with `--atom-prefill-preload` as `preload` says.
    async fn generate_preloading(
        workers: &[&Arc<dyn Worker>],
        stream: bool,
        preload: Option<AtomPreloadConfig>,
    ) -> JoinHandle<HttpResponse> {
        let registry = test_mocks::tokenizer_registry_with("m");
        let context = test_mocks::app_context_with_tokenizer_registry(registry);
        let router = GrpcPDRouter::new(&preloading(context, workers, preload))
            .await
            .unwrap();
        let body = json!({
            "rid": "atom-req", "input_ids": [7, 8, 9], "stream": stream,
            "sampling_params": {"max_new_tokens": 8},
        });
        let body = serde_json::from_value(body).unwrap();
        tokio::spawn(async move { router.route_generate(None, &body, Some("m")).await })
    }

    /// `request`'s status and body, once its response has ended.
    async fn respond(request: JoinHandle<HttpResponse>) -> (StatusCode, String) {
        let response = timeout(HANG, request).await.expect("the request hung");
        let response = response.unwrap();
        let status = response.status();
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        (status, String::from_utf8(body.to_vec()).unwrap())
    }

    /// The one request `call`'s next SubmitBatch carries, its prompt, and its
    /// kv_transfer_params as JSON, null when it has none.
    async fn one_request(call: &mut Call) -> (pb::RequestSpec, Vec<u32>, Json) {
        let message = next(call).await;
        let Body::Submit(batch) = &message.body else {
            panic!("expected a SubmitBatch, got {:?}", message.body);
        };
        let [spec] = &batch.requests[..] else {
            panic!("expected one request, got {batch:?}");
        };
        let prompt = message.tokens(spec.prompt_token_ids.as_ref()).unwrap();
        let kv = spec
            .kv_transfer_params
            .as_ref()
            .map(|kv| json(kv, &message));
        (
            spec.clone(),
            prompt,
            kv.transpose().unwrap().unwrap_or_default(),
        )
    }

    fn max_tokens(spec: &pb::RequestSpec) -> Option<i64> {
        spec.sampling.as_ref().unwrap().max_tokens
    }

    /// A chat for `m` through `router`, under way.
    fn chat(router: &Arc<GrpcRouter>) -> JoinHandle<HttpResponse> {
        let chat = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
        let chat: ChatCompletionRequest = serde_json::from_value(chat).unwrap();
        let router = router.clone();
        tokio::spawn(async move { router.route_chat(None, &chat, Some("m")).await })
    }

    #[tokio::test]
    async fn a_removed_instances_session_is_released() {
        let (old_url, _, mut old_calls) = serve("{}").await;
        let (new_url, _, mut new_calls) = serve("{}").await;
        let old = worker(&old_url, WorkerType::Regular);
        let context = test_mocks::app_context_with_hf_tokenizer("m");
        let context = over_sessions(context, &[&old]);
        let router = Arc::new(GrpcRouter::new(&context).await.unwrap());

        let request = chat(&router);
        let mut old_call = accept(&mut old_calls, PROTOCOL_VERSION).await;
        let (spec, _, _) = one_request(&mut old_call).await;
        let ended = done(vec![(completion(spec.seq_id, "eos"), vec![11])]);
        old_call.outbound.send(ended).unwrap();
        assert_eq!(respond(request).await.0, StatusCode::OK);

        // The worker is replaced at another URL; past the sweep interval, the next
        // request releases the old instance's Session, whose call ends.
        context.worker_registry.remove_by_url(old.url());
        let new = worker(&new_url, WorkerType::Regular);
        test_mocks::app_context::register_worker(&context, Arc::clone(&new));
        tokio::time::sleep(SWEEP + Duration::from_millis(100)).await;
        let request = chat(&router);
        let mut new_call = accept(&mut new_calls, PROTOCOL_VERSION).await;
        let (spec, _, _) = one_request(&mut new_call).await;
        let sent = timeout(Duration::from_secs(5), old_call.inbound.message()).await;
        let sent = sent.expect("the removed instance's Session stayed open");
        assert!(!matches!(sent, Ok(Some(_))), "{sent:?}");
        let ended = done(vec![(completion(spec.seq_id, "eos"), vec![11])]);
        new_call.outbound.send(ended).unwrap();
        assert_eq!(respond(request).await.0, StatusCode::OK);
    }

    /// A chat sampling two choices runs over Generate, as without `--atom-grpc-session`:
    /// the Session serves one sequence a request.
    #[tokio::test]
    async fn a_chat_sampling_two_choices_runs_over_generate() {
        let (url, fake, mut calls) = serve("{}").await;
        let context = test_mocks::app_context_with_hf_tokenizer("m");
        let context = over_sessions(context, &[&worker(&url, WorkerType::Regular)]);
        let router = GrpcRouter::new(&context).await.unwrap();
        let chat = json!({
            "model": "m", "messages": [{"role": "user", "content": "hi"}],
            "n": 2, "temperature": 0.7,
        });
        let chat: ChatCompletionRequest = serde_json::from_value(chat).unwrap();
        let request = tokio::spawn(async move { router.route_chat(None, &chat, Some("m")).await });
        let (status, body) = respond(request).await;
        let body: Json = serde_json::from_str(&body).unwrap();
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["choices"].as_array().map(Vec::len), Some(2), "{body}");
        assert_eq!(fake.generated.lock().len(), 1);
        assert!(calls.try_recv().is_err(), "a Session was opened");
    }

    #[tokio::test]
    async fn a_chat_runs_over_the_session_after_atom_prepares_its_structured_output() {
        let (url, fake, mut calls) = serve("{}").await;
        let context = test_mocks::app_context_with_hf_tokenizer("m");
        let context = over_sessions(context, &[&worker(&url, WorkerType::Regular)]);
        let router = GrpcRouter::new(&context).await.unwrap();
        let format = json!({"type": "json_schema", "json_schema": {"name": "a", "schema": {}}});
        let chat = json!({
            "model": "m", "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 8, "response_format": format,
        });
        let chat: ChatCompletionRequest = serde_json::from_value(chat).unwrap();
        let mut headers = http::HeaderMap::new();
        headers.insert("x-session-id", "turns".parse().unwrap());
        headers.insert("x-dynamo-parent-session-id", "root".parse().unwrap());
        let request = tokio::spawn(async move {
            let headers = Some(&headers);
            router.route_chat(headers, &chat, Some("m")).await
        });

        let mut call = accept(&mut calls, PROTOCOL_VERSION).await;
        let (spec, _, _) = one_request(&mut call).await;
        // ATOM was asked first, with the chat's fields and the request's own.
        let asked = fake.asked.lock().clone();
        let [asked] = &asked[..] else {
            panic!("{asked:?}")
        };
        let carried = asked.structured_output.as_ref().unwrap();
        let carried_format = carried.response_format_json.as_deref().unwrap();
        assert_eq!(
            serde_json::from_str::<Json>(carried_format).unwrap(),
            format
        );
        let id = spec.external_request_id.as_deref().unwrap();
        assert!(id.starts_with("chatcmpl-"), "{id}");
        assert_eq!(max_tokens(&spec), Some(8));
        // The session ids its headers carry, as Generate's request has them.
        let ids = (
            spec.dp_session_id.as_deref(),
            spec.dp_parent_session_id.as_deref(),
        );
        assert_eq!(ids, (Some("turns"), Some("root")));
        // The RequestSpec's sampling is the request's, with the fields ATOM derived.
        let derived = derived();
        let expected = pb::SamplingParams {
            required_channel: derived.required_channel,
            json_schema: derived.json_schema,
            structured_tool_format: derived.structured_tool_format,
            structured_reasoning_end: derived.structured_reasoning_end,
            ..asked.sampling.clone().unwrap()
        };
        assert_eq!(spec.sampling, Some(expected));

        let ended = done(vec![(completion(spec.seq_id, "eos"), vec![11])]);
        call.outbound.send(ended).unwrap();
        let (status, body) = respond(request).await;
        let body: Json = serde_json::from_str(&body).unwrap();
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["choices"][0]["finish_reason"], "stop");
    }

    /// A request carrying a StructuredOutput is sent once ATOM has prepared it: its
    /// RequestSpec's sampling is the request's, with the fields ATOM derived.
    #[tokio::test]
    async fn a_request_with_structured_output_is_sent_after_atom_prepares_it() {
        use crate::atom_engine::grpc::{Sampling, StructuredOutput};
        use crate::routers::grpc::engine::atom::AtomCalls;

        let (url, fake, mut calls) = serve("{}").await;
        let client = GrpcClient::connect(&url, "atom").await.unwrap();
        let GrpcClient::Atom(atom) = client.clone() else {
            panic!("not an ATOM client")
        };
        let worker = BasicWorkerBuilder::new(&url)
            .connection_mode(ConnectionMode::Grpc { port: None })
            .runtime_type(RuntimeType::Atom)
            .grpc_client(client)
            .build();
        let worker: Arc<dyn Worker> = Arc::new(worker);
        let format = json!({"type": "json_schema", "json_schema": {"name": "a", "schema": {}}});
        let request = GenerateRequest {
            request_id: "structured".into(),
            prompt_token_ids: vec![7, 8, 9],
            sampling: Some(Sampling {
                max_tokens: Some(8),
                ..Default::default()
            }),
            structured_output: Some(StructuredOutput {
                response_format_json: Some(format.to_string()),
                ..Default::default()
            }),
            stream: true,
            ..Default::default()
        };
        let sessions = AtomCalls::Session(Arc::new(AtomSessions::default()));
        let started = sessions.start(&worker, &atom, request);
        let (mut call, started) = tokio::join!(accept(&mut calls, PROTOCOL_VERSION), started);
        assert!(started.is_ok());
        let (spec, prompt, _) = one_request(&mut call).await;
        assert_eq!(prompt, [7, 8, 9]);

        // ATOM was asked first, with the request's StructuredOutput and its own sampling.
        let asked = fake.asked.lock().clone();
        let [asked] = &asked[..] else {
            panic!("{asked:?}")
        };
        let carried = asked.structured_output.as_ref().unwrap();
        let carried_format = carried.response_format_json.as_deref().unwrap();
        assert_eq!(
            serde_json::from_str::<Json>(carried_format).unwrap(),
            format
        );
        let derived = derived();
        let expected = pb::SamplingParams {
            required_channel: derived.required_channel,
            json_schema: derived.json_schema,
            structured_tool_format: derived.structured_tool_format,
            structured_reasoning_end: derived.structured_reasoning_end,
            ..asked.sampling.clone().unwrap()
        };
        assert_eq!(max_tokens(&spec), Some(8));
        assert_eq!(spec.sampling, Some(expected));
    }

    #[tokio::test]
    async fn a_decode_leg_is_prepared_before_its_handoff_and_starts_without_asking_again() {
        use crate::atom_engine::grpc::StructuredOutput;
        use crate::routers::grpc::engine::atom::AtomCalls;

        let (url, fake, mut calls) = serve("{}").await;
        let decode = worker(&url, WorkerType::Decode);
        let client = AtomClient::connect(&url).await.unwrap();
        let over = AtomCalls::Session(Arc::new(AtomSessions::default()));
        // What its pair gives the leg until the prefill hands off.
        let before_handoff = r#"{"do_remote_prefill":true,"do_remote_decode":false}"#;
        let request = GenerateRequest {
            request_id: "r".into(),
            prompt_token_ids: vec![1, 2],
            structured_output: Some(StructuredOutput {
                response_format_json: Some(r#"{"type":"json_object"}"#.into()),
                ..Default::default()
            }),
            kv_transfer_params_json: Some(before_handoff.into()),
            ..Default::default()
        };

        // Prepared while its prefill still runs: ATOM is asked now, with the leg's
        // kv_transfer_params as they are.
        let mut prepared = over.prepare(&client, request).await.unwrap();
        let asked = fake.asked.lock().clone();
        let [asked] = &asked[..] else {
            panic!("{asked:?}")
        };
        assert_eq!(
            asked.kv_transfer_params_json.as_deref(),
            Some(before_handoff)
        );
        assert!(prepared.request_mut().structured_output.is_none());

        // The prefill has answered: the decode starts with what was prepared, its
        // submit the first thing ATOM hears of it since.
        prepared.request_mut().kv_transfer_params_json = Some(r#"{"transfer_id":"t"}"#.into());
        let starting = prepared.start(&decode, &client);
        let (mut call, started) = tokio::join!(accept(&mut calls, PROTOCOL_VERSION), starting);
        assert!(started.is_ok());
        let (spec, prompt, kv) = one_request(&mut call).await;
        assert_eq!(fake.asked.lock().len(), 1);
        assert_eq!((prompt, kv), (vec![1, 2], json!({"transfer_id": "t"})));
        assert_eq!(spec.sampling, Some(prepared_sampling(asked)));
    }

    /// The sampling a Session submit carries for a request ATOM was `asked` to
    /// prepare: the request's own, with the fields the fake derives.
    fn prepared_sampling(asked: &PrepareStructuredOutputRequest) -> pb::SamplingParams {
        let derived = derived();
        pb::SamplingParams {
            required_channel: derived.required_channel,
            json_schema: derived.json_schema,
            structured_tool_format: derived.structured_tool_format,
            structured_reasoning_end: derived.structured_reasoning_end,
            ..asked.sampling.clone().unwrap()
        }
    }

    /// A router over the Session for a pair of `workers`.
    async fn pair_router(workers: &[&Arc<dyn Worker>]) -> Arc<GrpcPDRouter> {
        let context = test_mocks::app_context_with_hf_tokenizer("m");
        let router = GrpcPDRouter::new(&over_sessions(context, workers)).await;
        Arc::new(router.unwrap())
    }

    /// A chat with a response_format for `m` through `router`, under way: both legs
    /// carry a StructuredOutput.
    fn structured_chat_through(router: &Arc<GrpcPDRouter>) -> JoinHandle<HttpResponse> {
        let format = json!({"type": "json_schema", "json_schema": {"name": "a", "schema": {}}});
        let chat = json!({
            "model": "m", "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 8, "response_format": format,
        });
        let chat: ChatCompletionRequest = serde_json::from_value(chat).unwrap();
        let router = router.clone();
        tokio::spawn(async move { router.route_chat(None, &chat, Some("m")).await })
    }

    /// That chat through a pair of `workers` over the Session. The router, and with it
    /// the Sessions, lives as long as the request.
    async fn structured_chat(workers: &[&Arc<dyn Worker>]) -> JoinHandle<HttpResponse> {
        structured_chat_through(&pair_router(workers).await)
    }

    /// Waits until `fake` has been asked to prepare `n` requests.
    async fn asked(fake: &FakeAtom, n: usize) {
        let all = async {
            while fake.asked.lock().len() < n {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        };
        timeout(HANG, all)
            .await
            .expect("the preparation was not asked");
    }

    /// Waits until `worker` carries no load.
    async fn unloaded(worker: &Arc<dyn Worker>) {
        let idle = async {
            while worker.load() > 0 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        };
        timeout(HANG, idle).await.expect("the worker stayed loaded");
    }

    /// P's Completion of `spec`, handing off `params`.
    fn handed_off(spec: &pb::RequestSpec, params: &Json) -> Result<Frames, Status> {
        let p_done = pb::Completion {
            kv_transfer_params_output: Some(value(params).unwrap()),
            ..completion(spec.seq_id, "max_tokens")
        };
        done(vec![(p_done, vec![5])])
    }

    /// A chat through a pair's relay over the Session, to its end. `held`: D's API
    /// process answers the preparation only after P has completed.
    async fn relayed_chat(held: bool) {
        let (p_url, _, mut p_calls) = serve(r#"{"tp_size": 2, "kv_role": "kv_producer"}"#).await;
        let (d_url, d_fake, mut d_calls) = serve("{}").await;
        let hold = Arc::new(tokio::sync::Notify::new());
        if held {
            *d_fake.hold.lock() = Some(hold.clone());
        }
        let (pw, dw) = (worker(&p_url, PREFILL), worker(&d_url, WorkerType::Decode));
        let request = structured_chat(&[&pw, &dw]).await;

        let mut p_call = accept(&mut p_calls, PROTOCOL_VERSION).await;
        let (p_spec, _, _) = one_request(&mut p_call).await;
        // D is asked while P still prefills, for a P/D leg whose params are to come.
        asked(&d_fake, 1).await;
        let kv = d_fake.asked.lock()[0].kv_transfer_params_json.clone();
        assert_eq!(
            serde_json::from_str::<Json>(&kv.unwrap()).unwrap(),
            json!({"do_remote_prefill": true, "do_remote_decode": false})
        );
        assert_eq!((pw.load(), dw.load()), (1, 1));

        let params = json!({"remote_host": "10.0.0.1"});
        p_call.outbound.send(handed_off(&p_spec, &params)).unwrap();
        if held {
            // P's load ends at its Completion; D's submit waits for the preparation.
            unloaded(&pw).await;
            assert!(d_calls.try_recv().is_err());
            hold.notify_one();
        }
        // D is submitted with what was prepared and P's params, and is not asked again.
        let mut d_call = accept(&mut d_calls, PROTOCOL_VERSION).await;
        let (d_spec, _, d_kv) = one_request(&mut d_call).await;
        assert_eq!((pw.load(), dw.load()), (0, 1));
        let enriched = json!({
            "remote_host": "10.0.0.1", "remote_dp_size": 1, "remote_tp_size": 2,
        });
        assert_eq!(d_kv, enriched);
        let asked = d_fake.asked.lock().clone();
        let [asked] = &asked[..] else {
            panic!("{asked:?}")
        };
        assert_eq!(d_spec.sampling, Some(prepared_sampling(asked)));

        let d_done = done(vec![(completion(d_spec.seq_id, "eos"), vec![21])]);
        d_call.outbound.send(d_done).unwrap();
        let (status, body) = respond(request).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!((pw.load(), dw.load()), (0, 0));
    }

    #[tokio::test]
    async fn a_pairs_decode_is_prepared_while_prefill_runs_and_starts_with_what_was_prepared() {
        relayed_chat(false).await;
    }

    #[tokio::test]
    async fn a_pairs_decode_waits_for_a_preparation_that_answers_after_prefill() {
        relayed_chat(true).await;
    }

    #[tokio::test]
    async fn a_refused_preparation_ends_the_pair_while_prefill_runs_and_hangs_up_on_it() {
        let (p_url, _, mut p_calls) = serve(r#"{"tp_size": 2, "kv_role": "kv_producer"}"#).await;
        let (d_url, d_fake, mut d_calls) = serve("{}").await;
        // D's API process refuses the preparation, once P has the request.
        let hold = Arc::new(tokio::sync::Notify::new());
        *d_fake.hold.lock() = Some(hold.clone());
        *d_fake.refusal.lock() = Some("no grammar on a P/D leg".into());
        let (pw, dw) = (worker(&p_url, PREFILL), worker(&d_url, WorkerType::Decode));
        // The router outlives the request: P's Session is read after the answer, and a
        // router dropped with its request closes the Session with the abort still unsent.
        let router = pair_router(&[&pw, &dw]).await;
        let request = structured_chat_through(&router);

        let mut p_call = accept(&mut p_calls, PROTOCOL_VERSION).await;
        let (p_spec, _, _) = one_request(&mut p_call).await;
        asked(&d_fake, 1).await;
        assert_eq!((pw.load(), dw.load()), (1, 1));
        hold.notify_one();

        // The refusal is the pair's answer, with ATOM's status, while P still prefills:
        // P's request is aborted and D was sent none.
        let (status, body) = respond(request).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert!(body.contains("no grammar on a P/D leg"), "{body}");
        let message = next(&mut p_call).await;
        assert!(
            matches!(&message.body, Body::Abort(abort) if abort.seq_ids == [p_spec.seq_id]),
            "{:?}",
            message.body
        );
        assert!(d_calls.try_recv().is_err());
        assert_eq!((pw.load(), dw.load()), (0, 0));
    }

    #[tokio::test]
    async fn a_failed_preparation_ends_the_pair_as_a_decode_failure_and_hangs_up_on_prefill() {
        use crate::config::types::RetryConfig;

        let (p_url, _, mut p_calls) = serve(r#"{"tp_size": 2, "kv_role": "kv_producer"}"#).await;
        let (d_url, d_fake, mut d_calls) = serve("{}").await;
        // D's API process fails each preparation, as a server that is down, once P has
        // the request.
        let hold = Arc::new(tokio::sync::Notify::new());
        *d_fake.hold.lock() = Some(hold.clone());
        *d_fake.failure.lock() = Some("the API process is gone".into());
        let (pw, dw) = (worker(&p_url, PREFILL), worker(&d_url, WorkerType::Decode));
        // The router outlives the request: P's Session is read after the answer.
        let router = pair_router(&[&pw, &dw]).await;
        let request = structured_chat_through(&router);

        // A transport error is a decode's 502, which the router retries. Every attempt
        // ends at the failed preparation while P still prefills: P's request is aborted.
        let mut p_call = accept(&mut p_calls, PROTOCOL_VERSION).await;
        for attempt in 1..=RetryConfig::default().max_retries as usize {
            let (p_spec, _, _) = one_request(&mut p_call).await;
            asked(&d_fake, attempt).await;
            hold.notify_one();
            let message = next(&mut p_call).await;
            assert!(
                matches!(&message.body, Body::Abort(abort) if abort.seq_ids == [p_spec.seq_id]),
                "{:?}",
                message.body
            );
        }
        let (status, body) = respond(request).await;
        assert_eq!(status, StatusCode::BAD_GATEWAY, "{body}");
        assert!(body.contains("Decode server error"), "{body}");
        assert!(body.contains("the API process is gone"), "{body}");
        // D was sent no request, and neither worker stays loaded.
        assert!(d_calls.try_recv().is_err());
        assert_eq!((pw.load(), dw.load()), (0, 0));
    }

    #[tokio::test]
    async fn a_prefill_that_hands_nothing_off_ends_the_pair_without_waiting_for_decodes_preparation(
    ) {
        use crate::config::types::RetryConfig;

        let (p_url, _, mut p_calls) = serve(r#"{"tp_size": 2, "kv_role": "kv_producer"}"#).await;
        let (d_url, d_fake, mut d_calls) = serve("{}").await;
        // D's API process never answers a preparation.
        *d_fake.hold.lock() = Some(Arc::new(tokio::sync::Notify::new()));
        let (pw, dw) = (worker(&p_url, PREFILL), worker(&d_url, WorkerType::Decode));
        let request = structured_chat(&[&pw, &dw]).await;

        // P completes without kv_transfer_params: the HTTP router's 502, which the
        // router retries. Every attempt ends at P's answer, its preparation unanswered.
        let mut p_call = accept(&mut p_calls, PROTOCOL_VERSION).await;
        for attempt in 1..=RetryConfig::default().max_retries as usize {
            let (p_spec, _, _) = one_request(&mut p_call).await;
            asked(&d_fake, attempt).await;
            let p_done = done(vec![(completion(p_spec.seq_id, "max_tokens"), vec![5])]);
            p_call.outbound.send(p_done).unwrap();
        }
        let (status, body) = respond(request).await;
        assert_eq!(status, StatusCode::BAD_GATEWAY, "{body}");
        assert!(body.contains("missing kv_transfer_params"), "{body}");
        assert!(d_calls.try_recv().is_err());
        assert_eq!((pw.load(), dw.load()), (0, 0));
    }

    #[tokio::test]
    async fn a_prefill_that_fails_ends_the_pair_without_waiting_for_decodes_preparation() {
        let (p_url, _, mut p_calls) = serve(r#"{"tp_size": 2, "kv_role": "kv_producer"}"#).await;
        let (d_url, d_fake, _d_calls) = serve("{}").await;
        // D's API process never answers the preparation.
        *d_fake.hold.lock() = Some(Arc::new(tokio::sync::Notify::new()));
        let (pw, dw) = (worker(&p_url, PREFILL), worker(&d_url, WorkerType::Decode));
        let request = structured_chat(&[&pw, &dw]).await;

        let mut p_call = accept(&mut p_calls, PROTOCOL_VERSION).await;
        let (p_spec, _, _) = one_request(&mut p_call).await;
        asked(&d_fake, 1).await;
        let items = vec![pb::RejectedRequest {
            seq_id: p_spec.seq_id,
            reason: "prefill refused".into(),
            code: Code::Invalid as i32,
        }];
        let rejected = frames(Body::Rejected(pb::Rejected { items }), Vec::new());
        p_call.outbound.send(rejected).unwrap();

        let (status, body) = respond(request).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert!(body.contains("prefill refused"), "{body}");
        assert_eq!((pw.load(), dw.load()), (0, 0));
    }

    /// A prefill instance that offers a v1 early handoff, and a decode instance that
    /// accepts a chunked receive: a relay's prefill is asked to answer its handoff early.
    const EARLY_PREFILL: &str =
        r#"{"tp_size": 2, "kv_role": "kv_producer", "early_handoff": {"version": 1}}"#;
    const CHUNKED_DECODE: &str = r#"{"kv_role": "kv_consumer", "chunked_receive": {"version": 1, "accepts": true, "tp_size": 2}}"#;

    /// P's early answer over the Session: `params` for a request that has not ended.
    fn early_handoff(seq_id: u64, params: &Json) -> Result<Frames, Status> {
        let batch = pb::StreamBatch {
            seq_ids: vec![seq_id],
            token_counts: vec![0],
            finished: vec![false],
            num_cached_tokens: vec![0],
            kv_transfer_params_outputs: HashMap::from([(0, value(params).unwrap())]),
            ..Default::default()
        };
        frames(Body::Stream(batch), Vec::new())
    }

    #[tokio::test]
    async fn an_early_handoff_pairs_decode_starts_once_prepared_while_prefill_still_runs() {
        let (p_url, _, mut p_calls) = serve(EARLY_PREFILL).await;
        let (d_url, d_fake, mut d_calls) = serve(CHUNKED_DECODE).await;
        // D's API process answers the preparation only after P's handoff.
        let hold = Arc::new(tokio::sync::Notify::new());
        *d_fake.hold.lock() = Some(hold.clone());
        let (pw, dw) = (worker(&p_url, PREFILL), worker(&d_url, WorkerType::Decode));
        let request = structured_chat(&[&pw, &dw]).await;

        let mut p_call = accept(&mut p_calls, PROTOCOL_VERSION).await;
        let (p_spec, _, p_kv) = one_request(&mut p_call).await;
        assert_eq!(p_kv["early_handoff"], json!(true));
        asked(&d_fake, 1).await;
        let params = json!({"chunked_transfer": true, "transfer_id": "early-1", "dp_rank": 0});
        let handoff = early_handoff(p_spec.seq_id, &params);
        p_call.outbound.send(handoff).unwrap();
        // The handoff is in; D's submit waits for the preparation while P prefills.
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(d_calls.try_recv().is_err());
        assert_eq!((pw.load(), dw.load()), (1, 1));
        hold.notify_one();

        // D is submitted with what was prepared and the handoff, P still loaded, and
        // is not asked again.
        let mut d_call = accept(&mut d_calls, PROTOCOL_VERSION).await;
        let (d_spec, _, d_kv) = one_request(&mut d_call).await;
        assert_eq!(d_kv["transfer_id"], json!("early-1"));
        assert_eq!((pw.load(), dw.load()), (1, 1));
        let asked = d_fake.asked.lock().clone();
        let [asked] = &asked[..] else {
            panic!("{asked:?}")
        };
        assert_eq!(d_spec.sampling, Some(prepared_sampling(asked)));

        // P's end releases P alone; D's answer ends the pair.
        let p_done = done(vec![(completion(p_spec.seq_id, "max_tokens"), vec![5])]);
        p_call.outbound.send(p_done).unwrap();
        unloaded(&pw).await;
        assert_eq!(dw.load(), 1);
        let d_done = done(vec![(completion(d_spec.seq_id, "eos"), vec![21])]);
        d_call.outbound.send(d_done).unwrap();
        let (status, body) = respond(request).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!((pw.load(), dw.load()), (0, 0));
    }

    #[tokio::test]
    async fn a_prefill_failing_after_its_early_handoff_ends_a_pair_still_preparing_its_decode() {
        let (p_url, _, mut p_calls) = serve(EARLY_PREFILL).await;
        let (d_url, d_fake, mut d_calls) = serve(CHUNKED_DECODE).await;
        // D's API process never answers the preparation.
        *d_fake.hold.lock() = Some(Arc::new(tokio::sync::Notify::new()));
        let (pw, dw) = (worker(&p_url, PREFILL), worker(&d_url, WorkerType::Decode));
        let request = structured_chat(&[&pw, &dw]).await;

        let mut p_call = accept(&mut p_calls, PROTOCOL_VERSION).await;
        let (p_spec, _, _) = one_request(&mut p_call).await;
        asked(&d_fake, 1).await;
        let params = json!({"chunked_transfer": true, "transfer_id": "early-1", "dp_rank": 0});
        let handoff = early_handoff(p_spec.seq_id, &params);
        p_call.outbound.send(handoff).unwrap();
        // P fails after its handoff, with a status no retry follows.
        let items = vec![pb::RejectedRequest {
            seq_id: p_spec.seq_id,
            reason: "prefill refused".into(),
            code: Code::Invalid as i32,
        }];
        let rejected = frames(Body::Rejected(pb::Rejected { items }), Vec::new());
        p_call.outbound.send(rejected).unwrap();

        // P's error is the pair's answer, its decode's preparation still unanswered.
        let (status, body) = respond(request).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert!(body.contains("prefill refused"), "{body}");
        assert!(d_calls.try_recv().is_err());
        assert_eq!((pw.load(), dw.load()), (0, 0));
    }

    #[tokio::test]
    async fn relay_runs_both_legs_over_the_session_and_decode_once_prefill_completes() {
        let (p_url, _, mut p_calls) = serve(r#"{"tp_size": 2, "kv_role": "kv_producer"}"#).await;
        let (d_url, _, mut d_calls) = serve("{}").await;
        let (pw, dw) = (worker(&p_url, PREFILL), worker(&d_url, WorkerType::Decode));
        let request = generate(&[&pw, &dw], true).await;

        let mut p_call = accept(&mut p_calls, PROTOCOL_VERSION).await;
        let (p_spec, p_prompt, p_kv) = one_request(&mut p_call).await;
        assert_eq!((p_prompt, max_tokens(&p_spec)), (vec![7, 8, 9], Some(1)));
        let prefill_params = json!({"do_remote_decode": true, "do_remote_prefill": false});
        assert_eq!(p_kv, prefill_params);
        // P's Completion carries its params, which D's request takes enriched.
        let params = json!({"remote_host": "10.0.0.1", "remote_block_ids": [3, 4]});
        let p_done = pb::Completion {
            kv_transfer_params_output: Some(value(&params).unwrap()),
            ..completion(p_spec.seq_id, "max_tokens")
        };
        p_call.outbound.send(done(vec![(p_done, vec![5])])).unwrap();

        let mut d_call = accept(&mut d_calls, PROTOCOL_VERSION).await;
        let (d_spec, d_prompt, d_kv) = one_request(&mut d_call).await;
        // P's load ended at its Completion, before D was sent.
        assert_eq!((pw.load(), dw.load()), (0, 1));
        assert_eq!((d_prompt, max_tokens(&d_spec)), (vec![7, 8, 9], Some(8)));
        let enriched = json!({
            "remote_host": "10.0.0.1", "remote_block_ids": [3, 4],
            "remote_dp_size": 1, "remote_tp_size": 2,
        });
        assert_eq!(d_kv, enriched);

        d_call
            .outbound
            .send(step(&[(d_spec.seq_id, vec![21], 0)]))
            .unwrap();
        let d_done = done(vec![(completion(d_spec.seq_id, "stop_21"), vec![21])]);
        d_call.outbound.send(d_done).unwrap();
        let (status, body) = respond(request).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!((pw.load(), dw.load()), (0, 0));
    }

    /// A relay pair under `preload` up to its answer: P's Session call, on which the
    /// pair's prefill has completed, and the response's status.
    async fn relay_preloading(preload: AtomPreloadConfig, p_info: &str) -> (Call, StatusCode) {
        let (p_url, p_fake, mut p_calls) =
            serve(r#"{"tp_size": 2, "kv_role": "kv_producer"}"#).await;
        *p_fake.server_info.lock() = p_info.to_string();
        let (d_url, _, mut d_calls) = serve("{}").await;
        let (pw, dw) = (worker(&p_url, PREFILL), worker(&d_url, WorkerType::Decode));
        let request = generate_preloading(&[&pw, &dw], false, Some(preload)).await;

        let mut p_call = accept(&mut p_calls, PROTOCOL_VERSION).await;
        let (p_spec, _, _) = one_request(&mut p_call).await;
        assert!(!p_spec.preload);
        let p_done = pb::Completion {
            kv_transfer_params_output: Some(value(&json!({"remote_host": "10.0.0.1"})).unwrap()),
            ..completion(p_spec.seq_id, "max_tokens")
        };
        p_call.outbound.send(done(vec![(p_done, vec![5])])).unwrap();
        let mut d_call = accept(&mut d_calls, PROTOCOL_VERSION).await;
        let (d_spec, _, _) = one_request(&mut d_call).await;
        d_call
            .outbound
            .send(step(&[(d_spec.seq_id, vec![21], 0)]))
            .unwrap();
        let d_done = done(vec![(completion(d_spec.seq_id, "stop_21"), Vec::new())]);
        d_call.outbound.send(d_done).unwrap();
        let (status, body) = respond(request).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        (p_call, status)
    }

    /// Whether `call` is sent nothing more: it ends, the router that held its Session
    /// gone with the response, or stays silent for a while.
    async fn quiet(call: &mut Call) -> bool {
        let wait = Duration::from_millis(200);
        let next = timeout(wait, call.inbound.message()).await;
        !matches!(next, Ok(Ok(Some(_))))
    }

    #[tokio::test]
    async fn a_pair_s_prefill_rank_is_told_to_preload_its_prompt_once_the_response_ends() {
        let preload = AtomPreloadConfig {
            min_tokens: 3,
            in_flight: 1,
        };
        let (mut p_call, _) = relay_preloading(preload, r#"{"preload": true}"#).await;
        // The pair's prompt, back to the rank that prefilled it; nothing to generate.
        let (spec, prompt, kv) = one_request(&mut p_call).await;
        assert!(spec.preload);
        assert_eq!((prompt, kv), (vec![7, 8, 9], Json::Null));
        assert_eq!((spec.sampling, spec.external_request_id), (None, None));
        let answer = pb::Completion {
            num_cached_tokens: 3,
            ..completion(spec.seq_id, "preload")
        };
        p_call
            .outbound
            .send(done(vec![(answer, Vec::new())]))
            .unwrap();
        assert!(quiet(&mut p_call).await);
    }

    #[tokio::test]
    async fn no_preload_follows_a_prompt_under_the_minimum_or_to_a_rank_that_reads_none() {
        let long = AtomPreloadConfig {
            min_tokens: 4,
            in_flight: 1,
        };
        let (mut p_call, _) = relay_preloading(long, r#"{"preload": true}"#).await;
        assert!(quiet(&mut p_call).await);
        let any = AtomPreloadConfig {
            min_tokens: 1,
            in_flight: 1,
        };
        let (mut p_call, _) = relay_preloading(any, "{}").await;
        assert!(quiet(&mut p_call).await);
    }

    #[tokio::test]
    async fn chunked_runs_both_legs_over_the_session_at_once_and_answers_after_prefill() {
        let template = json!({"remote_host": "10.0.0.1", "remote_handshake_port": 6301});
        let info = json!({"tp_size": 4, "kv_role": "kv_producer", "chunked_transfer": template});
        let (p_url, _, mut p_calls) = serve(&info.to_string()).await;
        let (d_url, _, mut d_calls) = serve("{}").await;
        let (pw, dw) = (worker(&p_url, PREFILL), worker(&d_url, WorkerType::Decode));
        let request = generate(&[&pw, &dw], false).await;

        // Both requests go out before either is answered.
        let mut p_call = accept(&mut p_calls, PROTOCOL_VERSION).await;
        let mut d_call = accept(&mut d_calls, PROTOCOL_VERSION).await;
        let (p_spec, _, p_kv) = one_request(&mut p_call).await;
        let (d_spec, d_prompt, d_kv) = one_request(&mut d_call).await;
        let transfer_id = p_kv["transfer_id"].clone();
        assert!(transfer_id
            .as_str()
            .is_some_and(|id| id.starts_with("xfer-")));
        let prefill_params = json!({
            "do_remote_decode": true, "do_remote_prefill": false,
            "chunked_transfer": true, "transfer_id": transfer_id,
        });
        assert_eq!((p_kv, max_tokens(&p_spec)), (prefill_params, Some(1)));
        // D's params are P's template for the same transfer, enriched.
        let mut decode_params = template;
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
        assert_eq!((d_kv, d_prompt), (decode_params, vec![7, 8, 9]));
        assert_eq!(max_tokens(&d_spec), Some(8));

        // D completes first; the answer waits for P, whose load is still held.
        let d_step = step(&[(d_spec.seq_id, vec![21, 22], 0)]);
        d_call.outbound.send(d_step).unwrap();
        let d_done = done(vec![(completion(d_spec.seq_id, "stop_22"), Vec::new())]);
        d_call.outbound.send(d_done).unwrap();
        assert_eq!((pw.load(), dw.load()), (1, 1));
        let p_done = done(vec![(completion(p_spec.seq_id, "max_tokens"), vec![5])]);
        p_call.outbound.send(p_done).unwrap();
        let (status, body) = respond(request).await;
        let body: Json = serde_json::from_str(&body).unwrap();
        assert_eq!(
            (status, &body[0]["output_ids"]),
            (StatusCode::OK, &json!([21, 22]))
        );
        assert_eq!((pw.load(), dw.load()), (0, 0));
    }
}
