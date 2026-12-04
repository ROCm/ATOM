// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! ATOM's own P/D flow over `atom.grpc.v1`: `AtomAdapter` fills a JSON view of the
//! request fields it reads and writes, which each GenerateRequest then takes.

use std::collections::HashSet;
use std::pin::Pin;
use std::sync::{Arc, RwLock};
use std::task::{Context, Poll};
use std::time::Instant;

use futures::{Future, Stream, StreamExt};
use http::StatusCode;
use serde_json::{json, Value};
use tokio::sync::oneshot;
use tracing::{error, warn};

use super::request::generate_request;
use super::stream::{http_error, AtomStream};
use super::{AtomCalls, AtomClient};
use crate::atom_engine::grpc::{
    generate_response::Response, GenerateComplete, GenerateRequest, GenerateResponse,
};
use crate::config::types::AtomPdRankMappingPolicy;
use crate::core::placement::backend::atom::{
    apply_atom_pd_rank_mapping_policy, offers_early_handoff, parse_atom_prefill_info, AtomAdapter,
    AtomChunkedReceive, AtomPrefillInfo,
};
use crate::core::placement::backend::BackendAdapter;
use crate::core::placement::PlacementPlan;
use crate::core::worker::RuntimeType;
use crate::core::{Worker, WorkerLoadGuard, WorkerRegistry};
use crate::observability::events::{Event, RequestPDSentEvent};
use crate::routers::grpc::engine::worker_client_cache::{get_grpc_client_from_worker, GrpcClient};
use crate::routers::prepare::generation_payload::GenerationPayload;
use crate::routers::token_handle::engine_error::EngineError;
use crate::routers::token_handle::token_chunk::TokenChunk;
use crate::routers::token_handle::token_handle::{SourceClock, TokenHandle, TokenSource};
use crate::tokenizer::traits::Tokenizer;

/// Runs ATOM pairs as ATOM's HTTP P/D router does: relay, or chunked when P's
/// instance reports a chunked-transfer template.
pub(crate) struct AtomPairs {
    /// Each prefill's TP size, chunked template and early-handoff offer, by worker and
    /// instance URL, read from its instance's GetServerInfo on its first pair; and each
    /// decode's `chunked_receive`, read on its first pair with a prefill that offers.
    info: RwLock<Arc<AtomPrefillInfo>>,
    /// The decode instances (base URLs) whose GetServerInfo was read, with or without
    /// a usable `chunked_receive` in it.
    decodes_read: RwLock<HashSet<String>>,
    mapping: AtomPdRankMappingPolicy,
    workers: Arc<WorkerRegistry>,
}

impl AtomPairs {
    pub(crate) fn new(workers: Arc<WorkerRegistry>, mapping: AtomPdRankMappingPolicy) -> Self {
        Self {
            info: RwLock::default(),
            decodes_read: RwLock::default(),
            mapping,
            workers,
        }
    }

    /// The prefills' info, with `prefill`'s, read once for all ranks of its instance;
    /// and, when `prefill` offers an early handoff, `decode`'s `chunked_receive`, which
    /// the adapter asks for one against.
    async fn adapter_for(
        &self,
        prefill: &Arc<dyn Worker>,
        decode: &Arc<dyn Worker>,
    ) -> Result<AtomAdapter, EngineError> {
        self.read_prefill(prefill).await?;
        let offers = (self.info.read().unwrap())
            .early_handoff
            .contains(prefill.url());
        if offers {
            self.read_decode(decode).await;
        }
        Ok(AtomAdapter::new(self.info.read().unwrap().clone()))
    }

    async fn read_prefill(&self, prefill: &Arc<dyn Worker>) -> Result<(), EngineError> {
        let (url, base) = (prefill.url().to_string(), base_url(prefill));
        let known = {
            let info = self.info.read().unwrap();
            if info.tp_sizes.contains_key(&url) {
                return Ok(());
            }
            let chunked = info.chunked_transfer.get(&base).cloned();
            let early = info.early_handoff.contains(&base);
            info.tp_sizes.get(&base).map(|tp| (*tp, chunked, early))
        };
        let (tp, chunked, early) = match known {
            Some(known) => known,
            None => {
                let data = kv_transfer_info(prefill).await?;
                let source = format!("{base} GetServerInfo");
                let (tp, chunked) =
                    parse_atom_prefill_info(&data, &source, &base).map_err(bad_gateway)?;
                (tp, chunked, offers_early_handoff(&data))
            }
        };
        let mut info = self.info.write().unwrap();
        let mut next = AtomPrefillInfo::clone(&info);
        for key in [url, base] {
            next.tp_sizes.insert(key.clone(), tp);
            if early {
                next.early_handoff.insert(key.clone());
            }
            if let Some(template) = &chunked {
                next.chunked_transfer.insert(key, template.clone());
            }
        }
        *info = Arc::new(next);
        Ok(())
    }

    /// Reads `decode`'s instance's `chunked_receive`, once for all its ranks. Never
    /// fails: a decode that cannot be read, or says nothing usable, keeps the relay.
    async fn read_decode(&self, decode: &Arc<dyn Worker>) {
        let (url, base) = (decode.url().to_string(), base_url(decode));
        let read = self.decodes_read.read().unwrap().contains(&base);
        let receive = if read {
            self.info.read().unwrap().decode_receive.get(&base).cloned()
        } else {
            let receive = match kv_transfer_info(decode).await {
                Ok(data) => AtomChunkedReceive::from_kv_transfer_info(&data),
                Err(e) => {
                    warn!(decode = url, error = %e, "Cannot read the decode's chunked_receive; it keeps the relay");
                    None
                }
            };
            self.decodes_read.write().unwrap().insert(base.clone());
            receive
        };
        let Some(receive) = receive else {
            return;
        };
        let mut info = self.info.write().unwrap();
        if info.decode_receive.contains_key(&url) {
            return;
        }
        let mut next = AtomPrefillInfo::clone(&info);
        for key in [url, base] {
            next.decode_receive.insert(key, receive.clone());
        }
        *info = Arc::new(next);
    }

    /// One attempt on the planned pair (P by the rank mapping), each leg through `calls`. Both
    /// loads are taken first, as `ReservedPair` takes them, P's with the `prefill_tokens`
    /// the plan charges it: what a token-aware prefill policy (agentic) weighs the
    /// next request against. P's ends when P completes.
    pub(crate) async fn dispatch(
        &self,
        calls: &AtomCalls,
        prefill: &Arc<dyn Worker>,
        decode: &Arc<dyn Worker>,
        payload: &GenerationPayload,
        tokenizer: &dyn Tokenizer,
        prefill_tokens: usize,
    ) -> Result<TokenHandle, EngineError> {
        let started = Instant::now();
        let prefill =
            apply_atom_pd_rank_mapping_policy(self.mapping, &self.workers, prefill.clone(), decode);
        let prefill_load =
            WorkerLoadGuard::new(prefill.clone(), None).with_prefill_tokens(prefill_tokens);
        let decode_load = WorkerLoadGuard::new(decode.clone(), None);
        RequestPDSentEvent {
            prefill_url: prefill.url(),
            decode_url: decode.url(),
        }
        .emit();
        let opened = self
            .run(calls, &prefill, decode, payload, tokenizer, prefill_load)
            .await
            .inspect_err(|e| {
                error!(prefill = prefill.url(), decode = decode.url(), error = %e, "ATOM P/D failed")
            })?;
        Ok(TokenHandle::new(DecodeStream {
            stream: opened.stream,
            prefill_end: opened.prefill_end,
            _load: decode_load,
            started,
        }))
    }

    async fn run(
        &self,
        calls: &AtomCalls,
        prefill: &Arc<dyn Worker>,
        decode: &Arc<dyn Worker>,
        payload: &GenerationPayload,
        tokenizer: &dyn Tokenizer,
        prefill_load: WorkerLoadGuard,
    ) -> Result<Opened, EngineError> {
        let adapter = &self.adapter_for(prefill, decode).await?;
        let ctx = adapter
            .prepare_pair(prefill.as_ref(), decode.as_ref())
            .map_err(internal)?;
        let view = json!({
            "stream": payload.stream,
            "max_tokens": payload.sampling.max_new_tokens,
            "n": payload.sampling.n,
        });
        let (mut prefill_view, mut decode_view) = (view.clone(), view);
        adapter
            .inject_prefill_fields(&mut prefill_view, &ctx)
            .map_err(internal)?;
        adapter
            .inject_decode_fields(&mut decode_view, &ctx)
            .map_err(internal)?;
        let mut prefill_request = generate_request(payload, prefill.as_ref(), tokenizer)?;
        let mut decode_request = generate_request(payload, decode.as_ref(), tokenizer)?;
        take_view(&mut prefill_request, &prefill_view);
        take_view(&mut decode_request, &decode_view);
        let prefill_client = atom_client(prefill)
            .await
            .ok_or_else(|| no_client(prefill))?;
        let decode_client = atom_client(decode).await.ok_or_else(|| no_client(decode))?;

        if decode_view["kv_transfer_params"]["chunked_transfer"] == true {
            // D's stream is returned only after P completes; either failing drops,
            // and so cancels, the other's call.
            let (_, stream) = tokio::try_join!(
                async {
                    run_prefill(calls, prefill, &prefill_client, prefill_request).await?;
                    drop(prefill_load);
                    Ok::<_, EngineError>(())
                },
                open_decode(calls, decode, &decode_client, decode_request),
            )?;
            return Ok(Opened::after_prefill(stream));
        }
        // P answers its handoff: at once when it took the early handoff asked of it,
        // else with its Complete, when the prefill has ended.
        // D's API process prepares the decode leg's structured output while P prefills:
        // over the Session that is a round trip of its own, which the decode's submit
        // would otherwise wait for after P's answer, on the way to the first token.
        // P's answer decides when the pair goes on: a prefill that fails ends the pair
        // at once, with its error, whatever D's preparation is doing; one that answers
        // waits for the preparation, as the decode's submit did before.
        let (answer, prepared) = {
            let prefilling = start_prefill(calls, prefill, &prefill_client, prefill_request);
            let preparing = calls.prepare(&decode_client, &mut decode_request, true);
            tokio::pin!(prefilling, preparing);
            let mut prepared = None;
            let answer = loop {
                tokio::select! {
                    answer = &mut prefilling => break answer?,
                    done = &mut preparing, if prepared.is_none() => prepared = Some(done),
                }
            };
            let prepared = match prepared {
                Some(prepared) => prepared,
                None => preparing.await,
            };
            (answer, prepared.map_err(decode_error)?)
        };
        let (kv, prefill_end) = match answer {
            PrefillAnswer::Early(kv, rest) => (kv, Some(PrefillEnd::follow(rest, prefill_load))),
            PrefillAnswer::Done(complete) => {
                // P has completed; D's stream must not keep P loaded.
                drop(prefill_load);
                (complete.kv_transfer_params_json, None)
            }
        };
        let kv =
            kv.ok_or_else(|| bad_gateway("Prefill response missing kv_transfer_params".into()))?;
        let mut kv: Value = serde_json::from_str(&kv)
            .map_err(|e| bad_gateway(format!("Prefill kv_transfer_params parse error: {e}")))?;
        adapter.enrich_decode_kv(&mut kv, &ctx).map_err(internal)?;
        decode_request.kv_transfer_params_json = Some(kv.to_string());
        let streamed = decode_request.stream;
        let Some(mut prefill_end) = prefill_end else {
            let starting = calls.start_prepared(decode, &decode_client, decode_request, prepared);
            let stream = open_stream(starting, streamed).await?;
            return Ok(Opened::after_prefill(stream));
        };
        // D receives while P still prefills. P failing first ends the pair with P's
        // error; leaving here drops `prefill_end`, which hangs up on P.
        let starting = calls.start_prepared(decode, &decode_client, decode_request, prepared);
        let opening = open_stream(starting, streamed);
        tokio::pin!(opening);
        let stream = loop {
            tokio::select! {
                opened = &mut opening => break opened?,
                failed = prefill_end.failed() => {
                    if let Some(error) = failed {
                        return Err(error);
                    }
                }
            }
        };
        Ok(Opened {
            stream,
            prefill_end: Some(prefill_end),
        })
    }
}

/// The pair `placement` plans when both of its workers are ATOM's.
pub(crate) fn atom_pair(placement: &PlacementPlan) -> Option<[&Arc<dyn Worker>; 2]> {
    match placement {
        PlacementPlan::Pair {
            prefill, decode, ..
        } if is_atom(prefill) && is_atom(decode) => Some([prefill, decode]),
        _ => None,
    }
}

/// The URL of `worker`'s instance, which its ranks share.
fn base_url(worker: &Arc<dyn Worker>) -> String {
    worker.base_url().trim_end_matches('/').to_string()
}

fn is_atom(worker: &Arc<dyn Worker>) -> bool {
    worker.metadata().runtime_type == RuntimeType::Atom
}

pub(super) async fn atom_client(worker: &Arc<dyn Worker>) -> Option<AtomClient> {
    match get_grpc_client_from_worker(worker).await {
        Ok(GrpcClient::Atom(client)) => Some(client),
        _ => None,
    }
}

/// `worker`'s instance's `/kv_transfer_info` body, as GetServerInfo carries it.
async fn kv_transfer_info(worker: &Arc<dyn Worker>) -> Result<Value, EngineError> {
    let url = worker.url();
    let client = atom_client(worker)
        .await
        .ok_or_else(|| bad_gateway(format!("Failed to connect to ATOM worker {url}")))?;
    let info = client
        .get_server_info()
        .await
        .map_err(|e| bad_gateway(format!("GetServerInfo on {url} failed: {e}")))?;
    serde_json::from_str(&info.kv_transfer_info_json)
        .map_err(|e| bad_gateway(format!("Parse {url} GetServerInfo kv_transfer_info: {e}")))
}

/// The fields `AtomAdapter` wrote into `view`, onto `request`.
fn take_view(request: &mut GenerateRequest, view: &Value) {
    request.kv_transfer_params_json = view.get("kv_transfer_params").map(Value::to_string);
    request.stream = view["stream"] == true;
    if let Some(sampling) = request.sampling.as_mut() {
        sampling.max_tokens = view["max_tokens"].as_i64();
    }
}

/// D's stream once it is open, and the rest of a prefill that answered early.
struct Opened {
    stream: AtomStream,
    prefill_end: Option<PrefillEnd>,
}

impl Opened {
    /// D's stream of a pair whose prefill has ended.
    fn after_prefill(stream: AtomStream) -> Self {
        Self {
            stream,
            prefill_end: None,
        }
    }
}

/// How a prefill answered its handoff.
enum PrefillAnswer {
    /// Early, before the prefill ended: its handoff (kv_transfer_params) and the rest
    /// of its call, whose Complete or error says how the prefill ended.
    Early(Option<String>, super::Responses),
    /// With its Complete, the prefill ended.
    Done(GenerateComplete),
}

/// The rest of an early-handoff prefill after its handoff: P's load, held until the
/// prefill ends, and P's failure, if it fails. Dropping it hangs up on P, which
/// aborts the prefill, unless the pair has completed (`detach`).
struct PrefillEnd {
    /// Ok(error) when the prefill failed; closed without one when it ended well.
    failed: Option<oneshot::Receiver<EngineError>>,
    following: Option<tokio::task::JoinHandle<()>>,
}

impl PrefillEnd {
    fn follow(mut rest: super::Responses, load: WorkerLoadGuard) -> Self {
        let (tx, rx) = oneshot::channel();
        let following = tokio::spawn(async move {
            let _load = load;
            if let Err(error) = prefill_complete(&mut rest).await {
                let _ = tx.send(error);
            }
        });
        Self {
            failed: Some(rx),
            following: Some(following),
        }
    }

    /// Waits for the prefill's end: its error when it failed, None when it ended well.
    /// Pending for ever once the end has been read.
    async fn failed(&mut self) -> Option<EngineError> {
        match self.failed.as_mut() {
            Some(failed) => {
                let ended = failed.await.ok();
                self.failed = None;
                ended
            }
            None => std::future::pending().await,
        }
    }

    /// The prefill's failure, if it has failed by now, as a stream polls for it.
    fn poll_failed(&mut self, cx: &mut Context<'_>) -> Option<EngineError> {
        let failed = self.failed.as_mut()?;
        match Pin::new(failed).poll(cx) {
            Poll::Pending => None,
            Poll::Ready(ended) => {
                self.failed = None;
                ended.ok()
            }
        }
    }

    /// The pair has completed: P's call ends by itself, not hung up on.
    fn detach(&mut self) {
        self.following.take();
    }
}

impl Drop for PrefillEnd {
    fn drop(&mut self) {
        if let Some(following) = &self.following {
            following.abort();
        }
    }
}

/// P's call up to its handoff: an early one's chunk, or its Complete. Failures that
/// are not ATOM's own GenerateError take the 502 ATOM's HTTP P/D router answers them
/// with.
async fn start_prefill(
    calls: &AtomCalls,
    prefill: &Arc<dyn Worker>,
    client: &AtomClient,
    request: GenerateRequest,
) -> Result<PrefillAnswer, EngineError> {
    let mut stream = calls
        .start(prefill, client, request)
        .await
        .map_err(|e| match e {
            EngineError::Transport(s) => bad_gateway(format!("Prefill server error: {s}")),
            e => e,
        })?;
    loop {
        match stream.next().await {
            Some(Ok(GenerateResponse { response })) => match response {
                Some(Response::Complete(complete)) => return Ok(PrefillAnswer::Done(complete)),
                Some(Response::Error(error)) => return Err(http_error(error)),
                Some(Response::Chunk(chunk)) if chunk.kv_transfer_params_json.is_some() => {
                    return Ok(PrefillAnswer::Early(chunk.kv_transfer_params_json, stream));
                }
                Some(Response::Chunk(_)) | None => {}
            },
            None => return Err(bad_gateway("Prefill stream ended without Complete".into())),
            Some(Err(s)) => return Err(bad_gateway(format!("Prefill read error: {s}"))),
        }
    }
}

/// P's call up to its Complete.
async fn run_prefill(
    calls: &AtomCalls,
    prefill: &Arc<dyn Worker>,
    client: &AtomClient,
    request: GenerateRequest,
) -> Result<GenerateComplete, EngineError> {
    match start_prefill(calls, prefill, client, request).await? {
        PrefillAnswer::Done(complete) => Ok(complete),
        PrefillAnswer::Early(_, mut rest) => prefill_complete(&mut rest).await,
    }
}

/// The rest of P's call: its Complete, or how it failed.
async fn prefill_complete(stream: &mut super::Responses) -> Result<GenerateComplete, EngineError> {
    loop {
        match stream.next().await {
            Some(Ok(GenerateResponse { response })) => match response {
                Some(Response::Complete(complete)) => return Ok(complete),
                Some(Response::Error(error)) => return Err(http_error(error)),
                Some(Response::Chunk(_)) | None => {}
            },
            None => return Err(bad_gateway("Prefill stream ended without Complete".into())),
            Some(Err(s)) => return Err(bad_gateway(format!("Prefill read error: {s}"))),
        }
    }
}

async fn open_decode(
    calls: &AtomCalls,
    decode: &Arc<dyn Worker>,
    client: &AtomClient,
    request: GenerateRequest,
) -> Result<AtomStream, EngineError> {
    let streamed = request.stream;
    open_stream(calls.start(decode, client, request), streamed).await
}

/// D's stream from `starting`, its call's start.
async fn open_stream(
    starting: impl Future<Output = Result<super::Responses, EngineError>>,
    streamed: bool,
) -> Result<AtomStream, EngineError> {
    let started = Instant::now();
    let opened = match starting.await {
        Ok(responses) => AtomStream::start(responses, streamed, started).await,
        Err(e) => Err(e),
    };
    opened.map_err(decode_error)
}

fn decode_error(e: EngineError) -> EngineError {
    match e {
        EngineError::Transport(s) => bad_gateway(format!("Decode server error: {s}")),
        e => e,
    }
}

fn no_client(worker: &Arc<dyn Worker>) -> EngineError {
    bad_gateway(format!("Failed to connect to {}", worker.url()))
}

fn bad_gateway(message: String) -> EngineError {
    EngineError::Http {
        status: StatusCode::BAD_GATEWAY,
        message,
    }
}

fn internal(error: impl std::fmt::Display) -> EngineError {
    EngineError::Http {
        status: StatusCode::INTERNAL_SERVER_ERROR,
        message: error.to_string(),
    }
}

/// D's stream, holding D's load until the handle drops.
struct DecodeStream {
    stream: AtomStream,
    /// A prefill that answered early and may still run: its failure ends the stream.
    prefill_end: Option<PrefillEnd>,
    _load: WorkerLoadGuard,
    /// When the pair began, so the TTFT a renderer measures includes P's part.
    started: Instant,
}

impl Stream for DecodeStream {
    type Item = Result<TokenChunk, EngineError>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if let Some(error) = self.prefill_end.as_mut().and_then(|p| p.poll_failed(cx)) {
            // Its drop hangs up on D, which waits for a KV that will not come.
            self.prefill_end = None;
            return Poll::Ready(Some(Err(error)));
        }
        self.stream.poll_next_unpin(cx)
    }
}

impl TokenSource for DecodeStream {
    fn mark_completed(&mut self) {
        if let Some(prefill_end) = self.prefill_end.as_mut() {
            prefill_end.detach();
        }
        self.stream.mark_completed();
    }

    fn clock(&self) -> Option<SourceClock> {
        let clock = self.stream.clock()?;
        Some(SourceClock {
            started: self.started,
            ..clock
        })
    }
}
