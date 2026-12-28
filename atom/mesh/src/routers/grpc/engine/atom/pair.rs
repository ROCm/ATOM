// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! ATOM's own P/D flow over `atom.grpc.v1`: `AtomAdapter::plan_pair` plans the pair
//! (`AtomPairPlan`), which each GenerateRequest then takes.

use std::collections::HashSet;
use std::pin::Pin;
use std::sync::{Arc, RwLock};
use std::task::{Context, Poll};
use std::time::Duration;

use futures::{Future, Stream, StreamExt};
use http::StatusCode;
use serde_json::{json, Value};
use tokio::sync::oneshot;
use tracing::{error, warn};

use super::request::generate_request;
use super::stream::{http_error, AtomStream};
use super::{server_info_within, AtomCalls, AtomClient, ServerInfoError};
use crate::atom_engine::grpc::{
    generate_response::Response, GenerateComplete, GenerateRequest, GenerateResponse,
};
use crate::config::types::AtomPdRankMappingPolicy;
use crate::core::placement::backend::atom::{
    apply_atom_pd_rank_mapping_policy, offers_early_handoff, parse_atom_prefill_info, AtomAdapter,
    AtomChunkedReceive, AtomPairCtx, AtomPairPlan, AtomPrefillInfo,
};
use crate::core::placement::backend::BackendAdapter;
use crate::core::placement::PlacementPlan;
use crate::core::{Worker, WorkerLoadGuard, WorkerRegistry};
use crate::observability::events::{Event, RequestPDSentEvent};
use crate::observability::metrics::metrics_labels;
use crate::routers::grpc::engine::worker_client_cache::{get_grpc_client_from_worker, GrpcClient};
use crate::routers::grpc::engine::{DispatchContext, Reconciling};
use crate::routers::prepare::generation_payload::GenerationPayload;
use crate::routers::token_handle::engine_error::EngineError;
use crate::routers::token_handle::token_chunk::TokenChunk;
use crate::routers::token_handle::token_handle::{TokenHandle, TokenSource};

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
    /// fails: a decode that says nothing usable keeps the relay, and one that cannot be
    /// read keeps it for this pair and is read again by the next.
    async fn read_decode(&self, decode: &Arc<dyn Worker>) {
        let (url, base) = (decode.url().to_string(), base_url(decode));
        let read = self.decodes_read.read().unwrap().contains(&base);
        let receive = if read {
            self.info.read().unwrap().decode_receive.get(&base).cloned()
        } else {
            match kv_transfer_info(decode).await {
                Ok(data) => {
                    self.decodes_read.write().unwrap().insert(base.clone());
                    AtomChunkedReceive::from_kv_transfer_info(&data)
                }
                Err(e) => {
                    warn!(decode = url, error = %e, "Cannot read the decode's chunked_receive; this pair keeps the relay");
                    None
                }
            }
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

    /// One attempt on the planned pair, P picked by the rank mapping, each leg through
    /// `calls`, with the pair's reserved `loads`: P's, moved with P, ends when P completes,
    /// D's with D's stream. P's load carries the request's lease on the record of the
    /// policy that selected P, which is told when P completes; a prefill moved off the
    /// worker its policy selected never runs there, and its lease ends with the move, as
    /// for a prefill that did not finish.
    pub(crate) async fn dispatch(
        &self,
        calls: &AtomCalls,
        planned: &Arc<dyn Worker>,
        decode: &Arc<dyn Worker>,
        loads: [WorkerLoadGuard; 2],
        payload: &GenerationPayload,
        ctx: DispatchContext<'_>,
    ) -> Result<TokenHandle, EngineError> {
        let [mut prefill_load, decode_load] = loads;
        let prefill =
            apply_atom_pd_rank_mapping_policy(self.mapping, &self.workers, planned.clone(), decode);
        if prefill.url() != planned.url() {
            prefill_load = prefill_load.moved_to(prefill.clone());
        }
        RequestPDSentEvent {
            prefill_url: prefill.url(),
            decode_url: decode.url(),
        }
        .emit();
        let opened = self
            .run(calls, &prefill, decode, payload, ctx, prefill_load)
            .await
            .inspect_err(|e| {
                error!(prefill = prefill.url(), decode = decode.url(), error = %e, "ATOM P/D failed")
            })?;
        let answer = DecodeStream {
            stream: opened.stream,
            prefill_end: opened.prefill_end,
            _load: decode_load,
        };
        // The pair's answer is D's, and the cached tokens it reports are what P reused
        // of the prompt, as over HTTP.
        let pool = metrics_labels::WORKER_PREFILL;
        Ok(TokenHandle::new(Reconciling::of(pool, answer)))
    }

    async fn run(
        &self,
        calls: &AtomCalls,
        prefill: &Arc<dyn Worker>,
        decode: &Arc<dyn Worker>,
        payload: &GenerationPayload,
        request: DispatchContext<'_>,
        prefill_load: WorkerLoadGuard,
    ) -> Result<Opened, EngineError> {
        let prefill_failed = |e: &EngineError| self.prefill_failed(prefill, decode, request, e);
        // P's instance not answering for its info, or with one that does not read, fails
        // the request as P does. (D's, read for an early handoff, fails nothing.)
        let adapter = &self
            .adapter_for(prefill, decode)
            .await
            .inspect_err(prefill_failed)?;
        let ctx = adapter
            .prepare_pair(prefill.as_ref(), decode.as_ref())
            .map_err(internal)?;
        // A gRPC request is one prompt without media: one sequence chunks, and asks its
        // prefill for an early handoff where HTTP's relay would (`early_handoff`).
        let chunkable = payload.sampling.n == 1;
        let sent = json!({"n": payload.sampling.n});
        let early = ctx
            .downcast_ref::<AtomPairCtx>()
            .is_some_and(|pair| adapter.early_handoff(&sent, pair));
        let plan = adapter
            .plan_pair(&ctx, chunkable, early)
            .map_err(internal)?;
        let mut prefill_request = generate_request(payload, prefill.as_ref(), request)?;
        prefill_request.stream = false;
        if let Some(sampling) = prefill_request.sampling.as_mut() {
            sampling.max_tokens = Some(AtomPairPlan::PREFILL_MAX_TOKENS);
        }
        let mut prefill_kv = plan.prefill_kv.clone();
        // The engine counts a waiting request by the reuse its router expects of it.
        if let (Some(cached), Some(kv)) = (prefill_load.cached_tokens(), prefill_kv.as_object_mut())
        {
            kv.insert("est_cached_tokens".into(), cached.into());
        }
        prefill_request.kv_transfer_params_json = Some(prefill_kv.to_string());
        let mut decode_request = generate_request(payload, decode.as_ref(), request)?;
        decode_request.kv_transfer_params_json = plan.decode_kv.as_ref().map(Value::to_string);
        let prefill_client = atom_client(prefill)
            .await
            .ok_or_else(|| no_client(prefill))
            .inspect_err(prefill_failed)?;
        let decode_client = atom_client(decode)
            .await
            .ok_or_else(|| no_client(decode))
            .inspect_err(|e| request.failed(decode, e))?;
        prefill_load.sent(&prefill_request.request_id);

        if plan.decode_kv.is_some() {
            // D's stream is returned only after P completes; either failing drops,
            // and so cancels, the other's call.
            let (_, stream) = tokio::try_join!(
                async {
                    let complete =
                        run_prefill(calls, prefill, &prefill_client, prefill_request, request);
                    complete.await.inspect_err(prefill_failed)?;
                    prefill_load.complete();
                    Ok::<_, EngineError>(())
                },
                open_decode(calls, decode, &decode_client, decode_request, request),
            )?;
            return Ok(Opened::after_prefill(stream));
        }
        // D's leg in one piece: its API process prepares its structured output while P
        // prefills (over the Session a round trip of its own, which the decode's submit
        // would otherwise wait for after P's answer, on the way to the first token), then
        // it waits for P's handoff and starts with it. Until then the leg states its role
        // in the pair, which is what that preparation depends on.
        decode_request.kv_transfer_params_json = Some(plan.decode_kv_before_handoff().to_string());
        let (handoff, handed_off) = oneshot::channel::<String>();
        let decode_leg = async {
            // The preparation is D's call: its failure is D's.
            let prepared = calls.prepare(&decode_client, decode_request).await;
            let mut prepared = prepared
                .map_err(decode_error)
                .inspect_err(|e| request.failed(decode, e))?;
            let kv = handed_off
                .await
                .map_err(|_| internal("the pair ended before its prefill handed off"))?;
            let leg = prepared.request_mut();
            leg.kv_transfer_params_json = Some(kv);
            let streamed = leg.stream;
            // D's request goes out, P's handoff in it: a decode prepared and never sent,
            // its prefill having failed, is neither counted nor told to its policy.
            request.sending(decode);
            // D's first answer is read here: a failure up to it is D's.
            open_stream(prepared.start(decode, &decode_client), streamed)
                .await
                .inspect_err(|e| request.failed(decode, e))
        };
        tokio::pin!(decode_leg);
        // P answers its handoff: at once when it took the early handoff asked of it,
        // else with its Complete, when the prefill has ended. Either leg failing ends
        // the pair at once and drops, and so cancels, the other, as in the chunked pair
        // above; where both have ended, P's answer is read first. Before the handoff
        // D's leg can only end in an error.
        let starting = start_prefill(calls, prefill, &prefill_client, prefill_request, request);
        let answer = tokio::select! {
            biased;
            answer = starting => answer.inspect_err(prefill_failed)?,
            Err(error) = &mut decode_leg => return Err(error),
        };
        let (kv, mut prefill_end) = match answer {
            PrefillAnswer::Early(kv, rest) => (kv, Some(PrefillEnd::follow(rest, prefill_load))),
            PrefillAnswer::Done(complete) => {
                // P has completed; D's stream must not keep P loaded.
                prefill_load.complete();
                (complete.kv_transfer_params_json, None)
            }
        };
        // A prefill that handed nothing off ends the pair now, D's leg unawaited.
        let kv =
            kv.ok_or_else(|| bad_gateway("Prefill response missing kv_transfer_params".into()))?;
        let mut kv: Value = serde_json::from_str(&kv)
            .map_err(|e| bad_gateway(format!("Prefill kv_transfer_params parse error: {e}")))?;
        adapter.enrich_decode_kv(&mut kv, &ctx).map_err(internal)?;
        let _ = handoff.send(kv.to_string());
        // After an early handoff D prepares, starts and receives while P still prefills.
        // P failing first ends the pair with P's error, which its policy is told as a
        // failure before its handoff is.
        let stream = while_prefilling(prefill_end.as_mut(), decode_leg, prefill_failed).await?;
        Ok(Opened {
            stream,
            prefill_end,
        })
    }

    /// `prefill` failed the request: its policy is told and, where idx2idx has it on
    /// `decode`'s rank, the decode's as well, as over HTTP: a session's next attempt
    /// would follow its decode back to that rank.
    fn prefill_failed(
        &self,
        prefill: &Arc<dyn Worker>,
        decode: &Arc<dyn Worker>,
        ctx: DispatchContext<'_>,
        error: &EngineError,
    ) {
        ctx.failed(prefill, error);
        let follows_decode = self
            .mapping
            .prefill_follows_decode(prefill.as_ref(), decode.as_ref());
        if follows_decode {
            ctx.failed(decode, error);
        }
    }
}

/// `work` beside a prefill that answered early and still runs (`end`): P failing first
/// ends it with P's error, which `prefill_failed` is told. `run()`, returning that
/// error, drops the `PrefillEnd`, which hangs up on P.
async fn while_prefilling<T>(
    end: Option<&mut PrefillEnd>,
    work: impl Future<Output = Result<T, EngineError>>,
    prefill_failed: impl Fn(&EngineError),
) -> Result<T, EngineError> {
    let Some(end) = end else {
        return work.await;
    };
    tokio::pin!(work);
    loop {
        tokio::select! {
            done = &mut work => return done,
            failed = end.failed() => {
                if let Some(error) = failed {
                    prefill_failed(&error);
                    return Err(error);
                }
            }
        }
    }
}

/// The pair `placement` plans when both of its workers are ATOM's.
pub(crate) fn atom_pair(placement: &PlacementPlan) -> Option<[&Arc<dyn Worker>; 2]> {
    match placement {
        PlacementPlan::Pair {
            prefill, decode, ..
        } if prefill.is_atom() && decode.is_atom() => Some([prefill, decode]),
        _ => None,
    }
}

/// The URL of `worker`'s instance, which its ranks share.
fn base_url(worker: &Arc<dyn Worker>) -> String {
    worker.base_url().trim_end_matches('/').to_string()
}

/// `worker`'s own client to its ATOM instance, connected on first use.
pub(crate) async fn atom_client(worker: &Arc<dyn Worker>) -> Option<AtomClient> {
    match get_grpc_client_from_worker(worker).await {
        Ok(GrpcClient::Atom(client)) => Some(client),
        _ => None,
    }
}

/// `worker`'s instance's `/kv_transfer_info` body, as GetServerInfo carries it.
/// Connecting and reading take at most the worker's health timeout.
async fn kv_transfer_info(worker: &Arc<dyn Worker>) -> Result<Value, EngineError> {
    let url = worker.url();
    let deadline = Duration::from_secs(worker.metadata().health_config.timeout_secs);
    let connect = async {
        let client = atom_client(worker).await;
        client.ok_or_else(|| format!("Failed to connect to ATOM worker {url}"))
    };
    let info = server_info_within(connect, deadline)
        .await
        .map_err(|e| EngineError::Http {
            status: match e {
                ServerInfoError::TimedOut(_) => StatusCode::GATEWAY_TIMEOUT,
                _ => StatusCode::BAD_GATEWAY,
            },
            message: format!("{url}: {e}"),
        })?;
    serde_json::from_str(&info.kv_transfer_info_json)
        .map_err(|e| bad_gateway(format!("Parse {url} GetServerInfo kv_transfer_info: {e}")))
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
            match prefill_complete(&mut rest).await {
                // The prefill ended: P's load goes, and the policy that follows the
                // request counts its prompt as held there.
                Ok(_) => load.complete(),
                Err(error) => {
                    drop(load);
                    let _ = tx.send(error);
                }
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
    ctx: DispatchContext<'_>,
) -> Result<PrefillAnswer, EngineError> {
    // P's request goes out, to the rank the mapping gave it: its policy is told and the
    // dispatch counted, as the HTTP P/D router does before it sends.
    ctx.sending(prefill);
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
    ctx: DispatchContext<'_>,
) -> Result<GenerateComplete, EngineError> {
    match start_prefill(calls, prefill, client, request, ctx).await? {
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
    ctx: DispatchContext<'_>,
) -> Result<AtomStream, EngineError> {
    let streamed = request.stream;
    // D's request goes out: a decode never sent, its prefill having failed, is neither
    // counted nor told to its policy.
    ctx.sending(decode);
    // D's first answer is read here: a failure up to it is D's.
    open_stream(calls.start(decode, client, request), streamed)
        .await
        .inspect_err(|e| ctx.failed(decode, e))
}

/// D's stream from `starting`, its call's start.
async fn open_stream(
    starting: impl Future<Output = Result<super::Responses, EngineError>>,
    streamed: bool,
) -> Result<AtomStream, EngineError> {
    let opened = match starting.await {
        Ok(responses) => AtomStream::start(responses, streamed).await,
        Err(e) => Err(e),
    };
    opened.map_err(decode_error)
}

fn decode_error(e: EngineError) -> EngineError {
    match e {
        EngineError::Transport(s) => bad_gateway(format!("Decode server error: {s}")),
        EngineError::DecodeIncomplete => bad_gateway("Decode stream ended unanswered".into()),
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
}
