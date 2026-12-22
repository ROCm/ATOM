// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! ATOM's own P/D flow over `atom.grpc.v1`: `AtomAdapter::plan_pair` plans the pair
//! (`AtomPairPlan`), which each GenerateRequest then takes.

use std::collections::{HashMap, HashSet};
use std::pin::Pin;
use std::sync::{Arc, RwLock};
use std::task::{Context, Poll};
use std::time::Duration;

use futures::{Future, Stream, StreamExt};
use http::StatusCode;
use parking_lot::Mutex;
use serde_json::{json, Value};
use tokio::sync::oneshot;
use tracing::{error, warn};

use super::request::generate_request;
use super::session::AtomSessions;
use super::stream::{http_error, AtomStream};
use super::{server_info_within, AtomCalls, AtomClient, ServerInfoError};
use crate::atom_engine::grpc::{
    generate_response::Response, GenerateComplete, GenerateRequest, GenerateResponse,
};
use crate::config::types::{AtomPdRankMappingPolicy, AtomPreloadConfig};
use crate::core::placement::backend::atom::{
    apply_atom_pd_rank_mapping_policy, offers_early_handoff, parse_atom_prefill_info, AtomAdapter,
    AtomChunkedReceive, AtomPairCtx, AtomPairPlan, AtomPrefillInfo,
};
use crate::core::placement::backend::BackendAdapter;
use crate::core::placement::PlacementPlan;
use crate::core::{Worker, WorkerLoadGuard, WorkerRegistry};
use crate::kv_index::PrefixMatchProvider;
use crate::observability::events::{Event, RequestPDSentEvent};
use crate::observability::metrics::{metrics_labels, MeshMetrics};
use crate::observability::route_trace;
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
    /// With it, each pair's prefill rank is told to keep the prompt ready when the
    /// response ends (`--atom-prefill-preload`).
    preloads: Option<Arc<Preloads>>,
}

impl AtomPairs {
    pub(crate) fn new(workers: Arc<WorkerRegistry>, mapping: AtomPdRankMappingPolicy) -> Self {
        Self {
            info: RwLock::default(),
            decodes_read: RwLock::default(),
            mapping,
            workers,
            preloads: None,
        }
    }

    /// Sends Preload instructions as `config` says; with `device`, one that asks the
    /// rank to hold nothing is not sent for a prompt the KV events show it still holds.
    pub(crate) fn with_preload(
        mut self,
        config: AtomPreloadConfig,
        device: Option<Arc<dyn PrefixMatchProvider>>,
    ) -> Self {
        self.preloads = Some(Arc::new(Preloads {
            config,
            device,
            in_flight: Mutex::default(),
        }));
        self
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
    /// D's with D's stream.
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
        let preload = (self.preloads.as_ref())
            .and_then(|preloads| preloads.after(calls, &prefill, &payload.token_ids));
        let answer = DecodeStream {
            stream: opened.stream,
            prefill_end: opened.prefill_end,
            preload,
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
        let adapter = &self.adapter_for(prefill, decode).await?;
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
        prefill_request.kv_transfer_params_json = Some(plan.prefill_kv.to_string());
        let mut decode_request = generate_request(payload, decode.as_ref(), request)?;
        decode_request.kv_transfer_params_json = plan.decode_kv.as_ref().map(Value::to_string);
        let prefill_client = atom_client(prefill)
            .await
            .ok_or_else(|| no_client(prefill))?;
        let decode_client = atom_client(decode).await.ok_or_else(|| no_client(decode))?;

        if plan.decode_kv.is_some() {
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
        // D's leg in one piece: its API process prepares its structured output while P
        // prefills (over the Session a round trip of its own, which the decode's submit
        // would otherwise wait for after P's answer, on the way to the first token), then
        // it waits for P's handoff and starts with it. Until then the leg states its role
        // in the pair, which is what that preparation depends on.
        decode_request.kv_transfer_params_json = Some(plan.decode_kv_before_handoff().to_string());
        let (handoff, handed_off) = oneshot::channel::<String>();
        let decode_leg = async {
            let prepared = calls.prepare(&decode_client, decode_request).await;
            let mut prepared = prepared.map_err(decode_error)?;
            let kv = handed_off
                .await
                .map_err(|_| internal("the pair ended before its prefill handed off"))?;
            let request = prepared.request_mut();
            request.kv_transfer_params_json = Some(kv);
            let streamed = request.stream;
            // D's request goes out, P's handoff in it: a decode prepared and never sent,
            // its prefill having failed, is not counted.
            route_trace::record_dispatch(metrics_labels::WORKER_DECODE, decode);
            open_stream(prepared.start(decode, &decode_client), streamed).await
        };
        tokio::pin!(decode_leg);
        // P answers its handoff: at once when it took the early handoff asked of it,
        // else with its Complete, when the prefill has ended. Either leg failing ends
        // the pair at once and drops, and so cancels, the other, as in the chunked pair
        // above; where both have ended, P's answer is read first. Before the handoff
        // D's leg can only end in an error.
        let answer = tokio::select! {
            biased;
            answer = start_prefill(calls, prefill, &prefill_client, prefill_request) => answer?,
            Err(error) = &mut decode_leg => return Err(error),
        };
        let (kv, mut prefill_end) = match answer {
            PrefillAnswer::Early(kv, rest) => (kv, Some(PrefillEnd::follow(rest, prefill_load))),
            PrefillAnswer::Done(complete) => {
                // P has completed; D's stream must not keep P loaded.
                drop(prefill_load);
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
        let stream = while_prefilling(prefill_end.as_mut(), decode_leg).await?;
        Ok(Opened {
            stream,
            prefill_end,
        })
    }
}

/// `work` beside a prefill that answered early and still runs (`end`): P failing first
/// ends it with P's error. `run()`, returning that error, drops the `PrefillEnd`, which
/// hangs up on P.
async fn while_prefilling<T>(
    end: Option<&mut PrefillEnd>,
    work: impl Future<Output = Result<T, EngineError>>,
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
    // P's request goes out, to the rank the mapping gave it: counted, and logged for a
    // sampled request, as the HTTP P/D router does before it sends.
    route_trace::record_dispatch(metrics_labels::WORKER_PREFILL, prefill);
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
    // D's request goes out: a decode never sent, its prefill having failed, is not counted.
    route_trace::record_dispatch(metrics_labels::WORKER_DECODE, decode);
    open_stream(calls.start(decode, client, request), streamed).await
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

/// `--atom-prefill-preload`: when a pair's response ends, its prefill rank is told to
/// load what its store holds of the prompt back into its device cache (a Preload
/// instruction, `AtomSessions::preload`). The conversation's next turn finds it there
/// if it is placed on that rank before the rank's other requests take the blocks.
///
/// The rank computed the prompt when the pair began, and nothing of it is held once
/// the prefill is over: its device cache gives those blocks to later requests as it
/// needs them, the ones released longest ago first. The router knows of the next turn
/// before the rank does only in that it is likely to come; the instruction moves a
/// load from the store ahead of the turn's arrival when the blocks are already gone.
/// A rank whose KV events show it still holds the prompt is not asked.
pub(crate) struct Preloads {
    config: AtomPreloadConfig,
    /// What each worker's device cache holds, by its KV events (`--kv-events`).
    device: Option<Arc<dyn PrefixMatchProvider>>,
    /// The instructions each worker has unanswered, by its URL.
    in_flight: Mutex<HashMap<String, usize>>,
}

impl Preloads {
    /// What to send when the response of a pair prefilled on `prefill` ends; None for a
    /// pair not sent over a Session, or a prompt under the minimum. Keeps the prompt.
    fn after(
        self: &Arc<Self>,
        calls: &AtomCalls,
        prefill: &Arc<dyn Worker>,
        prompt: &[u32],
    ) -> Option<Preload> {
        let AtomCalls::Session(sessions) = calls else {
            return None;
        };
        (prompt.len() >= self.config.min_tokens.max(1)).then(|| Preload {
            preloads: self.clone(),
            sessions: sessions.clone(),
            worker: prefill.clone(),
            prompt: prompt.to_vec(),
        })
    }

    /// Whether an instruction would change nothing: the KV index shows `worker` holds
    /// `prompt` but for its last blocks (by its KV events, or by the prompts routed to
    /// it where it has no exact events).
    fn held(&self, worker: &Arc<dyn Worker>, prompt: &[u32]) -> bool {
        let Some(device) = &self.device else {
            return false;
        };
        let hit = device.tiered_hits(prompt, std::slice::from_ref(worker));
        let hit = hit.first().copied().flatten().map_or(0, |hit| hit.device) as usize;
        hit + HELD_SLACK_TOKENS >= prompt.len()
    }

    /// Takes one of `url`'s unanswered instructions, unless it has its limit of them.
    fn begin(&self, url: &str) -> bool {
        let mut in_flight = self.in_flight.lock();
        let count = in_flight.entry(url.to_string()).or_default();
        if *count >= self.config.in_flight {
            return false;
        }
        *count += 1;
        true
    }

    fn end(&self, url: &str) {
        let mut in_flight = self.in_flight.lock();
        if let Some(count) = in_flight.get_mut(url) {
            *count -= 1;
            if *count == 0 {
                in_flight.remove(url);
            }
        }
    }
}

/// A prompt counts as held when the device cache misses no more than this of its end:
/// the cache holds whole blocks, so the events never show a prompt's last partial
/// block, and so short a tail is not worth an instruction.
const HELD_SLACK_TOKENS: usize = 512;

/// How long an instruction's answer is waited for: far above a load, it only frees
/// the worker's count of an instruction its rank never answers.
const PRELOAD_ANSWER: Duration = Duration::from_secs(30);

/// One response's Preload instruction, sent when the response ends.
struct Preload {
    preloads: Arc<Preloads>,
    sessions: Arc<AtomSessions>,
    worker: Arc<dyn Worker>,
    prompt: Vec<u32>,
}

impl Preload {
    /// Sends the instruction off the response's path; its answer is only counted.
    fn send(self) {
        let Self {
            preloads,
            sessions,
            worker,
            prompt,
        } = self;
        if preloads.held(&worker, &prompt) {
            return MeshMetrics::record_atom_preload("held");
        }
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            return;
        };
        if !preloads.begin(worker.url()) {
            return MeshMetrics::record_atom_preload("busy");
        }
        runtime.spawn(async move {
            let tokens = prompt.len();
            // Leaving at the bound drops the instruction, which aborts it at the rank.
            let sent = sessions.preload(&worker, prompt);
            let answer = tokio::time::timeout(PRELOAD_ANSWER, sent);
            let result = match answer.await {
                Ok(Ok(Some(held))) => {
                    MeshMetrics::record_atom_preload_tokens(tokens, held as usize);
                    "answered"
                }
                Ok(Ok(None)) => "unread",
                Ok(Err(error)) => {
                    warn!(worker = worker.url(), %error, "ATOM Preload instruction failed");
                    "failed"
                }
                Err(_) => {
                    warn!(
                        worker = worker.url(),
                        "ATOM Preload instruction went unanswered"
                    );
                    "failed"
                }
            };
            MeshMetrics::record_atom_preload(result);
            preloads.end(worker.url());
        });
    }
}

/// D's stream, holding D's load until the handle drops.
struct DecodeStream {
    stream: AtomStream,
    /// A prefill that answered early and may still run: its failure ends the stream.
    prefill_end: Option<PrefillEnd>,
    /// What the prefill rank is told once the response has ended.
    preload: Option<Preload>,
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
        if let Some(preload) = self.preload.take() {
            preload.send();
        }
    }
}

#[cfg(test)]
mod preload_tests {
    use super::*;
    use crate::core::BasicWorkerBuilder;
    use crate::kv_tiers::TieredHit;

    /// The KV events of workers that each hold the first `0` tokens of any prompt.
    #[derive(Debug)]
    struct Holds(u32);

    impl PrefixMatchProvider for Holds {
        fn tiered_hits(
            &self,
            tokens: &[u32],
            workers: &[Arc<dyn Worker>],
        ) -> Vec<Option<TieredHit>> {
            let hit = TieredHit {
                device: self.0.min(tokens.len() as u32),
                stored: Some(0),
            };
            vec![Some(hit); workers.len()]
        }
    }

    fn preloads(in_flight: usize, device: Option<u32>) -> Arc<Preloads> {
        let config = AtomPreloadConfig {
            min_tokens: 4,
            in_flight,
        };
        let device = device.map(|held| Arc::new(Holds(held)) as Arc<dyn PrefixMatchProvider>);
        let pairs = AtomPairs::new(Arc::default(), AtomPdRankMappingPolicy::None);
        pairs.with_preload(config, device).preloads.unwrap()
    }

    fn worker() -> Arc<dyn Worker> {
        Arc::new(BasicWorkerBuilder::new("grpc://p:1").build())
    }

    #[test]
    fn a_worker_has_at_most_its_limit_of_unanswered_preloads() {
        let preloads = preloads(2, None);
        assert!(preloads.begin("p") && preloads.begin("p"));
        assert!(!preloads.begin("p"));
        // Each worker has its own; an answer frees one.
        assert!(preloads.begin("q"));
        preloads.end("p");
        assert!(preloads.begin("p") && !preloads.begin("p"));
        for url in ["p", "p", "q"] {
            preloads.end(url);
        }
        assert!(preloads.in_flight.lock().is_empty());
    }

    #[test]
    fn a_prompt_the_kv_events_show_held_is_not_loaded_back() {
        let prompt = vec![1; 4096];
        // Without KV events the router cannot tell: the rank is asked.
        assert!(!preloads(1, None).held(&worker(), &prompt));
        // Held but for its tail, which the events of whole blocks never show.
        assert!(preloads(1, Some(4096)).held(&worker(), &prompt));
        assert!(preloads(1, Some(4096 - 512)).held(&worker(), &prompt));
        assert!(!preloads(1, Some(4096 - 513)).held(&worker(), &prompt));
        assert!(!preloads(1, Some(0)).held(&worker(), &prompt));
    }

    #[test]
    fn only_a_pair_sent_over_a_session_with_a_prompt_of_the_minimum_is_preloaded() {
        let preloads = preloads(1, None);
        let sessions = AtomCalls::Session(Arc::default());
        let after = |calls: &AtomCalls, prompt: &[u32]| {
            let preload = preloads.after(calls, &worker(), prompt);
            preload.map(|preload| preload.prompt)
        };
        assert_eq!(after(&sessions, &[1, 2, 3, 4]), Some(vec![1, 2, 3, 4]));
        assert_eq!(after(&sessions, &[1, 2, 3]), None);
        assert_eq!(after(&AtomCalls::Generate, &[1, 2, 3, 4]), None);
    }
}
