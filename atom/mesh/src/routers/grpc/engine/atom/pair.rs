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
use crate::observability::metrics::metrics_labels::{WORKER_DECODE, WORKER_PREFILL};
use crate::observability::route_trace::record_dispatch;
use crate::policies::LateDecodeBinder;
use crate::routers::grpc::engine::worker_client_cache::{get_grpc_client_from_worker, GrpcClient};
use crate::routers::grpc::engine::DispatchContext;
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
    /// Fixes D's rank when D's leg is sent (`--dp-session-late-bind`); None keeps the plan's.
    late_binder: Option<Arc<dyn LateDecodeBinder>>,
    /// Late binding picks among every decode worker, not only the planned one's URL's ranks.
    late_group_all: bool,
}

impl AtomPairs {
    pub(crate) fn new(workers: Arc<WorkerRegistry>, mapping: AtomPdRankMappingPolicy) -> Self {
        Self {
            info: RwLock::default(),
            decodes_read: RwLock::default(),
            mapping,
            workers,
            late_binder: None,
            late_group_all: false,
        }
    }

    pub(crate) fn with_late_binder(mut self, binder: Arc<dyn LateDecodeBinder>) -> Self {
        self.late_binder = Some(binder);
        self
    }

    /// Late binding over every decode worker (`--dp-session-instance-group all`).
    pub(crate) fn with_late_group_all(mut self, all: bool) -> Self {
        self.late_group_all = all;
        self
    }

    /// The available ranks of `decode`'s instance (with `late_group_all`, every decode
    /// worker of `decode`'s model and connection mode, as the planner's decode pool), by
    /// URL and DP rank. The context term's maximum is over these, as at plan time over the
    /// planner's healthy ranks: an unavailable rank's KV is not known to still be running.
    fn instance_ranks(&self, decode: &Arc<dyn Worker>) -> Vec<Arc<dyn Worker>> {
        let base = base_url(decode);
        let same_pool = |rank: &Arc<dyn Worker>| {
            rank.model_id() == decode.model_id()
                && std::mem::discriminant(rank.connection_mode())
                    == std::mem::discriminant(decode.connection_mode())
        };
        let mut ranks: Vec<_> = (self.workers.get_decode_workers().into_iter())
            .filter(|rank| {
                // A worker at the planned URL may be another model's, registered there since.
                same_pool(rank)
                    && (self.late_group_all || base_url(rank) == base)
                    && rank.is_available()
            })
            .collect();
        ranks.sort_by_key(|rank| (base_url(rank), rank.dp_rank()));
        ranks
    }

    /// Under late binding, where D's leg goes among its instance's ranks (`planned_only`:
    /// D's rank alone), its lease claimed there; Some only for another rank, D's load moved.
    pub(crate) async fn bind_late(
        &self,
        decode: &Arc<dyn Worker>,
        planned_only: bool,
        payload: &GenerationPayload,
        request: DispatchContext<'_>,
        decode_load: &mut WorkerLoadGuard,
    ) -> Result<Option<Arc<dyn Worker>>, EngineError> {
        let Some(binder) = self.late_binder.as_ref() else {
            return Ok(None);
        };
        let ranks = if planned_only {
            // Only the planned rank, while it can still take the request.
            [decode.clone()]
                .into_iter()
                .filter(|rank| rank.is_available())
                .collect()
        } else {
            self.instance_ranks(decode)
        };
        let lease = decode_load.lease_mut();
        let tokens = &payload.token_ids;
        let picked = binder
            .rebind(&ranks, decode, tokens, request.headers, lease)
            .await;
        let picked = picked.and_then(|pick| ranks.get(pick));
        let Some(pick) = picked.filter(|rank| rank.is_available()) else {
            // No rank chosen: D stays on its planned rank, claimed there, if that rank is
            // still there; else no decode can take the request.
            if !decode.is_available() {
                return Err(EngineError::Http {
                    status: StatusCode::SERVICE_UNAVAILABLE,
                    message: format!(
                        "decode {} became unavailable before its leg was sent, and no other decode rank was picked",
                        decode.url()
                    ),
                });
            }
            if let Some(lease) = decode_load.lease_mut() {
                lease.claim_on(decode.as_ref());
            }
            return Ok(None);
        };
        // The same worker object: a replacement registered at D's URL is another worker.
        if std::ptr::addr_eq(Arc::as_ptr(pick), Arc::as_ptr(decode)) {
            return Ok(None);
        }
        decode_load.retarget(pick.clone());
        Ok(Some(pick.clone()))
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
        let [mut prefill_load, mut decode_load] = loads;
        // This tree's ATOM pair keeps its planned decode rank; its lease is claimed there.
        self.bind_late(decode, true, payload, ctx, &mut decode_load)
            .await?;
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
            .run(calls, &prefill, decode, payload, ctx, prefill_load, &mut decode_load)
            .await
            .inspect_err(|e| {
                error!(prefill = prefill.url(), decode = decode.url(), error = %e, "ATOM P/D failed")
            })?;
        Ok(TokenHandle::new(DecodeStream {
            stream: opened.stream,
            prefill_end: opened.prefill_end,
            _load: decode_load,
        }))
    }

    async fn run(
        &self,
        calls: &AtomCalls,
        prefill: &Arc<dyn Worker>,
        decode: &Arc<dyn Worker>,
        payload: &GenerationPayload,
        request: DispatchContext<'_>,
        prefill_load: WorkerLoadGuard,
        decode_load: &mut WorkerLoadGuard,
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
                    record_dispatch(WORKER_PREFILL, prefill);
                    run_prefill(calls, prefill, &prefill_client, prefill_request).await?;
                    drop(prefill_load);
                    Ok::<_, EngineError>(())
                },
                async {
                    record_dispatch(WORKER_DECODE, decode);
                    decode_load.sent();
                    open_decode(calls, decode, &decode_client, decode_request).await
                },
            )?;
            return Ok(Opened::after_prefill(stream));
        }
        // P answers its handoff: at once when it took the early handoff asked of it,
        // else with its Complete, when the prefill has ended.
        record_dispatch(WORKER_PREFILL, prefill);
        let (kv, prefill_end) =
            match start_prefill(calls, prefill, &prefill_client, prefill_request).await? {
                PrefillAnswer::Early(kv, rest) => {
                    (kv, Some(PrefillEnd::follow(rest, prefill_load)))
                }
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
        let Some(mut prefill_end) = prefill_end else {
            record_dispatch(WORKER_DECODE, decode);
            decode_load.sent();
            let stream = open_decode(calls, decode, &decode_client, decode_request).await?;
            return Ok(Opened::after_prefill(stream));
        };
        // D receives while P still prefills. P failing first ends the pair with P's
        // error; leaving here drops `prefill_end`, which hangs up on P.
        // D counts as sent, and is recorded, once its call starts: P may fail before this
        // is polled.
        let opening = async {
            record_dispatch(WORKER_DECODE, decode);
            decode_load.sent();
            open_decode(calls, decode, &decode_client, decode_request).await
        };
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
        } if prefill.is_atom() && decode.is_atom() => Some([prefill, decode]),
        _ => None,
    }
}

/// The URL of `worker`'s instance, which its ranks share.
fn base_url(worker: &Arc<dyn Worker>) -> String {
    worker.base_url().trim_end_matches('/').to_string()
}

async fn atom_client(worker: &Arc<dyn Worker>) -> Option<AtomClient> {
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
    let opened = match calls.start(decode, client, request).await {
        Ok(responses) => AtomStream::start(responses, streamed).await,
        Err(e) => Err(e),
    };
    opened.map_err(|e| match e {
        EngineError::Transport(s) => bad_gateway(format!("Decode server error: {s}")),
        EngineError::DecodeIncomplete => bad_gateway("Decode stream ended unanswered".into()),
        e => e,
    })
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
