// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! ATOM's own P/D flow over `atom.grpc.v1`: `AtomAdapter` fills a JSON view of the
//! request fields it reads and writes, which each GenerateRequest then takes.

use std::collections::{HashMap, HashSet};
use std::pin::Pin;
use std::sync::{Arc, Mutex, RwLock, Weak};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use futures::{Future, Stream, StreamExt};
use http::StatusCode;
use serde_json::{json, Value};
use tokio::sync::oneshot;
use tracing::error;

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
use crate::core::{LoadReservation, Worker, WorkerLoadGuard, WorkerRegistry};
use crate::observability::{
    events::{Event, RequestPDSentEvent},
    metrics::metrics_labels,
    route_trace,
};
use crate::routers::grpc::engine::worker_client_cache::{get_grpc_client_from_worker, GrpcClient};
use crate::routers::prepare::generation_payload::GenerationPayload;
use crate::routers::token_handle::engine_error::EngineError;
use crate::routers::token_handle::token_chunk::TokenChunk;
use crate::routers::token_handle::token_handle::{SourceClock, TokenHandle, TokenSource};
use crate::tokenizer::traits::Tokenizer;

/// Runs ATOM pairs as ATOM's HTTP P/D router does: relay, or chunked when P's
/// instance reports a chunked-transfer template.
pub(crate) struct AtomPairs {
    pub(super) info: RwLock<Arc<AtomPrefillInfo>>,
    /// The worker each URL's info was read for, and each instance's (its base URL):
    /// a worker registered again at that URL is another, whose info is read afresh.
    /// Taken after `info`, as a read publishes both. Each with its instance's base URL.
    pub(super) read_for: RwLock<HashMap<String, ReadFor>>,
    /// Per instance, held while its GetServerInfo is read, so concurrent first pairs of
    /// its ranks read it once; it keeps a failed read's error, and when.
    reading: Mutex<HashMap<String, Arc<tokio::sync::Mutex<Option<Failed>>>>>,
    /// Per decode instance (its base URL), what its GetServerInfo says about receiving
    /// from a prefill that answered early, read on its first pair with such a prefill
    /// and again once the worker it was read for has left.
    decode_receive: Mutex<HashMap<String, ReadReceive>>,
    mapping: AtomPdRankMappingPolicy,
    workers: Arc<WorkerRegistry>,
}

/// What a pair's plan charges its workers, as the HTTP P/D router's `reserve_pair`
/// takes it: the policies read both to place the next request.
#[derive(Default)]
pub(crate) struct PairLoad {
    /// Prompt tokens charged to P until its prefill ends (the agentic policy's load).
    pub(crate) prefill_tokens: usize,
    /// The reservation `least_load` took on D at selection; kept, not charged again.
    pub(crate) decode: Option<LoadReservation>,
}

/// The worker a URL's info was read for, and its instance's base URL.
type ReadFor = (Weak<dyn Worker>, String);

/// The decode worker an instance's `chunked_receive` was read for, and what it said;
/// None for one without a usable v1 answer, which keeps the relay.
type ReadReceive = (Weak<dyn Worker>, Option<AtomChunkedReceive>);

/// A failed GetServerInfo read: when, and the error each pair that waited for it gets.
type Failed = (Instant, StatusCode, String);

impl AtomPairs {
    /// Reads each registered ATOM prefill's `kv_transfer_info` from GetServerInfo,
    /// once per instance, as the HTTP router reads `/kv_transfer_info`.
    pub(crate) async fn new(
        workers: Arc<WorkerRegistry>,
        mapping: AtomPdRankMappingPolicy,
    ) -> Result<Self, String> {
        let mut info = AtomPrefillInfo::default();
        let mut read_for = HashMap::new();
        for worker in workers.get_prefill_workers().iter().filter(|w| is_atom(w)) {
            learn(&mut info, worker).await.map_err(|e| e.to_string())?;
            let read = (Arc::downgrade(worker), base_url(worker));
            read_for.insert(worker.url().to_string(), read.clone());
            read_for.insert(base_url(worker), read);
        }
        Ok(Self {
            info: RwLock::new(Arc::new(info)),
            read_for: RwLock::new(read_for),
            reading: Mutex::default(),
            decode_receive: Mutex::default(),
            mapping,
            workers,
        })
    }

    /// The prefills' info, `prefill`'s read on its first pair when it registered later
    /// or again. Waiting for another pair's read and reading take at most the prefill's
    /// health-check timeout together; pairs that waited for a read that failed get its
    /// error.
    pub(super) async fn adapter_for(
        &self,
        prefill: &Arc<dyn Worker>,
    ) -> Result<AtomAdapter, EngineError> {
        let url = prefill.url();
        let this = Arc::downgrade(prefill);
        // The info this prefill was read into, taken with the check that it was, so no
        // read publishing meanwhile can have pruned it.
        let cached = || {
            let info = self.info.read().unwrap();
            let read_for = self.read_for.read().unwrap();
            let read = read_for
                .get(url)
                .is_some_and(|(known, _)| known.ptr_eq(&this));
            read.then(|| AtomAdapter::new(info.clone()))
        };
        if let Some(adapter) = cached() {
            return Ok(adapter);
        }
        let base = base_url(prefill);
        let gate = self
            .reading
            .lock()
            .unwrap()
            .entry(base.clone())
            .or_default()
            .clone();
        let started = Instant::now();
        let deadline = Duration::from_secs(prefill.metadata().health_config.timeout_secs);
        let read = async {
            let mut failed = gate.lock().await;
            if let Some(adapter) = cached() {
                return Ok(adapter);
            }
            if let Some((_, status, message)) = failed.as_ref().filter(|f| f.0 >= started) {
                let (status, message) = (*status, message.clone());
                return Err(EngineError::Http { status, message });
            }
            let read = self.read(prefill, &base, this.clone()).await;
            if let Err(e) = &read {
                *failed = Some(match e {
                    EngineError::Http { status, message } => {
                        (Instant::now(), *status, message.clone())
                    }
                    e => (Instant::now(), StatusCode::BAD_GATEWAY, e.to_string()),
                });
            }
            read
        };
        tokio::time::timeout(deadline, read)
            .await
            .map_err(|_| EngineError::Http {
                status: StatusCode::GATEWAY_TIMEOUT,
                message: format!("GetServerInfo on {url} timed out after {deadline:?}"),
            })?
    }

    /// Reads `prefill`'s info, or its instance's from a sibling rank still registered,
    /// and publishes it.
    async fn read(
        &self,
        prefill: &Arc<dyn Worker>,
        base: &str,
        this: Weak<dyn Worker>,
    ) -> Result<AtomAdapter, EngineError> {
        let (url, base) = (prefill.url(), base.to_string());
        let mut learned = AtomPrefillInfo::default();
        // A rank still registered read this instance: its info serves this sibling too,
        // unless this rank replaced one, whose siblings may be the old instance's.
        let sibling = {
            let read_for = self.read_for.read().unwrap();
            let replaced = read_for.contains_key(url);
            let sibling = read_for.get(&base).and_then(|(w, _)| w.upgrade());
            sibling.filter(|_| !replaced)
        };
        let registered = |w: &Arc<dyn Worker>| {
            self.workers
                .get_by_url(w.url())
                .is_some_and(|r| Arc::ptr_eq(&r, w))
        };
        if sibling.is_some_and(|w| registered(&w)) {
            let info = self.info.read().unwrap();
            if let Some(tp) = info.tp_sizes.get(&base) {
                learned.tp_sizes.insert(base.clone(), *tp);
            }
            if let Some(template) = info.chunked_transfer.get(&base) {
                learned
                    .chunked_transfer
                    .insert(base.clone(), template.clone());
            }
            if info.early_handoff.contains(&base) {
                learned.early_handoff.insert(base.clone());
            }
        }
        let read_instance = !learned.tp_sizes.contains_key(&base);
        learn(&mut learned, prefill).await?;
        let mut info = self.info.write().unwrap();
        let mut merged = AtomPrefillInfo::clone(&info);
        let mut read_for = self.read_for.write().unwrap();
        // A URL no registered worker holds any more is forgotten, with its info; a removed
        // rank's instance too, so a rank registered there again reads it afresh.
        let mut removed = HashSet::new();
        read_for.retain(|url, (w, base)| {
            let kept = w.upgrade().is_some_and(|w| registered(&w));
            if !kept && url != base {
                removed.insert(base.clone());
            }
            kept
        });
        read_for.retain(|url, (_, base)| !(url == base && removed.contains(base)));
        if read_instance {
            // What was read replaces what every rank of this instance took before.
            let ranks: Vec<String> = read_for
                .iter()
                .filter(|(_, (_, rank_base))| *rank_base == base)
                .map(|(rank, _)| rank.clone())
                .collect();
            for rank in ranks {
                learned
                    .tp_sizes
                    .insert(rank.clone(), learned.tp_sizes[&base]);
                if let Some(template) = learned.chunked_transfer.get(&base).cloned() {
                    learned.chunked_transfer.insert(rank.clone(), template);
                }
                if learned.early_handoff.contains(&base) {
                    learned.early_handoff.insert(rank);
                }
            }
        }
        for url in learned.tp_sizes.keys() {
            merged.chunked_transfer.remove(url);
            merged.early_handoff.remove(url);
        }
        merged.tp_sizes.extend(learned.tp_sizes);
        merged.chunked_transfer.extend(learned.chunked_transfer);
        merged.early_handoff.extend(learned.early_handoff);
        if read_instance {
            read_for.insert(base.clone(), (this.clone(), base.clone()));
        }
        read_for.insert(url.to_string(), (this, base));
        merged.tp_sizes.retain(|url, _| read_for.contains_key(url));
        merged
            .chunked_transfer
            .retain(|url, _| read_for.contains_key(url));
        merged
            .early_handoff
            .retain(|url| read_for.contains_key(url));
        *info = Arc::new(merged);
        // The gates no first pair is waiting on.
        self.reading
            .lock()
            .unwrap()
            .retain(|_, gate| Arc::strong_count(gate) > 1);
        Ok(AtomAdapter::new(info.clone()))
    }

    /// One attempt on the planned pair (P by the rank mapping), each leg through `calls`. Both
    /// loads are taken first, as `ReservedPair` takes them, with what the plan charges
    /// (`load`); P's ends when P completes.
    pub(crate) async fn dispatch(
        &self,
        calls: &AtomCalls,
        prefill: &Arc<dyn Worker>,
        decode: &Arc<dyn Worker>,
        payload: &GenerationPayload,
        tokenizer: Option<&dyn Tokenizer>,
        load: PairLoad,
    ) -> Result<TokenHandle, EngineError> {
        let started = Instant::now();
        let prefill =
            apply_atom_pd_rank_mapping_policy(self.mapping, &self.workers, prefill.clone(), decode);
        route_trace::keep_estimate_for(metrics_labels::WORKER_PREFILL, &prefill);
        let prefill_load =
            WorkerLoadGuard::new(prefill.clone(), None).with_prefill_tokens(load.prefill_tokens);
        let decode_load = match load.decode {
            Some(reservation) => WorkerLoadGuard::adopt(reservation),
            None => WorkerLoadGuard::new(decode.clone(), None),
        };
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
        tokenizer: Option<&dyn Tokenizer>,
        prefill_load: WorkerLoadGuard,
    ) -> Result<Opened, EngineError> {
        let adapter = self.adapter_for(prefill).await?;
        let adapter = &self.with_decode_receive(adapter, prefill, decode).await;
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
        let hop_isl = decode_request.prompt_token_ids.len();
        let mut hop_done = None;
        // D's API process prepares the decode leg while P prefills: a round trip the
        // decode's submit would otherwise wait for after P's answer, on the way to the
        // first token.
        let (answer, prepared) = tokio::join!(
            start_prefill(calls, prefill, &prefill_client, prefill_request),
            calls.prepare(&decode_client, &mut decode_request, true),
        );
        let answer = answer?;
        let prepared = prepared.map_err(decode_error)?;
        let (kv, prefill_end) =
            match answer {
                PrefillAnswer::Early(kv, rest) => {
                    (kv, Some(PrefillEnd::follow(rest, prefill_load)))
                }
                PrefillAnswer::Done(complete) => {
                    // P has completed; D's stream must not keep P loaded.
                    drop(prefill_load);
                    hop_done = Some(Instant::now());
                    tracing::info!(isl = hop_isl, epoch_ms = hop_epoch_ms(), "HOP prefill_done");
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
            let opening = calls.start_prepared(decode, &decode_client, decode_request, prepared);
            let stream = open_stream(opening, streamed).await?;
            if let Some(done) = hop_done {
                let ms = done.elapsed().as_secs_f64() * 1e3;
                tracing::info!(isl = hop_isl, ms, "HOP decode_opened");
            }
            return Ok(Opened::after_prefill(stream));
        };
        // D receives while P still prefills. P failing first ends the pair with P's
        // error; leaving here drops `prefill_end`, which hangs up on P.
        let opening = calls.start_prepared(decode, &decode_client, decode_request, prepared);
        let opening = open_stream(opening, streamed);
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

    /// `adapter` with what `decode`'s instance says about receiving from a prefill that
    /// answered early, when `prefill` offers to: the adapter asks P for an early handoff
    /// only for a decode that accepts one. Never fails: a decode that cannot be read
    /// keeps the relay.
    async fn with_decode_receive(
        &self,
        adapter: AtomAdapter,
        prefill: &Arc<dyn Worker>,
        decode: &Arc<dyn Worker>,
    ) -> AtomAdapter {
        if !adapter.prefill_info.early_handoff.contains(prefill.url()) {
            return adapter;
        }
        let base = base_url(decode);
        let known = {
            let cache = self.decode_receive.lock().unwrap();
            cache.get(&base).and_then(|(read_for, receive)| {
                let registered = read_for.upgrade().is_some_and(|w| {
                    self.workers
                        .get_by_url(w.url())
                        .is_some_and(|r| Arc::ptr_eq(&r, &w))
                });
                registered.then(|| receive.clone())
            })
        };
        let receive = match known {
            Some(receive) => receive,
            None => {
                let receive = match kv_transfer_info(decode).await {
                    Ok(data) => AtomChunkedReceive::from_kv_transfer_info(&data),
                    Err(e) => {
                        error!(decode = decode.url(), error = %e, "Cannot read the decode's chunked_receive; it keeps the relay");
                        None
                    }
                };
                let read = (Arc::downgrade(decode), receive.clone());
                self.decode_receive.lock().unwrap().insert(base, read);
                receive
            }
        };
        let Some(receive) = receive else {
            return adapter;
        };
        let mut info = AtomPrefillInfo::clone(&adapter.prefill_info);
        info.decode_receive
            .insert(decode.url().to_string(), receive);
        AtomAdapter::new(Arc::new(info))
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

/// The refusal of a pair `placement` plans from an ATOM and a non-ATOM worker, between
/// which neither P/D flow hands the KV over.
pub(crate) fn mixed_pair_refusal(placement: &PlacementPlan) -> Option<EngineError> {
    match placement {
        PlacementPlan::Pair {
            prefill, decode, ..
        } if is_atom(prefill) != is_atom(decode) => Some(internal(format!(
            "P/D pair mixes runtimes: prefill {} is {:?}, decode {} is {:?}; an ATOM worker \
             pairs only with an ATOM worker",
            prefill.url(),
            prefill.metadata().runtime_type,
            decode.url(),
            decode.metadata().runtime_type,
        ))),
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

/// Adds `worker`'s TP size and chunked template to `info`, its instance's GetServerInfo
/// read once.
async fn learn(info: &mut AtomPrefillInfo, worker: &Arc<dyn Worker>) -> Result<(), EngineError> {
    let base_url = base_url(worker);
    if !info.tp_sizes.contains_key(&base_url) {
        let data = kv_transfer_info(worker).await?;
        let source = format!("{base_url} GetServerInfo");
        let (tp, chunked) =
            parse_atom_prefill_info(&data, &source, &base_url).map_err(bad_gateway)?;
        info.tp_sizes.insert(base_url.clone(), tp);
        if let Some(template) = chunked {
            info.chunked_transfer.insert(base_url.clone(), template);
        }
        if offers_early_handoff(&data) {
            info.early_handoff.insert(base_url.clone());
        }
    }
    let url = worker.url().to_string();
    info.tp_sizes.insert(url.clone(), info.tp_sizes[&base_url]);
    if let Some(template) = info.chunked_transfer.get(&base_url).cloned() {
        info.chunked_transfer.insert(url.clone(), template);
    }
    if info.early_handoff.contains(&base_url) {
        info.early_handoff.insert(url);
    }
    Ok(())
}

/// `worker`'s instance's `/kv_transfer_info` body, as GetServerInfo carries it. Connecting
/// and reading it take at most the worker's health-check timeout together.
async fn kv_transfer_info(worker: &Arc<dyn Worker>) -> Result<Value, EngineError> {
    let url = worker.url();
    let deadline = Duration::from_secs(worker.metadata().health_config.timeout_secs);
    let read = async {
        let client = atom_client(worker)
            .await
            .ok_or_else(|| bad_gateway(format!("Failed to connect to ATOM prefill {url}")))?;
        client
            .get_server_info()
            .await
            .map_err(|e| bad_gateway(format!("GetServerInfo on {url} failed: {e}")))
    };
    let info = tokio::time::timeout(deadline, read)
        .await
        .map_err(|_| EngineError::Http {
            status: StatusCode::GATEWAY_TIMEOUT,
            message: format!("GetServerInfo on {url} timed out after {deadline:?}"),
        })??;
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

/// D's stream from its call's start, `starting`.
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

/// Evaluation timing (HOP lines): wall clock in ms, to join with the engines' logs.
pub(super) fn hop_epoch_ms() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0)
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
