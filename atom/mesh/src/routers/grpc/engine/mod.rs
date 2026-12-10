//! gRPC engine: the only subtree that imports `mesh_grpc::*` (SGLang) and
//! the vLLM engine protocol (`vllm_engine`).

pub(crate) mod atom;
pub mod payload_to_proto;
pub mod proto_stream_wrapper;
pub mod proto_to_chunk;
pub mod vllm_engine;
mod vllm_pd;
pub mod worker_client_cache;

pub(crate) mod pd_stream_merge;

use std::collections::VecDeque;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use async_trait::async_trait;
use futures::Stream;
use http::HeaderMap;

use crate::core::placement::backend::vllm::VllmAdapter;
use crate::core::placement::PlacementPlan;
use crate::core::{RuntimeType, Worker, WorkerLoadGuard};
use crate::observability::route_trace;
use crate::routers::grpc::engine::proto_stream_wrapper::{
    ProtoGenerateRequest, ProtoResponseVariant, ProtoStream,
};
use crate::routers::grpc::engine::worker_client_cache::{get_grpc_client_from_worker, GrpcClient};
use crate::routers::prepare::generation_payload::{GenerationPayload, PdMetadata};
use crate::routers::prepare::response_context::ResponseContext;
use crate::routers::token_handle::engine_error::EngineError;
use crate::routers::token_handle::token_chunk::TokenChunk;
use crate::routers::token_handle::token_handle::{TokenHandle, TokenSource};
use crate::tokenizer::traits::Tokenizer;

pub use pd_stream_merge::merge_pd_streams;

/// What a dispatch reads of its request besides the payload.
#[derive(Clone, Copy)]
pub(crate) struct DispatchContext<'a> {
    /// An ATOM worker's stop strings are encoded with it.
    pub tokenizer: &'a dyn Tokenizer,
    /// An ATOM worker reads the DP session ids from them.
    pub headers: Option<&'a HeaderMap>,
}

impl<'a> DispatchContext<'a> {
    pub(crate) fn of(ctx: &'a ResponseContext) -> Self {
        Self {
            tokenizer: ctx.tokenizer.as_ref(),
            headers: ctx.headers.as_ref(),
        }
    }
}

/// A plan's loads, taken when it is placed, as `ReservedPair` takes them over HTTP: each
/// worker's, the plan's prefill tokens charged to the worker that prefills. Dispatch hands
/// each to the part it covers, which releases it as that part ends.
pub(crate) enum PlanLoads {
    Single(WorkerLoadGuard),
    Pair {
        prefill: WorkerLoadGuard,
        decode: WorkerLoadGuard,
    },
}

impl PlanLoads {
    pub(crate) fn reserve(plan: &PlacementPlan, headers: Option<&HeaderMap>) -> Self {
        let load = |worker: &Arc<dyn Worker>| WorkerLoadGuard::new(worker.clone(), headers);
        match plan {
            PlacementPlan::Single {
                worker,
                prefill_tokens,
                ..
            } => Self::Single(load(worker).with_prefill_tokens(*prefill_tokens)),
            PlacementPlan::Pair {
                prefill,
                decode,
                prefill_tokens,
                decode_tokens,
                ..
            } => Self::Pair {
                prefill: load(prefill).with_prefill_tokens(*prefill_tokens),
                decode: load(decode).with_decode_tokens(*decode_tokens),
            },
        }
    }

    /// P's load, for P's leg, and the loads left.
    fn take_prefill(self) -> (Option<WorkerLoadGuard>, Self) {
        match self {
            Self::Pair { prefill, decode } => (Some(prefill), Self::Single(decode)),
            single => (None, single),
        }
    }

    /// `handle`, holding these loads until it drops; their prefill charges end at its
    /// first output, as HTTP's proxy body ends them at its first frame.
    pub(crate) fn held_by(self, handle: TokenHandle) -> TokenHandle {
        let loads = match self {
            Self::Single(load) => vec![load],
            Self::Pair { prefill, decode } => vec![prefill, decode],
        };
        TokenHandle::new(HoldingLoads { handle, loads })
    }
}

/// A dual dispatch's prefill leg, holding P's load until P ends (its Complete, an error
/// or its close), as HTTP's dual dispatch drops it when P answers.
struct PrefillLeg {
    handle: TokenHandle,
    load: Option<WorkerLoadGuard>,
    /// What `drain` read before the merge reads the leg.
    read: VecDeque<Result<TokenChunk, EngineError>>,
}

impl PrefillLeg {
    fn new(handle: TokenHandle, load: Option<WorkerLoadGuard>) -> Self {
        Self {
            handle,
            load,
            read: VecDeque::new(),
        }
    }

    fn poll_handle(
        &mut self,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<TokenChunk, EngineError>>> {
        let item = Pin::new(&mut self.handle).poll_next(cx);
        if let Poll::Ready(None | Some(Err(_)) | Some(Ok(TokenChunk::Complete { .. }))) = &item {
            self.load = None;
        }
        item
    }

    /// Reads P until it ends, keeping what it gives for the merge.
    async fn drain(&mut self) {
        while self.load.is_some() {
            match std::future::poll_fn(|cx| self.poll_handle(cx)).await {
                Some(item) => self.read.push_back(item),
                None => break,
            }
        }
    }
}

impl Stream for PrefillLeg {
    type Item = Result<TokenChunk, EngineError>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        match self.read.pop_front() {
            Some(item) => Poll::Ready(Some(item)),
            None => self.poll_handle(cx),
        }
    }
}

impl TokenSource for PrefillLeg {
    fn mark_completed(&mut self) {
        self.handle.mark_completed();
    }
}

struct HoldingLoads {
    handle: TokenHandle,
    loads: Vec<WorkerLoadGuard>,
}

impl Stream for HoldingLoads {
    type Item = Result<TokenChunk, EngineError>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let item = Pin::new(&mut self.handle).poll_next(cx);
        if let Poll::Ready(Some(Ok(_))) = &item {
            self.loads
                .iter_mut()
                .for_each(WorkerLoadGuard::release_prefill);
        }
        item
    }
}

impl TokenSource for HoldingLoads {
    fn mark_completed(&mut self) {
        self.handle.mark_completed();
    }
}

/// The answer to a prompt an ATOM worker computed: the cached tokens its Complete reports
/// are recorded once against the hit ratio the routing expected where the prompt ran,
/// as the HTTP routers reconcile a response's usage. Made of ATOM's answers alone, where
/// each is built: a single worker's in `dispatch_one`, a pair's in `AtomPairs::dispatch`.
pub(crate) struct Reconciling<S> {
    answer: S,
    /// The pool that computed the prompt and the routing's estimate, until recorded.
    pending: Option<(&'static str, Option<f64>)>,
}

impl<S> Reconciling<S> {
    /// `answer`, to a prompt `pool` computed. Made once the request has gone out, while
    /// the attempt's estimate can be read (`route_trace::estimate`).
    pub(crate) fn of(pool: &'static str, answer: S) -> Self {
        let pending = Some((pool, route_trace::estimate()));
        Self { answer, pending }
    }
}

impl<S: TokenSource> Stream for Reconciling<S> {
    type Item = Result<TokenChunk, EngineError>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let item = Pin::new(&mut self.answer).poll_next(cx);
        if let Poll::Ready(Some(Ok(TokenChunk::Complete { usage, meta, .. }))) = &item {
            // Once: a request sampling n above 1 completes once a sibling, for one prompt.
            if let Some((pool, estimate)) = self.pending.take() {
                let (prompt, cached) = (usage.prompt_tokens.into(), meta.cached_tokens.into());
                route_trace::reconcile(pool, estimate, prompt, cached);
            }
        }
        item
    }
}

impl<S: TokenSource> TokenSource for Reconciling<S> {
    fn mark_completed(&mut self) {
        self.answer.mark_completed();
    }
}

#[async_trait]
pub(crate) trait Dispatcher: Send + Sync {
    /// Runs `placement`, its `loads` reserved, releasing each as its part ends.
    async fn dispatch(
        &self,
        placement: &PlacementPlan,
        loads: PlanLoads,
        payload: &mut GenerationPayload,
        ctx: DispatchContext<'_>,
    ) -> Result<TokenHandle, EngineError>;
}

#[async_trait]
impl Dispatcher for GrpcEngine {
    async fn dispatch(
        &self,
        placement: &PlacementPlan,
        loads: PlanLoads,
        payload: &mut GenerationPayload,
        ctx: DispatchContext<'_>,
    ) -> Result<TokenHandle, EngineError> {
        GrpcEngine::dispatch(self, placement, loads, payload, ctx).await
    }
}

#[derive(Clone, Default)]
pub struct GrpcEngine {
    /// Runs ATOM pairs; without it, an ATOM pair fails.
    atom_pairs: Option<Arc<atom::pair::AtomPairs>>,
    /// How each ATOM request is sent, alone or as a pair's leg.
    atom_calls: atom::AtomCalls,
    /// Set when the router routes native vLLM P/D (`--backend vllm`, Mooncake):
    /// pairs are sent as `vllm_pd::dispatch_vllm_mooncake` sends them.
    vllm_mooncake: Option<Arc<VllmAdapter>>,
}

impl GrpcEngine {
    pub fn new() -> Self {
        Self::default()
    }

    /// Also sends P/D pairs as vLLM Mooncake pairs, with the pair context
    /// `adapter` gives (the HTTP path's `VllmAdapter`).
    pub fn with_vllm_mooncake(self, adapter: Arc<VllmAdapter>) -> Self {
        Self {
            vllm_mooncake: Some(adapter),
            ..self
        }
    }

    /// Runs ATOM pairs through `pairs`, SGLang and vLLM pairs through the dual dispatch.
    pub(crate) fn with_atom_pairs(pairs: atom::pair::AtomPairs) -> Self {
        Self {
            atom_pairs: Some(Arc::new(pairs)),
            ..Self::default()
        }
    }

    /// With `workers`, an ATOM request goes over its instance's Session rather than a
    /// Generate call of its own, but one sampling `n` above 1; a Session is released once
    /// none of its instance's workers is in `workers`.
    pub(crate) fn with_atom_session(
        self,
        workers: Option<Arc<crate::core::WorkerRegistry>>,
    ) -> Self {
        let atom_calls = match workers {
            Some(workers) => {
                let sessions = atom::session::AtomSessions::releasing_removed(workers);
                atom::AtomCalls::Session(Arc::new(sessions))
            }
            None => atom::AtomCalls::Generate,
        };
        Self { atom_calls, ..self }
    }

    pub(crate) async fn dispatch(
        &self,
        placement: &PlacementPlan,
        loads: PlanLoads,
        payload: &mut GenerationPayload,
        ctx: DispatchContext<'_>,
    ) -> Result<TokenHandle, EngineError> {
        let atom_pair = atom::pair::atom_pair(placement);
        let loads = match (&self.atom_pairs, atom_pair, loads) {
            (
                Some(pairs),
                Some([prefill, decode]),
                PlanLoads::Pair {
                    prefill: p,
                    decode: d,
                },
            ) => {
                return pairs
                    .dispatch(&self.atom_calls, prefill, decode, [p, d], payload, ctx)
                    .await;
            }
            (_, _, loads) => loads,
        };
        let (prefill_load, loads) = loads.take_prefill();
        let handle = match placement {
            PlacementPlan::Single { worker, .. } => {
                self.dispatch_one(worker, payload, ProtoErrorRole::Worker, ctx)
                    .await
            }
            PlacementPlan::Pair {
                prefill, decode, ..
            } if self.vllm_mooncake.is_some() => {
                let adapter = self.vllm_mooncake.as_deref().expect("guarded");
                vllm_pd::dispatch_vllm_mooncake(adapter, prefill, decode, payload, prefill_load)
                    .await
            }
            PlacementPlan::Pair {
                prefill, decode, ..
            } => {
                // ATOM pairs run through `AtomPairs`, and vLLM pairs only under
                // `--backend vllm` (a vLLM worker added after startup, through
                // `/workers`, reaches this arm too); here both legs would run one
                // request whole.
                let is_vllm = |w: &Arc<dyn Worker>| w.metadata().runtime_type == RuntimeType::Vllm;
                if is_vllm(prefill) || is_vllm(decode) {
                    let runtime = |worker: &Arc<dyn Worker>| worker.metadata().runtime_type.clone();
                    return Err(EngineError::RequestBuildFailed(format!(
                        "P/D over gRPC pairs {} prefill {} with {} decode {} only with --backend vllm",
                        runtime(prefill),
                        prefill.url(),
                        runtime(decode),
                        decode.url()
                    )));
                }
                if prefill.is_atom() || decode.is_atom() {
                    let runtime = |worker: &Arc<dyn Worker>| worker.metadata().runtime_type.clone();
                    return Err(EngineError::RequestBuildFailed(format!(
                        "P/D over gRPC cannot pair {} prefill {} with {} decode {}",
                        runtime(prefill),
                        prefill.url(),
                        runtime(decode),
                        decode.url()
                    )));
                }
                payload.pd_metadata = Some(PdMetadata {
                    bootstrap_host: prefill.bootstrap_host().to_string(),
                    bootstrap_port: prefill.bootstrap_port().map(|p| p as i32).unwrap_or(0),
                    bootstrap_room: (rand::random::<u32>() & (i32::MAX as u32)) as i32,
                });
                let payload_ref: &GenerationPayload = payload;
                let decode_opened = tokio::sync::Notify::new();
                let prefill_leg = async {
                    let role = ProtoErrorRole::Prefill;
                    let handle = self.dispatch_one(prefill, payload_ref, role, ctx).await?;
                    let mut leg = PrefillLeg::new(handle, prefill_load);
                    // D's call may open only with its first token: read P meanwhile, so
                    // P's load ends with P.
                    tokio::select! {
                        () = leg.drain() => {}
                        () = decode_opened.notified() => {}
                    }
                    Ok::<_, EngineError>(leg)
                };
                let decode_call = async {
                    let role = ProtoErrorRole::Decode;
                    let stream = self.dispatch_one(decode, payload_ref, role, ctx).await;
                    decode_opened.notify_one();
                    stream
                };
                let (prefill_result, decode_result) = tokio::join!(prefill_leg, decode_call);
                let prefill_stream = TokenHandle::new(prefill_result?);
                let decode_stream = decode_result?;
                Ok(merge_pd_streams(
                    prefill_stream,
                    decode_stream,
                    payload.logprob.input_logprobs,
                ))
            }
        }?;
        Ok(loads.held_by(handle))
    }

    async fn dispatch_one(
        &self,
        worker: &Arc<dyn Worker>,
        payload: &GenerationPayload,
        role: ProtoErrorRole,
        ctx: DispatchContext<'_>,
    ) -> Result<TokenHandle, EngineError> {
        let mut client = get_grpc_client_from_worker(worker)
            .await
            .map_err(|_| EngineError::ConnectionAcquireFailed(worker.url().to_string()))?;
        // The request about to go to this worker: counted, and logged for a sampled
        // request, as the HTTP routers do before they send. One refused before it is
        // built, or whose worker has no client, is not sent and not counted.
        let sending = || route_trace::record_dispatch(worker.worker_type().as_str(), worker);

        let proto_request = match &client {
            GrpcClient::Sglang(_) => {
                ProtoGenerateRequest::Sglang(Box::new(payload_to_proto::to_sglang_proto(payload)))
            }
            GrpcClient::Vllm(_) => {
                ProtoGenerateRequest::Vllm(Box::new(payload_to_proto::to_vllm_proto(payload)))
            }
            GrpcClient::Atom(atom_client) => {
                let request = atom::request::generate_request(payload, worker.as_ref(), ctx)?;
                let streamed = request.stream;
                sending();
                let responses = self.atom_calls.start(worker, atom_client, request).await?;
                let stream = atom::stream::AtomStream::start(responses, streamed).await?;
                // This worker computed the prompt: an ATOM pair's legs go through `AtomPairs`.
                let pool = worker.worker_type().as_str();
                return Ok(TokenHandle::new(Reconciling::of(pool, stream)));
            }
        };

        sending();
        let stream = client
            .generate(proto_request)
            .await
            .map_err(|e| EngineError::RequestBuildFailed(e.to_string()))?;

        Ok(TokenHandle::new(ProtoStreamSource::new(stream, role)))
    }
}

/// Distinguishes how a proto `Error` response on this stream is labelled:
/// single-mode worker errors flatten to `Transport`; the PD merger needs
/// `Prefill` / `DecodeError` so the spec's typed-error contract holds.
#[derive(Copy, Clone)]
pub(crate) enum ProtoErrorRole {
    Worker,
    Prefill,
    Decode,
}

pub(crate) struct ProtoStreamSource {
    stream: ProtoStream,
    role: ProtoErrorRole,
    finished: bool,
    /// vLLM: the output ids its stream chunks carried so far. A streamed vLLM
    /// request's chunks are deltas and its `Complete` repeats only the last
    /// one (smg-grpc-servicer `_complete_response`: "Rust accumulates"), so
    /// the `Complete` is given the whole output and its count here.
    vllm_streamed: Option<Vec<u32>>,
}

impl ProtoStreamSource {
    pub(crate) fn new(stream: ProtoStream, role: ProtoErrorRole) -> Self {
        let vllm_streamed = matches!(stream, ProtoStream::Vllm(_)).then(Vec::new);
        Self {
            stream,
            role,
            finished: false,
            vllm_streamed,
        }
    }

    /// A vLLM `Complete` after streamed chunks: the output the chunks carried,
    /// and its length as the completion count. One without chunks (a request
    /// that did not stream) already carries its whole output.
    fn complete_vllm_stream(&self, mut chunk: TokenChunk) -> TokenChunk {
        let Some(streamed) = self.vllm_streamed.as_ref().filter(|ids| !ids.is_empty()) else {
            return chunk;
        };
        if let TokenChunk::Complete {
            token_ids, usage, ..
        } = &mut chunk
        {
            *token_ids = streamed.clone();
            usage.completion_tokens = streamed.len() as u32;
            usage.total_tokens = usage.prompt_tokens + usage.completion_tokens;
        }
        chunk
    }

    fn classify_proto_error(&self, message: String) -> EngineError {
        match self.role {
            ProtoErrorRole::Worker => EngineError::Transport(tonic::Status::internal(message)),
            ProtoErrorRole::Prefill => EngineError::Prefill(message),
            ProtoErrorRole::Decode => EngineError::DecodeError(message),
        }
    }
}

impl Stream for ProtoStreamSource {
    type Item = Result<TokenChunk, EngineError>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if self.finished {
            return Poll::Ready(None);
        }
        loop {
            // Recreate-per-poll is sound because `AbortOnDropStream::poll_next`
            // delegates to `tonic::Streaming`, which registers the waker on the
            // underlying H2 channel rather than on the returned `Next` future.
            // Dropping the future after Pending does not lose the wake signal.
            let polled = {
                let fut = self.stream.next();
                let pinned = std::pin::pin!(fut);
                std::future::Future::poll(pinned, cx)
            };
            let next = match polled {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(v) => v,
            };
            match next {
                None => {
                    self.finished = true;
                    return Poll::Ready(None);
                }
                Some(Err(status)) => {
                    self.finished = true;
                    return Poll::Ready(Some(Err(EngineError::Transport(status))));
                }
                Some(Ok(response)) => match response.into_response() {
                    ProtoResponseVariant::Chunk(chunk) => {
                        if let Some(streamed) = self.vllm_streamed.as_mut() {
                            streamed.extend_from_slice(chunk.token_ids());
                        }
                        return Poll::Ready(Some(Ok(proto_to_chunk::proto_chunk_to_chunk(chunk))));
                    }
                    ProtoResponseVariant::Complete(complete) => {
                        self.finished = true;
                        let chunk = proto_to_chunk::proto_complete_to_chunk(complete);
                        return Poll::Ready(Some(Ok(self.complete_vllm_stream(chunk))));
                    }
                    ProtoResponseVariant::Error(err) => {
                        self.finished = true;
                        let engine_err = self.classify_proto_error(err.message().to_string());
                        return Poll::Ready(Some(Err(engine_err)));
                    }
                    ProtoResponseVariant::None => continue,
                },
            }
        }
    }
}

impl TokenSource for ProtoStreamSource {
    fn mark_completed(&mut self) {
        self.stream.mark_completed();
    }
}

#[cfg(test)]
mod tests;
