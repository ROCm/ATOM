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
use crate::core::placement::{PlacementPlan, PolicySource};
use crate::core::{Worker, WorkerLoadGuard, WorkerType};
use crate::observability::route_trace;
use crate::policies::LoadBalancingPolicy;
use crate::routers::grpc::engine::proto_stream_wrapper::{
    ProtoGenerateError, ProtoGenerateRequest, ProtoResponseVariant, ProtoStream,
};
use crate::routers::grpc::engine::worker_client_cache::{get_grpc_client_from_worker, GrpcClient};
use crate::routers::prepare::capabilities::Capabilities;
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
    /// An ATOM worker reads the DP session ids from them, and a policy its session.
    pub headers: Option<&'a HeaderMap>,
    /// The model the request was placed for.
    pub model_id: Option<&'a str>,
    /// The policies that placed the request, told of each dispatch (`sending`, `failed`);
    /// none where the caller places by itself.
    pub policies: Option<&'a dyn PolicySource>,
}

impl<'a> DispatchContext<'a> {
    /// `ctx`'s request, with no policy to tell.
    pub(crate) fn of(ctx: &'a ResponseContext) -> Self {
        Self {
            tokenizer: ctx.tokenizer.as_ref(),
            headers: ctx.headers.as_ref(),
            model_id: ctx.model_id.as_deref(),
            policies: None,
        }
    }

    /// The policy that places `worker`'s pool: a P/D pool's, else the model's.
    fn policy_of(&self, worker: &Arc<dyn Worker>) -> Option<Arc<dyn LoadBalancingPolicy>> {
        let policies = self.policies?;
        Some(match worker.worker_type() {
            WorkerType::Regular => policies.regular_policy(self.model_id),
            WorkerType::Prefill { .. } => policies.prefill_policy(),
            WorkerType::Decode => policies.decode_policy(),
            WorkerType::Encode => policies.encode_policy(),
        })
    }

    /// The request goes out to `worker`: the policy that placed it is told, and the
    /// dispatch counted and, for a sampled request, logged, as the HTTP routers do
    /// before they send. A request that is not sent is neither.
    pub(crate) fn sending(&self, worker: &Arc<dyn Worker>) {
        let pool = worker.worker_type().as_str();
        if let Some(policy) = self.policy_of(worker) {
            policy.on_dispatch(pool, self.headers, worker);
        }
        route_trace::record_dispatch(pool, worker);
    }

    /// `worker` failed the request with `error` before it answered: its policy is told,
    /// which places the session again, as over HTTP. A failure is a server error or a
    /// worker that could not be reached, not the request's own error.
    pub(crate) fn failed(&self, worker: &Arc<dyn Worker>, error: &EngineError) {
        if !error.is_server_failure() {
            return;
        }
        if let Some(policy) = self.policy_of(worker) {
            policy.on_dispatch_failed(self.headers, worker);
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

/// How the engine sends a P/D pair, decided once, when the router is built
/// (`GrpcPDRouter::new`), which also admits only workers the mode can pair.
#[derive(Clone, Default)]
pub(crate) enum PairMode {
    /// SGLang pairs by bootstrap dual dispatch; an ATOM pair fails (the
    /// single-worker router's engine).
    #[default]
    SglangBootstrap,
    /// ATOM pairs through `AtomPairs`, SGLang pairs by bootstrap dual dispatch.
    AtomPairs(Arc<atom::pair::AtomPairs>),
    /// vLLM Mooncake pairs (`--backend vllm`), as `vllm_pd` sends them, with
    /// the pair context of the HTTP path's adapter.
    VllmMooncake(Arc<VllmAdapter>),
}

#[derive(Clone, Default)]
pub struct GrpcEngine {
    pairs: PairMode,
    /// How each ATOM request is sent, alone or as a pair's leg.
    atom_calls: atom::AtomCalls,
}

impl GrpcEngine {
    pub fn new() -> Self {
        Self::default()
    }

    /// Sends P/D pairs as `pairs` says.
    pub(crate) fn with_pairs(pairs: PairMode) -> Self {
        Self {
            pairs,
            ..Self::default()
        }
    }

    /// What a request routed through it may carry, beyond what its model's
    /// workers take (`Capabilities::of`): a vLLM Mooncake pair's legs carry no
    /// media and no sampling seed, so a request with either is refused before
    /// either leg is sent.
    pub(crate) fn route_capabilities(&self) -> Capabilities {
        match self.pairs {
            PairMode::VllmMooncake(_) => Capabilities {
                media: false,
                sampling_seed: false,
                ..Capabilities::default()
            },
            _ => Capabilities::default(),
        }
    }

    /// Runs ATOM pairs through `pairs`, SGLang pairs through the dual dispatch.
    #[cfg(test)]
    pub(crate) fn with_atom_pairs(pairs: atom::pair::AtomPairs) -> Self {
        Self::with_pairs(PairMode::AtomPairs(Arc::new(pairs)))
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
        let loads = match (&self.pairs, atom_pair, loads) {
            (
                PairMode::AtomPairs(pairs),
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
        let handle = match (placement, &self.pairs) {
            (PlacementPlan::Single { worker, .. }, _) => {
                self.dispatch_one(worker, payload, ProtoErrorRole::Worker, ctx)
                    .await
            }
            (
                PlacementPlan::Pair {
                    prefill, decode, ..
                },
                PairMode::VllmMooncake(adapter),
            ) => {
                vllm_pd::dispatch_vllm_mooncake(
                    adapter,
                    prefill,
                    decode,
                    payload,
                    prefill_load,
                    ctx,
                )
                .await
            }
            (
                PlacementPlan::Pair {
                    prefill, decode, ..
                },
                _,
            ) => {
                // ATOM pairs run through `AtomPairs`; here both legs would run one request whole.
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
        // A worker with no client is not sent the request, and fails it.
        let mut client = get_grpc_client_from_worker(worker)
            .await
            .map_err(|_| EngineError::ConnectionAcquireFailed(worker.url().to_string()))
            .inspect_err(|e| ctx.failed(worker, e))?;

        let proto_request = match &client {
            GrpcClient::Sglang(_) => {
                ProtoGenerateRequest::Sglang(Box::new(payload_to_proto::to_sglang_proto(payload)))
            }
            GrpcClient::Vllm(_) => {
                vllm_pd::require_one_completion(payload)?;
                ProtoGenerateRequest::Vllm(Box::new(payload_to_proto::to_vllm_proto(payload)))
            }
            GrpcClient::Atom(atom_client) => {
                // One refused before it is built is not sent.
                let request = atom::request::generate_request(payload, worker.as_ref(), ctx)?;
                let streamed = request.stream;
                ctx.sending(worker);
                // ATOM's first answer is read before the dispatch returns: a failure up
                // to it is the worker's, as a status is over HTTP.
                let opened = match self.atom_calls.start(worker, atom_client, request).await {
                    Ok(responses) => atom::stream::AtomStream::start(responses, streamed).await,
                    Err(e) => Err(e),
                };
                let stream = opened.inspect_err(|e| ctx.failed(worker, e))?;
                // This worker computed the prompt: an ATOM pair's legs go through `AtomPairs`.
                let pool = worker.worker_type().as_str();
                return Ok(TokenHandle::new(Reconciling::of(pool, stream)));
            }
        };

        ctx.sending(worker);
        // A call that does not open for the worker's reason is the worker's failure.
        let opened = client.generate(proto_request).await;
        let stream = opened
            .map_err(|e| open_error(role, e))
            .inspect_err(|e| ctx.failed(worker, e))?;
        let source = ProtoStreamSource::new(stream, role);
        match role {
            // One worker's first answer is read before the dispatch returns, as ATOM's
            // is: a failure up to it is the worker's, as a status is over HTTP.
            ProtoErrorRole::Worker => {
                let answered = source.answered().await;
                Ok(TokenHandle::new(
                    answered.inspect_err(|e| ctx.failed(worker, e))?,
                ))
            }
            // A pair's legs are read by the merge: what fails after a leg opened
            // arrives in its stream and is not told.
            ProtoErrorRole::Prefill | ProtoErrorRole::Decode => Ok(TokenHandle::new(source)),
        }
    }
}

/// Whether a gRPC status stands for a server error: the codes that gRPC's HTTP mapping
/// answers with a 5xx. Any other status the worker answered with is the request's own, as
/// a 4xx is over HTTP; `call_error` also counts one from a failed connection, whatever its
/// code, as the worker's ([`is_transport_failure`]).
fn is_server_status(code: tonic::Code) -> bool {
    use tonic::Code;
    matches!(
        code,
        Code::Unknown
            | Code::DeadlineExceeded
            | Code::Unimplemented
            | Code::Internal
            | Code::Unavailable
            | Code::DataLoss
    )
}

/// Whether `status` is a failure of the connection under the call (a GOAWAY, a reset, an
/// I/O error), not an answer the worker gave. tonic builds such a status from the
/// transport's error and keeps it as the status's source (hyper's error over h2's, or
/// tonic's transport error); a status the worker answered with, read from its trailers,
/// has none. The code cannot tell them apart: tonic reads `ENHANCE_YOUR_CALM` as
/// `RESOURCE_EXHAUSTED`.
fn is_transport_failure(status: &tonic::Status) -> bool {
    std::error::Error::source(status).is_some()
}

/// The status a vLLM or SGLang call ended with before its first answer, as the error of
/// its `role`: the worker's failure where the status is a server's (the worker cannot be
/// reached, refuses for now, failed) or came from a failed connection, whatever its code
/// ([`is_transport_failure`]); else the request's own, a 400 its policy is not told of.
fn call_error(role: ProtoErrorRole, status: tonic::Status) -> EngineError {
    if !is_server_status(status.code()) && !is_transport_failure(&status) {
        return EngineError::RequestBuildFailed(status.to_string());
    }
    match role {
        ProtoErrorRole::Worker => EngineError::Transport(status),
        ProtoErrorRole::Prefill => EngineError::Prefill(status.to_string()),
        ProtoErrorRole::Decode => EngineError::DecodeError(status.to_string()),
    }
}

/// A call that did not open: by its status, or a request that could not be built where
/// the client gives none.
fn open_error(
    role: ProtoErrorRole,
    error: Box<dyn std::error::Error + Send + Sync>,
) -> EngineError {
    match error.downcast::<tonic::Status>() {
        Ok(status) => call_error(role, *status),
        Err(other) => EngineError::RequestBuildFailed(other.to_string()),
    }
}

/// Labels a call's failure by whose it is: a server's status, or a status from a failed
/// connection, where the call does not open or, for one worker, ends before its first
/// answer (`call_error`), and a proto `Error` on its stream (`classify_proto_error`). One
/// worker's is `Transport`, or `Http` where its `Error` names a client error; the PD
/// merger needs `Prefill` / `DecodeError` so the spec's typed-error contract holds.
#[derive(Copy, Clone)]
pub(crate) enum ProtoErrorRole {
    Worker,
    Prefill,
    Decode,
}

pub(crate) struct ProtoStreamSource {
    stream: ProtoStream,
    role: ProtoErrorRole,
    /// The first answer `answered` read, until the reader takes it.
    first: Option<TokenChunk>,
    finished: bool,
}

impl ProtoStreamSource {
    pub(crate) fn new(stream: ProtoStream, role: ProtoErrorRole) -> Self {
        Self {
            stream,
            role,
            first: None,
            finished: false,
        }
    }

    /// The stream once its worker has answered: its first chunk or Complete is kept for
    /// the reader. A status or an error message in its place fails the call, as one
    /// that did not open; so does a call that ends with no answer.
    async fn answered(mut self) -> Result<Self, EngineError> {
        let first = std::future::poll_fn(|cx| Pin::new(&mut self).poll_next(cx)).await;
        match first {
            Some(Ok(chunk)) => {
                self.first = Some(chunk);
                Ok(self)
            }
            // The call's own status, where it came after the response's headers.
            Some(Err(EngineError::Transport(status))) => Err(call_error(self.role, status)),
            Some(Err(error)) => Err(error),
            None => Err(EngineError::DecodeIncomplete),
        }
    }

    fn classify_proto_error(&self, error: &ProtoGenerateError) -> EngineError {
        let message = error.message().to_string();
        match self.role {
            // One worker's own client error keeps its status, as over HTTP: the
            // request's, not the worker's failure.
            ProtoErrorRole::Worker => match error.http_status() {
                Some(status) if status.is_client_error() => EngineError::Http { status, message },
                _ => EngineError::Transport(tonic::Status::internal(message)),
            },
            ProtoErrorRole::Prefill => EngineError::Prefill(message),
            ProtoErrorRole::Decode => EngineError::DecodeError(message),
        }
    }
}

impl Stream for ProtoStreamSource {
    type Item = Result<TokenChunk, EngineError>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if let Some(chunk) = self.first.take() {
            return Poll::Ready(Some(Ok(chunk)));
        }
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
                        return Poll::Ready(Some(Ok(proto_to_chunk::proto_chunk_to_chunk(chunk))));
                    }
                    ProtoResponseVariant::Complete(complete) => {
                        self.finished = true;
                        return Poll::Ready(Some(Ok(proto_to_chunk::proto_complete_to_chunk(
                            complete,
                        ))));
                    }
                    ProtoResponseVariant::Error(err) => {
                        self.finished = true;
                        let engine_err = self.classify_proto_error(&err);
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
