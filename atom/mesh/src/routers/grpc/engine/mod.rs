//! gRPC engine: the only subtree that imports `mesh_grpc::*`.

pub(crate) mod atom;
pub mod payload_to_proto;
pub mod proto_stream_wrapper;
pub mod proto_to_chunk;
pub mod worker_client_cache;

pub(crate) mod pd_stream_merge;

use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use async_trait::async_trait;
use futures::Stream;

use crate::core::placement::traits::PdPlanner;
use crate::core::placement::types::{PlacementError, RequestDescriptor};
use crate::core::placement::PlacementPlan;
use crate::core::Worker;
use crate::policies::RouteLease;
use crate::routers::grpc::engine::proto_stream_wrapper::{
    ProtoGenerateRequest, ProtoResponseVariant, ProtoStream,
};
use crate::routers::grpc::engine::worker_client_cache::{get_grpc_client_from_worker, GrpcClient};
use crate::routers::prepare::generation_payload::{GenerationPayload, PdMetadata};
use crate::routers::token_handle::engine_error::EngineError;
use crate::routers::token_handle::token_chunk::TokenChunk;
use crate::routers::token_handle::token_handle::{TokenHandle, TokenSource};
use crate::tokenizer::traits::Tokenizer;

pub use pd_stream_merge::merge_pd_streams;

/// Selects the decode worker of a placement that left it to its prefill's handoff
/// (`PlacementPlan::decode_at_handoff`).
pub(crate) struct DecodeAtHandoff<'a> {
    pub planner: &'a dyn PdPlanner,
    /// The request as its prefill was planned for it, less its prompt tokens.
    pub request: RequestDescriptor<'a>,
}

impl DecodeAtHandoff<'_> {
    /// The decode policy's selection now, for the request with the prompt `tokens`.
    pub(crate) async fn select(&self, tokens: &[u32]) -> Result<Arc<dyn Worker>, PlacementError> {
        let request = RequestDescriptor {
            tokens: (!tokens.is_empty()).then_some(tokens),
            ..self.request.clone()
        };
        self.planner.plan_decode(&request).await
    }
}

#[async_trait]
pub(crate) trait Dispatcher: Send + Sync {
    /// `tokenizer` is the request's; an ATOM worker's stop strings are encoded with it.
    async fn dispatch(
        &self,
        placement: &PlacementPlan,
        payload: &mut GenerationPayload,
        tokenizer: &Arc<dyn Tokenizer>,
    ) -> Result<TokenHandle, EngineError>;

    /// Whether dispatch takes `placement`'s load itself, releasing each worker's
    /// as its part ends, so the pipeline takes none.
    fn holds_load(&self, _placement: &PlacementPlan) -> bool {
        false
    }

    /// [`Self::dispatch`] of a placement whose load dispatch takes (`holds_load`), with
    /// `lease`: the request in the record of the policy that selected the placement's
    /// prefill worker (`PdPlanner::plan_tracked`). Dispatch tells it when the prefill
    /// completes, and drops it when the request leaves that worker. With `handoff`,
    /// `placement` left its decode worker to the handoff, where dispatch selects it and
    /// takes its load.
    async fn dispatch_tracked(
        &self,
        placement: &PlacementPlan,
        payload: &mut GenerationPayload,
        tokenizer: &Arc<dyn Tokenizer>,
        _lease: Option<RouteLease>,
        _handoff: Option<&DecodeAtHandoff<'_>>,
    ) -> Result<TokenHandle, EngineError> {
        self.dispatch(placement, payload, tokenizer).await
    }
}

#[async_trait]
impl Dispatcher for GrpcEngine {
    async fn dispatch(
        &self,
        placement: &PlacementPlan,
        payload: &mut GenerationPayload,
        tokenizer: &Arc<dyn Tokenizer>,
    ) -> Result<TokenHandle, EngineError> {
        GrpcEngine::dispatch(self, placement, payload, tokenizer).await
    }

    fn holds_load(&self, placement: &PlacementPlan) -> bool {
        self.atom_pairs.is_some() && atom::pair::atom_pair(placement).is_some()
    }

    async fn dispatch_tracked(
        &self,
        placement: &PlacementPlan,
        payload: &mut GenerationPayload,
        tokenizer: &Arc<dyn Tokenizer>,
        lease: Option<RouteLease>,
        handoff: Option<&DecodeAtHandoff<'_>>,
    ) -> Result<TokenHandle, EngineError> {
        GrpcEngine::dispatch_tracked(self, placement, payload, tokenizer, lease, handoff).await
    }
}

#[derive(Clone, Default)]
pub struct GrpcEngine {
    /// Runs ATOM pairs; without it, an ATOM pair fails.
    atom_pairs: Option<Arc<atom::pair::AtomPairs>>,
    /// How each ATOM request is sent, alone or as a pair's leg.
    atom_calls: atom::AtomCalls,
}

impl GrpcEngine {
    pub fn new() -> Self {
        Self::default()
    }

    /// Runs ATOM pairs through `pairs`, SGLang and vLLM pairs through the dual dispatch.
    pub(crate) fn with_atom_pairs(pairs: atom::pair::AtomPairs) -> Self {
        Self {
            atom_pairs: Some(Arc::new(pairs)),
            ..Self::default()
        }
    }

    /// With `workers`, every ATOM request goes over its instance's Session rather than
    /// a Generate call of its own; a Session is released once none of its instance's
    /// workers is in `workers`.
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

    pub async fn dispatch(
        &self,
        placement: &PlacementPlan,
        payload: &mut GenerationPayload,
        tokenizer: &Arc<dyn Tokenizer>,
    ) -> Result<TokenHandle, EngineError> {
        self.dispatch_tracked(placement, payload, tokenizer, None, None)
            .await
    }

    /// [`Self::dispatch`] with the prefill selection's `lease`, which an ATOM pair
    /// follows on its prefill worker, and with `handoff`, which selects the decode
    /// worker an ATOM pair's plan left to the handoff. Any other placement leaves
    /// both: the pipeline hands them over only with the load (`Dispatcher::holds_load`).
    pub(crate) async fn dispatch_tracked(
        &self,
        placement: &PlacementPlan,
        payload: &mut GenerationPayload,
        tokenizer: &Arc<dyn Tokenizer>,
        lease: Option<RouteLease>,
        handoff: Option<&DecodeAtHandoff<'_>>,
    ) -> Result<TokenHandle, EngineError> {
        let atom_pair = atom::pair::atom_pair(placement);
        if let (Some(pairs), Some([prefill, decode])) = (&self.atom_pairs, atom_pair) {
            return pairs
                .dispatch(
                    &self.atom_calls,
                    prefill,
                    decode,
                    payload,
                    tokenizer.as_ref(),
                    placement.prefill_tokens(),
                    lease,
                    handoff,
                )
                .await;
        }
        match placement {
            PlacementPlan::Single { worker, .. } => {
                self.dispatch_one(worker, payload, ProtoErrorRole::Worker, tokenizer)
                    .await
            }
            PlacementPlan::Pair {
                prefill, decode, ..
            } => {
                payload.pd_metadata = Some(PdMetadata {
                    bootstrap_host: prefill.bootstrap_host().to_string(),
                    bootstrap_port: prefill.bootstrap_port().map(|p| p as i32).unwrap_or(0),
                    bootstrap_room: (rand::random::<u32>() & (i32::MAX as u32)) as i32,
                });
                let payload_ref: &GenerationPayload = payload;
                // The first leg to fail drops the other, which cancels its call.
                let (prefill_stream, decode_stream) = tokio::try_join!(
                    self.dispatch_one(prefill, payload_ref, ProtoErrorRole::Prefill, tokenizer),
                    self.dispatch_one(decode, payload_ref, ProtoErrorRole::Decode, tokenizer),
                )?;
                Ok(merge_pd_streams(
                    prefill_stream,
                    decode_stream,
                    payload.logprob.input_logprobs,
                ))
            }
        }
    }

    async fn dispatch_one(
        &self,
        worker: &Arc<dyn Worker>,
        payload: &GenerationPayload,
        role: ProtoErrorRole,
        tokenizer: &Arc<dyn Tokenizer>,
    ) -> Result<TokenHandle, EngineError> {
        let mut client = get_grpc_client_from_worker(worker)
            .await
            .map_err(|_| EngineError::ConnectionAcquireFailed(worker.url().to_string()))?;

        let proto_request = match &client {
            GrpcClient::Sglang(_) => {
                ProtoGenerateRequest::Sglang(Box::new(payload_to_proto::to_sglang_proto(payload)))
            }
            GrpcClient::Vllm(_) => {
                ProtoGenerateRequest::Vllm(Box::new(payload_to_proto::to_vllm_proto(payload)))
            }
            GrpcClient::Atom(atom_client) => {
                let request =
                    atom::request::generate_request(payload, worker.as_ref(), tokenizer.as_ref())?;
                let (streamed, started) = (request.stream, std::time::Instant::now());
                let responses = self.atom_calls.start(worker, atom_client, request).await?;
                let stream = atom::stream::AtomStream::start(responses, streamed, started).await?;
                return Ok(TokenHandle::new(stream));
            }
        };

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
}

impl ProtoStreamSource {
    pub(crate) fn new(stream: ProtoStream, role: ProtoErrorRole) -> Self {
        Self {
            stream,
            role,
            finished: false,
        }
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
