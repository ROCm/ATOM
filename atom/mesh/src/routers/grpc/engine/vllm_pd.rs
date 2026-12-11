// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! vLLM Mooncake P/D over gRPC: both legs sent at once, as the HTTP path's
//! `dispatch_vllm_mooncake_internal` sends them.
//!
//! - The pair context (engine id, bootstrap address, transfer id) is the HTTP
//!   path's own: `VllmAdapter::prepare_pair` over the prefill info read from
//!   each prefill's bootstrap `/query` at startup.
//! - Prefill gets `{do_remote_decode, transfer_id}` and a length-capped,
//!   non-streamed one-token request; decode gets `{do_remote_prefill,
//!   remote_bootstrap_addr, remote_engine_id, transfer_id}`, built up front:
//!   a Mooncake prefill returns no `kv_transfer_params` to relay.
//! - The prefill leg runs in a task of its own ([`PrefillTask`]) that reads
//!   its reply as soon as it arrives and reports how it ended. Nothing of a
//!   prefill reply waits unread in h2 while decode pulls the KV: an unread
//!   frame counts against the connection's small-frame budget, and the
//!   whole connection fails when that runs out (`GOAWAY ENHANCE_YOUR_CALM
//!   too_many_data_frames`). A prefill that fails at any time, answered or
//!   not, is seen at once and fails the pair.
//! - The dispatch returns once decode answers (its response headers, which
//!   a Python servicer sends with its first message). Until decode completes:
//!   - a prefill that fails, ends without its `Complete`, or finishes other
//!     than by the length cap (Mooncake sends KV only for
//!     FINISHED_LENGTH_CAPPED) fails the request, and decode is aborted: it
//!     would wait for KV that never comes;
//!   - a decode that fails, and a client that goes away, abort decode and
//!     *release* prefill: it runs to its one token and ends there (bounded by
//!     [`RELEASED_PREFILL_DEADLINE`]). Aborting a prefill whose KV decode may
//!     already be pulling parks one of the producer's Mooncake sender tasks
//!     until `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT` (vLLM's `record_send_reqs`
//!     drops the aborted transfer without waking the pull waiting on it); a
//!     burst of such aborts parks all of them, and every later pull from that
//!     prefill waits behind them. `ATOMESH_VLLM_PD_ABORT_RELEASED_PREFILL=1`
//!     aborts instead.
//! - `ATOMESH_VLLM_PD_KV_WAIT_TIMEOUT_SECS` (off by default): a streamed decode
//!   that has not answered that long after its prefill finished is aborted and
//!   the request fails, rather than waiting for KV indefinitely. A non-streamed
//!   decode answers only with its whole reply, so the limit does not apply to
//!   it (it would cut a long generation, not a stalled KV transfer).

use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, OnceLock};
use std::task::{Context, Poll};
use std::time::Duration;

use futures::{Stream, StreamExt};
use tokio::sync::oneshot;
use tracing::{debug, warn};

use super::payload_to_proto::{to_vllm_decode_leg, to_vllm_prefill_leg};
use super::proto_stream_wrapper::ProtoStream;
use super::vllm_engine::{is_transport_failure, AbortOnDropStream, VllmEngineClient};
use super::worker_client_cache::{get_grpc_client_from_worker, GrpcClient};
use super::{ProtoErrorRole, ProtoStreamSource};
use crate::core::placement::backend::vllm::{
    decode_kv_transfer_params, downcast, prefill_kv_transfer_params, VllmAdapter,
};
use crate::core::placement::backend::BackendAdapter;
use crate::core::{Worker, WorkerLoadGuard};
use crate::routers::prepare::generation_payload::GenerationPayload;
use crate::routers::token_handle::engine_error::EngineError;
use crate::routers::token_handle::token_chunk::{FinishReason, TokenChunk};
use crate::routers::token_handle::token_handle::{TokenHandle, TokenSource};

type GenerateCall =
    Pin<Box<dyn Future<Output = Result<AbortOnDropStream, tonic::Status>> + Send + 'static>>;

/// A generate call whose response headers have not arrived. Dropped before
/// they do, it aborts the request on the worker: the call's own reset alone
/// leaves the abort to how the server handles a cancelled call.
pub(crate) struct VllmCall {
    call: Option<GenerateCall>,
    client: VllmEngineClient,
    request_id: String,
    abort_on_drop: bool,
}

impl VllmCall {
    pub(crate) fn new(
        client: VllmEngineClient,
        req: super::vllm_engine::proto::GenerateRequest,
    ) -> Self {
        let request_id = req.request_id.clone();
        Self {
            call: Some(Box::pin(client.generate(req))),
            client,
            request_id,
            abort_on_drop: true,
        }
    }
}

impl Future for VllmCall {
    type Output = Result<AbortOnDropStream, tonic::Status>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let call = self
            .call
            .as_mut()
            .expect("VllmCall polled after it resolved");
        let result = std::task::ready!(call.as_mut().poll(cx));
        // Resolved: the stream (or the error status) owns the request now.
        self.call = None;
        Poll::Ready(result)
    }
}

impl Drop for VllmCall {
    fn drop(&mut self) {
        if self.call.is_some() && self.abort_on_drop {
            self.client.spawn_abort(
                std::mem::take(&mut self.request_id),
                "P/D leg dropped before it answered",
            );
        }
    }
}

/// A leg's error status as the request's error. A request the worker refused
/// as invalid (the servicer's INVALID_ARGUMENT, HTTP 400 on vLLM's API server)
/// is the client's error and not worth a retry; any other is the leg's.
fn leg_error(role: ProtoErrorRole, worker: &str, status: tonic::Status) -> EngineError {
    let (leg, text) = match role {
        ProtoErrorRole::Prefill => ("prefill", status_text(&status)),
        ProtoErrorRole::Decode => ("decode", status_text(&status)),
        ProtoErrorRole::Worker => return EngineError::Transport(status),
    };
    if status.code() == tonic::Code::InvalidArgument {
        return EngineError::RequestBuildFailed(format!(
            "{leg} {worker} refused the request: {text}"
        ));
    }
    let message = format!("{leg} {worker}: {text}{}", transport_note(&status));
    match role {
        ProtoErrorRole::Prefill => EngineError::Prefill(message),
        _ => EngineError::DecodeError(message),
    }
}

fn status_text(status: &tonic::Status) -> String {
    format!("{:?}: {}", status.code(), status.message())
}

async fn vllm_client(
    worker: &Arc<dyn Worker>,
    role: &str,
) -> Result<VllmEngineClient, EngineError> {
    match get_grpc_client_from_worker(worker).await {
        Ok(GrpcClient::Vllm(client)) => Ok(client),
        // Not reached: the router admits only vLLM workers under vLLM pairing
        // (`GrpcPDRouter::new`, and registration after it).
        Ok(GrpcClient::Sglang(_) | GrpcClient::Atom(_)) => Err(EngineError::RequestBuildFailed(
            format!("{role} worker {} is not a vLLM gRPC worker", worker.url()),
        )),
        Err(_) => Err(EngineError::ConnectionAcquireFailed(
            worker.url().to_string(),
        )),
    }
}

/// How long a released prefill may take to end on its own before it is aborted.
pub(crate) const RELEASED_PREFILL_DEADLINE: Duration = Duration::from_secs(1800);

fn env_flag(name: &str) -> bool {
    std::env::var(name)
        .map(|v| matches!(v.trim(), "1" | "true" | "yes" | "on"))
        .unwrap_or(false)
}

/// Whether a prefill the pair no longer needs is aborted rather than left to
/// finish (`ATOMESH_VLLM_PD_ABORT_RELEASED_PREFILL`; see the module docs).
fn abort_released_prefill() -> bool {
    static ABORT: OnceLock<bool> = OnceLock::new();
    *ABORT.get_or_init(|| env_flag("ATOMESH_VLLM_PD_ABORT_RELEASED_PREFILL"))
}

/// How long decode may take to answer after its prefill finished
/// (`ATOMESH_VLLM_PD_KV_WAIT_TIMEOUT_SECS`, whole seconds; 0 or unset: no limit).
fn kv_wait_timeout() -> Option<Duration> {
    static TIMEOUT: OnceLock<Option<Duration>> = OnceLock::new();
    *TIMEOUT.get_or_init(|| {
        parse_kv_wait_timeout(
            std::env::var("ATOMESH_VLLM_PD_KV_WAIT_TIMEOUT_SECS")
                .ok()
                .as_deref(),
        )
    })
}

/// A value that is not a whole number of seconds (`10s`, `1.5`) is refused
/// with a warning and leaves the limit off, rather than off in silence.
fn parse_kv_wait_timeout(value: Option<&str>) -> Option<Duration> {
    let value = value.map(str::trim).filter(|v| !v.is_empty())?;
    match value.parse::<u64>() {
        Ok(0) => None,
        Ok(secs) => Some(Duration::from_secs(secs)),
        Err(_) => {
            warn!(
                "ATOMESH_VLLM_PD_KV_WAIT_TIMEOUT_SECS={value:?} is not a whole number of seconds; no KV wait limit is set"
            );
            None
        }
    }
}

/// How a prefill leg ended: `Ok` once it finished by the length cap.
type PrefillOutcome = Result<(), EngineError>;

/// A prefill leg running in its own task (see the module docs). The task
/// holds P's load until P ends. Dropping it -- the pair ended, or the dispatch
/// was dropped because the client went away -- releases the leg, or aborts it
/// when `abort_on_release` is set.
struct PrefillTask {
    outcome: oneshot::Receiver<PrefillOutcome>,
    /// Sending aborts the leg; dropping it releases the leg to finish alone.
    stop: Option<oneshot::Sender<()>>,
    /// The leg ended by the length cap: nothing is left to watch.
    finished: bool,
    /// Abort rather than release an unfinished leg on drop
    /// (`ATOMESH_VLLM_PD_ABORT_RELEASED_PREFILL`).
    abort_on_release: bool,
}

impl PrefillTask {
    fn spawn(
        call: VllmCall,
        worker: String,
        load: Option<WorkerLoadGuard>,
        request_id: String,
        abort_on_release: bool,
    ) -> Self {
        let (outcome_tx, outcome) = oneshot::channel();
        let (stop, mut stop_rx) = oneshot::channel::<()>();
        tokio::spawn(async move {
            let run = read_prefill(call, worker.clone(), load, outcome_tx);
            tokio::pin!(run);
            tokio::select! {
                biased;
                stop = &mut stop_rx => match stop {
                    // Dropping `run` aborts the leg on the worker.
                    Ok(()) => debug!(%request_id, prefill = %worker, "aborting vLLM prefill"),
                    Err(_) => {
                        if tokio::time::timeout(RELEASED_PREFILL_DEADLINE, &mut run)
                            .await
                            .is_err()
                        {
                            warn!(
                                %request_id, prefill = %worker,
                                "released vLLM prefill did not end within {RELEASED_PREFILL_DEADLINE:?}; aborting it"
                            );
                        }
                    }
                },
                () = &mut run => {}
            }
        });
        Self {
            outcome,
            stop: Some(stop),
            finished: false,
            abort_on_release,
        }
    }

    /// How the leg ended, once it has.
    fn poll_outcome(&mut self, cx: &mut Context<'_>) -> Poll<PrefillOutcome> {
        let outcome = std::task::ready!(Pin::new(&mut self.outcome).poll(cx))
            // The task ended without a word: it was stopped, or it panicked.
            .unwrap_or(Err(EngineError::PrefillEarlyClose));
        if outcome.is_ok() {
            self.finished = true;
        }
        Poll::Ready(outcome)
    }
}

impl Drop for PrefillTask {
    /// The pair no longer needs the leg (decode completed or failed, or the
    /// client went away, at any point): let it finish, or abort it if so
    /// configured.
    fn drop(&mut self) {
        if let Some(stop) = self.stop.take() {
            if !self.finished && self.abort_on_release {
                let _ = stop.send(());
            }
        }
    }
}

/// Run a prefill leg to its end: its `Complete`, an error, or a close. A
/// length-capped `Complete` is `Ok`; the worker is done with the request then
/// (`mark_completed`: dropping the call sends no Abort). P's `load` ends with
/// P's reply, as HTTP's dual dispatch ends it when P answers.
async fn read_prefill(
    call: VllmCall,
    worker: String,
    load: Option<WorkerLoadGuard>,
    report: oneshot::Sender<PrefillOutcome>,
) {
    let stream = match call.await {
        Ok(stream) => stream,
        Err(status) => {
            let _ = report.send(Err(leg_error(ProtoErrorRole::Prefill, &worker, status)));
            return;
        }
    };
    let mut source = ProtoStreamSource::new(ProtoStream::vllm(stream), ProtoErrorRole::Prefill);
    let outcome = loop {
        match source.next().await {
            Some(Ok(TokenChunk::Partial { .. })) => continue,
            Some(Ok(TokenChunk::Complete { finish_reason, .. })) => {
                // The worker is done with the request either way: no abort.
                source.mark_completed();
                break if matches!(finish_reason, FinishReason::Length) {
                    Ok(())
                } else {
                    Err(EngineError::Prefill(format!(
                        "prefill {worker} finished with finish_reason {finish_reason:?}, not by the length cap; Mooncake sends its KV only for a length-capped prefill"
                    )))
                };
            }
            Some(Err(e)) => break Err(prefill_error(e, &worker)),
            None => break Err(EngineError::PrefillEarlyClose),
        }
    };
    drop(load);
    if let Err(e) = &outcome {
        debug!(prefill = %worker, error = %e, "vLLM prefill leg failed");
    }
    let _ = report.send(outcome);
}

fn prefill_error(e: EngineError, worker: &str) -> EngineError {
    match e {
        EngineError::Transport(status) => EngineError::Prefill(format!(
            "prefill {worker}: {}{}",
            status_text(&status),
            transport_note(&status)
        )),
        other => other,
    }
}

fn decode_error(e: EngineError) -> EngineError {
    match e {
        EngineError::Transport(status) => EngineError::DecodeError(format!(
            "{}{}",
            status_text(&status),
            transport_note(&status)
        )),
        other => other,
    }
}

/// Says when a status is the connection failing rather than the worker's answer.
fn transport_note(status: &tonic::Status) -> &'static str {
    if is_transport_failure(status) {
        " (the connection to the worker failed)"
    } else {
        ""
    }
}

/// How a pair is sent, from the router's environment (see the module docs).
#[derive(Clone, Copy, Debug)]
pub(crate) struct PairSettings {
    /// `ATOMESH_VLLM_PD_KV_WAIT_TIMEOUT_SECS`.
    pub kv_wait: Option<Duration>,
    /// `ATOMESH_VLLM_PD_ABORT_RELEASED_PREFILL`.
    pub abort_released_prefill: bool,
}

impl PairSettings {
    fn from_env() -> Self {
        Self {
            kv_wait: kv_wait_timeout(),
            abort_released_prefill: abort_released_prefill(),
        }
    }
}

/// Refuses, as the client's error (400), a request for several completions
/// (`n` > 1): a pair's decode output is read as one choice, so the others
/// would be mixed into it or lost. (`best_of` > 1 is refused before, on the
/// gRPC `/v1/completions` path.)
fn require_one_completion(payload: &GenerationPayload) -> Result<(), EngineError> {
    match payload.sampling.n {
        n if n > 1 => Err(EngineError::RequestBuildFailed(format!(
            "vLLM P/D over gRPC serves one completion per request, not n = {n}"
        ))),
        _ => Ok(()),
    }
}

/// Send a vLLM Mooncake P/D pair (see the module docs).
pub(crate) async fn dispatch_vllm_mooncake(
    adapter: &VllmAdapter,
    prefill: &Arc<dyn Worker>,
    decode: &Arc<dyn Worker>,
    payload: &GenerationPayload,
    prefill_load: Option<WorkerLoadGuard>,
) -> Result<TokenHandle, EngineError> {
    dispatch_vllm_mooncake_with(
        adapter,
        prefill,
        decode,
        payload,
        prefill_load,
        PairSettings::from_env(),
    )
    .await
}

pub(crate) async fn dispatch_vllm_mooncake_with(
    adapter: &VllmAdapter,
    prefill: &Arc<dyn Worker>,
    decode: &Arc<dyn Worker>,
    payload: &GenerationPayload,
    prefill_load: Option<WorkerLoadGuard>,
    settings: PairSettings,
) -> Result<TokenHandle, EngineError> {
    require_one_completion(payload)?;
    let ctx = adapter
        .prepare_pair(prefill.as_ref(), decode.as_ref())
        .map_err(|e| {
            EngineError::Prefill(format!(
                "cannot pair vLLM prefill {} with decode {}: {e}",
                prefill.url(),
                decode.url()
            ))
        })?;
    let pair = downcast(&ctx).map_err(|e| EngineError::Prefill(e.to_string()))?;
    let prefill_client = vllm_client(prefill, "prefill").await?;
    let decode_client = vllm_client(decode, "decode").await?;

    let prefill_req = to_vllm_prefill_leg(
        payload,
        &prefill_kv_transfer_params(&pair.transfer_id),
        prefill.dp_rank(),
    );
    let decode_req =
        to_vllm_decode_leg(payload, &decode_kv_transfer_params(pair), decode.dp_rank());
    debug!(
        request_id = %payload.request_id,
        transfer_id = %pair.transfer_id,
        prefill = %prefill.url(),
        decode = %decode.url(),
        remote_engine_id = %pair.engine_id,
        "vLLM Mooncake P/D over gRPC"
    );

    let mut prefill_task = PrefillTask::spawn(
        VllmCall::new(prefill_client, prefill_req),
        prefill.url().to_string(),
        prefill_load,
        payload.request_id.clone(),
        settings.abort_released_prefill,
    );
    let mut decode_call = VllmCall::new(decode_client, decode_req);
    // Armed once prefill finished, when a KV wait timeout is set.
    let kv_wait = tokio::time::sleep(Duration::MAX);
    tokio::pin!(kv_wait);
    let mut kv_wait_armed = false;
    let decode_stream = loop {
        tokio::select! {
            // A decode that answered wins over a prefill failure seen in the
            // same poll: its KV arrived.
            biased;
            answer = &mut decode_call => match answer {
                Ok(stream) => break stream,
                Err(status) => {
                    warn!(
                        request_id = %payload.request_id, decode = %decode.url(), %status,
                        transport = is_transport_failure(&status),
                        "vLLM decode failed; releasing prefill"
                    );
                    drop(prefill_task);
                    return Err(leg_error(ProtoErrorRole::Decode, decode.url(), status));
                }
            },
            outcome = std::future::poll_fn(|cx| prefill_task.poll_outcome(cx)),
                if !prefill_task.finished =>
            {
                match outcome {
                    Ok(()) => {
                        // Only a streamed decode answers (sends its headers)
                        // once its KV is in: a non-streamed one answers with
                        // its whole reply, so the limit would cut generation.
                        if let Some(timeout) = settings.kv_wait.filter(|_| payload.stream) {
                            kv_wait.as_mut().reset(tokio::time::Instant::now() + timeout);
                            kv_wait_armed = true;
                        }
                    }
                    Err(error) => {
                        warn!(
                            request_id = %payload.request_id, prefill = %prefill.url(), %error,
                            "vLLM prefill failed; aborting decode"
                        );
                        // Dropping the decode call aborts it (Abort RPC): it
                        // would otherwise wait for KV that never comes.
                        return Err(error);
                    }
                }
            }
            () = &mut kv_wait, if kv_wait_armed => {
                warn!(
                    request_id = %payload.request_id, decode = %decode.url(),
                    transfer_id = %pair.transfer_id,
                    "vLLM decode did not answer within the KV wait timeout after its prefill finished; aborting decode"
                );
                return Err(EngineError::DecodeError(format!(
                    "decode {} did not answer within {:?} after its prefill finished (KV transfer {})",
                    decode.url(),
                    settings.kv_wait.unwrap_or_default(),
                    pair.transfer_id
                )));
            }
        }
    };

    let decode = ProtoStreamSource::new(ProtoStream::vllm(decode_stream), ProtoErrorRole::Decode);
    let prefill = (!prefill_task.finished).then_some(prefill_task);
    Ok(TokenHandle::new(VllmPair {
        decode: Some(decode),
        prefill,
    }))
}

/// A vLLM Mooncake pair once decode answered: decode's output is the reply,
/// and a prefill still running is watched beside it (the gRPC counterpart of
/// the HTTP dispatch's prefill-failure handling, ROCm/ATOM#3782). See the
/// module docs for what ends the pair and how.
struct VllmPair {
    /// `None` once the pair ended.
    decode: Option<ProtoStreamSource>,
    /// `None` once prefill finished by the length cap, or the pair ended.
    prefill: Option<PrefillTask>,
}

impl VllmPair {
    fn end(
        &mut self,
        item: Result<TokenChunk, EngineError>,
    ) -> Poll<Option<<Self as Stream>::Item>> {
        // Dropping decode unread aborts it, unless it completed; dropping a
        // prefill still running releases (or aborts) it.
        self.decode = None;
        self.prefill = None;
        Poll::Ready(Some(item))
    }
}

impl Stream for VllmPair {
    type Item = Result<TokenChunk, EngineError>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        let Some(decode) = this.decode.as_mut() else {
            return Poll::Ready(None);
        };
        match Pin::new(decode).poll_next(cx) {
            Poll::Ready(Some(Ok(partial @ TokenChunk::Partial { .. }))) => {
                return Poll::Ready(Some(Ok(partial)));
            }
            Poll::Ready(Some(Ok(complete @ TokenChunk::Complete { .. }))) => {
                if let Some(d) = this.decode.as_mut() {
                    d.mark_completed();
                }
                return this.end(Ok(complete));
            }
            Poll::Ready(Some(Err(e))) => return this.end(Err(decode_error(e))),
            Poll::Ready(None) => return this.end(Err(EngineError::DecodeIncomplete)),
            Poll::Pending => {}
        }
        let Some(prefill) = this.prefill.as_mut() else {
            return Poll::Pending;
        };
        match prefill.poll_outcome(cx) {
            Poll::Pending => Poll::Pending,
            // Decode was Pending when polled above, and registered its waker.
            Poll::Ready(Ok(())) => {
                this.prefill = None;
                Poll::Pending
            }
            Poll::Ready(Err(e)) => {
                warn!(error = %e, "vLLM prefill failed after decode answered; aborting decode");
                this.end(Err(e))
            }
        }
    }
}

impl TokenSource for VllmPair {
    fn mark_completed(&mut self) {
        if let Some(d) = self.decode.as_mut() {
            d.mark_completed();
        }
    }
}

#[cfg(test)]
#[path = "vllm_pd_tests.rs"]
mod tests;
