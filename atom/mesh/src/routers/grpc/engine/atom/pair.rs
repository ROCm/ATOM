// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! ATOM's own P/D flow over `atom.grpc.v1`: `AtomAdapter::plan_pair` plans the pair
//! (`AtomPairPlan`), which each GenerateRequest then takes.

use std::pin::Pin;
use std::sync::{Arc, RwLock};
use std::task::{Context, Poll};
use std::time::Duration;

use futures::{Stream, StreamExt};
use http::StatusCode;
use serde_json::Value;
use tracing::error;

use super::request::generate_request;
use super::stream::{http_error, AtomStream};
use super::{server_info_within, AtomCalls, AtomClient, ServerInfoError};
use crate::atom_engine::grpc::{
    generate_response::Response, GenerateComplete, GenerateRequest, GenerateResponse,
};
use crate::config::types::AtomPdRankMappingPolicy;
use crate::core::placement::backend::atom::{
    apply_atom_pd_rank_mapping_policy, parse_atom_prefill_info, AtomAdapter, AtomPairPlan,
    AtomPrefillInfo,
};
use crate::core::placement::backend::BackendAdapter;
use crate::core::placement::PlacementPlan;
use crate::core::{Worker, WorkerLoadGuard, WorkerRegistry};
use crate::observability::events::{Event, RequestPDSentEvent};
use crate::observability::metrics::metrics_labels;
use crate::observability::route_trace;
use crate::routers::grpc::engine::worker_client_cache::{get_grpc_client_from_worker, GrpcClient};
use crate::routers::grpc::engine::DispatchContext;
use crate::routers::prepare::generation_payload::GenerationPayload;
use crate::routers::token_handle::engine_error::EngineError;
use crate::routers::token_handle::token_chunk::TokenChunk;
use crate::routers::token_handle::token_handle::{TokenHandle, TokenSource};

/// Runs ATOM pairs as ATOM's HTTP P/D router does: relay, or chunked when P's
/// instance reports a chunked-transfer template.
pub(crate) struct AtomPairs {
    /// Each prefill's TP size and chunked template, by worker and instance URL, read
    /// from its instance's GetServerInfo on its first pair.
    info: RwLock<Arc<AtomPrefillInfo>>,
    mapping: AtomPdRankMappingPolicy,
    workers: Arc<WorkerRegistry>,
}

impl AtomPairs {
    pub(crate) fn new(workers: Arc<WorkerRegistry>, mapping: AtomPdRankMappingPolicy) -> Self {
        Self {
            info: RwLock::default(),
            mapping,
            workers,
        }
    }

    /// The prefills' info, with `prefill`'s, read once for all ranks of its instance.
    async fn adapter_for(&self, prefill: &Arc<dyn Worker>) -> Result<AtomAdapter, EngineError> {
        let (url, base) = (prefill.url().to_string(), base_url(prefill));
        let known = {
            let info = self.info.read().unwrap();
            if info.tp_sizes.contains_key(&url) {
                return Ok(AtomAdapter::new(info.clone()));
            }
            let chunked = info.chunked_transfer.get(&base).cloned();
            info.tp_sizes.get(&base).map(|tp| (*tp, chunked))
        };
        let (tp, chunked) = match known {
            Some(known) => known,
            None => kv_transfer_info(prefill, &base).await?,
        };
        let mut info = self.info.write().unwrap();
        let mut next = AtomPrefillInfo {
            tp_sizes: info.tp_sizes.clone(),
            chunked_transfer: info.chunked_transfer.clone(),
            ..Default::default()
        };
        for key in [url, base] {
            next.tp_sizes.insert(key.clone(), tp);
            if let Some(template) = &chunked {
                next.chunked_transfer.insert(key, template.clone());
            }
        }
        *info = Arc::new(next);
        Ok(AtomAdapter::new(info.clone()))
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
        let stream = self
            .run(calls, &prefill, decode, payload, ctx, prefill_load)
            .await
            .inspect_err(|e| {
                error!(prefill = prefill.url(), decode = decode.url(), error = %e, "ATOM P/D failed")
            })?;
        Ok(TokenHandle::new(DecodeStream {
            stream,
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
    ) -> Result<AtomStream, EngineError> {
        let prefill_failed = |e: &EngineError| self.prefill_failed(prefill, decode, request, e);
        // P's instance not answering for its info, or with one that does not read, fails
        // the request as P does.
        let adapter = &self
            .adapter_for(prefill)
            .await
            .inspect_err(prefill_failed)?;
        let ctx = adapter
            .prepare_pair(prefill.as_ref(), decode.as_ref())
            .map_err(internal)?;
        // A gRPC request is one prompt without media: one sequence chunks; no early handoff.
        let chunkable = payload.sampling.n == 1;
        let plan = adapter
            .plan_pair(&ctx, chunkable, false)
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
            .ok_or_else(|| no_client(prefill))
            .inspect_err(prefill_failed)?;
        let decode_client = atom_client(decode)
            .await
            .ok_or_else(|| no_client(decode))
            .inspect_err(|e| request.failed(decode, e))?;
        let prefilling = async {
            let complete = run_prefill(calls, prefill, &prefill_client, prefill_request, request);
            complete.await.inspect_err(prefill_failed)
        };

        if plan.decode_kv.is_some() {
            // D's stream is returned only after P completes; either failing drops,
            // and so cancels, the other's call.
            let (_, stream) = tokio::try_join!(
                async {
                    prefilling.await?;
                    drop(prefill_load);
                    Ok::<_, EngineError>(())
                },
                open_decode(calls, decode, &decode_client, decode_request, request),
            )?;
            return Ok(stream);
        }
        let complete = prefilling.await?;
        // P has completed; D's stream must not keep P loaded.
        drop(prefill_load);
        let kv = complete
            .kv_transfer_params_json
            .ok_or_else(|| bad_gateway("Prefill response missing kv_transfer_params".into()))?;
        let mut kv: Value = serde_json::from_str(&kv)
            .map_err(|e| bad_gateway(format!("Prefill kv_transfer_params parse error: {e}")))?;
        adapter.enrich_decode_kv(&mut kv, &ctx).map_err(internal)?;
        decode_request.kv_transfer_params_json = Some(kv.to_string());
        open_decode(calls, decode, &decode_client, decode_request, request).await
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
        let follows_decode = self.mapping == AtomPdRankMappingPolicy::Idx2Idx
            && prefill.dp_rank().is_some()
            && prefill.dp_rank() == decode.dp_rank();
        if follows_decode {
            ctx.failed(decode, error);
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

async fn atom_client(worker: &Arc<dyn Worker>) -> Option<AtomClient> {
    match get_grpc_client_from_worker(worker).await {
        Ok(GrpcClient::Atom(client)) => Some(client),
        _ => None,
    }
}

/// The TP size and chunked template in `worker`'s instance's `/kv_transfer_info`, as
/// GetServerInfo carries it. Connecting and reading take at most the worker's health timeout.
async fn kv_transfer_info(
    worker: &Arc<dyn Worker>,
    base: &str,
) -> Result<(usize, Option<Value>), EngineError> {
    let url = worker.url();
    let deadline = Duration::from_secs(worker.metadata().health_config.timeout_secs);
    let connect = async {
        let client = atom_client(worker).await;
        client.ok_or_else(|| format!("Failed to connect to ATOM prefill {url}"))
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
    let data: Value = serde_json::from_str(&info.kv_transfer_info_json)
        .map_err(|e| bad_gateway(format!("Parse {url} GetServerInfo kv_transfer_info: {e}")))?;
    parse_atom_prefill_info(&data, &format!("{base} GetServerInfo"), base).map_err(bad_gateway)
}

/// P's call up to its Complete. A failed call or stream takes the 502 ATOM's HTTP P/D
/// router answers it with; over the Session, its own refusals keep their statuses.
async fn run_prefill(
    calls: &AtomCalls,
    prefill: &Arc<dyn Worker>,
    client: &AtomClient,
    request: GenerateRequest,
    ctx: DispatchContext<'_>,
) -> Result<GenerateComplete, EngineError> {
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
                Some(Response::Complete(complete)) => {
                    // What P reused of the prompt, against what its selection expected.
                    let (prompt, cached) = (complete.prompt_tokens, complete.cached_tokens);
                    let estimate = route_trace::estimate();
                    let pool = metrics_labels::WORKER_PREFILL;
                    route_trace::reconcile(pool, estimate, prompt.into(), cached.into());
                    return Ok(complete);
                }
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
    let opened = match calls.start(decode, client, request).await {
        Ok(responses) => AtomStream::start(responses, streamed).await,
        Err(e) => Err(e),
    };
    // D's first answer is read here: a failure up to it is D's.
    opened
        .map_err(|e| match e {
            EngineError::Transport(s) => bad_gateway(format!("Decode server error: {s}")),
            EngineError::DecodeIncomplete => bad_gateway("Decode stream ended unanswered".into()),
            e => e,
        })
        .inspect_err(|e| ctx.failed(decode, e))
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
    _load: WorkerLoadGuard,
}

impl Stream for DecodeStream {
    type Item = Result<TokenChunk, EngineError>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.stream.poll_next_unpin(cx)
    }
}

impl TokenSource for DecodeStream {
    fn mark_completed(&mut self) {
        self.stream.mark_completed();
    }
}
