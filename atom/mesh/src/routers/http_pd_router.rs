use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
    time::{Duration, Instant},
};

use async_trait::async_trait;
use axum::{
    body::Body,
    extract::Request,
    http::{header::CONTENT_TYPE, HeaderMap, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
};
use futures_util::StreamExt;

#[cfg(test)]
#[path = "../../tests/routing/http_pd_load_tests.rs"]
mod load_tests;

use memchr::memmem;
use reqwest::Client;
use serde_json::{json, Value};
use tracing::{debug, error, info, warn};

use crate::routers::prepare::inference::InferenceMetadata;

use crate::{
    config::types::{AtomPdRankMappingPolicy, BackendType, RetryConfig, VllmKvConnector},
    core::{
        placement::{
            backend::{
                atom::{
                    self, offers_early_handoff, AtomAdapter, AtomChunkedReceive, AtomPrefillInfo,
                    EC_TRANSFER_PARAMS,
                },
                sglang::SglangAdapter,
                vllm::{VllmAdapter, VllmPrefillInfo},
                vllm_moriio::VllmMoriioAdapter,
                vllm_moriio_write::VllmMoriioWriteAdapter,
                BackendAdapter, PairCtx, PdFlow,
            },
            planner::DefaultPlanner,
            registry_adapters::{PolicyRegistryAdapter, WorkerRegistryAdapter},
            traits::PdPlanner,
            types::{AdapterError, PlacementPlan, Protocol, RequestDescriptor},
        },
        RetryExecutor, Worker, WorkerLoadGuard, WorkerRegistry, UNKNOWN_MODEL_ID,
    },
    observability::{
        events::{self, Event},
        metrics::{metrics_labels, MeshMetrics},
    },
    policies::PolicyRegistry,
    routers::{
        comm::{
            error, header_utils,
            metrics_utils::{error_type_from_status, route_to_endpoint},
            placement_response::placement_err_to_response,
        },
        RouterTrait,
    },
};

#[derive(Clone)]
pub struct PDRouter {
    pub worker_registry: Arc<WorkerRegistry>,
    pub policy_registry: Arc<PolicyRegistry>,
    pub client: Client,
    pub retry_config: RetryConfig,
    pub backend: BackendType,
    pub atom_pd_rank_mapping_policy: AtomPdRankMappingPolicy,
    pub planner: Arc<dyn PdPlanner>,
    policies: Arc<PolicyRegistryAdapter>,
    /// Runs the backend's pairs; the router follows its [`PdProfile`].
    pub adapter: Arc<dyn BackendAdapter>,
    /// How long P waits on E before encoding the media itself.
    encode_timeout: Duration,
    /// `--atom-pd-concurrent` (ATOM backend only): relay-mode chat requests open
    /// the D leg at the same time as the P leg and send P's KV metadata as a
    /// late line.
    atom_pd_concurrent: bool,
    /// `ATOM_MESH_PD_STORE_OWNERS=1` (ATOM backend, with `--kv-events`): D's KV metadata
    /// carries where P's Mooncake Store holds each chunk of the prompt (`store_owners`),
    /// so D loads its own node's chunks from the Store and pulls the rest from P.
    store_owners: Option<Arc<crate::kv_storage::StorageSources>>,
}

/// D route that accepts a two-line body: the request, then `{"kv_transfer_params": ...}`.
const ATOM_LATE_KV_PATH: &str = "/v1/pd/late_kv/chat/completions";

/// Whether the request already carries prompt IDs, so D needs no echo from P.
fn body_carries_prompt_ids(body: &Value) -> bool {
    body.get("prompt_token_ids")
        .and_then(Value::as_array)
        .is_some_and(|ids| !ids.is_empty())
}

/// One newline-terminated JSON line. Compact serde output escapes every
/// control character inside strings, so the only raw `\n` is the terminator.
fn json_line(value: &Value) -> Result<bytes::Bytes, serde_json::Error> {
    let mut line = serde_json::to_vec(value)?;
    line.push(b'\n');
    Ok(line.into())
}

/// Line 2 of a late-kv body. Takes `kv` by value and moves it into a one-entry
/// object, so P's echoed `prompt_token_ids` are serialized in place, not copied.
fn late_kv_line(kv: Value) -> Result<bytes::Bytes, serde_json::Error> {
    let mut line = serde_json::Map::with_capacity(1);
    line.insert("kv_transfer_params".to_string(), kv);
    json_line(&Value::Object(line))
}

/// The serial relay's decode body, rebuilt from the two late-kv lines.
fn relay_body(head: &[u8], kv_line: &[u8]) -> Result<Vec<u8>, serde_json::Error> {
    let mut body: Value = serde_json::from_slice(head)?;
    let mut late: Value = serde_json::from_slice(kv_line)?;
    if let Some(obj) = body.as_object_mut() {
        obj.insert(
            "kv_transfer_params".to_string(),
            late["kv_transfer_params"].take(),
        );
    }
    serde_json::to_vec(&body)
}

static LATE_KV_FALLBACK_WARNED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

impl std::fmt::Debug for PDRouter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PDRouter")
            .field("worker_registry", &self.worker_registry)
            .field("client", &self.client)
            .field("retry_config", &self.retry_config)
            .field("backend", &self.backend)
            .field(
                "atom_pd_rank_mapping_policy",
                &self.atom_pd_rank_mapping_policy,
            )
            .finish()
    }
}

/// What a parallel switch's evacuated decode answers (the engine's
/// `PARALLEL_SWITCH_EVACUATED`); it contains `parallel_switch::STOPPED`.
const EVACUATED: &str = "parallel switch: stopped (evacuated)";

/// A streamed decode leg that a parallel switch may evacuate: the decode then
/// ends its stream with an `atom_evacuated` frame carrying the tokens it made,
/// and the stream goes on on another healthy decode, which resumes the request
/// from those tokens (`atom_resume`: the prompt from the Store, the tokens
/// recomputed) and streams only what follows. The client sees one stream.
struct Evacuation {
    client: Client,
    registry: Arc<WorkerRegistry>,
    route: String,
    body: Value,
    headers: HeaderMap,
    tried: Vec<String>,
    /// every token the evacuated decodes made, in order
    made: Vec<Value>,
    /// how many of `made` the client has the text of (the last evacuation
    /// frame's `text_tokens`): the next decode sends the text of the rest
    text_tokens: Option<u64>,
    /// the last evacuated decode's handoff of the request's KV, which it
    /// keeps for the next decode to pull (`atom_resume.handoff`)
    handoff: Option<Value>,
    /// the last evacuated decode had not started pulling the prompt's KV from
    /// its prefill, which still holds it: with nothing made, the next decode
    /// gets the request as it came and pulls it from there (no Store resume)
    pull: bool,
}

type ByteStream = std::pin::Pin<
    Box<dyn futures_util::Stream<Item = Result<bytes::Bytes, reqwest::Error>> + Send>,
>;

impl Evacuation {
    /// The frames of `upstream`, and after an evacuation those of the decode
    /// that carries the stream on.
    fn carry(
        self,
        upstream: impl futures_util::Stream<Item = Result<bytes::Bytes, reqwest::Error>>
            + Send
            + 'static,
    ) -> impl futures_util::Stream<Item = Result<bytes::Bytes, reqwest::Error>> + Send + 'static
    {
        let upstream: ByteStream = Box::pin(upstream);
        futures_util::stream::unfold(
            (
                Some(upstream),
                Vec::<u8>::new(),
                self,
                None::<WorkerLoadGuard>,
            ),
            |(upstream, mut buf, mut ev, guard)| async move {
                let mut upstream = upstream?;
                loop {
                    match upstream.next().await {
                        Some(Ok(chunk)) => {
                            buf.extend_from_slice(&chunk);
                            // whole frames only; the rest waits for more bytes
                            let Some(end) = memmem::rfind(&buf, b"\n\n").map(|i| i + 2) else {
                                continue;
                            };
                            let at = memmem::find(&buf[..end], b"data: {\"atom_evacuated\"");
                            let Some(at) = at else {
                                let out = bytes::Bytes::copy_from_slice(&buf[..end]);
                                buf.drain(..end);
                                return Some((Ok(out), (Some(upstream), buf, ev, guard)));
                            };
                            let before = bytes::Bytes::copy_from_slice(&buf[..at]);
                            let frame_end =
                                memmem::find(&buf[at..], b"\n\n").map_or(buf.len(), |i| at + i);
                            let frame: Value =
                                serde_json::from_slice(&buf[at + 6..frame_end]).unwrap_or_default();
                            buf.clear();
                            if let Some(ids) =
                                frame["atom_evacuated"]["output_token_ids"].as_array()
                            {
                                ev.made.extend(ids.iter().cloned());
                            }
                            ev.text_tokens = frame["atom_evacuated"]["text_tokens"].as_u64();
                            ev.handoff = frame["atom_evacuated"]
                                .get("handoff")
                                .filter(|h| h.is_object())
                                .cloned();
                            ev.pull = frame["atom_evacuated"]["pull"].as_bool() == Some(true);
                            match ev.resume().await {
                                Ok((next, g)) => {
                                    return Some((Ok(before), (Some(next), buf, ev, Some(g))))
                                }
                                Err(e) => {
                                    warn!("ATOM decode evacuated and not carried on: {e}");
                                    let mut out = before.to_vec();
                                    out.extend_from_slice(
                                        format!(
                                            "data: {}\n\ndata: [DONE]\n\n",
                                            json!({"error": {"type": "server_error",
                                                "code": "server_abort", "message": e}})
                                        )
                                        .as_bytes(),
                                    );
                                    return Some((Ok(out.into()), (None, buf, ev, guard)));
                                }
                            }
                        }
                        Some(Err(e)) => return Some((Err(e), (None, buf, ev, guard))),
                        None => {
                            if buf.is_empty() {
                                return None;
                            }
                            let out = bytes::Bytes::from(std::mem::take(&mut buf));
                            return Some((Ok(out), (None, buf, ev, guard)));
                        }
                    }
                }
            },
        )
    }

    /// Send the request on to the healthy decode with the least load, as a
    /// resume of what was made; its byte stream and load guard.
    async fn resume(&mut self) -> Result<(ByteStream, WorkerLoadGuard), String> {
        loop {
            let next = self
                .registry
                .get_decode_workers()
                .into_iter()
                .filter(|w| w.is_healthy() && !self.tried.iter().any(|u| u == w.url()))
                .min_by_key(|w| w.load())
                .ok_or("every decode is switched away")?;
            self.tried.push(next.url().to_string());
            warn!(
                to = %next.url(),
                tokens = self.made.len(),
                "ATOM decode evacuated by a parallel switch; carrying the stream on"
            );
            let mut body = self.body.clone();
            if !(self.pull && self.made.is_empty()) {
                body["atom_resume"] = json!({"output_token_ids": self.made});
                if let Some(n) = self.text_tokens {
                    body["atom_resume"]["text_tokens"] = json!(n);
                }
                if let Some(handoff) = &self.handoff {
                    body["atom_resume"]["handoff"] = handoff.clone();
                }
            }
            let body = next
                .prepare_request(body)
                .await
                .map_err(|e| format!("{e:?}"))?;
            let headers = header_utils::inference_request_headers(
                &self.headers,
                &self.route,
                next.api_key().as_deref(),
            )
            .map_err(|_| "bad worker credentials".to_string())?;
            let guard = WorkerLoadGuard::new(next.clone(), Some(&self.headers));
            let res = self
                .client
                .post(next.endpoint_url(&self.route))
                .headers(headers)
                .json(&body)
                .send()
                .await
                .map_err(|e| e.to_string())?;
            if res.status().is_success() {
                return Ok((Box::pin(res.bytes_stream()), guard));
            }
            let status = res.status();
            let text = res.text().await.unwrap_or_default();
            if status == StatusCode::SERVICE_UNAVAILABLE
                && text.contains(crate::core::parallel_switch::STOPPED)
            {
                continue;
            }
            return Err(format!("decode {} answered {status}: {text}", next.url()));
        }
    }
}

/// Reserve both workers once, then transfer each guard to its actual execution.
pub(crate) struct ReservedPair {
    pub prefill: Arc<dyn Worker>,
    pub decode: Arc<dyn Worker>,
    load: parking_lot::Mutex<Option<[WorkerLoadGuard; 2]>>,
    canceled: tokio::sync::watch::Sender<bool>,
}

impl ReservedPair {
    fn take_load(&self) -> Result<[WorkerLoadGuard; 2], Response> {
        self.load.lock().take().ok_or_else(|| {
            error::internal_error(
                "placement_unavailable",
                "Reserved placement was already executed or canceled",
            )
        })
    }

    #[cfg(feature = "ext-proc")]
    pub(crate) fn cancel(&self) {
        self.canceled.send_replace(true);
        // An unaccepted execution still owns both guards here.
        self.load.lock().take();
    }
}

/// Owns one worker attempt through response consumption, including cancellation.
struct WorkerOutcome {
    worker: Option<Arc<dyn Worker>>,
    policy: Arc<dyn crate::policies::LoadBalancingPolicy>,
    status: Option<StatusCode>,
}

impl WorkerOutcome {
    fn record_error(&self, worker: &dyn Worker) {
        let kind = worker.worker_type().as_str();
        let error = self
            .status
            .filter(|s| s.is_client_error() || s.is_server_error())
            .map(error_type_from_status)
            .unwrap_or(metrics_labels::ERROR_BACKEND);
        MeshMetrics::record_worker_error(kind, metrics_labels::CONNECTION_HTTP, error);
    }

    fn finish(&mut self, body_ok: bool) {
        if let Some(worker) = self.worker.take() {
            let success = body_ok
                && self
                    .status
                    .is_some_and(|s| s.is_success() || s.is_redirection());
            if !body_ok || self.status.is_some_and(|s| s.is_server_error()) {
                worker.record_outcome(false);
            } else if success {
                worker.record_outcome(true);
            }
            if !body_ok
                || self
                    .status
                    .is_some_and(|s| s.is_client_error() || s.is_server_error())
            {
                self.record_error(worker.as_ref());
            }
            self.policy.on_request_complete(worker.url(), success);
        }
    }
}

impl Drop for WorkerOutcome {
    fn drop(&mut self) {
        if let Some(worker) = self.worker.take() {
            // Cancellation alone is not evidence of an unhealthy worker.
            if self.status.is_some_and(|s| s.is_server_error()) {
                worker.record_outcome(false);
                self.record_error(worker.as_ref());
            }
            self.policy.on_request_complete(worker.url(), false);
            debug!(
                worker_url = worker.url(),
                "worker response canceled before completion"
            );
        }
    }
}

/// A server error, or no response (`None`): the session may be placed again.
fn dispatch_failed(status: Option<StatusCode>) -> bool {
    status.is_none_or(|status| status.is_server_error())
}

struct WorkerResponse {
    inner: reqwest::Response,
    outcome: WorkerOutcome,
}

impl WorkerResponse {
    fn status(&self) -> StatusCode {
        self.inner.status()
    }
    fn headers(&self) -> &HeaderMap {
        self.inner.headers()
    }

    async fn bytes(self) -> Result<bytes::Bytes, reqwest::Error> {
        let Self { inner, mut outcome } = self;
        let result = inner.bytes().await;
        outcome.finish(result.is_ok());
        result
    }

    async fn drain(self) -> Result<(), reqwest::Error> {
        let Self { inner, mut outcome } = self;
        let mut stream = inner.bytes_stream();
        while let Some(chunk) = stream.next().await {
            if let Err(error) = chunk {
                outcome.finish(false);
                return Err(error);
            }
        }
        outcome.finish(true);
        Ok(())
    }

    /// Reads and discards a response whose request the caller re-sends to the
    /// same worker under the same dispatch: no outcome, error or completion is
    /// recorded for it. Canceled while reading, it completes as a cancellation.
    async fn discard_for_resend(self) {
        let Self { inner, mut outcome } = self;
        let _ = inner.bytes().await;
        outcome.worker.take();
    }

    async fn text(self) -> Result<String, reqwest::Error> {
        let Self { inner, mut outcome } = self;
        let result = inner.text().await;
        outcome.finish(result.is_ok());
        result
    }

    async fn json<T: serde::de::DeserializeOwned>(self) -> Result<T, reqwest::Error> {
        let Self { inner, mut outcome } = self;
        let result = inner.json().await;
        outcome.finish(result.is_ok());
        result
    }

    /// Read the body line by line (an early-handoff prefill's NDJSON answer).
    fn into_lines(self) -> NdjsonLines {
        let Self { inner, outcome } = self;
        NdjsonLines {
            stream: inner.bytes_stream().boxed(),
            buf: Vec::new(),
            scanned: 0,
            outcome,
        }
    }

    fn bytes_stream(
        self,
    ) -> impl futures_util::Stream<Item = Result<bytes::Bytes, reqwest::Error>> + Send {
        let Self { inner, outcome } = self;
        futures_util::stream::unfold(
            (Box::pin(inner.bytes_stream()), outcome),
            |(mut stream, mut outcome)| async move {
                match stream.next().await {
                    Some(result) => {
                        if result
                            .as_ref()
                            .is_ok_and(|b| memmem::find(b, b"data: [DONE]").is_some())
                        {
                            outcome.finish(true);
                        } else if result.is_err() {
                            outcome.finish(false);
                        }
                        Some((result, (stream, outcome)))
                    }
                    None => {
                        outcome.finish(true);
                        None
                    }
                }
            },
        )
    }
}

/// Set by an ATOM prefill that answered before its prefill ended (early
/// handoff): its body is NDJSON, the handoff on line 1 and
/// `{"atom_pd_prefill_done": {"ok": bool, "finish_reason": ...}}` on line 2.
const ATOM_EARLY_HANDOFF_HEADER: &str = "x-atom-pd-early-handoff";

/// A worker response body read line by line. Lines have no size limit: an
/// early handoff's first line can carry a long prompt's token ids.
struct NdjsonLines {
    stream: futures_util::stream::BoxStream<'static, Result<bytes::Bytes, reqwest::Error>>,
    buf: Vec<u8>,
    /// Bytes of `buf` already searched for a newline.
    scanned: usize,
    outcome: WorkerOutcome,
}

impl NdjsonLines {
    /// The next line without its '\n'; an unterminated tail is the last line.
    async fn next_line(&mut self) -> Result<Option<Vec<u8>>, reqwest::Error> {
        loop {
            if let Some(pos) = memchr::memchr(b'\n', &self.buf[self.scanned..]) {
                let end = self.scanned + pos;
                let rest = self.buf.split_off(end + 1);
                let mut line = std::mem::replace(&mut self.buf, rest);
                line.pop();
                self.scanned = 0;
                return Ok(Some(line));
            }
            self.scanned = self.buf.len();
            match self.stream.next().await {
                Some(chunk) => self.buf.extend_from_slice(&chunk?),
                None if self.buf.is_empty() => return Ok(None),
                None => {
                    self.scanned = 0;
                    return Ok(Some(std::mem::take(&mut self.buf)));
                }
            }
        }
    }

    /// The next line that is not blank.
    async fn next_json_line(&mut self) -> Result<Option<Vec<u8>>, reqwest::Error> {
        loop {
            match self.next_line().await? {
                Some(line) if line.trim_ascii().is_empty() => continue,
                other => return Ok(other),
            }
        }
    }

    /// Wait for the prefill's end: Ok once P reports `ok: true` (and its body
    /// ends), Err if it reports a failure or its body ends or fails first.
    async fn prefill_done(mut self) -> Result<(), String> {
        loop {
            let line = match self.next_json_line().await {
                Ok(Some(line)) => line,
                Ok(None) => {
                    self.outcome.finish(false);
                    return Err("prefill ended without atom_pd_prefill_done".to_string());
                }
                Err(e) => {
                    self.outcome.finish(false);
                    return Err(format!("prefill stream failed: {e}"));
                }
            };
            let done = serde_json::from_slice::<Value>(&line)
                .ok()
                .and_then(|mut v| v.get_mut("atom_pd_prefill_done").map(Value::take));
            let Some(done) = done else {
                debug!(
                    "ignoring an early-handoff prefill line without atom_pd_prefill_done: {}",
                    String::from_utf8_lossy(&line[..line.len().min(256)])
                );
                continue;
            };
            if done.get("ok").and_then(Value::as_bool) != Some(true) {
                self.outcome.finish(false);
                return Err(format!(
                    "prefill failed after its early handoff: finish_reason={}",
                    done.get("finish_reason").unwrap_or(&Value::Null)
                ));
            }
            // P ends its body right after the terminal line. A body that fails
            // here is a failed prefill too: the caller answers 502 for it.
            while let Some(chunk) = self.stream.next().await {
                if let Err(e) = chunk {
                    self.outcome.finish(false);
                    return Err(format!(
                        "prefill stream failed after atom_pd_prefill_done: {e}"
                    ));
                }
            }
            self.outcome.finish(true);
            return Ok(());
        }
    }
}

/// The rest of an early-handoff prefill after its line 1: the wait for line 2
/// (the prefill's end) and P's load guard, held until that end. Dropping it
/// hangs up on P, which aborts the prefill.
struct PrefillEnd {
    done: std::pin::Pin<Box<dyn std::future::Future<Output = Result<(), String>> + Send>>,
    guard: WorkerLoadGuard,
}

/// A failed prefill leg and the client response it maps to: the one place
/// that turns a prefill transport error or error status into a response.
#[derive(Debug)]
/// Marks a prefill error answer as P's parallel switch stopping the leg.
#[derive(Clone, Copy)]
struct PrefillSwitched;

struct PrefillError {
    status: StatusCode,
    code: &'static str,
    message: String,
}

impl PrefillError {
    /// P could not be reached or did not answer.
    fn transport(error: impl std::fmt::Display) -> Self {
        Self {
            status: StatusCode::BAD_GATEWAY,
            code: "prefill_server_error",
            message: format!("Prefill server error: {error}"),
        }
    }

    /// P answered with an error status: its status and body reach the client.
    /// Reading the body also records the worker's outcome.
    async fn from_response(response: WorkerResponse) -> Self {
        let status = response.status();
        let body = response
            .text()
            .await
            .unwrap_or_else(|_| "Unknown prefill error".to_string());
        Self {
            status,
            code: "prefill_error",
            message: format!("Prefill server error ({status}): {body}"),
        }
    }

    fn into_response(self) -> Response {
        error::create_error(self.status, self.code, self.message)
    }

    /// The SSE frame that ends a stream whose headers were already sent.
    fn sse_event(&self) -> bytes::Bytes {
        error::sse_error_event(self.status, self.code, &self.message)
    }
}

/// A prefill leg running beside its decode: the spawned task and the failure
/// it reports. A successful P reports nothing, so it never interrupts D.
/// Cancel prefill on dispatch errors; successful streams can detach its drain.
struct PrefillTask {
    handle: Option<tokio::task::JoinHandle<()>>,
    failed: futures_util::future::Fuse<tokio::sync::oneshot::Receiver<PrefillError>>,
}

impl PrefillTask {
    /// Spawns `work`, which ends in P's failure or success. An explicit
    /// cancellation of the reservation aborts it; dropping the reservation
    /// does not, since an HTTP prefill may still be draining after decode ends.
    fn spawn(
        work: impl std::future::Future<Output = Result<(), PrefillError>> + Send + 'static,
        mut canceled: tokio::sync::watch::Receiver<bool>,
    ) -> Self {
        let (failed_tx, failed) = tokio::sync::oneshot::channel();
        let work = crate::observability::route_trace::carry(async move {
            if let Err(error) = work.await {
                let _ = failed_tx.send(error);
            }
        });
        let handle = tokio::spawn(async move {
            tokio::select! {
                biased;
                _ = async {
                    if canceled.wait_for(|value| *value).await.is_err() {
                        std::future::pending::<()>().await;
                    }
                } => {},
                _ = work => {},
            }
        });
        Self {
            handle: Some(handle),
            failed: futures_util::FutureExt::fuse(failed),
        }
    }

    /// Runs `fut` unless P fails first.
    async fn race<T>(
        &mut self,
        fut: impl std::future::Future<Output = T>,
    ) -> Result<T, PrefillError> {
        tokio::select! {
            biased;
            Ok(error) = &mut self.failed => Err(error),
            value = fut => Ok(value),
        }
    }

    /// Lets P finish on its own (an HTTP prefill may still be draining) and
    /// returns its failure, which never resolves if P succeeds.
    fn detach(mut self) -> impl std::future::Future<Output = PrefillError> + Send + 'static {
        self.handle.take();
        let failed = std::mem::replace(&mut self.failed, futures_util::future::Fuse::terminated());
        async move {
            match failed.await {
                Ok(error) => error,
                Err(_) => std::future::pending().await,
            }
        }
    }

    /// Waits briefly for P's drain, then drops (and aborts) the task.
    async fn finish(mut self) {
        let Some(handle) = self.handle.as_mut() else {
            return;
        };
        match tokio::time::timeout(Duration::from_secs(5), handle).await {
            Ok(Ok(())) => {}
            Ok(Err(error)) => warn!(%error, "prefill task failed"),
            Err(_) => warn!("prefill response drain timed out; canceling task"),
        }
    }
}

impl Drop for PrefillTask {
    fn drop(&mut self) {
        if let Some(task) = &self.handle {
            task.abort();
        }
    }
}

/// `stream`, ended with P's error frame as soon as `failure` resolves; D's
/// stream is dropped then, including while it is waiting for KV.
fn abort_stream_on<E: Send + 'static>(
    stream: impl futures_util::Stream<Item = Result<bytes::Bytes, E>> + Send + 'static,
    failure: impl std::future::Future<Output = PrefillError> + Send + 'static,
) -> impl futures_util::Stream<Item = Result<bytes::Bytes, E>> + Send {
    futures_util::stream::unfold(
        (Some(stream.boxed()), Box::pin(failure)),
        |(stream, mut failure)| async move {
            let mut stream = stream?;
            tokio::select! {
                biased;
                error = &mut failure => {
                    drop(stream);
                    Some((Ok(error.sse_event()), (None, failure)))
                }
                chunk = stream.next() => chunk.map(|chunk| (chunk, (Some(stream), failure))),
            }
        },
    )
}

#[derive(Clone)]
struct PDRequestContext<'a> {
    route: &'a str,
    batch_size: Option<usize>,
    is_stream: bool,
    return_logprob: bool,
    request_text: Option<&'a str>,
    tokens: Option<&'a [u32]>,
    media_count: usize,
    model_id: Option<&'a str>,
    headers: Option<Arc<HeaderMap>>,
}

impl<'a> PDRequestContext<'a> {
    fn from_metadata(metadata: &'a InferenceMetadata, headers: Option<&HeaderMap>) -> Self {
        Self {
            route: metadata.route,
            batch_size: metadata.batch_size,
            is_stream: metadata.stream,
            return_logprob: metadata.return_logprob,
            request_text: Some(&metadata.text),
            tokens: None,
            media_count: metadata.media_count,
            model_id: metadata.model.as_deref().filter(|model| !model.is_empty()),
            headers: headers.cloned().map(Arc::new),
        }
    }
}

impl PDRouter {
    async fn proxy_to_first_prefill_worker(
        &self,
        endpoint: &str,
        headers: Option<Vec<(String, String)>>,
    ) -> Response {
        let workers = self.worker_registry.get_prefill_workers();
        let first_worker_url = workers.first().map(|w| w.url().to_string());

        if let Some(worker_url) = first_worker_url {
            self.proxy_to_worker(worker_url, endpoint, headers).await
        } else {
            error::service_unavailable("no_prefill_servers", "No prefill servers available")
        }
    }

    async fn proxy_to_worker(
        &self,
        worker_url: String,
        endpoint: &str,
        headers: Option<Vec<(String, String)>>,
    ) -> Response {
        let url = format!("{}/{}", worker_url, endpoint);
        let mut request_builder = self.client.get(&url);

        if let Some(headers) = headers {
            for (name, value) in headers {
                request_builder = request_builder.header(name, value);
            }
        }

        match request_builder.send().await {
            Ok(res) if res.status().is_success() => {
                let response_headers = header_utils::preserve_response_headers(res.headers());

                match res.bytes().await {
                    Ok(body) => {
                        let mut response = Response::new(Body::from(body));
                        *response.status_mut() = StatusCode::OK;
                        *response.headers_mut() = response_headers;
                        response
                    }
                    Err(e) => {
                        error!("Failed to read response body: {}", e);
                        error::internal_error(
                            "read_response_body_failed",
                            format!("Failed to read response body: {}", e),
                        )
                    }
                }
            }
            Ok(res) => {
                let status = res.status();
                error::create_error(
                    status,
                    "server_error",
                    format!("Server returned status: {}", res.status()),
                )
            }
            Err(e) => {
                error!("Failed to proxy request server: {}", e);
                error::internal_error(
                    "proxy_request_failed",
                    format!("Failed to proxy request: {}", e),
                )
            }
        }
    }

    pub async fn new(ctx: &Arc<crate::app_context::AppContext>) -> Result<Self, String> {
        let backend = ctx.router_config.backend;
        let worker_registry = Arc::clone(&ctx.worker_registry);
        let policy_registry = Arc::clone(&ctx.policy_registry);
        let client = ctx.client.clone();

        let adapter: Arc<dyn BackendAdapter> = match backend {
            BackendType::Sglang => Arc::new(SglangAdapter),
            BackendType::Vllm => match ctx.router_config.vllm_kv_connector {
                VllmKvConnector::Mooncake => Arc::new(VllmAdapter::new(Arc::new(
                    Self::fetch_vllm_prefill_info(&worker_registry, &client).await?,
                ))),
                VllmKvConnector::MoriioRead => Arc::new(VllmMoriioAdapter),
                VllmKvConnector::MoriioWrite => Arc::new(VllmMoriioWriteAdapter::new(
                    ctx.router_config.vllm_moriio_peers.clone(),
                )),
            },
            BackendType::Atom => {
                let mut info = Self::fetch_atom_prefill_info(&worker_registry, &client).await?;
                info.decode_receive =
                    Self::fetch_atom_decode_receive(&worker_registry, &client).await;
                Arc::new(AtomAdapter::new(Arc::new(info)))
            }
        };

        let policies = Arc::new(PolicyRegistryAdapter::new(policy_registry.clone()));
        let planner: Arc<dyn PdPlanner> = Arc::new(
            DefaultPlanner::new(
                Arc::new(WorkerRegistryAdapter::new(worker_registry.clone())),
                policies.clone(),
            )
            .with_prefill_on_decode_rank(ctx.router_config.prefill_on_decode_rank()),
        );

        Ok(PDRouter {
            worker_registry,
            policy_registry,
            client,
            retry_config: ctx.router_config.effective_retry_config(),
            backend,
            atom_pd_rank_mapping_policy: ctx.router_config.atom_pd_rank_mapping_policy,
            planner,
            policies,
            adapter,
            atom_pd_concurrent: ctx.router_config.atom_pd_concurrent_dispatch(),
            encode_timeout: ctx.router_config.mode.encode_timeout(),
            store_owners: std::env::var("ATOM_MESH_PD_STORE_OWNERS")
                .is_ok_and(|v| v == "1")
                .then(|| ctx.kv_storage.clone())
                .flatten(),
        })
    }

    pub(crate) fn reserve_pair(
        &self,
        plan: PlacementPlan,
        headers: Option<&HeaderMap>,
    ) -> Result<Arc<ReservedPair>, Response> {
        let PlacementPlan::Pair {
            prefill,
            decode,
            prefill_policy,
            decode_policy,
            prefill_tokens,
        } = plan
        else {
            return Err(error::internal_error(
                "unexpected_single_plan",
                "PD execution requires a pair",
            ));
        };
        // Under idx2idx the planner selects decode first, and a prefill idx2idx keeps unless
        // none is available, when this keeps the selected one too. It moves a prefill only
        // if health or membership changed since planning.
        let prefill = if matches!(self.backend, BackendType::Atom) {
            self.apply_atom_pd_rank_mapping_policy(prefill, &decode)
        } else {
            prefill
        };
        for (worker, kind, policy) in [
            (&prefill, metrics_labels::WORKER_PREFILL, prefill_policy),
            (&decode, metrics_labels::WORKER_DECODE, decode_policy),
        ] {
            MeshMetrics::record_worker_selection(
                kind,
                metrics_labels::CONNECTION_HTTP,
                worker.model_id(),
                policy,
            );
        }
        Ok(Arc::new(ReservedPair {
            load: parking_lot::Mutex::new(Some([
                WorkerLoadGuard::new(prefill.clone(), headers).with_prefill_tokens(prefill_tokens),
                WorkerLoadGuard::new(decode.clone(), headers),
            ])),
            canceled: tokio::sync::watch::channel(false).0,
            prefill,
            decode,
        }))
    }

    /// Execute exactly this reserved pair. Selection and retries belong to the caller.
    #[cfg(feature = "ext-proc")]
    pub(crate) async fn execute_placement(
        &self,
        headers: &HeaderMap,
        body: Value,
        metadata: &InferenceMetadata,
        path: &str,
        placement: Arc<ReservedPair>,
    ) -> Response {
        let mut context = PDRequestContext::from_metadata(metadata, Some(headers));
        context.route = path;
        self.execute_reserved(Some(headers), body, context, placement)
            .await
    }

    fn apply_atom_pd_rank_mapping_policy(
        &self,
        prefill: Arc<dyn Worker>,
        decode: &Arc<dyn Worker>,
    ) -> Arc<dyn Worker> {
        atom::apply_atom_pd_rank_mapping_policy(
            self.atom_pd_rank_mapping_policy,
            &self.worker_registry,
            prefill,
            decode,
        )
    }

    async fn fetch_vllm_prefill_info(
        worker_registry: &WorkerRegistry,
        client: &Client,
    ) -> Result<VllmPrefillInfo, String> {
        let prefill_workers = worker_registry.get_prefill_workers();
        if prefill_workers.is_empty() {
            return Err(
                "vLLM PD mode requires at least one prefill worker, but none were registered"
                    .to_string(),
            );
        }

        let mut bootstrap_addrs = HashMap::new();
        let mut engine_ids = HashMap::new();

        for worker in &prefill_workers {
            let worker_url = worker.url().to_string();
            let parsed = url::Url::parse(&worker_url)
                .map_err(|e| format!("Invalid prefill URL {}: {}", worker_url, e))?;
            let host = parsed
                .host_str()
                .ok_or_else(|| format!("No host in prefill URL {}", worker_url))?
                .to_string();
            let port = worker.bootstrap_port().unwrap_or(8998);
            let bootstrap_addr = format!("http://{}:{}", host, port);

            info!("Querying vLLM prefill bootstrap: {}/query", bootstrap_addr);

            let resp = client
                .get(format!("{}/query", bootstrap_addr))
                .send()
                .await
                .map_err(|e| {
                    format!(
                        "Failed to query vLLM bootstrap at {}/query: {}",
                        bootstrap_addr, e
                    )
                })?;

            if !resp.status().is_success() {
                return Err(format!(
                    "vLLM bootstrap {}/query returned status {}",
                    bootstrap_addr,
                    resp.status()
                ));
            }

            let data: HashMap<String, Value> = resp.json().await.map_err(|e| {
                format!(
                    "Failed to parse vLLM bootstrap response from {}: {}",
                    bootstrap_addr, e
                )
            })?;

            let mut rank_map = HashMap::new();
            for (rank_str, entry) in &data {
                let rank: usize = rank_str.parse().map_err(|e| {
                    format!(
                        "Invalid dp_rank '{}' from {}: {}",
                        rank_str, bootstrap_addr, e
                    )
                })?;
                let eid = entry
                    .get("engine_id")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| {
                        format!(
                            "Missing engine_id for rank {} from {}",
                            rank, bootstrap_addr
                        )
                    })?
                    .to_string();
                rank_map.insert(rank, eid);
            }

            if rank_map.is_empty() {
                return Err(format!(
                    "vLLM bootstrap {}/query returned empty engine_id map",
                    bootstrap_addr
                ));
            }

            info!(
                "vLLM prefill {} bootstrap_addr={} engine_ids={:?}",
                worker_url, bootstrap_addr, rank_map
            );

            bootstrap_addrs.insert(worker_url.clone(), bootstrap_addr);
            engine_ids.insert(worker_url, rank_map);
        }

        Ok(VllmPrefillInfo {
            bootstrap_addrs,
            engine_ids,
        })
    }

    async fn fetch_atom_prefill_info(
        worker_registry: &WorkerRegistry,
        client: &Client,
    ) -> Result<AtomPrefillInfo, String> {
        let prefill_workers = worker_registry.get_prefill_workers();
        if prefill_workers.is_empty() {
            return Err("ATOM PD mode requires at least one prefill worker".to_string());
        }

        let mut tp_sizes = HashMap::new();
        let mut chunked_transfer = HashMap::new();
        let mut early_handoff = HashSet::new();
        let mut queried_base_urls = HashSet::new();
        for worker in &prefill_workers {
            let worker_url = worker.url().to_string();
            let base_url = worker.base_url().trim_end_matches('/').to_string();
            if !queried_base_urls.insert(base_url.clone()) {
                if let Some(tp) = tp_sizes.get(&base_url).copied() {
                    tp_sizes.insert(worker_url.clone(), tp);
                }
                if early_handoff.contains(&base_url) {
                    early_handoff.insert(worker_url.clone());
                }
                if let Some(meta) = chunked_transfer.get(&base_url).cloned() {
                    chunked_transfer.insert(worker_url, meta);
                }
                continue;
            }
            let info_url = format!("{}/kv_transfer_info", base_url);

            info!("Querying ATOM prefill kv_transfer_info: {}", info_url);
            let resp = client
                .get(&info_url)
                .send()
                .await
                .map_err(|e| format!("GET {} failed: {}", info_url, e))?;
            if !resp.status().is_success() {
                return Err(format!("{} returned {}", info_url, resp.status()));
            }
            let data: Value = resp
                .json()
                .await
                .map_err(|e| format!("Parse {} response: {}", info_url, e))?;

            let (tp, chunked) = atom::parse_atom_prefill_info(&data, &info_url, &base_url)?;
            let offers_early = offers_early_handoff(&data);
            if let Some(meta) = chunked {
                chunked_transfer.insert(base_url.clone(), meta.clone());
                chunked_transfer.insert(worker_url.clone(), meta);
            }
            if offers_early {
                early_handoff.insert(base_url.clone());
                early_handoff.insert(worker_url.clone());
            }
            tp_sizes.insert(base_url, tp);
            tp_sizes.insert(worker_url, tp);
        }
        Ok(AtomPrefillInfo {
            tp_sizes,
            chunked_transfer,
            early_handoff,
            ..Default::default()
        })
    }

    /// Query each ATOM decode's `chunked_receive`. Never fatal: a decode
    /// that cannot be queried, or does not answer one, keeps the legacy relay.
    async fn fetch_atom_decode_receive(
        worker_registry: &WorkerRegistry,
        client: &Client,
    ) -> HashMap<String, AtomChunkedReceive> {
        let mut receive = HashMap::new();
        let mut queried = HashMap::<String, Option<AtomChunkedReceive>>::new();
        for worker in worker_registry.get_decode_workers() {
            let worker_url = worker.url().to_string();
            let base_url = worker.base_url().trim_end_matches('/').to_string();
            let found = match queried.get(&base_url) {
                Some(found) => found.clone(),
                None => {
                    let found = Self::query_atom_decode_receive(client, &base_url).await;
                    queried.insert(base_url.clone(), found.clone());
                    found
                }
            };
            if let Some(found) = found {
                receive.insert(base_url, found.clone());
                receive.insert(worker_url, found);
            }
        }
        receive
    }

    async fn query_atom_decode_receive(
        client: &Client,
        base_url: &str,
    ) -> Option<AtomChunkedReceive> {
        let info_url = format!("{}/kv_transfer_info", base_url);
        let data: Value = match client
            .get(&info_url)
            .timeout(Duration::from_secs(10))
            .send()
            .await
            .and_then(|resp| resp.error_for_status())
        {
            Ok(resp) => match resp.json().await {
                Ok(data) => data,
                Err(e) => {
                    warn!("ATOM decode {info_url}: unparsable response ({e}); early handoff off for it");
                    return None;
                }
            },
            Err(e) => {
                warn!("ATOM decode {info_url} failed ({e}); early handoff off for it");
                return None;
            }
        };
        let found = AtomChunkedReceive::from_kv_transfer_info(&data);
        match &found {
            Some(r) => info!(
                "ATOM decode {} chunked_receive accepts={} tp_size={} reason={}",
                base_url,
                r.accepts,
                r.tp_size,
                data["chunked_receive"]["reason"]
            ),
            None => warn!(
                "ATOM decode {} has no usable v1 chunked_receive (kv_role={}); early handoff off for it",
                base_url, data["kv_role"]
            ),
        }
        found
    }

    fn handle_serialization_error(error: impl std::fmt::Display) -> Response {
        error!("Failed to serialize request error={}", error);
        error::internal_error("serialization_failed", "Failed to serialize request")
    }

    /// The response to an adapter's refusal to prepare a pair or its bodies:
    /// a request the backend cannot serve is the client's error (400), a pair
    /// the deployment cannot serve is the router's (500).
    fn adapter_error_response(error: AdapterError) -> Response {
        match error {
            AdapterError::UnsupportedRequest(reason) => {
                error::bad_request("unsupported_request", reason)
            }
            AdapterError::UnsupportedTopology(reason) => {
                error!("P/D pair not servable by this deployment: {}", reason);
                error::internal_error("unsupported_topology", reason)
            }
            other => Self::handle_serialization_error(other),
        }
    }

    /// `headers` with `x-request-id` set to the pair's correlation ID, for an
    /// adapter that owns the ID its workers see; `None` if it gave no usable ID.
    fn worker_request_headers(
        &self,
        headers: Option<&HeaderMap>,
        ctx: &PairCtx,
    ) -> Option<HeaderMap> {
        let id = HeaderValue::from_str(&self.adapter.correlation_id(ctx)?).ok()?;
        let mut owned = headers.cloned().unwrap_or_default();
        owned.insert("x-request-id", id);
        Some(owned)
    }

    async fn dispatch_pd(
        &self,
        headers: Option<&HeaderMap>,
        mut request: Value,
        context: PDRequestContext<'_>,
        planner: &dyn PdPlanner,
    ) -> Response {
        let endpoint = route_to_endpoint(context.route);
        let observation = crate::observability::request::RequestMetrics::new(
            metrics_labels::ROUTER_HTTP,
            metrics_labels::BACKEND_PD,
            context.model_id.unwrap_or(UNKNOWN_MODEL_ID),
            context.route,
            context.is_stream,
        );
        self.attach_encode_output(headers, &mut request, &context, planner)
            .await;
        let attempts = RetryExecutor::execute_response_with_retry(
            &self.retry_config,
            |_attempt| {
                let request = request.clone();
                let context = context.clone();
                async move {
                    let placement = match self.plan_pd_pair(&context, planner).await {
                        Ok(pair) => pair,
                        Err(response) => return response,
                    };
                    self.execute_reserved(headers, request, context, placement)
                        .await
                }
            },
            |response, _| super::http_router::should_retry_inference(context.route, response),
            |delay, attempt| {
                MeshMetrics::record_worker_retry(metrics_labels::WORKER_PREFILL, endpoint);
                MeshMetrics::record_worker_retry(metrics_labels::WORKER_DECODE, endpoint);
                MeshMetrics::record_worker_retry_backoff(attempt, delay);
            },
            || {
                MeshMetrics::record_worker_retries_exhausted(
                    metrics_labels::WORKER_PREFILL,
                    endpoint,
                );
                MeshMetrics::record_worker_retries_exhausted(
                    metrics_labels::WORKER_DECODE,
                    endpoint,
                );
            },
        );
        let (response, estimate) = crate::observability::route_trace::estimated(attempts).await;
        // Decode returns the response, but its cached tokens are the ones prefill reused.
        observation
            .reconcile(metrics_labels::WORKER_PREFILL, estimate)
            .wrap_response(response)
    }

    /// Runs E for a request the backend sends to an encode worker (an ATOM
    /// chat with media) and hands E's output to the body P receives. With no
    /// available encode worker, or when E fails or times out, P gets the body
    /// as it came and encodes the media itself.
    async fn attach_encode_output(
        &self,
        headers: Option<&HeaderMap>,
        body: &mut Value,
        context: &PDRequestContext<'_>,
        planner: &dyn PdPlanner,
    ) {
        let Some(encode_body) =
            self.adapter
                .encode_request(body, context.route, context.media_count)
        else {
            return;
        };
        let descriptor = RequestDescriptor {
            model_id: context.model_id,
            protocol: Some(Protocol::Http),
            text: context.request_text,
            tokens: context.tokens,
            headers: context.headers.as_deref(),
            stream: false,
            media_count: context.media_count,
        };
        let encode = match planner.plan_encode(&descriptor).await {
            Ok(Some(plan)) => plan,
            // No encode worker in this deployment: P encodes, as in plain PD.
            Ok(None) => return,
            Err(error) => {
                debug!(%error, "no encode worker selected; prefill encodes the media");
                MeshMetrics::record_encode_fallback(metrics_labels::ENCODE_FALLBACK_NO_WORKER);
                return;
            }
        };
        MeshMetrics::record_worker_selection(
            metrics_labels::WORKER_ENCODE,
            metrics_labels::CONNECTION_HTTP,
            encode.worker.model_id(),
            encode.policy_name,
        );
        let encode = encode.worker;
        let attached = self
            .run_encode(headers, encode.clone(), encode_body, context.route)
            .await
            .and_then(|params| {
                self.adapter
                    .inject_encode_output(body, params)
                    .map_err(|error| (metrics_labels::ENCODE_FALLBACK_ERROR, error.to_string()))
            });
        if let Err((reason, error)) = attached {
            warn!(
                encode_url = encode.url(),
                reason,
                %error,
                "encode failed; prefill encodes the media"
            );
            MeshMetrics::record_encode_fallback(reason);
        }
    }

    /// Sends `encode_body` to `encode` and returns its `ec_transfer_params`,
    /// or why it has none as a fallback reason and an error.
    async fn run_encode(
        &self,
        headers: Option<&HeaderMap>,
        encode: Arc<dyn Worker>,
        encode_body: Value,
        route: &str,
    ) -> Result<Value, (&'static str, String)> {
        let _load = WorkerLoadGuard::new(encode.clone(), headers);
        let post = self
            .build_worker_post_with_headers(
                &self.client,
                encode.as_ref(),
                route,
                encode_body,
                headers,
                false,
            )
            .await
            .map_err(|response| {
                (
                    metrics_labels::ENCODE_FALLBACK_ERROR,
                    format!("request not built: status {}", response.status()),
                )
            })?;
        let failed = |error: reqwest::Error| {
            let reason = if error.is_timeout() {
                metrics_labels::ENCODE_FALLBACK_TIMEOUT
            } else {
                metrics_labels::ENCODE_FALLBACK_ERROR
            };
            (reason, error.to_string())
        };
        let response = self
            .send_worker(post.timeout(self.encode_timeout), encode, headers)
            .await
            .map_err(failed)?;
        let status = response.status();
        if !status.is_success() {
            let text = response.text().await.unwrap_or_default();
            return Err((
                metrics_labels::ENCODE_FALLBACK_ERROR,
                format!("status {status}: {text}"),
            ));
        }
        let mut answer = response.json::<Value>().await.map_err(failed)?;
        answer
            .get_mut(EC_TRANSFER_PARAMS)
            .filter(|params| params.is_object())
            .map(Value::take)
            .ok_or((
                metrics_labels::ENCODE_FALLBACK_NO_PARAMS,
                format!("response has no {EC_TRANSFER_PARAMS} object"),
            ))
    }

    async fn plan_pd_pair(
        &self,
        context: &PDRequestContext<'_>,
        planner: &dyn PdPlanner,
    ) -> Result<Arc<ReservedPair>, Response> {
        let descriptor = RequestDescriptor {
            model_id: context.model_id,
            protocol: Some(Protocol::Http),
            text: context.request_text.as_deref(),
            tokens: context.tokens,
            headers: context.headers.as_deref(),
            stream: context.is_stream,
            media_count: context.media_count,
        };
        let plan = planner
            .plan(&descriptor)
            .await
            .map_err(|error| placement_err_to_response(error, context.model_id))?;
        self.reserve_pair(plan, context.headers.as_deref())
    }

    async fn execute_reserved(
        &self,
        headers: Option<&HeaderMap>,
        mut body: Value,
        context: PDRequestContext<'_>,
        placement: Arc<ReservedPair>,
    ) -> Response {
        let prefill = placement.prefill.clone();
        let decode = placement.decode.clone();
        let pair = self.adapter.prepare_pair_with_media(
            prefill.as_ref(),
            decode.as_ref(),
            context.media_count,
        );
        let ctx = match pair {
            Ok(ctx) => ctx,
            Err(error) => return Self::adapter_error_response(error),
        };
        let profile = self.adapter.profile();
        let owned_headers = if profile.owns_worker_request_id {
            let Some(owned) = self.worker_request_headers(headers, &ctx) else {
                error!("P/D adapter owns the worker request ID but gave no usable one");
                return error::internal_error(
                    "worker_request_id_missing",
                    "Internal: the P/D adapter gave no worker request ID",
                );
            };
            Some(owned)
        } else {
            None
        };
        let headers = owned_headers.as_ref().or(headers);
        let started = Instant::now();
        let response = match profile.flow {
            PdFlow::Dual => {
                let injected = match context.batch_size {
                    Some(n) => self.adapter.inject_batch_prefill_fields(&mut body, &ctx, n),
                    None => self.adapter.inject_prefill_fields(&mut body, &ctx),
                };
                if let Err(error) = injected {
                    return Self::adapter_error_response(error);
                }
                self.execute_dual_dispatch_internal(
                    headers,
                    body,
                    context,
                    placement.clone(),
                    started,
                )
                .await
            }
            flow @ (PdFlow::Push | PdFlow::PullAfterPrefill) => {
                let mut decode_body = body.clone();
                if let Err(error) = self.adapter.inject_prefill_fields(&mut body, &ctx) {
                    return Self::adapter_error_response(error);
                }
                if let Err(error) = self.adapter.inject_decode_fields(&mut decode_body, &ctx) {
                    return Self::adapter_error_response(error);
                }
                let correlation = self.adapter.correlation_id(&ctx);
                if flow == PdFlow::Push {
                    self.dispatch_vllm_push_internal(
                        headers,
                        body,
                        decode_body,
                        context,
                        placement.clone(),
                        started,
                        correlation,
                    )
                    .await
                } else {
                    self.dispatch_relay_internal(
                        headers,
                        body,
                        decode_body,
                        context,
                        placement.clone(),
                        ctx,
                        started,
                        correlation,
                    )
                    .await
                }
            }
        };
        crate::core::AttachedBody::wrap_response(response, placement)
    }

    /// vLLM dispatch for connectors that push KV (Mooncake, MoRI-IO WRITE): fire P
    /// as a background task, stream D's response back to the client.
    #[allow(clippy::too_many_arguments)]
    async fn dispatch_vllm_push_internal(
        &self,
        headers: Option<&HeaderMap>,
        prefill_request_json: Value,
        decode_request_json: Value,
        context: PDRequestContext<'_>,
        placement: Arc<ReservedPair>,
        _start_time: Instant,
        correlation_id: Option<String>,
    ) -> Response {
        // Take the existing reservations before preparing or sending requests.
        // Streaming requests also count while waiting for response headers.
        let prefill = placement.prefill.clone();
        let decode = placement.decode.clone();
        let [prefill_guard, decode_guard] = match placement.take_load() {
            Ok(guards) => guards,
            Err(response) => return response,
        };

        events::RequestPDSentEvent {
            prefill_url: prefill.url(),
            decode_url: decode.url(),
        }
        .emit();

        // Mooncake coordinates KV transfer out of band. Keep prefill owned until
        // decode succeeds, then allow its drain to complete independently.
        let prefill_post = match self
            .build_worker_post_with_headers(
                &self.client,
                prefill.as_ref(),
                context.route,
                prefill_request_json,
                headers,
                false,
            )
            .await
        {
            Ok(req) => req,
            Err(resp) => return resp,
        };
        let prefill_url_for_log = prefill.url().to_string();
        let prefill_worker = prefill.clone();
        let prefill_router = self.clone();
        let prefill_headers = headers.cloned();
        let correlation_for_log = correlation_id.unwrap_or_else(|| "unknown".to_string());
        // A failed prefill (its status and P's body, or a transport error) ends
        // D: D would otherwise wait for KV that never comes.
        let work = async move {
            let _prefill_guard = prefill_guard;
            let res = prefill_router
                .send_worker(prefill_post, prefill_worker, prefill_headers.as_ref())
                .await
                .map_err(|e| {
                    error!(
                        "vLLM prefill {} request_id={} failed: {}",
                        prefill_url_for_log, correlation_for_log, e
                    );
                    PrefillError::transport(e)
                })?;
            let status = res.status();
            if !status.is_success() {
                let failure = PrefillError::from_response(res).await;
                warn!(
                    "vLLM prefill {} request_id={} returned status={}: {}",
                    prefill_url_for_log, correlation_for_log, status, failure.message
                );
                return Err(failure);
            }
            debug!(
                "vLLM prefill {} request_id={} status={}",
                prefill_url_for_log, correlation_for_log, status
            );
            // Drain body so the connection can be reused. A 200 means P finished
            // (`max_tokens=1`) and its KV waits for D's pull, so a body-read
            // error here does not fail the request.
            if let Err(error) = res.drain().await {
                warn!(%error, "failed to drain prefill response");
            }
            Ok(())
        };
        let mut prefill_task = PrefillTask::spawn(work, placement.canceled.subscribe());

        // D request: client sees the streamed (or buffered) response from D.
        let decode_post = match self
            .build_worker_post_with_headers(
                &self.client,
                decode.as_ref(),
                context.route,
                decode_request_json,
                headers,
                false,
            )
            .await
        {
            Ok(req) => req,
            Err(resp) => return resp,
        };
        let decode_result = match prefill_task
            .race(self.send_worker(decode_post, decode.clone(), headers))
            .await
        {
            Ok(result) => result,
            Err(failure) => return failure.into_response(),
        };
        events::RequestReceivedEvent {}.emit();

        let res = match decode_result {
            Ok(r) => r,
            Err(e) => {
                error!(
                    decode_url = %decode.url(),
                    error = %e,
                    error_debug = ?e,
                    "vLLM decode request failed"
                );

                return error::bad_gateway(
                    "decode_server_error",
                    format!("Decode server error: {}", e),
                );
            }
        };

        let status = res.status();
        if !status.is_success() {
            error!(
                "vLLM decode {} returned error status={}",
                decode.url(),
                status
            );
            return self
                .handle_decode_error_response(res, &context, decode_guard, decode)
                .await;
        }

        let response_headers = header_utils::preserve_response_headers(res.headers());
        if context.is_stream {
            // P keeps draining on its own; its failure still ends D's stream.
            // Execution leases can cancel P through the reservation's signal.
            let stream = abort_stream_on(res.bytes_stream(), prefill_task.detach());
            self.create_streaming_response(
                stream,
                status,
                None,
                false,
                None,
                Some(response_headers),
                decode_guard,
            )
        } else {
            match prefill_task.race(res.bytes()).await {
                Err(failure) => failure.into_response(),
                Ok(Ok(decode_body)) => {
                    prefill_task.finish().await;
                    let mut response = Response::new(Body::from(decode_body));
                    *response.status_mut() = status;
                    *response.headers_mut() = response_headers;
                    response
                }
                Ok(Err(e)) => {
                    error!("Failed to read vLLM decode response: {}", e);
                    error::internal_error("read_response_failed", "Failed to read response")
                }
            }
        }
    }

    /// The serial relay of a [`PdFlow::PullAfterPrefill`] adapter (ATOM, vLLM
    /// MoRI-IO READ): P answers first, then D gets the request with the
    /// `kv_transfer_params` taken from P's answer.
    #[allow(clippy::too_many_arguments)]
    async fn dispatch_relay_internal(
        &self,
        headers: Option<&HeaderMap>,
        prefill_request_json: Value,
        mut decode_request_json: Value,
        context: PDRequestContext<'_>,
        placement: Arc<ReservedPair>,
        ctx: PairCtx,
        _start_time: Instant,
        correlation_id: Option<String>,
    ) -> Response {
        if decode_request_json["kv_transfer_params"]["chunked_transfer"] == true {
            return self
                .dispatch_atom_chunked_internal(
                    headers,
                    prefill_request_json,
                    decode_request_json,
                    context,
                    placement,
                )
                .await;
        }
        if self.atom_pd_concurrent
            && context.route == "/v1/chat/completions"
            && decode_request_json.is_object()
        {
            return self
                .dispatch_atom_late_kv_internal(
                    headers,
                    prefill_request_json,
                    decode_request_json,
                    context,
                    placement,
                    ctx,
                    correlation_id,
                )
                .await;
        }
        // Take the reserved pair before the first await, including streaming requests.
        // D remains reserved while P runs because this request already selected D.
        let prefill = placement.prefill.clone();
        let decode = placement.decode.clone();
        let [prefill_guard, decode_guard] = match placement.take_load() {
            Ok(guards) => guards,
            Err(response) => return response,
        };

        events::RequestPDSentEvent {
            prefill_url: prefill.url(),
            decode_url: decode.url(),
        }
        .emit();

        // kept to resend the prefill leg if a parallel switch stops this P
        let prefill_retry_json = prefill_request_json.clone();
        let prefill_post = match self
            .build_worker_post_with_headers(
                &self.client,
                prefill.as_ref(),
                context.route,
                prefill_request_json,
                headers,
                false,
            )
            .await
        {
            Ok(req) => req,
            Err(resp) => return resp,
        };
        let correlation_for_log = correlation_id
            .clone()
            .unwrap_or_else(|| "unknown".to_string());

        let (kv_params, prefill_end) = match self
            .relay_prefill_kv(
                prefill_post,
                &placement,
                prefill_guard,
                headers,
                &ctx,
                &correlation_for_log,
            )
            .await
        {
            Ok(answer) => answer,
            Err(response) if response.extensions().get::<PrefillSwitched>().is_some() => match self
                .redirect_switched_prefill(
                    &prefill_retry_json,
                    &prefill,
                    &decode,
                    context.route,
                    headers,
                    &correlation_for_log,
                )
                .await
            {
                Ok((kv, end, _ctx)) => (kv, end),
                Err(response) => return response,
            },
            Err(response) => return response,
        };

        let decode_obj = match decode_request_json.as_object_mut() {
            Some(o) => o,
            None => {
                return error::internal_error(
                    "decode_body_not_object",
                    "Decode request body must be a JSON object",
                );
            }
        };
        decode_obj.insert("kv_transfer_params".to_string(), kv_params);
        // P holds this request's KV for whichever decode pulls it: kept to
        // resend the decode leg if a parallel switch is draining this D.
        let decode_retry_json = decode_request_json.clone();

        let decode_post = match self
            .build_worker_post_with_headers(
                &self.client,
                decode.as_ref(),
                context.route,
                decode_request_json,
                headers,
                false,
            )
            .await
        {
            Ok(req) => req,
            Err(resp) => return resp,
        };
        let decode_send = self.send_worker(decode_post, decode.clone(), headers);
        let decode_result = match prefill_end {
            None => decode_send.await,
            // A P still prefilling ends with D's request if D did not answer
            // with success (the unused end is dropped here).
            Some(end) => match Self::send_decode_during_early_prefill(
                decode_send,
                end,
                prefill.url(),
                &correlation_for_log,
            )
            .await
            {
                Ok((result, _)) => result,
                Err(response) => return response,
            },
        };
        events::RequestReceivedEvent {}.emit();

        let res = match decode_result {
            Ok(r) => r,
            Err(e) => {
                error!(
                    decode_url = %decode.url(),
                    error = %e,
                    "PD decode request failed"
                );

                return error::bad_gateway(
                    "decode_server_error",
                    format!("Decode server error: {}", e),
                );
            }
        };
        let (res, decode, decode_guard) = match self
            .redirect_switched_decode(
                res,
                decode,
                decode_guard,
                &decode_retry_json,
                context.route,
                headers,
            )
            .await
        {
            Ok(leg) => leg,
            Err(response) => return response,
        };

        if context.is_stream && res.status().is_success() && context.route == "/v1/chat/completions"
        {
            // a parallel switch may evacuate this decode mid-stream: the
            // stream then goes on on another decode (`Evacuation`)
            let evacuation = Evacuation {
                client: self.client.clone(),
                registry: self.worker_registry.clone(),
                route: context.route.to_string(),
                body: decode_retry_json,
                headers: headers.cloned().unwrap_or_default(),
                tried: vec![decode.url().to_string()],
                made: vec![],
                text_tokens: None,
                handoff: None,
                pull: false,
            };
            let response_headers = header_utils::preserve_response_headers(res.headers());
            let status = res.status();
            return self.create_streaming_response(
                evacuation.carry(res.bytes_stream()),
                status,
                None,
                false,
                None,
                Some(response_headers),
                decode_guard,
            );
        }
        self.finish_decode_response(res, context, decode, decode_guard)
            .await
    }

    /// `response`, marked as a prefill leg a parallel switch stopped.
    fn prefill_switched(mut response: Response) -> Response {
        response.extensions_mut().insert(PrefillSwitched);
        response
    }

    /// The prefill leg of a request whose P a parallel switch stopped (before
    /// or during its prefill) goes to the healthy P with the least load; the
    /// computed chunks the stopped P saved are Store hits there.
    async fn redirect_switched_prefill(
        &self,
        body: &Value,
        stopped: &Arc<dyn Worker>,
        decode: &Arc<dyn Worker>,
        route: &str,
        headers: Option<&HeaderMap>,
        request_id: &str,
    ) -> Result<(Value, Option<PrefillEnd>, PairCtx), Response> {
        let mut tried = vec![stopped.url().to_string()];
        loop {
            let next = self
                .worker_registry
                .get_prefill_workers()
                .into_iter()
                .filter(|w| w.is_healthy() && !tried.iter().any(|u| u == w.url()))
                .min_by_key(|w| w.load());
            let Some(next) = next else {
                return Err(error::create_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "prefill_error",
                    "every prefill is switched away",
                ));
            };
            warn!(
                from = %stopped.url(),
                to = %next.url(),
                request_id,
                "ATOM prefill stopped by a parallel switch; sending the prefill leg on"
            );
            tried.push(next.url().to_string());
            let ctx = self
                .adapter
                .prepare_pair(next.as_ref(), decode.as_ref())
                .map_err(Self::adapter_error_response)?;
            let guard = WorkerLoadGuard::new(next.clone(), headers);
            let post = self
                .build_worker_post_with_headers(
                    &self.client,
                    next.as_ref(),
                    route,
                    body.clone(),
                    headers,
                    false,
                )
                .await?;
            let pair = ReservedPair {
                prefill: next.clone(),
                decode: decode.clone(),
                load: parking_lot::Mutex::new(None),
                canceled: tokio::sync::watch::channel(false).0,
            };
            match self
                .relay_prefill_kv(post, &pair, guard, headers, &ctx, request_id)
                .await
            {
                Ok((kv, end)) => return Ok((kv, end, ctx)),
                Err(r) if r.extensions().get::<PrefillSwitched>().is_some() => continue,
                Err(r) => return Err(r),
            }
        }
    }

    /// A decode that a parallel switch is draining refuses the decode leg with
    /// 503 "parallel switch: stopped", although the router picked it before the
    /// drain and P has prefilled for it. P keeps the KV for any decode to pull,
    /// so the leg goes to another healthy decode instead; failing the request
    /// would leave P's send waiting for a pull that never comes. Every other
    /// answer is returned as it is.
    async fn redirect_switched_decode(
        &self,
        res: WorkerResponse,
        decode: Arc<dyn Worker>,
        decode_guard: WorkerLoadGuard,
        body: &Value,
        route: &str,
        headers: Option<&HeaderMap>,
    ) -> Result<(WorkerResponse, Arc<dyn Worker>, WorkerLoadGuard), Response> {
        if res.status() != StatusCode::SERVICE_UNAVAILABLE {
            return Ok((res, decode, decode_guard));
        }
        let status = res.status();
        let text = res.text().await.unwrap_or_default();
        if !text.contains(crate::core::parallel_switch::STOPPED) {
            return Err(Self::decode_error_holding(status, text, decode_guard).await);
        }
        drop(decode_guard);
        // An evacuated decode had pulled P's KV, which P may have freed since:
        // the next one loads the prompt from the Store instead (`atom_resume`).
        let resumed;
        // (only a chat decode leg understands `atom_resume`)
        let body = if text.contains(EVACUATED) && route == "/v1/chat/completions" {
            let mut b = body.clone();
            b["atom_resume"] = json!({"output_token_ids": []});
            resumed = b;
            &resumed
        } else {
            body
        };
        let mut tried = vec![decode.url().to_string()];
        loop {
            let next = self
                .worker_registry
                .get_decode_workers()
                .into_iter()
                .filter(|w| w.is_healthy() && !tried.iter().any(|u| u == w.url()))
                .min_by_key(|w| w.load());
            let Some(next) = next else {
                return Err(error::create_error(
                    status,
                    "decode_error",
                    "every decode is switched away",
                ));
            };
            warn!(
                from = %decode.url(),
                to = %next.url(),
                "ATOM decode drained by a parallel switch; sending the decode leg on"
            );
            tried.push(next.url().to_string());
            let guard = WorkerLoadGuard::new(next.clone(), headers);
            let post = self
                .build_worker_post_with_headers(
                    &self.client,
                    next.as_ref(),
                    route,
                    body.clone(),
                    headers,
                    false,
                )
                .await?;
            let res = self
                .send_worker(post, next.clone(), headers)
                .await
                .map_err(|e| error::bad_gateway("decode_server_error", e.to_string()))?;
            if res.status() == StatusCode::SERVICE_UNAVAILABLE {
                let text = res.text().await.unwrap_or_default();
                if text.contains(crate::core::parallel_switch::STOPPED) {
                    continue;
                }
                return Err(Self::decode_error_holding(status, text, guard).await);
            }
            return Ok((res, next, guard));
        }
    }

    /// A decode's error answer whose body keeps the decode's load until it is
    /// read, as a passed-through error response does.
    async fn decode_error_holding(
        status: StatusCode,
        text: String,
        guard: WorkerLoadGuard,
    ) -> Response {
        let (parts, body) = error::create_error(status, "decode_error", text).into_parts();
        let bytes = axum::body::to_bytes(body, usize::MAX)
            .await
            .unwrap_or_default();
        let body = futures_util::stream::once(async move {
            let _guard = guard;
            Ok::<_, std::convert::Infallible>(bytes)
        });
        Response::from_parts(parts, axum::body::Body::from_stream(body))
    }

    /// P's leg of a relay, from the send to D's `kv_transfer_params`: P's
    /// status and body are checked, P's load is released once it has
    /// answered, and the adapter turns P's answer into D's params
    /// (`decode_kv_from_prefill`: ATOM enriches them, vLLM MoRI-IO READ
    /// checks them). Every failure is logged with `request_id`. Shared by the
    /// serial relay and ATOM's concurrent (late-kv) dispatch.
    ///
    /// An NDJSON early handoff (P answered before its prefill finished)
    /// also returns its `PrefillEnd`: P's load stays reserved
    /// until P reports the prefill's end on line 2.
    async fn relay_prefill_kv(
        &self,
        prefill_post: reqwest::RequestBuilder,
        placement: &ReservedPair,
        prefill_guard: WorkerLoadGuard,
        headers: Option<&HeaderMap>,
        ctx: &PairCtx,
        request_id: &str,
    ) -> Result<(Value, Option<PrefillEnd>), Response> {
        let prefill = &placement.prefill;
        let prefill_resp = self
            .send_prefill(prefill_post, placement, headers)
            .await
            .map_err(|e| {
                error!(
                    "PD prefill {} request_id={} failed: {}",
                    prefill.url(),
                    request_id,
                    e
                );
                PrefillError::transport(e).into_response()
            })?;

        let prefill_status = prefill_resp.status();
        if !prefill_status.is_success() {
            let failure = PrefillError::from_response(prefill_resp).await;
            // refused while switched away, or stopped mid-prefill by a
            // retiring P (whose computed chunks are then Store hits)
            if prefill_status == StatusCode::SERVICE_UNAVAILABLE
                && failure
                    .message
                    .contains(crate::core::parallel_switch::STOPPED)
            {
                return Err(Self::prefill_switched(failure.into_response()));
            }
            error!(
                "PD prefill {} request_id={} status={}: {}",
                prefill.url(),
                request_id,
                prefill_status,
                failure.message
            );
            return Err(failure.into_response());
        }

        let (prefill_body, prefill_end) = if Self::is_ndjson_early_handoff(prefill_resp.headers()) {
            let mut lines = prefill_resp.into_lines();
            let parsed = match lines.next_json_line().await {
                Ok(Some(line)) => serde_json::from_slice::<Value>(&line).map_err(|e| e.to_string()),
                Ok(None) => Err("prefill ended before its handoff".to_string()),
                Err(e) => Err(e.to_string()),
            };
            match parsed {
                Ok(body) => {
                    let end = PrefillEnd {
                        done: Box::pin(lines.prefill_done()),
                        guard: prefill_guard,
                    };
                    (body, Some(end))
                }
                Err(e) => {
                    // A malformed line 1, or a body that ended or failed before
                    // the handoff, is P's failure (as on every `prefill_done`
                    // path), not a cancellation: dropping the 200 response
                    // unfinished would record nothing in P's circuit breaker.
                    lines.outcome.finish(false);
                    error!(
                        "ATOM prefill {} request_id={} early handoff parse failed: {}",
                        prefill.url(),
                        request_id,
                        e
                    );
                    return Err(error::bad_gateway(
                        "prefill_parse_error",
                        format!("Prefill response parse error: {}", e),
                    ));
                }
            }
        } else {
            let prefill_body: Value = prefill_resp.json().await.map_err(|e| {
                error!(
                    "PD prefill {} request_id={} response parse failed: {}",
                    prefill.url(),
                    request_id,
                    e
                );
                error::bad_gateway(
                    "prefill_parse_error",
                    format!("Prefill response parse error: {}", e),
                )
            })?;
            // P has completed its work; D's output stream must not keep P loaded.
            drop(prefill_guard);
            (prefill_body, None)
        };

        // ATOM's prefill answers without a handoff as `"kv_transfer_params": null`.
        let mut kv_params = match self.adapter.decode_kv_from_prefill(&prefill_body, ctx) {
            Ok(kv) => kv,
            Err(AdapterError::MissingPrefillKv) => {
                error!(
                    "PD prefill {} request_id={} response missing kv_transfer_params",
                    prefill.url(),
                    request_id
                );
                return Err(error::bad_gateway(
                    "prefill_missing_kv_transfer_params",
                    "Prefill response missing kv_transfer_params",
                ));
            }
            Err(AdapterError::InvalidPrefillKv(reason)) => {
                error!(
                    "PD prefill {} request_id={} returned unusable kv_transfer_params: {}",
                    prefill.url(),
                    request_id,
                    reason
                );
                return Err(error::bad_gateway("invalid_kv_transfer_params", reason));
            }
            Err(e) => {
                error!(
                    "PD decode kv from prefill {} request_id={} failed: {}",
                    prefill.url(),
                    request_id,
                    e
                );
                return Err(error::internal_error(
                    "enrich_decode_kv_failed",
                    format!("Failed to enrich decode kv: {}", e),
                ));
            }
        };
        self.attach_store_owners(&mut kv_params, prefill.url(), request_id)
            .await;
        Ok((kv_params, prefill_end))
    }

    /// `store_owners` for D (see the field): P's chunk owners of the prompt ids P
    /// returned. Nothing when off, without the ids, or when the store does not answer.
    async fn attach_store_owners(
        &self,
        kv_params: &mut Value,
        prefill_url: &str,
        request_id: &str,
    ) {
        let Some(storage) = self.store_owners.as_ref() else {
            return;
        };
        if kv_params.get("chunked_transfer").and_then(Value::as_bool) == Some(true) {
            return;
        }
        let Some(ids) = kv_params.get("prompt_token_ids").and_then(Value::as_array) else {
            return;
        };
        let tokens: Vec<u32> = ids
            .iter()
            .filter_map(|v| v.as_u64().and_then(|t| u32::try_from(t).ok()))
            .collect();
        if tokens.len() != ids.len() {
            return;
        }
        let started = Instant::now();
        let owners = storage
            .owners(prefill_url, &tokens, 8192, Duration::from_millis(500))
            .await;
        debug!(
            "ATOM PD request_id={} store owners {} in {:?}",
            request_id,
            if owners.is_some() {
                "found"
            } else {
                "unavailable"
            },
            started.elapsed()
        );
        if let (Some(owners), Some(obj)) = (owners, kv_params.as_object_mut()) {
            obj.insert("store_owners".to_string(), owners);
        }
    }

    /// Relay mode with D dispatched concurrently (`--atom-pd-concurrent`).
    ///
    /// D gets a streamed two-line body on `ATOM_LATE_KV_PATH`: line 1 is the
    /// prepared decode request, sent at once so D parses it while P works;
    /// line 2 is P's `kv_transfer_params`, sent once P has answered. P's leg
    /// is the serial relay's (`relay_prefill_kv`). A D that answers 404 (no
    /// late-kv route, or `ATOM_PD_LATE_KV=0`) gets the serial relay's body on
    /// the same dispatch.
    #[allow(clippy::too_many_arguments)]
    async fn dispatch_atom_late_kv_internal(
        &self,
        headers: Option<&HeaderMap>,
        mut prefill_request_json: Value,
        mut decode_request_json: Value,
        context: PDRequestContext<'_>,
        placement: Arc<ReservedPair>,
        ctx: PairCtx,
        correlation_id: Option<String>,
    ) -> Response {
        let prefill = placement.prefill.clone();
        let decode = placement.decode.clone();
        let [prefill_guard, decode_guard] = match placement.take_load() {
            Ok(guards) => guards,
            Err(response) => return response,
        };
        events::RequestPDSentEvent {
            prefill_url: prefill.url(),
            decode_url: decode.url(),
        }
        .emit();
        let request_id = correlation_id.unwrap_or_else(|| "unknown".to_string());

        // P's answer is the only source of D's KV metadata, as in the serial
        // relay (which overwrites the field); D rejects a request line that
        // carries one.
        if let Some(obj) = decode_request_json.as_object_mut() {
            obj.remove("kv_transfer_params");
        }
        // A text-only request whose body already has the prompt IDs: D uses
        // them as is, so P need not echo them and the router need not forward
        // a second list. A media request keeps the echo: P may expand its
        // placeholders into IDs that differ from the client's, and D must
        // check the client's against P's.
        if context.media_count == 0 && body_carries_prompt_ids(&decode_request_json) {
            if let Some(obj) = prefill_request_json.as_object_mut() {
                obj.insert("return_token_ids".to_string(), Value::Bool(false));
            }
        }
        let prefill_post = match self
            .build_worker_post_with_headers(
                &self.client,
                prefill.as_ref(),
                context.route,
                prefill_request_json,
                headers,
                false,
            )
            .await
        {
            Ok(req) => req,
            Err(resp) => return resp,
        };
        let (prepared, decode_headers) = match self
            .prepare_worker_request(decode.as_ref(), context.route, decode_request_json, headers)
            .await
        {
            Ok(prepared) => prepared,
            Err(resp) => return resp,
        };
        let head = match json_line(&prepared) {
            Ok(line) => line,
            Err(e) => return Self::handle_serialization_error(e),
        };
        drop(prepared);

        // Capacity 2: line 1, then either line 2 or the abort, so no send blocks.
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<bytes::Bytes, std::io::Error>>(2);
        let _ = tx.try_send(Ok(head.clone()));
        let late_post = self
            .client
            .post(decode.endpoint_url(ATOM_LATE_KV_PATH))
            .headers(decode_headers.clone())
            .header(CONTENT_TYPE, "application/json")
            .body(reqwest::Body::wrap_stream(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            ));
        // One dispatch for D: the 404 fallback re-sends under it.
        let decode_policy = self.dispatch(&decode, headers);

        let flow_request_id = request_id.clone();
        let flow_pair = Arc::clone(&placement);
        let prefill_url = prefill.url().to_string();
        let mut prefill_flow = Box::pin(async move {
            // Early-handoff params can reach D while P is still prefilling;
            // the separate completion line yields its `PrefillEnd`.
            let answer = match self
                .relay_prefill_kv(
                    prefill_post,
                    &flow_pair,
                    prefill_guard,
                    headers,
                    &ctx,
                    &flow_request_id,
                )
                .await
            {
                Ok((kv, end)) => late_kv_line(kv)
                    .map(|line| (line, end))
                    .map_err(Self::handle_serialization_error),
                Err(response) => Err(response),
            };
            // D may already have answered (an error) and closed its body.
            match &answer {
                Ok((line, _)) => {
                    let _ = tx.try_send(Ok(line.clone()));
                }
                // Abort D's body instead of ending it: D sees a disconnect
                // (499), not a short body, and has enqueued nothing.
                Err(_) => {
                    let _ = tx.try_send(Err(std::io::Error::other("prefill failed")));
                }
            }
            answer
        });
        let decode_send = Self::send(late_post, decode.clone(), decode_policy.clone(), headers);
        let mut decode_send = std::pin::pin!(decode_send);

        // A P failure ends the request at once; D's body is aborted above.
        // An early-handoff P's end is raced against D's answer, as in the
        // serial relay; it stays pending only if D did not answer with success.
        let (kv_line, prefill_end, decode_result) = tokio::select! {
            p = &mut prefill_flow => match p {
                Err(response) => return response,
                Ok((line, None)) => (Some(line), None, decode_send.await),
                Ok((line, Some(end))) => match Self::send_decode_during_early_prefill(
                    decode_send.as_mut(),
                    end,
                    &prefill_url,
                    &request_id,
                )
                .await
                {
                    Ok((result, end)) => (Some(line), end, result),
                    Err(response) => return response,
                },
            },
            d = &mut decode_send => (None, None, d),
        };
        let res = match decode_result {
            Ok(r) => r,
            Err(e) => {
                error!(
                    decode_url = %decode.url(),
                    request_id = %request_id,
                    error = %e,
                    "ATOM decode request failed"
                );
                return error::bad_gateway(
                    "decode_server_error",
                    format!("Decode server error: {}", e),
                );
            }
        };

        if res.status() != StatusCode::NOT_FOUND {
            // Only the fallback needs line 1 and line 2. If D answered before
            // P (an error, as D waits for line 2), cancel P: dropping its flow
            // (or an early-handoff P's pending end) releases P's load without
            // counting a failure.
            drop((head, kv_line, prefill_flow, prefill_end));
            events::RequestReceivedEvent {}.emit();
            return self
                .finish_decode_response(res, context, decode, decode_guard)
                .await;
        }

        // D has no late-kv route (it predates it or runs ATOM_PD_LATE_KV=0):
        // finish P, then send the serial relay's body on the same dispatch.
        if !LATE_KV_FALLBACK_WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            warn!(
                "decode {} answered 404 on {}; falling back to relay dispatch",
                decode.url(),
                ATOM_LATE_KV_PATH
            );
        }
        let (kv_line, prefill_end) = match kv_line {
            Some(line) => (line, prefill_end),
            None => match prefill_flow.await {
                Ok(answer) => answer,
                // Dropping the 404 completes D's dispatch as a cancellation.
                Err(response) => return response,
            },
        };
        res.discard_for_resend().await;
        let body = match relay_body(&head, &kv_line) {
            Ok(body) => body,
            Err(e) => return Self::handle_serialization_error(e),
        };
        drop((head, kv_line));
        let relay_post = self
            .client
            .post(decode.endpoint_url(context.route))
            .headers(decode_headers)
            .header(CONTENT_TYPE, "application/json")
            .body(body);
        let relay_send = Self::send(relay_post, decode.clone(), decode_policy, headers);
        let relay_result = match prefill_end {
            None => relay_send.await,
            Some(end) => {
                match Self::send_decode_during_early_prefill(
                    relay_send,
                    end,
                    &prefill_url,
                    &request_id,
                )
                .await
                {
                    Ok((result, _)) => result,
                    Err(response) => return response,
                }
            }
        };
        let res = match relay_result {
            Ok(r) => r,
            Err(e) => {
                error!(
                    decode_url = %decode.url(),
                    request_id = %request_id,
                    error = %e,
                    "ATOM decode request failed"
                );
                return error::bad_gateway(
                    "decode_server_error",
                    format!("Decode server error: {}", e),
                );
            }
        };
        events::RequestReceivedEvent {}.emit();
        self.finish_decode_response(res, context, decode, decode_guard)
            .await
    }

    fn is_ndjson_early_handoff(headers: &HeaderMap) -> bool {
        headers
            .get(ATOM_EARLY_HANDOFF_HEADER)
            .is_some_and(|v| v.as_bytes() == b"1")
    }

    /// Send D while an early-handoff P is still prefilling. P's load guard is
    /// released at P's line 2 (the prefill's end). Before D's headers, a P
    /// failure answers 502 `prefill_error` and drops D's request. After D's
    /// headers, a success leaves P's end to a detached watcher that releases
    /// the guard and logs a failure (D then fails on its own). If D did not
    /// answer with success, P's still-pending end is handed back: the caller
    /// drops it (P aborts its prefill) or, on the late-kv 404 fallback, keeps
    /// it for the relay's resend.
    async fn send_decode_during_early_prefill(
        decode_send: impl std::future::Future<Output = Result<WorkerResponse, reqwest::Error>>,
        end: PrefillEnd,
        prefill_url: &str,
        correlation: &str,
    ) -> Result<(Result<WorkerResponse, reqwest::Error>, Option<PrefillEnd>), Response> {
        tokio::pin!(decode_send);
        let PrefillEnd { done, guard } = end;
        let mut prefill_end = Some(done);
        let mut guard = Some(guard);
        let decode_result = loop {
            tokio::select! {
                done = async { prefill_end.as_mut().unwrap().await }, if prefill_end.is_some() => {
                    // P's prefill ended: release its load now, not at D's answer.
                    prefill_end = None;
                    guard = None;
                    if let Err(e) = done {
                        error!(
                            "ATOM prefill {} request_id={} {} before decode answered",
                            prefill_url, correlation, e
                        );
                        return Err(error::bad_gateway("prefill_error", e));
                    }
                }
                result = &mut decode_send => break result,
            }
        };
        // P already ended (its load was released above).
        let (Some(prefill_end), Some(guard)) = (prefill_end, guard) else {
            return Ok((decode_result, None));
        };
        let decode_ok = decode_result
            .as_ref()
            .is_ok_and(|res| res.status().is_success());
        if !decode_ok {
            let end = PrefillEnd {
                done: prefill_end,
                guard,
            };
            return Ok((decode_result, Some(end)));
        }
        let prefill_url = prefill_url.to_string();
        let correlation = correlation.to_string();
        tokio::spawn(crate::observability::route_trace::carry(async move {
            if let Err(e) = prefill_end.await {
                warn!(
                    "ATOM prefill {} request_id={} {} after decode answered",
                    prefill_url, correlation, e
                );
            }
            drop(guard);
        }));
        Ok((decode_result, None))
    }

    async fn dispatch_atom_chunked_internal(
        &self,
        headers: Option<&HeaderMap>,
        prefill_body: Value,
        decode_body: Value,
        context: PDRequestContext<'_>,
        placement: Arc<ReservedPair>,
    ) -> Response {
        // Transfer the selected pair's reservations into the concurrent requests.
        let prefill = placement.prefill.clone();
        let decode = placement.decode.clone();
        let [prefill_guard, decode_guard] = match placement.take_load() {
            Ok(guards) => guards,
            Err(response) => return response,
        };
        events::RequestPDSentEvent {
            prefill_url: prefill.url(),
            decode_url: decode.url(),
        }
        .emit();

        let p = match self
            .build_worker_post_with_headers(
                &self.client,
                prefill.as_ref(),
                context.route,
                prefill_body,
                headers,
                false,
            )
            .await
        {
            Ok(req) => req,
            Err(resp) => return resp,
        };
        let d = match self
            .build_worker_post_with_headers(
                &self.client,
                decode.as_ref(),
                context.route,
                decode_body,
                headers,
                false,
            )
            .await
        {
            Ok(req) => req,
            Err(resp) => return resp,
        };
        enum ChunkedError {
            /// P answered an error status; its body is read after the join, once
            /// D (which has already allocated KV) is dropped.
            Prefill(WorkerResponse, WorkerLoadGuard),
            Response(Response),
        }

        // Dropping the peer future on an HTTP failure cancels that request.
        // Drain P independently; D can allocate and request writes immediately.
        let results = tokio::try_join!(
            async {
                let response = self
                    .send_prefill(p, &placement, headers)
                    .await
                    .map_err(|e| {
                        ChunkedError::Response(PrefillError::transport(e).into_response())
                    })?;
                if !response.status().is_success() {
                    return Err(ChunkedError::Prefill(response, prefill_guard));
                }
                response.drain().await.map_err(|e| {
                    ChunkedError::Response(error::bad_gateway("prefill_read_error", e.to_string()))
                })?;
                drop(prefill_guard);
                Ok(())
            },
            async {
                let response = self
                    .send_worker(d, decode.clone(), headers)
                    .await
                    .map_err(|e| {
                        ChunkedError::Response(error::bad_gateway(
                            "decode_server_error",
                            e.to_string(),
                        ))
                    })?;
                events::RequestReceivedEvent {}.emit();
                if !response.status().is_success() {
                    return Err(ChunkedError::Response(error::create_error(
                        response.status(),
                        "decode_error",
                        "Chunked decode failed",
                    )));
                }
                Ok(response)
            }
        );
        let res = match results {
            Ok(((), res)) => res,
            Err(ChunkedError::Response(response)) => return response,
            Err(ChunkedError::Prefill(response, _prefill_guard)) => {
                // D's request is dropped; release its reservation too, so only P
                // stays reserved while its error body is read.
                drop(decode_guard);
                return PrefillError::from_response(response).await.into_response();
            }
        };
        self.finish_decode_response(res, context, decode, decode_guard)
            .await
    }

    async fn finish_decode_response(
        &self,
        res: WorkerResponse,
        context: PDRequestContext<'_>,
        decode: Arc<dyn Worker>,
        decode_guard: WorkerLoadGuard,
    ) -> Response {
        let status = res.status();

        if !status.is_success() {
            error!(
                "PD decode {} returned error status={}",
                decode.url(),
                status
            );
            return self
                .handle_decode_error_response(res, &context, decode_guard, decode)
                .await;
        }

        if context.is_stream {
            let response_headers = header_utils::preserve_response_headers(res.headers());
            self.create_streaming_response(
                res.bytes_stream(),
                status,
                None,
                false,
                None,
                Some(response_headers),
                decode_guard,
            )
        } else {
            let response_headers = header_utils::preserve_response_headers(res.headers());
            match res.bytes().await {
                Ok(decode_body) => {
                    let mut response = Response::new(Body::from(decode_body));
                    *response.status_mut() = status;
                    *response.headers_mut() = response_headers;
                    response
                }
                Err(e) => {
                    error!("Failed to read decode response: {}", e);
                    error::internal_error("read_response_failed", "Failed to read response")
                }
            }
        }
    }

    async fn handle_decode_error_response(
        &self,
        res: WorkerResponse,
        context: &PDRequestContext<'_>,
        decode_guard: WorkerLoadGuard,
        decode: Arc<dyn Worker>,
    ) -> Response {
        let status = res.status();

        if context.is_stream {
            // Handle streaming error response
            let response_headers = header_utils::preserve_response_headers(res.headers());
            let error_payload = match res.bytes().await {
                Ok(error_body) => {
                    if let Ok(error_json) = serde_json::from_slice::<Value>(&error_body) {
                        json!({ "message": error_json, "status": status.as_u16() })
                    } else {
                        json!({ "message": String::from_utf8_lossy(&error_body).to_string(), "status": status.as_u16() })
                    }
                }
                Err(e) => {
                    json!({ "message": format!("Decode server error: {}", e), "status": status.as_u16() })
                }
            };

            let sse_data = format!("data: {}\n\n", json!({"error": error_payload}));
            let error_stream = tokio_stream::once(Ok(axum::body::Bytes::from(sse_data)));

            let decode_url = decode.url().to_string();
            self.create_streaming_response(
                error_stream,
                status,
                None,
                context.return_logprob,
                Some(decode_url),
                Some(response_headers),
                decode_guard,
            )
        } else {
            // Handle non-streaming error response
            match res.bytes().await {
                Ok(error_body) => {
                    // Try to parse error message from body, fallback to status-based error
                    let error_message = if let Ok(error_json) =
                        serde_json::from_slice::<Value>(&error_body)
                    {
                        if let Some(msg) = error_json
                            .get("error")
                            .and_then(|e| e.get("message"))
                            .and_then(|m| m.as_str())
                        {
                            msg.to_string()
                        } else if let Some(msg) = error_json.get("message").and_then(|m| m.as_str())
                        {
                            msg.to_string()
                        } else {
                            String::from_utf8_lossy(&error_body).to_string()
                        }
                    } else {
                        String::from_utf8_lossy(&error_body).to_string()
                    };

                    error::create_error(status, "decode_error", error_message)
                }
                Err(e) => {
                    let error_message = format!("Decode server error: {}", e);
                    error::create_error(status, "decode_read_failed", error_message)
                }
            }
        }
    }

    // Internal method that performs the actual dual dispatch (without retry logic)
    async fn execute_dual_dispatch_internal(
        &self,
        headers: Option<&HeaderMap>,
        json_request: Value,
        context: PDRequestContext<'_>,
        placement: Arc<ReservedPair>,
        _start_time: Instant,
    ) -> Response {
        let prefill = placement.prefill.clone();
        let decode = placement.decode.clone();
        let [prefill_guard, decode_guard] = match placement.take_load() {
            Ok(guards) => guards,
            Err(response) => return response,
        };

        let prefill_request = match self
            .build_worker_post_with_headers(
                &self.client,
                prefill.as_ref(),
                context.route,
                json_request.clone(),
                headers,
                false,
            )
            .await
        {
            Ok(request) => request,
            Err(response) => return response,
        };
        let decode_request = match self
            .build_worker_post_with_headers(
                &self.client,
                decode.as_ref(),
                context.route,
                json_request,
                headers,
                false,
            )
            .await
        {
            Ok(request) => request,
            Err(response) => return response,
        };

        // Send both requests concurrently and wait for both
        // Note: Using borrowed references avoids heap allocation
        events::RequestPDSentEvent {
            prefill_url: prefill.url(),
            decode_url: decode.url(),
        }
        .emit();

        enum DispatchError {
            Prefill(WorkerResponse, WorkerLoadGuard),
            Decode(WorkerResponse, WorkerLoadGuard),
            Response(Response),
        }

        // Drain successful P responses independently of D's headers. Return
        // HTTP errors on headers so try_join! drops the peer and its reservation
        // before we await a potentially stalled error body below.
        let results = tokio::try_join!(
            async {
                let result = self
                    .send_worker(prefill_request, prefill.clone(), headers)
                    .await;
                let result = match result {
                    Ok(res) if !res.status().is_success() => {
                        return Err(DispatchError::Prefill(res, prefill_guard));
                    }
                    result => result,
                };
                let result = self
                    .process_prefill_response(result, prefill.url(), context.return_logprob)
                    .await
                    .map_err(DispatchError::Response);
                drop(prefill_guard);
                result
            },
            async {
                let res = self
                    .send_worker(decode_request, decode.clone(), headers)
                    .await
                    .map_err(|e| {
                        error!(decode_url = %decode.url(), error = %e, "Decode request failed");
                        DispatchError::Response(error::bad_gateway(
                            "decode_server_error",
                            format!("Decode server error: {}", e),
                        ))
                    })?;
                if !res.status().is_success() {
                    return Err(DispatchError::Decode(res, decode_guard));
                }
                Ok((res, decode_guard))
            }
        );

        events::RequestReceivedEvent {}.emit();
        let ((_, prefill_body), (res, decode_guard)) = match results {
            Ok(results) => results,
            Err(DispatchError::Response(response)) => return response,
            Err(DispatchError::Prefill(res, _prefill_guard)) => {
                // Keep only the failing worker reserved while reading its body.
                return self.handle_prefill_error_response(res, prefill.url()).await;
            }
            Err(DispatchError::Decode(res, decode_guard)) => {
                return self
                    .handle_decode_error_response(res, &context, decode_guard, decode)
                    .await;
            }
        };
        let status = res.status();

        if context.is_stream {
            let prefill_logprobs = if context.return_logprob {
                prefill_body
                    .as_ref()
                    .and_then(|body| serde_json::from_slice::<Value>(body).ok())
                    .and_then(|json| json.pointer("/meta_info/input_token_logprobs").cloned())
            } else {
                None
            };
            let response_headers = header_utils::preserve_response_headers(res.headers());
            self.create_streaming_response(
                res.bytes_stream(),
                status,
                prefill_logprobs,
                context.return_logprob,
                None,
                Some(response_headers),
                decode_guard,
            )
        } else if context.return_logprob {
            self.process_non_streaming_response(res, status, true, prefill_body)
                .await
        } else {
            let response_headers = header_utils::preserve_response_headers(res.headers());
            match res.bytes().await {
                Ok(decode_body) => {
                    let mut response = Response::new(Body::from(decode_body));
                    *response.status_mut() = status;
                    *response.headers_mut() = response_headers;
                    response
                }
                Err(e) => {
                    error!("Failed to read decode response: {}", e);
                    error::internal_error("read_response_failed", "Failed to read response")
                }
            }
        }
    }

    #[cfg(test)]
    fn policies_need_request_text(&self) -> bool {
        let prefill_policy = self.policy_registry.get_prefill_policy();
        let decode_policy = self.policy_registry.get_decode_policy();
        prefill_policy.needs_request_text() || decode_policy.needs_request_text()
    }

    #[allow(clippy::too_many_arguments)]
    fn create_streaming_response(
        &self,
        stream: impl futures_util::Stream<Item = Result<bytes::Bytes, reqwest::Error>> + Send + 'static,
        status: StatusCode,
        prefill_logprobs: Option<Value>,
        return_logprob: bool,
        decode_url: Option<String>,
        headers: Option<HeaderMap>,
        decode_guard: WorkerLoadGuard,
    ) -> Response {
        // Poll the upstream only when the downstream asks for data. Dropping the
        // response also drops the upstream, including while it is idle.
        let stream = futures_util::stream::unfold(
            (Box::pin(stream), false, prefill_logprobs, decode_url),
            move |(mut stream, finished, prefill_logprobs, decode_url)| async move {
                if finished {
                    return None;
                }
                let result = stream.next().await?;
                let (result, finished) = match result {
                    Ok(chunk) => {
                        let finished = memmem::find(&chunk, b"data: [DONE]").is_some();
                        let chunk = if return_logprob && prefill_logprobs.is_some() {
                            Self::merge_streaming_logprobs(prefill_logprobs.clone(), &chunk)
                                .unwrap_or(chunk)
                        } else {
                            chunk
                        };
                        (Ok(chunk), finished)
                    }
                    Err(error) => {
                        if let Some(ref url) = decode_url {
                            error!("Stream error from decode server {}: {}", url, error);
                        }
                        (Err(error), true)
                    }
                };
                Some((result, (stream, finished, prefill_logprobs, decode_url)))
            },
        );
        let body = Body::from_stream(stream);

        let mut response = Response::new(body);
        *response.status_mut() = status;

        let mut response_headers = headers.unwrap_or_default();
        response_headers.insert(CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
        *response.headers_mut() = response_headers;

        // Transfer the existing reservation instead of incrementing load again.
        crate::core::AttachedBody::wrap_response(response, decode_guard)
    }

    // Helper to process non-streaming decode response with logprob merging
    async fn process_non_streaming_response(
        &self,
        res: WorkerResponse,
        status: StatusCode,
        return_logprob: bool,
        prefill_body: Option<bytes::Bytes>,
    ) -> Response {
        let response = res.bytes().await;
        let decode_body = match response {
            Ok(decode_body) => decode_body,
            Err(e) => {
                error!("Failed to read decode response: {}", e);
                return error::internal_error("read_response_failed", "Failed to read response");
            }
        };

        if !return_logprob {
            return (status, decode_body).into_response();
        }

        let Some(prefill_body) = prefill_body else {
            return (status, decode_body).into_response();
        };

        // Merge logprobs from prefill and decode
        let (Ok(prefill_json), Ok(mut decode_json)) = (
            serde_json::from_slice::<Value>(&prefill_body),
            serde_json::from_slice::<Value>(&decode_body),
        ) else {
            warn!("Failed to parse responses for logprob merging");
            return (status, decode_body).into_response();
        };

        Self::merge_logprobs_in_json(&prefill_json, &mut decode_json);

        // Return merged response
        match serde_json::to_vec(&decode_json) {
            Ok(body) => (status, body).into_response(),
            Err(e) => {
                error!("Failed to serialize merged response: {}", e);
                (status, decode_body).into_response()
            }
        }
    }

    async fn handle_prefill_error_response(
        &self,
        response: WorkerResponse,
        prefill_url: &str,
    ) -> Response {
        let failure = PrefillError::from_response(response).await;
        error!(
            "Prefill server returned error status prefill_url={} status={}: {}",
            prefill_url, failure.status, failure.message
        );
        failure.into_response()
    }

    // Helper to process prefill response and extract body if needed for logprobs
    async fn process_prefill_response(
        &self,
        prefill_result: Result<WorkerResponse, reqwest::Error>,
        prefill_url: &str,
        return_logprob: bool,
    ) -> Result<(StatusCode, Option<bytes::Bytes>), Response> {
        // Check prefill result first - it's critical for disaggregated mode
        let prefill_response = match prefill_result {
            Ok(response) => response,
            Err(e) => {
                error!(
                    "Prefill server failed (CRITICAL) prefill_url={} error={}",
                    prefill_url, e
                );

                // Return error immediately - don't wait for decode to timeout
                return Err(PrefillError::transport(e).into_response());
            }
        };

        let prefill_status = prefill_response.status();

        // Check if prefill succeeded
        if !prefill_status.is_success() {
            return Err(self
                .handle_prefill_error_response(prefill_response, prefill_url)
                .await);
        }

        // Read prefill body if needed for logprob merging
        let prefill_body = if return_logprob {
            match prefill_response.bytes().await {
                Ok(body) => Some(body),
                Err(e) => {
                    warn!("Failed to read prefill response body for logprobs: {}", e);
                    None
                }
            }
        } else {
            // For non-logprob requests, just consume the response without storing
            debug!("Consuming prefill response body (non-logprob request)");
            match prefill_response.drain().await {
                Ok(()) => debug!("Prefill response consumed successfully"),
                Err(e) => warn!("Error consuming prefill response: {}", e),
            }
            None
        };

        Ok((prefill_status, prefill_body))
    }

    async fn send_worker(
        &self,
        request: reqwest::RequestBuilder,
        worker: Arc<dyn Worker>,
        headers: Option<&HeaderMap>,
    ) -> Result<WorkerResponse, reqwest::Error> {
        let policy = self.dispatch(&worker, headers);
        Self::send(request, worker, policy, headers).await
    }

    /// Sends a relay's prefill leg (ATOM, vLLM MoRI-IO READ). Under ATOM's
    /// idx2idx rank mapping the prefill rank follows the decode rank, so a
    /// failed prefill also releases the decode binding; otherwise every retry
    /// maps back to the same prefill rank.
    async fn send_prefill(
        &self,
        request: reqwest::RequestBuilder,
        placement: &ReservedPair,
        headers: Option<&HeaderMap>,
    ) -> Result<WorkerResponse, reqwest::Error> {
        let (prefill, decode) = (&placement.prefill, &placement.decode);
        let follows_decode = self.atom_pd_rank_mapping_policy == AtomPdRankMappingPolicy::Idx2Idx
            && prefill.dp_rank().is_some()
            && prefill.dp_rank() == decode.dp_rank();
        let response = self.send_worker(request, prefill.clone(), headers).await;
        if follows_decode && dispatch_failed(response.as_ref().ok().map(WorkerResponse::status)) {
            self.policy_registry
                .get_decode_policy()
                .on_dispatch_failed(headers, decode);
        }
        response
    }

    /// Runs the dispatch hooks right before the request is sent to `worker`,
    /// and returns the policy that owns it.
    fn dispatch(
        &self,
        worker: &Arc<dyn Worker>,
        headers: Option<&HeaderMap>,
    ) -> Arc<dyn crate::policies::LoadBalancingPolicy> {
        let policy = self.policy_registry.policy_for(worker.worker_type());
        let pool = worker.worker_type().as_str();
        // Only a request that is actually sent moves the session.
        policy.on_dispatch(pool, headers, worker);
        crate::observability::route_trace::record_dispatch(pool, worker);
        policy
    }

    async fn send(
        request: reqwest::RequestBuilder,
        worker: Arc<dyn Worker>,
        policy: Arc<dyn crate::policies::LoadBalancingPolicy>,
        headers: Option<&HeaderMap>,
    ) -> Result<WorkerResponse, reqwest::Error> {
        let mut outcome = WorkerOutcome {
            worker: Some(worker),
            policy,
            status: None,
        };
        let response = request.send().await;
        outcome.status = response.as_ref().ok().map(reqwest::Response::status);
        if dispatch_failed(outcome.status) {
            if let Some(worker) = &outcome.worker {
                outcome.policy.on_dispatch_failed(headers, worker);
            }
        }
        match response {
            Ok(inner) => Ok(WorkerResponse { inner, outcome }),
            Err(error) => {
                outcome.finish(false);
                Err(error)
            }
        }
    }

    async fn build_worker_post_with_headers(
        &self,
        client: &Client,
        worker: &dyn Worker,
        route: &str,
        json_request: Value,
        headers: Option<&HeaderMap>,
        connection_close: bool,
    ) -> Result<reqwest::RequestBuilder, Response> {
        let (prepared_request, headers) = self
            .prepare_worker_request(worker, route, json_request, headers)
            .await?;
        let mut request = client
            .post(worker.endpoint_url(route))
            .headers(headers)
            .json(&prepared_request);
        if connection_close {
            request = request.header("Connection", "close");
        }
        Ok(request)
    }

    /// The worker's prepared body and the resolved headers of a request to
    /// `worker` on `route`.
    async fn prepare_worker_request(
        &self,
        worker: &dyn Worker,
        route: &str,
        json_request: Value,
        headers: Option<&HeaderMap>,
    ) -> Result<(Value, HeaderMap), Response> {
        let prepared_request = worker.prepare_request(json_request).await.map_err(|e| {
            error!(
                worker_url = %worker.url(),
                error = ?e,
                "Failed to prepare DP-aware worker request"
            );
            error::internal_error(
                "worker_prepare_request_failed",
                format!(
                    "Failed to prepare worker request for {}: {:?}",
                    worker.url(),
                    e
                ),
            )
        })?;

        // Resolve credentials for each PD worker with the same rules as regular ingress.
        let headers = header_utils::inference_request_headers(
            headers.unwrap_or(&HeaderMap::new()),
            route,
            worker.api_key().as_deref(),
        )
        .map_err(|error| {
            // This worker's key is bad; another worker's may not be.
            worker.record_outcome(false);
            error.response(route)
        })?;
        Ok((prepared_request, headers))
    }

    // Helper to merge logprobs from prefill and decode responses
    // Optimized to avoid double cloning by taking ownership of decode array
    fn merge_logprobs_in_json(prefill_json: &Value, decode_json: &mut Value) -> bool {
        if let (Some(prefill_meta), Some(decode_meta)) = (
            prefill_json.get("meta_info"),
            decode_json.get_mut("meta_info"),
        ) {
            if let (Some(prefill_logprobs), Some(decode_logprobs)) = (
                prefill_meta.get("input_token_logprobs"),
                decode_meta.get_mut("input_token_logprobs"),
            ) {
                if let Some(prefill_arr) = prefill_logprobs.as_array() {
                    // Take ownership of decode array to avoid cloning it
                    let decode_arr = std::mem::take(decode_logprobs);
                    if let Value::Array(decode_vec) = decode_arr {
                        // Pre-allocate merged array with exact capacity
                        let mut merged = Vec::with_capacity(prefill_arr.len() + decode_vec.len());
                        merged.extend(prefill_arr.iter().cloned());
                        merged.extend(decode_vec);
                        decode_meta["input_token_logprobs"] = Value::Array(merged);
                        return true;
                    }
                }
            }
        }
        false
    }

    // Simple helper to merge logprobs in streaming responses
    // Optimized to reduce allocations in the merge path
    fn merge_streaming_logprobs(
        prefill_logprobs: Option<Value>,
        decode_chunk: &[u8],
    ) -> Result<bytes::Bytes, ()> {
        // Skip non-data chunks
        let chunk_str = std::str::from_utf8(decode_chunk).map_err(|_| ())?;
        if !chunk_str.starts_with("data: ") || chunk_str.contains("[DONE]") {
            return Err(());
        }

        // Parse JSON from chunk
        let json_str = chunk_str.trim_start_matches("data: ").trim();
        let mut decode_json: Value = serde_json::from_str(json_str).map_err(|_| ())?;

        // Merge prefill logprobs if available
        if let Some(ref p_logprobs) = prefill_logprobs {
            if let Some(meta) = decode_json.get_mut("meta_info") {
                if let Some(d_logprobs) = meta.get_mut("input_token_logprobs") {
                    if let Some(p_arr) = p_logprobs.as_array() {
                        // Take ownership of decode array to avoid cloning it
                        let decode_arr = std::mem::take(d_logprobs);
                        if let Value::Array(d_vec) = decode_arr {
                            // Pre-allocate merged array with exact capacity
                            let mut merged = Vec::with_capacity(p_arr.len() + d_vec.len());
                            merged.extend(p_arr.iter().cloned());
                            merged.extend(d_vec);
                            *d_logprobs = Value::Array(merged);
                        }
                    }
                }
            }
        }

        // Re-serialize
        let merged_str = format!(
            "data: {}\n\n",
            serde_json::to_string(&decode_json).unwrap_or_default()
        );
        Ok(bytes::Bytes::from(merged_str))
    }
}

#[async_trait]
impl RouterTrait for PDRouter {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    async fn health_generate(&self, _req: Request<Body>) -> Response {
        // Note: This endpoint actually causes the model to generate tokens, so we only test one pair

        let descriptor = RequestDescriptor {
            protocol: Some(Protocol::Http),
            ..Default::default()
        };
        let (prefill, decode) = match self.planner.plan(&descriptor).await {
            Ok(PlacementPlan::Pair {
                prefill, decode, ..
            }) => (prefill, decode),
            Ok(PlacementPlan::Single { .. }) => {
                return error::internal_error(
                    "unexpected_single_plan",
                    "Planner returned Single plan for PD router",
                );
            }
            Err(err) => return placement_err_to_response(err, None),
        };

        let prefill_url = format!("{}/health_generate", prefill.url());
        let (prefill_result, decode_result) = tokio::join!(
            self.client.get(&prefill_url).send(),
            self.client
                .get(format!("{}/health_generate", decode.url()))
                .send()
        );

        // Check results
        let mut errors = Vec::new();

        match prefill_result {
            Ok(res) if res.status().is_success() => {
                debug!(
                    "Health generate passed for prefill server: {}",
                    prefill.url()
                );
            }
            Ok(res) => {
                errors.push(format!(
                    "Prefill {} returned status {}",
                    prefill.url(),
                    res.status()
                ));
            }
            Err(e) => {
                errors.push(format!("Prefill {} error: {}", prefill.url(), e));
            }
        }

        match decode_result {
            Ok(res) if res.status().is_success() => {
                debug!("Health generate passed for decode server: {}", decode.url());
            }
            Ok(res) => {
                errors.push(format!(
                    "Decode {} returned status {}",
                    decode.url(),
                    res.status()
                ));
            }
            Err(e) => {
                errors.push(format!("Decode {} error: {}", decode.url(), e));
            }
        }

        if errors.is_empty() {
            (
                StatusCode::OK,
                format!(
                    "Health generate passed on selected pair: prefill={}, decode={}",
                    prefill.url(),
                    decode.url()
                ),
            )
                .into_response()
        } else {
            error::service_unavailable(
                "health_generate_failed",
                format!("Health generate failed: {:?}", errors),
            )
        }
    }

    async fn get_server_info(&self, _req: Request<Body>) -> Response {
        // Get info from the first decode server to match sglang's server info format
        // Note: We use decode workers for server info to match expected format
        self.proxy_to_first_prefill_worker("get_server_info", None)
            .await
    }

    async fn get_models(&self, req: Request<Body>) -> Response {
        // Extract headers first to avoid Send issues
        let headers = header_utils::copy_request_headers(&req);

        // Proxy to first prefill worker
        self.proxy_to_first_prefill_worker("v1/models", Some(headers))
            .await
    }

    async fn get_model_info(&self, req: Request<Body>) -> Response {
        // Extract headers first to avoid Send issues
        let headers = header_utils::copy_request_headers(&req);

        // Proxy to first prefill worker
        self.proxy_to_first_prefill_worker("get_model_info", Some(headers))
            .await
    }

    async fn route_inference(
        &self,
        request: super::ingress::InferenceEnvelope,
        app: &Arc<crate::app_context::AppContext>,
    ) -> Response {
        let route = request.metadata.route;
        let routing = super::ingress::IngressRouting::new(app);
        let placement = match request
            .prepare_placement(app, &routing, self.policies.clone())
            .await
        {
            Ok(placement) => placement,
            Err(err) => return err.response(route),
        };
        let metadata = &placement.metadata;
        let (uri, headers, body) = match placement.request.into_pd_parts() {
            Ok(parts) => parts,
            Err(err) => return err.response(metadata.route),
        };
        let mut context = PDRequestContext::from_metadata(metadata, Some(&headers));
        context.route = uri
            .path_and_query()
            .map(|v| v.as_str())
            .unwrap_or(metadata.route);
        context.tokens = placement.tokens.as_deref();
        self.dispatch_pd(Some(&headers), body, context, &placement.planner)
            .await
    }

    fn router_type(&self) -> &'static str {
        "pd"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{
        placement::backend::sglang::SglangAdapter, BasicWorkerBuilder, DPAwareWorkerBuilder,
        WorkerType,
    };
    use crate::protocols::chat::ChatCompletionRequest;
    use crate::routers::prepare::inference::InferenceRequest;

    #[derive(Debug, Default)]
    struct CompletionPolicy(std::sync::Mutex<Vec<bool>>);
    #[async_trait::async_trait]
    impl crate::policies::LoadBalancingPolicy for CompletionPolicy {
        async fn select_with_decision(
            &self,
            _: &[Arc<dyn Worker>],
            _: &crate::policies::SelectWorkerInfo<'_>,
        ) -> (Option<usize>, crate::policies::RouteDecision) {
            (Some(0), crate::policies::RouteDecision::branch("first"))
        }
        fn on_request_complete(&self, _: &str, success: bool) {
            self.0.lock().unwrap().push(success);
        }
        fn name(&self) -> &'static str {
            "completion-test"
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    #[test]
    fn worker_outcome_completes_policy_once_and_cancellation_is_neutral() {
        for (status, body, successes, failures, completed) in [
            (Some(StatusCode::OK), Some(true), 1, 0, true),
            (Some(StatusCode::OK), Some(false), 0, 1, false),
            (
                Some(StatusCode::SERVICE_UNAVAILABLE),
                Some(true),
                0,
                1,
                false,
            ),
            (Some(StatusCode::BAD_REQUEST), Some(true), 0, 0, false),
            (Some(StatusCode::OK), None, 0, 0, false),
            (None, None, 0, 0, false),
            (None, Some(false), 0, 1, false),
        ] {
            let worker: Arc<dyn Worker> =
                Arc::new(BasicWorkerBuilder::new("http://worker").build());
            let policy = Arc::new(CompletionPolicy::default());
            let mut outcome = WorkerOutcome {
                worker: Some(worker.clone()),
                policy: policy.clone(),
                status,
            };
            if let Some(ok) = body {
                outcome.finish(ok);
                outcome.finish(ok);
            }
            drop(outcome);
            assert_eq!(*policy.0.lock().unwrap(), vec![completed]);
            assert_eq!(worker.circuit_breaker().total_successes(), successes);
            assert_eq!(worker.circuit_breaker().total_failures(), failures);
        }
    }

    #[tokio::test]
    async fn truncated_worker_body_is_failure_but_unread_body_is_neutral() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        for consume in [true, false] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            let server = tokio::spawn(async move {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut request = [0; 4096];
                assert!(socket.read(&mut request).await.unwrap() > 0);
                socket
                    .write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\nConnection: close\r\n\r\n{}",
                    )
                    .await
                    .unwrap();
                tokio::time::sleep(Duration::from_millis(20)).await;
            });
            let router = create_test_pd_router();
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(&url)
                    .worker_type(WorkerType::Decode)
                    .build(),
            );
            let response = router
                .send_worker(router.client.get(&url), worker.clone(), None)
                .await
                .unwrap();
            assert_eq!(worker.circuit_breaker().total_successes(), 0);
            if consume {
                let mut stream = Box::pin(response.bytes_stream());
                let mut failed = false;
                while let Some(chunk) = stream.next().await {
                    failed |= chunk.is_err();
                }
                assert!(failed);
            } else {
                drop(response);
            }
            server.await.unwrap();
            assert_eq!(
                worker.circuit_breaker().total_failures(),
                u64::from(consume)
            );
            assert_eq!(worker.circuit_breaker().total_successes(), 0);
        }
    }

    #[tokio::test]
    async fn buffered_vllm_decode_drains_slow_prefill_and_decode_error_does_not_blame_prefill() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let backend = axum::Router::new()
            .route(
                "/prefill",
                axum::routing::post(|| async {
                    Body::from_stream(futures_util::stream::once(async {
                        tokio::time::sleep(Duration::from_millis(100)).await;
                        Ok::<_, std::convert::Infallible>("{}")
                    }))
                }),
            )
            .route(
                "/decode",
                axum::routing::post(|axum::Json(body): axum::Json<Value>| async move {
                    if body["fail"] == true {
                        (StatusCode::SERVICE_UNAVAILABLE, "decode failed")
                    } else {
                        (StatusCode::OK, "decode done")
                    }
                }),
            );
        let server = tokio::spawn(async move {
            axum::serve(listener, backend).await.unwrap();
        });
        for fail in [false, true] {
            let router = create_test_pd_router();
            let prefill: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(format!("{url}/prefill"))
                    .worker_type(WorkerType::Prefill {
                        bootstrap_port: None,
                    })
                    .build(),
            );
            let decode: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(format!("{url}/decode"))
                    .worker_type(WorkerType::Decode)
                    .build(),
            );
            let context = PDRequestContext {
                route: "",
                batch_size: None,
                is_stream: false,
                return_logprob: false,
                request_text: None,
                tokens: None,
                media_count: 0,
                model_id: None,
                headers: None,
            };
            let placement = router
                .reserve_pair(
                    PlacementPlan::Pair {
                        prefill: prefill.clone(),
                        decode: decode.clone(),
                        prefill_policy: "round_robin",
                        decode_policy: "round_robin",
                        prefill_tokens: 0,
                    },
                    None,
                )
                .unwrap();
            let response = router
                .dispatch_vllm_push_internal(
                    None,
                    json!({}),
                    json!({"fail":fail}),
                    context,
                    placement,
                    Instant::now(),
                    None,
                )
                .await;
            assert_eq!(
                response.status(),
                if fail {
                    StatusCode::SERVICE_UNAVAILABLE
                } else {
                    StatusCode::OK
                }
            );
            drop(response);
            tokio::task::yield_now().await;
            assert_eq!(prefill.circuit_breaker().total_failures(), 0);
            assert_eq!(
                prefill.circuit_breaker().total_successes(),
                u64::from(!fail)
            );
            assert_eq!(decode.circuit_breaker().total_failures(), u64::from(fail));
            assert_eq!(decode.circuit_breaker().total_successes(), u64::from(!fail));
            assert_eq!(prefill.load(), 0);
            assert_eq!(decode.load(), 0);
        }
        server.abort();
    }

    #[cfg(feature = "ext-proc")]
    #[tokio::test]
    async fn http_retries_replan_but_reserved_execution_never_replans_or_counts_twice() {
        use crate::core::prepare_pool::PreparePoolRuntime;
        use std::sync::atomic::{AtomicUsize, Ordering};
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        // Every plan reserves its pair once, so prefill selections count plans.
        let plans = || -> u64 {
            handle
                .render()
                .lines()
                .filter(|line| {
                    line.starts_with("mesh_worker_selection_total{")
                        && line.contains("worker_type=\"prefill\"")
                })
                .map(|line| line.rsplit(' ').next().unwrap().parse::<u64>().unwrap())
                .sum()
        };
        let calls = Arc::new(AtomicUsize::new(0));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let app = axum::Router::new().fallback({
            let calls = calls.clone();
            move || {
                let calls = calls.clone();
                async move {
                    calls.fetch_add(1, Ordering::SeqCst);
                    StatusCode::SERVICE_UNAVAILABLE
                }
            }
        });
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let pool = PreparePoolRuntime::new(
            crate::config::RouterConfig::default()
                .resolved_prepare_pool()
                .unwrap(),
        )
        .unwrap();
        let config = crate::config::RouterConfig {
            policy: crate::config::PolicyConfig::RoundRobin,
            mode: crate::config::RoutingMode::PrefillDecode {
                prefill_urls: vec![],
                decode_urls: vec![],
                prefill_policy: None,
                decode_policy: None,
                encode: Default::default(),
            },
            ..Default::default()
        };
        let app_context = Arc::new(
            crate::app_context::AppContext::from_config(config, 5, pool.handle())
                .await
                .unwrap(),
        );
        let mut router = create_test_pd_router();
        router.worker_registry = app_context.worker_registry.clone();
        router.retry_config.max_retries = 2;
        router.retry_config.initial_backoff_ms = 1;
        let prefill: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(format!("{url}/prefill"))
                .worker_type(WorkerType::Prefill {
                    bootstrap_port: Some(8001),
                })
                .build(),
        );
        let decode: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(format!("{url}/decode"))
                .worker_type(WorkerType::Decode)
                .build(),
        );
        router.worker_registry.register(prefill.clone());
        router.worker_registry.register(decode.clone());
        let body = json!({"model": UNKNOWN_MODEL_ID, "prompt": "test"});
        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        let request = super::super::ingress::InferenceEnvelope::parse(
            "/v1/completions".parse().unwrap(),
            headers,
            serde_json::to_vec(&body).unwrap().into(),
            &app_context,
        )
        .await
        .unwrap();
        let metadata = request.metadata.execution_metadata();
        let response = router.route_inference(request, &app_context).await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        axum::body::to_bytes(response.into_body(), 4096)
            .await
            .unwrap();
        assert_eq!(plans(), 2);
        assert_eq!(calls.load(Ordering::SeqCst), 4);
        assert_eq!((prefill.load(), decode.load()), (0, 0));
        let pair = router
            .reserve_pair(
                PlacementPlan::Pair {
                    prefill: prefill.clone(),
                    decode: decode.clone(),
                    prefill_policy: "round_robin",
                    decode_policy: "round_robin",
                    prefill_tokens: 0,
                },
                None,
            )
            .unwrap();
        let response = router
            .execute_placement(&HeaderMap::new(), body, &metadata, metadata.route, pair)
            .await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        axum::body::to_bytes(response.into_body(), 4096)
            .await
            .unwrap();
        // The manual reservation above is the only additional plan.
        assert_eq!(plans(), 3);
        assert_eq!(calls.load(Ordering::SeqCst), 6);
        assert_eq!((prefill.load(), decode.load()), (0, 0));
        let rendered = handle.render();
        let request_counts: Vec<_> = rendered
            .lines()
            .filter(|line| line.starts_with("mesh_router_requests_total{"))
            .collect();
        assert_eq!(request_counts.len(), 1, "{rendered}");
        assert!(request_counts[0].ends_with(" 1"), "{rendered}");
        server.abort();
    }

    #[derive(Debug)]
    struct EstimatingPolicy;
    #[async_trait::async_trait]
    impl crate::policies::LoadBalancingPolicy for EstimatingPolicy {
        async fn select_with_decision(
            &self,
            _: &[Arc<dyn Worker>],
            _: &crate::policies::SelectWorkerInfo<'_>,
        ) -> (Option<usize>, crate::policies::RouteDecision) {
            let decision = crate::policies::RouteDecision {
                estimated_hit_ratio: Some(0.5),
                ..crate::policies::RouteDecision::branch("affinity")
            };
            (Some(0), decision)
        }
        fn name(&self) -> &'static str {
            "estimating-test"
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    #[tokio::test]
    async fn pd_cached_tokens_are_reconciled_against_the_prefill_estimate() {
        use crate::core::prepare_pool::PreparePoolRuntime;
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let usage = r#"{"usage":{"prompt_tokens":100,"completion_tokens":1,"prompt_tokens_details":{"cached_tokens":40}}}"#;
        let app = axum::Router::new()
            .fallback(move || async move { ([(CONTENT_TYPE, "application/json")], usage) });
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let pool = PreparePoolRuntime::new(
            crate::config::RouterConfig::default()
                .resolved_prepare_pool()
                .unwrap(),
        )
        .unwrap();
        let config = crate::config::RouterConfig {
            mode: crate::config::RoutingMode::PrefillDecode {
                prefill_urls: vec![],
                decode_urls: vec![],
                prefill_policy: None,
                decode_policy: None,
                encode: Default::default(),
            },
            ..Default::default()
        };
        let app_context = Arc::new(
            crate::app_context::AppContext::from_config(config, 5, pool.handle())
                .await
                .unwrap(),
        );
        let mut router = create_test_pd_router();
        router.worker_registry = app_context.worker_registry.clone();
        router
            .policy_registry
            .set_prefill_policy(Arc::new(EstimatingPolicy));
        router.worker_registry.register(Arc::new(
            BasicWorkerBuilder::new(format!("{url}/prefill"))
                .worker_type(WorkerType::Prefill {
                    bootstrap_port: Some(8001),
                })
                .build(),
        ));
        router.worker_registry.register(Arc::new(
            BasicWorkerBuilder::new(format!("{url}/decode"))
                .worker_type(WorkerType::Decode)
                .build(),
        ));
        let body = json!({"model": UNKNOWN_MODEL_ID, "prompt": "test"});
        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        let request = super::super::ingress::InferenceEnvelope::parse(
            "/v1/completions".parse().unwrap(),
            headers,
            serde_json::to_vec(&body).unwrap().into(),
            &app_context,
        )
        .await
        .unwrap();

        let response = router.route_inference(request, &app_context).await;
        assert_eq!(response.status(), StatusCode::OK);
        axum::body::to_bytes(response.into_body(), 4096)
            .await
            .unwrap();

        let rendered = handle.render();
        for line in [
            r#"mesh_route_cache_tokens_total{pool="prefill",kind="prompt"} 100"#,
            r#"mesh_route_cache_tokens_total{pool="prefill",kind="cached"} 40"#,
            r#"mesh_route_cache_estimate_tokens_total{pool="prefill",kind="estimated"} 50"#,
            r#"mesh_route_cache_estimate_tokens_total{pool="prefill",kind="actual"} 40"#,
        ] {
            assert!(rendered.contains(line), "missing {line} in\n{rendered}");
        }
        assert!(!rendered.contains(r#"pool="decode",kind="#), "{rendered}");
        server.abort();
    }

    // --- --atom-pd-concurrent (late-kv concurrent dispatch) ---

    #[test]
    fn late_kv_helpers() {
        assert!(body_carries_prompt_ids(
            &json!({"prompt_token_ids": [1, 2]})
        ));
        assert!(!body_carries_prompt_ids(&json!({"prompt_token_ids": []})));
        assert!(!body_carries_prompt_ids(&json!({"prompt_token_ids": null})));
        assert!(!body_carries_prompt_ids(&json!({"messages": []})));
        // Newlines inside strings stay escaped: the terminator is the only raw one.
        let head = json_line(&json!({"messages": [{"content": "a\nb\r\n"}]})).unwrap();
        assert_eq!(head.iter().filter(|b| **b == b'\n').count(), 1);
        assert_eq!(*head.last().unwrap(), b'\n');
        let line = late_kv_line(json!({"remote_dp_rank": 2})).unwrap();
        let back: Value = serde_json::from_slice(&line[..line.len() - 1]).unwrap();
        assert_eq!(back, json!({"kv_transfer_params": {"remote_dp_rank": 2}}));
        // The 404 fallback's body: line 1's request with line 2's params.
        let body = relay_body(&json_line(&json!({"model": "m"})).unwrap(), &line).unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(&body).unwrap(),
            json!({"model": "m", "kv_transfer_params": {"remote_dp_rank": 2}})
        );
    }

    #[test]
    fn late_kv_line_bytes_match_the_json_macro() {
        // Moving kv into a one-entry object must not change the wire bytes.
        let kv = json!({
            "remote_dp_rank": 2,
            "remote_engine_id": "p-0",
            "prompt_token_ids": (0..1000).collect::<Vec<u32>>(),
            "nested": {"z": [1.5, null, true], "a": "x\ny\"\u{1}"},
        });
        let expected = json_line(&json!({ "kv_transfer_params": kv.clone() })).unwrap();
        assert_eq!(late_kv_line(kv).unwrap(), expected);
        for kv in [json!(null), json!({}), json!([1, 2]), json!("s")] {
            let expected = json_line(&json!({ "kv_transfer_params": kv.clone() })).unwrap();
            assert_eq!(late_kv_line(kv).unwrap(), expected);
        }
    }

    #[derive(Default)]
    struct LateKvState {
        prefill_bodies: Vec<Value>,
        prefill_replied: Option<Instant>,
        head_at: Option<Instant>,
        late_hits: usize,
        plain_hits: usize,
        kv_seen: bool,
        aborted: bool,
        plain_bodies: Vec<Value>,
        decode_headers: Vec<HeaderMap>,
    }
    type Shared = Arc<std::sync::Mutex<LateKvState>>;

    async fn serve(router: axum::Router) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        url
    }

    /// P mock: answers after `delay_ms` with ATOM-style kv params.
    async fn prefill_mock(state: Shared, delay_ms: u64, status: StatusCode) -> String {
        serve(axum::Router::new().route(
            "/v1/chat/completions",
            axum::routing::post(move |axum::Json(body): axum::Json<Value>| {
                let state = state.clone();
                async move {
                    let echo = body["return_token_ids"] == true;
                    state.lock().unwrap().prefill_bodies.push(body);
                    tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                    state.lock().unwrap().prefill_replied = Some(Instant::now());
                    let mut reply = json!({"kv_transfer_params": {
                        "do_remote_prefill": true, "do_remote_decode": false,
                        "transfer_id": "xfer-1", "dp_rank": 3}});
                    if echo {
                        reply["prompt_token_ids"] = json!([7, 8, 9]);
                    }
                    (status, axum::Json(reply))
                }
            }),
        ))
        .await
    }

    /// Reads a late-kv body to its end: (line 1, line 2).
    async fn read_late_body(
        state: Shared,
        mut stream: axum::body::BodyDataStream,
    ) -> (Option<Value>, Option<Value>) {
        let mut buf = Vec::new();
        while let Some(chunk) = stream.next().await {
            let Ok(chunk) = chunk else {
                state.lock().unwrap().aborted = true;
                break;
            };
            buf.extend_from_slice(&chunk);
            if buf.contains(&b'\n') {
                state
                    .lock()
                    .unwrap()
                    .head_at
                    .get_or_insert_with(Instant::now);
            }
        }
        let mut lines = buf.split(|b| *b == b'\n').filter(|l| !l.is_empty());
        let head = lines.next().map(|l| serde_json::from_slice(l).unwrap());
        let kv: Option<Value> = lines.next().map(|l| serde_json::from_slice(l).unwrap());
        state.lock().unwrap().kv_seen |= kv.is_some();
        (head, kv)
    }

    #[derive(Clone, Copy, PartialEq)]
    enum LateRoute {
        Serve,
        /// No late-kv route: axum answers 404.
        Missing,
        /// Answers at once, then keeps reading the body to see if a kv line follows.
        Reject(StatusCode),
    }

    /// D mock: the plain route, and the two-line route unless `Missing`.
    async fn decode_mock(state: Shared, late: LateRoute) -> String {
        let s1 = state.clone();
        let mut app = axum::Router::new().route(
            "/v1/chat/completions",
            axum::routing::post(
                move |headers: HeaderMap, axum::Json(body): axum::Json<Value>| {
                    let state = s1.clone();
                    async move {
                        let mut st = state.lock().unwrap();
                        st.plain_hits += 1;
                        st.decode_headers.push(headers);
                        st.plain_bodies.push(body.clone());
                        axum::Json(json!({"plain": body}))
                    }
                },
            ),
        );
        if late != LateRoute::Missing {
            let s2 = state.clone();
            app = app.route(
                ATOM_LATE_KV_PATH,
                axum::routing::post(move |req: Request| {
                    let state = s2.clone();
                    async move {
                        {
                            let mut st = state.lock().unwrap();
                            st.late_hits += 1;
                            st.decode_headers.push(req.headers().clone());
                        }
                        let read = read_late_body(state, req.into_body().into_data_stream());
                        if let LateRoute::Reject(status) = late {
                            tokio::spawn(read);
                            let error = json!({"error": {"message": "rejected"}});
                            return (status, axum::Json(error)).into_response();
                        }
                        let (Some(head), Some(kv)) = read.await else {
                            return (StatusCode::BAD_REQUEST, axum::Json(json!({})))
                                .into_response();
                        };
                        if head["stream"] == true {
                            let sse = format!("data: {}\n\ndata: [DONE]\n\n", json!({"late": kv}));
                            return ([(CONTENT_TYPE, "text/event-stream")], sse).into_response();
                        }
                        axum::Json(json!({"head": head, "late": kv})).into_response()
                    }
                }),
            );
        }
        serve(app).await
    }

    fn atom_test_router(prefill_url: &str, concurrent: bool) -> PDRouter {
        let mut router = create_test_pd_router();
        let mut info = AtomPrefillInfo::default();
        info.tp_sizes.insert(prefill_url.to_string(), 1);
        router.backend = BackendType::Atom;
        router.adapter = Arc::new(AtomAdapter::new(Arc::new(info)));
        router.atom_pd_concurrent = concurrent;
        router
    }

    #[derive(Default)]
    struct LateKvRun {
        media_count: usize,
        is_stream: bool,
        headers: Option<HeaderMap>,
        decode_api_key: Option<&'static str>,
    }

    struct LateKvResult {
        status: StatusCode,
        out: Value,
        elapsed: Duration,
        prefill: Arc<dyn Worker>,
        decode: Arc<dyn Worker>,
    }

    impl LateKvResult {
        /// Both load reservations, P's prefill tokens included, were released.
        fn assert_released(&self) {
            assert_eq!(self.prefill.load(), 0);
            assert_eq!(self.prefill.prefill_tokens(), 0);
            assert_eq!(self.decode.load(), 0);
        }
    }

    async fn run_atom_pd(
        router: &PDRouter,
        prefill_url: &str,
        decode_url: &str,
        body: Value,
        run: LateKvRun,
    ) -> LateKvResult {
        let prefill: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(prefill_url)
                .worker_type(WorkerType::Prefill {
                    bootstrap_port: None,
                })
                .build(),
        );
        let mut decode = BasicWorkerBuilder::new(decode_url).worker_type(WorkerType::Decode);
        if let Some(key) = run.decode_api_key {
            decode = decode.api_key(key);
        }
        let decode: Arc<dyn Worker> = Arc::new(decode.build());
        let ctx = router
            .adapter
            .prepare_pair(prefill.as_ref(), decode.as_ref())
            .unwrap();
        let mut prefill_body = body.clone();
        let mut decode_body = body;
        router
            .adapter
            .inject_prefill_fields(&mut prefill_body, &ctx)
            .unwrap();
        router
            .adapter
            .inject_decode_fields(&mut decode_body, &ctx)
            .unwrap();
        let placement = router
            .reserve_pair(
                PlacementPlan::Pair {
                    prefill: prefill.clone(),
                    decode: decode.clone(),
                    prefill_policy: "round_robin",
                    decode_policy: "round_robin",
                    prefill_tokens: 5,
                },
                None,
            )
            .unwrap();
        let context = PDRequestContext {
            route: "/v1/chat/completions",
            batch_size: None,
            is_stream: run.is_stream,
            return_logprob: false,
            request_text: None,
            tokens: None,
            media_count: run.media_count,
            model_id: None,
            headers: None,
        };
        let started = Instant::now();
        let response = router
            .dispatch_relay_internal(
                run.headers.as_ref(),
                prefill_body,
                decode_body,
                context,
                placement,
                ctx,
                started,
                None,
            )
            .await;
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let out = serde_json::from_slice(&bytes)
            .unwrap_or_else(|_| Value::String(String::from_utf8_lossy(&bytes).into_owned()));
        LateKvResult {
            status,
            out,
            elapsed: started.elapsed(),
            prefill,
            decode,
        }
    }

    /// D mock of a pair's server a parallel switch is draining.
    async fn switched_away_decode_mock(hits: Arc<std::sync::atomic::AtomicUsize>) -> String {
        serve(axum::Router::new().route(
            "/v1/chat/completions",
            axum::routing::post(move || {
                let hits = hits.clone();
                async move {
                    hits.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    (
                        StatusCode::SERVICE_UNAVAILABLE,
                        axum::Json(json!({"error": {
                            "message": crate::core::parallel_switch::STOPPED, "code": 503}})),
                    )
                }
            }),
        ))
        .await
    }

    #[tokio::test]
    async fn a_switch_drained_decode_sends_the_leg_to_another_decode() {
        let state: Shared = Default::default();
        let p = prefill_mock(state.clone(), 10, StatusCode::OK).await;
        let drained_hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let drained = switched_away_decode_mock(drained_hits.clone()).await;
        let other = decode_mock(state.clone(), LateRoute::Missing).await;
        let router = atom_test_router(&p, false);
        let other_worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(other.as_str())
                .worker_type(WorkerType::Decode)
                .build(),
        );
        router.worker_registry.register(other_worker.clone());
        let body = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
        let r = run_atom_pd(&router, &p, &drained, body, LateKvRun::default()).await;
        assert_eq!(r.status, StatusCode::OK, "{}", r.out);
        assert_eq!(drained_hits.load(std::sync::atomic::Ordering::SeqCst), 1);
        let st = state.lock().unwrap();
        assert_eq!(st.plain_hits, 1);
        // The other decode got P's kv params, as the drained one would have.
        assert_eq!(
            st.plain_bodies[0]["kv_transfer_params"]["transfer_id"],
            "xfer-1"
        );
        assert_eq!(other_worker.load(), 0);
    }

    #[tokio::test]
    async fn a_switch_stopped_prefill_sends_the_leg_to_another_prefill() {
        let state: Shared = Default::default();
        let hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let stopped = switched_away_decode_mock(hits.clone()).await;
        let other = prefill_mock(state.clone(), 10, StatusCode::OK).await;
        let d = decode_mock(state.clone(), LateRoute::Missing).await;
        let mut router = create_test_pd_router();
        let mut info = AtomPrefillInfo::default();
        info.tp_sizes.insert(stopped.clone(), 1);
        info.tp_sizes.insert(other.clone(), 1);
        let a = Arc::new(AtomAdapter::new(Arc::new(info)));
        router.backend = BackendType::Atom;
        router.adapter = a;
        let other_worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(other.as_str())
                .worker_type(WorkerType::Prefill {
                    bootstrap_port: None,
                })
                .build(),
        );
        router.worker_registry.register(other_worker.clone());
        let body = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
        let r = run_atom_pd(&router, &stopped, &d, body, LateKvRun::default()).await;
        assert_eq!(r.status, StatusCode::OK, "{}", r.out);
        assert_eq!(hits.load(std::sync::atomic::Ordering::SeqCst), 1);
        let st = state.lock().unwrap();
        // the other P got the same prefill leg, and D its kv params
        assert_eq!(st.prefill_bodies.len(), 1);
        assert_eq!(st.prefill_bodies[0]["max_tokens"], 1);
        assert_eq!(st.plain_hits, 1);
        assert_eq!(
            st.plain_bodies[0]["kv_transfer_params"]["transfer_id"],
            "xfer-1"
        );
        assert_eq!(other_worker.load(), 0);
    }

    /// D mock streaming `frames`, then (with `evacuated`) an evacuation frame
    /// carrying `evacuated` instead of `[DONE]`; it keeps every body it got.
    async fn streaming_decode_mock(
        bodies: Arc<std::sync::Mutex<Vec<Value>>>,
        frames: &'static [&'static str],
        evacuated: Option<Value>,
    ) -> String {
        serve(axum::Router::new().route(
            "/v1/chat/completions",
            axum::routing::post(move |axum::Json(body): axum::Json<Value>| {
                let bodies = bodies.clone();
                let evacuated = evacuated.clone();
                async move {
                    bodies.lock().unwrap().push(body);
                    let mut sse = String::new();
                    for f in frames {
                        sse += &format!("data: {f}\n\n");
                    }
                    match evacuated {
                        // an object: the evacuation frame's body as given
                        Some(frame) if frame.is_object() => {
                            sse += &format!("data: {}\n\n", json!({"atom_evacuated": frame}))
                        }
                        Some(ids) => {
                            sse += &format!(
                                "data: {}\n\n",
                                json!({"atom_evacuated": {"output_token_ids": ids,
                                                          "text_tokens": 1,
                                                          "handoff": {"transfer_id": 9}}})
                            )
                        }
                        None => sse += "data: [DONE]\n\n",
                    }
                    (
                        [(axum::http::header::CONTENT_TYPE, "text/event-stream")],
                        sse,
                    )
                }
            }),
        ))
        .await
    }

    #[tokio::test]
    async fn an_evacuated_stream_goes_on_on_another_decode() {
        let state: Shared = Default::default();
        let p = prefill_mock(state.clone(), 10, StatusCode::OK).await;
        let first = Arc::new(std::sync::Mutex::new(vec![]));
        let second = Arc::new(std::sync::Mutex::new(vec![]));
        let evacuated = streaming_decode_mock(
            first.clone(),
            &["{\"a\":1}", "{\"a\":2}"],
            Some(json!([5, 6])),
        )
        .await;
        let other = streaming_decode_mock(second.clone(), &["{\"b\":3}"], None).await;
        let router = atom_test_router(&p, false);
        let other_worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(other.as_str())
                .worker_type(WorkerType::Decode)
                .build(),
        );
        router.worker_registry.register(other_worker.clone());
        let body = json!({"model": "m", "stream": true,
                          "messages": [{"role": "user", "content": "hi"}]});
        let run = LateKvRun {
            is_stream: true,
            ..Default::default()
        };
        let r = run_atom_pd(&router, &p, &evacuated, body, run).await;
        assert_eq!(r.status, StatusCode::OK);
        // one stream: the first decode's frames, then the other's, no
        // evacuation frame
        assert_eq!(
            r.out,
            Value::String(
                "data: {\"a\":1}\n\ndata: {\"a\":2}\n\ndata: {\"b\":3}\n\ndata: [DONE]\n\n".into()
            )
        );
        let second = second.lock().unwrap();
        assert_eq!(second.len(), 1);
        assert_eq!(second[0]["atom_resume"]["output_token_ids"], json!([5, 6]));
        assert_eq!(second[0]["atom_resume"]["text_tokens"], json!(1));
        assert_eq!(second[0]["atom_resume"]["handoff"]["transfer_id"], json!(9));
        assert_eq!(second[0]["kv_transfer_params"]["transfer_id"], "xfer-1");
        assert!(first.lock().unwrap()[0].get("atom_resume").is_none());
    }

    #[tokio::test]
    async fn an_unreceived_evacuation_is_sent_on_as_it_came() {
        // the evacuated decode had not started pulling P's KV: the next one
        // gets the request unchanged and pulls it from P, no Store resume
        let state: Shared = Default::default();
        let p = prefill_mock(state.clone(), 10, StatusCode::OK).await;
        let first = Arc::new(std::sync::Mutex::new(vec![]));
        let second = Arc::new(std::sync::Mutex::new(vec![]));
        let evacuated = streaming_decode_mock(
            first.clone(),
            &[],
            Some(json!({"output_token_ids": [], "pull": true})),
        )
        .await;
        let other = streaming_decode_mock(second.clone(), &["{\"b\":3}"], None).await;
        let router = atom_test_router(&p, false);
        let other_worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(other.as_str())
                .worker_type(WorkerType::Decode)
                .build(),
        );
        router.worker_registry.register(other_worker.clone());
        let body = json!({"model": "m", "stream": true,
                          "messages": [{"role": "user", "content": "hi"}]});
        let run = LateKvRun {
            is_stream: true,
            ..Default::default()
        };
        let r = run_atom_pd(&router, &p, &evacuated, body, run).await;
        assert_eq!(r.status, StatusCode::OK);
        let second = second.lock().unwrap();
        assert_eq!(second.len(), 1);
        assert!(second[0].get("atom_resume").is_none());
        assert_eq!(second[0]["kv_transfer_params"]["transfer_id"], "xfer-1");
    }

    #[tokio::test]
    async fn a_switch_drained_decode_with_no_other_decode_fails_the_request() {
        let state: Shared = Default::default();
        let p = prefill_mock(state.clone(), 10, StatusCode::OK).await;
        let hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let drained = switched_away_decode_mock(hits.clone()).await;
        let router = atom_test_router(&p, false);
        let body = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
        let r = run_atom_pd(&router, &p, &drained, body, LateKvRun::default()).await;
        assert_eq!(r.status, StatusCode::SERVICE_UNAVAILABLE, "{}", r.out);
        assert_eq!(hits.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn late_kv_dispatches_decode_before_prefill_answers() {
        let state: Shared = Default::default();
        let p = prefill_mock(state.clone(), 150, StatusCode::OK).await;
        let d = decode_mock(state.clone(), LateRoute::Serve).await;
        let router = atom_test_router(&p, true);
        // A client-sent kv_transfer_params never reaches D's request line.
        let body = json!({"model": "m", "messages": [{"role": "user", "content": "x\ny"}],
                          "prompt_token_ids": [1, 2, 3], "max_tokens": 9,
                          "kv_transfer_params": {"stale": true}});
        let r = run_atom_pd(&router, &p, &d, body, LateKvRun::default()).await;
        assert_eq!(r.status, StatusCode::OK, "{}", r.out);
        r.assert_released();
        let out = &r.out;
        let st = state.lock().unwrap();
        // D had the full request while P was still working.
        assert!(st.head_at.unwrap() < st.prefill_replied.unwrap());
        assert_eq!((st.late_hits, st.plain_hits), (1, 0));
        // The ids ride in D's own body: P is told not to echo them.
        assert_eq!(st.prefill_bodies[0]["return_token_ids"], false);
        assert_eq!(st.prefill_bodies[0]["max_tokens"], 1);
        assert_eq!(out["head"]["prompt_token_ids"], json!([1, 2, 3]));
        assert_eq!(out["head"]["max_tokens"], 9);
        assert!(out["head"].get("kv_transfer_params").is_none());
        let kv = &out["late"]["kv_transfer_params"];
        assert_eq!(kv["remote_dp_rank"], 3);
        assert_eq!(kv["remote_tp_size"], 1);
        assert_eq!(kv["remote_dp_size"], 1);
        assert_eq!(kv["transfer_id"], "xfer-1");
        assert!(kv.get("prompt_token_ids").is_none());
    }

    #[tokio::test]
    async fn late_kv_without_client_ids_keeps_the_echo() {
        let state: Shared = Default::default();
        let p = prefill_mock(state.clone(), 10, StatusCode::OK).await;
        let d = decode_mock(state.clone(), LateRoute::Serve).await;
        let router = atom_test_router(&p, true);
        let body = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
        let r = run_atom_pd(&router, &p, &d, body, LateKvRun::default()).await;
        assert_eq!(r.status, StatusCode::OK, "{}", r.out);
        assert_eq!(
            state.lock().unwrap().prefill_bodies[0]["return_token_ids"],
            true
        );
        assert_eq!(
            r.out["late"]["kv_transfer_params"]["prompt_token_ids"],
            json!([7, 8, 9])
        );
    }

    #[tokio::test]
    async fn late_kv_media_request_keeps_the_echo_with_client_ids() {
        // P may expand image placeholders into ids that differ from the
        // client's, so D must get P's ids to check the client's against.
        let state: Shared = Default::default();
        let p = prefill_mock(state.clone(), 10, StatusCode::OK).await;
        let d = decode_mock(state.clone(), LateRoute::Serve).await;
        let router = atom_test_router(&p, true);
        let body = json!({"model": "m", "messages": [{"role": "user", "content": [
                              {"type": "image_url", "image_url": {"url": "data:,"}}]}],
                          "prompt_token_ids": [1, 2, 3]});
        let run = LateKvRun {
            media_count: 1,
            ..Default::default()
        };
        let r = run_atom_pd(&router, &p, &d, body, run).await;
        assert_eq!(r.status, StatusCode::OK, "{}", r.out);
        let st = state.lock().unwrap();
        assert_eq!((st.late_hits, st.plain_hits), (1, 0));
        assert_eq!(st.prefill_bodies[0]["return_token_ids"], true);
        assert_eq!(r.out["head"]["prompt_token_ids"], json!([1, 2, 3]));
        assert_eq!(
            r.out["late"]["kv_transfer_params"]["prompt_token_ids"],
            json!([7, 8, 9])
        );
    }

    #[tokio::test]
    async fn late_kv_streaming_request() {
        let state: Shared = Default::default();
        let p = prefill_mock(state.clone(), 20, StatusCode::OK).await;
        let d = decode_mock(state.clone(), LateRoute::Serve).await;
        let router = atom_test_router(&p, true);
        let body = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}],
                          "prompt_token_ids": [1], "stream": true});
        let run = LateKvRun {
            is_stream: true,
            ..Default::default()
        };
        let r = run_atom_pd(&router, &p, &d, body, run).await;
        assert_eq!(r.status, StatusCode::OK, "{}", r.out);
        let text = r.out.as_str().unwrap();
        assert!(text.contains("\"transfer_id\":\"xfer-1\""), "{text}");
        assert!(text.contains("data: [DONE]"), "{text}");
        r.assert_released();
        assert_eq!(state.lock().unwrap().late_hits, 1);
    }

    #[tokio::test]
    async fn late_kv_prefill_failure_aborts_decode() {
        let state: Shared = Default::default();
        let p = prefill_mock(state.clone(), 30, StatusCode::SERVICE_UNAVAILABLE).await;
        let d = decode_mock(state.clone(), LateRoute::Serve).await;
        let router = atom_test_router(&p, true);
        let body = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}],
                          "prompt_token_ids": [1]});
        let r = run_atom_pd(&router, &p, &d, body, LateKvRun::default()).await;
        assert_eq!(r.status, StatusCode::SERVICE_UNAVAILABLE);
        r.assert_released();
        tokio::time::sleep(Duration::from_millis(100)).await;
        let st = state.lock().unwrap();
        assert_eq!(st.late_hits, 1);
        assert!(!st.kv_seen, "D must never receive kv for a failed prefill");
        // D sees a cut body (a disconnect), not a clean end after line 1.
        assert!(st.aborted);
        assert_eq!(st.plain_hits, 0);
    }

    #[tokio::test]
    async fn late_kv_early_decode_error_cancels_prefill() {
        let state: Shared = Default::default();
        let p = prefill_mock(state.clone(), 800, StatusCode::OK).await;
        let d = decode_mock(
            state.clone(),
            LateRoute::Reject(StatusCode::UNPROCESSABLE_ENTITY),
        )
        .await;
        let router = atom_test_router(&p, true);
        let body = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}],
                          "prompt_token_ids": [1]});
        let r = run_atom_pd(&router, &p, &d, body, LateKvRun::default()).await;
        // D's error comes back without waiting for P.
        assert_eq!(r.status, StatusCode::UNPROCESSABLE_ENTITY, "{}", r.out);
        assert!(r.elapsed < Duration::from_millis(500), "{:?}", r.elapsed);
        r.assert_released();
        // The canceled P is not a worker failure.
        assert_eq!(r.prefill.circuit_breaker().total_failures(), 0);
        // Past P's delay: neither a kv line nor the serial fallback was sent.
        tokio::time::sleep(Duration::from_millis(1000)).await;
        let st = state.lock().unwrap();
        assert_eq!(st.prefill_bodies.len(), 1);
        assert_eq!((st.late_hits, st.plain_hits), (1, 0));
        assert!(!st.kv_seen);
    }

    #[tokio::test]
    async fn late_kv_falls_back_to_relay_when_decode_lacks_route() {
        let state: Shared = Default::default();
        let p = prefill_mock(state.clone(), 20, StatusCode::OK).await;
        let d = decode_mock(state.clone(), LateRoute::Missing).await;
        let router = atom_test_router(&p, true);
        let decode_policy = Arc::new(CompletionPolicy::default());
        router
            .policy_registry
            .set_decode_policy(decode_policy.clone());
        let body = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}],
                          "prompt_token_ids": [4, 5]});
        let r = run_atom_pd(&router, &p, &d, body, LateKvRun::default()).await;
        assert_eq!(r.status, StatusCode::OK, "{}", r.out);
        r.assert_released();
        // One dispatch, completed once by the relay; the 404 is no D failure.
        assert_eq!(*decode_policy.0.lock().unwrap(), vec![true]);
        assert_eq!(r.decode.circuit_breaker().total_failures(), 0);
        let st = state.lock().unwrap();
        assert_eq!(st.plain_hits, 1);
        let sent = &st.plain_bodies[0];
        assert_eq!(sent["prompt_token_ids"], json!([4, 5]));
        assert_eq!(sent["kv_transfer_params"]["remote_dp_rank"], 3);
        assert_eq!(sent["kv_transfer_params"]["transfer_id"], "xfer-1");
    }

    /// An early-handoff P mock: answers NDJSON at once with the handoff on
    /// line 1, and reports the prefill's end (`ok`) on line 2 after `done_ms`.
    async fn early_prefill_mock(state: Shared, done_ms: u64, ok: bool) -> String {
        serve(axum::Router::new().route(
            "/v1/chat/completions",
            axum::routing::post(move |axum::Json(body): axum::Json<Value>| {
                let state = state.clone();
                async move {
                    state.lock().unwrap().prefill_bodies.push(body);
                    let (tx, rx) =
                        tokio::sync::mpsc::channel::<Result<bytes::Bytes, std::io::Error>>(2);
                    let handoff = json!({"kv_transfer_params": {
                        "do_remote_prefill": true, "do_remote_decode": false,
                        "chunked_transfer": true, "transfer_id": "xfer-1", "dp_rank": 3}});
                    let _ = tx.try_send(Ok(bytes::Bytes::from(format!("{handoff}\n"))));
                    tokio::spawn(async move {
                        tokio::time::sleep(Duration::from_millis(done_ms)).await;
                        state.lock().unwrap().prefill_replied = Some(Instant::now());
                        let done = json!({"atom_pd_prefill_done": {"ok": ok}});
                        let _ = tx.send(Ok(bytes::Bytes::from(format!("{done}\n")))).await;
                    });
                    let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
                    Response::builder()
                        .header(CONTENT_TYPE, "application/x-ndjson")
                        .header(ATOM_EARLY_HANDOFF_HEADER, "1")
                        .body(Body::from_stream(stream))
                        .unwrap()
                }
            }),
        ))
        .await
    }

    #[tokio::test]
    async fn late_kv_with_early_handoff_holds_prefill_load_until_line_two() {
        let state: Shared = Default::default();
        let p = early_prefill_mock(state.clone(), 400, true).await;
        let d = decode_mock(state.clone(), LateRoute::Serve).await;
        let router = atom_test_router(&p, true);
        let body = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}],
                          "prompt_token_ids": [1, 2]});
        let r = run_atom_pd(&router, &p, &d, body, LateKvRun::default()).await;
        assert_eq!(r.status, StatusCode::OK, "{}", r.out);
        // D got P's line 1 as its kv line and answered while P still prefills.
        let kv = &r.out["late"]["kv_transfer_params"];
        assert_eq!(kv["transfer_id"], "xfer-1");
        assert_eq!(kv["remote_dp_rank"], 3);
        assert_eq!(kv["chunked_transfer"], true);
        assert!(state.lock().unwrap().prefill_replied.is_none());
        // P stays charged until its line 2.
        assert_eq!(r.prefill.load(), 1);
        assert_eq!(r.decode.load(), 0);
        tokio::time::sleep(Duration::from_millis(800)).await;
        assert!(state.lock().unwrap().prefill_replied.is_some());
        r.assert_released();
        assert_eq!(r.prefill.circuit_breaker().total_failures(), 0);
    }

    #[tokio::test]
    async fn late_kv_fallback_keeps_an_early_prefill_running() {
        let state: Shared = Default::default();
        let p = early_prefill_mock(state.clone(), 400, true).await;
        let d = decode_mock(state.clone(), LateRoute::Missing).await;
        let router = atom_test_router(&p, true);
        let body = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}],
                          "prompt_token_ids": [4, 5]});
        let r = run_atom_pd(&router, &p, &d, body, LateKvRun::default()).await;
        assert_eq!(r.status, StatusCode::OK, "{}", r.out);
        {
            let st = state.lock().unwrap();
            // D's 404 did not hang up on P: the relay resent with P's handoff.
            assert_eq!(st.plain_hits, 1);
            let sent = &st.plain_bodies[0]["kv_transfer_params"];
            assert_eq!(sent["transfer_id"], "xfer-1");
            assert_eq!(sent["remote_dp_rank"], 3);
            assert!(st.prefill_replied.is_none());
        }
        assert_eq!(r.prefill.load(), 1);
        tokio::time::sleep(Duration::from_millis(800)).await;
        r.assert_released();
        assert_eq!(r.prefill.circuit_breaker().total_failures(), 0);
        assert_eq!(r.decode.circuit_breaker().total_failures(), 0);
    }

    #[tokio::test]
    async fn early_handoff_line_one_failure_is_recorded_as_a_prefill_failure() {
        // P answers 200 with the early-handoff header, then line 1 is malformed,
        // the body ends before any line, or the body fails: a 502, and one
        // failure (not a cancellation) in P's circuit breaker.
        for case in ["malformed", "eof", "cut"] {
            let p = serve(axum::Router::new().route(
                "/v1/chat/completions",
                axum::routing::post(move || async move {
                    let (tx, rx) =
                        tokio::sync::mpsc::channel::<Result<bytes::Bytes, std::io::Error>>(2);
                    match case {
                        "malformed" => {
                            let _ = tx.try_send(Ok(bytes::Bytes::from_static(b"not json\n")));
                        }
                        "cut" => {
                            let _ = tx.try_send(Err(std::io::Error::other("cut")));
                        }
                        _ => {}
                    }
                    drop(tx);
                    let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
                    Response::builder()
                        .header(CONTENT_TYPE, "application/x-ndjson")
                        .header(ATOM_EARLY_HANDOFF_HEADER, "1")
                        .body(Body::from_stream(stream))
                        .unwrap()
                }),
            ))
            .await;
            let router = atom_test_router(&p, false);
            let prefill = early_test_worker(
                &p,
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
            );
            let decode = early_test_worker("http://decode.invalid", WorkerType::Decode);
            let ctx = router
                .adapter
                .prepare_pair(prefill.as_ref(), decode.as_ref())
                .unwrap();
            let post = router
                .client
                .post(format!("{p}/v1/chat/completions"))
                .json(&json!({}));
            let guard = WorkerLoadGuard::new(prefill.clone(), None);
            let placement = ReservedPair {
                prefill: prefill.clone(),
                decode: decode.clone(),
                load: parking_lot::Mutex::new(None),
                canceled: tokio::sync::watch::channel(false).0,
            };
            let result = router
                .relay_prefill_kv(post, &placement, guard, None, &ctx, "req-1")
                .await;
            let response = match result {
                Ok(_) => panic!("{case}: a broken line 1 must fail the prefill"),
                Err(response) => response,
            };
            assert_eq!(response.status(), StatusCode::BAD_GATEWAY, "{case}");
            assert_eq!(prefill.circuit_breaker().total_failures(), 1, "{case}");
            assert_eq!(prefill.circuit_breaker().total_successes(), 0, "{case}");
            assert_eq!(prefill.load(), 0, "{case}");
        }
    }

    /// An early-handoff P whose body reports `ok` on line 2 after `done_ms`,
    /// then (`cut`) fails instead of ending cleanly.
    async fn early_prefill_body_mock(done_ms: u64, cut: bool) -> String {
        serve(axum::Router::new().route(
            "/v1/chat/completions",
            axum::routing::post(move || async move {
                let (tx, rx) =
                    tokio::sync::mpsc::channel::<Result<bytes::Bytes, std::io::Error>>(4);
                let _ = tx.try_send(Ok(bytes::Bytes::from_static(b"{\"handoff\":1}\n")));
                tokio::spawn(async move {
                    tokio::time::sleep(Duration::from_millis(done_ms)).await;
                    let done = json!({"atom_pd_prefill_done": {"ok": true}});
                    let _ = tx.send(Ok(bytes::Bytes::from(format!("{done}\n")))).await;
                    if cut {
                        tokio::time::sleep(Duration::from_millis(20)).await;
                        let _ = tx.send(Err(std::io::Error::other("cut"))).await;
                    }
                });
                let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
                Response::builder()
                    .header(CONTENT_TYPE, "application/x-ndjson")
                    .body(Body::from_stream(stream))
                    .unwrap()
            }),
        ))
        .await
    }

    /// A D that sends its headers only after `delay_ms`.
    async fn slow_decode_mock(delay_ms: u64) -> String {
        serve(axum::Router::new().route(
            "/v1/chat/completions",
            axum::routing::post(move || async move {
                tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                axum::Json(json!({"decoded": true}))
            }),
        ))
        .await
    }

    fn early_test_worker(url: &str, worker_type: WorkerType) -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(worker_type)
                .build(),
        )
    }

    /// Posts to the early-handoff P mock and reads its line 1: what is left
    /// is the wait for line 2 and P's load guard.
    async fn early_prefill_end(p_url: &str, prefill: &Arc<dyn Worker>) -> PrefillEnd {
        let policy: Arc<dyn crate::policies::LoadBalancingPolicy> =
            Arc::new(CompletionPolicy::default());
        let request = Client::new()
            .post(format!("{p_url}/v1/chat/completions"))
            .json(&json!({}));
        let guard = WorkerLoadGuard::new(prefill.clone(), None);
        let response = PDRouter::send(request, prefill.clone(), policy, None)
            .await
            .unwrap();
        let mut lines = response.into_lines();
        assert!(lines.next_json_line().await.unwrap().is_some());
        PrefillEnd {
            done: Box::pin(lines.prefill_done()),
            guard,
        }
    }

    fn slow_decode_send(
        d_url: &str,
        decode: &Arc<dyn Worker>,
    ) -> impl std::future::Future<Output = Result<WorkerResponse, reqwest::Error>> {
        let policy: Arc<dyn crate::policies::LoadBalancingPolicy> =
            Arc::new(CompletionPolicy::default());
        let request = Client::new()
            .post(format!("{d_url}/v1/chat/completions"))
            .json(&json!({}));
        PDRouter::send(request, decode.clone(), policy, None)
    }

    #[tokio::test]
    async fn early_prefill_body_failing_after_its_done_line_is_a_prefill_error() {
        // P reports ok, then its body fails, all before D's headers: that is
        // a failed prefill (502 prefill_error), not a success to wait D out.
        let p_url = early_prefill_body_mock(30, true).await;
        let d_url = slow_decode_mock(1500).await;
        let prefill = early_test_worker(
            &p_url,
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        );
        let decode = early_test_worker(&d_url, WorkerType::Decode);
        let end = early_prefill_end(&p_url, &prefill).await;
        let started = Instant::now();
        let result = PDRouter::send_decode_during_early_prefill(
            slow_decode_send(&d_url, &decode),
            end,
            &p_url,
            "rid",
        )
        .await;
        let Err(response) = result else {
            panic!("a P body that fails after its done line must answer 502");
        };
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        assert!(started.elapsed() < Duration::from_millis(1000));
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        assert!(String::from_utf8_lossy(&bytes).contains("prefill_error"));
        assert_eq!(prefill.load(), 0);
        assert_eq!(prefill.circuit_breaker().total_failures(), 1);
    }

    #[tokio::test]
    async fn early_prefill_success_releases_its_load_before_decode_answers() {
        // P completes successfully long before D's headers: P's load guard
        // goes at P's end, not at D's answer.
        let p_url = early_prefill_body_mock(30, false).await;
        let d_url = slow_decode_mock(600).await;
        let prefill = early_test_worker(
            &p_url,
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        );
        let decode = early_test_worker(&d_url, WorkerType::Decode);
        let end = early_prefill_end(&p_url, &prefill).await;
        assert_eq!(prefill.load(), 1);
        let (result, load_while_d_runs) = tokio::join!(
            PDRouter::send_decode_during_early_prefill(
                slow_decode_send(&d_url, &decode),
                end,
                &p_url,
                "rid",
            ),
            async {
                tokio::time::sleep(Duration::from_millis(300)).await;
                prefill.load()
            }
        );
        assert_eq!(load_while_d_runs, 0, "P stayed charged until D answered");
        let Ok((Ok(response), None)) = result else {
            panic!("D's answer must come back with P's end already consumed");
        };
        assert!(response.status().is_success());
        assert_eq!(prefill.circuit_breaker().total_failures(), 0);
    }

    #[tokio::test]
    async fn late_kv_forwards_headers_and_worker_key() {
        for late in [LateRoute::Serve, LateRoute::Missing] {
            let state: Shared = Default::default();
            let p = prefill_mock(state.clone(), 10, StatusCode::OK).await;
            let d = decode_mock(state.clone(), late).await;
            let router = atom_test_router(&p, true);
            let mut headers = HeaderMap::new();
            headers.insert("x-request-id", HeaderValue::from_static("rid-7"));
            headers.insert("authorization", HeaderValue::from_static("Bearer client"));
            let run = LateKvRun {
                headers: Some(headers),
                decode_api_key: Some("dkey"),
                ..Default::default()
            };
            let body = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
            let r = run_atom_pd(&router, &p, &d, body, run).await;
            assert_eq!(r.status, StatusCode::OK, "{}", r.out);
            let st = state.lock().unwrap();
            // The late request (Serve) or the fallback relay (Missing).
            assert_eq!(st.decode_headers.len(), 1);
            let sent = &st.decode_headers[0];
            assert_eq!(sent["authorization"], "Bearer dkey");
            assert_eq!(sent["x-request-id"], "rid-7");
        }
    }

    #[tokio::test]
    async fn late_kv_off_keeps_the_serial_relay() {
        let state: Shared = Default::default();
        let p = prefill_mock(state.clone(), 20, StatusCode::OK).await;
        let d = decode_mock(state.clone(), LateRoute::Serve).await;
        let router = atom_test_router(&p, false);
        let body = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}],
                          "prompt_token_ids": [4, 5]});
        let r = run_atom_pd(&router, &p, &d, body, LateKvRun::default()).await;
        assert_eq!(r.status, StatusCode::OK, "{}", r.out);
        let st = state.lock().unwrap();
        assert_eq!((st.late_hits, st.plain_hits), (0, 1));
        // Unchanged default: P is asked to echo and the router carries the ids.
        assert_eq!(st.prefill_bodies[0]["return_token_ids"], true);
        assert_eq!(
            st.plain_bodies[0]["kv_transfer_params"]["prompt_token_ids"],
            json!([7, 8, 9])
        );
    }

    pub(super) fn create_test_pd_router() -> PDRouter {
        let worker_registry = Arc::new(WorkerRegistry::new());
        let policy_registry =
            Arc::new(PolicyRegistry::new(crate::config::PolicyConfig::RoundRobin));

        let policies = Arc::new(PolicyRegistryAdapter::new(policy_registry.clone()));
        let planner: Arc<dyn PdPlanner> = Arc::new(DefaultPlanner::new(
            Arc::new(WorkerRegistryAdapter::new(worker_registry.clone())),
            policies.clone(),
        ));
        let adapter: Arc<dyn BackendAdapter> = Arc::new(SglangAdapter);

        PDRouter {
            worker_registry,
            policy_registry,
            client: Client::new(),
            retry_config: RetryConfig::default(),
            backend: BackendType::Sglang,
            atom_pd_rank_mapping_policy: AtomPdRankMappingPolicy::None,
            planner,
            policies,
            adapter,
            encode_timeout: Duration::from_secs(1),
            store_owners: None,
            atom_pd_concurrent: false,
        }
    }

    fn create_test_worker(url: String, worker_type: WorkerType, healthy: bool) -> Box<dyn Worker> {
        let worker = BasicWorkerBuilder::new(url)
            .worker_type(worker_type)
            .build();
        worker.set_healthy(healthy);
        Box::new(worker)
    }

    fn create_test_dp_worker(
        base_url: &str,
        dp_rank: usize,
        dp_size: usize,
        worker_type: WorkerType,
        healthy: bool,
    ) -> Arc<dyn Worker> {
        let worker = DPAwareWorkerBuilder::new_with_type(
            base_url.to_string(),
            dp_rank,
            dp_size,
            worker_type,
        )
        .build();
        worker.set_healthy(healthy);
        Arc::new(worker)
    }

    #[test]
    fn test_atom_pd_rank_mapping_none_keeps_prefill_rank() {
        let mut router = create_test_pd_router();
        router.backend = BackendType::Atom;
        router.atom_pd_rank_mapping_policy = AtomPdRankMappingPolicy::None;

        let prefill = create_test_dp_worker(
            "http://prefill",
            2,
            8,
            WorkerType::Prefill {
                bootstrap_port: None,
            },
            true,
        );
        let decode = create_test_dp_worker("http://decode", 5, 8, WorkerType::Decode, true);

        let mapped = router.apply_atom_pd_rank_mapping_policy(prefill.clone(), &decode);
        assert_eq!(mapped.url(), prefill.url());
        assert_eq!(mapped.dp_rank(), Some(2));
    }

    #[test]
    fn test_atom_pd_rank_mapping_idx2idx_maps_prefill_to_decode_rank() {
        let mut router = create_test_pd_router();
        router.backend = BackendType::Atom;
        router.atom_pd_rank_mapping_policy = AtomPdRankMappingPolicy::Idx2Idx;

        let prefill_rank_2 = create_test_dp_worker(
            "http://prefill",
            2,
            8,
            WorkerType::Prefill {
                bootstrap_port: None,
            },
            true,
        );
        let prefill_rank_5 = create_test_dp_worker(
            "http://prefill",
            5,
            8,
            WorkerType::Prefill {
                bootstrap_port: None,
            },
            true,
        );
        let decode_rank_5 = create_test_dp_worker("http://decode", 5, 8, WorkerType::Decode, true);

        router.worker_registry.register(prefill_rank_2.clone());
        router.worker_registry.register(prefill_rank_5.clone());

        let pair = router
            .reserve_pair(
                PlacementPlan::Pair {
                    prefill: prefill_rank_2.clone(),
                    decode: decode_rank_5.clone(),
                    prefill_policy: "round_robin",
                    decode_policy: "round_robin",
                    prefill_tokens: 7,
                },
                None,
            )
            .unwrap();
        assert_eq!(pair.prefill.url(), "http://prefill@5");
        assert_eq!(pair.prefill.dp_rank(), Some(5));
        assert_eq!(
            (prefill_rank_2.load(), prefill_rank_2.prefill_tokens()),
            (0, 0)
        );
        assert_eq!((prefill_rank_5.load(), decode_rank_5.load()), (1, 1));
        // The prefill charge lands on the rank the request runs on.
        assert_eq!(prefill_rank_5.prefill_tokens(), 7);
        let execution = pair.clone();
        drop(pair);
        assert_eq!((prefill_rank_5.load(), decode_rank_5.load()), (1, 1));
        drop(execution);
        assert_eq!((prefill_rank_5.load(), decode_rank_5.load()), (0, 0));
        assert_eq!(prefill_rank_5.prefill_tokens(), 0);
    }

    #[tokio::test]
    async fn test_session_worker_change_follows_the_mapped_prefill_rank() {
        use crate::policies::{LoadBalancingPolicy, SelectWorkerInfo, SessionAffinityPolicy};

        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let mut router = create_test_pd_router();
        router.backend = BackendType::Atom;
        router.atom_pd_rank_mapping_policy = AtomPdRankMappingPolicy::Idx2Idx;
        let prefill_policy: Arc<dyn LoadBalancingPolicy> =
            Arc::new(SessionAffinityPolicy::dp_sticky());
        router
            .policy_registry
            .set_prefill_policy(prefill_policy.clone());
        let prefill: Vec<_> = [2, 5]
            .into_iter()
            .map(|rank| {
                let worker = create_test_dp_worker(
                    "http://prefill",
                    rank,
                    8,
                    WorkerType::Prefill {
                        bootstrap_port: None,
                    },
                    true,
                );
                router.worker_registry.register(worker.clone());
                worker
            })
            .collect();
        let mut headers = HeaderMap::new();
        headers.insert("x-session-id", HeaderValue::from_static("session-1"));
        let info = SelectWorkerInfo {
            headers: Some(&headers),
            ..Default::default()
        };
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            axum::serve(listener, axum::Router::new().fallback(|| async { "{}" }))
                .await
                .unwrap();
        });
        let changes = || -> Vec<String> {
            handle
                .render()
                .lines()
                .filter(|line| line.starts_with("mesh_session_worker_change_total{"))
                .map(str::to_owned)
                .collect()
        };

        // The session stays pinned to prefill rank 2; idx2idx runs it on the decode rank.
        for decode_rank in [5, 5, 2] {
            let (selected, _) = prefill_policy.select_with_decision(&prefill, &info).await;
            assert_eq!(selected, Some(0));
            let decode =
                create_test_dp_worker("http://decode", decode_rank, 8, WorkerType::Decode, true);
            let pair = router
                .reserve_pair(
                    PlacementPlan::Pair {
                        prefill: prefill[0].clone(),
                        decode,
                        prefill_policy: "dp_sticky",
                        decode_policy: "round_robin",
                        prefill_tokens: 0,
                    },
                    Some(&headers),
                )
                .unwrap();
            assert_eq!(pair.prefill.dp_rank(), Some(decode_rank));
            assert!(changes().is_empty(), "a reservation sends nothing");
            router
                .send_worker(
                    router.client.get(&url),
                    pair.prefill.clone(),
                    Some(&headers),
                )
                .await
                .unwrap()
                .drain()
                .await
                .unwrap();
        }

        assert_eq!(
            changes(),
            [r#"mesh_session_worker_change_total{pool="prefill",reason="rank_mapping"} 1"#]
        );
        server.abort();
    }

    #[tokio::test]
    async fn test_a_transport_error_releases_the_session_binding() {
        use crate::policies::{LoadBalancingPolicy, SelectWorkerInfo, SessionAffinityPolicy};

        let closed = {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            format!("http://{}", listener.local_addr().unwrap())
        };
        let router = create_test_pd_router();
        let decode_policy: Arc<dyn LoadBalancingPolicy> =
            Arc::new(SessionAffinityPolicy::dp_sticky());
        router
            .policy_registry
            .set_decode_policy(decode_policy.clone());
        let decode: Vec<_> = [0, 1]
            .into_iter()
            .map(|rank| create_test_dp_worker("http://decode", rank, 2, WorkerType::Decode, true))
            .collect();
        let mut headers = HeaderMap::new();
        headers.insert("x-session-id", HeaderValue::from_static("session-1"));
        let info = SelectWorkerInfo {
            headers: Some(&headers),
            ..Default::default()
        };

        let (selected, _) = decode_policy.select_with_decision(&decode, &info).await;
        assert_eq!(selected, Some(0));
        let result = router
            .send_worker(
                router.client.get(&closed),
                decode[0].clone(),
                Some(&headers),
            )
            .await;
        assert!(result.is_err());
        let (selected, decision) = decode_policy.select_with_decision(&decode, &info).await;
        assert_eq!((selected, decision.branch), (Some(1), "rebind"));
    }

    #[tokio::test]
    async fn test_idx2idx_prefill_failure_releases_the_decode_binding() {
        use crate::policies::{LoadBalancingPolicy, SelectWorkerInfo, SessionAffinityPolicy};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            let failing = || async { (StatusCode::SERVICE_UNAVAILABLE, "{}") };
            axum::serve(listener, axum::Router::new().fallback(failing))
                .await
                .unwrap();
        });
        let decode: Vec<_> = [0, 1]
            .into_iter()
            .map(|rank| create_test_dp_worker("http://decode", rank, 2, WorkerType::Decode, true))
            .collect();
        let mut headers = HeaderMap::new();
        headers.insert("x-session-id", HeaderValue::from_static("session-1"));
        let info = SelectWorkerInfo {
            headers: Some(&headers),
            ..Default::default()
        };

        for (mapping, released) in [
            (AtomPdRankMappingPolicy::Idx2Idx, true),
            (AtomPdRankMappingPolicy::None, false),
        ] {
            let mut router = create_test_pd_router();
            router.backend = BackendType::Atom;
            router.atom_pd_rank_mapping_policy = mapping;
            let decode_policy: Arc<dyn LoadBalancingPolicy> =
                Arc::new(SessionAffinityPolicy::dp_sticky());
            router
                .policy_registry
                .set_decode_policy(decode_policy.clone());
            let (selected, _) = decode_policy.select_with_decision(&decode, &info).await;
            assert_eq!(selected, Some(0));

            // The prefill runs on decode's rank 0 and fails.
            let prefill = create_test_dp_worker(
                "http://prefill",
                0,
                2,
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
                true,
            );
            let pair = router
                .reserve_pair(
                    PlacementPlan::Pair {
                        prefill,
                        decode: decode[0].clone(),
                        prefill_policy: "round_robin",
                        decode_policy: "dp_sticky",
                        prefill_tokens: 0,
                    },
                    Some(&headers),
                )
                .unwrap();
            let response = router
                .send_prefill(router.client.get(&url), &pair, Some(&headers))
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
            drop(response);

            let (selected, decision) = decode_policy.select_with_decision(&decode, &info).await;
            let expected = if released {
                (Some(1), "rebind")
            } else {
                (Some(0), "hit")
            };
            assert_eq!((selected, decision.branch), expected, "{mapping:?}");
        }
        server.abort();
    }

    #[test]
    fn test_worker_load_metrics() {
        let prefill_worker: Arc<dyn Worker> = Arc::from(create_test_worker(
            "http://prefill".to_string(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
            true,
        ));
        let decode_worker: Arc<dyn Worker> = Arc::from(create_test_worker(
            "http://decode".to_string(),
            WorkerType::Decode,
            true,
        ));

        let _prefill_guard = WorkerLoadGuard::new(prefill_worker.clone(), None);
        let _decode_guard = WorkerLoadGuard::new(decode_worker.clone(), None);

        assert_eq!(prefill_worker.load(), 1);
        assert_eq!(decode_worker.load(), 1);

        drop(_prefill_guard);
        drop(_decode_guard);

        assert_eq!(prefill_worker.load(), 0);
        assert_eq!(decode_worker.load(), 0);
    }

    #[tokio::test]
    async fn test_streaming_load_tracking() {
        use futures_util::StreamExt;
        use tokio::time::{sleep, Duration};

        let router = create_test_pd_router();

        let prefill_worker = create_test_worker(
            "http://prefill".to_string(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
            true,
        );
        let decode_worker =
            create_test_worker("http://decode".to_string(), WorkerType::Decode, true);

        router.worker_registry.register(Arc::from(prefill_worker));
        router.worker_registry.register(Arc::from(decode_worker));

        let prefill_workers = router.worker_registry.get_prefill_workers();
        let decode_workers = router.worker_registry.get_decode_workers();

        let prefill_ref = prefill_workers[0].clone();
        let decode_ref = decode_workers[0].clone();

        assert_eq!(prefill_ref.load(), 0);
        assert_eq!(decode_ref.load(), 0);

        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        let stream = tokio_stream::wrappers::UnboundedReceiverStream::new(rx);

        {
            let response = router.create_streaming_response(
                stream.map(Ok),
                StatusCode::OK,
                None,
                false,
                None,
                None,
                WorkerLoadGuard::new(decode_ref.clone(), None),
            );

            // Only D remains loaded after P has completed.
            assert_eq!(prefill_ref.load(), 0);
            assert_eq!(decode_ref.load(), 1);

            tx.send(bytes::Bytes::from("test data")).unwrap();

            sleep(Duration::from_millis(10)).await;

            // Load still 1 while response body exists
            assert_eq!(prefill_ref.load(), 0);
            assert_eq!(decode_ref.load(), 1);

            drop(tx);

            // Response (and its body with guards) dropped here
            drop(response);
        }

        // Guards dropped when response dropped
        assert_eq!(prefill_ref.load(), 0);
        assert_eq!(decode_ref.load(), 0);
    }

    // --- get_chat_batch_size / get_generate_batch_size ---

    #[test]
    fn test_get_chat_batch_size_none() {
        let req: ChatCompletionRequest = serde_json::from_str(
            r#"{"model": "test", "messages": [{"role": "user", "content": "hi"}]}"#,
        )
        .unwrap();
        assert_eq!(req.metadata().batch_size, None);
    }

    #[test]
    fn test_get_chat_batch_size_n_1() {
        let req: ChatCompletionRequest = serde_json::from_str(
            r#"{"model": "test", "messages": [{"role": "user", "content": "hi"}], "n": 1}"#,
        )
        .unwrap();
        assert_eq!(req.metadata().batch_size, None);
    }

    #[test]
    fn test_get_chat_batch_size_n_4() {
        let req: ChatCompletionRequest = serde_json::from_str(
            r#"{"model": "test", "messages": [{"role": "user", "content": "hi"}], "n": 4}"#,
        )
        .unwrap();
        assert_eq!(req.metadata().batch_size, Some(4));
    }

    // --- merge_logprobs_in_json ---

    #[test]
    fn test_merge_logprobs_basic() {
        let prefill_json = json!({
            "meta_info": {
                "input_token_logprobs": [1.0, 2.0, 3.0]
            }
        });
        let mut decode_json = json!({
            "meta_info": {
                "input_token_logprobs": [4.0, 5.0]
            }
        });

        let result = PDRouter::merge_logprobs_in_json(&prefill_json, &mut decode_json);
        assert!(result);

        let merged = decode_json["meta_info"]["input_token_logprobs"]
            .as_array()
            .unwrap();
        assert_eq!(merged.len(), 5);
        assert_eq!(merged[0], 1.0);
        assert_eq!(merged[4], 5.0);
    }

    #[test]
    fn test_merge_logprobs_no_meta_info() {
        let prefill_json = json!({"text": "hello"});
        let mut decode_json = json!({"text": "world"});
        assert!(!PDRouter::merge_logprobs_in_json(
            &prefill_json,
            &mut decode_json
        ));
    }

    #[test]
    fn test_merge_logprobs_empty_prefill() {
        let prefill_json = json!({
            "meta_info": {
                "input_token_logprobs": []
            }
        });
        let mut decode_json = json!({
            "meta_info": {
                "input_token_logprobs": [1.0, 2.0]
            }
        });

        let result = PDRouter::merge_logprobs_in_json(&prefill_json, &mut decode_json);
        assert!(result);
        let merged = decode_json["meta_info"]["input_token_logprobs"]
            .as_array()
            .unwrap();
        assert_eq!(merged.len(), 2);
    }

    // --- merge_streaming_logprobs ---

    #[test]
    fn test_merge_streaming_logprobs_non_data_chunk() {
        let result = PDRouter::merge_streaming_logprobs(None, b"event: heartbeat\n");
        assert!(result.is_err());
    }

    #[test]
    fn test_merge_streaming_logprobs_done_chunk() {
        let result = PDRouter::merge_streaming_logprobs(None, b"data: [DONE]\n\n");
        assert!(result.is_err());
    }

    #[test]
    fn test_merge_streaming_logprobs_no_prefill() {
        let chunk = b"data: {\"meta_info\":{\"input_token_logprobs\":[1.0]}}\n\n";
        let result = PDRouter::merge_streaming_logprobs(None, chunk);
        assert!(result.is_ok());
    }

    #[test]
    fn test_merge_streaming_logprobs_with_prefill() {
        let prefill_logprobs = json!([0.1, 0.2]);
        let chunk = b"data: {\"meta_info\":{\"input_token_logprobs\":[0.3]}}\n\n";
        let result = PDRouter::merge_streaming_logprobs(Some(prefill_logprobs), chunk);
        assert!(result.is_ok());
        let bytes = result.unwrap();
        let s = std::str::from_utf8(&bytes).unwrap();
        assert!(s.starts_with("data: "));
        let json_str = s.trim_start_matches("data: ").trim();
        let parsed: Value = serde_json::from_str(json_str).unwrap();
        let logprobs = parsed["meta_info"]["input_token_logprobs"]
            .as_array()
            .unwrap();
        assert_eq!(logprobs.len(), 3); // 2 prefill + 1 decode
    }

    // --- policies_need_request_text ---

    #[test]
    fn test_policies_need_request_text_default() {
        let router = create_test_pd_router();
        // Default RoundRobin doesn't need request text
        assert!(!router.policies_need_request_text());
    }

    #[test]
    fn test_policies_need_request_text_cache_aware() {
        let router = create_test_pd_router();
        router
            .policy_registry
            .set_prefill_policy(Arc::new(crate::policies::CacheAwarePolicy::new()));
        assert!(router.policies_need_request_text());
    }

    #[test]
    fn test_handle_serialization_error() {
        let response = PDRouter::handle_serialization_error("bad json");
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    }

    // --- router_type ---

    #[test]
    fn test_router_type() {
        let router = create_test_pd_router();
        assert_eq!(router.router_type(), "pd");
    }

    #[test]
    fn test_pd_request_context_headers_arc_shared_across_retries() {
        let mut headers = HeaderMap::new();
        headers.insert("x-trace", HeaderValue::from_static("abc"));
        let context = PDRequestContext {
            route: "/v1/chat/completions",
            batch_size: None,
            is_stream: false,
            return_logprob: false,
            request_text: None,
            tokens: None,
            media_count: 0,
            model_id: Some("m"),
            headers: Some(Arc::new(headers)),
        };

        let attempt_1 = context.clone();
        let attempt_2 = context.clone();

        let original = context.headers.as_ref().expect("headers set");
        let a1 = attempt_1.headers.as_ref().expect("headers set");
        let a2 = attempt_2.headers.as_ref().expect("headers set");
        assert!(Arc::ptr_eq(original, a1));
        assert!(Arc::ptr_eq(original, a2));
        assert_eq!(Arc::strong_count(original), 3);
    }

    #[test]
    fn test_upstream_status_preserved_for_4xx_5xx() {
        for status in [
            StatusCode::UNAUTHORIZED,
            StatusCode::UNPROCESSABLE_ENTITY,
            StatusCode::TOO_MANY_REQUESTS,
            StatusCode::SERVICE_UNAVAILABLE,
            StatusCode::GATEWAY_TIMEOUT,
        ] {
            let response = error::create_error(status, "decode_error", "upstream rejected");
            assert_eq!(
                response.status(),
                status,
                "upstream status {} must pass through unchanged",
                status
            );
        }
    }
}
