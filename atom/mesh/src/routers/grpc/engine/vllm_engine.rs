// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! vLLM engine gRPC client (`vllm serve --grpc`, smg-grpc-servicer), over the
//! protocol generated from `proto/smg/vllm_engine.proto` (smg-grpc-client
//! 1.17.0's; see `build.rs`). The generated types are the ones
//! `smg_grpc_client::vllm_proto` 1.17.0 exports, so a later move to that crate
//! only swaps this module's `proto`.
//!
//! The protocol is additive over the one smg-grpc-client 1.0.0 spoke: it adds
//! `GenerateRequest.kv_transfer_params_json` (8), `data_parallel_rank` (9) and
//! `GenerateComplete.kv_transfer_params_json` (12), which vLLM P/D needs. An
//! older servicer ignores the fields it does not know.
//!
//! The client mirrors smg-grpc-client's `VllmEngineClient`: a generate stream
//! that aborts its request on the worker when dropped before `mark_completed`,
//! over channels with smg-grpc-client 1.17.0's transport profile
//! ([`configured_endpoint`]; 1.0.0's turned the windows back to 64 KiB, see
//! there). Unlike smg's, it spreads its calls over a few connections per
//! worker ([`connections_per_worker`]), so one connection going away fails
//! only the calls on it.

use std::{
    future::Future,
    pin::Pin,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, OnceLock,
    },
    task::{Context, Poll},
    time::Duration,
};

use tonic::{
    transport::{Channel, Endpoint},
    Request, Streaming,
};
use tracing::{debug, warn};

#[allow(clippy::all, unused_qualifications, missing_docs)]
mod generated {
    include!(concat!(env!("OUT_DIR"), "/smg_vllm.rs"));
}

/// `smg.grpc.common`, the messages it shares with the other smg engine protocols.
pub use generated::smg::grpc::common as common_proto;
/// `vllm.grpc.engine`, the vLLM engine protocol.
pub use generated::vllm::grpc::engine as proto;

type BoxError = Box<dyn std::error::Error + Send + Sync>;

/// How long the abort a dropped stream sends may take: it runs in a detached
/// task no caller waits on, so a wedged worker must not pile them up.
const ABORT_RPC_DEADLINE: Duration = Duration::from_secs(10);

/// A generate stream that sends `Abort` for its request when dropped before
/// [`mark_completed`](Self::mark_completed) (client gone, the other P/D leg
/// failed, early return), so the worker does not keep generating.
pub struct AbortOnDropStream {
    inner: Streaming<proto::GenerateResponse>,
    request_id: String,
    client: VllmEngineClient,
    completed: Arc<AtomicBool>,
}

impl AbortOnDropStream {
    pub fn new(
        inner: Streaming<proto::GenerateResponse>,
        request_id: String,
        client: VllmEngineClient,
    ) -> Self {
        Self {
            inner,
            request_id,
            client,
            completed: Arc::new(AtomicBool::new(false)),
        }
    }

    /// The request finished: dropping the stream sends no abort.
    pub fn mark_completed(&self) {
        self.completed.store(true, Ordering::Release);
    }
}

impl Drop for AbortOnDropStream {
    fn drop(&mut self) {
        if self
            .completed
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        self.client
            .spawn_abort(std::mem::take(&mut self.request_id), "Stream dropped");
    }
}

impl futures::Stream for AbortOnDropStream {
    type Item = Result<proto::GenerateResponse, tonic::Status>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        Pin::new(&mut self.inner).poll_next(cx)
    }
}

/// A dial's ceiling (smg-grpc-client 1.17.0's `DEFAULT_CONNECT_TIMEOUT`):
/// tonic sets none, and a dial to a black-holed peer otherwise waits for the
/// kernel's SYN retries (about 127 s).
pub const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

/// HTTP/2 keepalive as smg-grpc-client 1.17.0: a ping every 30 s, answered
/// within 10 s. A grpc-core server strikes pings closer than its minimum
/// interval and answers the second strike with GOAWAY `too_many_pings`.
const KEEPALIVE_INTERVAL: Duration = Duration::from_secs(30);
const KEEPALIVE_TIMEOUT: Duration = Duration::from_secs(10);
const TCP_KEEPALIVE: Duration = Duration::from_secs(60);

/// HTTP/2 receive window per stream (one call), smg-grpc-client 1.17.0's.
/// It caps what h2 buffers of a reply the router has not read yet; beyond
/// it, flow control pauses the worker's stream.
pub const STREAM_WINDOW: u32 = 256 * 1024;

/// HTTP/2 receive window per connection, smg-grpc-client 1.17.0's.
///
/// h2 (from 0.4.16) charges every buffered, unread DATA frame under 256 bytes
/// against one budget per connection, `max(connection window / 2, 25_600)`
/// bytes, and closes the connection with `GOAWAY ENHANCE_YOUR_CALM
/// too_many_data_frames` when it runs out, failing every call on it. A
/// streamed token chunk is a few dozen bytes, and every decode stream to a
/// worker shares the connection. Each stream is capped at
/// [`STREAM_WINDOW`], so this window does not bound memory; it sizes the
/// budget.
pub const CONNECTION_WINDOW: u32 = 512 * 1024 * 1024;

// A stream window packed with 1-byte DATA frames costs `STREAM_WINDOW * 255`
// budget units: leave room for four, as smg-grpc-client 1.17.0 does.
const _: () = assert!((STREAM_WINDOW as usize) * 255 * 4 <= (CONNECTION_WINDOW as usize) / 2);

/// The connections a [`VllmEngineClient`] opens to its worker, unless
/// `ATOMESH_VLLM_GRPC_CONNECTIONS` (1..=64) says otherwise.
pub const DEFAULT_CONNECTIONS_PER_WORKER: usize = 4;

/// The connections a [`VllmEngineClient`] opens to its worker: calls go to
/// them in turn, so a connection that goes away (a GOAWAY of either side, a
/// reset) fails only its share of the calls in flight, and each connection's
/// small-frame budget is shared by fewer streams.
pub fn connections_per_worker() -> usize {
    static CONNECTIONS: OnceLock<usize> = OnceLock::new();
    *CONNECTIONS.get_or_init(|| {
        parse_connections(
            std::env::var("ATOMESH_VLLM_GRPC_CONNECTIONS")
                .ok()
                .as_deref(),
        )
    })
}

fn parse_connections(value: Option<&str>) -> usize {
    match value.map(str::trim).filter(|v| !v.is_empty()) {
        None => DEFAULT_CONNECTIONS_PER_WORKER,
        Some(v) => match v.parse::<usize>() {
            Ok(n @ 1..=64) => n,
            _ => {
                warn!(
                    "ATOMESH_VLLM_GRPC_CONNECTIONS={v:?} is not in 1..=64; using {}",
                    DEFAULT_CONNECTIONS_PER_WORKER
                );
                DEFAULT_CONNECTIONS_PER_WORKER
            }
        },
    }
}

/// `endpoint` (`grpc://`, `grpcs://`, `http://` or `https://`) with
/// smg-grpc-client 1.17.0's transport profile: the one channel profile of the
/// vLLM and the ATOM gRPC clients (`atom::AtomClient::connect`).
///
/// tonic applies `http2_adaptive_window` after the window setters, and hyper
/// resets both windows to 65,535 when it is on: smg-grpc-client 1.0.0's
/// `adaptive_window(true)` beside 16/32 MiB windows left the connection at
/// 64 KiB, an h2 small-frame budget of about 32 KiB, and every stream to a
/// worker shared it. Hence adaptive windows off, and the windows above.
pub fn configured_endpoint(endpoint: &str) -> Result<Endpoint, tonic::transport::Error> {
    let http_endpoint = match endpoint.split_once("://") {
        Some(("grpc", rest)) => format!("http://{rest}"),
        Some(("grpcs", rest)) => format!("https://{rest}"),
        _ => endpoint.to_string(),
    };
    Ok(Endpoint::from_shared(http_endpoint)?
        .connect_timeout(CONNECT_TIMEOUT)
        .http2_keep_alive_interval(KEEPALIVE_INTERVAL)
        .keep_alive_timeout(KEEPALIVE_TIMEOUT)
        .keep_alive_while_idle(true)
        .tcp_keepalive(Some(TCP_KEEPALIVE))
        .tcp_nodelay(true)
        .http2_adaptive_window(false)
        .initial_stream_window_size(Some(STREAM_WINDOW))
        .initial_connection_window_size(Some(CONNECTION_WINDOW)))
}

/// Whether `status` is a failure of the connection under the call (a GOAWAY,
/// a reset, an I/O error), not an answer the worker gave. tonic builds such a
/// status from the transport's error and keeps it as the status's source
/// (hyper's error over h2's, or tonic's transport error); a status the worker
/// answered with, read from its trailers, has none. The code cannot tell them
/// apart: tonic reads `ENHANCE_YOUR_CALM` as `RESOURCE_EXHAUSTED`.
pub fn is_transport_failure(status: &tonic::Status) -> bool {
    std::error::Error::source(status).is_some()
}

/// Whether the call behind `status` never reached the worker: the channel
/// could not open a connection to it (refused, unreachable, or past the
/// connect timeout), so no request went out. tonic's connector reports every
/// such failure as a [`tonic::ConnectError`], which stays in the status's
/// source chain. A call that failed on an open connection may have reached
/// the worker, and is not one.
pub fn never_reached_worker(status: &tonic::Status) -> bool {
    let mut source = std::error::Error::source(status);
    while let Some(error) = source {
        if error.is::<tonic::ConnectError>() {
            return true;
        }
        source = error.source();
    }
    false
}

/// gRPC client of one vLLM engine server, over
/// [`connections_per_worker`] connections.
#[derive(Clone)]
pub struct VllmEngineClient {
    clients: Arc<[proto::vllm_engine_client::VllmEngineClient<Channel>]>,
    next: Arc<AtomicUsize>,
}

impl VllmEngineClient {
    /// Connect to `endpoint` (`grpc://host:port` or `http://host:port`) with
    /// [`connections_per_worker`] connections.
    pub async fn connect(endpoint: &str) -> Result<Self, BoxError> {
        Self::connect_with(endpoint, connections_per_worker()).await
    }

    /// Connect to `endpoint` with `connections` connections (at least one).
    pub async fn connect_with(endpoint: &str, connections: usize) -> Result<Self, BoxError> {
        debug!(
            "Connecting to vLLM gRPC server at {} ({} connections)",
            endpoint, connections
        );
        let endpoint = configured_endpoint(endpoint)?;
        // Each `connect` of an endpoint is its own connection. The first is
        // dialled now, so an unreachable worker fails here; the others when
        // their first call goes out.
        let mut channels = vec![endpoint.connect().await?];
        channels.extend((1..connections.max(1)).map(|_| endpoint.connect_lazy()));
        Ok(Self::from_channels(channels))
    }

    /// A client over `channels` (at least one), each call on the next in turn.
    pub fn from_channels(channels: Vec<Channel>) -> Self {
        assert!(!channels.is_empty(), "a vLLM client needs a channel");
        Self {
            clients: channels
                .into_iter()
                .map(proto::vllm_engine_client::VllmEngineClient::new)
                .collect(),
            next: Arc::default(),
        }
    }

    /// How many connections the client spreads its calls over.
    pub fn connections(&self) -> usize {
        self.clients.len()
    }

    /// The client of the connection the next call goes to.
    fn pick(&self) -> proto::vllm_engine_client::VllmEngineClient<Channel> {
        let i = self.next.fetch_add(1, Ordering::Relaxed) % self.clients.len();
        self.clients[i].clone()
    }

    /// Send `req`. The future owns everything it needs, so it can outlive
    /// `self` (the P/D dispatch holds a leg's call while it waits on the
    /// other). It resolves when the worker sends its response headers: a
    /// Python servicer sends them with the first message, so a non-streaming
    /// request resolves with its result and an error status arrives here.
    pub fn generate(
        &self,
        req: proto::GenerateRequest,
    ) -> impl Future<Output = Result<AbortOnDropStream, tonic::Status>> + Send + 'static {
        let this = self.clone();
        async move {
            let request_id = req.request_id.clone();
            let mut client = this.pick();
            let response = client.generate(Request::new(req)).await?;
            Ok(AbortOnDropStream::new(
                response.into_inner(),
                request_id,
                this,
            ))
        }
    }

    pub async fn health_check(&self) -> Result<proto::HealthCheckResponse, BoxError> {
        let mut client = self.pick();
        let response = client
            .health_check(Request::new(proto::HealthCheckRequest {}))
            .await?;
        Ok(response.into_inner())
    }

    pub async fn get_model_info(&self) -> Result<proto::GetModelInfoResponse, BoxError> {
        let mut client = self.pick();
        let response = client
            .get_model_info(Request::new(proto::GetModelInfoRequest {}))
            .await?;
        Ok(response.into_inner())
    }

    pub async fn get_server_info(&self) -> Result<proto::GetServerInfoResponse, BoxError> {
        let mut client = self.pick();
        let response = client
            .get_server_info(Request::new(proto::GetServerInfoRequest {}))
            .await?;
        Ok(response.into_inner())
    }

    /// Abort `request_id` on the worker.
    pub async fn abort_request(&self, request_id: String) -> Result<(), tonic::Status> {
        debug!("Sending abort request for {}", request_id);
        let mut client = self.pick();
        client
            .abort(Request::new(proto::AbortRequest {
                request_ids: vec![request_id],
            }))
            .await?;
        Ok(())
    }

    /// Abort `request_id` from a detached task, bounded by [`ABORT_RPC_DEADLINE`].
    /// Without a Tokio runtime (a drop at shutdown) nothing is sent.
    pub(crate) fn spawn_abort(&self, request_id: String, why: &'static str) {
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            return;
        };
        let client = self.clone();
        runtime.spawn(async move {
            debug!("{why}: aborting vLLM request {request_id}");
            match tokio::time::timeout(ABORT_RPC_DEADLINE, client.abort_request(request_id.clone()))
                .await
            {
                Ok(Ok(())) => {}
                Ok(Err(e)) => warn!("Failed to abort vLLM request {request_id}: {e}"),
                Err(_) => warn!(
                    "Abort of vLLM request {request_id} timed out after {ABORT_RPC_DEADLINE:?}"
                ),
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::{parse_connections, DEFAULT_CONNECTIONS_PER_WORKER};

    /// `ATOMESH_VLLM_GRPC_CONNECTIONS`: unset, empty or outside 1..=64 is the
    /// default; 1 and 64 are taken, whitespace aside.
    #[test]
    fn connections_take_1_to_64_else_the_default() {
        let default = DEFAULT_CONNECTIONS_PER_WORKER;
        let cases = [
            (None, default),
            (Some(""), default),
            (Some("1"), 1),
            (Some(" 3 "), 3),
            (Some("64"), 64),
            (Some("0"), default),
            (Some("65"), default),
            (Some("-1"), default),
            (Some("four"), default),
        ];
        for (value, expected) in cases {
            assert_eq!(parse_connections(value), expected, "{value:?}");
        }
    }
}
