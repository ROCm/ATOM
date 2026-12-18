//! Failure modes emitted by `GrpcEngine::dispatch` and `merge_pd_streams`.

use std::fmt;

#[derive(Debug)]
pub enum EngineError {
    Transport(tonic::Status),
    /// A vLLM or SGLang pair's prefill failed: its call did not open for the worker's
    /// reason, or its stream yielded a proto `Error` (PD mode, `WaitingPrefill`).
    Prefill(String),
    /// A vLLM or SGLang pair's decode failed: its call did not open for the worker's
    /// reason, or its stream yielded a proto `Error` while we were already streaming.
    /// Also a request the token bridge's engine gave up on.
    DecodeError(String),
    /// Prefill stream closed without `Complete` or `Error`.
    PrefillEarlyClose,
    /// The stream a request's tokens come on closed without `Complete` or `Error`: a
    /// pair's decode stream, an ATOM worker's or the token bridge's. Also one vLLM or
    /// SGLang worker's call that ended with no answer at all.
    DecodeIncomplete,
    ConnectionAcquireFailed(String),
    RequestBuildFailed(String),
    /// The worker's own error, with the status its HTTP routes answer it with.
    Http {
        status: http::StatusCode,
        message: String,
    },
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Transport(s) => write!(f, "transport: {}", s),
            Self::Prefill(m) => write!(f, "prefill error: {}", m),
            Self::DecodeError(m) => write!(f, "decode error: {}", m),
            Self::PrefillEarlyClose => f.write_str("prefill stream closed without Complete"),
            Self::DecodeIncomplete => f.write_str("decode stream closed without Complete"),
            Self::ConnectionAcquireFailed(r) => write!(f, "connection acquire failed: {}", r),
            Self::RequestBuildFailed(r) => write!(f, "request build failed: {}", r),
            Self::Http { status, message } => write!(f, "engine error ({status}): {message}"),
        }
    }
}

impl EngineError {
    /// The worker's failure, as the HTTP routers count one: an error every route answers
    /// with a server error. A request that could not be built, and a worker's own client
    /// error, are the request's.
    pub(crate) fn is_server_failure(&self) -> bool {
        match self {
            Self::Transport(_)
            | Self::Prefill(_)
            | Self::DecodeError(_)
            | Self::PrefillEarlyClose
            | Self::DecodeIncomplete
            | Self::ConnectionAcquireFailed(_) => true,
            Self::RequestBuildFailed(_) => false,
            Self::Http { status, .. } => status.is_server_error(),
        }
    }
}

impl std::error::Error for EngineError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Transport(s) => Some(s),
            _ => None,
        }
    }
}

/// How every route answers an engine failure.
impl From<EngineError> for axum::response::Response {
    fn from(err: EngineError) -> Self {
        use crate::routers::comm::error;
        match err {
            EngineError::Transport(s) => error::service_unavailable(
                "engine_transport_error",
                format!("transport error: {}", s),
            ),
            EngineError::Prefill(m) => {
                error::internal_error("engine_prefill_error", format!("prefill error: {}", m))
            }
            EngineError::DecodeError(m) => {
                error::internal_error("engine_decode_error", format!("decode error: {}", m))
            }
            EngineError::PrefillEarlyClose => error::internal_error(
                "engine_prefill_early_close",
                "prefill stream closed without Complete",
            ),
            EngineError::DecodeIncomplete => error::internal_error(
                "engine_decode_incomplete",
                "decode stream closed without Complete",
            ),
            EngineError::ConnectionAcquireFailed(r) => {
                error::service_unavailable("engine_connection_failed", r)
            }
            EngineError::RequestBuildFailed(r) => {
                error::bad_request("engine_request_build_failed", r)
            }
            EngineError::Http { status, message } => {
                error::create_error(status, "engine_error", message)
            }
        }
    }
}
