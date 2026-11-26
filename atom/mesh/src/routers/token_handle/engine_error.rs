//! Failure modes emitted by `GrpcEngine::dispatch` and `merge_pd_streams`.

use std::fmt;

#[derive(Debug)]
pub enum EngineError {
    Transport(tonic::Status),
    /// Prefill stream yielded a proto `Error` (PD mode, `WaitingPrefill`).
    Prefill(String),
    /// Decode stream yielded a proto `Error` while we were already streaming.
    DecodeError(String),
    /// Prefill stream closed without `Complete` or `Error`.
    PrefillEarlyClose,
    /// Decode stream closed without `Complete` or `Error`.
    DecodeIncomplete,
    ConnectionAcquireFailed(String),
    RequestBuildFailed(String),
    /// The worker's own error, with the status its HTTP routes answer it with.
    Http {
        status: http::StatusCode,
        message: String,
    },
    /// The request does not fit the model's context (or KV pool): a 400
    /// with OpenAI's `context_length_exceeded` code.
    ContextLengthExceeded(String),
    /// The backend failed the request for a reason of its own, not the
    /// request's: a 500 with the backend's message.
    Internal(String),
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
            Self::ContextLengthExceeded(m) => write!(f, "context length exceeded: {}", m),
            Self::Internal(m) => write!(f, "internal error: {}", m),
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
            EngineError::ContextLengthExceeded(m) => {
                error::bad_request("context_length_exceeded", m)
            }
            EngineError::Internal(m) => error::internal_error("engine_internal_error", m),
        }
    }
}
