use std::sync::Arc;

use http::HeaderMap;
use thiserror::Error;

use crate::{core::Worker, policies::PrefixCacheUse};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Protocol {
    Http,
    Grpc,
}

#[derive(Debug, Clone, Default)]
pub struct RequestDescriptor<'a> {
    pub model_id: Option<&'a str>,
    pub protocol: Option<Protocol>,
    pub text: Option<&'a str>,
    pub tokens: Option<&'a [u32]>,
    pub headers: Option<&'a HeaderMap>,
    pub stream: bool,
    /// Media items in the request, as ingress counted them.
    pub media_count: usize,
    /// What its engine's prefix cache is to the request, as ingress read it of the
    /// request (`InferenceMetadata::prefix_cache`).
    pub prefix_cache: PrefixCacheUse,
}

impl RequestDescriptor<'_> {
    pub fn carries_media(&self) -> bool {
        self.media_count > 0
    }
}

#[derive(Debug)]
pub enum PlacementPlan {
    Single {
        worker: Arc<dyn Worker>,
        policy_name: &'static str,
        /// Prompt tokens charged to `worker` until its prefill finishes.
        prefill_tokens: usize,
    },
    Pair {
        prefill: Arc<dyn Worker>,
        decode: Arc<dyn Worker>,
        prefill_policy: &'static str,
        decode_policy: &'static str,
        /// Prompt tokens charged to `prefill` until its prefill finishes.
        prefill_tokens: usize,
        /// Prompt tokens charged to `decode` until its response finishes; `None`
        /// when the request has no token count.
        decode_tokens: Option<usize>,
    },
}

/// The encode worker of a request with media, and the policy that chose it.
#[derive(Debug)]
pub struct EncodePlan {
    pub worker: Arc<dyn Worker>,
    pub policy_name: &'static str,
}

#[derive(Debug, Clone, Error, PartialEq, Eq)]
pub enum PlacementError {
    #[error("no workers in registry")]
    NoWorkers,
    #[error("no available (healthy) workers")]
    NoAvailableWorkers,
    #[error("no prefill workers available")]
    NoPrefillWorkers,
    #[error("no decode workers available")]
    NoDecodeWorkers,
    #[error("no encode workers available")]
    NoEncodeWorkers,
    #[error("policy returned None")]
    PolicyReturnedNone,
    #[error("model not found: {model_id}")]
    ModelNotFound { model_id: String },
}

#[derive(Debug, Clone, Error, PartialEq, Eq)]
pub enum AdapterError {
    #[error("request body is not a JSON object")]
    BodyNotObject,
    #[error("bootstrap_addr missing for prefill {prefill_url}")]
    BootstrapAddrMissing { prefill_url: String },
    #[error("engine_id missing for prefill {prefill_url} dp_rank {dp_rank}")]
    EngineIdMissing { prefill_url: String, dp_rank: usize },
    #[error("tp_size missing for prefill {prefill_url}")]
    TpSizeMissing { prefill_url: String },
    #[error("PairCtx type does not match adapter")]
    CtxTypeMismatch,
    /// The request asks for something the backend cannot serve (a client error).
    #[error("unsupported request: {0}")]
    UnsupportedRequest(String),
    /// The deployment cannot serve this pair (a configuration error).
    #[error("unsupported P/D topology: {0}")]
    UnsupportedTopology(String),
    #[error("prefill response missing kv_transfer_params")]
    MissingPrefillKv,
    /// P answered with `kv_transfer_params` D cannot use.
    #[error("invalid prefill kv_transfer_params: {0}")]
    InvalidPrefillKv(String),
}
