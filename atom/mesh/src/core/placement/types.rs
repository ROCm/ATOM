use std::sync::Arc;

use http::HeaderMap;
use thiserror::Error;

use crate::core::Worker;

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
        /// The decode policy has not run: `decode` is a worker of its pool that stands
        /// for the one `PdPlanner::plan_decode` selects when the prefill hands off.
        decode_at_handoff: bool,
    },
}

impl PlacementPlan {
    /// The prompt tokens the plan charges to the worker that computes its prefill.
    pub fn prefill_tokens(&self) -> usize {
        match self {
            Self::Single { prefill_tokens, .. } | Self::Pair { prefill_tokens, .. } => {
                *prefill_tokens
            }
        }
    }

    /// Whether the plan leaves its decode worker to the prefill's handoff.
    pub fn decode_at_handoff(&self) -> bool {
        matches!(
            self,
            Self::Pair {
                decode_at_handoff: true,
                ..
            }
        )
    }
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
}
