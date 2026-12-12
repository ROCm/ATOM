pub mod atom;
pub mod sglang;
pub mod vllm;
pub mod vllm_moriio;
pub mod vllm_moriio_write;

use std::any::Any;

use serde_json::Value;

use super::types::AdapterError;
use crate::core::Worker;

pub type PairCtx = Box<dyn Any + Send + Sync>;

/// How the router runs a P/D pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PdFlow {
    /// P and D receive the request at once, and D finds P's KV through P's
    /// bootstrap server (SGLang).
    Dual,
    /// P runs in the background and its KV reaches D without P's answer; D's
    /// answer goes back to the client (vLLM Mooncake, vLLM MoRI-IO WRITE).
    Push,
    /// P runs first; D's `kv_transfer_params` come from P's answer through
    /// [`BackendAdapter::decode_kv_from_prefill`] (ATOM, vLLM MoRI-IO READ).
    PullAfterPrefill,
}

/// What the router needs to know about an adapter to run its pairs, set once
/// by the adapter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PdProfile {
    pub flow: PdFlow,
    /// Both workers receive [`BackendAdapter::correlation_id`] as
    /// `x-request-id`, replacing the caller's. vLLM's MoRI-IO connector reads
    /// peer addresses from request IDs, so a caller's ID must not reach it.
    pub owns_worker_request_id: bool,
    /// Whose prefix cache the cached tokens in D's answer are. An ATOM D reports
    /// the tokens P reused, and SGLang's are read as such. A vLLM D reports its
    /// own, which holds nearly the whole prompt once P's KV has arrived: the
    /// tokens P reused are in the usage of P's own answer, which the router
    /// reads instead (`true`).
    pub prefill_answers_usage: bool,
}

pub trait BackendAdapter: Send + Sync {
    fn profile(&self) -> PdProfile;

    fn prepare_pair(
        &self,
        prefill: &dyn Worker,
        decode: &dyn Worker,
    ) -> Result<PairCtx, AdapterError>;

    /// [`Self::prepare_pair`] for a request with `media_count` media items, as
    /// ingress counted them, for a backend whose transfer depends on media.
    fn prepare_pair_with_media(
        &self,
        prefill: &dyn Worker,
        decode: &dyn Worker,
        _media_count: usize,
    ) -> Result<PairCtx, AdapterError> {
        self.prepare_pair(prefill, decode)
    }

    fn inject_prefill_fields(&self, body: &mut Value, ctx: &PairCtx) -> Result<(), AdapterError>;

    fn inject_decode_fields(&self, body: &mut Value, ctx: &PairCtx) -> Result<(), AdapterError>;

    fn inject_batch_prefill_fields(
        &self,
        body: &mut Value,
        ctx: &PairCtx,
        batch_size: usize,
    ) -> Result<(), AdapterError>;

    fn correlation_id(&self, ctx: &PairCtx) -> Option<String>;

    /// D's `kv_transfer_params`, from P's answer `prefill_body`, for a
    /// [`PdFlow::PullAfterPrefill`] adapter.
    fn decode_kv_from_prefill(
        &self,
        _prefill_body: &Value,
        _ctx: &PairCtx,
    ) -> Result<Value, AdapterError> {
        Err(AdapterError::UnsupportedTopology(
            "this backend does not take decode KV from the prefill answer".into(),
        ))
    }

    /// The body an encode worker receives for a request to `route` with
    /// `media_count` media items, or `None` when this backend runs no encode
    /// step for it and P encodes any media itself.
    fn encode_request(&self, _body: &Value, _route: &str, _media_count: usize) -> Option<Value> {
        None
    }

    /// Adds E's `ec_transfer_params` to the body P receives.
    fn inject_encode_output(&self, _body: &mut Value, _params: Value) -> Result<(), AdapterError> {
        Ok(())
    }
}

/// P's `kv_transfer_params`; a missing or null one is
/// [`AdapterError::MissingPrefillKv`].
fn prefill_kv(prefill_body: &Value) -> Result<Value, AdapterError> {
    prefill_body
        .get("kv_transfer_params")
        .filter(|kv| !kv.is_null())
        .cloned()
        .ok_or(AdapterError::MissingPrefillKv)
}
