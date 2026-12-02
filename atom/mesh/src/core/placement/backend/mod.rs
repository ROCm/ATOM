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

pub trait BackendAdapter: Send + Sync {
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
