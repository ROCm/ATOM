pub mod atom;
pub mod sglang;
pub mod vllm;
pub mod vllm_moriio;
pub mod vllm_moriio_write;

use std::any::Any;
use std::sync::Arc;
use std::time::Duration;

use serde_json::Value;

use super::types::AdapterError;
use crate::config::{RouterConfig, VllmKvConnector};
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
    /// What a [`PdFlow::Push`] pair does with a prefill it no longer needs.
    pub push: PushPairPolicy,
}

/// How long a released prefill ([`PushPairPolicy`]) may take to end on its
/// own before it is aborted.
pub const RELEASED_PREFILL_DEADLINE: Duration = Duration::from_secs(1800);

/// A [`PdFlow::Push`] pair's policy, the same over HTTP and gRPC. Once the
/// pair no longer needs its prefill (decode failed, or the client went away)
/// while the prefill still runs, the prefill is either aborted or released:
/// left to finish its one token, within [`RELEASED_PREFILL_DEADLINE`]. A
/// prefill whose decode was never sent is not started.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PushPairPolicy {
    /// Abort such a prefill rather than release it.
    pub abort_released_prefill: bool,
    /// How long a streamed decode may take to start answering after its
    /// prefill finished before it is aborted and the request fails; `None`:
    /// no limit. A non-streamed decode answers only with its whole reply, so
    /// it is not limited.
    pub kv_wait: Option<Duration>,
}

impl PushPairPolicy {
    /// Abort, no KV wait limit: every adapter's but vLLM Mooncake's
    /// ([`vllm::VllmAdapter`]).
    pub const ABORT: Self = Self {
        abort_released_prefill: true,
        kv_wait: None,
    };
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

/// The vLLM P/D adapter of the router's `--vllm-kv-connector`, built once
/// when a P/D router is: the HTTP router runs any of them, the gRPC router
/// Mooncake's (validation refuses MoRI-IO over gRPC).
pub enum VllmPdAdapter {
    Mooncake(Arc<vllm::VllmAdapter>),
    MoriioRead(Arc<vllm_moriio::VllmMoriioAdapter>),
    MoriioWrite(Arc<vllm_moriio_write::VllmMoriioWriteAdapter>),
}

impl VllmPdAdapter {
    /// Mooncake reads each of `prefill_workers`' bootstrap `/query`, and its
    /// pair policy from the environment, here;
    /// `can_address_dp_rank` is the router's transport's capability
    /// ([`vllm::fetch_vllm_prefill_info`]).
    pub async fn build(
        config: &RouterConfig,
        prefill_workers: &[Arc<dyn Worker>],
        client: &reqwest::Client,
        can_address_dp_rank: bool,
    ) -> Result<Self, String> {
        Ok(match config.vllm_kv_connector {
            VllmKvConnector::Mooncake => {
                let info =
                    vllm::fetch_vllm_prefill_info(prefill_workers, client, can_address_dp_rank)
                        .await?;
                let adapter = vllm::VllmAdapter::new(Arc::new(info))
                    .with_pair_policy(vllm::mooncake_pair_policy_from_env())
                    .with_pull_after_prefill(vllm::pull_after_prefill_from_env());
                Self::Mooncake(Arc::new(adapter))
            }
            VllmKvConnector::MoriioRead => {
                Self::MoriioRead(Arc::new(vllm_moriio::VllmMoriioAdapter))
            }
            VllmKvConnector::MoriioWrite => Self::MoriioWrite(Arc::new(
                vllm_moriio_write::VllmMoriioWriteAdapter::new(config.vllm_moriio_peers.clone()),
            )),
        })
    }

    pub fn into_dyn(self) -> Arc<dyn BackendAdapter> {
        match self {
            Self::Mooncake(adapter) => adapter,
            Self::MoriioRead(adapter) => adapter,
            Self::MoriioWrite(adapter) => adapter,
        }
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
