//! What the router does differently for each backend, decided in one place.
//!
//! [`BackendProfile::of`] is the only reading of `--backend` for a worker's load, its
//! DP size, its KV event block size and the way a request names its DP rank. The app
//! context builds the profile once; the load monitor, DP discovery, the KV event
//! source fetch and the routers follow it.

use crate::config::BackendType;

/// What one request adds to a vLLM load: the KV usage, in thousandths, is below it.
pub const VLLM_REQUEST_UNIT: isize = 1000;

/// The header in which native vLLM takes a request's DP rank. Its API server reads the
/// rank nowhere else: a `data_parallel_rank` in the body is ignored.
pub const VLLM_DP_RANK_HEADER: &str = "x-data-parallel-rank";

/// Where a worker's sampled load is read and what it counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadSource {
    /// `/get_load`: the instance's `num_tokens`. No load per DP rank.
    GetLoadTokens,
    /// `/metrics`: `atom:scheduler_requests` of each rank.
    AtomMetrics,
    /// `/metrics`: each engine's running and waiting requests, with its KV usage below
    /// one request.
    VllmMetrics,
}

/// Where a DP-aware worker's rank count is read when `/server_info` names none.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DpSizeSource {
    /// `dp_size` of ATOM's `/kv_transfer_info`.
    AtomKvTransferInfo,
    /// The engines of vLLM's `/metrics`.
    VllmMetrics,
}

/// Where the token count of a KV event block comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockSizeSource {
    /// Each source of `/kv_event_sources` reports its own.
    Reported,
    /// `vllm:cache_config_info` of the worker's `/metrics`.
    VllmMetrics,
}

/// How a request to a `url@rank` worker names the rank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RankCarrier {
    /// `data_parallel_rank` in the JSON body.
    Body,
    /// The [`VLLM_DP_RANK_HEADER`] header; the body is sent as it came.
    Header,
}

/// One backend's answers. `Copy`: the app context owns one and hands it out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackendProfile {
    pub backend: BackendType,
    pub load: LoadSource,
    /// What one request adds to a sampled load, which `power_of_two` holds to at least
    /// the router's own in-flight requests. `None` for a load that counts no requests.
    pub request_unit: Option<isize>,
    pub dp_size: DpSizeSource,
    pub block_size: BlockSizeSource,
    /// Whether seq 0 of a KV event stream holds events. A vLLM publisher's does; an
    /// ATOM publisher's is a lone startup clear.
    pub first_kv_batch_holds_events: bool,
    pub rank: RankCarrier,
}

impl BackendProfile {
    pub const fn of(backend: BackendType) -> Self {
        match backend {
            BackendType::Sglang => Self {
                backend,
                load: LoadSource::GetLoadTokens,
                request_unit: None,
                dp_size: DpSizeSource::AtomKvTransferInfo,
                block_size: BlockSizeSource::Reported,
                first_kv_batch_holds_events: false,
                rank: RankCarrier::Body,
            },
            BackendType::Atom => Self {
                backend,
                load: LoadSource::AtomMetrics,
                request_unit: Some(1),
                dp_size: DpSizeSource::AtomKvTransferInfo,
                block_size: BlockSizeSource::Reported,
                first_kv_batch_holds_events: false,
                rank: RankCarrier::Body,
            },
            BackendType::Vllm => Self {
                backend,
                load: LoadSource::VllmMetrics,
                request_unit: Some(VLLM_REQUEST_UNIT),
                dp_size: DpSizeSource::VllmMetrics,
                block_size: BlockSizeSource::VllmMetrics,
                first_kv_batch_holds_events: true,
                rank: RankCarrier::Header,
            },
        }
    }
}

impl Default for BackendProfile {
    fn default() -> Self {
        Self::of(BackendType::default())
    }
}

impl From<BackendType> for BackendProfile {
    fn from(backend: BackendType) -> Self {
        Self::of(backend)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_backend_has_its_own_answers() {
        let sglang = BackendProfile::of(BackendType::Sglang);
        assert_eq!(sglang, BackendProfile::default());
        assert_eq!(sglang.load, LoadSource::GetLoadTokens);
        assert_eq!(sglang.request_unit, None);
        assert_eq!(sglang.dp_size, DpSizeSource::AtomKvTransferInfo);
        assert_eq!(sglang.block_size, BlockSizeSource::Reported);
        assert!(!sglang.first_kv_batch_holds_events);
        assert_eq!(sglang.rank, RankCarrier::Body);

        let atom = BackendProfile::of(BackendType::Atom);
        assert_eq!(atom.load, LoadSource::AtomMetrics);
        assert_eq!(atom.request_unit, Some(1));
        assert_eq!(atom.dp_size, DpSizeSource::AtomKvTransferInfo);
        assert_eq!(atom.block_size, BlockSizeSource::Reported);
        assert!(!atom.first_kv_batch_holds_events);
        assert_eq!(atom.rank, RankCarrier::Body);

        let vllm = BackendProfile::of(BackendType::Vllm);
        assert_eq!(vllm.load, LoadSource::VllmMetrics);
        assert_eq!(vllm.request_unit, Some(1000));
        assert_eq!(vllm.dp_size, DpSizeSource::VllmMetrics);
        assert_eq!(vllm.block_size, BlockSizeSource::VllmMetrics);
        assert!(vllm.first_kv_batch_holds_events);
        assert_eq!(vllm.rank, RankCarrier::Header);
    }
}
