//! Load balancing policies for Atomesh
//!
//! This module provides a unified abstraction for routing policies that work
//! across both regular and prefill-decode (PD) routing modes.

use std::{fmt::Debug, sync::Arc};

use async_trait::async_trait;

use crate::core::{HashRing, Worker};

mod agentic;
mod cache_aware;
mod decode_cache;
#[cfg(test)]
mod dp_session_off_trace;
mod dp_sticky;
mod factory;
mod power_of_two;
mod prefix_hash;
mod random;
mod registry;
mod round_robin;
mod session_affinity;
pub mod tree;
pub(crate) mod utils;
pub use agentic::{AgenticConfig, AgenticCost, AgenticPolicy};
pub use cache_aware::CacheAwarePolicy;
pub use decode_cache::{CacheLease, DecodeCacheModel};
pub use dp_sticky::DpStickyConfig;
pub use factory::PolicyFactory;
pub use power_of_two::PowerOfTwoPolicy;
pub use prefix_hash::{PrefixHashConfig, PrefixHashPolicy};
pub use random::RandomPolicy;
pub use registry::PolicyRegistry;
pub use round_robin::RoundRobinPolicy;
pub use session_affinity::SessionAffinityPolicy;
pub use tree::PrefixMatchResult;

/// Tokens one in-flight request counts as in a worker's load, for the policies
/// that weigh load in tokens (`agentic`, `dp_sticky` prefill). Equal to the
/// engine's default `ATOM_DP_LB_REQ_EQUIV`.
pub const DEFAULT_REQUEST_TOKEN_EQUIVALENT: u64 = 512;
/// Text bytes standing in for one token when a request's tokens are unknown.
pub(crate) const TEXT_BYTES_PER_TOKEN: usize = 4;

/// Branch for selections that found no healthy candidate.
pub const NO_HEALTHY_WORKERS: &str = "no_healthy_workers";

/// What a policy decided for one selection.
#[derive(Debug, Clone, Copy)]
pub struct RouteDecision {
    pub branch: &'static str,
    /// Prefix match ratio of the best candidate, for policies that estimate one.
    pub match_ratio: Option<f64>,
    /// Expected prefix cache hit ratio on the selected worker, reconciled with the
    /// cached tokens its response reports. `cache_aware`'s tree branches set it only
    /// when the selected worker is the best candidate, its KV event branch unless the
    /// store the worker loads from does not answer; `agentic` sets it when it knows the
    /// selected worker's hit, under the same condition; other policies leave it None.
    pub estimated_hit_ratio: Option<f64>,
    /// Prompt tokens the selected worker still has to prefill, for policies that
    /// estimate its cache reuse. `None` charges the whole prompt.
    pub prefill_tokens: Option<usize>,
}

impl RouteDecision {
    pub fn branch(branch: &'static str) -> Self {
        Self {
            branch,
            match_ratio: None,
            estimated_hit_ratio: None,
            prefill_tokens: None,
        }
    }
}

/// Core trait for load balancing policies
///
/// This trait provides a unified interface for implementing routing algorithms
/// that can work with both regular single-worker selection and PD dual-worker selection.
#[async_trait]
pub trait LoadBalancingPolicy: Send + Sync + Debug {
    /// Select a single worker from the available workers
    ///
    /// This is used for regular routing mode where requests go to a single worker.
    /// Now uses Arc<dyn Worker> for better performance and to avoid unnecessary cloning.
    /// Returns the branch that chose the worker along with its index; the
    /// placement layer records one decision per call.
    ///
    /// # Arguments
    /// * `workers` - Available workers to select from
    /// * `info` - Additional information for routing decisions
    async fn select_with_decision(
        &self,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo<'_>,
    ) -> (Option<usize>, RouteDecision);

    /// [`Self::select_with_decision`] without the decision.
    async fn select_worker(
        &self,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo<'_>,
    ) -> Option<usize> {
        self.select_with_decision(workers, info).await.0
    }

    /// Update policy state after request completion
    ///
    /// This is called when a request completes (successfully or not) to allow
    /// policies to update their internal state.
    fn on_request_complete(&self, _worker_url: &str, _success: bool) {
        // Default: no-op for stateless policies
    }

    /// Whether `worker` can take the request `info` describes within its capacity.
    /// The session layer moves a session, or places a child on its parent's worker,
    /// only to a worker that can.
    fn has_room(&self, _worker: &dyn Worker, _info: &SelectWorkerInfo<'_>) -> bool {
        true
    }

    /// Whether the worker a session is bound to keeps the request: the session layer's
    /// bar to stay, which a policy may set above `has_room`'s bar to enter.
    fn has_room_to_stay(&self, worker: &dyn Worker, info: &SelectWorkerInfo<'_>) -> bool {
        self.has_room(worker, info)
    }

    /// Called when a request is sent to `worker` in `pool`, not when the worker
    /// is selected or reserved. DP rank mapping runs after selection, so it can
    /// differ from the selected worker.
    fn on_dispatch(
        &self,
        _pool: &'static str,
        _headers: Option<&http::HeaderMap>,
        _worker: &Arc<dyn Worker>,
    ) {
        // Default: no-op for policies that do not track sessions
    }

    /// Called when a request sent to `worker` fails with a server error or
    /// never gets a response. Client errors are not failures. The HTTP and PD
    /// routers and the ext_proc ingress report it; the gRPC routers do not.
    /// `worker` is the worker the request was sent to, after DP rank mapping.
    /// Under ATOM PD idx2idx rank mapping, a failed prefill is also reported to
    /// the decode policy for the decode worker, although the decode was never
    /// sent.
    ///
    /// A response body that breaks after a successful status is not reported by
    /// the HTTP and PD routers. The worker still records that failure for its
    /// circuit breaker, and a worker that died fails the session's next
    /// request, which is reported. The ext_proc ingress also reports an
    /// upstream reset or timeout after the response started.
    fn on_dispatch_failed(&self, _headers: Option<&http::HeaderMap>, _worker: &Arc<dyn Worker>) {
        // Default: no-op for policies that do not track sessions
    }

    /// Get policy name for metrics and debugging
    fn name(&self) -> &'static str;

    /// Check if this policy needs request text for routing decisions
    fn needs_request_text(&self) -> bool {
        false // Default: most policies don't need request text
    }

    fn needs_tokens(&self) -> bool {
        false
    }

    /// The policy routes better with the request's tokens but routes without them too, so
    /// the router tokenizes the request only when it can.
    fn wants_tokens(&self) -> bool {
        false
    }

    /// Update worker load information
    ///
    /// This is called periodically with current load information for load-aware policies.
    fn update_loads(&self, _loads: &std::collections::HashMap<String, isize>) {
        // Default: no-op for policies that don't use load information
    }

    /// Reset any internal state
    ///
    /// This is useful for policies that maintain state (e.g., round-robin counters).
    fn reset(&self) {
        // Default: no-op for stateless policies
    }

    /// The decode cache model's lease of the prompt `tokens` on `worker`, a decode the
    /// router reserved; claimed there unless the rank is bound late. None without a model.
    fn decode_lease(&self, _tokens: &[u32], _worker: &Arc<dyn Worker>) -> Option<CacheLease> {
        None
    }

    /// What fixes a decode's rank when its decode leg is sent; None binds it at plan time.
    fn late_binder(&self) -> Option<&dyn LateDecodeBinder> {
        None
    }

    /// Get as Any for downcasting
    fn as_any(&self) -> &dyn std::any::Any;
}

/// Fixes a P/D request's decode rank when its decode leg is sent, after its prefill answered.
#[async_trait]
pub trait LateDecodeBinder: Send + Sync {
    /// The index in `ranks` (`planned`'s instance's healthy ranks) the decode goes to, its
    /// `lease` claimed there and its session bound; None keeps `planned`, where the caller
    /// claims the lease.
    async fn rebind(
        &self,
        ranks: &[Arc<dyn Worker>],
        planned: &Arc<dyn Worker>,
        tokens: &[u32],
        headers: Option<&http::HeaderMap>,
        lease: Option<&mut CacheLease>,
    ) -> Option<usize>;
}

/// The late binder of the decode policy `policies` holds when a decode leg is sent.
pub(crate) struct DecodePolicyBinder(pub Arc<PolicyRegistry>);

#[async_trait]
impl LateDecodeBinder for DecodePolicyBinder {
    async fn rebind(
        &self,
        ranks: &[Arc<dyn Worker>],
        planned: &Arc<dyn Worker>,
        tokens: &[u32],
        headers: Option<&http::HeaderMap>,
        lease: Option<&mut CacheLease>,
    ) -> Option<usize> {
        let policy = self.0.get_decode_policy();
        let binder = policy.late_binder()?;
        binder.rebind(ranks, planned, tokens, headers, lease).await
    }
}

/// Configuration for cache-aware policy
#[derive(Debug, Clone)]
pub struct CacheAwareConfig {
    pub cache_threshold: f32,
    pub balance_abs_threshold: usize,
    pub balance_rel_threshold: f32,
    pub eviction_interval_secs: u64,
    pub max_tree_size: usize,
}

impl Default for CacheAwareConfig {
    fn default() -> Self {
        Self {
            cache_threshold: 0.5,
            balance_abs_threshold: 32,
            balance_rel_threshold: 1.1,
            eviction_interval_secs: 30,
            max_tree_size: 10000,
        }
    }
}

/// Helper function to filter healthy workers and return their indices
pub(crate) fn get_healthy_worker_indices(workers: &[Arc<dyn Worker>]) -> Vec<usize> {
    workers
        .iter()
        .enumerate()
        .filter(|(_, w)| w.is_available())
        .map(|(idx, _)| idx)
        .collect()
}

/// Helper function to normalize model_id to a key for policy lookups.
///
/// Returns UNKNOWN_MODEL_ID for empty model_ids to ensure consistent behavior
/// across single-model and multi-model deployments.
#[inline]
pub(crate) fn normalize_model_key(model_id: &str) -> &str {
    if model_id.is_empty() {
        crate::core::UNKNOWN_MODEL_ID
    } else {
        model_id
    }
}

/// Information passed to policy for worker selection
#[derive(Debug, Clone, Default)]
pub struct SelectWorkerInfo<'a> {
    /// Request text for cache-aware routing
    pub request_text: Option<&'a str>,
    /// Tokenized request for prefix-hash routing
    /// Used by PrefixHashPolicy for token-based prefix hashing
    pub tokens: Option<&'a [u32]>,
    /// HTTP headers for header-based routing policies
    pub headers: Option<&'a http::HeaderMap>,
    /// Live sessions bound to each of the candidate workers, in their order.
    /// Set by the session layer when it places a session.
    pub session_counts: Option<&'a [usize]>,
    /// Pre-computed hash ring for O(log n) consistent hashing
    /// Built and cached by WorkerRegistry, passed through to avoid per-request rebuilds
    pub hash_ring: Option<Arc<HashRing>>,
    /// The request has media, so its tokens cannot match the KV event index.
    pub carries_media: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{BasicWorkerBuilder, WorkerType};

    #[tokio::test]
    async fn test_get_healthy_worker_indices() {
        let workers: Vec<Arc<dyn Worker>> = vec![
            Arc::new(
                BasicWorkerBuilder::new("http://w1:8000")
                    .worker_type(WorkerType::Regular)
                    .build(),
            ),
            Arc::new(
                BasicWorkerBuilder::new("http://w2:8000")
                    .worker_type(WorkerType::Regular)
                    .build(),
            ),
            Arc::new(
                BasicWorkerBuilder::new("http://w3:8000")
                    .worker_type(WorkerType::Regular)
                    .build(),
            ),
        ];

        // All healthy initially
        let indices = get_healthy_worker_indices(&workers);
        assert_eq!(indices, vec![0, 1, 2]);

        // Mark one unhealthy
        workers[1].set_healthy(false);
        let indices = get_healthy_worker_indices(&workers);
        assert_eq!(indices, vec![0, 2]);
    }
}
