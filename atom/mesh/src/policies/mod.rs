//! Load balancing policies for Atomesh
//!
//! This module provides a unified abstraction for routing policies that work
//! across both regular and prefill-decode (PD) routing modes.

use std::{fmt::Debug, sync::Arc};

use async_trait::async_trait;

use crate::core::{HashRing, Worker};

mod agentic;
mod cache_aware;
mod dp_sticky;
mod factory;
mod least_load;
mod power_of_two;
mod prefix_hash;
mod random;
mod registry;
mod round_robin;
mod session_affinity;
mod tiers;
pub mod tree;
pub(crate) mod utils;
pub use agentic::{AgenticConfig, AgenticCost, AgenticPolicy};
pub use cache_aware::CacheAwarePolicy;
pub use dp_sticky::{DpStickyConfig, DpStickyMigration};
pub use factory::PolicyFactory;
pub use least_load::LeastLoadPolicy;
pub use power_of_two::PowerOfTwoPolicy;
pub use prefix_hash::{PrefixHashConfig, PrefixHashPolicy};
pub use random::RandomPolicy;
pub use registry::PolicyRegistry;
pub use round_robin::RoundRobinPolicy;
pub use session_affinity::SessionAffinityPolicy;
pub(crate) use session_affinity::SessionAffinityScope;
#[cfg(test)]
pub(crate) use tiers::testing as store_testing;
pub use tiers::KvTiers;
pub use tree::PrefixMatchResult;

pub use crate::kv_tiers::TierWeights;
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
    /// when the selected worker is the best candidate, its KV event branch unless a
    /// store the worker reads that could add to its device gave no answer, and none
    /// before it adds; `agentic` sets it when it knows the selected worker's hit, under
    /// the same condition; other policies leave it None.
    pub estimated_hit_ratio: Option<f64>,
    /// Prompt tokens the selected worker is charged for the prefill it still has to do,
    /// for policies that estimate its cache reuse: what it computes, up to
    /// `--agentic-prefill-charge-cap` under `agentic`. `None` charges the whole prompt.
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
    /// routers and the ext_proc ingress report it. The gRPC routers report a
    /// worker no connection can be made to and a worker's failure up to its
    /// first answer, which a dispatch reads; an ATOM prefill that answered its
    /// handoff early is reported until its decode's first answer. A vLLM or
    /// SGLang worker's failure is its call's gRPC status where that stands
    /// for a server error, and SGLang's error message where it names no
    /// client error; of a vLLM or SGLang pair, a leg whose call does not open.
    /// `worker` is the worker the request was sent to, after DP rank mapping.
    /// Under ATOM PD idx2idx rank mapping, a failed prefill is also reported to
    /// the decode policy for the decode worker, although the decode was never
    /// sent.
    ///
    /// A response body that breaks after a successful status is not reported by
    /// the HTTP and PD routers, nor a gRPC stream that breaks after its first
    /// answer. Over HTTP the worker still records that failure for its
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
    fn update_loads(&self, _loads: &SampledLoads) {
        // Default: no-op for policies that don't use load information
    }

    /// Reset any internal state
    ///
    /// This is useful for policies that maintain state (e.g., round-robin counters).
    fn reset(&self) {
        // Default: no-op for stateless policies
    }

    /// Hands the policy the KV tiers of its router: the KV event index, the stores the
    /// workers read and what a token of each tier counts for. A policy that places by the
    /// tiers keeps what it reads of them, and one that wraps another policy hands them on
    /// to it.
    ///
    /// The registry calls this when the router's context is built, for a policy it takes
    /// after that, and again each time it gives a policy it already holds to a new model.
    /// So it can be called more than once on the same policy, always with the router's one
    /// set of tiers, and the first call stands: `cache_aware` and `agentic` keep what
    /// they took from it and ignore the later ones.
    fn set_kv_tiers(&self, _tiers: &KvTiers) {
        // Default: no-op for policies that do not place by the KV tiers
    }

    /// Get as Any for downcasting
    fn as_any(&self) -> &dyn std::any::Any;
}

/// The loads the monitor sampled from the workers, with what one request adds to one.
/// The two are published together: a policy never holds loads of one unit with the
/// unit of another.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SampledLoads {
    /// A worker's load by its URL (`url@rank` for a DP rank). A worker whose read
    /// failed has none.
    pub loads: std::collections::HashMap<String, isize>,
    /// What one request adds to a load, `None` for loads that count no requests
    /// (SGLang's tokens). See [`crate::core::BackendProfile::request_unit`].
    pub request_unit: Option<isize>,
}

impl SampledLoads {
    pub fn new(
        loads: std::collections::HashMap<String, isize>,
        request_unit: Option<isize>,
    ) -> Self {
        Self {
            loads,
            request_unit,
        }
    }
}

/// Loads that count no requests.
impl From<std::collections::HashMap<String, isize>> for SampledLoads {
    fn from(loads: std::collections::HashMap<String, isize>) -> Self {
        Self::new(loads, None)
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
    /// Session bindings each of the candidate workers holds, in their order; an
    /// idle binding counts until the sweeper drops it.
    /// Set by the session layer when it places a session.
    pub session_counts: Option<&'a [usize]>,
    /// Pre-computed hash ring for O(log n) consistent hashing
    /// Built and cached by WorkerRegistry, passed through to avoid per-request rebuilds
    pub hash_ring: Option<Arc<HashRing>>,
    /// The request has media, so its tokens cannot match the KV event index.
    pub carries_media: bool,
    /// What its engine's prefix cache is to the request.
    pub prefix_cache: PrefixCacheUse,
}

/// What an engine's prefix cache is to a request, as ingress read it of the request.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PrefixCacheUse {
    /// The engine keys the prompt's blocks by its tokens: the KV event index and the
    /// stores can match them.
    #[default]
    ByTokens,
    /// By its tokens and a salt of the request's (a vLLM `cache_salt`): no block of it
    /// has the key its tokens give, and only requests with its salt share its blocks.
    Salted,
    /// The engine reads no cached block for the request (vLLM, for prompt logprobs): it
    /// computes the whole prompt on whichever worker it runs.
    Unread,
    /// Both: the engine reads no cached block for the request, and keys the blocks it
    /// then holds with the request's salt.
    SaltedUnread,
}

impl PrefixCacheUse {
    /// The characters of a salt's digest ([`Self::salt_digest`]), a byte each.
    pub(crate) const SALT_DIGEST_CHAR_COUNT: usize = 23;

    /// What it is to a request with a salt or without one, which its engine reads cached
    /// blocks for or not.
    pub(crate) fn of(is_salted: bool, is_read: bool) -> Self {
        match (is_salted, is_read) {
            (false, true) => Self::ByTokens,
            (true, true) => Self::Salted,
            (false, false) => Self::Unread,
            (true, false) => Self::SaltedUnread,
        }
    }

    /// Whether the engine keys the request's blocks with a salt of the request's.
    pub(crate) fn is_salted(self) -> bool {
        matches!(self, Self::Salted | Self::SaltedUnread)
    }

    /// Whether the engine reads cached blocks for the request.
    pub(crate) fn is_read(self) -> bool {
        matches!(self, Self::ByTokens | Self::Salted)
    }

    /// A salt as its request's routing text starts with it. An engine shares no block
    /// between two salts, and the text tree keeps the texts of one salt under its digest:
    /// the digest names the salt and is no part of the prompt, so a text match counts
    /// from after it ([`PrefixMatchResult::past_front`]), and one that ends within it, as
    /// that of another salt's text does, is of nothing.
    pub(crate) fn salt_digest(salt: &str) -> String {
        format!(
            "\u{1}salt:{:016x}\u{1}",
            xxhash_rust::xxh3::xxh3_64(salt.as_bytes())
        )
    }
}

impl<'a> SelectWorkerInfo<'a> {
    /// The request's tokens where the KV event index and the stores can match them:
    /// none for a request with media, nor for one whose blocks its engine keys by more
    /// than its tokens or does not read.
    pub(crate) fn matchable_tokens(&self) -> Option<&'a [u32]> {
        (self.tokens)
            .filter(|tokens| !tokens.is_empty())
            .filter(|_| !self.carries_media && self.prefix_cache == PrefixCacheUse::ByTokens)
    }

    /// The request's text where a worker that served a prompt it starts with holds
    /// something its engine will use: none for a request its engine reads no cached
    /// block for. The text of a request with a salt starts with the salt's digest
    /// ([`Self::salt_digest_char_count`]).
    pub(crate) fn matchable_text(&self) -> Option<&'a str> {
        (self.request_text)
            .filter(|text| !text.is_empty())
            .filter(|_| self.prefix_cache.is_read())
    }

    /// The characters at the start of the request's text that are its salt's digest
    /// ([`PrefixCacheUse::salt_digest`]), a byte each and no part of its prompt: none
    /// without a salt.
    pub(crate) fn salt_digest_char_count(&self) -> usize {
        if self.prefix_cache.is_salted() {
            PrefixCacheUse::SALT_DIGEST_CHAR_COUNT
        } else {
            0
        }
    }

    /// The bytes of the request's text that are its prompt's, for an estimate of its
    /// tokens: its text without its salt's digest. None where it has none.
    pub(crate) fn prompt_text_len(&self) -> Option<usize> {
        let len = (self.request_text?.len()).saturating_sub(self.salt_digest_char_count());
        (len > 0).then_some(len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{BasicWorkerBuilder, WorkerType};

    /// A salt's digest is as long as the policies count past, a byte a character, and
    /// its salt's own.
    #[test]
    fn a_salts_digest_is_as_long_as_the_policies_count_past() {
        let digest = PrefixCacheUse::salt_digest("tenant-a");
        assert_eq!(digest.len(), PrefixCacheUse::SALT_DIGEST_CHAR_COUNT);
        assert_eq!(
            digest.chars().count(),
            PrefixCacheUse::SALT_DIGEST_CHAR_COUNT
        );
        assert_eq!(digest, PrefixCacheUse::salt_digest("tenant-a"));
        assert_ne!(digest, PrefixCacheUse::salt_digest("tenant-b"));
    }

    /// A request's text is matched where its engine reads cached blocks for it, and its
    /// prompt is its text without its salt's digest.
    #[test]
    fn a_requests_prompt_is_its_text_without_its_salts_digest() {
        use PrefixCacheUse::{ByTokens, Salted, SaltedUnread, Unread};
        let digest = PrefixCacheUse::salt_digest("tenant-a");
        let salted = format!("{digest}hello");
        for (prefix_cache, is_salted, is_read) in [
            (ByTokens, false, true),
            (Salted, true, true),
            (Unread, false, false),
            (SaltedUnread, true, false),
        ] {
            assert_eq!(PrefixCacheUse::of(is_salted, is_read), prefix_cache);
            assert_eq!(prefix_cache.is_salted(), is_salted, "{prefix_cache:?}");
            assert_eq!(prefix_cache.is_read(), is_read, "{prefix_cache:?}");
            let text = if is_salted { salted.as_str() } else { "hello" };
            let info = SelectWorkerInfo {
                request_text: Some(text),
                prefix_cache,
                ..Default::default()
            };
            assert_eq!(info.matchable_text(), is_read.then_some(text));
            let digest_char_count = if is_salted { digest.len() } else { 0 };
            assert_eq!(info.salt_digest_char_count(), digest_char_count);
            assert_eq!(info.prompt_text_len(), Some(5), "{prefix_cache:?}");
            // A text that is the digest alone has no prompt, and no text has none.
            let bare = SelectWorkerInfo {
                request_text: Some(&text[..digest_char_count]),
                ..info.clone()
            };
            assert_eq!(bare.prompt_text_len(), None, "{prefix_cache:?}");
            let none = SelectWorkerInfo {
                request_text: None,
                ..info.clone()
            };
            assert_eq!(none.prompt_text_len(), None, "{prefix_cache:?}");
        }
    }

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
