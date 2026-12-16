//! Load balancing policies for Atomesh
//!
//! This module provides a unified abstraction for routing policies that work
//! across both regular and prefill-decode (PD) routing modes.

use std::{fmt::Debug, sync::Arc};

use async_trait::async_trait;

use crate::{
    core::{HashRing, Worker},
    observability::metrics::metrics_labels,
};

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
mod shadow;
pub mod tree;
pub(crate) mod utils;
pub use agentic::{AgenticConfig, AgenticCost, AgenticPolicy};
pub use cache_aware::CacheAwarePolicy;
pub(crate) use dp_sticky::prompt_tokens;
pub use dp_sticky::DpStickyConfig;
pub use factory::PolicyFactory;
pub use least_load::LeastLoadPolicy;
pub use power_of_two::PowerOfTwoPolicy;
pub use prefix_hash::{PrefixHashConfig, PrefixHashPolicy};
pub use random::RandomPolicy;
pub use registry::PolicyRegistry;
pub use round_robin::RoundRobinPolicy;
pub use session_affinity::SessionAffinityPolicy;
pub use shadow::ShadowedPolicy;
pub use tree::PrefixMatchResult;

/// Tokens one in-flight request counts as in a worker's load, for the policies
/// that weigh load in tokens (`agentic`, `dp_sticky` prefill). Equal to the
/// engine's default `ATOM_DP_LB_REQ_EQUIV`.
pub const DEFAULT_REQUEST_TOKEN_EQUIVALENT: u64 = 512;
/// Text bytes standing in for one token when a request's tokens are unknown.
pub(crate) const TEXT_BYTES_PER_TOKEN: usize = 4;

/// Branch for selections that found no healthy candidate.
pub const NO_HEALTHY_WORKERS: &str = "no_healthy_workers";

/// Branch of [`LoadBalancingPolicy::evaluate`] for a policy that has no read-only
/// evaluation.
pub const NOT_EVALUATED: &str = "not_evaluated";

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
    /// selected worker's hit; other policies leave it None.
    pub estimated_hit_ratio: Option<f64>,
    /// Prompt tokens the selected worker still has to prefill, for policies that
    /// estimate its cache reuse. `None` charges the whole prompt.
    pub prefill_tokens: Option<usize>,
    /// The prompt tokens the selected worker's device cache lacks, by why, from the
    /// policies that read the KV event index; other policies leave it None.
    pub miss: Option<MissTokens>,
    /// What the pool's shadow policy would have selected, when it has one.
    pub shadow: Option<ShadowPick>,
}

impl RouteDecision {
    pub fn branch(branch: &'static str) -> Self {
        Self {
            branch,
            match_ratio: None,
            estimated_hit_ratio: None,
            prefill_tokens: None,
            miss: None,
            shadow: None,
        }
    }
}

/// The tokens of a prompt that the device cache of the worker selected for it does
/// not hold, each under the one reason for it (`mesh_route_miss_tokens_total`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MissTokens {
    /// The prompt's tokens: the reasons add up to them less the worker's device hit.
    pub prompt: u64,
    /// Another candidate's device cache holds them: the placement gave them up.
    pub not_picked: u64,
    /// No device cache does, and the worker's engine loads them from a store.
    pub store: u64,
    /// No candidate holds them, and no store the worker loads from.
    pub uncached: u64,
    /// The router cannot tell which of these it is.
    pub unknown: u64,
}

impl MissTokens {
    /// A prompt of `prompt` tokens on a worker whose device cache the router cannot
    /// tell the hit of.
    pub fn unknown(prompt: usize) -> Self {
        Self {
            prompt: prompt as u64,
            unknown: prompt as u64,
            ..Self::default()
        }
    }

    /// What the worker at `chosen` among the `healthy` lacks of a prompt of `prompt`
    /// tokens. `held` are the leading tokens a worker's device cache holds, None
    /// where its KV events do not say so by themselves; `loaded` the tokens past
    /// them that the chosen worker's engine loads from a store, None where a store
    /// that is asked does not answer.
    pub(crate) fn of(
        prompt: usize,
        chosen: usize,
        healthy: &[usize],
        held: impl Fn(usize) -> Option<u64>,
        loaded: Option<u64>,
    ) -> Self {
        let Some(own) = held(chosen) else {
            return Self::unknown(prompt);
        };
        let prompt = prompt as u64;
        let own = own.min(prompt);
        // The longest hit of the other candidates, and whether each of them tells its own.
        let (mut elsewhere, mut all_told) = (0, true);
        for &idx in healthy.iter().filter(|&&idx| idx != chosen) {
            match held(idx) {
                Some(held) => elsewhere = elsewhere.max(held),
                None => all_told = false,
            }
        }
        // A token another device cache holds is the placement's loss, whether or not
        // the worker's engine can load it.
        let on_devices = elsewhere.min(prompt).max(own);
        let with_store = (own + loaded.unwrap_or(0)).min(prompt).max(on_devices);
        let rest = prompt - with_store;
        // A candidate whose events are not exact, or a store that is silent, may hold
        // the rest.
        let told = loaded.is_some() && all_told;
        Self {
            prompt,
            not_picked: on_devices - own,
            store: with_store - on_devices,
            uncached: if told { rest } else { 0 },
            unknown: if told { 0 } else { rest },
        }
    }
}

/// What a shadow policy would have selected among the candidates of a selection the
/// live policy made ([`ShadowedPolicy`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShadowPick {
    /// The shadow policy's name.
    pub policy: &'static str,
    /// The candidate it would have selected, by its index among the live policy's
    /// candidates; `None` when it selected none.
    pub chosen: Option<usize>,
    /// The shadow policy's own branch for the request, as it would count it in
    /// `mesh_route_branch_total`: what it picked by. It tells a pick by the KV event
    /// index from one by the text tree, and a policy that was asked without the
    /// tokens or the text it routes by.
    pub branch: &'static str,
    /// The live policy's own cost of the worker it selected, and the shadow policy's
    /// of the one it would have selected: each as the policy left it with the
    /// candidates it weighed ([`CandidateDetail::cost`]), so only while the request's
    /// decisions are recorded, and `None` for a selection the policy did not weigh
    /// candidates for (a session that stays on its worker, `round_robin`).
    pub cost_live: Option<f64>,
    pub cost_shadow: Option<f64>,
    /// The input the shadow routes by and was asked without, as the live policies
    /// had none for it: `tokens` (none, or encoded another way) or `text`.
    pub without: Option<&'static str>,
}

impl ShadowPick {
    /// How the pick compares with the worker the live policy selected: `agreed` on the
    /// same worker, `other_target` on another one, `no_pick` when the shadow selected
    /// none.
    pub fn outcome(&self, live: Option<usize>) -> &'static str {
        match self.chosen {
            None => metrics_labels::SHADOW_NO_PICK,
            chosen if chosen == live => metrics_labels::SHADOW_AGREED,
            Some(_) => metrics_labels::SHADOW_OTHER_TARGET,
        }
    }
}

/// A candidate as a policy weighed it, for the decision record
/// (`docs/decision_record.md`): numbers alone, so that weighing a large pool costs
/// no string and no allocation per candidate. The record names the candidates it
/// lists. What the policy does not know stays `None` and is left out of the record.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CandidateDetail {
    /// The candidate's index among the workers the policy that weighed it was given,
    /// which a policy that wraps it may have cut from the pool's: a reader that
    /// goes by the pool's indexes takes the candidates with
    /// [`CandidateSink::take_among`].
    pub index: usize,
    /// Where its worker is, by which the record finds the candidate again when the
    /// request is sent to another unit than the one picked.
    pub(crate) worker: usize,
    /// Healthy, and its circuit not open, when the policy weighed it.
    pub healthy: bool,
    /// Requests in flight.
    pub active: usize,
    /// Prompt tokens charged whose prefill has not finished.
    pub inflight_prefill: usize,
    /// The policy's own cost of the candidate; lower is better.
    pub cost: Option<f64>,
    /// Prompt tokens the policy counts as reusable from the unit's device cache,
    pub gpu: Option<u64>,
    /// from the store its engine loads from,
    pub store: Option<u64>,
    /// and from what the router predicts of the prompts it routed there.
    pub predicted: Option<u64>,
}

impl CandidateDetail {
    /// The load of `worker`, the candidate at `index`, which every candidate has.
    pub fn of(index: usize, worker: &dyn Worker) -> Self {
        Self {
            index,
            worker: Self::address(worker),
            healthy: worker.is_available(),
            active: worker.load(),
            inflight_prefill: worker.prefill_tokens(),
            cost: None,
            gpu: None,
            store: None,
            predicted: None,
        }
    }

    /// With the policy's cost, unless it is not a number the record can write.
    pub fn with_cost(mut self, cost: f64) -> Self {
        self.cost = cost.is_finite().then_some(cost);
        self
    }

    /// The prompt tokens the policy counts as reusable there, over its tiers.
    pub fn reusable(&self) -> u64 {
        let tiers = [self.gpu, self.store, self.predicted];
        tiers.into_iter().flatten().sum()
    }

    /// Where `worker` is in memory: the same for every handle of one worker.
    pub(crate) fn address(worker: &dyn Worker) -> usize {
        std::ptr::from_ref(worker).cast::<()>() as usize
    }
}

/// Where a policy leaves the candidates it weighed, while the decisions of the request
/// are recorded.
#[derive(Debug, Default)]
pub struct CandidateSink(parking_lot::Mutex<Vec<CandidateDetail>>);

impl CandidateSink {
    pub fn set(&self, candidates: Vec<CandidateDetail>) {
        *self.0.lock() = candidates;
    }

    pub fn take(&self) -> Vec<CandidateDetail> {
        std::mem::take(&mut self.0.lock())
    }

    /// Takes the candidates, each with its index among `workers`. A policy weighs
    /// the workers it is given, which may be a part of `workers`: `dp_sticky` places
    /// a session among the workers its requests did not fail on. Such candidates
    /// are found again by their worker.
    pub(crate) fn take_among(&self, workers: &[Arc<dyn Worker>]) -> Vec<CandidateDetail> {
        let mut candidates = self.take();
        let is = |worker: &Arc<dyn Worker>, candidate: &CandidateDetail| {
            CandidateDetail::address(worker.as_ref()) == candidate.worker
        };
        let in_place = |candidate: &CandidateDetail| {
            let worker = workers.get(candidate.index);
            worker.is_some_and(|worker| is(worker, candidate))
        };
        if !candidates.iter().all(in_place) {
            candidates.retain_mut(|candidate| {
                let index = workers.iter().position(|worker| is(worker, candidate));
                index.map(|index| candidate.index = index).is_some()
            });
        }
        candidates
    }

    /// The cost the policy left for `worker`, if it weighed it. By the worker and not
    /// by the candidate's index, which is one among the workers the policy weighed
    /// (see [`Self::take_among`]).
    pub(crate) fn cost_of(&self, worker: &dyn Worker) -> Option<f64> {
        let address = CandidateDetail::address(worker);
        let candidates = self.0.lock();
        candidates.iter().find(|c| c.worker == address)?.cost
    }

    /// Leaves the `healthy` of `workers` with their load, each as `weighed` completes it.
    pub(crate) fn weigh(
        &self,
        workers: &[Arc<dyn Worker>],
        healthy: &[usize],
        weighed: impl Fn(usize, CandidateDetail) -> CandidateDetail,
    ) {
        let candidate = |&idx: &usize| {
            let load = CandidateDetail::of(idx, workers[idx].as_ref());
            weighed(idx, load)
        };
        self.set(healthy.iter().map(candidate).collect());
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
    /// placement layer records one decision per call. The selection is committed:
    /// whatever the policy keeps of its selections changes ([`Self::evaluate`] does
    /// the same evaluation without it).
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

    /// What [`Self::select_with_decision`] would select now, without committing it.
    /// A selection evaluates the candidates and then commits its choice: a session
    /// binding, a round-robin step, a tree insertion, a prediction in the KV event
    /// index, the worker's processed count. This entry only evaluates: it writes no
    /// state of the policy, of the workers or of anything policies share, counts no
    /// metric, and asks no store. A policy that breaks ties at random draws here too.
    ///
    /// A policy whose selection changes nothing answers with it. The default selects
    /// no worker, so a policy that does not say how it evaluates never changes state
    /// through this entry.
    async fn evaluate(
        &self,
        _workers: &[Arc<dyn Worker>],
        _info: &SelectWorkerInfo<'_>,
    ) -> (Option<usize>, RouteDecision) {
        (None, RouteDecision::branch(NOT_EVALUATED))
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

    /// For a shadow policy ([`ShadowedPolicy`]): the live policy selected
    /// `workers[selected]` for the request of `info`, right after this policy was
    /// asked about it through [`Self::evaluate`]. The policy takes the selection for
    /// its own, into the state a selection of its own would have left in the policy
    /// itself (a round-robin position, a text tree, a session binding), so that its
    /// state follows the real placement. It changes nothing else: no worker is
    /// counted or charged, nothing is predicted in the KV event index, no metric
    /// moves.
    fn follow_selection(
        &self,
        _workers: &[Arc<dyn Worker>],
        _info: &SelectWorkerInfo<'_>,
        _selected: usize,
    ) {
        // Default: no-op for policies that keep nothing of their selections
    }

    /// For a shadow policy: [`Self::on_dispatch`] of the live policy's request. DP
    /// rank mapping may have sent it to another worker than the selected one; a
    /// policy that pins sessions follows it there. Counts nothing. A shadow policy
    /// also hears [`Self::on_dispatch_failed`] and [`Self::on_request_complete`] of
    /// the live policy's requests, as they are.
    fn follow_dispatch(
        &self,
        _pool: &'static str,
        _headers: Option<&http::HeaderMap>,
        _worker: &Arc<dyn Worker>,
    ) {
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

    /// Get as Any for downcasting
    fn as_any(&self) -> &dyn std::any::Any;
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
    /// Where the policy leaves the candidates it weighed, set while the decisions of
    /// the request are recorded. Whether it is set never changes a selection.
    pub candidates: Option<&'a CandidateSink>,
    /// What the router tells the pool's shadow policy of the request. No policy reads
    /// it but [`ShadowedPolicy`].
    pub shadow: ShadowInputs,
}

/// What the router tells a pool's shadow policy of a request beyond what the live
/// policies are given. Nothing is prepared for a shadow alone: it is asked with the
/// live policies' routing text and tokens.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ShadowInputs {
    /// [`SelectWorkerInfo::tokens`] are encoded another way than the shadow routes by
    /// them (with the tokenizer's special tokens or without): it is asked without.
    pub other_encoding: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        core::{BasicWorkerBuilder, WorkerType},
        kv_index::{ExactHits, PrefixMatchProvider},
    };

    /// A KV event index in which each listed worker holds that many of a prompt's tokens.
    #[derive(Debug)]
    struct Index(&'static [(&'static str, u32)]);

    impl PrefixMatchProvider for Index {
        fn match_workers(&self, _: &[u32], workers: &[Arc<dyn Worker>]) -> Vec<Option<u32>> {
            let held = |worker: &Arc<dyn Worker>| {
                let listed = self.0.iter().find(|(url, _)| *url == worker.url());
                listed.map(|&(_, held)| held)
            };
            workers.iter().map(held).collect()
        }
    }

    /// An index whose account of its first worker is not that worker's exact events.
    #[derive(Debug)]
    struct Predicted(Index);

    impl PrefixMatchProvider for Predicted {
        fn match_workers(&self, tokens: &[u32], workers: &[Arc<dyn Worker>]) -> Vec<Option<u32>> {
            self.0.match_workers(tokens, workers)
        }

        fn match_exact(
            &self,
            tokens: &[u32],
            workers: &[Arc<dyn Worker>],
        ) -> (Vec<Option<u32>>, ExactHits) {
            let hits = self.match_workers(tokens, workers);
            let predicted = self.0 .0[0].0;
            let mut exact = ExactHits::default();
            for (index, (worker, hit)) in workers.iter().zip(&hits).enumerate() {
                if hit.is_some() && worker.url() != predicted {
                    exact.insert(index);
                }
            }
            (hits, exact)
        }
    }

    /// What the index predicts a worker holds is not its device cache's account: the
    /// policies place by it, and count the tokens it may hold as unknown.
    #[tokio::test]
    async fn a_predicted_hit_is_placed_by_and_counted_as_unknown() {
        const URLS: [&str; 2] = ["http://a:8000", "http://b:8000"];
        let workers: Vec<Arc<dyn Worker>> = URLS
            .map(|url| Arc::new(BasicWorkerBuilder::new(url).build()) as _)
            .into();
        let tokens: Vec<u32> = (0..100).collect();
        let info = SelectWorkerInfo {
            tokens: Some(&tokens),
            ..Default::default()
        };
        // `a` is predicted to hold 96 of the tokens; `b` holds 32 by its events.
        let index = || Arc::new(Predicted(Index(&[(URLS[0], 96), (URLS[1], 32)])));
        let lacks = |decision: RouteDecision| {
            let miss = decision.miss.unwrap();
            (miss.not_picked, miss.uncached, miss.unknown)
        };
        let agentic = AgenticPolicy::default();
        agentic.set_kv_events(index());
        let cache_aware = CacheAwarePolicy::with_config(CacheAwareConfig {
            eviction_interval_secs: 0,
            ..Default::default()
        });
        cache_aware.init_workers(&workers);
        cache_aware.set_kv_events(index());
        for policy in [&agentic as &dyn LoadBalancingPolicy, &cache_aware] {
            let (picked, decision) = policy.select_with_decision(&workers, &info).await;
            assert_eq!((picked, lacks(decision)), (Some(0), (0, 0, 100)));
        }
        // Picked over `a`, `b` lacks 68 tokens: `a` may hold them or not.
        workers[0].charge_prefill_tokens(1000);
        let (picked, decision) = agentic.select_with_decision(&workers, &info).await;
        assert_eq!((picked, lacks(decision)), (Some(1), (0, 0, 68)));
    }

    /// One selection: the policy, the worker it picked, its branch, the candidates it
    /// left for the decision record, and the tokens it says the worker lacks.
    type Pick = (
        &'static str,
        Option<usize>,
        &'static str,
        Vec<CandidateDetail>,
        Option<MissTokens>,
    );

    /// A fixed sequence of selections of each policy that weighs candidates, among
    /// workers `a`, `b` and `c` with 0, 1 and 2 requests in flight. No selection ties.
    async fn picks(recorded: bool) -> Vec<Pick> {
        const URLS: [&str; 3] = ["http://a:8000", "http://b:8000", "http://c:8000"];
        let workers = || -> Vec<Arc<dyn Worker>> {
            let prefill = WorkerType::Prefill {
                bootstrap_port: None,
            };
            let worker = |url| {
                BasicWorkerBuilder::new(url)
                    .worker_type(prefill.clone())
                    .build()
            };
            let workers: Vec<Arc<dyn Worker>> = URLS.map(|url| Arc::new(worker(url)) as _).into();
            workers[1].increment_load();
            (0..2).for_each(|_| workers[2].increment_load());
            workers
        };
        let session = |id: &str| {
            let mut headers = http::HeaderMap::new();
            headers.insert("x-session-id", id.parse().unwrap());
            headers
        };
        let (s1, s2) = (session("s1"), session("s2"));
        let tokens: Vec<u32> = (0..100).collect();
        let text = "x".repeat(400);
        let longer = format!("{text}{}", "y".repeat(400));
        let sink = CandidateSink::default();
        let mut picks = Vec::new();
        macro_rules! pick {
            ($policy:expr, $workers:expr, $($field:ident: $value:expr),*) => {{
                let info = SelectWorkerInfo {
                    $($field: Some($value),)*
                    candidates: recorded.then_some(&sink),
                    ..Default::default()
                };
                let (picked, decision) = $policy.select_with_decision(&$workers, &info).await;
                let pick = ($policy.name(), picked, decision.branch, sink.take(), decision.miss);
                picks.push(pick);
            }};
        }

        // agentic: a hit by the index, then by the text tree, each against the load.
        let (policy, w) = (AgenticPolicy::default(), workers());
        policy.set_kv_events(Arc::new(Index(&[(URLS[0], 96), (URLS[1], 0)])));
        pick!(policy, w, tokens: &tokens[..]);
        w[0].charge_prefill_tokens(1000);
        pick!(policy, w, tokens: &tokens[..]);
        pick!(policy, w, request_text: &text[..]);
        pick!(policy, w, request_text: &longer[..]);

        // cache_aware: its tree, the index, then imbalanced load.
        let config = CacheAwareConfig {
            eviction_interval_secs: 0,
            ..Default::default()
        };
        let (policy, w) = (CacheAwarePolicy::with_config(config), workers());
        policy.init_workers(&w);
        policy.set_kv_events(Arc::new(Index(&[(URLS[0], 0), (URLS[1], 80)])));
        pick!(policy, w, request_text: &text[..]);
        pick!(policy, w, request_text: &text[..]);
        pick!(policy, w, request_text: &longer[..], tokens: &tokens[..]);
        (0..40).for_each(|_| w[2].increment_load());
        pick!(policy, w, request_text: &longer[..]);

        // dp_sticky: a prefill pool by prefill load, a decode pool by live sessions.
        let (policy, w) = (
            SessionAffinityPolicy::dp_sticky_prefill(Default::default()),
            workers(),
        );
        pick!(policy, w, headers: &s1);
        pick!(policy, w, headers: &s1);
        pick!(policy, w, request_text: &text[..]);
        w[0].charge_prefill_tokens(2000);
        pick!(policy, w, headers: &s2, request_text: &text[..]);
        let (policy, w) = (SessionAffinityPolicy::dp_sticky(), workers());
        pick!(policy, w, headers: &s1);
        pick!(policy, w, headers: &s2);
        picks
    }

    /// Recording the candidates a policy weighed changes none of its selections.
    #[tokio::test]
    async fn policies_select_alike_with_and_without_the_decision_record() {
        let (plain, recorded) = (picks(false).await, picks(true).await);
        let selections = |picks: &[Pick]| -> Vec<_> {
            let selection = |(policy, picked, branch, ..): &Pick| (*policy, *picked, *branch);
            picks.iter().map(selection).collect()
        };
        let expected = [
            ("agentic", Some(0), "hit"),
            ("agentic", Some(1), "relocate"),
            ("agentic", Some(1), "text_miss"),
            ("agentic", Some(1), "text_hit"),
            ("cache_aware", Some(0), "relocate"),
            ("cache_aware", Some(0), "affinity"),
            ("cache_aware", Some(1), "kv_affinity"),
            ("cache_aware", Some(0), "imbalanced"),
            ("dp_sticky", Some(0), "new"),
            ("dp_sticky", Some(0), "hit"),
            ("dp_sticky", Some(0), "no_session"),
            ("dp_sticky", Some(1), "new"),
            ("dp_sticky", Some(0), "new"),
            ("dp_sticky", Some(1), "new"),
        ];
        assert_eq!(selections(&plain), expected);
        assert_eq!(selections(&recorded), expected);
        assert!(plain.iter().all(|pick| pick.3.is_empty()));

        // The policies that read the index say what the picked worker's device cache
        // lacks of the prompt, recorded or not; where they cannot tell, all of it.
        let lacks = |picks: &[Pick]| -> Vec<_> {
            let lacks = |pick: &Pick| {
                let miss = pick.4?;
                Some((miss.prompt, miss.not_picked, miss.uncached, miss.unknown))
            };
            picks.iter().map(lacks).collect()
        };
        let expected = [
            // `a` holds 96 of the 100 tokens; of the rest `c`, which the index knows
            // nothing of, may hold some. Then `b`, which holds none, is picked over `a`.
            Some((100, 0, 0, 4)),
            Some((100, 96, 0, 4)),
            // A request without tokens: its text's estimate.
            Some((100, 0, 0, 100)),
            Some((200, 0, 0, 200)),
            Some((100, 0, 0, 100)),
            Some((100, 0, 0, 100)),
            // `b` holds 80 and is picked.
            Some((100, 0, 0, 20)),
            // Under imbalanced load the index is not asked.
            Some((200, 0, 0, 200)),
            None,
            None,
            None,
            None,
            None,
            None,
        ];
        assert_eq!(lacks(&plain), expected);
        assert_eq!(lacks(&recorded), expected);

        // What each policy left: its candidates' load, cost and reusable tokens by tier.
        let left = |pick: usize| -> Vec<String> {
            let candidate = |(at, candidate): (usize, &CandidateDetail)| {
                assert_eq!(candidate.index, at);
                let (active, inflight) = (candidate.active, candidate.inflight_prefill);
                let mut said = format!(r#""active":{active},"inflight_prefill":{inflight}"#);
                if let Some(cost) = candidate.cost {
                    said += &format!(r#","cost":{cost:?}"#);
                }
                let tiers = [
                    ("gpu", candidate.gpu),
                    ("store", candidate.store),
                    ("predicted", candidate.predicted),
                ];
                for (tier, tokens) in tiers {
                    if let Some(tokens) = tokens {
                        said += &format!(r#","{tier}":{tokens}"#);
                    }
                }
                said + "}"
            };
            recorded[pick].3.iter().enumerate().map(candidate).collect()
        };
        let agentic_hit = [
            r#""active":0,"inflight_prefill":0,"cost":4.0,"gpu":96}"#,
            r#""active":1,"inflight_prefill":0,"cost":612.0,"gpu":0}"#,
            r#""active":2,"inflight_prefill":0,"cost":1124.0}"#,
        ];
        assert_eq!(left(0), agentic_hit);
        let agentic_text_hit = [
            r#""active":0,"inflight_prefill":1000,"cost":1200.0,"predicted":0}"#,
            r#""active":1,"inflight_prefill":0,"cost":612.0,"predicted":100}"#,
            r#""active":2,"inflight_prefill":0,"cost":1224.0,"predicted":0}"#,
        ];
        assert_eq!(left(3), agentic_text_hit);
        let tree_affinity = [
            r#""active":0,"inflight_prefill":0,"predicted":100}"#,
            r#""active":1,"inflight_prefill":0}"#,
            r#""active":2,"inflight_prefill":0}"#,
        ];
        assert_eq!(left(5), tree_affinity);
        let kv_affinity = [
            r#""active":0,"inflight_prefill":0,"cost":100.0,"gpu":0}"#,
            r#""active":1,"inflight_prefill":0,"cost":20.0,"gpu":80}"#,
            r#""active":2,"inflight_prefill":0}"#,
        ];
        assert_eq!(left(6), kv_affinity);
        let costs = |pick: usize| -> Vec<_> {
            let cost = |candidate: &CandidateDetail| candidate.cost.unwrap();
            recorded[pick].3.iter().map(cost).collect()
        };
        assert_eq!(costs(7), [0.0, 1.0, 42.0], "imbalanced: by load");
        assert_eq!(costs(8), [0.0, 512.0, 1024.0], "prefill: by prefill load");
        assert_eq!(costs(11), [2000.0, 512.0, 1024.0]);
        assert_eq!(costs(13), [1.0, 0.0, 0.0], "decode: by live sessions");
        // A session that stays on its worker weighs no one.
        assert!(recorded[9].3.is_empty());
    }

    /// Each token the picked worker lacks has one reason, and they add up.
    #[test]
    fn the_tokens_a_worker_lacks_are_split_by_why() {
        // Of a prompt of 100 tokens: what each of three workers' device cache holds,
        // None where its events do not say; what the picked worker's engine loads,
        // None where its store is silent; the picked worker; and the split into
        // not picked, store, uncached and unknown.
        type Case = ([Option<u64>; 3], Option<u64>, usize, [u64; 4]);
        let cases: [Case; 10] = [
            // The longest holder is picked: the rest is in no cache.
            ([Some(60), Some(20), Some(0)], Some(0), 0, [0, 0, 40, 0]),
            // Another worker holds more: the placement gave 40 up.
            ([Some(60), Some(20), Some(0)], Some(0), 1, [40, 0, 40, 0]),
            // The engine loads 50 past its own 20: 40 of them another device holds.
            ([Some(60), Some(20), Some(0)], Some(50), 1, [40, 10, 30, 0]),
            ([Some(60), Some(20), Some(0)], Some(30), 1, [40, 0, 40, 0]),
            ([Some(60), Some(20), Some(0)], Some(500), 2, [60, 40, 0, 0]),
            // A silent store, or a candidate without exact events, may hold the rest.
            ([Some(60), Some(20), Some(0)], None, 0, [0, 0, 0, 40]),
            ([Some(60), None, Some(0)], Some(10), 2, [60, 0, 0, 40]),
            // Nothing is known of the picked worker's own cache.
            ([Some(60), None, Some(0)], Some(10), 1, [0, 0, 0, 100]),
            // A hit never passes the prompt.
            ([Some(160), Some(120), Some(0)], Some(0), 2, [100, 0, 0, 0]),
            ([Some(160), Some(120), Some(0)], Some(0), 1, [0, 0, 0, 0]),
        ];
        for (held, loaded, chosen, split) in cases {
            let miss = MissTokens::of(100, chosen, &[0, 1, 2], |idx| held[idx], loaded);
            let reasons = [miss.not_picked, miss.store, miss.uncached, miss.unknown];
            assert_eq!(reasons, split, "{held:?} {loaded:?} {chosen}");
            let own = held[chosen].unwrap_or(0).min(100);
            assert_eq!((miss.prompt, reasons.iter().sum::<u64>()), (100, 100 - own));
        }
        // An unhealthy worker's cache is no one's loss.
        let miss = MissTokens::of(
            100,
            1,
            &[1, 2],
            |idx| [Some(60), Some(20), Some(0)][idx],
            None,
        );
        assert_eq!((miss.not_picked, miss.unknown), (0, 80));
    }

    /// A `dp_sticky` rebalance asks the inner policy, which leaves what it weighed.
    /// Where its pick is the session's own worker the request is a `hit`, and a hit
    /// leaves no candidates.
    #[tokio::test]
    async fn a_rebalance_that_keeps_the_session_leaves_no_candidates_of_its_selection() {
        let prefill = || WorkerType::Prefill {
            bootstrap_port: None,
        };
        let workers: Vec<Arc<dyn Worker>> = ["http://a:8000", "http://b:8000"]
            .map(|url| Arc::new(BasicWorkerBuilder::new(url).worker_type(prefill()).build()) as _)
            .into();
        workers[1].charge_prefill_tokens(1000);
        // A session moves once its worker carries more than half the least load.
        let policy = SessionAffinityPolicy::dp_sticky_prefill(DpStickyConfig {
            rebalance_factor: Some(0.5),
            ..Default::default()
        });
        let mut headers = http::HeaderMap::new();
        headers.insert("x-session-id", "s".parse().unwrap());
        let sink = CandidateSink::default();
        let info = SelectWorkerInfo {
            headers: Some(&headers),
            candidates: Some(&sink),
            ..Default::default()
        };
        let (picked, decision) = policy.select_with_decision(&workers, &info).await;
        assert_eq!((picked, decision.branch), (Some(0), "new"));
        assert_eq!(sink.take().len(), 2);
        // `a` now carries the least load itself: placed again, the session stays.
        workers[0].charge_prefill_tokens(100);
        let (picked, decision) = policy.select_with_decision(&workers, &info).await;
        assert_eq!((picked, decision.branch), (Some(0), "hit"));
        assert_eq!(sink.take(), Vec::new());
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
