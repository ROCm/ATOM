//! `agentic`: places each request on the worker (`url@rank`) with the lowest
//! prefill cost, weighing the prefix the worker's GPU KV cache holds, and what its
//! engine takes from the tiers below it at their weights, against the prefill queued
//! on it. [`AgenticCost`] scores snapshots and owns no state; [`AgenticPolicy`] feeds
//! it live hits and load and reports the prefill charge.

use std::sync::{Arc, OnceLock};

use async_trait::async_trait;
use dashmap::DashMap;
use rand::{seq::IteratorRandom, Rng};

use super::{
    get_healthy_worker_indices, normalize_model_key, tree::Tree, utils::PeriodicTask,
    LoadBalancingPolicy, RouteDecision, SelectWorkerInfo, NO_HEALTHY_WORKERS,
};
use crate::{
    core::Worker,
    kv_tiers::{effective_cached, TierWeights, TieredHit},
    policies::KvTiers,
};

/// Text bytes standing in for one token when a request's tokens are unknown.
const TEXT_BYTES_PER_TOKEN: usize = 4;

/// The agentic cost's weight:
///
/// ```text
/// cost = inflight_prefill_tokens + uncached_tokens
///      + request_token_equivalent * inflight_requests
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AgenticCost {
    /// Cost of one in-flight request, in tokens. The engine's `least_tokens`
    /// DP balancer weighs requests by `ATOM_DP_LB_REQ_EQUIV`; keep the two
    /// equal so the router and the engine rank a rank's load the same way.
    /// Default: 512.
    pub request_token_equivalent: u64,
}

impl Default for AgenticCost {
    fn default() -> Self {
        Self {
            request_token_equivalent: 512,
        }
    }
}

/// One eligible worker's inputs for this request, at `url@rank` granularity.
#[derive(Debug, Clone, Copy)]
pub struct Candidate {
    /// Index in the caller's worker list, preserved even after health filtering.
    pub worker_index: usize,
    /// Leading prompt tokens the worker's GPU KV cache is estimated to hold, with
    /// those its engine will take from a tier below it counted at that tier's
    /// weight. `None` means unknown and receives no cache credit; `Some(0)` is a
    /// known miss. Both stay eligible.
    pub cached_tokens: Option<usize>,
    /// Tokens assigned to this worker whose prefill has not completed.
    pub inflight_prefill_tokens: usize,
    /// Requests assigned to this worker that have not completed.
    pub inflight_requests: usize,
}

/// The candidate selected: its cost, and the prompt tokens its credit does not cover.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Selection {
    pub worker_index: usize,
    pub uncached_tokens: usize,
    /// Integer token-equivalent cost. Widen before arithmetic so large counters
    /// neither wrap nor lose the one-token differences used to rank workers.
    pub cost: u128,
}

impl AgenticCost {
    /// Score one candidate.
    pub fn score(&self, prompt_tokens: usize, candidate: &Candidate) -> Selection {
        let uncached_tokens = prompt_tokens.saturating_sub(candidate.cached_tokens.unwrap_or(0));
        Selection {
            worker_index: candidate.worker_index,
            uncached_tokens,
            cost: candidate.inflight_prefill_tokens as u128
                + uncached_tokens as u128
                + u128::from(self.request_token_equivalent) * candidate.inflight_requests as u128,
        }
    }

    /// Select the lowest-cost eligible worker, breaking ties uniformly at random.
    ///
    /// An empty candidate list returns `None`. The caller remains responsible for
    /// worker health, session affinity, rank mapping and charging the final placement.
    pub fn select_worker(
        &self,
        prompt_tokens: usize,
        candidates: &[Candidate],
    ) -> Option<Selection> {
        self.select_with_rng(prompt_tokens, candidates, &mut rand::rng())
    }

    fn select_with_rng(
        &self,
        prompt_tokens: usize,
        candidates: &[Candidate],
        rng: &mut impl Rng,
    ) -> Option<Selection> {
        let scored = candidates
            .iter()
            .map(|candidate| self.score(prompt_tokens, candidate));
        let best = scored.clone().map(|selection| selection.cost).min()?;
        scored
            .filter(|selection| selection.cost == best)
            .choose(rng)
    }
}

/// Configuration for the `agentic` policy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AgenticConfig {
    pub cost: AgenticCost,
    /// With `--kv-events`, what a token a worker's engine takes from a tier below its
    /// device cache counts for in the cost, against one on its device: `--kv-share-weight`,
    /// `--kv-host-weight` and `--kv-storage-weight`. At 0 a tier is not asked.
    pub tier_weights: TierWeights,
    /// Seconds between text tree evictions; 0 never evicts.
    pub eviction_interval_secs: u64,
    /// Characters each worker keeps in the text tree after an eviction, as
    /// `cache_aware`'s `max_tree_size`: the cap is per worker, not per tree.
    pub max_tree_size: usize,
}

impl Default for AgenticConfig {
    fn default() -> Self {
        Self {
            cost: AgenticCost::default(),
            tier_weights: TierWeights::default(),
            eviction_interval_secs: 120,
            max_tree_size: 1 << 26,
        }
    }
}

/// Where a selection's cache hits came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Hits {
    Index,
    Text,
    Unmatched,
}

/// The `agentic` routing policy.
///
/// A request the KV event index can match takes its hits from the KV tiers: what
/// each worker's device cache holds, and what its engine will copy in from its share
/// group, restore from its host memory and load from the store it reads, each
/// counted at its tier's weight. The worker selected is charged what it computes,
/// the prompt less every tier's tokens. Others (without tokens, with media, or
/// with no candidate's events indexed) take their hits from a text tree of the
/// requests this policy placed, which only credits the healthy candidate holding
/// the longest text match.
#[derive(Debug)]
pub struct AgenticPolicy {
    cost: AgenticCost,
    tier_weights: TierWeights,
    kv_tiers: OnceLock<KvTiers>,
    trees: Arc<DashMap<String, Arc<Tree>>>,
    _eviction_task: Option<PeriodicTask>,
}

impl AgenticPolicy {
    pub fn new(config: AgenticConfig) -> Self {
        let trees = Arc::new(DashMap::<String, Arc<Tree>>::new());
        let eviction_task = (config.eviction_interval_secs > 0).then(|| {
            let trees = Arc::clone(&trees);
            PeriodicTask::spawn(
                config.eviction_interval_secs,
                "AgenticEviction",
                move || {
                    for tree in trees.iter() {
                        tree.evict_tenant_by_size(config.max_tree_size);
                    }
                },
            )
        });
        Self {
            cost: config.cost,
            tier_weights: config.tier_weights,
            kv_tiers: OnceLock::new(),
            trees,
            _eviction_task: eviction_task,
        }
    }

    /// Credits cache hits from the KV tiers from now on: the KV event index, and the
    /// stores the workers read.
    pub(crate) fn set_kv_tiers(&self, tiers: KvTiers) {
        let _ = self.kv_tiers.set(tiers);
    }

    /// What the tiers below a worker's device cache count for in the cost.
    #[cfg(test)]
    pub(crate) fn tier_weights(&self) -> TierWeights {
        self.tier_weights
    }

    /// Forgets a removed worker's text in every tree.
    pub(crate) fn remove_worker_by_url(&self, url: &str) {
        for tree in self.trees.iter() {
            tree.remove_tenant(url);
        }
    }

    fn tree(&self, worker: &dyn Worker) -> Arc<Tree> {
        let key = normalize_model_key(worker.model_id());
        if let Some(tree) = self.trees.get(key) {
            return tree.clone();
        }
        self.trees
            .entry(key.to_string())
            .or_insert_with(|| Arc::new(Tree::new()))
            .clone()
    }
}

impl Default for AgenticPolicy {
    fn default() -> Self {
        Self::new(AgenticConfig::default())
    }
}

/// Tokens estimated for the first `bytes` bytes of a request's text.
fn estimated_tokens(bytes: usize) -> usize {
    bytes.div_ceil(TEXT_BYTES_PER_TOKEN)
}

/// Each worker's hit in `tree`: the healthy candidate holding the longest text match
/// holds the prompt's tokens in proportion to the text it matched, and every other
/// worker none. The routing text omits `tools` and `tool_calls`, so a byte estimate of
/// the match would not be in the prompt's units.
fn text_hits(
    tree: &Tree,
    text: &str,
    prompt_tokens: usize,
    workers: &[Arc<dyn Worker>],
    healthy: &[usize],
) -> Vec<Option<usize>> {
    let candidates: Vec<&str> = healthy.iter().map(|&idx| workers[idx].url()).collect();
    let matched = tree.prefix_match_among(text, &candidates);
    let cached = if matched.input_char_count == 0 {
        0
    } else {
        prompt_tokens * matched.matched_char_count / matched.input_char_count
    };
    workers
        .iter()
        .map(|worker| {
            let holds = matched.matched_char_count > 0 && worker.url() == matched.tenant.as_ref();
            Some(if holds { cached } else { 0 })
        })
        .collect()
}

#[async_trait]
impl LoadBalancingPolicy for AgenticPolicy {
    async fn select_with_decision(
        &self,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo<'_>,
    ) -> (Option<usize>, RouteDecision) {
        let healthy = get_healthy_worker_indices(workers);
        if healthy.is_empty() {
            return (None, RouteDecision::branch(NO_HEALTHY_WORKERS));
        }
        let tokens = info.tokens.filter(|tokens| !tokens.is_empty());
        let text = info.request_text.filter(|text| !text.is_empty());
        let prompt_tokens = match (tokens, text) {
            (Some(tokens), _) => tokens.len(),
            (None, Some(text)) => estimated_tokens(text.len()),
            (None, None) => 0,
        };
        // The index cannot match media.
        let matchable = tokens.filter(|_| !info.carries_media);
        let tiers = self.kv_tiers.get();
        let tiered = match matchable.zip(tiers) {
            Some((tokens, tiers)) => {
                let hits = tiers.tiered_hits(tokens, workers, &self.tier_weights);
                Some(hits.await).filter(|hits| healthy.iter().any(|&idx| hits[idx].is_some()))
            }
            None => None,
        };
        // A token of a tier below the device counts at the tier's weight: what the
        // workers are ranked by. The one selected is charged by what it will hold. A hit
        // that counts for anything is credited one token at least, so that `miss` is of
        // candidates that hold nothing the policy counts.
        let credited = |hit: &TieredHit| {
            let credit = effective_cached(hit, &self.tier_weights);
            (credit.round() as usize).max(usize::from(credit > 0.0))
        };
        let index_hits = tiered
            .as_ref()
            .map(|hits| hits.iter().map(|hit| hit.as_ref().map(credited)).collect());
        let tree = text.map(|_| self.tree(workers[healthy[0]].as_ref()));
        let (source, hits): (Hits, Vec<Option<usize>>) =
            match (index_hits, text.zip(tree.as_deref())) {
                (Some(hits), _) => (Hits::Index, hits),
                (None, Some((text, tree))) => (
                    Hits::Text,
                    text_hits(tree, text, prompt_tokens, workers, &healthy),
                ),
                (None, None) => (Hits::Unmatched, vec![None; workers.len()]),
            };

        let candidates: Vec<Candidate> = healthy
            .iter()
            .map(|&idx| Candidate {
                worker_index: idx,
                cached_tokens: hits[idx].map(|cached| cached.min(prompt_tokens)),
                inflight_prefill_tokens: workers[idx].prefill_tokens(),
                inflight_requests: workers[idx].load(),
            })
            .collect();
        let Some(selection) = self.cost.select_worker(prompt_tokens, &candidates) else {
            return (None, RouteDecision::branch(NO_HEALTHY_WORKERS));
        };
        let selected = workers[selection.worker_index].as_ref();
        if let (Some(tokens), Some(tiers)) = (matchable, tiers) {
            tiers.on_routed(tokens, selected);
        }
        if let (Some(text), Some(tree)) = (text, &tree) {
            tree.insert(text, selected.url());
        }
        selected.increment_processed();

        let longest = candidates
            .iter()
            .filter_map(|candidate| candidate.cached_tokens)
            .max()
            .unwrap_or(0);
        let reused = prompt_tokens - selection.uncached_tokens;
        // The selected worker computes what neither its device cache holds nor its
        // engine takes from a tier below it, and its queue is charged that alone: a
        // restore, a copy or a load waits on memory or a store while the GPU serves
        // others. Its engine reports all of them cached. A store that did not answer
        // is taken to hold nothing, and the decision then carries no estimate: what the
        // engine loads from it is not known.
        let held = (tiered.as_ref()).and_then(|hits| hits[selection.worker_index]);
        let cached = held.map_or(reused, |hit| {
            let held = hit.cached().unwrap_or_else(|| hit.on_device());
            (held as usize).min(prompt_tokens)
        });
        let ratio =
            |tokens: usize| (prompt_tokens > 0).then(|| tokens as f64 / prompt_tokens as f64);
        let answered = held.is_none_or(|hit| hit.stored.is_some());
        let estimate = ratio(cached).filter(|_| answered);
        let selected_known = hits[selection.worker_index].is_some();
        let (branch, estimated_hit_ratio) = match source {
            Hits::Index if longest == 0 => ("miss", estimate.filter(|_| selected_known)),
            // Another candidate is credited more: its queue outweighed the reuse, whatever
            // the tiers the selected one takes its own from.
            Hits::Index if reused != longest => ("relocate", estimate.filter(|_| selected_known)),
            Hits::Index if held.is_some_and(|hit| hit.shared > 0) => ("shared", estimate),
            Hits::Index if held.is_some_and(|hit| hit.host > 0) => ("host", estimate),
            Hits::Index => ("hit", estimate),
            Hits::Text if longest == 0 => ("text_miss", None),
            Hits::Text if reused == longest => ("text_hit", ratio(reused)),
            Hits::Text => ("text_relocate", None),
            Hits::Unmatched => ("unmatched", None),
        };
        let decision = RouteDecision {
            branch,
            match_ratio: (source != Hits::Unmatched)
                .then(|| ratio(longest))
                .flatten(),
            estimated_hit_ratio,
            prefill_tokens: Some(prompt_tokens - cached),
        };
        (Some(selection.worker_index), decision)
    }

    fn name(&self) -> &'static str {
        "agentic"
    }

    fn needs_request_text(&self) -> bool {
        true
    }

    fn wants_tokens(&self) -> bool {
        true
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering;

    use rand::{rngs::StdRng, SeedableRng};

    use super::*;
    use crate::{
        core::BasicWorkerBuilder,
        kv_index::PrefixMatchProvider,
        policies::tiers::testing::{stores, Pool},
    };

    fn candidate(index: usize, cached: Option<usize>, queued: usize, requests: usize) -> Candidate {
        Candidate {
            worker_index: index,
            cached_tokens: cached,
            inflight_prefill_tokens: queued,
            inflight_requests: requests,
        }
    }

    fn score(prompt_tokens: usize, candidate: &Candidate) -> Selection {
        AgenticCost::default().score(prompt_tokens, candidate)
    }

    fn select_worker(prompt_tokens: usize, candidates: &[Candidate]) -> Option<Selection> {
        AgenticCost::default().select_worker(prompt_tokens, candidates)
    }

    #[test]
    fn cache_reuse_wins_until_waiting_cost_exceeds_recomputation() {
        let mut workers = [
            candidate(3, Some(96_000), 10_000, 1),
            candidate(7, Some(0), 0, 1),
        ];
        assert_eq!(
            select_worker(100_000, &workers),
            Some(Selection {
                worker_index: 3,
                uncached_tokens: 4_000,
                cost: 14_512,
            })
        );
        workers[0].inflight_prefill_tokens = 120_000;
        assert_eq!(select_worker(100_000, &workers).unwrap().worker_index, 7);
    }

    #[test]
    fn request_pressure_can_outweigh_a_cache_hit() {
        let workers = [candidate(0, Some(512), 0, 2), candidate(1, Some(0), 0, 0)];
        let selected = select_worker(1_024, &workers).unwrap();
        assert_eq!((selected.worker_index, selected.cost), (1, 1_024));

        let requests_free = AgenticCost {
            request_token_equivalent: 0,
        };
        let selected = requests_free.select_worker(1_024, &workers).unwrap();
        assert_eq!((selected.worker_index, selected.cost), (0, 512));
    }

    #[test]
    fn unknown_hits_stay_eligible_without_cache_credit() {
        let unknown = candidate(4, None, 0, 0);
        assert_eq!(
            score(128, &unknown),
            score(128, &candidate(4, Some(0), 0, 0))
        );
        let busy = candidate(9, Some(128), 1_000, 0);
        let selected = select_worker(128, &[unknown, busy]).unwrap();
        assert_eq!((selected.worker_index, selected.uncached_tokens), (4, 128));
    }

    #[test]
    fn hit_credit_never_exceeds_the_prompt() {
        let worker = candidate(0, Some(1_000), 42, 1);
        for prompt in [0, 128, 1_000] {
            let selected = score(prompt, &worker);
            assert_eq!((selected.uncached_tokens, selected.cost), (0, 554));
        }
    }

    #[test]
    fn large_counters_preserve_order_without_overflow() {
        let workers = [
            candidate(0, Some(0), usize::MAX, usize::MAX),
            candidate(1, Some(0), usize::MAX - 1, usize::MAX),
        ];
        let selected = select_worker(usize::MAX, &workers).unwrap();
        assert_eq!(selected.worker_index, 1);
        assert_eq!(selected.cost, usize::MAX as u128 * 514 - 1);
    }

    #[test]
    fn ties_only_choose_minimum_cost_workers_without_list_order_bias() {
        let workers = [
            candidate(2, None, 0, 0),
            candidate(5, Some(512), 0, 1),
            candidate(8, Some(0), 0, 0),
            candidate(11, Some(0), 1, 0),
        ];
        let cost = AgenticCost::default();
        let mut rng = StdRng::seed_from_u64(17);
        let mut counts = [0; 3];
        for _ in 0..3_000 {
            let selected = cost.select_with_rng(1_024, &workers, &mut rng).unwrap();
            assert_eq!(selected.cost, 1_024);
            match selected.worker_index {
                2 => counts[0] += 1,
                5 => counts[1] += 1,
                8 => counts[2] += 1,
                other => panic!("non-minimum worker selected: {other}"),
            }
        }
        assert!(
            counts.iter().all(|&count| (800..1_200).contains(&count)),
            "{counts:?}"
        );
    }

    #[test]
    fn empty_candidates_return_no_selection() {
        assert_eq!(select_worker(128, &[]), None);
    }

    /// The KV event index's hits by worker URL (unlisted workers are not indexed),
    /// recording the prompts routed to each worker. As the index does, it leaves a
    /// tier that counts for nothing out of a hit.
    #[derive(Debug, Default)]
    struct Index {
        hits: Vec<(&'static str, TieredHit)>,
        routed: std::sync::Mutex<Vec<(usize, String)>>,
    }

    impl PrefixMatchProvider for Index {
        fn tiered_hits(
            &self,
            _tokens: &[u32],
            workers: &[Arc<dyn Worker>],
            weights: &TierWeights,
        ) -> Vec<Option<TieredHit>> {
            let hit = |w: &Arc<dyn Worker>| self.hits.iter().find(|(url, _)| *url == w.url());
            let counted = |&(_, hit): &(&str, TieredHit)| TieredHit {
                host: if weights.host > 0.0 { hit.host } else { 0 },
                shared: if weights.shared > 0.0 { hit.shared } else { 0 },
                ..hit
            };
            workers.iter().map(|w| hit(w).map(counted)).collect()
        }

        fn on_routed(&self, tokens: &[u32], worker: &dyn Worker) {
            let routed = (tokens.len(), worker.url().to_string());
            self.routed.lock().unwrap().push(routed);
        }
    }

    /// A hit of `device` tokens on the device, `host` in host memory past them and
    /// `shared` in the share group past those.
    fn hit(device: u32, host: u32, shared: u32) -> TieredHit {
        TieredHit {
            device,
            host,
            shared,
            stored: Some(0),
        }
    }

    fn tiered(hits: Vec<(&'static str, TieredHit)>) -> Arc<Index> {
        Arc::new(Index {
            hits,
            ..Index::default()
        })
    }

    fn index(hits: Vec<(&'static str, u32)>) -> Arc<Index> {
        let on_device = |(url, device)| (url, hit(device, 0, 0));
        tiered(hits.into_iter().map(on_device).collect())
    }

    fn weighing(
        request_token_equivalent: u64,
        tier_weights: TierWeights,
        tiers: Option<KvTiers>,
    ) -> AgenticPolicy {
        let cost = AgenticCost {
            request_token_equivalent,
        };
        let config = AgenticConfig {
            cost,
            tier_weights,
            eviction_interval_secs: 0,
            ..AgenticConfig::default()
        };
        let policy = AgenticPolicy::new(config);
        if let Some(tiers) = tiers {
            policy.set_kv_tiers(tiers);
        }
        policy
    }

    fn agentic(request_token_equivalent: u64, index: Option<&Arc<Index>>) -> AgenticPolicy {
        let tiers = index.map(|index| KvTiers::new(index.clone(), None));
        weighing(request_token_equivalent, TierWeights::default(), tiers)
    }

    const A: &str = "http://a:8000";
    const B: &str = "http://b:8000";

    fn workers() -> Vec<Arc<dyn Worker>> {
        [A, B]
            .into_iter()
            .map(|url| Arc::new(BasicWorkerBuilder::new(url).build()) as Arc<dyn Worker>)
            .collect()
    }

    type Outcome = (Option<usize>, &'static str, Option<f64>, Option<usize>);

    async fn decide(p: &AgenticPolicy, w: &[Arc<dyn Worker>], i: &SelectWorkerInfo<'_>) -> Outcome {
        let (selected, d) = p.select_with_decision(w, i).await;
        (selected, d.branch, d.estimated_hit_ratio, d.prefill_tokens)
    }

    #[tokio::test]
    async fn kv_event_hits_hold_until_queued_prefill_outweighs_them() {
        let workers = workers();
        let index = index(vec![(A, 96), (B, 0)]);
        let policy = agentic(512, Some(&index));
        let tokens: Vec<u32> = (0..100).collect();
        let info = SelectWorkerInfo {
            tokens: Some(&tokens),
            ..Default::default()
        };
        assert!(policy.wants_tokens() && policy.needs_request_text());
        let hit = (Some(0), "hit", Some(0.96), Some(4));
        assert_eq!(decide(&policy, &workers, &info).await, hit);

        // 97 queued plus 4 to prefill on a, against all 100 on b.
        workers[0].charge_prefill_tokens(97);
        let relocate = (Some(1), "relocate", Some(0.0), Some(100));
        assert_eq!(decide(&policy, &workers, &info).await, relocate);
        workers[0].release_prefill_tokens(97);

        // One in-flight request weighs 512 tokens unless configured otherwise.
        workers[0].increment_load();
        assert_eq!(decide(&policy, &workers, &info).await.0, Some(1));
        let requests_free = agentic(0, Some(&index));
        assert_eq!(decide(&requests_free, &workers, &info).await, hit);

        // Every placement predicts its tokens on the selected worker.
        let routed = index.routed.lock().unwrap().clone();
        let routed: Vec<_> = routed.iter().map(|(t, url)| (*t, url.as_str())).collect();
        assert_eq!(routed, [(100, A), (100, B), (100, B), (100, A)]);

        // Unhealthy workers are never selected.
        workers[0].set_healthy(false);
        let miss = (Some(1), "miss", Some(0.0), Some(100));
        assert_eq!(decide(&policy, &workers, &info).await, miss);
        workers[1].set_healthy(false);
        let none = (None, NO_HEALTHY_WORKERS, None, None);
        assert_eq!(decide(&policy, &workers, &info).await, none);
    }

    /// A token a worker's engine takes from a tier below its device cache counts at
    /// the tier's weight in the cost, and the worker selected is charged what it
    /// computes: the prompt less what it holds and takes.
    #[tokio::test]
    async fn tokens_of_the_tiers_below_the_device_count_at_their_weights() {
        let workers = workers();
        let tokens: Vec<u32> = (0..100).collect();
        let info = SelectWorkerInfo {
            tokens: Some(&tokens),
            ..Default::default()
        };
        // a's device cache holds 20 of the 100 tokens and its host memory the 60 that
        // follow; b's device cache holds 60.
        let hosted = || tiered(vec![(A, hit(20, 60, 0)), (B, hit(60, 0, 0))]);
        let host = |host| TierWeights {
            host,
            ..Default::default()
        };
        let decided = |weights, queued: usize| {
            let (workers, info) = (&workers, &info);
            async move {
                let tiers = KvTiers::new(hosted(), None);
                let policy = weighing(512, weights, Some(tiers));
                workers[0].charge_prefill_tokens(queued);
                let outcome = decide(&policy, workers, info).await;
                workers[0].release_prefill_tokens(queued);
                outcome
            }
        };
        // 100 − (20 + 0.9 × 60) = 26 to pay on a, against 40 on b: a restores the 60
        // and computes 20, and its engine reports 80 cached.
        let restores = (Some(0), "host", Some(0.8), Some(20));
        assert_eq!(decided(host(0.9), 0).await, restores);
        // 15 queued on a turn that around: 41 against 40.
        let relocate = (Some(1), "relocate", Some(0.6), Some(40));
        assert_eq!(decided(host(0.9), 15).await, relocate);
        // At half a token each, a pays 50; at nothing, the default, its host memory is
        // not asked.
        let on_device = (Some(1), "hit", Some(0.6), Some(40));
        assert_eq!(decided(host(0.5), 0).await, on_device);
        assert_eq!(decided(TierWeights::default(), 0).await, on_device);

        // The same of what a's engine copies in from its share group.
        let shared = tiered(vec![(A, hit(20, 0, 60)), (B, hit(60, 0, 0))]);
        let weights = TierWeights {
            shared: 0.9,
            ..Default::default()
        };
        let policy = weighing(512, weights, Some(KvTiers::new(shared, None)));
        let copies = (Some(0), "shared", Some(0.8), Some(20));
        assert_eq!(decide(&policy, &workers, &info).await, copies);

        // A worker that copies and restores is `shared`: 20 + 0.9 × 30 + 0.9 × 20 = 65
        // against b's 60, and its engine reports all 70 cached.
        let both = tiered(vec![(A, hit(20, 20, 30)), (B, hit(60, 0, 0))]);
        let weights = TierWeights {
            host: 0.9,
            shared: 0.9,
            ..Default::default()
        };
        let policy = weighing(512, weights, Some(KvTiers::new(both, None)));
        let copies = (Some(0), "shared", Some(0.7), Some(30));
        assert_eq!(decide(&policy, &workers, &info).await, copies);
    }

    /// `shared` and `host` are of a selected worker that is credited the most. One that
    /// restores some tokens and is selected because the queue of a worker that holds
    /// more outweighs them is a `relocate`, as before the tiers counted.
    #[tokio::test]
    async fn a_worker_selected_over_one_that_holds_more_is_a_relocation_whatever_it_restores() {
        let workers = workers();
        let tokens: Vec<u32> = (0..100).collect();
        let info = SelectWorkerInfo {
            tokens: Some(&tokens),
            ..Default::default()
        };
        // a holds 20 on its device and 10 in host memory: 25 at half a token each, 75 to
        // pay. b holds 60, with 50 queued: 90.
        let hosted = tiered(vec![(A, hit(20, 10, 0)), (B, hit(60, 0, 0))]);
        let weights = TierWeights {
            host: 0.5,
            ..Default::default()
        };
        let policy = weighing(512, weights, Some(KvTiers::new(hosted, None)));
        workers[1].charge_prefill_tokens(50);
        let relocate = (Some(0), "relocate", Some(0.3), Some(70));
        assert_eq!(decide(&policy, &workers, &info).await, relocate);
        workers[1].release_prefill_tokens(50);
        // Without the queue b is selected for what its device holds.
        let on_device = (Some(1), "hit", Some(0.6), Some(40));
        assert_eq!(decide(&policy, &workers, &info).await, on_device);
    }

    /// Tokens that count for less than half a token are still held: the worker that
    /// restores them is not a `miss`, whose estimate is of nothing.
    #[tokio::test]
    async fn a_hit_that_counts_for_less_than_a_token_is_not_a_miss() {
        let workers = workers();
        let tokens: Vec<u32> = (0..100).collect();
        let info = SelectWorkerInfo {
            tokens: Some(&tokens),
            ..Default::default()
        };
        // 16 tokens in a's host memory at 0.02 each: 0.32 of a token.
        let hosted = tiered(vec![(A, hit(0, 16, 0)), (B, hit(0, 0, 0))]);
        let weights = TierWeights {
            host: 0.02,
            ..Default::default()
        };
        let policy = weighing(512, weights, Some(KvTiers::new(hosted, None)));
        let restores = (Some(0), "host", Some(0.16), Some(84));
        assert_eq!(decide(&policy, &workers, &info).await, restores);
        // With nothing held anywhere it is a miss, of which the estimate is 0.
        let empty = tiered(vec![(A, hit(0, 0, 0)), (B, hit(0, 0, 0))]);
        let policy = weighing(512, weights, Some(KvTiers::new(empty, None)));
        let (_, branch, estimate, charged) = decide(&policy, &workers, &info).await;
        assert_eq!((branch, estimate, charged), ("miss", Some(0.0), Some(100)));
    }

    /// What a worker's engine will load from the store it reads counts at the storage
    /// weight, past what its device cache will hold.
    #[tokio::test]
    async fn tokens_a_worker_loads_from_its_store_count_at_the_storage_weight() {
        let workers = workers();
        let tokens: Vec<u32> = (0..100).collect();
        let info = SelectWorkerInfo {
            tokens: Some(&tokens),
            ..Default::default()
        };
        // The store holds the prompt's first 80 tokens, in chunks of 10, for both
        // workers; a's device cache holds 20 and b's 60.
        let outcome = |stored: f64, answers: bool| {
            let (workers, info) = (&workers, &info);
            async move {
                let pool = Arc::new(Pool::default());
                pool.held.store(8, Ordering::Relaxed);
                pool.fail.store(!answers, Ordering::Relaxed);
                let stores = stores(pool.clone(), &[A, B], 10, 0).await;
                let index = index(vec![(A, 20), (B, 60)]);
                let weights = TierWeights {
                    stored,
                    ..Default::default()
                };
                let policy = weighing(512, weights, Some(KvTiers::new(index, Some(stores))));
                let outcome = decide(&policy, workers, info).await;
                (outcome, pool.asked.load(Ordering::Relaxed))
            }
        };
        // 20 + 0.5 × 60 on a against 60 + 0.5 × 20 on b: b loads 20, computes 20, and
        // its engine reports 80 cached. The store is asked once.
        let loads = (Some(1), "hit", Some(0.8), Some(20));
        assert_eq!(outcome(0.5, true).await, (loads, 1));
        // At a weight of 1 a load is as good as a device hit: 80 on either, a tie.
        let (tie, _) = outcome(1.0, true).await;
        assert_eq!((tie.2, tie.3), (Some(0.8), Some(20)));
        // At nothing the store is not asked.
        let on_device = (Some(1), "hit", Some(0.6), Some(40));
        assert_eq!(outcome(0.0, true).await, (on_device, 0));
        // A store that does not answer counts for nothing: b by what its device holds,
        // charged the 40 its device does not. What its engine then loads is not known,
        // so the decision carries no estimate.
        let unanswered = (Some(1), "hit", None, Some(40));
        assert_eq!(outcome(0.5, false).await, (unanswered, 1));
    }

    #[tokio::test]
    async fn requests_the_index_cannot_match_fall_back_to_the_text_tree() {
        let workers = workers();
        workers[0].increment_load();
        let text = "x".repeat(400);
        let longer = format!("{text}{}", "y".repeat(400));
        let no_tokens = |text| SelectWorkerInfo {
            request_text: Some(text),
            ..Default::default()
        };

        // Without tokens the prompt is estimated at 4 bytes a token; the first request
        // lands by load and teaches the tree, and the next turn is credited its prefix.
        let policy = agentic(512, None);
        let first = (Some(1), "text_miss", None, Some(100));
        assert_eq!(decide(&policy, &workers, &no_tokens(&text)).await, first);
        let next = (Some(1), "text_hit", Some(0.5), Some(100));
        assert_eq!(decide(&policy, &workers, &no_tokens(&longer)).await, next);
        // Worker 1 placed the shared prefix first; worker 0, sharing it, is credited it.
        workers[1].set_healthy(false);
        let [joins, asks] = ["z", "w"].map(|tail| format!("{text}{}", tail.repeat(400)));
        let joined = (Some(0), "text_miss", None, Some(200));
        assert_eq!(decide(&policy, &workers, &no_tokens(&joins)).await, joined);
        let shared = (Some(0), "text_hit", Some(0.5), Some(100));
        assert_eq!(decide(&policy, &workers, &no_tokens(&asks)).await, shared);
        workers[1].set_healthy(true);

        // Media, and tokens without indexed events, use the tree too, with the tokens
        // as the prompt; only the request without media predicts its blocks.
        let index = index(vec![]);
        let policy = agentic(512, Some(&index));
        let tokens: Vec<u32> = (0..10).collect();
        let media = SelectWorkerInfo {
            tokens: Some(&tokens),
            request_text: Some(&text),
            carries_media: true,
            ..Default::default()
        };
        let media_miss = (Some(1), "text_miss", None, Some(10));
        assert_eq!(decide(&policy, &workers, &media).await, media_miss);
        let unindexed = SelectWorkerInfo {
            carries_media: false,
            ..media.clone()
        };
        let tree_hit = (Some(1), "text_hit", Some(1.0), Some(0));
        assert_eq!(decide(&policy, &workers, &unindexed).await, tree_hit);
        assert_eq!(index.routed.lock().unwrap().len(), 1);
        // The credit is the prompt's tokens in the matched share of the text, not the
        // matched bytes / 4: 20 tokens, half the text matched, 10 left to prefill.
        let more_tokens: Vec<u32> = (0..20).collect();
        let next_turn = SelectWorkerInfo {
            tokens: Some(&more_tokens),
            request_text: Some(&longer),
            ..Default::default()
        };
        let share = (Some(1), "text_hit", Some(0.5), Some(10));
        assert_eq!(decide(&policy, &workers, &next_turn).await, share);

        let nothing = (Some(1), "unmatched", None, Some(0));
        assert_eq!(
            decide(&policy, &workers, &Default::default()).await,
            nothing
        );
    }
}
