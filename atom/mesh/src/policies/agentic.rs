//! `agentic`: places each request on the worker (`url@rank`) with the lowest
//! prefill cost, weighing the prefix the worker's GPU KV cache holds, and what its
//! engine will load from the store it reads at `--kv-storage-weight`, against the
//! prefill queued on it and, where one is set, the fixed cost of a load. [`AgenticCost`]
//! scores snapshots and owns no state; [`AgenticPolicy`] feeds it live hits and load and
//! reports the prefill charge.

use std::sync::{Arc, OnceLock};

use async_trait::async_trait;
use dashmap::DashMap;
use rand::{seq::IteratorRandom, Rng};

use super::{
    get_healthy_worker_indices, normalize_model_key, tiers::KvTiers, tree::Tree,
    utils::PeriodicTask, LoadBalancingPolicy, RouteDecision, SelectWorkerInfo, NO_HEALTHY_WORKERS,
};
use crate::{
    core::Worker,
    kv_tiers::{effective_cached, TieredHit},
};

/// The agentic cost's weights:
///
/// ```text
/// cost = inflight_prefill_tokens + uncached_tokens
///      + request_token_equivalent * inflight_requests
///      + store_load_cost      (a worker whose engine would load from its store)
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AgenticCost {
    /// Cost of one in-flight request, in tokens. The engine's `least_tokens`
    /// DP balancer weighs requests by `ATOM_DP_LB_REQ_EQUIV`; keep the two
    /// equal so the router and the engine rank a rank's load the same way.
    /// Default: 512.
    pub request_token_equivalent: u64,
    /// What a load from the store costs its request, in tokens of prefill queue,
    /// whatever the load's size: the engine fetches the blocks before it schedules
    /// the request. A worker whose engine would load part of the prompt is charged
    /// it once, so with a store every worker reads a request leaves a worker whose
    /// device holds all the store does of its prefix only for a queue longer than a
    /// load. A worker whose device holds less than the store loads the rest and is
    /// charged like any other. Default: 0, a load costs what `--kv-storage-weight`
    /// takes off its tokens and no more.
    pub store_load_cost: u64,
    /// The most tokens one request is charged to its worker's prefill queue. An
    /// engine that prefills a long prompt in chunks gives it that many tokens of a
    /// step and no more, so what it computes past them is not ahead of the requests
    /// that follow. Default: 0, the request is charged all it computes.
    pub prefill_charge_cap: u64,
}

impl Default for AgenticCost {
    fn default() -> Self {
        Self {
            request_token_equivalent: super::DEFAULT_REQUEST_TOKEN_EQUIVALENT,
            store_load_cost: 0,
            prefill_charge_cap: 0,
        }
    }
}

/// One eligible worker's inputs for this request, at `url@rank` granularity.
#[derive(Debug, Clone, Copy)]
pub struct Candidate {
    /// Index in the caller's worker list, preserved even after health filtering.
    pub worker_index: usize,
    /// Leading prompt tokens the worker's GPU KV cache is estimated to hold, with
    /// those its engine will load from the store it reads counted at
    /// `--kv-storage-weight`. `None` means unknown and receives no cache credit;
    /// `Some(0)` is a known miss. Both stay eligible.
    pub cached_tokens: Option<usize>,
    /// Tokens assigned to this worker whose prefill has not completed.
    pub inflight_prefill_tokens: usize,
    /// Requests assigned to this worker that have not completed.
    pub inflight_requests: usize,
    /// Whether the worker's engine would load some of `cached_tokens` from the store
    /// it reads: it is then charged `store_load_cost`.
    pub loads_from_store: bool,
}

impl Candidate {
    /// `worker`'s in-flight prefill tokens and requests, at `worker_index`, with
    /// nothing to load from a store.
    pub fn of(worker_index: usize, worker: &dyn Worker, cached_tokens: Option<usize>) -> Self {
        Self {
            worker_index,
            cached_tokens,
            inflight_prefill_tokens: worker.prefill_tokens(),
            inflight_requests: worker.load(),
            loads_from_store: false,
        }
    }
}

/// A candidate's cost, and the prompt tokens its credit does not cover.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Selection {
    pub worker_index: usize,
    pub uncached_tokens: usize,
    /// Integer token-equivalent cost. Widen before arithmetic so large counters
    /// neither wrap nor lose the one-token differences used to rank workers.
    pub cost: u128,
}

impl AgenticCost {
    /// The cost's in-flight term: `inflight_prefill_tokens +
    /// request_token_equivalent * inflight_requests`. `dp_sticky` places
    /// prefill sessions by it too.
    pub fn inflight_load(&self, candidate: &Candidate) -> u128 {
        candidate.inflight_prefill_tokens as u128
            + u128::from(self.request_token_equivalent) * candidate.inflight_requests as u128
    }

    /// What `candidate` costs a request of `prompt_tokens` by its cache alone, its
    /// queue aside: the prompt tokens its credit does not cover, and a load from its
    /// store. The `hit` and `relocate` branches are told apart by it.
    pub fn reuse_cost(&self, prompt_tokens: usize, candidate: &Candidate) -> u128 {
        let uncached_tokens = prompt_tokens.saturating_sub(candidate.cached_tokens.unwrap_or(0));
        let load = if candidate.loads_from_store {
            u128::from(self.store_load_cost)
        } else {
            0
        };
        uncached_tokens as u128 + load
    }

    /// Score one candidate.
    pub fn score(&self, prompt_tokens: usize, candidate: &Candidate) -> Selection {
        let uncached_tokens = prompt_tokens.saturating_sub(candidate.cached_tokens.unwrap_or(0));
        Selection {
            worker_index: candidate.worker_index,
            uncached_tokens,
            cost: self.inflight_load(candidate) + self.reuse_cost(prompt_tokens, candidate),
        }
    }

    /// What a request that computes `tokens` is charged to its worker's prefill queue:
    /// `tokens`, up to `prefill_charge_cap` where one is set.
    pub fn charged(&self, tokens: usize) -> usize {
        match usize::try_from(self.prefill_charge_cap) {
            Ok(0) | Err(_) => tokens,
            Ok(cap) => tokens.min(cap),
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
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AgenticConfig {
    pub cost: AgenticCost,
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
/// A request the KV event index can match takes its hits from the KV tiers: what each
/// worker's device cache holds, and, where a store counts (`--kv-storage-weight`), what
/// its engine will load from the store it reads, counted at that weight, with the
/// cost of a load (`--agentic-store-load-cost`) on a worker that would load; what it
/// would copy in from its share group is not counted. The worker selected is charged
/// what it computes, the prompt less both, up to the cap on a request's charge
/// (`--agentic-prefill-charge-cap`). Others (without tokens,
/// with media or a salt, or with no candidate's events indexed) take their hits from a
/// text tree of the requests this policy placed, which only credits the healthy candidate
/// holding the longest text match. A request its engine reads no cached block for is
/// credited nothing, by the index or by the tree.
#[derive(Debug)]
pub struct AgenticPolicy {
    cost: AgenticCost,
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
            kv_tiers: OnceLock::new(),
            trees,
            _eviction_task: eviction_task,
        }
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
    bytes.div_ceil(super::TEXT_BYTES_PER_TOKEN)
}

/// Each worker's hit in `tree`: the healthy candidate holding the longest text match
/// holds the prompt's tokens in proportion to the text it matched, and every other
/// worker none. The routing text omits `tools` and `tool_calls`, so a byte estimate of
/// the match would not be in the prompt's units. The text's first
/// `salt_digest_char_count` characters are its salt's digest, no part of the prompt: the
/// match counts from after them, so the text of another salt matches nothing.
fn text_hits(
    tree: &Tree,
    text: &str,
    salt_digest_char_count: usize,
    prompt_tokens: usize,
    workers: &[Arc<dyn Worker>],
    healthy: &[usize],
) -> Vec<Option<usize>> {
    let candidates: Vec<&str> = healthy.iter().map(|&idx| workers[idx].url()).collect();
    let matched = tree
        .prefix_match_among(text, &candidates)
        .past_front(salt_digest_char_count);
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
        let prompt_tokens = match (tokens, info.prompt_text_len()) {
            (Some(tokens), _) => tokens.len(),
            (None, Some(text_len)) => estimated_tokens(text_len),
            (None, None) => 0,
        };
        // The index and the stores match neither media nor a prompt whose blocks its
        // engine keys with a salt or does not read.
        let matchable = info.matchable_tokens();
        // What each worker's engine will take the prompt's start from: its device cache
        // and, where a store counts, the stores it reads, None there where one that could
        // add to its device gave no answer, and none before it adds. At a weight of 0, the
        // default, no store is asked.
        let tiered = match matchable.zip(self.kv_tiers.get()) {
            Some((tokens, tiers)) => {
                let hits = tiers.tiered_hits(tokens, workers).await;
                let indexed = healthy.iter().any(|&idx| hits[idx].is_some());
                indexed.then_some((tiers, hits))
            }
            None => None,
        };
        // A token the engine will load counts at the store's weight: what the workers are
        // ranked by. The one selected is charged by what it will hold. A hit that counts
        // for anything is credited one token at least, so that `miss` is of candidates
        // that hold nothing the policy counts.
        let index_hits: Option<Vec<Option<usize>>> = tiered.as_ref().map(|(tiers, hits)| {
            let credited = |hit: &TieredHit| {
                let credit = effective_cached(hit, tiers.weights());
                (credit.round() as usize).max(usize::from(credit > 0.0))
            };
            hits.iter().map(|hit| hit.as_ref().map(credited)).collect()
        });
        let tree = text.map(|_| self.tree(workers[healthy[0]].as_ref()));
        // A request its engine reads no cached block for is credited nothing a worker
        // holds; the tree still learns where it went.
        let credited = info.matchable_text().zip(tree.as_deref());
        let (source, hits) = match (index_hits, credited) {
            (Some(hits), _) => (Hits::Index, hits),
            (None, Some((text, tree))) => {
                let salt_digest_char_count = info.salt_digest_char_count();
                let hits = text_hits(
                    tree,
                    text,
                    salt_digest_char_count,
                    prompt_tokens,
                    workers,
                    &healthy,
                );
                (Hits::Text, hits)
            }
            (None, None) => (Hits::Unmatched, vec![None; workers.len()]),
        };

        // What a worker's device holds of the prompt by the index, and whether its engine
        // would load more from its store: a load, whatever its size, is charged its cost.
        let tiered_hit = |idx: usize| tiered.as_ref().and_then(|(_, hits)| hits[idx]);
        let on_device = |idx: usize| tiered_hit(idx).map(|hit| hit.device);
        let loads_from_store = |idx: usize| tiered_hit(idx).is_some_and(|hit| hit.stored > Some(0));
        let candidates: Vec<Candidate> = healthy
            .iter()
            .map(|&idx| Candidate {
                loads_from_store: loads_from_store(idx),
                ..Candidate::of(
                    idx,
                    workers[idx].as_ref(),
                    hits[idx].map(|cached| cached.min(prompt_tokens)),
                )
            })
            .collect();
        let Some(selection) = self.cost.select_worker(prompt_tokens, &candidates) else {
            return (None, RouteDecision::branch(NO_HEALTHY_WORKERS));
        };
        let selected = workers[selection.worker_index].as_ref();
        if let (Some(tokens), Some(tiers)) = (matchable, self.kv_tiers.get()) {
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
        // The selected worker computes what neither its device cache holds nor its engine
        // loads from its store, and its queue is charged that alone, up to the cap on a
        // request's charge: a load waits on a store while the GPU serves others. Its engine
        // reports both cached. Where a store it reads that could add to its device gave no
        // answer, and none before it adds, its stores are taken to hold nothing, and the
        // decision carries no estimate: what the engine loads is not known.
        let held = tiered_hit(selection.worker_index);
        let cached = match held {
            Some(hit) => (hit.cached().unwrap_or(hit.device) as usize).min(prompt_tokens),
            None => reused,
        };
        let ratio =
            |tokens: usize| (prompt_tokens > 0).then(|| tokens as f64 / prompt_tokens as f64);
        let answered = held.is_none_or(|hit| hit.stored.is_some());
        let estimate = ratio(cached).filter(|_| answered);
        let selected_known = hits[selection.worker_index].is_some();
        // By its cache alone another candidate costs the request less than the selected
        // one, what it would compute and a load from its store counted: that candidate's
        // queue outweighed the difference. Credits alone do not tell: a candidate credited
        // more may lose to the cost of its load with no queue anywhere.
        let reuse_cost = |candidate: &Candidate| self.cost.reuse_cost(prompt_tokens, candidate);
        let cheapest_reuse = candidates.iter().map(reuse_cost).min();
        let selected_reuse = (candidates.iter())
            .find(|candidate| candidate.worker_index == selection.worker_index)
            .map(reuse_cost);
        let costs_more_by_its_cache = selected_reuse > cheapest_reuse;
        // The selected worker loads from its store what another candidate's device holds:
        // with a store's tokens counted in full the two are credited alike, and the other's
        // queue outweighed the load as it outweighs the reuse where it costs less.
        let longest_on_device = healthy.iter().filter_map(|&idx| on_device(idx)).max();
        let left_a_device_hit = loads_from_store(selection.worker_index)
            && on_device(selection.worker_index) < longest_on_device;
        let (branch, estimated_hit_ratio) = match source {
            Hits::Index if longest == 0 => ("miss", estimate.filter(|_| selected_known)),
            // Another candidate costs less by its cache alone, or holds on its device what
            // the selected one loads: its queue outweighed that, whatever the selected one
            // loads.
            Hits::Index if costs_more_by_its_cache || left_a_device_hit => {
                ("relocate", estimate.filter(|_| selected_known))
            }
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
            prefill_tokens: Some(self.cost.charged(prompt_tokens - cached)),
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

    /// Credits cache hits from the KV tiers from now on: what the index knows of each
    /// worker's device cache, and what the stores hold where a token of them counts. A
    /// worker's share group counts for nothing here: `--kv-share-weight` does not change
    /// where the policy places a request.
    fn set_kv_tiers(&self, tiers: &KvTiers) {
        let _ = self.kv_tiers.set(tiers.without_shared());
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering;

    use rand::{rngs::StdRng, SeedableRng};

    use super::{
        super::{
            tiers::testing::{stores, Pool},
            PrefixCacheUse,
        },
        *,
    };
    use crate::{core::BasicWorkerBuilder, kv_index::PrefixMatchProvider, kv_tiers::TierWeights};

    fn candidate(index: usize, cached: Option<usize>, queued: usize, requests: usize) -> Candidate {
        Candidate {
            worker_index: index,
            cached_tokens: cached,
            inflight_prefill_tokens: queued,
            inflight_requests: requests,
            loads_from_store: false,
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
            ..AgenticCost::default()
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

    /// A worker whose engine would load from its store pays `store_load_cost` once,
    /// whatever it loads: of two workers credited alike, the one whose device holds the
    /// prefix keeps the request until its queue is longer by a load.
    #[test]
    fn a_load_from_the_store_costs_its_worker_a_fixed_charge() {
        let cost = AgenticCost {
            store_load_cost: 40,
            ..AgenticCost::default()
        };
        let loading = Candidate {
            loads_from_store: true,
            ..candidate(1, Some(100), 0, 0)
        };
        let picked = |candidates: &[Candidate]| {
            let selection = cost.select_worker(100, candidates).expect("a candidate");
            (selection.worker_index, selection.cost)
        };
        // 41 queued on the device hit against a load of 40.
        assert_eq!(picked(&[candidate(0, Some(100), 41, 0), loading]), (1, 40));
        // 39 queued against the same load: the device hit keeps it.
        assert_eq!(picked(&[candidate(0, Some(100), 39, 0), loading]), (0, 39));
        // Without the charge a load is free, as before, and the in-flight term that
        // `dp_sticky` places by has none of it.
        let free = AgenticCost::default();
        assert_eq!(
            (free.store_load_cost, free.score(100, &loading).cost),
            (0, 0)
        );
        assert_eq!(cost.inflight_load(&loading), 0);
    }

    /// A request is charged what it computes up to the cap, where one is set.
    #[test]
    fn a_request_is_charged_no_more_than_the_cap() {
        let capped = AgenticCost {
            prefill_charge_cap: 8192,
            ..AgenticCost::default()
        };
        assert_eq!(capped.charged(300_000), 8192);
        assert_eq!(capped.charged(8192), 8192);
        assert_eq!(capped.charged(100), 100);
        assert_eq!(capped.charged(0), 0);
        let uncapped = AgenticCost::default();
        assert_eq!(
            (uncapped.prefill_charge_cap, uncapped.charged(300_000)),
            (0, 300_000)
        );
    }

    #[test]
    fn empty_candidates_return_no_selection() {
        assert_eq!(select_worker(128, &[]), None);
    }

    /// The KV event index's hits by worker URL (unlisted workers are not indexed),
    /// recording the prompts routed to each worker and the weights it is asked at.
    #[derive(Debug, Default)]
    struct Index {
        hits: Vec<(&'static str, u32)>,
        routed: std::sync::Mutex<Vec<(usize, String)>>,
        asked: std::sync::Mutex<Vec<TierWeights>>,
    }

    impl PrefixMatchProvider for Index {
        fn tiered_hits(
            &self,
            _tokens: &[u32],
            workers: &[Arc<dyn Worker>],
            weights: &TierWeights,
        ) -> Vec<Option<TieredHit>> {
            self.asked.lock().unwrap().push(*weights);
            let hit = |w: &Arc<dyn Worker>| self.hits.iter().find(|(url, _)| *url == w.url());
            let on_device = |&(_, device): &(&str, u32)| TieredHit {
                device,
                shared: 0,
                stored: Some(0),
            };
            workers.iter().map(|w| hit(w).map(on_device)).collect()
        }

        fn on_routed(&self, tokens: &[u32], worker: &dyn Worker) {
            let routed = (tokens.len(), worker.url().to_string());
            self.routed.lock().unwrap().push(routed);
        }
    }

    fn index(hits: Vec<(&'static str, u32)>) -> Arc<Index> {
        Arc::new(Index {
            hits,
            ..Index::default()
        })
    }

    fn agentic(request_token_equivalent: u64, index: Option<&Arc<Index>>) -> AgenticPolicy {
        let cost = AgenticCost {
            request_token_equivalent,
            ..AgenticCost::default()
        };
        priced(cost, index)
    }

    /// `agentic` with `cost`, on `index`'s hits where there is one.
    fn priced(cost: AgenticCost, index: Option<&Arc<Index>>) -> AgenticPolicy {
        let config = AgenticConfig {
            cost,
            eviction_interval_secs: 0,
            ..AgenticConfig::default()
        };
        let policy = AgenticPolicy::new(config);
        if let Some(index) = index {
            policy.set_kv_tiers(&KvTiers::new(index.clone(), None, TierWeights::default()));
        }
        policy
    }

    /// The one pool of a store, holding the first `held` chunks of a prompt.
    fn pool(held: usize) -> Arc<Pool> {
        let pool = Arc::new(Pool::default());
        pool.held.store(held, Ordering::Relaxed);
        pool
    }

    /// `agentic(512, ..)` over `index` and the store of `pool`, a token of which counts
    /// `weight`: `readers` read it in chunks of `chunk` tokens and load no fewer.
    async fn storing(
        index: &Arc<Index>,
        pool: &Arc<Pool>,
        readers: &[&str],
        chunk: u32,
        weight: f64,
    ) -> AgenticPolicy {
        let policy = agentic(512, None);
        let stores = stores(pool.clone(), readers, chunk, chunk).await;
        let weights = TierWeights {
            shared: 0.0,
            stored: weight,
        };
        policy.set_kv_tiers(&KvTiers::new(index.clone(), Some(stores), weights));
        policy
    }

    /// `priced(cost, ..)` over `index` and the store of `pool`, a token of which counts in
    /// full: `readers` read it in chunks of 10 tokens and load no fewer.
    async fn priced_storing(
        cost: AgenticCost,
        index: &Arc<Index>,
        pool: &Arc<Pool>,
        readers: &[&str],
    ) -> AgenticPolicy {
        let policy = priced(cost, None);
        let stores = stores(pool.clone(), readers, 10, 10).await;
        let weights = TierWeights {
            shared: 0.0,
            stored: 1.0,
        };
        policy.set_kv_tiers(&KvTiers::new(index.clone(), Some(stores), weights));
        policy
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

    /// A worker's share group counts for nothing, whatever `--kv-share-weight` is: the
    /// index is asked at a share weight of 0, and at the store's own.
    #[tokio::test]
    async fn a_share_group_counts_for_nothing() {
        let workers = workers();
        let index = index(vec![(A, 20), (B, 60)]);
        let policy = agentic(512, None);
        let bound = TierWeights {
            shared: 1.0,
            stored: 0.5,
        };
        policy.set_kv_tiers(&KvTiers::new(index.clone(), None, bound));
        let tokens: Vec<u32> = (0..100).collect();
        let info = SelectWorkerInfo {
            tokens: Some(&tokens),
            ..Default::default()
        };
        let hit = (Some(1), "hit", Some(0.6), Some(40));
        assert_eq!(decide(&policy, &workers, &info).await, hit);
        let want = TierWeights {
            shared: 0.0,
            stored: 0.5,
        };
        assert_eq!(*index.asked.lock().unwrap(), [want]);
    }

    /// What a worker's engine will load from the store it reads counts at the store's
    /// weight, past what its device cache holds, and the worker selected is charged what
    /// it computes: the prompt less what it holds and loads.
    #[tokio::test]
    async fn tokens_a_worker_loads_from_its_store_count_at_the_storage_weight() {
        let workers = workers();
        let tokens: Vec<u32> = (0..100).collect();
        let info = SelectWorkerInfo {
            tokens: Some(&tokens),
            ..Default::default()
        };
        // The store both workers read, in chunks of 10 tokens, holds the prompt's first 80
        // tokens; a's device cache holds 20 and b's 60.
        let decided = |weight: f64, answers: bool| {
            let (workers, info) = (&workers, &info);
            async move {
                let pool = pool(8);
                pool.fail.store(!answers, Ordering::Relaxed);
                let index = index(vec![(A, 20), (B, 60)]);
                let policy = storing(&index, &pool, &[A, B], 10, weight).await;
                let outcome = decide(&policy, workers, info).await;
                (outcome, pool.asked.load(Ordering::Relaxed))
            }
        };
        // At half a token each: 20 + 0.5 × 60 = 50 on a, 60 + 0.5 × 20 = 70 on b. b loads
        // the 20 and computes 20, and its engine reports 80 cached. The store is asked
        // once.
        let loads = (Some(1), "hit", Some(0.8), Some(20));
        assert_eq!(decided(0.5, true).await, (loads, 1));
        // At 1 a load is as good as a device hit: both are credited 80 and charged 20,
        // and one is selected at random. b, whose device holds the more, is a `hit`; a
        // loads what b's device holds, a `relocate`.
        let ((selected, branch, estimate, charged), _) = decided(1.0, true).await;
        let expected = if selected == Some(1) {
            "hit"
        } else {
            "relocate"
        };
        assert_eq!((branch, estimate, charged), (expected, Some(0.8), Some(20)));
        // At 0, the default, no store is asked.
        let on_device = (Some(1), "hit", Some(0.6), Some(40));
        assert_eq!(decided(0.0, true).await, (on_device, 0));
        // A store that gives no answer counts for nothing, and the decision has no
        // estimate: b by what its device holds.
        let unanswered = (Some(1), "hit", None, Some(40));
        assert_eq!(decided(0.5, false).await, (unanswered, 1));
    }

    /// A request whose blocks its engine keys by more than its tokens, a salt or media,
    /// is credited nothing by its tokens: the index is not asked, nor a store, and no
    /// block is predicted. The tree places it by its text. One its engine reads no cached
    /// block for is credited nothing by its text either, and the tree still learns where
    /// it went.
    #[tokio::test]
    async fn a_request_is_credited_only_what_its_engine_will_use() {
        let workers = workers();
        let tokens: Vec<u32> = (0..100).collect();
        // By its tokens b, whose device holds 60 of them, loads 20 more from the store.
        let index = index(vec![(A, 20), (B, 60)]);
        let pool = pool(8);
        let policy = storing(&index, &pool, &[A, B], 10, 0.5).await;
        let matched = SelectWorkerInfo {
            tokens: Some(&tokens),
            ..Default::default()
        };
        let loads = (Some(1), "hit", Some(0.8), Some(20));
        assert_eq!(decide(&policy, &workers, &matched).await, loads);
        let consulted = || {
            let asked = index.asked.lock().unwrap().len();
            let routed = index.routed.lock().unwrap().len();
            (asked, pool.asked.load(Ordering::Relaxed), routed)
        };
        assert_eq!(consulted(), (1, 1, 1));

        // The text of a request with a salt starts with the salt's digest.
        let salted = format!(
            "{}{}",
            PrefixCacheUse::salt_digest("tenant-a"),
            "a".repeat(400)
        );
        let texts = [salted, "b".repeat(400), "c".repeat(400)];
        let unmatched = [
            SelectWorkerInfo {
                prefix_cache: PrefixCacheUse::Salted,
                ..matched.clone()
            },
            SelectWorkerInfo {
                carries_media: true,
                ..matched.clone()
            },
        ];
        for (info, text) in unmatched.iter().zip(&texts) {
            // Without text nothing is credited: the whole prompt is charged.
            let (_, branch, estimate, charged) = decide(&policy, &workers, info).await;
            assert_eq!((branch, estimate, charged), ("unmatched", None, Some(100)));
            let with_text = SelectWorkerInfo {
                request_text: Some(text.as_str()),
                ..info.clone()
            };
            let (_, branch, estimate, charged) = decide(&policy, &workers, &with_text).await;
            assert_eq!((branch, estimate, charged), ("text_miss", None, Some(100)));
            let (_, branch, estimate, charged) = decide(&policy, &workers, &with_text).await;
            assert_eq!(
                (branch, estimate, charged),
                ("text_hit", Some(1.0), Some(0))
            );
        }
        let unread = SelectWorkerInfo {
            prefix_cache: PrefixCacheUse::Unread,
            request_text: Some(texts[2].as_str()),
            ..matched.clone()
        };
        for _ in 0..2 {
            let (_, branch, estimate, charged) = decide(&policy, &workers, &unread).await;
            assert_eq!((branch, estimate, charged), ("unmatched", None, Some(100)));
        }
        // So is one that has a salt too, without text and with the text the tree holds
        // under its salt.
        let both = SelectWorkerInfo {
            prefix_cache: PrefixCacheUse::SaltedUnread,
            ..matched.clone()
        };
        let held = SelectWorkerInfo {
            request_text: Some(texts[0].as_str()),
            ..both.clone()
        };
        for info in [&both, &held] {
            let (_, branch, estimate, charged) = decide(&policy, &workers, info).await;
            assert_eq!((branch, estimate, charged), ("unmatched", None, Some(100)));
        }
        // The tree learned where it went: the same text without tokens is that worker's.
        let known = SelectWorkerInfo {
            request_text: Some(texts[2].as_str()),
            ..Default::default()
        };
        let (_, branch, estimate, _) = decide(&policy, &workers, &known).await;
        assert_eq!((branch, estimate), ("text_hit", Some(1.0)));
        assert_eq!(consulted(), (1, 1, 1));
    }

    /// The text tree keeps the texts of one salt apart from every other's, as an engine
    /// keeps their blocks: a request is credited what a worker served of its own salt's
    /// texts, counted from after the salt's digest, which is no part of its prompt. One
    /// its engine reads no cached block for leaves its text under its salt.
    #[tokio::test]
    async fn a_salted_request_is_credited_only_the_texts_of_its_salt() {
        use PrefixCacheUse::{ByTokens, Salted, SaltedUnread};
        fn of(text: &str, prefix_cache: PrefixCacheUse) -> SelectWorkerInfo<'_> {
            SelectWorkerInfo {
                request_text: Some(text),
                prefix_cache,
                ..Default::default()
            }
        }
        let salted =
            |salt: &str, prompt: &str| format!("{}{prompt}", PrefixCacheUse::salt_digest(salt));
        let workers = workers();
        workers[0].increment_load();
        let policy = agentic(512, None);

        // The prompt is estimated from its own 400 bytes, not from the digest's too.
        let prompt = "p".repeat(400);
        let own = salted("tenant-a", &prompt);
        let miss = (Some(1), "text_miss", None, Some(100));
        assert_eq!(decide(&policy, &workers, &of(&own, Salted)).await, miss);
        let hit = (Some(1), "text_hit", Some(1.0), Some(0));
        assert_eq!(decide(&policy, &workers, &of(&own, Salted)).await, hit);
        // The first request of another salt matches nothing of it, though the two digests
        // start alike; nor does another prompt of the same salt, whose digest is the same;
        // nor the prompt without a salt.
        let others = [
            (salted("tenant-b", &prompt), Salted),
            (salted("tenant-a", &"q".repeat(400)), Salted),
            (prompt.clone(), ByTokens),
        ];
        for (text, prefix_cache) in &others {
            let decided = decide(&policy, &workers, &of(text, *prefix_cache)).await;
            assert_eq!(decided, miss, "{prefix_cache:?} {}", &text[..30]);
        }
        // A prompt of the salt that starts as the first is credited the share it matched,
        // as the same text without a salt would be.
        let half = salted(
            "tenant-a",
            &format!("{}{}", &prompt[..200], "r".repeat(200)),
        );
        let shared = (Some(1), "text_hit", Some(0.5), Some(50));
        assert_eq!(decide(&policy, &workers, &of(&half, Salted)).await, shared);

        // A request with a salt that its engine reads no cached block for is credited
        // nothing, and the tree learns where its text went under its salt: the same text
        // without a salt is not credited there, the same salt is.
        workers[1].increment_load();
        workers[1].increment_load();
        let unread = salted("tenant-c", &"s".repeat(400));
        let unmatched = (Some(0), "unmatched", None, Some(100));
        let both = of(&unread, SaltedUnread);
        assert_eq!(decide(&policy, &workers, &both).await, unmatched);
        let plain = "s".repeat(400);
        let elsewhere = (Some(0), "text_miss", None, Some(100));
        let unsalted = of(&plain, ByTokens);
        assert_eq!(decide(&policy, &workers, &unsalted).await, elsewhere);
        let held = (Some(0), "text_hit", Some(1.0), Some(0));
        assert_eq!(decide(&policy, &workers, &of(&unread, Salted)).await, held);
    }

    /// A worker selected because the queue of one that is credited more outweighs the
    /// reuse is a `relocate`, whatever it loads from its store.
    #[tokio::test]
    async fn a_worker_selected_over_one_that_holds_more_is_a_relocation_whatever_it_loads() {
        let workers = workers();
        let tokens: Vec<u32> = (0..100).collect();
        let info = SelectWorkerInfo {
            tokens: Some(&tokens),
            ..Default::default()
        };
        // The store holds the prompt's first 30 tokens. a holds 20 on its device and loads
        // the 10 that follow: 25 at half a token each, 75 to pay. b holds 60 and loads
        // nothing, with 50 queued: 90.
        let index = index(vec![(A, 20), (B, 60)]);
        let policy = storing(&index, &pool(3), &[A, B], 10, 0.5).await;
        workers[1].charge_prefill_tokens(50);
        let relocate = (Some(0), "relocate", Some(0.3), Some(70));
        assert_eq!(decide(&policy, &workers, &info).await, relocate);
        workers[1].release_prefill_tokens(50);
        // Without the queue b is selected for what its device holds.
        let on_device = (Some(1), "hit", Some(0.6), Some(40));
        assert_eq!(decide(&policy, &workers, &info).await, on_device);
    }

    /// With a store's tokens counted in full every worker that reads it is credited
    /// alike. The load's cost then decides: a request leaves a worker whose device
    /// holds all the store does of its prefix only for a queue longer than a load, and
    /// that is a `relocate`.
    #[tokio::test]
    async fn a_request_leaves_its_device_hit_only_for_a_queue_longer_than_a_load() {
        let workers = workers();
        let tokens: Vec<u32> = (0..100).collect();
        let info = SelectWorkerInfo {
            tokens: Some(&tokens),
            ..Default::default()
        };
        // The store both read holds the prompt's first 80 tokens. a's device holds them
        // too; b's holds none, and b would load the 80. Either computes 20.
        let index = index(vec![(A, 80), (B, 0)]);
        let cost = AgenticCost {
            store_load_cost: 40,
            ..AgenticCost::default()
        };
        let pool = pool(8);
        let policy = priced_storing(cost, &index, &pool, &[A, B]).await;
        let stays = (Some(0), "hit", Some(0.8), Some(20));
        assert_eq!(decide(&policy, &workers, &info).await, stays);
        // 39 queued on a against b's load of 40: a keeps it.
        workers[0].charge_prefill_tokens(39);
        assert_eq!(decide(&policy, &workers, &info).await, stays);
        workers[0].release_prefill_tokens(39);
        // 41 queued: b costs less. Its engine loads the 80 and reports them cached.
        workers[0].charge_prefill_tokens(41);
        let leaves = (Some(1), "relocate", Some(0.8), Some(20));
        assert_eq!(decide(&policy, &workers, &info).await, leaves);
        // Without the cost a single queued token moves it, and it is a `relocate` too.
        workers[0].release_prefill_tokens(40);
        let free = priced_storing(AgenticCost::default(), &index, &pool, &[A, B]).await;
        assert_eq!(decide(&free, &workers, &info).await, leaves);
        workers[0].release_prefill_tokens(1);
        // A store that gives no answer is taken to hold nothing: no load, no cost. b alone
        // reads it; a's device holds 80 with 81 queued, so b costs less (100 against 101)
        // unless it is charged a load (140).
        pool.fail.store(true, Ordering::Relaxed);
        let policy = priced_storing(cost, &index, &pool, &[B]).await;
        workers[0].charge_prefill_tokens(81);
        let unanswered = (Some(1), "relocate", None, Some(100));
        assert_eq!(decide(&policy, &workers, &info).await, unanswered);
        workers[0].release_prefill_tokens(81);
    }

    /// The branch goes by what the selection weighed. Only a reads a store, which holds
    /// 80 of the prompt; b's device holds 60. a is credited more, but with a load cost of
    /// 40 it costs more by its cache alone (20 + 40 against 40): b is selected with no
    /// queue anywhere, and that is a `hit`, not a move off a better worker.
    #[tokio::test]
    async fn a_worker_kept_for_the_cost_of_another_s_load_is_a_hit() {
        let workers = workers();
        let tokens: Vec<u32> = (0..100).collect();
        let info = SelectWorkerInfo {
            tokens: Some(&tokens),
            ..Default::default()
        };
        let index = index(vec![(A, 0), (B, 60)]);
        let cost = AgenticCost {
            store_load_cost: 40,
            ..AgenticCost::default()
        };
        let pool = pool(8);
        let policy = priced_storing(cost, &index, &pool, &[A]).await;
        let kept = (Some(1), "hit", Some(0.6), Some(40));
        assert_eq!(decide(&policy, &workers, &info).await, kept);
        // Without the cost a is the cheaper (20 against 40): it loads from its store what
        // b's device holds part of, which is a `relocate`.
        let free = priced_storing(AgenticCost::default(), &index, &pool, &[A]).await;
        let loads = (Some(0), "relocate", Some(0.8), Some(20));
        assert_eq!(decide(&free, &workers, &info).await, loads);
    }

    /// The load cost keeps a request on a worker that would load nothing. A holder whose
    /// device is short of the store's prefix loads the rest, and is charged the load like
    /// any other worker: one queued token then moves the request off it.
    #[tokio::test]
    async fn a_holder_that_loads_the_rest_is_charged_the_load_too() {
        let workers = workers();
        let tokens: Vec<u32> = (0..100).collect();
        let info = SelectWorkerInfo {
            tokens: Some(&tokens),
            ..Default::default()
        };
        // The store both read holds 80; a's device holds 60 of them, b's none. Both are
        // credited 80 and both charged the load.
        let index = index(vec![(A, 60), (B, 0)]);
        let cost = AgenticCost {
            store_load_cost: 40,
            ..AgenticCost::default()
        };
        let policy = priced_storing(cost, &index, &pool(8), &[A, B]).await;
        workers[0].charge_prefill_tokens(1);
        let leaves = (Some(1), "relocate", Some(0.8), Some(20));
        assert_eq!(decide(&policy, &workers, &info).await, leaves);
        workers[0].release_prefill_tokens(1);
        // With the token queued on b instead, a keeps it: a `hit`, for it loads no more
        // than what no device holds.
        workers[1].charge_prefill_tokens(1);
        let stays = (Some(0), "hit", Some(0.8), Some(20));
        assert_eq!(decide(&policy, &workers, &info).await, stays);
        workers[1].release_prefill_tokens(1);
    }

    /// The worker selected is charged what it computes up to the cap: a long prompt
    /// weighs on its worker's queue as much as the engine gives it of a step.
    #[tokio::test]
    async fn the_charge_of_a_long_prefill_is_capped() {
        let workers = workers();
        let tokens: Vec<u32> = (0..100).collect();
        let info = SelectWorkerInfo {
            tokens: Some(&tokens),
            ..Default::default()
        };
        let index = index(vec![(A, 96), (B, 0)]);
        let cost = AgenticCost {
            prefill_charge_cap: 30,
            ..AgenticCost::default()
        };
        let policy = priced(cost, Some(&index));
        // a computes 4, under the cap.
        let hit = (Some(0), "hit", Some(0.96), Some(4));
        assert_eq!(decide(&policy, &workers, &info).await, hit);
        // b computes the whole prompt and is charged 30 of it; the estimate is of what
        // its engine will report, not of the charge.
        workers[0].charge_prefill_tokens(97);
        let relocate = (Some(1), "relocate", Some(0.0), Some(30));
        assert_eq!(decide(&policy, &workers, &info).await, relocate);
        workers[0].release_prefill_tokens(97);
        // The cap is on the charge alone: in the selection a candidate costs all it
        // would compute. a's device holds 60 with 50 queued: a costs 90 against b's 100
        // and keeps the request, charged 30 of the 40 it computes. Capped in the
        // selection as well, b would cost 30 and take it.
        let partly = self::index(vec![(A, 60), (B, 0)]);
        let policy = priced(cost, Some(&partly));
        workers[0].charge_prefill_tokens(50);
        let kept = (Some(0), "hit", Some(0.6), Some(30));
        assert_eq!(decide(&policy, &workers, &info).await, kept);
        workers[0].release_prefill_tokens(50);
    }

    /// A worker the index does not know is credited nothing, whatever the store it reads
    /// holds: selected, it is charged the whole prompt and the decision has no estimate.
    #[tokio::test]
    async fn a_worker_the_index_does_not_know_is_credited_nothing_of_its_store() {
        let workers = workers();
        let tokens: Vec<u32> = (0..100).collect();
        let info = SelectWorkerInfo {
            tokens: Some(&tokens),
            ..Default::default()
        };
        // The store both read holds the prompt's first 80 tokens. a holds 20 on its device
        // and loads 60: 50 at half a token each. The index has nothing of b.
        let index = index(vec![(A, 20)]);
        let policy = storing(&index, &pool(8), &[A, B], 10, 0.5).await;
        let loads = (Some(0), "hit", Some(0.8), Some(20));
        assert_eq!(decide(&policy, &workers, &info).await, loads);
        // With 60 queued on a, b costs less: the whole prompt to compute.
        workers[0].charge_prefill_tokens(60);
        let unknown = (Some(1), "relocate", None, Some(100));
        assert_eq!(decide(&policy, &workers, &info).await, unknown);
        workers[0].release_prefill_tokens(60);
    }

    /// Tokens that count for less than half a token are still held: the worker that loads
    /// them is not a `miss`, whose estimate is of nothing.
    #[tokio::test]
    async fn a_hit_that_counts_for_less_than_a_token_is_not_a_miss() {
        let workers = workers();
        let tokens: Vec<u32> = (0..100).collect();
        let info = SelectWorkerInfo {
            tokens: Some(&tokens),
            ..Default::default()
        };
        // 16 tokens in the store a reads, at 0.02 each: 0.32 of a token. b reads none.
        let index = index(vec![(A, 0), (B, 0)]);
        let policy = storing(&index, &pool(2), &[A], 8, 0.02).await;
        let loads = (Some(0), "hit", Some(0.16), Some(84));
        assert_eq!(decide(&policy, &workers, &info).await, loads);
        // With nothing held anywhere it is a miss, of which the estimate is 0.
        let policy = storing(&index, &pool(0), &[A], 8, 0.02).await;
        let (_, branch, estimate, charged) = decide(&policy, &workers, &info).await;
        assert_eq!((branch, estimate, charged), ("miss", Some(0.0), Some(100)));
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
        // as the prompt; only the request without media predicts its blocks. No store is
        // asked for them, at a weight above 0 either.
        let index = index(vec![]);
        let pool = pool(8);
        let policy = storing(&index, &pool, &[A, B], 10, 0.5).await;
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
        assert_eq!(pool.asked.load(Ordering::Relaxed), 0);
    }
}
