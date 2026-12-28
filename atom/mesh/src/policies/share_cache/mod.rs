//! `share_cache`: ATOM's `share_cache` DP routing (`--dp-load-balance share_cache`), across
//! every worker (`url@rank`) of a model instead of the ranks of one engine.
//!
//! Each request goes to the worker with the least
//!
//! ```text
//! cost = inflight_prefill_tokens + uncached_tokens
//!      + request_token_equivalent * inflight_requests
//! ```
//!
//! where a worker's cached tokens are the prefix it holds or is still prefilling, plus
//! what its engine will load of the rest from the store the workers share. Ties go to
//! the worker that holds the prefix, then round-robin.
//!
//! The policy keeps its own record of what each worker holds ([`index`]), from the
//! requests it placed: a placement is pending until the request's prefill completes, and
//! is withdrawn when the request ends before that. With `--kv-events`, a worker's device
//! cache is what its KV events show, and the policy's record only adds the prefixes
//! still being prefilled.
//!
//! A request counts on its worker from its selection, under the lock that selected it:
//! one more request in flight, and the prompt tokens the placement leaves to prefill,
//! until the prefill ends. The charge is raised when the request turns out to prefill
//! more: it inherits a prefix whose producer left before prefilling it, or its rank
//! reports that it reused less than the placement counted on (`ATOM_KV_EVENTS_REUSE`),
//! which also corrects the record of what the workers hold.
//!
//! With `--share-cache-backlog rank`, a worker's backlog is what its rank reports it
//! has left (`ATOM_KV_EVENTS_BACKLOG`), plus the charges of the requests the report
//! does not count yet: the ones the rank had not taken from its input queue. A report
//! names the last requests the rank took; the requests sent to the rank before one of
//! them are counted in it.
//!
//! It needs the request's tokens; a request without them, or with media, is placed by
//! load alone. Register the workers DP-aware (`--dp-aware`), so that each rank is a
//! worker and the engine takes the rank the router selected.

mod index;
#[cfg(test)]
mod tests;

use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    sync::{Arc, OnceLock},
    time::Duration,
};

use async_trait::async_trait;
use dashmap::DashMap;
use parking_lot::Mutex;
use xxhash_rust::xxh3::xxh3_64_with_seed;

pub use self::index::TierProfile;
use self::index::{Candidate, PrefixIndex, RequestId, SharedWork, Slot};
use super::{
    get_healthy_worker_indices, normalize_model_key, tiers::KvTiers, LoadBalancingPolicy,
    RouteDecision, RouteLease, RouteTracker, SelectWorkerInfo, NO_HEALTHY_WORKERS,
};
use crate::{
    config::ShareCacheBacklog,
    core::Worker,
    kv_index::{PrefixMatchProvider, RankBacklog},
    kv_tiers::{TierWeights, TieredHit},
    observability::metrics::MeshMetrics,
};

/// How long a rank's backlog report stands; its engine sends one every second at least.
const FRESH_REPORT: Duration = Duration::from_secs(3);
/// The ids of requests that left kept for the reports that still name them.
const KEPT_KEYS: usize = 4096;

/// Configuration for the `share_cache` policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShareCacheConfig {
    /// Cost of one in-flight request, in tokens; keep it equal to the engine's
    /// `ATOM_DP_LB_REQ_EQUIV`. Default: 512.
    pub request_token_equivalent: u64,
    /// The store the workers share.
    pub tier: TierProfile,
    /// Tokens per block of the prefix index: the granularity of a hit. Default: 16.
    pub block_tokens: usize,
    /// Token budget of the prefix index. Default: 2^29.
    pub max_index_tokens: usize,
    /// Where a worker's prefill backlog is taken from. Default: the router's record.
    pub backlog: ShareCacheBacklog,
}

impl Default for ShareCacheConfig {
    fn default() -> Self {
        Self {
            request_token_equivalent: 512,
            tier: TierProfile::mooncake_store(256, 512),
            block_tokens: 16,
            max_index_tokens: 1 << 29,
            backlog: ShareCacheBacklog::Router,
        }
    }
}

/// The placements of one model.
#[derive(Debug)]
struct Model {
    state: Mutex<ModelState>,
    /// What the ranks report on their KV event streams, when the router follows them.
    reports: Option<Arc<dyn PrefixMatchProvider>>,
}

#[derive(Debug)]
struct ModelState {
    index: PrefixIndex,
    slots: HashMap<String, Slot>,
    next_slot: Slot,
    next_request: RequestId,
    rule: SharedWork,
    block_tokens: usize,
    /// The requests counted on their workers, each until it leaves.
    loads: HashMap<RequestId, Load>,
    /// What each worker's rank has not counted yet.
    ranks: HashMap<Slot, Rank>,
    /// The requests sent, by the key of the id each was sent under.
    keys: HashMap<u64, Sent>,
    /// The keys of the requests that left, oldest first.
    left: VecDeque<u64>,
    next_ordinal: u64,
    /// The ranks' reuse reports read so far (`PrefixMatchProvider::reuse_generation`).
    reuse_generation: u64,
}

/// A request on its worker.
#[derive(Debug)]
struct Load {
    slot: Slot,
    worker: Arc<dyn Worker>,
    /// Prefill tokens charged to the worker for the request.
    tokens: usize,
    /// The reuse the charge counts on.
    hit: usize,
    /// False once the prefill ended: the tokens are released.
    prefilling: bool,
    /// Whether the worker's rank has yet to count the request in what it reports.
    unseen: bool,
    key: Option<u64>,
}

/// A request sent to a worker.
#[derive(Debug, Clone, Copy)]
struct Sent {
    slot: Slot,
    /// Its place among the requests sent, which is the order a rank takes its own in.
    ordinal: u64,
    /// None once it left.
    request: Option<RequestId>,
}

/// What a worker's rank has not counted yet in the backlog it reports.
#[derive(Debug, Default)]
struct Rank {
    /// The prefill tokens charged to those requests.
    unseen: u64,
    /// Those of them that were sent, by ordinal.
    sent: BTreeMap<u64, RequestId>,
    /// Those of them that were not sent under an id: no report names them, so none
    /// tells whether the rank counts them.
    unnamed: usize,
    /// The last report read (`RankBacklog::version`), and the requests the rank had
    /// taken by then (`RankBacklog::ingested`).
    version: u64,
    ingested: Option<u64>,
}

impl ModelState {
    fn slot(&mut self, url: &str) -> Slot {
        if let Some(&slot) = self.slots.get(url) {
            return slot;
        }
        let slot = self.next_slot;
        self.next_slot += 1;
        self.slots.insert(url.to_string(), slot);
        slot
    }

    /// Counts a request just placed on `worker`: in flight, with `tokens` to prefill
    /// after the `hit` it reuses.
    fn charge(
        &mut self,
        request: RequestId,
        slot: Slot,
        worker: &Arc<dyn Worker>,
        tokens: usize,
        hit: usize,
    ) {
        worker.increment_load();
        if tokens > 0 {
            worker.charge_prefill_tokens(tokens);
        }
        let rank = self.ranks.entry(slot).or_default();
        rank.unseen += tokens as u64;
        rank.unnamed += 1;
        let load = Load {
            slot,
            worker: worker.clone(),
            tokens,
            hit,
            prefilling: true,
            unseen: true,
            key: None,
        };
        self.loads.insert(request, load);
    }

    /// Charges a request that is still prefilling `extra` tokens more.
    fn raise(&mut self, request: RequestId, extra: usize, cause: &'static str) {
        let Some(load) = self.loads.get_mut(&request) else {
            return;
        };
        if !load.prefilling || extra == 0 {
            return;
        }
        load.worker.charge_prefill_tokens(extra);
        load.tokens += extra;
        if load.unseen {
            self.ranks.entry(load.slot).or_default().unseen += extra as u64;
        }
        MeshMetrics::record_share_cache_raised_tokens(cause, extra);
    }

    /// The request is sent under the id of `key`.
    fn sent(&mut self, request: RequestId, key: u64) {
        let Some(load) = self.loads.get_mut(&request) else {
            return;
        };
        if load.key.is_some() {
            return;
        }
        load.key = Some(key);
        let ordinal = self.next_ordinal;
        self.next_ordinal += 1;
        let sent = Sent {
            slot: load.slot,
            ordinal,
            request: Some(request),
        };
        self.keys.insert(key, sent);
        if load.unseen {
            let rank = self.ranks.entry(load.slot).or_default();
            rank.sent.insert(ordinal, request);
            rank.unnamed = rank.unnamed.saturating_sub(1);
        }
    }

    /// The request's prefill ended, or the request left before: its tokens are released.
    fn prefill_ended(&mut self, request: RequestId) {
        let Some(load) = self.loads.get_mut(&request) else {
            return;
        };
        if !std::mem::replace(&mut load.prefilling, false) {
            return;
        }
        if load.tokens > 0 {
            load.worker.release_prefill_tokens(load.tokens);
        }
        if std::mem::replace(&mut load.unseen, false) {
            if let Some(rank) = self.ranks.get_mut(&load.slot) {
                rank.unseen = rank.unseen.saturating_sub(load.tokens as u64);
                match load.key {
                    Some(key) => {
                        if let Some(sent) = self.keys.get(&key) {
                            rank.sent.remove(&sent.ordinal);
                        }
                    }
                    None => rank.unnamed = rank.unnamed.saturating_sub(1),
                }
            }
        }
        load.tokens = 0;
    }

    /// The request left its worker.
    fn leave(&mut self, request: RequestId) {
        self.prefill_ended(request);
        let Some(load) = self.loads.remove(&request) else {
            return;
        };
        load.worker.decrement_load();
        let Some(key) = load.key else {
            return;
        };
        // A report that still names the request tells what the rank took before it.
        if let Some(sent) = self.keys.get_mut(&key) {
            sent.request = None;
        }
        self.left.push_back(key);
        while self.left.len() > KEPT_KEYS {
            let Some(old) = self.left.pop_front() else {
                break;
            };
            if self
                .keys
                .get(&old)
                .is_some_and(|sent| sent.request.is_none())
            {
                self.keys.remove(&old);
            }
        }
    }

    /// Reads a report of the rank of `slot`: the requests it names are counted in it.
    ///
    /// A rank need not take its requests in the order the router sent them: two sent
    /// together may reach it either way round. So the order tells nothing while the
    /// report names every request the rank took since the report read before, which the
    /// rank's count of them shows. Only when it took more than it names are the requests
    /// sent before the oldest one named counted too: they are a whole report's names
    /// ahead of it.
    fn seen_by(&mut self, slot: Slot, report: &RankBacklog) {
        let Self {
            ranks, keys, loads, ..
        } = self;
        let rank = ranks.entry(slot).or_default();
        if report.version <= rank.version {
            return;
        }
        rank.version = report.version;
        // None: the rank started over.
        let taken = match rank.ingested.replace(report.ingested) {
            Some(before) => report.ingested.checked_sub(before),
            None => Some(report.ingested),
        };
        let names_all = taken.is_some_and(|taken| taken <= report.recent.len() as u64);
        let named = report.recent.iter().filter_map(|key| keys.get(key));
        let named: Vec<u64> = named
            .filter(|sent| sent.slot == slot)
            .map(|sent| sent.ordinal)
            .collect();
        let mut seen: Vec<RequestId> = named
            .iter()
            .filter_map(|ordinal| rank.sent.remove(ordinal))
            .collect();
        if let Some(&oldest) = named.iter().min().filter(|_| !names_all) {
            while let Some(entry) = rank.sent.first_entry() {
                if *entry.key() > oldest {
                    break;
                }
                seen.push(entry.remove());
            }
        }
        for request in seen {
            let Some(load) = loads.get_mut(&request) else {
                continue;
            };
            if std::mem::replace(&mut load.unseen, false) {
                rank.unseen = rank.unseen.saturating_sub(load.tokens as u64);
            }
        }
    }

    /// Each candidate's backlog as its rank reports it, with what the report does not
    /// count yet. None unless every candidate has a report that still stands, and while
    /// a candidate has a request that was not sent under an id: on a path that sends
    /// none (`RouteTracker::sent`), the rank counts the request and no report tells so,
    /// and its tokens would count twice.
    fn rank_backlogs(
        &mut self,
        reports: &dyn PrefixMatchProvider,
        candidates: &[Arc<dyn Worker>],
        slots: &[Slot],
    ) -> Option<Vec<u64>> {
        let reported = reports.prefill_backlogs(candidates);
        let stands = |report: &Option<RankBacklog>| {
            report
                .as_ref()
                .is_some_and(|report| report.age < FRESH_REPORT)
        };
        if !reported.iter().all(stands) {
            return None;
        }
        let reported: Vec<RankBacklog> = reported.into_iter().flatten().collect();
        for (report, &slot) in reported.iter().zip(slots) {
            self.seen_by(slot, report);
        }
        let unnamed = |slot| self.ranks.get(slot).is_some_and(|rank| rank.unnamed > 0);
        if slots.iter().any(unnamed) {
            return None;
        }
        let backlog = |((report, slot), worker): ((RankBacklog, &Slot), &Arc<dyn Worker>)| {
            let unseen = self.ranks.get(slot).map_or(0, |rank| rank.unseen);
            MeshMetrics::set_share_cache_rank_backlog(worker.url(), report.left, unseen);
            report.left + unseen
        };
        let reported = reported.into_iter();
        Some(reported.zip(slots).zip(candidates).map(backlog).collect())
    }

    /// Takes in what the ranks reported of the reuse of the requests placed on them.
    fn read_reuse(&mut self, reports: Option<&dyn PrefixMatchProvider>) {
        let Some(reports) = reports else {
            return;
        };
        let generation = reports.reuse_generation();
        if generation == self.reuse_generation {
            return;
        }
        self.reuse_generation = generation;
        let reported: Vec<(u64, u32)> = self
            .slots
            .keys()
            .flat_map(|url| reports.take_reuse(url))
            .collect();
        for (key, reused) in reported {
            self.reused(key, reused as usize);
        }
    }

    /// The request sent under the id of `key` reused `reused` prompt tokens. Less than
    /// its placement counted on: the record of what the workers hold is corrected, and
    /// the request is charged what it prefills more.
    fn reused(&mut self, key: u64, reused: usize) {
        let Some(request) = self.keys.get(&key).and_then(|sent| sent.request) else {
            MeshMetrics::record_share_cache_reuse_report("unknown");
            return;
        };
        let stale = self.index.note_reuse(request, reused);
        let hit = self.loads.get(&request).map_or(0, |load| load.hit);
        // An engine may back off a block from the hit without a miss.
        let short = reused + self.block_tokens < hit;
        let result = match (stale, short) {
            (true, _) => "stale",
            (false, true) => "short",
            (false, false) => "met",
        };
        MeshMetrics::record_share_cache_reuse_report(result);
        if short {
            self.raise(request, hit - reused, "reuse");
            if let Some(load) = self.loads.get_mut(&request) {
                load.hit = reused;
            }
        }
    }
}

impl RouteTracker for Model {
    fn prefill_complete(&self, request: u64) {
        let mut state = self.state.lock();
        state.read_reuse(self.reports.as_deref());
        state.index.prefill_complete(request);
        state.prefill_ended(request);
    }

    fn released(&self, request: u64) {
        let mut state = self.state.lock();
        state.read_reuse(self.reports.as_deref());
        // The index hands what the request left unfinished to its waiters, which
        // recompute it: each is charged what it inherits.
        let debts = state.index.release(request);
        state.leave(request);
        for debt in debts {
            state.raise(debt.request, debt.extra, "inherited");
        }
    }

    fn sent(&self, request: u64, key: u64) {
        self.state.lock().sent(request, key);
    }
}

/// The policy reads a worker's device cache from its KV events and nothing below it:
/// the store the workers share is in its own record.
const DEVICE_ONLY: TierWeights = TierWeights {
    shared: 0.0,
    stored: 0.0,
};

/// The `share_cache` routing policy.
#[derive(Debug)]
pub struct ShareCachePolicy {
    config: ShareCacheConfig,
    kv_events: OnceLock<Arc<dyn PrefixMatchProvider>>,
    models: DashMap<String, Arc<Model>>,
}

impl ShareCachePolicy {
    pub fn new(config: ShareCacheConfig) -> Self {
        Self {
            config,
            kv_events: OnceLock::new(),
            models: DashMap::new(),
        }
    }

    /// Forgets a removed worker in every model's index.
    pub(crate) fn remove_worker_by_url(&self, url: &str) {
        for model in self.models.iter() {
            let mut state = model.state.lock();
            if let Some(slot) = state.slots.remove(url) {
                state.index.remove_slot(slot);
                state.ranks.remove(&slot);
            }
        }
    }

    fn model(&self, worker: &dyn Worker) -> Arc<Model> {
        let key = normalize_model_key(worker.model_id());
        if let Some(model) = self.models.get(key) {
            return model.clone();
        }
        self.models
            .entry(key.to_string())
            .or_insert_with(|| {
                Arc::new(Model {
                    state: Mutex::new(ModelState {
                        index: PrefixIndex::new(
                            self.config.block_tokens,
                            self.config.tier,
                            self.config.max_index_tokens,
                        ),
                        slots: HashMap::new(),
                        next_slot: 0,
                        next_request: 0,
                        rule: SharedWork {
                            request_token_equivalent: self.config.request_token_equivalent,
                            cursor: 0,
                        },
                        block_tokens: self.config.block_tokens,
                        loads: HashMap::new(),
                        ranks: HashMap::new(),
                        keys: HashMap::new(),
                        left: VecDeque::new(),
                        next_ordinal: 0,
                        reuse_generation: 0,
                    }),
                    reports: self.kv_events.get().cloned(),
                })
            })
            .clone()
    }
}

impl Default for ShareCachePolicy {
    fn default() -> Self {
        Self::new(ShareCacheConfig::default())
    }
}

/// The hash of each full block of `tokens`, chained: each names the whole prefix up to
/// its block.
fn chain_hashes(tokens: &[u32], block_tokens: usize) -> Arc<[u64]> {
    let mut parent = 0;
    tokens
        .chunks_exact(block_tokens.max(1))
        .map(|block| {
            parent = xxh3_64_with_seed(bytemuck::cast_slice(block), parent);
            parent
        })
        .collect()
}

#[async_trait]
impl LoadBalancingPolicy for ShareCachePolicy {
    async fn select_with_decision(
        &self,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo<'_>,
    ) -> (Option<usize>, RouteDecision) {
        let (selected, decision, lease) = self.select_tracked(workers, info).await;
        // The caller does not follow the request: its prefix counts as held from now on.
        if let Some(lease) = lease {
            lease.detach();
        }
        (selected, decision)
    }

    async fn select_tracked(
        &self,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo<'_>,
    ) -> (Option<usize>, RouteDecision, Option<RouteLease>) {
        let healthy = get_healthy_worker_indices(workers);
        if healthy.is_empty() {
            return (None, RouteDecision::branch(NO_HEALTHY_WORKERS), None);
        }
        let tokens = info.tokens.filter(|tokens| !tokens.is_empty());
        let prompt_tokens = tokens.map_or(0, <[u32]>::len);
        // An engine keys the blocks of a request with media by the media, so its tokens
        // alone name no prefix.
        let matchable = tokens.filter(|_| !info.carries_media);
        let provider = self.kv_events.get();
        let device = matchable.zip(provider).map(|(tokens, provider)| {
            let hits = provider.tiered_hits(tokens, workers, &DEVICE_ONLY);
            let device = |hit: Option<TieredHit>| hit.map(|hit| hit.device);
            hits.into_iter().map(device).collect::<Vec<Option<u32>>>()
        });
        let chain = matchable.map_or_else(
            || Arc::from([]),
            |tokens| chain_hashes(tokens, self.config.block_tokens),
        );

        let model = self.model(workers[healthy[0]].as_ref());
        let by_rank = self.config.backlog == ShareCacheBacklog::Rank;
        let (request, placement) = {
            let mut state = model.state.lock();
            state.read_reuse(model.reports.as_deref());
            let slots: Vec<Slot> = healthy
                .iter()
                .map(|&idx| state.slot(workers[idx].url()))
                .collect();
            let reported = model
                .reports
                .as_deref()
                .filter(|_| by_rank)
                .and_then(|reports| {
                    let candidates: Vec<_> =
                        healthy.iter().map(|&idx| workers[idx].clone()).collect();
                    state.rank_backlogs(reports, &candidates, &slots)
                });
            let source = if reported.is_some() { "rank" } else { "router" };
            MeshMetrics::record_share_cache_backlog(source);
            let candidates: Vec<Candidate> = healthy
                .iter()
                .enumerate()
                .map(|(position, &idx)| Candidate {
                    slot: slots[position],
                    backlog: match &reported {
                        Some(reported) => reported[position],
                        None => workers[idx].prefill_tokens() as u64,
                    },
                    requests: workers[idx].load() as u64,
                    device_hit: device
                        .as_ref()
                        .and_then(|hits| hits[idx])
                        .map(|hit| (hit as usize).min(prompt_tokens)),
                })
                .collect();
            let request = state.next_request;
            state.next_request += 1;
            let ModelState { index, rule, .. } = &mut *state;
            let placement = index.select_work(
                request,
                &chain,
                prompt_tokens,
                &candidates,
                &mut |backlog, requests, costs, owner, _loads| {
                    rule.choose(backlog, requests, costs, owner)
                },
            );
            // Counted before the lock lets the next selection in.
            state.charge(
                request,
                slots[placement.position],
                &workers[healthy[placement.position]],
                prompt_tokens - placement.hit,
                placement.hit,
            );
            (request, placement)
        };

        let selected = healthy[placement.position];
        let worker = workers[selected].as_ref();
        if let (Some(tokens), Some(provider)) = (matchable, provider) {
            provider.on_routed(tokens, worker);
        }
        worker.increment_processed();

        let ratio = |tokens: usize| {
            matchable
                .filter(|_| prompt_tokens > 0)
                .map(|_| tokens as f64 / prompt_tokens as f64)
        };
        let decision = RouteDecision {
            branch: if matchable.is_some() {
                placement.outcome.branch()
            } else {
                "unmatched"
            },
            match_ratio: ratio(placement.longest),
            estimated_hit_ratio: ratio(placement.hit),
            prefill_tokens: Some(prompt_tokens - placement.hit),
        };
        let mut lease = RouteLease::new(model, request).counting_load();
        // The rank counts a request that waits there by the reuse expected of it.
        if by_rank && placement.hit > 0 {
            lease = lease.with_cached_tokens(placement.hit.min(u32::MAX as usize) as u32);
        }
        (Some(selected), decision, Some(lease))
    }

    fn name(&self) -> &'static str {
        "share_cache"
    }

    fn wants_tokens(&self) -> bool {
        true
    }

    /// Takes each worker's device cache from the KV event index from now on. Of the
    /// tiers, only the device cache: what the workers' shared store holds is the
    /// policy's own record.
    fn set_kv_tiers(&self, tiers: &KvTiers) {
        let _ = self.kv_events.set(tiers.index());
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}
