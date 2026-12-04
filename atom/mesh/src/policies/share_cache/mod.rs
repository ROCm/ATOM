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
//! It needs the request's tokens; a request without them, or with media, is placed by
//! load alone. Register the workers DP-aware (`--dp-aware`), so that each rank is a
//! worker and the engine takes the rank the router selected.

mod index;
#[cfg(test)]
mod tests;

use std::{
    collections::HashMap,
    sync::{Arc, OnceLock},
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
    core::Worker,
    kv_index::PrefixMatchProvider,
    kv_tiers::{TierWeights, TieredHit},
};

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
}

impl Default for ShareCacheConfig {
    fn default() -> Self {
        Self {
            request_token_equivalent: 512,
            tier: TierProfile::mooncake_store(256, 512),
            block_tokens: 16,
            max_index_tokens: 1 << 29,
        }
    }
}

/// The placements of one model.
#[derive(Debug)]
struct Model {
    state: Mutex<ModelState>,
}

#[derive(Debug)]
struct ModelState {
    index: PrefixIndex,
    slots: HashMap<String, Slot>,
    next_slot: Slot,
    next_request: RequestId,
    rule: SharedWork,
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
}

impl RouteTracker for Model {
    fn prefill_complete(&self, request: u64) {
        self.state.lock().index.prefill_complete(request);
    }

    fn released(&self, request: u64) {
        // The index hands what the request left unfinished to its waiters, which
        // recompute it. Their workers' prefill charge is not raised for it.
        self.state.lock().index.release(request);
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
                    }),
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
        let (request, placement) = {
            let mut state = model.state.lock();
            let candidates: Vec<Candidate> = healthy
                .iter()
                .map(|&idx| Candidate {
                    slot: state.slot(workers[idx].url()),
                    backlog: workers[idx].prefill_tokens() as u64,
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
        let lease = RouteLease::new(model, request);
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
