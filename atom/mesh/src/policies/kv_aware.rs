// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! `kv_aware`: places each request on the worker (`url@rank`) with the lowest cost of
//! Dynamo's default KV router: the prefill queued on the worker plus the prompt, less a
//! credit for the prefix its engine already holds by the KV tiers, plus a charge per
//! in-flight request. The lowest cost wins, or with a temperature a softmax sample of the
//! costs. [`KvAwareCost`] scores snapshots and owns no state; [`KvAwarePolicy`] feeds it
//! the tiers' hits and the workers' load and reports the prefill charge.
//!
//! The cost is in tokens where Dynamo's is in blocks: the two rank workers alike, and the
//! router need not know an engine's block size to score it.

use std::sync::{Arc, OnceLock};

use async_trait::async_trait;
use rand::{seq::IteratorRandom, Rng};
use serde::{Deserialize, Serialize};

use super::{
    get_healthy_worker_indices, tiers::KvTiers, LoadBalancingPolicy, RouteDecision,
    SelectWorkerInfo, NO_HEALTHY_WORKERS, TEXT_BYTES_PER_TOKEN,
};
use crate::{
    core::Worker,
    kv_tiers::{TierWeights, TieredHit},
};

/// The weights of the `kv_aware` cost, Dynamo's names in brackets:
///
/// ```text
/// decay   = 1 / (1 + overlap_credit_decay * (inflight_prefill_tokens - the least of the candidates') / prompt_tokens)
/// credit  = overlap_credit * decay * device_tokens
///         + kv_share_weight * shared_tokens + kv_storage_weight * stored_tokens
/// prefill = max(0, inflight_prefill_tokens + prompt_tokens - credit)
/// cost    = prefill_load_scale * prefill + request_tokens * inflight_requests
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct KvAwareCost {
    /// What a token the worker's device cache holds takes off its prefill
    /// (`overlap_score_credit`). Default: 1.
    pub overlap_credit: f64,
    /// How fast that credit fades on a worker with more prefill queued than the least
    /// loaded candidate (`overlap_score_credit_decay`); 0 never fades it. Default: 0.
    pub overlap_credit_decay: f64,
    /// What a token left to prefill costs (`prefill_load_scale`). Default: 1.
    pub prefill_load_scale: f64,
    /// Cost of one in-flight request, in tokens (`decode_active_request_weight` times the
    /// block size). Default: 0.
    pub request_tokens: f64,
    /// 0 places on the lowest cost; above 0, on a softmax sample of the costs over their
    /// range, the flatter the higher it is (`router_temperature`). Default: 0.
    pub temperature: f64,
}

impl Default for KvAwareCost {
    fn default() -> Self {
        Self {
            overlap_credit: 1.0,
            overlap_credit_decay: 0.0,
            prefill_load_scale: 1.0,
            request_tokens: 0.0,
            temperature: 0.0,
        }
    }
}

/// One eligible worker's inputs for this request, at `url@rank` granularity.
#[derive(Debug, Clone, Copy)]
struct Candidate {
    /// Index in the caller's worker list, preserved even after health filtering.
    worker_index: usize,
    /// The leading prompt tokens the worker's engine will take from each KV tier. `None`
    /// means unknown and receives no credit; it stays eligible.
    hit: Option<TieredHit>,
    /// Tokens assigned to this worker whose prefill has not completed.
    inflight_prefill_tokens: usize,
    /// Requests assigned to this worker that have not completed.
    inflight_requests: usize,
}

impl Candidate {
    /// The prompt tokens the worker's engine will not prefill: every tier's, a store that
    /// did not answer adding none, and no more than the prompt.
    fn reused_tokens(&self, prompt_tokens: usize) -> usize {
        let cached = self
            .hit
            .map_or(0, |hit| hit.cached().unwrap_or(hit.on_device()));
        (cached as usize).min(prompt_tokens)
    }
}

impl KvAwareCost {
    /// The weights, unless one is not a finite number at or above 0: then its name and
    /// value.
    pub fn validate(&self) -> Result<(), (&'static str, f64)> {
        let weights = [
            ("overlap_credit", self.overlap_credit),
            ("overlap_credit_decay", self.overlap_credit_decay),
            ("prefill_load_scale", self.prefill_load_scale),
            ("request_tokens", self.request_tokens),
            ("temperature", self.temperature),
        ];
        match weights
            .into_iter()
            .find(|(_, weight)| !(weight.is_finite() && *weight >= 0.0))
        {
            Some(invalid) => Err(invalid),
            None => Ok(()),
        }
    }

    /// One candidate's cost. `min_prefill` is the least prefill queued on a candidate. A
    /// cost that is no number ranks last.
    fn score(
        &self,
        prompt_tokens: usize,
        weights: &TierWeights,
        min_prefill: usize,
        candidate: &Candidate,
    ) -> f64 {
        let prompt = prompt_tokens as f64;
        let queued = candidate.inflight_prefill_tokens as f64;
        let (device, shared, stored) = candidate.hit.map_or((0.0, 0.0, 0.0), |hit| {
            (
                f64::from(hit.device),
                f64::from(hit.shared),
                f64::from(hit.stored.unwrap_or(0)),
            )
        });
        let excess = candidate
            .inflight_prefill_tokens
            .saturating_sub(min_prefill) as f64;
        // An empty prompt has no overlap to fade: the divisor is held at one token.
        let decay = 1.0 / (1.0 + self.overlap_credit_decay * excess / prompt.max(1.0));
        let credit = self.overlap_credit * decay * device
            + weights.shared * shared
            + weights.stored * stored;
        let prefill = (queued + prompt - credit).max(0.0);
        let cost = self.prefill_load_scale * prefill
            + self.request_tokens * candidate.inflight_requests as f64;
        if cost.is_nan() {
            f64::INFINITY
        } else {
            cost
        }
    }

    /// The position in `costs` to place on: the lowest, ties at random, or with a
    /// temperature a softmax sample of the costs over their range. None when `costs` is
    /// empty.
    fn pick(&self, costs: &[f64], rng: &mut impl Rng) -> Option<usize> {
        let lowest = costs.iter().copied().fold(f64::INFINITY, f64::min);
        let highest = costs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let span = highest - lowest;
        let greedy = !(self.temperature.is_finite() && self.temperature > 0.0);
        // Equal costs, and costs with no finite range to sample over, are placed as ties.
        if greedy || !span.is_finite() || span <= 0.0 {
            let ties = costs
                .iter()
                .enumerate()
                .filter(|(_, cost)| **cost == lowest);
            return ties.map(|(position, _)| position).choose(rng);
        }
        // The lowest cost weighs 1, so the weights always sum above 0.
        let weight = |cost: &f64| (-(cost - lowest) / (span * self.temperature)).exp();
        let weights: Vec<f64> = costs.iter().map(weight).collect();
        let target = rng.random::<f64>() * weights.iter().sum::<f64>();
        let mut cumulative = 0.0;
        for (position, weight) in weights.iter().enumerate() {
            cumulative += weight;
            if target < cumulative {
                return Some(position);
            }
        }
        // Rounding left the target at the sum: the last candidate with any weight.
        weights.iter().rposition(|weight| *weight > 0.0)
    }

    /// The candidate to place on, None when there is none.
    fn select<'a>(
        &self,
        prompt_tokens: usize,
        weights: &TierWeights,
        candidates: &'a [Candidate],
        rng: &mut impl Rng,
    ) -> Option<&'a Candidate> {
        let queued = candidates.iter().map(|c| c.inflight_prefill_tokens);
        let min_prefill = queued.min()?;
        let costs: Vec<f64> = candidates
            .iter()
            .map(|candidate| self.score(prompt_tokens, weights, min_prefill, candidate))
            .collect();
        candidates.get(self.pick(&costs, rng)?)
    }
}

/// The `kv_aware` routing policy.
///
/// A request the KV tiers can match is credited what each worker's engine holds of it.
/// Others (without tokens, with media, before the tiers are set, or with no candidate's
/// events indexed) are credited nothing and placed by load alone.
#[derive(Debug, Default)]
pub struct KvAwarePolicy {
    cost: KvAwareCost,
    kv_tiers: OnceLock<KvTiers>,
}

impl KvAwarePolicy {
    pub fn new(cost: KvAwareCost) -> Self {
        Self {
            cost,
            kv_tiers: OnceLock::new(),
        }
    }
}

#[async_trait]
impl LoadBalancingPolicy for KvAwarePolicy {
    async fn select_with_decision(
        &self,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo<'_>,
    ) -> (Option<usize>, RouteDecision) {
        let tokens = info.tokens.filter(|tokens| !tokens.is_empty());
        let prompt_tokens = match (tokens, info.request_text) {
            (Some(tokens), _) => tokens.len(),
            (None, Some(text)) => text.len().div_ceil(TEXT_BYTES_PER_TOKEN),
            (None, None) => 0,
        };
        // The index cannot match media.
        let matched = tokens
            .filter(|_| !info.carries_media)
            .zip(self.kv_tiers.get());
        let hits = match matched {
            Some((tokens, tiers)) => tiers.tiered_hits(tokens, workers).await,
            None => Vec::new(),
        };
        let weights = matched.map_or_else(TierWeights::default, |(_, tiers)| *tiers.weights());

        // Health and load are read after the stores answered, as near the placement as
        // they can be.
        let candidates: Vec<Candidate> = get_healthy_worker_indices(workers)
            .into_iter()
            .map(|idx| Candidate {
                worker_index: idx,
                hit: hits.get(idx).copied().flatten(),
                inflight_prefill_tokens: workers[idx].prefill_tokens(),
                inflight_requests: workers[idx].load(),
            })
            .collect();
        let selection = self
            .cost
            .select(prompt_tokens, &weights, &candidates, &mut rand::rng());
        let Some(selection) = selection else {
            return (None, RouteDecision::branch(NO_HEALTHY_WORKERS));
        };
        let selected = workers[selection.worker_index].as_ref();
        if let Some((tokens, tiers)) = matched {
            tiers.on_routed(tokens, selected);
        }
        selected.increment_processed();

        let reused = selection.reused_tokens(prompt_tokens);
        let longest = candidates
            .iter()
            .map(|candidate| candidate.reused_tokens(prompt_tokens))
            .max()
            .unwrap_or(0);
        let ratio =
            |tokens: usize| (prompt_tokens > 0).then(|| tokens as f64 / prompt_tokens as f64);
        let known = candidates.iter().any(|candidate| candidate.hit.is_some());
        let branch = match (known, longest) {
            (false, _) => "unmatched",
            (true, 0) => "miss",
            (true, longest) if reused == longest => "hit",
            (true, _) => "relocate",
        };
        // An estimate only where every tier of the selected worker answered.
        let estimated = selection.hit.and_then(|hit| hit.cached()).is_some();
        let decision = RouteDecision {
            branch,
            match_ratio: known.then(|| ratio(longest)).flatten(),
            estimated_hit_ratio: estimated.then(|| ratio(reused)).flatten(),
            prefill_tokens: Some(prompt_tokens - reused),
        };
        (Some(selection.worker_index), decision)
    }

    fn name(&self) -> &'static str {
        "kv_aware"
    }

    /// The text sizes a prompt that comes without tokens.
    fn needs_request_text(&self) -> bool {
        true
    }

    fn wants_tokens(&self) -> bool {
        true
    }

    /// Credits cache hits from the KV tiers from now on.
    fn set_kv_tiers(&self, tiers: &KvTiers) {
        let _ = self.kv_tiers.set(tiers.clone());
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use rand::{rngs::StdRng, SeedableRng};

    use super::*;
    use crate::{core::BasicWorkerBuilder, kv_index::PrefixMatchProvider};

    fn candidate(index: usize, hit: Option<(u32, u32, u32)>, queued: usize) -> Candidate {
        Candidate {
            worker_index: index,
            hit: hit.map(|(device, shared, stored)| TieredHit {
                device,
                shared,
                stored: Some(stored),
            }),
            inflight_prefill_tokens: queued,
            inflight_requests: index,
        }
    }

    #[test]
    fn the_cost_is_dynamos_in_tokens() {
        let none = TierWeights::default();
        let cost = KvAwareCost::default();
        // Queued prefill and the prompt, less what the device holds; requests are free.
        let held = candidate(1, Some((96, 0, 0)), 10);
        assert_eq!(cost.score(100, &none, 0, &held), 14.0);
        // Unknown and a known miss cost alike, and a credit past the queue costs nothing.
        assert_eq!(cost.score(100, &none, 0, &candidate(0, None, 10)), 110.0);
        assert_eq!(
            cost.score(100, &none, 0, &candidate(0, Some((0, 0, 0)), 10)),
            110.0
        );
        let doubled = KvAwareCost {
            overlap_credit: 2.0,
            ..cost
        };
        assert_eq!(doubled.score(100, &none, 0, &held), 0.0);

        // The tiers below the device count at the router's weights, each request at
        // request_tokens, and what is left to prefill at prefill_load_scale.
        let tiers = TierWeights {
            shared: 0.5,
            stored: 0.25,
        };
        let weighed = KvAwareCost {
            prefill_load_scale: 2.0,
            request_tokens: 8.0,
            ..cost
        };
        // 2 * (10 + 100 - (20 + 0.5 * 40 + 0.25 * 16)) + 8 * 1
        assert_eq!(
            weighed.score(100, &tiers, 0, &candidate(1, Some((20, 40, 16)), 10)),
            140.0
        );

        // The credit halves on a worker one prompt of prefill behind the least loaded.
        let fading = KvAwareCost {
            overlap_credit_decay: 1.0,
            ..cost
        };
        assert_eq!(fading.score(100, &none, 10, &held), 14.0);
        assert_eq!(
            fading.score(100, &none, 10, &candidate(1, Some((96, 0, 0)), 110)),
            162.0
        );
        assert_eq!(fading.score(0, &none, 0, &candidate(0, None, 0)), 0.0);

        assert_eq!(cost.validate(), Ok(()));
        for invalid in [-1.0, f64::NAN, f64::INFINITY] {
            let cost = KvAwareCost {
                temperature: invalid,
                ..cost
            };
            assert_eq!(cost.validate().unwrap_err().0, "temperature");
        }
    }

    #[test]
    fn the_lowest_cost_wins_unless_a_temperature_samples() {
        let mut rng = StdRng::seed_from_u64(17);
        let greedy = KvAwareCost::default();
        let costs = [30.0, 10.0, f64::INFINITY, 10.0];
        let mut counts = [0; 4];
        for _ in 0..2_000 {
            counts[greedy.pick(&costs, &mut rng).unwrap()] += 1;
        }
        assert!(counts[0] == 0 && counts[2] == 0 && counts[1] > 800 && counts[3] > 800);
        assert_eq!(greedy.pick(&[], &mut rng), None);
        assert_eq!(greedy.pick(&[f64::INFINITY], &mut rng), Some(0));

        // Over the costs' range: the highest weighs e^-1 of the lowest at temperature 1.
        let sampling = KvAwareCost {
            temperature: 1.0,
            ..greedy
        };
        let mut counts = [0; 2];
        for _ in 0..10_000 {
            counts[sampling.pick(&[10.0, 30.0], &mut rng).unwrap()] += 1;
        }
        assert!((2_400..3_000).contains(&counts[1]), "{counts:?}");
        // A cost with no finite range, and a temperature too low to sample, stay greedy.
        assert_eq!(sampling.pick(&[10.0, f64::INFINITY], &mut rng), Some(0));
        let cold = KvAwareCost {
            temperature: 1e-300,
            ..greedy
        };
        assert_eq!(cold.pick(&[30.0, 10.0], &mut rng), Some(1));
    }

    /// The KV event index's device hits by worker URL; unlisted workers are not indexed.
    #[derive(Debug)]
    struct Index(Vec<(&'static str, u32)>);

    impl PrefixMatchProvider for Index {
        fn tiered_hits(
            &self,
            _tokens: &[u32],
            workers: &[Arc<dyn Worker>],
            _: &TierWeights,
        ) -> Vec<Option<TieredHit>> {
            let hit = |w: &Arc<dyn Worker>| self.0.iter().find(|(url, _)| *url == w.url());
            let on_device = |&(_, device): &(&str, u32)| TieredHit {
                device,
                shared: 0,
                stored: Some(0),
            };
            workers.iter().map(|w| hit(w).map(on_device)).collect()
        }
    }

    type Outcome = (Option<usize>, &'static str, Option<f64>, Option<usize>);

    async fn decide(p: &KvAwarePolicy, w: &[Arc<dyn Worker>], i: &SelectWorkerInfo<'_>) -> Outcome {
        let (selected, d) = p.select_with_decision(w, i).await;
        (selected, d.branch, d.estimated_hit_ratio, d.prefill_tokens)
    }

    #[tokio::test]
    async fn requests_follow_their_prefix_until_queued_prefill_outweighs_it() {
        const A: &str = "http://a:8000";
        const B: &str = "http://b:8000";
        let workers: Vec<Arc<dyn Worker>> = [A, B]
            .into_iter()
            .map(|url| Arc::new(BasicWorkerBuilder::new(url).build()) as Arc<dyn Worker>)
            .collect();
        let policy = KvAwarePolicy::default();
        let index = Arc::new(Index(vec![(A, 96), (B, 0)]));
        policy.set_kv_tiers(&KvTiers::new(index, None, TierWeights::default()));
        let tokens: Vec<u32> = (0..100).collect();
        let info = SelectWorkerInfo {
            tokens: Some(&tokens),
            ..Default::default()
        };
        let hit = (Some(0), "hit", Some(0.96), Some(4));
        assert_eq!(decide(&policy, &workers, &info).await, hit);

        // 97 queued plus 4 to prefill on a, against all 100 on b.
        workers[0].charge_prefill_tokens(97);
        let relocate = (Some(1), "relocate", Some(0.0), Some(100));
        assert_eq!(decide(&policy, &workers, &info).await, relocate);
        workers[0].release_prefill_tokens(97);

        // Media, and a prompt without tokens, are credited nothing and go by load.
        workers[0].charge_prefill_tokens(1);
        let media = SelectWorkerInfo {
            carries_media: true,
            ..info.clone()
        };
        let unmatched = (Some(1), "unmatched", None, Some(100));
        assert_eq!(decide(&policy, &workers, &media).await, unmatched);
        let text = SelectWorkerInfo {
            request_text: Some("12345"),
            ..Default::default()
        };
        let sized = (Some(1), "unmatched", None, Some(2));
        assert_eq!(decide(&policy, &workers, &text).await, sized);
        workers[0].release_prefill_tokens(1);

        // Unhealthy workers are never selected.
        workers[0].set_healthy(false);
        let miss = (Some(1), "miss", Some(0.0), Some(100));
        assert_eq!(decide(&policy, &workers, &info).await, miss);
        workers[1].set_healthy(false);
        let none = (None, NO_HEALTHY_WORKERS, None, None);
        assert_eq!(decide(&policy, &workers, &info).await, none);
    }
}
