// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! `least_load`: place a request on the worker (`url@rank`) with the lowest
//! outstanding decode load.
//!
//! Two orders ([`LeastLoadOrder`]):
//! - `tokens` (default): the prompt tokens charged to that worker's decode plus one
//!   request-equivalent per in-flight request, the same 512-token weight the engine's
//!   `least_tokens` balancer uses. With prompts far longer than the weight this evens
//!   the workers' tokens and leaves their request counts apart.
//! - `requests`: in-flight requests first, charged prompt tokens among workers with
//!   equal counts, as the engine's `least_requests` does. The DP ranks of one engine
//!   step together, so the rank with the most rows sets every rank's decode step.
//!
//! The PD routers charge both on the decode load guard they build right after
//! placement, whatever the decode policy, for every request the router tokenized;
//! this policy uses tokens, so under it that is each request the router can tokenize.
//! A request still in prefill or waiting on its KV transfer counts. Generated tokens
//! are not counted: ATOM reports `usage` only on a stream's last frame. The policy
//! itself holds no state.

use std::sync::Arc;

use async_trait::async_trait;

use super::{
    get_healthy_worker_indices, LoadBalancingPolicy, RouteDecision, SelectWorkerInfo,
    DEFAULT_REQUEST_TOKEN_EQUIVALENT,
};
use crate::{config::LeastLoadOrder, core::Worker};

#[derive(Debug)]
pub struct LeastLoadPolicy {
    request_token_equivalent: u64,
    order: LeastLoadOrder,
}

impl LeastLoadPolicy {
    pub fn new(request_token_equivalent: u64) -> Self {
        Self::with_order(request_token_equivalent, LeastLoadOrder::Tokens)
    }

    pub fn with_order(request_token_equivalent: u64, order: LeastLoadOrder) -> Self {
        Self {
            request_token_equivalent,
            order,
        }
    }
}

impl Default for LeastLoadPolicy {
    fn default() -> Self {
        Self::new(DEFAULT_REQUEST_TOKEN_EQUIVALENT)
    }
}

#[async_trait]
impl LoadBalancingPolicy for LeastLoadPolicy {
    async fn select_with_decision(
        &self,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo<'_>,
    ) -> (Option<usize>, RouteDecision) {
        let healthy = get_healthy_worker_indices(workers);
        // A worker holding a request with no token count has an unknown KV total,
        // so token costs are not comparable; fall back to in-flight counts.
        let compare_tokens = info.tokens.is_some()
            && healthy
                .iter()
                .all(|&idx| workers[idx].decode_untokenized() == 0);
        // Compared element by element: the first decides, the next ones break its ties.
        let best = healthy.into_iter().min_by_key(|&idx| {
            let worker = &workers[idx];
            let load = worker.load() as u128;
            let kv_tokens = if compare_tokens {
                worker.decode_kv_tokens() as u128
            } else {
                0
            };
            match self.order {
                LeastLoadOrder::Tokens if compare_tokens => (
                    kv_tokens + u128::from(self.request_token_equivalent) * load,
                    load,
                    idx,
                ),
                LeastLoadOrder::Tokens | LeastLoadOrder::Requests => (load, kv_tokens, idx),
            }
        });
        match best {
            Some(idx) => (Some(idx), RouteDecision::branch("least_load")),
            None => (None, RouteDecision::branch(super::NO_HEALTHY_WORKERS)),
        }
    }

    fn name(&self) -> &'static str {
        "least_load"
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
    use super::*;
    use crate::{
        config::{PolicyConfig, SessionSettings},
        core::{BasicWorkerBuilder, WorkerLoadGuard, WorkerType},
        policies::{PolicyFactory, SessionAffinityScope},
    };

    fn worker(url: &str) -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Decode)
                .build(),
        )
    }

    /// Leave `kv` tokens and `requests` in flight, as the PD routers' decode guards
    /// would. One request carries the tokens; `untokenized` adds requests with none.
    fn seed(worker: &Arc<dyn Worker>, kv: usize, requests: usize, untokenized: usize) {
        for i in 0..requests {
            let tokens = if i == 0 { kv } else { 0 };
            std::mem::forget(
                WorkerLoadGuard::new(worker.clone(), None).with_decode_tokens(Some(tokens)),
            );
        }
        for _ in 0..untokenized {
            std::mem::forget(WorkerLoadGuard::new(worker.clone(), None).with_decode_tokens(None));
        }
    }

    async fn pick(workers: &[Arc<dyn Worker>], tokens: Option<&[u32]>) -> Option<usize> {
        let info = SelectWorkerInfo {
            tokens,
            ..SelectWorkerInfo::default()
        };
        LeastLoadPolicy::default()
            .select_with_decision(workers, &info)
            .await
            .0
    }

    const PROMPT: &[u32] = &[0; 8];

    #[tokio::test]
    async fn lower_kv_wins() {
        let workers = vec![worker("http://d0"), worker("http://d1")];
        seed(&workers[0], 2_000, 1, 0);
        seed(&workers[1], 100, 1, 0);
        assert_eq!(pick(&workers, Some(PROMPT)).await, Some(1));
    }

    #[tokio::test]
    async fn request_weight_breaks_a_token_tie() {
        let workers = vec![worker("http://d0"), worker("http://d1")];
        seed(&workers[0], 100, 2, 0);
        seed(&workers[1], 100, 1, 0);
        assert_eq!(pick(&workers, Some(PROMPT)).await, Some(1));
    }

    #[tokio::test]
    async fn equal_cost_keeps_the_lower_index() {
        let workers = vec![worker("http://d0"), worker("http://d1")];
        seed(&workers[0], 10, 1, 0);
        seed(&workers[1], 10, 1, 0);
        assert_eq!(pick(&workers, Some(PROMPT)).await, Some(0));
    }

    #[tokio::test]
    async fn an_untokenized_worker_makes_the_choice_use_inflight() {
        // Token costs would pick d0 (512 * 5 vs 100_000 + 512). In-flight picks d1.
        let workers = vec![worker("http://d0"), worker("http://d1")];
        seed(&workers[0], 0, 0, 5);
        seed(&workers[1], 100_000, 1, 0);
        assert_eq!(pick(&workers, Some(PROMPT)).await, Some(1));
    }

    #[tokio::test]
    async fn a_request_without_tokens_uses_inflight() {
        let workers = vec![worker("http://d0"), worker("http://d1")];
        seed(&workers[0], 0, 2, 0);
        seed(&workers[1], 100_000, 1, 0);
        assert_eq!(pick(&workers, None).await, Some(1));
    }

    async fn pick_by(
        order: LeastLoadOrder,
        workers: &[Arc<dyn Worker>],
        tokens: Option<&[u32]>,
    ) -> Option<usize> {
        let info = SelectWorkerInfo {
            tokens,
            ..SelectWorkerInfo::default()
        };
        let policy = LeastLoadPolicy::with_order(DEFAULT_REQUEST_TOKEN_EQUIVALENT, order);
        policy.select_with_decision(workers, &info).await.0
    }

    #[tokio::test]
    async fn the_requests_order_puts_the_count_before_the_tokens() {
        // d0 holds one long prompt, d1 three short ones. `tokens` takes d1
        // (1_000 + 3 * 512 against 400_000 + 512), `requests` takes d0.
        for (order, expected) in [(LeastLoadOrder::Tokens, 1), (LeastLoadOrder::Requests, 0)] {
            let workers = vec![worker("http://d0"), worker("http://d1")];
            seed(&workers[0], 400_000, 1, 0);
            seed(&workers[1], 1_000, 3, 0);
            let picked = pick_by(order, &workers, Some(PROMPT)).await;
            assert_eq!(picked, Some(expected), "{order}");
        }
    }

    #[tokio::test]
    async fn the_factory_builds_the_policy_with_the_order_of_its_config() {
        // The seed of the test above, placed by the policy the factory builds from a
        // config: a factory that dropped the order would take d1 under `requests` too.
        for (order, expected) in [(LeastLoadOrder::Tokens, 1), (LeastLoadOrder::Requests, 0)] {
            let config = PolicyConfig::LeastLoad {
                request_token_equivalent: DEFAULT_REQUEST_TOKEN_EQUIVALENT,
                order,
            };
            let policy = PolicyFactory::create_from_config(
                &config,
                &SessionSettings::default(),
                SessionAffinityScope::Decode,
            );
            let workers = vec![worker("http://d0"), worker("http://d1")];
            seed(&workers[0], 400_000, 1, 0);
            seed(&workers[1], 1_000, 3, 0);
            let info = SelectWorkerInfo {
                tokens: Some(PROMPT),
                ..SelectWorkerInfo::default()
            };
            let picked = policy.select_with_decision(&workers, &info).await.0;
            assert_eq!(picked, Some(expected), "{order}");
        }
    }

    #[tokio::test]
    async fn the_requests_order_breaks_a_count_tie_by_tokens() {
        let workers = vec![
            worker("http://d0"),
            worker("http://d1"),
            worker("http://d2"),
        ];
        seed(&workers[0], 300_000, 2, 0);
        seed(&workers[1], 90_000, 2, 0);
        seed(&workers[2], 10, 3, 0);
        let picked = pick_by(LeastLoadOrder::Requests, &workers, Some(PROMPT)).await;
        assert_eq!(picked, Some(1));
    }

    #[tokio::test]
    async fn the_requests_order_keeps_counts_within_one_where_tokens_lets_them_drift() {
        // Prompts from 1k to 400k tokens, every request still in flight and charged to
        // the rank it was placed on, as the PD routers do. `tokens` evens the ranks'
        // tokens and lets their request counts drift apart; `requests` keeps the counts
        // within one after every placement.
        let lengths = [1_000usize, 400_000, 20_000, 150_000, 3_000, 250_000, 80_000];
        for order in [LeastLoadOrder::Tokens, LeastLoadOrder::Requests] {
            let workers: Vec<_> = (0..8).map(|i| worker(&format!("http://d{i}"))).collect();
            let mut widest = 0;
            for i in 0..100 {
                let length = lengths[i % lengths.len()];
                let prompt = vec![0u32; length];
                let picked = pick_by(order, &workers, Some(&prompt)).await;
                seed(&workers[picked.unwrap()], length, 1, 0);
                let loads: Vec<_> = workers.iter().map(|w| w.load()).collect();
                let spread = loads.iter().max().unwrap() - loads.iter().min().unwrap();
                widest = widest.max(spread);
            }
            match order {
                LeastLoadOrder::Tokens => assert!(widest > 1, "{order}: {widest} apart"),
                LeastLoadOrder::Requests => assert!(widest <= 1, "{order}: {widest} apart"),
            }
        }
    }

    #[tokio::test]
    async fn no_healthy_worker_selects_none() {
        let workers = vec![worker("http://d0")];
        workers[0].set_healthy(false);
        assert_eq!(pick(&workers, Some(PROMPT)).await, None);
    }
}
