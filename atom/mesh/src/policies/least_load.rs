// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! `least_load`: place a request on the worker (`url@rank`) with the lowest
//! outstanding decode cost.
//!
//! The cost is the prompt tokens charged to that worker's decode plus one
//! request-equivalent per in-flight request, the same 512-token weight the
//! engine's `least_tokens` balancer uses. The PD routers charge both on the decode
//! load guard they build right after placement, whatever the decode policy, for
//! every request the router tokenized; this policy uses tokens, so under it that is
//! each request the router can tokenize. A request still in prefill or waiting on
//! its KV transfer counts. Generated
//! tokens are not counted: ATOM reports `usage` only on a stream's last frame.
//! The policy itself holds no state.

use std::sync::Arc;

use async_trait::async_trait;

use super::{
    get_healthy_worker_indices, LoadBalancingPolicy, RouteDecision, SelectWorkerInfo,
    DEFAULT_REQUEST_TOKEN_EQUIVALENT,
};
use crate::core::Worker;

#[derive(Debug)]
pub struct LeastLoadPolicy {
    request_token_equivalent: u64,
}

impl LeastLoadPolicy {
    pub fn new(request_token_equivalent: u64) -> Self {
        Self {
            request_token_equivalent,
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
        let best = healthy.into_iter().min_by_key(|&idx| {
            let worker = &workers[idx];
            let load = worker.load() as u128;
            let cost = if compare_tokens {
                worker.decode_kv_tokens() as u128 + u128::from(self.request_token_equivalent) * load
            } else {
                load
            };
            (cost, load, idx)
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
    use crate::core::{BasicWorkerBuilder, WorkerLoadGuard, WorkerType};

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

    #[tokio::test]
    async fn no_healthy_worker_selects_none() {
        let workers = vec![worker("http://d0")];
        workers[0].set_healthy(false);
        assert_eq!(pick(&workers, Some(PROMPT)).await, None);
    }
}
