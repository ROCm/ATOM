//! Power-of-two choices load balancing policy

use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicIsize, Ordering},
        Arc, RwLock,
    },
};

use async_trait::async_trait;
use rand::Rng;
use tracing::debug;

use super::{
    get_healthy_worker_indices, LoadBalancingPolicy, RouteDecision, SelectWorkerInfo,
    NO_HEALTHY_WORKERS,
};
use crate::core::Worker;

/// Power-of-two choices policy
///
/// Randomly selects two workers and routes to the one with lower load.
/// This provides good load distribution with minimal coordination overhead.
#[derive(Debug)]
pub struct PowerOfTwoPolicy {
    /// Cached load information from external monitoring
    cached_loads: RwLock<HashMap<String, isize>>,
    /// What one request adds to a sampled load, 0 when a sample counts no requests
    /// (SGLang's tokens) or the monitor has not said. See [`Self::set_request_unit`].
    request_unit: AtomicIsize,
}

impl PowerOfTwoPolicy {
    pub fn new() -> Self {
        Self {
            cached_loads: RwLock::new(HashMap::new()),
            request_unit: AtomicIsize::new(0),
        }
    }

    /// Tells the policy that its sampled loads count requests, `unit` for each. A sample
    /// is then held to at least the router's own in-flight requests on that worker, so a
    /// sample that is old (between two reads, or of an engine that hangs and keeps
    /// reporting its last value) cannot read below what this router alone has
    /// outstanding there. `None` turns that off: the samples are compared as they are.
    pub fn set_request_unit(&self, unit: Option<isize>) {
        self.request_unit
            .store(unit.unwrap_or(0).max(0), Ordering::Relaxed);
    }
}

#[async_trait]
impl LoadBalancingPolicy for PowerOfTwoPolicy {
    async fn select_with_decision(
        &self,
        workers: &[Arc<dyn Worker>],
        _info: &SelectWorkerInfo<'_>,
    ) -> (Option<usize>, RouteDecision) {
        let healthy_indices = get_healthy_worker_indices(workers);

        if healthy_indices.is_empty() {
            return (None, RouteDecision::branch(NO_HEALTHY_WORKERS));
        }

        if healthy_indices.len() == 1 {
            return (
                Some(healthy_indices[0]),
                RouteDecision::branch("single_worker"),
            );
        }

        // Select two random workers - use offset to guarantee different selection in O(1)
        let mut rng = rand::rng();
        let idx1 = rng.random_range(0..healthy_indices.len());
        // Pick idx2 from remaining indices: offset by 1 + random from (len-1) to guarantee different
        let idx2 =
            (idx1 + 1 + rng.random_range(0..healthy_indices.len() - 1)) % healthy_indices.len();

        let worker_idx1 = healthy_indices[idx1];
        let worker_idx2 = healthy_indices[idx2];
        let worker1 = &workers[worker_idx1];
        let worker2 = &workers[worker_idx2];

        // Access cached loads safely
        let loads_guard = self.cached_loads.read().ok();

        // Try to get the loads the monitor sampled from the engines for BOTH workers:
        // tokens for SGLang, requests for ATOM and vLLM
        let load1_sampled = loads_guard
            .as_ref()
            .and_then(|m| m.get(worker1.url()).copied());
        let load2_sampled = loads_guard
            .as_ref()
            .and_then(|m| m.get(worker2.url()).copied());

        // If either worker is missing a sampled load (e.g. monitor failure),
        // we must degrade BOTH to request counts to ensure fairness.
        let (load1, load2, branch) = match (load1_sampled, load2_sampled) {
            (Some(s1), Some(s2)) => {
                // Both have a sampled load. Compare sampled loads, each no lower than
                // the requests this router has in flight on that worker when a sample
                // counts requests. The branch keeps its label, a metric label value,
                // from when every sample was a token count.
                let unit = self.request_unit.load(Ordering::Relaxed);
                // What a sample holds below its request count (vLLM's KV usage, in
                // thousandths) stays in the floor, so two workers at one request count
                // are still told apart by it.
                let floored = |sample: isize, worker: &Arc<dyn Worker>| {
                    if unit <= 0 {
                        return sample;
                    }
                    let below_a_request = if unit > 1 { sample.rem_euclid(unit) } else { 0 };
                    let floor = unit
                        .saturating_mul(worker.load() as isize)
                        .saturating_add(below_a_request);
                    sample.max(floor)
                };
                (floored(s1, worker1), floored(s2, worker2), "token_load")
            }
            _ => {
                // If One or both are missing a sampled load.
                // Fallback to local request counts for BOTH.
                (
                    worker1.load() as isize,
                    worker2.load() as isize,
                    "request_load",
                )
            }
        };

        // Select worker with lower load
        let selected_idx = if load1 <= load2 {
            worker_idx1
        } else {
            worker_idx2
        };

        debug!(
            "Power-of-two selection: {}={} vs {}={} -> selected {}",
            worker1.url(),
            load1,
            worker2.url(),
            load2,
            workers[selected_idx].url()
        );

        // Increment processed counter
        workers[selected_idx].increment_processed();

        (Some(selected_idx), RouteDecision::branch(branch))
    }

    fn name(&self) -> &'static str {
        "power_of_two"
    }

    fn update_loads(&self, loads: &HashMap<String, isize>) {
        if let Ok(mut cached) = self.cached_loads.write() {
            *cached = loads.clone();
        }
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl Default for PowerOfTwoPolicy {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{BasicWorkerBuilder, WorkerType};

    #[tokio::test]
    async fn test_power_of_two_selection() {
        let policy = PowerOfTwoPolicy::new();
        let worker1 = BasicWorkerBuilder::new("http://w1:8000")
            .worker_type(WorkerType::Regular)
            .build();
        let worker2 = BasicWorkerBuilder::new("http://w2:8000")
            .worker_type(WorkerType::Regular)
            .build();
        let worker3 = BasicWorkerBuilder::new("http://w3:8000")
            .worker_type(WorkerType::Regular)
            .build();

        // Set different loads
        for _ in 0..10 {
            worker1.increment_load();
        }
        for _ in 0..5 {
            worker2.increment_load();
        }
        // worker3 has load 0

        let workers: Vec<Arc<dyn Worker>> =
            vec![Arc::new(worker1), Arc::new(worker2), Arc::new(worker3)];

        // Run multiple selections
        let mut selected_counts = [0; 3];
        let info = SelectWorkerInfo::default();
        for _ in 0..100 {
            if let Some(idx) = policy.select_worker(&workers, &info).await {
                selected_counts[idx] += 1;
            }
        }

        // Worker with lowest load (worker3) should be selected most often
        assert!(selected_counts[2] > selected_counts[1]);
        assert!(selected_counts[1] > selected_counts[0]);
    }

    #[tokio::test]
    async fn test_power_of_two_with_cached_loads() {
        let policy = PowerOfTwoPolicy::new();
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
        ];

        // Update cached loads
        let mut loads = HashMap::new();
        loads.insert("http://w1:8000".to_string(), 100);
        loads.insert("http://w2:8000".to_string(), 10);
        policy.update_loads(&loads);

        // Should prefer worker2 with lower cached load
        let mut w2_selected = 0;
        let info = SelectWorkerInfo::default();
        for _ in 0..50 {
            if let Some(idx) = policy.select_worker(&workers, &info).await {
                if idx == 1 {
                    w2_selected += 1;
                }
            }
        }

        // Worker2 should be selected significantly more often
        assert!(w2_selected > 35); // Should win most of the time
    }

    /// Two workers whose samples count requests, `unit` for each request.
    fn sampled_pair(unit: isize, loads: [isize; 2]) -> (PowerOfTwoPolicy, Vec<Arc<dyn Worker>>) {
        let policy = PowerOfTwoPolicy::new();
        policy.set_request_unit(Some(unit));
        let urls = ["http://w1:8000", "http://w2:8000"];
        let workers = urls
            .iter()
            .map(|url| Arc::new(BasicWorkerBuilder::new(*url).build()) as Arc<dyn Worker>)
            .collect();
        policy.update_loads(&HashMap::from([
            (urls[0].to_string(), loads[0]),
            (urls[1].to_string(), loads[1]),
        ]));
        (policy, workers)
    }

    #[tokio::test]
    async fn a_stale_low_sample_loses_once_the_routers_own_requests_exceed_it() {
        // w1's engine hangs and keeps reporting 1 request; w2 reports 6, in vLLM's unit.
        let (policy, workers) = sampled_pair(1000, [1000 + 250, 6000 + 400]);
        let info = SelectWorkerInfo::default();
        // The router's in-flight count on w1 rises, as nothing it sends there ends.
        for in_flight in 0..=6 {
            assert_eq!(workers[0].load(), in_flight);
            assert_eq!(policy.select_worker(&workers, &info).await, Some(0));
            workers[0].increment_load();
        }
        // 7 in flight on w1 read as 7250, its KV usage kept, above w2's 6400: w2 is
        // chosen from here on.
        for _ in 0..5 {
            assert_eq!(policy.select_worker(&workers, &info).await, Some(1));
        }
        // Without the unit the frozen sample wins every pair, as before.
        policy.set_request_unit(None);
        assert_eq!(policy.select_worker(&workers, &info).await, Some(0));
    }

    #[tokio::test]
    async fn a_floored_vllm_load_keeps_its_kv_usage_as_the_tie_break() {
        let info = SelectWorkerInfo::default();
        // Both samples count 2 requests and this router has 5 in flight on each: both
        // read as 5 requests, and the lower KV usage (w2's 10%) still decides.
        let (policy, workers) = sampled_pair(1000, [2000 + 700, 2000 + 100]);
        for worker in &workers {
            for _ in 0..5 {
                worker.increment_load();
            }
        }
        for _ in 0..5 {
            assert_eq!(policy.select_worker(&workers, &info).await, Some(1));
        }

        // w1 is floored from 2 requests to 5, w2 was sampled at 5 and is not: at an equal
        // count w1's KV usage (70%) must not read as 0 and beat w2's 10%.
        let (policy, workers) = sampled_pair(1000, [2000 + 700, 5000 + 100]);
        for _ in 0..5 {
            workers[0].increment_load();
        }
        for _ in 0..5 {
            assert_eq!(policy.select_worker(&workers, &info).await, Some(1));
        }
        // And with the lower KV usage the floored worker is chosen.
        let (policy, workers) = sampled_pair(1000, [2000 + 50, 5000 + 100]);
        for _ in 0..5 {
            workers[0].increment_load();
        }
        for _ in 0..5 {
            assert_eq!(policy.select_worker(&workers, &info).await, Some(0));
        }
    }

    #[tokio::test]
    async fn between_two_samples_a_pair_of_instances_shares_the_requests() {
        // One sample, w1 a request lighter, and 20 requests before the next one.
        let (policy, workers) = sampled_pair(1, [2, 3]);
        let info = SelectWorkerInfo::default();
        let mut chosen = [0usize; 2];
        for _ in 0..20 {
            let idx = policy.select_worker(&workers, &info).await.unwrap();
            workers[idx].increment_load();
            chosen[idx] += 1;
        }
        // w1 takes requests until it reads as w2 does, then each takes one when the
        // other is ahead (a tie goes to either). With the samples alone all 20 went to w1.
        assert!(chosen[0].abs_diff(chosen[1]) <= 2, "{chosen:?}");
    }

    #[tokio::test]
    async fn samples_above_the_routers_own_requests_decide_as_before() {
        // The engines count other routers' requests too: w1 reads 40, w2 reads 30, and
        // this router has 10 on w2 and 2 on w1. By in-flight alone w1 would be chosen.
        let (policy, workers) = sampled_pair(1, [40, 30]);
        for _ in 0..2 {
            workers[0].increment_load();
        }
        for _ in 0..10 {
            workers[1].increment_load();
        }
        let info = SelectWorkerInfo::default();
        assert_eq!(policy.select_worker(&workers, &info).await, Some(1));

        // Token samples (no unit) are not held to a request count: 3 tokens against 5
        // chooses w1 although it has 6 requests in flight.
        let (policy, workers) = sampled_pair(1, [3, 5]);
        for _ in 0..6 {
            workers[0].increment_load();
        }
        assert_eq!(policy.select_worker(&workers, &info).await, Some(1));
        policy.set_request_unit(None);
        assert_eq!(policy.select_worker(&workers, &info).await, Some(0));
    }

    #[tokio::test]
    async fn test_power_of_two_single_worker() {
        let policy = PowerOfTwoPolicy::new();
        let workers: Vec<Arc<dyn Worker>> = vec![Arc::new(
            BasicWorkerBuilder::new("http://w1:8000")
                .worker_type(WorkerType::Regular)
                .build(),
        )];

        // With single worker, should always select it
        assert_eq!(
            policy
                .select_worker(&workers, &SelectWorkerInfo::default())
                .await,
            Some(0)
        );
    }

    #[tokio::test]
    async fn test_reproduce_incompatible_metric_bug() {
        use std::{collections::HashMap, sync::Arc};

        use crate::core::{BasicWorkerBuilder, WorkerType};

        // 1. Setup the policy
        let policy = PowerOfTwoPolicy::new();

        // 2. Create Worker A: Idle (0 reqs), but has high token usage in cache
        let worker_a = BasicWorkerBuilder::new("http://worker_a:8000")
            .worker_type(WorkerType::Regular)
            .build();

        // 3. Create Worker B: Busy (5 reqs), but missing from cache
        let worker_b = BasicWorkerBuilder::new("http://worker_b:8000")
            .worker_type(WorkerType::Regular)
            .build();

        // Manually increment load on Worker B to simulate active requests
        for _ in 0..5 {
            worker_b.increment_load();
        }

        let workers: Vec<Arc<dyn Worker>> = vec![Arc::new(worker_a), Arc::new(worker_b)];

        // 4. Simulate LoadMonitor update:
        // Only Worker A gets a token report. Worker B is missing (e.g. monitor failure).
        let mut loads = HashMap::new();
        loads.insert("http://worker_a:8000".to_string(), 50_000); // 50k tokens load
        policy.update_loads(&loads);

        // 5. Run selection
        let selected_idx = policy
            .select_worker(&workers, &SelectWorkerInfo::default())
            .await
            .expect("Should select a worker");

        // 6. Verify the Fix
        // Logic:
        // - Worker A has token load (50k) but Worker B has NO token load.
        // - Policy should fallback to request counts for BOTH.
        // - A has 0 requests, B has 5 requests.
        // - 0 <= 5, so A should be selected.

        if selected_idx == 0 {
            println!("Bug Fixed: System correctly fell back to request counts and selected idle Worker A.");
        } else {
            println!(
                "Bug PERSISTS: Selected Worker B (Load: 5 reqs) over Worker A (Load: 50k tokens)"
            );
        }

        // Assert that the CORRECT worker (A, index 0) is selected
        assert_eq!(
            selected_idx, 0,
            "The policy failed to handle incompatible metrics. Should select idle Worker A."
        );
    }
    #[tokio::test]
    async fn test_power_of_two_edge_cases() {
        use std::{collections::HashMap, sync::Arc};

        use crate::core::{BasicWorkerBuilder, WorkerType};

        let policy = PowerOfTwoPolicy::new();

        // Helper to create a worker with specific request load
        let create_worker = |url: &str, reqs: usize| {
            let w = BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .build();
            for _ in 0..reqs {
                w.increment_load();
            }
            Arc::new(w)
        };

        //  Scenario 1: Happy Path (Both have Token Data)
        // Worker A: 10 requests, but only 1,000 tokens (Light usage) -> Should be CHOSEN
        // Worker B:  2 requests, but 100,000 tokens (Heavy usage) -> Should be AVOIDED
        // This proves we use high-fidelity metrics when available, ignoring request counts.
        let w_a = create_worker("http://a:8000", 10);
        let w_b = create_worker("http://b:8000", 2);
        let workers_1: Vec<Arc<dyn Worker>> = vec![w_a.clone(), w_b.clone()];

        let mut loads_1 = HashMap::new();
        loads_1.insert("http://a:8000".to_string(), 1_000);
        loads_1.insert("http://b:8000".to_string(), 100_000);
        policy.update_loads(&loads_1);

        let idx_1 = policy
            .select_worker(&workers_1, &SelectWorkerInfo::default())
            .await
            .unwrap();
        assert_eq!(
            idx_1, 0,
            "Happy Path Failed: Should select Worker A (fewer tokens) despite higher request count"
        );

        // Scenario 2: Partial Failure (Worker A has tokens, Worker B is missing)
        // Worker A: 10 requests, 1,000 tokens (Cached)
        // Worker B:  2 requests, MISSING cache
        // Logic: Fallback to requests -> Compare 10 (A) vs 2 (B) -> Select B
        let w_c = create_worker("http://c:8000", 10);
        let w_d = create_worker("http://d:8000", 2);
        let workers_2: Vec<Arc<dyn Worker>> = vec![w_c.clone(), w_d.clone()];

        let mut loads_2 = HashMap::new();
        loads_2.insert("http://c:8000".to_string(), 1_000);
        // http://d:8000 is MISSING
        policy.update_loads(&loads_2);

        let idx_2 = policy
            .select_worker(&workers_2, &SelectWorkerInfo::default())
            .await
            .unwrap();
        assert_eq!(idx_2, 1, "Partial Fail 1 Failed: Should fallback to requests and select Worker B (fewer requests)");

        // Scenario 3: Partial Failure (Worker A is missing, Worker B has tokens)
        // Worker A:  2 requests, MISSING cache
        // Worker B: 10 requests, 1,000 tokens (Cached)
        // Logic: Fallback to requests -> Compare 2 (A) vs 10 (B) -> Select A
        let w_e = create_worker("http://e:8000", 2);
        let w_f = create_worker("http://f:8000", 10);
        let workers_3: Vec<Arc<dyn Worker>> = vec![w_e.clone(), w_f.clone()];

        let mut loads_3 = HashMap::new();
        // http://e:8000 is MISSING
        loads_3.insert("http://f:8000".to_string(), 1_000);
        policy.update_loads(&loads_3);

        let idx_3 = policy
            .select_worker(&workers_3, &SelectWorkerInfo::default())
            .await
            .unwrap();
        assert_eq!(idx_3, 0, "Partial Fail 2 Failed: Should fallback to requests and select Worker A (fewer requests)");

        // Scenario 4: Total Failure (Both missing)
        // Worker A: 5 requests
        // Worker B: 3 requests
        // Logic: Requests vs Requests -> Select B
        let w_g = create_worker("http://g:8000", 5);
        let w_h = create_worker("http://h:8000", 3);
        let workers_4: Vec<Arc<dyn Worker>> = vec![w_g.clone(), w_h.clone()];

        let loads_4 = HashMap::new();
        policy.update_loads(&loads_4);

        let idx_4 = policy
            .select_worker(&workers_4, &SelectWorkerInfo::default())
            .await
            .unwrap();
        assert_eq!(
            idx_4, 1,
            "Total Fail Failed: Should select Worker B based on request count"
        );

        println!("All edge case tests passed successfully.");
    }
}
