//! Data-parallel worker routing with session affinity.
//!
//! `dp_sticky` is the session table in [`super::session_affinity`] around
//! [`LeastSessionsPolicy`]. Requests carrying `X-Session-ID` are pinned to the
//! worker picked for the session's first request: the healthy worker holding
//! the fewest live sessions (load breaks ties). Requests without a session ID
//! use minimum-load balancing. A stale mapping is replaced when its worker is
//! no longer healthy or a candidate (another DP rank under idx2idx), the
//! session has been idle for too long, or a request of the session failed with
//! a server error or got no response. A new session whose
//! `X-Dynamo-Parent-Session-ID` names a session bound to a usable candidate
//! goes to that parent's worker (`inherit`), so an agent's subagents reuse its
//! prefix cache, while that worker is within the live-session bound described
//! in [`super::session_affinity`].
//!
//! In a PD prefill pool (`PolicyFactory::create_prefill_from_config`) the
//! session table wraps [`LeastPrefillLoadPolicy`] instead: a new session goes
//! to the healthy worker with the least prefill load, then the fewest live
//! sessions. A worker's prefill load is the prompt tokens charged to it whose
//! prefill has not finished ([`Worker::prefill_tokens`]) plus
//! `request_token_equivalent` per request it is prefilling ([`Worker::load`]).
//! Sessions differ hugely in size, so the count of sessions a worker holds says
//! little about the prefill queued on it. The table charges a placement (`new`,
//! `inherit`, `rebind`, `expired` or `rebalance`) its whole prompt (its tokens,
//! or its text at [`TEXT_BYTES_PER_TOKEN`] bytes a token), and a hit only what
//! its prompt grew by since the session's previous request, which the worker's
//! prefix cache does not hold; a hit whose prompt shrank is charged whole. The
//! PD routers charge these tokens to the prefill worker and release them when
//! the prefill leg ends.
//! With a rebalance factor, an established prefill session that was not
//! inherited moves at its next request to the least-loaded worker when its
//! worker's prefill load exceeds `least load * factor + slack`; the move costs
//! its prefix cache, so it is off by default.
//!
//! `dp_session` is the same table around [`RankRoomPolicy`] for a DP-attention
//! decode's ranks (`--dp-aware`), keyed as ATOM keys its DP sessions
//! (`atom_worker::dp_session_id`: `x-dynamo-session-id`, `x-session-id`, then
//! aiperf's `x-correlation-id`). A session keeps its rank while the rank has room
//! for the request within the capacity its engine reports (`max_num_seqs`,
//! `max_pool_tokens` labels, from DP discovery); a full rank moves the session to
//! the least loaded rank with room (`full`), and with none it stays (`overflow`).
//! A rank's room counts every request placed on it, or with `sent_room` only those
//! sent to its engine, while the least-loaded pick still counts every request placed.
//! A session stays on its rank while the rank holds fewer than `max_num_seqs` plus
//! `stay_slack` requests; a move's destination needs a free seat.

use std::sync::Arc;

use async_trait::async_trait;
use rand::seq::IteratorRandom;

use super::{
    agentic::{AgenticCost, Candidate},
    decode_cache::DecodeCacheModel,
    get_healthy_worker_indices,
    session_affinity::{PrefillProfile, SessionAffinityPolicy, SessionProfile},
    LoadBalancingPolicy, RouteDecision, SelectWorkerInfo, DEFAULT_REQUEST_TOKEN_EQUIVALENT,
    NO_HEALTHY_WORKERS, TEXT_BYTES_PER_TOKEN,
};
use crate::{
    config::DpSessionCacheConfig,
    core::{
        steps::worker::local::{MAX_NUM_SEQS_LABEL, MAX_POOL_TOKENS_LABEL},
        Worker,
    },
    observability::metrics::metrics_labels::AFFINITY_OVERFLOW,
    routers::{atom_worker::dp_session_id, comm::header_utils::extract_sticky_routing_key},
};

const NO_SESSION: &str = "no_session";

/// How `dp_sticky` weighs prefill load in a prefill pool, and when it moves an
/// established session.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DpStickyConfig {
    /// Prefill load of one in-flight request, in tokens. Default: 512, as
    /// `agentic` and the engine's `ATOM_DP_LB_REQ_EQUIV`.
    pub request_token_equivalent: u64,
    /// Move an established, not inherited prefill session at its next request
    /// when its worker's prefill load exceeds `least load * factor +
    /// rebalance_slack`. Default: `None`, never.
    pub rebalance_factor: Option<f64>,
    /// Prefill load, in tokens, a session's worker may carry above `least load *
    /// factor` before the session moves. Default: 0.
    pub rebalance_slack: u64,
}

impl Default for DpStickyConfig {
    fn default() -> Self {
        Self {
            request_token_equivalent: DEFAULT_REQUEST_TOKEN_EQUIVALENT,
            rebalance_factor: None,
            rebalance_slack: 0,
        }
    }
}

/// Prompt tokens charged to `worker` whose prefill has not finished, plus
/// `request_token_equivalent` per request it is prefilling: `agentic`'s
/// in-flight cost term ([`AgenticCost::inflight_load`]).
pub(crate) fn prefill_load(worker: &dyn Worker, request_token_equivalent: u64) -> u128 {
    AgenticCost {
        request_token_equivalent,
    }
    .inflight_load(&Candidate::of(0, worker, None))
}

/// A request's prompt tokens: its tokens, or its routing text's estimate.
pub(crate) fn prompt_tokens(info: &SelectWorkerInfo<'_>) -> Option<usize> {
    info.tokens.map(<[u32]>::len).or_else(|| {
        info.request_text
            .filter(|text| !text.is_empty())
            .map(|text| text.len().div_ceil(TEXT_BYTES_PER_TOKEN))
    })
}

impl SessionAffinityPolicy {
    /// `dp_sticky`: sessions keyed on `x-session-id`, placed by fewest live
    /// sessions, and a placement reported as `new`, `rebind` or `expired`. A new
    /// session whose parent session is bound to a usable candidate goes to the
    /// parent's worker (`inherit`) while that worker is within the live-session
    /// bound (see the `session_affinity` module docs).
    pub(crate) fn dp_sticky() -> Self {
        Self::new(
            Arc::new(LeastSessionsPolicy),
            SessionProfile {
                name: "dp_sticky",
                result_as_branch: true,
                inherit_parent: true,
                prefill: None,
                key: extract_sticky_routing_key,
            },
        )
    }

    /// `dp_session`: a session keeps its DP rank while the rank has room; with none
    /// anywhere (`overflow`) the rank's engine admits the request once room frees.
    /// With `sent_room`, room counts only the requests sent to the rank's engine; a
    /// session leaves its rank only once the rank holds `stay_slack` requests past its seats.
    pub(crate) fn dp_session(sent_room: bool, stay_slack: usize) -> Self {
        Self::new(
            Arc::new(RankRoomPolicy {
                sent_room,
                stay_slack,
            }),
            SessionProfile {
                name: "dp_session",
                result_as_branch: true,
                inherit_parent: true,
                prefill: None,
                key: dp_session_id,
            },
        )
    }

    /// `dp_session` placing by a decode cache model when `cache` is set, the rank fixed at
    /// the decode leg with `late_bind`; [`Self::dp_session`] without one.
    pub(crate) fn dp_session_with(
        sent_room: bool,
        stay_slack: usize,
        cache: Option<DpSessionCacheConfig>,
        late_bind: bool,
    ) -> Self {
        let policy = Self::dp_session(sent_room, stay_slack);
        match cache {
            Some(cache) => {
                policy.with_decode_cache(Arc::new(DecodeCacheModel::new(cache)), late_bind)
            }
            None => policy,
        }
    }

    /// `dp_sticky` for a PD prefill pool: as [`Self::dp_sticky`], but a new
    /// session goes to the least prefill load ([`LeastPrefillLoadPolicy`]), the
    /// table charges each request its prompt (a hit only its growth), and with a
    /// rebalance factor an overloaded session moves (`rebalance`).
    pub(crate) fn dp_sticky_prefill(config: DpStickyConfig) -> Self {
        Self::new(
            Arc::new(LeastPrefillLoadPolicy {
                request_token_equivalent: config.request_token_equivalent,
            }),
            SessionProfile {
                name: "dp_sticky",
                result_as_branch: true,
                inherit_parent: true,
                prefill: Some(PrefillProfile {
                    request_token_equivalent: config.request_token_equivalent,
                    rebalance_factor: config.rebalance_factor,
                    rebalance_slack: config.rebalance_slack,
                }),
                key: extract_sticky_routing_key,
            },
        )
    }
}

/// `dp_sticky`'s placement in a prefill pool: the healthy worker with the least
/// prefill load, then the fewest live sessions (the session table passes the
/// counts when it places a session). A request without a session key goes to
/// the least prefill load and is reported as `no_session`. Either way the
/// decision charges the request's prompt.
#[derive(Debug)]
pub(crate) struct LeastPrefillLoadPolicy {
    pub request_token_equivalent: u64,
}

#[async_trait]
impl LoadBalancingPolicy for LeastPrefillLoadPolicy {
    async fn select_with_decision(
        &self,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo<'_>,
    ) -> (Option<usize>, RouteDecision) {
        let counts = info.session_counts;
        let sessions = |index: usize| counts.and_then(|counts| counts.get(index).copied());
        let selected = get_healthy_worker_indices(workers)
            .into_iter()
            .min_by_key(|&index| {
                (
                    prefill_load(workers[index].as_ref(), self.request_token_equivalent),
                    sessions(index).unwrap_or(0),
                )
            });
        let branch = if selected.is_some() {
            NO_SESSION
        } else {
            NO_HEALTHY_WORKERS
        };
        let mut decision = RouteDecision::branch(branch);
        decision.prefill_tokens = prompt_tokens(info);
        (selected, decision)
    }

    fn name(&self) -> &'static str {
        "least_prefill_load"
    }

    /// The routing text sizes a prompt that comes without tokens; extracting it
    /// costs a copy of the messages' text, so only this prefill policy asks.
    fn needs_request_text(&self) -> bool {
        true
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// `dp_sticky`'s placement: the healthy worker with the fewest live sessions,
/// then the lowest load. Without session counts, which the session table
/// passes only when it places a session, the lowest load: a request without a
/// session key, reported as `no_session`. A placement's branch is the session
/// layer's.
#[derive(Debug, Default)]
pub(crate) struct LeastSessionsPolicy;

#[async_trait]
impl LoadBalancingPolicy for LeastSessionsPolicy {
    async fn select_with_decision(
        &self,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo<'_>,
    ) -> (Option<usize>, RouteDecision) {
        let counts = info.session_counts;
        let sessions = |index: usize| counts.and_then(|counts| counts.get(index).copied());
        let selected = get_healthy_worker_indices(workers)
            .into_iter()
            .min_by_key(|&index| (sessions(index).unwrap_or(0), workers[index].load()));
        let branch = if selected.is_some() {
            NO_SESSION
        } else {
            NO_HEALTHY_WORKERS
        };
        (selected, RouteDecision::branch(branch))
    }

    fn name(&self) -> &'static str {
        "least_sessions"
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// The healthy rank with room with the fewest requests, then prompt tokens, in flight:
/// room is within the rank's reported `max_num_seqs` and `max_pool_tokens`; a rank
/// that reports neither is unbounded.
#[derive(Debug, Default)]
pub(crate) struct RankRoomPolicy {
    /// Room leaves out the requests not sent to the rank yet ([`Worker::unsent`]): the
    /// engine's seats and pool hold only what it was sent.
    sent_room: bool,
    /// Requests past `max_num_seqs` a session's rank may hold before the session leaves
    /// it: a move costs the session's decode prefix, a short engine queue costs less.
    stay_slack: usize,
}

impl RankRoomPolicy {
    fn capacity(worker: &dyn Worker, label: &str) -> Option<usize> {
        worker.metadata().labels.get(label)?.parse().ok()
    }

    fn admits(&self, worker: &dyn Worker, prompt_tokens: usize, past_seats: usize) -> bool {
        let (unsent, unsent_kv) = if self.sent_room {
            worker.unsent()
        } else {
            (0, 0)
        };
        Self::capacity(worker, MAX_NUM_SEQS_LABEL).is_none_or(|seats| {
            worker.load().saturating_sub(unsent) < seats.saturating_add(past_seats)
        }) && Self::capacity(worker, MAX_POOL_TOKENS_LABEL)
            .is_none_or(|pool| worker.kv_tokens().saturating_sub(unsent_kv) + prompt_tokens <= pool)
    }

    fn prompt_tokens(info: &SelectWorkerInfo<'_>) -> usize {
        info.tokens.map_or(0, <[u32]>::len)
    }
}

#[async_trait]
impl LoadBalancingPolicy for RankRoomPolicy {
    async fn select_with_decision(
        &self,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo<'_>,
    ) -> (Option<usize>, RouteDecision) {
        let need = Self::prompt_tokens(info);
        let healthy = get_healthy_worker_indices(workers);
        let open: Vec<usize> = healthy
            .iter()
            .copied()
            .filter(|&index| self.admits(workers[index].as_ref(), need, 0))
            .collect();
        let (candidates, branch) = if open.is_empty() {
            (healthy, AFFINITY_OVERFLOW)
        } else {
            (open, NO_SESSION)
        };
        // Loads are read once: they are live counters.
        let loads: Vec<_> = candidates
            .iter()
            .map(|&index| (index, (workers[index].load(), workers[index].kv_tokens())))
            .collect();
        let least = loads.iter().map(|&(_, load)| load).min();
        let selected = loads
            .into_iter()
            .filter(|&(_, load)| Some(load) == least)
            .map(|(index, _)| index)
            .choose(&mut rand::rng());
        let branch = if selected.is_some() {
            branch
        } else {
            NO_HEALTHY_WORKERS
        };
        (selected, RouteDecision::branch(branch))
    }

    fn has_room(&self, worker: &dyn Worker, info: &SelectWorkerInfo<'_>) -> bool {
        self.admits(worker, Self::prompt_tokens(info), 0)
    }

    fn has_room_to_stay(&self, worker: &dyn Worker, info: &SelectWorkerInfo<'_>) -> bool {
        self.admits(worker, Self::prompt_tokens(info), self.stay_slack)
    }

    fn name(&self) -> &'static str {
        "rank_room"
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;
    use crate::{
        core::{BasicWorkerBuilder, DPAwareWorkerBuilder, WorkerType},
        policies::SessionAffinityPolicy,
    };

    fn workers() -> Vec<Arc<dyn Worker>> {
        ["http://worker-1:8000", "http://worker-2:8000"]
            .into_iter()
            .map(|url| {
                Arc::new(
                    BasicWorkerBuilder::new(url)
                        .worker_type(WorkerType::Regular)
                        .build(),
                ) as Arc<dyn Worker>
            })
            .collect()
    }

    fn dp_workers() -> Vec<Arc<dyn Worker>> {
        (0..2)
            .map(|rank| {
                Arc::new(DPAwareWorkerBuilder::new("http://worker:8000", rank, 2).build())
                    as Arc<dyn Worker>
            })
            .collect()
    }

    fn headers(session_id: &str) -> http::HeaderMap {
        let mut headers = http::HeaderMap::new();
        headers.insert("x-session-id", session_id.parse().unwrap());
        headers
    }

    fn expire(policy: &SessionAffinityPolicy, session: &str) {
        policy.set_last_access(
            session,
            Instant::now() - Duration::from_secs(120 * 60) - Duration::from_secs(1),
        );
    }

    #[tokio::test]
    async fn session_id_is_sticky_while_worker_is_healthy() {
        let policy = SessionAffinityPolicy::dp_sticky();
        let workers = workers();
        let headers = headers("session-1");
        let info = SelectWorkerInfo {
            headers: Some(&headers),
            ..Default::default()
        };

        let selected = policy.select_worker(&workers, &info).await.unwrap();
        for _ in 0..10 {
            assert_eq!(policy.select_worker(&workers, &info).await, Some(selected));
        }
    }

    #[tokio::test]
    async fn session_id_stays_on_the_same_dp_rank() {
        let policy = SessionAffinityPolicy::dp_sticky();
        let workers = dp_workers();
        let headers = headers("session-1");
        let info = SelectWorkerInfo {
            headers: Some(&headers),
            ..Default::default()
        };

        workers[0].increment_load();
        assert_eq!(policy.select_worker(&workers, &info).await, Some(1));
        assert_eq!(policy.select_worker(&workers, &info).await, Some(1));
    }

    #[tokio::test]
    async fn new_sessions_are_spread_by_assignment_count() {
        let policy = SessionAffinityPolicy::dp_sticky();
        let workers = dp_workers();

        for (session_id, expected_worker) in [
            ("session-1", 0),
            ("session-2", 1),
            ("session-3", 0),
            ("session-4", 1),
        ] {
            let headers = headers(session_id);
            let info = SelectWorkerInfo {
                headers: Some(&headers),
                ..Default::default()
            };
            assert_eq!(
                policy.select_worker(&workers, &info).await,
                Some(expected_worker)
            );
        }
    }

    #[tokio::test]
    async fn unhealthy_assignment_is_replaced() {
        let policy = SessionAffinityPolicy::dp_sticky();
        let workers = workers();
        let headers = headers("session-1");
        let info = SelectWorkerInfo {
            headers: Some(&headers),
            ..Default::default()
        };

        let initial = policy.select_worker(&workers, &info).await.unwrap();
        workers[initial].set_healthy(false);

        let replacement = policy.select_worker(&workers, &info).await.unwrap();
        assert_ne!(replacement, initial);
        assert_eq!(
            policy.select_worker(&workers, &info).await,
            Some(replacement)
        );
    }

    #[tokio::test]
    async fn expired_session_assignment_is_rebalanced_to_lowest_load_worker() {
        let policy = SessionAffinityPolicy::dp_sticky();
        let workers = workers();
        let headers = headers("session-1");
        let info = SelectWorkerInfo {
            headers: Some(&headers),
            ..Default::default()
        };

        assert_eq!(policy.select_worker(&workers, &info).await, Some(0));
        workers[0].increment_load();
        workers[0].increment_load();
        expire(&policy, "session-1");

        assert_eq!(policy.select_worker(&workers, &info).await, Some(1));
    }

    #[tokio::test]
    async fn session_outcomes_are_reported_as_branches() {
        let policy = SessionAffinityPolicy::dp_sticky();
        let workers = workers();
        let headers = headers("session-1");
        let session = SelectWorkerInfo {
            headers: Some(&headers),
            ..Default::default()
        };
        let no_session = SelectWorkerInfo::default();

        let (first, decision) = policy.select_with_decision(&workers, &session).await;
        let mut branches = vec![decision.branch];
        branches.push(branch(&policy, &workers, &session).await);
        workers[first.unwrap()].set_healthy(false);
        branches.push(branch(&policy, &workers, &session).await);
        expire(&policy, "session-1");
        branches.push(branch(&policy, &workers, &session).await);
        branches.push(branch(&policy, &workers, &no_session).await);
        workers.iter().for_each(|worker| worker.set_healthy(false));
        branches.push(branch(&policy, &workers, &session).await);

        assert_eq!(
            branches,
            [
                "new",
                "hit",
                "rebind",
                "expired",
                "no_session",
                NO_HEALTHY_WORKERS
            ]
        );
    }

    async fn branch(
        policy: &SessionAffinityPolicy,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo<'_>,
    ) -> &'static str {
        policy.select_with_decision(workers, info).await.1.branch
    }

    /// Selects a worker for `session` and dispatches the request to it.
    async fn route(
        policy: &SessionAffinityPolicy,
        workers: &[Arc<dyn Worker>],
        pool: &'static str,
        session: &str,
    ) -> usize {
        let headers = headers(session);
        let info = SelectWorkerInfo {
            headers: Some(&headers),
            ..Default::default()
        };
        let selected = policy.select_worker(workers, &info).await.unwrap();
        policy.on_dispatch(pool, Some(&headers), &workers[selected]);
        selected
    }

    fn worker_changes(rendered: &str) -> Vec<&str> {
        let mut changes: Vec<_> = rendered
            .lines()
            .filter(|line| line.starts_with("mesh_session_worker_change_total{"))
            .collect();
        changes.sort_unstable();
        changes
    }

    #[tokio::test]
    async fn worker_changes_count_only_a_different_dispatched_worker() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let policy = SessionAffinityPolicy::dp_sticky();
        let workers = workers();

        // New, then hit: no change.
        assert_eq!(route(&policy, &workers, "regular", "session-1").await, 0);
        assert_eq!(route(&policy, &workers, "regular", "session-1").await, 0);
        // Worker 0 is unavailable: rebind to worker 1.
        workers[0].set_healthy(false);
        assert_eq!(route(&policy, &workers, "regular", "session-1").await, 1);
        workers[0].set_healthy(true);
        // Expired: reassigned to worker 0, a different worker.
        expire(&policy, "session-1");
        assert_eq!(route(&policy, &workers, "regular", "session-1").await, 0);
        // Expired again: reassigned to worker 0, the same worker.
        expire(&policy, "session-1");
        assert_eq!(route(&policy, &workers, "regular", "session-1").await, 0);

        // Ranks behind one URL are different workers.
        let ranks = dp_workers();
        assert_eq!(route(&policy, &ranks, "decode", "session-2").await, 0);
        ranks[0].set_healthy(false);
        assert_eq!(route(&policy, &ranks, "decode", "session-2").await, 1);
        assert_eq!(ranks[0].base_url(), ranks[1].base_url());

        assert_eq!(
            worker_changes(&handle.render()),
            [
                r#"mesh_session_worker_change_total{pool="decode",reason="rebind"} 1"#,
                r#"mesh_session_worker_change_total{pool="regular",reason="expired"} 1"#,
                r#"mesh_session_worker_change_total{pool="regular",reason="rebind"} 1"#,
            ]
        );
    }

    #[tokio::test]
    async fn worker_changes_follow_the_dispatched_rank() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let policy = SessionAffinityPolicy::dp_sticky();
        let ranks = dp_workers();
        let headers = headers("session-1");
        let info = SelectWorkerInfo {
            headers: Some(&headers),
            ..Default::default()
        };

        // The pin stays on rank 0 while rank mapping dispatches to rank 1, 1, then 0.
        for dispatched in [1, 1, 0] {
            assert_eq!(policy.select_worker(&ranks, &info).await, Some(0));
            policy.on_dispatch("prefill", Some(&headers), &ranks[dispatched]);
        }

        assert_eq!(
            worker_changes(&handle.render()),
            [r#"mesh_session_worker_change_total{pool="prefill",reason="rank_mapping"} 1"#]
        );
    }

    fn prefill_policy() -> SessionAffinityPolicy {
        SessionAffinityPolicy::dp_sticky_prefill(DpStickyConfig::default())
    }

    fn prefill_ranks(count: usize) -> Vec<Arc<dyn Worker>> {
        (0..count)
            .map(|rank| {
                Arc::new(
                    DPAwareWorkerBuilder::new("http://prefill:8000", rank, count)
                        .worker_type(WorkerType::Prefill {
                            bootstrap_port: None,
                        })
                        .build(),
                ) as Arc<dyn Worker>
            })
            .collect()
    }

    /// Selects a worker for `headers` with a prompt of `text`, returning the
    /// worker, the branch and the prompt tokens charged.
    async fn place(
        policy: &SessionAffinityPolicy,
        workers: &[Arc<dyn Worker>],
        headers: &http::HeaderMap,
        text: &str,
    ) -> (Option<usize>, &'static str, Option<usize>) {
        let info = SelectWorkerInfo {
            headers: Some(headers),
            request_text: Some(text),
            ..Default::default()
        };
        let (selected, decision) = policy.select_with_decision(workers, &info).await;
        (selected, decision.branch, decision.prefill_tokens)
    }

    /// `tokens` prompt tokens of one prefill in flight on `worker`, as the PD
    /// router charges them until the prefill leg ends.
    fn prefilling(worker: &Arc<dyn Worker>, tokens: usize) -> crate::core::WorkerLoadGuard {
        crate::core::WorkerLoadGuard::new(worker.clone(), None).with_prefill_tokens(tokens)
    }

    #[tokio::test]
    async fn new_prefill_session_goes_to_the_least_loaded_rank() {
        let policy = prefill_policy();
        let ranks = prefill_ranks(3);
        // Rank 0: one 128K prefill in flight. Rank 1: two short ones. Rank 2: four.
        let _r0 = prefilling(&ranks[0], 128 * 1024);
        let r1: Vec<_> = (0..2).map(|_| prefilling(&ranks[1], 1024)).collect();
        let _r2: Vec<_> = (0..4).map(|_| prefilling(&ranks[2], 1024)).collect();
        assert_eq!(
            place(&policy, &ranks, &headers("session-1"), "").await,
            (Some(1), "new", None)
        );

        // Rank 1's prefills finish: it is still least loaded though it holds a session.
        drop(r1);
        assert_eq!(prefill_load(ranks[1].as_ref(), 512), 0);
        assert_eq!(
            place(&policy, &ranks, &headers("session-2"), "").await.0,
            Some(1)
        );
    }

    #[tokio::test]
    async fn prefill_load_counts_requests_when_prompts_are_unknown() {
        let policy = prefill_policy();
        let ranks = prefill_ranks(2);
        let _r0 = prefilling(&ranks[0], 0);
        assert_eq!(prefill_load(ranks[0].as_ref(), 512), 512);
        assert_eq!(
            place(&policy, &ranks, &headers("session-1"), "").await,
            (Some(1), "new", None)
        );
    }

    #[test]
    fn prefill_load_is_agentics_in_flight_cost() {
        let ranks = prefill_ranks(1);
        let _a = prefilling(&ranks[0], 3000);
        let _b = prefilling(&ranks[0], 0);
        let cost = AgenticCost {
            request_token_equivalent: 512,
        };
        let candidate = Candidate::of(0, ranks[0].as_ref(), None);
        assert_eq!(prefill_load(ranks[0].as_ref(), 512), 3000 + 2 * 512);
        assert_eq!(
            prefill_load(ranks[0].as_ref(), 512),
            cost.score(0, &candidate).cost
        );
    }

    #[tokio::test]
    async fn equal_prefill_loads_fall_back_to_the_fewest_sessions() {
        let policy = prefill_policy();
        let ranks = prefill_ranks(2);
        for (session, rank) in [("a", 0), ("b", 1), ("c", 0), ("d", 1)] {
            assert_eq!(
                place(&policy, &ranks, &headers(session), "").await.0,
                Some(rank)
            );
        }
        // Equal load, rank 0 and 1 hold two sessions each: the first wins.
        let _r1 = prefilling(&ranks[1], 100);
        let _r0 = prefilling(&ranks[0], 100);
        assert_eq!(place(&policy, &ranks, &headers("e"), "").await.0, Some(0));
        assert_eq!(place(&policy, &ranks, &headers("f"), "").await.0, Some(1));
    }

    #[tokio::test]
    async fn decode_pools_keep_placing_by_session_count() {
        let policy = SessionAffinityPolicy::dp_sticky();
        let ranks = dp_workers();
        assert_eq!(place(&policy, &ranks, &headers("a"), "").await.0, Some(0));
        // Rank 0 is busier but holds as many sessions as rank 1 after "b".
        ranks[0].increment_load();
        ranks[0].increment_load();
        assert_eq!(place(&policy, &ranks, &headers("b"), "").await.0, Some(1));
        assert_eq!(
            place(&policy, &ranks, &headers("c"), &"x".repeat(400)).await,
            (Some(1), "new", None),
            "load breaks the tie; no prefill is charged outside a prefill pool"
        );
    }

    #[tokio::test]
    async fn prefill_charge_is_the_prompt_then_what_the_session_added() {
        let policy = prefill_policy();
        let ranks = prefill_ranks(2);
        let session = headers("session-1");
        assert_eq!(
            place(&policy, &ranks, &session, &"x".repeat(4000)).await,
            (Some(0), "new", Some(1000))
        );
        assert_eq!(
            place(&policy, &ranks, &session, &"x".repeat(4800)).await,
            (Some(0), "hit", Some(200))
        );
        // The same prompt again adds nothing the prefix cache lacks.
        assert_eq!(
            place(&policy, &ranks, &session, &"x".repeat(4800)).await,
            (Some(0), "hit", Some(0))
        );
        // A prompt that shrank (compacted context) is charged whole.
        assert_eq!(
            place(&policy, &ranks, &session, &"x".repeat(400)).await,
            (Some(0), "hit", Some(100))
        );
        // Unknown prompt: the placement layer charges what it knows.
        assert_eq!(
            place(&policy, &ranks, &session, "").await,
            (Some(0), "hit", None)
        );
        // Tokens, when the router has them, win over the text estimate.
        let tokens = [7u32; 150];
        let info = SelectWorkerInfo {
            headers: Some(&session),
            request_text: Some("short"),
            tokens: Some(&tokens),
            ..Default::default()
        };
        let (_, decision) = policy.select_with_decision(&ranks, &info).await;
        assert_eq!(decision.prefill_tokens, Some(50));
        // Without a session the prompt is charged whole.
        let none = http::HeaderMap::new();
        assert_eq!(
            place(&policy, &ranks, &none, &"x".repeat(40)).await,
            (Some(0), "no_session", Some(10))
        );
    }

    #[tokio::test]
    async fn inherited_parent_wins_over_prefill_load() {
        let policy = prefill_policy();
        let ranks = prefill_ranks(2);
        assert_eq!(
            place(&policy, &ranks, &headers("parent"), "").await.0,
            Some(0)
        );
        let _r0 = prefilling(&ranks[0], 1 << 20);
        // The child's whole prompt is charged to its parent's worker.
        assert_eq!(
            place(
                &policy,
                &ranks,
                &child_headers("child", "parent"),
                &"x".repeat(400)
            )
            .await,
            (Some(0), "inherit", Some(100))
        );
        assert_eq!(
            route_with(&policy, &ranks, &child_headers("other", "missing")).await,
            (Some(1), "new")
        );
    }

    #[tokio::test]
    async fn established_sessions_stay_without_rebalancing() {
        let policy = prefill_policy();
        let ranks = prefill_ranks(2);
        assert_eq!(place(&policy, &ranks, &headers("s"), "").await.0, Some(0));
        let _r0: Vec<_> = (0..8).map(|_| prefilling(&ranks[0], 1 << 20)).collect();
        for _ in 0..3 {
            assert_eq!(place(&policy, &ranks, &headers("s"), "").await.1, "hit");
        }
        assert_eq!(place(&policy, &ranks, &headers("s"), "").await.0, Some(0));
    }

    #[tokio::test]
    async fn a_failed_prefill_session_avoids_its_rank_though_it_is_least_loaded() {
        let policy = prefill_policy();
        let ranks = prefill_ranks(2);
        let session = headers("s");
        assert_eq!(place(&policy, &ranks, &session, "").await.0, Some(0));
        let _r1 = prefilling(&ranks[1], 4096);
        policy.on_dispatch_failed(Some(&session), &ranks[0]);
        assert_eq!(
            place(&policy, &ranks, &session, &"x".repeat(40)).await,
            (Some(1), "rebind", Some(10))
        );
        // A failed parent shares no worker: its child is placed by prefill load.
        policy.on_dispatch_failed(Some(&session), &ranks[1]);
        assert_eq!(
            place(&policy, &ranks, &child_headers("child", "s"), "").await,
            (Some(0), "new", None)
        );
    }

    fn rebalancing(factor: f64, slack: u64) -> SessionAffinityPolicy {
        SessionAffinityPolicy::dp_sticky_prefill(DpStickyConfig {
            rebalance_factor: Some(factor),
            rebalance_slack: slack,
            ..Default::default()
        })
    }

    #[tokio::test]
    async fn rebalancing_moves_a_session_off_an_overloaded_rank() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let policy = rebalancing(2.0, 1000);
        let ranks = prefill_ranks(2);
        let session = headers("s");
        assert_eq!(route(&policy, &ranks, "prefill", "s").await, 0);

        // Rank 0 at 2 * 512 + 1000 = 2024 or less: the session stays.
        let _a = prefilling(&ranks[0], 1000);
        let _b = prefilling(&ranks[1], 0);
        assert_eq!(prefill_load(ranks[0].as_ref(), 512), 1512);
        assert_eq!(
            place(&policy, &ranks, &session, &"x".repeat(80)).await,
            (Some(0), "hit", Some(20))
        );
        let _c = prefilling(&ranks[0], 0);
        assert_eq!(prefill_load(ranks[0].as_ref(), 512), 2024);
        assert_eq!(place(&policy, &ranks, &session, "").await.1, "hit");

        // Above it: the session moves, and its whole prompt is charged to rank 1.
        let _d = prefilling(&ranks[0], 1);
        assert_eq!(
            place(&policy, &ranks, &session, &"x".repeat(80)).await,
            (Some(1), "rebalance", Some(20))
        );
        policy.on_dispatch("prefill", Some(&session), &ranks[1]);
        assert_eq!(place(&policy, &ranks, &session, "").await.1, "hit");
        assert_eq!(
            worker_changes(&handle.render()),
            [r#"mesh_session_worker_change_total{pool="prefill",reason="rebalance"} 1"#]
        );
    }

    #[tokio::test]
    async fn rebalancing_measures_against_the_workers_it_may_move_to() {
        let policy = rebalancing(2.0, 0);
        let ranks = prefill_ranks(3);
        assert_eq!(place(&policy, &ranks, &headers("x"), "").await.0, Some(0));
        let s = headers("s");
        assert_eq!(place(&policy, &ranks, &s, "").await.0, Some(1));
        // s fails on rank 1 and is placed again on rank 2, still avoiding rank 1.
        policy.on_dispatch_failed(Some(&s), &ranks[1]);
        assert_eq!(
            place(&policy, &ranks, &s, "").await,
            (Some(2), "rebind", None)
        );

        // Rank 1 is idle but avoided. Measured against ranks 0 and 2 only, rank
        // 2's load (4608) is under twice rank 0's (2 * 2560), so s stays.
        let _r0 = prefilling(&ranks[0], 2048);
        let _r2 = prefilling(&ranks[2], 4096);
        assert_eq!(place(&policy, &ranks, &s, "").await, (Some(2), "hit", None));

        // The hit cleared the avoided workers: now idle rank 1 takes it.
        assert_eq!(
            place(&policy, &ranks, &s, "").await,
            (Some(1), "rebalance", None)
        );
    }

    #[tokio::test]
    async fn rebalancing_keeps_inherited_sessions_and_decode_pools() {
        let policy = rebalancing(1.0, 0);
        let ranks = prefill_ranks(2);
        assert_eq!(
            place(&policy, &ranks, &headers("parent"), "").await.0,
            Some(0)
        );
        assert_eq!(
            place(&policy, &ranks, &child_headers("child", "parent"), "")
                .await
                .1,
            "inherit"
        );
        let _r0 = prefilling(&ranks[0], 1 << 20);
        assert_eq!(
            place(&policy, &ranks, &headers("child"), "").await,
            (Some(0), "hit", None)
        );
        assert_eq!(
            place(&policy, &ranks, &headers("parent"), "").await.1,
            "rebalance"
        );

        // A decode pool's dp_sticky has no prefill profile, so it never moves.
        let decode_policy = SessionAffinityPolicy::dp_sticky();
        let decode = dp_workers();
        assert_eq!(
            place(&decode_policy, &decode, &headers("d"), "").await.0,
            Some(0)
        );
        decode[0].increment_load();
        decode[0].increment_load();
        assert_eq!(
            place(&decode_policy, &decode, &headers("d"), "").await.1,
            "hit"
        );
    }

    #[tokio::test]
    async fn dispatch_failure_places_the_retry_again() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let policy = SessionAffinityPolicy::dp_sticky();
        let workers = workers();
        let headers = headers("session-1");
        let info = SelectWorkerInfo {
            headers: Some(&headers),
            ..Default::default()
        };

        assert_eq!(route(&policy, &workers, "regular", "session-1").await, 0);
        policy.on_dispatch_failed(Some(&headers), &workers[0]);
        // The retry avoids worker 0, where it failed.
        let (retry, decision) = policy.select_with_decision(&workers, &info).await;
        assert_eq!((retry, decision.branch), (Some(1), "rebind"));
        policy.on_dispatch("regular", Some(&headers), &workers[1]);
        assert_eq!(branch(&policy, &workers, &info).await, "hit");

        assert_eq!(
            worker_changes(&handle.render()),
            [r#"mesh_session_worker_change_total{pool="regular",reason="rebind"} 1"#]
        );
    }

    #[tokio::test]
    async fn a_retry_avoids_the_worker_it_failed_on() {
        let policy = SessionAffinityPolicy::dp_sticky();
        let workers = workers();
        assert_eq!(route(&policy, &workers, "regular", "s1").await, 0);
        assert_eq!(route(&policy, &workers, "regular", "s2").await, 1);
        assert_eq!(route(&policy, &workers, "regular", "s3").await, 0);
        let s2 = headers("s2");
        let info = SelectWorkerInfo {
            headers: Some(&s2),
            ..Default::default()
        };

        // Worker 1 holds fewer sessions, but s2 failed there.
        policy.on_dispatch_failed(Some(&s2), &workers[1]);
        let (retry, decision) = policy.select_with_decision(&workers, &info).await;
        assert_eq!((retry, decision.branch), (Some(0), "rebind"));

        // With no other healthy worker, the retry stays where it failed.
        let only = &workers[1..];
        assert_eq!(route(&policy, only, "regular", "s4").await, 0);
        let s4 = headers("s4");
        policy.on_dispatch_failed(Some(&s4), &only[0]);
        let info = SelectWorkerInfo {
            headers: Some(&s4),
            ..Default::default()
        };
        let (retry, decision) = policy.select_with_decision(only, &info).await;
        assert_eq!((retry, decision.branch), (Some(0), "rebind"));
    }

    #[tokio::test]
    async fn retries_avoid_every_worker_the_session_failed_on_until_a_hit() {
        let policy = SessionAffinityPolicy::dp_sticky();
        let workers: Vec<Arc<dyn Worker>> = ["http://a:8000", "http://b:8000", "http://c:8000"]
            .into_iter()
            .map(|url| Arc::new(BasicWorkerBuilder::new(url).build()) as Arc<dyn Worker>)
            .collect();
        // Worker c holds two other sessions, so a and b are lighter.
        for other in ["other-1", "other-2"] {
            route(&policy, &workers[2..], "regular", other).await;
        }
        assert_eq!(route(&policy, &workers, "regular", "s").await, 0);
        let s = headers("s");

        // a fails, then b: the next retry goes to c, not back to a.
        policy.on_dispatch_failed(Some(&s), &workers[0]);
        assert_eq!(route(&policy, &workers, "regular", "s").await, 1);
        policy.on_dispatch_failed(Some(&s), &workers[1]);
        assert_eq!(route(&policy, &workers, "regular", "s").await, 2);

        // A hit on c clears the set: a failure on c then avoids c alone.
        assert_eq!(route(&policy, &workers, "regular", "s").await, 2);
        policy.on_dispatch_failed(Some(&s), &workers[2]);
        assert_eq!(route(&policy, &workers, "regular", "s").await, 0);
    }

    #[tokio::test]
    async fn a_late_failure_on_the_previous_worker_keeps_the_new_binding() {
        let policy = SessionAffinityPolicy::dp_sticky();
        let workers = workers();
        let headers = headers("session-1");
        let info = SelectWorkerInfo {
            headers: Some(&headers),
            ..Default::default()
        };

        assert_eq!(route(&policy, &workers, "regular", "session-1").await, 0);
        workers[0].set_healthy(false);
        assert_eq!(branch(&policy, &workers, &info).await, "rebind");
        // A request still running on worker 0 fails, before and after the
        // rebound session's next request is sent to worker 1.
        policy.on_dispatch_failed(Some(&headers), &workers[0]);
        policy.on_dispatch("regular", Some(&headers), &workers[1]);
        policy.on_dispatch_failed(Some(&headers), &workers[0]);
        workers[0].set_healthy(true);
        let (selected, decision) = policy.select_with_decision(&workers, &info).await;
        assert_eq!((selected, decision.branch), (Some(1), "hit"));
    }

    #[tokio::test]
    async fn a_failure_off_the_bound_rank_keeps_the_binding() {
        let policy = SessionAffinityPolicy::dp_sticky();
        let ranks = dp_workers();
        let headers = headers("session-1");
        let info = SelectWorkerInfo {
            headers: Some(&headers),
            ..Default::default()
        };

        // The pin is rank 0; the request is sent to rank 1 and fails there.
        // Since the planner selects prefill on the decode rank, this happens only
        // when health changed after planning, and the next request rebinds then.
        assert_eq!(policy.select_worker(&ranks, &info).await, Some(0));
        policy.on_dispatch("prefill", Some(&headers), &ranks[1]);
        policy.on_dispatch_failed(Some(&headers), &ranks[1]);
        assert_eq!(branch(&policy, &ranks, &info).await, "hit");
    }

    #[tokio::test]
    async fn a_hit_clears_the_workers_the_session_failed_on() {
        let policy = SessionAffinityPolicy::dp_sticky();
        let workers: Vec<Arc<dyn Worker>> = ["http://a:8000", "http://b:8000", "http://c:8000"]
            .into_iter()
            .map(|url| Arc::new(BasicWorkerBuilder::new(url).build()) as Arc<dyn Worker>)
            .collect();
        // Worker c holds two other sessions, so a and b are lighter.
        for other in ["other-1", "other-2"] {
            route(&policy, &workers[2..], "regular", other).await;
        }
        let s = headers("s");
        assert_eq!(route(&policy, &workers, "regular", "s").await, 0);
        policy.on_dispatch_failed(Some(&s), &workers[0]);
        assert_eq!(route(&policy, &workers, "regular", "s").await, 1);

        // A hit on b clears a from the set: a failure on b goes back to a,
        // the lighter of a and c.
        assert_eq!(route(&policy, &workers, "regular", "s").await, 1);
        policy.on_dispatch_failed(Some(&s), &workers[1]);
        assert_eq!(route(&policy, &workers, "regular", "s").await, 0);
    }

    #[tokio::test]
    async fn the_failed_workers_survive_a_selection_with_no_healthy_worker() {
        let policy = SessionAffinityPolicy::dp_sticky();
        let workers = workers();
        let headers = headers("s");
        let info = SelectWorkerInfo {
            headers: Some(&headers),
            ..Default::default()
        };
        assert_eq!(route(&policy, &workers, "regular", "s").await, 0);
        // Worker 1 holds another session, so the tie would go back to worker 0.
        assert_eq!(route(&policy, &workers, "regular", "other").await, 1);
        policy.on_dispatch_failed(Some(&headers), &workers[0]);

        workers.iter().for_each(|worker| worker.set_healthy(false));
        assert_eq!(policy.select_worker(&workers, &info).await, None);
        workers.iter().for_each(|worker| worker.set_healthy(true));
        let (selected, decision) = policy.select_with_decision(&workers, &info).await;
        assert_eq!((selected, decision.branch), (Some(1), "rebind"));
    }

    #[tokio::test]
    async fn a_request_placed_before_a_rebind_keeps_the_new_binding() {
        let policy = SessionAffinityPolicy::dp_sticky();
        let workers = workers();
        let headers = headers("session-1");
        let info = SelectWorkerInfo {
            headers: Some(&headers),
            ..Default::default()
        };

        // A PD relay request reserves decode worker 0; its decode is sent
        // after its prefill.
        assert_eq!(policy.select_worker(&workers, &info).await, Some(0));
        // Meanwhile another request of the session fails on worker 0, and the
        // next one is placed on worker 1 and sent there.
        assert_eq!(route(&policy, &workers, "decode", "session-1").await, 0);
        policy.on_dispatch_failed(Some(&headers), &workers[0]);
        assert_eq!(route(&policy, &workers, "decode", "session-1").await, 1);
        // The first request's decode is now sent to worker 0 and fails.
        policy.on_dispatch("decode", Some(&headers), &workers[0]);
        policy.on_dispatch_failed(Some(&headers), &workers[0]);

        let (selected, decision) = policy.select_with_decision(&workers, &info).await;
        assert_eq!((selected, decision.branch), (Some(1), "hit"));
    }

    /// The cost the worker check accepts: a session placed on worker 0, then 1,
    /// then 0 again releases its new binding when a request from its first
    /// placement fails late on worker 0. The session is placed once more.
    #[tokio::test]
    async fn an_older_failure_on_the_worker_the_session_returned_to_releases_it() {
        let policy = SessionAffinityPolicy::dp_sticky();
        let workers = workers();
        let headers = headers("session-1");
        let info = SelectWorkerInfo {
            headers: Some(&headers),
            ..Default::default()
        };

        // The first placement's request is still running on worker 0.
        assert_eq!(route(&policy, &workers, "decode", "session-1").await, 0);
        workers[0].set_healthy(false);
        assert_eq!(route(&policy, &workers, "decode", "session-1").await, 1);
        workers[0].set_healthy(true);
        workers[1].set_healthy(false);
        assert_eq!(route(&policy, &workers, "decode", "session-1").await, 0);
        workers[1].set_healthy(true);
        // The old request fails on worker 0, where the session is bound again.
        policy.on_dispatch_failed(Some(&headers), &workers[0]);

        let (selected, decision) = policy.select_with_decision(&workers, &info).await;
        assert_eq!((selected, decision.branch), (Some(1), "rebind"));
    }

    #[tokio::test]
    async fn a_stale_failure_on_the_rank_the_new_binding_maps_to_keeps_it() {
        let policy = SessionAffinityPolicy::dp_sticky();
        let ranks = dp_workers();
        let headers = headers("session-1");
        let info = SelectWorkerInfo {
            headers: Some(&headers),
            ..Default::default()
        };

        // A request placed on rank 0 is still running there when the
        // session fails on rank 0 and is placed again on rank 1.
        assert_eq!(policy.select_worker(&ranks, &info).await, Some(0));
        policy.on_dispatch("prefill", Some(&headers), &ranks[0]);
        policy.on_dispatch_failed(Some(&headers), &ranks[0]);
        assert_eq!(policy.select_worker(&ranks, &info).await, Some(1));
        // Rank mapping sends the current request to rank 0, then the stale
        // request fails there.
        policy.on_dispatch("prefill", Some(&headers), &ranks[0]);
        policy.on_dispatch_failed(Some(&headers), &ranks[0]);

        let (selected, decision) = policy.select_with_decision(&ranks, &info).await;
        assert_eq!((selected, decision.branch), (Some(1), "hit"));
    }

    fn child_headers(session_id: &str, parent: &str) -> http::HeaderMap {
        let mut headers = headers(session_id);
        // aiperf sends the mixed-case name; HTTP header names are case-insensitive.
        headers.insert("X-Dynamo-Parent-Session-ID", parent.parse().unwrap());
        headers
    }

    /// Routes one request and returns the selected worker with its branch.
    async fn route_with(
        policy: &SessionAffinityPolicy,
        workers: &[Arc<dyn Worker>],
        headers: &http::HeaderMap,
    ) -> (Option<usize>, &'static str) {
        let info = SelectWorkerInfo {
            headers: Some(headers),
            ..Default::default()
        };
        let (selected, decision) = policy.select_with_decision(workers, &info).await;
        (selected, decision.branch)
    }

    #[tokio::test]
    async fn new_session_with_known_parent_goes_to_the_parent_worker() {
        let policy = SessionAffinityPolicy::dp_sticky();
        let ranks = dp_workers();
        let new_session = |session: &'static str, rank| {
            let policy = &policy;
            let ranks = &ranks;
            async move {
                assert_eq!(
                    route_with(policy, ranks, &headers(session)).await,
                    (Some(rank), "new")
                );
            }
        };

        new_session("parent", 0).await;
        // Unrelated sessions keep rank 1 level with rank 0, so the subagents stay
        // within the live-session bound of their parent's rank.
        new_session("other-1", 1).await;
        // Least sessions would pick either rank; the subagent follows its parent to rank 0.
        assert_eq!(
            route_with(&policy, &ranks, &child_headers("child-1", "parent")).await,
            (Some(0), "inherit")
        );
        new_session("other-2", 1).await;
        assert_eq!(
            route_with(&policy, &ranks, &child_headers("child-2", "parent")).await,
            (Some(0), "inherit")
        );
        new_session("other-3", 1).await;
        // A nested subagent chains through its direct parent.
        assert_eq!(
            route_with(&policy, &ranks, &child_headers("grandchild", "child-1")).await,
            (Some(0), "inherit")
        );
        // The inherited session is then pinned like any other.
        assert_eq!(
            route_with(&policy, &ranks, &child_headers("child-1", "parent")).await,
            (Some(0), "hit")
        );
        assert_eq!(
            route_with(&policy, &ranks, &headers("child-2")).await,
            (Some(0), "hit")
        );
        // A session without a parent still goes to the rank with the fewest sessions.
        new_session("other-4", 1).await;
    }

    #[tokio::test]
    async fn a_parent_worker_over_the_session_bound_is_not_inherited() {
        let policy = SessionAffinityPolicy::dp_sticky();
        let ranks = dp_workers();

        assert_eq!(
            route_with(&policy, &ranks, &headers("parent")).await,
            (Some(0), "new")
        );
        // Rank 0 holds 1 session, rank 1 none: 1 <= 0 + max(1, 10% of 0.5), so inherit.
        assert_eq!(
            route_with(&policy, &ranks, &child_headers("child-1", "parent")).await,
            (Some(0), "inherit")
        );
        // Rank 0 now holds 2, rank 1 still none: 2 > 0 + 1, so the next subagent is
        // placed as new, on the rank with the fewest sessions.
        assert_eq!(
            route_with(&policy, &ranks, &child_headers("child-2", "parent")).await,
            (Some(1), "new")
        );
        // Once rank 1 catches up, inheritance resumes.
        assert_eq!(
            route_with(&policy, &ranks, &child_headers("child-3", "parent")).await,
            (Some(0), "inherit")
        );
    }

    #[tokio::test]
    async fn new_session_with_unknown_parent_uses_fewest_sessions() {
        let policy = SessionAffinityPolicy::dp_sticky();
        let ranks = dp_workers();

        assert_eq!(
            route_with(&policy, &ranks, &headers("session-1")).await,
            (Some(0), "new")
        );
        assert_eq!(
            route_with(&policy, &ranks, &child_headers("child", "missing")).await,
            (Some(1), "new")
        );
        // An empty or self-referencing parent is ignored.
        assert_eq!(
            route_with(&policy, &ranks, &child_headers("empty", "")).await,
            (Some(0), "new")
        );
        assert_eq!(
            route_with(&policy, &ranks, &child_headers("self", "self")).await,
            (Some(1), "new")
        );
    }

    #[tokio::test]
    async fn parent_header_does_not_move_an_established_session() {
        let policy = SessionAffinityPolicy::dp_sticky();
        let ranks = dp_workers();

        assert_eq!(
            route_with(&policy, &ranks, &headers("parent")).await,
            (Some(0), "new")
        );
        assert_eq!(
            route_with(&policy, &ranks, &headers("session")).await,
            (Some(1), "new")
        );
        assert_eq!(
            route_with(&policy, &ranks, &child_headers("session", "parent")).await,
            (Some(1), "hit")
        );
    }

    #[tokio::test]
    async fn parent_header_is_ignored_for_expired_sessions() {
        let policy = SessionAffinityPolicy::dp_sticky();
        let ranks = dp_workers();

        assert_eq!(
            route_with(&policy, &ranks, &headers("parent")).await,
            (Some(0), "new")
        );
        assert_eq!(
            route_with(&policy, &ranks, &headers("session")).await,
            (Some(1), "new")
        );
        assert_eq!(
            route_with(&policy, &ranks, &headers("other")).await,
            (Some(0), "new")
        );
        // Expired: reassigned by session count (rank 1 holds fewer live sessions), not to the parent.
        expire(&policy, "session");
        assert_eq!(
            route_with(&policy, &ranks, &child_headers("session", "parent")).await,
            (Some(1), "expired")
        );
    }

    #[tokio::test]
    async fn parent_header_is_ignored_for_rebound_sessions() {
        let policy = SessionAffinityPolicy::dp_sticky();
        let workers: Vec<Arc<dyn Worker>> = ["http://a:8000", "http://b:8000", "http://c:8000"]
            .into_iter()
            .map(|url| Arc::new(BasicWorkerBuilder::new(url).build()) as Arc<dyn Worker>)
            .collect();

        assert_eq!(
            route_with(&policy, &workers, &headers("parent")).await,
            (Some(0), "new")
        );
        assert_eq!(
            route_with(&policy, &workers, &headers("session")).await,
            (Some(1), "new")
        );
        // Rebound: reassigned by session count (c holds none), not to the parent's worker a.
        workers[1].set_healthy(false);
        assert_eq!(
            route_with(&policy, &workers, &child_headers("session", "parent")).await,
            (Some(2), "rebind")
        );
    }

    #[tokio::test]
    async fn unavailable_parent_worker_falls_back_to_fewest_sessions() {
        let policy = SessionAffinityPolicy::dp_sticky();
        let ranks = dp_workers();

        assert_eq!(
            route_with(&policy, &ranks, &headers("parent")).await,
            (Some(0), "new")
        );
        ranks[0].set_healthy(false);
        assert_eq!(
            route_with(&policy, &ranks, &child_headers("child", "parent")).await,
            (Some(1), "new")
        );
    }

    #[tokio::test]
    async fn expired_parent_falls_back_to_fewest_sessions() {
        let policy = SessionAffinityPolicy::dp_sticky();
        let ranks = dp_workers();

        assert_eq!(
            route_with(&policy, &ranks, &headers("parent")).await,
            (Some(0), "new")
        );
        assert_eq!(
            route_with(&policy, &ranks, &headers("other")).await,
            (Some(1), "new")
        );
        // The parent's rank is within the live-session bound (it holds none once
        // the parent expires), so only the expiry check keeps the child from
        // inheriting: it is placed as new, on the rank with the fewest sessions.
        expire(&policy, "parent");
        assert_eq!(
            route_with(&policy, &ranks, &child_headers("child", "parent")).await,
            (Some(0), "new")
        );
    }

    #[tokio::test]
    async fn parent_with_a_failed_request_falls_back_to_fewest_sessions() {
        let policy = SessionAffinityPolicy::dp_sticky();
        let ranks = dp_workers();

        assert_eq!(
            route_with(&policy, &ranks, &headers("parent")).await,
            (Some(0), "new")
        );
        assert_eq!(
            route_with(&policy, &ranks, &headers("other")).await,
            (Some(1), "new")
        );
        // The parent's binding is released, so its child is placed like a new session.
        policy.on_dispatch_failed(Some(&headers("parent")), &ranks[0]);
        assert_eq!(
            route_with(&policy, &ranks, &child_headers("child", "parent")).await,
            (Some(0), "new")
        );
    }

    #[tokio::test]
    async fn inherited_session_dispatch_is_not_a_worker_change() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let policy = SessionAffinityPolicy::dp_sticky();
        let ranks = dp_workers();

        assert_eq!(route(&policy, &ranks, "prefill", "parent").await, 0);
        let child = child_headers("child", "parent");
        for _ in 0..2 {
            let (selected, _) = route_with(&policy, &ranks, &child).await;
            assert_eq!(selected, Some(0));
            policy.on_dispatch("prefill", Some(&child), &ranks[0]);
        }
        assert!(worker_changes(&handle.render()).is_empty());
    }

    #[tokio::test]
    async fn missing_session_id_uses_load_balancing_fallback() {
        let policy = SessionAffinityPolicy::dp_sticky();
        let workers = workers();
        workers[0].increment_load();
        workers[0].increment_load();

        let selected = policy
            .select_worker(&workers, &SelectWorkerInfo::default())
            .await;
        assert_eq!(selected, Some(1));
    }

    /// Ranks of one DP-attention decode, each with `seats` request slots and a KV
    /// pool of `pool` tokens, as the decode's `/server_info` reports them.
    fn decode_ranks(count: usize, seats: usize, pool: usize) -> Vec<Arc<dyn Worker>> {
        let labels: std::collections::HashMap<_, _> = [
            (MAX_NUM_SEQS_LABEL.to_string(), seats.to_string()),
            (MAX_POOL_TOKENS_LABEL.to_string(), pool.to_string()),
        ]
        .into();
        (0..count)
            .map(|rank| {
                let worker = DPAwareWorkerBuilder::new("grpc://decode:8000", rank, count)
                    .worker_type(WorkerType::Decode)
                    .labels(labels.clone())
                    .build();
                Arc::new(worker) as Arc<dyn Worker>
            })
            .collect()
    }

    /// A request of `session` with a `prompt`-token prompt, as aiperf sends it: the
    /// session in `X-Correlation-ID`.
    async fn place_session(
        policy: &SessionAffinityPolicy,
        ranks: &[Arc<dyn Worker>],
        session: &str,
        prompt: usize,
    ) -> (Option<usize>, &'static str) {
        let mut headers = http::HeaderMap::new();
        headers.insert("X-Correlation-ID", session.parse().unwrap());
        place_with(policy, ranks, &headers, prompt).await
    }

    /// A request with `headers` and a `prompt`-token prompt.
    async fn place_with(
        policy: &SessionAffinityPolicy,
        ranks: &[Arc<dyn Worker>],
        headers: &http::HeaderMap,
        prompt: usize,
    ) -> (Option<usize>, &'static str) {
        let tokens = vec![0u32; prompt];
        let info = SelectWorkerInfo {
            headers: Some(headers),
            tokens: Some(&tokens),
            ..Default::default()
        };
        let (selected, decision) = policy.select_with_decision(ranks, &info).await;
        (selected, decision.branch)
    }

    /// Takes a request of `prompt` tokens on `rank`, as the router's load guard does.
    fn run(rank: &Arc<dyn Worker>, prompt: usize) -> crate::core::WorkerLoadGuard {
        crate::core::WorkerLoadGuard::new(rank.clone(), None).with_kv_tokens(prompt)
    }

    /// A request placed on `rank` whose prefill still runs: not sent to the rank yet.
    fn pending(rank: &Arc<dyn Worker>, prompt: usize) -> crate::core::WorkerLoadGuard {
        run(rank, prompt).unsent()
    }

    fn off_and_on() -> [SessionAffinityPolicy; 2] {
        [false, true].map(|sent_room| SessionAffinityPolicy::dp_session(sent_room, 0))
    }

    #[tokio::test]
    async fn dp_session_keeps_a_session_on_its_rank_while_the_rank_has_room() {
        let policy = SessionAffinityPolicy::dp_session(false, 0);
        let ranks = decode_ranks(4, 8, 1_000);
        let (rank, branch) = place_session(&policy, &ranks, "s", 100).await;
        assert_eq!(branch, "new");
        let rank = rank.unwrap();
        // The rank carries more than the others, but has room: the session stays.
        let _held: Vec<_> = (0..3).map(|_| run(&ranks[rank], 200)).collect();
        for _ in 0..3 {
            assert_eq!(
                place_session(&policy, &ranks, "s", 300).await,
                (Some(rank), "hit")
            );
        }
    }

    #[tokio::test]
    async fn dp_session_places_a_new_session_on_the_least_loaded_rank_with_room() {
        let policy = SessionAffinityPolicy::dp_session(false, 0);
        let ranks = decode_ranks(3, 4, 1_000);
        let _held = [
            run(&ranks[0], 100),
            run(&ranks[0], 100),
            run(&ranks[1], 900),
            run(&ranks[2], 500),
        ];
        // Rank 1 has the fewest requests with rank 2, but no KV room for 200 tokens.
        assert_eq!(
            place_session(&policy, &ranks, "a", 200).await,
            (Some(2), "new")
        );
        // Fewer requests first, though rank 1 holds the most prompt tokens.
        let _more = run(&ranks[2], 0);
        assert_eq!(
            place_session(&policy, &ranks, "b", 50).await,
            (Some(1), "new")
        );
        // Then fewer prompt tokens.
        let _even = run(&ranks[1], 0);
        assert_eq!(
            place_session(&policy, &ranks, "c", 50).await,
            (Some(0), "new")
        );
    }

    #[tokio::test]
    async fn dp_session_moves_a_session_off_a_full_rank() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let policy = SessionAffinityPolicy::dp_session(false, 0);
        let ranks = decode_ranks(2, 2, 1_000);
        let (first, _) = place_session(&policy, &ranks, "s", 100).await;
        let first = first.unwrap();
        let mut headers = http::HeaderMap::new();
        headers.insert("x-correlation-id", "s".parse().unwrap());
        policy.on_dispatch("decode", Some(&headers), &ranks[first]);
        // Its rank's slots fill up: the next turn moves, and the session with it.
        let _held = [run(&ranks[first], 100), run(&ranks[first], 100)];
        let other = 1 - first;
        assert_eq!(
            place_session(&policy, &ranks, "s", 100).await,
            (Some(other), "full")
        );
        policy.on_dispatch("decode", Some(&headers), &ranks[other]);
        assert_eq!(
            place_session(&policy, &ranks, "s", 100).await,
            (Some(other), "hit")
        );
        // A rank whose KV pool cannot take the prompt is full too.
        let _kv = run(&ranks[other], 950);
        assert_eq!(
            place_session(&policy, &ranks, "t", 100).await,
            (Some(other), "overflow")
        );
        assert_eq!(
            worker_changes(&handle.render()),
            [r#"mesh_session_worker_change_total{pool="decode",reason="full"} 1"#]
        );
    }

    #[tokio::test]
    async fn session_dispatches_count_an_overflowing_rebind_and_skip_sessionless_requests() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let policy = SessionAffinityPolicy::dp_session(false, 0);
        let ranks = decode_ranks(2, 1, 1_000);
        let mut headers = http::HeaderMap::new();
        headers.insert("x-correlation-id", "s".parse().unwrap());
        let (first, _) = place_session(&policy, &ranks, "s", 100).await;
        let first = first.unwrap();
        policy.on_dispatch("decode", Some(&headers), &ranks[first]);
        // Its rank leaves and the other is full: the retry moves under `overflow`.
        ranks[first].set_healthy(false);
        let other = 1 - first;
        let _held = run(&ranks[other], 100);
        assert_eq!(
            place_session(&policy, &ranks, "s", 100).await,
            (Some(other), "overflow")
        );
        policy.on_dispatch("decode", Some(&headers), &ranks[other]);
        // A request without a session overflows too, and is no session dispatch.
        let info = SelectWorkerInfo::default();
        let (sessionless, decision) = policy.select_with_decision(&ranks, &info).await;
        assert_eq!(decision.branch, "overflow");
        policy.on_dispatch("decode", None, &ranks[sessionless.unwrap()]);

        let rendered = handle.render();
        assert_eq!(
            worker_changes(&rendered),
            [r#"mesh_session_worker_change_total{pool="decode",reason="rebind"} 1"#]
        );
        assert!(
            rendered
                .lines()
                .any(|line| line == r#"mesh_session_dispatch_total{pool="decode"} 2"#),
            "{rendered}"
        );
    }

    #[tokio::test]
    async fn dp_session_leaves_a_request_no_rank_has_room_for_to_its_rank_s_engine() {
        let policy = SessionAffinityPolicy::dp_session(false, 0);
        let ranks = decode_ranks(2, 1, 1_000);
        let (rank, _) = place_session(&policy, &ranks, "s", 100).await;
        let rank = rank.unwrap();
        let held = [run(&ranks[0], 100), run(&ranks[1], 100)];
        // Every rank is full: the session keeps its rank, whose engine admits the
        // request when it frees room, and a new session still gets a rank.
        assert_eq!(
            place_session(&policy, &ranks, "s", 100).await,
            (Some(rank), "overflow")
        );
        assert_eq!(place_session(&policy, &ranks, "s", 100).await.1, "overflow");
        assert_eq!(
            place_session(&policy, &ranks, "new", 100).await.1,
            "overflow"
        );
        // Room again: the session is still on its rank.
        drop(held);
        assert_eq!(
            place_session(&policy, &ranks, "s", 100).await,
            (Some(rank), "hit")
        );
    }

    #[tokio::test]
    async fn dp_session_keys_a_session_as_atom_does() {
        let policy = SessionAffinityPolicy::dp_session(false, 0);
        let ranks = decode_ranks(8, 8, 1_000);
        let (rank, _) = place_session(&policy, &ranks, "s", 1).await;
        // x-dynamo-session-id, then x-session-id, then x-correlation-id name it.
        let mut headers = http::HeaderMap::new();
        headers.insert("x-correlation-id", "other".parse().unwrap());
        headers.insert("x-dynamo-session-id", "s".parse().unwrap());
        assert_eq!(route_with(&policy, &ranks, &headers).await, (rank, "hit"));
        assert_eq!(dp_session_id(Some(&headers)), Some("s"));
    }

    #[tokio::test]
    async fn dp_session_bounds_no_rank_that_reports_no_capacity() {
        let policy = SessionAffinityPolicy::dp_session(false, 0);
        let ranks = dp_workers();
        let (rank, _) = place_session(&policy, &ranks, "s", 1_000_000).await;
        let rank = rank.unwrap();
        let _held: Vec<_> = (0..64).map(|_| run(&ranks[rank], 1_000_000)).collect();
        assert_eq!(
            place_session(&policy, &ranks, "s", 1_000_000).await,
            (Some(rank), "hit")
        );
        assert_eq!(
            place_session(&policy, &ranks, "t", 1).await,
            (Some(1 - rank), "new")
        );
    }

    #[tokio::test]
    async fn dp_session_sent_room_keeps_a_session_on_a_rank_whose_seats_are_still_prefilling() {
        let [off, on] = off_and_on();
        let ranks = decode_ranks(2, 2, 1_000);
        let _other = run(&ranks[1], 100);
        for policy in [&off, &on] {
            let placed = place_session(policy, &ranks, "s", 100).await;
            assert_eq!(placed, (Some(0), "new"));
        }
        // Rank 0's seats are placed, but both requests still prefill: its engine has none.
        let mut prefilling = [pending(&ranks[0], 100), pending(&ranks[0], 100)];
        assert_eq!(
            place_session(&off, &ranks, "s", 100).await,
            (Some(1), "full")
        );
        assert_eq!(place_session(&on, &ranks, "s", 100).await, (Some(0), "hit"));
        prefilling[0].sent();
        assert_eq!(place_session(&on, &ranks, "s", 100).await, (Some(0), "hit"));
        // Both sent: rank 0's engine is full, so the session moves.
        prefilling[1].sent();
        assert_eq!(
            place_session(&on, &ranks, "s", 100).await,
            (Some(1), "full")
        );
    }

    #[tokio::test]
    async fn dp_session_sent_room_leaves_unsent_prompts_out_of_the_pool() {
        let [off, on] = off_and_on();
        let ranks = decode_ranks(2, 8, 1_000);
        let _other = run(&ranks[1], 100);
        for policy in [&off, &on] {
            let placed = place_session(policy, &ranks, "s", 100).await;
            assert_eq!(placed, (Some(0), "new"));
        }
        let mut prefilling = pending(&ranks[0], 950);
        assert_eq!(
            place_session(&off, &ranks, "s", 100).await,
            (Some(1), "full")
        );
        assert_eq!(place_session(&on, &ranks, "s", 100).await, (Some(0), "hit"));
        prefilling.sent();
        assert_eq!(
            place_session(&on, &ranks, "s", 100).await,
            (Some(1), "full")
        );
    }

    #[tokio::test]
    async fn dp_session_sent_room_picks_the_rank_with_the_fewest_requests_placed() {
        let [_, on] = off_and_on();
        let ranks = decode_ranks(2, 2, 1_000);
        // Rank 0: two requests still prefilling; rank 1: one its engine has.
        let _held = [
            pending(&ranks[0], 100),
            pending(&ranks[0], 100),
            run(&ranks[1], 100),
        ];
        // Both have room for what they were sent; the pick counts every request placed.
        assert_eq!(place_session(&on, &ranks, "a", 100).await, (Some(1), "new"));
        // With no room anywhere, the overflow pick counts them too.
        let _sent = [
            run(&ranks[0], 100),
            run(&ranks[0], 100),
            run(&ranks[1], 100),
        ];
        assert_eq!(
            place_session(&on, &ranks, "b", 100).await,
            (Some(1), "overflow")
        );
    }

    /// What `RankRoomPolicy` admitted at 3fa0accef7, before requests could be unsent.
    fn admitted_before(worker: &dyn Worker, prompt: usize, seats: usize, pool: usize) -> bool {
        worker.load() < seats && worker.kv_tokens() + prompt <= pool
    }

    #[tokio::test]
    async fn dp_session_room_off_ignores_unsent_requests_and_the_stay_slack_only_stays() {
        let (seats, pool) = (2, 1_000);
        let room = |sent_room, stay_slack| RankRoomPolicy {
            sent_room,
            stay_slack,
        };
        let (off, on) = (RankRoomPolicy::default(), room(true, 0));
        let (placed_slack, sent_slack) = (room(false, 1), room(true, 1));
        for placed in 0..=3 {
            for unsent in 0..=placed {
                for each in [0, 300] {
                    let ranks = decode_ranks(1, seats, pool);
                    let rank = &ranks[0];
                    let _held: Vec<_> = (0..placed)
                        .map(|i| {
                            if i < unsent {
                                pending(rank, each)
                            } else {
                                run(rank, each)
                            }
                        })
                        .collect();
                    for prompt in [0, 100, 400, 1_000] {
                        let tokens = vec![0u32; prompt];
                        let info = SelectWorkerInfo {
                            tokens: Some(&tokens),
                            ..Default::default()
                        };
                        let state = (placed, unsent, each, prompt);
                        let before = admitted_before(rank.as_ref(), prompt, seats, pool);
                        assert_eq!(off.has_room(rank.as_ref(), &info), before, "{state:?}");
                        assert_eq!(off.has_room_to_stay(rank.as_ref(), &info), before);
                        let sent = placed - unsent;
                        let fits = sent < seats && sent * each + prompt <= pool;
                        assert_eq!(on.has_room(rank.as_ref(), &info), fits, "{state:?}");
                        assert_eq!(on.has_room_to_stay(rank.as_ref(), &info), fits);
                        // The slack raises only the bar to stay, by one request past the seats.
                        let kv_fits = |count: usize| count * each + prompt <= pool;
                        assert_eq!(placed_slack.has_room(rank.as_ref(), &info), before);
                        assert_eq!(
                            placed_slack.has_room_to_stay(rank.as_ref(), &info),
                            placed < seats + 1 && kv_fits(placed),
                            "{state:?}"
                        );
                        assert_eq!(sent_slack.has_room(rank.as_ref(), &info), fits);
                        assert_eq!(
                            sent_slack.has_room_to_stay(rank.as_ref(), &info),
                            sent < seats + 1 && kv_fits(sent),
                            "{state:?}"
                        );
                    }
                }
            }
        }
    }

    /// The CLI's two options reach the policy the factory builds: an unsent request
    /// frees its seat for admission, and the slack keeps a session but admits no one.
    #[tokio::test]
    async fn dp_session_cli_options_reach_the_built_policy() {
        use clap::Parser;
        let build = |flags: &str| {
            let cli = crate::cliargs::Cli::try_parse_from(
                format!("atomesh --pd-disaggregation --decode-policy dp_session {flags}")
                    .split_whitespace(),
            )
            .unwrap();
            crate::policies::PolicyFactory::create_from_config(
                &cli.router_args.parse_policy("dp_session"),
            )
        };
        let (off, on) = (
            build(""),
            build("--dp-session-sent-room --dp-session-stay-slack 1"),
        );
        let ranks = decode_ranks(1, 2, 1_000);
        let tokens = vec![0u32; 100];
        let info = SelectWorkerInfo {
            tokens: Some(&tokens),
            ..Default::default()
        };
        let session = headers("s");
        let session_info = SelectWorkerInfo {
            headers: Some(&session),
            tokens: Some(&tokens),
            ..Default::default()
        };
        for policy in [&off, &on] {
            assert_eq!(policy.select_worker(&ranks, &session_info).await, Some(0));
        }
        {
            let _unsent = [pending(&ranks[0], 100), pending(&ranks[0], 100)];
            assert!(!off.has_room(ranks[0].as_ref(), &info));
            assert!(on.has_room(ranks[0].as_ref(), &info));
        }
        let _sent = [run(&ranks[0], 100), run(&ranks[0], 100)];
        assert!(!on.has_room(ranks[0].as_ref(), &info));
        for (policy, branch) in [(&off, "overflow"), (&on, "hit")] {
            let (_, decision) = policy.select_with_decision(&ranks, &session_info).await;
            assert_eq!(decision.branch, branch);
        }
    }

    /// The decisions `dp_session` without `sent_room` makes over a script of requests,
    /// on ranks whose requests are taken by `take`.
    async fn off_decisions(
        take: fn(&Arc<dyn Worker>, usize) -> crate::core::WorkerLoadGuard,
    ) -> Vec<(Option<usize>, &'static str)> {
        let policy = SessionAffinityPolicy::dp_session(false, 0);
        let ranks = decode_ranks(3, 2, 1_000);
        let child = child_headers("c", "s");
        let mut held = vec![
            take(&ranks[1], 50),
            take(&ranks[2], 300),
            take(&ranks[2], 300),
        ];
        let mut decisions = vec![place_session(&policy, &ranks, "s", 100).await];
        held.push(take(&ranks[0], 100));
        decisions.push(place_session(&policy, &ranks, "s", 100).await);
        held.push(take(&ranks[0], 100));
        decisions.push(place_session(&policy, &ranks, "s", 100).await);
        decisions.push(place_with(&policy, &ranks, &child, 100).await);
        held.push(take(&ranks[1], 50));
        decisions.push(place_session(&policy, &ranks, "s", 100).await);
        decisions.push(place_session(&policy, &ranks, "t", 100).await);
        held.truncate(3);
        held.push(take(&ranks[0], 950));
        decisions.push(place_session(&policy, &ranks, "u", 100).await);
        decisions
    }

    #[tokio::test]
    async fn dp_session_without_sent_room_decides_as_before_whatever_is_unsent() {
        let before = [
            (Some(0), "new"),
            (Some(0), "hit"),
            (Some(1), "full"),
            (Some(1), "inherit"),
            (Some(1), "overflow"),
            (Some(1), "overflow"),
            (Some(1), "new"),
        ];
        assert_eq!(off_decisions(run).await, before);
        assert_eq!(off_decisions(pending).await, before);
    }

    #[tokio::test]
    async fn dp_session_sent_room_inherits_a_parent_rank_whose_seats_are_still_prefilling() {
        let [off, on] = off_and_on();
        let ranks = decode_ranks(2, 2, 1_000);
        let _other = run(&ranks[1], 100);
        for policy in [&off, &on] {
            let placed = place_session(policy, &ranks, "p", 100).await;
            assert_eq!(placed, (Some(0), "new"));
        }
        let _prefilling = [pending(&ranks[0], 100), pending(&ranks[0], 100)];
        let child = child_headers("c", "p");
        assert_eq!(
            place_with(&off, &ranks, &child, 100).await,
            (Some(1), "new")
        );
        assert_eq!(
            place_with(&on, &ranks, &child, 100).await,
            (Some(0), "inherit")
        );
        assert_eq!(
            place_with(&on, &ranks, &headers("c"), 100).await,
            (Some(0), "hit")
        );
        // The live-session bound still holds: rank 0 has 2 sessions, rank 1 none.
        assert_eq!(
            place_with(&on, &ranks, &child_headers("c2", "p"), 100).await,
            (Some(1), "new")
        );
    }

    #[tokio::test]
    async fn dp_session_sent_room_rebinds_a_failed_session_away_from_its_rank() {
        let [_, on] = off_and_on();
        let ranks = decode_ranks(2, 2, 1_000);
        let session = headers("s");
        let _other = run(&ranks[1], 100);
        assert_eq!(
            place_with(&on, &ranks, &session, 100).await,
            (Some(0), "new")
        );
        on.on_dispatch("decode", Some(&session), &ranks[0]);
        // It failed on rank 0, which has room and the fewest requests: the retry leaves.
        on.on_dispatch_failed(Some(&session), &ranks[0]);
        assert_eq!(
            place_with(&on, &ranks, &session, 100).await,
            (Some(1), "rebind")
        );
        on.on_dispatch("decode", Some(&session), &ranks[1]);
        // Rank 1's seats are placed, one still prefilling: the session stays.
        let _prefilling = pending(&ranks[1], 100);
        assert_eq!(
            place_with(&on, &ranks, &session, 100).await,
            (Some(1), "hit")
        );
    }

    #[tokio::test]
    async fn dp_session_stay_slack_moves_a_session_only_past_its_rank_s_seats_and_slack() {
        let (slack0, slack1) = (
            SessionAffinityPolicy::dp_session(true, 0),
            SessionAffinityPolicy::dp_session(true, 1),
        );
        let ranks = decode_ranks(2, 2, 1_000);
        let _other = run(&ranks[1], 100);
        for policy in [&slack0, &slack1] {
            let placed = place_session(policy, &ranks, "s", 100).await;
            assert_eq!(placed, (Some(0), "new"));
        }
        // Rank 0's engine has both seats taken; the slack keeps the session there.
        let mut held = vec![run(&ranks[0], 100), run(&ranks[0], 100)];
        assert_eq!(
            place_session(&slack0, &ranks, "s", 100).await,
            (Some(1), "full")
        );
        assert_eq!(
            place_session(&slack1, &ranks, "s", 100).await,
            (Some(0), "hit")
        );
        // A child still needs a free seat on its parent's rank.
        assert_eq!(
            place_with(&slack1, &ranks, &child_headers("c", "s"), 100).await,
            (Some(1), "new")
        );
        // Past the slack, it leaves only for a free seat.
        held.push(run(&ranks[0], 100));
        let busy = run(&ranks[1], 100);
        assert_eq!(
            place_session(&slack1, &ranks, "s", 100).await,
            (Some(0), "overflow")
        );
        drop(busy);
        assert_eq!(
            place_session(&slack1, &ranks, "s", 100).await,
            (Some(1), "full")
        );
        // A new session needs a free seat too: with none anywhere, it overflows.
        let _busy = run(&ranks[1], 100);
        assert_eq!(
            place_session(&slack1, &ranks, "n", 100).await,
            (Some(1), "overflow")
        );
    }
}
