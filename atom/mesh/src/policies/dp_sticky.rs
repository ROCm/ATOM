//! Data-parallel worker routing with session affinity.
//!
//! Requests carrying `X-Session-ID` are pinned to the first healthy worker
//! selected for that session. A new session whose `X-Dynamo-Parent-Session-ID`
//! names a live session goes to that parent's worker, so an agent's subagents
//! reuse its prefix cache. Requests without a session ID use minimum-load
//! balancing. A stale mapping is replaced when its worker is no longer healthy
//! or a candidate (another DP rank under idx2idx), the session has been idle
//! for too long, or a request of the session failed with a server error or got
//! no response on its bound worker. Under ATOM PD idx2idx rank mapping, a
//! failed prefill also releases the decode binding, although the decode was
//! never sent.
//!
//! Where any other new session goes depends on the pool:
//! - Prefill: the worker with the least prefill load, then the fewest live
//!   sessions. A worker's prefill load is the prompt tokens charged to it whose
//!   prefill has not finished ([`Worker::prefill_tokens`]) plus
//!   `request_token_equivalent` per request it is prefilling ([`Worker::load`]).
//!   The policy charges a request its prompt (its tokens, or its text at
//!   [`TEXT_BYTES_PER_TOKEN`] bytes a token), and a session's later request only
//!   what its prompt grew by since the session's previous request, which the
//!   worker's prefix cache does not hold. Sessions differ hugely in size, so the
//!   count of sessions a worker holds says little about the prefill queued on it.
//! - Decode and regular: the worker holding the fewest live sessions, then the
//!   least request load.
//!
//! With a rebalance factor, a prefill session that is neither new nor inherited
//! moves at its next request to the least-loaded worker when its worker's
//! prefill load exceeds `least load * factor + slack`. The move costs its prefix
//! cache, so it is off by default.

use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use async_trait::async_trait;
use dashmap::DashMap;

use super::{
    get_healthy_worker_indices, LoadBalancingPolicy, RouteDecision, SelectWorkerInfo,
    NO_HEALTHY_WORKERS,
};
use crate::{
    core::{Worker, WorkerType},
    observability::metrics::{
        metrics_labels::{
            AFFINITY_EXPIRED, AFFINITY_HIT, AFFINITY_INHERIT, AFFINITY_NEW, AFFINITY_REBALANCE,
            AFFINITY_REBIND, WORKER_CHANGE_RANK_MAPPING,
        },
        MeshMetrics,
    },
    routers::comm::header_utils::extract_sticky_routing_key,
};

const SESSION_REASSIGNMENT_IDLE_TIMEOUT: Duration = Duration::from_secs(120 * 60);
const NO_SESSION: &str = "no_session";
/// Parent session of a subagent's session (sent by aiperf AgentX and Dynamo clients).
const PARENT_SESSION_HEADER: &str = "x-dynamo-parent-session-id";
/// Text bytes standing in for one token when a request's tokens are unknown
/// (as `agentic` estimates them).
const TEXT_BYTES_PER_TOKEN: usize = 4;

/// How `dp_sticky` weighs prefill load and when it moves an established session.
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
            request_token_equivalent: 512,
            rebalance_factor: None,
            rebalance_slack: 0,
        }
    }
}

#[derive(Debug)]
struct StickyAssignment {
    worker: WorkerIdentity,
    last_access: Instant,
    /// Where the session's last request was sent, after DP rank mapping.
    dispatched: Option<WorkerIdentity>,
    /// Why the session was last reassigned, until a request is sent.
    reassigned: Option<&'static str>,
    /// A request of the session failed on its bound worker, so the next
    /// request, a retry included, is placed again.
    failed: bool,
    /// Workers the session's requests failed on since its last hit. Placing
    /// it again leaves them out while another worker is healthy.
    avoid: Vec<WorkerIdentity>,
    /// The session was placed on its parent session's worker.
    inherited: bool,
    /// Prompt tokens of the session's last prefill request, when known.
    prompt_tokens: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct WorkerIdentity {
    url: String,
    dp_rank: Option<usize>,
}

/// One selection: the worker, the session outcome, and the prompt tokens the
/// worker is charged (`None` leaves the charge to the placement layer).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Selection {
    index: Option<usize>,
    outcome: &'static str,
    prefill_tokens: Option<usize>,
}

#[derive(Debug)]
pub struct DpStickyPolicy {
    /// Session ID -> worker identity. The DP rank distinguishes logical workers
    /// that share a common endpoint URL.
    assignments: DashMap<String, StickyAssignment>,
    /// Serializes count -> choose -> insert for new sessions so a burst cannot
    /// pin every session to the same DP rank. Established sessions use the
    /// lock-free assignment lookup above.
    assign_lock: Mutex<()>,
    config: DpStickyConfig,
}

impl DpStickyPolicy {
    pub fn new() -> Self {
        Self::with_config(DpStickyConfig::default())
    }

    pub fn with_config(config: DpStickyConfig) -> Self {
        Self {
            assignments: DashMap::new(),
            assign_lock: Mutex::new(()),
            config,
        }
    }

    fn worker_identity(worker: &Arc<dyn Worker>) -> WorkerIdentity {
        WorkerIdentity {
            url: worker.url().to_string(),
            dp_rank: worker.dp_rank(),
        }
    }

    fn healthy_worker_for_identity(
        workers: &[Arc<dyn Worker>],
        identity: &WorkerIdentity,
    ) -> Option<usize> {
        workers
            .iter()
            .enumerate()
            .find(|(_, worker)| {
                worker.url() == identity.url
                    && worker.dp_rank() == identity.dp_rank
                    && worker.is_healthy()
                    && worker.circuit_breaker().can_execute()
            })
            .map(|(index, _)| index)
    }

    /// Whether `workers` are a prefill pool, placed by prefill load. The
    /// planner passes the candidates of one pool.
    fn is_prefill_pool(workers: &[Arc<dyn Worker>]) -> bool {
        workers
            .first()
            .is_some_and(|worker| matches!(worker.worker_type(), WorkerType::Prefill { .. }))
    }

    /// The request's prompt tokens: its tokens, or its routing text's estimate.
    fn prompt_tokens(info: &SelectWorkerInfo<'_>) -> Option<usize> {
        info.tokens.map(<[u32]>::len).or_else(|| {
            info.request_text
                .filter(|text| !text.is_empty())
                .map(|text| text.len().div_ceil(TEXT_BYTES_PER_TOKEN))
        })
    }

    /// Prompt tokens charged to a session's request when the session stays on
    /// its worker: what the prompt grew by since the session's last request, or
    /// the whole prompt when it did not grow (the prefix cache cannot hold it).
    fn hit_charge(previous: Option<usize>, prompt: Option<usize>) -> Option<usize> {
        let prompt = prompt?;
        Some(match previous {
            Some(previous) if prompt >= previous => prompt - previous,
            _ => prompt,
        })
    }

    /// Prompt tokens charged to `worker` whose prefill has not finished, plus a
    /// request's worth per request it is prefilling.
    fn prefill_load(&self, worker: &dyn Worker) -> u64 {
        (worker.prefill_tokens() as u64).saturating_add(
            self.config
                .request_token_equivalent
                .saturating_mul(worker.load() as u64),
        )
    }

    /// Select the healthy worker with the smallest current load: prefill load
    /// in a prefill pool, else request load.
    fn select_low_load_worker(
        &self,
        workers: &[Arc<dyn Worker>],
        by_prefill: bool,
    ) -> Option<usize> {
        get_healthy_worker_indices(workers)
            .into_iter()
            .min_by_key(|&index| {
                if by_prefill {
                    self.prefill_load(workers[index].as_ref())
                } else {
                    workers[index].load() as u64
                }
            })
    }

    /// Select the healthy worker for a new session, other than the workers in
    /// `avoid` unless every healthy worker is in it: by prefill load, then by
    /// non-expired assignments, in a prefill pool; else by assignments, then by
    /// request load. Caller must hold `assign_lock`.
    fn select_new_session_worker(
        &self,
        workers: &[Arc<dyn Worker>],
        now: Instant,
        avoid: &[WorkerIdentity],
        by_prefill: bool,
    ) -> Option<usize> {
        let mut live_sessions: HashMap<WorkerIdentity, usize> = HashMap::new();
        for entry in self.assignments.iter() {
            if now.saturating_duration_since(entry.last_access) <= SESSION_REASSIGNMENT_IDLE_TIMEOUT
            {
                *live_sessions.entry(entry.worker.clone()).or_insert(0) += 1;
            }
        }

        let mut candidates = get_healthy_worker_indices(workers);
        if !avoid.is_empty() {
            let others: Vec<usize> = candidates
                .iter()
                .copied()
                .filter(|&index| !avoid.contains(&Self::worker_identity(&workers[index])))
                .collect();
            if !others.is_empty() {
                candidates = others;
            }
        }
        candidates.into_iter().min_by_key(|&index| {
            let identity = Self::worker_identity(&workers[index]);
            let sessions = live_sessions.get(&identity).copied().unwrap_or(0) as u64;
            if by_prefill {
                (self.prefill_load(workers[index].as_ref()), sessions)
            } else {
                (sessions, workers[index].load() as u64)
            }
        })
    }

    /// Whether a prefill session on `workers[current]` moves: its worker's
    /// prefill load exceeds the least healthy worker's times the rebalance
    /// factor, plus the slack.
    fn should_rebalance(&self, workers: &[Arc<dyn Worker>], current: usize) -> bool {
        let Some(factor) = self.config.rebalance_factor else {
            return false;
        };
        let Some(least) = get_healthy_worker_indices(workers)
            .into_iter()
            .map(|index| self.prefill_load(workers[index].as_ref()))
            .min()
        else {
            return false;
        };
        let current = self.prefill_load(workers[current].as_ref());
        current as f64 > least as f64 * factor + self.config.rebalance_slack as f64
    }

    fn is_expired(assignment: &StickyAssignment, now: Instant) -> bool {
        now.saturating_duration_since(assignment.last_access) > SESSION_REASSIGNMENT_IDLE_TIMEOUT
    }

    /// The bound worker's index while the session holds it: not idle for too
    /// long, no request failed since it was placed, and its worker is healthy.
    fn bound_worker(
        workers: &[Arc<dyn Worker>],
        assignment: &StickyAssignment,
        now: Instant,
    ) -> Option<usize> {
        if Self::is_expired(assignment, now) || assignment.failed {
            return None;
        }
        Self::healthy_worker_for_identity(workers, &assignment.worker)
    }

    /// Whether an established session on `workers[index]` stays there.
    fn stays(
        &self,
        workers: &[Arc<dyn Worker>],
        index: usize,
        assignment: &StickyAssignment,
        by_prefill: bool,
    ) -> bool {
        !(by_prefill
            && self.config.rebalance_factor.is_some()
            && !assignment.inherited
            && self.should_rebalance(workers, index))
    }

    /// A session that stays on `workers[index]`. A hit clears the workers the
    /// session failed on.
    fn hit(
        assignment: &mut StickyAssignment,
        index: usize,
        now: Instant,
        prompt: Option<usize>,
    ) -> Selection {
        assignment.last_access = now;
        assignment.avoid.clear();
        let prefill_tokens = Self::hit_charge(assignment.prompt_tokens, prompt);
        if prompt.is_some() {
            assignment.prompt_tokens = prompt;
        }
        Selection {
            index: Some(index),
            outcome: AFFINITY_HIT,
            prefill_tokens,
        }
    }

    /// The healthy worker of a new session's live parent session, if any. A
    /// parent that is idle for too long or whose binding a failure released
    /// has no worker to share. Caller must hold `assign_lock`.
    fn parent_session_worker(
        &self,
        workers: &[Arc<dyn Worker>],
        headers: Option<&http::HeaderMap>,
        session_id: &str,
        now: Instant,
    ) -> Option<usize> {
        let parent = headers?
            .get(PARENT_SESSION_HEADER)?
            .to_str()
            .ok()
            .filter(|parent| !parent.is_empty() && *parent != session_id)?;
        let assignment = self.assignments.get(parent)?;
        Self::bound_worker(workers, &assignment, now)
    }

    /// Returns the selection with the session outcome: hit, new, inherit (a
    /// new session placed on its parent's worker), rebind, expired, rebalance,
    /// or no_session for requests without a session ID. In a prefill pool it
    /// also returns the prompt tokens to charge the worker.
    fn select_worker_impl(
        &self,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo<'_>,
    ) -> Selection {
        let by_prefill = Self::is_prefill_pool(workers);
        let prompt = if by_prefill {
            Self::prompt_tokens(info)
        } else {
            None
        };
        let session_id = extract_sticky_routing_key(info.headers);
        let Some(session_id) = session_id else {
            return Selection {
                index: self.select_low_load_worker(workers, by_prefill),
                outcome: NO_SESSION,
                prefill_tokens: prompt,
            };
        };
        let now = Instant::now();

        if let Some(mut assignment) = self.assignments.get_mut(session_id) {
            if let Some(index) = Self::bound_worker(workers, &assignment, now) {
                if self.stays(workers, index, &assignment, by_prefill) {
                    return Self::hit(&mut assignment, index, now, prompt);
                }
            }
        }

        // New, expired, orphaned, failed or rebalanced sessions must assign
        // atomically: another request may have pinned this session while this
        // one waited for the lock.
        let _assign_guard = self
            .assign_lock
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let (outcome, dispatched, avoid) = match self.assignments.get_mut(session_id) {
            None => (AFFINITY_NEW, None, Vec::new()),
            Some(mut assignment) => {
                let outcome = if let Some(index) = Self::bound_worker(workers, &assignment, now) {
                    if self.stays(workers, index, &assignment, by_prefill) {
                        return Self::hit(&mut assignment, index, now, prompt);
                    }
                    AFFINITY_REBALANCE
                } else if Self::is_expired(&assignment, now) {
                    AFFINITY_EXPIRED
                } else {
                    AFFINITY_REBIND
                };
                // Cloned, not taken: with no worker to place it on, the entry
                // keeps the workers the session failed on.
                let avoid = assignment.avoid.clone();
                (outcome, assignment.dispatched.clone(), avoid)
            }
        };

        let inherited = if outcome == AFFINITY_NEW {
            self.parent_session_worker(workers, info.headers, session_id, now)
        } else {
            None
        };
        let Some(selected_index) =
            inherited.or_else(|| self.select_new_session_worker(workers, now, &avoid, by_prefill))
        else {
            return Selection {
                index: None,
                outcome,
                prefill_tokens: None,
            };
        };
        self.assignments.insert(
            session_id.to_string(),
            StickyAssignment {
                worker: Self::worker_identity(&workers[selected_index]),
                last_access: now,
                dispatched,
                reassigned: (outcome != AFFINITY_NEW).then_some(outcome),
                failed: false,
                avoid,
                inherited: inherited.is_some(),
                prompt_tokens: prompt,
            },
        );
        let outcome = if inherited.is_some() {
            AFFINITY_INHERIT
        } else {
            outcome
        };
        Selection {
            index: Some(selected_index),
            outcome,
            prefill_tokens: prompt,
        }
    }
}

impl Default for DpStickyPolicy {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl LoadBalancingPolicy for DpStickyPolicy {
    async fn select_with_decision(
        &self,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo<'_>,
    ) -> (Option<usize>, RouteDecision) {
        let selection = self.select_worker_impl(workers, info);
        let mut decision = RouteDecision::branch(if selection.index.is_some() {
            selection.outcome
        } else {
            NO_HEALTHY_WORKERS
        });
        decision.prefill_tokens = selection.prefill_tokens;
        (selection.index, decision)
    }

    fn on_dispatch(
        &self,
        pool: &'static str,
        headers: Option<&http::HeaderMap>,
        worker: &Arc<dyn Worker>,
    ) {
        let Some(session_id) = extract_sticky_routing_key(headers) else {
            return;
        };
        let Some(mut assignment) = self.assignments.get_mut(session_id) else {
            return;
        };
        let identity = Self::worker_identity(worker);
        // Without a reassignment, rank mapping moved the pinned session, or another in-flight
        // request of the session took the reassignment.
        let reason = assignment
            .reassigned
            .take()
            .unwrap_or(WORKER_CHANGE_RANK_MAPPING);
        if assignment
            .dispatched
            .as_ref()
            .is_some_and(|previous| *previous != identity)
        {
            MeshMetrics::record_session_worker_change(pool, reason);
        }
        assignment.dispatched = Some(identity);
    }

    /// A failure on the session's bound worker releases the binding: the next
    /// request, a retry included, is placed again (`rebind`, or `expired`
    /// after the idle timeout), away from every worker the session failed on
    /// since its last hit while another one is healthy. Under ATOM PD idx2idx,
    /// a failed prefill also releases the decode binding, although the decode
    /// was never sent. A late failure on a worker the session has left keeps
    /// the new binding; one from an older placement on the worker the session
    /// is bound to again releases it, at the cost of one extra rebind.
    fn on_dispatch_failed(&self, headers: Option<&http::HeaderMap>, worker: &Arc<dyn Worker>) {
        let Some(session_id) = extract_sticky_routing_key(headers) else {
            return;
        };
        let identity = Self::worker_identity(worker);
        if let Some(mut assignment) = self.assignments.get_mut(session_id) {
            if assignment.worker == identity {
                assignment.failed = true;
                if !assignment.avoid.contains(&identity) {
                    assignment.avoid.push(identity);
                }
            }
        }
    }

    fn name(&self) -> &'static str {
        "dp_sticky"
    }

    /// The routing text sizes a prefill's prompt when the request is not
    /// tokenized; extracting it costs a copy of the messages' text.
    fn needs_request_text(&self) -> bool {
        true
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{BasicWorkerBuilder, DPAwareWorkerBuilder};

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

    #[tokio::test]
    async fn session_id_is_sticky_while_worker_is_healthy() {
        let policy = DpStickyPolicy::new();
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
        let policy = DpStickyPolicy::new();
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
        let policy = DpStickyPolicy::new();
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
        let policy = DpStickyPolicy::new();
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
        let policy = DpStickyPolicy::new();
        let workers = workers();
        let headers = headers("session-1");
        let info = SelectWorkerInfo {
            headers: Some(&headers),
            ..Default::default()
        };

        assert_eq!(policy.select_worker(&workers, &info).await, Some(0));
        workers[0].increment_load();
        workers[0].increment_load();
        policy.assignments.get_mut("session-1").unwrap().last_access =
            Instant::now() - SESSION_REASSIGNMENT_IDLE_TIMEOUT - Duration::from_secs(1);

        assert_eq!(policy.select_worker(&workers, &info).await, Some(1));
    }

    #[tokio::test]
    async fn session_outcomes_are_reported_as_branches() {
        let policy = DpStickyPolicy::new();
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
        policy: &DpStickyPolicy,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo<'_>,
    ) -> &'static str {
        policy.select_with_decision(workers, info).await.1.branch
    }

    /// Selects a worker for `session` and dispatches the request to it.
    async fn route(
        policy: &DpStickyPolicy,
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

    fn expire(policy: &DpStickyPolicy, session: &str) {
        policy.assignments.get_mut(session).unwrap().last_access =
            Instant::now() - SESSION_REASSIGNMENT_IDLE_TIMEOUT - Duration::from_secs(1);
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
        let policy = DpStickyPolicy::new();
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
        let policy = DpStickyPolicy::new();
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

    fn child_headers(session_id: &str, parent: &str) -> http::HeaderMap {
        let mut headers = headers(session_id);
        // aiperf sends the mixed-case name; HTTP header names are case-insensitive.
        headers.insert("X-Dynamo-Parent-Session-ID", parent.parse().unwrap());
        headers
    }

    /// Routes one request and returns the selected worker with its branch.
    async fn route_with(
        policy: &DpStickyPolicy,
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
        let policy = DpStickyPolicy::new();
        let ranks = dp_workers();

        assert_eq!(
            route_with(&policy, &ranks, &headers("parent")).await,
            (Some(0), "new")
        );
        // Least sessions would pick rank 1; the subagents follow their parent to rank 0.
        for child in ["child-1", "child-2"] {
            assert_eq!(
                route_with(&policy, &ranks, &child_headers(child, "parent")).await,
                (Some(0), "inherit")
            );
        }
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
        assert_eq!(
            route_with(&policy, &ranks, &headers("other")).await,
            (Some(1), "new")
        );
    }

    #[tokio::test]
    async fn new_session_with_unknown_parent_uses_fewest_sessions() {
        let policy = DpStickyPolicy::new();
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
        let policy = DpStickyPolicy::new();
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
    async fn parent_header_is_ignored_for_rebound_and_expired_sessions() {
        let policy = DpStickyPolicy::new();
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
    async fn unavailable_parent_worker_falls_back_to_fewest_sessions() {
        let policy = DpStickyPolicy::new();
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
        let policy = DpStickyPolicy::new();
        let ranks = dp_workers();

        assert_eq!(
            route_with(&policy, &ranks, &headers("parent")).await,
            (Some(0), "new")
        );
        ranks[1].set_healthy(false);
        for session in ["a", "b"] {
            assert_eq!(
                route_with(&policy, &ranks, &headers(session)).await,
                (Some(0), "new")
            );
        }
        ranks[1].set_healthy(true);
        expire(&policy, "parent");
        assert_eq!(
            route_with(&policy, &ranks, &child_headers("child", "parent")).await,
            (Some(1), "new")
        );
    }

    #[tokio::test]
    async fn parent_with_a_failed_request_falls_back_to_fewest_sessions() {
        let policy = DpStickyPolicy::new();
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
        let policy = DpStickyPolicy::new();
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
        policy: &DpStickyPolicy,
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
        let policy = DpStickyPolicy::new();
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
        assert_eq!(policy.prefill_load(ranks[1].as_ref()), 0);
        assert_eq!(
            place(&policy, &ranks, &headers("session-2"), "").await.0,
            Some(1)
        );
    }

    #[tokio::test]
    async fn prefill_load_counts_requests_when_prompts_are_unknown() {
        let policy = DpStickyPolicy::new();
        let ranks = prefill_ranks(2);
        let _r0 = prefilling(&ranks[0], 0);
        assert_eq!(policy.prefill_load(ranks[0].as_ref()), 512);
        assert_eq!(
            place(&policy, &ranks, &headers("session-1"), "").await,
            (Some(1), "new", None)
        );
    }

    #[tokio::test]
    async fn equal_prefill_loads_fall_back_to_the_fewest_sessions() {
        let policy = DpStickyPolicy::new();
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
        let policy = DpStickyPolicy::new();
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
        let policy = DpStickyPolicy::new();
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
        let policy = DpStickyPolicy::new();
        let ranks = prefill_ranks(2);
        assert_eq!(
            place(&policy, &ranks, &headers("parent"), "").await.0,
            Some(0)
        );
        let _r0 = prefilling(&ranks[0], 1 << 20);
        assert_eq!(
            place(&policy, &ranks, &child_headers("child", "parent"), "")
                .await
                .0,
            Some(0)
        );
        assert_eq!(
            route_with(&policy, &ranks, &child_headers("other", "missing")).await,
            (Some(1), "new")
        );
    }

    #[tokio::test]
    async fn established_sessions_stay_without_rebalancing() {
        let policy = DpStickyPolicy::new();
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
        let policy = DpStickyPolicy::new();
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

    fn rebalancing(factor: f64, slack: u64) -> DpStickyPolicy {
        DpStickyPolicy::with_config(DpStickyConfig {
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
        assert_eq!(policy.prefill_load(ranks[0].as_ref()), 1512);
        assert_eq!(
            place(&policy, &ranks, &session, &"x".repeat(80)).await,
            (Some(0), "hit", Some(20))
        );
        let _c = prefilling(&ranks[0], 0);
        assert_eq!(policy.prefill_load(ranks[0].as_ref()), 2024);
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

        let decode = dp_workers();
        assert_eq!(place(&policy, &decode, &headers("d"), "").await.0, Some(0));
        decode[0].increment_load();
        decode[0].increment_load();
        assert_eq!(place(&policy, &decode, &headers("d"), "").await.1, "hit");
    }

    #[tokio::test]
    async fn dispatch_failure_places_the_retry_again() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let policy = DpStickyPolicy::new();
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
        let policy = DpStickyPolicy::new();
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
        let policy = DpStickyPolicy::new();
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
        let policy = DpStickyPolicy::new();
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
        let policy = DpStickyPolicy::new();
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
        let policy = DpStickyPolicy::new();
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
        let policy = DpStickyPolicy::new();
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
        let policy = DpStickyPolicy::new();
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
        let policy = DpStickyPolicy::new();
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
        let policy = DpStickyPolicy::new();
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

    #[tokio::test]
    async fn missing_session_id_uses_load_balancing_fallback() {
        let policy = DpStickyPolicy::new();
        let workers = workers();
        workers[0].increment_load();
        workers[0].increment_load();

        let selected = policy
            .select_worker(&workers, &SelectWorkerInfo::default())
            .await;
        assert_eq!(selected, Some(1));
    }
}
