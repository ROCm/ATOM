//! Data-parallel worker routing with session affinity.
//!
//! `dp_sticky` is the session table in [`super::session_affinity`] around
//! [`DpStickyPlacement`]. Requests with a session key (the first non-empty
//! header of `--session-id-headers`, `x-session-id` when that list is empty)
//! are pinned to the worker picked for the session's first request: the
//! healthy worker with the least load, then the fewest session bindings (idle
//! ones included until the sweeper drops them). Requests without a session key
//! use minimum-load balancing. A stale mapping is replaced when its worker is
//! no longer healthy or a candidate (another DP rank under idx2idx), the
//! session has been idle for too long, or a request of the session failed with
//! a server error or got no response. A new session whose
//! `X-Dynamo-Parent-Session-ID` names a session bound to a usable candidate
//! goes to that parent's worker (`inherit`), so an agent's subagents reuse its
//! prefix cache, while that worker is within the binding-count bound described
//! in [`super::session_affinity`].
//!
//! A pool's load is one [`LoadSignal`], read where a session is placed and
//! where an established session may move:
//!
//! - In a regular, decode or encode pool, a worker's in-flight requests
//!   ([`Worker::load`]). Sessions differ widely in size, so a worker's live
//!   requests say more about its load than the sessions bound to it. With a
//!   migrate gap (`--dp-sticky-migrate-gap`, decode and regular pools) an
//!   established session, inherited ones included, moves at its next request
//!   to the least-loaded worker when its worker carries at least that many
//!   in-flight requests more. With `--dp-sticky-migrate-prefix-tokens` T the
//!   gap of a session grows by one for every T tokens of the prefix its
//!   worker caches ([`DpStickyMigration`]).
//! - In a PD prefill pool (`PolicyFactory::create_from_config` with the
//!   prefill scope), a worker's prefill load: the prompt tokens charged to it
//!   whose prefill has not finished ([`Worker::prefill_tokens`]) plus
//!   `request_token_equivalent` per request it is prefilling
//!   ([`Worker::load`]). The table charges a placement (`new`, `inherit`,
//!   `rebind`, `expired` or `rebalance`) its whole prompt (its tokens, or its
//!   text at [`TEXT_BYTES_PER_TOKEN`] bytes a token), and a hit only what its
//!   prompt grew by since the session's previous request, which the worker's
//!   prefix cache does not hold; a hit whose prompt shrank is charged whole,
//!   and so is one of a request its engine reads no cached block for
//!   ([`super::PrefixCacheUse::is_read`]). A binding records no salt: a hit
//!   under another `cache_salt` than the session's last is charged what the
//!   prompt grew by, though a vLLM engine shares no block between two salts.
//!   The PD routers charge these tokens to the prefill worker and release
//!   them when the prefill leg ends. With a rebalance factor
//!   (`--dp-sticky-rebalance-factor`), an established session that was not
//!   inherited moves at its next request to the least-loaded worker when its
//!   worker's prefill load exceeds `least load * factor + slack`.
//!
//! Both moves are one [`MoveRule`],
//! `load > least * factor + slack + cached prefix / prefix tokens`, which the
//! session table applies; a move costs the session the prefix its old worker's
//! cache held, so both are off by default.

use std::{num::NonZeroU32, sync::Arc};

use async_trait::async_trait;

use super::{
    agentic::{AgenticCost, Candidate},
    get_healthy_worker_indices,
    session_affinity::{
        LoadSignal, MoveRule, SessionAffinityPolicy, SessionAffinityScope, SessionProfile,
    },
    LoadBalancingPolicy, RouteDecision, SelectWorkerInfo, DEFAULT_REQUEST_TOKEN_EQUIVALENT,
    NO_HEALTHY_WORKERS, TEXT_BYTES_PER_TOKEN,
};
use crate::{config::SessionSettings, core::Worker};

pub(crate) const NO_SESSION: &str = "no_session";

const DP_STICKY: SessionProfile = SessionProfile {
    name: "dp_sticky",
    result_as_branch: true,
    inherit_parent: true,
    load: LoadSignal::Requests,
    moves: None,
};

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

impl DpStickyConfig {
    /// A prefill pool's move rule: with a rebalance factor, a session whose
    /// worker's prefill load exceeds `least * factor + rebalance_slack`.
    fn move_rule(&self) -> Option<MoveRule> {
        self.rebalance_factor.map(|factor| MoveRule {
            factor,
            slack: self.rebalance_slack,
            prefix_tokens: None,
            // An inherited session is where its parent's prefix is.
            moves_inherited: false,
            counts_moved_tokens: false,
        })
    }
}

/// When `dp_sticky` moves an established session in a decode or regular pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DpStickyMigration {
    /// Move a session at its next request when its worker carries at least
    /// this many in-flight requests more than the least-loaded worker a move
    /// may pick (`--dp-sticky-migrate-gap`). At least 1.
    pub gap: usize,
    /// Every this many tokens of the prefix the session's worker caches, taken
    /// to be the longest prompt the session has sent to that worker, raise the
    /// session's gap by one (`--dp-sticky-migrate-prefix-tokens`): a move
    /// costs a long session more than a short one. `None`: one gap for every
    /// session.
    pub prefix_tokens: Option<NonZeroU32>,
}

impl DpStickyMigration {
    /// Over whole requests the gap is `load > least + (gap - 1)`, and the
    /// prefix adds `cached / prefix_tokens` to what the worker may carry.
    fn move_rule(&self) -> MoveRule {
        MoveRule {
            factor: 1.0,
            slack: self.gap.saturating_sub(1) as u64,
            prefix_tokens: self.prefix_tokens,
            // Inherited sessions too: a parent's fan-out lands its subagents
            // on one worker, which is where decode load piles up.
            moves_inherited: true,
            counts_moved_tokens: true,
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

/// A request's prompt tokens: its tokens, or the estimate of its routing text without
/// the digest of its salt in front of it.
pub(crate) fn prompt_tokens(info: &SelectWorkerInfo<'_>) -> Option<usize> {
    info.tokens.map(<[u32]>::len).or_else(|| {
        info.prompt_text_len()
            .map(|text_len| text_len.div_ceil(TEXT_BYTES_PER_TOKEN))
    })
}

impl SessionAffinityPolicy {
    /// `dp_sticky` with the default settings.
    #[cfg(test)]
    pub(crate) fn dp_sticky() -> Self {
        Self::dp_sticky_scoped(
            SessionSettings::default(),
            SessionAffinityScope::Regular,
            None,
        )
    }

    /// `dp_sticky`: sessions placed by fewest in-flight requests, then fewest
    /// session bindings ([`DpStickyPlacement`] over [`LoadSignal::Requests`]),
    /// and a placement reported as `new`, `rebind` or `expired`. A new session
    /// whose parent session is bound to a usable candidate goes to the parent's
    /// worker (`inherit`) while that worker is within the binding-count bound
    /// (see the `session_affinity` module docs). With a `migration`
    /// (`--dp-sticky-migrate-gap`) an established session moves (`rebalance`)
    /// at its next request when its worker carries at least the gap in
    /// in-flight requests more than the least-loaded one; the move costs it the
    /// prefix its worker's cache held, which
    /// [`DpStickyMigration::prefix_tokens`] weighs.
    pub(crate) fn dp_sticky_scoped(
        settings: SessionSettings,
        scope: SessionAffinityScope,
        migration: Option<DpStickyMigration>,
    ) -> Self {
        Self::dp_sticky_over(
            settings,
            scope,
            LoadSignal::Requests,
            migration.map(|migration| migration.move_rule()),
        )
    }

    /// [`Self::dp_sticky_prefill_with`] with the default session settings.
    #[cfg(test)]
    pub(crate) fn dp_sticky_prefill(config: DpStickyConfig) -> Self {
        Self::dp_sticky_prefill_with(SessionSettings::default(), config)
    }

    /// `dp_sticky` for a PD prefill pool: as [`Self::dp_sticky_scoped`], but a
    /// new session goes to the least prefill load ([`DpStickyPlacement`] over
    /// [`LoadSignal::PrefillTokens`]), the table charges each request its
    /// prompt (a hit only its growth, where its engine reads its prefix
    /// cache), and with a rebalance factor an overloaded session moves
    /// (`rebalance`).
    pub(crate) fn dp_sticky_prefill_with(
        affinity: SessionSettings,
        config: DpStickyConfig,
    ) -> Self {
        let load = LoadSignal::PrefillTokens {
            request_token_equivalent: config.request_token_equivalent,
        };
        Self::dp_sticky_over(
            affinity,
            SessionAffinityScope::Prefill,
            load,
            config.move_rule(),
        )
    }

    /// The `dp_sticky` composition over one load: the placement and the move
    /// rule read the same [`LoadSignal`].
    fn dp_sticky_over(
        settings: SessionSettings,
        scope: SessionAffinityScope,
        load: LoadSignal,
        moves: Option<MoveRule>,
    ) -> Self {
        Self::new(
            settings,
            Arc::new(DpStickyPlacement { load }),
            scope,
            SessionProfile {
                load,
                moves,
                ..DP_STICKY
            },
        )
    }
}

/// `dp_sticky`'s placement: the healthy worker with the least load, as `load`
/// reads it, then the fewest session bindings (the session table passes the
/// counts when it places a session; without them, a request without a session
/// key, the least load alone, reported as `no_session`). A placement's branch
/// is the session layer's. In a prefill pool the decision charges the
/// request's prompt.
#[derive(Debug)]
pub(crate) struct DpStickyPlacement {
    pub load: LoadSignal,
}

#[async_trait]
impl LoadBalancingPolicy for DpStickyPlacement {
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
                    self.load.of(workers[index].as_ref()),
                    sessions(index).unwrap_or(0),
                )
            });
        let branch = if selected.is_some() {
            NO_SESSION
        } else {
            NO_HEALTHY_WORKERS
        };
        let mut decision = RouteDecision::branch(branch);
        if self.load.charges_prompts() {
            decision.prefill_tokens = prompt_tokens(info);
        }
        (selected, decision)
    }

    fn name(&self) -> &'static str {
        match self.load {
            LoadSignal::Requests => "least_in_flight",
            LoadSignal::PrefillTokens { .. } => "least_prefill_load",
        }
    }

    /// The routing text sizes a prompt that comes without tokens; extracting it
    /// costs a copy of the messages' text, so only a prefill pool's placement
    /// asks (and the session layer for a move rule that sizes prompts).
    fn needs_request_text(&self) -> bool {
        self.load.charges_prompts()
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
        config::SessionAffinityConfig,
        core::{BasicWorkerBuilder, DPAwareWorkerBuilder, WorkerType},
        policies::{PrefixCacheUse, SessionAffinityPolicy},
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
            Instant::now()
                - Duration::from_secs(SessionAffinityConfig::default().ttl_secs)
                - Duration::from_secs(1),
        );
    }

    fn with_gap(migrate_gap: Option<usize>) -> SessionAffinityPolicy {
        SessionAffinityPolicy::dp_sticky_scoped(
            SessionSettings::default(),
            SessionAffinityScope::Regular,
            migrate_gap.map(|gap| DpStickyMigration {
                gap,
                prefix_tokens: None,
            }),
        )
    }

    /// A gap that grows by one for every `prefix_tokens` cached tokens.
    fn with_prefix(gap: usize, prefix_tokens: u32) -> SessionAffinityPolicy {
        SessionAffinityPolicy::dp_sticky_scoped(
            SessionSettings::default(),
            SessionAffinityScope::Regular,
            Some(DpStickyMigration {
                gap,
                prefix_tokens: Some(NonZeroU32::new(prefix_tokens).expect("at least 1")),
            }),
        )
    }

    /// Selects a worker for `headers` with a prompt of `tokens` tokens,
    /// returning the worker and the branch.
    async fn send(
        policy: &SessionAffinityPolicy,
        workers: &[Arc<dyn Worker>],
        headers: &http::HeaderMap,
        tokens: usize,
    ) -> (Option<usize>, &'static str) {
        let prompt = vec![1u32; tokens];
        let info = SelectWorkerInfo {
            headers: Some(headers),
            tokens: Some(&prompt),
            ..Default::default()
        };
        let (selected, decision) = policy.select_with_decision(workers, &info).await;
        (selected, decision.branch)
    }

    #[test]
    fn request_text_is_extracted_only_for_migration() {
        assert!(!SessionAffinityPolicy::dp_sticky().needs_request_text());
        assert!(!with_gap(None).needs_request_text());
        assert!(with_gap(Some(4)).needs_request_text());
    }

    #[tokio::test]
    async fn new_sessions_go_to_the_fewest_in_flight_requests() {
        let policy = SessionAffinityPolicy::dp_sticky();
        let workers = dp_workers();
        workers[0].increment_load();
        workers[0].increment_load();
        // Rank 1 takes a first session while rank 0 is busy.
        let first = headers("session-0");
        let info = SelectWorkerInfo {
            headers: Some(&first),
            ..Default::default()
        };
        assert_eq!(policy.select_worker(&workers, &info).await, Some(1));
        // Rank 0 now holds fewer sessions (0 vs 1) but more in-flight requests
        // (2 vs 0): the fewest sessions would pick it, the fewest in-flight
        // requests does not.
        let headers = headers("session-1");
        let info = SelectWorkerInfo {
            headers: Some(&headers),
            ..Default::default()
        };
        assert_eq!(policy.select_worker(&workers, &info).await, Some(1));
    }

    fn dp_ranks(n: usize) -> Vec<Arc<dyn Worker>> {
        (0..n)
            .map(|rank| {
                Arc::new(DPAwareWorkerBuilder::new("http://worker:8000", rank, n).build())
                    as Arc<dyn Worker>
            })
            .collect()
    }

    fn add_load(worker: &Arc<dyn Worker>, requests: usize) {
        for _ in 0..requests {
            worker.increment_load();
        }
    }

    #[tokio::test]
    async fn migrate_gap_moves_inherited_sessions_too() {
        let policy = with_gap(Some(3));
        let ranks = dp_ranks(2);
        assert_eq!(place(&policy, &ranks, &headers("p"), "").await.0, Some(0));
        let child = child_headers("c", "p");
        assert_eq!(
            place(&policy, &ranks, &child, "").await,
            (Some(0), "inherit", None)
        );
        // A parent's fan-out piles up on its rank: the subagent moves too.
        add_load(&ranks[0], 3);
        assert_eq!(
            place(&policy, &ranks, &child, "").await,
            (Some(1), "rebalance", None)
        );
    }

    #[tokio::test]
    async fn migrate_gap_measures_against_the_workers_it_may_move_to() {
        let policy = with_gap(Some(3));
        let ranks = dp_ranks(3);
        let s = headers("s");
        assert_eq!(place(&policy, &ranks, &s, "").await.0, Some(0));
        // s fails on rank 0 and is placed again on rank 1, still avoiding rank 0.
        policy.on_dispatch_failed(Some(&s), &ranks[0]);
        assert_eq!(
            place(&policy, &ranks, &s, "").await,
            (Some(1), "rebind", None)
        );
        // Rank 0 is idle but avoided: against rank 2 alone the gap is 1, s stays.
        add_load(&ranks[1], 3);
        add_load(&ranks[2], 2);
        assert_eq!(place(&policy, &ranks, &s, "").await, (Some(1), "hit", None));
        // The hit cleared the avoided workers: now idle rank 0 takes it.
        assert_eq!(
            place(&policy, &ranks, &s, "").await,
            (Some(0), "rebalance", None)
        );
    }

    #[tokio::test]
    async fn a_migration_moves_away_from_the_workers_the_session_failed_on() {
        let policy = with_gap(Some(3));
        let ranks = dp_ranks(3);
        let s = headers("s");
        assert_eq!(place(&policy, &ranks, &s, "").await.0, Some(0));
        // s fails on rank 0 and is placed again on rank 1, still avoiding rank 0.
        policy.on_dispatch_failed(Some(&s), &ranks[0]);
        assert_eq!(
            place(&policy, &ranks, &s, "").await,
            (Some(1), "rebind", None)
        );
        // Three above idle rank 2: s moves there, not back to idle rank 0,
        // which comes first among the least loaded.
        add_load(&ranks[1], 3);
        assert_eq!(
            place(&policy, &ranks, &s, "").await,
            (Some(2), "rebalance", None)
        );
    }

    #[tokio::test]
    async fn a_migration_counts_the_moved_prompt_tokens_by_pool() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let policy = with_gap(Some(2));
        let ranks = dp_ranks(2);
        let s = headers("s");
        let text = "x".repeat(80);
        assert_eq!(place(&policy, &ranks, &s, &text).await.0, Some(0));
        assert_eq!(place(&policy, &ranks, &s, &text).await.1, "hit");
        policy.on_dispatch("regular", Some(&s), &ranks[0]);
        add_load(&ranks[0], 2);
        assert_eq!(place(&policy, &ranks, &s, &text).await.1, "rebalance");
        // Chosen but not yet sent: nothing counted.
        assert!(rebalance_tokens(&handle.render()).is_empty());
        policy.on_dispatch("regular", Some(&s), &ranks[1]);
        // 80 bytes of routing text at 4 bytes a token, counted once.
        policy.on_dispatch("regular", Some(&s), &ranks[1]);
        assert_eq!(
            rebalance_tokens(&handle.render()),
            [r#"mesh_session_rebalance_prompt_tokens_total{pool="regular"} 20"#]
        );
    }

    #[tokio::test]
    async fn a_move_sent_as_the_sessions_first_dispatch_is_counted() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let policy = with_gap(Some(2));
        let ranks = dp_ranks(2);
        let s = headers("s");
        let text = "x".repeat(80);
        // A is placed on rank 0 but not yet sent (still in prefill).
        assert_eq!(place(&policy, &ranks, &s, &text).await.0, Some(0));
        add_load(&ranks[0], 2);
        // B moves the session to rank 1 and is sent first: the session's
        // first dispatch is no worker change, yet the move is counted.
        assert_eq!(place(&policy, &ranks, &s, &text).await.1, "rebalance");
        policy.on_dispatch("regular", Some(&s), &ranks[1]);
        assert_eq!(
            rebalance_tokens(&handle.render()),
            [r#"mesh_session_rebalance_prompt_tokens_total{pool="regular"} 20"#]
        );
    }

    #[tokio::test]
    async fn a_migration_never_sent_counts_nothing() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let policy = with_gap(Some(2));
        let ranks = dp_ranks(3);
        let s = headers("s");
        let text = "x".repeat(80);
        assert_eq!(place(&policy, &ranks, &s, &text).await.0, Some(0));
        policy.on_dispatch("regular", Some(&s), &ranks[0]);
        add_load(&ranks[0], 2);
        // Moved to rank 1, then its prefill fails before the request is sent:
        // the binding is released and the next placement is a rebind, to
        // idle rank 2 (a worker the session never was sent to).
        let moved = place(&policy, &ranks, &s, &text).await;
        assert_eq!((moved.0, moved.1), (Some(1), "rebalance"));
        policy.on_dispatch_failed(Some(&s), &ranks[1]);
        assert_eq!(
            place(&policy, &ranks, &s, &text).await,
            (Some(2), "rebind", None)
        );
        policy.on_dispatch("regular", Some(&s), &ranks[2]);
        assert!(rebalance_tokens(&handle.render()).is_empty());
    }

    #[tokio::test]
    async fn an_older_request_sent_late_leaves_the_move_its_tokens() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let policy = with_gap(Some(2));
        let ranks = dp_ranks(2);
        let s = headers("s");
        let text = "x".repeat(80);
        assert_eq!(place(&policy, &ranks, &s, &text).await.0, Some(0));
        policy.on_dispatch("regular", Some(&s), &ranks[0]);
        // A is routed to rank 0 and waits; B then moves the session to rank 1.
        assert_eq!(place(&policy, &ranks, &s, &text).await.1, "hit");
        add_load(&ranks[0], 2);
        assert_eq!(place(&policy, &ranks, &s, &text).await.1, "rebalance");
        // A is sent first, to rank 0: it does not take B's tokens.
        policy.on_dispatch("regular", Some(&s), &ranks[0]);
        assert!(rebalance_tokens(&handle.render()).is_empty());
        policy.on_dispatch("regular", Some(&s), &ranks[1]);
        assert_eq!(
            rebalance_tokens(&handle.render()),
            [r#"mesh_session_rebalance_prompt_tokens_total{pool="regular"} 20"#]
        );
        // Another late request to rank 0, then one to rank 1: the move was
        // counted once and is not counted again.
        policy.on_dispatch("regular", Some(&s), &ranks[0]);
        policy.on_dispatch("regular", Some(&s), &ranks[1]);
        assert_eq!(
            rebalance_tokens(&handle.render()),
            [r#"mesh_session_rebalance_prompt_tokens_total{pool="regular"} 20"#]
        );
    }

    fn rebalance_tokens(rendered: &str) -> Vec<String> {
        rendered
            .lines()
            .filter(|line| line.starts_with("mesh_session_rebalance_prompt_tokens_total{"))
            .map(str::to_string)
            .collect()
    }

    #[tokio::test]
    async fn a_migrate_gap_sizes_prompts_and_charges_none() {
        // A gap sizes each prompt, to report what a move carries; only a
        // prefill pool charges it. A hit and an inherited session carry none.
        let policy = with_gap(Some(2));
        let ranks = dp_ranks(2);
        let text = "x".repeat(80);
        let parent = headers("p");
        assert_eq!(
            place(&policy, &ranks, &parent, &text).await,
            (Some(0), "new", None)
        );
        assert_eq!(
            place(&policy, &ranks, &parent, &text).await,
            (Some(0), "hit", None)
        );
        assert_eq!(
            place(&policy, &ranks, &child_headers("c", "p"), &text).await,
            (Some(0), "inherit", None)
        );
    }

    #[tokio::test]
    async fn migrate_gap_moves_a_session_only_at_the_gap() {
        let policy = with_gap(Some(3));
        let workers = dp_workers();
        let headers = headers("session-1");
        let info = SelectWorkerInfo {
            headers: Some(&headers),
            ..Default::default()
        };
        assert_eq!(policy.select_worker(&workers, &info).await, Some(0));
        // Two above the least: below the gap, the session stays.
        workers[0].increment_load();
        workers[0].increment_load();
        assert_eq!(policy.select_worker(&workers, &info).await, Some(0));
        // Three above: at the gap it moves, and stays on its new worker.
        workers[0].increment_load();
        assert_eq!(policy.select_worker(&workers, &info).await, Some(1));
        assert_eq!(policy.select_worker(&workers, &info).await, Some(1));
    }

    #[tokio::test]
    async fn a_huge_gap_never_overflows_into_a_move() {
        let policy = with_gap(Some(usize::MAX));
        let workers = dp_workers();
        let headers = headers("session-1");
        let info = SelectWorkerInfo {
            headers: Some(&headers),
            ..Default::default()
        };
        assert_eq!(policy.select_worker(&workers, &info).await, Some(0));
        workers[0].increment_load();
        workers[0].increment_load();
        workers[1].increment_load();
        assert_eq!(policy.select_worker(&workers, &info).await, Some(0));
    }

    #[tokio::test]
    async fn the_gap_is_measured_against_usable_workers_only() {
        let policy = with_gap(Some(2));
        let ranks = dp_ranks(3);
        let s = headers("s");
        assert_eq!(place(&policy, &ranks, &s, "").await.0, Some(0));
        add_load(&ranks[0], 2);
        add_load(&ranks[1], 1);
        // Idle but unhealthy rank 2 does not count: against rank 1 the real
        // gap is 1, below 2, so the session stays.
        ranks[2].set_healthy(false);
        assert_eq!(place(&policy, &ranks, &s, "").await, (Some(0), "hit", None));
    }

    #[tokio::test]
    async fn without_a_gap_sessions_never_move_for_load() {
        let policy = SessionAffinityPolicy::dp_sticky();
        let workers = dp_workers();
        let headers = headers("session-1");
        let info = SelectWorkerInfo {
            headers: Some(&headers),
            ..Default::default()
        };
        assert_eq!(policy.select_worker(&workers, &info).await, Some(0));
        for _ in 0..10 {
            workers[0].increment_load();
        }
        assert_eq!(policy.select_worker(&workers, &info).await, Some(0));
    }

    #[tokio::test]
    async fn a_cached_prefix_raises_its_sessions_gap() {
        let policy = with_prefix(2, 1_000);
        let ranks = dp_ranks(2);
        let long = headers("long");
        assert_eq!(send(&policy, &ranks, &long, 3_500).await, (Some(0), "new"));
        // Four above the least is past the gap of 2, but rank 0 caches the
        // session's 3,500-token prompt: three full thousands make its gap 5.
        add_load(&ranks[0], 4);
        assert_eq!(send(&policy, &ranks, &long, 3_600).await, (Some(0), "hit"));
        // Five above: it moves.
        add_load(&ranks[0], 1);
        assert_eq!(
            send(&policy, &ranks, &long, 3_700).await,
            (Some(1), "rebalance")
        );
        // Its prompt went with it: rank 1 three above rank 0 is past the plain
        // gap, not past the 5 that its 3,700 tokens there make.
        add_load(&ranks[1], 8);
        assert_eq!(send(&policy, &ranks, &long, 3_800).await, (Some(1), "hit"));
    }

    #[tokio::test]
    async fn the_cached_prefix_grows_with_the_sessions_prompts() {
        let policy = with_prefix(2, 1_000);
        let ranks = dp_ranks(2);
        let session = headers("session");
        // Placed with a prompt below one unit: the plain gap so far.
        assert_eq!(send(&policy, &ranks, &session, 500).await, (Some(0), "new"));
        // Its next turn is 3,500 tokens, which rank 0 caches from then on.
        assert_eq!(
            send(&policy, &ranks, &session, 3_500).await,
            (Some(0), "hit")
        );
        // Four above the least: past the gap of 2, within the 5 that three
        // full thousands make.
        add_load(&ranks[0], 4);
        assert_eq!(
            send(&policy, &ranks, &session, 3_600).await,
            (Some(0), "hit")
        );
        add_load(&ranks[0], 1);
        assert_eq!(
            send(&policy, &ranks, &session, 3_700).await,
            (Some(1), "rebalance")
        );
    }

    #[tokio::test]
    async fn a_prefix_below_the_unit_leaves_the_gap_as_it_is() {
        let policy = with_prefix(2, 1_000);
        let ranks = dp_ranks(2);
        let short = headers("short");
        assert_eq!(send(&policy, &ranks, &short, 900).await, (Some(0), "new"));
        add_load(&ranks[0], 1);
        assert_eq!(send(&policy, &ranks, &short, 950).await, (Some(0), "hit"));
        add_load(&ranks[0], 1);
        assert_eq!(
            send(&policy, &ranks, &short, 990).await,
            (Some(1), "rebalance")
        );
    }

    #[tokio::test]
    async fn a_shorter_request_does_not_lower_the_sessions_prefix() {
        let policy = with_prefix(2, 1_000);
        let ranks = dp_ranks(2);
        let session = headers("session");
        assert_eq!(
            send(&policy, &ranks, &session, 8_000).await,
            (Some(0), "new")
        );
        // Nine above the least: past the plain gap, within the 10 that 8,000
        // cached tokens make. A short request of the session (a side call, a
        // subagent that shares the binding) still finds that prefix on rank 0.
        add_load(&ranks[0], 9);
        assert_eq!(
            send(&policy, &ranks, &session, 2_000).await,
            (Some(0), "hit")
        );
        // The session's next long turn is weighed by it too, not by the 2,000.
        assert_eq!(
            send(&policy, &ranks, &session, 8_100).await,
            (Some(0), "hit")
        );
        add_load(&ranks[0], 1);
        assert_eq!(
            send(&policy, &ranks, &session, 8_200).await,
            (Some(1), "rebalance")
        );
    }

    #[tokio::test]
    async fn the_cached_prefix_is_sized_from_the_routing_text_too() {
        let policy = with_prefix(2, 1_000);
        let ranks = dp_ranks(2);
        let session = headers("session");
        // 16,000 bytes are 4,000 tokens: the gap is 6.
        let text = "x".repeat(16_000);
        assert_eq!(place(&policy, &ranks, &session, &text).await.0, Some(0));
        add_load(&ranks[0], 5);
        assert_eq!(
            place(&policy, &ranks, &session, &text).await,
            (Some(0), "hit", None)
        );
        add_load(&ranks[0], 1);
        assert_eq!(
            place(&policy, &ranks, &session, &text).await,
            (Some(1), "rebalance", None)
        );
    }

    #[tokio::test]
    async fn a_request_without_a_prompt_keeps_the_sessions_prefix() {
        let policy = with_prefix(2, 1_000);
        let ranks = dp_ranks(2);
        let session = headers("session");
        assert_eq!(
            send(&policy, &ranks, &session, 8_000).await,
            (Some(0), "new")
        );
        add_load(&ranks[0], 9);
        assert_eq!(
            place(&policy, &ranks, &session, "").await,
            (Some(0), "hit", None)
        );
        // That request lowered nothing: the next sized one is still weighed
        // by the 8,000 tokens.
        assert_eq!(
            send(&policy, &ranks, &session, 8_000).await,
            (Some(0), "hit")
        );
    }

    #[tokio::test]
    async fn a_session_placed_again_starts_from_the_request_that_is_placed() {
        let policy = with_prefix(2, 1_000);
        let ranks = dp_ranks(3);
        let session = headers("session");
        assert_eq!(
            send(&policy, &ranks, &session, 8_000).await,
            (Some(0), "new")
        );
        // The session fails on rank 0 and is placed again with a short prompt:
        // rank 1 caches those 500 tokens, not the 8,000 that rank 0 held.
        policy.on_dispatch_failed(Some(&session), &ranks[0]);
        assert_eq!(
            send(&policy, &ranks, &session, 500).await,
            (Some(1), "rebind")
        );
        add_load(&ranks[1], 2);
        assert_eq!(
            send(&policy, &ranks, &session, 600).await,
            (Some(2), "rebalance")
        );
    }

    #[tokio::test]
    async fn without_prefix_tokens_every_session_has_the_same_gap() {
        let policy = with_gap(Some(2));
        let ranks = dp_ranks(2);
        let long = headers("long");
        assert_eq!(
            send(&policy, &ranks, &long, 100_000).await,
            (Some(0), "new")
        );
        add_load(&ranks[0], 2);
        assert_eq!(
            send(&policy, &ranks, &long, 100_000).await,
            (Some(1), "rebalance")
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
    async fn decode_pools_place_by_load_and_charge_no_prefill() {
        let policy = SessionAffinityPolicy::dp_sticky();
        let ranks = dp_workers();
        assert_eq!(place(&policy, &ranks, &headers("a"), "").await.0, Some(0));
        // Rank 0 is busier (2 in flight vs 0), so new sessions go to rank 1.
        ranks[0].increment_load();
        ranks[0].increment_load();
        assert_eq!(place(&policy, &ranks, &headers("b"), "").await.0, Some(1));
        assert_eq!(
            place(&policy, &ranks, &headers("c"), &"x".repeat(400)).await,
            (Some(1), "new", None),
            "busier rank 0 loses on in-flight load; no prefill is charged outside a prefill pool"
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

    /// A salt's digest is no part of the prompt a request is charged. A hit of a request
    /// its engine reads no cached block for is charged its whole prompt, not what the
    /// session's prompt grew by, and the session records the prompt all the same.
    #[tokio::test]
    async fn prefill_charge_follows_what_the_prefix_cache_is_to_a_request() {
        use PrefixCacheUse::{ByTokens, Salted, SaltedUnread, Unread};
        let (policy, ranks) = (prefill_policy(), prefill_ranks(1));
        let (prompt, longer) = ("x".repeat(400), "x".repeat(800));
        let salted = |prompt: &str| PrefixCacheUse::salt_digest("tenant-a") + prompt;
        for (session, text, prefix_cache, branch, charge) in [
            ("salted", salted(&prompt), Salted, "new", 100),
            ("salted", salted(&prompt), Salted, "hit", 0),
            ("salted", salted(&longer), SaltedUnread, "hit", 200),
            ("salted", salted(&longer), Salted, "hit", 0),
            ("plain", prompt.clone(), ByTokens, "new", 100),
            ("plain", longer.clone(), Unread, "hit", 200),
            ("plain", longer.clone(), ByTokens, "hit", 0),
        ] {
            let session = headers(session);
            let info = SelectWorkerInfo {
                headers: Some(&session),
                request_text: Some(&text),
                prefix_cache,
                ..Default::default()
            };
            let (_, decision) = policy.select_with_decision(&ranks, &info).await;
            let charged = (decision.branch, decision.prefill_tokens);
            assert_eq!(charged, (branch, Some(charge)), "{prefix_cache:?} {branch}");
        }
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
        // A prefill rebalance is not a decode-gap move: no moved tokens.
        assert!(rebalance_tokens(&handle.render()).is_empty());
    }

    #[tokio::test]
    async fn a_factor_that_is_not_a_number_moves_no_session() {
        // Startup rejects such a factor; a policy built with one keeps every
        // session, as `load > NaN` never holds.
        let policy = rebalancing(f64::NAN, 0);
        let ranks = prefill_ranks(2);
        let session = headers("s");
        assert_eq!(place(&policy, &ranks, &session, "").await.0, Some(0));
        let _busy = prefilling(&ranks[0], 100_000);
        assert_eq!(
            place(&policy, &ranks, &session, "").await,
            (Some(0), "hit", None)
        );
    }

    #[tokio::test]
    async fn rebalancing_measures_against_usable_workers_only() {
        let policy = rebalancing(2.0, 1000);
        let ranks = prefill_ranks(3);
        let session = headers("s");
        assert_eq!(route(&policy, &ranks, "prefill", "s").await, 0);
        // Rank 0: 1001 tokens and 3 requests = 2537. Rank 1: 2 requests = 1024,
        // so the bound is 2 * 1024 + 1000 = 3048 and the session stays.
        let _a = prefilling(&ranks[0], 1000);
        let _b = prefilling(&ranks[0], 0);
        let _c = prefilling(&ranks[0], 1);
        let _d = prefilling(&ranks[1], 0);
        let _e = prefilling(&ranks[1], 0);
        assert_eq!(prefill_load(ranks[0].as_ref(), 512), 2537);
        // Idle but unhealthy rank 2 does not count: counted, its 0 would make
        // the bound 1000 and move the session.
        ranks[2].set_healthy(false);
        assert_eq!(place(&policy, &ranks, &session, "").await.1, "hit");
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

        // A decode pool's dp_sticky without a migrate gap has no move rule, so
        // it never moves.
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
        // within the binding-count bound of their parent's rank.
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
        // A session without a parent is placed: fewest in-flight requests, then
        // fewest sessions; nothing is in flight here.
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
        // placed as new: fewest in-flight requests, then fewest sessions; nothing
        // is in flight here.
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
    async fn new_session_with_unknown_parent_falls_back_to_placement() {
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
        // Expired: placed again (fewest in-flight requests, then fewest sessions;
        // nothing is in flight here, and rank 1 holds fewer bindings), not to the parent.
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
        // Rebound: placed again (fewest in-flight requests, then fewest sessions;
        // nothing is in flight here, and c holds none), not to the parent's worker a.
        workers[1].set_healthy(false);
        assert_eq!(
            route_with(&policy, &workers, &child_headers("session", "parent")).await,
            (Some(2), "rebind")
        );
    }

    #[tokio::test]
    async fn unavailable_parent_worker_falls_back_to_placement() {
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
    async fn expired_parent_falls_back_to_placement() {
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
        // The expired parent's idle binding still counts until a sweep, so both
        // ranks hold one and the parent's rank is within the binding-count bound:
        // only the expiry check keeps the child from inheriting. It is placed as
        // new, on the first of the tied ranks.
        expire(&policy, "parent");
        assert_eq!(
            route_with(&policy, &ranks, &child_headers("child", "parent")).await,
            (Some(0), "new")
        );
    }

    #[tokio::test]
    async fn parent_with_a_failed_request_falls_back_to_placement() {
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

    /// The keyed request path, per request, for sessions that keep their
    /// worker: `cargo test --release --lib policies::dp_sticky::tests::bench --
    /// --ignored --nocapture --test-threads=1`. `DP_STICKY_BENCH_REQUESTS`
    /// (400k) requests over 2,000 established sessions on 8, 16 and 64 ranks.
    #[test]
    #[ignore]
    fn bench_established_sessions() {
        fn size(name: &str, default: usize) -> usize {
            std::env::var(name)
                .ok()
                .and_then(|value| value.parse().ok())
                .unwrap_or(default)
        }
        let requests = size("DP_STICKY_BENCH_REQUESTS", 400_000);
        let sessions: Vec<http::HeaderMap> = (0..2_000)
            .map(|id| headers(&format!("session-{id}")))
            .collect();
        let tokens = vec![7u32; 1_000];
        type Case = (&'static str, fn() -> SessionAffinityPolicy, usize, usize);
        let rebalancing = || {
            SessionAffinityPolicy::dp_sticky_prefill(DpStickyConfig {
                rebalance_factor: Some(1.5),
                ..DpStickyConfig::default()
            })
        };
        // (case, policy, in-flight requests a rank, prefill tokens a rank)
        let cases: [Case; 6] = [
            ("decode, no gap", || with_gap(None), 20, 0),
            ("decode, gap 4, idle ranks", || with_gap(Some(4)), 0, 0),
            (
                "decode, gap 4, 20 in flight a rank",
                || with_gap(Some(4)),
                20,
                0,
            ),
            (
                "decode, gap 4, prefix tokens 16384",
                || with_prefix(4, 16_384),
                20,
                0,
            ),
            (
                "prefill, no factor",
                || SessionAffinityPolicy::dp_sticky_prefill(DpStickyConfig::default()),
                4,
                50_000,
            ),
            ("prefill, factor 1.5", rebalancing, 4, 50_000),
        ];
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        for ranks in [8usize, 16, 64] {
            for (case, policy, in_flight, prefill_tokens) in &cases {
                let policy = policy();
                let workers: Vec<Arc<dyn Worker>> = (0..ranks)
                    .map(|rank| {
                        Arc::new(
                            DPAwareWorkerBuilder::new("http://worker:8000", rank, ranks).build(),
                        ) as Arc<dyn Worker>
                    })
                    .collect();
                for worker in &workers {
                    (0..*in_flight).for_each(|_| worker.increment_load());
                    worker.charge_prefill_tokens(*prefill_tokens);
                }
                // The first round places the sessions; the others are hits.
                let mut samples: Vec<f64> = (0..6)
                    .map(|_| {
                        let started = Instant::now();
                        runtime.block_on(async {
                            for request in 0..requests {
                                let info = SelectWorkerInfo {
                                    headers: Some(&sessions[request % sessions.len()]),
                                    tokens: Some(&tokens),
                                    ..Default::default()
                                };
                                let picked = policy.select_with_decision(&workers, &info).await;
                                std::hint::black_box(picked);
                            }
                        });
                        started.elapsed().as_nanos() as f64 / requests as f64
                    })
                    .skip(1)
                    .collect();
                samples.sort_by(|a, b| a.total_cmp(b));
                println!(
                    "BENCH dp_sticky ranks={ranks:<2} {case:<36} {:>7.1} ns/request (median of 5; min {:.1})",
                    samples[samples.len() / 2],
                    samples[0]
                );
            }
        }
    }
}
