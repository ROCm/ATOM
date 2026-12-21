//! Session table around a load-balancing policy.
//!
//! The inner policy places a session's first request, reading the live session
//! counts the table passes in when it needs them. Later requests stay on that worker until the idle TTL expires,
//! the worker is unusable or not a candidate (another DP rank under idx2idx), or
//! a request of the session fails on its bound worker. Under ATOM PD idx2idx
//! rank mapping, a failed prefill also releases the decode binding, although
//! the decode was never sent.
//!
//! With [`SessionProfile::inherit_parent`], the inner policy does not place
//! every first request: a new session whose `X-Dynamo-Parent-Session-ID` names
//! a session bound to a usable candidate goes to that worker instead
//! (`inherit`), so an agent's subagents reuse its prefix cache, unless that
//! worker holds more live sessions than the fewest any usable candidate holds
//! plus a slack of `max(1, 10% of the mean)`; then the inner policy places it
//! as `new`.
//!
//! With a [`SessionProfile::prefill`] rebalance factor, an established session
//! that was not inherited is also placed again (`rebalance`) when its worker's
//! prefill load exceeds the least load among the workers it may move to times
//! the factor, plus the slack.
//!
//! A session stays on its worker while the inner policy's `has_room_to_stay` admits
//! the request; else it moves to one whose `has_room` does (`full`), or stays when none
//! does (`overflow`).

use std::{
    collections::HashMap,
    sync::Arc,
    time::{Duration, Instant},
};

use async_trait::async_trait;
use dashmap::DashMap;

use super::{
    decode_cache::{cost_pick, ctx_changed, ctx_terms, CacheLease, DecodeCacheModel, RankCost},
    dp_sticky::{prefill_load, prompt_tokens},
    get_healthy_worker_indices, LateDecodeBinder, LoadBalancingPolicy, RouteDecision,
    SelectWorkerInfo,
};
use crate::{
    config::DpSessionCacheConfig,
    core::Worker,
    observability::metrics::{
        metrics_labels::{
            AFFINITY_COLD, AFFINITY_EXPIRED, AFFINITY_FULL, AFFINITY_HIT, AFFINITY_INHERIT,
            AFFINITY_MOVED, AFFINITY_NEW, AFFINITY_OVERFLOW, AFFINITY_REBALANCE, AFFINITY_REBIND,
            LATE_BIND_KEPT, LATE_BIND_MOVED, WORKER_CHANGE_RANK_MAPPING,
        },
        MeshMetrics,
    },
    routers::comm::header_utils::extract_parent_session_id,
};

/// The branch of a request without a session key.
const NO_SESSION: &str = "no_session";

const SESSION_REASSIGNMENT_IDLE_TIMEOUT: Duration = Duration::from_secs(120 * 60);

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct WorkerIdentity {
    url: String,
    dp_rank: Option<usize>,
}

impl WorkerIdentity {
    fn from_worker(worker: &Arc<dyn Worker>) -> Self {
        Self {
            url: worker.url().to_string(),
            dp_rank: worker.dp_rank(),
        }
    }
}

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
    /// Prompt tokens of the session's last request, when a prefill profile
    /// sizes prompts.
    prompt_tokens: Option<usize>,
}

/// What the table holds for a session when a request arrives.
enum Lookup {
    /// The bound worker, at this index, serves the request.
    Hit(usize),
    /// The session is placed again: `new`, `rebind` or `expired`, away from
    /// the workers in `avoid` while another one is healthy.
    Miss {
        result: &'static str,
        avoid: Vec<WorkerIdentity>,
    },
}

/// Session bindings and their transitions: a hit, a failure, a placement.
pub(crate) struct SessionTable {
    ttl: Duration,
    assignments: DashMap<String, StickyAssignment>,
}

impl SessionTable {
    fn new(ttl: Duration) -> Self {
        Self {
            ttl,
            assignments: DashMap::new(),
        }
    }

    fn is_expired(&self, assignment: &StickyAssignment, now: Instant) -> bool {
        now.saturating_duration_since(assignment.last_access) > self.ttl
    }

    /// A hit when the session is not idle for too long, no request failed
    /// since it was placed, and its worker is usable; a hit forgets the
    /// workers the session failed on. Otherwise the session result and the
    /// workers to avoid when placing it again.
    fn lookup(&self, key: &str, workers: &[Arc<dyn Worker>], now: Instant) -> Lookup {
        let Some(mut assignment) = self.assignments.get_mut(key) else {
            return Lookup::Miss {
                result: AFFINITY_NEW,
                avoid: Vec::new(),
            };
        };
        if self.is_expired(&assignment, now) {
            return Lookup::Miss {
                result: AFFINITY_EXPIRED,
                avoid: assignment.avoid.clone(),
            };
        }
        let index = (!assignment.failed)
            .then(|| available_index(workers, &assignment.worker))
            .flatten();
        let Some(index) = index else {
            return Lookup::Miss {
                result: AFFINITY_REBIND,
                avoid: assignment.avoid.clone(),
            };
        };
        assignment.last_access = now;
        assignment.avoid.clear();
        Lookup::Hit(index)
    }

    /// The usable worker index `key` is bound to, without touching the
    /// binding: not idle for too long, no request failed since it was placed,
    /// and its worker is among `workers` and usable.
    fn bound_index(&self, key: &str, workers: &[Arc<dyn Worker>], now: Instant) -> Option<usize> {
        let assignment = self.assignments.get(key)?;
        if self.is_expired(&assignment, now) || assignment.failed {
            return None;
        }
        available_index(workers, &assignment.worker)
    }

    /// Bind `key` to `worker` as `result`. A rebound session keeps where its
    /// last request was sent, so the next dispatch can tell whether the worker
    /// changed.
    fn bind(
        &self,
        key: &str,
        worker: WorkerIdentity,
        now: Instant,
        result: &'static str,
        inherited: bool,
        prompt_tokens: Option<usize>,
    ) {
        let reassigned = (result != AFFINITY_NEW).then_some(result);
        if let Some(mut entry) = self.assignments.get_mut(key) {
            entry.worker = worker;
            entry.last_access = now;
            entry.reassigned = reassigned;
            entry.failed = false;
            entry.inherited = inherited;
            entry.prompt_tokens = prompt_tokens;
            return;
        }
        self.assignments.insert(
            key.to_string(),
            StickyAssignment {
                worker,
                last_access: now,
                dispatched: None,
                reassigned,
                failed: false,
                avoid: Vec::new(),
                inherited,
                prompt_tokens,
            },
        );
    }

    /// Release `key`'s binding after a request failed on `worker`, if it is the
    /// bound worker. A late failure on a worker the session has left keeps the
    /// new binding.
    fn mark_failed(&self, key: &str, worker: &WorkerIdentity) {
        if let Some(mut entry) = self.assignments.get_mut(key) {
            if entry.worker == *worker {
                entry.failed = true;
                if !entry.avoid.contains(worker) {
                    entry.avoid.push(worker.clone());
                }
            }
        }
    }

    /// Record where a request of `key` was sent. Returns
    /// why the session moved when this worker differs from the one its previous
    /// request was sent to.
    fn record_dispatch(&self, key: &str, worker: WorkerIdentity) -> Option<&'static str> {
        let mut entry = self.assignments.get_mut(key)?;
        // Without a reassignment, rank mapping moved the pinned session, or another
        // in-flight request of the session took the reassignment.
        let reason = entry
            .reassigned
            .take()
            .unwrap_or(WORKER_CHANGE_RANK_MAPPING);
        let moved = entry
            .dispatched
            .as_ref()
            .is_some_and(|previous| *previous != worker);
        entry.dispatched = Some(worker);
        moved.then_some(reason)
    }

    /// Live sessions bound to each of `workers`, in their order.
    fn counts_for(&self, workers: &[Arc<dyn Worker>], now: Instant) -> Vec<usize> {
        let mut live: HashMap<WorkerIdentity, usize> = HashMap::new();
        for entry in self.assignments.iter() {
            if !self.is_expired(&entry, now) {
                *live.entry(entry.worker.clone()).or_insert(0) += 1;
            }
        }
        workers
            .iter()
            .map(|worker| {
                live.get(&WorkerIdentity::from_worker(worker))
                    .copied()
                    .unwrap_or(0)
            })
            .collect()
    }

    /// Prompt tokens to charge a hit of `key` whose prompt is `prompt`: what the
    /// prompt grew by since the session's last request (0 when it is the same
    /// length), or the whole prompt when it shrank (the prefix cache may not
    /// hold it), or when the session has no recorded prompt. Records `prompt`.
    fn hit_charge(&self, key: &str, prompt: Option<usize>) -> Option<usize> {
        let prompt = prompt?;
        let mut entry = self.assignments.get_mut(key)?;
        let charge = match entry.prompt_tokens {
            Some(previous) if prompt >= previous => prompt - previous,
            _ => prompt,
        };
        entry.prompt_tokens = Some(prompt);
        Some(charge)
    }

    /// The workers `key` failed on since its last hit, before a hit clears them.
    fn avoided(&self, key: &str) -> Vec<WorkerIdentity> {
        self.assignments
            .get(key)
            .map(|entry| entry.avoid.clone())
            .unwrap_or_default()
    }

    fn is_inherited(&self, key: &str) -> bool {
        self.assignments
            .get(key)
            .is_some_and(|entry| entry.inherited)
    }

    #[cfg(test)]
    fn set_last_access(&self, key: &str, when: Instant) {
        if let Some(mut entry) = self.assignments.get_mut(key) {
            entry.last_access = when;
        }
    }
}

/// What a composition of the session layer and an inner policy is: the name
/// it reports, whether a placement reports the session result (`new`,
/// `rebind`, `expired`) instead of the inner policy's branch, and whether a
/// new session may inherit its parent session's worker (`inherit`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct SessionProfile {
    pub name: &'static str,
    pub result_as_branch: bool,
    /// A new session whose `X-Dynamo-Parent-Session-ID` names a session bound
    /// to a usable candidate goes to that worker, reported as `inherit`, while
    /// the worker is within the live-session bound (see the module docs).
    pub inherit_parent: bool,
    /// A PD prefill pool's charging and rebalancing; `None` elsewhere.
    pub prefill: Option<PrefillProfile>,
    /// The header value that names a request's session.
    pub key: fn(Option<&http::HeaderMap>) -> Option<&str>,
}

/// How the table charges and moves sessions in a PD prefill pool: a placement
/// charges the request's prompt, a hit only its growth since the session's
/// last request, and with a rebalance factor a session that was not inherited
/// moves when its worker's prefill load exceeds `least * factor + slack`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PrefillProfile {
    pub request_token_equivalent: u64,
    pub rebalance_factor: Option<f64>,
    pub rebalance_slack: u64,
}

pub struct SessionAffinityPolicy {
    profile: SessionProfile,
    table: SessionTable,
    /// Places a session without a usable binding, and every request without a
    /// session key.
    inner: Arc<dyn LoadBalancingPolicy>,
    /// Serializes count -> choose -> insert for a session without a usable
    /// binding, so a burst of new sessions does not land on one worker and the
    /// inner policy's pick is the one that is bound.
    pub(super) assign_lock: tokio::sync::Mutex<()>,
    /// `dp_session`'s decode cache model: with it, every request is placed by the cost.
    cache: Option<Arc<DecodeCacheModel>>,
    /// The decode leg fixes the rank (`LateDecodeBinder`); plan time only proposes one.
    late_bind: bool,
    /// Cost ties go to the lowest index instead of at random (replay parity tests).
    lowest_ties: bool,
}

impl std::fmt::Debug for SessionAffinityPolicy {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SessionAffinityPolicy")
            .field("profile", &self.profile)
            .field("ttl", &self.table.ttl)
            .field("inner", &self.inner.name())
            .finish_non_exhaustive()
    }
}

impl SessionAffinityPolicy {
    pub(crate) fn new(inner: Arc<dyn LoadBalancingPolicy>, profile: SessionProfile) -> Self {
        Self {
            profile,
            table: SessionTable::new(SESSION_REASSIGNMENT_IDLE_TIMEOUT),
            inner,
            assign_lock: tokio::sync::Mutex::new(()),
            cache: None,
            late_bind: false,
            lowest_ties: false,
        }
    }

    /// Places by `cache`'s cost, binding the rank at plan time or, with `late_bind`, at
    /// the decode leg.
    pub(crate) fn with_decode_cache(
        mut self,
        cache: Arc<DecodeCacheModel>,
        late_bind: bool,
    ) -> Self {
        self.cache = Some(cache);
        self.late_bind = late_bind;
        self
    }

    #[cfg(test)]
    pub(crate) fn decode_cache(&self) -> Option<&Arc<DecodeCacheModel>> {
        self.cache.as_ref()
    }

    #[cfg(test)]
    pub(crate) fn with_lowest_ties(mut self) -> Self {
        self.lowest_ties = true;
        self
    }

    #[cfg(test)]
    pub(crate) fn set_last_access(&self, key: &str, when: Instant) {
        self.table.set_last_access(key, when);
    }

    /// The table key for a request.
    fn binding_key<'a>(&self, headers: Option<&'a http::HeaderMap>) -> Option<&'a str> {
        (self.profile.key)(headers)
    }

    /// The worker of a new session's parent session, when the parent is bound
    /// to a usable candidate with room that is within the live-session bound: at most
    /// the fewest live sessions any usable candidate holds, plus
    /// `max(1, 10% of their mean)`. A self-referencing parent finds none: a new
    /// session is not bound yet while the caller holds `assign_lock`.
    fn parent_index(
        &self,
        info: &SelectWorkerInfo<'_>,
        workers: &[Arc<dyn Worker>],
        now: Instant,
    ) -> Option<usize> {
        let parent = extract_parent_session_id(info.headers)?;
        let index = self.table.bound_index(parent, workers, now)?;
        if !self.inner.has_room(workers[index].as_ref(), info) {
            return None;
        }
        let counts = self.table.counts_for(workers, now);
        let usable: Vec<usize> = (0..workers.len())
            .filter(|&candidate| workers[candidate].is_available())
            .map(|candidate| counts[candidate])
            .collect();
        let fewest = usable.iter().copied().min()?;
        let mean = usable.iter().sum::<usize>() as f64 / usable.len() as f64;
        let slack = (0.1 * mean).max(1.0);
        (counts[index] as f64 <= fewest as f64 + slack).then_some(index)
    }

    /// A hit on `workers[index]`, charged the prompt's growth in a prefill pool.
    fn hit(
        &self,
        key: &str,
        index: usize,
        prompt: Option<usize>,
    ) -> (Option<usize>, RouteDecision) {
        let mut decision = RouteDecision::branch(AFFINITY_HIT);
        if self.profile.prefill.is_some() {
            decision.prefill_tokens = self.table.hit_charge(key, prompt);
        }
        (Some(index), decision)
    }

    /// Whether an established session bound to `workers[index]` moves: only
    /// with a prefill rebalance factor, only a session that was not inherited,
    /// and only when its worker's prefill load exceeds the least load among the
    /// workers a move may pick (usable, and outside `avoid` unless every usable
    /// worker is in it) times the factor, plus the slack.
    fn should_rebalance(
        &self,
        key: &str,
        workers: &[Arc<dyn Worker>],
        index: usize,
        avoid: &[WorkerIdentity],
    ) -> bool {
        let Some(prefill) = self.profile.prefill else {
            return false;
        };
        let Some(factor) = prefill.rebalance_factor else {
            return false;
        };
        if self.table.is_inherited(key) {
            return false;
        }
        let load = |worker: &Arc<dyn Worker>| {
            prefill_load(worker.as_ref(), prefill.request_token_equivalent)
        };
        let candidates: Vec<usize> =
            excluding(workers, avoid).unwrap_or_else(|| (0..workers.len()).collect());
        let Some(least) = candidates
            .into_iter()
            .map(|candidate| &workers[candidate])
            .filter(|worker| worker.is_available())
            .map(load)
            .min()
        else {
            return false;
        };
        load(&workers[index]) as f64 > least as f64 * factor + prefill.rebalance_slack as f64
    }

    #[allow(clippy::too_many_arguments)]
    /// Places `key` with the inner policy, away from the workers in `avoid`
    /// while another one is healthy. Caller holds `assign_lock`.
    async fn place(
        &self,
        key: &str,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo<'_>,
        now: Instant,
        result: &'static str,
        avoid: &[WorkerIdentity],
        prompt: Option<usize>,
        bound: Option<usize>,
    ) -> (Option<usize>, RouteDecision) {
        let keep = excluding(workers, avoid);
        let others: Option<Vec<_>> = keep
            .as_ref()
            .map(|keep| keep.iter().map(|&index| workers[index].clone()).collect());
        let candidates = others.as_deref().unwrap_or(workers);
        let counts = self.table.counts_for(candidates, now);
        let placing = SelectWorkerInfo {
            session_counts: Some(&counts),
            ..info.clone()
        };
        let (selected, decision) = self.inner.select_with_decision(candidates, &placing).await;
        let selected = selected.map(|index| keep.as_ref().map_or(index, |keep| keep[index]));
        let Some(selected) = selected else {
            return (None, decision);
        };
        // A rebalance whose pick is the bound worker is no move: the session
        // stays, charged as a hit.
        if bound == Some(selected) {
            return self.hit(key, selected, prompt);
        }
        self.table.bind(
            key,
            WorkerIdentity::from_worker(&workers[selected]),
            now,
            result,
            false,
            prompt,
        );
        // A placement no candidate had room for keeps the inner policy's `overflow`.
        let decision = if self.profile.result_as_branch && decision.branch != AFFINITY_OVERFLOW {
            RouteDecision {
                prefill_tokens: decision.prefill_tokens,
                ..RouteDecision::branch(result)
            }
        } else {
            decision
        };
        (Some(selected), decision)
    }

    /// `key`'s worker `bound` has no room to stay: move the session to a usable worker
    /// with room (`full`), or keep it when none has (`overflow`). Caller holds `assign_lock`.
    async fn relieve(
        &self,
        key: &str,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo<'_>,
        now: Instant,
        bound: usize,
        prompt: Option<usize>,
    ) -> (Option<usize>, RouteDecision) {
        let room = |index: usize| {
            index != bound
                && workers[index].is_available()
                && self.inner.has_room(workers[index].as_ref(), info)
        };
        if !(0..workers.len()).any(room) {
            return (Some(bound), RouteDecision::branch(AFFINITY_OVERFLOW));
        }
        let full = [WorkerIdentity::from_worker(&workers[bound])];
        self.place(key, workers, info, now, AFFINITY_FULL, &full, prompt, None)
            .await
    }
}

impl SessionAffinityPolicy {
    /// The candidates' costs: `rows` and `kv` count every request placed, or at the decode
    /// leg (`late`) only those sent; a warm rank admits up to the stay bar, a cold one a seat.
    /// The context term, when on, reads every worker's `kv` the same way.
    #[allow(clippy::too_many_arguments)]
    fn rank_costs(
        &self,
        workers: &[Arc<dyn Worker>],
        candidates: &[usize],
        held: &[usize],
        info: &SelectWorkerInfo<'_>,
        late: bool,
        cfg: &DpSessionCacheConfig,
        prompt_len: usize,
    ) -> Vec<RankCost> {
        let ctx = (cfg.ctx_weight > 0.0).then(|| {
            let kv: Vec<usize> = (workers.iter())
                .map(|worker| rank_counts(worker.as_ref(), late).1)
                .collect();
            ctx_terms(workers, &kv, prompt_len, cfg)
        });
        candidates
            .iter()
            .map(|&index| {
                let worker = workers[index].as_ref();
                let (rows, kv) = rank_counts(worker, late);
                let admits = if held[index] >= cfg.warm_tokens {
                    self.inner.has_room_to_stay(worker, info)
                } else {
                    self.inner.has_room(worker, info)
                };
                RankCost {
                    index,
                    held: held[index],
                    rows,
                    kv,
                    admits,
                    ctx: ctx.as_ref().map_or(0.0, |ctx| ctx[index]),
                }
            })
            .collect()
    }

    /// The cost placement of the prompt `units` over `workers`, the session's failed
    /// workers left out while another is healthy; None without a trusted model for each.
    #[allow(clippy::too_many_arguments)]
    fn pick_by_content(
        &self,
        cache: &DecodeCacheModel,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo<'_>,
        units: &[u64],
        prompt_len: usize,
        avoid: &[WorkerIdentity],
        late: bool,
    ) -> Option<(usize, bool, Vec<usize>)> {
        let healthy = get_healthy_worker_indices(workers);
        let held = cache.held(workers, &healthy, units, prompt_len)?;
        let candidates: Vec<usize> = match excluding(workers, avoid) {
            Some(keep) => keep
                .into_iter()
                .filter(|&index| workers[index].is_available())
                .collect(),
            None => healthy,
        };
        let cfg = cache.config();
        let costs = self.rank_costs(workers, &candidates, &held, info, late, cfg, prompt_len);
        let (pick, overflow) = cost_pick(&costs, cfg.row_tokens, self.lowest_ties)?;
        // Counted where the pick binds, as the prediction is.
        if cfg.ctx_weight > 0.0
            && (late || !self.late_bind)
            && ctx_changed(&costs, cfg.row_tokens, pick)
        {
            MeshMetrics::record_decode_ctx_term_changed();
        }
        Some((pick, overflow, held))
    }

    /// Plan time under the cache model: None falls back to the placement without it (no
    /// prompt, or no trusted model). With `late_bind` the pick only proposes the rank.
    async fn place_by_content(
        &self,
        cache: &DecodeCacheModel,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo<'_>,
    ) -> Option<(Option<usize>, RouteDecision)> {
        let tokens = info.tokens.filter(|tokens| !tokens.is_empty())?;
        let units = cache.units(tokens);
        let key = self.binding_key(info.headers);
        let _assign_guard = self.assign_lock.lock().await;
        let now = Instant::now();
        let (bound, result, avoid) = match key.map(|key| self.table.lookup(key, workers, now)) {
            None => (None, NO_SESSION, Vec::new()),
            Some(Lookup::Hit(index)) => (Some(index), AFFINITY_HIT, Vec::new()),
            Some(Lookup::Miss { result, avoid }) => (None, result, avoid),
        };
        let (pick, overflow, held) =
            self.pick_by_content(cache, workers, info, &units, tokens.len(), &avoid, false)?;
        let warm = cache.config().warm_tokens;
        let branch = match bound {
            _ if overflow => AFFINITY_OVERFLOW,
            None => result,
            Some(bound) if bound == pick => AFFINITY_HIT,
            Some(bound) if held[bound] < warm => AFFINITY_COLD,
            Some(_) => AFFINITY_MOVED,
        };
        if !self.late_bind {
            if let Some(key) = key.filter(|_| bound != Some(pick)) {
                let moved = if bound.is_some() {
                    AFFINITY_MOVED
                } else {
                    result
                };
                let worker = WorkerIdentity::from_worker(&workers[pick]);
                self.table.bind(key, worker, now, moved, false, None);
            }
            MeshMetrics::record_decode_cache_prediction(held[pick], tokens.len());
        }
        Some((Some(pick), RouteDecision::branch(branch)))
    }
}

#[async_trait]
impl LateDecodeBinder for SessionAffinityPolicy {
    /// The cost placement again with what the ranks' engines were sent; without a trusted
    /// model the planned rank, if still offered. Binds the session there and claims the
    /// lease.
    async fn rebind(
        &self,
        ranks: &[Arc<dyn Worker>],
        planned: &Arc<dyn Worker>,
        tokens: &[u32],
        headers: Option<&http::HeaderMap>,
        lease: Option<&mut CacheLease>,
    ) -> Option<usize> {
        let cache = self.cache.as_ref()?;
        let lease = lease?;
        let key = self.binding_key(headers);
        let info = SelectWorkerInfo {
            tokens: Some(tokens),
            headers,
            ..Default::default()
        };
        let _assign_guard = self.assign_lock.lock().await;
        // The planned rank, if it is still offered and can take the request; read under
        // the lock, as a rank can leave while this waits for it.
        let planned = ranks
            .iter()
            .position(|rank| rank.url() == planned.url() && rank.is_available());
        let now = Instant::now();
        let avoid = key.map(|key| self.table.avoided(key)).unwrap_or_default();
        let (units, prompt_len) = (lease.units(), tokens.len());
        let placed = self.pick_by_content(cache, ranks, &info, units, prompt_len, &avoid, true);
        // Without a model to pick by: the planned rank, else (gone since plan time) the
        // least-loaded rank offered that can take the request; none when no rank can.
        let pick = match &placed {
            Some((pick, _, _)) => *pick,
            None => planned.or_else(|| {
                (0..ranks.len())
                    .filter(|&index| ranks[index].is_available())
                    .min_by_key(|&index| ranks[index].load())
            })?,
        };
        // The pick commits only while its rank can still take the request.
        if !ranks[pick].is_available() {
            return None;
        }
        if let Some((pick, _, held)) = &placed {
            MeshMetrics::record_decode_cache_prediction(held[*pick], prompt_len);
        }
        if let Some(key) = key {
            let bound = self.table.bound_index(key, ranks, now);
            if bound != Some(pick) {
                let result = if bound.is_some() {
                    AFFINITY_MOVED
                } else {
                    AFFINITY_NEW
                };
                let worker = WorkerIdentity::from_worker(&ranks[pick]);
                self.table.bind(key, worker, now, result, false, None);
            }
        }
        lease.claim_on(ranks[pick].as_ref());
        let outcome = if Some(pick) == planned {
            LATE_BIND_KEPT
        } else {
            LATE_BIND_MOVED
        };
        MeshMetrics::record_decode_late_bind(outcome);
        Some(pick)
    }
}

/// `worker`'s requests and their prompt tokens, as the cost counts them: every request placed
/// and not ended, or at the decode leg (`late`) only those its engine was sent.
pub(super) fn rank_counts(worker: &dyn Worker, late: bool) -> (usize, usize) {
    let (unsent, unsent_kv) = if late { worker.unsent() } else { (0, 0) };
    let rows = worker.load().saturating_sub(unsent);
    (rows, worker.kv_tokens().saturating_sub(unsent_kv))
}

/// The indexes of `workers` not in `avoid`, if one of them is available.
fn excluding(workers: &[Arc<dyn Worker>], avoid: &[WorkerIdentity]) -> Option<Vec<usize>> {
    if avoid.is_empty() {
        return None;
    }
    let keep: Vec<usize> = (0..workers.len())
        .filter(|&index| !avoid.contains(&WorkerIdentity::from_worker(&workers[index])))
        .collect();
    keep.iter()
        .any(|&index| workers[index].is_available())
        .then_some(keep)
}

fn available_index(workers: &[Arc<dyn Worker>], identity: &WorkerIdentity) -> Option<usize> {
    workers.iter().position(|worker| {
        worker.url() == identity.url
            && worker.dp_rank() == identity.dp_rank
            && worker.is_available()
    })
}

#[async_trait]
impl LoadBalancingPolicy for SessionAffinityPolicy {
    /// A hit reports `hit`. An inherited new session reports `inherit`. Any
    /// other placement reports the inner policy's decision, or the session
    /// result (`new`, `rebind`, `expired`, `rebalance`) when the profile asks
    /// for it, as `dp_sticky`'s does. A rebalance whose pick is the bound
    /// worker reports `hit`. A request without a session key is the inner
    /// policy's alone.
    async fn select_with_decision(
        &self,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo<'_>,
    ) -> (Option<usize>, RouteDecision) {
        if let Some(cache) = &self.cache {
            if let Some(placed) = self.place_by_content(cache, workers, info).await {
                return placed;
            }
        }
        let Some(key) = self.binding_key(info.headers) else {
            return self.inner.select_with_decision(workers, info).await;
        };
        let now = Instant::now();
        let prompt = self.profile.prefill.and_then(|_| prompt_tokens(info));
        // Read before a hit forgets them: a rebalance measures against, and moves
        // away from, the workers the session failed on since its last hit.
        let rebalances = self
            .profile
            .prefill
            .is_some_and(|prefill| prefill.rebalance_factor.is_some());
        let avoided = if rebalances {
            self.table.avoided(key)
        } else {
            Vec::new()
        };
        let room = |index: usize| self.inner.has_room_to_stay(workers[index].as_ref(), info);
        if let Lookup::Hit(index) = self.table.lookup(key, workers, now) {
            if room(index) && !self.should_rebalance(key, workers, index, &avoided) {
                return self.hit(key, index, prompt);
            }
        }

        let _assign_guard = self.assign_lock.lock().await;
        match self.table.lookup(key, workers, now) {
            Lookup::Hit(index) if self.should_rebalance(key, workers, index, &avoided) => {
                self.place(
                    key,
                    workers,
                    info,
                    now,
                    AFFINITY_REBALANCE,
                    &avoided,
                    prompt,
                    Some(index),
                )
                .await
            }
            Lookup::Hit(index) if room(index) => self.hit(key, index, prompt),
            Lookup::Hit(index) => self.relieve(key, workers, info, now, index, prompt).await,
            Lookup::Miss { result, avoid } => {
                if result == AFFINITY_NEW && self.profile.inherit_parent {
                    if let Some(index) = self.parent_index(info, workers, now) {
                        self.table.bind(
                            key,
                            WorkerIdentity::from_worker(&workers[index]),
                            now,
                            AFFINITY_NEW,
                            true,
                            prompt,
                        );
                        let mut decision = RouteDecision::branch(AFFINITY_INHERIT);
                        decision.prefill_tokens = prompt;
                        return (Some(index), decision);
                    }
                }
                self.place(key, workers, info, now, result, &avoid, prompt, None)
                    .await
            }
        }
    }

    fn on_request_complete(&self, worker_url: &str, success: bool) {
        self.inner.on_request_complete(worker_url, success);
    }

    fn has_room(&self, worker: &dyn Worker, info: &SelectWorkerInfo<'_>) -> bool {
        self.inner.has_room(worker, info)
    }

    fn has_room_to_stay(&self, worker: &dyn Worker, info: &SelectWorkerInfo<'_>) -> bool {
        self.inner.has_room_to_stay(worker, info)
    }

    fn on_dispatch(
        &self,
        pool: &'static str,
        headers: Option<&http::HeaderMap>,
        worker: &Arc<dyn Worker>,
    ) {
        self.inner.on_dispatch(pool, headers, worker);
        let Some(key) = self.binding_key(headers) else {
            return;
        };
        MeshMetrics::record_session_dispatch(pool);
        if let Some(reason) = self
            .table
            .record_dispatch(key, WorkerIdentity::from_worker(worker))
        {
            MeshMetrics::record_session_worker_change(pool, reason);
        }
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
        self.inner.on_dispatch_failed(headers, worker);
        if let Some(key) = self.binding_key(headers) {
            self.table
                .mark_failed(key, &WorkerIdentity::from_worker(worker));
        }
    }

    fn name(&self) -> &'static str {
        self.profile.name
    }

    fn needs_request_text(&self) -> bool {
        self.inner.needs_request_text()
    }

    fn needs_tokens(&self) -> bool {
        self.inner.needs_tokens()
    }

    fn wants_tokens(&self) -> bool {
        self.inner.wants_tokens()
    }

    fn update_loads(&self, loads: &HashMap<String, isize>) {
        self.inner.update_loads(loads);
    }

    fn reset(&self) {
        self.inner.reset();
        if let Some(cache) = &self.cache {
            cache.clear();
        }
    }

    fn decode_lease(&self, tokens: &[u32], worker: &Arc<dyn Worker>) -> Option<CacheLease> {
        let mut lease = self.cache.as_ref()?.lease(tokens, worker)?;
        if !self.late_bind {
            lease.claim_on(worker.as_ref());
        }
        Some(lease)
    }

    fn late_binder(&self) -> Option<&dyn LateDecodeBinder> {
        (self.cache.is_some() && self.late_bind).then_some(self as &dyn LateDecodeBinder)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        core::BasicWorkerBuilder, routers::comm::header_utils::extract_sticky_routing_key,
    };

    /// Records each trait call the session layer forwards to it.
    #[derive(Debug, Default)]
    struct Recording {
        calls: parking_lot::Mutex<Vec<&'static str>>,
    }

    impl Recording {
        fn record(&self, call: &'static str) {
            self.calls.lock().push(call);
        }
    }

    #[async_trait]
    impl LoadBalancingPolicy for Recording {
        async fn select_with_decision(
            &self,
            workers: &[Arc<dyn Worker>],
            _info: &SelectWorkerInfo<'_>,
        ) -> (Option<usize>, RouteDecision) {
            self.record("select_with_decision");
            (
                (!workers.is_empty()).then_some(0),
                RouteDecision::branch("inner"),
            )
        }

        fn on_request_complete(&self, _worker_url: &str, _success: bool) {
            self.record("on_request_complete");
        }

        fn has_room(&self, _worker: &dyn Worker, _info: &SelectWorkerInfo<'_>) -> bool {
            self.record("has_room");
            true
        }

        fn has_room_to_stay(&self, _worker: &dyn Worker, _info: &SelectWorkerInfo<'_>) -> bool {
            self.record("has_room_to_stay");
            true
        }

        fn on_dispatch(
            &self,
            _pool: &'static str,
            _headers: Option<&http::HeaderMap>,
            _worker: &Arc<dyn Worker>,
        ) {
            self.record("on_dispatch");
        }

        fn on_dispatch_failed(
            &self,
            _headers: Option<&http::HeaderMap>,
            _worker: &Arc<dyn Worker>,
        ) {
            self.record("on_dispatch_failed");
        }

        fn name(&self) -> &'static str {
            "recording"
        }

        fn needs_request_text(&self) -> bool {
            self.record("needs_request_text");
            false
        }

        fn needs_tokens(&self) -> bool {
            self.record("needs_tokens");
            false
        }

        fn wants_tokens(&self) -> bool {
            self.record("wants_tokens");
            false
        }

        fn update_loads(&self, _loads: &HashMap<String, isize>) {
            self.record("update_loads");
        }

        fn reset(&self) {
            self.record("reset");
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    /// Parent inheritance is opt-in per profile: without it, a new session's
    /// parent header is ignored and the inner policy places it.
    #[tokio::test]
    async fn parent_inheritance_follows_the_profile() {
        let workers: Vec<Arc<dyn Worker>> = ["http://a:8000", "http://b:8000"]
            .into_iter()
            .map(|url| Arc::new(BasicWorkerBuilder::new(url).build()) as Arc<dyn Worker>)
            .collect();
        let request = |session: &str, parent: Option<&str>| {
            let mut headers = http::HeaderMap::new();
            headers.insert("x-session-id", session.parse().unwrap());
            if let Some(parent) = parent {
                headers.insert(
                    crate::routers::comm::header_utils::PARENT_SESSION_HEADER,
                    parent.parse().unwrap(),
                );
            }
            headers
        };
        for (inherit_parent, child_worker, child_branch) in
            [(true, 0, "inherit"), (false, 1, "new")]
        {
            let policy = SessionAffinityPolicy::new(
                Arc::new(crate::policies::dp_sticky::LeastSessionsPolicy),
                SessionProfile {
                    name: "profiled",
                    result_as_branch: true,
                    inherit_parent,
                    prefill: None,
                    key: extract_sticky_routing_key,
                },
            );
            let parent = request("parent", None);
            let info = SelectWorkerInfo {
                headers: Some(&parent),
                ..Default::default()
            };
            assert_eq!(policy.select_worker(&workers, &info).await, Some(0));
            let child = request("child", Some("parent"));
            let info = SelectWorkerInfo {
                headers: Some(&child),
                ..Default::default()
            };
            let (selected, decision) = policy.select_with_decision(&workers, &info).await;
            assert_eq!(
                (selected, decision.branch),
                (Some(child_worker), child_branch)
            );
        }
    }

    /// The layer forwards every hook of the trait to its inner policy except
    /// `name`, which the profile supplies, and `as_any`, which is the layer's.
    #[tokio::test]
    async fn the_session_layer_forwards_every_hook_to_its_inner_policy() {
        let inner = Arc::new(Recording::default());
        let policy = SessionAffinityPolicy::new(
            inner.clone(),
            SessionProfile {
                name: "profiled",
                result_as_branch: false,
                inherit_parent: false,
                prefill: None,
                key: extract_sticky_routing_key,
            },
        );
        let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("http://w:8000").build());
        let workers = [worker.clone()];
        let mut headers = http::HeaderMap::new();
        headers.insert("x-session-id", "s".parse().unwrap());
        let info = SelectWorkerInfo {
            headers: Some(&headers),
            ..Default::default()
        };

        let (selected, decision) = policy.select_with_decision(&workers, &info).await;
        assert_eq!((selected, decision.branch), (Some(0), "inner"));
        policy.on_request_complete(worker.url(), true);
        policy.has_room(worker.as_ref(), &info);
        policy.has_room_to_stay(worker.as_ref(), &info);
        policy.on_dispatch("regular", Some(&headers), &worker);
        policy.on_dispatch_failed(Some(&headers), &worker);
        policy.needs_request_text();
        policy.needs_tokens();
        policy.wants_tokens();
        policy.update_loads(&HashMap::new());
        policy.reset();

        assert_eq!(
            *inner.calls.lock(),
            [
                "select_with_decision",
                "on_request_complete",
                "has_room",
                "has_room_to_stay",
                "on_dispatch",
                "on_dispatch_failed",
                "needs_request_text",
                "needs_tokens",
                "wants_tokens",
                "update_loads",
                "reset",
            ]
        );
        assert_eq!(policy.name(), "profiled");
    }
}
