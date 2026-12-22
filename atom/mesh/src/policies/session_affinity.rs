//! Session table around a load-balancing policy.
//!
//! The inner policy places a session's first request, reading the per-worker
//! binding counts the table passes in when it needs them (an idle binding
//! counts until the sweeper drops it). Later requests stay on that worker until the idle TTL expires,
//! the worker is unusable or not a candidate (another DP rank under idx2idx), or
//! a request of the session fails on its bound worker. Under ATOM PD idx2idx
//! rank mapping, a failed prefill also releases the decode binding, although
//! the decode was never sent.
//!
//! With [`SessionProfile::inherit_parent`], the inner policy does not place
//! every first request: a new session whose `X-Dynamo-Parent-Session-ID` names
//! a session bound to a usable candidate goes to that worker instead
//! (`inherit`), so an agent's subagents reuse its prefix cache, unless that
//! worker holds more session bindings than the fewest any usable candidate holds
//! plus a slack of `max(1, 10% of the mean)`; then the inner policy places it
//! as `new`.
//!
//! With a [`SessionProfile::prefill`] rebalance factor, an established session
//! that was not inherited is also placed again (`rebalance`) when its worker's
//! prefill load exceeds the least load among the workers it may move to times
//! the factor, plus the slack. With a [`SessionProfile::decode`] gap, any
//! established session, inherited ones included, is placed again
//! (`rebalance`) when its worker carries at least the gap in in-flight
//! requests more than the least-loaded worker it may move to. Either move
//! costs the session the prefix its old worker's cache held.

use std::{
    borrow::Cow,
    collections::HashMap,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use async_trait::async_trait;
use dashmap::{mapref::entry::Entry, DashMap};

use super::{
    dp_sticky::{prefill_load, prompt_tokens},
    utils::PeriodicTask,
    KvTiers, LoadBalancingPolicy, RouteDecision, SampledLoads, SelectWorkerInfo,
};
use crate::{
    config::{SessionKeys, SessionParentMode, SessionSettings},
    core::Worker,
    observability::metrics::{
        metrics_labels::{
            AFFINITY_EXPIRED, AFFINITY_HIT, AFFINITY_INHERIT, AFFINITY_NEW, AFFINITY_REBALANCE,
            AFFINITY_REBIND, WORKER_CHANGE_RANK_MAPPING, WORKER_DECODE, WORKER_ENCODE,
            WORKER_PREFILL, WORKER_REGULAR,
        },
        MeshMetrics,
    },
    routers::comm::header_utils::{
        extract_first_header, extract_header_value, PARENT_SESSION_HEADER,
    },
};

const SWEEP_INTERVAL: Duration = Duration::from_secs(30);
/// Prefixes a parent group key. The header values a key is read from are
/// visible ASCII, so no session id can start with this control character.
const PARENT_KEY_PREFIX: &str = "\u{1}parent:";

/// Which session table produced a decision. Prefill and decode are separate
/// counters so a healthy decode table cannot hide prefill misses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SessionAffinityScope {
    Regular,
    Prefill,
    Decode,
    Encode,
}

impl SessionAffinityScope {
    fn as_str(self) -> &'static str {
        match self {
            Self::Regular => WORKER_REGULAR,
            Self::Prefill => WORKER_PREFILL,
            Self::Decode => WORKER_DECODE,
            Self::Encode => WORKER_ENCODE,
        }
    }
}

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
    /// Prompt tokens of a decode-gap move, counted when the session's first
    /// request on its new worker is sent (`record_dispatch`). Placing the
    /// session again first (a failure on the new worker, or a failed prefill
    /// under idx2idx) drops them; otherwise the next request sent there counts
    /// them.
    moved_tokens: Option<usize>,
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

/// Session bindings and their transitions: a hit, a failure, a placement, a
/// sweep.
pub(crate) struct SessionTable {
    ttl: Duration,
    scope: SessionAffinityScope,
    /// Bindings this table last added to `mesh_session_affinity_entries`, which
    /// sums the tables of a scope.
    reported: AtomicUsize,
    assignments: DashMap<String, StickyAssignment>,
    /// Bindings each worker holds, kept with `assignments` so placing a session
    /// does not scan the table. An idle binding counts until a sweep drops it.
    counts: std::sync::Mutex<HashMap<WorkerIdentity, usize>>,
}

impl SessionTable {
    fn new(ttl: Duration, scope: SessionAffinityScope) -> Self {
        Self {
            ttl,
            scope,
            reported: AtomicUsize::new(0),
            assignments: DashMap::new(),
            counts: std::sync::Mutex::default(),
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
        // The entry's shard lock is held while the count changes, so a sweep
        // cannot drop the binding in between.
        match self.assignments.entry(key.to_string()) {
            Entry::Occupied(mut entry) => {
                let entry = entry.get_mut();
                if entry.worker != worker {
                    let mut counts = self.counts();
                    uncount(&mut counts, &entry.worker);
                    *counts.entry(worker.clone()).or_insert(0) += 1;
                }
                entry.worker = worker;
                entry.last_access = now;
                entry.reassigned = reassigned;
                entry.failed = false;
                entry.inherited = inherited;
                entry.prompt_tokens = prompt_tokens;
                entry.moved_tokens = None;
            }
            Entry::Vacant(entry) => {
                *self.counts().entry(worker.clone()).or_insert(0) += 1;
                entry.insert(StickyAssignment {
                    worker,
                    last_access: now,
                    dispatched: None,
                    reassigned,
                    failed: false,
                    avoid: Vec::new(),
                    inherited,
                    prompt_tokens,
                    moved_tokens: None,
                });
            }
        }
    }

    fn counts(&self) -> std::sync::MutexGuard<'_, HashMap<WorkerIdentity, usize>> {
        self.counts
            .lock()
            .unwrap_or_else(|error| error.into_inner())
    }

    /// Bindings each of `workers` holds, in their order, without the binding
    /// of `replacing`, the session being placed again.
    fn counts_for(&self, workers: &[Arc<dyn Worker>], replacing: Option<&str>) -> Vec<usize> {
        let own = replacing
            .and_then(|key| self.assignments.get(key))
            .map(|assignment| assignment.worker.clone());
        let counts = self.counts();
        workers
            .iter()
            .map(|worker| {
                let identity = WorkerIdentity::from_worker(worker);
                let count = counts.get(&identity).copied().unwrap_or(0);
                count.saturating_sub(usize::from(own.as_ref() == Some(&identity)))
            })
            .collect()
    }

    /// Drop the bindings `remove` selects. Removals are tallied per worker and
    /// subtracted after the shards are released, so the count lock is never
    /// taken before a shard lock and is held for one update per worker.
    fn remove_where(&self, mut remove: impl FnMut(&String, &StickyAssignment) -> bool) {
        let mut removed: HashMap<WorkerIdentity, usize> = HashMap::new();
        self.assignments.retain(|key, assignment| {
            let drop = remove(key, assignment);
            if drop {
                match removed.get_mut(&assignment.worker) {
                    Some(count) => *count += 1,
                    None => {
                        removed.insert(assignment.worker.clone(), 1);
                    }
                }
            }
            !drop
        });
        if removed.is_empty() {
            return;
        }
        let mut counts = self.counts();
        for (worker, removed) in removed {
            if let Some(count) = counts.get_mut(&worker) {
                *count -= removed;
                if *count == 0 {
                    counts.remove(&worker);
                }
            }
        }
    }

    /// Drop the least recently used bindings until at most `target` remain.
    /// Returns how many were dropped.
    fn evict_least_recent(&self, target: usize) -> usize {
        let excess = self.assignments.len().saturating_sub(target);
        if excess == 0 {
            return 0;
        }
        let mut ages: Vec<Instant> = self
            .assignments
            .iter()
            .map(|entry| entry.last_access)
            .collect();
        if ages.is_empty() {
            return 0;
        }
        let nth = excess.min(ages.len()) - 1;
        let cutoff = *ages.select_nth_unstable(nth).1;
        let mut evicted = 0;
        self.remove_where(|_, assignment| {
            let evict = evicted < excess && assignment.last_access <= cutoff;
            evicted += usize::from(evict);
            evict
        });
        evicted
    }

    fn len(&self) -> usize {
        self.assignments.len()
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

    /// A decode-gap move of `key` carries `tokens` prompt tokens, counted
    /// when the moved request is sent.
    fn note_moved_tokens(&self, key: &str, tokens: usize) {
        if let Some(mut entry) = self.assignments.get_mut(key) {
            entry.moved_tokens = Some(tokens);
        }
    }

    /// Record where a request of `key` was sent. Returns why the session moved
    /// when this worker differs from the one its previous request was sent to,
    /// and, independently, a decode-gap move's prompt tokens, once, when the
    /// moved request is sent (also when it is the session's first dispatch).
    fn record_dispatch(
        &self,
        key: &str,
        worker: WorkerIdentity,
    ) -> (Option<&'static str>, Option<usize>) {
        let Some(mut entry) = self.assignments.get_mut(key) else {
            return (None, None);
        };
        // Only the request sent to the worker the move bound takes the move's
        // tokens: an older request of the session still sent to the old
        // worker leaves them for the moved one.
        let moved_tokens = if entry.worker == worker {
            entry.moved_tokens.take()
        } else {
            None
        };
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
        (moved.then_some(reason), moved_tokens)
    }

    /// Drop idle bindings.
    fn retain_live(&self, now: Instant) {
        let ttl = self.ttl;
        self.remove_where(|_, assignment| {
            now.saturating_duration_since(assignment.last_access) > ttl
        });
    }

    /// Drop idle bindings, then, past `max_entries`, the least recently used
    /// bindings down to 90% of `max_entries`, so a full table does not evict on
    /// every sweep; report the size.
    /// Runs on the sweeper thread, off the request path. Returns how many
    /// bindings were evicted, idle ones not counted.
    fn maintain(&self, now: Instant, max_entries: usize) -> usize {
        self.retain_live(now);
        let evicted = if self.len() > max_entries {
            self.evict_least_recent(max_entries - max_entries / 10)
        } else {
            0
        };
        if evicted > 0 {
            MeshMetrics::record_session_affinity_evictions(self.scope.as_str(), evicted);
        }
        let len = self.len();
        let previous = self.reported.swap(len, Ordering::Relaxed);
        MeshMetrics::add_session_affinity_entries(
            self.scope.as_str(),
            len as f64 - previous as f64,
        );
        evicted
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

    /// The per-worker counts match a recount of the bindings.
    #[cfg(test)]
    fn assert_counts(&self) {
        let mut recount = HashMap::new();
        for entry in self.assignments.iter() {
            *recount.entry(entry.worker.clone()).or_insert(0) += 1;
        }
        assert_eq!(*self.counts(), recount);
    }

    #[cfg(test)]
    fn set_last_access(&self, key: &str, when: Instant) {
        if let Some(mut entry) = self.assignments.get_mut(key) {
            entry.last_access = when;
        }
    }
}

impl Drop for SessionTable {
    fn drop(&mut self) {
        let reported = *self.reported.get_mut();
        if reported > 0 {
            MeshMetrics::add_session_affinity_entries(self.scope.as_str(), -(reported as f64));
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
    /// the worker is within the binding-count bound (see the module docs).
    pub inherit_parent: bool,
    /// A PD prefill pool's charging and rebalancing; `None` elsewhere.
    pub prefill: Option<PrefillProfile>,
    /// Decode-load migration (`--dp-sticky-migrate-gap`); `None` off.
    pub decode: Option<DecodeProfile>,
}

/// When a session moves by in-flight request load: an established session
/// moves at its next request when its worker carries at least `gap` in-flight
/// requests more than the least-loaded worker a move may pick. The move costs
/// the session the prefix its worker's cache held.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DecodeProfile {
    pub gap: usize,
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

fn uncount(counts: &mut HashMap<WorkerIdentity, usize>, worker: &WorkerIdentity) {
    if let Some(count) = counts.get_mut(worker) {
        *count -= 1;
        if *count == 0 {
            counts.remove(worker);
        }
    }
}

pub struct SessionAffinityPolicy {
    /// Drops idle bindings and keeps the table within `max_entries`, off the
    /// request path. Declared before `table` so it stops first and the table
    /// is dropped, taking its bindings out of the entries gauge, on the
    /// dropping thread.
    _sweeper: PeriodicTask,
    keys: SessionKeys,
    profile: SessionProfile,
    table: Arc<SessionTable>,
    /// Places a session without a usable binding, and every request without a
    /// session key.
    inner: Arc<dyn LoadBalancingPolicy>,
    /// Serializes count -> choose -> insert for a session without a usable
    /// binding, so a burst of new sessions does not land on one worker and the
    /// inner policy's pick is the one that is bound.
    assign_lock: tokio::sync::Mutex<()>,
}

impl std::fmt::Debug for SessionAffinityPolicy {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SessionAffinityPolicy")
            .field("keys", &self.keys)
            .field("profile", &self.profile)
            .field("inner", &self.inner.name())
            .field("scope", &self.table.scope)
            .finish_non_exhaustive()
    }
}

impl SessionAffinityPolicy {
    /// With session affinity off (`settings.keys` is `None`) the table keys on
    /// [`SessionKeys::legacy`].
    pub(crate) fn new(
        settings: SessionSettings,
        inner: Arc<dyn LoadBalancingPolicy>,
        scope: SessionAffinityScope,
        profile: SessionProfile,
    ) -> Self {
        let ttl = Duration::from_secs(settings.ttl_secs);
        let table = Arc::new(SessionTable::new(ttl, scope));
        let interval = SWEEP_INTERVAL.min(ttl).as_secs().max(1);
        let sweeper = {
            let table = Arc::clone(&table);
            let max_entries = settings.max_entries;
            PeriodicTask::spawn(interval, "session-affinity-sweeper", move || {
                table.maintain(Instant::now(), max_entries);
            })
        };
        Self {
            _sweeper: sweeper,
            table,
            keys: settings.keys.unwrap_or_else(SessionKeys::legacy),
            profile,
            inner,
            assign_lock: tokio::sync::Mutex::new(()),
        }
    }

    #[cfg(test)]
    pub(crate) fn scope_label(&self) -> &'static str {
        self.table.scope.as_str()
    }

    #[cfg(test)]
    pub(crate) fn set_last_access(&self, key: &str, when: Instant) {
        self.table.set_last_access(key, when);
    }

    /// The table key for a request: borrowed from its headers, except a parent
    /// group key, which is built.
    fn binding_key<'a>(&self, headers: Option<&'a http::HeaderMap>) -> Option<Cow<'a, str>> {
        let session = extract_first_header(headers, &self.keys.headers);
        match self.keys.parent_mode {
            SessionParentMode::Group => extract_header_value(headers, PARENT_SESSION_HEADER)
                .map(|parent_id| Cow::Owned(format!("{PARENT_KEY_PREFIX}{parent_id}")))
                .or(session.map(Cow::Borrowed)),
            SessionParentMode::Independent => session.map(Cow::Borrowed),
        }
    }

    /// The worker of a new session's parent session, when the parent is bound
    /// to a usable candidate that is within the binding-count bound: at most
    /// the fewest session bindings any usable candidate holds, plus
    /// `max(1, 10% of their mean)`. A self-referencing parent finds none: a new
    /// session is not bound yet while the caller holds `assign_lock`.
    fn parent_index(
        &self,
        headers: Option<&http::HeaderMap>,
        workers: &[Arc<dyn Worker>],
        now: Instant,
    ) -> Option<usize> {
        let parent = extract_header_value(headers, PARENT_SESSION_HEADER)?;
        let index = self.table.bound_index(parent, workers, now)?;
        let counts = self.table.counts_for(workers, None);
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

    /// Whether an established session bound to `workers[index]` moves. With a
    /// decode gap: any session, inherited ones included, when its worker
    /// carries at least the gap in in-flight requests more than the least
    /// loaded worker a move may pick. With a prefill rebalance factor: a
    /// session that was not inherited, when its worker's prefill load exceeds
    /// the least load among the workers a move may pick times the factor, plus
    /// the slack. A move may pick a usable worker outside `avoid`, or any usable
    /// worker when every one is in it. Neither: never.
    fn should_rebalance(
        &self,
        key: &str,
        workers: &[Arc<dyn Worker>],
        index: usize,
        avoid: &[WorkerIdentity],
    ) -> bool {
        if let Some(decode) = self.profile.decode {
            // Inherited sessions too: a parent's fan-out lands its subagents on
            // one worker, which is where decode load piles up.
            let Some(least) = least_movable_load(workers, avoid, |worker| worker.load()) else {
                return false;
            };
            // A difference, not `least + gap`: a huge gap cannot overflow.
            return workers[index].load().saturating_sub(least) >= decode.gap;
        }
        let Some(prefill) = self.profile.prefill else {
            return false;
        };
        let Some(factor) = prefill.rebalance_factor else {
            return false;
        };
        if self.table.is_inherited(key) {
            return false;
        }
        let load = |worker: &dyn Worker| prefill_load(worker, prefill.request_token_equivalent);
        let Some(least) = least_movable_load(workers, avoid, load) else {
            return false;
        };
        load(workers[index].as_ref()) as f64
            > least as f64 * factor + prefill.rebalance_slack as f64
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
        let counts = self.table.counts_for(candidates, Some(key));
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
        let decision = if self.profile.result_as_branch {
            RouteDecision {
                prefill_tokens: decision.prefill_tokens,
                ..RouteDecision::branch(result)
            }
        } else {
            decision
        };
        (Some(selected), decision)
    }
}

/// The least load among the workers a move may pick: the usable workers
/// outside `avoid`, or every usable worker when none outside it is. None when
/// no worker is usable.
fn least_movable_load<L: Ord>(
    workers: &[Arc<dyn Worker>],
    avoid: &[WorkerIdentity],
    load: impl Fn(&dyn Worker) -> L,
) -> Option<L> {
    let candidates: Vec<usize> =
        excluding(workers, avoid).unwrap_or_else(|| (0..workers.len()).collect());
    candidates
        .into_iter()
        .map(|candidate| workers[candidate].as_ref())
        .filter(|worker| worker.is_available())
        .map(load)
        .min()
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
        let Some(key) = self.binding_key(info.headers) else {
            return self.inner.select_with_decision(workers, info).await;
        };
        let now = Instant::now();
        let prompt = self.profile.prefill.and_then(|_| prompt_tokens(info));
        // Read before a hit forgets them: a rebalance measures against, and moves
        // away from, the workers the session failed on since its last hit.
        let rebalances = self.profile.decode.is_some()
            || self
                .profile
                .prefill
                .is_some_and(|prefill| prefill.rebalance_factor.is_some());
        let avoided = if rebalances {
            self.table.avoided(&key)
        } else {
            Vec::new()
        };
        if let Lookup::Hit(index) = self.table.lookup(&key, workers, now) {
            if !self.should_rebalance(&key, workers, index, &avoided) {
                return self.hit(&key, index, prompt);
            }
        }

        let _assign_guard = self.assign_lock.lock().await;
        match self.table.lookup(&key, workers, now) {
            Lookup::Hit(index) if self.should_rebalance(&key, workers, index, &avoided) => {
                let placed = self
                    .place(
                        &key,
                        workers,
                        info,
                        now,
                        AFFINITY_REBALANCE,
                        &avoided,
                        prompt,
                        Some(index),
                    )
                    .await;
                // Decode-gap moves only; a prefill rebalance is not this
                // counter's. Counted when the moved request is sent.
                if self.profile.decode.is_some()
                    && placed.0.is_some_and(|selected| selected != index)
                {
                    if let Some(tokens) = prompt_tokens(info) {
                        self.table.note_moved_tokens(&key, tokens);
                    }
                }
                placed
            }
            Lookup::Hit(index) => self.hit(&key, index, prompt),
            Lookup::Miss { result, avoid } => {
                if result == AFFINITY_NEW && self.profile.inherit_parent {
                    if let Some(index) = self.parent_index(info.headers, workers, now) {
                        self.table.bind(
                            &key,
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
                self.place(&key, workers, info, now, result, &avoid, prompt, None)
                    .await
            }
        }
    }

    fn on_request_complete(&self, worker_url: &str, success: bool) {
        self.inner.on_request_complete(worker_url, success);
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
        let (reason, moved_tokens) = self
            .table
            .record_dispatch(&key, WorkerIdentity::from_worker(worker));
        if let Some(reason) = reason {
            MeshMetrics::record_session_worker_change(pool, reason);
        }
        if let Some(tokens) = moved_tokens {
            MeshMetrics::record_session_rebalance_tokens(pool, tokens as u64);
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
                .mark_failed(&key, &WorkerIdentity::from_worker(worker));
        }
    }

    fn name(&self) -> &'static str {
        self.profile.name
    }

    /// A decode-load migration reports the moved prompt's size, from the
    /// routing text when the request comes without tokens.
    fn needs_request_text(&self) -> bool {
        self.inner.needs_request_text() || self.profile.decode.is_some()
    }

    fn needs_tokens(&self) -> bool {
        self.inner.needs_tokens()
    }

    fn wants_tokens(&self) -> bool {
        self.inner.wants_tokens()
    }

    fn update_loads(&self, loads: &SampledLoads) {
        self.inner.update_loads(loads);
    }

    fn reset(&self) {
        self.inner.reset();
    }

    fn set_kv_tiers(&self, tiers: &KvTiers) {
        self.inner.set_kv_tiers(tiers);
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policies::dp_sticky::NO_SESSION;
    use crate::{
        config::{SessionAffinityConfig, SessionParentMode},
        core::{BasicWorkerBuilder, WorkerType},
    };

    fn dp_sticky(config: SessionAffinityConfig) -> SessionAffinityPolicy {
        SessionAffinityPolicy::dp_sticky_scoped(
            config.settings(),
            SessionAffinityScope::Regular,
            None,
        )
    }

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

    fn header_map(pairs: &[(&str, &str)]) -> http::HeaderMap {
        let mut headers = http::HeaderMap::new();
        for (name, value) in pairs {
            headers.insert(
                http::HeaderName::from_bytes(name.as_bytes()).unwrap(),
                http::HeaderValue::from_str(value).unwrap(),
            );
        }
        headers
    }

    fn info(headers: &http::HeaderMap) -> SelectWorkerInfo<'_> {
        SelectWorkerInfo {
            headers: Some(headers),
            ..Default::default()
        }
    }

    /// The selected worker and branch for a request with `headers`.
    async fn route(
        policy: &SessionAffinityPolicy,
        workers: &[Arc<dyn Worker>],
        headers: &http::HeaderMap,
    ) -> (Option<usize>, &'static str) {
        let (selected, decision) = policy.select_with_decision(workers, &info(headers)).await;
        (selected, decision.branch)
    }

    fn bound(policy: &SessionAffinityPolicy, key: &str) -> bool {
        policy.table.assignments.contains_key(key)
    }

    #[tokio::test]
    async fn default_headers_use_the_first_non_empty_key() {
        let policy = dp_sticky(SessionAffinityConfig::default());
        let workers = workers();
        // agentx-harness 1.0.13 sends x-session-affinity by default, and no x-session-id.
        let affinity = header_map(&[("x-session-affinity", "a"), ("x-correlation-id", "a")]);
        assert_eq!(
            route(&policy, &workers, &affinity).await,
            (Some(0), AFFINITY_NEW)
        );
        assert_eq!(
            route(&policy, &workers, &affinity).await,
            (Some(0), AFFINITY_HIT)
        );

        let session_id = header_map(&[("x-session-id", "b"), ("x-session-affinity", "a")]);
        assert_eq!(
            route(&policy, &workers, &session_id).await,
            (Some(1), AFFINITY_NEW)
        );
        let empty_session_id = header_map(&[("x-session-id", ""), ("x-session-affinity", "a")]);
        assert_eq!(
            route(&policy, &workers, &empty_session_id).await,
            (Some(0), AFFINITY_HIT)
        );
    }

    #[tokio::test]
    async fn correlation_id_alone_does_not_enter_the_table() {
        let policy = dp_sticky(SessionAffinityConfig::default());
        let headers = header_map(&[("x-correlation-id", "req-1")]);
        assert_eq!(
            route(&policy, &workers(), &headers).await,
            (Some(0), NO_SESSION)
        );
        assert_eq!(policy.table.len(), 0);
    }

    #[tokio::test]
    async fn sweep_drops_idle_bindings_and_a_returning_session_is_new() {
        let config = SessionAffinityConfig {
            ttl_secs: 30,
            ..SessionAffinityConfig::default()
        };
        let policy = dp_sticky(config);
        let workers = workers();
        let session_a = header_map(&[("x-session-id", "session-a")]);
        let session_b = header_map(&[("x-session-id", "session-b")]);
        assert_eq!(route(&policy, &workers, &session_a).await.1, AFFINITY_NEW);
        assert_eq!(route(&policy, &workers, &session_b).await.1, AFFINITY_NEW);
        let idle = Instant::now() - Duration::from_secs(31);
        policy.set_last_access("session-a", idle);
        policy.set_last_access("session-b", idle);

        // Before a sweep an idle session is `expired`; after one it is `new`.
        assert_eq!(
            route(&policy, &workers, &session_a).await.1,
            AFFINITY_EXPIRED
        );
        assert_eq!(policy.table.maintain(Instant::now(), usize::MAX), 0);
        assert!(bound(&policy, "session-a"));
        assert!(!bound(&policy, "session-b"));
        assert_eq!(route(&policy, &workers, &session_b).await.1, AFFINITY_NEW);
    }

    #[tokio::test]
    async fn an_older_failure_after_a_sweep_places_the_session_again() {
        let policy = dp_sticky(SessionAffinityConfig {
            ttl_secs: 30,
            ..SessionAffinityConfig::default()
        });
        let workers = workers();
        let workers = &workers[..1];
        let session_a = header_map(&[("x-session-id", "session-a")]);
        policy.select_worker(workers, &info(&session_a)).await;
        let idle = Instant::now() - Duration::from_secs(31);
        policy.set_last_access("session-a", idle);
        policy.table.maintain(Instant::now(), usize::MAX);
        assert!(!bound(&policy, "session-a"));

        // session-a returns to the same worker, then its request from before
        // the sweep fails there: the worker check cannot tell the placements
        // apart, so the session is placed once more.
        assert_eq!(
            route(&policy, workers, &session_a).await,
            (Some(0), AFFINITY_NEW)
        );
        policy.on_dispatch_failed(Some(&session_a), &workers[0]);
        assert_eq!(
            route(&policy, workers, &session_a).await,
            (Some(0), AFFINITY_REBIND)
        );
    }

    #[tokio::test]
    async fn group_mode_shares_one_binding_across_a_parents_children() {
        // The first child inherits the parent's worker either way; with groups
        // the second child shares that binding, without them it is a session of
        // its own, past the inheritance bound.
        for (parent_mode, second_child) in [
            (SessionParentMode::Group, Some(0)),
            (SessionParentMode::Independent, Some(1)),
        ] {
            let policy = dp_sticky(SessionAffinityConfig {
                parent_mode,
                ..SessionAffinityConfig::default()
            });
            let workers = workers();
            let child = |id| {
                header_map(&[
                    ("x-dynamo-session-id", id),
                    ("x-dynamo-parent-session-id", "root"),
                ])
            };
            // The parent session keeps its own binding in both modes.
            let parent = header_map(&[("x-dynamo-session-id", "root")]);
            assert_eq!(route(&policy, &workers, &parent).await.0, Some(0));
            assert_eq!(route(&policy, &workers, &child("child-a")).await.0, Some(0));
            assert_eq!(
                route(&policy, &workers, &child("child-b")).await.0,
                second_child,
                "{parent_mode:?}"
            );
        }
    }

    #[tokio::test]
    async fn a_session_id_cannot_join_a_parent_group() {
        let grouped = SessionAffinityConfig {
            parent_mode: SessionParentMode::Group,
            ..SessionAffinityConfig::default()
        };
        let policy = dp_sticky(grouped);
        let workers = workers();
        let child = header_map(&[
            ("x-dynamo-session-id", "child-a"),
            ("x-dynamo-parent-session-id", "root"),
        ]);
        assert_eq!(
            route(&policy, &workers, &child).await,
            (Some(0), AFFINITY_NEW)
        );

        // The group's key cannot be spelled as a session id.
        let lookalike = header_map(&[("x-session-id", "parent:root")]);
        assert_eq!(
            route(&policy, &workers, &lookalike).await,
            (Some(1), AFFINITY_NEW)
        );
    }

    #[test]
    fn session_counts_follow_binds_rebinds_sweeps_and_evictions() {
        let table = SessionTable::new(Duration::from_secs(30), SessionAffinityScope::Regular);
        let workers = workers();
        let identity = |index: usize| WorkerIdentity::from_worker(&workers[index]);
        let now = Instant::now();
        table.bind("a", identity(0), now, AFFINITY_NEW, false, None);
        table.bind("b", identity(0), now, AFFINITY_NEW, false, None);
        table.bind("c", identity(1), now, AFFINITY_NEW, false, None);
        assert_eq!(table.counts_for(&workers, None), [2, 1]);
        table.assert_counts();

        table.bind("b", identity(1), now, AFFINITY_REBIND, false, None);
        assert_eq!(table.counts_for(&workers, None), [1, 2]);
        table.assert_counts();

        let idle = now - Duration::from_secs(60);
        table.set_last_access("a", idle);
        table.retain_live(now);
        assert_eq!(table.counts_for(&workers, None), [0, 2]);
        table.assert_counts();

        table.set_last_access("c", idle);
        assert_eq!(table.evict_least_recent(1), 1);
        assert_eq!(table.counts_for(&workers, None), [0, 1]);
        table.assert_counts();
        // A session placed again does not count its own binding.
        assert_eq!(table.counts_for(&workers, Some("b")), [0, 0]);

        // One sweep drops two bindings of one worker.
        table.bind("d", identity(0), idle, AFFINITY_NEW, false, None);
        table.bind("e", identity(0), idle, AFFINITY_NEW, false, None);
        assert_eq!(table.counts_for(&workers, None), [2, 1]);
        table.retain_live(now);
        assert_eq!(table.counts_for(&workers, None), [0, 1]);
        table.assert_counts();
    }

    #[tokio::test]
    async fn a_full_table_drops_its_least_recently_used_bindings() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let config = SessionAffinityConfig {
            max_entries: 2,
            ..SessionAffinityConfig::default()
        };
        let policy = dp_sticky(config);
        let workers = workers();
        for session in ["session-a", "session-b"] {
            route(&policy, &workers, &header_map(&[("x-session-id", session)])).await;
        }
        policy.set_last_access("session-a", Instant::now() - Duration::from_secs(10));
        route(
            &policy,
            &workers,
            &header_map(&[("x-session-id", "session-c")]),
        )
        .await;
        // The table may exceed its bound until the sweep.
        assert_eq!(policy.table.len(), 3);

        assert_eq!(policy.table.maintain(Instant::now(), 2), 1);
        assert!(!bound(&policy, "session-a"));
        assert!(bound(&policy, "session-b"));
        assert!(bound(&policy, "session-c"));
        let rendered = handle.render();
        assert!(
            rendered.contains(r#"mesh_session_affinity_evicted_total{scope="regular"} 1"#),
            "{rendered}"
        );
        assert!(
            rendered.contains(r#"mesh_session_affinity_entries{scope="regular"} 2"#),
            "{rendered}"
        );
    }

    #[tokio::test]
    async fn a_full_table_drops_idle_bindings_before_evicting() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let policy = dp_sticky(SessionAffinityConfig {
            ttl_secs: 30,
            max_entries: 2,
            ..SessionAffinityConfig::default()
        });
        let workers = workers();
        for session in ["session-a", "session-b", "session-c"] {
            route(&policy, &workers, &header_map(&[("x-session-id", session)])).await;
        }
        policy.set_last_access("session-b", Instant::now() - Duration::from_secs(31));

        assert_eq!(policy.table.maintain(Instant::now(), 2), 0);
        assert!(bound(&policy, "session-a"));
        assert!(!bound(&policy, "session-b"));
        assert!(bound(&policy, "session-c"));
        let rendered = handle.render();
        assert!(
            !rendered.contains("mesh_session_affinity_evicted_total"),
            "{rendered}"
        );
        assert!(
            rendered.contains(r#"mesh_session_affinity_entries{scope="regular"} 2"#),
            "{rendered}"
        );
    }

    #[tokio::test]
    async fn the_entries_gauge_sums_the_tables_of_a_scope() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let workers = workers();
        let first = dp_sticky(SessionAffinityConfig::default());
        let second = dp_sticky(SessionAffinityConfig::default());
        for (policy, sessions) in [(&first, &["a", "b"][..]), (&second, &["c"][..])] {
            for session in sessions {
                route(policy, &workers, &header_map(&[("x-session-id", session)])).await;
            }
            policy.table.maintain(Instant::now(), usize::MAX);
        }
        let gauge = |handle: &metrics_exporter_prometheus::PrometheusHandle| {
            handle
                .render()
                .contains(r#"mesh_session_affinity_entries{scope="regular"} 3"#)
        };
        assert!(gauge(&handle), "{}", handle.render());

        // A dropped table takes its bindings out of the sum.
        drop(first);
        assert!(
            handle
                .render()
                .contains(r#"mesh_session_affinity_entries{scope="regular"} 1"#),
            "{}",
            handle.render()
        );
    }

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

        fn update_loads(&self, _loads: &SampledLoads) {
            self.record("update_loads");
        }

        fn reset(&self) {
            self.record("reset");
        }

        fn set_kv_tiers(&self, _tiers: &KvTiers) {
            self.record("set_kv_tiers");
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
                SessionSettings::default(),
                Arc::new(crate::policies::dp_sticky::LeastInFlightPolicy),
                SessionAffinityScope::Regular,
                SessionProfile {
                    name: "profiled",
                    result_as_branch: true,
                    inherit_parent,
                    prefill: None,
                    decode: None,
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
            SessionSettings::default(),
            inner.clone(),
            SessionAffinityScope::Regular,
            SessionProfile {
                name: "profiled",
                result_as_branch: false,
                inherit_parent: false,
                prefill: None,
                decode: None,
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
        policy.on_dispatch("regular", Some(&headers), &worker);
        policy.on_dispatch_failed(Some(&headers), &worker);
        policy.needs_request_text();
        policy.needs_tokens();
        policy.wants_tokens();
        policy.update_loads(&SampledLoads::default());
        policy.reset();
        let index = Arc::new(crate::kv_events::KvEventMonitor::start().unwrap());
        policy.set_kv_tiers(&KvTiers::new(index, None, Default::default()));

        assert_eq!(
            *inner.calls.lock(),
            [
                "select_with_decision",
                "on_request_complete",
                "on_dispatch",
                "on_dispatch_failed",
                "needs_request_text",
                "needs_tokens",
                "wants_tokens",
                "update_loads",
                "reset",
                "set_kv_tiers",
            ]
        );
        assert_eq!(policy.name(), "profiled");
    }
}
