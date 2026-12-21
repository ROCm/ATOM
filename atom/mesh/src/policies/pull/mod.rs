//! `pull`: the prefill requests of a model wait in one queue in the router, and each
//! goes to a rank when that rank has room for it.
//!
//! Every other policy places a request the moment it arrives, on what it knows of the
//! workers then; a request placed on a rank that turns out slow waits there while
//! another rank idles. Here a request is bound to a rank late: an ATOM rank says, after
//! each `schedule()`, how much prefill it can take before its next steps are full
//! (`ATOM_PREFILL_PULL`; its instance's Session carries the figures, engine_v1's
//! `PrefillPull`), and the queue's head goes to the rank with the most room. A rank is
//! sent no more than it asked for, less what it was sent since: a request counts from
//! its grant until the rank's figures count it.
//!
//! Cache hits play no part: the policy balances what the ranks compute. With
//! `affinity` they do: a rank that has room takes, of the requests waiting, one whose
//! prefix it holds ([`affinity`]). What a rank then reports it reused of a request
//! (`--kv-events`, the engine's `ATOM_KV_EVENTS_REUSE`) corrects that record and the
//! request's charge.
//!
//! An instance whose Session does not pull (no `ATOM_PREFILL_PULL`, a Generate call
//! instead of the Session, a backend that is not ATOM) is bounded by a window instead:
//! the prefill tokens the router has in flight on each of its workers stay under
//! `fallback_window_tokens`.
//!
//! A request waits `queue_timeout` at most, and the queue holds `queue_size` requests;
//! past either the selection fails ([`QUEUE_TIMEOUT`], [`QUEUE_FULL`]).
//!
//! With `lanes`, the requests wait in one lane per prompt length, first come first
//! served within a lane, and the lanes share the tokens granted equally: the next
//! request is the head of the lane that was granted the fewest tokens. A long prompt
//! then holds up the other long ones, not the short ones behind it.
//!
//! Register the workers DP-aware (`--dp-aware`), so that each rank is a worker and the
//! engine takes the rank the router selected.

mod affinity;
mod board;
#[cfg(test)]
mod tests;

use std::{
    collections::{BTreeMap, HashMap},
    sync::{Arc, OnceLock, Weak},
    time::{Duration, Instant},
};

use async_trait::async_trait;
use dashmap::DashMap;
use parking_lot::Mutex;
use tokio::sync::oneshot;

use self::affinity::Prefix;
pub use self::affinity::{AffinityConfig, PreloadConfig};
pub use self::board::{PullBoard, PullLink, RankRoom, Room};
use super::{
    get_healthy_worker_indices, normalize_model_key, share_cache::chain_hashes,
    LoadBalancingPolicy, RouteDecision, RouteLease, RouteTracker, SelectWorkerInfo,
    NO_HEALTHY_WORKERS, TEXT_BYTES_PER_TOKEN,
};
use crate::{core::Worker, kv_index::PrefixMatchProvider, observability::metrics::MeshMetrics};

/// Branch of a selection refused because the queue was full.
pub const QUEUE_FULL: &str = "queue_full";
/// Branch of a selection that waited `queue_timeout` without a rank taking it.
pub const QUEUE_TIMEOUT: &str = "queue_timeout";
/// Branch of a request a rank pulled.
const PULLED: &str = "pulled";
/// Branch of a request that went to a worker whose instance does not pull.
const WINDOW: &str = "window";
/// Branch of a request a rank was granted ahead of its room, to load its prefix from the
/// store while it waits there (`--pull-preload`).
const PRELOAD: &str = "preload";

/// How often the oldest waiting request looks again, for what no event announces: a
/// worker that turned healthy or unhealthy.
const TICK: Duration = Duration::from_millis(250);

/// Configuration for the `pull` policy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PullConfig {
    /// Requests that may wait; one more is refused. Default: 4096.
    pub queue_size: usize,
    /// How long a request may wait. Default: 30 s.
    pub queue_timeout: Duration,
    /// Prefill tokens in flight on a worker whose instance does not pull. Default: 32768.
    pub fallback_window_tokens: u64,
    /// Prompt lengths in tokens, increasing, that split the queue into lanes: a prompt
    /// waits in the first lane whose length it does not exceed, the longest ones in a
    /// lane of their own. Default: none, one lane.
    pub lanes: Vec<u64>,
    /// With it, a rank that has room takes a request whose prefix it holds
    /// (`--pull-affinity`). Default: none, the queue's head goes by room alone.
    pub affinity: Option<AffinityConfig>,
}

impl Default for PullConfig {
    fn default() -> Self {
        Self {
            queue_size: 4096,
            queue_timeout: Duration::from_secs(30),
            fallback_window_tokens: 32768,
            lanes: Vec::new(),
            affinity: None,
        }
    }
}

/// A request in the queue.
struct Waiting {
    /// Prefill tokens it is charged.
    tokens: usize,
    since: Instant,
    /// The workers it may go to, in the caller's order. One that is not available
    /// when a grant is made is passed over.
    candidates: Vec<Arc<dyn Worker>>,
    grant: oneshot::Sender<Granted>,
    /// With affinity: what the prompt may reuse where.
    prefix: Option<Prefix>,
}

/// What a waiting request is told when a rank takes it.
struct Granted {
    index: usize,
    branch: &'static str,
    /// Prefill tokens the worker is charged: the prompt less what it reuses.
    tokens: usize,
    /// With affinity: the prompt tokens the worker reuses, and the longest reuse any
    /// candidate offered.
    reuse: Option<(usize, usize)>,
    lease: RouteLease,
}

/// The waiting request to grant next, and where.
struct Chosen {
    lane: usize,
    ticket: u64,
    /// The worker's position among the request's candidates.
    position: usize,
    /// [`PULLED`] or [`WINDOW`].
    kind: &'static str,
    branch: &'static str,
}

/// A granted request on its worker.
struct Load {
    worker: Arc<dyn Worker>,
    tokens: usize,
    /// False once the prefill ended: the tokens are released.
    prefilling: bool,
    /// The reuse the charge counts on.
    hit: usize,
    /// The branch that granted it.
    branch: &'static str,
    /// The key of the id it was sent under.
    key: Option<u64>,
    /// Whether its rank reported what it reused.
    reported: bool,
    /// Whether it was granted ahead of its rank's room, and the rank has not started to
    /// prefill it as far as the router knows.
    preload: bool,
}

/// The waiting requests of one range of prompt lengths.
#[derive(Default)]
struct Lane {
    /// By ticket: the order they came in.
    queue: BTreeMap<u64, Waiting>,
    /// Where the lane stands in tokens granted. The lane that stands lowest goes
    /// next, and a grant moves its lane up by the request's tokens.
    served: u64,
}

struct ModelState {
    lanes: Vec<Lane>,
    /// Where the lane last granted stood before its grant. A lane that was empty
    /// starts from here: it is owed nothing for the time it had no request.
    clock: u64,
    /// Requests waiting, in every lane.
    waiting: usize,
    next_ticket: u64,
    loads: HashMap<u64, Load>,
    next_request: u64,
    /// Where the next choice starts among a request's candidates, so that equal ranks
    /// take turns.
    cursor: usize,
    /// With affinity: which worker holds which prefix.
    affinity: Option<affinity::State>,
    /// The granted requests by the key of the id each was sent under.
    keys: HashMap<u64, u64>,
    /// The ranks' reuse reports read so far (`PrefixMatchProvider::reuse_generation`).
    reuse_generation: u64,
    /// By worker, the requests granted ahead of its room that it has not started to
    /// prefill.
    preloads: HashMap<String, usize>,
}

impl ModelState {
    /// The lanes that have a request waiting, the one to go next first: the fewest
    /// tokens granted, then the shorter prompts.
    fn turns(&self) -> Vec<usize> {
        let mut lanes: Vec<usize> = (0..self.lanes.len())
            .filter(|&lane| !self.lanes[lane].queue.is_empty())
            .collect();
        lanes.sort_by_key(|&lane| (self.lanes[lane].served, lane));
        lanes
    }

    /// The oldest waiting request's ticket.
    fn oldest(&self) -> Option<u64> {
        let heads = self
            .lanes
            .iter()
            .filter_map(|lane| lane.queue.keys().next());
        heads.min().copied()
    }

    /// The request's rank started to prefill it, or the request left before: one
    /// granted ahead of the rank's room counts there no longer.
    fn started(&mut self, request: u64) {
        let Some(load) = self.loads.get_mut(&request) else {
            return;
        };
        if !std::mem::replace(&mut load.preload, false) {
            return;
        }
        let url = load.worker.url();
        if let Some(count) = self.preloads.get_mut(url) {
            *count = count.saturating_sub(1);
            MeshMetrics::set_pull_preload(url, *count);
        }
    }

    /// The request's prefill ended, or the request left before: its tokens are released.
    fn prefill_ended(&mut self, request: u64) {
        self.started(request);
        let Some(load) = self.loads.get_mut(&request) else {
            return;
        };
        if std::mem::replace(&mut load.prefilling, false) && load.tokens > 0 {
            load.worker.release_prefill_tokens(load.tokens);
        }
    }

    fn leave(&mut self, request: u64) {
        self.prefill_ended(request);
        if let Some(load) = self.loads.remove(&request) {
            load.worker.decrement_load();
            if let Some(key) = load.key {
                if self.keys.get(&key) == Some(&request) {
                    self.keys.remove(&key);
                }
            }
        }
    }

    /// Charges a request that is still prefilling `extra` tokens more. Whether it did.
    fn raise(&mut self, request: u64, extra: usize, cause: &'static str) -> bool {
        let Some(load) = self.loads.get_mut(&request) else {
            return false;
        };
        if !load.prefilling || extra == 0 {
            return false;
        }
        load.worker.charge_prefill_tokens(extra);
        load.tokens += extra;
        MeshMetrics::record_pull_raised_tokens(cause, extra);
        true
    }

    /// The request is sent under the id of `key`.
    fn sent(&mut self, request: u64, key: u64) {
        let Some(load) = self.loads.get_mut(&request) else {
            return;
        };
        if load.key.is_none() {
            load.key = Some(key);
            self.keys.insert(key, request);
        }
    }

    /// Takes in what the ranks reported of the reuse of the requests granted to them.
    /// The requests charged more for it, each with the tokens added.
    fn read_reuse(
        &mut self,
        reports: Option<&dyn PrefixMatchProvider>,
        block_tokens: usize,
    ) -> Vec<(u64, usize)> {
        let (Some(reports), Some(index)) = (reports, &self.affinity) else {
            return Vec::new();
        };
        let generation = reports.reuse_generation();
        if generation == self.reuse_generation {
            return Vec::new();
        }
        self.reuse_generation = generation;
        let workers = index.workers();
        let reported: Vec<(u64, u32)> = workers.flat_map(|url| reports.take_reuse(url)).collect();
        let raised = |(key, reused)| self.reused(key, reused as usize, block_tokens);
        reported.into_iter().filter_map(raised).collect()
    }

    /// The request sent under the id of `key` reused `reused` prompt tokens. Less than
    /// its grant counted on: the record of what the workers hold is corrected, and the
    /// request is charged what it prefills more, which is returned with it.
    fn reused(&mut self, key: u64, reused: usize, block_tokens: usize) -> Option<(u64, usize)> {
        let request = self.keys.get(&key).copied();
        // A rank reports a request's reuse when it starts to prefill it.
        if let Some(request) = request {
            self.started(request);
        }
        let Some((request, load)) = request.and_then(|r| Some((r, self.loads.get_mut(&r)?))) else {
            MeshMetrics::record_pull_reuse_report("unknown");
            return None;
        };
        if std::mem::replace(&mut load.reported, true) {
            return None;
        }
        let (hit, branch) = (load.hit, load.branch);
        // An engine may back off a block from the hit without a miss.
        let short = reused + block_tokens < hit;
        if short {
            load.hit = reused;
        }
        let index = self.affinity.as_mut();
        let stale = index.is_some_and(|index| index.note_reuse(request, reused));
        let result = match (stale, short) {
            (true, _) => "stale",
            (false, true) => "short",
            (false, false) => "met",
        };
        MeshMetrics::record_pull_reuse_report(result);
        MeshMetrics::record_pull_reuse_tokens(branch, hit, reused);
        let extra = hit.saturating_sub(reused);
        (short && self.raise(request, extra, "reuse")).then_some((request, extra))
    }
}

/// The queue of one model and the requests granted from it.
struct Model {
    name: String,
    /// Each lane's name in metrics: the longest prompt it holds, `inf` for the last.
    lanes: Vec<String>,
    config: PullConfig,
    board: Arc<PullBoard>,
    state: Mutex<ModelState>,
    /// With affinity: what the ranks report on their KV event streams, when the router
    /// follows them.
    reports: Option<Arc<dyn PrefixMatchProvider>>,
    me: Weak<Model>,
}

impl std::fmt::Debug for Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("pull::Model")
            .field("name", &self.name)
            .finish_non_exhaustive()
    }
}

/// The instance a worker belongs to, as its Session names it on the board.
fn instance(worker: &dyn Worker) -> &str {
    worker.base_url().trim_end_matches('/')
}

fn rank(worker: &dyn Worker) -> Option<u32> {
    worker.dp_rank().map(|rank| rank as u32)
}

impl Model {
    /// Takes in the ranks' reuse reports ([`ModelState::read_reuse`]). A request charged
    /// more counts that much more against its rank too, until the rank's figures count
    /// it.
    fn read_reuse(&self, state: &mut ModelState) {
        let Some(affinity) = &self.config.affinity else {
            return;
        };
        for (request, extra) in state.read_reuse(self.reports.as_deref(), affinity.block_tokens) {
            self.board.raise(request, extra as u64);
        }
    }

    /// The room `worker` has for one more request, and the branch that grants it.
    fn room(&self, worker: &dyn Worker, now: Instant) -> (i64, &'static str) {
        match self.board.room(instance(worker), rank(worker), now) {
            Room::Open {
                tokens, requests, ..
            } => (if requests > 0 { tokens } else { 0 }, PULLED),
            // Its instance pulls and says nothing: it gets nothing until it does.
            Room::Stale => (0, PULLED),
            Room::Unknown => {
                let window = self.config.fallback_window_tokens as i64;
                (window - worker.prefill_tokens() as i64, WINDOW)
            }
        }
    }

    /// The candidate of `waiting` with the most room, if any has room: its position
    /// among them. Equal ones take turns.
    fn choose(
        &self,
        waiting: &Waiting,
        cursor: &mut usize,
        now: Instant,
    ) -> Option<(usize, &'static str)> {
        let count = waiting.candidates.len();
        let mut best: Option<(i64, usize, &'static str)> = None;
        for step in 0..count {
            let position = (*cursor + step) % count;
            let worker = waiting.candidates[position].as_ref();
            if !worker.is_available() {
                continue;
            }
            let (room, branch) = self.room(worker, now);
            if room > 0 && best.is_none_or(|(most, ..)| room > most) {
                best = Some((room, position, branch));
            }
        }
        let (_, position, branch) = best?;
        *cursor = position + 1;
        Some((position, branch))
    }

    /// The lane a prompt of `tokens` waits in.
    fn lane(&self, tokens: usize) -> usize {
        let bounds = &self.config.lanes;
        bounds.partition_point(|&bound| bound < tokens as u64)
    }

    /// The head of the lane whose turn it is, if a rank has room for it. A head waits
    /// for a rank of its own candidates; the requests behind it in its lane wait for
    /// it, and a lane whose head no rank can take passes its turn.
    fn in_turn(&self, state: &mut ModelState, now: Instant) -> Option<Chosen> {
        let turns = state.turns();
        let ModelState { lanes, cursor, .. } = state;
        turns.into_iter().find_map(|lane| {
            let (&ticket, head) = lanes[lane].queue.first_key_value()?;
            let (position, kind) = self.choose(head, cursor, now)?;
            Some(Chosen {
                lane,
                ticket,
                position,
                kind,
                branch: kind,
            })
        })
    }

    /// Grants waiting requests while a rank has room for the one whose turn it is:
    /// [`Self::in_turn`], or with affinity [`Self::by_cost`].
    fn pump(&self) {
        let Some(me) = self.me.upgrade() else {
            return;
        };
        let now = Instant::now();
        // Requests that left as they were granted: each lease's drop takes the state's
        // lock, so they are dropped once it is released.
        let mut left = Vec::new();
        {
            let mut state = self.state.lock();
            self.read_reuse(&mut state);
            loop {
                let chosen = match &self.config.affinity {
                    Some(config) => self.by_cost(&mut state, config, now),
                    None => self.in_turn(&mut state, now),
                };
                let Some(chosen) = chosen else {
                    break;
                };
                let Some(waiting) = state.lanes[chosen.lane].queue.remove(&chosen.ticket) else {
                    break;
                };
                state.waiting -= 1;
                let request = state.next_request;
                state.next_request += 1;
                // With affinity the worker is charged what it does not reuse, and the
                // index counts the prefix as being prefilled there.
                let placed = state
                    .affinity
                    .as_mut()
                    .filter(|_| waiting.prefix.is_some())
                    .map(|index| index.place(request, &waiting, chosen.position));
                let reuse = placed.map(|placed| (placed.hit, placed.longest));
                let hit = placed.map_or(0, |placed| placed.hit);
                let tokens = waiting.tokens.saturating_sub(hit);
                let root = waiting
                    .prefix
                    .as_ref()
                    .and_then(|p| p.chain.first().copied());
                if let (Some(config), Some(root)) = (&self.config.affinity, root) {
                    // Those of its prefix may now be best where it went.
                    affinity::ask_again(&mut state, root, config.scan);
                }
                // A request without tokens still takes a turn.
                state.clock = state.lanes[chosen.lane].served;
                state.lanes[chosen.lane].served += tokens.max(1) as u64;
                let worker = &waiting.candidates[chosen.position];
                // Counted before the next request is looked at.
                self.board.grant(
                    request,
                    instance(worker.as_ref()),
                    rank(worker.as_ref()),
                    tokens as u64,
                );
                worker.increment_load();
                if tokens > 0 {
                    worker.charge_prefill_tokens(tokens);
                }
                worker.increment_processed();
                let load = Load {
                    worker: worker.clone(),
                    tokens,
                    prefilling: true,
                    hit,
                    branch: chosen.branch,
                    key: None,
                    reported: false,
                    preload: chosen.branch == PRELOAD,
                };
                state.loads.insert(request, load);
                let waited = now.saturating_duration_since(waiting.since);
                if chosen.branch == PRELOAD {
                    let ahead = state.preloads.entry(worker.url().to_string()).or_default();
                    *ahead += 1;
                    MeshMetrics::set_pull_preload(worker.url(), *ahead);
                    MeshMetrics::record_pull_wait(PRELOAD, waited);
                } else {
                    MeshMetrics::record_pull_wait(chosen.kind, waited);
                }
                let mut lease = RouteLease::new(me.clone(), request).counting_load();
                // A rank that pulls counts a request by the reuse expected of it.
                if hit > 0 && chosen.kind == PULLED {
                    lease = lease.with_cached_tokens(hit.min(u32::MAX as usize) as u32);
                }
                let granted = Granted {
                    index: chosen.position,
                    branch: chosen.branch,
                    tokens,
                    reuse,
                    lease,
                };
                if let Err(granted) = waiting.grant.send(granted) {
                    left.push(granted);
                }
            }
            self.count(&state);
        }
        drop(left);
    }

    /// The lanes' lengths, for metrics.
    fn count(&self, state: &ModelState) {
        for (lane, name) in state.lanes.iter().zip(&self.lanes) {
            MeshMetrics::set_pull_queue(&self.name, name, lane.queue.len());
        }
    }

    /// Puts a request in the queue: its lane and ticket. None when the queue is full.
    fn enqueue(
        &self,
        tokens: usize,
        candidates: Vec<Arc<dyn Worker>>,
        prefix: Option<Prefix>,
    ) -> Option<(usize, u64, oneshot::Receiver<Granted>)> {
        let (grant, granted) = oneshot::channel();
        let lane = self.lane(tokens);
        let mut state = self.state.lock();
        if state.waiting >= self.config.queue_size {
            return None;
        }
        let ticket = state.next_ticket;
        state.next_ticket += 1;
        state.waiting += 1;
        let clock = state.clock;
        let into = &mut state.lanes[lane];
        if into.queue.is_empty() {
            into.served = into.served.max(clock);
        }
        let waiting = Waiting {
            tokens,
            since: Instant::now(),
            candidates,
            grant,
            prefix,
        };
        into.queue.insert(ticket, waiting);
        Some((lane, ticket, granted))
    }

    /// Looks again on behalf of the request `ticket`, if it is the oldest waiting.
    fn tick(&self, ticket: u64) {
        let oldest = self.state.lock().oldest();
        if oldest == Some(ticket) {
            self.pump();
        }
    }

    /// Whether the request `ticket` of `lane` is among those affinity looks at.
    fn looked_at(&self, lane: usize, ticket: u64) -> bool {
        let Some(config) = &self.config.affinity else {
            return false;
        };
        let state = self.state.lock();
        let before = state.lanes[lane].queue.range(..ticket);
        before.take(config.scan).count() < config.scan
    }

    /// What the waiting request's candidates hold of its prompt by their KV events now.
    fn set_device(&self, lane: usize, ticket: u64, device: Vec<Option<u32>>) {
        let mut state = self.state.lock();
        let waiting = state.lanes[lane].queue.get_mut(&ticket);
        if let Some(prefix) = waiting.and_then(|waiting| waiting.prefix.as_mut()) {
            if prefix.device.as_ref() != Some(&device) {
                *prefix = Prefix::new(prefix.chain.clone(), Some(device));
            }
        }
    }

    /// The request `ticket` of `lane` waits no longer.
    fn withdraw(&self, lane: usize, ticket: u64) {
        let was_first = {
            let mut state = self.state.lock();
            let queue = &mut state.lanes[lane].queue;
            let first = queue.keys().next().copied();
            if queue.remove(&ticket).is_none() {
                return;
            }
            state.waiting -= 1;
            self.count(&state);
            first == Some(ticket)
        };
        // The request behind it may have a rank the head did not.
        if was_first {
            self.pump();
        }
    }
}

/// Takes a request out of the queue when its selection ends, however it ends.
struct Withdraw<'a> {
    model: &'a Model,
    lane: usize,
    ticket: u64,
}

impl Drop for Withdraw<'_> {
    fn drop(&mut self) {
        self.model.withdraw(self.lane, self.ticket);
    }
}

impl RouteTracker for Model {
    fn prefill_complete(&self, request: u64) {
        {
            let mut state = self.state.lock();
            self.read_reuse(&mut state);
            if let Some(index) = &mut state.affinity {
                index.prefill_complete(request);
            }
            state.prefill_ended(request);
        }
        self.board.settle(request);
        self.pump();
    }

    fn released(&self, request: u64) {
        {
            let mut state = self.state.lock();
            self.read_reuse(&mut state);
            // The index hands what the request left unfinished to the requests that
            // waited for it on its rank, which compute it: each is charged what it
            // inherits.
            let index = state.affinity.as_mut();
            let debts = index.map_or_else(Vec::new, |index| index.release(request));
            state.leave(request);
            for debt in debts {
                if state.raise(debt.request, debt.extra, "inherited") {
                    self.board.raise(debt.request, debt.extra as u64);
                }
            }
        }
        self.board.release(request);
        self.pump();
    }

    fn sent(&self, request: u64, key: u64) {
        self.state.lock().sent(request, key);
        self.board.sent(request, key);
    }
}

/// The `pull` routing policy.
#[derive(Debug)]
pub struct PullPolicy {
    config: PullConfig,
    board: Arc<PullBoard>,
    models: Arc<DashMap<String, Arc<Model>>>,
    /// With affinity and `--kv-events`: each worker's device cache.
    kv_events: OnceLock<Arc<dyn PrefixMatchProvider>>,
}

impl PullPolicy {
    pub fn new(config: PullConfig) -> Self {
        let board = Arc::new(PullBoard::default());
        let models: Arc<DashMap<String, Arc<Model>>> = Arc::new(DashMap::new());
        let (figures, waiting) = (Arc::downgrade(&board), Arc::downgrade(&models));
        // A rank's new figures may let the head of any model's queue go.
        board.listen(Box::new(move || {
            if let Some(board) = figures.upgrade() {
                for (instance, rank, said, granted) in board.snapshot() {
                    let (want, backlog) = (said.tokens, said.backlog);
                    MeshMetrics::set_pull_rank(&instance, rank, want, granted, backlog);
                }
            }
            let Some(models) = waiting.upgrade() else {
                return;
            };
            let models: Vec<Arc<Model>> = models.iter().map(|model| model.clone()).collect();
            for model in models {
                model.pump();
            }
        }));
        Self {
            config,
            board,
            models,
            kv_events: OnceLock::new(),
        }
    }

    /// Takes each worker's device cache from the KV event index from now on, for
    /// affinity.
    pub(crate) fn set_kv_events(&self, provider: Arc<dyn PrefixMatchProvider>) {
        let _ = self.kv_events.set(provider);
    }

    /// Forgets a removed worker in every model's prefix index.
    pub(crate) fn remove_worker_by_url(&self, url: &str) {
        for model in self.models.iter() {
            if let Some(index) = &mut model.state.lock().affinity {
                index.remove_worker(url);
            }
        }
    }

    /// Where the Sessions of the instances this policy places on put their figures.
    pub(crate) fn board(&self) -> Arc<PullBoard> {
        self.board.clone()
    }

    fn model(&self, worker: &dyn Worker) -> Arc<Model> {
        let key = normalize_model_key(worker.model_id());
        if let Some(model) = self.models.get(key) {
            return model.clone();
        }
        self.models
            .entry(key.to_string())
            .or_insert_with(|| {
                let bounds = self.config.lanes.iter().map(u64::to_string);
                let lanes: Vec<String> = bounds.chain(["inf".to_string()]).collect();
                let reports = self.kv_events.get().cloned();
                if self.config.affinity.is_some() && reports.is_none() {
                    tracing::warn!(
                        model = key,
                        "pull: affinity without --kv-events counts on the router's own \
                         record alone: a prefix a rank evicted, or the store dropped, \
                         still counts as reused there"
                    );
                }
                Arc::new_cyclic(|me| Model {
                    name: key.to_string(),
                    config: self.config.clone(),
                    board: self.board.clone(),
                    state: Mutex::new(ModelState {
                        lanes: lanes.iter().map(|_| Lane::default()).collect(),
                        clock: 0,
                        waiting: 0,
                        next_ticket: 0,
                        loads: HashMap::new(),
                        next_request: 0,
                        cursor: 0,
                        affinity: self.config.affinity.as_ref().map(affinity::State::new),
                        keys: HashMap::new(),
                        reuse_generation: 0,
                        preloads: HashMap::new(),
                    }),
                    lanes,
                    reports: reports.filter(|_| self.config.affinity.is_some()),
                    me: me.clone(),
                })
            })
            .clone()
    }
}

impl Default for PullPolicy {
    fn default() -> Self {
        Self::new(PullConfig::default())
    }
}

#[async_trait]
impl LoadBalancingPolicy for PullPolicy {
    async fn select_with_decision(
        &self,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo<'_>,
    ) -> (Option<usize>, RouteDecision) {
        let (selected, decision, lease) = self.select_tracked(workers, info).await;
        // The caller does not follow the request: nothing counts it past its selection.
        drop(lease);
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
        // A request that came without tokens is charged by its text.
        let tokens = match (info.tokens, info.request_text) {
            (Some(tokens), _) => tokens.len(),
            (None, Some(text)) => text.len() / TEXT_BYTES_PER_TOKEN,
            (None, None) => 0,
        };
        // With affinity, what names the prompt's prefix: its tokens, unless it carries
        // media, which an engine keys its blocks by.
        let affinity = self.config.affinity.as_ref();
        let matchable = info.tokens.filter(|tokens| !tokens.is_empty());
        let matchable = matchable.filter(|_| affinity.is_some() && !info.carries_media);
        let provider = self.kv_events.get().zip(matchable);
        let prefix = affinity.map(|affinity| {
            let chain = matchable.map_or_else(
                || Arc::from([]),
                |tokens| chain_hashes(tokens, affinity.block_tokens),
            );
            let device = provider.map(|(provider, tokens)| provider.match_workers(tokens, workers));
            Prefix::new(chain, device)
        });
        let model = self.model(workers[healthy[0]].as_ref());
        let queued = model.enqueue(tokens, workers.to_vec(), prefix);
        let Some((lane, ticket, mut granted)) = queued else {
            return (None, RouteDecision::branch(QUEUE_FULL), None);
        };
        let _withdraw = Withdraw {
            model: &model,
            lane,
            ticket,
        };
        model.pump();

        let deadline = tokio::time::Instant::now() + self.config.queue_timeout;
        let mut tick = tokio::time::interval_at(tokio::time::Instant::now() + TICK, TICK);
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        let taken = loop {
            tokio::select! {
                biased;
                taken = &mut granted => break taken.ok(),
                _ = tokio::time::sleep_until(deadline) => {
                    // No grant after this; one made meanwhile is taken.
                    granted.close();
                    break granted.try_recv().ok();
                }
                _ = tick.tick() => {
                    // The device caches change while it waits.
                    if let Some((provider, tokens)) = provider {
                        if model.looked_at(lane, ticket) {
                            let device = provider.match_workers(tokens, workers);
                            model.set_device(lane, ticket, device);
                        }
                    }
                    model.tick(ticket);
                }
            }
        };
        let Some(taken) = taken else {
            return (None, RouteDecision::branch(QUEUE_TIMEOUT), None);
        };
        if let Some((provider, tokens)) = provider {
            provider.on_routed(tokens, workers[taken.index].as_ref());
        }
        let ratio = |reused: usize| reused as f64 / tokens.max(1) as f64;
        let reuse = taken.reuse.filter(|_| matchable.is_some());
        let decision = RouteDecision {
            match_ratio: reuse.map(|(_, longest)| ratio(longest)),
            estimated_hit_ratio: reuse.map(|(hit, _)| ratio(hit)),
            prefill_tokens: Some(taken.tokens),
            ..RouteDecision::branch(taken.branch)
        };
        (Some(taken.index), decision, Some(taken.lease))
    }

    fn name(&self) -> &'static str {
        "pull"
    }

    fn wants_tokens(&self) -> bool {
        true
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}
