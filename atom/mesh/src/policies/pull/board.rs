//! What each ATOM instance's Session says its ranks can take (engine_v1's `PrefillPull`),
//! and the requests the policy has granted against it.
//!
//! A rank's figures leave out the requests its instance had read when it took them
//! (`read_count`). The board takes off the rest: every request granted to the rank that
//! the instance had not read by then, whether it is still in the router, on the wire,
//! or was read since.

use std::{
    collections::{HashMap, VecDeque},
    sync::OnceLock,
    time::{Duration, Instant},
};

use parking_lot::Mutex;

/// How long a Session's figures stand; an instance sends them every second at least.
pub(crate) const FRESH: Duration = Duration::from_secs(5);

/// One rank's figures in a `PrefillPull`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RankRoom {
    /// Prefill tokens the rank can take before its next steps are full.
    pub tokens: u64,
    /// Requests its scheduler has room for.
    pub requests: u64,
    /// Prefill tokens it has not computed.
    pub backlog: u64,
}

/// What a rank can take now, as the policy reads it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Room {
    /// The instance has no Session that pulls: its ranks say nothing.
    Unknown,
    /// Its Session pulls, and has said nothing of the rank for [`FRESH`].
    Stale,
    /// The rank's last figures, less what was granted to it since. Negative once more
    /// was granted than it asked for.
    Open {
        tokens: i64,
        requests: i64,
        backlog: u64,
    },
}

/// The Session of one instance that pulls.
#[derive(Debug)]
struct Link {
    id: u64,
    /// RequestSpecs written on the Session so far.
    written: u64,
    /// The granted requests among them the instance had not read at its last figures,
    /// each with its place among the specs written (from 1), oldest first.
    unread: VecDeque<(u64, u64)>,
    ranks: HashMap<u32, RankRoom>,
    /// When the last figures came.
    read_at: Option<Instant>,
}

#[derive(Debug, Default)]
struct Instance {
    link: Option<Link>,
    /// Per rank (None: a worker that names none), what is granted to it that its
    /// figures do not count yet: tokens and requests.
    pending: HashMap<Option<u32>, (u64, u64)>,
}

/// A request granted to a rank.
#[derive(Debug)]
struct Grant {
    instance: String,
    rank: Option<u32>,
    tokens: u64,
    /// Whether it still counts in its rank's `pending`.
    pending: bool,
    key: Option<u64>,
}

#[derive(Debug, Default)]
struct State {
    instances: HashMap<String, Instance>,
    grants: HashMap<u64, Grant>,
    /// The granted requests by the key of the id each is sent under.
    keys: HashMap<u64, u64>,
    next_link: u64,
}

impl State {
    /// The request's grant stops counting against its rank.
    fn settle(&mut self, request: u64) {
        let Some(grant) = self.grants.get_mut(&request) else {
            return;
        };
        if !std::mem::replace(&mut grant.pending, false) {
            return;
        }
        let Some(instance) = self.instances.get_mut(&grant.instance) else {
            return;
        };
        if let Some((tokens, requests)) = instance.pending.get_mut(&grant.rank) {
            *tokens = tokens.saturating_sub(grant.tokens);
            *requests = requests.saturating_sub(1);
        }
    }
}

/// The figures of every instance whose Session pulls, and the grants against them.
#[derive(Default)]
pub struct PullBoard {
    state: Mutex<State>,
    /// Told when a rank's room may have grown: new figures, a Session opened or closed.
    listener: OnceLock<Box<dyn Fn() + Send + Sync>>,
}

impl std::fmt::Debug for PullBoard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PullBoard").finish_non_exhaustive()
    }
}

impl PullBoard {
    /// `listener` runs after every change that may let a waiting request go, on the
    /// thread that made it, with no lock of the board held.
    pub(crate) fn listen(&self, listener: Box<dyn Fn() + Send + Sync>) {
        let _ = self.listener.set(listener);
    }

    fn changed(&self) {
        if let Some(listener) = self.listener.get() {
            listener();
        }
    }

    /// A Session to `instance` that pulls has opened, in place of any before it; what
    /// names it in the calls that follow.
    pub(crate) fn opened(&self, instance: &str) -> u64 {
        let id = {
            let mut state = self.state.lock();
            state.next_link += 1;
            let id = state.next_link;
            let link = Link {
                id,
                written: 0,
                unread: VecDeque::new(),
                ranks: HashMap::new(),
                read_at: None,
            };
            state
                .instances
                .entry(instance.to_string())
                .or_default()
                .link = Some(link);
            id
        };
        self.changed();
        id
    }

    /// The Session `link` to `instance` has ended: its ranks say nothing from now on.
    pub(crate) fn closed(&self, instance: &str, link: u64) {
        {
            let mut state = self.state.lock();
            let Some(entry) = state.instances.get_mut(instance) else {
                return;
            };
            if entry.link.as_ref().is_none_or(|open| open.id != link) {
                return;
            }
            entry.link = None;
        }
        self.changed();
    }

    /// RequestSpecs were written on the Session, in this order, each sent under the id
    /// of its key.
    pub(crate) fn written(&self, instance: &str, link: u64, keys: impl IntoIterator<Item = u64>) {
        let mut state = self.state.lock();
        let State {
            instances,
            grants,
            keys: granted,
            ..
        } = &mut *state;
        let open = instances.get_mut(instance).and_then(|i| i.link.as_mut());
        let Some(open) = open.filter(|open| open.id == link) else {
            return;
        };
        for key in keys {
            open.written += 1;
            let Some(&request) = granted.get(&key) else {
                continue;
            };
            let pending = grants
                .get(&request)
                .is_some_and(|grant| grant.pending && grant.instance == instance);
            if pending {
                open.unread.push_back((open.written, request));
            }
        }
    }

    /// The Session's figures, taken when its instance had read `read_count` RequestSpecs
    /// on it: they count the requests among those, which stop counting here.
    pub(crate) fn read(
        &self,
        instance: &str,
        link: u64,
        read_count: u64,
        ranks: impl IntoIterator<Item = (u32, RankRoom)>,
        now: Instant,
    ) {
        {
            let mut state = self.state.lock();
            let open = state
                .instances
                .get_mut(instance)
                .and_then(|i| i.link.as_mut());
            let Some(open) = open.filter(|open| open.id == link) else {
                return;
            };
            open.ranks = ranks.into_iter().collect();
            open.read_at = Some(now);
            let mut counted = Vec::new();
            while let Some(&(place, request)) = open.unread.front() {
                if place > read_count {
                    break;
                }
                open.unread.pop_front();
                counted.push(request);
            }
            for request in counted {
                state.settle(request);
            }
        }
        self.changed();
    }

    /// What `rank` of `instance` can take; a worker that names no rank reads all of
    /// its instance's.
    pub(crate) fn room(&self, instance: &str, rank: Option<u32>, now: Instant) -> Room {
        let state = self.state.lock();
        let Some(entry) = state.instances.get(instance) else {
            return Room::Unknown;
        };
        let Some(open) = &entry.link else {
            return Room::Unknown;
        };
        let fresh = open
            .read_at
            .is_some_and(|at| now.saturating_duration_since(at) < FRESH);
        if !fresh {
            return Room::Stale;
        }
        let (said, granted) = match rank {
            Some(rank) => {
                let Some(said) = open.ranks.get(&rank) else {
                    return Room::Stale;
                };
                let granted = entry.pending.get(&Some(rank)).copied().unwrap_or_default();
                (*said, granted)
            }
            None => {
                let mut said = RankRoom::default();
                for room in open.ranks.values() {
                    said.tokens += room.tokens;
                    said.requests += room.requests;
                    said.backlog += room.backlog;
                }
                let granted = entry.pending.values().fold((0, 0), |sum, granted| {
                    (sum.0 + granted.0, sum.1 + granted.1)
                });
                (said, granted)
            }
        };
        Room::Open {
            tokens: said.tokens as i64 - granted.0 as i64,
            requests: said.requests as i64 - granted.1 as i64,
            backlog: said.backlog + granted.0,
        }
    }

    /// `request` is granted to `rank` of `instance`, `tokens` to prefill.
    pub(crate) fn grant(&self, request: u64, instance: &str, rank: Option<u32>, tokens: u64) {
        let mut state = self.state.lock();
        let entry = state.instances.entry(instance.to_string()).or_default();
        let pending = entry.pending.entry(rank).or_default();
        pending.0 += tokens;
        pending.1 += 1;
        let grant = Grant {
            instance: instance.to_string(),
            rank,
            tokens,
            pending: true,
            key: None,
        };
        state.grants.insert(request, grant);
    }

    /// `request` prefills `extra` tokens more than it was granted with: it counts that
    /// much more against its rank while the rank's figures do not count it.
    pub(crate) fn raise(&self, request: u64, extra: u64) {
        let mut state = self.state.lock();
        let State {
            instances, grants, ..
        } = &mut *state;
        let Some(grant) = grants.get_mut(&request).filter(|grant| grant.pending) else {
            return;
        };
        grant.tokens += extra;
        let instance = instances.get_mut(&grant.instance);
        if let Some((tokens, _)) = instance.and_then(|i| i.pending.get_mut(&grant.rank)) {
            *tokens += extra;
        }
    }

    /// `request` is about to be sent under the id of `key`.
    pub(crate) fn sent(&self, request: u64, key: u64) {
        let mut state = self.state.lock();
        let Some(grant) = state.grants.get_mut(&request) else {
            return;
        };
        if grant.key.is_none() {
            grant.key = Some(key);
            state.keys.insert(key, request);
        }
    }

    /// `request`'s prefill ended: its rank counts it no longer, whatever its figures say.
    pub(crate) fn settle(&self, request: u64) {
        self.state.lock().settle(request);
    }

    /// `request` left its rank.
    pub(crate) fn release(&self, request: u64) {
        let mut state = self.state.lock();
        state.settle(request);
        let Some(grant) = state.grants.remove(&request) else {
            return;
        };
        if let Some(key) = grant.key {
            if state.keys.get(&key) == Some(&request) {
                state.keys.remove(&key);
            }
        }
        // An instance with neither a Session nor a grant is one that left.
        let idle = |entry: &Instance| {
            entry.link.is_none() && entry.pending.values().all(|granted| granted.1 == 0)
        };
        if state.instances.get(&grant.instance).is_some_and(idle) {
            state.instances.remove(&grant.instance);
        }
    }

    /// Each rank's figures as last read, with what is granted on top, for metrics:
    /// (instance, rank, figures, granted tokens).
    pub(crate) fn snapshot(&self) -> Vec<(String, u32, RankRoom, u64)> {
        let state = self.state.lock();
        let mut ranks = Vec::new();
        for (url, entry) in &state.instances {
            let Some(open) = &entry.link else {
                continue;
            };
            for (&rank, &said) in &open.ranks {
                let granted = entry
                    .pending
                    .get(&Some(rank))
                    .map_or(0, |granted| granted.0);
                ranks.push((url.clone(), rank, said, granted));
            }
        }
        ranks
    }
}

/// The Session's end of the board: one Session to one instance.
#[derive(Debug, Clone)]
pub struct PullLink {
    board: std::sync::Arc<PullBoard>,
    instance: String,
    id: u64,
}

impl PullLink {
    /// Opens `instance`'s Session on `board`.
    pub(crate) fn open(board: std::sync::Arc<PullBoard>, instance: &str) -> Self {
        let id = board.opened(instance);
        Self {
            board,
            instance: instance.to_string(),
            id,
        }
    }

    /// See [`PullBoard::written`].
    pub(crate) fn written(&self, keys: impl IntoIterator<Item = u64>) {
        self.board.written(&self.instance, self.id, keys);
    }

    /// See [`PullBoard::read`].
    pub(crate) fn read(&self, read_count: u64, ranks: impl IntoIterator<Item = (u32, RankRoom)>) {
        let now = Instant::now();
        self.board
            .read(&self.instance, self.id, read_count, ranks, now);
    }

    /// See [`PullBoard::closed`].
    pub(crate) fn closed(&self) {
        self.board.closed(&self.instance, self.id);
    }
}
