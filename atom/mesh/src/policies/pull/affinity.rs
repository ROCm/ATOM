//! `--pull-affinity`: a rank that has room takes, of the requests waiting, one whose
//! prefix it holds.
//!
//! Without it, the queue's head goes to the rank with the most room, wherever its prefix
//! is. Here every request looked at is given the rank where it would be computed
//! soonest:
//!
//! ```text
//! cost(request, rank) = ahead(rank) + (prompt_tokens - hit) + load_cost * loaded
//!
//! ahead  = the prefill the rank has not computed (what it says, with what was granted
//!          to it since), plus what the requests before this one wait to bring it
//! hit    = the prompt tokens the rank reuses: the prefix it holds or is prefilling,
//!          and what it loads of the rest from the store the workers share
//! loaded = of `hit`, what it loads
//! ```
//!
//! The reuse is `share_cache`'s ([`PrefixIndex`]): the policy's own record of the
//! requests it granted and, with `--kv-events`, each worker's device cache.
//!
//! A request whose best rank has room goes there. One whose best rank has none stays in
//! the queue, and counts in that rank's `ahead` for the requests behind it: they go to
//! another rank once enough waits for this one. The requests whose best rank holds
//! their prefix are looked at first: a request with no prefix anywhere loses nothing by
//! waiting a little longer, one moved off its prefix computes or loads it again.
//!
//! A request that waited `max_wait` goes by room alone, as without affinity.
//!
//! With `preload`, a request that has to load its prefix from the store does not wait
//! for its best rank's room: it is granted there at once, while the rank still has a
//! slot for it, so that the engine looks the prefix up and loads it while the request
//! waits in the rank's own queue for the steps ahead of it. In the router's queue
//! nothing loads for it: an engine starts a request's load when the request reaches it.
//! No more than `requests` such requests are ahead of a rank's prefill at a time.

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
    time::{Duration, Instant},
};

use super::{Chosen, Model, ModelState, Room, Waiting, PRELOAD, PULLED, WINDOW};
use crate::{
    core::Worker,
    policies::share_cache::{
        index::{Candidate, Credits, Debt, Placement, PrefixIndex, Slot},
        TierProfile,
    },
};

/// Branch of a request granted to the rank that holds its prefix.
pub(super) const HOLDER: &str = "holder";
/// Branch of a request granted to another rank that reuses part of it: from its own
/// device cache, or loaded from the store.
pub(super) const HIT: &str = "hit";
/// Branch of a request granted to a rank that reuses nothing of it.
pub(super) const COLD: &str = "cold";
/// Branch of a request that waited `max_wait` and went by room alone.
pub(super) const OVERDUE: &str = "overdue";

/// How long what the index said of a waiting request stands once the index changed.
const ASK_AGAIN: Duration = Duration::from_millis(100);

/// Configuration of `--pull-preload`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PreloadConfig {
    /// The fewest tokens a request loads from the store on its best rank to be granted
    /// there ahead of the rank's room. Default: 4096.
    pub min_tokens: usize,
    /// The requests so granted that a rank has not started to prefill, at most.
    /// Default: 4.
    pub requests: usize,
}

impl Default for PreloadConfig {
    fn default() -> Self {
        Self {
            min_tokens: 4096,
            requests: 4,
        }
    }
}

/// Configuration of `--pull-affinity`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AffinityConfig {
    /// What a token loaded from the store costs, in thousandths of a token computed.
    /// Default: 200.
    pub load_cost_permille: u64,
    /// The waiting requests looked at, per lane, oldest first. Default: 64.
    pub scan: usize,
    /// How long a request waits for the rank it is best on before it goes by room
    /// alone. Default: 1 s.
    pub max_wait: Duration,
    /// The store the workers share.
    pub tier: TierProfile,
    /// Tokens per block of the prefix index: the granularity of a hit. Default: 16.
    pub block_tokens: usize,
    /// Token budget of the prefix index. Default: 2^29.
    pub max_index_tokens: usize,
    /// With it, a request that loads its prefix from the store goes to its best rank
    /// ahead of the rank's room (`--pull-preload`). Default: none.
    pub preload: Option<PreloadConfig>,
}

impl Default for AffinityConfig {
    fn default() -> Self {
        Self {
            load_cost_permille: 200,
            scan: 64,
            max_wait: Duration::from_secs(1),
            tier: TierProfile::mooncake_store(256, 512),
            block_tokens: 16,
            max_index_tokens: 1 << 29,
            preload: None,
        }
    }
}

/// What a waiting prompt may reuse, and where.
pub(super) struct Prefix {
    /// The prompt's chained block hashes; empty when nothing names its prefix (no
    /// tokens, media).
    pub chain: Arc<[u64]>,
    /// Each candidate's device hit by its KV events; None without them.
    pub device: Option<Vec<Option<u32>>>,
    /// What the index last said; None to ask again.
    pub asked: Option<Asked>,
}

impl Prefix {
    pub(super) fn new(chain: Arc<[u64]>, device: Option<Vec<Option<u32>>>) -> Self {
        Self {
            chain,
            device,
            asked: None,
        }
    }
}

/// The index's answer for a waiting request.
pub(super) struct Asked {
    credits: Credits,
    /// [`State::version`] then.
    version: u64,
    at: Instant,
}

/// The prefix index of one model.
pub(super) struct State {
    index: PrefixIndex,
    slots: HashMap<String, Slot>,
    next_slot: Slot,
    /// Grows with every change of the index.
    version: u64,
}

impl State {
    pub(super) fn new(config: &AffinityConfig) -> Self {
        Self {
            index: PrefixIndex::new(config.block_tokens, config.tier, config.max_index_tokens),
            slots: HashMap::new(),
            next_slot: 0,
            version: 0,
        }
    }

    fn slot(&mut self, url: &str) -> Slot {
        if let Some(&slot) = self.slots.get(url) {
            return slot;
        }
        let slot = self.next_slot;
        self.next_slot += 1;
        self.slots.insert(url.to_string(), slot);
        slot
    }

    fn candidates(&mut self, waiting: &Waiting, prefix: &Prefix) -> Vec<Candidate> {
        let device = |position: usize| {
            let hits = prefix.device.as_ref()?;
            let hit = hits.get(position).copied().flatten()?;
            Some((hit as usize).min(waiting.tokens))
        };
        let workers = waiting.candidates.iter().enumerate();
        workers
            .map(|(position, worker)| Candidate {
                slot: self.slot(worker.url()),
                // The index places nothing by these.
                backlog: 0,
                requests: 0,
                device_hit: device(position),
            })
            .collect()
    }

    /// Asks the index what each candidate of `waiting` would reuse.
    fn ask(&mut self, waiting: &Waiting, prefix: &Prefix, now: Instant) -> Asked {
        let candidates = self.candidates(waiting, prefix);
        Asked {
            credits: self
                .index
                .credits(&prefix.chain, waiting.tokens, &candidates),
            version: self.version,
            at: now,
        }
    }

    /// Records the request `waiting` as granted to its candidate at `position`, which
    /// the index was asked about since it last changed.
    pub(super) fn place(&mut self, request: u64, waiting: &Waiting, position: usize) -> Placement {
        let prefix = waiting.prefix.as_ref().expect("a request with affinity");
        let asked = prefix.asked.as_ref().filter(|a| a.version == self.version);
        let asked = asked.expect("asked since the index changed");
        let candidates = self.candidates(waiting, prefix);
        self.version += 1;
        self.index.place(
            request,
            &prefix.chain,
            waiting.tokens,
            &candidates,
            &asked.credits,
            position,
        )
    }

    pub(super) fn prefill_complete(&mut self, request: u64) {
        self.version += 1;
        self.index.prefill_complete(request);
    }

    /// The request left; the requests that waited for a prefix it did not finish, with
    /// what each has to prefill more.
    pub(super) fn release(&mut self, request: u64) -> Vec<Debt> {
        self.version += 1;
        self.index.release(request)
    }

    /// The worker's rank reused `reused` prompt tokens of `request`: what the record
    /// counted on past that is stale ([`PrefixIndex::note_reuse`]). Whether any was.
    pub(super) fn note_reuse(&mut self, request: u64, reused: usize) -> bool {
        let stale = self.index.note_reuse(request, reused);
        if stale {
            self.version += 1;
        }
        stale
    }

    /// The workers the index knows, by URL.
    pub(super) fn workers(&self) -> impl Iterator<Item = &str> {
        self.slots.keys().map(String::as_str)
    }

    pub(super) fn remove_worker(&mut self, url: &str) {
        if let Some(slot) = self.slots.remove(url) {
            self.version += 1;
            self.index.remove_slot(slot);
        }
    }
}

/// A worker as a request may be granted to it.
struct Seat {
    /// The room it has for one more request.
    room: i64,
    /// The requests a rank that pulls can still hold.
    slots: i64,
    /// [`PULLED`] or [`WINDOW`].
    kind: &'static str,
    /// The prefill it has not computed; None when its instance pulls and says nothing.
    ahead: Option<u64>,
}

/// The candidate a request is best on.
struct Best {
    position: usize,
    room: i64,
    slots: i64,
    kind: &'static str,
    branch: &'static str,
    /// The prompt tokens it would prefill there.
    miss: u64,
    /// The prompt tokens it would load from the store there.
    loaded: usize,
}

impl Model {
    fn seat(&self, worker: &dyn Worker, now: Instant) -> Seat {
        let (instance, rank) = (super::instance(worker), super::rank(worker));
        match self.board.room(instance, rank, now) {
            Room::Open {
                tokens,
                requests,
                backlog,
            } => Seat {
                room: if requests > 0 { tokens } else { 0 },
                slots: requests,
                kind: PULLED,
                ahead: Some(backlog),
            },
            Room::Stale => Seat {
                room: 0,
                slots: 0,
                kind: PULLED,
                ahead: None,
            },
            Room::Unknown => {
                let held = worker.prefill_tokens() as u64;
                Seat {
                    room: self.config.fallback_window_tokens as i64 - held as i64,
                    slots: 0,
                    kind: WINDOW,
                    ahead: Some(held),
                }
            }
        }
    }

    /// The candidate of `waiting` with the least cost, `reserved` being what the
    /// requests before it wait to bring each worker. Of equal ones the prefix's holder,
    /// then the one with the most room.
    fn best(
        &self,
        waiting: &Waiting,
        config: &AffinityConfig,
        seats: &mut HashMap<String, Seat>,
        reserved: &HashMap<String, u64>,
        now: Instant,
    ) -> Option<Best> {
        let asked = waiting.prefix.as_ref()?.asked.as_ref()?;
        let mut best: Option<((u128, bool, i64), Best)> = None;
        for (position, worker) in waiting.candidates.iter().enumerate() {
            if !worker.is_available() {
                continue;
            }
            let url = worker.url();
            if !seats.contains_key(url) {
                seats.insert(url.to_string(), self.seat(worker.as_ref(), now));
            }
            let seat = &seats[url];
            let Some(ahead) = seat.ahead else {
                continue;
            };
            let (hit, loaded) = asked.credits.credits[position];
            let miss = waiting.tokens.saturating_sub(hit) as u64;
            let ahead = ahead + reserved.get(url).copied().unwrap_or(0);
            let cost = u128::from(ahead + miss) * 1000
                + loaded as u128 * u128::from(config.load_cost_permille);
            let holds = hit > 0 && asked.credits.owner == Some(position);
            let key = (cost, !holds, -seat.room);
            if best.as_ref().is_none_or(|(least, _)| key < *least) {
                let branch = match (holds, hit > 0) {
                    (true, _) => HOLDER,
                    (false, true) => HIT,
                    (false, false) => COLD,
                };
                let found = Best {
                    position,
                    room: seat.room,
                    slots: seat.slots,
                    kind: seat.kind,
                    branch,
                    miss,
                    loaded,
                };
                best = Some((key, found));
            }
        }
        best.map(|(_, best)| best)
    }

    /// The waiting request to grant next, and where, on what the index last said of
    /// each request looked at.
    fn decide(
        &self,
        state: &mut ModelState,
        config: &AffinityConfig,
        scanned: &[(usize, u64)],
        now: Instant,
    ) -> Option<Chosen> {
        let ModelState {
            lanes,
            cursor,
            preloads,
            ..
        } = state;
        // Those that waited long enough go by room alone.
        for &(lane, ticket) in scanned {
            let waiting = &lanes[lane].queue[&ticket];
            if now.saturating_duration_since(waiting.since) < config.max_wait {
                continue;
            }
            if let Some((position, kind)) = self.choose(waiting, cursor, now) {
                return Some(Chosen {
                    lane,
                    ticket,
                    position,
                    kind,
                    branch: OVERDUE,
                });
            }
        }
        let mut seats = HashMap::new();
        let mut reserved: HashMap<String, u64> = HashMap::new();
        let mut settled = HashSet::new();
        // First the requests that are best on the rank that holds their prefix.
        for holders in [true, false] {
            for &(lane, ticket) in scanned {
                if settled.contains(&(lane, ticket)) {
                    continue;
                }
                let waiting = &lanes[lane].queue[&ticket];
                let Some(best) = self.best(waiting, config, &mut seats, &reserved, now) else {
                    continue;
                };
                if holders && best.branch != HOLDER {
                    continue;
                }
                settled.insert((lane, ticket));
                if best.room > 0 {
                    return Some(Chosen {
                        lane,
                        ticket,
                        position: best.position,
                        kind: best.kind,
                        branch: best.branch,
                    });
                }
                let url = waiting.candidates[best.position].url();
                // A rank that pulls and still has a slot takes it ahead of its room,
                // to load its prefix while it waits there.
                let ahead_of_room = config.preload.is_some_and(|preload| {
                    best.kind == PULLED
                        && best.slots > 0
                        && best.loaded >= preload.min_tokens.max(1)
                        && preloads.get(url).copied().unwrap_or(0) < preload.requests
                });
                if ahead_of_room {
                    return Some(Chosen {
                        lane,
                        ticket,
                        position: best.position,
                        kind: best.kind,
                        branch: PRELOAD,
                    });
                }
                // It waits for that rank: the requests behind it count it there.
                *reserved.entry(url.to_string()).or_default() += best.miss;
            }
        }
        None
    }

    /// The waiting request to grant next, and where: [`Self::decide`], on an answer of
    /// the index for the chosen request that is not older than the index.
    pub(super) fn by_cost(
        &self,
        state: &mut ModelState,
        config: &AffinityConfig,
        now: Instant,
    ) -> Option<Chosen> {
        // In the lanes' turn, the oldest requests of each.
        let scanned: Vec<(usize, u64)> = state
            .turns()
            .into_iter()
            .flat_map(|lane| {
                let tickets = state.lanes[lane].queue.keys().take(config.scan.max(1));
                tickets.map(move |&ticket| (lane, ticket))
            })
            .collect();
        {
            let ModelState {
                lanes, affinity, ..
            } = &mut *state;
            let index = affinity.as_mut()?;
            for &(lane, ticket) in &scanned {
                let waiting = lanes[lane].queue.get_mut(&ticket)?;
                let prefix = waiting.prefix.as_ref()?;
                let due = prefix.asked.as_ref().is_none_or(|asked| {
                    asked.version != index.version
                        && now.saturating_duration_since(asked.at) >= ASK_AGAIN
                });
                if due {
                    let asked = index.ask(waiting, prefix, now);
                    waiting.prefix.as_mut()?.asked = Some(asked);
                }
            }
        }
        // Every pass asks again for the request it chose, so there are no more passes
        // than requests looked at.
        loop {
            let chosen = self.decide(state, config, &scanned, now)?;
            let ModelState {
                lanes, affinity, ..
            } = &mut *state;
            let index = affinity.as_mut()?;
            let waiting = lanes[chosen.lane].queue.get_mut(&chosen.ticket)?;
            let prefix = waiting.prefix.as_ref()?;
            let current = |asked: &Asked| asked.version == index.version;
            if prefix.asked.as_ref().is_some_and(current) {
                return Some(chosen);
            }
            let asked = index.ask(waiting, prefix, now);
            waiting.prefix.as_mut()?.asked = Some(asked);
        }
    }
}

/// Has the index asked again about the requests looked at whose prompts start as
/// `root` does: a request of that prefix was just granted.
pub(super) fn ask_again(state: &mut ModelState, root: u64, scan: usize) {
    for lane in &mut state.lanes {
        for waiting in lane.queue.values_mut().take(scan.max(1)) {
            if let Some(prefix) = &mut waiting.prefix {
                if prefix.chain.first() == Some(&root) {
                    prefix.asked = None;
                }
            }
        }
    }
}
