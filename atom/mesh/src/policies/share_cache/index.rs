//! The prefix index of `share_cache`: which worker holds, or is computing, which prefix.
//!
//! A port of the index and the work placement of ATOM's `share_cache` DP routing
//! (`atom/model_engine/dp_routing/prefix_spread.py`, `PrefixSpreadRouter.select_work` and
//! the request lifecycle around it), kept the same decision for decision
//! (`tests/fixtures/share_cache/parity.json` records ATOM's router, and the tests replay it
//! against this one).
//! Where ATOM routes between the DP ranks of one engine, a slot here is any worker
//! (`url@rank`) of a model.
//!
//! A prompt is a chain of block hashes, each naming the whole prefix up to its block. The
//! index is a radix tree of those chains: an edge is a run of consecutive hashes, with the
//! slots that hold it. A holder is confirmed (a request finished prefilling it there) or
//! pending (the request named is still prefilling it). A pending holder credits only its
//! own slot, whose later requests reuse the prefix from the device cache once it is
//! computed; a confirmed one also stands for a copy in the shared store, which any slot
//! can load.
//!
//! No locking and no I/O: the policy holds one lock around every call.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    sync::Arc,
};

/// A worker (`url@rank`) of the index's model.
pub(crate) type Slot = u32;
/// A placed request, until it is released.
pub(crate) type RequestId = u64;
type EdgeId = u64;

/// What the store the workers share offers a placement: ATOM's `OffloadTierProfile`,
/// with the load arithmetic of `atom/kv_transfer/offload/load_math.py`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TierProfile {
    /// A worker loads a prefix another worker computed from the store.
    pub loads: bool,
    /// The fewest tokens an engine loads rather than recomputes.
    pub min_load_tokens: usize,
    /// The store's transfer granularity, at least 1.
    pub chunk_tokens: usize,
    /// A load starts at the chunk boundary below the device hit, reloading its tail
    /// (Mooncake Store).
    pub lowers_hbm_hit_to_chunk: bool,
}

impl TierProfile {
    /// Workers that share no store: a prefix is reused only where it was computed.
    pub const NONE: Self = Self {
        loads: false,
        min_load_tokens: 0,
        chunk_tokens: 1,
        lowers_hbm_hit_to_chunk: false,
    };

    /// A Mooncake Store of `chunk_tokens` chunks.
    pub fn mooncake_store(chunk_tokens: usize, min_load_tokens: usize) -> Self {
        Self {
            loads: chunk_tokens > 0,
            min_load_tokens,
            chunk_tokens: chunk_tokens.max(1),
            lowers_hbm_hit_to_chunk: true,
        }
    }

    fn chunk_floor(&self, tokens: usize) -> usize {
        tokens / self.chunk_tokens * self.chunk_tokens
    }

    /// Tokens a worker with `local` cached tokens loads from a store hit of `hit` tokens;
    /// 0 when the load is under the minimum.
    pub fn loadable_tokens(&self, local: usize, hit: usize, prompt_tokens: usize) -> usize {
        if !self.loads {
            return 0;
        }
        let local = if self.lowers_hbm_hit_to_chunk {
            self.chunk_floor(local)
        } else {
            local
        };
        // A hit covering the whole prompt leaves nothing to compute, so it steps back one
        // token before it floors to a chunk.
        let hit = if hit == prompt_tokens {
            hit.saturating_sub(1)
        } else {
            hit
        };
        let loadable = self.chunk_floor(hit);
        // A load starts on a chunk boundary: the tokens up to it are recomputed first.
        let start = local.div_ceil(self.chunk_tokens) * self.chunk_tokens;
        match loadable.checked_sub(start) {
            Some(moved) if moved > 0 && moved >= self.min_load_tokens => moved,
            _ => 0,
        }
    }

    /// The reusable extent, without counting a reloaded device tail twice.
    pub fn credited_tokens(&self, local: usize, loaded: usize) -> usize {
        if loaded > 0 && self.lowers_hbm_hit_to_chunk {
            local.max(self.chunk_floor(local) + loaded)
        } else {
            local + loaded
        }
    }
}

/// One candidate of a placement.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Candidate {
    pub slot: Slot,
    /// Prefill tokens queued on the worker.
    pub backlog: u64,
    /// Requests in flight on the worker.
    pub requests: u64,
    /// The prompt's leading tokens the worker's device cache holds, as its KV events
    /// show; None when the worker has none indexed, and the index's own record stands.
    pub device_hit: Option<usize>,
}

/// How a placement found its prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Outcome {
    /// On the worker that holds the prefix, part of it still being prefilled there.
    SourceRank,
    /// On a prefix its worker holds or loads from the store.
    Hit,
    /// Without a known prefix.
    Cold,
}

impl Outcome {
    pub(crate) fn branch(self) -> &'static str {
        match self {
            Outcome::SourceRank => "source_rank",
            Outcome::Hit => "hit",
            Outcome::Cold => "cold",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Placement {
    /// The selected candidate's position among the candidates.
    pub position: usize,
    pub outcome: Outcome,
    /// Prompt tokens the worker reuses: its device hit and what it loads.
    pub hit: usize,
    /// Of `hit`, the tokens it loads from the store.
    pub loaded: usize,
    /// The longest reuse any candidate offered.
    pub longest: usize,
}

/// What each candidate of a placement would reuse of a prompt ([`PrefixIndex::credits`]).
#[derive(Debug, Clone)]
pub(crate) struct Credits {
    /// Per candidate: the prompt tokens it reuses and, of those, the ones it loads from
    /// the store.
    pub credits: Vec<(usize, usize)>,
    /// The position of the candidate that holds the prefix, if one does.
    pub owner: Option<usize>,
    /// The prompt's edges in the index and the store's hit, as they were when asked.
    path: Vec<(EdgeId, usize)>,
    in_tier: usize,
}

/// A request that inherited the unfinished prefix of one that left before prefilling it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Debt {
    pub request: RequestId,
    /// Prompt tokens it has to prefill on top of what it was charged.
    pub extra: usize,
    /// The reuse it keeps.
    pub retained: usize,
}

/// The rule that picks a candidate: `(backlog, requests, cost, owner, loads)` to a
/// position, each slice in the candidates' order.
pub(crate) type Choose<'a> =
    &'a mut dyn FnMut(&[u64], &[u64], &[usize], Option<usize>, &[usize]) -> usize;

/// ATOM's `SharedWorkPlacement`: the least `backlog + cost + request weight × requests`,
/// then the prefix's owner, then round-robin.
#[derive(Debug, Clone)]
pub(crate) struct SharedWork {
    pub request_token_equivalent: u64,
    pub cursor: usize,
}

impl SharedWork {
    pub(crate) fn choose(
        &mut self,
        backlog: &[u64],
        requests: &[u64],
        costs: &[usize],
        owner: Option<usize>,
    ) -> usize {
        let width = backlog.len();
        let cursor = self.cursor;
        self.cursor = self.cursor.wrapping_add(1);
        (0..width)
            .min_by_key(|&position| {
                let score = u128::from(backlog[position])
                    + costs[position] as u128
                    + u128::from(self.request_token_equivalent) * u128::from(requests[position]);
                let turn = (position + width - cursor % width) % width;
                (score, owner != Some(position), turn)
            })
            .unwrap_or(0)
    }
}

/// A compressed radix edge: consecutive chained block hashes and the slots that hold them.
#[derive(Debug)]
struct Edge {
    hashes: Vec<u64>,
    /// The block `hashes[0]` names.
    start: usize,
    parent: Option<EdgeId>,
    /// The first hash of the edge's chain.
    root_hash: u64,
    /// By the first hash of each child.
    children: HashMap<u64, EdgeId>,
    /// Slot and the request that produces the edge there (None once it is confirmed);
    /// the most recent last.
    holders: Vec<(Slot, Option<RequestId>)>,
    /// A confirmed holder stands for a copy in the store.
    remote_valid: bool,
    /// Its place in the eviction queue.
    evictable: Option<u64>,
}

impl Edge {
    fn end(&self) -> usize {
        self.start + self.hashes.len()
    }

    fn holder(&self, slot: Slot) -> Option<usize> {
        self.holders.iter().position(|holder| holder.0 == slot)
    }
}

#[derive(Debug, Clone)]
struct Placed {
    slot: Slot,
    chain: Arc<[u64]>,
    ordinal: u64,
}

/// Index-maintenance counters, cumulative.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Counters {
    /// Trims that found the index over its budget.
    pub over_budget: u64,
    /// A leaf shortened from its tail.
    pub tail_trim: u64,
    /// A whole leaf dropped by the budget.
    pub leaf_evict: u64,
    /// Trims that ended still over the budget: only pinned edges were left.
    pub trim_blocked: u64,
}

#[derive(Debug)]
pub(crate) struct PrefixIndex {
    block_tokens: usize,
    tier: TierProfile,
    /// Token budget of the unique edges; pinned edges may exceed it.
    cap_tokens: usize,
    edges: HashMap<EdgeId, Edge>,
    next_edge: EdgeId,
    roots: HashMap<u64, EdgeId>,
    /// Edges the budget may evict, the least recently used first.
    evictable: BTreeMap<u64, EdgeId>,
    next_stamp: u64,
    indexed_tokens: usize,
    /// The chain of each placed request whose prefill has not completed.
    requests: HashMap<RequestId, Placed>,
    /// By slot and chain root, those requests in placement order.
    active: HashMap<(Slot, u64), BTreeMap<u64, RequestId>>,
    next_ordinal: u64,
    /// The request producing an edge on a slot.
    pending: HashMap<(EdgeId, Slot), RequestId>,
    produced: HashMap<RequestId, BTreeSet<EdgeId>>,
    /// Requests still prefilling, with the reuse each was credited.
    in_flight: HashMap<RequestId, usize>,
    /// Of that reuse, what does not depend on a pending producer.
    independent_credit: HashMap<RequestId, usize>,
    /// Placements on an estimated prefix, until the reuse is reported.
    reuse_pending: HashMap<RequestId, (Arc<[u64]>, usize, Slot)>,
    counters: Counters,
}

impl PrefixIndex {
    pub(crate) fn new(block_tokens: usize, tier: TierProfile, cap_tokens: usize) -> Self {
        Self {
            block_tokens: block_tokens.max(1),
            tier,
            cap_tokens,
            edges: HashMap::new(),
            next_edge: 0,
            roots: HashMap::new(),
            evictable: BTreeMap::new(),
            next_stamp: 0,
            indexed_tokens: 0,
            requests: HashMap::new(),
            active: HashMap::new(),
            next_ordinal: 0,
            pending: HashMap::new(),
            produced: HashMap::new(),
            in_flight: HashMap::new(),
            independent_credit: HashMap::new(),
            reuse_pending: HashMap::new(),
            counters: Counters::default(),
        }
    }

    #[cfg(test)]
    pub(crate) fn indexed_tokens(&self) -> usize {
        self.indexed_tokens
    }

    #[cfg(test)]
    pub(crate) fn counters(&self) -> Counters {
        self.counters
    }

    /// Requests still prefilling.
    #[cfg(test)]
    pub(crate) fn in_flight(&self) -> usize {
        self.in_flight.len()
    }

    // -- request lifecycle ---------------------------------------------------------------

    /// Places a request on one of `candidates`: every candidate is credited its own
    /// device hit plus what the store can load of the rest, and `choose` picks among the
    /// costs. The request is in flight until [`Self::prefill_complete`] or
    /// [`Self::release`].
    pub(crate) fn select_work(
        &mut self,
        request: RequestId,
        chain: &Arc<[u64]>,
        prompt_tokens: usize,
        candidates: &[Candidate],
        choose: Choose<'_>,
    ) -> Placement {
        let credits = self.credits(chain, prompt_tokens, candidates);
        let costs: Vec<usize> = credits
            .credits
            .iter()
            .map(|&(hit, _)| prompt_tokens.saturating_sub(hit))
            .collect();
        let loads: Vec<usize> = credits.credits.iter().map(|&(_, loaded)| loaded).collect();
        let backlog: Vec<u64> = candidates.iter().map(|c| c.backlog).collect();
        let requests: Vec<u64> = candidates.iter().map(|c| c.requests).collect();
        let position = choose(&backlog, &requests, &costs, credits.owner, &loads)
            .min(candidates.len().saturating_sub(1));
        self.place(
            request,
            chain,
            prompt_tokens,
            candidates,
            &credits,
            position,
        )
    }

    /// What each of `candidates` would reuse of a prompt, and which of them holds its
    /// prefix: its own device hit plus what the store can load of the rest. Changes
    /// nothing.
    pub(crate) fn credits(
        &mut self,
        chain: &[u64],
        prompt_tokens: usize,
        candidates: &[Candidate],
    ) -> Credits {
        let path = self.path(chain, false, 0);
        let slots: Vec<Slot> = candidates.iter().map(|candidate| candidate.slot).collect();
        let (mut hits, mut owner) = self.slot_hits(&slots, &path);
        // The store is known to hold only what a request finished prefilling: a device
        // hit may be a prefix its worker is still computing.
        let in_tier = self.tier_hit(&path);
        // A worker's KV events are its device cache; the index's own record adds what
        // a request is still prefilling there.
        for candidate in candidates {
            let Some(device) = candidate.device_hit else {
                continue;
            };
            let own = hits.get(&candidate.slot).copied().unwrap_or(0);
            let confirmed = self.confirmed_hit(&path, candidate.slot);
            let local = if own > confirmed {
                own.max(device)
            } else {
                device
            };
            if local > 0 {
                hits.insert(candidate.slot, local);
            } else {
                hits.remove(&candidate.slot);
            }
        }
        if owner.is_some_and(|owner| !hits.contains_key(&owner)) {
            owner = None;
        }
        if owner.is_none() {
            owner = slots
                .iter()
                .filter_map(|slot| hits.get(slot).map(|&hit| (hit, *slot)))
                .reduce(|best, next| if next.0 > best.0 { next } else { best })
                .map(|(_, slot)| slot);
        }
        let credits = slots
            .iter()
            .map(|slot| self.credit(prompt_tokens, hits.get(slot).copied().unwrap_or(0), in_tier))
            .collect();
        Credits {
            credits,
            owner: owner.and_then(|owner| slots.iter().position(|&s| s == owner)),
            path,
            in_tier,
        }
    }

    /// Places a request on the candidate at `position`. `credits` is what
    /// [`Self::credits`] answered for the same chain, prompt and candidates, with no
    /// change of the index since. The request is in flight until
    /// [`Self::prefill_complete`] or [`Self::release`].
    pub(crate) fn place(
        &mut self,
        request: RequestId,
        chain: &Arc<[u64]>,
        prompt_tokens: usize,
        candidates: &[Candidate],
        credits: &Credits,
        position: usize,
    ) -> Placement {
        let (path, in_tier) = (&credits.path, credits.in_tier);
        let owner = credits.owner.map(|owner| candidates[owner].slot);
        let slot = candidates[position].slot;
        let (hit, loaded) = credits.credits[position];
        let independent = self.independent_hit(prompt_tokens, slot, hit, path, in_tier);
        self.record(request, chain, slot, hit, independent);
        if hit > 0 {
            self.reuse_pending
                .insert(request, (Arc::clone(chain), hit, slot));
        }
        let producing = path
            .iter()
            .any(|&(edge, _)| self.pending.contains_key(&(edge, slot)));
        let outcome = if hit > 0 && Some(slot) == owner && producing {
            Outcome::SourceRank
        } else if hit > 0 {
            Outcome::Hit
        } else {
            Outcome::Cold
        };
        self.in_flight.insert(request, hit);
        let longest = credits.credits.iter().map(|&(hit, _)| hit).max();
        Placement {
            position,
            outcome,
            hit,
            loaded,
            longest: longest.unwrap_or(0),
        }
    }

    /// The request completed its prefill: the entries it relied on are real.
    pub(crate) fn prefill_complete(&mut self, request: RequestId) {
        self.in_flight.remove(&request);
        let Some(placed) = self.remove_request(request) else {
            return;
        };
        let path = self.path(&placed.chain, false, 0);
        for &(id, _) in &path {
            let key = (id, placed.slot);
            let Some(&producer) = self.pending.get(&key) else {
                // Already-confirmed reuse did not rely on this edge.
                continue;
            };
            let arrived_later = self
                .requests
                .get(&producer)
                .is_none_or(|entry| entry.ordinal > placed.ordinal);
            if producer != request && arrived_later {
                continue;
            }
            self.pending.remove(&key);
            if let Some(produced) = self.produced.get_mut(&producer) {
                produced.remove(&id);
                if produced.is_empty() {
                    self.produced.remove(&producer);
                }
            }
            let Some(edge) = self.edges.get_mut(&id) else {
                continue;
            };
            edge.remote_valid = true;
            if let Some(position) = edge.holder(placed.slot) {
                // Confirmed history keeps no request id.
                edge.holders.remove(position);
                edge.holders.push((placed.slot, None));
                self.refresh_evictable(id);
            }
        }
        // Deepest first: a merge drops only the edge it is called on.
        for &(id, _) in path.iter().rev() {
            self.merge_into_child(id);
        }
        self.trim_history();
    }

    /// Releases a request. One that never completed its prefill hands its unfinished
    /// prefix to the requests waiting for it on its slot, each of which is returned with
    /// the reuse it loses.
    pub(crate) fn release(&mut self, request: RequestId) -> Vec<Debt> {
        self.reuse_pending.remove(&request);
        if self.in_flight.remove(&request).is_none() {
            self.prefill_complete(request);
            return Vec::new();
        }
        self.left_unprefilled(request)
    }

    /// Corrects the index after a worker reports that it reused only `reused` tokens of a
    /// placement's estimate: confirmed history past the actual reuse is stale. A replay
    /// can back off one block without a miss, and a prefix a request is still producing
    /// is never invalidated. Returns whether anything was stale.
    ///
    /// The policy calls it with what the worker's rank reports when the request's
    /// prefill starts (`ATOM_KV_EVENTS_REUSE`).
    pub(crate) fn note_reuse(&mut self, request: RequestId, reused: usize) -> bool {
        let Some((chain, credit, slot)) = self.reuse_pending.remove(&request) else {
            return false;
        };
        let hbs = self.block_tokens;
        let threshold = reused + hbs;
        if threshold >= credit || self.path(&chain, false, 0).is_empty() {
            return false;
        }
        self.path(&chain, true, credit / hbs);
        let path = self.path(&chain, true, threshold / hbs);
        let producing = self.in_flight.contains_key(&request);
        let mut affected = Vec::new();
        for &(id, end) in &path {
            if end <= threshold || end > credit {
                continue;
            }
            let Some(edge) = self.edges.get(&id) else {
                continue;
            };
            let confirmed: Vec<Slot> = edge
                .holders
                .iter()
                .map(|holder| holder.0)
                .filter(|&holder| !self.pending.contains_key(&(id, holder)))
                .collect();
            if confirmed.is_empty() {
                continue;
            }
            // The target's miss does not invalidate another slot's device cache: only
            // its own confirmed holder and the store hint are unsupported.
            let held = confirmed.contains(&slot);
            let changed = edge.remote_valid || held;
            let Some(edge) = self.edges.get_mut(&id) else {
                continue;
            };
            edge.remote_valid = false;
            if held {
                edge.holders.retain(|holder| holder.0 != slot);
            }
            if !changed {
                continue;
            }
            if producing && !self.pending.contains_key(&(id, slot)) {
                edge.holders.retain(|holder| holder.0 != slot);
                edge.holders.push((slot, Some(request)));
                self.pending.insert((id, slot), request);
                self.produced.entry(request).or_default().insert(id);
            }
            affected.push(id);
        }
        if affected.is_empty() {
            return false;
        }
        if producing {
            if let Some(credited) = self.in_flight.get_mut(&request) {
                *credited = (*credited).min(threshold);
            }
            let independent = self.independent_credit.entry(request).or_insert(0);
            *independent = (*independent).min(threshold);
        }
        self.prune_empty(affected.clone());
        for id in affected {
            self.refresh_evictable(id);
        }
        self.trim_history();
        true
    }

    /// Forgets a removed worker: what it held, and the requests placed on it.
    pub(crate) fn remove_slot(&mut self, slot: Slot) {
        let gone: Vec<RequestId> = self
            .requests
            .iter()
            .filter(|(_, placed)| placed.slot == slot)
            .map(|(&request, _)| request)
            .collect();
        for request in gone {
            self.remove_request(request);
            self.in_flight.remove(&request);
            self.produced.remove(&request);
            self.reuse_pending.remove(&request);
        }
        self.pending.retain(|&(_, holder), _| holder != slot);
        let held: Vec<EdgeId> = self
            .edges
            .iter()
            .filter(|(_, edge)| edge.holder(slot).is_some())
            .map(|(&id, _)| id)
            .collect();
        for &id in &held {
            if let Some(edge) = self.edges.get_mut(&id) {
                edge.holders.retain(|holder| holder.0 != slot);
            }
        }
        self.prune_empty(held.clone());
        for id in held {
            self.refresh_evictable(id);
        }
    }

    // -- placement -----------------------------------------------------------------------

    /// A slot's reuse and, of it, what it loads: its own hit plus the part of the
    /// store's copy the engine will load.
    fn credit(&self, prompt_tokens: usize, local: usize, in_tier: usize) -> (usize, usize) {
        if !self.tier.loads {
            return (local, 0);
        }
        let loaded = self.tier.loadable_tokens(local, in_tier, prompt_tokens);
        (self.tier.credited_tokens(local, loaded), loaded)
    }

    /// The part of `credit` that does not wait for a producer on the same slot: its
    /// confirmed local prefix and the load from a finished copy. An unfinished copy and
    /// a load under the minimum supply none.
    fn independent_hit(
        &self,
        prompt_tokens: usize,
        slot: Slot,
        credit: usize,
        path: &[(EdgeId, usize)],
        in_tier: usize,
    ) -> usize {
        let local = self.confirmed_hit(path, slot);
        if !self.tier.loads {
            return credit.min(local);
        }
        let loaded = self.tier.loadable_tokens(local, in_tier, prompt_tokens);
        credit.min(self.tier.credited_tokens(local, loaded))
    }

    /// The prefix `slot` holds confirmed, without any producer.
    fn confirmed_hit(&self, path: &[(EdgeId, usize)], slot: Slot) -> usize {
        self.continuous_local_path(path, &[slot], false)
            .last()
            .map_or(0, |&(_, hit, _)| hit)
    }

    /// The longest matching prefix with a finished holder on any slot.
    fn tier_hit(&self, path: &[(EdgeId, usize)]) -> usize {
        // A longer copy cannot skip a missing interval.
        let valid = path
            .iter()
            .take_while(|(id, _)| self.edges.get(id).is_some_and(|edge| edge.remote_valid));
        let valid: Vec<&(EdgeId, usize)> = valid.collect();
        for &&(id, hit) in valid.iter().rev() {
            let finished = self.edges[&id]
                .holders
                .iter()
                .any(|&(_, producer)| !self.is_in_flight(producer));
            if finished {
                return hit;
            }
        }
        0
    }

    /// The edges of `path` that `slots` hold without a gap, with the slots that hold each
    /// up to there. A local claim must cover every interval, shared ancestors included:
    /// placement may rely on an active producer, the credit that survives a cancellation
    /// may not.
    fn continuous_local_path(
        &self,
        path: &[(EdgeId, usize)],
        slots: &[Slot],
        include_pending: bool,
    ) -> Vec<(EdgeId, usize, Vec<Slot>)> {
        let mut continuous = slots.to_vec();
        let mut local_path = Vec::new();
        for &(id, hit) in path {
            let Some(edge) = self.edges.get(&id) else {
                break;
            };
            continuous = edge
                .holders
                .iter()
                .filter(|&&(slot, producer)| {
                    let pending = self.pending.contains_key(&(id, slot));
                    let flying = self.is_in_flight(producer);
                    continuous.contains(&slot)
                        && if include_pending {
                            !pending || flying
                        } else {
                            !pending && !flying
                        }
                })
                .map(|holder| holder.0)
                .collect();
            if continuous.is_empty() {
                break;
            }
            local_path.push((id, hit, continuous.clone()));
        }
        local_path
    }

    /// The longest prefix each of `slots` holds, pending producers on the same slot
    /// included, and the owner: the most recent holder of the deepest edge. Another
    /// slot's unfinished producer supplies no local hit, and a deeper claim cannot skip a
    /// missing ancestor.
    fn slot_hits(
        &self,
        slots: &[Slot],
        path: &[(EdgeId, usize)],
    ) -> (HashMap<Slot, usize>, Option<Slot>) {
        let mut hits = HashMap::new();
        let mut owner = None;
        let local_path = self.continuous_local_path(path, slots, true);
        for (id, hit, continuous) in local_path.iter().rev() {
            for &(slot, _) in self.edges[id].holders.iter().rev() {
                if !continuous.contains(&slot) || hits.contains_key(&slot) {
                    continue;
                }
                owner.get_or_insert(slot);
                hits.insert(slot, *hit);
            }
            if hits.len() == slots.len() {
                break;
            }
        }
        (hits, owner)
    }

    fn is_in_flight(&self, producer: Option<RequestId>) -> bool {
        producer.is_some_and(|request| self.in_flight.contains_key(&request))
    }

    // -- prefix index --------------------------------------------------------------------

    /// Walks the edges `hashes` follow, with the prompt tokens matched at the end of
    /// each. Equal hashes at an equal depth name equal prefixes, so the common prefix
    /// with an edge is binary-searched. With `create`, missing edges are added and an
    /// edge is split where the chain leaves it or at block `boundary`.
    fn path(&mut self, hashes: &[u64], create: bool, boundary: usize) -> Vec<(EdgeId, usize)> {
        let length = hashes.len();
        let mut path = Vec::new();
        let mut parent: Option<EdgeId> = None;
        let mut pos = 0;
        while pos < length {
            let found = match parent {
                None => self.roots.get(&hashes[pos]).copied(),
                Some(parent) => self
                    .edges
                    .get(&parent)
                    .and_then(|edge| edge.children.get(&hashes[pos]).copied()),
            };
            let mut id = match found {
                Some(id) => id,
                None if create => self.add_edge(hashes[pos..].to_vec(), pos, parent),
                None => break,
            };
            let Some(edge) = self.edges.get(&id) else {
                break;
            };
            let limit = edge.hashes.len().min(length - pos);
            let (mut lo, mut hi) = (0, limit);
            while lo < hi {
                let mid = (lo + hi).div_ceil(2);
                if edge.hashes[mid - 1] == hashes[pos + mid - 1] {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            let mut matched = lo;
            if matched == 0 {
                break;
            }
            let mut cut = matched;
            if create && pos < boundary && boundary < pos + cut {
                cut = boundary - pos;
            }
            if create && cut < edge.hashes.len() {
                id = self.split(id, cut);
                matched = cut;
            }
            path.push((id, (pos + matched) * self.block_tokens));
            if matched < self.edges[&id].hashes.len() {
                break;
            }
            pos += matched;
            parent = Some(id);
        }
        path
    }

    fn add_edge(&mut self, hashes: Vec<u64>, start: usize, parent: Option<EdgeId>) -> EdgeId {
        let id = self.next_edge;
        self.next_edge += 1;
        let first = hashes[0];
        let root_hash = parent
            .and_then(|parent| self.edges.get(&parent))
            .map_or(first, |parent| parent.root_hash);
        self.indexed_tokens += hashes.len() * self.block_tokens;
        self.edges.insert(
            id,
            Edge {
                hashes,
                start,
                parent,
                root_hash,
                children: HashMap::new(),
                holders: Vec::new(),
                remote_valid: true,
                evictable: None,
            },
        );
        self.adopt(parent, first, id);
        id
    }

    /// Names `child` under `parent`, or among the roots.
    fn adopt(&mut self, parent: Option<EdgeId>, first: u64, child: EdgeId) {
        match parent {
            None => {
                self.roots.insert(first, child);
            }
            Some(parent) => {
                if let Some(parent) = self.edges.get_mut(&parent) {
                    parent.children.insert(first, child);
                }
            }
        }
    }

    /// Splits the first `count` hashes of an edge into a new edge above it, which is
    /// returned. The split copies who holds the interval, not the requests relying on
    /// it: each request keeps one chain whatever the tree's depth.
    fn split(&mut self, id: EdgeId, count: usize) -> EdgeId {
        let prefix_id = self.next_edge;
        self.next_edge += 1;
        let Some(edge) = self.edges.get_mut(&id) else {
            return id;
        };
        let tail = edge.hashes.split_off(count);
        let head = std::mem::replace(&mut edge.hashes, tail);
        let prefix = Edge {
            hashes: head,
            start: edge.start,
            parent: edge.parent,
            root_hash: edge.root_hash,
            children: HashMap::from([(edge.hashes[0], id)]),
            holders: edge.holders.clone(),
            remote_valid: edge.remote_valid,
            evictable: None,
        };
        edge.start += count;
        edge.parent = Some(prefix_id);
        let (first, parent) = (prefix.hashes[0], prefix.parent);
        let slots: Vec<Slot> = prefix.holders.iter().map(|holder| holder.0).collect();
        self.edges.insert(prefix_id, prefix);
        self.adopt(parent, first, prefix_id);
        for slot in slots {
            if let Some(&producer) = self.pending.get(&(id, slot)) {
                self.pending.insert((prefix_id, slot), producer);
                self.produced.entry(producer).or_default().insert(prefix_id);
            }
        }
        prefix_id
    }

    /// Undoes a split once nothing tells the two halves apart: the edge has one child
    /// and both are held by the same slots in the same order with no producer. Without
    /// this a session whose prompt grows each turn adds an edge per turn.
    fn merge_into_child(&mut self, id: EdgeId) {
        let Some(edge) = self.edges.get(&id) else {
            return;
        };
        if edge.children.len() != 1 {
            return;
        }
        let Some(&child_id) = edge.children.values().next() else {
            return;
        };
        let Some(child) = self.edges.get(&child_id) else {
            return;
        };
        let produced = |slot: Slot| {
            self.pending.contains_key(&(id, slot)) || self.pending.contains_key(&(child_id, slot))
        };
        if edge.remote_valid != child.remote_valid
            || edge.holders != child.holders
            || edge.holders.iter().any(|holder| produced(holder.0))
        {
            return;
        }
        let Some(mut edge) = self.edges.remove(&id) else {
            return;
        };
        if let Some(stamp) = edge.evictable {
            self.evictable.remove(&stamp);
        }
        let Some(child) = self.edges.get_mut(&child_id) else {
            return;
        };
        edge.hashes.append(&mut child.hashes);
        child.hashes = edge.hashes;
        child.start = edge.start;
        child.parent = edge.parent;
        let first = child.hashes[0];
        self.adopt(edge.parent, first, child_id);
    }

    /// Records a request's chain on `slot`, split only where prefixes diverge and at
    /// `hit`. The request produces the intervals the slot does not hold; history cannot
    /// evict an interval a request is producing.
    fn record(
        &mut self,
        request: RequestId,
        chain: &Arc<[u64]>,
        slot: Slot,
        hit: usize,
        independent: usize,
    ) {
        let path = self.path(chain, true, hit / self.block_tokens);
        for &(id, end) in &path {
            let key = (id, slot);
            let reused = end <= hit;
            let pending = self.pending.contains_key(&key);
            let Some(edge) = self.edges.get(&id) else {
                continue;
            };
            let position = edge.holder(slot);
            let producer = position.and_then(|position| edge.holders[position].1);
            let flying = self.is_in_flight(producer);
            let Some(edge) = self.edges.get_mut(&id) else {
                continue;
            };
            if let Some(position) = position {
                if !pending && !flying {
                    // Confirmed history: the slot is its most recent holder again.
                    let holder = edge.holders.remove(position);
                    edge.holders.push(holder);
                    self.refresh_evictable(id);
                    continue;
                }
                if flying {
                    // A shared active interval is already pinned.
                    if position + 1 != edge.holders.len() {
                        let holder = edge.holders.remove(position);
                        edge.holders.push(holder);
                    }
                    continue;
                }
                edge.holders.remove(position);
            }
            let producer = match position {
                Some(_) if reused => producer,
                _ => Some(request),
            };
            edge.holders.push((slot, producer));
            if !pending && (position.is_none() || !reused) {
                self.pending.insert(key, request);
                self.produced.entry(request).or_default().insert(id);
            }
            self.refresh_evictable(id);
        }
        if !path.is_empty() {
            let ordinal = self.next_ordinal;
            self.next_ordinal += 1;
            self.requests.insert(
                request,
                Placed {
                    slot,
                    chain: Arc::clone(chain),
                    ordinal,
                },
            );
            self.independent_credit.insert(request, independent);
            self.active
                .entry((slot, chain[0]))
                .or_default()
                .insert(ordinal, request);
        }
        self.trim_history();
    }

    fn remove_request(&mut self, request: RequestId) -> Option<Placed> {
        let placed = self.requests.remove(&request);
        self.independent_credit.remove(&request);
        if let Some(placed) = &placed {
            let key = (placed.slot, placed.chain[0]);
            if let Some(active) = self.active.get_mut(&key) {
                active.remove(&placed.ordinal);
                if active.is_empty() {
                    self.active.remove(&key);
                }
            }
        }
        placed
    }

    /// Hands the intervals an unfinished producer leaves to the next request waiting for
    /// them on its slot, which loses the reuse it was credited for them, once.
    fn left_unprefilled(&mut self, request: RequestId) -> Vec<Debt> {
        let Some(placed) = self.remove_request(request) else {
            return Vec::new();
        };
        let slot = placed.slot;
        let edges = self.produced.remove(&request).unwrap_or_default();
        let mut charges: Vec<(RequestId, usize)> = Vec::new();
        for &id in &edges {
            let key = (id, slot);
            if self.pending.get(&key) != Some(&request) {
                continue;
            }
            let Some(edge) = self.edges.get(&id) else {
                continue;
            };
            let (end, start, root_hash) = (edge.end(), edge.start, edge.root_hash);
            let Some(&last) = edge.hashes.last() else {
                continue;
            };
            let successor = self.active.get(&(slot, root_hash)).and_then(|active| {
                active
                    .range(placed.ordinal + 1..)
                    .map(|(_, &waiting)| waiting)
                    .find(|waiting| {
                        self.in_flight.contains_key(waiting)
                            && self.requests.get(waiting).is_some_and(|entry| {
                                entry.chain.len() >= end && entry.chain[end - 1] == last
                            })
                    })
            });
            let Some(edge) = self.edges.get_mut(&id) else {
                continue;
            };
            match successor {
                Some(successor) => {
                    match edge.holder(slot) {
                        Some(position) => edge.holders[position].1 = Some(successor),
                        None => edge.holders.push((slot, Some(successor))),
                    }
                    self.pending.insert(key, successor);
                    self.produced.entry(successor).or_default().insert(id);
                    let credited = self.in_flight.get(&successor).copied().unwrap_or(0);
                    let independent = self
                        .independent_credit
                        .get(&successor)
                        .copied()
                        .unwrap_or(0);
                    let retained = credited.min((start * self.block_tokens).max(independent));
                    if retained < credited {
                        self.in_flight.insert(successor, retained);
                        match charges.iter_mut().find(|charge| charge.0 == successor) {
                            Some(charge) => charge.1 += credited - retained,
                            None => charges.push((successor, credited - retained)),
                        }
                    }
                }
                None => {
                    self.pending.remove(&key);
                    edge.holders.retain(|holder| holder.0 != slot);
                }
            }
            self.refresh_evictable(id);
        }
        self.prune_empty(edges.into_iter().collect());
        self.trim_history();
        charges
            .into_iter()
            .map(|(successor, extra)| Debt {
                request: successor,
                extra,
                retained: self.in_flight.get(&successor).copied().unwrap_or(0),
            })
            .collect()
    }

    /// Drops a leaf; an internal edge stays, to locate its descendants.
    fn drop_edge(&mut self, id: EdgeId) {
        let Some(edge) = self.edges.remove(&id) else {
            return;
        };
        let siblings = match edge.parent {
            None => Some(&mut self.roots),
            Some(parent) => self
                .edges
                .get_mut(&parent)
                .map(|parent| &mut parent.children),
        };
        if let Some(siblings) = siblings {
            if siblings.get(&edge.hashes[0]) == Some(&id) {
                siblings.remove(&edge.hashes[0]);
            }
        }
        if let Some(stamp) = edge.evictable {
            self.evictable.remove(&stamp);
        }
        self.indexed_tokens -= edge.hashes.len() * self.block_tokens;
        if let Some(parent) = edge.parent {
            self.refresh_evictable(parent);
        }
    }

    /// Queues an edge for eviction behind the others, unless it has children or a
    /// request is producing it.
    fn refresh_evictable(&mut self, id: EdgeId) {
        let Some(edge) = self.edges.get(&id) else {
            return;
        };
        let pinned = !edge.children.is_empty()
            || edge
                .holders
                .iter()
                .any(|holder| self.pending.contains_key(&(id, holder.0)));
        if let Some(stamp) = edge.evictable {
            self.evictable.remove(&stamp);
        }
        let stamp = (!pinned).then(|| {
            let stamp = self.next_stamp;
            self.next_stamp += 1;
            self.evictable.insert(stamp, id);
            stamp
        });
        if let Some(edge) = self.edges.get_mut(&id) {
            edge.evictable = stamp;
        }
    }

    /// Drops the edges among `edges` that nothing holds, and the ancestors that empties.
    fn prune_empty(&mut self, mut todo: Vec<EdgeId>) {
        while let Some(id) = todo.pop() {
            let Some(edge) = self.edges.get(&id) else {
                continue;
            };
            if edge.holders.is_empty() && edge.children.is_empty() {
                let parent = edge.parent;
                self.drop_edge(id);
                todo.extend(parent);
            }
        }
    }

    /// Brings the index back under its budget. A small overage shortens the oldest leaf
    /// from its tail (its head still names the owner) and queues it behind the others,
    /// so repeated small overages spread over many histories; a larger one drops the
    /// leaf whole.
    fn trim_history(&mut self) {
        if self.indexed_tokens <= self.cap_tokens {
            return;
        }
        self.counters.over_budget += 1;
        while self.indexed_tokens > self.cap_tokens {
            let Some((&stamp, &id)) = self.evictable.iter().next() else {
                break;
            };
            let Some(edge) = self.edges.get_mut(&id) else {
                self.evictable.remove(&stamp);
                continue;
            };
            let length = edge.hashes.len();
            let excess = (self.indexed_tokens - self.cap_tokens).div_ceil(self.block_tokens);
            if excess < length && excess <= (length / 8).max(1) {
                edge.hashes.truncate(length - excess);
                self.indexed_tokens -= excess * self.block_tokens;
                self.counters.tail_trim += 1;
                self.refresh_evictable(id);
            } else {
                self.counters.leaf_evict += 1;
                self.drop_edge(id);
            }
        }
        if self.indexed_tokens > self.cap_tokens {
            self.counters.trim_blocked += 1;
        }
    }
}
