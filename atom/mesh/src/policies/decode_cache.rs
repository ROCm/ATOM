//! `dp_session`'s model of each decode rank's prefix cache, an LRU of prefix-chained prompt units
//! in ATOM's BlockPool order fed only by this router's placements, and the cost it places by.

use std::collections::{BTreeMap, HashMap};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};
use std::time::Instant;

use dashmap::DashMap;
use parking_lot::Mutex;
use rand::seq::IndexedRandom;
use tracing::{info, warn};

use crate::atom_engine::hash_chain::block_hashes;
use crate::config::DpSessionCacheConfig;
use crate::core::{steps::worker::local::MAX_POOL_TOKENS_LABEL, Worker};
use crate::observability::metrics::MeshMetrics;

/// Units are xxh64 chain hashes already, so a map keys them as they are.
#[derive(Default)]
struct UnitHasher(u64);

impl Hasher for UnitHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = self.0.rotate_left(8) ^ u64::from(byte);
        }
    }

    fn write_u64(&mut self, unit: u64) {
        self.0 = unit;
    }
}

type UnitMap<V> = HashMap<u64, V, BuildHasherDefault<UnitHasher>>;

/// Free units a claim took (reclaimed or evicted), each with its place in `free` and when it
/// was freed, so a claim never sent puts them back as they were.
type Taken = Vec<(u64, u64, Instant)>;

/// The full `unit_tokens`-token units of `tokens`, each its prefix-chained hash.
pub(crate) fn prompt_units(tokens: &[u32], unit_tokens: usize) -> Arc<[u64]> {
    let hashes = block_hashes(tokens, unit_tokens);
    let (units, _) = hashes.as_chunks::<8>();
    units
        .iter()
        .map(|bytes| u64::from_le_bytes(*bytes))
        .collect()
}

/// One rank's modelled cache, in units.
struct RankLru {
    capacity: usize,
    /// Units in-flight requests hold, with how many hold each and whether the rank caches
    /// the unit whatever they do: it was cached before, or a sent request holds it.
    held: UnitMap<(u32, bool)>,
    /// Freed units still cached, with their place in `free`.
    free_of: UnitMap<u64>,
    /// Freed units by the order they were freed in: the first is evicted next.
    free: BTreeMap<u64, (u64, Instant)>,
    next_seq: u64,
    /// Never-used units; below zero, claims hold more units than the rank has.
    vacant: isize,
    /// Units of sent claims since the rank was (re)set: trusted once it reaches the capacity.
    claimed_total: u64,
    /// Bumped by a reset, so a claim from before it releases nothing.
    epoch: u64,
    /// The worker this rank models: another one at its place is a re-registered instance.
    owner: Option<Weak<dyn Worker>>,
}

impl RankLru {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            held: UnitMap::default(),
            free_of: UnitMap::default(),
            free: BTreeMap::new(),
            next_seq: 0,
            vacant: capacity as isize,
            claimed_total: 0,
            epoch: 0,
            owner: None,
        }
    }

    /// The leading units of `units` the rank caches, held or free.
    fn held_prefix(&self, units: &[u64]) -> usize {
        units
            .iter()
            .take_while(|unit| self.held.contains_key(unit) || self.free_of.contains_key(unit))
            .count()
    }

    /// Evicts up to `count` free units from the front into `taken`; returns how many it
    /// could not.
    fn evict(&mut self, count: usize, taken: &mut Taken) -> usize {
        for left in (1..=count).rev() {
            let Some((seq, (unit, freed))) = self.free.pop_first() else {
                return left;
            };
            self.free_of.remove(&unit);
            taken.push((seq, unit, freed));
        }
        0
    }

    /// Holds `units` for a request, recording the free units it takes in `taken`; false when
    /// the claim over-committed the rank past its capacity and reset it.
    fn claim(&mut self, units: &[u64], taken: &mut Taken) -> bool {
        let mut new = 0;
        for &unit in units {
            if let Some((count, _)) = self.held.get_mut(&unit) {
                *count += 1;
                continue;
            }
            let cached = match self.free_of.remove(&unit) {
                Some(seq) => self.free.remove(&seq).is_some_and(|(_, freed)| {
                    taken.push((seq, unit, freed));
                    true
                }),
                None => {
                    new += 1;
                    false
                }
            };
            self.held.insert(unit, (1, cached));
        }
        let take = new.min(self.vacant.max(0) as usize);
        self.vacant -= take as isize;
        let short = self.evict(new - take, taken);
        self.vacant -= short as isize;
        if self.vacant < -(self.capacity as isize) {
            self.reset();
            return false;
        }
        true
    }

    /// `units` of a claim were sent: the rank caches them from now on.
    fn sent(&mut self, units: &[u64]) {
        self.claimed_total += units.len() as u64;
        for unit in units {
            if let Some((_, cached)) = self.held.get_mut(unit) {
                *cached = true;
            }
        }
    }

    /// Frees `units` of an ended request, last unit first, so its tail is evicted first.
    fn release(&mut self, units: &[u64], now: Instant) {
        self.unhold(units, now, false);
        self.repay();
    }

    /// Takes back the claim of `units` by a request that was never sent: its units held by
    /// no one else leave the rank unless the rank cached them anyway, and the free units
    /// it `taken` go back to their places unless another request holds or refreshed them.
    fn abandon(&mut self, units: &[u64], now: Instant, taken: &[(u64, u64, Instant)]) {
        let fresh = self.next_seq;
        self.unhold(units, now, true);
        for &(seq, unit, freed) in taken {
            if self.held.contains_key(&unit) {
                continue;
            }
            match self.free_of.get(&unit).copied() {
                // Freed again by this abandon: back to its old place.
                Some(moved) if moved >= fresh => {
                    self.free.remove(&moved);
                }
                // Freed since by a sent request: its newer place stands.
                Some(_) => continue,
                None => self.vacant -= 1,
            }
            self.free_of.insert(unit, seq);
            self.free.insert(seq, (unit, freed));
        }
        self.repay();
    }

    fn unhold(&mut self, units: &[u64], now: Instant, abandoned: bool) {
        for &unit in units.iter().rev() {
            match self.held.get_mut(&unit) {
                Some((count, _)) if *count > 1 => *count -= 1,
                Some(&mut (_, cached)) => {
                    self.held.remove(&unit);
                    if abandoned && !cached {
                        self.vacant += 1;
                        continue;
                    }
                    let seq = self.next_seq;
                    self.next_seq += 1;
                    self.free.insert(seq, (unit, now));
                    self.free_of.insert(unit, seq);
                }
                None => {}
            }
        }
    }

    /// Evicts free units for what claims over-committed.
    fn repay(&mut self) {
        if self.vacant < 0 {
            let owed = self.vacant.unsigned_abs();
            self.vacant += (owed - self.evict(owed, &mut Vec::new())) as isize;
        }
    }

    fn reset(&mut self) {
        let owner = self.owner.take();
        *self = Self {
            epoch: self.epoch + 1,
            owner,
            ..Self::new(self.capacity)
        };
    }

    fn trusted(&self) -> bool {
        self.claimed_total >= self.capacity as u64
    }

    fn free_units(&self) -> usize {
        self.vacant.max(0) as usize + self.free.len()
    }

    /// Seconds since the next evicted unit was freed: how long a freed prefix survives.
    fn horizon_seconds(&self, now: Instant) -> f64 {
        self.free.first_key_value().map_or(0.0, |(_, (_, freed))| {
            now.saturating_duration_since(*freed).as_secs_f64()
        })
    }

    /// Whether the worker this rank models still exists.
    fn owner_alive(&self) -> bool {
        self.owner
            .as_ref()
            .is_some_and(|owner| owner.strong_count() > 0)
    }

    /// Whether `worker` is the worker at this rank, taking it when the rank has none.
    fn owned_by(&mut self, worker: &Arc<dyn Worker>) -> bool {
        match &self.owner {
            Some(owner) => std::ptr::addr_eq(owner.as_ptr(), Arc::as_ptr(worker)),
            None => {
                self.owner = Some(Arc::downgrade(worker));
                true
            }
        }
    }
}

/// The modelled ranks of one decode instance (base URL), indexed by DP rank.
pub struct InstanceCache {
    base_url: String,
    capacity: usize,
    ranks: Vec<Mutex<RankLru>>,
    /// The resets so far, shifted left one, and in the low bit whether the instance was
    /// found trusted since the last: a check publishes trust only if no reset came
    /// between its rank scan and its publication.
    trust: AtomicU64,
}

impl std::fmt::Debug for InstanceCache {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("InstanceCache")
            .field("base_url", &self.base_url)
            .field("capacity", &self.capacity)
            .field("ranks", &self.ranks.len())
            .finish_non_exhaustive()
    }
}

impl InstanceCache {
    fn new(base_url: &str, capacity: usize, ranks: usize) -> Self {
        Self {
            base_url: base_url.to_string(),
            capacity,
            ranks: (0..ranks)
                .map(|_| Mutex::new(RankLru::new(capacity)))
                .collect(),
            trust: AtomicU64::new(0),
        }
    }

    /// Prompt tokens of a `prompt_len`-token prompt whose units are `units` that `rank`
    /// caches.
    fn held_tokens(&self, rank: usize, units: &[u64], prompt_len: usize, unit: usize) -> usize {
        (self.ranks[rank].lock().held_prefix(units) * unit).min(prompt_len)
    }

    /// Claims `units` on `rank`, recording the free units it takes in `taken`; returns the
    /// rank's epoch the claim belongs to (a stale one when the claim reset the rank, so its
    /// release frees nothing).
    fn claim(&self, rank: usize, units: &[u64], taken: &mut Taken) -> u64 {
        let now = Instant::now();
        let mut lru = self.ranks[rank].lock();
        let epoch = lru.epoch;
        let kept = lru.claim(units, taken);
        let (free, held, horizon) = (lru.free_units(), lru.held.len(), lru.horizon_seconds(now));
        drop(lru);
        if !kept {
            // A new generation, untrusted: a check that scanned before the reset cannot
            // publish over it.
            self.trust
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |state| {
                    Some(((state >> 1) + 1) << 1)
                })
                .ok();
            warn!(decode = %self.base_url, rank, "decode cache model over-committed; rank reset");
            MeshMetrics::record_decode_cache_reset(&self.base_url);
        }
        MeshMetrics::record_decode_cache_rank(&self.base_url, rank, free, held, horizon);
        epoch
    }

    fn release(&self, rank: usize, units: &[u64], epoch: u64, now: Instant) {
        let mut lru = self.ranks[rank].lock();
        if lru.epoch == epoch {
            lru.release(units, now);
        }
    }

    /// A claim of `units` on `rank` was sent: it counts toward the rank's trust, and the
    /// rank caches its units.
    fn count_sent(&self, rank: usize, units: &[u64], epoch: u64) {
        let mut lru = self.ranks[rank].lock();
        if lru.epoch == epoch {
            lru.sent(units);
        }
    }

    fn abandon(&self, rank: usize, units: &[u64], epoch: u64, taken: &[(u64, u64, Instant)]) {
        let mut lru = self.ranks[rank].lock();
        if lru.epoch == epoch {
            lru.abandon(units, Instant::now(), taken);
        }
    }

    /// The ranks' maps, by their capacity: entry sizes plus hashbrown's control bytes and
    /// a half-full B-tree node's slack.
    #[cfg(test)]
    pub(crate) fn approx_bytes(&self) -> usize {
        let unit = |entry: usize, slots: usize| slots * (entry + 1);
        (self.ranks.iter())
            .map(|rank| {
                let lru = rank.lock();
                unit(16, lru.held.capacity())
                    + unit(16, lru.free_of.capacity())
                    + lru.free.len() * 32 * 2
            })
            .sum()
    }

    /// Every rank has claimed its capacity since the instance (or a rank) was set.
    fn trusted(&self) -> bool {
        let state = self.trust.load(Ordering::Acquire);
        if state & 1 == 1 {
            return true;
        }
        self.ranks.iter().all(|rank| rank.lock().trusted()) && self.publish_trust(state)
    }

    /// Marks the instance trusted unless a reset came since `scanned` was read.
    fn publish_trust(&self, scanned: u64) -> bool {
        self.trust
            .compare_exchange(scanned, scanned | 1, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }
}

/// A decode request's claim on the modelled cache, released when it drops (its decode
/// guard's end). Unclaimed until [`Self::claim`].
pub struct CacheLease {
    instance: Arc<InstanceCache>,
    units: Arc<[u64]>,
    /// The rank claimed on, and the rank's epoch then.
    claimed: Option<(usize, u64)>,
    /// The request reached its decode: its claim ends cached and counts toward trust. One
    /// never sent is taken back as if it never was.
    sent: bool,
    /// The free units the claim took, kept until it is sent.
    taken: Taken,
}

impl std::fmt::Debug for CacheLease {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CacheLease")
            .field("instance", &self.instance.base_url)
            .field("units", &self.units.len())
            .field("rank", &self.rank())
            .finish()
    }
}

impl CacheLease {
    pub(crate) fn units(&self) -> &[u64] {
        &self.units
    }

    pub fn rank(&self) -> Option<usize> {
        self.claimed.map(|(rank, _)| rank)
    }

    /// Holds the prompt on `rank` of its instance; a claim on another rank is released
    /// first, one on `rank` kept.
    pub fn claim(&mut self, rank: usize) {
        if self.rank() == Some(rank) || rank >= self.instance.ranks.len() {
            return;
        }
        self.release();
        let epoch = self.instance.claim(rank, &self.units, &mut self.taken);
        self.claimed = Some((rank, epoch));
        if self.sent {
            self.taken.clear();
            self.instance.count_sent(rank, &self.units, epoch);
        }
    }

    /// [`Self::claim`] on `worker`'s DP rank.
    pub fn claim_on(&mut self, worker: &dyn Worker) {
        self.claim(worker.dp_rank().unwrap_or(0));
    }

    /// The request was sent to its decode: from now on its claim is the decode's cache.
    pub fn sent(&mut self) {
        if std::mem::replace(&mut self.sent, true) {
            return;
        }
        self.taken = Vec::new();
        if let Some((rank, epoch)) = self.claimed {
            self.instance.count_sent(rank, &self.units, epoch);
        }
    }

    fn release(&mut self) {
        if let Some((rank, epoch)) = self.claimed.take() {
            if self.sent {
                self.instance
                    .release(rank, &self.units, epoch, Instant::now());
            } else {
                let taken = std::mem::take(&mut self.taken);
                self.instance.abandon(rank, &self.units, epoch, &taken);
            }
        }
    }
}

impl Drop for CacheLease {
    fn drop(&mut self) {
        self.release();
    }
}

/// Router-side model of each decode DP rank's prefix cache, one [`InstanceCache`] per
/// decode instance.
#[derive(Debug)]
pub struct DecodeCacheModel {
    cfg: DpSessionCacheConfig,
    instances: DashMap<String, Arc<InstanceCache>>,
    /// Instances without a `max_pool_tokens` label, warned about once while a worker of
    /// theirs is in the pool.
    unlabelled: DashMap<String, Weak<dyn Worker>>,
    /// Off in tests that replay against a model from its first request.
    trust_gate: bool,
}

impl DecodeCacheModel {
    pub fn new(cfg: DpSessionCacheConfig) -> Self {
        Self {
            cfg,
            instances: DashMap::new(),
            unlabelled: DashMap::new(),
            trust_gate: true,
        }
    }

    #[cfg(test)]
    pub(crate) fn without_trust_gate(mut self) -> Self {
        self.trust_gate = false;
        self
    }

    pub(crate) fn config(&self) -> &DpSessionCacheConfig {
        &self.cfg
    }

    pub(crate) fn units(&self, tokens: &[u32]) -> Arc<[u64]> {
        prompt_units(tokens, self.cfg.unit_tokens)
    }

    /// Units a rank of `worker`'s instance models: its `max_pool_tokens` in units, scaled.
    fn capacity(&self, worker: &Arc<dyn Worker>) -> Option<usize> {
        let pool = worker.metadata().labels.get(MAX_POOL_TOKENS_LABEL);
        let Some(pool) = pool.and_then(|pool| pool.parse::<usize>().ok()) else {
            if self
                .unlabelled
                .insert(worker.base_url().to_string(), Arc::downgrade(worker))
                .is_none()
            {
                self.unlabelled
                    .retain(|_, worker| worker.strong_count() > 0);
                warn!(
                    decode = worker.base_url(),
                    "no max_pool_tokens label: dp_session places it without the cache model"
                );
            }
            return None;
        };
        let units = pool / self.cfg.unit_tokens.max(1);
        Some((units as f64 * self.cfg.pool_scale) as usize).filter(|units| *units > 0)
    }

    /// `worker`'s instance model and DP rank, a new model when the instance is new or was
    /// registered again (another capacity, DP size or worker at a rank).
    pub(crate) fn instance(&self, worker: &Arc<dyn Worker>) -> Option<(Arc<InstanceCache>, usize)> {
        let capacity = self.capacity(worker)?;
        let size = worker.dp_size().unwrap_or(1).max(1);
        let rank = worker.dp_rank().unwrap_or(0);
        if rank >= size {
            return None;
        }
        let base = worker.base_url();
        if let Some(instance) = self.instances.get(base) {
            if instance.capacity == capacity
                && instance.ranks.len() == size
                && instance.ranks[rank].lock().owned_by(worker)
            {
                return Some((instance.clone(), rank));
            }
        }
        let instance = Arc::new(InstanceCache::new(base, capacity, size));
        instance.ranks[rank].lock().owned_by(worker);
        info!(
            decode = base,
            ranks = size,
            units_per_rank = capacity,
            unit_tokens = self.cfg.unit_tokens,
            "decode cache model for a new decode instance"
        );
        // Instances whose workers all left the pool (a retired or replaced URL) are
        // forgotten, so rolling replacements keep no model of a gone instance.
        self.instances
            .retain(|_, kept| kept.ranks.iter().any(|rank| rank.lock().owner_alive()));
        self.instances.insert(base.to_string(), instance.clone());
        Some((instance, rank))
    }

    /// An unclaimed lease of the prompt `tokens` in `worker`'s instance; None without a
    /// prompt or a model for the instance.
    pub(crate) fn lease(&self, tokens: &[u32], worker: &Arc<dyn Worker>) -> Option<CacheLease> {
        if tokens.is_empty() {
            return None;
        }
        let (instance, _) = self.instance(worker)?;
        Some(CacheLease {
            instance,
            units: self.units(tokens),
            claimed: None,
            sent: false,
            taken: Vec::new(),
        })
    }

    /// Prompt tokens of `units` each of `workers` caches (0 outside `candidates`); None unless
    /// each candidate's instance has a trusted model.
    pub(crate) fn held(
        &self,
        workers: &[Arc<dyn Worker>],
        candidates: &[usize],
        units: &[u64],
        prompt_len: usize,
    ) -> Option<Vec<usize>> {
        let mut held = vec![0; workers.len()];
        for &index in candidates {
            let (instance, rank) = self.instance(&workers[index])?;
            if self.trust_gate && !instance.trusted() {
                MeshMetrics::record_decode_cache_untrusted();
                return None;
            }
            held[index] = instance.held_tokens(rank, units, prompt_len, self.cfg.unit_tokens);
        }
        Some(held)
    }

    /// Claims `lease` on `worker`, moving it to `worker`'s instance model first when that is
    /// another one (late binding across decode URLs); without a model for it, released.
    pub(crate) fn claim_on(&self, lease: &mut CacheLease, worker: &Arc<dyn Worker>) {
        let Some((instance, rank)) = self.instance(worker) else {
            lease.release();
            return;
        };
        if !Arc::ptr_eq(&instance, &lease.instance) {
            lease.release();
            lease.instance = instance;
        }
        lease.claim(rank);
    }

    /// Forgets every instance: each is untrusted again until its ranks claim their capacity.
    pub(crate) fn clear(&self) {
        self.instances.clear();
    }
}

/// One candidate rank as the placement cost reads it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct RankCost {
    pub index: usize,
    /// Prompt tokens the rank caches.
    pub held: usize,
    /// Requests the rank carries, as the decision counts them.
    pub rows: usize,
    pub kv: usize,
    /// The rank admits the request: a free seat, or the stay bar when it is warm.
    pub admits: bool,
    /// The context term in rows ([`ctx_terms`]); 0 when it is off.
    pub ctx: f64,
}

/// The least `rows + (top - held) / row_tokens + ctx` among ranks that admit the request, else
/// among all (an overflow: `true`); ties to the least `kv`, then at random or (`lowest`) the first.
pub(crate) fn cost_pick(
    ranks: &[RankCost],
    row_tokens: usize,
    lowest: bool,
) -> Option<(usize, bool)> {
    let (ties, overflow) = least_cost(ranks, row_tokens, true)?;
    let pick = if lowest {
        ties.first()
    } else {
        ties.choose(&mut rand::rng())
    };
    pick.map(|rank| (rank.index, overflow))
}

/// The context term made `pick`: the cost without it would never pick that rank.
pub(crate) fn ctx_changed(ranks: &[RankCost], row_tokens: usize, pick: usize) -> bool {
    least_cost(ranks, row_tokens, false)
        .is_some_and(|(ties, _)| ties.iter().all(|rank| rank.index != pick))
}

/// The ranks [`cost_pick`] picks among, with the context term or without, and whether it
/// overflows.
fn least_cost(ranks: &[RankCost], row_tokens: usize, ctx: bool) -> Option<(Vec<&RankCost>, bool)> {
    let top = ranks.iter().map(|rank| rank.held).max()?;
    let open: Vec<&RankCost> = ranks.iter().filter(|rank| rank.admits).collect();
    let overflow = open.is_empty();
    let pool: Vec<&RankCost> = if overflow {
        ranks.iter().collect()
    } else {
        open
    };
    let cost = |rank: &RankCost| {
        let cost = rank.rows as f64 + (top - rank.held) as f64 / row_tokens as f64;
        if ctx {
            cost + rank.ctx
        } else {
            cost
        }
    };
    let best = pool
        .iter()
        .map(|rank| cost(rank))
        .fold(f64::INFINITY, f64::min);
    // The replayed rule's tolerance, so float noise splits no tie.
    let near: Vec<&RankCost> = pool
        .into_iter()
        .filter(|rank| cost(rank) <= best + 1e-9)
        .collect();
    let least_kv = near.iter().map(|rank| rank.kv).min()?;
    let ties = near.into_iter().filter(|rank| rank.kv == least_kv);
    Some((ties.collect(), overflow))
}

/// The context term of each of `workers`, in rows: `ctx_weight` times how much the smooth max of
/// its decode instance's context costs (`ctx_ms_per_mtok` per million `kv` tokens a rank) rises
/// when the `prompt` lands on it. Lockstep ranks step at the busiest one's pace: a rank below it
/// rises less, by its share of the smooth max, but not by nothing. Every rank of the instance in
/// `workers` counts, candidate or not. `prompt` is the whole prompt, cached or not (a rank's work
/// grows with its whole context); what a cached prefix saves is `(top - held) / row_tokens`'s.
pub(crate) fn ctx_terms(
    workers: &[Arc<dyn Worker>],
    kv: &[usize],
    prompt: usize,
    cfg: &DpSessionCacheConfig,
) -> Vec<f64> {
    // Tokens in millions first, so a large slope times a token count stays finite.
    let ms = |tokens: usize| cfg.ctx_ms_per_mtok * (tokens as f64 / 1e6);
    let mut terms = vec![0.0; workers.len()];
    let mut seen = vec![false; workers.len()];
    for first in 0..workers.len() {
        if seen[first] {
            continue;
        }
        let base = workers[first].base_url();
        let instance: Vec<usize> = (first..workers.len())
            .filter(|&index| cfg.group_all || workers[index].base_url() == base)
            .collect();
        let costs: Vec<f64> = instance.iter().map(|&index| ms(kv[index])).collect();
        let rises = smooth_max_rises(&costs, ms(prompt), cfg.ctx_temp_ms);
        for (&index, rise) in instance.iter().zip(rises) {
            seen[index] = true;
            terms[index] = cfg.ctx_weight * rise;
        }
    }
    terms
}

/// For each value, how much the smooth max `temp * ln(sum(exp(values / temp)))` rises when that
/// value grows by `add`; a large `add / temp` in log space, so nothing overflows (as
/// `atom/model_engine/dp_routing/share_cache.py` `_smooth_max_rises` computes it).
pub(crate) fn smooth_max_rises(values: &[f64], add: f64, temp: f64) -> Vec<f64> {
    let top = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = (values.iter())
        .map(|value| ((value - top) / temp).exp())
        .collect();
    let total: f64 = weights.iter().sum();
    let grow = add / temp;
    let rise = |value: f64, weight: f64| {
        if add <= 0.0 {
            return 0.0;
        }
        if grow <= 32.0 {
            return temp * (weight / total * grow.exp_m1()).ln_1p();
        }
        // ln(1 - p + p e^grow) = ln(e^stay + e^moved), p = weight / total
        let rest = total - weight;
        if rest <= 0.0 {
            return add;
        }
        let moved = (value - top) / temp - total.ln() + grow;
        let stay = rest.ln() - total.ln();
        let (high, low) = if moved >= stay {
            (moved, stay)
        } else {
            (stay, moved)
        };
        temp * (high + (low - high).exp().ln_1p())
    };
    (values.iter().zip(&weights))
        .map(|(&value, &weight)| rise(value, weight))
        .collect()
}

#[cfg(test)]
#[path = "decode_cache_tests.rs"]
mod tests;
