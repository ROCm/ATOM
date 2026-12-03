//! A partition of the index: the ranks of one model, pool and block size, each on a lane,
//! and the writer thread that alone applies their admitted batches, in order. A rank that
//! reports blocks it shares in part, or blocks it keeps in its host memory, has a lane
//! more for each. The prompts
//! routed to each worker are predictions on lanes of a second index, kept apart from the
//! events. A predicted block matches until the first sweep after a TTL from its last
//! routing, so for up to TTL + TTL/8.

use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, OnceLock, Weak,
    },
    time::Duration,
};

use parking_lot::Mutex;
use tokio::{
    runtime::Handle,
    sync::mpsc::{self, error::TrySendError},
    time::Instant,
};
use tracing::warn;

use super::{
    hash,
    index::{find_matches, HolderTable, Op, PrefixIndex},
    HolderId, PrefixHash,
};
use crate::kv_events::{
    model::{DropReason, EngineHash, KvEvent},
    SourceStatus,
};

/// Admitted batches a partition's writer may fall behind by before its ranks wait.
const QUEUED_BATCHES: usize = 1024;
/// Routed prompts the writer may fall behind by before more are dropped.
const QUEUED_PREDICTIONS: usize = 256;
/// Their tokens, 4 bytes each, the writer may fall behind by: 64 MB.
const QUEUED_PREDICTION_TOKENS: usize = 1 << 24;
/// Blocks one worker's predictions may hold, as many as a rank's events.
const MAX_PREDICTED_BLOCKS: usize = 1 << 22;

pub(crate) struct Partition {
    block_size: u32,
    pub(super) index: PrefixIndex,
    /// Lanes taken, by bit.
    lanes: Mutex<u64>,
    writes: mpsc::Sender<Write>,
    /// Where a release waits for room in its queue.
    runtime: Handle,
    pub(super) predicted: PrefixIndex,
    predicting: Mutex<u64>,
    /// Set once a worker found no prediction lane left.
    crowded: AtomicBool,
    /// Set once a routed prompt was dropped as the writer was behind.
    behind: AtomicBool,
    /// Apart from `writes`, so that routing never delays a rank's batches.
    predictions: mpsc::Sender<Write>,
    /// Tokens of the prompts queued in `predictions`.
    queued_tokens: AtomicUsize,
}

enum Write {
    /// A rank's admitted batch; `reset` clears what the rank held first. The events of its
    /// shared tier go to its `shared` lane and those of its host tier to its `host` lane,
    /// if it has them.
    Batch {
        holder: HolderId,
        shared: Option<HolderId>,
        host: Option<HolderId>,
        reset: bool,
        events: Vec<KvEvent>,
        shared_events: Vec<KvEvent>,
        host_events: Vec<KvEvent>,
        status: Arc<Mutex<SourceStatus>>,
    },
    /// The rank is no longer followed: its blocks leave the index and its lane is free.
    Release(HolderId),
    /// The tokens of a prompt routed to the worker on the prediction lane.
    Predict(HolderId, Vec<u32>),
    /// The worker's predictions leave the index and its lane is free.
    Unpredict(HolderId),
}

impl Partition {
    /// A partition whose ranks write from `runtime`, and whose writer keeps predictions for
    /// `ttl`. The writer has its own thread, as it waits for walks to leave the shards and
    /// then lets them run, and ends with the partition.
    pub(crate) fn start(block_size: u32, ttl: Duration, runtime: &Handle) -> Arc<Self> {
        let (writes, batches) = mpsc::channel(QUEUED_BATCHES);
        let (predictions, routed) = mpsc::channel(QUEUED_PREDICTIONS);
        let partition = Arc::new(Self {
            block_size,
            index: PrefixIndex::default(),
            lanes: Mutex::new(0),
            writes,
            runtime: runtime.clone(),
            predicted: PrefixIndex::default(),
            predicting: Mutex::new(0),
            crowded: AtomicBool::new(false),
            behind: AtomicBool::new(false),
            predictions,
            queued_tokens: AtomicUsize::new(0),
        });
        let writer = Arc::downgrade(&partition);
        std::thread::Builder::new()
            .name("kv-index-writer".into())
            .spawn(move || {
                tokio::runtime::Builder::new_current_thread()
                    .enable_time()
                    .build()
                    .expect("the KV index writer's runtime starts")
                    .block_on(write(writer, batches, routed, ttl))
            })
            .expect("the KV index writer thread starts");
        partition
    }

    /// A lane for a rank whose batches `status` counts; None once all 64 are taken.
    pub(crate) fn hold(self: &Arc<Self>, status: Arc<Mutex<SourceStatus>>) -> Option<Holder> {
        take(&self.lanes).map(|id| Holder {
            id,
            shares_part: false,
            hosts: false,
            shared: OnceLock::new(),
            host: OnceLock::new(),
            crowded: AtomicBool::new(false),
            host_crowded: AtomicBool::new(false),
            partition: self.clone(),
            status,
        })
    }

    /// A prediction lane for `worker`; None once all 64 are taken, which warns once.
    pub(crate) fn predict(self: &Arc<Self>, worker: &str) -> Option<Predictor> {
        let predictor = take(&self.predicting).map(|id| Predictor {
            id,
            partition: self.clone(),
        });
        if predictor.is_none() && !self.crowded.swap(true, Ordering::Relaxed) {
            warn!(
                worker,
                "Not predicting the worker's cache: the 64 prediction lanes of its model and pool are taken"
            );
        }
        predictor
    }
}

fn take(lanes: &Mutex<u64>) -> Option<HolderId> {
    let mut lanes = lanes.lock();
    let free = lanes.trailing_ones();
    (free < 64).then(|| {
        *lanes |= 1 << free;
        HolderId(free as u8)
    })
}

/// A rank's lane, held while the rank is followed.
pub(crate) struct Holder {
    id: HolderId,
    /// The rank's pool shares part of its blocks with its share group and keeps the rest
    /// private.
    shares_part: bool,
    /// The lane of the blocks such a rank shares, taken with the first event of its
    /// shared tier: a rank whose engine never reports the tier costs its partition one
    /// lane, not two.
    shared: OnceLock<HolderId>,
    /// The rank's host tier is followed: where no policy counts it, it is not, and
    /// costs its partition no lane.
    hosts: bool,
    /// The lane of the blocks such a rank keeps in its host memory, taken with the first
    /// block its host tier stores.
    host: OnceLock<HolderId>,
    /// The shared lane was wanted and all 64 were taken, which warns once.
    crowded: AtomicBool,
    /// The same, of the host lane.
    host_crowded: AtomicBool,
    partition: Arc<Partition>,
    status: Arc<Mutex<SourceStatus>>,
}

impl Holder {
    pub(crate) fn lane(&self) -> (Arc<Partition>, HolderId) {
        (self.partition.clone(), self.id)
    }

    /// The holder of a rank that shares part of its pool: it takes a lane for the blocks
    /// the rank shares once the rank reports one.
    pub(crate) fn sharing(mut self) -> Self {
        self.shares_part = true;
        self
    }

    /// The holder of a rank whose host tier is followed: it takes a lane for the blocks
    /// the rank keeps in its host memory once the rank stores one there.
    pub(crate) fn hosting(mut self) -> Self {
        self.hosts = true;
        self
    }

    /// The lane of the blocks the rank shares; None until it has reported one, and when
    /// all 64 lanes were taken by then.
    pub(crate) fn shared_lane(&self) -> Option<Lane> {
        Some((self.partition.clone(), *self.shared.get()?))
    }

    /// The lane of the blocks the rank keeps in its host memory; None until it has
    /// reported one, and when all 64 lanes were taken by then.
    pub(crate) fn host_lane(&self) -> Option<Lane> {
        Some((self.partition.clone(), *self.host.get()?))
    }

    /// Takes the shared lane for the first batch that carries the shared tier.
    fn shared_for(&self, shared: &[KvEvent]) -> Option<HolderId> {
        let wanted = self.shares_part && !shared.is_empty();
        let what = "what a rank shares with its share group";
        self.lane_for(&self.shared, wanted, &self.crowded, what)
    }

    /// Takes the host lane for the first batch whose host tier stores a block: a removal
    /// or a clear alone has nothing in a lane to take out.
    fn host_for(&self, host: &[KvEvent]) -> Option<HolderId> {
        let stores = |event: &KvEvent| matches!(event, KvEvent::Stored { .. });
        let wanted = self.hosts && host.iter().any(stores);
        let what = "what a rank keeps in its host memory";
        self.lane_for(&self.host, wanted, &self.host_crowded, what)
    }

    /// The lane in `slot`, taken now if `wanted` and not taken yet. With all 64 taken it
    /// stays None, which warns once that `what` is not indexed.
    fn lane_for(
        &self,
        slot: &OnceLock<HolderId>,
        wanted: bool,
        crowded: &AtomicBool,
        what: &str,
    ) -> Option<HolderId> {
        if !wanted || slot.get().is_some() {
            return slot.get().copied();
        }
        match take(&self.partition.lanes) {
            Some(id) => {
                if slot.set(id).is_err() {
                    let partition = &self.partition;
                    release(&partition.runtime, &partition.writes, Write::Release(id));
                }
            }
            None if !crowded.swap(true, Ordering::Relaxed) => {
                warn!("Not indexing {what}: the 64 lanes of its model and pool are taken");
            }
            None => {}
        }
        slot.get().copied()
    }

    /// Queues an admitted batch, waiting while the writer is behind: `events` of the rank's
    /// device tier, `shared` of its shared tier and `host` of its host tier.
    pub(crate) async fn write(
        &self,
        reset: bool,
        events: Vec<KvEvent>,
        shared: Vec<KvEvent>,
        host: Vec<KvEvent>,
    ) {
        let batch = Write::Batch {
            holder: self.id,
            shared: self.shared_for(&shared),
            host: self.host_for(&host),
            reset,
            events,
            shared_events: shared,
            host_events: host,
            status: self.status.clone(),
        };
        // The writer runs as long as the partition does.
        let _ = self.partition.writes.send(batch).await;
    }
}

/// The release follows the rank's last batch, and the lane stays taken until the writer
/// has removed the rank's blocks, so a rank given the lane next starts empty.
impl Drop for Holder {
    fn drop(&mut self) {
        let partition = &self.partition;
        let lanes = [self.shared.get(), self.host.get()];
        for id in std::iter::once(self.id).chain(lanes.into_iter().flatten().copied()) {
            release(&partition.runtime, &partition.writes, Write::Release(id));
        }
    }
}

/// A worker's prediction lane, held while it may be routed to.
pub(crate) struct Predictor {
    id: HolderId,
    partition: Arc<Partition>,
}

impl Predictor {
    pub(crate) fn lane(&self) -> (Arc<Partition>, HolderId) {
        (self.partition.clone(), self.id)
    }

    pub(crate) fn is_in(&self, partition: &Arc<Partition>) -> bool {
        Arc::ptr_eq(&self.partition, partition)
    }

    /// Predicts the full blocks of a prompt routed to the worker, which the writer hashes;
    /// false, the prompt dropped, while the writer is behind, so that routing never waits
    /// for it.
    pub(crate) fn record(&self, tokens: &[u32]) -> bool {
        let partition = &self.partition;
        let queued = partition
            .queued_tokens
            .fetch_add(tokens.len(), Ordering::Relaxed);
        let sent = queued + tokens.len() <= QUEUED_PREDICTION_TOKENS
            && partition
                .predictions
                .try_send(Write::Predict(self.id, tokens.to_vec()))
                .is_ok();
        if !sent {
            partition
                .queued_tokens
                .fetch_sub(tokens.len(), Ordering::Relaxed);
        }
        sent
    }

    /// Marks the partition as having dropped a prompt; true the first time.
    pub(crate) fn first_drop(&self) -> bool {
        !self.partition.behind.swap(true, Ordering::Relaxed)
    }
}

/// Like a holder's, the lane stays taken until its predictions are gone.
impl Drop for Predictor {
    fn drop(&mut self) {
        let partition = &self.partition;
        release(
            &partition.runtime,
            &partition.predictions,
            Write::Unpredict(self.id),
        );
    }
}

/// Queues a lane's release, waiting on `runtime` while the queue is full.
fn release(runtime: &Handle, writes: &mpsc::Sender<Write>, release: Write) {
    match writes.try_send(release) {
        Err(TrySendError::Full(release)) => {
            let writes = writes.clone();
            runtime.spawn(async move { writes.send(release).await });
        }
        // The writer ends with the partition, which the lane keeps, or by panicking.
        Ok(()) | Err(TrySendError::Closed(_)) => {}
    }
}

/// Applies the ranks' batches before any prediction. Expired predictions leave at the next
/// sweep, due every eighth of the TTL, and the first sweep after the partition ends the
/// writer.
async fn write(
    partition: Weak<Partition>,
    mut writes: mpsc::Receiver<Write>,
    mut predictions: mpsc::Receiver<Write>,
    ttl: Duration,
) {
    let mut tables: HashMap<HolderId, HolderTable> = HashMap::new();
    let mut predicted: HashMap<HolderId, HashMap<PrefixHash, Instant>> = HashMap::new();
    let mut sweeps = tokio::time::interval(ttl / 8);
    let mut ops = Vec::new();
    loop {
        let write = tokio::select! {
            biased;
            Some(write) = writes.recv() => write,
            Some(prediction) = predictions.recv() => prediction,
            now = sweeps.tick() => {
                let Some(partition) = partition.upgrade() else {
                    return;
                };
                for (&lane, blocks) in &mut predicted {
                    blocks.retain(|&hash, &mut until| {
                        let live = until > now;
                        if !live {
                            ops.push(Op::Remove(hash));
                        }
                        live
                    });
                    partition.predicted.apply(lane, &mut ops);
                }
                continue;
            }
        };
        let Some(partition) = partition.upgrade() else {
            return;
        };
        match write {
            Write::Batch {
                holder,
                shared,
                host,
                reset,
                events,
                shared_events,
                host_events,
                status,
            } => {
                let table = tables.entry(holder).or_default();
                if reset {
                    table.clear(&mut ops);
                }
                // Where the device tier held the blocks this batch removes from it: its
                // host tier may take them over in the same batch.
                let gone: HashMap<EngineHash, PrefixHash> = match (host, host_events.is_empty()) {
                    (Some(_), false) => (events.iter())
                        .filter_map(|event| match event {
                            KvEvent::Removed { hashes } => Some(hashes),
                            _ => None,
                        })
                        .flatten()
                        .filter_map(|hash| Some((*hash, *table.prefixes.get(hash)?)))
                        .collect(),
                    _ => HashMap::new(),
                };
                let mut dropped: Vec<_> = events
                    .iter()
                    .filter_map(|event| table.apply(event, &mut ops).err())
                    .collect();
                partition.index.apply(holder, &mut ops);
                let indexed = table.len() as u64;
                let shared_blocks = match shared {
                    Some(lane) => {
                        let mut shares = tables.remove(&lane).unwrap_or_default();
                        if reset {
                            shares.clear(&mut ops);
                        }
                        let rank = &tables[&holder];
                        dropped.extend(shares.share(rank, &events, &shared_events, &mut ops));
                        partition.index.apply(lane, &mut ops);
                        let blocks = shares.len() as u64;
                        tables.insert(lane, shares);
                        Some(blocks)
                    }
                    None => {
                        dropped.extend(shared_events.iter().map(|_| DropReason::Tier));
                        None
                    }
                };
                let host_blocks = match host {
                    Some(lane) => {
                        let mut hosted = tables.remove(&lane).unwrap_or_default();
                        if reset {
                            hosted.clear(&mut ops);
                        }
                        let rank = &tables[&holder];
                        dropped.extend(hosted.host(rank, &gone, &host_events, &mut ops));
                        partition.index.apply(lane, &mut ops);
                        let blocks = hosted.len() as u64;
                        tables.insert(lane, hosted);
                        Some(blocks)
                    }
                    // A clear finds nothing of a tier that has no lane.
                    None => {
                        let cleared = |event: &&KvEvent| !matches!(event, KvEvent::Cleared);
                        let unfollowed = host_events.iter().filter(cleared);
                        dropped.extend(unfollowed.map(|_| DropReason::Tier));
                        None
                    }
                };
                let mut status = status.lock();
                status.indexed_blocks = Some(indexed);
                // Without a shared lane the count stays what attach gave the rank.
                if shared_blocks.is_some() {
                    status.shared_blocks = shared_blocks;
                }
                // Null until the rank's host tier, where followed, stores a block.
                if host_blocks.is_some() {
                    status.host_blocks = host_blocks;
                }
                for reason in dropped {
                    *status.dropped_events.entry(reason).or_default() += 1;
                }
            }
            Write::Release(holder) => {
                if let Some(mut table) = tables.remove(&holder) {
                    table.clear(&mut ops);
                    partition.index.apply(holder, &mut ops);
                }
                *partition.lanes.lock() &= !(1 << holder.0);
            }
            Write::Predict(lane, tokens) => {
                partition
                    .queued_tokens
                    .fetch_sub(tokens.len(), Ordering::Relaxed);
                let until = Instant::now() + ttl;
                let blocks = predicted.entry(lane).or_default();
                for hash in hash::prefix_hashes(&tokens, partition.block_size) {
                    if let Some(last) = blocks.get_mut(&hash) {
                        *last = until;
                    } else if blocks.len() < MAX_PREDICTED_BLOCKS {
                        blocks.insert(hash, until);
                        ops.push(Op::Store(hash));
                    }
                }
                partition.predicted.apply(lane, &mut ops);
            }
            Write::Unpredict(lane) => {
                if let Some(blocks) = predicted.remove(&lane) {
                    ops.extend(blocks.into_keys().map(Op::Remove));
                    partition.predicted.apply(lane, &mut ops);
                }
                *partition.predicting.lock() &= !(1 << lane.0);
            }
        }
    }
}

/// A rank's lane in the events of its partition, or a worker's in the predictions.
pub(crate) type Lane = (Arc<Partition>, HolderId);

/// The leading tokens of `tokens` each worker holds, the more of what its rank's events
/// and its predictions hold, in the order of the lanes: one hashing and one walk of both
/// indexes per partition.
pub(crate) fn match_lanes(
    tokens: &[u32],
    events: &[Option<Lane>],
    predicted: &[Option<Lane>],
) -> Vec<Option<u32>> {
    let mut hits = vec![None; events.len().max(predicted.len())];
    let mut walked: Vec<&Arc<Partition>> = Vec::new();
    for (partition, _) in events.iter().chain(predicted).flatten() {
        if walked.iter().any(|walked| Arc::ptr_eq(walked, partition)) {
            continue;
        }
        walked.push(partition);
        let here = |lanes: &[Option<Lane>], j: usize| match lanes.get(j) {
            Some(Some((other, id))) if Arc::ptr_eq(other, partition) => Some(*id),
            _ => None,
        };
        let (workers, lanes): (Vec<usize>, Vec<_>) = (0..hits.len())
            .map(|j| (j, [here(events, j), here(predicted, j)]))
            .filter(|(_, lanes)| lanes != &[None, None])
            .unzip();
        let prefix = reusable_prefix(tokens, partition.block_size);
        let found = if lanes.iter().all(|[_, predicted]| predicted.is_none()) {
            let holders: Vec<_> = lanes.iter().filter_map(|[events, _]| *events).collect();
            partition.index.find_matches(&prefix, &holders)
        } else {
            find_matches([&partition.index, &partition.predicted], &lanes, &prefix)
        };
        for (j, blocks) in workers.into_iter().zip(found) {
            hits[j] = hits[j].max(Some(blocks * partition.block_size));
        }
    }
    hits
}

/// The leading tokens of `tokens` the ranks of each share group hold between them, in the
/// order of `groups`, each the lanes of a group's ranks in one partition: a block counts
/// while any of them holds it. One hashing and one walk per partition.
///
/// A group's lanes must all be lanes in the events of one partition, that of its first:
/// their ids are read in that partition's index, where the id of another partition's lane
/// is some other holder's. A caller whose share group has ranks in several partitions
/// passes one group per partition, as `KvEventMonitor::shared_tokens` does. Debug builds
/// assert that a group has one partition.
pub(crate) fn match_groups(tokens: &[u32], groups: &[Vec<Lane>]) -> Vec<u32> {
    debug_assert!(
        (groups.iter()).all(|lanes| lanes.iter().all(|(p, _)| Arc::ptr_eq(p, &lanes[0].0))),
        "a group's lanes are in one partition"
    );
    let mut hits = vec![0; groups.len()];
    let mut walked: Vec<&Arc<Partition>> = Vec::new();
    for (partition, _) in groups.iter().filter_map(|lanes| lanes.first()) {
        if walked.iter().any(|walked| Arc::ptr_eq(walked, partition)) {
            continue;
        }
        walked.push(partition);
        let (at, masks): (Vec<usize>, Vec<u64>) = (groups.iter().enumerate())
            .filter(|(_, lanes)| {
                lanes
                    .first()
                    .is_some_and(|(p, _)| Arc::ptr_eq(p, partition))
            })
            .map(|(g, lanes)| (g, lanes.iter().fold(0, |mask, (_, id)| mask | 1 << id.0)))
            .unzip();
        let prefix = reusable_prefix(tokens, partition.block_size);
        for (g, blocks) in at
            .into_iter()
            .zip(partition.index.find_shared(&prefix, &masks))
        {
            hits[g] = blocks * partition.block_size;
        }
    }
    hits
}

/// The prefix hashes of the blocks of `tokens` an engine may report cached: it computes the
/// block of the prompt's last token, so it never reports that block as cached.
fn reusable_prefix(tokens: &[u32], block_size: u32) -> Vec<PrefixHash> {
    hash::prefix_hashes(&tokens[..tokens.len().saturating_sub(1)], block_size)
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;

    /// A writer woken after its partition is gone ends, which closes the partition's queue.
    #[test]
    fn writer_ends_with_its_partition() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let partition = Partition::start(16, Duration::from_secs(3600), runtime.handle());
        let writes = partition.writes.clone();
        drop(partition);
        writes.blocking_send(Write::Release(HolderId(0))).unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        while !writes.is_closed() {
            assert!(
                Instant::now() < deadline,
                "the writer outlived its partition"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// A prompt the writer has no room for is dropped, and gives its room back.
    #[tokio::test]
    async fn prompts_are_dropped_while_the_writer_is_behind() {
        let partition = Partition::start(4, Duration::from_secs(3600), &Handle::current());
        let predictor = partition.predict("w").unwrap();
        let queued = || partition.queued_tokens.load(Ordering::Relaxed);
        partition
            .queued_tokens
            .store(QUEUED_PREDICTION_TOKENS, Ordering::Relaxed);
        assert!(!predictor.record(&[1, 2, 3, 4]));
        assert_eq!(queued(), QUEUED_PREDICTION_TOKENS);
        assert!(predictor.first_drop());
        assert!(!predictor.first_drop());
        partition.queued_tokens.store(0, Ordering::Relaxed);
        assert!(predictor.record(&[1, 2, 3, 4]));
    }
}
