//! Follows the KV event stream of every registered worker rank, one task each on a thread
//! of the monitor's own, so that decoding never holds up the request path. A task's SUB
//! socket connects once the engine binds, and reconnects after the engine restarts.
//! Batches the stream missed are replayed from the engine, if it serves a replay.
//! Admitted batches go to the writer of the rank's index partition, which has a thread of
//! its own. What each stream carried is what `/kv_events/sources` shows. A registered
//! worker without exact events is also predicted to hold the prompts routed to it. Of each
//! worker the index tells the policies what its device cache holds and what its engine
//! will copy in from the pools of its share group. What either counts for, and the stores
//! the workers read, are the policies'.

use std::{
    collections::{BTreeMap, VecDeque},
    fmt,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Weak,
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use bytes::Bytes;
use dashmap::DashMap;
use futures::StreamExt;
use parking_lot::{Mutex, RwLock};
use serde::Serialize;
use tokio::{
    runtime::{Handle, Runtime},
    task::JoinHandle,
};
use tracing::{info, warn};
use zeromq::{
    DealerSocket, Socket, SocketEvent, SocketOptions, SocketRecv, SocketSend, SubSocket, ZmqMessage,
};

use super::{
    model::{DropReason, KvEvent},
    rank_state::{Admit, RankState, Trust},
    source::{KvEventSource, ShareGroup},
    wire::{self, DecodedBatch, Followed, OpenBatch},
};
use crate::{
    core::Worker,
    kv_index::{
        match_backed, match_groups, match_lanes, Backing, BackingIndex, Copies, Feed, Holder, Lane,
        Partition, Predictor, PrefixMatchProvider,
    },
    kv_tiers::{TierWeights, TieredHit},
    observability::metrics::schema::names,
};

/// How long a routed prompt is predicted to stay cached: the TTL Dynamo gives the blocks
/// it routes when it has no KV events.
const PREDICTION_TTL: Duration = Duration::from_secs(120);
/// Tokens per predicted block of a worker that reports no KV events, ATOM's default.
const PREDICTED_BLOCK_SIZE: u32 = 16;
/// How long a replay may take, from its request to its end.
const REPLAY_DEADLINE: Duration = Duration::from_secs(5);
/// Live batches held while the ones before them are replayed; more abandon the replay.
const HELD_BATCHES: usize = 1024;
/// The seq of ATOM's last replay message: `[b"", b"", REPLAY_DONE, window]`.
const REPLAY_DONE: [u8; 8] = [0xff; 8];

/// A batch and its seq. Which of its events are of the group followed is judged as it is
/// applied, in the order of the stream: it may be held behind a replay until then.
type Batch = (u64, OpenBatch);
/// What a socket reports of its connections.
type SocketEvents = futures::channel::mpsc::Receiver<SocketEvent>;

/// The subscriptions and prediction lanes by worker URL, and the index partitions by
/// model, pool and block size.
pub struct KvEventMonitor {
    subscriptions: DashMap<String, Subscription>,
    /// Every worker from its registration to its detach; none until it is routed to, or
    /// while its partition has no lane left.
    predictors: DashMap<String, Option<Predictor>>,
    partitions: DashMap<(String, &'static str, u32), Arc<Partition>>,
    /// The share groups of the followed ranks, by partition and group.
    groups: DashMap<(PartitionKey, ShareGroup), Arc<Group>>,
    /// The stores under the pools of the share groups, by model and block size, a lane
    /// each, and each group's while a rank of it is followed.
    store_indexes: DashMap<(String, u32), Arc<BackingIndex>>,
    stores: DashMap<(String, u32, ShareGroup), Weak<Backing>>,
    threads: Handle,
    runtime: Option<Runtime>,
}

impl fmt::Debug for KvEventMonitor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KvEventMonitor")
            .field("subscriptions", &self.subscriptions.len())
            .finish_non_exhaustive()
    }
}

impl Drop for KvEventMonitor {
    fn drop(&mut self) {
        // Dropping a runtime waits for its threads, which async code must not do.
        if let Some(runtime) = self.runtime.take() {
            runtime.shutdown_background();
        }
    }
}

type PartitionKey = (String, &'static str, u32);

/// One share group in one partition, kept as its ranks are followed and let go.
#[derive(Default)]
struct Group {
    /// The ranks the others copy from. Replaced whole when one joins or leaves, so a walk
    /// reads one set of them.
    donors: RwLock<Arc<Donors>>,
}

/// The ranks of a share group the others copy from: their lanes, by bit, and the holders
/// of those lanes. Whoever keeps this keeps the lanes theirs: a lane goes to another rank
/// only once its holder is dropped.
#[derive(Default)]
struct Donors {
    lanes: u64,
    holders: Vec<Arc<Holder>>,
}

/// A rank the others of its share group copy from, while its lane is what its pool holds
/// now: it shares all its blocks, and has a lane.
struct Donor {
    group: Arc<Group>,
    holder: Arc<Holder>,
    /// Set once the rank is no longer followed, under the group's lock: its stream's task
    /// may still be reporting a connection.
    left: AtomicBool,
}

impl Donor {
    /// Counts the rank among those its group copies from while its lane is `current`, as
    /// its stream's task tells: not while the stream is disconnected, nor from then until
    /// its next batch starts the lane over. The socket reports the connection back first,
    /// and the lane is still what the pool held when the connection was lost, of an engine
    /// that may have restarted since.
    fn set(&self, current: bool) {
        self.replace(current, false);
    }

    /// Takes the rank out of its group for good.
    fn leave(&self) {
        self.replace(false, true);
    }

    fn replace(&self, donates: bool, leaves: bool) {
        let bit = self.holder.lane().1.bit();
        let mut donors = self.group.donors.write();
        if leaves {
            self.left.store(true, Ordering::Relaxed);
        }
        let donates = donates && !self.left.load(Ordering::Relaxed);
        let others = donors.holders.iter();
        let mut holders: Vec<_> = others
            .filter(|h| h.lane().1.bit() != bit)
            .cloned()
            .collect();
        if donates {
            holders.push(self.holder.clone());
        }
        let lanes = holders.iter().fold(0, |lanes, h| lanes | h.lane().1.bit());
        *donors = Arc::new(Donors { lanes, holders });
    }
}

/// What holds the lanes a walk reads for a rank of a share group: the group's donors,
/// which it copies from, and the holder of the rank's own lane.
type Kept = (Arc<Donors>, Arc<Holder>);

/// A rank's place in its share group.
struct Member {
    group: Arc<Group>,
    /// The rank as the others of its group copy from it: none where it keeps some of its
    /// blocks private, as its events do not say which, or has no lane.
    donor: Option<Arc<Donor>>,
    /// Whether the rank copies in what the other pools of its group hold, and loads what
    /// the store under them holds.
    fetches: bool,
    /// The store under the group's pools, if its UMBP server keeps one.
    store: Option<Arc<Backing>>,
}

impl Drop for Member {
    fn drop(&mut self) {
        if let Some(donor) = &self.donor {
            donor.leave();
        }
    }
}

struct Subscription {
    status: Arc<Mutex<SourceStatus>>,
    partition: Arc<Partition>,
    /// The rank's place in the share group of its device pool, if it is in one. Dropped
    /// before the holder, so that the group lets go of the lane before it is free.
    member: Option<Member>,
    /// The rank's lane, when its partition had one left. The task holds it too, and the
    /// lane is freed once both let go of it.
    holder: Option<Arc<Holder>>,
    task: JoinHandle<()>,
}

impl Subscription {
    /// The holder of the rank's lane while its stream is followed.
    fn followed(&self) -> Option<&Arc<Holder>> {
        // A stream that could not start tells nothing of the rank's cache.
        self.holder.as_ref().filter(|_| !self.task.is_finished())
    }

    /// The rank's lane while its stream is followed, and whether its events are exact.
    fn events(&self) -> Option<(Lane, bool)> {
        let holder = self.followed()?;
        Some((holder.lane(), self.status.lock().trust == Trust::Exact))
    }

    /// What the rank's engine copies in from its share group, when its device cache holds
    /// `device` tokens of a prompt, while its stream is followed: its partition, its own
    /// lane and those of the other ranks the group copies from, by bit. With it, what
    /// holds those lanes, to be kept until the walk is done, so that none can go to
    /// another rank under the walk. None for a rank that copies nothing in, or has no
    /// rank to copy from.
    fn copies_from(&self, device: u32) -> Option<(Copies, Kept)> {
        let member = self.member.as_ref().filter(|member| member.fetches)?;
        let holder = self.followed()?;
        let (partition, own) = holder.lane();
        let donors = member.group.donors.read().clone();
        let copies = Copies {
            partition,
            peers: donors.lanes & !own.bit(),
            own: own.bit(),
            device,
        };
        (copies.peers != 0).then(|| (copies, (donors, holder.clone())))
    }

    /// The store under the pools of the rank's share group, while the rank loads from it
    /// and its stream is followed.
    fn loads_from(&self) -> Option<Arc<Backing>> {
        let member = self.member.as_ref().filter(|member| member.fetches)?;
        self.followed().and(member.store.clone())
    }
}

impl Drop for Subscription {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// A subscription as `/kv_events/sources` shows it.
#[derive(Debug, Clone, Default, Serialize)]
pub struct SourceStatus {
    pub worker: String,
    pub model_id: String,
    pub dp_rank: u32,
    #[serde(flatten)]
    pub source: KvEventSource,
    /// The KV cache group followed, once a store has named its kind: a hybrid model's
    /// full-attention group. Null of a source whose events name no kind, as ATOM's, and
    /// group 0 is followed.
    pub kv_cache_group: Option<u32>,
    pub connected: bool,
    /// Why the subscription stopped, if it did: its socket could not connect or subscribe.
    pub error: Option<String>,
    pub trust: Trust,
    pub last_seq: Option<u64>,
    /// Seconds from the newest batch's `ts` to its arrival.
    pub lag_secs: Option<f64>,
    pub batches: u64,
    pub stored_blocks: u64,
    pub removed_blocks: u64,
    pub clears: u64,
    /// Holder clears after lost batches, a lost connection or an engine restart.
    pub resets: u64,
    /// Replays of missed batches, and those that could not get them all.
    pub replays: u64,
    pub failed_replays: u64,
    pub dropped_events: BTreeMap<DropReason, u64>,
    /// Messages dropped whole: not `[topic, seq, payload]`, a seq that is not 8 bytes, a
    /// payload that does not decode, or a batch of another DP rank.
    pub dropped_batches: u64,
    /// The rank's blocks in the router's index; null when its partition had no lane left.
    pub indexed_blocks: Option<u64>,
    /// Blocks the rank's engine asked its share group for and got from no pool of it nor
    /// from the store under them, as its stream carried them: those the store dropped, and
    /// also those no rank ever stored (the first new block of a prompt), those a peer
    /// rank's write had not landed yet, and those a store lookup that came back short did
    /// not find.
    pub missed_blocks: u64,
    /// The blocks the router counts in that store, as of the rank's last batch; null
    /// without one.
    pub store_blocks: Option<u64>,
}

impl KvEventMonitor {
    pub fn start() -> std::io::Result<Self> {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .thread_name("kv-events")
            .enable_all()
            .build()?;
        Ok(Self {
            subscriptions: DashMap::new(),
            predictors: DashMap::new(),
            partitions: DashMap::new(),
            groups: DashMap::new(),
            store_indexes: DashMap::new(),
            stores: DashMap::new(),
            threads: runtime.handle().clone(),
            runtime: Some(runtime),
        })
    }

    /// Follows `source` as `worker`'s stream, in place of any earlier one, and indexes it
    /// with the other ranks of the model in the worker's pool.
    pub fn attach(
        &self,
        worker: &str,
        model_id: &str,
        pool: &'static str,
        dp_rank: u32,
        source: KvEventSource,
    ) {
        info!(worker, dp_rank, endpoint = %source.endpoint, "Following KV events");
        let status = Arc::new(Mutex::new(SourceStatus {
            worker: worker.into(),
            model_id: model_id.into(),
            dp_rank,
            source: source.clone(),
            ..Default::default()
        }));
        let partition = self.partition(model_id, pool, source.block_size);
        let shares_all = !source.shares_part();
        let share = source.share_group();
        let store = (share.as_ref())
            .and_then(|_| source.store_group())
            .and_then(|server| self.store(model_id, source.block_size, &server));
        let holder = partition
            .hold(status.clone())
            .map(|holder| match store.clone() {
                Some(store) => holder.backed_by(Feed {
                    store,
                    stores: shares_all,
                }),
                None => holder,
            })
            .map(Arc::new);
        let member = share.map(|share| {
            let key = (model_id.to_string(), pool, source.block_size);
            let group = self.groups.entry((key, share)).or_default().clone();
            // The others copy from it once its stream is connected.
            let donor = (holder.clone().filter(|_| shares_all)).map(|holder| {
                Arc::new(Donor {
                    group: group.clone(),
                    holder,
                    left: AtomicBool::new(false),
                })
            });
            Member {
                group,
                donor,
                fetches: source.fetches(),
                store,
            }
        });
        let donor = (member.as_ref()).and_then(|member| member.donor.clone());
        match &holder {
            Some(_) => status.lock().indexed_blocks = Some(0),
            None => warn!(
                worker,
                model_id,
                pool,
                "Not indexing the rank's KV events: the 64 lanes of its model and pool are taken"
            ),
        }
        let task = self.threads.spawn(follow(
            source,
            dp_rank,
            status.clone(),
            holder.clone(),
            donor,
        ));
        let subscription = Subscription {
            status,
            partition,
            holder,
            task,
            member,
        };
        self.subscriptions.insert(worker.into(), subscription);
        self.register(worker);
    }

    /// Predicts the prompts routed to `worker` until it is detached.
    pub fn register(&self, worker: &str) {
        self.predictors.entry(worker.into()).or_default();
    }

    /// Stops following `worker`'s stream, if any, and predicting its cache.
    pub fn detach(&self, worker: &str) {
        self.predictors.remove(worker);
        self.subscriptions.remove(worker);
    }

    /// The store under the pools of a share group of a model's ranks on one UMBP server,
    /// `group` (`KvEventSource::store_group`), with the other groups' on the index of the
    /// model and block size; None, warned of, once all its 64 lanes are taken.
    fn store(&self, model_id: &str, block_size: u32, group: &ShareGroup) -> Option<Arc<Backing>> {
        let key = (model_id.to_string(), block_size, group.clone());
        // Under the entry's lock, so that ranks attached at once make one store.
        let mut entry = self.stores.entry(key).or_default();
        if let Some(store) = entry.upgrade() {
            return Some(store);
        }
        let stores = (self.store_indexes)
            .entry((model_id.to_string(), block_size))
            .or_insert_with(|| BackingIndex::new(block_size))
            .clone();
        let store = stores.hold();
        match &store {
            Some(store) => *entry = Arc::downgrade(store),
            None => warn!(
                model_id,
                ?group,
                "Not counting the store under a share group's pools: 64 are counted"
            ),
        }
        store
    }

    fn partition(&self, model_id: &str, pool: &'static str, block_size: u32) -> Arc<Partition> {
        self.partitions
            .entry((model_id.into(), pool, block_size))
            .or_insert_with(|| Partition::start(block_size, PREDICTION_TTL, &self.threads))
            .clone()
    }

    pub fn sources(&self) -> Vec<SourceStatus> {
        let mut sources: Vec<_> = self
            .subscriptions
            .iter()
            .map(|subscription| subscription.status.lock().clone())
            .collect();
        sources.sort_by(|a, b| a.worker.cmp(&b.worker));
        sources
    }

    /// The leading tokens of `tokens` each worker's device cache holds, in the order of
    /// `workers`: by its KV events when they are exact, raised to the prompts routed to it
    /// when they are partial, and by those prompts alone when it has none indexed.
    /// `Some(0)` for a worker that holds none of them, `None` for one the index knows
    /// nothing of. The walk read-locks the shards of the partitions it reads.
    fn match_workers(&self, tokens: &[u32], workers: &[Arc<dyn Worker>]) -> Vec<Option<u32>> {
        let (events, predicted): (Vec<_>, Vec<_>) = workers
            .iter()
            .map(|worker| {
                let events = self
                    .subscriptions
                    .get(worker.url())
                    .and_then(|s| s.events());
                let predicted = match events {
                    Some((_, true)) => None,
                    _ => self
                        .predictors
                        .get(worker.url())
                        .and_then(|p| p.as_ref().map(Predictor::lane)),
                };
                (events.map(|(lane, _)| lane), predicted)
            })
            .unzip();
        match_lanes(tokens, &events, &predicted)
    }
}

impl PrefixMatchProvider for KvEventMonitor {
    fn tiered_hits(
        &self,
        tokens: &[u32],
        workers: &[Arc<dyn Worker>],
        weights: &TierWeights,
    ) -> Vec<Option<TieredHit>> {
        let device = self.match_workers(tokens, workers);
        let mut hits: Vec<_> = (device.iter())
            .map(|device| device.map(TieredHit::on_device_alone))
            .collect();
        // A tier that counts for nothing holds no tokens, and is left out of the walk. The
        // share groups are walked for the stores under their pools as well: a store's run
        // starts where the copies from the group end, whatever those count for, so that a
        // block a pool of the group holds is never scored as the store's.
        let (shared, dram) = (weights.shared > 0.0, weights.dram > 0.0);
        if shared || dram {
            self.count_shared(tokens, workers, &mut hits);
        }
        if dram {
            self.count_backed(tokens, workers, &mut hits);
            if !shared {
                for hit in hits.iter_mut().flatten() {
                    hit.shared = 0;
                }
            }
        }
        hits
    }

    fn on_routed(&self, tokens: &[u32], worker: &dyn Worker) {
        let url = worker.url();
        let subscribed = match self.subscriptions.get(url) {
            Some(s) if s.events().is_some_and(|(_, exact)| exact) => return,
            subscription => subscription.map(|s| s.partition.clone()),
        };
        // A followed rank's predictions are on its partition.
        let placed = |p: &Predictor| subscribed.as_ref().is_none_or(|s| p.is_in(s));
        match self.predictors.get(url).as_deref() {
            // Not registered, or detached.
            None => return,
            Some(Some(predictor)) if placed(predictor) => {
                predict(predictor, tokens, worker);
                return;
            }
            Some(_) => {}
        }
        let partition = subscribed.unwrap_or_else(|| {
            let pool = worker.worker_type().as_str();
            self.partition(worker.model_id(), pool, PREDICTED_BLOCK_SIZE)
        });
        // Under the entry's lock, so that concurrent routings make one predictor, and a
        // worker detached since makes none.
        let Some(mut entry) = self.predictors.get_mut(url) else {
            return;
        };
        if !entry.as_ref().is_some_and(|p| p.is_in(&partition)) {
            *entry = partition.predict(url);
        }
        if let Some(predictor) = entry.as_ref() {
            predict(predictor, tokens, worker);
        }
    }
}

impl KvEventMonitor {
    /// Sets in `hits` the tokens of `tokens` each worker's engine will copy in from the
    /// pools of the other ranks of its share group, in the order of `workers`, as the
    /// engine does it: one probe, from the first block its device misses, of the blocks
    /// the other pools hold in a row.
    ///
    /// Not bounded here: the room the rank's pool has for the copies. The engine copies no
    /// more blocks than its pool has free, which its report does not say.
    fn count_shared(
        &self,
        tokens: &[u32],
        workers: &[Arc<dyn Worker>],
        hits: &mut [Option<TieredHit>],
    ) {
        // The workers whose rank copies in from another rank of its group, each with its
        // partition, its own lane and those it copies from, and what holds those lanes.
        let (asked, groups): (Vec<usize>, Vec<_>) = (workers.iter().enumerate())
            .filter_map(|(i, worker)| {
                let device = hits[i]?.device;
                let subscription = self.subscriptions.get(worker.url())?;
                Some((i, subscription.copies_from(device)?))
            })
            .unzip();
        if asked.is_empty() {
            return;
        }
        // What holds the lanes is kept to the end of the walk.
        let (copies, _kept): (Vec<Copies>, Vec<Kept>) = groups.into_iter().unzip();
        let held = match_groups(tokens, &copies);
        for (i, held) in asked.into_iter().zip(held) {
            if let Some(hit) = &mut hits[i] {
                hit.shared = held.saturating_sub(hit.device);
            }
        }
    }

    /// Sets in `hits` the tokens of `tokens` each worker's engine will load from the store
    /// under the pools of its share group, in the order of `workers`: the blocks the store
    /// is counted to hold in a row past what `hits` has on the worker's device, its copies
    /// from the group among them, so `count_shared` comes first.
    ///
    /// The engine's one probe takes a block from a pool of its group or from the store
    /// alike. Counted here as the pools' run and then the store's, that is the same run
    /// while the store is counted to hold what the ranks of the group stored.
    fn count_backed(
        &self,
        tokens: &[u32],
        workers: &[Arc<dyn Worker>],
        hits: &mut [Option<TieredHit>],
    ) {
        let (asked, stores): (Vec<usize>, Vec<_>) = (workers.iter().enumerate())
            .filter_map(|(i, worker)| {
                let held = hits[i]?.on_device();
                let subscription = self.subscriptions.get(worker.url())?;
                Some((i, (subscription.loads_from()?, held)))
            })
            .unzip();
        if asked.is_empty() {
            return;
        }
        for (i, dram) in asked.into_iter().zip(match_backed(tokens, &stores)) {
            if let Some(hit) = &mut hits[i] {
                hit.dram = dram;
            }
        }
    }
}

/// Predicts that `worker` holds `tokens`; a prompt dropped as the writer is behind is
/// counted, and warned of once per partition.
fn predict(predictor: &Predictor, tokens: &[u32], worker: &dyn Worker) {
    if predictor.record(tokens) {
        return;
    }
    let pool = worker.worker_type().as_str();
    metrics::counter!(
        names::KV_EVENTS_DROPPED_PREDICTIONS_TOTAL,
        "model" => worker.model_id().to_string(),
        "pool" => pool,
    )
    .increment(1);
    if predictor.first_drop() {
        warn!(
            worker = worker.url(),
            model_id = worker.model_id(),
            pool,
            "Dropping routed prompts from the KV index's predictions: its writer is behind"
        );
    }
}

async fn follow(
    source: KvEventSource,
    dp_rank: u32,
    status: Arc<Mutex<SourceStatus>>,
    holder: Option<Arc<Holder>>,
    donor: Option<Arc<Donor>>,
) {
    let mut options = SocketOptions::default();
    options.no_connect_timeout();
    let mut socket = SubSocket::with_options(options);
    let mut events = socket.monitor();
    let subscribed = async {
        socket.connect(&source.endpoint).await?;
        socket.subscribe(&source.topic).await
    };
    if let Err(e) = subscribed.await {
        warn!(endpoint = %source.endpoint, error = %e, "Cannot follow KV events");
        status.lock().error = Some(e.to_string());
        return;
    }
    status.lock().connected = true;
    let replay = source.replay_endpoint.as_deref();
    // With a store under the pools of its share group, the rank's engine reports as removed
    // from `CPU`, for prompts without media, the first block of a probe that no pool of
    // the group could supply to it and that store did not report holding.
    let followed = Followed::new(source.block_size);
    let followed = match source.store_group() {
        Some(_) => followed.with_store(),
        None => followed,
    };
    let mut rank = Rank {
        dp_rank,
        followed,
        status,
        admission: RankState::of_stream(source.first_batch_holds_events),
        holder,
        donor,
        untold_losses: 0,
        current: false,
    };
    // Connected, and nothing held yet.
    rank.tell_current();
    let mut recv_failed = false;
    loop {
        let message = tokio::select! {
            // A lost connection counts before the batches of the next one.
            biased;
            Some(event) = events.next() => {
                if rank.lost_connection(event) {
                    rank.disconnected();
                }
                continue;
            }
            message = socket.recv() => message,
        };
        let message = match message {
            Ok(message) => {
                recv_failed = false;
                message
            }
            // The socket reconnects by itself.
            Err(e) => {
                if !std::mem::replace(&mut recv_failed, true) {
                    warn!(endpoint = %source.endpoint, error = %e, "Cannot receive KV events; retrying");
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
                continue;
            }
        };
        let Some(batch) = rank.decode(&message.into_vec()) else {
            continue;
        };
        let missing = rank.admit(batch, replay.is_some()).await;
        if let (Some(endpoint), Some((from, batch))) = (replay, missing) {
            rank.recover(endpoint, from, batch, &mut socket, &mut events)
                .await;
        }
    }
}

/// A followed rank: what its stream carried, and where its batches go.
struct Rank {
    dp_rank: u32,
    followed: Followed,
    status: Arc<Mutex<SourceStatus>>,
    admission: RankState,
    holder: Option<Arc<Holder>>,
    /// The rank as the others of its share group copy from it, while its lane is current.
    donor: Option<Arc<Donor>>,
    /// Lost connections `disconnected` has yet to tell the admission of: a replay applies
    /// the live batches that arrived before them first.
    untold_losses: usize,
    /// Whether the rank's lane is what its pool holds now, as its group was last told.
    current: bool,
}

/// The stream's task ends, stopped with the subscription or by a panic: the rank's pool is
/// no longer followed, so the others of its share group stop copying from it.
impl Drop for Rank {
    fn drop(&mut self) {
        if let Some(donor) = &self.donor {
            donor.set(false);
        }
    }
}

impl Rank {
    /// Shows a socket event; true when the connection was lost, and batches with it:
    /// `disconnected` is then due, at once or after the batches that arrived before.
    fn lost_connection(&mut self, event: SocketEvent) -> bool {
        let connected = match event {
            SocketEvent::Connected(..) => true,
            SocketEvent::Disconnected(_) => false,
            _ => return false,
        };
        {
            let mut status = self.status.lock();
            status.connected = connected;
            if !connected {
                status.trust = Trust::Partial;
            }
        }
        if !connected {
            self.untold_losses += 1;
        }
        self.tell_current();
        !connected
    }

    /// Starts the rank over at its next batch, the connection lost since the last.
    fn disconnected(&mut self) {
        self.untold_losses = self.untold_losses.saturating_sub(1);
        self.admission.disconnected();
        self.status.lock().trust = self.admission.trust();
        self.tell_current();
    }

    /// Tells the rank's share group whether its lane is what its pool holds now, when that
    /// changes: the stream is connected, and the lane keeps no blocks of an earlier
    /// connection or of an earlier run of the engine. After a lost connection it does until
    /// the next batch applied, which starts it over; a rank that held nothing yet holds
    /// nothing stale.
    fn tell_current(&mut self) {
        let connected = self.status.lock().connected;
        let current = connected && self.untold_losses == 0 && !self.admission.stale();
        if current != std::mem::replace(&mut self.current, current) {
            if let Some(donor) = &self.donor {
                donor.set(current);
            }
        }
    }

    /// The batch in `[topic, seq, payload]`, or None, counted, if there is none.
    fn decode(&self, frames: &[Bytes]) -> Option<Batch> {
        match batch(frames, &self.followed, self.dp_rank) {
            Ok(batch) => Some(batch),
            Err(e) => {
                let mut status = self.status.lock();
                status.dropped_batches += 1;
                if status.dropped_batches == 1 {
                    warn!(worker = %status.worker, error = %e, "Dropping KV event batches");
                }
                None
            }
        }
    }

    /// Applies the batch unless it was already. A batch with batches missing before it
    /// is returned, with the first missing seq, when `replay`; else they are given up.
    async fn admit(&mut self, (seq, batch): Batch, replay: bool) -> Option<(u64, Batch)> {
        let reset = match self.admission.admit(seq, batch.ts, batch.clears()) {
            Admit::Apply => false,
            Admit::ClearAndApply => true,
            Admit::Duplicate => return None,
            Admit::Missing { from } if replay => {
                // Where the admission saw an engine that restarted, the lane is of its
                // earlier run until the replay starts it over.
                self.tell_current();
                return Some((from, (seq, batch)));
            }
            Admit::Missing { .. } => self.admission.lose(seq, batch.ts) == Admit::ClearAndApply,
        };
        if reset {
            // Nothing is held of the rank from here, and its engine may be another.
            self.followed.start_over();
        }
        let batch = batch.judge(&mut self.followed);
        {
            let mut status = self.status.lock();
            status.kv_cache_group = self.followed.group();
            record(&mut status, self.admission.trust(), seq, &batch, reset);
        }
        // Seq 0 is an engine's first batch: it started, so its device cache is empty, while
        // the store under the pools of its share group is its server's and keeps what the
        // group wrote. The holder is cleared as for lost batches, which tells that store
        // nothing, and the startup clear, which an ATOM publisher's seq 0 is, is left out. A
        // clear after the batch's first event, as a vLLM publisher's seq 0 can hold, and one
        // later in the stream are the rank's own, and tell it.
        let (reset, mut events) = (reset || seq == 0, batch.events);
        if seq == 0 && events.first() == Some(&KvEvent::Cleared) {
            events.remove(0);
        }
        if let Some(holder) = &self.holder {
            holder.write(reset, events).await;
        }
        // A batch that started the lane over is with its writer: the lane is current.
        self.tell_current();
        None
    }

    /// Replays the batches from `from` on, holding the live ones, `first` the earliest,
    /// until the replay ends; then applies those. Batches a failed replay leaves out are
    /// given up.
    async fn recover(
        &mut self,
        endpoint: &str,
        from: u64,
        first: Batch,
        live: &mut SubSocket,
        events: &mut SocketEvents,
    ) {
        let seq = first.0;
        // None: the connection was lost after the batches before it.
        let mut held = VecDeque::from([Some(first)]);
        let replayed = self
            .replay(endpoint, from, seq, live, events, &mut held)
            .await;
        {
            let mut status = self.status.lock();
            status.replays += 1;
            if let Err(e) = &replayed {
                status.failed_replays += 1;
                warn!(worker = %status.worker, from, error = %e, "Cannot replay KV event batches");
            }
        }
        for batch in held {
            match batch {
                Some(batch) => {
                    self.admit(batch, false).await;
                }
                None => self.disconnected(),
            }
        }
    }

    async fn replay(
        &mut self,
        endpoint: &str,
        from: u64,
        first: u64,
        live: &mut SubSocket,
        events: &mut SocketEvents,
        held: &mut VecDeque<Option<Batch>>,
    ) -> Result<(), String> {
        let deadline = tokio::time::Instant::now() + REPLAY_DEADLINE;
        let late = || format!("not done in {REPLAY_DEADLINE:?}");
        let mut dealer = DealerSocket::new();
        let mut request = ZmqMessage::from(Bytes::new());
        request.push_back(Bytes::copy_from_slice(&from.to_be_bytes()));
        let requested = async {
            dealer.connect(endpoint).await?;
            dealer.send(request).await
        };
        tokio::time::timeout_at(deadline, requested)
            .await
            .map_err(|_| late())?
            .map_err(|e| e.to_string())?;
        let mut window_start = None;
        let mut recv_failed = false;
        loop {
            tokio::select! {
                // The live batches of a new connection follow its loss, and drain before replies.
                biased;
                () = tokio::time::sleep_until(deadline) => return Err(late()),
                Some(event) = events.next() => {
                    if self.lost_connection(event) {
                        held.push_back(None);
                    }
                }
                message = live.recv() => {
                    let message = match message {
                        Ok(message) => {
                            recv_failed = false;
                            message
                        }
                        Err(e) => {
                            if !std::mem::replace(&mut recv_failed, true) {
                                let status = self.status.lock();
                                warn!(worker = %status.worker, error = %e, "Cannot receive KV events during a replay");
                            }
                            continue;
                        }
                    };
                    let Some(batch) = self.decode(&message.into_vec()) else {
                        continue;
                    };
                    if held.len() == HELD_BATCHES {
                        return Err(format!("{HELD_BATCHES} live batches arrived first"));
                    }
                    held.push_back(Some(batch));
                }
                reply = dealer.recv() => {
                    let frames = reply.map_err(|e| e.to_string())?.into_vec();
                    let frames = frames.get(1..).unwrap_or_default();
                    if frames.get(1).is_some_and(|seq| seq.as_ref() == REPLAY_DONE) {
                        break;
                    }
                    let Some(batch) = self.decode(frames) else { continue };
                    if let Some((_, batch)) = self.admit(batch, true).await {
                        window_start.get_or_insert(batch.0);
                        self.admit(batch, false).await;
                    }
                }
            }
        }
        if let Some(start) = window_start {
            return Err(format!("the engine kept batches from {start} on"));
        }
        match self.admission.next() {
            Some(next) if next > first => Ok(()),
            _ => Err(format!("batch {first} was not replayed")),
        }
    }
}

/// A message's seq and batch: `[topic, seq as 8 big-endian bytes, payload]`.
fn batch(frames: &[Bytes], followed: &Followed, dp_rank: u32) -> Result<Batch, String> {
    let [_topic, seq, payload] = frames else {
        return Err(format!(
            "{} frames, not [topic, seq, payload]",
            frames.len()
        ));
    };
    let seq = seq.as_ref().try_into().map_err(|_| "seq is not 8 bytes")?;
    let batch = wire::open(payload, followed).map_err(|e| e.to_string())?;
    match batch.dp_rank {
        Some(rank) if rank != dp_rank => Err(format!("a batch of DP rank {rank}")),
        _ => Ok((u64::from_be_bytes(seq), batch)),
    }
}

/// Counts an applied batch; `reset`: the rank's holder was cleared first.
fn record(status: &mut SourceStatus, trust: Trust, seq: u64, batch: &DecodedBatch, reset: bool) {
    if reset {
        info!(worker = %status.worker, seq, last_seq = ?status.last_seq, "KV event stream restarted or lost batches");
        status.resets += 1;
    }
    status.trust = trust;
    status.last_seq = Some(seq);
    let now = SystemTime::now().duration_since(UNIX_EPOCH).ok();
    status.lag_secs = now.map(|now| now.as_secs_f64() - batch.ts);
    status.batches += 1;
    for event in &batch.events {
        match event {
            KvEvent::Stored { blocks, .. } => status.stored_blocks += blocks.len() as u64,
            KvEvent::Removed { hashes } => status.removed_blocks += hashes.len() as u64,
            KvEvent::Missed { hashes } => status.missed_blocks += hashes.len() as u64,
            KvEvent::Cleared => status.clears += 1,
        }
    }
    for &reason in &batch.dropped {
        *status.dropped_events.entry(reason).or_default() += 1;
    }
}

#[cfg(test)]
mod tests {
    use zeromq::{util::PeerIdentity, PubSocket, RouterSocket};

    use super::*;
    use crate::{
        core::BasicWorkerBuilder,
        kv_events::{
            model::{EngineHash, StoredBlock},
            source::KvPoolReport,
            wire::tests::encode,
        },
    };

    const WORKER: &str = "http://127.0.0.1:8000@1";
    const CLEAR: &str = r#"[{"type": "AllBlocksCleared"}]"#;

    /// A batch of DP rank `rank` made now.
    fn payload(events: &str, rank: u32) -> Bytes {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
        encode(&format!("[{:?}, {events}, {rank}]", now.as_secs_f64())).into()
    }

    fn message(frames: impl IntoIterator<Item = Bytes>) -> ZmqMessage {
        ZmqMessage::try_from(frames.into_iter().collect::<Vec<_>>()).unwrap()
    }

    fn seq_frame(seq: u64) -> Bytes {
        Bytes::copy_from_slice(&seq.to_be_bytes())
    }

    async fn send(socket: &mut PubSocket, topic: &str, seq: u64, payload: Bytes) {
        let topic = Bytes::from(topic.to_string());
        socket
            .send(message([topic, seq_frame(seq), payload]))
            .await
            .unwrap();
    }

    async fn publish(socket: &mut PubSocket, topic: &str, seq: u64, events: &str, rank: u32) {
        send(socket, topic, seq, payload(events, rank)).await;
    }

    /// The peer of the next replay request, which must be from `from`.
    async fn request(router: &mut RouterSocket, from: u64) -> Bytes {
        let request = router.recv().await.unwrap().into_vec();
        let [peer, _, start] = &request[..] else {
            panic!("replay request {request:?}");
        };
        assert_eq!(start.as_ref(), from.to_be_bytes());
        peer.clone()
    }

    /// Answers the next replay request, which must be from `from`, with `batches`.
    async fn replay(router: &mut RouterSocket, from: u64, batches: &[(u64, Bytes)]) {
        let peer = request(router, from).await;
        answer(router, &peer, batches).await;
    }

    /// Replays `batches` to `peer`, then ends the replay.
    async fn answer(router: &mut RouterSocket, peer: &Bytes, batches: &[(u64, Bytes)]) {
        for (seq, payload) in batches {
            let frames = [
                peer.clone(),
                Bytes::new(),
                "kv".into(),
                seq_frame(*seq),
                payload.clone(),
            ];
            router.send(message(frames)).await.unwrap();
        }
        let done = [
            peer.clone(),
            Bytes::new(),
            Bytes::new(),
            Bytes::from_static(&REPLAY_DONE),
            Bytes::new(),
        ];
        router.send(message(done)).await.unwrap();
    }

    /// An engine's publisher, bound once its earlier one has let go of the port.
    async fn bind(endpoint: &str) -> PubSocket {
        let mut publisher = PubSocket::new();
        for _ in 0..50 {
            if publisher.bind(endpoint).await.is_ok() {
                return publisher;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("cannot bind {endpoint}");
    }

    fn status(monitor: &KvEventMonitor) -> SourceStatus {
        monitor.sources().remove(0)
    }

    async fn status_once(
        monitor: &KvEventMonitor,
        done: impl Fn(&SourceStatus) -> bool,
    ) -> SourceStatus {
        for _ in 0..500 {
            if done(&status(monitor)) {
                return status(monitor);
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("timed out at {:?}", status(monitor));
    }

    /// Waits until the stream of `worker`, one of several followed, is as `done` says.
    async fn followed(
        monitor: &KvEventMonitor,
        worker: &str,
        done: impl Fn(&SourceStatus) -> bool,
    ) {
        for _ in 0..500 {
            if done(&monitor.subscriptions.get(worker).unwrap().status.lock()) {
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("timed out following {worker}");
    }

    /// Whether the worker's rank is among those its share group copies from: its stream's
    /// task has told the group that its lane is what its pool holds now.
    fn current(monitor: &KvEventMonitor) -> bool {
        let subscription = monitor.subscriptions.get(WORKER).unwrap();
        let member = subscription.member.as_ref().unwrap();
        let own = subscription.holder.as_ref().unwrap().lane().1.bit();
        let donors = member.group.donors.read();
        donors.lanes & own != 0
    }

    /// Waits for the task to tell that the lane is, or is not: it tells after the status
    /// that shows why.
    async fn current_once(monitor: &KvEventMonitor, is_current: bool) {
        for _ in 0..500 {
            if current(monitor) == is_current {
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("lane current not {is_current} at {:?}", status(monitor));
    }

    /// Waits for the writer, which applies a batch after the batch is counted, to leave the
    /// rank with `blocks` indexed, the first `hit` tokens of 1..=10 among them.
    async fn indexed(monitor: &KvEventMonitor, blocks: u64, hit: u32) {
        let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new(WORKER).build());
        let tokens: Vec<u32> = (1..=10).collect();
        for _ in 0..500 {
            let matched = monitor.match_workers(&tokens, std::slice::from_ref(&worker));
            if status(monitor).indexed_blocks == Some(blocks) && matched == [Some(hit)] {
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("not indexed at {:?}", status(monitor));
    }

    /// Publishes the startup clear, as an ATOM publisher does at seq 0, until `done` holds:
    /// what is published before a subscription reaches the publisher is lost.
    async fn clear_until(
        publisher: &mut PubSocket,
        monitor: &KvEventMonitor,
        done: impl Fn(&SourceStatus) -> bool,
    ) -> SourceStatus {
        for _ in 0..500 {
            publish(publisher, "kv", 0, CLEAR, 1).await;
            tokio::time::sleep(Duration::from_millis(20)).await;
            if done(&status(monitor)) {
                // Lets a clear still in flight arrive.
                tokio::time::sleep(Duration::from_millis(100)).await;
                return status(monitor);
            }
        }
        panic!("no KV events at {:?}", status(monitor));
    }

    fn free_endpoint() -> String {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        format!("tcp://{}", listener.local_addr().unwrap())
    }

    /// What the policies are told of `prompt` at `workers` where no lower tier counts:
    /// each one's device tier, nothing copied in from a share group, and nothing in a
    /// store, which is not the index's to tell.
    fn told(
        monitor: &KvEventMonitor,
        prompt: &[u32],
        workers: &[Arc<dyn Worker>],
    ) -> Vec<Option<u32>> {
        let device = |hit: TieredHit| {
            assert_eq!((hit.shared, hit.stored), (0, Some(0)));
            hit.device
        };
        let hits = monitor.tiered_hits(prompt, workers, &TierWeights::default());
        hits.into_iter().map(|hit| hit.map(device)).collect()
    }

    /// Waits for the writers to apply the prompts routed, until the policies are told
    /// that `workers` hold `hits`.
    async fn matched(
        monitor: &KvEventMonitor,
        prompt: &[u32],
        workers: &[Arc<dyn Worker>],
        hits: &[Option<u32>],
    ) {
        for _ in 0..500 {
            if told(monitor, prompt, workers) == hits {
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(told(monitor, prompt, workers), hits);
    }

    /// Marks the streams of `workers` connected and their lanes current, as a publisher
    /// that bound would have: the ranks of a share group copy from a rank only then.
    fn connect(monitor: &KvEventMonitor, workers: &[String], connected: bool) {
        for worker in workers {
            let subscription = monitor.subscriptions.get(worker).unwrap();
            subscription.status.lock().connected = connected;
            let member = subscription.member.as_ref();
            if let Some(donor) = member.and_then(|member| member.donor.as_ref()) {
                donor.set(connected);
            }
        }
    }

    /// Rank 1 of a connected worker, its batches counted but not indexed.
    fn rank() -> Rank {
        let status = SourceStatus {
            worker: WORKER.into(),
            connected: true,
            ..Default::default()
        };
        Rank {
            dp_rank: 1,
            followed: Followed::new(4),
            status: Arc::new(Mutex::new(status)),
            admission: RankState::default(),
            holder: None,
            donor: None,
            untold_losses: 0,
            current: false,
        }
    }

    fn lost() -> SocketEvent {
        SocketEvent::Disconnected(PeerIdentity::new())
    }

    /// The socket's report of a connection that is back.
    fn back() -> SocketEvent {
        let endpoint = "tcp://127.0.0.1:1".parse().unwrap();
        SocketEvent::Connected(endpoint, PeerIdentity::new())
    }

    fn decoded(seq: u64, payload: &Bytes) -> Batch {
        let frames = [Bytes::new(), seq_frame(seq), payload.clone()];
        batch(&frames, &Followed::new(4), 1).unwrap()
    }

    #[tokio::test]
    async fn a_rank_stream_is_followed_from_attach_to_detach() {
        let endpoint = free_endpoint();
        let monitor = KvEventMonitor::start().unwrap();
        // In a share group, which the stream's task tells when to copy from the rank.
        let kv_pool = Some(KvPoolReport {
            backend: "umbp_pool".into(),
            address: "unix:///a".into(),
            group: "atom-5f0e3c9a2b7d41e6".into(),
            transport: "ipc".into(),
            share_ratio: 1.0,
            fetch: true,
            store: String::new(),
        });
        let source = KvEventSource {
            endpoint: endpoint.clone(),
            topic: "kv".into(),
            block_size: 4,
            kv_pool,
            ..Default::default()
        };
        // Registered before its engine binds, as a worker whose HTTP server is up first.
        monitor.attach(WORKER, "model", "regular", 1, source);
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(!status(&monitor).connected);
        // No stream has reached the lane yet.
        assert!(!current(&monitor));
        let mut publisher = bind(&endpoint).await;
        let base = clear_until(&mut publisher, &monitor, |s| s.batches > 0).await;
        assert_eq!((base.trust, base.last_seq), (Trust::Exact, Some(0)));

        let stored = r#"[{"type": "BlockStored", "block_hashes": [11, 12], "token_ids": [1, 2, 3, 4, 5, 6, 7, 8], "block_size": 4, "medium": "GPU"}]"#;
        let removed = r#"[{"type": "BlockRemoved", "block_hashes": [11], "medium": "GPU"},
            {"type": "BlockRemoved", "block_hashes": [12], "medium": "CPU"}]"#;
        publish(&mut publisher, "kv", 1, stored, 1).await;
        publish(&mut publisher, "other", 2, stored, 1).await;
        indexed(&monitor, 2, 8).await;
        // The stream's task tells the rank's share group, whose walk copies from it then.
        current_once(&monitor, true).await;
        // Without its first block, the chain matches nothing.
        publish(&mut publisher, "kv", 2, removed, 1).await;
        indexed(&monitor, 1, 0).await;
        // The gap before seq 5 clears the holder before the blocks are stored again.
        publish(&mut publisher, "kv", 3, stored, 7).await;
        publish(&mut publisher, "kv", 5, stored, 1).await;
        indexed(&monitor, 2, 8).await;
        let status = status_once(&monitor, |s| s.last_seq == Some(5)).await;
        assert_eq!(status.batches - base.batches, 3);
        assert_eq!((status.stored_blocks, status.removed_blocks), (4, 1));
        assert_eq!(
            (status.dropped_batches, status.resets - base.resets),
            (1, 1)
        );
        assert_eq!(
            status.dropped_events,
            BTreeMap::from([(DropReason::Tier, 1)])
        );
        assert_eq!(status.trust, Trust::Partial);

        // A restarted engine binds again and starts over at seq 0.
        drop(publisher);
        status_once(&monitor, |s| !s.connected).await;
        current_once(&monitor, false).await;
        let mut publisher = bind(&endpoint).await;
        // The connection is back before a batch is: the lane is still the earlier run's.
        status_once(&monitor, |s| s.connected).await;
        assert!(!current(&monitor));
        let restarted = clear_until(&mut publisher, &monitor, |s| s.last_seq == Some(0)).await;
        assert!(restarted.connected && restarted.resets > status.resets);
        assert_eq!(restarted.trust, Trust::Exact);
        current_once(&monitor, true).await;
        // Batches may be lost from the moment the connection is.
        drop(publisher);
        let lost = status_once(&monitor, |s| !s.connected).await;
        assert_eq!(lost.trust, Trust::Partial);
        current_once(&monitor, false).await;

        monitor.detach(WORKER);
        assert!(monitor.sources().is_empty());
    }

    #[tokio::test]
    async fn missed_batches_are_replayed_while_the_engine_keeps_them() {
        let (endpoint, replay_endpoint) = (free_endpoint(), free_endpoint());
        let mut router = RouterSocket::new();
        router.bind(&replay_endpoint).await.unwrap();
        let mut publisher = bind(&endpoint).await;
        let monitor = KvEventMonitor::start().unwrap();
        let source = KvEventSource {
            endpoint,
            topic: "kv".into(),
            block_size: 4,
            replay_endpoint: Some(replay_endpoint),
            ..Default::default()
        };
        monitor.attach(WORKER, "model", "regular", 1, source);
        let base = clear_until(&mut publisher, &monitor, |s| s.batches > 0).await;
        let first = r#"[{"type": "BlockStored", "block_hashes": [11], "token_ids": [1, 2, 3, 4], "block_size": 4, "medium": "GPU"}]"#;
        let second = r#"[{"type": "BlockStored", "block_hashes": [12], "parent_block_hash": 11, "token_ids": [5, 6, 7, 8], "block_size": 4, "medium": "GPU"}]"#;
        publish(&mut publisher, "kv", 1, first, 1).await;
        indexed(&monitor, 1, 4).await;

        // seq 2 never arrives live; seq 3 waits for its replay, then is a duplicate.
        let third = payload("[]", 1);
        send(&mut publisher, "kv", 3, third.clone()).await;
        replay(&mut router, 2, &[(2, payload(second, 1)), (3, third)]).await;
        indexed(&monitor, 2, 8).await;
        let filled = status_once(&monitor, |s| s.replays == 1 && s.last_seq == Some(3)).await;
        assert_eq!(filled.batches - base.batches, 3);
        assert_eq!((filled.failed_replays, filled.resets), (0, base.resets));
        assert_eq!(filled.trust, Trust::Exact);

        // The engine no longer keeps seq 4: the rank starts over from what it kept.
        let sixth = payload("[]", 1);
        send(&mut publisher, "kv", 6, sixth.clone()).await;
        replay(&mut router, 4, &[(5, payload(first, 1)), (6, sixth)]).await;
        indexed(&monitor, 1, 4).await;
        let lost = status_once(&monitor, |s| s.replays == 2 && s.last_seq == Some(6)).await;
        assert_eq!((lost.failed_replays, lost.resets), (1, base.resets + 1));
        assert_eq!(lost.trust, Trust::Partial);
    }

    /// A source says whether its stream's seq 0 holds events. A vLLM worker's does: joined at
    /// seq 1 without a replay endpoint, its rank is a lower bound of the engine's cache. An
    /// ATOM worker's seq 0 is the startup clear, and the same stream is whole.
    #[tokio::test]
    async fn a_source_whose_first_batch_holds_events_is_not_whole_from_its_second() {
        let second = r#"[{"type": "BlockStored", "block_hashes": [11], "token_ids": [1, 2, 3, 4], "block_size": 4, "medium": "GPU"}]"#;
        for (first_batch_holds_events, trust) in [(true, Trust::Partial), (false, Trust::Exact)] {
            let endpoint = free_endpoint();
            let mut publisher = bind(&endpoint).await;
            let monitor = KvEventMonitor::start().unwrap();
            let source = KvEventSource {
                endpoint,
                topic: "kv".into(),
                block_size: 4,
                first_batch_holds_events,
                ..Default::default()
            };
            monitor.attach(WORKER, "model", "regular", 1, source);
            // seq 0 went out before the router joined: seq 1 is the first batch it sees,
            // sent until the subscription has arrived, the later copies duplicates.
            let batch = payload(second, 1);
            for _ in 0..500 {
                send(&mut publisher, "kv", 1, batch.clone()).await;
                tokio::time::sleep(Duration::from_millis(20)).await;
                if status(&monitor).batches > 0 {
                    break;
                }
            }
            let joined = status_once(&monitor, |s| s.last_seq == Some(1)).await;
            assert_eq!(
                (joined.trust, joined.batches, joined.resets, joined.replays),
                (trust, 1, 0, 0),
                "{first_batch_holds_events}"
            );
            monitor.detach(WORKER);
        }
    }

    /// A rank whose stream's seq 0 holds events, joined at seq 1, asks for seq 0. Where the
    /// engine keeps it the rank is exact with both batches; where the engine keeps batches
    /// from seq 1 on, and where it keeps none, the rank is a lower bound of its cache.
    #[tokio::test]
    async fn a_rank_joined_at_seq_1_has_seq_0_replayed_where_the_engine_keeps_it() {
        let (first, second) = (payload("[]", 1), payload("[]", 1));
        // Built and then changed: `Rank` drops its donor, so no field moves out of one.
        let vllm = || {
            let mut vllm = rank();
            vllm.admission = RankState::of_stream(true);
            vllm
        };
        let endpoint = free_endpoint();
        let mut router = RouterSocket::new();
        router.bind(&endpoint).await.unwrap();
        let both = vec![(0, first.clone()), (1, second.clone())];
        let from_second = vec![(1, second.clone())];
        for (kept, failed, batches, trust) in [
            (both, 0, 2, Trust::Exact),
            (from_second, 1, 1, Trust::Partial),
        ] {
            let mut joined = vllm();
            let (from, held) = joined.admit(decoded(1, &second), true).await.unwrap();
            assert_eq!((from, held.0), (0, 1));
            let mut live = SubSocket::new();
            let (_lost, mut events) = futures::channel::mpsc::channel(1);
            let recovered = joined.recover(&endpoint, from, held, &mut live, &mut events);
            tokio::join!(recovered, replay(&mut router, 0, &kept));
            let status = joined.status.lock().clone();
            assert_eq!(
                (status.replays, status.failed_replays, status.resets),
                (1, failed, 0)
            );
            assert_eq!(
                (status.last_seq, status.batches, status.trust),
                (Some(1), batches, trust)
            );
        }
        // Without a replay endpoint the batch is applied and the batch before it given up.
        let mut given_up = vllm();
        assert!(given_up.admit(decoded(1, &second), false).await.is_none());
        let status = given_up.status.lock().clone();
        assert_eq!(
            (status.last_seq, status.batches, status.trust, status.resets),
            (Some(1), 1, Trust::Partial, 0)
        );
        // An ATOM rank joined at seq 1 has missed its engine's startup clear alone.
        let mut atom = rank();
        assert!(atom.admit(decoded(1, &second), true).await.is_none());
        assert_eq!(atom.status.lock().trust, Trust::Exact);
    }

    /// A replay the engine never ends is given up at its deadline, with the batches it was
    /// to fill in.
    #[tokio::test]
    async fn a_replay_that_never_ends_is_given_up_at_its_deadline() {
        let endpoint = free_endpoint();
        let mut router = RouterSocket::new();
        router.bind(&endpoint).await.unwrap();
        let mut rank = rank();
        rank.admit(decoded(0, &payload(CLEAR, 1)), true).await;
        let (from, first) = rank
            .admit(decoded(2, &payload("[]", 1)), true)
            .await
            .unwrap();
        let mut live = SubSocket::new();
        let (_lost, mut events) = futures::channel::mpsc::channel(1);
        let recovered = rank.recover(&endpoint, from, first, &mut live, &mut events);
        let expired = async {
            request(&mut router, 1).await;
            // Paused, the clock skips to the deadline once nothing else is due.
            tokio::time::pause();
        };
        tokio::join!(recovered, expired);
        let status = rank.status.lock().clone();
        assert_eq!(
            (status.replays, status.failed_replays, status.resets),
            (1, 1, 1)
        );
        assert_eq!((status.last_seq, status.trust), (Some(2), Trust::Partial));
    }

    /// A connection lost during a replay leaves the rank partial once the replay is
    /// applied, and its next batch clears its holder.
    #[tokio::test]
    async fn a_connection_lost_during_a_replay_leaves_the_rank_partial() {
        let endpoint = free_endpoint();
        let mut router = RouterSocket::new();
        router.bind(&endpoint).await.unwrap();
        let mut rank = rank();
        rank.admit(decoded(0, &payload(CLEAR, 1)), true).await;
        let second = payload("[]", 1);
        let (from, first) = rank.admit(decoded(2, &second), true).await.unwrap();
        let mut live = SubSocket::new();
        let (mut lost, mut events) = futures::channel::mpsc::channel(1);
        let recovered = rank.recover(&endpoint, from, first, &mut live, &mut events);
        let answered = async {
            let peer = request(&mut router, 1).await;
            let disconnected = SocketEvent::Disconnected(PeerIdentity::new());
            lost.try_send(disconnected).unwrap();
            let batches = [(1, payload("[]", 1)), (2, second.clone())];
            answer(&mut router, &peer, &batches).await;
        };
        tokio::join!(recovered, answered);
        let status = rank.status.lock().clone();
        assert_eq!(
            (status.replays, status.failed_replays, status.resets),
            (1, 0, 0)
        );
        assert_eq!(
            (status.last_seq, status.trust, status.connected),
            (Some(2), Trust::Partial, false)
        );
        rank.admit(decoded(3, &payload("[]", 1)), false).await;
        assert_eq!(rank.status.lock().resets, 1);
    }

    /// A hybrid model's store, which names its full-attention group, and a removal of it.
    fn group_store(group: u32, hashes: &str, tokens: &str) -> String {
        format!(
            r#"[{{"type": "BlockStored", "block_hashes": {hashes}, "token_ids": {tokens}, "block_size": 4, "medium": "GPU", "group_idx": {group}, "kv_cache_spec_kind": "mla_attention"}}]"#
        )
    }

    fn group_removal(group: u32, hash: u64) -> String {
        format!(
            r#"[{{"type": "BlockRemoved", "block_hashes": [{hash}], "medium": "GPU", "group_idx": {group}}}]"#
        )
    }

    /// A live batch held behind a replay is judged once the batches replayed are applied:
    /// its removal arrived before the store that names its group, and is of that group.
    #[tokio::test]
    async fn a_batch_held_behind_a_replay_is_judged_after_the_batches_replayed() {
        let (endpoint, replay_endpoint) = (free_endpoint(), free_endpoint());
        let mut router = RouterSocket::new();
        router.bind(&replay_endpoint).await.unwrap();
        let mut publisher = bind(&endpoint).await;
        let monitor = KvEventMonitor::start().unwrap();
        let source = KvEventSource {
            endpoint,
            topic: "kv".into(),
            block_size: 4,
            replay_endpoint: Some(replay_endpoint),
            ..Default::default()
        };
        monitor.attach(WORKER, "model", "regular", 1, source);
        let base = clear_until(&mut publisher, &monitor, |s| s.batches > 0).await;
        assert_eq!(base.kv_cache_group, None);

        // seq 1, the store that names group 4, never arrives live. seq 2 asks for its
        // replay, and seq 3, the removal, arrives before the replay does.
        let second = payload("[]", 1);
        send(&mut publisher, "kv", 2, second.clone()).await;
        let peer = request(&mut router, 1).await;
        publish(&mut publisher, "kv", 3, &group_removal(4, 12), 1).await;
        tokio::time::sleep(Duration::from_millis(200)).await;
        let stored = group_store(4, "[11, 12]", "[1, 2, 3, 4, 5, 6, 7, 8]");
        answer(&mut router, &peer, &[(1, payload(&stored, 1)), (2, second)]).await;

        indexed(&monitor, 1, 4).await;
        let status = status_once(&monitor, |s| s.replays == 1 && s.last_seq == Some(3)).await;
        assert_eq!((status.failed_replays, status.resets), (0, base.resets));
        assert_eq!(status.kv_cache_group, Some(4));
        assert_eq!((status.stored_blocks, status.removed_blocks), (2, 1));
        assert_eq!(status.dropped_events, BTreeMap::new());
    }

    /// A store that is left out names no group: a rank's first store, of group 2 and of a
    /// full-attention kind, is malformed, and its next, of group 4, is whole. Group 4 is the
    /// one followed, its block indexed and matched, and the first store counted as dropped.
    #[tokio::test]
    async fn a_store_left_out_leaves_the_group_to_the_next_store() {
        let endpoint = free_endpoint();
        let mut publisher = bind(&endpoint).await;
        let monitor = KvEventMonitor::start().unwrap();
        let source = KvEventSource {
            endpoint,
            topic: "kv".into(),
            block_size: 4,
            ..Default::default()
        };
        monitor.attach(WORKER, "model", "regular", 1, source);
        let base = clear_until(&mut publisher, &monitor, |s| s.batches > 0).await;

        // Seven tokens are not two blocks of 4.
        let malformed = group_store(2, "[21, 22]", "[1, 2, 3, 4, 5, 6, 7]");
        publish(&mut publisher, "kv", 1, &malformed, 1).await;
        let status = status_once(&monitor, |s| s.last_seq == Some(1)).await;
        assert_eq!(status.kv_cache_group, None);
        let whole = group_store(4, "[41]", "[1, 2, 3, 4]");
        publish(&mut publisher, "kv", 2, &whole, 1).await;

        indexed(&monitor, 1, 4).await;
        let status = status_once(&monitor, |s| s.last_seq == Some(2)).await;
        assert_eq!(status.kv_cache_group, Some(4));
        assert_eq!((status.trust, status.resets), (Trust::Exact, base.resets));
        assert_eq!((status.stored_blocks, status.indexed_blocks), (1, Some(1)));
        let dropped = BTreeMap::from([(DropReason::Decode, 1)]);
        assert_eq!(status.dropped_events, dropped);
    }

    /// A rank that starts over forgets the group its stores named: the engine that follows
    /// may give its full-attention group another index.
    #[tokio::test]
    async fn a_rank_that_starts_over_names_its_group_anew() {
        let mut rank = rank();
        let stored = |group| payload(&group_store(group, "[11]", "[1, 2, 3, 4]"), 1);
        rank.admit(decoded(0, &payload(CLEAR, 1)), false).await;
        rank.admit(decoded(1, &stored(4)), false).await;
        assert_eq!(rank.status.lock().kv_cache_group, Some(4));

        // The connection is lost and the engine restarts, its stream at seq 0 again.
        rank.disconnected();
        rank.admit(decoded(0, &payload(CLEAR, 1)), false).await;
        assert_eq!(rank.status.lock().kv_cache_group, None);
        rank.admit(decoded(1, &stored(2)), false).await;
        let status = rank.status.lock().clone();
        assert_eq!((status.kv_cache_group, status.resets), (Some(2), 1));
        assert_eq!(status.stored_blocks, 2);
        assert_eq!(status.dropped_events, BTreeMap::new());
    }

    #[tokio::test]
    async fn a_stream_that_cannot_start_keeps_its_lane_and_matches_nothing() {
        const OTHER: &str = "http://127.0.0.1:8001@1";
        let monitor = KvEventMonitor::start().unwrap();
        let source = |endpoint: &str| KvEventSource {
            endpoint: endpoint.into(),
            topic: "kv".into(),
            block_size: 4,
            ..Default::default()
        };
        monitor.attach(WORKER, "model", "regular", 1, source("not an endpoint"));
        status_once(&monitor, |s| s.error.is_some()).await;
        // Time for a lane given up too early to be freed by the writer.
        tokio::time::sleep(Duration::from_millis(100)).await;
        monitor.attach(OTHER, "model", "regular", 1, source("tcp://127.0.0.1:1"));
        let lane = |worker: &str| {
            let subscription = monitor.subscriptions.get(worker).unwrap();
            subscription.holder.as_ref().unwrap().lane().1
        };
        assert_ne!(lane(WORKER), lane(OTHER));
        let workers: Vec<Arc<dyn Worker>> = [WORKER, OTHER]
            .map(|url| Arc::new(BasicWorkerBuilder::new(url).build()) as Arc<dyn Worker>)
            .into();
        assert_eq!(
            monitor.match_workers(&[1, 2, 3, 4], &workers),
            [None, Some(0)]
        );
    }

    /// Exact events answer alone, partial ones are raised to the prompts routed to the
    /// worker, and those alone match a worker without events.
    #[tokio::test]
    async fn routed_prompts_raise_partial_events_and_stand_in_for_missing_ones() {
        const OTHER: &str = "http://127.0.0.1:8001@1";
        const UNFOLLOWED: &str = "http://127.0.0.1:8002";
        let monitor = KvEventMonitor::start().unwrap();
        let source = |endpoint: &str| KvEventSource {
            endpoint: endpoint.into(),
            topic: "kv".into(),
            block_size: 4,
            ..Default::default()
        };
        // One stream cannot start; the other waits for its engine, its trust partial.
        monitor.attach(WORKER, "model", "regular", 1, source("not an endpoint"));
        monitor.attach(OTHER, "model", "regular", 1, source("tcp://127.0.0.1:1"));
        monitor.register(UNFOLLOWED);
        status_once(&monitor, |s| s.error.is_some()).await;
        let workers: Vec<Arc<dyn Worker>> = [WORKER, OTHER, UNFOLLOWED]
            .map(|url| Arc::new(BasicWorkerBuilder::new(url).build()) as Arc<dyn Worker>)
            .into();
        let prompt: Vec<u32> = (1..=40).collect();
        for worker in &workers {
            monitor.on_routed(&prompt, worker.as_ref());
        }
        // Blocks of 4 short of the last token, and of 16 for the worker without events.
        matched(&monitor, &prompt, &workers, &[Some(36), Some(36), Some(32)]).await;
        monitor
            .subscriptions
            .get(OTHER)
            .unwrap()
            .status
            .lock()
            .trust = Trust::Exact;
        let exact = [Some(36), Some(0), Some(32)];
        assert_eq!(monitor.match_workers(&prompt, &workers), exact);

        monitor.detach(UNFOLLOWED);
        let removed = [Some(36), Some(0), None];
        assert_eq!(monitor.match_workers(&prompt, &workers), removed);
    }

    /// The followed ranks that are in a share group.
    fn grouped(monitor: &KvEventMonitor) -> usize {
        let subscriptions = monitor.subscriptions.iter();
        subscriptions.filter(|s| s.member.is_some()).count()
    }

    /// Where a share group's tokens count, a rank's engine copies in what the other
    /// followed ranks of its group hold, block by block; not what ranks of another group,
    /// or of none, hold. Where they count for nothing, the groups are left out.
    #[tokio::test]
    async fn a_rank_holds_what_its_share_group_holds() {
        let monitor = KvEventMonitor::start().unwrap();
        let pool = |address: &str| {
            Some(KvPoolReport {
                backend: "umbp_pool".into(),
                address: address.into(),
                group: "atom-5f0e3c9a2b7d41e6".into(),
                transport: "ipc".into(),
                share_ratio: 1.0,
                fetch: true,
                store: String::new(),
            })
        };
        let pools = [
            pool("unix:///a"),
            pool("unix:///a"),
            pool("unix:///b"),
            None,
        ];
        let urls: Vec<String> = (0..4)
            .map(|rank| format!("http://127.0.0.1:8000@{rank}"))
            .collect();
        // Its engine never binds, so only the test writes the rank's lane.
        let source = |kv_pool| KvEventSource {
            endpoint: "tcp://127.0.0.1:1".into(),
            topic: "kv".into(),
            block_size: 4,
            kv_pool,
            ..Default::default()
        };
        for (rank, (url, kv_pool)) in urls.iter().zip(pools).enumerate() {
            monitor.attach(url, "model", "regular", rank as u32, source(kv_pool));
        }
        // Following a rank again replaces its subscription.
        monitor.attach(&urls[0], "model", "regular", 0, source(pool("unix:///a")));
        assert_eq!(grouped(&monitor), 3);
        connect(&monitor, &urls, true);
        let prompt: Vec<u32> = (1..=13).collect();
        let stored = |blocks: usize| KvEvent::Stored {
            parent: None,
            blocks: (0..blocks)
                .map(|b| StoredBlock {
                    hash: EngineHash(b as u64 + 1),
                    tokens: prompt[b * 4..(b + 1) * 4].into(),
                })
                .collect(),
        };
        for (rank, blocks) in [(0, 2), (2, 3), (3, 3)] {
            let subscription = monitor.subscriptions.get(&urls[rank]).unwrap();
            let holder = subscription.holder.clone().unwrap();
            drop(subscription);
            holder.write(false, vec![stored(blocks)]).await;
        }
        let workers: Vec<Arc<dyn Worker>> = (urls.iter())
            .map(|url| Arc::new(BasicWorkerBuilder::new(url).build()) as Arc<dyn Worker>)
            .collect();
        let device = [Some(8), Some(0), Some(12), Some(12)];
        matched(&monitor, &prompt, &workers, &device).await;
        // Each rank's hit where a token copied in counts `shared`.
        let hits = |shared: f64| {
            let weights = TierWeights {
                shared,
                ..Default::default()
            };
            monitor.tiered_hits(&prompt, &workers, &weights)
        };
        let hit = |device, shared| {
            Some(TieredHit {
                device,
                shared,
                dram: 0,
                stored: Some(0),
            })
        };
        let own = [hit(8, 0), hit(0, 0), hit(12, 0), hit(12, 0)];
        assert_eq!(hits(0.0), own);
        // Rank 1 copies in the 8 tokens rank 0 holds.
        let copied = [hit(8, 0), hit(0, 8), hit(12, 0), hit(12, 0)];
        assert_eq!(hits(0.9), copied);
        // Without another followed rank in its group, no rank copies anything in.
        monitor.detach(&urls[1]);
        assert_eq!(grouped(&monitor), 2);
        assert_eq!(hits(0.9), [hit(8, 0), None, hit(12, 0), hit(12, 0)]);
    }

    /// A rank copies in from the ranks of its group in its own partition, and from no other:
    /// a prefill and a decode rank on one UMBP server are one group in two partitions. The
    /// decode rank's lane has the id that a prefill rank of no group has among the prefill
    /// ranks, and what that rank holds is not counted as the group's.
    #[tokio::test]
    async fn a_rank_copies_nothing_in_from_its_group_in_another_partition() {
        let monitor = KvEventMonitor::start().unwrap();
        let pool = || {
            Some(KvPoolReport {
                backend: "umbp_pool".into(),
                address: "unix:///a".into(),
                group: "atom-5f0e3c9a2b7d41e6".into(),
                transport: "ipc".into(),
                share_ratio: 1.0,
                fetch: true,
                store: String::new(),
            })
        };
        // Its engine never binds, so only the test writes the rank's lane.
        let source = |kv_pool| KvEventSource {
            endpoint: "tcp://127.0.0.1:1".into(),
            topic: "kv".into(),
            block_size: 4,
            kv_pool,
            ..Default::default()
        };
        // A prefill rank of no group, then the two ranks of the group: prefill and decode.
        let urls = [
            "http://127.0.0.1:8000@0",
            "http://127.0.0.1:8000@1",
            "http://127.0.0.1:8001@0",
        ]
        .map(String::from);
        monitor.attach(&urls[0], "model", "prefill", 0, source(None));
        monitor.attach(&urls[1], "model", "prefill", 1, source(pool()));
        monitor.attach(&urls[2], "model", "decode", 0, source(pool()));
        assert_eq!(grouped(&monitor), 2);
        connect(&monitor, &urls, true);
        let lane = |url: &String| {
            let subscription = monitor.subscriptions.get(url).unwrap();
            subscription.holder.as_ref().unwrap().lane()
        };
        let (lone, copier, donor) = (lane(&urls[0]), lane(&urls[1]), lane(&urls[2]));
        assert!(Arc::ptr_eq(&lone.0, &copier.0) && !Arc::ptr_eq(&lone.0, &donor.0));
        assert_eq!(donor.1, lone.1);
        assert_ne!(donor.1, copier.1);
        // The lone rank and the decode rank each hold the prompt's three blocks.
        let prompt: Vec<u32> = (1..=13).collect();
        let stored = || KvEvent::Stored {
            parent: None,
            blocks: (0..3)
                .map(|b| StoredBlock {
                    hash: EngineHash(b as u64 + 1),
                    tokens: prompt[b * 4..(b + 1) * 4].into(),
                })
                .collect(),
        };
        for rank in [0, 2] {
            let subscription = monitor.subscriptions.get(&urls[rank]).unwrap();
            let holder = subscription.holder.clone().unwrap();
            drop(subscription);
            holder.write(false, vec![stored()]).await;
        }
        let workers: Vec<Arc<dyn Worker>> = (urls.iter())
            .map(|url| Arc::new(BasicWorkerBuilder::new(url).build()) as Arc<dyn Worker>)
            .collect();
        let device = [Some(12), Some(0), Some(12)];
        matched(&monitor, &prompt, &workers, &device).await;
        let counted = TierWeights {
            shared: 0.9,
            ..Default::default()
        };
        let hit = |device| {
            Some(TieredHit {
                device,
                shared: 0,
                dram: 0,
                stored: Some(0),
            })
        };
        // The prefill rank of the group copies nothing in: its group's other rank is not
        // in its partition, and the lone rank, whose lane has that rank's id, is not in
        // its group.
        let hits = monitor.tiered_hits(&prompt, &workers, &counted);
        assert_eq!(hits, [hit(12), hit(0), hit(12)]);
    }

    /// A rank is not one of the ranks it copies from: its own lane is left out of its peers',
    /// so the one probe of its group ends where no other pool holds a block. A rank that
    /// holds the prompt's second block, beside a peer that holds the first and the third,
    /// copies the first and then finds its own second; the third is past the probe's end.
    #[tokio::test]
    async fn a_rank_is_not_counted_among_the_ranks_it_copies_from() {
        let monitor = KvEventMonitor::start().unwrap();
        let urls: Vec<String> = (0..2)
            .map(|rank| format!("http://127.0.0.1:8000@{rank}"))
            .collect();
        for (rank, url) in urls.iter().enumerate() {
            // Its engine never binds, so only the test writes the rank's lane.
            let source = KvEventSource {
                endpoint: "tcp://127.0.0.1:1".into(),
                topic: "kv".into(),
                block_size: 4,
                kv_pool: Some(KvPoolReport {
                    backend: "umbp_pool".into(),
                    address: "unix:///a".into(),
                    group: "atom-5f0e3c9a2b7d41e6".into(),
                    transport: "ipc".into(),
                    share_ratio: 1.0,
                    fetch: true,
                    store: String::new(),
                }),
                ..Default::default()
            };
            monitor.attach(url, "model", "regular", rank as u32, source);
        }
        connect(&monitor, &urls, true);
        let prompt: Vec<u32> = (1..=13).collect();
        // The first `blocks` blocks of the prompt's chain, then the block at `gone` removed.
        let held = |blocks: usize, gone: u64| {
            let stored = KvEvent::Stored {
                parent: None,
                blocks: (0..blocks)
                    .map(|b| StoredBlock {
                        hash: EngineHash(b as u64 + 1),
                        tokens: prompt[b * 4..(b + 1) * 4].into(),
                    })
                    .collect(),
            };
            let removed = KvEvent::Removed {
                hashes: vec![EngineHash(gone + 1)],
            };
            vec![stored, removed]
        };
        // Rank 0 holds the first and the third block, rank 1 the second.
        for (rank, events) in [(0, held(3, 1)), (1, held(2, 0))] {
            let subscription = monitor.subscriptions.get(&urls[rank]).unwrap();
            let holder = subscription.holder.clone().unwrap();
            drop(subscription);
            holder.write(false, events).await;
        }
        // The writer counts a rank's blocks once it has applied the rank's batch.
        let indexed = || -> Vec<Option<u64>> {
            let sources = monitor.sources();
            sources.iter().map(|source| source.indexed_blocks).collect()
        };
        for _ in 0..500 {
            if indexed() == [Some(2), Some(1)] {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(indexed(), [Some(2), Some(1)]);
        let workers: Vec<Arc<dyn Worker>> = (urls.iter())
            .map(|url| Arc::new(BasicWorkerBuilder::new(url).build()) as Arc<dyn Worker>)
            .collect();
        matched(&monitor, &prompt, &workers, &[Some(4), Some(0)]).await;
        let counted = TierWeights {
            shared: 0.9,
            ..Default::default()
        };
        let hit = |device, shared| {
            Some(TieredHit {
                device,
                shared,
                dram: 0,
                stored: Some(0),
            })
        };
        // Rank 1 copies the first block from rank 0 and finds its own second after it; its
        // probe ended there, so rank 0's third is not reached. Rank 0 copies rank 1's
        // second and finds its own third.
        let hits = monitor.tiered_hits(&prompt, &workers, &counted);
        assert_eq!(hits, [hit(4, 8), hit(0, 8)]);
    }

    /// A rank whose stream cannot start takes no part in its share group: nothing of its
    /// cache is followed, so no block of the group is counted as copied in by it, nor as
    /// loaded from the store under the group's pools. Routed the prompt's first block, beside
    /// a peer that holds all three, it is matched by that block alone.
    #[tokio::test]
    async fn a_rank_whose_stream_cannot_start_copies_nothing_in_from_its_group() {
        let monitor = KvEventMonitor::start().unwrap();
        let urls: Vec<String> = (0..2)
            .map(|rank| format!("http://127.0.0.1:8000@{rank}"))
            .collect();
        // Rank 0's stream cannot start: its endpoint, on the node of rank 1's, names no
        // port. Rank 1's engine never binds, so only the test writes its lane.
        let endpoints = ["tcp://127.0.0.1:none", "tcp://127.0.0.1:1"];
        for (rank, (url, endpoint)) in urls.iter().zip(endpoints).enumerate() {
            let source = KvEventSource {
                endpoint: endpoint.into(),
                topic: "kv".into(),
                block_size: 4,
                kv_pool: Some(KvPoolReport {
                    backend: "umbp_pool".into(),
                    address: "unix:///a".into(),
                    group: "atom-5f0e3c9a2b7d41e6".into(),
                    transport: "ipc".into(),
                    share_ratio: 1.0,
                    fetch: true,
                    store: "dram".into(),
                }),
                ..Default::default()
            };
            monitor.attach(url, "model", "regular", rank as u32, source);
        }
        connect(&monitor, &urls[1..], true);
        let group = |url: &String| {
            let subscription = monitor.subscriptions.get(url).unwrap();
            subscription.member.as_ref().unwrap().group.clone()
        };
        assert!(Arc::ptr_eq(&group(&urls[0]), &group(&urls[1])));
        // Rank 0's task ends on the error; the rank stays subscribed.
        let ended = || {
            let subscription = monitor.subscriptions.get(&urls[0]).unwrap();
            subscription.task.is_finished()
        };
        for _ in 0..500 {
            if ended() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(ended() && status(&monitor).error.is_some());
        let prompt: Vec<u32> = (1..=13).collect();
        let workers: Vec<Arc<dyn Worker>> = (urls.iter())
            .map(|url| Arc::new(BasicWorkerBuilder::new(url).build()) as Arc<dyn Worker>)
            .collect();
        // Rank 0 was routed the prompt's first block; rank 1 holds its three blocks, and so
        // does the store under the group's pools.
        monitor.on_routed(&prompt[..5], workers[0].as_ref());
        let blocks = (0..3).map(|b| StoredBlock {
            hash: EngineHash(b as u64 + 1),
            tokens: prompt[b * 4..(b + 1) * 4].into(),
        });
        let stored = KvEvent::Stored {
            parent: None,
            blocks: blocks.collect(),
        };
        let subscription = monitor.subscriptions.get(&urls[1]).unwrap();
        let holder = subscription.holder.clone().unwrap();
        drop(subscription);
        holder.write(false, vec![stored]).await;
        matched(&monitor, &prompt, &workers, &[Some(4), Some(12)]).await;
        let counted = TierWeights {
            shared: 0.9,
            ..Default::default()
        };
        let hit = |device| {
            Some(TieredHit {
                device,
                shared: 0,
                dram: 0,
                stored: Some(0),
            })
        };
        // Rank 0 is not counted to copy in the two blocks rank 1 holds past its own.
        let hits = monitor.tiered_hits(&prompt, &workers, &counted);
        assert_eq!(hits, [hit(4), hit(12)]);
        // Nor to load them from the store.
        let loaded = TierWeights {
            dram: 0.5,
            ..Default::default()
        };
        let hits = monitor.tiered_hits(&prompt, &workers, &loaded);
        assert_eq!(hits, [hit(4), hit(12)]);
    }

    /// A rank with no rank to copy from copies nothing in: its group is not walked for it, so
    /// no block of its own lane past what it is matched by is counted as copied in. Of two
    /// ranks of a group, rank 1's stream is not connected. Rank 0 holds the prompt's first
    /// and third block and was routed its first two: it is matched by two blocks, and its
    /// third is no copy. Rank 1 copies in rank 0's first.
    #[tokio::test]
    async fn a_rank_with_no_rank_to_copy_from_copies_nothing_in() {
        let monitor = KvEventMonitor::start().unwrap();
        let urls: Vec<String> = (0..2)
            .map(|rank| format!("http://127.0.0.1:8000@{rank}"))
            .collect();
        for (rank, url) in urls.iter().enumerate() {
            // Its engine never binds, so only the test writes the rank's lane.
            let source = KvEventSource {
                endpoint: "tcp://127.0.0.1:1".into(),
                topic: "kv".into(),
                block_size: 4,
                kv_pool: Some(KvPoolReport {
                    backend: "umbp_pool".into(),
                    address: "unix:///a".into(),
                    group: "atom-5f0e3c9a2b7d41e6".into(),
                    transport: "ipc".into(),
                    share_ratio: 1.0,
                    fetch: true,
                    store: String::new(),
                }),
                ..Default::default()
            };
            monitor.attach(url, "model", "regular", rank as u32, source);
        }
        // Rank 1's stream is not connected, so rank 0 has no rank to copy from.
        connect(&monitor, &urls[..1], true);
        let prompt: Vec<u32> = (1..=13).collect();
        // Rank 0 holds the prompt's first and third block: the second is removed.
        let blocks = (0..3).map(|b| StoredBlock {
            hash: EngineHash(b as u64 + 1),
            tokens: prompt[b * 4..(b + 1) * 4].into(),
        });
        let stored = KvEvent::Stored {
            parent: None,
            blocks: blocks.collect(),
        };
        let removed = KvEvent::Removed {
            hashes: vec![EngineHash(2)],
        };
        let subscription = monitor.subscriptions.get(&urls[0]).unwrap();
        let holder = subscription.holder.clone().unwrap();
        drop(subscription);
        holder.write(false, vec![stored, removed]).await;
        // The writer counts a rank's blocks once it has applied the rank's batch.
        let indexed = || -> Vec<Option<u64>> {
            let sources = monitor.sources();
            sources.iter().map(|source| source.indexed_blocks).collect()
        };
        for _ in 0..500 {
            if indexed() == [Some(2), Some(0)] {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(indexed(), [Some(2), Some(0)]);
        let workers: Vec<Arc<dyn Worker>> = (urls.iter())
            .map(|url| Arc::new(BasicWorkerBuilder::new(url).build()) as Arc<dyn Worker>)
            .collect();
        // Rank 0's events are partial, so the two blocks routed to it raise its match.
        monitor.on_routed(&prompt[..9], workers[0].as_ref());
        matched(&monitor, &prompt, &workers, &[Some(8), Some(0)]).await;
        let counted = TierWeights {
            shared: 0.9,
            ..Default::default()
        };
        let hit = |device, shared| {
            Some(TieredHit {
                device,
                shared,
                dram: 0,
                stored: Some(0),
            })
        };
        // Rank 0's third block, right after the two it is matched by, is its own and no
        // copy. Rank 1 copies rank 0's first block, where its probe ends.
        let hits = monitor.tiered_hits(&prompt, &workers, &counted);
        assert_eq!(hits, [hit(8, 0), hit(0, 4)]);
    }

    /// A rank's lane is what its pool holds now from its first connection on, and not from
    /// a lost connection until the next batch applied, which starts the lane over: not
    /// when the socket reports the connection back, and not while a replay still applies
    /// the batches that arrived before the loss. A rank that held nothing holds nothing
    /// stale. Nor is the lane current while the stream of an engine that restarted under a
    /// live connection is replayed.
    #[tokio::test]
    async fn a_rank_is_current_again_at_its_first_batch_after_a_lost_connection() {
        let mut rank = rank();
        rank.tell_current();
        assert!(rank.current);
        // Nothing applied yet: a lost connection leaves nothing stale behind.
        assert!(rank.lost_connection(lost()));
        rank.disconnected();
        assert!(!rank.current);
        assert!(!rank.lost_connection(back()));
        assert!(rank.current);
        rank.admit(decoded(0, &payload(CLEAR, 1)), false).await;
        rank.admit(decoded(1, &payload("[]", 1)), false).await;
        assert!(rank.current);

        // The connection is lost, and back before a batch arrives.
        assert!(rank.lost_connection(lost()));
        rank.disconnected();
        assert!(!rank.lost_connection(back()));
        assert!(rank.status.lock().connected && !rank.current);
        // The engine went on meanwhile: the batches lost are given up.
        rank.admit(decoded(5, &payload("[]", 1)), false).await;
        assert!(rank.current);
        assert_eq!(rank.status.lock().resets, 1);

        // Lost during a replay, which tells the admission after the batches held: back
        // before that, the lane is not current, nor after it until the next batch.
        assert!(rank.lost_connection(lost()));
        assert!(!rank.lost_connection(back()));
        assert!(!rank.current);
        rank.admit(decoded(6, &payload("[]", 1)), false).await;
        assert!(!rank.current);
        rank.disconnected();
        assert!(!rank.current);
        rank.admit(decoded(9, &payload("[]", 1)), false).await;
        assert!(rank.current);
        assert_eq!(rank.status.lock().resets, 2);

        // The engine restarted under a live connection: its stream starts over, at a seq
        // already applied. The lane is of the earlier run while the batches before that
        // one are asked for, and current once it is applied.
        let restarted = decoded(3, &payload("[]", 1));
        let (from, held) = rank.admit(restarted, true).await.unwrap();
        assert_eq!(from, 0);
        assert!(rank.status.lock().connected && !rank.current);
        rank.admit(held, false).await;
        assert!(rank.current);
        assert_eq!(rank.status.lock().resets, 3);
    }

    /// The ranks of a share group copy from a rank whose connection was lost only once its
    /// next batch has started its lane over. The socket reports the connection back first,
    /// and the lane is then still what the rank's pool held when the connection was lost:
    /// here its engine restarted, and holds less.
    #[tokio::test]
    async fn a_reconnected_rank_is_copied_from_once_a_batch_starts_its_lane_over() {
        let monitor = KvEventMonitor::start().unwrap();
        let pool = || {
            Some(KvPoolReport {
                backend: "umbp_pool".into(),
                address: "unix:///a".into(),
                group: "atom-5f0e3c9a2b7d41e6".into(),
                transport: "ipc".into(),
                share_ratio: 1.0,
                fetch: true,
                store: String::new(),
            })
        };
        let urls = ["http://127.0.0.1:8000@0", WORKER].map(String::from);
        for (rank, url) in urls.iter().enumerate() {
            // Its engine never binds, so only the test writes the rank's lane.
            let source = KvEventSource {
                endpoint: "tcp://127.0.0.1:1".into(),
                topic: "kv".into(),
                block_size: 4,
                kv_pool: pool(),
                ..Default::default()
            };
            monitor.attach(url, "model", "regular", rank as u32, source);
        }
        connect(&monitor, &urls, true);
        // Rank 1's stream, as its task follows it.
        let mut donor = rank();
        {
            let subscription = monitor.subscriptions.get(WORKER).unwrap();
            donor.status = subscription.status.clone();
            donor.holder = subscription.holder.clone();
            donor.donor = subscription.member.as_ref().unwrap().donor.clone();
        }
        let prompt: Vec<u32> = (1..=13).collect();
        let stored = |blocks: usize| {
            let hashes: Vec<usize> = (11..11 + blocks).collect();
            let tokens = &prompt[..blocks * 4];
            let events = format!(
                r#"[{{"type": "BlockStored", "block_hashes": {hashes:?}, "token_ids": {tokens:?}, "block_size": 4, "medium": "GPU"}}]"#
            );
            payload(&events, 1)
        };
        donor.admit(decoded(0, &payload(CLEAR, 1)), false).await;
        donor.admit(decoded(1, &stored(2)), false).await;
        let workers: Vec<Arc<dyn Worker>> = (urls.iter())
            .map(|url| Arc::new(BasicWorkerBuilder::new(url).build()) as Arc<dyn Worker>)
            .collect();
        matched(&monitor, &prompt, &workers, &[Some(0), Some(8)]).await;
        let counted = TierWeights {
            shared: 0.9,
            ..Default::default()
        };
        let hit = |device, shared| {
            Some(TieredHit {
                device,
                shared,
                dram: 0,
                stored: Some(0),
            })
        };
        let hits = || monitor.tiered_hits(&prompt, &workers, &counted);
        // Rank 0 copies in the 8 tokens rank 1 holds.
        assert_eq!(hits(), [hit(0, 8), hit(8, 0)]);
        // The connection is lost, and rank 1 is not copied from.
        assert!(donor.lost_connection(lost()));
        donor.disconnected();
        assert_eq!(hits(), [hit(0, 0), hit(8, 0)]);
        // The socket is connected again. The lane still holds the two blocks, which rank 1
        // is matched by, and its group does not copy them.
        assert!(!donor.lost_connection(back()));
        assert!(donor.status.lock().connected);
        assert_eq!(hits(), [hit(0, 0), hit(8, 0)]);
        // The engine had restarted: its stream starts over, and it holds the first block.
        donor.admit(decoded(0, &payload(CLEAR, 1)), false).await;
        donor.admit(decoded(1, &stored(1)), false).await;
        matched(&monitor, &prompt, &workers, &[Some(0), Some(4)]).await;
        assert_eq!(hits(), [hit(0, 4), hit(4, 0)]);
    }

    /// A rank that keeps some of its blocks private adds none to what its group holds, as
    /// its events do not say which it shares, and copies in what the others hold. A rank
    /// that does not copy in is copied from all the same.
    #[tokio::test]
    async fn a_group_counts_the_ranks_that_share_all_and_serves_those_that_copy_in() {
        let monitor = KvEventMonitor::start().unwrap();
        let pool = |share_ratio, fetch| {
            Some(KvPoolReport {
                backend: "umbp_pool".into(),
                address: "unix:///a".into(),
                group: "atom-5f0e3c9a2b7d41e6".into(),
                transport: "ipc".into(),
                share_ratio,
                fetch,
                store: String::new(),
            })
        };
        // Rank 0 keeps half its blocks private, rank 1 does not copy in, rank 2 does both.
        let pools = [pool(0.5, true), pool(1.0, false), pool(1.0, true)];
        let urls: Vec<String> = (0..3)
            .map(|rank| format!("http://127.0.0.1:8000@{rank}"))
            .collect();
        for (rank, (url, kv_pool)) in urls.iter().zip(pools).enumerate() {
            // Its engine never binds, so only the test writes the rank's lane.
            let source = KvEventSource {
                endpoint: "tcp://127.0.0.1:1".into(),
                topic: "kv".into(),
                block_size: 4,
                kv_pool,
                ..Default::default()
            };
            monitor.attach(url, "model", "regular", rank as u32, source);
        }
        assert_eq!(grouped(&monitor), 3);
        connect(&monitor, &urls, true);
        // A walk for rank 0 is handed what holds every lane it reads: the group's donors
        // those it copies from, and its own holder its own, which is not among them as
        // the rank keeps blocks private.
        let subscription = monitor.subscriptions.get(&urls[0]).unwrap();
        let (copies, (donors, own)) = subscription.copies_from(0).unwrap();
        drop(subscription);
        let held = (donors.holders.iter()).fold(0, |lanes, holder| lanes | holder.lane().1.bit());
        assert_eq!((held, donors.lanes & copies.own), (copies.peers, 0));
        assert_eq!(
            (own.lane().1.bit(), copies.peers.count_ones()),
            (copies.own, 2)
        );
        drop((copies, donors, own));
        let prompt: Vec<u32> = (1..=13).collect();
        let stored = |blocks: usize| KvEvent::Stored {
            parent: None,
            blocks: (0..blocks)
                .map(|b| StoredBlock {
                    hash: EngineHash(b as u64 + 1),
                    tokens: prompt[b * 4..(b + 1) * 4].into(),
                })
                .collect(),
        };
        for (rank, blocks) in [(0, 3), (1, 2), (2, 1)] {
            let subscription = monitor.subscriptions.get(&urls[rank]).unwrap();
            let holder = subscription.holder.clone().unwrap();
            drop(subscription);
            holder.write(false, vec![stored(blocks)]).await;
        }
        let workers: Vec<Arc<dyn Worker>> = (urls.iter())
            .map(|url| Arc::new(BasicWorkerBuilder::new(url).build()) as Arc<dyn Worker>)
            .collect();
        let device = [Some(12), Some(8), Some(4)];
        matched(&monitor, &prompt, &workers, &device).await;
        let counted = TierWeights {
            shared: 0.9,
            dram: 0.0,
            stored: 0.0,
        };
        let hits = monitor.tiered_hits(&prompt, &workers, &counted);
        let hit = |device, shared| {
            Some(TieredHit {
                device,
                shared,
                dram: 0,
                stored: Some(0),
            })
        };
        // Rank 2 copies in 4 more tokens, up to the 8 rank 1 holds, not the 12 of rank 0;
        // rank 1 copies nothing in; rank 0 holds more than its group does.
        assert_eq!(hits, [hit(12, 0), hit(8, 0), hit(4, 4)]);
        // A rank whose stream is lost is not copied from: its lane is what its pool held
        // then. Rank 2 copies from rank 1 again once the stream is back and its lane is
        // current, which a stream's own task tells at its next batch, not at the socket's
        // report (`a_reconnected_rank_is_copied_from_once_a_batch_starts_its_lane_over`).
        connect(&monitor, &urls[1..2], false);
        let hits = monitor.tiered_hits(&prompt, &workers, &counted);
        assert_eq!(hits, [hit(12, 0), hit(8, 0), hit(4, 0)]);
        connect(&monitor, &urls[1..2], true);
        let hits = monitor.tiered_hits(&prompt, &workers, &counted);
        assert_eq!(hits, [hit(12, 0), hit(8, 0), hit(4, 4)]);
        // Rank 2 now holds all three blocks, and so does the group; rank 1, which does not
        // copy in, stays at the 8 tokens it holds.
        let subscription = monitor.subscriptions.get(&urls[2]).unwrap();
        let holder = subscription.holder.clone().unwrap();
        drop(subscription);
        holder.write(false, vec![stored(3)]).await;
        let device = [Some(12), Some(8), Some(12)];
        matched(&monitor, &prompt, &workers, &device).await;
        let hits = monitor.tiered_hits(&prompt, &workers, &counted);
        assert_eq!(hits, [hit(12, 0), hit(8, 0), hit(12, 0)]);
    }

    /// With a store under the pools of a share group, a rank's engine loads from it what no
    /// pool it copies from holds. The router counts in that store every block a rank of
    /// the group stored, on whichever pool of workers that rank is, until an engine
    /// reports it missed or the group clears.
    #[tokio::test]
    async fn a_rank_loads_what_the_store_under_its_share_group_holds() {
        let monitor = KvEventMonitor::start().unwrap();
        let pool = |share_ratio, fetch, store: &str| {
            Some(KvPoolReport {
                backend: "umbp_pool".into(),
                address: format!("unix:///{}", if store.is_empty() { "b" } else { "a" }),
                group: "atom-5f0e3c9a2b7d41e6".into(),
                transport: "ipc".into(),
                share_ratio,
                fetch,
                store: store.into(),
            })
        };
        // Two prefill ranks and a decode rank on one server with a store; a prefill rank
        // that keeps half its blocks private, one that copies nothing in, and one whose
        // server keeps no store.
        let ranks = [
            ("prefill", pool(1.0, true, "dram")),
            ("prefill", pool(1.0, true, "dram")),
            ("decode", pool(1.0, true, "dram")),
            ("prefill", pool(0.5, true, "dram")),
            ("prefill", pool(1.0, false, "dram")),
            ("prefill", pool(1.0, true, "")),
        ];
        let urls: Vec<String> = (0..ranks.len())
            .map(|rank| format!("http://127.0.0.1:8000@{rank}"))
            .collect();
        for (rank, (url, (workers, kv_pool))) in urls.iter().zip(ranks).enumerate() {
            // Its engine never binds, so only the test writes the rank's lane.
            let source = KvEventSource {
                endpoint: "tcp://127.0.0.1:1".into(),
                topic: "kv".into(),
                block_size: 4,
                kv_pool,
                ..Default::default()
            };
            monitor.attach(url, "model", workers, rank as u32, source);
        }
        connect(&monitor, &urls, true);
        let prompt: Vec<u32> = (1..=17).collect();
        let hashes = |blocks: std::ops::Range<u64>| -> Vec<EngineHash> {
            blocks.map(|b| EngineHash(b + 1)).collect()
        };
        let stored = |blocks: usize| KvEvent::Stored {
            parent: None,
            blocks: (0..blocks)
                .map(|b| StoredBlock {
                    hash: EngineHash(b as u64 + 1),
                    tokens: prompt[b * 4..(b + 1) * 4].into(),
                })
                .collect(),
        };
        let write = |rank: usize, event: KvEvent| {
            let subscription = monitor.subscriptions.get(&urls[rank]).unwrap();
            let holder = subscription.holder.clone().unwrap();
            async move { holder.write(false, vec![event]).await }
        };
        let workers: Vec<Arc<dyn Worker>> = (urls.iter())
            .map(|url| Arc::new(BasicWorkerBuilder::new(url).build()) as Arc<dyn Worker>)
            .collect();
        // Each rank's (device, shared, dram), once the writers have applied the batches.
        let tiers = |shared: f64, dram: f64| {
            let weights = TierWeights {
                shared,
                dram,
                stored: 0.0,
            };
            let hits = monitor.tiered_hits(&prompt, &workers, &weights);
            let tiers = |hit: Option<TieredHit>| hit.map(|hit| (hit.device, hit.shared, hit.dram));
            hits.into_iter().map(tiers).collect::<Vec<_>>()
        };
        let settled = |shared: f64, dram: f64, want: [(u32, u32, u32); 6]| {
            let tiers = &tiers;
            async move {
                let want: Vec<_> = want.into_iter().map(Some).collect();
                for _ in 0..500 {
                    if tiers(shared, dram) == want {
                        return;
                    }
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
                assert_eq!(tiers(shared, dram), want);
            }
        };
        // The decode rank stores four blocks, rank 0 the first, the rank that keeps blocks
        // private the first two, and the one without a store the first three.
        for (rank, blocks) in [(2, 4), (0, 1), (3, 2), (5, 3)] {
            write(rank, stored(blocks)).await;
        }
        // Each rank that loads from the store takes from it the blocks past its own and
        // past those it copies in from the pools of its group in its partition: rank 1
        // copies the block rank 0 holds, which counts for nothing here and is not the
        // store's, and the store adds the three after it. The rank that copies nothing in
        // and the one without a store take none.
        let loaded = [
            (4, 0, 12),
            (0, 0, 12),
            (16, 0, 0),
            (8, 0, 8),
            (0, 0, 0),
            (12, 0, 0),
        ];
        settled(0.0, 0.5, loaded).await;
        // Counted too, the copy is in rank 1's hit, and the store adds the same three.
        let copied = [
            (4, 0, 12),
            (0, 4, 12),
            (16, 0, 0),
            (8, 0, 8),
            (0, 0, 0),
            (12, 0, 0),
        ];
        settled(0.9, 0.5, copied).await;
        // Where the store counts for nothing, it is left out of the walk.
        assert!(tiers(0.9, 0.0).into_iter().all(|hit| hit.unwrap().2 == 0));
        // A block a pool evicts stays in the store: the decode rank drops its last two.
        write(
            2,
            KvEvent::Removed {
                hashes: hashes(2..4),
            },
        )
        .await;
        let evicted = [
            (4, 0, 12),
            (0, 0, 12),
            (8, 0, 8),
            (8, 0, 8),
            (0, 0, 0),
            (12, 0, 0),
        ];
        settled(0.0, 0.5, evicted).await;
        // An engine whose probe cannot get the third block from the group's pools or the
        // store says so: the chain ends before it, for every rank of the group.
        write(
            1,
            KvEvent::Missed {
                hashes: hashes(2..3),
            },
        )
        .await;
        let missed = [
            (4, 0, 4),
            (0, 0, 4),
            (8, 0, 0),
            (8, 0, 0),
            (0, 0, 0),
            (12, 0, 0),
        ];
        settled(0.0, 0.5, missed).await;
        let status = |rank: usize| {
            monitor
                .subscriptions
                .get(&urls[rank])
                .unwrap()
                .status
                .lock()
                .clone()
        };
        assert_eq!(status(1).store_blocks, Some(3));
        assert_eq!(status(5).store_blocks, None);
        // The blocks of the rank that keeps some private are never counted in the store:
        // with the third block stored again by it alone, the store still does not count it.
        write(3, stored(3)).await;
        let private = [
            (4, 0, 4),
            (0, 0, 4),
            (8, 0, 0),
            (12, 0, 4),
            (0, 0, 0),
            (12, 0, 0),
        ];
        settled(0.0, 0.5, private).await;
        // A rank that computes the block again stores it again.
        write(0, stored(3)).await;
        let again = [
            (12, 0, 4),
            (0, 0, 4),
            (8, 0, 8),
            (12, 0, 4),
            (0, 0, 0),
            (12, 0, 0),
        ];
        settled(0.0, 0.5, again).await;
        // Rank 1 now copies three blocks from rank 0: counted, they are in its hit, and the
        // store adds the one after them either way.
        let mut with_copies = again;
        with_copies[1] = (0, 12, 4);
        settled(0.9, 0.5, with_copies).await;
        // A rank that clears its pool starts the group's store over.
        write(2, KvEvent::Cleared).await;
        let cleared = [
            (12, 0, 0),
            (0, 0, 0),
            (0, 0, 0),
            (12, 0, 0),
            (0, 0, 0),
            (12, 0, 0),
        ];
        settled(0.0, 0.5, cleared).await;
        // The store is counted while a rank of the group is followed.
        let counted = || {
            monitor
                .stores
                .iter()
                .filter(|s| s.upgrade().is_some())
                .count()
        };
        assert_eq!((monitor.stores.len(), counted()), (1, 1));
        for url in &urls[..4] {
            monitor.detach(url);
        }
        assert_eq!(counted(), 1);
        monitor.detach(&urls[4]);
        for _ in 0..500 {
            if counted() == 0 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(counted(), 0);
    }

    /// Of seq 0 only the clear it opens with is the engine's startup clear, which clearing
    /// the holder stands in for. A vLLM publisher's seq 0 holds events, and a clear among
    /// them is the rank's own: the block stored before it is gone, the one after it held.
    #[tokio::test]
    async fn a_clear_within_seq_0_clears_what_the_batch_stored_before_it() {
        let endpoint = free_endpoint();
        let mut publisher = bind(&endpoint).await;
        let monitor = KvEventMonitor::start().unwrap();
        let source = KvEventSource {
            endpoint,
            topic: "kv".into(),
            block_size: 4,
            first_batch_holds_events: true,
            ..Default::default()
        };
        monitor.attach(WORKER, "model", "regular", 1, source);
        let first = r#"[{"type": "BlockStored", "block_hashes": [11], "token_ids": [1, 2, 3, 4], "block_size": 4, "medium": "GPU"},
            {"type": "AllBlocksCleared"},
            {"type": "BlockStored", "block_hashes": [12], "token_ids": [5, 6, 7, 8], "block_size": 4, "medium": "GPU"}]"#;
        let first = payload(first, 1);
        // Sent until the subscription has arrived, the later copies duplicates.
        for _ in 0..500 {
            send(&mut publisher, "kv", 0, first.clone()).await;
            tokio::time::sleep(Duration::from_millis(20)).await;
            if status(&monitor).batches > 0 {
                break;
            }
        }
        // The second store's block alone is held: a prompt that starts with the first
        // store's matches nothing.
        indexed(&monitor, 1, 0).await;
        let status = status(&monitor);
        assert_eq!((status.stored_blocks, status.clears), (2, 1));
        assert_eq!((status.trust, status.resets), (Trust::Exact, 0));
    }

    /// A block removed from `CPU` is read of a rank with a store under the pools of its
    /// share group, as a block a probe of its engine could not get from the group's pools
    /// or that store: the router no longer counts it in the store, and the rank's device
    /// still holds it. Of a rank without a store it is another tier's
    /// (`a_rank_stream_is_followed_from_attach_to_detach`).
    #[tokio::test]
    async fn a_block_removed_from_cpu_is_no_longer_counted_in_the_store_of_a_rank_that_has_one() {
        let endpoint = free_endpoint();
        let mut publisher = bind(&endpoint).await;
        let monitor = KvEventMonitor::start().unwrap();
        let source = KvEventSource {
            endpoint,
            topic: "kv".into(),
            block_size: 4,
            kv_pool: Some(KvPoolReport {
                backend: "umbp_pool".into(),
                address: "unix:///a".into(),
                group: "atom-5f0e3c9a2b7d41e6".into(),
                transport: "ipc".into(),
                share_ratio: 1.0,
                fetch: true,
                store: "dram".into(),
            }),
            ..Default::default()
        };
        monitor.attach(WORKER, "model", "regular", 1, source);
        clear_until(&mut publisher, &monitor, |s| s.batches > 0).await;
        // The rank stores two blocks: they are on its device and in the group's store.
        let stored = r#"[{"type": "BlockStored", "block_hashes": [11, 12], "token_ids": [1, 2, 3, 4, 5, 6, 7, 8], "block_size": 4, "medium": "GPU"}]"#;
        publish(&mut publisher, "kv", 1, stored, 1).await;
        status_once(&monitor, |s| s.store_blocks == Some(2)).await;
        let missed = r#"[{"type": "BlockRemoved", "block_hashes": [12], "medium": "CPU"}]"#;
        publish(&mut publisher, "kv", 2, missed, 1).await;
        let status = status_once(&monitor, |s| s.store_blocks == Some(1)).await;
        assert_eq!((status.missed_blocks, status.removed_blocks), (1, 0));
        assert_eq!(status.dropped_events, BTreeMap::new());
        assert_eq!(status.indexed_blocks, Some(2));
    }

    /// An engine's start empties its own device cache and tells the store under the pools
    /// of its share group nothing, as the server keeps what the group's ranks wrote: its
    /// stream's seq 0, the startup clear, live or replayed to a router that joined late. A
    /// clear later in the stream is the rank's own, and starts the group's store over.
    #[tokio::test]
    async fn an_engines_start_keeps_the_store_under_its_share_group() {
        const OTHER: &str = "http://127.0.0.1:8000@0";
        let (endpoint, replay_endpoint) = (free_endpoint(), free_endpoint());
        let mut router = RouterSocket::new();
        router.bind(&replay_endpoint).await.unwrap();
        let mut publisher = bind(&endpoint).await;
        let monitor = KvEventMonitor::start().unwrap();
        let pool = KvPoolReport {
            backend: "umbp_pool".into(),
            address: "unix:///a".into(),
            group: "atom-5f0e3c9a2b7d41e6".into(),
            transport: "ipc".into(),
            share_ratio: 1.0,
            fetch: true,
            store: "dram".into(),
        };
        // The other rank of the group never binds, so only the test writes its lane.
        let other = KvEventSource {
            endpoint: "tcp://127.0.0.1:1".into(),
            topic: "kv".into(),
            block_size: 4,
            kv_pool: Some(pool.clone()),
            ..Default::default()
        };
        monitor.attach(OTHER, "model", "regular", 0, other);
        let source = KvEventSource {
            endpoint,
            topic: "kv".into(),
            block_size: 4,
            replay_endpoint: Some(replay_endpoint),
            kv_pool: Some(pool),
            ..Default::default()
        };
        monitor.attach(WORKER, "model", "regular", 1, source);
        let prompt: Vec<u32> = (1..=13).collect();
        let workers: Vec<Arc<dyn Worker>> = [OTHER, WORKER]
            .map(|url| Arc::new(BasicWorkerBuilder::new(url).build()) as Arc<dyn Worker>)
            .to_vec();
        // Each rank's (device, dram), and the blocks counted in the store, once the writers
        // have applied the batches.
        let state = || {
            let weights = TierWeights {
                dram: 0.5,
                ..Default::default()
            };
            let hits = monitor.tiered_hits(&prompt, &workers, &weights);
            let tiers = |hit: Option<TieredHit>| hit.map(|hit| (hit.device, hit.dram)).unwrap();
            let followed = monitor.subscriptions.get(WORKER).unwrap();
            let counted = followed.status.lock().store_blocks;
            (tiers(hits[0]), tiers(hits[1]), counted)
        };
        let settled = |want: ((u32, u32), (u32, u32), Option<u64>)| {
            let state = &state;
            async move {
                for _ in 0..500 {
                    if state() == want {
                        return;
                    }
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
                assert_eq!(state(), want);
            }
        };
        let batches = || {
            monitor
                .subscriptions
                .get(WORKER)
                .unwrap()
                .status
                .lock()
                .batches
        };
        // The other rank stores the prompt's three blocks: they are in the group's store.
        let stored = KvEvent::Stored {
            parent: None,
            blocks: (0..3)
                .map(|b| StoredBlock {
                    hash: EngineHash(11 + b as u64),
                    tokens: prompt[b * 4..(b + 1) * 4].into(),
                })
                .collect(),
        };
        let other = monitor.subscriptions.get(OTHER).unwrap().holder.clone();
        let other = other.unwrap();
        other.write(false, vec![stored.clone()]).await;

        // The engine's start, live: the store keeps the three blocks, which the rank loads.
        for _ in 0..500 {
            publish(&mut publisher, "kv", 0, CLEAR, 1).await;
            tokio::time::sleep(Duration::from_millis(20)).await;
            if batches() > 0 {
                break;
            }
        }
        // Lets a clear still in flight arrive.
        tokio::time::sleep(Duration::from_millis(100)).await;
        settled(((12, 0), (0, 12), Some(3))).await;
        let first = r#"[{"type": "BlockStored", "block_hashes": [11], "token_ids": [1, 2, 3, 4], "block_size": 4, "medium": "GPU"}]"#;
        publish(&mut publisher, "kv", 1, first, 1).await;
        settled(((12, 0), (4, 8), Some(3))).await;
        publish(&mut publisher, "kv", 2, "[]", 1).await;
        publish(&mut publisher, "kv", 3, "[]", 1).await;
        followed(&monitor, WORKER, |s| s.last_seq == Some(3)).await;

        // The engine restarts, and its new stream reaches the router at seq 2: the start is
        // replayed from seq 0, and the store still keeps the three blocks.
        let (start, again) = (payload(CLEAR, 1), payload(first, 1));
        let live = payload("[]", 1);
        send(&mut publisher, "kv", 2, live.clone()).await;
        replay(&mut router, 0, &[(0, start), (1, again), (2, live)]).await;
        followed(&monitor, WORKER, |s| {
            s.replays == 1 && s.last_seq == Some(2)
        })
        .await;
        settled(((12, 0), (4, 8), Some(3))).await;

        // A clear later in the stream is the rank's own: the group's store starts over.
        publish(&mut publisher, "kv", 3, CLEAR, 1).await;
        settled(((12, 0), (0, 0), Some(0))).await;
    }

    /// `cache_aware` sends a prompt to the rank that can reuse it. Of two ranks of one
    /// group, the donor holds the whole prompt; the other, which does not copy in, would
    /// compute it, and is never chosen, however loaded the donor. Once it copies in, both
    /// can reuse the prompt, and the less loaded takes it.
    #[tokio::test]
    async fn cache_aware_places_a_prompt_on_the_rank_that_can_reuse_it() {
        use crate::policies::{
            CacheAwareConfig, CacheAwarePolicy, KvTiers, LoadBalancingPolicy, SelectWorkerInfo,
        };

        let monitor = Arc::new(KvEventMonitor::start().unwrap());
        let source = |fetch| KvEventSource {
            // Its engine never binds, so only the test writes the rank's lane.
            endpoint: "tcp://127.0.0.1:1".into(),
            topic: "kv".into(),
            block_size: 4,
            kv_pool: Some(KvPoolReport {
                backend: "umbp_pool".into(),
                address: "unix:///a".into(),
                group: "atom-5f0e3c9a2b7d41e6".into(),
                transport: "ipc".into(),
                share_ratio: 1.0,
                fetch,
                store: String::new(),
            }),
            ..Default::default()
        };
        let urls: Vec<String> = (0..2)
            .map(|rank| format!("http://127.0.0.1:8000@{rank}"))
            .collect();
        monitor.attach(&urls[0], "model", "regular", 0, source(true));
        monitor.attach(&urls[1], "model", "regular", 1, source(false));
        connect(&monitor, &urls, true);
        let prompt: Vec<u32> = (1..=13).collect();
        let blocks = (0..3).map(|b| StoredBlock {
            hash: EngineHash(b as u64 + 1),
            tokens: prompt[b * 4..(b + 1) * 4].into(),
        });
        let stored = KvEvent::Stored {
            parent: None,
            blocks: blocks.collect(),
        };
        let donor = monitor.subscriptions.get(&urls[0]).unwrap();
        let holder = donor.holder.clone().unwrap();
        drop(donor);
        holder.write(false, vec![stored]).await;
        let workers: Vec<Arc<dyn Worker>> = (urls.iter())
            .map(|url| Arc::new(BasicWorkerBuilder::new(url).build()) as Arc<dyn Worker>)
            .collect();
        matched(&monitor, &prompt, &workers, &[Some(12), Some(0)]).await;

        let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
            eviction_interval_secs: 0,
            ..Default::default()
        });
        let weights = TierWeights {
            shared: 1.0,
            ..Default::default()
        };
        policy.set_kv_tiers(&KvTiers::new(monitor.clone(), None, weights));
        let info = SelectWorkerInfo {
            tokens: Some(&prompt),
            ..Default::default()
        };
        // The donor carries load, and the other rank none: only the donor reuses it.
        for _ in 0..4 {
            workers[0].increment_load();
        }
        for _ in 0..20 {
            let (selected, decision) = policy.select_with_decision(&workers, &info).await;
            assert_eq!((selected, decision.branch), (Some(0), "kv_affinity"));
        }
        // The other rank copies in from now on: it would hold the prompt too, and is the
        // less loaded of the two.
        monitor.attach(&urls[1], "model", "regular", 1, source(true));
        connect(&monitor, &urls, true);
        let (selected, decision) = policy.select_with_decision(&workers, &info).await;
        assert_eq!((selected, decision.branch), (Some(1), "kv_shared"));
    }

    /// The others of a share group copy from a rank while its lane is what its pool holds
    /// now, as the stream's own task tells its group: a lost connection takes the rank out
    /// of the group's donors, and the batch that starts its lane over puts it back, not
    /// the socket's report of the connection before it. The end of the task takes it out,
    /// and a rank that is no longer followed stays out whatever its task still tells.
    #[tokio::test]
    async fn a_rank_is_copied_from_while_its_lane_is_current() {
        let partition = Partition::start(4, PREDICTION_TTL, &Handle::current());
        let group = Arc::new(Group::default());
        let followed = || {
            let mut rank = rank();
            let holder = Arc::new(partition.hold(rank.status.clone()).unwrap());
            rank.donor = Some(Arc::new(Donor {
                group: group.clone(),
                holder,
                left: AtomicBool::new(false),
            }));
            rank
        };
        let lane = |rank: &Rank| rank.donor.as_ref().unwrap().holder.lane().1.bit();
        let donors = || {
            let donors = group.donors.read().clone();
            assert_eq!(donors.lanes.count_ones() as usize, donors.holders.len());
            donors.lanes
        };

        let (mut first, mut second) = (followed(), followed());
        let (a, b) = (lane(&first), lane(&second));
        assert_ne!(a, b);
        // Not before a rank's stream is connected.
        assert_eq!(donors(), 0);
        assert!(!first.lost_connection(back()));
        assert!(!second.lost_connection(back()));
        assert_eq!(donors(), a | b);
        // A lost connection: the rank's lane is what its pool held then, also once the
        // socket is connected again, until the batch that starts the lane over.
        let clear = || decoded(0, &payload(CLEAR, 1));
        first.admit(clear(), false).await;
        assert!(first.lost_connection(lost()));
        first.disconnected();
        assert_eq!(donors(), b);
        assert!(!first.lost_connection(back()));
        assert_eq!(donors(), b);
        first.admit(clear(), false).await;
        assert_eq!(donors(), a | b);
        // Its engine restarts under a live connection: the lane is of the earlier run
        // while the stream is replayed, though the socket never reported a loss.
        first.admit(decoded(5, &payload("[]", 1)), false).await;
        let restarted = decoded(3, &payload("[]", 1));
        let (_, held) = first.admit(restarted, true).await.unwrap();
        assert!(first.status.lock().connected);
        assert_eq!(donors(), b);
        first.admit(held, false).await;
        assert_eq!(donors(), a | b);
        // The task of the second ends.
        drop(second);
        assert_eq!(donors(), a);
        // The first is no longer followed, and its task tells of a current lane after that.
        first.donor.as_ref().unwrap().leave();
        assert_eq!(donors(), 0);
        assert!(first.lost_connection(lost()));
        first.disconnected();
        assert!(!first.lost_connection(back()));
        first.admit(clear(), false).await;
        assert!(first.current);
        assert_eq!(donors(), 0);
    }

    /// A worker is predicted from its registration to its detach: in the partition of its
    /// model and pool until its rank is followed, then in the rank's.
    #[tokio::test]
    async fn predictions_follow_the_worker_from_registration_to_detach() {
        let monitor = KvEventMonitor::start().unwrap();
        let workers: Vec<Arc<dyn Worker>> = vec![Arc::new(BasicWorkerBuilder::new(WORKER).build())];
        let prompt: Vec<u32> = (1..=40).collect();
        let route = || monitor.on_routed(&prompt, workers[0].as_ref());
        route();
        assert!(monitor.predictors.is_empty());
        monitor.register(WORKER);
        route();
        matched(&monitor, &prompt, &workers, &[Some(32)]).await;
        // Activated before it is followed, as the two run in parallel.
        let source = KvEventSource {
            endpoint: "tcp://127.0.0.1:1".into(),
            topic: "kv".into(),
            block_size: 4,
            ..Default::default()
        };
        monitor.attach(WORKER, "model", "regular", 1, source);
        route();
        matched(&monitor, &prompt, &workers, &[Some(36)]).await;
        monitor.detach(WORKER);
        route();
        assert!(monitor.predictors.is_empty());
    }

    /// A prompt the writer has no room for is counted by model and pool.
    #[tokio::test]
    async fn a_prompt_the_writer_has_no_room_for_is_counted() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let monitor = KvEventMonitor::start().unwrap();
        let worker = BasicWorkerBuilder::new(WORKER).model_id("model").build();
        monitor.register(WORKER);
        // More than the 64 MB of tokens the writer queues.
        monitor.on_routed(&vec![0; (1 << 24) + 1], &worker);
        let dropped = r#"mesh_kv_events_dropped_predictions_total{model="model",pool="regular"} 1"#;
        assert!(recorder.handle().render().contains(dropped));
    }

    #[test]
    fn a_message_is_a_batch_of_the_rank_or_dropped() {
        let payload = Bytes::from(encode(&format!("[1.0, {CLEAR}, 1]")));
        let seq = Bytes::copy_from_slice(&7u64.to_be_bytes());
        let frames = |frames: &[&Bytes]| frames.iter().map(|&f| f.clone()).collect::<Vec<_>>();
        let topic = Bytes::new();
        let (seq_no, opened) =
            batch(&frames(&[&topic, &seq, &payload]), &Followed::new(4), 1).unwrap();
        assert!(opened.clears());
        let decoded = opened.judge(&mut Followed::new(4));
        assert_eq!((seq_no, decoded.events), (7, vec![KvEvent::Cleared]));
        assert!(batch(&frames(&[&topic, &seq, &payload]), &Followed::new(4), 2).is_err());
        assert!(batch(&frames(&[&seq, &payload]), &Followed::new(4), 1).is_err());
        assert!(batch(&frames(&[&topic, &payload, &payload]), &Followed::new(4), 1).is_err());
        assert!(batch(&frames(&[&topic, &seq, &seq]), &Followed::new(4), 1).is_err());
    }
}
