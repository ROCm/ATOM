use std::{
    collections::{BTreeMap, HashSet},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use parking_lot::Mutex;
use xxhash_rust::xxh3::xxh3_64_with_seed;

use super::{
    hash,
    index::{HolderTable, Op, PrefixIndex},
    match_groups, match_lanes, Holder, HolderId, Lane, Partition, PrefixHash,
};
use crate::kv_events::{
    model::{DropReason, EngineHash, KvEvent, StoredBlock},
    SourceStatus,
};

/// Golden values from python-xxhash's `xxh3_64_intdigest` with SMG's formulas.
#[test]
fn hashes_follow_smg() {
    let tokens: Vec<u32> = (1..=9).collect();
    assert_eq!(
        hash::prefix_hashes(&tokens, 4),
        [
            PrefixHash(0xcb38e4d7fb2dca5c),
            PrefixHash(0x44a2b2379d6d3c3d)
        ]
    );
}

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

/// An engine's own block hash: of the whole prefix, as the router's, by another function.
fn engine_hash(holder: usize, prefix: &[u32]) -> EngineHash {
    EngineHash(xxh3_64_with_seed(
        bytemuck::cast_slice(prefix),
        7 + holder as u64,
    ))
}

/// The store of `blocks` of `seq`, continuing the chain of the block before them.
fn stored(holder: usize, seq: &[u32], blocks: std::ops::Range<usize>, bs: usize) -> KvEvent {
    KvEvent::Stored {
        parent: (blocks.start > 0).then(|| engine_hash(holder, &seq[..blocks.start * bs])),
        blocks: blocks
            .map(|b| StoredBlock {
                hash: engine_hash(holder, &seq[..(b + 1) * bs]),
                tokens: seq[b * bs..(b + 1) * bs].into(),
            })
            .collect(),
    }
}

/// Applies one event of `holder`, as its partition's writer does.
fn apply(
    index: &PrefixIndex,
    table: &mut HolderTable,
    holder: HolderId,
    event: &KvEvent,
) -> Result<(), DropReason> {
    let mut ops = Vec::new();
    let result = table.apply(event, &mut ops);
    index.apply(holder, &mut ops);
    result
}

/// Random stores, evictions anywhere in a chain and clears over three holders sharing
/// prefixes; after every step each holder's match of every sequence equals the reference,
/// as does each group's, which some sequences reach only across its holders. Once every
/// holder clears, the index is empty again.
#[test]
fn index_matches_the_naive_reference() {
    const HOLDERS: usize = 3;
    const BLOCKS: usize = 12;
    for bs in [1, 4, 16] {
        let mut rng = Rng(0x2545_f491_4f6c_dd1d ^ bs as u64);
        let mut seqs: Vec<Vec<u32>> = Vec::new();
        for _ in 0..6 {
            let shared = match seqs.len() {
                0 => Vec::new(),
                n => seqs[rng.below(n)][..rng.below(BLOCKS) * bs].to_vec(),
            };
            let fresh = (shared.len()..BLOCKS * bs).map(|_| rng.below(1000) as u32);
            seqs.push(shared.iter().copied().chain(fresh).collect());
        }
        let index = PrefixIndex::default();
        let mut tables: Vec<HolderTable> = (0..HOLDERS).map(|_| HolderTable::default()).collect();
        // The token prefixes each holder holds.
        let mut held = vec![HashSet::<Vec<u32>>::new(); HOLDERS];
        let holders: Vec<HolderId> = (0..HOLDERS as u8).map(HolderId).collect();
        let groups = [0b011, 0b110, 0b111, 0b100];
        let (mut deepest, mut across) = (0, 0);
        for _ in 0..2000 {
            let h = rng.below(HOLDERS);
            let seq = &seqs[rng.below(seqs.len())];
            let event = match rng.below(20) {
                0 => {
                    held[h].clear();
                    KvEvent::Cleared
                }
                1..=8 => {
                    let mut keys: Vec<&Vec<u32>> = held[h].iter().collect();
                    keys.sort();
                    let Some(key) = keys
                        .get(rng.below(keys.len().max(1)))
                        .map(|key| (*key).clone())
                    else {
                        continue;
                    };
                    held[h].remove(&key);
                    KvEvent::Removed {
                        hashes: vec![engine_hash(h, &key)],
                    }
                }
                _ => {
                    // An engine names a parent it holds and stores blocks it does not.
                    let start = rng.below(BLOCKS);
                    if start > 0 && !held[h].contains(&seq[..start * bs]) {
                        continue;
                    }
                    let mut end = start;
                    while end < BLOCKS.min(start + 4) && !held[h].contains(&seq[..(end + 1) * bs]) {
                        end += 1;
                    }
                    if end == start {
                        continue;
                    }
                    for b in start..end {
                        held[h].insert(seq[..(b + 1) * bs].to_vec());
                    }
                    stored(h, seq, start..end, bs)
                }
            };
            apply(&index, &mut tables[h], holders[h], &event).unwrap();
            for seq in &seqs {
                let prefix = hash::prefix_hashes(seq, bs as u32);
                let found = index.find_matches(&prefix, &holders);
                for (h, held) in held.iter().enumerate() {
                    let expected = (1..=BLOCKS)
                        .take_while(|&b| held.contains(&seq[..b * bs]))
                        .count();
                    assert_eq!(found[h], expected as u32, "block size {bs}, holder {h}");
                    deepest = deepest.max(found[h]);
                }
                let shared = index.find_shared(&prefix, &groups);
                for (g, &lanes) in groups.iter().enumerate() {
                    let members = || (0..HOLDERS).filter(|h| lanes >> h & 1 == 1);
                    let expected = (1..=BLOCKS)
                        .take_while(|&b| members().any(|h| held[h].contains(&seq[..b * bs])))
                        .count();
                    assert_eq!(
                        shared[g], expected as u32,
                        "block size {bs}, group {lanes:b}"
                    );
                    across += usize::from(members().all(|h| found[h] < shared[g]));
                }
            }
        }
        assert!(deepest > 1 && across > 0, "{deepest}, {across}");
        let blocks: usize = held.iter().map(HashSet::len).sum();
        assert_eq!(index.stats().1 as usize, blocks);
        for (h, table) in tables.iter_mut().enumerate() {
            apply(&index, table, holders[h], &KvEvent::Cleared).unwrap();
        }
        let (entries, blocks, bytes) = index.stats();
        assert_eq!((entries, blocks), (0, 0));
        assert!(bytes <= 64 * 16 * 16, "{bytes} bytes of slots");
    }
}

/// Walks without pause starve no writer, and two writers deadlock with no walk.
#[test]
fn concurrent_walks_and_writes_finish() {
    let index = PrefixIndex::default();
    let tokens: Vec<u32> = (0..4096).collect();
    let prefix = hash::prefix_hashes(&tokens, 1);
    let holders: Vec<HolderId> = (0..8).map(HolderId).collect();
    let written = AtomicBool::new(false);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            let (index, prefix, holders, written) = (&index, &prefix, &holders, &written);
            scope.spawn(move || {
                while !written.load(Ordering::Relaxed) {
                    drop(index.find_matches(prefix, holders));
                }
            });
        }
        let writers: Vec<_> = (0..2u8)
            .map(|writer| {
                let (index, prefix) = (&index, &prefix);
                scope.spawn(move || {
                    for round in 0..100u8 {
                        let holder = HolderId(writer * 4 + round % 4);
                        for op in [Op::Store, Op::Remove] {
                            index.apply(holder, &mut prefix.iter().copied().map(op).collect());
                        }
                    }
                })
            })
            .collect();
        for writer in writers {
            writer.join().unwrap();
        }
        written.store(true, Ordering::Relaxed);
    });
    assert_eq!(index.stats().0, 0);
}

/// A block stored again is held once, so that one remove drops it: re-reports, as with
/// vLLM's `kv_cache_report_mode: "full"`, would otherwise keep it indexed for good. A
/// store needs its parent held, and a holder at its cap stores no more.
#[test]
fn stores_are_idempotent_and_bounded() {
    let (index, id) = (PrefixIndex::default(), HolderId(0));
    let mut table = HolderTable::default();
    let seq: Vec<u32> = (0..8).collect();
    let prefix = hash::prefix_hashes(&seq, 4);
    let held = |holder| index.find_matches(&prefix, &[holder])[0];
    let child = stored(0, &seq, 1..2, 4);
    assert_eq!(
        apply(&index, &mut table, id, &child),
        Err(DropReason::UnknownParent)
    );
    for _ in 0..3 {
        apply(&index, &mut table, id, &stored(0, &seq, 0..2, 4)).unwrap();
    }
    assert_eq!(held(id), 2);
    let tail = KvEvent::Removed {
        hashes: vec![engine_hash(0, &seq)],
    };
    apply(&index, &mut table, id, &tail).unwrap();
    assert_eq!((held(id), table.len()), (1, 1));
    let mut capped = HolderTable {
        max_blocks: 1,
        ..HolderTable::default()
    };
    let both = stored(1, &seq, 0..2, 4);
    assert_eq!(
        apply(&index, &mut capped, HolderId(1), &both),
        Err(DropReason::Capacity)
    );
    assert_eq!(held(HolderId(1)), 1);
}

type Lanes = [Option<Lane>];

fn match_holders(tokens: &[u32], lanes: &Lanes) -> Vec<Option<u32>> {
    match_lanes(tokens, lanes, &[])
}

fn match_predicted(tokens: &[u32], lanes: &Lanes) -> Vec<Option<u32>> {
    match_lanes(tokens, &[], lanes)
}

async fn settles(
    matches: fn(&[u32], &Lanes) -> Vec<Option<u32>>,
    tokens: &[u32],
    lanes: &Lanes,
    want: &[Option<u32>],
) {
    for _ in 0..200 {
        if matches(tokens, lanes) == want {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("{:?}, not {want:?}", matches(tokens, lanes));
}

/// Batches reach the index through the partition's writer, in order, a reset clearing
/// the rank first. Lanes run out at 64; one given back is free once its blocks are gone.
#[tokio::test]
async fn the_writer_applies_batches_and_frees_released_lanes() {
    let ttl = Duration::from_secs(120);
    let partition = Partition::start(4, ttl, &tokio::runtime::Handle::current());
    let status = Arc::new(Mutex::new(SourceStatus::default()));
    let mut holders: Vec<_> = (0..64)
        .map(|_| partition.hold(status.clone()).unwrap())
        .collect();
    assert!(partition.hold(status.clone()).is_none());
    // Predictions take lanes of their own.
    let predictors: Vec<_> = (0..64).map(|_| partition.predict("w").unwrap()).collect();
    assert!(partition.predict("w").is_none());
    drop(predictors);
    let seq: Vec<u32> = (0..10).collect();
    let lanes: Vec<_> = holders[..2].iter().map(|h| Some(h.lane())).collect();
    holders[0]
        .write(false, vec![stored(0, &seq, 0..2, 4)], vec![], vec![])
        .await;
    holders[1]
        .write(false, vec![stored(1, &seq, 0..1, 4)], vec![], vec![])
        .await;
    settles(match_holders, &seq, &lanes, &[Some(8), Some(4)]).await;
    assert_eq!(status.lock().indexed_blocks, Some(1));
    holders[0]
        .write(true, vec![stored(0, &seq, 0..1, 4)], vec![], vec![])
        .await;
    settles(match_holders, &seq, &lanes, &[Some(4), Some(4)]).await;
    let first = KvEvent::Removed {
        hashes: vec![engine_hash(0, &seq[..4])],
    };
    holders[0]
        .write(false, vec![first, stored(0, &seq, 1..2, 4)], vec![], vec![])
        .await;
    settles(match_holders, &seq, &lanes, &[Some(0), Some(4)]).await;
    let dropped = BTreeMap::from([(DropReason::UnknownParent, 1)]);
    assert_eq!(status.lock().dropped_events, dropped);

    drop(holders.remove(1));
    let holder = loop {
        if let Some(holder) = partition.hold(status.clone()) {
            break holder;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    };
    assert_eq!(holder.lane().1, HolderId(1));
    assert_eq!(match_holders(&seq, &[Some(holder.lane())]), [Some(0)]);
}

/// A rank's shared lane holds the blocks its shared tier names that the rank holds, until
/// the tier or the rank lets go of them, the tier is cleared or the rank is reset; a rank
/// without one drops the tier.
#[tokio::test]
async fn a_shared_lane_holds_what_the_rank_shares_and_holds() {
    let ttl = Duration::from_secs(120);
    let partition = Partition::start(4, ttl, &tokio::runtime::Handle::current());
    let status = Arc::new(Mutex::new(SourceStatus::default()));
    let holder = partition.hold(status.clone()).unwrap().sharing();
    // The lane is taken with the first event of the shared tier.
    assert!(holder.shared_lane().is_none());
    let seq: Vec<u32> = (0..13).collect();
    let hashes = |blocks: std::ops::Range<usize>| -> Vec<EngineHash> {
        blocks
            .map(|b| engine_hash(0, &seq[..(b + 1) * 4]))
            .collect()
    };
    let shared = |hashes: Vec<EngineHash>| KvEvent::Stored {
        parent: None,
        blocks: (hashes.into_iter())
            .map(|hash| StoredBlock {
                hash,
                tokens: Arc::from([]),
            })
            .collect(),
    };
    let removed = |blocks| KvEvent::Removed {
        hashes: hashes(blocks),
    };
    // Of its three blocks, the rank shares the first two, and one it does not hold.
    let stores = vec![shared(hashes(0..2)), shared(vec![EngineHash(7)])];
    (holder.write(false, vec![stored(0, &seq, 0..3, 4)], stores, vec![])).await;
    let lanes = [holder.shared_lane()];
    assert!(lanes[0].is_some());
    settles(match_holders, &seq, &lanes, &[Some(8)]).await;
    holder
        .write(false, vec![], vec![removed(1..2)], vec![])
        .await;
    settles(match_holders, &seq, &lanes, &[Some(4)]).await;
    let dropped = BTreeMap::from([(DropReason::UnknownParent, 1)]);
    assert_eq!(status.lock().dropped_events, dropped);
    holder
        .write(false, vec![removed(0..1)], vec![], vec![])
        .await;
    until(|| status.lock().shared_blocks == Some(0)).await;
    holder
        .write(false, vec![], vec![shared(hashes(1..3))], vec![])
        .await;
    (holder.write(
        false,
        vec![stored(0, &seq, 0..1, 4)],
        vec![shared(hashes(0..1))],
        vec![],
    ))
    .await;
    settles(match_holders, &seq, &lanes, &[Some(12)]).await;
    holder
        .write(true, vec![stored(0, &seq, 0..3, 4)], vec![], vec![])
        .await;
    settles(match_holders, &seq, &lanes, &[Some(0)]).await;
    assert_eq!(match_holders(&seq, &[Some(holder.lane())]), [Some(12)]);
    // Shared again, the tier removes a block and is cleared in one batch: its lane holds
    // none of the three blocks, the rank's own all of them.
    holder
        .write(false, vec![], vec![shared(hashes(0..3))], vec![])
        .await;
    settles(match_holders, &seq, &lanes, &[Some(12)]).await;
    holder
        .write(false, vec![], vec![removed(2..3), KvEvent::Cleared], vec![])
        .await;
    settles(match_holders, &seq, &lanes, &[Some(0)]).await;
    until(|| status.lock().shared_blocks == Some(0)).await;
    assert_eq!(status.lock().indexed_blocks, Some(3));
    assert_eq!(match_holders(&seq, &[Some(holder.lane())]), [Some(12)]);
    let other = Arc::new(Mutex::new(SourceStatus::default()));
    let unshared = partition.hold(other.clone()).unwrap();
    assert!(unshared.shared_lane().is_none());
    unshared
        .write(false, vec![], vec![removed(0..1)], vec![])
        .await;
    let dropped = BTreeMap::from([(DropReason::Tier, 1)]);
    until(|| other.lock().dropped_events == dropped).await;
}

/// A rank that shares part of its pool takes one lane until it reports a block it
/// shares, and a second from then on: 64 such ranks fit a partition while none reports
/// the tier, and a rank that then finds no lane left keeps its own and drops the tier.
#[tokio::test]
async fn a_sharing_rank_takes_its_second_lane_with_its_first_shared_event() {
    let ttl = Duration::from_secs(120);
    let partition = Partition::start(4, ttl, &tokio::runtime::Handle::current());
    let status = Arc::new(Mutex::new(SourceStatus::default()));
    let mut holders: Vec<_> = (0..64)
        .map(|_| partition.hold(status.clone()).unwrap().sharing())
        .collect();
    assert!(partition.hold(status.clone()).is_none());
    assert!(holders.iter().all(|holder| holder.shared_lane().is_none()));
    let shared = || KvEvent::Stored {
        parent: None,
        blocks: vec![StoredBlock {
            hash: EngineHash(7),
            tokens: Arc::from([]),
        }],
    };
    // All 64 lanes are taken: the tier of a rank that reports it now is dropped.
    holders[0]
        .write(false, vec![], vec![shared()], vec![])
        .await;
    assert!(holders[0].shared_lane().is_none());
    let dropped = BTreeMap::from([(DropReason::Tier, 1)]);
    until(|| status.lock().dropped_events == dropped).await;
    // With a lane given back, the next rank to report the tier takes it.
    drop(holders.pop());
    for _ in 0..200 {
        holders[1]
            .write(false, vec![], vec![shared()], vec![])
            .await;
        if holders[1].shared_lane().is_some() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(holders[1].shared_lane().is_some());
    assert!(partition.hold(status.clone()).is_none());
}

/// What a rank's device cache and its host memory hold of `tokens` between them: its
/// lane and its host lane walked as one group.
fn with_host(tokens: &[u32], holder: &Holder) -> u32 {
    match_groups(tokens, &[vec![holder.lane(), holder.host_lane().unwrap()]])[0]
}

/// A rank's host lane holds the blocks its host tier stores: placed where its device tier
/// holds them, or held them until that batch, or chained from their tokens to a parent
/// either tier holds. The device tier's removals leave them there; the host tier's
/// removal and clear, a clear that names no tier, and the rank's reset, take them out.
#[tokio::test]
async fn a_host_lane_holds_what_the_rank_keeps_in_its_host_memory() {
    let ttl = Duration::from_secs(120);
    let partition = Partition::start(4, ttl, &tokio::runtime::Handle::current());
    let status = Arc::new(Mutex::new(SourceStatus::default()));
    let holder = partition.hold(status.clone()).unwrap().hosting();
    // The lane is taken with the first block the host tier stores.
    assert!(holder.host_lane().is_none());
    let seq: Vec<u32> = (0..17).collect();
    let hash = |block: usize| engine_hash(0, &seq[..(block + 1) * 4]);
    // By hash alone, as an engine names a block whose tokens it no longer has.
    let named = |block: usize| KvEvent::Stored {
        parent: None,
        blocks: vec![StoredBlock {
            hash: hash(block),
            tokens: Arc::from([]),
        }],
    };
    let removed = |block: usize| KvEvent::Removed {
        hashes: vec![hash(block)],
    };
    let device = [Some(holder.lane())];
    let hosted = |blocks: u64| {
        let status = status.clone();
        async move { until(|| status.lock().host_blocks == Some(blocks)).await }
    };
    (holder.write(false, vec![stored(0, &seq, 0..3, 4)], vec![], vec![])).await;
    settles(match_holders, &seq, &device, &[Some(12)]).await;
    // The device cache lets go of its third block and the host memory takes it, in one
    // batch: the block is placed where the device held it.
    (holder.write(false, vec![removed(2)], vec![], vec![named(2)])).await;
    hosted(1).await;
    assert_eq!(match_holders(&seq, &device), [Some(8)]);
    assert_eq!(with_host(&seq, &holder), 12);
    // A block the device tier never reported, with its tokens: chained to its parent,
    // which the host memory holds.
    (holder.write(false, vec![], vec![], vec![stored(0, &seq, 3..4, 4)])).await;
    hosted(2).await;
    assert_eq!(with_host(&seq, &holder), 16);
    // One by hash alone that neither tier held, and one whose parent neither holds.
    let orphan = KvEvent::Stored {
        parent: Some(EngineHash(7)),
        blocks: vec![StoredBlock {
            hash: EngineHash(8),
            tokens: seq[..4].into(),
        }],
    };
    let unknown = KvEvent::Stored {
        parent: None,
        blocks: vec![StoredBlock {
            hash: EngineHash(9),
            tokens: Arc::from([]),
        }],
    };
    (holder.write(false, vec![], vec![], vec![orphan, unknown])).await;
    let dropped = BTreeMap::from([(DropReason::UnknownParent, 2)]);
    until(|| status.lock().dropped_events == dropped).await;
    assert_eq!(status.lock().host_blocks, Some(2));
    // The device cache lets go of the rest: a prefix is held from its first block on,
    // and the host memory holds only its last two.
    (holder.write(false, vec![removed(0), removed(1)], vec![], vec![])).await;
    settles(match_holders, &seq, &device, &[Some(0)]).await;
    assert_eq!(with_host(&seq, &holder), 0);
    (holder.write(false, vec![stored(0, &seq, 0..2, 4)], vec![], vec![])).await;
    settles(match_holders, &seq, &device, &[Some(8)]).await;
    assert_eq!(with_host(&seq, &holder), 16);
    // The host memory lets go of a block, then of all.
    (holder.write(false, vec![], vec![], vec![removed(3)])).await;
    hosted(1).await;
    assert_eq!(with_host(&seq, &holder), 12);
    (holder.write(false, vec![], vec![], vec![KvEvent::Cleared])).await;
    hosted(0).await;
    assert_eq!(with_host(&seq, &holder), 8);
    // A clear that names no tier empties the lane with the rank's own, where it came
    // among the host tier's events: the block the lane held goes, the one stored after
    // the clear stays.
    (holder.write(false, vec![], vec![], vec![named(1)])).await;
    hosted(1).await;
    assert_eq!(with_host(&seq, &holder), 8);
    let after = vec![KvEvent::Cleared, stored(0, &seq, 0..1, 4)];
    (holder.write(false, vec![KvEvent::Cleared], vec![], after)).await;
    settles(match_holders, &seq, &device, &[Some(0)]).await;
    hosted(1).await;
    assert_eq!(with_host(&seq, &holder), 4);
    // A reset clears the lane with the rank's own.
    (holder.write(true, vec![], vec![], vec![])).await;
    hosted(0).await;
    assert_eq!(match_holders(&seq, &device), [Some(0)]);
}

/// A rank whose host tier is not followed takes no lane for it: the tier's stores and
/// removals are dropped as another tier's, and a clear that names no tier finds nothing
/// of it to empty. One whose tier is followed takes the lane with its first store, not
/// with a removal or a clear.
#[tokio::test]
async fn a_host_lane_is_taken_where_the_tier_is_followed_and_stores() {
    let ttl = Duration::from_secs(120);
    let partition = Partition::start(4, ttl, &tokio::runtime::Handle::current());
    let hosted = || KvEvent::Stored {
        parent: None,
        blocks: vec![StoredBlock {
            hash: EngineHash(7),
            tokens: Arc::from([1, 2, 3, 4]),
        }],
    };
    let removed = || KvEvent::Removed {
        hashes: vec![EngineHash(7)],
    };
    let status = Arc::new(Mutex::new(SourceStatus::default()));
    let plain = partition.hold(status.clone()).unwrap();
    let all = vec![hosted(), removed(), KvEvent::Cleared];
    (plain.write(false, vec![KvEvent::Cleared], vec![], all)).await;
    let dropped = BTreeMap::from([(DropReason::Tier, 2)]);
    until(|| status.lock().dropped_events == dropped).await;
    assert!(plain.host_lane().is_none());
    assert_eq!(status.lock().host_blocks, None);

    let status = Arc::new(Mutex::new(SourceStatus::default()));
    let following = partition.hold(status.clone()).unwrap().hosting();
    let none_stored = vec![KvEvent::Cleared, removed()];
    (following.write(false, vec![KvEvent::Cleared], vec![], none_stored)).await;
    let dropped = BTreeMap::from([(DropReason::Tier, 1)]);
    until(|| status.lock().dropped_events == dropped).await;
    assert!(following.host_lane().is_none());
    (following.write(false, vec![], vec![], vec![hosted()])).await;
    until(|| status.lock().host_blocks == Some(1)).await;
    assert!(following.host_lane().is_some());
}

/// A rank takes its host lane with the first block its host tier stores: one that then
/// finds no lane left keeps its own and drops the tier.
#[tokio::test]
async fn a_rank_takes_its_host_lane_with_its_first_host_store() {
    let ttl = Duration::from_secs(120);
    let partition = Partition::start(4, ttl, &tokio::runtime::Handle::current());
    let status = Arc::new(Mutex::new(SourceStatus::default()));
    let mut holders: Vec<_> = (0..64)
        .map(|_| partition.hold(status.clone()).unwrap().hosting())
        .collect();
    let hosted = || KvEvent::Stored {
        parent: None,
        blocks: vec![StoredBlock {
            hash: EngineHash(7),
            tokens: Arc::from([1, 2, 3, 4]),
        }],
    };
    (holders[0].write(false, vec![], vec![], vec![hosted()])).await;
    assert!(holders[0].host_lane().is_none());
    let dropped = BTreeMap::from([(DropReason::Tier, 1)]);
    until(|| status.lock().dropped_events == dropped).await;
    assert_eq!(status.lock().host_blocks, None);
    // With a lane given back, the next rank to report the tier takes it.
    drop(holders.pop());
    for _ in 0..200 {
        (holders[1].write(false, vec![], vec![], vec![hosted()])).await;
        if holders[1].host_lane().is_some() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(holders[1].host_lane().is_some());
    until(|| status.lock().host_blocks == Some(1)).await;
    assert!(partition.hold(status.clone()).is_none());
}

async fn until(done: impl Fn() -> bool) {
    for _ in 0..200 {
        if done() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("not so after 2 s");
}

/// A prediction holds the full blocks of each prompt routed, each until a TTL after its
/// last routing, apart from the events. A lane given back is free once they are gone.
#[tokio::test]
async fn predictions_last_a_ttl_from_their_last_routing() {
    let ttl = Duration::from_millis(800);
    let partition = Partition::start(4, ttl, &tokio::runtime::Handle::current());
    let status = Arc::new(Mutex::new(SourceStatus::default()));
    let holder = partition.hold(status).unwrap();
    let predictor = partition.predict("w").unwrap();
    let lanes = [Some(predictor.lane())];
    let seq: Vec<u32> = (0..10).collect();
    predictor.record(&seq[..8]);
    settles(match_predicted, &seq, &lanes, &[Some(8)]).await;
    assert_eq!(match_holders(&seq, &[Some(holder.lane())]), [Some(0)]);
    tokio::time::sleep(ttl * 3 / 4).await;
    predictor.record(&seq[..7]);
    // The second block expires a TTL after the first routing, the first after the second.
    settles(match_predicted, &seq, &lanes, &[Some(4)]).await;
    settles(match_predicted, &seq, &lanes, &[Some(0)]).await;

    predictor.record(&seq);
    settles(match_predicted, &seq, &lanes, &[Some(8)]).await;
    drop(predictor);
    let predictor = loop {
        if let Some(predictor) = partition.predict("w") {
            break predictor;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    };
    assert_eq!(match_predicted(&seq, &[Some(predictor.lane())]), [Some(0)]);
}

/// A worker holds the more of what its rank's events and its predictions hold: the
/// predictions go on where the events end, and alone stand in for missing events.
#[tokio::test]
async fn predictions_go_on_where_the_events_end() {
    let ttl = Duration::from_secs(120);
    let partition = Partition::start(4, ttl, &tokio::runtime::Handle::current());
    let status = Arc::new(Mutex::new(SourceStatus::default()));
    let seq: Vec<u32> = (0..17).collect();
    let prefix = hash::prefix_hashes(&seq[..16], 4);
    // Blocks of the events and of the predictions, by worker; `None` without a lane.
    let held = [
        (Some(2), Some(4)),
        (Some(3), Some(1)),
        (None, Some(2)),
        (Some(1), None),
    ];
    let holders: Vec<_> = held
        .iter()
        .map(|_| partition.hold(status.clone()).unwrap())
        .collect();
    let predictors: Vec<_> = held
        .iter()
        .map(|_| partition.predict("w").unwrap())
        .collect();
    let store = |index: &PrefixIndex, lane: Lane, blocks: usize| {
        index.apply(
            lane.1,
            &mut prefix[..blocks].iter().copied().map(Op::Store).collect(),
        );
        lane
    };
    let (events, predicted): (Vec<_>, Vec<_>) = held
        .iter()
        .zip(holders.iter().zip(&predictors))
        .map(|(&(on_events, on_predicted), (holder, predictor))| {
            (
                on_events.map(|blocks| store(&partition.index, holder.lane(), blocks)),
                on_predicted.map(|blocks| store(&partition.predicted, predictor.lane(), blocks)),
            )
        })
        .unzip();
    let want = [Some(16), Some(12), Some(8), Some(4)];
    assert_eq!(match_lanes(&seq, &events, &predicted), want);
}

/// A share group holds a block while any of its ranks does, each group walked in the
/// partition of its ranks; a group without ranks holds nothing.
#[tokio::test]
async fn a_group_holds_what_any_of_its_ranks_holds() {
    let (ttl, runtime) = (Duration::from_secs(120), tokio::runtime::Handle::current());
    let (fours, eights) = (
        Partition::start(4, ttl, &runtime),
        Partition::start(8, ttl, &runtime),
    );
    let status = Arc::new(Mutex::new(SourceStatus::default()));
    let seq: Vec<u32> = (0..17).collect();
    let store = |lane: Lane, block_size: u32, blocks: &[usize]| {
        let prefix = hash::prefix_hashes(&seq[..16], block_size);
        let mut ops = blocks.iter().map(|&b| Op::Store(prefix[b])).collect();
        lane.0.index.apply(lane.1, &mut ops);
        lane
    };
    let holders: Vec<_> = (0..3)
        .map(|_| fours.hold(status.clone()).unwrap())
        .collect();
    // Of the four blocks, rank 0 holds the first two, rank 1 the first and the third, and
    // rank 2 the last one alone.
    let ranks: Vec<Lane> = (holders.iter().zip([&[0, 1][..], &[0, 2], &[3]]))
        .map(|(holder, blocks)| store(holder.lane(), 4, blocks))
        .collect();
    let held = eights.hold(status.clone()).unwrap();
    let other = store(held.lane(), 8, &[0, 1]);
    let groups = [
        vec![ranks[0].clone(), ranks[1].clone()],
        vec![ranks[0].clone(), ranks[2].clone()],
        vec![ranks[1].clone()],
        vec![other],
        vec![],
    ];
    assert_eq!(match_groups(&seq, &groups), [12, 8, 4, 16, 0]);
}

/// A group's lanes are in one partition: their ids would be read in the first lane's.
#[cfg(debug_assertions)]
#[tokio::test]
#[should_panic(expected = "a group's lanes are in one partition")]
async fn a_group_with_lanes_of_two_partitions_is_refused_in_debug_builds() {
    let (ttl, runtime) = (Duration::from_secs(120), tokio::runtime::Handle::current());
    let status = Arc::new(Mutex::new(SourceStatus::default()));
    let lane = |block_size| {
        let partition = Partition::start(block_size, ttl, &runtime);
        partition.hold(status.clone()).unwrap().lane()
    };
    match_groups(&[0; 9], &[vec![lane(4), lane(8)]]);
}

fn resident_bytes() -> u64 {
    let statm = std::fs::read_to_string("/proc/self/statm").unwrap();
    statm
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse::<u64>()
        .unwrap()
        * 4096
}

/// A bench's size: `name` from the environment, `default` without it.
fn size(name: &str, default: usize) -> usize {
    std::env::var(name).map_or(default, |value| value.parse().unwrap())
}

/// `KV_BENCH_WORKERS` (16) holders sharing `KV_BENCH_ENTRIES` (1M) entries of other
/// prefixes, a deterministic prompt of `KV_BENCH_TOKENS` (100k) tokens and its prefix
/// hashes in blocks of 16.
fn filled(index: &PrefixIndex) -> (Vec<HolderId>, Vec<u32>, Vec<PrefixHash>) {
    let workers = size("KV_BENCH_WORKERS", 16);
    let holders: Vec<HolderId> = (0..workers as u8).map(HolderId).collect();
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    for holder in &holders {
        let other = (0..size("KV_BENCH_ENTRIES", 1_000_000) / workers)
            .map(|_| Op::Store(PrefixHash(rng.below(usize::MAX) as u64)));
        index.apply(*holder, &mut other.collect());
    }
    let tokens: Vec<u32> = (0..size("KV_BENCH_TOKENS", 100_000))
        .map(|i| (i * 7919 % 150_000) as u32)
        .collect();
    let prefix = hash::prefix_hashes(&tokens, 16);
    (holders, tokens, prefix)
}

fn percentiles(mut samples: Vec<Duration>) -> String {
    samples.sort();
    let at = |q: f64| samples[((samples.len() as f64 * q) as usize).min(samples.len() - 1)];
    format!("p50 {:?}, p99 {:?}", at(0.5), at(0.99))
}

/// `cargo test --release --lib kv_index::tests::bench -- --ignored --nocapture --test-threads=1`;
/// `filled` reads the sizes, and `KV_BENCH_SAMPLES` (2000) the samples.
#[test]
#[ignore]
fn bench_query_16_workers_100k_tokens() {
    let index = PrefixIndex::default();
    let (holders, tokens, prefix) = filled(&index);
    let (workers, count) = (holders.len(), size("KV_BENCH_SAMPLES", 2000));
    let hashing = (0..count)
        .map(|_| {
            let started = Instant::now();
            std::hint::black_box(hash::prefix_hashes(&tokens, 16));
            started.elapsed()
        })
        .collect();
    println!(
        "prefix hashes of {} tokens: {}",
        tokens.len(),
        percentiles(hashing)
    );
    let mut held = vec![0; workers];
    for (name, full) in [
        ("staggered, worker k holds (k+1)/n of the prefix", false),
        ("worst, all hold all of it", true),
    ] {
        for (k, holder) in holders.iter().enumerate() {
            let target = if full {
                prefix.len()
            } else {
                prefix.len() * (k + 1) / workers
            };
            index.apply(
                *holder,
                &mut prefix[held[k]..target]
                    .iter()
                    .copied()
                    .map(Op::Store)
                    .collect(),
            );
            held[k] = target;
        }
        for hashing in [false, true] {
            let samples = (0..count)
                .map(|_| {
                    let started = Instant::now();
                    let fresh = hashing.then(|| hash::prefix_hashes(&tokens, 16));
                    let found = index.find_matches(fresh.as_deref().unwrap_or(&prefix), &holders);
                    assert_eq!(found.len(), workers);
                    started.elapsed()
                })
                .collect();
            println!("{name}, hashing {hashing}: {}", percentiles(samples));
        }
    }
}

/// `KV_BENCH_BLOCKS` (1M) blocks: the memory they take, and applying them, hashing
/// included.
#[test]
#[ignore]
fn bench_memory_1m_blocks() {
    let wanted = size("KV_BENCH_BLOCKS", 1_000_000);
    let before = resident_bytes();
    let index = PrefixIndex::default();
    let mut tables: Vec<HolderTable> = (0..16).map(|_| HolderTable::default()).collect();
    let mut applying = Duration::ZERO;
    // 16 holders, chains of 64 blocks of 16 tokens.
    for chain in 0..wanted / 64 {
        let h = chain % 16;
        let seq: Vec<u32> = (0..64 * 16).map(|i| (chain * 1024 + i) as u32).collect();
        let event = stored(h, &seq, 0..64, 16);
        let started = Instant::now();
        apply(&index, &mut tables[h], HolderId(h as u8), &event).unwrap();
        applying += started.elapsed();
    }
    let after = resident_bytes();
    let (entries, blocks, bytes) = index.stats();
    println!(
        "{entries} entries, {blocks} blocks: resident +{} MB (index slots {} MB); applied in {applying:?}, {:?} a block",
        (after - before) >> 20,
        bytes >> 20,
        applying / blocks
    );
    assert!(after - before < (200 << 20) * wanted as u64 / 1_000_000);
}

/// What `cache_aware` asks, hashing the request included: 16 workers, worker k holding
/// (k+1)/16 of a 100k-token prompt, in one partition with 1M other entries. `filled` reads
/// the sizes, and `KV_BENCH_SAMPLES` (2000) the samples.
#[tokio::test]
#[ignore]
async fn bench_match_workers_16_workers() {
    let ttl = Duration::from_secs(120);
    let partition = Partition::start(16, ttl, &tokio::runtime::Handle::current());
    let (background, tokens, prefix) = filled(&partition.index);
    let (workers, count) = (background.len(), size("KV_BENCH_SAMPLES", 2000));
    let status = Arc::new(Mutex::new(SourceStatus::default()));
    let holders: Vec<_> = (0..workers)
        .map(|_| partition.hold(status.clone()).unwrap())
        .collect();
    for (k, holder) in holders.iter().enumerate() {
        let held = &prefix[..prefix.len() * (k + 1) / workers];
        partition.index.apply(
            holder.lane().1,
            &mut held.iter().copied().map(Op::Store).collect(),
        );
    }
    let lanes: Vec<_> = holders.iter().map(|holder| Some(holder.lane())).collect();
    // Short of the block of the prompt's last token.
    let all = Some(((tokens.len() - 1) / 16 * 16) as u32);
    let samples = (0..count)
        .map(|_| {
            let started = Instant::now();
            let hits = match_holders(&tokens, &lanes);
            assert_eq!(hits[workers - 1], all);
            started.elapsed()
        })
        .collect();
    println!(
        "match_workers with hashing, {workers} workers: {}",
        percentiles(samples)
    );

    // Every rank's events partial, and each worker predicted to hold its share too.
    let predictors: Vec<_> = (0..workers)
        .map(|_| partition.predict("w").unwrap())
        .collect();
    for (k, predictor) in predictors.iter().enumerate() {
        let held = &prefix[..prefix.len() * (k + 1) / workers];
        partition.predicted.apply(
            predictor.lane().1,
            &mut held.iter().copied().map(Op::Store).collect(),
        );
    }
    let predicted: Vec<_> = predictors.iter().map(|p| Some(p.lane())).collect();
    let samples = (0..count)
        .map(|_| {
            let started = Instant::now();
            let hits = match_lanes(&tokens, &lanes, &predicted);
            assert_eq!(hits[workers - 1], all);
            started.elapsed()
        })
        .collect();
    println!(
        "match_workers with hashing, {workers} partial workers with predictions: {}",
        percentiles(samples)
    );
}

/// One routing of a 100k-token prompt, routed again and again: the request's time, each
/// once the writer is done with the one before, and the writer's, hashing included, for
/// routings queued at once. `KV_BENCH_TOKENS` sizes the prompt.
#[tokio::test]
#[ignore]
async fn bench_predict_100k_tokens() {
    const ROUTINGS: u32 = 32;
    let ttl = Duration::from_secs(120);
    let partition = Partition::start(16, ttl, &tokio::runtime::Handle::current());
    let predictor = partition.predict("w").unwrap();
    let lanes = [Some(predictor.lane())];
    let prompt: Vec<u32> = (0..size("KV_BENCH_TOKENS", 100_000) as u32).collect();
    let mut request = Duration::ZERO;
    for round in 0..=ROUTINGS {
        let last: Vec<u32> = (0..17).map(|i| (round << 20) | i).collect();
        let started = Instant::now();
        predictor.record(&prompt);
        // The first only warms the allocator up.
        if round > 0 {
            request += started.elapsed();
        }
        predictor.record(&last);
        while match_predicted(&last, &lanes) != [Some(16)] {
            tokio::task::yield_now().await;
        }
    }
    let last: Vec<u32> = (0..17).rev().collect();
    let started = Instant::now();
    for _ in 1..ROUTINGS {
        predictor.record(&prompt);
    }
    predictor.record(&last);
    let queued = started.elapsed();
    while match_predicted(&last, &lanes) != [Some(16)] {
        tokio::task::yield_now().await;
    }
    println!(
        "predict, {} tokens: request {:?}, writer {:?}",
        prompt.len(),
        request / ROUTINGS,
        (started.elapsed() - queued) / ROUTINGS
    );
}

/// Both sides of the shard locks: a prefill step's store of 512 blocks applied to a
/// 1M-entry index, alone and while walkers query a 100k-token prompt without pause, and
/// those walks, alone and meanwhile. `KV_BENCH_WALKERS` (0,4) lists the walker counts;
/// `KV_BENCH_WRITE_EVERY_US` (0) paces the writer, which otherwise writes without pause.
#[test]
#[ignore]
fn bench_writer_with_walkers() {
    let index = PrefixIndex::default();
    let (holders, _, prefix) = filled(&index);
    for holder in &holders {
        index.apply(
            *holder,
            &mut prefix.iter().copied().map(Op::Store).collect(),
        );
    }
    let counts = std::env::var("KV_BENCH_WALKERS").map_or(vec![0, 4], |list| {
        list.split(',')
            .map(|walkers| walkers.parse().unwrap())
            .collect()
    });
    // The walks of `walkers` walkers while `work` runs.
    let walking = |walkers: usize, work: &mut dyn FnMut()| {
        let stop = AtomicBool::new(false);
        let walks = Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            for _ in 0..walkers {
                scope.spawn(|| {
                    let mut samples = Vec::new();
                    while !stop.load(Ordering::Relaxed) {
                        let started = Instant::now();
                        drop(index.find_matches(&prefix, &holders));
                        samples.push(started.elapsed());
                    }
                    walks.lock().extend(samples);
                });
            }
            work();
            stop.store(true, Ordering::Relaxed);
        });
        walks.into_inner()
    };
    for walkers in counts {
        if walkers > 0 {
            let walks = walking(walkers, &mut || {
                std::thread::sleep(Duration::from_millis(500))
            });
            println!("walks alone, {walkers} walkers: {}", percentiles(walks));
        }
        let mut samples = Vec::new();
        let pause = Duration::from_micros(size("KV_BENCH_WRITE_EVERY_US", 0) as u64);
        let walks = walking(walkers, &mut || {
            samples = (0..500u32)
                .map(|round| {
                    std::thread::sleep(pause);
                    let seq: Vec<u32> = (0..512 * 16).map(|i| round << 20 | i).collect();
                    let stores = hash::prefix_hashes(&seq, 16);
                    let started = Instant::now();
                    index.apply(
                        HolderId(16),
                        &mut stores.iter().copied().map(Op::Store).collect(),
                    );
                    let elapsed = started.elapsed();
                    index.apply(
                        HolderId(16),
                        &mut stores.into_iter().map(Op::Remove).collect(),
                    );
                    elapsed
                })
                .collect();
        });
        println!(
            "apply 512 stores, {walkers} walkers: {}",
            percentiles(samples)
        );
        if walkers > 0 {
            println!("walks meanwhile: {}", percentiles(walks));
        }
    }
}
