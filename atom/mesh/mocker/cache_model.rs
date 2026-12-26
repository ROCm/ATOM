// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! The cache model of the routing evaluation, as the virtual workers keep it: what the KV
//! cache of each unit (`url@rank`) holds, block by block, of the prompts the unit served.
//! It passes `fixtures/cache_model_vectors.json`, whose `rules` state the model in words:
//!
//! - A unit's device tier has a capacity in blocks. A request holds every block of its
//!   chain from its start to its finish, and the chain grows while the request runs, as by
//!   the blocks its answer fills.
//! - A block no request holds is evictable. Blocks leave in the order their last holder
//!   finished, and of the blocks one request releases the last of its chain leaves first,
//!   so that a prefix outlives what follows it.
//! - The units of a group see each other's device tiers, and a unit copies what it reuses
//!   of another's.
//! - An evicted block falls into the unit's lower tier, if it has one: an LRU with a
//!   capacity of its own, which units may share.
//!
//! The model knows hashes only. It returns every change of a device tier as a [`Change`],
//! which a virtual worker publishes as a KV event.

use std::collections::{BTreeMap, HashMap};

use xxhash_rust::xxh3::xxh3_64_with_seed;

/// A block's hash, chained over the blocks before it: equal hashes are equal prefixes.
pub type BlockHash = u64;

/// The seed of the router's prefix hashes (`src/kv_index/hash.rs`).
const XXH3_SEED: u64 = 1337;

/// The chain of the full blocks of `tokens`, as the router's KV index hashes them: a
/// block's XXH3 content hash, chained onto the hash of the block before it.
pub fn chain(tokens: &[u32], block_tokens: usize) -> Vec<BlockHash> {
    let mut parent: Option<BlockHash> = None;
    let chained = |block: &[u32]| {
        let bytes: Vec<u8> = block.iter().flat_map(|token| token.to_le_bytes()).collect();
        let content = xxh3_64_with_seed(&bytes, XXH3_SEED);
        let hash = match parent {
            None => content,
            Some(parent) => {
                let mut link = [0; 16];
                link[..8].copy_from_slice(&parent.to_le_bytes());
                link[8..].copy_from_slice(&content.to_le_bytes());
                xxh3_64_with_seed(&link, XXH3_SEED)
            }
        };
        parent = Some(hash);
        hash
    };
    tokens
        .chunks_exact(block_tokens.max(1))
        .map(chained)
        .collect()
}

/// A unit of the model: one DP rank of a worker.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct UnitConfig {
    /// Blocks the unit's device tier holds; None for no bound.
    pub capacity: Option<usize>,
    /// The group whose other units' device tiers the unit sees.
    pub group: Option<usize>,
    /// The lower tier, by its index, that takes the blocks the unit evicts.
    pub lower: Option<usize>,
}

/// The leading blocks of a chain a request reuses, by where its unit found them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Hit {
    /// In the unit's own device tier.
    pub gpu: usize,
    /// In the device tier of another unit of its group.
    pub group: usize,
    /// In its lower tier.
    pub store: usize,
}

impl Hit {
    pub fn blocks(&self) -> usize {
        self.gpu + self.group + self.store
    }
}

/// A change of a unit's device tier.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Change {
    /// `hashes` are stored: the blocks of a chain from its block `first` on, after `parent`.
    Stored {
        first: usize,
        parent: Option<BlockHash>,
        hashes: Vec<BlockHash>,
    },
    /// `hashes` are evicted.
    Removed { hashes: Vec<BlockHash> },
}

/// A request a unit is serving.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RequestId(u64);

/// The blocks of a tier, and the order they leave it in.
#[derive(Default)]
struct Tier {
    /// Each block's holders, and when the last of them let go of it.
    blocks: HashMap<BlockHash, (u32, u64)>,
    /// The blocks nothing holds, by when they were let go: the first leaves first.
    idle: BTreeMap<u64, BlockHash>,
}

impl Tier {
    fn has(&self, hash: BlockHash) -> bool {
        self.blocks.contains_key(&hash)
    }

    /// Holds the block once more, if the tier has it.
    fn pin(&mut self, hash: BlockHash) -> bool {
        let Some((holders, let_go)) = self.blocks.get_mut(&hash) else {
            return false;
        };
        if *holders == 0 {
            self.idle.remove(let_go);
        }
        *holders += 1;
        true
    }

    /// Lets go of a block held, at `now`.
    fn unpin(&mut self, hash: BlockHash, now: u64) {
        if let Some((holders, let_go)) = self.blocks.get_mut(&hash) {
            *holders -= 1;
            if *holders == 0 {
                *let_go = now;
                self.idle.insert(now, hash);
            }
        }
    }

    /// Puts a block nothing holds at the end of the order, whether the tier has it or not.
    fn put(&mut self, hash: BlockHash, now: u64) {
        if let Some((_, let_go)) = self.blocks.insert(hash, (0, now)) {
            self.idle.remove(&let_go);
        }
        self.idle.insert(now, hash);
    }

    /// Takes out the block that leaves first.
    fn pop(&mut self) -> Option<BlockHash> {
        let (_, hash) = self.idle.pop_first()?;
        self.blocks.remove(&hash);
        Some(hash)
    }
}

/// The caches of a set of units and the lower tiers below them.
pub struct CacheModel {
    units: Vec<(UnitConfig, Tier)>,
    /// Each lower tier with its capacity, None for no bound.
    lowers: Vec<(Option<usize>, Tier)>,
    /// The unit and the chain of each running request.
    requests: HashMap<u64, (usize, Vec<BlockHash>)>,
    next_request: u64,
    clock: u64,
}

impl CacheModel {
    /// A model of `units` over lower tiers of the capacities `lower_tiers`.
    pub fn new(units: Vec<UnitConfig>, lower_tiers: Vec<Option<usize>>) -> Self {
        let units = units.into_iter().map(|unit| (unit, Tier::default()));
        let lowers = lower_tiers
            .into_iter()
            .map(|capacity| (capacity, Tier::default()));
        Self {
            units: units.collect(),
            lowers: lowers.collect(),
            requests: HashMap::new(),
            next_request: 0,
            clock: 0,
        }
    }

    /// The blocks of `chain` a request on `unit` would reuse: the leading ones of its own
    /// device tier, then block by block those another unit of its group or its lower tier
    /// holds, up to the first block neither has.
    pub fn lookup(&self, unit: usize, chain: &[BlockHash]) -> Hit {
        let (config, device) = &self.units[unit];
        let gpu = chain.iter().take_while(|hash| device.has(**hash)).count();
        let (mut group, mut store) = (0, 0);
        for &hash in &chain[gpu..] {
            if self.peer_has(unit, hash) {
                group += 1;
            } else if config
                .lower
                .is_some_and(|lower| self.lowers[lower].1.has(hash))
            {
                store += 1;
            } else {
                break;
            }
        }
        Hit { gpu, group, store }
    }

    /// Starts a request on `unit`, which takes hold of `chain`: of the blocks the unit
    /// has, and of the others, which the unit stores, reused from elsewhere or computed.
    pub fn start(&mut self, unit: usize, chain: &[BlockHash]) -> (RequestId, Hit, Vec<Change>) {
        let hit = self.lookup(unit, chain);
        // A block reused from the lower tier is the tier's most recently used.
        if let Some(lower) = self.units[unit].0.lower {
            for &hash in &chain[hit.gpu..hit.blocks()] {
                if !self.peer_has(unit, hash) {
                    self.clock += 1;
                    self.lowers[lower].1.put(hash, self.clock);
                }
            }
        }
        let (mut held, mut changes) = (Vec::new(), Vec::new());
        self.hold(unit, &mut held, chain, &mut changes);
        let id = self.next_request;
        self.next_request += 1;
        self.requests.insert(id, (unit, held));
        (RequestId(id), hit, changes)
    }

    /// A running request takes hold of more blocks, which join the end of its chain: the
    /// blocks it computed since, as those its answer fills.
    pub fn extend(&mut self, request: RequestId, blocks: &[BlockHash]) -> Vec<Change> {
        let mut changes = Vec::new();
        if let Some((unit, mut held)) = self.requests.remove(&request.0) {
            self.hold(unit, &mut held, blocks, &mut changes);
            self.requests.insert(request.0, (unit, held));
        }
        changes
    }

    /// Ends a request: the blocks only it held become evictable, the last of its chain
    /// first, and its unit evicts what it holds over its capacity.
    pub fn finish(&mut self, request: RequestId) -> Vec<Change> {
        let mut changes = Vec::new();
        let Some((unit, held)) = self.requests.remove(&request.0) else {
            return changes;
        };
        for &hash in held.iter().rev() {
            self.clock += 1;
            self.units[unit].1.unpin(hash, self.clock);
        }
        while self.room(unit).is_some_and(|room| room < 0) && self.evict(unit, &mut changes) {}
        changes
    }

    /// Blocks in the device tier of `unit`.
    pub fn device_blocks(&self, unit: usize) -> usize {
        self.units[unit].1.blocks.len()
    }

    /// Blocks in the lower tier of `unit`, if it has one.
    pub fn lower_blocks(&self, unit: usize) -> usize {
        let lower = self.units[unit].0.lower;
        lower.map_or(0, |lower| self.lowers[lower].1.blocks.len())
    }

    /// Whether the device tier of `unit` holds the block.
    #[cfg(test)]
    pub(crate) fn holds(&self, unit: usize, hash: BlockHash) -> bool {
        self.units[unit].1.has(hash)
    }

    fn peer_has(&self, unit: usize, hash: BlockHash) -> bool {
        let group = self.units[unit].0.group;
        let mut others = self.units.iter().enumerate();
        group.is_some()
            && others.any(|(other, (config, device))| {
                other != unit && config.group == group && device.has(hash)
            })
    }

    /// The blocks the device tier of a unit with a capacity has room for: negative when it
    /// is over its capacity.
    fn room(&self, unit: usize) -> Option<isize> {
        let (config, device) = &self.units[unit];
        Some(config.capacity? as isize - device.blocks.len() as isize)
    }

    /// Evicts the block of `unit` that leaves first, if any is evictable, into the unit's
    /// lower tier, which drops its least recently used block when over its capacity.
    fn evict(&mut self, unit: usize, changes: &mut Vec<Change>) -> bool {
        let (config, device) = &mut self.units[unit];
        let Some(evicted) = device.pop() else {
            return false;
        };
        match changes.last_mut() {
            Some(Change::Removed { hashes }) => hashes.push(evicted),
            _ => changes.push(Change::Removed {
                hashes: vec![evicted],
            }),
        }
        if let Some(lower) = config.lower {
            let (capacity, tier) = &mut self.lowers[lower];
            self.clock += 1;
            tier.put(evicted, self.clock);
            if capacity.is_some_and(|capacity| tier.blocks.len() > capacity) {
                tier.pop();
            }
        }
        true
    }

    /// A request on `unit` that holds `held` takes hold of `blocks` after them: first of
    /// those the unit has, then of the others, in their order, which the unit stores. A
    /// unit at its capacity evicts for each; with nothing evictable it goes over it.
    fn hold(
        &mut self,
        unit: usize,
        held: &mut Vec<BlockHash>,
        blocks: &[BlockHash],
        changes: &mut Vec<Change>,
    ) {
        let at = held.len();
        let missing: Vec<usize> = (0..blocks.len())
            .filter(|&i| !self.units[unit].1.pin(blocks[i]))
            .collect();
        for i in missing {
            // A chain may repeat a block.
            if self.units[unit].1.pin(blocks[i]) {
                continue;
            }
            if self.room(unit).is_some_and(|room| room <= 0) {
                self.evict(unit, changes);
            }
            self.units[unit].1.blocks.insert(blocks[i], (1, 0));
            match changes.last_mut() {
                Some(Change::Stored { first, hashes, .. }) if *first + hashes.len() == at + i => {
                    hashes.push(blocks[i])
                }
                _ => changes.push(Change::Stored {
                    first: at + i,
                    parent: match i {
                        0 => held.last().copied(),
                        _ => Some(blocks[i - 1]),
                    },
                    hashes: vec![blocks[i]],
                }),
            }
        }
        held.extend_from_slice(blocks);
    }
}

#[cfg(test)]
mod tests {
    use serde_json::Value;

    use super::*;

    fn unit(capacity: usize) -> UnitConfig {
        UnitConfig {
            capacity: Some(capacity),
            ..Default::default()
        }
    }

    fn stored(first: usize, parent: Option<BlockHash>, hashes: &[BlockHash]) -> Change {
        Change::Stored {
            first,
            parent,
            hashes: hashes.to_vec(),
        }
    }

    fn removed(hashes: &[BlockHash]) -> Change {
        Change::Removed {
            hashes: hashes.to_vec(),
        }
    }

    /// The golden values of the router's `kv_index::tests::hashes_follow_smg`.
    #[test]
    fn a_chain_is_hashed_as_the_router_hashes_it() {
        let tokens: Vec<u32> = (1..=9).collect();
        assert_eq!(chain(&tokens, 4), [0xcb38e4d7fb2dca5c, 0x44a2b2379d6d3c3d]);
        assert!(chain(&tokens[..3], 4).is_empty());
        // A block's hash depends on every block before it.
        assert_ne!(chain(&tokens[4..], 4)[0], chain(&tokens, 4)[1]);
    }

    /// The model passes its vectors: each `start` reuses the blocks its step expects, tier
    /// by tier.
    #[test]
    fn the_model_passes_the_shared_vectors() {
        let vectors = include_str!("fixtures/cache_model_vectors.json");
        let vectors: Value = serde_json::from_str(vectors).unwrap();
        assert_eq!(vectors["format"], 1);
        let cases = vectors["cases"].as_array().unwrap();
        assert!(cases.len() >= 16, "{} cases", cases.len());
        let hashes = |blocks: &Value| -> Vec<BlockHash> {
            let blocks = blocks.as_array().unwrap().iter();
            blocks.map(|hash| hash.as_u64().unwrap()).collect()
        };
        for case in cases {
            let name = case["name"].as_str().unwrap();
            let named = |list: &Value| -> Vec<Value> {
                let list = list.as_array().cloned().unwrap_or_default();
                list.iter().map(|item| item["name"].clone()).collect()
            };
            let (units, lowers) = (&case["units"], &case["lower_tiers"]);
            let (unit_names, lower_names) = (named(units), named(lowers));
            let mut groups: Vec<&Value> = Vec::new();
            let configs = units.as_array().unwrap().iter().map(|unit| {
                let group = unit.get("group").map(|group| {
                    let known = groups.iter().position(|other| *other == group);
                    known.unwrap_or_else(|| {
                        groups.push(group);
                        groups.len() - 1
                    })
                });
                let lower = unit.get("lower");
                UnitConfig {
                    capacity: unit["capacity"].as_u64().map(|blocks| blocks as usize),
                    group,
                    lower: lower.map(|lower| lower_names.iter().position(|l| l == lower).unwrap()),
                }
            });
            let capacities = lowers.as_array().into_iter().flatten();
            let capacities = capacities.map(|tier| tier["capacity"].as_u64().map(|b| b as usize));
            let mut model = CacheModel::new(configs.collect(), capacities.collect());
            let mut running = HashMap::new();
            for (at, step) in case["steps"].as_array().unwrap().iter().enumerate() {
                let request = step["request"].as_str().unwrap();
                match step["op"].as_str().unwrap() {
                    "start" => {
                        let unit = unit_names.iter().position(|u| *u == step["unit"]);
                        let (id, hit, _) = model.start(unit.unwrap(), &hashes(&step["chain"]));
                        running.insert(request, id);
                        let expect = |tier: &str| step["expect"][tier].as_u64().unwrap() as usize;
                        let expected = Hit {
                            gpu: expect("gpu"),
                            group: expect("group"),
                            store: expect("store"),
                        };
                        assert_eq!(hit, expected, "{name}, step {at}");
                    }
                    "extend" => {
                        model.extend(running[request], &hashes(&step["blocks"]));
                    }
                    "finish" => {
                        model.finish(running.remove(request).unwrap());
                    }
                    op => panic!("{name}: unknown op {op}"),
                }
            }
        }
    }

    /// What the vectors do not show: the changes. A request's missing blocks are stored
    /// in runs after their parent, each eviction for room before the store it is for.
    #[test]
    fn a_start_stores_the_missing_blocks_and_evicts_for_them() {
        let mut model = CacheModel::new(vec![unit(4)], Vec::new());
        let (first, hit, changes) = model.start(0, &[11, 12, 13]);
        assert_eq!(
            (hit, changes),
            (Hit::default(), vec![stored(0, None, &[11, 12, 13])])
        );
        assert!(model.finish(first).is_empty());
        // The second chain shares a block; its two others need the room of one.
        let (second, hit, changes) = model.start(0, &[11, 21, 22]);
        assert_eq!(hit.gpu, 1);
        let changes_of_second = [
            stored(1, Some(11), &[21]),
            removed(&[13]),
            stored(2, Some(21), &[22]),
        ];
        assert_eq!(changes, changes_of_second);
        assert!(model.finish(second).is_empty());
        assert!([11, 12, 21, 22].iter().all(|&hash| model.holds(0, hash)));
        assert_eq!(model.device_blocks(0), 4);
    }

    /// Every full block of output joins the chain of its request, after the block before it.
    #[test]
    fn an_extension_stores_after_the_end_of_the_chain() {
        let mut model = CacheModel::new(vec![unit(8)], Vec::new());
        let (request, _, _) = model.start(0, &[11, 12]);
        assert_eq!(model.extend(request, &[13]), [stored(2, Some(12), &[13])]);
        assert_eq!(
            model.extend(request, &[14, 15]),
            [stored(3, Some(13), &[14, 15])]
        );
        // A block the unit has is held, not stored again.
        let (other, hit, changes) = model.start(0, &[11, 12, 13]);
        assert_eq!((hit.gpu, changes.len()), (3, 0));
        assert!(model.extend(other, &[14]).is_empty());
    }

    /// A unit whose blocks are all held goes over its capacity, and evicts when a request
    /// finishes: the blocks nothing else holds, from the tail of the chain.
    #[test]
    fn a_finish_evicts_what_the_unit_holds_over_its_capacity() {
        let mut model = CacheModel::new(vec![unit(3)], Vec::new());
        let (first, _, _) = model.start(0, &[11, 12]);
        let (second, _, changes) = model.start(0, &[11, 21, 22]);
        assert_eq!(changes, [stored(1, Some(11), &[21, 22])]);
        assert_eq!(model.device_blocks(0), 4);
        assert_eq!(model.finish(second), [removed(&[22])]);
        assert!(model.finish(first).is_empty());
        assert_eq!(model.device_blocks(0), 3);
    }

    /// A unit sees the device tiers of the units of its own group, and of no other.
    #[test]
    fn a_unit_sees_only_the_units_of_its_group() {
        let of = |group| UnitConfig { group, ..unit(8) };
        let units = vec![of(Some(0)), of(Some(1)), of(None), of(Some(0))];
        let mut model = CacheModel::new(units, Vec::new());
        for other in [1, 2] {
            let (request, _, _) = model.start(other, &[11, 12]);
            model.finish(request);
        }
        assert_eq!(model.lookup(0, &[11, 12]), Hit::default());
        model.start(3, &[11]);
        assert_eq!(
            model.lookup(0, &[11, 12]),
            Hit {
                gpu: 0,
                group: 1,
                store: 0
            }
        );
        assert_eq!(
            model.lookup(2, &[11, 12, 13]),
            Hit {
                gpu: 2,
                group: 0,
                store: 0
            }
        );
    }

    /// A unit stores what it reuses of another unit of its group or of its lower tier, as
    /// it stores what it computes; the other unit keeps its own.
    #[test]
    fn a_reused_block_of_another_tier_is_stored_in_the_unit() {
        let group = UnitConfig {
            group: Some(0),
            lower: Some(0),
            ..unit(2)
        };
        let mut model = CacheModel::new(vec![group, group], vec![Some(8)]);
        let (first, _, _) = model.start(0, &[11, 12]);
        model.finish(first);
        let (second, hit, changes) = model.start(1, &[11, 12, 13]);
        assert_eq!(
            hit,
            Hit {
                gpu: 0,
                group: 2,
                store: 0
            }
        );
        assert_eq!(changes, [stored(0, None, &[11, 12, 13])]);
        assert_eq!(model.finish(second), [removed(&[13])]);
        assert_eq!((model.device_blocks(0), model.device_blocks(1)), (2, 2));
        // Block 13 fell into the lower tier, where the other unit finds it.
        assert_eq!(model.lower_blocks(0), 1);
        let (_, hit, changes) = model.start(0, &[11, 12, 13]);
        assert_eq!(
            hit,
            Hit {
                gpu: 2,
                group: 0,
                store: 1
            }
        );
        assert_eq!(changes, [stored(2, Some(12), &[13])]);
    }
}
