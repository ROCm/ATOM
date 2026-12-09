// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! The store under the device pools of a share group, as the router counts it: an UMBP
//! server with a DRAM store keeps what the group's pools held once they let go of it, and
//! a rank of the group loads a prefix from there when no pool holds it. The server tells
//! nobody outside what the store holds, so the router counts in it every block a rank of
//! the group stored, until an engine reports it gone (a `BlockRemoved` on the `CPU`
//! medium), a rank of the group clears its pool, or more came after it than the table
//! keeps. An engine's start, the startup clear of its stream, is no clear of the store:
//! the monitor applies it to the rank's own lane alone.
//!
//! The stores of one model and block size are lanes of one index, apart from the ranks':
//! a group's ranks may be in several partitions, as prefill and decode workers on one
//! server are, and all of them write to the one store.

use std::sync::Arc;

use parking_lot::Mutex;

use super::{
    index::{Backed, BackedTable, PrefixIndex},
    partition::reusable_prefix,
    HolderId,
};

/// The stores of one model and block size, each on a lane.
pub(crate) struct BackingIndex {
    block_size: u32,
    index: PrefixIndex,
    /// Lanes taken, by bit.
    lanes: Mutex<u64>,
}

impl BackingIndex {
    pub(crate) fn new(block_size: u32) -> Arc<Self> {
        Arc::new(Self {
            block_size,
            index: PrefixIndex::default(),
            lanes: Mutex::new(0),
        })
    }

    /// Prefixes in the index, and lanes taken.
    #[cfg(test)]
    pub(super) fn stats(&self) -> (usize, u32) {
        (self.index.stats().0, self.lanes.lock().count_ones())
    }

    /// A lane for the store of one share group; None once all 64 are taken.
    pub(crate) fn hold(self: &Arc<Self>) -> Option<Arc<Backing>> {
        let mut lanes = self.lanes.lock();
        let free = lanes.trailing_ones();
        (free < 64).then(|| {
            *lanes |= 1 << free;
            Arc::new(Backing {
                id: HolderId(free as u8),
                stores: self.clone(),
                table: Mutex::default(),
            })
        })
    }
}

/// The store of one share group, held by the ranks of the group that are followed.
pub(crate) struct Backing {
    id: HolderId,
    stores: Arc<BackingIndex>,
    /// Under its lock from a change to its place in the index: the writers of the
    /// partitions the group's ranks are in apply one after the other.
    table: Mutex<BackedTable>,
}

impl Backing {
    /// Applies and drains what a rank of the group told the store; the blocks it then
    /// counts.
    pub(super) fn apply(&self, backed: &mut Vec<Backed>) -> usize {
        let mut table = self.table.lock();
        if backed.is_empty() {
            return table.len();
        }
        let mut ops = Vec::new();
        table.apply(backed, &mut ops);
        self.stores.index.apply(self.id, &mut ops);
        table.len()
    }

    #[cfg(test)]
    pub(super) fn keep(&self, max_blocks: usize) {
        self.table.lock().max_blocks = max_blocks;
    }

    #[cfg(test)]
    pub(super) fn lane(&self) -> u8 {
        self.id.0
    }
}

/// The last rank of the group is no longer followed: the lane is empty before it is free.
impl Drop for Backing {
    fn drop(&mut self) {
        let mut ops = Vec::new();
        self.table.get_mut().clear(&mut ops);
        self.stores.index.apply(self.id, &mut ops);
        *self.stores.lanes.lock() &= !(1 << self.id.0);
    }
}

/// The tokens of `tokens` each of `asked` adds: a store, and the leading tokens its rank
/// will hold without it. A rank's engine takes from the store the blocks that follow
/// those, in a row. One hashing and one walk per index.
pub(crate) fn match_backed(tokens: &[u32], asked: &[(Arc<Backing>, u32)]) -> Vec<u32> {
    let mut adds = vec![0; asked.len()];
    let mut walked: Vec<&Arc<BackingIndex>> = Vec::new();
    for (backing, _) in asked {
        let stores = &backing.stores;
        if walked.iter().any(|walked| Arc::ptr_eq(walked, stores)) {
            continue;
        }
        walked.push(stores);
        let (at, runs): (Vec<usize>, Vec<(HolderId, u32)>) = (asked.iter().enumerate())
            .filter(|(_, (other, _))| Arc::ptr_eq(&other.stores, stores))
            .map(|(i, (other, held))| (i, (other.id, held / stores.block_size)))
            .unzip();
        let prefix = reusable_prefix(tokens, stores.block_size);
        for (i, blocks) in at.into_iter().zip(stores.index.find_runs(&prefix, &runs)) {
            adds[i] = blocks * stores.block_size;
        }
    }
    adds
}
