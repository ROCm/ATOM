//! The router's index of the prefixes each worker rank's device cache holds, fed by the
//! rank's KV events and predicted from the prompts routed to it, and the matches
//! `cache_aware` routes by.
//!
//! One partition per model, pool and block size, each rank on a lane of its own. The partition's
//! writer thread alone applies the ranks' admitted batches (`partition`); requests walk the
//! index concurrently (`index`). Keys chain hashes of the blocks' tokens (`hash`), so the
//! engines' own block hashes are only translated, never compared.

mod hash;
mod index;
mod partition;
#[cfg(test)]
mod tests;

use std::{fmt::Debug, sync::Arc};

use async_trait::async_trait;
pub(crate) use partition::{match_lanes, Holder, Lane, Partition, Predictor};

use crate::core::Worker;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct PrefixHash(u64);

/// The hash of each full block of `tokens`, chained to the block before it, as the
/// index keys the blocks it matches a prompt with.
pub(crate) fn block_hashes(tokens: &[u32], block_size: u32) -> Vec<u64> {
    if block_size == 0 {
        return Vec::new();
    }
    let hashes = hash::prefix_hashes(tokens, block_size);
    hashes.into_iter().map(|PrefixHash(hash)| hash).collect()
}

/// The workers of a list, by their index, whose hit is what their exact KV events say
/// alone. Up to 64 workers it holds no memory of its own.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct ExactHits {
    first: u64,
    more: Vec<u64>,
}

impl ExactHits {
    pub(crate) fn insert(&mut self, index: usize) {
        let bit = 1 << (index % 64);
        match index / 64 {
            0 => self.first |= bit,
            word => {
                if self.more.len() < word {
                    self.more.resize(word, 0);
                }
                self.more[word - 1] |= bit;
            }
        }
    }

    pub(crate) fn contains(&self, index: usize) -> bool {
        let word = match index / 64 {
            0 => self.first,
            word => self.more.get(word - 1).copied().unwrap_or(0),
        };
        word & (1 << (index % 64)) != 0
    }
}

/// A rank's lane in its partition: one of the 64 bits of the index's masks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct HolderId(u8);

/// What policies read of the index.
#[async_trait]
pub(crate) trait PrefixMatchProvider: Send + Sync + Debug {
    /// The leading tokens of `tokens` each worker's device cache holds, in the order of
    /// `workers`: by its KV events when they are exact, raised to the prompts routed to it
    /// when they are partial, and by those prompts alone when it has none indexed.
    /// `Some(0)` for a worker that holds none of them, `None` for one the index knows
    /// nothing of. The walk read-locks the shards of the partitions it reads.
    fn match_workers(&self, tokens: &[u32], workers: &[Arc<dyn Worker>]) -> Vec<Option<u32>>;

    /// [`Self::match_workers`], and for each worker whether that is what its exact KV
    /// events say alone: not where the prompts routed to it stand in for events it has
    /// lost or never sent, nor where the index knows nothing of it.
    fn match_exact(
        &self,
        tokens: &[u32],
        workers: &[Arc<dyn Worker>],
    ) -> (Vec<Option<u32>>, ExactHits) {
        let hits = self.match_workers(tokens, workers);
        let mut exact = ExactHits::default();
        let known = hits.iter().enumerate().filter(|(_, hit)| hit.is_some());
        known.for_each(|(index, _)| exact.insert(index));
        (hits, exact)
    }

    /// Predicts that `worker` will hold `tokens`, routed to it, without waiting for the
    /// index's writer.
    fn on_routed(&self, _tokens: &[u32], _worker: &dyn Worker) {}

    /// The tokens of `tokens` each worker's engine will report cached, in the order of
    /// `workers`, when its device cache holds what `device` says: that, with what it then
    /// loads from a store `store_weight` counts; None where `device` is, or where that
    /// store does not answer.
    async fn cached_tokens(
        &self,
        _tokens: &[u32],
        _workers: &[Arc<dyn Worker>],
        device: &[Option<u32>],
    ) -> Vec<Option<u32>> {
        device.to_vec()
    }

    /// What a token an engine loads from a store counts for in a match rate, against one
    /// its device cache holds: 0 while no store is asked.
    fn store_weight(&self) -> f64 {
        0.0
    }
}
