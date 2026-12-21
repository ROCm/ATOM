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

use std::{fmt::Debug, sync::Arc, time::Duration};

use async_trait::async_trait;
pub(crate) use partition::{match_lanes, Holder, Lane, Partition, Predictor};

use crate::core::Worker;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct PrefixHash(u64);

/// A rank's lane in its partition: one of the 64 bits of the index's masks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct HolderId(u8);

/// A rank's prefill backlog as its engine last reported it on its KV event stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RankBacklog {
    /// Prompt tokens the rank still has to prefill, of the requests it has taken from
    /// its input queue.
    pub left: u64,
    /// How many requests it has taken from its input queue so far.
    pub ingested: u64,
    /// The last of those a router sent it, oldest first, as
    /// [`crate::kv_events::model::request_key`]s.
    pub recent: Arc<[u64]>,
    /// Grows with every snapshot of the rank.
    pub version: u64,
    /// Since the snapshot arrived.
    pub age: Duration,
}

/// What policies read of the index.
#[async_trait]
pub(crate) trait PrefixMatchProvider: Send + Sync + Debug {
    /// The leading tokens of `tokens` each worker's device cache holds, in the order of
    /// `workers`: by its KV events when they are exact, raised to the prompts routed to it
    /// when they are partial, and by those prompts alone when it has none indexed.
    /// `Some(0)` for a worker that holds none of them, `None` for one the index knows
    /// nothing of. The walk read-locks the shards of the partitions it reads.
    fn match_workers(&self, tokens: &[u32], workers: &[Arc<dyn Worker>]) -> Vec<Option<u32>>;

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

    /// Each worker's prefill backlog as its rank last reported it, in the order of
    /// `workers`; None for a rank that reports none, or whose stream is not connected.
    fn prefill_backlogs(&self, workers: &[Arc<dyn Worker>]) -> Vec<Option<RankBacklog>> {
        vec![None; workers.len()]
    }

    /// Grows whenever a rank reports a request's prefix reuse: a reader that saw the
    /// same value has nothing to take.
    fn reuse_generation(&self) -> u64 {
        0
    }

    /// The reuse reports of `worker`'s rank since the last call: each request's
    /// [`crate::kv_events::model::request_key`] and the prompt tokens it reused.
    fn take_reuse(&self, _worker: &str) -> Vec<(u64, u32)> {
        Vec::new()
    }
}
