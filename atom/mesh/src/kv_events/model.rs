//! KV events as the router keeps them, whatever the engine's wire format.

use std::sync::Arc;

use serde::Serialize;

/// A block hash as the engine computes it: u64 as is, i64 bit-cast.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct EngineHash(pub u64);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredBlock {
    pub hash: EngineHash,
    /// The block's `block_size` tokens.
    pub tokens: Arc<[u32]>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KvEvent {
    /// `blocks` continue the chain that ends at `parent`, or start one.
    Stored {
        parent: Option<EngineHash>,
        blocks: Vec<StoredBlock>,
    },
    Removed {
        hashes: Vec<EngineHash>,
    },
    Cleared,
}

/// Told the chains the ranks' devices start, as their batches are applied: a store whose
/// key rule is checked against the engines' own block hashes.
pub trait ChainWatch: Send + Sync {
    /// `worker`'s device stored `blocks` from a prompt's first token on, each with its
    /// tokens, in a batch its engine made at `ts`, in seconds of its clock. Called from
    /// the rank's stream: it must not wait.
    fn chain_started(&self, worker: &str, ts: f64, blocks: &[StoredBlock]);
}

/// Why an event was left out, as `/kv_events/sources` counts them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DropReason {
    /// Not an event of a documented type and shape.
    Decode,
    /// Another tier than the rank's own: its device's (`GPU`), the part of it the rank
    /// shares, and its host memory. Also a host tier's event the partition has no lane for.
    Tier,
    /// An object of a store or a pool the rank reads, not of its own host memory: a host
    /// tier's event with an `ownership`, or a `locality` of `REMOTE`. What a store holds
    /// is asked of the store.
    Storage,
    /// Another KV cache group than the full-attention one followed: group 0, or the one a
    /// hybrid model's stores name.
    Group,
    /// LoRA or media-seeded blocks, which a prompt's tokens alone cannot hash to.
    Namespace,
    /// Another block size than the source reports.
    BlockSize,
    /// A store whose parent block the rank's holder does not hold, as when the parent was
    /// stored before the subscription.
    UnknownParent,
    /// A store past the blocks one holder may index.
    Capacity,
}
