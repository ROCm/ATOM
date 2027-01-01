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
    /// The registration of `worker` its chains are wanted for, if they are. Asked once for
    /// a stream, as it is attached: the batches of a rank whose chains are not wanted are
    /// not read for them, so what makes a worker's chains wanted is done before its
    /// stream is attached. The stream gives the registration back with all it tells, and
    /// what it tells once the worker is registered again counts for nothing.
    fn watches(&self, worker: &str) -> Option<u64>;

    /// `worker`'s device stored `blocks` from a prompt's first token on, each with its
    /// tokens, in a batch its engine made at `ts`, in seconds of its clock. Called from
    /// the rank's stream: it must not wait. True when the blocks that continue the chain
    /// are wanted too: the next store that continues it is then told `chain_continued`.
    fn chain_started(
        &self,
        worker: &str,
        registration: u64,
        ts: f64,
        blocks: &[StoredBlock],
    ) -> bool;

    /// `worker`'s device stored `blocks` after those of the chain told last, which wanted
    /// them. True when the blocks that continue these are wanted too.
    fn chain_continued(&self, worker: &str, registration: u64, blocks: &[StoredBlock]) -> bool;

    /// `worker`'s stream starts over at the batch being applied, after lost batches or a
    /// lost connection: its engine may be another, restarted at the same address. Called
    /// before the chains of that batch are told, from the rank's stream.
    fn stream_reset(&self, worker: &str, registration: u64);
}

/// Why an event was left out, as `/kv_events/sources` counts them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DropReason {
    /// Not an event of a documented type and shape.
    Decode,
    /// Another tier than the device's (`GPU`), the only one followed.
    Tier,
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
