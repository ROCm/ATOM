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

/// What an ATOM rank reports beside its blocks, for a router that picks the rank itself
/// (`ATOM_KV_EVENTS_BACKLOG`, `ATOM_KV_EVENTS_REUSE`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RoutingEvent {
    /// The rank's prefill backlog, a snapshot that replaces every earlier one: `left`
    /// prompt tokens still to prefill, of the `ingested` requests it took from its
    /// input queue so far, the last of them `recent` ([`request_key`]s, oldest first).
    Backlog {
        left: u64,
        ingested: u64,
        recent: Vec<u64>,
    },
    /// The prompt tokens a request ([`request_key`]) reused when its prefill started.
    Reuse { request: u64, reused: u32 },
}

/// A request id as routing events name it, and as the policy that placed the request
/// looks it up.
pub fn request_key(id: &str) -> u64 {
    xxhash_rust::xxh3::xxh3_64(id.as_bytes())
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
