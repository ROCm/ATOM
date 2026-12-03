//! KV event payloads as vLLM encodes them, and ATOM after it (ROCm/ATOM#3275): a batch
//! is the msgpack array `[ts, events, data_parallel_rank]`, each event a map tagged by
//! `type`, and fields not read here are ignored. Of the full-attention group, the device
//! tier is followed, the part of it a rank shares, and the rank's own host-memory tier:
//! group 0, or the group a hybrid model's stores name (DeepSeek-V4.1's on vLLM is its
//! fifth). Any other event shape, such as the arrays ATOM sent before #3275, is dropped
//! as `Decode`.

use std::sync::Arc;

use rmpv::Value;

use super::model::{DropReason, EngineHash, KvEvent, StoredBlock};

/// The tier of the blocks of a rank's device pool its share group copies from, where the
/// rank keeps the rest private.
const SHARED_TIER: &str = "GPU_SHARED";

/// The tier of the blocks a rank keeps in its own host memory once its device cache let go
/// of them, and restores from there: vLLM's `CPU` (its `SimpleCPUOffloadConnector`), and
/// the other names the KV events design takes for the tier. A name is matched as it is
/// written: vLLM's Mooncake Store connector reports its pool's objects as `cpu`, which is
/// not one.
const HOST_TIERS: [&str; 4] = ["CPU", "HOST", "HOST_PINNED", "CPU_PINNED"];

/// The kinds vLLM gives the specs of a full-attention group, its `FullAttentionSpec`
/// subclasses: the blocks of such a group hold a prompt's prefix.
const FULL_ATTENTION_KINDS: [&str; 3] = ["full_attention", "mla_attention", "sink_full_attention"];

#[derive(Debug, Clone, PartialEq)]
pub struct DecodedBatch {
    pub ts: f64,
    pub dp_rank: Option<u32>,
    pub events: Vec<KvEvent>,
    /// The events of the shared tier, which name blocks by hash alone: stored ones carry
    /// no tokens.
    pub shared: Vec<KvEvent>,
    /// The events of the rank's host-memory tier: a stored block carries its tokens, or
    /// none when the engine no longer has them, and is then named by its hash alone. A
    /// clear that names no tier is of every tier: it is here too, where it came.
    pub host: Vec<KvEvent>,
    /// Why each event missing from `events`, `shared` and `host` was left out.
    pub dropped: Vec<DropReason>,
}

#[derive(Clone, Copy, PartialEq)]
enum Tier {
    Device,
    Shared,
    Host,
    /// A clear that names no tier: the rank's whole cache, as the engines mean it.
    Every,
}

/// A payload that is not a batch at all.
#[derive(Debug, thiserror::Error)]
#[error("malformed KV event batch: {0}")]
pub struct DecodeError(String);

/// What is followed of one source's events: blocks of `block_size` tokens, of one KV
/// cache group, which the source's stores name as they are decoded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Followed {
    block_size: u32,
    group: Option<u32>,
}

impl Followed {
    /// Of a source whose blocks hold `block_size` tokens, at least 1.
    pub fn new(block_size: u32) -> Self {
        Self {
            block_size,
            group: None,
        }
    }

    /// The KV cache group followed, once a store has named its kind. None until then, and
    /// of a source that names none, as ATOM: group 0 is followed.
    pub fn group(&self) -> Option<u32> {
        self.group
    }
}

/// Decodes a payload of the source `followed` is of, the next it sent.
pub fn decode(payload: &[u8], followed: &mut Followed) -> Result<DecodedBatch, DecodeError> {
    let malformed = |what: &str| DecodeError(what.into());
    let batch = rmpv::decode::read_value(&mut &*payload).map_err(|e| DecodeError(e.to_string()))?;
    let Value::Array(items) = batch else {
        return Err(malformed("not an array"));
    };
    let ts = items
        .first()
        .and_then(Value::as_f64)
        .filter(|ts| ts.is_finite())
        .ok_or_else(|| malformed("no ts"))?;
    let events = items
        .get(1)
        .and_then(Value::as_array)
        .ok_or_else(|| malformed("no events"))?;
    let dp_rank = match items.get(2) {
        None | Some(Value::Nil) => None,
        Some(rank) => Some(as_u32(rank).ok_or_else(|| malformed("bad data_parallel_rank"))?),
    };
    let mut batch = DecodedBatch {
        ts,
        dp_rank,
        events: Vec::with_capacity(events.len()),
        shared: Vec::new(),
        host: Vec::new(),
        dropped: Vec::new(),
    };
    for event in events {
        match decode_event(event, followed) {
            Ok((event, Tier::Device)) => batch.events.push(event),
            Ok((event, Tier::Shared)) => batch.shared.push(event),
            Ok((event, Tier::Host)) => batch.host.push(event),
            // The shared lane follows the device tier's events.
            Ok((event, Tier::Every)) => {
                batch.host.push(event.clone());
                batch.events.push(event);
            }
            Err(reason) => batch.dropped.push(reason),
        }
    }
    Ok(batch)
}

fn decode_event(event: &Value, followed: &mut Followed) -> Result<(KvEvent, Tier), DropReason> {
    let Value::Map(fields) = event else {
        return Err(DropReason::Decode);
    };
    let fields = Fields(fields);
    let kind = fields.get("type").and_then(Value::as_str);
    let tier = match kind {
        Some("BlockStored" | "BlockRemoved" | "AllBlocksCleared") => tier(&fields)?,
        _ => return Err(DropReason::Decode),
    };
    let event = match kind {
        Some("AllBlocksCleared") if fields.get("medium").is_none() => {
            return Ok((KvEvent::Cleared, Tier::Every));
        }
        Some("AllBlocksCleared") => KvEvent::Cleared,
        Some("BlockStored") if tier != Tier::Shared => stored(&fields, followed, tier)?,
        _ => {
            in_group(&fields, None, followed)?;
            let hashes = hashes(&fields)?;
            if kind == Some("BlockRemoved") {
                KvEvent::Removed { hashes }
            } else {
                let block = |hash| StoredBlock {
                    hash,
                    tokens: Arc::from([]),
                };
                KvEvent::Stored {
                    parent: None,
                    blocks: hashes.into_iter().map(block).collect(),
                }
            }
        }
    };
    Ok((event, tier))
}

/// A store of blocks with their tokens. One of the host tier may carry none, as vLLM's does
/// of a block whose tokens it no longer has: its blocks are then named by hash alone.
fn stored(fields: &Fields, followed: &mut Followed, tier: Tier) -> Result<KvEvent, DropReason> {
    let size = fields.get("block_size").and_then(as_u32);
    in_group(fields, size, followed)?;
    let block_size = followed.block_size;
    // ATOM marks every block of a multimodal prompt with the request's media seed.
    let marked = match fields.get("extra_keys") {
        None => false,
        Some(Value::Array(keys)) => keys.iter().any(|key| !key.is_nil()),
        Some(_) => return Err(DropReason::Decode),
    };
    if marked || fields.get("lora_id").is_some() || fields.get("lora_name").is_some() {
        return Err(DropReason::Namespace);
    }
    if size.ok_or(DropReason::Decode)? != block_size {
        return Err(DropReason::BlockSize);
    }
    let hashes = hashes(fields)?;
    let parent = fields
        .get("parent_block_hash")
        .map(|hash| engine_hash(hash).ok_or(DropReason::Decode))
        .transpose()?;
    let tokens = match fields.get("token_ids") {
        None if tier == Tier::Host => Vec::new(),
        tokens => tokens
            .and_then(Value::as_array)
            .ok_or(DropReason::Decode)?
            .iter()
            .map(|token| as_u32(token).ok_or(DropReason::Decode))
            .collect::<Result<Vec<_>, _>>()?,
    };
    if tokens.is_empty() && tier == Tier::Host {
        let block = |hash| StoredBlock {
            hash,
            tokens: Arc::from([]),
        };
        let blocks = hashes.into_iter().map(block).collect();
        return Ok(KvEvent::Stored { parent, blocks });
    }
    if tokens.len() != hashes.len() * block_size as usize {
        return Err(DropReason::Decode);
    }
    let blocks = hashes
        .into_iter()
        .zip(tokens.chunks_exact(block_size as usize))
        .map(|(hash, tokens)| StoredBlock {
            hash,
            tokens: tokens.into(),
        })
        .collect();
    Ok(KvEvent::Stored { parent, blocks })
}

/// The device tier is `GPU`, or no medium at all; the shared tier is `GPU_SHARED`; the
/// host tier is one of `HOST_TIERS`, unless the event says the blocks are not in the
/// rank's own host memory: an `ownership` names a secondary offloading tier, and a
/// `locality` of `REMOTE` one off the publisher's node. Those are a store's or a pool's
/// objects, which the store is asked for.
fn tier(fields: &Fields) -> Result<Tier, DropReason> {
    match fields.get("medium").map(Value::as_str) {
        None | Some(Some("GPU")) => Ok(Tier::Device),
        Some(Some(SHARED_TIER)) => Ok(Tier::Shared),
        Some(Some(medium)) if HOST_TIERS.contains(&medium) => {
            let remote = fields.get("locality").and_then(Value::as_str) == Some("REMOTE");
            if remote || fields.get("ownership").is_some() {
                return Err(DropReason::Storage);
            }
            Ok(Tier::Host)
        }
        Some(Some(_)) => Err(DropReason::Tier),
        Some(None) => Err(DropReason::Decode),
    }
}

/// Whether an event is of the KV cache group followed, a store one of blocks of `stored`
/// tokens. ATOM leaves `group_idx` and `kv_cache_spec_kind` out for its full-attention
/// group 0. vLLM gives every event its group, and a store the kind of its group's specs:
/// the group followed is the first a store names with a full-attention kind and blocks of
/// the source's size. The sliding-window groups of a hybrid model are so left out, and a
/// full-attention group whose blocks are another size. An event that names no kind, as a
/// removal, is of the group followed: group 0 until a store has named one.
fn in_group(
    fields: &Fields,
    stored: Option<u32>,
    followed: &mut Followed,
) -> Result<(), DropReason> {
    let group = match fields.get("group_idx") {
        None => 0,
        Some(group) => as_u32(group).ok_or(DropReason::Decode)?,
    };
    let kind = match fields.get("kv_cache_spec_kind") {
        None => None,
        Some(kind) => Some(kind.as_str().ok_or(DropReason::Decode)?),
    };
    match kind {
        Some(kind) if !FULL_ATTENTION_KINDS.contains(&kind) => return Err(DropReason::Group),
        Some(_) if followed.group.is_none() && stored == Some(followed.block_size) => {
            followed.group = Some(group);
        }
        _ => {}
    }
    if group == followed.group.unwrap_or(0) {
        Ok(())
    } else {
        Err(DropReason::Group)
    }
}

fn hashes(fields: &Fields) -> Result<Vec<EngineHash>, DropReason> {
    let hashes = fields.get("block_hashes").and_then(Value::as_array);
    hashes
        .ok_or(DropReason::Decode)?
        .iter()
        .map(|hash| engine_hash(hash).ok_or(DropReason::Decode))
        .collect()
}

/// ATOM's xxh64 hashes are u64; negative ones, as vLLM's can be, are bit-cast.
fn engine_hash(value: &Value) -> Option<EngineHash> {
    let Value::Integer(n) = value else {
        return None;
    };
    n.as_u64()
        .or_else(|| n.as_i64().map(|n| n as u64))
        .map(EngineHash)
}

fn as_u32(value: &Value) -> Option<u32> {
    value.as_u64().and_then(|n| u32::try_from(n).ok())
}

/// An event's fields by name, an absent field and a nil one alike.
struct Fields<'a>(&'a [(Value, Value)]);

impl<'a> Fields<'a> {
    fn get(&self, name: &str) -> Option<&'a Value> {
        let (_, value) = self.0.iter().find(|(key, _)| key.as_str() == Some(name))?;
        Some(value).filter(|value| !value.is_nil())
    }
}

#[cfg(test)]
pub(crate) mod tests;
