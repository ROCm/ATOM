//! ATOM's KV event payloads (ROCm/ATOM#3275), encoded as vLLM encodes its own: a batch
//! is the msgpack array `[ts, events, data_parallel_rank]`, each event a map tagged by
//! `type`, and fields not read here are ignored. Only the device tier of the
//! full-attention group 0 is followed. Any other event shape, such as the arrays ATOM
//! sent before #3275, is dropped as `Decode`.

use rmpv::Value;

use super::model::{request_key, DropReason, EngineHash, KvEvent, RoutingEvent, StoredBlock};

#[derive(Debug, Clone, PartialEq)]
pub struct DecodedBatch {
    pub ts: f64,
    pub dp_rank: Option<u32>,
    pub events: Vec<KvEvent>,
    /// The rank's backlog snapshots and reuse reports, which are no change of its cache.
    pub routing: Vec<RoutingEvent>,
    /// Why each event missing from `events` and `routing` was left out.
    pub dropped: Vec<DropReason>,
}

/// A payload that is not a batch at all.
#[derive(Debug, thiserror::Error)]
#[error("malformed KV event batch: {0}")]
pub struct DecodeError(String);

/// Decodes a payload from a source whose blocks hold `block_size` tokens, at least 1.
pub fn decode(payload: &[u8], block_size: u32) -> Result<DecodedBatch, DecodeError> {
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
        routing: Vec::new(),
        dropped: Vec::new(),
    };
    for event in events {
        match routing_event(event) {
            Some(Ok(event)) => batch.routing.push(event),
            Some(Err(reason)) => batch.dropped.push(reason),
            None => match decode_event(event, block_size) {
                Ok(event) => batch.events.push(event),
                Err(reason) => batch.dropped.push(reason),
            },
        }
    }
    Ok(batch)
}

/// `event` if it is one of ATOM's routing events; None for any other.
fn routing_event(event: &Value) -> Option<Result<RoutingEvent, DropReason>> {
    let Value::Map(fields) = event else {
        return None;
    };
    let fields = Fields(fields);
    let count = |name: &str| fields.get(name).and_then(Value::as_u64);
    let event = match fields.get("type").and_then(Value::as_str)? {
        "PrefillBacklog" => (|| {
            let recent = fields.get("recent_ids")?.as_array()?;
            let recent = recent.iter().map(|id| id.as_str().map(request_key));
            Some(RoutingEvent::Backlog {
                left: count("left")?,
                ingested: count("ingested")?,
                recent: recent.collect::<Option<_>>()?,
            })
        })(),
        "PrefixReuse" => (|| {
            Some(RoutingEvent::Reuse {
                request: request_key(fields.get("request_id")?.as_str()?),
                reused: count("reused")?.min(u64::from(u32::MAX)) as u32,
            })
        })(),
        _ => return None,
    };
    Some(event.ok_or(DropReason::Decode))
}

fn decode_event(event: &Value, block_size: u32) -> Result<KvEvent, DropReason> {
    let Value::Map(fields) = event else {
        return Err(DropReason::Decode);
    };
    let fields = Fields(fields);
    match fields.get("type").and_then(Value::as_str) {
        Some("BlockStored") => stored(&fields, block_size),
        Some("BlockRemoved") => {
            on_device(&fields)?;
            full_attention(&fields)?;
            Ok(KvEvent::Removed {
                hashes: hashes(&fields)?,
            })
        }
        Some("AllBlocksCleared") => on_device(&fields).map(|()| KvEvent::Cleared),
        _ => Err(DropReason::Decode),
    }
}

fn stored(fields: &Fields, block_size: u32) -> Result<KvEvent, DropReason> {
    on_device(fields)?;
    full_attention(fields)?;
    // ATOM marks every block of a multimodal prompt with the request's media seed.
    let marked = match fields.get("extra_keys") {
        None => false,
        Some(Value::Array(keys)) => keys.iter().any(|key| !key.is_nil()),
        Some(_) => return Err(DropReason::Decode),
    };
    if marked || fields.get("lora_id").is_some() || fields.get("lora_name").is_some() {
        return Err(DropReason::Namespace);
    }
    let size = fields.get("block_size").and_then(as_u32);
    if size.ok_or(DropReason::Decode)? != block_size {
        return Err(DropReason::BlockSize);
    }
    let hashes = hashes(fields)?;
    let parent = fields
        .get("parent_block_hash")
        .map(|hash| engine_hash(hash).ok_or(DropReason::Decode))
        .transpose()?;
    let tokens = fields
        .get("token_ids")
        .and_then(Value::as_array)
        .ok_or(DropReason::Decode)?
        .iter()
        .map(|token| as_u32(token).ok_or(DropReason::Decode))
        .collect::<Result<Vec<_>, _>>()?;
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

/// The device tier is `GPU`, or no medium at all.
fn on_device(fields: &Fields) -> Result<(), DropReason> {
    match fields.get("medium").map(Value::as_str) {
        None | Some(Some("GPU")) => Ok(()),
        Some(Some(_)) => Err(DropReason::Tier),
        Some(None) => Err(DropReason::Decode),
    }
}

/// ATOM leaves both fields out for the full-attention group 0.
fn full_attention(fields: &Fields) -> Result<(), DropReason> {
    let group = match fields.get("group_idx") {
        None => 0,
        Some(group) => as_u32(group).ok_or(DropReason::Decode)?,
    };
    let kind = match fields.get("kv_cache_spec_kind") {
        None => None,
        Some(kind) => Some(kind.as_str().ok_or(DropReason::Decode)?),
    };
    match (group, kind) {
        (0, None | Some("full_attention")) => Ok(()),
        _ => Err(DropReason::Group),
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
