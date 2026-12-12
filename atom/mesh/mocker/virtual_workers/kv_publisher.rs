// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! The KV events of one unit of a virtual worker, published as an ATOM engine publishes
//! its own (`atom/distributed/kv_events.py`), so that the router follows the unit by the
//! path it follows a real rank by: the source the worker reports at `/kv_event_sources`,
//! a ZMQ SUB socket, the msgpack batches `kv_events/wire.rs` decodes, and the replay of
//! the batches it missed.
//!
//! A message is `[topic, seq, payload]`: the seq 8 big-endian bytes, the payload the
//! array `[ts, events, data_parallel_rank]`. Seq 0 is the startup `AllBlocksCleared`. A
//! batch is published `delay` after the change it reports, whose time is its `ts`. With a
//! `drop_rate`, a batch is lost the way an engine loses one its send queue has no room
//! for: it takes its seq, is not sent and cannot be replayed.

use std::{
    collections::VecDeque,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use bytes::Bytes;
use rmpv::Value;
use tokio::{sync::mpsc, task::JoinHandle, time::Instant};
use zeromq::{PubSocket, RouterSocket, Socket, SocketRecv, SocketSend, ZmqMessage, ZmqResult};

/// Batches kept for replay, as many as an ATOM engine keeps by default.
const REPLAY_BATCHES: usize = 10_000;
/// The bytes the batches kept for replay may hold together. An engine has no such bound;
/// a unit whose steps carry thousands of tokens would keep some 30 KB a batch, 300 MB in
/// all, and a fleet of units as many times that.
const REPLAY_BYTES: usize = 16 << 20;
/// The seq of the message that ends a replay.
const REPLAY_DONE: [u8; 8] = [0xff; 8];

/// How a unit's batches reach the router.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct KvEventConfig {
    /// How long after a change its batch is published.
    pub delay: Duration,
    /// The share of batches lost, 0 to 1.
    pub drop_rate: f64,
    /// Decides, with the unit's rank, which batches are lost.
    pub seed: u64,
}

fn event(kind: &str, fields: Vec<(&str, Value)>) -> Value {
    let fields = std::iter::once(("type", Value::from(kind))).chain(fields);
    let named = |(name, value): (&str, Value)| (Value::from(name), value);
    Value::Map(fields.map(named).collect())
}

fn integers<T: Copy + Into<u64>>(values: &[T]) -> Value {
    Value::Array(
        values
            .iter()
            .map(|&value| Value::from(value.into()))
            .collect(),
    )
}

/// `BlockStored`: the device holds `hashes` after `parent`, blocks of `block_size` tokens
/// each, `tokens` in all, from the token `offset` of their prompt on.
pub fn stored(
    parent: Option<u64>,
    hashes: &[u64],
    tokens: &[u32],
    block_size: u32,
    offset: usize,
) -> Value {
    let fields = vec![
        ("block_hashes", integers(hashes)),
        ("parent_block_hash", parent.map_or(Value::Nil, Value::from)),
        ("token_ids", integers(tokens)),
        ("block_size", Value::from(block_size)),
        ("lora_id", Value::Nil),
        ("medium", Value::from("GPU")),
        ("lora_name", Value::Nil),
        ("token_offset", Value::from(offset as u64)),
    ];
    event("BlockStored", fields)
}

/// `BlockRemoved`: the device evicted `hashes`.
pub fn removed(hashes: &[u64]) -> Value {
    let fields = vec![
        ("block_hashes", integers(hashes)),
        ("medium", Value::from("GPU")),
    ];
    event("BlockRemoved", fields)
}

/// `AllBlocksCleared`, the first batch of every stream.
pub fn cleared() -> Value {
    event("AllBlocksCleared", Vec::new())
}

/// The payload of a batch: `events` of DP rank `rank`, made at `ts`.
fn payload(ts: f64, events: Vec<Value>, rank: u32) -> Bytes {
    let batch = Value::Array(vec![
        Value::F64(ts),
        Value::Array(events),
        Value::from(rank),
    ]);
    let mut payload = Vec::new();
    rmpv::encode::write_value(&mut payload, &batch).expect("a Vec takes every write");
    payload.into()
}

/// The publisher of one unit: a PUB socket for its batches and a ROUTER socket that
/// replays them, on ports of the system's choice.
pub struct KvPublisher {
    rank: u32,
    batches: mpsc::UnboundedSender<(Instant, Bytes)>,
    /// The batches queued so far.
    queued: std::sync::atomic::AtomicU64,
    delay: Duration,
    endpoint: String,
    replay_endpoint: String,
    task: JoinHandle<()>,
}

impl KvPublisher {
    /// Binds the sockets of DP rank `rank` on `host` and publishes the startup clear.
    pub async fn bind(host: &str, rank: u32, config: KvEventConfig) -> ZmqResult<Self> {
        let at = format!("tcp://{host}:0");
        let mut events = PubSocket::new();
        let endpoint = events.bind(&at).await?.to_string();
        let mut replay = RouterSocket::new();
        let replay_endpoint = replay.bind(&at).await?.to_string();
        let (batches, queue) = mpsc::unbounded_channel();
        let lost = Lost::new(config.drop_rate, config.seed, rank);
        let publisher = Self {
            rank,
            batches,
            queued: Default::default(),
            delay: config.delay,
            endpoint,
            replay_endpoint,
            task: tokio::spawn(run(events, replay, queue, lost)),
        };
        publisher.publish(vec![cleared()]);
        Ok(publisher)
    }

    /// The batches queued for publishing so far, the startup clear among them.
    #[cfg(test)]
    pub(crate) fn published(&self) -> u64 {
        self.queued.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Where the unit publishes its batches.
    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    /// Where the unit replays the batches a subscriber missed.
    pub fn replay_endpoint(&self) -> &str {
        &self.replay_endpoint
    }

    /// Queues `events`, changes made now, as the unit's next batch.
    pub fn publish(&self, events: Vec<Value>) {
        if events.is_empty() {
            return;
        }
        let now = SystemTime::now().duration_since(UNIX_EPOCH);
        let ts = now.map_or(0.0, |now| now.as_secs_f64());
        let batch = (Instant::now() + self.delay, payload(ts, events, self.rank));
        self.queued
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // The task ends with the publisher only.
        let _ = self.batches.send(batch);
    }
}

impl Drop for KvPublisher {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// Which batches are lost: a function of the seed and the rank alone (xorshift64).
struct Lost {
    rate: f64,
    state: u64,
}

impl Lost {
    fn new(rate: f64, seed: u64, rank: u32) -> Self {
        let state = (seed ^ u64::from(rank).wrapping_mul(0x9e37_79b9_7f4a_7c15)).max(1);
        Self { rate, state }
    }

    fn next(&mut self) -> bool {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        ((self.state >> 11) as f64) < self.rate * (1u64 << 53) as f64
    }
}

fn seq_frame(seq: u64) -> Bytes {
    Bytes::copy_from_slice(&seq.to_be_bytes())
}

fn message(frames: Vec<Bytes>) -> ZmqMessage {
    ZmqMessage::try_from(frames).expect("a message has frames")
}

/// The batches a unit keeps for replay: the last ones, no more than `REPLAY_BATCHES` and
/// no more than fit a bound of bytes, but always the last one.
#[derive(Default)]
struct Kept {
    batches: VecDeque<(u64, Bytes)>,
    bytes: usize,
}

impl Kept {
    /// Keeps the batch `seq`, and forgets the oldest ones past the bounds: `most_bytes`
    /// is the bytes the kept batches may hold together.
    fn push(&mut self, seq: u64, payload: Bytes, most_bytes: usize) {
        self.bytes += payload.len();
        self.batches.push_back((seq, payload));
        while self.batches.len() > REPLAY_BATCHES
            || (self.bytes > most_bytes && self.batches.len() > 1)
        {
            let oldest = self.batches.pop_front();
            self.bytes -= oldest.map_or(0, |(_, payload)| payload.len());
        }
    }
}

/// Publishes each queued batch when it is due, in the order queued, and answers replay
/// requests meanwhile.
async fn run(
    mut events: PubSocket,
    mut replay: RouterSocket,
    mut queue: mpsc::UnboundedReceiver<(Instant, Bytes)>,
    mut lost: Lost,
) {
    let mut kept = Kept::default();
    let mut next: Option<(Instant, Bytes)> = None;
    let mut seq = 0;
    loop {
        let due = next.as_ref().map_or_else(Instant::now, |(due, _)| *due);
        tokio::select! {
            batch = queue.recv(), if next.is_none() => match batch {
                Some(batch) => next = Some(batch),
                None => return,
            },
            () = tokio::time::sleep_until(due), if next.is_some() => {
                let Some((_, payload)) = next.take() else { continue };
                let this = seq;
                seq += 1;
                // Every stream starts with its clear.
                if this > 0 && lost.next() {
                    continue;
                }
                let frames = vec![Bytes::new(), seq_frame(this), payload.clone()];
                let _ = events.send(message(frames)).await;
                kept.push(this, payload, REPLAY_BYTES);
            }
            request = replay.recv() => {
                if let Ok(request) = request {
                    answer(&mut replay, request, &kept.batches).await;
                }
            }
        }
    }
}

/// Replays the batches kept from the seq a request `[peer, .., seq]` names on, then ends
/// the replay.
async fn answer(replay: &mut RouterSocket, request: ZmqMessage, kept: &VecDeque<(u64, Bytes)>) {
    let frames = request.into_vec();
    let from = frames.last().and_then(|seq| seq.as_ref().try_into().ok());
    let (Some(peer), Some(from)) = (frames.first(), from.map(u64::from_be_bytes)) else {
        return;
    };
    for (seq, payload) in kept.iter().filter(|(seq, _)| *seq >= from) {
        let frames = vec![
            peer.clone(),
            Bytes::new(),
            Bytes::new(),
            seq_frame(*seq),
            payload.clone(),
        ];
        if replay.send(message(frames)).await.is_err() {
            return;
        }
    }
    let done = vec![
        peer.clone(),
        Bytes::new(),
        Bytes::new(),
        Bytes::from_static(&REPLAY_DONE),
        Bytes::new(),
    ];
    let _ = replay.send(message(done)).await;
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::Arc;

    use mesh::kv_events::{
        model::{EngineHash, KvEvent, StoredBlock},
        rank_state::Trust,
        wire, KvEventMonitor, KvEventSource, SourceStatus,
    };
    use zeromq::{DealerSocket, SubSocket};

    use super::*;

    const WORKER: &str = "http://127.0.0.1:8000";

    fn source(publisher: &KvPublisher, block_size: u32) -> KvEventSource {
        KvEventSource {
            endpoint: publisher.endpoint().into(),
            block_size,
            replay_endpoint: Some(publisher.replay_endpoint().into()),
            ..Default::default()
        }
    }

    /// The status of each source once `done` holds for them. Batches without events are
    /// published meanwhile: a subscription misses what is published before it arrives,
    /// and the next batch it gets has the router replay what it missed.
    pub(crate) async fn followed(
        monitor: &KvEventMonitor,
        publishers: &[&KvPublisher],
        done: impl Fn(&[SourceStatus]) -> bool,
    ) -> Vec<SourceStatus> {
        for _ in 0..500 {
            let sources = monitor.sources();
            if done(&sources) {
                return sources;
            }
            for publisher in publishers {
                publisher.publish(vec![removed(&[])]);
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("timed out at {:?}", monitor.sources());
    }

    /// A unit keeps for replay the last batches that fit its bound of bytes, the last
    /// one whatever its size, and of small batches no more than its bound of batches.
    #[test]
    fn the_batches_kept_for_replay_are_bounded_by_their_bytes_too() {
        let batch = |bytes: usize| Bytes::from(vec![0u8; bytes]);
        let seqs = |kept: &Kept| -> Vec<u64> { kept.batches.iter().map(|(seq, _)| *seq).collect() };
        let mut kept = Kept::default();
        for seq in 0..10 {
            kept.push(seq, batch(1024), 4096);
        }
        assert_eq!((seqs(&kept), kept.bytes), (vec![6, 7, 8, 9], 4096));
        // A batch above the bound is kept alone, until the next one comes.
        kept.push(10, batch(8192), 4096);
        assert_eq!((seqs(&kept), kept.bytes), (vec![10], 8192));
        kept.push(11, batch(16), 4096);
        assert_eq!((seqs(&kept), kept.bytes), (vec![11], 16));
        let mut small = Kept::default();
        for seq in 0..REPLAY_BATCHES as u64 + 5 {
            small.push(seq, batch(1), REPLAY_BYTES);
        }
        assert_eq!(small.batches.len(), REPLAY_BATCHES);
        assert_eq!((small.batches[0].0, small.bytes), (5, REPLAY_BATCHES));
    }

    /// A batch decodes, with the router's decoder, to the events it was made of.
    #[test]
    fn the_router_decodes_a_batch_to_its_events() {
        let tokens: Vec<u32> = (1..=8).collect();
        let events = vec![
            cleared(),
            stored(None, &[11, u64::MAX], &tokens, 4, 0),
            stored(Some(u64::MAX), &[13], &[9, 10, 11, 12], 4, 8),
            removed(&[13, 11]),
        ];
        let batch = wire::decode(&payload(1.5, events, 3), 4).unwrap();
        assert_eq!(
            (batch.ts, batch.dp_rank, batch.dropped),
            (1.5, Some(3), vec![])
        );
        let block = |hash, tokens: &[u32]| StoredBlock {
            hash: EngineHash(hash),
            tokens: Arc::from(tokens),
        };
        let decoded = [
            KvEvent::Cleared,
            KvEvent::Stored {
                parent: None,
                blocks: vec![block(11, &tokens[..4]), block(u64::MAX, &tokens[4..])],
            },
            KvEvent::Stored {
                parent: Some(EngineHash(u64::MAX)),
                blocks: vec![block(13, &[9, 10, 11, 12])],
            },
            KvEvent::Removed {
                hashes: vec![EngineHash(13), EngineHash(11)],
            },
        ];
        assert_eq!(batch.events, decoded);
    }

    /// The router's monitor follows a unit at the source the worker reports: it indexes
    /// what the unit stores and removes, keeps its trust in the stream though it joined
    /// after the first batches, and sees each batch the delay after its change.
    #[tokio::test]
    async fn the_router_follows_a_unit_and_sees_its_batches_late() {
        let config = KvEventConfig {
            delay: Duration::from_millis(150),
            ..Default::default()
        };
        let publisher = KvPublisher::bind("127.0.0.1", 0, config).await.unwrap();
        let tokens: Vec<u32> = (1..=8).collect();
        publisher.publish(vec![stored(None, &[11, 12], &tokens, 4, 0)]);
        let monitor = KvEventMonitor::start().unwrap();
        monitor.attach(WORKER, "model", "regular", 0, source(&publisher, 4));
        let indexed =
            |blocks| move |sources: &[SourceStatus]| sources[0].indexed_blocks == Some(blocks);
        let status = followed(&monitor, &[&publisher], indexed(2))
            .await
            .remove(0);
        assert_eq!(
            (status.trust, status.stored_blocks, status.clears),
            (Trust::Exact, 2, 1)
        );
        assert_eq!(
            (status.resets, status.failed_replays, status.dropped_batches),
            (0, 0, 0)
        );
        assert!(
            status.dropped_events.is_empty(),
            "{:?}",
            status.dropped_events
        );
        assert!(status.lag_secs.unwrap() >= 0.15, "{:?}", status.lag_secs);

        publisher.publish(vec![removed(&[12])]);
        let status = followed(&monitor, &[&publisher], indexed(1))
            .await
            .remove(0);
        assert_eq!((status.trust, status.removed_blocks), (Trust::Exact, 1));
    }

    /// A lost batch takes its seq, is not sent and is not replayed, so the router, which
    /// cannot have it, starts the unit over and no longer takes its stream as exact.
    #[tokio::test]
    async fn a_lost_batch_takes_its_seq_and_cannot_be_replayed() {
        let config = KvEventConfig {
            drop_rate: 0.5,
            seed: 7,
            ..Default::default()
        };
        let publisher = KvPublisher::bind("127.0.0.1", 2, config).await.unwrap();
        let mut lost = Lost::new(config.drop_rate, config.seed, 2);
        let kept: Vec<u64> = std::iter::once(0)
            .chain((1..=40).filter(|_| !lost.next()))
            .collect();
        assert!((10..35).contains(&kept.len()), "{kept:?}");
        let tokens: Vec<u32> = (1..=4).collect();
        for hash in 1..=40 {
            publisher.publish(vec![stored(None, &[hash], &tokens, 4, 0)]);
        }

        // The live batches come in order, without the lost ones, whose seqs are skipped:
        // those that follow the 40 have seqs past 40.
        let mut live = SubSocket::new();
        live.connect(publisher.endpoint()).await.unwrap();
        live.subscribe("").await.unwrap();
        let seq_of = |frame: &Bytes| u64::from_be_bytes(frame.as_ref().try_into().unwrap());
        let mut seen: Vec<u64> = Vec::new();
        for _ in 0..500 {
            if seen.last().is_some_and(|seq| *seq > 40) {
                break;
            }
            publisher.publish(vec![removed(&[])]);
            let next = tokio::time::timeout(Duration::from_millis(50), live.recv()).await;
            if let Ok(Ok(next)) = next {
                seen.push(seq_of(&next.into_vec()[1]));
            }
        }
        assert!(seen.last().is_some_and(|seq| *seq > 40), "{seen:?}");
        assert!(seen.windows(2).all(|pair| pair[0] < pair[1]), "{seen:?}");
        let sent = |seq: &u64| *seq > 40 || kept.contains(seq);
        assert!(seen.iter().all(sent), "{seen:?}");

        // A replay from the first batch gives the batches kept, and no lost one.
        let mut dealer = DealerSocket::new();
        dealer.connect(publisher.replay_endpoint()).await.unwrap();
        let from = vec![Bytes::new(), seq_frame(0)];
        dealer.send(message(from)).await.unwrap();
        let mut replayed = Vec::new();
        loop {
            let reply = tokio::time::timeout(Duration::from_secs(5), dealer.recv()).await;
            let reply = reply.unwrap_or_else(|_| panic!("the replay ends after {replayed:?}"));
            let frames = reply.unwrap().into_vec();
            if frames[2].as_ref() == REPLAY_DONE {
                break;
            }
            let batch = wire::decode(&frames[3], 4).unwrap();
            if let [KvEvent::Stored { blocks, .. }] = &batch.events[..] {
                assert_eq!(
                    (batch.dp_rank, blocks[0].hash.0),
                    (Some(2), seq_of(&frames[2]))
                );
            }
            replayed.push(seq_of(&frames[2]));
        }
        replayed.retain(|seq| *seq <= 40);
        assert_eq!(replayed, kept);

        let monitor = KvEventMonitor::start().unwrap();
        monitor.attach(WORKER, "model", "regular", 2, source(&publisher, 4));
        let gave_up = |sources: &[SourceStatus]| sources[0].failed_replays > 0;
        let status = followed(&monitor, &[&publisher], gave_up).await.remove(0);
        assert!(
            status.resets > 0 && status.trust == Trust::Partial,
            "{status:?}"
        );
    }
}
