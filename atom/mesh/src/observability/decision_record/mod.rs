// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! The decision record (`docs/decision_record.md`): for each captured request, a
//! `decision` row per pool leg before the leg is dispatched and an `end` row when the
//! request ends, as NDJSON files an offline analyzer and the replayer read.
//!
//! The request path only builds a row and offers it to a bounded queue: a row that
//! finds the queue full is dropped and counted, so no request waits for the record.
//! One thread (`writer`) owns the files. The capture stops for good at the first of its
//! limits and names it in its last row, so a file has no gap but the drops it counts.

use std::{
    io,
    panic::{catch_unwind, AssertUnwindSafe},
    path::Path,
    sync::{
        atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering},
        Arc,
    },
    thread::JoinHandle,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use crossbeam_channel::{bounded, Receiver, SendTimeoutError, Sender, TrySendError};
use parking_lot::Mutex;
use serde::Serialize;
use serde_json::{json, Map, Value};
use tracing::{error, info};
use xxhash_rust::xxh3::xxh3_64;

use self::writer::{Limits, Writer};
use crate::{
    config::{PolicyConfig, RouterConfig, RoutingMode, DEFAULT_DECISION_RECORD_MAX_CANDIDATES},
    kv_events::KvEventMonitor,
    observability::metrics::{metrics_labels, schema::names},
    policies::CandidateDetail,
    version,
};

mod candidates;
mod capture;
#[cfg(test)]
mod tests;
mod writer;

pub(crate) use candidates::Candidate;
pub(crate) use capture::{attempt, carry, current, dispatched, scope, selection, Capture};

/// Rows the request path may queue ahead of the writer; more are dropped.
const QUEUED_ROWS: usize = 8192;
/// Bytes those rows may hold while they wait, in candidates, names and block
/// hashes: 64 MiB.
const QUEUED_BYTES: usize = 64 << 20;
/// Bytes of one file: a file that holds them is closed and the next one begun.
const SEGMENT_BYTES: u64 = 256 << 20;
/// Block hashes the writer may remember of the sessions' last chains: 128 MiB.
const REMEMBERED_HASHES: usize = 1 << 24;
/// How long a shutdown waits for the record's threads: for the prompts they are
/// still to tokenize, then for a writer that takes no rows or does not end, as on a
/// file system that does not answer.
const STOP_WAIT: Duration = Duration::from_secs(5);
/// Requests that may wait for the threads that tokenize for the record alone; more
/// are recorded without their chain.
const ASIDE_QUEUED: usize = 256;
/// Those threads: one for every eight CPUs, and at most as many.
const ASIDE_THREADS: usize = 8;

/// A session key as the record writes it: `h:` and the 16 hex digits of its salted hash.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct SessionHash(pub u64);

impl Serialize for SessionHash {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(&format_args!("h:{:016x}", self.0))
    }
}

/// How block hashes were computed: comparable only under one scheme and block size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub(crate) struct HashScheme {
    pub scheme: &'static str,
    /// Tokens per block.
    pub block: u32,
}

/// The scheme of the hashes the router matches KV events with, by the engines' blocks.
pub(crate) const ENGINE_SCHEME: &str = "engine";
/// The hashes of a router that follows no KV events, or of tokens it does not match
/// them with: the same chain over blocks of a fixed size, for analysis only.
pub(crate) const ROUTER_HASH: HashScheme = HashScheme {
    scheme: "router",
    block: 16,
};

/// The hash of each full block of a prompt, chained to the block before it. The rows
/// of a request share one, and the first of them the writer writes carries it.
#[derive(Debug, Clone)]
pub(crate) struct PromptBlocks {
    pub hash: HashScheme,
    pub chain: Arc<[u64]>,
    /// The file the writer wrote the chain in, counted from 1; the writer's alone.
    written_in: Arc<AtomicU32>,
}

impl PromptBlocks {
    pub(crate) fn new(hash: HashScheme, chain: Vec<u64>) -> Self {
        Self {
            hash,
            chain: chain.into(),
            written_in: Arc::default(),
        }
    }
}

/// A `decision` row. A key whose value is not known is left out.
#[derive(Debug, Serialize)]
pub(crate) struct Decision {
    #[serde(skip)]
    pub ts_ms: u64,
    pub request_id: String,
    pub attempt: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session: Option<SessionHash>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent_session: Option<SessionHash>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    pub pool: &'static str,
    pub policy: &'static str,
    pub branch: &'static str,
    /// The prompt's tokens, if the policies had them or the record hashed them.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<u64>,
    /// Else the policies' estimate of them from the routing text.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_est: Option<u64>,
    /// Written by the writer, as the `hash` and the incremental `blocks` of the
    /// request's first row in a file.
    #[serde(skip)]
    pub blocks: Option<PromptBlocks>,
    pub candidates: Vec<Candidate>,
    /// The candidates the policy weighed, if the row lists fewer.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub candidates_total: Option<usize>,
    /// What the policy weighed of every candidate of a list that was cut, and where
    /// in the list a candidate stands that gives way: until the leg is dispatched,
    /// which may be to a unit the cut left out.
    #[serde(skip)]
    pub weighed: Vec<CandidateDetail>,
    #[serde(skip)]
    pub spare: Option<usize>,
    /// The share of the prompt the policy expects the chosen unit to reuse, until
    /// the row is sized.
    #[serde(skip)]
    pub hit_ratio: Option<f64>,
    pub chosen: String,
    pub dispatched: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub est_cached_tokens: Option<u64>,
    /// In a pool with a shadow policy, what that policy would have selected.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shadow: Option<Shadow>,
}

/// The `shadow` object of a `decision` row: the pick of the pool's shadow policy
/// (`docs/shadow_policy.md`) beside the row's own, which is the live policy's.
#[derive(Debug, Serialize)]
pub(crate) struct Shadow {
    pub policy: &'static str,
    /// The unit it would have selected; left out when it selected none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chosen: Option<String>,
    /// The shadow policy's own branch for the request.
    pub branch: &'static str,
    /// Each policy's own cost of its own pick, in that policy's unit; left out for a
    /// policy that weighed no candidate.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cost_live: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cost_shadow: Option<f64>,
}

/// An `end` row.
#[derive(Debug, Serialize)]
pub(crate) struct End {
    #[serde(skip)]
    pub ts_ms: u64,
    pub request_id: String,
    pub attempt: u32,
    /// The status the client got, 0 when it went away.
    pub status: u16,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub engine_cached_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub engine_prompt_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub t_dispatch_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub t_first_byte_ms: Option<f64>,
}

#[derive(Debug)]
pub(crate) enum Row {
    Decision(Box<Decision>),
    End(End),
}

impl Row {
    /// About the bytes the row holds while it is queued: itself, its candidates,
    /// its names and its block hashes.
    fn bytes(&self) -> usize {
        match self {
            Row::Decision(row) => {
                let names = |candidate: &Candidate| candidate.unit.len();
                let candidates = row.candidates.len() * size_of::<Candidate>()
                    + row.candidates.iter().map(names).sum::<usize>();
                let chain = row.blocks.as_ref().map_or(0, |b| size_of_val(&*b.chain));
                let model = row.model.as_ref().map_or(0, String::len);
                let names = row.request_id.len() + model + row.chosen.len() + row.dispatched.len();
                size_of::<Decision>() + names + candidates + chain
            }
            Row::End(row) => size_of::<End>() + row.request_id.len(),
        }
    }
}

/// Work for the record that no request waits for.
type AsideJob = Box<dyn FnOnce() + Send>;

/// The threads that tokenize for the record alone (`--decision-record-tokenize`),
/// apart from the preparation pool, whose threads requests wait for.
struct Aside {
    jobs: Sender<AsideJob>,
    /// Jobs queued or running.
    unfinished: Arc<AtomicUsize>,
}

impl Aside {
    /// `threads` threads that run up to `queued` waiting jobs, until the recorder
    /// is dropped.
    fn start(threads: usize, queued: usize) -> io::Result<Self> {
        let (jobs, queue) = bounded::<AsideJob>(queued);
        let unfinished = Arc::new(AtomicUsize::new(0));
        for _ in 0..threads {
            let (queue, unfinished) = (queue.clone(), unfinished.clone());
            let run = move || {
                for job in queue {
                    // A job that panics has settled its request as it unwound.
                    let _ = catch_unwind(AssertUnwindSafe(job));
                    unfinished.fetch_sub(1, Ordering::Release);
                }
            };
            let thread = std::thread::Builder::new().name("decision-record-tokens".to_string());
            thread.spawn(run)?;
        }
        Ok(Self { jobs, unfinished })
    }
}

enum Message {
    Row(Row),
    /// The router shuts down.
    Stop,
}

/// What the first row of every file says of the router and its capture.
#[derive(Debug, Clone, Serialize)]
struct Meta {
    router: Value,
    capture: Value,
    policies: Map<String, Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    hash: Option<HashScheme>,
}

impl Meta {
    fn of(config: &RouterConfig) -> Self {
        let pool = |pool: &str, policy: &PolicyConfig| {
            // The policy's configuration but its tag, which is its name, and what is
            // unset; read from its text, where an f32 is as short as it reads back.
            let text = serde_json::to_string(policy).unwrap_or_default();
            let mut params: Map<String, Value> = serde_json::from_str(&text).unwrap_or_default();
            params.shift_remove("type");
            params.retain(|_, value| !value.is_null());
            // The policies that read the KV event index, and the one that weighs a store.
            let cache_aware = matches!(policy, PolicyConfig::CacheAware { .. });
            if cache_aware || matches!(policy, PolicyConfig::Agentic { .. }) {
                params.insert("kv_events".to_string(), config.kv_events.into());
            }
            if cache_aware && config.kv_events {
                let weight = config.kv_storage_weight;
                params.insert("kv_storage_weight".to_string(), weight.into());
            }
            let policy = json!({ "name": policy.name(), "params": params });
            (pool.to_string(), policy)
        };
        let (mode, main) = (&config.mode, &config.policy);
        let policies = match mode {
            RoutingMode::Regular { .. } => vec![pool(metrics_labels::WORKER_REGULAR, main)],
            RoutingMode::PrefillDecode { .. } => vec![
                pool(
                    metrics_labels::WORKER_PREFILL,
                    mode.get_prefill_policy(main),
                ),
                pool(metrics_labels::WORKER_DECODE, mode.get_decode_policy(main)),
            ],
        };
        let mut router = json!({ "version": version::VERSION });
        if version::GIT_COMMIT != "unknown" {
            router["commit"] = version::GIT_COMMIT.into();
        }
        let record = &config.decision_record;
        Self {
            router,
            capture: json!({
                "sample": record.sample_rate,
                "max_seconds": record.max_seconds,
                "max_bytes": record.max_bytes,
                "tokenize": record.tokenize,
                "max_candidates": record.max_candidates,
            }),
            policies: policies.into_iter().collect(),
            // With KV events the block size is the engines', which may differ by pool.
            hash: (!config.kv_events).then_some(ROUTER_HASH),
        }
    }
}

/// What the request path and the writer share.
#[derive(Default)]
struct Shared {
    /// Set by the writer once it stops: nothing is captured after it.
    stopped: AtomicBool,
    /// Decision and end rows written, over all files.
    written: AtomicU64,
    /// Rows that found the queue full.
    dropped: AtomicU64,
    /// Bytes the rows in the queue hold.
    queued_bytes: AtomicUsize,
}

/// The capture of a router, from its start to the first of its limits or to the
/// router's shutdown.
pub struct DecisionRecorder {
    rows: Sender<Message>,
    shared: Arc<Shared>,
    /// Bytes the queued rows may hold.
    queued_bytes: usize,
    /// The fraction of sessions captured.
    sample_rate: f64,
    /// The most candidates a decision row lists; 0 for however many.
    max_candidates: usize,
    /// The index of the workers' KV events, whose block size the chains of a router
    /// that follows them are hashed by.
    kv_events: Option<Arc<KvEventMonitor>>,
    /// Keys the hashes session keys are written as. Random per process and written
    /// nowhere, so that a record does not tell the keys.
    salt: [u8; 32],
    /// Set with `--decision-record-tokenize`.
    aside: Option<Aside>,
    writer: Mutex<Option<JoinHandle<()>>>,
}

impl DecisionRecorder {
    /// Begins the capture `config` asks for, if it names a directory: creates the
    /// directory, opens the first file and starts the writer.
    pub(crate) fn start(
        config: &RouterConfig,
        kv_events: Option<&Arc<KvEventMonitor>>,
    ) -> io::Result<Option<Arc<Self>>> {
        let record = &config.decision_record;
        let Some(dir) = record.dir.as_deref() else {
            return Ok(None);
        };
        let limits = Limits {
            max_bytes: record.max_bytes,
            max_duration: Duration::from_secs(record.max_seconds),
            segment_bytes: SEGMENT_BYTES,
            remembered_hashes: REMEMBERED_HASHES,
        };
        let queued = (QUEUED_ROWS, QUEUED_BYTES);
        let mut recorder = Self::started(Path::new(dir), Meta::of(config), limits, queued)?;
        recorder.sample_rate = record.sample_rate;
        recorder.max_candidates = record.max_candidates;
        recorder.kv_events = kv_events.cloned();
        if record.tokenize {
            let cpus = std::thread::available_parallelism().map_or(1, |cpus| cpus.get());
            let threads = (cpus / 8).clamp(1, ASIDE_THREADS);
            recorder.aside = Some(Aside::start(threads, ASIDE_QUEUED)?);
        }
        info!(dir, ?record, "Capturing decision records");
        Ok(Some(Arc::new(recorder)))
    }

    /// A recorder whose writer runs on a thread of its own.
    fn started(dir: &Path, meta: Meta, limits: Limits, queued: (usize, usize)) -> io::Result<Self> {
        let (mut recorder, writer, queue) = Self::parts(dir, meta, limits, queued)?;
        let thread = std::thread::Builder::new()
            .name("decision-record".to_string())
            .spawn(move || writer.run(queue))?;
        recorder.writer = Mutex::new(Some(thread));
        Ok(recorder)
    }

    /// A recorder and the writer of its rows, which is not running yet. `queued` are
    /// the rows the queue may hold, and the bytes they may hold.
    fn parts(
        dir: &Path,
        meta: Meta,
        limits: Limits,
        queued: (usize, usize),
    ) -> io::Result<(Self, Writer, Receiver<Message>)> {
        let shared = Arc::new(Shared::default());
        let (rows, queue) = bounded(queued.0);
        let writer = Writer::open(dir, meta, limits, shared.clone())?;
        let recorder = Self {
            rows,
            shared,
            queued_bytes: queued.1,
            sample_rate: 1.0,
            max_candidates: DEFAULT_DECISION_RECORD_MAX_CANDIDATES,
            kv_events: None,
            salt: rand::random(),
            aside: None,
            writer: Mutex::new(None),
        };
        Ok((recorder, writer, queue))
    }

    /// Whether rows are still captured: false once a limit was reached or the router
    /// shuts down.
    pub(crate) fn is_capturing(&self) -> bool {
        !self.shared.stopped.load(Ordering::Relaxed)
    }

    /// Whether the session `key` is captured: a session whole or not at all, by a
    /// hash of its key that every router at this rate samples alike. A request
    /// without a session is sampled on its own, by its ID.
    fn samples(&self, key: &str) -> bool {
        let hash = xxh3_64(key.as_bytes()) as f64;
        self.sample_rate >= 1.0 || hash < self.sample_rate * 2f64.powi(64)
    }

    /// The session `key` as the record writes it.
    fn session_hash(&self, key: &str) -> SessionHash {
        let hash = blake3::keyed_hash(&self.salt, key.as_bytes());
        let leading = hash.as_bytes().first_chunk().expect("a hash of 32 bytes");
        SessionHash(u64::from_le_bytes(*leading))
    }

    /// Queues `row` for the writer, or drops and counts it while the queue is full.
    pub(crate) fn offer(&self, row: Row) {
        let shared = &self.shared;
        if !self.is_capturing() {
            return;
        }
        let bytes = row.bytes();
        let queued = shared.queued_bytes.fetch_add(bytes, Ordering::Relaxed);
        let sent = queued + bytes <= self.queued_bytes
            && match self.rows.try_send(Message::Row(row)) {
                Ok(()) => true,
                Err(TrySendError::Full(_)) => false,
                // The writer stopped meanwhile.
                Err(TrySendError::Disconnected(_)) => {
                    shared.queued_bytes.fetch_sub(bytes, Ordering::Relaxed);
                    return;
                }
            };
        if !sent {
            shared.queued_bytes.fetch_sub(bytes, Ordering::Relaxed);
            shared.dropped.fetch_add(1, Ordering::Relaxed);
            metrics::counter!(names::DECISION_RECORD_ROWS_TOTAL, "result" => "dropped")
                .increment(1);
        }
    }

    /// Runs `job` on the threads that work for the record alone, or drops it where
    /// there are none or too many jobs wait for them. Never waits.
    pub(crate) fn aside(&self, job: AsideJob) {
        let Some(aside) = &self.aside else {
            return;
        };
        aside.unfinished.fetch_add(1, Ordering::Release);
        if aside.jobs.try_send(job).is_err() {
            aside.unfinished.fetch_sub(1, Ordering::Release);
        }
    }

    /// Ends the capture: the writer writes the queued rows and its last row, and
    /// closes the file. The files are complete when this returns, unless a thread
    /// of the record did not end within `STOP_WAIT`: the router does not wait
    /// longer for a file system that does not answer, and says so.
    pub(crate) fn shutdown(&self) {
        // The rows of the requests whose prompts are being tokenized for the record.
        let unfinished = |aside: &Aside| aside.unfinished.load(Ordering::Acquire) > 0;
        let tokenizing = || self.aside.as_ref().is_some_and(unfinished);
        let capturing = self.writer.lock().is_some();
        if capturing && !waited(STOP_WAIT, &|| !tokenizing()) {
            error!("The decision record does not have the tokens of its last requests: their rows are left out");
        }
        self.stop(STOP_WAIT);
    }

    /// Stops the writer, and waits up to `wait` for it to take the stop and as long
    /// again for it to end.
    fn stop(&self, wait: Duration) {
        let Some(writer) = self.writer.lock().take() else {
            return;
        };
        // Waits while the queue is full; fails at once if the writer stopped by itself.
        if let Err(SendTimeoutError::Timeout(_)) = self.rows.send_timeout(Message::Stop, wait) {
            error!("The decision record's writer does not take its rows: its file is cut off");
            return;
        }
        if !waited(wait, &|| writer.is_finished()) {
            error!("The decision record's writer does not end: its file is cut off");
            return;
        }
        if writer.join().is_err() {
            error!("The decision record's writer panicked");
        }
    }
}

impl Drop for DecisionRecorder {
    fn drop(&mut self) {
        // No request is captured any more, so none waits for its tokens.
        self.stop(STOP_WAIT);
    }
}

/// Whether `done` came true within `wait`.
fn waited(wait: Duration, done: &dyn Fn() -> bool) -> bool {
    let give_up = Instant::now() + wait;
    while !done() && Instant::now() < give_up {
        std::thread::sleep(Duration::from_millis(1));
    }
    done()
}

/// Unix milliseconds, the `ts_ms` of a row.
pub(crate) fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_millis() as u64)
}
