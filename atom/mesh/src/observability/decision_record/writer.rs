// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! The thread that writes the decision record: `decisions-<UTC start>-<seq>.ndjson`
//! files that each begin with a `meta` row and end with a `stats` row, the limits at
//! which the capture stops, and the incremental form of a session's block hashes.

use std::{
    collections::{BTreeMap, HashMap},
    fs::{File, OpenOptions},
    io::{self, BufWriter, Write},
    path::{Path, PathBuf},
    sync::{atomic::Ordering, Arc},
    time::{Duration, Instant},
};

use crossbeam_channel::{Receiver, RecvTimeoutError, TryRecvError};
use serde::Serialize;
use tracing::{error, info};

use super::{now_ms, HashScheme, Message, Meta, PromptBlocks, Row, SessionHash, Shared};
use crate::observability::metrics::schema::names;

/// The `v` of every row.
const VERSION: u8 = 1;
/// How long a written row may stay in the writer's buffer.
const FLUSH_EVERY: Duration = Duration::from_secs(1);
/// Bytes kept free for the `stats` row of the open file.
const STATS_ROW_BYTES: u64 = 160;
/// How long the writer sleeps once it has written the rows that were queued, before
/// it waits on the queue: a writer that waits is woken by each row offered, at the
/// cost of the request that offers it.
const PAUSE: Duration = Duration::from_millis(1);

/// Where the capture stops, and how large a file and the writer's memory grow.
#[derive(Debug, Clone, Copy)]
pub(super) struct Limits {
    /// Bytes of all files together.
    pub max_bytes: u64,
    /// From the first row the capture is offered.
    pub max_duration: Duration,
    pub segment_bytes: u64,
    /// Block hashes the sessions' last chains may hold.
    pub remembered_hashes: usize,
}

/// Why a file ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Stopped {
    MaxSeconds,
    MaxBytes,
    Shutdown,
    /// The file is full; the capture goes on in the next one.
    Rotated,
}

/// A row as its line: its version, kind and time, then its own keys. Only a decision
/// has block hashes, and of a request's decisions in a file only the first.
#[derive(Serialize)]
struct Line<'a, T: Serialize> {
    v: u8,
    row: &'static str,
    ts_ms: u64,
    #[serde(flatten)]
    body: &'a T,
    #[serde(skip_serializing_if = "Option::is_none")]
    hash: Option<HashScheme>,
    #[serde(skip_serializing_if = "Option::is_none")]
    blocks: Option<Blocks<'a>>,
}

/// A chain as the first `keep` hashes of the chain of request `after`, then `append`.
#[derive(Serialize)]
struct Blocks<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    after: Option<&'a str>,
    keep: usize,
    append: &'a [u64],
}

#[derive(Serialize)]
struct Stats {
    written: u64,
    dropped: u64,
    stopped: Stopped,
}

/// The last chain written of a session, which its next request is written against.
struct LastChain {
    request_id: String,
    chain: Arc<[u64]>,
    used: u64,
}

/// The last chain of each session with a row in the open file, the least recently
/// used forgotten first once they hold more than `max_hashes`. A session forgotten
/// has its next chain written whole.
struct ChainMemory {
    sessions: HashMap<SessionHash, LastChain>,
    /// Sessions by their last use.
    by_use: BTreeMap<u64, SessionHash>,
    uses: u64,
    hashes: usize,
    max_hashes: usize,
}

impl ChainMemory {
    fn new(max_hashes: usize) -> Self {
        Self {
            sessions: HashMap::new(),
            by_use: BTreeMap::new(),
            uses: 0,
            hashes: 0,
            max_hashes,
        }
    }

    /// How to write `chain`, which `request_id` writes once in a file: the request
    /// whose chain it continues, if any, and the hashes it keeps of that chain. A
    /// request without a session continues none.
    fn place(
        &mut self,
        session: Option<SessionHash>,
        request_id: &str,
        chain: &Arc<[u64]>,
    ) -> (Option<String>, usize) {
        let Some(session) = session else {
            return (None, 0);
        };
        self.uses += 1;
        let mut placed = (None, 0);
        if let Some(last) = self.sessions.remove(&session) {
            self.by_use.remove(&last.used);
            self.hashes -= last.chain.len();
            // A request ID used again names another prompt than before: written whole.
            if last.request_id != request_id {
                let same = |(a, b): &(&u64, &u64)| a == b;
                let keep = last.chain.iter().zip(chain.iter()).take_while(same).count();
                placed = ((keep > 0).then_some(last.request_id), keep);
            }
        }
        self.hashes += chain.len();
        self.by_use.insert(self.uses, session);
        let last = LastChain {
            request_id: request_id.to_string(),
            chain: chain.clone(),
            used: self.uses,
        };
        self.sessions.insert(session, last);
        while self.hashes > self.max_hashes && self.by_use.len() > 1 {
            let oldest = self
                .by_use
                .pop_first()
                .and_then(|(_, s)| self.sessions.remove(&s));
            self.hashes -= oldest.map_or(0, |forgotten| forgotten.chain.len());
        }
        placed
    }
}

/// Owns the files of one capture.
pub(super) struct Writer {
    dir: PathBuf,
    /// The capture's UTC start, in every file name.
    stamp: String,
    seq: u32,
    file: BufWriter<File>,
    flushed: Instant,
    file_bytes: u64,
    total_bytes: u64,
    /// Decision and end rows in the open file.
    file_rows: u64,
    /// Rows dropped before the open file began.
    dropped_before: u64,
    meta: Meta,
    /// Bytes of a `meta` row, whose only changing value is a time of as many digits.
    meta_bytes: u64,
    limits: Limits,
    chains: ChainMemory,
    /// The row being written.
    line: Vec<u8>,
    shared: Arc<Shared>,
}

impl Writer {
    /// Creates `dir` and the capture's first file in it, with its `meta` row.
    pub(super) fn open(
        dir: &Path,
        meta: Meta,
        limits: Limits,
        shared: Arc<Shared>,
    ) -> io::Result<Self> {
        let mut line = Vec::new();
        Self::encode(&mut line, "meta", now_ms(), &meta, None)?;
        let meta_bytes = line.len() as u64;
        if meta_bytes + STATS_ROW_BYTES > limits.max_bytes {
            let reason = "decision_record.max_bytes is below a file's meta and stats rows";
            return Err(io::Error::new(io::ErrorKind::InvalidInput, reason));
        }
        std::fs::create_dir_all(dir)?;
        // Another capture that began in the same millisecond has the name: take the next.
        let (stamp, file) = loop {
            let stamp = chrono::Utc::now().format("%Y%m%dT%H%M%S%3fZ").to_string();
            match Self::create(dir, &stamp, 0) {
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                    std::thread::sleep(Duration::from_millis(1));
                }
                file => break (stamp, file?),
            }
        };
        let mut writer = Self {
            file,
            dir: dir.to_path_buf(),
            stamp,
            seq: 0,
            flushed: Instant::now(),
            file_bytes: 0,
            total_bytes: 0,
            file_rows: 0,
            dropped_before: 0,
            meta,
            meta_bytes,
            limits,
            chains: ChainMemory::new(limits.remembered_hashes),
            line,
            shared,
        };
        writer.begin_file()?;
        Ok(writer)
    }

    /// A new file: one capture never writes over another's.
    fn create(dir: &Path, stamp: &str, seq: u32) -> io::Result<BufWriter<File>> {
        let path = dir.join(format!("decisions-{stamp}-{seq:04}.ndjson"));
        let file = OpenOptions::new().write(true).create_new(true).open(path)?;
        Ok(BufWriter::with_capacity(1 << 16, file))
    }

    /// Writes rows until a limit is reached or the router shuts down.
    pub(super) fn run(mut self, rows: Receiver<Message>) {
        // However the writer ends, by a panic too, nothing is captured after it.
        struct Stop(Arc<Shared>);
        impl Drop for Stop {
            fn drop(&mut self) {
                self.0.stopped.store(true, Ordering::Relaxed);
                if std::thread::panicking() {
                    error!("The decision record's writer panicked: the capture stopped");
                }
            }
        }
        let _stop = Stop(self.shared.clone());
        let stopped = self.capture(&rows);
        let shared = &self.shared;
        let written = shared.written.load(Ordering::Relaxed);
        let dropped = shared.dropped.load(Ordering::Relaxed);
        let (bytes, files) = (self.total_bytes, self.seq + 1);
        match stopped {
            Ok(reason) => {
                info!(
                    ?reason,
                    written, dropped, bytes, files, "Decision record capture stopped"
                )
            }
            Err(error) => error!(
                %error,
                written,
                dropped,
                "Decision record capture stopped: its file cannot be written and has no stats row"
            ),
        }
    }

    /// Writes rows until the capture stops, then the last `stats` row, which says why.
    fn capture(&mut self, rows: &Receiver<Message>) -> io::Result<Stopped> {
        // The time limit counts from the first row, not from the router's start: a
        // router may wait long for the run it is to capture.
        let mut deadline = None;
        // Whether the writer slept since the last row, and found none after it.
        let mut paused = false;
        let mut stopped = loop {
            let flush_at = self.flushed + FLUSH_EVERY;
            let wake = deadline.map_or(flush_at, |deadline: Instant| deadline.min(flush_at));
            let received = match rows.try_recv() {
                Ok(message) => Ok(message),
                Err(TryRecvError::Disconnected) => Err(RecvTimeoutError::Disconnected),
                Err(TryRecvError::Empty) if paused => rows.recv_deadline(wake),
                // While requests keep offering rows, none of them finds the writer
                // waiting on the queue.
                Err(TryRecvError::Empty) => {
                    paused = true;
                    std::thread::sleep(PAUSE.min(wake.saturating_duration_since(Instant::now())));
                    Err(RecvTimeoutError::Timeout)
                }
            };
            match received {
                Ok(Message::Row(row)) => {
                    paused = false;
                    let limit = self.limits.max_duration;
                    deadline = deadline.or_else(|| Instant::now().checked_add(limit));
                    if !self.write(&row)? {
                        break Stopped::MaxBytes;
                    }
                }
                Ok(Message::Stop) | Err(RecvTimeoutError::Disconnected) => break Stopped::Shutdown,
                Err(RecvTimeoutError::Timeout) => {}
            }
            let now = Instant::now();
            if deadline.is_some_and(|deadline| now >= deadline) {
                break Stopped::MaxSeconds;
            }
            if now >= flush_at {
                self.file.flush()?;
                self.flushed = now;
            }
        };
        // No row is queued from here on. Those queued before are written, while they fit.
        self.shared.stopped.store(true, Ordering::Relaxed);
        while let Ok(message) = rows.try_recv() {
            if let (Message::Row(row), true) = (message, stopped != Stopped::MaxBytes) {
                if !self.write(&row)? {
                    stopped = Stopped::MaxBytes;
                }
            }
        }
        self.end_file(stopped)?;
        Ok(stopped)
    }

    /// Writes `row`, and begins the next file when this one is full. False once the
    /// byte limit leaves no room: for the row, which is then not written, or for
    /// another file.
    fn write(&mut self, row: &Row) -> io::Result<bool> {
        let bytes = row.bytes();
        self.shared.queued_bytes.fetch_sub(bytes, Ordering::Relaxed);
        match row {
            Row::Decision(decision) => {
                // The first row of a request that is written to a file carries its
                // chain; the other P/D leg and a retry leave it out.
                let file = self.seq + 1;
                let first = |blocks: &&PromptBlocks| {
                    blocks.written_in.swap(file, Ordering::Relaxed) != file
                };
                let blocks = decision.blocks.as_ref().filter(first);
                let placed = blocks.map(|blocks| {
                    let chains = &mut self.chains;
                    chains.place(decision.session, &decision.request_id, &blocks.chain)
                });
                let blocks = blocks.zip(placed.as_ref()).map(|(blocks, (after, keep))| {
                    let append = &blocks.chain[*keep..];
                    let after = after.as_deref();
                    (
                        blocks.hash,
                        Blocks {
                            after,
                            keep: *keep,
                            append,
                        },
                    )
                });
                Self::encode(
                    &mut self.line,
                    "decision",
                    decision.ts_ms,
                    &**decision,
                    blocks,
                )?;
            }
            Row::End(end) => Self::encode(&mut self.line, "end", end.ts_ms, end, None)?,
        }
        let len = self.line.len() as u64;
        let max_bytes = self.limits.max_bytes;
        if self.total_bytes + len + STATS_ROW_BYTES > max_bytes {
            return Ok(false);
        }
        self.file.write_all(&self.line)?;
        self.file_bytes += len;
        self.total_bytes += len;
        self.file_rows += 1;
        self.shared.written.fetch_add(1, Ordering::Relaxed);
        metrics::counter!(names::DECISION_RECORD_ROWS_TOTAL, "result" => "written").increment(1);
        if self.file_bytes < self.limits.segment_bytes {
            return Ok(true);
        }
        // The next file has a meta row, and each of the two a stats row.
        if self.total_bytes + self.meta_bytes + 2 * STATS_ROW_BYTES > max_bytes {
            return Ok(false);
        }
        self.end_file(Stopped::Rotated)?;
        self.seq += 1;
        self.file = Self::create(&self.dir, &self.stamp, self.seq)?;
        self.begin_file()?;
        Ok(true)
    }

    /// `body` as the line of a `row`, with a decision's `blocks`, in `line`.
    fn encode<T: Serialize>(
        line: &mut Vec<u8>,
        row: &'static str,
        ts_ms: u64,
        body: &T,
        blocks: Option<(HashScheme, Blocks<'_>)>,
    ) -> io::Result<()> {
        line.clear();
        let (hash, blocks) = blocks.unzip();
        let line_of = Line {
            v: VERSION,
            row,
            ts_ms,
            body,
            hash,
            blocks,
        };
        serde_json::to_writer(&mut *line, &line_of)?;
        line.push(b'\n');
        Ok(())
    }

    /// The `meta` row of the file just created. The chains written before are in
    /// other files, which a reader of this one may not have.
    fn begin_file(&mut self) -> io::Result<()> {
        Self::encode(&mut self.line, "meta", now_ms(), &self.meta, None)?;
        self.file.write_all(&self.line)?;
        self.file_bytes = self.line.len() as u64;
        self.total_bytes += self.file_bytes;
        self.file_rows = 0;
        self.dropped_before = self.shared.dropped.load(Ordering::Relaxed);
        self.chains = ChainMemory::new(self.limits.remembered_hashes);
        Ok(())
    }

    /// The open file's `stats` row: its decision and end rows, and the rows dropped
    /// while it was open.
    fn end_file(&mut self, stopped: Stopped) -> io::Result<()> {
        let stats = Stats {
            written: self.file_rows,
            dropped: self.shared.dropped.load(Ordering::Relaxed) - self.dropped_before,
            stopped,
        };
        Self::encode(&mut self.line, "stats", now_ms(), &stats, None)?;
        self.file.write_all(&self.line)?;
        self.total_bytes += self.line.len() as u64;
        self.file.flush()
    }
}
