// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! The trace driver: plays a trace against a router, as the clients of the workload
//! would, and reports every request as the client saw it.
//!
//! A session's next turn cannot leave before the turn before it is answered: its prompt
//! is that turn's prompt, the answer and the turn's new tokens. What else decides when a
//! turn leaves is the pace:
//!
//! - Closed loop: a fixed number of lanes. A lane takes the next session that has
//!   arrived and plays it and the sub-agents it spawns to the end; a turn leaves its
//!   think time after what it follows has finished. A turn's arrival so depends on how
//!   fast the router and the workers answered the turns before it.
//! - Open loop: every session starts at its offset, however many are in flight, and a
//!   turn that has an offset of its own leaves at it, or as soon after as it can.
//!
//! A turn that spawns sessions is followed by them, or, by those that say so, accompanied:
//! they begin when it is sent. The session's next turn waits for them to end, unless they
//! name a later turn or none, and the session's lane is theirs until the last of them has
//! ended, so more requests than lanes can be in flight. A turn that names turns of other
//! sessions it comes after does not leave before they have their answers, or are known to
//! get none: sessions that run beside each other keep the order the trace gives them,
//! however long the answers take.
//!
//! A closed loop can go on for a duration, as a benchmark of a deployment does: a lane
//! that finds every session taken plays the first one again. Each such play after a
//! session's first is of new sessions (`<session>~<play>`) whose prompts have the play's
//! own tokens wherever the trace does not mark them as shared, so that a play finds in
//! the workers' caches what every play shares and nothing of the plays before it. And the
//! lanes can start within their sessions, as clients that are in the middle of their
//! work when the measurement starts: each lane's first play starts at a turn drawn from
//! a range of the session, with a warm-up request that sends the prompt of the turn
//! before it for one token.

use std::{
    collections::{HashMap, HashSet},
    future::Future,
    pin::Pin,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex, OnceLock,
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use futures_util::future::join_all;
use serde::Serialize;
use serde_json::Value;
use tokio::{
    sync::{mpsc, watch, Notify},
    task::{AbortHandle, JoinHandle},
};
use xxhash_rust::xxh3::xxh3_64;

use crate::{
    cache_model,
    trace::{splitmix64, Context, Session, Tokens, Trace, Turn},
};

type Error = Box<dyn std::error::Error + Send + Sync>;

/// What decides when a turn leaves, beside the turn before it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pace {
    Closed { lanes: usize },
    Open,
}

#[derive(Debug, Clone)]
pub struct Replay {
    /// The router's base URL.
    pub url: String,
    pub pace: Pace,
    /// Divides the trace's think times and offsets.
    pub speedup: f64,
    /// Whether the requests ask for a stream; only a stream has a time to first token.
    pub stream: bool,
    /// No turn leaves later than this after the start; the turns in flight are finished.
    /// With a `start` it counts from the answer to the last warm-up request.
    pub duration: Option<Duration>,
    /// How long a request may take.
    pub timeout: Duration,
    /// With it, each request's chain of block hashes is reported, in blocks of this size.
    pub block_tokens: Option<usize>,
    /// In a closed loop with a duration: a lane that finds every session taken plays the
    /// first again, as a new play of it, and so on until the duration ends.
    pub repeat: bool,
    /// In a closed loop: each lane's first session starts within it, at a point drawn
    /// between these two shares of the session, after a warm-up request.
    pub start: Option<(f64, f64)>,
    /// The seed of what the replay draws: where the lanes start.
    pub seed: u64,
}

/// The answer to a request, as far as the response says.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Answer {
    /// The answer's tokens, which the session's next prompt goes on with; None when the
    /// response does not have them, as a chat's: the next prompt then goes on with an
    /// answer of the client's own, of as many tokens as the turn asked for.
    pub output_ids: Option<Vec<u32>>,
    pub prompt_tokens: Option<u64>,
    pub cached_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
}

/// How a turn is sent and its answer read: `/generate` with token ids here, a chat in
/// `chat.rs`.
pub trait RequestForm: Send + Sync {
    fn path(&self) -> &'static str;

    /// The body of the request whose prompt is `context`, which asks for `output_tokens`
    /// tokens.
    fn body(&self, context: &Context, output_tokens: usize, stream: bool) -> Vec<u8>;

    /// The answer in a response: in its body, or in the `data` of a stream's events.
    fn answer(&self, parts: &[String]) -> Option<Answer>;
}

/// SGLang's `/generate` with `input_ids`: the answer's ids and the usage, in `meta_info`,
/// come with the body, or with the last event of a stream.
pub struct Generate;

impl RequestForm for Generate {
    fn path(&self) -> &'static str {
        "/generate"
    }

    fn body(&self, context: &Context, output_tokens: usize, stream: bool) -> Vec<u8> {
        // Written from the prompt as it is: a prompt can have 100,000 ids.
        #[derive(Serialize)]
        struct Body<'a> {
            input_ids: &'a [u32],
            stream: bool,
            sampling_params: Sampling,
        }
        #[derive(Serialize)]
        struct Sampling {
            max_new_tokens: usize,
        }
        let sampling_params = Sampling {
            max_new_tokens: output_tokens,
        };
        let body = Body {
            input_ids: context.tokens(),
            stream,
            sampling_params,
        };
        serde_json::to_vec(&body).expect("a request is JSON")
    }

    fn answer(&self, parts: &[String]) -> Option<Answer> {
        let last: Value = serde_json::from_str(parts.last()?).ok()?;
        let count = |name: &str| last["meta_info"][name].as_u64();
        Some(Answer {
            output_ids: Some(serde_json::from_value(last.get("output_ids")?.clone()).ok()?),
            prompt_tokens: count("prompt_tokens"),
            cached_tokens: count("cached_tokens"),
            output_tokens: count("completion_tokens"),
        })
    }
}

/// A request as the client saw it: a row of `bench/requests.jsonl`.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Row {
    /// Sent as `x-request-id`: the session and the turn.
    pub request_id: String,
    pub session: String,
    pub turn: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent_session: Option<String>,
    /// Unix milliseconds when the request was sent.
    pub t_start_ms: u64,
    /// Milliseconds to the first event of a stream.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ttft_ms: Option<f64>,
    /// Milliseconds to the end of the response; of an answered request only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub e2e_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cached_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_tokens: Option<u64>,
    /// The HTTP status; 0 when the request was not sent, when its response broke off
    /// and when a response of status 200 ended without an answer.
    pub status: u16,
}

/// A request's chain of block hashes, as a decision record states it: the first `keep`
/// hashes of the chain of request `after`, then `append`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct Blocks {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub after: Option<String>,
    pub keep: usize,
    pub append: Vec<u64>,
}

/// A request that was sent, for whoever keeps the run.
#[derive(Debug, Clone, PartialEq)]
pub struct Sent {
    pub row: Row,
    pub blocks: Option<Blocks>,
}

/// What a replay did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Summary {
    /// Requests sent.
    pub sent: usize,
    /// Those not answered with status 200 and an answer.
    pub failed: usize,
    /// Turns that were not sent, of the sessions the replay began or, when it does not
    /// repeat the trace, was to play: after a failed turn of their session, or later than
    /// the duration.
    pub unsent: usize,
    /// Sessions without a parent that were begun, each time one was.
    pub plays: usize,
    /// With a `start`: the unix milliseconds at which the last warm-up request was
    /// answered. The duration counts from then, and the run's readers count nothing
    /// before.
    pub warmed_unix_ms: Option<u64>,
    /// The first failure, in words.
    pub failure: Option<String>,
    /// The prompt tokens of the answered requests, and those of them the workers reused.
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
}

impl Summary {
    /// What the replay did, in a line.
    pub fn line(&self) -> String {
        let reused = 100.0 * self.cached_tokens as f64 / self.prompt_tokens.max(1) as f64;
        format!(
            "sent={} failed={} unsent={} prompt_tokens={} cached_tokens={} reused={reused:.1}% \
             plays={}",
            self.sent, self.failed, self.unsent, self.prompt_tokens, self.cached_tokens, self.plays
        )
    }
}

/// How far the sessions of a play are: of each, by its index in the trace, the turns
/// that are over. A turn is over when it has its answer, and when it will get none: its
/// session ended before it, or is not played.
#[derive(Default)]
struct Progress {
    over: Mutex<HashMap<usize, usize>>,
    changed: Notify,
}

impl Progress {
    /// The first `turns` turns of `session` are over.
    fn over(&self, session: usize, turns: usize) {
        self.over.lock().unwrap().insert(session, turns);
        self.changed.notify_waiters();
    }

    /// Waits until each of the turns `after`, a session and a turn of it, is over.
    async fn all(&self, after: &[(usize, usize)]) {
        let over = |(session, turn): &(usize, usize)| {
            let over = self.over.lock().unwrap();
            over.get(session).is_some_and(|turns| turns > turn)
        };
        loop {
            // It listens before it looks: a turn that is over in between is not missed.
            let changed = self.changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            if after.iter().all(over) {
                return;
            }
            changed.await;
        }
    }
}

/// What a session's next turn starts from, and the chain of its last request.
#[derive(Clone, Default)]
struct Lineage {
    context: Context,
    chain: Vec<u64>,
    request: Option<String>,
    /// What the play adds to the names of its sessions: nothing for a session's first
    /// play, then `~1`, `~2` and so on.
    mark: Arc<str>,
    /// How far the play's sessions are.
    progress: Arc<Progress>,
}

impl Lineage {
    /// What play `play` of the session named `root` starts from. A play after the first
    /// has a salt of its own for the tokens of its prompts.
    fn of(play: usize, root: &str) -> Self {
        let (mark, salt) = match play {
            0 => (String::new(), 0),
            play => (
                format!("~{play}"),
                xxh3_64(format!("{root}~{play}").as_bytes()),
            ),
        };
        Self {
            context: Context::of_play(salt),
            mark: mark.into(),
            ..Default::default()
        }
    }

    /// What a session whose first turn is `first` starts from when it is spawned where
    /// this stands. A first turn that keeps nothing has no use for the tokens.
    fn spawned(&self, first: &Turn) -> Self {
        let context = match first.keep {
            Some(0) => self.context.fresh(),
            _ => self.context.clone(),
        };
        Self {
            context,
            chain: self.chain.clone(),
            request: self.request.clone(),
            mark: Arc::clone(&self.mark),
            progress: Arc::clone(&self.progress),
        }
    }
}

/// A session that a turn spawned, as it is played, with the turn of its parent that waits
/// for it to end.
type Spawned = (Option<usize>, JoinHandle<bool>);

/// Where a play starts within its session.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Start {
    /// The turn whose prompt is sent first, for one token: the warm-up request. The turns
    /// before it are not sent, nor are the sub-agents of any turn up to it.
    pub(crate) warm: usize,
    /// The share of the next turn's think time that is still to pass.
    pub(crate) wait: f64,
}

/// Where lane `lane` starts in `session`, its first: at the first turn at or after a
/// point drawn between the two shares of the session that `replay` names. A turn's place
/// in its session is its time, where every turn of the session has one, else its number.
/// None at the session's first turn, and for a replay without a `start`.
pub(crate) fn start(replay: &Replay, session: &Session, lane: usize) -> Option<Start> {
    let (least, most) = replay.start?;
    let timed = session.turns.iter().all(|turn| turn.at_ms.is_some());
    let place = |turn: usize| match timed {
        true => session.turns[turn].at_ms.unwrap_or(0) as f64,
        false => turn as f64,
    };
    let (first, last) = (place(0), place(session.turns.len() - 1));
    let mut state = replay.seed ^ xxh3_64(format!("{lane}:{}", session.id).as_bytes());
    let drawn = (splitmix64(&mut state) >> 11) as f64 / (1u64 << 53) as f64;
    let point = first + (least + (most - least) * drawn) * (last - first);
    let next = (0..session.turns.len()).find(|turn| place(*turn) >= point)?;
    let warm = next.checked_sub(1)?;
    let gap = place(next) - place(warm);
    let wait = match gap > 0.0 {
        true => (place(next) - point) / gap,
        false => 0.0,
    };
    Some(Start { warm, wait })
}

/// A warm-up request that is not answered yet, from before its lane starts: it counts
/// as answered when this is dropped, whatever became of the request and of the lane.
struct Warming(Arc<Driver>);

impl Drop for Warming {
    fn drop(&mut self) {
        self.0.warming.send_modify(|left| {
            *left = left.saturating_sub(1);
            if *left == 0 {
                let _ = self.0.warmed.set((Instant::now(), now_ms()));
            }
        });
    }
}

/// The tasks a replay has started: the lanes and the sessions that turns spawned. When
/// the replay is given up, because whoever awaited it no longer does, they are aborted:
/// none of them sends a request after that, or reports one.
struct Tasks(Mutex<Option<Vec<AbortHandle>>>);

impl Tasks {
    fn new() -> Self {
        Self(Mutex::new(Some(Vec::new())))
    }

    /// Keeps `task` to abort it with the replay; a task started after that is aborted
    /// here.
    fn keep<T>(&self, task: &JoinHandle<T>) {
        match self.0.lock().unwrap().as_mut() {
            Some(tasks) => {
                // Those that have ended need no abort: they are dropped now and then.
                if tasks.len() >= 1024 && tasks.len().is_power_of_two() {
                    tasks.retain(|task| !task.is_finished());
                }
                tasks.push(task.abort_handle());
            }
            None => task.abort(),
        }
    }

    fn abort(&self) {
        let tasks = self.0.lock().unwrap().take();
        for task in tasks.into_iter().flatten() {
            task.abort();
        }
    }
}

/// Aborts the tasks of a replay when it is dropped: at the replay's end, when they have
/// all ended, and when the replay is not awaited to its end.
struct Ends(Arc<Driver>);

impl Drop for Ends {
    fn drop(&mut self) {
        self.0.tasks.abort();
    }
}

struct Driver {
    tasks: Tasks,
    trace: Arc<Trace>,
    replay: Replay,
    form: Box<dyn RequestForm>,
    http: reqwest::Client,
    started: Instant,
    sink: mpsc::UnboundedSender<Sent>,
    summary: Mutex<Summary>,
    /// Turns of the sessions that were taken to be played.
    planned: AtomicUsize,
    /// The warm-up requests that are not answered yet.
    warming: watch::Sender<usize>,
    /// When the last of them was, as an instant and in unix milliseconds: from then the
    /// duration counts.
    warmed: OnceLock<(Instant, u64)>,
}

/// The time now, in unix milliseconds.
pub(crate) fn now_ms() -> u64 {
    let now = SystemTime::now().duration_since(UNIX_EPOCH);
    now.map_or(0, |now| now.as_millis() as u64)
}

/// An error with what caused it: of a request that was not sent, that says why.
fn causes(error: &dyn std::error::Error) -> String {
    let mut said = error.to_string();
    let mut cause = error.source();
    while let Some(error) = cause {
        said = format!("{said}: {error}");
        cause = error.source();
    }
    said
}

fn ms(elapsed: Duration) -> f64 {
    elapsed.as_secs_f64() * 1000.0
}

impl Driver {
    /// The instant `ms` milliseconds of the trace after the start.
    fn at(&self, ms: u64) -> Instant {
        self.started + self.scaled(ms)
    }

    fn scaled(&self, ms: u64) -> Duration {
        Duration::from_secs_f64(ms as f64 / 1000.0 / self.replay.speedup)
    }

    fn late(&self, when: Instant) -> bool {
        let Some(duration) = self.replay.duration else {
            return false;
        };
        match (self.replay.start, self.warmed.get()) {
            (None, _) => when > self.started + duration,
            (Some(_), Some((warmed, _))) => when > *warmed + duration,
            // The warm-up requests are sent whatever the duration.
            (Some(_), None) => false,
        }
    }

    /// The turns of `session` from turn `from` on, with those of the sub-agents they spawn.
    fn turns_from(&self, session: usize, from: usize) -> usize {
        let spawns = &self.trace.sessions[session].spawns;
        let spawned = |children: &Vec<usize>| -> usize {
            let turns = children.iter().map(|child| self.turns_from(*child, 0));
            1 + turns.sum::<usize>()
        };
        spawns.iter().skip(from).map(spawned).sum()
    }

    /// Waits until every warm-up request has its answer.
    async fn all_warmed(&self) {
        let mut left = self.warming.subscribe();
        let _ = left.wait_for(|left| *left == 0).await;
    }

    /// Sends one request and reads its response to the end.
    async fn send(&self, mut row: Row, body: Vec<u8>) -> (Row, Result<Answer, String>) {
        let url = format!(
            "{}{}",
            self.replay.url.trim_end_matches('/'),
            self.form.path()
        );
        let mut request = self.http.post(url).timeout(self.replay.timeout);
        let session = [
            ("x-session-id", Some(&row.session)),
            ("x-dynamo-session-id", Some(&row.session)),
            ("x-dynamo-parent-session-id", row.parent_session.as_ref()),
            ("x-request-id", Some(&row.request_id)),
        ];
        for (name, value) in session {
            if let Some(value) = value {
                request = request.header(name, value);
            }
        }
        let request = request
            .header("content-type", "application/json")
            .body(body);
        row.t_start_ms = now_ms();
        let sent = Instant::now();
        let mut response = match request.send().await {
            Ok(response) => response,
            Err(error) => return (row, Err(format!("not sent: {}", causes(&error)))),
        };
        row.status = response.status().as_u16();
        // The events of a stream, or the body as the one part of a plain response.
        let (mut parts, mut text) = (Vec::new(), Vec::new());
        let streamed = self.replay.stream && row.status == 200;
        loop {
            match response.chunk().await {
                Ok(Some(chunk)) => text.extend_from_slice(&chunk),
                Ok(None) => break,
                Err(error) => {
                    row.status = 0;
                    let broke = format!("the response broke off: {}", causes(&error));
                    return (row, Err(broke));
                }
            }
            while let Some(end) = text.iter().position(|byte| *byte == b'\n') {
                if !streamed {
                    break;
                }
                let line: Vec<u8> = text.drain(..=end).collect();
                let line = String::from_utf8_lossy(&line);
                let data = line.trim().strip_prefix("data:").map(str::trim);
                if let Some(data) = data.filter(|data| *data != "[DONE]") {
                    row.ttft_ms.get_or_insert(ms(sent.elapsed()));
                    parts.push(data.to_string());
                }
            }
        }
        if !streamed {
            parts.push(String::from_utf8_lossy(&text).into_owned());
        }
        if row.status != 200 {
            let said: String = parts[0].chars().take(200).collect();
            let refused = format!("status {}: {said}", row.status);
            return (row, Err(refused));
        }
        let whole = ms(sent.elapsed());
        let Some(answer) = self.form.answer(&parts) else {
            // Status 200, but not an answer: the row is that of a response that did not
            // arrive whole, so that no reader takes it for an answered request.
            row.status = 0;
            return (row, Err("the response has no answer to go on with".into()));
        };
        row.e2e_ms = Some(whole);
        row.prompt_tokens = answer.prompt_tokens;
        row.cached_tokens = answer.cached_tokens;
        row.output_tokens = answer.output_tokens;
        (row, Ok(answer))
    }

    /// Begins the sessions that turn `index` of `session` spawns, each from `lineage`:
    /// those that run beside the turn, or the others. `begun` is told which.
    fn spawn(
        self: &Arc<Self>,
        (session, index): (usize, usize),
        beside: bool,
        lineage: &Lineage,
        (spawned, begun): (&mut Vec<Spawned>, &mut HashSet<usize>),
    ) {
        let sessions = &self.trace.sessions;
        let begins = |child: &&usize| sessions[**child].beside == beside;
        for child in sessions[session].spawns[index].iter().filter(begins) {
            let from = lineage.spawned(&sessions[*child].turns[0]);
            let playing = tokio::spawn(Arc::clone(self).play(*child, from, None));
            self.tasks.keep(&playing);
            spawned.push((sessions[*child].joins, playing));
            begun.insert(*child);
        }
    }

    /// `session` is not played in this play, nor is any session it would spawn: none of
    /// their turns gets an answer.
    fn never(&self, progress: &Progress, session: usize) {
        progress.over(session, usize::MAX);
        for child in self.trace.sessions[session].spawns.iter().flatten() {
            self.never(progress, *child);
        }
    }

    /// Waits for the sessions of `spawned` to end that turn `turn` of their parent
    /// `session` waits for, or for all of them at the parent's end. False if the duration
    /// ended one of them.
    async fn ended(&self, session: &str, spawned: &mut Vec<Spawned>, turn: Option<usize>) -> bool {
        let waits = |joins: Option<usize>| match turn {
            Some(turn) => joins.is_some_and(|joins| joins <= turn),
            None => true,
        };
        let (waited, left) = std::mem::take(spawned)
            .into_iter()
            .partition(|(joins, _)| waits(*joins));
        *spawned = left;
        let waited: Vec<Spawned> = waited;
        let mut whole = true;
        for ended in join_all(waited.into_iter().map(|(_, playing)| playing)).await {
            match ended {
                Ok(ended) => whole &= ended,
                Err(error) => {
                    let mut summary = self.summary.lock().unwrap();
                    let failure = format!("a sub-agent of {session}: {error}");
                    summary.failure = summary.failure.take().or(Some(failure));
                }
            }
        }
        whole
    }

    /// Plays `session` from `lineage` with the sessions its turns spawn: from its first
    /// turn, or from where `start` says. It ends when they all have. False if the
    /// duration ended it or one of them: a turn of theirs was to leave too late.
    fn play(
        self: Arc<Self>,
        session: usize,
        mut lineage: Lineage,
        start: Option<(Start, Warming)>,
    ) -> Pin<Box<dyn Future<Output = bool> + Send>> {
        Box::pin(async move {
            let trace = Arc::clone(&self.trace);
            let played = &trace.sessions[session];
            let name = format!("{}{}", played.id, lineage.mark);
            let parent = played
                .parent
                .map(|(parent, _)| format!("{}{}", trace.sessions[parent].id, lineage.mark));
            let (start, mut unanswered) = match start {
                Some((start, unanswered)) => (Some(start), Some(unanswered)),
                None => (None, None),
            };
            let warm = start.map(|start| start.warm);
            // The sessions the turns spawned that have not been waited for, and all that
            // were begun.
            let mut spawned: Vec<Spawned> = Vec::new();
            let mut begun: HashSet<usize> = HashSet::new();
            let progress = Arc::clone(&lineage.progress);
            let mut whole = true;
            for (index, turn) in played.turns.iter().enumerate() {
                let request_id = format!("{name}.{index}");
                // What the client says the answer was, if the response does not: a run of
                // the request's own.
                let stand_in = Tokens::Run {
                    seed: xxh3_64(request_id.as_bytes()),
                    tokens: turn.output_tokens,
                };
                if warm.is_some_and(|warm| index < warm) {
                    // Before the play's start: the context goes on as if the turn had
                    // been answered.
                    lineage.context.prompt(turn, trace.header.vocab);
                    let mut said = Vec::new();
                    stand_in.append_to(&mut said, trace.header.vocab);
                    lineage.context.answered(&said);
                    // The turn counts as over with the warm-up request; what it would
                    // have spawned is not played.
                    for child in &played.spawns[index] {
                        self.never(&progress, *child);
                    }
                    continue;
                }
                // The turn follows the sessions that it waits for.
                whole = self.ended(&played.id, &mut spawned, Some(index)).await;
                if !whole {
                    break;
                }
                let warming = warm == Some(index);
                // A session without a parent has arrived when it is played.
                let follows = index > 0 || parent.is_some();
                // The play starts in the middle of the think time before its second turn.
                let resumed = start.filter(|start| index == start.warm + 1);
                let think = self.scaled(turn.think_ms.unwrap_or(0));
                let think = think.mul_f64(resumed.map_or(1.0, |start| start.wait));
                let due = match (self.replay.pace, turn.at_ms) {
                    _ if warming => Instant::now(),
                    (Pace::Open, Some(at_ms)) if follows => self.at(at_ms).max(Instant::now()),
                    _ if follows => Instant::now() + think,
                    _ => Instant::now(),
                };
                // Whether a session without a parent is played was its lane's to say.
                if follows && !warming && self.late(due) {
                    whole = false;
                    break;
                }
                // It does not leave before the turns it comes after are over, which can
                // be later than it was due. A warm-up request is from before them.
                let due = match warming {
                    true => due,
                    false => {
                        progress.all(&played.after[index]).await;
                        due.max(Instant::now())
                    }
                };
                if follows && !warming && self.late(due) {
                    whole = false;
                    break;
                }
                tokio::time::sleep_until(due.into()).await;
                let prompt = lineage.context.prompt(turn, trace.header.vocab);
                let blocks = self.replay.block_tokens.map(|block| {
                    let chain = cache_model::chain(prompt, block);
                    let kept = chain.iter().zip(&lineage.chain);
                    let keep = kept.take_while(|(hash, before)| hash == before).count();
                    let after = lineage.request.clone().filter(|_| keep > 0);
                    let append = chain[keep..].to_vec();
                    lineage.chain = chain;
                    Blocks {
                        after,
                        keep,
                        append,
                    }
                });
                lineage.request = Some(request_id.clone());
                // A warm-up request is for the prompt in the worker's cache, not for an
                // answer.
                let asked = if warming { 1 } else { turn.output_tokens };
                let body = self.form.body(&lineage.context, asked, self.replay.stream);
                let row = Row {
                    request_id,
                    session: name.clone(),
                    turn: index,
                    parent_session: parent.clone(),
                    ..Default::default()
                };
                // The sessions that run beside the turn begin as it is sent. Those of a
                // warm-up request are from before the play's start, as are those it would
                // spawn with its answer.
                match warming {
                    true => (played.spawns[index].iter())
                        .for_each(|child| self.never(&progress, *child)),
                    false => {
                        self.spawn((session, index), true, &lineage, (&mut spawned, &mut begun))
                    }
                }
                let (row, answer) = self.send(row, body).await;
                progress.over(session, index + 1);
                let failed = answer
                    .as_ref()
                    .err()
                    .map(|why| format!("{}: {why}", row.request_id));
                {
                    let mut summary = self.summary.lock().unwrap();
                    summary.sent += 1;
                    summary.failed += usize::from(failed.is_some());
                    summary.prompt_tokens += row.prompt_tokens.unwrap_or(0);
                    summary.cached_tokens += row.cached_tokens.unwrap_or(0);
                    summary.failure = summary.failure.take().or(failed);
                }
                let _ = self.sink.send(Sent { row, blocks });
                if warming {
                    // The play goes on when every lane's warm-up request has its answer.
                    drop(unanswered.take());
                    self.all_warmed().await;
                }
                // A turn that is not answered ends its session, not the replay.
                let Ok(answer) = answer else {
                    break;
                };
                let said = answer.output_ids.unwrap_or_else(|| {
                    let mut said = Vec::new();
                    stand_in.append_to(&mut said, trace.header.vocab);
                    said
                });
                lineage.context.answered(&said);
                if !warming {
                    self.spawn(
                        (session, index),
                        false,
                        &lineage,
                        (&mut spawned, &mut begun),
                    );
                }
            }
            // The session is over, with the turns it did not come to and the sessions
            // they would have spawned.
            progress.over(session, usize::MAX);
            let unspawned = played.spawns.iter().flatten();
            for child in unspawned.filter(|child| !begun.contains(*child)) {
                self.never(&progress, *child);
            }
            // The play ends with the sessions it spawned: those no turn waited for, and
            // those whose turn did not come.
            self.ended(&played.id, &mut spawned, None).await && whole
        })
    }
}

/// Plays `trace` as `replay` says, with requests of `form`, and sends each request it
/// made to `sink` when its response has ended. Dropped before its end, it sends no
/// request more and closes `sink`: the requests in flight are given up.
pub async fn replay(
    trace: Arc<Trace>,
    replay: Replay,
    form: Box<dyn RequestForm>,
    sink: mpsc::UnboundedSender<Sent>,
) -> Result<Summary, Error> {
    if !(replay.speedup > 0.0 && replay.speedup.is_finite())
        || replay.pace == (Pace::Closed { lanes: 0 })
    {
        return Err("a replay needs a speed-up above 0 and, in a closed loop, a lane".into());
    }
    let closed = replay.pace != Pace::Open;
    if replay.repeat && !(closed && replay.duration.is_some()) {
        return Err("a replay that repeats its trace is a closed loop with a duration".into());
    }
    let shares = |(least, most): (f64, f64)| 0.0 <= least && least <= most && most <= 1.0;
    if replay.start.is_some_and(|start| !(closed && shares(start))) {
        let needs = "a start within the sessions is of a closed loop, between two shares \
                     of a session from 0 to 1, the first not above the second";
        return Err(needs.into());
    }
    let http = reqwest::Client::builder().tcp_nodelay(true).build()?;
    let driver = Arc::new(Driver {
        tasks: Tasks::new(),
        trace: Arc::clone(&trace),
        replay,
        form,
        http,
        started: Instant::now(),
        sink,
        summary: Mutex::default(),
        planned: AtomicUsize::new(0),
        warming: watch::Sender::new(0),
        warmed: OnceLock::new(),
    });
    let _ends = Ends(Arc::clone(&driver));
    // The sessions without a parent, with the instant each arrives.
    let arrival = |root: usize| driver.at(trace.sessions[root].turns[0].at_ms.unwrap_or(0));
    let arriving = trace.roots().into_iter().map(|root| (root, arrival(root)));
    let roots: Arc<Vec<(usize, Instant)>> = Arc::new(arriving.collect());
    if roots.is_empty() {
        return Ok(Summary::default());
    }
    let lanes = match driver.replay.pace {
        Pace::Closed { lanes } if driver.replay.repeat => lanes,
        Pace::Closed { lanes } => lanes.min(roots.len()),
        Pace::Open => roots.len(),
    };
    // Each lane's first session is its own, by the lane's number: where the lanes start
    // is known before any does, and with it how many warm-up requests there are.
    let own = |lane: usize| &trace.sessions[roots[lane % roots.len()].0];
    let starts: Vec<Option<Start>> = (0..lanes)
        .map(|lane| start(&driver.replay, own(lane), lane))
        .collect();
    let warming = starts.iter().flatten().count();
    driver.warming.send_replace(warming);
    if warming == 0 {
        let _ = driver.warmed.set((driver.started, now_ms()));
    }
    // In a closed loop a lane takes the next session when it is free; in an open loop
    // there is a lane for every session.
    let next = Arc::new(AtomicUsize::new(lanes));
    let lane = |(lane, start): (usize, Option<Start>)| {
        let (driver, roots, next) = (Arc::clone(&driver), Arc::clone(&roots), Arc::clone(&next));
        let mut start = start.map(|start| (start, Warming(Arc::clone(&driver))));
        let tasks = Arc::clone(&driver);
        let lane = tokio::spawn(async move {
            let mut taken = lane;
            loop {
                // The sessions are taken in turn, and with `repeat` again and again: each
                // time round is another play of a session.
                let play = taken / roots.len();
                if play > 0 && !driver.replay.repeat {
                    return;
                }
                let (root, arrives) = roots[taken % roots.len()];
                let turns = match &start {
                    Some((start, _)) => 1 + driver.turns_from(root, start.warm + 1),
                    None => driver.turns_from(root, 0),
                };
                if !driver.replay.repeat {
                    driver.planned.fetch_add(turns, Ordering::Relaxed);
                }
                if taken == lane && start.is_none() {
                    // A lane that starts with a session's first turn waits for the
                    // warm-up requests of the others.
                    driver.all_warmed().await;
                }
                let arrives = match play {
                    0 => arrives.max(Instant::now()),
                    _ => Instant::now(),
                };
                if start.is_none() && driver.late(arrives) {
                    return;
                }
                tokio::time::sleep_until(arrives.into()).await;
                if driver.replay.repeat {
                    driver.planned.fetch_add(turns, Ordering::Relaxed);
                }
                driver.summary.lock().unwrap().plays += 1;
                let lineage = Lineage::of(play, &driver.trace.sessions[root].id);
                // A session the duration cut has turns that were to come: its lane
                // does not take another in its place.
                if !Arc::clone(&driver).play(root, lineage, start.take()).await {
                    return;
                }
                taken = next.fetch_add(1, Ordering::Relaxed);
            }
        });
        tasks.tasks.keep(&lane);
        lane
    };
    let playing: Vec<_> = starts.into_iter().enumerate().map(lane).collect();
    for lane in join_all(playing).await {
        lane?;
    }
    let mut summary = driver.summary.lock().unwrap().clone();
    let mut planned = driver.planned.load(Ordering::Relaxed);
    if !driver.replay.repeat {
        // The sessions no lane came to are not sent either.
        let taken = next.load(Ordering::Relaxed).min(roots.len());
        let left = roots[taken..].iter();
        planned += left
            .map(|(root, _)| driver.turns_from(*root, 0))
            .sum::<usize>();
    }
    summary.unsent = planned.saturating_sub(summary.sent);
    let warmed = driver
        .warmed
        .get()
        .filter(|_| driver.replay.start.is_some());
    summary.warmed_unix_ms = warmed.map(|(_, at)| *at);
    Ok(summary)
}
