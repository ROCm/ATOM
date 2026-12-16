// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! Imports recordings into the trace format of `trace.rs`. `README.md`
//! ("`trace-import`") states what an import keeps of a recording and what it does not.
//!
//! `agentx`: the traces AgentX replays (aiperf's `weka_trace` loader; the `cc-traces-weka`
//! datasets). A recording is the requests of a coding agent with the sub-agents it
//! spawned. It does not hold the text of a prompt: a prompt is a list of block numbers,
//! each a block of `block_size` tokens, and two prompts share a prefix where their lists
//! start alike. The import makes each block a run of the trace's own family, so the
//! prompts of the import share exactly the prefixes the recording's do.
//!
//! The sessions of an import are the sessions AgentX sends the recording as, by the same
//! names: a router that keeps a session on a worker sees of an import what it sees of an
//! AgentX run. The requests of a recording are not all its agent's own conversation, and
//! neither are a sub-agent's; `agentx_chains` tells them apart as AgentX does, and
//! [`turns`] says which turn spawns each of the other sessions and which waits for it.

use std::{
    collections::{HashMap, HashSet},
    fs::{self, File},
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
};

use clap::{Args, Subcommand};
use serde::Deserialize;
use serde_json::json;
use xxhash_rust::xxh3::xxh3_64;

use crate::{
    agentx_chains::{split, Request, Split, EPSILON_S},
    trace::{Header, Tokens, Trace, Turn, VERSION},
};

type Error = Box<dyn std::error::Error + Send + Sync>;

/// A recorded trace: the requests of a session in the order they were made, with the
/// sub-agents it spawned among them.
#[derive(Debug, Deserialize)]
struct Recorded {
    id: String,
    /// Tokens of a block.
    block_size: usize,
    /// `local`: block numbers mean something within the trace only.
    #[serde(default)]
    hash_id_scope: Option<String>,
    /// Tokens of the tool definitions and of the system prompt, which the session's
    /// first prompt starts with.
    #[serde(default)]
    tool_tokens: usize,
    #[serde(default)]
    system_tokens: usize,
    requests: Vec<Entry>,
}

/// An entry of a recorded trace: a request (`type` `n`, or `s` for one that was
/// streamed), or a sub-agent (`subagent`) with the requests it made.
#[derive(Debug, Deserialize)]
struct Entry {
    #[serde(rename = "type")]
    kind: String,
    /// Seconds from the start of the recording to the start of the request.
    t: f64,
    /// Tokens of the prompt.
    #[serde(rename = "in", default)]
    input: usize,
    /// Tokens of the answer.
    #[serde(rename = "out", default)]
    output: usize,
    /// The numbers of the prompt's blocks.
    #[serde(default)]
    hash_ids: Vec<u64>,
    /// Seconds the request took.
    #[serde(default)]
    api_time: Option<f64>,
    /// The model the request was sent to.
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    agent_id: Option<String>,
    /// Milliseconds a sub-agent took, from `t`.
    #[serde(default)]
    duration_ms: Option<f64>,
    /// A sub-agent's own tool definitions and system prompt.
    #[serde(default)]
    tool_tokens: usize,
    #[serde(default)]
    system_tokens: usize,
    #[serde(default)]
    requests: Vec<Entry>,
}

impl Entry {
    /// When the request ended, in seconds of the recording.
    fn end(&self) -> f64 {
        let took = self.api_time.filter(|took| took.is_finite() && *took > 0.0);
        self.t + took.unwrap_or(0.0)
    }

    /// What the request asks of a context window: its prompt and its answer.
    fn context(&self) -> usize {
        self.input + self.output.max(1)
    }

    /// The request as the split into sessions takes it: the `index`th of its list, its
    /// times `shift` seconds later.
    fn listed(&self, index: usize, shift: f64) -> Request<'_> {
        Request {
            index,
            t: self.t + shift,
            end: self.end() + shift,
            model: self.model.as_deref().unwrap_or_default(),
            blocks: &self.hash_ids,
            input: self.input,
            output: self.output,
        }
    }
}

/// What an import takes of its input.
#[derive(Debug, Clone, PartialEq)]
pub struct Import {
    /// The token ids of the import are below this.
    pub vocab: u32,
    /// No think time of the import is longer than this many seconds.
    pub idle_gap_cap_s: Option<f64>,
    /// Recordings with a request that needs a longer context window than this many
    /// tokens are left out.
    pub max_context: Option<usize>,
    /// Recordings to take, the first ones of the input.
    pub limit: Option<usize>,
}

impl Default for Import {
    fn default() -> Self {
        Self {
            vocab: 32000,
            idle_gap_cap_s: Some(300.0),
            max_context: None,
            limit: None,
        }
    }
}

/// What an import did with its input.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Imported {
    /// Recordings imported.
    pub traces: usize,
    /// Recordings left out because a request of theirs needs too long a context window.
    pub too_long: usize,
    /// Sub-agents left out: without a request of their own, or before the session's
    /// first.
    pub subagents_left_out: usize,
    /// Think times that were cut to the cap.
    pub gaps_capped: usize,
    /// Sessions of requests that are not their recording's, or their sub-agent's, own
    /// conversation.
    pub side_sessions: usize,
    /// Of the sessions with a parent: those that begin beside the turn that spawns them,
    /// those a later turn than the next waits for, and those no turn waits for.
    pub beside: usize,
    pub joined_later: usize,
    pub detached: usize,
}

/// A session that a recording's own session spawns.
struct Child<'a> {
    name: String,
    /// Its requests, each with the entry it is.
    requests: Vec<(Request<'a>, &'a Entry)>,
    /// The turn of the recording's own session that spawns it, and the one that waits.
    spawner: usize,
    joins: Option<usize>,
    /// Whether it is of a sub-agent, and when what it is of began and ended in the
    /// recording: the sub-agent, or the session itself.
    agent: bool,
    began: f64,
    ended: f64,
    /// Which sessions its turns are ordered among: 0 for those of the recording's own
    /// requests, else the number of its sub-agent.
    scope: usize,
}

/// When each request of a session began and ended, in milliseconds.
type Spans = Vec<(f64, f64)>;

/// What each turn of `sessions` comes after, each session the times in milliseconds at
/// which its requests began and ended: as AgentX holds a request back until those are
/// answered that its recording shows complete before it
/// (`timing/replay_dependencies.py`, `infer_cross_stream_predecessors`). Of every other
/// session it is the last request that had ended when the turn began, and of these not
/// one that had ended when another of them began: that one is waited for by it.
fn comes_after(sessions: &[Spans]) -> Vec<Vec<Vec<(usize, usize)>>> {
    let of_turn = |own: usize, began: f64| -> Vec<(usize, usize)> {
        // A session, its turn, and when that began and ended.
        let mut last: Vec<(usize, usize, f64, f64)> = Vec::new();
        let others = sessions.iter().enumerate();
        for (other, turns) in others.filter(|(other, _)| *other != own) {
            let ended = turns.iter().enumerate();
            let ended = ended.filter(|(_, (start, end))| *start < began && *end <= began);
            // The last to end; of two, the last to begin, then the later turn.
            let latest = ended.max_by(|(a, one), (b, other)| {
                (one.1.total_cmp(&other.1))
                    .then(one.0.total_cmp(&other.0))
                    .then(a.cmp(b))
            });
            if let Some((turn, (start, end))) = latest {
                last.push((other, turn, *start, *end));
            }
        }
        let waited_for = |one: &&(usize, usize, f64, f64)| {
            (last.iter()).any(|later| one.2 < later.2 && one.3 <= later.2)
        };
        let after = last.iter().filter(|one| !waited_for(one));
        after.map(|(session, turn, ..)| (*session, *turn)).collect()
    };
    let of_session = |(own, turns): (usize, &Spans)| {
        (turns.iter().map(|(began, _)| of_turn(own, *began))).collect()
    };
    sessions.iter().enumerate().map(of_session).collect()
}

/// What the turns of one recording are imported with.
struct Imports<'a> {
    import: &'a Import,
    /// The family of the recording's blocks.
    family: u64,
    block: usize,
    /// The start of the recording's first request, in seconds.
    start: f64,
    /// The blocks every play of the recording shares: those of the tool definitions and
    /// the system prompt a session starts with.
    shared: HashSet<u64>,
    done: &'a mut Imported,
}

impl Imports<'_> {
    fn ms(seconds: f64) -> u64 {
        (seconds.max(0.0) * 1000.0).round() as u64
    }

    /// The think time of a request that starts at `at` after what it follows ended at
    /// `after`: the time between them, none when the request did not wait for the end,
    /// and at most the cap.
    fn think(&mut self, after: f64, at: f64) -> u64 {
        let gap = (at - after).max(0.0);
        let cap = self.import.idle_gap_cap_s.filter(|cap| gap > *cap);
        self.done.gaps_capped += usize::from(cap.is_some());
        Self::ms(cap.unwrap_or(gap))
    }

    /// The turn of `request`, the `turn`th of `session`, whose prompt follows that of
    /// `before`: it keeps the whole blocks both start with and appends the rest of its
    /// own. A prompt shorter than its blocks ends in a part of its last block, and one
    /// that is longer in a run of its own.
    fn turn(&self, session: &str, turn: usize, request: &Entry, before: Option<&Entry>) -> Turn {
        let (block, ids) = (self.block, &request.hash_ids);
        let whole = (request.input / block).min(ids.len());
        let kept = before.map(|before| {
            let alike = ids.iter().zip(&before.hash_ids);
            let alike = alike.take_while(|(own, others)| own == others).count();
            alike.min(whole).min(before.input / block)
        });
        // Ranges of block numbers that follow each other, those every play shares apart.
        let mut ranges: Vec<(u64, usize, bool)> = Vec::new();
        for number in &ids[kept.unwrap_or(0)..whole] {
            let shared = self.shared.contains(number);
            match ranges.last_mut() {
                Some((first, count, of_all))
                    if *first + *count as u64 == *number && *of_all == shared =>
                {
                    *count += 1
                }
                _ => ranges.push((*number, 1, shared)),
            }
        }
        let runs = |first: u64, count: usize, tokens: usize, shared: bool| {
            let runs = Tokens::Runs {
                seed: self.family,
                first,
                count,
                tokens,
            };
            match shared {
                true => Tokens::Shared {
                    shared: Box::new(runs),
                },
                false => runs,
            }
        };
        let whole_blocks = ranges.into_iter();
        let mut append: Vec<Tokens> = whole_blocks
            .map(|(first, count, shared)| runs(first, count, block, shared))
            .collect();
        let rest = request.input - whole * block;
        match ids.get(whole) {
            _ if rest == 0 => {}
            Some(number) => append.push(runs(*number, 1, rest, self.shared.contains(number))),
            None => append.push(Tokens::Run {
                seed: xxh3_64(format!("{session}.{turn}").as_bytes()) ^ self.family,
                tokens: rest,
            }),
        }
        Turn {
            session: session.into(),
            turn,
            at_ms: Some(Self::ms(request.t - self.start)),
            keep: kept.map(|kept| kept * block),
            append,
            output_tokens: request.output.max(1),
            ..Default::default()
        }
    }
}

/// The turns of `recorded`, in the sessions AgentX makes of it.
///
/// The recording's own requests are split as `agentx_chains` says, and so are the requests
/// of each sub-agent. The recording's own session has no parent; every other session is
/// spawned by a turn of it, as in AgentX, which hangs them all on the recording's session
/// whatever they forked from (`weka_trace.py`):
///
/// - A sub-agent, and with it the sessions beside its own, is spawned by the last of the
///   own session's turns that is recorded before it; without one it is left out. A session
///   beside the recording's own is spawned by the last turn recorded before its first
///   request that had begun when that request did, or by the first turn.
/// - The turn that waits for it is the first one recorded after it that began no earlier
///   than it ended: a sub-agent by the time it is recorded to have taken, else with its
///   last request; any other session with the last of its requests. With no such turn
///   the session is detached.
/// - Sessions that the same turn spawns and the same turn waits for are spawned as one,
///   the sub-agents among them and the others apart, when the first of them began. If
///   that was before the turn that spawns them had its answer, they begin beside it,
///   each as long after the turn began as it did in the recording; else each begins as
///   long after the turn's answer as it began after the first of them
///   (`timing/branch_orchestrator.py`, `on_credit_issued` and `_child_dispatch_offset_ms`).
///
/// Every other turn thinks for the time between the end of what it follows and its
/// start, as recorded and up to the cap. And every turn comes after the turns
/// [`comes_after`] gives it: among the recording's own session and the sessions beside
/// it, and among the sessions of each sub-agent.
fn turns(recorded: &Recorded, import: &Import, done: &mut Imported) -> Result<Vec<Turn>, Error> {
    let id = &recorded.id;
    let scope = recorded.hash_id_scope.as_deref().unwrap_or("local");
    if recorded.block_size == 0 || scope != "local" {
        let needs = "an import needs blocks of a size and block numbers of the trace's own";
        return Err(format!("{id}: {needs} (hash_id_scope local)").into());
    }
    // The earliest entry, which need not be the first; a sub-agent's requests are not
    // before its entry.
    let start = recorded.requests.iter().map(|entry| entry.t);
    let start = start.reduce(f64::min).unwrap_or(0.0);
    let mut imports = Imports {
        import,
        family: xxh3_64(id.as_bytes()),
        block: recorded.block_size,
        start,
        shared: HashSet::new(),
        done,
    };
    // The whole blocks of what a session declares to start with are the same in every
    // play of the recording: AgentX marks a play after them.
    let declared = |tool: usize, system: usize, first: &[u64]| -> Vec<u64> {
        let blocks = (tool + system) / recorded.block_size;
        first.iter().take(blocks).copied().collect()
    };
    let mut listed = Vec::new();
    for (index, entry) in recorded.requests.iter().enumerate() {
        match entry.kind.as_str() {
            "n" | "s" => listed.push(entry.listed(index, 0.0)),
            "subagent" => {}
            kind => return Err(format!("{id}: entry {index}: a {kind} entry").into()),
        }
    }
    let Split {
        mut own,
        sides,
        first_blocks,
    } = split(&listed);
    if sides.is_empty() {
        // AgentX leaves a recording in which it finds no session beside as it is recorded
        // (`weka_trace.py`).
        own.sort_by_key(|request| request.index);
    }
    let (tool, system) = (recorded.tool_tokens, recorded.system_tokens);
    imports.shared.extend(declared(tool, system, first_blocks));
    // The own session's turns by where their requests are in the recording.
    let mut recorded_at: Vec<(usize, usize)> = (own.iter().enumerate())
        .map(|(turn, request)| (request.index, turn))
        .collect();
    recorded_at.sort_unstable();
    // The turn that spawns what entry `entry` begins, at `began`: the last own turn listed
    // before the entry, of the turns up to which all had begun by then. A turn that began
    // later could come after a request of what it, or a turn after it, is to spawn, and
    // nothing could be sent.
    let spawner = |entry: usize, began: f64| {
        let begun = own.iter().position(|request| request.t > began);
        let begun = begun.unwrap_or(own.len());
        let before = recorded_at.iter().filter(|(index, _)| *index < entry);
        let before = before.filter(|(_, turn)| *turn < begun);
        before.map(|(_, turn)| *turn).max()
    };
    let waits = |entry: usize, ended: f64, spawner: usize| {
        let after = recorded_at.iter().filter(|(index, _)| *index > entry);
        let mut after = after.map(|(_, turn)| *turn);
        let first = after.find(|turn| own[*turn].t + EPSILON_S >= ended);
        first.filter(|turn| *turn > spawner)
    };

    let mut children: Vec<Child> = Vec::new();
    let mut agents: HashSet<&str> = HashSet::new();
    let entries = recorded.requests.iter().enumerate();
    for (index, entry) in entries.filter(|(_, entry)| entry.kind == "subagent") {
        let at = format!("{id}: entry {index}");
        // No own turn comes after a sub-agent's requests, which are ordered among its
        // own sessions: its entry's place alone says which turn spawns it.
        let spawner = spawner(index, f64::INFINITY);
        let Some(spawner) = spawner.filter(|_| !entry.requests.is_empty()) else {
            imports.done.subagents_left_out += 1;
            continue;
        };
        let agent = entry.agent_id.as_deref().unwrap_or_default();
        if agent.is_empty() || !agents.insert(agent) {
            return Err(format!("{at}: a sub-agent has a name of its own").into());
        }
        let mut inner = Vec::new();
        for (number, request) in entry.requests.iter().enumerate() {
            if !["n", "s"].contains(&request.kind.as_str()) {
                let odd = format!("{at}: a sub-agent's {} entry", request.kind);
                return Err(odd.into());
            }
            // A sub-agent's requests have the times of the recording, or, in older
            // recordings, times from its own start.
            let shift = match request.t + EPSILON_S < entry.t {
                true => entry.t,
                false => 0.0,
            };
            inner.push(request.listed(number, shift));
        }
        // It ended after the time it is recorded to have taken, else with the last of
        // its requests.
        let last = inner.iter().map(|request| request.end);
        let last = last.fold(entry.t, f64::max);
        let took = |ms: f64| match ms.is_finite() && ms > 0.0 {
            true => ms / 1000.0,
            false => 0.0,
        };
        let ended = entry.duration_ms.map_or(last, |ms| entry.t + took(ms));
        let joins = waits(index, ended, spawner);
        let inner = split(&inner);
        let (tool, system) = (entry.tool_tokens, entry.system_tokens);
        (imports.shared).extend(declared(tool, system, inner.first_blocks));
        let name = format!("{id}::sa:{agent}");
        let scope = agents.len();
        let beside = inner.sides.into_iter();
        let beside = beside.map(|(suffix, requests)| (format!("{name}:{suffix}"), requests));
        imports.done.side_sessions += beside.len();
        for (name, requests) in [(name.clone(), inner.own)].into_iter().chain(beside) {
            let entry_of = |request: Request<'_>| &entry.requests[request.index];
            children.push(Child {
                name,
                requests: (requests
                    .into_iter()
                    .map(|request| (request, entry_of(request))))
                .collect(),
                spawner,
                joins,
                agent: true,
                began: entry.t,
                ended,
                scope,
            });
        }
    }
    imports.done.side_sessions += sides.len();
    for (suffix, requests) in sides {
        let first = requests[0];
        let spawner = spawner(first.index, first.t).unwrap_or(0);
        let ended = requests.iter().map(|request| request.end);
        let ended = ended.fold(first.end, f64::max);
        let entry_of = |request: Request<'_>| &recorded.requests[request.index];
        children.push(Child {
            name: format!("{id}::{suffix}"),
            requests: (requests
                .into_iter()
                .map(|request| (request, entry_of(request))))
            .collect(),
            spawner,
            joins: waits(first.index, ended, spawner),
            agent: false,
            began: first.t,
            ended,
            scope: 0,
        });
    }
    // In the order they began.
    children.sort_by(|a, b| a.requests[0].0.t.total_cmp(&b.requests[0].0.t));
    // When the first began of those that are spawned as one, and when the last ended of
    // those a turn waits for.
    let mut began: HashMap<(bool, usize, Option<usize>), f64> = HashMap::new();
    let mut awaited = vec![f64::MIN; own.len()];
    for child in &children {
        let as_one = (child.agent, child.spawner, child.joins);
        let first = began.entry(as_one).or_insert(child.began);
        *first = first.min(child.began);
        if let Some(turn) = child.joins {
            awaited[turn] = awaited[turn].max(child.ended);
        }
    }

    // What each turn comes after. AgentX counts the times in milliseconds.
    let span = |request: &Request<'_>, entry: &Entry| {
        let began = request.t * 1000.0;
        let took = entry.api_time.filter(|took| took.is_finite());
        (
            began,
            began + took.map_or(0.0, |took| took.max(0.0) * 1000.0),
        )
    };
    let own_spans = own.iter();
    let own_spans = own_spans.map(|request| span(request, &recorded.requests[request.index]));
    let mut scopes: Vec<Vec<(&str, Spans)>> = vec![Vec::new(); agents.len() + 1];
    scopes[0].push((id.as_str(), own_spans.collect()));
    for child in &children {
        let spans = child.requests.iter();
        let spans = spans.map(|(request, entry)| span(request, entry));
        scopes[child.scope].push((child.name.as_str(), spans.collect()));
    }
    let mut after: HashMap<&str, Vec<Vec<(String, usize)>>> = HashMap::new();
    for scope in &scopes {
        let spans: Vec<Spans> = scope.iter().map(|(_, spans)| spans.clone()).collect();
        let named = |turns: Vec<(usize, usize)>| {
            let named = turns.into_iter();
            let mut named: Vec<(String, usize)> =
                (named.map(|(session, turn)| (scope[session].0.to_string(), turn))).collect();
            named.sort();
            named
        };
        for ((name, _), turns) in scope.iter().zip(comes_after(&spans)) {
            after.insert(name, turns.into_iter().map(named).collect());
        }
    }

    let mut turns: Vec<Turn> = Vec::new();
    for (number, request) in own.iter().enumerate() {
        let before = number.checked_sub(1).map(|before| own[before]);
        let entry = |request: Request<'_>| &recorded.requests[request.index];
        let mut turn = imports.turn(id, number, entry(*request), before.map(entry));
        turn.after = std::mem::take(&mut after.get_mut(id.as_str()).unwrap()[number]);
        // It follows the turn before it and the sessions it waits for.
        turn.think_ms =
            before.map(|before| imports.think(before.end.max(awaited[number]), request.t));
        turns.push(turn);
    }
    for child in &children {
        let spawner = own[child.spawner];
        let first_began = began[&(child.agent, child.spawner, child.joins)];
        let beside = first_began < spawner.end && spawner.t < spawner.end;
        let mut before: Option<(Request, &Entry)> = None;
        for (number, (request, entry)) in child.requests.iter().enumerate() {
            let prompt_before = before.map(|(_, entry)| entry);
            let mut turn = imports.turn(&child.name, number, entry, prompt_before);
            turn.at_ms = Some(Imports::ms(request.t - imports.start));
            turn.after = std::mem::take(&mut after.get_mut(child.name.as_str()).unwrap()[number]);
            let after = match before {
                Some((before, _)) => before.end,
                None if beside => spawner.t,
                None => first_began,
            };
            turn.think_ms = Some(imports.think(after, request.t));
            if before.is_none() {
                // It starts from nothing: what its first prompt has of its parent's is
                // in the blocks both name.
                turn.parent = Some(id.clone());
                turn.parent_turn = Some(child.spawner);
                turn.keep = Some(0);
                turn.beside = beside;
                turn.detached = child.joins.is_none();
                turn.join_turn = child.joins.filter(|turn| *turn != child.spawner + 1);
                let done = &mut *imports.done;
                done.beside += usize::from(beside);
                done.detached += usize::from(turn.detached);
                done.joined_later += usize::from(turn.join_turn.is_some());
            }
            turns.push(turn);
            before = Some((*request, *entry));
        }
    }
    Ok(turns)
}

/// The recordings of `input`: of a `.jsonl` file one a line, of any other file the JSON
/// values in it, of a directory those of its `.json` and `.jsonl` files in the order of
/// their names. Each is handed to `each`, which says whether to go on.
fn recordings(
    input: &Path,
    each: &mut dyn FnMut(Recorded) -> Result<bool, Error>,
) -> Result<(), Error> {
    let named =
        |path: &Path, error: String| -> Error { format!("{}: {error}", path.display()).into() };
    let mut files = vec![input.to_path_buf()];
    if input.is_dir() {
        let listed = fs::read_dir(input).map_err(|error| named(input, error.to_string()))?;
        files = listed.flatten().map(|entry| entry.path()).collect();
        let traces = |path: &PathBuf| {
            let extension = path.extension().and_then(|extension| extension.to_str());
            path.is_file() && matches!(extension, Some("json" | "jsonl"))
        };
        files.retain(traces);
        files.sort();
    }
    for path in &files {
        if path
            .extension()
            .is_none_or(|extension| extension != "jsonl")
        {
            let text = fs::read(path).map_err(|error| named(path, error.to_string()))?;
            for recorded in serde_json::Deserializer::from_slice(&text).into_iter::<Recorded>() {
                let recorded = recorded.map_err(|error| named(path, error.to_string()))?;
                if !each(recorded)? {
                    return Ok(());
                }
            }
            continue;
        }
        let file = File::open(path).map_err(|error| named(path, error.to_string()))?;
        let mut file = BufReader::with_capacity(1 << 20, file);
        let (mut line, mut number) = (Vec::new(), 0);
        loop {
            line.clear();
            number += 1;
            let read = file.read_until(b'\n', &mut line);
            if read.map_err(|error| named(path, error.to_string()))? == 0 {
                break;
            }
            if line.iter().all(u8::is_ascii_whitespace) {
                continue;
            }
            let recorded = serde_json::from_slice(&line)
                .map_err(|error| named(path, format!("line {number}: {error}")))?;
            if !each(recorded)? {
                return Ok(());
            }
        }
    }
    Ok(())
}

/// Imports the AgentX recordings of `input` as one trace, each recording a session
/// without a parent and its sub-agents.
pub fn agentx(input: &Path, import: &Import) -> Result<(Trace, Imported), Error> {
    let mut done = Imported::default();
    let mut all: Vec<Turn> = Vec::new();
    let mut ids: HashSet<String> = HashSet::new();
    recordings(input, &mut |recorded| {
        let requests = recorded.requests.iter();
        let longest = requests.flat_map(|entry| entry.requests.iter().chain([entry]));
        let longest = longest.map(Entry::context).max().unwrap_or(0);
        if import.max_context.is_some_and(|most| longest > most) {
            done.too_long += 1;
            return Ok(true);
        }
        if !ids.insert(recorded.id.clone()) {
            return Err(format!("{}: a second recording of this name", recorded.id).into());
        }
        all.extend(turns(&recorded, import, &mut done)?);
        done.traces += 1;
        Ok(import.limit.is_none_or(|limit| done.traces < limit))
    })?;
    let name = input.file_name().unwrap_or_default().to_string_lossy();
    let mut importer = json!({"format": "agentx", "input": name, "recordings": done.traces});
    if let Some(cap) = import.idle_gap_cap_s {
        importer["idle_gap_cap_s"] = json!(cap);
    }
    if let Some(most) = import.max_context {
        importer["max_context"] = json!(most);
    }
    let header = Header {
        trace: VERSION,
        vocab: import.vocab,
        source: json!({ "importer": importer }),
    };
    Ok((Trace::new(header, all)?, done))
}

/// `atomesh-mocker trace-import`: writes a recording as a trace for `replay`.
#[derive(Debug, Args)]
pub struct TraceImportArgs {
    #[command(subcommand)]
    pub format: Format,
}

#[derive(Debug, Subcommand)]
pub enum Format {
    /// The traces AgentX replays: a `traces.jsonl` of a cc-traces-weka dataset, a
    /// recording's JSON file, or a directory of them.
    Agentx(AgentxArgs),
}

#[derive(Debug, Args)]
pub struct AgentxArgs {
    /// The recordings: a .jsonl file with one a line, a .json file, or a directory of
    /// such files.
    #[arg(long)]
    pub input: PathBuf,

    /// The trace file to write; gzipped if it ends in `.gz`.
    #[arg(long)]
    pub out: PathBuf,

    /// Token ids are below this.
    #[arg(long, default_value_t = 32000)]
    pub vocab: u32,

    /// Seconds no think time exceeds; 0 keeps the recorded ones. 300 is what AgentX
    /// runs with (--trace-idle-gap-cap-seconds).
    #[arg(long, default_value_t = 300.0)]
    pub idle_gap_cap_s: f64,

    /// Leave out the recordings with a request whose prompt and answer exceed this many
    /// tokens, as AgentX does for the context window of the model it runs against.
    #[arg(long)]
    pub max_context: Option<usize>,

    /// Take the first so many recordings only.
    #[arg(long)]
    pub limit: Option<usize>,
}

pub fn command(args: TraceImportArgs) -> Result<(), Error> {
    let Format::Agentx(args) = args.format;
    let import = Import {
        vocab: args.vocab,
        idle_gap_cap_s: (args.idle_gap_cap_s > 0.0).then_some(args.idle_gap_cap_s),
        max_context: args.max_context,
        limit: args.limit,
    };
    let (trace, done) = agentx(&args.input, &import)?;
    trace.save(&args.out)?;
    println!(
        "trace={} sha256={} recordings={} too_long={} subagents_left_out={} gaps_capped={}",
        args.out.display(),
        trace.digest(),
        done.traces,
        done.too_long,
        done.subagents_left_out,
        done.gaps_capped
    );
    println!(
        "side_sessions={} beside={} joined_later={} detached={}",
        done.side_sessions, done.beside, done.joined_later, done.detached
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::{
        replay::{Pace, Replay},
        replay_tests::{play, span, to, Echo},
        trace::Context,
        trace_stat::stats,
    };

    /// A session `a` whose second request spawns two sub-agents, a session `b` whose
    /// prompts do not end with a block, and a recording `c` of requests that are not all
    /// its agent's own: in blocks of 4 tokens, so that every prompt can be stated by hand.
    const RECORDINGS: [&str; 3] = [
        r#"{"id":"a","models":["m"],"block_size":4,"hash_id_scope":"local","requests":[
            {"t":0.0,"type":"s","model":"m","in":8,"out":3,"hash_ids":[1,2],"api_time":2.0,"ttft":0.5},
            {"t":5.0,"type":"s","model":"m","in":16,"out":0,"hash_ids":[1,2,3,5],"api_time":1.0,"think_time":3.0},
            {"t":6.5,"type":"subagent","agent_id":"agent_1","subagent_type":"Explore","duration_ms":4000,
             "total_tokens":1,"tool_use_count":1,"status":"completed","models":["m"],"requests":[
                {"t":6.5,"type":"n","model":"m","in":8,"out":2,"hash_ids":[1,9],"api_time":1.0},
                {"t":9.0,"type":"n","model":"m","in":12,"out":2,"hash_ids":[1,9,10],"api_time":1.0}]},
            {"t":6.6,"type":"subagent","agent_id":"agent_2","subagent_type":"Explore","duration_ms":1000,
             "status":"completed","models":["m"],"requests":[
                {"t":6.6,"type":"n","model":"m","in":4,"out":1,"hash_ids":[20],"api_time":0.2}]},
            {"t":400.0,"type":"s","model":"m","in":12,"out":5,"hash_ids":[1,2,7],"api_time":1.0}]}"#,
        r#"{"id":"b","models":["m"],"block_size":4,"hash_id_scope":"local","requests":[
            {"t":10.0,"type":"n","model":"m","in":10,"out":1,"hash_ids":[1,2],"api_time":0.5},
            {"t":11.0,"type":"n","model":"m","in":7,"out":1,"hash_ids":[1,2],"api_time":0.5},
            {"t":12.0,"type":"n","model":"m","in":8,"out":1,"hash_ids":[1,2],"api_time":0.1}]}"#,
        r#"{"id":"c","models":["m","h"],"block_size":4,"hash_id_scope":"local","requests":[
            {"t":0.0,"type":"s","model":"m","in":8,"out":2,"hash_ids":[1,2],"api_time":2.0},
            {"t":1.0,"type":"n","model":"h","in":4,"out":1,"hash_ids":[30],"api_time":0.5},
            {"t":3.0,"type":"s","model":"m","in":12,"out":2,"hash_ids":[1,2,3],"api_time":1.0},
            {"t":4.5,"type":"s","model":"m","in":12,"out":2,"hash_ids":[1,2,8],"api_time":1.0},
            {"t":6.0,"type":"s","model":"m","in":16,"out":2,"hash_ids":[1,2,8,9],"api_time":3.0},
            {"t":7.0,"type":"s","model":"m","in":16,"out":2,"hash_ids":[1,2,3,4],"api_time":1.0},
            {"t":20.0,"type":"s","model":"m","in":20,"out":2,"hash_ids":[1,2,3,4,5],"api_time":1.0},
            {"t":20.5,"type":"subagent","agent_id":"w","duration_ms":3000,"status":"completed","requests":[
                {"t":20.5,"type":"n","model":"m","in":8,"out":1,"hash_ids":[40,41],"api_time":1.0},
                {"t":21.0,"type":"n","model":"h","in":4,"out":1,"hash_ids":[50],"api_time":0.5},
                {"t":22.0,"type":"n","model":"m","in":12,"out":1,"hash_ids":[40,41,42],"api_time":1.0}]}]}"#,
    ];

    /// The recordings as a `.jsonl` file, one a line, and as a directory with a file each.
    fn written(name: &str) -> (PathBuf, PathBuf) {
        let dir =
            std::env::temp_dir().join(format!("atomesh-import-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("each")).unwrap();
        let line = |recording: &&str| recording.replace('\n', " ");
        let lines: Vec<String> = RECORDINGS.iter().map(line).collect();
        fs::write(dir.join("traces.jsonl"), lines.join("\n") + "\n").unwrap();
        for (name, recording) in ["a.json", "b.json", "c.json"].iter().zip(RECORDINGS) {
            fs::write(dir.join("each").join(name), recording).unwrap();
        }
        (dir.join("traces.jsonl"), dir.join("each"))
    }

    fn runs(family: &str, first: u64, count: usize, tokens: usize) -> Tokens {
        Tokens::Runs {
            seed: xxh3_64(family.as_bytes()),
            first,
            count,
            tokens,
        }
    }

    /// Block `number` of recording `family`: the 4 tokens that stand for it.
    fn block(family: &str, number: u64) -> Vec<u32> {
        let mut ids = Vec::new();
        runs(family, number, 1, 4).append_to(&mut ids, 32000);
        ids
    }

    /// A recording's own requests are a session, its sub-agents sessions that the request
    /// before them spawns and that start from nothing; a turn keeps the whole blocks its
    /// prompt and the one before start with, never the answer, and thinks for the time
    /// between the end of what it follows and its start, up to the cap. Sub-agents that
    /// one turn spawns and one turn waits for begin with the turn's answer, each as long
    /// after it as it began after the first of them.
    #[test]
    fn a_recording_is_imported_turn_by_turn() {
        let (file, _) = written("turns");
        let first_two = Import {
            limit: Some(2),
            ..Default::default()
        };
        let (trace, done) = agentx(&file, &first_two).unwrap();
        let expected = Imported {
            traces: 2,
            gaps_capped: 1,
            ..Default::default()
        };
        assert_eq!(done, expected);
        let turn =
            |session: &str, turn: usize, at_ms, think_ms, keep, append, output_tokens| Turn {
                session: session.into(),
                turn,
                at_ms: Some(at_ms),
                think_ms,
                keep,
                append,
                output_tokens,
                ..Default::default()
            };
        let spawned = |turn: Turn| Turn {
            parent: Some("a".into()),
            parent_turn: Some(1),
            ..turn
        };
        let (first, second) = ("a::sa:agent_1", "a::sa:agent_2");
        let a = |first, count| runs("a", first, count, 4);
        let sessions = [
            vec![
                turn("a", 0, 0, None, None, vec![a(1, 2)], 3),
                // 3 s after the first answer; blocks 3 and 5 are not one range; an
                // answer of no tokens is asked for as one.
                turn("a", 1, 5000, Some(3000), Some(8), vec![a(3, 1), a(5, 1)], 1),
                // 389.5 s after the sub-agent that took 4 s from 6.5 s: cut to the cap.
                turn("a", 2, 400_000, Some(300_000), Some(8), vec![a(7, 1)], 5),
            ],
            vec![
                // The first of the two that its parent's request spawns: with its answer.
                spawned(turn(
                    first,
                    0,
                    6500,
                    Some(0),
                    Some(0),
                    vec![a(1, 1), a(9, 1)],
                    2,
                )),
                turn(first, 1, 9000, Some(1500), Some(8), vec![a(10, 1)], 2),
            ],
            // It began a tenth of a second after the first.
            vec![spawned(turn(
                second,
                0,
                6600,
                Some(100),
                Some(0),
                vec![a(20, 1)],
                1,
            ))],
            vec![
                // Ten tokens of two blocks: two more of the request's own.
                turn(
                    "b",
                    0,
                    0,
                    None,
                    None,
                    vec![
                        runs("b", 1, 2, 4),
                        Tokens::Run {
                            seed: xxh3_64(b"b.0") ^ xxh3_64(b"b"),
                            tokens: 2,
                        },
                    ],
                    1,
                ),
                // Seven tokens: the first block whole, three tokens of the second.
                turn(
                    "b",
                    1,
                    1000,
                    Some(500),
                    Some(4),
                    vec![runs("b", 2, 1, 3)],
                    1,
                ),
                // Of the seven before it, the one whole block is kept.
                turn(
                    "b",
                    2,
                    2000,
                    Some(500),
                    Some(4),
                    vec![runs("b", 2, 1, 4)],
                    1,
                ),
            ],
        ];
        let imported: Vec<&Vec<Turn>> = trace
            .sessions
            .iter()
            .map(|session| &session.turns)
            .collect();
        assert_eq!(imported, sessions.iter().collect::<Vec<_>>());
        assert_eq!(trace.sessions[0].spawns, [vec![], vec![1, 2], vec![]]);

        // The prompts, as a replay builds them, with an answer after each.
        let prompts = |session: usize| {
            let mut context = Context::default();
            let mut prompts = Vec::new();
            for turn in &trace.sessions[session].turns {
                prompts.push(context.prompt(turn, 32000).to_vec());
                context.answered(&vec![31999; turn.output_tokens]);
            }
            prompts
        };
        let blocks = |family: &str, numbers: &[u64]| -> Vec<u32> {
            let blocks = numbers.iter().map(|number| block(family, *number));
            blocks.flatten().collect()
        };
        assert_eq!(
            prompts(0),
            [
                blocks("a", &[1, 2]),
                blocks("a", &[1, 2, 3, 5]),
                blocks("a", &[1, 2, 7])
            ]
        );
        assert_eq!(prompts(1), [blocks("a", &[1, 9]), blocks("a", &[1, 9, 10])]);
        assert_eq!(prompts(2), [blocks("a", &[20])]);
        let b = prompts(3);
        assert_eq!((b[0].len(), &b[0][..8]), (10, &blocks("b", &[1, 2])[..]));
        assert_eq!((&b[1][..], &b[2][..]), (&b[0][..7], &b[0][..8]));
        // A block number means a block of its own recording.
        assert_ne!(block("a", 1), block("b", 1));

        // The prompt tokens are the recording's, and a cache without a bound reuses: of
        // `a` 8 + 8 of its own later prompts and 4 + 8 of the first sub-agent's, of `b`
        // the first block twice (the last token of a prompt is not counted).
        let counted = stats(&trace, 4);
        assert_eq!((counted.sessions, counted.subagents), (4, 2));
        assert_eq!((counted.turns, counted.subagent_turns), (9, 3));
        assert_eq!((counted.prompt_tokens, counted.reused_tokens), (85, 36));
        assert_eq!(
            (counted.subagent_prompt_tokens, counted.output_tokens),
            (24, 17)
        );
    }

    /// The requests of a recording that are not its agent's own conversation are sessions
    /// beside it, as AgentX makes them and by its names: a call to another model, an
    /// agent on a fork of the context, a call that a sub-agent makes. The last turn
    /// recorded before such a session spawns it, beside itself if the session began
    /// before the turn had its answer; the first turn recorded after it that began no
    /// earlier than it ended waits for it, and if there is no such turn, none does. A turn
    /// comes after the last request of each other session that had ended when it began.
    #[test]
    fn the_requests_of_a_recording_are_split_into_the_sessions_agentx_makes() {
        let (file, _) = written("split");
        let (trace, done) = agentx(&file, &Import::default()).unwrap();
        let expected = Imported {
            traces: 3,
            gaps_capped: 1,
            side_sessions: 3,
            beside: 3,
            joined_later: 1,
            detached: 2,
            ..Default::default()
        };
        assert_eq!(done, expected);
        let c = |first, count| runs("c", first, count, 4);
        let turn =
            |session: &str, turn: usize, at_ms, think_ms, keep, append, output_tokens| Turn {
                session: session.into(),
                turn,
                at_ms: Some(at_ms),
                think_ms: Some(think_ms),
                keep: Some(keep),
                append,
                output_tokens,
                ..Default::default()
            };
        let spawned = |parent_turn: usize, turn: Turn| Turn {
            parent: Some("c".into()),
            parent_turn: Some(parent_turn),
            ..turn
        };
        let after = |session: &str, of: usize, turn: Turn| Turn {
            after: vec![(session.to_string(), of)],
            ..turn
        };
        let (side, agent) = ("c::aux:000", "c::fa:001");
        let (sub, sub_side) = ("c::sa:w", "c::sa:w:aux:000");
        let first = Turn {
            think_ms: None,
            keep: None,
            ..turn("c", 0, 0, 0, 0, vec![c(1, 2)], 2)
        };
        let sessions = [
            vec![
                first,
                // A second after the first answer, which came after that of the call
                // beside it.
                after(side, 0, turn("c", 1, 3000, 1000, 8, vec![c(3, 1)], 2)),
                // Three seconds after the second answer: the agent on the fork is not
                // waited for, but its first request had ended, and the call before that
                // one began.
                after(agent, 0, turn("c", 2, 7000, 3000, 12, vec![c(4, 1)], 2)),
                // Eleven seconds after that agent ended, which was after the third answer.
                after(agent, 1, turn("c", 3, 20_000, 11_000, 16, vec![c(5, 1)], 2)),
            ],
            // A call to another model, a second after the first request began and before
            // its answer: the next turn waits for it, as for any session that says nothing.
            vec![Turn {
                beside: true,
                ..spawned(0, turn(side, 0, 1000, 1000, 0, vec![c(30, 1)], 1))
            }],
            // Two requests on a fork of the second prompt, which was extended after them:
            // an agent. It ended after the third turn began, so the fourth waits for it.
            // Both its requests began after the second of the recording's own had ended
            // and before the third had.
            vec![
                Turn {
                    join_turn: Some(3),
                    ..spawned(
                        1,
                        after(
                            "c",
                            1,
                            turn(agent, 0, 4500, 0, 0, vec![c(1, 2), c(8, 1)], 2),
                        ),
                    )
                },
                after("c", 1, turn(agent, 1, 6000, 500, 12, vec![c(9, 1)], 2)),
            ],
            // A sub-agent that began half a second after the last turn did, before its
            // answer, and the call the sub-agent made half a second later: sessions of
            // the recording's own session both, with no turn left to wait for them. They
            // are ordered among themselves only: the sub-agent's second request comes
            // after its call.
            vec![
                Turn {
                    beside: true,
                    detached: true,
                    ..spawned(3, turn(sub, 0, 20_500, 500, 0, vec![c(40, 2)], 1))
                },
                after(sub_side, 0, turn(sub, 1, 22_000, 500, 8, vec![c(42, 1)], 1)),
            ],
            vec![Turn {
                beside: true,
                detached: true,
                ..spawned(3, turn(sub_side, 0, 21_000, 1000, 0, vec![c(50, 1)], 1))
            }],
        ];
        let imported: Vec<&Vec<Turn>> = (trace.sessions[4..].iter())
            .map(|session| &session.turns)
            .collect();
        assert_eq!(imported, sessions.iter().collect::<Vec<_>>());
        assert_eq!(
            trace.sessions[4].spawns,
            [vec![5], vec![6], vec![], vec![7, 8]]
        );
        let waited = |session: usize| {
            let session = &trace.sessions[session];
            (session.beside, session.joins)
        };
        assert_eq!(
            [5, 6, 7, 8].map(waited),
            [
                (true, Some(1)),
                (false, Some(3)),
                (true, None),
                (true, None)
            ]
        );
        // The prompts are the recording's, whichever session a request is of. Of the 112
        // tokens of `c` a cache without a bound reuses what each later prompt of a
        // session keeps of the one before, and of the agent's first prompt the two
        // blocks it has of its parent's.
        let first_two = Import {
            limit: Some(2),
            ..Default::default()
        };
        let (all, before) = (
            stats(&trace, 4),
            stats(&agentx(&file, &first_two).unwrap().0, 4),
        );
        assert_eq!(
            (all.sessions - before.sessions, all.turns - before.turns),
            (5, 10)
        );
        assert_eq!(all.prompt_tokens - before.prompt_tokens, 112);
        let kept = (8 + 12 + 16) + 12 + 8;
        assert_eq!(all.reused_tokens - before.reused_tokens, kept + 8);
    }

    /// What decides the sessions of a recording at their edges. A request that goes on
    /// with the prompt before it but is sent to another model is a session of its own.
    /// Sub-agents that one turn spawns and one turn waits for begin beside the turn if
    /// the first of them began before its answer, each as long after the turn was sent
    /// as in the recording; one that began the moment the turn was answered does not. A
    /// turn that began the moment a session ended waits for it.
    #[test]
    fn the_edges_of_a_recordings_sessions_are_agentxs() {
        let agent = |name: &str, t: f64, took: u64, block: u64| {
            format!(
                r#"{{"t":{t},"type":"subagent","agent_id":"{name}","duration_ms":{took},"requests":[
                {{"t":{t},"type":"n","model":"m","in":4,"out":1,"hash_ids":[{block}],"api_time":0.5}}]}}"#
            )
        };
        let request = |t: f64, model: &str, blocks: &[u64], took: f64| {
            format!(
                r#"{{"t":{t},"type":"n","model":"{model}","in":{},"out":1,"hash_ids":{blocks:?},"api_time":{took}}}"#,
                4 * blocks.len()
            )
        };
        let entries = [
            request(0.0, "m", &[1, 2], 2.0),
            agent("x", 1.5, 1000, 60),
            agent("y", 2.5, 1000, 61),
            request(3.0, "h", &[1, 2, 3], 1.0),
            request(10.0, "m", &[1, 2, 4], 1.0),
            agent("w", 11.0, 4000, 62),
            request(15.0, "m", &[1, 2, 4, 5], 1.0),
        ];
        let recording = format!(
            r#"{{"id":"d","block_size":4,"hash_id_scope":"local","requests":[{}]}}"#,
            entries.join(",")
        );
        let (file, _) = written("edges");
        let path = file.with_file_name("d.json");
        fs::write(&path, recording).unwrap();
        let (trace, _) = agentx(&path, &Import::default()).unwrap();
        let told = |session: &crate::trace::Session| {
            let first = &session.turns[0];
            let waits = (first.detached, first.join_turn);
            (
                session.id.clone(),
                first.parent_turn,
                first.beside,
                waits,
                first.think_ms,
            )
        };
        let told: Vec<_> = trace.sessions.iter().map(told).collect();
        let session = |id: &str, parent_turn, beside, think_ms| {
            (id.to_string(), parent_turn, beside, (false, None), think_ms)
        };
        let expected = [
            session("d", None, false, None),
            session("d::sa:x", Some(0), true, Some(1500)),
            session("d::sa:y", Some(0), true, Some(2500)),
            session("d::aux:000", Some(0), false, Some(0)),
            session("d::sa:w", Some(1), false, Some(0)),
        ];
        assert_eq!(told, expected);
        // The second turn thinks from the end of the call to the other model, the last
        // of what it waits for; the third from the end of the sub-agent it began with.
        let own = &trace.sessions[0].turns;
        let thinks: Vec<Option<u64>> = own.iter().map(|turn| turn.think_ms).collect();
        assert_eq!(thinks, [None, Some(6000), Some(0)]);

        // A recording without a session beside its own is imported as it is recorded,
        // whatever the times of its requests say.
        let entries = [
            request(0.0, "m", &[1], 1.0),
            request(5.0, "m", &[1, 2], 1.0),
            request(3.0, "m", &[1, 2, 3], 1.0),
        ];
        let recording = format!(
            r#"{{"id":"e","block_size":4,"hash_id_scope":"local","requests":[{}]}}"#,
            entries.join(",")
        );
        fs::write(&path, recording).unwrap();
        let (trace, _) = agentx(&path, &Import::default()).unwrap();
        let times = |turn: &Turn| (turn.at_ms, turn.think_ms, turn.keep);
        let own: Vec<_> = trace.sessions[0].turns.iter().map(times).collect();
        let expected = [
            (Some(0), None, None),
            (Some(5000), Some(4000), Some(4)),
            (Some(3000), Some(0), Some(8)),
        ];
        assert_eq!((trace.sessions.len(), &own[..]), (1, &expected[..]));
        // The times count from the earliest request, which need not be the first.
        let late = [
            request(2.0, "m", &[1], 1.0),
            request(1.0, "m", &[1, 2], 1.0),
        ];
        let recording = format!(
            r#"{{"id":"e","block_size":4,"hash_id_scope":"local","requests":[{}]}}"#,
            late.join(",")
        );
        fs::write(&path, recording).unwrap();
        let (trace, _) = agentx(&path, &Import::default()).unwrap();
        let at: Vec<_> = (trace.sessions[0].turns.iter().map(|turn| turn.at_ms)).collect();
        assert_eq!(at, [Some(1000), Some(0)]);
        // With a session beside it the recording's own is its chain as AgentX finds it,
        // by the times: the third request, then the second, which shares less with it.
        let entries = [&entries[..], &[request(7.0, "h", &[70], 1.0)]].concat();
        let recording = format!(
            r#"{{"id":"e","block_size":4,"hash_id_scope":"local","requests":[{}]}}"#,
            entries.join(",")
        );
        fs::write(&path, recording).unwrap();
        let (trace, _) = agentx(&path, &Import::default()).unwrap();
        let own: Vec<_> = trace.sessions[0].turns.iter().map(times).collect();
        let expected = [
            (Some(0), None, None),
            (Some(3000), Some(2000), Some(4)),
            (Some(5000), Some(1000), Some(8)),
        ];
        assert_eq!((trace.sessions.len(), &own[..]), (2, &expected[..]));
    }

    /// A session beside the recording's own is spawned by a turn that began before it,
    /// wherever the recording lists its requests: here the request of the side session
    /// is listed last and was made, and answered, between the two own requests. Spawned
    /// by the own turn listed before it, the second, it would begin with a turn that
    /// comes after it, and no trace could be made of the input.
    #[test]
    fn a_session_beside_is_spawned_by_a_turn_that_began_before_it() {
        let recording = r#"{"id":"f","block_size":4,"hash_id_scope":"local","requests":[
            {"t":0,"type":"n","model":"m","in":8,"out":1,"hash_ids":[1,2],"api_time":1},
            {"t":5,"type":"n","model":"m","in":12,"out":1,"hash_ids":[1,2,3],"api_time":1},
            {"t":1.5,"type":"n","model":"m","in":8,"out":1,"hash_ids":[1,9],"api_time":1}]}"#;
        let (file, _) = written("unordered");
        let path = file.with_file_name("f.json");
        fs::write(&path, recording).unwrap();
        let (trace, done) = agentx(&path, &Import::default()).unwrap();
        let ids: Vec<&str> = (trace.sessions.iter().map(|session| session.id.as_str())).collect();
        assert_eq!((ids, done.side_sessions), (vec!["f", "f::aux:000"], 1));
        let side = &trace.sessions[1].turns[0];
        assert_eq!((side.parent_turn, side.at_ms), (Some(0), Some(1500)));
        // The second own turn began when the side session's request had ended.
        let after = &trace.sessions[0].turns[1].after;
        assert_eq!(after, &[("f::aux:000".to_string(), 0)]);
        // With the other recordings in one input, all are imported.
        let all = RECORDINGS.map(|recording| recording.replace('\n', " "));
        let both = format!("{}\n{}\n", all.join("\n"), recording.replace('\n', " "));
        let path = file.with_file_name("all.jsonl");
        fs::write(&path, both).unwrap();
        let (_, done) = agentx(&path, &Import::default()).unwrap();
        assert_eq!(done.traces, 4);
    }

    /// A replay sends an import as AgentX sends the recording: every request under the
    /// session AgentX gives it, a session beside the recording's own with that one as
    /// its parent, and no request before those it comes after have their answers.
    #[tokio::test]
    async fn an_import_is_sent_under_the_sessions_agentx_sends() {
        let (file, _) = written("sent");
        let (trace, _) = agentx(&file, &Import::default()).unwrap();
        let echo = Echo {
            gap: Duration::from_millis(20),
            ..Default::default()
        };
        let url = echo.start().await;
        // 200 times as fast: the longest think time, 300 s, is a second and a half.
        let fast = Replay {
            speedup: 200.0,
            ..to(&url, Pace::Closed { lanes: 3 })
        };
        let (requests, summary) = play(&trace, fast).await;
        assert_eq!((summary.sent, summary.failed, summary.unsent), (19, 0, 0));
        let mut sessions: Vec<(String, Option<String>)> = Vec::new();
        for (headers, _) in echo.seen.lock().unwrap().iter() {
            let header = |name: &str| {
                let value = headers.get(name);
                value.map(|value| value.to_str().unwrap().to_string())
            };
            let session = header("x-session-id").unwrap();
            assert_eq!(header("x-dynamo-session-id").as_ref(), Some(&session));
            sessions.push((session, header("x-dynamo-parent-session-id")));
        }
        sessions.sort();
        sessions.dedup();
        let expected = [
            ("a", None),
            ("a::sa:agent_1", Some("a")),
            ("a::sa:agent_2", Some("a")),
            ("b", None),
            ("c", None),
            ("c::aux:000", Some("c")),
            ("c::fa:001", Some("c")),
            ("c::sa:w", Some("c")),
            ("c::sa:w:aux:000", Some("c")),
        ];
        let expected =
            expected.map(|(session, parent)| (session.to_string(), parent.map(String::from)));
        assert_eq!(sessions, expected);
        let mut ordered = 0;
        for session in &trace.sessions {
            for (index, turn) in session.turns.iter().enumerate() {
                let began = span(&requests, &format!("{}.{index}", session.id)).0;
                for (other, before) in &turn.after {
                    let ended = span(&requests, &format!("{other}.{before}")).1;
                    assert!(
                        began >= ended - 2.0,
                        "{}.{index} {began} {other}.{before} {ended}",
                        session.id
                    );
                    ordered += 1;
                }
            }
        }
        assert_eq!(ordered, 6);
    }

    /// A turn comes after the last request of every other session that had ended when
    /// it began, but for those that had ended when another such request began; a request
    /// that ended the moment the turn began counts, one that began with it does not.
    #[test]
    fn a_turn_comes_after_what_had_ended_in_other_sessions_when_it_began() {
        // Three sessions; the times in milliseconds.
        let sessions = vec![
            vec![(0.0, 10.0), (40.0, 50.0), (90.0, 95.0)],
            vec![(12.0, 20.0), (20.0, 60.0)],
            vec![(15.0, 18.0), (95.0, 95.0)],
        ];
        let after = comes_after(&sessions);
        let expected = vec![
            // The second began when one request of each other session had ended, which
            // ran beside each other: after both. The third began after the last of the
            // second session, which began when the one of the third had ended: after
            // that one alone.
            vec![vec![], vec![(1, 0), (2, 0)], vec![(1, 1)]],
            // Its second began the moment its first ended, after the one of the third
            // session, which began when the first of the first had ended.
            vec![vec![(0, 0)], vec![(2, 0)]],
            // The last began the moment the third request of the first session ended:
            // after it, and not after the request that ended at 60, before that one began.
            vec![vec![(0, 0)], vec![(0, 2)]],
        ];
        assert_eq!(after, expected);
        // Of two requests of a session that ended together, the turn comes after the
        // one that began later, and of two that began together too after the later turn;
        // a request that began with the turn is not one it comes after.
        let together = |turns: &[(f64, f64)]| {
            let sessions = vec![vec![(50.0, 50.0)], turns.to_vec()];
            comes_after(&sessions)[0][0].clone()
        };
        assert_eq!(
            together(&[(0.0, 20.0), (5.0, 20.0), (50.0, 50.0)]),
            [(1, 1)]
        );
        assert_eq!(together(&[(5.0, 20.0), (0.0, 20.0)]), [(1, 0)]);
        assert_eq!(together(&[(0.0, 20.0), (0.0, 20.0)]), [(1, 1)]);
    }

    /// The blocks of the tool definitions and the system prompt that a recording, or a
    /// sub-agent of it, says its prompts start with are shared by every play of the
    /// import; the rest of a prompt is a play's own.
    #[test]
    fn what_a_recording_declares_to_start_with_is_shared_by_all_plays() {
        // Nine declared tokens are two whole blocks of 4; the sub-agent declares one.
        let declared = r#"{"id":"p","block_size":4,"hash_id_scope":"local","tool_tokens":4,
            "system_tokens":5,"requests":[
            {"t":0,"type":"n","in":16,"out":1,"hash_ids":[1,2,3,4],"api_time":1},
            {"t":2,"type":"subagent","agent_id":"s","system_tokens":4,"requests":[
                {"t":2,"type":"n","in":8,"out":1,"hash_ids":[30,8],"api_time":1}]},
            {"t":5,"type":"n","in":12,"out":1,"hash_ids":[1,2,9],"api_time":1}]}"#;
        let (file, _) = written("declared");
        let path = file.with_file_name("declared.json");
        fs::write(&path, declared).unwrap();
        let (trace, _) = agentx(&path, &Import::default()).unwrap();
        let shared = |first: u64, count: usize| Tokens::Shared {
            shared: Box::new(runs("p", first, count, 4)),
        };
        let appended: Vec<&Vec<Tokens>> = (trace.sessions.iter())
            .flat_map(|session| session.turns.iter().map(|turn| &turn.append))
            .collect();
        let expected = [
            vec![shared(1, 2), runs("p", 3, 2, 4)],
            vec![runs("p", 9, 1, 4)],
            vec![shared(30, 1), runs("p", 8, 1, 4)],
        ];
        assert_eq!(appended, expected.iter().collect::<Vec<_>>());
        // Two plays have the declared blocks in common and nothing after them.
        let first = |salt: u64| {
            let mut context = Context::of_play(salt);
            context.prompt(&trace.sessions[0].turns[0], 32000).to_vec()
        };
        let (one, other) = (first(1), first(2));
        assert_eq!((one.len(), &one[..8]), (16, &other[..8]));
        assert_ne!(one[8..], other[8..]);
        // A recording that declares nothing has nothing its plays share.
        let (trace, _) = agentx(&file, &Import::default()).unwrap();
        let marked = |tokens: &Tokens| matches!(tokens, Tokens::Shared { .. });
        let turns = trace.sessions.iter().flat_map(|session| &session.turns);
        assert!(!turns.flat_map(|turn| &turn.append).any(marked));
    }

    /// The import is a trace as the loader reads one, the same bytes every time, from a
    /// file of lines as from a directory of files.
    #[test]
    fn an_import_is_a_trace_and_the_same_every_time() {
        let (file, dir) = written("same");
        let (trace, _) = agentx(&file, &Import::default()).unwrap();
        assert_eq!(Trace::from_jsonl(&trace.to_jsonl()).unwrap(), trace);
        let header = trace.to_jsonl().lines().next().unwrap().to_string();
        assert_eq!(
            header,
            r#"{"trace":1,"vocab":32000,"source":{"importer":{"format":"agentx","input":"traces.jsonl","recordings":3,"idle_gap_cap_s":300.0}}}"#
        );
        assert_eq!(
            trace.digest(),
            "361f2217dd8c546d92ee998a3bad3755f07595296cc8f6e58655a42fdeecf077"
        );
        assert_eq!(agentx(&file, &Import::default()).unwrap().0, trace);
        let (each, done) = agentx(&dir, &Import::default()).unwrap();
        assert_eq!((each.sessions, done.traces), (trace.sessions.clone(), 3));
        let out = file.with_file_name("import.jsonl.gz");
        trace.save(&out).unwrap();
        assert_eq!(Trace::load(&out).unwrap(), trace);
    }

    /// What an import leaves out, and what it refuses.
    #[test]
    fn an_import_takes_what_it_is_told_and_refuses_what_it_cannot_state() {
        let (file, _) = written("told");
        let import = |change: fn(&mut Import)| {
            let mut import = Import::default();
            change(&mut import);
            agentx(&file, &import).unwrap()
        };
        // Without a cap the recorded gap stays.
        let (trace, done) = import(|import| import.idle_gap_cap_s = None);
        assert_eq!(
            (trace.sessions[0].turns[2].think_ms, done.gaps_capped),
            (Some(389_500), 0)
        );
        // `a` asks for 16 + 1 tokens of context at most, `b` for 11, `c` for 22.
        let (trace, done) = import(|import| import.max_context = Some(16));
        assert_eq!(
            (trace.sessions[0].id.as_str(), done.traces, done.too_long),
            ("b", 1, 2)
        );
        let (trace, done) = import(|import| import.limit = Some(1));
        assert_eq!(
            (trace.roots().len(), trace.sessions.len(), done.traces),
            (1, 3, 1)
        );
        let (trace, _) = import(|import| import.vocab = 7);
        assert_eq!(trace.header.vocab, 7);

        let refused = |name: &str, recording: &str| {
            let path = file.with_file_name(name);
            fs::write(&path, recording).unwrap();
            agentx(&path, &Import::default()).unwrap_err().to_string()
        };
        let one = |entries: &str| {
            format!(r#"{{"id":"c","block_size":4,"hash_id_scope":"local","requests":[{entries}]}}"#)
        };
        let request = r#"{"t":0,"type":"n","in":4,"out":1,"hash_ids":[1]}"#;
        let agent = |name: &str| {
            format!(r#"{{"t":1,"type":"subagent","agent_id":"{name}","requests":[{request}]}}"#)
        };
        let twice = one(&[request, &agent("x"), &agent("x")].join(","));
        assert!(refused("twice.json", &twice).contains("c: entry 2: a sub-agent has a name"));
        let odd = one(r#"{"t":0,"type":"tool"}"#);
        assert!(refused("odd.json", &odd).contains("c: entry 0: a tool entry"));
        let global = one(request).replace("local", "global");
        assert!(refused("global.json", &global).contains("hash_id_scope local"));
        let both = format!("{}\n{}\n", one(request), one(request));
        assert!(refused("both.jsonl", &both).contains("c: a second recording"));
        assert!(refused("cut.jsonl", "{\"id\":\"c\"\n").contains("cut.jsonl: line 1:"));
        // A sub-agent's requests may have times from its own start: 0.5 s after 3 s,
        // when the sub-agent began, and with no turn after it that could wait.
        let own = r#"{"t":3,"type":"subagent","agent_id":"x","requests":[
            {"t":0.5,"type":"n","in":4,"out":1,"hash_ids":[2],"api_time":0.25}]}"#;
        let timed = one(&[&request.replace("]}", r#"],"api_time":1}"#), own].join(","));
        let path = file.with_file_name("own.json");
        fs::write(&path, timed).unwrap();
        let (trace, _) = agentx(&path, &Import::default()).unwrap();
        let spawned = &trace.sessions[1].turns[0];
        assert_eq!((spawned.at_ms, spawned.think_ms), (Some(3500), Some(500)));
        assert!(spawned.detached && !spawned.beside);
        // A sub-agent before the session's first request, or without one, is left out.
        let early = one(&[
            &agent("x"),
            request,
            r#"{"t":2,"type":"subagent","agent_id":"y"}"#,
        ]
        .join(","));
        let path = file.with_file_name("early.json");
        fs::write(&path, early).unwrap();
        let (trace, done) = agentx(&path, &Import::default()).unwrap();
        assert_eq!((trace.sessions.len(), done.subagents_left_out), (1, 2));
    }
}
