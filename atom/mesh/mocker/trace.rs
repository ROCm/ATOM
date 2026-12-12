// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! The trace a replay plays: a workload as sessions and their turns, naming neither a
//! router nor an engine. `README.md` ("Trace format") states it for other tools.
//!
//! A trace is JSON lines: a [`Header`], then one [`Turn`] per line, the turns of a session
//! in order and a sub-agent session after the session that spawns it. A turn does not
//! repeat its session's context. Its prompt is the first `keep` tokens of the context it
//! starts from, followed by what it appends, and that context is the prompt of the turn
//! before it with the answer that turn got: of the session's own last turn, or, for the
//! first turn of a sub-agent, of the turn of its parent that spawns it.
//!
//! A session that a turn spawns begins when that turn is answered, or, if it says that it
//! runs beside the turn, when the turn is sent. The parent's next turn waits for it to
//! end, or a later turn that the session names, or none: a session is played to its end
//! with the sessions it spawned, whether a turn of its waits for them or not. And a turn
//! can name turns of other sessions of its tree that it comes after: it does not leave
//! before they have their answers, which keeps the order of a recording among sessions
//! that run beside each other.

use std::{
    collections::{HashMap, VecDeque},
    fs::File,
    io::{Read, Write},
    path::Path,
};

use flate2::{read::MultiGzDecoder, write::GzEncoder, Compression};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

type Error = Box<dyn std::error::Error + Send + Sync>;

/// The version of the format this module reads and writes.
pub const VERSION: u32 = 1;

/// The first line of a trace.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Header {
    /// The format's version.
    pub trace: u32,
    /// The token ids of a [`Tokens::Run`] are below this.
    pub vocab: u32,
    /// What made the trace: a generator's parameters with its seed, or an importer's source.
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub source: Value,
}

/// Tokens a turn appends to its context.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged, deny_unknown_fields)]
pub enum Tokens {
    /// The ids themselves.
    Ids(Vec<u32>),
    /// `count` runs of `tokens` ids each: the runs `first`, `first + 1`, and so on of the
    /// family `seed`. A run of a family is the same wherever it stands, so the blocks of
    /// a recording, which knows each by a number and not by its text, are ranges of one.
    Runs {
        seed: u64,
        first: u64,
        count: usize,
        tokens: usize,
    },
    /// `tokens` ids drawn from `seed`: the same seed gives the same ids, so two prompts
    /// share a prefix by starting with the same run.
    Run { seed: u64, tokens: usize },
    /// A part that is the same in every play of the trace, as a system prompt is: a
    /// replay that plays a session again gives every other run ids of the play's own
    /// (see [`Context::of_play`]).
    Shared { shared: Box<Tokens> },
}

impl Tokens {
    pub fn len(&self) -> usize {
        match self {
            Self::Ids(ids) => ids.len(),
            Self::Runs { count, tokens, .. } => count * tokens,
            Self::Run { tokens, .. } => *tokens,
            Self::Shared { shared } => shared.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Appends the tokens to `context`. The ids of a run are a splitmix64 sequence from
    /// its seed, each taken modulo `vocab`; a run of a family has the seed [`member`]
    /// gives it.
    pub fn append_to(&self, context: &mut Vec<u32>, vocab: u32) {
        self.append_salted(context, vocab, 0);
    }

    /// Appends the tokens as a play of `salt` has them: a run starts from its seed XOR
    /// the salt, unless it is shared. Salt 0 is the trace as it is written.
    pub fn append_salted(&self, context: &mut Vec<u32>, vocab: u32, salt: u64) {
        let mut run = |seed: u64, tokens: usize| {
            let mut state = seed ^ salt;
            let ids = (0..tokens).map(|_| (splitmix64(&mut state) % u64::from(vocab)) as u32);
            context.extend(ids);
        };
        match self {
            Self::Ids(ids) => context.extend_from_slice(ids),
            Self::Runs {
                seed,
                first,
                count,
                tokens,
            } => (0..*count as u64)
                .for_each(|number| run(member(*seed, first.wrapping_add(number)), *tokens)),
            Self::Run { seed, tokens } => run(*seed, *tokens),
            Self::Shared { shared } => shared.append_salted(context, vocab, 0),
        }
    }
}

/// The next number of the splitmix64 sequence of `state`.
pub fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// The seed of run `number` of the family `seed`: the first splitmix64 number of the
/// state `seed ^ number * 0xd6e8feb86659fd93`.
pub fn member(seed: u64, number: u64) -> u64 {
    let mut state = seed ^ number.wrapping_mul(0xd6e8_feb8_6659_fd93);
    splitmix64(&mut state)
}

/// One request of a session.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Turn {
    pub session: String,
    /// 0 for the session's first turn.
    pub turn: usize,
    /// On the first turn of a sub-agent session: the session that spawns it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent: Option<String>,
    /// With `parent`: the parent's turn that spawns the session once it has its answer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_turn: Option<usize>,
    /// With `parent`: the session begins when the parent's turn is sent, not when it is
    /// answered, and so runs beside it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub beside: bool,
    /// With `parent`: the parent's turn that waits for the session to end before it
    /// leaves; the turn after `parent_turn` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub join_turn: Option<usize>,
    /// With `parent`: no turn of the parent waits for the session.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub detached: bool,
    /// Milliseconds from the start of the trace to the turn's start. On the first turn of
    /// a session without a parent: when the session arrives. On any other turn it holds
    /// in an open loop only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at_ms: Option<u64>,
    /// Milliseconds from the end of what the turn follows to its start: the session's
    /// turn before it and the sessions the turn waits for. On a session's first turn:
    /// from the answer to the parent's turn that spawns it, or, for a session that runs
    /// beside that turn, from its sending.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub think_ms: Option<u64>,
    /// Turns of other sessions of the same tree, each a session and a turn of it, that
    /// have their answers before this turn leaves.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub after: Vec<(String, usize)>,
    /// Tokens the prompt keeps of the context it starts from; all of them when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keep: Option<usize>,
    /// What the prompt appends to the tokens it keeps.
    pub append: Vec<Tokens>,
    /// Tokens of the answer the turn asks for.
    pub output_tokens: usize,
}

/// A session of a loaded trace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Session {
    pub id: String,
    /// The session that spawns this one and the turn that does so, by index.
    pub parent: Option<(usize, usize)>,
    /// Whether it begins when that turn is sent, not when it is answered.
    pub beside: bool,
    /// The turn of its parent that waits for it to end, which the parent may not have:
    /// none for a session without a parent, and for one no turn waits for.
    pub joins: Option<usize>,
    pub turns: Vec<Turn>,
    /// The sessions each turn spawns, by index.
    pub spawns: Vec<Vec<usize>>,
    /// The turns of other sessions each turn comes after: a session, by index, and its
    /// turn.
    pub after: Vec<Vec<(usize, usize)>>,
}

/// Checks what the turns of `sessions` wait for, and states what each comes after by
/// index. Errors name the turn.
fn waits(sessions: &mut [Session], index: &HashMap<String, usize>) -> Result<(), Error> {
    let root = |mut session: usize| {
        while let Some((parent, _)) = sessions[session].parent {
            session = parent;
        }
        session
    };
    let mut after: Vec<Vec<Vec<(usize, usize)>>> = Vec::new();
    for (own, session) in sessions.iter().enumerate() {
        // A turn a session names to wait for it is one its parent has.
        let parent = session.parent.map(|(parent, _)| &sessions[parent]);
        if let (Some(parent), Some(join)) = (parent, session.turns[0].join_turn) {
            if join >= parent.turns.len() {
                let (id, parent) = (&session.id, &parent.id);
                return Err(format!("session {id} turn 0: {parent} has no turn {join}").into());
            }
        }
        let mut of_session = Vec::new();
        for turn in &session.turns {
            let mut of_turn = Vec::new();
            for (name, before) in &turn.after {
                let at = format!("session {} turn {}", session.id, turn.turn);
                let other = index.get(name).copied().filter(|other| *other != own);
                let other = other.filter(|other| *before < sessions[*other].turns.len());
                let Some(other) = other.filter(|other| root(*other) == root(own)) else {
                    let needs = "is not a turn of another session of the same tree";
                    return Err(format!("{at}: turn {before} of {name} {needs}").into());
                };
                of_turn.push((other, *before));
            }
            of_session.push(of_turn);
        }
        after.push(of_session);
    }
    for (session, after) in sessions.iter_mut().zip(after) {
        session.after = after;
    }
    // No turn waits for one that waits for it. What can be waited for: that a turn is
    // sent, that it has its answer, and that a session is over with all it spawned.
    let mut first = Vec::with_capacity(sessions.len());
    let mut turns = 0;
    for session in sessions.iter() {
        first.push(turns);
        turns += session.turns.len();
    }
    let sent = |session: usize, turn: usize| 2 * (first[session] + turn);
    let answered = |session: usize, turn: usize| sent(session, turn) + 1;
    let over = |session: usize| 2 * turns + session;
    let mut then: Vec<Vec<usize>> = vec![Vec::new(); 2 * turns + sessions.len()];
    for (own, session) in sessions.iter().enumerate() {
        for turn in 0..session.turns.len() {
            then[sent(own, turn)].push(answered(own, turn));
            if turn > 0 {
                then[answered(own, turn - 1)].push(sent(own, turn));
            }
            for (other, before) in &session.after[turn] {
                then[answered(*other, *before)].push(sent(own, turn));
            }
        }
        then[answered(own, session.turns.len() - 1)].push(over(own));
        if let Some((parent, spawns)) = session.parent {
            // It begins when the turn that spawns it is sent, or has its answer, which
            // comes to the same here: only the sending of a turn waits for anything.
            then[sent(parent, spawns)].push(sent(own, 0));
            then[over(own)].push(over(parent));
            let joins = session
                .joins
                .filter(|turn| *turn < sessions[parent].turns.len());
            if let Some(turn) = joins {
                then[over(own)].push(sent(parent, turn));
            }
        }
    }
    let mut waits_for = vec![0usize; then.len()];
    for next in then.iter().flatten() {
        waits_for[*next] += 1;
    }
    let mut free: VecDeque<usize> = (0..then.len())
        .filter(|node| waits_for[*node] == 0)
        .collect();
    while let Some(node) = free.pop_front() {
        for next in &then[node] {
            waits_for[*next] -= 1;
            if waits_for[*next] == 0 {
                free.push_back(*next);
            }
        }
    }
    if waits_for.iter().all(|left| *left == 0) {
        return Ok(());
    }
    // What is left waits in a ring, or for a ring. Taking away, again and again, what
    // nothing that is left waits for leaves the rings.
    let mut ring: Vec<bool> = waits_for.iter().map(|left| *left > 0).collect();
    let mut before: Vec<Vec<usize>> = vec![Vec::new(); then.len()];
    let mut waited_for = vec![0usize; then.len()];
    for node in (0..then.len()).filter(|node| ring[*node]) {
        for next in then[node].iter().filter(|next| ring[**next]) {
            before[*next].push(node);
            waited_for[node] += 1;
        }
    }
    let mut last: Vec<usize> = (0..then.len())
        .filter(|node| ring[*node] && waited_for[*node] == 0)
        .collect();
    while let Some(node) = last.pop() {
        ring[node] = false;
        for prior in &before[node] {
            waited_for[*prior] -= 1;
            if waited_for[*prior] == 0 {
                last.push(*prior);
            }
        }
    }
    for (own, session) in sessions.iter().enumerate() {
        for turn in 0..session.turns.len() {
            if ring[sent(own, turn)] && !session.after[turn].is_empty() {
                let at = format!("session {} turn {turn}", session.id);
                return Err(format!("{at}: it comes after a turn that waits for it").into());
            }
        }
    }
    Err("a turn of the trace waits for one that waits for it".into())
}

/// A trace in memory: its sessions in the order of the file.
#[derive(Debug, Clone, PartialEq)]
pub struct Trace {
    pub header: Header,
    pub sessions: Vec<Session>,
}

impl Trace {
    /// Builds a trace of `turns`, which must be the turns of each session in order, from
    /// 0, with a sub-agent's parent before it.
    pub fn new(header: Header, turns: Vec<Turn>) -> Result<Self, Error> {
        if header.trace != VERSION || header.vocab == 0 {
            return Err(format!(
                "a trace of version {VERSION} with a vocabulary is needed, not {header:?}"
            )
            .into());
        }
        let mut sessions: Vec<Session> = Vec::new();
        let mut index: HashMap<String, usize> = HashMap::new();
        for turn in turns {
            let at = format!("session {} turn {}", turn.session, turn.turn);
            let known = index.get(&turn.session).copied();
            let named =
                !turn.session.is_empty() && turn.session.bytes().all(|b| b.is_ascii_graphic());
            let follows = known.map_or(0, |session| sessions[session].turns.len());
            if !named || turn.turn != follows {
                return Err(format!(
                    "{at}: a session has a name of visible ASCII and its turns in order from 0"
                )
                .into());
            }
            let parent = match (turn.turn, &turn.parent, turn.parent_turn) {
                (0, Some(parent), Some(parent_turn)) => {
                    let spawner = index.get(parent).copied();
                    let spawner =
                        spawner.filter(|parent| parent_turn < sessions[*parent].turns.len());
                    let Some(spawner) = spawner else {
                        return Err(format!(
                            "{at}: turn {parent_turn} of {parent} is not earlier in the trace"
                        )
                        .into());
                    };
                    Some((spawner, parent_turn))
                }
                (_, None, None) => None,
                _ => {
                    return Err(format!("{at}: only a first turn has a parent and its turn").into())
                }
            };
            if turn.turn == 0 && parent.is_none() && turn.keep.is_some_and(|keep| keep > 0) {
                return Err(format!("{at}: a session without a parent starts from nothing").into());
            }
            let joins = match (parent, turn.join_turn, turn.detached) {
                (None, None, false) if !turn.beside => None,
                (None, ..) => {
                    let only = "only the first turn of a session that another spawns says \
                                that it runs beside a turn, or which turn waits for it";
                    return Err(format!("{at}: {only}").into());
                }
                (Some(_), None, true) => None,
                (Some((_, spawns)), None, false) => Some(spawns + 1),
                (Some((_, spawns)), Some(join), false) if join > spawns => Some(join),
                (Some((_, spawns)), ..) => {
                    let after = "the turn that waits for a session is after turn";
                    let spawns =
                        format!("{spawns}, which spawns it, and a detached session has none");
                    return Err(format!("{at}: {after} {spawns}").into());
                }
            };
            let session = known.unwrap_or_else(|| {
                index.insert(turn.session.clone(), sessions.len());
                sessions.push(Session {
                    id: turn.session.clone(),
                    parent,
                    beside: turn.beside,
                    joins,
                    turns: Vec::new(),
                    spawns: Vec::new(),
                    after: Vec::new(),
                });
                sessions.len() - 1
            });
            if let (0, Some((spawner, parent_turn))) = (turn.turn, parent) {
                sessions[spawner].spawns[parent_turn].push(session);
            }
            sessions[session].turns.push(turn);
            sessions[session].spawns.push(Vec::new());
        }
        waits(&mut sessions, &index)?;
        Ok(Self { header, sessions })
    }

    /// The sessions without a parent, by index, in the order they arrive.
    pub fn roots(&self) -> Vec<usize> {
        let root = |session: &usize| self.sessions[*session].parent.is_none();
        let mut roots: Vec<usize> = (0..self.sessions.len()).filter(root).collect();
        roots.sort_by_key(|session| self.sessions[*session].turns[0].at_ms.unwrap_or(0));
        roots
    }

    pub fn turns(&self) -> usize {
        self.sessions
            .iter()
            .map(|session| session.turns.len())
            .sum()
    }

    /// The trace as JSON lines: the same trace gives the same bytes.
    pub fn to_jsonl(&self) -> String {
        let mut lines = serde_json::to_string(&self.header).expect("a header is JSON");
        lines.push('\n');
        for turn in self.sessions.iter().flat_map(|session| &session.turns) {
            lines.push_str(&serde_json::to_string(turn).expect("a turn is JSON"));
            lines.push('\n');
        }
        lines
    }

    pub fn from_jsonl(lines: &str) -> Result<Self, Error> {
        let mut lines = lines.lines().filter(|line| !line.trim().is_empty());
        let header = lines.next().ok_or("an empty trace")?;
        let header: Header = serde_json::from_str(header)?;
        let turn = |(number, line): (usize, &str)| {
            serde_json::from_str::<Turn>(line)
                .map_err(|error| format!("line {}: {error}", number + 2))
        };
        let turns = lines.enumerate().map(turn).collect::<Result<_, _>>()?;
        Self::new(header, turns)
    }

    /// Reads a trace file, gzipped if its name ends in `.gz`.
    pub fn load(path: &Path) -> Result<Self, Error> {
        let named = |error: Error| -> Error { format!("{}: {error}", path.display()).into() };
        let mut lines = String::new();
        let mut file = File::open(path).map_err(|error| named(error.into()))?;
        let read = match gzipped(path) {
            true => MultiGzDecoder::new(&file).read_to_string(&mut lines),
            false => file.read_to_string(&mut lines),
        };
        read.map_err(|error| named(error.into()))?;
        Self::from_jsonl(&lines).map_err(named)
    }

    /// Writes the trace, gzipped if `path` ends in `.gz`.
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        let lines = self.to_jsonl();
        let mut file = File::create(path)?;
        if !gzipped(path) {
            return file.write_all(lines.as_bytes());
        }
        let mut gz = GzEncoder::new(file, Compression::default());
        gz.write_all(lines.as_bytes())?;
        gz.finish().map(drop)
    }

    /// The SHA-256 of the trace's JSON lines, in hex: of the file, when it is not gzipped.
    pub fn digest(&self) -> String {
        let digest = Sha256::digest(self.to_jsonl().as_bytes());
        digest.iter().map(|byte| format!("{byte:02x}")).collect()
    }
}

fn gzipped(path: &Path) -> bool {
    path.extension().is_some_and(|extension| extension == "gz")
}

/// What a turn starts from, and then its prompt: the tokens of a session as a replay
/// keeps them from turn to turn, with the places of the answers among them.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Context {
    tokens: Vec<u32>,
    /// Where each answer starts and ends in `tokens`.
    answers: Vec<(usize, usize)>,
    /// What the runs of its prompts are drawn with: 0 for the trace as it is written.
    salt: u64,
}

impl Context {
    /// What a play of a session starts from whose prompts are drawn with `salt`: the
    /// parts the trace marks as shared are the same for every salt, every other run is
    /// the play's own. A replay that plays a session a second time so sends the prompts
    /// of another session of the same kind.
    pub fn of_play(salt: u64) -> Self {
        Self {
            salt,
            ..Default::default()
        }
    }

    /// What a session of the same play starts from that keeps nothing of this.
    pub fn fresh(&self) -> Self {
        Self::of_play(self.salt)
    }

    /// Makes the context the prompt of `turn`: the tokens the turn keeps of it, then the
    /// tokens the turn appends.
    pub fn prompt(&mut self, turn: &Turn, vocab: u32) -> &[u32] {
        if let Some(keep) = turn.keep.filter(|keep| *keep < self.tokens.len()) {
            self.tokens.truncate(keep);
            self.answers.retain(|(start, _)| *start < keep);
            if let Some((_, end)) = self.answers.last_mut() {
                *end = keep.min(*end);
            }
        }
        for tokens in &turn.append {
            tokens.append_salted(&mut self.tokens, vocab, self.salt);
        }
        &self.tokens
    }

    /// Adds the answer the prompt got.
    pub fn answered(&mut self, output: &[u32]) {
        let start = self.tokens.len();
        self.tokens.extend_from_slice(output);
        self.answers.push((start, self.tokens.len()));
    }

    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// The context as a conversation: the tokens between the answers, which the client
    /// said, and the answers, each marked as one, in order.
    pub fn messages(&self) -> Vec<(bool, &[u32])> {
        let mut messages = Vec::new();
        let mut said = 0;
        let end = (self.tokens.len(), self.tokens.len());
        for (start, end) in self.answers.iter().chain([&end]) {
            let (asked, answer) = (&self.tokens[said..*start], &self.tokens[*start..*end]);
            messages.extend([(false, asked), (true, answer)]);
            said = *end;
        }
        messages.retain(|(_, tokens)| !tokens.is_empty());
        messages
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn header() -> Header {
        Header {
            trace: VERSION,
            vocab: 1000,
            source: Value::Null,
        }
    }

    pub(crate) fn turn(
        session: &str,
        turn: usize,
        append: Vec<Tokens>,
        output_tokens: usize,
    ) -> Turn {
        Turn {
            session: session.into(),
            turn,
            append,
            output_tokens,
            ..Default::default()
        }
    }

    fn run(seed: u64, tokens: usize) -> Tokens {
        Tokens::Run { seed, tokens }
    }

    /// A session of three turns and a sub-agent that the second of them spawns.
    pub(crate) fn small() -> Trace {
        let child = Turn {
            parent: Some("a".into()),
            parent_turn: Some(1),
            keep: Some(12),
            think_ms: Some(5),
            ..turn("a-1", 0, vec![Tokens::Ids(vec![7, 8])], 2)
        };
        let cut = Turn {
            keep: Some(10),
            ..turn("a", 2, vec![run(3, 4)], 1)
        };
        let turns = vec![
            turn("a", 0, vec![run(1, 8), Tokens::Ids(vec![1, 2])], 3),
            turn("a", 1, vec![run(2, 5)], 2),
            child,
            turn("a-1", 1, vec![Tokens::Ids(vec![9])], 1),
            cut,
        ];
        Trace::new(header(), turns).unwrap()
    }

    /// The prompts of a session over its turns, built as a replay builds them: each keeps
    /// the context before it, the answer included, or a prefix of it, and a sub-agent
    /// starts from its parent's context after the turn that spawns it.
    #[test]
    fn a_prompt_is_the_context_kept_and_the_tokens_appended() {
        let trace = small();
        let (parent, child) = (&trace.sessions[0], &trace.sessions[1]);
        assert_eq!(
            (child.parent, &parent.spawns),
            (Some((0, 1)), &vec![vec![], vec![1], vec![]])
        );
        let mut shared = Vec::new();
        run(1, 8).append_to(&mut shared, 1000);
        // A run's ids are the splitmix64 sequence of its seed, each modulo the vocabulary:
        // a longer run of a seed starts with the shorter one, another seed gives others.
        assert_eq!(shared, [465, 519, 590, 235, 761, 48, 45, 533]);
        let ids = |seed: u64, tokens: usize| {
            let mut ids = Vec::new();
            run(seed, tokens).append_to(&mut ids, 1000);
            ids
        };
        assert_eq!(ids(1, 12)[..8], shared[..]);
        assert_eq!(ids(2, 4), [110, 226, 951, 236]);

        let mut context = Context::default();
        let first = context.prompt(&parent.turns[0], 1000).to_vec();
        assert_eq!(first, [shared.as_slice(), &[1, 2]].concat());
        context.answered(&[900, 901, 902]);
        let second = context.prompt(&parent.turns[1], 1000).to_vec();
        assert_eq!(
            second[..13],
            [first.as_slice(), &[900, 901, 902]].concat()[..]
        );
        assert_eq!(second.len(), 13 + 5);
        context.answered(&[903, 904]);

        // The sub-agent keeps 12 tokens of the 20 its parent has after the second turn.
        let mut spawned = context.clone();
        let task = spawned.prompt(&child.turns[0], 1000).to_vec();
        assert_eq!(task, [&second[..12], &[7, 8]].concat());
        spawned.answered(&[905, 906]);
        assert_eq!(
            spawned.prompt(&child.turns[1], 1000),
            [task.as_slice(), &[905, 906, 9]].concat()
        );

        // As a conversation: what the client said and what was answered, in turn.
        let messages = spawned.messages();
        let said: Vec<(bool, usize)> = messages
            .iter()
            .map(|(answer, tokens)| (*answer, tokens.len()))
            .collect();
        // The sub-agent kept 12 of its parent's 10 + 3 + 5 + 2: the first answer whole.
        assert_eq!(
            said,
            [(false, 10), (true, 2), (false, 2), (true, 2), (false, 1)]
        );
        assert_eq!(messages[1].1, [900, 901]);
        let all: Vec<u32> = messages
            .iter()
            .flat_map(|(_, tokens)| tokens.to_vec())
            .collect();
        assert_eq!(all, spawned.tokens());

        // The third turn cuts into the first prompt, and so drops both answers.
        let third = context.prompt(&parent.turns[2], 1000).to_vec();
        assert_eq!(third[..10], first[..]);
        assert_eq!(third.len(), 14);
        assert_eq!(context.messages(), [(false, &third[..])]);
    }

    /// A session a turn spawns begins when the turn is answered, or when it is sent if
    /// the session runs beside it; the parent's next turn waits for it, or the turn the
    /// session names, or none.
    #[test]
    fn a_spawned_session_says_when_it_begins_and_which_turn_waits_for_it() {
        let one = |session: &str, index: usize| turn(session, index, vec![Tokens::Ids(vec![1])], 1);
        let spawned = |session: &str, parent_turn: usize| Turn {
            parent: Some("a".into()),
            parent_turn: Some(parent_turn),
            ..one(session, 0)
        };
        let beside = Turn {
            beside: true,
            ..spawned("b", 0)
        };
        let later = Turn {
            join_turn: Some(2),
            ..spawned("c", 0)
        };
        let never = Turn {
            detached: true,
            ..spawned("d", 1)
        };
        let own = [one("a", 0), one("a", 1), one("a", 2)];
        let children = [
            beside.clone(),
            later.clone(),
            never.clone(),
            spawned("e", 2),
        ];
        let trace = Trace::new(header(), [&own[..], &children[..]].concat()).unwrap();
        let told = |session: usize| {
            let session = &trace.sessions[session];
            (session.parent, session.beside, session.joins)
        };
        assert_eq!(told(0), (None, false, None));
        assert_eq!(told(1), (Some((0, 0)), true, Some(1)));
        assert_eq!(told(2), (Some((0, 0)), false, Some(2)));
        assert_eq!(told(3), (Some((0, 1)), false, None));
        // Spawned by its parent's last turn: the turn that would wait does not come.
        assert_eq!(told(4), (Some((0, 2)), false, Some(3)));
        assert_eq!(trace.sessions[0].spawns, [vec![1, 2], vec![3], vec![4]]);
        let lines = trace.to_jsonl();
        let written: Vec<&str> = lines.lines().skip(4).collect();
        let line = |session: &str, says: &str| {
            format!(
                r#"{{"session":"{session}","turn":0,"parent":"a",{says},"append":[[1]],"output_tokens":1}}"#
            )
        };
        let expected = [
            line("b", r#""parent_turn":0,"beside":true"#),
            line("c", r#""parent_turn":0,"join_turn":2"#),
            line("d", r#""parent_turn":1,"detached":true"#),
            line("e", r#""parent_turn":2"#),
        ];
        assert_eq!(written, expected);
        assert_eq!(Trace::from_jsonl(&lines).unwrap(), trace);

        let refused = |turns: &[Turn]| {
            let turns = [&own[..], turns].concat();
            Trace::new(header(), turns).unwrap_err().to_string()
        };
        // Only a session that another spawns says so, and on its first turn.
        let alone = Turn {
            beside: true,
            ..one("b", 0)
        };
        assert!(refused(&[alone]).contains("session b turn 0: only the first turn"));
        let second = Turn {
            detached: true,
            ..one("b", 1)
        };
        let refusal = refused(&[spawned("b", 0), second]);
        assert!(
            refusal.contains("session b turn 1: only the first turn"),
            "{refusal}"
        );
        // The turn that waits is a later one of the parent's, and there is one or none.
        for join in [0, 1] {
            let early = Turn {
                join_turn: Some(join),
                ..spawned("b", 1)
            };
            let refusal = refused(&[early]);
            assert!(
                refusal.contains("is after turn 1, which spawns it"),
                "{refusal}"
            );
        }
        let both = Turn {
            detached: true,
            ..later.clone()
        };
        assert!(refused(&[both]).contains("a detached session has none"));
        let missing = Turn {
            join_turn: Some(3),
            ..later
        };
        assert_eq!(refused(&[missing]), "session c turn 0: a has no turn 3");
    }

    /// A turn can come after turns of other sessions of its tree; a turn of its own
    /// session, of another tree or of no session is refused, and so are turns that would
    /// wait for each other.
    #[test]
    fn a_turn_comes_after_the_turns_of_other_sessions_it_names() {
        let one = |session: &str, index: usize| turn(session, index, vec![Tokens::Ids(vec![1])], 1);
        let after = |turn: Turn, others: &[(&str, usize)]| Turn {
            after: (others
                .iter()
                .map(|(session, turn)| (session.to_string(), *turn)))
            .collect(),
            ..turn
        };
        let spawned = |session: &str, parent_turn: usize| Turn {
            parent: Some("a".into()),
            parent_turn: Some(parent_turn),
            detached: true,
            ..one(session, 0)
        };
        // Two sessions beside `a`: the second turn of `b` comes after the first of `c`,
        // and the third of `a` after both.
        let turns = vec![
            one("a", 0),
            one("a", 1),
            after(one("a", 2), &[("b", 1), ("c", 0)]),
            spawned("b", 0),
            after(one("b", 1), &[("c", 0)]),
            spawned("c", 0),
            one("z", 0),
        ];
        let trace = Trace::new(header(), turns.clone()).unwrap();
        assert_eq!(
            trace.sessions[0].after,
            [vec![], vec![], vec![(1, 1), (2, 0)]]
        );
        assert_eq!(trace.sessions[1].after, [vec![], vec![(2, 0)]]);
        let lines = trace.to_jsonl();
        let third = r#"{"session":"a","turn":2,"after":[["b",1],["c",0]],"append":[[1]],"output_tokens":1}"#;
        assert_eq!(lines.lines().nth(3), Some(third));
        assert_eq!(Trace::from_jsonl(&lines).unwrap(), trace);

        let refused = |change: &dyn Fn(&mut Vec<Turn>)| {
            let mut turns = turns.clone();
            change(&mut turns);
            Trace::new(header(), turns).unwrap_err().to_string()
        };
        let not = "is not a turn of another session of the same tree";
        for (other, said) in [
            (("a", 0), "turn 0 of a"),
            (("b", 2), "turn 2 of b"),
            (("x", 0), "turn 0 of x"),
            (("z", 0), "turn 0 of z"),
        ] {
            let refusal = refused(&|turns| turns[2] = after(one("a", 2), &[other]));
            assert_eq!(refusal, format!("session a turn 2: {said} {not}"));
        }
        // `c` begins after the first turn of `a`, which then cannot come after it; nor
        // can a turn of `a` come after a session that waits for a later turn of `b`.
        let refusal = refused(&|turns| turns[0] = after(one("a", 0), &[("c", 0)]));
        assert_eq!(
            refusal,
            "session a turn 0: it comes after a turn that waits for it"
        );
        let refusal = refused(&|turns| turns[5] = after(spawned("c", 0), &[("b", 1)]));
        assert_eq!(
            refusal,
            "session b turn 1: it comes after a turn that waits for it"
        );
        // A session that a turn waits for cannot come after that turn, nor can one that
        // it spawned.
        let waited = |turns: &mut Vec<Turn>| {
            turns[3].detached = false;
            turns[3].join_turn = Some(1);
            turns[4] = after(one("b", 1), &[("a", 1)]);
        };
        assert_eq!(
            refused(&waited),
            "session b turn 1: it comes after a turn that waits for it"
        );
        let through = |turns: &mut Vec<Turn>| {
            turns[3].detached = false;
            turns[3].join_turn = Some(1);
            turns[5] = Turn {
                parent: Some("b".into()),
                ..after(spawned("c", 0), &[("a", 1)])
            };
            turns[4] = one("b", 1);
        };
        assert_eq!(
            refused(&through),
            "session c turn 0: it comes after a turn that waits for it"
        );
    }

    /// A range of a family's runs is its runs one after the other, each the same wherever
    /// it stands: by its number, not by its place or by the range that names it.
    #[test]
    fn a_run_of_a_family_is_the_same_wherever_it_stands() {
        let ids = |tokens: Tokens| {
            let mut ids = Vec::new();
            tokens.append_to(&mut ids, 1000);
            ids
        };
        let runs = |first: u64, count: usize, tokens: usize| Tokens::Runs {
            seed: 5,
            first,
            count,
            tokens,
        };
        // Run 3 and run 4 of family 5, as the definition gives them (computed apart).
        assert_eq!(member(5, 3), 92_979_344_095_936_274);
        let (third, fourth) = ([493, 220, 362, 419], [710, 932, 316, 181]);
        assert_eq!(ids(runs(3, 2, 4)), [third, fourth].concat());
        assert_eq!(ids(runs(4, 1, 4)), fourth);
        assert_eq!(ids(run(member(5, 4), 4)), fourth);
        assert_eq!(runs(3, 2, 4).len(), 8);
        assert!(runs(3, 0, 4).is_empty());
        // A range and the one after it are the range of both.
        let both = [ids(runs(3, 2, 4)), ids(runs(5, 3, 4))].concat();
        assert_eq!(ids(runs(3, 5, 4)), both);
        // A run cut short starts as the whole one does.
        assert_eq!(ids(runs(3, 1, 3)), third[..3]);
        // Another family, or another number, is another run.
        let other = Tokens::Runs {
            seed: 6,
            first: 3,
            count: 1,
            tokens: 4,
        };
        assert_ne!(ids(other), third);
        assert_ne!(third, fourth);

        let written = r#"{"seed":5,"first":3,"count":2,"tokens":4}"#;
        assert_eq!(serde_json::to_string(&runs(3, 2, 4)).unwrap(), written);
        assert_eq!(
            serde_json::from_str::<Tokens>(written).unwrap(),
            runs(3, 2, 4)
        );
        // A part that is neither a run nor a range of runs is refused, not read as the
        // one it resembles.
        for wrong in [
            r#"{"seed":5,"count":2,"tokens":4}"#,
            r#"{"seed":5,"tokens":4,"x":1}"#,
            r#"{"seed":5,"first":3,"count":2}"#,
        ] {
            assert!(serde_json::from_str::<Tokens>(wrong).is_err(), "{wrong}");
        }
    }

    /// A play of a session draws its runs with the play's salt: every run is another one
    /// then, but for the parts the trace marks as shared and the ids it gives itself.
    #[test]
    fn a_play_has_runs_of_its_own_but_for_what_all_plays_share() {
        let shared = |tokens: Tokens| Tokens::Shared {
            shared: Box::new(tokens),
        };
        let family = Tokens::Runs {
            seed: 5,
            first: 3,
            count: 2,
            tokens: 4,
        };
        let first = Turn {
            append: vec![
                shared(run(1, 8)),
                Tokens::Ids(vec![1, 2]),
                run(2, 4),
                shared(family.clone()),
                family.clone(),
            ],
            ..turn("a", 0, vec![], 1)
        };
        let prompt = |salt: u64| Context::of_play(salt).prompt(&first, 1000).to_vec();
        let written = prompt(0);
        assert_eq!(written, Context::default().prompt(&first, 1000));
        assert_eq!((first.append[0].len(), written.len()), (8, 30));
        // As it is written a shared part has the ids of the part it marks.
        assert_eq!(written[14..22], written[22..]);
        let (one, other) = (prompt(77), prompt(78));
        for play in [&one, &other] {
            // The shared run, the ids and the shared range are the trace's own.
            assert_eq!(play[..10], written[..10]);
            assert_eq!(play[14..22], written[14..22]);
            // The run and the range are the play's.
            assert_ne!(play[10..14], written[10..14]);
            assert_ne!(play[22..], written[22..]);
        }
        assert_ne!(one[10..14], other[10..14]);
        assert_ne!(one[22..], other[22..]);
        // The same salt is the same play, and a later turn is of the same play.
        assert_eq!(prompt(77), one);
        let mut context = Context::of_play(77);
        context.prompt(&first, 1000);
        let more = context.prompt(&turn("a", 1, vec![run(2, 4)], 1), 1000);
        assert_eq!(more[30..], one[10..14]);

        let marked = r#"{"shared":{"seed":1,"tokens":8}}"#;
        assert_eq!(serde_json::to_string(&shared(run(1, 8))).unwrap(), marked);
        assert_eq!(
            serde_json::from_str::<Tokens>(marked).unwrap(),
            shared(run(1, 8))
        );
        assert!(serde_json::from_str::<Tokens>(r#"{"shared":true}"#).is_err());
    }

    /// A trace reads back as it was written, plain or gzipped, and its digest is that of
    /// its lines.
    #[test]
    fn a_trace_reads_back_as_written() {
        let trace = small();
        let lines = trace.to_jsonl();
        assert_eq!(Trace::from_jsonl(&lines).unwrap(), trace);
        let first =
            r#"{"session":"a","turn":0,"append":[{"seed":1,"tokens":8},[1,2]],"output_tokens":3}"#;
        assert_eq!(lines.lines().nth(1), Some(first));
        let dir = std::env::temp_dir().join(format!("atomesh-trace-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for name in ["trace.jsonl", "trace.jsonl.gz"] {
            trace.save(&dir.join(name)).unwrap();
            assert_eq!(Trace::load(&dir.join(name)).unwrap(), trace, "{name}");
        }
        assert_eq!(
            std::fs::read_to_string(dir.join("trace.jsonl")).unwrap(),
            lines
        );
        let digest = Sha256::digest(lines.as_bytes());
        assert_eq!(trace.digest().len(), 64);
        assert!(trace.digest().starts_with(&format!("{:02x}", digest[0])));
        assert_eq!((trace.roots(), trace.turns()), (vec![0], 5));
    }

    /// Turns out of order, a parent that is not there yet, and a first prompt that keeps
    /// tokens of nothing are refused, each by its place in the trace.
    #[test]
    fn a_trace_that_cannot_be_played_is_refused() {
        let refused = |turns: Vec<Turn>| Trace::new(header(), turns).unwrap_err().to_string();
        let one = |output| turn("a", 0, vec![Tokens::Ids(vec![1])], output);
        assert!(refused(vec![one(1), turn("a", 2, vec![], 1)]).contains("session a turn 2"));
        assert!(refused(vec![turn("a b", 0, vec![], 1)]).contains("visible ASCII"));
        let orphan = Turn {
            parent: Some("a".into()),
            parent_turn: Some(1),
            ..turn("b", 0, vec![], 1)
        };
        assert!(refused(vec![one(1), orphan.clone()]).contains("turn 1 of a is not earlier"));
        let late = Turn { turn: 1, ..orphan };
        let refusal = refused(vec![one(1), turn("b", 0, vec![], 1), late]);
        assert!(
            refusal.contains("only a first turn has a parent"),
            "{refusal}"
        );
        let keeps = Turn {
            keep: Some(4),
            ..one(1)
        };
        assert!(refused(vec![keeps]).contains("starts from nothing"));
        let old = Header {
            trace: 2,
            ..header()
        };
        assert!(Trace::new(old, vec![]).is_err());
        assert!(Trace::from_jsonl("").is_err());
        let unknown = format!(
            "{}\n{{\"session\":\"a\",\"turn\":0,\"append\":[],\"output_tokens\":1,\"x\":1}}\n",
            serde_json::to_string(&header()).unwrap()
        );
        assert!(Trace::from_jsonl(&unknown)
            .unwrap_err()
            .to_string()
            .starts_with("line 2:"));
    }
}
