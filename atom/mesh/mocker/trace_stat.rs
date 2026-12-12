// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! What a trace holds, read from the trace alone: its sessions and turns, how long its
//! prompts are, and how much of them a cache without a bound would reuse. It is what a
//! replay of the trace can reach at best, and what an imported trace is checked against
//! the recording with.
//!
//! What a cache has of a prompt depends on the turns before it. The sessions without a
//! parent are taken one after the other, and the turns of one with those of the sessions
//! it spawns in the order of their times, where each has one: a recording's requests so
//! count as they were made, however an import groups them into sessions. Where a turn has
//! no time, a spawned session is taken to its end before the turn that spawned it is
//! followed by the next.

use std::{
    collections::{HashMap, HashSet},
    fmt,
    path::PathBuf,
};

use clap::Args;
use xxhash_rust::xxh3::{xxh3_64, xxh3_64_with_seed};

use crate::trace::{Context, Tokens, Trace};

type Error = Box<dyn std::error::Error + Send + Sync>;

/// The numbers of a trace.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Stats {
    pub sessions: usize,
    /// The sessions that have a parent.
    pub subagents: usize,
    pub turns: usize,
    pub subagent_turns: usize,
    pub prompt_tokens: u64,
    pub subagent_prompt_tokens: u64,
    pub output_tokens: u64,
    /// The prompt length half of the turns do not exceed, the one nine in ten do not,
    /// and the longest.
    pub prompt_p50: usize,
    pub prompt_p90: usize,
    pub prompt_max: usize,
    /// The tokens of a block of the cache the reuse is counted with.
    pub block_tokens: usize,
    /// The prompt tokens a cache that drops nothing would reuse: of each prompt, the
    /// full blocks at its start that an earlier turn of the trace computed, as a prompt
    /// or as an answer, without the block that holds the prompt's last token.
    pub reused_tokens: u64,
}

impl fmt::Display for Stats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let share = |part: u64, of: u64| 100.0 * part as f64 / of.max(1) as f64;
        writeln!(
            f,
            "sessions={} subagents={} turns={} subagent_turns={} ({:.1}%)",
            self.sessions,
            self.subagents,
            self.turns,
            self.subagent_turns,
            share(self.subagent_turns as u64, self.turns as u64)
        )?;
        writeln!(
            f,
            "prompt_tokens={} p50={} p90={} max={} subagent_prompt_tokens={} ({:.1}%)",
            self.prompt_tokens,
            self.prompt_p50,
            self.prompt_p90,
            self.prompt_max,
            self.subagent_prompt_tokens,
            share(self.subagent_prompt_tokens, self.prompt_tokens)
        )?;
        write!(
            f,
            "output_tokens={} unbounded_cache_reuse={:.2}% reused_tokens={} block_tokens={}",
            self.output_tokens,
            share(self.reused_tokens, self.prompt_tokens),
            self.reused_tokens,
            self.block_tokens
        )
    }
}

/// A session's context, and the hash of each full block of it, chained on the blocks
/// before: equal hashes are equal prefixes.
#[derive(Clone, Default)]
struct Lineage {
    context: Context,
    chain: Vec<u64>,
}

impl Lineage {
    /// Hashes the full blocks of the context that the chain does not have yet.
    fn chained(&mut self, block: usize) {
        let tokens = self.context.tokens();
        let mut bytes = Vec::with_capacity(4 * block);
        for index in self.chain.len()..tokens.len() / block {
            bytes.clear();
            let ids = &tokens[index * block..(index + 1) * block];
            bytes.extend(ids.iter().flat_map(|id| id.to_le_bytes()));
            let before = self.chain.last().copied().unwrap_or(0);
            self.chain.push(xxh3_64_with_seed(&bytes, before));
        }
    }
}

struct Walk<'a> {
    trace: &'a Trace,
    /// The blocks the cache holds.
    held: HashSet<u64>,
    lengths: Vec<usize>,
    stats: Stats,
}

impl Walk<'_> {
    /// Lists the turns of `session` and of the sessions they spawn, a spawned session to
    /// its end after the turn that spawns it, each with its time: no earlier than
    /// `follows`, the time of what the session's first turn follows.
    fn list(&self, session: usize, mut follows: u64, turns: &mut Vec<(Option<u64>, usize, usize)>) {
        let played = &self.trace.sessions[session];
        for (index, turn) in played.turns.iter().enumerate() {
            // A turn is not counted before what it follows, whatever its time says.
            let at = turn.at_ms.map(|at| at.max(follows));
            follows = at.unwrap_or(follows);
            turns.push((at, session, index));
            for child in &played.spawns[index] {
                self.list(*child, follows, turns);
            }
        }
    }

    /// Plays the session `root` with the sessions it spawns, and counts what the cache
    /// has of each prompt.
    fn play(&mut self, root: usize) {
        let (trace, block) = (self.trace, self.stats.block_tokens);
        let mut turns = Vec::new();
        self.list(root, 0, &mut turns);
        if turns.iter().all(|(at, ..)| at.is_some()) {
            // Turns of one time stay as they are listed.
            turns.sort_by_key(|(at, ..)| *at);
        }
        // Where each session that is being played stands, and what each that is spawned
        // and not begun starts from.
        let mut lineages: HashMap<usize, Lineage> = HashMap::new();
        for (_, session, index) in turns {
            let played = &trace.sessions[session];
            let turn = &played.turns[index];
            let mut lineage = lineages.remove(&session).unwrap_or_default();
            // The blocks of the context the prompt keeps whole are in the cache: they
            // are of this lineage's earlier prompts and answers.
            let before = lineage.context.tokens().len();
            let kept = turn.keep.map_or(before, |keep| keep.min(before)) / block;
            lineage.chain.truncate(kept);
            let mut reused = lineage.chain.len();
            let tokens = lineage.context.prompt(turn, trace.header.vocab).len();
            lineage.chained(block);
            // A session that runs beside the turn starts from its prompt, any other from
            // the context with the answer; one that keeps nothing has no use for either.
            let starts = |child: &&usize, beside: bool| {
                let spawned = &trace.sessions[**child];
                spawned.beside == beside && spawned.turns[0].keep != Some(0)
            };
            for child in played.spawns[index]
                .iter()
                .filter(|child| starts(child, true))
            {
                lineages.insert(*child, lineage.clone());
            }
            while lineage
                .chain
                .get(reused)
                .is_some_and(|hash| self.held.contains(hash))
            {
                reused += 1;
            }
            // An engine computes a prompt's last token again.
            if reused * block == tokens {
                reused = reused.saturating_sub(1);
            }
            // The answer is of the turn's own tokens, as a client's stand-in for one.
            let seed = xxh3_64(format!("{}.{index}", played.id).as_bytes());
            let mut answer = Vec::new();
            Tokens::Run {
                seed,
                tokens: turn.output_tokens,
            }
            .append_to(&mut answer, trace.header.vocab);
            lineage.context.answered(&answer);
            lineage.chained(block);
            self.held
                .extend(&lineage.chain[kept.min(lineage.chain.len())..]);

            let stats = &mut self.stats;
            stats.turns += 1;
            stats.prompt_tokens += tokens as u64;
            stats.output_tokens += turn.output_tokens as u64;
            stats.reused_tokens += (reused * block) as u64;
            if played.parent.is_some() {
                stats.subagent_turns += 1;
                stats.subagent_prompt_tokens += tokens as u64;
            }
            self.lengths.push(tokens);
            for child in played.spawns[index]
                .iter()
                .filter(|child| starts(child, false))
            {
                lineages.insert(*child, lineage.clone());
            }
            if index + 1 < played.turns.len() {
                lineages.insert(session, lineage);
            }
        }
    }
}

/// The numbers of `trace`, with the reuse counted in blocks of `block_tokens`. The
/// sessions without a parent are taken in the order they arrive, each to its end with
/// the sessions it spawns.
pub fn stats(trace: &Trace, block_tokens: usize) -> Stats {
    let mut walk = Walk {
        trace,
        held: HashSet::new(),
        lengths: Vec::new(),
        stats: Stats {
            sessions: trace.sessions.len(),
            subagents: (trace.sessions.iter())
                .filter(|session| session.parent.is_some())
                .count(),
            block_tokens: block_tokens.max(1),
            ..Default::default()
        },
    };
    for root in trace.roots() {
        walk.play(root);
    }
    let Walk {
        mut lengths,
        mut stats,
        ..
    } = walk;
    lengths.sort_unstable();
    // The smallest length that the share `of` of the turns do not exceed.
    let at = |of: f64| {
        let rank = (of * lengths.len() as f64).ceil() as usize;
        lengths.get(rank.saturating_sub(1)).copied().unwrap_or(0)
    };
    (stats.prompt_p50, stats.prompt_p90, stats.prompt_max) = (at(0.5), at(0.9), at(1.0));
    stats
}

/// `atomesh-mocker trace-stat`: prints what a trace holds.
#[derive(Debug, Args)]
pub struct TraceStatArgs {
    /// The trace file.
    pub trace: PathBuf,

    /// Tokens per block of the cache the reuse is counted with.
    #[arg(long, default_value_t = 16)]
    pub block_tokens: usize,
}

pub fn command(args: TraceStatArgs) -> Result<(), Error> {
    let trace = Trace::load(&args.trace)?;
    println!("trace={} sha256={}", args.trace.display(), trace.digest());
    println!("{}", stats(&trace, args.block_tokens));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trace::{
        tests::{header, small, turn},
        Turn,
    };

    /// The numbers of a trace whose prompts are known token by token: what each prompt
    /// has in common with the turns before it is counted in whole blocks, the answers of
    /// a context among them.
    #[test]
    fn the_numbers_of_a_trace_are_counted_as_a_replay_would_meet_them() {
        // Prompts of 10, 18, 14 (the sub-agent's), 17 and 14 tokens; see `small`.
        let counted = stats(&small(), 4);
        // In blocks of 4: nothing of the first prompt; 12 of the second (the first
        // prompt's 10 and its answer's 3 are three blocks); 12 of the sub-agent's first,
        // which keeps 12 of its parent's context; 16 of its second (14 and the answer's
        // 2); 8 of the last, which keeps 10 of the first prompt.
        let expected = Stats {
            sessions: 2,
            subagents: 1,
            turns: 5,
            subagent_turns: 2,
            prompt_tokens: 73,
            subagent_prompt_tokens: 31,
            output_tokens: 9,
            prompt_p50: 14,
            prompt_p90: 18,
            prompt_max: 18,
            block_tokens: 4,
            reused_tokens: 48,
        };
        assert_eq!(counted, expected);
        // In blocks of 16 only the sub-agent's second prompt starts with a block that
        // was whole before: its first prompt's 14 tokens and the answer's 2.
        assert_eq!(stats(&small(), 16).reused_tokens, 16);
        let said = counted.to_string();
        assert!(said.contains("turns=5 subagent_turns=2 (40.0%)"), "{said}");
        assert!(
            said.contains("unbounded_cache_reuse=65.75% reused_tokens=48 block_tokens=4"),
            "{said}"
        );
    }

    /// Where every turn has a time, the turns of a session and of those it spawns count
    /// in the order of their times; where one has none, a spawned session counts to its
    /// end before its parent goes on. A session that begins beside the turn that spawns
    /// it starts from that turn's prompt, without the answer.
    #[test]
    fn the_turns_of_a_session_and_of_those_it_spawns_count_in_the_order_of_their_times() {
        let run = |seed: u64, tokens: usize| Tokens::Run { seed, tokens };
        let at = |at_ms: u64, turn: Turn| Turn {
            at_ms: Some(at_ms),
            ..turn
        };
        let spawned = |turn: Turn| Turn {
            parent: Some("a".into()),
            parent_turn: Some(0),
            detached: true,
            ..turn
        };
        // The session's second prompt goes on with 8 tokens; the second prompt of the
        // session it spawned is that prompt again, with 8 more.
        let again = Turn {
            keep: Some(0),
            ..turn("s", 1, vec![run(1, 8), run(2, 8), run(4, 8)], 1)
        };
        let dropped = Turn {
            keep: Some(8),
            ..turn("a", 1, vec![run(2, 8)], 1)
        };
        let timed = vec![
            at(0, turn("a", 0, vec![run(1, 8)], 1)),
            at(100, dropped),
            at(50, spawned(turn("s", 0, vec![run(3, 8)], 1))),
            at(200, again),
        ];
        // By their times: a.0, s.0, a.1, s.1. Of a.1 the first 8 tokens are held, of s.0,
        // which starts from the 9 of a.0 and its answer, as many, and of s.1 the 16 of
        // a.1.
        let counted = stats(&Trace::new(header(), timed.clone()).unwrap(), 4);
        assert_eq!(
            (counted.prompt_tokens, counted.reused_tokens),
            (8 + 16 + 17 + 24, 8 + 8 + 16)
        );
        // Without times: a.0, s.0, s.1, a.1. s.0 has its 8 as before, s.1 finds the 8
        // tokens of a.0 only; a.1 then finds all its 16, of which the block with the
        // last is not counted.
        let untimed = |turn: &Turn| Turn {
            at_ms: None,
            ..turn.clone()
        };
        let turns: Vec<Turn> = timed.iter().map(untimed).collect();
        let counted = stats(&Trace::new(header(), turns).unwrap(), 4);
        assert_eq!(counted.reused_tokens, 8 + 8 + 12);
        // A time before that of what a turn follows does not put it first: the spawned
        // session's turns then count right after the turn that spawns it, as without
        // times.
        let early = |turn: &Turn| Turn {
            at_ms: Some(if turn.session == "s" {
                0
            } else {
                turn.at_ms.unwrap() + 1
            }),
            ..turn.clone()
        };
        let turns: Vec<Turn> = timed.iter().map(early).collect();
        let counted = stats(&Trace::new(header(), turns).unwrap(), 4);
        assert_eq!(counted.reused_tokens, 8 + 8 + 12);
        // Beside the turn that spawns it the session starts from the 8 tokens of its
        // prompt, not from the 9 with the answer: its 16 tokens are two blocks of them
        // and two of its own, not 9 and 8.
        let beside = |turn: &Turn| Turn {
            beside: turn.parent.is_some(),
            ..turn.clone()
        };
        let turns: Vec<Turn> = timed.iter().map(beside).collect();
        let counted = stats(&Trace::new(header(), turns).unwrap(), 4);
        assert_eq!(
            (counted.prompt_tokens, counted.reused_tokens),
            (8 + 16 + 16 + 24, 8 + 8 + 16)
        );
    }

    /// A prompt that another session computed is reused across sessions, and the block
    /// with a prompt's last token is not counted, as an engine computes that token again.
    #[test]
    fn the_cache_is_of_all_sessions_and_never_has_a_prompts_last_token() {
        let run = |seed: u64, tokens: usize| Tokens::Run { seed, tokens };
        let again = Turn {
            keep: Some(8),
            ..turn("a", 1, vec![], 1)
        };
        let mut second = Vec::new();
        run(1, 8).append_to(&mut second, 1000);
        let second = second.split_off(4);
        let turns = vec![
            turn("a", 0, vec![run(1, 8)], 1),
            // The same 8 tokens again: two blocks held, the last not counted.
            again,
            // Another session that starts with them, and one that does not.
            turn("b", 0, vec![run(1, 8), Tokens::Ids(vec![5])], 1),
            turn("c", 0, vec![run(2, 9)], 1),
            // One that starts with the second block of the 8: a block is held after the
            // blocks it followed, not for its tokens alone.
            turn("d", 0, vec![Tokens::Ids(second), Tokens::Ids(vec![5])], 1),
        ];
        let trace = Trace::new(header(), turns).unwrap();
        let counted = stats(&trace, 4);
        assert_eq!((counted.prompt_tokens, counted.reused_tokens), (39, 4 + 8));
        assert_eq!((counted.sessions, counted.subagents), (4, 0));
    }
}
