// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! The sessions AgentX makes of a recording's requests, restated from aiperf's Weka loader
//! (`dataset/loader/weka_agent_chains.py` and `weka_trace.py`), so that an import gives a
//! router the sessions an AgentX run gives it.
//!
//! A recording lists the requests of an agent in the order they were made, and among them
//! requests that are not the agent's own conversation: a call with a prompt of its own
//! (a title, a summary of a fetched page), a worker that runs beside the agent on a fork
//! of its context, the agent itself after its context was rewritten. AgentX tells them
//! apart by the block numbers of the prompts alone (`detect_agent_chains`):
//!
//! - In the order of their times, a request goes on with the chain whose last prompt is a
//!   whole prefix of its own, had ended when the request began and was sent to the same
//!   model: the longest such prompt, the first such chain. Any other request starts a
//!   chain of its own, forked from the chain whose last prompt it shares the most
//!   leading blocks with, if it shares any.
//! - Then, in the order of the requests that chains forked from: a request that is still
//!   the last of its chain has its chain go on with one of the forks from it, the agent
//!   after a rewrite of its context: the fork that shares the most blocks, began after
//!   the request ended and is of the same model, unless it began more than an hour later
//!   and shares less than half of the request's blocks. The other forks from that
//!   request are then held against the chain's new last request.
//!
//! The chain of the first request is the list's own session; before the detection a first
//! request that shares no first block with any other, and is short or shares no block at
//! all, is set aside and stays in that session (`_split_off_preamble`). Every other chain
//! is a session beside it, named as AgentX names it: `aux:NNN` for a single request to
//! another model, with a small prompt, or with a long prompt and a short answer;
//! `wg:GGG_MMM` for three or more chains forked from one request that ran beside each
//! other; `fa:NNN` for any other.
//!
//! What this restates, in aiperf (Apache-2.0) as AgentX 1.0 has it: `weka_agent_chains.py`
//! `_Phase1State.classify`, `_find_extension_target`, `_max_lcp_chain`, `_resolve_seams`
//! with `_elect_continuation` and `_rekey_leftover_forks`, `is_aux_chain`,
//! `is_reduction_chain`, `worker_group_assignment`; `weka_trace.py` `_split_off_preamble`,
//! `_worker_suffix` and its callers. The limits are the defaults of
//! `common/environment.py`.

use std::{
    cmp::{Ordering, Reverse},
    collections::{BinaryHeap, HashMap, HashSet},
};

/// Times that differ by less are one.
pub const EPSILON_S: f64 = 1e-6;
/// A fork that began this long after the request it forked from had ended, and shares
/// less than `SEAM_MIN_OVERLAP` of its blocks, is no continuation of that request's chain
/// (`WEKA_SEAM_MAX_GAP_SECONDS`, `WEKA_SEAM_MIN_OVERLAP_RATIO`).
const SEAM_MAX_GAP_S: f64 = 3600.0;
const SEAM_MIN_OVERLAP: f64 = 0.5;
/// A chain of one request is a side call (`aux`) when its prompt is shorter than the
/// larger of this floor and this share of its list's longest own prompt
/// (`WEKA_AUX_ISL_FLOOR`, `WEKA_AUX_ISL_RATIO`; `WEKA_AUX_MAX_REQUESTS` is 1).
const AUX_PROMPT_FLOOR: usize = 16384;
const AUX_PROMPT_SHARE: f64 = 0.10;
/// Or when its prompt is at least the floor, its answer shorter than this and its prompt
/// more than so many times its answer (`WEKA_AUX_REDUCTION_OSL_MAX`, `_RATIO`).
const REDUCTION_ANSWER_MOST: usize = 4000;
const REDUCTION_RATIO: f64 = 20.0;
/// An answer no longer than this marks a first request as one that may be set aside
/// (`_TITLE_GEN_MAX_OUTPUT_TOKENS`).
const PREAMBLE_ANSWER_MOST: usize = 64;
/// Chains forked from one request that ran beside each other are a group from this many
/// on (`WEKA_WORKER_GROUP_MIN`).
const GROUP_LEAST: usize = 3;

/// A request of a list.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Request<'a> {
    /// Its place in the list it is recorded in.
    pub index: usize,
    /// When it began and ended, in seconds of the recording.
    pub t: f64,
    pub end: f64,
    pub model: &'a str,
    /// The numbers of its prompt's blocks.
    pub blocks: &'a [u64],
    /// Tokens of its prompt and of its answer.
    pub input: usize,
    pub output: usize,
}

/// The sessions of a list: its own, and those beside it, each with the name AgentX adds
/// to the list's own for it.
#[derive(Debug, Clone, PartialEq)]
pub struct Split<'a> {
    /// In the order AgentX sends them: the chain as it grew, and with a request that was
    /// set aside, that one and the chain by their times.
    pub own: Vec<Request<'a>>,
    pub sides: Vec<(String, Vec<Request<'a>>)>,
    /// The blocks of the first request of the list's own chain: what a prefix the
    /// recording declares is counted in.
    pub first_blocks: &'a [u64],
}

/// How a chain came to be: forked from the last request of another, or from nothing.
#[derive(Debug, Clone, Copy)]
struct Fork {
    parent: Option<usize>,
    /// The request it forked from, by its place in the list.
    from: Option<usize>,
    /// Blocks it shares with that request.
    depth: usize,
    time: f64,
}

#[derive(Debug, Clone, Default)]
struct Chain<'a> {
    requests: Vec<Request<'a>>,
    fork: Option<Fork>,
    spliced_into: Option<usize>,
    /// Its last request that has blocks.
    tail: Option<Request<'a>>,
}

impl<'a> Chain<'a> {
    fn last_with_blocks(&self) -> Option<usize> {
        let with_blocks = |request: &&Request| !request.blocks.is_empty();
        self.requests
            .iter()
            .rev()
            .find(with_blocks)
            .map(|request| request.index)
    }
}

fn by_time(a: &Request, b: &Request) -> Ordering {
    a.t.total_cmp(&b.t).then(a.index.cmp(&b.index))
}

fn shared(a: &[u64], b: &[u64]) -> usize {
    a.iter().zip(b).take_while(|(a, b)| a == b).count()
}

/// The chains of `requests`, with the chain of the first request and the others that
/// were not made part of another, in the order of their first requests.
fn detect<'a>(requests: &[Request<'a>]) -> (Vec<Chain<'a>>, usize, Vec<usize>) {
    let mut ordered = requests.to_vec();
    ordered.sort_by(by_time);
    let mut chains: Vec<Chain> = Vec::new();
    let mut chain_of: HashMap<usize, usize> = HashMap::new();
    let mut forks_from: HashMap<usize, Vec<usize>> = HashMap::new();
    let by_index: HashMap<usize, Request> = ordered.iter().map(|r| (r.index, *r)).collect();
    // A forward pass: a request goes on with a chain or forks one.
    for request in &ordered {
        let append = |chains: &mut Vec<Chain<'a>>, chain: usize| {
            chains[chain].requests.push(*request);
            if !request.blocks.is_empty() {
                chains[chain].tail = Some(*request);
            }
        };
        let target = if request.blocks.is_empty() || chains.is_empty() {
            // A request without blocks says nothing of where it belongs: it stays with
            // the first chain, which the first request founds.
            if chains.is_empty() {
                chains.push(Chain::default());
            }
            if request.blocks.is_empty() {
                chains[0].requests.push(*request);
                chain_of.insert(request.index, 0);
                continue;
            }
            Some(0)
        } else {
            let mut best: Option<(usize, usize)> = None;
            for (index, chain) in chains.iter().enumerate() {
                let Some(tail) = chain.tail else { continue };
                let length = tail.blocks.len();
                let longer = best.is_none_or(|(_, most)| length > most);
                if longer
                    && length <= request.blocks.len()
                    && tail.model == request.model
                    && tail.end <= request.t + EPSILON_S
                    && request.blocks[..length] == *tail.blocks
                {
                    best = Some((index, length));
                }
            }
            best.map(|(index, _)| index)
        };
        if let Some(target) = target {
            append(&mut chains, target);
            chain_of.insert(request.index, target);
            continue;
        }
        // The chain whose last prompt shares the most leading blocks; of two that share
        // as many, the one with the longer prompt, then the earlier chain.
        let mut parent: Option<(usize, (usize, usize))> = None;
        for (index, chain) in chains.iter().enumerate() {
            let Some(tail) = chain.tail else { continue };
            let key = (shared(tail.blocks, request.blocks), tail.blocks.len());
            if key.0 > 0 && parent.is_none_or(|(_, best)| key > best) {
                parent = Some((index, key));
            }
        }
        if parent.is_none() && chains.iter().all(|chain| chain.tail.is_none()) {
            // The first request with blocks after ones without is the first chain's.
            append(&mut chains, 0);
            chain_of.insert(request.index, 0);
            continue;
        }
        let from = parent.and_then(|(index, _)| chains[index].tail.map(|tail| tail.index));
        let depth = parent.map_or(0, |(_, (depth, _))| depth);
        let fork = Fork {
            parent: parent.map(|(index, _)| index),
            from,
            depth,
            time: request.t,
        };
        chains.push(Chain {
            fork: Some(fork),
            ..Default::default()
        });
        let new = chains.len() - 1;
        append(&mut chains, new);
        chain_of.insert(request.index, new);
        if let Some(from) = from.filter(|_| depth > 0) {
            forks_from.entry(from).or_default().push(new);
        }
    }

    // Then the chains whose last request was forked from go on with one of the forks.
    let mut alias: HashMap<usize, usize> = HashMap::new();
    let resolve = |alias: &HashMap<usize, usize>, mut chain: usize| {
        while let Some(into) = alias.get(&chain) {
            chain = *into;
        }
        chain
    };
    let mut keys: BinaryHeap<Reverse<usize>> = forks_from.keys().map(|key| Reverse(*key)).collect();
    let mut processed: HashSet<usize> = HashSet::new();
    while let Some(Reverse(from)) = keys.pop() {
        if !processed.insert(from) {
            continue;
        }
        let owner = resolve(&alias, chain_of[&from]);
        if chains[owner].last_with_blocks() != Some(from) {
            continue;
        }
        let live = |chain: &usize| chains[*chain].spliced_into.is_none();
        let registered: Vec<usize> = forks_from[&from].iter().copied().filter(live).collect();
        let last = by_index[&from];
        let eligible = |chain: &usize| {
            let (first, fork) = (chains[*chain].requests[0], chains[*chain].fork);
            let Some(fork) = fork.filter(|fork| fork.depth > 0) else {
                return false;
            };
            let far = first.t - last.end > SEAM_MAX_GAP_S
                && (fork.depth as f64 / last.blocks.len() as f64) < SEAM_MIN_OVERLAP;
            last.end <= first.t + EPSILON_S && first.model == last.model && !far
        };
        // The fork that shares the most blocks; then the earliest, then the first chain.
        let better = |a: &usize, b: &usize| {
            let (fork_a, fork_b) = (chains[*a].fork.unwrap(), chains[*b].fork.unwrap());
            (fork_a.depth.cmp(&fork_b.depth))
                .then(fork_b.time.total_cmp(&fork_a.time))
                .then(b.cmp(a))
        };
        let Some(elected) = registered.iter().copied().filter(eligible).max_by(better) else {
            continue;
        };
        let moved = chains[elected].requests.clone();
        for request in &moved {
            chain_of.insert(request.index, owner);
        }
        chains[owner].requests.extend(moved);
        chains[elected].spliced_into = Some(owner);
        alias.insert(elected, owner);
        let Some(new_last) = chains[owner].last_with_blocks() else {
            continue;
        };
        // The forks that were not taken are forks from the chain's new last request, if
        // they share blocks with it.
        let mut held_again = false;
        for chain in registered {
            if chain == elected || chains[chain].spliced_into.is_some() {
                continue;
            }
            let depth = shared(by_index[&new_last].blocks, chains[chain].requests[0].blocks);
            if let Some(fork) = chains[chain].fork.as_mut().filter(|_| depth > 0) {
                (fork.from, fork.depth, fork.parent) = (Some(new_last), depth, Some(owner));
                forks_from.entry(new_last).or_default().push(chain);
                held_again = true;
            }
        }
        if held_again {
            processed.remove(&new_last);
            keys.push(Reverse(new_last));
        }
    }
    let live = chains
        .iter_mut()
        .filter(|chain| chain.spliced_into.is_none());
    for fork in live.filter_map(|chain| chain.fork.as_mut()) {
        fork.parent = fork.parent.map(|parent| resolve(&alias, parent));
    }
    let main = resolve(&alias, chain_of[&ordered[0].index]);
    let live = |index: &usize| chains[*index].spliced_into.is_none() && *index != main;
    let mut sides: Vec<usize> = (0..chains.len()).filter(live).collect();
    sides.sort_by(|a, b| by_time(&chains[*a].requests[0], &chains[*b].requests[0]));
    (chains, main, sides)
}

/// The groups among the chains `sides`: three or more that forked from one request and
/// ran beside each other, each chain with its group and its place in it.
fn groups(chains: &[Chain], sides: &[usize]) -> HashMap<usize, (usize, usize)> {
    // (start, end, first request's place, chain) by what the chains forked from.
    type Ran = (f64, f64, usize, usize);
    let mut buckets: Vec<((usize, usize), Vec<Ran>)> = Vec::new();
    for chain in sides {
        let Some(fork) = chains[*chain].fork.filter(|fork| fork.depth > 0) else {
            continue;
        };
        let (Some(parent), Some(from)) = (fork.parent, fork.from) else {
            continue;
        };
        let requests = &chains[*chain].requests;
        let end = requests.iter().map(|r| r.end).fold(f64::MIN, f64::max);
        let ran = (requests[0].t, end, requests[0].index, *chain);
        match buckets.iter_mut().find(|(key, _)| *key == (parent, from)) {
            Some((_, bucket)) => bucket.push(ran),
            None => buckets.push(((parent, from), vec![ran])),
        }
    }
    let first = |a: &Ran, b: &Ran| a.0.total_cmp(&b.0).then(a.2.cmp(&b.2));
    let mut found: Vec<Vec<Ran>> = Vec::new();
    for (_, mut bucket) in buckets {
        // The chains that overlap in time, one after the other by their starts: a chain
        // is of the component before it while one of that component still runs.
        bucket.sort_by(first);
        let mut component: Vec<Ran> = Vec::new();
        let mut runs_until = f64::MIN;
        for ran in bucket {
            if !component.is_empty() && runs_until <= ran.0 {
                found.push(std::mem::take(&mut component));
                runs_until = f64::MIN;
            }
            runs_until = runs_until.max(ran.1);
            component.push(ran);
        }
        found.push(component);
    }
    found.retain(|component| component.len() >= GROUP_LEAST);
    found.sort_by(|a, b| first(&a[0], &b[0]));
    let mut coordinates = HashMap::new();
    for (group, component) in found.iter().enumerate() {
        for (member, ran) in component.iter().enumerate() {
            coordinates.insert(ran.3, (group, member));
        }
    }
    coordinates
}

/// The sessions AgentX makes of the requests of one list: of a recording's own requests,
/// or of those of one of its sub-agents.
pub fn split<'a>(requests: &[Request<'a>]) -> Split<'a> {
    let mut ordered = requests.to_vec();
    ordered.sort_by(by_time);
    let Some((first, rest)) = ordered.split_first() else {
        return Split {
            own: Vec::new(),
            sides: Vec::new(),
            first_blocks: &[],
        };
    };
    // A first request whose prompt starts unlike any other's is set aside if its answer
    // is short, or if none of its blocks comes again: it founds no chain.
    let set_aside = first.blocks.first().is_some_and(|start| {
        let alone = !rest.iter().any(|other| other.blocks.first() == Some(start));
        let again = || {
            let others = rest.iter().flat_map(|other| other.blocks);
            let others: HashSet<&u64> = others.collect();
            first.blocks.iter().any(|block| others.contains(block))
        };
        !rest.is_empty() && alone && (first.output <= PREAMBLE_ANSWER_MOST || !again())
    });
    let preamble = set_aside.then_some(*first);
    let detected = match set_aside {
        true => rest,
        false => &ordered[..],
    };
    let (chains, main, sides) = detect(detected);
    let main_requests = &chains[main].requests;
    let mut own = main_requests.clone();
    if let Some(first) = preamble {
        own.push(first);
        own.sort_by(by_time);
    }
    let longest = main_requests.iter().map(|r| r.input).max().unwrap_or(0);
    let model = main_requests.first().map(|first| first.model);
    let grouped = groups(&chains, &sides);
    let named = |(number, chain): (usize, &usize)| {
        let requests = chains[*chain].requests.clone();
        let first = requests[0];
        let single = requests.len() == 1;
        let small = (AUX_PROMPT_FLOOR as f64).max((AUX_PROMPT_SHARE * longest as f64).floor());
        let aux = single && (Some(first.model) != model || (first.input as f64) < small);
        let reduction = single
            && first.output > 0
            && first.output < REDUCTION_ANSWER_MOST
            && first.input >= AUX_PROMPT_FLOOR
            && first.input as f64 > REDUCTION_RATIO * first.output as f64;
        let name = match (aux || reduction, grouped.get(chain)) {
            (true, _) => format!("aux:{number:03}"),
            (false, Some((group, member))) => format!("wg:{group:03}_{member:03}"),
            (false, None) => format!("fa:{number:03}"),
        };
        (name, requests)
    };
    let with_blocks = |request: &&Request| !request.blocks.is_empty();
    Split {
        first_blocks: (main_requests.iter().find(with_blocks))
            .map_or(&[][..], |first| first.blocks),
        sides: sides.iter().enumerate().map(named).collect(),
        own,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A request of model `m` at `t` that takes a second, with a prompt of `blocks` and
    /// 100 tokens a block.
    fn request(index: usize, t: f64, blocks: &[u64]) -> Request<'_> {
        Request {
            index,
            t,
            end: t + 1.0,
            model: "m",
            blocks,
            input: 100 * blocks.len(),
            output: 500,
        }
    }

    fn places(requests: &[Request]) -> Vec<usize> {
        requests.iter().map(|request| request.index).collect()
    }

    /// The sessions as the places of their requests: the list's own, then each beside it.
    fn sessions(split: &Split) -> (Vec<usize>, Vec<(String, Vec<usize>)>) {
        let sides = split.sides.iter();
        let sides = sides.map(|(name, requests)| (name.clone(), places(requests)));
        (places(&split.own), sides.collect())
    }

    fn named(sides: &[(&str, &[usize])]) -> Vec<(String, Vec<usize>)> {
        let named = |(name, places): &(&str, &[usize])| (name.to_string(), places.to_vec());
        sides.iter().map(named).collect()
    }

    // What these tests expect is what AgentX's own code makes of the same lists.

    /// A request goes on with the chain whose last prompt its own starts with, if that
    /// one had ended and was of the same model; one that runs beside it, one of another
    /// model and one that shares nothing are sessions of their own.
    #[test]
    fn a_request_goes_on_with_the_chain_its_prompt_extends() {
        let other = Request {
            model: "small",
            ..request(3, 4.0, &[1, 2, 3, 4])
        };
        let list = [
            request(0, 0.0, &[1, 2]),
            request(1, 2.0, &[1, 2, 3]),
            // Began while the request before it ran: a worker beside the agent.
            request(2, 2.5, &[1, 2, 3, 7]),
            other,
            // Shares two blocks with every prompt so far, and is held against the longest
            // of them, the first such: the worker's, which nothing went on with. It is
            // the worker after a rewrite of its context.
            request(4, 6.0, &[1, 2, 9]),
            request(5, 8.0, &[1, 2, 3, 5]),
            request(6, 9.5, &[1, 2, 9, 9]),
            // Shares nothing with any: a call of its own.
            request(7, 11.0, &[40, 41]),
        ];
        let (own, sides) = sessions(&split(&list));
        assert_eq!(own, [0, 1, 5]);
        let expected = named(&[("fa:000", &[2, 4, 6]), ("aux:001", &[3]), ("aux:002", &[7])]);
        assert_eq!(sides, expected);
        assert_eq!(split(&list).first_blocks, [1, 2]);
        // The order the list is given in does not matter: the times do.
        let mut turned = list;
        turned.reverse();
        assert_eq!(sessions(&split(&turned)), (own, sides));
        // Of two chains whose last prompts it starts with, it goes on with the longer.
        let list = [
            request(0, 0.0, &[1, 2]),
            request(1, 0.5, &[1, 2, 3]),
            request(2, 2.0, &[1, 2, 3, 4]),
        ];
        let expected = (vec![0], named(&[("fa:000", &[1, 2])]));
        assert_eq!(sessions(&split(&list)), expected);
        // A request that begins the moment the one before it ends goes on with it; one
        // that begins a millisecond before does not.
        let then = |t: f64| {
            let list = [request(0, 0.0, &[1, 2]), request(1, t, &[1, 2, 3])];
            sessions(&split(&list)).0
        };
        assert_eq!((then(1.0), then(0.999)), (vec![0, 1], vec![0]));
    }

    /// After a rewrite of its context an agent's next prompt shares only the start of the
    /// one before: its chain goes on with it when nothing else went on with the longer
    /// prompt. Of several such forks the one that shares the most is the agent, and the
    /// rest are held against that one; a fork from a prompt that was extended after all
    /// is a session of its own; so is one that comes hours later with little in common.
    #[test]
    fn a_chain_goes_on_after_its_context_was_rewritten() {
        let rewritten = [
            request(0, 0.0, &[1, 2, 3, 4]),
            // Two forks from it: the second shares more, and is the agent.
            request(1, 2.0, &[1, 8]),
            request(2, 4.0, &[1, 2, 3, 9]),
            request(3, 6.0, &[1, 2, 3, 9, 10]),
        ];
        // The first fork is then held against the chain's new last request, which began
        // after it: it stays a session.
        let side = named(&[("aux:000", &[1])]);
        assert_eq!(sessions(&split(&rewritten)), (vec![0, 2, 3], side.clone()));
        let chained = [
            request(0, 0.0, &[1, 2, 3, 4]),
            request(1, 2.0, &[1, 2, 3, 9]),
            // A fork from the first request, which request 1 took the place of: it is
            // held against request 1, the chain's last, and goes on with the chain.
            request(2, 4.0, &[1, 2, 7]),
        ];
        assert_eq!(sessions(&split(&chained)), (vec![0, 1, 2], vec![]));
        let extended = [
            request(0, 0.0, &[1, 2, 3, 4]),
            request(1, 2.0, &[1, 2, 5]),
            request(2, 4.0, &[1, 2, 3, 4, 6]),
        ];
        assert_eq!(sessions(&split(&extended)), (vec![0, 2], side.clone()));
        // More than an hour later with one block of four in common; with two it goes on,
        // and so it does with one block an hour later to the second.
        let later = |t: f64, blocks: &[u64]| {
            let list = [request(0, 0.0, &[1, 2, 3, 4]), request(1, t, blocks)];
            sessions(&split(&list)).0
        };
        assert_eq!(later(3601.5, &[1, 9]), [0]);
        assert_eq!(later(3601.5, &[1, 2, 9]), [0, 1]);
        assert_eq!(later(3601.0, &[1, 9]), [0, 1]);
        // A fork that began before the request it forks from had ended is no rewrite, nor
        // is one of another model.
        let beside = [request(0, 0.0, &[1, 2, 3, 4]), request(1, 0.5, &[1, 2, 9])];
        assert_eq!(sessions(&split(&beside)), (vec![0], side.clone()));
        let other = Request {
            model: "small",
            ..request(1, 2.0, &[1, 2, 9])
        };
        let list = [request(0, 0.0, &[1, 2, 3, 4]), other];
        assert_eq!(sessions(&split(&list)), (vec![0], side));
    }

    /// A first request whose prompt starts unlike all others is the session's first turn
    /// and founds no chain, when its answer is short or none of its blocks comes again;
    /// with a long answer and a block that comes again it is a request like any other.
    #[test]
    fn a_first_request_of_its_own_is_set_aside() {
        let title = Request {
            output: 64,
            ..request(0, 0.0, &[90, 2])
        };
        // The second request began while the first was answered.
        let list = [title, request(1, 0.5, &[1, 2]), request(2, 3.0, &[1, 2, 3])];
        let found = split(&list);
        assert_eq!(sessions(&found), (vec![0, 1, 2], vec![]));
        // The session's own chain starts with the request after it.
        assert_eq!(found.first_blocks, [1, 2]);
        let long = Request {
            output: 65,
            ..title
        };
        let list = [long, list[1], list[2]];
        let side = named(&[("fa:000", &[1, 2])]);
        assert_eq!(sessions(&split(&list)), (vec![0], side.clone()));
        let disjoint = Request {
            blocks: &[90, 91],
            ..long
        };
        let list = [disjoint, list[1], list[2]];
        assert_eq!(sessions(&split(&list)), (vec![0, 1, 2], vec![]));
        // A first request that starts as another does is not set aside, however short.
        let alike = Request {
            blocks: &[1, 77],
            ..title
        };
        let list = [alike, list[1], list[2]];
        assert_eq!(sessions(&split(&list)), (vec![0], side));
        // The list's own session is its chain as it grew: a request without blocks is
        // put on it when it comes, before what the chain goes on with after a rewrite.
        // With a request that was set aside the session is by the times.
        let grew = [
            request(0, 0.0, &[1, 2, 3, 4]),
            request(1, 1.0, &[50]),
            request(2, 3.0, &[1, 2, 9]),
            request(3, 5.0, &[]),
        ];
        let call = named(&[("aux:000", &[1])]);
        assert_eq!(sessions(&split(&grew)), (vec![0, 3, 2], call.clone()));
        let before = Request {
            output: 10,
            ..request(9, -1.0, &[90])
        };
        let with_title = [&[before][..], &grew[..]].concat();
        assert_eq!(sessions(&split(&with_title)), (vec![9, 0, 2, 3], call));
        // One request is its list's session, and none is none.
        assert_eq!(sessions(&split(&list[..1])), (vec![0], vec![]));
        assert_eq!(sessions(&split(&[])), (vec![], vec![]));
        // A request without blocks says nothing of where it belongs: it stays with the
        // list's own session.
        let bare = [
            request(0, 0.0, &[]),
            list[1],
            request(2, 3.0, &[]),
            request(3, 5.0, &[8]),
        ];
        assert_eq!(
            sessions(&split(&bare)),
            (vec![0, 1, 2], named(&[("aux:000", &[3])]))
        );
    }

    /// What a session beside the list's own is called: a single request to another model,
    /// with a small prompt, or with a long prompt and a short answer is `aux`; three
    /// chains forked from one request that ran beside each other are a group; any other
    /// is `fa`.
    #[test]
    fn a_session_beside_is_named_as_agentx_names_it() {
        // The list's own prompts have 40,000 tokens and more: a tenth is under the floor.
        let blocks: Vec<u64> = (1000..1400).collect();
        let (second, third) = (
            [&blocks[..], &[1]].concat(),
            [&blocks[..], &[1, 2]].concat(),
        );
        // Four forks of 30,000 tokens, each with 250 blocks of the first prompt.
        let fork = |number: u64| -> Vec<u64> {
            let own = (0..50).map(|block| 5000 + 1000 * number + block);
            blocks[..250].iter().copied().chain(own).collect()
        };
        let forks = [fork(0), fork(1), fork(2), fork(3)];
        let own = [
            request(0, 0.0, &blocks),
            request(5, 20.0, &second),
            request(6, 40.0, &third),
        ];
        let forked = |index: usize, t: f64, end: f64, output: usize| Request {
            end,
            output,
            ..request(index, t, &forks[index - 1])
        };
        let names = |sides: &[Request]| -> Vec<String> {
            let list = [&own[..], sides].concat();
            let found = split(&list);
            assert_eq!(places(&found.own), [0, 5, 6]);
            found.sides.into_iter().map(|(name, _)| name).collect()
        };
        // Three that overlap, with answers of an agent's length: a group, in the order
        // they began. A fourth after they ended, forked from a later request, with an
        // answer of a thirtieth of its prompt.
        let workers = |output: usize| {
            [
                forked(1, 2.0, 9.0, output),
                forked(2, 3.0, 5.0, output),
                forked(3, 4.0, 12.0, output),
            ]
        };
        let summary = forked(4, 30.0, 31.0, 1000);
        let sides = [&workers(5000)[..], &[summary]].concat();
        assert_eq!(
            names(&sides),
            ["wg:000_000", "wg:000_001", "wg:000_002", "aux:003"]
        );
        // Two that ran beside each other are no group, nor are three of which the third
        // began when the others had ended; an answer of 4,000 tokens is an agent's.
        let agent = Request {
            output: 4000,
            ..summary
        };
        assert_eq!(
            names(&[workers(5000)[0], workers(5000)[1], agent]),
            ["fa:000", "fa:001", "fa:002"]
        );
        let after = forked(3, 9.0, 12.0, 5000);
        assert_eq!(
            names(&[workers(5000)[0], workers(5000)[1], after]),
            ["fa:000", "fa:001", "fa:002"]
        );
        // With short answers the three are side calls, whatever ran beside them.
        assert_eq!(names(&workers(1499)), ["aux:000", "aux:001", "aux:002"]);
        assert_eq!(
            names(&workers(1500)),
            ["wg:000_000", "wg:000_001", "wg:000_002"]
        );
        // To another model it is a side call whatever its prompt and its answer are.
        let other = Request {
            model: "small",
            ..agent
        };
        assert_eq!(names(&[other]), ["aux:000"]);
        // A prompt of more than twenty times its answer is one if the answer has fewer
        // than 4,000 tokens.
        let digest = |output: usize| Request {
            input: 90_000,
            output,
            ..summary
        };
        assert_eq!(names(&[digest(3999)]), ["aux:000"]);
        assert_eq!(names(&[digest(4000)]), ["fa:000"]);
        // A prompt under 16,384 tokens is a side call whatever it answers.
        let small = Request {
            input: 16383,
            ..agent
        };
        assert_eq!(names(&[small]), ["aux:000"]);
        let floor = Request {
            input: 16384,
            ..agent
        };
        assert_eq!(names(&[floor]), ["fa:000"]);
        // Under an agent with a prompt of 200,000 tokens, 19,999 are a side call's.
        let long = Request {
            input: 200_000,
            ..own[2]
        };
        let under = |input: usize| {
            let side = Request { input, ..agent };
            split(&[own[0], own[1], long, side]).sides[0].0.clone()
        };
        assert_eq!(
            (under(19_999).as_str(), under(20_000).as_str()),
            ("aux:000", "fa:000")
        );

        // Without a later request of its own the list's first request goes on with the
        // first fork that began after it ended, and that one with the next such.
        let list = [&own[..1], &workers(5000)[..], &[summary]].concat();
        let expected = named(&[("fa:000", &[2]), ("fa:001", &[3])]);
        assert_eq!(sessions(&split(&list)), (vec![0, 1, 4], expected));
    }
}
