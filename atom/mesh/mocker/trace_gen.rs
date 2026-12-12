// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! A generator of synthetic multi-turn traces. Sessions arrive by a Poisson process and
//! belong to tenants picked by a Zipf law. Every first prompt starts with a system prefix
//! all sessions share and its tenant's own; each turn then adds new tokens to the
//! session's context, after a think time. Some sessions are sub-agents, which a turn of
//! another session spawns and which start from that session's context.
//!
//! The same parameters give the same trace, byte for byte, on every host: the numbers
//! come from a splitmix64 sequence of the seed, and the logarithm and the exponential of
//! the distributions are computed here from IEEE arithmetic alone, as the precision of
//! `f64::ln` and `f64::powf` varies by platform.

use std::{f64::consts::LN_2, path::PathBuf};

use clap::Args;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::{
    run_dir::pair,
    trace::{splitmix64, Header, Tokens, Trace, Turn, VERSION},
};

type Error = Box<dyn std::error::Error + Send + Sync>;

/// The parameters of a trace. A range is `[least, most]`, drawn uniformly.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Params {
    pub seed: u64,
    /// Token ids are below this.
    pub vocab: u32,
    /// Sessions without a parent.
    pub sessions: usize,
    /// Those sessions arriving per second, by a Poisson process; 0 for all at the start.
    pub session_rate: f64,
    /// Tokens every such session's first prompt starts with: the system prompt and tools.
    pub system_tokens: usize,
    /// Tenants, of which each session has one, picked by a Zipf law; 0 for none.
    pub tenants: usize,
    /// The exponent of that law: a tenant's weight is its rank to the power of minus this.
    pub tenant_zipf: f64,
    /// Tokens of a tenant's own prefix, which follows the system prefix.
    pub tenant_tokens: usize,
    /// Turns of a session.
    pub turns: [usize; 2],
    /// New tokens of a session's first turn, after the prefixes.
    pub first_turn_tokens: [usize; 2],
    /// New tokens of each later turn: what the context grows by, with the answers.
    pub turn_tokens: [usize; 2],
    /// Tokens of a turn's answer.
    pub output_tokens: [usize; 2],
    /// The mean think time before a turn, in milliseconds; the times are exponential.
    pub think_ms: u64,
    /// Of all sessions, the share that are sub-agents: each is spawned by a turn of a
    /// session without a parent, picked uniformly, and starts from its context.
    pub subagent_share: f64,
    /// Turns of a sub-agent.
    pub subagent_turns: [usize; 2],
    /// The share of the sessions without a parent that are hot.
    pub hot_share: f64,
    /// A hot session's turns add this many times the new tokens.
    pub hot_scale: usize,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            seed: 0,
            vocab: 32_000,
            sessions: 64,
            session_rate: 4.0,
            system_tokens: 2048,
            tenants: 8,
            tenant_zipf: 1.1,
            tenant_tokens: 512,
            turns: [6, 14],
            first_turn_tokens: [1024, 6144],
            turn_tokens: [128, 1536],
            output_tokens: [32, 256],
            think_ms: 2000,
            subagent_share: 0.0,
            subagent_turns: [2, 5],
            hot_share: 0.0,
            hot_scale: 1,
        }
    }
}

/// The presets, by name.
pub const PRESETS: [&str; 5] = ["agentic", "burst", "hot", "churn", "no-reuse"];

impl Params {
    /// The parameters of a preset.
    pub fn preset(name: &str) -> Option<Self> {
        let base = Self::default();
        Some(match name {
            "agentic" => Self {
                subagent_share: 0.2,
                ..base
            },
            "burst" => Self {
                sessions: 256,
                session_rate: 0.0,
                system_tokens: 8192,
                tenants: 0,
                turns: [1, 2],
                first_turn_tokens: [64, 512],
                turn_tokens: [64, 256],
                output_tokens: [16, 64],
                think_ms: 500,
                ..base
            },
            "hot" => Self {
                system_tokens: 1024,
                tenants: 4,
                turns: [8, 16],
                first_turn_tokens: [512, 2048],
                turn_tokens: [128, 512],
                output_tokens: [32, 128],
                think_ms: 1000,
                hot_share: 0.1,
                hot_scale: 16,
                ..base
            },
            "churn" => Self {
                sessions: 256,
                session_rate: 8.0,
                system_tokens: 256,
                tenants: 0,
                turns: [3, 6],
                first_turn_tokens: [4096, 12288],
                turn_tokens: [256, 1024],
                output_tokens: [32, 128],
                think_ms: 4000,
                ..base
            },
            "no-reuse" => Self {
                sessions: 512,
                session_rate: 16.0,
                system_tokens: 0,
                tenants: 0,
                turns: [1, 1],
                first_turn_tokens: [1024, 8192],
                output_tokens: [16, 64],
                think_ms: 0,
                ..base
            },
            _ => return None,
        })
    }

    /// The parameters with those of `changes` in place of their own.
    pub fn with(&self, changes: &Map<String, Value>) -> Result<Self, Error> {
        let Value::Object(mut params) = serde_json::to_value(self)? else {
            unreachable!("parameters are an object")
        };
        params.extend(changes.clone());
        Ok(serde_json::from_value(Value::Object(params))?)
    }

    fn check(&self) -> Result<(), Error> {
        let ranges = [
            self.turns,
            self.first_turn_tokens,
            self.turn_tokens,
            self.output_tokens,
            self.subagent_turns,
        ];
        let share = |share: f64, most: f64| (0.0..=most).contains(&share);
        let usable = ranges.iter().all(|[least, most]| least <= most)
            && self.turns[0] > 0
            && self.subagent_turns[0] > 0
            && self.vocab > 0
            && self.sessions > 0
            && self.hot_scale > 0
            && self.session_rate >= 0.0
            && self.session_rate.is_finite()
            && (0.0..=8.0).contains(&self.tenant_zipf)
            && share(self.subagent_share, 0.99)
            && share(self.hot_share, 1.0);
        match usable {
            true => Ok(()),
            false => Err(format!(
                "{self:?} cannot be generated: ranges are [least, most], a session has a \
                 turn, a share is between 0 and 1, and under 1 for sub-agents"
            )
            .into()),
        }
    }
}

/// The natural logarithm of a normal positive number: of its mantissa `m` in [1, 2) as
/// `2 atanh((m - 1) / (m + 1))`, whose series converges by a factor of 9 a term.
fn ln(x: f64) -> f64 {
    let bits = x.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let mantissa = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    let z = (mantissa - 1.0) / (mantissa + 1.0);
    let (mut sum, mut power) = (0.0, z);
    for term in 0..24 {
        sum += power / (2 * term + 1) as f64;
        power *= z * z;
    }
    2.0 * sum + exponent as f64 * LN_2
}

/// `e` to the power of `x`, for results that are normal numbers: `2^k` times the Taylor
/// series of the rest, which is at most `ln 2 / 2`.
fn exp(x: f64) -> f64 {
    let k = (x / LN_2).round();
    let rest = x - k * LN_2;
    let (mut sum, mut term) = (1.0, 1.0);
    for n in 1..24 {
        term *= rest / n as f64;
        sum += term;
    }
    sum * f64::from_bits(((k as i64 + 1023) as u64) << 52)
}

/// The numbers of one purpose of a seed: each `stream` is a sequence of its own, so that
/// what one draws does not move what another does.
struct Rng(u64);

impl Rng {
    fn new(seed: u64, stream: u64) -> Self {
        let mut state = seed;
        let mut state = splitmix64(&mut state) ^ stream;
        Self(splitmix64(&mut state))
    }

    fn next(&mut self) -> u64 {
        splitmix64(&mut self.0)
    }

    /// A number in (0, 1].
    fn unit(&mut self) -> f64 {
        ((self.next() >> 11) + 1) as f64 / (1u64 << 53) as f64
    }

    fn between(&mut self, [least, most]: [usize; 2]) -> usize {
        let span = (most - least + 1) as u128;
        least + ((u128::from(self.next()) * span) >> 64) as usize
    }

    /// Milliseconds of an exponential distribution of `mean` milliseconds.
    fn exponential(&mut self, mean: f64) -> u64 {
        (-mean * ln(self.unit())).round() as u64
    }
}

// The streams of a seed.
const SYSTEM: u64 = 1;
const ARRIVALS: u64 = 2;
const TENANTS: u64 = 1 << 32;
const SESSIONS: u64 = 2 << 32;
const SUBAGENTS: u64 = 3 << 32;

/// Generates the trace of `params`.
pub fn generate(params: &Params) -> Result<Trace, Error> {
    params.check()?;
    let run = |seed: u64, tokens: usize| Tokens::Run { seed, tokens };
    // A turn after a think time, which adds new tokens of its own.
    let turn = |rng: &mut Rng, session: &str, turn: usize, scale: usize| Turn {
        session: session.into(),
        turn,
        think_ms: Some(rng.exponential(params.think_ms as f64)),
        append: vec![run(rng.next(), scale * rng.between(params.turn_tokens))],
        output_tokens: rng.between(params.output_tokens),
        ..Default::default()
    };
    // What every play of a session has: the system prefix and its tenant's.
    let shared = |tokens: Tokens| Tokens::Shared {
        shared: Box::new(tokens),
    };
    let system = shared(run(
        Rng::new(params.seed, SYSTEM).next(),
        params.system_tokens,
    ));
    // A tenant's weight is its rank to the power of minus the exponent; a session takes
    // the first tenant whose cumulative weight reaches its draw.
    let weight = |tenant: usize| exp(-params.tenant_zipf * ln((tenant + 1) as f64));
    let mut cumulative: Vec<f64> = (0..params.tenants).map(weight).collect();
    for tenant in 1..cumulative.len() {
        cumulative[tenant] += cumulative[tenant - 1];
    }
    let mut arrivals = Rng::new(params.seed, ARRIVALS);
    let mut at_ms = 0;
    let mut sessions: Vec<Vec<Turn>> = Vec::new();
    for index in 0..params.sessions {
        let rng = &mut Rng::new(params.seed, SESSIONS + index as u64);
        if params.session_rate > 0.0 {
            at_ms += arrivals.exponential(1000.0 / params.session_rate);
        }
        let draw = rng.unit() * cumulative.last().copied().unwrap_or(0.0);
        let tenant = cumulative.iter().position(|reached| *reached >= draw);
        let hot = rng.unit() <= params.hot_share;
        let scale = if hot { params.hot_scale } else { 1 };
        let count = rng.between(params.turns);
        let own = run(rng.next(), scale * rng.between(params.first_turn_tokens));
        let prefix = tenant.map(|tenant| {
            let seed = Rng::new(params.seed, TENANTS + tenant as u64).next();
            shared(run(seed, params.tenant_tokens))
        });
        let append = [Some(system.clone()), prefix, Some(own)]
            .into_iter()
            .flatten();
        let id = format!("s{index:05}");
        let mut session = vec![Turn {
            session: id.clone(),
            at_ms: Some(at_ms),
            append: append.filter(|tokens| !tokens.is_empty()).collect(),
            output_tokens: rng.between(params.output_tokens),
            ..Default::default()
        }];
        session.extend((1..count).map(|index| turn(rng, &id, index, scale)));
        sessions.push(session);
    }
    // Sub-agents follow the session that spawns them, in the order they were drawn.
    let share = params.subagent_share;
    let subagents = (params.sessions as f64 * share / (1.0 - share)).round() as u64;
    let mut spawned: Vec<Vec<Turn>> = vec![Vec::new(); params.sessions];
    for index in 0..subagents {
        let rng = &mut Rng::new(params.seed, SUBAGENTS + index);
        let parent = rng.between([0, params.sessions - 1]);
        let parent_turn = rng.between([0, sessions[parent].len() - 1]);
        let born = spawned[parent].iter().filter(|turn| turn.turn == 0).count();
        let (parent, spawned) = (&sessions[parent][0].session, &mut spawned[parent]);
        let id = format!("{parent}-a{born}");
        let count = rng.between(params.subagent_turns);
        spawned.push(Turn {
            parent: Some(parent.clone()),
            parent_turn: Some(parent_turn),
            ..turn(rng, &id, 0, 1)
        });
        spawned.extend((1..count).map(|index| turn(rng, &id, index, 1)));
    }
    let header = Header {
        trace: VERSION,
        vocab: params.vocab,
        source: json!({ "generator": params }),
    };
    let sessions = sessions.into_iter().zip(spawned);
    let turns = sessions.flat_map(|(own, spawned)| own.into_iter().chain(spawned));
    Trace::new(header, turns.collect())
}

/// `atomesh-mocker trace-gen`: writes the trace of a preset.
#[derive(Debug, Args)]
pub struct TraceGenArgs {
    /// The preset: agentic, burst, hot, churn or no-reuse.
    #[arg(long, default_value = "agentic")]
    pub preset: String,

    /// A parameter in place of the preset's, as `sessions=128` or `turns=[2,4]`; `seed=7`
    /// for another trace of the same kind.
    #[arg(long = "set", value_name = "NAME=VALUE")]
    pub changes: Vec<String>,

    /// The trace file to write; gzipped if it ends in `.gz`.
    #[arg(long)]
    pub out: PathBuf,
}

/// The parameters of `preset` with each `name=value` of `changes` in place of its own.
pub fn params(preset: &str, changes: &[String]) -> Result<Params, Error> {
    let known = || PRESETS.join(", ");
    let base = Params::preset(preset).ok_or_else(|| format!("no preset {preset}: {}", known()))?;
    let mut parsed = Map::new();
    for change in changes {
        let (name, value) = pair(change)?;
        let value = serde_json::from_str(&value).map_err(|error| format!("{change}: {error}"))?;
        parsed.insert(name, value);
    }
    base.with(&parsed)
}

pub fn command(args: TraceGenArgs) -> Result<(), Error> {
    let trace = generate(&params(&args.preset, &args.changes)?)?;
    trace.save(&args.out)?;
    println!(
        "trace={} sessions={} turns={} sha256={}",
        args.out.display(),
        trace.sessions.len(),
        trace.turns(),
        trace.digest()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trace::Session;

    /// The same parameters give the same bytes; another seed gives another trace of the
    /// same shape, and more sessions leave the first ones as they were.
    #[test]
    fn the_same_parameters_and_seed_give_the_same_trace() {
        let params = Params::preset("agentic").unwrap();
        let trace = generate(&params).unwrap();
        assert_eq!(generate(&params).unwrap().to_jsonl(), trace.to_jsonl());
        assert_eq!(Trace::from_jsonl(&trace.to_jsonl()).unwrap(), trace);
        // 64 sessions and the 16 sub-agents that make a fifth of all.
        let roots = trace.roots().len();
        assert_eq!((roots, trace.sessions.len()), (64, 80));

        let other = generate(&Params {
            seed: 1,
            ..params.clone()
        })
        .unwrap();
        assert_ne!(other.digest(), trace.digest());
        assert_eq!(other.roots().len(), 64);

        let more = Params {
            sessions: 65,
            subagent_share: 0.0,
            ..params.clone()
        };
        let fewer = Params {
            subagent_share: 0.0,
            ..params
        };
        let (more, fewer) = (generate(&more).unwrap(), generate(&fewer).unwrap());
        assert_eq!(more.sessions[..64], fewer.sessions[..]);
    }

    /// The bytes of a trace do not depend on the host or the toolchain: this digest was
    /// taken with `sha256sum` of the file `trace-gen --preset agentic --set sessions=4`
    /// writes.
    #[test]
    fn a_generated_trace_has_the_digest_it_always_had() {
        let trace = generate(&params("agentic", &["sessions=4".into()]).unwrap()).unwrap();
        assert_eq!(
            trace.digest(),
            "c73c9755f43e17ab90f29f722710829710bf4f87e58c9a092c311f217951bfed"
        );
    }

    /// What the parameters say holds of the trace: arrivals at the rate asked for, the
    /// shared prefixes at the start of every first prompt, tenants by popularity, think
    /// times of the mean asked for, sub-agents that start from a turn of their parent.
    #[test]
    fn a_trace_has_the_shape_of_its_parameters() {
        let params = Params {
            sessions: 2000,
            session_rate: 10.0,
            tenants: 4,
            tenant_zipf: 1.0,
            turns: [2, 4],
            think_ms: 300,
            subagent_share: 0.2,
            ..Params::default()
        };
        let trace = generate(&params).unwrap();
        let roots: Vec<&Session> = trace
            .roots()
            .into_iter()
            .map(|root| &trace.sessions[root])
            .collect();
        // 2000 arrivals at 10 a second take 200 s, within a few percent.
        let last = roots.last().unwrap().turns[0].at_ms.unwrap();
        assert!((185_000..215_000).contains(&last), "{last}");
        let arrivals: Vec<u64> = roots
            .iter()
            .map(|root| root.turns[0].at_ms.unwrap())
            .collect();
        assert!(arrivals.windows(2).all(|pair| pair[0] <= pair[1]));

        let system = &roots[0].turns[0].append[0];
        assert_eq!(system.len(), 2048);
        // The sessions of a tenant are those that start with its prefix.
        let mut by_tenant: Vec<(&Tokens, usize)> = Vec::new();
        for root in &roots {
            let first = &root.turns[0];
            assert_eq!((&first.append[0], first.append.len()), (system, 3));
            assert_eq!(first.append[1].len(), 512);
            match by_tenant
                .iter_mut()
                .find(|(prefix, _)| *prefix == &first.append[1])
            {
                Some((_, sessions)) => *sessions += 1,
                None => by_tenant.push((&first.append[1], 1)),
            }
            assert!((2..=4).contains(&root.turns.len()));
            let later = root.turns.iter().skip(1);
            assert!(later
                .clone()
                .all(|turn| turn.at_ms.is_none() && turn.keep.is_none()));
        }
        // Four tenants, each with a prefix of its own, of weights 1, 1/2, 1/3, 1/4 of
        // 2000 sessions: 960, 480, 320, 240.
        let mut by_tenant: Vec<usize> = by_tenant.iter().map(|(_, sessions)| *sessions).collect();
        by_tenant.sort_unstable_by(|a, b| b.cmp(a));
        let expected = [960.0, 480.0, 320.0, 240.0];
        assert_eq!(by_tenant.len(), expected.len(), "{by_tenant:?}");
        for (count, expected) in by_tenant.iter().zip(expected) {
            assert!(
                (*count as f64 - expected).abs() < 0.15 * expected,
                "{by_tenant:?}"
            );
        }
        let thinks: Vec<u64> = trace
            .sessions
            .iter()
            .flat_map(|session| &session.turns)
            .filter_map(|turn| turn.think_ms)
            .collect();
        let mean = thinks.iter().sum::<u64>() as f64 / thinks.len() as f64;
        assert!((270.0..330.0).contains(&mean), "{mean}");

        let children: Vec<&Session> = trace
            .sessions
            .iter()
            .filter(|session| session.parent.is_some())
            .collect();
        assert_eq!(children.len(), 500);
        // Their parents' turns are any of the two to four, not the first alone.
        let later = |child: &&&Session| child.parent.unwrap().1 > 0;
        let later = children.iter().filter(later).count();
        assert!((250..450).contains(&later), "{later}");
        for child in children {
            let (parent, turn) = child.parent.unwrap();
            assert!(trace.sessions[parent].spawns[turn]
                .iter()
                .any(|spawned| trace.sessions[*spawned].id == child.id));
            let first = &child.turns[0];
            assert_eq!((first.keep, first.at_ms), (None, None));
            assert!(child
                .id
                .starts_with(&format!("{}-a", trace.sessions[parent].id)));
        }
    }

    /// Each preset generates, and is what its name says.
    #[test]
    fn the_presets_are_what_they_are_named_for() {
        let traces: Vec<Trace> = PRESETS
            .iter()
            .map(|name| generate(&Params::preset(name).unwrap()).unwrap())
            .collect();
        let [agentic, burst, hot, churn, no_reuse] = &traces[..] else {
            panic!("five presets");
        };
        assert!(agentic
            .sessions
            .iter()
            .any(|session| session.parent.is_some()));
        // A burst: every session at the start, on one prefix of 8192 tokens.
        let first = |session: &Session| session.turns[0].clone();
        assert!(burst
            .sessions
            .iter()
            .all(|session| first(session).at_ms == Some(0)));
        let prefix = first(&burst.sessions[0]).append[0].clone();
        assert!(burst
            .sessions
            .iter()
            .all(|session| first(session).append[0] == prefix));
        assert_eq!(prefix.len(), 8192);
        // Hot sessions: some first prompts 16 times as long as the others can be.
        let own = |session: &Session| first(session).append.last().unwrap().len();
        let long = hot
            .sessions
            .iter()
            .filter(|session| own(session) > 2048)
            .count();
        assert!((1..20).contains(&long), "{long}");
        // Churn: over two million tokens of context no two sessions share.
        let distinct: usize = churn.sessions.iter().map(own).sum();
        assert!(distinct > 2_000_000, "{distinct}");
        // No reuse: single turns that start with nothing in common.
        assert!(no_reuse
            .sessions
            .iter()
            .all(|session| session.turns.len() == 1 && first(session).append.len() == 1));
        assert!(Params::preset("other").is_none());
    }

    /// A parameter is changed by name, and a name or a value the generator does not
    /// know is refused.
    #[test]
    fn a_parameter_is_changed_by_name() {
        let changed = params("burst", &["sessions=3".into(), "turns=[2,2]".into()]).unwrap();
        assert_eq!(
            (changed.sessions, changed.turns, changed.system_tokens),
            (3, [2, 2], 8192)
        );
        assert!(params("burst", &["session=3".into()])
            .unwrap_err()
            .to_string()
            .contains("unknown field"));
        assert!(params("burst", &["sessions".into()]).is_err());
        assert!(params("bursts", &[])
            .unwrap_err()
            .to_string()
            .contains("agentic, burst"));
        let backwards = Params {
            turns: [3, 2],
            ..Params::default()
        };
        assert!(generate(&backwards).is_err());
        let all = Params {
            subagent_share: 1.0,
            ..Params::default()
        };
        assert!(generate(&all).is_err());
    }

    /// The logarithm and the exponential agree with the platform's to its last digits.
    #[test]
    fn the_distributions_use_their_own_logarithm() {
        for x in [1e-16, 0.001, 0.5, 1.0, 1.5, 2.0, 7.0, 1e6] {
            assert!(
                (ln(x) - x.ln()).abs() <= 1e-13 * x.ln().abs().max(1.0),
                "ln {x}"
            );
        }
        for x in [-40.0, -3.3, -0.2, 0.0, 0.3, 1.0, 12.5] {
            assert!((exp(x) - x.exp()).abs() <= 1e-13 * x.exp(), "exp {x}");
        }
        let mut rng = Rng::new(7, 0);
        let draws: Vec<usize> = (0..1000).map(|_| rng.between([3, 5])).collect();
        assert!(draws.iter().all(|draw| (3..=5).contains(draw)));
        assert!([3, 4, 5].iter().all(|value| draws.contains(value)));
        assert_ne!(Rng::new(7, 0).next(), Rng::new(7, 1).next());
    }
}
