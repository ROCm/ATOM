// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! `atomesh-mocker calibrate`: the calibration tables of the virtual workers' service-time
//! model, fitted from the run directory of a recorded run.
//!
//! Of a P/D run it writes a table for the prefill units and one for the decode units, of
//! a run of regular workers one table, each with the fingerprint of the serving
//! configuration it was fitted on, and beside them `calibration.md`: what every number
//! was taken from, what was assumed, and the residual, which is the run's own requests
//! replayed through the tables on the workers' own models, each on the unit the run's
//! decision records say it went to, and set against the engines' histograms.
//!
//! It is a subcommand, not a script, because the residual has to run the service-time
//! model the workers run, not a second copy of it.

mod fit;
mod recorded;
mod residual;
#[cfg(test)]
mod tests;

use std::{
    fmt::Write as _,
    path::{Path, PathBuf},
};

use clap::Parser;

use self::{
    fit::{Fitted, Measured, Names, Serving, Step, StepFrom, Times},
    recorded::{Chains, Decisions, RunConfig, Sent, StepLogs},
    residual::{Legs, Pool, Replayed},
};
use crate::service_model::Calibration;

#[derive(Debug, Parser)]
pub struct CalibrateArgs {
    /// The run directory: config.md, metrics/ and bench/, engine/ where the run has step
    /// logs and router/ where it has decision records.
    run: PathBuf,

    /// Where the tables and calibration.md are written.
    #[arg(long)]
    out: PathBuf,

    /// How the prefill units spread the model over devices, as dep2x4r; by default the
    /// run block's prefill_parallelism. The units of a run of regular workers take the
    /// prefill units' limits, and the decode units' are not asked for.
    #[arg(long)]
    prefill_parallelism: Option<String>,

    /// Prompt tokens a prefill unit computes in one step at most; by default the run
    /// block's prefill_max_num_batched_tokens.
    #[arg(long)]
    prefill_max_num_batched_tokens: Option<usize>,

    /// Requests a prefill unit runs at once; by default the run block's
    /// prefill_max_num_seqs, else its max_num_seqs.
    #[arg(long)]
    prefill_max_num_seqs: Option<usize>,

    /// Tokens of one step a single prompt gets at most in a prefill unit that has other
    /// requests (vLLM's --long-prefill-token-threshold); by default the run block's
    /// prefill_long_prefill_token_threshold, else 0, no bound.
    #[arg(long)]
    prefill_long_prefill_token_threshold: Option<usize>,

    /// How the decode units spread the model over devices; by default the run block's
    /// decode_parallelism.
    #[arg(long)]
    decode_parallelism: Option<String>,

    /// Prompt tokens a decode unit computes in one step at most; by default the run
    /// block's decode_max_num_batched_tokens.
    #[arg(long)]
    decode_max_num_batched_tokens: Option<usize>,

    /// Requests a decode unit runs at once; by default the run block's
    /// decode_max_num_seqs, else its max_num_seqs.
    #[arg(long)]
    decode_max_num_seqs: Option<usize>,

    /// The prefill units that step together, as `prefill-0+prefill-1 prefill-2+prefill-3`
    /// for the DP ranks of an engine that run every step in lockstep; by default the run
    /// block's step_groups. A unit is named as the residual names it, or by its scrape
    /// target where the target is one unit.
    #[arg(long)]
    step_groups: Option<String>,

    /// The points of a prefill step, as `1:117,16384:315` for 117 ms at one token and
    /// 315 ms at 16384, where they are known from the engine itself: the tables then
    /// carry them in place of the step read from a step log or fitted from the series.
    #[arg(long)]
    prefill_step_ms: Option<StepPoints>,

    /// Seconds of a bin of the prefill step's fit from the series; fewer for a run of a
    /// few minutes.
    #[arg(long, default_value_t = 60.0)]
    bin_secs: f64,

    /// Write the tables without the residual, which replays every request of the run.
    #[arg(long, default_value_t = false)]
    no_residual: bool,

    /// How the router sent the two legs of a request of a P/D run: `at-once`, as to vLLM
    /// engines, or `relayed`, the decode leg when the prefill engine has answered, as to
    /// ATOM engines. By default by the run block's backend, which for `mocker` does not
    /// say what kind its pairs were of.
    #[arg(long)]
    legs: Option<LegsSent>,

    /// Replay the run through this table in place of the fitted one of the units that
    /// compute the prompt, as the table the run's virtual workers were given: the residual
    /// is then of the replay alone, without the fit.
    #[arg(long)]
    replay_prefill_table: Option<PathBuf>,

    /// As --replay-prefill-table, for the decode units.
    #[arg(long)]
    replay_decode_table: Option<PathBuf>,
}

/// How a router sends the legs of a P/D request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
enum LegsSent {
    AtOnce,
    Relayed,
}

/// The engines' limits of a run, which a flag gives or else the run block, and where each
/// came from, for the notes.
struct Limits {
    serving: [Serving; 2],
    step_groups: Option<String>,
    flags: Vec<&'static str>,
    keys: Vec<&'static str>,
}

impl Limits {
    /// The limits of the prefill and of the decode units, or with `whole` those of the
    /// units of a run of regular workers, twice.
    fn of(args: &CalibrateArgs, config: &RunConfig, whole: bool) -> Result<Self, String> {
        let (mut flags, mut keys) = (Vec::new(), Vec::new());
        // The flag's value, else that of the first of the run block's `named` keys.
        fn limit<T: std::str::FromStr + Clone>(
            flag: (&'static str, &Option<T>),
            config: &RunConfig,
            named: &[&'static str],
            whence: (&mut Vec<&'static str>, &mut Vec<&'static str>),
        ) -> Result<Option<T>, String> {
            if let Some(given) = flag.1 {
                whence.0.push(flag.0);
                return Ok(Some(given.clone()));
            }
            for key in named {
                let Ok(value) = config.get(key) else {
                    continue;
                };
                let unread = || format!("config.md: `{key}` is '{value}', which cannot be read");
                whence.1.push(*key);
                return value.parse().map(Some).map_err(|_| unread());
            }
            Ok(None)
        }
        let needed = |key: &str, flag: &str| {
            format!("config.md: the run block has no `{key}`; say it there or give {flag}")
        };
        macro_rules! limit {
            ($flag:literal, $given:expr, $($key:literal),+) => {
                limit(($flag, $given), config, &[$($key),+], (&mut flags, &mut keys))?
            };
        }
        let prefill = Serving {
            parallelism: limit!(
                "--prefill-parallelism",
                &args.prefill_parallelism,
                "prefill_parallelism"
            )
            .ok_or_else(|| needed("prefill_parallelism", "--prefill-parallelism"))?,
            max_num_seqs: limit!(
                "--prefill-max-num-seqs",
                &args.prefill_max_num_seqs,
                "prefill_max_num_seqs",
                "max_num_seqs"
            )
            .ok_or_else(|| needed("prefill_max_num_seqs", "--prefill-max-num-seqs"))?,
            max_num_batched_tokens: limit!(
                "--prefill-max-num-batched-tokens",
                &args.prefill_max_num_batched_tokens,
                "prefill_max_num_batched_tokens"
            )
            .ok_or_else(|| {
                needed(
                    "prefill_max_num_batched_tokens",
                    "--prefill-max-num-batched-tokens",
                )
            })?,
            long_prefill_token_threshold: limit!(
                "--prefill-long-prefill-token-threshold",
                &args.prefill_long_prefill_token_threshold,
                "prefill_long_prefill_token_threshold"
            )
            .unwrap_or(0),
        };
        let step_groups = limit!("--step-groups", &args.step_groups, "step_groups");
        if whole {
            return Ok(Self {
                serving: [prefill.clone(), prefill],
                step_groups,
                flags,
                keys,
            });
        }
        let decode = Serving {
            parallelism: limit!(
                "--decode-parallelism",
                &args.decode_parallelism,
                "decode_parallelism"
            )
            .ok_or_else(|| needed("decode_parallelism", "--decode-parallelism"))?,
            max_num_seqs: limit!(
                "--decode-max-num-seqs",
                &args.decode_max_num_seqs,
                "decode_max_num_seqs",
                "max_num_seqs"
            )
            .ok_or_else(|| needed("decode_max_num_seqs", "--decode-max-num-seqs"))?,
            max_num_batched_tokens: limit!(
                "--decode-max-num-batched-tokens",
                &args.decode_max_num_batched_tokens,
                "decode_max_num_batched_tokens"
            )
            .ok_or_else(|| {
                needed(
                    "decode_max_num_batched_tokens",
                    "--decode-max-num-batched-tokens",
                )
            })?,
            long_prefill_token_threshold: 0,
        };
        Ok(Self {
            serving: [prefill, decode],
            step_groups,
            flags,
            keys,
        })
    }
}

/// The `[tokens, ms]` points of a step, in rising order of tokens.
#[derive(Debug, Clone)]
struct StepPoints(Vec<(usize, f64)>);

impl std::str::FromStr for StepPoints {
    type Err = String;

    fn from_str(points: &str) -> Result<Self, String> {
        let point = |point: &str| {
            let (tokens, ms) = point.split_once(':')?;
            Some((tokens.trim().parse().ok()?, ms.trim().parse().ok()?))
        };
        let points: Option<Vec<(usize, f64)>> = points.split(',').map(point).collect();
        let points = points.ok_or("points are `tokens:ms`, separated by commas")?;
        Ok(Self(points))
    }
}

/// The group each unit of `pool` steps in, by its place in `groups` (`unit+unit unit+unit`);
/// None for a unit that is named in no group and steps on its own.
fn step_groups(groups: &str, pool: &[Measured]) -> Result<Vec<Option<usize>>, String> {
    let mut of_unit = vec![None; pool.len()];
    for (group, units) in groups.split_whitespace().enumerate() {
        for name in units.split('+') {
            let named =
                |unit: &Measured| unit.name == name || unit.name.split('/').next() == Some(name);
            let units: Vec<usize> = (0..pool.len()).filter(|unit| named(&pool[*unit])).collect();
            let [unit] = units[..] else {
                let known: Vec<&str> = pool.iter().map(|unit| unit.name.as_str()).collect();
                return Err(format!(
                    "the step groups name `{name}`, which is not one unit of the run that \
                     prefills ({})",
                    known.join(", ")
                ));
            };
            of_unit[unit] = Some(group);
        }
    }
    Ok(of_unit)
}

/// A run as read for the fit and the residual.
struct Recorded {
    config: RunConfig,
    names: Names,
    /// The units that compute the prompt: the prefill units of a P/D run or, with `whole`,
    /// the units of a run of regular workers, which serve a request whole.
    prefill: Vec<Measured>,
    decode: Vec<Measured>,
    whole: bool,
    sent: Vec<Sent>,
    /// How far the least time a request took to its decision row is below the first
    /// percentile of those times, in ms, where the run has such rows.
    clock_gap_ms: Option<f64>,
}

impl Recorded {
    /// The role of the units that compute the prompt, which is their pool in the records.
    fn role(&self) -> &'static str {
        match self.whole {
            true => "regular",
            false => "prefill",
        }
    }
}

pub fn command(args: CalibrateArgs) -> Result<(), String> {
    let config = RunConfig::read(&args.run)?;
    let names = Names::of(config.get("backend")?)?;
    let units = recorded::units(&args.run, &names.all())?;
    let pool = |role: &str| units.get(role).filter(|units| !units.is_empty());
    // A P/D run has prefill and decode units; a run of regular workers has neither.
    let none = Vec::new();
    let (whole, prefill_units, decode_units) =
        match (pool("prefill"), pool("decode"), pool("regular")) {
            (Some(prefill), Some(decode), _) => (false, &prefill[..], &decode[..]),
            (None, None, Some(regular)) => (true, &regular[..], &none[..]),
            (prefill, _, _) => {
                let role = if prefill.is_some() {
                    "decode"
                } else {
                    "prefill"
                };
                return Err(format!(
                    "metrics/ has no scrape target of role `{role}`: a P/D run has both, and a \
                     run of regular workers has targets of role `regular` alone"
                ));
            }
        };
    let legs = match (whole, args.legs) {
        (true, None) => Legs::Whole,
        (false, None) => match config.get("backend")? {
            // Virtual workers stand for engines of either kind.
            "mocker" => {
                return Err(
                    "config.md: the backend `mocker` does not say how the router sent \
                            the two legs of a request; give --legs at-once for pairs of the \
                            vLLM kind, --legs relayed for pairs of the ATOM kind"
                        .into(),
                )
            }
            backend => Legs::of(backend),
        },
        (false, Some(LegsSent::AtOnce)) => Legs::AtOnce,
        (false, Some(LegsSent::Relayed)) => Legs::Relayed,
        (true, Some(_)) => {
            return Err(
                "--legs is for a P/D run: the units of this run serve a request \
                        whole"
                    .into(),
            )
        }
    };
    if whole && args.replay_decode_table.is_some() {
        return Err("--replay-decode-table is for a P/D run: this run has no decode units".into());
    }
    let limits = Limits::of(&args, &config, whole)?;
    let serving = &limits.serving;
    // The router's decision records: where and when it sent each request on and, of a
    // run of chats, the requests' chains, which the residual needs.
    let chains = !args.no_residual && !Chains::in_bench(&args.run);
    let decisions = Decisions::read(&args.run, chains)?;
    let rows = recorded::rows(&args.run)?;
    let (mut sent, left_out) = (rows.sent, (rows.unanswered, rows.incomplete));
    let clock_gap_ms = decisions.as_ref().and_then(|decisions| {
        let pool = if whole { "regular" } else { "prefill" };
        decisions.routed(&mut sent, pool)
    });
    let recorded = Recorded {
        prefill: fit::measured(prefill_units, &names, config.window)?,
        decode: fit::measured(decode_units, &names, config.window)?,
        sent,
        clock_gap_ms,
        whole,
        names,
        config,
    };
    let window = recorded.config.window;
    let groups = match &limits.step_groups {
        Some(groups) => step_groups(groups, &recorded.prefill)?,
        None => vec![None; recorded.prefill.len()],
    };
    // The step: from the engines' step logs where the run has them, else from the series.
    let named: Vec<String> = recorded
        .prefill
        .iter()
        .map(|unit| unit.name.clone())
        .collect();
    let budget = serving[0].max_num_batched_tokens;
    let (logged, unread) = match recorded::step_logs(&args.run, &named)? {
        StepLogs::Read(logs) => (
            Some(fit::step_from_log(&logs, window, &groups, budget)?),
            None,
        ),
        // Files that are named as step logs and are of no prefill unit: the step is not
        // theirs, and the notes and the terminal say so.
        StepLogs::None { unread, looked_for } if !unread.is_empty() => {
            let unread = format!(
                "`engine/` has step logs that are of no prefill unit of the run and were not \
                 read: {}. A unit's log is named {}. The step is not the engines': it is \
                 fitted from the series, or given.",
                unread.join(", "),
                looked_for.join(", ")
            );
            eprintln!("calibrate: {unread}");
            (None, Some(unread))
        }
        StepLogs::None { .. } => (None, None),
    };
    let given = args.prefill_step_ms.as_ref().map(|points| &points.0[..]);
    let from = match (given, &logged) {
        (Some(points), _) => StepFrom::Given(points),
        (None, Some(logged)) => StepFrom::Log(logged),
        (None, None) => StepFrom::Series,
    };
    let step = fit::step(prefill_units, &recorded.names, window, args.bin_secs);
    // A run whose series give no fit can still have its step from a log or the flags.
    let step = match (step, &from) {
        (Ok(step), _) => step,
        (Err(error), StepFrom::Series) => return Err(error),
        (Err(_), _) => Step::none(&recorded.names),
    };
    // A step fitted from the series holds a unit's wait for the units it steps with
    // already: replayed in step groups it would count that wait twice.
    let ungrouped = matches!(from, StepFrom::Series) && args.replay_prefill_table.is_none();
    let fitted = fit::tables(
        &recorded.config,
        step,
        &recorded.prefill,
        &recorded.decode,
        &recorded.sent,
        [&serving[0], &serving[1]],
        legs,
        from,
    )?;
    let mut tables = vec![(
        format!("calibration_{}.json", recorded.role()),
        &fitted.prefill,
    )];
    if !whole {
        tables.push(("calibration_decode.json".to_string(), &fitted.decode));
    }
    for (_, table) in &tables {
        table.usable()?;
    }
    let files: Vec<String> = tables.iter().map(|(file, _)| format!("`{file}`")).collect();
    let mut notes = String::new();
    let _ = writeln!(notes, "# Calibration from {}\n", args.run.display());
    let _ = writeln!(
        notes,
        "Written by `atomesh-mocker calibrate`. Tables: {}.\n",
        files.join(", ")
    );
    let _ = writeln!(notes, "## What was fitted from what\n");
    if let Some(unread) = &unread {
        let _ = writeln!(notes, "- {unread}");
    }
    for note in &fitted.notes {
        let _ = writeln!(notes, "{note}");
    }
    let _ = writeln!(
        notes,
        "- The client's rows: {} answered requests are read; {} rows of another status than \
         200 and {} of status 200 without `t_start_ms` or `prompt_tokens` are left out.",
        recorded.sent.len(),
        left_out.0,
        left_out.1
    );
    let said = |what: &[&str]| match what.is_empty() {
        true => "none".to_string(),
        false => what.join(", "),
    };
    let whence = format!(
        "From the run block: {}. Given on the command line: {}.",
        said(&limits.keys),
        said(&limits.flags)
    );
    let _ = match whole {
        true => writeln!(
            notes,
            "- Not fitted: the fingerprint's parallelism ({}) and scheduler limits ({} requests \
             at once, {} tokens a step, {} tokens of a step for one prompt, 0 for no bound). \
             {whence}",
            serving[0].parallelism,
            serving[0].max_num_seqs,
            serving[0].max_num_batched_tokens,
            serving[0].long_prefill_token_threshold,
        ),
        false => writeln!(
            notes,
            "- Not fitted: the fingerprints' parallelism ({}, {}) and scheduler limits ({} and \
             {} requests at once, {} and {} tokens a step, {} tokens of a step for one prompt of \
             a prefill unit, 0 for no bound). {whence}",
            serving[0].parallelism,
            serving[1].parallelism,
            serving[0].max_num_seqs,
            serving[1].max_num_seqs,
            serving[0].max_num_batched_tokens,
            serving[1].max_num_batched_tokens,
            serving[0].long_prefill_token_threshold,
        ),
    };
    if let Some(named) = &limits.step_groups {
        let _ = match ungrouped {
            false => writeln!(
                notes,
                "- Not fitted: the units that step together ({named}). In the replay a step \
                 of such units lasts as long as the longest of their batches."
            ),
            true => writeln!(
                notes,
                "- The units that step together ({named}) step each on its own in the replay: \
                 the step is fitted from the series, and a step fitted from the queue and \
                 prefill histograms already holds a unit's wait for the unit beside it. \
                 Grouped, the replay would count that wait twice; step logs of the units \
                 give a step that can be grouped."
            ),
        };
    }
    let groups = match ungrouped {
        true => vec![None; recorded.prefill.len()],
        false => groups,
    };
    match args.no_residual {
        true => {
            let _ = writeln!(notes, "\n## Residual\n\nNot computed (`--no-residual`).");
        }
        false => {
            let replayed = residual_of(&args, &recorded, &fitted, legs, groups, decisions)?;
            notes.push_str(&replayed);
        }
    }
    // The tables and their notes are written together, when the residual is known: a
    // run that cannot be replayed leaves no table without its notes.
    std::fs::create_dir_all(&args.out)
        .map_err(|error| format!("{}: {error}", args.out.display()))?;
    for (file, table) in &tables {
        let json = serde_json::to_string_pretty(table).map_err(|error| error.to_string())?;
        write(&args.out.join(file), &(json + "\n"))?;
    }
    write(&args.out.join("calibration.md"), &notes)?;
    println!(
        "wrote {} and calibration.md to {}",
        files.join(", "),
        args.out.display()
    );
    Ok(())
}

fn write(path: &Path, text: &str) -> Result<(), String> {
    std::fs::write(path, text).map_err(|error| format!("{}: {error}", path.display()))
}

/// How the legs of a replay were placed, for the notes.
struct Placed {
    /// Why the rule placed every leg, where the run's records did not.
    by_rule: Option<String>,
    /// The pools the records placed.
    pools: Vec<PlacedPool>,
}

/// A pool whose legs the run's records placed.
struct PlacedPool {
    name: &'static str,
    /// The records' name of each of its units, in the order of the scrapes' units.
    units: Vec<String>,
    /// How the units of the records were matched with the scrapes'.
    matched: String,
    /// For each request of the run, the unit its leg went to by its rows, if it has one.
    legs: Vec<Option<usize>>,
}

/// What the notes say of a replay beside its figures.
struct Said {
    /// The tables the replay ran on, and the time the one of the units that compute the
    /// prompt takes before an engine sees a prompt.
    tables: String,
    read_ms: f64,
    /// Where the chains came from, and the tokens of a block of theirs.
    chains: &'static str,
    block: usize,
    /// The caches of the units that compute the prompt.
    caches: String,
    placed: Placed,
}

/// Each unit of the records of a pool, with the units of the scrapes that it is.
type Matched = Vec<(String, Vec<usize>)>;

/// The units of the scrapes that each unit of the records of `pool` is, and how they
/// were matched. The run block says it where it has `unit_targets`, each unit of the
/// records with its scrape target. Else both are taken in the order of their names, a
/// worker's URL and then its rank beside a scrape target and then its rank: unit by
/// unit where they are as many, and a unit of the records for a scrape target where
/// those are as many, as a server whose DP ranks its router does not tell apart.
fn units_in_records(
    decisions: &Decisions,
    pool: &str,
    measured: &[Measured],
    config: &RunConfig,
) -> Result<(Matched, String), String> {
    let named = decisions.units(pool);
    let target = |unit: &Measured| unit.name.split('/').next().unwrap_or("").to_string();
    let mut targets: Vec<String> = measured.iter().map(target).collect();
    targets.dedup();
    let units_of = |of: &str| -> Vec<usize> {
        let of_target = |unit: &usize| target(&measured[*unit]) == of;
        (0..measured.len()).filter(of_target).collect()
    };
    let stated = config.get("unit_targets").unwrap_or("");
    let stated: std::collections::HashMap<&str, &str> = stated
        .split_whitespace()
        .filter_map(|pair| pair.rsplit_once('='))
        .collect();
    // The scrape target the run block states for a unit of the records, if it is one of
    // the pool's.
    let by_block = |unit: &str| -> Option<&str> {
        let of = *stated.get(unit)?;
        targets.iter().any(|target| target == of).then_some(of)
    };
    let own = |unit: &str, units: Vec<usize>| (unit.to_string(), units);
    if !named.is_empty() && named.iter().all(|unit| by_block(unit).is_some()) {
        let units = named.iter().map(|unit| own(unit, units_of(stated[unit])));
        let how = "as the run block's `unit_targets` says";
        return Ok((units.collect(), how.to_string()));
    }
    let in_order = "in the order of their names";
    if named.len() == measured.len() {
        let units = named
            .iter()
            .enumerate()
            .map(|(at, unit)| own(unit, vec![at]));
        return Ok((units.collect(), format!("{in_order}, unit by unit")));
    }
    if named.len() == targets.len() {
        let units = named.iter().zip(&targets);
        let units = units.map(|(unit, target)| own(unit, units_of(target)));
        let how = format!("{in_order}, a unit of the records with a scrape target");
        return Ok((units.collect(), how));
    }
    Err(format!(
        "its decision records name {} units of the pool `{pool}` and its scrapes have {} \
         units of {} targets, so that a unit of the records cannot be matched with its scrapes",
        named.len(),
        measured.len(),
        targets.len()
    ))
}

/// The residual's section of the notes: the replay of the run's requests, unit by unit
/// beside the engines' histograms.
fn residual_of(
    args: &CalibrateArgs,
    recorded: &Recorded,
    fitted: &Fitted,
    legs: Legs,
    groups: Vec<Option<usize>>,
    mut decisions: Option<Decisions>,
) -> Result<String, String> {
    let (run, config) = (&args.run, &recorded.config);
    // The chains: the bench's, or those the decision records carry of a run of chats.
    let (mut chains, chains_from) = match (Chains::read(run)?, &mut decisions) {
        (Some(chains), _) => (chains, "`bench/chains.jsonl` has"),
        (None, Some(decisions)) if !decisions.chains.is_empty() => (
            std::mem::take(&mut decisions.chains),
            "the run's decision records have",
        ),
        _ => {
            return Err(
                "bench/chains.jsonl[.gz] is missing, and the run has no decision records with \
                 the requests' block chains: the residual needs the chains to know what each \
                 request misses"
                    .into(),
            )
        }
    };
    // A block of the chains is worth the tokens of the prompts it was hashed from.
    // Read from every fiftieth request, and from the first that has a chain.
    let (mut tokens, mut blocks) = (0.0, 0.0);
    for (index, request) in recorded.sent.iter().enumerate() {
        if index % 50 != 0 && blocks > 0.0 {
            continue;
        }
        if let Some(chain) = chains
            .chain(&request.request_id)
            .filter(|chain| !chain.is_empty())
        {
            tokens += request.prompt_tokens as f64;
            blocks += chain.len() as f64;
        }
    }
    if blocks == 0.0 {
        return Err("the run's chains have none of a request of bench/requests.jsonl".into());
    }
    let block = chains
        .block_tokens
        .unwrap_or((tokens / blocks).round() as usize)
        .max(1);
    let scale = config.number("block_tokens")? / block as f64;
    let blocks_of = |key: &str| Ok::<usize, String>((config.number(key)? * scale) as usize);
    // The device tier of a unit: without a bound where the run block states none.
    let capacity_blocks = match config.get("kv_capacity_blocks") {
        Ok("unbounded") | Err(_) => None,
        Ok(_) => Some(blocks_of("kv_capacity_blocks")?),
    };
    // The tier below it, one for each unit: none where the run block states none. A tier
    // that units share, as the run block of a scenario says of a worker's DP ranks, is
    // not one for each unit, and the replay has no other.
    let lower_blocks = match config.get("lower_tier_blocks") {
        Err(_) => None,
        Ok("unbounded") => Some(usize::MAX),
        Ok(stated) if stated.split_whitespace().count() > 1 => {
            return Err(format!(
                "config.md: `lower_tier_blocks` is '{stated}': the replay models a lower tier \
                 of each unit alone, a number of blocks or `unbounded`, and not one that units \
                 share. `--no-residual` writes the tables without the replay"
            ))
        }
        Ok(_) => Some(blocks_of("lower_tier_blocks")?),
    };
    let blocks = |blocks: Option<usize>, none: &str| match blocks {
        None => none.to_string(),
        Some(usize::MAX) => "blocks without a bound".to_string(),
        Some(blocks) => format!("{blocks} blocks"),
    };
    let caches = format!(
        "Each {} unit has a device tier of {} and {} of its own, in blocks of {block} tokens.",
        recorded.role(),
        blocks(capacity_blocks, "blocks without a bound"),
        match lower_blocks {
            None => "no lower tier".to_string(),
            lower => format!("a lower tier of {}", blocks(lower, "")),
        }
    );
    // The tables of the replay: the fitted ones, or those given in their place.
    let mut given = Vec::new();
    let mut table = |path: &Option<PathBuf>, fitted: &Calibration, units: &str| {
        let Some(path) = path else {
            return Ok(fitted.clone());
        };
        let named = |error: &dyn std::fmt::Display| format!("{}: {error}", path.display());
        let table = Calibration::load(path).map_err(|error| named(&error))?;
        // A table of another serving configuration than the run's replays another run.
        // The table of units that serve a request whole may name the engine its workers
        // were started as, which the fitted one does not.
        let mut serving = fitted.fingerprint.clone();
        if serving.backend.is_empty() {
            serving.backend = table.fingerprint.backend.clone();
        }
        table.check(&serving).map_err(|error| named(&error))?;
        given.push(format!("`{}` for the {units} units", path.display()));
        Ok::<Calibration, String>(table)
    };
    let prefill_table = table(&args.replay_prefill_table, &fitted.prefill, recorded.role())?;
    let decode_table = table(&args.replay_decode_table, &fitted.decode, "decode")?;
    let tables = match (given.is_empty(), recorded.whole) {
        (true, true) => "the table".to_string(),
        (true, false) => "the two tables".to_string(),
        (false, _) => format!(
            "the tables given for the replay in place of the fitted ones ({})",
            given.join(", ")
        ),
    };
    // Where the run's records say its legs went.
    let pools: Vec<(&'static str, &[Measured])> = match recorded.whole {
        true => vec![("regular", &recorded.prefill[..])],
        false => vec![
            ("prefill", &recorded.prefill[..]),
            ("decode", &recorded.decode[..]),
        ],
    };
    let by_rule = |why: String| Placed {
        by_rule: Some(why),
        pools: Vec::new(),
    };
    let mut placed = Placed {
        by_rule: None,
        pools: Vec::new(),
    };
    match &decisions {
        None => {
            placed =
                by_rule("the run has no decision records (`router/decisions-*.ndjson`)".to_string())
        }
        Some(decisions) => {
            for &(pool, measured) in &pools {
                let (units, matched) = match units_in_records(decisions, pool, measured, config) {
                    Ok(units) => units,
                    Err(why) => {
                        placed = by_rule(why);
                        break;
                    }
                };
                // A unit of the records that is several of the scrapes', as a server
                // whose ranks the router does not tell apart: its legs go to them one by
                // one, to the one furthest below the share of the requests it served.
                let mut given = vec![0.0; measured.len()];
                let mut unit_of = |request: &Sent| {
                    let unit = decisions.unit(&request.request_id, pool)?;
                    let (_, among) = units.iter().find(|(name, _)| name == unit)?;
                    let served: f64 = among.iter().map(|unit| measured[*unit].requests).sum();
                    let legs: f64 = among.iter().map(|unit| given[*unit]).sum();
                    let below = |unit: &usize| {
                        let share = measured[*unit].requests / served.max(1.0);
                        share * (legs + 1.0) - given[*unit]
                    };
                    let furthest = among.iter().copied().reduce(|best, unit| {
                        match below(&unit) > below(&best) {
                            true => unit,
                            false => best,
                        }
                    })?;
                    given[furthest] += 1.0;
                    Some(furthest)
                };
                let legs: Vec<Option<usize>> = recorded.sent.iter().map(&mut unit_of).collect();
                let mut names = vec![Vec::new(); measured.len()];
                for (name, among) in &units {
                    for unit in among {
                        names[*unit].push(name.as_str());
                    }
                }
                placed.pools.push(PlacedPool {
                    name: pool,
                    units: names.iter().map(|names| names.join(" + ")).collect(),
                    matched,
                    legs,
                });
            }
        }
    }
    let served = |pool: &[Measured]| pool.iter().map(|unit| unit.requests).collect();
    let recorded_legs = |pool: &str| {
        let of_pool = placed.pools.iter().find(|placed| placed.name == pool);
        of_pool.map_or_else(Vec::new, |placed| placed.legs.clone())
    };
    let read_ms = prefill_table.read_prompt_ms;
    let prefill = Pool {
        table: prefill_table,
        capacity_blocks,
        lower_blocks,
        served: served(&recorded.prefill),
        groups,
        recorded: recorded_legs(recorded.role()),
    };
    // The run block states the caches of the pool that computes the prompt only.
    let decode = Pool {
        table: decode_table,
        capacity_blocks: None,
        lower_blocks: None,
        served: served(&recorded.decode),
        groups: Vec::new(),
        recorded: recorded_legs("decode"),
    };
    let requests = recorded.sent.clone();
    let replaying = std::thread::spawn(move || {
        let clock = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .start_paused(true)
            .build()
            .map_err(|error| error.to_string())?;
        clock.block_on(residual::replay(
            requests, chains, block, prefill, decode, legs,
        ))
    });
    let replayed = replaying
        .join()
        .map_err(|_| "the replay panicked".to_string())??;
    let said = Said {
        tables,
        read_ms,
        chains: chains_from,
        block,
        caches,
        placed,
    };
    Ok(residual_notes(recorded, &replayed, &said))
}

/// The notes of a replay that `answered` these requests: those of them that the run sent
/// in the window are set against the run.
fn residual_notes(recorded: &Recorded, answered: &[Replayed], said: &Said) -> String {
    let mut notes = String::new();
    let (window, role, whole) = (recorded.config.window, recorded.role(), recorded.whole);
    let in_window = |ms: f64| (window.0..=window.1).contains(&ms);
    let of_window: Vec<Replayed> = answered
        .iter()
        .filter(|request| in_window(request.start_ms))
        .cloned()
        .collect();
    let replayed = &of_window[..];
    let sent = recorded.sent.len();
    let left_out = match sent - answered.len().min(sent) {
        0 => String::new(),
        left_out => format!(
            " {left_out} of the requests have no chain, or the replay did not answer them, \
             and are left out."
        ),
    };
    // The time the run's router took to send a request on, where its records say it.
    let mut routed: Vec<f64> = recorded
        .sent
        .iter()
        .filter_map(|request| request.router_ms)
        .collect();
    routed.sort_by(f64::total_cmp);
    let router = match routed.last() {
        None => String::new(),
        Some(most) => format!(
            " It reaches its engine the time after that the run's router took to send it on, \
             by the times of its decision rows: {:.3} s a request (P50 {:.3}, P90 {:.3}, the \
             most {:.3}), and the mean for a request without a row. A time that all requests \
             share, as a difference between the router's clock and the client's, is no part \
             of it: it is taken to be the least time of a request to its row, which is \
             {:.3} s below the first percentile of those times.",
            routed.iter().sum::<f64>() / routed.len() as f64 / 1000.0,
            residual::quantile(&routed, 0.5) / 1000.0,
            residual::quantile(&routed, 0.9) / 1000.0,
            most / 1000.0,
            recorded.clock_gap_ms.unwrap_or(0.0) / 1000.0
        ),
    };
    let _ = writeln!(
        notes,
        "\n## Residual\n\nThe run's {sent} answered requests replayed through {} on the \
         virtual engines (the workers' cache and service-time models), in blocks of {} tokens \
         as {} them; the {} of the window are compared.{left_out} A request is sent when the \
         run sent it, or later where the replay is slower: not before the answer its client \
         had last of its session tree is whole, and then after the same pause, as a client \
         that keeps its think time sends it.{router}\n",
        said.tables,
        said.block,
        said.chains,
        replayed.len(),
    );
    let rule = match whole {
        true => {
            "a session's requests are put on one unit, its parent's if it has one, so that \
             every unit serves the share of the requests it served in the run"
        }
        false => {
            "a session's prefill legs are put on one unit, its parent's if it has one, and the \
             decode legs one by one, so that every unit serves the share of the requests it \
             served in the run"
        }
    };
    let inside = |request: &&Sent| in_window(request.start_ms);
    match &said.placed.by_rule {
        Some(why) => {
            let _ = writeln!(
                notes,
                "Placement: by the rule, as {why}. The rule: {rule}.\n"
            );
        }
        None => {
            // The legs the records place, and those they have no row for, by pool.
            let legs = |with_row: bool| -> String {
                let of_pool = |pool: &PlacedPool| {
                    let placed = pool.legs.iter().flatten().count();
                    let legs = if with_row { placed } else { sent - placed };
                    match whole {
                        true => format!("{legs} requests"),
                        false => format!("{legs} {} legs", pool.name),
                    }
                };
                let pools: Vec<String> = said.placed.pools.iter().map(of_pool).collect();
                pools.join(" and ")
            };
            let _ = writeln!(
                notes,
                "Placement: by the run's decision records (`router/decisions-*.ndjson`). Of the \
                 run's {sent} answered requests, {} go to the unit their rows name as \
                 `dispatched`, the last attempt's of a request that was tried again; {} have \
                 no such row and are placed by the rule: {rule}. The records name a unit by \
                 its worker's URL and rank, the scrapes by their target: the two are matched \
                 {}. A unit of the records that is several units of the scrapes, as a server \
                 whose ranks its router does not tell apart, has its legs given to them one \
                 by one, so that each serves the share of the requests it served in the \
                 run.\n\n\
                 | unit | in the records | requests of the window dispatched to it | requests \
                 its engine counted |\n|---|---|---|---|",
                legs(true),
                legs(false),
                {
                    let matched = |pool: &PlacedPool| format!("{} ({})", pool.matched, pool.name);
                    let pools: Vec<String> = said.placed.pools.iter().map(matched).collect();
                    pools.join(", ")
                }
            );
            let mut apart = Vec::new();
            for pool in &said.placed.pools {
                let measured = match pool.name == "decode" {
                    true => &recorded.decode,
                    false => &recorded.prefill,
                };
                for (unit, (name, measured)) in pool.units.iter().zip(measured).enumerate() {
                    let of_window = recorded
                        .sent
                        .iter()
                        .zip(&pool.legs)
                        .filter(|(request, _)| inside(request));
                    let dispatched = of_window.filter(|(_, leg)| **leg == Some(unit)).count();
                    let gap = (dispatched as f64 - measured.requests).abs();
                    if gap > 20.0 && gap > measured.requests / 5.0 {
                        apart.push(measured.name.as_str());
                    }
                    let _ = writeln!(
                        notes,
                        "| {} | {name} | {dispatched} | {:.0} |",
                        measured.name, measured.requests
                    );
                }
            }
            if !apart.is_empty() {
                let _ = writeln!(
                    notes,
                    "\nThe records dispatch another number of requests to {} than its engine \
                     counted, by more than a fifth: the units of the records may be matched \
                     with the scrapes of other units, and the replay then compares a unit \
                     with another's histograms.",
                    apart.join(", ")
                );
            }
            notes.push('\n');
        }
    }
    let _ = match whole {
        true => writeln!(
            notes,
            "The chains hold a prompt's blocks alone: the blocks an answer fills are not \
             stored, so that a unit computes them with the session's next prompt, which a \
             regular worker of the run did not have to.\n"
        ),
        false => writeln!(
            notes,
            "The decode units' caches are not stated in the run block and are taken as \
             unbounded.\n"
        ),
    };
    let _ = writeln!(notes, "{}\n", said.caches);
    let head =
        "| unit | what | measured n | mean s | P50 | P90 | P99 | replayed n | mean s | P50 | P90 | P99 |\n\
                |---|---|---|---|---|---|---|---|---|---|---|---|";
    let _ = writeln!(notes, "A quantile is read from the engine's histogram, and from the replay's times put into the same buckets, so a P50 below the first bound (0.3 s in vLLM's) says little.\n\n{head}");
    let of = |unit: usize, pool: usize, time: fn(&Replayed) -> f64| -> Vec<f64> {
        let on = |request: &&Replayed| [request.prefill_unit, request.decode_unit][pool] == unit;
        replayed.iter().filter(on).map(time).collect()
    };
    for (unit, measured) in recorded.prefill.iter().enumerate() {
        let queue = of(unit, 0, |request| request.prefill_queue);
        let prefill = of(unit, 0, |request| request.prefill);
        let _ = writeln!(
            notes,
            "{}",
            residual::row(&measured.name, "prefill queue", &measured.queue, &queue)
        );
        let _ = writeln!(
            notes,
            "{}",
            residual::row(&measured.name, "prefill", &measured.compute, &prefill)
        );
    }
    for (unit, measured) in recorded.decode.iter().enumerate() {
        let queue = of(unit, 1, |request| request.decode_queue);
        let first = of(unit, 1, |request| request.decode_first);
        let _ = writeln!(
            notes,
            "{}",
            residual::row(&measured.name, "decode queue", &measured.queue, &queue)
        );
        let _ = writeln!(
            notes,
            "{}",
            residual::row(
                &measured.name,
                "first decode step",
                &measured.compute,
                &first
            )
        );
    }
    // The pools as wholes, the client's time to first token, and what a request misses.
    let pooled = |pool: &[Measured], of: fn(&Measured) -> &Times| -> Times {
        let mut whole = pool.first().map(of).cloned().unwrap_or_default();
        for unit in pool.iter().skip(1) {
            let times = of(unit);
            whole.mean = (whole.mean * whole.requests + times.mean * times.requests)
                / (whole.requests + times.requests).max(1.0);
            whole.requests += times.requests;
            for (bucket, other) in whole.buckets.iter_mut().zip(&times.buckets) {
                bucket.1 += other.1;
            }
        }
        whole
    };
    let all = |time: fn(&Replayed) -> f64| -> Vec<f64> { replayed.iter().map(time).collect() };
    let units = format!("all {role} units");
    let _ = writeln!(
        notes,
        "{}",
        residual::row(
            &units,
            "prefill queue",
            &pooled(&recorded.prefill, |unit| &unit.queue),
            &all(|r| r.prefill_queue)
        )
    );
    let _ = writeln!(
        notes,
        "{}",
        residual::row(
            &units,
            "prefill",
            &pooled(&recorded.prefill, |unit| &unit.compute),
            &all(|r| r.prefill)
        )
    );
    if !whole {
        let _ = writeln!(
            notes,
            "{}",
            residual::row(
                "all decode units",
                "decode queue",
                &pooled(&recorded.decode, |unit| &unit.queue),
                &all(|r| r.decode_queue)
            )
        );
    }
    let sorted = |mut values: Vec<f64>| {
        values.sort_by(f64::total_cmp);
        values
    };
    let client: Vec<f64> = recorded
        .sent
        .iter()
        .filter(inside)
        .filter_map(|request| request.ttft_ms)
        .collect();
    let client = sorted(client.iter().map(|ms| ms / 1000.0).collect());
    let model = sorted(all(|request| request.ttft));
    let mean = |values: &[f64]| values.iter().sum::<f64>() / (values.len() as f64).max(1.0);
    let _ = writeln!(
        notes,
        "\n| time to first token | n | mean s | P50 | P90 | P99 |\n|---|---|---|---|---|---|"
    );
    // The client's is of all units together: the replay's is given for each unit that
    // computes the prompt too, with nothing measured to set beside it.
    let by_unit = recorded.prefill.iter().enumerate().map(|(unit, measured)| {
        let name = format!("the replay's, of {}", measured.name);
        (name, sorted(of(unit, 0, |request| request.ttft)))
    });
    let pooled = [
        ("the client's".to_string(), client),
        ("the replay's".to_string(), model),
    ];
    for (name, values) in pooled.into_iter().chain(by_unit) {
        let _ = writeln!(
            notes,
            "| {name} | {} | {:.3} | {:.3} | {:.3} | {:.3} |",
            values.len(),
            mean(&values),
            residual::quantile(&values, 0.5),
            residual::quantile(&values, 0.9),
            residual::quantile(&values, 0.99)
        );
    }
    // What a closed loop hides: a request that the replay answers later than the run did
    // holds back those that go on from it, and their times count from when they are sent.
    let late = sorted(all(|request| (request.sent_ms - request.start_ms) / 1000.0));
    // At the window's two ends: a lag the replay brings into the window is as long at its
    // start as at its end, one it runs up in the window grows.
    let tenth = (window.1 - window.0) / 10.0;
    let later_in = |from: f64, to: f64| -> f64 {
        let sent_in = |request: &&Replayed| (from..=to).contains(&request.start_ms);
        let late = |request: &Replayed| (request.sent_ms - request.start_ms) / 1000.0;
        let late: Vec<f64> = replayed.iter().filter(sent_in).map(late).collect();
        mean(&late) + 0.0
    };
    let _ = writeln!(
        notes,
        "\nSent later than the run sent them, as the answer they go on from came later in the \
         replay: {} of the {} requests; over all of them {:.3} s a request (P50 {:.3}, P90 {:.3}, \
         P99 {:.3}). Of those the run sent in the first tenth of the window it is {:.3} s a \
         request, of those in the last tenth {:.3} s. The times above count from when the \
         replay sent a request.",
        late.iter().filter(|late| **late > 0.001).count(),
        late.len(),
        mean(&late),
        residual::quantile(&late, 0.5),
        residual::quantile(&late, 0.9),
        residual::quantile(&late, 0.99),
        later_in(window.0, window.0 + tenth),
        later_in(window.1 - tenth, window.1)
    );
    // Unit by unit: a unit that the replay loads more than the run did answers later, and
    // the sessions it serves fall behind turn after turn.
    let _ = writeln!(
        notes,
        "\n| sent later than the run, by unit | requests | of them later | s later, mean of \
         all | P90 |\n|---|---|---|---|---|"
    );
    for (unit, measured) in recorded.prefill.iter().enumerate() {
        let late = sorted(of(unit, 0, |request| {
            (request.sent_ms - request.start_ms) / 1000.0
        }));
        let _ = writeln!(
            notes,
            "| {} | {} | {} | {:.3} | {:.3} |",
            measured.name,
            late.len(),
            late.iter().filter(|late| **late > 0.001).count(),
            mean(&late) + 0.0,
            match late.is_empty() {
                true => 0.0,
                false => residual::quantile(&late, 0.9),
            }
        );
    }
    // What the replay offered its engines in the window against what the run did: a
    // replay that sends later offers less, and its queues are those of a lighter load.
    let seconds = ((window.1 - window.0) / 1000.0).max(1.0);
    let offered: Vec<&Replayed> = answered
        .iter()
        .filter(|request| in_window(request.sent_ms))
        .collect();
    let tokens = |requests: &[&Replayed]| -> f64 {
        requests
            .iter()
            .map(|request| request.prompt_tokens as f64)
            .sum()
    };
    let asked: Vec<&Sent> = recorded.sent.iter().filter(inside).collect();
    let asked_tokens: f64 = asked
        .iter()
        .map(|request| request.prompt_tokens as f64)
        .sum();
    let share = |replay: f64, run: f64| match run > 0.0 {
        true => format!("{:.1}%", replay / run * 100.0),
        false => "-".to_string(),
    };
    let _ = writeln!(
        notes,
        "\nThe load offered in the window, which is what was sent in it: the run's by the \
         client's rows for all units and by each engine's own counters for a unit, the \
         replay's by when it sent. A replay that sends later than the run offers its engines \
         less, and its queues are then those of a lighter load than the run's.\n\n\
         | load offered | requests a second, the run | the replay | of the run's | prompt \
         tokens a second, the run | the replay | of the run's |\n|---|---|---|---|---|---|---|"
    );
    let _ = writeln!(
        notes,
        "| all {role} units | {:.2} | {:.2} | {} | {:.0} | {:.0} | {} |",
        asked.len() as f64 / seconds,
        offered.len() as f64 / seconds,
        share(offered.len() as f64, asked.len() as f64),
        asked_tokens / seconds,
        tokens(&offered) / seconds,
        share(tokens(&offered), asked_tokens)
    );
    for (unit, measured) in recorded.prefill.iter().enumerate() {
        let on_unit: Vec<&Replayed> = offered
            .iter()
            .filter(|request| request.prefill_unit == unit)
            .copied()
            .collect();
        let run_tokens = measured.prompt_tokens * measured.requests;
        let _ = writeln!(
            notes,
            "| {} | {:.2} | {:.2} | {} | {:.0} | {:.0} | {} |",
            measured.name,
            measured.requests / seconds,
            on_unit.len() as f64 / seconds,
            share(on_unit.len() as f64, measured.requests),
            run_tokens / seconds,
            tokens(&on_unit) / seconds,
            share(tokens(&on_unit), run_tokens)
        );
    }
    let missed = mean(&all(|request| request.missed_tokens as f64));
    let measured_missed = fit::mean(&recorded.prefill, |unit| unit.missed_tokens);
    let _ = writeln!(
        notes,
        "\nTokens a request misses in its {role} unit: {measured_missed:.0} measured, {missed:.0} replayed."
    );
    // The load of each unit that computes the prompt: placed by the rule, the run's
    // requests go to the units by their numbers, not by what they miss, so a unit's
    // tokens can differ from the run's.
    let _ = writeln!(
        notes,
        "\n| tokens missed a second | measured | replayed |\n|---|---|---|"
    );
    for (unit, measured) in recorded.prefill.iter().enumerate() {
        let replayed: f64 = of(unit, 0, |request| request.missed_tokens as f64)
            .iter()
            .sum();
        let _ = writeln!(
            notes,
            "| {} | {:.0} | {:.0} |",
            measured.name,
            measured.missed_tokens * measured.requests / seconds,
            // The sum of no tokens is -0.
            replayed / seconds + 0.0
        );
    }
    if !whole {
        let own = |unit: &Measured| unit.device_tokens / unit.prompt_tokens.max(1.0);
        let received: f64 = replayed
            .iter()
            .map(|request| request.received_tokens as f64)
            .sum();
        let prompts: f64 = replayed
            .iter()
            .map(|request| request.prompt_tokens as f64)
            .sum();
        let _ = writeln!(
            notes,
            "Prompt tokens a decode unit holds itself: {:.1}% measured ({}), {:.1}% replayed.",
            fit::mean(&recorded.decode, own) * 100.0,
            recorded.names.device,
            (1.0 - received / prompts.max(1.0)) * 100.0
        );
    }
    // How uneven the queues of the units that compute the prompt are, at the scrapes' own
    // times.
    let times: Vec<f64> = recorded.prefill[0]
        .waiting
        .iter()
        .map(|sample| sample.0)
        .collect();
    if !times.is_empty() {
        let measured = |unit: usize, time: f64| {
            let samples = &recorded.prefill[unit].waiting;
            let before = samples.partition_point(|sample| sample.0 <= time);
            before.checked_sub(1).map_or(0.0, |last| samples[last].1)
        };
        let units = recorded.prefill.len();
        let run = residual::unevenness(&times, units, measured);
        let waits = residual::waiting(replayed, units, said.read_ms);
        let replay = residual::unevenness(&times, units, waits);
        let most = |(median, ninth): (f64, f64)| match median.is_nan() {
            true => "none waits at any scrape".to_string(),
            false => format!("P50 {median:.2} and P90 {ninth:.2}"),
        };
        let _ = writeln!(
            notes,
            "\nRequests waiting on the {role} units at the scrapes where any waits, the most on \
             a unit over the units' mean: {} measured ({}), {} replayed.",
            most(run),
            recorded.names.waiting,
            most(replay)
        );
    }
    notes
}
