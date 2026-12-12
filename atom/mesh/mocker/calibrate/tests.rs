// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! The calibration against runs whose tables are known: a run directory is made by serving
//! a workload through the virtual engines with a table, and written as a recorded run is
//! (the scrapes of the engines' histograms and counters, the client's rows, the chains);
//! the tool must get the table back from it.

use std::{
    fmt::Write as _,
    path::{Path, PathBuf},
};

use super::*;
use crate::{
    service_model::{Calibration, Fingerprint},
    virtual_workers::{EngineConfig, ServiceConfig, VirtualEngine},
};

const BLOCK: usize = 64;
const BUDGET: usize = 8192;
const UNITS: usize = 2;
/// Not a multiple of four: the long turns go round the sessions.
const SESSIONS: usize = 255;
/// Tokens of an answer.
const ANSWER: usize = 20;
/// The run: when it starts in unix ms, and how many seconds it sends requests.
const START_MS: f64 = 1_796_000_000_000.0;
const RUN_S: f64 = 160.0;
const WARMUP_S: f64 = 16.0;
/// The upper bounds of the engines' histograms, in seconds.
const BOUNDS: [f64; 11] = [0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0, 2.5];

/// The table the run of `backend` is served with: a step of 80 ms and 20 us a token,
/// scheduled ahead by a vLLM engine.
fn truth(backend: &str) -> Calibration {
    Calibration {
        fingerprint: Fingerprint {
            model: "synthetic".into(),
            backend: String::new(),
            parallelism: "TP1".into(),
            max_num_seqs: 64,
            max_num_batched_tokens: BUDGET,
            long_prefill_token_threshold: 0,
            block_tokens: BLOCK,
        },
        prefill_step_ms: vec![(1, 80.02), (BUDGET, 80.0 + 0.02 * BUDGET as f64)],
        per_request_ms: 0.0,
        schedules_ahead: backend == "vllm",
        read_prompt_ms: 40.0,
        restore_ms_per_token: 0.0,
        handoff_ms: 30.0,
        handoff_ms_per_token: 0.0,
        decode_first_step_ms: 12.0,
        decode_step_ms: 5.0,
    }
}

/// Writes the chains and the client's rows of a workload whose load rises from 10 to 20
/// requests a second for each unit: the turns of 255 sessions, each prompt the one before
/// and 8 blocks more, every fourth request of the run 64 more. Two long turns in a step
/// are more than a step carries, so that a unit which schedules ahead is found, time and
/// again, with a step scheduled behind the one that runs. `timed` gives the rows their
/// times to first and last token.
fn workload(run: &Path, timed: &[Replayed]) -> Vec<Blocks> {
    let mut chains = format!("{{\"hash\":{{\"scheme\":\"synthetic\",\"block\":{BLOCK}}}}}\n");
    let (mut rows, mut blocks) = (String::new(), Vec::new());
    let mut lengths = vec![0u64; SESSIONS];
    let (mut at, mut index, mut seed) = (0.0_f64, 0, 1_u64);
    while at < RUN_S {
        let rate = UNITS as f64 * (10.0 + 10.0 * at / RUN_S);
        // The gap to the next request: half to three halves of the mean.
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        at += (0.5 + (seed >> 11) as f64 / (1_u64 << 53) as f64) / rate;
        let session = index % SESSIONS;
        let keep = lengths[session];
        let more = if index % 4 == 0 { 64 } else { 8 };
        lengths[session] += more;
        let from = session as u64 * 1_000_000 + keep;
        blocks.push(((keep > 0).then(|| index - SESSIONS), keep, from, more));
        let after = match keep {
            0 => String::new(),
            _ => format!("\"after\":\"r{}\",", index - SESSIONS),
        };
        let _ = writeln!(
            chains,
            "{{\"request_id\":\"r{index}\",\"blocks\":{{{after}\"keep\":{keep},{}}}}}",
            span(from, more)
        );
        let times = timed.get(index).map(|request| {
            format!(
                ",\"ttft_ms\":{},\"e2e_ms\":{}",
                request.ttft * 1e3,
                request.e2e * 1e3
            )
        });
        let _ = writeln!(
            rows,
            "{{\"request_id\":\"r{index}\",\"session\":\"s{session}\",\"t_start_ms\":{},\
             \"prompt_tokens\":{},\"output_tokens\":{ANSWER},\"status\":200{}}}",
            START_MS + (at * 1e3).round(),
            (keep + more) as usize * BLOCK,
            times.unwrap_or_default()
        );
        index += 1;
    }
    std::fs::create_dir_all(run.join("bench")).unwrap();
    std::fs::write(run.join("bench/chains.jsonl"), chains).unwrap();
    std::fs::write(run.join("bench/requests.jsonl"), rows).unwrap();
    blocks
}

/// The blocks of a request of the workload: the request whose chain it continues and the
/// blocks it keeps of that, then the first and the number of its own.
type Blocks = (Option<usize>, u64, u64, u64);

/// What a unit's engine observes of a request, and when.
struct Observed {
    at_ms: f64,
    queue: f64,
    compute: f64,
    /// Prompt tokens looked up, found in the device tier, found below it.
    tokens: [f64; 3],
}

fn histogram(out: &mut String, name: &str, labels: &str, seconds: &[f64]) {
    for bound in BOUNDS {
        let up_to = seconds.iter().filter(|time| **time <= bound).count();
        let _ = writeln!(out, "{name}_bucket{{{labels},le=\"{bound}\"}} {up_to}");
    }
    let _ = writeln!(
        out,
        "{name}_bucket{{{labels},le=\"+Inf\"}} {}",
        seconds.len()
    );
    let _ = writeln!(
        out,
        "{name}_sum{{{labels}}} {}",
        seconds.iter().sum::<f64>()
    );
    let _ = writeln!(out, "{name}_count{{{labels}}} {}", seconds.len());
}

/// The scrapes of one target, a second apart: the histograms and the counters of its
/// units as they stand at each. A vLLM engine counts the tokens itself, and `gauge` gives
/// its waiting requests; an ATOM server counts the tokens of its ranks together, and each
/// of an engine's two workers a request's prefill.
fn scrapes(
    names: &Names,
    atom: bool,
    units: &[Vec<Observed>],
    gauge: &dyn Fn(usize, f64) -> Option<f64>,
) -> String {
    let mut out = String::new();
    for second in 0..=(RUN_S as usize + 6) {
        let now = START_MS + second as f64 * 1e3;
        let _ = writeln!(out, "# scrape_ts_ms {now:.0}");
        let mut server = [0.0; 3];
        for (unit, observed) in units.iter().enumerate() {
            let seen = &observed[..observed.partition_point(|one| one.at_ms <= now)];
            let of = |time: fn(&Observed) -> f64| -> Vec<f64> { seen.iter().map(time).collect() };
            let labels = match atom {
                true => format!("dp_rank=\"{unit}\",engine_role=\"default\""),
                false => format!("engine=\"{unit}\",model_name=\"synthetic\""),
            };
            histogram(&mut out, names.queue, &labels, &of(|one| one.queue));
            let workers = if atom { 2 } else { 1 };
            for worker in 0..workers {
                let labels = match atom {
                    true => format!("{labels},pp_rank=\"0\",tp_rank=\"{worker}\""),
                    false => labels.clone(),
                };
                histogram(&mut out, names.compute, &labels, &of(|one| one.compute));
            }
            for (at, name) in [names.prompt, names.device, names.lower]
                .into_iter()
                .enumerate()
            {
                let tokens: f64 = seen.iter().map(|one| one.tokens[at]).sum();
                server[at] += tokens;
                if !atom {
                    let _ = writeln!(out, "{name}{{{labels}}} {tokens}");
                }
            }
            // A gauge that is one value of a label, as the `state` of an ATOM engine's
            // requests: the engine says its other values too.
            match (gauge(unit, now), names.waiting.split_once('{')) {
                (None, _) => {}
                (Some(waiting), None) => {
                    let _ = writeln!(out, "{}{{{labels}}} {waiting}", names.waiting);
                }
                (Some(waiting), Some((name, state))) => {
                    let state = state.trim_end_matches('}');
                    let _ = writeln!(out, "{name}{{{labels},state=\"running\"}} 64");
                    let _ = writeln!(out, "{name}{{{labels},{state}}} {waiting}");
                }
            }
        }
        for (name, tokens) in [names.prompt, names.device, names.lower]
            .into_iter()
            .zip(server)
        {
            if atom {
                let _ = writeln!(out, "{name} {tokens}");
            }
        }
    }
    out
}

/// How a synthetic run is laid out.
#[derive(Clone, Copy, Default)]
struct Layout {
    /// Its workers are regular: a unit serves a request whole, and it has no decode units.
    whole: bool,
    /// Its router wrote decision records, and sent the requests where `sent_to` says, which
    /// is not where the rule puts them.
    records: bool,
}

/// The units the router of a run with records sent request `index` to: the prefill leg, or
/// the whole request, to the home of its session, but one request in 128 to the other
/// unit, and the decode legs three at a time to a unit.
fn sent_to(index: usize) -> [usize; 2] {
    let home = index % SESSIONS % UNITS;
    let moved = index % 128 == 127;
    [(home + moved as usize) % UNITS, index / 3 % UNITS]
}

/// The ms the router of a run with records took to send request `index` on: little, but
/// for one request in seven.
fn routed_ms(index: usize) -> f64 {
    match index % 7 {
        3 => 300.0,
        _ => (index % 5 * 4) as f64,
    }
}

/// What the clock of such a router is ahead of the client's, in ms.
const ROUTER_AHEAD_MS: f64 = 5000.0;

/// The names a router's records have for the units of `pool`: the ranks of one worker
/// where `ranked`, else two workers whose ports are in order as numbers only.
fn in_records(pool: &str, ranked: bool) -> [String; UNITS] {
    match ranked {
        true => [0, 1].map(|rank| format!("http://{pool}:9001@{rank}")),
        false => ["9001", "10000"].map(|port| format!("http://{pool}:{port}")),
    }
}

/// Writes the decision records of a run: for every request that `kept` keeps a row of
/// each of `pools` with the unit `sent_to` names and the time on the router's clock at
/// which it sent the request on, its chain in the first of them, and for one request in
/// 50 a first attempt that went to the other unit, at once.
fn records(run: &Path, pools: &[&str], ranked: bool, chains: &[Blocks], kept: fn(usize) -> bool) {
    let mut rows = "{\"v\":1,\"row\":\"meta\",\"ts_ms\":0}\n".to_string();
    let sent = recorded::requests(run).unwrap();
    for (index, (after, keep, from, more)) in chains.iter().enumerate() {
        let attempts = if index % 50 == 7 { 2 } else { 1 };
        for (attempt, (leg, pool)) in (0..attempts)
            .flat_map(|attempt| pools.iter().enumerate().map(move |leg| (attempt, leg)))
            .filter(|_| kept(index))
        {
            let units = in_records(pool, ranked);
            let other = attempts - 1 - attempt;
            let unit = &units[(sent_to(index)[leg] + other) % UNITS];
            let took = if other == 0 { routed_ms(index) } else { 0.0 };
            let at_ms = sent[index].start_ms + took + ROUTER_AHEAD_MS;
            let after = after.map(|after| format!("\"after\":\"r{after}\","));
            let append: Vec<String> = (*from..from + more)
                .map(|block| block.to_string())
                .collect();
            let chain = format!(
                ",\"hash\":{{\"scheme\":\"synthetic\",\"block\":{BLOCK}}},\"blocks\":{{{}\"keep\":{keep},\
                 \"append\":[{}]}}",
                after.unwrap_or_default(),
                append.join(",")
            );
            let _ = writeln!(
                rows,
                "{{\"v\":1,\"row\":\"decision\",\"ts_ms\":{at_ms},\"request_id\":\"r{index}\",\
                 \"attempt\":{attempt},\"pool\":\"{pool}\",\"candidates\":[{{\"unit\":\"{}\"}},\
                 {{\"unit\":\"{}\"}}],\"dispatched\":\"{unit}\"{}}}",
                units[0],
                units[1],
                if (attempt, leg) == (0, 0) {
                    chain.as_str()
                } else {
                    ""
                }
            );
        }
    }
    rows.push_str("{\"v\":1,\"row\":\"stats\",\"ts_ms\":0}\n");
    std::fs::create_dir_all(run.join("router")).unwrap();
    std::fs::write(
        run.join("router/decisions-20261211T000000000Z-0000.ndjson"),
        rows,
    )
    .unwrap();
}

/// A run directory of `backend`, for `test` alone, whose requests the virtual engines
/// served with `truth()`: a P/D run whose requests went where the rule puts them.
async fn synthetic(backend: &str, test: &str) -> PathBuf {
    laid_out(backend, test, Layout::default()).await.0
}

/// As `synthetic`, laid out as `layout` says; with the blocks of its requests' chains.
async fn laid_out(backend: &str, test: &str, layout: Layout) -> (PathBuf, Vec<Blocks>) {
    let run = std::env::temp_dir().join(format!("atomesh-calibrate-{}-{test}", std::process::id()));
    let _ = std::fs::remove_dir_all(&run);
    let blocks = workload(&run, &[]);
    let table = truth(backend);
    let pool = |leg: usize| Pool {
        table: table.clone(),
        capacity_blocks: None,
        lower_blocks: None,
        // A run of regular workers has no second pool.
        served: vec![1.0; if layout.whole && leg == 1 { 0 } else { UNITS }],
        groups: Vec::new(),
        recorded: match layout.records {
            true => (0..blocks.len())
                .map(|index| Some(sent_to(index)[leg]))
                .collect(),
            false => Vec::new(),
        },
    };
    let (mut sent, chains) = (
        recorded::requests(&run).unwrap(),
        Chains::read(&run).unwrap().unwrap(),
    );
    for (index, request) in sent.iter_mut().enumerate() {
        request.router_ms = layout.records.then(|| routed_ms(index));
    }
    let legs = match layout.whole {
        true => Legs::Whole,
        false => Legs::of(backend),
    };
    let requests = sent.len();
    let served = residual::replay(sent, chains, BLOCK, pool(0), pool(1), legs)
        .await
        .unwrap();
    assert_eq!(served.len(), requests);
    workload(&run, &served);

    let (names, atom) = (Names::of(backend).unwrap(), backend == "atom");
    let read_ms = table.read_prompt_ms;
    let observed = |decodes: bool, unit: usize| -> Vec<Observed> {
        let of_unit = |request: &&Replayed| {
            [request.prefill_unit, request.decode_unit][decodes as usize] == unit
        };
        let observed = |request: &Replayed| {
            let (prompt, missed) = (request.prompt_tokens as f64, request.missed_tokens as f64);
            let received = request.received_tokens as f64;
            match decodes {
                false => Observed {
                    at_ms: request.sent_ms
                        + read_ms
                        + (request.routed + request.prefill_queue + request.prefill) * 1e3,
                    queue: request.prefill_queue,
                    compute: request.prefill,
                    tokens: [prompt, prompt - missed, 0.0],
                },
                true => Observed {
                    at_ms: request.sent_ms + request.ttft * 1e3,
                    queue: request.decode_queue,
                    compute: request.decode_first,
                    tokens: [prompt, prompt - received, received],
                },
            }
        };
        let mut observed: Vec<Observed> = served.iter().filter(of_unit).map(observed).collect();
        observed.sort_by(|one, other| one.at_ms.total_cmp(&other.at_ms));
        observed
    };
    let pool_of = |decodes: bool| -> Vec<Vec<Observed>> {
        (0..UNITS).map(|unit| observed(decodes, unit)).collect()
    };
    let waits = residual::waiting(&served, UNITS, read_ms);
    let metrics = run.join("metrics");
    std::fs::create_dir_all(&metrics).unwrap();
    let write = |target: &str, text: String| {
        std::fs::write(metrics.join(format!("{target}.prom")), text).unwrap()
    };
    let none = |_: usize, _: f64| -> Option<f64> { None };
    let prefill = pool_of(false);
    match (layout.whole, atom) {
        // A regular server has its ranks in one target, and says how many requests wait
        // on each.
        (true, _) => {
            let gauge = |unit: usize, now: f64| Some(waits(unit, now));
            write("regular-0", scrapes(&names, atom, &prefill, &gauge));
        }
        // An ATOM server has its ranks in one target; each vLLM rank server is one.
        (false, true) => {
            write("decode-0", scrapes(&names, atom, &pool_of(true), &none));
            write("prefill-0", scrapes(&names, atom, &prefill, &none));
        }
        (false, false) => {
            write("decode-0", scrapes(&names, atom, &pool_of(true), &none));
            for (unit, observed) in prefill.into_iter().enumerate() {
                let gauge = |_: usize, now: f64| Some(waits(unit, now));
                write(
                    &format!("prefill-{unit}"),
                    scrapes(&names, atom, &[observed], &gauge),
                );
            }
        }
    }
    let config = format!(
        "# A synthetic run\n\n```run\nscene: synthetic\nbench_start_utc: {}\nbench_end_utc: {}\n\
         warmup_s: {WARMUP_S}\nmodel: synthetic\nbackend: {backend}\n\
         kv_capacity_blocks: unbounded\nblock_tokens: {BLOCK}\nmax_num_seqs: 64\n```\n",
        START_MS / 1e3,
        START_MS / 1e3 + RUN_S + 6.0,
    );
    std::fs::write(run.join("config.md"), config).unwrap();
    if layout.records {
        records(&run, pools(layout), atom, &blocks, |_| true);
    }
    (run, blocks)
}

/// The pools the records of a run laid out so have rows of.
fn pools(layout: Layout) -> &'static [&'static str] {
    match layout.whole {
        true => &["regular"],
        false => &["prefill", "decode"],
    }
}

fn args(run: &Path, no_residual: bool) -> CalibrateArgs {
    CalibrateArgs {
        run: run.to_path_buf(),
        out: run.join("out"),
        prefill_parallelism: Some("TP1".into()),
        prefill_max_num_batched_tokens: Some(BUDGET),
        prefill_max_num_seqs: None,
        prefill_long_prefill_token_threshold: None,
        decode_parallelism: Some("TP2".into()),
        decode_max_num_batched_tokens: Some(1024),
        decode_max_num_seqs: Some(32),
        step_groups: None,
        prefill_step_ms: None,
        bin_secs: 8.0,
        no_residual,
        legs: None,
        replay_prefill_table: None,
        replay_decode_table: None,
    }
}

/// The `append` of a row of chains: `count` hashes from `first` on.
fn span(first: u64, count: u64) -> String {
    let hashes: Vec<String> = (first..first + count)
        .map(|hash| hash.to_string())
        .collect();
    format!("\"append\":[{}]", hashes.join(","))
}

/// Starts a virtual worker's engine that stands for `backend` with `table`, as
/// `virtual-workers --service-calibration` and a scenario do: the serving configuration
/// is the table's own but for the engine.
fn serves(table: &Calibration, backend: &str) -> Result<(), String> {
    let serving = Fingerprint {
        backend: backend.into(),
        ..table.fingerprint.clone()
    };
    let config = EngineConfig {
        block_tokens: table.fingerprint.block_tokens,
        service: Some(ServiceConfig {
            serving,
            table: table.clone(),
        }),
        ..Default::default()
    };
    let started = VirtualEngine::start(config);
    started.map(|_| ()).map_err(|error| error.to_string())
}

/// The numbers of the row of a table of the notes that begins with `cells`.
fn row(notes: &str, cells: &str) -> Vec<f64> {
    let line = notes.lines().find(|line| line.starts_with(cells));
    let line = line.unwrap_or_else(|| panic!("no row '{cells}' in\n{notes}"));
    line[cells.len()..]
        .split('|')
        .filter_map(|cell| cell.trim().parse().ok())
        .collect()
}

/// The tables written for `run`, and the notes beside them.
fn written(run: &Path) -> (Calibration, Calibration, String) {
    let out = run.join("out");
    let table = |name: &str| Calibration::load(out.join(name)).unwrap();
    let notes = std::fs::read_to_string(out.join("calibration.md")).unwrap();
    (
        table("calibration_prefill.json"),
        table("calibration_decode.json"),
        notes,
    )
}

/// The times of `fitted` that the series carry exactly are the truth's to 2 ms, and its
/// step is the truth's to a fifth at the budget and at a quarter of it.
fn assert_recovered(prefill: &Calibration, decode: &Calibration) {
    assert_recovered_from(prefill, decode, &prefill.fingerprint.backend);
}

/// As `assert_recovered`, of a run whose engines were of the kind of `backend`.
fn assert_recovered_from(prefill: &Calibration, decode: &Calibration, backend: &str) {
    let truth = truth(backend);
    assert_eq!(prefill.schedules_ahead, truth.schedules_ahead);
    let near = |fitted: f64, truth: f64, within: f64| (fitted - truth).abs() <= within;
    for (name, fitted, truth) in [
        ("read", prefill.read_prompt_ms, truth.read_prompt_ms),
        ("read", decode.read_prompt_ms, truth.read_prompt_ms),
        ("hand-off", decode.handoff_ms, truth.handoff_ms),
        (
            "first decode step",
            decode.decode_first_step_ms,
            truth.decode_first_step_ms,
        ),
    ] {
        assert!(near(fitted, truth, 2.0), "{name}: {fitted} ms, not {truth}");
    }
    assert!(
        near(decode.decode_step_ms, truth.decode_step_ms, 0.05),
        "{}",
        decode.decode_step_ms
    );
    for tokens in [BUDGET / 4, BUDGET] {
        let (fitted, truth) = (prefill.step(tokens, 0), truth.step(tokens, 0));
        let (fitted, truth) = (fitted.as_secs_f64() * 1e3, truth.as_secs_f64() * 1e3);
        assert!(
            near(fitted, truth, truth / 5.0),
            "a step of {tokens}: {fitted} ms, not {truth}"
        );
    }
}

/// A replay that is slower than the run was sends a session's next request when the
/// answer before it is whole and the client's pause is over, not when the run sent it:
/// the client had the answer before it went on.
#[tokio::test(start_paused = true)]
async fn a_slower_replay_sends_a_request_after_the_answer_it_goes_on_from() {
    let run = std::env::temp_dir().join(format!("atomesh-calibrate-{}-slow", std::process::id()));
    let _ = std::fs::remove_dir_all(&run);
    std::fs::create_dir_all(run.join("bench")).unwrap();
    // Two turns of a session: the run answered the first in 100 ms and sent the second
    // 400 ms after.
    let chains = format!(
        "{{\"hash\":{{\"block\":64}}}}\n\
         {{\"request_id\":\"r0\",\"blocks\":{{\"keep\":0,{}}}}}\n\
         {{\"request_id\":\"r1\",\"blocks\":{{\"after\":\"r0\",\"keep\":100,{}}}}}\n",
        span(0, 100),
        span(100, 10)
    );
    let row = |id: &str, start: f64, blocks: usize| {
        format!(
            "{{\"request_id\":\"{id}\",\"session\":\"s\",\"t_start_ms\":{},\"ttft_ms\":50,\
             \"e2e_ms\":100,\"prompt_tokens\":{},\"output_tokens\":{ANSWER},\"status\":200}}\n",
            START_MS + start,
            blocks * BLOCK
        )
    };
    std::fs::write(run.join("bench/chains.jsonl"), chains).unwrap();
    let rows = row("r0", 0.0, 100) + &row("r1", 500.0, 110);
    std::fs::write(run.join("bench/requests.jsonl"), rows).unwrap();
    // A replay that reads a request for a second has its first answer after more than
    // two, one that reads for 40 ms after 425 ms, before the run sent the second turn:
    // either way the second turn leaves the client's 400 ms after the answer.
    for read_ms in [1000.0, 40.0] {
        let table = Calibration {
            read_prompt_ms: read_ms,
            ..truth("atom")
        };
        let pool = || Pool {
            table: table.clone(),
            capacity_blocks: None,
            lower_blocks: None,
            served: vec![1.0],
            groups: Vec::new(),
            recorded: Vec::new(),
        };
        let (sent, chains) = (
            recorded::requests(&run).unwrap(),
            Chains::read(&run).unwrap().unwrap(),
        );
        let served = residual::replay(sent, chains, BLOCK, pool(), pool(), Legs::Relayed).await;
        let served = served.unwrap();
        let [first, second] = &served[..] else {
            panic!("two requests are served");
        };
        assert_eq!(first.sent_ms, first.start_ms);
        assert_eq!(first.e2e > 2.0, read_ms == 1000.0, "{first:?}");
        assert_eq!(first.e2e < 0.5, read_ms == 40.0, "{first:?}");
        let left = first.sent_ms + first.e2e * 1e3 + 400.0;
        assert!(
            (second.sent_ms - left).abs() < 1.0,
            "{read_ms} {second:?} {left}"
        );
        // It goes on from the first turn's blocks, which the unit holds by then.
        assert_eq!(second.missed_tokens, 10 * BLOCK);
    }
    std::fs::remove_dir_all(&run).unwrap();
}

/// Several requests that go on from one answer, as the sub-agents a turn starts, are sent
/// in the order the run sent them, every time: a replay does not hang on the order in
/// which their tasks wake.
#[tokio::test(start_paused = true)]
async fn requests_that_go_on_from_one_answer_are_sent_in_their_order_every_time() {
    let run = std::env::temp_dir().join(format!("atomesh-calibrate-{}-fan", std::process::id()));
    let _ = std::fs::remove_dir_all(&run);
    std::fs::create_dir_all(run.join("bench")).unwrap();
    // A turn of 100 blocks, then twelve sub-agents at the same millisecond, 400 ms after
    // its answer, with prompts that begin with the turn's and go on for 20 to 240 blocks:
    // more than a step carries, so that the order they come in decides what each waits.
    let mut chains = format!(
        "{{\"hash\":{{\"block\":64}}}}\n\
         {{\"request_id\":\"r0\",\"blocks\":{{\"keep\":0,{}}}}}\n",
        span(0, 100)
    );
    let row = |id: usize, session: &str, parent: &str, start: f64, blocks: usize| {
        format!(
            "{{\"request_id\":\"r{id}\",\"session\":\"{session}\"{parent},\"t_start_ms\":{},\
             \"ttft_ms\":50,\"e2e_ms\":100,\"prompt_tokens\":{},\"output_tokens\":{ANSWER},\
             \"status\":200}}\n",
            START_MS + start,
            blocks * BLOCK
        )
    };
    let mut rows = row(0, "s", "", 0.0, 100);
    for agent in 1..=12 {
        let from = 1000 * agent;
        let _ = writeln!(
            chains,
            "{{\"request_id\":\"r{agent}\",\"blocks\":{{\"after\":\"r0\",\"keep\":100,{}}}}}",
            span(from as u64, 20 * agent as u64)
        );
        let parent = ",\"parent_session\":\"s\"";
        rows += &row(agent, &format!("s{agent}"), parent, 500.0, 100 + 20 * agent);
    }
    std::fs::write(run.join("bench/chains.jsonl"), chains).unwrap();
    std::fs::write(run.join("bench/requests.jsonl"), rows).unwrap();
    // The replay reads a request for a second: the sub-agents wait for the turn's answer.
    let table = Calibration {
        read_prompt_ms: 1000.0,
        ..truth("vllm")
    };
    let pool = || Pool {
        table: table.clone(),
        capacity_blocks: None,
        lower_blocks: None,
        served: vec![1.0],
        groups: Vec::new(),
        recorded: Vec::new(),
    };
    let mut replays = Vec::new();
    for _ in 0..4 {
        let sent = recorded::requests(&run).unwrap();
        let chains = Chains::read(&run).unwrap().unwrap();
        let served = residual::replay(sent, chains, BLOCK, pool(), pool(), Legs::AtOnce).await;
        let served = served.unwrap();
        assert_eq!(served.len(), 13);
        // They are sent together, when the turn's answer is whole and the pause is over.
        let together = served[0].sent_ms + served[0].e2e * 1e3 + 400.0;
        assert!(served[1..]
            .iter()
            .all(|agent| (agent.sent_ms - together).abs() < 1.0));
        replays.push(format!("{served:?}"));
    }
    assert!(
        replays.iter().all(|replay| *replay == replays[0]),
        "the replays differ"
    );
    std::fs::remove_dir_all(&run).unwrap();
}

/// The replay of a run is the same every time it is made, to the last digit: with caches
/// that hold every block, and with caches that evict.
#[tokio::test(start_paused = true)]
async fn the_replay_of_a_run_is_the_same_every_time() {
    let run = std::env::temp_dir().join(format!("atomesh-calibrate-{}-same", std::process::id()));
    let _ = std::fs::remove_dir_all(&run);
    workload(&run, &[]);
    for (device, lower) in [(None, None), (Some(20_000), Some(20_000))] {
        let pool = || Pool {
            table: truth("vllm"),
            capacity_blocks: device,
            lower_blocks: lower,
            served: vec![1.0; UNITS],
            groups: Vec::new(),
            recorded: Vec::new(),
        };
        let replay = || async {
            let sent = recorded::requests(&run).unwrap();
            let chains = Chains::read(&run).unwrap().unwrap();
            let served = residual::replay(sent, chains, BLOCK, pool(), pool(), Legs::AtOnce).await;
            let served = served.unwrap();
            format!("{served:?}")
        };
        let (one, other) = (replay().await, replay().await);
        assert!(
            one == other,
            "two replays of one run differ, with caches of {device:?} blocks"
        );
    }
    std::fs::remove_dir_all(&run).unwrap();
}

/// The units a run's step groups name step together in the replay: a short prompt waits
/// for the long step of the unit beside it, which it does not where each steps alone.
#[tokio::test(start_paused = true)]
async fn the_units_of_a_step_group_are_replayed_in_one_loop() {
    let run = std::env::temp_dir().join(format!("atomesh-calibrate-{}-group", std::process::id()));
    let _ = std::fs::remove_dir_all(&run);
    std::fs::create_dir_all(run.join("bench")).unwrap();
    // Two sessions at once: a prompt of 100 blocks and one of 5.
    let chains = format!(
        "{{\"hash\":{{\"block\":64}}}}\n\
         {{\"request_id\":\"r0\",\"blocks\":{{\"keep\":0,{}}}}}\n\
         {{\"request_id\":\"r1\",\"blocks\":{{\"keep\":0,{}}}}}\n",
        span(0, 100),
        span(1000, 5)
    );
    let row = |id: &str, session: &str, blocks: usize| {
        format!(
            "{{\"request_id\":\"{id}\",\"session\":\"{session}\",\"t_start_ms\":{START_MS},\
             \"prompt_tokens\":{},\"output_tokens\":{ANSWER},\"status\":200}}\n",
            blocks * BLOCK
        )
    };
    std::fs::write(run.join("bench/chains.jsonl"), chains).unwrap();
    let rows = row("r0", "a", 100) + &row("r1", "b", 5);
    std::fs::write(run.join("bench/requests.jsonl"), rows).unwrap();
    // A step of 6400 tokens takes 208 ms, one of 320 tokens 86.4 ms.
    for (groups, short) in [(vec![Some(0), Some(0)], 0.208), (vec![None, None], 0.0864)] {
        let pool = |groups: &[Option<usize>]| Pool {
            table: truth("atom"),
            capacity_blocks: None,
            lower_blocks: None,
            served: vec![1.0; 2],
            groups: groups.to_vec(),
            recorded: Vec::new(),
        };
        let sent = recorded::requests(&run).unwrap();
        let chains = Chains::read(&run).unwrap().unwrap();
        let served = residual::replay(sent, chains, BLOCK, pool(&groups), pool(&[]), Legs::Relayed);
        let served = served.await.unwrap();
        let of = |blocks: usize| {
            served
                .iter()
                .find(|request| request.prompt_tokens == blocks * BLOCK)
        };
        let (long, quick) = (of(100).unwrap(), of(5).unwrap());
        assert_ne!(long.prefill_unit, quick.prefill_unit);
        assert!((long.prefill - 0.208).abs() < 0.002, "{groups:?} {long:?}");
        assert!(
            (quick.prefill - short).abs() < 0.002,
            "{groups:?} {quick:?}"
        );
    }
    std::fs::remove_dir_all(&run).unwrap();

    // A run's units are named as the residual names them, or by their scrape target.
    let unit = |name: &str| Measured {
        name: name.into(),
        split: Vec::new(),
        requests: 0.0,
        queue: Times::default(),
        compute: Times::default(),
        prompt_tokens: 0.0,
        device_tokens: 0.0,
        missed_tokens: 0.0,
        waiting: Vec::new(),
    };
    let units = ["prefill-0/0", "prefill-1/1", "prefill-2/0", "prefill-3/1"].map(unit);
    let groups = step_groups("prefill-2+prefill-3/1 prefill-0/0", &units);
    assert_eq!(groups, Ok(vec![Some(1), None, Some(0), Some(0)]));
    let unknown = step_groups("prefill-0+prefill-9", &units).unwrap_err();
    assert!(
        unknown.contains("`prefill-9`") && unknown.contains("prefill-3/1"),
        "{unknown}"
    );
}

/// With the step the run was served with in the tables, the replay is the run again but
/// for the units its sessions are put on: the residual is small. The queues, the prefill
/// and the time to first token come out as measured to 0.02 s and a sixth.
fn assert_replayed(run: &Path, backend: &str) {
    let known = CalibrateArgs {
        prefill_step_ms: Some(StepPoints(truth(backend).prefill_step_ms)),
        ..args(run, false)
    };
    command(known).unwrap();
    let notes = written(run).2;
    let alike = |measured: &[f64], replayed: &[f64]| {
        let near = |(measured, replayed): (&f64, &f64)| {
            (measured - replayed).abs() <= 0.02 + measured / 6.0
        };
        measured.iter().zip(replayed).all(near)
    };
    for cells in [
        "| all prefill units | prefill queue |",
        "| all prefill units | prefill |",
        "| all decode units | decode queue |",
    ] {
        let row = row(&notes, cells);
        assert_eq!(row.len(), 10, "{cells} {row:?}");
        // The requests of the window, but for those at its edges.
        assert!((row[0] - row[5]).abs() <= row[0] / 50.0, "{cells} {row:?}");
        assert!(alike(&row[1..5], &row[6..]), "{cells} {row:?}");
    }
    let (client, replay) = (
        row(&notes, "| the client's |"),
        row(&notes, "| the replay's |"),
    );
    assert!(alike(&client[1..], &replay[1..]), "{client:?} {replay:?}");
}

/// A run directory that says its engines' limits in the run block and has the step logs
/// of its prefill units needs no flag: the fingerprints are the run block's, the step is
/// read from the logs by the size of its batch, and the notes say so. A flag wins over
/// the run block; a limit that neither gives is asked for by its key and its flag.
#[tokio::test(start_paused = true)]
async fn a_run_with_its_limits_and_step_logs_needs_no_flags() {
    let run = synthetic("atom", "limits").await;
    let bare = || CalibrateArgs {
        prefill_parallelism: None,
        prefill_max_num_batched_tokens: None,
        decode_parallelism: None,
        decode_max_num_batched_tokens: None,
        decode_max_num_seqs: None,
        ..args(&run, true)
    };
    let asked = command(bare()).unwrap_err();
    let (key, flag) = ("`prefill_parallelism`", "--prefill-parallelism");
    assert!(asked.contains(key) && asked.contains(flag), "{asked}");

    let config = run.join("config.md");
    let block = std::fs::read_to_string(&config).unwrap();
    let limits = format!(
        "prefill_parallelism: dep2\ndecode_parallelism: dep1\ndecode_max_num_seqs: 16\n\
         prefill_max_num_batched_tokens: {BUDGET}\ndecode_max_num_batched_tokens: 512\n\
         prefill_long_prefill_token_threshold: 4096\nstep_groups: prefill-0/0+prefill-0/1\n"
    );
    let end = block.rfind("```").unwrap();
    std::fs::write(
        &config,
        format!("{}{limits}{}", &block[..end], &block[end..]),
    )
    .unwrap();
    // The engines' logs: a step every 300 ms, of the table's time for its batch, with
    // one to three requests running, which add nothing.
    let truth = truth("atom");
    std::fs::create_dir_all(run.join("engine")).unwrap();
    for unit in 0..UNITS {
        let mut log = format!("{{\"steplog\":1,\"unit\":\"prefill-0@{unit}\"}}\n");
        for step in 0..((RUN_S * 1e3) as usize / 300) {
            let tokens = [256, 1024, 2048, 3072, 4096, 6144, BUDGET][(step + 3 * unit) % 7];
            let begins = START_MS + (step * 300 + 37 * unit) as f64;
            let ends = begins + truth.step(tokens, 0).as_secs_f64() * 1e3;
            let _ = writeln!(
                log,
                "{{\"t_sched_ms\":{begins},\"t_out_ms\":{ends},\"tokens\":{tokens},\
                 \"requests\":1,\"running\":{},\"waiting\":0}}",
                1 + step % 3
            );
        }
        let file = format!("engine/steplog-prefill-0@{unit}.jsonl");
        std::fs::write(run.join(file), log).unwrap();
    }
    command(bare()).unwrap();
    let (prefill, decode, notes) = written(&run);
    let limits = |table: &Calibration| {
        let serving = &table.fingerprint;
        let bounds = (serving.max_num_seqs, serving.max_num_batched_tokens);
        (
            serving.parallelism.clone(),
            bounds,
            serving.long_prefill_token_threshold,
        )
    };
    assert_eq!(limits(&prefill), ("dep2".to_string(), (64, BUDGET), 4096));
    assert_eq!(limits(&decode), ("dep1".to_string(), (16, 512), 0));
    assert!(notes.contains("read from the step logs"), "{notes}");
    assert!(
        notes.contains("step together (prefill-0/0+prefill-0/1)"),
        "{notes}"
    );
    assert_eq!(prefill.per_request_ms, 0.0);
    for tokens in [1, 700, BUDGET / 4, 5000, BUDGET] {
        let (read, truth) = (prefill.step(tokens, 0), truth.step(tokens, 0));
        let (read, truth) = (read.as_secs_f64() * 1e3, truth.as_secs_f64() * 1e3);
        assert!(
            (read - truth).abs() < truth / 50.0,
            "a step of {tokens}: {read} for {truth}"
        );
    }
    // A flag wins over the run block.
    let flagged = CalibrateArgs {
        prefill_parallelism: Some("dep4".into()),
        ..bare()
    };
    command(flagged).unwrap();
    assert_eq!(written(&run).0.fingerprint.parallelism, "dep4");
    // A log of one unit of two is no step log of the run.
    std::fs::remove_file(run.join("engine/steplog-prefill-0@1.jsonl")).unwrap();
    let half = command(bare()).unwrap_err();
    assert!(half.contains("none of prefill-0/1"), "{half}");
    // Without step logs the series are still there to fit from. A step log that is of
    // no unit of the run, as one named by a target of two ranks, is not read, and the
    // notes say so with the names they looked for.
    let log = run.join("engine/steplog-prefill-0@0.jsonl");
    std::fs::rename(log, run.join("engine/steplog-prefill-0.jsonl")).unwrap();
    command(bare()).unwrap();
    let (prefill, _, notes) = written(&run);
    assert_eq!(prefill.prefill_step_ms.len(), 2);
    assert!(!notes.contains("read from the step logs"), "{notes}");
    let unread = "were not read: steplog-prefill-0.jsonl. A unit's log is named \
                  `steplog-prefill-0@0.jsonl`, `steplog-prefill-0@1.jsonl`";
    assert!(notes.contains(unread), "{notes}");
    std::fs::remove_file(run.join("engine/steplog-prefill-0.jsonl")).unwrap();
    command(bare()).unwrap();
    assert!(!written(&run).2.contains("were not read"));
    // A step fitted from the series holds a unit's wait for the unit beside it: the run
    // block's step groups are left out of its replay, which is the replay of a run that
    // names none.
    let replayed = |groups: Option<String>| {
        let series = CalibrateArgs {
            no_residual: false,
            step_groups: groups,
            ..bare()
        };
        command(series).unwrap();
        let notes = written(&run).2;
        (row(&notes, "| all prefill units | prefill queue |"), notes)
    };
    let (grouped, notes) = replayed(None);
    assert!(
        notes.contains("step each on its own in the replay"),
        "{notes}"
    );
    assert_eq!(grouped, replayed(Some(String::new())).0);
    std::fs::remove_dir_all(&run).unwrap();
}

/// From a vLLM run served with a known table the tool gets the table back, with the
/// fingerprint of the run and of the limits it is told, and the replay with the run's own
/// step gives the run's queues and its time to first token.
#[tokio::test(start_paused = true)]
async fn a_fit_recovers_the_table_a_vllm_run_was_served_with() {
    let run = synthetic("vllm", "vllm").await;
    command(args(&run, false)).unwrap();
    let (prefill, decode, notes) = written(&run);
    assert_recovered(&prefill, &decode);
    let fingerprint = |parallelism: &str, seqs, budget| Fingerprint {
        model: "synthetic".into(),
        backend: "vllm".into(),
        parallelism: parallelism.into(),
        max_num_seqs: seqs,
        max_num_batched_tokens: budget,
        long_prefill_token_threshold: 0,
        block_tokens: BLOCK,
    };
    assert_eq!(prefill.fingerprint, fingerprint("TP1", 64, BUDGET));
    assert_eq!(decode.fingerprint, fingerprint("TP2", 32, 1024));
    // A prefill unit's table has no hand-off, and both have the step.
    assert_eq!((prefill.handoff_ms, prefill.decode_step_ms), (0.0, 0.0));
    assert_eq!(prefill.prefill_step_ms, decode.prefill_step_ms);

    // Measured n, mean, P50, P90, P99, then the replay's, for every unit.
    for unit in [
        "| prefill-0/0 | prefill queue |",
        "| prefill-1/0 | prefill |",
        "| decode-0/1 | decode queue |",
    ] {
        assert_eq!(row(&notes, unit).len(), 10, "{unit}");
    }
    assert!(
        notes.contains("Requests waiting on the prefill units"),
        "{notes}"
    );
    assert_replayed(&run, "vllm");

    // The notes say which of the client's rows the tables rest on, and the caches the
    // replay's units had.
    assert!(
        notes.contains("0 rows of another status than 200"),
        "{notes}"
    );
    let caches = "device tier of blocks without a bound and no lower tier of its own";
    assert!(notes.contains(caches), "{notes}");
    // A lower tier that units share is not one of each unit: the replay has none such.
    let config = run.join("config.md");
    let block = std::fs::read_to_string(&config).unwrap();
    let shared = block.replace(
        "max_num_seqs: 64",
        "max_num_seqs: 64\nlower_tier_blocks: 9 shared",
    );
    std::fs::write(&config, shared).unwrap();
    let refused = command(args(&run, false)).unwrap_err();
    assert!(
        refused.contains("`lower_tier_blocks` is '9 shared'"),
        "{refused}"
    );
    let own = block.replace(
        "max_num_seqs: 64",
        "max_num_seqs: 64\nlower_tier_blocks: unbounded",
    );
    std::fs::write(&config, own).unwrap();
    command(args(&run, false)).unwrap();
    let own = "a lower tier of blocks without a bound of its own";
    assert!(written(&run).2.contains(own));
    std::fs::write(&config, block).unwrap();

    // Without the chains there is no residual, and the tool says what it lacks; it
    // leaves no table without its notes.
    std::fs::remove_file(run.join("bench/chains.jsonl")).unwrap();
    std::fs::remove_dir_all(run.join("out")).unwrap();
    let refused = command(args(&run, false)).unwrap_err();
    assert!(refused.contains("chains.jsonl"), "{refused}");
    assert!(!run.join("out/calibration_prefill.json").exists());
    // Answers of one token give no decode step: no table is made of them.
    let rows = run.join("bench/requests.jsonl");
    let answered = std::fs::read_to_string(&rows).unwrap();
    let one = answered.replace(
        &format!("\"output_tokens\":{ANSWER}"),
        "\"output_tokens\":1",
    );
    assert_ne!(one, answered);
    std::fs::write(&rows, one).unwrap();
    let refused = command(args(&run, true)).unwrap_err();
    assert!(
        refused.contains("`decode_step_ms` cannot be fitted"),
        "{refused}"
    );
    std::fs::write(&rows, answered).unwrap();
    command(args(&run, true)).unwrap();
    assert!(written(&run).2.contains("Not computed (`--no-residual`)"));
    // A step that is known from the engine takes the place of the fitted one.
    let known = CalibrateArgs {
        prefill_step_ms: Some("1:100, 8192:300".parse().unwrap()),
        ..args(&run, true)
    };
    command(known).unwrap();
    let (prefill, decode, notes) = written(&run);
    assert_eq!(prefill.prefill_step_ms, vec![(1, 100.0), (8192, 300.0)]);
    assert_eq!(decode.prefill_step_ms, prefill.prefill_step_ms);
    assert!(notes.contains("given with `--prefill-step-ms`"), "{notes}");
    assert!("1:100,8192".parse::<StepPoints>().is_err());
    std::fs::remove_dir_all(&run).unwrap();
}

/// An ATOM run is read as its servers export it: a rank is a unit, a request's prefill is
/// read from one of an engine's workers, the tokens a server counts for its ranks together
/// are parted evenly, and the decode leg comes after the prefill engine's answer, so both
/// servers read. A run without the prefill histogram is refused with what to do.
#[tokio::test(start_paused = true)]
async fn a_fit_reads_an_atom_run_by_its_ranks_and_its_relayed_legs() {
    let run = synthetic("atom", "atom").await;
    command(args(&run, false)).unwrap();
    let (prefill, decode, notes) = written(&run);
    assert_recovered(&prefill, &decode);
    assert_eq!(prefill.fingerprint.backend, "atom");
    assert!(notes.contains("even parts"), "{notes}");
    let queue = row(&notes, "| prefill-0/1 | prefill queue |");
    assert_eq!(queue.len(), 10, "{queue:?}");
    assert_eq!(row(&notes, "| the replay's, of prefill-0/1 |").len(), 5);
    assert_replayed(&run, "atom");

    // The run of virtual workers that stand for such engines says `mocker`, which does
    // not tell how its legs were sent: the tool asks, and does not guess.
    let config = run.join("config.md");
    let block = std::fs::read_to_string(&config).unwrap();
    std::fs::write(&config, block.replace("backend: atom", "backend: mocker")).unwrap();
    let asked = command(args(&run, true)).unwrap_err();
    assert!(asked.contains("--legs relayed"), "{asked}");
    let told = CalibrateArgs {
        legs: Some(LegsSent::Relayed),
        ..args(&run, true)
    };
    command(told).unwrap();
    let (prefill, decode, _) = written(&run);
    // Its tables are for the engine such workers are started as: a worker of that kind
    // serves with them, one of the other kind does not.
    assert_eq!(prefill.fingerprint.backend, "atom");
    assert!(serves(&prefill, "atom").is_ok() && serves(&decode, "atom").is_ok());
    let other = serves(&prefill, "vllm").unwrap_err();
    assert!(other.contains("was measured on"), "{other}");
    assert_recovered_from(&prefill, &decode, "atom");
    // Decode units that time no first step of their requests, as the virtual workers'
    // do not, but for one request late in the run: the tables take no first step from
    // that one, and the rule shares the decode legs out by what the units' queues counted.
    let decodes = run.join("metrics/decode-0.prom");
    let timed = std::fs::read_to_string(&decodes).unwrap();
    let (mut untimed, mut late) = (String::new(), false);
    for line in timed.lines() {
        if let Some(stamp) = line.strip_prefix("# scrape_ts_ms ") {
            late = stamp.parse::<f64>().unwrap() > START_MS + 60_000.0;
        }
        let series = line.rsplit_once(' ').map_or(line, |(series, _)| series);
        let one = late && series.contains("dp_rank=\"0\"");
        let _ = match line.starts_with("atom:prefill_request_gpu_forward_seconds") {
            false => writeln!(untimed, "{line}"),
            true if one && series.contains("_sum") => writeln!(untimed, "{series} 0.5"),
            true => writeln!(untimed, "{series} {}", one as u8),
        };
    }
    std::fs::write(&decodes, untimed).unwrap();
    let by_rule = CalibrateArgs {
        legs: Some(LegsSent::Relayed),
        ..args(&run, false)
    };
    command(by_rule).unwrap();
    let (_, decode, notes) = written(&run);
    assert_eq!(decode.decode_first_step_ms, 0.0);
    assert!(
        notes.contains("timed a first step for 1 of their"),
        "{notes}"
    );
    let second = row(&notes, "| decode-0/1 | decode queue |");
    assert!(second.len() == 10 && second[5] > 1000.0, "{second:?}");
    std::fs::write(&decodes, timed).unwrap();
    std::fs::write(&config, block).unwrap();

    let scrapes = run.join("metrics/prefill-0.prom");
    let all = std::fs::read_to_string(&scrapes).unwrap();
    let kept: Vec<&str> = all
        .lines()
        .filter(|line| !line.contains("gpu_forward"))
        .collect();
    std::fs::write(&scrapes, kept.join("\n")).unwrap();
    let refused = command(args(&run, false)).unwrap_err();
    let named = "prefill-0/0 have no atom:prefill_request_gpu_forward_seconds";
    assert!(
        refused.contains(named) && refused.contains("ATOM_ENABLE_METRICS_DEVICE_TIMER=1"),
        "{refused}"
    );
    std::fs::remove_dir_all(&run).unwrap();
}

/// The mean a row of the residual has measured, and the mean it has replayed: `near` when
/// the two are within 2% and 2 ms, and the requests behind them within 1%.
fn means(notes: &str, cells: &str) -> (f64, f64, bool) {
    let row = row(notes, cells);
    assert_eq!(row.len(), 10, "{cells} {row:?}");
    let near = (row[1] - row[6]).abs() <= 0.002 + row[1] / 50.0
        && (row[0] - row[5]).abs() <= row[0] / 100.0;
    (row[1], row[6], near)
}

/// The numbers of the row of `unit` in the table of the notes whose head begins with
/// `head`; a share is read without its percent sign.
fn in_table(notes: &str, head: &str, unit: &str) -> Vec<f64> {
    let table = notes.lines().skip_while(|line| !line.starts_with(head));
    let mut rows = table.take_while(|line| line.starts_with('|'));
    let row = rows.find(|line| line.starts_with(&format!("| {unit} |")));
    let row = row.unwrap_or_else(|| panic!("no row of {unit} under '{head}' in\n{notes}"));
    let number = |cell: &str| cell.trim().trim_end_matches('%').parse().ok();
    row.split('|').skip(2).filter_map(number).collect()
}

/// The tokens a request misses, measured and replayed, as the notes say them.
fn missed(notes: &str) -> (f64, f64) {
    let line = notes
        .lines()
        .find(|line| line.starts_with("Tokens a request misses"));
    let numbers: Vec<f64> = line
        .unwrap_or_else(|| panic!("no tokens missed in\n{notes}"))
        .split([' ', ','])
        .filter_map(|word| word.parse().ok())
        .collect();
    (numbers[0], numbers[1])
}

/// A run whose router wrote decision records is replayed with every leg on the unit its
/// rows name as dispatched, the last attempt's, and with the tables the run was served
/// with the replay is the run again, unit by unit. A request without rows is placed by
/// the rule and counted, records that name other units than the scrapes are not used,
/// and a run of chats has its chains from the records.
#[tokio::test(start_paused = true)]
async fn a_run_with_decision_records_is_replayed_where_its_router_placed_it() {
    let layout = Layout {
        records: true,
        ..Layout::default()
    };
    let (run, blocks) = laid_out("vllm", "records", layout).await;
    let table = run.join("truth.json");
    std::fs::write(&table, serde_json::to_string(&truth("vllm")).unwrap()).unwrap();
    // The decode units' limits are the table's too, so that it is taken for them.
    let placed = || CalibrateArgs {
        replay_prefill_table: Some(table.clone()),
        replay_decode_table: Some(table.clone()),
        decode_parallelism: Some("TP1".into()),
        decode_max_num_batched_tokens: Some(BUDGET),
        decode_max_num_seqs: None,
        ..args(&run, false)
    };
    command(placed()).unwrap();
    let notes = written(&run).2;
    let requests = recorded::requests(&run).unwrap().len();
    let by_records = format!("{requests} prefill legs and {requests} decode legs go to the unit");
    assert!(notes.contains(&by_records), "{notes}");
    assert!(notes.contains("0 prefill legs and 0 decode legs have no such row"));
    // The units are matched by their names as numbers: port 9001 is the first.
    let matched = "| prefill-1/0 | http://prefill:10000 |";
    assert!(notes.contains(matched) && notes.contains("| decode-0/0 | http://decode:9001 |"));
    for cells in [
        "| prefill-0/0 | prefill queue |",
        "| prefill-1/0 | prefill queue |",
        "| prefill-1/0 | prefill |",
        "| decode-0/0 | decode queue |",
        "| decode-0/1 | decode queue |",
    ] {
        let (measured, replayed, near) = means(&notes, cells);
        assert!(near, "{cells} {measured} {replayed}\n{notes}");
    }
    let (measured, replayed) = missed(&notes);
    assert!(
        (measured - replayed).abs() < measured / 100.0,
        "{measured} {replayed}"
    );
    let (client, replay) = (
        row(&notes, "| the client's |"),
        row(&notes, "| the replay's |"),
    );
    assert!(
        (client[1] - replay[1]).abs() <= 0.001 + client[1] / 100.0,
        "{client:?} {replay:?}"
    );
    let whole = row(&notes, "| all prefill units | prefill queue |");

    // The time the router took to send a request on is in the rows too, on a clock five
    // seconds ahead of the client's: the replay takes it from there, and the fitted time
    // before an engine sees a prompt is the engines' alone.
    assert!(
        notes.contains("the run's router took to send it on"),
        "{notes}"
    );
    let read_ms = written(&run).0.read_prompt_ms;
    let truth_ms = truth("vllm").read_prompt_ms;
    assert!((read_ms - truth_ms).abs() < 2.5, "{read_ms}");

    // The replay that is the run again sent no request later than the run did, on either
    // unit, and offered what the run offered.
    let (late, load) = ("| sent later than the run, by unit |", "| load offered |");
    for unit in ["prefill-0/0", "prefill-1/0"] {
        let sent_later = in_table(&notes, late, unit);
        // The unit's own requests: as many as the replay served on it.
        let served = row(&notes, &format!("| {unit} | prefill queue |"))[5];
        assert_eq!(sent_later, [served, 0.0, 0.0, 0.0]);
        let offered = in_table(&notes, load, unit);
        assert!(
            (offered[2] - 100.0).abs() < 0.5 && (offered[5] - 100.0).abs() < 0.5,
            "{offered:?}"
        );
    }
    let offered = in_table(&notes, load, "all prefill units");
    assert_eq!((offered[2], offered[5]), (100.0, 100.0), "{offered:?}");
    // Through a table whose steps take a third longer the replay answers later than the
    // run did. A client that keeps its pause then sends later: the notes say how many
    // requests of each unit and by how much, and that the engines were offered less than
    // in the run.
    let slow = run.join("slow.json");
    let third_longer = |(tokens, ms): &(usize, f64)| (*tokens, ms * 4.0 / 3.0);
    let slower = Calibration {
        prefill_step_ms: truth("vllm")
            .prefill_step_ms
            .iter()
            .map(third_longer)
            .collect(),
        ..truth("vllm")
    };
    std::fs::write(&slow, serde_json::to_string(&slower).unwrap()).unwrap();
    let slowly = CalibrateArgs {
        replay_prefill_table: Some(slow.clone()),
        ..placed()
    };
    command(slowly).unwrap();
    let notes = written(&run).2;
    let sent_later = in_table(&notes, late, "prefill-1/0");
    let offered = in_table(&notes, load, "all prefill units");
    assert!(
        notes.contains("as a client that keeps its think time sends it"),
        "{notes}"
    );
    // It falls further behind as the window goes on.
    let line = notes
        .lines()
        .find(|line| line.starts_with("Sent later than"));
    let tenths: Vec<f64> = line
        .unwrap()
        .split("tenth")
        .skip(1)
        .filter_map(|after| after.split(' ').find_map(|word| word.parse().ok()))
        .collect();
    assert!(
        tenths.len() == 2 && tenths[0] > 0.0 && tenths[1] > 2.0 * tenths[0],
        "{line:?}"
    );
    assert!(
        sent_later[1] > sent_later[0] / 2.0 && sent_later[2] > 0.5,
        "{sent_later:?}"
    );
    assert!(offered[2] < 99.0 && offered[5] < 99.0, "{offered:?}");
    // The chains of a run of chats are in its records alone.
    let chains = run.join("bench/chains.jsonl");
    let of_bench = std::fs::read_to_string(&chains).unwrap();
    std::fs::remove_file(&chains).unwrap();
    command(placed()).unwrap();
    let notes = written(&run).2;
    assert!(
        notes.contains("as the run's decision records have them"),
        "{notes}"
    );
    assert_eq!(row(&notes, "| all prefill units | prefill queue |"), whole);
    std::fs::write(&chains, of_bench).unwrap();

    // A decode server whose ranks the router does not tell apart is one unit of the
    // records and a scrape target of two units: its legs go to the two by their shares,
    // not all by the rule. Where the run block says which target a worker is, that
    // holds, not the order of the names.
    let file = run.join("router/decisions-20261211T000000000Z-0000.ndjson");
    let rows = std::fs::read_to_string(&file).unwrap();
    let one = rows.replace("http://decode:10000", "http://decode:9001");
    std::fs::write(&file, one).unwrap();
    let config = run.join("config.md");
    let block = std::fs::read_to_string(&config).unwrap();
    let stated = "unit_targets: http://prefill:10000=prefill-0 http://prefill:9001=prefill-1";
    let end = block.rfind("```").unwrap();
    let with_targets = format!("{}{stated}\n{}", &block[..end], &block[end..]);
    std::fs::write(&config, with_targets).unwrap();
    command(placed()).unwrap();
    let notes = written(&run).2;
    assert!(notes.contains(&by_records), "{notes}");
    for said in [
        "as the run block's `unit_targets` says (prefill)",
        "a unit of the records with a scrape target (decode)",
        "| prefill-0/0 | http://prefill:10000 |",
        "| decode-0/0 | http://decode:9001 |",
        "| decode-0/1 | http://decode:9001 |",
    ] {
        assert!(notes.contains(said), "{said}\n{notes}");
    }
    // Each rank has the half of the decode legs that it served in the run, to the few
    // that the engines counted at another time than the client sent them.
    let halves = |unit: &str| {
        let line = notes.lines().find(|line| line.starts_with(unit)).unwrap();
        let cells: Vec<f64> = line
            .split('|')
            .filter_map(|cell| cell.trim().parse().ok())
            .collect();
        (cells[0], cells[1])
    };
    for unit in ["| decode-0/0 | http", "| decode-0/1 | http"] {
        let (dispatched, counted) = halves(unit);
        assert!(
            (dispatched - counted).abs() <= counted / 100.0,
            "{unit} {dispatched} {counted}"
        );
    }
    std::fs::write(&config, block).unwrap();

    // One request in ten without rows: those are placed by the rule, and counted.
    records(&run, pools(layout), false, &blocks, |index| index % 10 != 0);
    let (with, without) = (requests - requests.div_ceil(10), requests.div_ceil(10));
    command(placed()).unwrap();
    let notes = written(&run).2;
    let counted = [
        format!("{with} prefill legs and {with} decode legs go to the unit"),
        format!("{without} prefill legs and {without} decode legs have no such row"),
    ];
    assert!(
        counted.iter().all(|counted| notes.contains(counted)),
        "{notes}"
    );

    // Records that name a unit the scrapes do not have place nothing.
    let file = run.join("router/decisions-20261211T000000000Z-0000.ndjson");
    let rows = std::fs::read_to_string(&file).unwrap();
    let third = "{\"v\":1,\"row\":\"decision\",\"request_id\":\"x\",\"pool\":\"prefill\",\
                 \"dispatched\":\"http://prefill:10001\"}\n";
    std::fs::write(&file, rows + third).unwrap();
    command(placed()).unwrap();
    let notes = written(&run).2;
    let unmatched = "by the rule, as its decision records name 3 units of the pool `prefill`";
    assert!(notes.contains(unmatched), "{notes}");

    // A table of another serving configuration than the run's is not replayed, and the
    // legs of a vLLM run taken as relayed do not add up.
    let other = CalibrateArgs {
        decode_max_num_seqs: Some(32),
        ..placed()
    };
    let refused = command(other).unwrap_err();
    assert!(
        refused.contains("truth.json") && refused.contains("was measured on"),
        "{refused}"
    );
    let relayed = CalibrateArgs {
        legs: Some(LegsSent::Relayed),
        ..args(&run, true)
    };
    assert!(command(relayed).unwrap_err().contains("comes out negative"));
    std::fs::remove_dir_all(&run).unwrap();
}

/// A run of regular workers is one pool whose units serve a request whole: the tool
/// writes one table, with the step, the decode step and, as the time before the engine,
/// all that comes before and after a request's prefill; it places the requests by the
/// records' rows of the pool `regular`, reads how many requests wait on a rank from the
/// state the engine names so, and the replay gives the run's queues.
#[tokio::test(start_paused = true)]
async fn a_run_of_regular_workers_is_fitted_and_replayed_whole() {
    let layout = Layout {
        whole: true,
        records: true,
    };
    let run = laid_out("atom", "regular", layout).await.0;
    // The limits of the one pool are the prefill units'; a decode unit's are not asked.
    let regular = || CalibrateArgs {
        decode_parallelism: None,
        decode_max_num_batched_tokens: None,
        decode_max_num_seqs: None,
        ..args(&run, false)
    };
    command(regular()).unwrap();
    let out = run.join("out");
    let table = Calibration::load(out.join("calibration_regular.json")).unwrap();
    let notes = std::fs::read_to_string(out.join("calibration.md")).unwrap();
    assert!(!out.join("calibration_prefill.json").exists());
    assert!(!out.join("calibration_decode.json").exists());
    assert!(
        notes.contains("Tables: `calibration_regular.json`."),
        "{notes}"
    );
    // The table names no engine of a pair: regular workers serve with it as whatever
    // they are started as.
    assert_eq!(table.fingerprint.backend, "");
    assert!(serves(&table, "sglang").is_ok() && serves(&table, "vllm").is_ok());
    // A whole request's first token comes the hand-off and the first decode step after
    // its prefill: the series do not set them apart from the reading.
    let truth = truth("atom");
    let before = truth.read_prompt_ms + truth.handoff_ms + truth.decode_first_step_ms;
    assert!(
        (table.read_prompt_ms - before).abs() < 3.0,
        "{}",
        table.read_prompt_ms
    );
    assert_eq!((table.handoff_ms, table.decode_first_step_ms), (0.0, 0.0));
    assert!((table.decode_step_ms - truth.decode_step_ms).abs() < 0.05);
    for tokens in [BUDGET / 4, BUDGET] {
        let (fitted, truth) = (table.step(tokens, 0), truth.step(tokens, 0));
        let (fitted, truth) = (fitted.as_secs_f64() * 1e3, truth.as_secs_f64() * 1e3);
        assert!(
            (fitted - truth).abs() < truth / 5.0,
            "a step of {tokens}: {fitted} ms"
        );
    }
    let requests = recorded::requests(&run).unwrap().len();
    let by_records = format!("{requests} requests go to the unit");
    assert!(notes.contains(&by_records) && notes.contains("0 requests have no such row"));
    assert!(
        notes.contains("| regular-0/1 | http://regular:9001@1 |"),
        "{notes}"
    );
    assert!(!notes.contains("decode queue"), "{notes}");
    assert_eq!(row(&notes, "| the replay's, of regular-0/1 |").len(), 5);
    // The requests that wait, of the state `waiting` alone: the most on a unit over the
    // mean of two units is between one and two.
    let waiting = notes
        .lines()
        .find(|line| line.starts_with("Requests waiting on the regular"));
    let waiting = waiting.unwrap_or_else(|| panic!("no waiting requests in\n{notes}"));
    assert!(
        waiting.contains("atom:scheduler_requests{state=\"waiting\"}"),
        "{waiting}"
    );
    let uneven: Vec<f64> = waiting
        .split([' ', ','])
        .filter_map(|word| word.parse().ok())
        .collect();
    assert!(
        uneven.len() == 4 && uneven.iter().all(|most| (1.0..=2.0).contains(most)),
        "{waiting}"
    );

    // Through the table the run was served with, the replay is the run again.
    let served_with = run.join("truth.json");
    std::fs::write(&served_with, serde_json::to_string(&truth).unwrap()).unwrap();
    let known = CalibrateArgs {
        replay_prefill_table: Some(served_with),
        ..regular()
    };
    command(known).unwrap();
    let notes = std::fs::read_to_string(out.join("calibration.md")).unwrap();
    for cells in [
        "| regular-0/0 | prefill queue |",
        "| regular-0/1 | prefill queue |",
        "| all regular units | prefill |",
    ] {
        let (measured, replayed, near) = means(&notes, cells);
        assert!(near, "{cells} {measured} {replayed}\n{notes}");
    }
    let (client, replay) = (
        row(&notes, "| the client's |"),
        row(&notes, "| the replay's |"),
    );
    assert!(
        (client[1] - replay[1]).abs() <= 0.002 + client[1] / 50.0,
        "{client:?} {replay:?}"
    );

    // Such a run has no legs to send one way or the other, and no decode table.
    let legs = CalibrateArgs {
        legs: Some(LegsSent::AtOnce),
        ..regular()
    };
    assert!(command(legs)
        .unwrap_err()
        .contains("--legs is for a P/D run"));
    let decode = CalibrateArgs {
        replay_decode_table: Some(run.join("none.json")),
        ..regular()
    };
    assert!(command(decode)
        .unwrap_err()
        .contains("--replay-decode-table is for a P/D run"));
    std::fs::remove_dir_all(&run).unwrap();
}
