// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! The residual of a fit: the run's own requests through the virtual engines, which are
//! the workers' cache and service-time models, on a clock that does not wait, each leg on
//! the unit the run's decision records say it went to or, where they say none, on a unit
//! chosen so that every unit serves the share of the requests it served in the run.
//! A request is sent when the run sent it, or later where the replay is slower than the
//! run was: as the run's client did, not before the answer it had last of its session tree
//! is whole, and then after the pause the client made. It reaches its engine the time
//! after that the run's router took to send it on, where the records say that too. What
//! a unit then makes of its queue and of its prefill is set against the engines' own
//! histograms.

use std::{
    collections::{BTreeMap, HashMap},
    sync::{Arc, Mutex},
    time::Duration,
};

use tokio::{
    sync::{mpsc, oneshot},
    time::Instant,
};

use super::{
    fit::Times,
    recorded::{Chains, Sent},
};
use crate::{
    service_model::Calibration,
    virtual_workers::{
        EngineConfig, Handoff, Leg, Request, ServiceConfig, StepGroup, VirtualEngine,
    },
};

/// A pool to replay on: its units' table and caches, and the requests each unit served
/// in the run.
pub struct Pool {
    pub table: Calibration,
    /// Blocks of the chains' size a unit's device tier and the tier below it hold.
    pub capacity_blocks: Option<usize>,
    pub lower_blocks: Option<usize>,
    pub served: Vec<f64>,
    /// The group each unit steps together with; None for a unit that steps on its own.
    pub groups: Vec<Option<usize>>,
    /// The unit the run sent each request's leg to, by its records, in the order of the
    /// requests; None, or past the list, for a request that is placed by the rule.
    pub recorded: Vec<Option<usize>>,
}

/// A request as the replay served it.
#[derive(Debug, Clone)]
pub struct Replayed {
    /// When the run sent the request, and when the replay did, in unix ms.
    pub start_ms: f64,
    pub sent_ms: f64,
    /// Seconds from then that the router took to send it on.
    pub routed: f64,
    pub prefill_unit: usize,
    pub decode_unit: usize,
    /// Seconds: the prefill unit's queue and prefill, the decode unit's queue and first
    /// decode step, and the time to the first token.
    pub prefill_queue: f64,
    pub prefill: f64,
    pub decode_queue: f64,
    pub decode_first: f64,
    pub ttft: f64,
    /// Seconds to the last token of the answer.
    pub e2e: f64,
    pub prompt_tokens: usize,
    /// Prompt tokens the prefill unit did not hold, and those the decode unit received.
    pub missed_tokens: usize,
    pub received_tokens: usize,
}

/// The unit of each request. Where the pool is `sticky` a session stays on one unit, its
/// parent's if that has one, else the unit that is furthest below the share of the
/// requests it served in the run. A request without a session, and every request of a
/// pool that is not sticky, is one of its own.
fn placement(requests: &[Sent], served: &[f64], sticky: bool) -> Vec<usize> {
    if served.is_empty() {
        return vec![0; requests.len()];
    }
    let session = |index: usize| requests[index].session.clone().filter(|_| sticky);
    let key = |index: usize| session(index).unwrap_or(format!("#{index}"));
    let mut sizes: HashMap<String, f64> = HashMap::new();
    for index in 0..requests.len() {
        *sizes.entry(key(index)).or_default() += 1.0;
    }
    let total: f64 = served.iter().sum();
    let share = |unit: usize| served[unit] / total.max(1.0) * requests.len() as f64;
    let mut placed = vec![0.0; served.len()];
    let mut homes: HashMap<String, usize> = HashMap::new();
    let mut units = Vec::with_capacity(requests.len());
    for (index, request) in requests.iter().enumerate() {
        let session = key(index);
        let home = match homes.get(&session) {
            Some(home) => *home,
            None => {
                let parent = request.parent_session.as_ref().filter(|_| sticky);
                let parent = parent.and_then(|parent| homes.get(parent));
                let below = |unit: &usize| share(*unit) - placed[*unit];
                let furthest = (0..served.len()).max_by(|a, b| below(a).total_cmp(&below(b)));
                let home = parent.copied().or(furthest).unwrap_or(0);
                placed[home] += sizes[&session];
                homes.insert(session, home);
                home
            }
        };
        units.push(home);
    }
    units
}

fn engines(pool: &Pool, block: usize) -> Result<Vec<Arc<VirtualEngine>>, String> {
    let mut table = pool.table.clone();
    table.fingerprint.block_tokens = block;
    let mut groups: HashMap<usize, StepGroup> = HashMap::new();
    let mut units = Vec::new();
    for unit in 0..pool.served.len() {
        let group = pool.groups.get(unit).copied().flatten();
        let group = group.map(|group| groups.entry(group).or_default().clone());
        let config = EngineConfig {
            block_tokens: block,
            capacity_blocks: pool.capacity_blocks,
            lower_capacity_blocks: pool.lower_blocks,
            service: Some(ServiceConfig {
                serving: table.fingerprint.clone(),
                table: table.clone(),
            }),
            step_groups: group.into_iter().collect(),
            ..Default::default()
        };
        let engine = VirtualEngine::start(config).map_err(|error| error.to_string())?;
        units.push(Arc::new(engine));
    }
    Ok(units)
}

/// For each request, the request of its session tree whose answer the client had whole
/// last before it sent this one, and the seconds from the end of that answer to this
/// request. The requests are in the order they were sent; one whose end is not known is
/// waited for by none.
fn waits_for(requests: &[Sent]) -> Vec<Option<(usize, f64)>> {
    let mut parents: HashMap<&str, &str> = HashMap::new();
    for request in requests {
        if let (Some(session), Some(parent)) = (&request.session, &request.parent_session) {
            parents.insert(session, parent);
        }
    }
    // The session a tree begins with; a tree is not taken to be deeper than 64.
    let root = |session: &str| -> String {
        let mut at = session;
        for _ in 0..64 {
            match parents.get(at) {
                Some(parent) if *parent != at => at = parent,
                _ => break,
            }
        }
        at.to_string()
    };
    let micros = |ms: f64| (ms * 1000.0) as u64;
    let mut ended: HashMap<String, BTreeMap<u64, usize>> = HashMap::new();
    let mut waits = Vec::with_capacity(requests.len());
    for (index, request) in requests.iter().enumerate() {
        let Some(tree) = request.session.as_deref().map(root) else {
            waits.push(None);
            continue;
        };
        let ends = ended.entry(tree).or_default();
        let sent = micros(request.start_ms);
        let last = ends.range(..=sent).next_back();
        waits.push(last.map(|(end, before)| (*before, (sent - end) as f64 / 1e6)));
        if let Some(e2e_ms) = request.e2e_ms {
            ends.insert(micros(request.start_ms + e2e_ms), index);
        }
    }
    waits
}

/// The requests that go on from each request, in the order they were sent, each to be
/// told when that request's answer is whole.
type Followers = Mutex<Vec<Vec<oneshot::Sender<Instant>>>>;

/// Tells those that go on from the request `index` that its answer is whole now: one after
/// the other in the order they were sent, so that a replay is the same every time. (The
/// waiters of a `watch` channel wake in an order tokio draws at random.)
fn ended(followers: &Followers, index: usize) {
    let Ok(mut followers) = followers.lock() else {
        return;
    };
    for follower in std::mem::take(&mut followers[index]) {
        let _ = follower.send(Instant::now());
    }
}

/// Tells the followers of a request when its task ends, however it ends: a task that
/// panics would else leave them waiting for ever on a clock that does not run.
struct Ends {
    followers: Arc<Followers>,
    index: usize,
}

impl Drop for Ends {
    fn drop(&mut self) {
        ended(&self.followers, self.index);
    }
}

/// The time of the replay's clock within which a replay that goes on answers a request:
/// a paused clock jumps there when no task has anything left to wait for.
const STALLED: Duration = Duration::from_secs(24 * 3600);

/// How the router of a backend sends the two legs of a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Legs {
    /// Both at once, as to vLLM engines: the decode engine waits for the prefill engine,
    /// and receives the blocks it does not hold.
    AtOnce,
    /// The decode leg when the prefill engine has answered, as to ATOM engines: the
    /// decode engine receives every block.
    Relayed,
    /// No legs: a unit of the one pool serves the request whole, as a regular worker.
    Whole,
}

impl Legs {
    pub fn of(backend: &str) -> Self {
        match backend {
            "vllm" => Self::AtOnce,
            _ => Self::Relayed,
        }
    }
}

/// Replays `requests`, with their `chains` of blocks of `block` tokens, through the units
/// of the two pools. A leg goes to the unit the run's records name for it; without one,
/// by the rule: the prefill legs of a session on one unit, the decode legs by the units'
/// shares alone. Requests that have no legs are served whole by the units of the first
/// pool. A request waits for the answer its client went on from (`waits_for`). Must run
/// on a paused clock: it takes the run's own hours otherwise.
pub async fn replay(
    requests: Vec<Sent>,
    mut chains: Chains,
    block: usize,
    prefill: Pool,
    decode: Pool,
    legs: Legs,
) -> Result<Vec<Replayed>, String> {
    let (prefill_units, decode_units) = (engines(&prefill, block)?, engines(&decode, block)?);
    let homes = [
        placement(&requests, &prefill.served, true),
        placement(&requests, &decode.served, false),
    ];
    // The time a router took to send a request on; of a request whose rows do not say,
    // the mean of the others'.
    let routed: Vec<f64> = requests
        .iter()
        .filter_map(|request| request.router_ms)
        .collect();
    let mean_ms = routed.iter().sum::<f64>() / (routed.len() as f64).max(1.0) + 0.0;
    let (results, mut served) = mpsc::unbounded_channel();
    let began = Instant::now();
    let first_ms = requests.first().map_or(0.0, |request| request.start_ms);
    let waits = waits_for(&requests);
    let mut followers: Vec<Vec<oneshot::Sender<Instant>>> = Vec::new();
    followers.resize_with(requests.len(), Vec::new);
    let mut told: Vec<Option<oneshot::Receiver<Instant>>> = Vec::new();
    for wait in &waits {
        told.push(wait.map(|(before, _)| {
            let (tell, told) = oneshot::channel();
            followers[before].push(tell);
            told
        }));
    }
    let followers: Arc<Followers> = Arc::new(Mutex::new(followers));
    let mut tasks = tokio::task::JoinSet::new();
    let mut replayed = Vec::new();
    let (tenth, wall) = (
        requests.len().div_ceil(10).max(1),
        std::time::Instant::now(),
    );
    for (index, request) in requests.iter().enumerate() {
        let Some(chain) = chains
            .chain(&request.request_id)
            .filter(|chain| !chain.is_empty())
        else {
            ended(&followers, index);
            continue;
        };
        let after = Duration::from_secs_f64((request.start_ms - first_ms).max(0.0) / 1000.0);
        let recorded = began + after;
        tokio::time::sleep_until(recorded).await;
        let home = |pool: &Pool, rule: &[usize]| {
            let recorded = pool.recorded.get(index).copied().flatten();
            recorded.unwrap_or(rule[index])
        };
        let (prefill_unit, decode_unit) = (home(&prefill, &homes[0]), home(&decode, &homes[1]));
        let prefill_engine = prefill_units[prefill_unit].clone();
        let decode_engine = decode_units.get(decode_unit).cloned();
        let (start_ms, answer) = (request.start_ms, request.output_tokens.max(1));
        let results = results.clone();
        let (wait, told) = (waits[index], told[index].take());
        let ends = Ends {
            followers: followers.clone(),
            index,
        };
        let routed = request.router_ms.unwrap_or(mean_ms).max(0.0) / 1000.0;
        // How far the replay is: a line for every tenth of the requests.
        while let Ok(request) = served.try_recv() {
            replayed.push(request);
        }
        if index % tenth == tenth - 1 {
            eprintln!(
                "calibrate: replay at {:.0} s of the run, {} of {} requests sent on, {} \
                 answered, after {:.0} s",
                (request.start_ms - first_ms) / 1000.0,
                index + 1,
                requests.len(),
                replayed.len(),
                wall.elapsed().as_secs_f64()
            );
        }
        tasks.spawn(async move {
            // Dropped when the task ends: the request's followers are told then.
            let _ends = ends;
            if let (Some((_, pause)), Some(told)) = (wait, told) {
                if let Ok(whole) = told.await {
                    tokio::time::sleep_until(whole + Duration::from_secs_f64(pause)).await;
                }
            }
            let sent = Instant::now();
            let sent_ms = first_ms + sent.duration_since(began).as_secs_f64() * 1e3;
            if routed > 0.0 {
                tokio::time::sleep(Duration::from_secs_f64(routed)).await;
            }
            let transfer = index.to_string();
            let answered = Request::of_blocks(chain.to_vec(), answer, block);
            // A request without legs: its unit prefills the prompt and decodes the answer.
            let Some(decode_engine) = decode_engine.filter(|_| legs != Legs::Whole) else {
                let serving = prefill_engine.run_request(Some(0), answered, Leg::Whole);
                let serving = serving.await;
                let ttft = sent.elapsed().as_secs_f64();
                let Ok(serving) = serving else {
                    return;
                };
                let served = serving.finish().await;
                let _ = results.send(Replayed {
                    start_ms,
                    sent_ms,
                    routed,
                    prefill_unit,
                    decode_unit,
                    prefill_queue: served.queued.as_secs_f64(),
                    prefill: served.prefilled.as_secs_f64(),
                    decode_queue: 0.0,
                    decode_first: 0.0,
                    ttft,
                    e2e: sent.elapsed().as_secs_f64(),
                    prompt_tokens: served.prompt_tokens,
                    missed_tokens: served.prompt_tokens - served.cached_tokens,
                    received_tokens: 0,
                });
                return;
            };
            let prompt = Request::of_blocks(chain.to_vec(), 1, block);
            let leg = Leg::Prefill {
                transfer: Some(transfer.clone()),
            };
            let prefilling = prefill_engine.run_request(Some(0), prompt, leg);
            let (prefilling, decoding) = match legs {
                Legs::AtOnce => {
                    let engine = prefill_engine.clone();
                    let prefilled = async move {
                        let ended = engine.prefilled(&transfer).await;
                        ended
                            .then_some(())
                            .ok_or_else(|| "the prefill was forgotten".to_string())
                    };
                    let handoff = Handoff {
                        prefilled: Box::pin(prefilled),
                        reuses_own: true,
                    };
                    let decoding =
                        decode_engine.run_request(Some(0), answered, Leg::Decode(handoff));
                    tokio::join!(prefilling, decoding)
                }
                // (A request without legs was served whole above.)
                Legs::Relayed | Legs::Whole => {
                    let prefilling = prefilling.await;
                    let handoff = Leg::Decode(Handoff::ready(false));
                    (
                        prefilling,
                        decode_engine.run_request(Some(0), answered, handoff).await,
                    )
                }
            };
            let ttft = sent.elapsed().as_secs_f64();
            let (Ok(prefilling), Ok(decoding)) = (prefilling, decoding) else {
                return;
            };
            let (prefilled, decoded) = (prefilling.finish().await, decoding.finish().await);
            let _ = results.send(Replayed {
                start_ms,
                sent_ms,
                routed,
                prefill_unit,
                decode_unit,
                prefill_queue: prefilled.queued.as_secs_f64(),
                prefill: prefilled.prefilled.as_secs_f64(),
                decode_queue: decoded.queued.as_secs_f64(),
                decode_first: decoded.prefilled.as_secs_f64(),
                ttft,
                e2e: sent.elapsed().as_secs_f64(),
                prompt_tokens: prefilled.prompt_tokens,
                missed_tokens: prefilled.prompt_tokens - prefilled.cached_tokens,
                received_tokens: decoded.received_tokens,
            });
        });
    }
    drop(results);
    // The requests that are still served. One that is answered ends its task, and the
    // last task to end closes the channel.
    loop {
        match tokio::time::timeout(STALLED, served.recv()).await {
            Ok(Some(request)) => replayed.push(request),
            Ok(None) => break,
            Err(_) => {
                return Err(format!(
                    "the replay stalled: {} of {} requests are answered, and no other was in \
                     {} hours of the replay's clock",
                    replayed.len(),
                    requests.len(),
                    STALLED.as_secs() / 3600
                ))
            }
        }
    }
    while let Some(ended) = tasks.join_next().await {
        if ended.is_err_and(|error| error.is_panic()) {
            return Err("a request of the replay panicked: its answer is missing".into());
        }
    }
    replayed.sort_by(|one, other| one.start_ms.total_cmp(&other.start_ms));
    Ok(replayed)
}

/// The quantile `q` of `values`, which are sorted.
pub fn quantile(values: &[f64], q: f64) -> f64 {
    match values.is_empty() {
        true => f64::NAN,
        false => values[((values.len() - 1) as f64 * q).round() as usize],
    }
}

/// How uneven the units' queues are: at every time of `times` where a request waits, the
/// most requests waiting on a unit over the mean of the units; its median and its ninth
/// decile. `waiting` gives a unit's waiting requests at a time.
pub fn unevenness(times: &[f64], units: usize, waiting: impl Fn(usize, f64) -> f64) -> (f64, f64) {
    let mut ratios = Vec::new();
    for time in times {
        let queues: Vec<f64> = (0..units).map(|unit| waiting(unit, *time)).collect();
        let total: f64 = queues.iter().sum();
        if total > 0.0 {
            let most = queues.iter().copied().fold(0.0, f64::max);
            ratios.push(most / (total / units as f64));
        }
    }
    ratios.sort_by(f64::total_cmp);
    (quantile(&ratios, 0.5), quantile(&ratios, 0.9))
}

/// The requests waiting on each prefill unit of the replay as an engine's gauge has them
/// at `time`, in unix ms. An engine counts them when a step ends, which here is when the
/// unit last scheduled requests or ended a prefill before `time`: those it had seen by
/// then and had not scheduled before. `read_ms` is the time before it sees one.
pub fn waiting(replayed: &[Replayed], units: usize, read_ms: f64) -> impl Fn(usize, f64) -> f64 {
    let mut seen: Vec<Vec<f64>> = vec![Vec::new(); units];
    let (mut scheduled, mut steps) = (seen.clone(), seen.clone());
    for request in replayed {
        let unit = request.prefill_unit;
        let at = request.sent_ms + request.routed * 1000.0 + read_ms;
        let begins = at + request.prefill_queue * 1000.0;
        seen[unit].push(at);
        scheduled[unit].push(begins);
        steps[unit].extend([begins, begins + request.prefill * 1000.0]);
    }
    for times in seen.iter_mut().chain(&mut scheduled).chain(&mut steps) {
        times.sort_by(f64::total_cmp);
    }
    // The requests of one step are scheduled at one time, to the rounding of the sums.
    const SAME_MS: f64 = 0.01;
    move |unit, time| {
        let ended = steps[unit].partition_point(|at| *at <= time);
        let Some(step) = ended.checked_sub(1).map(|last| steps[unit][last]) else {
            return 0.0;
        };
        let came = seen[unit].partition_point(|at| *at <= step + SAME_MS);
        let gone = scheduled[unit].partition_point(|at| *at < step - SAME_MS);
        came.saturating_sub(gone) as f64
    }
}

/// A row of the residual: a unit's measured distribution beside the replay's.
pub fn row(name: &str, what: &str, measured: &Times, replayed: &[f64]) -> String {
    let model = Times::of(replayed, measured);
    let cell = |times: &Times| {
        // A unit without requests has no times.
        let seconds = |seconds: f64| match times.requests == 0.0 || seconds.is_nan() {
            true => "-".to_string(),
            false => format!("{seconds:.3}"),
        };
        let quantiles = [0.5, 0.9, 0.99].map(|q| seconds(times.quantile(q)));
        format!(
            "{:.0} | {} | {}",
            times.requests,
            seconds(times.mean),
            quantiles.join(" | ")
        )
    };
    format!(
        "| {name} | {what} | {} | {} |",
        cell(measured),
        cell(&model)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sent(index: usize, session: &str, parent: Option<&str>) -> Sent {
        Sent {
            request_id: index.to_string(),
            session: Some(session.into()),
            parent_session: parent.map(str::to_string),
            start_ms: index as f64,
            ttft_ms: None,
            e2e_ms: None,
            prompt_tokens: 0,
            output_tokens: 0,
            router_ms: None,
        }
    }

    /// A session stays on its unit, a child session goes to its parent's, and the units
    /// get the shares of the requests they served in the run; in a pool that is not
    /// sticky the requests get the shares one by one.
    #[test]
    fn sessions_are_placed_by_the_shares_the_units_served() {
        let mut requests = Vec::new();
        for session in 0..40 {
            for _turn in 0..5 {
                requests.push(sent(requests.len(), &format!("s{session}"), None));
            }
        }
        requests.push(sent(200, "child", Some("s0")));
        let units = placement(&requests, &[300.0, 100.0], true);
        let on = |units: &[usize], unit: usize| units.iter().filter(|home| **home == unit).count();
        assert_eq!((on(&units, 0), on(&units, 1)), (151, 50));
        assert_eq!(units[200], units[0]);
        assert!(units
            .chunks(5)
            .take(40)
            .all(|session| session.iter().all(|u| *u == session[0])));
        let loose = placement(&requests, &[300.0, 100.0], false);
        assert_eq!((on(&loose, 0), on(&loose, 1)), (151, 50));
        assert!(loose
            .chunks(5)
            .take(40)
            .any(|session| session.iter().any(|u| *u != session[0])));
    }

    /// A request waits for the answer its client had last of its session tree, a
    /// sub-agent's session for its parent's, and one whose end is not known is waited for
    /// by none.
    #[test]
    fn a_request_waits_for_the_answer_its_client_went_on_from() {
        // A task that ends without a word, as one that panics, still tells those that
        // wait for its answer.
        let (tell, mut told) = oneshot::channel();
        let followers: Arc<Followers> = Arc::new(Mutex::new(vec![vec![tell]]));
        assert!(told.try_recv().is_err());
        drop(Ends {
            followers,
            index: 0,
        });
        assert!(told.try_recv().is_ok());

        let turn = |index: usize, session: &str, parent: Option<&str>, start: f64, e2e: f64| Sent {
            start_ms: start,
            e2e_ms: (e2e > 0.0).then_some(e2e),
            ..sent(index, session, parent)
        };
        let requests = [
            turn(0, "a", None, 0.0, 1000.0),
            turn(1, "b", None, 100.0, 1000.0),
            // The second turn of `a`, 500 ms after its first answer; its end is not known.
            turn(2, "a", None, 1500.0, 0.0),
            // A sub-agent of `a`, sent while that turn runs: it goes on from the first.
            turn(3, "a-sub", Some("a"), 1600.0, 300.0),
            turn(4, "a", None, 2500.0, 100.0),
            turn(5, "b", None, 2600.0, 100.0),
        ];
        let waits = waits_for(&requests);
        let expected = [
            None,
            None,
            Some((0, 0.5)),
            Some((0, 0.6)),
            Some((3, 0.6)),
            Some((1, 1.5)),
        ];
        assert_eq!(waits, expected);
    }

    /// A unit's waiting requests are counted as its engine counts them, at the end of a
    /// step: the requests the next step takes are still waiting then.
    #[test]
    fn the_waiting_requests_of_a_replay_are_counted_when_a_step_ends() {
        let request = |unit: usize, start_ms: f64, queue: f64| Replayed {
            start_ms,
            sent_ms: start_ms,
            routed: 0.0,
            prefill_unit: unit,
            decode_unit: 0,
            prefill_queue: queue,
            prefill: 0.2,
            decode_queue: 0.0,
            decode_first: 0.0,
            ttft: 0.0,
            e2e: 0.0,
            prompt_tokens: 0,
            missed_tokens: 0,
            received_tokens: 0,
        };
        // The first unit sees requests at 100, 300 and 600 ms; it schedules the first at
        // 500 ms and the others at 1100 ms, and each prefill takes 200 ms. The second
        // sees one at 100 ms and schedules it at 200 ms.
        let replayed = [
            request(0, 0.0, 0.4),
            request(0, 200.0, 0.8),
            request(0, 500.0, 0.5),
            request(1, 0.0, 0.1),
        ];
        let waits = waiting(&replayed, 2, 100.0);
        // Before its first step a unit has counted none. At 500 ms two had come; at
        // 700 ms, the first prefill's end, the third too and the first was gone; at
        // 1300 ms none is left.
        let first = [499.0, 500.0, 700.0, 1099.0, 1100.0, 1300.0, 9000.0].map(|at| waits(0, at));
        assert_eq!(first, [0.0, 2.0, 2.0, 2.0, 2.0, 0.0, 0.0]);
        assert_eq!(
            [waits(1, 150.0), waits(1, 250.0), waits(1, 450.0)],
            [0.0, 1.0, 0.0]
        );
        // At 700 ms two wait on the first unit and none on the second: twice the mean.
        assert_eq!(unevenness(&[50.0, 700.0], 2, &waits), (2.0, 2.0));
    }
}
