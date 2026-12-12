// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! What the engines' series of a recorded run carry of a calibration table, and no more:
//! the step of a unit that prefills from its requests' prefill time against the rate of
//! the tokens they missed, the hand-off and the first decode step from the decode units'
//! own times, the time before an engine sees a prompt as what is left of the client's
//! time to first token, and the decode step from the client's token times. Every number
//! comes with what it was taken from, and what the series cannot tell is said, not set.

use super::{
    recorded::{LoggedStep, RunConfig, Sent, Unit},
    residual::Legs,
};
use crate::service_model::{Calibration, Fingerprint};

/// The series of an engine that the fit reads, by the names its backend gives them.
pub struct Names {
    /// Histogram: a request's wait in the engine before it is first scheduled.
    pub queue: &'static str,
    /// Histogram: a request's prefill, from then to its first token.
    pub compute: &'static str,
    /// Counters: prompt tokens looked up, found in the device tier, found below it.
    pub prompt: &'static str,
    pub device: &'static str,
    pub lower: &'static str,
    /// Gauge: requests waiting.
    pub waiting: &'static str,
    /// What to do about scrapes without the prefill histogram.
    pub without_compute: &'static str,
    /// The engine schedules a step while the one before still runs.
    pub schedules_ahead: bool,
}

impl Names {
    pub fn of(backend: &str) -> Result<Self, String> {
        match backend {
            "vllm" => Ok(Self {
                queue: "vllm:request_queue_time_seconds",
                compute: "vllm:request_prefill_time_seconds",
                prompt: "vllm:prefix_cache_queries_total",
                device: "vllm:prefix_cache_hits_total",
                lower: "vllm:external_prefix_cache_hits_total",
                waiting: "vllm:num_requests_waiting",
                without_compute: "",
                schedules_ahead: true,
            }),
            "atom" | "mocker" => Ok(Self {
                queue: "atom:request_queue_time_seconds",
                compute: "atom:prefill_request_gpu_forward_seconds",
                prompt: "atom:prefix_cache_full_tokens_total",
                device: "atom:prefix_cache_cached_tokens_total",
                lower: "atom:prefix_cache_offload_tokens_total",
                // By rank; `atom:requests_waiting` is of a server's ranks together.
                waiting: "atom:scheduler_requests{state=\"waiting\"}",
                without_compute: ": an ATOM engine exports it when started with \
                                  ATOM_ENABLE_METRICS_DEVICE_TIMER=1, and without a request's \
                                  prefill time the prefill step cannot be fitted",
                schedules_ahead: false,
            }),
            other => Err(format!(
                "config.md: no engine series are known for backend `{other}`"
            )),
        }
    }

    pub fn all(&self) -> [&'static str; 6] {
        [
            self.queue,
            self.compute,
            self.prompt,
            self.device,
            self.lower,
            self.waiting,
        ]
    }
}

/// A distribution as an engine's histogram gives it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Times {
    pub requests: f64,
    pub mean: f64,
    /// `(upper bound in seconds, requests up to it)`, in rising order.
    pub buckets: Vec<(f64, f64)>,
}

impl Times {
    /// A unit's histogram `name` over the window.
    pub fn measured(unit: &Unit, name: &str, window: (f64, f64)) -> Self {
        let grown = |suffix: &str| unit.increase(&format!("{name}_{suffix}"), window.0, window.1);
        let requests = grown("count");
        Self {
            requests,
            mean: grown("sum") / requests.max(1.0),
            buckets: unit.buckets(name, window.0, window.1),
        }
    }

    /// The histogram of `seconds` with the upper bounds of `like`.
    pub fn of(seconds: &[f64], like: &Self) -> Self {
        let up_to = |bound: f64| seconds.iter().filter(|time| **time <= bound).count() as f64;
        Self {
            requests: seconds.len() as f64,
            mean: seconds.iter().sum::<f64>() / (seconds.len() as f64).max(1.0),
            buckets: like
                .buckets
                .iter()
                .map(|(bound, _)| (*bound, up_to(*bound)))
                .collect(),
        }
    }

    /// The quantile `q`, interpolated within its bucket as Prometheus does. A histogram
    /// tells no more: below its first bound, 0.3 s in vLLM's, it is a straight line.
    pub fn quantile(&self, q: f64) -> f64 {
        let total = self.buckets.last().map_or(0.0, |last| last.1);
        let (mut low, mut below) = (0.0, 0.0);
        for (bound, up_to) in &self.buckets {
            if *up_to >= q * total && total > 0.0 {
                if bound.is_infinite() {
                    return low;
                }
                return low + (bound - low) * (q * total - below) / (up_to - below).max(1e-9);
            }
            (low, below) = (*bound, *up_to);
        }
        f64::NAN
    }
}

/// A unit as the engines measured it over the window.
#[derive(Debug, Clone)]
pub struct Measured {
    pub name: String,
    /// The counters the unit was given an even part of.
    pub split: Vec<String>,
    /// The requests the unit served in the window: those its queue histogram counted.
    pub requests: f64,
    pub queue: Times,
    pub compute: Times,
    /// Prompt tokens a request looked up, those it found in the device tier and those it
    /// found in neither tier, a request.
    pub prompt_tokens: f64,
    pub device_tokens: f64,
    pub missed_tokens: f64,
    /// The requests waiting at each scrape, `(unix ms, requests)`.
    pub waiting: Vec<(f64, f64)>,
}

/// The units of a pool as measured, or the series the scrapes lack for it.
pub fn measured(
    units: &[Unit],
    names: &Names,
    window: (f64, f64),
) -> Result<Vec<Measured>, String> {
    let mut pool = Vec::new();
    for unit in units {
        for (series, then) in [(names.queue, ""), (names.compute, names.without_compute)] {
            if !unit.has(&format!("{series}_count")) {
                return Err(format!(
                    "the scrapes of {} have no {series}{then}",
                    unit.name()
                ));
            }
        }
        let grown = |name: &str| unit.increase(name, window.0, window.1);
        let compute = Times::measured(unit, names.compute, window);
        // A decode unit counts no prefill of the requests it serves: its queue counts them.
        let queue = Times::measured(unit, names.queue, window);
        let requests = queue.requests.max(1.0);
        pool.push(Measured {
            name: unit.name(),
            split: unit.split.clone(),
            requests: queue.requests,
            queue,
            prompt_tokens: grown(names.prompt) / requests,
            device_tokens: grown(names.device) / requests,
            missed_tokens: (grown(names.prompt) - grown(names.device) - grown(names.lower))
                / requests,
            waiting: unit.gauge(names.waiting, window.0, window.1),
            compute,
        });
    }
    Ok(pool)
}

/// The mean of `of` over the units, weighted by their requests.
pub fn mean(pool: &[Measured], of: impl Fn(&Measured) -> f64) -> f64 {
    let requests: f64 = pool.iter().map(|unit| unit.requests).sum();
    let weighted: f64 = pool.iter().map(|unit| of(unit) * unit.requests).sum();
    weighted / requests.max(1.0)
}

/// A straight line `y = at_zero + slope * x` through points by least squares, and the
/// share of the variance of `y` it explains.
pub fn line(points: &[(f64, f64)]) -> (f64, f64, f64) {
    let n = points.len() as f64;
    let (sx, sy) = points
        .iter()
        .fold((0.0, 0.0), |(sx, sy), (x, y)| (sx + x, sy + y));
    let (mx, my) = (sx / n.max(1.0), sy / n.max(1.0));
    let sxx: f64 = points.iter().map(|(x, _)| (x - mx).powi(2)).sum();
    let sxy: f64 = points.iter().map(|(x, y)| (x - mx) * (y - my)).sum();
    let syy: f64 = points.iter().map(|(_, y)| (y - my).powi(2)).sum();
    let slope = if sxx > 0.0 { sxy / sxx } else { 0.0 };
    let explained = if sxx > 0.0 && syy > 0.0 {
        sxy * sxy / (sxx * syy)
    } else {
        0.0
    };
    (my - slope * mx, slope, explained)
}

/// The step of the prefill units, `step_s + token_s * tokens` for a batch of tokens.
#[derive(Debug, Clone, PartialEq)]
pub struct Step {
    pub step_s: f64,
    pub token_s: f64,
    /// The bins the line was fitted through, and the variance of `1 / prefill time` it
    /// explains.
    pub bins: usize,
    pub explained: f64,
    /// The median bin: tokens missed a second in a unit, and a request's prefill time.
    pub rate: f64,
    pub prefill_s: f64,
    /// The steps a request's prefill was taken to be: two where the engine schedules a
    /// step ahead.
    pub steps: f64,
}

impl Step {
    /// No fit: what stands for the series' step of a run whose series give none.
    pub fn none(names: &Names) -> Self {
        Self {
            step_s: 0.0,
            token_s: 0.0,
            bins: 0,
            explained: 0.0,
            rate: 0.0,
            prefill_s: 0.0,
            steps: if names.schedules_ahead { 2.0 } else { 1.0 },
        }
    }
}

/// The line through the bins' (tokens missed a second, 1 / prefill time), which must be
/// one a step gives. A step's time is positive and grows with its tokens: 1 / prefill
/// time then falls with the tokens missed a second. A line that does not fall, or
/// explains little of the bins, is no step of the engine, and no table is made of it.
fn falling_line(points: &[(f64, f64)], bin_s: f64) -> Result<(f64, f64, f64), String> {
    let (at_zero, slope, explained) = line(points);
    if !(at_zero > 0.0 && slope < 0.0 && explained >= SERIES_EXPLAINED) {
        return Err(format!(
            "the prefill step cannot be fitted from the series: over {} bins of {bin_s} s the \
             line through (tokens missed a second, 1 / mean prefill time) is {at_zero:.3} / s \
             {slope:+.3e} a token and explains {:.0}% of the variance, where a step that \
             takes longer for more tokens gives a line that falls and explains at least \
             {:.0}%. The step takes the engines' step logs, or `--prefill-step-ms`",
            points.len(),
            explained * 100.0,
            SERIES_EXPLAINED * 100.0
        ));
    }
    Ok((at_zero, slope, explained))
}

/// Fits the step of a prefill unit from the units' series in bins of `bin_s` seconds.
///
/// A request that fits one step takes that step's time, and a step carries the tokens
/// missed since the step before: with a step of `c0 + c1 * tokens` and `R` tokens missed
/// a second, the request's prefill time `t` is `c0 + c1 * R * t`, that is
/// `1 / t = 1 / c0 - (c1 / c0) * R`: a line through the bins' `(R, 1 / t)`. Where the
/// engine schedules a step ahead `t` is two such steps, and `c0` half of what the line
/// gives.
pub fn step(units: &[Unit], names: &Names, window: (f64, f64), bin_s: f64) -> Result<Step, String> {
    let mut points = Vec::new();
    let bins = ((window.1 - window.0) / (bin_s * 1000.0)).floor() as usize;
    let mut times = std::collections::BTreeSet::new();
    for unit in units {
        for bin in 0..bins {
            let from = window.0 + bin as f64 * bin_s * 1000.0;
            let grown = |name: &str| unit.increase(name, from, from + bin_s * 1000.0);
            let requests = grown(&format!("{}_count", names.compute));
            let prefill = grown(&format!("{}_sum", names.compute));
            let missed = grown(names.prompt) - grown(names.device) - grown(names.lower);
            if requests >= 5.0 && prefill > 0.0 && missed > 0.0 {
                points.push((missed / bin_s, requests / prefill));
                times.insert(bin);
            }
        }
    }
    // Eight bins of one time, one of each unit, are one moment of the run's load.
    if times.len() < SERIES_BINS {
        return Err(format!(
            "{} bins of {bin_s} s, at {} times of the run, with requests, prefill time and \
             missed tokens: too few to fit the prefill step, which takes {SERIES_BINS} times",
            points.len(),
            times.len()
        ));
    }
    let (at_zero, slope, explained) = falling_line(&points, bin_s)?;
    let median = |mut values: Vec<f64>| {
        values.sort_by(f64::total_cmp);
        values[values.len() / 2]
    };
    let rate = median(points.iter().map(|point| point.0).collect());
    let prefill_s = 1.0 / median(points.iter().map(|point| point.1).collect());
    // A request that comes to a busy unit which schedules ahead is put behind the step
    // that runs and the step that is scheduled: its prefill, counted from then, is the
    // two steps after the one that runs.
    let steps = if names.schedules_ahead { 2.0 } else { 1.0 };
    let (step_s, token_s) = (1.0 / at_zero / steps, -slope / at_zero);
    Ok(Step {
        steps,
        step_s,
        token_s,
        bins: points.len(),
        explained,
        rate,
        prefill_s,
    })
}

/// What a fit of the step from the series needs: bins at so many times of the run, and
/// a line that explains this share of their variance.
const SERIES_BINS: usize = 8;
const SERIES_EXPLAINED: f64 = 0.1;

/// The step of the prefill units as their engines logged it.
#[derive(Debug, Clone, PartialEq)]
pub struct Logged {
    /// A step's time by the tokens of its batch, `[tokens, ms]` in rising order of tokens,
    /// and what it takes more for each request the unit runs.
    pub points: Vec<(usize, f64)>,
    pub per_request_ms: f64,
    /// The steps of the window, and those of them that were their units' own: not held
    /// by a larger batch of a unit they step with.
    pub steps: usize,
    pub own: usize,
    /// The tokens of the largest batch of the window.
    pub largest: usize,
    /// The share of the steps that were scheduled while the step before them ran, and
    /// the share of the variance of a step's time the points and `per_request_ms` explain.
    pub ahead: f64,
    pub explained: f64,
}

/// Two steps whose outputs are taken within so many ms of each other ran together.
const TOGETHER_MS: f64 = 10.0;
/// The bins of a step's batch size, up to the most a step carries, and the steps a bin
/// needs for a point.
const BINS: usize = 16;
const BIN_STEPS: usize = 20;
/// The share of the variance of the steps' times that the points of a step log explain
/// at least, for them to be the run's step.
const LOG_EXPLAINED: f64 = 0.5;

/// Reads the step of the prefill units from their step logs: its time by the size of its
/// batch, as the median of the steps of a bin of batch sizes, and what it takes more for
/// each running request, from the steps of every bin against the requests their units
/// ran. `groups` names the units that step together: a step that ended with a larger
/// batch of such a unit lasted as long as that batch, and is left out.
pub fn step_from_log(
    logs: &[Vec<LoggedStep>],
    window: (f64, f64),
    groups: &[Option<usize>],
    budget: usize,
) -> Result<Logged, String> {
    let inside = |step: &&LoggedStep| (window.0..=window.1).contains(&step.start_ms);
    let group = |unit: usize| groups.get(unit).copied().flatten();
    let (mut steps, mut ahead, mut largest) = (0, 0, 0);
    // The steps that were their units' own, by bin: tokens, ms, running requests, and
    // whether no unit beside it had a batch as large.
    let mut bins: Vec<Vec<(f64, f64, f64, bool)>> = vec![Vec::new(); BINS];
    for (unit, log) in logs.iter().enumerate() {
        let together =
            |other: &usize| *other != unit && group(unit).is_some() && group(*other) == group(unit);
        let partners: Vec<&Vec<LoggedStep>> = (0..logs.len())
            .filter(together)
            .map(|other| &logs[other])
            .collect();
        for step in log.iter().filter(inside) {
            steps += 1;
            ahead += step.ahead as usize;
            largest = largest.max(step.tokens);
            // The largest batch of a unit that ran its step with this one.
            let beside = partners.iter().flat_map(|partner| {
                let from =
                    partner.partition_point(|other| other.end_ms < step.end_ms - TOGETHER_MS);
                let with = partner[from..]
                    .iter()
                    .take_while(|other| other.end_ms <= step.end_ms + TOGETHER_MS);
                with.map(|other| other.tokens)
            });
            let beside = beside.max();
            if beside.is_none_or(|beside| beside <= step.tokens) {
                let bin = (step.tokens * BINS / budget.max(1)).min(BINS - 1);
                bins[bin].push((
                    step.tokens as f64,
                    step.end_ms - step.start_ms,
                    step.running as f64,
                    beside.is_none_or(|beside| beside < step.tokens),
                ));
            }
        }
    }
    bins.retain(|bin| bin.len() >= BIN_STEPS);
    let own: usize = bins.iter().map(Vec::len).sum();
    if bins.len() < 2 {
        return Err(format!(
            "the step log has {steps} steps in the window, too few of a kind to read a step's \
             time by the size of its batch"
        ));
    }
    let mean = |values: &mut dyn Iterator<Item = f64>| {
        let (sum, count) =
            values.fold((0.0, 0.0), |(sum, count), value| (sum + value, count + 1.0));
        sum / f64::max(count, 1.0)
    };
    // What a step takes more for a running request: within the bins, the line through
    // the requests a unit ran and the time of its step, over the steps whose time no
    // batch as large beside them can have set.
    let (mut covariance, mut variance) = (0.0, 0.0);
    for bin in &bins {
        let clear = || bin.iter().filter(|step| step.3);
        let (ms, running) = (
            mean(&mut clear().map(|step| step.1)),
            mean(&mut clear().map(|step| step.2)),
        );
        covariance += clear()
            .map(|step| (step.2 - running) * (step.1 - ms))
            .sum::<f64>();
        variance += clear().map(|step| (step.2 - running).powi(2)).sum::<f64>();
    }
    let per_request_ms = if variance > 0.0 {
        (covariance / variance).max(0.0)
    } else {
        0.0
    };
    let round = |ms: f64| (ms.max(0.0) * 1e3).round() / 1e3;
    let mut points: Vec<(usize, f64)> = Vec::new();
    for bin in &bins {
        let tokens = mean(&mut bin.iter().map(|step| step.0)).round() as usize;
        let mut alone: Vec<f64> = bin
            .iter()
            .map(|step| step.1 - per_request_ms * step.2)
            .collect();
        alone.sort_by(f64::total_cmp);
        if points.last().is_none_or(|last| last.0 < tokens) {
            points.push((tokens, round(alone[alone.len() / 2])));
        }
    }
    // A step takes time, and most of it for its batch: points of no time, or a cost of a
    // running request that is most of a step, are no step of an engine. A short run of
    // units that mostly wait gives such: a few of its steps last seconds for another
    // reason than their batch, and the line takes them for the cost of a request.
    let all_own = || bins.iter().flatten();
    let mut times: Vec<f64> = all_own().map(|step| step.1).collect();
    times.sort_by(f64::total_cmp);
    let typical = times[times.len() / 2];
    let running = mean(&mut all_own().map(|step| step.2));
    if points.iter().any(|point| point.1 <= 0.0) || per_request_ms * running * 2.0 > typical {
        return Err(format!(
            "the step logs give no step by the size of its batch: the fit comes out as \
             {points:?} with {per_request_ms:.3} ms for each running request, where a step \
             of the logs takes {typical:.0} ms at its median with {running:.1} requests \
             running. The steps' times do not go with their batches: {} of the {own} steps \
             last more than three times that median. The run is too short or too lightly \
             loaded for its steps to show their batches' time. It takes a longer run under \
             load, or the step given with `--prefill-step-ms`",
            times.iter().filter(|ms| **ms > 3.0 * typical).count()
        ));
    }
    // A table holds a step flat past its last point: points that end far below what a
    // step may carry would time a full step as a small one.
    let reach = points.last().map_or(0, |last| last.0);
    if reach * 2 < budget {
        return Err(format!(
            "the step logs give a step's time up to batches of {reach} tokens (the largest \
             batch of the window has {largest}; a point takes {BIN_STEPS} steps of a bin), \
             less than half of the {budget} tokens a step may carry: a table of them would \
             time a full step as one of {reach} tokens. It takes a recording under more \
             load, or the step given with `--prefill-step-ms`"
        ));
    }
    // A batch of one token: on the line through the first two points, and no more than
    // the first.
    if let [(first, ms), (next, later), ..] = points[..] {
        if first > 1 {
            let slope = (later - ms) / (next - first) as f64;
            points.insert(0, (1, round((ms - slope * (first - 1) as f64).min(ms))));
        }
    }
    // The share of the variance of the own steps' times that the table then explains.
    let table = |tokens: f64| {
        let after = points.partition_point(|point| (point.0 as f64) < tokens);
        match (
            after.checked_sub(1).map(|before| points[before]),
            points.get(after),
        ) {
            (Some((from, low)), Some(&(to, high))) => {
                low + (high - low) * (tokens - from as f64) / (to - from) as f64
            }
            (Some((_, ms)), None) | (None, Some(&(_, ms))) => ms,
            (None, None) => 0.0,
        }
    };
    let all = || bins.iter().flatten();
    let average = mean(&mut all().map(|step| step.1));
    let total: f64 = all().map(|step| (step.1 - average).powi(2)).sum();
    let left: f64 = all()
        .map(|step| (step.1 - table(step.0) - per_request_ms * step.2).powi(2))
        .sum();
    let explained = if total > 0.0 { 1.0 - left / total } else { 0.0 };
    // Points that explain little of the steps' own times are no step of this run: its
    // steps last for something else than their batches, as the hand-off of a prefill
    // that holds its engine, which shows where a run is short or its units mostly idle.
    if explained < LOG_EXPLAINED {
        let longer = |step: &&(f64, f64, f64, bool)| {
            step.1 > 2.0 * (table(step.0) + per_request_ms * step.2)
        };
        return Err(format!(
            "the step logs give no step by the size of its batch: the points {points:?} \
             explain {:.0}% of the variance of the {own} steps' times, where a step that \
             takes its batch's time gives at least {:.0}%. The run is too short or too \
             lightly loaded for its steps to show their batches' time: {} steps of the \
             window last more than twice what the points give them. It takes a longer run \
             under load, or the step given with `--prefill-step-ms`",
            explained * 100.0,
            LOG_EXPLAINED * 100.0,
            all().filter(longer).count()
        ));
    }
    Ok(Logged {
        points,
        per_request_ms: round(per_request_ms),
        steps,
        own,
        largest,
        ahead: ahead as f64 / (steps as f64).max(1.0),
        explained,
    })
}

/// What the client's rows of the window say.
pub struct Client {
    /// The mean time to first token in seconds, and the requests it is the mean of.
    pub ttft_s: f64,
    pub answered: usize,
    /// The time of a token after the first in ms, and the answers and the tokens after
    /// their first that it rests on.
    pub token_ms: f64,
    pub answers: usize,
    pub tokens: f64,
    /// The mean time in seconds that the router took to send a request on, where the
    /// run's records say it.
    pub router_s: Option<f64>,
}

/// What the client's rows of the window say.
///
/// The time of a token is the time all answers took after their first tokens over the
/// tokens they had after the first: so many tokens then take in the table what they took
/// in the run. The mean of the requests' own rates is not that: a short answer's few
/// tokens carry what an answer costs once, and count as much in it as a long answer's.
pub fn client(sent: &[Sent], window: (f64, f64)) -> Client {
    let inside = |row: &&Sent| (window.0..=window.1).contains(&row.start_ms);
    let rows: Vec<&Sent> = sent.iter().filter(inside).collect();
    let ttft: Vec<f64> = rows.iter().filter_map(|row| row.ttft_ms).collect();
    let routed: Vec<f64> = rows.iter().filter_map(|row| row.router_ms).collect();
    let after_first = |row: &&Sent| {
        let ms = row.e2e_ms? - row.ttft_ms?;
        (row.output_tokens > 1).then(|| (ms, (row.output_tokens - 1) as f64))
    };
    let answers: Vec<(f64, f64)> = rows.iter().filter_map(after_first).collect();
    let (decode_ms, tokens) = answers.iter().fold((0.0, 0.0), |(ms, tokens), answer| {
        (ms + answer.0, tokens + answer.1)
    });
    let mean = |values: &[f64]| values.iter().sum::<f64>() / (values.len() as f64).max(1.0);
    Client {
        ttft_s: mean(&ttft) / 1000.0,
        answered: ttft.len(),
        token_ms: decode_ms / f64::max(tokens, 1.0),
        answers: answers.len(),
        tokens,
        router_s: (!routed.is_empty()).then(|| mean(&routed) / 1000.0),
    }
}

/// The serving configuration of a pool, which the run block does not state in full.
#[derive(Debug, Clone)]
pub struct Serving {
    pub parallelism: String,
    pub max_num_seqs: usize,
    pub max_num_batched_tokens: usize,
    pub long_prefill_token_threshold: usize,
}

/// Where the tables' prefill step comes from.
pub enum StepFrom<'a> {
    /// The fit from the engines' series.
    Series,
    /// Points given on the command line.
    Given(&'a [(usize, f64)]),
    /// The engines' step logs.
    Log(&'a Logged),
}

/// The tables of the prefill and of the decode units of a P/D run, with the lines that
/// say what each number was taken from and what was assumed. Of a run of regular workers
/// `prefill` is the table of its units, which serve a request whole, and `decode` is not
/// one of the run.
pub struct Fitted {
    pub prefill: Calibration,
    pub decode: Calibration,
    pub notes: Vec<String>,
}

#[allow(clippy::too_many_arguments)]
pub fn tables(
    config: &RunConfig,
    step: Step,
    prefill: &[Measured],
    decode: &[Measured],
    sent: &[Sent],
    serving: [&Serving; 2],
    legs: Legs,
    from: StepFrom,
) -> Result<Fitted, String> {
    // The engine a worker that serves with a table stands for: a virtual worker is
    // started as a vLLM or an ATOM engine's, which a run of virtual workers (`mocker`)
    // says by how its legs were sent. A worker that serves a request whole stands for
    // no engine of a pair: its table names none, and is for any.
    let backend = match (legs, config.get("backend")?) {
        (Legs::Whole, _) => "",
        (Legs::AtOnce, "mocker") => "vllm",
        (Legs::Relayed, "mocker") => "atom",
        (_, named) => named,
    };
    let fingerprint = |serving: &Serving| -> Result<Fingerprint, String> {
        Ok(Fingerprint {
            model: config.get("model")?.to_string(),
            backend: backend.to_string(),
            parallelism: serving.parallelism.clone(),
            max_num_seqs: serving.max_num_seqs,
            max_num_batched_tokens: serving.max_num_batched_tokens,
            long_prefill_token_threshold: serving.long_prefill_token_threshold,
            block_tokens: config.number("block_tokens")? as usize,
        })
    };
    let Client {
        ttft_s,
        answered,
        token_ms,
        answers,
        tokens,
        router_s,
    } = client(sent, config.window);
    // The time the router took to send a request on is no engine's, and no part of a
    // table: where the run's records have it, the replay takes it request by request.
    let (routed_s, in_router) = match router_s {
        Some(router_s) => (router_s, format!("{router_s:.3} in the router + ")),
        None => (0.0, String::new()),
    };
    let engines_s = ttft_s - routed_s;
    if answered == 0 {
        return Err(
            "bench/requests.jsonl has no answered request with `ttft_ms` in the window".into(),
        );
    }
    // A decode step of no tokens is no step: the answers of a table of it take no time.
    if answers == 0 {
        return Err(
            "bench/requests.jsonl has no answered request in the window with `ttft_ms`, \
             `e2e_ms` and more than one of `output_tokens`: `decode_step_ms` cannot be fitted"
                .into(),
        );
    }
    let p_queue = mean(prefill, |unit| unit.queue.mean);
    let p_compute = mean(prefill, |unit| unit.compute.mean);
    let d_queue = mean(decode, |unit| unit.queue.mean);
    // Decode units that time no first step of their requests, as the virtual workers',
    // tell none: it is then inside what is left of the time to first token.
    let all = |of: fn(&Measured) -> f64| decode.iter().map(of).sum::<f64>();
    let (first_steps, decoded) = (all(|unit| unit.compute.requests), all(|unit| unit.requests));
    let first_known = first_steps * 2.0 >= decoded && legs != Legs::Whole;
    let d_first = match first_known {
        true => mean(decode, |unit| unit.compute.mean),
        false => 0.0,
    };
    // The legs of a pair sent at once reach their engines together, and the decode engine
    // counts its wait for the prefill's blocks as its queue. A decode leg sent when the
    // prefill engine has answered waits in its engine for the hand-off alone, and each
    // server reads its leg.
    let before_decode = p_queue + p_compute;
    let (handoff, read) = match legs {
        Legs::AtOnce => (d_queue - before_decode, engines_s - d_queue - d_first),
        Legs::Relayed => (
            d_queue,
            (engines_s - before_decode - d_queue - d_first) / 2.0,
        ),
        Legs::Whole => (0.0, engines_s - before_decode),
    };
    let (handoff_from, read_from, reads) = match legs {
        Legs::AtOnce => (
            format!(
                "the decode units' mean queue {d_queue:.3} s, which for an engine that gets \
                 its leg with the prefill engine's includes the wait for the prefill's blocks, \
                 less the prefill units' mean queue {p_queue:.3} s and prefill {p_compute:.3} s"
            ),
            format!(
                "less the decode units' mean queue {d_queue:.3} s and first-token time \
                 {d_first:.3} s. Assumed: both legs reach their engines at the same time"
            ),
            "",
        ),
        Legs::Relayed => (
            format!(
                "the decode units' mean queue {d_queue:.3} s, which for an engine that gets \
                 its leg when the prefill engine has answered is the wait for the blocks"
            ),
            format!(
                "less the prefill units' mean queue {p_queue:.3} s and prefill {p_compute:.3} \
                 s and the decode units' mean queue {d_queue:.3} s and first-token time \
                 {d_first:.3} s, halved: each of the two servers reads its leg"
            ),
            "2 x ",
        ),
        Legs::Whole => (
            "a unit that serves a request whole hands its blocks to no other".to_string(),
            format!(
                "less the units' mean queue {p_queue:.3} s and prefill {p_compute:.3} s. It \
                 holds the request's first decode step too, which the series of a unit that \
                 serves a request whole do not set apart: in the replay the request so \
                 holds no slot of its unit for that step"
            ),
            "",
        ),
    };
    // Which tables a number is in: a run of regular workers has one.
    let (both, decodes) = match legs {
        Legs::Whole => ("", ""),
        _ => (" (both tables)", " (decode table)"),
    };
    let budget = serving[0].max_num_batched_tokens;
    let ms = |seconds: f64| (seconds.max(0.0) * 1e6).round() / 1e3;
    let fitted_at_budget = step.step_s + step.token_s * budget as f64;
    let fitted_points = vec![
        (1, ms(step.step_s + step.token_s)),
        (budget.max(2), ms(fitted_at_budget)),
    ];
    let (step_points, per_request_ms) = match &from {
        StepFrom::Series => (fitted_points, 0.0),
        StepFrom::Given(points) => (points.to_vec(), 0.0),
        StepFrom::Log(logged) => (logged.points.clone(), logged.per_request_ms),
    };
    let table = |fingerprint: Fingerprint| Calibration {
        fingerprint,
        prefill_step_ms: step_points.clone(),
        per_request_ms,
        schedules_ahead: step.steps > 1.0,
        read_prompt_ms: ms(read),
        restore_ms_per_token: 0.0,
        handoff_ms: 0.0,
        handoff_ms_per_token: 0.0,
        decode_first_step_ms: 0.0,
        decode_step_ms: 0.0,
    };
    // A unit that serves a request whole decodes it too.
    let prefill_table = Calibration {
        decode_step_ms: match legs {
            Legs::Whole => (token_ms.max(0.0) * 1e3).round() / 1e3,
            _ => 0.0,
        },
        ..table(fingerprint(serving[0])?)
    };
    let decode_table = Calibration {
        handoff_ms: ms(handoff),
        decode_first_step_ms: ms(d_first),
        decode_step_ms: (token_ms.max(0.0) * 1e3).round() / 1e3,
        ..table(fingerprint(serving[1])?)
    };
    let missed = mean(prefill, |unit| unit.missed_tokens);
    // How busy the units were: the seconds their requests prefilled, a second and unit.
    let seconds = ((config.window.1 - config.window.0) / 1000.0).max(1.0);
    let prefilled = |unit: &Measured| unit.compute.mean * unit.compute.requests;
    let prefilling =
        prefill.iter().map(prefilled).sum::<f64>() / seconds / (prefill.len() as f64).max(1.0);
    let at_budget = prefill_table.step(budget, 0).as_secs_f64();
    let split = prefill.first().map_or(&[][..], |unit| &unit.split[..]);
    let whence = match &from {
        StepFrom::Given(points) => format!(
            "- `prefill_step_ms` {points:?}{both}: given with `--prefill-step-ms`, as \
             from an engine's step log, not fitted. For comparison, the fit from the series: "
        ),
        StepFrom::Log(logged) => format!(
            "- `prefill_step_ms` {:?} and `per_request_ms` {}{both}: read from the \
             step logs of the prefill units, which are the preferred source. Of {} steps in \
             the window {} were their units' own; the others ended with a larger batch of a \
             unit they step with and lasted as long as that. The largest batch has {} \
             tokens of the {budget} a step may carry. A point is the median time of \
             the own steps of a bin of batch sizes, less `per_request_ms` for each request \
             the unit ran; `per_request_ms` is the line through the requests a unit ran and \
             its step's time within the bins, over the steps with no batch as large beside \
             them. Together they explain {:.0}% of the variance of the own steps' times. \
             {:.0}% of the steps were scheduled while the step before them ran. For \
             comparison, the fit from the series: ",
            logged.points,
            logged.per_request_ms,
            logged.steps,
            logged.own,
            logged.largest,
            logged.explained * 100.0,
            logged.ahead * 100.0,
        ),
        StepFrom::Series => match legs {
            Legs::Whole => "- `prefill_step_ms`: ".to_string(),
            _ => "- `prefill_step_ms` (both tables; a decode unit never uses it): ".to_string(),
        },
    };
    let mut notes = vec![
        format!(
            "{whence}a step takes \
             {:.1} ms + {:.2} us a token of its batch, {:.0} ms for the {budget} tokens a step \
             may carry. Fitted from the prefill units' `prefill time` and missed tokens \
             (looked up - found in the device tier - found below it) in {} bins: a line \
             through (tokens missed a second, 1 / mean prefill time of a request), which \
             explains {:.0}% of the variance. The median bin: {:.0} tokens missed a second in \
             a unit, a prefill of {:.3} s. Assumed: a request's prefill is {} of the unit's \
             steps, and a step carries the tokens missed since the step before. The series \
             do not hold a step's time by the size of its batch: that takes the engine's step \
             log.",
            step.step_s * 1e3,
            step.token_s * 1e6,
            fitted_at_budget * 1e3,
            step.bins,
            step.explained * 100.0,
            step.rate,
            step.prefill_s,
            match step.steps > 1.0 {
                true =>
                    "two (`schedules_ahead`: the engine schedules a step while the one \
                         before runs, and the unit is taken to be busy)",
                false => "one",
            },
        ),
        format!(
            "- What follows from the tables' step and is not fitted: a unit that fills every \
             step computes \
             {:.0} tokens a second, and the median bin asks {:.0}% of that.",
            budget as f64 / at_budget,
            step.rate * at_budget / budget as f64 * 100.0,
        ),
        format!(
            "- What the fit from the series stands on: units that are busy, with requests that \
             fit a step. In this run the prefill times of a unit's requests add up to \
             {prefilling:.2} s a second, and a request misses {:.0}% of the {budget} tokens of a \
             step.{}{}",
            missed / budget as f64 * 100.0,
            match prefilling < 1.0 {
                true => {
                    " The units mostly wait for requests: a request's prefill is then the \
                     steps of its own tokens, whatever the unit's load, and the line through \
                     the bins is not the engine's step."
                }
                false => "",
            },
            match missed * 2.0 > budget as f64 {
                true => {
                    " The requests do not fit a step: a request's prefill is then more of \
                     the unit's steps than the fit takes it for, and the fitted step is not \
                     the engine's."
                }
                false => "",
            },
        ),
        match &from {
            StepFrom::Log(_) => "- `per_request_ms`: from the step logs, as said above.",
            _ => {
                "- `per_request_ms` 0: what a step takes more for each running request cannot \
                 be told from a step's time without the step log."
            }
        }
        .to_string(),
        format!(
            "- `read_prompt_ms` {:.1}{both}: the time before an engine sees the \
             prompt, with the answer's way back: the client's mean time to first token \
             {ttft_s:.3} s over {answered} requests, {}{read_from}. Assumed alike for every \
             prompt length: the series hold its mean only.",
            ms(read),
            match router_s {
                Some(router_s) => format!(
                    "less the {router_s:.3} s that the router took to send a request on, by \
                     the times of its decision rows, which is no part of a table (the replay \
                     takes it from the rows, request by request), "
                ),
                None => String::new(),
            }
        ),
        format!(
            "- `handoff_ms` {:.1}{decodes}: {handoff_from}.",
            ms(handoff)
        ),
        "- `handoff_ms_per_token` 0: the pools' means do not tell what a received token costs."
            .to_string(),
        match backend.is_empty() {
            true => "- The fingerprint names no backend: a worker that serves a request whole \
                     stands for no engine of a pair, and the table is for any."
                .to_string(),
            false => format!(
                "- The fingerprints' backend is `{backend}`: the engine a virtual worker \
                 that serves with a table is started as."
            ),
        },
        match (first_known, legs) {
            (true, _) => format!(
                "- `decode_first_step_ms` {:.1} (decode table): the decode units' mean time \
                 from their first scheduling to the first token.",
                ms(d_first)
            ),
            (false, Legs::Whole) => "- `decode_first_step_ms` 0: not set apart from \
                                     `read_prompt_ms`, as said there."
                .to_string(),
            (false, _) => format!(
                "- `decode_first_step_ms` 0 (decode table): the decode units timed a first \
                 step for {first_steps:.0} of their {decoded:.0} requests, so the series do \
                 not hold it: it is inside `read_prompt_ms`."
            ),
        },
        format!(
            "- `decode_step_ms` {token_ms:.3}{decodes}: the time the client's answers took \
             after their first tokens over the tokens they had after the first, sum of (e2e \
             - ttft) / sum of (output tokens - 1), over {answers} answers of {tokens:.0} such \
             tokens, under the run's own load; the model has no step that slows with the \
             requests decoding.",
        ),
        "- `restore_ms_per_token` 0, not fitted: the series do not set apart the time a \
         request's blocks take to come back from below the device tier; it is inside the \
         queue or the prefill time the engines measured."
            .to_string(),
        format!(
            "- The means the tables are built on: time to first token {ttft_s:.3} s = \
             {in_router}{reads}{:.3} before the engines see the prompt + {p_queue:.3} prefill queue + \
             {p_compute:.3} prefill + {:.3} hand-off + {d_first:.3} first decode token; a \
             request misses {missed:.0} tokens of {:.0}.",
            read,
            handoff,
            mean(prefill, |unit| unit.prompt_tokens),
        ),
    ];
    if step.bins == 0 {
        notes[0] = format!("{whence}the series of this run give no fit of a step.");
    }
    if !split.is_empty() {
        notes.push(format!(
            "- Assumed: the ranks of a prefill server look up and find even parts of the \
             tokens its counters ({}) count for all of them together.",
            split.join(", ")
        ));
    }
    for (name, value) in [
        ("the hand-off", handoff),
        ("the time before the engines", read),
    ] {
        if value < 0.0 {
            return Err(format!(
                "{name} comes out negative ({value:.3} s): the run's series do not add up as \
                 those of a run with such legs do"
            ));
        }
    }
    Ok(Fitted {
        prefill: prefill_table,
        decode: decode_table,
        notes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_quantile_is_interpolated_within_its_bucket() {
        let times = Times {
            requests: 100.0,
            mean: 0.0,
            buckets: vec![
                (0.3, 50.0),
                (0.5, 80.0),
                (1.0, 100.0),
                (f64::INFINITY, 100.0),
            ],
        };
        assert!((times.quantile(0.25) - 0.15).abs() < 1e-9);
        assert!((times.quantile(0.65) - 0.4).abs() < 1e-9);
        assert!((times.quantile(0.9) - 0.75).abs() < 1e-9);
        let like = Times::of(&[0.1, 0.2, 0.4, 2.0], &times);
        let up_to: Vec<f64> = like.buckets.iter().map(|bucket| bucket.1).collect();
        assert_eq!((up_to, like.mean), (vec![2.0, 3.0, 3.0, 4.0], 0.675));
    }

    /// From the step logs of two units that step together the step's time comes out by
    /// the size of its batch, with what a running request adds, though half the steps
    /// lasted as long as the other unit's larger batch. Taken for units that step alone,
    /// the same logs give short steps that are too long, and are refused.
    #[test]
    fn a_logged_step_is_read_by_batch_size_without_the_steps_another_unit_held() {
        // A step of 50 ms + 16 us a token and 1 ms a running request.
        let own = |tokens: usize, running: usize| 50.0 + 0.016 * tokens as f64 + running as f64;
        let sizes = [300, 900, 1700, 2600, 3900, 5200, 6800, 8192];
        let mut logs = [Vec::new(), Vec::new()];
        let mut begins = 1000.0;
        for step in 0..4000_usize {
            // The units' batches go through the sizes at different paces.
            let batches = [sizes[step % 8], sizes[(step / 8 + 3 * step) % 8]];
            let running = [1 + step % 4, 1 + (step / 3) % 5];
            let lasts = f64::max(own(batches[0], running[0]), own(batches[1], running[1]));
            for unit in 0..2 {
                logs[unit].push(LoggedStep {
                    start_ms: begins,
                    end_ms: begins + lasts,
                    tokens: batches[unit],
                    running: running[unit],
                    ahead: step % 2 == 0,
                });
            }
            begins += lasts + 7.0;
        }
        let window = (0.0, f64::MAX);
        let together = step_from_log(&logs, window, &[Some(0), Some(0)], 8192).unwrap();
        assert_eq!((together.steps, together.ahead), (8000, 0.5));
        assert!(together.own < 6000 && together.own > 3000, "{together:?}");
        assert!((together.per_request_ms - 1.0).abs() < 0.1, "{together:?}");
        let ms = |logged: &Logged, tokens: usize| {
            let table = Calibration {
                prefill_step_ms: logged.points.clone(),
                per_request_ms: logged.per_request_ms,
                ..crate::service_model::tests::table()
            };
            table.step(tokens, 2).as_secs_f64() * 1e3
        };
        for tokens in [1, 300, 2000, 5200, 8192] {
            let (read, truth) = (ms(&together, tokens), own(tokens, 2));
            assert!(
                (read - truth).abs() < truth / 20.0,
                "{tokens}: {read} for {truth}"
            );
        }
        assert!(together.explained > 0.95, "{together:?}");
        // Taken for units that step alone, the short steps last as long as the other
        // unit's batch, not their own: points of them explain too little, and are refused.
        let alone = step_from_log(&logs, window, &[None, None], 8192).unwrap_err();
        assert!(
            alone.contains("of the variance of the 8000 steps"),
            "{alone}"
        );
        // A log of a few steps of a kind gives no step.
        let few: Vec<LoggedStep> = logs[0][..30].to_vec();
        assert!(step_from_log(&[few], window, &[None], 8192).is_err());
        // Nor does a log whose batches stay far below what a step may carry: its table
        // would time a full step as a small one.
        let light = step_from_log(&logs, window, &[None, None], 4 * 8192).unwrap_err();
        assert!(light.contains("less than half of the 32768"), "{light}");
    }

    /// A log whose steps' times do not go with their batches is refused, with what the
    /// fit came out as: one where many steps last seconds whatever their batch, as those
    /// of a short run of units that mostly wait, and one whose steps take a time for
    /// each running request alone.
    #[test]
    fn steps_that_do_not_last_for_their_batches_give_no_table() {
        let own = |tokens: usize| 50.0 + 0.02 * tokens as f64;
        let sizes = [900, 2600, 5000, 16384, 24576, 32768];
        let log = |ms: &dyn Fn(usize, usize, usize) -> f64| -> Vec<LoggedStep> {
            let mut begins = 1000.0;
            let step = |step: usize| {
                let (tokens, running) = (sizes[step % 6], 1 + (step / 6) % 2);
                let lasts = ms(step, tokens, running);
                let logged = LoggedStep {
                    start_ms: begins,
                    end_ms: begins + lasts,
                    tokens,
                    running,
                    ahead: false,
                };
                begins += lasts + 500.0;
                logged
            };
            (0..480).map(step).collect()
        };
        let window = (0.0, f64::MAX);
        let read = |steps: Vec<LoggedStep>| step_from_log(&[steps], window, &[None], 32768);
        // Steps that last for their batches are read.
        let whole = read(log(&|_, tokens, _| own(tokens))).unwrap();
        assert!(
            whole.per_request_ms < 0.001 && whole.explained > 0.99,
            "{whole:?}"
        );
        // One step in five of those with two requests running lasts four seconds.
        let held = read(log(
            &|step, tokens, running| match running == 2 && step % 5 == 0 {
                true => 4000.0,
                false => own(tokens),
            },
        ));
        let refused = held.unwrap_err();
        assert!(
            refused.contains("no step by the size of its batch"),
            "{refused}"
        );
        assert!(
            refused.contains("too short or too lightly loaded"),
            "{refused}"
        );
        // Steps that take a second for each running request, whatever their batch.
        let refused = read(log(&|_, _, running| 1000.0 * running as f64)).unwrap_err();
        assert!(
            refused.contains("no step by the size of its batch"),
            "{refused}"
        );
    }

    /// The series give a step only where a request's prefill takes longer with more
    /// tokens missed a second: a line that rises, or one through bins that lie anywhere,
    /// is refused, and no table is made of the requests' mean prefill time.
    #[test]
    fn a_line_that_no_step_gives_is_refused() {
        let falls: Vec<(f64, f64)> = (0..10)
            .map(|bin| (bin as f64, 10.0 - bin as f64 * 0.5))
            .collect();
        let (at_zero, slope, _) = falling_line(&falls, 60.0).unwrap();
        assert!((at_zero - 10.0).abs() < 1e-9 && (slope + 0.5).abs() < 1e-9);
        let rises: Vec<(f64, f64)> = (0..10).map(|bin| (bin as f64, 1.0 + bin as f64)).collect();
        let refused = falling_line(&rises, 60.0).unwrap_err();
        assert!(
            refused.contains("cannot be fitted from the series"),
            "{refused}"
        );
        // Bins that go up and down by turns: the line through them falls a little and
        // explains nothing.
        let anywhere: Vec<(f64, f64)> = (0..100)
            .map(|bin| (bin as f64, 5.0 + (bin % 2) as f64 - bin as f64 * 1e-4))
            .collect();
        assert!(falling_line(&anywhere, 60.0).is_err());
    }

    /// The decode step of a run whose answers have very different lengths is the time
    /// of all their tokens after the first over those tokens: a long answer's tokens
    /// count each as much as a short one's, and the answers take in all what they took.
    #[test]
    fn the_decode_step_is_the_time_of_all_tokens_over_their_number() {
        let answer = |start_ms: f64, tokens: usize, after_first_ms: f64| Sent {
            request_id: String::new(),
            session: None,
            parent_session: None,
            start_ms,
            ttft_ms: Some(100.0),
            e2e_ms: Some(100.0 + after_first_ms),
            prompt_tokens: 0,
            output_tokens: tokens,
            router_ms: None,
        };
        // An answer of two tokens whose second takes 30 ms, one of 1,001 tokens at 5 ms a
        // token, one of a single token, and one after the window.
        let sent = [
            answer(0.0, 2, 30.0),
            answer(1.0, 1001, 5000.0),
            answer(2.0, 1, 0.0),
            answer(9.0, 11, 900.0),
        ];
        let client = client(&sent, (0.0, 5.0));
        let means = (client.ttft_s, client.answered, client.router_s);
        assert_eq!(means, (0.1, 3, None));
        // Not the mean of the two rates, 17.5 ms.
        let token_ms = client.token_ms;
        assert!((token_ms - 5030.0 / 1001.0).abs() < 1e-9, "{token_ms}");
        assert_eq!((client.answers, client.tokens), (2, 1001.0));
    }

    #[test]
    fn a_line_is_fitted_by_least_squares() {
        let (at_zero, slope, explained) = line(&[(0.0, 1.0), (1.0, 3.0), (2.0, 5.0)]);
        assert!((at_zero - 1.0).abs() < 1e-9 && (slope - 2.0).abs() < 1e-9);
        assert!((explained - 1.0).abs() < 1e-9);
    }
}
