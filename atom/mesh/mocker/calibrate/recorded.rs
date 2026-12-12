// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! A recorded run, read from its run directory: the `run` block of `config.md`, the
//! scrapes of the engines in `metrics/`, the client's requests in `bench/requests.jsonl`,
//! their block chains in `bench/chains.jsonl`, the engines' step logs in `engine/` and
//! the router's decision records in `router/`, each plain or gzipped.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap, VecDeque},
    fs::File,
    io::{BufRead, BufReader, Read},
    path::{Path, PathBuf},
    sync::Arc,
};

use flate2::read::MultiGzDecoder;
use serde::Deserialize;
use serde_json::Value;

/// The `key: value` lines of the `run` block of a run's `config.md`.
#[derive(Debug, Clone)]
pub struct RunConfig {
    keys: BTreeMap<String, String>,
    /// The measured window, in unix ms: the bench's start plus its warm-up, to its end.
    pub window: (f64, f64),
}

impl RunConfig {
    pub fn read(run: &Path) -> Result<Self, String> {
        let path = run.join("config.md");
        let text = std::fs::read_to_string(&path).map_err(|error| at(&path, error))?;
        let block = text
            .split("```run")
            .nth(1)
            .and_then(|rest| rest.split("```").next());
        let block = block.ok_or_else(|| at(&path, "no ```run block"))?;
        let pair = |line: &str| {
            let (key, value) = line.split_once(':')?;
            Some((key.trim().to_string(), value.trim().to_string()))
        };
        let keys: BTreeMap<String, String> = block.lines().filter_map(pair).collect();
        let mut config = Self {
            keys,
            window: (0.0, 0.0),
        };
        let start = unix_ms(config.get("bench_start_utc")?)?;
        let end = unix_ms(config.get("bench_end_utc")?)?;
        let warmup = config.number("warmup_s")?;
        config.window = (start + warmup * 1000.0, end);
        Ok(config)
    }

    /// The value of `key`, or which key the run block lacks: the tool does not guess it.
    pub fn get(&self, key: &str) -> Result<&str, String> {
        let value = self.keys.get(key).filter(|value| !value.is_empty());
        let missing = || format!("config.md: the run block has no `{key}`");
        value.map(String::as_str).ok_or_else(missing)
    }

    pub fn number(&self, key: &str) -> Result<f64, String> {
        let value = self.get(key)?;
        let number = value
            .split_whitespace()
            .next()
            .and_then(|first| first.parse().ok());
        number.ok_or_else(|| format!("config.md: `{key}` is '{value}', not a number"))
    }
}

/// The role of a scrape target, which its name begins with.
fn role(target: &str) -> Option<&'static str> {
    let roles = ["prefill", "decode", "regular"];
    roles.into_iter().find(|role| target.starts_with(role))
}

fn at(path: &Path, error: impl std::fmt::Display) -> String {
    format!("{}: {error}", path.display())
}

/// Unix milliseconds of `2026-12-03T03:34:24.558Z`, or of unix seconds.
fn unix_ms(text: &str) -> Result<f64, String> {
    if let Ok(seconds) = text.parse::<f64>() {
        return Ok(seconds * 1000.0);
    }
    let bad = || {
        format!(
            "config.md: '{text}' is no time the tool reads: unix seconds, or a UTC time as \
             2026-12-03T03:34:24.558Z"
        )
    };
    // UTC, said as `Z` or as an offset of none: a time of another offset is refused.
    let utc = text
        .strip_suffix('Z')
        .or_else(|| text.strip_suffix("+00:00"));
    let (date, time) = utc.and_then(|utc| utc.split_once('T')).ok_or_else(bad)?;
    // Every part is a number, or the time is not read: a part left out would move it.
    let date: Option<Vec<i64>> = date.split('-').map(|part| part.parse().ok()).collect();
    let time: Option<Vec<f64>> = time.split(':').map(|part| part.parse().ok()).collect();
    let (Some(date), Some(time)) = (date, time) else {
        return Err(bad());
    };
    let (&[year, month, day], &[hour, minute, second]) = (&date[..], &time[..]) else {
        return Err(bad());
    };
    // Days from the civil date, after Howard Hinnant.
    let year = if month <= 2 { year - 1 } else { year };
    let era = year.div_euclid(400);
    let of_era = year.rem_euclid(400);
    let of_year = (153 * ((month + 9) % 12) + 2) / 5 + day - 1;
    let days = era * 146_097 + of_era * 365 + of_era / 4 - of_era / 100 + of_year - 719_468;
    Ok((days as f64 * 86_400.0 + hour * 3600.0 + minute * 60.0 + second) * 1000.0)
}

/// A part of a name, for an order in which the numbers in it count as numbers.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum Part {
    Number(u64),
    Text(String),
}

/// The parts of `name`: `prefill-10` comes after `prefill-2`, and port 22581 after 9000.
fn natural(name: &str) -> Vec<Part> {
    let mut parts = Vec::new();
    let mut rest = name;
    while !rest.is_empty() {
        let digit = rest.starts_with(|next: char| next.is_ascii_digit());
        let end = rest.find(|next: char| next.is_ascii_digit() != digit);
        let (part, after) = rest.split_at(end.unwrap_or(rest.len()));
        parts.push(match part.parse() {
            Ok(number) if digit => Part::Number(number),
            _ => Part::Text(part.to_string()),
        });
        rest = after;
    }
    parts
}

/// A file as lines, gunzipped if its name ends in `.gz`.
fn lines(path: &Path) -> Result<impl Iterator<Item = std::io::Result<String>>, String> {
    let file = File::open(path).map_err(|error| at(path, error))?;
    let reader: Box<dyn Read> = match path.extension().is_some_and(|gz| gz == "gz") {
        true => Box::new(MultiGzDecoder::new(file)),
        false => Box::new(file),
    };
    Ok(BufReader::with_capacity(1 << 20, reader).lines())
}

/// `dir/name` or `dir/name.gz`, whichever is there.
fn either(dir: &Path, name: &str) -> Option<PathBuf> {
    let plain = dir.join(name);
    let gz = dir.join(format!("{name}.gz"));
    [plain, gz].into_iter().find(|path| path.is_file())
}

/// A series of one unit: a metric's name, with its `le` for a histogram bucket.
type Series = (String, Option<String>);

/// The samples of one unit of a scrape target: an engine, or one DP rank of it.
#[derive(Debug, Default)]
pub struct Unit {
    /// The scrape target, and the unit's `engine`, `dp_rank` or `rank` label in it.
    pub target: String,
    pub label: String,
    /// Each wanted series as `(unix ms, value)` per scrape; series that differ in other
    /// labels are summed.
    samples: HashMap<Series, Vec<(f64, f64)>>,
    /// The target's first scrape, in unix ms.
    first_ms: f64,
    /// The counters the unit's server keeps for all its ranks together, of which the unit
    /// was given an even part.
    pub split: Vec<String>,
}

impl Unit {
    pub fn name(&self) -> String {
        match self.label.is_empty() {
            true => self.target.clone(),
            false => format!("{}/{}", self.target, self.label),
        }
    }

    /// The value of a series at the last scrape up to `time`; None before its first.
    fn value(&self, series: &Series, time: f64) -> Option<f64> {
        let samples = self.samples.get(series)?;
        let after = samples.partition_point(|(at, _)| *at <= time);
        after.checked_sub(1).map(|last| samples[last].1)
    }

    pub fn has(&self, name: &str) -> bool {
        self.samples.keys().any(|(series, _)| series == name)
    }

    /// How much the counter `name` grew from `from` to `to`.
    pub fn increase(&self, name: &str, from: f64, to: f64) -> f64 {
        self.grown(&(name.to_string(), None), from, to)
    }

    /// How much a series grew from `from` to `to`. A series that the scrapes first have
    /// after `from` counts from zero, as one its server first exports then. One that the
    /// target's first scrape already has counts from that scrape: what its server counted
    /// before, as the probes of its start, is not of the time the scrapes cover.
    fn grown(&self, series: &Series, from: f64, to: f64) -> f64 {
        let first = self.samples.get(series).and_then(|samples| samples.first());
        let before = first.filter(|(at, _)| *at <= self.first_ms && from < *at);
        let counted = |time: f64| self.value(series, time).unwrap_or(0.0);
        match before {
            Some((_, before)) => (counted(to) - before).max(0.0),
            None => counted(to) - counted(from),
        }
    }

    /// The growth of the histogram `name` from `from` to `to`: its buckets as
    /// `(upper bound, requests up to it)`, in rising order.
    pub fn buckets(&self, name: &str, from: f64, to: f64) -> Vec<(f64, f64)> {
        let bucket = format!("{name}_bucket");
        let of_name = |(series, le): &&Series| *series == bucket && le.is_some();
        let mut buckets: Vec<(f64, f64)> = Vec::new();
        for series in self.samples.keys().filter(of_name) {
            let le = series.1.as_deref().unwrap_or("+Inf");
            let bound = le.parse().unwrap_or(f64::INFINITY);
            buckets.push((bound, self.grown(series, from, to)));
        }
        buckets.sort_by(|one, other| one.0.total_cmp(&other.0));
        buckets
    }

    /// The gauge `name` at every scrape from `from` to `to`.
    pub fn gauge(&self, name: &str, from: f64, to: f64) -> Vec<(f64, f64)> {
        let samples = self.samples.get(&(name.to_string(), None));
        let inside = |(at, _): &&(f64, f64)| (from..=to).contains(at);
        samples
            .into_iter()
            .flatten()
            .filter(inside)
            .copied()
            .collect()
    }
}

/// The name of a wanted series, without the value of a label it is wanted for.
fn base<'a>(want: &&'a str) -> &'a str {
    want.split('{').next().unwrap_or(want)
}

/// The units of the scrape targets of `run/metrics`, by role, with the series whose names
/// start with one of `wanted`; a wanted name that ends in `{label="value"}` is a series'
/// whole name, read for that value of the label alone and kept under the wanted name. A
/// file is the scrapes of one endpoint, each after a line `# scrape_ts_ms <unix ms>`. Of
/// a series an engine keeps for each of its workers (`tp_rank`, `pp_rank`) the first
/// worker's is read. A counter a server keeps for all its ranks together is given to the
/// ranks in even parts.
pub fn units(run: &Path, wanted: &[&str]) -> Result<BTreeMap<String, Vec<Unit>>, String> {
    let metrics = run.join("metrics");
    let entries = std::fs::read_dir(&metrics).map_err(|error| at(&metrics, error))?;
    let mut paths: Vec<PathBuf> = entries.flatten().map(|entry| entry.path()).collect();
    // The targets in the order of their names, and below the ranks of each in the order of
    // theirs: the order in which the units of a pool are matched with other files' units.
    paths.sort_by_key(|path| natural(&path.to_string_lossy()));
    let mut by_role: BTreeMap<String, Vec<Unit>> = BTreeMap::new();
    for path in paths {
        let file = path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned());
        let Some(target) = file.as_deref().and_then(|file| file.split(".prom").next()) else {
            continue;
        };
        let Some(role) = role(target).filter(|_| file.as_deref() != Some(target)) else {
            continue;
        };
        let mut found: BTreeMap<String, Unit> = BTreeMap::new();
        let (mut time, mut first_ms) = (None, None);
        for line in lines(&path)? {
            let line = line.map_err(|error| at(&path, error))?;
            if let Some(stamp) = line.strip_prefix("# scrape_ts_ms ") {
                time = stamp.trim().parse::<f64>().ok();
                first_ms = first_ms.or(time);
                continue;
            }
            let wants = |want: &&str| line.starts_with(base(want));
            let Some(time) = time.filter(|_| wanted.iter().any(wants)) else {
                continue;
            };
            let Some((series, value)) = line.rsplit_once(' ') else {
                continue;
            };
            let Ok(value) = value.parse::<f64>() else {
                continue;
            };
            let (name, labels) = series.split_once('{').unwrap_or((series, ""));
            // The value of the label `key`, which begins the labels or follows a comma:
            // `le` is no part of `engine_role`.
            let label = |key: &str| {
                let named = format!("{key}=\"");
                let begins = |at: &usize| *at == 0 || labels.as_bytes()[at - 1] == b',';
                let mut found = labels.match_indices(&named).map(|(at, _)| at);
                let from = found.find(begins)? + named.len();
                Some(&labels[from..from + labels[from..].find('"')?])
            };
            let other_worker = |key: &str| label(key).is_some_and(|rank| rank != "0");
            if other_worker("tp_rank") || other_worker("pp_rank") {
                continue;
            }
            // A series that is wanted for one value of a label: its other values are passed.
            let only = wanted
                .iter()
                .find(|want| want.contains('{') && base(want) == name);
            let valued = |want: &&str| {
                let (key, value) = want
                    .split_once('{')?
                    .1
                    .trim_end_matches('}')
                    .split_once('=')?;
                Some(label(key) == Some(value.trim_matches('"')))
            };
            if only.and_then(valued) == Some(false) {
                continue;
            }
            let name = only.copied().unwrap_or(name);
            let unit = ["engine", "dp_rank", "rank"].into_iter().find_map(label);
            let unit = found.entry(unit.unwrap_or("").to_string()).or_default();
            let series = (name.to_string(), label("le").map(str::to_string));
            let samples = unit.samples.entry(series).or_default();
            match samples.last_mut().filter(|(at, _)| *at == time) {
                Some(last) => last.1 += value,
                None => samples.push((time, value)),
            }
        }
        if time.is_none() {
            return Err(at(
                &path,
                "no '# scrape_ts_ms <unix ms>' line before its scrapes",
            ));
        }
        let ranks = found.keys().filter(|label| !label.is_empty()).count();
        // A server without ranks is a unit itself.
        let whole = match ranks {
            0 => None,
            _ => found.remove(""),
        };
        // In the order of their names, so that what is said of them is the same every time.
        let mut shared: Vec<(Series, Vec<(f64, f64)>)> =
            whole.into_iter().flat_map(|whole| whole.samples).collect();
        shared.sort_by(|one, other| one.0.cmp(&other.0));
        for (series, samples) in shared {
            let counter = series.0.ends_with("_total") && series.1.is_none();
            let ranked = found
                .values()
                .any(|unit| unit.samples.contains_key(&series));
            if !counter || ranked {
                continue;
            }
            for unit in found.values_mut() {
                let part = samples
                    .iter()
                    .map(|(at, value)| (*at, value / ranks as f64));
                unit.samples.insert(series.clone(), part.collect());
                unit.split.push(series.0.clone());
            }
        }
        let mut found: Vec<(String, Unit)> = found.into_iter().collect();
        found.sort_by_key(|(label, _)| natural(label));
        for (label, mut unit) in found {
            unit.target = target.to_string();
            unit.label = label;
            unit.first_ms = first_ms.unwrap_or(0.0);
            by_role.entry(role.to_string()).or_default().push(unit);
        }
    }
    Ok(by_role)
}

/// A request as the client saw it.
#[derive(Debug, Clone)]
pub struct Sent {
    pub request_id: String,
    pub session: Option<String>,
    pub parent_session: Option<String>,
    /// Unix ms.
    pub start_ms: f64,
    pub ttft_ms: Option<f64>,
    pub e2e_ms: Option<f64>,
    pub prompt_tokens: usize,
    pub output_tokens: usize,
    /// The time the run's router took to send the request on to an engine, where its
    /// decision records say when it did (`routed`).
    pub router_ms: Option<f64>,
}

/// The client's rows of a run: the requests that were answered, in the order they were
/// sent, and the rows that are left out.
pub struct Rows {
    pub sent: Vec<Sent>,
    /// Rows of another status than 200.
    pub unanswered: usize,
    /// Rows of status 200 without `t_start_ms` or `prompt_tokens`.
    pub incomplete: usize,
}

/// The requests of `bench/requests.jsonl` that were answered, in the order they were sent.
#[cfg(test)]
pub fn requests(run: &Path) -> Result<Vec<Sent>, String> {
    Ok(rows(run)?.sent)
}

/// The rows of `bench/requests.jsonl`.
pub fn rows(run: &Path) -> Result<Rows, String> {
    let bench = run.join("bench");
    let missing = || format!("{}/requests.jsonl[.gz] is missing", bench.display());
    let path = either(&bench, "requests.jsonl").ok_or_else(missing)?;
    let (mut sent, mut unanswered, mut incomplete) = (Vec::new(), 0, 0);
    for (number, line) in lines(&path)?.enumerate() {
        let line = line.map_err(|error| at(&path, error))?;
        if line.trim().is_empty() {
            continue;
        }
        let row: Value = serde_json::from_str(&line)
            .map_err(|error| at(&path, format!("line {}: {error}", number + 1)))?;
        let text = |key: &str| row[key].as_str().map(str::to_string);
        if row["status"].as_u64() != Some(200) {
            unanswered += 1;
            continue;
        }
        let (Some(start_ms), Some(prompt_tokens)) =
            (row["t_start_ms"].as_f64(), row["prompt_tokens"].as_u64())
        else {
            incomplete += 1;
            continue;
        };
        {
            sent.push(Sent {
                request_id: text("request_id").unwrap_or_else(|| format!("#{}", number + 1)),
                session: text("session"),
                parent_session: text("parent_session"),
                start_ms,
                ttft_ms: row["ttft_ms"].as_f64(),
                e2e_ms: row["e2e_ms"].as_f64(),
                prompt_tokens: prompt_tokens as usize,
                output_tokens: row["output_tokens"].as_u64().unwrap_or(0) as usize,
                router_ms: None,
            });
        }
    }
    sent.sort_by(|one, other| one.start_ms.total_cmp(&other.start_ms));
    Ok(Rows {
        sent,
        unanswered,
        incomplete,
    })
}

/// The block chains of a run's requests, kept as the file gives them: each the first
/// `keep` blocks of the chain of the request it comes `after`, then blocks of its own.
#[derive(Default)]
pub struct Chains {
    index: HashMap<String, usize>,
    rows: Vec<(Option<usize>, usize, Vec<u64>)>,
    /// The request each row comes after, by its name, until `link` has found its row.
    after: Vec<Option<String>>,
    /// The rows that come after a request the chains do not have.
    cut: BTreeSet<usize>,
    /// The chains built last, for the requests that come after them.
    built: HashMap<usize, Arc<Vec<u64>>>,
    order: VecDeque<usize>,
    /// The tokens of a block, where the file states them.
    pub block_tokens: Option<usize>,
}

/// Chains kept built at a time.
const BUILT: usize = 8192;

impl Chains {
    /// Whether the run has `bench/chains.jsonl`.
    pub fn in_bench(run: &Path) -> bool {
        either(&run.join("bench"), "chains.jsonl").is_some()
    }

    /// The chains of `bench/chains.jsonl`, or None where the run has none.
    pub fn read(run: &Path) -> Result<Option<Self>, String> {
        let Some(path) = either(&run.join("bench"), "chains.jsonl") else {
            return Ok(None);
        };
        let mut chains = Self::default();
        for line in lines(&path)? {
            let line = line.map_err(|error| at(&path, error))?;
            let Ok(row) = serde_json::from_str::<Value>(&line) else {
                continue;
            };
            if let Some(block) = row["hash"]["block"].as_u64() {
                chains.block_tokens = Some(block as usize);
            }
            let Some(request) = row["request_id"].as_str() else {
                continue;
            };
            let blocks = &row["blocks"];
            let after = blocks["after"].as_str().map(str::to_string);
            // The blocks a request adds: listed, or as `"range": [first, count]` for so
            // many consecutive numbers, as `doctor chains` writes those of a dataset.
            let append: Vec<u64> = match (blocks["append"].as_array(), &blocks["range"]) {
                (Some(listed), _) => listed.iter().filter_map(Value::as_u64).collect(),
                (None, range) => {
                    let bound = |at: usize| range[at].as_u64().unwrap_or(0);
                    (bound(0)..bound(0) + bound(1)).collect()
                }
            };
            let keep = blocks["keep"].as_u64().unwrap_or(0) as usize;
            chains.add(request, after, keep, append);
        }
        chains.link();
        Ok(Some(chains))
    }

    /// Adds the chain of `request`, unless the chains have one of it already.
    fn add(&mut self, request: &str, after: Option<String>, keep: usize, append: Vec<u64>) {
        if self.index.contains_key(request) {
            return;
        }
        self.rows.push((None, keep, append));
        self.after.push(after);
        self.index.insert(request.to_string(), self.rows.len() - 1);
    }

    /// Finds the row each row comes after, wherever in the files that one is: rows need
    /// not be in the order of their requests. A row that comes after a request the
    /// chains do not have is cut, with the rows that come after it: such a request has
    /// no chain.
    fn link(&mut self) {
        for (row, after) in std::mem::take(&mut self.after).into_iter().enumerate() {
            let Some(after) = after else {
                continue;
            };
            match self.index.get(&after) {
                Some(found) if *found != row => self.rows[row].0 = Some(*found),
                _ => {
                    self.cut.insert(row);
                }
            }
        }
    }

    /// Whether the chains hold none.
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// The chain of `request`, or None where the file has none for it.
    pub fn chain(&mut self, request: &str) -> Option<Arc<Vec<u64>>> {
        let row = *self.index.get(request)?;
        // Back to a row that continues none: not through a row that is cut, and not
        // round a ring of rows that name each other.
        let (mut at, mut steps) = (Some(row), 0);
        while let Some(back) = at {
            if self.cut.contains(&back) || steps > self.rows.len() {
                return None;
            }
            (at, steps) = (self.rows[back].0, steps + 1);
        }
        Some(self.build(row))
    }

    fn build(&mut self, row: usize) -> Arc<Vec<u64>> {
        if let Some(built) = self.built.get(&row) {
            return built.clone();
        }
        // The rows this one continues, back to one that is built or continues none.
        let mut path = vec![row];
        let mut base = Arc::new(Vec::new());
        while let Some(after) = self.rows[*path.last().unwrap()].0 {
            if let Some(built) = self.built.get(&after) {
                base = built.clone();
                break;
            }
            path.push(after);
        }
        for row in path.into_iter().rev() {
            let (_, keep, own) = &self.rows[row];
            let mut chain: Vec<u64> = base[..(*keep).min(base.len())].to_vec();
            chain.extend(own);
            base = Arc::new(chain);
            self.built.insert(row, base.clone());
            self.order.push_back(row);
            if self.order.len() > BUILT {
                let oldest = self.order.pop_front();
                oldest.map(|oldest| self.built.remove(&oldest));
            }
        }
        base
    }
}

/// A row of a decision record, as far as a replay reads it.
#[derive(Deserialize)]
struct DecisionRow {
    row: String,
    ts_ms: Option<f64>,
    request_id: Option<String>,
    #[serde(default)]
    attempt: u64,
    pool: Option<String>,
    dispatched: Option<String>,
    #[serde(default)]
    candidates: Vec<Candidate>,
    hash: Option<HashOf>,
    blocks: Option<BlocksOf>,
}

#[derive(Deserialize)]
struct Candidate {
    unit: String,
}

#[derive(Deserialize)]
struct HashOf {
    block: Option<usize>,
}

#[derive(Deserialize)]
struct BlocksOf {
    after: Option<String>,
    #[serde(default)]
    keep: usize,
    #[serde(default)]
    append: Vec<u64>,
}

/// Where the router of a run sent the legs of its requests, by its decision records
/// (`router/decisions-*.ndjson`, plain or gzipped).
#[derive(Default)]
pub struct Decisions {
    /// For a request id and a pool, the attempt, the unit it was dispatched to, and when
    /// the router selected the unit, in unix ms of its clock.
    dispatched: HashMap<(String, String), (u64, String, Option<f64>)>,
    /// The units of each pool the records name, as candidates or as dispatched.
    units: BTreeMap<String, BTreeSet<String>>,
    /// The chains of the requests, where the rows carry them and they were asked for.
    pub chains: Chains,
}

impl Decisions {
    /// The decision records of `run`, or None where it has none. With `chains` the block
    /// chains the rows carry are kept: a run of chats has them nowhere else.
    pub fn read(run: &Path, chains: bool) -> Result<Option<Self>, String> {
        let router = run.join("router");
        let mut files: Vec<PathBuf> = match std::fs::read_dir(&router) {
            Ok(entries) => entries.flatten().map(|entry| entry.path()).collect(),
            Err(_) => Vec::new(),
        };
        let record = |path: &PathBuf| {
            let name = path
                .file_name()
                .map(|name| name.to_string_lossy().into_owned());
            name.is_some_and(|name| name.starts_with("decisions-") && name.contains(".ndjson"))
        };
        files.retain(record);
        files.sort();
        if files.is_empty() {
            return Ok(None);
        }
        let mut decisions = Self::default();
        for path in files {
            for line in lines(&path)? {
                let line = line.map_err(|error| at(&path, error))?;
                // A file that was cut off ends in a line that is no row.
                let Ok(row) = serde_json::from_str::<DecisionRow>(&line) else {
                    continue;
                };
                let (Some(request), Some(pool)) = (row.request_id, row.pool) else {
                    continue;
                };
                if row.row != "decision" {
                    continue;
                }
                let units = decisions.units.entry(pool.clone()).or_default();
                units.extend(row.candidates.into_iter().map(|candidate| candidate.unit));
                if let (true, Some(blocks)) = (chains, row.blocks) {
                    let own = &mut decisions.chains;
                    if let Some(block) = row.hash.and_then(|hash| hash.block) {
                        own.block_tokens = Some(block);
                    }
                    // A request's chain is in the first row written of it; the first row
                    // of it in a second file says it again.
                    own.add(&request, blocks.after, blocks.keep, blocks.append);
                }
                let Some(unit) = row.dispatched else {
                    continue;
                };
                units.insert(unit.clone());
                // Of a request that was tried again, the last attempt.
                let leg =
                    decisions
                        .dispatched
                        .entry((request, pool))
                        .or_insert((0, String::new(), None));
                if leg.1.is_empty() || row.attempt >= leg.0 {
                    *leg = (row.attempt, unit, row.ts_ms);
                }
            }
        }
        decisions.chains.link();
        Ok(Some(decisions))
    }

    /// The unit of `pool` the request was dispatched to, where a row says it.
    pub fn unit(&self, request: &str, pool: &str) -> Option<&str> {
        let leg = self
            .dispatched
            .get(&(request.to_string(), pool.to_string()));
        leg.map(|(_, unit, _)| unit.as_str())
    }

    /// Gives each of `requests` the time the router took to send it on, by the time of
    /// its row of `pool`: from the client's sending it to the router's selecting a unit
    /// for it, less the least such time of the run's requests. The router's clock and the
    /// client's need not agree: a time all requests share is no part of it, and stays
    /// with what a table has for the time before an engine sees a prompt. Returns how
    /// far, in ms, the least time is below the first percentile of the times: one row
    /// with a time of its own moves every request's by that much. None where no request
    /// has a row.
    pub fn routed(&self, requests: &mut [Sent], pool: &str) -> Option<f64> {
        let selected = |request: &Sent| {
            let leg = (request.request_id.clone(), pool.to_string());
            let at_ms = self.dispatched.get(&leg).and_then(|leg| leg.2)?;
            Some(at_ms - request.start_ms)
        };
        let after: Vec<Option<f64>> = requests.iter().map(selected).collect();
        let least = after
            .iter()
            .flatten()
            .copied()
            .fold(f64::INFINITY, f64::min);
        for (request, after) in requests.iter_mut().zip(&after) {
            request.router_ms = after.map(|after| after - least);
        }
        let mut times: Vec<f64> = after.iter().flatten().copied().collect();
        times.sort_by(f64::total_cmp);
        let first_percentile = times.get(times.len() / 100)?;
        Some(first_percentile - least)
    }

    /// The units of `pool` the records name, in the order of their names: a worker's URL,
    /// then its DP rank.
    pub fn units(&self, pool: &str) -> Vec<&str> {
        let units = self.units.get(pool);
        let mut units: Vec<&str> = units.into_iter().flatten().map(String::as_str).collect();
        units.sort_by_key(|unit| natural(unit));
        units
    }
}

/// The step logs of a run.
pub enum StepLogs {
    /// The steps of each prefill unit, in the units' order.
    Read(Vec<Vec<LoggedStep>>),
    /// The run has no log of any prefill unit. `unread` are the files of `engine/` that
    /// are named as step logs and are of no prefill unit, `looked_for` the names the
    /// units' logs have.
    None {
        unread: Vec<String>,
        looked_for: Vec<String>,
    },
}

/// A step of a unit as its engine logged it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoggedStep {
    /// Unix ms at which the step began to run, which is the later of its scheduling and
    /// the end of the unit's step before it, and at which its output was taken.
    pub start_ms: f64,
    pub end_ms: f64,
    /// Prompt tokens of its batch, and the requests the unit ran.
    pub tokens: usize,
    pub running: usize,
    /// Whether it was scheduled while the step before it still ran.
    pub ahead: bool,
}

/// The step logs of the units of `names`, in their order: `engine/steplog-<unit>.jsonl`,
/// plain or gzipped, where `<unit>` is the unit's name with its `/` written `@`, or its
/// scrape target alone where the target is one unit. None where the run has no log of any
/// of them; a run with a log of some only is refused. The README has the format of a log.
pub fn step_logs(run: &Path, units: &[String]) -> Result<StepLogs, String> {
    let dir = run.join("engine");
    let target = |name: &str| name.split('/').next().unwrap_or(name).to_string();
    let mut logs = Vec::new();
    let mut missing = Vec::new();
    for name in units {
        let alone = units
            .iter()
            .filter(|other| target(other) == target(name))
            .count()
            == 1;
        let whole = either(&dir, &format!("steplog-{}.jsonl", name.replace('/', "@")));
        let by_target = || either(&dir, &format!("steplog-{}.jsonl", target(name)));
        let Some(path) = whole.or_else(|| alone.then(by_target).flatten()) else {
            missing.push(name.as_str());
            continue;
        };
        let mut steps: Vec<LoggedStep> = Vec::new();
        for (number, line) in lines(&path)?.enumerate() {
            let line = line.map_err(|error| at(&path, error))?;
            let row: Value = serde_json::from_str(&line)
                .map_err(|error| at(&path, format!("line {}: {error}", number + 1)))?;
            if row.get("steplog").is_some() {
                continue;
            }
            let number_of = |key: &str| {
                let missing = || at(&path, format!("line {}: no `{key}`", number + 1));
                row[key].as_f64().ok_or_else(missing)
            };
            let (scheduled, end_ms) = (number_of("t_sched_ms")?, number_of("t_out_ms")?);
            let before = steps.last().map_or(f64::NEG_INFINITY, |step| step.end_ms);
            steps.push(LoggedStep {
                start_ms: scheduled.max(before),
                end_ms,
                tokens: number_of("tokens")? as usize,
                running: row["running"].as_u64().unwrap_or(0) as usize,
                ahead: scheduled < before,
            });
        }
        logs.push(steps);
    }
    match (logs.is_empty(), missing.is_empty()) {
        (true, _) => {
            // Step logs that are of no unit of the run, as files named otherwise than the
            // units are: said, not passed over without a word.
            let entries = std::fs::read_dir(&dir).into_iter().flatten().flatten();
            let names = entries.map(|entry| entry.file_name().to_string_lossy().into_owned());
            let mut unread: Vec<String> =
                names.filter(|name| name.starts_with("steplog-")).collect();
            unread.sort();
            let looked_for = |name: &String| format!("`steplog-{}.jsonl`", name.replace('/', "@"));
            let looked_for: Vec<String> = units.iter().map(looked_for).collect();
            Ok(StepLogs::None { unread, looked_for })
        }
        (false, true) => Ok(StepLogs::Read(logs)),
        (false, false) => Err(format!(
            "{} has a step log of some prefill units and none of {}",
            dir.display(),
            missing.join(", ")
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A row of chains may come before the row it goes on from, as the rows of a decision
    /// record do when a request's rows wait for its tokens. A request that goes on from
    /// one the file does not have has no chain, nor has one that goes on from it.
    #[test]
    fn a_chain_goes_on_from_a_row_that_comes_later_in_the_file() {
        let run = std::env::temp_dir().join(format!("atomesh-chains-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&run);
        std::fs::create_dir_all(run.join("bench")).unwrap();
        let row = |request: &str, after: &str, keep: usize, append: &str| {
            format!(
                "{{\"request_id\":\"{request}\",\"blocks\":{{{after}\"keep\":{keep},\
                 \"append\":{append}}}}}\n"
            )
        };
        let rows = [
            row("second", "\"after\":\"first\",", 2, "[7]"),
            row("first", "", 0, "[1,2,3]"),
            "{\"request_id\":\"ranged\",\"blocks\":{\"after\":\"first\",\"keep\":1,\
             \"range\":[40,3]}}\n"
                .to_string(),
            row("lost", "\"after\":\"gone\",", 2, "[8]"),
            row("after-lost", "\"after\":\"lost\",", 3, "[9]"),
        ];
        std::fs::write(run.join("bench/chains.jsonl"), rows.concat()).unwrap();
        let mut chains = Chains::read(&run).unwrap().unwrap();
        let chain = |chains: &mut Chains, request: &str| {
            let chain = chains.chain(request);
            chain.map(|chain| chain.to_vec())
        };
        assert_eq!(chain(&mut chains, "second"), Some(vec![1, 2, 7]));
        assert_eq!(chain(&mut chains, "first"), Some(vec![1, 2, 3]));
        // Blocks given as a range are so many consecutive numbers.
        assert_eq!(chain(&mut chains, "ranged"), Some(vec![1, 40, 41, 42]));
        assert_eq!(chain(&mut chains, "lost"), None);
        assert_eq!(chain(&mut chains, "after-lost"), None);
        std::fs::remove_dir_all(&run).unwrap();
    }

    #[test]
    fn names_are_ordered_with_their_numbers_as_numbers() {
        let mut names = [
            "prefill-10",
            "prefill-2",
            "http://h:22581@1",
            "http://h:9000@12",
            "http://h:9000@2",
        ];
        names.sort_by_key(|name| natural(name));
        let ordered = [
            "http://h:9000@2",
            "http://h:9000@12",
            "http://h:22581@1",
            "prefill-2",
            "prefill-10",
        ];
        assert_eq!(names, ordered);
    }

    /// The records of a run say where each leg of a request went and when, the last
    /// attempt of one that was tried again, and name the units of a pool; they carry the
    /// chains of a run of chats. A line that is no row, as the end of a file cut off, is
    /// passed.
    #[test]
    fn the_decision_records_of_a_run_say_where_its_requests_went() {
        let run = std::env::temp_dir().join(format!("atomesh-records-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&run);
        std::fs::create_dir_all(run.join("router")).unwrap();
        let row = |request: &str, attempt: u64, pool: &str, unit: &str, blocks: &str| {
            format!(
                "{{\"v\":1,\"row\":\"decision\",\"request_id\":\"{request}\",\"attempt\":{attempt},\
                 \"pool\":\"{pool}\",\"candidates\":[{{\"unit\":\"http://h:9001\"}},{{\"unit\":\"http://h:10000\"}}],\
                 \"dispatched\":\"{unit}\"{blocks}}}\n"
            )
        };
        let first = ",\"hash\":{\"scheme\":\"engine\",\"block\":16},\"blocks\":{\"keep\":0,\"append\":[7,18446744073709551615]}";
        let next = ",\"blocks\":{\"after\":\"a\",\"keep\":1,\"append\":[9]}";
        // The router's clock is five seconds ahead of the client's.
        let at = |ts_ms: u64| format!("{next},\"ts_ms\":{ts_ms}");
        let rows = [
            "{\"v\":1,\"row\":\"meta\"}\n".to_string(),
            row("a", 0, "decode", "http://h:9001", first),
            row("a", 0, "prefill", "http://h:10000", ",\"ts_ms\":6010"),
            row("b", 0, "prefill", "http://h:9001", &at(7005)),
            row("b", 1, "prefill", "http://h:10000", &at(7250)),
            "{\"v\":1,\"row\":\"end\",\"request_id\":\"b\"}\n{\"v\":1,\"row\":\"deci".to_string(),
        ];
        std::fs::write(run.join("router/decisions-0000.ndjson"), rows.concat()).unwrap();
        let mut decisions = Decisions::read(&run, true).unwrap().unwrap();
        assert_eq!(decisions.unit("a", "prefill"), Some("http://h:10000"));
        assert_eq!(decisions.unit("a", "decode"), Some("http://h:9001"));
        assert_eq!(decisions.unit("b", "prefill"), Some("http://h:10000"));
        assert_eq!(decisions.unit("b", "decode"), None);
        assert_eq!(
            decisions.units("prefill"),
            ["http://h:9001", "http://h:10000"]
        );
        assert_eq!(decisions.chains.block_tokens, Some(16));
        let chain =
            |request: &str, chains: &mut Chains| chains.chain(request).map(|chain| chain.to_vec());
        assert_eq!(chain("a", &mut decisions.chains), Some(vec![7, u64::MAX]));
        assert_eq!(chain("b", &mut decisions.chains), Some(vec![7, 9]));
        // The router took 240 ms longer to send `b` on, at its last attempt, than `a`,
        // whose 10 ms on the router's clock are the least; `c` has no row.
        let request = |id: &str, start_ms: f64| Sent {
            request_id: id.into(),
            session: None,
            parent_session: None,
            start_ms,
            ttft_ms: None,
            e2e_ms: None,
            prompt_tokens: 0,
            output_tokens: 0,
            router_ms: None,
        };
        let mut sent = [
            request("a", 1000.0),
            request("b", 2000.0),
            request("c", 3000.0),
        ];
        // Two requests have rows: the least time is their first percentile too.
        assert_eq!(decisions.routed(&mut sent, "prefill"), Some(0.0));
        let routed = sent.map(|request| request.router_ms);
        assert_eq!(routed, [Some(0.0), Some(240.0), None]);
        // Without the chains asked for, none are kept; a run without records has none.
        assert!(Decisions::read(&run, false)
            .unwrap()
            .unwrap()
            .chains
            .is_empty());
        std::fs::remove_dir_all(run.join("router")).unwrap();
        assert!(Decisions::read(&run, false).unwrap().is_none());
        std::fs::remove_dir_all(&run).unwrap();
    }

    /// A counter that the first scrape of its target already has counts from that scrape
    /// where the window begins before it, one that comes later from zero; and a gauge that
    /// is wanted for one value of a label is read for that value alone.
    #[test]
    fn a_series_is_counted_from_its_targets_first_scrape() {
        let run = std::env::temp_dir().join(format!("atomesh-scrapes-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&run);
        std::fs::create_dir_all(run.join("metrics")).unwrap();
        let config = "```run\nbench_start_utc: 10\nbench_end_utc: 20\nwarmup_s: 0\n```\n";
        std::fs::write(run.join("config.md"), config).unwrap();
        let state = |state: &str| format!("r:requests{{dp_rank=\"0\",state=\"{state}\"}}");
        let scrapes = format!(
            "# scrape_ts_ms 10001\nr:probed_total{{dp_rank=\"0\"}} 5\n{} 2\n{} 7\n\
             # scrape_ts_ms 12000\nr:probed_total{{dp_rank=\"0\"}} 9\n\
             r:late_total{{dp_rank=\"0\"}} 3\n{} 4\n{} 8\n",
            state("waiting"),
            state("running"),
            state("waiting"),
            state("running")
        );
        std::fs::write(run.join("metrics/regular-0.prom"), scrapes).unwrap();
        // More targets, of more ranks: the units are in the order of their numbers.
        // Their server counts six things for its ranks together.
        let ranks = "# scrape_ts_ms 10001\nr:probed_total{dp_rank=\"10\"} 1\n\
                     r:probed_total{dp_rank=\"2\"} 1\nr:late_total 6\nr:f_total 6\nr:e_total 6\n\
                     r:d_total 6\nr:c_total 6\nr:b_total 6\n# scrape_ts_ms 12000\n\
                     r:probed_total{dp_rank=\"10\"} 1\nr:f_total 12\n";
        std::fs::write(run.join("metrics/regular-10.prom"), ranks).unwrap();
        std::fs::write(run.join("metrics/regular-2.prom"), ranks).unwrap();
        let config = RunConfig::read(&run).unwrap();
        assert_eq!(config.window, (10_000.0, 20_000.0));
        let waiting = "r:requests{state=\"waiting\"}";
        let wanted = [
            "r:probed_total",
            "r:late_total",
            "r:b_",
            "r:c_",
            "r:d_",
            "r:e_",
            "r:f_",
            waiting,
        ];
        let units = units(&run, &wanted).unwrap();
        let names: Vec<String> = units["regular"].iter().map(Unit::name).collect();
        let ordered = ["0/0", "2/2", "2/10", "10/2", "10/10"].map(|unit| format!("regular-{unit}"));
        assert_eq!(names, ordered);
        // A rank has an even part of what its server counts for all, and the counters
        // that were so parted are named in one order every time.
        let rank = &units["regular"][4];
        assert_eq!(rank.increase("r:f_total", 0.0, 20_000.0), 3.0);
        let parted = ["b", "c", "d", "e", "f"].map(|counter| format!("r:{counter}_total"));
        assert_eq!(rank.split[..5], parted);
        assert_eq!(rank.split[5], "r:late_total");
        let unit = &units["regular"][0];
        let grown = |name: &str, from: f64| unit.increase(name, from, 20_000.0);
        assert_eq!(grown("r:probed_total", 10_000.0), 4.0);
        assert_eq!(grown("r:probed_total", 10_001.0), 4.0);
        assert_eq!(grown("r:late_total", 10_000.0), 3.0);
        assert_eq!(grown("r:late_total", 12_000.0), 0.0);
        let waits = unit.gauge(waiting, 10_000.0, 20_000.0);
        assert_eq!(waits, [(10_001.0, 2.0), (12_000.0, 4.0)]);
        std::fs::remove_dir_all(&run).unwrap();
    }

    #[test]
    fn a_time_of_the_run_block_is_read_as_unix_milliseconds() {
        assert_eq!(unix_ms("1970-01-01T00:00:01.5Z"), Ok(1500.0));
        assert_eq!(unix_ms("2026-12-03T03:34:24.558Z"), Ok(1_796_268_864_558.0));
        assert_eq!(unix_ms("1796268864.558"), Ok(1_796_268_864_558.0));
        assert!(unix_ms("yesterday").unwrap_err().contains("yesterday"));
        // An offset of none is UTC; a part that is no number, as the seconds of a time
        // with another offset, is not left out of the time.
        let offset = unix_ms("2026-12-03T03:34:24.558+00:00");
        assert_eq!(offset, Ok(1_796_268_864_558.0));
        for other in ["2026-12-03T03:34:24+08:00", "2026-12-03T03:34:24"] {
            assert!(unix_ms(other).unwrap_err().contains(other), "{other}");
        }
    }
}
