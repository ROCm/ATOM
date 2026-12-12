// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! The run directory a replay leaves, as the tools of the routing evaluation read one
//! (`doctor analyze`, see `README.md`, "Run directory"):
//!
//! ```text
//! run_<scene>_<policy>/
//!   config.md                 what ran, and the fenced `run` block the tools parse
//!   bench/requests.jsonl      one row per request, as the client saw it
//!   bench/chains.jsonl.gz     each request's chain of block hashes, when the block size is known
//!                             and the run block does not say `chains: off`
//!   bench/trace.jsonl.gz      the trace that was played, with what generated it
//!   bench/command.txt         the command
//!   metrics/<name>.prom.gz    the scrapes of one /metrics endpoint each
//!   router/route.log.gz       the router's log, when the run started the router
//! ```

use std::{
    collections::{HashMap, HashSet},
    fs::{self, File},
    io::{BufWriter, Read, Write},
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

use clap::Args;
use flate2::{read::MultiGzDecoder, write::GzEncoder, Compression};
use futures_util::future::join_all;
use serde_json::{json, Value};
use tokio::sync::{mpsc, oneshot};

use crate::{
    chat::Chat,
    replay::{self, now_ms, Generate, Pace, Replay, RequestForm, Sent, Summary},
    trace::Trace,
};

type Error = Box<dyn std::error::Error + Send + Sync>;

/// The keys every run block has.
pub const REQUIRED: [&str; 7] = [
    "scene",
    "policy",
    "backend",
    "model",
    "bench_start_utc",
    "bench_end_utc",
    "warmup_s",
];

/// Where a run is kept, and what is known of it beside the replay.
#[derive(Debug, Clone)]
pub struct Run {
    pub dir: PathBuf,
    /// The run block's keys other than the bench times, in order: `scene`, `policy`,
    /// `backend`, `model`, `warmup_s`, and what is known of the deployment.
    pub facts: Vec<(String, String)>,
    /// The text of config.md before the numbers of the replay.
    pub about: String,
    /// The command that made the run.
    pub command: String,
    /// The `/metrics` endpoints to scrape, by the name of their file.
    pub targets: Vec<(String, String)>,
    /// The time from one scrape to the next.
    pub scrape_every: Duration,
}

/// Unix milliseconds as ISO 8601 in UTC, to the millisecond.
pub fn utc(unix_ms: u64) -> String {
    let (days, ms) = ((unix_ms / 86_400_000) as i64, unix_ms % 86_400_000);
    // Days to a civil date, with years that start in March (Hinnant's algorithm).
    let shifted = days + 719_468;
    let (era, day) = (shifted.div_euclid(146_097), shifted.rem_euclid(146_097));
    let year = (day - day / 1460 + day / 36_524 - day / 146_096) / 365;
    let of_year = day - (365 * year + year / 4 - year / 100);
    let month = (5 * of_year + 2) / 153;
    let of_month = of_year - (153 * month + 2) / 5 + 1;
    let month = if month < 10 { month + 3 } else { month - 9 };
    let year = year + era * 400 + i64::from(month <= 2);
    let (hours, minutes, seconds) = (ms / 3_600_000, ms / 60_000 % 60, ms / 1000 % 60);
    format!(
        "{year:04}-{month:02}-{of_month:02}T{hours:02}:{minutes:02}:{seconds:02}.{:03}Z",
        ms % 1000
    )
}

/// The unix milliseconds of a time [`utc`] wrote.
pub fn unix_ms(utc: &str) -> Option<u64> {
    let digits = |from: usize, to: usize| utc.get(from..to)?.parse::<i64>().ok();
    let marks = ["-", "-", "T", ":", ":", ".", "Z"];
    let marked = [4, 7, 10, 13, 16, 19, 23];
    let shaped = utc.len() == 24
        && marked
            .iter()
            .zip(marks)
            .all(|(at, mark)| utc.get(*at..at + 1) == Some(mark));
    let (year, month, day) = (digits(0, 4)?, digits(5, 7)?, digits(8, 10)?);
    let year = year - i64::from(month <= 2);
    let (era, of_era) = (year.div_euclid(400), year.rem_euclid(400));
    let of_year = (153 * (if month > 2 { month - 3 } else { month + 9 }) + 2) / 5 + day - 1;
    let days = era * 146_097 + of_era * 365 + of_era / 4 - of_era / 100 + of_year - 719_468;
    let time = (digits(11, 13)? * 60 + digits(14, 16)?) * 60 + digits(17, 19)?;
    let ms = (days * 86_400 + time) * 1000 + digits(20, 23)?;
    shaped.then_some(ms as u64)
}

/// Lets this process, and those it starts, hold as many files as the system allows: a
/// replay of thousands of sessions has as many connections open.
pub fn raise_open_files() {
    let mut limit = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: both calls take a pointer to a limit that lives through them.
    unsafe {
        if libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit) == 0 {
            limit.rlim_cur = limit.rlim_max;
            libc::setrlimit(libc::RLIMIT_NOFILE, &limit);
        }
    }
}

/// The scrapes of the run's targets: for each, a file of gzip members, one per scrape,
/// so that a run that is cut off keeps what it scraped.
struct Scraper {
    http: reqwest::Client,
    targets: Vec<(String, String, File)>,
    /// Scrapes that came back with metrics and scrapes that did not, by target.
    counts: Vec<(usize, usize)>,
}

impl Scraper {
    fn start(run: &Run) -> Result<Self, Error> {
        let mut targets = Vec::new();
        for (name, url) in &run.targets {
            let file = File::create(run.dir.join("metrics").join(format!("{name}.prom.gz")))?;
            targets.push((name.clone(), url.clone(), file));
        }
        let timeout = run.scrape_every.max(Duration::from_millis(500));
        Ok(Self {
            http: reqwest::Client::builder().timeout(timeout).build()?,
            counts: vec![(0, 0); targets.len()],
            targets,
        })
    }

    /// Scrapes every target once: a line `# scrape_ts_ms <unix ms>`, then the text of its
    /// `/metrics` as it came, or nothing when it did not come.
    async fn scrape(&mut self) -> std::io::Result<()> {
        let get = |url: &String| {
            let request = self.http.get(url);
            async move {
                let stamp = now_ms();
                let text = match request.send().await {
                    Ok(response) if response.status().is_success() => response.text().await.ok(),
                    _ => None,
                };
                (stamp, text.filter(|text| !text.trim().is_empty()))
            }
        };
        let scraped = join_all(self.targets.iter().map(|(_, url, _)| get(url))).await;
        let written = self.targets.iter_mut().zip(&mut self.counts).zip(scraped);
        for (((_, _, file), (good, failed)), (stamp, text)) in written {
            let mut member = GzEncoder::new(Vec::new(), Compression::default());
            writeln!(member, "# scrape_ts_ms {stamp}")?;
            match text {
                Some(text) => {
                    *good += 1;
                    member.write_all(text.as_bytes())?;
                    if !text.ends_with('\n') {
                        member.write_all(b"\n")?;
                    }
                }
                None => *failed += 1,
            }
            file.write_all(&member.finish()?)?;
        }
        Ok(())
    }
}

/// Writes the requests of a replay as they end: `bench/requests.jsonl`, and with chains
/// `bench/chains.jsonl.gz`, in the form `doctor analyze` reads.
async fn keep(
    dir: PathBuf,
    block_tokens: Option<usize>,
    mut sent: mpsc::UnboundedReceiver<Sent>,
) -> std::io::Result<()> {
    let mut requests = File::create(dir.join("bench/requests.jsonl"))?;
    let mut chains = match block_tokens {
        Some(block) => {
            let file = File::create(dir.join("bench/chains.jsonl.gz"))?;
            let mut chains = GzEncoder::new(BufWriter::new(file), Compression::default());
            writeln!(
                chains,
                "{}",
                json!({"hash": {"scheme": "engine", "block": block}})
            )?;
            Some(chains)
        }
        None => None,
    };
    while let Some(Sent { row, blocks }) = sent.recv().await {
        if let (Some(chains), Some(blocks)) = (&mut chains, blocks) {
            writeln!(
                chains,
                "{}",
                json!({"request_id": row.request_id, "blocks": blocks})
            )?;
        }
        // One write a row: a run that is cut off keeps the requests that ended.
        requests.write_all(format!("{}\n", serde_json::to_string(&row)?).as_bytes())?;
    }
    match chains {
        Some(chains) => chains.finish()?.flush(),
        None => Ok(()),
    }
}

/// Plays `trace` as `replay` says and leaves the run directory: the client's rows, the
/// scrapes of the targets from before the first request to after the last, and config.md.
pub async fn record(
    run: &Run,
    trace: Arc<Trace>,
    replay: Replay,
    form: Box<dyn RequestForm>,
) -> Result<Summary, Error> {
    // The files of a run before it would stay beside this one's: the scrapes of targets
    // this run does not have, which the check counts.
    for part in ["bench", "metrics"] {
        if run.dir.join(part).exists() {
            return Err(format!("{} holds a run already", run.dir.display()).into());
        }
        fs::create_dir_all(run.dir.join(part))?;
    }
    fs::write(
        run.dir.join("bench/command.txt"),
        format!("{}\n", run.command),
    )?;
    trace.save(&run.dir.join("bench/trace.jsonl.gz"))?;
    let mut scraper = Scraper::start(run)?;
    // The bench is from before the first scrape to after the last, so that the counters
    // of the scrapes inside it count every request.
    let start = now_ms();
    scraper.scrape().await?;
    let (stop, mut stopped) = oneshot::channel::<()>();
    let every = run.scrape_every;
    let scraping = tokio::spawn(async move {
        let mut ticks = tokio::time::interval_at(tokio::time::Instant::now() + every, every);
        // A scrape that took longer than the interval is not made up for at once.
        ticks.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                _ = ticks.tick() => scraper.scrape().await?,
                _ = &mut stopped => return Ok::<_, std::io::Error>(scraper),
            }
        }
    });
    let (sink, sent) = mpsc::unbounded_channel();
    let keeping = tokio::spawn(keep(run.dir.clone(), replay.block_tokens, sent));
    let played = replay::replay(Arc::clone(&trace), replay.clone(), form, sink).await;
    keeping.await??;
    let _ = stop.send(());
    let mut scraper = scraping.await??;
    scraper.scrape().await?;
    let end = now_ms();
    let summary = played?;

    let mut pace = match replay.pace {
        Pace::Closed { lanes } => format!("closed loop, {lanes} lanes"),
        Pace::Open => "open loop".into(),
    };
    if replay.repeat {
        pace += ", the sessions played again until the duration ends";
    }
    if let Some((least, most)) = replay.start {
        pace += &format!(
            ", each lane's first session started between {least} and {most} of it (seed {})",
            replay.seed
        );
    }
    // The warm-up requests of such a start are before the window the run's readers
    // count: the window starts with the answer to the last of them.
    let warmed = summary
        .warmed_unix_ms
        .map(|warmed| warmed.saturating_sub(start));
    let scraped = scraper.targets.iter().zip(&scraper.counts);
    let scraped =
        scraped.map(|((name, ..), (good, failed))| format!("{name} {good} ({failed} empty)"));
    let mut config = format!(
        "# {}\n\n{}\n\nRequests: {} sent, {} failed, {} turns of the trace not sent.{}\n\n\
         Trace: {} sessions, {} turns, sha256 {} (bench/trace.jsonl.gz); {} plays of a \
         session without a parent.\n\n\
         Driver: {pace}, speed-up {}, {}.\n\nScrapes every {} ms: {}.\n\n```run\n",
        run.dir
            .file_name()
            .map_or_else(String::new, |name| name.to_string_lossy().into_owned()),
        run.about.trim(),
        summary.sent,
        summary.failed,
        summary.unsent,
        summary
            .failure
            .as_ref()
            .map_or_else(String::new, |failure| format!(" First failure: {failure}")),
        trace.sessions.len(),
        trace.turns(),
        trace.digest(),
        summary.plays,
        replay.speedup,
        match (replay.stream, replay.block_tokens) {
            (true, Some(_)) => "streamed",
            (true, None) => "streamed, the requests' chains of blocks not kept",
            (false, _) => "not streamed: no time to first token",
        },
        every.as_millis(),
        scraped.collect::<Vec<_>>().join(", "),
    );
    // Whether bench/chains.jsonl.gz is there, for a reader that would look for it.
    let chains = match replay.block_tokens {
        Some(_) => "on",
        None => "off",
    };
    let times = [
        ("chains", chains.to_string()),
        ("bench_start_utc", utc(start)),
        ("bench_end_utc", utc(end)),
    ];
    let times = times.map(|(key, value)| (key.to_string(), value));
    let given = run.facts.iter().filter(|(key, _)| key != "chains");
    for (key, value) in given.chain(&times) {
        let value = match (key.as_str(), warmed) {
            ("warmup_s", Some(warmed)) => {
                let given = value.parse::<f64>().unwrap_or(0.0);
                format!("{:.3}", given + warmed as f64 / 1000.0)
            }
            _ => value.clone(),
        };
        config.push_str(&format!("{key}: {value}\n"));
    }
    fs::write(run.dir.join("config.md"), config + "```\n")?;
    Ok(summary)
}

/// `atomesh-mocker replay`: plays a trace against a router that is running, and leaves
/// the run directory.
#[derive(Debug, Args)]
pub struct ReplayArgs {
    /// The router's base URL, as http://127.0.0.1:30000.
    #[arg(long)]
    pub url: String,

    /// The trace to play, as `trace-gen` writes it.
    #[arg(long)]
    pub trace: PathBuf,

    /// The run directory to leave, as run_<scene>_<policy>.
    #[arg(long)]
    pub out: PathBuf,

    /// Lanes of the closed loop: sessions played at once, each with its sub-agents.
    #[arg(long, default_value_t = 16, conflicts_with = "open")]
    pub lanes: usize,

    /// Play an open loop instead: every session at its start offset.
    #[arg(long, default_value_t = false)]
    pub open: bool,

    /// Divides the trace's think times and start offsets.
    #[arg(long, default_value_t = 1.0)]
    pub speedup: f64,

    /// Ask for plain responses instead of streams; they have no time to first token.
    #[arg(long, default_value_t = false)]
    pub no_stream: bool,

    /// Seconds after which no further turn is sent; the whole trace without it.
    #[arg(long)]
    pub duration_secs: Option<f64>,

    /// When every session is taken, play the first again, as a new one, and so on until
    /// --duration-secs ends.
    #[arg(
        long,
        default_value_t = false,
        requires = "duration_secs",
        conflicts_with = "open"
    )]
    pub repeat: bool,

    /// Start each lane's first session within it, at a point drawn between these two
    /// shares of the session, after a warm-up request; AgentX starts between 0.25 and
    /// 0.75. --duration-secs then counts from the answers to the warm-up requests.
    #[arg(long, num_args = 2, value_names = ["LEAST", "MOST"], conflicts_with = "open")]
    pub start: Option<Vec<f64>>,

    /// The seed of what the replay draws: where the lanes start.
    #[arg(long, default_value_t = 0)]
    pub seed: u64,

    /// Seconds a request may take.
    #[arg(long, default_value_t = 600)]
    pub timeout_secs: u64,

    /// Tokens per KV block of the workers; with it bench/chains.jsonl.gz holds every
    /// request's chain of block hashes.
    #[arg(long, conflicts_with = "chat")]
    pub block_tokens: Option<usize>,

    /// Do not write bench/chains.jsonl.gz, whatever --block-tokens says: a run whose
    /// router writes decision records has the chains in them.
    #[arg(long, default_value_t = false)]
    pub no_chains: bool,

    /// Send the turns as chats of this model (/v1/chat/completions) instead of token ids
    /// (/generate): each id as a word, for workers and a router that have the tokenizer
    /// of chat.rs.
    #[arg(long, value_name = "MODEL")]
    pub chat: Option<String>,

    /// A /metrics endpoint to scrape over the run, as router=http://127.0.0.1:30000/metrics.
    #[arg(long = "scrape", value_name = "NAME=URL")]
    pub targets: Vec<String>,

    /// Milliseconds from one scrape to the next.
    #[arg(long, default_value_t = 2000)]
    pub scrape_interval_ms: u64,

    /// A key of config.md's run block, as scene=agentic. scene, policy and model are
    /// needed; backend is mocker and warmup_s 0 unless set.
    #[arg(long = "set", value_name = "KEY=VALUE")]
    pub facts: Vec<String>,
}

/// `name=value` as its two parts.
pub fn pair(text: &str) -> Result<(String, String), Error> {
    let (name, value) = text
        .split_once('=')
        .ok_or_else(|| format!("{text} is not NAME=VALUE"))?;
    Ok((name.trim().to_string(), value.trim().to_string()))
}

/// The run block's keys of `given`, with the ones a replay can default.
pub fn facts(given: Vec<(String, String)>) -> Result<Vec<(String, String)>, Error> {
    let mut facts = given;
    for (key, value) in [("backend", "mocker"), ("warmup_s", "0")] {
        if !facts.iter().any(|(given, _)| given == key) {
            facts.push((key.into(), value.into()));
        }
    }
    let bench = |key: &&str| !key.starts_with("bench_");
    let missing = |key: &&str| {
        !facts
            .iter()
            .any(|(given, value)| given == key && !value.is_empty())
    };
    let missing: Vec<&str> = REQUIRED.into_iter().filter(bench).filter(missing).collect();
    match missing.is_empty() {
        true => Ok(facts),
        false => Err(format!("the run block needs {}", missing.join(", ")).into()),
    }
}

pub async fn command(args: ReplayArgs) -> Result<(), Error> {
    raise_open_files();
    let trace = Arc::new(Trace::load(&args.trace)?);
    let run = Run {
        dir: args.out,
        facts: facts(
            args.facts
                .iter()
                .map(|fact| pair(fact))
                .collect::<Result<_, _>>()?,
        )?,
        about: format!("A replay of {} against {}.", args.trace.display(), args.url),
        command: std::env::args().collect::<Vec<_>>().join(" "),
        targets: args
            .targets
            .iter()
            .map(|target| pair(target))
            .collect::<Result<_, _>>()?,
        scrape_every: Duration::from_millis(args.scrape_interval_ms.max(1)),
    };
    let replay = Replay {
        url: args.url,
        pace: match args.open {
            true => Pace::Open,
            false => Pace::Closed { lanes: args.lanes },
        },
        speedup: args.speedup,
        stream: !args.no_stream,
        duration: args.duration_secs.map(Duration::from_secs_f64),
        timeout: Duration::from_secs(args.timeout_secs),
        block_tokens: args.block_tokens.filter(|_| !args.no_chains),
        repeat: args.repeat,
        start: args.start.map(|range| (range[0], range[1])),
        seed: args.seed,
    };
    let form: Box<dyn RequestForm> = match args.chat {
        Some(model) => Box::new(Chat { model }),
        None => Box::new(Generate),
    };
    let summary = record(&run, trace, replay, form).await?;
    println!("run={} {}", run.dir.display(), summary.line());
    match summary.failure {
        Some(failure) => Err(format!(
            "{} of {} requests failed, the first {failure}",
            summary.failed, summary.sent
        )
        .into()),
        None => Ok(()),
    }
}

/// What a run directory holds, once [`check`] found it whole.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Checked {
    pub requests: usize,
    /// Requests answered with status 200.
    pub answered: usize,
    pub sessions: usize,
    /// Scrapes with metrics and scrapes without, by target.
    pub scrapes: Vec<(String, usize, usize)>,
    /// The routing decisions in the router's log, when the run has one, that name the
    /// request they are of: `Selected worker` lines in a span with a `request_id`.
    pub route_lines: Option<usize>,
}

fn gunzip(path: &Path) -> Result<String, String> {
    let mut text = String::new();
    let file = File::open(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let read = MultiGzDecoder::new(file).read_to_string(&mut text);
    read.map(|_| text)
        .map_err(|error| format!("{}: {error}", path.display()))
}

/// Checks a run directory against what its readers rely on, and returns what it holds or
/// everything that is wrong with it.
pub fn check(dir: &Path) -> Result<Checked, Vec<String>> {
    let mut wrong = Vec::new();
    let mut checked = Checked::default();
    // config.md: the run block, its keys and its times.
    let config = fs::read_to_string(dir.join("config.md")).unwrap_or_default();
    let block = config
        .split("\n```run\n")
        .nth(1)
        .and_then(|rest| rest.split("\n```").next());
    let pairs = block
        .unwrap_or_default()
        .lines()
        .filter_map(|line| line.split_once(':'));
    let facts: HashMap<&str, &str> = pairs
        .map(|(key, value)| (key.trim(), value.trim()))
        .collect();
    if block.is_none() {
        wrong.push("config.md: no fenced run block".to_string());
    }
    for key in REQUIRED {
        if facts.get(key).is_none_or(|value| value.is_empty()) {
            wrong.push(format!("config.md: the run block lacks {key}"));
        }
    }
    let time = |key: &str| facts.get(key).and_then(|utc| unix_ms(utc));
    let warmup = facts
        .get("warmup_s")
        .and_then(|warmup| warmup.parse::<f64>().ok());
    let window = match (time("bench_start_utc"), time("bench_end_utc"), warmup) {
        (Some(start), Some(end), Some(warmup)) if start as f64 + warmup * 1000.0 < end as f64 => {
            (start, end)
        }
        _ => {
            wrong.push("config.md: bench start plus warm-up is not a time before bench end".into());
            (0, u64::MAX)
        }
    };
    let inside = |at: u64| (window.0..=window.1).contains(&at);

    // bench/: the client's rows, and what was played.
    let rows = fs::read_to_string(dir.join("bench/requests.jsonl"));
    if rows.is_err() {
        wrong.push("bench/requests.jsonl is missing".into());
    }
    let (mut ids, mut turns) = (HashSet::new(), HashMap::<String, Vec<u64>>::new());
    for (number, line) in rows.unwrap_or_default().lines().enumerate() {
        let at = format!("bench/requests.jsonl:{}", number + 1);
        let row: Value = serde_json::from_str(line).unwrap_or(Value::Null);
        let text = |key: &str| row.get(key).and_then(Value::as_str);
        let whole = |key: &str| row.get(key).and_then(Value::as_u64);
        let typed = |key: &str, right: fn(&Value) -> bool| row.get(key).is_none_or(right);
        let (Some(id), Some(session), Some(turn), Some(start), Some(status)) = (
            text("request_id"),
            text("session"),
            whole("turn"),
            whole("t_start_ms"),
            whole("status"),
        ) else {
            wrong.push(format!(
                "{at}: not a row with request_id, session, turn, t_start_ms and status"
            ));
            continue;
        };
        let times = ["ttft_ms", "e2e_ms"]
            .iter()
            .all(|key| typed(key, Value::is_number));
        let counts = ["prompt_tokens", "cached_tokens", "output_tokens"];
        if !times
            || !counts.iter().all(|key| typed(key, Value::is_u64))
            || !typed("parent_session", Value::is_string)
        {
            wrong.push(format!(
                "{at}: a time is not a number, a count not an integer or a parent not a name"
            ));
        }
        if status == 200 && (row.get("e2e_ms").is_none() || row.get("prompt_tokens").is_none()) {
            wrong.push(format!(
                "{at}: answered, but without e2e_ms or prompt_tokens"
            ));
        }
        if !ids.insert(id.to_string()) {
            wrong.push(format!("{at}: request_id {id} is not unique"));
        }
        if !inside(start) {
            wrong.push(format!("{at}: sent outside the bench"));
        }
        turns.entry(session.to_string()).or_default().push(turn);
        checked.requests += 1;
        checked.answered += usize::from(status == 200);
    }
    for (session, mut turns) in turns {
        // A session's turns follow each other; a lane that starts within its session has
        // not sent the first ones.
        turns.sort_unstable();
        if turns.windows(2).any(|pair| pair[1] != pair[0] + 1) {
            wrong.push(format!(
                "bench/requests.jsonl: session {session} has turns {turns:?}"
            ));
        }
        checked.sessions += 1;
    }
    // The chains, where the run block says whether the run has them: of every request,
    // or not there.
    let chains = dir.join("bench/chains.jsonl.gz");
    match facts.get("chains").copied() {
        None => {}
        Some("off") if !chains.exists() => {}
        Some("off") => wrong.push("bench/chains.jsonl.gz: the run block says chains: off".into()),
        Some("on") => match gunzip(&chains) {
            Err(error) => wrong.push(error),
            Ok(rows) => {
                let mut rows = rows.lines().map(|row| serde_json::from_str(row).ok());
                let first: Option<Value> = rows.next().flatten();
                if first.is_none_or(|first| !first["hash"]["block"].is_u64()) {
                    wrong.push("bench/chains.jsonl.gz: no first row with the block size".into());
                }
                let chained = |row: Option<Value>| {
                    let row = row.filter(|row| row["blocks"]["append"].is_array())?;
                    Some(row["request_id"].as_str()?.to_string())
                };
                let chained: Vec<Option<String>> = rows.map(chained).collect();
                let named: HashSet<&String> = chained.iter().flatten().collect();
                let without = ids.iter().filter(|id| !named.contains(id)).count();
                if named.len() != chained.len() || without > 0 {
                    wrong.push(format!(
                        "bench/chains.jsonl.gz: {} rows are not a request's chain, and {without} \
                         requests have none",
                        chained.len() - named.len()
                    ));
                }
            }
        },
        Some(other) => wrong.push(format!("config.md: chains is on or off, not {other}")),
    }
    if let Err(error) = Trace::load(&dir.join("bench/trace.jsonl.gz")) {
        wrong.push(format!("bench/trace.jsonl.gz: {error}"));
    }
    if !dir.join("bench/command.txt").is_file() {
        wrong.push("bench/command.txt is missing".into());
    }

    // metrics/: stamped scrapes inside the bench, the router's with its series.
    let files = fs::read_dir(dir.join("metrics"))
        .into_iter()
        .flatten()
        .flatten();
    let mut files: Vec<PathBuf> = files.map(|file| file.path()).collect();
    files.sort();
    let mut routers = 0;
    for path in files {
        let name = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let Some(target) = name.strip_suffix(".prom.gz") else {
            wrong.push(format!("metrics/{name}: not a <name>.prom.gz"));
            continue;
        };
        let text = gunzip(&path).unwrap_or_else(|error| {
            wrong.push(error);
            String::new()
        });
        let (mut good, mut empty, mut last) = (0, 0, 0);
        for scrape in text.split("# scrape_ts_ms ").skip(1) {
            let (stamp, metrics) = scrape.split_once('\n').unwrap_or((scrape, ""));
            match stamp.trim().parse::<u64>() {
                Ok(stamp) if stamp >= last && inside(stamp) => last = stamp,
                _ => wrong.push(format!(
                    "metrics/{name}: scrape at {stamp} is out of order or outside the bench"
                )),
            }
            match metrics.trim().is_empty() {
                true => empty += 1,
                false => good += 1,
            }
        }
        if !text.starts_with("# scrape_ts_ms ") || good + empty < 2 {
            wrong.push(format!(
                "metrics/{name}: fewer than two scrapes, each after its scrape_ts_ms line"
            ));
        }
        let router = text.lines().any(|line| line.starts_with("mesh_"));
        if router && good < 2 {
            wrong.push(format!(
                "metrics/{name}: the router's metrics came with fewer than two scrapes"
            ));
        }
        routers += usize::from(router);
        checked.scrapes.push((target.to_string(), good, empty));
    }
    if routers != 1 {
        wrong.push(format!(
            "metrics/: {routers} files with the router's mesh_ series, not one"
        ));
    }
    let log = fs::read_to_string(dir.join("router/route.log"));
    if let Ok(log) = log.or_else(|_| gunzip(&dir.join("router/route.log.gz"))) {
        // The log is coloured: a line up to its decision, without the escape sequences.
        let named = |line: &&str| {
            let span = line.split("Selected worker").next().unwrap_or_default();
            let mut parts = span.split('\u{1b}');
            let mut plain = parts.next().unwrap_or_default().to_string();
            for part in parts {
                plain.push_str(part.split_once('m').map_or("", |(_, text)| text));
            }
            plain.contains("request_id=\"")
        };
        let decisions = log.lines().filter(|line| line.contains("Selected worker"));
        checked.route_lines = Some(decisions.filter(named).count());
    }
    match wrong.is_empty() {
        true => Ok(checked),
        false => Err(wrong),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Times are written as ISO 8601 in UTC and read back to the millisecond.
    #[test]
    fn a_time_is_written_as_iso_8601_in_utc() {
        let times = [
            (0, "1970-01-01T00:00:00.000Z"),
            (951_782_400_000, "2000-02-29T00:00:00.000Z"),
            (1_795_939_832_373, "2026-11-29T08:10:32.373Z"),
            (4_102_444_799_999, "2099-12-31T23:59:59.999Z"),
        ];
        for (ms, written) in times {
            assert_eq!(utc(ms), written);
            assert_eq!(unix_ms(written), Some(ms));
        }
        for other in ["2026-11-29 08:10:32.373Z", "2026-11-29T08:10:32Z", ""] {
            assert_eq!(unix_ms(other), None, "{other}");
        }
    }
}
