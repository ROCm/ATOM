// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! A scenario: virtual workers, the router in front of them and a trace played against
//! it, once for each policy the scenario names, each run leaving its run directory. It
//! is what a nightly gate and the comparison of two policies on one trace run.
//!
//! A run starts the workers and the router as processes of their own, with the real
//! binaries, waits until the router has every unit and follows its KV events, plays the
//! trace while it scrapes the router and the workers, and stops what it started. It
//! fails, and says why, when a process ends before the run does or a request is not
//! answered: a run that lost requests is not one to compare.

use std::{
    fs::{self, File},
    io::Write,
    net::TcpListener,
    path::{Path, PathBuf},
    process::Stdio,
    sync::Arc,
    time::{Duration, Instant},
};

use clap::Args;
use flate2::{write::GzEncoder, Compression};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use tokio::{
    process::{Child, Command},
    signal::unix::{signal, SignalKind},
};

use crate::{
    chat::{words, write_tokenizer, Chat},
    replay::{Generate, Pace, Replay, RequestForm, Summary},
    run_dir::{check, facts, raise_open_files, record, Run},
    trace::{splitmix64, Trace},
    trace_gen::{generate, Params},
    MockCase,
};

type Error = Box<dyn std::error::Error + Send + Sync>;

/// A scenario file.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scenario {
    /// The name of the scene: a run is `run_<scene>_<policy>`.
    pub scene: String,
    #[serde(default)]
    pub workers: Workers,
    pub router: Router,
    pub workload: Workload,
    #[serde(default)]
    pub driver: Driver,
}

/// The virtual workers: what `atomesh-mocker virtual-workers` is started with.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Workers {
    /// Workers, each a process's worth of DP ranks.
    pub count: usize,
    /// DP ranks of each worker: the units the router places requests on.
    pub dp_size: usize,
    /// Decode workers. With them the run is of P/D pairs: `count` are the prefill
    /// workers, the router is started with `--pd-disaggregation`, and the turns are
    /// chats.
    pub decode: usize,
    /// The engine the workers stand for: `sglang`, or `vllm` or `atom` for P/D pairs.
    pub backend: String,
    /// The fixture whose model the workers serve at `/generate`; without it, the one of
    /// `fixtures/http_regular_generate.json`.
    pub fixture: Option<PathBuf>,
    pub block_tokens: usize,
    /// Blocks a unit's device tier holds; 0 holds every block.
    pub kv_capacity_blocks: usize,
    /// Blocks the lower tier of a worker holds; 0 for none.
    pub lower_capacity_blocks: usize,
    pub shared_group: bool,
    /// Whether the units publish their KV events.
    pub kv_events: bool,
    pub kv_event_delay_ms: u64,
    pub kv_event_drop_rate: f64,
    pub kv_event_seed: u64,
    /// The calibration table of the service-time model; without it a request takes no
    /// time.
    pub service_calibration: Option<PathBuf>,
    pub max_num_seqs: usize,
    pub max_num_batched_tokens: usize,
    pub parallelism: String,
    /// Further flags of `virtual-workers`.
    pub args: Vec<String>,
}

impl Default for Workers {
    fn default() -> Self {
        Self {
            count: 2,
            dp_size: 1,
            decode: 0,
            backend: "sglang".into(),
            fixture: None,
            block_tokens: 16,
            kv_capacity_blocks: 0,
            lower_capacity_blocks: 0,
            shared_group: false,
            kv_events: true,
            kv_event_delay_ms: 0,
            kv_event_drop_rate: 0.0,
            kv_event_seed: 0,
            service_calibration: None,
            max_num_seqs: 8,
            max_num_batched_tokens: 2048,
            parallelism: "virtual".into(),
            args: Vec::new(),
        }
    }
}

/// The router: what `atomesh launch` is started with.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Router {
    /// Flags of every run.
    #[serde(default)]
    pub args: Vec<String>,
    /// The runs: each a name and the flags that make its policy.
    pub policies: Vec<Policy>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Policy {
    pub name: String,
    pub args: Vec<String>,
}

/// What is played: a trace file, or a preset of the generator with its changes.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged, deny_unknown_fields)]
pub enum Workload {
    Trace {
        trace: PathBuf,
    },
    Preset {
        preset: String,
        #[serde(default)]
        set: Map<String, Value>,
    },
}

/// How the trace is played.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Driver {
    /// Lanes of the closed loop; 0 plays an open loop.
    pub lanes: usize,
    pub speedup: f64,
    /// Divide the workers' times by the speed-up too: the times of the calibration table
    /// and the delay of the KV events. The run is then the trace's workload in less
    /// time, not its sessions at a higher rate.
    pub scale_service: bool,
    pub stream: bool,
    /// Send the turns as chats (`/v1/chat/completions`) instead of token ids
    /// (`/generate`); P/D pairs are sent chats either way.
    pub chat: bool,
    /// Keep each request's chain of block hashes, in bench/chains.jsonl.gz. A run whose
    /// router writes decision records has them there; a chat has none either way.
    pub chains: bool,
    /// Seconds after which no further turn is sent; 0 plays the whole trace.
    pub duration_s: f64,
    /// When every session is taken, the lanes play the first again, as a new one, and so
    /// on for `duration_s`.
    pub repeat: bool,
    /// Each lane's first session starts within it, at a point drawn between these two
    /// shares of the session, after a warm-up request.
    pub start: Option<[f64; 2]>,
    /// The seed of what the replay draws: where the lanes start.
    pub seed: u64,
    /// Seconds from the bench's start that its readers leave out; with a `start`, from
    /// the answers to the warm-up requests.
    pub warmup_s: f64,
    pub scrape_interval_ms: u64,
    pub timeout_s: u64,
}

impl Default for Driver {
    fn default() -> Self {
        Self {
            lanes: 16,
            speedup: 1.0,
            scale_service: false,
            stream: true,
            chat: false,
            chains: true,
            duration_s: 0.0,
            repeat: false,
            start: None,
            seed: 0,
            warmup_s: 0.0,
            scrape_interval_ms: 2000,
            timeout_s: 600,
        }
    }
}

/// A process the run started, with its output in a file.
struct Process {
    name: &'static str,
    child: Child,
    log: PathBuf,
}

impl Process {
    /// Starts `program` with its output in `log`. The process ends with this one, also
    /// when this one is killed.
    fn start(
        name: &'static str,
        program: &Path,
        args: &[String],
        log: PathBuf,
    ) -> Result<Self, Error> {
        let output = File::create(&log)?;
        let mut command = Command::new(program);
        command
            .args(args)
            .stdin(Stdio::null())
            .stdout(output.try_clone()?)
            .stderr(output);
        command.kill_on_drop(true);
        if std::env::var_os("RUST_LOG").is_none() {
            // Of the router's log, the routing decisions, each in the span of its
            // request, which names the request's id, and what went wrong. The workers
            // get the variable too and do not read it.
            command.env("RUST_LOG", ROUTER_LOG);
        }
        #[cfg(target_os = "linux")]
        // SAFETY: prctl is async-signal-safe and touches nothing of the parent.
        unsafe {
            command.pre_exec(|| {
                libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL);
                Ok(())
            });
        }
        let started = |error| format!("{name}: {} did not start: {error}", program.display());
        let child = command.spawn().map_err(started)?;
        Ok(Self { name, child, log })
    }

    /// The end of the process's log.
    fn said(&self) -> String {
        let log = fs::read_to_string(&self.log).unwrap_or_default();
        let lines: Vec<&str> = log.lines().rev().take(8).collect();
        lines.into_iter().rev().collect::<Vec<_>>().join("\n")
    }

    /// Why the process is no longer running, if it is not.
    fn ended(&mut self) -> Option<String> {
        let status = self.child.try_wait().ok()??;
        Some(format!(
            "{} ended before the run did ({status}):\n{}",
            self.name,
            self.said()
        ))
    }

    /// Asks the process to end, and kills it if it has not within ten seconds.
    async fn stop(mut self) {
        if let Some(pid) = self.child.id() {
            // SAFETY: a signal to a child this process started and has not reaped.
            unsafe { libc::kill(pid as libc::pid_t, libc::SIGTERM) };
        }
        let ended = tokio::time::timeout(Duration::from_secs(10), self.child.wait()).await;
        if ended.is_err() {
            let _ = self.child.kill().await;
        }
    }
}

/// What the router logs when the runner's own environment does not say.
const ROUTER_LOG: &str = "mesh=warn,mesh::route=info,mesh::middleware=info";

/// In a router flag of a scenario: the run directory of the policy the router is started for.
const RUN_DIR: &str = "{run_dir}";

/// The seed of the block each unit is given before the trace starts.
const PRIMER: u64 = 0x7072_696d_6572_0000;

/// `count` ports in a row that nothing listens on, from a random start between 20000 and
/// the ports the system gives out itself, as to the units' KV event sockets.
fn free_ports(count: u16) -> Result<u16, Error> {
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?;
    let mut state = now.as_nanos() as u64 ^ (u64::from(std::process::id()) << 32);
    for _ in 0..200 {
        let first = 20_000 + (splitmix64(&mut state) % 12_000) as u16;
        let free = |port: u16| TcpListener::bind(("127.0.0.1", port)).is_ok();
        if (first..first + count).all(free) {
            return Ok(first);
        }
    }
    Err(format!("no {count} free ports in a row").into())
}

/// Waits until `ready` holds for what `url` answers, while `processes` run.
async fn wait_for(
    http: &reqwest::Client,
    url: &str,
    what: &str,
    processes: &mut [Process],
    ready: impl Fn(&Value) -> bool,
) -> Result<Value, Error> {
    let deadline = Instant::now() + Duration::from_secs(60);
    let mut last = String::from("no answer");
    while Instant::now() < deadline {
        if let Some(ended) = processes.iter_mut().find_map(Process::ended) {
            return Err(ended.into());
        }
        if let Ok(response) = http.get(url).send().await {
            let status = response.status();
            let text = response.text().await.unwrap_or_default();
            let answer = serde_json::from_str(&text).unwrap_or(Value::Null);
            if status.is_success() && ready(&answer) {
                return Ok(answer);
            }
            // Of the router's KV event sources, what the wait is for; else the answer.
            let source = |source: &Value| {
                let (unit, trust) = (source["worker"].as_str()?, source["trust"].as_str()?);
                let rank = &source["dp_rank"];
                Some(format!("{unit}@{rank} {trust} seq {}", source["last_seq"]))
            };
            let sources = answer.as_array().filter(|sources| !sources.is_empty());
            let sources =
                sources.and_then(|all| all.iter().map(source).collect::<Option<Vec<_>>>());
            let said =
                sources.map_or_else(|| text.chars().take(300).collect(), |all| all.join("; "));
            last = format!("{status}: {said}");
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    Err(format!("{what}: not within 60 s; {url} last answered {last}").into())
}

/// The calibration table `text` with its times divided by `speedup`: every key that
/// names milliseconds, a number or the `[tokens, ms]` points of a step.
fn scaled_table(text: &str, speedup: f64) -> Result<String, Error> {
    let mut table: Value = serde_json::from_str(text)?;
    let times = table
        .as_object_mut()
        .ok_or("a calibration table is an object")?;
    let scaled = |ms: &Value| ms.as_f64().map(|ms| json!(ms / speedup));
    let point = |point: &Value| Some(json!([point.get(0)?.as_u64()?, scaled(point.get(1)?)?]));
    for (key, value) in times.iter_mut().filter(|(key, _)| key.contains("_ms")) {
        let divided = match &*value {
            Value::Array(points) => points
                .iter()
                .map(point)
                .collect::<Option<Vec<_>>>()
                .map(Value::Array),
            ms => scaled(ms),
        };
        let odd =
            || format!("{key} of the calibration table is no time and no list of [tokens, ms]");
        *value = divided.ok_or_else(odd)?;
    }
    Ok(serde_json::to_string_pretty(&table)?)
}

/// The first value of flag `name` among `args`.
fn flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    let at = args.iter().position(|arg| arg == name)?;
    Some(args.get(at + 1).map_or("", String::as_str))
}

impl Scenario {
    /// Reads a scenario file; the paths in it are relative to its directory.
    pub fn load(path: &Path) -> Result<Self, Error> {
        let named = |error: String| format!("{}: {error}", path.display());
        let text = fs::read_to_string(path).map_err(|error| named(error.to_string()))?;
        let mut scenario: Self =
            serde_json::from_str(&text).map_err(|error| named(error.to_string()))?;
        let base = path.parent().unwrap_or(Path::new("."));
        let based = |path: &mut PathBuf| *path = base.join(&*path);
        let workers = &mut scenario.workers;
        let files = [
            workers.fixture.as_mut(),
            workers.service_calibration.as_mut(),
        ];
        files.into_iter().flatten().for_each(based);
        if let Workload::Trace { trace } = &mut scenario.workload {
            based(trace);
        }
        let named_runs = !scenario.router.policies.is_empty()
            && scenario
                .router
                .policies
                .iter()
                .all(|policy| !policy.name.is_empty());
        let workers = &scenario.workers;
        if !named_runs || workers.count == 0 || workers.dp_size == 0 || scenario.scene.is_empty() {
            let needs = "a scenario has a scene, workers with DP ranks, and policies with names";
            return Err(named(needs.into()).into());
        }
        let paired = ["vllm", "atom"].contains(&workers.backend.as_str());
        if (workers.decode > 0) != paired || !(paired || workers.backend == "sglang") {
            let needs = "P/D pairs have decode workers and the backend vllm or atom";
            return Err(named(needs.into()).into());
        }
        scenario.driver.chat |= paired;
        let driver = &scenario.driver;
        let closed = driver.lanes > 0;
        if (driver.repeat && !(closed && driver.duration_s > 0.0))
            || (driver.start.is_some() && !closed)
        {
            let needs = "a driver that repeats the trace, or starts within its sessions, has \
                         lanes, and to repeat a duration";
            return Err(named(needs.into()).into());
        }
        Ok(scenario)
    }

    /// The trace the scenario plays.
    pub fn trace(&self) -> Result<Trace, Error> {
        match &self.workload {
            Workload::Trace { trace } => Trace::load(trace),
            Workload::Preset { preset, set } => {
                let params = Params::preset(preset).ok_or_else(|| format!("no preset {preset}"))?;
                generate(&params.with(set)?)
            }
        }
    }

    /// The flags of `virtual-workers` for `count` workers from `port` on that serve
    /// `fixture`: as the prefill or the decode servers of P/D pairs with a `role`, with
    /// the `tokenizer` the chats are rendered with, and timed by `table`.
    fn worker_args(
        &self,
        port: u16,
        count: usize,
        role: Option<&str>,
        fixture: &Path,
        tokenizer: Option<&Path>,
        table: Option<&Path>,
    ) -> Vec<String> {
        let workers = &self.workers;
        // With `scale_service` the events are as late as the trace's workload has them,
        // in the run's time.
        let delay = match self.driver.scale_service {
            true => (workers.kv_event_delay_ms as f64 / self.driver.speedup).round() as u64,
            false => workers.kv_event_delay_ms,
        };
        let mut args: Vec<String> = ["virtual-workers", "--ip", "127.0.0.1", "--cache-model"]
            .map(String::from)
            .to_vec();
        let mut flag = |name: &str, value: String| args.extend([name.to_string(), value]);
        flag("--base-port", port.to_string());
        flag("--workers", count.to_string());
        flag("--dp-size", workers.dp_size.to_string());
        flag("--block-tokens", workers.block_tokens.to_string());
        flag(
            "--kv-capacity-blocks",
            workers.kv_capacity_blocks.to_string(),
        );
        flag(
            "--lower-capacity-blocks",
            workers.lower_capacity_blocks.to_string(),
        );
        if workers.kv_events {
            flag("--kv-event-delay-ms", delay.to_string());
            flag(
                "--kv-event-drop-rate",
                workers.kv_event_drop_rate.to_string(),
            );
            flag("--kv-event-seed", workers.kv_event_seed.to_string());
        }
        if let Some(table) = table {
            flag("--service-calibration", table.display().to_string());
            flag("--max-num-seqs", workers.max_num_seqs.to_string());
            flag(
                "--max-num-batched-tokens",
                workers.max_num_batched_tokens.to_string(),
            );
            flag("--parallelism", workers.parallelism.clone());
        }
        if let Some(tokenizer) = tokenizer {
            flag("--tokenizer-path", tokenizer.display().to_string());
        }
        if let Some(role) = role {
            flag("--backend", workers.backend.clone());
            flag("--pd-role", role.to_string());
        }
        let switches = [
            ("--kv-events", workers.kv_events),
            ("--shared-group", workers.shared_group),
        ];
        let on = switches.iter().filter(|(_, on)| *on);
        args.extend(on.map(|(name, _)| name.to_string()));
        args.extend(workers.args.iter().cloned());
        args.push(fixture.display().to_string());
        args
    }

    /// The flags of `atomesh launch` for `policy` over the workers at `urls`, and as P/D
    /// pairs with those at `decode`: the run's own, unless the scenario gives the flag,
    /// then the scenario's, with [`RUN_DIR`] in them standing for the run directory `dir`.
    fn router_args(
        &self,
        policy: &Policy,
        port: u16,
        urls: &[String],
        decode: &[String],
        dir: &Path,
    ) -> Vec<String> {
        // `{run_dir}` in a flag of the scenario is the run directory of this policy: where a
        // router writes what belongs to the run.
        let run_dir = dir.display().to_string();
        let given: Vec<String> = (self.router.args.iter().chain(&policy.args))
            .map(|arg| arg.replace(RUN_DIR, &run_dir))
            .collect();
        let mut args: Vec<String> = ["launch", "--host", "127.0.0.1", "--prometheus-host"]
            .map(String::from)
            .to_vec();
        args.extend(["127.0.0.1".to_string(), "--port".into(), port.to_string()]);
        args.extend(["--prometheus-port".to_string(), (port + 1).to_string()]);
        if decode.is_empty() {
            args.push("--worker-urls".into());
            args.extend(urls.iter().cloned());
        } else {
            // A prefill server is named with the port the router asks for its engine ids:
            // a virtual worker answers on its own.
            args.extend(["--backend".to_string(), self.workers.backend.clone()]);
            args.push("--pd-disaggregation".into());
            for url in urls {
                let own = url.rsplit(':').next().unwrap_or_default().to_string();
                args.extend(["--prefill".to_string(), url.clone(), own]);
            }
            for url in decode {
                args.extend(["--decode".to_string(), url.clone()]);
            }
        }
        let defaults = [
            ("--worker-startup-timeout-secs", "30"),
            ("--worker-startup-check-interval", "1"),
            ("--shutdown-grace-period-secs", "5"),
            ("--route-log-sample-rate", "1.0"),
        ];
        for (name, value) in defaults {
            if flag(&given, name).is_none() {
                args.extend([name.to_string(), value.to_string()]);
            }
        }
        if self.workers.dp_size > 1 && !given.iter().any(|arg| arg == "--dp-aware") {
            args.push("--dp-aware".into());
        }
        args.extend(given);
        args
    }

    /// What the run block says of the deployment, with the units as the router names
    /// them.
    fn facts(
        &self,
        policy: &Policy,
        model: &str,
        urls: &[String],
    ) -> Result<Vec<(String, String)>, Error> {
        let workers = &self.workers;
        let ranks = |url: &String| {
            let ranked = (0..workers.dp_size).map(|rank| format!("{url}@{rank}"));
            match workers.dp_size {
                1 => vec![url.clone()],
                _ => ranked.collect(),
            }
        };
        let units: Vec<String> = urls.iter().flat_map(ranks).collect();
        let blocks = |blocks: usize| match blocks {
            0 => "unbounded".to_string(),
            blocks => blocks.to_string(),
        };
        let mut given = vec![
            ("scene", self.scene.clone()),
            ("policy", policy.name.clone()),
            ("backend", "mocker".into()),
            ("model", model.into()),
            ("warmup_s", self.driver.warmup_s.to_string()),
            ("units", units.join(" ")),
            ("kv_capacity_blocks", blocks(workers.kv_capacity_blocks)),
            ("block_tokens", workers.block_tokens.to_string()),
            ("speedup", self.driver.speedup.to_string()),
        ];
        if self.driver.scale_service {
            given.push(("scale_service", "true".into()));
        }
        if workers.service_calibration.is_some() {
            given.push(("max_num_seqs", workers.max_num_seqs.to_string()));
        }
        if workers.shared_group && workers.dp_size > 1 {
            let groups = urls.iter().map(|url| ranks(url).join("+"));
            given.push(("share_groups", groups.collect::<Vec<_>>().join(" ")));
        }
        // A worker's lower tier is one for its ranks: the run block can say so for one
        // worker, or for workers of one rank.
        match (
            workers.lower_capacity_blocks,
            workers.count,
            workers.dp_size,
        ) {
            (0, ..) => {}
            (blocks, 1, _) => given.push(("lower_tier_blocks", format!("{blocks} shared"))),
            (blocks, _, 1) => given.push(("lower_tier_blocks", blocks.to_string())),
            (blocks, ..) => given.push((
                "notes",
                format!("each worker's DP ranks share a lower tier of {blocks} blocks"),
            )),
        }
        facts(
            given
                .into_iter()
                .map(|(key, value)| (key.to_string(), value))
                .collect(),
        )
    }

    /// Runs `policy` on `trace` and leaves `run_<scene>_<policy>` under `out`.
    pub async fn run(
        &self,
        policy: &Policy,
        trace: Arc<Trace>,
        out: &Path,
        bins: &Bins,
    ) -> Result<Summary, Error> {
        let dir = out.join(format!("run_{}_{}", self.scene, policy.name));
        if fs::read_dir(&dir).is_ok_and(|mut entries| entries.next().is_some()) {
            return Err(format!("{} is there already", dir.display()).into());
        }
        for part in ["router", "logs"] {
            fs::create_dir_all(dir.join(part))?;
        }
        // Without a fixture of the scenario's, the workers serve the one built in for the
        // requests of the run: token ids, chats, or chats as P/D pairs.
        let (pairs, chat) = (self.workers.decode > 0, self.driver.chat);
        let built_in = match (pairs, chat) {
            (true, _) => include_str!("fixtures/http_pd_chat.json"),
            (false, true) => include_str!("fixtures/http_regular_chat.json"),
            (false, false) => include_str!("fixtures/http_regular_generate.json"),
        };
        let given = self.workers.fixture.clone();
        let fixture = given.unwrap_or_else(|| dir.join("logs/fixture.json"));
        if self.workers.fixture.is_none() {
            fs::write(&fixture, built_in)?;
        }
        let read = |error| format!("{}: {error}", fixture.display());
        let case = MockCase::from_fixture(&fixture).map_err(read)?;
        // Chats are in the words of the trace's ids: the tokenizer that has them.
        let tokenizer = match chat {
            true => Some(write_tokenizer(
                &dir.join("logs/tokenizer"),
                trace.header.vocab,
            )?),
            false => None,
        };
        // The table the workers are timed by: the scenario's, or with `scale_service`
        // that table with its times divided by the speed-up.
        let table = match (&self.workers.service_calibration, self.driver.scale_service) {
            (Some(table), true) => {
                let read = |error| format!("{}: {error}", table.display());
                let scaled = scaled_table(
                    &fs::read_to_string(table).map_err(read)?,
                    self.driver.speedup,
                );
                let scaled = scaled.map_err(|error| format!("{}: {error}", table.display()))?;
                let path = dir.join("logs/service_calibration.json");
                fs::write(&path, scaled)?;
                Some(path)
            }
            (table, _) => table.clone(),
        };
        let table = table.as_deref();
        let (count, decode) = (self.workers.count, self.workers.decode);
        let port = free_ports(u16::try_from(count + decode + 2)?)?;
        let url = |worker: usize| format!("http://127.0.0.1:{}", port as usize + 2 + worker);
        let urls: Vec<String> = (0..count).map(url).collect();
        let decode_urls: Vec<String> = (count..count + decode).map(url).collect();
        let router_url = format!("http://127.0.0.1:{port}");
        let role = |role: &'static str| pairs.then_some(role);
        let tokenizer = tokenizer.as_deref();
        let mut started = vec![(
            "the virtual workers",
            "virtual-workers",
            self.worker_args(port + 2, count, role("prefill"), &fixture, tokenizer, table),
        )];
        if pairs {
            let first = port + 2 + u16::try_from(count)?;
            let args = self.worker_args(first, decode, role("decode"), &fixture, tokenizer, table);
            started.push(("the decode workers", "decode-workers", args));
        }
        let router_args = self.router_args(policy, port, &urls, &decode_urls, &dir);
        let mut command = String::new();
        let mut processes = Vec::new();
        for (name, log, args) in started {
            command += &format!("{} {}\n", bins.mocker.display(), args.join(" "));
            let log = dir.join(format!("logs/{log}.log"));
            processes.push(Process::start(name, &bins.mocker, &args, log)?);
        }
        command += &format!("{} {}\n", bins.atomesh.display(), router_args.join(" "));
        command += &std::env::args().collect::<Vec<_>>().join(" ");
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(30))
            .build()?;
        for url in urls.iter().chain(&decode_urls) {
            let health = format!("{url}/health");
            wait_for(&http, &health, "a worker's start", &mut processes, |_| true).await?;
        }
        let log = dir.join("router/route.log");
        processes.push(Process::start(
            "the router",
            &bins.atomesh,
            &router_args,
            log,
        )?);
        let fleet = Fleet {
            dir: &dir,
            policy,
            model: &case.model,
            router: &router_url,
            urls: &urls,
            decode: &decode_urls,
            command,
        };
        let played = self.play(fleet, trace, &mut processes);
        let mut terminated = signal(SignalKind::terminate())?;
        let played = tokio::select! {
            played = played => played,
            _ = tokio::signal::ctrl_c() => Err("interrupted".into()),
            _ = terminated.recv() => Err("terminated".into()),
        };
        drop(http);
        // The router first, then the workers it talks to.
        while let Some(process) = processes.pop() {
            process.stop().await;
        }
        // The router's log: its routing decisions, a line a request, and what went wrong.
        let log = dir.join("router/route.log");
        let packed = File::create(dir.join("router/route.log.gz"))?;
        let mut packed = GzEncoder::new(packed, Compression::default());
        std::io::copy(&mut File::open(&log)?, &mut packed)?;
        packed.finish()?.flush()?;
        fs::remove_file(log)?;
        let summary = played?;
        if let Some(failure) = &summary.failure {
            let failed = format!(
                "{}: {} of {} requests failed, the first {failure}",
                dir.display(),
                summary.failed,
                summary.sent
            );
            return Err(failed.into());
        }
        // A run its readers cannot rely on is no run either.
        match check(&dir) {
            Ok(_) => Ok(summary),
            Err(wrong) => Err(format!("{}: {}", dir.display(), wrong.join("; ")).into()),
        }
    }

    /// Waits for the router to have every unit, then plays the trace, unless a process
    /// ends first.
    async fn play(
        &self,
        fleet: Fleet<'_>,
        trace: Arc<Trace>,
        processes: &mut [Process],
    ) -> Result<Summary, Error> {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(30))
            .build()?;
        let (router_url, chat) = (fleet.router, self.driver.chat);
        let workers: Vec<&String> = fleet.urls.iter().chain(fleet.decode).collect();
        let units = workers.len() * self.workers.dp_size;
        let registered = |ready: &Value| ready["healthy_workers"].as_u64() == Some(units as u64);
        let ready = format!("{router_url}/readiness");
        wait_for(&http, &ready, "the router's workers", processes, registered).await?;
        if chat {
            // The router renders a chat with the tokenizer its workers name, which it
            // loads once it has them.
            let loaded = |listed: &Value| {
                let named = |tokenizer: &Value| tokenizer["name"] == fleet.model;
                listed["tokenizers"]
                    .as_array()
                    .is_some_and(|all| all.iter().any(named))
            };
            let listed = format!("{router_url}/v1/tokenizers");
            wait_for(&http, &listed, "the router's tokenizer", processes, loaded).await?;
        }
        let given = self.router.args.iter().chain(&fleet.policy.args);
        let follows = self.workers.kv_events && given.into_iter().any(|arg| arg == "--kv-events");
        if follows {
            let sources = format!("{router_url}/kv_events/sources");
            let all = |holds: fn(&Value) -> bool| {
                move |sources: &Value| {
                    let sources = sources.as_array();
                    sources.is_some_and(|all| all.len() == units && all.iter().all(holds))
                }
            };
            let connected: fn(&Value) -> bool = |source| source["connected"] == true;
            let subscribed = "the router's KV event subscriptions";
            wait_for(&http, &sources, subscribed, processes, all(connected)).await?;
            if self.workers.kv_event_drop_rate == 0.0 {
                // A unit publishes with its first change, and the router then replays
                // what it missed: a block of the unit's own makes each stream exact
                // before the trace starts.
                for (worker, url) in workers.iter().enumerate() {
                    for rank in 0..self.workers.dp_size {
                        let unit = (worker * self.workers.dp_size + rank) as u64;
                        let mut state = PRIMER ^ unit;
                        let vocab = u64::from(trace.header.vocab);
                        let token = |_| (splitmix64(&mut state) % vocab) as u32;
                        let block: Vec<u32> = (0..self.workers.block_tokens).map(token).collect();
                        let primer = match chat {
                            true => json!({"model": fleet.model, "max_tokens": 1,
                                "data_parallel_rank": rank,
                                "messages": [{"role": "user", "content": words(&block)}]}),
                            false => json!({"input_ids": block, "data_parallel_rank": rank,
                                "sampling_params": {"max_new_tokens": 0}}),
                        };
                        let path = if chat {
                            "/v1/chat/completions"
                        } else {
                            "/generate"
                        };
                        let sent = http.post(format!("{url}{path}")).json(&primer);
                        let sent = sent.send().await?;
                        if !sent.status().is_success() {
                            let refused = sent.status();
                            let refused = format!("{url} rank {rank}: no first block: {refused}");
                            return Err(refused.into());
                        }
                    }
                }
                let exact: fn(&Value) -> bool =
                    |source| source["trust"] == "exact" && source["last_seq"].is_u64();
                let seen = "the router's view of every unit";
                wait_for(&http, &sources, seen, processes, all(exact)).await?;
            }
        }
        // The scrapes are named by the pool of the worker, which their readers go by.
        let mut targets = vec![("router".to_string(), format!("{router_url}/metrics"))];
        let pool = if fleet.decode.is_empty() {
            "regular"
        } else {
            "prefill"
        };
        let named = |pool: &'static str, urls: &[String]| {
            let named = |(worker, url): (usize, &String)| {
                (format!("{pool}-{worker}"), format!("{url}/metrics"))
            };
            urls.iter().enumerate().map(named).collect::<Vec<_>>()
        };
        targets.extend(named(pool, fleet.urls));
        targets.extend(named("decode", fleet.decode));
        let driver = &self.driver;
        let pairs = match fleet.decode.len() {
            0 => String::new(),
            decode => format!(" for prefill and {decode} for decode"),
        };
        let run = Run {
            dir: fleet.dir.to_path_buf(),
            facts: self.facts(fleet.policy, fleet.model, fleet.urls)?,
            about: format!(
                "Scenario {}, policy {}: {} virtual workers of {} DP ranks{pairs} behind the \
                 router, on one host; the turns are sent as {}.",
                self.scene,
                fleet.policy.name,
                self.workers.count,
                self.workers.dp_size,
                if chat { "chats" } else { "token ids" }
            ),
            command: fleet.command,
            targets,
            scrape_every: Duration::from_millis(driver.scrape_interval_ms.max(1)),
        };
        let replay = Replay {
            url: router_url.into(),
            pace: match driver.lanes {
                0 => Pace::Open,
                lanes => Pace::Closed { lanes },
            },
            speedup: driver.speedup,
            stream: driver.stream,
            duration: (driver.duration_s > 0.0).then(|| Duration::from_secs_f64(driver.duration_s)),
            timeout: Duration::from_secs(driver.timeout_s),
            // The blocks of a chat are of the tokens the router renders it to.
            block_tokens: (!chat && driver.chains).then_some(self.workers.block_tokens),
            repeat: driver.repeat,
            start: driver.start.map(|[least, most]| (least, most)),
            seed: driver.seed,
        };
        let form: Box<dyn RequestForm> = match chat {
            true => Box::new(Chat {
                model: fleet.model.to_string(),
            }),
            false => Box::new(Generate),
        };
        let watch = async {
            loop {
                tokio::time::sleep(Duration::from_millis(200)).await;
                if let Some(ended) = processes.iter_mut().find_map(Process::ended) {
                    return ended;
                }
            }
        };
        let played = tokio::select! {
            played = record(&run, trace, replay, form) => played,
            ended = watch => Err(ended.into()),
        };
        if follows && played.is_ok() {
            // How the router followed each unit's events to the end of the run: whether
            // its view of the unit is exact, and how often it had to start it anew.
            let sources = http.get(format!("{router_url}/kv_events/sources"));
            let sources = sources.send().await?.text().await?;
            fs::write(run.dir.join("router/kv_event_sources.json"), sources)?;
        }
        played
    }
}

/// What a run plays against: its directory and policy, the model, the router and the
/// workers, and the command that started them.
struct Fleet<'a> {
    dir: &'a Path,
    policy: &'a Policy,
    model: &'a str,
    router: &'a str,
    /// The workers that compute the prompts: all of them, or the prefill workers.
    urls: &'a [String],
    decode: &'a [String],
    command: String,
}

/// The binaries a run starts.
#[derive(Debug, Clone)]
pub struct Bins {
    pub mocker: PathBuf,
    pub atomesh: PathBuf,
}

impl Bins {
    /// This binary and the router's: `atomesh` as given, else `$ATOMESH_BIN`, else the
    /// `atomesh` beside this binary.
    pub fn find(atomesh: Option<PathBuf>) -> Result<Self, Error> {
        let mocker = std::env::current_exe()?;
        let beside = mocker.with_file_name("atomesh");
        let named = atomesh.or_else(|| std::env::var_os("ATOMESH_BIN").map(PathBuf::from));
        let atomesh = named.unwrap_or(beside);
        match atomesh.is_file() {
            true => Ok(Self { mocker, atomesh }),
            false => Err(format!(
                "no router binary at {}: give --atomesh or ATOMESH_BIN",
                atomesh.display()
            )
            .into()),
        }
    }
}

/// `atomesh-mocker scenario`: runs a scenario file.
#[derive(Debug, Args)]
pub struct ScenarioArgs {
    /// The scenario file.
    pub scenario: PathBuf,

    /// The directory the runs are left in, as run_<scene>_<policy>.
    #[arg(long)]
    pub out: PathBuf,

    /// Run this policy of the scenario alone; may be given more than once.
    #[arg(long = "policy")]
    pub policies: Vec<String>,

    /// The router's binary; else $ATOMESH_BIN, else the atomesh beside this binary.
    #[arg(long)]
    pub atomesh: Option<PathBuf>,
}

pub async fn command(args: ScenarioArgs) -> Result<(), Error> {
    raise_open_files();
    let scenario = Scenario::load(&args.scenario)?;
    let bins = Bins::find(args.atomesh)?;
    let known = |name: &String| {
        scenario
            .router
            .policies
            .iter()
            .any(|policy| &policy.name == name)
    };
    if let Some(unknown) = args.policies.iter().find(|name| !known(name)) {
        return Err(format!("{} has no policy {unknown}", args.scenario.display()).into());
    }
    let trace = Arc::new(scenario.trace()?);
    println!(
        "scenario={} trace_sha256={} sessions={} turns={}",
        scenario.scene,
        trace.digest(),
        trace.sessions.len(),
        trace.turns()
    );
    let chosen =
        |policy: &&Policy| args.policies.is_empty() || args.policies.contains(&policy.name);
    for policy in scenario.router.policies.iter().filter(chosen) {
        let summary = scenario
            .run(policy, Arc::clone(&trace), &args.out, &bins)
            .await?;
        let run = args
            .out
            .join(format!("run_{}_{}", scenario.scene, policy.name));
        println!("run={} {}", run.display(), summary.line());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The scenario of a file of its own, `name`, with `text`.
    fn scenario(name: &str, text: &str) -> Result<Scenario, Error> {
        let dir = std::env::temp_dir().join(format!("atomesh-scenario-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join(name), text).unwrap();
        Scenario::load(&dir.join(name))
    }

    const POLICIES: &str = r#""router": {"args": ["--disable-retries"], "policies": [
        {"name": "agentic", "args": ["--policy", "agentic", "--kv-events"]},
        {"name": "sampled", "args": ["--policy", "round_robin", "--route-log-sample-rate", "0.5",
            "--log-dir", "{run_dir}/router"]}]}"#;

    /// A scenario file gives the workers, the runs and the workload; what it leaves out
    /// has the defaults of the flags, and its paths are relative to the file.
    #[test]
    fn a_scenario_file_is_read_with_its_defaults() {
        let read = scenario("defaults.json", &format!(
            r#"{{"scene": "s", "workers": {{"count": 3, "dp_size": 2, "service_calibration": "t.json",
                "shared_group": true, "lower_capacity_blocks": 64}}, {POLICIES},
                "workload": {{"preset": "burst", "set": {{"sessions": 5}}}}, "driver": {{"lanes": 0}}}}"#
        ))
        .unwrap();
        let table = read.workers.service_calibration.clone().unwrap();
        assert!(
            table.is_absolute() && table.ends_with("t.json"),
            "{table:?}"
        );
        assert_eq!(
            (
                read.workers.block_tokens,
                read.workers.kv_events,
                read.driver.speedup
            ),
            (16, true, 1.0)
        );
        let trace = read.trace().unwrap();
        assert_eq!(
            (
                trace.roots().len(),
                trace.header.source["generator"]["sessions"].as_u64()
            ),
            (5, Some(5))
        );

        let args = read.worker_args(
            21000,
            3,
            None,
            Path::new("f.json"),
            None,
            Some(table.as_path()),
        );
        let expected =
            "virtual-workers --ip 127.0.0.1 --cache-model --base-port 21000 --workers 3 \
            --dp-size 2 --block-tokens 16 --kv-capacity-blocks 0 --lower-capacity-blocks 64 \
            --kv-event-delay-ms 0 --kv-event-drop-rate 0 --kv-event-seed 0";
        assert!(args.join(" ").starts_with(expected), "{args:?}");
        let tail = [
            "--max-num-seqs",
            "8",
            "--max-num-batched-tokens",
            "2048",
            "--parallelism",
            "virtual",
            "--kv-events",
            "--shared-group",
            "f.json",
        ];
        assert_eq!(args[args.len() - tail.len()..], tail);

        // The run's own flags, unless the scenario gives them; DP ranks make it DP aware.
        let urls = [
            "http://127.0.0.1:21000".to_string(),
            "http://127.0.0.1:21001".to_string(),
        ];
        let [agentic, sampled] = &read.router.policies[..] else {
            panic!("two policies");
        };
        let run = Path::new("out/run");
        let args = read.router_args(agentic, 20000, &urls, &[], run).join(" ");
        let expected = "launch --host 127.0.0.1 --prometheus-host 127.0.0.1 --port 20000 \
            --prometheus-port 20001 --worker-urls http://127.0.0.1:21000 http://127.0.0.1:21001 \
            --worker-startup-timeout-secs 30 --worker-startup-check-interval 1 \
            --shutdown-grace-period-secs 5 --route-log-sample-rate 1.0 --dp-aware \
            --disable-retries --policy agentic --kv-events";
        assert_eq!(args, expected);
        let args = read.router_args(sampled, 20000, &urls, &[], run);
        assert_eq!(
            args.iter()
                .filter(|arg| *arg == "--route-log-sample-rate")
                .count(),
            1
        );
        assert_eq!(flag(&args, "--route-log-sample-rate"), Some("0.5"));
        // A flag that names the run directory gets the directory of this policy's run.
        assert_eq!(flag(&args, "--log-dir"), Some("out/run/router"));

        // The run block names the units as the router does, and what they share.
        let facts = read.facts(agentic, "m", &urls).unwrap();
        let fact = |key: &str| {
            facts
                .iter()
                .find(|(name, _)| name == key)
                .map(|(_, value)| value.as_str())
        };
        let units = "http://127.0.0.1:21000@0 http://127.0.0.1:21000@1 http://127.0.0.1:21001@0 http://127.0.0.1:21001@1";
        assert_eq!(fact("units"), Some(units));
        assert_eq!(fact("share_groups"), Some("http://127.0.0.1:21000@0+http://127.0.0.1:21000@1 http://127.0.0.1:21001@0+http://127.0.0.1:21001@1"));
        assert_eq!(
            (fact("kv_capacity_blocks"), fact("max_num_seqs")),
            (Some("unbounded"), Some("8"))
        );
        assert_eq!(
            (fact("policy"), fact("backend"), fact("model")),
            (Some("agentic"), Some("mocker"), Some("m"))
        );
        assert!(fact("notes")
            .unwrap()
            .contains("share a lower tier of 64 blocks"));
        assert_eq!(fact("lower_tier_blocks"), None);
    }

    /// Workers of one rank are units by their URL, with a lower tier each; a trace file
    /// is played as it is.
    #[test]
    fn a_scenario_names_its_units_as_the_router_does() {
        let read = scenario("units.json", &format!(
            r#"{{"scene": "s", "workers": {{"kv_capacity_blocks": 512, "lower_capacity_blocks": 64,
                "kv_events": false}}, {POLICIES}, "workload": {{"trace": "t.jsonl"}}}}"#
        ))
        .unwrap();
        let urls = [
            "http://127.0.0.1:21000".to_string(),
            "http://127.0.0.1:21001".to_string(),
        ];
        let facts = read.facts(&read.router.policies[0], "m", &urls).unwrap();
        let fact = |key: &str| {
            facts
                .iter()
                .find(|(name, _)| name == key)
                .map(|(_, value)| value.as_str())
        };
        assert_eq!(
            fact("units"),
            Some("http://127.0.0.1:21000 http://127.0.0.1:21001")
        );
        assert_eq!(
            (fact("kv_capacity_blocks"), fact("lower_tier_blocks")),
            (Some("512"), Some("64"))
        );
        assert_eq!(
            (fact("share_groups"), fact("max_num_seqs"), fact("notes")),
            (None, None, None)
        );
        let args = read.worker_args(21000, 2, None, Path::new("f.json"), None, None);
        let args = args.join(" ");
        assert!(
            !args.contains("--kv-event") && !args.contains("--service-calibration"),
            "{args}"
        );
        assert!(!read
            .router_args(
                &read.router.policies[0],
                20000,
                &urls,
                &[],
                Path::new("run")
            )
            .contains(&"--dp-aware".to_string()));
        assert!(read.trace().unwrap_err().to_string().contains("t.jsonl"));
    }

    /// With decode workers the run is of P/D pairs: each pool is started in its part with
    /// the tokenizer of the chats, the router pairs them, each prefill server named with
    /// its own port for the engine ids, and the turns are chats.
    #[test]
    fn decode_workers_make_the_run_one_of_pd_pairs() {
        let read = scenario(
            "pairs.json",
            &format!(
                r#"{{"scene": "s", "workers": {{"count": 2, "decode": 1, "backend": "vllm"}},
                {POLICIES}, "workload": {{"preset": "burst"}}}}"#
            ),
        )
        .unwrap();
        assert!(read.driver.chat);
        let (fixture, tokenizer) = (Path::new("f.json"), Path::new("t.json"));
        let timed = read.workers.service_calibration.as_deref();
        let args = read.worker_args(21002, 2, Some("prefill"), fixture, Some(tokenizer), timed);
        let tail = [
            "--tokenizer-path",
            "t.json",
            "--backend",
            "vllm",
            "--pd-role",
            "prefill",
            "--kv-events",
            "f.json",
        ];
        assert_eq!(args[args.len() - tail.len()..], tail);
        let args = read.worker_args(21004, 1, Some("decode"), fixture, Some(tokenizer), timed);
        assert_eq!(flag(&args, "--pd-role"), Some("decode"));
        assert_eq!(
            (flag(&args, "--base-port"), flag(&args, "--workers")),
            (Some("21004"), Some("1"))
        );
        let urls = [
            "http://127.0.0.1:21002".to_string(),
            "http://127.0.0.1:21003".to_string(),
        ];
        let decode = ["http://127.0.0.1:21004".to_string()];
        let args = read
            .router_args(
                &read.router.policies[0],
                21000,
                &urls,
                &decode,
                Path::new("run"),
            )
            .join(" ");
        let paired = "--port 21000 --prometheus-port 21001 --backend vllm --pd-disaggregation \
            --prefill http://127.0.0.1:21002 21002 --prefill http://127.0.0.1:21003 21003 \
            --decode http://127.0.0.1:21004 --worker-startup-timeout-secs 30";
        assert!(
            args.contains(paired) && !args.contains("--worker-urls"),
            "{args}"
        );
        // The units of the run block are the prefill servers, which compute the prompts.
        let facts = read.facts(&read.router.policies[0], "m", &urls).unwrap();
        let units = facts.iter().find(|(name, _)| name == "units").unwrap();
        assert_eq!(units.1, "http://127.0.0.1:21002 http://127.0.0.1:21003");
        // Pairs need both: decode workers, and an engine that serves in pairs.
        for workers in [
            r#"{"decode": 1}"#,
            r#"{"backend": "vllm"}"#,
            r#"{"backend": "tgi"}"#,
        ] {
            let text = format!(
                r#"{{"scene": "s", "workers": {workers}, {POLICIES}, "workload": {{"preset": "burst"}}}}"#
            );
            let refused = scenario("unpaired.json", &text).unwrap_err().to_string();
            assert!(
                refused.contains("P/D pairs have decode workers"),
                "{refused}"
            );
        }
    }

    /// With `scale_service` the workers' times are the table's divided by the speed-up,
    /// every one of them, and the KV events are as late as that: a run so many times
    /// as fast is the same workload.
    #[test]
    fn a_speed_up_can_scale_the_workers_times() {
        use crate::service_model::Calibration;
        // A table without a time of nothing, so that each is seen to be divided.
        let text = r#"{"about": "A table for a test.",
            "fingerprint": {"model": "m", "parallelism": "TP1", "max_num_seqs": 2,
                "max_num_batched_tokens": 1000, "block_tokens": 16},
            "prefill_step_ms": [[200, 20.0], [1000, 100.0]], "per_request_ms": 1.0,
            "read_prompt_ms": 2.0, "restore_ms_per_token": 0.5, "handoff_ms": 3.0,
            "handoff_ms_per_token": 0.01, "decode_first_step_ms": 5.0, "decode_step_ms": 4.0}"#;
        let scaled = scaled_table(text, 4.0).unwrap();
        let dir = std::env::temp_dir().join(format!("atomesh-scaled-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("whole.json"), text).unwrap();
        fs::write(dir.join("scaled.json"), &scaled).unwrap();
        let (whole, quarter) = (
            Calibration::load(dir.join("whole.json")).unwrap(),
            Calibration::load(dir.join("scaled.json")).unwrap(),
        );
        // The configuration the table is for is the same: only its times change.
        assert_eq!(whole.fingerprint, quarter.fingerprint);
        assert!(scaled.contains("A table for a test."));
        let times = |table: &Calibration| {
            [
                table.step(100, 0),
                table.step(700, 3),
                table.step(1000, 2),
                table.step(9000, 1),
                table.read(),
                table.restore(640),
                table.first_token(),
                table.handoff(5000),
                table.first_decode_step(),
                table.decode(16),
            ]
            .map(|time| time.as_secs_f64())
        };
        for (whole, quarter) in times(&whole).iter().zip(times(&quarter)) {
            assert!(
                *whole > 0.0 && (whole / 4.0 - quarter).abs() < 1e-8,
                "{whole} {quarter}"
            );
        }
        // A table with a time that is no number is not scaled in part.
        let odd = text.replace("\"decode_step_ms\": 4.0", "\"decode_step_ms\": \"fast\"");
        let refused = scaled_table(&odd, 4.0).unwrap_err().to_string();
        assert!(
            refused.contains("decode_step_ms of the calibration table"),
            "{refused}"
        );

        // The scenario: the workers are started with the table they are given and the
        // delay of the events divided as the times are.
        let scenario = |scale: bool| {
            let text = format!(
                r#"{{"scene": "s", "workers": {{"service_calibration": "t.json", "kv_event_delay_ms": 20}},
                    {POLICIES}, "workload": {{"preset": "burst"}},
                    "driver": {{"speedup": 4, "scale_service": {scale}}}}}"#
            );
            scenario("scaled.json", &text).unwrap()
        };
        let args = |scale: bool, table: &str| {
            let table = Some(Path::new(table));
            scenario(scale).worker_args(21000, 2, None, Path::new("f.json"), None, table)
        };
        let scaled = args(true, "run/logs/service_calibration.json");
        assert_eq!(flag(&scaled, "--kv-event-delay-ms"), Some("5"));
        assert_eq!(
            flag(&scaled, "--service-calibration"),
            Some("run/logs/service_calibration.json")
        );
        assert_eq!(
            flag(&args(false, "t.json"), "--kv-event-delay-ms"),
            Some("20")
        );
        let fact = |scale: bool| {
            let facts = scenario(scale).facts(&scenario(scale).router.policies[0], "m", &[]);
            let named = |(key, _): &(String, String)| key == "scale_service";
            facts
                .unwrap()
                .into_iter()
                .find(named)
                .map(|(_, value)| value)
        };
        assert_eq!((fact(true), fact(false)), (Some("true".into()), None));
    }

    /// Every file of `scenarios/` is read, is the scene it is named for, finds its
    /// calibration table and has a trace.
    #[test]
    fn the_scenario_files_can_run() {
        let files = Path::new(env!("CARGO_MANIFEST_DIR")).join("scenarios");
        let mut scenes = Vec::new();
        for file in fs::read_dir(files).unwrap() {
            let file = file.unwrap().path();
            let read = Scenario::load(&file).unwrap_or_else(|error| panic!("{file:?}: {error}"));
            assert_eq!(
                Some(read.scene.as_str()),
                file.file_stem().unwrap().to_str()
            );
            let table = read.workers.service_calibration.as_ref();
            assert!(table.is_none_or(|table| table.is_file()), "{file:?}");
            let trace = read
                .trace()
                .unwrap_or_else(|error| panic!("{file:?}: {error}"));
            assert!(!trace.sessions.is_empty(), "{file:?}");
            scenes.push(read.scene);
        }
        scenes.sort();
        let named = "agentic burst churn hot lossy-events no-reuse pd-agentic";
        assert_eq!(scenes.join(" "), named);
    }

    /// A scenario without runs, with a key it does not have, or with a workload that is
    /// both a trace and a preset is refused.
    #[test]
    fn a_scenario_that_cannot_run_is_refused() {
        let workload = r#""workload": {"preset": "burst"}"#;
        for (text, why) in [
            (
                format!(r#"{{"scene": "s", "router": {{"policies": []}}, {workload}}}"#),
                "policies with names",
            ),
            (
                format!(r#"{{"scene": "", {POLICIES}, {workload}}}"#),
                "a scenario has a scene",
            ),
            (
                format!(r#"{{"scene": "s", {POLICIES}, {workload}, "lanes": 4}}"#),
                "unknown field `lanes`",
            ),
            (
                format!(r#"{{"scene": "s", "workers": {{"dp_size": 0}}, {POLICIES}, {workload}}}"#),
                "workers with DP ranks",
            ),
            (
                format!(
                    r#"{{"scene": "s", {POLICIES}, "workload": {{"preset": "burst", "trace": "t"}}}}"#
                ),
                "did not match any variant",
            ),
            (
                format!(
                    r#"{{"scene": "s", {POLICIES}, {workload}, "driver": {{"repeat": true}}}}"#
                ),
                "to repeat a duration",
            ),
            (
                format!(
                    r#"{{"scene": "s", {POLICIES}, {workload},
                        "driver": {{"lanes": 0, "duration_s": 5, "repeat": true}}}}"#
                ),
                "has lanes",
            ),
            (
                format!(
                    r#"{{"scene": "s", {POLICIES}, {workload},
                        "driver": {{"lanes": 0, "start": [0.25, 0.75]}}}}"#
                ),
                "has lanes",
            ),
        ] {
            let refused = scenario("refused.json", &text).unwrap_err().to_string();
            assert!(
                refused.contains("refused.json: ") && refused.contains(why),
                "{refused}"
            );
        }
        // A run as a benchmark of a deployment does it: lanes that start within their
        // sessions and take the next one, again and again, for a duration.
        let shaped = format!(
            r#"{{"scene": "s", {POLICIES}, {workload}, "driver": {{"lanes": 4, "duration_s": 5,
                "repeat": true, "start": [0.25, 0.75], "seed": 3}}}}"#
        );
        let driver = scenario("shaped.json", &shaped).unwrap().driver;
        assert_eq!(
            (driver.repeat, driver.start, driver.seed),
            (true, Some([0.25, 0.75]), 3)
        );
        let unknown = format!(r#"{{"scene": "s", {POLICIES}, "workload": {{"preset": "x"}}}}"#);
        let unknown = scenario("unknown.json", &unknown)
            .unwrap()
            .trace()
            .unwrap_err();
        assert!(unknown.to_string().contains("no preset x"));
        let ports = free_ports(4).unwrap();
        assert!((20_000..32_000).contains(&ports), "{ports}");
    }
}
