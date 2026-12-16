use std::{path::PathBuf, time::Duration};

use atomesh_mocker::{
    calibrate::{self, CalibrateArgs},
    run_dir::{self, ReplayArgs},
    scenario::{self, ScenarioArgs},
    service_model::{Calibration, Fingerprint},
    trace_gen::{self, TraceGenArgs},
    trace_import::{self, TraceImportArgs},
    trace_stat::{self, TraceStatArgs},
    virtual_workers::{engine::DEFAULT_CONTEXT_LENGTH, Backend, PdRole, StepGroup},
    EngineConfig, KvEventConfig, MockCase, ServiceConfig, VirtualRequestMode,
    VirtualRequestPipeline, VirtualRequestPipelineConfig, VirtualWorkerPool,
    VirtualWorkerPoolConfig, VirtualWorkerSpec,
};
use clap::{Parser, Subcommand};

#[derive(Debug, Parser)]
#[command(about = "Run Atomesh mocker tools")]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Run the virtual request producer-consumer benchmark process.
    BenchmarkRequest(BenchmarkRequestArgs),
    /// Run virtual backend workers in this process.
    VirtualWorkers(VirtualWorkersArgs),
    /// Write a synthetic multi-turn trace for `replay`.
    TraceGen(TraceGenArgs),
    /// Write a recording, as the traces AgentX replays, as a trace for `replay`.
    TraceImport(TraceImportArgs),
    /// Print what a trace holds: sessions, turns, prompt lengths, the reuse it allows.
    TraceStat(TraceStatArgs),
    /// Play a trace against a router and leave the run directory.
    Replay(ReplayArgs),
    /// Run a scenario: virtual workers, the router and a trace, for each of its policies.
    Scenario(ScenarioArgs),
    /// Fit the calibration tables of the service-time model from a recorded run and replay it.
    Calibrate(CalibrateArgs),
}

#[derive(Debug, Parser)]
struct BenchmarkRequestArgs {
    /// Target base URL, for example http://127.0.0.1:3000 or grpc://127.0.0.1:30010.
    #[arg(long)]
    base_url: String,

    /// Optional HTTP Host header value. Used only in http mode.
    #[arg(long)]
    host: Option<String>,

    /// PEM CA certificate path to trust for HTTPS benchmark requests.
    #[arg(long, help_heading = "TLS")]
    tls_ca_cert_path: Option<PathBuf>,

    /// Accept invalid TLS certificates for local HTTPS testing.
    #[arg(long, default_value_t = false, help_heading = "TLS")]
    tls_accept_invalid_certs: bool,

    /// Number of producer tasks that build VirtualRequest values.
    #[arg(long, default_value_t = 1)]
    producer_threads: usize,

    /// Number of consumer tasks that POST requests and validate responses.
    #[arg(long, default_value_t = 1)]
    consumer_threads: usize,

    /// Bounded queue capacity between producers and consumers.
    #[arg(long, default_value_t = 4096)]
    queue_capacity: usize,

    /// Optional run duration, for example 30s, 3m, or 1h. Without this, run until Ctrl-C.
    #[arg(long)]
    duration: Option<String>,

    /// Fixture file paths to run.
    #[arg(required = true)]
    fixtures: Vec<PathBuf>,
}

#[derive(Debug, Parser)]
struct VirtualWorkersArgs {
    /// IP address or host to bind virtual workers on.
    #[arg(long, default_value = "127.0.0.1")]
    ip: String,

    /// First port used by this process. Workers bind to base_port + worker_index.
    #[arg(long)]
    base_port: u16,

    /// Number of virtual workers to start in this process.
    #[arg(long, default_value_t = 1)]
    workers: usize,

    /// Fixture file paths. Workers cycle through these cases.
    #[arg(required = true)]
    fixtures: Vec<PathBuf>,

    /// Serve in cache mode: model the KV cache of each worker, answer every prompt sent
    /// to an endpoint that has a fixture, and report the prompt tokens reused.
    #[arg(long, default_value_t = false, help_heading = "Cache model")]
    cache_model: bool,

    /// Tokens per cache block.
    #[arg(
        long,
        requires = "cache_model",
        default_value_t = 16,
        help_heading = "Cache model"
    )]
    block_tokens: usize,

    /// Blocks the device tier of each unit (a worker's DP rank) holds; 0 holds every block.
    #[arg(
        long,
        requires = "cache_model",
        default_value_t = 0,
        help_heading = "Cache model"
    )]
    kv_capacity_blocks: usize,

    /// Blocks the lower tier of each worker holds, which takes what the device tiers of
    /// its units evict and which all of them read; 0 for no lower tier.
    #[arg(
        long,
        requires = "cache_model",
        default_value_t = 0,
        help_heading = "Cache model"
    )]
    lower_capacity_blocks: usize,

    /// DP ranks of each worker, each a unit with a cache of its own.
    #[arg(
        long,
        requires = "cache_model",
        default_value_t = 1,
        help_heading = "Cache model"
    )]
    dp_size: usize,

    /// The DP ranks of a worker are one group: each sees the device tiers of the others.
    #[arg(
        long,
        requires = "cache_model",
        default_value_t = false,
        help_heading = "Cache model"
    )]
    shared_group: bool,

    /// Tokens of the answer to a request that asks for no number of them.
    #[arg(
        long,
        requires = "cache_model",
        default_value_t = 16,
        help_heading = "Cache model"
    )]
    output_tokens: usize,

    /// Tokens of a prompt and its answer at most, reported as the workers' context_length:
    /// a longer prompt is refused, and an answer ends there whatever its request asks for.
    #[arg(
        long,
        requires = "cache_model",
        default_value_t = DEFAULT_CONTEXT_LENGTH,
        help_heading = "Cache model"
    )]
    context_length: usize,

    /// The tokenizer.json, or the directory of one, the workers name to the router, to
    /// model the prompts sent as text and the chats, which its template renders.
    #[arg(long, requires = "cache_model", help_heading = "Cache model")]
    tokenizer_path: Option<PathBuf>,

    /// The chat template file the router is started with (its --chat-template), which
    /// renders the chats instead of the tokenizer's own.
    #[arg(long, requires = "tokenizer_path", help_heading = "Cache model")]
    chat_template: Option<PathBuf>,

    /// In cache mode, publish every change of a unit's cache as a KV event, as an ATOM
    /// engine does, at the sources the worker reports at /kv_event_sources.
    #[arg(
        long,
        default_value_t = false,
        requires = "cache_model",
        help_heading = "KV events"
    )]
    kv_events: bool,

    /// Milliseconds after a change that its batch of KV events is published.
    #[arg(
        long,
        requires = "kv_events",
        default_value_t = 0,
        help_heading = "KV events"
    )]
    kv_event_delay_ms: u64,

    /// The share of KV event batches lost, 0 to 1. A lost batch takes its sequence
    /// number, is not sent and cannot be replayed.
    #[arg(long, requires = "kv_events", default_value_t = 0.0, value_parser = parse_share, help_heading = "KV events")]
    kv_event_drop_rate: f64,

    /// Decides which KV event batches are lost.
    #[arg(
        long,
        requires = "kv_events",
        default_value_t = 0,
        help_heading = "KV events"
    )]
    kv_event_seed: u64,

    /// In cache mode, time every request with this calibration table: a request waits for
    /// a free slot of its unit, prefills the prompt tokens it missed in the unit's steps
    /// and decodes its answer token by token. Without it a request takes no time.
    #[arg(long, requires = "cache_model", help_heading = "Service time")]
    service_calibration: Option<PathBuf>,

    /// Requests a unit runs at once. With --parallelism, --max-num-batched-tokens,
    /// --block-tokens and the fixture's model it is the serving configuration the workers
    /// stand for, which the calibration table must have been measured on.
    #[arg(
        long,
        requires = "service_calibration",
        default_value_t = 8,
        help_heading = "Service time"
    )]
    max_num_seqs: usize,

    /// Prompt tokens a unit prefills in one step at most.
    #[arg(
        long,
        requires = "service_calibration",
        default_value_t = 2048,
        help_heading = "Service time"
    )]
    max_num_batched_tokens: usize,

    /// Tokens of one step a single prompt gets at most while its unit has other requests,
    /// as vLLM's --long-prefill-token-threshold; 0 for no bound but the step's.
    #[arg(
        long,
        requires = "service_calibration",
        default_value_t = 0,
        help_heading = "Service time"
    )]
    long_prefill_token_threshold: usize,

    /// Units that run their steps together, so many in a row counted over the workers
    /// and their DP ranks, as the DP ranks of one engine that step in lockstep: a step
    /// then lasts as long as the longest of their batches. 1 for units that step on
    /// their own.
    #[arg(
        long,
        requires = "service_calibration",
        default_value_t = 1,
        help_heading = "Service time"
    )]
    step_group_units: usize,

    /// How the model is spread over devices, as TP8.
    #[arg(
        long,
        requires = "service_calibration",
        default_value = "virtual",
        help_heading = "Service time"
    )]
    parallelism: String,

    /// The engine the workers stand for in a P/D pair, as the router's --backend: with
    /// vllm or atom a worker in cache mode serves the legs the router sends it as that
    /// engine's prefill and decode servers do. With sglang every request is served whole.
    #[arg(long, requires = "cache_model", default_value = "sglang", value_parser = ["sglang", "vllm", "atom"], help_heading = "P/D")]
    backend: String,

    /// The workers' part in a P/D pair, which an ATOM server tells the router.
    #[arg(long, requires = "cache_model", value_parser = ["prefill", "decode"], help_heading = "P/D")]
    pd_role: Option<String>,
}

fn parse_share(value: &str) -> Result<f64, String> {
    let share = value.parse::<f64>().map_err(|error| error.to_string())?;
    match (0.0..=1.0).contains(&share) {
        true => Ok(share),
        false => Err("must be between 0 and 1".into()),
    }
}

impl VirtualWorkersArgs {
    /// The engine of the worker of `index`, of `model`, in cache mode, timed with `table`
    /// if any; its units step in the `groups` of the process, by their numbers.
    fn engine(
        &self,
        index: usize,
        model: &str,
        table: Option<&Calibration>,
        groups: &[StepGroup],
    ) -> Option<EngineConfig> {
        let group = |rank: usize| (index * self.dp_size + rank) / self.step_group_units.max(1);
        let step_groups = (0..self.dp_size).filter_map(|rank| groups.get(group(rank)));
        let blocks = |blocks: usize| (blocks > 0).then_some(blocks);
        let serving = || Fingerprint {
            model: model.into(),
            backend: self.backend.clone(),
            parallelism: self.parallelism.clone(),
            max_num_seqs: self.max_num_seqs,
            max_num_batched_tokens: self.max_num_batched_tokens,
            long_prefill_token_threshold: self.long_prefill_token_threshold,
            block_tokens: self.block_tokens,
        };
        self.cache_model.then(|| EngineConfig {
            block_tokens: self.block_tokens,
            capacity_blocks: blocks(self.kv_capacity_blocks),
            lower_capacity_blocks: blocks(self.lower_capacity_blocks),
            dp_size: self.dp_size,
            shared_group: self.shared_group,
            output_tokens: self.output_tokens,
            context_length: self.context_length,
            tokenizer: self.tokenizer_path.clone(),
            chat_template: self.chat_template.clone(),
            kv_events: self.kv_events.then(|| KvEventConfig {
                delay: Duration::from_millis(self.kv_event_delay_ms),
                drop_rate: self.kv_event_drop_rate,
                seed: self.kv_event_seed,
            }),
            service: table.map(|table| ServiceConfig {
                table: table.clone(),
                serving: serving(),
            }),
            backend: match self.backend.as_str() {
                "vllm" => Backend::Vllm,
                "atom" => Backend::Atom,
                _ => Backend::Sglang,
            },
            role: self.pd_role.as_deref().map(|role| match role {
                "prefill" => PdRole::Prefill,
                _ => PdRole::Decode,
            }),
            step_groups: step_groups.cloned().collect(),
        })
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    match args.command {
        Command::BenchmarkRequest(args) => run_benchmark_request(args).await,
        Command::VirtualWorkers(args) => run_virtual_workers(args).await,
        Command::TraceGen(args) => {
            trace_gen::command(args).map_err(|error| -> Box<dyn std::error::Error> { error })
        }
        Command::TraceImport(args) => {
            trace_import::command(args).map_err(|error| -> Box<dyn std::error::Error> { error })
        }
        Command::TraceStat(args) => {
            trace_stat::command(args).map_err(|error| -> Box<dyn std::error::Error> { error })
        }
        Command::Replay(args) => {
            let run = run_dir::command(args).await;
            run.map_err(|error| -> Box<dyn std::error::Error> { error })
        }
        Command::Scenario(args) => {
            let runs = scenario::command(args).await;
            runs.map_err(|error| -> Box<dyn std::error::Error> { error })
        }
        // The residual replays the run on a clock of its own, in a thread of its own.
        Command::Calibrate(args) => Ok(calibrate::command(args)?),
    }
}

async fn run_benchmark_request(
    args: BenchmarkRequestArgs,
) -> Result<(), Box<dyn std::error::Error>> {
    let cases = args
        .fixtures
        .iter()
        .map(MockCase::from_fixture)
        .collect::<Result<Vec<_>, _>>()?;
    let mode = request_mode_from_base_url(&args.base_url);
    let duration = args.duration.as_deref().map(parse_duration).transpose()?;
    let pipeline = VirtualRequestPipeline::try_new(
        VirtualRequestPipelineConfig::new(args.base_url)
            .mode(mode)
            .host_header(args.host)
            .tls_ca_cert_path(args.tls_ca_cert_path)
            .tls_accept_invalid_certs(args.tls_accept_invalid_certs)
            .duration(duration)
            .producer_threads(args.producer_threads)
            .consumer_threads(args.consumer_threads)
            .queue_capacity(args.queue_capacity),
    )
    .map_err(|error| -> Box<dyn std::error::Error> { error })?;
    let results = pipeline
        .run_cases(cases)
        .await
        .map_err(|error| -> Box<dyn std::error::Error> { error })?;

    for result in results {
        log_case_result(&result);
    }

    Ok(())
}

fn request_mode_from_base_url(base_url: &str) -> VirtualRequestMode {
    if base_url.starts_with("grpc://") {
        VirtualRequestMode::Grpc
    } else {
        VirtualRequestMode::Http
    }
}

fn parse_duration(value: &str) -> Result<Duration, Box<dyn std::error::Error>> {
    let value = value.trim();
    if value.is_empty() {
        return Err("duration must not be empty".into());
    }

    let (number, multiplier) = match value.as_bytes().last().copied() {
        Some(b's') => (&value[..value.len() - 1], 1),
        Some(b'm') => (&value[..value.len() - 1], 60),
        Some(b'h') => (&value[..value.len() - 1], 60 * 60),
        Some(byte) if byte.is_ascii_digit() => (value, 1),
        _ => {
            return Err(
                format!("unsupported duration `{value}`; use an integer with s, m, or h").into(),
            )
        }
    };

    let amount = number
        .parse::<u64>()
        .map_err(|_| format!("invalid duration `{value}`; use an integer with s, m, or h"))?;
    if amount == 0 {
        return Err("duration must be greater than zero".into());
    }

    Ok(Duration::from_secs(amount.saturating_mul(multiplier)))
}

async fn run_virtual_workers(args: VirtualWorkersArgs) -> Result<(), Box<dyn std::error::Error>> {
    let cases = args
        .fixtures
        .iter()
        .map(MockCase::from_fixture)
        .collect::<Result<Vec<_>, _>>()?;
    let worker_count = args.workers.max(1);
    let table = args.service_calibration.as_ref();
    let table = table.map(Calibration::load).transpose()?;
    // A group for every `--step-group-units` units in a row; none where units step alone.
    let units = worker_count * args.dp_size;
    let groups: Vec<StepGroup> = match args.step_group_units {
        0 | 1 => Vec::new(),
        together => (0..units.div_ceil(together))
            .map(|_| StepGroup::default())
            .collect(),
    };
    let specs = (0..worker_count)
        .map(|index| {
            let case = cases[index % cases.len()].clone();
            let engine = args.engine(index, &case.model, table.as_ref(), &groups);
            let spec = VirtualWorkerSpec::from_case(case);
            match engine {
                Some(config) => spec.with_engine(config),
                None => spec,
            }
        })
        .collect();

    let mut workers = VirtualWorkerPool::start(
        VirtualWorkerPoolConfig::new(args.ip.clone(), args.base_port),
        specs,
    )
    .await
    .map_err(|error| -> Box<dyn std::error::Error> { error })?;

    println!(
        "virtual_workers_started ip={} base_port={} workers={} urls={:?}",
        args.ip,
        args.base_port,
        worker_count,
        workers.urls()
    );
    tokio::signal::ctrl_c().await?;
    workers.stop().await;
    println!("virtual_workers_stopped");
    Ok(())
}

fn log_case_result(result: &atomesh_mocker::VirtualRequestPipelineResult) {
    println!(
        concat!("endpoint={} status={} ", "stream_events={} body={}"),
        result.endpoint.path(),
        result.response.status,
        result.response.stream_events.len(),
        result.response.body
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A flag of a mode is refused without the flag that turns the mode on: the workers
    /// would start as plain fixture workers and drop it without a word.
    #[test]
    fn a_flag_of_a_mode_needs_the_mode() {
        let parse = |flags: &[&str]| {
            let start = ["atomesh-mocker", "virtual-workers", "--base-port", "1"];
            let args = start.iter().chain(flags).chain(&["fixture.json"]);
            Args::try_parse_from(args).map_err(|error| error.kind())
        };
        let missing = Err(clap::error::ErrorKind::MissingRequiredArgument);
        let cache = [
            &["--block-tokens", "8"][..],
            &["--kv-capacity-blocks", "8"],
            &["--lower-capacity-blocks", "8"],
            &["--dp-size", "2"],
            &["--shared-group"],
            &["--output-tokens", "8"],
            &["--context-length", "8"],
            &["--tokenizer-path", "t"],
            &["--backend", "vllm"],
            &["--pd-role", "prefill"],
            &["--kv-events"],
            &["--service-calibration", "t.json"],
        ];
        let events = [
            &["--kv-event-delay-ms", "8"][..],
            &["--kv-event-drop-rate", "0.5"],
            &["--kv-event-seed", "8"],
        ];
        let service = [
            &["--max-num-seqs", "8"][..],
            &["--max-num-batched-tokens", "8"],
            &["--long-prefill-token-threshold", "8"],
            &["--step-group-units", "2"],
            &["--parallelism", "TP8"],
        ];
        // The flags of a mode, the mode below it, which does not turn it on, and the mode.
        let table = &["--cache-model", "--service-calibration", "t"][..];
        let modes = [
            (&cache[..], &[][..], &["--cache-model"][..]),
            (
                &events[..],
                &["--cache-model"],
                &["--cache-model", "--kv-events"],
            ),
            (&service[..], &["--cache-model"], table),
        ];
        for (flags, below, mode) in modes {
            for flag in flags {
                let below = [below, flag].concat();
                assert_eq!(parse(&below).map(|_| ()), missing, "{below:?}");
                let with_mode = [mode, flag].concat();
                assert!(parse(&with_mode).is_ok(), "{with_mode:?}");
            }
        }
        // No flag of a mode: plain fixture workers, as before.
        assert!(parse(&[]).is_ok());
    }
}
