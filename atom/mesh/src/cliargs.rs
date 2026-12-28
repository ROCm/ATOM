use clap::{ArgAction, Parser, Subcommand, ValueEnum};

use crate::{
    config::{
        AtomPdRankMappingPolicy, BackendType, CircuitBreakerConfig, ConfigError, ConfigResult,
        EncodeConfig, HealthCheckConfig, MetricsConfig, PolicyConfig, RetryConfig, RouterConfig,
        RoutingMode, TokenizerCacheConfig,
    },
    core::ConnectionMode,
    kv_events::KvEventSourceConfig,
    kv_storage::StorageSourceConfig,
    observability::metrics::PrometheusConfig,
    server::{ServerConfig, ServerTlsConfig},
};

pub fn parse_prefill_args() -> Vec<(String, Option<u16>)> {
    let args: Vec<String> = std::env::args().collect();
    parse_prefill_args_from(&args)
}

pub fn parse_prefill_args_from(args: &[String]) -> Vec<(String, Option<u16>)> {
    let mut prefill_entries = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--prefill" && i + 1 < args.len() {
            let url = args[i + 1].clone();
            let bootstrap_port = if i + 2 < args.len() && !args[i + 2].starts_with("--") {
                if let Ok(port) = args[i + 2].parse::<u16>() {
                    i += 1;
                    Some(port)
                } else if args[i + 2].to_lowercase() == "none" {
                    i += 1;
                    None
                } else {
                    None
                }
            } else {
                None
            };
            prefill_entries.push((url, bootstrap_port));
            i += 2;
        } else {
            i += 1;
        }
    }
    prefill_entries
}

pub fn filter_prefill_args_from(raw_args: &[String]) -> Vec<String> {
    let mut filtered_args = Vec::new();
    let mut i = 0;
    while i < raw_args.len() {
        if raw_args[i] == "--prefill" && i + 1 < raw_args.len() {
            i += 2;
            if i < raw_args.len()
                && !raw_args[i].starts_with("--")
                && (raw_args[i].parse::<u16>().is_ok() || raw_args[i].to_lowercase() == "none")
            {
                i += 1;
            }
        } else {
            filtered_args.push(raw_args[i].clone());
            i += 1;
        }
    }
    filtered_args
}

pub fn parse_decode_args() -> Vec<String> {
    let args: Vec<String> = std::env::args().collect();
    parse_decode_args_from(&args)
}

pub fn parse_decode_args_from(args: &[String]) -> Vec<String> {
    let mut decode_entries = Vec::new();
    let mut i = 0;

    while i < args.len() {
        if args[i] == "--decode" && i + 1 < args.len() {
            decode_entries.push(args[i + 1].clone());
            i += 2;
        } else {
            i += 1;
        }
    }

    decode_entries
}

pub fn filter_decode_args_from(raw_args: &[String]) -> Vec<String> {
    let mut filtered_args = Vec::new();
    let mut i = 0;

    while i < raw_args.len() {
        if raw_args[i] == "--decode" && i + 1 < raw_args.len() {
            i += 2;
        } else {
            filtered_args.push(raw_args[i].clone());
            i += 1;
        }
    }

    filtered_args
}

/// A `--kv-event-source`: the source's JSON, checked.
fn parse_event_source(value: &str) -> Result<KvEventSourceConfig, String> {
    let source: KvEventSourceConfig = serde_json::from_str(value).map_err(|e| e.to_string())?;
    source.check()?;
    Ok(source)
}

/// A `--kv-storage-source`: the store's JSON, checked.
fn parse_storage_source(value: &str) -> Result<StorageSourceConfig, String> {
    let source: StorageSourceConfig = serde_json::from_str(value).map_err(|e| e.to_string())?;
    source.check()?;
    Ok(source)
}

fn parse_fraction(value: &str) -> Result<f64, String> {
    let fraction: f64 = value.parse().map_err(|err| format!("{err}"))?;
    if (0.0..=1.0).contains(&fraction) {
        Ok(fraction)
    } else {
        Err(format!("{fraction} is not between 0 and 1"))
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
pub enum Backend {
    #[value(name = "sglang")]
    Sglang,
    #[value(name = "vllm")]
    Vllm,
    #[value(name = "atom")]
    Atom,
}

impl std::fmt::Display for Backend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Backend::Sglang => write!(f, "sglang"),
            Backend::Vllm => write!(f, "vllm"),
            Backend::Atom => write!(f, "atom"),
        }
    }
}

impl From<Backend> for BackendType {
    fn from(b: Backend) -> Self {
        match b {
            Backend::Sglang => BackendType::Sglang,
            Backend::Vllm => BackendType::Vllm,
            Backend::Atom => BackendType::Atom,
        }
    }
}

impl std::str::FromStr for Backend {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "sglang" => Ok(Self::Sglang),
            "vllm" => Ok(Self::Vllm),
            "atom" => Ok(Self::Atom),
            other => Err(format!("unsupported backend: {other}")),
        }
    }
}

#[derive(Parser, Debug)]
#[command(name = "mesh")]
#[command(about = "Atomesh - High-performance inference gateway")]
#[command(args_conflicts_with_subcommands = true)]
#[command(long_about = r#"
Atomesh - Rust-based inference gateway

Usage:
  mesh launch [OPTIONS]       Launch router (short command)
  atomesh launch [OPTIONS]  Launch router (full name)

Examples:
  # Regular mode
  mesh launch --worker-urls http://worker1:8000 http://worker2:8000

  # PD disaggregated mode
  mesh launch --pd-disaggregation \
    --prefill http://127.0.0.1:30001 9001 \
    --prefill http://127.0.0.2:30002 9002 \
    --decode http://127.0.0.3:30003 \
    --decode http://127.0.0.4:30004 \
    --policy cache_aware

  # With different policies
  mesh launch --pd-disaggregation \
    --prefill http://127.0.0.1:30001 9001 \
    --prefill http://127.0.0.2:30002 \
    --decode http://127.0.0.3:30003 \
    --decode http://127.0.0.4:30004 \
    --prefill-policy cache_aware --decode-policy power_of_two

"#)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Option<Commands>,

    #[command(flatten)]
    pub router_args: CliArgs,
}

#[derive(Subcommand, Debug)]
pub enum Commands {
    /// Launch the router (same as running without subcommand)
    #[command(visible_alias = "start")]
    Launch {
        #[command(flatten)]
        args: CliArgs,
    },
}

#[derive(Parser, Debug, Clone)]
pub struct CliArgs {
    #[cfg(feature = "ext-proc")]
    #[command(flatten)]
    pub ext_proc: crate::ext_proc::ExtProcConfig,
    #[command(flatten)]
    pub prepare_pool: crate::config::PreparePoolConfig,
    #[command(flatten)]
    pub fastokens: crate::config::FastokensConfig,
    // ==================== Worker Configuration ====================
    /// Host address to bind the router server
    #[arg(long, default_value = "0.0.0.0", help_heading = "Worker Configuration")]
    pub host: String,

    /// Port number to bind the router server
    #[arg(long, default_value_t = 30000, help_heading = "Worker Configuration")]
    pub port: u16,

    /// List of worker URLs (supports IPv4 and IPv6)
    #[arg(long, num_args = 0.., help_heading = "Worker Configuration")]
    pub worker_urls: Vec<String>,

    // ==================== Routing Policy ====================
    /// Load balancing policy to use
    #[arg(
        long,
        default_value = "cache_aware",
        value_parser = ["random", "round_robin", "dp_sticky", "cache_aware", "power_of_two", "prefix_hash", "agentic"],
        help_heading = "Routing Policy"
    )]
    pub policy: String,

    /// Cache threshold (0.0-1.0) for cache-aware routing
    #[arg(long, default_value_t = 0.3, help_heading = "Routing Policy")]
    pub cache_threshold: f32,

    /// Absolute threshold for load balancing trigger
    #[arg(long, default_value_t = 64, help_heading = "Routing Policy")]
    pub balance_abs_threshold: usize,

    /// Relative threshold for load balancing trigger
    #[arg(long, default_value_t = 1.5, help_heading = "Routing Policy")]
    pub balance_rel_threshold: f32,

    /// Interval in seconds between cache eviction operations
    #[arg(long, default_value_t = 120, help_heading = "Routing Policy")]
    pub eviction_interval: u64,

    /// Maximum size of the approximation tree for cache-aware routing
    #[arg(long, default_value_t = 67108864, help_heading = "Routing Policy")]
    pub max_tree_size: usize,

    /// Number of prefix tokens to use for prefix_hash policy
    #[arg(long, default_value_t = 256, help_heading = "Routing Policy")]
    pub prefix_token_count: usize,

    /// Load factor threshold for prefix_hash policy
    #[arg(long, default_value_t = 1.25, help_heading = "Routing Policy")]
    pub prefix_hash_load_factor: f64,

    /// Tokens the agentic and dp_sticky (prefill) policies charge per in-flight
    /// request; keep it equal to the engine's ATOM_DP_LB_REQ_EQUIV
    #[arg(long, default_value_t = crate::policies::DEFAULT_REQUEST_TOKEN_EQUIVALENT, help_heading = "Routing Policy")]
    pub agentic_request_token_equivalent: u64,

    /// dp_sticky in a prefill pool: move an established session that was not placed on
    /// its parent's worker, at its next request, to the least-loaded worker when its
    /// worker's prefill load (in-flight prompt tokens plus the request-equivalent per
    /// in-flight request) exceeds the least load times this factor plus
    /// --dp-sticky-rebalance-slack. The move costs the session's prefix cache. Must be
    /// >= 1.0; unset never moves a session
    #[arg(long, help_heading = "Routing Policy")]
    pub dp_sticky_rebalance_factor: Option<f64>,

    /// Prefill tokens a dp_sticky session's worker may carry above the least load times
    /// --dp-sticky-rebalance-factor before the session moves
    #[arg(long, default_value_t = 0, help_heading = "Routing Policy")]
    pub dp_sticky_rebalance_slack: u64,

    /// dp_session: a decode rank's room (max_num_seqs, max_pool_tokens) counts only the
    /// requests sent to its engine, not those still prefilling (gRPC vLLM Mooncake with
    /// ATOMESH_VLLM_PD_PULL_AFTER_PREFILL only; elsewhere every request is counted); the
    /// least-loaded pick still counts every request placed on the rank
    #[arg(long, default_value_t = false, help_heading = "Routing Policy")]
    pub dp_session_sent_room: bool,

    /// dp_session: a session leaves its decode rank only once the rank holds this many
    /// requests past max_num_seqs (a move costs the session's decode prefix); a move's
    /// destination still needs a free seat
    #[arg(long, default_value_t = 0, help_heading = "Routing Policy")]
    pub dp_session_stay_slack: usize,

    /// dp_session: model each decode rank's prefix cache from the router's own placements and
    /// place on the least rows + (best cached - cached) / row tokens among ranks with room
    #[arg(long, default_value_t = false, help_heading = "Routing Policy")]
    pub dp_session_cache_model: bool,

    /// dp_session cache model: cached prompt tokens worth one decode row
    #[arg(long, default_value_t = 16384, help_heading = "Routing Policy")]
    pub dp_session_cache_row_tokens: usize,

    /// dp_session cache model: cached prompt tokens from which a rank keeps the stay bar
    #[arg(long, default_value_t = 4096, help_heading = "Routing Policy")]
    pub dp_session_cache_warm_tokens: usize,

    /// dp_session cache model: prompt tokens in one modelled cache unit
    #[arg(long, default_value_t = 256, help_heading = "Routing Policy")]
    pub dp_session_cache_unit_tokens: usize,

    /// dp_session cache model: modelled units per rank are max_pool_tokens / unit tokens
    /// times this
    #[arg(long, default_value_t = 1.0, help_heading = "Routing Policy")]
    pub dp_session_cache_pool_scale: f64,

    /// dp_session cache model: add this many rows per ms the decode instance's smooth-max
    /// context cost rises with the request on a rank (DP ranks step at the busiest one's
    /// pace); 0 leaves context out of the cost
    #[arg(long, default_value_t = 0.0, help_heading = "Routing Policy")]
    pub dp_session_cache_ctx_weight: f64,

    /// dp_session cache model: smooth-max temperature of the context term, in ms
    #[arg(long, default_value_t = 0.5, help_heading = "Routing Policy")]
    pub dp_session_cache_ctx_temp_ms: f64,

    /// dp_session cache model: decode step ms per million context tokens on a rank
    #[arg(long, default_value_t = 1.0, help_heading = "Routing Policy")]
    pub dp_session_cache_ctx_ms_per_mtok: f64,

    /// dp_session cache model: which decode workers step together. `url` (default): each
    /// decode URL's DP ranks; `all`: every decode worker, across URLs (one DP engine behind
    /// several URLs, e.g. vLLM hybrid LB), for the context term and late binding
    #[arg(long, default_value = "url", value_parser = ["url", "all"], help_heading = "Routing Policy")]
    pub dp_session_instance_group: String,

    /// dp_session: fix the decode rank when the decode leg is sent, after the prefill answered
    /// (gRPC vLLM Mooncake with ATOMESH_VLLM_PD_PULL_AFTER_PREFILL=1; other gRPC pairs keep
    /// the planned rank and claim its cache lease there: the ATOM pair and the generic pair
    /// before either leg starts, vLLM without pull when its decode leg is sent; needs
    /// --dp-session-cache-model and --dp-session-sent-room)
    #[arg(long, default_value_t = false, help_heading = "Routing Policy")]
    pub dp_session_late_bind: bool,

    /// Enable data parallelism aware scheduling
    #[arg(long, default_value_t = false, help_heading = "Routing Policy")]
    pub dp_aware: bool,

    /// Follow the KV cache events each worker reports at /kv_event_sources (ATOM, vLLM),
    /// or publishes where --kv-event-source says, replaying missed batches from engines
    /// that keep them (ATOM_KV_EVENTS_REPLAY_ENDPOINT); /kv_events/sources shows every
    /// subscription
    #[arg(long, default_value_t = false, help_heading = "Routing Policy")]
    pub kv_events: bool,

    /// With --kv-events, where a DP rank of a worker publishes its KV events, as JSON;
    /// repeat it for each rank. For a worker that serves no /kv_event_sources, as one
    /// reached over gRPC (its engine starts no HTTP server):
    /// {"worker":"grpc://<host>:<port>","rank":<the rank's number in its batches, 0 if
    /// left out>,"endpoint":"tcp://*:<the port the rank binds>","block_size":<tokens per
    /// hashed block>,"replay_endpoint":"tcp://*:<port>","topic":"<the publisher's>"}. A
    /// wildcard host stands for the worker's. A worker named here is not asked for its
    /// sources
    #[arg(long = "kv-event-source", value_parser = parse_event_source, help_heading = "Routing Policy")]
    pub kv_event_source: Vec<KvEventSourceConfig>,

    /// With --kv-events, the admin port (--metrics_port) of each master of the Mooncake
    /// Store a worker reports offloading to; /kv_storage/sources shows every store and its
    /// pools. A store declared with --kv-storage-source names its admin services itself
    #[arg(long, default_value_t = 9003, help_heading = "Routing Policy")]
    pub mooncake_admin_port: u16,

    /// With --kv-storage-weight, how long a request waits for the stores its workers load
    /// from to say what they hold of the prompt, in milliseconds. Past it a store's lookup
    /// has no answer at all, and counts toward the store's breaker
    #[arg(long, default_value_t = 3, help_heading = "Routing Policy")]
    pub kv_storage_deadline_ms: u64,

    /// With --kv-events, a store the workers read but do not report, as JSON; repeat it
    /// for each store. For the store of vLLM's Mooncake Store connector:
    /// {"id":"p-store","model":"<served model>","backend":{"mooncake_admin":["http://<master
    /// host>:<its metrics port>"]},"key_rule":{"vllm_block":{"key_prefix":"<model
    /// dir>@tp_rank:0@pcp0@dcp0@pp_rank:0@group:<the stored group's number>","hash":"sha256","seed":"<the
    /// engines' PYTHONHASHSEED, else leave out>","hash_block_tokens":<N>,"block_tokens":<N>}},"readers":["http://<prefill
    /// host>:*"]}. /kv_storage/sources shows it, the workers that read it, and its rule
    /// against the block hashes their engines publish (rule_check)
    #[arg(long = "kv-storage-source", value_parser = parse_storage_source, help_heading = "Routing Policy")]
    pub kv_storage_source: Vec<StorageSourceConfig>,

    /// With --kv-events, what a token a worker's engine will load from the Mooncake Store
    /// it reads counts for in cache_aware's match rate and in agentic's cost (0 to 1),
    /// against one its device cache holds. Above 0, a request waits for the stores that
    /// could add to it; 0 asks none
    #[arg(long, default_value_t = 0.0, value_parser = parse_fraction, help_heading = "Routing Policy")]
    pub kv_storage_weight: f64,

    // ==================== PD Disaggregation ====================
    /// Enable PD (Prefill-Decode) disaggregated mode
    #[arg(long, default_value_t = false, help_heading = "PD Disaggregation")]
    pub pd_disaggregation: bool,

    /// Decode server URLs (can be specified multiple times)
    #[arg(long, action = ArgAction::Append, help_heading = "PD Disaggregation")]
    pub decode: Vec<String>,

    /// Specific policy for prefill nodes in PD mode
    #[arg(
        long,
        value_parser = ["random", "round_robin", "dp_sticky", "cache_aware", "power_of_two", "prefix_hash", "agentic"],
        help_heading = "PD Disaggregation"
    )]
    pub prefill_policy: Option<String>,

    /// Specific policy for decode nodes in PD mode; dp_session pins a session to one
    /// rank of a DP-attention decode (with --dp-aware) while the rank has room (its
    /// KV bound, max_pool_tokens, counts only on the gRPC P/D pipeline)
    #[arg(
        long,
        value_parser = ["random", "round_robin", "dp_sticky", "dp_session", "cache_aware", "power_of_two", "prefix_hash", "agentic"],
        help_heading = "PD Disaggregation"
    )]
    pub decode_policy: Option<String>,

    /// Encode server URLs in PD mode (can be specified multiple times)
    #[arg(long, action = ArgAction::Append, help_heading = "PD Disaggregation")]
    pub encode: Vec<String>,

    /// Specific policy for encode nodes in PD mode
    #[arg(
        long,
        value_parser = ["random", "round_robin", "dp_sticky", "cache_aware", "power_of_two", "prefix_hash"],
        help_heading = "PD Disaggregation"
    )]
    pub encode_policy: Option<String>,

    /// Seconds to wait for an encode worker before prefill encodes the media itself
    #[arg(long, default_value_t = 30, help_heading = "PD Disaggregation")]
    pub encode_timeout_secs: u64,

    /// ATOM-only policy for mapping selected prefill DP ranks to decode DP ranks; idx2idx
    /// selects decode first and prefill among the workers on its rank
    #[arg(long, default_value = "none", value_parser = ["none", "idx2idx"], help_heading = "PD Disaggregation")]
    pub atom_pd_rank_mapping_policy: String,

    /// ATOM-only: in relay mode, send a /v1/chat/completions request to decode while
    /// prefill runs and pass prefill's KV metadata as a late line (decode needs
    /// ATOM_PD_LATE_KV=1; a decode that answers 404 gets the serial relay)
    #[arg(long, default_value_t = false, help_heading = "PD Disaggregation")]
    pub atom_pd_concurrent: bool,

    /// Timeout in seconds for worker startup and registration
    #[arg(long, default_value_t = 1800, help_heading = "PD Disaggregation")]
    pub worker_startup_timeout_secs: u64,

    /// Interval in seconds between worker startup checks
    #[arg(long, default_value_t = 30, help_heading = "PD Disaggregation")]
    pub worker_startup_check_interval: u64,

    // ==================== Logging ====================
    /// Directory to store log files
    #[arg(long, help_heading = "Logging")]
    pub log_dir: Option<String>,

    /// Set the logging level
    #[arg(long, default_value = "info", value_parser = ["debug", "info", "warn", "error"], help_heading = "Logging")]
    pub log_level: String,

    /// Enable structured JSON log output instead of plain text
    #[arg(long, default_value_t = false, help_heading = "Logging")]
    pub json_log: bool,

    /// Fraction of inference requests (0 to 1) that log their routing decisions
    /// at info level under target mesh::route; above 0, the x-mesh-route-trace
    /// request header logs a single request regardless. HTTP routers and the gRPC router's
    /// dispatches (not Envoy external processing)
    #[arg(long, default_value_t = 0.0, value_parser = parse_fraction, help_heading = "Logging")]
    pub route_log_sample_rate: f64,

    // ==================== Prometheus Metrics ====================
    /// Port to expose Prometheus metrics
    #[arg(long, default_value_t = 29000, help_heading = "Prometheus Metrics")]
    pub prometheus_port: u16,

    /// Host address to bind the Prometheus metrics server
    #[arg(long, default_value = "0.0.0.0", help_heading = "Prometheus Metrics")]
    pub prometheus_host: String,

    /// Custom buckets for Prometheus duration metrics
    #[arg(long, num_args = 0.., help_heading = "Prometheus Metrics")]
    pub prometheus_duration_buckets: Vec<f64>,

    // ==================== Request Handling ====================
    /// Custom HTTP headers to check for request IDs
    #[arg(long, num_args = 0.., help_heading = "Request Handling")]
    pub request_id_headers: Vec<String>,

    /// Request timeout in seconds
    #[arg(long, default_value_t = 1800, help_heading = "Request Handling")]
    pub request_timeout_secs: u64,

    /// Grace period in seconds to wait for in-flight requests during shutdown
    #[arg(long, default_value_t = 180, help_heading = "Request Handling")]
    pub shutdown_grace_period_secs: u64,

    /// Maximum payload size in bytes
    #[arg(long, default_value_t = 536870912, help_heading = "Request Handling")]
    pub max_payload_size: usize,

    // ==================== Rate Limiting ====================
    /// Maximum concurrent requests (-1 to disable)
    #[arg(long, default_value_t = -1, help_heading = "Rate Limiting")]
    pub max_concurrent_requests: i32,

    /// Queue size for pending requests when limit reached
    #[arg(long, default_value_t = 100, help_heading = "Rate Limiting")]
    pub queue_size: usize,

    /// Maximum time in seconds a request can wait in queue
    #[arg(long, default_value_t = 60, help_heading = "Rate Limiting")]
    pub queue_timeout_secs: u64,

    /// Token bucket refill rate (tokens per second)
    #[arg(long, help_heading = "Rate Limiting")]
    pub rate_limit_tokens_per_second: Option<i32>,

    // ==================== Retry Configuration ====================
    /// Maximum number of retry attempts
    #[arg(long, default_value_t = 5, help_heading = "Retry Configuration")]
    pub retry_max_retries: u32,

    /// Initial backoff delay in milliseconds
    #[arg(long, default_value_t = 50, help_heading = "Retry Configuration")]
    pub retry_initial_backoff_ms: u64,

    /// Maximum backoff delay in milliseconds
    #[arg(long, default_value_t = 30000, help_heading = "Retry Configuration")]
    pub retry_max_backoff_ms: u64,

    /// Multiplier for exponential backoff
    #[arg(long, default_value_t = 1.5, help_heading = "Retry Configuration")]
    pub retry_backoff_multiplier: f32,

    /// Jitter factor (0.0-1.0) for retry delays
    #[arg(long, default_value_t = 0.2, help_heading = "Retry Configuration")]
    pub retry_jitter_factor: f32,

    /// Disable automatic retries
    #[arg(long, default_value_t = false, help_heading = "Retry Configuration")]
    pub disable_retries: bool,

    // ==================== Circuit Breaker ====================
    /// Number of failures before circuit opens
    #[arg(long, default_value_t = 10, help_heading = "Circuit Breaker")]
    pub cb_failure_threshold: u32,

    /// Successes needed in half-open state to close
    #[arg(long, default_value_t = 3, help_heading = "Circuit Breaker")]
    pub cb_success_threshold: u32,

    /// Seconds before attempting to close open circuit
    #[arg(long, default_value_t = 60, help_heading = "Circuit Breaker")]
    pub cb_timeout_duration_secs: u64,

    /// Sliding window duration for tracking failures
    #[arg(long, default_value_t = 120, help_heading = "Circuit Breaker")]
    pub cb_window_duration_secs: u64,

    /// Disable circuit breaker
    #[arg(long, default_value_t = false, help_heading = "Circuit Breaker")]
    pub disable_circuit_breaker: bool,

    // ==================== Health Checks ====================
    /// Failures before marking worker unhealthy
    #[arg(long, default_value_t = 3, help_heading = "Health Checks")]
    pub health_failure_threshold: u32,

    /// Successes before marking worker healthy
    #[arg(long, default_value_t = 2, help_heading = "Health Checks")]
    pub health_success_threshold: u32,

    /// Timeout in seconds for health check requests
    #[arg(long, default_value_t = 5, help_heading = "Health Checks")]
    pub health_check_timeout_secs: u64,

    /// Interval in seconds between health checks
    #[arg(long, default_value_t = 60, help_heading = "Health Checks")]
    pub health_check_interval_secs: u64,

    /// Health check endpoint path
    #[arg(long, default_value = "/health", help_heading = "Health Checks")]
    pub health_check_endpoint: String,

    /// Disable all worker health checks at startup
    #[arg(long, default_value_t = false, help_heading = "Health Checks")]
    pub disable_health_check: bool,

    // ==================== Tokenizer ====================
    /// Model path for loading tokenizer (HuggingFace ID or local path)
    #[arg(long, help_heading = "Tokenizer")]
    pub model_path: Option<String>,

    /// Explicit tokenizer path (overrides model_path)
    #[arg(long, help_heading = "Tokenizer")]
    pub tokenizer_path: Option<String>,

    /// Chat template path
    #[arg(long, help_heading = "Tokenizer")]
    pub chat_template: Option<String>,

    /// Enable L0 (exact match) tokenizer cache, for the models fastokens does not encode
    #[arg(long, default_value_t = false, help_heading = "Tokenizer")]
    pub tokenizer_cache_enable_l0: bool,

    /// Maximum entries in L0 tokenizer cache
    #[arg(long, default_value_t = 10000, help_heading = "Tokenizer")]
    pub tokenizer_cache_l0_max_entries: usize,

    /// Enable L1 (prefix matching) tokenizer cache, for the models fastokens does not encode
    #[arg(long, default_value_t = false, help_heading = "Tokenizer")]
    pub tokenizer_cache_enable_l1: bool,

    /// Maximum memory for L1 tokenizer cache in bytes
    #[arg(long, default_value_t = 52428800, help_heading = "Tokenizer")]
    pub tokenizer_cache_l1_max_memory: usize,

    // ==================== Parsers ====================
    /// Parser for reasoning models (e.g., deepseek-r1, qwen3)
    #[arg(long, help_heading = "Parsers")]
    pub reasoning_parser: Option<String>,

    /// Parser for tool-call interactions
    #[arg(long, help_heading = "Parsers")]
    pub tool_call_parser: Option<String>,

    // ==================== Backend ====================
    /// Backend runtime of the workers; ATOM workers need `atom`
    ///
    /// ATOM workers need `atom` in regular mode as in PD mode: it keys an
    /// image chat by all its media, as ATOM's prefix cache does. It also
    /// discovers an HTTP worker's model through `/v1/models`, whose model id
    /// (an alias under `--served-model-name`) names the worker's model;
    /// `--tokenizer-path` and `--model-path` take precedence over it for the
    /// worker's tokenizer.
    #[arg(long, value_enum, default_value_t = Backend::Sglang, alias = "runtime", help_heading = "Backend")]
    pub backend: Backend,

    /// Send each request to an ATOM gRPC worker over one Session per instance,
    /// rather than a Generate call per request; one sampling n > 1 keeps its call
    #[arg(long, default_value_t = false, help_heading = "Backend")]
    pub atom_grpc_session: bool,

    /// Native vLLM HTTP P/D connector; MoRI-IO uses static READ or WRITE peer metadata.
    #[arg(long, default_value = "mooncake", value_parser = ["mooncake", "moriio-read", "moriio-write"], help_heading = "Backend")]
    pub vllm_kv_connector: String,

    /// JSON array of HTTP URL, host, handshake_port, notify_port, tp_size and dp_size for MoRIIO WRITE workers.
    #[arg(long, help_heading = "Backend")]
    pub vllm_moriio_peers: Option<String>,

    // ==================== Control Plane Authentication ====================
    /// API key for worker connections
    #[arg(long, help_heading = "Control Plane Authentication")]
    pub api_key: Option<String>,

    // ==================== TLS ====================
    /// PEM certificate chain path for serving HTTPS
    #[arg(long, requires = "tls_key_path", help_heading = "TLS")]
    pub tls_cert_path: Option<std::path::PathBuf>,

    /// PEM private key path for serving HTTPS
    #[arg(long, requires = "tls_cert_path", help_heading = "TLS")]
    pub tls_key_path: Option<std::path::PathBuf>,
}

impl CliArgs {
    pub fn for_python(
        host: String,
        port: u16,
        worker_urls: Vec<String>,
        pd_disaggregation: bool,
        decode: Vec<String>,
        policy: String,
        backend: Backend,
    ) -> Self {
        Self {
            host,
            port,
            worker_urls,
            policy,
            backend,
            pd_disaggregation,
            decode,
            ..Self::default()
        }
    }

    pub fn determine_connection_mode(worker_urls: &[String]) -> ConnectionMode {
        for url in worker_urls {
            if url.starts_with("grpc://") || url.starts_with("grpcs://") {
                return ConnectionMode::Grpc { port: None };
            }
        }
        ConnectionMode::Http
    }

    pub fn parse_policy(&self, policy_str: &str) -> PolicyConfig {
        match policy_str {
            "random" => PolicyConfig::Random,
            "round_robin" => PolicyConfig::RoundRobin,
            "dp_sticky" => PolicyConfig::DpSticky {
                request_token_equivalent: self.agentic_request_token_equivalent,
                rebalance_factor: self.dp_sticky_rebalance_factor,
                rebalance_slack: self.dp_sticky_rebalance_slack,
            },
            "dp_session" => PolicyConfig::DpSession {
                sent_room: self.dp_session_sent_room,
                stay_slack: self.dp_session_stay_slack,
                cache: self.dp_session_cache_model.then(|| {
                    Box::new(crate::config::DpSessionCacheConfig {
                        unit_tokens: self.dp_session_cache_unit_tokens,
                        row_tokens: self.dp_session_cache_row_tokens,
                        warm_tokens: self.dp_session_cache_warm_tokens,
                        pool_scale: self.dp_session_cache_pool_scale,
                        ctx_weight: self.dp_session_cache_ctx_weight,
                        ctx_temp_ms: self.dp_session_cache_ctx_temp_ms,
                        ctx_ms_per_mtok: self.dp_session_cache_ctx_ms_per_mtok,
                        group_all: self.dp_session_instance_group == "all",
                    })
                }),
                late_bind: self.dp_session_late_bind,
            },
            "cache_aware" => PolicyConfig::CacheAware {
                cache_threshold: self.cache_threshold,
                balance_abs_threshold: self.balance_abs_threshold,
                balance_rel_threshold: self.balance_rel_threshold,
                eviction_interval_secs: self.eviction_interval,
                max_tree_size: self.max_tree_size,
            },
            "power_of_two" => PolicyConfig::PowerOfTwo {
                load_check_interval_secs: 5,
            },
            "prefix_hash" => PolicyConfig::PrefixHash {
                prefix_token_count: self.prefix_token_count,
                load_factor: self.prefix_hash_load_factor,
            },
            "agentic" => PolicyConfig::Agentic {
                request_token_equivalent: self.agentic_request_token_equivalent,
                eviction_interval_secs: self.eviction_interval,
                max_tree_size: self.max_tree_size,
            },
            _ => PolicyConfig::RoundRobin,
        }
    }

    fn validate_tls_args(&self) -> ConfigResult<()> {
        match (&self.tls_cert_path, &self.tls_key_path) {
            (Some(_), Some(_)) | (None, None) => Ok(()),
            (Some(_), None) => Err(ConfigError::MissingRequired {
                field: "tls_key_path".to_string(),
            }),
            (None, Some(_)) => Err(ConfigError::MissingRequired {
                field: "tls_cert_path".to_string(),
            }),
        }
    }

    /// The context weight lives in the cache model's config, which only a P/D decode pool's
    /// dp_session builds: anywhere else the weight would be lost.
    fn validate_dp_session_cache_args(&self) -> ConfigResult<()> {
        if self.dp_session_instance_group != "url" && !self.dp_session_cache_model {
            return Err(ConfigError::IncompatibleConfig {
                reason: "--dp-session-instance-group needs --dp-session-cache-model".to_string(),
            });
        }
        let consumed = self.dp_session_cache_model
            && self.pd_disaggregation
            && self.decode_policy.as_deref() == Some("dp_session");
        if self.dp_session_cache_ctx_weight != 0.0 && !consumed {
            return Err(ConfigError::IncompatibleConfig {
                reason: "--dp-session-cache-ctx-weight needs --dp-session-cache-model and the \
                         P/D decode policy dp_session"
                    .to_string(),
            });
        }
        Ok(())
    }

    pub fn to_router_config(
        &self,
        prefill_urls: Vec<(String, Option<u16>)>,
    ) -> ConfigResult<RouterConfig> {
        self.validate_tls_args()?;
        self.validate_dp_session_cache_args()?;

        // Determine routing mode based on PD disaggregation flag
        let encode = EncodeConfig {
            urls: self.encode.clone(),
            policy: self.encode_policy.as_ref().map(|p| self.parse_policy(p)),
            timeout_secs: self.encode_timeout_secs,
        };
        let mode = if self.pd_disaggregation {
            RoutingMode::PrefillDecode {
                prefill_urls,
                decode_urls: self.decode.clone(),
                prefill_policy: self.prefill_policy.as_ref().map(|p| self.parse_policy(p)),
                decode_policy: self.decode_policy.as_ref().map(|p| self.parse_policy(p)),
                encode,
            }
        } else if !encode.is_empty() {
            return Err(ConfigError::IncompatibleConfig {
                reason: "Encode workers require prefill-decode mode".to_string(),
            });
        } else {
            RoutingMode::Regular {
                worker_urls: self.worker_urls.clone(),
            }
        };

        let policy = self.parse_policy(&self.policy);
        let atom_pd_rank_mapping_policy = self
            .atom_pd_rank_mapping_policy
            .parse::<AtomPdRankMappingPolicy>()
            .map_err(|reason| ConfigError::InvalidValue {
                field: "atom_pd_rank_mapping_policy".to_string(),
                value: self.atom_pd_rank_mapping_policy.clone(),
                reason,
            })?;

        let metrics = Some(MetricsConfig {
            port: self.prometheus_port,
            host: self.prometheus_host.clone(),
        });

        let mut all_urls = Vec::new();
        match &mode {
            RoutingMode::Regular { worker_urls } => {
                all_urls.extend(worker_urls.clone());
            }
            RoutingMode::PrefillDecode {
                prefill_urls,
                decode_urls,
                encode,
                ..
            } => {
                for (url, _) in prefill_urls {
                    all_urls.push(url.clone());
                }
                all_urls.extend(decode_urls.clone());
                all_urls.extend(encode.urls.clone());
            }
        }
        let connection_mode = Self::determine_connection_mode(&all_urls);

        let builder = RouterConfig::builder();
        #[cfg(feature = "ext-proc")]
        let builder = builder.ext_proc(self.ext_proc.clone());

        builder
            .mode(mode)
            .backend(self.backend.into())
            .vllm_kv_connector(self.vllm_kv_connector.parse().map_err(|reason| {
                ConfigError::InvalidValue {
                    field: "vllm_kv_connector".to_string(),
                    value: self.vllm_kv_connector.clone(),
                    reason,
                }
            })?)
            .vllm_moriio_peers(
                self.vllm_moriio_peers
                    .as_deref()
                    .map(serde_json::from_str)
                    .transpose()
                    .map_err(|error| ConfigError::ValidationFailed {
                        reason: format!("Invalid MoRIIO WRITE peers: {error}"),
                    })?
                    .unwrap_or_default(),
            )
            .atom_pd_rank_mapping_policy(atom_pd_rank_mapping_policy)
            .atom_pd_concurrent(self.atom_pd_concurrent)
            .policy(policy)
            .connection_mode(connection_mode)
            .host(&self.host)
            .port(self.port)
            .max_payload_size(self.max_payload_size)
            .request_timeout_secs(self.request_timeout_secs)
            .worker_startup_timeout_secs(self.worker_startup_timeout_secs)
            .worker_startup_check_interval_secs(self.worker_startup_check_interval)
            .prepare_pool(self.prepare_pool.clone())
            .fastokens(self.fastokens.clone())
            .max_concurrent_requests(self.max_concurrent_requests)
            .queue_size(self.queue_size)
            .queue_timeout_secs(self.queue_timeout_secs)
            .retry_config(RetryConfig {
                max_retries: self.retry_max_retries,
                initial_backoff_ms: self.retry_initial_backoff_ms,
                max_backoff_ms: self.retry_max_backoff_ms,
                backoff_multiplier: self.retry_backoff_multiplier,
                jitter_factor: self.retry_jitter_factor,
            })
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: self.cb_failure_threshold,
                success_threshold: self.cb_success_threshold,
                timeout_duration_secs: self.cb_timeout_duration_secs,
                window_duration_secs: self.cb_window_duration_secs,
            })
            .health_check_config(HealthCheckConfig {
                failure_threshold: self.health_failure_threshold,
                success_threshold: self.health_success_threshold,
                timeout_secs: self.health_check_timeout_secs,
                check_interval_secs: self.health_check_interval_secs,
                endpoint: self.health_check_endpoint.clone(),
                disable_health_check: self.disable_health_check,
            })
            .tokenizer_cache(TokenizerCacheConfig {
                enable_l0: self.tokenizer_cache_enable_l0,
                l0_max_entries: self.tokenizer_cache_l0_max_entries,
                enable_l1: self.tokenizer_cache_enable_l1,
                l1_max_memory: self.tokenizer_cache_l1_max_memory,
            })
            .log_level(&self.log_level)
            .maybe_api_key(self.api_key.as_ref())
            .maybe_metrics(metrics)
            .maybe_log_dir(self.log_dir.as_ref())
            .maybe_request_id_headers(
                (!self.request_id_headers.is_empty()).then(|| self.request_id_headers.clone()),
            )
            .maybe_rate_limit_tokens_per_second(self.rate_limit_tokens_per_second)
            .maybe_model_path(self.model_path.as_ref())
            .maybe_tokenizer_path(self.tokenizer_path.as_ref())
            .maybe_chat_template(self.chat_template.as_ref())
            .maybe_reasoning_parser(self.reasoning_parser.as_ref())
            .maybe_tool_call_parser(self.tool_call_parser.as_ref())
            .dp_aware(self.dp_aware)
            .kv_events(self.kv_events)
            .kv_event_sources(self.kv_event_source.clone())
            .mooncake_admin_port(self.mooncake_admin_port)
            .kv_storage_deadline_ms(self.kv_storage_deadline_ms)
            .kv_storage_sources(self.kv_storage_source.clone())
            .kv_storage_weight(self.kv_storage_weight)
            .retries(!self.disable_retries)
            .circuit_breaker(!self.disable_circuit_breaker)
            .atom_grpc_session(self.atom_grpc_session)
            .build()
    }

    pub fn to_server_config(&self, router_config: RouterConfig) -> ServerConfig {
        let prometheus_config = Some(PrometheusConfig {
            port: self.prometheus_port,
            host: self.prometheus_host.clone(),
            duration_buckets: if self.prometheus_duration_buckets.is_empty() {
                None
            } else {
                Some(self.prometheus_duration_buckets.clone())
            },
        });

        ServerConfig {
            host: self.host.clone(),
            port: self.port,
            router_config,
            max_payload_size: self.max_payload_size,
            log_dir: self.log_dir.clone(),
            log_level: Some(self.log_level.clone()),
            json_log: self.json_log,
            route_log_sample_rate: self.route_log_sample_rate,
            prometheus_config,
            request_timeout_secs: self.request_timeout_secs,
            request_id_headers: if self.request_id_headers.is_empty() {
                None
            } else {
                Some(self.request_id_headers.clone())
            },
            shutdown_grace_period_secs: self.shutdown_grace_period_secs,
            tls: self
                .tls_cert_path
                .as_ref()
                .zip(self.tls_key_path.as_ref())
                .map(|(cert_path, key_path)| ServerTlsConfig {
                    cert_path: cert_path.clone(),
                    key_path: key_path.clone(),
                }),
            atom_bridge_runtime: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_moriio_write_peer_json_reaches_validated_config() {
        let peers = r#"[{"url":"http://p:8000","host":"p","handshake_port":6300,"notify_port":6400,"tp_size":1,"dp_size":1},{"url":"http://d:8000","host":"d","handshake_port":6308,"notify_port":6408,"tp_size":1,"dp_size":4}]"#;
        let mut args = CliArgs::try_parse_from([
            "atomesh",
            "--backend",
            "vllm",
            "--pd-disaggregation",
            "--decode",
            "http://d:8000",
            "--vllm-kv-connector",
            "moriio-write",
            "--vllm-moriio-peers",
            peers,
        ])
        .unwrap();
        let urls = vec![("http://p:8000".to_string(), None)];
        let config = args.to_router_config(urls.clone()).unwrap();
        assert_eq!(
            config.vllm_kv_connector,
            crate::config::VllmKvConnector::MoriioWrite
        );
        assert_eq!(config.vllm_moriio_peers[1].dp_size, 4);
        args.vllm_moriio_peers = Some("invalid-json".into());
        assert!(args.to_router_config(urls).is_err());
    }

    #[test]
    fn route_log_sample_rate_must_be_a_fraction() {
        let parse = |rate: &str| {
            CliArgs::try_parse_from(["atomesh", &format!("--route-log-sample-rate={rate}")])
                .map(|args| args.route_log_sample_rate)
        };
        assert_eq!(parse("0.25").unwrap(), 0.25);
        for rate in ["-1", "2", "NaN"] {
            assert!(parse(rate).is_err(), "{rate} was accepted");
        }
    }

    #[test]
    fn atom_pd_concurrent_flag_maps_to_router_config() {
        let parse = |args: &[&str]| {
            CliArgs::try_parse_from(args)
                .unwrap()
                .to_router_config(Vec::new())
                .unwrap()
        };
        assert!(!parse(&["atomesh"]).atom_pd_concurrent);
        assert!(!CliArgs::default().atom_pd_concurrent);
        let config = parse(&["atomesh", "--backend", "atom", "--atom-pd-concurrent"]);
        assert!(config.atom_pd_concurrent && config.atom_pd_concurrent_dispatch());
        // The flag has no effect off the ATOM backend.
        let config = parse(&["atomesh", "--backend", "sglang", "--atom-pd-concurrent"]);
        assert!(config.atom_pd_concurrent && !config.atom_pd_concurrent_dispatch());
    }

    #[test]
    fn cli_prepare_options_map_to_router_config() {
        let args = CliArgs::try_parse_from([
            "atomesh",
            "--prepare-workers",
            "2",
            "--prepare-queue-capacity",
            "6",
            "--prepare-queue-timeout-ms",
            "100",
            "--prepare-timeout-ms",
            "2000",
            "--prepare-max-tokenize-bytes",
            "8192",
        ])
        .unwrap();
        let config = args.to_router_config(Vec::new()).unwrap();
        assert_eq!(
            config.prepare_pool,
            crate::config::PreparePoolConfig {
                workers: Some(2),
                queue_capacity: Some(6),
                queue_timeout_ms: 100,
                prepare_timeout_ms: 2000,
                max_tokenize_bytes: Some(8192),
            }
        );
        assert_eq!(config.resolved_prepare_pool().unwrap().queue_capacity, 6);

        // Common prepare options and legacy ext-proc options keep separate ids,
        // and the common options win once both are resolved.
        #[cfg(feature = "ext-proc")]
        {
            let args = CliArgs::try_parse_from([
                "atomesh",
                "--ext-proc",
                "--ext-proc-parser-concurrency",
                "4",
                "--prepare-workers",
                "1",
                "--ext-proc-max-tokenize-bytes",
                "4096",
                "--prepare-max-tokenize-bytes",
                "8192",
            ])
            .unwrap();
            assert_eq!(args.ext_proc.parser_concurrency, Some(4));
            assert_eq!(args.ext_proc.max_tokenize_bytes, Some(4096));
            assert_eq!(args.prepare_pool.workers, Some(1));
            assert_eq!(args.prepare_pool.max_tokenize_bytes, Some(8192));
            let config = args.to_router_config(Vec::new()).unwrap();
            assert_eq!(config.resolved_prepare_workers(), 1);
            assert_eq!(config.resolved_prepare_pool().unwrap().queue_capacity, 10);
            assert_eq!(config.resolved_max_tokenize_bytes(), 8192);
        }
    }

    #[test]
    fn atom_grpc_session_reaches_the_router_config() {
        let session = |args: &[&str]| {
            let args = CliArgs::try_parse_from(args).unwrap();
            args.to_router_config(Vec::new()).unwrap().atom_grpc_session
        };
        assert!(!session(&["atomesh"]));
        assert!(session(&["atomesh", "--atom-grpc-session"]));
    }

    #[test]
    fn cli_kv_storage_options_map_to_router_config() {
        let args = CliArgs::try_parse_from([
            "atomesh",
            "--kv-storage-weight",
            "0.5",
            "--kv-storage-deadline-ms",
            "7",
        ])
        .unwrap();
        let config = args.to_router_config(Vec::new()).unwrap();
        assert_eq!(config.kv_storage_weight, 0.5);
        assert_eq!(config.kv_storage_deadline_ms, 7);
    }

    #[test]
    fn cli_kv_storage_sources_map_to_router_config() {
        let source = |id: &str| {
            format!(
                r#"{{"id":"{id}","model":"m","backend":{{"mooncake_admin":["http://10.0.0.9:20472"]}},"key_rule":{{"vllm_block":{{"key_prefix":"m@tp_rank:0@pcp0@dcp0@pp_rank:0@group:4","seed":"0","hash_block_tokens":8,"block_tokens":128}}}},"readers":["http://10.0.0.5:*"]}}"#
            )
        };
        let (first, second) = (source("p-store"), source("q-store"));
        let flags = ["atomesh", "--kv-events", "--kv-storage-source", &first];
        let args =
            CliArgs::try_parse_from(flags.into_iter().chain(["--kv-storage-source", &second]));
        let config = args.unwrap().to_router_config(Vec::new()).unwrap();
        let ids: Vec<&str> = (config.kv_storage_sources.iter())
            .map(|source| source.id.as_str())
            .collect();
        assert_eq!(ids, ["p-store", "q-store"]);
        // One the router could not read is refused on the command line.
        for bad in [
            "{}".to_string(),
            first.replace(r#""hash_block_tokens":8"#, r#""hash_block_tokens":5"#),
            first.replace(r#"["http://10.0.0.5:*"]"#, "[]"),
        ] {
            let args = CliArgs::try_parse_from(["atomesh", "--kv-storage-source", &bad]);
            assert!(args.is_err(), "{bad}");
        }
        // Declared stores are read with --kv-events, each under its own id.
        let no_events = CliArgs::try_parse_from(["atomesh", "--kv-storage-source", &first]);
        let twice = flags.into_iter().chain(["--kv-storage-source", &first]);
        for refused in [no_events, CliArgs::try_parse_from(twice)] {
            let error = refused.unwrap().to_router_config(Vec::new()).unwrap_err();
            assert!(error.to_string().contains("kv_storage_sources"), "{error}");
        }
        assert!(CliArgs::default().kv_storage_source.is_empty());
    }

    #[test]
    fn cli_kv_event_sources_map_to_router_config() {
        let source = |port: u16, rank: u32| {
            format!(
                r#"{{"worker":"grpc://10.0.0.5:{port}","rank":{rank},"endpoint":"tcp://*:5557","block_size":128}}"#
            )
        };
        let (first, second) = (source(31001, 0), source(31002, 1));
        let flags = ["atomesh", "--kv-events", "--kv-event-source", &first];
        let args = CliArgs::try_parse_from(flags.into_iter().chain(["--kv-event-source", &second]));
        let config = args.unwrap().to_router_config(Vec::new()).unwrap();
        let declared: Vec<(&str, u32)> = (config.kv_event_sources.iter())
            .map(|source| (source.worker.as_str(), source.rank))
            .collect();
        assert_eq!(
            declared,
            [("grpc://10.0.0.5:31001", 0), ("grpc://10.0.0.5:31002", 1)]
        );
        // One the router could not follow is refused on the command line.
        for bad in [
            "{}".to_string(),
            first.replace(r#""block_size":128"#, r#""block_size":0"#),
            first.replace("tcp://*:5557", "*:5557"),
            first.replace("grpc://10.0.0.5:31001", "grpc://10.0.0.5:31001@0"),
            first.replace(r#""rank":0"#, r#""rank":0,"dp_rank":1"#),
        ] {
            let args = CliArgs::try_parse_from(["atomesh", "--kv-event-source", &bad]);
            assert!(args.is_err(), "{bad}");
        }
        // Declared sources are followed with --kv-events, one for a rank of a worker.
        let no_events = CliArgs::try_parse_from(["atomesh", "--kv-event-source", &first]);
        let twice = flags.into_iter().chain(["--kv-event-source", &first]);
        for refused in [no_events, CliArgs::try_parse_from(twice)] {
            let error = refused.unwrap().to_router_config(Vec::new()).unwrap_err();
            assert!(error.to_string().contains("kv_event_sources"), "{error}");
        }
        assert!(CliArgs::default().kv_event_source.is_empty());
    }

    #[test]
    fn cli_fastokens_options_map_to_router_config() {
        let args = CliArgs::try_parse_from([
            "atomesh",
            "--fastokens-models",
            "deepseek-ai/DeepSeek-V4.1-Flash,/models/qwen",
            "--fastokens-strict",
            "--fastokens-max-tokenize-bytes",
            "1000",
            "--fastokens-segment-cache-mb",
            "2",
        ])
        .unwrap();
        let config = args.to_router_config(Vec::new()).unwrap();
        assert_eq!(
            config.fastokens,
            crate::config::FastokensConfig {
                models: vec![
                    "deepseek-ai/DeepSeek-V4.1-Flash".into(),
                    "/models/qwen".into()
                ],
                strict: true,
                max_tokenize_bytes: Some(1000),
                segment_cache_mb: Some(2),
            }
        );
        assert_eq!(config.resolved_fastokens_max_tokenize_bytes(), 1000);
        assert_eq!(config.fastokens.segment_cache_bytes(), 2 << 20);
        assert!(config
            .fastokens
            .covers("deepseek-ai/DeepSeek-V4.1-Flash", "/elsewhere"));
        assert!(config.fastokens.covers("qwen", "/models/qwen"));
        assert!(!config.fastokens.covers("qwen", "/models/qwen2"));

        // Without the options no model encodes with fastokens, its limit
        // follows a larger prepare limit, and its segment cache has 1 GiB.
        let args =
            CliArgs::try_parse_from(["atomesh", "--prepare-max-tokenize-bytes", "100000000"])
                .unwrap();
        let config = args.to_router_config(Vec::new()).unwrap();
        assert!(!config.fastokens.covers("any", "any"));
        assert_eq!(config.fastokens.segment_cache_bytes(), 1 << 30);
        assert_eq!(config.resolved_fastokens_max_tokenize_bytes(), 100_000_000);
        let config = CliArgs::try_parse_from(["atomesh", "--fastokens-models", "*"])
            .unwrap()
            .to_router_config(Vec::new())
            .unwrap();
        assert!(config.fastokens.covers("any", "any"));
        assert_eq!(
            config.resolved_fastokens_max_tokenize_bytes(),
            crate::config::DEFAULT_FASTOKENS_MAX_TOKENIZE_BYTES
        );
    }

    #[test]
    fn parse_policy_accepts_dp_sticky() {
        let args = CliArgs::default();
        assert!(matches!(
            args.parse_policy("dp_sticky"),
            PolicyConfig::DpSticky { .. }
        ));
    }

    #[test]
    fn cli_accepts_dp_sticky_as_main_policy() {
        let cli = Cli::try_parse_from(["atomesh", "launch", "--policy", "dp_sticky"])
            .expect("dp_sticky should be accepted as a main policy");

        let args = match cli.command {
            Some(Commands::Launch { args }) => args,
            None => cli.router_args,
        };

        assert_eq!(args.policy, "dp_sticky");
        assert!(matches!(
            args.parse_policy(&args.policy),
            PolicyConfig::DpSticky { .. }
        ));
    }

    #[test]
    fn cli_accepts_dp_sticky_for_pd_specific_policies() {
        let cli = Cli::try_parse_from([
            "atomesh",
            "launch",
            "--pd-disaggregation",
            "--prefill-policy",
            "dp_sticky",
            "--decode-policy",
            "dp_sticky",
        ])
        .expect("dp_sticky should be accepted for PD-specific policies");

        let args = match cli.command {
            Some(Commands::Launch { args }) => args,
            None => cli.router_args,
        };

        assert_eq!(args.prefill_policy.as_deref(), Some("dp_sticky"));
        assert_eq!(args.decode_policy.as_deref(), Some("dp_sticky"));
        assert!(matches!(
            args.parse_policy(args.prefill_policy.as_deref().unwrap()),
            PolicyConfig::DpSticky { .. }
        ));
        assert!(matches!(
            args.parse_policy(args.decode_policy.as_deref().unwrap()),
            PolicyConfig::DpSticky { .. }
        ));
    }

    #[test]
    fn cli_encode_urls_and_policy_reach_router_config() {
        let parse = |backend: &str| {
            let cli = Cli::try_parse_from([
                "atomesh",
                "launch",
                "--pd-disaggregation",
                "--backend",
                backend,
                "--decode",
                "http://decode:8000",
                "--encode",
                "http://encode1:8000",
                "--encode",
                "http://encode2:8000",
                "--encode-policy",
                "round_robin",
                "--encode-timeout-secs",
                "7",
            ])
            .expect("--encode and --encode-policy should parse");
            match cli.command {
                Some(Commands::Launch { args }) => args,
                None => cli.router_args,
            }
        };
        let prefill = || vec![("http://prefill:8000".to_string(), None)];
        let config = parse("atom").to_router_config(prefill()).unwrap();
        let RoutingMode::PrefillDecode { encode, .. } = &config.mode else {
            panic!("expected prefill-decode mode");
        };
        assert_eq!(
            encode.urls,
            vec!["http://encode1:8000", "http://encode2:8000"]
        );
        assert!(matches!(encode.policy, Some(PolicyConfig::RoundRobin)));
        assert_eq!(encode.timeout_secs, 7);
        assert_eq!(config.mode.worker_count(), 4);

        // Only the HTTP PD router of the atom backend sends to encode workers.
        assert!(parse("vllm").to_router_config(prefill()).is_err());

        let regular = CliArgs {
            encode: vec!["http://encode1:8000".to_string()],
            ..CliArgs::default()
        };
        assert!(regular.to_router_config(Vec::new()).is_err());
    }

    #[test]
    fn dp_session_counts_sent_room_and_stay_slack_only_when_asked() {
        let parse = |flags: &str| {
            let cli = Cli::try_parse_from(flags.split_whitespace()).unwrap();
            cli.router_args.parse_policy("dp_session")
        };
        let off = parse("atomesh --pd-disaggregation --decode-policy dp_session");
        assert!(matches!(
            off,
            PolicyConfig::DpSession {
                sent_room: false,
                stay_slack: 0,
                cache: None,
                late_bind: false,
            }
        ));
        // Off writes the config it wrote before the flags existed.
        let json = serde_json::to_string(&off).unwrap();
        assert_eq!(json, r#"{"type":"dp_session"}"#);
        let on = parse(
            "atomesh --pd-disaggregation --decode-policy dp_session --dp-session-sent-room \
             --dp-session-stay-slack 4",
        );
        let json = serde_json::to_string(&on).unwrap();
        assert_eq!(
            json,
            r#"{"type":"dp_session","sent_room":true,"stay_slack":4}"#
        );
        let parsed: PolicyConfig = serde_json::from_str(&json).unwrap();
        assert!(matches!(
            parsed,
            PolicyConfig::DpSession {
                sent_room: true,
                stay_slack: 4,
                cache: None,
                late_bind: false,
            }
        ));
    }

    #[test]
    fn dp_session_cache_model_and_late_binding_are_off_unless_asked() {
        let policy = |flags: &str| {
            let cli = Cli::try_parse_from(flags.split_whitespace()).unwrap();
            serde_json::to_string(&cli.router_args.parse_policy("dp_session")).unwrap()
        };
        let b3g = "atomesh --pd-disaggregation --decode-policy dp_session --dp-session-sent-room \
                   --dp-session-stay-slack 4";
        // Off, the config is the one B3g ran, written as before the flags existed.
        assert_eq!(
            policy(b3g),
            r#"{"type":"dp_session","sent_room":true,"stay_slack":4}"#
        );
        let on = policy(&format!(
            "{b3g} --dp-session-cache-model --dp-session-late-bind \
             --dp-session-cache-row-tokens 8192 --dp-session-cache-pool-scale 0.95"
        ));
        let cache =
            r#""cache":{"unit_tokens":256,"row_tokens":8192,"warm_tokens":4096,"pool_scale":0.95}"#;
        let expected = format!(
            r#"{{"type":"dp_session","sent_room":true,"stay_slack":4,{cache},"late_bind":true}}"#
        );
        assert_eq!(on, expected);
        let parsed: PolicyConfig = serde_json::from_str(&on).unwrap();
        assert_eq!(serde_json::to_string(&parsed).unwrap(), expected);
    }

    #[test]
    fn dp_sticky_rebalances_only_when_asked() {
        let parse = |flags: &str| {
            let cli = Cli::try_parse_from(flags.split_whitespace()).unwrap();
            cli.router_args.parse_policy("dp_sticky")
        };
        let PolicyConfig::DpSticky {
            request_token_equivalent,
            rebalance_factor,
            rebalance_slack,
        } = parse("atomesh --pd-disaggregation --prefill-policy dp_sticky")
        else {
            panic!("dp_sticky");
        };
        assert_eq!(
            (request_token_equivalent, rebalance_factor, rebalance_slack),
            (512, None, 0)
        );
        let PolicyConfig::DpSticky {
            request_token_equivalent,
            rebalance_factor,
            rebalance_slack,
        } = parse(
            "atomesh --pd-disaggregation --prefill-policy dp_sticky \
             --agentic-request-token-equivalent 256 --dp-sticky-rebalance-factor 2.5 \
             --dp-sticky-rebalance-slack 65536",
        )
        else {
            panic!("dp_sticky");
        };
        assert_eq!(
            (request_token_equivalent, rebalance_factor, rebalance_slack),
            (256, Some(2.5), 65536)
        );
    }

    #[test]
    fn dp_session_cache_context_term_is_off_unless_asked_and_needs_the_cache_model() {
        use crate::config::DpSessionCacheConfig;
        // A config written before the context fields reads as the term off and writes the same.
        let old = r#"{"unit_tokens":256,"row_tokens":8192,"warm_tokens":4096,"pool_scale":0.95}"#;
        let cfg: DpSessionCacheConfig = serde_json::from_str(old).unwrap();
        let ctx =
            |cfg: &DpSessionCacheConfig| (cfg.ctx_weight, cfg.ctx_temp_ms, cfg.ctx_ms_per_mtok);
        assert_eq!(ctx(&cfg), (0.0, 0.5, 1.0));
        assert_eq!(serde_json::to_string(&cfg).unwrap(), old);
        let flags =
            "atomesh --pd-disaggregation --decode-policy dp_session --dp-session-cache-model \
                     --dp-session-cache-ctx-weight 200 --dp-session-cache-ctx-temp-ms 0.25 \
                     --dp-session-cache-ctx-ms-per-mtok 1.0235";
        let cli = Cli::try_parse_from(flags.split_whitespace()).unwrap();
        let PolicyConfig::DpSession {
            cache: Some(cache), ..
        } = cli.router_args.parse_policy("dp_session")
        else {
            panic!("dp_session with the cache model");
        };
        assert_eq!(ctx(&cache), (200.0, 0.25, 1.0235));
        let json = serde_json::to_string(&cache).unwrap();
        let tail = r#""ctx_weight":200.0,"ctx_temp_ms":0.25,"ctx_ms_per_mtok":1.0235}"#;
        assert!(json.ends_with(tail), "{json}");
        assert_eq!(
            serde_json::from_str::<DpSessionCacheConfig>(&json).unwrap(),
            *cache
        );
        // Without the model the weight would be dropped: refused.
        let refused = |flags: &[&str]| {
            let args = CliArgs::try_parse_from(flags).unwrap();
            args.to_router_config(Vec::new())
                .err()
                .map(|error| error.to_string())
        };
        let lost = refused(&["atomesh", "--dp-session-cache-ctx-weight", "200"]);
        assert!(lost.is_some_and(|error| error.contains("--dp-session-cache-model")));
        let weighted = "atomesh --pd-disaggregation --dp-session-cache-model \
                        --dp-session-cache-ctx-weight 200";
        let args = |extra: &str| -> Vec<String> {
            format!("{weighted} {extra}")
                .split_whitespace()
                .map(String::from)
                .collect()
        };
        let refused = |extra: &str| {
            let args = CliArgs::try_parse_from(args(extra)).unwrap();
            args.validate_dp_session_cache_args().is_err()
        };
        // The default decode policy, or a decode policy outside P/D, would drop it.
        assert!(refused(""));
        assert!(refused("--decode-policy cache_aware"));
        let regular = CliArgs::try_parse_from(
            "atomesh --decode-policy dp_session --dp-session-cache-model \
             --dp-session-cache-ctx-weight 200"
                .split_whitespace(),
        )
        .unwrap();
        assert!(regular.validate_dp_session_cache_args().is_err());
        // The decode pool's dp_session consumes it.
        assert!(!refused("--decode-policy dp_session"));
    }

    #[test]
    fn dp_session_instance_group_is_per_url_unless_asked_and_needs_the_cache_model() {
        let policy = |flags: &str| {
            let cli = Cli::try_parse_from(flags.split_whitespace()).unwrap();
            cli.router_args.parse_policy("dp_session")
        };
        let base =
            "atomesh --pd-disaggregation --decode-policy dp_session --dp-session-cache-model";
        let PolicyConfig::DpSession {
            cache: Some(off), ..
        } = policy(base)
        else {
            panic!("dp_session with the cache model");
        };
        assert!(!off.group_all);
        assert!(!serde_json::to_string(&off).unwrap().contains("group_all"));
        let PolicyConfig::DpSession {
            cache: Some(all), ..
        } = policy(&format!("{base} --dp-session-instance-group all"))
        else {
            panic!("dp_session with the cache model");
        };
        assert!(all.group_all);
        let json = serde_json::to_string(&all).unwrap();
        assert!(json.ends_with(r#""group_all":true}"#), "{json}");
        let args = ["atomesh", "--dp-session-instance-group", "all"];
        let refused = CliArgs::try_parse_from(args)
            .unwrap()
            .to_router_config(Vec::new());
        assert!(refused.is_err_and(|e| e.to_string().contains("--dp-session-cache-model")));
        assert!(CliArgs::try_parse_from(["atomesh", "--dp-session-instance-group", "x"]).is_err());
    }

    #[test]
    fn cli_accepts_agentic_with_its_request_weight() {
        let flags = "atomesh --pd-disaggregation --prefill-policy agentic \
                     --agentic-request-token-equivalent 256";
        let cli = Cli::try_parse_from(flags.split_whitespace());
        let args = cli.expect("agentic is a prefill policy").router_args;
        let expected = PolicyConfig::Agentic {
            request_token_equivalent: 256,
            eviction_interval_secs: 120,
            max_tree_size: 67108864,
        };
        let parsed = args.parse_policy(args.prefill_policy.as_deref().unwrap());
        assert_eq!(format!("{parsed:?}"), format!("{expected:?}"));
    }
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            #[cfg(feature = "ext-proc")]
            ext_proc: Default::default(),
            prepare_pool: Default::default(),
            fastokens: Default::default(),
            host: "0.0.0.0".to_string(),
            port: 30000,
            worker_urls: Vec::new(),
            policy: "cache_aware".to_string(),
            cache_threshold: 0.3,
            balance_abs_threshold: 64,
            balance_rel_threshold: 1.5,
            eviction_interval: 120,
            max_tree_size: 67_108_864,
            prefix_token_count: 256,
            prefix_hash_load_factor: 1.25,
            agentic_request_token_equivalent: crate::policies::DEFAULT_REQUEST_TOKEN_EQUIVALENT,
            dp_sticky_rebalance_factor: None,
            dp_sticky_rebalance_slack: 0,
            dp_session_sent_room: false,
            dp_session_stay_slack: 0,
            dp_session_cache_model: false,
            dp_session_cache_row_tokens: 16384,
            dp_session_cache_warm_tokens: 4096,
            dp_session_cache_unit_tokens: 256,
            dp_session_cache_pool_scale: 1.0,
            dp_session_cache_ctx_weight: 0.0,
            dp_session_cache_ctx_temp_ms: 0.5,
            dp_session_cache_ctx_ms_per_mtok: 1.0,
            dp_session_instance_group: "url".to_string(),
            dp_session_late_bind: false,
            dp_aware: false,
            kv_events: false,
            kv_event_source: Vec::new(),
            mooncake_admin_port: 9003,
            kv_storage_deadline_ms: 3,
            kv_storage_source: Vec::new(),
            kv_storage_weight: 0.0,
            pd_disaggregation: false,
            decode: Vec::new(),
            prefill_policy: None,
            decode_policy: None,
            encode: Vec::new(),
            encode_policy: None,
            encode_timeout_secs: 30,
            atom_pd_rank_mapping_policy: "none".to_string(),
            atom_pd_concurrent: false,
            worker_startup_timeout_secs: 1800,
            worker_startup_check_interval: 30,
            log_dir: None,
            log_level: "info".to_string(),
            json_log: false,
            route_log_sample_rate: 0.0,
            prometheus_port: 29_000,
            prometheus_host: "0.0.0.0".to_string(),
            prometheus_duration_buckets: Vec::new(),
            request_id_headers: Vec::new(),
            request_timeout_secs: 1800,
            shutdown_grace_period_secs: 180,
            max_payload_size: 536_870_912,
            max_concurrent_requests: -1,
            queue_size: 100,
            queue_timeout_secs: 60,
            rate_limit_tokens_per_second: None,
            retry_max_retries: 5,
            retry_initial_backoff_ms: 50,
            retry_max_backoff_ms: 30_000,
            retry_backoff_multiplier: 1.5,
            retry_jitter_factor: 0.2,
            disable_retries: false,
            cb_failure_threshold: 10,
            cb_success_threshold: 3,
            cb_timeout_duration_secs: 60,
            cb_window_duration_secs: 120,
            disable_circuit_breaker: false,
            health_failure_threshold: 3,
            health_success_threshold: 2,
            health_check_timeout_secs: 5,
            health_check_interval_secs: 60,
            health_check_endpoint: "/health".to_string(),
            disable_health_check: false,
            model_path: None,
            tokenizer_path: None,
            chat_template: None,
            tokenizer_cache_enable_l0: false,
            tokenizer_cache_l0_max_entries: 10_000,
            tokenizer_cache_enable_l1: false,
            tokenizer_cache_l1_max_memory: 52_428_800,
            reasoning_parser: None,
            tool_call_parser: None,
            backend: Backend::Sglang,
            atom_grpc_session: false,
            vllm_kv_connector: "mooncake".to_string(),
            vllm_moriio_peers: None,
            api_key: None,
            tls_cert_path: None,
            tls_key_path: None,
        }
    }
}
