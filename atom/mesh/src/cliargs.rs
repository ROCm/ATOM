use clap::{ArgAction, Parser, Subcommand, ValueEnum};

use crate::{
    config::{
        AtomPdRankMappingPolicy, BackendType, CircuitBreakerConfig, ConfigError, ConfigResult,
        EncodeConfig, HealthCheckConfig, LeastLoadOrder, MetricsConfig, PolicyConfig, RetryConfig,
        RouterConfig, RoutingMode, SessionAffinityConfig, SessionParentMode, TokenizerCacheConfig,
        DEFAULT_SESSION_AFFINITY_MAX_ENTRIES, DEFAULT_SESSION_AFFINITY_TTL_SECS,
        DEFAULT_SESSION_ID_HEADERS,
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
        value_parser = ["random", "round_robin", "dp_sticky", "cache_aware", "power_of_two", "prefix_hash", "agentic", "least_load"],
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

    /// Tokens the agentic, dp_sticky (prefill) and least_load (`tokens` order) policies
    /// charge per in-flight request; keep it equal to the engine's ATOM_DP_LB_REQ_EQUIV
    #[arg(long, default_value_t = crate::policies::DEFAULT_REQUEST_TOKEN_EQUIVALENT, help_heading = "Routing Policy")]
    pub agentic_request_token_equivalent: u64,

    /// With --kv-storage-weight above 0, tokens agentic charges a worker whose engine
    /// would load part of the prompt from the store it reads, once a request whatever
    /// the load's size: a request leaves a worker whose device cache holds all the store
    /// does of its prefix only for a queue longer than a load. 0 charges none
    #[arg(long, default_value_t = 0, help_heading = "Routing Policy")]
    pub agentic_store_load_cost: u64,

    /// The most tokens agentic charges one request to its worker's prefill queue: what
    /// the engine gives a long prompt of one step (vLLM's --long-prefill-token-threshold).
    /// 0 charges all the request computes
    #[arg(long, default_value_t = 0, help_heading = "Routing Policy")]
    pub agentic_prefill_charge_cap: u64,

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

    /// What least_load compares first: `tokens` (the prompt tokens charged to a
    /// worker's decode plus the request-equivalent per in-flight request, the
    /// engine's least_tokens) or `requests` (in-flight requests, then those tokens,
    /// the engine's least_requests: the DP ranks of one decode engine step together)
    #[arg(long, default_value_t = LeastLoadOrder::Tokens, help_heading = "Routing Policy")]
    pub least_load_order: LeastLoadOrder,
    /// dp_sticky in a decode or regular pool: move an established session (inherited
    /// ones too), at its next request, to the least-loaded worker when its worker
    /// carries at least this many in-flight requests more. The move costs the
    /// session's prefix cache. Must be >= 1; unset never moves a session. Taken
    /// by `--policy dp_sticky` (and by a dp_sticky a worker's policy label
    /// selects under it) and `--decode-policy dp_sticky`; with another main
    /// policy, a label-selected dp_sticky never moves sessions
    #[arg(long, help_heading = "Routing Policy")]
    pub dp_sticky_migrate_gap: Option<usize>,

    /// With --dp-sticky-migrate-gap: every this many tokens of the prefix a session's
    /// worker caches (taken to be the longest prompt the session has sent to that
    /// worker) raise that session's gap by one, so a long session, which a move costs
    /// more, stays through a load difference that moves a short one. Must be >= 1;
    /// unset gives every session the same gap
    #[arg(
        long,
        requires = "dp_sticky_migrate_gap",
        help_heading = "Routing Policy"
    )]
    pub dp_sticky_migrate_prefix_tokens: Option<std::num::NonZeroU32>,

    /// Enable data parallelism aware scheduling
    #[arg(long, default_value_t = false, help_heading = "Routing Policy")]
    pub dp_aware: bool,

    /// With --dp-aware, the pools whose DP ranks the router addresses (comma-separated:
    /// regular, prefill, decode, encode; default every pool). An engine of a pool left out
    /// stays one worker and places requests on its own ranks (its --dp-load-balance):
    /// with --kv-events, such an engine of several ranks has none of them followed (one worker
    /// follows one rank; an engine of a single rank still is). idx2idx rank mapping needs
    /// the prefill and the decode pool. On the vLLM backend, a prefill engine of several
    /// ranks left out pairs as it does without --dp-aware: decode is given rank 0's engine id
    #[arg(
        long,
        value_delimiter = ',',
        requires = "dp_aware",
        help_heading = "Routing Policy"
    )]
    pub dp_aware_pools: Vec<String>,

    /// Follow the KV cache events each worker reports at /kv_event_sources (ATOM, vLLM;
    /// an ATOM gRPC worker reports them in GetServerInfo), or publishes where
    /// --kv-event-source says, replaying missed batches from engines that keep them
    /// (ATOM_KV_EVENTS_REPLAY_ENDPOINT); /kv_events/sources shows every subscription
    #[arg(long, default_value_t = false, help_heading = "Routing Policy")]
    pub kv_events: bool,

    /// With --kv-events, where a DP rank of a worker publishes its KV events, as JSON;
    /// repeat it for each rank. For a worker that reports none, as a vLLM one reached
    /// over gRPC (its engine starts no HTTP server):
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

    /// Headers checked in order for a session key. The first non-empty value wins.
    /// `x-correlation-id` is not included: this router uses it as a per-request id.
    /// An empty list turns session affinity off; `dp_sticky` then keys on `x-session-id`.
    /// With gRPC workers these headers and parent groups are off.
    #[arg(
        long,
        default_value_t = DEFAULT_SESSION_ID_HEADERS.join(","),
        help_heading = "Routing Policy"
    )]
    pub session_id_headers: String,

    /// Idle seconds before a session binding can be placed again.
    #[arg(long, default_value_t = DEFAULT_SESSION_AFFINITY_TTL_SECS, help_heading = "Routing Policy")]
    pub session_affinity_ttl_secs: u64,

    /// Most bindings each session table keeps. A background sweep, every 30 s
    /// or the TTL if shorter, drops idle bindings and, past it, the least
    /// recently used bindings down to 90% of it; between sweeps the table can
    /// exceed it.
    #[arg(
        long,
        default_value_t = DEFAULT_SESSION_AFFINITY_MAX_ENTRIES,
        help_heading = "Routing Policy"
    )]
    pub session_affinity_max_entries: usize,

    /// `independent` binds each session alone. `group` shares a binding across one parent's children.
    #[arg(
        long,
        default_value = "independent",
        value_parser = ["independent", "group"],
        help_heading = "Routing Policy"
    )]
    pub session_parent_mode: String,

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

    /// With --kv-events, what a token a worker's engine will copy in from the device pool of
    /// another rank of its share group (ATOM's umbp_pool) counts for in cache_aware's match
    /// rate (0 to 1), against one its own device cache holds; 0, the default, ignores
    /// share groups
    #[arg(long, default_value_t = 0.0, value_parser = parse_fraction, help_heading = "Routing Policy")]
    pub kv_share_weight: f64,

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
        value_parser = ["random", "round_robin", "dp_sticky", "cache_aware", "power_of_two", "prefix_hash", "agentic", "least_load"],
        help_heading = "PD Disaggregation"
    )]
    pub prefill_policy: Option<String>,

    /// Specific policy for decode nodes in PD mode
    #[arg(
        long,
        value_parser = ["random", "round_robin", "dp_sticky", "cache_aware", "power_of_two", "prefix_hash", "agentic", "least_load"],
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
    /// request header logs a single request regardless. HTTP and gRPC routers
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
                migrate_gap: self.dp_sticky_migrate_gap,
                migrate_prefix_tokens: self.dp_sticky_migrate_prefix_tokens,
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
                store_load_cost: self.agentic_store_load_cost,
                prefill_charge_cap: self.agentic_prefill_charge_cap,
                eviction_interval_secs: self.eviction_interval,
                max_tree_size: self.max_tree_size,
            },
            "least_load" => PolicyConfig::LeastLoad {
                request_token_equivalent: self.agentic_request_token_equivalent,
                order: self.least_load_order,
            },
            _ => PolicyConfig::RoundRobin,
        }
    }

    fn session_affinity_config(&self) -> ConfigResult<SessionAffinityConfig> {
        let parent_mode = match self.session_parent_mode.as_str() {
            "independent" => SessionParentMode::Independent,
            "group" => SessionParentMode::Group,
            other => {
                return Err(ConfigError::InvalidValue {
                    field: "session_parent_mode".to_string(),
                    value: other.to_string(),
                    reason: "expected independent or group".to_string(),
                });
            }
        };
        let session_id_headers = self
            .session_id_headers
            .split(',')
            .map(|header| header.trim().to_ascii_lowercase())
            .filter(|header| !header.is_empty())
            .collect();
        Ok(SessionAffinityConfig {
            session_id_headers,
            ttl_secs: self.session_affinity_ttl_secs,
            max_entries: self.session_affinity_max_entries,
            parent_mode,
        })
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

    pub fn to_router_config(
        &self,
        prefill_urls: Vec<(String, Option<u16>)>,
    ) -> ConfigResult<RouterConfig> {
        self.validate_tls_args()?;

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
        let session_affinity = self.session_affinity_config()?;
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
            .session_affinity(session_affinity)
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
            .dp_aware_pools(self.dp_aware_pools.clone())
            .kv_events(self.kv_events)
            .kv_event_sources(self.kv_event_source.clone())
            .mooncake_admin_port(self.mooncake_admin_port)
            .kv_storage_deadline_ms(self.kv_storage_deadline_ms)
            .kv_storage_sources(self.kv_storage_source.clone())
            .kv_storage_weight(self.kv_storage_weight)
            .kv_share_weight(self.kv_share_weight)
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
    fn dp_aware_pools_name_pools_and_need_dp_aware() {
        let parse = |args: &[&str]| {
            CliArgs::try_parse_from(args).map(|args| args.to_router_config(Vec::new()))
        };
        let pools = |args: &[&str]| parse(args).unwrap().unwrap().dp_aware_pools;
        assert!(parse(&["atomesh", "--dp-aware-pools", "prefill"]).is_err());
        // An unknown pool name is the validator's to reject (one list of names).
        assert!(
            parse(&["atomesh", "--dp-aware", "--dp-aware-pools", "ranks"])
                .unwrap()
                .is_err()
        );
        assert!(pools(&["atomesh", "--dp-aware"]).is_empty());
        assert!(CliArgs::default().dp_aware_pools.is_empty());
        assert_eq!(
            pools(&[
                "atomesh",
                "--dp-aware",
                "--dp-aware-pools",
                "prefill,encode"
            ]),
            ["prefill", "encode"]
        );
        // In P/D mode idx2idx maps a prefill rank to a decode rank: it needs both pools
        // addressed. Regular mode pairs nothing and takes the policy as it is.
        let idx2idx = |pd: bool, pools: &str| {
            let mut args = vec![
                "atomesh",
                "--backend",
                "atom",
                "--dp-aware",
                "--atom-pd-rank-mapping-policy",
                "idx2idx",
                "--dp-aware-pools",
                pools,
            ];
            if pd {
                args.extend(["--pd-disaggregation", "--decode", "http://d:8000"]);
            }
            let prefill = if pd {
                vec![("http://p:8000".to_string(), None)]
            } else {
                Vec::new()
            };
            let args = CliArgs::try_parse_from(args).unwrap();
            args.to_router_config(prefill)
        };
        assert!(idx2idx(true, "prefill").is_err());
        assert!(idx2idx(true, "decode,encode").is_err());
        assert!(idx2idx(true, "prefill,decode").is_ok());
        assert!(idx2idx(false, "regular").is_ok());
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

    /// The two weights on the command line are the `TierWeights` each cache-aware policy
    /// of the `AppContext` built from it routes by: the default policy, one a worker's
    /// `policy` label asks for by name, and one a PD router creates for a pool. Leaving
    /// either out of the `RouterConfig`, or of the tiers the context hands its policies,
    /// fails it at the defaults.
    #[tokio::test]
    async fn cli_kv_weights_fill_the_tier_weights_of_every_cache_aware_policy() {
        use crate::{
            app_context::AppContext,
            core::prepare_pool::PreparePoolRuntime,
            policies::{CacheAwarePolicy, LoadBalancingPolicy, SessionAffinityScope, TierWeights},
        };

        let flags = "atomesh --kv-events --kv-share-weight 0.5 --kv-storage-weight 0.25";
        let args = CliArgs::try_parse_from(flags.split_whitespace()).unwrap();
        let config = args.to_router_config(Vec::new()).unwrap();
        let runtime = PreparePoolRuntime::new(config.resolved_prepare_pool().unwrap()).unwrap();
        let context = AppContext::from_config(config.clone(), 5, runtime.handle())
            .await
            .unwrap();
        let registry = &context.policy_registry;
        let prefill = registry.create_pool_policy(&config.policy, SessionAffinityScope::Prefill);
        registry.set_prefill_policy(prefill);
        let policies: [std::sync::Arc<dyn LoadBalancingPolicy>; 3] = [
            registry.get_default_policy(),
            registry.on_worker_added("m", Some("cache_aware")),
            registry.get_prefill_policy(),
        ];
        for policy in policies {
            let cache_aware = policy.as_any().downcast_ref::<CacheAwarePolicy>().unwrap();
            let want = TierWeights {
                shared: 0.5,
                stored: 0.25,
            };
            assert_eq!(cache_aware.tier_weights(), Some(want));
        }
    }

    /// The weights no flag sets are `TierWeights::default()`, however the config is made.
    #[test]
    fn kv_tier_weights_default_alike_on_the_command_line_and_in_the_config() {
        use crate::policies::TierWeights;

        let parsed = CliArgs::try_parse_from(["atomesh"]).unwrap();
        let mut saved = serde_json::to_value(RouterConfig::default()).unwrap();
        for weight in ["kv_share_weight", "kv_storage_weight"] {
            assert!(saved.as_object_mut().unwrap().remove(weight).is_some());
        }
        for config in [
            parsed.to_router_config(Vec::new()).unwrap(),
            CliArgs::default().to_router_config(Vec::new()).unwrap(),
            RouterConfig::default(),
            serde_json::from_value(saved).unwrap(),
        ] {
            assert_eq!(config.kv_tier_weights(), TierWeights::default());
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

    /// The router config `atomesh launch <flags>` builds.
    fn launch_config(flags: &[&str]) -> ConfigResult<RouterConfig> {
        let cli = Cli::try_parse_from(
            ["atomesh", "launch"]
                .into_iter()
                .chain(flags.iter().copied()),
        )
        .expect("flags should parse");
        let args = match cli.command {
            Some(Commands::Launch { args }) => args,
            None => cli.router_args,
        };
        args.to_router_config(Vec::new())
    }

    #[test]
    fn cli_session_affinity_flags_reach_router_config() {
        let config = launch_config(&[
            "--session-affinity-ttl-secs",
            "14400",
            "--session-parent-mode",
            "group",
            "--session-id-headers",
            "x-session-affinity, X-Correlation-ID",
        ])
        .expect("router config");
        let affinity = config.session_affinity;
        assert_eq!(affinity.ttl_secs, 14400);
        assert_eq!(affinity.parent_mode, SessionParentMode::Group);
        assert_eq!(
            affinity.session_id_headers,
            ["x-session-affinity", "x-correlation-id"]
        );

        let off = launch_config(&["--session-id-headers", ""]).expect("router config");
        assert_eq!(off.session_settings().keys, None);
    }

    #[test]
    fn cli_rejects_zero_session_ttl_and_invalid_session_headers() {
        for (flags, field) in [
            (
                ["--session-affinity-ttl-secs", "0"],
                "session_affinity_ttl_secs",
            ),
            (
                ["--session-id-headers", "x-session-id,x session"],
                "session_id_headers",
            ),
        ] {
            let error = launch_config(&flags).expect_err("the flag should be rejected");
            assert!(error.to_string().contains(field), "{error}");
        }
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
    fn dp_sticky_rebalances_only_when_asked() {
        let parse = |flags: &str| {
            let cli = Cli::try_parse_from(flags.split_whitespace()).unwrap();
            cli.router_args.parse_policy("dp_sticky")
        };
        let PolicyConfig::DpSticky {
            request_token_equivalent,
            rebalance_factor,
            rebalance_slack,
            ..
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
            ..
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
    fn dp_sticky_migrates_only_when_asked() {
        let gap = |flags: &str| {
            let cli = Cli::try_parse_from(flags.split_whitespace()).unwrap();
            match cli.router_args.parse_policy("dp_sticky") {
                PolicyConfig::DpSticky { migrate_gap, .. } => migrate_gap,
                other => panic!("{other:?}"),
            }
        };
        assert_eq!(gap("atomesh --policy dp_sticky"), None);
        assert_eq!(
            gap("atomesh --policy dp_sticky --dp-sticky-migrate-gap 4"),
            Some(4)
        );
        assert!(Cli::try_parse_from(["atomesh", "--dp-sticky-migrate-gap", "four"]).is_err());
    }

    #[test]
    fn dp_sticky_weighs_the_cached_prefix_only_with_a_gap() {
        let migration = |flags: &str| {
            let cli = Cli::try_parse_from(flags.split_whitespace()).unwrap();
            cli.router_args
                .parse_policy("dp_sticky")
                .dp_sticky_migration()
        };
        assert_eq!(migration("atomesh --policy dp_sticky"), None);
        assert_eq!(
            migration("atomesh --policy dp_sticky --dp-sticky-migrate-gap 4"),
            Some(crate::policies::DpStickyMigration {
                gap: 4,
                prefix_tokens: None
            })
        );
        assert_eq!(
            migration(
                "atomesh --policy dp_sticky --dp-sticky-migrate-gap 4 \
                 --dp-sticky-migrate-prefix-tokens 16384"
            ),
            Some(crate::policies::DpStickyMigration {
                gap: 4,
                prefix_tokens: std::num::NonZeroU32::new(16384)
            })
        );
        // Without a gap no session moves, so there is nothing to weigh.
        let alone = ["atomesh", "--dp-sticky-migrate-prefix-tokens", "16384"];
        assert!(Cli::try_parse_from(alone).is_err());
        // 0 tokens a unit would divide the prefix by nothing.
        let zero = "atomesh --dp-sticky-migrate-gap 4 --dp-sticky-migrate-prefix-tokens 0";
        assert!(Cli::try_parse_from(zero.split_whitespace()).is_err());
    }

    #[test]
    fn cli_accepts_agentic_with_its_request_weight() {
        let flags = "atomesh --pd-disaggregation --prefill-policy agentic \
                     --agentic-request-token-equivalent 256";
        let cli = Cli::try_parse_from(flags.split_whitespace());
        let args = cli.expect("agentic is a prefill policy").router_args;
        let expected = PolicyConfig::Agentic {
            request_token_equivalent: 256,
            store_load_cost: 0,
            prefill_charge_cap: 0,
            eviction_interval_secs: 120,
            max_tree_size: 67108864,
        };
        let parsed = args.parse_policy(args.prefill_policy.as_deref().unwrap());
        assert_eq!(format!("{parsed:?}"), format!("{expected:?}"));
    }

    #[test]
    fn cli_accepts_agentic_with_a_load_cost_and_a_charge_cap() {
        let flags = "atomesh --pd-disaggregation --prefill-policy agentic \
                     --agentic-store-load-cost 65536 --agentic-prefill-charge-cap 8192";
        let cli = Cli::try_parse_from(flags.split_whitespace());
        let args = cli.expect("both are agentic's").router_args;
        let expected = PolicyConfig::Agentic {
            request_token_equivalent: 512,
            store_load_cost: 65536,
            prefill_charge_cap: 8192,
            eviction_interval_secs: 120,
            max_tree_size: 67108864,
        };
        let parsed = args.parse_policy(args.prefill_policy.as_deref().unwrap());
        assert_eq!(format!("{parsed:?}"), format!("{expected:?}"));
    }

    #[test]
    fn cli_gives_least_load_its_order() {
        let flags = "atomesh --pd-disaggregation --decode-policy least_load";
        let args = Cli::try_parse_from(flags.split_whitespace())
            .expect("least_load is a decode policy")
            .router_args;
        let parsed = args.parse_policy(args.decode_policy.as_deref().unwrap());
        assert!(matches!(
            parsed,
            PolicyConfig::LeastLoad {
                order: LeastLoadOrder::Tokens,
                ..
            }
        ));

        let flags = format!("{flags} --least-load-order requests");
        let args = Cli::try_parse_from(flags.split_whitespace())
            .expect("requests is an order")
            .router_args;
        let parsed = args.parse_policy(args.decode_policy.as_deref().unwrap());
        assert!(matches!(
            parsed,
            PolicyConfig::LeastLoad {
                order: LeastLoadOrder::Requests,
                ..
            }
        ));

        let flags =
            "atomesh --pd-disaggregation --decode-policy least_load --least-load-order rows";
        assert!(Cli::try_parse_from(flags.split_whitespace()).is_err());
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
            agentic_store_load_cost: 0,
            agentic_prefill_charge_cap: 0,
            dp_sticky_rebalance_factor: None,
            dp_sticky_rebalance_slack: 0,
            least_load_order: LeastLoadOrder::Tokens,
            dp_sticky_migrate_gap: None,
            dp_sticky_migrate_prefix_tokens: None,
            dp_aware: false,
            dp_aware_pools: Vec::new(),
            kv_events: false,
            kv_event_source: Vec::new(),
            session_id_headers: DEFAULT_SESSION_ID_HEADERS.join(","),
            session_affinity_ttl_secs: DEFAULT_SESSION_AFFINITY_TTL_SECS,
            session_affinity_max_entries: DEFAULT_SESSION_AFFINITY_MAX_ENTRIES,
            session_parent_mode: "independent".to_string(),
            mooncake_admin_port: 9003,
            kv_storage_deadline_ms: 3,
            kv_storage_source: Vec::new(),
            kv_storage_weight: 0.0,
            kv_share_weight: 0.0,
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
