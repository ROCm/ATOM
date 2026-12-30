use std::time::Duration;

use serde::{Deserialize, Serialize};

use super::{ConfigError, ConfigResult};
use crate::{
    core::{
        prepare_pool::PoolConfig, runtime::default_prepare_workers, ConnectionMode, WorkerType,
    },
    kv_tiers::TierWeights,
};

/// Backend runtime type for inference workers.
/// Determines PD-disaggregation protocol (SGLang dual-dispatch+bootstrap vs vLLM Mooncake kv_transfer_params).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum BackendType {
    #[default]
    #[serde(rename = "sglang")]
    Sglang,
    #[serde(rename = "vllm")]
    Vllm,
    #[serde(rename = "atom")]
    Atom,
}

/// Native vLLM HTTP P/D wire protocol.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum VllmKvConnector {
    #[default]
    Mooncake,
    MoriioRead,
    MoriioWrite,
}

impl VllmKvConnector {
    pub fn is_moriio(self) -> bool {
        matches!(self, Self::MoriioRead | Self::MoriioWrite)
    }
}

/// Exact native MoRI endpoints for one HTTP worker with a node-local DP pool.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VllmMoriioPeer {
    pub url: String,
    pub host: String,
    pub handshake_port: u16,
    pub notify_port: u16,
    pub tp_size: usize,
    pub dp_size: usize,
}

impl std::str::FromStr for VllmKvConnector {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "mooncake" => Ok(Self::Mooncake),
            "moriio-read" => Ok(Self::MoriioRead),
            "moriio-write" => Ok(Self::MoriioWrite),
            other => Err(format!("unsupported vLLM KV connector: {other}")),
        }
    }
}

/// How the ATOM PD router pairs prefill and decode DP ranks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum AtomPdRankMappingPolicy {
    /// Do not rewrite the planner-selected prefill/decode DP ranks.
    #[default]
    #[serde(rename = "none")]
    None,
    /// Run prefill on the decode's DP rank N when both sides expose DP workers: the
    /// planner selects decode first and prefill among the workers on rank N, and the
    /// router moves a prefill selected elsewhere to rank N.
    #[serde(rename = "idx2idx")]
    Idx2Idx,
}

impl std::fmt::Display for AtomPdRankMappingPolicy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::None => write!(f, "none"),
            Self::Idx2Idx => write!(f, "idx2idx"),
        }
    }
}

impl std::str::FromStr for AtomPdRankMappingPolicy {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "none" | "disabled" | "off" => Ok(Self::None),
            "idx2idx" | "index_to_index" | "same_index" => Ok(Self::Idx2Idx),
            other => Err(format!("unsupported ATOM PD rank mapping policy: {other}")),
        }
    }
}

/// Idle time before a session binding is eligible for a new placement.
pub const DEFAULT_SESSION_AFFINITY_TTL_SECS: u64 = 120 * 60;

/// Session headers, in order. The first non-empty value wins. Workers receive
/// all of them. `x-correlation-id` is not a session key: this router treats it
/// as a per-request id.
pub const DEFAULT_SESSION_ID_HEADERS: [&str; 4] = [
    "x-dynamo-session-id",
    "x-session-id",
    "x-smg-routing-key",
    "x-session-affinity",
];

/// Most bindings one session table holds. A key that is not stable per session,
/// such as a per-request value, would otherwise grow the table for a whole TTL.
pub const DEFAULT_SESSION_AFFINITY_MAX_ENTRIES: usize = 1_000_000;

/// `hard` keeps the bound worker. `soft` keeps it too, unless the inner policy
/// opts in and chooses another worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SessionAffinityMode {
    #[default]
    Hard,
    Soft,
}

/// A pool whose policy, other than `dp_sticky`, gets the session table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionAffinityPool {
    Regular,
    Prefill,
    Decode,
}

impl std::str::FromStr for SessionAffinityPool {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "regular" => Ok(Self::Regular),
            "prefill" => Ok(Self::Prefill),
            "decode" => Ok(Self::Decode),
            other => Err(format!(
                "unknown pool {other}; expected regular, prefill or decode"
            )),
        }
    }
}

/// `independent` gives each session its own binding. `group` binds requests
/// that carry a parent session id under one shared key; the parent session
/// itself keeps its own binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SessionParentMode {
    #[default]
    Independent,
    Group,
}

/// What keys a request's session: the headers checked in order, and how a
/// parent session groups its children.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionKeys {
    pub headers: Vec<String>,
    pub parent_mode: SessionParentMode,
}

impl SessionKeys {
    /// What `dp_sticky` keys on with session affinity off, as it did before
    /// session affinity: `x-session-id` only, without parent groups.
    pub fn legacy() -> Self {
        Self {
            headers: vec!["x-session-id".to_string()],
            parent_mode: SessionParentMode::Independent,
        }
    }
}

/// Session affinity as the policies get it, resolved once from the config by
/// [`RouterConfig::session_settings`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionSettings {
    /// `None` when session affinity is off; `dp_sticky` then keys on
    /// [`SessionKeys::legacy`].
    pub keys: Option<SessionKeys>,
    pub ttl_secs: u64,
    pub max_entries: usize,
    pub mode: SessionAffinityMode,
    /// Pools whose policy, other than `dp_sticky`, also gets the session table.
    pub pools: Vec<SessionAffinityPool>,
}

impl SessionSettings {
    /// Whether a policy other than `dp_sticky` in `pool` gets the session table.
    pub fn wraps(&self, pool: SessionAffinityPool) -> bool {
        self.keys.is_some() && self.pools.contains(&pool)
    }
}

impl Default for SessionSettings {
    fn default() -> Self {
        SessionAffinityConfig::default().settings()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SessionAffinityConfig {
    /// Headers checked in order for a session key. An empty list turns session
    /// affinity off, parent groups and the table around other policies
    /// included.
    pub session_id_headers: Vec<String>,
    pub ttl_secs: u64,
    pub max_entries: usize,
    pub mode: SessionAffinityMode,
    pub parent_mode: SessionParentMode,
    /// Pools whose policy, other than `dp_sticky`, also gets the session table.
    /// Empty by default, so those policies route as without session affinity.
    pub pools: Vec<SessionAffinityPool>,
}

impl Default for SessionAffinityConfig {
    fn default() -> Self {
        Self {
            session_id_headers: DEFAULT_SESSION_ID_HEADERS.map(str::to_string).to_vec(),
            ttl_secs: DEFAULT_SESSION_AFFINITY_TTL_SECS,
            max_entries: DEFAULT_SESSION_AFFINITY_MAX_ENTRIES,
            mode: SessionAffinityMode::Hard,
            parent_mode: SessionParentMode::Independent,
            pools: Vec::new(),
        }
    }
}

impl SessionAffinityConfig {
    /// These settings, with session affinity off when the header list is empty.
    /// Use [`RouterConfig::session_settings`], which also turns it off for gRPC.
    pub fn settings(&self) -> SessionSettings {
        SessionSettings {
            keys: (!self.session_id_headers.is_empty()).then(|| SessionKeys {
                headers: self.session_id_headers.clone(),
                parent_mode: self.parent_mode,
            }),
            ttl_secs: self.ttl_secs,
            max_entries: self.max_entries,
            mode: self.mode,
            pools: self.pools.clone(),
        }
    }

    /// Reject settings that would expire every request, bound nothing, or name a
    /// header no request can carry.
    pub fn validate(&self) -> ConfigResult<()> {
        if self.ttl_secs == 0 {
            return Err(ConfigError::InvalidValue {
                field: "session_affinity_ttl_secs".to_string(),
                value: "0".to_string(),
                reason: "idle ttl must be at least 1 second".to_string(),
            });
        }
        if self.max_entries == 0 {
            return Err(ConfigError::InvalidValue {
                field: "session_affinity_max_entries".to_string(),
                value: "0".to_string(),
                reason: "the session table must hold at least 1 binding".to_string(),
            });
        }
        if let Some(header) = self
            .session_id_headers
            .iter()
            .find(|header| http::HeaderName::from_bytes(header.as_bytes()).is_err())
        {
            return Err(ConfigError::InvalidValue {
                field: "session_id_headers".to_string(),
                value: header.clone(),
                reason: "not a valid HTTP header name".to_string(),
            });
        }
        Ok(())
    }
}

/// What `least_load` compares first when it places a decode request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum LeastLoadOrder {
    /// The prompt tokens charged to a worker's decode plus one request-equivalent per
    /// in-flight request: the engine's `least_tokens`. With prompts far longer than the request-equivalent
    /// this evens the tokens of the workers and leaves their request counts apart.
    #[default]
    #[serde(rename = "tokens")]
    Tokens,
    /// In-flight requests first, the prompt tokens charged to a worker's decode among
    /// equal counts: the engine's `least_requests`. The DP ranks of one engine step together, so the rank with
    /// the most rows sets every rank's decode step.
    #[serde(rename = "requests")]
    Requests,
}

impl std::fmt::Display for LeastLoadOrder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Tokens => write!(f, "tokens"),
            Self::Requests => write!(f, "requests"),
        }
    }
}

impl std::str::FromStr for LeastLoadOrder {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "tokens" | "least_tokens" => Ok(Self::Tokens),
            "requests" | "least_requests" => Ok(Self::Requests),
            other => Err(format!(
                "unsupported least_load order: {other} (tokens or requests)"
            )),
        }
    }
}

/// Main router configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouterConfig {
    #[cfg(feature = "ext-proc")]
    #[serde(default)]
    pub ext_proc: crate::ext_proc::ExtProcConfig,
    #[serde(default)]
    pub prepare_pool: PreparePoolConfig,
    #[serde(default)]
    pub fastokens: FastokensConfig,
    pub mode: RoutingMode,
    #[serde(default)]
    pub backend: BackendType,
    #[serde(default)]
    pub vllm_kv_connector: VllmKvConnector,
    #[serde(default)]
    pub vllm_moriio_peers: Vec<VllmMoriioPeer>,
    #[serde(default)]
    pub connection_mode: ConnectionMode,
    #[serde(default)]
    pub atom_standalone: bool,
    #[serde(default)]
    pub atom_pd_rank_mapping_policy: AtomPdRankMappingPolicy,
    /// Send each request to an ATOM gRPC worker over its instance's Session, but one
    /// sampling `n` above 1, which keeps its Generate call.
    #[serde(default)]
    pub atom_grpc_session: bool,
    /// ATOM PD relay: open D's leg together with P's and send P's KV metadata
    /// late (`--atom-pd-concurrent`; D needs `ATOM_PD_LATE_KV=1`).
    #[serde(default)]
    pub atom_pd_concurrent: bool,

    pub policy: PolicyConfig,
    /// Session table settings for `dp_sticky`, and for other policies in the
    /// pools `pools` lists. Each pool gets its own table.
    #[serde(default)]
    pub session_affinity: SessionAffinityConfig,
    pub host: String,
    pub port: u16,
    pub max_payload_size: usize,
    pub request_timeout_secs: u64,
    pub worker_startup_timeout_secs: u64,
    pub worker_startup_check_interval_secs: u64,
    pub dp_aware: bool,
    /// With `dp_aware`, the pools (`WorkerType::as_str`) whose workers are registered
    /// as their DP ranks; empty: every pool. A worker of a pool left out stays one
    /// worker, and its engine places each request on a rank.
    #[serde(default)]
    pub dp_aware_pools: Vec<String>,
    /// Follow the KV cache events each worker reports at `/kv_event_sources`, or, an
    /// ATOM gRPC worker, in its GetServerInfo.
    #[serde(default)]
    pub kv_events: bool,
    /// The admin port of each master of the Mooncake Store a worker offloads to.
    #[serde(default = "default_mooncake_admin_port")]
    pub mooncake_admin_port: u16,
    /// How long a request waits for the stores its workers load from to answer.
    #[serde(default = "default_kv_storage_deadline_ms")]
    pub kv_storage_deadline_ms: u64,
    /// What a token a worker loads from a store counts for in routing, against one on its
    /// device; 0 asks no store.
    #[serde(default)]
    pub kv_storage_weight: f64,
    /// What a token a worker copies in from its share group counts for in routing, against
    /// one on its device; 0, the default, ignores share groups.
    #[serde(default)]
    pub kv_share_weight: f64,
    pub api_key: Option<String>,
    pub metrics: Option<MetricsConfig>,
    pub log_dir: Option<String>,
    pub log_level: Option<String>,
    pub request_id_headers: Option<Vec<String>>,
    /// Set to -1 to disable rate limiting
    pub max_concurrent_requests: i32,
    pub queue_size: usize,
    pub queue_timeout_secs: u64,
    /// If not set, defaults to max_concurrent_requests
    pub rate_limit_tokens_per_second: Option<i32>,
    pub retry: RetryConfig,
    pub circuit_breaker: CircuitBreakerConfig,
    /// When true, overrides retry.max_retries to 1
    #[serde(default)]
    pub disable_retries: bool,
    /// When true, overrides circuit_breaker.failure_threshold to u32::MAX
    #[serde(default)]
    pub disable_circuit_breaker: bool,
    pub health_check: HealthCheckConfig,
    /// Can be a HuggingFace model ID or local path
    pub model_path: Option<String>,
    /// Overrides model_path tokenizer if provided
    pub tokenizer_path: Option<String>,
    pub chat_template: Option<String>,
    /// For reasoning models (e.g., deepseek-r1, qwen3)
    pub reasoning_parser: Option<String>,
    /// For tool-call interactions
    pub tool_call_parser: Option<String>,
    #[serde(default)]
    pub tokenizer_cache: TokenizerCacheConfig,
}

/// Default `--prepare-queue-timeout-ms`.
pub const DEFAULT_PREPARE_QUEUE_TIMEOUT_MS: u64 = 250;
/// Default `--prepare-timeout-ms`.
pub const DEFAULT_PREPARE_TIMEOUT_MS: u64 = 5000;
/// Default `--prepare-max-tokenize-bytes`.
pub const DEFAULT_MAX_TOKENIZE_BYTES: usize = 1024 * 1024;
/// Waiting jobs per preparation thread when `--prepare-queue-capacity` is unset.
pub const PREPARE_QUEUE_SLOTS_PER_WORKER: usize = 10;

/// Shared CPU preparation limits for HTTP, PD and external processing.
#[derive(Debug, Clone, clap::Args, Serialize, Deserialize, PartialEq, Eq)]
#[command(next_help_heading = "Request Preparation")]
#[serde(default)]
pub struct PreparePoolConfig {
    /// Preparation threads (default: half the available CPUs, at least 1).
    /// Overrides --ext-proc-parser-concurrency.
    #[arg(id = "prepare_workers", long = "prepare-workers")]
    pub workers: Option<usize>,
    /// Jobs waiting for a preparation thread (default: 10 per thread).
    #[arg(id = "prepare_queue_capacity", long = "prepare-queue-capacity")]
    pub queue_capacity: Option<usize>,
    /// Queue wait limit.
    #[arg(
        id = "prepare_queue_timeout_ms",
        long = "prepare-queue-timeout-ms",
        default_value_t = DEFAULT_PREPARE_QUEUE_TIMEOUT_MS
    )]
    pub queue_timeout_ms: u64,
    /// Deadline shared by parsing and tokenization.
    #[arg(
        id = "prepare_timeout_ms",
        long = "prepare-timeout-ms",
        default_value_t = DEFAULT_PREPARE_TIMEOUT_MS
    )]
    pub prepare_timeout_ms: u64,
    /// Tokenization byte limit (default: 1 MiB); overrides --ext-proc-max-tokenize-bytes.
    /// The models fastokens encodes have the larger of this limit and 64 MiB,
    /// unless --fastokens-max-tokenize-bytes sets theirs.
    #[arg(id = "prepare_max_tokenize_bytes", long = "prepare-max-tokenize-bytes")]
    pub max_tokenize_bytes: Option<usize>,
}

impl Default for PreparePoolConfig {
    fn default() -> Self {
        Self {
            workers: None,
            queue_capacity: None,
            queue_timeout_ms: DEFAULT_PREPARE_QUEUE_TIMEOUT_MS,
            prepare_timeout_ms: DEFAULT_PREPARE_TIMEOUT_MS,
            max_tokenize_bytes: None,
        }
    }
}

/// Default `--fastokens-max-tokenize-bytes`, unless the other models' limit is
/// larger.
pub const DEFAULT_FASTOKENS_MAX_TOKENIZE_BYTES: usize = 64 * 1024 * 1024;

/// Default `--fastokens-segment-cache-mb`. A segment costing more than 1/64 of
/// the budget is never cached, so this one caches tool outputs of up to about
/// 8 MB of text.
pub const DEFAULT_FASTOKENS_SEGMENT_CACHE_MB: usize = 1024;

/// Encoding prompts with fastokens rather than HuggingFace `tokenizers`.
#[derive(Debug, Clone, Default, clap::Args, Serialize, Deserialize, PartialEq, Eq)]
#[command(next_help_heading = "Tokenizer")]
#[serde(default)]
pub struct FastokensConfig {
    /// Models whose prompts encode with fastokens, by the name or source their
    /// tokenizer registers under, or `*` for every model. Decoding and chat
    /// templates stay with HuggingFace. A model whose prompts fastokens does
    /// not encode as HuggingFace does stays with HuggingFace.
    #[arg(
        id = "fastokens_models",
        long = "fastokens-models",
        num_args = 1..,
        value_delimiter = ','
    )]
    pub models: Vec<String>,
    /// Fail to register such a model's tokenizer instead of keeping HuggingFace.
    #[arg(id = "fastokens_strict", long = "fastokens-strict")]
    pub strict: bool,
    /// Tokenization byte limit for those models (default: the larger of 64 MiB
    /// and the other models' limit).
    #[arg(
        id = "fastokens_max_tokenize_bytes",
        long = "fastokens-max-tokenize-bytes"
    )]
    pub max_tokenize_bytes: Option<usize>,
    /// fastokens' segment cache per tokenizer, in MiB; 0 turns it off
    /// (default: 1024). It holds the ids of the text between special tokens,
    /// which an agent's requests re-send with its history.
    #[arg(id = "fastokens_segment_cache_mb", long = "fastokens-segment-cache-mb")]
    pub segment_cache_mb: Option<usize>,
}

impl FastokensConfig {
    /// Whether the tokenizer registered as `name` from `source` encodes with fastokens.
    pub fn covers(&self, name: &str, source: &str) -> bool {
        self.models
            .iter()
            .any(|model| model == "*" || model == name || model == source)
    }

    pub fn segment_cache_bytes(&self) -> usize {
        self.segment_cache_mb
            .unwrap_or(DEFAULT_FASTOKENS_SEGMENT_CACHE_MB)
            .saturating_mul(1024 * 1024)
    }
}

/// Tokenizer cache configuration
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TokenizerCacheConfig {
    /// Whole-string exact match cache
    #[serde(default = "default_enable_l0")]
    pub enable_l0: bool,
    #[serde(default = "default_l0_max_entries")]
    pub l0_max_entries: usize,
    /// Prefix matching at fixed boundaries
    #[serde(default = "default_enable_l1")]
    pub enable_l1: bool,
    #[serde(default = "default_l1_max_memory")]
    pub l1_max_memory: usize,
}

fn default_enable_l0() -> bool {
    false
}

fn default_l0_max_entries() -> usize {
    10_000
}

fn default_enable_l1() -> bool {
    false
}

fn default_l1_max_memory() -> usize {
    50 * 1024 * 1024 // 50MB
}

impl TokenizerCacheConfig {
    /// Returns Some(self) if any caching is enabled, None otherwise.
    /// Use this when passing cache config to tokenizer registration workflow.
    pub fn to_option(&self) -> Option<Self> {
        if self.enable_l0 || self.enable_l1 {
            Some(self.clone())
        } else {
            None
        }
    }
}

impl Default for TokenizerCacheConfig {
    fn default() -> Self {
        Self {
            enable_l0: default_enable_l0(),
            l0_max_entries: default_l0_max_entries(),
            enable_l1: default_enable_l1(),
            l1_max_memory: default_l1_max_memory(),
        }
    }
}

/// Routing mode configuration
// Built once at startup and read by reference: boxing the PD variant's
// policies would add an indirection to save nothing that is copied.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum RoutingMode {
    #[serde(rename = "regular")]
    Regular { worker_urls: Vec<String> },
    #[serde(rename = "prefill_decode")]
    PrefillDecode {
        /// With optional bootstrap ports
        prefill_urls: Vec<(String, Option<u16>)>,
        decode_urls: Vec<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        prefill_policy: Option<PolicyConfig>,
        #[serde(skip_serializing_if = "Option::is_none")]
        decode_policy: Option<PolicyConfig>,
        #[serde(default, skip_serializing_if = "EncodeConfig::is_empty")]
        encode: EncodeConfig,
    },
}

/// Encode workers of PD mode: each runs a request's vision encoder ahead of prefill
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EncodeConfig {
    #[serde(default)]
    pub urls: Vec<String>,
    /// Falls back to the main policy when unset
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy: Option<PolicyConfig>,
    /// How long P waits for E before encoding the media itself
    #[serde(default = "default_encode_timeout_secs")]
    pub timeout_secs: u64,
}

impl Default for EncodeConfig {
    fn default() -> Self {
        Self {
            urls: Vec::new(),
            policy: None,
            timeout_secs: default_encode_timeout_secs(),
        }
    }
}

impl EncodeConfig {
    /// Neither an encode worker nor an encode policy is set
    pub fn is_empty(&self) -> bool {
        self.urls.is_empty() && self.policy.is_none()
    }
}

impl RoutingMode {
    pub fn is_pd_mode(&self) -> bool {
        matches!(self, RoutingMode::PrefillDecode { .. })
    }

    pub fn worker_count(&self) -> usize {
        match self {
            RoutingMode::Regular { worker_urls } => worker_urls.len(),
            RoutingMode::PrefillDecode {
                prefill_urls,
                decode_urls,
                encode,
                ..
            } => prefill_urls.len() + decode_urls.len() + encode.urls.len(),
        }
    }

    /// Get the effective prefill policy for PD mode
    /// Falls back to the main policy if no specific prefill policy is set
    pub fn get_prefill_policy<'a>(&'a self, main_policy: &'a PolicyConfig) -> &'a PolicyConfig {
        match self {
            RoutingMode::PrefillDecode { prefill_policy, .. } => {
                prefill_policy.as_ref().unwrap_or(main_policy)
            }
            _ => main_policy,
        }
    }

    /// Get the effective decode policy for PD mode
    /// Falls back to the main policy if no specific decode policy is set
    pub fn get_decode_policy<'a>(&'a self, main_policy: &'a PolicyConfig) -> &'a PolicyConfig {
        match self {
            RoutingMode::PrefillDecode { decode_policy, .. } => {
                decode_policy.as_ref().unwrap_or(main_policy)
            }
            _ => main_policy,
        }
    }

    /// Get the effective encode policy for PD mode
    /// Falls back to the main policy if no specific encode policy is set
    pub fn get_encode_policy<'a>(&'a self, main_policy: &'a PolicyConfig) -> &'a PolicyConfig {
        match self {
            RoutingMode::PrefillDecode { encode, .. } => {
                encode.policy.as_ref().unwrap_or(main_policy)
            }
            _ => main_policy,
        }
    }

    /// How long P waits for E in PD mode before encoding the media itself
    pub fn encode_timeout(&self) -> Duration {
        let secs = match self {
            RoutingMode::PrefillDecode { encode, .. } => encode.timeout_secs,
            _ => default_encode_timeout_secs(),
        };
        Duration::from_secs(secs)
    }
}

/// Policy configuration for routing
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum PolicyConfig {
    #[serde(rename = "random")]
    Random,

    #[serde(rename = "round_robin")]
    RoundRobin,

    /// Session-affinity policy for data-parallel workers.
    /// Requests with the same session key are routed to the same healthy worker;
    /// a new prefill session goes to the worker with the least prefill load.
    #[serde(rename = "dp_sticky")]
    DpSticky {
        /// Prefill load of one in-flight request, in tokens (default: 512)
        #[serde(default = "default_request_token_equivalent")]
        request_token_equivalent: u64,
        /// Move an established, not inherited prefill session at its next request
        /// when its worker's prefill load exceeds `least load * factor + slack`
        /// (default: unset, never)
        #[serde(default)]
        rebalance_factor: Option<f64>,
        /// Prefill tokens a session's worker may carry above `least load * factor`
        /// before the session moves (default: 0)
        #[serde(default)]
        rebalance_slack: u64,
        /// Move an established decode or regular session at its next request when
        /// its worker carries at least this many in-flight requests more than the
        /// least-loaded one (default: unset, never)
        #[serde(default)]
        migrate_gap: Option<usize>,
        /// With `migrate_gap`: every this many tokens of the prefix a session's
        /// worker caches (the longest prompt the session has sent to it) raise
        /// that session's gap by one (default: unset, one gap for every session)
        #[serde(default)]
        migrate_prefix_tokens: Option<std::num::NonZeroU32>,
    },

    #[serde(rename = "cache_aware")]
    CacheAware {
        cache_threshold: f32,
        balance_abs_threshold: usize,
        balance_rel_threshold: f32,
        eviction_interval_secs: u64,
        max_tree_size: usize,
    },

    #[serde(rename = "power_of_two")]
    PowerOfTwo { load_check_interval_secs: u64 },

    /// Prefix hash policy for KV cache-aware load balancing.
    /// A lightweight alternative to cache_aware radix tree.
    /// Routes requests based on prefix token hash for cache locality.
    /// - Uses consistent hash ring with bounded load balancing
    /// - Walks ring if worker is overloaded (load > avg * load_factor)
    /// - O(log n) lookup instead of O(prefix_len) radix tree traversal
    #[serde(rename = "prefix_hash")]
    PrefixHash {
        /// Number of prefix tokens to hash (default: 256)
        #[serde(default = "default_prefix_token_count")]
        prefix_token_count: usize,
        /// Load factor threshold - walk ring if load > avg * factor (default: 1.25)
        #[serde(default = "default_load_factor")]
        load_factor: f64,
    },

    /// Lowest prefill cost: in-flight prefill tokens, plus the prompt tokens the
    /// worker's GPU cache does not hold, plus a token charge per in-flight request.
    /// Cache hits come from the KV event index (`--kv-events`), or from a text tree
    /// for requests the index cannot match. Prefill and regular pools only.
    #[serde(rename = "agentic")]
    Agentic {
        /// Tokens charged per in-flight request; keep it equal to the engine's
        /// `ATOM_DP_LB_REQ_EQUIV` (default: 512)
        #[serde(default = "default_request_token_equivalent")]
        request_token_equivalent: u64,
        /// Seconds between text tree evictions (default: 120)
        #[serde(default = "default_agentic_eviction_interval_secs")]
        eviction_interval_secs: u64,
        /// Size the text tree is evicted down to (default: 67108864)
        #[serde(default = "default_agentic_max_tree_size")]
        max_tree_size: usize,
    },

    /// Lowest outstanding decode load at `url@rank`. By `order`: the prompt tokens
    /// charged to its decode plus one request-equivalent per in-flight request, or
    /// in-flight requests first and those tokens among equal counts.
    #[serde(rename = "least_load")]
    LeastLoad {
        /// Cost of one in-flight request, in tokens, under the `tokens` order. Same
        /// default as `agentic` and the engine's `ATOM_DP_LB_REQ_EQUIV`.
        #[serde(default = "default_request_token_equivalent")]
        request_token_equivalent: u64,
        /// What is compared first (default: tokens)
        #[serde(default)]
        order: LeastLoadOrder,
    },
}

fn default_request_token_equivalent() -> u64 {
    crate::policies::AgenticConfig::default()
        .cost
        .request_token_equivalent
}

fn default_agentic_eviction_interval_secs() -> u64 {
    crate::policies::AgenticConfig::default().eviction_interval_secs
}

fn default_agentic_max_tree_size() -> usize {
    crate::policies::AgenticConfig::default().max_tree_size
}

fn default_prefix_token_count() -> usize {
    256
}

fn default_load_factor() -> f64 {
    1.25
}

impl PolicyConfig {
    /// `dp_sticky` with its defaults: load-aware prefill placement, no rebalancing.
    pub fn dp_sticky() -> Self {
        let defaults = crate::policies::DpStickyConfig::default();
        PolicyConfig::DpSticky {
            request_token_equivalent: defaults.request_token_equivalent,
            rebalance_factor: defaults.rebalance_factor,
            rebalance_slack: defaults.rebalance_slack,
            migrate_gap: None,
            migrate_prefix_tokens: None,
        }
    }

    /// When a `dp_sticky` moves an established session of a decode or regular
    /// pool: its migrate gap with the prefix weight. None without a gap, or
    /// for another policy.
    pub(crate) fn dp_sticky_migration(&self) -> Option<crate::policies::DpStickyMigration> {
        match self {
            PolicyConfig::DpSticky {
                migrate_gap,
                migrate_prefix_tokens,
                ..
            } => migrate_gap.map(|gap| crate::policies::DpStickyMigration {
                gap,
                prefix_tokens: *migrate_prefix_tokens,
            }),
            _ => None,
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            PolicyConfig::Random => "random",
            PolicyConfig::RoundRobin => "round_robin",
            PolicyConfig::DpSticky { .. } => "dp_sticky",
            PolicyConfig::CacheAware { .. } => "cache_aware",
            PolicyConfig::PowerOfTwo { .. } => "power_of_two",
            PolicyConfig::PrefixHash { .. } => "prefix_hash",
            PolicyConfig::Agentic { .. } => "agentic",
            PolicyConfig::LeastLoad { .. } => "least_load",
        }
    }

    /// The pools this policy can place; see [`policy_pools`].
    pub fn pools(&self) -> (&'static [&'static str], &'static str) {
        policy_pools(self.name())
    }
}

/// The pools (`regular`, `prefill`, `decode`, `encode`) the policy named `name` can
/// place, and why it cannot place the others. Config validation and the worker-label
/// path both read it.
pub fn policy_pools(name: &str) -> (&'static [&'static str], &'static str) {
    match name {
        // Decode has no prefill charge, so agentic would pin long sessions to it.
        "agentic" => (&["regular", "prefill", "encode"], "places prefill only"),
        // Its cost is the PD decode charge, which no other pool carries.
        "least_load" => (&["decode"], "places PD decode only"),
        _ => (&["regular", "prefill", "decode", "encode"], ""),
    }
}

/// Retry configuration for request handling
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetryConfig {
    pub max_retries: u32,
    pub initial_backoff_ms: u64,
    pub max_backoff_ms: u64,
    pub backoff_multiplier: f32,
    /// D' = D * (1 + U[-j, +j]) where j is jitter factor
    #[serde(default = "default_retry_jitter_factor")]
    pub jitter_factor: f32,
}

impl Default for RetryConfig {
    fn default() -> Self {
        Self {
            max_retries: 5,
            initial_backoff_ms: 50,
            max_backoff_ms: 30000,
            backoff_multiplier: 1.5,
            jitter_factor: 0.2,
        }
    }
}

fn default_retry_jitter_factor() -> f32 {
    0.2
}

/// Health check configuration for worker monitoring
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthCheckConfig {
    pub failure_threshold: u32,
    pub success_threshold: u32,
    pub timeout_secs: u64,
    pub check_interval_secs: u64,
    pub endpoint: String,
    pub disable_health_check: bool,
}

impl Default for HealthCheckConfig {
    fn default() -> Self {
        Self {
            failure_threshold: 3,
            success_threshold: 2,
            timeout_secs: 5,
            check_interval_secs: 60,
            endpoint: "/health".to_string(),
            disable_health_check: false,
        }
    }
}

/// Circuit breaker configuration for worker reliability
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CircuitBreakerConfig {
    pub failure_threshold: u32,
    pub success_threshold: u32,
    pub timeout_duration_secs: u64,
    pub window_duration_secs: u64,
}

impl Default for CircuitBreakerConfig {
    fn default() -> Self {
        Self {
            failure_threshold: 10,
            success_threshold: 3,
            timeout_duration_secs: 60,
            window_duration_secs: 120,
        }
    }
}

/// Metrics configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetricsConfig {
    pub port: u16,
    pub host: String,
}

impl Default for MetricsConfig {
    fn default() -> Self {
        Self {
            port: 29000,
            host: "0.0.0.0".to_string(),
        }
    }
}

/// Mooncake's `--metrics_port`.
fn default_mooncake_admin_port() -> u16 {
    9003
}

fn default_encode_timeout_secs() -> u64 {
    30
}

fn default_kv_storage_deadline_ms() -> u64 {
    3
}

impl Default for RouterConfig {
    fn default() -> Self {
        Self {
            #[cfg(feature = "ext-proc")]
            ext_proc: Default::default(),
            prepare_pool: PreparePoolConfig::default(),
            fastokens: FastokensConfig::default(),
            mode: RoutingMode::Regular {
                worker_urls: vec![],
            },
            backend: BackendType::Sglang,
            vllm_kv_connector: VllmKvConnector::Mooncake,
            vllm_moriio_peers: Vec::new(),
            policy: PolicyConfig::Random,
            session_affinity: SessionAffinityConfig::default(),
            host: "0.0.0.0".to_string(),
            port: 3001,
            max_payload_size: 536_870_912,     // 512MB
            request_timeout_secs: 1800,        // 30 minutes
            worker_startup_timeout_secs: 1800, // 30 minutes for large model loading
            worker_startup_check_interval_secs: 30,
            dp_aware: false,
            dp_aware_pools: Vec::new(),
            kv_events: false,
            mooncake_admin_port: default_mooncake_admin_port(),
            kv_storage_deadline_ms: default_kv_storage_deadline_ms(),
            kv_storage_weight: 0.0,
            kv_share_weight: 0.0,
            api_key: None,
            metrics: None,
            log_dir: None,
            log_level: None,
            request_id_headers: None,
            max_concurrent_requests: -1,
            queue_size: 100,
            queue_timeout_secs: 60,
            rate_limit_tokens_per_second: None,
            retry: RetryConfig::default(),
            circuit_breaker: CircuitBreakerConfig::default(),
            disable_retries: false,
            disable_circuit_breaker: false,
            health_check: HealthCheckConfig::default(),
            connection_mode: ConnectionMode::Http,
            atom_standalone: false,
            atom_pd_rank_mapping_policy: AtomPdRankMappingPolicy::None,
            atom_grpc_session: false,
            atom_pd_concurrent: false,
            model_path: None,
            tokenizer_path: None,
            chat_template: None,
            reasoning_parser: None,
            tool_call_parser: None,
            tokenizer_cache: TokenizerCacheConfig::default(),
        }
    }
}

impl RouterConfig {
    /// Session affinity as every policy gets it; the one place that decides
    /// whether it is on. It is off with an empty header list, and with gRPC
    /// workers: the gRPC pipeline reports no dispatch or failure to the
    /// policies, so a binding could never be released. Off, `dp_sticky` keys on
    /// [`SessionKeys::legacy`]; the TTL and table size still bound its table.
    pub fn session_settings(&self) -> SessionSettings {
        let mut settings = self.session_affinity.settings();
        if matches!(self.connection_mode, ConnectionMode::Grpc { .. }) {
            settings.keys = None;
        }
        settings
    }

    /// Whether a worker of `worker_type` is registered as its DP ranks
    /// (`url@rank`): under `dp_aware`, the workers of every pool, or of the
    /// pools `dp_aware_pools` names.
    pub fn addresses_dp_ranks(&self, worker_type: &WorkerType) -> bool {
        self.dp_aware
            && (self.dp_aware_pools.is_empty()
                || (self.dp_aware_pools.iter()).any(|pool| pool == worker_type.as_str()))
    }

    /// What to tell the operator when `dp_aware_pools` names no pool this routing
    /// mode starts workers in: no worker it starts with is addressed by DP rank,
    /// as if `dp_aware` were off. Not an error, because workers of any pool can
    /// be added through the worker API later. The server logs it at start-up,
    /// once logging is up (validation runs before that).
    pub fn dp_aware_pools_warning(&self) -> Option<String> {
        if !self.dp_aware || self.dp_aware_pools.is_empty() {
            return None;
        }
        // The pools the mode starts workers in: encode only with encode workers.
        let prefill = WorkerType::Prefill {
            bootstrap_port: None,
        };
        let pools: &[WorkerType] = match &self.mode {
            RoutingMode::Regular { .. } => &[WorkerType::Regular],
            RoutingMode::PrefillDecode { encode, .. } if encode.urls.is_empty() => {
                &[prefill, WorkerType::Decode]
            }
            RoutingMode::PrefillDecode { .. } => &[prefill, WorkerType::Decode, WorkerType::Encode],
        };
        (!pools.iter().any(|pool| self.addresses_dp_ranks(pool))).then(|| {
            format!(
                "--dp-aware-pools {} names no pool of this routing mode: no worker the \
                 router starts with is addressed by DP rank",
                self.dp_aware_pools.join(",")
            )
        })
    }

    /// What to tell the operator about session-affinity flags that do nothing: a
    /// pool `--session-affinity-pools` lists that this routing mode does not
    /// start, and `--session-affinity-mode soft` where no listed pool runs
    /// `cache_aware`, the one policy soft mode lets move a session. Like
    /// [`Self::dp_aware_pools_warning`], the server logs them at start-up. Only
    /// the configured policies count: a worker label naming `cache_aware` in a
    /// listed regular pool is not seen here.
    pub fn session_affinity_warnings(&self) -> Vec<String> {
        let affinity = &self.session_affinity;
        let started = match &self.mode {
            RoutingMode::Regular { .. } => vec![(SessionAffinityPool::Regular, &self.policy)],
            RoutingMode::PrefillDecode { .. } => vec![
                (
                    SessionAffinityPool::Prefill,
                    self.mode.get_prefill_policy(&self.policy),
                ),
                (
                    SessionAffinityPool::Decode,
                    self.mode.get_decode_policy(&self.policy),
                ),
            ],
        };
        let mut warnings: Vec<String> = (affinity.pools.iter())
            .filter(|pool| !started.iter().any(|(started, _)| started == *pool))
            .map(|pool| {
                format!(
                    "--session-affinity-pools lists {}, which this routing mode does not \
                     start: it is ignored",
                    format!("{pool:?}").to_lowercase()
                )
            })
            .collect();
        let soft_moves = started.iter().any(|(pool, policy)| {
            affinity.pools.contains(pool) && matches!(policy, PolicyConfig::CacheAware { .. })
        });
        if affinity.mode == SessionAffinityMode::Soft && !soft_moves {
            warnings.push(
                "--session-affinity-mode soft moves sessions only under cache_aware in a pool \
                 --session-affinity-pools lists, and no configured policy of a listed pool is \
                 cache_aware: sessions are kept as in hard mode, except on workers whose \
                 policy label selects cache_aware in a listed regular pool"
                    .to_string(),
            );
        }
        warnings
    }

    /// Preparation settings, with the legacy ext-proc options filling unset
    /// values when the external-processing transport is enabled.
    fn effective_prepare_pool(&self) -> PreparePoolConfig {
        let config = self.prepare_pool.clone();
        #[cfg(feature = "ext-proc")]
        if self.ext_proc.enabled {
            return PreparePoolConfig {
                workers: config.workers.or(self.ext_proc.parser_concurrency),
                max_tokenize_bytes: config
                    .max_tokenize_bytes
                    .or(self.ext_proc.max_tokenize_bytes),
                ..config
            };
        }
        config
    }

    /// The interval, in seconds, at which the load monitor samples the workers' loads
    /// for `power_of_two`: the smallest `load_check_interval_secs` among the
    /// `power_of_two` policies of the configuration (the main policy and, in P/D mode,
    /// the prefill and decode policies).
    ///
    /// The encode pool's own policy is not one of them. An encode worker is an
    /// `--encoder-only` ATOM server, which builds no engine and so exports no sample of
    /// `atom:scheduler_requests`, the gauge an ATOM worker's load is read from: its
    /// pool has no sampled load at any interval, and its `power_of_two` compares the
    /// router's own request counts. Counted, it would only make the monitor read every
    /// prefill and decode engine more often.
    ///
    /// With none of them it is the worker startup check interval, not "never". The
    /// monitor ticks at this interval whatever the policies, and fetches on every tick
    /// at which the policy registry holds a `power_of_two` policy. A worker's `policy`
    /// label creates one at runtime, for its model, when the model's first worker
    /// registers (`PolicyRegistry::on_worker_added`): the loads are then sampled at
    /// this fallback.
    pub fn load_sample_interval_secs(&self) -> u64 {
        let mut intervals = Vec::new();
        let mut push = |policy: &PolicyConfig| {
            if let PolicyConfig::PowerOfTwo {
                load_check_interval_secs,
            } = policy
            {
                intervals.push(*load_check_interval_secs);
            }
        };
        push(&self.policy);
        if let RoutingMode::PrefillDecode {
            prefill_policy,
            decode_policy,
            ..
        } = &self.mode
        {
            if let Some(policy) = prefill_policy {
                push(policy);
            }
            if let Some(policy) = decode_policy {
                push(policy);
            }
        }
        intervals
            .into_iter()
            .min()
            .unwrap_or(self.worker_startup_check_interval_secs)
    }

    pub fn resolved_prepare_pool(&self) -> ConfigResult<PoolConfig> {
        let config = self.effective_prepare_pool();
        let workers = config.workers.unwrap_or_else(default_prepare_workers);
        let queue_capacity = match config.queue_capacity {
            Some(capacity) => capacity,
            None => workers
                .checked_mul(PREPARE_QUEUE_SLOTS_PER_WORKER)
                .ok_or_else(|| ConfigError::InvalidValue {
                    field: "prepare_pool.queue_capacity".to_string(),
                    value: format!("{PREPARE_QUEUE_SLOTS_PER_WORKER} * {workers}"),
                    reason: "Automatic queue capacity exceeds the platform limit".to_string(),
                })?,
        };
        let pool = PoolConfig {
            workers,
            queue_capacity,
            queue_timeout: Duration::from_millis(config.queue_timeout_ms),
            prepare_timeout: Duration::from_millis(config.prepare_timeout_ms),
        };
        pool.validate()?;
        Ok(pool)
    }

    pub fn resolved_prepare_workers(&self) -> usize {
        self.effective_prepare_pool()
            .workers
            .unwrap_or_else(default_prepare_workers)
    }

    pub fn resolved_max_tokenize_bytes(&self) -> usize {
        self.effective_prepare_pool()
            .max_tokenize_bytes
            .unwrap_or(DEFAULT_MAX_TOKENIZE_BYTES)
    }

    /// The tokenization byte limit for the models fastokens encodes.
    pub fn resolved_fastokens_max_tokenize_bytes(&self) -> usize {
        self.fastokens.max_tokenize_bytes.unwrap_or_else(|| {
            DEFAULT_FASTOKENS_MAX_TOKENIZE_BYTES.max(self.resolved_max_tokenize_bytes())
        })
    }

    /// Whether the planner of the router that runs selects decode first and prefill on
    /// the decode's DP rank. Over HTTP (the PD router and ext-proc): the ATOM backend with
    /// idx2idx rank mapping. Over gRPC: idx2idx rank mapping alone, as the gRPC PD router
    /// detects each worker's runtime instead of reading `--backend`; `AtomPairs` then
    /// moves an ATOM pair's prefill to that rank.
    pub fn prefill_on_decode_rank(&self) -> bool {
        let idx2idx = matches!(
            self.atom_pd_rank_mapping_policy,
            AtomPdRankMappingPolicy::Idx2Idx
        );
        match self.connection_mode {
            ConnectionMode::Grpc { .. } => idx2idx,
            ConnectionMode::Http => idx2idx && matches!(self.backend, BackendType::Atom),
        }
    }

    /// Whether the HTTP PD router dispatches an ATOM relay's decode leg
    /// concurrently with prefill: `--atom-pd-concurrent` on the ATOM backend.
    pub fn atom_pd_concurrent_dispatch(&self) -> bool {
        matches!(self.backend, BackendType::Atom) && self.atom_pd_concurrent
    }

    /// What `kv_share_weight` and `kv_storage_weight` count the tiers below a worker's
    /// device cache for, as the `KvTiers` of the context built from this config hold them.
    pub fn kv_tier_weights(&self) -> TierWeights {
        TierWeights {
            shared: self.kv_share_weight,
            stored: self.kv_storage_weight,
        }
    }

    /// Create a new configuration with mode and policy
    pub fn new(mode: RoutingMode, policy: PolicyConfig) -> Self {
        Self {
            mode,
            policy,
            ..Default::default()
        }
    }

    /// Validate the configuration
    pub fn validate(&self) -> ConfigResult<()> {
        crate::config::validation::ConfigValidator::validate(self)
    }

    /// Get the routing mode type as a string
    pub fn mode_type(&self) -> &'static str {
        match self.mode {
            RoutingMode::Regular { .. } => "regular",
            RoutingMode::PrefillDecode { .. } => "prefill_decode",
        }
    }

    /// Check if metrics are enabled
    pub fn has_metrics(&self) -> bool {
        self.metrics.is_some()
    }

    /// Compute the effective retry config considering disable flag
    pub fn effective_retry_config(&self) -> RetryConfig {
        let mut cfg = self.retry.clone();
        if self.disable_retries {
            cfg.max_retries = 1;
        }
        cfg
    }

    /// Compute the effective circuit breaker config considering disable flag
    pub fn effective_circuit_breaker_config(&self) -> CircuitBreakerConfig {
        let mut cfg = self.circuit_breaker.clone();
        if self.disable_circuit_breaker {
            cfg.failure_threshold = u32::MAX;
        }
        cfg
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `prefill_on_decode_rank` under `connection_mode`, for every backend and rank mapping.
    fn plans_prefill_on_the_decode_rank(
        connection_mode: ConnectionMode,
    ) -> Vec<(BackendType, AtomPdRankMappingPolicy, bool)> {
        let mut plans = Vec::new();
        for backend in [BackendType::Sglang, BackendType::Vllm, BackendType::Atom] {
            for mapping in [
                AtomPdRankMappingPolicy::None,
                AtomPdRankMappingPolicy::Idx2Idx,
            ] {
                let config = RouterConfig {
                    backend,
                    atom_pd_rank_mapping_policy: mapping,
                    connection_mode: connection_mode.clone(),
                    ..Default::default()
                };
                plans.push((backend, mapping, config.prefill_on_decode_rank()));
            }
        }
        plans
    }

    #[test]
    fn over_http_only_atom_with_idx2idx_plans_prefill_on_the_decode_rank() {
        for (backend, mapping, plans) in plans_prefill_on_the_decode_rank(ConnectionMode::Http) {
            let atom_idx2idx = matches!(
                (backend, mapping),
                (BackendType::Atom, AtomPdRankMappingPolicy::Idx2Idx)
            );
            assert_eq!(plans, atom_idx2idx, "{backend:?} {mapping}");
        }
    }

    #[test]
    fn over_grpc_idx2idx_plans_prefill_on_the_decode_rank_for_every_backend() {
        let grpc = ConnectionMode::Grpc { port: None };
        for (backend, mapping, plans) in plans_prefill_on_the_decode_rank(grpc) {
            let idx2idx = mapping == AtomPdRankMappingPolicy::Idx2Idx;
            assert_eq!(plans, idx2idx, "{backend:?} {mapping}");
        }
    }

    #[test]
    fn dp_ranks_are_addressed_on_the_named_pools() {
        let config = |dp_aware, pools: &[&str]| RouterConfig {
            dp_aware,
            dp_aware_pools: pools.iter().map(|pool| pool.to_string()).collect(),
            ..Default::default()
        };
        let prefill = WorkerType::Prefill {
            bootstrap_port: None,
        };
        let types = [
            WorkerType::Regular,
            prefill,
            WorkerType::Decode,
            WorkerType::Encode,
        ];
        for worker_type in &types {
            assert!(config(true, &[]).addresses_dp_ranks(worker_type));
            assert!(!config(false, &[]).addresses_dp_ranks(worker_type));
            assert!(!config(false, &["prefill"]).addresses_dp_ranks(worker_type));
            assert_eq!(
                config(true, &["prefill", "encode"]).addresses_dp_ranks(worker_type),
                matches!(worker_type, WorkerType::Prefill { .. } | WorkerType::Encode),
                "{worker_type}"
            );
        }
    }

    #[test]
    fn session_affinity_flags_that_do_nothing_are_a_warning() {
        let pd = |prefill_policy| RoutingMode::PrefillDecode {
            prefill_urls: vec![("http://p:8000".to_string(), None)],
            decode_urls: vec!["http://d:8000".to_string()],
            prefill_policy,
            decode_policy: None,
            encode: Default::default(),
        };
        let regular = RoutingMode::Regular {
            worker_urls: vec!["http://w:8000".to_string()],
        };
        let cache_aware = PolicyConfig::CacheAware {
            cache_threshold: 0.5,
            balance_abs_threshold: 32,
            balance_rel_threshold: 1.1,
            eviction_interval_secs: 0,
            max_tree_size: 100,
        };
        let warnings =
            |mode: &RoutingMode, policy: &PolicyConfig, soft, pools: &[SessionAffinityPool]| {
                let config = RouterConfig {
                    mode: mode.clone(),
                    policy: policy.clone(),
                    session_affinity: SessionAffinityConfig {
                        mode: if soft {
                            SessionAffinityMode::Soft
                        } else {
                            SessionAffinityMode::Hard
                        },
                        pools: pools.to_vec(),
                        ..Default::default()
                    },
                    ..Default::default()
                };
                config.session_affinity_warnings()
            };
        use SessionAffinityPool::{Decode, Prefill, Regular};
        assert!(warnings(&regular, &cache_aware, false, &[]).is_empty());
        assert!(warnings(&regular, &cache_aware, true, &[Regular]).is_empty());
        // Soft without cache_aware's pool listed, or without cache_aware.
        let soft = warnings(&regular, &cache_aware, true, &[]);
        assert_eq!(soft.len(), 1);
        assert!(soft[0].contains("--session-affinity-mode soft"), "{soft:?}");
        // A worker's policy label can still select cache_aware in the regular pool.
        assert!(
            soft[0].contains("policy label selects cache_aware"),
            "{soft:?}"
        );
        assert_eq!(
            warnings(&regular, &PolicyConfig::Random, true, &[Regular]),
            soft
        );
        // PD: the prefill pool's own policy counts.
        let pd_cache_aware = pd(Some(cache_aware.clone()));
        assert!(warnings(&pd_cache_aware, &PolicyConfig::Random, true, &[Prefill]).is_empty());
        assert_eq!(
            warnings(&pd_cache_aware, &PolicyConfig::Random, true, &[Decode]),
            soft
        );
        // A listed pool the mode does not start.
        let unstarted = warnings(&regular, &cache_aware, false, &[Prefill, Decode]);
        assert_eq!(unstarted.len(), 2);
        assert!(
            unstarted[0].contains("lists prefill, which"),
            "{unstarted:?}"
        );
        assert!(
            unstarted[1].contains("lists decode, which"),
            "{unstarted:?}"
        );
        assert_eq!(
            warnings(&pd(None), &cache_aware, false, &[Regular]).len(),
            1
        );
        assert!(warnings(&pd(None), &cache_aware, false, &[Prefill, Decode]).is_empty());
    }

    #[test]
    fn a_pool_list_that_names_no_pool_of_the_mode_is_a_warning() {
        let pd = RoutingMode::PrefillDecode {
            prefill_urls: vec![("http://p:8000".to_string(), None)],
            decode_urls: vec!["http://d:8000".to_string()],
            prefill_policy: None,
            decode_policy: None,
            encode: Default::default(),
        };
        let regular = RoutingMode::Regular {
            worker_urls: vec!["http://w:8000".to_string()],
        };
        let warning = |mode: &RoutingMode, dp_aware, pools: &[&str]| {
            let config = RouterConfig {
                mode: mode.clone(),
                // Encode workers need the ATOM backend.
                backend: BackendType::Atom,
                dp_aware,
                dp_aware_pools: pools.iter().map(|pool| pool.to_string()).collect(),
                ..Default::default()
            };
            // Never an error: workers of any pool can be added later.
            assert_eq!(
                config.validate().map_err(|e| e.to_string()),
                Ok(()),
                "{pools:?}"
            );
            config.dp_aware_pools_warning()
        };
        let message = warning(&regular, true, &["prefill", "decode"]).unwrap();
        assert!(
            message.contains("--dp-aware-pools prefill,decode names no pool"),
            "{message}"
        );
        assert!(warning(&pd, true, &["regular"]).is_some());
        assert_eq!(warning(&regular, true, &["regular", "prefill"]), None);
        // Encode is a pool of the mode only where it starts encode workers.
        assert!(warning(&pd, true, &["encode"]).is_some());
        let mut pd_encode = pd.clone();
        if let RoutingMode::PrefillDecode { encode, .. } = &mut pd_encode {
            encode.urls = vec!["http://e:8000".to_string()];
        }
        assert_eq!(warning(&pd_encode, true, &["encode"]), None);
        assert_eq!(warning(&pd, true, &["decode", "encode"]), None);
        assert_eq!(warning(&regular, true, &[]), None);
        assert_eq!(warning(&regular, false, &[]), None);
    }

    #[test]
    fn prepare_pool_defaults_overrides_and_legacy_config_deserialization() {
        let config = RouterConfig::default();
        let workers = default_prepare_workers();
        assert_eq!(config.resolved_prepare_workers(), workers);
        let pool = config.resolved_prepare_pool().unwrap();
        assert_eq!(pool.queue_capacity, workers * 10);
        assert_eq!(pool.queue_timeout, Duration::from_millis(250));
        assert_eq!(pool.prepare_timeout, Duration::from_secs(5));
        assert_eq!(config.prepare_pool.queue_capacity, None);
        assert_eq!(config.resolved_max_tokenize_bytes(), 1024 * 1024);
        let mut legacy = serde_json::to_value(&config).unwrap();
        legacy.as_object_mut().unwrap().remove("prepare_pool");
        let restored: RouterConfig = serde_json::from_value(legacy).unwrap();
        assert_eq!(restored.prepare_pool, PreparePoolConfig::default());

        // Removed options in saved configs are ignored.
        let partial: PreparePoolConfig = serde_json::from_str(
            r#"{"workers":2,"shutdown_grace_ms":3000,"parse_inline_max_bytes":1024,
                "max_retained_input_bytes":1024}"#,
        )
        .unwrap();
        assert_eq!(partial.workers, Some(2));
        assert_eq!(partial.queue_capacity, None);
        let config = RouterConfig {
            prepare_pool: partial,
            ..Default::default()
        };
        assert_eq!(config.resolved_prepare_pool().unwrap().queue_capacity, 20);

        // An explicit queue capacity overrides the per-worker multiplier.
        let prepare_pool = serde_json::from_str(r#"{"workers":2,"queue_capacity":6}"#).unwrap();
        let config = RouterConfig {
            prepare_pool,
            ..Default::default()
        };
        config.validate().unwrap();
        assert_eq!(config.resolved_prepare_pool().unwrap().queue_capacity, 6);
    }

    #[cfg(feature = "ext-proc")]
    #[test]
    fn prepare_pool_resolves_enabled_legacy_options_and_common_overrides() {
        let mut config = RouterConfig::default();
        config.ext_proc.enabled = true;
        let workers = default_prepare_workers();
        assert_eq!(config.resolved_prepare_workers(), workers);
        config.ext_proc.enabled = false;
        config.ext_proc.parser_concurrency = Some(3);
        config.ext_proc.max_tokenize_bytes = Some(4096);
        // Merely compiling ext-proc must not change the ordinary HTTP limits.
        assert_eq!(config.resolved_prepare_workers(), workers);
        assert_eq!(config.resolved_max_tokenize_bytes(), 1024 * 1024);
        config.ext_proc.enabled = true;
        assert_eq!(config.resolved_prepare_workers(), 3);
        assert_eq!(config.resolved_prepare_pool().unwrap().queue_capacity, 30);
        assert_eq!(config.resolved_max_tokenize_bytes(), 4096);
        config.prepare_pool.workers = Some(1);
        config.prepare_pool.max_tokenize_bytes = Some(8192);
        assert_eq!(config.resolved_prepare_workers(), 1);
        assert_eq!(config.resolved_prepare_pool().unwrap().queue_capacity, 10);
        assert_eq!(config.resolved_max_tokenize_bytes(), 8192);
    }

    #[cfg(feature = "ext-proc")]
    #[test]
    fn legacy_ext_proc_config_file_still_sets_preparation_limits() {
        let mut legacy = serde_json::to_value(RouterConfig::default()).unwrap();
        legacy.as_object_mut().unwrap().remove("prepare_pool");
        legacy["ext_proc"] = serde_json::json!({
            "enabled": true,
            "parser_concurrency": 3,
            "max_tokenize_bytes": 4096,
        });
        let config: RouterConfig = serde_json::from_value(legacy).unwrap();
        config.validate().unwrap();
        assert_eq!(config.ext_proc.parser_concurrency, Some(3));
        assert_eq!(config.resolved_prepare_workers(), 3);
        assert_eq!(config.resolved_prepare_pool().unwrap().queue_capacity, 30);
        assert_eq!(config.resolved_max_tokenize_bytes(), 4096);
    }

    #[test]
    fn session_keys_are_resolved_per_mode() {
        let grouped = SessionAffinityConfig {
            ttl_secs: 60,
            parent_mode: SessionParentMode::Group,
            ..SessionAffinityConfig::default()
        };
        let config = |connection_mode, session_affinity| RouterConfig {
            connection_mode,
            session_affinity,
            ..RouterConfig::default()
        };
        let off = SessionAffinityConfig {
            session_id_headers: Vec::new(),
            ..grouped.clone()
        };
        for (name, config, keys) in [
            (
                "http",
                config(ConnectionMode::Http, grouped.clone()),
                Some(SessionKeys {
                    headers: DEFAULT_SESSION_ID_HEADERS.map(str::to_string).to_vec(),
                    parent_mode: SessionParentMode::Group,
                }),
            ),
            (
                "grpc",
                config(ConnectionMode::Grpc { port: None }, grouped.clone()),
                None,
            ),
            ("off", config(ConnectionMode::Http, off), None),
        ] {
            let settings = config.session_settings();
            assert_eq!(settings.keys, keys, "{name}");
            assert_eq!(settings.ttl_secs, 60, "{name}");
        }
    }

    #[test]
    fn test_router_config_default() {
        let config = RouterConfig::default();

        assert!(
            matches!(config.mode, RoutingMode::Regular { worker_urls } if worker_urls.is_empty())
        );
        assert!(matches!(config.policy, PolicyConfig::Random));
        assert_eq!(config.host, "0.0.0.0");
        assert_eq!(config.port, 3001);
        assert_eq!(config.max_payload_size, 536_870_912);
        assert_eq!(config.request_timeout_secs, 1800);
        assert_eq!(config.worker_startup_timeout_secs, 1800);
        assert_eq!(config.worker_startup_check_interval_secs, 30);
        assert!(config.metrics.is_none());
        assert!(config.log_dir.is_none());
        assert!(config.log_level.is_none());
    }

    #[test]
    fn test_router_config_new() {
        let mode = RoutingMode::Regular {
            worker_urls: vec!["http://worker1".to_string(), "http://worker2".to_string()],
        };
        let policy = PolicyConfig::RoundRobin;

        let config = RouterConfig::new(mode, policy);

        match config.mode {
            RoutingMode::Regular { worker_urls } => {
                assert_eq!(worker_urls.len(), 2);
                assert_eq!(worker_urls[0], "http://worker1");
                assert_eq!(worker_urls[1], "http://worker2");
            }
            _ => panic!("Expected Regular mode"),
        }

        assert!(matches!(config.policy, PolicyConfig::RoundRobin));
        assert_eq!(config.host, "0.0.0.0");
        assert_eq!(config.port, 3001);
    }

    #[test]
    fn test_router_config_serialization() {
        let config = RouterConfig::builder()
            .regular_mode(vec!["http://worker1".to_string()])
            .random_policy()
            .host("0.0.0.0")
            .port(8080)
            .log_dir("/var/log")
            .log_level("debug")
            .build_unchecked();

        let json = serde_json::to_string(&config).unwrap();
        let deserialized: RouterConfig = serde_json::from_str(&json).unwrap();

        assert_eq!(config.host, deserialized.host);
        assert_eq!(config.port, deserialized.port);
        assert_eq!(config.max_payload_size, deserialized.max_payload_size);
        assert_eq!(config.log_dir, deserialized.log_dir);
        assert_eq!(config.log_level, deserialized.log_level);
        assert!(deserialized.metrics.is_none());
    }

    #[test]
    fn test_routing_mode_is_pd_mode() {
        let regular = RoutingMode::Regular {
            worker_urls: vec!["http://worker1".to_string()],
        };
        assert!(!regular.is_pd_mode());

        let pd = RoutingMode::PrefillDecode {
            prefill_urls: vec![("http://prefill1".to_string(), Some(8001))],
            decode_urls: vec!["http://decode1".to_string()],
            prefill_policy: None,
            decode_policy: None,
            encode: Default::default(),
        };
        assert!(pd.is_pd_mode());
    }

    #[test]
    fn test_routing_mode_worker_count() {
        let regular = RoutingMode::Regular {
            worker_urls: vec![
                "http://worker1".to_string(),
                "http://worker2".to_string(),
                "http://worker3".to_string(),
            ],
        };
        assert_eq!(regular.worker_count(), 3);

        let pd = RoutingMode::PrefillDecode {
            prefill_urls: vec![
                ("http://prefill1".to_string(), Some(8001)),
                ("http://prefill2".to_string(), None),
            ],
            decode_urls: vec![
                "http://decode1".to_string(),
                "http://decode2".to_string(),
                "http://decode3".to_string(),
            ],
            prefill_policy: None,
            decode_policy: None,
            encode: Default::default(),
        };
        assert_eq!(pd.worker_count(), 5);

        let empty_regular = RoutingMode::Regular {
            worker_urls: vec![],
        };
        assert_eq!(empty_regular.worker_count(), 0);
    }

    #[test]
    fn test_routing_mode_serialization() {
        let regular = RoutingMode::Regular {
            worker_urls: vec!["http://worker1".to_string()],
        };
        let json = serde_json::to_string(&regular).unwrap();
        assert!(json.contains("\"type\":\"regular\""));
        assert!(json.contains("\"worker_urls\""));

        let pd = RoutingMode::PrefillDecode {
            prefill_urls: vec![("http://prefill1".to_string(), Some(8001))],
            decode_urls: vec!["http://decode1".to_string()],
            prefill_policy: None,
            decode_policy: None,
            encode: Default::default(),
        };
        let json = serde_json::to_string(&pd).unwrap();
        assert!(json.contains("\"type\":\"prefill_decode\""));
        assert!(json.contains("\"prefill_urls\""));
        assert!(json.contains("\"decode_urls\""));
    }

    #[test]
    fn test_policy_config_name() {
        assert_eq!(PolicyConfig::Random.name(), "random");
        assert_eq!(PolicyConfig::RoundRobin.name(), "round_robin");
        assert_eq!(PolicyConfig::dp_sticky().name(), "dp_sticky");

        let cache_aware = PolicyConfig::CacheAware {
            cache_threshold: 0.8,
            balance_abs_threshold: 10,
            balance_rel_threshold: 1.5,
            eviction_interval_secs: 300,
            max_tree_size: 1000,
        };
        assert_eq!(cache_aware.name(), "cache_aware");

        let power_of_two = PolicyConfig::PowerOfTwo {
            load_check_interval_secs: 60,
        };
        assert_eq!(power_of_two.name(), "power_of_two");

        let agentic: PolicyConfig = serde_json::from_str(r#"{"type":"agentic"}"#).unwrap();
        assert_eq!(agentic.name(), "agentic");
        assert!(matches!(
            agentic,
            PolicyConfig::Agentic {
                request_token_equivalent: 512,
                eviction_interval_secs: 120,
                max_tree_size: 67108864,
            }
        ));
    }

    #[test]
    fn test_policy_config_serialization() {
        let random = PolicyConfig::Random;
        let json = serde_json::to_string(&random).unwrap();
        assert_eq!(json, r#"{"type":"random"}"#);

        let dp_sticky = PolicyConfig::dp_sticky();
        let json = serde_json::to_string(&dp_sticky).unwrap();
        assert_eq!(
            json,
            r#"{"type":"dp_sticky","request_token_equivalent":512,"rebalance_factor":null,"rebalance_slack":0,"migrate_gap":null,"migrate_prefix_tokens":null}"#
        );
        // A config written before dp_sticky had settings takes their defaults.
        let parsed: PolicyConfig = serde_json::from_str(r#"{"type":"dp_sticky"}"#).unwrap();
        assert_eq!(format!("{parsed:?}"), format!("{dp_sticky:?}"));

        let cache_aware = PolicyConfig::CacheAware {
            cache_threshold: 0.8,
            balance_abs_threshold: 10,
            balance_rel_threshold: 1.5,
            eviction_interval_secs: 300,
            max_tree_size: 1000,
        };
        let json = serde_json::to_string(&cache_aware).unwrap();
        assert!(json.contains("\"type\":\"cache_aware\""));
        assert!(json.contains("\"cache_threshold\":0.8"));
        assert!(json.contains("\"balance_abs_threshold\":10"));

        let power_of_two = PolicyConfig::PowerOfTwo {
            load_check_interval_secs: 60,
        };
        let json = serde_json::to_string(&power_of_two).unwrap();
        assert!(json.contains("\"type\":\"power_of_two\""));
        assert!(json.contains("\"load_check_interval_secs\":60"));
    }

    #[test]
    fn test_cache_aware_parameters() {
        let cache_aware = PolicyConfig::CacheAware {
            cache_threshold: 0.75,
            balance_abs_threshold: 20,
            balance_rel_threshold: 2.0,
            eviction_interval_secs: 600,
            max_tree_size: 5000,
        };

        match cache_aware {
            PolicyConfig::CacheAware {
                cache_threshold,
                balance_abs_threshold,
                balance_rel_threshold,
                eviction_interval_secs,
                max_tree_size,
            } => {
                assert!((cache_threshold - 0.75).abs() < 0.0001);
                assert_eq!(balance_abs_threshold, 20);
                assert!((balance_rel_threshold - 2.0).abs() < 0.0001);
                assert_eq!(eviction_interval_secs, 600);
                assert_eq!(max_tree_size, 5000);
            }
            _ => panic!("Expected CacheAware"),
        }
    }

    #[test]
    fn test_power_of_two_parameters() {
        let power_of_two = PolicyConfig::PowerOfTwo {
            load_check_interval_secs: 120,
        };

        match power_of_two {
            PolicyConfig::PowerOfTwo {
                load_check_interval_secs,
            } => {
                assert_eq!(load_check_interval_secs, 120);
            }
            _ => panic!("Expected PowerOfTwo"),
        }
    }

    #[test]
    fn test_metrics_config_default() {
        let config = MetricsConfig::default();

        assert_eq!(config.port, 29000);
        assert_eq!(config.host, "0.0.0.0");
    }

    #[test]
    fn test_metrics_config_custom() {
        let config = MetricsConfig {
            port: 9090,
            host: "0.0.0.0".to_string(),
        };

        assert_eq!(config.port, 9090);
        assert_eq!(config.host, "0.0.0.0");
    }

    #[test]
    fn test_mode_type() {
        let config = RouterConfig::builder()
            .regular_mode(vec![])
            .build_unchecked();
        assert_eq!(config.mode_type(), "regular");

        let config = RouterConfig::builder()
            .prefill_decode_mode(vec![], vec![])
            .build_unchecked();
        assert_eq!(config.mode_type(), "prefill_decode");
    }

    #[test]
    fn test_has_metrics() {
        let config = RouterConfig::default();
        assert!(!config.has_metrics());

        let config = RouterConfig::builder()
            .metrics_config(MetricsConfig::default())
            .build_unchecked();
        assert!(config.has_metrics());
    }

    #[test]
    fn test_large_worker_lists() {
        let large_urls: Vec<String> = (0..1000).map(|i| format!("http://worker{}", i)).collect();

        let config = RouterConfig::builder()
            .regular_mode(large_urls.clone())
            .build_unchecked();

        assert_eq!(config.mode.worker_count(), 1000);

        let json = serde_json::to_string(&config).unwrap();
        let deserialized: RouterConfig = serde_json::from_str(&json).unwrap();

        match deserialized.mode {
            RoutingMode::Regular { worker_urls } => {
                assert_eq!(worker_urls.len(), 1000);
            }
            _ => panic!("Expected Regular mode"),
        }
    }

    #[test]
    fn test_unicode_in_config() {
        let config = RouterConfig::builder()
            .regular_mode(vec![
                "http://работник1".to_string(),
                "http://工作者2".to_string(),
            ])
            .log_dir("/日志/目录")
            .build_unchecked();

        let json = serde_json::to_string(&config).unwrap();
        let deserialized: RouterConfig = serde_json::from_str(&json).unwrap();

        match deserialized.mode {
            RoutingMode::Regular { worker_urls } => {
                assert_eq!(worker_urls[0], "http://работник1");
                assert_eq!(worker_urls[1], "http://工作者2");
            }
            _ => panic!("Expected Regular mode"),
        }

        assert_eq!(deserialized.log_dir, Some("/日志/目录".to_string()));
    }

    #[test]
    fn test_empty_string_fields() {
        let config = RouterConfig::builder()
            .host("")
            .log_dir("")
            .log_level("")
            .build_unchecked();

        assert_eq!(config.host, "");
        assert_eq!(config.log_dir, Some("".to_string()));
        assert_eq!(config.log_level, Some("".to_string()));
    }

    #[test]
    fn test_full_pd_mode_config() {
        let config = RouterConfig::builder()
            .prefill_decode_mode(
                vec![
                    ("http://prefill1:8000".to_string(), Some(8001)),
                    ("http://prefill2:8000".to_string(), None),
                ],
                vec![
                    "http://decode1:8000".to_string(),
                    "http://decode2:8000".to_string(),
                ],
            )
            .power_of_two_policy(30)
            .host("0.0.0.0")
            .port(3000)
            .max_payload_size(1048576)
            .request_timeout_secs(120)
            .worker_startup_timeout_secs(60)
            .worker_startup_check_interval_secs(5)
            .enable_metrics("0.0.0.0", 9090)
            .log_dir("/var/log/atomesh")
            .log_level("info")
            .max_concurrent_requests(64)
            .build_unchecked();

        assert!(config.mode.is_pd_mode());
        assert_eq!(config.mode.worker_count(), 4);
        assert_eq!(config.policy.name(), "power_of_two");
        assert!(config.has_metrics());
    }

    #[test]
    fn test_full_regular_mode_config() {
        let config = RouterConfig::builder()
            .regular_mode(vec![
                "http://worker1:8000".to_string(),
                "http://worker2:8000".to_string(),
                "http://worker3:8000".to_string(),
            ])
            .cache_aware_policy(0.9, 5, 1.2, 600, 10000)
            .host("0.0.0.0")
            .port(3001)
            .max_payload_size(536870912)
            .request_timeout_secs(300)
            .worker_startup_timeout_secs(180)
            .worker_startup_check_interval_secs(15)
            .metrics_config(MetricsConfig::default())
            .log_level("debug")
            .max_concurrent_requests(64)
            .build_unchecked();

        assert!(!config.mode.is_pd_mode());
        assert_eq!(config.mode.worker_count(), 3);
        assert_eq!(config.policy.name(), "cache_aware");
        assert!(config.has_metrics());
    }

    #[test]
    fn test_config_with_all_options() {
        let config = RouterConfig::builder()
            .regular_mode(vec!["http://worker1".to_string()])
            .round_robin_policy()
            .host("::1") // IPv6
            .port(8888)
            .max_payload_size(1024 * 1024 * 512) // 512MB
            .request_timeout_secs(900)
            .worker_startup_timeout_secs(600)
            .worker_startup_check_interval_secs(20)
            .enable_metrics("::", 9999) // IPv6 any
            .log_dir("/opt/logs/atomesh")
            .log_level("trace")
            .max_concurrent_requests(64)
            .build_unchecked();

        assert!(config.has_metrics());
        assert_eq!(config.mode_type(), "regular");

        let json = serde_json::to_string_pretty(&config).unwrap();
        let deserialized: RouterConfig = serde_json::from_str(&json).unwrap();

        assert_eq!(deserialized.host, "::1");
        assert_eq!(deserialized.port, 8888);
    }

    #[test]
    fn load_sample_interval_is_the_smallest_power_of_two_interval_else_the_startup_check() {
        let power_of_two = |load_check_interval_secs| PolicyConfig::PowerOfTwo {
            load_check_interval_secs,
        };
        let regular = || RoutingMode::Regular {
            worker_urls: vec![],
        };
        let pd = |prefill_policy, decode_policy| RoutingMode::PrefillDecode {
            prefill_urls: vec![("http://prefill1".to_string(), None)],
            decode_urls: vec!["http://decode1".to_string()],
            prefill_policy,
            decode_policy,
            encode: Default::default(),
        };
        // The startup check interval, 7 s, is none of the policies'.
        let interval = |mode, policy| {
            let config = RouterConfig {
                worker_startup_check_interval_secs: 7,
                ..RouterConfig::new(mode, policy)
            };
            config.load_sample_interval_secs()
        };

        assert_eq!(interval(regular(), power_of_two(5)), 5);
        // P/D: the smallest of the prefill, decode and main policies'.
        let pools = pd(Some(power_of_two(30)), Some(power_of_two(10)));
        assert_eq!(interval(pools, PolicyConfig::Random), 10);
        let pools = pd(Some(power_of_two(30)), None);
        assert_eq!(interval(pools, power_of_two(20)), 20);
        let pools = pd(None, Some(power_of_two(30)));
        assert_eq!(interval(pools, PolicyConfig::RoundRobin), 30);
        // No power_of_two: the startup check interval.
        assert_eq!(interval(regular(), PolicyConfig::RoundRobin), 7);
        assert_eq!(interval(pd(None, None), PolicyConfig::Random), 7);
        // The encode pool's own policy is not one of them: its workers have no load to
        // sample, beside a decode pool's power_of_two or alone.
        let encode_pool = |decode_policy| {
            let mut pools = pd(None, decode_policy);
            if let RoutingMode::PrefillDecode { encode, .. } = &mut pools {
                encode.policy = Some(power_of_two(3));
            }
            pools
        };
        let pools = encode_pool(Some(power_of_two(30)));
        assert_eq!(interval(pools, PolicyConfig::RoundRobin), 30);
        assert_eq!(interval(encode_pool(None), PolicyConfig::RoundRobin), 7);
    }

    #[test]
    fn test_pd_policy_fallback_both_specified() {
        let pd = RoutingMode::PrefillDecode {
            prefill_urls: vec![("http://prefill1".to_string(), None)],
            decode_urls: vec!["http://decode1".to_string()],
            prefill_policy: Some(PolicyConfig::CacheAware {
                cache_threshold: 0.5,
                balance_abs_threshold: 32,
                balance_rel_threshold: 1.1,
                eviction_interval_secs: 60,
                max_tree_size: 1000,
            }),
            decode_policy: Some(PolicyConfig::PowerOfTwo {
                load_check_interval_secs: 60,
            }),
            encode: Default::default(),
        };

        let main_policy = PolicyConfig::Random;

        match pd.get_prefill_policy(&main_policy) {
            PolicyConfig::CacheAware { .. } => {}
            _ => panic!("Expected CacheAware for prefill"),
        }

        match pd.get_decode_policy(&main_policy) {
            PolicyConfig::PowerOfTwo { .. } => {}
            _ => panic!("Expected PowerOfTwo for decode"),
        }
    }

    #[test]
    fn test_pd_policy_fallback_only_prefill() {
        let pd = RoutingMode::PrefillDecode {
            prefill_urls: vec![("http://prefill1".to_string(), None)],
            decode_urls: vec!["http://decode1".to_string()],
            prefill_policy: Some(PolicyConfig::CacheAware {
                cache_threshold: 0.5,
                balance_abs_threshold: 32,
                balance_rel_threshold: 1.1,
                eviction_interval_secs: 60,
                max_tree_size: 1000,
            }),
            decode_policy: None,
            encode: Default::default(),
        };

        let main_policy = PolicyConfig::RoundRobin;

        match pd.get_prefill_policy(&main_policy) {
            PolicyConfig::CacheAware { .. } => {}
            _ => panic!("Expected CacheAware for prefill"),
        }

        match pd.get_decode_policy(&main_policy) {
            PolicyConfig::RoundRobin => {}
            _ => panic!("Expected RoundRobin for decode"),
        }
    }

    #[test]
    fn test_pd_policy_fallback_only_decode() {
        let pd = RoutingMode::PrefillDecode {
            prefill_urls: vec![("http://prefill1".to_string(), None)],
            decode_urls: vec!["http://decode1".to_string()],
            prefill_policy: None,
            decode_policy: Some(PolicyConfig::PowerOfTwo {
                load_check_interval_secs: 60,
            }),
            encode: Default::default(),
        };

        let main_policy = PolicyConfig::Random;

        match pd.get_prefill_policy(&main_policy) {
            PolicyConfig::Random => {}
            _ => panic!("Expected Random for prefill"),
        }

        match pd.get_decode_policy(&main_policy) {
            PolicyConfig::PowerOfTwo { .. } => {}
            _ => panic!("Expected PowerOfTwo for decode"),
        }
    }

    #[test]
    fn test_pd_policy_fallback_none_specified() {
        let pd = RoutingMode::PrefillDecode {
            prefill_urls: vec![("http://prefill1".to_string(), None)],
            decode_urls: vec!["http://decode1".to_string()],
            prefill_policy: None,
            decode_policy: None,
            encode: Default::default(),
        };

        let main_policy = PolicyConfig::CacheAware {
            cache_threshold: 0.7,
            balance_abs_threshold: 20,
            balance_rel_threshold: 1.5,
            eviction_interval_secs: 300,
            max_tree_size: 2000,
        };

        match pd.get_prefill_policy(&main_policy) {
            PolicyConfig::CacheAware {
                cache_threshold, ..
            } => {
                assert!((cache_threshold - 0.7).abs() < 0.0001);
            }
            _ => panic!("Expected CacheAware for prefill"),
        }

        match pd.get_decode_policy(&main_policy) {
            PolicyConfig::CacheAware {
                cache_threshold, ..
            } => {
                assert!((cache_threshold - 0.7).abs() < 0.0001);
            }
            _ => panic!("Expected CacheAware for decode"),
        }
    }

    #[test]
    fn test_regular_mode_policy_fallback() {
        let regular = RoutingMode::Regular {
            worker_urls: vec!["http://worker1".to_string()],
        };

        let main_policy = PolicyConfig::RoundRobin;

        match regular.get_prefill_policy(&main_policy) {
            PolicyConfig::RoundRobin => {}
            _ => panic!("Expected RoundRobin for regular mode"),
        }

        match regular.get_decode_policy(&main_policy) {
            PolicyConfig::RoundRobin => {}
            _ => panic!("Expected RoundRobin for regular mode"),
        }
    }
}
