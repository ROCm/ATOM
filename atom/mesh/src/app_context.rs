use std::{
    collections::HashMap,
    sync::{Arc, OnceLock},
    time::Duration,
};

use data_connector::{
    ConversationItemStorage, ConversationStorage, MemoryConversationItemStorage,
    MemoryConversationStorage, MemoryResponseStorage, ResponseStorage,
};
use parking_lot::{RwLock, RwLockReadGuard};
use reqwest::Client;

use crate::{
    config::{RouterConfig, SessionSettings},
    core::{
        model_profile::{ModelProfile, ModelProfiles},
        prepare_pool::PrepareHandle,
        steps::WorkflowEngines,
        BackendProfile, JobQueue, LoadMonitor, Worker, WorkerRegistry, WorkerService,
    },
    kv_events::KvEventMonitor,
    kv_storage::StorageSources,
    middleware::TokenBucket,
    observability::inflight_tracker::InFlightRequestTracker,
    policies::{KvTiers, PolicyRegistry},
    reasoning_parser::ParserFactory as ReasoningParserFactory,
    routers::{
        atom_bridge::AtomBridgeRuntime,
        prepare::{
            chat_render::ChatControls, fast_tokenizer::TokenizeLimits,
            thread_tokenizer::release_copies,
        },
        router_manager::RouterManager,
    },
    tokenizer::registry::TokenizerRegistry,
    tool_parser::ParserFactory as ToolParserFactory,
};

/// See [`AppContext::set_worker_admission`].
pub(crate) type WorkerAdmission = Arc<dyn Fn(&dyn Worker) -> Result<(), String> + Send + Sync>;

/// [`AppContext::worker_admission`].
pub(crate) struct WorkerAdmissionGuard<'a>(RwLockReadGuard<'a, Option<WorkerAdmission>>);

impl WorkerAdmissionGuard<'_> {
    /// Whether the router can serve `worker`: any worker before a router set
    /// its check.
    pub(crate) fn admit(&self, worker: &dyn Worker) -> Result<(), String> {
        self.0.as_ref().map_or(Ok(()), |admit| admit(worker))
    }
}

/// Error type for AppContext builder
#[derive(Debug)]
pub struct AppContextBuildError(&'static str);

impl std::fmt::Display for AppContextBuildError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Missing required field: {}", self.0)
    }
}

impl std::error::Error for AppContextBuildError {}

#[derive(Clone)]
pub struct AppContext {
    pub prepare_pool: PrepareHandle,
    pub client: Client,
    pub router_config: RouterConfig,
    /// What `router_config.backend` means for a worker's load, DP size, KV event block
    /// size and DP rank: read here, not from the backend, by whoever needs one of them.
    pub backend_profile: BackendProfile,
    pub rate_limiter: Option<Arc<TokenBucket>>,
    pub admission: Arc<crate::core::admission::AdmissionController>,
    pub tokenizer_registry: Arc<TokenizerRegistry>,
    /// The encoder ATOM renders a tokenizer's chats with, by registry id, for
    /// the checkpoints that have their own (`chat_render`).
    pub(crate) chat_controls: Arc<RwLock<HashMap<String, ChatControls>>>,
    /// Each model's profile, which registration admits and removal forgets.
    pub(crate) model_profiles: Arc<ModelProfiles>,
    /// The router's check of a worker it can serve, set when the router is
    /// built (`GrpcPDRouter::new`, which checks the workers registered by
    /// then): registration refuses a later worker it rejects. Registration
    /// holds it while it checks and inserts its workers.
    worker_admission: Arc<RwLock<Option<WorkerAdmission>>>,
    /// `router_config`'s tokenization byte limits.
    pub(crate) tokenize_limits: TokenizeLimits,
    pub reasoning_parser_factory: Option<ReasoningParserFactory>,
    pub tool_parser_factory: Option<ToolParserFactory>,
    pub worker_registry: Arc<WorkerRegistry>,
    pub policy_registry: Arc<PolicyRegistry>,
    pub router_manager: Option<Arc<RouterManager>>,
    pub response_storage: Arc<dyn ResponseStorage>,
    pub conversation_storage: Arc<dyn ConversationStorage>,
    pub conversation_item_storage: Arc<dyn ConversationItemStorage>,
    pub load_monitor: Option<Arc<LoadMonitor>>,
    pub configured_reasoning_parser: Option<String>,
    pub configured_tool_parser: Option<String>,
    pub worker_job_queue: Arc<OnceLock<Arc<JobQueue>>>,
    pub workflow_engines: Arc<OnceLock<WorkflowEngines>>,
    pub worker_service: Arc<WorkerService>,
    pub inflight_tracker: Arc<InFlightRequestTracker>,
    /// ATOM standalone (`USE_ATOMESH_ENTRYPOINTS=1`): the OpenAI API served by
    /// Rust down to LLMEngine.
    pub atom_bridge_runtime: Option<Arc<AtomBridgeRuntime>>,
    /// Set with `kv_events` in the router config.
    pub kv_event_monitor: Option<Arc<KvEventMonitor>>,
    /// Set with `kv_events` in the router config.
    pub kv_storage: Option<Arc<StorageSources>>,
}

impl std::fmt::Debug for AppContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AppContext")
            .field("router_config", &self.router_config)
            .finish_non_exhaustive()
    }
}

pub struct AppContextBuilder {
    prepare_pool: Option<PrepareHandle>,
    client: Option<Client>,
    router_config: Option<RouterConfig>,
    rate_limiter: Option<Arc<TokenBucket>>,
    tokenizer_registry: Option<Arc<TokenizerRegistry>>,
    reasoning_parser_factory: Option<ReasoningParserFactory>,
    tool_parser_factory: Option<ToolParserFactory>,
    worker_registry: Option<Arc<WorkerRegistry>>,
    policy_registry: Option<Arc<PolicyRegistry>>,
    router_manager: Option<Arc<RouterManager>>,
    response_storage: Option<Arc<dyn ResponseStorage>>,
    conversation_storage: Option<Arc<dyn ConversationStorage>>,
    conversation_item_storage: Option<Arc<dyn ConversationItemStorage>>,
    load_monitor: Option<Arc<LoadMonitor>>,
    worker_job_queue: Option<Arc<OnceLock<Arc<JobQueue>>>>,
    workflow_engines: Option<Arc<OnceLock<WorkflowEngines>>>,
    atom_bridge_runtime: Option<Arc<AtomBridgeRuntime>>,
}

impl AppContext {
    pub fn builder() -> AppContextBuilder {
        AppContextBuilder::new()
    }

    /// The encoder controls of the tokenizer registered as `model` (a name or
    /// an id), if its checkpoint has them.
    pub(crate) fn chat_controls_of(&self, model: &str) -> Option<ChatControls> {
        let entry = self
            .tokenizer_registry
            .get_by_name(model)
            .or_else(|| self.tokenizer_registry.get_by_id(model))?;
        self.chat_controls.read().get(&entry.id).copied()
    }

    /// The router's own tokenizer, named and loaded as its startup job loads it
    /// (`server.rs`): its name and source.
    pub(crate) fn own_tokenizer(&self) -> Option<(&str, &str)> {
        let config = &self.router_config;
        let source = config
            .tokenizer_path
            .as_deref()
            .or(config.model_path.as_deref())?;
        let bridge = self.atom_bridge_runtime.as_ref();
        let name = bridge.map_or(source, |b| b.served_model_name.as_str());
        Some((name, source))
    }

    /// From now on, registration refuses a worker `admit` rejects, with its
    /// reason. It waits for a registration between its check and its insert
    /// ([`Self::worker_admission`]): once it returns, a worker registered
    /// beside it is either in the registry or checked by `admit`.
    pub(crate) fn set_worker_admission(&self, admit: WorkerAdmission) {
        *self.worker_admission.write() = Some(admit);
    }

    /// The check in force ([`Self::set_worker_admission`]), which no router
    /// can replace until the guard drops: registration checks and inserts its
    /// workers under it.
    pub(crate) fn worker_admission(&self) -> WorkerAdmissionGuard<'_> {
        WorkerAdmissionGuard(self.worker_admission.read())
    }

    /// Whether the router can serve `worker` ([`Self::set_worker_admission`]).
    #[cfg(test)]
    pub(crate) fn admit_worker(&self, worker: &dyn Worker) -> Result<(), String> {
        self.worker_admission().admit(worker)
    }

    /// `model`'s profile, if its first worker advertised one.
    pub(crate) fn model_profile(&self, model: &str) -> Option<Arc<ModelProfile>> {
        self.model_profiles.get(model)
    }

    /// Drops the tokenizer registered as `model`, with its thread copies and controls.
    pub(crate) fn release_tokenizer(&self, model: &str) {
        if let Some(entry) = self.tokenizer_registry.get_by_name(model) {
            self.tokenizer_registry.remove_by_id(&entry.id);
            release_copies(&entry.id);
            self.chat_controls.write().remove(&entry.id);
        }
    }

    /// Build a context with the caller-owned preparation pool.
    pub async fn from_config(
        router_config: RouterConfig,
        request_timeout_secs: u64,
        prepare_pool: PrepareHandle,
    ) -> Result<Self, String> {
        AppContextBuilder::from_config(router_config, request_timeout_secs)
            .await?
            .prepare_pool(prepare_pool)
            .build()
            .map_err(|e| e.to_string())
    }
}

impl AppContextBuilder {
    pub fn new() -> Self {
        Self {
            prepare_pool: None,
            client: None,
            router_config: None,
            rate_limiter: None,
            tokenizer_registry: None,
            reasoning_parser_factory: None,
            tool_parser_factory: None,
            worker_registry: None,
            policy_registry: None,
            router_manager: None,
            response_storage: None,
            conversation_storage: None,
            conversation_item_storage: None,
            load_monitor: None,
            worker_job_queue: None,
            workflow_engines: None,
            atom_bridge_runtime: None,
        }
    }

    pub fn client(mut self, client: Client) -> Self {
        self.client = Some(client);
        self
    }

    /// The caller owns the runtime and must keep it alive.
    pub fn prepare_pool(mut self, prepare_pool: PrepareHandle) -> Self {
        self.prepare_pool = Some(prepare_pool);
        self
    }

    pub fn router_config(mut self, router_config: RouterConfig) -> Self {
        self.router_config = Some(router_config);
        self
    }

    pub fn rate_limiter(mut self, rate_limiter: Option<Arc<TokenBucket>>) -> Self {
        self.rate_limiter = rate_limiter;
        self
    }

    pub fn tokenizer_registry(mut self, tokenizer_registry: Arc<TokenizerRegistry>) -> Self {
        self.tokenizer_registry = Some(tokenizer_registry);
        self
    }

    pub fn reasoning_parser_factory(
        mut self,
        reasoning_parser_factory: Option<ReasoningParserFactory>,
    ) -> Self {
        self.reasoning_parser_factory = reasoning_parser_factory;
        self
    }

    pub fn tool_parser_factory(mut self, tool_parser_factory: Option<ToolParserFactory>) -> Self {
        self.tool_parser_factory = tool_parser_factory;
        self
    }

    pub fn worker_registry(mut self, worker_registry: Arc<WorkerRegistry>) -> Self {
        self.worker_registry = Some(worker_registry);
        self
    }

    pub fn policy_registry(mut self, policy_registry: Arc<PolicyRegistry>) -> Self {
        self.policy_registry = Some(policy_registry);
        self
    }

    pub fn router_manager(mut self, router_manager: Option<Arc<RouterManager>>) -> Self {
        self.router_manager = router_manager;
        self
    }

    pub fn response_storage(mut self, response_storage: Arc<dyn ResponseStorage>) -> Self {
        self.response_storage = Some(response_storage);
        self
    }

    pub fn conversation_storage(
        mut self,
        conversation_storage: Arc<dyn ConversationStorage>,
    ) -> Self {
        self.conversation_storage = Some(conversation_storage);
        self
    }

    pub fn conversation_item_storage(
        mut self,
        conversation_item_storage: Arc<dyn ConversationItemStorage>,
    ) -> Self {
        self.conversation_item_storage = Some(conversation_item_storage);
        self
    }

    pub fn load_monitor(mut self, load_monitor: Option<Arc<LoadMonitor>>) -> Self {
        self.load_monitor = load_monitor;
        self
    }

    pub fn worker_job_queue(mut self, worker_job_queue: Arc<OnceLock<Arc<JobQueue>>>) -> Self {
        self.worker_job_queue = Some(worker_job_queue);
        self
    }

    pub fn workflow_engines(mut self, workflow_engines: Arc<OnceLock<WorkflowEngines>>) -> Self {
        self.workflow_engines = Some(workflow_engines);
        self
    }

    pub fn atom_bridge_runtime(mut self, runtime: Option<Arc<AtomBridgeRuntime>>) -> Self {
        self.atom_bridge_runtime = runtime;
        self
    }

    pub fn build(self) -> Result<AppContext, AppContextBuildError> {
        let router_config = self
            .router_config
            .ok_or(AppContextBuildError("router_config"))?;
        let configured_reasoning_parser = router_config.reasoning_parser.clone();
        let configured_tool_parser = router_config.tool_call_parser.clone();

        let worker_registry = self
            .worker_registry
            .ok_or(AppContextBuildError("worker_registry"))?;
        let worker_job_queue = self
            .worker_job_queue
            .ok_or(AppContextBuildError("worker_job_queue"))?;

        // Create WorkerService from the already-built components
        let worker_service = Arc::new(WorkerService::new(
            worker_registry.clone(),
            worker_job_queue.clone(),
            router_config.clone(),
        ));

        let admission = Arc::new(crate::core::admission::AdmissionController::new(
            &router_config,
            self.rate_limiter.clone(),
        ));
        let kv_event_monitor = router_config
            .kv_events
            .then(|| KvEventMonitor::start().map(Arc::new))
            .transpose()
            .map_err(|e| {
                tracing::error!(error = %e, "Cannot start the KV event monitor's thread");
                AppContextBuildError("kv_event_monitor")
            })?;
        let policy_registry = self
            .policy_registry
            .ok_or(AppContextBuildError("policy_registry"))?;
        let client = self.client.ok_or(AppContextBuildError("client"))?;
        let kv_storage = (router_config.kv_events).then(|| {
            let deadline = Duration::from_millis(router_config.kv_storage_deadline_ms);
            let port = router_config.mooncake_admin_port;
            Arc::new(StorageSources::new(port, deadline, client.clone()))
        });
        // The policies read the index and ask the stores themselves, at the tier weights
        // of the config this context is built with: bound here, so a config set after the
        // registry was made, or a registry made without one, routes by the same weights.
        if let Some(monitor) = &kv_event_monitor {
            let weights = router_config.kv_tier_weights();
            let tiers = KvTiers::new(monitor.clone(), kv_storage.clone(), weights);
            policy_registry.set_kv_tiers(tiers);
        }
        let tokenize_limits = TokenizeLimits::new(&router_config);
        Ok(AppContext {
            prepare_pool: self
                .prepare_pool
                .ok_or(AppContextBuildError("prepare_pool"))?,
            admission,
            client,
            backend_profile: BackendProfile::of(router_config.backend),
            router_config,
            rate_limiter: self.rate_limiter,
            tokenizer_registry: self
                .tokenizer_registry
                .ok_or(AppContextBuildError("tokenizer_registry"))?,
            chat_controls: Default::default(),
            model_profiles: Default::default(),
            worker_admission: Default::default(),
            tokenize_limits,
            reasoning_parser_factory: self.reasoning_parser_factory,
            tool_parser_factory: self.tool_parser_factory,
            worker_registry,
            policy_registry,
            router_manager: self.router_manager,
            response_storage: self
                .response_storage
                .ok_or(AppContextBuildError("response_storage"))?,
            conversation_storage: self
                .conversation_storage
                .ok_or(AppContextBuildError("conversation_storage"))?,
            conversation_item_storage: self
                .conversation_item_storage
                .ok_or(AppContextBuildError("conversation_item_storage"))?,
            load_monitor: self.load_monitor,
            configured_reasoning_parser,
            configured_tool_parser,
            worker_job_queue,
            workflow_engines: self
                .workflow_engines
                .ok_or(AppContextBuildError("workflow_engines"))?,
            worker_service,
            inflight_tracker: InFlightRequestTracker::new(),
            atom_bridge_runtime: self.atom_bridge_runtime,
            kv_event_monitor,
            kv_storage,
        })
    }

    /// Initialize components from config.
    pub async fn from_config(
        router_config: RouterConfig,
        request_timeout_secs: u64,
    ) -> Result<Self, String> {
        Ok(Self::new()
            .with_client(&router_config, request_timeout_secs)?
            .maybe_rate_limiter(&router_config)
            .with_tokenizer_registry(&router_config)?
            .with_reasoning_parser_factory()
            .with_tool_parser_factory()
            .with_worker_registry()
            .with_policy_registry(&router_config)
            .with_storage(&router_config)?
            .with_load_monitor(&router_config)
            .with_worker_job_queue()
            .with_workflow_engines()
            .router_config(router_config))
    }

    /// Create HTTP client
    fn with_client(mut self, _config: &RouterConfig, timeout_secs: u64) -> Result<Self, String> {
        let client = Client::builder()
            .pool_idle_timeout(Some(Duration::from_secs(50)))
            .pool_max_idle_per_host(500)
            .timeout(Duration::from_secs(timeout_secs))
            .connect_timeout(Duration::from_secs(10))
            .tcp_nodelay(true)
            .tcp_keepalive(Some(Duration::from_secs(30)))
            .build()
            .map_err(|e| format!("Failed to create HTTP client: {}", e))?;

        self.client = Some(client);
        Ok(self)
    }

    /// Create rate limiter based on config
    fn maybe_rate_limiter(mut self, config: &RouterConfig) -> Self {
        self.rate_limiter = match config.max_concurrent_requests {
            n if n <= 0 => None,
            n => {
                let rate_limit_tokens = config
                    .rate_limit_tokens_per_second
                    .filter(|&t| t > 0)
                    .unwrap_or(n);
                Some(Arc::new(TokenBucket::new(
                    n as usize,
                    rate_limit_tokens as usize,
                )))
            }
        };
        self
    }

    /// Create reasoning parser factory for gRPC mode
    fn with_reasoning_parser_factory(mut self) -> Self {
        // Initialize reasoning parser factory
        let factory = ReasoningParserFactory::new();
        crate::reasoning::register(&factory);
        self.reasoning_parser_factory = Some(factory);
        self
    }

    /// Create tool parser factory for gRPC mode
    fn with_tool_parser_factory(mut self) -> Self {
        // Initialize tool parser factory
        self.tool_parser_factory = Some(ToolParserFactory::new());
        self
    }

    /// Create empty tokenizer registry
    ///
    /// Tokenizers are loaded via the tokenizer_registration workflow, which is triggered:
    /// - At startup (if --tokenizer-path or --model-path is provided)
    /// - When workers connect (registers under model_id)
    /// - Via POST /v1/tokenizers API (registers under user-specified name)
    ///
    /// This unified approach ensures consistent behavior (caching, validation) across all paths.
    fn with_tokenizer_registry(mut self, _config: &RouterConfig) -> Result<Self, String> {
        self.tokenizer_registry = Some(Arc::new(TokenizerRegistry::new()));
        Ok(self)
    }

    /// Create worker registry
    fn with_worker_registry(mut self) -> Self {
        self.worker_registry = Some(Arc::new(WorkerRegistry::new()));
        self
    }

    /// Create policy registry
    fn with_policy_registry(mut self, config: &RouterConfig) -> Self {
        let settings = config.session_settings();
        // Warn only when the operator changed the keys that gRPC turns off.
        let configured = config.session_affinity.settings().keys;
        if settings.keys != configured && configured != SessionSettings::default().keys {
            tracing::warn!(
                "session affinity settings are not supported with gRPC workers; \
                 dp_sticky keys on x-session-id"
            );
        }
        self.policy_registry = Some(Arc::new(PolicyRegistry::with_session_affinity(
            config.policy.clone(),
            settings,
        )));
        self
    }

    /// Create in-memory storage backends
    fn with_storage(mut self, _config: &RouterConfig) -> Result<Self, String> {
        self.response_storage = Some(Arc::new(MemoryResponseStorage::new()));
        self.conversation_storage = Some(Arc::new(MemoryConversationStorage::new()));
        self.conversation_item_storage = Some(Arc::new(MemoryConversationItemStorage::new()));
        Ok(self)
    }

    /// Create load monitor
    fn with_load_monitor(mut self, config: &RouterConfig) -> Self {
        let client = self
            .client
            .as_ref()
            .expect("client must be set before load monitor");
        self.load_monitor = Some(Arc::new(LoadMonitor::new(
            self.worker_registry
                .as_ref()
                .expect("worker_registry must be set")
                .clone(),
            self.policy_registry
                .as_ref()
                .expect("policy_registry must be set")
                .clone(),
            client.clone(),
            BackendProfile::of(config.backend),
            config.load_sample_interval_secs(),
        )));
        self
    }

    /// Create worker job queue OnceLock container
    fn with_worker_job_queue(mut self) -> Self {
        self.worker_job_queue = Some(Arc::new(OnceLock::new()));
        self
    }

    /// Create workflow engines OnceLock container
    fn with_workflow_engines(mut self) -> Self {
        self.workflow_engines = Some(Arc::new(OnceLock::new()));
        self
    }
}

impl Default for AppContextBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering;

    use super::*;
    use crate::{
        config::types::PolicyConfig,
        core::{prepare_pool::PreparePoolRuntime, BasicWorkerBuilder, Worker},
        kv_index::PrefixMatchProvider,
        policies::{
            store_testing::{report, serve, Pool},
            SelectWorkerInfo,
        },
    };

    const A: &str = "http://a:8000";
    const B: &str = "http://b:8000";

    /// The worker the context's default policy sends a 100-token prompt to, of two at equal
    /// load: A, whose device cache holds its first 64 tokens (the prompts routed to a worker
    /// are predicted in blocks of 16), and B, whose engine will load 90 of them from the
    /// store only it reads.
    async fn placed(context: &AppContext) -> &'static str {
        let workers: Vec<Arc<dyn Worker>> = [A, B]
            .into_iter()
            .map(|url| Arc::new(BasicWorkerBuilder::new(url).build()) as Arc<dyn Worker>)
            .collect();
        let tokens: Vec<u32> = (0..100).collect();
        let monitor = context.kv_event_monitor.as_ref().unwrap();
        // The index knows a worker by a prompt routed to it: A by this one's first 64
        // tokens, B by another, so its device cache holds none of this one.
        let other: Vec<u32> = (1000..1016).collect();
        for (url, worker, routed) in [(A, &workers[0], &tokens[..64]), (B, &workers[1], &other)] {
            monitor.register(url);
            monitor.on_routed(routed, worker.as_ref());
        }
        let on_device = || {
            let hits = monitor.tiered_hits(&tokens, &workers, &Default::default());
            hits.iter()
                .map(|hit| hit.map(|hit| hit.device))
                .collect::<Vec<_>>()
        };
        for _ in 0..200 {
            if on_device() == [Some(64), Some(0)] {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(on_device(), [Some(64), Some(0)]);
        let stores = context.kv_storage.as_ref().unwrap();
        stores.add(B, "model", &report(10, 40));
        let info = SelectWorkerInfo {
            tokens: Some(&tokens),
            ..Default::default()
        };
        let policy = context.policy_registry.get_default_policy();
        let (selected, decision) = policy.select_with_decision(&workers, &info).await;
        assert_eq!(decision.branch, "kv_affinity");
        [A, B][selected.unwrap()]
    }

    /// A context routes by the store weight of the config it is built with: one set on the
    /// builder after its registry was made from another, and one the registry it was given
    /// was made without. At weight 1 B's 90 loaded tokens beat A's 64 on the device, at 0
    /// the store is not asked and A's 64 stand alone.
    #[tokio::test]
    async fn a_context_routes_by_the_store_weight_of_the_config_it_is_built_with() {
        let pool = Arc::new(Pool::default());
        pool.held.store(9, Ordering::Relaxed);
        let port = serve(pool.clone()).await;
        let policy = PolicyConfig::CacheAware {
            cache_threshold: 0.5,
            balance_abs_threshold: 32,
            balance_rel_threshold: 1.1,
            eviction_interval_secs: 0,
            max_tree_size: 100,
        };
        let config = |weight: f64| RouterConfig {
            policy: policy.clone(),
            kv_events: true,
            kv_storage_weight: weight,
            mooncake_admin_port: port,
            // The store answers within the test, however busy the host: a lookup past its
            // deadline counts for nothing, and A would stand alone.
            kv_storage_deadline_ms: 10_000,
            ..Default::default()
        };
        let pool_config = config(0.0).resolved_prepare_pool().unwrap();
        let runtime = PreparePoolRuntime::new(pool_config).unwrap();
        let builder = |made_with: f64| {
            let (config, handle) = (config(made_with), runtime.handle());
            async move {
                let builder = AppContextBuilder::from_config(config, 5).await;
                builder.unwrap().prepare_pool(handle)
            }
        };

        // The config replaced after the builder made its registry.
        let replaced = builder(0.0).await.router_config(config(1.0));
        assert_eq!(placed(&replaced.build().unwrap()).await, B);
        assert_eq!(pool.asked.load(Ordering::Relaxed), 1);
        let replaced = builder(1.0).await.router_config(config(0.0));
        assert_eq!(placed(&replaced.build().unwrap()).await, A);
        assert_eq!(pool.asked.load(Ordering::Relaxed), 1);

        // A registry made without the router's config, handed to the builder.
        let registry = Arc::new(PolicyRegistry::new(policy.clone()));
        let injected = builder(1.0).await.policy_registry(registry);
        assert_eq!(placed(&injected.build().unwrap()).await, B);
        assert_eq!(pool.asked.load(Ordering::Relaxed), 2);
    }
}
