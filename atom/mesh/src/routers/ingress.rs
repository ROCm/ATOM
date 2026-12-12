//! Shared HTTP proxy contract. The routing view never replaces the original payload.
use std::{
    collections::HashMap,
    sync::{Arc, LazyLock},
    time::Instant,
};

use axum::{
    extract::{FromRequestParts, Path, RawQuery, Request, State},
    response::{IntoResponse, Response},
    routing::{get, post, MethodRouter},
    Router,
};
use bytes::Bytes;
use dashmap::DashSet;
use http::{HeaderMap, Uri};
use parking_lot::RwLock;
use tracing::warn;

use crate::{
    app_context::AppContext,
    core::{
        placement::{
            backend::atom::EC_TRANSFER_PARAMS,
            planner::DefaultPlanner,
            registry_adapters::{PolicyRegistryAdapter, WorkerRegistryAdapter},
        },
        prepare_pool::{JobContext, PrepareError, PrepareHandle},
        ConnectionMode, Worker, WorkerRegistry, WorkerType,
    },
    kv_index::block_hashes,
    observability::decision_record::{self, Capture, HashScheme, PromptBlocks},
    policies::{LoadBalancingPolicy, PolicyRegistry, ShadowInputs},
    protocols::chat::ChatCompletionRequest,
    routers::{
        comm::error::{IngressError, MeshLocalError},
        prepare::{
            chat_render::{render_chat, ChatControls},
            chat_template::{render_chat_messages, template_kwargs},
            fast_tokenizer::TokenizeLimits,
            inference::{
                digest_sent_media, InferenceMetadata, InferenceRequest, ParsedInference,
                RoutingChat,
            },
        },
    },
    server::AppState,
    tokenizer::{registry::TokenizerEntry, TokenizerRegistry},
};

/// What a request's policies do with its tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tokens {
    Unused,
    /// Used when the router can tokenize the request and it carries no media.
    Wanted,
    /// `wanted`: another policy wants them as well, so they are encoded as for `Wanted`;
    /// `prefix_hash`, which needs them, only hashes them.
    Needed {
        wanted: bool,
    },
}

/// Models whose requests could not be tokenized for the KV event index, each warned of
/// once. A request names its own model, so no more than this many are kept.
static UNTOKENIZED_MODELS: LazyLock<DashSet<String>> = LazyLock::new(DashSet::new);
const MAX_UNTOKENIZED_MODELS: usize = 64;

/// Why the decision record could not tokenize a request, each reason warned of once.
static UNRECORDED: LazyLock<DashSet<&'static str>> = LazyLock::new(DashSet::new);

/// Counts a request that `cache_aware` places by its text, as the router cannot tokenize it.
fn untokenized(model: Option<&str>, error: &IngressError) {
    metrics::counter!("mesh_kv_events_untokenized_total", "reason" => error.code).increment(1);
    let model = model.unwrap_or_default();
    let models = &UNTOKENIZED_MODELS;
    if models.len() < MAX_UNTOKENIZED_MODELS
        && !models.contains(model)
        && models.insert(model.to_string())
    {
        warn!(
            model,
            reason = error.code,
            error = %error.message,
            "Placing the model's requests by their text: the router cannot tokenize them for the KV event index"
        );
    }
}

const MAX_RESPONSE_ID_BYTES: usize = 256;
/// Worker label listing the inference paths a backend serves.
const APIS_LABEL: &str = "mesh.apis";
/// Worker label declaring how a backend stores Responses state.
const RESPONSES_STATE_LABEL: &str = "mesh.responses_state";
/// `RESPONSES_STATE_LABEL` value for backends that share one state domain.
const SHARED_RESPONSES_STATE: &str = "shared";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Api {
    Chat,
    Messages,
    Responses,
    Completions,
    Generate,
}

#[derive(Clone, Copy)]
pub struct EndpointSpec {
    pub path: &'static str,
    pub api: Api,
    subroutes: &'static [SubrouteSpec],
}

struct SubrouteSpec {
    path: &'static str,
    methods: fn() -> MethodRouter<Arc<AppState>>,
}

impl EndpointSpec {
    pub const ALL: &[EndpointSpec] = &[
        EndpointSpec {
            path: "/v1/chat/completions",
            api: Api::Chat,
            subroutes: &[],
        },
        EndpointSpec {
            path: "/v1/messages",
            api: Api::Messages,
            subroutes: &[],
        },
        EndpointSpec {
            path: "/v1/responses",
            api: Api::Responses,
            subroutes: &[
                SubrouteSpec {
                    path: "/{response_id}",
                    methods: || get(Self::get_response).delete(Self::delete_response),
                },
                SubrouteSpec {
                    path: "/{response_id}/cancel",
                    methods: || post(Self::cancel_response),
                },
                SubrouteSpec {
                    path: "/{response_id}/input_items",
                    methods: || get(Self::list_response_input_items),
                },
            ],
        },
        EndpointSpec {
            path: "/v1/completions",
            api: Api::Completions,
            subroutes: &[],
        },
        EndpointSpec {
            path: "/generate",
            api: Api::Generate,
            subroutes: &[],
        },
    ];

    pub(crate) fn register(&self, router: Router<Arc<AppState>>) -> Router<Arc<AppState>> {
        let router = router.route(
            self.path,
            post(Self::inference).fallback(Self::inference_method_not_allowed),
        );
        self.subroutes.iter().fold(router, |router, subroute| {
            router.route(
                &format!("{}{}", self.path, subroute.path),
                (subroute.methods)(),
            )
        })
    }

    pub fn find(path: &str) -> Option<&'static Self> {
        let path = path.split('?').next().unwrap_or(path);
        Self::ALL.iter().find(|spec| spec.path == path)
    }

    async fn inference_method_not_allowed(request: Request) -> Response {
        IngressError::new(
            http::StatusCode::METHOD_NOT_ALLOWED,
            "method_not_allowed",
            "inference routes require POST",
        )
        .response(request.uri().path())
    }

    async fn inference(State(state): State<Arc<AppState>>, request: Request) -> Response {
        let (parts, body) = request.into_parts();
        let path = parts.uri.path().to_owned();
        let body = match read_body(body, state.context.router_config.max_payload_size).await {
            Ok(body) => body,
            Err(error) => return error.response(&path),
        };
        let envelope = match InferenceEnvelope::parse_for_routing(
            parts.uri,
            parts.headers,
            body,
            &state.context,
            IngressRouting::for_app(&state.context),
        )
        .await
        {
            Ok(envelope) => envelope,
            Err(error) => return error.response(&path),
        };
        MeshLocalError::format_response(
            &path,
            state.router.route_inference(envelope, &state.context).await,
        )
    }

    async fn get_response(
        State(state): State<Arc<AppState>>,
        ResponseId(response_id): ResponseId,
        headers: HeaderMap,
        RawQuery(query): RawQuery,
    ) -> Response {
        state
            .router
            .get_response(Some(&headers), &response_id, query.as_deref())
            .await
    }

    async fn cancel_response(
        State(state): State<Arc<AppState>>,
        ResponseId(response_id): ResponseId,
        headers: HeaderMap,
        RawQuery(query): RawQuery,
    ) -> Response {
        state
            .router
            .cancel_response(Some(&headers), &response_id, query.as_deref())
            .await
    }

    async fn delete_response(
        State(state): State<Arc<AppState>>,
        ResponseId(response_id): ResponseId,
        headers: HeaderMap,
        RawQuery(query): RawQuery,
    ) -> Response {
        state
            .router
            .delete_response(Some(&headers), &response_id, query.as_deref())
            .await
    }

    async fn list_response_input_items(
        State(state): State<Arc<AppState>>,
        ResponseId(response_id): ResponseId,
        headers: HeaderMap,
        RawQuery(query): RawQuery,
    ) -> Response {
        state
            .router
            .list_response_input_items(Some(&headers), &response_id, query.as_deref())
            .await
    }

    fn validate_topology(&self, pd: bool) -> Result<(), IngressError> {
        if pd && matches!(self.api, Api::Messages | Api::Responses) {
            return Err(IngressError::new(
                http::StatusCode::NOT_IMPLEMENTED,
                "unsupported_api_topology",
                "Messages and Responses PD adapters are not supported; use a regular HTTP backend",
            ));
        }
        Ok(())
    }

    pub(crate) fn supports(&self, worker: &dyn Worker) -> bool {
        self.listed_in_apis_label(worker).unwrap_or(true)
    }

    /// Whether a DP-aware worker receives `data_parallel_rank` for this API.
    /// Chat, Completions and Generate carry the rank on supported backends.
    /// Messages and Responses only do so when the worker's `mesh.apis` label
    /// lists them, which declares that the backend honors the field.
    pub(crate) fn forwards_dp_rank(&self, worker: &dyn Worker) -> bool {
        match self.api {
            Api::Chat | Api::Completions | Api::Generate => true,
            Api::Messages | Api::Responses => self.listed_in_apis_label(worker).unwrap_or(false),
        }
    }

    fn listed_in_apis_label(&self, worker: &dyn Worker) -> Option<bool> {
        worker
            .metadata()
            .labels
            .get(APIS_LABEL)
            .map(|apis| apis.split(',').any(|api| api.trim() == self.path))
    }
}

/// A Responses resource ID from the request path.
///
/// IDs arrive percent-decoded and become one backend path segment, so reject
/// anything that could change the forwarded path or query.
struct ResponseId(String);

impl<S: Send + Sync> FromRequestParts<S> for ResponseId {
    type Rejection = Response;

    async fn from_request_parts(
        parts: &mut http::request::Parts,
        state: &S,
    ) -> Result<Self, Response> {
        let Path(response_id) = Path::<String>::from_request_parts(parts, state)
            .await
            .map_err(IntoResponse::into_response)?;
        let valid = !response_id.is_empty()
            && response_id.len() <= MAX_RESPONSE_ID_BYTES
            && response_id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
        if !valid {
            return Err(IngressError::new(
                http::StatusCode::BAD_REQUEST,
                "invalid_response_id",
                "response_id may contain only ASCII letters, digits, '_' and '-'",
            )
            .response("/v1/responses"));
        }
        Ok(Self(response_id))
    }
}

/// Dispatch-time routing preparation with a planner restricted to the
/// request's eligible workers.
pub(crate) struct PreparedPlacement {
    pub request: InferenceEnvelope,
    pub metadata: InferenceMetadata,
    pub tokens: Option<Vec<u32>>,
    /// What the prefill pool's shadow policy is told of `tokens`.
    pub shadow: ShadowInputs,
    pub planner: DefaultPlanner,
}

/// A request body serialized without `data_parallel_rank` and its closing
/// brace, so each DP-aware attempt appends its rank without reparsing.
#[derive(Clone, Debug)]
pub(crate) struct DpRankBody {
    head: Bytes,
    empty: bool,
}

impl DpRankBody {
    /// Parse once and drop any client rank; Mesh sets the selected worker's.
    pub(crate) fn prepare(raw: &[u8]) -> Result<Self, IngressError> {
        let mut body: serde_json::Value =
            serde_json::from_slice(raw).map_err(|e| IngressError::invalid(e.to_string()))?;
        let Some(object) = body.as_object_mut() else {
            return Err(IngressError::new(
                http::StatusCode::INTERNAL_SERVER_ERROR,
                "worker_request_preparation_failed",
                crate::core::WorkerError::InvalidConfiguration {
                    message: "Request must be a JSON object for DP-aware routing".into(),
                }
                .to_string(),
            ));
        };
        object.shift_remove("data_parallel_rank");
        let empty = object.is_empty();
        let mut head =
            serde_json::to_vec(&body).map_err(|e| IngressError::invalid(e.to_string()))?;
        head.pop();
        Ok(Self {
            head: head.into(),
            empty,
        })
    }

    pub(crate) fn with_rank(&self, rank: usize) -> Bytes {
        let rank = rank.to_string();
        let mut body = Vec::with_capacity(self.head.len() + rank.len() + 24);
        body.extend_from_slice(&self.head);
        if !self.empty {
            body.push(b',');
        }
        body.extend_from_slice(b"\"data_parallel_rank\":");
        body.extend_from_slice(rank.as_bytes());
        body.push(b'}');
        body.into()
    }
}

/// The body `worker` receives with its `data_parallel_rank`, or `None` when the
/// raw body is forwarded unchanged.
pub(crate) fn dp_ranked_body(
    worker: &dyn Worker,
    route: &str,
    prepared: Option<&DpRankBody>,
    raw: &[u8],
) -> Result<Option<Bytes>, IngressError> {
    let Some(rank) = worker.dp_rank().filter(|_| {
        worker.is_dp_aware()
            && EndpointSpec::find(route).is_some_and(|endpoint| endpoint.forwards_dp_rank(worker))
    }) else {
        return Ok(None);
    };
    match prepared {
        Some(body) => Ok(Some(body.with_rank(rank))),
        None => prepare_dp_rank_body_unpooled(raw).map(|body| Some(body.with_rank(rank))),
    }
}

/// Rare path: a DP-aware worker was registered after the request was prepared.
fn prepare_dp_rank_body_unpooled(raw: &[u8]) -> Result<DpRankBody, IngressError> {
    DpRankBody::prepare(raw)
}

/// The regular HTTP forwarding phase no longer owns preparation state.
pub(crate) struct HttpInferenceRequest {
    pub uri: Uri,
    pub headers: HeaderMap,
    pub body: Bytes,
    pub metadata: InferenceMetadata,
    pub dp_rank_body: Option<DpRankBody>,
}

/// Collect a request body on Tokio; parsing it is CPU work for the preparation pool.
pub(crate) async fn read_body(body: axum::body::Body, limit: usize) -> Result<Bytes, IngressError> {
    axum::body::to_bytes(body, limit).await.map_err(|error| {
        let mut source: &(dyn std::error::Error + 'static) = &error;
        loop {
            if source.is::<http_body_util::LengthLimitError>() {
                return IngressError::body_too_large();
            }
            match source.source() {
                Some(next) => source = next,
                None => return IngressError::invalid("failed to read request body"),
            }
        }
    })
}

/// Removes a client's `ec_transfer_params` from a PD body where it enters the
/// router: only an encode worker's output may reach prefill.
pub(crate) fn drop_client_encode_output(body: &mut serde_json::Value) {
    if let Some(obj) = body.as_object_mut() {
        obj.remove(EC_TRANSFER_PARAMS);
    }
}

pub struct InferenceEnvelope {
    pub uri: Uri,
    pub headers: HeaderMap,
    pub body: Bytes,
    pub parsed: ParsedInference,
    pub metadata: InferenceMetadata,
    // PD needs a mutable JSON body while preserving backend-specific fields.
    pd_body: Option<serde_json::Value>,
    /// Prepared when a DP-aware worker may receive this request.
    dp_rank_body: Option<DpRankBody>,
    /// Shared by JSON parsing and every subsequent prepare submission.
    pub(crate) prepare_deadline: Instant,
    /// Routing text and tokens computed in the parse job, so the request does
    /// not queue for the preparation pool a second time.
    routed: Option<RoutingPreparation>,
}

/// Execution metadata and, when the policy needs them, routing tokens.
pub(crate) type RoutingPreparation = (InferenceMetadata, Option<Vec<u32>>);
impl InferenceEnvelope {
    #[cfg(test)]
    pub async fn parse(
        uri: Uri,
        headers: HeaderMap,
        body: Bytes,
        app: &AppContext,
    ) -> Result<Self, IngressError> {
        Self::parse_for_routing(uri, headers, body, app, None).await
    }

    /// Parse, and when `routing` is given and its policy needs request text or
    /// tokens, prepare them in the same pool job.
    pub(crate) async fn parse_for_routing(
        uri: Uri,
        headers: HeaderMap,
        body: Bytes,
        app: &AppContext,
        routing: Option<IngressRouting>,
    ) -> Result<Self, IngressError> {
        Self::validate_headers(&headers)?;
        let deadline = app.prepare_pool.prepare_deadline();
        let pd = app.router_config.mode.is_pd_mode();
        let parse = move || -> Result<Self, IngressError> {
            let started = Instant::now();
            let parsed =
                ParsedInference::parse(uri.path(), &body).map_err(IngressError::invalid)?;
            // Build the PD forwarding body during the first CPU job. Serializing
            // the typed routing view would discard backend-specific fields.
            let pd_body = if pd {
                let mut pd_body = serde_json::from_slice(&body)
                    .map_err(|error: serde_json::Error| IngressError::invalid(error.to_string()))?;
                drop_client_encode_output(&mut pd_body);
                Some(pd_body)
            } else {
                None
            };
            metrics::histogram!("mesh_prepare_stage_seconds", "stage" => "json_parse")
                .record(started.elapsed().as_secs_f64());
            let metadata = parsed.metadata_with_text(false);
            Ok(Self {
                uri,
                headers,
                body,
                parsed,
                metadata,
                pd_body,
                dp_rank_body: None,
                prepare_deadline: deadline,
                routed: None,
            })
        };
        let capture = decision_record::current();
        app.prepare_pool
            .submit(deadline, move |ctx| -> Result<Self, IngressError> {
                let mut request = parse()?;
                if let Some(routing) = routing {
                    let metadata = request.metadata.clone();
                    let (parsed, body) = (&request.parsed, &request.body);
                    let routed = routing.prepare_from(parsed, body, metadata, ctx)?;
                    routing.record_blocks(capture.as_ref(), body, &routed);
                    request.routed = Some(routed);
                    request.dp_rank_body = routing.dp_rank_body(&request.metadata, &request.body);
                }
                Ok(request)
            })
            .await?
            .wait()
            .await?
    }

    /// Move the envelope through the job and result together.
    pub(crate) async fn prepare<T: Send + 'static>(
        self,
        pool: &PrepareHandle,
        work: impl FnOnce(&Self, &JobContext) -> Result<T, IngressError> + Send + 'static,
    ) -> Result<(Self, T), IngressError> {
        pool.submit(
            self.prepare_deadline,
            move |ctx| -> Result<_, IngressError> {
                let value = work(&self, ctx)?;
                Ok((self, value))
            },
        )
        .await?
        .wait()
        .await?
    }

    pub(crate) async fn prepare_routing(
        mut self,
        pool: &PrepareHandle,
        routing: &IngressRouting,
    ) -> Result<(Self, RoutingPreparation), IngressError> {
        // The deadline bounds preparation work only. Requests whose preparation
        // already finished are forwarded instead of discarding that work.
        if let Some(routed) = self.routed.take() {
            return Ok((self, routed));
        }
        let (needs_text, tokens) = routing.admit(&self.metadata)?;
        // No job for the decision record alone: the request does not wait for a
        // preparation thread on its account.
        if !needs_text && tokens == Tokens::Unused {
            let metadata = self.metadata.execution_metadata();
            return Ok((self, (metadata, None)));
        }
        let routing = routing.clone();
        let capture = decision_record::current();
        self.prepare(pool, move |request, ctx| {
            let media_count = request.metadata.media_count;
            let (parsed, body) = (&request.parsed, &request.body);
            let routed = routing.prepare_text_and_tokens(parsed, body, media_count, tokens, ctx)?;
            routing.record_blocks(capture.as_ref(), body, &routed);
            Ok(routed)
        })
        .await
    }

    /// Prepare routing, then restrict a planner to the request's eligible workers.
    pub(crate) async fn prepare_placement(
        self,
        app: &AppContext,
        routing: &IngressRouting,
        policies: Arc<PolicyRegistryAdapter>,
    ) -> Result<PreparedPlacement, IngressError> {
        let (request, (metadata, tokens)) =
            self.prepare_routing(&app.prepare_pool, routing).await?;
        let candidates = routing.candidates(&metadata, request.parsed.requires_state_domain())?;
        Ok(PreparedPlacement {
            planner: routing.planner(candidates, policies),
            shadow: routing.shadow_inputs(metadata.model.as_deref()),
            request,
            metadata,
            tokens,
        })
    }

    /// Consume only after the final preparation result has been received.
    /// The parsed views are dropped before forwarding.
    pub(crate) fn into_http_request(self) -> HttpInferenceRequest {
        HttpInferenceRequest {
            uri: self.uri,
            headers: self.headers,
            body: self.body,
            metadata: self.metadata,
            dp_rank_body: self.dp_rank_body,
        }
    }

    /// PD forwards its mutable JSON body, so its duplicate raw and typed bodies
    /// can be released before either backend executes.
    pub(crate) fn into_pd_parts(self) -> Result<(Uri, HeaderMap, serde_json::Value), IngressError> {
        let body = self.pd_body.ok_or_else(|| {
            IngressError::new(
                http::StatusCode::INTERNAL_SERVER_ERROR,
                "missing_pd_body",
                "PD request body was not prepared",
            )
        })?;
        Ok((self.uri, self.headers, body))
    }

    /// Native backends consume typed requests; release raw JSON before awaiting
    /// their own request handling.
    pub(crate) fn into_native_parts(self) -> (Uri, HeaderMap, ParsedInference, InferenceMetadata) {
        (self.uri, self.headers, self.parsed, self.metadata)
    }

    pub(crate) fn validate_headers(headers: &HeaderMap) -> Result<(), IngressError> {
        if headers.get_all("content-encoding").iter().any(|v| {
            !v.to_str()
                .is_ok_and(|v| v.trim().eq_ignore_ascii_case("identity"))
        }) {
            return Err(IngressError::new(
                http::StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "unsupported_encoding",
                "decompress requests before inference routing",
            ));
        }
        if headers.get_all("content-type").iter().count() != 1
            || !headers
                .get("content-type")
                .and_then(|v| v.to_str().ok())
                .is_some_and(|v| {
                    v.split(';')
                        .next()
                        .unwrap_or("")
                        .trim()
                        .eq_ignore_ascii_case("application/json")
                })
        {
            return Err(IngressError::new(
                http::StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "unsupported_content_type",
                "application/json is required",
            ));
        }
        Ok(())
    }
}

#[derive(Clone)]
pub struct IngressRouting {
    policy_registry: Arc<PolicyRegistry>,
    worker_registry: Arc<WorkerRegistry>,
    tokenizer_registry: Arc<TokenizerRegistry>,
    chat_controls: Arc<RwLock<HashMap<String, ChatControls>>>,
    pd: bool,
    tokenize_limits: TokenizeLimits,
    /// ATOM backends get a media chat's routing text and templated prompt
    /// with one digest of the chat up to its last media in front
    /// ([`RoutingChat::front`]); vLLM and SGLang get only the in-place digests.
    front_media_digest: bool,
    prefill_on_decode_rank: bool,
    /// Whether the decision record tokenizes a request its policies do not.
    record_tokenize: bool,
}

impl IngressRouting {
    pub(crate) fn new(app: &AppContext) -> Self {
        Self {
            policy_registry: app.policy_registry.clone(),
            worker_registry: app.worker_registry.clone(),
            tokenizer_registry: app.tokenizer_registry.clone(),
            chat_controls: app.chat_controls.clone(),
            pd: app.router_config.mode.is_pd_mode(),
            tokenize_limits: app.tokenize_limits,
            front_media_digest: app.router_config.backend == crate::config::BackendType::Atom,
            prefill_on_decode_rank: app.router_config.prefill_on_decode_rank(),
            record_tokenize: app.router_config.decision_record.tokenize,
        }
    }

    /// Only the HTTP and PD routers place requests through `IngressRouting`;
    /// gRPC and ATOM standalone routers handle typed requests themselves.
    pub(crate) fn for_app(app: &AppContext) -> Option<Self> {
        let config = &app.router_config;
        (!config.atom_standalone && matches!(config.connection_mode, ConnectionMode::Http))
            .then(|| Self::new(app))
    }

    fn requirements(&self, model: Option<&str>) -> (bool, Tokens) {
        let registry = &self.policy_registry;
        let policies = if self.pd {
            [registry.get_prefill_policy(), registry.get_decode_policy()]
        } else {
            let policy = match model {
                Some(model) => registry.get_policy_or_default(model),
                None => registry.get_default_policy(),
            };
            [policy.clone(), policy]
        };
        Self::requirements_of(&policies)
    }

    /// What the prefill pool's shadow policy would be prepared were it the pool's
    /// policy; none without a shadow policy.
    fn shadow_requirements(&self) -> Option<(bool, Tokens)> {
        let registry = &self.policy_registry;
        let shadow = registry.get_shadow_prefill_policy().filter(|_| self.pd)?;
        Some(Self::requirements_of(&[
            shadow,
            registry.get_decode_policy(),
        ]))
    }

    /// What the prefill pool's shadow policy is told of a request of `model` whose
    /// tokens were prepared for the live policies. Nothing is prepared for the shadow
    /// alone: it is asked with the live policies' text and tokens, and without the
    /// tokens where they are encoded another way than it routes by them (`prefix_hash`
    /// alone routes by tokens without the tokenizer's special tokens).
    fn shadow_inputs(&self, model: Option<&str>) -> ShadowInputs {
        // Encoded with the special tokens, without them, or not at all.
        let encoding = |tokens: Tokens| match tokens {
            Tokens::Unused => None,
            Tokens::Wanted => Some(true),
            Tokens::Needed { wanted } => Some(wanted),
        };
        let Some(shadow) = self
            .shadow_requirements()
            .and_then(|(_, tokens)| encoding(tokens))
        else {
            return ShadowInputs::default();
        };
        let live = encoding(self.requirements(model).1);
        ShadowInputs {
            other_encoding: live.is_some_and(|live| live != shadow),
        }
    }

    /// Whether the policies of a request's pools need its text, and what they do with
    /// its tokens.
    fn requirements_of(policies: &[Arc<dyn LoadBalancingPolicy>; 2]) -> (bool, Tokens) {
        let any = |uses: fn(&dyn LoadBalancingPolicy) -> bool| {
            policies.iter().any(|policy| uses(policy.as_ref()))
        };
        let wanted = any(|policy| policy.wants_tokens());
        let tokens = if any(|policy| policy.needs_tokens()) {
            Tokens::Needed { wanted }
        } else if wanted {
            Tokens::Wanted
        } else {
            Tokens::Unused
        };
        (any(|policy| policy.needs_request_text()), tokens)
    }

    #[cfg(feature = "ext-proc")]
    pub(crate) fn needs_tokens(&self, model: Option<&str>) -> bool {
        matches!(self.requirements(model).1, Tokens::Needed { .. })
    }

    /// Validate the request against this topology and prepare what its policy needs.
    /// `body` is the request as sent, which an encoder model's chat renders
    /// from (`chat_render`).
    pub(crate) fn prepare(
        &self,
        parsed: &ParsedInference,
        body: &[u8],
        ctx: &JobContext,
    ) -> Result<RoutingPreparation, IngressError> {
        self.prepare_from(parsed, body, parsed.metadata_with_text(false), ctx)
    }

    /// [`Self::prepare`] from `parsed`'s text-free `metadata`, whose media
    /// count it reuses.
    fn prepare_from(
        &self,
        parsed: &ParsedInference,
        body: &[u8],
        metadata: InferenceMetadata,
        ctx: &JobContext,
    ) -> Result<RoutingPreparation, IngressError> {
        ctx.check()?;
        let (needs_text, tokens) = self.admit(&metadata)?;
        if !needs_text && tokens == Tokens::Unused {
            return Ok((metadata, None));
        }
        self.prepare_text_and_tokens(parsed, body, metadata.media_count, tokens, ctx)
    }

    /// Validate the API and topology, then return whether the policy needs
    /// request text, and what it does with tokens.
    fn admit(&self, metadata: &InferenceMetadata) -> Result<(bool, Tokens), IngressError> {
        let endpoint = EndpointSpec::find(metadata.route)
            .ok_or_else(|| IngressError::invalid("unsupported inference API"))?;
        endpoint.validate_topology(self.pd)?;
        Ok(self.requirements(metadata.model.as_deref()))
    }

    /// Routing text, and tokens as the policies use them, for an admitted request.
    fn prepare_text_and_tokens(
        &self,
        parsed: &ParsedInference,
        body: &[u8],
        media_count: usize,
        tokens: Tokens,
        ctx: &JobContext,
    ) -> Result<RoutingPreparation, IngressError> {
        let (metadata, routed) = parsed.routing_metadata(media_count, self.front_media_digest);
        let routed = routed.as_ref();
        let tokens = match tokens {
            Tokens::Needed { wanted } => {
                Some(self.tokens(parsed, body, routed, &metadata, ctx, wanted)?)
            }
            // The index cannot match media, and these APIs have no token-routing template.
            Tokens::Wanted
                if metadata.carries_media()
                    || matches!(
                        parsed,
                        ParsedInference::Messages(_) | ParsedInference::Responses(_)
                    ) =>
            {
                None
            }
            // With the special tokens, as ATOM's `tokenizer.encode(prompt)` stores the blocks.
            Tokens::Wanted => match self.tokens(parsed, body, routed, &metadata, ctx, true) {
                Ok(tokens) => Some(tokens),
                // Routed by its text, unless the job is cancelled or late.
                Err(error) => {
                    ctx.check()?;
                    untokenized(metadata.model.as_deref(), &error);
                    None
                }
            },
            Tokens::Unused => None,
        };
        Ok((metadata, tokens))
    }

    /// Leaves the decision record of a captured request the block hashes of its
    /// prompt: of the tokens its policies route by, hashed where they are prepared and
    /// not where a worker is selected. Where the router follows KV events they are the
    /// hashes its index matches the prompt with. A request with media has none: an
    /// engine keys its blocks by the media too.
    ///
    /// With `--decision-record-tokenize` a request whose policies have no tokens is
    /// tokenized as the index's policies would have it, for these hashes alone, on
    /// the record's own threads: this job hands them the request's `body` and goes
    /// on, and `routed`, which the policies read, stays as it is. The request
    /// neither waits for these tokens nor fails with them.
    fn record_blocks(
        &self,
        capture: Option<&Arc<Capture>>,
        body: &Bytes,
        routed: &RoutingPreparation,
    ) {
        let (metadata, tokens) = routed;
        let Some(capture) = capture.filter(|_| !metadata.carries_media()) else {
            return;
        };
        let model = metadata.model.as_deref();
        match tokens {
            Some(tokens) => capture.set_blocks(tokens.len(), self.blocks(capture, model, tokens)),
            None if self.record_tokenize => {
                let (routing, route, body) = (self.clone(), metadata.route, body.clone());
                let model = metadata.model.clone();
                capture.tokenize_aside(move |capture| {
                    let tokens = routing.record_tokens(route, &body);
                    let tokens = tokens.inspect_err(|error| {
                        if UNRECORDED.insert(error.code) {
                            warn!(
                                model,
                                reason = error.code,
                                error = %error.message,
                                "The decision record has no block hashes of requests the router cannot tokenize"
                            );
                        }
                    });
                    let tokens = tokens.ok()?;
                    let blocks = routing.blocks(capture, model.as_deref(), &tokens);
                    Some((tokens.len(), blocks))
                });
            }
            None => {}
        }
    }

    /// The tokens of the request `body` of `route` as the policies that match the KV
    /// event index would have them, for the decision record alone. Not on a
    /// preparation thread, and under no request's deadline.
    fn record_tokens(&self, route: &str, body: &[u8]) -> Result<Vec<u32>, IngressError> {
        let parsed = ParsedInference::parse(route, body).map_err(IngressError::invalid)?;
        let (metadata, chat) = parsed.routing_metadata(0, false);
        self.tokens_while(&parsed, body, chat.as_ref(), &metadata, true, &|| Ok(()))
    }

    /// The hashes of the blocks of `tokens`, a prompt of `model`, for the decision
    /// record of `capture`.
    fn blocks(&self, capture: &Capture, model: Option<&str>, tokens: &[u32]) -> PromptBlocks {
        // The index matches tokens encoded with the special tokens, as the engines' are.
        let matched = self.requirements(model).1 != Tokens::Needed { wanted: false };
        let hash = match capture.kv_events().filter(|_| matched) {
            Some(index) => {
                let pool = match self.pd {
                    true => WorkerType::Prefill {
                        bootstrap_port: None,
                    },
                    false => WorkerType::Regular,
                };
                HashScheme {
                    scheme: decision_record::ENGINE_SCHEME,
                    block: index.block_size(model, pool.as_str()),
                }
            }
            None => decision_record::ROUTER_HASH,
        };
        PromptBlocks::new(hash, block_hashes(tokens, hash.block))
    }

    /// The rank-agnostic body when a DP-aware worker serving this request
    /// receives `data_parallel_rank`. A body that cannot carry a rank fails at
    /// forwarding, and only if a DP-aware worker is selected.
    pub(crate) fn dp_rank_body(
        &self,
        metadata: &InferenceMetadata,
        raw: &[u8],
    ) -> Option<DpRankBody> {
        if self.pd {
            return None;
        }
        let endpoint = EndpointSpec::find(metadata.route)?;
        let workers: Arc<[Arc<dyn Worker>]> = match metadata.model.as_deref() {
            Some(model) => self.worker_registry.get_by_model(model),
            None => self.worker_registry.get_all().into(),
        };
        workers
            .iter()
            .any(|w| w.is_dp_aware() && endpoint.forwards_dp_rank(w.as_ref()))
            .then(|| DpRankBody::prepare(raw).ok())
            .flatten()
    }

    /// A planner over `candidates`, plus in PD mode the encode workers, which
    /// serve a request's encode step and never the request itself.
    pub(crate) fn planner(
        &self,
        mut candidates: Vec<Arc<dyn Worker>>,
        policies: Arc<PolicyRegistryAdapter>,
    ) -> DefaultPlanner {
        if self.pd {
            candidates.extend(self.worker_registry.get_encode_workers());
        }
        DefaultPlanner::new(
            Arc::new(WorkerRegistryAdapter::with_candidates(
                self.worker_registry.clone(),
                candidates,
            )),
            policies,
        )
        .with_prefill_on_decode_rank(self.prefill_on_decode_rank)
    }

    pub(crate) fn candidates(
        &self,
        metadata: &InferenceMetadata,
        state_reference: bool,
    ) -> Result<Vec<Arc<dyn Worker>>, IngressError> {
        let endpoint = EndpointSpec::find(metadata.route)
            .ok_or_else(|| IngressError::invalid("unsupported inference API"))?;
        let pd = self.pd;
        endpoint.validate_topology(pd)?;
        let mut workers = match metadata.model.as_deref() {
            Some(model) => self.worker_registry.get_by_model(model).to_vec(),
            None => self.worker_registry.get_all(),
        };
        workers.retain(|w| matches!(w.connection_mode(), ConnectionMode::Http));
        let configured = !workers.is_empty();
        workers.retain(|w| {
            let in_topology = match w.worker_type() {
                WorkerType::Regular => !pd,
                WorkerType::Prefill { .. } | WorkerType::Decode => pd,
                // Encode workers serve only the encode step, never a request
                WorkerType::Encode => false,
            };
            in_topology && endpoint.supports(w.as_ref())
        });
        if configured && workers.is_empty() {
            return Err(IngressError::new(
                http::StatusCode::NOT_IMPLEMENTED,
                "unsupported_api",
                "no configured backend supports this API and topology",
            ));
        }
        if state_reference {
            Self::validate_state_domain(&workers)?;
        }
        Ok(workers)
    }

    // Include unhealthy candidates so failover cannot silently change state ownership.
    fn validate_state_domain(workers: &[Arc<dyn Worker>]) -> Result<(), IngressError> {
        let distinct_origins = workers
            .first()
            .is_some_and(|first| workers.iter().any(|w| w.base_url() != first.base_url()));
        if distinct_origins
            && !workers.iter().all(|w| {
                w.metadata()
                    .labels
                    .get(RESPONSES_STATE_LABEL)
                    .is_some_and(|v| v == SHARED_RESPONSES_STATE)
            })
        {
            return Err(IngressError::new(http::StatusCode::NOT_IMPLEMENTED, "stateful_routing_unsupported",
                format!("Responses state requires a single backend state domain or {RESPONSES_STATE_LABEL}={SHARED_RESPONSES_STATE} on all candidates")));
        }
        Ok(())
    }

    /// The request's `input_ids`, or its prompt encoded, with the tokenizer's special tokens
    /// when `add_special_tokens`. A chat's prompt is templated over its `routed`
    /// messages, when it has them, after their `front` digest.
    pub(crate) fn tokens(
        &self,
        parsed: &ParsedInference,
        body: &[u8],
        routed: Option<&RoutingChat>,
        metadata: &InferenceMetadata,
        ctx: &JobContext,
        add_special_tokens: bool,
    ) -> Result<Vec<u32>, IngressError> {
        let check = || ctx.check();
        self.tokens_while(parsed, body, routed, metadata, add_special_tokens, &check)
    }

    /// [`Self::tokens`] for as long as `check` lets the work go on.
    fn tokens_while(
        &self,
        parsed: &ParsedInference,
        body: &[u8],
        routed: Option<&RoutingChat>,
        metadata: &InferenceMetadata,
        add_special_tokens: bool,
        check: &dyn Fn() -> Result<(), PrepareError>,
    ) -> Result<Vec<u32>, IngressError> {
        check()?;
        if let Some(ids) = parsed.input_tokens().map_err(IngressError::invalid)? {
            return Ok(ids);
        }
        if matches!(
            parsed,
            ParsedInference::Messages(_) | ParsedInference::Responses(_)
        ) {
            return Err(IngressError::new(http::StatusCode::NOT_IMPLEMENTED, "token_routing_unsupported", "this API has no registered token-routing template; use a policy that does not require exact tokens"));
        }
        let entry = metadata
            .model
            .as_deref()
            .and_then(|m| {
                self.tokenizer_registry
                    .get_by_name(m)
                    .or_else(|| self.tokenizer_registry.get_by_id(m))
            })
            .ok_or_else(|| {
                IngressError::new(
                    http::StatusCode::SERVICE_UNAVAILABLE,
                    "tokenizer_unavailable",
                    "token routing requires input_ids or a model with a registered tokenizer",
                )
            })?;
        let limit = self.tokenize_limits.of(&*entry.tokenizer);
        if metadata.text.len() > limit {
            return Err(IngressError::tokenizer_input_too_large());
        }
        check()?;
        let template_started = Instant::now();
        let prompt = if let Some(chat) = parsed.chat() {
            let mut prompt = self.render_chat(&entry, chat, body, routed)?;
            if let Some(front) = routed.and_then(|routed| routed.front.as_deref()) {
                prompt.insert_str(0, front);
            }
            prompt
        } else {
            metadata.text.clone()
        };
        metrics::histogram!("mesh_prepare_stage_seconds", "stage" => "template")
            .record(template_started.elapsed().as_secs_f64());
        check()?;
        if prompt.len() > limit {
            return Err(IngressError::tokenizer_input_too_large());
        }
        let encoder = super::prepare::thread_tokenizer::encoder(&entry);
        let encode_started = Instant::now();
        let tokens = encoder
            .encode(&prompt, add_special_tokens)
            .map_err(|e| IngressError::invalid(e.to_string()))?
            .token_ids()
            .to_vec();
        metrics::histogram!("mesh_prepare_stage_seconds", "stage" => "encode")
            .record(encode_started.elapsed().as_secs_f64());
        Ok(tokens)
    }

    /// The prompt `chat` renders to with `entry`'s tokenizer
    /// (`chat_render::render_chat`), from its `body` as sent where an encoder
    /// renders it.
    pub(crate) fn render_chat(
        &self,
        entry: &TokenizerEntry,
        chat: &ChatCompletionRequest,
        body: &[u8],
        routed: Option<&RoutingChat>,
    ) -> Result<String, IngressError> {
        let Some(controls) = self.chat_controls.read().get(&entry.id).copied() else {
            let messages = routed.map_or(&chat.messages, |routed| &routed.messages);
            return render_chat_messages(chat, messages, &*entry.tokenizer, &template_kwargs(chat))
                .map(|rendered| rendered.text)
                .map_err(IngressError::invalid);
        };
        let mut sent: serde_json::Map<String, serde_json::Value> =
            serde_json::from_slice(body).map_err(|e| IngressError::invalid(e.to_string()))?;
        if let Some(messages) = sent.get_mut("messages").filter(|_| routed.is_some()) {
            digest_sent_media(messages);
        }
        render_chat(chat, Some(&sent), &*entry.tokenizer, Some(controls), None)
            .map(|(prompt, _)| prompt)
            .map_err(IngressError::invalid)
    }
}

/// The tokens the HTTP and PD routers place the request `body` of `path` by when a policy
/// wants them for the KV event index (`cache_aware` and `agentic` under `--kv-events`),
/// whatever `app`'s own policies are. `None` where they place it by its text instead: it
/// carries media, its API has no token-routing template, or `app` cannot tokenize it.
///
/// For a model of an engine beside the router (the mocker's virtual workers), whose
/// blocks are then the ones the router's index matches.
pub async fn routing_tokens(
    app: &AppContext,
    path: &str,
    body: Bytes,
) -> Result<Option<Vec<u32>>, IngressError> {
    let routing = IngressRouting::new(app);
    let path = path.to_string();
    let pool = &app.prepare_pool;
    pool.submit(pool.prepare_deadline(), move |ctx| {
        let parsed = ParsedInference::parse(&path, &body).map_err(IngressError::invalid)?;
        let media_count = parsed.media_count();
        routing
            .prepare_text_and_tokens(&parsed, &body, media_count, Tokens::Wanted, ctx)
            .map(|(_, tokens)| tokens)
    })
    .await?
    .wait()
    .await?
}

#[cfg(test)]
#[path = "../../tests/routing/ingress_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "../../tests/routing/token_parity.rs"]
mod token_parity;
