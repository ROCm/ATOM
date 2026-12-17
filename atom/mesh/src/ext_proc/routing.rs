use std::{collections::HashMap, net::SocketAddr, sync::Arc};

use crate::{
    app_context::AppContext,
    core::{
        placement::{
            registry_adapters::PolicyRegistryAdapter,
            traits::{PdPlanner, PolicySource},
            types::{PlacementPlan, Protocol, RequestDescriptor},
        },
        Worker, WorkerLoadGuard,
    },
    observability::metrics::metrics_labels::WORKER_REGULAR,
    policies::LoadBalancingPolicy,
    routers::ingress::{dp_ranked, DpRanked, IngressRouting, RoutingTokens},
};

use super::{
    error::ProcessingError,
    executor::{ExecutionLease, PdExecutor},
    request::{RequestEnvelope, RoutingInput},
};

pub(super) struct RoutingDecision {
    pub target: ExecutionTarget,
    pub address: SocketAddr,
    pub api_key: Option<String>,
    /// The rank of a DP-aware worker whose backend takes it in a header.
    pub dp_rank: Option<http::HeaderValue>,
}

pub(super) enum ExecutionTarget {
    Single {
        worker: Arc<dyn Worker>,
        policy: Arc<dyn LoadBalancingPolicy>,
        /// The request's headers, moved in at dispatch, for the policy's
        /// failure hook.
        headers: http::HeaderMap,
        _load: WorkerLoadGuard,
    },
    Pair(ExecutionLease),
}

impl ExecutionTarget {
    pub fn execution_id(&self) -> Option<&str> {
        match self {
            Self::Pair(lease) => Some(&lease.id),
            Self::Single { .. } => None,
        }
    }

    /// Envoy sends a single-worker request itself; mesh reports it to the
    /// policy when it hands the route to Envoy, and keeps the request's headers.
    pub fn dispatched(&mut self, request_headers: &mut http::HeaderMap) {
        if let Self::Single {
            worker,
            policy,
            headers,
            ..
        } = self
        {
            *headers = std::mem::take(request_headers);
            policy.on_dispatch(WORKER_REGULAR, Some(headers), worker);
        }
    }

    pub fn complete(&self, health: Option<bool>, success: bool) {
        if let Self::Single {
            worker,
            policy,
            headers,
            ..
        } = self
        {
            if let Some(health) = health {
                worker.record_outcome(health);
            }
            policy.on_request_complete(worker.url(), success);
            // An unhealthy outcome is a 5xx from the worker, no response, or an
            // upstream reset or timeout, even after the response started.
            if health == Some(false) {
                policy.on_dispatch_failed(Some(headers), worker);
            }
        }
        // PD worker outcomes belong to the individual HTTP attempts. A pair's
        // aggregate status must not charge a decode error to the prefill worker.
    }

    /// Release a single worker's prefill charge at the response's first body.
    pub fn release_prefill(&mut self) {
        if let Self::Single { _load, .. } = self {
            _load.release_prefill();
        }
    }

    pub fn expiration(&self) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>> {
        match self {
            Self::Pair(lease) => lease.expiration(),
            Self::Single { .. } => Box::pin(std::future::pending()),
        }
    }
}

pub(super) struct EndpointRouter {
    app: Arc<AppContext>,
    executor: Option<Arc<PdExecutor>>,
    routing: IngressRouting,
    policies: Arc<PolicyRegistryAdapter>,
}

impl EndpointRouter {
    pub fn new(app: Arc<AppContext>, executor: Option<Arc<PdExecutor>>) -> Self {
        let policies = Arc::new(PolicyRegistryAdapter::new(app.policy_registry.clone()));
        Self {
            routing: IngressRouting::new(&app),
            app,
            executor,
            policies,
        }
    }

    pub async fn select(
        &self,
        request: &mut RequestEnvelope,
        input: &RoutingInput,
    ) -> Result<RoutingDecision, ProcessingError> {
        let model = input.model.as_deref();
        let mut workers = self
            .routing
            .candidates(&input.metadata, input.state_reference)
            .map_err(ProcessingError::from)?;
        let mut resolved = HashMap::new();
        if let Some(subset) = &request.subset {
            let mut candidates = Vec::new();
            for worker in workers {
                // The executor uses the worker's URL. DNS could resolve to a
                // different peer between selection and execution, so PD subsets
                // require literal IP origins. Regular routes pin the resolved IP.
                if self.executor.is_some()
                    && !url::Url::parse(worker.base_url()).ok().is_some_and(|url| {
                        matches!(url.host(), Some(url::Host::Ipv4(_) | url::Host::Ipv6(_)))
                    })
                {
                    continue;
                }
                if let Ok(address) = Self::address(worker.as_ref()).await {
                    if subset.contains(&address.to_string()) {
                        resolved.insert(worker.url().to_owned(), address);
                        candidates.push(worker);
                    }
                }
            }
            workers = candidates;
        }
        let planner = self.routing.planner(workers, self.policies.clone());
        let descriptor = RequestDescriptor {
            model_id: model,
            protocol: Some(Protocol::Http),
            text: Some(&input.text),
            tokens: input.tokens.as_deref(),
            headers: Some(&request.headers),
            stream: input.stream,
            media_count: input.media_count,
        };
        let plan = planner.plan(&descriptor).await.map_err(|e| {
            ProcessingError::from(crate::routers::comm::error::IngressError::placement(
                e, model,
            ))
        })?;
        let (worker, prefill_tokens) = match plan {
            PlacementPlan::Single {
                worker,
                prefill_tokens,
                ..
            } => (worker, prefill_tokens),
            pair @ PlacementPlan::Pair { .. } => {
                let executor = self.executor.as_ref().ok_or_else(|| {
                    ProcessingError::new(
                        501,
                        "pd_executor_required",
                        "Prefill/Decode requires a configured PD executor",
                    )
                })?;
                return Ok(RoutingDecision {
                    target: ExecutionTarget::Pair(executor.reserve(
                        pair,
                        request,
                        &input.metadata,
                    )?),
                    address: executor.address,
                    api_key: None,
                    dp_rank: None,
                });
            }
        };
        let load = WorkerLoadGuard::new(worker.clone(), Some(&request.headers))
            .with_prefill_tokens(prefill_tokens);
        // Non-streaming: held only while the rank's KV event can release it, as the first
        // response body comes after the whole decode.
        let charge = load.prefill_charge();
        if !input.stream
            && !self
                .app
                .kv_event_monitor
                .as_ref()
                .zip(input.tokens.as_ref().and_then(RoutingTokens::engine_ids))
                .is_some_and(|(monitor, tokens)| {
                    monitor.watch_prefill(worker.url(), tokens, &charge)
                })
        {
            charge.release();
        }
        let address = match resolved.get(worker.url()) {
            Some(address) => *address,
            None => Self::address(worker.as_ref()).await?,
        };
        let dp_rank = match dp_ranked(
            self.app.backend_profile.rank,
            worker.as_ref(),
            input.metadata.route,
            input.dp_rank_body.as_ref(),
            &request.raw,
        )? {
            DpRanked::Body(body) => {
                request
                    .replace_body(body.into(), self.app.router_config.ext_proc.max_body_bytes)?;
                None
            }
            DpRanked::Header(rank) => Some(rank),
            DpRanked::Unranked => None,
        };
        let api_key = worker.api_key().clone();
        Ok(RoutingDecision {
            target: ExecutionTarget::Single {
                worker,
                _load: load,
                policy: self.policies.regular_policy(model),
                headers: http::HeaderMap::new(),
            },
            address,
            api_key,
            dp_rank,
        })
    }

    pub async fn address(worker: &dyn Worker) -> Result<SocketAddr, ProcessingError> {
        let invalid = || {
            ProcessingError::new(
                503,
                "invalid_endpoint",
                "endpoint must be an HTTP origin without credentials or a path prefix",
            )
        };
        let url = url::Url::parse(worker.base_url()).map_err(|_| invalid())?;
        if url.scheme() != "http"
            || !url.username().is_empty()
            || url.password().is_some()
            || !matches!(url.path(), "" | "/")
            || url.query().is_some()
            || url.fragment().is_some()
        {
            return Err(invalid());
        }
        let port = url.port_or_known_default().ok_or_else(invalid)?;
        match url.host().ok_or_else(invalid)? {
            url::Host::Ipv4(ip) => Ok(SocketAddr::new(ip.into(), port)),
            url::Host::Ipv6(ip) => Ok(SocketAddr::new(ip.into(), port)),
            url::Host::Domain(host) => tokio::net::lookup_host((host, port))
                .await
                .map_err(|_| {
                    ProcessingError::new(
                        503,
                        "endpoint_dns_failed",
                        "cannot resolve worker address",
                    )
                })?
                .next()
                .ok_or_else(invalid),
        }
    }
}
