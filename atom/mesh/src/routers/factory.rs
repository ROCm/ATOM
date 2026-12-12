//! Factory for creating router instances

use std::sync::Arc;

use super::{
    grpc::{pd_router::GrpcPDRouter, router::GrpcRouter},
    http_pd_router::PDRouter,
    http_router::Router,
    RouterTrait,
};
#[cfg(feature = "python")]
use crate::routers::atom_bridge::AtomBridgeRouter;
use crate::{
    app_context::AppContext, config::RoutingMode, core::ConnectionMode, policies::PolicyFactory,
};

/// Factory for creating router instances based on configuration
pub struct RouterFactory;

impl RouterFactory {
    /// Create a router instance from application context
    pub async fn create_router(ctx: &Arc<AppContext>) -> Result<Box<dyn RouterTrait>, String> {
        if ctx.router_config.atom_standalone {
            return Self::create_atom_standalone_router(ctx).await;
        }

        match ctx.router_config.connection_mode {
            ConnectionMode::Grpc { .. } => match &ctx.router_config.mode {
                RoutingMode::Regular { .. } => Self::create_grpc_router(ctx).await,
                RoutingMode::PrefillDecode { .. } => Self::create_grpc_pd_router(ctx).await,
            },
            ConnectionMode::Http => match &ctx.router_config.mode {
                RoutingMode::Regular { .. } => Self::create_regular_router(ctx).await,
                RoutingMode::PrefillDecode { .. } => Self::create_pd_router(ctx).await,
            },
        }
    }

    /// Create a regular router
    pub async fn create_regular_router(
        ctx: &Arc<AppContext>,
    ) -> Result<Box<dyn RouterTrait>, String> {
        let router = Router::new(ctx).await?;

        Ok(Box::new(router))
    }

    /// Create an ATOM standalone router
    #[cfg(feature = "python")]
    pub async fn create_atom_standalone_router(
        ctx: &Arc<AppContext>,
    ) -> Result<Box<dyn RouterTrait>, String> {
        let runtime = ctx
            .atom_bridge_runtime
            .as_ref()
            .ok_or_else(|| "ATOM standalone requires the Python-owned token bridge".to_string())?;
        Ok(Box::new(AtomBridgeRouter::new(ctx, Arc::clone(runtime))?))
    }

    /// ATOM standalone is served through the token bridge, which a build
    /// without the `python` feature (the atomesh wheel's) does not have.
    #[cfg(not(feature = "python"))]
    pub async fn create_atom_standalone_router(
        _ctx: &Arc<AppContext>,
    ) -> Result<Box<dyn RouterTrait>, String> {
        Err(
            "ATOM standalone needs the Python token bridge, which this atomesh was built \
             without (the `python` feature); start it from ATOM with USE_ATOMESH_ENTRYPOINTS=1"
                .to_string(),
        )
    }

    /// Sets each PD pool's policy, falling back to the main policy, and seeds the
    /// cache-aware ones with the workers already registered
    fn install_pd_policies(ctx: &Arc<AppContext>) {
        let main = &ctx.router_config.policy;
        let mode = &ctx.router_config.mode;
        let policies = &ctx.policy_registry;
        let prefill = PolicyFactory::create_prefill_from_config(mode.get_prefill_policy(main));
        match &ctx.router_config.shadow_prefill_policy {
            // Built as the prefill policy of its name would be.
            Some(shadow) => {
                let shadow = PolicyFactory::create_prefill_from_config(shadow);
                tracing::info!(
                    "Shadow prefill policy {} beside {}",
                    shadow.name(),
                    prefill.name()
                );
                policies.set_prefill_policy_with_shadow(prefill, shadow);
            }
            None => policies.set_prefill_policy(prefill),
        }
        policies.set_decode_policy(PolicyFactory::create_from_config(
            mode.get_decode_policy(main),
        ));
        // Only the HTTP PD router sends to encode workers, those registered later
        // through the worker API included.
        if matches!(ctx.router_config.connection_mode, ConnectionMode::Http) {
            policies.set_encode_policy(PolicyFactory::create_from_config(
                mode.get_encode_policy(main),
            ));
        }

        // Workers are registered before the router is built, but the P/D policy
        // OnceLocks are only filled just above -- so the init call made during
        // registration found them empty and skipped. Seed the trees here, after
        // the policies exist, or cache_aware starts with no tree: it falls back
        // to random placement and never inserts, so affinity never forms.
        policies.init_pd_cache_aware_policies(&ctx.worker_registry);
    }

    /// Create a PD router once its pool policies are set and seeded
    pub async fn create_pd_router(ctx: &Arc<AppContext>) -> Result<Box<dyn RouterTrait>, String> {
        Self::install_pd_policies(ctx);
        let router = PDRouter::new(ctx).await?;

        Ok(Box::new(router))
    }

    /// Create a gRPC router
    pub async fn create_grpc_router(ctx: &Arc<AppContext>) -> Result<Box<dyn RouterTrait>, String> {
        let router = GrpcRouter::new(ctx).await?;

        Ok(Box::new(router))
    }

    /// Create a gRPC PD router with tokenizer and worker configuration
    pub async fn create_grpc_pd_router(
        ctx: &Arc<AppContext>,
    ) -> Result<Box<dyn RouterTrait>, String> {
        Self::install_pd_policies(ctx);
        let router = GrpcPDRouter::new(ctx).await?;

        Ok(Box::new(router))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        config::{PolicyConfig, RouterConfig},
        core::{prepare_pool::PreparePoolRuntime, BasicWorkerBuilder, Worker, WorkerType},
        policies::SelectWorkerInfo,
    };

    /// A PD router starts with the configured shadow policy beside the prefill pool's:
    /// the routers keep seeing the live policy, and every prefill selection carries the
    /// shadow's pick. Without one the pool's policy is the live policy alone.
    #[tokio::test]
    async fn a_pd_router_starts_with_the_configured_shadow_policy() {
        let prepare =
            PreparePoolRuntime::new(RouterConfig::default().resolved_prepare_pool().unwrap());
        let prepare = prepare.unwrap();
        let prefill = WorkerType::Prefill {
            bootstrap_port: None,
        };
        let workers: Vec<Arc<dyn Worker>> = ["http://p1:8000", "http://p2:8000"]
            .into_iter()
            .map(|url| BasicWorkerBuilder::new(url).worker_type(prefill.clone()))
            .map(|worker| Arc::new(worker.build()) as _)
            .collect();
        for shadow in [None, Some(PolicyConfig::RoundRobin)] {
            let config = RouterConfig::builder()
                .prefill_decode_mode(vec![], vec![])
                .policy(PolicyConfig::dp_sticky())
                .shadow_prefill_policy(shadow.clone())
                .build_unchecked();
            let context = AppContext::from_config(config, 5, prepare.handle());
            let context = Arc::new(context.await.unwrap());
            RouterFactory::create_router(&context).await.unwrap();

            let registry = &context.policy_registry;
            let policy = registry.get_prefill_policy();
            assert!(policy.name() == "dp_sticky" && policy.needs_request_text());
            let kept = registry.get_shadow_prefill_policy();
            assert_eq!(
                kept.map(|shadow| shadow.name()),
                shadow.as_ref().map(|_| "round_robin")
            );
            let (selected, decision) = policy
                .select_with_decision(&workers, &SelectWorkerInfo::default())
                .await;
            assert_eq!((selected, decision.branch), (Some(0), "no_session"));
            let pick = decision
                .shadow
                .map(|pick| (pick.policy, pick.chosen.is_some()));
            assert_eq!(pick, shadow.map(|_| ("round_robin", true)));
        }
    }

    /// Requests through a PD router as the server serves it, a `dp_sticky` shadow
    /// beside a `round_robin` prefill policy: every request is answered, every prefill
    /// selection is counted once for the shadow, and the shadow's table holds each
    /// session on the prefill worker its last request was sent to.
    #[tokio::test]
    async fn a_served_pd_router_asks_and_tells_its_shadow_policy() {
        use axum::{body::Body, extract::Json, http::Request};
        use serde_json::json;
        use tower::ServiceExt;

        use crate::{
            observability::request_id,
            server::{build_app, AppState},
        };

        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);

        // One backend stands for every worker, and notes the path of each request.
        let sent = Arc::new(parking_lot::Mutex::new(Vec::new()));
        let got = sent.clone();
        let backend = move |uri: http::Uri| {
            got.lock().push(uri.path().to_string());
            let usage = json!({ "prompt_tokens": 3, "completion_tokens": 1 });
            async move { Json(json!({ "usage": usage })) }
        };
        let backend = axum::Router::new().fallback(backend);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, backend).await.unwrap() });

        let config = RouterConfig::builder()
            .prefill_decode_mode(vec![], vec![])
            .policy(PolicyConfig::RoundRobin)
            .shadow_prefill_policy(Some(PolicyConfig::dp_sticky()))
            .build_unchecked();
        let prepare = PreparePoolRuntime::new(config.resolved_prepare_pool().unwrap()).unwrap();
        let context = AppContext::from_config(config.clone(), 5, prepare.handle());
        let context = Arc::new(context.await.unwrap());
        let worker = |path: &str, worker_type: WorkerType| -> Arc<dyn Worker> {
            let worker = BasicWorkerBuilder::new(format!("{url}/{path}"));
            Arc::new(worker.worker_type(worker_type).model_id("m").build())
        };
        let bootstrap_port = Some(8001);
        let prefill = ["p1", "p2"].map(|path| worker(path, WorkerType::Prefill { bootstrap_port }));
        let decode = worker("d", WorkerType::Decode);
        for registered in prefill.iter().cloned().chain([decode]) {
            context.worker_registry.register(registered);
        }
        let router: Arc<dyn RouterTrait> =
            Arc::from(RouterFactory::create_router(&context).await.unwrap());
        let state = AppState {
            router,
            context: context.clone(),
            router_manager: None,
        };
        let headers = request_id::header_names(None);
        let app = build_app(Arc::new(state), config.max_payload_size, headers);

        // Three sessions of three turns, one request at a time; the prefill worker
        // each was sent to is the one the backend saw since the request before.
        let sessions = ["a", "b", "c"];
        let mut last = std::collections::HashMap::new();
        for turn in 0..3 {
            for session in sessions {
                let body = json!({ "model": "m", "prompt": format!("{session} at turn {turn}") });
                let request = Request::post("/v1/completions")
                    .header("content-type", "application/json")
                    .header("x-session-id", session)
                    .body(Body::from(body.to_string()))
                    .unwrap();
                let response = app.clone().oneshot(request).await.unwrap();
                assert_eq!(response.status(), 200, "{session} at turn {turn}");
                axum::body::to_bytes(response.into_body(), 1 << 20)
                    .await
                    .unwrap();
                // A prefill leg may outlive the response of its request.
                let busy = |w: &Arc<dyn Worker>| w.load() > 0 || w.prefill_tokens() > 0;
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
                while context.worker_registry.get_all().iter().any(busy) {
                    assert!(std::time::Instant::now() < deadline, "a worker stays busy");
                    tokio::time::sleep(std::time::Duration::from_millis(1)).await;
                }
                let paths = std::mem::take(&mut *sent.lock());
                let to = prefill.iter().position(|worker| {
                    let path = worker.url().strip_prefix(&url).unwrap();
                    paths.iter().any(|sent| sent.starts_with(path))
                });
                last.insert(session, to.expect("a prefill worker got the request"));
            }
        }

        let rendered = handle.render();
        let counted = |metric: &str| -> u64 {
            let series = rendered.lines().filter(|line| line.starts_with(metric));
            series
                .map(|line| line.rsplit(' ').next().unwrap().parse::<u64>().unwrap())
                .sum()
        };
        assert_eq!(counted(r#"mesh_route_shadow_total{pool="prefill""#), 9);
        let selections = r#"mesh_route_branch_total{pool="prefill",policy="round_robin""#;
        assert_eq!(counted(selections), 9);
        // The live policy alternates between the two prefill workers, so it did not
        // just leave every session where a session table would have put it.
        assert!(counted(r#"mesh_route_shadow_total{pool="prefill",outcome="other_target""#) > 0);

        let shadow = context.policy_registry.get_shadow_prefill_policy().unwrap();
        for session in sessions {
            let mut headers = http::HeaderMap::new();
            headers.insert("x-session-id", session.parse().unwrap());
            let info = SelectWorkerInfo {
                headers: Some(&headers),
                ..Default::default()
            };
            let (bound, decision) = shadow.evaluate(&prefill, &info).await;
            assert_eq!(
                (bound, decision.branch),
                (Some(last[session]), "hit"),
                "{session}"
            );
        }
    }
}
