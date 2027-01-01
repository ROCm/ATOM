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
    app_context::AppContext, config::RoutingMode, core::ConnectionMode,
    policies::SessionAffinityScope,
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
        policies.set_prefill_policy(
            policies
                .create_pool_policy(mode.get_prefill_policy(main), SessionAffinityScope::Prefill),
        );
        policies.set_decode_policy(
            policies.create_pool_policy(mode.get_decode_policy(main), SessionAffinityScope::Decode),
        );
        // Only the HTTP PD router sends to encode workers, those registered later
        // through the worker API included.
        if matches!(ctx.router_config.connection_mode, ConnectionMode::Http) {
            policies.set_encode_policy(
                policies
                    .create_pool_policy(mode.get_encode_policy(main), SessionAffinityScope::Encode),
            );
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
        config::{PolicyConfig, RouterConfig, SessionAffinityConfig, SessionParentMode},
        core::{prepare_pool::PreparePoolRuntime, BasicWorkerBuilder, Worker},
        policies::{LoadBalancingPolicy, SelectWorkerInfo, SessionAffinityPolicy},
    };

    /// The scope a pool's `dp_sticky` table reports, and the branches of two
    /// children of one parent: the first keyed only on `x-custom-session`, the
    /// second also on `x-session-id`.
    async fn table_of(policy: Arc<dyn LoadBalancingPolicy>) -> (&'static str, [&'static str; 2]) {
        let scope = policy
            .as_any()
            .downcast_ref::<SessionAffinityPolicy>()
            .expect("dp_sticky")
            .scope_label();
        let workers: Vec<Arc<dyn Worker>> =
            vec![Arc::new(BasicWorkerBuilder::new("http://w1:8000").build())];
        let mut branches = [""; 2];
        for (branch, session_id) in branches.iter_mut().zip([None, Some("child-2")]) {
            let mut headers = http::HeaderMap::new();
            headers.insert("x-custom-session", "child".parse().unwrap());
            headers.insert("x-dynamo-parent-session-id", "root".parse().unwrap());
            if let Some(session_id) = session_id {
                headers.insert("x-session-id", session_id.parse().unwrap());
            }
            let info = SelectWorkerInfo {
                headers: Some(&headers),
                ..Default::default()
            };
            *branch = policy.select_with_decision(&workers, &info).await.1.branch;
        }
        (scope, branches)
    }

    #[tokio::test]
    async fn every_pool_gets_the_configured_session_table() {
        let pool =
            PreparePoolRuntime::new(RouterConfig::default().resolved_prepare_pool().unwrap())
                .unwrap();
        // HTTP groups the children under their parent. gRPC turns the session
        // headers and parent groups off: dp_sticky keys on x-session-id only.
        for (connection_mode, branches) in [
            (ConnectionMode::Http, ["new", "hit"]),
            (ConnectionMode::Grpc { port: None }, ["no_session", "new"]),
        ] {
            let grpc = matches!(connection_mode, ConnectionMode::Grpc { .. });
            let config = RouterConfig {
                policy: PolicyConfig::dp_sticky(),
                mode: RoutingMode::PrefillDecode {
                    prefill_urls: vec![],
                    decode_urls: vec![],
                    prefill_policy: None,
                    decode_policy: None,
                    encode: Default::default(),
                },
                connection_mode,
                session_affinity: SessionAffinityConfig {
                    session_id_headers: vec!["x-custom-session".to_string()],
                    parent_mode: SessionParentMode::Group,
                    ..SessionAffinityConfig::default()
                },
                ..Default::default()
            };
            let ctx = Arc::new(
                AppContext::from_config(config, 5, pool.handle())
                    .await
                    .unwrap(),
            );
            RouterFactory::install_pd_policies(&ctx);
            let policies = &ctx.policy_registry;
            let mut pools = vec![
                ("regular", policies.get_default_policy()),
                (
                    "regular",
                    policies.on_worker_added("hinted", Some("dp_sticky")),
                ),
                ("prefill", policies.get_prefill_policy()),
                ("decode", policies.get_decode_policy()),
            ];
            if !grpc {
                pools.push(("encode", policies.get_encode_policy()));
            }
            for (scope, policy) in pools {
                assert_eq!(table_of(policy).await, (scope, branches), "grpc={grpc}");
            }
        }
    }
}
