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
use crate::{app_context::AppContext, config::RoutingMode, core::ConnectionMode};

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
        policies.set_prefill_policy(policies.create_prefill_policy(mode.get_prefill_policy(main)));
        policies.set_decode_policy(policies.create_policy(mode.get_decode_policy(main)));
        // Only the HTTP PD router sends to encode workers, those registered later
        // through the worker API included.
        if matches!(ctx.router_config.connection_mode, ConnectionMode::Http) {
            policies.set_encode_policy(policies.create_policy(mode.get_encode_policy(main)));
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
        config::types::{PolicyConfig, RouterConfig},
        core::prepare_pool::PreparePoolRuntime,
        policies::{CacheAwarePolicy, TierWeights},
    };

    /// The policy each pool of a PD router is given counts the KV tiers at the router's
    /// weights, as its default policy does: the registry creates the pools' policies too.
    #[tokio::test]
    async fn the_policies_of_a_pd_routers_pools_take_its_tier_weights() {
        let cache_aware = PolicyConfig::CacheAware {
            cache_threshold: 0.5,
            balance_abs_threshold: 32,
            balance_rel_threshold: 1.1,
            eviction_interval_secs: 0,
            max_tree_size: 100,
        };
        let mode = RoutingMode::PrefillDecode {
            prefill_urls: vec![("http://prefill:8000".to_string(), None)],
            decode_urls: vec!["http://decode:8000".to_string()],
            prefill_policy: None,
            decode_policy: None,
            encode: Default::default(),
        };
        let config = RouterConfig {
            kv_storage_weight: 0.25,
            ..RouterConfig::new(mode, cache_aware)
        };
        let weights = config.kv_tier_weights();
        assert_ne!(weights, TierWeights::default());
        let runtime = PreparePoolRuntime::new(config.resolved_prepare_pool().unwrap()).unwrap();
        let ctx = AppContext::from_config(config, 5, runtime.handle()).await;
        let ctx = Arc::new(ctx.unwrap());
        RouterFactory::install_pd_policies(&ctx);
        let registry = &ctx.policy_registry;
        for policy in [
            registry.get_prefill_policy(),
            registry.get_decode_policy(),
            registry.get_encode_policy(),
        ] {
            // The pool's own policy, not the default one it falls back to.
            assert!(!Arc::ptr_eq(&policy, &registry.get_default_policy()));
            let cache_aware = policy.as_any().downcast_ref::<CacheAwarePolicy>().unwrap();
            assert_eq!(cache_aware.tier_weights(), weights);
        }
    }
}
