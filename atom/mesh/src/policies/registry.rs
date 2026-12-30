use std::sync::{Arc, OnceLock};

use dashmap::DashMap;
use tracing::{debug, info, warn};

/// Policy Registry for managing model-to-policy mappings
///
/// This registry manages the dynamic assignment of load balancing policies to models.
/// When the first worker of a new model is added, it determines the policy for that model.
/// All subsequent workers of the same model use the established policy.
/// When the last worker of a model is removed, the policy mapping is cleaned up.
use super::{session_affinity::SessionAffinityScope, KvTiers, LoadBalancingPolicy, PolicyFactory};
use crate::{
    config::{PolicyConfig, SessionSettings},
    core::{Worker, WorkerRegistry, WorkerType},
};

/// Registry for managing model-to-policy mappings
#[derive(Clone)]
pub struct PolicyRegistry {
    /// Model ID -> Policy instance mapping (lock-free reads via DashMap)
    model_policies: Arc<DashMap<String, Arc<dyn LoadBalancingPolicy>>>,

    /// Model ID -> Worker count for cleanup tracking (lock-free reads via DashMap)
    model_worker_counts: Arc<DashMap<String, usize>>,

    /// Default policy instance (cached, immutable after creation)
    default_policy: Arc<dyn LoadBalancingPolicy>,

    /// Session table settings for every `dp_sticky` this registry creates,
    /// including one picked by a worker hint.
    session_affinity: SessionSettings,

    /// The main policy's `dp_sticky` migration (`--dp-sticky-migrate-gap` and
    /// `--dp-sticky-migrate-prefix-tokens` under `--policy dp_sticky`; None
    /// when the main policy is not `dp_sticky` or has no gap), which a
    /// `dp_sticky` picked by a worker hint takes.
    dp_sticky_migration: Option<super::DpStickyMigration>,

    /// Prefill policy for PD mode (set once at startup, lock-free reads via OnceLock)
    prefill_policy: Arc<OnceLock<Arc<dyn LoadBalancingPolicy>>>,

    /// Decode policy for PD mode (set once at startup, lock-free reads via OnceLock)
    decode_policy: Arc<OnceLock<Arc<dyn LoadBalancingPolicy>>>,

    /// Encode policy for PD mode (set once at startup, lock-free reads via OnceLock)
    encode_policy: Arc<OnceLock<Arc<dyn LoadBalancingPolicy>>>,

    /// The KV event index, the stores the workers read and what each tier counts for, for
    /// cache-aware policies (set once, when the router's context is built)
    kv_tiers: Arc<OnceLock<KvTiers>>,
}

impl PolicyRegistry {
    /// Create a new PolicyRegistry with a default policy
    pub fn new(default_policy_config: PolicyConfig) -> Self {
        Self::with_session_affinity(default_policy_config, SessionSettings::default())
    }

    /// Create a registry whose policies share these session-affinity settings.
    /// Each policy still gets its own session table.
    pub fn with_session_affinity(
        default_policy_config: PolicyConfig,
        session_affinity: SessionSettings,
    ) -> Self {
        let default_policy = PolicyFactory::create_from_config(
            &default_policy_config,
            &session_affinity,
            SessionAffinityScope::Regular,
        );

        Self {
            session_affinity,
            dp_sticky_migration: default_policy_config.dp_sticky_migration(),
            model_policies: Arc::new(DashMap::new()),
            model_worker_counts: Arc::new(DashMap::new()),
            default_policy,
            prefill_policy: Arc::new(OnceLock::new()),
            decode_policy: Arc::new(OnceLock::new()),
            encode_policy: Arc::new(OnceLock::new()),
            kv_tiers: Arc::new(OnceLock::new()),
        }
    }

    /// Hands every policy, the ones created later included, the KV tiers: the KV event
    /// index, the stores the workers read, and what a token of each tier counts for.
    /// Whoever creates a policy, the registry or the PD routers, it takes the tiers here,
    /// so one router has one set of weights; what a policy reads of them is its own
    /// (`LoadBalancingPolicy::set_kv_tiers`).
    pub(crate) fn set_kv_tiers(&self, tiers: KvTiers) {
        let _ = self.kv_tiers.set(tiers);
        for (_, policy) in self.pd_policies() {
            self.hand_kv_tiers(policy);
        }
        self.hand_kv_tiers(&self.default_policy);
        for entry in self.model_policies.iter() {
            self.hand_kv_tiers(entry.value());
        }
    }

    fn hand_kv_tiers(&self, policy: &Arc<dyn LoadBalancingPolicy>) {
        if let Some(tiers) = self.kv_tiers.get() {
            policy.set_kv_tiers(tiers);
        }
    }

    /// Called when a worker is added
    /// Returns the policy that should be used for this worker's model
    pub fn on_worker_added(
        &self,
        model_id: &str,
        policy_hint: Option<&str>,
    ) -> Arc<dyn LoadBalancingPolicy> {
        // Increment worker count using DashMap entry API
        let count = self
            .model_worker_counts
            .entry(model_id.to_string())
            .and_modify(|c| *c += 1)
            .or_insert(1);
        debug!("Worker added for model {}, count: {}", model_id, *count);
        drop(count); // Release the entry lock

        // Check if model already has a policy (lock-free read via DashMap)
        if let Some(existing_policy) = self.model_policies.get(model_id) {
            debug!(
                "Model {} already has policy: {}",
                model_id,
                existing_policy.name()
            );
            return Arc::clone(&existing_policy);
        }

        // New model - determine policy
        let policy = self.determine_policy_for_model(model_id, policy_hint);
        self.hand_kv_tiers(&policy);

        info!(
            "Assigning policy {} to new model {}",
            policy.name(),
            model_id
        );

        // Store policy for this model (DashMap handles concurrent inserts)
        self.model_policies
            .insert(model_id.to_string(), Arc::clone(&policy));

        policy
    }

    /// Called when a worker is removed
    pub fn on_worker_removed(&self, model_id: &str) {
        // Decrement worker count and check if cleanup needed
        let should_cleanup = if let Some(mut count_ref) = self.model_worker_counts.get_mut(model_id)
        {
            *count_ref = count_ref.saturating_sub(1);
            debug!(
                "Worker removed for model {}, count: {}",
                model_id, *count_ref
            );
            if *count_ref == 0 {
                drop(count_ref); // Release before remove
                self.model_worker_counts.remove(model_id);
                true
            } else {
                false
            }
        } else {
            warn!(
                "Attempted to remove worker for model {} with no registered workers",
                model_id
            );
            false
        };

        // Clean up policy if this was the last worker
        if should_cleanup {
            if let Some((_, policy)) = self.model_policies.remove(model_id) {
                info!(
                    "Removed policy {} for model {} (last worker removed)",
                    policy.name(),
                    model_id
                );
            }
        }
    }

    /// Get the policy for a model (lock-free via DashMap)
    pub fn get_policy(&self, model_id: &str) -> Option<Arc<dyn LoadBalancingPolicy>> {
        self.model_policies.get(model_id).map(|r| Arc::clone(&r))
    }

    /// Get the default policy
    pub fn get_default_policy(&self) -> Arc<dyn LoadBalancingPolicy> {
        Arc::clone(&self.default_policy)
    }

    /// Get policy for a model, or default if not found
    pub fn get_policy_or_default(&self, model_id: &str) -> Arc<dyn LoadBalancingPolicy> {
        self.get_policy(model_id)
            .unwrap_or_else(|| self.get_default_policy())
    }

    /// Determine policy for a new model
    fn determine_policy_for_model(
        &self,
        model_id: &str,
        policy_hint: Option<&str>,
    ) -> Arc<dyn LoadBalancingPolicy> {
        // 1. Check policy hint from worker
        if let Some(policy_type) = policy_hint {
            debug!("Using policy hint '{}' for model {}", policy_type, model_id);
            return self.create_policy_from_type(policy_type);
        }

        // 2. Use default policy
        debug!("Using default policy for model {}", model_id);
        Arc::clone(&self.default_policy)
    }

    /// Create a policy from a type string (delegates to PolicyFactory)
    fn create_policy_from_type(&self, policy_type: &str) -> Arc<dyn LoadBalancingPolicy> {
        // A worker's policy label places a regular pool.
        let (pools, why) = crate::config::policy_pools(policy_type);
        if !pools.contains(&"regular") {
            warn!(
                "Policy '{}' {why}; a worker label cannot select it, using default",
                policy_type
            );
            return Arc::clone(&self.default_policy);
        }
        PolicyFactory::create_by_name(
            policy_type,
            &self.session_affinity,
            self.dp_sticky_migration,
        )
        .unwrap_or_else(|| {
            warn!("Unknown policy type '{}', using default", policy_type);
            Arc::clone(&self.default_policy)
        })
    }

    /// The policy of a pool: a `dp_sticky` gets its own session table in
    /// `scope`.
    pub(crate) fn create_pool_policy(
        &self,
        config: &PolicyConfig,
        scope: SessionAffinityScope,
    ) -> Arc<dyn LoadBalancingPolicy> {
        PolicyFactory::create_from_config(config, &self.session_affinity, scope)
    }

    /// Get current model->policy mappings (for debugging/monitoring)
    pub fn get_all_mappings(&self) -> std::collections::HashMap<String, String> {
        self.model_policies
            .iter()
            .map(|entry| (entry.key().clone(), entry.value().name().to_string()))
            .collect()
    }

    /// Get worker counts per model
    pub fn get_worker_counts(&self) -> std::collections::HashMap<String, usize> {
        self.model_worker_counts
            .iter()
            .map(|entry| (entry.key().clone(), *entry.value()))
            .collect()
    }

    /// Clear all policies (useful for testing)
    pub fn clear(&self) {
        self.model_policies.clear();
        self.model_worker_counts.clear();
    }

    /// Set the prefill policy for PD mode (lock-free, set once at startup)
    pub fn set_prefill_policy(&self, policy: Arc<dyn LoadBalancingPolicy>) {
        self.hand_kv_tiers(&policy);
        // OnceLock::set returns Err if already set, which we ignore since
        // the policy should only be set once at startup
        let _ = self.prefill_policy.set(policy);
    }

    /// Set the decode policy for PD mode (lock-free, set once at startup)
    pub fn set_decode_policy(&self, policy: Arc<dyn LoadBalancingPolicy>) {
        self.hand_kv_tiers(&policy);
        // OnceLock::set returns Err if already set, which we ignore since
        // the policy should only be set once at startup
        let _ = self.decode_policy.set(policy);
    }

    /// Set the encode policy for PD mode (lock-free, set once at startup)
    pub fn set_encode_policy(&self, policy: Arc<dyn LoadBalancingPolicy>) {
        self.hand_kv_tiers(&policy);
        let _ = self.encode_policy.set(policy);
    }

    /// Get the prefill policy for PD mode, or default if not set (lock-free)
    pub fn get_prefill_policy(&self) -> Arc<dyn LoadBalancingPolicy> {
        self.policy_for(&WorkerType::Prefill {
            bootstrap_port: None,
        })
    }

    /// Get the decode policy for PD mode, or default if not set (lock-free)
    pub fn get_decode_policy(&self) -> Arc<dyn LoadBalancingPolicy> {
        self.policy_for(&WorkerType::Decode)
    }

    /// Get the encode policy for PD mode, or default if not set (lock-free)
    pub fn get_encode_policy(&self) -> Arc<dyn LoadBalancingPolicy> {
        self.policy_for(&WorkerType::Encode)
    }

    /// The policy that selects a worker of `worker_type`: its PD pool's when set,
    /// else the default (lock-free)
    pub fn policy_for(&self, worker_type: &WorkerType) -> Arc<dyn LoadBalancingPolicy> {
        self.pd_slot(worker_type)
            .and_then(|slot| slot.get())
            .map(Arc::clone)
            .unwrap_or_else(|| self.get_default_policy())
    }

    /// The slot of a PD pool's policy; a regular worker has none
    fn pd_slot(&self, worker_type: &WorkerType) -> Option<&OnceLock<Arc<dyn LoadBalancingPolicy>>> {
        match worker_type {
            WorkerType::Prefill { .. } => Some(&*self.prefill_policy),
            WorkerType::Decode => Some(&*self.decode_policy),
            WorkerType::Encode => Some(&*self.encode_policy),
            WorkerType::Regular => None,
        }
    }

    /// Each PD pool with the policy set for it: prefill, decode, then encode (lock-free)
    fn pd_policies(&self) -> impl Iterator<Item = (WorkerType, &Arc<dyn LoadBalancingPolicy>)> {
        [
            WorkerType::Prefill {
                bootstrap_port: None,
            },
            WorkerType::Decode,
            WorkerType::Encode,
        ]
        .into_iter()
        .filter_map(|pool| {
            let policy = self.pd_slot(&pool)?.get()?;
            Some((pool, policy))
        })
    }

    /// Get all PowerOfTwo policies that need load updates (lock-free)
    pub fn get_all_power_of_two_policies(&self) -> Vec<Arc<dyn LoadBalancingPolicy>> {
        let mut power_of_two_policies = Vec::new();

        if self.default_policy.name() == "power_of_two" {
            power_of_two_policies.push(Arc::clone(&self.default_policy));
        }

        for (_, policy) in self.pd_policies() {
            if policy.name() == "power_of_two"
                && !power_of_two_policies.iter().any(|p| Arc::ptr_eq(p, policy))
            {
                power_of_two_policies.push(Arc::clone(policy));
            }
        }

        for entry in self.model_policies.iter() {
            let policy = entry.value();
            if policy.name() == "power_of_two" {
                let already_added = power_of_two_policies.iter().any(|p| Arc::ptr_eq(p, policy));
                if !already_added {
                    power_of_two_policies.push(Arc::clone(policy));
                }
            }
        }

        power_of_two_policies
    }

    /// Initialize cache-aware policy with workers if applicable
    /// This should be called after workers are registered for a model
    pub fn init_cache_aware_policy(&self, model_id: &str, workers: &[Arc<dyn Worker>]) {
        // Get the policy for this model
        if let Some(policy) = self.get_policy(model_id) {
            if policy.name() == "cache_aware" {
                debug!(
                    "Initializing cache-aware policy with {} workers for model {}",
                    workers.len(),
                    model_id
                );
                policy.init_workers(workers);
            }
        }
    }

    /// Remove a worker from the trees of cache-aware and agentic policies.
    /// This should be called when a worker is being removed
    pub fn remove_worker_from_trees(&self, model_id: &str, worker_url: &str) {
        if let Some(policy) = self.get_policy(model_id) {
            policy.remove_worker(worker_url);
        }
        // PD mode keeps separate prefill/decode policy instances with their own
        // trees. Skipping them leaves a removed worker as a live tenant, so the
        // next matching prefix routes to a worker that no longer exists.
        for (_, policy) in self.pd_policies() {
            policy.remove_worker(worker_url);
        }
    }

    /// Seeds each cache-aware PD policy with its pool's registered workers - lock-free.
    /// A pool whose policy is not set yet is skipped: the router factory sets the
    /// policies after registration starts, and seeds them then.
    pub fn init_pd_cache_aware_policies(&self, worker_registry: &WorkerRegistry) {
        for (pool, policy) in self.pd_policies() {
            if policy.name() != "cache_aware" {
                continue;
            }
            let workers = match pool {
                WorkerType::Prefill { .. } => worker_registry.get_prefill_workers(),
                _ => worker_registry.get_by_type(&pool),
            };
            if workers.is_empty() {
                continue;
            }
            // info-level, and logged by both call sites (worker registration and
            // router construction), which race: a silently skipped seed leaves
            // cache_aware treeless, which is invisible until throughput tanks.
            tracing::info!(
                "Initializing {} cache-aware policy with {} workers",
                pool.as_str(),
                workers.len()
            );
            policy.init_workers(&workers);
        }
    }
}

impl std::fmt::Debug for PolicyRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PolicyRegistry")
            .field("model_policies", &self.model_policies)
            .field("model_worker_counts", &self.model_worker_counts)
            .field("default_policy", &self.default_policy.name())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_labelled_dp_sticky_takes_the_configured_migrate_gap() {
        let mut config = PolicyConfig::dp_sticky();
        if let PolicyConfig::DpSticky { migrate_gap, .. } = &mut config {
            *migrate_gap = Some(4);
        }
        let registry = PolicyRegistry::new(config);
        let labelled = registry.on_worker_added("m", Some("dp_sticky"));
        assert_eq!(labelled.name(), "dp_sticky");
        // Only a dp_sticky that can move sessions asks for the request text.
        assert!(labelled.needs_request_text());
        let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);
        assert!(!registry
            .on_worker_added("m", Some("dp_sticky"))
            .needs_request_text());
    }

    #[tokio::test]
    async fn a_labelled_dp_sticky_takes_the_configured_migrate_prefix_tokens() {
        use crate::core::DPAwareWorkerBuilder;
        let mut config = PolicyConfig::dp_sticky();
        if let PolicyConfig::DpSticky {
            migrate_gap,
            migrate_prefix_tokens,
            ..
        } = &mut config
        {
            *migrate_gap = Some(2);
            *migrate_prefix_tokens = std::num::NonZeroU32::new(1_000);
        }
        let labelled = PolicyRegistry::new(config).on_worker_added("m", Some("dp_sticky"));
        let ranks: Vec<Arc<dyn Worker>> = (0..2)
            .map(|rank| {
                Arc::new(DPAwareWorkerBuilder::new("http://worker:8000", rank, 2).build())
                    as Arc<dyn Worker>
            })
            .collect();
        let mut headers = http::HeaderMap::new();
        headers.insert("x-session-id", "session".parse().unwrap());
        let prompt = vec![1u32; 3_000];
        let info = crate::policies::SelectWorkerInfo {
            headers: Some(&headers),
            tokens: Some(&prompt),
            ..Default::default()
        };
        assert_eq!(labelled.select_worker(&ranks, &info).await, Some(0));
        // Four above rank 1: past the gap of 2, within the 5 that 3,000 cached
        // tokens make. At five the session moves.
        (0..4).for_each(|_| ranks[0].increment_load());
        assert_eq!(labelled.select_worker(&ranks, &info).await, Some(0));
        ranks[0].increment_load();
        assert_eq!(labelled.select_worker(&ranks, &info).await, Some(1));
    }

    #[tokio::test]
    async fn test_policy_registry_basic() {
        let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);

        // First worker of a model sets the policy
        let policy1 = registry.on_worker_added("llama-3", Some("cache_aware"));
        assert_eq!(policy1.name(), "cache_aware");

        // Second worker of same model uses existing policy
        let policy2 = registry.on_worker_added("llama-3", Some("round_robin"));
        assert_eq!(policy2.name(), "cache_aware"); // Ignores hint, uses existing

        // Different model can have different policy
        let policy3 = registry.on_worker_added("gpt-4", Some("random"));
        assert_eq!(policy3.name(), "random");

        // Check mappings
        let mappings = registry.get_all_mappings();
        assert_eq!(mappings.get("llama-3").unwrap(), "cache_aware");
        assert_eq!(mappings.get("gpt-4").unwrap(), "random");

        // Check worker counts
        let counts = registry.get_worker_counts();
        assert_eq!(*counts.get("llama-3").unwrap(), 2);
        assert_eq!(*counts.get("gpt-4").unwrap(), 1);
    }

    #[tokio::test]
    async fn test_policy_registry_cleanup() {
        let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);

        // Add workers
        registry.on_worker_added("llama-3", Some("cache_aware"));
        registry.on_worker_added("llama-3", None);
        assert_eq!(registry.get_worker_counts().get("llama-3"), Some(&2));

        // Remove one worker - policy should remain
        registry.on_worker_removed("llama-3");
        assert!(registry.get_policy("llama-3").is_some());
        assert_eq!(registry.get_worker_counts().get("llama-3"), Some(&1));

        // Remove last worker - policy should be cleaned up
        registry.on_worker_removed("llama-3");
        assert!(registry.get_policy("llama-3").is_none());
        assert_eq!(registry.get_worker_counts().get("llama-3"), None);
    }

    #[tokio::test]
    async fn test_default_policy() {
        let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);

        // No hint, no template - uses default
        let policy = registry.on_worker_added("unknown-model", None);
        assert_eq!(policy.name(), "round_robin");

        // Get default directly
        let default = registry.get_default_policy();
        assert_eq!(default.name(), "round_robin");
    }

    #[tokio::test]
    async fn test_get_policy_or_default() {
        let registry = PolicyRegistry::new(PolicyConfig::Random);

        // No policy for model -> returns default
        let policy = registry.get_policy_or_default("no-model");
        assert_eq!(policy.name(), "random");

        // Add worker with explicit policy -> returns that policy
        registry.on_worker_added("llama", Some("round_robin"));
        let policy = registry.get_policy_or_default("llama");
        assert_eq!(policy.name(), "round_robin");
    }

    #[tokio::test]
    async fn test_pd_mode_policies() {
        let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);

        // Before setting PD policies, should fallback to default
        let prefill = registry.get_prefill_policy();
        assert_eq!(prefill.name(), "round_robin");
        let decode = registry.get_decode_policy();
        assert_eq!(decode.name(), "round_robin");

        // Set PD policies
        registry.set_prefill_policy(Arc::new(crate::policies::RandomPolicy::new()));
        registry.set_decode_policy(Arc::new(crate::policies::PowerOfTwoPolicy::new()));

        assert_eq!(registry.get_prefill_policy().name(), "random");
        assert_eq!(registry.get_decode_policy().name(), "power_of_two");
    }

    #[tokio::test]
    async fn test_pd_policies_set_once() {
        let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);

        // First set succeeds
        registry.set_prefill_policy(Arc::new(crate::policies::RandomPolicy::new()));
        assert_eq!(registry.get_prefill_policy().name(), "random");

        // Second set is ignored (OnceLock)
        registry.set_prefill_policy(Arc::new(crate::policies::PowerOfTwoPolicy::new()));
        assert_eq!(registry.get_prefill_policy().name(), "random"); // Still random
    }

    #[tokio::test]
    async fn test_get_all_power_of_two_policies_default() {
        let registry = PolicyRegistry::new(PolicyConfig::PowerOfTwo {
            load_check_interval_secs: 10,
        });

        let p2_policies = registry.get_all_power_of_two_policies();
        assert_eq!(p2_policies.len(), 1);
        assert_eq!(p2_policies[0].name(), "power_of_two");
    }

    #[tokio::test]
    async fn test_get_all_power_of_two_policies_with_pd() {
        let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);

        // Set prefill to power_of_two
        registry.set_prefill_policy(Arc::new(crate::policies::PowerOfTwoPolicy::new()));

        let p2_policies = registry.get_all_power_of_two_policies();
        assert_eq!(p2_policies.len(), 1);

        // Also set decode to power_of_two
        registry.set_decode_policy(Arc::new(crate::policies::PowerOfTwoPolicy::new()));

        let p2_policies = registry.get_all_power_of_two_policies();
        assert_eq!(p2_policies.len(), 2); // prefill + decode (different instances)

        // Encode falls back to the default, then joins the load updates once set
        assert_eq!(registry.get_encode_policy().name(), "round_robin");
        registry.set_encode_policy(Arc::new(crate::policies::PowerOfTwoPolicy::new()));
        assert_eq!(registry.get_encode_policy().name(), "power_of_two");
        assert_eq!(registry.get_all_power_of_two_policies().len(), 3);
    }

    #[tokio::test]
    async fn test_get_all_power_of_two_no_duplicates() {
        // Default is power_of_two, but it shouldn't appear twice
        let registry = PolicyRegistry::new(PolicyConfig::PowerOfTwo {
            load_check_interval_secs: 10,
        });

        // Add a model-specific power_of_two via worker
        registry.on_worker_added("llama", Some("power_of_two"));

        let p2_policies = registry.get_all_power_of_two_policies();
        // default + model-specific = 2 distinct instances
        assert_eq!(p2_policies.len(), 2);
    }

    #[tokio::test]
    async fn test_clear() {
        let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);

        registry.on_worker_added("llama", Some("random"));
        registry.on_worker_added("gpt-4", Some("cache_aware"));
        assert_eq!(registry.get_all_mappings().len(), 2);

        registry.clear();
        assert_eq!(registry.get_all_mappings().len(), 0);
        assert_eq!(registry.get_worker_counts().len(), 0);
    }

    #[tokio::test]
    async fn test_on_worker_removed_nonexistent() {
        let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);

        // Removing from a model with no workers should not panic
        registry.on_worker_removed("nonexistent-model");
    }

    #[tokio::test]
    async fn test_multiple_models_independent() {
        let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);

        registry.on_worker_added("llama", Some("random"));
        registry.on_worker_added("gpt-4", Some("cache_aware"));

        // Remove all workers from llama
        registry.on_worker_removed("llama");

        // llama policy should be cleaned up, gpt-4 should remain
        assert!(registry.get_policy("llama").is_none());
        assert_eq!(registry.get_policy("gpt-4").unwrap().name(), "cache_aware");
    }

    #[tokio::test]
    async fn test_create_policy_from_type_unknown() {
        let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);

        // Unknown policy type should fall back to default
        let policy = registry.on_worker_added("model", Some("nonexistent_policy"));
        assert_eq!(policy.name(), "round_robin"); // Falls back to default
    }

    #[tokio::test]
    async fn a_label_for_a_policy_that_cannot_place_regular_uses_the_default() {
        let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);
        assert_eq!(
            registry.on_worker_added("m1", Some("least_load")).name(),
            "round_robin"
        );
        assert_eq!(
            registry.on_worker_added("m2", Some("agentic")).name(),
            "agentic"
        );
    }

    use crate::{
        kv_index::PrefixMatchProvider,
        kv_tiers::{TierWeights, TieredHit},
        policies::{AgenticPolicy, CacheAwareConfig, CacheAwarePolicy},
    };

    #[derive(Debug)]
    struct NoHits;

    impl PrefixMatchProvider for NoHits {
        fn tiered_hits(
            &self,
            _tokens: &[u32],
            workers: &[Arc<dyn Worker>],
            _: &TierWeights,
        ) -> Vec<Option<TieredHit>> {
            vec![None; workers.len()]
        }
    }

    #[tokio::test]
    async fn the_kv_tiers_reach_every_cache_aware_policy() {
        let cache_aware = || {
            let config = CacheAwareConfig {
                eviction_interval_secs: 0,
                ..Default::default()
            };
            Arc::new(CacheAwarePolicy::with_config(config))
        };
        let registry = PolicyRegistry::with_session_affinity(
            PolicyConfig::CacheAware {
                cache_threshold: 0.5,
                balance_abs_threshold: 32,
                balance_rel_threshold: 1.1,
                eviction_interval_secs: 0,
                max_tree_size: 100,
            },
            crate::config::SessionAffinityConfig {
                pools: vec![crate::config::SessionAffinityPool::Regular],
                ..Default::default()
            }
            .settings(),
        );
        registry.set_prefill_policy(cache_aware());
        registry.set_kv_tiers(KvTiers::new(Arc::new(NoHits), None, TierWeights::default()));
        registry.set_decode_policy(cache_aware());
        let model = registry.on_worker_added("m", Some("cache_aware"));
        for policy in [
            registry.get_default_policy(),
            registry.get_prefill_policy(),
            registry.get_decode_policy(),
            model,
        ] {
            assert!(policy.wants_tokens());
        }
        assert!(!registry
            .on_worker_added("n", Some("round_robin"))
            .wants_tokens());
    }

    /// A `cache_aware` inside the session table gets its tree from the registry: a
    /// listed regular pool's through `init_cache_aware_policy`, a listed prefill pool's
    /// through `init_pd_cache_aware_policies`. Unseeded, it places at random (`no_tree`).
    #[tokio::test]
    async fn the_registry_seeds_a_cache_aware_in_the_session_table() {
        use crate::config::{SessionAffinityConfig, SessionAffinityPool};
        use crate::core::{BasicWorkerBuilder, WorkerRegistry};
        use crate::policies::{SelectWorkerInfo, SessionAffinityPolicy, SessionAffinityScope};
        let config = PolicyConfig::CacheAware {
            cache_threshold: 0.5,
            balance_abs_threshold: 32,
            balance_rel_threshold: 1.1,
            eviction_interval_secs: 0,
            max_tree_size: 100,
        };
        let registry = PolicyRegistry::with_session_affinity(
            config.clone(),
            SessionAffinityConfig {
                pools: vec![SessionAffinityPool::Regular, SessionAffinityPool::Prefill],
                ..Default::default()
            }
            .settings(),
        );
        let worker = |url: &str, worker_type| {
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .worker_type(worker_type)
                    .build(),
            ) as Arc<dyn Worker>
        };
        let regular = vec![worker("http://w:8000", WorkerType::Regular)];
        let model = registry.on_worker_added("m", None);
        registry.init_cache_aware_policy("m", &regular);
        let prefill = vec![worker(
            "http://p:8000",
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        )];
        let workers = WorkerRegistry::new();
        workers.register(prefill[0].clone());
        registry.set_prefill_policy(
            registry.create_pool_policy(&config, SessionAffinityScope::Prefill),
        );
        registry.init_pd_cache_aware_policies(&workers);
        for (policy, pool) in [(model, regular), (registry.get_prefill_policy(), prefill)] {
            assert!(policy
                .as_any()
                .downcast_ref::<SessionAffinityPolicy>()
                .is_some());
            let (_, decision) = policy
                .select_with_decision(&pool, &SelectWorkerInfo::default())
                .await;
            assert_ne!(decision.branch, "no_tree");
        }
    }

    /// The tiers handed to the registry reach every cache-aware policy with their weights,
    /// whoever created it and whenever: the default policy, one a worker's `policy` label
    /// asks for by name, and the PD pools' policies set before and after the tiers.
    #[tokio::test]
    async fn the_weights_of_the_kv_tiers_are_those_of_every_cache_aware_policy() {
        let config = PolicyConfig::CacheAware {
            cache_threshold: 0.5,
            balance_abs_threshold: 32,
            balance_rel_threshold: 1.1,
            eviction_interval_secs: 0,
            max_tree_size: 100,
        };
        let weights = |policy: Arc<dyn LoadBalancingPolicy>| {
            let cache_aware = policy.as_any().downcast_ref::<CacheAwarePolicy>();
            cache_aware.unwrap().tier_weights()
        };
        let registry = PolicyRegistry::new(config.clone());
        let pool = |scope| registry.create_pool_policy(&config, scope);
        registry.set_prefill_policy(pool(SessionAffinityScope::Prefill));
        // Before the tiers are set, a policy has none, and no weights.
        assert_eq!(weights(registry.get_default_policy()), None);
        let want = TierWeights {
            shared: 0.5,
            stored: 0.25,
        };
        registry.set_kv_tiers(KvTiers::new(Arc::new(NoHits), None, want));
        registry.set_decode_policy(pool(SessionAffinityScope::Decode));
        for policy in [
            registry.get_default_policy(),
            registry.get_prefill_policy(),
            registry.get_decode_policy(),
            registry.on_worker_added("m", Some("cache_aware")),
        ] {
            assert_eq!(weights(policy), Some(want));
        }
    }

    /// Every worker holds the whole prompt.
    #[derive(Debug)]
    struct AllHit;

    impl PrefixMatchProvider for AllHit {
        fn tiered_hits(
            &self,
            tokens: &[u32],
            workers: &[Arc<dyn Worker>],
            _: &TierWeights,
        ) -> Vec<Option<TieredHit>> {
            let all = TieredHit {
                device: tokens.len() as u32,
                shared: 0,
                stored: Some(0),
            };
            vec![Some(all); workers.len()]
        }
    }

    #[tokio::test]
    async fn kv_events_reach_every_agentic_policy() {
        let registry = PolicyRegistry::new(PolicyConfig::Agentic {
            request_token_equivalent: 512,
            eviction_interval_secs: 60,
            max_tree_size: 500,
        });
        registry.set_prefill_policy(Arc::new(AgenticPolicy::default()));
        registry.set_kv_tiers(KvTiers::new(Arc::new(AllHit), None, TierWeights::default()));
        let model = registry.on_worker_added("m", Some("agentic"));
        let workers: Vec<Arc<dyn Worker>> = vec![Arc::new(
            crate::core::BasicWorkerBuilder::new("http://w:8000").build(),
        )];
        let tokens = [1, 2, 3];
        let info = super::super::SelectWorkerInfo {
            tokens: Some(&tokens),
            ..Default::default()
        };
        for policy in [
            registry.get_default_policy(),
            registry.get_prefill_policy(),
            model,
        ] {
            let (_, decision) = policy.select_with_decision(&workers, &info).await;
            assert_eq!(decision.branch, "hit", "{}", policy.name());
        }
    }

    #[tokio::test]
    async fn removed_workers_leave_cache_aware_trees() {
        use crate::config::{SessionAffinityConfig, SessionAffinityPool};
        let config = PolicyConfig::CacheAware {
            cache_threshold: 0.5,
            balance_abs_threshold: 32,
            balance_rel_threshold: 1.1,
            eviction_interval_secs: 0,
            max_tree_size: 100,
        };
        let wrapped = SessionAffinityConfig {
            pools: vec![SessionAffinityPool::Regular],
            ..Default::default()
        };
        for registry in [
            PolicyRegistry::new(config.clone()),
            PolicyRegistry::with_session_affinity(config.clone(), wrapped.settings()),
        ] {
            let workers: Vec<Arc<dyn Worker>> = vec![Arc::new(
                crate::core::BasicWorkerBuilder::new("http://w:8000").build(),
            )];
            let policy = registry.on_worker_added("m", None);
            registry.init_cache_aware_policy("m", &workers);
            let info = super::super::SelectWorkerInfo {
                request_text: Some("a prompt the tree learns"),
                ..Default::default()
            };
            let branch = || async { policy.select_with_decision(&workers, &info).await.1.branch };
            assert_eq!(branch().await, "relocate");
            assert_eq!(branch().await, "affinity");
            registry.remove_worker_from_trees("m", "http://w:8000");
            assert_eq!(branch().await, "relocate");
        }
    }

    #[tokio::test]
    async fn removed_workers_leave_agentic_text_trees() {
        let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);
        registry.set_prefill_policy(Arc::new(AgenticPolicy::default()));
        let workers: Vec<Arc<dyn Worker>> = vec![Arc::new(
            crate::core::BasicWorkerBuilder::new("http://w:8000").build(),
        )];
        let info = super::super::SelectWorkerInfo {
            request_text: Some("an agent's growing prompt"),
            ..Default::default()
        };
        let policy = registry.get_prefill_policy();
        let branch = || async { policy.select_with_decision(&workers, &info).await.1.branch };
        assert_eq!(branch().await, "text_miss");
        assert_eq!(branch().await, "text_hit");
        registry.remove_worker_from_trees("m", "http://w:8000");
        assert_eq!(branch().await, "text_miss");
    }
}
