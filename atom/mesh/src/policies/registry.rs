use std::sync::{Arc, OnceLock};

use dashmap::DashMap;
use tracing::{debug, info, warn};

/// Policy Registry for managing model-to-policy mappings
///
/// This registry manages the dynamic assignment of load balancing policies to models.
/// When the first worker of a new model is added, it determines the policy for that model.
/// All subsequent workers of the same model use the established policy.
/// When the last worker of a model is removed, the policy mapping is cleaned up.
use super::{AgenticPolicy, CacheAwarePolicy, LoadBalancingPolicy, PolicyFactory, ShadowedPolicy};
use crate::{
    config::types::PolicyConfig,
    core::{Worker, WorkerRegistry, WorkerType},
    kv_index::PrefixMatchProvider,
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

    /// Prefill policy for PD mode (set once at startup, lock-free reads via OnceLock)
    prefill_policy: Arc<OnceLock<Arc<dyn LoadBalancingPolicy>>>,

    /// The prefill pool's shadow policy, when it has one: the prefill policy then is a
    /// [`ShadowedPolicy`] around the live one and this (set once at startup)
    shadow_prefill_policy: Arc<OnceLock<Arc<dyn LoadBalancingPolicy>>>,

    /// Decode policy for PD mode (set once at startup, lock-free reads via OnceLock)
    decode_policy: Arc<OnceLock<Arc<dyn LoadBalancingPolicy>>>,

    /// Encode policy for PD mode (set once at startup, lock-free reads via OnceLock)
    encode_policy: Arc<OnceLock<Arc<dyn LoadBalancingPolicy>>>,

    /// The KV event index, for cache-aware policies (set once at startup)
    kv_events: Arc<OnceLock<Arc<dyn PrefixMatchProvider>>>,
}

/// Drops `worker_url` from the trees of a policy that keeps them.
fn forget_worker(policy: &Arc<dyn LoadBalancingPolicy>, worker_url: &str) {
    let policy = policy.as_any();
    if let Some(cache_aware) = policy.downcast_ref::<CacheAwarePolicy>() {
        cache_aware.remove_worker_by_url(worker_url);
    } else if let Some(agentic) = policy.downcast_ref::<AgenticPolicy>() {
        agentic.remove_worker_by_url(worker_url);
    }
}

impl PolicyRegistry {
    /// Create a new PolicyRegistry with a default policy
    pub fn new(default_policy_config: PolicyConfig) -> Self {
        let default_policy = Self::create_policy_from_config(&default_policy_config);

        Self {
            model_policies: Arc::new(DashMap::new()),
            model_worker_counts: Arc::new(DashMap::new()),
            default_policy,
            prefill_policy: Arc::new(OnceLock::new()),
            shadow_prefill_policy: Arc::new(OnceLock::new()),
            decode_policy: Arc::new(OnceLock::new()),
            encode_policy: Arc::new(OnceLock::new()),
            kv_events: Arc::new(OnceLock::new()),
        }
    }

    /// Lets every cache-aware policy, the ones created later included, place requests by
    /// the KV event index.
    pub(crate) fn set_kv_events(&self, provider: Arc<dyn PrefixMatchProvider>) {
        let _ = self.kv_events.set(provider);
        for (_, policy) in self.pd_policies() {
            self.hand_kv_events(policy);
        }
        self.hand_kv_events(&self.default_policy);
        for entry in self.model_policies.iter() {
            self.hand_kv_events(entry.value());
        }
    }

    fn hand_kv_events(&self, policy: &Arc<dyn LoadBalancingPolicy>) {
        let Some(provider) = self.kv_events.get() else {
            return;
        };
        let policy = policy.as_any();
        if let Some(cache_aware) = policy.downcast_ref::<CacheAwarePolicy>() {
            cache_aware.set_kv_events(provider.clone());
        } else if let Some(agentic) = policy.downcast_ref::<AgenticPolicy>() {
            agentic.set_kv_events(provider.clone());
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
        self.hand_kv_events(&policy);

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
        PolicyFactory::create_by_name(policy_type).unwrap_or_else(|| {
            warn!("Unknown policy type '{}', using default", policy_type);
            Arc::clone(&self.default_policy)
        })
    }

    /// Create a policy from a PolicyConfig (delegates to PolicyFactory)
    fn create_policy_from_config(config: &PolicyConfig) -> Arc<dyn LoadBalancingPolicy> {
        PolicyFactory::create_from_config(config)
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
        self.hand_kv_events(&policy);
        // OnceLock::set returns Err if already set, which we ignore since
        // the policy should only be set once at startup
        let _ = self.prefill_policy.set(policy);
    }

    /// Set the prefill policy for PD mode with a shadow policy beside it: `shadow` is
    /// asked for its pick on every prefill selection and follows where `policy` sends
    /// the requests, but selects nothing (lock-free, set once at startup). It keeps
    /// state of its own, so it gets the KV event index, the workers of its trees and
    /// the loads as a pool's policy does.
    pub fn set_prefill_policy_with_shadow(
        &self,
        policy: Arc<dyn LoadBalancingPolicy>,
        shadow: Arc<dyn LoadBalancingPolicy>,
    ) {
        if self.prefill_policy.get().is_some() {
            return;
        }
        self.hand_kv_events(&shadow);
        let _ = self.shadow_prefill_policy.set(Arc::clone(&shadow));
        self.set_prefill_policy(Arc::new(ShadowedPolicy::new(policy, shadow)));
    }

    /// The prefill pool's shadow policy, if it has one (lock-free)
    pub fn get_shadow_prefill_policy(&self) -> Option<Arc<dyn LoadBalancingPolicy>> {
        self.shadow_prefill_policy.get().map(Arc::clone)
    }

    /// Set the decode policy for PD mode (lock-free, set once at startup)
    pub fn set_decode_policy(&self, policy: Arc<dyn LoadBalancingPolicy>) {
        self.hand_kv_events(&policy);
        // OnceLock::set returns Err if already set, which we ignore since
        // the policy should only be set once at startup
        let _ = self.decode_policy.set(policy);
    }

    /// Set the encode policy for PD mode (lock-free, set once at startup)
    pub fn set_encode_policy(&self, policy: Arc<dyn LoadBalancingPolicy>) {
        self.hand_kv_events(&policy);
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

    /// Each PD pool with the policy set for it: prefill, decode, then encode, and the
    /// prefill pool once more with its shadow policy, which keeps trees and loads of
    /// its own (lock-free)
    fn pd_policies(&self) -> impl Iterator<Item = (WorkerType, &Arc<dyn LoadBalancingPolicy>)> {
        let prefill = WorkerType::Prefill {
            bootstrap_port: None,
        };
        let shadow = self.shadow_prefill_policy.get();
        [prefill.clone(), WorkerType::Decode, WorkerType::Encode]
            .into_iter()
            .filter_map(|pool| {
                let policy = self.pd_slot(&pool)?.get()?;
                Some((pool, policy))
            })
            .chain(shadow.map(|shadow| (prefill, shadow)))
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
                if let Some(cache_aware) = policy.as_any().downcast_ref::<CacheAwarePolicy>() {
                    debug!(
                        "Initializing cache-aware policy with {} workers for model {}",
                        workers.len(),
                        model_id
                    );
                    cache_aware.init_workers(workers);
                }
            }
        }
    }

    /// Remove a worker from the trees of cache-aware and agentic policies.
    /// This should be called when a worker is being removed
    pub fn remove_worker_from_trees(&self, model_id: &str, worker_url: &str) {
        if let Some(policy) = self.get_policy(model_id) {
            forget_worker(&policy, worker_url);
        }
        // PD mode keeps separate prefill/decode policy instances with their own
        // trees. Skipping them leaves a removed worker as a live tenant, so the
        // next matching prefix routes to a worker that no longer exists.
        for (_, policy) in self.pd_policies() {
            forget_worker(policy, worker_url);
        }
    }

    /// Seeds each cache-aware PD policy with its pool's registered workers - lock-free.
    /// A pool whose policy is not set yet is skipped: the router factory sets the
    /// policies after registration starts, and seeds them then.
    pub fn init_pd_cache_aware_policies(&self, worker_registry: &WorkerRegistry) {
        for (pool, policy) in self.pd_policies() {
            let Some(cache_aware) = policy.as_any().downcast_ref::<CacheAwarePolicy>() else {
                continue;
            };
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
            cache_aware.init_workers(&workers);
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

    use crate::policies::CacheAwareConfig;

    #[derive(Debug)]
    struct NoHits;

    impl PrefixMatchProvider for NoHits {
        fn match_workers(&self, _tokens: &[u32], workers: &[Arc<dyn Worker>]) -> Vec<Option<u32>> {
            vec![None; workers.len()]
        }
    }

    #[tokio::test]
    async fn kv_events_reach_every_cache_aware_policy() {
        let cache_aware = || {
            let config = CacheAwareConfig {
                eviction_interval_secs: 0,
                ..Default::default()
            };
            Arc::new(CacheAwarePolicy::with_config(config))
        };
        let registry = PolicyRegistry::new(PolicyConfig::CacheAware {
            cache_threshold: 0.5,
            balance_abs_threshold: 32,
            balance_rel_threshold: 1.1,
            eviction_interval_secs: 0,
            max_tree_size: 100,
        });
        registry.set_prefill_policy(cache_aware());
        registry.set_kv_events(Arc::new(NoHits));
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

    /// The prefill pool's policy answers as the live one. The shadow beside it is kept
    /// as a pool's policy is: handed the KV event index, seeded with the pool's
    /// workers, told of the removed ones, given the loads.
    #[tokio::test]
    async fn a_shadow_prefill_policy_is_kept_as_a_pools_policy_is() {
        use crate::policies::{PowerOfTwoPolicy, RoundRobinPolicy};
        let config = CacheAwareConfig {
            eviction_interval_secs: 0,
            ..Default::default()
        };
        let shadow: Arc<dyn LoadBalancingPolicy> = Arc::new(CacheAwarePolicy::with_config(config));
        let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);
        assert!(registry.get_shadow_prefill_policy().is_none());
        registry.set_kv_events(Arc::new(NoHits));
        registry.set_prefill_policy_with_shadow(Arc::new(PowerOfTwoPolicy::new()), shadow.clone());

        let prefill = registry.get_prefill_policy();
        assert_eq!(prefill.name(), "power_of_two");
        assert!(!prefill.needs_request_text() && !prefill.wants_tokens());
        let kept = registry.get_shadow_prefill_policy().unwrap();
        assert!(Arc::ptr_eq(&kept, &shadow) && shadow.wants_tokens());

        let workers = WorkerRegistry::new();
        let worker = crate::core::BasicWorkerBuilder::new("http://p:8000").worker_type(
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        );
        let candidates: [Arc<dyn Worker>; 1] = [Arc::new(worker.build())];
        workers.register(candidates[0].clone());
        let info = super::super::SelectWorkerInfo {
            request_text: Some("a prompt"),
            ..Default::default()
        };
        let branch = || async { shadow.evaluate(&candidates, &info).await.1.branch };
        assert_eq!(branch().await, "no_tree");
        registry.init_pd_cache_aware_policies(&workers);
        assert_eq!(branch().await, "relocate");
        shadow.follow_selection(&candidates, &info, 0);
        assert_eq!(branch().await, "affinity");
        registry.remove_worker_from_trees("m", "http://p:8000");
        assert_eq!(branch().await, "relocate");

        // The loads reach the live policy through the pool's, and a shadow by itself.
        let loaded = registry.get_all_power_of_two_policies();
        assert!(loaded.len() == 1 && Arc::ptr_eq(&loaded[0], &prefill));
        let other = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let shadow: Arc<dyn LoadBalancingPolicy> = Arc::new(PowerOfTwoPolicy::new());
        other.set_prefill_policy_with_shadow(Arc::new(RoundRobinPolicy::new()), shadow.clone());
        let loaded = other.get_all_power_of_two_policies();
        assert!(loaded.len() == 1 && Arc::ptr_eq(&loaded[0], &shadow));

        // Without a shadow the pool's policy is the live policy itself: nothing stands
        // between the router and it.
        let plain = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let live: Arc<dyn LoadBalancingPolicy> = Arc::new(RoundRobinPolicy::new());
        plain.set_prefill_policy(live.clone());
        assert!(Arc::ptr_eq(&plain.get_prefill_policy(), &live));
        assert!(plain.get_shadow_prefill_policy().is_none());

        // Like the pool's policy, a shadow is set once.
        other.set_prefill_policy_with_shadow(Arc::new(RoundRobinPolicy::new()), kept);
        assert!(Arc::ptr_eq(
            &other.get_shadow_prefill_policy().unwrap(),
            &shadow
        ));
    }

    /// Every worker holds the whole prompt.
    #[derive(Debug)]
    struct AllHit;

    impl PrefixMatchProvider for AllHit {
        fn match_workers(&self, tokens: &[u32], workers: &[Arc<dyn Worker>]) -> Vec<Option<u32>> {
            vec![Some(tokens.len() as u32); workers.len()]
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
        registry.set_kv_events(Arc::new(AllHit));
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
