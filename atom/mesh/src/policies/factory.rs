//! Factory for creating load balancing policies

use std::{sync::Arc, time::Duration};

use super::{
    AffinityConfig, AgenticConfig, AgenticCost, AgenticPolicy, CacheAwareConfig, CacheAwarePolicy,
    DpStickyConfig, LoadBalancingPolicy, PowerOfTwoPolicy, PrefixHashConfig, PrefixHashPolicy,
    PreloadConfig, PullConfig, PullPolicy, RandomPolicy, RoundRobinPolicy, SessionAffinityPolicy,
    ShareCacheConfig, ShareCachePolicy, TierProfile,
};
use crate::config::PolicyConfig;

/// Factory for creating policy instances
pub struct PolicyFactory;

impl PolicyFactory {
    /// Create the policy of a PD prefill pool. As [`Self::create_from_config`],
    /// except that `dp_sticky` asks for the routing text to size prompts that
    /// come without tokens.
    pub fn create_prefill_from_config(config: &PolicyConfig) -> Arc<dyn LoadBalancingPolicy> {
        match config {
            PolicyConfig::DpSticky {
                request_token_equivalent,
                rebalance_factor,
                rebalance_slack,
            } => Arc::new(SessionAffinityPolicy::dp_sticky_prefill(DpStickyConfig {
                request_token_equivalent: *request_token_equivalent,
                rebalance_factor: *rebalance_factor,
                rebalance_slack: *rebalance_slack,
            })),
            other => Self::create_from_config(other),
        }
    }

    /// Create a policy from configuration
    pub fn create_from_config(config: &PolicyConfig) -> Arc<dyn LoadBalancingPolicy> {
        match config {
            PolicyConfig::Random => Arc::new(RandomPolicy::new()),
            PolicyConfig::RoundRobin => Arc::new(RoundRobinPolicy::new()),
            PolicyConfig::DpSticky { .. } => Arc::new(SessionAffinityPolicy::dp_sticky()),
            PolicyConfig::PowerOfTwo { .. } => Arc::new(PowerOfTwoPolicy::new()),
            PolicyConfig::CacheAware {
                cache_threshold,
                balance_abs_threshold,
                balance_rel_threshold,
                eviction_interval_secs,
                max_tree_size,
            } => {
                let config = CacheAwareConfig {
                    cache_threshold: *cache_threshold,
                    balance_abs_threshold: *balance_abs_threshold,
                    balance_rel_threshold: *balance_rel_threshold,
                    eviction_interval_secs: *eviction_interval_secs,
                    max_tree_size: *max_tree_size,
                };
                Arc::new(CacheAwarePolicy::with_config(config))
            }
            PolicyConfig::PrefixHash {
                prefix_token_count,
                load_factor,
            } => {
                let config = PrefixHashConfig {
                    prefix_token_count: *prefix_token_count,
                    load_factor: *load_factor,
                };
                Arc::new(PrefixHashPolicy::new(config))
            }
            PolicyConfig::Agentic {
                request_token_equivalent,
                eviction_interval_secs,
                max_tree_size,
            } => Arc::new(AgenticPolicy::new(AgenticConfig {
                cost: AgenticCost {
                    request_token_equivalent: *request_token_equivalent,
                },
                eviction_interval_secs: *eviction_interval_secs,
                max_tree_size: *max_tree_size,
            })),
            PolicyConfig::ShareCache {
                request_token_equivalent,
                store_chunk_tokens,
                store_min_load_tokens,
                backlog,
            } => Arc::new(ShareCachePolicy::new(ShareCacheConfig {
                request_token_equivalent: *request_token_equivalent,
                tier: TierProfile::mooncake_store(*store_chunk_tokens, *store_min_load_tokens),
                backlog: *backlog,
                ..ShareCacheConfig::default()
            })),
            PolicyConfig::Pull {
                queue_size,
                queue_timeout_ms,
                fallback_window_tokens,
                lanes,
                affinity,
            } => Arc::new(PullPolicy::new(PullConfig {
                queue_size: *queue_size,
                queue_timeout: Duration::from_millis(*queue_timeout_ms),
                fallback_window_tokens: *fallback_window_tokens,
                lanes: lanes.clone(),
                affinity: affinity.as_deref().map(|affinity| AffinityConfig {
                    load_cost_permille: (affinity.load_cost * 1000.0).round() as u64,
                    scan: affinity.scan,
                    max_wait: Duration::from_millis(affinity.max_wait_ms),
                    tier: TierProfile::mooncake_store(
                        affinity.store_chunk_tokens,
                        affinity.store_min_load_tokens,
                    ),
                    preload: affinity.preload.map(|preload| PreloadConfig {
                        min_tokens: preload.min_tokens,
                        requests: preload.requests,
                    }),
                    ..AffinityConfig::default()
                }),
            })),
        }
    }

    /// Create a policy by name (for dynamic loading)
    pub fn create_by_name(name: &str) -> Option<Arc<dyn LoadBalancingPolicy>> {
        match name.to_lowercase().as_str() {
            "random" => Some(Arc::new(RandomPolicy::new())),
            "round_robin" | "roundrobin" => Some(Arc::new(RoundRobinPolicy::new())),
            "dp_sticky" | "dpsticky" => Some(Arc::new(SessionAffinityPolicy::dp_sticky())),
            "power_of_two" | "poweroftwo" => Some(Arc::new(PowerOfTwoPolicy::new())),
            "cache_aware" | "cacheaware" => Some(Arc::new(CacheAwarePolicy::new())),
            "prefix_hash" | "prefixhash" => Some(Arc::new(PrefixHashPolicy::with_defaults())),
            "agentic" => Some(Arc::new(AgenticPolicy::default())),
            "share_cache" | "sharecache" => Some(Arc::new(ShareCachePolicy::default())),
            "pull" => Some(Arc::new(PullPolicy::default())),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_prefill_dp_sticky_asks_for_request_text() {
        let dp_sticky = PolicyConfig::dp_sticky();
        assert!(PolicyFactory::create_prefill_from_config(&dp_sticky).needs_request_text());
        assert!(!PolicyFactory::create_from_config(&dp_sticky).needs_request_text());
        let prefill = PolicyFactory::create_prefill_from_config(&PolicyConfig::RoundRobin);
        assert_eq!(prefill.name(), "round_robin");
        assert!(!prefill.needs_request_text());
    }

    #[tokio::test]
    async fn test_create_from_config() {
        let policy = PolicyFactory::create_from_config(&PolicyConfig::Random);
        assert_eq!(policy.name(), "random");

        let policy = PolicyFactory::create_from_config(&PolicyConfig::RoundRobin);
        assert_eq!(policy.name(), "round_robin");

        let policy = PolicyFactory::create_from_config(&PolicyConfig::dp_sticky());
        assert_eq!(policy.name(), "dp_sticky");

        let policy = PolicyFactory::create_from_config(&PolicyConfig::PowerOfTwo {
            load_check_interval_secs: 60,
        });
        assert_eq!(policy.name(), "power_of_two");

        let policy = PolicyFactory::create_from_config(&PolicyConfig::CacheAware {
            cache_threshold: 0.7,
            balance_abs_threshold: 10,
            balance_rel_threshold: 1.5,
            eviction_interval_secs: 30,
            max_tree_size: 1000,
        });
        assert_eq!(policy.name(), "cache_aware");
    }

    #[tokio::test]
    async fn test_create_by_name() {
        assert!(PolicyFactory::create_by_name("random").is_some());
        assert!(PolicyFactory::create_by_name("RANDOM").is_some());
        assert!(PolicyFactory::create_by_name("round_robin").is_some());
        assert!(PolicyFactory::create_by_name("RoundRobin").is_some());
        assert!(PolicyFactory::create_by_name("dp_sticky").is_some());
        assert!(PolicyFactory::create_by_name("DpSticky").is_some());
        assert!(PolicyFactory::create_by_name("power_of_two").is_some());
        assert!(PolicyFactory::create_by_name("PowerOfTwo").is_some());
        assert!(PolicyFactory::create_by_name("cache_aware").is_some());
        assert!(PolicyFactory::create_by_name("CacheAware").is_some());
        assert!(PolicyFactory::create_by_name("unknown").is_none());
    }

    #[tokio::test]
    async fn test_create_prefix_hash_from_config() {
        let policy = PolicyFactory::create_from_config(&PolicyConfig::PrefixHash {
            prefix_token_count: 128,
            load_factor: 1.5,
        });
        assert_eq!(policy.name(), "prefix_hash");
    }

    #[tokio::test]
    async fn test_create_by_name_prefix_hash() {
        let p1 = PolicyFactory::create_by_name("prefix_hash");
        assert!(p1.is_some());
        assert_eq!(p1.unwrap().name(), "prefix_hash");

        let p2 = PolicyFactory::create_by_name("PrefixHash");
        assert!(p2.is_some());
        assert_eq!(p2.unwrap().name(), "prefix_hash");
    }

    #[tokio::test]
    async fn test_create_by_name_returns_none_for_empty() {
        assert!(PolicyFactory::create_by_name("").is_none());
    }

    #[tokio::test]
    async fn test_all_configs_produce_named_policies() {
        let configs = vec![
            ("random", PolicyConfig::Random),
            ("round_robin", PolicyConfig::RoundRobin),
            ("dp_sticky", PolicyConfig::dp_sticky()),
            (
                "power_of_two",
                PolicyConfig::PowerOfTwo {
                    load_check_interval_secs: 10,
                },
            ),
            (
                "cache_aware",
                PolicyConfig::CacheAware {
                    cache_threshold: 0.5,
                    balance_abs_threshold: 5,
                    balance_rel_threshold: 1.2,
                    eviction_interval_secs: 60,
                    max_tree_size: 500,
                },
            ),
            (
                "prefix_hash",
                PolicyConfig::PrefixHash {
                    prefix_token_count: 256,
                    load_factor: 1.25,
                },
            ),
            (
                "agentic",
                PolicyConfig::Agentic {
                    request_token_equivalent: 512,
                    eviction_interval_secs: 60,
                    max_tree_size: 500,
                },
            ),
        ];

        for (expected_name, config) in configs {
            let policy = PolicyFactory::create_from_config(&config);
            assert_eq!(
                policy.name(),
                expected_name,
                "Config {:?} should produce policy named '{}'",
                config,
                expected_name
            );
        }
    }

    #[tokio::test]
    async fn test_create_by_name_case_insensitive() {
        // All supported names in various cases
        let cases = vec![
            ("random", "random"),
            ("RANDOM", "random"),
            ("Random", "random"),
            ("round_robin", "round_robin"),
            ("roundrobin", "round_robin"),
            ("dp_sticky", "dp_sticky"),
            ("dpsticky", "dp_sticky"),
            ("power_of_two", "power_of_two"),
            ("poweroftwo", "power_of_two"),
            ("cache_aware", "cache_aware"),
            ("cacheaware", "cache_aware"),
            ("prefix_hash", "prefix_hash"),
            ("prefixhash", "prefix_hash"),
            ("agentic", "agentic"),
            ("Agentic", "agentic"),
            ("share_cache", "share_cache"),
            ("ShareCache", "share_cache"),
            ("pull", "pull"),
        ];

        for (input, expected_name) in cases {
            let policy = PolicyFactory::create_by_name(input);
            assert!(
                policy.is_some(),
                "create_by_name('{}') should return Some",
                input
            );
            assert_eq!(
                policy.unwrap().name(),
                expected_name,
                "create_by_name('{}') should produce '{}'",
                input,
                expected_name
            );
        }
    }
}
