//! Factory for creating load balancing policies

use std::sync::Arc;

use super::{
    session_affinity::SessionAffinityScope, AgenticConfig, AgenticCost, AgenticPolicy,
    CacheAwareConfig, CacheAwarePolicy, DpStickyConfig, DpStickyMigration, LeastLoadPolicy,
    LoadBalancingPolicy, PowerOfTwoPolicy, PrefixHashConfig, PrefixHashPolicy, RandomPolicy,
    RoundRobinPolicy, SessionAffinityPolicy,
};
use crate::config::{PolicyConfig, SessionSettings};

/// Factory for creating policy instances
pub struct PolicyFactory;

impl PolicyFactory {
    /// Create a policy from configuration. A `dp_sticky` gets its own session
    /// table, using `affinity` and reporting `scope`, so pools do not share
    /// bindings; any other policy gets one only when `affinity` lists `scope`'s
    /// pool. In the prefill scope `dp_sticky` places new sessions by prefill
    /// load and asks for the routing text to size prompts that come without
    /// tokens.
    pub(crate) fn create_from_config(
        config: &PolicyConfig,
        affinity: &SessionSettings,
        scope: SessionAffinityScope,
    ) -> Arc<dyn LoadBalancingPolicy> {
        let bare: Arc<dyn LoadBalancingPolicy> = match config {
            PolicyConfig::Random => Arc::new(RandomPolicy::new()),
            PolicyConfig::RoundRobin => Arc::new(RoundRobinPolicy::new()),
            PolicyConfig::DpSticky {
                request_token_equivalent,
                rebalance_factor,
                rebalance_slack,
                ..
            } => {
                let affinity = affinity.clone();
                if scope == SessionAffinityScope::Prefill {
                    return Arc::new(SessionAffinityPolicy::dp_sticky_prefill_with(
                        affinity,
                        DpStickyConfig {
                            request_token_equivalent: *request_token_equivalent,
                            rebalance_factor: *rebalance_factor,
                            rebalance_slack: *rebalance_slack,
                        },
                    ));
                }
                // Migration is a decode/regular pool setting: an encode pool
                // that inherits the main policy keeps its bindings.
                let migration = match scope {
                    SessionAffinityScope::Decode | SessionAffinityScope::Regular => {
                        config.dp_sticky_migration()
                    }
                    _ => None,
                };
                return Arc::new(SessionAffinityPolicy::dp_sticky_scoped(
                    affinity, scope, migration,
                ));
            }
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
            PolicyConfig::LeastLoad {
                request_token_equivalent,
                order,
            } => Arc::new(LeastLoadPolicy::with_order(
                *request_token_equivalent,
                *order,
            )),
        };
        // Soft mode moves a session only under cache_aware, which balances load.
        let moves_sessions = matches!(config, PolicyConfig::CacheAware { .. });
        Self::wrap(affinity, bare, scope, moves_sessions)
    }

    /// The session table around `bare` when `affinity` lists `scope`'s pool.
    /// Soft mode moves a session only when `moves_sessions`.
    fn wrap(
        affinity: &SessionSettings,
        bare: Arc<dyn LoadBalancingPolicy>,
        scope: SessionAffinityScope,
        moves_sessions: bool,
    ) -> Arc<dyn LoadBalancingPolicy> {
        if !scope.pool().is_some_and(|pool| affinity.wraps(pool)) {
            return bare;
        }
        Arc::new(SessionAffinityPolicy::around_scoped(
            affinity.clone(),
            bare,
            scope,
            moves_sessions,
        ))
    }

    /// Create a policy by name (for dynamic loading), a `dp_sticky` with its
    /// own `affinity` table in the regular scope and `migration`: the main
    /// policy's `dp_sticky` migration, None when the main policy is not
    /// `dp_sticky` or has no migrate gap. Any other policy gets the table
    /// [`Self::create_from_config`] adds in the regular pool.
    pub(crate) fn create_by_name(
        name: &str,
        affinity: &SessionSettings,
        migration: Option<DpStickyMigration>,
    ) -> Option<Arc<dyn LoadBalancingPolicy>> {
        let name = name.to_lowercase();
        let bare: Arc<dyn LoadBalancingPolicy> = match name.as_str() {
            "random" => Arc::new(RandomPolicy::new()),
            "round_robin" | "roundrobin" => Arc::new(RoundRobinPolicy::new()),
            "dp_sticky" | "dpsticky" => {
                return Some(Arc::new(SessionAffinityPolicy::dp_sticky_scoped(
                    affinity.clone(),
                    SessionAffinityScope::Regular,
                    migration,
                )))
            }
            "power_of_two" | "poweroftwo" => Arc::new(PowerOfTwoPolicy::new()),
            "cache_aware" | "cacheaware" => Arc::new(CacheAwarePolicy::new()),
            "prefix_hash" | "prefixhash" => Arc::new(PrefixHashPolicy::with_defaults()),
            "agentic" => Arc::new(AgenticPolicy::default()),
            // No least_load: it places PD decode only (`config::policy_pools`), and the
            // worker-label path refuses it before reaching here.
            _ => return None,
        };
        let moves_sessions = matches!(name.as_str(), "cache_aware" | "cacheaware");
        Some(Self::wrap(
            affinity,
            bare,
            SessionAffinityScope::Regular,
            moves_sessions,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{SessionAffinityConfig, SessionAffinityPool};

    fn create(config: &PolicyConfig) -> Arc<dyn LoadBalancingPolicy> {
        PolicyFactory::create_from_config(
            config,
            &SessionSettings::default(),
            SessionAffinityScope::Regular,
        )
    }

    fn by_name(name: &str) -> Option<Arc<dyn LoadBalancingPolicy>> {
        PolicyFactory::create_by_name(name, &SessionSettings::default(), None)
    }

    #[test]
    fn dp_sticky_asks_for_request_text_only_where_it_can_move_sessions() {
        let dp_sticky = PolicyConfig::dp_sticky();
        let affinity = SessionSettings::default();
        let scoped = |config, scope| PolicyFactory::create_from_config(config, &affinity, scope);
        assert!(scoped(&dp_sticky, SessionAffinityScope::Prefill).needs_request_text());
        assert!(!create(&dp_sticky).needs_request_text());
        let mut gap = PolicyConfig::dp_sticky();
        if let PolicyConfig::DpSticky { migrate_gap, .. } = &mut gap {
            *migrate_gap = Some(4);
        }
        // The gap applies to decode and regular pools only, never to encode.
        assert!(scoped(&gap, SessionAffinityScope::Regular).needs_request_text());
        assert!(scoped(&gap, SessionAffinityScope::Decode).needs_request_text());
        assert!(!scoped(&gap, SessionAffinityScope::Encode).needs_request_text());
        let prefill = scoped(&PolicyConfig::RoundRobin, SessionAffinityScope::Prefill);
        assert_eq!(prefill.name(), "round_robin");
        assert!(!prefill.needs_request_text());
    }

    /// A two-rank pool, and whether a session with a 3,000-token prompt on
    /// rank 0 stays there while rank 0 carries 4 in-flight requests more than
    /// rank 1.
    async fn stays_four_above(policy: &Arc<dyn LoadBalancingPolicy>) -> bool {
        use crate::core::{DPAwareWorkerBuilder, Worker};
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
        assert_eq!(policy.select_worker(&ranks, &info).await, Some(0));
        (0..4).for_each(|_| ranks[0].increment_load());
        policy.select_worker(&ranks, &info).await == Some(0)
    }

    #[tokio::test]
    async fn dp_sticky_takes_the_migrate_prefix_tokens_where_it_takes_the_gap() {
        let affinity = SessionSettings::default();
        let mut gap = PolicyConfig::dp_sticky();
        if let PolicyConfig::DpSticky { migrate_gap, .. } = &mut gap {
            *migrate_gap = Some(2);
        }
        let mut weighed = gap.clone();
        if let PolicyConfig::DpSticky {
            migrate_prefix_tokens,
            ..
        } = &mut weighed
        {
            *migrate_prefix_tokens = std::num::NonZeroU32::new(1_000);
        }
        // Four above is past the gap of 2 and within the 5 that 3,000 cached
        // tokens make.
        for scope in [SessionAffinityScope::Regular, SessionAffinityScope::Decode] {
            let plain = PolicyFactory::create_from_config(&gap, &affinity, scope);
            assert!(!stays_four_above(&plain).await, "{scope:?}");
            let policy = PolicyFactory::create_from_config(&weighed, &affinity, scope);
            assert!(stays_four_above(&policy).await, "{scope:?}");
        }
        let labelled = |config: &PolicyConfig| {
            PolicyFactory::create_by_name("dp_sticky", &affinity, config.dp_sticky_migration())
                .unwrap()
        };
        assert!(!stays_four_above(&labelled(&gap)).await);
        assert!(stays_four_above(&labelled(&weighed)).await);
    }

    #[tokio::test]
    async fn test_create_from_config() {
        let policy = create(&PolicyConfig::Random);
        assert_eq!(policy.name(), "random");

        let policy = create(&PolicyConfig::RoundRobin);
        assert_eq!(policy.name(), "round_robin");

        let policy = create(&PolicyConfig::dp_sticky());
        assert_eq!(policy.name(), "dp_sticky");

        let policy = create(&PolicyConfig::PowerOfTwo {
            load_check_interval_secs: 60,
        });
        assert_eq!(policy.name(), "power_of_two");

        let policy = create(&PolicyConfig::CacheAware {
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
        assert!(by_name("random").is_some());
        assert!(by_name("RANDOM").is_some());
        assert!(by_name("round_robin").is_some());
        assert!(by_name("RoundRobin").is_some());
        assert!(by_name("dp_sticky").is_some());
        assert!(by_name("DpSticky").is_some());
        assert!(by_name("power_of_two").is_some());
        assert!(by_name("PowerOfTwo").is_some());
        assert!(by_name("cache_aware").is_some());
        assert!(by_name("CacheAware").is_some());
        assert!(by_name("least_load").is_none());
        assert!(by_name("unknown").is_none());
    }

    #[tokio::test]
    async fn test_create_prefix_hash_from_config() {
        let policy = create(&PolicyConfig::PrefixHash {
            prefix_token_count: 128,
            load_factor: 1.5,
        });
        assert_eq!(policy.name(), "prefix_hash");
    }

    #[tokio::test]
    async fn test_create_by_name_prefix_hash() {
        let p1 = by_name("prefix_hash");
        assert!(p1.is_some());
        assert_eq!(p1.unwrap().name(), "prefix_hash");

        let p2 = by_name("PrefixHash");
        assert!(p2.is_some());
        assert_eq!(p2.unwrap().name(), "prefix_hash");
    }

    #[tokio::test]
    async fn test_create_by_name_returns_none_for_empty() {
        assert!(by_name("").is_none());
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
            (
                "least_load",
                PolicyConfig::LeastLoad {
                    request_token_equivalent: 512,
                    order: Default::default(),
                },
            ),
        ];

        for (expected_name, config) in configs {
            let policy = create(&config);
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
        ];

        for (input, expected_name) in cases {
            let policy = by_name(input);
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

    #[tokio::test]
    async fn affinity_off_leaves_policies_bare_and_dp_sticky_on_x_session_id_only() {
        let off = SessionAffinityConfig {
            session_id_headers: Vec::new(),
            parent_mode: crate::config::SessionParentMode::Group,
            pools: vec![SessionAffinityPool::Regular],
            ..Default::default()
        }
        .settings();
        let random = PolicyFactory::create_from_config(
            &PolicyConfig::Random,
            &off,
            SessionAffinityScope::Regular,
        );
        assert!(random.as_any().downcast_ref::<RandomPolicy>().is_some());
        let named = PolicyFactory::create_by_name("round_robin", &off, None).unwrap();
        assert!(named.as_any().downcast_ref::<RoundRobinPolicy>().is_some());

        let dp_sticky = PolicyFactory::create_from_config(
            &PolicyConfig::dp_sticky(),
            &off,
            SessionAffinityScope::Regular,
        );
        let workers: Vec<Arc<dyn crate::core::Worker>> = ["http://w1:8000", "http://w2:8000"]
            .into_iter()
            .map(|url| {
                Arc::new(crate::core::BasicWorkerBuilder::new(url).build())
                    as Arc<dyn crate::core::Worker>
            })
            .collect();
        // Children of one parent do not share a binding: parent groups are off too.
        for (header, session, branch) in [
            ("x-session-id", "session-1", "new"),
            ("x-session-affinity", "session-2", "no_session"),
            ("x-session-id", "session-3", "new"),
        ] {
            let mut headers = http::HeaderMap::new();
            headers.insert(header, session.parse().unwrap());
            headers.insert("x-dynamo-parent-session-id", "root".parse().unwrap());
            let info = crate::policies::SelectWorkerInfo {
                headers: Some(&headers),
                ..Default::default()
            };
            let (_, decision) = dp_sticky.select_with_decision(&workers, &info).await;
            assert_eq!(decision.branch, branch, "{header}");
        }
    }

    #[test]
    fn other_policies_get_the_table_only_in_listed_pools() {
        let wrapped = |policy: &Arc<dyn LoadBalancingPolicy>| {
            policy
                .as_any()
                .downcast_ref::<SessionAffinityPolicy>()
                .is_some()
        };
        let prefill_only = SessionAffinityConfig {
            pools: vec![SessionAffinityPool::Prefill],
            ..SessionAffinityConfig::default()
        }
        .settings();
        for (affinity, scope, expected) in [
            (
                SessionSettings::default(),
                SessionAffinityScope::Regular,
                false,
            ),
            (prefill_only.clone(), SessionAffinityScope::Prefill, true),
            (prefill_only.clone(), SessionAffinityScope::Decode, false),
            (prefill_only.clone(), SessionAffinityScope::Encode, false),
            (prefill_only, SessionAffinityScope::Regular, false),
        ] {
            let policy = PolicyFactory::create_from_config(&PolicyConfig::Random, &affinity, scope);
            assert_eq!(wrapped(&policy), expected, "{scope:?}");
            // dp_sticky always pins sessions.
            let dp_sticky =
                PolicyFactory::create_from_config(&PolicyConfig::dp_sticky(), &affinity, scope);
            assert!(wrapped(&dp_sticky), "{scope:?}");
        }
        let named = by_name("random").unwrap();
        assert!(!wrapped(&named));
    }

    #[test]
    fn each_pool_table_keeps_its_scope() {
        let affinity = SessionAffinityConfig {
            pools: vec![SessionAffinityPool::Prefill, SessionAffinityPool::Decode],
            ..SessionAffinityConfig::default()
        }
        .settings();
        for (scope, label) in [
            (SessionAffinityScope::Prefill, "prefill"),
            (SessionAffinityScope::Decode, "decode"),
            (SessionAffinityScope::Encode, "encode"),
        ] {
            let policy =
                PolicyFactory::create_from_config(&PolicyConfig::dp_sticky(), &affinity, scope);
            let dp_sticky = policy
                .as_any()
                .downcast_ref::<SessionAffinityPolicy>()
                .unwrap();
            assert_eq!(dp_sticky.scope_label(), label);

            if scope == SessionAffinityScope::Encode {
                continue;
            }
            let policy = PolicyFactory::create_from_config(&PolicyConfig::Random, &affinity, scope);
            let wrapped = policy
                .as_any()
                .downcast_ref::<SessionAffinityPolicy>()
                .unwrap();
            assert_eq!(wrapped.scope_label(), label);
        }
    }

    /// Whether a session's second turn through `policy` left its first turn's
    /// worker, and the second turn's branch. The first turn goes to worker 0,
    /// as worker 1 is busier; the second comes with the first's worker over
    /// cache_aware's balance thresholds.
    async fn overloaded_second_turn(policy: &Arc<dyn LoadBalancingPolicy>) -> (bool, &'static str) {
        let workers: Vec<Arc<dyn crate::core::Worker>> = ["http://w1:8000", "http://w2:8000"]
            .into_iter()
            .map(|url| {
                Arc::new(crate::core::BasicWorkerBuilder::new(url).build())
                    as Arc<dyn crate::core::Worker>
            })
            .collect();
        policy.init_workers(&workers);
        let mut headers = http::HeaderMap::new();
        headers.insert("x-session-id", "session-1".parse().unwrap());
        let info = crate::policies::SelectWorkerInfo {
            request_text: Some("a session prompt"),
            headers: Some(&headers),
            ..Default::default()
        };
        workers[1].increment_load();
        let first = policy.select_worker(&workers, &info).await.unwrap();
        for _ in 0..50 {
            workers[first].increment_load();
        }
        let (second, decision) = policy.select_with_decision(&workers, &info).await;
        (second != Some(first), decision.branch)
    }

    /// Soft mode moves an overloaded session only under cache_aware, built from
    /// config or by name; any other policy keeps the binding. Both factory
    /// paths wrap a policy in the listed regular pool.
    #[tokio::test]
    async fn soft_mode_moves_sessions_only_under_cache_aware_from_either_factory_path() {
        let soft = SessionAffinityConfig {
            mode: crate::config::SessionAffinityMode::Soft,
            pools: vec![SessionAffinityPool::Regular],
            ..SessionAffinityConfig::default()
        }
        .settings();
        let cache_aware = PolicyConfig::CacheAware {
            cache_threshold: 0.5,
            balance_abs_threshold: 32,
            balance_rel_threshold: 1.1,
            eviction_interval_secs: 0,
            max_tree_size: 1000,
        };
        let from_config = |config: &PolicyConfig| {
            PolicyFactory::create_from_config(config, &soft, SessionAffinityScope::Regular)
        };
        let by_name = |name: &str| PolicyFactory::create_by_name(name, &soft, None).unwrap();
        for (path, policy, expected) in [
            ("config", from_config(&cache_aware), (true, "imbalanced")),
            ("name", by_name("cache_aware"), (true, "imbalanced")),
            (
                "config",
                from_config(&PolicyConfig::RoundRobin),
                (false, "hit"),
            ),
            ("name", by_name("round_robin"), (false, "hit")),
        ] {
            let name = policy.name();
            let wrapped = policy.as_any().downcast_ref::<SessionAffinityPolicy>();
            assert!(wrapped.is_some(), "{name} by {path}");
            let moved = overloaded_second_turn(&policy).await;
            assert_eq!(moved, expected, "{name} by {path}");
        }
    }
}
