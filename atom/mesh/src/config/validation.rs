use super::*;
use crate::core::{ConnectionMode, WorkerType};

/// Configuration validator
pub(crate) struct ConfigValidator;

#[cfg(test)]
mod moriio_tests {
    use super::*;

    #[test]
    fn moriio_write_requires_complete_static_peers_and_keeps_decode_dp_local() {
        let peer = |url: &str, port, dp| VllmMoriioPeer {
            url: url.into(),
            host: "127.0.0.1".into(),
            handshake_port: port,
            notify_port: port + 100,
            tp_size: 1,
            dp_size: dp,
            ..Default::default()
        };
        let valid = RouterConfig {
            backend: BackendType::Vllm,
            vllm_kv_connector: VllmKvConnector::MoriioWrite,
            vllm_moriio_peers: vec![
                peer("http://p:8000", 6300, 1),
                peer("http://d:8000", 6400, 4),
            ],
            mode: RoutingMode::PrefillDecode {
                prefill_urls: vec![("http://p:8000".into(), None)],
                decode_urls: vec!["http://d:8000".into()],
                prefill_policy: None,
                decode_policy: None,
                encode: Default::default(),
            },
            ..Default::default()
        };
        assert!(ConfigValidator::validate_compatibility(&valid).is_ok());
        let mut missing = valid.clone();
        missing.vllm_moriio_peers.pop();
        assert!(ConfigValidator::validate_compatibility(&missing).is_err());
        // Prefill DP>1 and different (divisible) P/D TP sizes are addressable but
        // not yet validated on hardware: refused until a run covers them.
        for peer_change in ["prefill-dp", "tp-fan-out", "tp-fan-in"] {
            let mut pending = valid.clone();
            match peer_change {
                "prefill-dp" => pending.vllm_moriio_peers[0].dp_size = 4,
                "tp-fan-out" => pending.vllm_moriio_peers[1].tp_size = 8,
                _ => pending.vllm_moriio_peers[0].tp_size = 4,
            }
            let error = ConfigValidator::validate_compatibility(&pending).unwrap_err();
            assert!(
                error.to_string().contains("not yet validated on hardware"),
                "{peer_change}: {error}"
            );
        }
        for peer_change in [
            "zero-port",
            "unknown-url",
            "tp-indivisible",
            "port-overflow",
            "duplicate-url",
        ] {
            let mut bad = valid.clone();
            match peer_change {
                "zero-port" => bad.vllm_moriio_peers[1].notify_port = 0,
                "unknown-url" => bad.vllm_moriio_peers[1].url = "http://other:8000".into(),
                "tp-indivisible" => {
                    bad.vllm_moriio_peers[0].tp_size = 2;
                    bad.vllm_moriio_peers[1].tp_size = 3;
                }
                "duplicate-url" => {
                    bad.vllm_moriio_peers[1].url = "http://p:8000".into();
                }
                _ => bad.vllm_moriio_peers[1].notify_port = u16::MAX,
            }
            assert!(
                ConfigValidator::validate_compatibility(&bad).is_err(),
                "{peer_change}"
            );
        }
        assert_eq!(
            "moriio-write".parse::<VllmKvConnector>().unwrap(),
            VllmKvConnector::MoriioWrite
        );
    }

    fn spanning_config(connector: VllmKvConnector, peers: Vec<VllmMoriioPeer>) -> RouterConfig {
        RouterConfig {
            backend: BackendType::Vllm,
            vllm_kv_connector: connector,
            vllm_moriio_peers: peers,
            mode: RoutingMode::PrefillDecode {
                prefill_urls: vec![("http://p:8000".into(), None)],
                decode_urls: vec!["http://d:8000".into()],
                prefill_policy: None,
                decode_policy: None,
                encode: Default::default(),
            },
            ..Default::default()
        }
    }

    fn node(
        url: &str,
        host: &str,
        tp: usize,
        dp: usize,
        local: usize,
        start: usize,
    ) -> VllmMoriioPeer {
        VllmMoriioPeer {
            url: url.into(),
            host: host.into(),
            handshake_port: 26000,
            notify_port: 27000,
            tp_size: tp,
            dp_size: dp,
            dp_size_local: Some(local),
            dp_start_rank: Some(start),
            pp_size: None,
        }
    }

    #[test]
    fn moriio_write_refuses_prefill_dep4_and_decode_dep8_over_two_nodes_until_validated() {
        let config = spanning_config(
            VllmKvConnector::MoriioWrite,
            vec![
                node("http://p:8000", "n1", 1, 4, 4, 0),
                node("http://d:8000", "n2", 1, 8, 4, 0),
                node("http://d:8000", "n3", 1, 8, 4, 4),
            ],
        );
        // Well formed, but not yet run on hardware.
        let error = ConfigValidator::validate_compatibility(&config).unwrap_err();
        assert!(
            error.to_string().contains("not yet validated on hardware"),
            "{error}"
        );
        // A decode node with its own base port (one port pair per node) is rejected.
        let mut bad = config.clone();
        bad.vllm_moriio_peers[2].handshake_port = 26008;
        let error = ConfigValidator::validate_compatibility(&bad).unwrap_err();
        assert!(error.to_string().contains("same tp_size"), "{error}");
        // A missing node leaves ranks 4..8 undescribed.
        let mut bad = config;
        bad.vllm_moriio_peers.pop();
        assert!(ConfigValidator::validate_compatibility(&bad).is_err());
    }

    #[test]
    fn moriio_read_peers_are_optional_but_checked_when_given() {
        let read = |peers| spanning_config(VllmKvConnector::MoriioRead, peers);
        assert!(ConfigValidator::validate_compatibility(&read(vec![])).is_ok());
        // P TP1 -> D DEP4 on one node is valid, as on #3593.
        assert!(ConfigValidator::validate_compatibility(&read(vec![
            node("http://p:8000", "n1", 1, 1, 1, 0),
            node("http://d:8000", "n2", 1, 4, 4, 0),
        ]))
        .is_ok());
        // P DEP4 (TP1) -> D TP8 and P TP4 -> D DEP4 are well formed but not yet
        // validated on hardware: refused until a run covers them.
        for (p, d) in [
            (
                node("http://p:8000", "n1", 1, 4, 4, 0),
                node("http://d:8000", "n2", 8, 1, 1, 0),
            ),
            (
                node("http://p:8000", "n1", 4, 1, 1, 0),
                node("http://d:8000", "n2", 1, 4, 4, 0),
            ),
        ] {
            let error = ConfigValidator::validate_compatibility(&read(vec![p, d])).unwrap_err();
            assert!(
                error.to_string().contains("not yet validated on hardware"),
                "{error}"
            );
        }
        // Partial metadata, a spanning READ prefill pool and indivisible TP fail.
        let partial = read(vec![node("http://p:8000", "n1", 1, 1, 1, 0)]);
        assert!(ConfigValidator::validate_compatibility(&partial).is_err());
        let spanning = read(vec![
            node("http://p:8000", "n1", 1, 8, 4, 0),
            node("http://p:8000", "n2", 1, 8, 4, 4),
            node("http://d:8000", "n3", 1, 1, 1, 0),
        ]);
        let error = ConfigValidator::validate_compatibility(&spanning).unwrap_err();
        assert!(error.to_string().contains("spans nodes"), "{error}");
        let indivisible = read(vec![
            node("http://p:8000", "n1", 3, 1, 1, 0),
            node("http://d:8000", "n2", 4, 1, 1, 0),
        ]);
        let error = ConfigValidator::validate_compatibility(&indivisible).unwrap_err();
        assert!(
            error.to_string().contains("multiple of the other"),
            "{error}"
        );
        // Mooncake still rejects MoRI peers.
        let mut mooncake = read(vec![]);
        mooncake.vllm_kv_connector = VllmKvConnector::Mooncake;
        mooncake.vllm_moriio_peers = vec![node("http://p:8000", "n1", 1, 1, 1, 0)];
        assert!(ConfigValidator::validate_compatibility(&mooncake).is_err());
    }

    #[test]
    fn moriio_rejects_per_rank_external_lb_servers() {
        // Two per-rank prefill servers, each claiming one rank of a DP2 pool.
        let mut config = spanning_config(
            VllmKvConnector::MoriioWrite,
            vec![
                node("http://p:8000", "n1", 1, 2, 1, 0),
                node("http://p2:8000", "n1", 1, 2, 1, 1),
                node("http://d:8000", "n2", 1, 1, 1, 0),
            ],
        );
        if let RoutingMode::PrefillDecode { prefill_urls, .. } = &mut config.mode {
            prefill_urls.push(("http://p2:8000".into(), None));
        }
        let error = ConfigValidator::validate_compatibility(&config).unwrap_err();
        assert!(
            error.to_string().contains("external DP load balancing"),
            "{error}"
        );
    }

    #[test]
    fn moriio_requires_native_http_static_pd_without_bootstrap() {
        let valid = RouterConfig {
            backend: BackendType::Vllm,
            vllm_kv_connector: VllmKvConnector::MoriioRead,
            mode: RoutingMode::PrefillDecode {
                prefill_urls: vec![("http://p:8000".into(), None)],
                decode_urls: vec!["http://d:8000".into()],
                prefill_policy: None,
                decode_policy: None,
                encode: Default::default(),
            },
            ..Default::default()
        };
        assert!(ConfigValidator::validate_compatibility(&valid).is_ok());
        let mut invalid = valid.clone();
        invalid.backend = BackendType::Atom;
        assert!(ConfigValidator::validate_compatibility(&invalid).is_err());
        let mut invalid = valid.clone();
        invalid.dp_aware = true;
        assert!(ConfigValidator::validate_compatibility(&invalid).is_err());
        let mut invalid = valid.clone();
        invalid.connection_mode = ConnectionMode::Grpc { port: None };
        assert!(ConfigValidator::validate_compatibility(&invalid).is_err());
        let mut invalid = valid.clone();
        if let RoutingMode::PrefillDecode {
            ref mut prefill_urls,
            ..
        } = invalid.mode
        {
            prefill_urls[0].1 = Some(9000);
        }
        assert!(ConfigValidator::validate_compatibility(&invalid).is_err());
        let mut invalid = valid;
        if let RoutingMode::PrefillDecode {
            ref mut decode_urls,
            ..
        } = invalid.mode
        {
            decode_urls.clear();
        }
        assert!(ConfigValidator::validate_compatibility(&invalid).is_err());
        assert_eq!(
            RouterConfig::default().vllm_kv_connector,
            VllmKvConnector::Mooncake
        );
    }
}

/// The MoRI-IO topologies the router can address but that have not run against
/// vLLM's MoRIIOConnector yet: a prefill DP pool, a DP pool spanning nodes, and
/// different P/D TP sizes. Each stays refused until a hardware run covers it; the
/// addressing for them (`config::moriio_peers`, the adapters) is in place.
fn moriio_unvalidated_topology(
    pools: &std::collections::HashMap<String, std::sync::Arc<moriio_peers::MoriioPeerPool>>,
    prefill: &std::collections::HashSet<&str>,
    decode: &std::collections::HashSet<&str>,
) -> Option<String> {
    const PENDING: &str = "is not yet validated on hardware with vLLM's MoRIIOConnector, so the \
                           router refuses it until a run covers it";
    let mut urls: Vec<&str> = prefill.iter().chain(decode).copied().collect();
    urls.sort_unstable();
    if let Some(pool) = urls
        .iter()
        .map(|url| &pools[*url])
        .find(|pool| pool.multi_node())
    {
        return Some(format!(
            "MoRI-IO with a DP pool spanning nodes ({}: {} nodes) {PENDING}",
            pool.url,
            pool.hosts.len()
        ));
    }
    let mut prefill: Vec<&str> = prefill.iter().copied().collect();
    prefill.sort_unstable();
    if let Some(pool) = prefill
        .iter()
        .map(|url| &pools[*url])
        .find(|pool| pool.dp_size > 1)
    {
        return Some(format!(
            "MoRI-IO with a prefill DP pool ({}: DP {}) {PENDING}",
            pool.url, pool.dp_size
        ));
    }
    let mut decode: Vec<&str> = decode.iter().copied().collect();
    decode.sort_unstable();
    for p in prefill.iter().map(|url| &pools[*url]) {
        if let Some(d) = decode
            .iter()
            .map(|url| &pools[*url])
            .find(|d| d.tp_size != p.tp_size)
        {
            return Some(format!(
                "MoRI-IO with different P/D TP sizes (prefill {} TP {}, decode {} TP {}) {PENDING}",
                p.url, p.tp_size, d.url, d.tp_size
            ));
        }
    }
    None
}

impl ConfigValidator {
    pub(crate) fn validate(config: &RouterConfig) -> ConfigResult<()> {
        config.resolved_prepare_pool()?;
        if config.resolved_max_tokenize_bytes() == 0 {
            return Err(ConfigError::InvalidValue {
                field: "prepare_pool.max_tokenize_bytes".to_string(),
                value: "0".to_string(),
                reason: "Must be greater than zero".to_string(),
            });
        }
        if config.resolved_fastokens_max_tokenize_bytes() == 0 {
            return Err(ConfigError::InvalidValue {
                field: "fastokens.max_tokenize_bytes".to_string(),
                value: "0".to_string(),
                reason: "Must be greater than zero".to_string(),
            });
        }
        #[cfg(feature = "ext-proc")]
        config.ext_proc.validate(config)?;
        Self::validate_mode(&config.mode)?;
        Self::validate_encode(config)?;
        Self::validate_policy(&config.policy)?;
        config.session_affinity.validate()?;
        Self::validate_server_settings(config)?;

        if let Some(metrics) = &config.metrics {
            Self::validate_metrics(metrics)?;
        }

        Self::validate_compatibility(config)?;

        let retry_cfg = config.effective_retry_config();
        let cb_cfg = config.effective_circuit_breaker_config();
        Self::validate_retry(&retry_cfg)?;
        Self::validate_circuit_breaker(&cb_cfg)?;

        Self::validate_tokenizer_cache(&config.tokenizer_cache)?;

        Ok(())
    }

    fn validate_mode(mode: &RoutingMode) -> ConfigResult<()> {
        match mode {
            RoutingMode::Regular { worker_urls } => {
                if !worker_urls.is_empty() {
                    Self::validate_urls(worker_urls)?;
                }
                // Allow empty URLs without service discovery to match legacy behavior
            }
            RoutingMode::PrefillDecode {
                prefill_urls,
                decode_urls,
                prefill_policy,
                decode_policy,
                ..
            } => {
                // Allow empty URLs even without service discovery to support dynamic worker addition
                // URLs will be validated if provided
                if !prefill_urls.is_empty() {
                    let prefill_url_strings: Vec<String> =
                        prefill_urls.iter().map(|(url, _)| url.clone()).collect();
                    Self::validate_urls(&prefill_url_strings)?;
                }
                if !decode_urls.is_empty() {
                    Self::validate_urls(decode_urls)?;
                }

                for (_url, port) in prefill_urls {
                    if let Some(port) = port {
                        if *port == 0 {
                            return Err(ConfigError::InvalidValue {
                                field: "bootstrap_port".to_string(),
                                value: port.to_string(),
                                reason: "Port must be between 1 and 65535".to_string(),
                            });
                        }
                    }
                }

                if let Some(p_policy) = prefill_policy {
                    Self::validate_policy(p_policy)?;
                }
                if let Some(d_policy) = decode_policy {
                    Self::validate_policy(d_policy)?;
                }
            }
        }
        Ok(())
    }

    fn validate_encode(config: &RouterConfig) -> ConfigResult<()> {
        let RoutingMode::PrefillDecode { encode, .. } = &config.mode else {
            return Ok(());
        };
        if encode.is_empty() {
            return Ok(());
        }
        // Only the HTTP PD router of the atom backend sends to encode workers; under
        // any other they would register, pass health checks and never get a request.
        if !matches!(config.connection_mode, ConnectionMode::Http)
            || config.backend != BackendType::Atom
        {
            return Err(ConfigError::IncompatibleConfig {
                reason: "Encode workers require HTTP prefill-decode mode with --backend atom"
                    .to_string(),
            });
        }
        Self::validate_urls(&encode.urls)?;
        if let Some(policy) = &encode.policy {
            Self::validate_policy(policy)?;
        }
        if encode.timeout_secs == 0 {
            return Err(ConfigError::InvalidValue {
                field: "encode_timeout_secs".to_string(),
                value: encode.timeout_secs.to_string(),
                reason: "Must be > 0".to_string(),
            });
        }
        Ok(())
    }

    fn validate_policy(policy: &PolicyConfig) -> ConfigResult<()> {
        match policy {
            PolicyConfig::Random | PolicyConfig::RoundRobin | PolicyConfig::LeastLoad { .. } => {}
            PolicyConfig::DpSticky {
                rebalance_factor: Some(factor),
                ..
            } if !(factor.is_finite() && *factor >= 1.0) => {
                return Err(ConfigError::InvalidValue {
                    field: "dp_sticky_rebalance_factor".to_string(),
                    value: factor.to_string(),
                    reason: "Must be a finite number >= 1.0".to_string(),
                });
            }
            PolicyConfig::DpSticky { .. } => {}
            PolicyConfig::Agentic {
                request_token_equivalent: _,
                eviction_interval_secs,
                max_tree_size,
            } => {
                if *eviction_interval_secs == 0 {
                    return Err(ConfigError::InvalidValue {
                        field: "eviction_interval_secs".to_string(),
                        value: eviction_interval_secs.to_string(),
                        reason: "Must be > 0".to_string(),
                    });
                }
                if *max_tree_size == 0 {
                    return Err(ConfigError::InvalidValue {
                        field: "max_tree_size".to_string(),
                        value: max_tree_size.to_string(),
                        reason: "Must be > 0".to_string(),
                    });
                }
            }
            PolicyConfig::CacheAware {
                cache_threshold,
                balance_abs_threshold: _,
                balance_rel_threshold,
                eviction_interval_secs,
                max_tree_size,
            } => {
                if !(0.0..=1.0).contains(cache_threshold) {
                    return Err(ConfigError::InvalidValue {
                        field: "cache_threshold".to_string(),
                        value: cache_threshold.to_string(),
                        reason: "Must be between 0.0 and 1.0".to_string(),
                    });
                }

                if *balance_rel_threshold < 1.0 {
                    return Err(ConfigError::InvalidValue {
                        field: "balance_rel_threshold".to_string(),
                        value: balance_rel_threshold.to_string(),
                        reason: "Must be >= 1.0".to_string(),
                    });
                }

                if *eviction_interval_secs == 0 {
                    return Err(ConfigError::InvalidValue {
                        field: "eviction_interval_secs".to_string(),
                        value: eviction_interval_secs.to_string(),
                        reason: "Must be > 0".to_string(),
                    });
                }

                if *max_tree_size == 0 {
                    return Err(ConfigError::InvalidValue {
                        field: "max_tree_size".to_string(),
                        value: max_tree_size.to_string(),
                        reason: "Must be > 0".to_string(),
                    });
                }
            }
            PolicyConfig::PowerOfTwo {
                load_check_interval_secs,
            } => {
                if *load_check_interval_secs == 0 {
                    return Err(ConfigError::InvalidValue {
                        field: "load_check_interval_secs".to_string(),
                        value: load_check_interval_secs.to_string(),
                        reason: "Must be > 0".to_string(),
                    });
                }
            }
            PolicyConfig::PrefixHash {
                prefix_token_count,
                load_factor,
            } => {
                if *prefix_token_count == 0 {
                    return Err(ConfigError::InvalidValue {
                        field: "prefix_token_count".to_string(),
                        value: prefix_token_count.to_string(),
                        reason: "Must be > 0".to_string(),
                    });
                }

                if *load_factor < 1.0 {
                    return Err(ConfigError::InvalidValue {
                        field: "load_factor".to_string(),
                        value: load_factor.to_string(),
                        reason: "Must be >= 1.0".to_string(),
                    });
                }
            }
        }
        Ok(())
    }

    fn validate_server_settings(config: &RouterConfig) -> ConfigResult<()> {
        // Port 0 lets the OS atomically allocate an available listening port.
        if config.max_payload_size == 0 {
            return Err(ConfigError::InvalidValue {
                field: "max_payload_size".to_string(),
                value: config.max_payload_size.to_string(),
                reason: "Must be > 0".to_string(),
            });
        }

        if config.request_timeout_secs == 0 {
            return Err(ConfigError::InvalidValue {
                field: "request_timeout_secs".to_string(),
                value: config.request_timeout_secs.to_string(),
                reason: "Must be > 0".to_string(),
            });
        }

        if config.queue_size > 0 && config.queue_timeout_secs == 0 {
            return Err(ConfigError::InvalidValue {
                field: "queue_timeout_secs".to_string(),
                value: config.queue_timeout_secs.to_string(),
                reason: "Must be > 0 when queue_size > 0".to_string(),
            });
        }

        if let Some(tokens_per_second) = config.rate_limit_tokens_per_second {
            // Allow 0 for pure concurrency limiting (semaphore behavior)
            if tokens_per_second < 0 {
                return Err(ConfigError::InvalidValue {
                    field: "rate_limit_tokens_per_second".to_string(),
                    value: tokens_per_second.to_string(),
                    reason: "Must be >= 0 when specified".to_string(),
                });
            }
        }

        if config.worker_startup_timeout_secs == 0 {
            return Err(ConfigError::InvalidValue {
                field: "worker_startup_timeout_secs".to_string(),
                value: config.worker_startup_timeout_secs.to_string(),
                reason: "Must be > 0".to_string(),
            });
        }

        if config.worker_startup_check_interval_secs == 0 {
            return Err(ConfigError::InvalidValue {
                field: "worker_startup_check_interval_secs".to_string(),
                value: config.worker_startup_check_interval_secs.to_string(),
                reason: "Must be > 0".to_string(),
            });
        }

        if config.kv_storage_deadline_ms == 0 {
            return Err(ConfigError::InvalidValue {
                field: "kv_storage_deadline_ms".to_string(),
                value: config.kv_storage_deadline_ms.to_string(),
                reason: "Must be > 0".to_string(),
            });
        }

        if !(0.0..=1.0).contains(&config.kv_storage_weight) {
            return Err(ConfigError::InvalidValue {
                field: "kv_storage_weight".to_string(),
                value: config.kv_storage_weight.to_string(),
                reason: "Must be between 0 and 1".to_string(),
            });
        }

        Ok(())
    }

    fn validate_metrics(metrics: &MetricsConfig) -> ConfigResult<()> {
        // Port 0 lets the OS atomically allocate an available listening port.
        if metrics.host.is_empty() {
            return Err(ConfigError::InvalidValue {
                field: "metrics.host".to_string(),
                value: metrics.host.clone(),
                reason: "Host cannot be empty".to_string(),
            });
        }

        Ok(())
    }

    fn validate_retry(retry: &RetryConfig) -> ConfigResult<()> {
        if retry.max_retries < 1 {
            return Err(ConfigError::InvalidValue {
                field: "retry.max_retries".to_string(),
                value: retry.max_retries.to_string(),
                reason: "Must be >= 1 (set to 1 to effectively disable retries)".to_string(),
            });
        }
        if retry.initial_backoff_ms == 0 {
            return Err(ConfigError::InvalidValue {
                field: "retry.initial_backoff_ms".to_string(),
                value: retry.initial_backoff_ms.to_string(),
                reason: "Must be > 0".to_string(),
            });
        }
        if retry.max_backoff_ms < retry.initial_backoff_ms {
            return Err(ConfigError::InvalidValue {
                field: "retry.max_backoff_ms".to_string(),
                value: retry.max_backoff_ms.to_string(),
                reason: "Must be >= initial_backoff_ms".to_string(),
            });
        }
        if retry.backoff_multiplier < 1.0 {
            return Err(ConfigError::InvalidValue {
                field: "retry.backoff_multiplier".to_string(),
                value: retry.backoff_multiplier.to_string(),
                reason: "Must be >= 1.0".to_string(),
            });
        }
        if !(0.0..=1.0).contains(&retry.jitter_factor) {
            return Err(ConfigError::InvalidValue {
                field: "retry.jitter_factor".to_string(),
                value: retry.jitter_factor.to_string(),
                reason: "Must be between 0.0 and 1.0".to_string(),
            });
        }
        Ok(())
    }

    fn validate_circuit_breaker(cb: &CircuitBreakerConfig) -> ConfigResult<()> {
        if cb.failure_threshold < 1 {
            return Err(ConfigError::InvalidValue {
                field: "circuit_breaker.failure_threshold".to_string(),
                value: cb.failure_threshold.to_string(),
                reason: "Must be >= 1 (set to u32::MAX to effectively disable CB)".to_string(),
            });
        }
        if cb.success_threshold < 1 {
            return Err(ConfigError::InvalidValue {
                field: "circuit_breaker.success_threshold".to_string(),
                value: cb.success_threshold.to_string(),
                reason: "Must be >= 1".to_string(),
            });
        }
        if cb.timeout_duration_secs == 0 {
            return Err(ConfigError::InvalidValue {
                field: "circuit_breaker.timeout_duration_secs".to_string(),
                value: cb.timeout_duration_secs.to_string(),
                reason: "Must be > 0".to_string(),
            });
        }
        if cb.window_duration_secs == 0 {
            return Err(ConfigError::InvalidValue {
                field: "circuit_breaker.window_duration_secs".to_string(),
                value: cb.window_duration_secs.to_string(),
                reason: "Must be > 0".to_string(),
            });
        }
        Ok(())
    }

    fn validate_tokenizer_cache(cache: &TokenizerCacheConfig) -> ConfigResult<()> {
        if cache.enable_l0 && cache.l0_max_entries == 0 {
            return Err(ConfigError::InvalidValue {
                field: "tokenizer_cache.l0_max_entries".to_string(),
                value: cache.l0_max_entries.to_string(),
                reason: "Must be > 0 when L0 cache is enabled".to_string(),
            });
        }

        if cache.enable_l1 && cache.l1_max_memory == 0 {
            return Err(ConfigError::InvalidValue {
                field: "tokenizer_cache.l1_max_memory".to_string(),
                value: cache.l1_max_memory.to_string(),
                reason: "Must be > 0 when L1 cache is enabled".to_string(),
            });
        }

        Ok(())
    }

    fn validate_compatibility(config: &RouterConfig) -> ConfigResult<()> {
        if !config.dp_aware_pools.is_empty() {
            if !config.dp_aware {
                return Err(ConfigError::IncompatibleConfig {
                    reason: "--dp-aware-pools names the pools --dp-aware addresses by rank: \
                             set --dp-aware"
                        .to_string(),
                });
            }
            if let Some(error) =
                (config.dp_aware_pools.iter()).find_map(|pool| pool.parse::<WorkerType>().err())
            {
                return Err(ConfigError::IncompatibleConfig {
                    reason: format!("--dp-aware-pools: {error}"),
                });
            }
            let pd_ranks = config.addresses_dp_ranks(&WorkerType::Decode)
                && config.addresses_dp_ranks(&WorkerType::Prefill {
                    bootstrap_port: None,
                });
            // Only a P/D planner pairs a prefill with a decode: in regular mode the
            // mapping policy has no effect, and is accepted as it is without the pools.
            if config.mode.is_pd_mode() && config.prefill_on_decode_rank() && !pd_ranks {
                return Err(ConfigError::IncompatibleConfig {
                    reason: "--atom-pd-rank-mapping-policy idx2idx maps a prefill rank to a \
                             decode rank: --dp-aware-pools must name prefill and decode"
                        .to_string(),
                });
            }
        }
        if config.vllm_kv_connector.is_moriio() {
            Self::validate_moriio_peers(config)?;
        } else if !config.vllm_moriio_peers.is_empty() {
            return Err(ConfigError::IncompatibleConfig {
                reason: "Static MoRI peer metadata is only valid with moriio-read or moriio-write"
                    .into(),
            });
        }
        if config.vllm_kv_connector.is_moriio() {
            let valid_mode = matches!(
                &config.mode,
                RoutingMode::PrefillDecode { prefill_urls, decode_urls, .. }
                    if !prefill_urls.is_empty() && !decode_urls.is_empty()
                        && prefill_urls.iter().all(|(_, port)| port.is_none())
            );
            if config.backend != BackendType::Vllm
                || config.connection_mode != ConnectionMode::Http
                || config.dp_aware
                || !valid_mode
            {
                return Err(ConfigError::IncompatibleConfig {
                    reason: "MoRI-IO requires native vLLM HTTP P/D, internal DP routing, and prefill URLs without Mooncake bootstrap ports".to_string(),
                });
            }
        }
        {
            if let PolicyConfig::PowerOfTwo { .. } = &config.policy {
                let worker_count = config.mode.worker_count();
                if worker_count < 2 {
                    return Err(ConfigError::IncompatibleConfig {
                        reason: "Power-of-two policy requires at least 2 workers".to_string(),
                    });
                }
            }

            if let RoutingMode::PrefillDecode {
                prefill_urls,
                decode_urls,
                prefill_policy,
                decode_policy,
                encode,
            } = &config.mode
            {
                // Only a pool's own policy: an inherited power-of-two still serves a
                // one-worker pool, which is how 1P1D under `--policy power_of_two` runs.
                for (pool, workers, policy) in [
                    ("prefill", prefill_urls.len(), prefill_policy),
                    ("decode", decode_urls.len(), decode_policy),
                    ("encode", encode.urls.len(), &encode.policy),
                ] {
                    if matches!(policy, Some(PolicyConfig::PowerOfTwo { .. })) && workers < 2 {
                        return Err(ConfigError::IncompatibleConfig {
                            reason: format!(
                                "Power-of-two policy for {pool} requires at least 2 {pool} workers"
                            ),
                        });
                    }
                }

                // Encode is checked only when configured, so `--policy least_load
                // --prefill-policy <other>` still runs without encode workers.
                let encode_in_use = !encode.urls.is_empty() || encode.policy.is_some();
                for (pool, policy) in [
                    ("prefill", config.mode.get_prefill_policy(&config.policy)),
                    ("decode", config.mode.get_decode_policy(&config.policy)),
                    ("encode", config.mode.get_encode_policy(&config.policy)),
                ] {
                    let (pools, why) = policy.pools();
                    if (pool != "encode" || encode_in_use) && !pools.contains(&pool) {
                        return Err(ConfigError::IncompatibleConfig {
                            reason: format!(
                                "{} {why}; set --{pool}-policy to another policy",
                                policy.name()
                            ),
                        });
                    }
                }
            } else {
                let (pools, why) = config.policy.pools();
                if !pools.contains(&"regular") {
                    return Err(ConfigError::IncompatibleConfig {
                        reason: format!(
                            "{} {why}; a regular router cannot use it",
                            config.policy.name()
                        ),
                    });
                }
            }
        }

        Ok(())
    }

    /// `--vllm-moriio-peers`: required for WRITE, optional for READ (where it only
    /// checks the topology). Rules follow vLLM's MoRIIOConnector; see
    /// `config::moriio_peers`.
    fn validate_moriio_peers(config: &RouterConfig) -> ConfigResult<()> {
        let bad = |reason: String| ConfigError::IncompatibleConfig { reason };
        let write = config.vllm_kv_connector == VllmKvConnector::MoriioWrite;
        if !write && config.vllm_moriio_peers.is_empty() {
            return Ok(());
        }
        let RoutingMode::PrefillDecode {
            prefill_urls,
            decode_urls,
            ..
        } = &config.mode
        else {
            return Err(bad("MoRI-IO peer metadata requires P/D worker URLs".into()));
        };
        let key = moriio_peers::peer_url_key;
        let prefill: std::collections::HashSet<&str> =
            prefill_urls.iter().map(|(url, _)| key(url)).collect();
        let decode: std::collections::HashSet<&str> =
            decode_urls.iter().map(|url| key(url)).collect();
        if prefill.len() + decode.len() != prefill_urls.len() + decode_urls.len()
            || !prefill.is_disjoint(&decode)
        {
            return Err(bad(
                "MoRI-IO peer metadata requires distinct worker URLs".into()
            ));
        }
        let pools = moriio_peers::group_moriio_peers(&config.vllm_moriio_peers).map_err(bad)?;
        if let Some(url) = pools
            .keys()
            .find(|url| !prefill.contains(url.as_str()) && !decode.contains(url.as_str()))
        {
            return Err(bad(format!(
                "MoRI-IO peer metadata names {url}, which is not a configured P/D worker"
            )));
        }
        if let Some(url) = prefill
            .iter()
            .chain(&decode)
            .find(|url| !pools.contains_key(**url))
        {
            return Err(bad(format!(
                "MoRI-IO peer metadata must describe every P/D worker; {url} is missing"
            )));
        }
        for p in &prefill {
            let p = &pools[*p];
            if !write && p.multi_node() {
                return Err(bad(format!(
                    "MoRI-IO READ cannot use prefill {} whose DP pool spans nodes: vLLM's READ \
                     consumer handshakes and releases every prefill rank at one remote_host with \
                     global-rank ports. Use moriio-write or a single-node prefill pool",
                    p.url
                )));
            }
            for d in &decode {
                let d = &pools[*d];
                if !moriio_peers::moriio_tp_compatible(p.tp_size, d.tp_size) {
                    return Err(bad(format!(
                        "MoRI-IO cannot pair prefill TP {} ({}) with decode TP {} ({}): vLLM \
                         needs one TP size to be a multiple of the other",
                        p.tp_size, p.url, d.tp_size, d.url
                    )));
                }
            }
        }
        if let Some(reason) = moriio_unvalidated_topology(&pools, &prefill, &decode) {
            return Err(bad(reason));
        }
        Ok(())
    }

    fn validate_urls(urls: &[String]) -> ConfigResult<()> {
        for url in urls {
            if url.is_empty() {
                return Err(ConfigError::InvalidValue {
                    field: "worker_url".to_string(),
                    value: url.clone(),
                    reason: "URL cannot be empty".to_string(),
                });
            }

            if !url.starts_with("http://")
                && !url.starts_with("https://")
                && !url.starts_with("grpc://")
            {
                return Err(ConfigError::InvalidValue {
                    field: "worker_url".to_string(),
                    value: url.clone(),
                    reason: "URL must start with http://, https://, or grpc://".to_string(),
                });
            }

            match ::url::Url::parse(url) {
                Ok(parsed) => {
                    if parsed.host_str().is_none() {
                        return Err(ConfigError::InvalidValue {
                            field: "worker_url".to_string(),
                            value: url.clone(),
                            reason: "URL must have a valid host".to_string(),
                        });
                    }
                }
                Err(e) => {
                    return Err(ConfigError::InvalidValue {
                        field: "worker_url".to_string(),
                        value: url.clone(),
                        reason: format!("Invalid URL format: {}", e),
                    });
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::ConnectionMode;

    #[test]
    fn prepare_pool_validation_is_independent_of_ext_proc() {
        for invalidate in [
            |config: &mut PreparePoolConfig| config.workers = Some(0),
            |config: &mut PreparePoolConfig| config.workers = Some(usize::MAX),
            |config: &mut PreparePoolConfig| config.queue_capacity = Some(0),
            |config: &mut PreparePoolConfig| config.queue_capacity = Some(usize::MAX),
            |config: &mut PreparePoolConfig| config.queue_timeout_ms = 0,
            |config: &mut PreparePoolConfig| config.prepare_timeout_ms = 0,
            |config: &mut PreparePoolConfig| config.max_tokenize_bytes = Some(0),
        ] {
            let mut config = RouterConfig::default();
            invalidate(&mut config.prepare_pool);
            let error = config.validate().unwrap_err();
            assert!(error.to_string().contains("prepare_pool."), "{error}");
        }
        RouterConfig::default().validate().unwrap();
    }

    #[test]
    fn kv_storage_deadline_must_be_positive() {
        let config = RouterConfig {
            kv_storage_deadline_ms: 0,
            ..Default::default()
        };
        let error = config.validate().unwrap_err();
        assert!(
            error.to_string().contains("kv_storage_deadline_ms"),
            "{error}"
        );
    }

    #[test]
    fn kv_storage_weight_must_be_a_fraction() {
        for weight in [-0.1, 1.5, f64::NAN] {
            let config = RouterConfig {
                kv_storage_weight: weight,
                ..Default::default()
            };
            let error = config.validate().unwrap_err();
            assert!(error.to_string().contains("kv_storage_weight"), "{error}");
        }
    }

    #[test]
    fn fastokens_tokenize_limit_must_be_positive() {
        let mut config = RouterConfig::default();
        config.fastokens.max_tokenize_bytes = Some(0);
        let error = config.validate().unwrap_err();
        assert!(
            error.to_string().contains("fastokens.max_tokenize_bytes"),
            "{error}"
        );
        config.fastokens.max_tokenize_bytes = Some(1);
        config.validate().unwrap();
    }

    #[test]
    fn automatic_and_legacy_prepare_capacity_is_validated_after_resolution() {
        for workers in [
            usize::MAX / 10 + 1,
            tokio::sync::Semaphore::MAX_PERMITS / 10 + 1,
        ] {
            let mut config = RouterConfig::default();
            config.prepare_pool.workers = Some(workers);
            let error = config.validate().unwrap_err();
            assert!(
                error.to_string().contains("prepare_pool.queue_capacity"),
                "{error}"
            );
        }
        // Enabled legacy ext-proc options are validated after resolution.
        #[cfg(feature = "ext-proc")]
        for invalidate in [
            |config: &mut RouterConfig| {
                config.ext_proc.parser_concurrency = Some(usize::MAX / 10 + 1)
            },
            |config: &mut RouterConfig| config.ext_proc.parser_concurrency = Some(0),
            |config: &mut RouterConfig| config.ext_proc.max_tokenize_bytes = Some(0),
        ] {
            let mut config = RouterConfig::default();
            config.ext_proc.enabled = true;
            invalidate(&mut config);
            let error = config.validate().unwrap_err();
            assert!(error.to_string().contains("prepare_pool."), "{error}");
        }
    }

    #[test]
    fn test_validate_regular_mode() {
        let config = RouterConfig::new(
            RoutingMode::Regular {
                worker_urls: vec!["http://worker:8000".to_string()],
            },
            PolicyConfig::Random,
        );

        assert!(ConfigValidator::validate(&config).is_ok());
    }

    #[test]
    fn test_validate_empty_worker_urls() {
        let config = RouterConfig::new(
            RoutingMode::Regular {
                worker_urls: vec![],
            },
            PolicyConfig::Random,
        );

        // Empty worker URLs are now allowed to match legacy behavior
        assert!(ConfigValidator::validate(&config).is_ok());
    }

    #[test]
    fn test_validate_invalid_urls() {
        let config = RouterConfig::new(
            RoutingMode::Regular {
                worker_urls: vec!["invalid-url".to_string()],
            },
            PolicyConfig::Random,
        );

        assert!(ConfigValidator::validate(&config).is_err());
    }

    #[test]
    fn test_validate_cache_aware_thresholds() {
        let config = RouterConfig::new(
            RoutingMode::Regular {
                worker_urls: vec![
                    "http://worker1:8000".to_string(),
                    "http://worker2:8000".to_string(),
                ],
            },
            PolicyConfig::CacheAware {
                cache_threshold: 1.5, // Invalid: > 1.0
                balance_abs_threshold: 32,
                balance_rel_threshold: 1.1,
                eviction_interval_secs: 60,
                max_tree_size: 1000,
            },
        );

        assert!(ConfigValidator::validate(&config).is_err());
    }

    #[test]
    fn test_validate_cache_aware_single_worker() {
        // Cache-aware with single worker should be allowed (even if not optimal)
        let config = RouterConfig::new(
            RoutingMode::Regular {
                worker_urls: vec!["http://worker1:8000".to_string()],
            },
            PolicyConfig::CacheAware {
                cache_threshold: 0.5,
                balance_abs_threshold: 32,
                balance_rel_threshold: 1.1,
                eviction_interval_secs: 60,
                max_tree_size: 1000,
            },
        );

        assert!(ConfigValidator::validate(&config).is_ok());
    }

    #[test]
    fn test_validate_pd_mode() {
        let config = RouterConfig::new(
            RoutingMode::PrefillDecode {
                prefill_urls: vec![("http://prefill:8000".to_string(), Some(8081))],
                decode_urls: vec!["http://decode:8000".to_string()],
                prefill_policy: None,
                decode_policy: None,
                encode: Default::default(),
            },
            PolicyConfig::Random,
        );

        assert!(ConfigValidator::validate(&config).is_ok());
    }

    #[test]
    fn test_validate_roundrobin_with_pd_mode() {
        // RoundRobin with PD mode is now supported
        let config = RouterConfig::new(
            RoutingMode::PrefillDecode {
                prefill_urls: vec![("http://prefill:8000".to_string(), None)],
                decode_urls: vec!["http://decode:8000".to_string()],
                prefill_policy: None,
                decode_policy: None,
                encode: Default::default(),
            },
            PolicyConfig::RoundRobin,
        );

        let result = ConfigValidator::validate(&config);
        assert!(result.is_ok());
    }

    #[test]
    fn test_validate_cache_aware_with_pd_mode() {
        // CacheAware with PD mode is now supported
        let config = RouterConfig::new(
            RoutingMode::PrefillDecode {
                prefill_urls: vec![("http://prefill:8000".to_string(), None)],
                decode_urls: vec!["http://decode:8000".to_string()],
                prefill_policy: None,
                decode_policy: None,
                encode: Default::default(),
            },
            PolicyConfig::CacheAware {
                cache_threshold: 0.5,
                balance_abs_threshold: 32,
                balance_rel_threshold: 1.1,
                eviction_interval_secs: 60,
                max_tree_size: 1000,
            },
        );

        let result = ConfigValidator::validate(&config);
        assert!(result.is_ok());
    }

    #[test]
    fn test_validate_power_of_two_with_regular_mode() {
        // PowerOfTwo with Regular mode is now supported
        let config = RouterConfig::new(
            RoutingMode::Regular {
                worker_urls: vec![
                    "http://worker1:8000".to_string(),
                    "http://worker2:8000".to_string(),
                ],
            },
            PolicyConfig::PowerOfTwo {
                load_check_interval_secs: 60,
            },
        );

        let result = ConfigValidator::validate(&config);
        assert!(result.is_ok());
    }

    #[test]
    fn test_validate_pd_mode_with_separate_policies() {
        let config = RouterConfig::new(
            RoutingMode::PrefillDecode {
                prefill_urls: vec![
                    ("http://prefill1:8000".to_string(), None),
                    ("http://prefill2:8000".to_string(), None),
                ],
                decode_urls: vec![
                    "http://decode1:8000".to_string(),
                    "http://decode2:8000".to_string(),
                ],
                prefill_policy: Some(PolicyConfig::CacheAware {
                    cache_threshold: 0.5,
                    balance_abs_threshold: 32,
                    balance_rel_threshold: 1.1,
                    eviction_interval_secs: 60,
                    max_tree_size: 1000,
                }),
                decode_policy: Some(PolicyConfig::PowerOfTwo {
                    load_check_interval_secs: 60,
                }),
                encode: Default::default(),
            },
            PolicyConfig::Random, // Main policy as fallback
        );

        let result = ConfigValidator::validate(&config);
        assert!(result.is_ok());
    }

    #[test]
    fn test_validate_dp_aware_pools() {
        let pd = || RoutingMode::PrefillDecode {
            prefill_urls: vec![("http://p:8000".into(), None)],
            decode_urls: vec!["http://d:8000".into()],
            prefill_policy: None,
            decode_policy: None,
            encode: Default::default(),
        };
        let validate = |dp_aware, pools: &[&str], mapping| {
            let config = RouterConfig {
                mode: pd(),
                dp_aware,
                dp_aware_pools: pools.iter().map(|pool| pool.to_string()).collect(),
                backend: BackendType::Atom,
                atom_pd_rank_mapping_policy: mapping,
                ..Default::default()
            };
            ConfigValidator::validate_compatibility(&config).map_err(|error| error.to_string())
        };
        let (none, idx2idx) = (
            AtomPdRankMappingPolicy::None,
            AtomPdRankMappingPolicy::Idx2Idx,
        );
        assert!(validate(false, &[], idx2idx).is_ok());
        assert!(validate(true, &[], idx2idx).is_ok());
        assert!(validate(true, &["prefill"], none).is_ok());
        assert!(validate(true, &["decode", "prefill"], idx2idx).is_ok());
        // A config that does not come through the CLI is held to the same.
        let error = validate(false, &["prefill"], none).unwrap_err();
        assert!(error.contains("set --dp-aware"), "{error}");
        let error = validate(true, &["ranks"], none).unwrap_err();
        assert!(error.contains("unknown worker type 'ranks'"), "{error}");
        for pools in [&["prefill"][..], &["decode", "encode"]] {
            let error = validate(true, pools, idx2idx).unwrap_err();
            assert!(error.contains("must name prefill and decode"), "{error}");
        }
        // Each router's own planner decides whether ranks are mapped: over HTTP only the
        // ATOM backend's, over gRPC every backend's, as gRPC detects the runtime.
        let other_backend = |connection_mode, pools: &[&str]| {
            let config = RouterConfig {
                mode: pd(),
                dp_aware: true,
                dp_aware_pools: pools.iter().map(|pool| pool.to_string()).collect(),
                connection_mode,
                atom_pd_rank_mapping_policy: idx2idx,
                ..Default::default()
            };
            assert!(!matches!(config.backend, BackendType::Atom));
            ConfigValidator::validate_compatibility(&config).map_err(|error| error.to_string())
        };
        let grpc = ConnectionMode::Grpc { port: None };
        assert!(other_backend(ConnectionMode::Http, &["prefill"]).is_ok());
        assert!(other_backend(grpc.clone(), &["decode", "prefill"]).is_ok());
        let error = other_backend(grpc, &["prefill"]).unwrap_err();
        assert!(error.contains("must name prefill and decode"), "{error}");
        // Regular mode pairs nothing, so the mapping policy is not held to the pools there.
        let regular = RouterConfig {
            dp_aware: true,
            dp_aware_pools: vec!["regular".to_string()],
            backend: BackendType::Atom,
            atom_pd_rank_mapping_policy: idx2idx,
            ..Default::default()
        };
        assert!(!regular.mode.is_pd_mode() && regular.prefill_on_decode_rank());
        assert!(ConfigValidator::validate_compatibility(&regular).is_ok());
    }

    #[test]
    fn test_validate_agentic_places_prefill_only() {
        let agentic = PolicyConfig::Agentic {
            request_token_equivalent: 512,
            eviction_interval_secs: 60,
            max_tree_size: 1000,
        };
        let pd = |main: PolicyConfig, prefill, decode| {
            let mode = RoutingMode::PrefillDecode {
                prefill_urls: vec![("http://prefill1:8000".to_string(), None)],
                decode_urls: vec!["http://decode1:8000".to_string()],
                prefill_policy: prefill,
                decode_policy: decode,
                encode: Default::default(),
            };
            ConfigValidator::validate(&RouterConfig::new(mode, main))
        };

        assert!(pd(PolicyConfig::Random, Some(agentic.clone()), None).is_ok());
        let dp_sticky = Some(PolicyConfig::dp_sticky());
        assert!(pd(agentic.clone(), None, dp_sticky).is_ok());
        let error = pd(agentic.clone(), None, None).unwrap_err().to_string();
        assert!(error.contains("agentic places prefill only"), "{error}");
        assert!(pd(PolicyConfig::Random, None, Some(agentic)).is_err());
    }

    #[test]
    fn test_validate_dp_sticky_rebalance_factor() {
        let with_factor = |factor| {
            let PolicyConfig::DpSticky {
                request_token_equivalent,
                rebalance_slack,
                ..
            } = PolicyConfig::dp_sticky()
            else {
                unreachable!()
            };
            ConfigValidator::validate_policy(&PolicyConfig::DpSticky {
                request_token_equivalent,
                rebalance_factor: factor,
                rebalance_slack,
            })
        };
        assert!(with_factor(None).is_ok());
        assert!(with_factor(Some(1.0)).is_ok());
        assert!(with_factor(Some(2.5)).is_ok());
        for bad in [0.5, 0.0, -1.0, f64::NAN, f64::INFINITY] {
            let error = with_factor(Some(bad)).unwrap_err().to_string();
            assert!(
                error.contains("dp_sticky_rebalance_factor"),
                "{bad}: {error}"
            );
        }
    }

    #[test]
    fn test_validate_least_load_places_pd_decode_only() {
        let least_load = PolicyConfig::LeastLoad {
            request_token_equivalent: 512,
        };
        let regular = RouterConfig::new(
            RoutingMode::Regular {
                worker_urls: vec!["http://worker:8000".to_string()],
            },
            least_load.clone(),
        );
        let error = ConfigValidator::validate(&regular).unwrap_err().to_string();
        assert!(
            error.contains("least_load places PD decode only"),
            "{error}"
        );

        let pd = |main: PolicyConfig, prefill, decode| {
            ConfigValidator::validate(&RouterConfig::new(
                RoutingMode::PrefillDecode {
                    prefill_urls: vec![("http://prefill1:8000".to_string(), None)],
                    decode_urls: vec!["http://decode1:8000".to_string()],
                    prefill_policy: prefill,
                    decode_policy: decode,
                    encode: Default::default(),
                },
                main,
            ))
        };
        assert!(pd(
            PolicyConfig::Random,
            Some(PolicyConfig::dp_sticky()),
            Some(least_load.clone())
        )
        .is_ok());
        let prefill_error = pd(PolicyConfig::Random, Some(least_load.clone()), None)
            .unwrap_err()
            .to_string();
        assert!(
            prefill_error.contains("set --prefill-policy"),
            "{prefill_error}"
        );
        // No encode configured: least_load as the main policy also falls back to decode.
        assert!(pd(least_load.clone(), Some(PolicyConfig::Random), None).is_ok());
        let fallback_error = pd(least_load.clone(), None, None).unwrap_err().to_string();
        assert!(
            fallback_error.contains("set --prefill-policy"),
            "{fallback_error}"
        );

        let with_encode = |encode_policy| {
            let mut config = RouterConfig::new(
                RoutingMode::PrefillDecode {
                    prefill_urls: vec![("http://prefill1:8000".to_string(), None)],
                    decode_urls: vec!["http://decode1:8000".to_string()],
                    prefill_policy: Some(PolicyConfig::Random),
                    decode_policy: None,
                    encode: EncodeConfig {
                        urls: vec!["http://encode1:8000".to_string()],
                        policy: encode_policy,
                        ..Default::default()
                    },
                },
                least_load.clone(),
            );
            // Only the atom backend's HTTP PD router sends to encode workers.
            config.backend = BackendType::Atom;
            ConfigValidator::validate(&config)
        };
        let encode_error = with_encode(None).unwrap_err().to_string();
        assert!(
            encode_error.contains("set --encode-policy"),
            "{encode_error}"
        );
        assert!(with_encode(Some(PolicyConfig::Random)).is_ok());
    }

    #[test]
    fn test_validate_pd_mode_power_of_two_insufficient_workers() {
        let config = RouterConfig::new(
            RoutingMode::PrefillDecode {
                prefill_urls: vec![("http://prefill1:8000".to_string(), None)], // Only 1 prefill
                decode_urls: vec![
                    "http://decode1:8000".to_string(),
                    "http://decode2:8000".to_string(),
                ],
                prefill_policy: Some(PolicyConfig::PowerOfTwo {
                    load_check_interval_secs: 60,
                }), // Requires 2+ workers
                decode_policy: None,
                encode: Default::default(),
            },
            PolicyConfig::Random,
        );

        let result = ConfigValidator::validate(&config);
        assert!(result.is_err());
        if let Err(e) = result {
            assert!(e.to_string().contains("prefill requires at least 2"));
        }
    }

    #[test]
    fn test_validate_encode_urls() {
        let urls = |pool: &str, n: usize| -> Vec<String> {
            (0..n).map(|i| format!("http://{pool}{i}:8000")).collect()
        };
        let config = |prefills: usize, encode: EncodeConfig, policy: PolicyConfig| {
            let mode = RoutingMode::PrefillDecode {
                prefill_urls: urls("prefill", prefills)
                    .into_iter()
                    .map(|url| (url, None))
                    .collect(),
                decode_urls: urls("decode", 2),
                prefill_policy: None,
                decode_policy: None,
                encode,
            };
            let mut config = RouterConfig::new(mode, policy);
            config.backend = BackendType::Atom;
            config
        };
        let encode = |urls: Vec<String>, policy: Option<PolicyConfig>| EncodeConfig {
            urls,
            policy,
            ..Default::default()
        };
        let power_of_two = || PolicyConfig::PowerOfTwo {
            load_check_interval_secs: 60,
        };
        let error =
            |config: &RouterConfig| ConfigValidator::validate(config).unwrap_err().to_string();

        let ok = config(
            2,
            encode(urls("encode", 1), Some(PolicyConfig::RoundRobin)),
            PolicyConfig::Random,
        );
        assert!(ConfigValidator::validate(&ok).is_ok());

        let malformed = config(
            2,
            encode(vec!["encode:8000".to_string()], None),
            PolicyConfig::Random,
        );
        assert!(ConfigValidator::validate(&malformed).is_err());

        let mut no_timeout = ok.clone();
        if let RoutingMode::PrefillDecode { encode, .. } = &mut no_timeout.mode {
            encode.timeout_secs = 0;
        }
        assert!(error(&no_timeout).contains("encode_timeout_secs"));

        // A pool's own power-of-two needs 2 workers; the main one it inherits does not.
        let own = config(
            2,
            encode(urls("encode", 1), Some(power_of_two())),
            PolicyConfig::Random,
        );
        assert!(error(&own).contains("encode requires at least 2"));
        assert!(ConfigValidator::validate(&config(
            2,
            encode(urls("encode", 2), Some(power_of_two())),
            PolicyConfig::Random
        ))
        .is_ok());
        let inherited = config(1, encode(urls("encode", 1), None), power_of_two());
        assert!(ConfigValidator::validate(&inherited).is_ok());

        // Only the HTTP PD router of the atom backend sends to encode workers.
        for backend in [BackendType::Sglang, BackendType::Vllm] {
            let mut other = ok.clone();
            other.backend = backend;
            assert!(error(&other).contains("--backend atom"));
        }
        let mut policy_only = config(
            2,
            encode(Vec::new(), Some(PolicyConfig::RoundRobin)),
            PolicyConfig::Random,
        );
        policy_only.backend = BackendType::Vllm;
        assert!(error(&policy_only).contains("--backend atom"));
        let mut grpc = ok.clone();
        grpc.connection_mode = ConnectionMode::Grpc { port: None };
        assert!(error(&grpc).contains("--backend atom"));
        let mut no_encode = config(2, EncodeConfig::default(), PolicyConfig::Random);
        no_encode.backend = BackendType::Vllm;
        assert!(ConfigValidator::validate(&no_encode).is_ok());
    }

    #[test]
    fn test_validate_empty_urls_allowed() {
        // Test that empty URLs are now allowed in PD mode
        let config = RouterConfig::new(
            RoutingMode::PrefillDecode {
                prefill_urls: vec![],
                decode_urls: vec![],
                prefill_policy: None,
                decode_policy: None,
                encode: Default::default(),
            },
            PolicyConfig::Random,
        );

        // Should pass validation even with empty URLs
        assert!(ConfigValidator::validate(&config).is_ok());

        // Test that empty URLs are allowed in Regular mode
        let config = RouterConfig::new(
            RoutingMode::Regular {
                worker_urls: vec![],
            },
            PolicyConfig::Random,
        );

        // Should pass validation even with empty URLs
        assert!(ConfigValidator::validate(&config).is_ok());
    }

    #[test]
    fn test_validate_grpc_with_model_path() {
        let mut config = RouterConfig::new(
            RoutingMode::Regular {
                worker_urls: vec!["grpc://worker:50051".to_string()],
            },
            PolicyConfig::Random,
        );

        config.connection_mode = ConnectionMode::Grpc { port: None };
        config.model_path = Some("meta-llama/Llama-3-8B".to_string());

        let result = ConfigValidator::validate(&config);
        assert!(result.is_ok());
    }

    #[test]
    fn test_validate_grpc_with_tokenizer_path() {
        let mut config = RouterConfig::new(
            RoutingMode::Regular {
                worker_urls: vec!["grpc://worker:50051".to_string()],
            },
            PolicyConfig::Random,
        );

        config.connection_mode = ConnectionMode::Grpc { port: None };
        config.tokenizer_path = Some("/path/to/tokenizer.json".to_string());

        let result = ConfigValidator::validate(&config);
        assert!(result.is_ok());
    }
}
