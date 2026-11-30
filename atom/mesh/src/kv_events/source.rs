//! Where a worker's DP ranks publish KV events: ATOM serves them at
//! `GET /kv_event_sources`, keyed by the global DP rank each publisher binds for. vLLM
//! serves none, so the router's `--kv-events-*` flags mirror its `--kv-events-config`.

use std::{collections::BTreeMap, time::Duration};

use serde::{Deserialize, Serialize};
use url::Url;

use crate::{
    config::RouterConfig,
    core::worker_manager::{get_text, label_value, samples},
    kv_storage::OffloadReport,
};

#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize, Serialize)]
pub struct KvEventSource {
    /// The ZMQ PUB endpoint; a wildcard host stands for the worker's own.
    pub endpoint: String,
    #[serde(default)]
    pub topic: String,
    /// Tokens per hashed block.
    pub block_size: u32,
    /// The ZMQ ROUTER endpoint that replays recent batches, if the engine keeps them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replay_endpoint: Option<String>,
    /// The store the engine offloads KV to, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offload: Option<OffloadReport>,
}

impl KvEventSource {
    /// The source as a router reaches it for the worker at `worker_url`.
    fn resolve(mut self, worker_url: &str) -> Self {
        let host = Url::parse(worker_url)
            .ok()
            .and_then(|url| url.host_str().map(str::to_string));
        if let Some(host) = host {
            self.endpoint = reach(self.endpoint, &host);
            self.replay_endpoint = self.replay_endpoint.map(|e| reach(e, &host));
        }
        self
    }
}

/// `endpoint` as vLLM's DP rank `rank` binds it (`ZmqEventPublisher.offset_endpoint_port`):
/// a TCP port other than 0 moves up by the rank.
fn offset(endpoint: String, rank: u32) -> String {
    let bound = endpoint
        .strip_prefix("tcp://")
        .and_then(|b| b.rsplit_once(':'));
    match bound.and_then(|(host, port)| Some((host, port.parse::<u32>().ok()?))) {
        Some((host, port)) if port != 0 => format!("tcp://{host}:{}", port + rank),
        _ => endpoint,
    }
}

/// `endpoint` with a wildcard host replaced by `host`.
fn reach(endpoint: String, host: &str) -> String {
    let bound = endpoint.strip_prefix("tcp://");
    match bound.and_then(|b| b.rsplit_once(':')) {
        Some(("*" | "0.0.0.0" | "[::]", port)) => format!("tcp://{host}:{port}"),
        _ => endpoint,
    }
}

/// Every rank's source as the worker at `base_url` reports them.
pub async fn fetch(
    client: &reqwest::Client,
    base_url: &str,
    api_key: Option<&str>,
) -> Result<BTreeMap<u32, KvEventSource>, String> {
    let url = format!("{}/kv_event_sources", base_url.trim_end_matches('/'));
    let mut request = client.get(&url).timeout(Duration::from_secs(5));
    if let Some(key) = api_key {
        request = request.bearer_auth(key);
    }
    let response = request
        .send()
        .await
        .and_then(reqwest::Response::error_for_status)
        .map_err(|e| format!("{url}: {e}"))?;
    let sources = response.json().await.map_err(|e| format!("{url}: {e}"))?;
    parse(sources, base_url).map_err(|e| format!("{url}: {e}"))
}

/// The sources of `ranks` of the vLLM worker at `base_url`, from `config`'s endpoints,
/// and the block size its `/metrics` reports.
pub async fn vllm(
    client: &reqwest::Client,
    base_url: &str,
    api_key: Option<&str>,
    config: &RouterConfig,
    ranks: impl IntoIterator<Item = u32>,
) -> Result<BTreeMap<u32, KvEventSource>, String> {
    let url = format!("{}/metrics", base_url.trim_end_matches('/'));
    let metrics = get_text(client, &url, api_key)
        .await
        .ok_or_else(|| format!("{url}: unreadable"))?;
    let block_size = vllm_block_size(&metrics)
        .ok_or_else(|| format!("{url}: no vllm:cache_config_info block_size"))?;
    let source = |rank| {
        let source = KvEventSource {
            endpoint: offset(config.kv_events_endpoint.clone(), rank),
            topic: config.kv_events_topic.clone(),
            block_size,
            replay_endpoint: (config.kv_events_replay_endpoint.clone()).map(|e| offset(e, rank)),
            offload: None,
        };
        (rank, source.resolve(base_url))
    };
    Ok(ranks.into_iter().map(source).collect())
}

/// The tokens per block of `vllm:cache_config_info`, at least 1.
fn vllm_block_size(metrics: &str) -> Option<u32> {
    samples(metrics, "vllm:cache_config_info")
        .find_map(|(labels, _)| label_value(labels, "block_size")?.parse().ok())
        .filter(|&size| size > 0)
}

fn parse(
    sources: BTreeMap<String, KvEventSource>,
    base_url: &str,
) -> Result<BTreeMap<u32, KvEventSource>, String> {
    let rank = |(rank, source): (String, KvEventSource)| {
        let rank = rank
            .parse()
            .map_err(|_| format!("rank {rank:?} is not a number"))?;
        if source.block_size == 0 {
            return Err(format!("rank {rank} reports blocks of 0 tokens"));
        }
        Ok((rank, source.resolve(base_url)))
    };
    sources.into_iter().map(rank).collect()
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn a_wildcard_host_is_the_workers() {
        for (endpoint, worker, want) in [
            (
                "tcp://*:5557",
                "http://10.1.2.3:8000",
                "tcp://10.1.2.3:5557",
            ),
            (
                "tcp://0.0.0.0:5558",
                "http://node-7:8000",
                "tcp://node-7:5558",
            ),
            (
                "tcp://[::]:5557",
                "http://[fd00::1]:8000",
                "tcp://[fd00::1]:5557",
            ),
            (
                "tcp://127.0.0.1:5557",
                "http://10.1.2.3:8000",
                "tcp://127.0.0.1:5557",
            ),
            ("ipc:///tmp/kv_1", "http://10.1.2.3:8000", "ipc:///tmp/kv_1"),
        ] {
            let source = KvEventSource {
                endpoint: endpoint.into(),
                replay_endpoint: Some(endpoint.into()),
                ..Default::default()
            };
            let source = source.resolve(worker);
            assert_eq!(source.endpoint, want, "{endpoint}");
            assert_eq!(source.replay_endpoint.as_deref(), Some(want), "{endpoint}");
        }
    }

    #[test]
    fn a_vllm_rank_binds_the_base_port_plus_its_rank() {
        for (endpoint, rank, want) in [
            ("tcp://*:5557", 0, "tcp://*:5557"),
            ("tcp://*:5557", 1, "tcp://*:5558"),
            ("tcp://10.0.0.1:5567", 3, "tcp://10.0.0.1:5570"),
            ("tcp://[::]:5557", 2, "tcp://[::]:5559"),
            ("tcp://*:0", 1, "tcp://*:0"),
            ("ipc:///tmp/kv", 1, "ipc:///tmp/kv"),
        ] {
            assert_eq!(offset(endpoint.into(), rank), want, "{endpoint} {rank}");
        }
    }

    #[test]
    fn vllm_block_size_is_the_block_size_label() {
        let info = |labels: &str| format!("vllm:cache_config_info{{{labels}}} 1.0");
        for (labels, want) in [
            (
                r#"_block_size_resolved="True",block_size="128",engine="0""#,
                Some(128),
            ),
            // Prometheus leaves label order free: look-alikes may come first.
            (
                r#"hash_block_size="16",mamba_block_size="32",effective_attention_block_size="64", block_size="128""#,
                Some(128),
            ),
            (r#"hash_block_size="16",engine="0""#, None),
            (r#"block_size="None""#, None),
            (r#"block_size="0""#, None),
        ] {
            assert_eq!(vllm_block_size(&info(labels)), want, "{labels}");
        }
        let other = r#"vllm:cache_config_info_total{block_size="16"} 1.0"#;
        assert_eq!(vllm_block_size(other), None);
    }

    #[tokio::test]
    async fn each_vllm_rank_is_found_from_the_flags() {
        let metrics =
            r#"vllm:cache_config_info{block_size="128",engine="0",hash_block_size="None"} 1.0"#;
        let app = axum::Router::new().route(
            "/metrics",
            axum::routing::get(move || async move { metrics }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base_url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await });
        let config = RouterConfig {
            kv_events_replay_endpoint: Some("tcp://*:5567".into()),
            kv_events_topic: "kv".into(),
            ..Default::default()
        };
        let client = reqwest::Client::new();
        let sources = vllm(&client, &base_url, None, &config, [0, 1])
            .await
            .unwrap();
        for (rank, port) in [(0, 5557), (1, 5558)] {
            let want = KvEventSource {
                endpoint: format!("tcp://127.0.0.1:{port}"),
                topic: "kv".into(),
                block_size: 128,
                replay_endpoint: Some(format!("tcp://127.0.0.1:{}", port + 10)),
                offload: None,
            };
            assert_eq!(sources[&rank], want, "rank {rank}");
        }
        let unserved = vllm(&client, "http://127.0.0.1:1", None, &config, [0]).await;
        assert!(unserved.is_err());
    }

    #[test]
    fn ranks_are_numbers_and_blocks_hold_tokens() {
        let sources = |body| parse(serde_json::from_value(body).unwrap(), "http://h:8000");
        let two = sources(json!({
            "2": {"endpoint": "tcp://*:5559", "topic": "kv", "block_size": 16, "replay_endpoint": "tcp://*:5602"},
            "3": {"endpoint": "tcp://*:5560", "block_size": 16},
        }))
        .unwrap();
        assert_eq!(two.keys().copied().collect::<Vec<_>>(), [2, 3]);
        assert_eq!(two[&2].endpoint, "tcp://h:5559");
        assert_eq!((two[&2].topic.as_str(), two[&3].topic.as_str()), ("kv", ""));
        let replay = |rank| two[&rank].replay_endpoint.as_deref();
        assert_eq!((replay(2), replay(3)), (Some("tcp://h:5602"), None));
        assert!(sources(json!({})).unwrap().is_empty());
        // As ATOM reports a Mooncake Store; another backend's report lacks fields.
        let offload = |offload| {
            let source =
                json!({"0": {"endpoint": "tcp://*:1", "block_size": 16, "offload": offload}});
            sources(source)
                .unwrap()
                .remove(&0)
                .unwrap()
                .offload
                .unwrap()
        };
        let store = offload(
            json!({"backend": "mooncake_store", "masters": ["10.0.0.9:26051"],
            "namespace": "atomkv1-5f0e3c9a2b7d41e6a8c3f1d2", "chunk_tokens": 256, "world": 8,
            "min_load_tokens": 8192, "chain_check": "368bbb8bdb74a66c980c2a9762fef7fa"}),
        );
        assert_eq!(
            (store.masters.len(), store.chunk_tokens, store.world),
            (1, 256, 8)
        );
        let lmcache =
            offload(json!({"backend": "lmcache", "chunk_tokens": 256, "min_load_tokens": 8192}));
        assert_eq!(
            (lmcache.backend.as_str(), lmcache.masters.len()),
            ("lmcache", 0)
        );
        let one = |rank: &str, block_size| json!({rank: {"endpoint": "tcp://*:1", "block_size": block_size}});
        assert!(sources(one("rank0", 16)).is_err());
        assert!(sources(one("0", 0)).is_err());
    }
}
