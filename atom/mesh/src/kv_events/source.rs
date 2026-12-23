//! Where a worker's DP ranks publish KV events: ATOM and vLLM serve them at
//! `GET /kv_event_sources`, keyed by the global DP rank each publisher binds for, and
//! ATOM carries the same body in its gRPC GetServerInfo (`kv_event_sources_json`).

use std::{collections::BTreeMap, time::Duration};

use serde::{Deserialize, Serialize};
use url::Url;

use crate::{
    core::{
        backend_profile::{BackendProfile, BlockSizeSource},
        worker_manager::get_text,
    },
    kv_storage::OffloadReport,
    observability::metrics::prometheus_text::PrometheusText,
};

#[derive(Debug, Clone, Default, PartialEq, Deserialize, Serialize)]
pub struct KvEventSource {
    /// The ZMQ PUB endpoint; a wildcard host stands for the worker's own.
    pub endpoint: String,
    #[serde(default)]
    pub topic: String,
    /// Tokens per hashed block; vLLM leaves it out, and its `/metrics` gives it.
    #[serde(default)]
    pub block_size: u32,
    /// The ZMQ ROUTER endpoint that replays recent batches, if the engine keeps them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replay_endpoint: Option<String>,
    /// The store the engine offloads KV to, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offload: Option<OffloadReport>,
    /// The shared device pool the rank's blocks live in, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_pool: Option<KvPoolReport>,
    /// The stream's seq 0 holds events, as a vLLM publisher's first batch does; ATOM's is
    /// its publisher's startup `AllBlocksCleared`. From the backend the router is started
    /// for (`--backend`): the engine does not report it.
    #[serde(skip)]
    pub first_batch_holds_events: bool,
}

/// The device pool of a rank whose engine shares it, as ATOM reports its `umbp_pool`
/// connector: the ranks whose pools are in one group copy the prefix they miss from each
/// other's pools, then from the store their UMBP server keeps under them, if any, before
/// they compute it. With the `ipc` transport a group is of one UMBP server; with `fabric`
/// it spans the trays whose servers peer.
#[derive(Debug, Clone, Default, PartialEq, Deserialize, Serialize)]
pub struct KvPoolReport {
    pub backend: String,
    /// The UMBP server, as the engine reaches it on its node.
    #[serde(default)]
    pub address: String,
    #[serde(default)]
    pub group: String,
    /// How the pools of the group reach each other: `ipc` on one node, or `fabric` across
    /// trays, each with its own `address`.
    #[serde(default = "ipc")]
    pub transport: String,
    /// The share of the rank's blocks in the shared pool; the rest stay private.
    #[serde(default = "whole")]
    pub share_ratio: f64,
    /// Whether the rank copies in what the other pools of its group hold.
    #[serde(default = "always")]
    pub fetch: bool,
    /// The store the UMBP server keeps under the pools, `dram` or none: what the pools
    /// held once they let go of it.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub store: String,
}

fn ipc() -> String {
    "ipc".into()
}

fn whole() -> f64 {
    1.0
}

fn always() -> bool {
    true
}

/// The share group of a rank's device pool: the ranks of one group copy from each other's
/// pools. Its parts are compared as they are, so no address or group name can read as
/// another group's.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) enum ShareGroup {
    /// With the `ipc` transport: a group of one UMBP server on one node.
    Ipc {
        node: String,
        address: String,
        group: String,
    },
    /// With `fabric`: the group alone, which spans the trays whose servers peer.
    Fabric { group: String },
}

impl KvEventSource {
    /// The share group of the rank: its node, UMBP server and group, or with the `fabric`
    /// transport its group alone, which spans the trays whose servers peer. A rank that
    /// does not copy in what its group shares (`fetch` off) is in one too: its pool still
    /// publishes its blocks, and the other ranks of the group copy from it.
    pub(crate) fn share_group(&self) -> Option<ShareGroup> {
        let pool = self.shared_pool()?;
        let group = pool.group.clone();
        if pool.transport == "fabric" {
            return Some(ShareGroup::Fabric { group });
        }
        Some(self.server_group(pool))
    }

    /// The store under the pools of the rank's share group, if its UMBP server keeps one:
    /// by the rank's node, server and group, also where the group spans trays (`fabric`),
    /// as each tray's server keeps its own store. An ATOM engine reports a store with
    /// `ipc` only: its connector refuses the setting with `fabric`.
    pub(crate) fn store_group(&self) -> Option<ShareGroup> {
        let pool = self.shared_pool().filter(|pool| pool.store == "dram")?;
        Some(self.server_group(pool))
    }

    /// The rank's pool, if it is in a share group.
    fn shared_pool(&self) -> Option<&KvPoolReport> {
        (self.kv_pool.as_ref()).filter(|pool| pool.backend == "umbp_pool" && !pool.group.is_empty())
    }

    /// The group of `pool` on the rank's node and UMBP server.
    fn server_group(&self, pool: &KvPoolReport) -> ShareGroup {
        // A rank publishes on its own node, an IPC endpoint on the router's.
        let node = (self.endpoint.strip_prefix("tcp://"))
            .and_then(|bound| bound.rsplit_once(':'))
            .map_or("", |(host, _)| host);
        ShareGroup::Ipc {
            node: node.into(),
            address: pool.address.clone(),
            group: pool.group.clone(),
        }
    }

    /// Whether the rank keeps some of its blocks private. Its events do not say which of
    /// its blocks its group can copy, so a router counts none of them for its group.
    pub(crate) fn shares_part(&self) -> bool {
        (self.kv_pool.as_ref()).is_some_and(|pool| pool.share_ratio < 1.0)
    }

    /// Whether the rank copies in what the other pools of its share group hold.
    pub(crate) fn fetches(&self) -> bool {
        (self.kv_pool.as_ref()).is_some_and(|pool| pool.fetch)
    }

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
    profile: BackendProfile,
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
    let mut sources: BTreeMap<String, KvEventSource> =
        response.json().await.map_err(|e| format!("{url}: {e}"))?;
    if profile.block_size == BlockSizeSource::VllmMetrics && !sources.is_empty() {
        let block_size = vllm_block_size(client, base_url, api_key).await?;
        sources.values_mut().for_each(|s| s.block_size = block_size);
    }
    if profile.first_kv_batch_holds_events {
        sources
            .values_mut()
            .for_each(|s| s.first_batch_holds_events = true);
    }
    parse(sources, base_url).map_err(|e| format!("{url}: {e}"))
}

/// The tokens per block the vLLM worker at `base_url` hashes, from its `/metrics`.
async fn vllm_block_size(
    client: &reqwest::Client,
    base_url: &str,
    api_key: Option<&str>,
) -> Result<u32, String> {
    let url = format!("{}/metrics", base_url.trim_end_matches('/'));
    let metrics = get_text(client, &url, api_key)
        .await
        .ok_or_else(|| format!("{url}: unreadable"))?;
    block_size_of(&metrics)
        .map_err(|reason| format!("{url}: cannot parse vllm:cache_config_info: {reason}"))?
        .ok_or_else(|| format!("{url}: no vllm:cache_config_info block size"))
}

/// The tokens per block of `vllm:cache_config_info`, at least 1: a `BlockStored` holds
/// `effective_attention_block_size` tokens (`block_size` times the DCP world size), and
/// `block_size` stands in only where that is `None`. `Err` is why the parser rejects
/// the metric's lines.
fn block_size_of(metrics: &str) -> Result<Option<u32>, String> {
    let info = "vllm:cache_config_info";
    let size = PrometheusText::parse(metrics, &[info])?
        .samples(info)
        .find_map(|(labels, _)| {
            let label = |name| labels.get(name).filter(|&v| v != "None");
            let size = label("effective_attention_block_size").or_else(|| label("block_size"));
            size?.parse().ok()
        })
        .filter(|&size| size > 0);
    Ok(size)
}

/// Every rank's source in `body`, what `/kv_event_sources` answers, as the worker at
/// `worker_url` reports them: an ATOM gRPC worker's GetServerInfo carries that body. An
/// empty one, of a server that fills none in, names no source.
pub fn from_body(body: &str, worker_url: &str) -> Result<BTreeMap<u32, KvEventSource>, String> {
    if body.is_empty() {
        return Ok(BTreeMap::new());
    }
    let sources = serde_json::from_str(body).map_err(|e| e.to_string())?;
    parse(sources, worker_url)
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
    use crate::config::BackendType;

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
            // A gRPC worker's URL names its host as an HTTP worker's does.
            (
                "tcp://*:5557",
                "grpc://10.1.2.3:9000",
                "tcp://10.1.2.3:5557",
            ),
            (
                "tcp://0.0.0.0:5558",
                "grpc://[fd00::1]:9000",
                "tcp://[fd00::1]:5558",
            ),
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
    fn vllm_block_size_is_the_effective_attention_block_size() {
        let info = |labels: &str| format!("vllm:cache_config_info{{{labels}}} 1.0");
        for (labels, want) in [
            // As vLLM 8d0f05a0c exports it, trimmed.
            (
                r#"_block_size_resolved="True",block_size="128",effective_attention_block_size="128",engine="0",hash_block_size="None",mamba_block_size="None",user_specified_block_size="True""#,
                Some(128),
            ),
            // DCP: a stored block spans `block_size` tokens on each of the DCP ranks.
            (
                r#"block_size="64",effective_attention_block_size="256",engine="0""#,
                Some(256),
            ),
            // Prometheus leaves label order free: look-alikes may come first.
            (
                r#"hash_block_size="16",mamba_block_size="32",max_effective_attention_block_size="8",effective_attention_block_size="512",block_size="128""#,
                Some(512),
            ),
            (
                r#"block_size="128",effective_attention_block_size="None""#,
                Some(128),
            ),
            (r#"_block_size_resolved="True",block_size="128""#, Some(128)),
            (
                r#"max_effective_attention_block_size="8",block_size="128""#,
                Some(128),
            ),
            (
                r#"hash_block_size="16",mamba_block_size="32",user_specified_block_size="True""#,
                None,
            ),
            (
                r#"block_size="None",effective_attention_block_size="None""#,
                None,
            ),
            (r#"block_size="0""#, None),
        ] {
            assert_eq!(block_size_of(&info(labels)), Ok(want), "{labels}");
        }
        let other = r#"vllm:cache_config_info_total{block_size="16"} 1.0"#;
        assert_eq!(block_size_of(other), Ok(None));
        // A histogram with a negative sum, which the parser refuses, beside it.
        let histogram = "# TYPE vllm:request_queue_time_seconds histogram\n\
                         vllm:request_queue_time_seconds_sum{engine=\"0\"} -5.5\n\
                         vllm:request_queue_time_seconds_bucket{engine=\"0\",le=\"+Inf\"} 2.0\n\
                         vllm:request_queue_time_seconds_count{engine=\"0\"} 2.0\n";
        let body = format!("{histogram}{}\n", info(r#"block_size="128",engine="0""#));
        assert_eq!(block_size_of(&body), Ok(Some(128)));
    }

    /// A worker serving `sources` at `/kv_event_sources` and `metrics`, if any, at `/metrics`.
    async fn serve(sources: serde_json::Value, metrics: Option<&'static str>) -> String {
        use axum::routing::get;
        let mut app = axum::Router::new().route(
            "/kv_event_sources",
            get(move || async move { axum::Json(sources) }),
        );
        if let Some(metrics) = metrics {
            app = app.route("/metrics", get(move || async move { metrics }));
        }
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base_url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await });
        base_url
    }

    #[tokio::test]
    async fn each_vllm_rank_is_found_at_its_kv_event_sources() {
        // vLLM serves each publisher's resolved KVEventsConfig, with no block size.
        let config = |endpoint, replay| {
            json!({"enable_kv_cache_events": true, "publisher": "zmq", "endpoint": endpoint,
                "replay_endpoint": replay, "buffer_steps": 10000, "hwm": 100000,
                "max_queue_size": 100000, "topic": "kv"})
        };
        let sources = json!({"0": config("tcp://*:5557", json!("tcp://*:5567")),
            "1": config("tcp://10.0.0.5:41234", json!(null))});
        let metrics = r#"vllm:cache_config_info{block_size="64",effective_attention_block_size="128",engine="0"} 1.0"#;
        let base_url = serve(sources.clone(), Some(metrics)).await;
        let client = reqwest::Client::new();
        let found = fetch(&client, &base_url, None, BackendType::Vllm.into())
            .await
            .unwrap();
        let want = |endpoint: &str, replay: Option<&str>| KvEventSource {
            endpoint: endpoint.into(),
            topic: "kv".into(),
            block_size: 128,
            replay_endpoint: replay.map(Into::into),
            offload: None,
            kv_pool: None,
            // A vLLM publisher's first batch holds events; ATOM's is its startup clear.
            first_batch_holds_events: true,
        };
        assert_eq!(
            found[&0],
            want("tcp://127.0.0.1:5557", Some("tcp://127.0.0.1:5567"))
        );
        assert_eq!(found[&1], want("tcp://10.0.0.5:41234", None));
        assert_eq!(found.len(), 2);
        // Another backend reports its block size or none.
        assert!(fetch(&client, &base_url, None, BackendType::Atom.into())
            .await
            .is_err());
        let no_metrics = serve(sources, None).await;
        assert!(fetch(&client, &no_metrics, None, BackendType::Vllm.into())
            .await
            .is_err());
        // An ATOM worker's sources carry their block size, and their seq 0 is a startup clear.
        let atom = json!({"0": {"endpoint": "tcp://*:5557", "topic": "kv", "block_size": 16}});
        let atom = serve(atom, None).await;
        let atom = fetch(&client, &atom, None, BackendType::Atom.into())
            .await
            .unwrap();
        assert_eq!(
            (atom[&0].block_size, atom[&0].first_batch_holds_events),
            (16, false)
        );
        // KV events off: nothing to follow, and no block size to read.
        let off = serve(json!({}), None).await;
        let off = fetch(&client, &off, None, BackendType::Vllm.into())
            .await
            .unwrap();
        assert!(off.is_empty());
    }

    #[tokio::test]
    async fn a_block_size_the_parser_rejects_is_told_with_the_worker_and_the_reason() {
        let sources = json!({"0": {"endpoint": "tcp://*:5557", "topic": "kv"}});
        // A blank inside the label block, which the parser does not take.
        let metrics = r#"vllm:cache_config_info{block_size="64", engine="0"} 1.0"#;
        let base_url = serve(sources, Some(metrics)).await;
        let error = fetch(
            &reqwest::Client::new(),
            &base_url,
            None,
            BackendType::Vllm.into(),
        )
        .await
        .unwrap_err();
        let reason = "expected labelname at column 40 of `vllm_cache_config_info{block_size=\"64\", engine=\"0\"} 1.0`";
        assert_eq!(
            error,
            format!("{base_url}/metrics: cannot parse vllm:cache_config_info: {reason}")
        );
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

    #[test]
    fn a_body_reads_as_the_route_s_answer_and_an_empty_one_names_no_source() {
        let body = r#"{"1": {"endpoint": "tcp://*:5558", "topic": "kv", "block_size": 16,
            "kv_pool": {"backend": "umbp_pool", "group": "atom-5f0e3c9a2b7d41e6"}}}"#;
        let sources = from_body(body, "grpc://10.1.2.3:9000").unwrap();
        assert_eq!(sources.keys().copied().collect::<Vec<_>>(), [1]);
        assert_eq!(sources[&1].endpoint, "tcp://10.1.2.3:5558");
        // The rank's shared device pool is in the same body, and read as over HTTP.
        let pool = sources[&1].kv_pool.as_ref().map(|pool| pool.group.as_str());
        assert_eq!(pool, Some("atom-5f0e3c9a2b7d41e6"));
        assert!(from_body("{}", "grpc://h:9000").unwrap().is_empty());
        assert!(from_body("", "grpc://h:9000").unwrap().is_empty());
        assert!(from_body("[]", "grpc://h:9000").is_err());
        assert!(from_body(
            r#"{"0": {"endpoint": "tcp://*:1", "block_size": 0}}"#,
            "grpc://h:1"
        )
        .is_err());
    }

    /// Ranks share a group on one node, server and group, whether they share all their
    /// blocks or part of them, and whether or not they copy in their group's.
    #[test]
    fn ranks_share_a_group_on_one_node_server_and_group() {
        let source = |endpoint: &str, worker: &str, pool| {
            let source = json!({"0": {"endpoint": endpoint, "block_size": 16, "kv_pool": pool}});
            let sources = parse(serde_json::from_value(source).unwrap(), worker).unwrap();
            sources.into_values().next().unwrap()
        };
        let group =
            |endpoint: &str, worker: &str, pool| source(endpoint, worker, pool).share_group();
        let group_of = |worker: &str, pool| group("tcp://*:5557", worker, pool);
        let pool = json!({"backend": "umbp_pool", "address": "unix:///tmp/umbp-l1/server.sock",
            "group": "atom-5f0e3c9a2b7d41e6"});
        let here = group("tcp://*:5557", "http://10.1.2.3:8000", pool.clone());
        let ipc = |node: &str, address: &str, group: &str| {
            Some(ShareGroup::Ipc {
                node: node.into(),
                address: address.into(),
                group: group.into(),
            })
        };
        let address = "unix:///tmp/umbp-l1/server.sock";
        assert_eq!(here, ipc("10.1.2.3", address, "atom-5f0e3c9a2b7d41e6"));
        // A delimiter in an address or a group does not make two groups one: the parts
        // `a|b` + `c` and `a` + `b|c` are other groups.
        let named = |address: &str, group: &str| {
            let pool = json!({"backend": "umbp_pool", "address": address, "group": group});
            group_of("http://10.1.2.3:8000", pool)
        };
        assert_ne!(named("a|b", "c"), named("a", "b|c"));
        assert_eq!(named("a|b", "c"), ipc("10.1.2.3", "a|b", "c"));
        assert_ne!(
            group("tcp://*:5557", "http://10.1.2.4:8000", pool.clone()),
            here
        );
        assert_eq!(
            group("tcp://10.1.2.3:5558", "http://node-7:8000", pool.clone()),
            here
        );
        assert!(group("ipc:///tmp/kv_0", "http://10.1.2.3:8000", pool.clone()).is_some());
        let altered = |field: &str, value: serde_json::Value| {
            let mut pool = pool.clone();
            pool[field] = value;
            group("tcp://*:5557", "http://10.1.2.3:8000", pool)
        };
        assert_ne!(altered("group", json!("atom-other")), here);
        assert_eq!(altered("share_ratio", json!(0.5)), here);
        assert_eq!(altered("fetch", json!(false)), here);
        for (field, value) in [("backend", json!("lmcache")), ("group", json!(""))] {
            assert_eq!(altered(field, value), None, "{field}");
        }
        // A FABRIC group spans the trays whose servers peer: one group on whichever node
        // and at whichever address, and another than an `ipc` pool's of the same name.
        let tray = |worker: &str, address: &str, group: &str| {
            let pool = json!({"backend": "umbp_pool", "address": address, "group": group,
                "transport": "fabric"});
            group_of(worker, pool)
        };
        let group_a = tray("http://10.0.0.10:8000", "10.0.0.10:29620", "v41:atom-5f0e");
        let fabric = ShareGroup::Fabric {
            group: "v41:atom-5f0e".into(),
        };
        assert_eq!(group_a, Some(fabric));
        // An `ipc` group named like a FABRIC one is another group.
        assert_ne!(named("", "fabric"), group_a);
        let group_b = tray("http://10.0.0.11:8000", "10.0.0.11:29620", "v41:atom-5f0e");
        assert_eq!(group_b, group_a);
        let other = tray("http://10.0.0.11:8000", "10.0.0.11:29620", "v42:atom-5f0e");
        assert_ne!(other, group_a);
        let local = json!({"backend": "umbp_pool", "address": "10.0.0.10:29620",
            "group": "v41:atom-5f0e"});
        assert_ne!(group_of("http://10.0.0.10:8000", local), group_a);
        // The store under the pools is its server's: the share group of an `ipc` pool, and
        // each tray's own under a FABRIC group (a report no ATOM engine sends today: its
        // connector refuses a store with `fabric`). A pool that reports none has none.
        let store = |worker: &str, address: &str, transport: &str, store: &str| {
            let pool = json!({"backend": "umbp_pool", "address": address, "group": "g",
                "transport": transport, "store": store});
            let source = source("tcp://*:5557", worker, pool);
            (source.store_group(), source.share_group())
        };
        let (kept, shared) = store("http://10.0.0.10:8000", "unix:///a", "ipc", "dram");
        let server = |node: &str, address: &str| {
            Some(ShareGroup::Ipc {
                node: node.into(),
                address: address.into(),
                group: "g".into(),
            })
        };
        assert_eq!(kept, server("10.0.0.10", "unix:///a"));
        assert_eq!(kept, shared);
        let none = store("http://10.0.0.10:8000", "unix:///a", "ipc", "");
        assert_eq!(none, (None, shared));
        let tray_a = store("http://10.0.0.10:8000", "10.0.0.10:29620", "fabric", "dram");
        let tray_b = store("http://10.0.0.11:8000", "10.0.0.11:29620", "fabric", "dram");
        assert_eq!(tray_a.1, tray_b.1);
        assert_ne!(tray_a.0, tray_b.0);
        assert_eq!(tray_a.0, server("10.0.0.10", "10.0.0.10:29620"));
        let unshared = json!({"backend": "lmcache", "group": "g", "store": "dram"});
        let unshared = source("tcp://*:5557", "http://10.0.0.10:8000", unshared);
        assert_eq!(unshared.store_group(), None);
        let part = |ratio| {
            let pool = json!({"backend": "umbp_pool", "group": "g", "share_ratio": ratio});
            source("tcp://*:5557", "http://10.1.2.3:8000", pool).shares_part()
        };
        assert_eq!((part(json!(0.5)), part(json!(1.0))), (true, false));
        let fetches = |fetch| {
            let pool = json!({"backend": "umbp_pool", "group": "g", "fetch": fetch});
            source("tcp://*:5557", "http://10.1.2.3:8000", pool).fetches()
        };
        assert_eq!((fetches(json!(true)), fetches(json!(false))), (true, false));
        let none = source("tcp://*:5557", "http://10.1.2.3:8000", json!(null));
        assert!(!none.fetches());
        assert_eq!(
            group("tcp://*:5557", "http://10.1.2.3:8000", json!(null)),
            None
        );
    }

    /// A rank reports the device pool it shares; a field it leaves out is ATOM's default,
    /// and a rank without a shared pool reports none.
    #[test]
    fn a_rank_reports_its_shared_device_pool() {
        let pool_of = |pool| {
            let source =
                json!({"0": {"endpoint": "tcp://*:5557", "block_size": 16, "kv_pool": pool}});
            let sources = parse(
                serde_json::from_value(source).unwrap(),
                "http://10.1.2.3:8000",
            );
            sources.unwrap().into_values().next().unwrap().kv_pool
        };
        let reported = pool_of(json!({"backend": "umbp_pool",
            "address": "unix:///tmp/umbp-l1/server.sock", "group": "atom-5f0e3c9a2b7d41e6",
            "share_ratio": 0.5, "fetch": false, "store": "dram"}));
        let pool = KvPoolReport {
            backend: "umbp_pool".into(),
            address: "unix:///tmp/umbp-l1/server.sock".into(),
            group: "atom-5f0e3c9a2b7d41e6".into(),
            transport: "ipc".into(),
            share_ratio: 0.5,
            fetch: false,
            store: "dram".into(),
        };
        assert_eq!(reported, Some(pool));
        let fabric = pool_of(json!({"backend": "umbp_pool", "address": "10.0.0.10:29620",
            "group": "v41:atom-5f0e3c9a2b7d41e6", "transport": "fabric"}));
        assert_eq!(fabric.unwrap().transport, "fabric");
        // A report from before the transport was in it is of an `ipc` pool.
        let defaults = pool_of(json!({"backend": "umbp_pool"})).unwrap();
        assert_eq!(defaults.transport, "ipc");
        assert_eq!((defaults.share_ratio, defaults.fetch), (1.0, true));
        // A server without a store under its pools reports none, and the router shows none.
        assert_eq!(defaults.store, "");
        assert!(!serde_json::to_string(&defaults).unwrap().contains("store"));
        assert_eq!(
            (defaults.address.as_str(), defaults.group.as_str()),
            ("", "")
        );
        assert_eq!(pool_of(json!(null)), None);
    }
}
