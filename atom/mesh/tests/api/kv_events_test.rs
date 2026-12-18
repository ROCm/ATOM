//! With `--kv-events`, a worker registered through `/workers`, or each rank of a DP-aware
//! one, is followed at the endpoint it reports at `/kv_event_sources`, or the one declared
//! for it, until it is removed, as `/kv_events/sources` shows, reading meanwhile the Mooncake Store it
//! reports offloading to, as `/kv_storage/sources` shows, and `cache_aware` places
//! requests by the blocks it holds. The batches are ATOM's own, from the decoder's samples.

use std::{
    collections::HashMap,
    path::Path,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};

use axum::{
    body::Body,
    extract::{Query, Request},
    http::{header::CONTENT_TYPE, StatusCode},
    routing::get,
    Json, Router,
};
use bytes::Bytes;
use mesh::{
    config::BackendType,
    tokenizer::{traits::Tokenizer, HuggingFaceTokenizer},
};
use serde_json::{json, Map, Value};
use tower::ServiceExt;
use zeromq::{PubSocket, Socket, SocketSend, ZmqMessage};

use crate::common::{
    mock_worker::{HealthStatus, MockWorker, MockWorkerConfig, WorkerType},
    AppTestContext, TestRouterConfig,
};

const SAMPLES: &str = include_str!("../fixtures/kv_events/samples.jsonl");
const VLLM_SAMPLES: &str = include_str!("../fixtures/kv_events/vllm_samples.jsonl");
const VLLM_DSV41_SAMPLES: &str = include_str!("../fixtures/kv_events/vllm_dsv41_samples.jsonl");
/// A DeepSeek-V4.1 prefill rank's batches as its publisher sent them (DP rank 1).
const VLLM_DSV41_CAPTURE: &str = include_str!("../fixtures/kv_events/vllm_dsv41_capture.jsonl");

fn sample(name: &str) -> Bytes {
    let sample = (SAMPLES.lines())
        .chain(VLLM_SAMPLES.lines())
        .chain(VLLM_DSV41_SAMPLES.lines())
        .chain(VLLM_DSV41_CAPTURE.lines())
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .find(|sample| sample["name"] == name)
        .unwrap();
    let hex = sample["payload"].as_str().unwrap();
    let byte = |i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap();
    (0..hex.len()).step_by(2).map(byte).collect()
}

async fn publish(publisher: &mut PubSocket, seq: u64, payload: Bytes) {
    let mut message = ZmqMessage::from(Bytes::new());
    message.push_back(Bytes::copy_from_slice(&seq.to_be_bytes()));
    message.push_back(payload);
    publisher.send(message).await.unwrap();
}

async fn call(app: &Router, method: &str, uri: &str, body: Option<Value>) -> (StatusCode, Value) {
    let body = body.map_or_else(Body::empty, |body| Body::from(body.to_string()));
    let request = Request::builder()
        .method(method)
        .uri(uri)
        .header(CONTENT_TYPE, "application/json")
        .body(body)
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    (status, serde_json::from_slice(&body).unwrap_or(Value::Null))
}

/// `/kv_events/sources` once `done` holds for it. With a publisher, a clear is published at
/// seq 0 meanwhile, as an ATOM publisher's startup clear: a subscription misses what is
/// published before it arrives. A vLLM publisher sends no such clear; of the mock vLLM
/// workers here it only tells that the subscription has arrived.
async fn sources_once(
    app: &Router,
    mut publisher: Option<&mut PubSocket>,
    done: impl Fn(&Value) -> bool,
) -> Value {
    let mut sources = Value::Null;
    for _ in 0..1500 {
        if let Some(publisher) = publisher.as_deref_mut() {
            publish(publisher, 0, sample("startup_clear")).await;
        }
        let (status, body) = call(app, "GET", "/kv_events/sources", None).await;
        assert_eq!(status, StatusCode::OK);
        sources = body;
        if done(&sources) {
            return sources;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let (_, workers) = call(app, "GET", "/workers", None).await;
    panic!("timed out at {sources}; workers {workers}");
}

async fn storage_once(app: &Router, done: impl Fn(&Value) -> bool) -> Value {
    for _ in 0..1500 {
        let (status, sources) = call(app, "GET", "/kv_storage/sources", None).await;
        assert_eq!(status, StatusCode::OK);
        if done(&sources) {
            return sources;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("timed out at /kv_storage/sources");
}

/// Once every step of the registration `created` ran: its job's status goes then.
async fn registered(app: &Router, created: &Value) {
    let uri = format!("/workers/{}", created["worker_id"].as_str().unwrap());
    for _ in 0..1500 {
        let (_, worker) = call(app, "GET", &uri, None).await;
        if worker["job_status"].is_null() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("timed out registering at {uri}");
}

/// A Mooncake master's admin service, its port, holding every key but the taint key,
/// which it holds when `tainted`, and keeping the keys of each request in `asked`.
async fn mooncake_admin(
    tainted: Arc<AtomicBool>,
    asked: Arc<Mutex<Vec<String>>>,
    delay: Duration,
) -> u16 {
    let answer = move |Query(query): Query<HashMap<String, String>>| {
        let tainted = tainted.load(Ordering::Relaxed);
        asked.lock().unwrap().push(query["keys"].clone());
        async move {
            tokio::time::sleep(delay).await;
            let held = |key: &str| key != "atomkv/store-tainted" || tainted;
            let state = |key: &str| match held(key) {
                true => json!({"ok": true, "values": [{"size_": 4096}]}),
                false => json!({"ok": false, "error": "OBJECT_NOT_FOUND", "values": null}),
            };
            let keys = query["keys"].split(',');
            let data: Map<String, Value> = keys.map(|key| (key.into(), state(key))).collect();
            Json(json!({"success": true, "data": data}))
        }
    };
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let admin = Router::new().route("/batch_query_keys", get(answer));
    tokio::spawn(async move { axum::serve(listener, admin).await });
    port
}

// The worker's tokenizer job may block a thread while it tries to download.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_registered_worker_is_followed_until_removed() {
    let mut publisher = PubSocket::new();
    let bound = publisher.bind("tcp://127.0.0.1:0").await.unwrap();
    let port = bound.to_string().rsplit_once(':').unwrap().1.to_string();
    let mut worker = MockWorker::new(MockWorkerConfig {
        port: 0,
        worker_type: WorkerType::Regular,
        health_status: HealthStatus::Healthy,
        response_delay_ms: 0,
        fail_rate: 0.0,
    });
    let url = worker.start().await.unwrap();
    let source = json!({"endpoint": format!("tcp://*:{port}"), "topic": "", "block_size": 4});
    worker.set_kv_event_sources(json!({"0": source})).await;
    let mut config = TestRouterConfig::random(3990);
    config.kv_events = true;
    let ctx = AppTestContext::new_with_config(config, vec![]).await;
    let app = ctx.create_app().await;

    let (status, _) = call(&app, "POST", "/workers", Some(json!({"url": url}))).await;
    assert!(status.is_success(), "{status}");
    let joined = |sources: &Value| sources[0]["batches"].as_u64() > Some(0);
    let sources = sources_once(&app, Some(&mut publisher), joined).await;
    let endpoint = format!("tcp://127.0.0.1:{port}");
    let want = json!({"worker": url, "endpoint": endpoint, "dp_rank": 0, "block_size": 4,
        "connected": true, "trust": "exact"});
    for (key, value) in want.as_object().unwrap() {
        assert_eq!(&sources[0][key], value, "{key}");
    }

    publish(&mut publisher, 1, sample("stored_root")).await;
    let sources = sources_once(&app, None, |sources| sources[0]["last_seq"] == 1).await;
    assert_eq!(sources[0]["stored_blocks"], 2);
    assert_eq!(sources[0]["trust"], "exact");

    let (_, workers) = call(&app, "GET", "/workers", None).await;
    let id = workers["workers"][0]["id"].as_str().unwrap();
    let (status, _) = call(&app, "DELETE", &format!("/workers/{id}"), None).await;
    assert!(status.is_success(), "{status}");
    sources_once(&app, None, |sources| sources == &json!([])).await;
    ctx.shutdown().await;
    worker.stop().await;
}

/// A vLLM worker serves its publishers' configs at `/kv_event_sources`, with no block
/// size: the router reads it from `/metrics`. A single-rank server launched as DP rank 1
/// (`--data-parallel-rank 1`) is followed at that rank's only source.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_vllm_worker_is_followed_at_its_kv_event_sources() {
    let mut publisher = PubSocket::new();
    let bound = publisher.bind("tcp://127.0.0.1:0").await.unwrap();
    let port = bound.to_string().rsplit_once(':').unwrap().1.to_string();
    let mut worker = MockWorker::new(MockWorkerConfig {
        port: 0,
        worker_type: WorkerType::Regular,
        health_status: HealthStatus::Healthy,
        response_delay_ms: 0,
        fail_rate: 0.0,
    });
    let url = worker.start().await.unwrap();
    let source = json!({"enable_kv_cache_events": true, "publisher": "zmq",
        "endpoint": format!("tcp://*:{port}"), "replay_endpoint": null, "buffer_steps": 10000,
        "hwm": 100000, "max_queue_size": 100000, "topic": ""});
    worker.set_kv_event_sources(json!({"1": source})).await;
    worker
        .set_metrics(
            r#"vllm:cache_config_info{block_size="64",effective_attention_block_size="128",engine="0"} 1.0"#,
        )
        .await;
    let mut config = TestRouterConfig::random(3994);
    config.backend = BackendType::Vllm;
    config.kv_events = true;
    let ctx = AppTestContext::new_with_config(config, vec![]).await;
    let app = ctx.create_app().await;

    let (status, _) = call(&app, "POST", "/workers", Some(json!({"url": url}))).await;
    assert!(status.is_success(), "{status}");
    // The startup clears published meanwhile are rank 0's: dropped, they show the
    // subscription receives.
    let joined = |sources: &Value| sources[0]["dropped_batches"].as_u64() > Some(0);
    let sources = sources_once(&app, Some(&mut publisher), joined).await;
    let want = json!({"worker": url, "endpoint": format!("tcp://127.0.0.1:{port}"),
        "dp_rank": 1, "block_size": 128, "connected": true});
    for (key, value) in want.as_object().unwrap() {
        assert_eq!(&sources[0][key], value, "{key}");
    }
    // The capture is rank 0's: its last byte, the batch's data_parallel_rank, made 1.
    let mut payload = sample("cleared_then_stored_root").to_vec();
    *payload.last_mut().unwrap() = 1;
    publish(&mut publisher, 1, payload.into()).await;
    let sources = sources_once(&app, None, |sources| sources[0]["last_seq"] == 1).await;
    assert_eq!(sources[0]["stored_blocks"], 26, "{sources}");
    ctx.shutdown().await;
    worker.stop().await;
}

/// A vLLM server with two DP ranks serves both ranks' sources. Registered without
/// `--dp-aware` it is one worker, which follows one rank: the router warns to register
/// it DP-aware and follows none of the two, not rank 0 alone.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_vllm_dp_server_registered_without_dp_aware_is_not_followed() {
    let mut worker = MockWorker::new(MockWorkerConfig {
        port: 0,
        worker_type: WorkerType::Regular,
        health_status: HealthStatus::Healthy,
        response_delay_ms: 0,
        fail_rate: 0.0,
    });
    let url = worker.start().await.unwrap();
    // As vLLM's DP2 server answers: each rank's port is the configured one plus its rank.
    let source = |port: u16| {
        json!({"enable_kv_cache_events": true, "publisher": "zmq",
            "endpoint": format!("tcp://*:{port}"), "replay_endpoint": null, "buffer_steps": 10000,
            "hwm": 100000, "max_queue_size": 100000, "topic": "kv"})
    };
    worker
        .set_kv_event_sources(json!({"0": source(18760), "1": source(18761)}))
        .await;
    worker
        .set_metrics(
            r#"vllm:cache_config_info{block_size="128",effective_attention_block_size="128",engine="0"} 1.0"#,
        )
        .await;
    let mut config = TestRouterConfig::random(3995);
    config.backend = BackendType::Vllm;
    config.kv_events = true;
    let ctx = AppTestContext::new_with_config(config, vec![]).await;
    let app = ctx.create_app().await;

    let (status, created) = call(&app, "POST", "/workers", Some(json!({"url": url}))).await;
    assert!(status.is_success(), "{status}");
    // The job's status goes once every step of the registration ran, this one included.
    registered(&app, &created).await;
    let uri = format!("/workers/{}", created["worker_id"].as_str().unwrap());
    let (status, worker_info) = call(&app, "GET", &uri, None).await;
    assert_eq!(status, StatusCode::OK, "{worker_info}");
    assert_eq!(worker_info["url"], url, "{worker_info}");
    assert!(worker_info["job_status"].is_null(), "{worker_info}");
    let (status, sources) = call(&app, "GET", "/kv_events/sources", None).await;
    assert_eq!((status, sources), (StatusCode::OK, json!([])));
    ctx.shutdown().await;
    worker.stop().await;
}

/// A source declared to the router (`--kv-event-source`) is followed in place of the
/// worker's report: the worker is asked neither for its sources nor, a vLLM one, for its
/// block size. So is a worker followed that could answer neither, as a vLLM one reached
/// over gRPC, whose engine starts no HTTP server.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_declared_kv_event_source_is_followed_in_place_of_the_workers_report() {
    let mut publisher = PubSocket::new();
    let bound = publisher.bind("tcp://127.0.0.1:0").await.unwrap();
    let port = bound.to_string().rsplit_once(':').unwrap().1.to_string();
    let mut worker = MockWorker::new(MockWorkerConfig {
        port: 0,
        worker_type: WorkerType::Regular,
        health_status: HealthStatus::Healthy,
        response_delay_ms: 0,
        fail_rate: 0.0,
    });
    let url = worker.start().await.unwrap();
    // The worker reports rank 0 at an endpoint nothing publishes at, and serves no
    // /metrics: read, its report would fail for the block size.
    let reported = json!({"enable_kv_cache_events": true, "publisher": "zmq",
        "endpoint": "tcp://*:9", "replay_endpoint": null, "topic": ""});
    worker.set_kv_event_sources(json!({"0": reported})).await;
    let declared = json!({"worker": url, "rank": 1, "endpoint": format!("tcp://*:{port}"),
        "block_size": 128});
    let mut config = TestRouterConfig::random(3998);
    config.backend = BackendType::Vllm;
    config.kv_events = true;
    config.kv_event_sources = vec![serde_json::from_value(declared).unwrap()];
    let ctx = AppTestContext::new_with_config(config, vec![]).await;
    let app = ctx.create_app().await;

    let (status, _) = call(&app, "POST", "/workers", Some(json!({"url": url}))).await;
    assert!(status.is_success(), "{status}");
    // The startup clears published meanwhile are rank 0's: dropped, they show the
    // subscription receives.
    let joined = |sources: &Value| sources[0]["dropped_batches"].as_u64() > Some(0);
    let sources = sources_once(&app, Some(&mut publisher), joined).await;
    assert_eq!(sources.as_array().map(Vec::len), Some(1), "{sources}");
    let want = json!({"worker": url, "endpoint": format!("tcp://127.0.0.1:{port}"),
        "dp_rank": 1, "block_size": 128, "connected": true});
    for (key, value) in want.as_object().unwrap() {
        assert_eq!(&sources[0][key], value, "{key}");
    }
    // The captures are rank 0's: their last byte, the batch's data_parallel_rank, made 1.
    let of_rank_1 = |name: &str| {
        let mut payload = sample(name).to_vec();
        *payload.last_mut().unwrap() = 1;
        Bytes::from(payload)
    };
    // The stream is read as a vLLM publisher's, for the router is started for vLLM: its
    // seq 0, which the subscription missed, held events, so a batch at seq 1 with no
    // clear in it leaves the rank's cache known in part. Read as ATOM's, whose seq 0 is
    // the startup clear, it would be known whole.
    publish(&mut publisher, 1, of_rank_1("stored_child")).await;
    let sources = sources_once(&app, None, |sources| sources[0]["last_seq"] == 1).await;
    assert_eq!(sources[0]["trust"], "partial", "{sources}");
    // That batch's store is of a decode step, in blocks of another size than the 128
    // tokens declared: it is dropped and counted, where a reported size would be the
    // engine's own.
    assert_eq!(sources[0]["dropped_events"]["block_size"], 1, "{sources}");
    assert_eq!(sources[0]["stored_blocks"], 0, "{sources}");
    // A clear, then a root store of 26 blocks: from the clear on the cache is known whole.
    publish(&mut publisher, 2, of_rank_1("cleared_then_stored_root")).await;
    let sources = sources_once(&app, None, |sources| sources[0]["last_seq"] == 2).await;
    assert_eq!(sources[0]["trust"], "exact", "{sources}");
    assert_eq!(sources[0]["stored_blocks"], 26, "{sources}");
    ctx.shutdown().await;
    worker.stop().await;
}

/// Of a hybrid model on vLLM, as DeepSeek-V4.1 with its six KV cache groups, the worker's
/// full-attention group is followed, the fifth: `/kv_events/sources` names it once a
/// store has, and counts the other groups' events as dropped.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_hybrid_vllm_models_full_attention_group_is_followed() {
    let mut publisher = PubSocket::new();
    let bound = publisher.bind("tcp://127.0.0.1:0").await.unwrap();
    let port = bound.to_string().rsplit_once(':').unwrap().1.to_string();
    let mut worker = MockWorker::new(MockWorkerConfig {
        port: 0,
        worker_type: WorkerType::Regular,
        health_status: HealthStatus::Healthy,
        response_delay_ms: 0,
        fail_rate: 0.0,
    });
    let url = worker.start().await.unwrap();
    let source = json!({"enable_kv_cache_events": true, "publisher": "zmq",
        "endpoint": format!("tcp://*:{port}"), "replay_endpoint": null, "buffer_steps": 10000,
        "hwm": 100000, "max_queue_size": 100000, "topic": ""});
    worker.set_kv_event_sources(json!({"0": source})).await;
    worker
        .set_metrics(
            r#"vllm:cache_config_info{block_size="128",effective_attention_block_size="128",engine="0"} 1.0"#,
        )
        .await;
    let mut config = TestRouterConfig::random(3996);
    config.backend = BackendType::Vllm;
    config.kv_events = true;
    let ctx = AppTestContext::new_with_config(config, vec![]).await;
    let app = ctx.create_app().await;

    let (status, _) = call(&app, "POST", "/workers", Some(json!({"url": url}))).await;
    assert!(status.is_success(), "{status}");
    let joined = |sources: &Value| sources[0]["batches"].as_u64() > Some(0);
    let sources = sources_once(&app, Some(&mut publisher), joined).await;
    assert_eq!(sources[0]["block_size"], 128, "{sources}");
    assert_eq!(sources[0]["kv_cache_group"], Value::Null, "{sources}");

    // A prefill step and the session's next turn: three blocks of the full-attention
    // group, and a store and two removals of a sliding-window group.
    publish(&mut publisher, 1, sample("prefill_step_mla_attention")).await;
    publish(&mut publisher, 2, sample("next_turn_mla_attention")).await;
    let indexed = |sources: &Value| sources[0]["indexed_blocks"] == 3;
    let sources = sources_once(&app, None, indexed).await;
    let want = json!({"kv_cache_group": 4, "last_seq": 2, "stored_blocks": 3,
        "removed_blocks": 0, "dropped_events": {"group": 3}, "trust": "exact"});
    for (key, value) in want.as_object().unwrap() {
        assert_eq!(&sources[0][key], value, "{key}");
    }
    // The group's own removal is followed.
    publish(&mut publisher, 3, sample("eviction_mla_attention")).await;
    let sources = sources_once(&app, None, |sources| sources[0]["indexed_blocks"] == 2).await;
    assert_eq!(sources[0]["removed_blocks"], 1, "{sources}");
    ctx.shutdown().await;
    worker.stop().await;
}

/// An engine with KV events off serves `{}` at `/kv_event_sources`: its worker is
/// registered, and not followed.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_worker_whose_engine_has_kv_events_off_is_not_followed() {
    let mut worker = MockWorker::new(MockWorkerConfig {
        port: 0,
        worker_type: WorkerType::Regular,
        health_status: HealthStatus::Healthy,
        response_delay_ms: 0,
        fail_rate: 0.0,
    });
    let url = worker.start().await.unwrap();
    let mut config = TestRouterConfig::random(3993);
    config.kv_events = true;
    let ctx = AppTestContext::new_with_config(config, vec![]).await;
    let app = ctx.create_app().await;

    let (status, created) = call(&app, "POST", "/workers", Some(json!({"url": url}))).await;
    assert!(status.is_success(), "{status}");
    // The job's status goes once every step of the registration ran, this one included.
    let uri = format!("/workers/{}", created["worker_id"].as_str().unwrap());
    let mut registered = Value::Null;
    for _ in 0..1500 {
        let (status, worker) = call(&app, "GET", &uri, None).await;
        if status == StatusCode::OK && worker["job_status"].is_null() {
            registered = worker;
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(registered["url"], url, "{registered}");
    let (status, sources) = call(&app, "GET", "/kv_events/sources", None).await;
    assert_eq!((status, sources), (StatusCode::OK, json!([])));
    ctx.shutdown().await;
    worker.stop().await;
}

/// Each rank also reads the Mooncake Store it reports offloading to, with a pool whose
/// master answers and one whose master is down.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn each_rank_of_a_dp_aware_worker_is_followed_until_the_worker_is_removed() {
    let tainted = Arc::new(AtomicBool::new(false));
    let admin_port = mooncake_admin(tainted.clone(), Arc::default(), Duration::ZERO).await;
    let mut publishers = Vec::new();
    let mut ports = Vec::new();
    for _ in 0..2 {
        let mut publisher = PubSocket::new();
        let bound = publisher.bind("tcp://127.0.0.1:0").await.unwrap();
        ports.push(bound.to_string().rsplit_once(':').unwrap().1.to_string());
        publishers.push(publisher);
    }
    let mut worker = MockWorker::new(MockWorkerConfig {
        port: 0,
        worker_type: WorkerType::Regular,
        health_status: HealthStatus::Healthy,
        response_delay_ms: 0,
        fail_rate: 0.0,
    });
    let url = worker.start().await.unwrap();
    worker.set_dp_size(2).await;
    let offload = json!({"backend": "mooncake_store", "masters": ["127.0.0.2:50051", "127.0.0.1:50051"],
        "namespace": "atomkv1-0123456789abcdef01234567", "chunk_tokens": 64, "world": 1,
        "min_load_tokens": 512, "chain_check": "a1aef9c4be290e35c90734297b3e6c8a"});
    let source = |port: &str| {
        json!({"endpoint": format!("tcp://*:{port}"), "topic": "", "block_size": 4,
            "offload": offload})
    };
    worker
        .set_kv_event_sources(json!({"0": source(&ports[0]), "1": source(&ports[1])}))
        .await;
    let mut config = TestRouterConfig::random(3992);
    config.kv_events = true;
    config.dp_aware = true;
    config.mooncake_admin_port = admin_port;
    let ctx = AppTestContext::new_with_config(config, vec![]).await;
    let app = ctx.create_app().await;

    let (status, added) = call(&app, "POST", "/workers", Some(json!({"url": url}))).await;
    assert!(status.is_success(), "{status}");
    let connected = |sources: &Value| {
        let sources = sources.as_array().unwrap();
        sources.len() == 2 && sources.iter().all(|source| source["connected"] == true)
    };
    let sources = sources_once(&app, None, connected).await;
    for (rank, port) in ports.iter().enumerate() {
        let want = json!({"worker": format!("{url}@{rank}"), "dp_rank": rank,
            "endpoint": format!("tcp://127.0.0.1:{port}")});
        for (key, value) in want.as_object().unwrap() {
            assert_eq!(&sources[rank][key], value, "rank {rank} {key}");
        }
    }
    let read = |sources: &Value| sources[0]["readers"].as_array().map(Vec::len) == Some(2);
    let stores = storage_once(&app, read).await;
    assert_eq!(stores.as_array().map(Vec::len), Some(1));
    let want = json!({"id": "atom-mooncake-01234567", "chain_check_passed": true,
        "masters": ["127.0.0.1:50051", "127.0.0.2:50051"], "chunk_tokens": 64,
        "readers": [format!("{url}@0"), format!("{url}@1")]});
    for (key, value) in want.as_object().unwrap() {
        assert_eq!(&stores[0][key], value, "{key}");
    }
    let pools = &stores[0]["pools"];
    let admin = format!("http://127.0.0.1:{admin_port}");
    let up = json!({"master": "127.0.0.1:50051", "admin": admin, "tainted": false, "error": null});
    assert_eq!(pools[0], up);
    assert!(
        pools[1]["tainted"].is_null() && pools[1]["error"].is_string(),
        "{pools}"
    );
    tainted.store(true, Ordering::Relaxed);
    let (_, stores) = call(&app, "GET", "/kv_storage/sources", None).await;
    assert_eq!(stores[0]["pools"][0]["tainted"], true);

    let id = added["worker_id"].as_str().unwrap();
    let (status, _) = call(&app, "DELETE", &format!("/workers/{id}"), None).await;
    assert!(status.is_success(), "{status}");
    sources_once(&app, None, |sources| sources == &json!([])).await;
    storage_once(&app, |stores| stores == &json!([])).await;
    ctx.shutdown().await;
    worker.stop().await;
}

/// Under `--dp-aware-pools prefill` a prefill engine is registered as its ranks and a decode
/// engine as one worker, whose ranks' KV events are not followed, and which is removed
/// under its own URL.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_pool_left_out_of_dp_aware_pools_registers_its_engine_as_one_worker() {
    let mut engines = Vec::new();
    for worker_type in [WorkerType::Prefill, WorkerType::Decode] {
        let mut worker = MockWorker::new(MockWorkerConfig {
            port: 0,
            worker_type,
            health_status: HealthStatus::Healthy,
            response_delay_ms: 0,
            fail_rate: 0.0,
        });
        let url = worker.start().await.unwrap();
        worker.set_dp_size(2).await;
        engines.push((worker, url));
    }
    let (prefill, decode) = (engines[0].1.clone(), engines[1].1.clone());
    let source = json!({"endpoint": "tcp://127.0.0.1:1", "topic": "", "block_size": 4});
    engines[1]
        .0
        .set_kv_event_sources(json!({"0": source, "1": source}))
        .await;
    let mut config = TestRouterConfig::random(3989);
    config.kv_events = true;
    config.dp_aware = true;
    config.dp_aware_pools = vec!["prefill".to_string()];
    let ctx = AppTestContext::new_with_config(config, vec![]).await;
    let app = ctx.create_app().await;

    let mut decode_id = String::new();
    for (url, worker_type) in [(&prefill, "prefill"), (&decode, "decode")] {
        let body = json!({"url": url, "worker_type": worker_type});
        let (status, created) = call(&app, "POST", "/workers", Some(body)).await;
        assert!(status.is_success(), "{status}");
        registered(&app, &created).await;
        decode_id = created["worker_id"].as_str().unwrap().to_string();
    }
    let listed = |workers: &Value| {
        let mut urls: Vec<String> = workers["workers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|worker| worker["url"].as_str().unwrap().to_string())
            .collect();
        urls.sort();
        urls
    };
    let (_, workers) = call(&app, "GET", "/workers", None).await;
    let mut want = vec![
        decode.clone(),
        format!("{prefill}@0"),
        format!("{prefill}@1"),
    ];
    want.sort();
    assert_eq!(listed(&workers), want, "{workers}");
    // The decode engine reports two ranks; neither is followed.
    let (status, sources) = call(&app, "GET", "/kv_events/sources", None).await;
    assert_eq!((status, sources), (StatusCode::OK, json!([])));

    let (status, _) = call(&app, "DELETE", &format!("/workers/{decode_id}"), None).await;
    assert!(status.is_success(), "{status}");
    let mut left = Vec::new();
    for _ in 0..1500 {
        let (_, workers) = call(&app, "GET", "/workers", None).await;
        left = listed(&workers);
        if left.len() == 2 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(left, [format!("{prefill}@0"), format!("{prefill}@1")]);
    ctx.shutdown().await;
    for (mut worker, _) in engines {
        worker.stop().await;
    }
}

/// Registered again at its address, as a DP-aware service that restarted is, a worker
/// reads only the store its ranks report now: none when they leave it out, or report no
/// sources at all. An answer it cannot read changes nothing.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_worker_registered_again_reads_only_the_store_it_reports_now() {
    let admin_port = mooncake_admin(Arc::default(), Arc::default(), Duration::ZERO).await;
    let mut worker = MockWorker::new(MockWorkerConfig {
        port: 0,
        worker_type: WorkerType::Regular,
        health_status: HealthStatus::Healthy,
        response_delay_ms: 0,
        fail_rate: 0.0,
    });
    let url = worker.start().await.unwrap();
    worker.set_dp_size(2).await;
    let offload = json!({"backend": "mooncake_store", "masters": ["127.0.0.1:50051"],
        "namespace": "atomkv1-0123456789abcdef01234567", "chunk_tokens": 64, "world": 1,
        "min_load_tokens": 512, "chain_check": "a1aef9c4be290e35c90734297b3e6c8a"});
    let ranks = |offload: Option<&Value>| {
        let mut source = json!({"endpoint": "tcp://127.0.0.1:1", "topic": "", "block_size": 4});
        if let Some(offload) = offload {
            source["offload"] = offload.clone();
        }
        json!({"0": source, "1": source})
    };
    let mut config = TestRouterConfig::random(3991);
    config.kv_events = true;
    config.dp_aware = true;
    config.mooncake_admin_port = admin_port;
    let ctx = AppTestContext::new_with_config(config, vec![]).await;
    let app = ctx.create_app().await;

    let read_by = |readers: usize| {
        move |stores: &Value| match readers {
            0 => stores == &json!([]),
            n => stores[0]["readers"].as_array().map(Vec::len) == Some(n),
        }
    };
    for (sources, readers) in [
        (ranks(Some(&offload)), 2),
        (json!("unreadable"), 2),
        (ranks(None), 0),
        (ranks(Some(&offload)), 2),
        (json!({}), 0),
    ] {
        worker.set_kv_event_sources(sources).await;
        let (status, created) = call(&app, "POST", "/workers", Some(json!({"url": url}))).await;
        assert!(status.is_success(), "{status}");
        registered(&app, &created).await;
        storage_once(&app, read_by(readers)).await;
    }
    ctx.shutdown().await;
    worker.stop().await;
}

/// A store declared to the router (`--kv-storage-source`), as that of a vLLM engine's
/// Mooncake Store connector, is read by the worker it names from the worker's registration
/// to its removal, and stays for the next one.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_declared_store_is_read_by_the_vllm_worker_it_names() {
    let admin_port = mooncake_admin(Arc::default(), Arc::default(), Duration::ZERO).await;
    let admin = format!("http://127.0.0.1:{admin_port}");
    let mut publisher = PubSocket::new();
    let bound = publisher.bind("tcp://127.0.0.1:0").await.unwrap();
    let port = bound.to_string().rsplit_once(':').unwrap().1.to_string();
    let mut worker = MockWorker::new(MockWorkerConfig {
        port: 0,
        worker_type: WorkerType::Regular,
        health_status: HealthStatus::Healthy,
        response_delay_ms: 0,
        fail_rate: 0.0,
    });
    let url = worker.start().await.unwrap();
    let source = json!({"enable_kv_cache_events": true, "publisher": "zmq",
        "endpoint": format!("tcp://*:{port}"), "replay_endpoint": null, "buffer_steps": 10000,
        "hwm": 100000, "max_queue_size": 100000, "topic": ""});
    worker.set_kv_event_sources(json!({"0": source})).await;
    worker
        .set_metrics(
            r#"vllm:cache_config_info{block_size="128",effective_attention_block_size="128",engine="0"} 1.0"#,
        )
        .await;
    let rule = json!({"key_prefix": "mock-model@tp_rank:0@pcp0@dcp0@pp_rank:0@group:4",
        "seed": "0", "hash_block_tokens": 8, "block_tokens": 128});
    let store = json!({"id": "p-store", "model": "mock-model",
        "backend": {"mooncake_admin": [admin]}, "key_rule": {"vllm_block": rule},
        "readers": ["http://127.0.0.1:*"]});
    let mut config = TestRouterConfig::random(3997);
    config.backend = BackendType::Vllm;
    config.kv_events = true;
    config.kv_storage_sources = vec![serde_json::from_value(store).unwrap()];
    let ctx = AppTestContext::new_with_config(config, vec![]).await;
    let app = ctx.create_app().await;

    // Declared, the store is there before any worker reads it.
    let unread = |stores: &Value| stores[0]["readers"] == json!([]);
    let stores = storage_once(&app, unread).await;
    assert_eq!(stores.as_array().map(Vec::len), Some(1));
    let (status, added) = call(&app, "POST", "/workers", Some(json!({"url": url}))).await;
    assert!(status.is_success(), "{status}");
    let read = |stores: &Value| stores[0]["readers"] == json!([url]);
    let stores = storage_once(&app, read).await;
    let want = json!({"id": "p-store", "model_id": "mock-model",
        "backend": {"mooncake_admin": [admin]}, "reader_patterns": ["http://127.0.0.1:*"],
        "breaker_open": false,
        "pools": [{"master": admin, "admin": admin, "tainted": false, "error": null}]});
    for (key, value) in want.as_object().unwrap() {
        assert_eq!(&stores[0][key], value, "{key}");
    }
    let shown = &stores[0]["key_rule"]["vllm_block"];
    assert_eq!(
        (
            &shown["hash"],
            &shown["hash_block_tokens"],
            &shown["block_tokens"]
        ),
        (&json!("sha256"), &json!(8), &json!(128))
    );

    let id = added["worker_id"].as_str().unwrap();
    let (status, _) = call(&app, "DELETE", &format!("/workers/{id}"), None).await;
    assert!(status.is_success(), "{status}");
    let stores = storage_once(&app, unread).await;
    assert_eq!(stores[0]["id"], "p-store");
    ctx.shutdown().await;
    worker.stop().await;
}

/// A declared store's rule is held to the block hashes its reader's engine publishes, as
/// `/kv_storage/sources` shows: the batches are a DeepSeek-V4.1 prefill rank's as they
/// came, the rule the one its engine keys its Mooncake Store by, and another seed's.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_declared_stores_rule_is_held_to_the_block_hashes_its_reader_publishes() {
    let admin_port = mooncake_admin(Arc::default(), Arc::default(), Duration::ZERO).await;
    let admin = format!("http://127.0.0.1:{admin_port}");
    let mut publisher = PubSocket::new();
    let bound = publisher.bind("tcp://127.0.0.1:0").await.unwrap();
    let port = bound.to_string().rsplit_once(':').unwrap().1.to_string();
    let mut worker = MockWorker::new(MockWorkerConfig {
        port: 0,
        worker_type: WorkerType::Regular,
        health_status: HealthStatus::Healthy,
        response_delay_ms: 0,
        fail_rate: 0.0,
    });
    let url = worker.start().await.unwrap();
    let source = json!({"enable_kv_cache_events": true, "publisher": "zmq",
        "endpoint": format!("tcp://*:{port}"), "replay_endpoint": null, "buffer_steps": 10000,
        "hwm": 100000, "max_queue_size": 100000, "topic": ""});
    worker.set_kv_event_sources(json!({"1": source})).await;
    worker
        .set_metrics(
            r#"vllm:cache_config_info{block_size="128",effective_attention_block_size="128",engine="0"} 1.0"#,
        )
        .await;
    let store = |id: &str, seed: &str| {
        let rule = json!({"key_prefix": "DeepSeek-V4.1-Flash@tp_rank:0@pcp0@dcp0@pp_rank:0@group:0",
            "seed": seed, "hash_block_tokens": 128, "block_tokens": 128});
        let store = json!({"id": id, "model": "mock-model",
            "backend": {"mooncake_admin": [admin]}, "key_rule": {"vllm_block": rule},
            "readers": ["http://127.0.0.1:*"]});
        serde_json::from_value(store).unwrap()
    };
    let mut config = TestRouterConfig::random(3995);
    config.backend = BackendType::Vllm;
    config.kv_events = true;
    // The engines ran with PYTHONHASHSEED=0; the second store names vLLM's own seed.
    config.kv_storage_sources = vec![store("p-store", "0"), store("unseeded", "vllm-none-hash")];
    let ctx = AppTestContext::new_with_config(config, vec![]).await;
    let app = ctx.create_app().await;

    let (status, _) = call(&app, "POST", "/workers", Some(json!({"url": url}))).await;
    assert!(status.is_success(), "{status}");
    let joined = |sources: &Value| sources[0]["dropped_batches"].as_u64() > Some(0);
    sources_once(&app, Some(&mut publisher), joined).await;
    let unheld = json!({"agreed": 0, "disagreed": 0, "disagreeing_readers": [], "written": null});
    let stores = storage_once(&app, |stores| stores[0]["readers"] == json!([url])).await;
    assert_eq!(
        (&stores[0]["rule_check"], &stores[1]["rule_check"]),
        (&unheld, &unheld)
    );

    // A session's first turn starts a chain of 7 blocks; its second continues it.
    publish(&mut publisher, 1, sample("session_a_turn_1")).await;
    publish(&mut publisher, 2, sample("session_a_turn_2")).await;
    let sources = sources_once(&app, None, |sources| sources[0]["last_seq"] == 2).await;
    assert_eq!(sources[0]["stored_blocks"], 11, "{sources}");
    let held = |stores: &Value| stores[1]["rule_check"]["disagreed"] == 1;
    let stores = storage_once(&app, held).await;
    // Nothing is asked the store for: the chain has just arrived, and its batch is hours
    // old, which would keep it from being asked for at any time.
    let agreed = json!({"agreed": 1, "disagreed": 0, "disagreeing_readers": [], "written": null});
    let disagreed =
        json!({"agreed": 0, "disagreed": 1, "disagreeing_readers": [url], "written": null});
    assert_eq!(
        (&stores[0]["rule_check"], &stores[1]["rule_check"]),
        (&agreed, &disagreed)
    );
    ctx.shutdown().await;
    worker.stop().await;
}

/// A DP-aware worker registered again at its address under another model reads the
/// declared store of the model it served before no longer, also when its KV event
/// sources cannot be read then; under the same model it keeps what it read. The store
/// names the worker's URL: its ranks read it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_worker_registered_again_under_another_model_leaves_its_declared_store() {
    let admin_port = mooncake_admin(Arc::default(), Arc::default(), Duration::ZERO).await;
    let mut worker = MockWorker::new(MockWorkerConfig {
        port: 0,
        worker_type: WorkerType::Regular,
        health_status: HealthStatus::Healthy,
        response_delay_ms: 0,
        fail_rate: 0.0,
    });
    let url = worker.start().await.unwrap();
    worker.set_dp_size(2).await;
    let source = json!({"endpoint": "tcp://127.0.0.1:1", "topic": "", "block_size": 4});
    let ranks = json!({"0": source, "1": source});
    let rule = json!({"key_prefix": "mock-model@tp_rank:0@pcp0@dcp0@pp_rank:0@group:0",
        "seed": "0", "hash_block_tokens": 8, "block_tokens": 128});
    let store = json!({"id": "p-store", "model": "mock-model",
        "backend": {"mooncake_admin": [format!("http://127.0.0.1:{admin_port}")]},
        "key_rule": {"vllm_block": rule}, "readers": [url]});
    let mut config = TestRouterConfig::random(4003);
    config.kv_events = true;
    config.dp_aware = true;
    config.kv_storage_sources = vec![serde_json::from_value(store).unwrap()];
    let ctx = AppTestContext::new_with_config(config, vec![]).await;
    let app = ctx.create_app().await;

    let read_by = |readers: usize| {
        move |stores: &Value| stores[0]["readers"].as_array().map(Vec::len) == Some(readers)
    };
    for (model, sources, readers) in [
        ("mock-model", ranks.clone(), 2),
        ("mock-model", json!("unreadable"), 2),
        ("another-model", json!("unreadable"), 0),
        ("another-model", ranks.clone(), 0),
        ("mock-model", ranks.clone(), 2),
    ] {
        worker.set_kv_event_sources(sources).await;
        let body = json!({"url": url, "model_id": model});
        let (status, created) = call(&app, "POST", "/workers", Some(body)).await;
        assert!(status.is_success(), "{status}");
        registered(&app, &created).await;
        let stores = storage_once(&app, read_by(readers)).await;
        assert_eq!(stores[0]["id"], "p-store");
    }
    ctx.shutdown().await;
    worker.stop().await;
}

/// The worker that served a request.
async fn served_by(app: &Router, uri: &str, body: &Value) -> String {
    let request = Request::builder()
        .method("POST")
        .uri(uri)
        .header(CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    response.headers()["x-worker-id"].to_str().unwrap().into()
}

/// Registers a worker and waits until it is listed among `listed` workers and every step
/// of its registration ran.
async fn register(app: &Router, url: &str, listed: usize) {
    let (status, created) = call(app, "POST", "/workers", Some(json!({"url": url}))).await;
    assert!(status.is_success(), "{status}");
    for _ in 0..1500 {
        let (_, workers) = call(app, "GET", "/workers", None).await;
        if workers["workers"].as_array().map(Vec::len) == Some(listed) {
            // Listed is not yet routed by its model's policy: the worker serves once
            // activated, which does not wait for the step that makes the policy and its
            // tree, and until then the default policy places its requests.
            registered(app, &created).await;
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("{url} was not listed");
}

/// A tokenizer that, as Llama's, puts `<s>` before the words `a` to `i`, and renders a
/// chat as its messages' text.
fn bos_tokenizer(dir: &Path) -> Arc<dyn Tokenizer> {
    let words = ["<s>", "<unk>", "a", "b", "c", "d", "e", "f", "g", "h", "i"];
    let vocab: Map<String, Value> = (words.iter().enumerate())
        .map(|(id, word)| (word.to_string(), json!(id)))
        .collect();
    let special = |id: usize| {
        json!({"id": id, "content": words[id], "single_word": false, "lstrip": false,
            "rstrip": false, "normalized": false, "special": true})
    };
    let tokenizer = json!({"version": "1.0", "truncation": null, "padding": null,
        "added_tokens": [special(0), special(1)], "normalizer": null,
        "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null, "decoder": null,
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "<unk>"}});
    let config = json!({"add_bos_token": true, "bos_token": "<s>",
        "chat_template": "{% for message in messages %}{{ message['content'] }}{% endfor %}"});
    let path = dir.join("tokenizer.json");
    std::fs::write(&path, tokenizer.to_string()).unwrap();
    std::fs::write(dir.join("tokenizer_config.json"), config.to_string()).unwrap();
    Arc::new(HuggingFaceTokenizer::from_file(path.to_str().unwrap()).unwrap())
}

/// ATOM's batch storing blocks of 4 `tokens` from the root, at rank 0.
fn stored(hashes: &[u64], tokens: &[u32]) -> Bytes {
    let event = json!({"type": "BlockStored", "block_hashes": hashes, "token_ids": tokens,
        "block_size": 4, "medium": "GPU"});
    let batch = rmpv::ext::to_value(json!([1.0, [event], 0])).unwrap();
    let mut payload = Vec::new();
    rmpv::encode::write_value(&mut payload, &batch).unwrap();
    payload.into()
}

/// With `cache_aware`, a request whose tokens a worker's device cache holds goes to that
/// worker, whatever the tree learned: its `input_ids`, or its prompt or chat encoded with
/// the special tokens, as ATOM stores the blocks. One with media is placed by its text.
/// What the engine will load of the request from the store the worker reads counts at
/// `--kv-storage-weight`, asked of the store by ATOM's keys, and is not asked at 0. The
/// store is tainted, so it holds nothing and only the device cache can place a request,
/// until the end.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cache_aware_places_requests_by_the_kv_event_index() {
    for weight in [1.0, 0.5, 0.0] {
        places_requests_by_the_kv_event_index(weight).await;
    }
}

async fn places_requests_by_the_kv_event_index(weight: f64) {
    let mut publisher = PubSocket::new();
    let bound = publisher.bind("tcp://127.0.0.1:0").await.unwrap();
    let port = bound.to_string().rsplit_once(':').unwrap().1.to_string();
    let asked = Arc::new(Mutex::new(Vec::new()));
    let tainted = Arc::new(AtomicBool::new(true));
    // Only a deadline of the configured 1000 ms, not one of a few, waits for its answers.
    let delay = Duration::from_millis(50);
    let admin_port = mooncake_admin(tainted.clone(), asked.clone(), delay).await;
    // ATOM's chain_check of chunks of 2 tokens.
    let offload = json!({"backend": "mooncake_store", "masters": ["127.0.0.1:50051"],
        "namespace": "atomkv1-0123456789abcdef01234567", "chunk_tokens": 2, "world": 1,
        "min_load_tokens": 2, "chain_check": "d68e6ab9e85080fefe04ef8bdde3032f"});
    let source = json!({"endpoint": format!("tcp://*:{port}"), "topic": "", "block_size": 4,
        "offload": offload});
    let mut workers = Vec::new();
    for sources in [json!({"0": source}), json!({})] {
        let mut worker = MockWorker::new(MockWorkerConfig {
            port: 0,
            worker_type: WorkerType::Regular,
            health_status: HealthStatus::Healthy,
            response_delay_ms: 0,
            fail_rate: 0.0,
        });
        let url = worker.start().await.unwrap();
        worker.set_kv_event_sources(sources).await;
        let id = format!("worker-{}", url.rsplit_once(':').unwrap().1);
        workers.push((worker, url, id));
    }
    let mut config = TestRouterConfig::cache_aware(3991);
    config.kv_events = true;
    config.mooncake_admin_port = admin_port;
    config.kv_storage_deadline_ms = 1000;
    config.kv_storage_weight = weight;
    let ctx = AppTestContext::new_with_config(config, vec![]).await;
    let dir = tempfile::tempdir().unwrap();
    let tokenizer = bos_tokenizer(dir.path());
    // Preparation workers encode with copies they load from the source.
    let source = dir.path().join("tokenizer.json");
    (ctx.app_context.tokenizer_registry)
        .load("bos", "test-model", source.to_str().unwrap(), || async {
            Ok(tokenizer)
        })
        .await
        .unwrap();
    let app = ctx.create_app().await;
    let request = json!({"input_ids": (100..112).collect::<Vec<u32>>(),
        "sampling_params": {"max_new_tokens": 1}});
    // No device cache will hold it.
    let cold = json!({"input_ids": (200..212).collect::<Vec<u32>>(),
        "sampling_params": {"max_new_tokens": 1}});
    let text = "a b c d e f g h i";
    let requests = [
        ("/generate", request.clone()),
        (
            "/v1/completions",
            json!({"model": "test-model", "prompt": text, "max_tokens": 1}),
        ),
        (
            "/v1/chat/completions",
            json!({"model": "test-model", "messages": [{"role": "user", "content": text}]}),
        ),
    ];

    // The tree learns each request on the worker without KV events, alone yet.
    register(&app, &workers[1].1, 1).await;
    for (uri, body) in &requests {
        assert_eq!(served_by(&app, uri, body).await, workers[1].2);
    }
    assert_eq!(served_by(&app, "/generate", &cold).await, workers[1].2);
    register(&app, &workers[0].1, 2).await;
    let joined = |sources: &Value| sources[0]["batches"].as_u64() > Some(0);
    sources_once(&app, Some(&mut publisher), joined).await;
    publish(&mut publisher, 1, sample("stored_root")).await;
    sources_once(&app, None, |sources| sources[0]["indexed_blocks"] == 2).await;

    // With media, the tree places it: an engine keys a media prompt's blocks by the media.
    let mut media = request.clone();
    media["image_data"] = json!("https://example.com/cat.png");
    assert_eq!(served_by(&app, "/generate", &media).await, workers[1].2);
    // stored_root holds tokens 100..=107, two of the request's three blocks.
    for _ in 0..4 {
        assert_eq!(served_by(&app, "/generate", &request).await, workers[0].2);
    }
    let requested = asked.lock().unwrap().clone();
    let (_, stores) = call(&app, "GET", "/kv_storage/sources", None).await;
    if weight > 0.0 {
        // The store is asked for the whole prompt, from its first token: ATOM's keys of
        // the request's 6 chunks at rank 0, from its keys.py, and the taint key.
        let keys = [
            "27fbf4f34f6a83d0823cd5a524cc26b6",
            "860ba8237adce06b477e78dfcfbe4447",
            "a9c694a6f9bf83bb6f8c266825c47f11",
            "efc6ab4b75dd5218bf3cf487ceda7892",
            "1a78819b1adf2af3bfee604892da6a74",
            "ca1e63585d9dcb9c4a86979ef86a8d7a",
        ]
        .map(|digest| format!("atomkv1-0123456789abcdef01234567/w0of1/{digest}"));
        let keys = format!("{},atomkv/store-tainted", keys.join(","));
        assert!(
            !requested.is_empty() && requested.iter().all(|asked| *asked == keys),
            "{requested:?}"
        );
        assert!(stores[0]["last_lookup_us"].is_u64(), "{stores}");
    } else {
        assert!(
            requested.iter().all(|asked| !asked.contains("/w0of1/")),
            "{requested:?}"
        );
        assert!(stores[0]["last_lookup_us"].is_null(), "{stores}");
    }
    assert_eq!(stores[0]["breaker_open"], false);
    // `<s>` and a to g: two of the text's three blocks, as ATOM encodes it.
    publish(
        &mut publisher,
        2,
        stored(&[21, 22], &[0, 2, 3, 4, 5, 6, 7, 8]),
    )
    .await;
    sources_once(&app, None, |sources| sources[0]["indexed_blocks"] == 4).await;
    let before = asked.lock().unwrap().len();
    for (uri, body) in &requests[1..] {
        assert_eq!(served_by(&app, uri, body).await, workers[0].2, "{uri}");
    }
    // Of the text's 10 tokens, the engine would take no more than the device's 8 from a
    // store holding them all: the store is not asked.
    let requested = asked.lock().unwrap()[before..].to_vec();
    assert!(
        requested.iter().all(|asked| !asked.contains("/w0of1/")),
        "{requested:?}"
    );
    // Once the store holds every chunk, the engine would load 10 of the 12 tokens: at a
    // weight w, a match rate of w × 10 / 12, which above the cache threshold of 0.5 places
    // the request the tree has on the other worker.
    tainted.store(false, Ordering::Relaxed);
    let placed = if weight * 10.0 / 12.0 > 0.5 { 0 } else { 1 };
    assert_eq!(
        served_by(&app, "/generate", &cold).await,
        workers[placed].2,
        "{weight}"
    );
    ctx.shutdown().await;
    for (mut worker, _, _) in workers {
        worker.stop().await;
    }
}

#[tokio::test]
async fn kv_event_sources_are_not_found_without_kv_events() {
    let ctx = AppTestContext::new(vec![]).await;
    let app = ctx.create_app().await;
    for path in ["/kv_events/sources", "/kv_storage/sources"] {
        let (status, _) = call(&app, "GET", path, None).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{path}");
    }
    ctx.shutdown().await;
}
