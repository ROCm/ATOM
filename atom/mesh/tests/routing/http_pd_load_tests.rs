//! PD load accounting and credential forwarding to prefill and decode workers.
use super::*;
use crate::{
    config::VllmKvConnector,
    core::{
        placement::backend::{
            vllm::{VllmAdapter, VllmPrefillInfo, MOONCAKE_PAIR_POLICY},
            vllm_moriio::VllmMoriioAdapter,
            vllm_moriio_write::VllmMoriioWriteAdapter,
        },
        BasicWorkerBuilder, DPAwareWorkerBuilder, WorkerType,
    },
    policies::{LoadBalancingPolicy, SelectWorkerInfo, SessionAffinityPolicy},
};
use axum::{routing::post, Router};
use bytes::Bytes;
use http_body_util::BodyExt;
use tokio::{
    net::TcpListener,
    sync::{mpsc, oneshot, Mutex, Notify},
    task::JoinHandle,
    time::{sleep, timeout, Duration},
};
use tokio_stream::wrappers::UnboundedReceiverStream;

#[derive(Clone, Copy, Debug)]
enum DispatchKind {
    Atom,
    AtomChunked,
    /// ATOM with `--atom-pd-concurrent`: decode is sent while prefill runs.
    AtomConcurrent,
    /// vLLM Mooncake's push dispatch under its default pair policy.
    Vllm,
    /// The push dispatch under `policy`.
    VllmWith(PushPairPolicy),
    /// vLLM Mooncake's pull-after-prefill relay under `policy`.
    VllmPull(PushPairPolicy),
    Sglang,
}

const KINDS: [DispatchKind; 3] = [DispatchKind::Atom, DispatchKind::Vllm, DispatchKind::Sglang];

/// Notifies when a request handler's future is dropped: it answered, or the
/// router closed the connection before it did.
struct DropSignal(Arc<Notify>);

impl Drop for DropSignal {
    fn drop(&mut self) {
        self.0.notify_one();
    }
}

struct GatedServer {
    worker: Arc<dyn Worker>,
    entered: Arc<Notify>,
    /// The handler's future was dropped (see [`DropSignal`]).
    handler_dropped: Arc<Notify>,
    captured: mpsc::UnboundedReceiver<HeaderMap>,
    bodies: mpsc::UnboundedReceiver<Bytes>,
    response: Option<oneshot::Sender<Response>>,
    task: JoinHandle<()>,
}

impl GatedServer {
    async fn start(role: WorkerType) -> Self {
        Self::start_with_api_key(role, None).await
    }

    async fn start_with_api_key(role: WorkerType, api_key: Option<&str>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let entered = Arc::new(Notify::new());
        let notify = entered.clone();
        let handler_dropped = Arc::new(Notify::new());
        let dropped = handler_dropped.clone();
        let (tx, rx) = oneshot::channel::<Response>();
        let response = Arc::new(Mutex::new(Some(rx)));
        let (capture, captured) = mpsc::unbounded_channel();
        let (capture_body, bodies) = mpsc::unbounded_channel();
        let app = Router::new().route(
            "/v1/chat/completions",
            post(move |headers: HeaderMap, body: Bytes| {
                let notify = notify.clone();
                let dropped = dropped.clone();
                let response = response.clone();
                let capture = capture.clone();
                let capture_body = capture_body.clone();
                async move {
                    let _signal = DropSignal(dropped);
                    capture.send(headers).unwrap();
                    capture_body.send(body).unwrap();
                    let rx = response.lock().await.take().unwrap();
                    notify.notify_one();
                    rx.await
                        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
                }
            }),
        );
        let task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let mut worker = BasicWorkerBuilder::new(url).worker_type(role);
        if let Some(key) = api_key {
            worker = worker.api_key(key);
        }
        Self {
            worker: Arc::new(worker.build()),
            entered,
            handler_dropped,
            captured,
            bodies,
            response: Some(tx),
            task,
        }
    }

    /// Waits until the handler's future is dropped, e.g. because the router
    /// cancelled the request before it was answered.
    async fn wait_handler_dropped(&self) {
        timeout(Duration::from_secs(5), self.handler_dropped.notified())
            .await
            .expect("the request to this worker was not dropped");
    }

    async fn wait_entered(&self) {
        timeout(Duration::from_secs(5), self.entered.notified())
            .await
            .unwrap();
    }

    fn respond(&mut self, response: Response) {
        self.response.take().unwrap().send(response).unwrap();
    }
}

impl Drop for GatedServer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn servers() -> (GatedServer, GatedServer) {
    (
        GatedServer::start(WorkerType::Prefill {
            bootstrap_port: None,
        })
        .await,
        GatedServer::start(WorkerType::Decode).await,
    )
}

fn prefill_response() -> Response {
    axum::Json(json!({"kv_transfer_params": {"dp_rank": 0}})).into_response()
}

fn stream_response(
    status: StatusCode,
) -> (
    Response,
    mpsc::UnboundedSender<Result<Bytes, std::io::Error>>,
) {
    let (tx, rx) = mpsc::unbounded_channel();
    let body = Body::from_stream(UnboundedReceiverStream::new(rx));
    let response = Response::builder()
        .status(status)
        .header(CONTENT_TYPE, "text/event-stream")
        .body(body)
        .unwrap();
    (response, tx)
}

fn dispatch(
    kind: DispatchKind,
    p: &GatedServer,
    d: &GatedServer,
    streaming: bool,
) -> JoinHandle<Response> {
    dispatch_with_headers(kind, p, d, streaming, None)
}

fn dispatch_with_headers(
    kind: DispatchKind,
    p: &GatedServer,
    d: &GatedServer,
    streaming: bool,
    headers: Option<HeaderMap>,
) -> JoinHandle<Response> {
    dispatch_with_policy(kind, p, d, streaming, headers, None, None)
}

fn dispatch_with_policy(
    kind: DispatchKind,
    p: &GatedServer,
    d: &GatedServer,
    streaming: bool,
    headers: Option<HeaderMap>,
    prefill_policy: Option<Arc<dyn LoadBalancingPolicy>>,
    decode_policy: Option<Arc<dyn LoadBalancingPolicy>>,
) -> JoinHandle<Response> {
    let mut router = tests::create_test_pd_router();
    // As ATOM PD runs in CI; it maps only DP-aware workers.
    router.atom_pd_rank_mapping_policy = AtomPdRankMappingPolicy::Idx2Idx;
    router.atom_pd_concurrent = matches!(kind, DispatchKind::AtomConcurrent);
    if let Some(policy) = prefill_policy {
        router.policy_registry.set_prefill_policy(policy);
    }
    if let Some(policy) = decode_policy {
        router.policy_registry.set_decode_policy(policy);
    }
    let prefill = p.worker.clone();
    let decode = d.worker.clone();
    let mut info = AtomPrefillInfo::default();
    info.tp_sizes.insert(prefill.url().to_string(), 1);
    router.adapter = match kind {
        DispatchKind::VllmPull(policy) => {
            let url = prefill.url().to_string();
            let info = VllmPrefillInfo {
                bootstrap_addrs: [(url.clone(), "127.0.0.1:1".to_string())].into(),
                engine_ids: [(url, [(0, "engine-0".to_string())].into())].into(),
            };
            Arc::new(
                VllmAdapter::new(Arc::new(info))
                    .with_pair_policy(policy)
                    .with_pull_after_prefill(true),
            )
        }
        _ => Arc::new(AtomAdapter::new(Arc::new(info))),
    };
    let ctx = router
        .adapter
        .prepare_pair(prefill.as_ref(), decode.as_ref())
        .unwrap();
    tokio::spawn(async move {
        let context = PDRequestContext {
            route: "/v1/chat/completions",
            batch_size: None,
            is_stream: streaming,
            return_logprob: false,
            request_text: None,
            tokens: None,
            media_count: 0,
            model_id: None,
            headers: headers.clone().map(Arc::new),
        };
        let placement = router
            .reserve_pair(
                PlacementPlan::Pair {
                    prefill,
                    decode,
                    prefill_policy: "round_robin",
                    decode_policy: "round_robin",
                    prefill_tokens: 7,
                    decode_tokens: None,
                },
                headers.as_ref(),
            )
            .unwrap();
        match kind {
            DispatchKind::Atom | DispatchKind::AtomChunked | DispatchKind::AtomConcurrent => {
                let decode_body = if matches!(kind, DispatchKind::AtomChunked) {
                    json!({"kv_transfer_params": {"chunked_transfer": true}})
                } else {
                    json!({})
                };
                router
                    .dispatch_relay_internal(
                        headers.as_ref(),
                        json!({}),
                        decode_body,
                        context,
                        placement,
                        ctx,
                        Instant::now(),
                        None,
                        None,
                    )
                    .await
            }
            // Through the adapter's profile, as served: it gives the KV wait.
            DispatchKind::VllmPull(_) => {
                drop(ctx);
                router
                    .execute_reserved(headers.as_ref(), json!({}), context, placement)
                    .await
            }
            DispatchKind::Vllm | DispatchKind::VllmWith(_) => {
                let policy = match kind {
                    DispatchKind::VllmWith(policy) => policy,
                    _ => MOONCAKE_PAIR_POLICY,
                };
                router
                    .dispatch_vllm_push_internal(
                        headers.as_ref(),
                        json!({}),
                        json!({}),
                        context,
                        placement,
                        Instant::now(),
                        None,
                        policy,
                    )
                    .await
            }
            DispatchKind::Sglang => {
                router
                    .execute_dual_dispatch_internal(
                        headers.as_ref(),
                        json!({}),
                        context,
                        placement,
                        Instant::now(),
                    )
                    .await
            }
        }
    })
}

async fn wait_load(worker: &Arc<dyn Worker>, expected: usize) {
    timeout(Duration::from_secs(5), async {
        while worker.load() != expected {
            sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .unwrap();
}

async fn result(task: JoinHandle<Response>) -> Response {
    timeout(Duration::from_secs(5), task)
        .await
        .unwrap()
        .unwrap()
}

struct IngressBackend {
    worker: Arc<dyn Worker>,
    requests: mpsc::UnboundedReceiver<(Value, oneshot::Sender<Response>)>,
    headers: Arc<parking_lot::Mutex<Vec<HeaderMap>>>,
    task: JoinHandle<()>,
}

impl IngressBackend {
    async fn start(role: WorkerType) -> Self {
        Self::start_route(role, "/v1/chat/completions").await
    }

    async fn start_route(role: WorkerType, route: &str) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let (capture, requests) = mpsc::unbounded_channel();
        let headers = Arc::new(parking_lot::Mutex::new(Vec::new()));
        let captured_headers = headers.clone();
        let app = Router::new()
            .route(
                route,
                post(move |headers: HeaderMap, body: Bytes| {
                    let capture = capture.clone();
                    captured_headers.lock().push(headers);
                    async move {
                        let (reply, response) = oneshot::channel();
                        capture
                            .send((serde_json::from_slice::<Value>(&body).unwrap(), reply))
                            .unwrap();
                        response.await.unwrap()
                    }
                }),
            )
            // An ATOM prefill that offers chunked transfer, for ATOM PD routers.
            .route(
                "/kv_transfer_info",
                axum::routing::get(|| async {
                    axum::Json(json!({"tp_size": 1, "kv_role": "kv_producer",
                        "chunked_transfer": {"remote_host": "127.0.0.1"}}))
                }),
            );
        Self {
            worker: Arc::new(
                BasicWorkerBuilder::new(url)
                    .worker_type(role)
                    .model_id("pd-ingress-test")
                    .build(),
            ),
            requests,
            headers,
            task: tokio::spawn(async move { axum::serve(listener, app).await.unwrap() }),
        }
    }

    async fn next_request(&mut self) -> (Value, oneshot::Sender<Response>) {
        timeout(Duration::from_secs(5), self.requests.recv())
            .await
            .unwrap()
            .unwrap()
    }
}

fn moriio_metadata(prefill: &Value) -> Value {
    json!({"transfer_id": prefill["kv_transfer_params"]["transfer_id"],
        "do_remote_prefill": true, "do_remote_decode": false,
        "remote_engine_id": "p", "remote_host": "127.0.0.1",
        "remote_handshake_port": "6300", "remote_notify_port": 6400,
        "tp_size": 1, "remote_dp_size": 1, "remote_dp_size_local": 1,
        "remote_dp_rank": 0, "remote_dp_rank_override": true,
        "remote_block_ids": [[1,2], [], [3]], "extension": {"keep":true}})
}

#[tokio::test]
async fn moriio_batch_requests_are_rejected_before_dispatch() {
    let mut p = IngressBackend::start(WorkerType::Prefill {
        bootstrap_port: None,
    })
    .await;
    let mut d = IngressBackend::start(WorkerType::Decode).await;
    let task = dispatch_moriio(&p, &d, json!({"n": 2}), "/v1/chat/completions");
    let response = result(task).await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    drop(response);
    assert!(p.requests.try_recv().is_err());
    assert!(d.requests.try_recv().is_err());
    wait_load(&p.worker, 0).await;
    wait_load(&d.worker, 0).await;
}

/// `PDRouter::new` gives each vLLM KV connector its adapter, and the router
/// runs the pair as that adapter's profile says: Mooncake and MoRI-IO WRITE
/// push from a background P, MoRI-IO READ relays P's answer to D, and only
/// the MoRI-IO adapters replace the caller's `x-request-id`.
#[tokio::test]
async fn pd_router_new_wires_each_vllm_kv_connector() {
    use crate::{
        app_context::AppContext,
        config::{PolicyConfig, PreparePoolConfig, RouterConfig, RoutingMode, VllmMoriioPeer},
        core::prepare_pool::PreparePoolRuntime,
    };

    // A Mooncake prefill's bootstrap server, which `PDRouter::new` queries.
    let bootstrap = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let bootstrap_port = bootstrap.local_addr().unwrap().port();
    let bootstrap_app = Router::new().route(
        "/query",
        axum::routing::get(|| async { axum::Json(json!({"0": {"engine_id": "engine-0"}})) }),
    );
    let bootstrap_task =
        tokio::spawn(async move { axum::serve(bootstrap, bootstrap_app).await.unwrap() });

    for (connector, flow, owns_id) in [
        (VllmKvConnector::Mooncake, PdFlow::Push, false),
        (VllmKvConnector::MoriioRead, PdFlow::PullAfterPrefill, true),
        (VllmKvConnector::MoriioWrite, PdFlow::Push, true),
    ] {
        let mut p = IngressBackend::start(WorkerType::Prefill {
            bootstrap_port: (connector == VllmKvConnector::Mooncake).then_some(bootstrap_port),
        })
        .await;
        let mut d = IngressBackend::start(WorkerType::Decode).await;
        let peer = |url: &str, port| VllmMoriioPeer {
            url: url.into(),
            host: "127.0.0.1".into(),
            handshake_port: port,
            notify_port: port + 100,
            tp_size: 1,
            dp_size: 1,
        };
        let config = RouterConfig {
            mode: RoutingMode::PrefillDecode {
                prefill_urls: vec![(p.worker.url().to_string(), p.worker.bootstrap_port())],
                decode_urls: vec![d.worker.url().to_string()],
                prefill_policy: None,
                decode_policy: None,
                encode: Default::default(),
            },
            policy: PolicyConfig::RoundRobin,
            backend: BackendType::Vllm,
            vllm_kv_connector: connector,
            vllm_moriio_peers: if connector == VllmKvConnector::MoriioWrite {
                vec![peer(p.worker.url(), 6300), peer(d.worker.url(), 6400)]
            } else {
                Vec::new()
            },
            disable_retries: true,
            prepare_pool: PreparePoolConfig {
                workers: Some(1),
                ..Default::default()
            },
            ..Default::default()
        };
        let pool = PreparePoolRuntime::new(config.resolved_prepare_pool().unwrap()).unwrap();
        let app = Arc::new(
            AppContext::from_config(config, 5, pool.handle())
                .await
                .unwrap(),
        );
        app.worker_registry.register(p.worker.clone());
        app.worker_registry.register(d.worker.clone());
        let router = PDRouter::new(&app).await.unwrap();
        let profile = router.adapter.profile();
        assert_eq!(profile.flow, flow, "{connector:?}");
        assert_eq!(profile.owns_worker_request_id, owns_id, "{connector:?}");

        let placement = router
            .reserve_pair(
                PlacementPlan::Pair {
                    prefill: p.worker.clone(),
                    decode: d.worker.clone(),
                    prefill_policy: "random",
                    decode_policy: "random",
                    prefill_tokens: 0,
                    decode_tokens: None,
                },
                None,
            )
            .unwrap();
        let task = tokio::spawn(async move {
            let context = PDRequestContext {
                route: "/v1/chat/completions",
                is_stream: false,
                batch_size: None,
                return_logprob: false,
                request_text: None,
                tokens: None,
                media_count: 0,
                model_id: None,
                headers: None,
            };
            let mut headers = HeaderMap::new();
            headers.insert("x-request-id", HeaderValue::from_static("caller-id"));
            router
                .execute_reserved(
                    Some(&headers),
                    json!({"messages": [{"role": "user", "content": "hi"}]}),
                    context,
                    placement,
                )
                .await
        });
        let (prefill_body, _reply) = p.next_request().await;
        let kv = &prefill_body["kv_transfer_params"];
        assert_eq!(kv["do_remote_decode"], true, "{connector:?}");
        // WRITE gives P its decode peer up front; Mooncake and READ do not.
        assert_eq!(
            kv["remote_host"].is_string(),
            connector == VllmKvConnector::MoriioWrite,
            "{connector:?}"
        );
        let sent_id = p.headers.lock()[0]["x-request-id"].clone();
        if owns_id {
            assert_eq!(
                sent_id,
                kv["transfer_id"].as_str().unwrap(),
                "{connector:?}"
            );
        } else {
            assert_eq!(sent_id, "caller-id", "{connector:?}");
        }
        // D runs beside a pushing P; a relay holds D until P answers.
        let decode_sent = timeout(Duration::from_millis(200), d.requests.recv())
            .await
            .is_ok();
        assert_eq!(decode_sent, flow == PdFlow::Push, "{connector:?}");
        task.abort();
        drop(pool);
    }
    bootstrap_task.abort();
}

fn dispatch_moriio(
    p: &IngressBackend,
    d: &IngressBackend,
    body: Value,
    route: &'static str,
) -> JoinHandle<Response> {
    dispatch_moriio_mode(p, d, body, route, false)
}

fn dispatch_moriio_mode(
    p: &IngressBackend,
    d: &IngressBackend,
    body: Value,
    route: &'static str,
    write: bool,
) -> JoinHandle<Response> {
    let mut router = tests::create_test_pd_router();
    router.backend = BackendType::Vllm;
    router.adapter = if write {
        let peer = |worker: &Arc<dyn Worker>, port, dp| crate::config::VllmMoriioPeer {
            url: worker.base_url().into(),
            host: "127.0.0.1".into(),
            handshake_port: port,
            notify_port: port + 100,
            tp_size: 1,
            dp_size: dp,
        };
        Arc::new(VllmMoriioWriteAdapter::new(vec![
            peer(&p.worker, 6300, 1),
            peer(&d.worker, 6400, 4),
        ]))
    } else {
        Arc::new(VllmMoriioAdapter)
    };
    let placement = router
        .reserve_pair(
            PlacementPlan::Pair {
                prefill: p.worker.clone(),
                decode: d.worker.clone(),
                prefill_policy: "random",
                decode_policy: "random",
                prefill_tokens: 0,
                decode_tokens: None,
            },
            None,
        )
        .unwrap();
    tokio::spawn(async move {
        let context = PDRequestContext {
            route,
            is_stream: body["stream"] == true,
            batch_size: None,
            return_logprob: false,
            request_text: None,
            tokens: None,
            media_count: 0,
            model_id: None,
            headers: None,
        };
        let mut headers = HeaderMap::new();
        headers.insert(
            "x-request-id",
            HeaderValue::from_static("caller-legacy-mori-address"),
        );
        headers.insert("x-session-id", HeaderValue::from_static("session"));
        // Not forwarded to workers (not in the request-header whitelist).
        headers.insert("x-data-parallel-rank", HeaderValue::from_static("7"));
        router
            .execute_reserved(Some(&headers), body, context, placement)
            .await
    })
}

#[tokio::test]
async fn moriio_relays_chat_completions_sse_and_tools_after_prefill() {
    for route in ["/v1/chat/completions", "/v1/completions"] {
        for stream in [false, true] {
            let mut p = IngressBackend::start_route(
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
                route,
            )
            .await;
            let mut d = IngressBackend::start_route(WorkerType::Decode, route).await;
            let original = json!({"model":"test", "prompt":"hello", "stream":stream,
                "max_tokens":20, "tools":[{"type":"function","function":{"name":"test"}}]});
            let task = dispatch_moriio(&p, &d, original.clone(), route);
            let (prefill, reply) = p.next_request().await;
            assert_eq!(prefill["max_tokens"], 1);
            assert_eq!(prefill["stream"], false);
            assert!(d.requests.try_recv().is_err());
            let kv = moriio_metadata(&prefill);
            reply
                .send(axum::Json(json!({"kv_transfer_params":kv})).into_response())
                .unwrap();
            let (decode, reply) = d.next_request().await;
            let id = prefill["kv_transfer_params"]["transfer_id"]
                .as_str()
                .unwrap();
            for server in [&p, &d] {
                let headers = server.headers.lock();
                assert_eq!(headers[0]["x-request-id"], id);
                assert_eq!(headers[0]["x-session-id"], "session");
                assert!(headers[0].get("x-data-parallel-rank").is_none());
            }
            let mut expected = original;
            expected["request_id"] = prefill["kv_transfer_params"]["transfer_id"].clone();
            expected["kv_transfer_params"] = kv;
            assert_eq!(decode, expected);
            wait_load(&p.worker, 0).await;
            assert_eq!(d.worker.load(), 1);
            let payload = if stream {
                "data: {\"choices\":[]}\n\ndata: [DONE]\n\n"
            } else {
                "{\"choices\":[]}"
            };
            reply
                .send(
                    Response::builder()
                        .header(
                            CONTENT_TYPE,
                            if stream {
                                "text/event-stream"
                            } else {
                                "application/json"
                            },
                        )
                        .body(Body::from(payload))
                        .unwrap(),
                )
                .unwrap();
            let response = result(task).await;
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(
                response.into_body().collect().await.unwrap().to_bytes(),
                payload
            );
            wait_load(&d.worker, 0).await;
        }
    }
}

/// P's answer with metadata D cannot use is P's failure (502, one code for
/// every relay adapter), and D is never sent the request.
#[tokio::test]
async fn moriio_read_rejects_unusable_prefill_metadata_as_bad_gateway() {
    let mut p = IngressBackend::start(WorkerType::Prefill {
        bootstrap_port: None,
    })
    .await;
    let mut d = IngressBackend::start(WorkerType::Decode).await;
    let task = dispatch_moriio(&p, &d, json!({"stream": false}), "/v1/chat/completions");
    let (prefill_body, reply) = p.next_request().await;
    let mut kv = moriio_metadata(&prefill_body);
    kv["transfer_id"] = json!("another-transfer");
    reply
        .send(axum::Json(json!({"kv_transfer_params": kv})).into_response())
        .unwrap();
    let response = result(task).await;
    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(
        error::extract_error_code_from_response(&response),
        "invalid_kv_transfer_params"
    );
    drop(response);
    assert!(d.requests.try_recv().is_err());
    wait_load(&p.worker, 0).await;
    wait_load(&d.worker, 0).await;
}

/// A WRITE worker without peer metadata is the deployment's error (500
/// `unsupported_topology`), while a request for several completions is the
/// client's (400 `unsupported_request`); neither reaches a worker.
#[tokio::test]
async fn moriio_deployment_errors_are_5xx_and_request_errors_are_400() {
    let mut p = IngressBackend::start(WorkerType::Prefill {
        bootstrap_port: None,
    })
    .await;
    let mut d = IngressBackend::start(WorkerType::Decode).await;
    let mut router = tests::create_test_pd_router();
    router.backend = BackendType::Vllm;
    router.adapter = Arc::new(VllmMoriioWriteAdapter::new(vec![
        crate::config::VllmMoriioPeer {
            url: p.worker.base_url().into(),
            host: "127.0.0.1".into(),
            handshake_port: 6300,
            notify_port: 6400,
            tp_size: 1,
            dp_size: 1,
        },
    ]));
    let placement = router
        .reserve_pair(
            PlacementPlan::Pair {
                prefill: p.worker.clone(),
                decode: d.worker.clone(),
                prefill_policy: "random",
                decode_policy: "random",
                prefill_tokens: 0,
                decode_tokens: None,
            },
            None,
        )
        .unwrap();
    let context = PDRequestContext {
        route: "/v1/chat/completions",
        is_stream: false,
        batch_size: None,
        return_logprob: false,
        request_text: None,
        tokens: None,
        media_count: 0,
        model_id: None,
        headers: None,
    };
    let response = router
        .execute_reserved(None, json!({}), context, placement)
        .await;
    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(
        error::extract_error_code_from_response(&response),
        "unsupported_topology"
    );
    drop(response);

    let task = dispatch_moriio(&p, &d, json!({"n": 2}), "/v1/chat/completions");
    let response = result(task).await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        error::extract_error_code_from_response(&response),
        "unsupported_request"
    );
    drop(response);
    assert!(p.requests.try_recv().is_err());
    assert!(d.requests.try_recv().is_err());
    wait_load(&p.worker, 0).await;
    wait_load(&d.worker, 0).await;
}

#[tokio::test]
async fn moriio_prefill_error_or_invalid_metadata_never_dispatches_decode() {
    for status in [StatusCode::BAD_REQUEST, StatusCode::OK] {
        let mut p = IngressBackend::start(WorkerType::Prefill {
            bootstrap_port: None,
        })
        .await;
        let mut d = IngressBackend::start(WorkerType::Decode).await;
        let task = dispatch_moriio(&p, &d, json!({"stream": false}), "/v1/chat/completions");
        let (_, reply) = p.next_request().await;
        reply
            .send((status, axum::Json(json!({"kv_transfer_params":null}))).into_response())
            .unwrap();
        let response = result(task).await;
        assert_eq!(
            response.status(),
            if status.is_success() {
                StatusCode::BAD_GATEWAY
            } else {
                status
            }
        );
        drop(response);
        assert!(d.requests.try_recv().is_err());
        wait_load(&p.worker, 0).await;
        wait_load(&d.worker, 0).await;
    }
}

#[tokio::test]
async fn moriio_cancellation_releases_both_reservations_without_dispatching_decode() {
    let mut p = IngressBackend::start(WorkerType::Prefill {
        bootstrap_port: None,
    })
    .await;
    let mut d = IngressBackend::start(WorkerType::Decode).await;
    let task = dispatch_moriio(&p, &d, json!({"stream":true}), "/v1/chat/completions");
    let (_, reply) = p.next_request().await;
    task.abort();
    let _ = task.await;
    wait_load(&p.worker, 0).await;
    wait_load(&d.worker, 0).await;
    assert!(d.requests.try_recv().is_err());
    // No transport ACK is sent by the router; producer timeout owns this orphan.
    let _ = reply.send(StatusCode::OK.into_response());
}

#[tokio::test]
async fn moriio_decode_error_and_stream_drop_release_reservations() {
    for failure in [true, false] {
        let mut p = IngressBackend::start(WorkerType::Prefill {
            bootstrap_port: None,
        })
        .await;
        let mut d = IngressBackend::start(WorkerType::Decode).await;
        let task = dispatch_moriio(&p, &d, json!({"stream": true}), "/v1/chat/completions");
        let (body, reply) = p.next_request().await;
        reply
            .send(axum::Json(json!({"kv_transfer_params": moriio_metadata(&body)})).into_response())
            .unwrap();
        let (_, reply) = d.next_request().await;
        if failure {
            reply
                .send(
                    (
                        StatusCode::BAD_REQUEST,
                        axum::Json(json!({"error":"decode rejected"})),
                    )
                        .into_response(),
                )
                .unwrap();
            let response = result(task).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            let _ = response.into_body().collect().await.unwrap();
        } else {
            let (response, sender) = stream_response(StatusCode::OK);
            reply.send(response).unwrap();
            let response = result(task).await;
            assert_eq!(d.worker.load(), 1);
            drop(response);
            drop(sender);
        }
        wait_load(&p.worker, 0).await;
        wait_load(&d.worker, 0).await;
    }
}

impl Drop for IngressBackend {
    fn drop(&mut self) {
        self.task.abort();
    }
}

#[tokio::test]
async fn pd_ingress_dispatches_next_request_while_prefill_body_is_blocked() {
    use crate::{
        app_context::AppContext,
        config::{PolicyConfig, PreparePoolConfig, RouterConfig, RoutingMode},
        core::prepare_pool::PreparePoolRuntime,
        routers::ingress::InferenceEnvelope,
    };

    let mut prefill = IngressBackend::start(WorkerType::Prefill {
        bootstrap_port: None,
    })
    .await;
    let mut decode = IngressBackend::start(WorkerType::Decode).await;
    let raw = Bytes::from_static(
        br#"{"model":"pd-ingress-test","messages":[{"role":"user","content":"hello"}],"vendor":{"keep":[1,2]}}"#,
    );
    let config = RouterConfig {
        mode: RoutingMode::PrefillDecode {
            prefill_urls: vec![],
            decode_urls: vec![],
            prefill_policy: None,
            decode_policy: None,
            encode: Default::default(),
        },
        policy: PolicyConfig::RoundRobin,
        backend: BackendType::Sglang,
        disable_retries: true,
        prepare_pool: PreparePoolConfig {
            workers: Some(1),
            ..Default::default()
        },
        ..Default::default()
    };
    let mut pool = PreparePoolRuntime::new(config.resolved_prepare_pool().unwrap()).unwrap();
    let app = Arc::new(
        AppContext::from_config(config, 5, pool.handle())
            .await
            .unwrap(),
    );
    app.worker_registry.register(prefill.worker.clone());
    app.worker_registry.register(decode.worker.clone());
    let router = Arc::new(PDRouter::new(&app).await.unwrap());
    let mut headers = HeaderMap::new();
    headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    let parse = || {
        InferenceEnvelope::parse(
            "/v1/chat/completions".parse().unwrap(),
            headers.clone(),
            raw.clone(),
            &app,
        )
    };
    let dispatch = |request| {
        let app = app.clone();
        let router = router.clone();
        tokio::spawn(async move { router.route_inference(request, &app).await })
    };
    let first = dispatch(parse().await.unwrap());
    let (first_prefill, prefill_reply) = prefill.next_request().await;
    let (first_decode, decode_reply) = decode.next_request().await;
    assert_eq!(first_prefill["vendor"], json!({"keep":[1,2]}));
    assert_eq!(first_decode["vendor"], first_prefill["vendor"]);

    let (body_started, started) = oneshot::channel();
    let (release_body, body_gate) = oneshot::channel();
    let gated_body = futures_util::stream::once(async move {
        body_started.send(()).unwrap();
        body_gate.await.unwrap();
        Ok::<_, std::io::Error>(Bytes::from_static(b"{}"))
    });
    prefill_reply
        .send(
            Response::builder()
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from_stream(gated_body))
                .unwrap(),
        )
        .unwrap();
    let (decode_sent, decode_done) = oneshot::channel();
    let decode_body = futures_util::stream::once(async move {
        decode_sent.send(()).unwrap();
        Ok::<_, std::io::Error>(Bytes::from_static(br#"{"choices":[]}"#))
    });
    decode_reply
        .send(
            Response::builder()
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from_stream(decode_body))
                .unwrap(),
        )
        .unwrap();
    timeout(Duration::from_secs(5), started)
        .await
        .unwrap()
        .unwrap();
    timeout(Duration::from_secs(5), decode_done)
        .await
        .unwrap()
        .unwrap();
    assert!(
        !first.is_finished(),
        "prefill body must still block the first request"
    );

    // An identical request must reach both workers while the first prefill
    // body is still gated.
    let second = dispatch(parse().await.unwrap());
    let (second_prefill, prefill_reply) = prefill.next_request().await;
    let (second_decode, decode_reply) = decode.next_request().await;
    assert_eq!(second_prefill["vendor"], first_prefill["vendor"]);
    assert_eq!(second_decode["vendor"], first_decode["vendor"]);
    prefill_reply.send(prefill_response()).unwrap();
    decode_reply
        .send(axum::Json(json!({"choices":[]})).into_response())
        .unwrap();
    let second = result(second).await;
    assert_eq!(second.status(), StatusCode::OK);
    second.into_body().collect().await.unwrap();
    assert!(!first.is_finished());

    release_body.send(()).unwrap();
    let first = result(first).await;
    assert_eq!(first.status(), StatusCode::OK);
    first.into_body().collect().await.unwrap();
    assert_eq!((prefill.worker.load(), decode.worker.load()), (0, 0));
    assert_eq!(pool.shutdown().await, 0);
}

/// Through ingress, an ATOM PD router dispatches a text chat chunked when its prefill offers
/// chunked transfer, but an `image_url` chat through the response relay: decode receives it
/// only after prefill answers, with no `chunked_transfer` in its `kv_transfer_params`. The
/// relay needs prefill's handoff: a prefill that answers an image chat with a null or absent
/// `kv_transfer_params` gets the chat a 502 and decode never sees it.
#[tokio::test]
async fn atom_pd_ingress_relays_an_image_chat_without_chunked_transfer() {
    use crate::{
        app_context::AppContext,
        config::{PolicyConfig, RouterConfig, RoutingMode},
        core::prepare_pool::PreparePoolRuntime,
        routers::ingress::InferenceEnvelope,
    };

    let mut prefill = IngressBackend::start(WorkerType::Prefill {
        bootstrap_port: None,
    })
    .await;
    let mut decode = IngressBackend::start(WorkerType::Decode).await;
    let config = RouterConfig {
        mode: RoutingMode::PrefillDecode {
            prefill_urls: vec![],
            decode_urls: vec![],
            prefill_policy: None,
            decode_policy: None,
            encode: Default::default(),
        },
        policy: PolicyConfig::RoundRobin,
        backend: BackendType::Atom,
        disable_retries: true,
        ..Default::default()
    };
    let mut pool = PreparePoolRuntime::new(config.resolved_prepare_pool().unwrap()).unwrap();
    let app = Arc::new(
        AppContext::from_config(config, 5, pool.handle())
            .await
            .unwrap(),
    );
    app.worker_registry.register(prefill.worker.clone());
    app.worker_registry.register(decode.worker.clone());
    let router = PDRouter::new(&app).await.unwrap();
    let text = json!({"type": "text", "text": "Which color is this?"});
    let image = json!({"type": "image_url", "image_url": {"url": "https://x/red.png"}});
    let prompt_ids = json!([101, 102, 103, 104]);
    // An ATOM multimodal prefill that hands off (ROCm/ATOM#3410) answers non-streaming with
    // the prompt ids it expanded from the media, and a handoff carrying the media's cache seed
    // and MRoPE offset, with which decode skips the media.
    let handoff = json!({"do_remote_prefill": true, "do_remote_decode": false,
        "remote_engine_id": "prefill-0", "remote_block_ids": [3, 4],
        "cache_seed": 7, "mrope_position_delta": -2});
    let with_handoff = json!({"choices": [], "prompt_token_ids": prompt_ids,
        "kv_transfer_params": handoff});
    // One that does not hand off answers `"kv_transfer_params": null`, as ATOM's prefill does;
    // an answer without the field is refused alike.
    let null_handoff = json!({"choices": [], "prompt_token_ids": prompt_ids,
        "kv_transfer_params": null});
    let absent_handoff = json!({"choices": [], "prompt_token_ids": prompt_ids});
    for (content, prefill_answer) in [
        (json!([text]), None),
        (json!([text, image]), Some(with_handoff)),
        (json!([text, image]), Some(null_handoff)),
        (json!([text, image]), Some(absent_handoff)),
    ] {
        let body = json!({"model": "pd-ingress-test",
            "messages": [{"role": "user", "content": content}]});
        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        let request = InferenceEnvelope::parse(
            "/v1/chat/completions".parse().unwrap(),
            headers,
            Bytes::from(body.to_string()),
            &app,
        )
        .await
        .unwrap();
        let (router, app) = (router.clone(), app.clone());
        let task = tokio::spawn(async move { router.route_inference(request, &app).await });
        let (prefill_body, prefill_reply) = prefill.next_request().await;
        let chunked_param = |body: &Value| body["kv_transfer_params"]["chunked_transfer"].clone();
        let Some(prefill_answer) = prefill_answer else {
            assert_eq!(chunked_param(&prefill_body), json!(true));
            let (decode_body, decode_reply) = decode.next_request().await;
            assert_eq!(chunked_param(&decode_body), json!(true));
            prefill_reply
                .send(axum::Json(json!({"choices": []})).into_response())
                .unwrap();
            decode_reply
                .send(axum::Json(json!({"choices": []})).into_response())
                .unwrap();
            let response = result(task).await;
            assert_eq!(response.status(), StatusCode::OK);
            response.into_body().collect().await.unwrap();
            continue;
        };
        assert_eq!(chunked_param(&prefill_body), Value::Null, "{prefill_body}");
        assert_eq!(prefill_body["stream"], json!(false), "{prefill_body}");
        // Decode waits for prefill's answer.
        assert!(timeout(Duration::from_millis(100), decode.requests.recv())
            .await
            .is_err());
        let handoff = prefill_answer["kv_transfer_params"].clone();
        prefill_reply
            .send(axum::Json(prefill_answer).into_response())
            .unwrap();
        if handoff.is_null() {
            let response = result(task).await;
            assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
            assert_eq!(
                response.headers()["x-mesh-error-code"],
                "prefill_missing_kv_transfer_params"
            );
            assert!(decode.requests.try_recv().is_err());
            continue;
        }
        let (decode_body, decode_reply) = decode.next_request().await;
        assert_eq!(decode_body["messages"], body["messages"]);
        let decode_kv = &decode_body["kv_transfer_params"];
        for key in ["cache_seed", "mrope_position_delta", "remote_block_ids"] {
            assert_eq!(decode_kv[key], handoff[key], "{key}: {decode_body}");
        }
        assert_eq!(decode_kv["prompt_token_ids"], prompt_ids, "{decode_body}");
        assert_eq!(chunked_param(&decode_body), Value::Null, "{decode_body}");
        decode_reply
            .send(axum::Json(json!({"choices": []})).into_response())
            .unwrap();
        let response = result(task).await;
        assert_eq!(response.status(), StatusCode::OK);
        response.into_body().collect().await.unwrap();
    }
    assert_eq!((prefill.worker.load(), decode.worker.load()), (0, 0));
    assert_eq!(pool.shutdown().await, 0);
}

#[tokio::test]
async fn pd_dispatch_uses_each_workers_credentials_without_leaking_client_keys() {
    for kind in KINDS {
        for (prefill_key, decode_key) in [
            (Some("prefill-secret"), Some("decode-secret")),
            (Some("prefill-secret"), None),
            (None, Some("decode-secret")),
            (None, None),
        ] {
            let mut p = GatedServer::start_with_api_key(
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
                prefill_key,
            )
            .await;
            let mut d = GatedServer::start_with_api_key(WorkerType::Decode, decode_key).await;
            let mut headers = HeaderMap::new();
            headers.insert(
                "authorization",
                HeaderValue::from_static("Bearer client-secret"),
            );
            headers.append("x-api-key", HeaderValue::from_static("client-key"));
            headers.append("X-Api-Key", HeaderValue::from_static("second-client-key"));
            headers.insert("x-request-id", HeaderValue::from_static("pd-credentials"));
            headers.insert("cookie", HeaderValue::from_static("private=session"));
            let task = dispatch_with_headers(kind, &p, &d, false, Some(headers));

            p.wait_entered().await;
            p.respond(prefill_response());
            d.wait_entered().await;
            d.respond(axum::Json(json!({"choices": []})).into_response());
            let response = result(task).await;
            assert_eq!(response.status(), StatusCode::OK, "{kind:?}");
            axum::body::to_bytes(response.into_body(), 4096)
                .await
                .unwrap();

            for (server, key) in [(&mut p, prefill_key), (&mut d, decode_key)] {
                let received = server.captured.try_recv().unwrap();
                assert_eq!(received.get_all("authorization").iter().count(), 1);
                if let Some(key) = key {
                    assert_eq!(received["authorization"], format!("Bearer {key}"));
                    assert!(
                        !received.contains_key("x-api-key"),
                        "{kind:?}: client API keys leaked to a worker with its own credentials"
                    );
                } else {
                    assert_eq!(received["authorization"], "Bearer client-secret");
                    assert_eq!(
                        received.get_all("x-api-key").iter().collect::<Vec<_>>(),
                        ["client-key", "second-client-key"]
                    );
                }
                assert_eq!(received["x-request-id"], "pd-credentials");
                assert!(!received.contains_key("cookie"));
            }
        }
    }
}

#[derive(Clone, Copy)]
enum StreamEnd {
    Eof,
    Done,
    Disconnect,
    Error,
}

async fn check_streaming_lifecycle(kind: DispatchKind, end: StreamEnd) {
    let (mut p, mut d) = servers().await;
    let task = dispatch(kind, &p, &d, true);
    p.wait_entered().await;
    assert_eq!(
        p.worker.load(),
        1,
        "{kind:?}: P must count before response headers"
    );
    assert_eq!(d.worker.load(), 1, "{kind:?}: selected D must be reserved");
    assert_eq!(p.worker.prefill_tokens(), 7, "{kind:?}: P holds the prompt");
    assert_eq!(d.worker.prefill_tokens(), 0, "{kind:?}: D has no prefill");

    p.respond(prefill_response());
    d.wait_entered().await;
    wait_load(&p.worker, 0).await;
    assert_eq!(p.worker.prefill_tokens(), 0, "{kind:?}: prefill done");
    assert_eq!(d.worker.load(), 1, "D must count while waiting for headers");

    let (response, tx) = stream_response(StatusCode::OK);
    d.respond(response);
    let response = result(task).await;
    assert_eq!(p.worker.load(), 0, "D streaming must not increment P again");
    assert_eq!(
        d.worker.load(),
        1,
        "moving the guard must not double-count D"
    );
    let mut body = response.into_body();
    tx.send(Ok(Bytes::from_static(b"data: {\"text\":\"hello\"}\n\n")))
        .unwrap();
    timeout(Duration::from_secs(5), body.frame())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(d.worker.load(), 1);

    match end {
        StreamEnd::Eof => drop(tx),
        StreamEnd::Done => {
            tx.send(Ok(Bytes::from_static(b"data: [DONE]\n\n")))
                .unwrap();
        }
        StreamEnd::Disconnect => {
            drop(body);
            assert_eq!(d.worker.load(), 0);
            return;
        }
        StreamEnd::Error => {
            tx.send(Err(std::io::Error::other("upstream failed")))
                .unwrap();
        }
    }
    let completed = timeout(Duration::from_secs(5), body.collect())
        .await
        .unwrap();
    if matches!(end, StreamEnd::Error) {
        assert!(completed.is_err());
    } else {
        assert!(completed.is_ok());
    }
    assert_eq!(p.worker.load(), 0);
    assert_eq!(d.worker.load(), 0);
}

#[tokio::test]
async fn streaming_load_covers_prefill_and_decode_waits() {
    for kind in KINDS {
        check_streaming_lifecycle(kind, StreamEnd::Eof).await;
    }
}

#[tokio::test]
async fn streaming_done_releases_load() {
    for kind in KINDS {
        check_streaming_lifecycle(kind, StreamEnd::Done).await;
    }
}

#[tokio::test]
async fn client_disconnect_releases_streaming_load() {
    for kind in KINDS {
        check_streaming_lifecycle(kind, StreamEnd::Disconnect).await;
    }
}

#[tokio::test]
async fn upstream_stream_error_releases_load() {
    for kind in KINDS {
        check_streaming_lifecycle(kind, StreamEnd::Error).await;
    }
}

#[tokio::test]
async fn atom_prefill_failure_releases_pair_without_dispatching_decode() {
    for response in [
        StatusCode::SERVICE_UNAVAILABLE.into_response(),
        Body::from("invalid JSON").into_response(),
        axum::Json(json!({})).into_response(),
    ] {
        let (mut p, d) = servers().await;
        let task = dispatch(DispatchKind::Atom, &p, &d, true);
        p.wait_entered().await;
        assert_eq!(p.worker.load(), 1);
        p.respond(response);
        assert!(result(task).await.status().is_server_error());
        assert_eq!(p.worker.load(), 0);
        assert_eq!(d.worker.load(), 0);
        assert!(timeout(Duration::from_millis(20), d.entered.notified())
            .await
            .is_err());
    }
}

#[tokio::test]
async fn dispatch_hooks_wait_until_the_new_decode_receives_a_request() {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _recorder = metrics::set_default_local_recorder(&recorder);
    let changes = || -> Vec<String> {
        handle
            .render()
            .lines()
            .filter(|line| line.starts_with("mesh_session_worker_change_total{"))
            .map(str::to_owned)
            .collect()
    };
    let decode_dispatches = || -> u64 {
        handle
            .render()
            .lines()
            .filter(|line| line.starts_with(r#"mesh_selected_dp_rank_total{pool="decode""#))
            .map(|line| line.rsplit(' ').next().unwrap().parse::<u64>().unwrap())
            .sum()
    };
    let policy: Arc<dyn LoadBalancingPolicy> = Arc::new(SessionAffinityPolicy::dp_sticky());
    let mut a = GatedServer::start(WorkerType::Decode).await;
    let mut b = GatedServer::start(WorkerType::Decode).await;
    let decode = [a.worker.clone(), b.worker.clone()];
    let mut headers = HeaderMap::new();
    headers.insert("x-session-id", HeaderValue::from_static("session-1"));
    let info = SelectWorkerInfo {
        headers: Some(&headers),
        ..Default::default()
    };
    let prefill = || {
        GatedServer::start(WorkerType::Prefill {
            bootstrap_port: None,
        })
    };
    let session_request = |p: &GatedServer, d: &GatedServer| {
        let policy = Some(policy.clone());
        dispatch_with_policy(
            DispatchKind::Atom,
            p,
            d,
            false,
            Some(headers.clone()),
            None,
            policy,
        )
    };

    let (selected, _) = policy.select_with_decision(&decode, &info).await;
    assert_eq!(selected, Some(0));
    let mut p = prefill().await;
    let task = session_request(&p, &a);
    p.wait_entered().await;
    p.respond(prefill_response());
    a.wait_entered().await;
    a.respond(axum::Json(json!({"choices": []})).into_response());
    assert_eq!(result(task).await.status(), StatusCode::OK);
    assert_eq!(decode_dispatches(), 1);

    // A is down, so the session rebinds to B. Neither a failed prefill nor an
    // unexecuted reservation sends anything to B.
    a.worker.set_healthy(false);
    let (selected, _) = policy.select_with_decision(&decode, &info).await;
    assert_eq!(selected, Some(1));
    let mut p = prefill().await;
    let task = session_request(&p, &b);
    p.wait_entered().await;
    p.respond(StatusCode::SERVICE_UNAVAILABLE.into_response());
    assert!(result(task).await.status().is_server_error());
    let router = tests::create_test_pd_router();
    router.policy_registry.set_decode_policy(policy.clone());
    let reservation = router.reserve_pair(
        PlacementPlan::Pair {
            prefill: p.worker.clone(),
            decode: b.worker.clone(),
            prefill_policy: "round_robin",
            decode_policy: "dp_sticky",
            prefill_tokens: 0,
            decode_tokens: None,
        },
        Some(&headers),
    );
    drop(reservation.unwrap());
    assert!(b.captured.try_recv().is_err());
    assert!(changes().is_empty());
    assert_eq!(decode_dispatches(), 1);

    // The first request B receives is compared against A.
    let (selected, _) = policy.select_with_decision(&decode, &info).await;
    assert_eq!(selected, Some(1));
    let mut p = prefill().await;
    let task = session_request(&p, &b);
    p.wait_entered().await;
    p.respond(prefill_response());
    b.wait_entered().await;
    b.respond(axum::Json(json!({"choices": []})).into_response());
    assert_eq!(result(task).await.status(), StatusCode::OK);
    assert_eq!(
        changes(),
        [r#"mesh_session_worker_change_total{pool="decode",reason="rebind"} 1"#]
    );
    assert_eq!(decode_dispatches(), 2);
}

#[tokio::test]
async fn a_decode_server_error_releases_the_session_binding_and_a_client_error_does_not() {
    for kind in KINDS {
        for (status, kept) in [
            (StatusCode::BAD_REQUEST, true),
            (StatusCode::SERVICE_UNAVAILABLE, false),
        ] {
            let policy: Arc<dyn LoadBalancingPolicy> = Arc::new(SessionAffinityPolicy::dp_sticky());
            let (mut p, mut a) = servers().await;
            let b = GatedServer::start(WorkerType::Decode).await;
            let decode = [a.worker.clone(), b.worker.clone()];
            let mut headers = HeaderMap::new();
            headers.insert("x-session-id", HeaderValue::from_static("session-1"));
            let info = SelectWorkerInfo {
                headers: Some(&headers),
                ..Default::default()
            };

            let (selected, _) = policy.select_with_decision(&decode, &info).await;
            assert_eq!(selected, Some(0));
            let task = dispatch_with_policy(
                kind,
                &p,
                &a,
                false,
                Some(headers.clone()),
                None,
                Some(policy.clone()),
            );
            p.wait_entered().await;
            p.respond(prefill_response());
            a.wait_entered().await;
            a.respond(status.into_response());
            assert_eq!(result(task).await.status(), status, "{kind:?}");

            // The retry or next request: a 5xx placed the session again, away
            // from the worker that failed; a 4xx kept the binding.
            let (selected, decision) = policy.select_with_decision(&decode, &info).await;
            let expected = if kept {
                (Some(0), "hit")
            } else {
                (Some(1), "rebind")
            };
            assert_eq!((selected, decision.branch), expected, "{kind:?} {status}");
        }
    }
}

#[tokio::test]
async fn a_prefill_server_error_releases_only_the_prefill_binding() {
    for kind in KINDS {
        let prefill_policy: Arc<dyn LoadBalancingPolicy> =
            Arc::new(SessionAffinityPolicy::dp_sticky());
        let decode_policy: Arc<dyn LoadBalancingPolicy> =
            Arc::new(SessionAffinityPolicy::dp_sticky());
        let (mut p, d) = servers().await;
        let other_prefill = GatedServer::start(WorkerType::Prefill {
            bootstrap_port: None,
        })
        .await;
        let other_decode = GatedServer::start(WorkerType::Decode).await;
        let prefill = [p.worker.clone(), other_prefill.worker.clone()];
        let decode = [d.worker.clone(), other_decode.worker.clone()];
        let mut headers = HeaderMap::new();
        headers.insert("x-session-id", HeaderValue::from_static("session-1"));
        let info = SelectWorkerInfo {
            headers: Some(&headers),
            ..Default::default()
        };

        let (selected, _) = prefill_policy.select_with_decision(&prefill, &info).await;
        assert_eq!(selected, Some(0));
        let (selected, _) = decode_policy.select_with_decision(&decode, &info).await;
        assert_eq!(selected, Some(0));
        let task = dispatch_with_policy(
            kind,
            &p,
            &d,
            false,
            Some(headers.clone()),
            Some(prefill_policy.clone()),
            Some(decode_policy.clone()),
        );
        p.wait_entered().await;
        p.respond(StatusCode::SERVICE_UNAVAILABLE.into_response());
        if matches!(kind, DispatchKind::Vllm) {
            // vLLM sends decode beside prefill; P's failure ends D
            // (`PrefillTask::race`), and the client gets P's 503.
            d.wait_entered().await;
            let response = result(task).await;
            assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
            d.wait_handler_dropped().await;
        } else {
            drop(result(task).await);
        }
        wait_load(&p.worker, 0).await;

        let (selected, decision) = prefill_policy.select_with_decision(&prefill, &info).await;
        assert_eq!((selected, decision.branch), (Some(1), "rebind"), "{kind:?}");
        let (selected, decision) = decode_policy.select_with_decision(&decode, &info).await;
        assert_eq!((selected, decision.branch), (Some(0), "hit"), "{kind:?}");
    }
}

#[tokio::test]
async fn an_idx2idx_prefill_server_error_places_the_decode_session_again() {
    for kind in [
        DispatchKind::Atom,
        DispatchKind::AtomChunked,
        DispatchKind::AtomConcurrent,
    ] {
        let policy: Arc<dyn LoadBalancingPolicy> = Arc::new(SessionAffinityPolicy::dp_sticky());
        let (mut p, mut d) = servers().await;
        let dp_worker = |server: &GatedServer, rank, role| -> Arc<dyn Worker> {
            let url = server.worker.url().to_string();
            Arc::new(DPAwareWorkerBuilder::new_with_type(url, rank, 2, role).build())
        };
        // The prefill runs on the decode's rank 0, as idx2idx maps it.
        let prefill = dp_worker(
            &p,
            0,
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        );
        p.worker = prefill;
        let decode = [
            dp_worker(&d, 0, WorkerType::Decode),
            dp_worker(&d, 1, WorkerType::Decode),
        ];
        d.worker = decode[0].clone();
        let mut headers = HeaderMap::new();
        headers.insert("x-session-id", HeaderValue::from_static("session-1"));
        let info = SelectWorkerInfo {
            headers: Some(&headers),
            ..Default::default()
        };

        let (selected, _) = policy.select_with_decision(&decode, &info).await;
        assert_eq!(selected, Some(0));
        let task = dispatch_with_policy(
            kind,
            &p,
            &d,
            false,
            Some(headers.clone()),
            None,
            Some(policy.clone()),
        );
        p.wait_entered().await;
        p.respond(StatusCode::SERVICE_UNAVAILABLE.into_response());
        assert!(result(task).await.status().is_server_error(), "{kind:?}");

        // The retry places the decode session again, so its prefill maps to
        // the other rank instead of the one that failed.
        let (selected, decision) = policy.select_with_decision(&decode, &info).await;
        assert_eq!((selected, decision.branch), (Some(1), "rebind"), "{kind:?}");
    }
}

#[tokio::test]
async fn decode_http_error_does_not_reacquire_prefill_load() {
    for kind in KINDS {
        let (mut p, mut d) = servers().await;
        let task = dispatch(kind, &p, &d, true);
        p.wait_entered().await;
        p.respond(prefill_response());
        d.wait_entered().await;
        wait_load(&p.worker, 0).await;
        d.respond((StatusCode::SERVICE_UNAVAILABLE, "decode failed").into_response());
        let response = result(task).await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(p.worker.load(), 0);
        assert_eq!(d.worker.load(), 1);
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        assert!(String::from_utf8_lossy(&bytes).contains("decode failed"));
        assert_eq!(d.worker.load(), 0);
    }
}

#[tokio::test]
async fn cancelling_dispatch_releases_pending_load() {
    for kind in [
        DispatchKind::Atom,
        DispatchKind::AtomChunked,
        DispatchKind::Sglang,
    ] {
        let (p, d) = servers().await;
        let task = dispatch(kind, &p, &d, true);
        p.wait_entered().await;
        assert_eq!(p.worker.load(), 1);
        assert_eq!(p.worker.prefill_tokens(), 7);
        assert_eq!(d.worker.load(), 1);
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        assert_eq!(p.worker.load(), 0);
        assert_eq!(p.worker.prefill_tokens(), 0);
        assert_eq!(d.worker.load(), 0);
    }
}

#[tokio::test]
async fn vllm_detached_prefill_retains_load_until_it_finishes() {
    let (mut p, mut d) = servers().await;
    let task = dispatch(DispatchKind::Vllm, &p, &d, true);
    p.wait_entered().await;
    d.wait_entered().await;
    let (response, tx) = stream_response(StatusCode::OK);
    d.respond(response);
    let response = result(task).await;
    drop(response);
    assert_eq!(d.worker.load(), 0);
    assert_eq!(p.worker.load(), 1);
    p.respond(prefill_response());
    wait_load(&p.worker, 0).await;
    drop(tx);
}

/// A decode failure while P still runs leaves P's request open under vLLM
/// Mooncake's default pair policy: P finishes its one token (aborting a P whose
/// KV decode may be pulling parks a Mooncake sender task on the producer). Under
/// a policy that aborts, the router hangs up on P.
#[tokio::test]
async fn vllm_decode_failure_releases_the_running_prefill_unless_the_policy_aborts() {
    let aborting = PushPairPolicy {
        abort_released_prefill: true,
        ..MOONCAKE_PAIR_POLICY
    };
    for (kind, aborted) in [
        (DispatchKind::Vllm, false),
        (DispatchKind::VllmWith(aborting), true),
    ] {
        for streaming in [false, true] {
            let (mut p, mut d) = servers().await;
            let task = dispatch(kind, &p, &d, streaming);
            p.wait_entered().await;
            d.wait_entered().await;
            d.respond((StatusCode::SERVICE_UNAVAILABLE, "decode failed").into_response());
            let response = result(task).await;
            assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
            drop(response);
            if aborted {
                p.wait_handler_dropped().await;
                wait_load(&p.worker, 0).await;
                continue;
            }
            let dropped = timeout(Duration::from_millis(300), p.handler_dropped.notified());
            assert!(
                dropped.await.is_err(),
                "P's request was aborted ({kind:?}, streaming {streaming})"
            );
            assert_eq!(p.worker.load(), 1, "the released P still runs");
            p.respond(prefill_response());
            wait_load(&p.worker, 0).await;
        }
    }
}

/// A streamed pair's reply owns its prefill under a pair policy that aborts:
/// the client leaving after D's headers, D's stream still open, aborts the P
/// still running, as over gRPC. Under the default policy that P is released
/// and runs on.
#[tokio::test]
async fn vllm_streamed_reply_dropped_after_decode_answered_aborts_prefill_only_under_an_aborting_policy(
) {
    let aborting = PushPairPolicy {
        abort_released_prefill: true,
        ..MOONCAKE_PAIR_POLICY
    };
    for (kind, aborted) in [
        (DispatchKind::Vllm, false),
        (DispatchKind::VllmWith(aborting), true),
    ] {
        let (mut p, mut d) = servers().await;
        let task = dispatch(kind, &p, &d, true);
        p.wait_entered().await;
        d.wait_entered().await;
        let (response, tx) = stream_response(StatusCode::OK);
        d.respond(response);
        let response = result(task).await;
        assert_eq!(response.status(), StatusCode::OK);
        // The client goes away after D's headers.
        drop(response);
        timeout(Duration::from_secs(5), tx.closed())
            .await
            .expect("the decode stream was not dropped");
        wait_load(&d.worker, 0).await;
        if aborted {
            p.wait_handler_dropped().await;
            wait_load(&p.worker, 0).await;
            continue;
        }
        let dropped = timeout(Duration::from_millis(300), p.handler_dropped.notified());
        assert!(dropped.await.is_err(), "the released P was aborted");
        assert_eq!(p.worker.load(), 1, "the released P still runs");
        p.respond(prefill_response());
        wait_load(&p.worker, 0).await;
    }
}

/// A decode the router could not connect to never got the request, so
/// nothing will pull P's KV: P is aborted at once, under the default policy
/// too, which releases a P whose decode may have the request.
#[tokio::test]
async fn vllm_decode_refusing_the_connection_aborts_the_prefill_under_any_policy() {
    for streaming in [false, true] {
        let (p, mut d) = servers().await;
        // D no longer listens: connecting to it is refused.
        d.task.abort();
        let _ = (&mut d.task).await;
        let task = dispatch(DispatchKind::Vllm, &p, &d, streaming);
        let response = result(task).await;
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        // Released, P would hold its load until it answers, which it never does.
        wait_load(&p.worker, 0).await;
        assert_eq!(d.worker.load(), 0);
    }
}

/// A streamed decode that has not sent its first bytes within the policy's KV
/// wait limit after P finished ends with a 504 error frame, and D is dropped.
/// Once D answered, its later bytes are not limited.
#[tokio::test]
async fn vllm_kv_wait_limit_ends_a_streamed_decode_that_never_answers() {
    let limited = PushPairPolicy {
        kv_wait: Some(Duration::from_millis(100)),
        ..MOONCAKE_PAIR_POLICY
    };
    let (mut p, mut d) = servers().await;
    let task = dispatch(DispatchKind::VllmWith(limited), &p, &d, true);
    p.wait_entered().await;
    d.wait_entered().await;
    let (response, tx) = stream_response(StatusCode::OK);
    d.respond(response);
    let response = result(task).await;
    p.respond(prefill_response());
    let bytes = timeout(Duration::from_secs(5), response.into_body().collect())
        .await
        .expect("the KV wait limit never fired")
        .unwrap()
        .to_bytes();
    let body = String::from_utf8_lossy(&bytes);
    assert!(body.contains("decode_kv_wait_timeout"), "{body}");
    timeout(Duration::from_secs(5), tx.closed())
        .await
        .expect("the decode stream was not dropped");
    wait_load(&d.worker, 0).await;

    // D answered in time: its later bytes are not limited.
    let (mut p, mut d) = servers().await;
    let task = dispatch(DispatchKind::VllmWith(limited), &p, &d, true);
    p.wait_entered().await;
    d.wait_entered().await;
    let (response, tx) = stream_response(StatusCode::OK);
    d.respond(response);
    let response = result(task).await;
    p.respond(prefill_response());
    tx.send(Ok(Bytes::from_static(b"data: first\n\n"))).unwrap();
    sleep(Duration::from_millis(300)).await;
    tx.send(Ok(Bytes::from_static(b"data: [DONE]\n\n")))
        .unwrap();
    drop(tx);
    let bytes = timeout(Duration::from_secs(5), response.into_body().collect())
        .await
        .unwrap()
        .unwrap()
        .to_bytes();
    assert_eq!(
        String::from_utf8_lossy(&bytes),
        "data: first\n\ndata: [DONE]\n\n"
    );
}

/// A released prefill whose worker never answers is dropped once its release
/// deadline passes (`RELEASED_PREFILL_DEADLINE` in production, a short one
/// here): its work, and so P's load, ends then.
#[tokio::test]
async fn released_vllm_prefill_is_dropped_at_its_deadline() {
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://p:8000")
            .worker_type(WorkerType::Prefill {
                bootstrap_port: None,
            })
            .build(),
    );
    let guard = WorkerLoadGuard::new(worker.clone(), None);
    let work = async move {
        let _guard = guard;
        std::future::pending::<()>().await;
        Ok(())
    };
    let (_cancel, canceled) = tokio::sync::watch::channel(false);
    let deadline = Duration::from_millis(400);
    let task = PrefillTask::spawn(work, canceled, MOONCAKE_PAIR_POLICY, deadline);
    // Released: P keeps running, and keeps its load, until the deadline.
    drop(task);
    sleep(Duration::from_millis(150)).await;
    assert_eq!(worker.load(), 1, "released before the deadline");
    wait_load(&worker, 0).await;
}

/// The KV wait limit is one deadline from P's success to D's first bytes, D's
/// response headers included: a streamed decode still holding its headers at
/// the limit gets a 504 before any downstream headers and D is dropped; one
/// that sends its headers late has only the rest of the limit for its first
/// bytes.
#[tokio::test]
async fn vllm_kv_wait_limit_counts_a_streamed_decode_holding_its_headers() {
    let limited = PushPairPolicy {
        kv_wait: Some(Duration::from_millis(100)),
        ..MOONCAKE_PAIR_POLICY
    };
    let (mut p, d) = servers().await;
    let task = dispatch(DispatchKind::VllmWith(limited), &p, &d, true);
    p.wait_entered().await;
    d.wait_entered().await;
    p.respond(prefill_response());
    // D holds its headers past the limit.
    let response = result(task).await;
    assert_eq!(response.status(), StatusCode::GATEWAY_TIMEOUT);
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let body = String::from_utf8_lossy(&bytes);
    assert!(body.contains("decode_kv_wait_timeout"), "{body}");
    d.wait_handler_dropped().await;
    wait_load(&d.worker, 0).await;

    // D's headers come 350 ms into a 500 ms limit: its first bytes have the
    // remaining 150 ms, not a fresh 500 ms.
    let limited = PushPairPolicy {
        kv_wait: Some(Duration::from_millis(500)),
        ..MOONCAKE_PAIR_POLICY
    };
    let (mut p, mut d) = servers().await;
    let task = dispatch(DispatchKind::VllmWith(limited), &p, &d, true);
    p.wait_entered().await;
    d.wait_entered().await;
    p.respond(prefill_response());
    sleep(Duration::from_millis(350)).await;
    let (response, tx) = stream_response(StatusCode::OK);
    d.respond(response);
    let response = result(task).await;
    assert_eq!(response.status(), StatusCode::OK);
    let answered = Instant::now();
    let bytes = timeout(Duration::from_secs(5), response.into_body().collect())
        .await
        .expect("the KV wait limit never fired")
        .unwrap()
        .to_bytes();
    let waited = answered.elapsed();
    let body = String::from_utf8_lossy(&bytes);
    assert!(body.contains("decode_kv_wait_timeout"), "{body}");
    assert!(
        waited < Duration::from_millis(400),
        "the first bytes got a fresh limit after D's headers: {waited:?}"
    );
    timeout(Duration::from_secs(5), tx.closed())
        .await
        .expect("the decode stream was not dropped");
}

/// A streamed decode answering an error status and then stalling its body is
/// held to the same KV wait limit, pushed or pulled: a 504, D dropped and its
/// load freed. An error body that comes in time keeps D's status.
async fn check_kv_wait_limits_a_stalled_decode_error_body(pull: bool) {
    let limited = PushPairPolicy {
        kv_wait: Some(Duration::from_millis(100)),
        ..MOONCAKE_PAIR_POLICY
    };
    let kind = if pull {
        DispatchKind::VllmPull(limited)
    } else {
        DispatchKind::VllmWith(limited)
    };
    for stall in [true, false] {
        let (mut p, mut d) = servers().await;
        let task = dispatch(kind, &p, &d, true);
        p.wait_entered().await;
        p.respond(prefill_response());
        d.wait_entered().await;
        let (response, tx) = stream_response(StatusCode::SERVICE_UNAVAILABLE);
        let tx = if stall {
            Some(tx)
        } else {
            tx.send(Ok(Bytes::from_static(b"{\"message\":\"decode busy\"}")))
                .unwrap();
            drop(tx);
            None
        };
        d.respond(response);
        let response = result(task).await;
        let status = response.status();
        let bytes = timeout(Duration::from_secs(5), response.into_body().collect())
            .await
            .expect("the response body never ended")
            .unwrap()
            .to_bytes();
        let body = String::from_utf8_lossy(&bytes);
        if let Some(tx) = tx {
            assert_eq!(status, StatusCode::GATEWAY_TIMEOUT, "{body}");
            assert!(body.contains("decode_kv_wait_timeout"), "{body}");
            timeout(Duration::from_secs(5), tx.closed())
                .await
                .expect("the decode error body was not dropped");
        } else {
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
            assert!(body.contains("decode busy"), "{body}");
        }
        wait_load(&d.worker, 0).await;
    }
}

#[tokio::test]
async fn vllm_kv_wait_limit_ends_a_pushed_decode_error_body_that_stalls() {
    check_kv_wait_limits_a_stalled_decode_error_body(false).await;
}

#[tokio::test]
async fn vllm_pull_after_prefill_kv_wait_limit_ends_a_decode_error_body_that_stalls() {
    check_kv_wait_limits_a_stalled_decode_error_body(true).await;
}

/// Pulling after prefill over HTTP, the same KV wait limit runs from P's answer:
/// a decode holding its headers past it gets a 504 and is dropped, and one that
/// answered but holds its first bytes ends with the 504 error frame. Both free D.
#[tokio::test]
async fn vllm_pull_after_prefill_kv_wait_limits_decode_headers_and_first_bytes() {
    let limited = PushPairPolicy {
        kv_wait: Some(Duration::from_millis(100)),
        ..MOONCAKE_PAIR_POLICY
    };
    // D holds its headers.
    let (mut p, d) = servers().await;
    let task = dispatch(DispatchKind::VllmPull(limited), &p, &d, true);
    p.wait_entered().await;
    p.respond(prefill_response());
    d.wait_entered().await;
    let response = timeout(Duration::from_secs(5), result(task))
        .await
        .expect("the KV wait limit never fired on D's headers");
    assert_eq!(response.status(), StatusCode::GATEWAY_TIMEOUT);
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let body = String::from_utf8_lossy(&bytes);
    assert!(body.contains("decode_kv_wait_timeout"), "{body}");
    d.wait_handler_dropped().await;
    wait_load(&d.worker, 0).await;

    // D answers at once but holds its first bytes.
    let (mut p, mut d) = servers().await;
    let task = dispatch(DispatchKind::VllmPull(limited), &p, &d, true);
    p.wait_entered().await;
    p.respond(prefill_response());
    d.wait_entered().await;
    let (response, tx) = stream_response(StatusCode::OK);
    d.respond(response);
    let response = result(task).await;
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = timeout(Duration::from_secs(5), response.into_body().collect())
        .await
        .expect("the KV wait limit never fired on D's first bytes")
        .unwrap()
        .to_bytes();
    let body = String::from_utf8_lossy(&bytes);
    assert!(body.contains("decode_kv_wait_timeout"), "{body}");
    timeout(Duration::from_secs(5), tx.closed())
        .await
        .expect("the decode stream was not dropped");
    wait_load(&d.worker, 0).await;
}

async fn check_vllm_prefill_failure_before_decode_headers(streaming: bool) {
    let (mut p, d) = servers().await;
    let task = dispatch(DispatchKind::Vllm, &p, &d, streaming);
    p.wait_entered().await;
    d.wait_entered().await;
    p.respond((StatusCode::SERVICE_UNAVAILABLE, "prefill overloaded").into_response());
    let response = result(task).await;
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    // The router cancelled D, which was still waiting for KV.
    d.wait_handler_dropped().await;
    let body = response.into_body().collect().await.unwrap().to_bytes();
    let body = String::from_utf8_lossy(&body);
    assert!(body.contains("prefill_error"), "{body}");
    assert!(
        body.contains("prefill overloaded"),
        "P's body reaches the client: {body}"
    );
    wait_load(&p.worker, 0).await;
    wait_load(&d.worker, 0).await;
}

#[tokio::test]
async fn vllm_prefill_failure_cancels_pending_streaming_decode() {
    check_vllm_prefill_failure_before_decode_headers(true).await;
}

#[tokio::test]
async fn vllm_prefill_failure_cancels_pending_buffered_decode() {
    check_vllm_prefill_failure_before_decode_headers(false).await;
}

#[tokio::test]
async fn vllm_prefill_failure_interrupts_open_decode_stream() {
    let (mut p, mut d) = servers().await;
    let task = dispatch(DispatchKind::Vllm, &p, &d, true);
    p.wait_entered().await;
    d.wait_entered().await;
    let (response, tx) = stream_response(StatusCode::OK);
    d.respond(response);
    let response = result(task).await;
    p.respond(StatusCode::SERVICE_UNAVAILABLE.into_response());
    let bytes = timeout(Duration::from_secs(5), response.into_body().collect())
        .await
        .expect("prefill failure left the decode stream open")
        .unwrap()
        .to_bytes();
    assert!(String::from_utf8_lossy(&bytes).contains("prefill_error"));
    // The router dropped D's open stream.
    timeout(Duration::from_secs(5), tx.closed())
        .await
        .expect("the decode stream was not dropped");
    wait_load(&p.worker, 0).await;
    wait_load(&d.worker, 0).await;
    drop(tx);
}

#[tokio::test]
async fn vllm_prefill_failure_interrupts_buffered_decode_body() {
    let (mut p, mut d) = servers().await;
    let task = dispatch(DispatchKind::Vllm, &p, &d, false);
    p.wait_entered().await;
    d.wait_entered().await;
    let (response, tx) = stream_response(StatusCode::OK);
    d.respond(response);
    p.respond(StatusCode::SERVICE_UNAVAILABLE.into_response());
    let response = result(task).await;
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    drop(response);
    // The router dropped D's body while it was still being read.
    timeout(Duration::from_secs(5), tx.closed())
        .await
        .expect("the decode body was not dropped");
    wait_load(&p.worker, 0).await;
    wait_load(&d.worker, 0).await;
    drop(tx);
}

#[tokio::test]
async fn vllm_prefill_failure_reports_transport_error() {
    let (p, d) = servers().await;
    p.task.abort();
    tokio::task::yield_now().await;
    let response = result(dispatch(DispatchKind::Vllm, &p, &d, false)).await;
    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    let body = response.into_body().collect().await.unwrap().to_bytes();
    assert!(String::from_utf8_lossy(&body).contains("prefill_server_error"));
    wait_load(&p.worker, 0).await;
    wait_load(&d.worker, 0).await;
}

/// A 200 response whose body breaks after its first chunk. `flushed` fires
/// once the server asks the body for its next chunk, which it does after
/// writing the headers and the first chunk; the body then fails when `broken`
/// is sent. On the test's single-threaded runtime the server flushes those
/// bytes before the test runs again, so the client sees a body-read error
/// rather than a transport error.
fn response_broken_after_headers() -> (Response, Arc<Notify>, oneshot::Sender<()>) {
    let flushed = Arc::new(Notify::new());
    let (broken, broken_rx) = oneshot::channel::<()>();
    let signal = flushed.clone();
    let body = futures_util::stream::unfold(
        (0, Some(broken_rx), signal),
        |(step, broken_rx, signal)| async move {
            match step {
                0 => Some((
                    Ok::<_, std::io::Error>(Bytes::from_static(b"{\"choices\":")),
                    (1, broken_rx, signal),
                )),
                1 => {
                    signal.notify_one();
                    let _ = broken_rx?.await;
                    Some((
                        Err(std::io::Error::other("prefill body interrupted")),
                        (2, None, signal),
                    ))
                }
                _ => None,
            }
        },
    );
    let response = Response::builder()
        .status(StatusCode::OK)
        .header(CONTENT_TYPE, "application/json")
        .body(Body::from_stream(body))
        .unwrap();
    (response, flushed, broken)
}

/// A 200 means P finished and its KV waits for D's pull: a body-read error
/// after it does not fail the request.
#[tokio::test]
async fn vllm_prefill_body_read_error_after_success_keeps_decode() {
    let (mut p, mut d) = servers().await;
    let task = dispatch(DispatchKind::Vllm, &p, &d, false);
    p.wait_entered().await;
    d.wait_entered().await;
    let (response, flushed, broken) = response_broken_after_headers();
    p.respond(response);
    timeout(Duration::from_secs(5), flushed.notified())
        .await
        .expect("P's headers were not sent");
    broken.send(()).unwrap();
    wait_load(&p.worker, 0).await;
    d.respond(axum::Json(json!({"choices": []})).into_response());
    let response = result(task).await;
    assert_eq!(response.status(), StatusCode::OK);
    drop(response);
    wait_load(&d.worker, 0).await;
}

#[tokio::test]
async fn vllm_prefill_aborted_before_it_starts_records_no_dispatch() {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _recorder = metrics::set_default_local_recorder(&recorder);
    let mut p = GatedServer::start(WorkerType::Prefill {
        bootstrap_port: None,
    })
    .await;
    // The decode request fails to build before the detached prefill task runs.
    let d = GatedServer::start_with_api_key(WorkerType::Decode, Some("bad\nkey")).await;

    let task = dispatch(DispatchKind::Vllm, &p, &d, false);
    assert_eq!(result(task).await.status(), StatusCode::SERVICE_UNAVAILABLE);
    sleep(Duration::from_millis(20)).await;
    assert!(p.captured.try_recv().is_err());
    let rendered = handle.render();
    assert!(
        !rendered.contains("mesh_selected_dp_rank_total"),
        "{rendered}"
    );
}

#[tokio::test]
async fn nonstreaming_dispatch_releases_prefill_before_decode_body() {
    for kind in KINDS {
        let (mut p, mut d) = servers().await;
        let task = dispatch(kind, &p, &d, false);
        p.wait_entered().await;
        assert_eq!(p.worker.load(), 1);
        p.respond(prefill_response());
        d.wait_entered().await;
        wait_load(&p.worker, 0).await;
        assert_eq!(d.worker.load(), 1);
        d.respond(axum::Json(json!({"text":"done"})).into_response());
        let response = result(task).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(p.worker.load(), 0);
        assert_eq!(d.worker.load(), 0);
    }
}

#[tokio::test]
async fn dual_dispatch_error_cancels_the_pending_peer() {
    for fail_prefill in [true, false] {
        let (mut p, mut d) = servers().await;
        let task = dispatch(DispatchKind::Sglang, &p, &d, true);
        p.wait_entered().await;
        d.wait_entered().await;
        assert_eq!(p.worker.load(), 1);
        assert_eq!(d.worker.load(), 1);
        let failed = if fail_prefill { &mut p } else { &mut d };
        failed.respond(StatusCode::SERVICE_UNAVAILABLE.into_response());
        let response = result(task).await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        drop(response);
        assert_eq!(p.worker.load(), 0);
        assert_eq!(d.worker.load(), 0);
    }
}

async fn check_stalled_dual_dispatch_error(fail_prefill: bool) {
    for streaming in [true, false] {
        let (mut p, mut d) = servers().await;
        let task = dispatch(DispatchKind::Sglang, &p, &d, streaming);
        p.wait_entered().await;
        d.wait_entered().await;
        assert_eq!(p.worker.prefill_tokens(), 7);
        let (failed, peer) = if fail_prefill {
            (&mut p, &d)
        } else {
            (&mut d, &p)
        };
        let (response, tx) = stream_response(StatusCode::SERVICE_UNAVAILABLE);
        failed.respond(response);

        // Keep the error body open: the peer must be cancelled on headers,
        // without waiting for the failing worker's error payload to arrive.
        wait_load(&peer.worker, 0).await;
        assert_eq!(failed.worker.load(), 1);
        assert!(!task.is_finished());
        tx.send(Ok(Bytes::from_static(b"upstream unavailable")))
            .unwrap();
        drop(tx);

        let response = result(task).await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        assert!(String::from_utf8_lossy(&bytes).contains("upstream unavailable"));
        assert_eq!(p.worker.load(), 0);
        assert_eq!(p.worker.prefill_tokens(), 0);
        assert_eq!(d.worker.load(), 0);
    }
}

#[tokio::test]
async fn stalled_prefill_error_body_cancels_pending_decode() {
    check_stalled_dual_dispatch_error(true).await;
}

#[tokio::test]
async fn stalled_decode_error_body_cancels_pending_prefill() {
    check_stalled_dual_dispatch_error(false).await;
}

#[tokio::test]
async fn atom_chunked_dispatch_starts_decode_before_prefill_completes() {
    let (mut p, mut d) = servers().await;
    let task = dispatch(DispatchKind::AtomChunked, &p, &d, false);
    // P has not produced any response. D must nevertheless be able to
    // preallocate and send its write request to every PP stage.
    p.wait_entered().await;
    d.wait_entered().await;
    assert!(!task.is_finished());
    p.respond(axum::Json(json!({"choices": []})).into_response());
    wait_load(&p.worker, 0).await;
    assert_eq!(d.worker.load(), 1);
    d.respond(axum::Json(json!({"choices": ["decoded"]})).into_response());
    let response = timeout(Duration::from_secs(5), task)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(
        serde_json::from_slice::<Value>(&bytes).unwrap(),
        json!({"choices": ["decoded"]})
    );
}

#[tokio::test]
async fn atom_chunked_streaming_lifecycle() {
    for end in [
        StreamEnd::Eof,
        StreamEnd::Done,
        StreamEnd::Disconnect,
        StreamEnd::Error,
    ] {
        check_streaming_lifecycle(DispatchKind::AtomChunked, end).await;
    }
}

#[tokio::test]
async fn atom_chunked_http_error_cancels_the_pending_peer() {
    for fail_prefill in [true, false] {
        let (mut p, mut d) = servers().await;
        let task = dispatch(DispatchKind::AtomChunked, &p, &d, false);
        p.wait_entered().await;
        d.wait_entered().await;
        let response = (StatusCode::SERVICE_UNAVAILABLE, "failed").into_response();
        if fail_prefill {
            p.respond(response);
        } else {
            d.respond(response);
        }
        let response = result(task).await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(p.worker.load(), 0);
        assert_eq!(d.worker.load(), 0);
    }
}

/// A chunked P error whose body stalls: D, which has already allocated KV, is
/// dropped as soon as P's error status arrives, before P's body is read; the
/// client then gets P's status and body.
#[tokio::test]
async fn atom_chunked_prefill_error_drops_decode_before_reading_the_body() {
    let (mut p, d) = servers().await;
    let task = dispatch(DispatchKind::AtomChunked, &p, &d, false);
    p.wait_entered().await;
    d.wait_entered().await;
    let (response, body) = stream_response(StatusCode::SERVICE_UNAVAILABLE);
    p.respond(response);
    // P's body has not ended, yet D's request and reservation are already gone.
    d.wait_handler_dropped().await;
    wait_load(&d.worker, 0).await;
    assert!(!task.is_finished());
    body.send(Ok(Bytes::from_static(b"prefill overloaded")))
        .unwrap();
    drop(body);
    let response = result(task).await;
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    assert!(
        String::from_utf8_lossy(&bytes).contains("prefill overloaded"),
        "{bytes:?}"
    );
    wait_load(&p.worker, 0).await;
    assert_eq!(d.worker.load(), 0);
}

#[tokio::test]
async fn atom_chunked_decode_admission_rejection_cancels_pending_prefill() {
    for streaming in [false, true] {
        let (p, mut d) = servers().await;
        let task = dispatch(DispatchKind::AtomChunked, &p, &d, streaming);
        p.wait_entered().await;
        d.wait_entered().await;
        // D rejects before enqueue/200 headers. P is still waiting for ready
        // and never supplies a response; the HTTP error must end both leases.
        d.respond((StatusCode::BAD_REQUEST, "unsupported chunked topology").into_response());
        assert_eq!(result(task).await.status(), StatusCode::BAD_REQUEST);
        assert_eq!(p.worker.load(), 0);
        assert_eq!(d.worker.load(), 0);
    }
}

/// An early-handoff prefill answer (wire contract v1): NDJSON whose lines the
/// test writes through the returned sender.
fn early_prefill_response() -> (
    Response,
    mpsc::UnboundedSender<Result<Bytes, std::io::Error>>,
) {
    let (tx, rx) = mpsc::unbounded_channel();
    let response = Response::builder()
        .status(StatusCode::OK)
        .header(CONTENT_TYPE, "application/x-ndjson")
        .header("x-atom-pd-early-handoff", "1")
        .body(Body::from_stream(UnboundedReceiverStream::new(rx)))
        .unwrap();
    (response, tx)
}

/// Line 1, split over two chunks so the relay has to join them.
fn send_early_handoff_line(tx: &mpsc::UnboundedSender<Result<Bytes, std::io::Error>>) {
    let line = json!({
        "id": "cmpl-p",
        "prompt_token_ids": [5, 6, 7],
        "kv_transfer_params": {
            "do_remote_prefill": true, "do_remote_decode": false,
            "chunked_transfer": true, "transfer_id": "xfer-early", "dp_rank": 3,
            "remote_host": "10.0.0.1", "remote_handshake_port": 6301,
        },
    })
    .to_string()
        + "\n";
    let (head, tail) = line.split_at(line.len() / 2);
    tx.send(Ok(Bytes::from(head.to_string()))).unwrap();
    tx.send(Ok(Bytes::from(tail.to_string()))).unwrap();
}

fn prefill_done_line(ok: bool) -> Bytes {
    let reason = if ok { json!("length") } else { json!("abort") };
    Bytes::from(
        json!({"atom_pd_prefill_done": {"ok": ok, "finish_reason": reason}}).to_string() + "\n",
    )
}

async fn decode_request_body(d: &mut GatedServer) -> Value {
    let body = timeout(Duration::from_secs(5), d.bodies.recv())
        .await
        .unwrap()
        .unwrap();
    serde_json::from_slice(&body).unwrap()
}

#[tokio::test]
async fn atom_early_handoff_starts_decode_and_holds_prefill_load_until_done() {
    for streaming in [false, true] {
        let (mut p, mut d) = servers().await;
        let task = dispatch(DispatchKind::Atom, &p, &d, streaming);
        p.wait_entered().await;
        let (response, p_tx) = early_prefill_response();
        p.respond(response);
        send_early_handoff_line(&p_tx);

        // D gets its request from line 1, before P reports the prefill's end.
        d.wait_entered().await;
        let decode_body = decode_request_body(&mut d).await;
        let kv = &decode_body["kv_transfer_params"];
        assert_eq!(kv["remote_dp_rank"], 3, "{decode_body}");
        assert_eq!(kv["remote_dp_size"], 1, "{decode_body}");
        assert_eq!(kv["remote_tp_size"], 1, "{decode_body}");
        assert_eq!(kv["transfer_id"], "xfer-early", "{decode_body}");
        assert_eq!(kv["chunked_transfer"], true, "{decode_body}");
        assert_eq!(kv["remote_host"], "10.0.0.1", "{decode_body}");
        assert_eq!(kv["prompt_token_ids"], json!([5, 6, 7]), "{decode_body}");

        // P is still prefilling: its load stays held while D waits.
        sleep(Duration::from_millis(150)).await;
        assert_eq!(p.worker.load(), 1, "P load must be held until line 2");
        assert_eq!(p.worker.prefill_tokens(), 7, "P still holds the prompt");
        assert_eq!(d.worker.load(), 1);
        assert!(!task.is_finished());

        p_tx.send(Ok(prefill_done_line(true))).unwrap();
        drop(p_tx);
        wait_load(&p.worker, 0).await;
        assert_eq!(p.worker.prefill_tokens(), 0);
        assert_eq!(d.worker.load(), 1);

        d.respond(axum::Json(json!({"choices": ["decoded"]})).into_response());
        let response = result(task).await;
        assert_eq!(response.status(), StatusCode::OK, "streaming={streaming}");
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(
            serde_json::from_slice::<Value>(&bytes).unwrap(),
            json!({"choices": ["decoded"]})
        );
        assert_eq!((p.worker.load(), d.worker.load()), (0, 0));
    }
}

/// D's headers can come before P's line 2 (a streaming D answers at once).
/// The response goes out; P stays charged until its line 2, whatever it says.
#[tokio::test]
async fn atom_early_handoff_holds_prefill_past_decode_headers_until_line_two() {
    for ok in [true, false] {
        let (mut p, mut d) = servers().await;
        let task = dispatch(DispatchKind::Atom, &p, &d, true);
        p.wait_entered().await;
        let (response, p_tx) = early_prefill_response();
        p.respond(response);
        send_early_handoff_line(&p_tx);
        d.wait_entered().await;
        let (response, d_tx) = stream_response(StatusCode::OK);
        d.respond(response);
        let response = result(task).await;
        assert_eq!(response.status(), StatusCode::OK);
        sleep(Duration::from_millis(150)).await;
        assert_eq!(p.worker.load(), 1, "ok={ok}: P load held until line 2");
        assert_eq!(p.worker.prefill_tokens(), 7);
        // A failure reported after D's headers is only logged; D ends on its own.
        p_tx.send(Ok(prefill_done_line(ok))).unwrap();
        drop(p_tx);
        wait_load(&p.worker, 0).await;
        assert_eq!(p.worker.prefill_tokens(), 0);
        assert_eq!(d.worker.load(), 1);
        d_tx.send(Ok(Bytes::from_static(b"data: [DONE]\n\n")))
            .unwrap();
        drop(d_tx);
        response.into_body().collect().await.unwrap();
        assert_eq!((p.worker.load(), d.worker.load()), (0, 0));
    }
}

/// If the client leaves after D's headers, P's load still ends with P's line 2.
#[tokio::test]
async fn atom_early_handoff_client_disconnect_keeps_prefill_charged_until_line_two() {
    let (mut p, mut d) = servers().await;
    let task = dispatch(DispatchKind::Atom, &p, &d, true);
    p.wait_entered().await;
    let (response, p_tx) = early_prefill_response();
    p.respond(response);
    send_early_handoff_line(&p_tx);
    d.wait_entered().await;
    let (response, _d_tx) = stream_response(StatusCode::OK);
    d.respond(response);
    drop(result(task).await);
    assert_eq!(d.worker.load(), 0);
    assert_eq!(p.worker.load(), 1);
    p_tx.send(Ok(prefill_done_line(true))).unwrap();
    drop(p_tx);
    wait_load(&p.worker, 0).await;
}

#[derive(Clone, Copy, Debug)]
enum EarlyPrefillFailure {
    NotOk,
    EofWithoutDone,
    StreamError,
}

#[tokio::test]
async fn atom_early_handoff_prefill_failure_cancels_decode() {
    for failure in [
        EarlyPrefillFailure::NotOk,
        EarlyPrefillFailure::EofWithoutDone,
        EarlyPrefillFailure::StreamError,
    ] {
        let (mut p, mut d) = servers().await;
        let task = dispatch(DispatchKind::Atom, &p, &d, true);
        p.wait_entered().await;
        let (response, p_tx) = early_prefill_response();
        p.respond(response);
        send_early_handoff_line(&p_tx);
        d.wait_entered().await;
        match failure {
            EarlyPrefillFailure::NotOk => p_tx.send(Ok(prefill_done_line(false))).unwrap(),
            EarlyPrefillFailure::EofWithoutDone => {}
            EarlyPrefillFailure::StreamError => p_tx
                .send(Err(std::io::Error::other("prefill died")))
                .unwrap(),
        }
        drop(p_tx);
        let response = result(task).await;
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY, "{failure:?}");
        assert_eq!(response.headers()["x-mesh-error-code"], "prefill_error");
        // D's request was dropped before it answered.
        timeout(
            Duration::from_secs(5),
            d.response.as_mut().unwrap().closed(),
        )
        .await
        .unwrap_or_else(|_| panic!("{failure:?}: decode request was not cancelled"));
        assert_eq!((p.worker.load(), d.worker.load()), (0, 0), "{failure:?}");
        assert_eq!(p.worker.prefill_tokens(), 0);
    }
}

#[tokio::test]
async fn atom_early_handoff_decode_error_cancels_running_prefill() {
    let (mut p, mut d) = servers().await;
    let task = dispatch(DispatchKind::Atom, &p, &d, false);
    p.wait_entered().await;
    let (response, p_tx) = early_prefill_response();
    p.respond(response);
    send_early_handoff_line(&p_tx);
    d.wait_entered().await;
    d.respond((StatusCode::BAD_REQUEST, "cannot receive a chunked transfer").into_response());
    let response = result(task).await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    // P's body is dropped: the relay stops reading it and frees P's load.
    assert_eq!((p.worker.load(), d.worker.load()), (0, 0));
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    assert!(String::from_utf8_lossy(&bytes).contains("cannot receive a chunked transfer"));
    timeout(Duration::from_secs(5), p_tx.closed())
        .await
        .unwrap();
}

#[tokio::test]
async fn atom_early_handoff_unparsable_first_line_skips_decode() {
    let (mut p, d) = servers().await;
    let task = dispatch(DispatchKind::Atom, &p, &d, false);
    p.wait_entered().await;
    let (response, p_tx) = early_prefill_response();
    p.respond(response);
    p_tx.send(Ok(Bytes::from_static(b"not json\n"))).unwrap();
    let response = result(task).await;
    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(
        response.headers()["x-mesh-error-code"],
        "prefill_parse_error"
    );
    assert_eq!((p.worker.load(), d.worker.load()), (0, 0));
    assert!(timeout(Duration::from_millis(20), d.entered.notified())
        .await
        .is_err());
}

/// A P asked for an early handoff may still answer the legacy way (an old P,
/// or one that declined this request): the relay behaves as today.
#[tokio::test]
async fn atom_legacy_prefill_answer_without_early_header_keeps_relay() {
    let (mut p, mut d) = servers().await;
    let task = dispatch(DispatchKind::Atom, &p, &d, false);
    p.wait_entered().await;
    p.respond(
        axum::Json(json!({"prompt_token_ids": [9, 9],
            "kv_transfer_params": {"dp_rank": 2, "remote_block_ids": [1]}}))
        .into_response(),
    );
    d.wait_entered().await;
    // Legacy: P's load is gone as soon as it answered.
    wait_load(&p.worker, 0).await;
    let decode_body = decode_request_body(&mut d).await;
    let kv = &decode_body["kv_transfer_params"];
    assert_eq!(kv["remote_dp_rank"], 2, "{decode_body}");
    assert_eq!(kv["remote_block_ids"], json!([1]), "{decode_body}");
    assert_eq!(kv["prompt_token_ids"], json!([9, 9]), "{decode_body}");
    d.respond(axum::Json(json!({"choices": []})).into_response());
    assert_eq!(result(task).await.status(), StatusCode::OK);
    assert_eq!((p.worker.load(), d.worker.load()), (0, 0));
}

/// Two P instances behind one router. A request whose P answered early (line
/// 1) and whose D already answered is still prefilling on that P, so P keeps
/// its load until line 2 and the prefill policy (`cache_aware`, with the
/// recipe's balance thresholds) sends the next request to the other, idle P,
/// even though the busy P holds its prefix. Line 2 then releases the load.
/// (Before this design P's guard went at line 1, so a still-prefilling P
/// looked idle and drew the next requests.)
#[tokio::test]
async fn atom_early_handoff_multi_prefill_routes_by_in_flight_prefill_load() {
    use crate::policies::{CacheAwareConfig, CacheAwarePolicy};

    let (mut p1, mut d) = servers().await;
    let p2 = GatedServer::start(WorkerType::Prefill {
        bootstrap_port: None,
    })
    .await;
    let prefills: Vec<Arc<dyn Worker>> = vec![p1.worker.clone(), p2.worker.clone()];
    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        cache_threshold: 1.0,
        balance_abs_threshold: 0,
        balance_rel_threshold: 1.0,
        eviction_interval_secs: 0,
        max_tree_size: 1000,
    });
    policy.init_workers(&prefills);
    let info = SelectWorkerInfo {
        request_text: Some("the shared system prompt"),
        ..Default::default()
    };
    // The first request's prefix goes to P1.
    assert_eq!(policy.select_worker(&prefills[..1], &info).await, Some(0));

    let task = dispatch(DispatchKind::Atom, &p1, &d, false);
    p1.wait_entered().await;
    let (response, p_tx) = early_prefill_response();
    p1.respond(response);
    send_early_handoff_line(&p_tx);
    d.wait_entered().await;
    d.respond(axum::Json(json!({"choices": ["decoded"]})).into_response());
    // D answered (its headers and body are out) while P1 still prefills.
    assert_eq!(result(task).await.status(), StatusCode::OK);
    assert_eq!(p1.worker.load(), 1, "P1 stays charged until line 2");
    assert_eq!(p1.worker.prefill_tokens(), 7);
    assert_eq!(p2.worker.load(), 0);

    // The next request with the same prefix goes to the idle P2.
    assert_eq!(policy.select_worker(&prefills, &info).await, Some(1));

    // Line 2 ends P1's prefill and its charge.
    p_tx.send(Ok(prefill_done_line(true))).unwrap();
    drop(p_tx);
    wait_load(&p1.worker, 0).await;
    assert_eq!(p1.worker.prefill_tokens(), 0);
    assert_eq!(
        (p1.worker.load(), p2.worker.load(), d.worker.load()),
        (0, 0, 0)
    );
}

/// Places a request of `session` on a prefill of `prefills` with dp_sticky and sends it
/// through the vLLM dispatch, charged as the planner charges it.
async fn dispatch_dp_sticky_vllm(
    router: &PDRouter,
    policy: &SessionAffinityPolicy,
    prefills: &[Arc<dyn Worker>],
    decode: &Arc<dyn Worker>,
    session: &str,
    prompt: &str,
) -> (usize, JoinHandle<Response>) {
    let mut headers = HeaderMap::new();
    headers.insert("x-session-id", HeaderValue::from_str(session).unwrap());
    let info = SelectWorkerInfo {
        headers: Some(&headers),
        request_text: Some(prompt),
        ..Default::default()
    };
    let (selected, decision) = policy.select_with_decision(prefills, &info).await;
    let selected = selected.unwrap();
    let placement = router
        .reserve_pair(
            PlacementPlan::Pair {
                prefill: prefills[selected].clone(),
                decode: decode.clone(),
                prefill_policy: "dp_sticky",
                decode_policy: "round_robin",
                decode_tokens: None,
                prefill_tokens: decision.prefill_tokens.unwrap_or(0),
            },
            Some(&headers),
        )
        .unwrap();
    let router = router.clone();
    let task = tokio::spawn(async move {
        let context = PDRequestContext {
            route: "/v1/chat/completions",
            batch_size: None,
            is_stream: false,
            return_logprob: false,
            request_text: None,
            tokens: None,
            media_count: 0,
            model_id: None,
            headers: Some(Arc::new(headers.clone())),
        };
        // A pair policy that aborts: a cancelled request's prefill leg ends with it.
        let aborting = PushPairPolicy {
            abort_released_prefill: true,
            ..MOONCAKE_PAIR_POLICY
        };
        router
            .dispatch_vllm_push_internal(
                Some(&headers),
                json!({}),
                json!({}),
                context,
                placement,
                Instant::now(),
                None,
                aborting,
            )
            .await
    });
    (selected, task)
}

/// dp_sticky places a new prefill session on the rank with the least prefill in
/// flight; the vLLM prefill leg's completion, failure and cancellation release it.
#[tokio::test]
async fn dp_sticky_places_new_sessions_by_in_flight_vllm_prefill() {
    let prefill = || {
        IngressBackend::start(WorkerType::Prefill {
            bootstrap_port: None,
        })
    };
    let (mut p0, mut p1) = (prefill().await, prefill().await);
    let mut decode = IngressBackend::start(WorkerType::Decode).await;
    let decode_worker = decode.worker.clone();
    let prefills = [p0.worker.clone(), p1.worker.clone()];
    let router = tests::create_test_pd_router();
    let policy = SessionAffinityPolicy::dp_sticky_prefill(Default::default());
    // 4096 bytes of routing text stand for 1024 prompt tokens.
    let prompt = "x".repeat(4096);
    let place = |session: &'static str| {
        dispatch_dp_sticky_vllm(
            &router,
            &policy,
            &prefills,
            &decode_worker,
            session,
            &prompt,
        )
    };

    let (rank, a) = place("a").await;
    assert_eq!(rank, 0);
    assert_eq!((p0.worker.load(), p0.worker.prefill_tokens()), (1, 1024));
    let (rank, b) = place("b").await;
    assert_eq!(rank, 1, "rank 0 is prefilling a");
    let (_, a_prefill) = p0.next_request().await;
    let (_, b_prefill) = p1.next_request().await;

    // Completion releases rank 0, which then takes c over rank 1 (equal sessions).
    a_prefill.send(prefill_response()).unwrap();
    wait_load(&p0.worker, 0).await;
    assert_eq!(p0.worker.prefill_tokens(), 0);
    let (rank, c) = place("c").await;
    assert_eq!(rank, 0);

    // A failed prefill releases rank 0: d goes there though it holds two sessions.
    let (_, c_prefill) = p0.next_request().await;
    c_prefill
        .send(StatusCode::SERVICE_UNAVAILABLE.into_response())
        .unwrap();
    // The failed prefill ends c's request with P's status and drops its decode.
    assert_eq!(result(c).await.status(), StatusCode::SERVICE_UNAVAILABLE);
    wait_load(&p0.worker, 0).await;
    assert_eq!(p0.worker.prefill_tokens(), 0);
    let (rank, d_task) = place("d").await;
    assert_eq!(rank, 0);

    // A cancelled request aborts its prefill leg (the pair policy aborts) and
    // releases rank 0.
    let (_, _d_prefill) = p0.next_request().await;
    d_task.abort();
    assert!(d_task.await.unwrap_err().is_cancelled());
    wait_load(&p0.worker, 0).await;
    assert_eq!(p0.worker.prefill_tokens(), 0);
    assert_eq!(p1.worker.prefill_tokens(), 1024, "b is still prefilling");
    let (rank, e) = place("e").await;
    assert_eq!(rank, 0);
    let (_, e_prefill) = p0.next_request().await;

    for reply in [b_prefill, e_prefill] {
        reply.send(prefill_response()).unwrap();
    }
    // vLLM sends decode beside prefill; it answers only now.
    let _decode = tokio::spawn(async move {
        while let Some((_, reply)) = decode.requests.recv().await {
            let _ = reply.send(axum::Json(json!({"choices": []})).into_response());
        }
    });
    for task in [a, b, e] {
        assert_eq!(result(task).await.status(), StatusCode::OK);
    }
    wait_load(&p0.worker, 0).await;
    wait_load(&p1.worker, 0).await;
}

#[tokio::test]
async fn moriio_write_dispatches_decode_before_prefill_returns_without_read_metadata() {
    for stream in [false, true] {
        let mut p = IngressBackend::start(WorkerType::Prefill {
            bootstrap_port: None,
        })
        .await;
        let mut d = IngressBackend::start(WorkerType::Decode).await;
        let task = dispatch_moriio_mode(
            &p,
            &d,
            json!({"stream":stream,"max_tokens":64,"tools":[{"type":"function"}]}),
            "/v1/chat/completions",
            true,
        );
        let (prefill, p_reply) = p.next_request().await;
        let (decode, d_reply) = d.next_request().await;
        assert_eq!(prefill["kv_transfer_params"]["remote_dp_size"], 4);
        assert_eq!(decode["kv_transfer_params"]["remote_dp_size"], 1);
        assert_eq!(
            decode["kv_transfer_params"]["remote_dp_rank_override"],
            false
        );
        assert_eq!(prefill["request_id"], decode["request_id"]);
        assert_eq!(decode["max_tokens"], 64);
        assert!(decode["tools"].is_array());
        p_reply
            .send(axum::Json(json!({"choices":[]})).into_response())
            .unwrap();
        d_reply
            .send(axum::Json(json!({"choices":[{"text":"ok"}]})).into_response())
            .unwrap();
        let response = result(task).await;
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        assert!(String::from_utf8_lossy(&bytes).contains("ok"));
        wait_load(&p.worker, 0).await;
        wait_load(&d.worker, 0).await;
    }
}

/// MoRI-IO WRITE pairs follow [`PushPairPolicy::ABORT`]: a streamed reply
/// owns its prefill, so the client leaving after decode's headers aborts a P
/// still running, as D's stream is dropped at the same point.
#[tokio::test]
async fn moriio_write_streamed_reply_dropped_after_decode_answered_aborts_prefill() {
    let mut p = IngressBackend::start(WorkerType::Prefill {
        bootstrap_port: None,
    })
    .await;
    let mut d = IngressBackend::start(WorkerType::Decode).await;
    let task = dispatch_moriio_mode(
        &p,
        &d,
        json!({"stream": true}),
        "/v1/chat/completions",
        true,
    );
    let (_, mut p_reply) = p.next_request().await;
    let (_, d_reply) = d.next_request().await;
    let (response, tx) = stream_response(StatusCode::OK);
    d_reply.send(response).unwrap();
    let response = result(task).await;
    assert_eq!(response.status(), StatusCode::OK);
    // The client goes away after D's headers, P still running.
    drop(response);
    timeout(Duration::from_secs(5), tx.closed())
        .await
        .expect("the decode stream was not dropped");
    timeout(Duration::from_secs(5), p_reply.closed())
        .await
        .expect("the prefill request was not aborted");
    wait_load(&p.worker, 0).await;
    wait_load(&d.worker, 0).await;
}

#[tokio::test]
async fn moriio_write_prefill_failure_cancels_pending_decode_and_releases_load() {
    let mut p = IngressBackend::start(WorkerType::Prefill {
        bootstrap_port: None,
    })
    .await;
    let mut d = IngressBackend::start(WorkerType::Decode).await;
    let task = dispatch_moriio_mode(
        &p,
        &d,
        json!({"stream":false}),
        "/v1/chat/completions",
        true,
    );
    let (_, p_reply) = p.next_request().await;
    let (_, _d_reply) = d.next_request().await;
    p_reply
        .send((StatusCode::INTERNAL_SERVER_ERROR, "prefill failed").into_response())
        .unwrap();
    let response = result(task).await;
    assert!(response.status().is_server_error());
    drop(response);
    wait_load(&p.worker, 0).await;
    wait_load(&d.worker, 0).await;
}

/// The P/D router built for `--backend vllm` (`PDRouter::new`, from the app context's
/// backend profile) sends a rank in vLLM's `X-data-parallel-rank` header and leaves the
/// body as it is. The worker is rank 3 of the deployment and the second engine of its
/// own API server, whose ranks start at 2: the header carries that index, 1.
#[tokio::test]
async fn a_vllm_pd_router_names_a_ranks_local_index_in_the_rank_header() {
    use crate::{
        app_context::AppContext,
        config::{BackendType, PolicyConfig, RouterConfig, RoutingMode, VllmKvConnector},
        core::prepare_pool::PreparePoolRuntime,
    };

    let p = IngressBackend::start(WorkerType::Prefill {
        bootstrap_port: None,
    })
    .await;
    let d = IngressBackend::start(WorkerType::Decode).await;
    let config = RouterConfig {
        mode: RoutingMode::PrefillDecode {
            prefill_urls: vec![(p.worker.url().to_string(), None)],
            decode_urls: vec![d.worker.url().to_string()],
            prefill_policy: None,
            decode_policy: None,
            encode: Default::default(),
        },
        policy: PolicyConfig::RoundRobin,
        backend: BackendType::Vllm,
        vllm_kv_connector: VllmKvConnector::MoriioRead,
        ..Default::default()
    };
    let pool = PreparePoolRuntime::new(config.resolved_prepare_pool().unwrap()).unwrap();
    let app = Arc::new(
        AppContext::from_config(config, 5, pool.handle())
            .await
            .unwrap(),
    );
    app.worker_registry.register(p.worker.clone());
    app.worker_registry.register(d.worker.clone());
    let router = PDRouter::new(&app).await.unwrap();

    let rank = DPAwareWorkerBuilder::new_with_type("http://decode:8000", 3, 2, WorkerType::Decode)
        .first_rank(2)
        .build();
    let body = json!({"model": "m", "prompt": "hi"});
    for route in ["/v1/completions", "/v1/chat/completions"] {
        let (prepared, headers) = router
            .prepare_worker_request(&rank, route, body.clone(), None)
            .await
            .unwrap();
        assert_eq!(prepared, body, "{route}");
        assert_eq!(
            headers[super::super::ingress::DP_RANK_HEADER],
            "1",
            "{route}"
        );
    }
}

/// A vLLM Mooncake P/D router with a DP-aware prefill pool. The two prefill workers are the
/// engines of one API server, ranks 2 and 3 of the deployment. The router asks the bootstrap
/// server at that instance's host (a DP-aware worker's own URL, `base@rank`, parses to the
/// rank as its host), and names each worker's engine by the index the bootstrap server lists
/// it under, which is its index within the API server.
#[tokio::test]
async fn a_vllm_mooncake_pd_router_reads_the_bootstrap_server_of_a_dp_aware_prefill() {
    use crate::{
        app_context::AppContext,
        config::{BackendType, PolicyConfig, RouterConfig, RoutingMode, VllmKvConnector},
        core::prepare_pool::PreparePoolRuntime,
    };

    let bootstrap = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let bootstrap_port = bootstrap.local_addr().unwrap().port();
    let bootstrap_app = Router::new().route(
        "/query",
        axum::routing::get(|| async {
            axum::Json(json!({
                "0": {"engine_id": "engine-of-rank-2"},
                "1": {"engine_id": "engine-of-rank-3"},
            }))
        }),
    );
    let bootstrap_task =
        tokio::spawn(async move { axum::serve(bootstrap, bootstrap_app).await.unwrap() });

    let prefill_base = "http://127.0.0.1:8000";
    let prefills: Vec<Arc<dyn Worker>> = [2, 3]
        .into_iter()
        .map(|rank| {
            let role = WorkerType::Prefill {
                bootstrap_port: Some(bootstrap_port),
            };
            Arc::new(
                DPAwareWorkerBuilder::new_with_type(prefill_base, rank, 2, role)
                    .first_rank(2)
                    .model_id("pd-ingress-test")
                    .build(),
            ) as Arc<dyn Worker>
        })
        .collect();
    let decode: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://127.0.0.1:8001")
            .worker_type(WorkerType::Decode)
            .model_id("pd-ingress-test")
            .build(),
    );
    let config = RouterConfig {
        mode: RoutingMode::PrefillDecode {
            prefill_urls: vec![(prefill_base.to_string(), Some(bootstrap_port))],
            decode_urls: vec![decode.url().to_string()],
            prefill_policy: None,
            decode_policy: None,
            encode: Default::default(),
        },
        policy: PolicyConfig::RoundRobin,
        backend: BackendType::Vllm,
        vllm_kv_connector: VllmKvConnector::Mooncake,
        ..Default::default()
    };
    let pool = PreparePoolRuntime::new(config.resolved_prepare_pool().unwrap()).unwrap();
    let app = Arc::new(
        AppContext::from_config(config, 5, pool.handle())
            .await
            .unwrap(),
    );
    for prefill in &prefills {
        app.worker_registry.register(prefill.clone());
    }
    app.worker_registry.register(decode.clone());
    // A query sent to a host read from `base@rank` would not come back.
    let router = timeout(Duration::from_secs(10), PDRouter::new(&app))
        .await
        .expect("the bootstrap query is answered")
        .unwrap();

    let engines = ["engine-of-rank-2", "engine-of-rank-3"];
    for (prefill, engine) in prefills.iter().zip(engines) {
        let pair = router
            .adapter
            .prepare_pair(prefill.as_ref(), decode.as_ref())
            .unwrap();
        let mut decode_body = json!({"prompt": "hi"});
        router
            .adapter
            .inject_decode_fields(&mut decode_body, &pair)
            .unwrap();
        let kv = &decode_body["kv_transfer_params"];
        assert_eq!(
            kv["remote_bootstrap_addr"],
            format!("http://127.0.0.1:{bootstrap_port}"),
            "{}",
            prefill.url()
        );
        assert_eq!(kv["remote_engine_id"], engine, "{}", prefill.url());
    }
    bootstrap_task.abort();
}
