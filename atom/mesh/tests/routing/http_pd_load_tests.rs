//! PD load accounting and credential forwarding to prefill and decode workers.
use super::*;
use crate::{
    core::{BasicWorkerBuilder, WorkerType},
    policies::{DpStickyPolicy, LoadBalancingPolicy, SelectWorkerInfo},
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
    Vllm,
    Sglang,
}

const KINDS: [DispatchKind; 3] = [DispatchKind::Atom, DispatchKind::Vllm, DispatchKind::Sglang];

struct GatedServer {
    worker: Arc<dyn Worker>,
    entered: Arc<Notify>,
    captured: mpsc::UnboundedReceiver<HeaderMap>,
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
        let (tx, rx) = oneshot::channel::<Response>();
        let response = Arc::new(Mutex::new(Some(rx)));
        let (capture, captured) = mpsc::unbounded_channel();
        let app = Router::new().route(
            "/v1/chat/completions",
            post(move |headers: HeaderMap| {
                let notify = notify.clone();
                let response = response.clone();
                let capture = capture.clone();
                async move {
                    capture.send(headers).unwrap();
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
            captured,
            response: Some(tx),
            task,
        }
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
    dispatch_with_policy(kind, p, d, streaming, headers, None)
}

fn dispatch_with_policy(
    kind: DispatchKind,
    p: &GatedServer,
    d: &GatedServer,
    streaming: bool,
    headers: Option<HeaderMap>,
    decode_policy: Option<Arc<dyn LoadBalancingPolicy>>,
) -> JoinHandle<Response> {
    let mut router = tests::create_test_pd_router();
    if let Some(policy) = decode_policy {
        router.policy_registry.set_decode_policy(policy);
    }
    let prefill = p.worker.clone();
    let decode = d.worker.clone();
    let mut info = AtomPrefillInfo::default();
    info.tp_sizes.insert(prefill.url().to_string(), 1);
    let atom = Arc::new(AtomAdapter::new(Arc::new(info)));
    let ctx = atom
        .prepare_pair(prefill.as_ref(), decode.as_ref())
        .unwrap();
    router.atom_adapter = Some(atom);
    tokio::spawn(async move {
        let context = PDRequestContext {
            route: "/v1/chat/completions",
            batch_size: None,
            is_stream: streaming,
            return_logprob: false,
            request_text: None,
            tokens: None,
            carries_media: false,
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
                },
                headers.as_ref(),
            )
            .unwrap();
        match kind {
            DispatchKind::Atom | DispatchKind::AtomChunked => {
                let decode_body = if matches!(kind, DispatchKind::AtomChunked) {
                    json!({"kv_transfer_params": {"chunked_transfer": true}})
                } else {
                    json!({})
                };
                router
                    .dispatch_metadata_relay_internal(
                        headers.as_ref(),
                        json!({}),
                        decode_body,
                        context,
                        placement,
                        ctx,
                        Instant::now(),
                        None,
                    )
                    .await
            }
            DispatchKind::Vllm => {
                router
                    .dispatch_vllm_push_internal(
                        headers.as_ref(),
                        json!({}),
                        json!({}),
                        context,
                        placement,
                        Instant::now(),
                        None,
                        None,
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
        let app = Router::new().route(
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
    let peers = write.then(|| {
        vec![
            moriio_peer(&p.worker, "127.0.0.1", 6300, 1, 1),
            moriio_peer(&d.worker, "127.0.0.1", 6400, 1, 4),
        ]
    });
    dispatch_moriio_peers(p, d, body, route, write, peers)
}

fn moriio_peer(
    worker: &Arc<dyn Worker>,
    host: &str,
    port: u16,
    tp_size: usize,
    dp_size: usize,
) -> crate::config::VllmMoriioPeer {
    crate::config::VllmMoriioPeer {
        url: worker.base_url().into(),
        host: host.into(),
        handshake_port: port,
        notify_port: port + 100,
        tp_size,
        dp_size,
        ..Default::default()
    }
}

/// A MoRI-IO dispatch with explicit `--vllm-moriio-peers` (READ: optional).
fn dispatch_moriio_peers(
    p: &IngressBackend,
    d: &IngressBackend,
    body: Value,
    route: &'static str,
    write: bool,
    peers: Option<Vec<crate::config::VllmMoriioPeer>>,
) -> JoinHandle<Response> {
    let mut router = tests::create_test_pd_router();
    router.backend = BackendType::Vllm;
    router.vllm_kv_connector = if write {
        VllmKvConnector::MoriioWrite
    } else {
        VllmKvConnector::MoriioRead
    };
    let peers = peers.unwrap_or_default();
    router.adapter = if write {
        Arc::new(VllmMoriioWriteAdapter::new(peers).unwrap())
    } else {
        Arc::new(VllmMoriioAdapter::new(&peers).unwrap())
    };
    let placement = router
        .reserve_pair(
            PlacementPlan::Pair {
                prefill: p.worker.clone(),
                decode: d.worker.clone(),
                prefill_policy: "random",
                decode_policy: "random",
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
            carries_media: false,
            model_id: None,
            headers: None,
        };
        let mut headers = HeaderMap::new();
        headers.insert(
            "x-request-id",
            HeaderValue::from_static("caller-legacy-mori-address"),
        );
        headers.insert("x-session-id", HeaderValue::from_static("session"));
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

    p.respond(prefill_response());
    d.wait_entered().await;
    wait_load(&p.worker, 0).await;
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
    let policy: Arc<dyn LoadBalancingPolicy> = Arc::new(DpStickyPolicy::new());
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
            policy,
        )
    };

    assert_eq!(policy.select_worker(&decode, &info).await, Some(0));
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
    assert_eq!(policy.select_worker(&decode, &info).await, Some(1));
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
        },
        Some(&headers),
    );
    drop(reservation.unwrap());
    assert!(b.captured.try_recv().is_err());
    assert!(changes().is_empty());
    assert_eq!(decode_dispatches(), 1);

    // The first request B receives is compared against A.
    assert_eq!(policy.select_worker(&decode, &info).await, Some(1));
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
        assert_eq!(d.worker.load(), 1);
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        assert_eq!(p.worker.load(), 0);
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

async fn check_vllm_prefill_failure_before_decode_headers(streaming: bool) {
    let (mut p, d) = servers().await;
    let task = dispatch(DispatchKind::Vllm, &p, &d, streaming);
    p.wait_entered().await;
    d.wait_entered().await;
    p.respond(StatusCode::SERVICE_UNAVAILABLE.into_response());
    let response = result(task).await;
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    drop(response);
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
    assert!(String::from_utf8_lossy(&bytes).contains("prefill_server_error"));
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
    drop(response);
    wait_load(&p.worker, 0).await;
    wait_load(&d.worker, 0).await;
}

#[tokio::test]
async fn vllm_prefill_failure_reports_incomplete_body() {
    let (mut p, d) = servers().await;
    let task = dispatch(DispatchKind::Vllm, &p, &d, false);
    p.wait_entered().await;
    d.wait_entered().await;
    let (response, tx) = stream_response(StatusCode::OK);
    p.respond(response);
    tx.send(Err(std::io::Error::other("prefill body interrupted")))
        .unwrap();
    drop(tx);
    let response = result(task).await;
    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    drop(response);
    wait_load(&p.worker, 0).await;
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

/// P DEP4 over WRITE: the prefill leg carries `X-data-parallel-rank` (the
/// global rank decode will notify), decode does not, and decode's metadata names
/// that rank with leadership so any decode rank sends the notify.
#[tokio::test]
async fn moriio_write_prefill_dep4_pins_prefill_rank_header_and_decode_notify_target() {
    let mut p = IngressBackend::start(WorkerType::Prefill {
        bootstrap_port: None,
    })
    .await;
    let mut d = IngressBackend::start(WorkerType::Decode).await;
    let peers = vec![
        moriio_peer(&p.worker, "10.0.0.1", 26000, 1, 4),
        crate::config::VllmMoriioPeer {
            dp_size_local: Some(4),
            dp_start_rank: Some(0),
            ..moriio_peer(&d.worker, "10.0.0.2", 26004, 1, 8)
        },
        crate::config::VllmMoriioPeer {
            dp_size_local: Some(4),
            dp_start_rank: Some(4),
            ..moriio_peer(&d.worker, "10.0.0.3", 26004, 1, 8)
        },
    ];
    let task = dispatch_moriio_peers(
        &p,
        &d,
        json!({"stream":false,"max_tokens":8}),
        "/v1/chat/completions",
        true,
        Some(peers),
    );
    let (prefill, p_reply) = p.next_request().await;
    let (decode, d_reply) = d.next_request().await;
    let rank = p.headers.lock()[0]["x-data-parallel-rank"]
        .to_str()
        .unwrap()
        .parse::<u64>()
        .unwrap();
    assert!(rank < 4);
    assert_eq!(
        p.headers.lock()[0]
            .get_all("x-data-parallel-rank")
            .iter()
            .count(),
        1
    );
    assert!(d.headers.lock()[0].get("x-data-parallel-rank").is_none());
    let (pkv, dkv) = (
        &prefill["kv_transfer_params"],
        &decode["kv_transfer_params"],
    );
    assert_eq!(dkv["remote_dp_rank"], rank);
    assert_eq!(dkv["remote_dp_size"], 4);
    // The prefill's legacy single entry leaves its pods to vLLM's serve config.
    assert!(dkv.get("remote_hosts").is_none());
    assert_eq!(dkv["remote_host"], "10.0.0.1");
    assert_eq!(dkv["is_request_leader"], true);
    assert_eq!(pkv["remote_hosts"], json!(["10.0.0.2", "10.0.0.3"]));
    assert_eq!(pkv["remote_dp_size"], 8);
    assert_eq!(pkv["remote_dp_size_local"], 4);
    assert_eq!(prefill["request_id"], decode["request_id"]);
    p_reply
        .send(axum::Json(json!({"choices":[]})).into_response())
        .unwrap();
    d_reply
        .send(axum::Json(json!({"choices":[{"text":"ok"}]})).into_response())
        .unwrap();
    assert_eq!(result(task).await.status(), StatusCode::OK);
    wait_load(&p.worker, 0).await;
    wait_load(&d.worker, 0).await;
}

/// WRITE with prefill DP=1 sends no rank header (unchanged from #3593).
#[tokio::test]
async fn moriio_write_prefill_dp1_sends_no_rank_header() {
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
    let (_, d_reply) = d.next_request().await;
    for server in [&p, &d] {
        assert!(server.headers.lock()[0]
            .get("x-data-parallel-rank")
            .is_none());
    }
    p_reply
        .send(axum::Json(json!({"choices":[]})).into_response())
        .unwrap();
    d_reply
        .send(axum::Json(json!({"choices":[]})).into_response())
        .unwrap();
    assert_eq!(result(task).await.status(), StatusCode::OK);
}

/// READ with P DEP4 on one node: the rank P reports is relayed verbatim; a
/// prefill pool spanning nodes is rejected before decode.
#[tokio::test]
async fn moriio_read_relays_prefill_dp_rank_and_rejects_spanning_prefill_pool() {
    for (local, ok) in [(4, true), (2, false)] {
        let mut p = IngressBackend::start(WorkerType::Prefill {
            bootstrap_port: None,
        })
        .await;
        let mut d = IngressBackend::start(WorkerType::Decode).await;
        let task = dispatch_moriio(&p, &d, json!({"stream": false}), "/v1/chat/completions");
        let (prefill, reply) = p.next_request().await;
        assert!(p.headers.lock()[0].get("x-data-parallel-rank").is_none());
        let mut kv = moriio_metadata(&prefill);
        kv["remote_dp_size"] = json!(4);
        kv["remote_dp_size_local"] = json!(local);
        kv["remote_dp_rank"] = json!(3);
        reply
            .send(axum::Json(json!({"kv_transfer_params": kv})).into_response())
            .unwrap();
        if ok {
            let (decode, reply) = d.next_request().await;
            assert_eq!(decode["kv_transfer_params"], kv);
            reply
                .send(axum::Json(json!({"choices":[]})).into_response())
                .unwrap();
            assert_eq!(result(task).await.status(), StatusCode::OK);
        } else {
            let response = result(task).await;
            assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
            assert_eq!(
                response.headers()["x-mesh-error-code"],
                "invalid_moriio_metadata"
            );
            assert!(d.requests.try_recv().is_err());
        }
        wait_load(&p.worker, 0).await;
        wait_load(&d.worker, 0).await;
    }
}

/// READ learns from the first answer that a prefill pool spans nodes; later
/// requests to that prefill fail before dispatch, so they hold no producer
/// blocks until the READ abort timeout.
#[tokio::test]
async fn moriio_read_unreadable_prefill_pool_is_not_dispatched_again() {
    let mut p = IngressBackend::start(WorkerType::Prefill {
        bootstrap_port: None,
    })
    .await;
    let mut d = IngressBackend::start(WorkerType::Decode).await;
    let mut router = tests::create_test_pd_router();
    router.backend = BackendType::Vllm;
    router.vllm_kv_connector = VllmKvConnector::MoriioRead;
    router.adapter = Arc::new(VllmMoriioAdapter::new(&[]).unwrap());
    let (prefill_worker, decode_worker) = (p.worker.clone(), d.worker.clone());
    let send = |router: PDRouter| {
        let placement = router
            .reserve_pair(
                PlacementPlan::Pair {
                    prefill: prefill_worker.clone(),
                    decode: decode_worker.clone(),
                    prefill_policy: "random",
                    decode_policy: "random",
                },
                None,
            )
            .unwrap();
        tokio::spawn(async move {
            let context = PDRequestContext {
                route: "/v1/chat/completions",
                is_stream: false,
                batch_size: None,
                return_logprob: false,
                request_text: None,
                tokens: None,
                carries_media: false,
                model_id: None,
                headers: None,
            };
            router
                .execute_reserved(None, json!({"stream": false}), context, placement)
                .await
        })
    };
    let task = send(router.clone());
    let (prefill, reply) = p.next_request().await;
    let mut kv = moriio_metadata(&prefill);
    kv["remote_dp_size"] = json!(8);
    kv["remote_dp_size_local"] = json!(4);
    reply
        .send(axum::Json(json!({"kv_transfer_params": kv})).into_response())
        .unwrap();
    let response = result(task).await;
    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(
        response.headers()["x-mesh-error-code"],
        "invalid_moriio_metadata"
    );
    drop(response);

    let response = result(send(router)).await;
    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(
        response.headers()["x-mesh-error-code"],
        "unsupported_pd_topology"
    );
    drop(response);
    assert!(p.requests.try_recv().is_err());
    assert!(d.requests.try_recv().is_err());
    wait_load(&p.worker, 0).await;
    wait_load(&d.worker, 0).await;
}

/// READ with declared peers P TP4 -> D TP1 (DEP4): a producer reporting a TP
/// size other than the declared one is rejected before decode.
#[tokio::test]
async fn moriio_read_with_peers_checks_reported_topology() {
    let mut p = IngressBackend::start(WorkerType::Prefill {
        bootstrap_port: None,
    })
    .await;
    let mut d = IngressBackend::start(WorkerType::Decode).await;
    let peers = vec![
        moriio_peer(&p.worker, "127.0.0.1", 6300, 4, 1),
        moriio_peer(&d.worker, "127.0.0.1", 6400, 1, 4),
    ];
    let task = dispatch_moriio_peers(
        &p,
        &d,
        json!({"stream": false}),
        "/v1/chat/completions",
        false,
        Some(peers),
    );
    let (prefill, reply) = p.next_request().await;
    let mut kv = moriio_metadata(&prefill);
    kv["tp_size"] = json!(1);
    reply
        .send(axum::Json(json!({"kv_transfer_params": kv})).into_response())
        .unwrap();
    let response = result(task).await;
    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    assert!(d.requests.try_recv().is_err());
}
