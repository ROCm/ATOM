use super::*;
use crate::core::{
    prepare_pool::{PoolConfig, PreparePoolRuntime},
    BasicWorkerBuilder,
};
use serde_json::json;
use std::{
    collections::HashSet,
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};

fn default_pool() -> PoolConfig {
    crate::config::RouterConfig::default()
        .resolved_prepare_pool()
        .unwrap()
}

#[test]
fn response_state_never_fails_over_to_a_different_owner() {
    let parsed = ParsedInference::parse(
        "/v1/responses",
        br#"{"model":"m","input":"next","previous_response_id":"resp-1"}"#,
    )
    .unwrap();
    let first: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://127.0.0.1:1")
            .model_id("m")
            .build(),
    );
    let second: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://127.0.0.1:2")
            .model_id("m")
            .build(),
    );
    assert!(parsed.requires_state_domain());
    first.set_healthy(false);
    assert_eq!(
        IngressRouting::validate_state_domain(&[first.clone(), second])
            .unwrap_err()
            .code,
        "stateful_routing_unsupported"
    );
    assert!(IngressRouting::validate_state_domain(&[first]).is_ok());
    let shared = [1, 2].map(|port| {
        Arc::new(
            BasicWorkerBuilder::new(format!("http://127.0.0.1:{port}"))
                .labels(HashMap::from([(
                    "mesh.responses_state".into(),
                    "shared".into(),
                )]))
                .build(),
        ) as Arc<dyn Worker>
    });
    assert!(IngressRouting::validate_state_domain(&shared).is_ok());
    let background = ParsedInference::parse(
        "/v1/responses",
        br#"{"model":"m","input":"new","background":true}"#,
    )
    .unwrap();
    assert!(!background.requires_state_domain());
}

#[tokio::test]
async fn capabilities_and_exact_token_routing_are_explicit() {
    let worker = BasicWorkerBuilder::new("http://127.0.0.1:1")
        .labels(HashMap::from([(
            "mesh.apis".into(),
            "/v1/messages, /v1/chat/completions".into(),
        )]))
        .build();
    assert!(EndpointSpec::find("/v1/messages")
        .unwrap()
        .supports(&worker));
    assert!(!EndpointSpec::find("/v1/responses")
        .unwrap()
        .supports(&worker));
    let config = crate::config::RouterConfig {
        policy: crate::config::PolicyConfig::PrefixHash {
            prefix_token_count: 4,
            load_factor: 1.25,
        },
        ..Default::default()
    };
    let _pool = PreparePoolRuntime::new(default_pool()).unwrap();
    let app = AppContext::from_config(config, 5, _pool.handle())
        .await
        .unwrap();
    for path in ["/v1/messages", "/v1/responses"] {
        let body = if path.ends_with("messages") {
            json!({"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":1})
        } else {
            json!({"model":"m","input":"hi"})
        };
        let parsed = ParsedInference::parse(path, &serde_json::to_vec(&body).unwrap()).unwrap();
        assert_eq!(
            EndpointSpec::find(path)
                .unwrap()
                .validate_topology(true)
                .unwrap_err()
                .code,
            "unsupported_api_topology"
        );
        let sent = serde_json::to_vec(&body).unwrap();
        let routing = IngressRouting::new(&app);
        let result = app
            .prepare_pool
            .submit(app.prepare_pool.prepare_deadline(), move |ctx| {
                routing.prepare(&parsed, &sent, ctx)
            })
            .await
            .unwrap()
            .wait()
            .await
            .unwrap();
        assert_eq!(result.unwrap_err().code, "token_routing_unsupported");
    }
}

fn prefix_hash() -> crate::config::PolicyConfig {
    crate::config::PolicyConfig::PrefixHash {
        prefix_token_count: 4,
        load_factor: 1.25,
    }
}

/// A byte-level tokenizer twice: as HuggingFace loads it, and encoding with fastokens.
fn huggingface_and_fastokens(
    chat_template: &str,
) -> (
    tempfile::TempDir,
    Arc<dyn crate::tokenizer::traits::Tokenizer>,
    Arc<dyn crate::tokenizer::traits::Tokenizer>,
) {
    use crate::routers::test_mocks::tokenizer::{byte_level_tokenizer_dir, BYTE_LEVEL_MERGES};
    let config = json!({"chat_template": chat_template});
    let dir = byte_level_tokenizer_dir(BYTE_LEVEL_MERGES, false, config);
    let path = dir.path().join("tokenizer.json");
    let hf = crate::tokenizer::factory::create_tokenizer(path.to_str().unwrap()).unwrap();
    let fast = crate::routers::prepare::fast_tokenizer::FastTokenizer::new(hf.clone(), &path, 0);
    (dir, hf, Arc::new(fast.unwrap()))
}

/// Models fastokens encodes tokenize up to a limit of their own, and render their
/// chats with the HuggingFace template.
#[tokio::test]
async fn fastokens_models_tokenize_up_to_their_own_limit() {
    let mut config = crate::config::RouterConfig {
        policy: prefix_hash(),
        ..Default::default()
    };
    config.prepare_pool.max_tokenize_bytes = Some(16);
    config.fastokens.max_tokenize_bytes = Some(1024);
    let _pool = PreparePoolRuntime::new(default_pool()).unwrap();
    let app = AppContext::from_config(config, 5, _pool.handle())
        .await
        .unwrap();
    let template =
        "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}";
    let (_dir, hf, fast) = huggingface_and_fastokens(template);
    for (model, tokenizer) in [("hf", hf.clone()), ("fast", fast)] {
        app.tokenizer_registry
            .load(&TokenizerRegistry::generate_id(), model, model, || async {
                Ok(tokenizer)
            })
            .await
            .unwrap();
    }
    let long = "the weather ".repeat(100);
    for prompt in ["the weather in 2026 is fine", &long] {
        for (route, body, text) in [
            (
                "/v1/completions",
                json!({"prompt": prompt}),
                prompt.to_string(),
            ),
            (
                "/v1/chat/completions",
                json!({"messages": [{"role": "user", "content": prompt}]}),
                format!("<|im_start|>user\n{prompt}<|im_end|>\n"),
            ),
        ] {
            for model in ["hf", "fast"] {
                let mut body = body.clone();
                body["model"] = json!(model);
                let parsed =
                    ParsedInference::parse(route, &serde_json::to_vec(&body).unwrap()).unwrap();
                let sent = serde_json::to_vec(&body).unwrap();
                let routing = IngressRouting::new(&app);
                let result = app
                    .prepare_pool
                    .submit(app.prepare_pool.prepare_deadline(), move |ctx| {
                        routing.prepare(&parsed, &sent, ctx)
                    })
                    .await
                    .unwrap()
                    .wait()
                    .await
                    .unwrap();
                if model == "hf" || prompt.len() > 1024 {
                    assert_eq!(
                        result.unwrap_err().code,
                        "tokenizer_input_too_large",
                        "{route} {model}"
                    );
                } else {
                    let tokens = result.unwrap().1.unwrap().ids;
                    assert_eq!(
                        tokens,
                        hf.encode(&text, false).unwrap().token_ids(),
                        "{route}"
                    );
                }
            }
        }
    }
}

/// A chat whose effort its model's template rejects and ATOM accepts
/// tokenizes under the model's reasoning controls, with the effort ATOM takes.
#[tokio::test]
async fn chats_tokenize_with_the_effort_their_model_takes() {
    let config = crate::config::RouterConfig {
        policy: prefix_hash(),
        ..Default::default()
    };
    let _pool = PreparePoolRuntime::new(default_pool()).unwrap();
    let app = AppContext::from_config(config, 5, _pool.handle())
        .await
        .unwrap();
    // As V4.1's, the template rejects an effort it has no budget for.
    let template = concat!(
        "{%- if reasoning_effort is defined and reasoning_effort not in ['low', 'medium', 'high', 'max'] -%}",
        "{{ raise_exception('Invalid reasoning effort') }}{%- endif -%}",
        "{{ messages[0].content }}/{{ thinking_mode | default('-') }}/{{ reasoning_effort | default('-') }}",
    );
    let (_dir, hf, _) = huggingface_and_fastokens(template);
    let id = TokenizerRegistry::generate_id();
    let tokenizer = hf.clone();
    app.tokenizer_registry
        .load(&id, "m", "m", || async { Ok(tokenizer) })
        .await
        .unwrap();
    let v41 = Some(ChatControls::DeepseekV41);
    for (controls, effort, want) in [
        (None, "medium", Ok("hi/-/medium")),
        (None, "minimal", Err("invalid_request")),
        // ATOM's V4.1 encoder adapter renders thinking mode unless told otherwise.
        (v41, "minimal", Ok("hi/thinking/low")),
        (v41, "medium", Ok("hi/thinking/high")),
        (v41, "none", Ok("hi/chat/-")),
        (v41, "ultra", Err("invalid_request")),
    ] {
        match controls {
            Some(controls) => app.chat_controls.write().insert(id.clone(), controls),
            None => app.chat_controls.write().remove(&id),
        };
        let body = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": effort,
        });
        let parsed =
            ParsedInference::parse("/v1/chat/completions", &serde_json::to_vec(&body).unwrap())
                .unwrap();
        let sent = serde_json::to_vec(&body).unwrap();
        let routing = IngressRouting::new(&app);
        let result = app
            .prepare_pool
            .submit(app.prepare_pool.prepare_deadline(), move |ctx| {
                routing.prepare(&parsed, &sent, ctx)
            })
            .await
            .unwrap()
            .wait()
            .await
            .unwrap();
        let tokens = result
            .map(|(_, tokens)| tokens.unwrap().ids)
            .map_err(|error| error.code);
        let want = want.map(|prompt| hf.encode(prompt, false).unwrap().token_ids().to_vec());
        assert_eq!(tokens, want, "{body}");
    }
}
fn json_headers() -> HeaderMap {
    let mut headers = HeaderMap::new();
    headers.insert(
        "content-type",
        http::HeaderValue::from_static("application/json"),
    );
    headers
}

async fn preparation_test_router(
    pd: bool,
    policy: crate::config::PolicyConfig,
) -> (
    PreparePoolRuntime,
    Arc<AppContext>,
    Arc<dyn crate::routers::RouterTrait>,
) {
    let pool = PreparePoolRuntime::new(default_pool()).unwrap();
    let mut config = crate::config::RouterConfig {
        policy,
        backend: crate::config::BackendType::Sglang,
        disable_retries: true,
        ..Default::default()
    };
    if pd {
        config.mode = crate::config::RoutingMode::PrefillDecode {
            prefill_urls: vec![],
            decode_urls: vec![],
            prefill_policy: None,
            decode_policy: None,
            encode: Default::default(),
        };
    }
    let app = Arc::new(
        AppContext::from_config(config, 5, pool.handle())
            .await
            .unwrap(),
    );
    let router: Arc<dyn crate::routers::RouterTrait> = if pd {
        Arc::new(
            crate::routers::http_pd_router::PDRouter::new(&app)
                .await
                .unwrap(),
        )
    } else {
        Arc::new(
            crate::routers::http_router::Router::new(&app)
                .await
                .unwrap(),
        )
    };
    (pool, app, router)
}

#[tokio::test]
async fn lightweight_http_routing_needs_no_second_pool_submission() {
    for pd in [false, true] {
        let (pool, app, router) =
            preparation_test_router(pd, crate::config::PolicyConfig::RoundRobin).await;
        let mut requests = Vec::new();
        for (path, body) in [
            (
                "/generate",
                json!({"model":"m","text":"test","vendor":{"keep":[1,2]}}),
            ),
            (
                "/v1/chat/completions",
                json!({"model":"m","messages":[{"role":"user","content":"test"}]}),
            ),
            ("/v1/completions", json!({"model":"m","prompt":"test"})),
            (
                "/v1/messages",
                json!({"model":"m","messages":[{"role":"user","content":"test"}],"max_tokens":1}),
            ),
            ("/v1/responses", json!({"model":"m","input":"test"})),
        ] {
            let request = InferenceEnvelope::parse(
                path.parse().unwrap(),
                json_headers(),
                Bytes::from(serde_json::to_vec(&body).unwrap()),
                &app,
            )
            .await
            .unwrap();
            assert!(request.metadata.text.is_empty());
            if pd {
                assert_eq!(request.pd_body.as_ref(), Some(&body));
            }
            requests.push(request);
        }
        let model_metadata = requests[0].metadata.clone();
        let mut expired = InferenceEnvelope::parse(
            "/generate".parse().unwrap(),
            json_headers(),
            Bytes::from_static(br#"{"model":"m","text":"test"}"#),
            &app,
        )
        .await
        .unwrap();
        expired.prepare_deadline = Instant::now() - Duration::from_millis(1);
        let invalid = InferenceEnvelope::parse(
            "/generate".parse().unwrap(),
            json_headers(),
            Bytes::from_static(br#"{"model":" ","text":"test"}"#),
            &app,
        )
        .await
        .err()
        .unwrap();
        assert_eq!(invalid.code, "invalid_request");

        // A closed pool rejects every submission, so reaching placement proves
        // routing did not acquire another CPU slot after the initial parse.
        pool.close();
        for request in requests {
            let unsupported =
                pd && matches!(request.metadata.route, "/v1/messages" | "/v1/responses");
            let response = router.route_inference(request, &app).await;
            assert_eq!(
                response.headers()["x-mesh-error-code"],
                if unsupported {
                    "unsupported_api_topology"
                } else {
                    "model_not_found"
                }
            );
        }
        // Preparation finished before the deadline passed, so the request is
        // still forwarded rather than discarded.
        let response = router.route_inference(expired, &app).await;
        assert_eq!(response.headers()["x-mesh-error-code"], "model_not_found");

        // Lightweight routing still keeps candidates within the model boundary.
        if !pd {
            for (port, model) in [(1, "m"), (2, "other")] {
                app.worker_registry.register(Arc::new(
                    BasicWorkerBuilder::new(format!("http://127.0.0.1:{port}"))
                        .model_id(model)
                        .build(),
                ));
            }
            let candidates = IngressRouting::new(&app)
                .candidates(&model_metadata, false)
                .unwrap();
            assert_eq!(candidates.len(), 1);
            assert_eq!(candidates[0].model_id(), "m");
        }
    }
}

/// The PD router's and ext-proc's planners select decode first under ATOM's idx2idx only.
#[tokio::test]
async fn idx2idx_planners_select_prefill_on_the_decode_rank() {
    use crate::config::{AtomPdRankMappingPolicy, BackendType};
    use crate::core::{
        placement::{test_support::make_descriptor, PdPlanner, PlacementPlan},
        DPAwareWorkerBuilder,
    };
    use crate::routers::http_pd_router::PDRouter;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let kv_transfer_info = Router::new().route(
        "/kv_transfer_info",
        get(|| async { axum::Json(json!({"tp_size": 1, "kv_role": "kv_producer"})) }),
    );
    let server = tokio::spawn(async move { axum::serve(listener, kv_transfer_info).await });
    let pool = PreparePoolRuntime::new(default_pool()).unwrap();
    let descriptor = make_descriptor(Some("m"), None, None, None);
    for (backend, decode_first) in [(BackendType::Atom, true), (BackendType::Sglang, false)] {
        let config = crate::config::RouterConfig {
            backend,
            atom_pd_rank_mapping_policy: AtomPdRankMappingPolicy::Idx2Idx,
            ..Default::default()
        };
        let app = Arc::new(
            AppContext::from_config(config, 5, pool.handle())
                .await
                .unwrap(),
        );
        let prefill = WorkerType::Prefill {
            bootstrap_port: None,
        };
        let workers: Vec<Arc<dyn Worker>> = [
            (base.as_str(), 0, prefill.clone()),
            (base.as_str(), 1, prefill),
            ("http://d", 1, WorkerType::Decode),
        ]
        .into_iter()
        .map(|(url, rank, kind)| {
            let builder = DPAwareWorkerBuilder::new_with_type(url, rank, 2, kind);
            Arc::new(builder.model_id("m").build()) as Arc<dyn Worker>
        })
        .collect();
        for worker in &workers {
            app.worker_registry.register(worker.clone());
        }
        app.policy_registry
            .set_prefill_policy(Arc::new(crate::policies::RoundRobinPolicy::new()));
        let policies = Arc::new(PolicyRegistryAdapter::new(app.policy_registry.clone()));
        let ingress = IngressRouting::new(&app).planner(workers, policies);
        let router = PDRouter::new(&app).await.unwrap();

        for planner in [&ingress as &dyn PdPlanner, router.planner.as_ref()] {
            let mut ranks = HashSet::new();
            for _ in 0..4 {
                match planner.plan(&descriptor).await.unwrap() {
                    PlacementPlan::Pair { prefill, .. } => ranks.insert(prefill.dp_rank()),
                    other => panic!("expected Pair, got {other:?}"),
                };
            }
            assert_eq!(
                ranks == HashSet::from([Some(1)]),
                decode_first,
                "{backend:?}"
            );
        }
    }
    server.abort();
}

#[tokio::test]
async fn pd_candidates_exclude_encode_workers() {
    let (_pool, app, _router) =
        preparation_test_router(true, crate::config::PolicyConfig::RoundRobin).await;
    for (port, worker_type) in [
        (
            1,
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        ),
        (2, WorkerType::Decode),
        (3, WorkerType::Encode),
    ] {
        app.worker_registry.register(Arc::new(
            BasicWorkerBuilder::new(format!("http://127.0.0.1:{port}"))
                .model_id("m")
                .worker_type(worker_type)
                .build(),
        ));
    }
    let body = json!({"model":"m","messages":[{"role":"user","content":"test"}]});
    let request = InferenceEnvelope::parse(
        "/v1/chat/completions".parse().unwrap(),
        json_headers(),
        Bytes::from(serde_json::to_vec(&body).unwrap()),
        &app,
    )
    .await
    .unwrap();
    let candidates = IngressRouting::new(&app)
        .candidates(&request.metadata, false)
        .unwrap();
    let mut types: Vec<_> = candidates
        .iter()
        .map(|w| w.worker_type().as_str())
        .collect();
    types.sort();
    assert_eq!(types, ["decode", "prefill"]);
}

#[tokio::test]
async fn pd_body_drops_a_client_ec_transfer_params() {
    let (_pool, app, _router) =
        preparation_test_router(true, crate::config::PolicyConfig::RoundRobin).await;
    let body = json!({
        "model": "m",
        "messages": [{"role": "user", "content": "test"}],
        "ec_transfer_params": {"remote_addr": "client-chosen"},
    });
    let request = InferenceEnvelope::parse(
        "/v1/chat/completions".parse().unwrap(),
        json_headers(),
        Bytes::from(serde_json::to_vec(&body).unwrap()),
        &app,
    )
    .await
    .unwrap();
    let (_, _, forwarding) = request.into_pd_parts().unwrap();
    assert!(
        forwarding.get("ec_transfer_params").is_none(),
        "{forwarding}"
    );
    assert_eq!(forwarding["messages"], body["messages"]);
}

#[tokio::test]
async fn regular_cached_tokens_are_reconciled_against_the_estimate() {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _recorder = metrics::set_default_local_recorder(&recorder);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let usage = r#"{"usage":{"prompt_tokens":100,"completion_tokens":1,"prompt_tokens_details":{"cached_tokens":40}}}"#;
    let engine = Router::new().fallback(move || async move {
        ([(http::header::CONTENT_TYPE, "application/json")], usage)
    });
    let server = tokio::spawn(async move { axum::serve(listener, engine).await.unwrap() });
    let policy = crate::config::PolicyConfig::CacheAware {
        cache_threshold: 0.5,
        balance_abs_threshold: 64,
        balance_rel_threshold: 1.5,
        eviction_interval_secs: 60,
        max_tree_size: 1 << 20,
    };
    let (_pool, app, router) = preparation_test_router(false, policy).await;
    let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new(&url).model_id("m").build());
    app.worker_registry.register(worker.clone());
    app.policy_registry.on_worker_added("m", None);
    app.policy_registry.init_cache_aware_policy("m", &[worker]);
    for _ in 0..2 {
        let request = InferenceEnvelope::parse(
            "/v1/completions".parse().unwrap(),
            json_headers(),
            Bytes::from_static(br#"{"model":"m","prompt":"test"}"#),
            &app,
        )
        .await
        .unwrap();
        let response = router.route_inference(request, &app).await;
        assert_eq!(response.status(), http::StatusCode::OK);
        axum::body::to_bytes(response.into_body(), 4096)
            .await
            .unwrap();
    }

    // The first request matches none of its text on the only worker; the second, all of it.
    let rendered = handle.render();
    for line in [
        r#"mesh_route_cache_tokens_total{pool="regular",kind="prompt"} 200"#,
        r#"mesh_route_cache_tokens_total{pool="regular",kind="cached"} 80"#,
        r#"mesh_route_cache_estimate_tokens_total{pool="regular",kind="estimated"} 100"#,
        r#"mesh_route_cache_estimate_tokens_total{pool="regular",kind="actual"} 80"#,
    ] {
        assert!(rendered.contains(line), "missing {line} in\n{rendered}");
    }
    server.abort();
}

/// Routes one request of `session-1` and returns its status.
async fn session_request(
    app: &Arc<AppContext>,
    router: &Arc<dyn crate::routers::RouterTrait>,
) -> http::StatusCode {
    let mut headers = json_headers();
    headers.insert("x-session-id", http::HeaderValue::from_static("session-1"));
    let request = InferenceEnvelope::parse(
        "/v1/completions".parse().unwrap(),
        headers,
        Bytes::from_static(br#"{"model":"m","prompt":"test"}"#),
        app,
    )
    .await
    .unwrap();
    router.route_inference(request, app).await.status()
}

#[tokio::test]
async fn a_regular_server_or_transport_error_releases_the_session_binding() {
    async fn engine(status: http::StatusCode) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let engine = Router::new().fallback(move || async move {
            (
                status,
                [(http::header::CONTENT_TYPE, "application/json")],
                "{}",
            )
        });
        tokio::spawn(async move { axum::serve(listener, engine).await.unwrap() });
        url
    }
    // Bound but never listening: connects are refused, and the port stays
    // taken for the whole test, so no engine below can be handed it.
    let closed_socket = tokio::net::TcpSocket::new_v4().unwrap();
    closed_socket.bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let closed = format!("http://{}", closed_socket.local_addr().unwrap());
    for (bound, next) in [
        (
            engine(http::StatusCode::BAD_REQUEST).await,
            http::StatusCode::BAD_REQUEST,
        ),
        (
            engine(http::StatusCode::SERVICE_UNAVAILABLE).await,
            http::StatusCode::OK,
        ),
        (closed, http::StatusCode::OK),
    ] {
        let (_pool, app, router) =
            preparation_test_router(false, crate::config::PolicyConfig::dp_sticky()).await;
        let register = |url: &str| {
            app.worker_registry
                .register(Arc::new(BasicWorkerBuilder::new(url).model_id("m").build()));
            app.policy_registry.on_worker_added("m", None);
        };
        register(&bound);
        let first = session_request(&app, &router).await;
        assert_ne!(first, http::StatusCode::OK);
        register(&engine(http::StatusCode::OK).await);
        // A 5xx or a lost connection placed the session again, on the new
        // worker; a 4xx kept it on the worker that answered.
        assert_eq!(
            session_request(&app, &router).await,
            next,
            "{bound}: {first}"
        );
    }
}

/// A non-streaming request's prefill stays charged until its rank stores the prompt's
/// last full block or, without that event, until the response's first byte. A text
/// prompt is watched on the ids ingress encodes it to, with the special tokens.
#[tokio::test]
async fn non_streaming_prefill_is_released_by_the_kv_event_or_the_first_byte() {
    use crate::{
        kv_events::monitor::tests::{followed, publish_stored},
        tokenizer::{traits::Encoder, MockTokenizer},
    };
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let (arrived, mut arrivals) = tokio::sync::mpsc::unbounded_channel();
    let replies = Arc::new(tokio::sync::Semaphore::new(0));
    let engine = Router::new().fallback({
        let replies = replies.clone();
        move || {
            let (arrived, replies) = (arrived.clone(), replies.clone());
            async move {
                arrived.send(()).unwrap();
                replies.acquire().await.unwrap().forget();
                ([(http::header::CONTENT_TYPE, "application/json")], "{}")
            }
        }
    });
    let server = tokio::spawn(async move { axum::serve(listener, engine).await.unwrap() });
    let pool = PreparePoolRuntime::new(default_pool()).unwrap();
    let config = crate::config::RouterConfig {
        policy: crate::config::PolicyConfig::Agentic {
            request_token_equivalent: 512,
            eviction_interval_secs: 120,
            max_tree_size: 1 << 20,
        },
        kv_events: true,
        backend: crate::config::BackendType::Atom,
        disable_retries: true,
        ..Default::default()
    };
    let app = Arc::new(
        AppContext::from_config(config, 5, pool.handle())
            .await
            .unwrap(),
    );
    let router: Arc<dyn crate::routers::RouterTrait> = Arc::new(
        crate::routers::http_router::Router::new(&app)
            .await
            .unwrap(),
    );
    let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new(&url).model_id("m").build());
    app.worker_registry.register(worker.clone());
    app.policy_registry.on_worker_added("m", None);
    let tokenizer: Arc<dyn crate::tokenizer::traits::Tokenizer> = Arc::new(MockTokenizer::new());
    app.tokenizer_registry
        .load("mock-id", "m", "mock", || async { Ok(tokenizer) })
        .await
        .unwrap();
    let mut publisher = followed(app.kv_event_monitor.as_ref().unwrap(), &url).await;
    let text = "Hello world test token system user assistant .";
    let encoded = MockTokenizer::new().encode(text, true).unwrap();
    let encoded = encoded.token_ids().to_vec();
    for (seq, (body, prompt, event)) in [
        (
            json!({"input_ids": (1..=8).collect::<Vec<u32>>()}),
            (1..=8).collect::<Vec<u32>>(),
            false,
        ),
        (
            json!({"input_ids": (11..=18).collect::<Vec<u32>>()}),
            (11..=18).collect(),
            true,
        ),
        (json!({"text": text}), encoded, true),
    ]
    .into_iter()
    .enumerate()
    {
        let mut body = body;
        body["model"] = json!("m");
        body["stream"] = json!(false);
        let request = InferenceEnvelope::parse(
            "/generate".parse().unwrap(),
            json_headers(),
            Bytes::from(body.to_string()),
            &app,
        )
        .await
        .unwrap();
        let (router, routed_app) = (router.clone(), app.clone());
        let response =
            tokio::spawn(async move { router.route_inference(request, &routed_app).await });
        let wait = Duration::from_secs(5);
        tokio::time::timeout(wait, arrivals.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(worker.prefill_tokens(), 8, "{body}");
        if event {
            publish_stored(&mut publisher, seq as u64, &prompt).await;
            for _ in 0..200 {
                if worker.prefill_tokens() == 0 {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        }
        // Released by the event while the engine still holds the response.
        assert_eq!(worker.prefill_tokens(), if event { 0 } else { 8 }, "{body}");
        replies.add_permits(1);
        let response = tokio::time::timeout(wait, response).await.unwrap().unwrap();
        assert_eq!(response.status(), http::StatusCode::OK);
        assert_eq!(worker.prefill_tokens(), if event { 0 } else { 8 });
        axum::body::to_bytes(response.into_body(), 4096)
            .await
            .unwrap();
        assert_eq!(worker.prefill_tokens(), 0);
    }
    server.abort();
}

/// Without a watch to release it at the KV event, a non-streaming request is not charged,
/// as its first byte comes only after the whole decode: with `--kv-events` off, on with
/// the worker's rank not followed, or followed with routing tokens other than the ones the
/// engine stores (`prefix_hash` encodes the prompt without the special tokens; the engine
/// marks a media prompt's blocks, which the index drops), on a backend other than ATOM, or
/// for a batch of prompts.
#[tokio::test]
async fn non_streaming_prefill_without_a_kv_event_watch_is_not_charged() {
    use crate::{config::BackendType, kv_events::monitor::tests::followed};
    let agentic = crate::config::PolicyConfig::Agentic {
        request_token_equivalent: 512,
        eviction_interval_secs: 120,
        max_tree_size: 1 << 20,
    };
    let prefix_hash = crate::config::PolicyConfig::PrefixHash {
        prefix_token_count: 4,
        load_factor: 1.25,
    };
    let input_ids =
        json!({"model": "m", "input_ids": (1..=8).collect::<Vec<u32>>(), "stream": false});
    let text = json!({"model": "m", "text": "Hello world test token Hello world test token", "stream": false});
    let media = json!({"model": "m", "input_ids": (1..=8).collect::<Vec<u32>>(),
        "image_data": "x.png", "stream": false});
    let prompts = json!({"model": "m", "stream": false,
        "prompt": ["Hello world test token", "Hello world test token"]});
    let (atom, vllm) = (BackendType::Atom, BackendType::Vllm);
    let generate = "/generate";
    for (policy, kv_events, follow, backend, path, body) in [
        (
            agentic.clone(),
            false,
            false,
            atom,
            generate,
            input_ids.clone(),
        ),
        (agentic.clone(), true, false, atom, generate, input_ids),
        (
            prefix_hash.clone(),
            true,
            true,
            atom,
            generate,
            text.clone(),
        ),
        (prefix_hash, true, true, atom, generate, media),
        // Only ATOM's encoding is verified; a batch's joined prompts are stored one by one.
        (agentic.clone(), true, true, vllm, generate, text),
        (agentic, true, true, atom, "/v1/completions", prompts),
    ] {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let (arrived, mut arrivals) = tokio::sync::mpsc::unbounded_channel();
        let replies = Arc::new(tokio::sync::Semaphore::new(0));
        let engine = Router::new().fallback({
            let replies = replies.clone();
            move || {
                let (arrived, replies) = (arrived.clone(), replies.clone());
                async move {
                    arrived.send(()).unwrap();
                    replies.acquire().await.unwrap().forget();
                    ([(http::header::CONTENT_TYPE, "application/json")], "{}")
                }
            }
        });
        let server = tokio::spawn(async move { axum::serve(listener, engine).await.unwrap() });
        let pool = PreparePoolRuntime::new(default_pool()).unwrap();
        let config = crate::config::RouterConfig {
            policy,
            kv_events,
            backend,
            disable_retries: true,
            ..Default::default()
        };
        let app = Arc::new(
            AppContext::from_config(config, 5, pool.handle())
                .await
                .unwrap(),
        );
        let router: Arc<dyn crate::routers::RouterTrait> = Arc::new(
            crate::routers::http_router::Router::new(&app)
                .await
                .unwrap(),
        );
        let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new(&url).model_id("m").build());
        app.worker_registry.register(worker.clone());
        app.policy_registry.on_worker_added("m", None);
        let tokenizer: Arc<dyn crate::tokenizer::traits::Tokenizer> =
            Arc::new(crate::tokenizer::MockTokenizer::new());
        app.tokenizer_registry
            .load("mock-id", "m", "mock", || async { Ok(tokenizer) })
            .await
            .unwrap();
        let _publisher = match follow {
            true => Some(followed(app.kv_event_monitor.as_ref().unwrap(), &url).await),
            false => None,
        };
        let request = InferenceEnvelope::parse(
            path.parse().unwrap(),
            json_headers(),
            Bytes::from(body.to_string()),
            &app,
        )
        .await
        .unwrap();
        let routed_app = app.clone();
        let response =
            tokio::spawn(async move { router.route_inference(request, &routed_app).await });
        let wait = Duration::from_secs(5);
        tokio::time::timeout(wait, arrivals.recv())
            .await
            .unwrap()
            .unwrap();
        let in_flight = (worker.prefill_tokens(), worker.load());
        assert_eq!(in_flight, (0, 1), "{kv_events} {backend:?} {body}");
        replies.add_permits(1);
        let response = tokio::time::timeout(wait, response).await.unwrap().unwrap();
        assert_eq!(response.status(), http::StatusCode::OK);
        server.abort();
    }
}

#[tokio::test]
async fn sequential_prepare_preserves_deadline_and_body() {
    let raw = Bytes::from_static(br#"{ "model": "m", "text": "test", "extension": [1, 2] }"#);
    let pool = PreparePoolRuntime::new(PoolConfig {
        workers: 1,
        ..default_pool()
    })
    .unwrap();
    let handle = pool.handle();
    let app = AppContext::from_config(crate::config::RouterConfig::default(), 5, handle.clone())
        .await
        .unwrap();
    let request = InferenceEnvelope::parse(
        "/generate?trace=1".parse().unwrap(),
        json_headers(),
        raw.clone(),
        &app,
    )
    .await
    .unwrap();
    assert_eq!(
        request.body.as_ptr(),
        raw.as_ptr(),
        "input must not be deep-cloned"
    );
    let deadline = request.prepare_deadline;
    let (request, observed_deadline) = request
        .prepare(&handle, |request, ctx| {
            ctx.check()?;
            assert!(std::thread::current()
                .name()
                .unwrap_or("")
                .starts_with("mesh-prepare-"));
            Ok(request.prepare_deadline)
        })
        .await
        .unwrap();
    assert_eq!(observed_deadline, deadline);
    assert_eq!(request.prepare_deadline, deadline);
    assert_eq!(request.uri.to_string(), "/generate?trace=1");
    assert_eq!(request.body, raw);
    let forwarding = request.into_http_request();
    assert_eq!(forwarding.body.as_ptr(), raw.as_ptr());
    drop(forwarding);

    let mut request =
        InferenceEnvelope::parse("/generate".parse().unwrap(), json_headers(), raw, &app)
            .await
            .unwrap();
    request.prepare_deadline = Instant::now() - Duration::from_millis(1);
    let ran = Arc::new(AtomicBool::new(false));
    let observed = ran.clone();
    let error = request
        .prepare(&handle, move |_, _| {
            observed.store(true, Ordering::Release);
            Ok(())
        })
        .await
        .err()
        .unwrap();
    assert_eq!(error.code, "prepare_timeout");
    assert!(!ran.load(Ordering::Acquire));
}

struct TrackedRawInput {
    bytes: Vec<u8>,
    dropped: Arc<AtomicBool>,
}

impl AsRef<[u8]> for TrackedRawInput {
    fn as_ref(&self) -> &[u8] {
        &self.bytes
    }
}

impl Drop for TrackedRawInput {
    fn drop(&mut self) {
        self.dropped.store(true, Ordering::Release);
    }
}

#[tokio::test]
async fn pd_handoff_releases_duplicate_raw_input() {
    let (_pool, app, _) =
        preparation_test_router(true, crate::config::PolicyConfig::RoundRobin).await;
    let body = json!({"model":"m","text":"test","vendor":{"keep":[1,2]}});
    let bytes = serde_json::to_vec(&body).unwrap();
    let dropped = Arc::new(AtomicBool::new(false));
    let raw = Bytes::from_owner(TrackedRawInput {
        bytes,
        dropped: dropped.clone(),
    });
    let request = InferenceEnvelope::parse(
        "/generate?trace=1".parse().unwrap(),
        json_headers(),
        raw,
        &app,
    )
    .await
    .unwrap();
    let (request, _) = request
        .prepare_routing(&app.prepare_pool, &IngressRouting::new(&app))
        .await
        .unwrap();
    assert!(!dropped.load(Ordering::Acquire));
    let (uri, _, forwarding) = request.into_pd_parts().unwrap();
    assert!(dropped.load(Ordering::Acquire));
    assert_eq!(uri.to_string(), "/generate?trace=1");
    assert_eq!(forwarding, body);
}

#[tokio::test]
async fn running_preparation_keeps_raw_input_after_cancel_or_timeout() {
    for cancel in [true, false] {
        let original = br#"{"model":"m","text":"test"}"#;
        let dropped = Arc::new(AtomicBool::new(false));
        let raw = Bytes::from_owner(TrackedRawInput {
            bytes: original.to_vec(),
            dropped: dropped.clone(),
        });
        let pool = PreparePoolRuntime::new(PoolConfig {
            workers: 1,
            ..default_pool()
        })
        .unwrap();
        let handle = pool.handle();
        let config = crate::config::RouterConfig {
            policy: crate::config::PolicyConfig::PrefixHash {
                prefix_token_count: 4,
                load_factor: 1.25,
            },
            ..Default::default()
        };
        let app = AppContext::from_config(config, 5, handle.clone())
            .await
            .unwrap();
        let (started, running) = tokio::sync::oneshot::channel();
        let gate = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        let release = ReleaseTokenizer(gate.clone());
        let tokenizer: Arc<dyn crate::tokenizer::traits::Tokenizer> = Arc::new(GatedTokenizer {
            inner: crate::tokenizer::MockTokenizer::new(),
            started: std::sync::Mutex::new(Some(started)),
            gate,
        });
        app.tokenizer_registry
            .load("gated-cancel", "m", "gated", || async { Ok(tokenizer) })
            .await
            .unwrap();
        let mut request =
            InferenceEnvelope::parse("/generate".parse().unwrap(), json_headers(), raw, &app)
                .await
                .unwrap();
        if !cancel {
            request.prepare_deadline = Instant::now() + Duration::from_millis(200);
        }
        let routing = IngressRouting::new(&app);
        let worker_handle = handle.clone();
        let task =
            tokio::spawn(async move { request.prepare_routing(&worker_handle, &routing).await });
        tokio::time::timeout(Duration::from_secs(2), running)
            .await
            .unwrap()
            .unwrap();
        if cancel {
            task.abort();
            assert!(matches!(task.await, Err(error) if error.is_cancelled()));
        } else {
            let result = task.await.unwrap();
            assert_eq!(result.err().unwrap().code, "prepare_timeout");
        }
        assert_eq!(handle.stats().busy_workers, 1);
        assert!(!dropped.load(Ordering::Acquire));
        drop(release);
        tokio::time::timeout(Duration::from_secs(2), async {
            while !dropped.load(Ordering::Acquire) {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
    }
}

#[derive(Debug)]
struct NativeIngressRouter {
    raw_dropped: Option<Arc<AtomicBool>>,
}

#[async_trait::async_trait]
impl crate::routers::RouterTrait for NativeIngressRouter {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn router_type(&self) -> &'static str {
        "native-test"
    }
    async fn route_chat(
        &self,
        _: Option<&HeaderMap>,
        _: &ChatCompletionRequest,
        _: Option<&str>,
    ) -> Response {
        Response::new(axum::body::Body::empty())
    }
    async fn route_generate(
        &self,
        headers: Option<&HeaderMap>,
        body: &crate::protocols::generate::GenerateRequest,
        model: Option<&str>,
    ) -> Response {
        assert_eq!(model, Some("m"));
        assert_eq!(body.metadata().text, "test");
        assert_eq!(headers.unwrap().get("x-native").unwrap(), "yes");
        if let Some(dropped) = &self.raw_dropped {
            assert!(dropped.load(Ordering::Acquire));
        }
        tokio::task::yield_now().await;
        Response::new(axum::body::Body::from("native"))
    }
}

#[tokio::test]
async fn native_handoff_keeps_router_contract_and_releases_raw_input() {
    use crate::routers::RouterTrait;
    use http_body_util::BodyExt;

    let pool = PreparePoolRuntime::new(default_pool()).unwrap();
    let config = crate::config::RouterConfig {
        policy: crate::config::PolicyConfig::PrefixHash {
            prefix_token_count: 4,
            load_factor: 1.25,
        },
        connection_mode: ConnectionMode::Grpc { port: None },
        ..Default::default()
    };
    // HTTP preparation would fail without a tokenizer. The trait default must
    // preserve the native router's handling after the universal JSON parse.
    let context = Arc::new(
        AppContext::from_config(config, 5, pool.handle())
            .await
            .unwrap(),
    );
    let state = Arc::new(AppState {
        router: Arc::new(NativeIngressRouter { raw_dropped: None }),
        context,
        router_manager: None,
    });
    let request = Request::builder()
        .uri("/generate")
        .method("POST")
        .header("content-type", "application/json")
        .header("x-native", "yes")
        .body(axum::body::Body::from(r#"{"model":"m","text":"test"}"#))
        .unwrap();
    let response = EndpointSpec::inference(State(state), request).await;
    assert_eq!(response.status(), http::StatusCode::OK);
    assert_eq!(
        response.into_body().collect().await.unwrap().to_bytes(),
        "native"
    );

    // The raw input is released before the native router runs, even when the
    // preparation deadline has passed after parsing.
    for expired in [false, true] {
        let pool = PreparePoolRuntime::new(default_pool()).unwrap();
        let app = Arc::new(
            AppContext::from_config(crate::config::RouterConfig::default(), 5, pool.handle())
                .await
                .unwrap(),
        );
        let dropped = Arc::new(AtomicBool::new(false));
        let raw = Bytes::from_owner(TrackedRawInput {
            bytes: br#"{"model":"m","text":"test"}"#.to_vec(),
            dropped: dropped.clone(),
        });
        let mut headers = json_headers();
        headers.insert("x-native", http::HeaderValue::from_static("yes"));
        let mut request =
            InferenceEnvelope::parse("/generate".parse().unwrap(), headers, raw, &app)
                .await
                .unwrap();
        assert!(!dropped.load(Ordering::Acquire));
        if expired {
            request.prepare_deadline = Instant::now() - Duration::from_millis(1);
        }
        let router = NativeIngressRouter {
            raw_dropped: Some(dropped.clone()),
        };
        // A deadline passing after preparation must not discard the request.
        let response = router.route_inference(request, &app).await;
        assert_eq!(response.status(), http::StatusCode::OK);
        assert!(dropped.load(Ordering::Acquire));
    }
}

struct ReleaseTokenizer(Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>);

impl Drop for ReleaseTokenizer {
    fn drop(&mut self) {
        let (lock, wake) = &*self.0;
        *lock.lock().unwrap() = true;
        wake.notify_all();
    }
}

struct GatedTokenizer {
    inner: crate::tokenizer::MockTokenizer,
    started: std::sync::Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
    gate: Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>,
}

impl crate::tokenizer::traits::Encoder for GatedTokenizer {
    fn encode(
        &self,
        input: &str,
        special: bool,
    ) -> anyhow::Result<crate::tokenizer::traits::Encoding> {
        if let Some(started) = self.started.lock().unwrap().take() {
            let _ = started.send(());
        }
        let (lock, wake) = &*self.gate;
        let mut released = lock.lock().unwrap();
        while !*released {
            released = wake.wait(released).unwrap();
        }
        self.inner.encode(input, special)
    }
    fn encode_batch(
        &self,
        _: &[&str],
        _: bool,
    ) -> anyhow::Result<Vec<crate::tokenizer::traits::Encoding>> {
        panic!("HTTP preparation must preserve sequential encode")
    }
}

impl crate::tokenizer::traits::Decoder for GatedTokenizer {
    fn decode(&self, ids: &[u32], special: bool) -> anyhow::Result<String> {
        self.inner.decode(ids, special)
    }
}

impl crate::tokenizer::traits::Tokenizer for GatedTokenizer {
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }
    fn get_special_tokens(&self) -> &crate::tokenizer::traits::SpecialTokens {
        self.inner.get_special_tokens()
    }
    fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }
    fn id_to_token(&self, id: u32) -> Option<String> {
        self.inner.id_to_token(id)
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

async fn blocked_encode_keeps_tokio_responsive(pd: bool) {
    use crate::{
        config::{BackendType, PolicyConfig, RouterConfig, RoutingMode},
        routers::RouterTrait,
    };
    let pool = PreparePoolRuntime::new(PoolConfig {
        workers: 1,
        prepare_timeout: Duration::from_secs(20),
        ..default_pool()
    })
    .unwrap();
    let mut config = RouterConfig {
        policy: PolicyConfig::PrefixHash {
            prefix_token_count: 4,
            load_factor: 1.25,
        },
        backend: BackendType::Sglang,
        ..Default::default()
    };
    // Only the OS watchdog can release encode if Tokio itself is blocked.
    if pd {
        config.mode = RoutingMode::PrefillDecode {
            prefill_urls: vec![],
            decode_urls: vec![],
            prefill_policy: None,
            decode_policy: None,
            encode: Default::default(),
        };
    }
    let context = Arc::new(
        AppContext::from_config(config, 5, pool.handle())
            .await
            .unwrap(),
    );
    let (started_tx, started_rx) = tokio::sync::oneshot::channel();
    let gate = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
    let tokenizer: Arc<dyn crate::tokenizer::traits::Tokenizer> = Arc::new(GatedTokenizer {
        inner: crate::tokenizer::MockTokenizer::new(),
        started: std::sync::Mutex::new(Some(started_tx)),
        gate: gate.clone(),
    });
    context
        .tokenizer_registry
        .load("gated-id", "m", "gated", || async { Ok(tokenizer) })
        .await
        .unwrap();
    let router: Arc<dyn RouterTrait> = if pd {
        Arc::new(
            crate::routers::http_pd_router::PDRouter::new(&context)
                .await
                .unwrap(),
        )
    } else {
        Arc::new(
            crate::routers::http_router::Router::new(&context)
                .await
                .unwrap(),
        )
    };
    let state = Arc::new(AppState {
        router,
        context,
        router_manager: None,
    });
    let (progress_tx, progress_rx) = std::sync::mpsc::channel();
    let watchdog = std::thread::spawn(move || {
        let advanced = progress_rx.recv_timeout(Duration::from_secs(5)).is_ok();
        let (lock, wake) = &*gate;
        *lock.lock().unwrap() = true;
        wake.notify_all();
        advanced
    });
    let request = Request::builder()
        .uri("/generate")
        .method("POST")
        .header("content-type", "application/json")
        .body(axum::body::Body::from(r#"{"model":"m","text":"test"}"#))
        .unwrap();
    let heavy = tokio::spawn(EndpointSpec::inference(State(state), request));
    tokio::time::timeout(Duration::from_secs(10), started_rx)
        .await
        .unwrap()
        .unwrap();
    // This heartbeat has to run while synchronous encode is still gated.
    tokio::task::yield_now().await;
    let _ = progress_tx.send(());
    let response = heavy.await.unwrap();
    assert!(
        watchdog.join().unwrap(),
        "Tokio heartbeat stalled until the OS watchdog released encode"
    );
    // No workers were registered: preparation succeeds, then placement fails.
    assert_eq!(response.status(), http::StatusCode::SERVICE_UNAVAILABLE);
}

#[tokio::test(flavor = "current_thread")]
async fn regular_http_encode_does_not_block_the_tokio_worker() {
    blocked_encode_keeps_tokio_responsive(false).await;
}

#[tokio::test(flavor = "current_thread")]
async fn pd_http_encode_does_not_block_the_tokio_worker() {
    blocked_encode_keeps_tokio_responsive(true).await;
}

#[tokio::test(flavor = "current_thread")]
async fn tokenize_endpoint_encodes_on_the_prepare_pool() {
    let pool = PreparePoolRuntime::new(PoolConfig {
        workers: 1,
        ..default_pool()
    })
    .unwrap();
    let context = Arc::new(
        AppContext::from_config(Default::default(), 5, pool.handle())
            .await
            .unwrap(),
    );
    let (started_tx, started_rx) = tokio::sync::oneshot::channel();
    let gate = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
    let tokenizer: Arc<dyn crate::tokenizer::traits::Tokenizer> = Arc::new(GatedTokenizer {
        inner: crate::tokenizer::MockTokenizer::new(),
        started: std::sync::Mutex::new(Some(started_tx)),
        gate: gate.clone(),
    });
    context
        .tokenizer_registry
        .load("gated-tokenize", "m", "gated", || async { Ok(tokenizer) })
        .await
        .unwrap();
    // On a single-threaded runtime, inline encode would stall Tokio until the
    // watchdog releases the gate.
    let (progress_tx, progress_rx) = std::sync::mpsc::channel();
    let watchdog = std::thread::spawn(move || {
        let advanced = progress_rx.recv_timeout(Duration::from_secs(5)).is_ok();
        let (lock, wake) = &*gate;
        *lock.lock().unwrap() = true;
        wake.notify_all();
        advanced
    });
    let request = json_request(
        "/v1/tokenize",
        json!({"model": "m", "prompt": "hello world"}),
    );
    let task_context = context.clone();
    let task = tokio::spawn(async move {
        crate::routers::comm::tokenize::tokenize(&task_context, request).await
    });
    started_rx.await.unwrap();
    tokio::task::yield_now().await;
    let _ = progress_tx.send(());
    assert!(watchdog.join().unwrap(), "tokenize encode blocked Tokio");
    let response = task.await.unwrap();
    assert_eq!(response.status(), http::StatusCode::OK);
}

#[tokio::test]
async fn tokenize_endpoint_limits_the_total_prompt_bytes() {
    let pool = PreparePoolRuntime::new(default_pool()).unwrap();
    let mut config = crate::config::RouterConfig::default();
    config.prepare_pool.max_tokenize_bytes = Some(11);
    config.fastokens.max_tokenize_bytes = Some(20);
    let context = Arc::new(
        AppContext::from_config(config, 5, pool.handle())
            .await
            .unwrap(),
    );
    let tokenizer: Arc<dyn crate::tokenizer::traits::Tokenizer> =
        Arc::new(crate::tokenizer::MockTokenizer::new());
    context
        .tokenizer_registry
        .load("limited", "m", "mock", || async { Ok(tokenizer) })
        .await
        .unwrap();
    let (_dir, _, fast) = huggingface_and_fastokens("");
    context
        .tokenizer_registry
        .load("fast", "fast", "fast", || async { Ok(fast) })
        .await
        .unwrap();
    for (model, prompt, status) in [
        ("m", json!("hello world"), http::StatusCode::OK),
        ("m", json!(["hello", "world!"]), http::StatusCode::OK),
        (
            "m",
            json!("hello world!"),
            http::StatusCode::PAYLOAD_TOO_LARGE,
        ),
        (
            "m",
            json!(["hello", "world!!"]),
            http::StatusCode::PAYLOAD_TOO_LARGE,
        ),
        // Models fastokens encodes have a limit of their own.
        (
            "fast",
            json!(["hello world", "again!!!!"]),
            http::StatusCode::OK,
        ),
        (
            "fast",
            json!("hello world, again!!!"),
            http::StatusCode::PAYLOAD_TOO_LARGE,
        ),
    ] {
        let request = json_request("/v1/tokenize", json!({"model": model, "prompt": prompt}));
        let response = crate::routers::comm::tokenize::tokenize(&context, request).await;
        assert_eq!(response.status(), status, "{prompt}");
        if status == http::StatusCode::PAYLOAD_TOO_LARGE {
            assert_eq!(error_type(response).await, "tokenizer_input_too_large");
        }
    }
}

fn json_request(path: &str, body: serde_json::Value) -> Request {
    Request::builder()
        .uri(path)
        .method("POST")
        .header("content-type", "application/json")
        .body(axum::body::Body::from(body.to_string()))
        .unwrap()
}

async fn body_json(response: Response) -> serde_json::Value {
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    serde_json::from_slice(&body).unwrap()
}

async fn error_type(response: Response) -> serde_json::Value {
    body_json(response).await["error"]["type"].clone()
}

#[tokio::test]
async fn token_endpoints_parse_their_bodies_on_the_prepare_pool() {
    let mut pool = PreparePoolRuntime::new(default_pool()).unwrap();
    let context = Arc::new(
        AppContext::from_config(Default::default(), 5, pool.handle())
            .await
            .unwrap(),
    );
    let raw = |content_type: &str, body: &'static str| {
        Request::builder()
            .method("POST")
            .header("content-type", content_type)
            .body(axum::body::Body::from(body))
            .unwrap()
    };
    let tokenize = crate::routers::comm::tokenize::tokenize;
    let detokenize = crate::routers::comm::tokenize::detokenize;

    // Malformed and mistyped bodies are 400s in the API's error format.
    for body in ["{", r#"{"model":"m","prompt":7}"#] {
        let response = tokenize(&context, raw("application/json", body)).await;
        assert_eq!(response.status(), http::StatusCode::BAD_REQUEST, "{body}");
        assert_eq!(error_type(response).await, "invalid_request");
    }
    let response = detokenize(&context, raw("application/json", r#"{"tokens":"x"}"#)).await;
    assert_eq!(response.status(), http::StatusCode::BAD_REQUEST);
    assert_eq!(error_type(response).await, "invalid_request");
    // Header checks match the inference routes.
    let response = tokenize(&context, raw("text/plain", "{}")).await;
    assert_eq!(response.status(), http::StatusCode::UNSUPPORTED_MEDIA_TYPE);
    assert_eq!(error_type(response).await, "unsupported_content_type");

    // Without the pool, a body is rejected before it is parsed.
    pool.shutdown().await;
    for response in [
        tokenize(&context, raw("application/json", "{")).await,
        detokenize(&context, raw("application/json", "{")).await,
    ] {
        assert_eq!(response.status(), http::StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(error_type(response).await, "prepare_pool_closed");
    }
}

#[test]
fn dp_rank_is_forwarded_to_messages_and_responses_only_when_listed() {
    let unlabeled = crate::core::DPAwareWorkerBuilder::new("http://127.0.0.1:1", 0, 2).build();
    let labeled = crate::core::DPAwareWorkerBuilder::new("http://127.0.0.1:1", 1, 2)
        .label("mesh.apis", "/v1/chat/completions, /v1/messages")
        .build();
    let endpoint = |path| EndpointSpec::find(path).unwrap();
    for path in ["/v1/chat/completions", "/v1/completions", "/generate"] {
        assert!(endpoint(path).forwards_dp_rank(&unlabeled), "{path}");
    }
    for path in ["/v1/messages", "/v1/responses"] {
        assert!(endpoint(path).supports(&unlabeled), "{path}");
        assert!(!endpoint(path).forwards_dp_rank(&unlabeled), "{path}");
    }
    assert!(endpoint("/v1/messages").forwards_dp_rank(&labeled));
    assert!(!endpoint("/v1/responses").supports(&labeled));
}

fn single_rank(body: &[u8]) -> serde_json::Value {
    let value: serde_json::Value = serde_json::from_slice(body).unwrap();
    let text = std::str::from_utf8(body).unwrap();
    assert_eq!(text.matches("data_parallel_rank").count(), 1, "{text}");
    value
}

#[test]
fn dp_rank_body_replaces_the_client_rank_and_keeps_other_fields() {
    let empty = DpRankBody::prepare(br#"{"data_parallel_rank":9}"#).unwrap();
    assert_eq!(&empty.with_rank(3)[..], br#"{"data_parallel_rank":3}"#);
    assert_eq!(
        &DpRankBody::prepare(b"{}").unwrap().with_rank(0)[..],
        br#"{"data_parallel_rank":0}"#
    );
    let body = DpRankBody::prepare(
        br#"{"model":"m","data_parallel_rank":7,"vendor":{"keep":[1,{"x":null}]},"text":"t"}"#,
    )
    .unwrap();
    for rank in [0, 12] {
        let value = single_rank(&body.with_rank(rank));
        assert_eq!(
            value,
            json!({"model":"m","vendor":{"keep":[1,{"x":null}]},"text":"t","data_parallel_rank":rank})
        );
    }
    let error = DpRankBody::prepare(b"[1]").err().unwrap();
    assert_eq!(error.status, http::StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(error.code, "worker_request_preparation_failed");
}

#[tokio::test]
async fn dp_rank_body_is_prepared_in_the_pool_and_reused_for_each_rank() {
    let (_pool, app, _router) =
        preparation_test_router(false, crate::config::PolicyConfig::RoundRobin).await;
    let raw = Bytes::from_static(br#"{"model":"m","text":"t","data_parallel_rank":7}"#);
    let parse = || {
        InferenceEnvelope::parse_for_routing(
            "/generate".parse().unwrap(),
            json_headers(),
            raw.clone(),
            &app,
            Some(IngressRouting::new(&app)),
        )
    };
    let regular = parse().await.unwrap().into_http_request();
    assert!(regular.dp_rank_body.is_none());

    let workers: Vec<Arc<dyn Worker>> = (0..2)
        .map(|rank| {
            Arc::new(
                crate::core::DPAwareWorkerBuilder::new("http://127.0.0.1:1", rank, 2)
                    .model_id("m")
                    .build(),
            ) as Arc<dyn Worker>
        })
        .collect();
    for worker in &workers {
        app.worker_registry.register(worker.clone());
    }
    let request = parse().await.unwrap().into_http_request();
    let prepared = request.dp_rank_body.as_ref();
    assert!(prepared.is_some());
    for (rank, worker) in workers.iter().enumerate() {
        // Every attempt uses the prepared bytes, never the raw body.
        let body = dp_ranked_body(worker.as_ref(), "/generate", prepared, b"not json")
            .unwrap()
            .unwrap();
        assert_eq!(single_rank(&body)["data_parallel_rank"], rank);
        // A worker registered after preparation builds the body on forwarding.
        let late = dp_ranked_body(worker.as_ref(), "/generate", None, &raw)
            .unwrap()
            .unwrap();
        assert_eq!(late, body);
    }
    let basic = BasicWorkerBuilder::new("http://127.0.0.1:2").build();
    assert!(dp_ranked_body(&basic, "/generate", prepared, &raw)
        .unwrap()
        .is_none());
    assert!(
        dp_ranked_body(workers[0].as_ref(), "/v1/messages", prepared, &raw)
            .unwrap()
            .is_none()
    );
}

#[tokio::test]
async fn token_routing_is_prepared_in_the_parse_job_or_needs_the_pool_again() {
    // Without parse-job preparation, token routing needs another pool job.
    for pd in [false, true] {
        let (pool, app, router) = preparation_test_router(
            pd,
            crate::config::PolicyConfig::PrefixHash {
                prefix_token_count: 4,
                load_factor: 1.25,
            },
        )
        .await;
        let request = InferenceEnvelope::parse(
            "/generate".parse().unwrap(),
            json_headers(),
            Bytes::from_static(br#"{"model":"m","text":"test"}"#),
            &app,
        )
        .await
        .unwrap();
        pool.close();
        let response = router.route_inference(request, &app).await;
        assert_eq!(
            response.headers()["x-mesh-error-code"],
            "prepare_pool_closed"
        );
    }

    let pool = PreparePoolRuntime::new(PoolConfig {
        workers: 1,
        ..default_pool()
    })
    .unwrap();
    let config = crate::config::RouterConfig {
        policy: crate::config::PolicyConfig::PrefixHash {
            prefix_token_count: 4,
            load_factor: 1.25,
        },
        ..Default::default()
    };
    let app = AppContext::from_config(config, 5, pool.handle())
        .await
        .unwrap();
    let tokenizer: Arc<dyn crate::tokenizer::traits::Tokenizer> =
        Arc::new(crate::tokenizer::MockTokenizer::new());
    app.tokenizer_registry
        .load("mock-id", "m", "mock", || async { Ok(tokenizer) })
        .await
        .unwrap();
    let routing = IngressRouting::for_app(&app).unwrap();
    let request = InferenceEnvelope::parse_for_routing(
        "/generate".parse().unwrap(),
        json_headers(),
        Bytes::from_static(br#"{"model":"m","text":"hello world"}"#),
        &app,
        Some(routing.clone()),
    )
    .await
    .unwrap();
    assert!(request.routed.is_some());
    // A closed pool proves routing needs no second preparation job.
    let closed = PrepareHandle::closed();
    let (_, (metadata, tokens)) = request.prepare_routing(&closed, &routing).await.unwrap();
    assert_eq!(metadata.text, "hello world");
    assert!(tokens.is_some_and(|tokens| !tokens.is_empty()));
}

/// With `--kv-events`, `cache_aware` wants tokens, and a request whose model the router
/// cannot tokenize is still prepared, by its text, its model warned about once. Messages,
/// which have no token-routing template, are not tokenized or warned about.
#[tokio::test]
async fn wanted_tokens_fall_back_to_the_text() {
    let pool = PreparePoolRuntime::new(default_pool()).unwrap();
    let config = crate::config::RouterConfig {
        policy: crate::config::PolicyConfig::CacheAware {
            cache_threshold: 0.5,
            balance_abs_threshold: 32,
            balance_rel_threshold: 1.5,
            eviction_interval_secs: 60,
            max_tree_size: 1000,
        },
        kv_events: true,
        ..Default::default()
    };
    let app = AppContext::from_config(config, 5, pool.handle())
        .await
        .unwrap();
    let tokenizer: Arc<dyn crate::tokenizer::traits::Tokenizer> =
        Arc::new(crate::tokenizer::MockTokenizer::new());
    app.tokenizer_registry
        .load("mock-id", "m", "mock", || async { Ok(tokenizer) })
        .await
        .unwrap();
    let chat = json!({"model": "untokenized", "messages": [{"role": "user", "content": "hi"}]});
    let messages = json!({"model": "messages", "messages": [{"role": "user", "content": "hi"}]});
    for (path, body, model, tokenized, warned) in [
        (
            "/generate",
            json!({"model": "m", "text": "hello world"}),
            "m",
            true,
            false,
        ),
        ("/v1/chat/completions", chat, "untokenized", false, true),
        ("/v1/messages", messages, "messages", false, false),
    ] {
        let parsed = ParsedInference::parse(path, &serde_json::to_vec(&body).unwrap()).unwrap();
        let text = parsed.metadata_with_text(true).text;
        let sent = serde_json::to_vec(&body).unwrap();
        let routing = IngressRouting::new(&app);
        let (metadata, tokens) = app
            .prepare_pool
            .submit(app.prepare_pool.prepare_deadline(), move |ctx| {
                routing.prepare(&parsed, &sent, ctx)
            })
            .await
            .unwrap()
            .wait()
            .await
            .unwrap()
            .unwrap();
        assert_eq!(metadata.text, text);
        assert_eq!(tokens.is_some(), tokenized, "{model}");
        assert_eq!(UNTOKENIZED_MODELS.contains(model), warned, "{model}");
    }
}

/// A P/D pair's policies share the request's tokens. With `--kv-events`, they carry the
/// special tokens, as ATOM stores the blocks `cache_aware` matches, even with `prefix_hash`
/// the other, which needs them.
#[tokio::test]
async fn tokens_cache_aware_wants_carry_the_special_tokens_in_any_pair() {
    use crate::policies::{CacheAwarePolicy, LoadBalancingPolicy, PrefixHashPolicy};
    let prefix_hash =
        || -> Arc<dyn LoadBalancingPolicy> { Arc::new(PrefixHashPolicy::new(Default::default())) };
    let cache_aware = || -> Arc<dyn LoadBalancingPolicy> { Arc::new(CacheAwarePolicy::new()) };
    // A tokenizer that, as Llama's, puts `<s>`, id 0, before the words.
    let dir = tempfile::tempdir().unwrap();
    let special = |id: u32, content: &str| {
        json!({"id": id, "content": content, "single_word": false, "lstrip": false,
            "rstrip": false, "normalized": false, "special": true})
    };
    let tokenizer = json!({"version": "1.0", "truncation": null, "padding": null,
        "added_tokens": [special(0, "<s>"), special(1, "<unk>")], "normalizer": null,
        "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null, "decoder": null,
        "model": {"type": "WordLevel", "unk_token": "<unk>",
            "vocab": {"<s>": 0, "<unk>": 1, "a": 2, "b": 3}}});
    let path = dir.path().join("tokenizer.json");
    std::fs::write(&path, tokenizer.to_string()).unwrap();
    let config = json!({"add_bos_token": true, "bos_token": "<s>"});
    std::fs::write(dir.path().join("tokenizer_config.json"), config.to_string()).unwrap();
    for (kv_events, prefill, decode, want) in [
        (true, prefix_hash(), cache_aware(), &[0, 2, 3][..]),
        (true, cache_aware(), prefix_hash(), &[0, 2, 3]),
        (false, prefix_hash(), cache_aware(), &[2, 3]),
    ] {
        let pool = PreparePoolRuntime::new(default_pool()).unwrap();
        let config = crate::config::RouterConfig {
            mode: crate::config::RoutingMode::PrefillDecode {
                prefill_urls: vec![],
                decode_urls: vec![],
                prefill_policy: None,
                decode_policy: None,
                encode: Default::default(),
            },
            kv_events,
            ..Default::default()
        };
        let app = AppContext::from_config(config, 5, pool.handle())
            .await
            .unwrap();
        app.policy_registry.set_prefill_policy(prefill);
        app.policy_registry.set_decode_policy(decode);
        let tokenizer: Arc<dyn crate::tokenizer::traits::Tokenizer> = Arc::new(
            crate::tokenizer::HuggingFaceTokenizer::from_file(path.to_str().unwrap()).unwrap(),
        );
        // Preparation workers encode with copies they load from the source.
        app.tokenizer_registry
            .load("bos-id", "m", path.to_str().unwrap(), || async {
                Ok(tokenizer)
            })
            .await
            .unwrap();
        // With media, `prefix_hash` keeps the tokens, and `cache_aware` leaves it to the tree.
        for (body, media) in [
            (json!({"model": "m", "text": "a b"}), false),
            (
                json!({"model": "m", "text": "a b", "image_data": "x.png"}),
                true,
            ),
        ] {
            let parsed = ParsedInference::parse("/generate", body.to_string().as_bytes()).unwrap();
            let sent = body.to_string().into_bytes();
            let routing = IngressRouting::new(&app);
            let (metadata, tokens) = app
                .prepare_pool
                .submit(app.prepare_pool.prepare_deadline(), move |ctx| {
                    routing.prepare(&parsed, &sent, ctx)
                })
                .await
                .unwrap()
                .wait()
                .await
                .unwrap()
                .unwrap();
            assert_eq!(tokens.as_deref(), Some(want), "kv_events: {kv_events}");
            assert_eq!(metadata.carries_media(), media);
        }
    }
}

/// A tokenizer.json in `dir` with Qwen2-VL's chat template, which renders every image as
/// the same `<|image_pad|>`: its path, the source preparation workers load copies from.
fn qwen2_vl_tokenizer(dir: &std::path::Path) -> String {
    let template = "{% set image_count = namespace(value=0) %}{% set video_count = namespace(value=0) %}{% for message in messages %}{% if loop.first and message['role'] != 'system' %}<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n{% endif %}<|im_start|>{{ message['role'] }}\n{% if message['content'] is string %}{{ message['content'] }}<|im_end|>\n{% else %}{% for content in message['content'] %}{% if content['type'] == 'image' or 'image' in content or 'image_url' in content %}{% set image_count.value = image_count.value + 1 %}{% if add_vision_id %}Picture {{ image_count.value }}: {% endif %}<|vision_start|><|image_pad|><|vision_end|>{% elif content['type'] == 'video' or 'video' in content %}{% set video_count.value = video_count.value + 1 %}{% if add_vision_id %}Video {{ video_count.value }}: {% endif %}<|vision_start|><|video_pad|><|vision_end|>{% elif 'text' in content %}{{ content['text'] }}{% endif %}{% endfor %}<|im_end|>\n{% endif %}{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
    // One token a character, the hex digits each their own, so texts that differ in a
    // hex digit get different tokens.
    let vocab: serde_json::Map<String, serde_json::Value> = std::iter::once("<unk>".to_string())
        .chain("0123456789abcdef".chars().map(String::from))
        .enumerate()
        .map(|(id, word)| (word, json!(id)))
        .collect();
    let tokenizer = json!({"version": "1.0", "truncation": null, "padding": null,
        "added_tokens": [], "normalizer": null,
        "pre_tokenizer": {"type": "Split", "pattern": {"Regex": "[\\s\\S]"},
            "behavior": "Isolated", "invert": false},
        "post_processor": null, "decoder": null,
        "model": {"type": "WordLevel", "unk_token": "<unk>", "vocab": vocab}});
    let path = dir.join("tokenizer.json");
    std::fs::write(&path, tokenizer.to_string()).unwrap();
    let config = json!({"chat_template": template});
    std::fs::write(dir.join("tokenizer_config.json"), config.to_string()).unwrap();
    path.to_str().unwrap().to_owned()
}

/// `prefix_hash` keys a chat by its templated tokens. Under Qwen2-VL's template, which
/// renders every image as the same `<|image_pad|>`, two chats that differ only in an image
/// URL still get different tokens, and the same chat gets the same tokens.
#[tokio::test]
async fn chat_tokens_differ_by_image_url_under_a_real_template() {
    let dir = tempfile::tempdir().unwrap();
    let source = qwen2_vl_tokenizer(dir.path());
    let pool = PreparePoolRuntime::new(default_pool()).unwrap();
    let config = crate::config::RouterConfig {
        policy: crate::config::PolicyConfig::PrefixHash {
            prefix_token_count: 4,
            load_factor: 1.25,
        },
        ..Default::default()
    };
    let app = AppContext::from_config(config, 5, pool.handle())
        .await
        .unwrap();
    let source = source.as_str();
    let tokenizer: Arc<dyn crate::tokenizer::traits::Tokenizer> =
        Arc::new(crate::tokenizer::HuggingFaceTokenizer::from_file(source).unwrap());
    // Preparation workers encode with copies they load from the source.
    app.tokenizer_registry
        .load("qwen2-vl-id", "m", source, || async { Ok(tokenizer) })
        .await
        .unwrap();
    let mut tokens = Vec::new();
    for url in ["https://x/a.png", "https://x/b.png", "https://x/a.png"] {
        let body = json!({"model": "m", "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": url}},
            {"type": "text", "text": "describe"}]}]});
        let sent = serde_json::to_vec(&body).unwrap();
        let parsed = ParsedInference::parse("/v1/chat/completions", &sent).unwrap();
        let routing = IngressRouting::new(&app);
        let (_, prepared) = app
            .prepare_pool
            .submit(app.prepare_pool.prepare_deadline(), move |ctx| {
                routing.prepare(&parsed, &sent, ctx)
            })
            .await
            .unwrap()
            .wait()
            .await
            .unwrap()
            .unwrap();
        tokens.push(prepared.unwrap());
    }
    assert_ne!(tokens[0], tokens[1]);
    assert_eq!(tokens[0], tokens[2]);
}

/// On ATOM, a chat's `n` asks for samples of one prompt, so its encoded tokens stay the
/// engine's; a `/v1/completions` prompt array's tokens encode its joined prompts, never
/// stored as one.
#[tokio::test]
async fn a_chat_with_n_keeps_engine_ids_and_a_prompt_array_does_not() {
    let dir = tempfile::tempdir().unwrap();
    let source = qwen2_vl_tokenizer(dir.path());
    let pool = PreparePoolRuntime::new(default_pool()).unwrap();
    let config = crate::config::RouterConfig {
        policy: crate::config::PolicyConfig::Agentic {
            request_token_equivalent: 512,
            eviction_interval_secs: 120,
            max_tree_size: 1 << 20,
        },
        backend: crate::config::BackendType::Atom,
        ..Default::default()
    };
    let app = AppContext::from_config(config, 5, pool.handle())
        .await
        .unwrap();
    let source = source.as_str();
    let tokenizer: Arc<dyn crate::tokenizer::traits::Tokenizer> =
        Arc::new(crate::tokenizer::HuggingFaceTokenizer::from_file(source).unwrap());
    app.tokenizer_registry
        .load("qwen2-vl-id", "m", source, || async { Ok(tokenizer) })
        .await
        .unwrap();
    for (route, body, aligned) in [
        (
            "/v1/chat/completions",
            json!({"model": "m", "n": 2, "messages": [{"role": "user", "content": "0123"}]}),
            true,
        ),
        (
            "/v1/completions",
            json!({"model": "m", "prompt": ["0123", "4567"]}),
            false,
        ),
    ] {
        let sent = serde_json::to_vec(&body).unwrap();
        let parsed = ParsedInference::parse(route, &sent).unwrap();
        let routing = IngressRouting::new(&app);
        let (metadata, tokens) = app
            .prepare_pool
            .submit(app.prepare_pool.prepare_deadline(), move |ctx| {
                routing.prepare(&parsed, &sent, ctx)
            })
            .await
            .unwrap()
            .wait()
            .await
            .unwrap()
            .unwrap();
        assert_eq!(metadata.batch_size, Some(2), "{route}");
        let tokens = tokens.unwrap();
        assert!(!tokens.is_empty(), "{route}");
        assert_eq!(tokens.engine_ids().is_some(), aligned, "{route}");
    }
}

/// A batch's nested `image_data` counts the items it holds.
#[test]
fn nested_generate_media_counts_the_items_it_holds() {
    for (image_data, count) in [
        ("[]", 0),
        ("[[],[]]", 0),
        ("[null,[]]", 0),
        (r#"[["a.png"],["b.png","c.png"]]"#, 3),
        (r#"[[],["a.png"]]"#, 1),
    ] {
        let body = format!(r#"{{"input_ids":[1,2],"image_data":{image_data}}}"#);
        let metadata = ParsedInference::parse("/generate", body.as_bytes())
            .unwrap()
            .metadata_with_text(false);
        assert_eq!(metadata.media_count, count, "{image_data}");
        assert_eq!(metadata.carries_media(), count > 0, "{image_data}");
    }
}

/// The routing text ATOM backends get starts with one digest of the chat up to its last
/// media ([`RoutingChat::front`]), which media order changes; vLLM and SGLang get the
/// in-place digests alone.
#[test]
fn atom_routing_text_starts_with_one_digest_of_all_media() {
    let two = |first: &str, second: &str| {
        let image = |url: &str| format!(r#"{{"type":"image_url","image_url":{{"url":"{url}"}}}}"#);
        let body = format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":[{{"type":"text","text":"describe"}},{},{}]}}]}}"#,
            image(first),
            image(second)
        );
        ParsedInference::parse("/v1/chat/completions", body.as_bytes()).unwrap()
    };
    let text = |parsed: &ParsedInference, front: bool| {
        parsed.routing_metadata(parsed.media_count(), front).0.text
    };
    let (ab, ba) = (two("a", "b"), two("b", "a"));
    // vLLM and SGLang keep the in-place digests alone.
    assert_eq!(text(&ab, false), ab.metadata().text);
    assert!(text(&ab, false).starts_with("describe "));
    let front = ab
        .routing_metadata(ab.media_count(), true)
        .1
        .unwrap()
        .front
        .unwrap();
    assert!(front.starts_with("\u{1}media:"));
    assert_eq!(text(&ab, true), format!("{front}{}", text(&ab, false)));
    // Media order is part of the key.
    assert_ne!(
        text(&ab, true)[..front.len()],
        text(&ba, true)[..front.len()]
    );
    assert_eq!(text(&ab, true), text(&two("a", "b"), true));
    // Text-only chats are unchanged.
    let plain = ParsedInference::parse(
        "/v1/chat/completions",
        br#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#,
    )
    .unwrap();
    assert!(plain
        .routing_metadata(plain.media_count(), true)
        .1
        .is_none());
    assert_eq!(text(&plain, true), "hi");
}

/// ATOM keys every KV block of a media prompt by its media and the text before them
/// ([`RoutingChat::front`]; DeepSeek-V4.1 also by the prompt's length, which the key does
/// not see). Under `--backend atom`, two chats that share a text longer than `prefix_hash`'s
/// token window and differ only in a later image URL get different `prefix_hash` keys, and
/// `cache_aware` does not place the second by the first; the same URL gets the same key and
/// is placed with the first. Under `--backend vllm`, whose cache keys a block by the media it
/// covers, the image past the window leaves the key the text's, and `cache_aware` matches
/// the shared text.
#[tokio::test]
async fn atom_keys_a_media_chat_by_all_its_media_at_the_front() {
    use crate::{
        config::BackendType,
        policies::{CacheAwareConfig, CacheAwarePolicy, PrefixHashConfig, PrefixHashPolicy},
    };
    let dir = tempfile::tempdir().unwrap();
    let source = qwen2_vl_tokenizer(dir.path());
    let prefix_token_count = 64;
    let shared = "0123456789abcdef".repeat(2 * prefix_token_count / 16);
    let chat = |url: &str| {
        json!({"model": "m", "messages": [{"role": "user", "content": [
            {"type": "text", "text": shared},
            {"type": "image_url", "image_url": {"url": url}}]}]})
    };
    let workers: Vec<Arc<dyn Worker>> = ["http://w1:8000", "http://w2:8000"]
        .into_iter()
        .map(|url| Arc::new(BasicWorkerBuilder::new(url).build()) as Arc<dyn Worker>)
        .collect();
    for backend in [BackendType::Atom, BackendType::Vllm] {
        let pool = PreparePoolRuntime::new(default_pool()).unwrap();
        let config = crate::config::RouterConfig {
            policy: crate::config::PolicyConfig::PrefixHash {
                prefix_token_count,
                load_factor: 1.25,
            },
            backend,
            ..Default::default()
        };
        let app = AppContext::from_config(config, 5, pool.handle())
            .await
            .unwrap();
        let tokenizer: Arc<dyn crate::tokenizer::traits::Tokenizer> =
            Arc::new(crate::tokenizer::HuggingFaceTokenizer::from_file(&source).unwrap());
        app.tokenizer_registry
            .load("qwen2-vl-id", "m", &source, || async { Ok(tokenizer) })
            .await
            .unwrap();
        let prefix_hash = PrefixHashPolicy::new(PrefixHashConfig {
            prefix_token_count,
            load_factor: 1.25,
        });
        let cache_aware = CacheAwarePolicy::with_config(CacheAwareConfig {
            cache_threshold: 0.5,
            eviction_interval_secs: 0,
            ..Default::default()
        });
        cache_aware.init_workers(&workers);
        let mut keys = Vec::new();
        let mut branches = Vec::new();
        for url in ["https://x/a.png", "https://x/b.png", "https://x/a.png"] {
            let sent = serde_json::to_vec(&chat(url)).unwrap();
            let parsed = ParsedInference::parse("/v1/chat/completions", &sent).unwrap();
            let routing = IngressRouting::new(&app);
            let (metadata, tokens) = app
                .prepare_pool
                .submit(app.prepare_pool.prepare_deadline(), move |ctx| {
                    routing.prepare(&parsed, &sent, ctx)
                })
                .await
                .unwrap()
                .wait()
                .await
                .unwrap()
                .unwrap();
            let tokens = tokens.unwrap();
            assert!(tokens.len() > prefix_token_count);
            keys.push(prefix_hash.compute_prefix_hash(&tokens));
            let info = crate::policies::SelectWorkerInfo {
                request_text: Some(&metadata.text),
                ..Default::default()
            };
            branches.push(
                cache_aware
                    .select_with_decision(&workers, &info)
                    .await
                    .1
                    .branch,
            );
        }
        assert_eq!(keys[0], keys[2], "{backend:?}");
        assert_eq!(branches[2], "affinity", "{backend:?}");
        if backend == BackendType::Atom {
            assert_ne!(keys[0], keys[1]);
            assert_eq!(branches[1], "relocate");
        } else {
            assert_eq!(keys[0], keys[1]);
            assert_eq!(branches[1], "affinity");
        }
    }
}

/// ATOM keys every KV block of a media prompt by its media's pixels, which an image's
/// `detail: "low"` changes, and by their token positions, which the text before them sets.
/// Under `--backend atom`, chats after one long system prompt that differ only in the text
/// before the same image, in their second image or in a low `detail` get different
/// `prefix_hash` keys and `cache_aware` places none by another; a later turn after the same
/// images, text after the last image in its message and `detail: "auto"` keep the key and
/// are placed with the first. Under `--backend vllm` all of them keep the system prompt's
/// key and are placed together. DeepSeek-V4.1 also keys every block by the prompt's length,
/// so on it that later turn shares no block, though its key is one.
#[tokio::test]
async fn atom_keys_a_media_chat_by_the_chat_up_to_its_last_media() {
    use crate::{
        config::BackendType,
        policies::{CacheAwareConfig, CacheAwarePolicy, PrefixHashConfig, PrefixHashPolicy},
    };
    let dir = tempfile::tempdir().unwrap();
    let source = qwen2_vl_tokenizer(dir.path());
    let prefix_token_count = 64;
    let system = json!({"role": "system", "content": "0123456789abcdef".repeat(8)});
    let image = |url: &str| json!({"type": "image_url", "image_url": {"url": url}});
    let user = |text: &str, images: &[serde_json::Value]| {
        let content = [vec![json!({"type": "text", "text": text})], images.to_vec()].concat();
        json!({"role": "user", "content": content})
    };
    let (a, b, c) = (
        image("https://x/a.png"),
        image("https://x/b.png"),
        image("https://x/c.png"),
    );
    let detail = |detail: &str| json!({"type": "image_url", "image_url": {"url": "https://x/a.png", "detail": detail}});
    let (low, auto) = (detail("low"), detail("auto"));
    // Each chat after the first is compared with the one it names.
    let chats = [
        ("first", None, vec![system.clone(), user("1", &[a.clone()])]),
        (
            "different text",
            Some(0),
            vec![system.clone(), user("22", &[a.clone()])],
        ),
        (
            "later turn",
            Some(0),
            vec![
                system.clone(),
                user("1", &[a.clone()]),
                json!({"role": "assistant", "content": "3"}),
                json!({"role": "user", "content": "4"}),
            ],
        ),
        (
            "[a,b]",
            None,
            vec![system.clone(), user("1", &[a.clone(), b])],
        ),
        (
            "[a,c]",
            Some(3),
            vec![system.clone(), user("1", &[a.clone(), c])],
        ),
        ("detail", Some(0), vec![system.clone(), user("1", &[low])]),
        (
            "detail auto",
            Some(0),
            vec![system.clone(), user("1", &[auto])],
        ),
        (
            "text after",
            Some(0),
            vec![
                system.clone(),
                json!({"role": "user", "content": [
                    {"type": "text", "text": "1"}, a.clone(), {"type": "text", "text": "x"}]}),
            ],
        ),
    ];
    let workers: Vec<Arc<dyn Worker>> = ["http://w1:8000", "http://w2:8000"]
        .into_iter()
        .map(|url| Arc::new(BasicWorkerBuilder::new(url).build()) as Arc<dyn Worker>)
        .collect();
    for backend in [BackendType::Atom, BackendType::Vllm] {
        let pool = PreparePoolRuntime::new(default_pool()).unwrap();
        let config = crate::config::RouterConfig {
            policy: crate::config::PolicyConfig::PrefixHash {
                prefix_token_count,
                load_factor: 1.25,
            },
            backend,
            ..Default::default()
        };
        let app = AppContext::from_config(config, 5, pool.handle())
            .await
            .unwrap();
        let tokenizer: Arc<dyn crate::tokenizer::traits::Tokenizer> =
            Arc::new(crate::tokenizer::HuggingFaceTokenizer::from_file(&source).unwrap());
        app.tokenizer_registry
            .load("qwen2-vl-id", "m", &source, || async { Ok(tokenizer) })
            .await
            .unwrap();
        let prefix_hash = PrefixHashPolicy::new(PrefixHashConfig {
            prefix_token_count,
            load_factor: 1.25,
        });
        let cache_aware = CacheAwarePolicy::with_config(CacheAwareConfig {
            cache_threshold: 0.5,
            eviction_interval_secs: 0,
            ..Default::default()
        });
        cache_aware.init_workers(&workers);
        let mut keys = Vec::new();
        for (case, compared, messages) in &chats {
            let sent = serde_json::to_vec(&json!({"model": "m", "messages": messages})).unwrap();
            let parsed = ParsedInference::parse("/v1/chat/completions", &sent).unwrap();
            let routing = IngressRouting::new(&app);
            let (metadata, tokens) = app
                .prepare_pool
                .submit(app.prepare_pool.prepare_deadline(), move |ctx| {
                    routing.prepare(&parsed, &sent, ctx)
                })
                .await
                .unwrap()
                .wait()
                .await
                .unwrap()
                .unwrap();
            let tokens = tokens.unwrap();
            assert!(tokens.len() > prefix_token_count);
            keys.push(prefix_hash.compute_prefix_hash(&tokens));
            let info = crate::policies::SelectWorkerInfo {
                request_text: Some(&metadata.text),
                ..Default::default()
            };
            let branch = cache_aware
                .select_with_decision(&workers, &info)
                .await
                .1
                .branch;
            let Some(compared) = *compared else { continue };
            let shared = backend == BackendType::Vllm
                || matches!(*case, "later turn" | "detail auto" | "text after");
            assert_eq!(
                keys[compared] == keys[keys.len() - 1],
                shared,
                "{backend:?} {case}"
            );
            let placed = if shared { "affinity" } else { "relocate" };
            assert_eq!(branch, placed, "{backend:?} {case}");
        }
    }
}

/// The template and encode stages `--kv-events` adds to a chat request `cache_aware`
/// places, with the tokenizer.json at `MESH_BENCH_TOKENIZER`.
#[test]
#[ignore = "bench: cargo test --release --lib wanted_tokens_cost -- --ignored --nocapture"]
fn wanted_tokens_cost() {
    use crate::{
        protocols::chat::ChatCompletionRequest,
        routers::prepare::chat_template::process_chat_messages,
        tokenizer::{traits::Encoder, HuggingFaceTokenizer},
    };
    let path = std::env::var("MESH_BENCH_TOKENIZER").expect("MESH_BENCH_TOKENIZER");
    let tokenizer = HuggingFaceTokenizer::from_file(&path).unwrap();
    let text = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/README.md")).repeat(64);
    let percentiles = |samples: &mut Vec<Duration>| {
        samples.sort();
        let at = |p: usize| samples[(samples.len() - 1) * p / 100];
        format!("p50 {:.2?} p99 {:.2?}", at(50), at(99))
    };
    for chars in [4_000, 32_000, 128_000] {
        let content: String = text.chars().take(chars).collect();
        let chat: ChatCompletionRequest = serde_json::from_value(json!({"model": "m",
            "messages": [{"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": content}]}))
        .unwrap();
        let (mut template, mut encode, mut tokens) = (Vec::new(), Vec::new(), 0);
        for _ in 0..100 {
            let started = Instant::now();
            let prompt = process_chat_messages(&chat, &tokenizer).unwrap().text;
            template.push(started.elapsed());
            let started = Instant::now();
            tokens = tokenizer.encode(&prompt, true).unwrap().token_ids().len();
            encode.push(started.elapsed());
        }
        println!(
            "{tokens} tokens: template {}, encode {}",
            percentiles(&mut template),
            percentiles(&mut encode)
        );
    }
}

#[test]
fn untyped_item_references_are_accepted_as_state_references() {
    for (input, state) in [
        (json!([{"id": "msg_1"}]), true),
        (json!([{"type": "item_reference", "id": "msg_1"}]), true),
        (json!([{"role": "user", "content": "hi"}]), false),
        (
            json!([{"type": "message", "role": "user", "content": "hi"}]),
            false,
        ),
    ] {
        let body = serde_json::to_vec(&json!({"model": "m", "input": input})).unwrap();
        let parsed = ParsedInference::parse("/v1/responses", &body).unwrap();
        assert_eq!(parsed.requires_state_domain(), state, "{input}");
    }
    // Item shapes are the backend's to validate, but an item must be an object
    // for the reference check to read it.
    let body = serde_json::to_vec(&json!({"model": "m", "input": [{"content": "hi"}]})).unwrap();
    assert!(!ParsedInference::parse("/v1/responses", &body)
        .unwrap()
        .requires_state_domain());
    let body = serde_json::to_vec(&json!({"model": "m", "input": ["hi"]})).unwrap();
    assert!(ParsedInference::parse("/v1/responses", &body).is_err());
}

#[tokio::test]
async fn ingress_prepares_routing_only_for_http_routers() {
    use crate::config::{RouterConfig, RoutingMode};
    let pool = PreparePoolRuntime::new(default_pool()).unwrap();
    let pd = RoutingMode::PrefillDecode {
        prefill_urls: vec![],
        decode_urls: vec![],
        prefill_policy: None,
        decode_policy: None,
        encode: Default::default(),
    };
    let grpc = ConnectionMode::Grpc { port: None };
    // The production AppState routes through RouterManager, so the decision
    // follows the configuration that RouterFactory uses to pick a router.
    for (mode, connection_mode, atom_standalone, prepares) in [
        (
            RoutingMode::Regular {
                worker_urls: vec![],
            },
            ConnectionMode::Http,
            false,
            true,
        ),
        (pd.clone(), ConnectionMode::Http, false, true),
        (
            RoutingMode::Regular {
                worker_urls: vec![],
            },
            grpc.clone(),
            false,
            false,
        ),
        (pd, grpc, false, false),
        (
            RoutingMode::Regular {
                worker_urls: vec![],
            },
            ConnectionMode::Http,
            true,
            false,
        ),
    ] {
        let config = RouterConfig {
            mode,
            connection_mode,
            atom_standalone,
            ..Default::default()
        };
        let app = AppContext::from_config(config, 5, pool.handle())
            .await
            .unwrap();
        assert_eq!(IngressRouting::for_app(&app).is_some(), prepares);
    }
}

/// What the mock engine of [`a_vllm_rank_goes_in_the_rank_header_and_any_other_backends_in_the_body`]
/// was sent: the path, the rank header and the body.
type SeenByEngine = Arc<std::sync::Mutex<Vec<(String, Option<String>, Bytes)>>>;

/// Native vLLM reads a request's DP rank from the `X-data-parallel-rank` header only
/// (`_get_data_parallel_rank` of its API server; chat and completions call nothing
/// else) and ignores a `data_parallel_rank` in the body, placing the request by its
/// own balancer. So a `url@rank` worker of a vLLM backend gets the rank in that header
/// and the body as the client sent it; an ATOM or SGLang worker gets it in the body.
#[tokio::test]
async fn a_vllm_rank_goes_in_the_rank_header_and_any_other_backends_in_the_body() {
    use crate::config::BackendType;

    let seen = SeenByEngine::default();
    let record = seen.clone();
    let engine = Router::new().fallback(move |request: Request| {
        let record = record.clone();
        async move {
            let path = request.uri().path().to_string();
            let rank = request
                .headers()
                .get("x-data-parallel-rank")
                .map(|rank| rank.to_str().unwrap().to_string());
            let body = axum::body::to_bytes(request.into_body(), usize::MAX)
                .await
                .unwrap();
            record.lock().unwrap().push((path, rank, body));
            ([(http::header::CONTENT_TYPE, "application/json")], "{}")
        }
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let _server = tokio::spawn(async move { axum::serve(listener, engine).await.unwrap() });

    // A client's own rank, in the header or in the body, never reaches a worker as
    // the rank the router chose.
    let mut headers = json_headers();
    headers.insert("x-data-parallel-rank", "7".parse().unwrap());
    let bodies = [
        (
            "/v1/chat/completions",
            &br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"data_parallel_rank":7}"#
                [..],
        ),
        (
            "/v1/completions",
            &br#"{"model":"m","prompt":"hi","data_parallel_rank":7}"#[..],
        ),
    ];
    for backend in [BackendType::Vllm, BackendType::Atom, BackendType::Sglang] {
        let pool = PreparePoolRuntime::new(default_pool()).unwrap();
        let config = crate::config::RouterConfig {
            policy: crate::config::PolicyConfig::RoundRobin,
            backend,
            disable_retries: true,
            ..Default::default()
        };
        let app = Arc::new(
            AppContext::from_config(config, 5, pool.handle())
                .await
                .unwrap(),
        );
        let router: Arc<dyn crate::routers::RouterTrait> = Arc::new(
            crate::routers::http_router::Router::new(&app)
                .await
                .unwrap(),
        );
        for rank in 0..2 {
            app.worker_registry.register(Arc::new(
                crate::core::DPAwareWorkerBuilder::new(&url, rank, 2)
                    .model_id("m")
                    .build(),
            ));
        }
        for (path, body) in bodies {
            seen.lock().unwrap().clear();
            // Round robin: two requests reach both ranks.
            for _ in 0..2 {
                let request = InferenceEnvelope::parse(
                    path.parse().unwrap(),
                    headers.clone(),
                    Bytes::from_static(body),
                    &app,
                )
                .await
                .unwrap();
                let response = router.route_inference(request, &app).await;
                assert_eq!(
                    response.status(),
                    http::StatusCode::OK,
                    "{backend:?} {path}"
                );
            }
            let seen = std::mem::take(&mut *seen.lock().unwrap());
            assert_eq!(seen.len(), 2, "{backend:?} {path}");
            let mut ranks = Vec::new();
            for (sent_to, header, sent) in seen {
                assert_eq!(sent_to, path);
                if backend == BackendType::Vllm {
                    // The body is the client's, byte for byte; the rank is the header's.
                    assert_eq!(&sent[..], body, "{path}");
                    ranks.push(header.expect("a rank header").parse::<u64>().unwrap());
                } else {
                    assert_eq!(header, None, "{backend:?} {path}");
                    ranks.push(single_rank(&sent)["data_parallel_rank"].as_u64().unwrap());
                }
            }
            ranks.sort_unstable();
            assert_eq!(ranks, [0, 1], "{backend:?} {path}");
        }

        // A worker that is no rank gets no rank from the router, and the client's
        // header is not forwarded to it.
        for worker in app.worker_registry.get_all() {
            app.worker_registry.remove_by_url(worker.url());
        }
        app.worker_registry.register(Arc::new(
            BasicWorkerBuilder::new(&url).model_id("m").build(),
        ));
        let request = InferenceEnvelope::parse(
            "/v1/chat/completions".parse().unwrap(),
            headers.clone(),
            Bytes::from_static(bodies[0].1),
            &app,
        )
        .await
        .unwrap();
        router.route_inference(request, &app).await;
        let seen = std::mem::take(&mut *seen.lock().unwrap());
        assert_eq!(seen.len(), 1, "{backend:?}");
        assert_eq!(seen[0].1, None, "{backend:?}");
        assert_eq!(&seen[0].2[..], bodies[0].1, "{backend:?}");
    }
}

/// A vLLM deployment of four DP ranks over two nodes, each node with an API server for
/// its own two engines (`--data-parallel-size 4 --data-parallel-size-local 2`, the
/// second node with `--data-parallel-start-rank 2`). An API server labels its engines
/// with their ranks, 0 and 1 on the first node and 2 and 3 on the second, and reports
/// their KV event sources and loads under them, so the workers are `url@0`, `url@1` and
/// `url@2`, `url@3`. In a request it takes an index into the engines it manages
/// (vLLM checks `0 <= rank < data_parallel_size_local` and picks `core_engines[rank]`),
/// so each server is sent 0 and 1.
#[tokio::test]
async fn vllm_api_servers_of_one_deployment_register_their_ranks_and_are_sent_local_indexes() {
    use crate::{
        config::BackendType,
        core::{
            steps::{worker::local::create_local_worker_workflow_data, WorkflowEngines},
            JobQueue, JobQueueConfig,
        },
    };

    /// An API server whose `/metrics` names `engines`, recording each request's rank.
    async fn api_server(engines: [usize; 2]) -> (String, SeenByEngine) {
        let metrics: String = engines
            .iter()
            .map(|engine| {
                format!(
                    "vllm:engine_sleep_state{{engine=\"{engine}\",model_name=\"m\",sleep_state=\"awake\"}} 1.0\n"
                )
            })
            .collect();
        let seen = SeenByEngine::default();
        let record = seen.clone();
        let engine = Router::new()
            .route("/health", get(|| async { "" }))
            .route(
                "/v1/models",
                get(|| async { axum::Json(json!({"data": [{"id": "m"}]})) }),
            )
            .route("/metrics", get(move || async move { metrics }))
            .route(
                "/v1/completions",
                post(move |request: Request| {
                    let record = record.clone();
                    async move {
                        let path = request.uri().path().to_string();
                        let rank = request
                            .headers()
                            .get("x-data-parallel-rank")
                            .map(|rank| rank.to_str().unwrap().to_string());
                        let body = axum::body::to_bytes(request.into_body(), usize::MAX)
                            .await
                            .unwrap();
                        record.lock().unwrap().push((path, rank, body));
                        ([(http::header::CONTENT_TYPE, "application/json")], "{}")
                    }
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, engine).await.unwrap() });
        (url, seen)
    }

    let pool = PreparePoolRuntime::new(default_pool()).unwrap();
    let config = crate::config::RouterConfig {
        policy: crate::config::PolicyConfig::RoundRobin,
        backend: BackendType::Vllm,
        dp_aware: true,
        disable_retries: true,
        ..Default::default()
    };
    let app = Arc::new(
        AppContext::from_config(config, 5, pool.handle())
            .await
            .unwrap(),
    );
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&app));
    app.worker_job_queue.set(queue).ok().unwrap();
    let engines = WorkflowEngines::new(&app.router_config);
    app.workflow_engines.set(engines).ok().unwrap();

    let servers = [api_server([0, 1]).await, api_server([2, 3]).await];
    for (url, _) in &servers {
        // The local worker registration workflow, as an AddWorker job runs it.
        let config = serde_json::from_value(json!({ "url": url })).unwrap();
        let engine = &app.workflow_engines.get().unwrap().local_worker;
        let data = create_local_worker_workflow_data(config, app.clone());
        let id = engine
            .start_workflow(wfaas::WorkflowId::new("local_worker_registration"), data)
            .await
            .unwrap();
        engine
            .wait_for_completion(id, url, Duration::from_secs(60))
            .await
            .unwrap();
    }
    let mut registered: Vec<(String, Option<usize>, Option<usize>)> = (app.worker_registry)
        .get_all()
        .iter()
        .map(|worker| (worker.url().to_string(), worker.dp_rank(), worker.dp_size()))
        .collect();
    registered.sort();
    let mut want: Vec<(String, Option<usize>, Option<usize>)> = [(0, 0), (0, 1), (1, 2), (1, 3)]
        .map(|(server, rank)| (format!("{}@{rank}", servers[server].0), Some(rank), Some(2)))
        .into();
    want.sort();
    assert_eq!(registered, want);

    // An update rebuilds a worker: it keeps its rank and its index on its server.
    let updated = format!("{}@3", servers[1].0);
    let update = serde_json::from_value(json!({"labels": {"zone": "b"}})).unwrap();
    let engine = &app.workflow_engines.get().unwrap().worker_update;
    let data = crate::core::steps::worker::local::create_worker_update_workflow_data(
        updated.clone(),
        update,
        app.clone(),
    );
    let id = engine
        .start_workflow(wfaas::WorkflowId::new("worker_update"), data)
        .await
        .unwrap();
    engine
        .wait_for_completion(id, &updated, Duration::from_secs(30))
        .await
        .unwrap();
    let relabelled = app.worker_registry.get_by_url(&updated).unwrap();
    assert_eq!(relabelled.metadata().labels.get("zone").unwrap(), "b");
    for worker in app.worker_registry.get_all() {
        assert_eq!(
            worker.dp_local_rank(),
            worker.dp_rank().map(|rank| rank % 2)
        );
    }

    let router: Arc<dyn crate::routers::RouterTrait> = Arc::new(
        crate::routers::http_router::Router::new(&app)
            .await
            .unwrap(),
    );
    let body = &br#"{"model":"m","prompt":"hi"}"#[..];
    // Round robin: four requests reach the four ranks.
    for _ in 0..4 {
        let request = InferenceEnvelope::parse(
            "/v1/completions".parse().unwrap(),
            json_headers(),
            Bytes::from_static(body),
            &app,
        )
        .await
        .unwrap();
        let response = router.route_inference(request, &app).await;
        assert_eq!(response.status(), http::StatusCode::OK);
    }
    for (url, seen) in &servers {
        let seen = std::mem::take(&mut *seen.lock().unwrap());
        let mut ranks = Vec::new();
        for (_, header, sent) in seen {
            assert_eq!(&sent[..], body, "{url}");
            ranks.push(header.expect("a rank header").parse::<u64>().unwrap());
        }
        ranks.sort_unstable();
        assert_eq!(ranks, [0, 1], "{url}");
    }
}
