// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! P/D pairs of virtual workers behind the real PD router: chat sessions over a vLLM and
//! an ATOM backend, each prefill rank a server of its own. What the
//! router does is read from the units that serve each leg, from what they and the client
//! are told of the reuse, and from the router's metrics.

use std::{collections::HashMap, path::PathBuf, sync::Arc};

use axum::{body::Body, extract::Request, http::header::CONTENT_TYPE, Router};
use http_body_util::BodyExt;
use mesh::{
    app_context::AppContext,
    config::{BackendType, PolicyConfig, RouterConfig},
    core::prepare_pool::PreparePoolRuntime,
    kv_events::{rank_state::Trust, SourceStatus},
    routers::{RouterFactory, RouterTrait},
};
use metrics_exporter_prometheus::PrometheusBuilder;
use serde_json::{json, Value};
use tower::ServiceExt;

use super::{counter, words};
use crate::{
    app_helpers::{create_mocker_app_with_context, create_mocker_context},
    test_harness::initialize_workers,
    virtual_workers::{
        engine::tests::word_tokenizer, kv_publisher::tests::followed, Backend, PdRole,
    },
    EngineConfig, KvEventConfig, MockCase, UnitStats, VirtualWorker,
};

const MODEL: &str = "hf-internal-testing/llama-tokenizer";

/// The prefill and the decode servers of a backend, each a unit, behind a PD router.
pub(super) struct Pairs {
    prefill: Vec<VirtualWorker>,
    decode: Vec<VirtualWorker>,
    app: Router,
    pub(super) context: Arc<AppContext>,
    _prepare: PreparePoolRuntime,
}

/// A request as the pairs served it: the prefill and the decode unit of its legs, by
/// their place in their pool, what each held of the prompt, what the decode unit received
/// of it, and the usage the client was told.
#[derive(Debug, PartialEq)]
pub(super) struct Turn {
    pub(super) prefill: usize,
    pub(super) decode: usize,
    /// The prompt tokens of the prefill leg, as the prefill unit counted them.
    pub(super) prefill_prompt: u64,
    pub(super) prefill_held: u64,
    pub(super) decode_held: u64,
    pub(super) received: u64,
    pub(super) prompt_tokens: u64,
    pub(super) cached_tokens: u64,
}

impl Pairs {
    /// Two prefill and two decode servers of `backend` behind a router that places the
    /// prefill leg with `policy` and the decode leg with `dp_sticky`. With `kv_events` the
    /// servers publish them and the router follows every unit.
    async fn start(backend: Backend, policy: PolicyConfig, kv_events: bool, name: &str) -> Self {
        let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures");
        let case = MockCase::from_fixture(fixtures.join("http_pd_chat.json")).unwrap();
        let tokenizer = word_tokenizer(name);
        Self::serve(backend, policy, kv_events, case, tokenizer).await
    }

    /// As `start`, with servers that answer `case`, whose model they serve with `tokenizer`.
    pub(super) async fn serve(
        backend: Backend,
        policy: PolicyConfig,
        kv_events: bool,
        case: MockCase,
        tokenizer: PathBuf,
    ) -> Self {
        let (mut prefill, mut decode) = (Vec::new(), Vec::new());
        let (mut prefill_urls, mut decode_urls) = (Vec::new(), Vec::new());
        for role in [PdRole::Prefill, PdRole::Decode] {
            for _ in 0..2 {
                let engine = EngineConfig {
                    tokenizer: Some(tokenizer.clone()),
                    kv_events: kv_events.then(KvEventConfig::default),
                    backend,
                    role: Some(role),
                    ..Default::default()
                };
                let mut worker = VirtualWorker::new(case.clone()).with_engine(engine);
                let url = worker.start().await.unwrap();
                match role {
                    // A virtual prefill server answers at its own port what a vLLM server
                    // answers at its bootstrap port.
                    PdRole::Prefill => {
                        let port = url.rsplit(':').next().unwrap().parse::<u16>().unwrap();
                        prefill_urls.push((url, Some(port)));
                        prefill.push(worker);
                    }
                    PdRole::Decode => {
                        decode_urls.push(url);
                        decode.push(worker);
                    }
                }
            }
        }
        let backend = match backend {
            Backend::Vllm => BackendType::Vllm,
            Backend::Atom => BackendType::Atom,
            Backend::Sglang => BackendType::Sglang,
        };
        let config = RouterConfig::builder()
            .backend(backend)
            .host("127.0.0.1")
            .port(30000)
            .kv_events(kv_events)
            .max_payload_size(64 << 20)
            .request_timeout_secs(30)
            .worker_startup_timeout_secs(5)
            .worker_startup_check_interval_secs(1)
            .max_concurrent_requests(64)
            .queue_timeout_secs(60)
            .disable_retries()
            .http_connection()
            .prefill_decode_mode_with_policies(
                prefill_urls,
                decode_urls,
                Some(policy),
                Some(PolicyConfig::dp_sticky()),
            )
            .build_unchecked();
        let (context, prepare) = create_mocker_context(config.clone()).await;
        initialize_workers(&context, &config, 4).await.unwrap();
        // The router loads the tokenizer the servers name in their model cards.
        for _ in 0..1500 {
            if context
                .tokenizer_registry
                .get_by_name(&case.model)
                .is_some()
            {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        assert!(context
            .tokenizer_registry
            .get_by_name(&case.model)
            .is_some());
        let router = RouterFactory::create_router(&context).await.unwrap();
        let router: Arc<dyn RouterTrait> = Arc::from(router);
        let pairs = Self {
            prefill,
            decode,
            app: create_mocker_app_with_context(router, context.clone()),
            context,
            _prepare: prepare,
        };
        if kv_events {
            let exact =
                |source: &SourceStatus| source.last_seq.is_some() && source.trust == Trust::Exact;
            let all_exact =
                |sources: &[SourceStatus]| sources.len() == 4 && sources.iter().all(exact);
            pairs.router_sees(all_exact).await;
        }
        pairs
    }

    pub(super) async fn stop(mut self) {
        for worker in self.prefill.iter_mut().chain(&mut self.decode) {
            worker.stop().await;
        }
    }

    fn workers(&self) -> impl Iterator<Item = &VirtualWorker> {
        self.prefill.iter().chain(&self.decode)
    }

    /// What the unit of each server served and holds: the prefill servers', then the
    /// decode servers'.
    fn units(&self) -> Vec<UnitStats> {
        let stats = |worker: &VirtualWorker| worker.engine().unwrap().stats()[0];
        self.workers().map(stats).collect()
    }

    /// The router's view of every unit once `done` holds for it.
    async fn router_sees(&self, done: impl Fn(&[SourceStatus]) -> bool) -> Vec<SourceStatus> {
        let monitor = self.context.kv_event_monitor.as_ref().unwrap();
        let engines = self.workers().map(|worker| worker.engine().unwrap());
        let publishers: Vec<_> = engines.flat_map(|engine| engine.publishers()).collect();
        followed(monitor, &publishers, done).await
    }

    /// Waits, where the router follows the units, until its index holds of every unit the
    /// blocks the unit holds.
    pub(super) async fn indexed(&self) {
        if self.context.kv_event_monitor.is_none() {
            return;
        }
        let urls = self.workers().map(|worker| worker.url.clone().unwrap());
        let held: HashMap<String, u64> = urls
            .zip(self.units())
            .map(|(url, unit)| (url, unit.device_blocks as u64))
            .collect();
        let current =
            |source: &SourceStatus| source.indexed_blocks == held.get(&source.worker).copied();
        self.router_sees(|sources| sources.iter().all(current))
            .await;
    }

    /// Sends a chat of `session` through the router, and reads how the pairs served it.
    pub(super) async fn send(&self, session: &str, chat: Value) -> Turn {
        let before = self.units();
        let request = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header(CONTENT_TYPE, "application/json")
            .header("x-session-id", session)
            .body(Body::from(chat.to_string()))
            .unwrap();
        let response = self.app.clone().oneshot(request).await.unwrap();
        let status = response.status();
        let answered = response.into_body().collect().await.unwrap().to_bytes();
        // An answer sent whole, or the event of a stream that carries the usage.
        let events = String::from_utf8_lossy(&answered).into_owned();
        let events = events
            .lines()
            .filter_map(|line| line.strip_prefix("data: "));
        let events = events.filter_map(|data| serde_json::from_str::<Value>(data).ok());
        let mut usage = events.filter(|event| event.get("usage").is_some());
        let whole = serde_json::from_slice::<Value>(&answered).ok();
        let answered = whole.or(usage.next_back()).unwrap_or(Value::Null);
        assert_eq!(status, 200, "{answered}");
        // The prefill server ends its leg after the decode server's answer is under way.
        let mut now = self.units();
        for _ in 0..500 {
            let served = |pool: std::ops::Range<usize>| {
                let requests = |units: &[UnitStats]| -> u64 {
                    units[pool.clone()].iter().map(|unit| unit.requests).sum()
                };
                requests(&now) - requests(&before)
            };
            if (served(0..2), served(2..4)) == (1, 1) {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            now = self.units();
        }
        let served = |unit: &usize| now[*unit].requests > before[*unit].requests;
        let served: Vec<usize> = (0..4).filter(served).collect();
        let [prefill, decode] = served[..] else {
            panic!("the units {served:?} served {chat}");
        };
        assert!(prefill < 2 && decode >= 2, "{served:?}");
        let count = |tokens: &str| answered["usage"].pointer(tokens).and_then(Value::as_u64);
        Turn {
            prefill,
            decode: decode - 2,
            prefill_prompt: now[prefill].prompt_tokens - before[prefill].prompt_tokens,
            prefill_held: now[prefill].cached_tokens - before[prefill].cached_tokens,
            decode_held: now[decode].cached_tokens - before[decode].cached_tokens,
            received: now[decode].received_tokens - before[decode].received_tokens,
            prompt_tokens: count("/prompt_tokens").expect("the usage"),
            cached_tokens: count("/prompt_tokens_details/cached_tokens").expect("the reuse"),
        }
    }
}

/// The three turns of `session`: 200 words asked, then twice an answer of the client's
/// words and more asked. Rendered they are 203, 275 and 317 tokens, each the start of the
/// next. Every other turn asks for a stream, with its usage.
fn turns(session: usize) -> Vec<Value> {
    let message = |role: &str, content: String| json!({"role": role, "content": content});
    let mut messages = vec![message("user", words(200, session))];
    let mut turns = Vec::new();
    for (turn, (answered, asked)) in [(0, 0), (20, 50), (10, 30)].into_iter().enumerate() {
        if turn > 0 {
            messages.push(message("assistant", words(answered, session + turn + 2)));
            messages.push(message("user", words(asked, session + turn + 4)));
        }
        let mut chat = json!({"model": MODEL, "max_tokens": 8, "messages": messages});
        if (session + turn) % 2 == 1 {
            chat["stream"] = json!(true);
            chat["stream_options"] = json!({"include_usage": true});
        }
        turns.push(chat);
    }
    turns
}

/// The router's decisions in `pool` by their branch, from its metrics.
fn branches(metrics: &str, pool: &str, policy: &str, branches: [&str; 2]) -> [u64; 2] {
    branches.map(|branch| {
        let labels = [
            format!(r#"pool="{pool}""#),
            format!(r#"policy="{policy}""#),
            format!(r#"branch="{branch}""#),
        ];
        let labels = labels.each_ref().map(String::as_str);
        counter(metrics, "mesh_route_branch_total", &labels)
    })
}

/// The tokens the router counted for the prefill pool: the prompts and the reuse the
/// answers reported, then the reuse it estimated and the reuse it compared that with.
fn reconciled(metrics: &str) -> ([u64; 2], [u64; 2]) {
    let tokens = |name: &str, kind: &str| {
        let kind = format!(r#"kind="{kind}""#);
        counter(metrics, name, &[r#"pool="prefill""#, kind.as_str()])
    };
    let (reported, estimate) = (
        "mesh_route_cache_tokens_total",
        "mesh_route_cache_estimate_tokens_total",
    );
    (
        [tokens(reported, "prompt"), tokens(reported, "cached")],
        [tokens(estimate, "estimated"), tokens(estimate, "actual")],
    )
}

/// Serves three sessions of three turns over the pairs of `backend` under the prefill
/// `policy`, and checks what does not depend on the backend: a session's legs stay on the
/// prefill and on the decode unit that served its first turn, and each unit holds of a
/// turn what the cache model holds for it, the blocks the prompts before it filled.
/// Returns the usage the client was told for each turn, and the router's metrics.
async fn sessions(
    backend: Backend,
    policy: PolicyConfig,
    kv_events: bool,
    name: &str,
) -> (Vec<(u64, u64)>, String) {
    let recorder = PrometheusBuilder::new().build_recorder();
    let _local = metrics::set_default_local_recorder(&recorder);
    let pairs = Pairs::start(backend, policy, kv_events, name).await;
    let (mut usages, mut firsts) = (Vec::new(), Vec::new());
    for turn in 0..3 {
        for session in 0..3 {
            let chat = turns(session).swap_remove(turn);
            let served = pairs.send(&format!("session-{session}"), chat).await;
            if turn == 0 {
                firsts.push((served.prefill, served.decode));
            }
            let (prompt, held) = [(203, 0), (275, 192), (317, 272)][turn];
            // A vLLM decode engine receives what it does not hold, but the last token; an
            // ATOM decode engine every block.
            let received = match backend {
                Backend::Atom => prompt,
                _ => prompt - held - 1,
            };
            let expected = Turn {
                prefill: firsts[session].0,
                decode: firsts[session].1,
                prefill_prompt: prompt,
                prefill_held: held,
                decode_held: held,
                received,
                prompt_tokens: prompt,
                cached_tokens: served.cached_tokens,
            };
            assert_eq!(served, expected, "session {session} turn {turn}");
            usages.push((served.prompt_tokens, served.cached_tokens));
        }
        pairs.indexed().await;
    }
    // The router reconciles a vLLM pair when it has read the prefill server's answer,
    // which may be after the client has its response: wait for the last of them.
    let prompts: u64 = usages.iter().map(|(prompt, _)| prompt).sum();
    let all = || reconciled(&recorder.handle().render()).0[0] == prompts;
    let _ = tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while backend == Backend::Vllm && !all() {
            tokio::time::sleep(std::time::Duration::from_millis(1)).await;
        }
    })
    .await;
    let metrics = recorder.handle().render();
    // The decode legs are placed by `dp_sticky`: a session's first, then by its binding.
    assert_eq!(
        branches(&metrics, "decode", "dp_sticky", ["new", "hit"]),
        [3, 6],
        "{metrics}"
    );
    pairs.stop().await;
    (usages, metrics)
}

/// The reuse of three sessions' turns as the units of the prefill pool held it.
const HELD: [u64; 9] = [0, 0, 0, 192, 192, 192, 272, 272, 272];
/// The prompt tokens of the nine turns.
const PROMPTS: u64 = 3 * (203 + 275 + 317);

fn agentic() -> PolicyConfig {
    PolicyConfig::Agentic {
        request_token_equivalent: 512,
        eviction_interval_secs: 0,
        max_tree_size: 1 << 20,
    }
}

/// vLLM pairs with `agentic` on the prefill pool, by the KV events of every unit. The
/// router estimates the reuse the prefill units then have and reconciles it with the usage
/// of the prefill server's own answer. The client's usage is the decode server's, and a
/// vLLM decode engine reports every prompt token it did not compute: all but the last.
#[tokio::test]
async fn vllm_pairs_place_the_prefill_leg_by_kv_events() {
    let (usages, metrics) = sessions(Backend::Vllm, agentic(), true, "pd-vllm-agentic").await;
    for (turn, (prompt, cached)) in usages.iter().enumerate() {
        assert_eq!(*cached, prompt - 1, "turn {turn}");
    }
    assert_eq!(
        branches(&metrics, "prefill", "agentic", ["miss", "hit"]),
        [3, 6],
        "{metrics}"
    );
    let held: u64 = HELD.iter().sum();
    assert_eq!(
        reconciled(&metrics),
        ([PROMPTS, held], [held, held]),
        "{metrics}"
    );
}

/// vLLM pairs with `dp_sticky` on the prefill pool: a session's prefill legs go to the
/// unit its first turn was bound to, which holds the turns before.
#[tokio::test]
async fn vllm_pairs_keep_a_session_on_its_prefill_unit() {
    let policy = PolicyConfig::dp_sticky();
    let (usages, metrics) = sessions(Backend::Vllm, policy, false, "pd-vllm-sticky").await;
    for (turn, (prompt, cached)) in usages.iter().enumerate() {
        assert_eq!(*cached, prompt - 1, "turn {turn}");
    }
    assert_eq!(
        branches(&metrics, "prefill", "dp_sticky", ["new", "hit"]),
        [3, 6],
        "{metrics}"
    );
    let held: u64 = HELD.iter().sum();
    assert_eq!(reconciled(&metrics).0, [PROMPTS, held], "{metrics}");
}

/// ATOM pairs, by the router's relay, with `agentic` on the prefill pool by KV events. An
/// ATOM decode engine reports the reuse of the prefill engine, which came with the
/// hand-off, so the client is told what the prefill unit held, and the router's estimate
/// is compared with it: they agree.
#[tokio::test]
async fn atom_pairs_report_the_reuse_of_the_prefill_unit() {
    let (usages, metrics) = sessions(Backend::Atom, agentic(), true, "pd-atom-agentic").await;
    let cached: Vec<u64> = usages.iter().map(|(_, cached)| *cached).collect();
    assert_eq!(cached, HELD);
    assert_eq!(
        branches(&metrics, "prefill", "agentic", ["miss", "hit"]),
        [3, 6],
        "{metrics}"
    );
    let held: u64 = HELD.iter().sum();
    assert_eq!(
        reconciled(&metrics),
        ([PROMPTS, held], [held, held]),
        "{metrics}"
    );
}
