// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! Cache-aware routing on virtual workers, end to end: a router with the `agentic` policy
//! and KV events on, in process, over virtual workers in cache mode. The router follows
//! the workers' units by its own path, and what it then does is read from the unit each
//! request is served by, from the reuse that unit reports, and from the router's metrics.

use std::{
    collections::HashMap,
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};

use axum::{body::Body, extract::Request, http::header::CONTENT_TYPE, Router};
use http_body_util::BodyExt;
use mesh::{
    app_context::AppContext,
    config::{PolicyConfig, RouterConfig},
    core::prepare_pool::PreparePoolRuntime,
    kv_events::{rank_state::Trust, SourceStatus},
    routers::{RouterFactory, RouterTrait},
};
use metrics_exporter_prometheus::PrometheusBuilder;
use serde_json::{json, Value};
use tower::ServiceExt;

use crate::{
    app_helpers::{create_mocker_app_with_context, create_mocker_context},
    test_harness::initialize_workers,
    virtual_workers::{engine::tests::word_tokenizer, kv_publisher::tests::followed},
    EngineConfig, KvEventConfig, MockCase, UnitStats, VirtualWorker,
};

mod checkpoint;
mod pd;

/// Tokens of the answer to a `/generate` request.
const ANSWER: usize = 40;

/// A router over virtual workers in cache mode.
struct Fleet {
    workers: Vec<VirtualWorker>,
    app: Router,
    context: Arc<AppContext>,
    _prepare: PreparePoolRuntime,
}

/// A request as the fleet served it: by which unit, in the order of the workers and their
/// DP ranks, of how many prompt tokens as the unit counted them, reusing how many, and the
/// answer's ids.
struct Turn {
    unit: usize,
    prompt: u64,
    cached: u64,
    output: Vec<u32>,
}

impl Fleet {
    /// `workers` virtual workers that answer `fixture` with `engine`, behind a router that
    /// places requests with `agentic` by the KV events of their units, which it follows:
    /// each DP rank of a worker when the workers have several.
    async fn start(fixture: &str, workers: usize, engine: EngineConfig) -> Self {
        let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures");
        let case = MockCase::from_fixture(fixtures.join(fixture)).unwrap();
        Self::serve(case, workers, engine).await
    }

    /// As `start`, with workers that answer `case`, whose model they serve.
    async fn serve(case: MockCase, workers: usize, engine: EngineConfig) -> Self {
        let (mut started, mut urls) = (Vec::new(), Vec::new());
        for _ in 0..workers {
            let mut worker = VirtualWorker::new(case.clone()).with_engine(engine.clone());
            urls.push(worker.start().await.unwrap());
            started.push(worker);
        }
        let policy = PolicyConfig::Agentic {
            request_token_equivalent: 512,
            eviction_interval_secs: 0,
            max_tree_size: 1 << 20,
        };
        let config = RouterConfig::builder()
            .host("127.0.0.1")
            .port(30000)
            .policy(policy)
            .kv_events(true)
            .dp_aware(engine.dp_size > 1)
            .max_payload_size(64 << 20)
            .request_timeout_secs(30)
            .worker_startup_timeout_secs(5)
            .worker_startup_check_interval_secs(1)
            .max_concurrent_requests(64)
            .queue_timeout_secs(60)
            .disable_retries()
            .http_connection()
            .regular_mode(urls)
            .build_unchecked();
        let (context, prepare) = create_mocker_context(config.clone()).await;
        let units = workers * engine.dp_size;
        initialize_workers(&context, &config, units).await.unwrap();
        let router = RouterFactory::create_router(&context).await.unwrap();
        let router: Arc<dyn RouterTrait> = Arc::from(router);
        let fleet = Self {
            workers: started,
            app: create_mocker_app_with_context(router, context.clone()),
            context,
            _prepare: prepare,
        };
        // With every unit's stream exact, the router places by the units' events alone,
        // not by the prompts it routed to them.
        let exact =
            |source: &SourceStatus| source.last_seq.is_some() && source.trust == Trust::Exact;
        let all_exact =
            |sources: &[SourceStatus]| sources.len() == units && sources.iter().all(exact);
        fleet.router_sees(all_exact).await;
        fleet
    }

    async fn stop(mut self) {
        for worker in &mut self.workers {
            worker.stop().await;
        }
    }

    /// Each unit as the router names it, with what it served and holds.
    fn units(&self) -> Vec<(String, UnitStats)> {
        let mut units = Vec::new();
        for worker in &self.workers {
            let (url, stats) = (
                worker.url.clone().unwrap(),
                worker.engine().unwrap().stats(),
            );
            let ranked = stats.len() > 1;
            let name = |rank: usize| match ranked {
                true => format!("{url}@{rank}"),
                false => url.clone(),
            };
            units.extend(
                stats
                    .iter()
                    .enumerate()
                    .map(|(rank, unit)| (name(rank), *unit)),
            );
        }
        units
    }

    /// The router's view of every unit once `done` holds for it.
    async fn router_sees(&self, done: impl Fn(&[SourceStatus]) -> bool) -> Vec<SourceStatus> {
        let monitor = self.context.kv_event_monitor.as_ref().unwrap();
        let engines = self.workers.iter().map(|worker| worker.engine().unwrap());
        let publishers: Vec<_> = engines.flat_map(|engine| engine.publishers()).collect();
        followed(monitor, &publishers, done).await
    }

    /// The router's view once its index holds, of every unit, the blocks the unit holds.
    async fn indexed(&self) -> Vec<SourceStatus> {
        let held = self.units().into_iter();
        let held: HashMap<String, u64> = held
            .map(|(unit, stats)| (unit, stats.device_blocks as u64))
            .collect();
        let current =
            |source: &SourceStatus| source.indexed_blocks == held.get(&source.worker).copied();
        self.router_sees(|sources| sources.iter().all(current))
            .await
    }

    /// Sends a request through the router.
    async fn send(&self, endpoint: &str, body: Value) -> Turn {
        let before = self.units();
        let request = Request::builder()
            .method("POST")
            .uri(endpoint)
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_string()))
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
        let usage = usage.next_back();
        let answered: Value = serde_json::from_slice(&answered)
            .ok()
            .or(usage)
            .unwrap_or(Value::Null);
        assert_eq!(status, 200, "{answered}");
        self.turn(&before, &answered)
    }

    /// Waits until the router has registered the tokenizer the workers name for `model`,
    /// which it does after it registers a worker.
    async fn router_tokenizes(&self, model: &str) {
        let tokenizers = &self.context.tokenizer_registry;
        for _ in 0..1500 {
            if tokenizers.get_by_name(model).is_some() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("no tokenizer for {model}");
    }

    /// Sends a `/generate` request to a unit itself: one this router does not route.
    async fn send_to(&self, unit: usize, prompt: &[u32]) -> Turn {
        let before = self.units();
        let ranks = before.len() / self.workers.len();
        let mut body = generate(prompt);
        body["data_parallel_rank"] = json!(unit % ranks);
        let url = self.workers[unit / ranks].url.clone().unwrap();
        let request = reqwest::Client::new().post(format!("{url}/generate"));
        let answered = request.json(&body).send().await.unwrap();
        self.turn(&before, &answered.json().await.unwrap())
    }

    /// The request answered since `before`, by the one unit that served a request since.
    fn turn(&self, before: &[(String, UnitStats)], answered: &Value) -> Turn {
        let now = self.units();
        let served = |unit: &usize| now[*unit].1.requests > before[*unit].1.requests;
        let served: Vec<usize> = (0..now.len()).filter(served).collect();
        assert_eq!(served.len(), 1, "{served:?}");
        let cached = answered
            .pointer("/meta_info/cached_tokens")
            .or_else(|| answered.pointer("/usage/prompt_tokens_details/cached_tokens"));
        let prompt = answered
            .pointer("/meta_info/prompt_tokens")
            .or_else(|| answered.pointer("/usage/prompt_tokens"));
        Turn {
            unit: served[0],
            prompt: prompt
                .and_then(Value::as_u64)
                .expect("the unit counts the prompt"),
            cached: cached
                .and_then(Value::as_u64)
                .expect("the unit reports its reuse"),
            output: serde_json::from_value(answered["output_ids"].clone()).unwrap_or_default(),
        }
    }
}

fn generate(prompt: &[u32]) -> Value {
    json!({"input_ids": prompt, "sampling_params": {"max_new_tokens": ANSWER}})
}

/// `tokens` ids no other `part` has.
fn ids(part: u32, tokens: u32) -> Vec<u32> {
    (0..tokens).map(|i| part * 100_000 + i).collect()
}

/// The sum of the router's counter `name` over its series with every one of `labels`.
fn counter(metrics: &str, name: &str, labels: &[&str]) -> u64 {
    let of_name = |line: &&str| line.starts_with(name) && line[name.len()..].starts_with('{');
    let series = metrics.lines().filter(of_name);
    let labelled = series.filter(|line| labels.iter().all(|label| line.contains(label)));
    let value = |line: &str| line.rsplit(' ').next()?.parse::<u64>().ok();
    labelled.filter_map(value).sum()
}

/// What the router did, from its metrics: its `agentic` decisions without a hit and by a
/// hit, and the reuse it estimated on the units it chose against the reuse they reported.
fn decisions(metrics: &str) -> ((u64, u64), (u64, u64)) {
    let branch = |branch: &str| {
        let branch = format!(r#"branch="{branch}""#);
        let labels = [r#"policy="agentic""#, branch.as_str()];
        counter(metrics, "mesh_route_branch_total", &labels)
    };
    let tokens = |kind: &str| {
        let kind = format!(r#"kind="{kind}""#);
        counter(
            metrics,
            "mesh_route_cache_estimate_tokens_total",
            &[kind.as_str()],
        )
    };
    (
        (branch("miss"), branch("hit")),
        (tokens("estimated"), tokens("actual")),
    )
}

/// Sessions whose first turns the router spreads over four units, the DP ranks of two
/// workers. Once it has their events, each session's next turn goes back to the unit that
/// holds its prefix, which reports the reuse the model holds: the full blocks of the first
/// prompt and its answer. The router estimated exactly that.
#[tokio::test]
async fn a_session_is_routed_back_to_the_unit_that_holds_its_prefix() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let _local = metrics::set_default_local_recorder(&recorder);
    let engine = EngineConfig {
        dp_size: 2,
        kv_events: Some(KvEventConfig::default()),
        ..Default::default()
    };
    let fleet = Fleet::start("http_regular_generate.json", 2, engine).await;
    let mut sessions = Vec::new();
    for session in 1..=6 {
        let prompt = ids(session, 600);
        let first = fleet.send("/generate", generate(&prompt)).await;
        assert_eq!(first.cached, 0);
        sessions.push((prompt, first));
    }
    let sources = fleet.indexed().await;
    assert!(
        sources.iter().all(|source| source.trust == Trust::Exact),
        "{sources:?}"
    );
    for (session, (prompt, first)) in sessions.iter().enumerate() {
        // The 600 + 40 tokens of the first turn are 40 blocks of 16.
        let more = ids(50 + session as u32, 100);
        let next = [prompt.as_slice(), &first.output, &more].concat();
        let second = fleet.send("/generate", generate(&next)).await;
        assert_eq!(
            (second.unit, second.cached),
            (first.unit, 640),
            "session {session}"
        );
    }
    let metrics = recorder.handle().render();
    assert_eq!(
        decisions(&metrics),
        ((6, 6), (6 * 640, 6 * 640)),
        "{metrics}"
    );
    let reported = counter(
        &metrics,
        "mesh_route_cache_tokens_total",
        &[r#"kind="cached""#],
    );
    assert_eq!(reported, 6 * 640);
    fleet.stop().await;
}

/// A unit serves a turn of a session that this router did not route, and so holds more of
/// the session than the unit the router knows of. While the events of that turn are on
/// their way, the router places the session's next request on the unit it knows; once
/// they arrived, on the unit that holds the most. Without a delay it does so at once.
#[tokio::test]
async fn the_router_places_by_a_units_blocks_once_their_events_arrive() {
    // The delay is long against the two requests sent while the events are on their way,
    // which take milliseconds. On a host that stalls for seconds over them the events are
    // no longer on their way: the delayed case then says `SKIPPED` and checks nothing.
    for delay in [Duration::from_millis(3000), Duration::ZERO] {
        let recorder = PrometheusBuilder::new().build_recorder();
        let _local = metrics::set_default_local_recorder(&recorder);
        let kv_events = KvEventConfig {
            delay,
            ..Default::default()
        };
        let engine = EngineConfig {
            dp_size: 2,
            kv_events: Some(kv_events),
            ..Default::default()
        };
        let fleet = Fleet::start("http_regular_generate.json", 2, engine).await;
        let prompt = ids(1, 600);
        let first = fleet.send("/generate", generate(&prompt)).await;
        let sources = fleet.indexed().await;
        // The router sees every batch the delay after its change.
        let lags = sources.iter().filter_map(|source| source.lag_secs);
        let least = lags.fold(f64::INFINITY, f64::min);
        assert!(least >= delay.as_secs_f64(), "{sources:?}");

        // Another unit serves the session's next turn: 600 + 40 + 400 tokens and 40 of the
        // answer, 67 blocks, of which the first unit holds 40.
        let other = (first.unit + 1) % 4;
        let longer = [prompt.as_slice(), &first.output, &ids(2, 400)].concat();
        let planted_at = Instant::now();
        let planted = fleet.send_to(other, &longer).await;
        assert_eq!((planted.unit, planted.cached), (other, 0));
        if delay.is_zero() {
            fleet.indexed().await;
        }
        // The first 800 tokens of that turn: of their 49 blocks to reuse, the other unit
        // holds all and the first unit 40.
        let probe = fleet.send("/generate", generate(&longer[..800])).await;
        if delay.is_zero() {
            assert_eq!((probe.unit, probe.cached), (other, 784));
        } else {
            let took = planted_at.elapsed();
            if took >= delay {
                eprintln!("SKIPPED placement before the events arrive: the host took {took:?}");
                fleet.stop().await;
                continue;
            }
            assert_eq!((probe.unit, probe.cached), (first.unit, 640));
        }

        // Once the router knows what both units hold, the session's next turn goes to
        // the one that holds the turn before it whole: 1040 + 40 tokens, 67 blocks.
        fleet.indexed().await;
        let next = [longer.as_slice(), &planted.output, &ids(3, 100)].concat();
        let late = fleet.send("/generate", generate(&next)).await;
        assert_eq!((late.unit, late.cached), (other, 1072), "delay {delay:?}");
        // Either way the router's estimate was right for the unit it chose.
        let reused = probe.cached + late.cached;
        let metrics = recorder.handle().render();
        assert_eq!(decisions(&metrics), ((1, 2), (reused, reused)), "{metrics}");
        fleet.stop().await;
    }
}

/// `count` words of the test tokenizer, in an order of `from`'s own.
fn words(count: usize, from: usize) -> String {
    let word = |i: usize| ["a", "b", "c", "d", "e", "f", "g", "h", "i"][(from + i * 7 + i / 9) % 9];
    (0..count).map(word).collect::<Vec<_>>().join(" ")
}

/// A prompt sent as text. The router loads the tokenizer the workers report and encodes
/// the prompt with it, as the workers do, so its index matches what they hold.
#[tokio::test]
async fn a_text_prompt_is_placed_by_the_tokens_both_sides_encode() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let _local = metrics::set_default_local_recorder(&recorder);
    let engine = EngineConfig {
        output_tokens: 8,
        tokenizer: Some(word_tokenizer("routing")),
        kv_events: Some(KvEventConfig::default()),
        ..Default::default()
    };
    let fleet = Fleet::start("http_regular_completion.json", 3, engine).await;
    let model = "hf-internal-testing/llama-tokenizer";
    fleet.router_tokenizes(model).await;
    let completion = |prompt: &str| json!({"model": model, "prompt": prompt});
    let text = words(200, 0);
    let first = fleet.send("/v1/completions", completion(&text)).await;
    assert_eq!(first.cached, 0);
    fleet.indexed().await;
    // `<s>` and the 200 words fill 12 blocks of 16, which the longer prompt starts with.
    let longer = format!("{text} {}", words(100, 4));
    let second = fleet.send("/v1/completions", completion(&longer)).await;
    assert_eq!((second.unit, second.cached), (first.unit, 192));
    let metrics = recorder.handle().render();
    assert_eq!(decisions(&metrics), ((1, 1), (192, 192)), "{metrics}");
    fleet.stop().await;
}

/// Chat sessions. The router renders a chat with the template of the tokenizer the workers
/// name and encodes it, as the workers do with the router's own code, so a session's next
/// turn goes to the unit that holds the turn before it, and that unit reuses the blocks
/// the router counted on: those of the prompt it served, not of the answer it gave, since
/// the client goes on with an answer of its own words. A streamed turn reports its reuse
/// in the usage it asks for.
#[tokio::test]
async fn a_chat_session_is_placed_by_the_tokens_both_sides_render() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let _local = metrics::set_default_local_recorder(&recorder);
    let engine = EngineConfig {
        output_tokens: 8,
        tokenizer: Some(word_tokenizer("chat")),
        kv_events: Some(KvEventConfig::default()),
        ..Default::default()
    };
    let fleet = Fleet::start("http_regular_chat.json", 3, engine).await;
    let model = "hf-internal-testing/llama-tokenizer";
    fleet.router_tokenizes(model).await;
    let message = |role: &str, content: String| json!({"role": role, "content": content});
    let chat = |messages: &[Value]| json!({"model": model, "messages": messages});
    let mut sessions = Vec::new();
    for session in 0..4 {
        // `<s> user`, 200 words and `assistant`: 203 tokens.
        let asked = message("user", words(200, session));
        let alone = chat(std::slice::from_ref(&asked));
        let first = fleet.send("/v1/chat/completions", alone).await;
        assert_eq!(first.cached, 0, "session {session}");
        sessions.push((asked, first));
    }
    fleet.indexed().await;
    for (session, (asked, first)) in sessions.iter().enumerate() {
        // 20 words of an answer, `user`, 50 words and `assistant` more: 275 tokens, which
        // start with the 12 blocks of 16 the first prompt filled.
        let messages = [
            asked.clone(),
            message("assistant", words(20, session + 3)),
            message("user", words(50, session + 5)),
        ];
        let mut next = chat(&messages);
        if session % 2 == 1 {
            next["stream"] = json!(true);
            next["stream_options"] = json!({"include_usage": true});
        }
        let second = fleet.send("/v1/chat/completions", next).await;
        assert_eq!(
            (second.unit, second.cached),
            (first.unit, 192),
            "session {session}"
        );
    }
    let metrics = recorder.handle().render();
    assert_eq!(
        decisions(&metrics),
        ((4, 4), (4 * 192, 4 * 192)),
        "{metrics}"
    );
    let prompt = counter(
        &metrics,
        "mesh_route_cache_tokens_total",
        &[r#"kind="prompt""#],
    );
    assert_eq!(prompt, 4 * 203 + 4 * 275);
    fleet.stop().await;
}
