// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors

use std::{
    collections::{BTreeSet, VecDeque},
    sync::Arc,
};

use async_trait::async_trait;
use parking_lot::Mutex;
use rand::{rngs::StdRng, Rng, SeedableRng};

use super::*;
use crate::{
    config::PolicyConfig,
    core::{
        placement::{policy_apply::apply_policy, PlacementError, RequestDescriptor},
        BasicWorkerBuilder, WorkerLoadGuard, WorkerRegistry, WorkerType,
    },
    kv_index::PrefixMatchProvider,
    policies::{
        CacheAwarePolicy, PolicyFactory, PolicyRegistry, PowerOfTwoPolicy, RoundRobinPolicy,
        NO_HEALTHY_WORKERS,
    },
    routers::comm::header_utils::PARENT_SESSION_HEADER,
};

/// Prefill workers `http://p0:8000` onwards of model `m`.
fn prefill_workers(count: usize) -> Vec<Arc<dyn Worker>> {
    let worker = |i: usize| {
        BasicWorkerBuilder::new(format!("http://p{i}:8000"))
            .worker_type(WorkerType::Prefill {
                bootstrap_port: None,
            })
            .model_id("m")
            .build()
    };
    (0..count).map(|i| Arc::new(worker(i)) as _).collect()
}

fn session(id: &str) -> http::HeaderMap {
    let mut headers = http::HeaderMap::new();
    headers.insert("x-session-id", id.parse().unwrap());
    headers
}

/// A policy that picks the candidate it is told to and writes down what it hears,
/// each call with the requests the workers have counted as processed by then.
#[derive(Debug)]
struct Scripted {
    name: &'static str,
    pick: Option<usize>,
    heard: Mutex<Vec<String>>,
}

impl Scripted {
    fn new(name: &'static str, pick: Option<usize>) -> Arc<Self> {
        let heard = Mutex::default();
        Arc::new(Self { name, pick, heard })
    }

    fn hear(&self, call: &str, workers: &[Arc<dyn Worker>]) {
        let processed: usize = workers.iter().map(|w| w.processed_requests()).sum();
        self.heard.lock().push(format!("{call} at {processed}"));
    }

    fn heard(&self) -> Vec<String> {
        std::mem::take(&mut self.heard.lock())
    }

    fn decision(&self) -> (Option<usize>, RouteDecision) {
        let branch = self.pick.map_or(NO_HEALTHY_WORKERS, |_| "scripted");
        (self.pick, RouteDecision::branch(branch))
    }
}

#[async_trait]
impl LoadBalancingPolicy for Scripted {
    /// Commits as the real policies do: the worker counts the request.
    async fn select_with_decision(
        &self,
        workers: &[Arc<dyn Worker>],
        _info: &SelectWorkerInfo<'_>,
    ) -> (Option<usize>, RouteDecision) {
        self.hear("select", workers);
        if let Some(pick) = self.pick {
            workers[pick].increment_processed();
        }
        self.decision()
    }

    async fn evaluate(
        &self,
        workers: &[Arc<dyn Worker>],
        _info: &SelectWorkerInfo<'_>,
    ) -> (Option<usize>, RouteDecision) {
        self.hear("evaluate", workers);
        self.decision()
    }

    fn on_request_complete(&self, worker_url: &str, success: bool) {
        self.hear(&format!("complete {worker_url} {success}"), &[]);
    }

    fn on_dispatch(
        &self,
        pool: &'static str,
        _headers: Option<&http::HeaderMap>,
        worker: &Arc<dyn Worker>,
    ) {
        self.hear(&format!("dispatch {pool} {}", worker.url()), &[]);
    }

    fn on_dispatch_failed(&self, _headers: Option<&http::HeaderMap>, worker: &Arc<dyn Worker>) {
        self.hear(&format!("failed {}", worker.url()), &[]);
    }

    fn follow_selection(
        &self,
        workers: &[Arc<dyn Worker>],
        _info: &SelectWorkerInfo<'_>,
        selected: usize,
    ) {
        self.hear(&format!("follow {}", workers[selected].url()), workers);
    }

    fn follow_dispatch(
        &self,
        pool: &'static str,
        _headers: Option<&http::HeaderMap>,
        worker: &Arc<dyn Worker>,
    ) {
        self.hear(&format!("follow dispatch {pool} {}", worker.url()), &[]);
    }

    fn name(&self) -> &'static str {
        self.name
    }

    fn needs_request_text(&self) -> bool {
        self.name == "shadow"
    }

    fn needs_tokens(&self) -> bool {
        self.name == "shadow"
    }

    fn wants_tokens(&self) -> bool {
        self.name == "shadow"
    }

    fn update_loads(&self, loads: &HashMap<String, isize>) {
        self.hear(&format!("loads {}", loads.len()), &[]);
    }

    fn reset(&self) {
        self.hear("reset", &[]);
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// The shadow is asked before the live policy selects, hears where the request then
/// goes, and is never asked to select. The decision carries its pick.
#[tokio::test]
async fn the_shadow_is_asked_first_then_told_the_live_selection() {
    let workers = prefill_workers(3);
    let (live, shadow) = (
        Scripted::new("live", Some(0)),
        Scripted::new("shadow", Some(2)),
    );
    let policy = ShadowedPolicy::new(live.clone(), shadow.clone());
    let headers = session("s");
    let info = SelectWorkerInfo {
        headers: Some(&headers),
        ..Default::default()
    };

    for processed in 0..2 {
        let (selected, decision) = policy.select_with_decision(&workers, &info).await;
        assert_eq!((selected, decision.branch), (Some(0), "scripted"));
        let pick = decision.shadow.unwrap();
        assert_eq!((pick.policy, pick.chosen), ("shadow", Some(2)));
        assert_eq!(pick.branch, "scripted");
        assert_eq!(pick.outcome(selected), "other_target");
        assert_eq!(live.heard(), [format!("select at {processed}")]);
        // It saw the workers as the live policy found them, then as it left them.
        let heard = [
            format!("evaluate at {processed}"),
            format!("follow http://p0:8000 at {}", processed + 1),
        ];
        assert_eq!(shadow.heard(), heard);
    }

    // Every dispatch, failure and completion of the live policy's requests.
    policy.on_dispatch("prefill", Some(&headers), &workers[1]);
    policy.on_dispatch_failed(Some(&headers), &workers[1]);
    policy.on_request_complete(workers[1].url(), false);
    let live_heard = [
        "dispatch prefill http://p1:8000 at 0",
        "failed http://p1:8000 at 0",
        "complete http://p1:8000 false at 0",
    ];
    assert_eq!(live.heard(), live_heard);
    let shadow_heard = [
        "follow dispatch prefill http://p1:8000 at 0",
        "failed http://p1:8000 at 0",
        "complete http://p1:8000 false at 0",
    ];
    assert_eq!(shadow.heard(), shadow_heard);

    // A shadow that picks nothing, and one that agrees.
    for (chosen, outcome) in [(None, "no_pick"), (Some(0), "agreed")] {
        let policy = ShadowedPolicy::new(live.clone(), Scripted::new("shadow", chosen));
        let (selected, decision) = policy.select_with_decision(&workers, &info).await;
        let pick = decision.shadow.unwrap();
        assert_eq!(pick.outcome(selected), outcome);
        // Its branch is its own, not the live policy's.
        let branch = chosen.map_or(NO_HEALTHY_WORKERS, |_| "scripted");
        assert_eq!((decision.branch, pick.branch), ("scripted", branch));
    }
    // No live selection: nothing to follow, and nothing to agree with.
    let (none, shadow) = (
        Scripted::new("live", None),
        Scripted::new("shadow", Some(1)),
    );
    let policy = ShadowedPolicy::new(none, shadow.clone());
    let (selected, decision) = policy.select_with_decision(&workers, &info).await;
    assert_eq!((selected, decision.branch), (None, NO_HEALTHY_WORKERS));
    assert_eq!(decision.shadow.unwrap().outcome(selected), "other_target");
    assert_eq!(shadow.heard().len(), 1);
}

/// What the router asks of a pool's policy is answered for the live policy alone:
/// its name, what it needs of a request, what it downcasts to.
#[tokio::test]
async fn a_shadowed_policy_reports_itself_as_the_live_policy() {
    let (live, shadow) = (
        Scripted::new("live", Some(0)),
        Scripted::new("shadow", Some(1)),
    );
    let policy = ShadowedPolicy::new(live.clone(), shadow.clone());
    assert_eq!(policy.name(), "live");
    let asks = |policy: &dyn LoadBalancingPolicy| {
        [
            policy.needs_request_text(),
            policy.needs_tokens(),
            policy.wants_tokens(),
        ]
    };
    assert_eq!(asks(&policy), [false; 3]);
    assert_eq!(asks(shadow.as_ref()), [true; 3]);

    // Its own evaluation is the live policy's.
    let workers = prefill_workers(2);
    let (evaluated, _) = policy
        .evaluate(&workers, &SelectWorkerInfo::default())
        .await;
    assert_eq!(evaluated, Some(0));
    assert_eq!(live.heard(), ["evaluate at 0"]);
    assert!(shadow.heard().is_empty());

    // Loads and a reset reach both.
    policy.update_loads(&HashMap::from([("w".to_string(), 1)]));
    policy.reset();
    assert_eq!(live.heard(), ["loads 1 at 0", "reset at 0"]);
    assert_eq!(shadow.heard(), ["loads 1 at 0", "reset at 0"]);

    let live: Arc<dyn LoadBalancingPolicy> = Arc::new(CacheAwarePolicy::new());
    let policy = ShadowedPolicy::new(live, Arc::new(PowerOfTwoPolicy::new()));
    assert!(policy.as_any().is::<CacheAwarePolicy>());
}

/// The lines of `metric` in a render of the metrics, sorted.
fn series<'a>(rendered: &'a str, metric: &str) -> Vec<&'a str> {
    let mut lines: Vec<_> = rendered
        .lines()
        .filter(|line| line.starts_with(metric))
        .collect();
    lines.sort_unstable();
    lines
}

/// The placement layer counts each pick of the shadow against the live policy's, by
/// pool, and counts the selection itself as it does without a shadow.
#[tokio::test]
async fn the_placement_layer_counts_the_shadows_picks() {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _recorder = metrics::set_default_local_recorder(&recorder);
    let workers = prefill_workers(3);
    let descriptor = RequestDescriptor::default();
    let live = Scripted::new("live", Some(0));

    for (chosen, times) in [(Some(0), 3), (Some(2), 2), (None, 1)] {
        let policy = ShadowedPolicy::new(live.clone(), Scripted::new("shadow", chosen));
        for _ in 0..times {
            let placed = apply_policy(&workers, &policy, &descriptor, None).await;
            assert_eq!(placed.unwrap().worker.url(), "http://p0:8000");
        }
    }
    // Without a shadow nothing is counted, and without a live selection the request
    // fails as it does anyway.
    let placed = apply_policy(&workers, live.as_ref(), &descriptor, None).await;
    assert!(placed.is_ok());
    let none = ShadowedPolicy::new(
        Scripted::new("live", None),
        Scripted::new("shadow", Some(1)),
    );
    let placed = apply_policy(&workers, &none, &descriptor, None).await;
    assert_eq!(placed.unwrap_err(), PlacementError::PolicyReturnedNone);

    let rendered = handle.render();
    let counted = [
        r#"mesh_route_shadow_total{pool="prefill",outcome="agreed"} 3"#,
        r#"mesh_route_shadow_total{pool="prefill",outcome="no_pick"} 1"#,
        r#"mesh_route_shadow_total{pool="prefill",outcome="other_target"} 3"#,
    ];
    assert_eq!(series(&rendered, "mesh_route_shadow_total{"), counted);
    let selections = [
        r#"mesh_route_branch_total{pool="prefill",policy="live",branch="no_healthy_workers"} 1"#,
        r#"mesh_route_branch_total{pool="prefill",policy="live",branch="scripted"} 7"#,
    ];
    assert_eq!(series(&rendered, "mesh_route_branch_total{"), selections);

    // Among one candidate (one rank under idx2idx) a pick compares nothing: such a
    // selection is counted apart, whatever the shadow picked.
    for chosen in [Some(0), None] {
        let policy = ShadowedPolicy::new(live.clone(), Scripted::new("shadow", chosen));
        let placed = apply_policy(&workers[..1], &policy, &descriptor, None).await;
        assert!(placed.is_ok());
    }
    let rendered = handle.render();
    let single = r#"mesh_route_shadow_total{pool="prefill",outcome="single_candidate"} 2"#;
    let counted = [counted[0], counted[1], counted[2], single];
    assert_eq!(series(&rendered, "mesh_route_shadow_total{"), counted);
}

/// Nothing is prepared for a shadow alone: it is asked with the live policies' text
/// and tokens. Where they have none of what it routes by, or tokens encoded another
/// way, it is asked without, never with tokens that are not its own, and the
/// selection is counted.
#[tokio::test]
async fn a_shadow_without_an_input_it_routes_by_is_asked_without_and_counted() {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _recorder = metrics::set_default_local_recorder(&recorder);
    let workers = prefill_workers(3);
    let live = Scripted::new("live", Some(0));
    let tokens = [1u32, 2, 3];
    // What the shadow picked by, and the input it was asked without.
    let asked = |shadow: Arc<dyn LoadBalancingPolicy>, descriptor: RequestDescriptor<'static>| {
        let (live, workers) = (live.clone(), workers.clone());
        async move {
            let policy = ShadowedPolicy::new(live, shadow);
            let info = SelectWorkerInfo {
                request_text: descriptor.text,
                tokens: descriptor.tokens,
                shadow: descriptor.shadow,
                ..Default::default()
            };
            let (_, decision) = policy.select_with_decision(&workers, &info).await;
            let placed = apply_policy(&workers, &policy, &descriptor, None).await;
            assert!(placed.is_ok());
            let pick = decision.shadow.unwrap();
            (pick.branch, pick.without)
        }
    };
    let tokens: &'static [u32] = Box::leak(Box::new(tokens));
    let with_tokens = |other_encoding| RequestDescriptor {
        tokens: Some(tokens),
        shadow: ShadowInputs { other_encoding },
        ..Default::default()
    };
    let prefix_hash = || -> Arc<dyn LoadBalancingPolicy> {
        Arc::new(crate::policies::PrefixHashPolicy::with_defaults())
    };

    // `prefix_hash` routes by the tokens: the live policies', if encoded its way.
    let by_tokens = asked(prefix_hash(), with_tokens(false)).await;
    assert_eq!(by_tokens, ("fallback_least_load", None));
    let other = asked(prefix_hash(), with_tokens(true)).await;
    assert_eq!(other, ("no_tokens", Some("tokens")));
    let none = asked(prefix_hash(), RequestDescriptor::default()).await;
    assert_eq!(none, ("no_tokens", Some("tokens")));
    // `cache_aware` routes by the text, and without the KV event index asks for no
    // tokens.
    let cache_aware = || PolicyFactory::create_prefill_from_config(&config("cache_aware"));
    let (_, without) = asked(cache_aware(), with_tokens(false)).await;
    assert_eq!(without, Some("text"));
    let text = RequestDescriptor {
        text: Some("a prompt"),
        ..Default::default()
    };
    assert_eq!(asked(cache_aware(), text).await.1, None);
    // `round_robin` routes by nothing of the request.
    let round_robin = PolicyFactory::create_prefill_from_config(&config("round_robin"));
    let (_, without) = asked(round_robin, RequestDescriptor::default()).await;
    assert_eq!(without, None);

    let rendered = handle.render();
    let counted = [
        r#"mesh_route_shadow_unprepared_total{pool="prefill",input="text"} 1"#,
        r#"mesh_route_shadow_unprepared_total{pool="prefill",input="tokens"} 2"#,
    ];
    assert_eq!(
        series(&rendered, "mesh_route_shadow_unprepared_total{"),
        counted
    );
}

/// A round-robin shadow moves on once for each request the live policy places, and
/// not by being asked.
#[tokio::test]
async fn a_round_robin_shadow_takes_one_step_a_live_selection() {
    let workers = prefill_workers(3);
    let shadow = Arc::new(RoundRobinPolicy::new());
    let policy = ShadowedPolicy::new(Scripted::new("live", Some(0)), shadow.clone());
    let info = SelectWorkerInfo::default();

    let (mut picks, mut named) = (Vec::new(), None);
    for _ in 0..7 {
        let (_, decision) = policy.select_with_decision(&workers, &info).await;
        let pick = decision.shadow.unwrap().chosen;
        // Asked in between, it named this pick, and asking moved nothing.
        assert!(named.is_none() || named == pick);
        named = shadow.evaluate(&workers, &info).await.0;
        assert_eq!(shadow.evaluate(&workers, &info).await.0, named);
        picks.push(pick.unwrap());
    }
    // The first pick is of a set the shadow had no position for yet.
    let walk: Vec<usize> = (0..6).map(|i| (picks[1] + i) % 3).collect();
    assert_eq!(picks[1..], walk);
}

// ---- One fixed sequence of requests, with and without a shadow ----

/// Tokens in a block of [`Predictions`]; every prompt of the sequence is whole blocks.
const BLOCK: usize = 64;
/// Workers of the pool, and the load one request in flight adds to its worker.
const WORKERS: usize = 4;
const SESSIONS: usize = 12;
/// The sequence the tests run, and its length. With this seed four sessions end on a
/// request that failed once.
const SEED: u64 = 9;
const STEPS: usize = 600;

/// A stand-in for the KV event index that knows what the policies predicted and
/// nothing else: of a prompt, a worker holds the whole blocks the prompt shares with
/// one routed to it. The live and the shadow policy read the one index, as they do
/// the real one.
#[derive(Debug, Default)]
struct Predictions(Mutex<Vec<(String, Vec<u32>)>>);

impl PrefixMatchProvider for Predictions {
    fn match_workers(&self, tokens: &[u32], workers: &[Arc<dyn Worker>]) -> Vec<Option<u32>> {
        let routed = self.0.lock();
        let shared = |prompt: &[u32]| {
            tokens
                .iter()
                .zip(prompt)
                .take_while(|(a, b)| a == b)
                .count()
        };
        let held = |worker: &Arc<dyn Worker>| {
            let prompts = routed.iter().filter(|(url, _)| url == worker.url());
            let held = prompts.map(|(_, prompt)| shared(prompt)).max().unwrap_or(0);
            Some((held / BLOCK * BLOCK) as u32)
        };
        workers.iter().map(held).collect()
    }

    fn on_routed(&self, tokens: &[u32], worker: &dyn Worker) {
        let routed = (worker.url().to_string(), tokens.to_vec());
        self.0.lock().push(routed);
    }
}

/// The policy of a name, as the command line configures it, without eviction threads.
fn config(name: &str) -> PolicyConfig {
    match name {
        "dp_sticky" => PolicyConfig::dp_sticky(),
        "round_robin" => PolicyConfig::RoundRobin,
        "agentic" => PolicyConfig::Agentic {
            request_token_equivalent: 512,
            eviction_interval_secs: 0,
            max_tree_size: 1 << 26,
        },
        "cache_aware" => PolicyConfig::CacheAware {
            cache_threshold: 0.3,
            balance_abs_threshold: 6,
            balance_rel_threshold: 1.5,
            eviction_interval_secs: 0,
            max_tree_size: 1 << 26,
        },
        other => panic!("no test configuration for {other}"),
    }
}

/// A request as the router hands it to the placement layer.
struct Prompt {
    headers: http::HeaderMap,
    text: String,
    tokens: Vec<u32>,
}

impl Prompt {
    /// Turn `turn` of session `id`: each turn extends the one before by a sentence
    /// and two blocks of tokens. No two sessions share a prefix worth a hit. Sessions
    /// from 8 on name the session 8 below as their parent.
    fn of_session(id: usize, turn: usize) -> Self {
        let mut headers = session(&format!("s{id}"));
        if id >= 8 {
            let parent = format!("s{}", id - 8).parse().unwrap();
            headers.insert(PARENT_SESSION_HEADER, parent);
        }
        let turns = (0..=turn).map(|turn| format!("turn {turn} of session {id}. "));
        Self {
            headers,
            text: format!("{id:02}|{}", turns.collect::<String>()),
            tokens: Self::tokens(id + 1, 2 + 2 * turn),
        }
    }

    /// The `id`th request that belongs to no session.
    fn alone(id: usize) -> Self {
        Self {
            headers: http::HeaderMap::new(),
            text: format!("x{id:03}|a request of no session"),
            tokens: Self::tokens(1000 + id, 4),
        }
    }

    fn tokens(stream: usize, blocks: usize) -> Vec<u32> {
        let token = |position| ((stream << 16) | position) as u32;
        (0..blocks * BLOCK).map(token).collect()
    }

    fn info(&self) -> SelectWorkerInfo<'_> {
        SelectWorkerInfo {
            headers: Some(&self.headers),
            request_text: Some(&self.text),
            tokens: Some(&self.tokens),
            ..Default::default()
        }
    }

    /// The same request without its tokens, which only a text tree can place.
    fn text_info(&self) -> SelectWorkerInfo<'_> {
        SelectWorkerInfo {
            tokens: None,
            ..self.info()
        }
    }
}

/// One step of the sequence.
#[derive(Debug, Clone, Copy)]
enum Step {
    /// The next turn of a session, or a request of none. With `fails`, the worker it
    /// is first sent to answers with a server error and the router tries again.
    Request { session: Option<usize>, fails: bool },
    /// The oldest request in flight ends.
    Finish,
    /// A worker leaves the pool, or comes back. It is either unavailable for a while,
    /// or `removed` from the router and registered again.
    Health {
        worker: usize,
        healthy: bool,
        removed: bool,
    },
}

/// `count` steps drawn from `seed`: mostly session turns, about one request in twelve
/// failing once, requests ending, and a worker away about a tenth of the time.
fn steps(seed: u64, count: usize) -> Vec<Step> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut away = None;
    let mut steps = Vec::new();
    for _ in 0..count {
        let step = match rng.random_range(0..100) {
            0..55 => Step::Request {
                session: Some(rng.random_range(0..SESSIONS)),
                fails: rng.random_ratio(1, 12),
            },
            55..62 => Step::Request {
                session: None,
                fails: false,
            },
            62..96 => Step::Finish,
            _ => {
                let healthy = away.is_some();
                let (worker, removed) = away
                    .take()
                    .unwrap_or_else(|| (rng.random_range(0..WORKERS), rng.random_bool(0.5)));
                if !healthy {
                    away = Some((worker, removed));
                }
                Step::Health {
                    worker,
                    healthy,
                    removed,
                }
            }
        };
        steps.push(step);
    }
    steps
}

/// The prefill pool of a PD router, driven as the router drives it: the placement
/// layer selects, the request is charged and dispatched, fails or ends.
struct Pool {
    workers: Vec<Arc<dyn Worker>>,
    registered: WorkerRegistry,
    registry: PolicyRegistry,
    /// The pool's policy, as the registry hands it out.
    policy: Arc<dyn LoadBalancingPolicy>,
    shadow: Option<Arc<dyn LoadBalancingPolicy>>,
    predictions: Arc<Predictions>,
    in_flight: VecDeque<(String, Vec<WorkerLoadGuard>)>,
    /// The turn each session is at, and how many requests of no session there were.
    turns: Vec<usize>,
    alone: usize,
    /// Every selection: the worker and the prompt tokens charged to it.
    picks: Vec<(String, usize)>,
    /// The workers each session's latest turn was sent to, in order: one, or two
    /// after a retry. Those of them not removed from the router since, whose trees
    /// still hold it. And every worker a turn of the session was ever sent to.
    latest: Vec<Vec<String>>,
    holding: Vec<BTreeSet<String>>,
    seen: Vec<BTreeSet<String>>,
}

impl Pool {
    /// A pool whose policy is `live`, with `shadow` beside it if named, both built and
    /// kept by the registry as at router start, with [`Predictions`] as the KV event
    /// index if `index`.
    ///
    /// Worker `i` carries `i` requests and `i + 1` prefill tokens for good, and a
    /// request in flight counts [`WORKERS`] times: with prompts and hits in whole
    /// blocks no two workers ever have the same load or the same `agentic` cost, so
    /// no live selection is left to a random tie-break.
    fn new(live: &str, shadow: Option<&str>, index: bool) -> Self {
        let workers = prefill_workers(WORKERS);
        let registered = WorkerRegistry::new();
        for (i, worker) in workers.iter().enumerate() {
            (0..i).for_each(|_| worker.increment_load());
            worker.charge_prefill_tokens(i + 1);
            registered.register(worker.clone());
        }
        let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let predictions = Arc::new(Predictions::default());
        if index {
            registry.set_kv_events(predictions.clone());
        }
        let live = PolicyFactory::create_prefill_from_config(&config(live));
        let shadow = shadow.map(|name| PolicyFactory::create_prefill_from_config(&config(name)));
        match &shadow {
            Some(shadow) => registry.set_prefill_policy_with_shadow(live, shadow.clone()),
            None => registry.set_prefill_policy(live),
        }
        registry.init_pd_cache_aware_policies(&registered);
        Self {
            workers,
            registered,
            policy: registry.get_prefill_policy(),
            registry,
            shadow,
            predictions,
            in_flight: VecDeque::new(),
            turns: vec![0; SESSIONS],
            alone: 0,
            picks: Vec::new(),
            latest: vec![Vec::new(); SESSIONS],
            holding: vec![BTreeSet::new(); SESSIONS],
            seen: vec![BTreeSet::new(); SESSIONS],
        }
    }

    async fn run(&mut self, steps: &[Step]) {
        for step in steps {
            match *step {
                Step::Request { session, fails } => self.request(session, fails).await,
                Step::Finish => self.finish(),
                Step::Health {
                    worker,
                    healthy,
                    removed,
                } => self.health(worker, healthy, removed),
            }
        }
    }

    /// A worker leaves or comes back. One the router removes is forgotten by the
    /// policies' trees, and seeded again when it registers anew.
    fn health(&mut self, worker: usize, healthy: bool, removed: bool) {
        let url = self.workers[worker].url().to_string();
        self.workers[worker].set_healthy(healthy);
        match (removed, healthy) {
            (true, false) => {
                self.registry.remove_worker_from_trees("m", &url);
                self.holding.iter_mut().for_each(|workers| {
                    workers.remove(&url);
                });
            }
            (true, true) => self.registry.init_pd_cache_aware_policies(&self.registered),
            (false, _) => {}
        }
    }

    /// Places, charges and dispatches a request, again after a failure.
    async fn request(&mut self, session: Option<usize>, mut fails: bool) {
        // No more than eight in flight.
        if self.in_flight.len() >= 8 {
            self.finish();
        }
        let prompt = match session {
            Some(id) => {
                self.turns[id] += 1;
                self.latest[id].clear();
                self.holding[id].clear();
                Prompt::of_session(id, self.turns[id] - 1)
            }
            None => {
                self.alone += 1;
                Prompt::alone(self.alone)
            }
        };
        loop {
            let (worker, charged) = self.place(&prompt).await;
            let load = self.dispatch(&prompt, &worker, charged);
            let url = worker.url().to_string();
            if let Some(id) = session {
                self.latest[id].push(url.clone());
                self.holding[id].insert(url.clone());
                self.seen[id].insert(url.clone());
            }
            if !fails {
                self.in_flight.push_back((url, load));
                return;
            }
            self.policy
                .on_dispatch_failed(Some(&prompt.headers), &worker);
            drop(load);
            self.policy.on_request_complete(&url, false);
            fails = false;
        }
    }

    /// Charges the request to `worker` and reports its dispatch, as the router does
    /// once the plan is made.
    fn dispatch(
        &self,
        prompt: &Prompt,
        worker: &Arc<dyn Worker>,
        charged: usize,
    ) -> Vec<WorkerLoadGuard> {
        let request = WorkerLoadGuard::new(worker.clone(), None).with_prefill_tokens(charged);
        let more = (1..WORKERS).map(|_| WorkerLoadGuard::new(worker.clone(), None));
        let load = std::iter::once(request).chain(more).collect();
        self.policy
            .on_dispatch("prefill", Some(&prompt.headers), worker);
        load
    }

    /// One selection among the available workers, as the planner makes it: the
    /// worker, and the prompt tokens to charge it.
    async fn place(&mut self, prompt: &Prompt) -> (Arc<dyn Worker>, usize) {
        let available = |worker: &&Arc<dyn Worker>| worker.is_available();
        let candidates: Vec<_> = self.workers.iter().filter(available).cloned().collect();
        let descriptor = RequestDescriptor {
            model_id: Some("m"),
            text: Some(&prompt.text),
            tokens: Some(&prompt.tokens[..]),
            headers: Some(&prompt.headers),
            stream: true,
            ..Default::default()
        };
        let placed = apply_policy(&candidates, self.policy.as_ref(), &descriptor, None).await;
        let placed = placed.unwrap();
        let charged = placed.prefill_tokens.unwrap_or(prompt.tokens.len());
        self.picks.push((placed.worker.url().to_string(), charged));
        (placed.worker, charged)
    }

    fn finish(&mut self) {
        if let Some((url, load)) = self.in_flight.pop_front() {
            drop(load);
            self.policy.on_request_complete(&url, true);
        }
    }

    /// Each worker's requests, prefill tokens and processed count.
    fn loads(&self) -> Vec<(usize, usize, usize)> {
        let load = |w: &Arc<dyn Worker>| (w.load(), w.prefill_tokens(), w.processed_requests());
        self.workers.iter().map(load).collect()
    }

    /// Every worker back and nothing in flight, as the sequence's end state is probed.
    fn settle(&mut self) {
        while !self.in_flight.is_empty() {
            self.finish();
        }
        self.workers.iter().for_each(|w| w.set_healthy(true));
        self.registry.init_pd_cache_aware_policies(&self.registered);
    }
}

/// What a run left behind for the live side to read.
#[derive(Debug, PartialEq)]
struct Outcome {
    picks: Vec<(String, usize)>,
    loads: Vec<(usize, usize, usize)>,
    predicted: Vec<(String, Vec<u32>)>,
    /// Every metric but the shadow's own.
    metrics: Vec<String>,
}

/// Runs the sequence through a pool, and returns it with what it left and how often
/// the shadow agreed, picked another worker, or none.
async fn run(live: &str, shadow: Option<&str>, index: bool) -> (Pool, Outcome, [u64; 3]) {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _recorder = metrics::set_default_local_recorder(&recorder);
    let mut pool = Pool::new(live, shadow, index);
    pool.run(&steps(SEED, STEPS)).await;

    let rendered = handle.render();
    let shadow_metric = |line: &&str| line.contains("mesh_route_shadow_");
    let live = rendered
        .lines()
        .filter(|line| !line.is_empty() && !shadow_metric(line));
    let mut metrics: Vec<String> = live.map(str::to_string).collect();
    metrics.sort_unstable();
    let count = |outcome: &str| {
        let series = format!(r#"mesh_route_shadow_total{{pool="prefill",outcome="{outcome}"}} "#);
        let line = rendered.lines().find(|line| line.starts_with(&series));
        line.map_or(0, |line| line[series.len()..].parse().unwrap())
    };
    let outcome = Outcome {
        picks: pool.picks.clone(),
        loads: pool.loads(),
        predicted: pool.predictions.0.lock().clone(),
        metrics,
    };
    let shadowed = ["agreed", "other_target", "no_pick"].map(count);
    (pool, outcome, shadowed)
}

/// The live policies that never leave a selection to chance here, each beside a
/// shadow of another kind, and whether they read the KV event index. `agentic`
/// selects by the index: by its text tree alone its costs would tie.
const PAIRS: [(&str, &str, bool); 5] = [
    ("dp_sticky", "agentic", false),
    ("agentic", "dp_sticky", true),
    ("cache_aware", "round_robin", false),
    ("agentic", "cache_aware", true),
    ("cache_aware", "agentic", true),
];

/// With one sequence of requests, sessions among them, a
/// request in twelve failing once and a worker leaving now and then, the live policy
/// picks the same workers and leaves the same loads, predictions and metrics whether
/// or not a shadow policy is asked beside it.
#[tokio::test]
async fn the_live_policy_picks_alike_with_and_without_a_shadow() {
    for (live, shadow, index) in PAIRS {
        let pair = format!("{live} with {shadow}");
        let (_, alone, unasked) = run(live, None, index).await;
        // The live policy answers the sequence alike twice: nothing is left to chance.
        assert_eq!(run(live, None, index).await.1, alone, "{live}");
        assert_eq!(unasked, [0; 3]);
        let failing = |step: &&Step| matches!(step, Step::Request { fails: true, .. });
        let failures = steps(SEED, STEPS).iter().filter(failing).count();
        assert!(alone.picks.len() >= 300 && failures >= 10, "{pair}");
        let used: BTreeSet<_> = alone.picks.iter().map(|(url, _)| url).collect();
        assert_eq!(used.len(), WORKERS, "{pair}");

        let (_, shadowed, [agreed, other, none]) = run(live, Some(shadow), index).await;
        assert_eq!(shadowed.picks, alone.picks, "{pair}");
        assert_eq!(shadowed.loads, alone.loads, "{pair}");
        assert_eq!(shadowed.predicted, alone.predicted, "{pair}");
        assert_eq!(shadowed.metrics, alone.metrics, "{pair}");
        // The shadow was asked beside every selection, and did not just nod.
        assert_eq!(
            (agreed + other + none) as usize,
            alone.picks.len(),
            "{pair}"
        );
        assert!(
            agreed > 0 && other > 0 && none == 0,
            "{pair}: {agreed} {other} {none}"
        );
    }
}

/// The shadow's state follows the real placement, and never its own picks: after the
/// sequence, in which the shadow would often have picked another worker,
/// - a session table holds every session on the worker its last request was sent to;
/// - a text tree knows each session's latest prompt whole on the workers it was sent
///   to, and on no other;
/// - a round-robin position is one step further after one more request.
#[tokio::test]
async fn the_shadows_state_follows_the_live_placement() {
    // Whom the shadow would pick among all workers, and by which branch.
    async fn asked(pool: &Pool, info: &SelectWorkerInfo<'_>) -> (Option<usize>, &'static str) {
        let shadow = pool.shadow.as_ref().unwrap();
        let (picked, decision) = shadow.evaluate(&pool.workers, info).await;
        (picked, decision.branch)
    }
    // The sessions the sequence reached.
    fn sessions(pool: &Pool) -> Vec<usize> {
        let reached = |id: &usize| pool.turns[*id] > 0;
        (0..SESSIONS).filter(reached).collect()
    }

    let (mut pool, _, [_, other, _]) = run("agentic", Some("dp_sticky"), true).await;
    pool.settle();
    assert!(other > 0);
    // The live policy moved sessions about, so there was something to follow.
    assert!(pool.seen.iter().any(|workers| workers.len() > 2));
    for id in sessions(&pool) {
        let next = Prompt::of_session(id, pool.turns[id]);
        let sent = pool.latest[id].last().unwrap();
        // Asked about the other workers alone, the shadow would place the session
        // again. That binds nothing: among all, the session is where it was sent.
        let elsewhere = |worker: &&Arc<dyn Worker>| worker.url() != sent;
        let others: Vec<_> = pool.workers.iter().filter(elsewhere).cloned().collect();
        let shadow = pool.shadow.as_ref().unwrap();
        let (again, decision) = shadow.evaluate(&others, &next.info()).await;
        assert!(again.is_some() && decision.branch == "rebind", "s{id}");
        let sent = pool.workers.iter().position(|w| w.url() == sent);
        assert_eq!(asked(&pool, &next.info()).await, (sent, "hit"), "s{id}");
    }

    let (mut retried, mut forgotten) = (0, 0);
    for (live, shadow, index) in [PAIRS[0], PAIRS[3]] {
        let (mut pool, _, [_, other, _]) = run(live, Some(shadow), index).await;
        pool.settle();
        assert!(other > 0);
        let policy = pool.shadow.clone().unwrap();
        for id in sessions(&pool) {
            let latest = Prompt::of_session(id, pool.turns[id] - 1);
            let sent: BTreeSet<_> = pool.latest[id].iter().collect();
            retried += usize::from(pool.holding[id].len() > 1);
            forgotten += usize::from(pool.holding[id].len() < sent.len());
            for worker in &pool.workers {
                // Asked about this worker alone, by the text alone: does its tree hold
                // the whole prompt there?
                let alone = std::slice::from_ref(worker);
                let (_, decision) = policy.evaluate(alone, &latest.text_info()).await;
                let whole = match policy.name() {
                    "agentic" => decision.prefill_tokens == Some(0),
                    _ => decision.match_ratio == Some(1.0),
                };
                let sent = pool.holding[id].contains(worker.url());
                assert_eq!(
                    whole,
                    sent,
                    "{} of s{id} on {}",
                    policy.name(),
                    worker.url()
                );
            }
        }
    }
    // Among them were prompts two workers hold, and prompts a removed worker held.
    assert!(retried > 0 && forgotten > 0, "{retried} {forgotten}");

    let (mut pool, _, _) = run("cache_aware", Some("round_robin"), false).await;
    pool.settle();
    let turn = Prompt::alone(0);
    let before = asked(&pool, &turn.info()).await.0.unwrap();
    assert_eq!(asked(&pool, &turn.info()).await.0, Some(before));
    pool.request(None, false).await;
    let after = asked(&pool, &turn.info()).await.0;
    assert_eq!(after, Some((before + 1) % WORKERS));
}

/// A shadow whose pick differs changes no load, no binding and no counter of the live
/// side. Two requests of one session, the second while the first is in flight:
/// `dp_sticky` keeps the session where it is, `agentic` would rather not queue.
#[tokio::test]
async fn a_shadow_that_would_pick_another_worker_changes_nothing_of_the_live_side() {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _recorder = metrics::set_default_local_recorder(&recorder);
    let url = |worker: usize| format!("http://p{worker}:8000");
    let (second, third) = (Prompt::of_session(0, 1), Prompt::of_session(0, 2));

    // dp_sticky live, agentic (by its text tree) shadow.
    let mut pool = Pool::new("dp_sticky", Some("agentic"), false);
    pool.request(Some(0), false).await;
    let before = pool.loads();
    let (worker, charged) = pool.place(&second).await;
    // The session stays on worker 0, charged what its prompt grew by, and nothing
    // moved on any worker: no load, no prefill tokens, no processed count.
    assert_eq!((worker.url(), charged), (url(0).as_str(), 2 * BLOCK));
    assert_eq!(pool.loads(), before);
    // The live table holds the session there, and recorded this prompt once.
    let (bound, decision) = pool.policy.evaluate(&pool.workers, &third.info()).await;
    assert_eq!((bound, decision.branch), (Some(0), "hit"));
    assert_eq!(decision.prefill_tokens, Some(2 * BLOCK));
    // The shadow's tree learned the prompt where it went, not where it would have
    // sent it: asked about one worker alone, only worker 0 has nothing left to prefill.
    let shadow = pool.shadow.clone().unwrap();
    for (worker, whole) in [(0, true), (1, false)] {
        let alone = std::slice::from_ref(&pool.workers[worker]);
        let (_, decision) = shadow.evaluate(alone, &second.text_info()).await;
        assert_eq!(decision.prefill_tokens == Some(0), whole, "worker {worker}");
    }

    // agentic (by the index) live, dp_sticky shadow: the other way round.
    let mut pool = Pool::new("agentic", Some("dp_sticky"), true);
    pool.request(Some(0), false).await;
    let before = pool.loads();
    let (worker, charged) = pool.place(&second).await;
    // The session moves to worker 1, its whole prompt to prefill; the live policy
    // counted the request there, and that is all that changed.
    assert_eq!((worker.url(), charged), (url(1).as_str(), 4 * BLOCK));
    let mut counted = before;
    counted[1].2 += 1;
    assert_eq!(pool.loads(), counted);
    // Each prompt is predicted once, on the worker the live policy selected.
    let predicted: Vec<_> = pool
        .predictions
        .0
        .lock()
        .iter()
        .map(|(url, tokens)| (url.clone(), tokens.len()))
        .collect();
    assert_eq!(predicted, [(url(0), 2 * BLOCK), (url(1), 4 * BLOCK)]);
    // The shadow's table follows the session there.
    let shadow = pool.shadow.clone().unwrap();
    let (bound, decision) = shadow.evaluate(&pool.workers, &third.info()).await;
    assert_eq!((bound, decision.branch), (Some(1), "hit"));

    // Both shadows agreed on the first request and not on the second, and nothing
    // else was counted for them: no branch, no worker change.
    let rendered = handle.render();
    let shadow_picks = [
        r#"mesh_route_shadow_total{pool="prefill",outcome="agreed"} 2"#,
        r#"mesh_route_shadow_total{pool="prefill",outcome="other_target"} 2"#,
    ];
    assert_eq!(series(&rendered, "mesh_route_shadow_total{"), shadow_picks);
    let branches = [
        r#"mesh_route_branch_total{pool="prefill",policy="agentic",branch="miss"} 1"#,
        r#"mesh_route_branch_total{pool="prefill",policy="agentic",branch="relocate"} 1"#,
        r#"mesh_route_branch_total{pool="prefill",policy="dp_sticky",branch="hit"} 1"#,
        r#"mesh_route_branch_total{pool="prefill",policy="dp_sticky",branch="new"} 1"#,
    ];
    assert_eq!(series(&rendered, "mesh_route_branch_total{"), branches);
    assert!(series(&rendered, "mesh_session_worker_change_total{").is_empty());
}

/// While a request's decisions are recorded, the live policy is given a sink for the
/// candidates it weighed. The shadow then weighs into a sink of its own, and the pick
/// carries each policy's cost of the worker it chose; whom either picks is the same
/// with the sinks as without.
#[tokio::test]
async fn a_recorded_selection_carries_each_policys_cost_of_its_pick() {
    // The first two turns of a session through a pool, the second while the first is
    // in flight: what the live policy selected, the shadow's pick, and the candidates
    // the live policy left in its sink.
    async fn turns(live: &str, shadow: &str, index: bool, recorded: bool) -> Vec<Selected> {
        let mut pool = Pool::new(live, Some(shadow), index);
        let sink = CandidateSink::default();
        let mut selections = Vec::new();
        let mut in_flight = Vec::new();
        for turn in 0..2 {
            let prompt = Prompt::of_session(0, turn);
            let info = SelectWorkerInfo {
                candidates: recorded.then_some(&sink),
                ..prompt.info()
            };
            let (selected, decision) = pool.policy.select_with_decision(&pool.workers, &info).await;
            let worker = pool.workers[selected.unwrap()].clone();
            let charged = decision.prefill_tokens.unwrap();
            in_flight.push(pool.dispatch(&prompt, &worker, charged));
            let weighed = sink.take().into_iter().map(|candidate| candidate.cost);
            selections.push((selected, decision.shadow.unwrap(), weighed.collect()));
        }
        pool.settle();
        selections
    }
    type Selected = (Option<usize>, ShadowPick, Vec<Option<f64>>);
    let pick = |policy, branch, chosen, cost_live, cost_shadow| ShadowPick {
        policy,
        chosen: Some(chosen),
        branch,
        cost_live,
        cost_shadow,
        without: None,
    };

    // `dp_sticky` places the new session by prefill load (worker `i` carries `i + 1`
    // tokens and `i` requests of 512), and weighs no one for the turn that stays.
    // `agentic` adds the 128 tokens to prefill; for the second turn it would leave
    // worker 0, which is busy with the first, for worker 1: 2 + 512 + 256.
    let by_load = vec![Some(1.0), Some(514.0), Some(1027.0), Some(1540.0)];
    let recorded = turns("dp_sticky", "agentic", false, true).await;
    let first = pick("agentic", "text_miss", 0, Some(1.0), Some(129.0));
    let second = pick("agentic", "text_relocate", 1, None, Some(770.0));
    assert_eq!(recorded[0], (Some(0), first, by_load));
    assert_eq!(recorded[1], (Some(0), second, vec![]));

    // The other way round: `agentic` moves the session to worker 1, where
    // `dp_sticky` holds it on worker 0 and weighs no one.
    let by_cost = |prompt: f64| (0..4).map(move |i| Some(513.0 * i as f64 + 1.0 + prompt));
    let recorded = turns("agentic", "dp_sticky", true, true).await;
    let first = pick("dp_sticky", "new", 0, Some(129.0), Some(1.0));
    assert_eq!(recorded[0], (Some(0), first, by_cost(128.0).collect()));
    let second = pick("dp_sticky", "hit", 0, Some(770.0), None);
    // Worker 0 holds the first turn's two blocks, and is busy prefilling them.
    let mut costs: Vec<_> = by_cost(256.0).collect();
    costs[0] = Some(1.0 + 128.0 + 4.0 * 512.0 + 128.0);
    assert_eq!(recorded[1], (Some(1), second, costs));

    // Unrecorded, the same picks, and no cost: no policy weighed candidates.
    for (live, shadow, index) in [
        ("dp_sticky", "agentic", false),
        ("agentic", "dp_sticky", true),
    ] {
        let recorded = turns(live, shadow, index, true).await;
        let unrecorded = turns(live, shadow, index, false).await;
        for (recorded, unrecorded) in recorded.iter().zip(&unrecorded) {
            let (selected, shadow, _) = recorded;
            let plain = ShadowPick {
                cost_live: None,
                cost_shadow: None,
                ..*shadow
            };
            assert_eq!(*unrecorded, (*selected, plain, vec![]), "{live}");
        }
    }
}

/// `dp_sticky` places a session whose request failed among the other workers, and
/// weighs those alone: the costs of both picks are the picked workers', found by the
/// worker and not by its place among the ones weighed.
#[tokio::test]
async fn the_costs_are_the_picked_workers_when_a_policy_weighs_a_part_of_the_pool() {
    let dp_sticky = || PolicyFactory::create_prefill_from_config(&PolicyConfig::dp_sticky());
    let policy = ShadowedPolicy::new(dp_sticky(), dp_sticky());
    // Prefill loads 0, 3 and 7: the cost `dp_sticky` places a prefill session by.
    let workers = prefill_workers(3);
    workers[1].charge_prefill_tokens(3);
    workers[2].charge_prefill_tokens(7);
    let headers = session("s");
    let sink = CandidateSink::default();
    let info = SelectWorkerInfo {
        headers: Some(&headers),
        candidates: Some(&sink),
        ..Default::default()
    };
    let (selected, decision) = policy.select_with_decision(&workers, &info).await;
    let shadow = decision.shadow.unwrap();
    assert_eq!((selected, shadow.chosen), (Some(0), Some(0)));
    assert_eq!(
        (shadow.cost_live, shadow.cost_shadow),
        (Some(0.0), Some(0.0))
    );

    // The request fails on worker 0: both tables place the retry among workers 1 and
    // 2, where worker 1 is the first of the two weighed and the second of the pool.
    policy.on_dispatch_failed(Some(&headers), &workers[0]);
    sink.take();
    let (selected, decision) = policy.select_with_decision(&workers, &info).await;
    let shadow = decision.shadow.unwrap();
    assert_eq!((selected, shadow.chosen), (Some(1), Some(1)));
    assert_eq!(
        (shadow.cost_live, shadow.cost_shadow),
        (Some(3.0), Some(3.0))
    );
    let weighed: Vec<_> = sink.take_among(&workers).iter().map(|c| c.index).collect();
    assert_eq!(weighed, [1, 2]);
}
