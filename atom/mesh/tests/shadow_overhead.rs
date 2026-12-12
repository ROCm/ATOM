// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! What a shadow policy costs a prefill selection, in time and in allocations.
//!
//! ```text
//! cargo test --release --test shadow_overhead -- --ignored --nocapture --test-threads=1
//! ```
//!
//! `bench_selection_with_and_without_a_shadow` selects through the placement layer
//! (`apply_policy`), as the planner does, among 8, 64 and 512 prefill candidates
//! (`SHADOW_BENCH_CANDIDATES`). For each pair of a live and a shadow policy it runs the
//! same requests without and with the shadow, one run after the other and in turn
//! (`SHADOW_BENCH_ROUNDS` pairs of runs, 7), and prints the medians over the rounds
//! with their spread: the two runs' times, and what the shadow adds within a round.
//! This binary counts allocations with an allocator of its own, which is why the
//! bench lives here and not among the library's tests.

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    sync::Arc,
    time::{Duration, Instant},
};

use mesh::{
    config::PolicyConfig,
    core::{
        placement::{policy_apply::apply_policy, RequestDescriptor},
        BasicWorkerBuilder, Worker, WorkerRegistry, WorkerType,
    },
    policies::{LoadBalancingPolicy, PolicyFactory, PolicyRegistry},
};

thread_local! {
    static ALLOCATIONS: Cell<u64> = const { Cell::new(0) };
}

/// The system allocator, counting the allocations of each thread.
struct Counting;

fn count() {
    let _ = ALLOCATIONS.try_with(|count| count.set(count.get() + 1));
}

// SAFETY: every call is the system allocator's, beside a thread-local count.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count();
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count();
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn allocations() -> u64 {
    ALLOCATIONS.with(Cell::get)
}

const SESSIONS: usize = 256;
const TURNS: usize = 8;

/// A request as the router hands it to the placement layer.
struct Request {
    headers: http::HeaderMap,
    text: String,
    tokens: Vec<u32>,
}

fn session(id: usize) -> http::HeaderMap {
    let mut headers = http::HeaderMap::new();
    headers.insert("x-session-id", format!("s{id}").parse().unwrap());
    headers
}

/// Turn `turn` of session `id`: 4 KiB of text and 1,024 tokens, and half as much
/// again each turn. Sessions share no prefix.
fn request(id: usize, turn: usize) -> Request {
    let sentence = format!("session {id:04} says something of about forty bytes. ");
    let bytes = 4096 + 2048 * turn;
    let tokens = (0..bytes / 4).map(|position| ((id << 16) | position) as u32);
    Request {
        headers: session(id),
        text: sentence.repeat(bytes / sentence.len()),
        tokens: tokens.collect(),
    }
}

/// `count` prefill workers with loads that differ, and none in flight.
fn workers(count: usize) -> Vec<Arc<dyn Worker>> {
    let worker = |i: usize| {
        let worker = BasicWorkerBuilder::new(format!("http://10.0.{}.{}:8000", i / 250, i % 250))
            .worker_type(WorkerType::Prefill {
                bootstrap_port: None,
            })
            .model_id("m")
            .build();
        (0..i % 5).for_each(|_| worker.increment_load());
        worker.charge_prefill_tokens(i * 131 % 2048);
        Arc::new(worker) as Arc<dyn Worker>
    };
    (0..count).map(worker).collect()
}

/// The policy of a name with the command line's defaults, without eviction threads.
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
            balance_abs_threshold: 64,
            balance_rel_threshold: 1.5,
            eviction_interval_secs: 0,
            max_tree_size: 1 << 26,
        },
        other => panic!("no bench configuration for {other}"),
    }
}

fn micros(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1e6
}

fn mean(times: &[Duration]) -> f64 {
    micros(times.iter().sum::<Duration>()) / times.len().max(1) as f64
}

/// What the selections of one run took, in microseconds.
struct Run {
    p50: f64,
    mean: f64,
    /// The mean of the sessions' first turns, which a session table places, and of
    /// the turns after them, which it finds bound.
    first: f64,
    later: f64,
    /// Mean allocations of a selection.
    allocations: f64,
}

/// Every session's turns, turn by turn, through a prefill pool of `candidates` whose
/// policy is `live`, with `shadow` beside it if named, as the registry keeps them.
async fn run(candidates: usize, live: &str, shadow: Option<&str>, requests: &[Request]) -> Run {
    let workers = workers(candidates);
    let registered = WorkerRegistry::new();
    workers.iter().for_each(|worker| {
        registered.register(worker.clone());
    });
    let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let live = PolicyFactory::create_prefill_from_config(&config(live));
    match shadow {
        Some(shadow) => {
            let shadow = PolicyFactory::create_prefill_from_config(&config(shadow));
            registry.set_prefill_policy_with_shadow(live, shadow);
        }
        None => registry.set_prefill_policy(live),
    }
    registry.init_pd_cache_aware_policies(&registered);
    let policy: Arc<dyn LoadBalancingPolicy> = registry.get_prefill_policy();

    let mut select = Vec::with_capacity(requests.len());
    let mut allocated = 0;
    for request in requests {
        let descriptor = RequestDescriptor {
            model_id: Some("m"),
            text: Some(&request.text),
            tokens: Some(&request.tokens),
            headers: Some(&request.headers),
            stream: true,
            ..Default::default()
        };
        let before = allocations();
        let started = Instant::now();
        let placed = apply_policy(&workers, policy.as_ref(), &descriptor, None).await;
        select.push(started.elapsed());
        allocated += allocations() - before;
        policy.on_dispatch("prefill", Some(&request.headers), &placed.unwrap().worker);
    }
    // The requests come turn by turn: the first of each session, then the second.
    let (first, later) = select.split_at(SESSIONS.min(select.len()));
    let (first, later) = (mean(first), mean(later));
    let mean = mean(&select);
    select.sort();
    Run {
        p50: micros(select[select.len() / 2]),
        mean,
        first,
        later,
        allocations: allocated as f64 / requests.len() as f64,
    }
}

/// The median of `values`, and the least and the greatest of them.
fn spread(mut values: Vec<f64>) -> (f64, f64, f64) {
    values.sort_by(f64::total_cmp);
    (
        values[values.len() / 2],
        values[0],
        values[values.len() - 1],
    )
}

fn shown((median, least, greatest): (f64, f64, f64)) -> String {
    format!("{median:.2} [{least:.2}..{greatest:.2}]")
}

fn signed((median, least, greatest): (f64, f64, f64)) -> String {
    format!("{median:+.2} [{least:+.2}..{greatest:+.2}]")
}

/// 2,048 selections a run: 256 sessions of 8 turns, with the metrics recorded as in a
/// running router. Each round runs the pool without the shadow and with it, the one
/// that goes first changing from round to round; "extra" is the difference within a
/// round. Every figure is the median over the rounds with the least and the greatest.
#[tokio::test]
#[ignore]
async fn bench_selection_with_and_without_a_shadow() {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let _recorder = metrics::set_default_local_recorder(&recorder);
    let turns = (0..TURNS).flat_map(|turn| (0..SESSIONS).map(move |id| request(id, turn)));
    let requests: Vec<Request> = turns.collect();
    let sizes = std::env::var("SHADOW_BENCH_CANDIDATES").unwrap_or("8,64,512".into());
    let rounds = std::env::var("SHADOW_BENCH_ROUNDS").map_or(7, |rounds| rounds.parse().unwrap());
    let pairs = [
        ("dp_sticky", vec!["agentic", "cache_aware", "round_robin"]),
        ("agentic", vec!["dp_sticky", "cache_aware"]),
        ("cache_aware", vec!["dp_sticky", "round_robin"]),
        ("round_robin", vec!["dp_sticky", "agentic"]),
    ];
    for candidates in sizes.split(',').map(|size| size.parse::<usize>().unwrap()) {
        println!(
            "{candidates} candidates, {rounds} rounds, microseconds a selection: median [least..greatest]"
        );
        for (live, shadows) in &pairs {
            for shadow in shadows {
                let (mut off, mut on) = (Vec::new(), Vec::new());
                for round in 0..rounds {
                    // Without the shadow first in the even rounds, with it first in the odd.
                    let shadowed_first = round % 2 == 1;
                    let mut alone = None;
                    if !shadowed_first {
                        alone = Some(run(candidates, live, None, &requests).await);
                    }
                    on.push(run(candidates, live, Some(shadow), &requests).await);
                    if shadowed_first {
                        alone = Some(run(candidates, live, None, &requests).await);
                    }
                    off.push(alone.unwrap());
                }
                let of = |runs: &[Run], figure: fn(&Run) -> f64| -> Vec<f64> {
                    runs.iter().map(figure).collect()
                };
                let extra = |figure: fn(&Run) -> f64| -> Vec<f64> {
                    let paired = on.iter().zip(&off);
                    paired.map(|(on, off)| figure(on) - figure(off)).collect()
                };
                println!(
                    "  {:<26} p50 off {} on {} extra {} | mean off {} extra {} | first turns {} later turns {} | allocations {:+.1}",
                    format!("{live} + {shadow}"),
                    shown(spread(of(&off, |run| run.p50))),
                    shown(spread(of(&on, |run| run.p50))),
                    signed(spread(extra(|run| run.p50))),
                    shown(spread(of(&off, |run| run.mean))),
                    signed(spread(extra(|run| run.mean))),
                    signed(spread(extra(|run| run.first))),
                    signed(spread(extra(|run| run.later))),
                    spread(extra(|run| run.allocations)).0,
                );
            }
        }
    }
}
