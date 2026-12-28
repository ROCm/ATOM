use std::sync::{Arc, Mutex};

use serde_json::Value;
use xxhash_rust::xxh3::xxh3_64_with_seed;

use super::{
    index::{Candidate, Outcome, PrefixIndex, SharedWork, Slot, TierProfile},
    *,
};
use crate::core::{
    placement::{
        planner::DefaultPlanner,
        test_support::{
            make_decode_http, make_descriptor, make_prefill_http, MockPolicySource,
            MockWorkerSource,
        },
        PdPlanner, PlacementPlan,
    },
    BasicWorkerBuilder, WorkerLoadGuard,
};
use crate::kv_events::model::request_key;

// -- parity with ATOM's router -----------------------------------------------------------

/// What `scripts/share_cache_parity.py` recorded of ATOM's `ShareCacheRouter`.
const PARITY: &str = include_str!("../../../tests/fixtures/share_cache/parity.json");

fn number(value: &Value) -> usize {
    value.as_u64().expect("a count") as usize
}

fn numbers(value: &Value) -> Vec<u64> {
    let items = value.as_array().expect("a list");
    items.iter().map(|item| item.as_u64().unwrap()).collect()
}

/// The chain of a prompt whose blocks hold `contents`: only equality matters.
fn chained(contents: &[u64]) -> Arc<[u64]> {
    let mut parent = 0;
    contents
        .iter()
        .map(|content| {
            parent = xxh3_64_with_seed(&content.to_le_bytes(), parent);
            parent
        })
        .collect()
}

#[test]
fn decides_as_atoms_share_cache_router() {
    let recorded: Value = serde_json::from_str(PARITY).unwrap();
    let scenarios = recorded["scenarios"].as_array().unwrap();
    assert!(scenarios.len() >= 8);
    let mut seen = HashMap::<&str, usize>::new();
    for scenario in scenarios {
        let seed = &scenario["seed"];
        let tier = &scenario["tier"];
        let tier = TierProfile {
            loads: tier["loads"].as_bool().unwrap(),
            min_load_tokens: number(&tier["min_load_tokens"]),
            chunk_tokens: number(&tier["load_chunk_tokens"]),
            lowers_hbm_hit_to_chunk: tier["lowers_hbm_hit_to_chunk"].as_bool().unwrap(),
        };
        let cap = number(&scenario["cap"]);
        let mut index = PrefixIndex::new(number(&scenario["block"]), tier, cap);
        let mut rule = SharedWork {
            request_token_equivalent: scenario["request_token_equivalent"].as_u64().unwrap(),
            cursor: 0,
        };
        for (step, op) in scenario["ops"].as_array().unwrap().iter().enumerate() {
            let at = format!("seed {seed} step {step}: {op}");
            let request = op["id"].as_u64().unwrap();
            let kind = op["op"].as_str().unwrap();
            match kind {
                "select" => {
                    let chain = chained(&numbers(&op["blocks"]));
                    let (backlog, requests) = (numbers(&op["backlog"]), numbers(&op["requests"]));
                    let candidates: Vec<Candidate> = (0..backlog.len())
                        .map(|rank| Candidate {
                            slot: rank as Slot,
                            backlog: backlog[rank],
                            requests: requests[rank],
                            device_hit: None,
                        })
                        .collect();
                    let placed = index.select_work(
                        request,
                        &chain,
                        number(&op["prompt"]),
                        &candidates,
                        &mut |backlog, requests, costs, owner, _loads| {
                            rule.choose(backlog, requests, costs, owner)
                        },
                    );
                    let decided = (
                        placed.position,
                        placed.outcome.branch(),
                        placed.hit,
                        placed.loaded,
                    );
                    let expected = (
                        number(&op["rank"]),
                        op["outcome"].as_str().unwrap(),
                        number(&op["hit"]),
                        number(&op["loaded"]),
                    );
                    assert_eq!(decided, expected, "{at}");
                    *seen.entry(placed.outcome.branch()).or_default() += 1;
                }
                "reuse" => {
                    let stale = index.note_reuse(request, number(&op["reused"]));
                    assert_eq!(stale, op["stale"].as_bool().unwrap(), "{at}");
                    *seen.entry("stale").or_default() += usize::from(stale);
                }
                "complete" => index.prefill_complete(request),
                "release" => {
                    let mut debts: Vec<Vec<u64>> = index
                        .release(request)
                        .iter()
                        .map(|debt| vec![debt.request, debt.extra as u64, debt.retained as u64])
                        .collect();
                    debts.sort();
                    let expected: Vec<Vec<u64>> = op["debts"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(numbers)
                        .collect();
                    assert_eq!(debts, expected, "{at}");
                    *seen.entry("debt").or_default() += debts.len();
                }
                other => panic!("unknown op {other}"),
            }
            assert_eq!(
                index.indexed_tokens(),
                number(&op["indexed_tokens"]),
                "{at}"
            );
        }
        let counters = index.counters();
        let trimmed = [
            counters.over_budget,
            counters.tail_trim,
            counters.leaf_evict,
            counters.trim_blocked,
        ];
        let recorded = &scenario["counters"];
        let expected = [
            "over_budget_total",
            "tail_trim_total",
            "leaf_evict_total",
            "trim_blocked_total",
        ]
        .map(|name| recorded[name].as_u64().unwrap());
        assert_eq!(trimmed, expected, "seed {seed}");
        *seen.entry("evicted").or_default() += counters.leaf_evict as usize;
    }
    // The file exercises every outcome, stale reuse, inherited prefixes and the budget.
    for kind in ["cold", "hit", "source_rank", "stale", "debt", "evicted"] {
        assert!(
            seen.get(kind).copied().unwrap_or(0) > 10,
            "{kind}: {seen:?}"
        );
    }
}

// -- the index ---------------------------------------------------------------------------

const STORE: TierProfile = TierProfile {
    loads: true,
    min_load_tokens: 512,
    chunk_tokens: 256,
    lowers_hbm_hit_to_chunk: true,
};

#[test]
fn a_store_load_starts_on_a_chunk_and_reloads_the_device_tail() {
    // The whole prompt in the store: the last token is computed, the rest loaded in
    // chunks from the chunk under the device hit.
    assert_eq!(STORE.loadable_tokens(300, 2000, 2000), 1536);
    assert_eq!(STORE.credited_tokens(300, 1536), 1792);
    // Under the minimum, the engine recomputes.
    assert_eq!(STORE.loadable_tokens(1600, 2000, 4000), 0);
    assert_eq!(STORE.credited_tokens(1600, 0), 1600);
    // A device hit past the store's copy keeps its own extent.
    assert_eq!(STORE.loadable_tokens(1900, 1024, 4000), 0);
    assert_eq!(TierProfile::NONE.loadable_tokens(0, 4096, 8192), 0);
    assert!(!TierProfile::mooncake_store(0, 512).loads);
}

/// An index of 16-token blocks over `STORE`, and placements by cost alone.
struct Bench {
    index: PrefixIndex,
    rule: SharedWork,
    next: u64,
}

impl Bench {
    fn new() -> Self {
        Self {
            index: PrefixIndex::new(16, STORE, 1 << 29),
            rule: SharedWork {
                request_token_equivalent: 0,
                cursor: 0,
            },
            next: 0,
        }
    }

    /// Places a prompt of `blocks` whole blocks among `candidates`; the request's id and
    /// `(slot, outcome, hit, loaded)`.
    fn place(
        &mut self,
        blocks: u64,
        candidates: &[Candidate],
    ) -> (u64, (Slot, Outcome, usize, usize)) {
        let chain = chained(&(0..blocks).collect::<Vec<_>>());
        let request = self.next;
        self.next += 1;
        let rule = &mut self.rule;
        let placed = self.index.select_work(
            request,
            &chain,
            blocks as usize * 16,
            candidates,
            &mut |backlog, requests, costs, owner, _| rule.choose(backlog, requests, costs, owner),
        );
        let slot = candidates[placed.position].slot;
        (request, (slot, placed.outcome, placed.hit, placed.loaded))
    }
}

fn idle(slot: Slot) -> Candidate {
    Candidate {
        slot,
        backlog: 0,
        requests: 0,
        device_hit: None,
    }
}

fn busy(slot: Slot, backlog: u64) -> Candidate {
    Candidate {
        backlog,
        ..idle(slot)
    }
}

#[test]
fn a_prefix_is_reused_where_it_is_prefilled_and_loaded_elsewhere_once_finished() {
    let mut bench = Bench::new();
    let both = [idle(0), idle(1)];
    let (first, placed) = bench.place(128, &both);
    assert_eq!(placed, (0, Outcome::Cold, 0, 0));
    // Still prefilling on slot 0: only slot 0 reuses it, however busy it is elsewhere.
    let (second, placed) = bench.place(128, &both);
    assert_eq!(placed, (0, Outcome::SourceRank, 2048, 0));
    let (third, placed) = bench.place(128, &[busy(0, 4096), idle(1)]);
    assert_eq!(placed, (1, Outcome::Cold, 0, 0));
    for request in [third, second] {
        bench.index.release(request);
    }

    // Finished: slot 0 holds it, slot 1 loads all but the last chunk from the store.
    bench.index.prefill_complete(first);
    bench.index.release(first);
    assert_eq!(bench.index.in_flight(), 0);
    let (_, placed) = bench.place(128, &both);
    assert_eq!(placed, (0, Outcome::Hit, 2048, 0));
    let (_, placed) = bench.place(128, &[busy(0, 4096), idle(1)]);
    assert_eq!(placed, (1, Outcome::Hit, 1792, 1792));
}

#[test]
fn an_unfinished_prefill_leaves_nothing_behind() {
    let mut bench = Bench::new();
    let both = [idle(0), idle(1)];
    let (first, _) = bench.place(64, &both);
    let (waiter, placed) = bench.place(64, &both);
    assert_eq!(placed, (0, Outcome::SourceRank, 1024, 0));
    // The producer leaves: its waiter inherits the prefix and loses the reuse.
    let debts = bench.index.release(first);
    let debts: Vec<_> = debts
        .iter()
        .map(|d| (d.request, d.extra, d.retained))
        .collect();
    assert_eq!(debts, [(waiter, 1024, 0)]);
    assert!(bench.index.release(waiter).is_empty());
    assert_eq!(bench.index.indexed_tokens(), 0);
    let (_, placed) = bench.place(64, &both);
    assert_eq!(placed.1, Outcome::Cold);
}

#[test]
fn a_removed_slot_holds_nothing() {
    let mut bench = Bench::new();
    let both = [idle(0), idle(1)];
    let (first, _) = bench.place(128, &both);
    bench.index.prefill_complete(first);
    bench.index.release(first);
    let (pending, placed) = bench.place(160, &both);
    assert_eq!(placed, (0, Outcome::Hit, 2048, 0));

    bench.index.remove_slot(0);
    assert_eq!(bench.index.indexed_tokens(), 0);
    assert!(bench.index.release(pending).is_empty());
    assert_eq!(bench.index.in_flight(), 0);
    let (_, placed) = bench.place(128, &[idle(1), idle(2)]);
    assert_eq!(placed.1, Outcome::Cold);
}

#[test]
fn kv_events_stand_for_the_device_cache() {
    let mut bench = Bench::new();
    let events = |slot, hit| Candidate {
        device_hit: Some(hit),
        ..idle(slot)
    };
    // Nothing recorded: slot 1 holds what its events show. That it finished the prefix,
    // and the store has it, is not known: slot 0 loads nothing.
    let waiting = Candidate {
        backlog: 4096,
        ..events(1, 2048)
    };
    let (unknown, placed) = bench.place(128, &[idle(0), waiting]);
    assert_eq!(placed, (0, Outcome::Cold, 0, 0));
    bench.index.release(unknown);
    let (first, placed) = bench.place(128, &[events(0, 0), events(1, 1024)]);
    assert_eq!(placed, (1, Outcome::Hit, 1024, 0));
    bench.index.prefill_complete(first);
    bench.index.release(first);
    // The record says slot 1 holds all of it; its events say it evicted half.
    let (_, placed) = bench.place(128, &[busy(0, 4096), events(1, 1024)]);
    assert_eq!(placed, (1, Outcome::Hit, 1792, 768));
    // A prefix still being prefilled there is in no event yet: the record adds it.
    let (_, placed) = bench.place(192, &[busy(0, 4096), events(1, 2048)]);
    assert_eq!(placed, (1, Outcome::Hit, 2048, 0));
    let (_, placed) = bench.place(192, &[idle(0), events(1, 2048)]);
    assert_eq!(placed, (1, Outcome::SourceRank, 3072, 0));
    // Events that show less than a finished record: the worker evicted it.
    let (_, placed) = bench.place(128, &[busy(0, 1), events(1, 0)]);
    assert_eq!(placed, (1, Outcome::Hit, 1792, 1792));
}

// -- the policy --------------------------------------------------------------------------

const A: &str = "http://a:8000";
const B: &str = "http://b:8000";

fn workers() -> Vec<Arc<dyn Worker>> {
    [A, B]
        .into_iter()
        .map(|url| Arc::new(BasicWorkerBuilder::new(url).build()) as Arc<dyn Worker>)
        .collect()
}

fn prompt(tokens: &[u32]) -> SelectWorkerInfo<'_> {
    SelectWorkerInfo {
        tokens: Some(tokens),
        ..Default::default()
    }
}

type Decided = (Option<usize>, &'static str, Option<f64>, Option<usize>);

async fn tracked(
    policy: &ShareCachePolicy,
    workers: &[Arc<dyn Worker>],
    info: &SelectWorkerInfo<'_>,
) -> (Decided, Option<RouteLease>) {
    let (selected, d, lease) = policy.select_tracked(workers, info).await;
    let decided = (selected, d.branch, d.estimated_hit_ratio, d.prefill_tokens);
    (decided, lease)
}

async fn decide(
    policy: &ShareCachePolicy,
    workers: &[Arc<dyn Worker>],
    info: &SelectWorkerInfo<'_>,
) -> Decided {
    let (selected, d) = policy.select_with_decision(workers, info).await;
    (selected, d.branch, d.estimated_hit_ratio, d.prefill_tokens)
}

#[tokio::test]
async fn a_followed_request_holds_its_prefix_only_once_prefilled() {
    let workers = workers();
    let policy = ShareCachePolicy::default();
    assert!(policy.wants_tokens() && !policy.needs_request_text() && !policy.needs_tokens());
    let tokens: Vec<u32> = (0..2048).collect();
    let info = prompt(&tokens);
    let cold = (Some(0), "cold", Some(0.0), Some(2048));
    let on_source = (Some(0), "source_rank", Some(1.0), Some(0));

    // While the first request prefills, its worker is the only place to reuse it.
    let (decided, first) = tracked(&policy, &workers, &info).await;
    assert_eq!(decided, cold);
    // The first counts on a from its selection: waiting for it there costs its 2048
    // tokens and one request, less than prefilling the prompt behind b's queue.
    workers[1].charge_prefill_tokens(4096);
    let (decided, waiter) = tracked(&policy, &workers, &info).await;
    assert_eq!(decided, on_source);
    workers[1].release_prefill_tokens(4096);
    // Neither finished: nothing is left of the prefix.
    drop((first, waiter));
    let (decided, first) = tracked(&policy, &workers, &info).await;
    assert_eq!(decided, cold);

    // Prefilled: a holds it, and b loads all but the last chunk from the store.
    first.as_ref().unwrap().prefill_complete();
    drop(first);
    let hit = (Some(0), "hit", Some(1.0), Some(0));
    assert_eq!(tracked(&policy, &workers, &info).await.0, hit);
    workers[0].charge_prefill_tokens(4096);
    let loaded = (Some(1), "hit", Some(0.875), Some(256));
    assert_eq!(tracked(&policy, &workers, &info).await.0, loaded);
    workers[0].release_prefill_tokens(4096);

    // One in-flight request weighs 512 tokens: more than the chunk b has to prefill.
    workers[0].increment_load();
    assert_eq!(tracked(&policy, &workers, &info).await.0, loaded);
    let requests_free = ShareCachePolicy::new(ShareCacheConfig {
        request_token_equivalent: 0,
        ..ShareCacheConfig::default()
    });
    assert_eq!(decide(&requests_free, &workers, &info).await, cold);
    assert_eq!(decide(&requests_free, &workers, &info).await, hit);
}

#[tokio::test]
async fn a_hit_is_whole_blocks_of_the_configured_size() {
    let workers = workers();
    let tokens: Vec<u32> = (0..300).collect();
    let info = prompt(&tokens);
    // The engine reuses whole hash blocks: of 300 tokens, 288 at 16 a block and 256 at 128.
    for (block_tokens, missed) in [(16, 12), (128, 44)] {
        let policy = ShareCachePolicy::new(ShareCacheConfig {
            block_tokens,
            ..ShareCacheConfig::default()
        });
        let cold = (Some(0), "cold", Some(0.0), Some(300));
        assert_eq!(decide(&policy, &workers, &info).await, cold);
        let (worker, branch, _, miss) = decide(&policy, &workers, &info).await;
        assert_eq!((worker, branch, miss), (Some(0), "hit", Some(missed)));
    }
}

#[tokio::test]
async fn a_request_nothing_follows_counts_as_prefilled() {
    let workers = workers();
    let policy = ShareCachePolicy::default();
    let tokens: Vec<u32> = (0..100).collect();
    let info = prompt(&tokens);
    // Whole blocks only: 96 of the 100 tokens name a prefix.
    assert_eq!(
        decide(&policy, &workers, &info).await,
        (Some(0), "cold", Some(0.0), Some(100))
    );
    assert_eq!(
        decide(&policy, &workers, &info).await,
        (Some(0), "hit", Some(0.96), Some(4))
    );

    // Cold prompts take turns.
    let mut turns = Vec::new();
    for start in [1000, 2000, 3000, 4000] {
        let tokens: Vec<u32> = (start..start + 64).collect();
        turns.push(decide(&policy, &workers, &prompt(&tokens)).await.0);
    }
    assert_eq!(turns, [Some(0), Some(1), Some(0), Some(1)]);

    // A removed worker holds nothing; an unhealthy one is not a candidate.
    policy.remove_worker_by_url(A);
    workers[1].increment_load();
    assert_eq!(
        decide(&policy, &workers, &info).await,
        (Some(0), "cold", Some(0.0), Some(100))
    );
    workers[1].decrement_load();
    workers[0].set_healthy(false);
    assert_eq!(
        decide(&policy, &workers, &info).await,
        (Some(1), "cold", Some(0.0), Some(100))
    );
    workers[1].set_healthy(false);
    assert_eq!(
        decide(&policy, &workers, &info).await,
        (None, NO_HEALTHY_WORKERS, None, None)
    );
}

#[tokio::test]
async fn media_and_missing_tokens_go_by_load() {
    let workers = workers();
    let policy = ShareCachePolicy::default();
    let tokens: Vec<u32> = (0..64).collect();
    let media = SelectWorkerInfo {
        carries_media: true,
        ..prompt(&tokens)
    };
    workers[0].increment_load();
    for _ in 0..2 {
        assert_eq!(
            decide(&policy, &workers, &media).await,
            (Some(1), "unmatched", None, Some(64))
        );
    }
    let nothing = SelectWorkerInfo::default();
    assert_eq!(
        decide(&policy, &workers, &nothing).await,
        (Some(1), "unmatched", None, Some(0))
    );
    // The media prompt taught the index nothing.
    assert_eq!(decide(&policy, &workers, &prompt(&tokens)).await.1, "cold");
}

/// The KV event index's hits by worker URL, recording the prompts routed to each worker.
#[derive(Debug, Default)]
struct Events {
    hits: Vec<(&'static str, u32)>,
    routed: Mutex<Vec<(usize, String)>>,
}

impl PrefixMatchProvider for Events {
    fn tiered_hits(
        &self,
        _tokens: &[u32],
        workers: &[Arc<dyn Worker>],
        _: &TierWeights,
    ) -> Vec<Option<TieredHit>> {
        let hit = |w: &Arc<dyn Worker>| self.hits.iter().find(|(url, _)| *url == w.url());
        let on_device = |&(_, device): &(&str, u32)| TieredHit {
            device,
            shared: 0,
            stored: Some(0),
        };
        workers.iter().map(|w| hit(w).map(on_device)).collect()
    }

    fn on_routed(&self, tokens: &[u32], worker: &dyn Worker) {
        let routed = (tokens.len(), worker.url().to_string());
        self.routed.lock().unwrap().push(routed);
    }
}

#[tokio::test]
async fn kv_events_place_a_prompt_on_the_device_cache_that_holds_it() {
    let workers = workers();
    let events = Arc::new(Events {
        hits: vec![(A, 0), (B, 96)],
        ..Events::default()
    });
    let policy = ShareCachePolicy::default();
    policy.set_kv_tiers(&KvTiers::new(events.clone(), None, TierWeights::default()));
    let tokens: Vec<u32> = (0..100).collect();
    let info = prompt(&tokens);
    let hit = (Some(1), "hit", Some(0.96), Some(4));
    assert_eq!(decide(&policy, &workers, &info).await, hit);
    // 97 queued plus 4 to prefill on b, against all 100 on a.
    workers[1].charge_prefill_tokens(97);
    let (selected, decision) = policy.select_with_decision(&workers, &info).await;
    assert_eq!((selected, decision.branch), (Some(0), "cold"));
    assert_eq!(decision.match_ratio, Some(0.96));
    assert_eq!(
        (decision.estimated_hit_ratio, decision.prefill_tokens),
        (Some(0.0), Some(100))
    );
    let routed = events.routed.lock().unwrap().clone();
    assert_eq!(routed, [(100, B.to_string()), (100, A.to_string())]);
}

// -- following a request -----------------------------------------------------------------

#[derive(Debug, Default)]
struct Followed(Mutex<Vec<(&'static str, u64)>>);

impl RouteTracker for Followed {
    fn prefill_complete(&self, request: u64) {
        self.0.lock().unwrap().push(("prefilled", request));
    }

    fn released(&self, request: u64) {
        self.0.lock().unwrap().push(("released", request));
    }
}

#[test]
fn a_load_guard_reports_the_prefill_and_the_release() {
    let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new(A).build());
    let followed = Arc::new(Followed::default());
    let guard = |request| {
        WorkerLoadGuard::new(worker.clone(), None)
            .with_prefill_tokens(5)
            .with_lease(Some(RouteLease::new(followed.clone(), request)))
    };
    let mut prefilled = guard(1);
    prefilled.prefill_complete();
    assert_eq!((worker.prefill_tokens(), worker.load()), (0, 1));
    assert_eq!(*followed.0.lock().unwrap(), [("prefilled", 1)]);
    drop(prefilled);
    drop(guard(2));
    guard(3).complete();
    RouteLease::new(followed.clone(), 4).detach();
    assert_eq!((worker.prefill_tokens(), worker.load()), (0, 0));
    let expected = [
        ("prefilled", 1),
        ("released", 1),
        ("released", 2),
        ("prefilled", 3),
        ("released", 3),
        ("prefilled", 4),
        ("released", 4),
    ];
    assert_eq!(*followed.0.lock().unwrap(), expected);
}

#[tokio::test]
async fn a_planner_hands_the_prefill_lease_to_a_router_that_follows_the_request() {
    let source = MockWorkerSource::new()
        .add_worker(make_prefill_http("http://p1:8000", "m", None))
        .add_worker(make_prefill_http("http://p2:8000", "m", None))
        .add_worker(make_decode_http("http://d:8000", "m"));
    let policies = MockPolicySource::new().with_prefill(Arc::new(ShareCachePolicy::default()));
    let planner = DefaultPlanner::new(Arc::new(source), Arc::new(policies));
    let tokens: Vec<u32> = (0..2048).collect();
    let descriptor = make_descriptor(Some("m"), None, Some(&tokens), None);
    let prefill = |plan: &PlacementPlan| match plan {
        PlacementPlan::Pair {
            prefill,
            prefill_tokens,
            ..
        } => (prefill.url().to_string(), *prefill_tokens),
        PlacementPlan::Single { .. } => panic!("a pair"),
    };

    // Followed and dropped before its prefill ended: p1 holds nothing.
    let (plan, lease) = planner.plan_tracked(&descriptor).await.unwrap();
    assert_eq!(prefill(&plan), ("http://p1:8000".to_string(), 2048));
    drop(lease.expect("share_cache follows its requests"));
    let (plan, lease) = planner.plan_tracked(&descriptor).await.unwrap();
    assert_eq!(prefill(&plan), ("http://p2:8000".to_string(), 2048));
    drop(lease);
    // Not followed: the prompt counts as held where it was placed.
    let plan = planner.plan(&descriptor).await.unwrap();
    assert_eq!(prefill(&plan), ("http://p1:8000".to_string(), 2048));
    let plan = planner.plan(&descriptor).await.unwrap();
    assert_eq!(prefill(&plan), ("http://p1:8000".to_string(), 0));
}

// -- counting a request from its selection -----------------------------------------------

/// Each worker's requests in flight and prefill tokens.
fn counted(workers: &[Arc<dyn Worker>]) -> Vec<(usize, usize)> {
    workers
        .iter()
        .map(|worker| (worker.load(), worker.prefill_tokens()))
        .collect()
}

#[tokio::test]
async fn a_request_counts_on_its_worker_from_its_selection() {
    let workers = workers();
    let policy = ShareCachePolicy::default();
    let tokens: Vec<u32> = (0..2048).collect();
    let (decided, lease) = tracked(&policy, &workers, &prompt(&tokens)).await;
    assert_eq!(decided.0, Some(0));
    assert_eq!(counted(&workers), [(1, 2048), (0, 0)]);
    // The guard of the router that follows the request adds nothing to it.
    let mut guard = WorkerLoadGuard::new(workers[0].clone(), None)
        .with_prefill_tokens(2048)
        .with_lease(lease);
    assert_eq!(counted(&workers), [(1, 2048), (0, 0)]);
    guard.prefill_complete();
    assert_eq!(counted(&workers), [(1, 0), (0, 0)]);
    drop(guard);
    assert_eq!(counted(&workers), [(0, 0), (0, 0)]);

    // A lease dropped before any guard, as of a prefill moved to another worker.
    let other: Vec<u32> = (5000..7048).collect();
    let (decided, lease) = tracked(&policy, &workers, &prompt(&other)).await;
    let selected = decided.0.unwrap();
    assert_eq!(counted(&workers)[selected], (1, 2048));
    drop(lease);
    assert_eq!(counted(&workers), [(0, 0), (0, 0)]);
    // A prefill its router moves to another worker after the guard took the lease: the
    // policy's count ends on the worker it selected, and the guard counts the request
    // on the other, with its charge.
    let moved: Vec<u32> = (9000..11048).collect();
    let (decided, lease) = tracked(&policy, &workers, &prompt(&moved)).await;
    let selected = decided.0.unwrap();
    let guard = WorkerLoadGuard::new(workers[selected].clone(), None)
        .with_prefill_tokens(2048)
        .with_lease(lease);
    assert_eq!(counted(&workers)[selected], (1, 2048));
    let guard = guard.moved_to(workers[1 - selected].clone());
    assert_eq!(counted(&workers)[selected], (0, 0));
    assert_eq!(counted(&workers)[1 - selected], (1, 2048));
    drop(guard);
    assert_eq!(counted(&workers), [(0, 0), (0, 0)]);
    // A request nothing follows is its caller's to count.
    decide(&policy, &workers, &prompt(&other)).await;
    assert_eq!(counted(&workers), [(0, 0), (0, 0)]);
}

#[tokio::test]
async fn a_waiter_is_charged_the_prefix_it_inherits() {
    let workers = workers();
    let policy = ShareCachePolicy::default();
    let tokens: Vec<u32> = (0..2048).collect();
    let info = prompt(&tokens);
    let (_, first) = tracked(&policy, &workers, &info).await;
    workers[1].charge_prefill_tokens(4096);
    let (decided, waiter) = tracked(&policy, &workers, &info).await;
    workers[1].release_prefill_tokens(4096);
    assert_eq!(decided, (Some(0), "source_rank", Some(1.0), Some(0)));
    assert_eq!(counted(&workers)[0], (2, 2048));
    // The first leaves without prefilling: the waiter prefills the prompt itself.
    drop(first);
    assert_eq!(counted(&workers)[0], (1, 2048));
    waiter.as_ref().unwrap().prefill_complete();
    assert_eq!(counted(&workers)[0], (1, 0));
    drop(waiter);
    assert_eq!(counted(&workers), [(0, 0), (0, 0)]);
}

// -- what the ranks report ---------------------------------------------------------------

/// What the ranks report on their KV event streams, by worker URL.
#[derive(Debug, Default)]
struct Reports {
    backlogs: Mutex<HashMap<&'static str, RankBacklog>>,
    reuse: Mutex<Vec<(&'static str, u64, u32)>>,
    generation: std::sync::atomic::AtomicU64,
}

impl Reports {
    /// The rank of `url` has `left` tokens to prefill of the `ingested` requests it
    /// took, the last of them `recent`.
    fn report(&self, url: &'static str, left: u64, ingested: u64, recent: &[&str]) {
        let mut backlogs = self.backlogs.lock().unwrap();
        let version = backlogs.get(url).map_or(1, |held| held.version + 1);
        let recent = recent.iter().map(|id| request_key(id)).collect();
        let report = RankBacklog {
            left,
            ingested,
            recent,
            version,
            age: Duration::ZERO,
        };
        backlogs.insert(url, report);
    }

    fn age(&self, url: &'static str, age: Duration) {
        self.backlogs.lock().unwrap().get_mut(url).unwrap().age = age;
    }

    /// The rank of `url` reused `reused` tokens of the request sent as `id`.
    fn reused(&self, url: &'static str, id: &str, reused: u32) {
        let report = (url, request_key(id), reused);
        self.reuse.lock().unwrap().push(report);
        self.generation
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
}

impl PrefixMatchProvider for Reports {
    fn tiered_hits(
        &self,
        _tokens: &[u32],
        workers: &[Arc<dyn Worker>],
        _weights: &TierWeights,
    ) -> Vec<Option<TieredHit>> {
        vec![None; workers.len()]
    }

    fn prefill_backlogs(&self, workers: &[Arc<dyn Worker>]) -> Vec<Option<RankBacklog>> {
        let backlogs = self.backlogs.lock().unwrap();
        workers
            .iter()
            .map(|worker| backlogs.get(worker.url()).cloned())
            .collect()
    }

    fn reuse_generation(&self) -> u64 {
        self.generation.load(std::sync::atomic::Ordering::SeqCst)
    }

    fn take_reuse(&self, worker: &str) -> Vec<(u64, u32)> {
        let mut reuse = self.reuse.lock().unwrap();
        let (taken, kept) = reuse.drain(..).partition(|(url, ..)| *url == worker);
        *reuse = kept;
        taken
            .into_iter()
            .map(|(_, key, reused)| (key, reused))
            .collect()
    }
}

#[tokio::test]
async fn a_rank_that_reused_less_corrects_the_record_and_the_charge() {
    let workers = workers();
    let reports = Arc::new(Reports::default());
    let policy = ShareCachePolicy::default();
    policy.set_kv_tiers(&KvTiers::new(reports.clone(), None, TierWeights::default()));
    let tokens: Vec<u32> = (0..2048).collect();
    let info = prompt(&tokens);
    // a prefilled the prompt.
    let (_, first) = tracked(&policy, &workers, &info).await;
    first.as_ref().unwrap().prefill_complete();
    drop(first);
    let (decided, second) = tracked(&policy, &workers, &info).await;
    assert_eq!(decided, (Some(0), "hit", Some(1.0), Some(0)));
    let second = second.unwrap();
    second.sent("req-2");
    assert_eq!(counted(&workers), [(1, 0), (0, 0)]);

    // Reports of a request nobody sent, and of one that reused what was counted on.
    reports.reused(A, "req-0", 0);
    reports.reused(A, "req-2", 2040);
    // Nothing changes: b still loads all but the last chunk from the store, which
    // costs less than the request in flight on a.
    let (decided, third) = tracked(&policy, &workers, &info).await;
    assert_eq!(decided, (Some(1), "hit", Some(0.875), Some(256)));
    drop(third);
    assert_eq!(counted(&workers), [(1, 0), (0, 0)]);

    // a's rank had evicted the prefix: the fourth prefills all of it there, where it is
    // no longer held, only awaited; and the store's copy is not counted on either.
    workers[1].charge_prefill_tokens(4096);
    let (decided, fourth) = tracked(&policy, &workers, &info).await;
    workers[1].release_prefill_tokens(4096);
    assert_eq!(decided, (Some(0), "hit", Some(1.0), Some(0)));
    let fourth = fourth.unwrap();
    fourth.sent("req-4");
    reports.reused(A, "req-4", 0);
    let (decided, fifth) = tracked(&policy, &workers, &info).await;
    assert_eq!(decided, (Some(1), "cold", Some(0.0), Some(2048)));
    assert_eq!(counted(&workers), [(2, 2048), (1, 2048)]);
    drop((fifth, second));
    // Its prefill done, a holds the prompt again.
    fourth.prefill_complete();
    assert_eq!(counted(&workers), [(1, 0), (0, 0)]);
    drop(fourth);
    let (decided, _) = tracked(&policy, &workers, &info).await;
    assert_eq!(decided, (Some(0), "hit", Some(1.0), Some(0)));
}

fn by_rank(reports: &Arc<Reports>) -> ShareCachePolicy {
    let policy = ShareCachePolicy::new(ShareCacheConfig {
        backlog: ShareCacheBacklog::Rank,
        ..ShareCacheConfig::default()
    });
    policy.set_kv_tiers(&KvTiers::new(reports.clone(), None, TierWeights::default()));
    policy
}

/// The prefill tokens each worker's rank has not counted yet.
fn unseen(policy: &ShareCachePolicy, workers: &[Arc<dyn Worker>]) -> Vec<u64> {
    let model = policy.model(workers[0].as_ref());
    let state = model.state.lock();
    let unseen = |worker: &Arc<dyn Worker>| {
        let rank = state.slots.get(worker.url());
        rank.and_then(|slot| state.ranks.get(slot))
            .map_or(0, |rank| rank.unseen)
    };
    workers.iter().map(unseen).collect()
}

fn cold(start: u32) -> Vec<u32> {
    (start..start + 2048).collect()
}

#[tokio::test]
async fn a_ranks_report_is_its_backlog_with_what_it_has_not_taken_yet() {
    let workers = workers();
    let reports = Arc::new(Reports::default());
    let policy = by_rank(&reports);
    // No report: the router's record stands.
    workers[0].charge_prefill_tokens(9000);
    let (decided, lease) = tracked(&policy, &workers, &prompt(&cold(90_000))).await;
    assert_eq!(decided.0, Some(1));
    drop(lease);
    // The router's record says a is busy; the ranks say b is.
    reports.report(A, 0, 0, &[]);
    reports.report(B, 5000, 0, &[]);
    let (decided, first) = tracked(&policy, &workers, &prompt(&cold(0))).await;
    assert_eq!(decided.0, Some(0));
    let first = first.unwrap();
    assert_eq!(first.cached_tokens(), None);
    first.sent("req-1");
    // Not in a's report yet, so counted with it: 2048 + 2048 + 512 against 5000 + 2048.
    assert_eq!(unseen(&policy, &workers), [2048, 0]);
    let (decided, second) = tracked(&policy, &workers, &prompt(&cold(10_000))).await;
    assert_eq!(decided.0, Some(0));
    let second = second.unwrap();
    second.sent("req-2");
    assert_eq!(unseen(&policy, &workers), [4096, 0]);
    // 4096 + 2048 + 1024 against 5000 + 2048.
    let (decided, third) = tracked(&policy, &workers, &prompt(&cold(20_000))).await;
    assert_eq!(decided.0, Some(1));
    drop(third);

    // A selection reads the reports; this one's request leaves at once.
    let read = || async { drop(tracked(&policy, &workers, &prompt(&cold(80_000))).await) };
    // a's rank took the first: its report counts it, and not yet the second.
    reports.report(A, 2000, 1, &["req-1"]);
    read().await;
    assert_eq!(unseen(&policy, &workers), [2048, 0]);
    // The same report read again changes nothing; one that names neither, nothing.
    read().await;
    reports.report(A, 2100, 2, &["req-1", "another-routers"]);
    read().await;
    assert_eq!(unseen(&policy, &workers), [2048, 0]);
    reports.report(A, 3000, 3, &["req-1", "another-routers", "req-2"]);
    read().await;
    assert_eq!(unseen(&policy, &workers), [0, 0]);

    // The rank took three requests since and names one, which left before: the one
    // sent before it is counted too.
    reports.report(B, 50_000, 0, &[]);
    let (_, fifth) = tracked(&policy, &workers, &prompt(&cold(30_000))).await;
    let fifth = fifth.unwrap();
    fifth.sent("req-5");
    let (_, sixth) = tracked(&policy, &workers, &prompt(&cold(40_000))).await;
    let sixth = sixth.unwrap();
    sixth.sent("req-6");
    assert_eq!(unseen(&policy, &workers), [4096, 0]);
    sixth.prefill_complete();
    drop(sixth);
    assert_eq!(unseen(&policy, &workers), [2048, 0]);
    reports.report(A, 100, 6, &["req-6"]);
    read().await;
    assert_eq!(unseen(&policy, &workers), [0, 0]);
    drop(fifth);

    // Two sent together reach the rank the other way round: it took one request since
    // the last report, the second, and the first is not counted until it is named.
    let (_, seventh) = tracked(&policy, &workers, &prompt(&cold(50_000))).await;
    let seventh = seventh.unwrap();
    seventh.sent("req-7");
    let (_, eighth) = tracked(&policy, &workers, &prompt(&cold(60_000))).await;
    let eighth = eighth.unwrap();
    eighth.sent("req-8");
    assert_eq!(unseen(&policy, &workers), [4096, 0]);
    reports.report(A, 2100, 7, &["req-6", "req-8"]);
    read().await;
    assert_eq!(unseen(&policy, &workers), [2048, 0]);
    reports.report(A, 4100, 8, &["req-6", "req-8", "req-7"]);
    read().await;
    assert_eq!(unseen(&policy, &workers), [0, 0]);
    drop((seventh, eighth));

    // What a holds is counted on with its rank, which is told the estimate.
    first.prefill_complete();
    drop((first, second));
    let (decided, hit) = tracked(&policy, &workers, &prompt(&cold(0))).await;
    assert_eq!(decided, (Some(0), "hit", Some(1.0), Some(0)));
    assert_eq!(hit.as_ref().unwrap().cached_tokens(), Some(2048));
    drop(hit);

    // A report 3 seconds old no longer stands: the router's record does, for both.
    reports.age(A, Duration::from_secs(4));
    let (decided, _) = tracked(&policy, &workers, &prompt(&cold(70_000))).await;
    assert_eq!(decided.0, Some(1));
    assert_eq!(counted(&workers), [(0, 9000), (0, 0)]);
}

#[tokio::test]
async fn a_request_sent_under_no_id_leaves_the_backlog_to_the_routers_record() {
    let workers = workers();
    let reports = Arc::new(Reports::default());
    let policy = by_rank(&reports);
    // The router's record says a is busy; the ranks say b is.
    workers[0].charge_prefill_tokens(9000);
    reports.report(A, 0, 0, &[]);
    reports.report(B, 5000, 0, &[]);
    let (decided, unnamed) = tracked(&policy, &workers, &prompt(&cold(0))).await;
    assert_eq!(decided.0, Some(0));
    // Its path tells no id (an HTTP worker): a's rank counts it in what it reports,
    // and no report says so. Added to the report it would count twice, so the router's
    // record stands for both workers until its prefill ends.
    reports.report(A, 2048, 1, &[]);
    let (decided, other) = tracked(&policy, &workers, &prompt(&cold(10_000))).await;
    assert_eq!(decided.0, Some(1));
    drop(other);
    unnamed.as_ref().unwrap().prefill_complete();
    // The ranks' reports again: 2048 + 2048 + 512 against 5000 + 2048.
    let (decided, next) = tracked(&policy, &workers, &prompt(&cold(20_000))).await;
    assert_eq!(decided.0, Some(0));
    drop((unnamed, next));
    assert_eq!(counted(&workers), [(0, 9000), (0, 0)]);
}
