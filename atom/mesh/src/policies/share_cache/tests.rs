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
    let (decided, waiter) = tracked(&policy, &workers, &info).await;
    assert_eq!(decided, on_source);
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
