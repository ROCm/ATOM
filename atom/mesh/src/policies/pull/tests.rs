use std::time::{Duration, Instant};

use tokio::{task::JoinHandle, time::timeout};

use super::{
    board::{Room, FRESH},
    *,
};
use crate::core::{
    placement::{
        policy_apply::apply_policy,
        test_support::{make_descriptor, make_prefill_http},
        PlacementError,
    },
    BasicWorkerBuilder, DPAwareWorkerBuilder,
};
use crate::kv_events::model::request_key;
use crate::kv_index::PrefixMatchProvider;
use crate::policies::TierProfile;

const P: &str = "http://p:8000";
const Q: &str = "http://q:8000";

/// Bounds the waits that only stop a hang.
const HANG: Duration = Duration::from_secs(30);

fn open(tokens: i64, requests: i64, backlog: u64) -> Room {
    Room::Open {
        tokens,
        requests,
        backlog,
    }
}

fn said(tokens: u64, requests: u64, backlog: u64) -> RankRoom {
    RankRoom {
        tokens,
        requests,
        backlog,
    }
}

// -- the board ---------------------------------------------------------------------------

#[test]
fn a_rank_s_room_is_what_it_said_less_what_was_granted_since() {
    let (board, now) = (PullBoard::default(), Instant::now());
    assert_eq!(board.room(P, Some(0), now), Room::Unknown);
    let link = board.opened(P);
    // A Session that pulls and has said nothing yet.
    assert_eq!(board.room(P, Some(0), now), Room::Stale);
    board.read(P, link, 0, [(0, said(1000, 4, 50))], now);
    assert_eq!(board.room(P, Some(0), now), open(1000, 4, 50));
    // A rank its instance did not list has not reported.
    assert_eq!(board.room(P, Some(1), now), Room::Stale);

    board.grant(7, P, Some(0), 300);
    assert_eq!(board.room(P, Some(0), now), open(700, 3, 350));
    // Figures taken before the instance read the request do not count it.
    board.sent(7, request_key("a"));
    board.written(P, link, [request_key("a")]);
    board.read(P, link, 0, [(0, said(1000, 4, 50))], now);
    assert_eq!(board.room(P, Some(0), now), open(700, 3, 350));
    // Those taken after it do: the grant is not taken off twice.
    board.read(P, link, 1, [(0, said(700, 3, 350))], now);
    assert_eq!(board.room(P, Some(0), now), open(700, 3, 350));
    // More than the rank asked for leaves it owing.
    board.grant(8, P, Some(0), 900);
    assert_eq!(board.room(P, Some(0), now), open(-200, 2, 1250));
}

#[test]
fn a_request_counts_by_its_place_among_the_specs_written() {
    let (board, now) = (PullBoard::default(), Instant::now());
    let link = board.opened(P);
    board.grant(7, P, Some(0), 300);
    board.sent(7, request_key("a"));
    // Two requests the policy did not grant (another pool's) go first.
    board.written(
        P,
        link,
        [request_key("x"), request_key("y"), request_key("a")],
    );
    board.read(P, link, 2, [(0, said(1000, 4, 0))], now);
    assert_eq!(board.room(P, Some(0), now), open(700, 3, 300));
    board.read(P, link, 3, [(0, said(1000, 4, 0))], now);
    assert_eq!(board.room(P, Some(0), now), open(1000, 4, 0));
}

#[test]
fn a_grant_stops_counting_when_its_prefill_ends_or_its_request_leaves() {
    let (board, now) = (PullBoard::default(), Instant::now());
    let link = board.opened(P);
    board.read(P, link, 0, [(0, said(1000, 4, 0))], now);
    board.grant(7, P, Some(0), 300);
    board.grant(8, P, Some(0), 200);
    assert_eq!(board.room(P, Some(0), now), open(500, 2, 500));
    // Never written (its request left first), or never named in the figures.
    board.release(7);
    assert_eq!(board.room(P, Some(0), now), open(800, 3, 200));
    board.settle(8);
    board.settle(8);
    assert_eq!(board.room(P, Some(0), now), open(1000, 4, 0));
    board.release(8);
    assert_eq!(board.room(P, Some(0), now), open(1000, 4, 0));
}

#[test]
fn figures_stand_for_a_while_and_end_with_their_session() {
    let (board, now) = (PullBoard::default(), Instant::now());
    let link = board.opened(P);
    board.read(P, link, 0, [(0, said(1000, 4, 0))], now);
    let later = now + FRESH - Duration::from_millis(1);
    assert_eq!(board.room(P, Some(0), later), open(1000, 4, 0));
    assert_eq!(board.room(P, Some(0), now + FRESH), Room::Stale);
    // A Session opened in its place starts with none; the old one's end is not its own.
    let next = board.opened(P);
    assert_eq!(board.room(P, Some(0), now), Room::Stale);
    board.read(P, link, 0, [(0, said(1, 1, 0))], now);
    board.closed(P, link);
    assert_eq!(board.room(P, Some(0), now), Room::Stale);
    board.read(P, next, 0, [(0, said(64, 1, 0))], now);
    assert_eq!(board.room(P, Some(0), now), open(64, 1, 0));
    board.closed(P, next);
    assert_eq!(board.room(P, Some(0), now), Room::Unknown);
}

#[test]
fn a_worker_that_names_no_rank_reads_all_its_instance_s_ranks() {
    let (board, now) = (PullBoard::default(), Instant::now());
    let link = board.opened(P);
    board.read(
        P,
        link,
        0,
        [(0, said(1000, 4, 50)), (1, said(300, 2, 700))],
        now,
    );
    board.grant(7, P, None, 100);
    board.grant(8, P, Some(1), 50);
    assert_eq!(board.room(P, None, now), open(1150, 4, 900));
}

#[test]
fn the_board_tells_its_listener_of_what_may_free_a_request() {
    let board = PullBoard::default();
    let told = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let count = told.clone();
    board.listen(Box::new(move || {
        count.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }));
    let told = || told.load(std::sync::atomic::Ordering::SeqCst);
    let link = board.opened(P);
    assert_eq!(told(), 1);
    board.read(P, link, 0, [(0, said(1, 1, 0))], Instant::now());
    assert_eq!(told(), 2);
    board.grant(7, P, Some(0), 1);
    board.written(P, link, [request_key("a")]);
    assert_eq!(told(), 2);
    board.closed(P, link);
    assert_eq!(told(), 3);
}

// -- the policy --------------------------------------------------------------------------

/// The ranks of the instance `base`, each a worker.
fn ranks(base: &str, count: usize) -> Vec<Arc<dyn Worker>> {
    (0..count)
        .map(|rank| {
            Arc::new(DPAwareWorkerBuilder::new(base, rank, count).build()) as Arc<dyn Worker>
        })
        .collect()
}

fn plain(urls: &[&str]) -> Vec<Arc<dyn Worker>> {
    urls.iter()
        .map(|url| Arc::new(BasicWorkerBuilder::new(*url).build()) as Arc<dyn Worker>)
        .collect()
}

fn policy(config: PullConfig) -> Arc<PullPolicy> {
    Arc::new(PullPolicy::new(config))
}

fn window(tokens: u64) -> PullConfig {
    PullConfig {
        fallback_window_tokens: tokens,
        ..PullConfig::default()
    }
}

type Selected = (
    Option<usize>,
    &'static str,
    Option<usize>,
    Option<RouteLease>,
);

async fn select(policy: &PullPolicy, workers: &[Arc<dyn Worker>], tokens: usize) -> Selected {
    // No two lengths share a prefix.
    let prompt = vec![tokens as u32; tokens];
    let info = SelectWorkerInfo {
        tokens: Some(&prompt),
        ..Default::default()
    };
    let selecting = policy.select_tracked(workers, &info);
    let (selected, decision, lease) = timeout(HANG, selecting).await.expect("the select hung");
    (selected, decision.branch, decision.prefill_tokens, lease)
}

/// A selection that runs on its own, for one that has to wait.
fn selecting(
    policy: &Arc<PullPolicy>,
    workers: &[Arc<dyn Worker>],
    tokens: usize,
) -> JoinHandle<Selected> {
    let (policy, workers) = (policy.clone(), workers.to_vec());
    tokio::spawn(async move { select(&policy, &workers, tokens).await })
}

/// Lets the spawned selections run up to where they wait.
async fn settle() {
    for _ in 0..20 {
        tokio::task::yield_now().await;
    }
    tokio::time::sleep(Duration::from_millis(20)).await;
}

async fn taken(selection: JoinHandle<Selected>) -> Selected {
    timeout(HANG, selection)
        .await
        .expect("the selection never ended")
        .unwrap()
}

/// Each worker's requests in flight and prefill tokens.
fn counted(workers: &[Arc<dyn Worker>]) -> Vec<(usize, usize)> {
    workers
        .iter()
        .map(|worker| (worker.load(), worker.prefill_tokens()))
        .collect()
}

#[tokio::test]
async fn a_request_goes_to_the_rank_with_the_most_room_and_waits_when_none_has_any() {
    let policy = policy(PullConfig::default());
    let workers = ranks(P, 2);
    let link = PullLink::open(policy.board(), P);
    link.read(0, [(0, said(1000, 8, 0)), (1, said(500, 8, 0))]);

    let mut leases = Vec::new();
    // 1000 against 500, 600 against 500, 200 against 500, 200 against 100, -200
    // against 100: a rank with any room left takes a whole request.
    for expected in [0, 0, 1, 0, 1] {
        let (selected, branch, tokens, lease) = select(&policy, &workers, 400).await;
        assert_eq!(
            (selected, branch, tokens),
            (Some(expected), "pulled", Some(400))
        );
        let lease = lease.expect("pull follows its requests");
        assert!(lease.counts_load());
        leases.push(lease);
    }
    assert_eq!(counted(&workers), [(3, 1200), (2, 800)]);

    // Neither rank asked for more: the next request waits in the router.
    let waiting = selecting(&policy, &workers, 400);
    settle().await;
    assert!(!waiting.is_finished());
    assert_eq!(counted(&workers), [(3, 1200), (2, 800)]);
    // Rank 1 says it can take more, counting none of what it was granted: the
    // request goes there with no other event.
    link.read(0, [(0, said(1000, 8, 0)), (1, said(900, 8, 0))]);
    let (selected, branch, _, lease) = taken(waiting).await;
    assert_eq!((selected, branch), (Some(1), "pulled"));
    assert_eq!(counted(&workers), [(3, 1200), (3, 1200)]);

    // A prefill that ends frees its tokens, a request that leaves its place.
    leases[0].prefill_complete();
    assert_eq!(counted(&workers), [(3, 800), (3, 1200)]);
    drop(leases);
    drop(lease);
    assert_eq!(counted(&workers), [(0, 0), (0, 0)]);
}

#[tokio::test]
async fn a_rank_is_granted_no_more_requests_than_it_has_room_for() {
    let policy = policy(PullConfig::default());
    let workers = ranks(P, 2);
    let link = PullLink::open(policy.board(), P);
    // Rank 0 has the tokens and one free slot; rank 1 fewer tokens and slots to spare.
    link.read(0, [(0, said(100_000, 1, 0)), (1, said(1000, 8, 0))]);
    let (first, _, _, a) = select(&policy, &workers, 10).await;
    let (second, _, _, b) = select(&policy, &workers, 10).await;
    assert_eq!((first, second), (Some(0), Some(1)));
    drop((a, b));
}

#[tokio::test]
async fn figures_that_count_a_request_do_not_count_it_twice() {
    let policy = policy(PullConfig::default());
    let workers = ranks(P, 1);
    let link = PullLink::open(policy.board(), P);
    link.read(0, [(0, said(1000, 8, 0))]);
    let (_, _, _, lease) = select(&policy, &workers, 600).await;
    let lease = lease.unwrap();
    let room = |policy: &PullPolicy| policy.board().room(P, Some(0), Instant::now());
    assert_eq!(room(&policy), open(400, 7, 600));
    // The router sends it as "a", first on the Session; the rank's next figures were
    // taken with it read.
    lease.sent("a");
    link.written([request_key("a")]);
    link.read(1, [(0, said(400, 7, 600))]);
    assert_eq!(room(&policy), open(400, 7, 600));
    drop(lease);
    assert_eq!(room(&policy), open(400, 7, 600));
}

#[tokio::test]
async fn requests_leave_the_queue_in_the_order_they_came() {
    // One worker that holds one request at a time.
    let policy = policy(window(100));
    let workers = plain(&[P]);
    let (first, branch, _, lease) = select(&policy, &workers, 100).await;
    assert_eq!((first, branch), (Some(0), "window"));
    let mut lease = lease.unwrap();
    let mut waiting = Vec::new();
    for tokens in [101, 102, 103] {
        waiting.push(selecting(&policy, &workers, tokens));
        settle().await;
    }
    for expected in [101, 102, 103] {
        assert!(waiting.iter().all(|selection| !selection.is_finished()));
        lease.prefill_complete();
        let (_, _, tokens, next) = taken(waiting.remove(0)).await;
        assert_eq!(tokens, Some(expected));
        lease = next.unwrap();
    }
}

/// Requests of these prompt lengths, queued in this order.
async fn queue(
    policy: &Arc<PullPolicy>,
    workers: &[Arc<dyn Worker>],
    queued: &[usize],
) -> Vec<JoinHandle<Selected>> {
    let mut waiting = Vec::new();
    for &tokens in queued {
        waiting.push(selecting(policy, workers, tokens));
        settle().await;
    }
    assert!(waiting.iter().all(|selection| !selection.is_finished()));
    waiting
}

/// The prompt lengths of `waiting` in the order they are granted, each request
/// leaving before the next is.
async fn order(mut waiting: Vec<JoinHandle<Selected>>) -> Vec<usize> {
    let mut granted = Vec::new();
    while !waiting.is_empty() {
        let next = futures::future::select_all(&mut waiting);
        let (selected, at, _) = timeout(HANG, next).await.expect("no grant");
        drop(waiting.remove(at));
        let (_, _, tokens, lease) = selected.unwrap();
        granted.push(tokens.unwrap());
        drop(lease);
    }
    granted
}

#[tokio::test]
async fn lanes_share_the_tokens_granted_and_a_long_prompt_holds_up_no_short_one() {
    let lanes = PullConfig {
        lanes: vec![100],
        ..window(1)
    };
    // Long prompts came first, then short ones.
    let queued = [200, 201, 50, 51, 52, 53, 54, 55, 56, 57];
    for (config, expected) in [
        // One queue: in the order they came.
        (window(1), queued.to_vec()),
        // Two lanes, the long one 150 tokens ahead by the prompt under way: the short
        // lane goes until it has passed it, and then the two take turns by tokens, a
        // long prompt for every four short ones.
        (
            lanes.clone(),
            vec![50, 51, 52, 200, 53, 54, 55, 56, 201, 57],
        ),
        // The same with affinity, for prompts nothing holds.
        (
            PullConfig {
                affinity: Some(patient()),
                ..lanes
            },
            vec![50, 51, 52, 200, 53, 54, 55, 56, 201, 57],
        ),
    ] {
        // One worker that prefills one request at a time.
        let policy = policy(config);
        let workers = plain(&[P]);
        let (_, _, _, under_way) = select(&policy, &workers, 150).await;
        let waiting = queue(&policy, &workers, &queued).await;
        drop(under_way);
        assert_eq!(order(waiting).await, expected);
    }
}

#[tokio::test]
async fn a_lane_is_owed_nothing_for_the_time_it_had_no_request() {
    let config = PullConfig {
        lanes: vec![100],
        ..window(1)
    };
    let policy = policy(config);
    let workers = plain(&[P]);
    // Five long prompts, one after the other, while no short one waits.
    for _ in 0..5 {
        let (_, _, _, lease) = select(&policy, &workers, 200).await;
        drop(lease);
    }
    // The short lane starts where the long lane's last grant started (800 tokens),
    // not at 0: the long prompt (at 1000) goes once the short lane has passed it,
    // after four short prompts, and not after all of them.
    let (_, _, _, under_way) = select(&policy, &workers, 50).await;
    let waiting = queue(&policy, &workers, &[200, 51, 52, 53, 54, 55, 56]).await;
    drop(under_way);
    assert_eq!(order(waiting).await, [51, 52, 53, 200, 54, 55, 56]);
}

#[tokio::test]
async fn the_queue_s_size_bounds_its_lanes_together() {
    let config = PullConfig {
        queue_size: 2,
        lanes: vec![100],
        ..window(1)
    };
    let policy = policy(config);
    let workers = plain(&[P]);
    let (_, _, _, under_way) = select(&policy, &workers, 50).await;
    let waiting = queue(&policy, &workers, &[50, 200]).await;
    for tokens in [50, 200] {
        let (selected, branch, ..) = select(&policy, &workers, tokens).await;
        assert_eq!((selected, branch), (None, QUEUE_FULL));
    }
    drop(under_way);
    // The short lane was granted the prompt under way: the long one goes first.
    assert_eq!(order(waiting).await, [200, 50]);
}

#[tokio::test]
async fn a_worker_whose_instance_does_not_pull_is_bounded_by_the_window() {
    let policy = policy(window(100));
    let workers = plain(&[P, Q]);
    let mut leases = Vec::new();
    // 100 against 100 (in turn), 40 against 100, 40 against 40 (in turn), 40 against -20.
    for expected in [0, 1, 0, 1] {
        let (selected, branch, _, lease) = select(&policy, &workers, 60).await;
        assert_eq!((selected, branch), (Some(expected), "window"));
        leases.push(lease.unwrap());
    }
    assert_eq!(counted(&workers), [(2, 120), (2, 120)]);
    let waiting = selecting(&policy, &workers, 60);
    settle().await;
    assert!(!waiting.is_finished());
    // Q's first prefill ends: Q is under its window again.
    leases[1].prefill_complete();
    let (selected, ..) = taken(waiting).await;
    assert_eq!(selected, Some(1));
}

#[tokio::test]
async fn an_instance_that_pulls_and_says_nothing_gets_nothing() {
    let config = PullConfig {
        queue_timeout: Duration::from_millis(100),
        ..PullConfig::default()
    };
    let policy = policy(config);
    let workers = ranks(P, 1);
    let link = PullLink::open(policy.board(), P);
    let (selected, branch, _, lease) = select(&policy, &workers, 10).await;
    assert_eq!((selected, branch), (None, QUEUE_TIMEOUT));
    assert!(lease.is_none());
    assert_eq!(counted(&workers), [(0, 0)]);
    // Its Session ended: it is bounded by the window, as one that never pulled.
    link.closed();
    let (selected, branch, _, lease) = select(&policy, &workers, 10).await;
    assert_eq!((selected, branch), (Some(0), "window"));
    drop(lease);
}

#[tokio::test]
async fn a_full_queue_refuses_and_a_request_that_gives_up_leaves_it() {
    let config = PullConfig {
        queue_size: 1,
        ..window(100)
    };
    let policy = policy(config);
    let workers = plain(&[P]);
    let (_, _, _, lease) = select(&policy, &workers, 100).await;
    let waiting = selecting(&policy, &workers, 100);
    settle().await;
    let (selected, branch, _, refused) = select(&policy, &workers, 100).await;
    assert_eq!((selected, branch), (None, QUEUE_FULL));
    assert!(refused.is_none());
    // The waiting request's caller goes away: its place is free, and it takes no worker.
    waiting.abort();
    let _ = waiting.await;
    let next = selecting(&policy, &workers, 100);
    settle().await;
    assert!(!next.is_finished());
    drop(lease);
    let (selected, _, _, lease) = taken(next).await;
    assert_eq!(selected, Some(0));
    assert_eq!(counted(&workers), [(1, 100)]);
    drop(lease);
    assert_eq!(counted(&workers), [(0, 0)]);
}

#[tokio::test]
async fn an_unhealthy_worker_is_passed_over_and_taken_again_once_healthy() {
    let policy = policy(window(100));
    let workers = plain(&[P, Q]);
    workers[0].set_healthy(false);
    let (first, _, _, a) = select(&policy, &workers, 100).await;
    assert_eq!(first, Some(1));
    // Q is full and P unhealthy: the request waits, and goes to P once it is healthy,
    // which no event announces.
    let waiting = selecting(&policy, &workers, 100);
    settle().await;
    assert!(!waiting.is_finished());
    workers[0].set_healthy(true);
    let (selected, ..) = taken(waiting).await;
    assert_eq!(selected, Some(0));
    drop(a);
}

#[tokio::test]
async fn a_request_without_tokens_is_charged_by_its_text() {
    let policy = policy(window(100));
    let workers = plain(&[P]);
    let info = SelectWorkerInfo {
        request_text: Some("twelve bytes"),
        ..Default::default()
    };
    let (selected, decision, lease) = policy.select_tracked(&workers, &info).await;
    assert_eq!((selected, decision.prefill_tokens), (Some(0), Some(3)));
    assert_eq!(counted(&workers), [(1, 3)]);
    drop(lease);
    // One that is not followed counts nothing past its selection.
    let (selected, decision) = policy.select_with_decision(&workers, &info).await;
    assert_eq!((selected, decision.branch), (Some(0), "window"));
    assert_eq!(counted(&workers), [(0, 0)]);
}

#[tokio::test]
async fn a_placement_says_why_the_queue_let_a_request_go() {
    let config = PullConfig {
        queue_size: 1,
        queue_timeout: Duration::from_millis(300),
        ..window(100)
    };
    let policy = policy(config);
    let workers = vec![make_prefill_http(P, "m", None)];
    let tokens = vec![7u32; 100];
    let descriptor = make_descriptor(Some("m"), None, Some(&tokens), None);
    let placed = apply_policy(&workers, policy.as_ref(), &descriptor, None).await;
    let placed = placed.expect("the worker has room");
    assert!(placed.lease.as_ref().is_some_and(RouteLease::counts_load));

    let apply = |policy: Arc<PullPolicy>, workers: Vec<Arc<dyn Worker>>| async move {
        let tokens = vec![7u32; 100];
        let descriptor = make_descriptor(Some("m"), None, Some(&tokens), None);
        let placed = apply_policy(&workers, policy.as_ref(), &descriptor, None).await;
        placed.map(|placed| placed.worker.url().to_string())
    };
    let waiting = tokio::spawn(apply(policy.clone(), workers.clone()));
    settle().await;
    let refused = apply(policy.clone(), workers.clone()).await;
    assert_eq!(refused, Err(PlacementError::QueueFull));
    let waited = timeout(HANG, waiting).await.unwrap().unwrap();
    assert_eq!(waited, Err(PlacementError::QueueTimeout));
}

// -- affinity ----------------------------------------------------------------------------

fn affine(affinity: AffinityConfig) -> PullConfig {
    PullConfig {
        affinity: Some(affinity),
        ..PullConfig::default()
    }
}

/// A long wait for the best rank, for the tests that do not look at it.
fn patient() -> AffinityConfig {
    AffinityConfig {
        max_wait: HANG,
        ..AffinityConfig::default()
    }
}

/// `length` tokens no other `seed`'s prompt starts with.
fn tokens(seed: u32, length: u32) -> Vec<u32> {
    (0..length).map(|at| seed * 1_000_000 + at).collect()
}

/// What a selection decided: the worker, the branch, the prefill tokens charged, the
/// hit ratio estimated on the worker and the longest any candidate offered.
type Decided = (
    Option<usize>,
    &'static str,
    Option<usize>,
    Option<f64>,
    Option<f64>,
);

async fn pick(
    policy: &PullPolicy,
    workers: &[Arc<dyn Worker>],
    prompt: &[u32],
) -> (Decided, Option<RouteLease>) {
    let info = SelectWorkerInfo {
        tokens: Some(prompt),
        ..Default::default()
    };
    let selecting = policy.select_tracked(workers, &info);
    let (selected, d, lease) = timeout(HANG, selecting).await.expect("the select hung");
    let decided = (
        selected,
        d.branch,
        d.prefill_tokens,
        d.estimated_hit_ratio,
        d.match_ratio,
    );
    (decided, lease)
}

fn picking(
    policy: &Arc<PullPolicy>,
    workers: &[Arc<dyn Worker>],
    prompt: Vec<u32>,
) -> JoinHandle<(Decided, Option<RouteLease>)> {
    let (policy, workers) = (policy.clone(), workers.to_vec());
    tokio::spawn(async move { pick(&policy, &workers, &prompt).await })
}

async fn picked(selection: JoinHandle<(Decided, Option<RouteLease>)>) -> (Decided, RouteLease) {
    let selection = timeout(HANG, selection).await;
    let (decided, lease) = selection.expect("the selection never ended").unwrap();
    (decided, lease.expect("a granted request has a lease"))
}

/// Two ranks of P that pull, and a prompt of 1024 tokens prefilled on rank 0.
async fn held_on_rank_0(
    config: AffinityConfig,
) -> (Arc<PullPolicy>, Vec<Arc<dyn Worker>>, PullLink, RouteLease) {
    let policy = policy(affine(config));
    let workers = ranks(P, 2);
    let link = PullLink::open(policy.board(), P);
    link.read(0, [(0, said(10_000, 8, 0)), (1, said(10_000, 8, 0))]);
    // Nothing holds it, and the ranks are equal: the first.
    let (decided, lease) = pick(&policy, &workers, &tokens(1, 1024)).await;
    assert_eq!(decided, (Some(0), "cold", Some(1024), Some(0.0), Some(0.0)));
    let lease = lease.unwrap();
    assert_eq!(lease.cached_tokens(), None);
    lease.prefill_complete();
    (policy, workers, link, lease)
}

#[tokio::test]
async fn affinity_grants_a_request_to_the_rank_that_holds_its_prefix() {
    let (policy, workers, _link, _first) = held_on_rank_0(patient()).await;
    // Rank 0 prefills the 256 tokens past the prefix. Rank 1 would load the prefix
    // from the store, and a token loaded costs a fifth of one computed:
    // 256 against 256 + 1024 / 5.
    let (decided, lease) = pick(&policy, &workers, &tokens(1, 1280)).await;
    assert_eq!(
        decided,
        (Some(0), "holder", Some(256), Some(0.8), Some(0.8))
    );
    // The rank is charged what it prefills, and told the reuse expected of it.
    assert_eq!(counted(&workers), [(2, 256), (0, 0)]);
    let lease = lease.unwrap();
    assert_eq!(lease.cached_tokens(), Some(1024));
    // A prompt nothing holds goes by what the ranks have ahead: rank 1 has nothing.
    let (decided, _cold) = pick(&policy, &workers, &tokens(2, 512)).await;
    assert_eq!(decided, (Some(1), "cold", Some(512), Some(0.0), Some(0.0)));
    drop(lease);
}

#[tokio::test]
async fn affinity_keeps_a_request_for_its_rank_and_grants_the_one_behind_it() {
    let (policy, workers, link, _first) = held_on_rank_0(patient()).await;
    // Rank 0 has no room and little ahead: 100 + 256 there, against 256 + 1024 / 5
    // on rank 1.
    link.read(0, [(0, said(0, 8, 100)), (1, said(10_000, 8, 0))]);
    let waiting = picking(&policy, &workers, tokens(1, 1280));
    settle().await;
    assert!(!waiting.is_finished());
    // A prompt nothing holds, behind it: rank 1 takes it at once.
    let (decided, _cold) = pick(&policy, &workers, &tokens(2, 512)).await;
    assert_eq!(decided, (Some(1), "cold", Some(512), Some(0.0), Some(0.0)));
    assert!(!waiting.is_finished());
    // Rank 0 has room again.
    link.read(0, [(0, said(10_000, 8, 0)), (1, said(10_000, 8, 512))]);
    let (decided, _lease) = picked(waiting).await;
    assert_eq!(
        decided,
        (Some(0), "holder", Some(256), Some(0.8), Some(0.8))
    );
}

#[tokio::test]
async fn affinity_moves_a_request_off_a_rank_with_too_much_ahead() {
    // With a store the workers share, the other rank loads the prefix; without one
    // it computes the whole prompt.
    let shared = AffinityConfig::default().tier;
    for (tier, decided, cached) in [
        (
            shared,
            (Some(1), "hit", Some(256), Some(0.8), Some(0.8)),
            Some(1024),
        ),
        (
            TierProfile::NONE,
            (Some(1), "cold", Some(1280), Some(0.0), Some(0.8)),
            None,
        ),
    ] {
        let config = AffinityConfig { tier, ..patient() };
        let (policy, workers, link, _first) = held_on_rank_0(config).await;
        // 5000 + 256 on rank 0, against at most 1280 on rank 1.
        link.read(0, [(0, said(0, 8, 5000)), (1, said(10_000, 8, 0))]);
        let (moved, lease) = pick(&policy, &workers, &tokens(1, 1280)).await;
        assert_eq!(moved, decided);
        assert_eq!(lease.unwrap().cached_tokens(), cached);
    }
}

#[tokio::test]
async fn affinity_lets_a_request_that_waited_long_enough_go_by_room_alone() {
    let config = AffinityConfig {
        max_wait: Duration::from_millis(100),
        ..AffinityConfig::default()
    };
    let (policy, workers, link, _first) = held_on_rank_0(config).await;
    link.read(0, [(0, said(0, 8, 100)), (1, said(10_000, 8, 0))]);
    let waiting = picking(&policy, &workers, tokens(1, 1280));
    settle().await;
    assert!(!waiting.is_finished());
    // Rank 0 says nothing new: rank 1, which has room, loads the prefix.
    let (decided, _lease) = picked(waiting).await;
    assert_eq!(
        decided,
        (Some(1), "overdue", Some(256), Some(0.8), Some(0.8))
    );
}

#[tokio::test]
async fn affinity_charges_a_request_the_prefix_whose_producer_left() {
    let policy = policy(affine(patient()));
    let workers = ranks(P, 2);
    let link = PullLink::open(policy.board(), P);
    link.read(0, [(0, said(10_000, 8, 0)), (1, said(10_000, 8, 0))]);
    let (_, first) = pick(&policy, &workers, &tokens(1, 1024)).await;
    // The prefix is still being prefilled on rank 0: a request that follows it there
    // reuses it once it is computed (1024 ahead + 256), and no store has it yet for
    // rank 1 (1280). Equal: the rank that holds it.
    let (decided, second) = pick(&policy, &workers, &tokens(1, 1280)).await;
    assert_eq!(
        decided,
        (Some(0), "holder", Some(256), Some(0.8), Some(0.8))
    );
    assert_eq!(counted(&workers), [(2, 1280), (0, 0)]);
    // The first leaves before it prefilled it: the second computes it all.
    drop(first);
    assert_eq!(counted(&workers), [(1, 1280), (0, 0)]);
    drop(second);
    assert_eq!(counted(&workers), [(0, 0), (0, 0)]);
    // Nothing of it is held anywhere now.
    let (decided, _lease) = pick(&policy, &workers, &tokens(1, 1280)).await;
    assert_eq!((decided.1, decided.2), ("cold", Some(1280)));
}

/// The KV event index's hits by worker URL, and the prompts routed to each worker.
#[derive(Debug, Default)]
struct Events {
    hits: std::sync::Mutex<Vec<(&'static str, u32)>>,
    routed: std::sync::Mutex<Vec<(usize, String)>>,
}

impl PrefixMatchProvider for Events {
    fn match_workers(&self, _tokens: &[u32], workers: &[Arc<dyn Worker>]) -> Vec<Option<u32>> {
        let hits = self.hits.lock().unwrap();
        let hit = |w: &Arc<dyn Worker>| hits.iter().find(|(url, _)| *url == w.url());
        workers
            .iter()
            .map(|w| hit(w).map(|&(_, hit)| hit))
            .collect()
    }

    fn on_routed(&self, tokens: &[u32], worker: &dyn Worker) {
        let routed = (tokens.len(), worker.url().to_string());
        self.routed.lock().unwrap().push(routed);
    }
}

#[tokio::test]
async fn affinity_reads_the_device_caches_from_kv_events_while_a_request_waits() {
    // Two workers that do not pull, each bounded to 30 prefill tokens in flight.
    let config = PullConfig {
        fallback_window_tokens: 30,
        ..affine(patient())
    };
    let policy = policy(config);
    let events = Arc::new(Events::default());
    *events.hits.lock().unwrap() = vec![(P, 0), (Q, 960)];
    policy.set_kv_events(events.clone());
    let workers = plain(&[P, Q]);
    // Q's device cache holds 960 of the 1000 tokens.
    let (decided, first) = pick(&policy, &workers, &tokens(1, 1000)).await;
    assert_eq!(
        decided,
        (Some(1), "holder", Some(40), Some(0.96), Some(0.96))
    );
    // A worker that does not pull is told no reuse.
    assert_eq!(first.as_ref().unwrap().cached_tokens(), None);
    assert_eq!(counted(&workers), [(0, 0), (1, 40)]);
    // The same prompt again: Q is over its window, and the request waits for it.
    let waiting = picking(&policy, &workers, tokens(1, 1000));
    settle().await;
    assert!(!waiting.is_finished());
    // Meanwhile P's device cache has taken the prompt in: 8 to prefill there, against
    // 40 ahead and 8 on Q.
    *events.hits.lock().unwrap() = vec![(P, 992), (Q, 960)];
    let (decided, _second) = picked(waiting).await;
    assert_eq!(decided, (Some(0), "hit", Some(8), Some(0.992), Some(0.992)));
    let routed = events.routed.lock().unwrap().clone();
    assert_eq!(routed, [(1000, Q.to_string()), (1000, P.to_string())]);
}

/// The ranks' reuse reports, by worker URL.
#[derive(Debug, Default)]
struct Reports {
    reuse: std::sync::Mutex<Vec<(String, u64, u32)>>,
    generation: std::sync::atomic::AtomicU64,
}

impl Reports {
    /// The rank of `worker` reused `reused` tokens of the request sent as `id`.
    fn reused(&self, worker: &Arc<dyn Worker>, id: &str, reused: u32) {
        let report = (worker.url().to_string(), request_key(id), reused);
        self.reuse.lock().unwrap().push(report);
        self.generation
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
}

impl PrefixMatchProvider for Reports {
    fn match_workers(&self, _tokens: &[u32], workers: &[Arc<dyn Worker>]) -> Vec<Option<u32>> {
        vec![None; workers.len()]
    }

    fn reuse_generation(&self) -> u64 {
        self.generation.load(std::sync::atomic::Ordering::SeqCst)
    }

    fn take_reuse(&self, worker: &str) -> Vec<(u64, u32)> {
        let mut reuse = self.reuse.lock().unwrap();
        let (taken, kept) = reuse.drain(..).partition(|(url, ..)| url == worker);
        *reuse = kept;
        taken
            .into_iter()
            .map(|(_, key, reused)| (key, reused))
            .collect()
    }
}

/// Two ranks of P that pull and report their reuse, a prompt of 1024 tokens prefilled
/// on rank 0, and its next turn of 1280 granted there on the 1024 it holds, sent as
/// `turn-2`.
async fn a_turn_on_the_rank_that_holds_its_prefix() -> (
    Arc<PullPolicy>,
    Arc<Reports>,
    Vec<Arc<dyn Worker>>,
    PullLink,
    RouteLease,
) {
    let policy = policy(affine(patient()));
    let reports = Arc::new(Reports::default());
    policy.set_kv_events(reports.clone());
    let workers = ranks(P, 2);
    let link = PullLink::open(policy.board(), P);
    link.read(0, [(0, said(10_000, 8, 0)), (1, said(10_000, 8, 0))]);
    let (_, first) = pick(&policy, &workers, &tokens(1, 1024)).await;
    drop(first.inspect(RouteLease::prefill_complete));
    let (decided, second) = pick(&policy, &workers, &tokens(1, 1280)).await;
    assert_eq!(
        (decided.0, decided.1, decided.2),
        (Some(0), "holder", Some(256))
    );
    let second = second.unwrap();
    second.sent("turn-2");
    assert_eq!(counted(&workers), [(1, 256), (0, 0)]);
    (policy, reports, workers, link, second)
}

#[tokio::test]
async fn affinity_keeps_its_record_when_a_rank_reused_what_the_grant_counted_on() {
    let (policy, reports, workers, link, _second) =
        a_turn_on_the_rank_that_holds_its_prefix().await;
    // A report of a request nobody granted, and one of the reuse counted on: an engine
    // may back off a block.
    reports.reused(&workers[0], "nobody", 0);
    reports.reused(&workers[0], "turn-2", 1008);
    // Rank 0 has too much ahead: rank 1 still loads the prefix from the store.
    link.read(0, [(0, said(0, 8, 5000)), (1, said(10_000, 8, 0))]);
    assert_eq!(counted(&workers), [(1, 256), (0, 0)]);
    let (decided, _third) = pick(&policy, &workers, &tokens(1, 1280)).await;
    assert_eq!(
        (decided.0, decided.1, decided.2),
        (Some(1), "hit", Some(256))
    );
}

#[tokio::test]
async fn affinity_corrects_its_record_and_the_charge_when_a_rank_reused_less() {
    let (policy, reports, workers, link, second) = a_turn_on_the_rank_that_holds_its_prefix().await;
    // Rank 0 had evicted the prefix, and loaded nothing of it: the request prefills all
    // 1280 tokens there, which count against the rank until its figures count them.
    reports.reused(&workers[0], "turn-2", 0);
    link.read(0, [(0, said(10_000, 8, 0)), (1, said(10_000, 8, 0))]);
    assert_eq!(counted(&workers), [(1, 1280), (0, 0)]);
    assert_eq!(
        policy.board().room(P, Some(0), Instant::now()),
        open(8720, 7, 1280)
    );
    // A report of the same request again changes nothing.
    reports.reused(&workers[0], "turn-2", 0);
    link.read(0, [(0, said(0, 8, 5000)), (1, said(10_000, 8, 0))]);
    assert_eq!(counted(&workers), [(1, 1280), (0, 0)]);
    // The store's copy is not counted on either: rank 1 would compute the prompt.
    let (decided, third) = pick(&policy, &workers, &tokens(1, 1280)).await;
    assert_eq!(
        (decided.0, decided.1, decided.2),
        (Some(1), "cold", Some(1280))
    );
    drop((second, third));
    assert_eq!(counted(&workers), [(0, 0), (0, 0)]);
}

// -- preload -----------------------------------------------------------------------------

/// Affinity that grants a request that loads 4096 tokens ahead of its rank's room,
/// `requests` of them at most on a rank.
fn preloading(requests: usize) -> AffinityConfig {
    AffinityConfig {
        preload: Some(PreloadConfig {
            min_tokens: 4096,
            requests,
        }),
        ..patient()
    }
}

/// Two ranks of P that pull and report their reuse, and the prompts of `prompts`
/// (seed, length) prefilled on rank 0, which the store has since.
async fn stored(
    config: AffinityConfig,
    prompts: &[(u32, u32)],
) -> (
    Arc<PullPolicy>,
    Arc<Reports>,
    Vec<Arc<dyn Worker>>,
    PullLink,
) {
    let policy = policy(affine(config));
    let reports = Arc::new(Reports::default());
    policy.set_kv_events(reports.clone());
    let workers = ranks(P, 2);
    let link = PullLink::open(policy.board(), P);
    link.read(0, [(0, said(100_000, 8, 0)), (1, said(0, 8, 0))]);
    for &(seed, length) in prompts {
        let (decided, lease) = pick(&policy, &workers, &tokens(seed, length)).await;
        assert_eq!((decided.0, decided.1), (Some(0), "cold"));
        drop(lease.inspect(RouteLease::prefill_complete));
    }
    (policy, reports, workers, link)
}

#[tokio::test]
async fn preload_grants_a_request_that_loads_its_prefix_ahead_of_its_rank_s_room() {
    let (policy, _reports, workers, link) = stored(preloading(1), &[(1, 8192), (2, 8192)]).await;
    // No rank has room. Rank 0 holds both prefixes and has much ahead; rank 1 would
    // load them: 100 + 256 + 8192 / 5 there, against 50 000 + 256.
    link.read(0, [(0, said(0, 8, 50_000)), (1, said(0, 8, 100))]);
    let (decided, first) = pick(&policy, &workers, &tokens(1, 8448)).await;
    assert_eq!(
        (decided.0, decided.1, decided.2),
        (Some(1), "preload", Some(256))
    );
    let first = first.unwrap();
    assert_eq!(first.cached_tokens(), Some(8192));
    // It counts on the rank as any granted request does.
    assert_eq!(counted(&workers), [(0, 0), (1, 256)]);
    assert_eq!(
        policy.board().room(P, Some(1), Instant::now()),
        open(-256, 7, 356)
    );
    // One at a time on a rank: the next waits until the rank has prefilled the first.
    let waiting = picking(&policy, &workers, tokens(2, 8448));
    settle().await;
    assert!(!waiting.is_finished());
    first.prefill_complete();
    let (decided, _second) = picked(waiting).await;
    assert_eq!(
        (decided.0, decided.1, decided.2),
        (Some(1), "preload", Some(256))
    );
}

#[tokio::test]
async fn preload_counts_a_request_until_its_rank_reports_it_started() {
    let (policy, reports, workers, link) = stored(preloading(1), &[(1, 8192), (2, 8192)]).await;
    let figures = [(0, said(0, 8, 50_000)), (1, said(0, 8, 100))];
    link.read(0, figures);
    let (decided, first) = pick(&policy, &workers, &tokens(1, 8448)).await;
    assert_eq!((decided.0, decided.1), (Some(1), "preload"));
    first.as_ref().unwrap().sent("first");
    let waiting = picking(&policy, &workers, tokens(2, 8448));
    settle().await;
    assert!(!waiting.is_finished());
    // The rank started the first's prefill, on the prefix it loaded.
    reports.reused(&workers[1], "first", 8192);
    link.read(0, figures);
    let (decided, _second) = picked(waiting).await;
    assert_eq!((decided.0, decided.1), (Some(1), "preload"));
    assert_eq!(counted(&workers), [(0, 0), (2, 512)]);
}

#[tokio::test]
async fn preload_leaves_in_the_queue_what_has_no_load_to_start_or_no_slot() {
    let (policy, _reports, workers, link) = stored(preloading(4), &[(1, 8192), (3, 2048)]).await;
    // The rank that holds the prefix is the best and has no room: nothing to load.
    link.read(0, [(0, said(0, 8, 100)), (1, said(0, 8, 100))]);
    let held = picking(&policy, &workers, tokens(1, 8448));
    settle().await;
    assert!(!held.is_finished());
    // With rank 0 that far behind it is best on rank 1, which loads its prefix and has
    // no slot for it. Behind it, a load under --pull-preload-min-tokens.
    link.read(0, [(0, said(0, 8, 50_000)), (1, said(0, 0, 100))]);
    let small = picking(&policy, &workers, tokens(3, 2304));
    settle().await;
    assert!(!held.is_finished() && !small.is_finished());
    // Slots: the first goes, and the small load still waits for room.
    link.read(0, [(0, said(0, 8, 50_000)), (1, said(0, 2, 100))]);
    let (decided, _lease) = picked(held).await;
    assert_eq!(
        (decided.0, decided.1, decided.2),
        (Some(1), "preload", Some(256))
    );
    settle().await;
    assert!(!small.is_finished());
    link.read(0, [(0, said(0, 8, 50_000)), (1, said(10_000, 8, 100))]);
    let (decided, _lease) = picked(small).await;
    assert_eq!(
        (decided.0, decided.1, decided.2),
        (Some(1), "hit", Some(256))
    );
}

#[tokio::test]
async fn affinity_forgets_a_removed_worker() {
    let policy = policy(affine(patient()));
    let workers = plain(&[P, Q]);
    let (decided, lease) = pick(&policy, &workers, &tokens(1, 1024)).await;
    assert_eq!((decided.0, decided.1), (Some(0), "cold"));
    lease.unwrap().prefill_complete();
    let (decided, _) = pick(&policy, &workers, &tokens(1, 1024)).await;
    assert_eq!((decided.0, decided.1), (Some(0), "holder"));
    policy.remove_worker_by_url(P);
    // The index keeps nothing of what only P held.
    let (decided, _) = pick(&policy, &workers, &tokens(1, 1280)).await;
    assert_eq!((decided.1, decided.2), ("cold", Some(1280)));
}

#[tokio::test]
async fn affinity_reuses_nothing_for_a_prompt_it_cannot_name() {
    let (policy, workers, _link, _first) = held_on_rank_0(patient()).await;
    // The same prompt with an image, and one that comes as text.
    let prompt = tokens(1, 1024);
    for info in [
        SelectWorkerInfo {
            tokens: Some(&prompt),
            carries_media: true,
            ..Default::default()
        },
        SelectWorkerInfo {
            request_text: Some("twelve bytes"),
            ..Default::default()
        },
    ] {
        let (selected, decision, lease) = policy.select_tracked(&workers, &info).await;
        assert_eq!((selected, decision.branch), (Some(0), "cold"));
        assert_eq!(decision.match_ratio, None);
        assert_eq!(lease.unwrap().cached_tokens(), None);
    }
}
