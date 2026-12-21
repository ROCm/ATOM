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
    let prompt = vec![7u32; tokens];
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
        (lanes, vec![50, 51, 52, 200, 53, 54, 55, 56, 201, 57]),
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
