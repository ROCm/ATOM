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
