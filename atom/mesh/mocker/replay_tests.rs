// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! The trace driver against servers in this process: a server that keeps what it is
//! sent, and virtual workers in cache mode, which stand where the router would.

use std::{
    convert::Infallible,
    path::PathBuf,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};

use axum::{
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{sse::Event, IntoResponse, Response, Sse},
    routing::{get, post},
    Json, Router,
};
use futures_util::{stream, StreamExt};
use serde_json::{json, Value};
use tokio::sync::mpsc;
use xxhash_rust::xxh3::xxh3_64;

use crate::{
    cache_model,
    replay::{replay, start, Blocks, Generate, Pace, Replay, Row, Sent, Summary},
    service_model::{tests::table, Calibration},
    trace::{
        tests::{header, small, turn},
        Context, Tokens, Trace, Turn,
    },
    EngineConfig, MockCase, ServiceConfig, VirtualWorker,
};

/// A server of `/generate` that keeps the headers and the body of every request. It
/// answers with as many sevens as the request asks for, `gap` after the request came: a
/// stream starts at once and ends with the answer. A prompt that ends in 500 gets that
/// status, and one that ends in 404 an answer without ids; one that ends in 600 is
/// answered after three gaps. Its `/metrics` counts the requests that came and those it
/// has answered.
#[derive(Clone, Default)]
pub(crate) struct Echo {
    pub(crate) seen: Arc<Mutex<Vec<(HeaderMap, Value)>>>,
    pub(crate) answered: Arc<AtomicUsize>,
    pub(crate) gap: Duration,
    /// The requests it is answering, and the most it was answering at a time.
    pub(crate) flying: Arc<AtomicUsize>,
    pub(crate) most: Arc<AtomicUsize>,
}

async fn generate(
    State(echo): State<Echo>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    let prompt: Vec<u32> = serde_json::from_value(body["input_ids"].clone()).unwrap();
    let asked = body["sampling_params"]["max_new_tokens"].as_u64().unwrap() as usize;
    echo.seen.lock().unwrap().push((headers, body.clone()));
    let usage = json!({"prompt_tokens": prompt.len(), "completion_tokens": asked,
        "cached_tokens": prompt.len() / 2});
    let answer = match prompt.last() {
        Some(500) => return (StatusCode::INTERNAL_SERVER_ERROR, "broken").into_response(),
        Some(404) => json!({"text": "no ids"}),
        _ => json!({"text": "", "output_ids": vec![7; asked], "meta_info": usage}),
    };
    let flying = echo.flying.fetch_add(1, Ordering::Relaxed) + 1;
    echo.most.fetch_max(flying, Ordering::Relaxed);
    let slow = if prompt.last() == Some(&600) { 3 } else { 1 };
    let answered = async move {
        tokio::time::sleep(echo.gap * slow).await;
        echo.answered.fetch_add(1, Ordering::Relaxed);
        echo.flying.fetch_sub(1, Ordering::Relaxed);
        answer
    };
    if body["stream"] == true {
        let last = stream::once(answered);
        let events = stream::iter([json!({"text": ""})]).chain(last);
        let events = events.map(|event| Event::default().data(event.to_string()));
        let done = stream::iter([Event::default().data("[DONE]")]);
        return Sse::new(events.chain(done).map(Ok::<_, Infallible>)).into_response();
    }
    Json(answered.await).into_response()
}

impl Echo {
    /// Starts the server and returns its URL.
    pub(crate) async fn start(&self) -> String {
        let metrics = |State(echo): State<Echo>| async move {
            let came = echo.seen.lock().unwrap().len();
            let answered = echo.answered.load(Ordering::Relaxed);
            format!("mesh_requests_total {came}\nmesh_answered_total {answered}\n")
        };
        let app = Router::new()
            .route("/generate", post(generate))
            .route("/metrics", get(metrics));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let app = app.with_state(self.clone());
        tokio::spawn(async move { axum::serve(listener, app).await });
        url
    }
}

/// A URL nothing listens on, for as long as the tests run: its port is bound, so that no
/// server of another test gets it, and refuses connections.
pub(crate) async fn nowhere() -> String {
    let socket = tokio::net::TcpSocket::new_v4().unwrap();
    socket.bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let url = format!("http://{}", socket.local_addr().unwrap());
    std::mem::forget(socket);
    url
}

pub(crate) fn to(url: &str, pace: Pace) -> Replay {
    Replay {
        url: url.into(),
        pace,
        speedup: 1.0,
        stream: true,
        duration: None,
        timeout: Duration::from_secs(30),
        block_tokens: None,
        repeat: false,
        start: None,
        seed: 0,
    }
}

/// Plays a trace, and returns its requests in the order they were sent. A replay that
/// does not end fails its test.
pub(crate) async fn play(trace: &Trace, replay_: Replay) -> (Vec<Sent>, Summary) {
    let (sink, mut sent) = mpsc::unbounded_channel();
    let playing = replay(Arc::new(trace.clone()), replay_, Box::new(Generate), sink);
    let summary = tokio::time::timeout(Duration::from_secs(60), playing).await;
    let summary = summary.expect("the replay ends");
    let mut requests = Vec::new();
    while let Some(request) = sent.recv().await {
        requests.push(request);
    }
    requests.sort_by_key(|request| request.row.t_start_ms);
    (requests, summary.unwrap())
}

fn ids(requests: &[Sent]) -> Vec<&str> {
    requests
        .iter()
        .map(|request| request.row.request_id.as_str())
        .collect()
}

/// Every request carries its id and its session, a sub-agent's its parent too, and the
/// prompt the trace says: the prompt before it, the answer that got, the new tokens. The
/// row has the usage of the response, and of a stream the time to its first event.
#[tokio::test]
async fn a_request_carries_its_session_and_the_prompt_that_follows_the_answer() {
    let echo = Echo {
        gap: Duration::from_millis(60),
        ..Default::default()
    };
    let url = echo.start().await;
    let trace = small();
    let (requests, summary) = play(&trace, to(&url, Pace::Closed { lanes: 1 })).await;
    // The sub-agent follows the turn that spawns it, and the session's next turn waits.
    assert_eq!(ids(&requests), ["a.0", "a.1", "a-1.0", "a-1.1", "a.2"]);
    assert_eq!(
        (
            summary.sent,
            summary.failed,
            summary.unsent,
            &summary.failure
        ),
        (5, 0, 0, &None)
    );
    let seen = echo.seen.lock().unwrap().clone();
    let header = |request: usize, name: &str| {
        let value = seen[request].0.get(name);
        value.map(|value| value.to_str().unwrap().to_string())
    };
    let names = [
        "x-request-id",
        "x-session-id",
        "x-dynamo-session-id",
        "x-dynamo-parent-session-id",
    ];
    assert_eq!(
        names.map(|name| header(0, name)),
        [Some("a.0".into()), Some("a".into()), Some("a".into()), None]
    );
    assert_eq!(
        names.map(|name| header(2, name)),
        ["a-1.0", "a-1", "a-1", "a"].map(|value| Some(value.to_string()))
    );
    // What the trace says the prompts are, with the server's sevens as the answers.
    let (parent, child) = (&trace.sessions[0], &trace.sessions[1]);
    let mut context = Context::default();
    let mut expected = vec![context.prompt(&parent.turns[0], 1000).to_vec()];
    context.answered(&[7; 3]);
    expected.push(context.prompt(&parent.turns[1], 1000).to_vec());
    context.answered(&[7; 2]);
    let mut spawned = context.clone();
    expected.push(spawned.prompt(&child.turns[0], 1000).to_vec());
    spawned.answered(&[7; 2]);
    expected.push(spawned.prompt(&child.turns[1], 1000).to_vec());
    expected.push(context.prompt(&parent.turns[2], 1000).to_vec());
    let asked = [3, 2, 2, 1, 1];
    for (index, (request, prompt)) in requests.iter().zip(&expected).enumerate() {
        let body = &seen[index].1;
        assert_eq!(
            body["input_ids"],
            json!(prompt),
            "{}",
            request.row.request_id
        );
        assert_eq!(body["sampling_params"]["max_new_tokens"], asked[index]);
        assert_eq!(body["stream"], true);
        let row = &request.row;
        let usage = (row.prompt_tokens, row.cached_tokens, row.output_tokens);
        let tokens = prompt.len() as u64;
        assert_eq!(usage, (Some(tokens), Some(tokens / 2), Some(asked[index])));
        // The stream's last event comes after the gap, which the server sleeps, and its
        // first no later.
        let (first, whole) = (row.ttft_ms.unwrap(), row.e2e_ms.unwrap());
        assert!(first <= whole && whole >= 60.0, "{first} {whole}");
        assert_eq!((row.status, row.turn), (200, [0, 1, 0, 1, 2][index]));
    }
    // The first event comes at once, the gap before the last: timed at the first, not
    // at the end. One of the five requests is enough to tell, so that a runner that
    // stalls for half the gap during the others does not fail the test.
    let early = |request: &Sent| request.row.ttft_ms.unwrap() < request.row.e2e_ms.unwrap() - 30.0;
    assert!(requests.iter().any(early), "{requests:?}");
    assert_eq!(requests[2].row.parent_session.as_deref(), Some("a"));
    assert_eq!(requests[0].row.parent_session, None);

    // A plain response has no first token to time.
    let plain = Replay {
        stream: false,
        ..to(&url, Pace::Open)
    };
    let (requests, _) = play(&trace, plain).await;
    assert_eq!(ids(&requests), ["a.0", "a.1", "a-1.0", "a-1.1", "a.2"]);
    assert!(requests
        .iter()
        .all(|request| request.row.ttft_ms.is_none() && request.row.e2e_ms >= Some(60.0)));
    assert_eq!(echo.seen.lock().unwrap()[5].1["stream"], false);
}

fn fixture(name: &str) -> MockCase {
    let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures");
    MockCase::from_fixture(fixtures.join(name)).unwrap()
}

/// A virtual worker in cache mode, in place of the router.
async fn worker(config: EngineConfig) -> (VirtualWorker, String) {
    let mut worker = VirtualWorker::new(fixture("http_regular_generate.json")).with_engine(config);
    let url = worker.start().await.unwrap();
    (worker, url)
}

/// Over the turns of a session a worker reuses what the trace says the prompts share:
/// the prompt and the answer of the turn before, a prefix of them after a cut, and for a
/// sub-agent what it keeps of its parent. The chains the driver reports are the chains
/// of those prompts, each as a prefix of the one before and what it adds.
#[tokio::test]
async fn the_prompts_of_a_session_go_on_with_the_answers_of_the_worker() {
    let config = EngineConfig {
        block_tokens: 4,
        ..Default::default()
    };
    let (mut worker, url) = worker(config).await;
    let chained = Replay {
        block_tokens: Some(4),
        ..to(&url, Pace::Closed { lanes: 1 })
    };
    let (requests, summary) = play(&small(), chained).await;
    assert_eq!(summary.failure, None);
    let reused = |request: &Sent| {
        (
            request.row.prompt_tokens.unwrap(),
            request.row.cached_tokens.unwrap(),
        )
    };
    // a.0: 10 tokens, new. a.1: the 10 and the 3 of the answer fill 3 blocks of 4.
    // a-1.0 keeps 12 tokens of its parent's 20; a-1.1 goes on with its own 14 + 2.
    // a.2 keeps the first prompt alone: its third block no longer ends with the answer.
    let expected = [(10, 0), (18, 12), (14, 12), (17, 16), (14, 8)];
    assert_eq!(requests.iter().map(reused).collect::<Vec<_>>(), expected);
    assert_eq!(ids(&requests), ["a.0", "a.1", "a-1.0", "a-1.1", "a.2"]);

    let blocks: Vec<&Blocks> = requests
        .iter()
        .map(|request| request.blocks.as_ref().unwrap())
        .collect();
    let shape = |blocks: &&Blocks| (blocks.after.clone(), blocks.keep, blocks.append.len());
    let after = |id: &str| Some(id.to_string());
    let shapes = [
        (None, 0, 2),
        (after("a.0"), 2, 2),
        (after("a.1"), 3, 0),
        (after("a-1.0"), 3, 1),
        (after("a.1"), 2, 1),
    ];
    assert_eq!(blocks.iter().map(shape).collect::<Vec<_>>(), shapes);
    // The hashes are the router's of the prompt: of the first, 8 tokens of a run and 1, 2.
    let mut first = Vec::new();
    Tokens::Run { seed: 1, tokens: 8 }.append_to(&mut first, 1000);
    first.extend([1, 2]);
    assert_eq!(blocks[0].append, cache_model::chain(&first, 4));
    let stats = worker.engine().unwrap().stats()[0];
    assert_eq!(
        (stats.requests, stats.prompt_tokens, stats.cached_tokens),
        (5, 73, 48)
    );
    worker.stop().await;
}

/// Two sessions of two turns, the second arriving 30 ms after the first, with 40 ms to
/// think before each second turn.
fn two_sessions() -> Trace {
    let prompt = |seed: u64| vec![Tokens::Run { seed, tokens: 600 }];
    let first = |session: &str, at_ms: u64, seed: u64| Turn {
        at_ms: Some(at_ms),
        ..turn(session, 0, prompt(seed), 2)
    };
    let second = |session: &str, seed: u64| Turn {
        think_ms: Some(40),
        ..turn(session, 1, prompt(seed), 2)
    };
    let turns = vec![
        first("x", 0, 1),
        second("x", 2),
        first("y", 30, 3),
        second("y", 4),
    ];
    Trace::new(header(), turns).unwrap()
}

/// A worker that takes over each request the times of `table`.
async fn timed_worker(table: Calibration) -> (VirtualWorker, String) {
    let service = ServiceConfig {
        serving: table.fingerprint.clone(),
        table,
    };
    worker(EngineConfig {
        service: Some(service),
        ..Default::default()
    })
    .await
}

/// In a closed loop a turn leaves its think time after the turn before it was answered,
/// and a lane takes its next session when the one before has ended: a worker that takes
/// 150 ms longer over a first token delays every later arrival of the lane by that much
/// per request. In an open loop a session starts at its offset whatever the worker takes.
#[tokio::test]
async fn in_a_closed_loop_a_slower_worker_delays_the_arrivals_of_the_lane() {
    let slow = Calibration {
        decode_first_step_ms: 155.0,
        ..table()
    };
    // The arrivals of x.1, y.0 and y.1 after that of x.0, in milliseconds.
    let mut arrivals = Vec::new();
    for (table, pace) in [
        (table(), Pace::Closed { lanes: 1 }),
        (slow.clone(), Pace::Closed { lanes: 1 }),
        (table(), Pace::Open),
        (slow, Pace::Open),
    ] {
        let (mut worker, url) = timed_worker(table).await;
        let (requests, summary) = play(&two_sessions(), to(&url, pace)).await;
        worker.stop().await;
        assert_eq!((summary.sent, summary.failed), (4, 0));
        let row = |id: &str| {
            requests
                .iter()
                .find(|request| request.row.request_id == id)
                .unwrap()
                .row
                .clone()
        };
        let ended = |row: &Row| row.t_start_ms as f64 + row.e2e_ms.unwrap();
        let (x0, x1, y0, y1) = (row("x.0"), row("x.1"), row("y.0"), row("y.1"));
        // A second turn leaves 40 ms after the first has ended, and not before.
        for (first, second) in [(&x0, &x1), (&y0, &y1)] {
            let thought = second.t_start_ms as f64 - ended(first);
            assert!((39.0..120.0).contains(&thought), "{pace:?} {thought}");
        }
        if pace != Pace::Open {
            assert!(
                y0.t_start_ms as f64 >= ended(&x1) - 1.0,
                "the lane was not free"
            );
        }
        arrivals.push([&x1, &y0, &y1].map(|row| (row.t_start_ms - x0.t_start_ms) as f64));
    }
    let [fast, slow, open, open_slow] = &arrivals[..] else {
        panic!("four runs");
    };
    // Each request before an arrival took 150 ms longer: one, two and three of them.
    for (requests, (fast, slow)) in fast.iter().zip(slow).enumerate() {
        let later = slow - fast;
        let expected = 150.0 * (requests + 1) as f64;
        assert!(
            (expected - 60.0..expected + 120.0).contains(&later),
            "{fast} {slow}"
        );
    }
    // In an open loop the second session arrives at its offset, 30 ms, either way.
    for arrivals in [open, open_slow] {
        assert!((29.0..160.0).contains(&arrivals[1]), "{arrivals:?}");
    }
    assert!(open_slow[0] - open[0] > 90.0, "{open:?} {open_slow:?}");
}

/// In an open loop a session starts at its offset and a turn that has an offset leaves
/// at it, the speed-up dividing both; in a closed loop a turn leaves when what it
/// follows has ended, and a session when a lane is free.
#[tokio::test]
async fn in_an_open_loop_a_turn_leaves_at_its_offset() {
    let url = Echo::default().start().await;
    let at = |session: &str, index: usize, at_ms: u64| Turn {
        at_ms: Some(at_ms),
        ..turn(session, index, vec![Tokens::Ids(vec![1])], 1)
    };
    let turns = vec![at("x", 0, 0), at("x", 1, 240), at("y", 0, 120)];
    let trace = Trace::new(header(), turns).unwrap();
    let after = |requests: &[Sent]| {
        let start = |id: &str| {
            requests
                .iter()
                .find(|request| request.row.request_id == id)
                .unwrap()
                .row
                .t_start_ms
        };
        ["x.1", "y.0"].map(|id| start(id) - start("x.0"))
    };
    // Offsets are from the start of the replay, a little before the first request: under
    // the load of a whole test suite, tens of milliseconds before.
    let [second, other] = after(&play(&trace, to(&url, Pace::Open)).await.0);
    assert!(
        (175..330).contains(&second) && (55..210).contains(&other),
        "{second} {other}"
    );
    let twice = Replay {
        speedup: 2.0,
        ..to(&url, Pace::Open)
    };
    let [second, other] = after(&play(&trace, twice).await.0);
    assert!(
        (70..210).contains(&second) && (10..105).contains(&other),
        "{second} {other}"
    );
    // One lane: the second turn follows the first at once, and y waits for its arrival.
    let (requests, _) = play(&trace, to(&url, Pace::Closed { lanes: 1 })).await;
    let [second, other] = after(&requests);
    assert!(
        second < 90 && (55..210).contains(&other),
        "{second} {other}"
    );
    assert_eq!(ids(&requests), ["x.0", "x.1", "y.0"]);
}

/// A replay that is given up, as a scenario gives one up when a process of its fleet
/// ends, stops with whoever awaited it: its lanes and the sessions its turns spawned send
/// nothing more and report nothing more. Here every turn but the first of each session
/// thinks for a minute, and a spawned session's request is answered after a minute.
#[tokio::test]
async fn a_replay_that_is_given_up_sends_nothing_more() {
    let echo = Echo {
        gap: Duration::from_secs(20),
        ..Default::default()
    };
    let url = echo.start().await;
    let slow = |session: &str, index: usize| Turn {
        think_ms: Some(60_000),
        ..turn(session, index, vec![Tokens::Ids(vec![1, 2, 3])], 1)
    };
    let child = Turn {
        parent: Some("x".into()),
        parent_turn: Some(0),
        beside: true,
        ..turn("x-1", 0, vec![Tokens::Ids(vec![4, 600])], 1)
    };
    let turns = vec![
        slow("x", 0),
        slow("x", 1),
        child,
        slow("y", 0),
        slow("y", 1),
    ];
    let trace = Arc::new(Trace::new(header(), turns).unwrap());
    let (sink, mut sent) = mpsc::unbounded_channel();
    let replay_ = to(&url, Pace::Closed { lanes: 2 });
    let mut playing = Box::pin(replay(trace, replay_, Box::new(Generate), sink));
    // Until the first turns and the spawned session's are with the server.
    let came = async {
        while echo.seen.lock().unwrap().len() < 3 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };
    tokio::select! {
        _ = &mut playing => panic!("the replay ended"),
        _ = tokio::time::timeout(Duration::from_secs(30), came) => {}
    }
    assert_eq!(echo.seen.lock().unwrap().len(), 3);
    drop(playing);
    // The channel closes when the last task of the replay is gone, long before any
    // of them would have ended; no request was answered, so none is reported.
    let closed = tokio::time::timeout(Duration::from_secs(15), sent.recv()).await;
    assert_eq!(closed.expect("the tasks of the replay end"), None);
    assert_eq!(echo.seen.lock().unwrap().len(), 3);
}

/// A turn that is not answered ends its session: the turns after it are not sent, the
/// other sessions go on, and the replay says what failed. A turn that would leave after
/// the duration is not sent either.
#[tokio::test]
async fn a_failed_turn_ends_its_session_and_the_duration_ends_the_replay() {
    let url = Echo::default().start().await;
    let one = |session: &str, index: usize, last: u32| Turn {
        think_ms: Some(150),
        ..turn(session, index, vec![Tokens::Ids(vec![1, 2, last])], 1)
    };
    let turns = vec![
        one("x", 0, 3),
        one("x", 1, 500),
        one("x", 2, 3),
        one("y", 0, 3),
        one("y", 1, 404),
        one("y", 2, 3),
        one("z", 0, 3),
        one("z", 1, 3),
    ];
    let trace = Trace::new(header(), turns).unwrap();
    let (requests, summary) = play(&trace, to(&url, Pace::Closed { lanes: 3 })).await;
    let mut sent = ids(&requests);
    sent.sort_unstable();
    assert_eq!(sent, ["x.0", "x.1", "y.0", "y.1", "z.0", "z.1"]);
    assert_eq!((summary.sent, summary.failed, summary.unsent), (6, 2, 2));
    let failure = summary.failure.unwrap();
    assert!(
        failure == "x.1: status 500: broken"
            || failure.starts_with("y.1: the response has no answer"),
        "{failure}"
    );
    let row = |id: &str| {
        requests
            .iter()
            .find(|request| request.row.request_id == id)
            .unwrap()
            .row
            .clone()
    };
    let refused = row("x.1");
    assert_eq!(
        (
            refused.status,
            refused.ttft_ms,
            refused.e2e_ms,
            refused.prompt_tokens
        ),
        (500, None, None, None)
    );
    let unanswered = row("y.1");
    // Status 200 without an answer is no answered row: no status 200, no latency.
    assert_eq!(
        (
            unanswered.status,
            unanswered.e2e_ms,
            unanswered.prompt_tokens
        ),
        (0, None, None)
    );

    // After 75 ms no turn leaves: the second turns, which think for 150 ms, are not sent.
    let short = Replay {
        duration: Some(Duration::from_millis(75)),
        ..to(&url, Pace::Closed { lanes: 3 })
    };
    let (requests, summary) = play(&trace, short).await;
    assert_eq!(
        (requests.len(), summary.sent, summary.failed, summary.unsent),
        (3, 3, 0, 5)
    );
    // Four times as fast, a think time is 37.5 ms: the second turns leave in time.
    let fast = Replay {
        speedup: 4.0,
        duration: Some(Duration::from_millis(75)),
        ..to(&url, Pace::Closed { lanes: 3 })
    };
    assert_eq!(play(&trace, fast).await.1.sent, 6);

    // Nothing listens: the request is not sent, and its status is 0.
    let (requests, summary) = play(&trace, to(&nowhere().await, Pace::Open)).await;
    assert_eq!((summary.sent, summary.failed, summary.unsent), (3, 3, 5));
    assert!(requests
        .iter()
        .all(|request| request.row.status == 0 && request.row.e2e_ms.is_none()));
    assert!(summary.failure.unwrap().contains("not sent"));
    let none = Replay {
        speedup: 0.0,
        ..to(&url, Pace::Open)
    };
    let (sink, _sent) = mpsc::unbounded_channel();
    assert!(replay(Arc::new(trace), none, Box::new(Generate), sink)
        .await
        .is_err());
}

/// The row of the request `id`.
fn row(requests: &[Sent], id: &str) -> Row {
    let found = requests.iter().find(|request| request.row.request_id == id);
    found
        .unwrap_or_else(|| panic!("no request {id}"))
        .row
        .clone()
}

/// The prompt the server got with the request `id`.
fn prompt_of(echo: &Echo, id: &str) -> Vec<u32> {
    let seen = echo.seen.lock().unwrap();
    let named = |(headers, _): &&(HeaderMap, Value)| headers["x-request-id"] == id;
    let (_, body) = seen
        .iter()
        .find(named)
        .unwrap_or_else(|| panic!("no request {id}"));
    serde_json::from_value(body["input_ids"].clone()).unwrap()
}

/// Three sessions of two turns. A first prompt is 8 tokens every play of the trace
/// shares and 8 of the session's own.
fn shared_and_own() -> Trace {
    let shared = Tokens::Shared {
        shared: Box::new(Tokens::Run { seed: 1, tokens: 8 }),
    };
    let own = |seed: u64| Tokens::Run { seed, tokens: 8 };
    let session = |name: &str, seed: u64| {
        vec![
            turn(name, 0, vec![shared.clone(), own(seed)], 2),
            turn(name, 1, vec![own(seed + 100)], 2),
        ]
    };
    let turns = [session("x", 10), session("y", 20), session("z", 30)].concat();
    Trace::new(header(), turns).unwrap()
}

/// With `repeat` a lane that is free takes the next session, and after the last the first
/// again, until the duration ends: there are as many sessions in flight as lanes, no more
/// and, but for the moment between two, no fewer. A session that is played again is a new
/// one, `<session>~<play>`, with the tokens every play shares and others of its own.
#[tokio::test]
async fn a_free_lane_plays_the_next_session_until_the_duration_ends() {
    let echo = Echo {
        gap: Duration::from_millis(25),
        ..Default::default()
    };
    let url = echo.start().await;
    let trace = shared_and_own();
    let repeated = Replay {
        repeat: true,
        duration: Some(Duration::from_millis(420)),
        ..to(&url, Pace::Closed { lanes: 5 })
    };
    let (requests, summary) = play(&trace, repeated).await;
    assert_eq!((summary.failure.clone(), summary.failed), (None, 0));
    assert_eq!(summary.sent, requests.len());

    // The sessions, each with its turns in order: the plays of x, y and z in turn.
    let mut sessions: Vec<(String, Vec<usize>)> = Vec::new();
    for request in &requests {
        let row = &request.row;
        match sessions.iter_mut().find(|(name, _)| *name == row.session) {
            Some((_, turns)) => turns.push(row.turn),
            None => sessions.push((row.session.clone(), vec![row.turn])),
        }
    }
    assert_eq!(summary.plays, sessions.len());
    assert!(sessions.len() >= 12, "{} plays", sessions.len());
    for (name, turns) in &sessions {
        assert!(*turns == [0] || *turns == [0, 1], "{name} {turns:?}");
    }
    // Five lanes on three sessions: x and y are played a second time from the start.
    let first: Vec<&str> = sessions[..5]
        .iter()
        .map(|(name, _)| name.as_str())
        .collect();
    let mut first_sorted = first.clone();
    first_sorted.sort_unstable();
    assert_eq!(first_sorted, ["x", "x~1", "y", "y~1", "z"]);
    // The plays of a session are numbered from 1 without a gap.
    for root in ["x", "y", "z"] {
        let play = |(name, _): &(String, Vec<usize>)| match name.split_once('~') {
            Some((of, play)) if of == root => Some(play.parse::<usize>().unwrap()),
            None if name == root => Some(0),
            _ => None,
        };
        let mut plays: Vec<usize> = sessions.iter().filter_map(play).collect();
        plays.sort_unstable();
        assert_eq!(plays, (0..plays.len()).collect::<Vec<_>>(), "{root}");
        assert!(plays.len() >= 3, "{root} {plays:?}");
    }
    // A cut play lacks its second turn, and that is what was not sent.
    let cut = sessions
        .iter()
        .filter(|(_, turns)| turns.len() == 1)
        .count();
    assert_eq!(summary.unsent, cut);

    // As many requests in flight as lanes at most, and the lanes are busy: the requests
    // took more than half of five lanes' time between them. Lanes that took their
    // sessions one after the other would have a fifth of it; what the lanes lack of the
    // whole is the moment between two requests and the end of the last play of each.
    assert_eq!(echo.most.load(Ordering::Relaxed), 5);
    let start = |request: &Sent| request.row.t_start_ms as f64;
    let end = |request: &Sent| start(request) + request.row.e2e_ms.unwrap();
    let span = requests.iter().map(end).fold(0.0, f64::max) - start(&requests[0]);
    let busy: f64 = requests
        .iter()
        .map(|request| request.row.e2e_ms.unwrap())
        .sum();
    assert!(busy >= 0.5 * 5.0 * span, "{busy} of {span}");
    // No turn left after the duration.
    let last = start(requests.last().unwrap()) - start(&requests[0]);
    assert!((250.0..470.0).contains(&last), "{last}");

    // A play's prompts: what all plays share, then tokens no other play has.
    let (x, again, third) = (
        prompt_of(&echo, "x.0"),
        prompt_of(&echo, "x~1.0"),
        prompt_of(&echo, "x~2.0"),
    );
    let mut written = Context::default();
    assert_eq!(x, written.prompt(&trace.sessions[0].turns[0], 1000));
    assert_eq!((x.len(), again.len(), third.len()), (16, 16, 16));
    assert_eq!((&again[..8], &third[..8]), (&x[..8], &x[..8]));
    let own = |prompt: &[u32]| prompt[8..].to_vec();
    assert!(own(&x) != own(&again) && own(&x) != own(&third) && own(&again) != own(&third));
    assert_ne!(own(&prompt_of(&echo, "y~1.0")), own(&again));
    // Within a play the session goes on as it does in the first: its second prompt is
    // the first, the answer and the play's own tokens.
    let second = prompt_of(&echo, "x~1.1");
    assert_eq!(second[..18], [again.as_slice(), &[7, 7]].concat()[..]);
    assert_eq!(second.len(), 26);
    assert_ne!(second[18..], prompt_of(&echo, "x.1")[18..]);
    {
        let headers = echo.seen.lock().unwrap();
        let named = |(headers, _): &&(HeaderMap, Value)| headers["x-request-id"] == "x~1.1";
        assert_eq!(headers.iter().find(named).unwrap().0["x-session-id"], "x~1");
    }

    // What the duration cuts off a play is counted as not sent. With 300 ms to think
    // before a second turn a play takes 350 ms, and 500 ms end in every lane's second
    // play, long after its first turn and long before its second: ten plays, five of
    // them without their second turn.
    let mut slow = shared_and_own();
    for session in &mut slow.sessions {
        session.turns[1].think_ms = Some(300);
    }
    let cut = Replay {
        repeat: true,
        duration: Some(Duration::from_millis(500)),
        ..to(&url, Pace::Closed { lanes: 5 })
    };
    let (_, summary) = play(&slow, cut).await;
    assert_eq!((summary.plays, summary.sent, summary.unsent), (10, 15, 5));
}

/// A worker's cache holds of a later play what every play shares, and nothing of the
/// plays before it: the first prompt of a session that is played again reuses the shared
/// run alone, and its second prompt its own first.
#[tokio::test]
async fn a_later_play_reuses_what_all_plays_share_and_nothing_else() {
    let config = EngineConfig {
        block_tokens: 4,
        ..Default::default()
    };
    let (mut worker, url) = worker(config).await;
    let shared = Tokens::Shared {
        shared: Box::new(Tokens::Run {
            seed: 1,
            tokens: 16,
        }),
    };
    let run = |seed: u64, tokens: usize| Tokens::Run { seed, tokens };
    let turns = vec![
        turn("x", 0, vec![shared, run(2, 16)], 2),
        turn("x", 1, vec![run(3, 8)], 2),
    ];
    let trace = Trace::new(header(), turns).unwrap();
    let repeated = Replay {
        repeat: true,
        duration: Some(Duration::from_millis(150)),
        block_tokens: Some(4),
        ..to(&url, Pace::Closed { lanes: 1 })
    };
    let (requests, summary) = play(&trace, repeated).await;
    worker.stop().await;
    assert_eq!(summary.failure, None);
    assert!(summary.plays >= 3, "{} plays", summary.plays);
    let reused = |id: &str| {
        let row = row(&requests, id);
        (row.prompt_tokens.unwrap(), row.cached_tokens.unwrap())
    };
    // The first play computes everything; its second prompt has the first and the answer.
    assert_eq!((reused("x.0"), reused("x.1")), ((32, 0), (42, 32)));
    for play in 1..summary.plays {
        if requests
            .iter()
            .any(|request| request.row.request_id == format!("x~{play}.1"))
        {
            let first = reused(&format!("x~{play}.0"));
            let second = reused(&format!("x~{play}.1"));
            assert_eq!((first, second), ((32, 16), (42, 32)), "play {play}");
        }
    }
    // The chains say the same: a later play's first request starts a chain of its own,
    // whose first four blocks are those of the first play's.
    let blocks = |id: &str| {
        let found = requests.iter().find(|request| request.row.request_id == id);
        found.unwrap().blocks.clone().unwrap()
    };
    let (first, later) = (blocks("x.0"), blocks("x~1.0"));
    assert_eq!(
        (later.after.clone(), later.keep, later.append.len()),
        (None, 0, 8)
    );
    assert_eq!(later.append[..4], first.append[..4]);
    assert!(later.append[4..]
        .iter()
        .all(|hash| !first.append.contains(hash)));
}

/// Two sessions of six turns, a turn every 100 ms of the trace and 200 ms to think, and
/// a session of one turn. x's second, third and fifth turns spawn a sub-agent each, which
/// starts 100 ms later; y's third prompt ends in 600, which the server takes three times
/// as long over.
fn six_turns(timed: bool) -> Trace {
    let one = |session: &str, index: usize, seed: u64| Turn {
        at_ms: (timed || index == 0).then_some(100 * index as u64),
        think_ms: Some(200),
        ..turn(session, index, vec![Tokens::Run { seed, tokens: 4 }], 3)
    };
    let spawned = |session: &str, parent_turn: usize, seed: u64| Turn {
        parent: Some("x".into()),
        parent_turn: Some(parent_turn),
        keep: Some(0),
        think_ms: Some(100),
        ..turn(session, 0, vec![Tokens::Run { seed, tokens: 4 }], 2)
    };
    let mut turns: Vec<Turn> = (0..6)
        .map(|index| one("x", index, 10 + index as u64))
        .collect();
    turns.push(spawned("x-early", 1, 30));
    turns.push(spawned("x-warm", 2, 31));
    turns.push(spawned("x-late", 4, 32));
    turns.extend((0..6).map(|index| one("y", index, 20 + index as u64)));
    turns[11].append = vec![Tokens::Ids(vec![1, 2, 3, 600])];
    turns.push(turn("z", 0, vec![Tokens::Ids(vec![9])], 1));
    Trace::new(header(), turns).unwrap()
}

/// With a `start` a lane's first session starts within it: the turn before the point is
/// sent for one token, with the prompt it has in the trace, and when every lane has the
/// answer to that the session goes on from the next turn, after the rest of its think
/// time. The turns before, and the sub-agents of the turns up to the point, are not sent.
#[tokio::test]
async fn a_lane_starts_within_its_session_after_a_warm_up_request() {
    for timed in [true, false] {
        let echo = Echo {
            gap: Duration::from_millis(30),
            ..Default::default()
        };
        let url = echo.start().await;
        let trace = six_turns(timed);
        // Half way: between the third turn (200 ms, or number 2) and the fourth.
        let within = Replay {
            start: Some((0.5, 0.5)),
            ..to(&url, Pace::Closed { lanes: 3 })
        };
        let (requests, summary) = play(&trace, within).await;
        assert_eq!(summary.failure, None, "{timed}");
        let mut sent = ids(&requests);
        let mut warm_ups = sent[..2].to_vec();
        warm_ups.sort_unstable();
        assert_eq!(warm_ups, ["x.2", "y.2"]);
        sent.sort_unstable();
        // Not the turns before, nor the sub-agents of x's second and third turns.
        let expected = [
            "x-late.0", "x.2", "x.3", "x.4", "x.5", "y.2", "y.3", "y.4", "y.5", "z.0",
        ];
        assert_eq!(sent, expected);
        assert_eq!((summary.sent, summary.unsent, summary.plays), (10, 0, 3));

        // The warm-up request: the prompt of the third turn, as the trace gives it after
        // two answers of the client's own, for one token.
        let session = &trace.sessions[0];
        let mut context = Context::default();
        for (index, turn) in session.turns[..2].iter().enumerate() {
            context.prompt(turn, 1000);
            let mut answer = Vec::new();
            let seed = xxh3_64(format!("x.{index}").as_bytes());
            Tokens::Run { seed, tokens: 3 }.append_to(&mut answer, 1000);
            context.answered(&answer);
        }
        let warm = context.prompt(&session.turns[2], 1000).to_vec();
        assert_eq!((warm.len(), prompt_of(&echo, "x.2")), (18, warm.clone()));
        let asked = |id: &str| {
            let seen = echo.seen.lock().unwrap();
            let named = |(headers, _): &&(HeaderMap, Value)| headers["x-request-id"] == id;
            seen.iter().find(named).unwrap().1["sampling_params"]["max_new_tokens"].clone()
        };
        assert_eq!((asked("x.2"), asked("x.3")), (json!(1), json!(3)));
        // The session goes on with the one token the warm-up request was answered with.
        let next = prompt_of(&echo, "x.3");
        let so_far = [warm.as_slice(), &[7]].concat();
        assert_eq!((next.len(), &next[..19]), (23, &so_far[..]));

        // y's warm-up request takes 90 ms, x's 30. Every lane goes on when both have
        // their answers: x and y half a think time later, 100 ms, and z, which starts
        // with its first turn, at once.
        let (x, y) = (row(&requests, "x.2"), row(&requests, "y.2"));
        let ended = |row: &Row| row.t_start_ms as f64 + row.e2e_ms.unwrap();
        let warmed = ended(&y);
        assert!(warmed - ended(&x) > 45.0, "{} {warmed}", ended(&x));
        for id in ["x.3", "y.3"] {
            let waited = row(&requests, id).t_start_ms as f64 - warmed;
            assert!((90.0..170.0).contains(&waited), "{timed} {id} {waited}");
        }
        let waited = row(&requests, "z.0").t_start_ms as f64 - warmed;
        assert!((-2.0..60.0).contains(&waited), "{timed} z.0 {waited}");
        // The replay says when that was.
        let said = summary.warmed_unix_ms.unwrap() as f64 - x.t_start_ms as f64;
        assert!((89.0..180.0).contains(&said), "{said}");
        assert_eq!(
            row(&requests, "x-late.0").parent_session.as_deref(),
            Some("x")
        );
    }

    // The duration counts from the answers to the warm-up requests, 90 ms in: the fourth
    // turns leave 100 ms later and are answered after 30 more, and the fifth are due 200
    // ms on, 330 ms after the warm-up and 420 ms after the start. With 400 ms from the
    // warm-up they are sent; with 400 ms from the start they would not be. The sub-agent
    // of x's fifth turn is due 460 ms after the warm-up.
    let echo = Echo {
        gap: Duration::from_millis(30),
        ..Default::default()
    };
    let url = echo.start().await;
    let short = Replay {
        start: Some((0.5, 0.5)),
        duration: Some(Duration::from_millis(400)),
        ..to(&url, Pace::Closed { lanes: 3 })
    };
    let (requests, summary) = play(&six_turns(true), short).await;
    let mut sent = ids(&requests);
    sent.sort_unstable();
    assert_eq!(sent, ["x.2", "x.3", "x.4", "y.2", "y.3", "y.4", "z.0"]);
    // x's sixth turn and the sub-agent before it, and y's sixth.
    assert_eq!((summary.sent, summary.unsent), (7, 3));
}

/// Where a lane starts is drawn from the replay's seed, the lane and the session: the
/// same for the same three, within the range the replay names, and at the session's
/// first turn when the range is its beginning.
#[test]
fn where_a_lane_starts_is_drawn_from_the_seed_within_the_range() {
    let trace = six_turns(true);
    let (x, y) = (&trace.sessions[0], &trace.sessions[4]);
    let range = |least: f64, most: f64, seed: u64| Replay {
        start: Some((least, most)),
        seed,
        ..to("http://nowhere", Pace::Closed { lanes: 1 })
    };
    let at = |replay: &Replay, lane: usize| start(replay, x, lane).map(|start| start.warm);
    // Between 0.2 and 0.9 of 500 ms: the point is in 100..450 ms, the turn after it one
    // of the second to the sixth, the warm-up one of the first five.
    let drawn: Vec<Option<usize>> = (0..64).map(|lane| at(&range(0.2, 0.9, 0), lane)).collect();
    assert!(
        drawn.iter().all(|warm| warm.is_some_and(|warm| warm <= 4)),
        "{drawn:?}"
    );
    let distinct: std::collections::HashSet<_> = drawn.iter().collect();
    assert!(distinct.len() >= 4, "{drawn:?}");
    let again: Vec<Option<usize>> = (0..64).map(|lane| at(&range(0.2, 0.9, 0), lane)).collect();
    assert_eq!(drawn, again);
    let other: Vec<Option<usize>> = (0..64).map(|lane| at(&range(0.2, 0.9, 1), lane)).collect();
    assert_ne!(drawn, other);
    let of_y: Vec<_> = (0..64)
        .map(|lane| start(&range(0.2, 0.9, 0), y, lane))
        .collect();
    let of_x: Vec<_> = (0..64)
        .map(|lane| start(&range(0.2, 0.9, 0), x, lane))
        .collect();
    assert_ne!(of_x, of_y);
    // The share of the think time that is left is what is left of the gap to the turn.
    let half = start(&range(0.5, 0.5, 0), x, 0).unwrap();
    assert_eq!((half.warm, half.wait), (2, 0.5));
    let late = start(&range(0.75, 0.75, 0), x, 0).unwrap();
    assert_eq!((late.warm, late.wait), (3, 0.25));
    // Where the turns have times the point is a time: half way through a session whose
    // last turn comes after 5 s is before that turn, not before the fourth.
    let mut late = x.clone();
    late.turns[5].at_ms = Some(5000);
    let half = start(&range(0.5, 0.5, 0), &late, 0).unwrap();
    assert_eq!(half.warm, 4);
    assert!((half.wait - 2500.0 / 4600.0).abs() < 1e-9, "{}", half.wait);
    // At a turn's own time the turn is the next one, with nothing left to wait.
    let on = start(&range(0.6, 0.6, 0), x, 0).unwrap();
    assert_eq!((on.warm, on.wait), (2, 0.0));
    let end = start(&range(1.0, 1.0, 0), x, 0).unwrap();
    assert_eq!((end.warm, end.wait), (4, 0.0));
    // The beginning is no start within the session, and neither is a session of a turn.
    assert_eq!(start(&range(0.0, 0.0, 0), x, 0), None);
    assert_eq!(start(&range(0.5, 0.5, 0), &trace.sessions[1], 0), None);
    assert_eq!(start(&to("http://nowhere", Pace::Open), x, 0), None);
}

/// A replay that cannot be played as it is asked is refused.
#[tokio::test]
async fn a_replay_that_cannot_repeat_or_start_as_asked_is_refused() {
    let refused = |asked: Replay| async move {
        let (sink, _sent) = mpsc::unbounded_channel();
        let trace = Arc::new(six_turns(true));
        let refused = replay(trace, asked, Box::new(Generate), sink).await;
        refused.unwrap_err().to_string()
    };
    let closed = || to("http://nowhere", Pace::Closed { lanes: 2 });
    let endless = Replay {
        repeat: true,
        ..closed()
    };
    assert!(refused(endless)
        .await
        .contains("a closed loop with a duration"));
    let open = Replay {
        repeat: true,
        duration: Some(Duration::from_secs(1)),
        ..to("http://nowhere", Pace::Open)
    };
    assert!(refused(open)
        .await
        .contains("a closed loop with a duration"));
    for start in [(0.5, 0.25), (-0.1, 0.5), (0.5, 1.5), (f64::NAN, 0.5)] {
        let within = Replay {
            start: Some(start),
            ..closed()
        };
        assert!(
            refused(within).await.contains("between two shares"),
            "{start:?}"
        );
    }
    let open = Replay {
        start: Some((0.25, 0.75)),
        ..to("http://nowhere", Pace::Open)
    };
    assert!(refused(open).await.contains("of a closed loop"));
}

/// When a request began and when its answer had come, in unix milliseconds.
pub(crate) fn span(requests: &[Sent], id: &str) -> (f64, f64) {
    let row = row(requests, id);
    let began = row.t_start_ms as f64;
    (began, began + row.e2e_ms.unwrap())
}

/// A session that a turn spawns begins when the turn has its answer, and starts from the
/// context with that answer; one that runs beside the turn begins when the turn is sent,
/// and starts from its prompt. The session's next turn waits for both.
#[tokio::test]
async fn a_spawned_session_begins_with_its_turns_answer_or_beside_the_turn() {
    let echo = Echo {
        gap: Duration::from_millis(200),
        ..Default::default()
    };
    let url = echo.start().await;
    let one =
        |session: &str, index: usize| turn(session, index, vec![Tokens::Ids(vec![1, 2, 3])], 1);
    let spawned = |session: &str| Turn {
        parent: Some("a".into()),
        parent_turn: Some(0),
        think_ms: Some(50),
        ..one(session, 0)
    };
    let beside = Turn {
        beside: true,
        ..spawned("b")
    };
    // One that keeps nothing of its parent's context and starts as it does all the same.
    let fresh = Turn {
        keep: Some(0),
        append: vec![Tokens::Ids(vec![1, 2, 3, 9])],
        ..spawned("c")
    };
    let turns = vec![one("a", 0), one("a", 1), beside, fresh];
    let trace = Trace::new(header(), turns).unwrap();
    let chained = Replay {
        block_tokens: Some(1),
        ..to(&url, Pace::Closed { lanes: 1 })
    };
    let (requests, summary) = play(&trace, chained).await;
    assert_eq!((summary.sent, summary.failed, summary.unsent), (4, 0, 0));
    let (first, second) = (span(&requests, "a.0"), span(&requests, "a.1"));
    let (beside, after) = (span(&requests, "b.0"), span(&requests, "c.0"));
    // 50 ms after the turn was sent, while it is answered, and 50 ms after its answer.
    let waited = (beside.0 - first.0, after.0 - first.1);
    assert!(
        (45.0..150.0).contains(&waited.0) && (45.0..150.0).contains(&waited.1),
        "{waited:?}"
    );
    assert_eq!(echo.most.load(Ordering::Relaxed), 2);
    assert!(
        second.0 >= beside.1 - 2.0 && second.0 >= after.1 - 2.0,
        "{second:?} {beside:?} {after:?}"
    );
    assert_eq!(prompt_of(&echo, "b.0"), [1, 2, 3, 1, 2, 3]);
    assert_eq!(prompt_of(&echo, "c.0"), [1, 2, 3, 9]);
    assert_eq!(prompt_of(&echo, "a.1"), [1, 2, 3, 7, 1, 2, 3]);
    // Each one's chain is stated against that of the turn that spawns it.
    let blocks = |id: &str| {
        let sent = requests.iter().find(|request| request.row.request_id == id);
        let blocks = sent.unwrap().blocks.clone().unwrap();
        (blocks.after, blocks.keep, blocks.append.len())
    };
    let after = Some("a.0".to_string());
    assert_eq!(blocks("b.0"), (after.clone(), 3, 3));
    assert_eq!(blocks("c.0"), (after, 3, 1));
}

/// A session with a parent, of requests that end in `last` each.
fn spawned_by(session: &str, parent_turn: usize, last: &[u32]) -> Vec<Turn> {
    let one =
        |(index, last): (usize, &u32)| turn(session, index, vec![Tokens::Ids(vec![1, *last])], 1);
    let mut turns: Vec<Turn> = last.iter().enumerate().map(one).collect();
    turns[0].parent = Some("a".into());
    turns[0].parent_turn = Some(parent_turn);
    turns
}

/// A turn waits for the sessions that name it, and for no other: a session that names a
/// later turn runs beside the turns before that one, and a detached session beside all
/// the turns that follow. The play ends, and its lane is free, when the last of the
/// sessions it spawned has ended.
#[tokio::test]
async fn a_turn_waits_for_the_sessions_that_name_it_and_a_play_for_all() {
    let echo = Echo {
        gap: Duration::from_millis(100),
        ..Default::default()
    };
    let url = echo.start().await;
    let mut turns: Vec<Turn> = (0..4)
        .map(|index| turn("a", index, vec![Tokens::Ids(vec![1, 2])], 1))
        .collect();
    // Spawned by the first turn, 300 ms long, and waited for by the third.
    let mut later = spawned_by("b", 0, &[600]);
    later[0].join_turn = Some(2);
    // Spawned by the second turn and waited for by none: 300 ms, then 400 ms to think.
    let mut never = spawned_by("d", 1, &[600, 3]);
    never[0].detached = true;
    never[1].think_ms = Some(400);
    turns.extend([later, never].concat());
    turns.push(turn("z", 0, vec![Tokens::Ids(vec![9])], 1));
    let trace = Trace::new(header(), turns).unwrap();
    let (requests, summary) = play(&trace, to(&url, Pace::Closed { lanes: 1 })).await;
    assert_eq!((summary.sent, summary.failed, summary.unsent), (8, 0, 0));
    let of = |id: &str| span(&requests, id);
    let (later, never) = (of("b.0"), of("d.1"));
    // The second turn does not wait for the session the first spawned; the third does.
    assert!(of("a.1").1 < later.1 - 100.0, "{:?} {later:?}", of("a.1"));
    assert!(of("a.2").0 >= later.1 - 2.0, "{:?} {later:?}", of("a.2"));
    // The last turn has its answer before the detached session's second turn leaves.
    assert!(of("a.3").1 < never.0 - 50.0, "{:?} {never:?}", of("a.3"));
    // The lane takes its next session when that one has ended too.
    assert!(of("z.0").0 >= never.1 - 2.0, "{:?} {never:?}", of("z.0"));

    // A turn that is not answered ends its session, and the sessions it spawned go on.
    let mut turns: Vec<Turn> = [1, 500, 1]
        .iter()
        .enumerate()
        .map(|(index, last)| turn("a", index, vec![Tokens::Ids(vec![1, *last])], 1))
        .collect();
    let mut never = spawned_by("d", 0, &[600, 3]);
    never[0].detached = true;
    turns.extend(never);
    let trace = Trace::new(header(), turns).unwrap();
    let (requests, summary) = play(&trace, to(&url, Pace::Closed { lanes: 1 })).await;
    let mut sent = ids(&requests);
    sent.sort_unstable();
    assert_eq!(sent, ["a.0", "a.1", "d.0", "d.1"]);
    assert_eq!((summary.sent, summary.failed, summary.unsent), (4, 1, 1));
}

/// The duration ends a session that a play spawned as it ends the play's own: a turn of
/// it that would leave too late is not sent, and the play's lane takes no other session.
#[tokio::test]
async fn the_duration_ends_a_play_with_a_session_it_spawned() {
    let url = Echo::default().start().await;
    let mut never = spawned_by("d", 0, &[2, 3]);
    never[0].detached = true;
    never[1].think_ms = Some(600);
    let mut turns = vec![turn("a", 0, vec![Tokens::Ids(vec![1])], 1)];
    turns.extend(never);
    turns.push(turn("z", 0, vec![Tokens::Ids(vec![9])], 1));
    let trace = Trace::new(header(), turns).unwrap();
    let short = Replay {
        duration: Some(Duration::from_millis(400)),
        ..to(&url, Pace::Closed { lanes: 1 })
    };
    let (requests, summary) = play(&trace, short.clone()).await;
    assert_eq!(ids(&requests), ["a.0", "d.0"]);
    assert_eq!((summary.sent, summary.unsent), (2, 2));
    // Four times as fast the session's second turn leaves in time, and the lane goes on.
    let fast = Replay {
        speedup: 4.0,
        ..short
    };
    let (requests, summary) = play(&trace, fast).await;
    assert_eq!(ids(&requests), ["a.0", "d.0", "d.1", "z.0"]);
    assert_eq!((summary.sent, summary.unsent), (4, 0));
}

/// The turns of `trace` named `after` are what turn `turn` of `session` comes after.
fn comes_after(turns: &mut [Turn], session: &str, turn: usize, after: &[(&str, usize)]) {
    let named = |candidate: &&mut Turn| candidate.session == session && candidate.turn == turn;
    let found = turns.iter_mut().find(named).unwrap();
    found.after = (after
        .iter()
        .map(|(session, turn)| (session.to_string(), *turn)))
    .collect();
}

/// A turn that comes after turns of other sessions does not leave before they have their
/// answers, whenever it was due; it does not wait for a turn that will get no answer,
/// because its session ended before it or is not played.
#[tokio::test]
async fn a_turn_does_not_leave_before_the_turns_it_comes_after_are_over() {
    let echo = Echo {
        gap: Duration::from_millis(100),
        ..Default::default()
    };
    let url = echo.start().await;
    let own = |last: &[u32]| -> Vec<Turn> {
        let one = |(index, last): (usize, &u32)| Turn {
            at_ms: Some(100 * index as u64),
            ..turn("a", index, vec![Tokens::Ids(vec![1, *last])], 1)
        };
        last.iter().enumerate().map(one).collect()
    };
    let beside = |session: &str, parent_turn: usize, last: &[u32]| {
        let mut turns = spawned_by(session, parent_turn, last);
        turns[0].detached = true;
        turns
    };
    // Beside `a` a session of two turns, each 300 ms long: the second turn of `a` comes
    // after the first of them, and its third after the second.
    let mut turns = [own(&[1, 1, 1]), beside("b", 0, &[600, 600])].concat();
    comes_after(&mut turns, "a", 1, &[("b", 0)]);
    comes_after(&mut turns, "a", 2, &[("b", 1)]);
    turns.iter_mut().for_each(|turn| turn.at_ms = None);
    let trace = Trace::new(header(), turns).unwrap();
    let (requests, summary) = play(&trace, to(&url, Pace::Closed { lanes: 1 })).await;
    assert_eq!((summary.sent, summary.failed, summary.unsent), (5, 0, 0));
    let of = |id: &str| span(&requests, id);
    // Without what it comes after, the second turn would leave when the first has its
    // answer, 300 ms before the session's first turn has.
    assert!(
        of("a.1").0 >= of("b.0").1 - 2.0,
        "{:?} {:?}",
        of("a.1"),
        of("b.0")
    );
    assert!(
        of("a.2").0 >= of("b.1").1 - 2.0,
        "{:?} {:?}",
        of("a.2"),
        of("b.1")
    );
    assert!(
        of("a.1").0 - of("a.0").1 > 250.0,
        "{:?} {:?}",
        of("a.0"),
        of("a.1")
    );
    // It waits for the turn it comes after, not for that turn's session to end.
    assert!(
        of("a.1").0 < of("b.0").1 + 150.0,
        "{:?} {:?}",
        of("a.1"),
        of("b.0")
    );

    // The session's first turn is not answered, so its second is not sent: the turn that
    // comes after that one leaves all the same.
    let mut turns = [own(&[1, 1]), beside("b", 0, &[500, 2])].concat();
    comes_after(&mut turns, "a", 1, &[("b", 1)]);
    turns.iter_mut().for_each(|turn| turn.at_ms = None);
    let trace = Trace::new(header(), turns).unwrap();
    let (requests, summary) = play(&trace, to(&url, Pace::Closed { lanes: 1 })).await;
    let mut sent = ids(&requests);
    sent.sort_unstable();
    assert_eq!(sent, ["a.0", "a.1", "b.0"]);
    assert_eq!((summary.sent, summary.failed, summary.unsent), (3, 1, 1));

    // A lane that starts within `a`, at its third turn, does not play the session the
    // first turn spawns, nor the one that session spawns: the turns that come after
    // theirs leave all the same. And a session the third turn spawns comes after the
    // first turn, which was not sent: it does not wait for the last turn, 300 ms long.
    let mut turns = [
        own(&[1, 1, 1, 600]),
        beside("b", 0, &[2]),
        beside("c", 0, &[3]),
        beside("d", 2, &[4]),
    ]
    .concat();
    turns[5].parent = Some("b".into());
    comes_after(&mut turns, "a", 2, &[("b", 0)]);
    comes_after(&mut turns, "a", 3, &[("c", 0)]);
    comes_after(&mut turns, "d", 0, &[("a", 0)]);
    let trace = Trace::new(header(), turns).unwrap();
    let within = Replay {
        start: Some((0.6, 0.6)),
        ..to(&url, Pace::Closed { lanes: 1 })
    };
    let (requests, summary) = play(&trace, within).await;
    let mut sent = ids(&requests);
    sent.sort_unstable();
    assert_eq!(sent, ["a.1", "a.2", "a.3", "d.0"]);
    assert_eq!((summary.sent, summary.failed, summary.unsent), (4, 0, 0));
    let (last, spawned) = (span(&requests, "a.3"), span(&requests, "d.0"));
    assert!(spawned.0 < last.1 - 100.0, "{spawned:?} {last:?}");
}
