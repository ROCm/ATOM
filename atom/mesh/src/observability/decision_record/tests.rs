// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
use std::{
    collections::{HashMap, HashSet},
    fs,
    time::Instant,
};

use axum::{
    body::Body,
    http::{Request, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use tempfile::TempDir;
use tower::ServiceExt;

use super::*;
use crate::{
    app_context::AppContext,
    config::{DecisionRecordConfig, RetryConfig},
    core::{
        prepare_pool::PreparePoolRuntime, BasicWorkerBuilder, DPAwareWorkerBuilder, Worker,
        WorkerType,
    },
    kv_events::KvEventSource,
    kv_index::block_hashes,
    observability::{request_id, route_trace},
    policies::{CandidateSink, RouteDecision, SelectWorkerInfo},
    routers::{RouterFactory, RouterTrait},
    server::{build_app, AppState},
};

const ROOMY: Limits = Limits {
    max_bytes: 1 << 30,
    max_duration: Duration::from_secs(3600),
    segment_bytes: 1 << 30,
    remembered_hashes: 1 << 20,
};
const QUEUED: (usize, usize) = (1024, 1 << 20);
const ENGINE: HashScheme = HashScheme {
    scheme: "engine",
    block: 16,
};

/// The meta of a P/D router that samples half its sessions.
fn meta() -> Meta {
    Meta::of(&RouterConfig {
        mode: RoutingMode::PrefillDecode {
            prefill_urls: vec![],
            decode_urls: vec![],
            prefill_policy: Some(PolicyConfig::Agentic {
                request_token_equivalent: 256,
                eviction_interval_secs: 120,
                max_tree_size: 1 << 26,
            }),
            decode_policy: Some(PolicyConfig::dp_sticky()),
            encode: Default::default(),
        },
        kv_events: true,
        decision_record: DecisionRecordConfig {
            dir: None,
            sample_rate: 0.5,
            max_seconds: 600,
            max_bytes: 1 << 20,
            tokenize: false,
            max_candidates: 16,
        },
        ..Default::default()
    })
}

fn started(dir: &TempDir, limits: Limits) -> DecisionRecorder {
    DecisionRecorder::started(dir.path(), meta(), limits, QUEUED).unwrap()
}

/// A decision of `request_id` that knows no more than a row must have.
fn decision(request_id: &str) -> Decision {
    Decision {
        ts_ms: 1_765_360_800_123,
        request_id: request_id.to_string(),
        attempt: 0,
        session: None,
        parent_session: None,
        model: None,
        pool: "regular",
        policy: "round_robin",
        branch: "round_robin",
        prompt_tokens: None,
        prompt_tokens_est: None,
        blocks: None,
        candidates: vec![],
        candidates_total: None,
        weighed: vec![],
        spare: None,
        hit_ratio: None,
        chosen: "http://w:8000".to_string(),
        dispatched: "http://w:8000".to_string(),
        est_cached_tokens: None,
        shadow: None,
    }
}

fn plain(request_id: &str) -> Row {
    Row::Decision(Box::new(decision(request_id)))
}

/// The chain of a prompt, which the rows of one request share.
fn blocks(chain: impl IntoIterator<Item = u64>) -> PromptBlocks {
    PromptBlocks::new(ENGINE, chain.into_iter().collect())
}

/// A decision of `request_id` in `session` whose prompt hashes to `blocks`.
fn chained(request_id: &str, session: Option<u64>, blocks: &PromptBlocks) -> Row {
    Row::Decision(Box::new(Decision {
        session: session.map(SessionHash),
        blocks: Some(blocks.clone()),
        ..decision(request_id)
    }))
}

fn end(request_id: &str, status: u16) -> End {
    End {
        ts_ms: 1_765_360_800_456,
        request_id: request_id.to_string(),
        attempt: 0,
        status,
        engine_cached_tokens: None,
        engine_prompt_tokens: None,
        t_dispatch_ms: None,
        t_first_byte_ms: None,
    }
}

/// The lines of each file in `dir`, the files in the order of their names.
fn lines(dir: &TempDir) -> Vec<Vec<String>> {
    let mut paths: Vec<_> = fs::read_dir(dir.path())
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    paths.sort();
    let lines = |(seq, path): (usize, &std::path::PathBuf)| {
        let name = path.file_name().unwrap().to_str().unwrap();
        // The capture's UTC start to the millisecond, then the file's number.
        let stamp = name
            .strip_prefix("decisions-")
            .and_then(|name| name.split_once('-'));
        let (stamp, rest) = stamp.expect(name);
        assert_eq!(
            (stamp.len(), rest),
            (19, &*format!("{seq:04}.ndjson")),
            "{name}"
        );
        let text = fs::read_to_string(path).unwrap();
        assert!(
            text.ends_with('\n') && !text.contains("null"),
            "{name}: {text:?}"
        );
        text.lines().map(str::to_string).collect()
    };
    paths.iter().enumerate().map(lines).collect()
}

/// The decision and end rows of each file in `dir`. Every file begins with a `meta`
/// row and ends with a `stats` row that counts the rows between, with `dropped` rows
/// lost, and says it `stopped`: `rotated`, in every file but the last.
fn files(dir: &TempDir, dropped: u64, stopped: &str) -> Vec<Vec<Value>> {
    let parse = |line: &String| serde_json::from_str::<Value>(line).unwrap();
    let files: Vec<Vec<Value>> = lines(dir)
        .iter()
        .map(|lines| lines.iter().map(parse).collect())
        .collect();
    let rows = |(i, rows): (usize, &Vec<Value>)| {
        let (meta, stats) = (&rows[0], &rows[rows.len() - 1]);
        let between = &rows[1..rows.len() - 1];
        let stopped = if i + 1 < files.len() {
            "rotated"
        } else {
            stopped
        };
        let ended = json!({ "v": 1, "row": "stats", "ts_ms": stats["ts_ms"],
            "written": between.len(), "dropped": dropped, "stopped": stopped });
        assert_eq!(*stats, ended);
        assert_eq!(
            (&meta["row"], &meta["capture"]),
            (&json!("meta"), &files[0][0]["capture"])
        );
        assert!(
            meta["ts_ms"].as_u64() <= stats["ts_ms"].as_u64(),
            "{meta} {stats}"
        );
        between.to_vec()
    };
    files.iter().enumerate().map(rows).collect()
}

fn ids(files: &[Vec<Value>]) -> Vec<&str> {
    let rows = files.iter().flatten();
    rows.map(|row| row["request_id"].as_str().unwrap())
        .collect()
}

fn wait_until_stopped(recorder: &DecisionRecorder) {
    let deadline = Instant::now() + Duration::from_secs(30);
    while recorder.is_capturing() {
        assert!(Instant::now() < deadline, "the capture did not stop");
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn rows_carry_their_keys_and_leave_out_what_is_unknown() {
    let dir = TempDir::new().unwrap();
    let recorder = started(&dir, ROOMY);
    let candidate = |unit: &str| Candidate {
        unit: unit.to_string(),
        healthy: false,
        active: 1,
        inflight_prefill: 0,
        cost: None,
        gpu: None,
        store: None,
        predicted: None,
    };
    // A cost that is no number is not written.
    let worker = BasicWorkerBuilder::new("http://p1:8000").build();
    assert_eq!(
        CandidateDetail::of(0, &worker).with_cost(f64::NAN).cost,
        None
    );
    let weighed = Candidate {
        healthy: true,
        active: 9,
        inflight_prefill: 131_072,
        cost: Some(137_651.0),
        gpu: Some(46_240),
        store: Some(0),
        predicted: Some(2),
        ..candidate("http://p0:8000@3")
    };
    recorder.offer(Row::Decision(Box::new(Decision {
        attempt: 1,
        session: Some(SessionHash(0x6c1e)),
        parent_session: Some(SessionHash(u64::MAX)),
        model: Some("m".to_string()),
        pool: "prefill",
        policy: "agentic",
        branch: "relocate",
        prompt_tokens: Some(48_211),
        blocks: Some(blocks([11, u64::MAX])),
        candidates: vec![weighed, candidate("http://p1:8000@1")],
        chosen: "http://p1:8000@1".to_string(),
        dispatched: "http://p1:8000@0".to_string(),
        est_cached_tokens: Some(0),
        shadow: Some(Shadow {
            policy: "dp_sticky",
            chosen: Some("http://p0:8000@3".to_string()),
            branch: "rebind",
            cost_live: Some(137_651.0),
            cost_shadow: Some(131_072.5),
        }),
        ..decision("chatcmpl-1")
    })));
    recorder.offer(plain("req-2"));
    recorder.offer(Row::End(End {
        attempt: 1,
        engine_cached_tokens: Some(0),
        engine_prompt_tokens: Some(48_300),
        t_dispatch_ms: Some(1.5),
        t_first_byte_ms: Some(250.25),
        ..end("chatcmpl-1", 200)
    }));
    recorder.offer(Row::End(end("req-2", 0)));
    recorder.shutdown();

    let lines = lines(&dir).remove(0);
    let expected = [
        concat!(
            r#"{"v":1,"row":"decision","ts_ms":1765360800123,"request_id":"chatcmpl-1","#,
            r#""attempt":1,"session":"h:0000000000006c1e","parent_session":"h:ffffffffffffffff","#,
            r#""model":"m","pool":"prefill","policy":"agentic","branch":"relocate","#,
            r#""prompt_tokens":48211,"candidates":[{"unit":"http://p0:8000@3","healthy":true,"#,
            r#""active":9,"inflight_prefill":131072,"cost":137651.0,"gpu":46240,"#,
            r#""store":0,"predicted":2},{"unit":"http://p1:8000@1","healthy":false,"active":1,"#,
            r#""inflight_prefill":0}],"chosen":"http://p1:8000@1","dispatched":"http://p1:8000@0","#,
            r#""est_cached_tokens":0,"shadow":{"policy":"dp_sticky","chosen":"http://p0:8000@3","#,
            r#""branch":"rebind","cost_live":137651.0,"cost_shadow":131072.5},"#,
            r#""hash":{"scheme":"engine","block":16},"#,
            r#""blocks":{"keep":0,"append":[11,18446744073709551615]}}"#,
        ),
        concat!(
            r#"{"v":1,"row":"decision","ts_ms":1765360800123,"request_id":"req-2","attempt":0,"#,
            r#""pool":"regular","policy":"round_robin","branch":"round_robin","candidates":[],"#,
            r#""chosen":"http://w:8000","dispatched":"http://w:8000"}"#,
        ),
        concat!(
            r#"{"v":1,"row":"end","ts_ms":1765360800456,"request_id":"chatcmpl-1","attempt":1,"#,
            r#""status":200,"engine_cached_tokens":0,"engine_prompt_tokens":48300,"#,
            r#""t_dispatch_ms":1.5,"t_first_byte_ms":250.25}"#,
        ),
        r#"{"v":1,"row":"end","ts_ms":1765360800456,"request_id":"req-2","attempt":0,"status":0}"#,
    ];
    assert_eq!(lines[1..5], expected);
    assert_eq!(files(&dir, 0, "shutdown")[0].len(), 4);

    // The first row: the router's version, the limits in force and each pool's policy.
    let meta: Value = serde_json::from_str(&lines[0]).unwrap();
    assert!(
        lines[0].starts_with(r#"{"v":1,"row":"meta","ts_ms":1"#),
        "{}",
        lines[0]
    );
    let mut router = json!({ "version": version::VERSION });
    if version::GIT_COMMIT != "unknown" {
        router["commit"] = version::GIT_COMMIT.into();
    }
    let capture = json!({ "sample": 0.5, "max_seconds": 600, "max_bytes": 1 << 20, "tokenize": false,
            "max_candidates": 16 });
    let prefill = json!({ "request_token_equivalent": 256, "eviction_interval_secs": 120,
        "max_tree_size": 1 << 26, "kv_events": true });
    let decode = json!({ "request_token_equivalent": 512, "rebalance_slack": 0 });
    let policies = json!({ "prefill": { "name": "agentic", "params": prefill },
        "decode": { "name": "dp_sticky", "params": decode } });
    let expected = json!({ "v": 1, "row": "meta", "ts_ms": meta["ts_ms"], "router": router,
        "capture": capture, "policies": policies });
    assert_eq!(meta, expected);
}

#[test]
fn a_regular_routers_meta_names_its_one_policy() {
    let policies = |kv_events| {
        let config = RouterConfig {
            policy: PolicyConfig::CacheAware {
                cache_threshold: 0.3,
                balance_abs_threshold: 32,
                balance_rel_threshold: 1.5,
                eviction_interval_secs: 30,
                max_tree_size: 10_000,
            },
            kv_events,
            kv_storage_weight: 0.25,
            ..Default::default()
        };
        serde_json::to_string(&Meta::of(&config).policies).unwrap()
    };
    let params = concat!(
        r#"{"regular":{"name":"cache_aware","params":{"cache_threshold":0.3,"#,
        r#""balance_abs_threshold":32,"balance_rel_threshold":1.5,"eviction_interval_secs":30,"#,
        r#""max_tree_size":10000,"kv_events":"#,
    );
    assert_eq!(policies(false), format!("{params}false}}}}}}"));
    // The store's weight enters the policy's score only with the KV events.
    let with_events = format!(r#"{params}true,"kv_storage_weight":0.25}}}}}}"#);
    assert_eq!(policies(true), with_events);
}

#[test]
fn the_capture_stops_at_its_time_limit_and_says_so() {
    let dir = TempDir::new().unwrap();
    let limits = Limits {
        max_duration: Duration::from_millis(100),
        ..ROOMY
    };
    let recorder = started(&dir, limits);
    // The limit counts from the first row: a router that waits for its first request
    // past the limit still captures.
    std::thread::sleep(Duration::from_millis(150));
    assert!(recorder.is_capturing());
    let begun = Instant::now();
    recorder.offer(plain("in-time"));
    wait_until_stopped(&recorder);
    assert!(
        begun.elapsed() >= Duration::from_millis(90),
        "stopped early"
    );
    recorder.offer(plain("late"));
    recorder.shutdown();
    assert_eq!(ids(&files(&dir, 0, "max_seconds")), ["in-time"]);
}

#[test]
fn files_are_whole_and_all_together_stay_below_the_byte_limit() {
    let offered: Vec<String> = (0..64).map(|i| format!("request-{i}")).collect();
    // The last: room for the rows of a first file, but not for a second file's own.
    let cases = [
        (1 << 30, 1024, "shutdown"),
        (4096, 1 << 30, "max_bytes"),
        (4096, 1024, "max_bytes"),
        (1500, 1024, "max_bytes"),
    ];
    for (max_bytes, segment_bytes, stopped) in cases {
        let dir = TempDir::new().unwrap();
        let limits = Limits {
            max_bytes,
            segment_bytes,
            ..ROOMY
        };
        let recorder = started(&dir, limits);
        for request_id in &offered {
            recorder.offer(plain(request_id));
        }
        if stopped == "max_bytes" {
            wait_until_stopped(&recorder);
            recorder.offer(plain("late"));
        }
        recorder.shutdown();

        // `files` checks every file's first and last row.
        let files = files(&dir, 0, stopped);
        let written = ids(&files);
        let sizes = fs::read_dir(dir.path()).unwrap();
        let bytes: u64 = sizes
            .map(|entry| entry.unwrap().metadata().unwrap().len())
            .sum();
        let several = segment_bytes == 1024 && max_bytes != 1500;
        assert_eq!(files.len() > 1, several, "{} files", files.len());
        if stopped == "shutdown" {
            assert_eq!(written, offered);
        } else {
            // The rows from the first to the last that fits, none skipped. What is
            // left has no room for another file's first row and two last rows.
            assert!(written.len() > 2 && written.len() < offered.len());
            assert_eq!(written, offered[..written.len()]);
            let left = lines(&dir)[0][0].len() as u64 + 320;
            assert!(
                bytes <= max_bytes && bytes > max_bytes - left,
                "{bytes} bytes"
            );
        }
    }
    // A limit that has no room for one file's own two rows is refused.
    let dir = TempDir::new().unwrap();
    let limits = Limits {
        max_bytes: 200,
        ..ROOMY
    };
    let error = DecisionRecorder::parts(dir.path(), meta(), limits, QUEUED).err();
    assert_eq!(error.unwrap().kind(), io::ErrorKind::InvalidInput);
    assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
}

#[test]
fn rows_that_find_the_queue_full_are_dropped_and_counted() {
    // By rows: two fit.
    let dir = TempDir::new().unwrap();
    let (recorder, writer, queue) =
        DecisionRecorder::parts(dir.path(), meta(), ROOMY, (2, 1 << 20)).unwrap();
    let metrics = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let begun = Instant::now();
    ::metrics::with_local_recorder(&metrics, || {
        for i in 0..5 {
            recorder.offer(plain(&format!("request-{i}")));
        }
    });
    assert!(begun.elapsed() < Duration::from_secs(5), "an offer waited");
    assert_eq!(recorder.shared.dropped.load(Ordering::Relaxed), 3);
    let counted = r#"mesh_decision_record_rows_total{result="dropped"} 3"#;
    let rendered = metrics.handle().render();
    assert!(rendered.contains(counted), "{rendered}");
    drop(recorder);
    writer.run(queue);
    assert_eq!(ids(&files(&dir, 3, "shutdown")), ["request-0", "request-1"]);

    // By the bytes they hold: room for one long chain, a short one and an end row.
    let dir = TempDir::new().unwrap();
    let rows = [
        chained("long", None, &blocks(0..300)),
        chained("long-more", None, &blocks(0..300)),
        chained("one", None, &blocks(0..1)),
        Row::End(end("long", 200)),
    ];
    let bytes: Vec<usize> = rows.iter().map(Row::bytes).collect();
    assert!(
        bytes[0] > 2400 && bytes[2] < 1200 && bytes[3] < bytes[2],
        "{bytes:?}"
    );
    let room = bytes[0] + bytes[2] + bytes[3];
    let (recorder, writer, queue) =
        DecisionRecorder::parts(dir.path(), meta(), ROOMY, (1024, room)).unwrap();
    rows.into_iter().for_each(|row| recorder.offer(row));
    let shared = recorder.shared.clone();
    assert_eq!(shared.dropped.load(Ordering::Relaxed), 1);
    assert_eq!(shared.queued_bytes.load(Ordering::Relaxed), room);
    drop(recorder);
    writer.run(queue);
    assert_eq!(ids(&files(&dir, 1, "shutdown")), ["long", "one", "long"]);
    assert_eq!(shared.queued_bytes.load(Ordering::Relaxed), 0);
    assert_eq!(shared.written.load(Ordering::Relaxed), 3);
    // A row holds its candidates and their names too.
    let listing = |count: usize| {
        let candidate = |at: usize| Candidate {
            unit: format!("http://w{at}:8000"),
            healthy: true,
            active: 0,
            inflight_prefill: 0,
            cost: None,
            gpu: None,
            store: None,
            predicted: None,
        };
        let mut row = decision("candidates");
        row.candidates = (0..count).map(candidate).collect();
        Row::Decision(Box::new(row)).bytes()
    };
    let each = size_of::<Candidate>() + "http://w0:8000".len();
    assert!(listing(64) - listing(0) >= 64 * each);

    // A request's chain is in the first of its rows that is written: its second,
    // where its first found the queue full.
    let dir = TempDir::new().unwrap();
    let (recorder, writer, queue) =
        DecisionRecorder::parts(dir.path(), meta(), ROOMY, (2, 1 << 20)).unwrap();
    let prompt = blocks([7, 8]);
    recorder.offer(plain("ahead"));
    recorder.offer(plain("ahead"));
    recorder.offer(chained("request", None, &prompt));
    // The writer catches up.
    assert!(queue.try_recv().is_ok() && queue.try_recv().is_ok());
    recorder.offer(chained("request", None, &prompt));
    recorder.offer(chained("request", None, &prompt));
    drop(recorder);
    writer.run(queue);
    let rows = files(&dir, 1, "shutdown").remove(0);
    let written: Vec<_> = rows.iter().map(|row| row.get("blocks")).collect();
    assert_eq!(
        written,
        [Some(&json!({ "keep": 0, "append": [7, 8] })), None]
    );
}

#[test]
fn a_session_is_sampled_whole_and_written_as_a_salted_hash() {
    let dir = TempDir::new().unwrap();
    let recorder = |rate: f64| {
        let mut recorder = started(&dir, ROOMY);
        recorder.sample_rate = rate;
        recorder
    };
    let (half, other_half) = (recorder(0.5), recorder(0.5));
    let keys: Vec<String> = (0..4000).map(|i| format!("session-{i}")).collect();
    let sampled: Vec<&String> = keys.iter().filter(|key| half.samples(key)).collect();
    assert!((1800..2200).contains(&sampled.len()), "{}", sampled.len());
    // The same sessions at every request and in every router, and more at a higher rate.
    assert!(sampled
        .iter()
        .all(|key| half.samples(key) && other_half.samples(key)));
    let most = recorder(0.9);
    assert!(sampled.iter().all(|key| most.samples(key)));
    let most_sampled = keys.iter().filter(|key| most.samples(key)).count();
    assert!((3500..3700).contains(&most_sampled), "{most_sampled}");
    let (all, none) = (recorder(1.0), recorder(0.0));
    assert!(keys
        .iter()
        .all(|key| all.samples(key) && !none.samples(key)));

    // A session's hash is its own, the same all through a process and no other's.
    let key = "session-of-a-user";
    let written = serde_json::to_string(&half.session_hash(key)).unwrap();
    let hex = written
        .strip_prefix("\"h:")
        .and_then(|hash| hash.strip_suffix('"'));
    assert!(
        hex.is_some_and(|hex| hex.len() == 16 && u64::from_str_radix(hex, 16).is_ok()),
        "{written}"
    );
    assert_eq!(half.session_hash(key), half.session_hash(key));
    assert_ne!(
        half.session_hash(key),
        half.session_hash("session-of-another")
    );
    assert_ne!(half.session_hash(key), other_half.session_hash(key));
}

/// Each decision's chain as a reader rebuilds it from one file. `blocks` are the
/// first `keep` hashes of the chain of request `after`, then `append`; a row without
/// them has the chain an earlier row of its request wrote.
fn rebuilt(rows: &[Value]) -> Vec<(&str, Vec<u64>)> {
    let mut chains: HashMap<&str, Vec<u64>> = HashMap::new();
    let mut rebuilt = Vec::new();
    for row in rows.iter().filter(|row| row["row"] == "decision") {
        let request_id = row["request_id"].as_str().unwrap();
        assert_eq!(row.get("hash").is_some(), row.get("blocks").is_some());
        if let Some(blocks) = row.get("blocks") {
            let keep = blocks["keep"].as_u64().unwrap() as usize;
            let after = blocks.get("after").map(|id| &chains[id.as_str().unwrap()]);
            let mut chain = after.map_or(Vec::new(), |after| after[..keep].to_vec());
            assert_eq!(chain.len(), keep, "{row}");
            let append = blocks["append"].as_array().unwrap();
            chain.extend(append.iter().map(|hash| hash.as_u64().unwrap()));
            chains.insert(request_id, chain);
        }
        rebuilt.push((request_id, chains[request_id].clone()));
    }
    rebuilt
}

#[test]
fn a_sessions_chains_are_written_as_what_each_turn_adds_and_rebuild_whole() {
    let dir = TempDir::new().unwrap();
    let recorder = started(&dir, ROOMY);
    let turns = [
        (
            "a1",
            Some(1),
            blocks([1, 2, 3]),
            r#"{"keep":0,"append":[1,2,3]}"#,
        ),
        (
            "a2",
            Some(1),
            blocks([1, 2, 3, 4, 5]),
            r#"{"after":"a1","keep":3,"append":[4,5]}"#,
        ),
        // Another session with the same prompt refers to no one.
        (
            "b1",
            Some(2),
            blocks([1, 2, 3, 4]),
            r#"{"keep":0,"append":[1,2,3,4]}"#,
        ),
        // A compacted context keeps what it shares; a new one keeps nothing.
        (
            "a3",
            Some(1),
            blocks([1, 2, 9]),
            r#"{"after":"a2","keep":2,"append":[9]}"#,
        ),
        (
            "a4",
            Some(1),
            blocks([7, 8]),
            r#"{"keep":0,"append":[7,8]}"#,
        ),
        (
            "a5",
            Some(1),
            blocks([7, 8]),
            r#"{"after":"a4","keep":2,"append":[]}"#,
        ),
        ("a6", Some(1), blocks([]), r#"{"keep":0,"append":[]}"#),
        (
            "b2",
            Some(2),
            blocks([1, 2, 3, 4, 5, 6]),
            r#"{"after":"b1","keep":4,"append":[5,6]}"#,
        ),
        // No session: every chain whole.
        (
            "n1",
            None,
            blocks([1, 2, 3]),
            r#"{"keep":0,"append":[1,2,3]}"#,
        ),
        (
            "n2",
            None,
            blocks([1, 2, 3, 4]),
            r#"{"keep":0,"append":[1,2,3,4]}"#,
        ),
    ];
    // Each request's two P/D legs, and a retry of it once the next request began.
    let mut offered = Vec::new();
    for (i, turn) in turns.iter().enumerate() {
        offered.extend([(turn, true), (turn, false)]);
        offered.extend(i.checked_sub(1).map(|earlier| (&turns[earlier], false)));
    }
    for ((request_id, session, blocks, _), _) in &offered {
        recorder.offer(chained(request_id, *session, blocks));
    }
    recorder.shutdown();

    let rows = files(&dir, 0, "shutdown").remove(0);
    let rebuilt = rebuilt(&rows);
    assert_eq!(rows.len(), offered.len());
    for (row, ((request_id, _, chain, blocks), first)) in offered.iter().enumerate() {
        // The request's first row holds its chain, and no other row of it does.
        let written = first.then(|| json!({ "scheme": "engine", "block": 16 }));
        assert_eq!(rows[row].get("hash"), written.as_ref(), "{request_id}");
        let written = rows[row].get("blocks").map(Value::to_string);
        assert_eq!(written.as_deref(), first.then_some(*blocks), "{request_id}");
        assert_eq!(rebuilt[row], (*request_id, chain.chain.to_vec()));
    }
}

#[test]
fn a_chain_refers_only_to_a_chain_the_same_file_holds() {
    // A request ID used again for another prompt is not the chain it names.
    let dir = TempDir::new().unwrap();
    let recorder = started(&dir, ROOMY);
    recorder.offer(chained("again", Some(1), &blocks(0..3)));
    recorder.offer(chained("again", Some(1), &blocks(0..4)));
    recorder.offer(chained("next", Some(1), &blocks(0..5)));
    recorder.shutdown();
    let rows = files(&dir, 0, "shutdown").remove(0);
    assert_eq!(
        rows[1]["blocks"].to_string(),
        r#"{"keep":0,"append":[0,1,2,3]}"#
    );
    assert_eq!(
        rows[2]["blocks"].to_string(),
        r#"{"after":"again","keep":4,"append":[4]}"#
    );

    // A session the writer forgot, as the chains it remembers grew past their bound,
    // is written whole again; so is every session in a new file.
    let requests = [
        ("a1", 1, 3),
        ("b1", 2, 4),
        ("b2", 2, 5),
        ("a2", 1, 6),
        ("a3", 1, 40),
        ("a4", 1, 41),
        ("b3", 2, 6),
    ];
    for (remembered_hashes, segment_bytes) in [(6, 1 << 30), (1 << 20, 600)] {
        let dir = TempDir::new().unwrap();
        let limits = Limits {
            remembered_hashes,
            segment_bytes,
            ..ROOMY
        };
        let recorder = started(&dir, limits);
        // Each request's two rows: where a row fills a file, in a file each.
        for (request_id, session, hashes) in requests {
            let blocks = blocks(0..hashes);
            recorder.offer(chained(request_id, Some(session), &blocks));
            recorder.offer(chained(request_id, Some(session), &blocks));
        }
        recorder.shutdown();
        let files = files(&dir, 0, "shutdown");
        // Each file rebuilds by itself.
        let chains: Vec<_> = files.iter().flat_map(|rows| rebuilt(rows)).collect();
        let twice = |(id, _, hashes): &(&'static str, u64, u64)| {
            vec![(*id, (0..*hashes).collect::<Vec<_>>()); 2]
        };
        assert_eq!(chains, requests.iter().flat_map(twice).collect::<Vec<_>>());
        let rows = files.iter().flatten();
        let whole = |row: &Value| Some(row.get("blocks")?.get("after").is_none());
        let whole: Vec<_> = rows.map(whole).collect();
        if segment_bytes == 600 {
            // In a new file a request writes its chain again, whole.
            assert_eq!((files.len(), &whole[..]), (15, &[Some(true); 14][..]));
        } else {
            // Session 1 is forgotten at b1 and session 2 at a2; a3's chain, alone past
            // the bound, stays until another session's comes.
            let first = [true, true, false, true, false, false, true];
            let rows = first.iter().flat_map(|whole| [Some(*whole), None]);
            assert_eq!(whole, rows.collect::<Vec<_>>());
        }
    }
}

/// A P/D topology of workers registered apart, with these policies.
fn prefill_decode(prefill: PolicyConfig, decode: Option<PolicyConfig>) -> RoutingMode {
    RoutingMode::PrefillDecode {
        prefill_urls: vec![],
        decode_urls: vec![],
        prefill_policy: Some(prefill),
        decode_policy: decode,
        encode: Default::default(),
    }
}

/// A router as the server serves it, whose workers are all one mock backend, and the
/// directory of its decision record.
struct Served {
    dir: TempDir,
    context: Arc<AppContext>,
    app: axum::Router,
    /// The workers' address.
    url: String,
    /// Requests the backend still answers with a 503.
    failures: Arc<AtomicUsize>,
    /// Closed until a test adds a permit: the backend answers a request whose body
    /// says `hold` only once it is open.
    gate: Arc<tokio::sync::Semaphore>,
    /// The request ID and the path of each request the backend got: its worker's
    /// path, then the API's.
    sent: Arc<Mutex<Vec<(String, String)>>>,
    _prepare: PreparePoolRuntime,
}

impl Served {
    /// A P/D router (`dp_sticky` prefill, `round_robin` decode) or a regular one
    /// (`round_robin`), capturing `sample_rate` of its sessions, or nothing.
    async fn new(pd: bool, sample_rate: Option<f64>) -> Self {
        let change = |config: &mut RouterConfig| {
            if pd {
                config.mode = prefill_decode(PolicyConfig::dp_sticky(), None);
            }
            match sample_rate {
                Some(sample_rate) => config.decision_record.sample_rate = sample_rate,
                None => config.decision_record.dir = None,
            }
        };
        Self::with(change).await
    }

    /// A regular `round_robin` router that captures every session, but for what
    /// `change` changes of its configuration.
    async fn with(change: impl FnOnce(&mut RouterConfig)) -> Self {
        let dir = TempDir::new().unwrap();
        let failures = Arc::new(AtomicUsize::new(0));
        // Every worker answers with the usage of a 100-token prompt, of which it
        // reports cached what the request's `cached` says, if anything; and a request
        // that asks for a stream with one event of output.
        let fails = failures.clone();
        let sent = Arc::new(Mutex::new(Vec::new()));
        let got = sent.clone();
        let gate = Arc::new(tokio::sync::Semaphore::new(0));
        let held = gate.clone();
        let backend = move |uri: http::Uri, headers: http::HeaderMap, Json(body): Json<Value>| {
            let failed = fails.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |left| {
                left.checked_sub(1)
            });
            let request_id = headers.get("x-request-id").and_then(|id| id.to_str().ok());
            let request_id = request_id.unwrap_or_default().to_string();
            got.lock().push((request_id, uri.path().to_string()));
            let held = held.clone();
            async move {
                if failed.is_ok() {
                    return StatusCode::SERVICE_UNAVAILABLE.into_response();
                }
                if body["hold"] == true {
                    let _open = held.acquire().await;
                }
                // A vLLM prefill worker: its one token, the transfer decode pulls,
                // and a usage of its own with the request's `prefill_cached`, or none
                // if the request says `prefill_silent`.
                if body["kv_transfer_params"]["do_remote_decode"] == true {
                    let kv = json!({ "transfer_id": body["request_id"],
                        "do_remote_prefill": true, "do_remote_decode": false,
                        "remote_engine_id": "producer", "remote_host": "10.0.0.1",
                        "remote_handshake_port": 7000, "remote_notify_port": 7100,
                        "tp_size": 1, "remote_dp_size": 1, "remote_dp_size_local": 1,
                        "remote_dp_rank": 0, "remote_dp_rank_override": true,
                        "remote_block_ids": [[1, 2]] });
                    let mut answer = json!({ "kv_transfer_params": kv });
                    if body["prefill_silent"] != true {
                        let details = json!({ "cached_tokens": body["prefill_cached"] });
                        answer["usage"] = json!({ "prompt_tokens": 100, "completion_tokens": 1,
                            "prompt_tokens_details": details });
                    }
                    return Json(answer).into_response();
                }
                if body["stream"] == true {
                    let event = json!({ "model": "m", "choices": [{ "text": "ok" }] });
                    let events = format!("data: {event}\n\ndata: [DONE]\n\n");
                    let sse = [(http::header::CONTENT_TYPE, "text/event-stream")];
                    return (sse, events).into_response();
                }
                let mut usage = json!({ "prompt_tokens": 100, "completion_tokens": 1 });
                if let Some(cached) = body.get("cached") {
                    usage["prompt_tokens_details"] = json!({ "cached_tokens": cached });
                }
                Json(json!({ "usage": usage })).into_response()
            }
        };
        let backend = axum::Router::new().fallback(backend);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, backend).await.unwrap() });

        let mut config = RouterConfig {
            policy: PolicyConfig::RoundRobin,
            retry: RetryConfig {
                max_retries: 3,
                initial_backoff_ms: 1,
                ..Default::default()
            },
            ..Default::default()
        };
        config.decision_record.dir = Some(dir.path().to_str().unwrap().to_string());
        change(&mut config);
        let prepare = PreparePoolRuntime::new(config.resolved_prepare_pool().unwrap()).unwrap();
        let context = AppContext::from_config(config.clone(), 5, prepare.handle());
        let context = Arc::new(context.await.unwrap());
        match config.mode.is_pd_mode() {
            true => Self::register(&context, &url, &["p", "d"]),
            false => Self::register(&context, &url, &["w"]),
        }
        let router: Arc<dyn RouterTrait> =
            Arc::from(RouterFactory::create_router(&context).await.unwrap());
        let state = AppState {
            router,
            context: context.clone(),
            router_manager: None,
        };
        let headers = request_id::header_names(None);
        Self {
            app: build_app(Arc::new(state), config.max_payload_size, headers),
            dir,
            context,
            url,
            failures,
            gate,
            sent,
            _prepare: prepare,
        }
    }

    /// Registers a worker of model `m` at each of `paths` of the backend at `url`. A
    /// path's first letter says which: `p` a prefill, `d` a decode, `w` a regular one.
    fn register(context: &AppContext, url: &str, paths: &[&str]) {
        for path in paths {
            let worker_type = match &path[..1] {
                "p" => WorkerType::Prefill {
                    bootstrap_port: Some(8001),
                },
                "d" => WorkerType::Decode,
                _ => WorkerType::Regular,
            };
            let worker = BasicWorkerBuilder::new(format!("{url}/{path}"))
                .worker_type(worker_type)
                .model_id("m");
            context.worker_registry.register(Arc::new(worker.build()));
        }
    }

    /// Registers a tokenizer for model `m`: of the words it knows, `Hello` is token
    /// 1, `world` 2, `test` 3 and `token` 4.
    async fn tokenizer(&self) {
        let tokenizer: Arc<dyn crate::tokenizer::traits::Tokenizer> =
            Arc::new(crate::tokenizer::MockTokenizer::new());
        let registry = &self.context.tokenizer_registry;
        let loaded = registry.load("mock", "m", "mock", || async { Ok(tokenizer) });
        loaded.await.unwrap();
    }

    /// Waits until no worker has a request in flight: a prefill leg may outlive the
    /// response of its request.
    async fn settled(&self) {
        let registry = &self.context.worker_registry;
        let busy = |worker: &Arc<dyn Worker>| worker.load() > 0 || worker.prefill_tokens() > 0;
        let deadline = Instant::now() + Duration::from_secs(30);
        while registry.get_all().iter().any(busy) {
            assert!(Instant::now() < deadline, "a worker stays busy");
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    }

    /// Sends `body` to `path` with `headers`, and reads the response to its end.
    async fn send(&self, path: &str, headers: &[(&str, &str)], body: Value) -> StatusCode {
        let response = self.respond(path, headers, body).await;
        let status = response.status();
        axum::body::to_bytes(response.into_body(), 1 << 20)
            .await
            .unwrap();
        self.hashed().await;
        status
    }

    /// Whether the record's own threads are tokenizing a request, or about to.
    fn hashing(&self) -> bool {
        let recorder = self.context.decision_recorder.as_ref();
        let aside = recorder.and_then(|recorder| recorder.aside.as_ref());
        aside.is_some_and(|aside| aside.unfinished.load(Ordering::Acquire) > 0)
    }

    /// Waits until they have tokenized the requests handed to them, whose rows are
    /// then written in the order of the requests.
    async fn hashed(&self) {
        let deadline = Instant::now() + Duration::from_secs(30);
        while self.hashing() {
            assert!(Instant::now() < deadline, "a request is not tokenized");
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    }

    async fn respond(&self, path: &str, headers: &[(&str, &str)], body: Value) -> Response {
        let mut request = Request::post(path).header("content-type", "application/json");
        for (name, value) in headers {
            request = request.header(*name, *value);
        }
        let request = request.body(Body::from(body.to_string())).unwrap();
        self.app.clone().oneshot(request).await.unwrap()
    }

    /// Sends a completion request of model `m`, with `cached` if the engine is to
    /// report cached tokens.
    async fn post(&self, headers: &[(&str, &str)], cached: Option<u64>) -> StatusCode {
        let mut body = json!({ "model": "m", "prompt": "hello there" });
        if let Some(cached) = cached {
            body["cached"] = cached.into();
        }
        self.send("/v1/completions", headers, body).await
    }

    /// Sends the prompt `tokens` of `session` to `/generate`.
    async fn generate(&self, request_id: &str, session: &str, tokens: &[u32]) -> StatusCode {
        let headers = [("x-request-id", request_id), ("x-session-id", session)];
        let body = json!({ "input_ids": tokens });
        self.send("/generate", &headers, body).await
    }

    /// Waits until the capture has written `rows` decision and end rows: the end row
    /// of a vLLM pair is written when its prefill worker's answer has been read,
    /// which may be after the response's end.
    async fn written(&self, rows: u64) {
        let recorder = self.context.decision_recorder.as_ref().unwrap();
        let deadline = Instant::now() + Duration::from_secs(30);
        while recorder.shared.written.load(Ordering::Relaxed) < rows {
            assert!(Instant::now() < deadline, "fewer than {rows} rows");
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    }

    /// Ends the capture; the decision and end rows it wrote.
    fn rows(&self) -> Vec<Value> {
        self.context.decision_recorder.as_ref().unwrap().shutdown();
        files(&self.dir, 0, "shutdown").remove(0)
    }
}

#[tokio::test]
async fn a_pd_request_writes_a_row_per_leg_and_one_end_row_that_join() {
    let metrics = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let rendered = metrics.handle();
    let _metrics = ::metrics::set_default_local_recorder(&metrics);
    let served = Served::new(true, Some(1.0)).await;
    let headers = [
        ("x-request-id", "request-1"),
        ("x-session-id", "session of a user"),
        ("x-dynamo-parent-session-id", "its parent"),
    ];
    assert_eq!(served.post(&headers, Some(40)).await, StatusCode::OK);
    // No session, and an engine that reports no cached tokens.
    let headers = [("x-request-id", "request-2")];
    assert_eq!(served.post(&headers, None).await, StatusCode::OK);

    let rows = served.rows();
    let (p, d) = (format!("{}/p", served.url), format!("{}/d", served.url));
    let (prefill, decode, end) = (&rows[0], &rows[1], &rows[2]);
    let leg = |row: &Value, pool: &str, policy: &str, branch: &str, unit: &str, cost: Value| {
        let mut candidate =
            json!({ "unit": unit, "healthy": true, "active": 0, "inflight_prefill": 0 });
        candidate
            .as_object_mut()
            .unwrap()
            .extend(cost.as_object().unwrap().clone());
        json!({ "v": 1, "row": "decision", "ts_ms": row["ts_ms"], "request_id": "request-1",
            "attempt": 0, "session": row["session"], "parent_session": row["parent_session"],
            "model": "m", "pool": pool, "policy": policy, "branch": branch,
            // "hello there", as the policies size a prompt without tokens: 4 bytes a token.
            "prompt_tokens_est": 3, "candidates": [candidate], "chosen": unit, "dispatched": unit })
    };
    // `dp_sticky` places a prefill session by its candidates' prefill load;
    // `round_robin` weighs nothing, and its candidates carry their load alone.
    let weighed = leg(
        prefill,
        "prefill",
        "dp_sticky",
        "new",
        &p,
        json!({ "cost": 0.0 }),
    );
    assert_eq!(*prefill, weighed);
    let unweighed = leg(
        decode,
        "decode",
        "round_robin",
        "round_robin",
        &d,
        json!({}),
    );
    assert_eq!(*decode, unweighed);
    let end_of = |row: &Value, request_id: &str| {
        json!({ "v": 1, "row": "end", "ts_ms": row["ts_ms"], "request_id": request_id,
            "attempt": 0, "status": 200, "engine_prompt_tokens": 100,
            "t_dispatch_ms": row["t_dispatch_ms"], "t_first_byte_ms": row["t_first_byte_ms"] })
    };
    let mut expected = end_of(end, "request-1");
    expected["engine_cached_tokens"] = 40.into();
    assert_eq!(*end, expected);
    let dispatch = end["t_dispatch_ms"].as_f64().unwrap();
    let first_byte = end["t_first_byte_ms"].as_f64().unwrap();
    assert!(
        0.0 < dispatch && dispatch <= first_byte && first_byte < 30_000.0,
        "{end}"
    );
    assert!(prefill["ts_ms"].as_u64() <= end["ts_ms"].as_u64());

    // The session keys are written as hashes, each its own.
    let hashes: Vec<&str> = ["session", "parent_session"]
        .iter()
        .map(|key| prefill[key].as_str().unwrap())
        .collect();
    assert!(
        hashes
            .iter()
            .all(|hash| hash.len() == 18 && hash.starts_with("h:")),
        "{hashes:?}"
    );
    assert_ne!(hashes[0], hashes[1]);
    assert_eq!(
        (&decode["session"], &decode["parent_session"]),
        (&prefill["session"], &prefill["parent_session"])
    );
    let text = lines(&served.dir).concat().concat();
    assert!(!text.contains("session of a user") && !text.contains("its parent"));

    // What the engine does not report is left out, as is a session the request has not.
    assert_eq!(rows[5], end_of(&rows[5], "request-2"));
    let no_session: Vec<_> = rows[3..5]
        .iter()
        .map(|row| (row["branch"].as_str(), row.get("session")))
        .collect();
    assert_eq!(
        no_session,
        [(Some("no_session"), None), (Some("round_robin"), None)]
    );
    assert_eq!(rows.len(), 6);
    // The end row's cached tokens are the ones the router reconciles.
    let reconciled = r#"mesh_route_cache_tokens_total{pool="prefill",kind="cached"} 40"#;
    assert!(
        rendered.render().contains(reconciled),
        "{}",
        rendered.render()
    );
}

#[tokio::test]
async fn a_retried_attempt_and_a_client_that_left_end_with_rows_of_their_own() {
    let served = Served::new(false, Some(1.0)).await;
    served.failures.store(1, Ordering::SeqCst);
    let headers = [("x-request-id", "retried")];
    assert_eq!(served.post(&headers, Some(0)).await, StatusCode::OK);
    // A client that does not read the response it was sent.
    let body = json!({ "model": "m", "prompt": "hello there" });
    let left = served.respond("/v1/completions", &[("x-request-id", "left")], body);
    assert_eq!(left.await.status(), StatusCode::OK);

    let rows = served.rows();
    let seen = |row: &Value| {
        let request_id = row["request_id"].as_str().unwrap().to_string();
        let keys: Vec<&str> = row
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        let kind = row["row"].as_str().unwrap().to_string();
        (
            request_id,
            kind,
            row["attempt"].as_u64(),
            row["status"].as_u64(),
            keys.join(" "),
        )
    };
    let seen: Vec<_> = rows.iter().map(seen).collect();
    let decision = "v row ts_ms request_id attempt model pool policy branch candidates chosen \
                    dispatched";
    let end = "v row ts_ms request_id attempt status";
    let row = |request_id: &str, kind: &str, attempt, status, keys: String| {
        (
            request_id.to_string(),
            kind.to_string(),
            Some(attempt),
            status,
            keys,
        )
    };
    let expected = [
        row("retried", "decision", 0, None, decision.to_string()),
        // The attempt that failed was dispatched, and the client saw nothing of it.
        row(
            "retried",
            "end",
            0,
            Some(503),
            format!("{end} t_dispatch_ms"),
        ),
        row("retried", "decision", 1, None, decision.to_string()),
        // A reported 0 is written: the engine reused nothing.
        row(
            "retried",
            "end",
            1,
            Some(200),
            format!(
                "{end} engine_cached_tokens engine_prompt_tokens t_dispatch_ms t_first_byte_ms"
            ),
        ),
        row("left", "decision", 0, None, decision.to_string()),
        row("left", "end", 0, Some(0), format!("{end} t_dispatch_ms")),
    ];
    assert_eq!(seen, expected);
    assert_eq!(rows[3]["engine_cached_tokens"], 0);
    let w = format!("{}/w", served.url);
    let regular = json!({ "v": 1, "row": "decision", "ts_ms": rows[2]["ts_ms"], "request_id": "retried",
        "attempt": 1, "model": "m", "pool": "regular", "policy": "round_robin", "branch": "round_robin",
        "candidates": [{ "unit": w, "healthy": true, "active": 0, "inflight_prefill": 0 }],
        "chosen": w, "dispatched": w });
    assert_eq!(rows[2], regular);
    // The failed attempt's row is of when it failed, before the retry's backoff.
    assert!(rows[1]["ts_ms"].as_u64() <= rows[2]["ts_ms"].as_u64());
}

#[tokio::test]
async fn a_session_is_captured_whole_or_not_at_all_and_nothing_without_a_record() {
    let served = Served::new(false, Some(0.5)).await;
    for turn in 0..2 {
        for session in 0..40 {
            let request_id = format!("s{session}-t{turn}");
            let session = format!("session-{session}");
            let headers = [("x-request-id", &*request_id), ("x-session-id", &*session)];
            assert_eq!(served.post(&headers, None).await, StatusCode::OK);
        }
    }
    for request in 0..40 {
        let request_id = format!("lone-{request}");
        served.post(&[("x-request-id", &*request_id)], None).await;
    }
    let rows = served.rows();
    let decisions = rows.iter().filter(|row| row["row"] == "decision");
    let ids: HashSet<&str> = decisions
        .map(|row| row["request_id"].as_str().unwrap())
        .collect();
    let captured = |request_id: String| ids.contains(&*request_id);
    let whole = (0..40).filter(|s| captured(format!("s{s}-t0"))).count();
    let lone = (0..40).filter(|r| captured(format!("lone-{r}"))).count();
    assert!(
        (8..=32).contains(&whole) && (8..=32).contains(&lone),
        "{whole} {lone}"
    );
    assert!((0..40).all(|s| captured(format!("s{s}-t0")) == captured(format!("s{s}-t1"))));
    // Nothing else, and every decision with its end row.
    assert_eq!(
        (ids.len(), rows.len()),
        (2 * whole + lone, 2 * (2 * whole + lone))
    );

    // Off, which is the default: no recorder, no file, and no request captured.
    let off = Served::new(false, None).await;
    assert!(off.context.decision_recorder.is_none());
    assert_eq!(
        off.post(&[("x-session-id", "session-1")], None).await,
        StatusCode::OK
    );
    assert_eq!(fs::read_dir(off.dir.path()).unwrap().count(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn requests_served_at_once_each_write_their_own_rows() {
    // Room for all 200 to wait, however few threads prepare them and however slowly.
    let roomy = |config: &mut RouterConfig| {
        config.mode = prefill_decode(PolicyConfig::dp_sticky(), None);
        config.queue_size = 1000;
        config.prepare_pool.queue_capacity = Some(1000);
        config.prepare_pool.queue_timeout_ms = 60_000;
    };
    let served = Served::with(roomy).await;
    let request = |i: u64| {
        let app = served.app.clone();
        let body = json!({ "model": "m", "prompt": "hello there", "cached": i });
        let request = Request::post("/v1/completions")
            .header("content-type", "application/json")
            .header("x-request-id", format!("request-{i}"))
            .header("x-session-id", format!("session-{}", i % 20))
            .body(Body::from(body.to_string()));
        async move {
            let response = app.oneshot(request.unwrap()).await.unwrap();
            let status = response.status();
            let body = axum::body::to_bytes(response.into_body(), 1 << 20);
            (status, body.await.unwrap())
        }
    };
    let requests: Vec<_> = (0..200).map(|i| tokio::spawn(request(i))).collect();
    for request in requests {
        let (status, body) = request.await.unwrap();
        assert_eq!(status, StatusCode::OK, "{body:?}");
    }
    let rows = served.rows();
    let mut by_request: HashMap<&str, Vec<&Value>> = HashMap::new();
    for row in &rows {
        let request_id = row["request_id"].as_str().unwrap();
        by_request.entry(request_id).or_default().push(row);
    }
    assert_eq!((by_request.len(), rows.len()), (200, 600));
    // Each request's legs in the order it sent them, then its own end.
    for i in 0..200 {
        let rows = &by_request[&*format!("request-{i}")];
        let kinds: Vec<_> = rows.iter().map(|row| row["row"].as_str()).collect();
        let pools: Vec<_> = rows.iter().map(|row| row["pool"].as_str()).collect();
        assert_eq!(kinds, [Some("decision"), Some("decision"), Some("end")]);
        assert_eq!(pools, [Some("prefill"), Some("decode"), None]);
        assert_eq!(rows[2]["engine_cached_tokens"], i, "request {i}");
    }
}

#[tokio::test]
async fn a_leg_is_written_when_it_is_dispatched_with_the_choice_and_where_it_went() {
    let dir = TempDir::new().unwrap();
    let recorder = Arc::new(started(&dir, ROOMY));
    let rank = |rank| -> Arc<dyn Worker> {
        let prefill = WorkerType::Prefill {
            bootstrap_port: None,
        };
        let worker = DPAwareWorkerBuilder::new("http://p:8000", rank, 2).worker_type(prefill);
        Arc::new(worker.build())
    };
    let ranks = [rank(0), rank(1)];
    let decision = RouteDecision {
        estimated_hit_ratio: Some(0.5),
        ..RouteDecision::branch("affinity")
    };
    let tokens = [7; 100];
    let request = SelectWorkerInfo {
        tokens: Some(&tokens),
        request_text: Some("a text the tokens stand for"),
        ..Default::default()
    };
    let select = |chosen: usize| {
        let capture = selection("prefill").expect("a captured request");
        capture.selected(
            "prefill",
            "cache_aware",
            &ranks,
            &[chosen],
            &decision,
            &request,
        );
    };
    let spawned = ranks[0].clone();
    let request_1 = async {
        // Nothing to write: a leg no policy selected, and an encode leg.
        dispatched("prefill", &ranks[0]);
        assert!(selection("encode").is_none());
        // The selection made last, moved to the other rank by the rank mapping; once.
        select(1);
        select(0);
        dispatched("prefill", &ranks[1]);
        dispatched("prefill", &ranks[1]);
        // Work the request spawns writes its legs if it carries the request along.
        select(0);
        let plain = spawned.clone();
        tokio::spawn(async move { dispatched("prefill", &plain) })
            .await
            .unwrap();
        // As the routers spawn a prefill that outlives its request's task.
        tokio::spawn(route_trace::carry(async move {
            dispatched("prefill", &spawned)
        }))
        .await
        .unwrap();
    };
    capture::captured(&recorder, "request-1", None, request_1).await;
    // Outside a captured request there is nothing to write to.
    assert!(selection("prefill").is_none());
    dispatched("prefill", &ranks[0]);
    recorder.shutdown();

    let rows = files(&dir, 0, "shutdown").remove(0);
    let units = ["http://p:8000@0", "http://p:8000@1"];
    let row = |dispatched: &str, row: &Value| {
        let candidate = |unit: &str| json!({ "unit": unit, "healthy": true, "active": 0, "inflight_prefill": 0 });
        json!({ "v": 1, "row": "decision", "ts_ms": row["ts_ms"], "request_id": "request-1",
            "attempt": 0, "pool": "prefill", "policy": "cache_aware", "branch": "affinity",
            "prompt_tokens": 100, "candidates": [candidate(units[0]), candidate(units[1])],
            "chosen": units[0], "dispatched": dispatched })
    };
    // The estimate was of the rank the policy chose.
    assert_eq!(rows[0], row(units[1], &rows[0]));
    let mut kept = row(units[0], &rows[1]);
    kept["est_cached_tokens"] = 50.into();
    assert_eq!(rows[1], kept);
    assert_eq!(rows.len(), 2);
}

#[tokio::test]
async fn a_retrys_rows_keep_the_count_of_the_tokens_the_record_hashed() {
    let dir = TempDir::new().unwrap();
    let recorder = Arc::new(started(&dir, ROOMY));
    let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("http://w:8000").build());
    let workers = [worker];
    // A policy that routes without tokens: it sizes the prompt by its text.
    let request = SelectWorkerInfo {
        request_text: Some("a text of 28 bytes, 7 tokens"),
        ..Default::default()
    };
    let send = |status: StatusCode| {
        let (workers, request) = (&workers, &request);
        async move {
            let capture = selection("regular").expect("a captured request");
            let decision = RouteDecision::branch("new");
            capture.selected("regular", "dp_sticky", workers, &[0], &decision, request);
            dispatched("regular", &workers[0]);
            status.into_response()
        }
    };
    // The record hashed 48 tokens of this request before its first attempt.
    let retried = async {
        current().unwrap().set_blocks(48, blocks([1, 2, 3]));
        attempt(0, send(StatusCode::SERVICE_UNAVAILABLE)).await;
        attempt(1, send(StatusCode::OK)).await;
    };
    capture::captured(&recorder, "retried", None, retried).await;
    let estimated = async {
        attempt(0, send(StatusCode::OK)).await;
    };
    capture::captured(&recorder, "estimated", None, estimated).await;
    recorder.shutdown();

    let rows = files(&dir, 0, "shutdown").remove(0);
    let seen = |row: &Value| {
        let count = |key: &str| row.get(key).and_then(Value::as_u64);
        let kind = format!("{} {}", row["request_id"], row["row"]);
        let sizes = (count("prompt_tokens"), count("prompt_tokens_est"));
        (
            kind,
            row["attempt"].as_u64(),
            sizes,
            row.get("blocks").is_some(),
        )
    };
    let seen: Vec<_> = rows.iter().map(seen).collect();
    let row = |kind: &str, attempt, sizes, chain| (kind.to_string(), Some(attempt), sizes, chain);
    let expected = [
        row(r#""retried" "decision""#, 0, (Some(48), None), true),
        row(r#""retried" "end""#, 0, (None, None), false),
        // The retry's row has the count too, and the chain is written once.
        row(r#""retried" "decision""#, 1, (Some(48), None), false),
        // Nothing tokenized this one: the policies' estimate.
        row(r#""estimated" "decision""#, 0, (None, Some(7)), false),
    ];
    assert_eq!(seen, expected);
}

/// A pool of `count` workers, and what a policy that weighs a cost leaves of each: a
/// cost that orders them as no index does, and the tokens it counts reusable there,
/// the most at 50.
fn weighed_pool(count: usize) -> (Vec<Arc<dyn Worker>>, CandidateSink) {
    let worker = |at: usize| -> Arc<dyn Worker> {
        Arc::new(BasicWorkerBuilder::new(format!("http://w{at}:8000")).build())
    };
    let workers: Vec<_> = (0..count).map(worker).collect();
    let all: Vec<usize> = (0..count).collect();
    let sink = CandidateSink::default();
    sink.weigh(&workers, &all, |at, mut candidate| {
        candidate.gpu = Some(if at == 50 { 900 } else { at as u64 % 5 * 10 });
        candidate.with_cost((at * 37 % count) as f64)
    });
    (workers, sink)
}

#[tokio::test]
async fn a_large_pools_row_lists_the_picks_the_richest_and_the_cheapest_candidates() {
    let dir = TempDir::new().unwrap();
    let recorder = Arc::new(started(&dir, ROOMY));
    let whole_dir = TempDir::new().unwrap();
    let mut whole = started(&whole_dir, ROOMY);
    whole.max_candidates = 0;
    let whole = Arc::new(whole);
    // A leg of `count` candidates: the policy picks the first of `keep`, the rest of
    // `keep` is a shadow policy's pick, and the leg is sent to the candidate at `sent`.
    let leg = |recorder: &Arc<DecisionRecorder>, count: usize, keep: &'static [usize], sent| {
        let recorder = recorder.clone();
        async move {
            let (workers, sink) = weighed_pool(count);
            let info = SelectWorkerInfo {
                candidates: Some(&sink),
                ..Default::default()
            };
            let send = async {
                let capture = selection("prefill").expect("a captured request");
                let decision = RouteDecision::branch("min_cost");
                capture.selected("prefill", "agentic", &workers, keep, &decision, &info);
                dispatched("prefill", &workers[sent]);
            };
            capture::captured(&recorder, "request", None, send).await;
        }
    };
    // Of 64: the pick at 3, the shadow's at 20, the richest at 50 and the unit the rank
    // mapping sends the leg to, at 5, are none of them among the 16 cheapest.
    leg(&recorder, 64, &[3, 20], 5).await;
    leg(&recorder, 8, &[3], 3).await;
    leg(&whole, 64, &[3, 20], 5).await;
    recorder.shutdown();
    whole.shutdown();

    let listed = |count: usize, units: &[usize]| -> Value {
        let candidate = |&at: &usize| {
            let gpu = if at == 50 { 900 } else { at as u64 % 5 * 10 };
            json!({ "unit": format!("http://w{at}:8000"), "healthy": true, "active": 0,
                "inflight_prefill": 0, "cost": (at * 37 % count) as f64, "gpu": gpu })
        };
        units.iter().map(candidate).collect()
    };
    let rows = files(&dir, 0, "shutdown").remove(0);
    // In the pool's order: the picks, the richest, and the 12 cheapest of the 13 that
    // fit; the 13th gave way to the unit the leg was sent to, which comes last and is
    // listed as the policy weighed it.
    let kept = [0, 2, 3, 7, 14, 20, 21, 26, 33, 40, 45, 47, 50, 52, 59, 5];
    assert_eq!(rows[0]["candidates"], listed(64, &kept));
    assert_eq!(rows[0]["candidates_total"], 64);
    let sent = |row: &Value| (row["chosen"].clone(), row["dispatched"].clone());
    let (picked, mapped) = (json!("http://w3:8000"), json!("http://w5:8000"));
    assert_eq!(sent(&rows[0]), (picked.clone(), mapped.clone()));
    // A pool within the cap is listed whole and says no total.
    assert_eq!(rows[1]["candidates"], listed(8, &[0, 1, 2, 3, 4, 5, 6, 7]));
    assert!(rows[1].get("candidates_total").is_none(), "{}", rows[1]);
    // And so is any pool where the cap is 0.
    let rows = files(&whole_dir, 0, "shutdown").remove(0);
    let all: Vec<usize> = (0..64).collect();
    assert_eq!(rows[0]["candidates"], listed(64, &all));
    assert!(rows[0].get("candidates_total").is_none());
    assert_eq!(sent(&rows[0]), (picked, mapped));

    // Of equal costs the earlier in the pool: a pool whose candidates cost alike lists
    // its first beside the pick, and the last of them is the one that gives way.
    let (workers, _) = weighed_pool(64);
    let alike = CandidateSink::default();
    alike.weigh(&workers, &all, |_, candidate| candidate.with_cost(1.0));
    let cut = candidates::list(&workers, &alike.take(), &[40], 4);
    let units: Vec<&str> = cut.candidates.iter().map(|c| &*c.unit).collect();
    let first = ["http://w0:8000", "http://w1:8000", "http://w2:8000"];
    assert_eq!(units, [first[0], first[1], first[2], "http://w40:8000"]);
    assert_eq!((cut.total, cut.spare), (Some(64), Some(2)));
}

#[tokio::test]
async fn a_large_pools_row_lists_the_candidate_with_the_longest_device_hit() {
    let dir = TempDir::new().unwrap();
    let recorder = Arc::new(started(&dir, ROOMY));
    // 64 candidates of two tiers. The one at 50 holds the most in all, 100 tokens
    // on its device and 800 in its store; the one at 30 holds the most on a device,
    // 500, is not among the 16 cheapest, and is out of service or not.
    let tiers = |at: usize| match at {
        50 => (100, Some(800)),
        30 => (500, None),
        at => (at as u64 % 5 * 10, None),
    };
    let worker = |at: usize| -> Arc<dyn Worker> {
        Arc::new(BasicWorkerBuilder::new(format!("http://w{at}:8000")).build())
    };
    let workers: Vec<_> = (0..64).map(worker).collect();
    let all: Vec<usize> = (0..64).collect();
    for healthy in [true, false] {
        workers[30].set_healthy(healthy);
        let sink = CandidateSink::default();
        sink.weigh(&workers, &all, |at, mut candidate| {
            let (gpu, store) = tiers(at);
            (candidate.gpu, candidate.store) = (Some(gpu), store);
            candidate.with_cost((at * 37 % 64) as f64)
        });
        let info = SelectWorkerInfo {
            candidates: Some(&sink),
            ..Default::default()
        };
        let send = async {
            let capture = selection("prefill").expect("a captured request");
            let decision = RouteDecision::branch("kv_affinity");
            capture.selected("prefill", "cache_aware", &workers, &[3], &decision, &info);
            dispatched("prefill", &workers[3]);
        };
        capture::captured(&recorder, "request", None, send).await;
    }
    recorder.shutdown();

    let rows = files(&dir, 0, "shutdown").remove(0);
    let listed = |row: &Value| -> Vec<(String, u64)> {
        let candidate = |candidate: &Value| {
            let unit = candidate["unit"].as_str().unwrap();
            let unit = unit
                .trim_start_matches("http://w")
                .trim_end_matches(":8000");
            (unit.to_string(), candidate["gpu"].as_u64().unwrap())
        };
        row["candidates"]
            .as_array()
            .unwrap()
            .iter()
            .map(candidate)
            .collect()
    };
    let units = |units: &[usize]| -> Vec<(String, u64)> {
        let unit = |&at: &usize| (at.to_string(), tiers(at).0);
        units.iter().map(unit).collect()
    };
    // The pick, the richest, the longest on a device, and the 13 cheapest.
    let kept = [0, 2, 3, 7, 14, 21, 26, 28, 30, 33, 40, 45, 47, 50, 52, 59];
    assert_eq!(listed(&rows[0]), units(&kept));
    // Out of service, the unit at 30 is not kept for its hit: the next longest on a
    // device is the richest, at 50, and a 14th of the cheapest takes the place.
    let kept = [0, 2, 3, 7, 9, 14, 21, 26, 28, 33, 40, 45, 47, 50, 52, 59];
    assert_eq!(listed(&rows[1]), units(&kept));
    assert_eq!(rows[1]["candidates_total"], 64);
}

#[tokio::test]
async fn a_large_pool_whose_policy_weighs_no_cost_lists_the_kept_units_alone() {
    let dir = TempDir::new().unwrap();
    let recorder = Arc::new(started(&dir, ROOMY));
    // The load of the candidate at `at`: prefill tokens in flight first, then requests.
    let load = |at: usize| (at * 37 % 64 / 8 * 100, at * 37 % 64 % 8);
    let worker = |at: usize| -> Arc<dyn Worker> {
        let worker = BasicWorkerBuilder::new(format!("http://w{at}:8000")).build();
        let (prefill, requests) = load(at);
        worker.charge_prefill_tokens(prefill);
        (0..requests).for_each(|_| worker.increment_load());
        Arc::new(worker)
    };
    let workers: Vec<_> = (0..64).map(worker).collect();
    // A leg of `policy`, which left `weighed` or nothing: it picks the first of `keep`,
    // the rest of `keep` is a shadow policy's pick, and the leg is sent to the
    // candidate at `sent`.
    async fn leg(
        recorder: &Arc<DecisionRecorder>,
        workers: &[Arc<dyn Worker>],
        policy: &'static str,
        weighed: Option<&CandidateSink>,
        keep: &[usize],
        sent: usize,
    ) {
        let info = SelectWorkerInfo {
            candidates: weighed,
            ..Default::default()
        };
        let send = async {
            let capture = selection("regular").expect("a captured request");
            let decision = RouteDecision::branch("any");
            capture.selected("regular", policy, workers, keep, &decision, &info);
            dispatched("regular", &workers[sent]);
        };
        capture::captured(recorder, "request", None, send).await;
    }
    // `round_robin` weighs nothing. Its pick is among the most loaded.
    leg(&recorder, &workers, "round_robin", None, &[3], 3).await;
    leg(&recorder, &workers, "round_robin", None, &[3, 20], 5).await;
    // `cache_aware` by its tree weighs no cost and credits one candidate.
    let all: Vec<usize> = (0..64).collect();
    let credited = CandidateSink::default();
    credited.weigh(&workers, &all, |at, mut candidate| {
        candidate.predicted = (at == 50).then_some(300);
        candidate
    });
    leg(&recorder, &workers, "cache_aware", Some(&credited), &[3], 3).await;
    recorder.shutdown();

    let rows = files(&dir, 0, "shutdown").remove(0);
    let candidate = |&at: &usize| {
        let (prefill, requests) = load(at);
        json!({ "unit": format!("http://w{at}:8000"), "healthy": true, "active": requests,
            "inflight_prefill": prefill })
    };
    let listed = |units: &[usize]| -> Value { units.iter().map(&candidate).collect() };
    // The pick alone, with its load, and none of the least loaded.
    assert_eq!(rows[0]["candidates"], listed(&[3]));
    assert_eq!(rows[0]["candidates_total"], 64);
    // Beside it the shadow's pick, and last the unit the rank mapping sent the leg to.
    assert_eq!(rows[1]["candidates"], listed(&[3, 20, 5]));
    assert_eq!(rows[1]["candidates_total"], 64);
    // The pick and the candidate the policy credits, as it weighed them.
    let mut credit = listed(&[3, 50]);
    credit[1]["predicted"] = json!(300);
    assert_eq!(rows[2]["candidates"], credit);
    assert_eq!(rows[2]["candidates_total"], 64);

    // A pool within the cap is listed whole, weighed or not.
    let within = candidates::list(&workers[..16], &[], &[3], 16);
    assert_eq!((within.candidates.len(), within.total), (16, None));
}

#[tokio::test]
async fn a_candidate_is_as_healthy_as_the_policy_that_weighed_it_saw_it() {
    let dir = TempDir::new().unwrap();
    let recorder = Arc::new(started(&dir, ROOMY));
    let (workers, weighed) = weighed_pool(2);
    // The worker the policy picked fails before the row is built.
    workers[1].set_healthy(false);
    let info = SelectWorkerInfo {
        candidates: Some(&weighed),
        ..Default::default()
    };
    let send = async {
        let capture = selection("regular").expect("a captured request");
        let decision = RouteDecision::branch("any");
        capture.selected("regular", "agentic", &workers, &[1], &decision, &info);
        dispatched("regular", &workers[1]);
    };
    capture::captured(&recorder, "request", None, send).await;
    recorder.shutdown();
    let rows = files(&dir, 0, "shutdown").remove(0);
    let healthy = |at: usize| &rows[0]["candidates"][at]["healthy"];
    assert_eq!((healthy(0), healthy(1)), (&json!(true), &json!(true)));
}

/// `dp_sticky` places a session away from the worker its request failed on: its
/// placement weighs the other workers alone, by their indexes among those.
#[tokio::test]
async fn a_row_names_the_units_a_policy_weighed_among_a_part_of_its_pool() {
    use crate::{
        core::placement::{policy_apply::apply_policy, RequestDescriptor},
        policies::{DpStickyConfig, LoadBalancingPolicy, SessionAffinityPolicy},
    };
    let dir = TempDir::new().unwrap();
    let recorder = Arc::new(started(&dir, ROOMY));
    // Three prefill workers with 0, 100 and 200 prompt tokens in flight.
    let prefill = |at: usize| -> Arc<dyn Worker> {
        let pool = WorkerType::Prefill {
            bootstrap_port: None,
        };
        let worker = BasicWorkerBuilder::new(format!("http://p{at}:8000")).worker_type(pool);
        let worker = worker.build();
        worker.charge_prefill_tokens(at * 100);
        Arc::new(worker)
    };
    let workers: Vec<_> = (0..3).map(prefill).collect();
    let policy = SessionAffinityPolicy::dp_sticky_prefill(DpStickyConfig::default());
    let mut headers = http::HeaderMap::new();
    headers.insert("x-session-id", "s".parse().unwrap());
    let descriptor = RequestDescriptor {
        headers: Some(&headers),
        ..Default::default()
    };
    let request = async {
        for expected in [0, 1] {
            let placed = apply_policy(&workers, &policy, &descriptor, None).await;
            let placed = placed.unwrap().worker;
            assert_eq!(placed.url(), workers[expected].url());
            dispatched("prefill", &placed);
            policy.on_dispatch_failed(Some(&headers), &placed);
        }
    };
    capture::captured(&recorder, "request", Some("s"), request).await;
    recorder.shutdown();

    let rows = files(&dir, 0, "shutdown").remove(0);
    let candidate = |&at: &usize| {
        json!({ "unit": format!("http://p{at}:8000"), "healthy": true, "active": 0,
            "inflight_prefill": at * 100, "cost": at as f64 * 100.0 })
    };
    let listed = |units: &[usize]| -> Value { units.iter().map(&candidate).collect() };
    assert_eq!(rows[0]["branch"], "new");
    assert_eq!(rows[0]["candidates"], listed(&[0, 1, 2]));
    // Placed again among the last two: the row names those, each with its own load.
    assert_eq!(rows[1]["branch"], "rebind");
    assert_eq!(rows[1]["candidates"], listed(&[1, 2]));
    assert_eq!(rows[1]["chosen"], "http://p1:8000");
}

#[tokio::test]
async fn a_prompts_blocks_are_hashed_as_the_index_hashes_them_and_follow_its_session() {
    let turns: [(&str, Vec<u32>); 4] = [
        ("t1", (0..40).collect()),
        ("t2", (0..70).collect()),
        ("t3", (0..35).chain(100..120).collect()),
        ("t4", (0..3).collect()),
    ];
    for kv_events in [false, true] {
        let agentic = |config: &mut RouterConfig| {
            config.policy = PolicyConfig::Agentic {
                request_token_equivalent: 512,
                eviction_interval_secs: 0,
                max_tree_size: 1 << 20,
            };
            config.kv_events = kv_events;
        };
        let served = Served::with(agentic).await;
        let generate = |request_id, session, tokens| served.generate(request_id, session, tokens);
        // The index hashes by ATOM's block size until a rank of the pool reports its own.
        assert_eq!(
            generate("before", "another", &turns[0].1).await,
            StatusCode::OK
        );
        let (scheme, block) = match &served.context.kv_event_monitor {
            Some(index) => {
                let source = |block_size| KvEventSource {
                    endpoint: "not an endpoint".to_string(),
                    block_size,
                    ..Default::default()
                };
                index.attach("http://rank:8000", "m", "regular", 0, source(4));
                // Of ranks that differ, the smallest; of a pool with none, ATOM's.
                index.attach("http://rank-2:8000", "m", "regular", 1, source(8));
                let models = [Some("m"), None, Some("another model")];
                let sizes = models.map(|model| index.block_size(model, "regular"));
                assert_eq!(
                    (sizes, index.block_size(Some("m"), "prefill")),
                    ([4, 4, 16], 16)
                );
                ("engine", 4)
            }
            None => ("router", 16),
        };
        for (request_id, tokens) in &turns {
            assert_eq!(
                generate(request_id, "session", tokens).await,
                StatusCode::OK
            );
        }
        let rows = served.rows();
        let decision = |row: &&Value| row["row"] == "decision";
        let decisions: Vec<Value> = rows.iter().filter(decision).cloned().collect();
        assert_eq!(decisions.len(), 5);

        let before = json!({ "scheme": scheme, "block": 16 });
        assert_eq!(
            (&decisions[0]["hash"], &decisions[0]["prompt_tokens"]),
            (&before, &json!(40))
        );
        let chains = rebuilt(&decisions);
        assert_eq!(chains[0], ("before", block_hashes(&turns[0].1, 16)));
        for (i, (request_id, tokens)) in turns.iter().enumerate() {
            let row = &decisions[i + 1];
            assert_eq!(row["hash"], json!({ "scheme": scheme, "block": block }));
            assert_eq!(row["prompt_tokens"], tokens.len());
            assert_eq!(chains[i + 1], (*request_id, block_hashes(tokens, block)));
        }
        // Each turn is written as what it adds to the one before: its full blocks
        // past the 40 tokens of the first, then past the 35 it shares with the second.
        let added = |row: usize| {
            let blocks = &decisions[row]["blocks"];
            let append = blocks["append"].as_array().unwrap().len();
            (
                blocks["after"].as_str(),
                blocks["keep"].as_u64().unwrap() as u32,
                append as u32,
            )
        };
        assert_eq!(added(1), (None, 0, 40 / block));
        assert_eq!(added(2), (Some("t1"), 40 / block, 70 / block - 40 / block));
        assert_eq!(added(3), (Some("t2"), 35 / block, 55 / block - 35 / block));
        assert_eq!(added(4), (None, 0, 0));
        // One scheme and block size hold for a file only without KV events.
        let meta: Value = serde_json::from_str(&lines(&served.dir)[0][0]).unwrap();
        let whole_file = (!kv_events).then(|| json!({ "scheme": "router", "block": 16 }));
        assert_eq!(meta.get("hash"), whole_file.as_ref());
    }
}

#[tokio::test]
async fn tokens_the_index_cannot_match_are_hashed_for_analysis_or_not_at_all() {
    // `prefix_hash` alone routes by tokens without the tokenizer's special tokens,
    // which are not the engines' blocks, even where the router follows KV events.
    let prefix_hash = |config: &mut RouterConfig| {
        config.policy = PolicyConfig::PrefixHash {
            prefix_token_count: 256,
            load_factor: 1.25,
        };
        config.kv_events = true;
    };
    let served = Served::with(prefix_hash).await;
    let tokens: Vec<u32> = (0..40).collect();
    let text = [("x-request-id", "text")];
    let status = served.send("/generate", &text, json!({ "input_ids": tokens }));
    assert_eq!(status.await, StatusCode::OK);
    // An engine keys the blocks of a prompt with media by the media too.
    let media = [("x-request-id", "media")];
    let body = json!({ "input_ids": tokens, "image_data": "https://example.com/a.png" });
    assert_eq!(served.send("/generate", &media, body).await, StatusCode::OK);
    let rows = served.rows();
    assert_eq!(rows[0]["hash"], json!({ "scheme": "router", "block": 16 }));
    assert_eq!(rebuilt(&rows[..1]), [("text", block_hashes(&tokens, 16))]);
    let media = &rows[2];
    assert_eq!(
        (&media["request_id"], &media["prompt_tokens"]),
        (&json!("media"), &json!(40))
    );
    assert!(
        media.get("hash").is_none() && media.get("blocks").is_none(),
        "{media}"
    );
}

#[tokio::test]
async fn a_pd_request_writes_its_chain_in_its_first_row_and_in_no_other_leg_or_retry() {
    let agentic_prefill = |config: &mut RouterConfig| {
        let agentic = PolicyConfig::Agentic {
            request_token_equivalent: 512,
            eviction_interval_secs: 0,
            max_tree_size: 1 << 20,
        };
        config.mode = prefill_decode(agentic, None);
    };
    let served = Served::with(agentic_prefill).await;
    served.failures.store(1, Ordering::SeqCst);
    let tokens: Vec<u32> = (0..40).collect();
    let status = served.generate("request", "session", &tokens).await;
    assert_eq!(status, StatusCode::OK);

    let rows = served.rows();
    let decision = |row: &&Value| row["row"] == "decision";
    let decisions: Vec<&Value> = rows.iter().filter(decision).collect();
    let attempts: HashSet<_> = decisions
        .iter()
        .map(|row| row["attempt"].as_u64())
        .collect();
    assert_eq!(attempts, HashSet::from([Some(0), Some(1)]), "{rows:?}");
    let chained: Vec<_> = decisions
        .iter()
        .map(|row| (row["pool"].as_str(), row.get("blocks").is_some()))
        .collect();
    assert_eq!(chained[0], (Some("prefill"), true));
    assert!(
        chained.len() >= 3 && chained[1..].iter().all(|(_, chained)| !chained),
        "{chained:?}"
    );
    // A reader has every row's chain from the first.
    let chain = ("request", block_hashes(&tokens, 16));
    assert_eq!(rebuilt(&rows), vec![chain; decisions.len()]);
}

#[tokio::test]
async fn a_request_routed_without_tokens_is_tokenized_for_its_chain_alone_if_asked() {
    // 48 tokens, three blocks; and a prompt above what the router tokenizes.
    let prompt = ["Hello world test token"; 12].join(" ");
    let long = ["Hello world test token"; 24].join(" ");
    let ids: Vec<u32> = (0..40).collect();
    let mut rows_of = Vec::new();
    // The chain is the index's own where the router follows KV events.
    for (tokenize, kv_events) in [(false, false), (true, false), (true, true)] {
        let dp_sticky = |config: &mut RouterConfig| {
            config.mode = prefill_decode(PolicyConfig::dp_sticky(), None);
            config.decision_record.tokenize = tokenize;
            config.kv_events = kv_events;
            config.prepare_pool.max_tokenize_bytes = Some(400);
        };
        let served = Served::with(dp_sticky).await;
        served.tokenizer().await;
        // A request whose prefill is in flight while the others are placed.
        let held = async {
            let body = json!({ "model": "m", "prompt": prompt, "hold": true });
            let headers = [("x-request-id", "held")];
            served.send("/v1/completions", &headers, body).await
        };
        let others = async {
            while served.sent.lock().is_empty() {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
            served.hashed().await;
            for (request_id, prompt) in [("text", &prompt), ("long", &long)] {
                let headers = [("x-request-id", request_id), ("x-session-id", "session")];
                let body = json!({ "model": "m", "prompt": prompt });
                let status = served.send("/v1/completions", &headers, body).await;
                assert_eq!(status, StatusCode::OK);
            }
            let status = served.generate("ids", "session", &ids).await;
            assert_eq!(status, StatusCode::OK);
            served.gate.add_permits(1);
        };
        assert_eq!(tokio::join!(held, others).0, StatusCode::OK);
        let rows = served.rows();

        let hashes = |row: &Value| (row.get("hash").cloned(), row.get("blocks").cloned());
        let chained: Vec<_> = rows.iter().map(hashes).collect();
        let scheme = if kv_events { "engine" } else { "router" };
        let hash = Some(json!({ "scheme": scheme, "block": 16 }));
        let whole = |chain: Vec<u64>| Some(json!({ "keep": 0, "append": chain }));
        // The held request's prefill and decode rows; a prefill, a decode and an end
        // row of each of the others; the held request's end row. A chain in the
        // first row of the prompt, both times, and of the request that came with its
        // tokens; none of the prompt the router does not tokenize.
        let tokens: Vec<u32> = [1, 2, 3, 4].repeat(12);
        let mut expected = vec![(None, None); 12];
        // A row's `prompt_tokens` and `prompt_tokens_est`. Without tokens the
        // policies estimate them by the bytes of the routing text: the prompt, or
        // the token IDs as the request wrote them.
        let (text, long_text, none) = ((None, Some(69)), (None, Some(138)), (None, None));
        let ids_text = (None, Some(28));
        let mut sizes = vec![text, text, text, text, none, long_text, long_text, none];
        sizes.extend([ids_text, ids_text, none, none]);
        if tokenize {
            let prompt_chain = whole(block_hashes(&tokens, 16));
            expected[0] = (hash.clone(), prompt_chain.clone());
            expected[2] = (hash.clone(), prompt_chain);
            expected[8] = (hash, whole(block_hashes(&ids, 16)));
            // The record knows how many tokens it hashed.
            sizes[..4].fill((Some(48), None));
            sizes[8..10].fill((Some(40), None));
        }
        assert_eq!(chained, expected, "tokenize {tokenize}, {scheme}");
        let count = |row: &Value, key: &str| row.get(key).and_then(Value::as_u64);
        let sized = |row: &Value| (count(row, "prompt_tokens"), count(row, "prompt_tokens_est"));
        let sized: Vec<_> = rows.iter().map(sized).collect();
        assert_eq!(sized, sizes, "tokenize {tokenize}, {scheme}");
        // The policies saw no tokens either way: the held prefill is charged with the
        // estimate by its text, where the next request is placed.
        let charged = &rows[2]["candidates"][0]["inflight_prefill"];
        assert_eq!(*charged, 69, "tokenize {tokenize}: {}", rows[2]);
        let meta: Value = serde_json::from_str(&lines(&served.dir)[0][0]).unwrap();
        assert_eq!(meta["capture"]["tokenize"], tokenize);

        // What else a row says, whichever router wrote it.
        let url = served.url.clone();
        let rest = move |row: &Value| {
            let mut row = row.as_object().unwrap().clone();
            let differ = ["ts_ms", "session", "t_dispatch_ms", "t_first_byte_ms"];
            let chain = ["hash", "blocks", "prompt_tokens", "prompt_tokens_est"];
            row.retain(|key, _| !differ.contains(&&**key) && !chain.contains(&&**key));
            Value::Object(row).to_string().replace(&url, "")
        };
        rows_of.push(rows.iter().map(rest).collect::<Vec<_>>());
    }
    assert_eq!(rows_of[0], rows_of[1]);
    assert_eq!(rows_of[0], rows_of[2]);
}

/// A tokenizer that takes its time over every prompt: the words of [`MockTokenizer`],
/// each encoding as slow as a tokenizer that is not ready, and the prompts it has
/// begun. One that would take for ever panics instead.
///
/// [`MockTokenizer`]: crate::tokenizer::MockTokenizer
struct SlowTokenizer(crate::tokenizer::MockTokenizer, Duration, Arc<AtomicUsize>);

impl SlowTokenizer {
    /// Registers one for the model `m` of `served` that takes `takes` a prompt;
    /// the prompts it has begun.
    async fn register(served: &Served, takes: Duration) -> Arc<AtomicUsize> {
        let begun = Arc::new(AtomicUsize::new(0));
        let slow = Self(crate::tokenizer::MockTokenizer::new(), takes, begun.clone());
        let slow: Arc<dyn crate::tokenizer::traits::Tokenizer> = Arc::new(slow);
        let registry = &served.context.tokenizer_registry;
        let loaded = registry.load("slow", "m", "slow", || async { Ok(slow) });
        loaded.await.unwrap();
        begun
    }
}

impl crate::tokenizer::traits::Encoder for SlowTokenizer {
    fn encode(
        &self,
        input: &str,
        special: bool,
    ) -> anyhow::Result<crate::tokenizer::traits::Encoding> {
        self.2.fetch_add(1, Ordering::SeqCst);
        assert!(self.1 < Duration::MAX, "a tokenizer that panics");
        std::thread::sleep(self.1);
        self.0.encode(input, special)
    }

    fn encode_batch(
        &self,
        inputs: &[&str],
        special: bool,
    ) -> anyhow::Result<Vec<crate::tokenizer::traits::Encoding>> {
        self.0.encode_batch(inputs, special)
    }
}

impl crate::tokenizer::traits::Decoder for SlowTokenizer {
    fn decode(&self, token_ids: &[u32], skip_special_tokens: bool) -> anyhow::Result<String> {
        self.0.decode(token_ids, skip_special_tokens)
    }
}

impl crate::tokenizer::traits::Tokenizer for SlowTokenizer {
    fn vocab_size(&self) -> usize {
        self.0.vocab_size()
    }

    fn get_special_tokens(&self) -> &crate::tokenizer::traits::SpecialTokens {
        self.0.get_special_tokens()
    }

    fn token_to_id(&self, token: &str) -> Option<u32> {
        self.0.token_to_id(token)
    }

    fn id_to_token(&self, id: u32) -> Option<String> {
        self.0.id_to_token(id)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_request_is_answered_before_and_whatever_becomes_of_its_tokens_for_the_record() {
    let prompt = ["Hello world test token"; 12].join(" ");
    // A request has 300 ms to be prepared in. Its tokenization for the record
    // takes 1.5 s, or panics.
    for takes in [Duration::from_millis(1500), Duration::MAX] {
        let hurried = |config: &mut RouterConfig| {
            config.mode = prefill_decode(PolicyConfig::dp_sticky(), None);
            config.decision_record.tokenize = true;
            config.prepare_pool.prepare_timeout_ms = 300;
        };
        let served = Served::with(hurried).await;
        let begun = SlowTokenizer::register(&served, takes).await;
        let body = json!({ "model": "m", "prompt": prompt });
        let headers = [("x-request-id", "request")];
        let response = served.respond("/v1/completions", &headers, body).await;
        let status = response.status();
        let body = axum::body::to_bytes(response.into_body(), 1 << 20).await;
        assert_eq!(status, StatusCode::OK, "{body:?}");
        let panics = takes == Duration::MAX;
        // The request is answered while its prompt is still being tokenized.
        assert!(
            panics || served.hashing(),
            "the request waited for its tokens"
        );
        // The thread that tokenized it is there for the next request, also after a panic.
        served.hashed().await;
        let rows = served.rows();
        assert_eq!(begun.load(Ordering::SeqCst), 1);
        // Its rows are written once the tokens are there, with their chain, and
        // without it if there are none: a decision of each pool, and the end.
        let kinds: Vec<_> = rows
            .iter()
            .map(|row| row["row"].as_str().unwrap())
            .collect();
        assert_eq!(kinds, ["decision", "decision", "end"], "{rows:?}");
        let sized = |key: &str| rows[..2].iter().map(|row| row[key].as_u64()).collect();
        let (tokens, estimated): (Vec<_>, Vec<_>) =
            (sized("prompt_tokens"), sized("prompt_tokens_est"));
        match panics {
            false => {
                assert!(rows[0].get("blocks").is_some(), "{}", rows[0]);
                assert_eq!((tokens, estimated), (vec![Some(48); 2], vec![None; 2]));
            }
            true => {
                assert!(rows[0].get("blocks").is_none(), "{}", rows[0]);
                assert_eq!((tokens, estimated), (vec![None; 2], vec![Some(69); 2]));
            }
        }
    }
}

#[tokio::test]
async fn rows_wait_for_the_tokens_of_their_request_and_are_written_without_them_if_none_come() {
    let dir = TempDir::new().unwrap();
    let (mut recorder, writer, queue) =
        DecisionRecorder::parts(dir.path(), meta(), ROOMY, QUEUED).unwrap();
    // Threads of the record that take one request at a time, and here none at all
    // until the test runs what waits for them.
    let (jobs, waiting) = bounded::<AsideJob>(1);
    recorder.aside = Some(Aside {
        jobs,
        unfinished: Arc::default(),
    });
    let recorder = Arc::new(recorder);
    let metrics = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let rendered = metrics.handle();
    let _metrics = ::metrics::set_default_local_recorder(&metrics);
    let untokenized = |count: usize| {
        let counted = format!(r#"mesh_decision_record_rows_total{{result="untokenized"}} {count}"#);
        rendered.render().contains(&counted)
    };
    let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("http://w:8000").build());
    let workers = [worker];
    // A request of a policy that routes without tokens, which sizes it by its text
    // and expects half of it to be reused.
    let request = |hashed: Option<(usize, PromptBlocks)>| {
        let workers = &workers;
        async move {
            let capture = current().unwrap();
            capture.tokenize_aside(move |_| hashed);
            let info = SelectWorkerInfo {
                request_text: Some("a text of 28 bytes, 7 tokens"),
                ..Default::default()
            };
            let decision = RouteDecision {
                estimated_hit_ratio: Some(0.5),
                ..RouteDecision::branch("new")
            };
            capture.selected("regular", "cache_aware", workers, &[0], &decision, &info);
            dispatched("regular", &workers[0]);
            capture.end(200, None, None, None);
        }
    };
    // The first is handed to the threads: its rows wait.
    capture::captured(
        &recorder,
        "hashed",
        None,
        request(Some((48, blocks([1, 2, 3])))),
    )
    .await;
    assert_eq!(queue.len(), 0);
    // The threads take no second one: it is not tokenized, and its rows do not wait.
    capture::captured(&recorder, "refused", None, request(None)).await;
    assert_eq!(queue.len(), 2);
    assert!(untokenized(1), "{}", rendered.render());
    // The first one's tokens are there: its rows follow.
    waiting.recv().unwrap()();
    assert_eq!(queue.len(), 4);
    // A request the router cannot tokenize, and one whose job is dropped unrun.
    capture::captured(&recorder, "untokenized", None, request(None)).await;
    assert_eq!(queue.len(), 4);
    waiting.recv().unwrap()();
    assert!(untokenized(2), "{}", rendered.render());
    capture::captured(&recorder, "dropped", None, request(None)).await;
    drop(waiting.recv().unwrap());
    assert!(untokenized(3), "{}", rendered.render());
    assert_eq!(queue.len(), 8);
    drop(recorder);
    writer.run(queue);

    let rows = files(&dir, 0, "shutdown").remove(0);
    let seen = |row: &Value| {
        let count = |key: &str| row.get(key).and_then(Value::as_u64);
        let kind = format!("{} {}", row["request_id"], row["row"]);
        let sizes = (count("prompt_tokens"), count("prompt_tokens_est"));
        (
            kind,
            sizes,
            count("est_cached_tokens"),
            row.get("blocks").is_some(),
        )
    };
    let seen: Vec<_> = rows.iter().map(seen).collect();
    let row = |kind: &str, sizes, reused, chain| (kind.to_string(), sizes, reused, chain);
    let expected = [
        row(r#""refused" "decision""#, (None, Some(7)), Some(4), false),
        row(r#""refused" "end""#, (None, None), None, false),
        // Sized by the tokens the record hashed, as is the reuse the policy expects.
        row(r#""hashed" "decision""#, (Some(48), None), Some(24), true),
        row(r#""hashed" "end""#, (None, None), None, false),
        row(
            r#""untokenized" "decision""#,
            (None, Some(7)),
            Some(4),
            false,
        ),
        row(r#""untokenized" "end""#, (None, None), None, false),
        row(r#""dropped" "decision""#, (None, Some(7)), Some(4), false),
        row(r#""dropped" "end""#, (None, None), None, false),
    ];
    assert_eq!(seen, expected);
}

/// The response of a vLLM pair ends without its prefill worker's answer: the client
/// has it whole, and the end row waits for the cached tokens that answer reports,
/// up to the 5 seconds the reconciliation waits.
#[tokio::test(start_paused = true)]
async fn a_vllm_pairs_end_row_is_written_when_its_prefill_answer_is_read_or_given_up() {
    use crate::observability::{
        request::{PrefillUsage, RequestMetrics},
        usage::Usage,
    };
    let dir = TempDir::new().unwrap();
    let (recorder, writer, queue) =
        DecisionRecorder::parts(dir.path(), meta(), ROOMY, QUEUED).unwrap();
    let recorder = Arc::new(recorder);
    let body = r#"{"usage":{"prompt_tokens":100,"completion_tokens":7,"prompt_tokens_details":{"cached_tokens":99}}}"#;
    for (request_id, answers) in [("late", true), ("never", false)] {
        let prefill = PrefillUsage::default();
        let mut response = Response::new(Body::from(body));
        response.extensions_mut().insert(prefill.clone());
        let ended = queue.len();
        let request = async {
            let metrics = RequestMetrics::new("http", "pd", "m", "/v1/completions", false);
            let response = metrics.reconcile("prefill", None).wrap_response(response);
            axum::body::to_bytes(response.into_body(), 4096).await
        };
        let read = capture::captured(&recorder, request_id, None, request).await;
        // The client has the whole response, and no end row is written yet.
        assert_eq!(read.unwrap(), body);
        tokio::time::sleep(Duration::from_millis(4990)).await;
        assert_eq!(queue.len(), ended);
        if answers {
            prefill.answered(Some(Usage {
                prompt: 100,
                completion: 1,
                cached: Some(40),
            }));
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!(queue.len(), ended + 1);
    }
    drop(recorder);
    writer.run(queue);
    let rows = files(&dir, 0, "shutdown").remove(0);
    let ended = |row: &Value| {
        let count = |key: &str| row.get(key).and_then(Value::as_u64);
        let request_id = row["request_id"].as_str().unwrap().to_string();
        let reported = (count("engine_prompt_tokens"), count("engine_cached_tokens"));
        (request_id, row["status"].as_u64(), reported)
    };
    let ended: Vec<_> = rows.iter().map(ended).collect();
    let row = |request_id: &str, reported| (request_id.to_string(), Some(200), reported);
    // The prefill worker's count, not the decode engine's 99; and none, with the
    // response's prompt tokens, where the answer did not come in time.
    let expected = [
        row("late", (Some(100), Some(40))),
        row("never", (Some(100), None)),
    ];
    assert_eq!(ended, expected);
}

#[test]
fn a_shutdown_does_not_wait_for_a_writer_that_does_not_end() {
    let dir = TempDir::new().unwrap();
    // A writer that is stalled in its file system: it takes no row and does not end.
    let (recorder, _writer, _queue) =
        DecisionRecorder::parts(dir.path(), meta(), ROOMY, QUEUED).unwrap();
    let (release, stalled) = std::sync::mpsc::channel::<()>();
    let writer = std::thread::spawn(move || {
        let _ = stalled.recv();
    });
    *recorder.writer.lock() = Some(writer);
    // The queue has room for the stop, so only the writer's end is waited for.
    let (done, stopped) = std::sync::mpsc::channel();
    let stop = move || {
        recorder.stop(Duration::from_millis(50));
        done.send(recorder).unwrap();
    };
    std::thread::spawn(stop);
    let stopped = stopped.recv_timeout(Duration::from_secs(30));
    assert!(stopped.is_ok(), "the shutdown waits for the writer");
    release.send(()).unwrap();
}

#[tokio::test]
async fn a_rows_cap_is_the_one_the_router_was_started_with() {
    let capped = |config: &mut RouterConfig| {
        config.mode = prefill_decode(PolicyConfig::dp_sticky(), None);
        config.decision_record.max_candidates = 2;
    };
    let served = Served::with(capped).await;
    Served::register(&served.context, &served.url, &["p1", "p2", "p3"]);
    let status = served.post(&[("x-request-id", "request")], None).await;
    assert_eq!(status, StatusCode::OK);
    let rows = served.rows();
    // Of four prefill workers two are listed; the one decode worker is.
    let listed = |row: &Value| {
        let candidates = row["candidates"].as_array().unwrap().len();
        (candidates, row.get("candidates_total").cloned())
    };
    assert_eq!(listed(&rows[0]), (2, Some(json!(4))));
    assert_eq!(listed(&rows[1]), (1, None));
    let meta: Value = serde_json::from_str(&lines(&served.dir)[0][0]).unwrap();
    assert_eq!(meta["capture"]["max_candidates"], 2);
}

#[tokio::test]
async fn a_router_places_requests_alike_whether_it_records_and_tokenizes_them_or_not() {
    let mut placed = Vec::new();
    for (record, tokenize) in [(false, false), (true, false), (true, true)] {
        let dp_sticky = |config: &mut RouterConfig| {
            let dp_sticky = PolicyConfig::dp_sticky;
            config.mode = prefill_decode(dp_sticky(), Some(dp_sticky()));
            config.decision_record.tokenize = tokenize;
            if !record {
                config.decision_record.dir = None;
            }
        };
        let served = Served::with(dp_sticky).await;
        Served::register(&served.context, &served.url, &["p1", "p2", "d1", "d2"]);
        served.tokenizer().await;
        // Five sessions of three turns, and a request without a session after each.
        for request in 0..20 {
            let request_id = format!("request-{request}");
            let session = format!("session-{}", request % 5);
            let mut headers = vec![("x-request-id", &*request_id)];
            if request % 4 != 3 {
                headers.push(("x-session-id", &*session));
            }
            let prompt = ["Hello world test token"; 12][..1 + request % 12].join(" ");
            let body = json!({ "model": "m", "prompt": prompt });
            let status = served.send("/v1/completions", &headers, body).await;
            assert_eq!(status, StatusCode::OK);
            served.settled().await;
        }
        if record {
            let chained = |row: &&Value| row.get("blocks").is_some();
            let chained = served.rows().iter().filter(chained).count();
            assert_eq!(chained, if tokenize { 20 } else { 0 });
        }
        let mut sent = served.sent.lock().clone();
        sent.sort();
        placed.push(sent);
    }
    let workers: HashSet<&str> = placed[0].iter().map(|(_, path)| &path[..3]).collect();
    assert_eq!((placed[0].len(), workers.len()), (40, 6), "{:?}", placed[0]);
    assert_eq!(placed[0], placed[1]);
    assert_eq!(placed[0], placed[2]);
}

#[tokio::test]
async fn a_streamed_requests_wait_for_its_dispatch_is_recorded_with_its_ttft() {
    let metrics = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let rendered = metrics.handle();
    let _metrics = ::metrics::set_default_local_recorder(&metrics);
    // Whether the router records its decisions or not.
    let mut dispatched_ms = 0.0;
    for (pd, record) in [(false, None), (true, Some(1.0))] {
        let served = Served::new(pd, record).await;
        let streamed = json!({ "model": "m", "prompt": "hello there", "stream": true });
        let status = served.send("/v1/completions", &[], streamed).await;
        assert_eq!(status, StatusCode::OK);
        // A response that is not streamed has no time to its first output.
        assert_eq!(served.post(&[], None).await, StatusCode::OK);
        if record.is_some() {
            dispatched_ms = served.rows()[2]["t_dispatch_ms"].as_f64().unwrap();
        }
    }
    let rendered = rendered.render();
    let sample = |name: &str, backend: &str| -> f64 {
        let labels = format!(
            r#"{{router_type="http",backend_type="{backend}",model="m",endpoint="completions"}} "#
        );
        let prefix = format!("mesh_router_{name}{labels}");
        let line = rendered.lines().find(|line| line.starts_with(&prefix));
        let value = line.and_then(|line| line.strip_prefix(&prefix));
        value
            .unwrap_or_else(|| panic!("no {prefix} in {rendered}"))
            .parse()
            .unwrap()
    };
    for backend in ["regular", "pd"] {
        let counts = ["ttft_seconds_count", "dispatch_wait_seconds_count"];
        assert_eq!(counts.map(|name| sample(name, backend)), [1.0, 1.0]);
        let waited = sample("dispatch_wait_seconds_sum", backend);
        let ttft = sample("ttft_seconds_sum", backend);
        assert!(0.0 < waited && waited < ttft, "waited {waited} of {ttft}");
    }
    // The record's clock starts a layer before the metric's, at the request ID.
    let waited_ms = sample("dispatch_wait_seconds_sum", "pd") * 1e3;
    assert!(
        waited_ms <= dispatched_ms && dispatched_ms < waited_ms + 1e3,
        "{waited_ms} {dispatched_ms}"
    );
}

#[tokio::test]
async fn the_tokens_a_worker_lacks_are_counted_whether_its_requests_are_recorded_or_not() {
    let metrics = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let rendered = metrics.handle();
    let _metrics = ::metrics::set_default_local_recorder(&metrics);
    let counted = || {
        let rendered = rendered.render();
        let line = |line: &str| line.starts_with("mesh_route_miss_tokens_total{");
        let mut lines: Vec<String> = rendered
            .lines()
            .filter(|l| line(l))
            .map(str::to_string)
            .collect();
        lines.sort();
        lines
    };
    let tokens: Vec<u32> = (0..40).collect();
    // `agentic` asks the KV event index, if the router follows KV events.
    for (kv_events, record, unknown) in [(false, true, 0), (true, false, 80), (true, true, 160)] {
        let agentic = |config: &mut RouterConfig| {
            config.policy = PolicyConfig::Agentic {
                request_token_equivalent: 512,
                eviction_interval_secs: 0,
                max_tree_size: 1 << 20,
            };
            config.kv_events = kv_events;
            if !record {
                config.decision_record.dir = None;
            }
        };
        let served = Served::with(agentic).await;
        // No engine sends events here: of the first request the index knows nothing,
        // of the second only what the router predicts of the first.
        for request_id in ["first", "second"] {
            let status = served.generate(request_id, "session", &tokens).await;
            assert_eq!(status, StatusCode::OK);
        }
        let series = |reason: &str, tokens: u64| {
            format!(r#"mesh_route_miss_tokens_total{{pool="regular",reason="{reason}"}} {tokens}"#)
        };
        let expected: Vec<String> = match unknown {
            0 => vec![],
            unknown => [
                ("not_picked", 0),
                ("store", 0),
                ("uncached", 0),
                ("unknown", unknown),
            ]
            .map(|(reason, tokens)| series(reason, tokens))
            .into(),
        };
        assert_eq!(
            counted(),
            expected,
            "KV events {kv_events}, recorded {record}"
        );
    }
}

#[tokio::test]
async fn a_vllm_pd_requests_end_row_has_the_cached_tokens_of_its_prefill_engine() {
    use crate::config::{BackendType, VllmKvConnector};
    let metrics = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let rendered = metrics.handle();
    let _metrics = ::metrics::set_default_local_recorder(&metrics);
    let vllm = |config: &mut RouterConfig| {
        config.mode = prefill_decode(PolicyConfig::RoundRobin, None);
        config.backend = BackendType::Vllm;
        config.vllm_kv_connector = VllmKvConnector::MoriioRead;
    };
    let served = Served::with(vllm).await;
    // A vLLM decode engine holds the prompt's KV once its prefill's has arrived, and
    // reports nearly all of it cached, whatever the prefill engine reused.
    let reused = json!({ "model": "m", "prompt": "hello", "cached": 99, "prefill_cached": 40 });
    let unsaid = json!({ "model": "m", "prompt": "hello", "cached": 99 });
    let silent = json!({ "model": "m", "prompt": "hello", "cached": 99, "prefill_silent": true });
    for (sent, body) in [reused, unsaid, silent].into_iter().enumerate() {
        let status = served.send("/v1/completions", &[], body).await;
        assert_eq!(status, StatusCode::OK);
        served.written(3 * (sent as u64 + 1)).await;
    }
    let rows = served.rows();
    let kinds: Vec<_> = rows
        .iter()
        .map(|row| row["row"].as_str().unwrap())
        .collect();
    assert_eq!(kinds, ["decision", "decision", "end"].repeat(3));
    let reported = |row: &Value| {
        let count = |key: &str| row.get(key).and_then(Value::as_u64);
        (count("engine_prompt_tokens"), count("engine_cached_tokens"))
    };
    // The prefill engine's count, and no decode's in its place where it reported
    // none: a usage without the count is zero cached, as it is reconciled.
    assert_eq!(reported(&rows[2]), (Some(100), Some(40)));
    assert_eq!(reported(&rows[5]), (Some(100), Some(0)));
    // Nor where the prefill worker answered without a usage: the prompt tokens are
    // the response's then.
    assert_eq!(reported(&rows[8]), (Some(100), None));
    // The end row's cached tokens are the ones the router reconciles.
    let reconciled = r#"mesh_route_cache_tokens_total{pool="prefill",kind="cached"} 40"#;
    let rendered = rendered.render();
    assert!(rendered.contains(reconciled), "{rendered}");
}

// ---- The pick of a pool's shadow policy (`docs/shadow_policy.md`) ----

/// A P/D router of two prefill workers and a decode worker that captures every
/// session, with `shadow` beside its prefill policy, `dp_sticky`.
async fn shadowed(shadow: Option<PolicyConfig>) -> Served {
    let dp_sticky = |config: &mut RouterConfig| {
        config.mode = prefill_decode(PolicyConfig::dp_sticky(), None);
        config.shadow_prefill_policy = shadow;
    };
    let served = Served::with(dp_sticky).await;
    Served::register(&served.context, &served.url, &["p2"]);
    served
}

/// Three turns of one session through `served`: the `shadow` object of each prefill
/// row with the row's own `chosen`, and how many decode rows have one.
async fn shadow_objects(served: &Served) -> (Vec<(Value, Option<Value>)>, usize) {
    for turn in ["t0", "t1", "t2"] {
        let headers = [("x-request-id", turn), ("x-session-id", "session")];
        assert_eq!(served.post(&headers, None).await, StatusCode::OK);
        served.settled().await;
    }
    let rows = served.rows();
    let leg = |pool: &'static str| {
        let of_pool = move |row: &&Value| row["row"] == "decision" && row["pool"] == pool;
        rows.iter().filter(of_pool)
    };
    let picked = |row: &Value| (row["chosen"].clone(), row.get("shadow").cloned());
    let prefill: Vec<_> = leg("prefill").map(picked).collect();
    assert_eq!(prefill.len(), 3);
    // The session stays on the prefill worker its first turn was placed on.
    assert!(prefill.iter().all(|(chosen, _)| *chosen == prefill[0].0));
    let decode = leg("decode").filter(|row| row.get("shadow").is_some());
    (prefill, decode.count())
}

#[tokio::test]
async fn a_prefill_row_carries_what_its_pools_shadow_policy_would_have_selected() {
    // `round_robin` names the two workers in turn once it has seen them: of the
    // second and the third turn it agrees with one. It weighs no one, and `dp_sticky`
    // weighs the workers only where it places the session: one cost, in the first row.
    let served = shadowed(Some(PolicyConfig::RoundRobin)).await;
    let units = [format!("{}/p", served.url), format!("{}/p2", served.url)];
    let (prefill, decode) = shadow_objects(&served).await;
    assert_eq!(decode, 0);
    let pick =
        |unit: &Value| json!({ "policy": "round_robin", "chosen": unit, "branch": "round_robin" });
    let (chosen, first) = &prefill[0];
    let first = first.as_ref().unwrap();
    assert!(
        units.iter().any(|unit| first["chosen"] == **unit),
        "{first}"
    );
    let mut placed = pick(&first["chosen"]);
    placed["cost_live"] = json!(0.0);
    assert_eq!(*first, placed);
    let named: Vec<&Value> = prefill[1..]
        .iter()
        .map(|(_, shadow)| &shadow.as_ref().unwrap()["chosen"])
        .collect();
    assert!(named[0] != named[1] && named.contains(&chosen), "{named:?}");
    for (name, (_, shadow)) in named.iter().zip(&prefill[1..]) {
        assert!(units.iter().any(|unit| **name == **unit), "{name}");
        assert_eq!(*shadow.as_ref().unwrap(), pick(name));
    }

    // `agentic` weighs the workers too: both costs in the row of the turn that
    // `dp_sticky` places, its own alone in the rows of the turns that stay. Without
    // tokens it goes by its text tree, which its branch says.
    let agentic = PolicyConfig::Agentic {
        request_token_equivalent: 512,
        eviction_interval_secs: 0,
        max_tree_size: 1 << 20,
    };
    let (prefill, decode) = shadow_objects(&shadowed(Some(agentic)).await).await;
    assert_eq!(decode, 0);
    let keys = |shadow: &Option<Value>| -> Vec<String> {
        let shadow = shadow.as_ref().unwrap().as_object().unwrap();
        shadow.keys().cloned().collect()
    };
    let with_both = ["policy", "chosen", "branch", "cost_live", "cost_shadow"];
    assert_eq!(keys(&prefill[0].1), with_both);
    assert_eq!(
        keys(&prefill[1].1),
        ["policy", "chosen", "branch", "cost_shadow"]
    );
    let branches: Vec<&Value> = prefill
        .iter()
        .map(|(_, shadow)| &shadow.as_ref().unwrap()["branch"])
        .collect();
    assert_eq!(branches, ["text_miss", "text_hit", "text_hit"]);
    // The session's text is where the live policy sent it: the shadow agrees there.
    let (chosen, second) = &prefill[1];
    let second = second.as_ref().unwrap();
    assert_eq!(
        (&second["policy"], &second["chosen"]),
        (&json!("agentic"), chosen)
    );
    assert!(second["cost_shadow"].is_f64(), "{second}");

    // A shadow that selects no worker, as `prefix_hash` without tokens, names none.
    let prefix_hash = PolicyConfig::PrefixHash {
        prefix_token_count: 256,
        load_factor: 1.25,
    };
    let (prefill, decode) = shadow_objects(&shadowed(Some(prefix_hash)).await).await;
    assert_eq!(decode, 0);
    let none = json!({ "policy": "prefix_hash", "branch": "no_tokens" });
    let mut placed = none.clone();
    placed["cost_live"] = json!(0.0);
    assert_eq!(prefill[0].1.as_ref(), Some(&placed));
    assert_eq!(prefill[1].1.as_ref(), Some(&none));

    // Without a shadow policy no row has the key.
    let (prefill, decode) = shadow_objects(&shadowed(None).await).await;
    assert!(prefill.iter().all(|(_, shadow)| shadow.is_none()) && decode == 0);
}

#[tokio::test]
async fn a_cut_row_lists_the_shadow_policys_pick_as_the_live_policy_weighed_it() {
    // 64 prefill workers, of which a row lists 16, `dp_sticky` and `agentic` beside it.
    let agentic = PolicyConfig::Agentic {
        request_token_equivalent: 512,
        eviction_interval_secs: 0,
        max_tree_size: 1 << 20,
    };
    let served = shadowed(Some(agentic)).await;
    let more: Vec<String> = (3..=64).map(|at| format!("p{at}")).collect();
    let more: Vec<&str> = more.iter().map(|path| &**path).collect();
    Served::register(&served.context, &served.url, &more);
    let prefill = served.context.worker_registry.get_prefill_workers();
    assert_eq!(prefill.len(), 64);
    let busy = format!("{}/p40", served.url);
    let others = || prefill.iter().filter(|worker| worker.url() != busy);
    let send = |request_id: &'static str, session: &'static str, body: Value| {
        let headers = [("x-request-id", request_id), ("x-session-id", session)];
        let served = &served;
        async move { served.send("/v1/completions", &headers, body).await }
    };

    // A session's long prompt finds one worker in service: the session is placed
    // there, and the shadow's text tree has the prompt there.
    let long = ["Hello world test token"; 400].join(" ");
    others().for_each(|worker| worker.set_healthy(false));
    let first = json!({ "model": "m", "prompt": long });
    assert_eq!(send("first", "one", first).await, StatusCode::OK);
    served.settled().await;
    others().for_each(|worker| worker.set_healthy(true));
    // While that worker prefills the session's next turn, another session comes with
    // the same prompt.
    let held = json!({ "model": "m", "prompt": "hello there", "hold": true });
    let held = send("held", "one", held);
    let other = async {
        let arrived = || served.sent.lock().iter().any(|(id, _)| id == "held");
        while !arrived() {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        let other = json!({ "model": "m", "prompt": long });
        let status = send("other", "two", other).await;
        served.gate.add_permits(1);
        status
    };
    assert_eq!(tokio::join!(held, other), (StatusCode::OK, StatusCode::OK));
    let rows = served.rows();
    let other = |row: &&Value| row["request_id"] == "other" && row["pool"] == "prefill";
    let row = rows.iter().find(other).unwrap();

    // `dp_sticky` places the new session by the prefill load: on an idle worker. The
    // busy one is the dearest of the 64 and none of the 16 a row lists for their
    // cost. `agentic` would send the prompt there, where its text is.
    assert_ne!(row["chosen"], json!(busy));
    let shadow = &row["shadow"];
    let picked = (&shadow["policy"], &shadow["chosen"], &shadow["branch"]);
    assert_eq!(
        picked,
        (&json!("agentic"), &json!(busy), &json!("text_hit"))
    );
    assert_eq!(shadow["cost_live"], 0.0);
    // The row lists the shadow's unit all the same, as `dp_sticky` weighed it: the
    // turn it prefills, and a request's token equivalent.
    let listed = row["candidates"].as_array().unwrap();
    assert_eq!((listed.len(), &row["candidates_total"]), (16, &json!(64)));
    let dear: Vec<&Value> = listed.iter().filter(|unit| unit["cost"] != 0.0).collect();
    assert_eq!(dear.len(), 1, "{row}");
    let charged = dear[0]["inflight_prefill"].as_u64().unwrap();
    let request = crate::policies::DpStickyConfig::default().request_token_equivalent;
    let weighed = json!({ "unit": busy, "healthy": true, "active": 1,
        "inflight_prefill": charged, "cost": (charged + request) as f64 });
    assert_eq!(*dear[0], weighed);
    assert!(charged > 0, "{row}");
}
