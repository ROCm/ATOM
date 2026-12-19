// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! Scenario runs on the real binaries: `atomesh-mocker virtual-workers` behind `atomesh
//! launch`, each a process of its own. They need the router's binary, which a build of
//! the mocker does not make: `cargo build --bin atomesh` into the same target directory,
//! or `ATOMESH_BIN`. Run them with `cargo test --test scenario -- --ignored`.

use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
    sync::Arc,
};

use atomesh_mocker::{
    run_dir::{check, unix_ms},
    scenario::{Bins, Scenario},
    trace::{Tokens, Trace},
};
use serde_json::Value;

fn bins() -> Bins {
    let mocker = PathBuf::from(env!("CARGO_BIN_EXE_atomesh-mocker"));
    let beside = mocker.with_file_name("atomesh");
    let atomesh = std::env::var_os("ATOMESH_BIN").map_or(beside, PathBuf::from);
    assert!(
        atomesh.is_file(),
        "no router binary at {}: build it, or set ATOMESH_BIN",
        atomesh.display()
    );
    Bins { mocker, atomesh }
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("atomesh-scenario-{}-{name}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// A scenario file in `dir`: two workers of two DP ranks with the test's service times,
/// and the multi-turn preset, small and fast.
fn scenario(dir: &Path, change: impl Fn(&mut Value)) -> Scenario {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures");
    let mut scenario: Value = serde_json::from_str(
        r#"{"scene": "agentic",
            "workers": {"count": 2, "dp_size": 2, "kv_capacity_blocks": 8192},
            "router": {"args": ["--disable-retries"], "policies": [
                {"name": "agentic", "args": ["--policy", "agentic", "--kv-events"]},
                {"name": "round_robin", "args": ["--policy", "round_robin"]},
                {"name": "dp_sticky", "args": ["--policy", "dp_sticky"]}]},
            "workload": {"preset": "agentic", "set": {"seed": 3, "sessions": 24, "turns": [4, 6],
                "output_tokens": [4, 16], "think_ms": 200}},
            "driver": {"lanes": 8, "speedup": 10, "scrape_interval_ms": 250}}"#,
    )
    .unwrap();
    scenario["workers"]["service_calibration"] = fixtures
        .join("service_calibration.json")
        .to_string_lossy()
        .into();
    change(&mut scenario);
    fs::write(dir.join("scenario.json"), scenario.to_string()).unwrap();
    Scenario::load(&dir.join("scenario.json")).unwrap()
}

/// The requests of a run: its rows by request id.
fn rows(run: &Path) -> HashMap<String, Value> {
    let rows = fs::read_to_string(run.join("bench/requests.jsonl")).unwrap();
    let rows = rows
        .lines()
        .map(|row| serde_json::from_str::<Value>(row).unwrap());
    rows.map(|row| (row["request_id"].as_str().unwrap().to_string(), row))
        .collect()
}

fn total(rows: &HashMap<String, Value>, key: &str) -> u64 {
    rows.values().map(|row| row[key].as_u64().unwrap()).sum()
}

/// The tokens of every request's prompt as the trace states them, by request id, when
/// each answer has the tokens its turn asks for.
fn prompts(trace: &Trace) -> HashMap<String, u64> {
    let mut prompts = HashMap::new();
    // The length of each session's context after each of its turns.
    let mut contexts: Vec<Vec<usize>> = Vec::new();
    for session in &trace.sessions {
        let mut context = session
            .parent
            .map_or(0, |(parent, turn)| contexts[parent][turn]);
        let mut after = Vec::new();
        for (index, turn) in session.turns.iter().enumerate() {
            let kept = turn.keep.map_or(context, |keep| keep.min(context));
            let prompt = kept + turn.append.iter().map(Tokens::len).sum::<usize>();
            prompts.insert(format!("{}.{index}", session.id), prompt as u64);
            context = prompt + turn.output_tokens;
            after.push(context);
        }
        contexts.push(after);
    }
    prompts
}

/// The scrapes of one target of a run, in the order they were taken.
fn scrapes(run: &Path, target: &str) -> Vec<String> {
    let metrics = fs::File::open(run.join(format!("metrics/{target}.prom.gz"))).unwrap();
    let mut text = String::new();
    std::io::Read::read_to_string(&mut flate2::read::MultiGzDecoder::new(metrics), &mut text)
        .unwrap();
    let scrapes = text.split("# scrape_ts_ms ").skip(1);
    scrapes.map(String::from).collect()
}

/// The sum of the series of a scrape that start with `series`.
fn sum(scrape: &str, series: &str) -> u64 {
    let value = |line: &str| line.rsplit(' ').next()?.parse::<f64>().ok();
    let series = scrape.lines().filter(|line| line.starts_with(series));
    series.filter_map(value).sum::<f64>() as u64
}

/// The last value of the router's counter `series` in a run's scrapes.
fn counted(run: &Path, series: &str) -> u64 {
    sum(scrapes(run, "router").last().unwrap(), series)
}

/// What `dp_sticky` did with the sessions of `trace`, by the router's count of each
/// `branch`: a session is placed once, as new or, a sub-agent whose parent's unit has
/// room, on that unit, and every later turn goes where the session is.
fn placed_by_session(trace: &Trace, branch: impl Fn(&str) -> usize) {
    let (roots, sessions) = (trace.roots().len(), trace.sessions.len());
    let (new, inherited, hit) = (branch("new"), branch("inherit"), branch("hit"));
    assert_eq!((new + inherited, hit), (sessions, trace.turns() - sessions));
    assert!(
        (1..=sessions - roots).contains(&inherited),
        "{inherited} of {sessions}"
    );
}

/// One trace, three policies. Every run answers every request, with the prompts the
/// trace states, and leaves a run directory that passes its check, with a routing
/// decision logged for every request. `agentic`, which follows the units' KV events,
/// sends a session's turns back to the unit that holds its context; `dp_sticky` keeps a
/// session on one unit by its `x-session-id` and puts a sub-agent on its parent's;
/// `round_robin` deals the requests out over the four units. So the workers report far
/// more reused prompt tokens under the first two, on the same prompts.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs the atomesh binary: cargo build --bin atomesh, or ATOMESH_BIN"]
async fn policies_on_one_trace_differ_as_they_should() {
    let dir = scratch("ab");
    let scenario = scenario(&dir, |_| ());
    let trace = Arc::new(scenario.trace().unwrap());
    let expected = prompts(&trace);
    let mut runs = Vec::new();
    for policy in &scenario.router.policies {
        let summary = scenario
            .run(policy, Arc::clone(&trace), &dir, &bins())
            .await
            .unwrap();
        assert_eq!(
            (summary.sent, summary.failed, summary.unsent),
            (trace.turns(), 0, 0)
        );
        let run = dir.join(format!("run_agentic_{}", policy.name));
        // The check holds the run to what its block says: the chain of every request.
        let checked = check(&run).unwrap_or_else(|wrong| panic!("{}", wrong.join("\n")));
        let block = fs::read_to_string(run.join("config.md")).unwrap();
        assert!(block.contains("\nchains: on\n"), "{block}");
        assert_eq!(
            (checked.requests, checked.answered),
            (trace.turns(), trace.turns())
        );
        assert_eq!(checked.sessions, trace.sessions.len());
        // The router and the two workers, scraped from before the bench to after it.
        let scraped: Vec<&str> = checked
            .scrapes
            .iter()
            .map(|(name, ..)| name.as_str())
            .collect();
        assert_eq!(scraped, ["regular-0", "regular-1", "router"]);
        let whole = |(_, scrapes, empty): &(String, usize, usize)| *scrapes >= 3 && *empty == 0;
        assert!(checked.scrapes.iter().all(whole), "{:?}", checked.scrapes);
        assert_eq!(checked.route_lines, Some(trace.turns()));
        let config = fs::read_to_string(run.join("config.md")).unwrap();
        assert!(
            config.contains(&format!("\npolicy: {}\n", policy.name))
                && config.contains("\nbackend: mocker\n")
        );
        assert!(
            config.contains("@0 http://127.0.0.1:")
                && config.contains("\nkv_capacity_blocks: 8192\n"),
            "{config}"
        );
        // The workers were sent the prompts the trace states, answers included.
        let rows = rows(&run);
        let sent = |(request, row): (&String, &Value)| {
            (request.clone(), row["prompt_tokens"].as_u64().unwrap())
        };
        assert_eq!(rows.iter().map(sent).collect::<HashMap<_, _>>(), expected);
        // The router's own count of what the workers reused is the client's.
        let reused = r#"mesh_route_cache_tokens_total{pool="regular",kind="cached"}"#;
        assert_eq!(counted(&run, reused), total(&rows, "cached_tokens"));
        assert_eq!(summary.cached_tokens, total(&rows, "cached_tokens"));
        // The workers' own counts, under an engine's names. Before the bench each of the
        // four units was sent a block of 16 tokens where the router follows their events;
        // over the bench they count the client's requests, its prompt tokens and those
        // reused, and a queue time for each request.
        let primed = if policy.name == "agentic" { 4 } else { 0 };
        let workers = ["regular-0", "regular-1"].map(|worker| scrapes(&run, worker));
        let first = |series: &str| {
            workers
                .iter()
                .map(|scrapes| sum(&scrapes[0], series))
                .sum::<u64>()
        };
        let last = |series: &str| {
            let last = |scrapes: &Vec<String>| sum(scrapes.last().unwrap(), series);
            workers.iter().map(last).sum::<u64>()
        };
        let turns = trace.turns() as u64;
        assert_eq!(first("atom:prefix_cache_requests_total "), primed);
        assert_eq!(last("atom:prefix_cache_requests_total "), primed + turns);
        let prompt = total(&rows, "prompt_tokens");
        assert_eq!(
            last("atom:prefix_cache_full_tokens_total "),
            prompt + 16 * primed
        );
        let cached = last("atom:prefix_cache_cached_tokens_total ");
        assert_eq!(cached, total(&rows, "cached_tokens"));
        let queued = "atom:request_queue_time_seconds_count{";
        assert_eq!(last(queued) - first(queued), turns);
        let prefilled = "atom:prefill_request_gpu_forward_seconds_count{";
        assert_eq!(last(prefilled) - first(prefilled), turns);
        assert_eq!(last("atom:scheduler_requests{"), 0);
        runs.push((run, rows));
    }
    let [(_, agentic), (_, round_robin), (sticky_run, dp_sticky)] = &runs[..] else {
        panic!("three runs");
    };
    // Over three runs each: agentic 0.80 to 0.81, dp_sticky 0.83, round_robin 0.57 to 0.59.
    let prompt = expected.values().sum::<u64>() as f64;
    let share = |rows: &HashMap<String, Value>| total(rows, "cached_tokens") as f64 / prompt;
    let (followed, kept, dealt) = (share(agentic), share(dp_sticky), share(round_robin));
    assert!(
        followed > 0.74 && kept > 0.74 && dealt < 0.66,
        "agentic {followed}, dp_sticky {kept}, round_robin {dealt}"
    );
    // The router read the session of every request and the parent of a sub-agent.
    let branch = |branch: &str| {
        let series = format!(
            r#"mesh_route_branch_total{{pool="regular",policy="dp_sticky",branch="{branch}"}}"#
        );
        counted(sticky_run, &series) as usize
    };
    placed_by_session(&trace, branch);
    let _ = fs::remove_dir_all(dir);
}

/// The trace sent as chats, which the router renders and tokenizes itself: to regular
/// workers, and to P/D pairs of the vLLM kind, four prefill servers and two decode
/// servers. Every turn is answered. A unit reuses the prompt of the turn before, so
/// the policies that keep a session where its context is, by the units' KV events or by
/// the session, reuse more than `round_robin` does; of a pair the client is told the
/// decode server's reuse, all but one token, and the prefill servers' own is in their
/// metrics.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs the atomesh binary: cargo build --bin atomesh, or ATOMESH_BIN"]
async fn chats_and_pd_pairs_run_as_scenarios() {
    let dir = scratch("chat");
    let chats = scenario(&dir, |scenario| scenario["driver"]["chat"] = true.into());
    let trace = Arc::new(chats.trace().unwrap());
    let turns = trace.turns() as u64;
    let mut shares = Vec::new();
    for policy in &chats.router.policies[..2] {
        let summary = chats.run(policy, Arc::clone(&trace), &dir, &bins()).await;
        let summary = summary.unwrap();
        assert_eq!((summary.sent as u64, summary.failed), (turns, 0));
        let run = dir.join(format!("run_agentic_{}", policy.name));
        // A chat's blocks are of the tokens the router renders: the run has no chains.
        assert!(!run.join("bench/chains.jsonl.gz").exists());
        assert!(run.join("logs/tokenizer/tokenizer.json").exists());
        let rows = rows(&run);
        // The words of the trace and, for each message, its role; `<s>` and `assistant`.
        let words = prompts(&trace);
        let rendered = |(request, row): (&String, &Value)| {
            row["prompt_tokens"].as_u64().unwrap() > words[request] + 2
        };
        assert!(rows.iter().all(rendered));
        shares.push(total(&rows, "cached_tokens") as f64 / total(&rows, "prompt_tokens") as f64);
    }
    // Over three runs each: agentic 0.79 to 0.80, round_robin 0.57 to 0.59.
    assert!(shares[0] > 0.72 && shares[1] < 0.66, "{shares:?}");

    let pairs = scenario(&dir, |scenario| {
        scenario["scene"] = "pd".into();
        scenario["workers"] = serde_json::json!({"count": 4, "decode": 2, "backend": "vllm",
            "kv_capacity_blocks": 8192,
            "service_calibration": scenario["workers"]["service_calibration"]});
        scenario["router"]["policies"] = serde_json::json!([
            {"name": "agentic", "args": ["--prefill-policy", "agentic", "--decode-policy", "dp_sticky", "--kv-events"]},
            {"name": "dp_sticky", "args": ["--prefill-policy", "dp_sticky", "--decode-policy", "dp_sticky"]},
            {"name": "round_robin", "args": ["--prefill-policy", "round_robin", "--decode-policy", "round_robin"]}]);
    });
    assert!(pairs.driver.chat);
    let mut reused = Vec::new();
    for policy in &pairs.router.policies {
        let summary = pairs.run(policy, Arc::clone(&trace), &dir, &bins()).await;
        let summary = summary.unwrap();
        assert_eq!((summary.sent as u64, summary.failed), (turns, 0));
        let run = dir.join(format!("run_pd_{}", policy.name));
        let checked = check(&run).unwrap_or_else(|wrong| panic!("{}", wrong.join("\n")));
        let scraped: Vec<&str> = checked
            .scrapes
            .iter()
            .map(|(name, ..)| name.as_str())
            .collect();
        let targets = [
            "decode-0",
            "decode-1",
            "prefill-0",
            "prefill-1",
            "prefill-2",
            "prefill-3",
            "router",
        ];
        assert_eq!(scraped, targets);
        assert_eq!(
            checked.route_lines,
            Some(2 * trace.turns()),
            "a decision for each leg"
        );
        // The client is told what the decode server holds once it has the prompt.
        let rows = rows(&run);
        let handed = |row: &Value| {
            row["cached_tokens"].as_u64() == row["prompt_tokens"].as_u64().map(|prompt| prompt - 1)
        };
        assert!(rows.values().all(handed));
        // The prefill servers count the prompts they were sent, and what they held of them.
        let prefill =
            ["prefill-0", "prefill-1", "prefill-2", "prefill-3"].map(|unit| scrapes(&run, unit));
        let over = |series: &str| {
            let over = |scrapes: &Vec<String>| {
                sum(scrapes.last().unwrap(), series) - sum(&scrapes[0], series)
            };
            prefill.iter().map(over).sum::<u64>()
        };
        assert_eq!(over("atom:prefix_cache_requests_total "), turns);
        assert_eq!(
            over("atom:prefix_cache_full_tokens_total "),
            total(&rows, "prompt_tokens")
        );
        let held = over("atom:prefix_cache_cached_tokens_total ") as f64;
        // The decode servers count the same requests and a wait for each, and prefill
        // nothing: what a request misses is handed to them.
        let decode = ["decode-0", "decode-1"].map(|unit| scrapes(&run, unit));
        let decoded = |series: &str| {
            let over = |scrapes: &Vec<String>| {
                sum(scrapes.last().unwrap(), series) - sum(&scrapes[0], series)
            };
            decode.iter().map(over).sum::<u64>()
        };
        assert_eq!(decoded("atom:prefix_cache_requests_total "), turns);
        assert_eq!(decoded("atom:request_queue_time_seconds_count{"), turns);
        assert_eq!(
            decoded("atom:prefill_request_gpu_forward_seconds_count{"),
            0
        );
        let debt = |scrape: &String| sum(scrape, "atom:dp_queued_prefill_tokens{");
        assert!(decode.iter().flatten().all(|scrape| debt(scrape) == 0));
        reused.push((run, held / total(&rows, "prompt_tokens") as f64));
    }
    // Over three runs each: agentic 0.80 to 0.81, dp_sticky 0.83, round_robin 0.59 to 0.63.
    let [(_, followed), (sticky_run, kept), (_, dealt)] = &reused[..] else {
        panic!("three runs");
    };
    assert!(
        *followed > 0.72 && *kept > 0.72 && *dealt < 0.68,
        "{reused:?}"
    );
    let branch = |branch: &str| {
        let series = format!(
            r#"mesh_route_branch_total{{pool="prefill",policy="dp_sticky",branch="{branch}"}}"#
        );
        counted(sticky_run, &series) as usize
    };
    placed_by_session(&trace, branch);
    let _ = fs::remove_dir_all(dir);
}

/// A run fails, and says why, when a process ends before the run does, when a request
/// is not answered, and when its directory is there already.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs the atomesh binary: cargo build --bin atomesh, or ATOMESH_BIN"]
async fn a_run_that_loses_a_process_or_a_request_fails() {
    let dir = scratch("fail");
    let run = |scenario: Scenario, policy: usize| {
        let (bins, dir) = (bins(), dir.clone());
        async move {
            let trace = Arc::new(scenario.trace().unwrap());
            let run = scenario
                .run(&scenario.router.policies[policy], trace, &dir, &bins)
                .await;
            run.unwrap_err().to_string()
        }
    };
    // The workers refuse a table measured on another serving configuration.
    let other = scenario(&dir, |scenario| {
        scenario["workers"]["max_num_seqs"] = 3.into()
    });
    let failed = run(other, 0).await;
    assert!(
        failed.contains("the virtual workers ended before the run did")
            && failed.contains("max_num_seqs: 3"),
        "{failed}"
    );
    assert!(!dir.join("run_agentic_agentic/config.md").exists());
    // The router refuses a flag it does not have.
    fs::remove_dir_all(dir.join("run_agentic_agentic")).unwrap();
    let flagged = scenario(&dir, |scenario| {
        scenario["router"]["args"] = vec!["--no-such-flag"].into()
    });
    let failed = run(flagged, 0).await;
    assert!(
        failed.contains("the router ended before the run did") && failed.contains("--no-such-flag"),
        "{failed}"
    );
    // Workers that have no fixture for /generate answer 404 to every request.
    let chat = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/http_regular_chat.json");
    let unserved = scenario(&dir, |scenario| {
        scenario["workers"]["fixture"] = chat.to_string_lossy().into();
        scenario["workers"]["service_calibration"] = Value::Null;
    });
    let failed = run(unserved.clone(), 1).await;
    assert!(
        failed.contains("requests failed, the first s00000.0: status 404"),
        "{failed}"
    );
    // Each of the 24 sessions ends with its first turn, and none spawns a sub-agent.
    let rows = rows(&dir.join("run_agentic_round_robin"));
    assert_eq!(rows.len(), 24);
    let refused = |row: &Value| row["status"] == 404 && row.get("e2e_ms").is_none();
    assert!(rows.values().all(refused));
    // The run directory of the failed run is left as it is, and is not run over.
    let failed = run(unserved, 1).await;
    assert!(
        failed.ends_with("run_agentic_round_robin is there already"),
        "{failed}"
    );
    let _ = fs::remove_dir_all(dir);
}

/// A run as a benchmark of a deployment does it: more lanes than sessions, each starting
/// within its first session after a warm-up request and taking the next session when
/// one ends, for a duration. Every request is answered and the directory passes its
/// check; the warm-up requests lie before the window its readers count; and a session
/// that is played again finds in a unit's cache the prefix every play shares, the
/// system's and its tenant's, and nothing of its earlier plays.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs the atomesh binary: cargo build --bin atomesh, or ATOMESH_BIN"]
async fn lanes_repeat_the_trace_and_start_within_its_sessions() {
    let dir = scratch("shaped");
    let scenario = scenario(&dir, |scenario| {
        let set = &mut scenario["workload"]["set"];
        set["sessions"] = 6.into();
        set["session_rate"] = 0.into();
        let driver = &mut scenario["driver"];
        driver["lanes"] = 9.into();
        driver["duration_s"] = 6.into();
        driver["repeat"] = true.into();
        driver["start"] = serde_json::json!([0.25, 0.75]);
        driver["seed"] = 1.into();
        driver["chains"] = false.into();
    });
    let trace = Arc::new(scenario.trace().unwrap());
    let policy = &scenario.router.policies[0];
    let summary = (scenario
        .run(policy, Arc::clone(&trace), &dir, &bins())
        .await)
        .unwrap();
    let run = dir.join("run_agentic_agentic");
    assert_eq!((summary.failed, &summary.failure), (0, &None));
    let rows = rows(&run);
    assert_eq!(rows.len(), summary.sent);
    assert!(rows.values().all(|row| row["status"] == 200));
    // The run was told to keep no chains: its block says so, and its check takes it so.
    assert!(!run.join("bench/chains.jsonl.gz").exists());
    let block = fs::read_to_string(run.join("config.md")).unwrap();
    assert!(block.contains("\nchains: off\n"), "{block}");
    check(&run).unwrap_or_else(|wrong| panic!("{}", wrong.join("\n")));
    // The sessions were played again and again: each lane's first, then more.
    let played = |play: &str| rows.keys().any(|id| id.contains(play));
    assert!(
        summary.plays > 9 && played("~1.") && played("~2."),
        "{summary:?}"
    );

    // Nine lanes start with a warm-up request: a turn that is not a session's first,
    // for one token, where the trace asks for four at least.
    let warm: Vec<&Value> = (rows.values())
        .filter(|row| row["output_tokens"] == 1)
        .collect();
    assert_eq!(warm.len(), 9);
    assert!(warm.iter().any(|row| row["turn"].as_u64() > Some(0)));
    let config = fs::read_to_string(run.join("config.md")).unwrap();
    let fact = |key: &str| {
        let line = config.lines().find(|line| line.starts_with(key));
        line.unwrap().split_once(": ").unwrap().1.to_string()
    };
    // The window its readers count starts with the answer to the last warm-up request:
    // after every warm-up request, and before every other request.
    let warmup_s = fact("warmup_s").parse::<f64>().unwrap();
    let bench = unix_ms(&fact("bench_start_utc")).unwrap() as f64;
    let after = |row: &Value| (row["t_start_ms"].as_u64().unwrap() as f64 - bench) / 1000.0;
    assert!(warm.iter().all(|row| after(row) < warmup_s), "{warmup_s}");
    let others = rows.values().filter(|row| row["output_tokens"] != 1);
    let early = others.filter(|row| after(row) < warmup_s - 0.001).count();
    assert_eq!(
        early, 0,
        "requests before the answers to the warm-up requests"
    );

    // The first prompt of a session that is played again: the 2048 tokens of the system
    // prefix and the 512 of a tenant are what a unit can hold of it.
    let again = |(id, _): &(&String, &Value)| id.contains('~') && id.ends_with(".0");
    let again: Vec<u64> = (rows.iter().filter(again))
        .filter(|(_, row)| row["output_tokens"] != 1 && row.get("parent_session").is_none())
        .map(|(_, row)| row["cached_tokens"].as_u64().unwrap())
        .collect();
    assert!(again.len() >= 6, "{again:?}");
    assert!(again.iter().all(|cached| *cached <= 2560), "{again:?}");
    let shared = again.iter().filter(|cached| **cached >= 2048).count();
    assert!(2 * shared >= again.len(), "{again:?}");
    // A session that started with its first turn has, in any play, the prompts the
    // trace states.
    let stated = prompts(&trace);
    let third = rows.iter().filter(|(id, _)| id.contains("~2."));
    for (id, row) in third {
        let (session, turn) = id.rsplit_once('.').unwrap();
        let written = format!("{}.{turn}", session.replace("~2", ""));
        assert_eq!(
            row["prompt_tokens"].as_u64(),
            stated.get(&written).copied(),
            "{id}"
        );
    }
}

/// A speed-up that divides the workers' times as well: the workers are started with the
/// table of the scenario divided by it, and one session after the other takes a quarter
/// of the time it takes at the trace's own speed.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs the atomesh binary: cargo build --bin atomesh, or ATOMESH_BIN"]
async fn a_speed_up_can_divide_the_workers_times() {
    let dir = scratch("scaled");
    let mut took = Vec::new();
    for (scene, speedup) in [("whole", 1), ("quarter", 4)] {
        let scenario = scenario(&dir, |scenario| {
            scenario["scene"] = scene.into();
            scenario["workers"]["count"] = 1.into();
            scenario["workers"]["dp_size"] = 1.into();
            let set = &mut scenario["workload"]["set"];
            set["sessions"] = 4.into();
            set["subagent_share"] = 0.into();
            set["think_ms"] = 0.into();
            set["output_tokens"] = serde_json::json!([32, 64]);
            scenario["driver"] = serde_json::json!({"lanes": 1, "speedup": speedup,
                "scale_service": speedup > 1, "scrape_interval_ms": 250});
        });
        let trace = Arc::new(scenario.trace().unwrap());
        let policy = &scenario.router.policies[1];
        let summary = scenario
            .run(policy, Arc::clone(&trace), &dir, &bins())
            .await;
        assert_eq!(summary.unwrap().failed, 0);
        let run = dir.join(format!("run_{scene}_{}", policy.name));
        let rows = rows(&run);
        let mut times: Vec<f64> = (rows.values())
            .map(|row| row["e2e_ms"].as_f64().unwrap())
            .collect();
        times.sort_by(f64::total_cmp);
        took.push(times[times.len() / 2]);
        let table = run.join("logs/service_calibration.json");
        let config = fs::read_to_string(run.join("config.md")).unwrap();
        let command = fs::read_to_string(run.join("bench/command.txt")).unwrap();
        let scaled = speedup > 1;
        assert_eq!(table.exists(), scaled);
        assert_eq!(config.contains("scale_service: true"), scaled);
        assert_eq!(
            command.contains(&format!("--service-calibration {}", table.display())),
            scaled
        );
        if scaled {
            let table: Value = serde_json::from_str(&fs::read_to_string(table).unwrap()).unwrap();
            // The fixture's table: a decode step of 4 ms, a step of 2048 tokens in 20 ms.
            assert_eq!(table["decode_step_ms"], 1.0);
            assert_eq!(table["prefill_step_ms"][2], serde_json::json!([2048, 5.0]));
        }
    }
    // One lane and one unit: nothing waits, and a request takes what the table says.
    let ratio = took[0] / took[1];
    assert!((2.5..6.0).contains(&ratio), "{took:?}");
    let _ = fs::remove_dir_all(dir);
}

/// The increase of the series that start with `series` over a run, in the scrapes of
/// `target`.
fn over(run: &Path, target: &str, series: &str) -> u64 {
    let scrapes = scrapes(run, target);
    sum(scrapes.last().unwrap(), series) - sum(&scrapes[0], series)
}

/// P/D pairs of the ATOM kind whose workers have two DP ranks each: four prefill units
/// on two workers, two decode units on one. Every request is answered and every unit
/// serves some; an ATOM decode engine tells the client what the prefill engine reused,
/// so the client's rows add up to what the prefill units counted; and the policies
/// differ as they do on workers of one rank.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs the atomesh binary: cargo build --bin atomesh, or ATOMESH_BIN"]
async fn atom_pd_pairs_of_dp_ranks_run_as_scenarios() {
    let dir = scratch("atom");
    let pairs = scenario(&dir, |scenario| {
        scenario["scene"] = "atom".into();
        scenario["workers"] = serde_json::json!({"count": 2, "decode": 1, "dp_size": 2,
            "backend": "atom", "kv_capacity_blocks": 8192,
            "service_calibration": scenario["workers"]["service_calibration"]});
        scenario["router"]["policies"] = serde_json::json!([
            {"name": "agentic", "args": ["--prefill-policy", "agentic", "--decode-policy", "dp_sticky", "--kv-events"]},
            {"name": "dp_sticky", "args": ["--prefill-policy", "dp_sticky", "--decode-policy", "dp_sticky"]},
            {"name": "round_robin", "args": ["--prefill-policy", "round_robin", "--decode-policy", "round_robin"]}]);
    });
    assert!(pairs.driver.chat);
    let trace = Arc::new(pairs.trace().unwrap());
    let turns = trace.turns() as u64;
    let mut reused = Vec::new();
    for policy in &pairs.router.policies {
        let summary = pairs.run(policy, Arc::clone(&trace), &dir, &bins()).await;
        let summary = summary.unwrap();
        assert_eq!((summary.sent as u64, summary.failed), (turns, 0));
        let run = dir.join(format!("run_atom_{}", policy.name));
        let checked = check(&run).unwrap_or_else(|wrong| panic!("{}", wrong.join("\n")));
        assert_eq!(
            checked.route_lines,
            Some(2 * trace.turns()),
            "a decision for each leg"
        );
        // The run block names the units that compute the prompts: two ranks of each
        // prefill worker.
        let config = fs::read_to_string(run.join("config.md")).unwrap();
        let units = config
            .lines()
            .find(|line| line.starts_with("units: "))
            .unwrap();
        let ranks: Vec<&str> = units
            .split(' ')
            .skip(1)
            .map(|unit| &unit[unit.len() - 2..])
            .collect();
        assert_eq!(ranks, ["@0", "@1", "@0", "@1"], "{units}");
        // Each rank of each worker served requests, as a prefill unit or a decode unit.
        for target in ["prefill-0", "prefill-1", "decode-0"] {
            for rank in 0..2 {
                let series = format!("atom:request_queue_time_seconds_count{{dp_rank=\"{rank}\"");
                assert!(over(&run, target, &series) > 0, "{target} rank {rank}");
            }
        }
        let prefills =
            |series: &str| over(&run, "prefill-0", series) + over(&run, "prefill-1", series);
        assert_eq!(prefills("atom:prefix_cache_requests_total "), turns);
        assert_eq!(
            over(&run, "decode-0", "atom:prefix_cache_requests_total "),
            turns
        );
        // The client is told the prefill engine's reuse, by the decode engine.
        let rows = rows(&run);
        let held = prefills("atom:prefix_cache_cached_tokens_total ");
        assert_eq!(total(&rows, "cached_tokens"), held);
        assert_eq!(
            total(&rows, "prompt_tokens"),
            prefills("atom:prefix_cache_full_tokens_total ")
        );
        reused.push(held as f64 / total(&rows, "prompt_tokens") as f64);
    }
    // One run each: agentic 0.80, dp_sticky 0.83, round_robin 0.54 over four units.
    assert!(
        reused[0] > 0.72 && reused[1] > 0.72 && reused[2] < 0.66,
        "{reused:?}"
    );
    let _ = fs::remove_dir_all(dir);
}

/// Units that lose three in ten of their KV event batches. The router notices: it cannot
/// get the lost batches again, starts its view of a unit anew and no longer takes it for
/// exact, where without loss its view of every unit stays exact. In this scene that
/// costs next to nothing: the router's estimate of what a request reuses stays close to
/// what the workers reused, and the workers reuse about as much as without loss, far
/// more than under a policy that does not look.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs the atomesh binary: cargo build --bin atomesh, or ATOMESH_BIN"]
async fn lost_kv_events_leave_the_router_a_partial_view_and_most_of_the_reuse() {
    let dir = scratch("lossy");
    let mut runs = Vec::new();
    for (scene, rate) in [("exact", 0.0), ("lossy", 0.3)] {
        let scenario = scenario(&dir, |scenario| {
            scenario["scene"] = scene.into();
            scenario["workers"]["kv_event_drop_rate"] = rate.into();
            scenario["workers"]["kv_event_seed"] = 1.into();
        });
        let trace = Arc::new(scenario.trace().unwrap());
        // `agentic`, and with events that arrive, `round_robin` as what not looking costs.
        let policies = if rate == 0.0 { 2 } else { 1 };
        for policy in &scenario.router.policies[..policies] {
            let summary = scenario
                .run(policy, Arc::clone(&trace), &dir, &bins())
                .await;
            assert_eq!(summary.unwrap().failed, 0);
            runs.push(dir.join(format!("run_{scene}_{}", policy.name)));
        }
    }
    let [exact, dealt, lossy] = &runs[..] else {
        panic!("three runs");
    };
    // How the router followed each of the four units, at the end of the run.
    let sources = |run: &Path| -> Vec<Value> {
        let sources = fs::read_to_string(run.join("router/kv_event_sources.json")).unwrap();
        serde_json::from_str(&sources).unwrap()
    };
    let count = |source: &Value, key: &str| source[key].as_u64().unwrap();
    let followed = sources(exact);
    assert_eq!(followed.len(), 4);
    for source in &followed {
        let lost = (count(source, "resets"), count(source, "failed_replays"));
        assert_eq!(
            (source["trust"].as_str(), lost),
            (Some("exact"), (0, 0)),
            "{source}"
        );
    }
    let partly = sources(lossy);
    let failed: u64 = partly
        .iter()
        .map(|source| count(source, "failed_replays"))
        .sum();
    let resets: u64 = partly.iter().map(|source| count(source, "resets")).sum();
    assert!(failed >= 4 && resets >= 4, "{partly:?}");
    assert!(
        partly.iter().all(|source| source["trust"] == "partial"),
        "{partly:?}"
    );
    // A run without events to follow keeps no such file.
    assert!(!dealt.join("router/kv_event_sources.json").exists());

    // The router's estimate against what the workers reused, over the run.
    let estimate = |run: &Path, kind: &str| {
        let series =
            format!(r#"mesh_route_cache_estimate_tokens_total{{pool="regular",kind="{kind}"}}"#);
        counted(run, &series) as f64
    };
    // The bounds are from six runs of this test, and the counters of a run do not depend
    // on a clock: without loss the estimate was 512 tokens below the workers' count each
    // time (0.06%); with loss it was 0.27% to 0.91% below.
    for (run, within) in [(exact, 0.01), (lossy, 0.05)] {
        let (estimated, actual) = (estimate(run, "estimated"), estimate(run, "actual"));
        let off = (estimated - actual).abs() / actual;
        assert!(off <= within, "{} {estimated} {actual}", run.display());
    }
    let share = |run: &Path| {
        let rows = rows(run);
        total(&rows, "cached_tokens") as f64 / total(&rows, "prompt_tokens") as f64
    };
    // Six runs: 0.79 to 0.82 without loss, 0.78 to 0.82 with (0.03 below to 0.01 above
    // the run without), 0.58 to 0.60 dealt out (0.20 to 0.24 below the run with loss).
    let (kept, lost, not_looking) = (share(exact), share(lossy), share(dealt));
    assert!(
        lost > kept - 0.08 && lost > not_looking + 0.12,
        "{kept} {lost} {not_looking}"
    );
    let _ = fs::remove_dir_all(dir);
}
