// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! The run directory a replay leaves, and the check of it: a replay against a server in
//! this process, read back, and then broken in the ways the check is there to find.

use std::{fs, path::Path, sync::Arc, time::Duration};

use serde_json::{json, Value};

use crate::{
    replay::{Generate, Pace, Replay},
    replay_tests::{nowhere, to, Echo},
    run_dir::{check, facts, record, unix_ms, Run},
    trace::{tests::small, Trace},
};

fn run_at(name: &str, targets: Vec<(String, String)>) -> Run {
    let dir = std::env::temp_dir().join(format!("atomesh-run-{}-{name}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let given = [
        ("scene", "small"),
        ("policy", "none"),
        ("model", "m"),
        ("block_tokens", "4"),
    ];
    Run {
        dir: dir.join("run_small_none"),
        facts: facts(
            given
                .map(|(key, value)| (key.into(), value.into()))
                .to_vec(),
        )
        .unwrap(),
        about: "A test.".into(),
        command: "atomesh-mocker replay".into(),
        targets,
        scrape_every: Duration::from_millis(40),
    }
}

fn lines(path: &Path) -> Vec<Value> {
    let text = match path.extension().is_some_and(|extension| extension == "gz") {
        true => {
            let mut text = String::new();
            let file = fs::File::open(path).unwrap();
            std::io::Read::read_to_string(&mut flate2::read::MultiGzDecoder::new(file), &mut text)
                .unwrap();
            text
        }
        false => fs::read_to_string(path).unwrap(),
    };
    text.lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

/// A replay leaves the run directory its readers expect: config.md with the run block,
/// a row per request, the chains, the trace, and stamped scrapes of every target from
/// before the first request to after the last. A target that does not answer leaves
/// its stamps alone.
#[tokio::test]
async fn a_replay_leaves_a_run_directory_that_passes_its_check() {
    let echo = Echo {
        gap: Duration::from_millis(40),
        ..Default::default()
    };
    let url = echo.start().await;
    let targets = [
        ("router", format!("{url}/metrics")),
        ("regular-0", format!("{}/metrics", nowhere().await)),
    ];
    let run = run_at(
        "whole",
        targets.map(|(name, url)| (name.to_string(), url)).to_vec(),
    );
    let chained = Replay {
        block_tokens: Some(4),
        ..to(&url, Pace::Closed { lanes: 1 })
    };
    let trace = Arc::new(small());
    let summary = record(&run, Arc::clone(&trace), chained, Box::new(Generate))
        .await
        .unwrap();
    assert_eq!((summary.sent, summary.failed), (5, 0));
    // A directory that holds a run is not written into again.
    let again = to(&url, Pace::Closed { lanes: 1 });
    let again = record(&run, Arc::clone(&trace), again, Box::new(Generate)).await;
    let refused = again
        .err()
        .map(|error| error.to_string())
        .unwrap_or_default();
    assert!(refused.ends_with("holds a run already"), "{refused}");
    let checked = check(&run.dir).unwrap();
    assert_eq!(
        (
            checked.requests,
            checked.answered,
            checked.sessions,
            checked.route_lines
        ),
        (5, 5, 2, None)
    );
    // Five requests of 40 ms and more, a scrape every 40 ms, one before and one after.
    let [(dead, 0, stamps), (router, scrapes, 0)] = &checked.scrapes[..] else {
        panic!("{:?}", checked.scrapes);
    };
    assert_eq!((dead.as_str(), router.as_str()), ("regular-0", "router"));
    assert!(*scrapes >= 5 && stamps == scrapes, "{:?}", checked.scrapes);

    let config = fs::read_to_string(run.dir.join("config.md")).unwrap();
    let block = config.split("```run\n").nth(1).unwrap();
    let keys: Vec<&str> = block
        .lines()
        .filter_map(|line| Some(line.split_once(':')?.0))
        .collect();
    let expected = [
        "scene",
        "policy",
        "model",
        "block_tokens",
        "backend",
        "warmup_s",
        "chains",
        "bench_start_utc",
        "bench_end_utc",
    ];
    assert_eq!(keys, expected, "{config}");
    assert!(config.contains("\nchains: on\n"), "{config}");
    assert!(
        config.starts_with("# run_small_none\n\nA test.\n\nRequests: 5 sent, 0 failed"),
        "{config}"
    );
    assert!(
        config.contains(&format!("sha256 {}", trace.digest()))
            && config.contains("closed loop, 1 lanes")
    );

    let rows = lines(&run.dir.join("bench/requests.jsonl"));
    assert_eq!(rows.len(), 5);
    let keys: Vec<&String> = rows[2].as_object().unwrap().keys().collect();
    let expected = [
        "request_id",
        "session",
        "turn",
        "parent_session",
        "t_start_ms",
        "ttft_ms",
        "e2e_ms",
        "prompt_tokens",
        "cached_tokens",
        "output_tokens",
        "status",
    ];
    assert_eq!(keys, expected);
    assert_eq!(rows[0].get("parent_session"), None);
    let chains = lines(&run.dir.join("bench/chains.jsonl.gz"));
    assert_eq!(chains[0], json!({"hash": {"scheme": "engine", "block": 4}}));
    assert_eq!(
        (
            chains.len(),
            &chains[2]["request_id"],
            &chains[2]["blocks"]["after"]
        ),
        (6, &json!("a.1"), &json!("a.0"))
    );
    assert_eq!(
        Trace::load(&run.dir.join("bench/trace.jsonl.gz")).unwrap(),
        *trace
    );
    assert_eq!(
        fs::read_to_string(run.dir.join("bench/command.txt")).unwrap(),
        "atomesh-mocker replay\n"
    );
    // The first scrape is from before the first request, the last from after the last.
    let scrapes = fs::File::open(run.dir.join("metrics/router.prom.gz")).unwrap();
    let mut text = String::new();
    std::io::Read::read_to_string(&mut flate2::read::MultiGzDecoder::new(scrapes), &mut text)
        .unwrap();
    let first = text
        .lines()
        .find(|line| line.starts_with("mesh_requests_total"));
    let last = text
        .lines()
        .rfind(|line| line.starts_with("mesh_answered_total"));
    assert_eq!(
        (first, last),
        (Some("mesh_requests_total 0"), Some("mesh_answered_total 5"))
    );

    // Of the router's log the check counts the decisions that name their request, in the
    // colours the router writes them with.
    let span =
        "\u{1b}[1mhttp_request\u{1b}[0m{\u{1b}[3mrequest_id\u{1b}[0m\u{1b}[2m=\u{1b}[0m\"a.0\"}";
    let decisions = format!(
        "INFO {span}: mesh::route: Selected worker pool=\"regular\"\n\
         INFO mesh::route: Selected worker pool=\"regular\" request_id=\"a.1\"\n\
         WARN {span}: mesh::response: request failed with client error\n"
    );
    fs::create_dir_all(run.dir.join("router")).unwrap();
    fs::write(run.dir.join("router/route.log"), decisions).unwrap();
    assert_eq!(check(&run.dir).unwrap().route_lines, Some(1));

    // What the check refuses: each change of the directory, by what it names.
    let requests = run.dir.join("bench/requests.jsonl");
    let (whole, rows) = (config.clone(), fs::read_to_string(&requests).unwrap());
    let refused = |what: &str| {
        let wrong = check(&run.dir).unwrap_err().join("; ");
        assert!(wrong.contains(what), "{what}: {wrong}");
    };
    fs::write(
        run.dir.join("config.md"),
        whole.replace("policy: none\n", ""),
    )
    .unwrap();
    refused("config.md: the run block lacks policy");
    fs::write(
        run.dir.join("config.md"),
        whole.replace("warmup_s: 0", "warmup_s: 3600"),
    )
    .unwrap();
    refused("bench start plus warm-up is not a time before bench end");
    fs::write(run.dir.join("config.md"), &whole).unwrap();
    let first = rows.lines().next().unwrap();
    fs::write(&requests, format!("{rows}{first}\n")).unwrap();
    refused("request_id a.0 is not unique");
    fs::write(
        &requests,
        rows.replace(r#""session":"a","turn":2"#, r#""session":"a","turn":5"#),
    )
    .unwrap();
    refused("session a has turns [0, 1, 5]");
    fs::write(
        &requests,
        rows.replace(r#""status":200"#, r#""status":"ok""#),
    )
    .unwrap();
    refused("bench/requests.jsonl:1: not a row with");
    fs::write(
        &requests,
        rows.replacen(r#""t_start_ms":1"#, r#""t_start_ms":2"#, 1),
    )
    .unwrap();
    refused("bench/requests.jsonl:1: sent outside the bench");
    fs::remove_file(&requests).unwrap();
    refused("bench/requests.jsonl is missing");
    fs::write(&requests, &rows).unwrap();
    // The chains are there as the run block says: of every request, or not at all.
    let chains = run.dir.join("bench/chains.jsonl.gz");
    let kept = fs::read(&chains).unwrap();
    let packed = |text: &str| {
        let mut packed = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        std::io::Write::write_all(&mut packed, text.as_bytes()).unwrap();
        packed.finish().unwrap()
    };
    let chained: Vec<String> = (lines(&chains).iter().map(Value::to_string)).collect();
    fs::write(&chains, packed(&chained[..5].join("\n"))).unwrap();
    refused("bench/chains.jsonl.gz: 0 rows are not a request's chain, and 1 requests have none");
    fs::write(&chains, packed(&format!("{}\n{{}}\n", chained.join("\n")))).unwrap();
    refused("bench/chains.jsonl.gz: 1 rows are not a request's chain, and 0 requests have none");
    fs::write(&chains, packed(&chained[1..].join("\n"))).unwrap();
    refused("bench/chains.jsonl.gz: no first row with the block size");
    fs::remove_file(&chains).unwrap();
    refused("bench/chains.jsonl.gz: ");
    let off = whole.replace("chains: on\n", "chains: off\n");
    fs::write(run.dir.join("config.md"), &off).unwrap();
    assert!(check(&run.dir).is_ok());
    fs::write(&chains, &kept).unwrap();
    refused("bench/chains.jsonl.gz: the run block says chains: off");
    fs::write(
        run.dir.join("config.md"),
        off.replace("chains: off", "chains: some"),
    )
    .unwrap();
    refused("config.md: chains is on or off, not some");
    // A run block that does not say is of a run from before it did: nothing is asked.
    fs::write(run.dir.join("config.md"), off.replace("chains: off\n", "")).unwrap();
    fs::remove_file(&chains).unwrap();
    assert!(check(&run.dir).is_ok());
    fs::write(run.dir.join("config.md"), &whole).unwrap();
    fs::write(&chains, &kept).unwrap();
    assert!(check(&run.dir).is_ok());
    fs::write(run.dir.join("metrics/router.prom.gz"), b"").unwrap();
    refused("metrics/router.prom.gz: fewer than two scrapes");
    refused("0 files with the router's mesh_ series");
    fs::write(run.dir.join("metrics/notes.txt"), b"").unwrap();
    refused("metrics/notes.txt: not a <name>.prom.gz");
    // Scrapes whose stamps go back in time.
    let stamps: Vec<&str> = text
        .lines()
        .filter(|line| line.starts_with("# scrape_ts_ms"))
        .collect();
    let backwards = format!(
        "{}\nmesh_requests_total 5\n{}\nmesh_requests_total 0\n",
        stamps[1], stamps[0]
    );
    let mut packed = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    std::io::Write::write_all(&mut packed, backwards.as_bytes()).unwrap();
    fs::write(
        run.dir.join("metrics/router.prom.gz"),
        packed.finish().unwrap(),
    )
    .unwrap();
    refused("metrics/router.prom.gz: scrape at");
}

/// `replay` keeps the chains of a run whose block size it is told, unless it is told
/// not to: the run block says which, and the check holds the directory to it.
#[tokio::test]
async fn a_replay_keeps_the_chains_unless_it_is_told_not_to() {
    use clap::Parser;

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        replay: crate::run_dir::ReplayArgs,
    }
    let url = Echo::default().start().await;
    let dir = run_at("switch", Vec::new()).dir;
    fs::create_dir_all(&dir).unwrap();
    let trace = dir.join("trace.jsonl");
    small().save(&trace).unwrap();
    for (flags, chains) in [
        (&["--block-tokens", "4"][..], "on"),
        (&["--block-tokens", "4", "--no-chains"][..], "off"),
        (&[][..], "off"),
    ] {
        let out = dir.join(format!("run_{}", flags.len()));
        let scrape = format!("router={url}/metrics");
        let mut args = vec!["replay", "--url", &url, "--trace", trace.to_str().unwrap()];
        args.extend([
            "--out",
            out.to_str().unwrap(),
            "--lanes",
            "1",
            "--scrape",
            &scrape,
        ]);
        args.extend([
            "--set",
            "scene=small",
            "--set",
            "policy=none",
            "--set",
            "model=m",
        ]);
        args.extend(flags);
        crate::run_dir::command(Cli::parse_from(args).replay)
            .await
            .unwrap();
        let config = fs::read_to_string(out.join("config.md")).unwrap();
        assert!(
            config.contains(&format!("\nchains: {chains}\n")),
            "{flags:?} {config}"
        );
        assert_eq!(
            out.join("bench/chains.jsonl.gz").exists(),
            chains == "on",
            "{flags:?}"
        );
        let kept = "the requests' chains of blocks not kept";
        assert_eq!(config.contains(kept), chains == "off", "{config}");
        check(&out).unwrap_or_else(|wrong| panic!("{flags:?}: {}", wrong.join("; ")));
    }
}

/// The keys every run has are asked for by name.
#[test]
fn a_run_needs_its_scene_policy_and_model() {
    let given = |keys: &[&str]| {
        keys.iter()
            .map(|key| (key.to_string(), "x".to_string()))
            .collect()
    };
    let missing = facts(given(&["scene", "backend"])).unwrap_err().to_string();
    assert_eq!(missing, "the run block needs policy, model");
    let whole = facts(given(&["scene", "policy", "model"])).unwrap();
    assert_eq!(
        whole[3..],
        [
            ("backend".into(), "mocker".into()),
            ("warmup_s".into(), "0".into())
        ]
    );
}

/// A run whose lanes start within their sessions and play them again: the directory
/// passes its check, though the first sessions lack their first turns, and the time its
/// readers leave out reaches to the answers of the warm-up requests.
#[tokio::test]
async fn a_run_that_starts_within_its_sessions_counts_from_the_warm_up() {
    let echo = Echo {
        gap: Duration::from_millis(40),
        ..Default::default()
    };
    let url = echo.start().await;
    let targets = vec![("router".to_string(), format!("{url}/metrics"))];
    let run = run_at("within", targets);
    // The session of `small` has three turns: at its end the second is the warm-up
    // request and the third what the session goes on with.
    let within = Replay {
        start: Some((1.0, 1.0)),
        repeat: true,
        duration: Some(Duration::from_millis(300)),
        ..to(&url, Pace::Closed { lanes: 2 })
    };
    let summary = record(&run, Arc::new(small()), within, Box::new(Generate))
        .await
        .unwrap();
    assert_eq!(summary.failure, None);
    let checked = check(&run.dir).unwrap();
    assert!(checked.sessions >= 4 && summary.plays >= 3, "{checked:?}");

    let mut rows = lines(&run.dir.join("bench/requests.jsonl"));
    rows.sort_by_key(|row| row["t_start_ms"].as_u64());
    let id = |row: &Value| row["request_id"].as_str().unwrap().to_string();
    // Each lane's first request is its session's second turn, for one token: these
    // sessions have no first turn, and no sub-agent, which the second turn spawns.
    let mut first = [id(&rows[0]), id(&rows[1])];
    first.sort_unstable();
    assert_eq!(first, ["a.1", "a~1.1"]);
    let was_sent = |request: &str| rows.iter().any(|row| id(row) == request);
    assert!(was_sent("a.2") && !was_sent("a.0") && !was_sent("a-1.0"));
    assert!(was_sent("a-1~2.0"), "the third play has its sub-agent");
    assert_eq!(
        (&rows[0]["output_tokens"], &rows[1]["output_tokens"]),
        (&json!(1), &json!(1))
    );
    assert!(rows.iter().any(|row| id(row) == "a~2.0"), "no third play");

    let config = fs::read_to_string(run.dir.join("config.md")).unwrap();
    let fact = |key: &str| {
        let block = config.split("```run\n").nth(1).unwrap();
        let line = block.lines().find(|line| line.starts_with(key)).unwrap();
        line.split_once(": ").unwrap().1.to_string()
    };
    // The window starts when both warm-up requests are answered, 40 ms and more into
    // the bench: after them, and not after any other request.
    let warmup_ms = fact("warmup_s").parse::<f64>().unwrap() * 1000.0;
    let start = unix_ms(&fact("bench_start_utc")).unwrap() as f64;
    let sent = |row: &Value| row["t_start_ms"].as_u64().unwrap() as f64 - start;
    assert!((40.0..250.0).contains(&warmup_ms), "{warmup_ms}");
    assert!(
        sent(&rows[1]) < warmup_ms && warmup_ms <= sent(&rows[2]),
        "{warmup_ms}"
    );
    assert!(
        config.contains("the sessions played again until the duration ends")
            && config.contains("started between 1 and 1 of it (seed 0)")
            && config.contains(&format!("{} plays of a session", summary.plays)),
        "{config}"
    );
}
