// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! The `/metrics` of a virtual worker in cache mode: what its units did, under the names
//! and labels an ATOM engine exports (`docs/metrics_guide.md`), so that the tools that
//! read a run on engines read a run on virtual workers.
//!
//! | Series | What it is here |
//! |--------|-----------------|
//! | `atom:prefix_cache_requests_total` | Requests the worker's units started to serve |
//! | `atom:prefix_cache_full_tokens_total` | Their prompt tokens |
//! | `atom:prefix_cache_cached_tokens_total` | Of those, the tokens a unit held in its own device tier |
//! | `atom:prefix_cache_offload_tokens_total` | Of those, the tokens a unit loaded: from its group or the lower tier |
//! | `atom:request_queue_time_seconds` | From the engine's sight of a request's prompt to the first step scheduled for it, as the engine measures it (`Served::queued`) |
//! | `atom:prefill_request_gpu_forward_seconds` | From then to the end of the request's prefill (`Served::prefilled`), of a request a step prefilled |
//! | `atom:scheduler_requests` | Requests of a unit by `state`: `waiting` for a slot, `running` |
//! | `atom:dp_queued_prefill_tokens` | Prompt tokens the running requests of a unit have yet to prefill |
//!
//! A decode unit of a P/D pair prefills nothing: its queue time is the wait for the
//! prefill unit, the hand-off and a slot, and it has no prefill time.
//!
//! The first four are the worker's, without labels, as an engine's are. The histograms
//! and the requests are per unit, by `dp_rank`; the queued tokens by `rank`.

use std::{
    fmt::Write,
    sync::{Arc, Mutex},
    time::Duration,
};

use crate::cache_model::Hit;

/// The bounds of ATOM's latency histograms, in seconds (`atom/metrics/histogram.py`).
const LATENCY_BUCKETS: [f64; 19] = [
    0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 60.0,
    120.0, 300.0, 600.0,
];

#[derive(Debug, Clone, Default, PartialEq)]
struct Histogram {
    /// Samples by the first bound they do not exceed; those above every bound are in
    /// `count` alone.
    buckets: [u64; LATENCY_BUCKETS.len()],
    count: u64,
    sum: f64,
}

impl Histogram {
    fn observe(&mut self, took: Duration) {
        let seconds = took.as_secs_f64();
        if let Some(bucket) = LATENCY_BUCKETS.iter().position(|bound| seconds <= *bound) {
            self.buckets[bucket] += 1;
        }
        self.count += 1;
        self.sum += seconds;
    }

    /// The histogram's series as ATOM's exposition has them: the sum, the cumulative
    /// buckets, the count.
    fn render(&self, out: &mut String, name: &str, labels: &str) {
        let _ = writeln!(out, "{name}_sum{{{labels}}} {:?}", self.sum);
        let mut within = 0;
        for (bound, bucket) in LATENCY_BUCKETS.iter().zip(self.buckets) {
            within += bucket;
            let _ = writeln!(out, "{name}_bucket{{{labels},le=\"{bound:?}\"}} {within}");
        }
        let _ = writeln!(out, "{name}_bucket{{{labels},le=\"+Inf\"}} {}", self.count);
        let _ = writeln!(out, "{name}_count{{{labels}}} {}", self.count);
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
struct Unit {
    waiting: u64,
    running: u64,
    queued_prefill_tokens: u64,
    queue: Histogram,
    prefill: Histogram,
}

#[derive(Debug, Default)]
struct Counts {
    requests: u64,
    full_tokens: u64,
    cached_tokens: u64,
    offload_tokens: u64,
    units: Vec<Unit>,
}

/// The counts of an engine's units.
#[derive(Debug)]
pub struct EngineMetrics(Mutex<Counts>);

impl EngineMetrics {
    pub fn new(units: usize) -> Arc<Self> {
        let counts = Counts {
            units: vec![Unit::default(); units],
            ..Default::default()
        };
        Arc::new(Self(Mutex::new(counts)))
    }

    /// A request has arrived at the unit of `rank`, and waits for it.
    pub fn arrive(self: &Arc<Self>, rank: usize) -> Serving {
        self.0.lock().unwrap().units[rank].waiting += 1;
        Serving {
            metrics: Arc::clone(self),
            rank,
            running: false,
            stepped: false,
            missed: 0,
            queued: 0,
        }
    }

    /// The text of `/metrics`.
    pub fn render(&self) -> String {
        let counts = self.0.lock().unwrap();
        let mut out = String::new();
        let family = |out: &mut String, name: &str, kind: &str, help: &str| {
            let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} {kind}");
        };
        let totals = [
            (
                "atom:prefix_cache_requests_total",
                counts.requests,
                "Number of prefill requests observed by prefix-cache accounting.",
            ),
            (
                "atom:prefix_cache_cached_tokens_total",
                counts.cached_tokens,
                "Number of prompt tokens served from the admitted prefix cache.",
            ),
            (
                "atom:prefix_cache_full_tokens_total",
                counts.full_tokens,
                "Number of prompt tokens considered by prefix-cache accounting.",
            ),
            (
                "atom:prefix_cache_offload_tokens_total",
                counts.offload_tokens,
                "Prompt tokens reused from LMCache beyond the admitted GPU prefix; shares \
                 prefix-cache input accounting, not transfer volume.",
            ),
        ];
        for (name, total, help) in totals {
            family(&mut out, name, "counter", help);
            let _ = writeln!(out, "{name} {total}");
        }
        let name = "atom:dp_queued_prefill_tokens";
        let help = "Current estimated uncached prefill-token debt per data-parallel rank; \
                    later sticky turns charge only positive prompt growth.";
        family(&mut out, name, "gauge", help);
        for (rank, unit) in counts.units.iter().enumerate() {
            let _ = writeln!(
                out,
                "{name}{{rank=\"{rank}\"}} {}",
                unit.queued_prefill_tokens
            );
        }
        let name = "atom:scheduler_requests";
        let help = "Requests by scheduler state; waiting excludes KV waits.";
        family(&mut out, name, "gauge", help);
        for (rank, unit) in counts.units.iter().enumerate() {
            for (state, requests) in [("running", unit.running), ("waiting", unit.waiting)] {
                let labels = format!("dp_rank=\"{rank}\",engine_role=\"default\"");
                let _ = writeln!(out, "{name}{{{labels},state=\"{state}\"}} {requests}");
            }
        }
        let name = "atom:request_queue_time_seconds";
        let help = "Time from engine receipt to first real forward dispatch, including KV \
                    loading waits.";
        family(&mut out, name, "histogram", help);
        for (rank, unit) in counts.units.iter().enumerate() {
            let labels = format!("dp_rank=\"{rank}\",engine_role=\"default\"");
            unit.queue.render(&mut out, name, &labels);
        }
        let name = "atom:prefill_request_gpu_forward_seconds";
        let help = "Per-worker sum of participating batch device durations across a request's \
                    initial local prefill chunks; once after all chunks complete, not exclusive \
                    request compute time.";
        family(&mut out, name, "histogram", help);
        for (rank, unit) in counts.units.iter().enumerate() {
            let labels =
                format!("dp_rank=\"{rank}\",pp_rank=\"0\",tp_rank=\"0\",engine_role=\"default\"");
            unit.prefill.render(&mut out, name, &labels);
        }
        out
    }
}

/// A request on its way through a unit, from its arrival; dropped when the unit is done
/// with it.
pub struct Serving {
    metrics: Arc<EngineMetrics>,
    rank: usize,
    running: bool,
    /// Whether a step of the unit prefilled tokens of the request.
    stepped: bool,
    /// Prompt tokens it did not reuse, and those of them it has yet to prefill.
    missed: usize,
    queued: usize,
}

impl Serving {
    fn unit<T>(&self, change: impl FnOnce(&mut Unit) -> T) -> T {
        change(&mut self.metrics.0.lock().unwrap().units[self.rank])
    }

    /// The request has a slot of its unit: it runs.
    pub fn admitted(&mut self) {
        self.running = true;
        self.unit(|unit| {
            unit.waiting -= 1;
            unit.running += 1;
        });
    }

    /// The request's `prompt` tokens and the blocks of `block` tokens it reuses of them:
    /// those its unit held in its own device tier, and those it loads, from its group or
    /// the lower tier. It prefills the rest.
    pub fn reused(&mut self, prompt: usize, hit: Hit, block: usize) {
        let (device, loaded) = (hit.gpu * block, (hit.group + hit.store) * block);
        self.missed = prompt - device - loaded;
        self.queued = self.missed;
        let mut counts = self.metrics.0.lock().unwrap();
        counts.requests += 1;
        counts.full_tokens += prompt as u64;
        counts.cached_tokens += device as u64;
        counts.offload_tokens += loaded as u64;
        counts.units[self.rank].queued_prefill_tokens += self.queued as u64;
    }

    /// The tokens the request missed come from another unit, which prefilled them: they
    /// are not this unit's to prefill.
    pub fn received(&mut self) {
        let queued = std::mem::take(&mut self.queued) as u64;
        self.unit(|unit| unit.queued_prefill_tokens -= queued);
    }

    /// A step has just ended, with `done` of the tokens the request missed prefilled so
    /// far.
    pub fn stepped(&mut self, done: usize) {
        self.stepped = true;
        let left = self.missed.saturating_sub(done);
        let prefilled = (self.queued - left.min(self.queued)) as u64;
        self.queued -= prefilled as usize;
        self.unit(|unit| unit.queued_prefill_tokens -= prefilled);
    }

    /// The unit has served the request: the time the engine says it `queued`, and, if
    /// steps prefilled it, the time it `prefilled`, are observed.
    pub fn served(&mut self, queued: Duration, prefilled: Duration) {
        let stepped = self.stepped;
        self.unit(|unit| {
            unit.queue.observe(queued);
            if stepped {
                unit.prefill.observe(prefilled);
            }
        });
    }
}

impl Drop for Serving {
    fn drop(&mut self) {
        let (running, queued) = (self.running, self.queued as u64);
        self.unit(|unit| {
            match running {
                true => unit.running -= 1,
                false => unit.waiting -= 1,
            }
            unit.queued_prefill_tokens -= queued;
        });
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::{
        service_model::tests::table,
        virtual_workers::engine::{answer, EngineConfig, ServiceConfig, VirtualEngine},
        MockCase, VirtualWorker,
    };

    /// The value of the one series of `text` that starts with `series`.
    fn value(text: &str, series: &str) -> f64 {
        let lines: Vec<&str> = text
            .lines()
            .filter(|line| line.starts_with(series))
            .collect();
        let [line] = lines[..] else {
            panic!("{series}: {lines:?}");
        };
        line.rsplit(' ').next().unwrap().parse().unwrap()
    }

    fn of_rank(name: &str, rank: usize, more: &str) -> String {
        format!("{name}{{dp_rank=\"{rank}\",engine_role=\"default\"{more}}}")
    }

    /// A request is counted where an engine counts it: in the worker's prompt, reused
    /// and loaded tokens, in its unit's waiting and running requests and queued tokens
    /// while it is there, and once it is served in the unit's queue and prefill times.
    #[tokio::test]
    async fn a_request_is_counted_as_an_engine_counts_it() {
        let metrics = EngineMetrics::new(2);
        let state = |metrics: &EngineMetrics| {
            let text = metrics.render();
            let requests = |state: &str| {
                let state = format!(",state=\"{state}\"");
                value(&text, &of_rank("atom:scheduler_requests", 1, &state))
            };
            let queued = value(&text, "atom:dp_queued_prefill_tokens{rank=\"1\"}");
            (requests("waiting"), requests("running"), queued)
        };
        let mut serving = metrics.arrive(1);
        assert_eq!(state(&metrics), (1.0, 0.0, 0.0));
        serving.admitted();
        // Of 100 prompt tokens 2 blocks of 16 are in the unit's device tier and 1 is loaded.
        let hit = Hit {
            gpu: 2,
            group: 0,
            store: 1,
        };
        serving.reused(100, hit, 16);
        assert_eq!(state(&metrics), (0.0, 1.0, 52.0));
        // Two steps prefill 20 and then all 52 of the tokens missed.
        serving.stepped(20);
        assert_eq!(state(&metrics), (0.0, 1.0, 32.0));
        serving.stepped(52);
        serving.served(Duration::from_millis(30), Duration::from_millis(100));
        assert_eq!(state(&metrics), (0.0, 1.0, 0.0));
        drop(serving);
        assert_eq!(state(&metrics), (0.0, 0.0, 0.0));
        // A request that leaves before it runs, or before it is prefilled, leaves no trace.
        drop(metrics.arrive(1));
        let mut gone = metrics.arrive(1);
        gone.admitted();
        gone.reused(64, Hit::default(), 16);
        drop(gone);
        assert_eq!(state(&metrics), (0.0, 0.0, 0.0));

        // A decode unit of a pair is handed the tokens it misses: they are not its to
        // prefill, while it waits for them or after, and it has a queue time alone.
        let mut handed = metrics.arrive(0);
        handed.reused(64, Hit::default(), 16);
        handed.received();
        let debt = |metrics: &EngineMetrics| {
            value(
                &metrics.render(),
                "atom:dp_queued_prefill_tokens{rank=\"0\"}",
            )
        };
        assert_eq!(debt(&metrics), 0.0);
        handed.admitted();
        handed.served(Duration::from_millis(5), Duration::from_millis(1));
        drop(handed);
        assert_eq!(debt(&metrics), 0.0);

        let text = metrics.render();
        let totals = [
            ("atom:prefix_cache_requests_total ", 3.0),
            ("atom:prefix_cache_full_tokens_total ", 228.0),
            ("atom:prefix_cache_cached_tokens_total ", 32.0),
            ("atom:prefix_cache_offload_tokens_total ", 16.0),
        ];
        for (series, total) in totals {
            assert_eq!(value(&text, series), total, "{series}");
        }
        // What the engine said of the request: 30 ms in its queue, prefilled in 100 ms.
        let queue = "atom:request_queue_time_seconds";
        let prefill = "atom:prefill_request_gpu_forward_seconds";
        let stages = "dp_rank=\"1\",pp_rank=\"0\",tp_rank=\"0\",engine_role=\"default\"";
        let expected = [
            format!("{} 0.03", of_rank(&format!("{queue}_sum"), 1, "")),
            format!(
                "{} 0",
                of_rank(&format!("{queue}_bucket"), 1, ",le=\"0.02\"")
            ),
            format!(
                "{} 1",
                of_rank(&format!("{queue}_bucket"), 1, ",le=\"0.05\"")
            ),
            format!(
                "{} 1",
                of_rank(&format!("{queue}_bucket"), 1, ",le=\"600.0\"")
            ),
            format!(
                "{} 1",
                of_rank(&format!("{queue}_bucket"), 1, ",le=\"+Inf\"")
            ),
            format!("{} 1", of_rank(&format!("{queue}_count"), 1, "")),
            format!("{} 1", of_rank(&format!("{queue}_count"), 0, "")),
            format!(
                "{prefill}_count{{{}}} 0",
                stages.replace("dp_rank=\"1\"", "dp_rank=\"0\"")
            ),
            format!("{prefill}_sum{{{stages}}} 0.1"),
            format!("{prefill}_bucket{{{stages},le=\"0.05\"}} 0"),
            format!("{prefill}_bucket{{{stages},le=\"0.1\"}} 1"),
            format!("{prefill}_count{{{stages}}} 1"),
            format!("# TYPE {queue} histogram"),
            "# TYPE atom:scheduler_requests gauge".to_string(),
            "# TYPE atom:prefix_cache_full_tokens_total counter".to_string(),
        ];
        let lines: Vec<&str> = text.lines().collect();
        for line in &expected {
            assert!(lines.contains(&line.as_str()), "{line}\n{text}");
        }
        // Every line is a comment or a series with a number, and every series has a type.
        for line in lines.iter().filter(|line| !line.starts_with('#')) {
            let (series, value) = line.rsplit_once(' ').unwrap();
            assert!(value.parse::<f64>().is_ok(), "{line}");
            let name = series.split('{').next().unwrap();
            let family = ["_sum", "_bucket", "_count"]
                .iter()
                .find_map(|part| name.strip_suffix(part).filter(|_| name.contains("seconds")));
            let typed = format!("# TYPE {} ", family.unwrap_or(name));
            assert!(lines.iter().any(|line| line.starts_with(&typed)), "{line}");
        }
    }

    /// Three requests on a unit of two slots, as the service-time model times them: the
    /// first is prefilled by the first step, the second waits for the next step, the
    /// third for a slot and then for its step. Their waits and the steps that prefilled
    /// them are the unit's queue and prefill times.
    #[tokio::test(start_paused = true)]
    async fn a_timed_unit_reports_its_queue_and_its_steps() {
        let table = table();
        let service = ServiceConfig {
            serving: table.fingerprint.clone(),
            table,
        };
        let config = EngineConfig {
            service: Some(service),
            ..Default::default()
        };
        let engine = Arc::new(VirtualEngine::start(config).unwrap());
        let request = |from: u32, tokens: u32| {
            let engine = Arc::clone(&engine);
            let prompt: Vec<u32> = (from..from + tokens).collect();
            async move {
                let output = answer(&prompt, 1);
                engine.answer(Some(0), &prompt, output).await.finish().await
            }
        };
        let seen = async {
            // In the first step: two requests run, the third waits for a slot.
            tokio::time::sleep(Duration::from_millis(50)).await;
            engine.metrics().render()
        };
        let (.., during) = tokio::join!(
            request(10_000, 1000),
            request(20_000, 1000),
            request(30_000, 500),
            seen
        );
        let gauge = |text: &str, state: &str| {
            let state = format!(",state=\"{state}\"");
            value(text, &of_rank("atom:scheduler_requests", 0, &state))
        };
        let queued = |text: &str| value(text, "atom:dp_queued_prefill_tokens{rank=\"0\"}");
        assert_eq!(
            (
                gauge(&during, "running"),
                gauge(&during, "waiting"),
                queued(&during)
            ),
            (2.0, 1.0, 2000.0)
        );
        let after = engine.metrics().render();
        assert_eq!(
            (
                gauge(&after, "running"),
                gauge(&after, "waiting"),
                queued(&after)
            ),
            (0.0, 0.0, 0.0)
        );
        // From the engine's sight of their prompts the requests wait 0, 102 and 204 ms
        // for their first step, and are prefilled in 102, 102 and 52 ms.
        let queue = |part: &str, more: &str| {
            let series = format!("atom:request_queue_time_seconds_{part}");
            value(&after, &of_rank(&series, 0, more))
        };
        assert!((queue("sum", "") - 0.306).abs() < 0.01, "{after}");
        let buckets = [("0.01", 1.0), ("0.1", 1.0), ("0.2", 2.0), ("0.5", 3.0)];
        for (bound, within) in buckets {
            assert_eq!(
                queue("bucket", &format!(",le=\"{bound}\"")),
                within,
                "{bound}"
            );
        }
        assert_eq!(queue("count", ""), 3.0);
        let stages = "{dp_rank=\"0\",pp_rank=\"0\",tp_rank=\"0\",engine_role=\"default\"}";
        let prefill = |part: &str| {
            let series = format!("atom:prefill_request_gpu_forward_seconds_{part}{stages}");
            value(&after, &series)
        };
        assert!((prefill("sum") - 0.256).abs() < 0.01, "{after}");
        assert_eq!(prefill("count"), 3.0);
        assert_eq!(
            value(&after, "atom:prefix_cache_full_tokens_total "),
            2500.0
        );
    }

    /// A worker in cache mode serves the text at `/metrics`, a request that takes no time
    /// counted with its tokens and a queue of no time; a worker without an engine has no
    /// such route.
    #[tokio::test]
    async fn a_worker_in_cache_mode_serves_its_metrics() {
        let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures");
        let case = MockCase::from_fixture(fixtures.join("http_regular_generate.json")).unwrap();
        let config = EngineConfig {
            block_tokens: 4,
            dp_size: 2,
            ..Default::default()
        };
        let mut worker = VirtualWorker::new(case.clone()).with_engine(config);
        let url = worker.start().await.unwrap();
        let client = reqwest::Client::new();
        let prompt: Vec<u32> = (0..10).collect();
        let request = serde_json::json!({"input_ids": prompt, "data_parallel_rank": 1,
            "sampling_params": {"max_new_tokens": 6}});
        for _ in 0..2 {
            let sent = client.post(format!("{url}/generate")).json(&request);
            assert_eq!(sent.send().await.unwrap().status(), 200);
        }
        let scraped = client.get(format!("{url}/metrics")).send().await.unwrap();
        assert_eq!(scraped.status(), 200);
        let text = scraped.text().await.unwrap();
        // The second request reuses the 2 blocks of 4 before the block of its last token.
        assert_eq!(value(&text, "atom:prefix_cache_requests_total "), 2.0);
        assert_eq!(value(&text, "atom:prefix_cache_full_tokens_total "), 20.0);
        assert_eq!(value(&text, "atom:prefix_cache_cached_tokens_total "), 8.0);
        let count = of_rank("atom:request_queue_time_seconds_count", 1, "");
        assert_eq!(value(&text, &count), 2.0);
        let none = of_rank("atom:request_queue_time_seconds_count", 0, "");
        assert_eq!(value(&text, &none), 0.0);
        assert!(!text.contains("atom:prefill_request_gpu_forward_seconds_count{dp_rank=\"1\",pp_rank=\"0\",tp_rank=\"0\",engine_role=\"default\"} 2"));
        worker.stop().await;

        let mut plain = VirtualWorker::new(case);
        let url = plain.start().await.unwrap();
        let scraped = client.get(format!("{url}/metrics")).send().await.unwrap();
        assert_eq!(scraped.status(), 404);
        plain.stop().await;
    }
}
