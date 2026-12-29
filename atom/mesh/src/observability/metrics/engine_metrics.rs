//! Worker engine metrics aggregation.
//!
//! This module backs the router `/engine_metrics` endpoint. It scrapes the `/metrics`
//! endpoint of every instance the registered workers are served by, once an instance:
//! the DP ranks of one are registered as workers of their own (`url@rank`) and share
//! it. It injects Mesh-side worker labels and merges the Prometheus text, line by line,
//! without changing the downstream metric names.
//! Mesh self metrics are recorded by `recorder.rs` and exposed by
//! `mesh_metrics.rs`; this module only handles worker engine metrics.

use std::{collections::HashMap, sync::Arc};

use axum::response::{IntoResponse, Response};
use futures::{stream, StreamExt};
use http::StatusCode;
use tracing::{debug, warn};

use super::prometheus_text::{descriptor, Descriptor, Sample};
use crate::core::{
    worker_manager::{get_text, instances, MAX_CONCURRENT},
    Worker, WorkerRegistry,
};

#[derive(Debug)]
pub struct MetricPack {
    pub labels: Vec<(String, String)>,
    pub metrics_text: String,
}

pub enum EngineMetricsResult {
    Ok(String),
    Err(String),
}

impl IntoResponse for EngineMetricsResult {
    fn into_response(self) -> Response {
        match self {
            Self::Ok(text) => (StatusCode::OK, text).into_response(),
            Self::Err(msg) => (StatusCode::INTERNAL_SERVER_ERROR, msg).into_response(),
        }
    }
}

/// The `/metrics` body of each instance that serves `workers`, by its base URL, in the
/// URLs' order, so that every scrape lists the instances alike: None of an instance
/// that does not answer with one. An instance's `/metrics` is that of every DP rank
/// registered of it. A body is read with its own request, within that request's time:
/// an instance that does not answer costs the others nothing.
async fn fan_out_instance_metrics(
    workers: &[Arc<dyn Worker>],
    client: &reqwest::Client,
) -> Vec<(String, Option<String>)> {
    let futures: Vec<_> = instances(workers)
        .into_iter()
        .map(|(base_url, api_key)| async move {
            let url = format!("{base_url}/metrics");
            let body = get_text(client, &url, api_key.as_deref()).await;
            (base_url, body)
        })
        .collect();

    let mut bodies: Vec<_> = stream::iter(futures)
        .buffer_unordered(MAX_CONCURRENT)
        .collect()
        .await;
    bodies.sort_by(|(a, _), (b, _)| a.cmp(b));
    bodies
}

pub async fn collect_engine_metrics(
    worker_registry: &WorkerRegistry,
    client: &reqwest::Client,
) -> EngineMetricsResult {
    let workers = worker_registry.get_all();

    if workers.is_empty() {
        return EngineMetricsResult::Err("No available workers".to_string());
    }

    // Keep the existing /engine_metrics contract: the samples of an instance that
    // answers are labelled with its URL, and an instance that does not is left out
    // unless every instance fails.
    let metric_packs: Vec<MetricPack> = fan_out_instance_metrics(&workers, client)
        .await
        .into_iter()
        .filter_map(|(base_url, body)| {
            Some(MetricPack {
                labels: vec![("worker_addr".into(), base_url)],
                metrics_text: body?,
            })
        })
        .collect();

    if metric_packs.is_empty() {
        return EngineMetricsResult::Err("All backend requests failed".to_string());
    }

    EngineMetricsResult::Ok(aggregate_metrics(metric_packs))
}

/// Aggregate Prometheus metrics scraped from multiple sources into a unified one.
///
/// The text is merged line by line and not through a parser, so a sample keeps its
/// name, its label values and its value as its source wrote them: a metric's name with
/// its colons (`vllm:...`, `atom:...`), a value in its own notation, and a family a
/// strict parser refuses whole, as a histogram with a negative sum, which vLLM writes
/// after requests ended in an error. Its line is written anew: without the blanks in or
/// before its label block and without a comma after its last label.
/// Each pack's samples get its labels after their own; a label of their own by the
/// name of one of these is kept as `exported_<name>`, as Prometheus keeps a scraped
/// label that one of the target's replaces.
///
/// A metric family is written once, in the order the families are first met: the
/// `# HELP` and `# TYPE` lines of the first pack that has them, then every pack's
/// samples in the packs' order. A reader that keeps one family a name would otherwise
/// keep the last source's alone. A line that is no sample, an error page's for one, is
/// left out, and so is a comment that is neither `# HELP` nor `# TYPE`.
pub fn aggregate_metrics(metric_packs: Vec<MetricPack>) -> String {
    let mut merged = Merged::default();
    for metric_pack in &metric_packs {
        merged.add(metric_pack);
    }
    merged.text()
}

/// One metric family of the merged text.
#[derive(Default)]
struct Family {
    /// The text of its `# HELP` line, as the first pack that has one writes it.
    help: Option<String>,
    /// The type of its `# TYPE` line, likewise.
    kind: Option<String>,
    /// Its sample lines, with the labels of the pack each is from.
    samples: Vec<String>,
}

/// The families of the packs merged so far, in the order they were first met.
#[derive(Default)]
struct Merged {
    families: Vec<(String, Family)>,
    index: HashMap<String, usize>,
}

impl Merged {
    fn family(&mut self, name: &str) -> &mut Family {
        let at = match self.index.get(name) {
            Some(&at) => at,
            None => {
                self.index.insert(name.to_string(), self.families.len());
                self.families.push((name.to_string(), Family::default()));
                self.families.len() - 1
            }
        };
        &mut self.families[at].1
    }

    /// Adds the lines of `pack`. A sample is of the family the last `# HELP` or `# TYPE`
    /// line before it names when its name is one of that family's, by the family's type
    /// in this pack, and of a family of its own name otherwise, as Prometheus client
    /// libraries read the text.
    fn add(&mut self, pack: &MetricPack) {
        // The family the last descriptor line named, and its type in this pack.
        let mut open: Option<(&str, Option<&str>)> = None;
        let (mut kept, mut left_out) = (0usize, 0usize);
        for line in pack.metrics_text.lines().map(str::trim) {
            if line.is_empty() {
                continue;
            }
            if let Some(comment) = line.strip_prefix('#') {
                let Some((name, descriptor)) = descriptor(comment) else {
                    continue;
                };
                let kind = open.filter(|(family, _)| *family == name).and_then(|o| o.1);
                let family = self.family(name);
                open = Some(match descriptor {
                    Descriptor::Help(help) => {
                        family.help.get_or_insert_with(|| help.to_string());
                        (name, kind)
                    }
                    Descriptor::Type(kind) => {
                        family.kind.get_or_insert_with(|| kind.to_string());
                        (name, Some(kind))
                    }
                });
                kept += 1;
                continue;
            }
            let Some(sample) = Sample::parse(line) else {
                left_out += 1;
                continue;
            };
            let family = match open {
                Some((family, kind)) if is_sample_of(sample.name, family, kind) => family,
                _ => sample.name,
            };
            let labelled = sample.line(&pack.labels);
            self.family(family).samples.push(labelled);
            kept += 1;
        }
        if kept == 0 {
            warn!(
                labels = ?pack.labels,
                lines = left_out,
                "No line of the instance's /metrics is Prometheus text: it has no engine metrics"
            );
        } else if left_out > 0 {
            debug!(
                labels = ?pack.labels,
                lines = left_out,
                "Left out the lines of the instance's /metrics that are no samples"
            );
        }
    }

    fn text(&self) -> String {
        let mut text = String::new();
        for (name, family) in &self.families {
            if let Some(help) = &family.help {
                text.extend(["# HELP ", name]);
                if !help.is_empty() {
                    text.extend([" ", help]);
                }
                text.push('\n');
            }
            if let Some(kind) = &family.kind {
                text.extend(["# TYPE ", name, " ", kind, "\n"]);
            }
            for sample in &family.samples {
                text.extend([sample.as_str(), "\n"]);
            }
        }
        text
    }
}

/// Whether a sample named `sample` is one of the family `family` of type `kind`: of a
/// histogram its `_bucket`, `_sum` and `_count` series, of a summary its quantiles
/// under its own name with `_sum` and `_count`, of another the samples of its name.
fn is_sample_of(sample: &str, family: &str, kind: Option<&str>) -> bool {
    let Some(series) = sample.strip_prefix(family) else {
        return false;
    };
    match kind {
        Some("histogram") => matches!(series, "_bucket" | "_sum" | "_count"),
        Some("summary") => matches!(series, "" | "_sum" | "_count"),
        _ => series.is_empty(),
    }
}

#[cfg(test)]
mod tests {
    use std::{
        sync::atomic::{AtomicUsize, Ordering},
        time::{Duration, Instant},
    };

    use axum::{extract::State, routing::get, Router};

    use super::*;
    use crate::core::{BasicWorkerBuilder, DPAwareWorkerBuilder};

    /// Local instances that serve `apps`, one each: their base URLs, which are in the
    /// URLs' order, the order a scrape asks and lists its instances in.
    async fn serve<const N: usize>(apps: [Router; N]) -> [String; N] {
        let mut listeners = Vec::with_capacity(N);
        for _ in 0..N {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let base_url = format!("http://{}", listener.local_addr().unwrap());
            listeners.push((base_url, listener));
        }
        listeners.sort_by(|(a, _), (b, _)| a.cmp(b));
        let mut base_urls = Vec::with_capacity(N);
        for ((base_url, listener), app) in listeners.into_iter().zip(apps) {
            tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            base_urls.push(base_url);
        }
        base_urls.try_into().unwrap()
    }

    /// An instance's app whose `/metrics` answers `body` with `status` after `delay`,
    /// and the requests it has had.
    fn metrics_app(
        status: StatusCode,
        body: &'static str,
        delay: Duration,
    ) -> (Router, Arc<AtomicUsize>) {
        let scrapes = Arc::new(AtomicUsize::new(0));
        let answer = move |State(scrapes): State<Arc<AtomicUsize>>| async move {
            scrapes.fetch_add(1, Ordering::Relaxed);
            tokio::time::sleep(delay).await;
            (status, body)
        };
        let app = Router::new()
            .route("/metrics", get(answer))
            .with_state(scrapes.clone());
        (app, scrapes)
    }

    async fn scrape(workers: Vec<Arc<dyn Worker>>) -> Result<String, String> {
        let registry = WorkerRegistry::new();
        for worker in workers {
            registry.register(worker);
        }
        match collect_engine_metrics(&registry, &reqwest::Client::new()).await {
            EngineMetricsResult::Ok(text) => Ok(text),
            EngineMetricsResult::Err(error) => Err(error),
        }
    }

    /// A DP2 engine, as vLLM writes its ranks' metrics, trimmed.
    const DP2: &str = r#"# HELP vllm:num_requests_running Number of requests in model execution batches.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="m"} 3.0
vllm:num_requests_running{engine="1",model_name="m"} 5.0
# HELP vllm:prompt_tokens_total Number of prefill tokens processed.
# TYPE vllm:prompt_tokens_total counter
vllm:prompt_tokens_total{engine="0",model_name="m"} 1200.0
vllm:prompt_tokens_total{engine="1",model_name="m"} 800.0
"#;

    const ONE_ENGINE: &str = r#"# HELP vllm:num_requests_running Number of requests in model execution batches.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="m"} 7.0
"#;

    /// The DP ranks of an instance are workers of their own, `url@rank`, and its
    /// `/metrics` is all of theirs: it is read once, at the instance's URL, and its
    /// samples are written once, by that URL. The instances are listed in the order of
    /// their URLs, whatever the order the workers were registered in and the order the
    /// instances answer in: the first by its URL answers 200 ms after the other.
    #[tokio::test]
    async fn an_instance_is_scraped_once_for_the_dp_ranks_registered_of_it() {
        let (dp_app, dp_scrapes) = metrics_app(StatusCode::OK, DP2, Duration::from_millis(200));
        let (single_app, single_scrapes) = metrics_app(StatusCode::OK, ONE_ENGINE, Duration::ZERO);
        let [dp, single] = serve([dp_app, single_app]).await;
        let workers: Vec<Arc<dyn Worker>> = vec![
            Arc::new(DPAwareWorkerBuilder::new(&dp, 1, 2).build()),
            Arc::new(BasicWorkerBuilder::new(&single).build()),
            Arc::new(DPAwareWorkerBuilder::new(&dp, 0, 2).build()),
        ];
        assert_eq!(workers[0].url(), format!("{dp}@1"));
        let text = scrape(workers).await.unwrap();
        let scrapes = |scrapes: &AtomicUsize| scrapes.load(Ordering::Relaxed);
        assert_eq!((scrapes(&dp_scrapes), scrapes(&single_scrapes)), (1, 1));

        let of = |url: &String, body: &str, name: &str| -> String {
            let samples = body.lines().filter(|line| line.starts_with(name));
            let labelled = |line: &str| line.replace("\"}", &format!("\",worker_addr=\"{url}\"}}"));
            samples.map(|line| labelled(line) + "\n").collect()
        };
        let running = "vllm:num_requests_running";
        let prompt = "vllm:prompt_tokens_total";
        let want = format!(
            "# HELP {running} Number of requests in model execution batches.\n\
             # TYPE {running} gauge\n\
             {}{}\
             # HELP {prompt} Number of prefill tokens processed.\n\
             # TYPE {prompt} counter\n\
             {}",
            of(&dp, DP2, running),
            of(&single, ONE_ENGINE, running),
            of(&dp, DP2, prompt),
        );
        assert_eq!(text, want);
        assert_eq!(text.matches(&format!("worker_addr=\"{dp}\"")).count(), 4);
        assert!(!text.contains('@'), "{text}");
    }

    /// An instance that does not answer with its metrics is left out; with none that
    /// does, or no worker at all, the scrape is an error.
    #[tokio::test]
    async fn an_instance_that_fails_is_left_out_unless_every_one_fails() {
        let (up_app, _) = metrics_app(StatusCode::OK, ONE_ENGINE, Duration::ZERO);
        let (down_app, down_scrapes) =
            metrics_app(StatusCode::SERVICE_UNAVAILABLE, "starting", Duration::ZERO);
        let [up, down] = serve([up_app, down_app]).await;
        let worker =
            |url: &String| Arc::new(BasicWorkerBuilder::new(url).build()) as Arc<dyn Worker>;
        let text = scrape(vec![worker(&up), worker(&down)]).await.unwrap();
        let want = format!(
            "# HELP vllm:num_requests_running Number of requests in model execution batches.\n\
             # TYPE vllm:num_requests_running gauge\n\
             vllm:num_requests_running{{engine=\"0\",model_name=\"m\",worker_addr=\"{up}\"}} 7.0\n"
        );
        assert_eq!(text, want);
        assert_eq!(down_scrapes.load(Ordering::Relaxed), 1);

        let error = scrape(vec![worker(&down)]).await.unwrap_err();
        assert_eq!(error, "All backend requests failed");
        assert_eq!(scrape(vec![]).await.unwrap_err(), "No available workers");
    }

    /// An instance is asked with the API key of its workers: one that answers no request
    /// without its key is read for the ranks registered with it, and left out where its
    /// worker has none.
    #[tokio::test]
    async fn an_instance_is_asked_with_the_api_key_of_its_workers() {
        // An instance's app that answers 401 to a request without `key` as its bearer
        // token.
        let keyed = |key: &'static str| {
            let answer = move |headers: http::HeaderMap| async move {
                let authorization = headers.get(http::header::AUTHORIZATION);
                let bearer = format!("Bearer {key}");
                match authorization.is_some_and(|value| value.as_bytes() == bearer.as_bytes()) {
                    true => (StatusCode::OK, ONE_ENGINE),
                    false => (StatusCode::UNAUTHORIZED, "no key"),
                }
            };
            Router::new().route("/metrics", get(answer))
        };
        let [with_key, without_key] = serve([keyed("key-a"), keyed("key-b")]).await;
        let rank = |rank| DPAwareWorkerBuilder::new(&with_key, rank, 2).api_key("key-a");
        let workers: Vec<Arc<dyn Worker>> = vec![
            Arc::new(rank(0).build()),
            Arc::new(rank(1).build()),
            Arc::new(BasicWorkerBuilder::new(&without_key).build()),
        ];
        let text = scrape(workers).await.unwrap();
        let want = format!(
            "# HELP vllm:num_requests_running Number of requests in model execution batches.\n\
             # TYPE vllm:num_requests_running gauge\n\
             vllm:num_requests_running{{engine=\"0\",model_name=\"m\",worker_addr=\"{with_key}\"}} 7.0\n"
        );
        assert_eq!(text, want);
    }

    /// An instance that does not answer within a request's time, 5 s, is left out
    /// then, and the body of another is read all the same: each is read with its own
    /// request. The instance that answers is the first by its URL, so its request is the
    /// earlier and its time is up when the other's is: read after every request has
    /// returned, its body would be lost to its own request's timeout.
    #[tokio::test]
    async fn an_instance_that_does_not_answer_in_time_costs_the_others_nothing() {
        let (answers, _) = metrics_app(StatusCode::OK, ONE_ENGINE, Duration::ZERO);
        let (never_answers, _) = metrics_app(StatusCode::OK, ONE_ENGINE, Duration::from_secs(3600));
        let [up, hung] = serve([answers, never_answers]).await;

        let worker =
            |url: &String| Arc::new(BasicWorkerBuilder::new(url).build()) as Arc<dyn Worker>;
        let started = Instant::now();
        let text = scrape(vec![worker(&hung), worker(&up)]).await.unwrap();
        assert!(started.elapsed() >= Duration::from_secs(5));
        assert_eq!(text.matches(&format!("worker_addr=\"{up}\"")).count(), 1);
        assert!(!text.contains(&hung), "{text}");
    }
}
