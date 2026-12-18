//! Worker engine metrics aggregation.
//!
//! This module backs the router `/engine_metrics` endpoint. It scrapes the `/metrics`
//! endpoint of every instance the registered workers are served by, once an instance:
//! the DP ranks of one are registered as workers of their own (`url@rank`) and share
//! it. It injects Mesh-side worker labels and merges the Prometheus text, line by line,
//! without changing the downstream metric names.
//! Mesh self metrics are recorded by `recorder.rs` and exposed by
//! `mesh_metrics.rs`; this module only handles worker engine metrics.

use std::{
    collections::{BTreeMap, HashMap},
    sync::Arc,
};

use axum::response::{IntoResponse, Response};
use futures::{stream, StreamExt};
use http::StatusCode;
use tracing::{debug, warn};

use crate::core::{worker_manager::get_text, Worker, WorkerRegistry};

const MAX_CONCURRENT: usize = 32;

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

/// The instances that serve `workers`, by base URL, each with the API key of the first
/// of its workers: an instance's `/metrics` is that of every DP rank registered of it.
fn instances(workers: &[Arc<dyn Worker>]) -> BTreeMap<&str, &Option<String>> {
    let mut instances = BTreeMap::new();
    for worker in workers {
        instances
            .entry(worker.base_url())
            .or_insert_with(|| worker.api_key());
    }
    instances
}

/// The `/metrics` body of each instance that serves `workers`, by its base URL, in the
/// URLs' order, so that every scrape lists the instances alike: None of an instance
/// that does not answer with one. A body is read with its own request, within that
/// request's time: an instance that does not answer costs the others nothing.
async fn fan_out_instance_metrics(
    workers: &[Arc<dyn Worker>],
    client: &reqwest::Client,
) -> Vec<(String, Option<String>)> {
    let futures: Vec<_> = instances(workers)
        .into_iter()
        .map(|(base_url, api_key)| async move {
            let url = format!("{base_url}/metrics");
            let body = get_text(client, &url, api_key.as_deref()).await;
            (base_url.to_string(), body)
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

    // Keep the existing /engine_metrics contract: successful worker scrapes are
    // annotated by worker address, while failed scrapes are omitted unless every
    // worker fails.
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
/// The text is merged line by line and not through a parser, so a line is passed as
/// its source wrote it: a metric's name with its colons (`vllm:...`, `atom:...`), a
/// value in its own notation, and a family a strict parser refuses whole, as a
/// histogram with a negative sum, which vLLM writes after requests ended in an error.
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
                "No line of the worker's /metrics is Prometheus text: it has no engine metrics"
            );
        } else if left_out > 0 {
            debug!(
                labels = ?pack.labels,
                lines = left_out,
                "Left out the lines of the worker's /metrics that are no samples"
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

/// What a `# HELP` or a `# TYPE` line says of the metric it names.
enum Descriptor<'a> {
    /// The help, as written: it may be empty.
    Help(&'a str),
    /// The type: `counter`, `gauge`, `histogram`, `summary`, `untyped`.
    Type(&'a str),
}

/// A `# HELP` or `# TYPE` line, from behind its `#`: the metric it names and what it
/// says of it. None for another comment, for a name no metric has and for a `# TYPE`
/// line without a type.
fn descriptor(comment: &str) -> Option<(&str, Descriptor<'_>)> {
    let comment = comment.trim_start();
    let (is_type, rest) = match comment.strip_prefix("HELP") {
        Some(rest) => (false, rest),
        None => (true, comment.strip_prefix("TYPE")?),
    };
    if !rest.starts_with(char::is_whitespace) {
        return None;
    }
    let rest = rest.trim_start();
    let (name, text) = rest.split_at(rest.find(char::is_whitespace).unwrap_or(rest.len()));
    if !is_metric_name(name) {
        return None;
    }
    let text = text.trim_start();
    let descriptor = if is_type {
        Descriptor::Type(text.split_whitespace().next()?)
    } else {
        Descriptor::Help(text)
    };
    Some((name, descriptor))
}

/// Whether `name` is a metric's: ASCII letters, digits, `_` and `:`, no digit first.
fn is_metric_name(name: &str) -> bool {
    let is_name_char = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == ':';
    !name.is_empty()
        && !name.starts_with(|c: char| c.is_ascii_digit())
        && name.chars().all(is_name_char)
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

/// A sample line, in the pieces a label is added between.
struct Sample<'a> {
    name: &'a str,
    /// Its labels, each by its name and its value as written between the quotes.
    labels: Vec<(&'a str, &'a str)>,
    value: &'a str,
    timestamp: Option<&'a str>,
}

impl<'a> Sample<'a> {
    /// `line` as a sample: a metric's name, its labels in braces if it has any, a
    /// number and, if any, a timestamp in milliseconds. None for a line that is not
    /// one, which would make the merged text one a reader rejects.
    fn parse(line: &'a str) -> Option<Self> {
        let name_end = line
            .find(|c: char| c == '{' || c.is_whitespace())
            .unwrap_or(line.len());
        let (name, rest) = line.split_at(name_end);
        if !is_metric_name(name) {
            return None;
        }
        // Blanks may stand between the name and the label block.
        let (labels, rest) = match rest.trim_start().strip_prefix('{') {
            Some(block) => labels(block)?,
            None => (Vec::new(), rest),
        };
        let mut fields = rest.split_whitespace();
        let value = fields.next().filter(|v| v.parse::<f64>().is_ok())?;
        let timestamp = fields.next();
        if timestamp.is_some_and(|time| time.parse::<i64>().is_err()) || fields.next().is_some() {
            return None;
        }
        Some(Self {
            name,
            labels,
            value,
            timestamp,
        })
    }

    /// The sample's line with the labels `extra` after its own. A label of its own
    /// named as one of `extra` is written `exported_<name>`.
    fn line(&self, extra: &[(String, String)]) -> String {
        let mut line = String::from(self.name);
        let mut separator = '{';
        for (name, value) in &self.labels {
            line.push(separator);
            if extra.iter().any(|(added, _)| added == name) {
                line.push_str("exported_");
            }
            line.extend([*name, "=\"", *value, "\""]);
            separator = ',';
        }
        for (name, value) in extra {
            line.push(separator);
            line.extend([name.as_str(), "=\"", escaped(value).as_str(), "\""]);
            separator = ',';
        }
        if separator == ',' {
            line.push('}');
        }
        line.extend([" ", self.value]);
        if let Some(timestamp) = self.timestamp {
            line.extend([" ", timestamp]);
        }
        line
    }
}

/// The labels of a block, from behind its `{`, each by its name and its value as
/// written between the quotes, and what follows the block's `}`. Blanks around a name,
/// a `=` and a `,` are taken, and a `,` after the last label, as the text format
/// allows them and the blanks before the block. None for a block that is not one.
fn labels(block: &str) -> Option<(Vec<(&str, &str)>, &str)> {
    let is_name_char = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let mut labels = Vec::new();
    let mut rest = block.trim_start();
    loop {
        if let Some(after) = rest.strip_prefix('}') {
            return Some((labels, after));
        }
        let (name, after) = rest.split_at(rest.find(|c| !is_name_char(c)).unwrap_or(rest.len()));
        if name.is_empty() || name.starts_with(|c: char| c.is_ascii_digit()) {
            return None;
        }
        let quoted = after.trim_start().strip_prefix('=')?.trim_start();
        let value = quoted.strip_prefix('"')?;
        let value_end = quoted_end(value)?;
        labels.push((name, &value[..value_end]));
        rest = value[value_end + 1..].trim_start();
        match rest.strip_prefix(',') {
            Some(after) => rest = after.trim_start(),
            None if rest.starts_with('}') => {}
            None => return None,
        }
    }
}

/// Where a label's value ends, from behind its opening quote: at the first `"` that no
/// backslash escapes.
fn quoted_end(value: &str) -> Option<usize> {
    let mut escaped = false;
    for (at, c) in value.char_indices() {
        match c {
            _ if escaped => escaped = false,
            '\\' => escaped = true,
            '"' => return Some(at),
            _ => {}
        }
    }
    None
}

/// `value` as a label's value is written: `\`, `"` and a line end escaped.
fn escaped(value: &str) -> String {
    value
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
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

    /// An instance whose `/metrics` answers `body` with `status`: its base URL, and the
    /// requests it has had.
    async fn instance(status: StatusCode, body: &'static str) -> (String, Arc<AtomicUsize>) {
        let scrapes = Arc::new(AtomicUsize::new(0));
        let answer = move |State(scrapes): State<Arc<AtomicUsize>>| async move {
            scrapes.fetch_add(1, Ordering::Relaxed);
            (status, body)
        };
        let app = Router::new()
            .route("/metrics", get(answer))
            .with_state(scrapes.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base_url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        (base_url, scrapes)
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
    /// samples are written once, by that URL.
    #[tokio::test]
    async fn an_instance_is_scraped_once_for_the_dp_ranks_registered_of_it() {
        let (dp, dp_scrapes) = instance(StatusCode::OK, DP2).await;
        let (single, single_scrapes) = instance(StatusCode::OK, ONE_ENGINE).await;
        let workers: Vec<Arc<dyn Worker>> = vec![
            Arc::new(DPAwareWorkerBuilder::new(&dp, 1, 2).build()),
            Arc::new(BasicWorkerBuilder::new(&single).build()),
            Arc::new(DPAwareWorkerBuilder::new(&dp, 0, 2).build()),
        ];
        assert_eq!(workers[0].url(), format!("{dp}@1"));
        let text = scrape(workers).await.unwrap();
        let scrapes = |scrapes: &AtomicUsize| scrapes.load(Ordering::Relaxed);
        assert_eq!((scrapes(&dp_scrapes), scrapes(&single_scrapes)), (1, 1));

        // The instances in the order of their URLs, whatever the order the workers
        // were registered in.
        let (first, second) = match dp < single {
            true => ((&dp, DP2), (&single, ONE_ENGINE)),
            false => ((&single, ONE_ENGINE), (&dp, DP2)),
        };
        let of = |(url, body): (&String, &str), name: &str| -> String {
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
             {}{}",
            of(first, running),
            of(second, running),
            of(first, prompt),
            of(second, prompt),
        );
        assert_eq!(text, want);
        assert_eq!(text.matches(&format!("worker_addr=\"{dp}\"")).count(), 4);
        assert!(!text.contains('@'), "{text}");
    }

    /// An instance that does not answer with its metrics is left out; with none that
    /// does, or no worker at all, the scrape is an error.
    #[tokio::test]
    async fn an_instance_that_fails_is_left_out_unless_every_one_fails() {
        let (up, _) = instance(StatusCode::OK, ONE_ENGINE).await;
        let (down, down_scrapes) = instance(StatusCode::SERVICE_UNAVAILABLE, "starting").await;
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
        // An instance that answers 401 to a request without `key` as its bearer token.
        let keyed = |key: &'static str| async move {
            let answer = move |headers: http::HeaderMap| async move {
                let authorization = headers.get(http::header::AUTHORIZATION);
                let bearer = format!("Bearer {key}");
                match authorization.is_some_and(|value| value.as_bytes() == bearer.as_bytes()) {
                    true => (StatusCode::OK, ONE_ENGINE),
                    false => (StatusCode::UNAUTHORIZED, "no key"),
                }
            };
            let app = Router::new().route("/metrics", get(answer));
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let base_url = format!("http://{}", listener.local_addr().unwrap());
            tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            base_url
        };
        let (with_key, without_key) = (keyed("key-a").await, keyed("key-b").await);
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
        let listen = || async {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let base_url = format!("http://{}", listener.local_addr().unwrap());
            (base_url, listener)
        };
        let mut listeners = [listen().await, listen().await];
        listeners.sort_by(|(a, _), (b, _)| a.cmp(b));
        let [(up, answers), (hung, never_answers)] = listeners;
        let metrics = Router::new().route("/metrics", get(|| async { ONE_ENGINE }));
        tokio::spawn(async move { axum::serve(answers, metrics).await.unwrap() });
        let never = || async {
            tokio::time::sleep(Duration::from_secs(3600)).await;
            StatusCode::OK
        };
        let no_metrics = Router::new().route("/metrics", get(never));
        tokio::spawn(async move { axum::serve(never_answers, no_metrics).await.unwrap() });

        let worker =
            |url: &String| Arc::new(BasicWorkerBuilder::new(url).build()) as Arc<dyn Worker>;
        let started = Instant::now();
        let text = scrape(vec![worker(&hung), worker(&up)]).await.unwrap();
        assert!(started.elapsed() >= Duration::from_secs(5));
        assert_eq!(text.matches(&format!("worker_addr=\"{up}\"")).count(), 1);
        assert!(!text.contains(&hung), "{text}");
    }
}
