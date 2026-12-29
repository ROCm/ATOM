//! Worker Management Module
//!
//! Provides worker lifecycle operations and fan-out request utilities.

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    sync::Arc,
    time::Duration,
};

use futures::{
    future,
    stream::{self, StreamExt},
};
use serde_json::Value;
use tokio::{
    sync::{watch, Mutex},
    task::JoinHandle,
};
use tracing::{debug, info, warn};

use crate::{
    core::{
        backend_profile::{BackendProfile, LoadSource, VLLM_REQUEST_UNIT},
        ConnectionMode, Worker, WorkerRegistry, WorkerType,
    },
    observability::metrics::prometheus_text::PrometheusText,
    policies::{PolicyRegistry, SampledLoads},
    protocols::worker_spec::{FlushCacheResult, WorkerLoadInfo, WorkerLoadsResult},
};

const REQUEST_TIMEOUT: Duration = Duration::from_secs(5);
/// The requests of one fan-out that are under way at a time.
pub(crate) const MAX_CONCURRENT: usize = 32;

/// Result of a fan-out request to a single instance
struct WorkerResponse {
    url: String,
    result: Result<reqwest::Response, reqwest::Error>,
}

/// The instances behind `workers`, in the order of their base URLs, each once with the
/// API key of the first of its workers: the DP ranks of an instance (`url@rank`) are
/// workers of one server, which is reached at its base URL.
pub(crate) fn instances(workers: &[Arc<dyn Worker>]) -> Vec<(String, Option<String>)> {
    let mut instances = BTreeMap::new();
    for worker in workers {
        instances
            .entry(worker.base_url())
            .or_insert_with(|| worker.api_key());
    }
    instances
        .into_iter()
        .map(|(base_url, api_key)| (base_url.to_string(), api_key.clone()))
        .collect()
}

/// Fan out requests to instances in parallel
async fn fan_out(
    instances: &[(String, Option<String>)],
    client: &reqwest::Client,
    endpoint: &str,
    method: reqwest::Method,
) -> Vec<WorkerResponse> {
    let futures: Vec<_> = instances
        .iter()
        .map(|(url, api_key)| {
            let client = client.clone();
            let url = url.clone();
            let full_url = format!("{}/{}", url, endpoint);
            let api_key = api_key.clone();
            let method = method.clone();

            async move {
                let mut req = client.request(method, &full_url).timeout(REQUEST_TIMEOUT);
                if let Some(key) = api_key {
                    req = req.bearer_auth(key);
                }
                WorkerResponse {
                    url,
                    result: req.send().await,
                }
            }
        })
        .collect();

    stream::iter(futures)
        .buffer_unordered(MAX_CONCURRENT)
        .collect()
        .await
}

pub struct WorkerManager;

impl WorkerManager {
    pub fn get_worker_urls(registry: &Arc<WorkerRegistry>) -> Vec<String> {
        registry
            .get_all()
            .iter()
            .map(|w| w.url().to_string())
            .collect()
    }

    pub async fn flush_cache_all(
        worker_registry: &WorkerRegistry,
        client: &reqwest::Client,
    ) -> FlushCacheResult {
        let workers = worker_registry.get_all();
        let total_workers = workers.len();

        let http_workers: Vec<_> = workers
            .into_iter()
            .filter(|w| matches!(w.connection_mode(), ConnectionMode::Http))
            .collect();

        if http_workers.is_empty() {
            return FlushCacheResult {
                successful: vec![],
                failed: vec![],
                total_workers,
                http_workers: 0,
                message: "No HTTP workers available for cache flush".to_string(),
            };
        }

        info!(
            "Flushing cache on {} HTTP workers (out of {} total)",
            http_workers.len(),
            total_workers
        );

        // One flush an instance, at its own address: `successful` and `failed` name
        // instances.
        let targets = instances(&http_workers);
        let responses = fan_out(&targets, client, "flush_cache", reqwest::Method::POST).await;

        let mut successful = Vec::new();
        let mut failed = Vec::new();

        for resp in responses {
            match resp.result {
                Ok(r) if r.status().is_success() => successful.push(resp.url),
                Ok(r) => failed.push((resp.url, format!("HTTP {}", r.status()))),
                Err(e) => failed.push((resp.url, e.to_string())),
            }
        }

        let message = if failed.is_empty() {
            format!(
                "Successfully flushed cache on all {} HTTP workers",
                successful.len()
            )
        } else {
            format!(
                "Cache flush: {} succeeded, {} failed",
                successful.len(),
                failed.len()
            )
        };

        info!("{}", message);

        FlushCacheResult {
            successful,
            failed,
            total_workers,
            http_workers: http_workers.len(),
            message,
        }
    }

    /// Every worker's load, `-1` for a worker without one. A `/metrics` body the parser
    /// rejects is logged at debug level here: the load monitor, which reads on every
    /// tick, is the one that warns of it.
    pub async fn get_all_worker_loads(
        worker_registry: &WorkerRegistry,
        client: &reqwest::Client,
        profile: BackendProfile,
    ) -> WorkerLoadsResult {
        let (result, bodies) = Self::read_worker_loads(worker_registry, client, profile).await;
        for (base, verdict) in bodies {
            if let Err(reason) = verdict {
                debug!(worker = %base, error = %reason, "Cannot parse the worker's load gauges");
            }
        }
        result
    }

    /// [`Self::get_all_worker_loads`], with what each read said of an instance's body.
    pub(crate) async fn read_worker_loads(
        worker_registry: &WorkerRegistry,
        client: &reqwest::Client,
        profile: BackendProfile,
    ) -> (WorkerLoadsResult, Vec<BodyVerdict>) {
        let workers = worker_registry.get_all();
        let total_workers = workers.len();

        let mut groups: HashMap<String, Vec<Arc<dyn Worker>>> = HashMap::new();
        let mut non_http = Vec::new();
        for worker in workers {
            if matches!(worker.connection_mode(), ConnectionMode::Http) {
                groups
                    .entry(worker.base_url().to_string())
                    .or_default()
                    .push(worker);
            } else {
                non_http.push(worker);
            }
        }

        let mut loads = Vec::with_capacity(total_workers);
        for worker in non_http {
            loads.push(worker_load_info(&worker, -1));
        }

        let group_loads = future::join_all(groups.into_iter().map(|(base, group)| {
            let client = client.clone();
            async move {
                let fetched = fetch_base_loads(&client, &base, &group, profile.load).await;
                (base, group, fetched)
            }
        }))
        .await;
        let mut bodies = Vec::new();
        for (base, group, fetched) in group_loads {
            let fetched = match fetched {
                Ok(fetched) => {
                    if !fetched.is_empty() {
                        bodies.push((base, Ok(())));
                    }
                    fetched
                }
                Err(reason) => {
                    bodies.push((base, Err(reason)));
                    HashMap::new()
                }
            };
            for worker in group {
                let load = fetched.get(worker.url()).copied().unwrap_or(-1);
                loads.push(worker_load_info(&worker, load));
            }
        }

        let successful = loads.iter().filter(|info| info.load >= 0).count();
        let failed = loads.iter().filter(|info| info.load < 0).count();
        let result = WorkerLoadsResult {
            loads,
            total_workers,
            successful,
            failed,
        };
        (result, bodies)
    }
}

/// What a read of an instance's loads said of its `/metrics` body, by the instance's
/// base URL: `Ok` when a worker of it has a load, `Err` with the parser's reason when
/// the parser rejects the metrics read of it. An instance with neither did not answer
/// or exports no load.
pub(crate) type BodyVerdict = (String, Result<(), String>);

/// The instances whose `/metrics` the parser rejected at their last read. An engine
/// exports what the parser rejects for as long as it runs: the rejection is told when
/// it starts and when it ends, not on every tick it lasts.
#[derive(Default)]
struct RejectedBodies(HashSet<String>);

impl RejectedBodies {
    /// Notes whether the parser rejects `base`'s body now. `true` when that differs
    /// from its read before, a first rejection included.
    fn note(&mut self, base: &str, rejected: bool) -> bool {
        if rejected {
            self.0.insert(base.to_string())
        } else {
            self.0.remove(base)
        }
    }

    /// Logs a tick's verdicts: a rejection as a warning when it starts, with the
    /// worker and the parser's reason, and at debug level while it lasts.
    fn log(&mut self, bodies: &[BodyVerdict]) {
        for (base, verdict) in bodies {
            let changed = self.note(base, verdict.is_err());
            match verdict {
                Err(reason) if changed => warn!(
                    worker = %base,
                    error = %reason,
                    "Cannot parse the worker's load gauges: it has no sampled load, and power_of_two compares the router's own request counts for it. Logged at debug level while it lasts"
                ),
                Err(reason) => {
                    debug!(worker = %base, error = %reason, "Cannot parse the worker's load gauges")
                }
                Ok(()) if changed => {
                    info!(worker = %base, "The worker's load gauges are parsed again")
                }
                Ok(()) => {}
            }
        }
    }
}

fn worker_load_info(worker: &Arc<dyn Worker>, load: isize) -> WorkerLoadInfo {
    let worker_type = match worker.worker_type() {
        WorkerType::Regular => None,
        worker_type => Some(worker_type.as_str().to_string()),
    };
    WorkerLoadInfo {
        worker: worker.url().to_string(),
        worker_type,
        load,
    }
}

/// One request per instance. A failed fetch leaves every worker in the group
/// out of the map, which [`WorkerManager::get_all_worker_loads`] reports as `-1`.
/// `Err` is why the parser rejects the metrics read of the instance's `/metrics`:
/// none of its workers has a load then either.
async fn fetch_base_loads(
    client: &reqwest::Client,
    base: &str,
    group: &[Arc<dyn Worker>],
    source: LoadSource,
) -> Result<HashMap<String, isize>, String> {
    let api_key = group.first().and_then(|worker| worker.api_key().clone());
    if source == LoadSource::AtomMetrics {
        let Some(body) = get_text(client, &format!("{base}/metrics"), api_key.as_deref()).await
        else {
            return Ok(HashMap::new());
        };
        let ranks = parse_atom_rank_loads(&body)?;
        return Ok(group
            .iter()
            .filter_map(|worker| {
                let load = atom_load(&ranks, worker.dp_rank())?;
                Some((worker.url().to_string(), load))
            })
            .collect());
    }
    if source == LoadSource::VllmMetrics {
        let Some(body) = get_text(client, &format!("{base}/metrics"), api_key.as_deref()).await
        else {
            return Ok(HashMap::new());
        };
        let engines = parse_vllm_engine_loads(&body)?;
        return Ok(group
            .iter()
            .filter_map(|worker| {
                let load = vllm_load(&engines, worker.dp_rank())?;
                Some((worker.url().to_string(), load))
            })
            .collect());
    }

    let mut loads = HashMap::new();
    let body = match get_text(client, &format!("{base}/get_load"), api_key.as_deref()).await {
        Some(body) => body,
        None => return Ok(loads),
    };
    let Ok(json) = serde_json::from_str::<Value>(&body) else {
        return Ok(loads);
    };
    let Some(total) = sum_num_tokens(&json) else {
        return Ok(loads);
    };
    for worker in group {
        // An instance total is not a per-rank load. DP ranks stay absent so
        // power_of_two falls back to its local request count.
        if worker.dp_rank().is_none() {
            loads.insert(worker.url().to_string(), total);
        }
    }
    Ok(loads)
}

pub(crate) async fn get_text(
    client: &reqwest::Client,
    url: &str,
    api_key: Option<&str>,
) -> Option<String> {
    let mut req = client.get(url).timeout(REQUEST_TIMEOUT);
    if let Some(key) = api_key {
        req = req.bearer_auth(key);
    }
    let response = req.send().await.ok()?;
    if !response.status().is_success() {
        return None;
    }
    response.text().await.ok()
}

fn sum_num_tokens(json: &Value) -> Option<isize> {
    let entries = json.as_array()?;
    Some(
        entries
            .iter()
            .filter_map(|entry| entry.get("num_tokens").and_then(|value| value.as_i64()))
            .sum::<i64>() as isize,
    )
}

/// What the DP ranks' schedulers of one ATOM instance hold, from its
/// `atom:scheduler_requests{dp_rank, engine_role, state}`.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct AtomRankLoads {
    /// The requests of each rank, by `dp_rank`, every state summed.
    ranks: HashMap<usize, f64>,
    /// The ranks whose `engine_role` is `decode`: those of an instance that prefills and
    /// decodes on ranks of its own.
    decode: HashSet<usize>,
}

/// ATOM's per-rank scheduler gauge, the one metric read of its `/metrics`.
const ATOM_SCHEDULER_REQUESTS: &str = "atom:scheduler_requests";

/// The requests each DP rank's scheduler holds. A body without the gauge gives no rank;
/// `Err` is why the parser rejects the gauge's lines.
///
/// `atom:dp_inflight_requests` is not read: it is the engine's own bookkeeping for
/// balancing its DP ranks. The engine charges it for each request it places on a rank,
/// a router's explicit rank included, but only while that balancing tracks load: under
/// `--dp-load-balance round_robin` every rank exports 0, as does a single engine.
pub(crate) fn parse_atom_rank_loads(body: &str) -> Result<AtomRankLoads, String> {
    let metrics = PrometheusText::parse(body, &[ATOM_SCHEDULER_REQUESTS])?;
    let mut loads = AtomRankLoads::default();
    for (labels, requests) in metrics.samples(ATOM_SCHEDULER_REQUESTS) {
        let Some(rank) = labels.get("dp_rank").and_then(|rank| rank.parse().ok()) else {
            continue;
        };
        // Summed over every state the gauge exports, `waiting_kv` too. The engine takes
        // the requests parked for remote KV out of `waiting` and exports them as
        // `waiting_kv` (atom/model_engine/engine_utility.py). One parked on a decode
        // rank for its KV is that rank's to run: left out, a burst would pile onto one
        // decode rank.
        *loads.ranks.entry(rank).or_default() += requests;
        if labels.get("engine_role") == Some("decode") {
            loads.decode.insert(rank);
        }
    }
    Ok(loads)
}

/// The requests of DP rank `rank`, or of the instance for a worker without one. A rank
/// the gauge has no sample of, or no rank at all, gives no load.
///
/// The instance's requests are its decode ranks' where it has any, else every rank's.
/// An instance that prefills and decodes on ranks of its own holds a request twice
/// while it is prefilled: running on a prefill rank and parked for its KV on a decode
/// rank. Its decode ranks hold every request from admission to its end, so they alone
/// count it once, as the engine's own aggregate reads them
/// (`LLMEngine`'s metrics snapshot in atom/model_engine/llm_engine.py).
///
/// On such an instance a worker with a rank reads the instance's requests too. Its
/// ranks are the prefill and the decode half of one replica (`--enable-rapidserve`),
/// `dp_rank` 0 and 1 of the gauge, and not DP ranks: `/server_info` reports the DP size
/// the engine was started with, 1 unless set, so a `--dp-aware` router's worker there
/// is `url@0`. Rank 0 alone holds a request only until it is prefilled.
fn atom_load(loads: &AtomRankLoads, rank: Option<usize>) -> Option<isize> {
    let rank = rank.filter(|_| loads.decode.is_empty());
    let requests = match rank {
        Some(rank) => *loads.ranks.get(&rank)?,
        None if loads.ranks.is_empty() => return None,
        None => {
            let counted = |rank: &usize| loads.decode.is_empty() || loads.decode.contains(rank);
            let of_counted = loads.ranks.iter().filter(|(rank, _)| counted(rank));
            of_counted.map(|(_, requests)| requests).sum()
        }
    };
    Some(requests as isize)
}

/// vLLM's per-engine gauges, the metrics read of its `/metrics` for a load, in the
/// order [`parse_vllm_engine_loads`] stores them.
const VLLM_GAUGES: [&str; 3] = [
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:kv_cache_usage_perc",
];

/// Running, waiting and KV usage (a 0-1 fraction) per `engine` label. A gauge the
/// body lacks for an engine stays `None`; `Err` is why the parser rejects the gauges'
/// lines.
pub(crate) fn parse_vllm_engine_loads(
    body: &str,
) -> Result<HashMap<String, [Option<f64>; 3]>, String> {
    let metrics = PrometheusText::parse(body, &VLLM_GAUGES)?;
    let mut engines: HashMap<String, [Option<f64>; 3]> = HashMap::new();
    for (index, name) in VLLM_GAUGES.into_iter().enumerate() {
        for (labels, value) in metrics.samples(name) {
            if let Some(engine) = labels.get("engine") {
                engines.entry(engine.to_string()).or_default()[index] = Some(value);
            }
        }
    }
    Ok(engines)
}

/// `1000 * (running + waiting)` plus the KV per-mille as a tie-break, over engine
/// `rank`, or over every engine (requests summed, KV averaged) without one. Any
/// gauge missing on an engine it reads, or no engine at all, gives no load.
///
/// Why 1000: the load is one `isize` because `PowerOfTwoPolicy` compares one
/// cached value per worker, so two keys are packed into it. The request count
/// decides first and KV usage only breaks a tie: KV is in per-mille (0.1% steps)
/// and capped at 999, so one request (1000) outweighs any KV usage and a full
/// cache never reads as one more request. The scale is fixed, not a tuning knob.
fn vllm_load(engines: &HashMap<String, [Option<f64>; 3]>, rank: Option<usize>) -> Option<isize> {
    let rank = rank.map(|rank| rank.to_string());
    let (mut requests, mut kv, mut count) = (0.0, 0.0, 0usize);
    for (engine, gauges) in engines {
        if rank.as_deref().is_some_and(|rank| rank != *engine) {
            continue;
        }
        let [Some(running), Some(waiting), Some(usage)] = *gauges else {
            return None;
        };
        requests += running + waiting;
        kv += usage;
        count += 1;
    }
    if count == 0 {
        return None;
    }
    let kv_per_mille = ((1000.0 * kv / count as f64).floor() as isize).min(999);
    Some(VLLM_REQUEST_UNIT * requests as isize + kv_per_mille)
}

/// Whether `now` differs from `*last`, which it then becomes. The monitor says that no
/// worker gives a load when that starts and when it ends, not on every tick it lasts.
fn changed(last: &mut bool, now: bool) -> bool {
    std::mem::replace(last, now) != now
}

/// Loads `power_of_two` may compare. Failures stay out so a cached `-1` cannot
/// look like a real load.
pub(crate) fn cacheable_loads(loads: &[WorkerLoadInfo]) -> HashMap<String, isize> {
    loads
        .iter()
        .filter(|info| info.load >= 0)
        .map(|info| (info.worker.clone(), info.load))
        .collect()
}

/// What the monitor keeps from one round to the next, for its log.
#[derive(Default)]
struct MonitorState {
    rejected: RejectedBodies,
    /// Whether the last fetch gave no load.
    no_loads: bool,
}

/// Load monitoring service that periodically fetches worker loads
pub struct LoadMonitor {
    worker_registry: Arc<WorkerRegistry>,
    policy_registry: Arc<PolicyRegistry>,
    client: reqwest::Client,
    profile: BackendProfile,
    interval: Duration,
    tx: watch::Sender<HashMap<String, isize>>,
    rx: watch::Receiver<HashMap<String, isize>>,
    monitor_handle: Arc<Mutex<Option<JoinHandle<()>>>>,
}

impl LoadMonitor {
    pub fn new(
        worker_registry: Arc<WorkerRegistry>,
        policy_registry: Arc<PolicyRegistry>,
        client: reqwest::Client,
        profile: impl Into<BackendProfile>,
        interval_secs: u64,
    ) -> Self {
        let (tx, rx) = watch::channel(HashMap::new());

        Self {
            worker_registry,
            policy_registry,
            client,
            profile: profile.into(),
            interval: Duration::from_secs(interval_secs),
            tx,
            rx,
            monitor_handle: Arc::new(Mutex::new(None)),
        }
    }

    pub async fn start(&self) {
        let mut handle_guard = self.monitor_handle.lock().await;
        if handle_guard.is_some() {
            debug!("Load monitoring already running");
            return;
        }

        info!(
            "Starting load monitoring with interval: {:?}",
            self.interval
        );

        let worker_registry = Arc::clone(&self.worker_registry);
        let policy_registry = Arc::clone(&self.policy_registry);
        let client = self.client.clone();
        let profile = self.profile;
        let interval = self.interval;
        let tx = self.tx.clone();

        let handle = tokio::spawn(async move {
            Self::monitor_loop(
                worker_registry,
                policy_registry,
                client,
                profile,
                interval,
                tx,
            )
            .await;
        });

        *handle_guard = Some(handle);
    }

    pub async fn stop(&self) {
        let mut handle_guard = self.monitor_handle.lock().await;
        if let Some(handle) = handle_guard.take() {
            info!("Stopping load monitoring");
            handle.abort();
            let _ = handle.await; // Wait for task to finish
        }
    }

    pub fn subscribe(&self) -> watch::Receiver<HashMap<String, isize>> {
        self.rx.clone()
    }

    async fn monitor_loop(
        worker_registry: Arc<WorkerRegistry>,
        policy_registry: Arc<PolicyRegistry>,
        client: reqwest::Client,
        profile: BackendProfile,
        interval: Duration,
        tx: watch::Sender<HashMap<String, isize>>,
    ) {
        let mut interval_timer = tokio::time::interval(interval);
        let mut state = MonitorState::default();

        loop {
            interval_timer.tick().await;
            if let Some(loads) = Self::monitor_round(
                &worker_registry,
                &policy_registry,
                &client,
                profile,
                &mut state,
            )
            .await
            {
                let _ = tx.send(loads);
            }
        }
    }

    /// One read of every worker's load, published to the `power_of_two` policies with
    /// the profile's request unit. `None` when no policy reads loads.
    async fn monitor_round(
        worker_registry: &WorkerRegistry,
        policy_registry: &PolicyRegistry,
        client: &reqwest::Client,
        profile: BackendProfile,
        state: &mut MonitorState,
    ) -> Option<HashMap<String, isize>> {
        let MonitorState { rejected, no_loads } = state;
        let power_of_two_policies = policy_registry.get_all_power_of_two_policies();

        if power_of_two_policies.is_empty() {
            debug!("No PowerOfTwo policies found, skipping load fetch");
            return None;
        }

        let (result, bodies) =
            WorkerManager::read_worker_loads(worker_registry, client, profile).await;
        rejected.log(&bodies);
        let loads = cacheable_loads(&result.loads);

        // An empty map is published too: loads from an earlier tick are stale, and
        // power_of_two falls back to its local request count without them. A fleet
        // without a sampled load has none on any tick: gRPC workers, which are not
        // read, or engines without the gauge.
        let news = changed(no_loads, loads.is_empty());
        if *no_loads {
            if news {
                warn!(
                    workers = result.total_workers,
                    "No loads fetched from workers: power_of_two compares the router's own request counts. Logged once, until a worker gives a load"
                );
            }
        } else {
            if news {
                info!("Loads are fetched from workers again");
            }
            debug!(
                "Fetched loads from {} workers, updating {} PowerOfTwo policies",
                loads.len(),
                power_of_two_policies.len()
            );
        }
        let sampled = SampledLoads::new(loads, profile.request_unit);
        for policy in &power_of_two_policies {
            policy.update_loads(&sampled);
        }
        Some(sampled.loads)
    }

    pub async fn is_running(&self) -> bool {
        let handle_guard = self.monitor_handle.lock().await;
        handle_guard.is_some()
    }
}

impl Drop for LoadMonitor {
    fn drop(&mut self) {
        if let Ok(mut handle_guard) = self.monitor_handle.try_lock() {
            if let Some(handle) = handle_guard.take() {
                handle.abort();
            }
        }
    }
}

#[cfg(test)]
mod vllm_load_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{BackendType, PolicyConfig};
    use crate::core::{BasicWorkerBuilder, DPAwareWorkerBuilder};
    use crate::policies::SelectWorkerInfo;
    use crate::protocols::worker_spec::WorkerLoadInfo;

    /// ATOM's `/metrics` of a DP2 engine under `--dp-load-balance round_robin`, as its
    /// exporter writes it, trimmed: rank 0 holds 4 requests and rank 1 holds 9, and the
    /// engine charges none of them to `atom:dp_inflight_requests`.
    const DP2_ROUND_ROBIN: &str = r#"# HELP atom:requests_running Number of requests currently running across data-parallel ranks.
# TYPE atom:requests_running gauge
atom:requests_running 9.0
# HELP atom:requests_waiting Number of requests waiting across data-parallel ranks.
# TYPE atom:requests_waiting gauge
atom:requests_waiting 4.0
# HELP atom:dp_inflight_requests Current in-flight requests charged to each data-parallel rank.
# TYPE atom:dp_inflight_requests gauge
atom:dp_inflight_requests{rank="0"} 0.0
atom:dp_inflight_requests{rank="1"} 0.0
# HELP atom:scheduler_requests Requests by scheduler state; waiting excludes KV waits.
# TYPE atom:scheduler_requests gauge
atom:scheduler_requests{dp_rank="0",engine_role="default",state="running"} 3.0
atom:scheduler_requests{dp_rank="0",engine_role="default",state="waiting"} 1.0
atom:scheduler_requests{dp_rank="0",engine_role="default",state="waiting_kv"} 0.0
atom:scheduler_requests{dp_rank="1",engine_role="default",state="running"} 6.0
atom:scheduler_requests{dp_rank="1",engine_role="default",state="waiting"} 2.0
atom:scheduler_requests{dp_rank="1",engine_role="default",state="waiting_kv"} 1.0
# HELP atom:scheduler_kv_cache_blocks KV block pool by state; used + evictable + vacant = total.
# TYPE atom:scheduler_kv_cache_blocks gauge
atom:scheduler_kv_cache_blocks{dp_rank="0",engine_role="default",state="used"} 10.0
atom:scheduler_kv_cache_blocks{dp_rank="1",engine_role="default",state="used"} 12.0
"#;

    /// One engine: 2 requests running, 3 waiting.
    const ONE_ENGINE: &str = r#"# HELP atom:dp_inflight_requests Current in-flight requests charged to each data-parallel rank.
# TYPE atom:dp_inflight_requests gauge
atom:dp_inflight_requests{rank="0"} 0.0
# HELP atom:scheduler_requests Requests by scheduler state; waiting excludes KV waits.
# TYPE atom:scheduler_requests gauge
atom:scheduler_requests{dp_rank="0",engine_role="default",state="running"} 2.0
atom:scheduler_requests{dp_rank="0",engine_role="default",state="waiting"} 3.0
atom:scheduler_requests{dp_rank="0",engine_role="default",state="waiting_kv"} 0.0
"#;

    /// One `--enable-rapidserve` engine: its prefill half is rank 0 of the gauge and its
    /// decode half rank 1. Of its 7 requests, 3 are being prefilled: running on rank 0
    /// and parked for their KV on rank 1, where the other 4 run.
    const PREFILL_AND_DECODE_HALVES: &str = r#"# HELP atom:scheduler_requests Requests by scheduler state; waiting excludes KV waits.
# TYPE atom:scheduler_requests gauge
atom:scheduler_requests{dp_rank="0",engine_role="prefill",state="running"} 3.0
atom:scheduler_requests{dp_rank="0",engine_role="prefill",state="waiting"} 0.0
atom:scheduler_requests{dp_rank="0",engine_role="prefill",state="waiting_kv"} 0.0
atom:scheduler_requests{dp_rank="1",engine_role="decode",state="running"} 4.0
atom:scheduler_requests{dp_rank="1",engine_role="decode",state="waiting"} 0.0
atom:scheduler_requests{dp_rank="1",engine_role="decode",state="waiting_kv"} 3.0
"#;

    /// An ATOM without the scheduler gauge, an older one, that holds 7 requests by its
    /// other gauges.
    const NO_SCHEDULER_GAUGE: &str = r#"# HELP atom:requests_running Number of requests currently running across data-parallel ranks.
# TYPE atom:requests_running gauge
atom:requests_running 7.0
# HELP atom:dp_inflight_requests Current in-flight requests charged to each data-parallel rank.
# TYPE atom:dp_inflight_requests gauge
atom:dp_inflight_requests{rank="0"} 7.0
"#;

    /// A sample of the gauge whose value is no number, which the parser rejects.
    const NOT_A_NUMBER: &str = r#"# HELP atom:scheduler_requests Requests by scheduler state; waiting excludes KV waits.
# TYPE atom:scheduler_requests gauge
atom:scheduler_requests{dp_rank="0",engine_role="default",state="running"} many
"#;

    #[test]
    fn atom_loads_come_from_the_scheduler_gauge_where_dp_inflight_is_zero() {
        let ranks = parse_atom_rank_loads(DP2_ROUND_ROBIN).unwrap();
        assert_eq!(ranks.ranks, HashMap::from([(0, 4.0), (1, 9.0)]));
        assert!(ranks.decode.is_empty());
        assert_eq!(atom_load(&ranks, Some(0)), Some(4));
        assert_eq!(atom_load(&ranks, Some(1)), Some(9));
        // A worker without a rank reads every rank; a rank the engine lacks reads none.
        assert_eq!(atom_load(&ranks, None), Some(13));
        assert_eq!(atom_load(&ranks, Some(2)), None);
    }

    #[test]
    fn requests_parked_for_their_kv_count_on_their_rank() {
        // A decode instance: rank 0 runs 4 requests and holds 5 more whose KV is still
        // on its way from prefill, which `waiting` does not count.
        let body = r#"# HELP atom:scheduler_requests Requests by scheduler state; waiting excludes KV waits.
# TYPE atom:scheduler_requests gauge
atom:scheduler_requests{dp_rank="0",engine_role="default",state="running"} 4.0
atom:scheduler_requests{dp_rank="0",engine_role="default",state="waiting"} 0.0
atom:scheduler_requests{dp_rank="0",engine_role="default",state="waiting_kv"} 5.0
atom:scheduler_requests{dp_rank="1",engine_role="default",state="running"} 4.0
atom:scheduler_requests{dp_rank="1",engine_role="default",state="waiting"} 0.0
atom:scheduler_requests{dp_rank="1",engine_role="default",state="waiting_kv"} 0.0
"#;
        let ranks = parse_atom_rank_loads(body).unwrap();
        assert_eq!(atom_load(&ranks, Some(0)), Some(9));
        assert_eq!(atom_load(&ranks, Some(1)), Some(4));
    }

    #[test]
    fn an_instance_with_decode_ranks_counts_a_request_once() {
        let ranks = parse_atom_rank_loads(PREFILL_AND_DECODE_HALVES).unwrap();
        assert_eq!(ranks.decode, HashSet::from([1]));
        // A worker without a rank holds the instance's 7, not 10.
        assert_eq!(atom_load(&ranks, None), Some(7));
        // So does a worker with a rank, `url@0` of a DP-aware router: not the 3 of
        // rank 0, the prefill half.
        assert_eq!(atom_load(&ranks, Some(0)), Some(7));
        assert_eq!(atom_load(&ranks, Some(1)), Some(7));
    }

    #[test]
    fn a_body_without_the_scheduler_gauge_gives_no_load() {
        // Neither dp_inflight nor the instance gauges stand in for it. Before its first
        // metrics snapshot an engine exports the gauge without a sample.
        let no_sample = format!(
            "{NO_SCHEDULER_GAUGE}\
             # HELP atom:scheduler_requests Requests by scheduler state; waiting excludes KV waits.\n\
             # TYPE atom:scheduler_requests gauge\n"
        );
        for body in [NO_SCHEDULER_GAUGE, &no_sample, "", "Bad Gateway"] {
            let ranks = parse_atom_rank_loads(body).unwrap();
            assert_eq!(atom_load(&ranks, None), None, "{body}");
            assert_eq!(atom_load(&ranks, Some(0)), None, "{body}");
        }
    }

    /// Serves `body` at `/metrics` only and returns the server's base URL.
    pub(super) async fn metrics_server(body: &'static str) -> String {
        serve("/metrics", body).await
    }

    /// Serves `body` at `path` only and returns the server's base URL.
    async fn serve(path: &'static str, body: &'static str) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let app = axum::Router::new().route(path, axum::routing::get(move || async move { body }));
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        url
    }

    /// One round of the load monitor over two workers at `urls`, for `backend`, then the
    /// worker `power_of_two` picks of the two once `in_flight` requests of this router
    /// are on the first, with the branch it took.
    async fn picked_after_a_round(
        backend: BackendType,
        urls: [String; 2],
        in_flight: usize,
    ) -> (HashMap<String, isize>, usize, &'static str) {
        let workers: Vec<Arc<dyn Worker>> = urls
            .iter()
            .map(|url| Arc::new(BasicWorkerBuilder::new(url).build()) as Arc<dyn Worker>)
            .collect();
        let registry = WorkerRegistry::new();
        for worker in &workers {
            registry.register(Arc::clone(worker));
        }
        let policies = PolicyRegistry::new(PolicyConfig::PowerOfTwo {
            load_check_interval_secs: 10,
        });
        let loads = LoadMonitor::monitor_round(
            &registry,
            &policies,
            &reqwest::Client::new(),
            BackendProfile::of(backend),
            &mut MonitorState::default(),
        )
        .await
        .unwrap();
        for _ in 0..in_flight {
            workers[0].increment_load();
        }
        let (picked, decision) = policies
            .get_default_policy()
            .select_with_decision(&workers, &SelectWorkerInfo::default())
            .await;
        (loads, picked.unwrap(), decision.branch)
    }

    /// What a round of the monitor gives `power_of_two` is the backend's loads with the
    /// backend's request unit: the policy holds a sample to the router's own in-flight
    /// requests for ATOM and vLLM, in each one's unit, and not for SGLang's tokens.
    /// Nothing but the round tells the policy the unit.
    #[tokio::test]
    async fn a_monitor_round_gives_the_policy_each_backends_loads_and_request_unit() {
        // vLLM: 1 request with 25% of the KV cache in use reads 1250, 6 requests with
        // 40% read 6400. Seven of this router's requests on the first read as 7250.
        let light = metrics_server(
            "# TYPE vllm:num_requests_running gauge\n\
             vllm:num_requests_running{engine=\"0\",model_name=\"m\"} 1.0\n\
             # TYPE vllm:num_requests_waiting gauge\n\
             vllm:num_requests_waiting{engine=\"0\",model_name=\"m\"} 0.0\n\
             # TYPE vllm:kv_cache_usage_perc gauge\n\
             vllm:kv_cache_usage_perc{engine=\"0\",model_name=\"m\"} 0.25\n",
        )
        .await;
        let heavy = metrics_server(
            "# TYPE vllm:num_requests_running gauge\n\
             vllm:num_requests_running{engine=\"0\",model_name=\"m\"} 4.0\n\
             # TYPE vllm:num_requests_waiting gauge\n\
             vllm:num_requests_waiting{engine=\"0\",model_name=\"m\"} 2.0\n\
             # TYPE vllm:kv_cache_usage_perc gauge\n\
             vllm:kv_cache_usage_perc{engine=\"0\",model_name=\"m\"} 0.4\n",
        )
        .await;
        let urls = [light.clone(), heavy.clone()];
        let (loads, picked, branch) =
            picked_after_a_round(BackendType::Vllm, urls.clone(), 6).await;
        assert_eq!((loads[&light], loads[&heavy]), (1250, 6400));
        assert_eq!((picked, branch), (0, "token_load"));
        let (_, picked, _) = picked_after_a_round(BackendType::Vllm, urls, 7).await;
        assert_eq!(picked, 1);

        // ATOM: 5 requests against 13, one for each request. Twelve of this router's
        // requests on the first read as 12, fourteen as 14.
        let urls = [
            metrics_server(ONE_ENGINE).await,
            metrics_server(DP2_ROUND_ROBIN).await,
        ];
        let (loads, picked, branch) =
            picked_after_a_round(BackendType::Atom, urls.clone(), 12).await;
        assert_eq!((loads[&urls[0]], loads[&urls[1]]), (5, 13));
        assert_eq!((picked, branch), (0, "token_load"));
        let (_, picked, _) = picked_after_a_round(BackendType::Atom, urls, 14).await;
        assert_eq!(picked, 1);

        // SGLang: 3 tokens against 5. A token count is not held to a request count:
        // the first is picked whatever this router has in flight on it.
        let urls = [
            serve("/get_load", r#"[{"num_tokens": 3}]"#).await,
            serve("/get_load", r#"[{"num_tokens": 5}]"#).await,
        ];
        let (loads, picked, branch) =
            picked_after_a_round(BackendType::Sglang, urls.clone(), 9).await;
        assert_eq!((loads[&urls[0]], loads[&urls[1]]), (3, 5));
        assert_eq!((picked, branch), (0, "token_load"));
    }

    #[tokio::test]
    async fn atom_loads_read_each_rank_of_an_instance_and_every_rank_for_a_worker_without_one() {
        let dp = metrics_server(DP2_ROUND_ROBIN).await;
        let single = metrics_server(ONE_ENGINE).await;
        let no_gauge = metrics_server(NO_SCHEDULER_GAUGE).await;
        let halves = metrics_server(PREFILL_AND_DECODE_HALVES).await;
        let workers: Vec<Arc<dyn Worker>> = vec![
            Arc::new(DPAwareWorkerBuilder::new(&dp, 0, 2).build()),
            Arc::new(DPAwareWorkerBuilder::new(&dp, 1, 2).build()),
            Arc::new(BasicWorkerBuilder::new(&single).build()),
            Arc::new(BasicWorkerBuilder::new(&dp).build()),
            Arc::new(BasicWorkerBuilder::new(&no_gauge).build()),
            Arc::new(BasicWorkerBuilder::new("http://127.0.0.1:1").build()),
            Arc::new(DPAwareWorkerBuilder::new(&halves, 0, 1).build()),
        ];
        let registry = WorkerRegistry::new();
        for worker in &workers {
            registry.register(Arc::clone(worker));
        }

        let result = WorkerManager::get_all_worker_loads(
            &registry,
            &reqwest::Client::new(),
            BackendType::Atom.into(),
        )
        .await;
        let loads: HashMap<&str, isize> = result
            .loads
            .iter()
            .map(|info| (info.worker.as_str(), info.load))
            .collect();
        let load = |index: usize| loads[workers[index].url()];
        // Two ranks of one instance, then workers without a rank on one and on two engines.
        assert_eq!((load(0), load(1), load(2), load(3)), (4, 9, 5, 13));
        // An engine without the gauge and one that does not answer have no load, and
        // power_of_two caches none for them.
        assert_eq!((load(4), load(5)), (-1, -1));
        // The DP-aware worker of an engine with a prefill and a decode half: the
        // engine's requests, not its rank 0's.
        assert_eq!(load(6), 7);
        assert_eq!((result.successful, result.failed), (5, 2));
        assert_eq!(cacheable_loads(&result.loads).len(), 5);
    }

    #[tokio::test]
    async fn a_rejected_body_is_told_by_instance_with_the_parsers_reason() {
        let rejected = metrics_server(NOT_A_NUMBER).await;
        let read = metrics_server(ONE_ENGINE).await;
        let no_gauge = metrics_server(NO_SCHEDULER_GAUGE).await;
        let workers: Vec<Arc<dyn Worker>> = vec![
            Arc::new(DPAwareWorkerBuilder::new(&rejected, 0, 2).build()),
            Arc::new(DPAwareWorkerBuilder::new(&rejected, 1, 2).build()),
            Arc::new(BasicWorkerBuilder::new(&read).build()),
            Arc::new(BasicWorkerBuilder::new(&no_gauge).build()),
            Arc::new(BasicWorkerBuilder::new("http://127.0.0.1:1").build()),
        ];
        let registry = WorkerRegistry::new();
        for worker in &workers {
            registry.register(Arc::clone(worker));
        }

        let (result, mut bodies) = WorkerManager::read_worker_loads(
            &registry,
            &reqwest::Client::new(),
            BackendType::Atom.into(),
        )
        .await;
        // One verdict for the rejected instance, not one for each of its ranks, and
        // none for an instance without the gauge or for one that does not answer.
        let reason = "expected number at column 76 of `atom_scheduler_requests{dp_rank=\"0\",engine_role=\"default\",state=\"running\"} many`";
        let mut want = vec![(rejected, Err(reason.to_string())), (read, Ok(()))];
        bodies.sort();
        want.sort();
        assert_eq!(bodies, want);
        // Neither rank of the rejected instance has a load.
        assert_eq!((result.successful, result.failed), (1, 4));
    }

    #[test]
    fn a_rejection_is_news_when_it_starts_and_when_it_ends() {
        let mut rejected = RejectedBodies::default();
        let (a, b) = ("http://a:8000", "http://b:8000");
        assert!(!rejected.note(a, false));
        // Told once for each instance, not at the reads after.
        assert!(rejected.note(a, true));
        assert!(!rejected.note(a, true));
        assert!(rejected.note(b, true));
        assert!(!rejected.note(a, true));
        // Parsed again, then rejected again.
        assert!(rejected.note(a, false));
        assert!(!rejected.note(a, false));
        assert!(rejected.note(a, true));
        assert!(!rejected.note(b, true));
    }

    #[test]
    fn no_loads_is_told_when_it_starts_and_when_it_ends_not_on_every_tick() {
        // Three ticks without a load, two with loads, one without again.
        let mut no_loads = false;
        let told: Vec<bool> = [true, true, true, false, false, true]
            .into_iter()
            .map(|now| changed(&mut no_loads, now))
            .collect();
        assert_eq!(told, [true, false, false, true, false, true]);
        assert!(no_loads);
    }

    #[test]
    fn cacheable_loads_drops_failures() {
        let loads = vec![
            WorkerLoadInfo {
                worker: "http://ok".to_string(),
                worker_type: None,
                load: 3,
            },
            WorkerLoadInfo {
                worker: "http://down".to_string(),
                worker_type: None,
                load: -1,
            },
        ];
        let cached = cacheable_loads(&loads);
        assert_eq!(cached.get("http://ok"), Some(&3));
        assert!(!cached.contains_key("http://down"));
    }

    /// The instances of a set of workers come in the order of their base URLs, whatever
    /// order the workers are in, each once with the API key of the first of its workers.
    #[test]
    fn instances_are_in_the_order_of_their_urls_each_with_its_first_workers_key() {
        let rank = |rank, key| DPAwareWorkerBuilder::new("http://b", rank, 2).api_key(key);
        let workers: Vec<Arc<dyn Worker>> = vec![
            Arc::new(rank(1, "key-1").build()),
            Arc::new(BasicWorkerBuilder::new("http://a").build()),
            Arc::new(rank(0, "key-0").build()),
        ];
        let want = [
            ("http://a".to_string(), None),
            ("http://b".to_string(), Some("key-1".to_string())),
        ];
        assert_eq!(instances(&workers), want);
    }

    /// The ranks of a DP instance are workers `url@rank` of one server: a flush goes to
    /// the server's own address, once, and to a worker that is no rank as before.
    #[tokio::test]
    async fn a_cache_flush_reaches_each_instance_once_at_its_base_url() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        async fn instance() -> (String, Arc<AtomicUsize>) {
            let flushes = Arc::new(AtomicUsize::new(0));
            let count = flushes.clone();
            let flush = axum::routing::post(move || {
                count.fetch_add(1, Ordering::SeqCst);
                async { "" }
            });
            let app = axum::Router::new().route("/flush_cache", flush);
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            (url, flushes)
        }
        let (dp, dp_flushes) = instance().await;
        let (single, single_flushes) = instance().await;
        let registry = WorkerRegistry::new();
        for rank in 0..2 {
            registry.register(Arc::new(DPAwareWorkerBuilder::new(&dp, rank, 2).build()));
        }
        registry.register(Arc::new(BasicWorkerBuilder::new(&single).build()));

        let mut result = WorkerManager::flush_cache_all(&registry, &reqwest::Client::new()).await;
        result.successful.sort();
        let mut want = vec![dp, single];
        want.sort();
        assert_eq!(result.successful, want);
        assert!(result.failed.is_empty(), "{:?}", result.failed);
        assert_eq!((result.total_workers, result.http_workers), (3, 3));
        assert_eq!(dp_flushes.load(Ordering::SeqCst), 1);
        assert_eq!(single_flushes.load(Ordering::SeqCst), 1);
    }
}
