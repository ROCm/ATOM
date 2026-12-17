//! vLLM load read: `/metrics` gauges per engine, the LoadMonitor round into
//! `power_of_two`, and `dp_size` discovery from the same `/metrics`.
use super::{tests::metrics_server, *};
use crate::{
    config::BackendType,
    core::{
        backend_profile::DpSizeSource, steps::worker::local::get_dp_info, BasicWorkerBuilder,
        DPAwareWorkerBuilder,
    },
    policies::{LoadBalancingPolicy, PowerOfTwoPolicy, SelectWorkerInfo},
};

/// The DP info of the vLLM server at `url`, as `--backend vllm` discovers it.
async fn vllm_dp_info(url: &str) -> Result<crate::core::steps::worker::local::DpInfo, String> {
    get_dp_info(url, None, None, DpSizeSource::VllmMetrics).await
}

/// Engine 0: 3 running, 1 waiting, KV 0.5. Engine 1: 2 running, 0 waiting, KV 0.25.
/// Each metric stands under its `# TYPE` line, as in what vLLM serves.
const TWO_ENGINES: &str = r#"
# HELP vllm:num_requests_running Number of requests in model execution batches.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="m"} 3.0
vllm:num_requests_running{engine="1",model_name="m"} 2.0
# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{engine="0",model_name="m"} 1.0
vllm:num_requests_waiting{engine="1",model_name="m"} 0.0
# TYPE vllm:num_requests_waiting_by_reason gauge
vllm:num_requests_waiting_by_reason{engine="0",model_name="m",reason="capacity"} 7.0
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{engine="0",model_name="m"} 0.5
vllm:kv_cache_usage_perc{engine="1",model_name="m"} 0.25
# TYPE vllm:prompt_tokens_total counter
vllm:prompt_tokens_total{engine="0",model_name="m"} 1234.0
# TYPE vllm:engine_sleep_state gauge
vllm:engine_sleep_state{engine="0",model_name="m",sleep_state="awake"} 1.0
vllm:engine_sleep_state{engine="1",model_name="m",sleep_state="awake"} 1.0
"#;

/// A DP2 vLLM with `--api-server-count` 2 (its default for DP2) before any request,
/// as served on MI355X by vLLM 0.32: the load gauges have no sample yet, while
/// `vllm:engine_sleep_state` lists every engine.
const DP2_BEFORE_ANY_REQUEST: &str = r#"
# HELP vllm:num_requests_running Multiprocess metric
# TYPE vllm:num_requests_running gauge
# HELP vllm:num_requests_waiting Multiprocess metric
# TYPE vllm:num_requests_waiting gauge
# HELP vllm:kv_cache_usage_perc Multiprocess metric
# TYPE vllm:kv_cache_usage_perc gauge
# HELP vllm:engine_sleep_state Multiprocess metric
# TYPE vllm:engine_sleep_state gauge
vllm:engine_sleep_state{engine="0",model_name="m",sleep_state="awake"} 1.0
vllm:engine_sleep_state{engine="1",model_name="m",sleep_state="awake"} 1.0
vllm:engine_sleep_state{engine="0",model_name="m",sleep_state="discard_all"} 0.0
vllm:engine_sleep_state{engine="1",model_name="m",sleep_state="discard_all"} 0.0
# HELP vllm:prompt_tokens_total Multiprocess metric
# TYPE vllm:prompt_tokens_total counter
vllm:prompt_tokens_total{engine="0",model_name="m"} 0.0
vllm:prompt_tokens_total{engine="1",model_name="m"} 0.0
"#;

/// The same server after one request reached engine 0 only: only engine 0 has gauges.
const DP2_AFTER_ENGINE_0_SERVED: &str = r#"
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="m"} 0.0
# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{engine="0",model_name="m"} 0.0
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{engine="0",model_name="m"} 0.0
# TYPE vllm:engine_sleep_state gauge
vllm:engine_sleep_state{engine="0",model_name="m",sleep_state="awake"} 1.0
vllm:engine_sleep_state{engine="1",model_name="m",sleep_state="awake"} 1.0
"#;

/// A decode server after requests ended in an error, as vLLM wrote it, trimmed to
/// engine 0: the queue time histogram has a negative sum, which the parser refuses.
/// The engine holds 2 running and 1 waiting requests, KV 0.25.
const NEGATIVE_QUEUE_TIME_SUM: &str = r#"
# HELP vllm:request_queue_time_seconds Histogram of time spent in WAITING phase for request.
# TYPE vllm:request_queue_time_seconds histogram
vllm:request_queue_time_seconds_sum{engine="0",model_name="m"} -54196558.86587797
vllm:request_queue_time_seconds_bucket{engine="0",le="0.3",model_name="m"} 28.0
vllm:request_queue_time_seconds_bucket{engine="0",le="+Inf",model_name="m"} 6783.0
vllm:request_queue_time_seconds_count{engine="0",model_name="m"} 6783.0
# HELP vllm:num_requests_running Number of requests in model execution batches.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="m"} 2.0
# HELP vllm:num_requests_waiting Number of requests waiting to be processed.
# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{engine="0",model_name="m"} 1.0
# TYPE vllm:engine_sleep_state gauge
vllm:engine_sleep_state{engine="0",model_name="m",sleep_state="awake"} 1.0
# HELP vllm:kv_cache_usage_perc KV-cache usage. 1 means 100 percent usage.
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{engine="0",model_name="m"} 0.25
"#;

async fn loads_by_url(workers: &[Arc<dyn Worker>]) -> (WorkerLoadsResult, HashMap<String, isize>) {
    let registry = WorkerRegistry::new();
    for worker in workers {
        registry.register(Arc::clone(worker));
    }
    let result = WorkerManager::get_all_worker_loads(
        &registry,
        &reqwest::Client::new(),
        BackendType::Vllm.into(),
    )
    .await;
    let loads = result
        .loads
        .iter()
        .map(|info| (info.worker.clone(), info.load))
        .collect();
    (result, loads)
}

#[test]
fn parse_reads_three_gauges_per_engine() {
    let engines = parse_vllm_engine_loads(TWO_ENGINES).unwrap();
    assert_eq!(engines.len(), 2);
    assert_eq!(engines["0"], [Some(3.0), Some(1.0), Some(0.5)]);
    assert_eq!(engines["1"], [Some(2.0), Some(0.0), Some(0.25)]);
}

#[tokio::test]
async fn engine_split_gives_each_rank_its_engine_and_a_rankless_worker_every_engine() {
    let dp = metrics_server(TWO_ENGINES).await;
    // A full cache caps the KV tie-break at 999.
    let single = metrics_server(
        "# TYPE vllm:num_requests_running gauge\n\
         vllm:num_requests_running{engine=\"0\",model_name=\"m\"} 0.0\n\
         # TYPE vllm:num_requests_waiting gauge\n\
         vllm:num_requests_waiting{engine=\"0\",model_name=\"m\"} 2.0\n\
         # TYPE vllm:kv_cache_usage_perc gauge\n\
         vllm:kv_cache_usage_perc{engine=\"0\",model_name=\"m\"} 1.0\n",
    )
    .await;
    let workers: Vec<Arc<dyn Worker>> = vec![
        Arc::new(DPAwareWorkerBuilder::new(&dp, 0, 2).build()),
        Arc::new(DPAwareWorkerBuilder::new(&dp, 1, 2).build()),
        Arc::new(BasicWorkerBuilder::new(&single).build()),
        Arc::new(BasicWorkerBuilder::new(&dp).build()),
    ];
    let (result, loads) = loads_by_url(&workers).await;
    let load = |index: usize| loads[workers[index].url()];
    // Rankless on two engines: 6 requests, KV mean 0.375.
    assert_eq!(
        (load(0), load(1), load(2), load(3)),
        (4500, 2250, 2999, 6375)
    );
    assert_eq!((result.successful, result.failed), (4, 0));
}

#[tokio::test]
async fn dp_discovery_takes_one_range_of_engines_from_its_first_rank() {
    let two = metrics_server(TWO_ENGINES).await;
    let info = vllm_dp_info(&two).await.unwrap();
    assert_eq!((info.first_rank, info.dp_size), (0, 2));

    // The API server of a later node: its engines are the deployment's ranks 2 and 3.
    let shifted = metrics_server(
        "vllm:engine_sleep_state{engine=\"2\",model_name=\"m\",sleep_state=\"awake\"} 1.0\n\
         vllm:engine_sleep_state{engine=\"3\",model_name=\"m\",sleep_state=\"awake\"} 1.0\n",
    )
    .await;
    let info = vllm_dp_info(&shifted).await.unwrap();
    assert_eq!((info.first_rank, info.dp_size), (2, 2));

    // Ranks with a gap, and labels that are no rank as vLLM writes one.
    for engines in [
        ["0", "2"],
        ["9", "11"],
        ["1", "x"],
        ["1", "02"],
        ["-1", "0"],
    ] {
        let body: String = engines
            .iter()
            .map(|engine| {
                format!(
                    "vllm:engine_sleep_state{{engine=\"{engine}\",model_name=\"m\",sleep_state=\"awake\"}} 1.0\n"
                )
            })
            .collect();
        let gap = metrics_server(Box::leak(body.into_boxed_str())).await;
        let err = vllm_dp_info(&gap).await.unwrap_err();
        assert!(err.contains("not one range of ranks"), "{engines:?}: {err}");
    }
}

/// A worker of a later node's API server reads the load of the engine its rank names.
#[tokio::test]
async fn a_rank_of_a_later_nodes_api_server_reads_its_engines_load() {
    const ENGINES_2_AND_3: &str = r#"
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="2",model_name="m"} 3.0
vllm:num_requests_running{engine="3",model_name="m"} 2.0
# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{engine="2",model_name="m"} 1.0
vllm:num_requests_waiting{engine="3",model_name="m"} 0.0
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{engine="2",model_name="m"} 0.5
vllm:kv_cache_usage_perc{engine="3",model_name="m"} 0.25
"#;
    let server = metrics_server(ENGINES_2_AND_3).await;
    let group: Vec<Arc<dyn Worker>> = (2..4)
        .map(|rank| {
            let worker = DPAwareWorkerBuilder::new(&server, rank, 2).first_rank(2);
            Arc::new(worker.build()) as Arc<dyn Worker>
        })
        .collect();
    let client = reqwest::Client::new();
    let loads = fetch_base_loads(&client, &server, &group, LoadSource::VllmMetrics)
        .await
        .unwrap();
    assert_eq!(loads[&format!("{server}@2")], 4500);
    assert_eq!(loads[&format!("{server}@3")], 2250);
}

#[tokio::test]
async fn dp_discovery_counts_engines_before_any_request() {
    let idle = metrics_server(DP2_BEFORE_ANY_REQUEST).await;
    assert_eq!(vllm_dp_info(&idle).await.unwrap().dp_size, 2);
}

#[tokio::test]
async fn dp_discovery_counts_an_engine_that_has_served_no_request() {
    let partial = metrics_server(DP2_AFTER_ENGINE_0_SERVED).await;
    assert_eq!(vllm_dp_info(&partial).await.unwrap().dp_size, 2);
}

#[tokio::test]
async fn dp_discovery_tells_why_the_parser_rejects_the_engines() {
    // The same engine twice.
    let twice = metrics_server(
        "# TYPE vllm:engine_sleep_state gauge\n\
         vllm:engine_sleep_state{engine=\"0\",model_name=\"m\",sleep_state=\"awake\"} 1.0\n\
         vllm:engine_sleep_state{engine=\"0\",model_name=\"m\",sleep_state=\"awake\"} 1.0\n",
    )
    .await;
    let err = vllm_dp_info(&twice).await.unwrap_err();
    let reason = format!(
        "Cannot parse vllm:engine_sleep_state at {twice}/metrics: Found two metrics with the same labelset"
    );
    assert!(err.ends_with(&reason), "{err}");
}

#[tokio::test]
async fn a_histogram_with_a_negative_sum_costs_neither_the_load_nor_the_dp_size() {
    let server = metrics_server(NEGATIVE_QUEUE_TIME_SUM).await;
    let worker: Arc<dyn Worker> = Arc::new(DPAwareWorkerBuilder::new(&server, 0, 1).build());
    let (result, loads) = loads_by_url(std::slice::from_ref(&worker)).await;
    assert_eq!(loads[worker.url()], 3250);
    assert_eq!((result.successful, result.failed), (1, 0));
    assert_eq!(vllm_dp_info(&server).await.unwrap().dp_size, 1);
}

#[tokio::test]
async fn failed_read_drops_the_stale_value_and_falls_back_to_request_counts() {
    let up = metrics_server(TWO_ENGINES).await;
    let no_kv = metrics_server(
        "# TYPE vllm:num_requests_running gauge\n\
         vllm:num_requests_running{engine=\"0\",model_name=\"m\"} 0.0\n\
         # TYPE vllm:num_requests_waiting gauge\n\
         vllm:num_requests_waiting{engine=\"0\",model_name=\"m\"} 0.0\n",
    )
    .await;
    let workers: Vec<Arc<dyn Worker>> = vec![
        Arc::new(BasicWorkerBuilder::new(&up).build()),
        Arc::new(BasicWorkerBuilder::new("http://127.0.0.1:1").build()),
        Arc::new(BasicWorkerBuilder::new(&no_kv).build()),
    ];
    let (up, down, partial) = (&workers[0], &workers[1], &workers[2]);
    // By the stale cache the down worker is lighter; by router-local counts it is not.
    let policy = PowerOfTwoPolicy::new();
    let stale = HashMap::from([(up.url().to_string(), 9000), (down.url().to_string(), 0)]);
    policy.update_loads(&SampledLoads::new(stale, Some(1000)));
    for _ in 0..3 {
        down.increment_load();
    }

    let (result, loads) = loads_by_url(&workers).await;
    assert_eq!((loads[down.url()], loads[partial.url()]), (-1, -1));
    policy.update_loads(&SampledLoads::new(
        cacheable_loads(&result.loads),
        Some(1000),
    ));

    let pair = [Arc::clone(up), Arc::clone(down)];
    let (selected, decision) = policy
        .select_with_decision(&pair, &SelectWorkerInfo::default())
        .await;
    assert_eq!(selected, Some(0));
    assert_eq!(decision.branch, "request_load");
}
