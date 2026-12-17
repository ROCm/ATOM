//! Data Parallel (DP) information discovery step.

use std::time::Duration;

use async_trait::async_trait;
use once_cell::sync::Lazy;
use reqwest::Client;
use serde::Deserialize;
use tracing::{debug, warn};
use wfaas::{StepExecutor, StepId, StepResult, WorkflowContext, WorkflowError, WorkflowResult};

use super::{
    create_worker::determine_runtime_type,
    discover_metadata::{get_openai_model_id, get_server_info, ServerInfo},
};
use crate::{
    core::{
        backend_profile::DpSizeSource, steps::workflow_data::LocalWorkerWorkflowData,
        worker::RuntimeType, worker_manager::get_text, UNKNOWN_MODEL_ID,
    },
    observability::metrics::prometheus_text::PrometheusText,
    routers::grpc::engine::atom::{server_info_within, AtomClient},
};

static HTTP_CLIENT: Lazy<Client> = Lazy::new(|| {
    Client::builder()
        .timeout(Duration::from_secs(10))
        .build()
        .expect("Failed to create HTTP client")
});

/// DP (Data Parallel) information for a worker.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct DpInfo {
    pub dp_size: usize,
    pub model_id: String,
    /// The first rank the instance serves: its workers are the ranks
    /// `first_rank..first_rank + dp_size`. Above 0 for a vLLM API server that manages
    /// its own node's engines of a deployment over several nodes.
    #[serde(default)]
    pub first_rank: usize,
}

#[derive(Debug, Deserialize)]
struct AtomKvTransferInfo {
    dp_size: Option<usize>,
}

async fn get_atom_dp_size(url: &str, api_key: Option<&str>) -> Result<usize, String> {
    let base_url = url.trim_end_matches('/');
    let endpoint = format!("{}/kv_transfer_info", base_url);
    let mut req = HTTP_CLIENT.get(&endpoint);
    if let Some(key) = api_key {
        req = req.bearer_auth(key);
    }

    let response = req
        .send()
        .await
        .map_err(|e| format!("Failed to connect to {}: {}", endpoint, e))?;

    if !response.status().is_success() {
        return Err(format!(
            "Server returned status {} from {}",
            response.status(),
            endpoint
        ));
    }

    let info = response
        .json::<AtomKvTransferInfo>()
        .await
        .map_err(|e| format!("Failed to parse response from {}: {}", endpoint, e))?;

    info.dp_size
        .ok_or_else(|| format!("No dp_size in response from {}", endpoint))
}

/// The `/server_info` body that an ATOM gRPC worker's GetServerInfo carries, read
/// within its health timeout.
async fn get_atom_grpc_server_info(url: &str, timeout_secs: u64) -> Result<ServerInfo, String> {
    let grpc_url = format!("grpc://{}", super::strip_protocol(url));
    let connect = async {
        AtomClient::connect(&grpc_url)
            .await
            .map_err(|e| format!("Failed to connect to {grpc_url}: {e}"))
    };
    let response = server_info_within(connect, Duration::from_secs(timeout_secs))
        .await
        .map_err(|e| format!("{grpc_url}: {e}"))?;
    serde_json::from_str(&response.server_info_json)
        .map_err(|e| format!("Failed to parse GetServerInfo from {}: {}", grpc_url, e))
}

/// The model id `/server_info` names: its model id, served name or model path's last part.
fn server_info_model_id(info: ServerInfo) -> Option<String> {
    info.model_id
        .filter(|s| !s.is_empty())
        .or(info.served_model_name.filter(|s| !s.is_empty()))
        .or_else(|| {
            info.model_path
                .and_then(|path| path.split('/').next_back().map(|s| s.to_string()))
        })
}

/// vLLM serves no `dp_size`: the engines `/metrics` reports, as (first rank, count).
/// Their labels must be one range `s..s + n`: an API server labels the engines it
/// manages with their ranks, which start at its `--data-parallel-start-rank` when each
/// node of a deployment runs an API server for its own engines.
///
/// Engines come from `vllm:engine_sleep_state`, which vLLM sets for every engine
/// when the API server starts. The load gauges cannot be used: with more than one
/// API server (vLLM's default under DP) an engine's gauges have no sample until
/// that engine has served a request.
async fn get_vllm_dp_ranks(url: &str, api_key: Option<&str>) -> Result<(usize, usize), String> {
    let endpoint = format!("{}/metrics", url.trim_end_matches('/'));
    let body = get_text(&HTTP_CLIENT, &endpoint, api_key)
        .await
        .ok_or_else(|| format!("Failed to read {}", endpoint))?;
    let gauge = "vllm:engine_sleep_state";
    let metrics = PrometheusText::parse(&body, &[gauge])
        .map_err(|reason| format!("Cannot parse {} at {}: {}", gauge, endpoint, reason))?;
    let mut engines: Vec<String> = metrics
        .samples(gauge)
        .filter_map(|(labels, _)| labels.get("engine").map(str::to_string))
        .collect();
    engines.sort_unstable();
    engines.dedup();
    let dp_size = engines.len();
    // A label is a rank as vLLM writes it (`str(int)`), so `01` or `+1` is none.
    let ranks: Option<Vec<usize>> = engines
        .iter()
        .map(|engine| {
            engine
                .parse()
                .ok()
                .filter(|rank: &usize| rank.to_string() == *engine)
        })
        .collect();
    let first = ranks.as_ref().and_then(|ranks| ranks.iter().min().copied());
    // Distinct ranks from `first` to below `first + n` are exactly that range.
    match (ranks, first) {
        (Some(ranks), Some(first)) if ranks.iter().all(|rank| rank - first < dp_size) => {
            Ok((first, dp_size))
        }
        _ => Err(format!(
            "{} engines {:?} at {} are not one range of ranks",
            gauge, engines, endpoint
        )),
    }
}

/// Get DP info for a worker URL; an ATOM gRPC worker's comes from GetServerInfo. For
/// an HTTP worker whose `/server_info` names no `dp_size`, `fallback` is where the
/// backend serves it.
pub async fn get_dp_info(
    url: &str,
    api_key: Option<&str>,
    atom_grpc_timeout_secs: Option<u64>,
    fallback: DpSizeSource,
) -> Result<DpInfo, String> {
    if let Some(timeout_secs) = atom_grpc_timeout_secs {
        let info = get_atom_grpc_server_info(url, timeout_secs).await?;
        let dp_size = info
            .dp_size
            .ok_or_else(|| format!("No dp_size in GetServerInfo from {}", url))?;
        let model_id = server_info_model_id(info).unwrap_or_else(|| UNKNOWN_MODEL_ID.to_string());
        return Ok(DpInfo {
            dp_size,
            model_id,
            first_rank: 0,
        });
    }

    let info = match get_server_info(url, api_key).await {
        Ok(info) => Some(info),
        Err(e) => {
            debug!(
                "Unable to fetch /server_info for DP discovery from {}; trying the backend's fallback ({:?}): {}",
                url, fallback, e
            );
            None
        }
    };

    let (first_rank, dp_size) = if let Some(dp_size) = info.as_ref().and_then(|info| info.dp_size) {
        (0, dp_size)
    } else {
        match fallback {
            DpSizeSource::AtomKvTransferInfo => {
                let dp_size = get_atom_dp_size(url, api_key).await.map_err(|e| {
                    format!(
                        "No dp_size in /server_info response from {}, and ATOM /kv_transfer_info fallback failed: {}",
                        url, e
                    )
                })?;
                warn!(
                    "Using ATOM /kv_transfer_info dp_size={} for DP-aware worker discovery at {}",
                    dp_size, url
                );
                (0, dp_size)
            }
            DpSizeSource::VllmMetrics => get_vllm_dp_ranks(url, api_key).await.map_err(|e| {
                format!(
                    "No dp_size in /server_info response from {}, and vLLM /metrics fallback failed: {}",
                    url, e
                )
            })?,
        }
    };

    let model_id = if let Some(model_id) = info.and_then(server_info_model_id) {
        model_id
    } else {
        get_openai_model_id(url, api_key)
            .await
            .unwrap_or_else(|_| UNKNOWN_MODEL_ID.to_string())
    };

    Ok(DpInfo {
        dp_size,
        model_id,
        first_rank,
    })
}

/// Step 2b: Discover DP (Data Parallel) information (only for DP-aware workers).
pub struct DiscoverDPInfoStep;

#[async_trait]
impl StepExecutor<LocalWorkerWorkflowData> for DiscoverDPInfoStep {
    async fn execute(
        &self,
        context: &mut WorkflowContext<LocalWorkerWorkflowData>,
    ) -> WorkflowResult<StepResult> {
        let config = &context.data.config;

        if !config.dp_aware {
            debug!(
                "Worker {} is not DP-aware, skipping DP discovery",
                config.url
            );
            return Ok(StepResult::Success);
        }

        debug!("Discovering DP info for {} (DP-aware)", config.url);

        let connection_mode =
            context.data.connection_mode.as_ref().ok_or_else(|| {
                WorkflowError::ContextValueNotFound("connection_mode".to_string())
            })?;
        let atom_grpc =
            determine_runtime_type(connection_mode, &context.data, config) == RuntimeType::Atom;
        let atom_grpc_timeout = atom_grpc.then_some(config.health_check_timeout_secs);
        let fallback = context
            .data
            .app_context
            .as_ref()
            .map(|ctx| ctx.backend_profile.dp_size)
            .unwrap_or(crate::core::BackendProfile::default().dp_size);
        let dp_info = get_dp_info(
            &config.url,
            config.api_key.as_deref(),
            atom_grpc_timeout,
            fallback,
        )
        .await
        .map_err(|e| WorkflowError::StepFailed {
            step_id: StepId::new("discover_dp_info"),
            message: format!("Failed to get DP info: {}", e),
        })?;

        debug!(
            "Discovered DP size {} for {} (model: {})",
            dp_info.dp_size, config.url, dp_info.model_id
        );

        context.data.dp_info = Some(dp_info);
        Ok(StepResult::Success)
    }

    fn is_retryable(&self, _error: &WorkflowError) -> bool {
        true
    }
}
