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
        steps::workflow_data::LocalWorkerWorkflowData, worker::RuntimeType,
        worker_manager::get_text, UNKNOWN_MODEL_ID,
    },
    observability::metrics::prometheus_text::PrometheusText,
    routers::grpc::engine::{
        atom::{server_info_within, AtomClient},
        vllm_engine::VllmEngineClient,
    },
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

/// A vLLM gRPC worker's DP size (GetServerInfo's `data_parallel_size`, 1
/// when unset) and its served model name, within its health timeout.
async fn get_vllm_grpc_dp_info(url: &str, timeout_secs: u64) -> Result<DpInfo, String> {
    let grpc_url = format!("grpc://{}", super::strip_protocol(url));
    let ask = async {
        let client = VllmEngineClient::connect(&grpc_url).await?;
        Ok::<_, Box<dyn std::error::Error + Send + Sync>>((
            client.get_server_info().await?,
            client.get_model_info().await?,
        ))
    };
    let (server, model) = tokio::time::timeout(Duration::from_secs(timeout_secs), ask)
        .await
        .map_err(|_| format!("{grpc_url}: GetServerInfo timed out after {timeout_secs}s"))?
        .map_err(|e| format!("{grpc_url}: {e}"))?;
    let model_id = [model.served_model_name, model.model_path]
        .into_iter()
        .find(|s| !s.is_empty())
        .unwrap_or_else(|| UNKNOWN_MODEL_ID.to_string());
    Ok(DpInfo {
        dp_size: server.data_parallel_size.max(1) as usize,
        model_id,
    })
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

/// vLLM serves no `dp_size`: count the engines `/metrics` reports, which must be `0..n`.
///
/// Engines come from `vllm:engine_sleep_state`, which vLLM sets for every engine
/// when the API server starts. The load gauges cannot be used: with more than one
/// API server (vLLM's default under DP) an engine's gauges have no sample until
/// that engine has served a request.
async fn get_vllm_dp_size(url: &str, api_key: Option<&str>) -> Result<usize, String> {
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
    // Distinct labels covering 0..n are exactly 0..n.
    if dp_size > 0 && (0..dp_size).all(|rank| engines.contains(&rank.to_string())) {
        Ok(dp_size)
    } else {
        Err(format!(
            "{} engines {:?} at {} are not 0..n",
            gauge, engines, endpoint
        ))
    }
}

/// Get DP info for a worker URL; an ATOM gRPC worker's comes from GetServerInfo.
pub async fn get_dp_info(
    url: &str,
    api_key: Option<&str>,
    atom_grpc_timeout_secs: Option<u64>,
) -> Result<DpInfo, String> {
    if let Some(timeout_secs) = atom_grpc_timeout_secs {
        let info = get_atom_grpc_server_info(url, timeout_secs).await?;
        let dp_size = info
            .dp_size
            .ok_or_else(|| format!("No dp_size in GetServerInfo from {}", url))?;
        let model_id = server_info_model_id(info).unwrap_or_else(|| UNKNOWN_MODEL_ID.to_string());
        return Ok(DpInfo { dp_size, model_id });
    }

    let info = match get_server_info(url, api_key).await {
        Ok(info) => Some(info),
        Err(e) => {
            debug!(
                "Unable to fetch /server_info for DP discovery from {}; trying ATOM /kv_transfer_info fallback: {}",
                url, e
            );
            None
        }
    };

    let dp_size = if let Some(dp_size) = info.as_ref().and_then(|info| info.dp_size) {
        dp_size
    } else {
        match get_atom_dp_size(url, api_key).await {
            Ok(dp_size) => {
                warn!(
                    "Using ATOM /kv_transfer_info dp_size={} for DP-aware worker discovery at {}",
                    dp_size, url
                );
                dp_size
            }
            Err(atom_err) => get_vllm_dp_size(url, api_key).await.map_err(|e| {
                format!(
                    "No dp_size in /server_info response from {}, ATOM /kv_transfer_info fallback failed: {}, and vLLM /metrics fallback failed: {}",
                    url, atom_err, e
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

    Ok(DpInfo { dp_size, model_id })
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
        let runtime = determine_runtime_type(connection_mode, &context.data, config);
        let atom_grpc_timeout =
            (runtime == RuntimeType::Atom).then_some(config.health_check_timeout_secs);
        let dp_info = if runtime == RuntimeType::Vllm {
            get_vllm_grpc_dp_info(&config.url, config.health_check_timeout_secs).await
        } else {
            get_dp_info(&config.url, config.api_key.as_deref(), atom_grpc_timeout).await
        }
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
