use std::collections::HashMap;
use std::sync::Arc;

use serde_json::{json, Value};
use tracing::info;
use uuid::Uuid;

use super::super::types::AdapterError;
use super::{BackendAdapter, PairCtx};
use crate::core::Worker;

#[derive(Default)]
pub struct VllmPrefillInfo {
    pub bootstrap_addrs: HashMap<String, String>,
    pub engine_ids: HashMap<String, HashMap<usize, String>>,
}

impl std::fmt::Debug for VllmPrefillInfo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VllmPrefillInfo")
            .field("prefill_count", &self.bootstrap_addrs.len())
            .finish()
    }
}

#[derive(Debug)]
pub struct VllmAdapter {
    pub prefill_info: Arc<VllmPrefillInfo>,
}

impl VllmAdapter {
    pub fn new(prefill_info: Arc<VllmPrefillInfo>) -> Self {
        Self { prefill_info }
    }
}

#[derive(Debug, Clone)]
pub struct VllmPairCtx {
    pub prefill_url: String,
    pub bootstrap_addr: String,
    pub engine_id: String,
    pub transfer_id: String,
    pub dp_rank: usize,
}

pub(crate) fn downcast(ctx: &PairCtx) -> Result<&VllmPairCtx, AdapterError> {
    ctx.downcast_ref::<VllmPairCtx>()
        .ok_or(AdapterError::CtxTypeMismatch)
}

/// The `kv_transfer_params` of a Mooncake prefill leg: the producer keeps
/// its blocks for decode under `transfer_id`. HTTP sends it in the body; gRPC
/// in `GenerateRequest.kv_transfer_params_json`.
pub fn prefill_kv_transfer_params(transfer_id: &str) -> Value {
    json!({
        "do_remote_decode": true,
        "do_remote_prefill": false,
        "transfer_id": transfer_id,
    })
}

/// The `kv_transfer_params` of a Mooncake decode leg: pull `transfer_id` from
/// the prefill engine `ctx` names, found through its bootstrap server. A
/// Mooncake prefill returns no params, so decode's are built here, up front.
pub fn decode_kv_transfer_params(ctx: &VllmPairCtx) -> Value {
    json!({
        "do_remote_decode": false,
        "do_remote_prefill": true,
        "remote_bootstrap_addr": ctx.bootstrap_addr,
        "remote_engine_id": ctx.engine_id,
        "transfer_id": ctx.transfer_id,
    })
}

/// Which transport the vLLM prefill workers are reached by. The bootstrap
/// `/query` is the connector's own HTTP server either way; what differs is
/// whether a request can be placed on one DP rank of a multi-rank server.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefillTransport {
    Http,
    /// smg-grpc-servicer 0.5.5 ignores `GenerateRequest.data_parallel_rank`,
    /// so decode could be told the engine of a rank the prefill did not run
    /// on: a multi-rank (internal-LB) or DP-aware prefill is refused, and each
    /// prefill DP rank must be its own server (external load balancing).
    Grpc,
}

/// The bootstrap address and the `engine_id` of each DP rank of every vLLM
/// Mooncake prefill in `prefill_workers`, from each server's bootstrap
/// `/query`. Only the host of the worker URL is used, so `http://` and
/// `grpc://` workers work alike.
pub async fn fetch_vllm_prefill_info(
    prefill_workers: &[Arc<dyn Worker>],
    client: &reqwest::Client,
    transport: PrefillTransport,
) -> Result<VllmPrefillInfo, String> {
    if prefill_workers.is_empty() {
        return Err(
            "vLLM PD mode requires at least one prefill worker, but none were registered"
                .to_string(),
        );
    }

    let mut bootstrap_addrs = HashMap::new();
    let mut engine_ids = HashMap::new();

    for worker in prefill_workers {
        let worker_url = worker.url().to_string();
        let parsed = url::Url::parse(&worker_url)
            .map_err(|e| format!("Invalid prefill URL {}: {}", worker_url, e))?;
        let host = parsed
            .host_str()
            .ok_or_else(|| format!("No host in prefill URL {}", worker_url))?
            .to_string();
        let port = worker.bootstrap_port().unwrap_or(8998);
        let bootstrap_addr = format!("http://{}:{}", host, port);

        info!("Querying vLLM prefill bootstrap: {}/query", bootstrap_addr);

        let resp = client
            .get(format!("{}/query", bootstrap_addr))
            .send()
            .await
            .map_err(|e| {
                format!(
                    "Failed to query vLLM bootstrap at {}/query: {}",
                    bootstrap_addr, e
                )
            })?;

        if !resp.status().is_success() {
            return Err(format!(
                "vLLM bootstrap {}/query returned status {}",
                bootstrap_addr,
                resp.status()
            ));
        }

        let data: HashMap<String, Value> = resp.json().await.map_err(|e| {
            format!(
                "Failed to parse vLLM bootstrap response from {}: {}",
                bootstrap_addr, e
            )
        })?;

        let mut rank_map = HashMap::new();
        for (rank_str, entry) in &data {
            let rank: usize = rank_str.parse().map_err(|e| {
                format!(
                    "Invalid dp_rank '{}' from {}: {}",
                    rank_str, bootstrap_addr, e
                )
            })?;
            let eid = entry
                .get("engine_id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    format!(
                        "Missing engine_id for rank {} from {}",
                        rank, bootstrap_addr
                    )
                })?
                .to_string();
            rank_map.insert(rank, eid);
        }

        if rank_map.is_empty() {
            return Err(format!(
                "vLLM bootstrap {}/query returned empty engine_id map",
                bootstrap_addr
            ));
        }

        if transport == PrefillTransport::Grpc && (worker.is_dp_aware() || rank_map.len() > 1) {
            return Err(format!(
                "vLLM prefill {} serves DP ranks {:?} behind one gRPC endpoint (bootstrap {}/query), but a gRPC vLLM worker cannot be told which rank runs a request (smg-grpc-servicer 0.5.5 ignores data_parallel_rank), so decode could pull KV from the wrong engine; run one vLLM server per prefill DP rank (external load balancing) or use http:// worker URLs",
                worker_url,
                rank_map.keys().collect::<std::collections::BTreeSet<_>>(),
                bootstrap_addr
            ));
        }

        info!(
            "vLLM prefill {} bootstrap_addr={} engine_ids={:?}",
            worker_url, bootstrap_addr, rank_map
        );

        bootstrap_addrs.insert(worker_url.clone(), bootstrap_addr);
        engine_ids.insert(worker_url, rank_map);
    }

    Ok(VllmPrefillInfo {
        bootstrap_addrs,
        engine_ids,
    })
}

/// Make `body` a vLLM Mooncake prefill leg: its `kv_transfer_params`, and one
/// token, not streamed, finished by the length cap. The gRPC dispatch makes
/// the same edits to its proto request (`payload_to_proto::to_vllm_prefill_leg`).
pub(crate) fn inject_prefill(body: &mut Value, transfer_id: &str) -> Result<(), AdapterError> {
    let obj = body.as_object_mut().ok_or(AdapterError::BodyNotObject)?;
    obj.insert(
        "kv_transfer_params".to_string(),
        prefill_kv_transfer_params(transfer_id),
    );
    obj.insert("stream".to_string(), Value::Bool(false));
    obj.insert("max_tokens".to_string(), json!(1));
    if obj.contains_key("max_completion_tokens") {
        obj.insert("max_completion_tokens".to_string(), json!(1));
    }
    obj.remove("stream_options");
    // vLLM's Mooncake connector sends a prefill's KV only when the request
    // finishes length-capped, and its stop check tests EOS and stop tokens
    // before the length cap. If the one prefill token is EOS or a stop
    // token, the prefill finishes as stopped, its KV is never sent, and
    // decode waits for it until the connector's abort timeout. Force the
    // length-capped finish on the prefill leg only; decode keeps the
    // client's stop settings.
    obj.insert("min_tokens".to_string(), json!(1));
    obj.insert("ignore_eos".to_string(), Value::Bool(true));
    obj.remove("stop");
    obj.remove("stop_token_ids");
    Ok(())
}

impl BackendAdapter for VllmAdapter {
    fn prepare_pair(
        &self,
        prefill: &dyn Worker,
        _decode: &dyn Worker,
    ) -> Result<PairCtx, AdapterError> {
        let prefill_url = prefill.url().to_string();
        let bootstrap_addr = self
            .prefill_info
            .bootstrap_addrs
            .get(&prefill_url)
            .cloned()
            .ok_or_else(|| AdapterError::BootstrapAddrMissing {
                prefill_url: prefill_url.clone(),
            })?;
        let dp_rank = prefill.dp_rank().unwrap_or(0);
        let engine_id = self
            .prefill_info
            .engine_ids
            .get(&prefill_url)
            .and_then(|m| m.get(&dp_rank))
            .cloned()
            .ok_or_else(|| AdapterError::EngineIdMissing {
                prefill_url: prefill_url.clone(),
                dp_rank,
            })?;
        Ok(Box::new(VllmPairCtx {
            prefill_url,
            bootstrap_addr,
            engine_id,
            transfer_id: format!("xfer-{}", Uuid::new_v4()),
            dp_rank,
        }))
    }

    fn inject_prefill_fields(&self, body: &mut Value, ctx: &PairCtx) -> Result<(), AdapterError> {
        inject_prefill(body, &downcast(ctx)?.transfer_id)
    }

    fn inject_decode_fields(&self, body: &mut Value, ctx: &PairCtx) -> Result<(), AdapterError> {
        let ctx = downcast(ctx)?;
        let obj = body.as_object_mut().ok_or(AdapterError::BodyNotObject)?;
        obj.insert(
            "kv_transfer_params".to_string(),
            decode_kv_transfer_params(ctx),
        );
        Ok(())
    }

    fn inject_batch_prefill_fields(
        &self,
        body: &mut Value,
        ctx: &PairCtx,
        batch_size: usize,
    ) -> Result<(), AdapterError> {
        debug_assert_eq!(batch_size, 1, "vLLM Mooncake fires per-request");
        self.inject_prefill_fields(body, ctx)
    }

    fn correlation_id(&self, ctx: &PairCtx) -> Option<String> {
        downcast(ctx).ok().map(|c| c.transfer_id.clone())
    }
}
