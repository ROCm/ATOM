use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use serde_json::{json, Value};
use tracing::info;
use uuid::Uuid;

use super::super::types::AdapterError;
use super::{BackendAdapter, PairCtx, PdFlow, PdProfile};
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
    /// Send decode only once prefill finished ([`PdFlow::PullAfterPrefill`]),
    /// so decode holds no KV for a prompt still queued or prefilling.
    pub pull_after_prefill: bool,
}

impl VllmAdapter {
    pub fn new(prefill_info: Arc<VllmPrefillInfo>) -> Self {
        Self {
            prefill_info,
            pull_after_prefill: pull_after_prefill_from_env(),
        }
    }
}

/// `ATOMESH_VLLM_PD_PULL_AFTER_PREFILL`, read once.
fn pull_after_prefill_from_env() -> bool {
    static PULL: OnceLock<bool> = OnceLock::new();
    *PULL.get_or_init(|| {
        let on = std::env::var("ATOMESH_VLLM_PD_PULL_AFTER_PREFILL")
            .is_ok_and(|v| matches!(v.trim(), "1" | "true" | "yes" | "on"));
        if on {
            info!("ATOMESH_VLLM_PD_PULL_AFTER_PREFILL: vLLM Mooncake decode is sent after its prefill finished");
        }
        on
    })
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
    /// A multi-rank prefill needs `--dp-aware`, so the request names the rank
    /// whose engine decode is told; the servicer must honour
    /// `GenerateRequest.data_parallel_rank` (smg-grpc-servicer 0.5.5 does not).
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
        // A DP-aware worker's URL ends in `@rank`, which a URL parser reads as
        // userinfo and the rank as the host.
        let parsed = url::Url::parse(worker.base_url())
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

        if transport == PrefillTransport::Grpc && rank_map.len() > 1 && !worker.is_dp_aware() {
            return Err(format!(
                "vLLM prefill {} serves DP ranks {:?} behind one gRPC endpoint (bootstrap {}/query), and without --dp-aware the router does not pick the rank that runs a request, so decode could pull KV from the wrong engine; use --dp-aware (the servicer must honour GenerateRequest.data_parallel_rank), one vLLM server per prefill DP rank, or http:// worker URLs",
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
    // vLLM's Mooncake and MoRI-IO connectors both send a prefill's KV only
    // when the request finishes length-capped (FINISHED_LENGTH_CAPPED), and
    // vLLM's stop check tests EOS and stop tokens before the length cap. If
    // the one prefill token is EOS or a stop token, the prefill finishes as
    // stopped, its KV is never sent, and decode waits for it until the
    // connector's abort timeout. Force the length-capped finish on the
    // prefill leg only; decode keeps the client's stop settings.
    obj.insert("min_tokens".to_string(), json!(1));
    obj.insert("ignore_eos".to_string(), Value::Bool(true));
    obj.remove("stop");
    obj.remove("stop_token_ids");
    Ok(())
}

/// Refuses a request vLLM's MoRI-IO P/D does not serve. The connector moves one
/// request's KV per transfer ID, so a request is one prompt (a string, a
/// token-ID list, or a one-element list of either) and one completion. Prompt
/// embeds are not served.
pub(super) fn require_moriio_servable_request(body: &Value) -> Result<(), AdapterError> {
    if body.get("prompt_embeds").is_some_and(|v| !v.is_null()) {
        return Err(AdapterError::UnsupportedRequest(
            "vLLM MoRI-IO P/D does not serve prompt_embeds".into(),
        ));
    }
    let several_completions = ["n", "best_of"].iter().any(|key| {
        body.get(key)
            .is_some_and(|v| !v.is_null() && v.as_u64() != Some(1))
    });
    let several_prompts = body["prompt"]
        .as_array()
        .is_some_and(|items| items.len() > 1 && items.iter().any(|item| item.as_u64().is_none()));
    if several_completions || several_prompts {
        return Err(AdapterError::UnsupportedRequest(
            "vLLM MoRI-IO P/D serves one prompt and one completion per request".into(),
        ));
    }
    Ok(())
}

impl BackendAdapter for VllmAdapter {
    fn profile(&self) -> PdProfile {
        PdProfile {
            flow: if self.pull_after_prefill {
                PdFlow::PullAfterPrefill
            } else {
                PdFlow::Push
            },
            owns_worker_request_id: false,
        }
    }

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
        let ctx = downcast(ctx)?;
        inject_prefill(body, &ctx.transfer_id)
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

    /// A Mooncake prefill answers no params: decode's are the pair's own.
    fn decode_kv_from_prefill(
        &self,
        _prefill_body: &Value,
        ctx: &PairCtx,
    ) -> Result<Value, AdapterError> {
        Ok(decode_kv_transfer_params(downcast(ctx)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moriio_serves_one_prompt_in_any_form_and_refuses_several() {
        for body in [
            json!({"prompt": "x"}),
            json!({"prompt": ["x"]}),
            json!({"prompt": [1, 2, 3]}),
            json!({"prompt": [[1, 2, 3]]}),
            json!({"messages": [], "n": 1}),
            json!({"prompt": "x", "prompt_embeds": null}),
        ] {
            assert!(require_moriio_servable_request(&body).is_ok(), "{body}");
        }
        for body in [
            json!({"prompt": ["a", "b"]}),
            json!({"prompt": [[1], [2]]}),
            json!({"prompt": "x", "n": 2}),
            json!({"messages": [], "best_of": 2}),
        ] {
            assert!(
                matches!(
                    require_moriio_servable_request(&body),
                    Err(AdapterError::UnsupportedRequest(_))
                ),
                "{body}"
            );
        }
    }

    #[test]
    fn moriio_refuses_prompt_embeds_with_its_own_reason() {
        for body in [
            json!({"prompt": "x", "prompt_embeds": "AAAA"}),
            json!({"prompt": [], "prompt_embeds": "AAAA"}),
            json!({"prompt": [], "prompt_embeds": ["AAAA"]}),
        ] {
            assert_eq!(
                require_moriio_servable_request(&body),
                Err(AdapterError::UnsupportedRequest(
                    "vLLM MoRI-IO P/D does not serve prompt_embeds".into()
                )),
                "{body}"
            );
        }
    }
}
