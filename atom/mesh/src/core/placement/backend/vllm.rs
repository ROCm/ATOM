use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use serde_json::{json, Value};
use tracing::{info, warn};
use uuid::Uuid;

use super::super::types::AdapterError;
use super::{BackendAdapter, PairCtx, PdFlow, PdProfile, PushPairPolicy};
use crate::config::env::env_flag;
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

/// `1` aborts a vLLM Mooncake prefill the pair no longer needs instead of
/// releasing it ([`PushPairPolicy::abort_released_prefill`]).
pub const ABORT_RELEASED_PREFILL_ENV: &str = "ATOMESH_VLLM_PD_ABORT_RELEASED_PREFILL";

/// Whole seconds a streamed vLLM Mooncake decode may take to start answering
/// after its prefill finished ([`PushPairPolicy::kv_wait`]); 0 or unset: no
/// limit.
pub const KV_WAIT_TIMEOUT_ENV: &str = "ATOMESH_VLLM_PD_KV_WAIT_TIMEOUT_SECS";

/// `1` sends a vLLM Mooncake pair's decode only once its prefill finished
/// ([`VllmAdapter::with_pull_after_prefill`]).
pub const PULL_AFTER_PREFILL_ENV: &str = "ATOMESH_VLLM_PD_PULL_AFTER_PREFILL";

/// [`PULL_AFTER_PREFILL_ENV`], read when a P/D router is built.
pub fn pull_after_prefill_from_env() -> bool {
    let on = env_flag(PULL_AFTER_PREFILL_ENV, false);
    if on {
        info!("{PULL_AFTER_PREFILL_ENV}: vLLM Mooncake decode is sent after its prefill finished");
    }
    on
}

/// A vLLM Mooncake pair's default policy: release a prefill the pair no
/// longer needs. Aborting one whose KV decode may already be pulling parks
/// one of the producer's Mooncake sender tasks until
/// `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT` (vLLM's `record_send_reqs` drops the
/// aborted transfer without waking the pull waiting on it); a burst of such
/// aborts parks all of them, and every later pull from that prefill waits
/// behind them.
pub const MOONCAKE_PAIR_POLICY: PushPairPolicy = PushPairPolicy {
    abort_released_prefill: false,
    kv_wait: None,
};

/// The vLLM Mooncake pair policy of the router's environment
/// ([`ABORT_RELEASED_PREFILL_ENV`], [`KV_WAIT_TIMEOUT_ENV`]), read once, when
/// a P/D router is built; HTTP and gRPC pairs follow it alike.
pub fn mooncake_pair_policy_from_env() -> PushPairPolicy {
    PushPairPolicy {
        abort_released_prefill: env_flag(
            ABORT_RELEASED_PREFILL_ENV,
            MOONCAKE_PAIR_POLICY.abort_released_prefill,
        ),
        kv_wait: parse_kv_wait_timeout(std::env::var(KV_WAIT_TIMEOUT_ENV).ok().as_deref()),
    }
}

/// A [`KV_WAIT_TIMEOUT_ENV`] value that is not a whole number of seconds
/// (`10s`, `1.5`) is refused with a warning and leaves the limit off, rather
/// than off in silence.
pub(crate) fn parse_kv_wait_timeout(value: Option<&str>) -> Option<Duration> {
    let value = value.map(str::trim).filter(|v| !v.is_empty())?;
    match value.parse::<u64>() {
        Ok(0) => None,
        Ok(secs) => Some(Duration::from_secs(secs)),
        Err(_) => {
            warn!(
                "{KV_WAIT_TIMEOUT_ENV}={value:?} is not a whole number of seconds; no KV wait limit is set"
            );
            None
        }
    }
}

#[derive(Debug)]
pub struct VllmAdapter {
    pub prefill_info: Arc<VllmPrefillInfo>,
    /// The pairs' policy, [`MOONCAKE_PAIR_POLICY`] unless set.
    policy: PushPairPolicy,
    /// Send decode only once prefill finished ([`PdFlow::PullAfterPrefill`]),
    /// so decode holds no KV for a prompt still queued or prefilling.
    pull_after_prefill: bool,
}

impl VllmAdapter {
    pub fn new(prefill_info: Arc<VllmPrefillInfo>) -> Self {
        Self {
            prefill_info,
            policy: MOONCAKE_PAIR_POLICY,
            pull_after_prefill: false,
        }
    }

    pub fn with_pair_policy(self, policy: PushPairPolicy) -> Self {
        Self { policy, ..self }
    }

    pub fn with_pull_after_prefill(self, pull_after_prefill: bool) -> Self {
        Self {
            pull_after_prefill,
            ..self
        }
    }

    pub fn pull_after_prefill(&self) -> bool {
        self.pull_after_prefill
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

/// The bootstrap address and the `engine_id` of each DP rank of every vLLM
/// Mooncake prefill in `prefill_workers`, from each server's bootstrap
/// `/query`, at the host of the worker's instance (`Worker::bootstrap_host`),
/// so `http://` and `grpc://` workers work alike.
///
/// `can_address_dp_rank`: whether the caller can run a request on a given DP
/// rank of a multi-rank server (HTTP can). Without it, a prefill that is
/// DP-aware or whose `/query` lists several ranks is refused: decode could be
/// told the engine of a rank the prefill did not run on.
pub async fn fetch_vllm_prefill_info(
    prefill_workers: &[Arc<dyn Worker>],
    client: &reqwest::Client,
    can_address_dp_rank: bool,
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
        // The bootstrap server is the API server's, at the instance's host.
        let host = worker.bootstrap_host();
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

        if !can_address_dp_rank && (worker.is_dp_aware() || rank_map.len() > 1) {
            return Err(format!(
                "vLLM prefill {} serves DP ranks {:?} behind one endpoint (bootstrap {}/query), but the router cannot tell it which rank runs a request (over gRPC, addressing a rank through data_parallel_rank is not yet validated with smg-grpc-servicer; a follow-up lifts this), so decode could pull KV from the wrong engine; run one vLLM server per prefill DP rank (external load balancing) or use http:// worker URLs",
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

/// Make `body` a vLLM prefill leg (Mooncake or MoRI-IO): its `kv_transfer_params`,
/// and one token, not streamed, finished by the length cap. The gRPC dispatch makes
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
            push: self.policy,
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
        // The bootstrap server lists an engine under the rank it registered with: its index
        // among the engines of its API server, which is what the rank header carries too.
        let dp_rank = prefill.dp_local_rank().unwrap_or(0);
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

    /// `ATOMESH_VLLM_PD_KV_WAIT_TIMEOUT_SECS` takes whole seconds; anything
    /// else leaves the limit off (with a warning).
    #[test]
    fn kv_wait_timeout_takes_whole_seconds() {
        let parse = parse_kv_wait_timeout;
        assert_eq!(parse(Some(" 30 ")), Some(Duration::from_secs(30)));
        for off in [
            None,
            Some(""),
            Some("0"),
            Some("10s"),
            Some("1.5"),
            Some("-1"),
        ] {
            assert_eq!(parse(off), None, "{off:?}");
        }
    }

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
