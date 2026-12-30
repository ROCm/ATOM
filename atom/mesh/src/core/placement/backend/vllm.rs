use std::collections::HashMap;
use std::sync::Arc;

use serde_json::{json, Value};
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

fn downcast(ctx: &PairCtx) -> Result<&VllmPairCtx, AdapterError> {
    ctx.downcast_ref::<VllmPairCtx>()
        .ok_or(AdapterError::CtxTypeMismatch)
}

pub(super) fn inject_prefill(body: &mut Value, transfer_id: &str) -> Result<(), AdapterError> {
    let obj = body.as_object_mut().ok_or(AdapterError::BodyNotObject)?;
    obj.insert(
        "kv_transfer_params".to_string(),
        json!({
            "do_remote_decode": true,
            "do_remote_prefill": false,
            "transfer_id": transfer_id,
        }),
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
            flow: PdFlow::Push,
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
            json!({
                "do_remote_decode": false,
                "do_remote_prefill": true,
                "remote_bootstrap_addr": ctx.bootstrap_addr,
                "remote_engine_id": ctx.engine_id,
                "transfer_id": ctx.transfer_id,
            }),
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
