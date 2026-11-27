//! Native vLLM MoRI-IO WRITE: the prefill pushes KV into the decode's blocks.
//!
//! Both legs run at once. The decode allocates blocks and notifies the
//! prefill's notify channel; the prefill then writes through the decode's
//! handshake channel. Static workers have no discovery, so each leg gets its
//! peer's side channel from `--vllm-moriio-peer`, sent as the explicit
//! `remote_host` / `remote_handshake_port` / `remote_notify_port` fields that
//! vLLM's MoRIIOConnector reads when the request ID embeds no address, and its
//! TP size as `remote_tp_size`: vLLM's hybrid (Mamba/KDA) WRITE path reads a
//! missing size as 0 and refuses the transfer.
use std::{collections::BTreeMap, sync::Arc};

use serde_json::{json, Value};
use uuid::Uuid;

use super::super::types::AdapterError;
use super::{
    vllm_moriio::{inject_moriio_prefill, require_single_rank},
    BackendAdapter, PairCtx,
};
use crate::{config::MoriioPeerAddr, core::Worker};

#[derive(Debug)]
pub struct VllmMoriioWriteAdapter {
    peers: Arc<BTreeMap<String, MoriioPeerAddr>>,
}

impl VllmMoriioWriteAdapter {
    pub fn new(peers: BTreeMap<String, MoriioPeerAddr>) -> Self {
        Self {
            peers: Arc::new(peers),
        }
    }

    fn peer(&self, worker: &dyn Worker) -> Result<MoriioPeerAddr, AdapterError> {
        self.peers.get(worker.url()).cloned().ok_or_else(|| {
            AdapterError::UnsupportedTopology(format!(
                "no --vllm-moriio-peer for worker {}",
                worker.url()
            ))
        })
    }
}

#[derive(Debug)]
struct MoriioWritePairCtx {
    transfer_id: String,
    prefill: MoriioPeerAddr,
    decode: MoriioPeerAddr,
}

fn downcast(ctx: &PairCtx) -> Result<&MoriioWritePairCtx, AdapterError> {
    ctx.downcast_ref().ok_or(AdapterError::CtxTypeMismatch)
}

/// The leg's `kv_transfer_params`, pointing at its peer's side channel.
fn transfer_params(transfer_id: &str, peer: &MoriioPeerAddr, is_prefill: bool) -> Value {
    json!({
        "do_remote_decode": is_prefill,
        "do_remote_prefill": !is_prefill,
        "transfer_id": transfer_id,
        "remote_engine_id": null,
        "remote_block_ids": null,
        "remote_host": peer.host,
        "remote_handshake_port": peer.handshake_port,
        "remote_notify_port": peer.notify_port,
        "remote_tp_size": peer.tp_size,
        "remote_dp_size": 1,
    })
}

impl BackendAdapter for VllmMoriioWriteAdapter {
    fn prepare_pair(
        &self,
        prefill: &dyn Worker,
        decode: &dyn Worker,
    ) -> Result<PairCtx, AdapterError> {
        require_single_rank(prefill, decode, "WRITE")?;
        Ok(Box::new(MoriioWritePairCtx {
            transfer_id: format!("xfer-{}", Uuid::new_v4()),
            prefill: self.peer(prefill)?,
            decode: self.peer(decode)?,
        }))
    }

    fn inject_prefill_fields(&self, body: &mut Value, ctx: &PairCtx) -> Result<(), AdapterError> {
        let ctx = downcast(ctx)?;
        inject_moriio_prefill(body, &ctx.transfer_id, "WRITE")?;
        body["kv_transfer_params"] = transfer_params(&ctx.transfer_id, &ctx.decode, true);
        Ok(())
    }

    fn inject_decode_fields(&self, body: &mut Value, ctx: &PairCtx) -> Result<(), AdapterError> {
        let ctx = downcast(ctx)?;
        let obj = body.as_object_mut().ok_or(AdapterError::BodyNotObject)?;
        obj.insert(
            "kv_transfer_params".into(),
            transfer_params(&ctx.transfer_id, &ctx.prefill, false),
        );
        obj.insert("request_id".into(), ctx.transfer_id.clone().into());
        Ok(())
    }

    fn inject_batch_prefill_fields(
        &self,
        body: &mut Value,
        ctx: &PairCtx,
        batch_size: usize,
    ) -> Result<(), AdapterError> {
        if batch_size != 1 {
            return Err(AdapterError::UnsupportedTopology(
                "MoRI-IO WRITE requires one prompt per request".into(),
            ));
        }
        self.inject_prefill_fields(body, ctx)
    }

    fn correlation_id(&self, ctx: &PairCtx) -> Option<String> {
        downcast(ctx).ok().map(|ctx| ctx.transfer_id.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{BasicWorkerBuilder, WorkerType};

    fn peer(host: &str, handshake_port: u16, notify_port: u16) -> MoriioPeerAddr {
        MoriioPeerAddr {
            host: host.into(),
            handshake_port,
            notify_port,
            tp_size: if handshake_port < 7000 { 8 } else { 4 },
        }
    }

    fn adapter() -> VllmMoriioWriteAdapter {
        VllmMoriioWriteAdapter::new(BTreeMap::from([
            ("http://p:8000".to_string(), peer("10.0.0.1", 6301, 6501)),
            ("http://d:8000".to_string(), peer("10.0.0.2", 7301, 7501)),
        ]))
    }

    fn worker(url: &str, worker_type: WorkerType) -> Box<dyn Worker> {
        Box::new(
            BasicWorkerBuilder::new(url)
                .worker_type(worker_type)
                .build(),
        )
    }

    fn pair(adapter: &VllmMoriioWriteAdapter) -> PairCtx {
        let prefill = worker(
            "http://p:8000",
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        );
        let decode = worker("http://d:8000", WorkerType::Decode);
        adapter
            .prepare_pair(prefill.as_ref(), decode.as_ref())
            .unwrap()
    }

    #[test]
    fn each_leg_points_at_its_peers_side_channel() {
        let adapter = adapter();
        let ctx = pair(&adapter);
        let original = json!({"prompt": "hi", "max_tokens": 64, "stream": true,
            "stop": ["x"], "kv_transfer_params": {"untrusted": true}});
        let mut p = original.clone();
        let mut d = original.clone();
        adapter.inject_prefill_fields(&mut p, &ctx).unwrap();
        adapter.inject_decode_fields(&mut d, &ctx).unwrap();
        let id = adapter.correlation_id(&ctx).unwrap();

        let pk = &p["kv_transfer_params"];
        assert_eq!(pk["do_remote_decode"], true);
        assert_eq!(pk["do_remote_prefill"], false);
        assert_eq!(pk["transfer_id"], id.as_str());
        assert_eq!(pk["remote_host"], "10.0.0.2");
        assert_eq!(pk["remote_handshake_port"], 7301);
        assert_eq!(pk["remote_notify_port"], 7501);
        assert_eq!(pk["remote_tp_size"], 4);
        assert!(pk["remote_engine_id"].is_null() && pk["remote_block_ids"].is_null());
        assert_eq!(p["max_tokens"], 1);
        assert_eq!(p["stream"], false);
        assert!(p.get("stop").is_none());
        assert_eq!(p["request_id"], id.as_str());

        let dk = &d["kv_transfer_params"];
        assert_eq!(dk["do_remote_decode"], false);
        assert_eq!(dk["do_remote_prefill"], true);
        assert_eq!(dk["transfer_id"], id.as_str());
        assert_eq!(dk["remote_host"], "10.0.0.1");
        assert_eq!(dk["remote_handshake_port"], 6301);
        assert_eq!(dk["remote_notify_port"], 6501);
        assert_eq!(dk["remote_tp_size"], 8);
        assert!(dk.get("untrusted").is_none());
        assert_eq!(d["max_tokens"], 64);
        assert_eq!(d["stream"], true);
        assert_eq!(d["stop"], json!(["x"]));
        assert_eq!(d["request_id"], id.as_str());
    }

    #[test]
    fn a_worker_without_a_peer_entry_is_refused() {
        let adapter = VllmMoriioWriteAdapter::new(BTreeMap::new());
        let prefill = worker(
            "http://p:8000",
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        );
        let decode = worker("http://d:8000", WorkerType::Decode);
        assert!(matches!(
            adapter.prepare_pair(prefill.as_ref(), decode.as_ref()),
            Err(AdapterError::UnsupportedTopology(_))
        ));
    }

    #[test]
    fn several_completions_are_refused() {
        let adapter = adapter();
        let ctx = pair(&adapter);
        let mut body = json!({"prompt": "hi", "n": 2});
        assert!(adapter.inject_prefill_fields(&mut body, &ctx).is_err());
        assert!(adapter
            .inject_batch_prefill_fields(&mut json!({"prompt": "hi"}), &ctx, 2)
            .is_err());
    }
}
