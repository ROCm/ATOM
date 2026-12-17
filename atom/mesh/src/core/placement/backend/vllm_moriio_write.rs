// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! Native MoRIIO WRITE: both peers are known before concurrent P/D dispatch.
//!
//! Contract with vLLM's MoRIIOConnector (vLLM commit 9c1d45c, `moriio_connector.py`):
//! * Decode notifies the prefill rank named by `remote_dp_rank` at
//!   `remote_hosts[rank / remote_dp_size_local]`, port `remote_notify_port +
//!   (rank % remote_dp_size_local) * tp + tp_rank` (`update_state_after_alloc`).
//!   With prefill DP>1 the router therefore pins the prefill leg to that rank with
//!   `X-data-parallel-rank` (a global rank: one API server fronts the pool).
//! * Only a decode engine whose `is_request_leader` (or, without it,
//!   `_is_kv_master`, i.e. pod 0) holds sends the notify. Exactly one decode engine
//!   receives each request, so the router marks it leader; decode ranks on a
//!   second node would otherwise never notify.
//! * The producer writes to the decode rank reported in the notify
//!   (`decode_rank`, global), resolving its pod from `remote_hosts`.
use std::collections::HashMap;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

use serde_json::{json, Value};
use uuid::Uuid;

use super::super::types::AdapterError;
use super::{
    vllm::{inject_prefill, require_moriio_servable_request},
    BackendAdapter, PairCtx, PdFlow, PdProfile,
};
use crate::config::{
    moriio_peers::{group_moriio_peers, peer_url_key, MoriioPeerPool},
    VllmMoriioPeer,
};
use crate::core::Worker;

#[derive(Debug)]
pub struct VllmMoriioWriteAdapter {
    pools: HashMap<String, Arc<MoriioPeerPool>>,
    /// Round-robin cursor per prefill URL for pinning a prefill DP rank.
    next_prefill_rank: HashMap<String, AtomicUsize>,
}

#[derive(Debug)]
struct WritePair {
    transfer_id: String,
    prefill: Arc<MoriioPeerPool>,
    decode: Arc<MoriioPeerPool>,
    /// Global prefill DP rank that runs this request and receives D's notify.
    prefill_dp_rank: usize,
}

fn pair(ctx: &PairCtx) -> Result<&WritePair, AdapterError> {
    ctx.downcast_ref().ok_or(AdapterError::CtxTypeMismatch)
}

impl VllmMoriioWriteAdapter {
    pub fn new(peers: Vec<VllmMoriioPeer>) -> Result<Self, String> {
        let pools = group_moriio_peers(&peers)?;
        let next_prefill_rank = pools
            .keys()
            .map(|url| (url.clone(), AtomicUsize::new(0)))
            .collect();
        Ok(Self {
            pools,
            next_prefill_rank,
        })
    }

    fn pool(&self, worker: &dyn Worker) -> Result<Arc<MoriioPeerPool>, AdapterError> {
        self.pools
            .get(peer_url_key(worker.base_url()))
            .cloned()
            .ok_or_else(|| {
                AdapterError::UnsupportedTopology(format!(
                    "Missing MoRIIO WRITE peer metadata for {}",
                    worker.base_url()
                ))
            })
    }

    fn metadata(pool: &MoriioPeerPool, transfer_id: &str, producer: bool, rank: usize) -> Value {
        let mut metadata = json!({
            "do_remote_decode": producer,
            "do_remote_prefill": !producer,
            "transfer_id": transfer_id,
            "remote_engine_id": format!("{}:{}", pool.hosts[0], pool.handshake_port),
            "remote_block_ids": Value::Null,
            "remote_host": pool.hosts[0],
            "remote_handshake_port": pool.handshake_port,
            "remote_notify_port": pool.notify_port,
            "remote_tp_size": pool.tp_size,
            "tp_size": pool.tp_size,
            "remote_dp_size": pool.dp_size,
            "remote_dp_size_local": pool.dp_size_local,
            // D's notify target: the prefill rank pinned for this request. P's
            // copy is unused; P writes to the decode rank its notify reports.
            "remote_dp_rank": rank,
            // The override compares D's own global rank with P's rank; it would
            // suppress notifies from every other D rank. Leadership decides.
            "remote_dp_rank_override": false,
        });
        if pool.explicit_pods {
            // Pod-indexed hosts; vLLM picks hosts[rank / remote_dp_size_local].
            // Sending them disables vLLM's serve-config `remote_hosts` fallback
            // (`fill_remote_pod_from_config`), so a legacy single entry leaves
            // them out: it cannot tell a one-node pool from one whose other
            // nodes it does not list, and the serve config may.
            metadata["remote_hosts"] = json!(pool.hosts);
        }
        if !producer {
            metadata["is_request_leader"] = true.into();
        }
        metadata
    }
}

impl BackendAdapter for VllmMoriioWriteAdapter {
    fn profile(&self) -> PdProfile {
        PdProfile {
            flow: PdFlow::Push,
            owns_worker_request_id: true,
        }
    }

    /// Compatible P/D TP sizes are a deployment rule, checked against the
    /// static peers by config validation. A prefill pool with DP>1 takes its
    /// ranks in turn.
    fn prepare_pair(
        &self,
        prefill: &dyn Worker,
        decode: &dyn Worker,
    ) -> Result<PairCtx, AdapterError> {
        let prefill = self.pool(prefill)?;
        let decode = self.pool(decode)?;
        let prefill_dp_rank = match self.next_prefill_rank.get(&prefill.url) {
            Some(cursor) if prefill.dp_size > 1 => {
                cursor.fetch_add(1, Ordering::Relaxed) % prefill.dp_size
            }
            _ => 0,
        };
        Ok(Box::new(WritePair {
            transfer_id: format!("tx-{}", Uuid::new_v4()),
            prefill,
            decode,
            prefill_dp_rank,
        }))
    }

    fn inject_prefill_fields(&self, body: &mut Value, ctx: &PairCtx) -> Result<(), AdapterError> {
        require_moriio_servable_request(body)?;
        let ctx = pair(ctx)?;
        inject_prefill(body, &ctx.transfer_id)?;
        body["request_id"] = ctx.transfer_id.clone().into();
        let obj = body.as_object_mut().ok_or(AdapterError::BodyNotObject)?;
        obj.remove("data_parallel_rank");
        obj.insert(
            "kv_transfer_params".into(),
            Self::metadata(&ctx.decode, &ctx.transfer_id, true, 0),
        );
        Ok(())
    }

    fn inject_decode_fields(&self, body: &mut Value, ctx: &PairCtx) -> Result<(), AdapterError> {
        let ctx = pair(ctx)?;
        let obj = body.as_object_mut().ok_or(AdapterError::BodyNotObject)?;
        obj.remove("data_parallel_rank");
        obj.insert("request_id".into(), ctx.transfer_id.clone().into());
        obj.insert(
            "kv_transfer_params".into(),
            Self::metadata(&ctx.prefill, &ctx.transfer_id, false, ctx.prefill_dp_rank),
        );
        Ok(())
    }

    fn inject_batch_prefill_fields(
        &self,
        body: &mut Value,
        ctx: &PairCtx,
        batch_size: usize,
    ) -> Result<(), AdapterError> {
        if batch_size != 1 {
            return Err(AdapterError::UnsupportedRequest(
                "vLLM MoRI-IO P/D serves one prompt per request".into(),
            ));
        }
        self.inject_prefill_fields(body, ctx)
    }

    fn correlation_id(&self, ctx: &PairCtx) -> Option<String> {
        pair(ctx).ok().map(|ctx| ctx.transfer_id.clone())
    }

    fn prefill_dp_rank(&self, ctx: &PairCtx) -> Option<usize> {
        pair(ctx)
            .ok()
            .filter(|ctx| ctx.prefill.dp_size > 1)
            .map(|ctx| ctx.prefill_dp_rank)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{BasicWorkerBuilder, WorkerType};

    fn peer(url: &str, host: &str, port: u16, dp_size: usize) -> VllmMoriioPeer {
        VllmMoriioPeer {
            url: url.into(),
            host: host.into(),
            handshake_port: port,
            notify_port: port + 100,
            tp_size: 1,
            dp_size,
            ..Default::default()
        }
    }

    fn pool(peers: &[VllmMoriioPeer]) -> Arc<MoriioPeerPool> {
        group_moriio_peers(peers)
            .unwrap()
            .into_values()
            .next()
            .unwrap()
    }

    fn worker(url: &str, role: WorkerType) -> Box<dyn Worker> {
        Box::new(BasicWorkerBuilder::new(url).worker_type(role).build())
    }

    fn prefill_role() -> WorkerType {
        WorkerType::Prefill {
            bootstrap_port: None,
        }
    }

    /// WRITE's prefill leg finishes length-capped (min_tokens 1, ignore_eos, no
    /// stop or stop_token_ids), with or without client stop settings, while
    /// decode keeps the client's settings. The forcing comes from the shared
    /// `inject_prefill` that the Mooncake adapter also uses.
    #[test]
    fn write_prefill_leg_finishes_length_capped() {
        let ctx: PairCtx = Box::new(WritePair {
            transfer_id: "tx-test".into(),
            prefill: pool(&[peer("http://p:8000", "p", 6300, 1)]),
            decode: pool(&[peer("http://d:8000", "d", 6400, 1)]),
            prefill_dp_rank: 0,
        });
        let adapter = VllmMoriioWriteAdapter::new(Vec::new()).unwrap();
        let client = json!({"prompt": [1, 2, 3], "max_tokens": 64,
            "stop": ["\n"], "stop_token_ids": [7], "ignore_eos": false, "min_tokens": 0});
        let mut p = client.clone();
        adapter.inject_prefill_fields(&mut p, &ctx).unwrap();
        assert_eq!(p["min_tokens"], 1);
        assert_eq!(p["ignore_eos"], true);
        assert!(p.get("stop").is_none());
        assert!(p.get("stop_token_ids").is_none());
        let mut d = client.clone();
        adapter.inject_decode_fields(&mut d, &ctx).unwrap();
        for key in [
            "stop",
            "stop_token_ids",
            "ignore_eos",
            "min_tokens",
            "max_tokens",
        ] {
            assert_eq!(d[key], client[key], "decode changed {key}");
        }

        let mut bare = json!({"prompt": [1, 2, 3]});
        adapter.inject_prefill_fields(&mut bare, &ctx).unwrap();
        assert_eq!(bare["min_tokens"], 1);
        assert_eq!(bare["ignore_eos"], true);
    }

    /// WRITE refuses what its connector cannot serve before the prefill leg goes
    /// out: several completions, several prompts, or prompt embeds.
    #[test]
    fn write_refuses_requests_moriio_cannot_serve() {
        let ctx: PairCtx = Box::new(WritePair {
            transfer_id: "tx-test".into(),
            prefill: pool(&[peer("http://p:8000", "p", 6300, 1)]),
            decode: pool(&[peer("http://d:8000", "d", 6400, 1)]),
            prefill_dp_rank: 0,
        });
        let adapter = VllmMoriioWriteAdapter::new(Vec::new()).unwrap();
        for mut body in [
            json!({"prompt": "x", "n": 2}),
            json!({"prompt": "x", "best_of": 2}),
            json!({"prompt": ["a", "b"]}),
            json!({"prompt": "x", "prompt_embeds": "AAAA"}),
        ] {
            assert!(
                matches!(
                    adapter.inject_prefill_fields(&mut body, &ctx),
                    Err(AdapterError::UnsupportedRequest(_))
                ),
                "{body}"
            );
        }
    }

    #[test]
    fn write_supplies_both_peers_before_either_request_and_keeps_decode_generation() {
        let ctx: PairCtx = Box::new(WritePair {
            transfer_id: "tx-test".into(),
            prefill: pool(&[peer("http://p:8000", "p", 6300, 1)]),
            decode: pool(&[peer("http://d:8000", "d", 6400, 4)]),
            prefill_dp_rank: 0,
        });
        let adapter = VllmMoriioWriteAdapter::new(Vec::new()).unwrap();
        let original = json!({"messages":[{"role":"user","content":"hello"}],
            "stream":true,"stream_options":{"include_usage":true},
            "tools":[{"type":"function"}],"max_tokens":64,"stop":["end"],
            "data_parallel_rank":99,"kv_transfer_params":{"remote_host":"untrusted"}});
        let mut p = original.clone();
        let mut d = original.clone();
        adapter.inject_prefill_fields(&mut p, &ctx).unwrap();
        adapter.inject_decode_fields(&mut d, &ctx).unwrap();
        assert_eq!(p["kv_transfer_params"]["remote_host"], "d");
        // Legacy single entries leave the pods to the worker's serve config.
        assert!(p["kv_transfer_params"].get("remote_hosts").is_none());
        assert!(d["kv_transfer_params"].get("remote_hosts").is_none());
        assert_eq!(p["kv_transfer_params"]["remote_dp_size"], 4);
        assert_eq!(p["kv_transfer_params"]["remote_dp_size_local"], 4);
        assert!(p["kv_transfer_params"].get("is_request_leader").is_none());
        assert_eq!(d["kv_transfer_params"]["remote_host"], "p");
        assert_eq!(d["kv_transfer_params"]["remote_dp_size"], 1);
        assert_eq!(d["kv_transfer_params"]["remote_dp_rank"], 0);
        assert_eq!(d["kv_transfer_params"]["remote_dp_rank_override"], false);
        assert_eq!(d["kv_transfer_params"]["is_request_leader"], true);
        assert!(p["kv_transfer_params"]["remote_block_ids"].is_null());
        assert_eq!(p["request_id"], d["request_id"]);
        assert_eq!(p["request_id"], "tx-test");
        assert_eq!(p["max_tokens"], 1);
        assert_eq!(p["stream"], false);
        assert!(p.get("data_parallel_rank").is_none());
        assert!(d.get("data_parallel_rank").is_none());
        assert_eq!(
            adapter.prefill_dp_rank(&ctx),
            None,
            "DP=1 prefill is not pinned"
        );
        for key in [
            "messages",
            "stream",
            "stream_options",
            "tools",
            "max_tokens",
            "stop",
        ] {
            assert_eq!(d[key], original[key]);
        }
        assert!(adapter
            .inject_batch_prefill_fields(&mut p, &ctx, 2)
            .is_err());
    }

    /// P DEP4: each pair pins the next prefill rank, and D's notify target
    /// (`remote_dp_rank`) is the rank P was pinned to.
    #[test]
    fn write_prefill_dep4_round_robins_the_pinned_rank_into_decode_metadata() {
        let adapter = VllmMoriioWriteAdapter::new(vec![
            peer("http://p:8000", "p", 6300, 4),
            peer("http://d:8000", "d", 6400, 1),
        ])
        .unwrap();
        let p = worker("http://p:8000", prefill_role());
        let d = worker("http://d:8000", WorkerType::Decode);
        let mut ranks = Vec::new();
        for _ in 0..5 {
            let ctx = adapter.prepare_pair(p.as_ref(), d.as_ref()).unwrap();
            let mut body = json!({});
            adapter.inject_decode_fields(&mut body, &ctx).unwrap();
            let rank = adapter.prefill_dp_rank(&ctx).unwrap();
            assert_eq!(body["kv_transfer_params"]["remote_dp_rank"], rank);
            assert_eq!(body["kv_transfer_params"]["remote_dp_size"], 4);
            assert_eq!(body["kv_transfer_params"]["remote_dp_size_local"], 4);
            ranks.push(rank);
        }
        assert_eq!(ranks, [0, 1, 2, 3, 0]);
    }

    /// D DEP8 over 2x4 GPUs: P learns both decode pods, so it can write to a
    /// rank on the second node; P TP1 -> D TP8 and P TP4 -> D TP1 pair.
    #[test]
    fn write_decode_pool_over_two_nodes_and_heterogeneous_tp() {
        let node = |host: &str, start| VllmMoriioPeer {
            dp_size_local: Some(4),
            dp_start_rank: Some(start),
            ..peer("http://d:8000", host, 26004, 8)
        };
        let mut prefill = peer("http://p:8000", "p", 26000, 4);
        let adapter =
            VllmMoriioWriteAdapter::new(vec![prefill.clone(), node("n3", 4), node("n2", 0)])
                .unwrap();
        let p = worker("http://p:8000", prefill_role());
        let d = worker("http://d:8000/", WorkerType::Decode);
        let ctx = adapter.prepare_pair(p.as_ref(), d.as_ref()).unwrap();
        let mut body = json!({"prompt": [1, 2]});
        adapter.inject_prefill_fields(&mut body, &ctx).unwrap();
        let kv = &body["kv_transfer_params"];
        assert_eq!(kv["remote_hosts"], json!(["n2", "n3"]));
        assert_eq!(kv["remote_host"], "n2");
        assert_eq!(kv["remote_dp_size"], 8);
        assert_eq!(kv["remote_dp_size_local"], 4);
        assert_eq!(kv["remote_handshake_port"], 26004);

        // Compatible P/D TP sizes are relayed as each other's remote_tp_size.
        for (p_tp, d_tp) in [(1, 8), (4, 1)] {
            prefill.tp_size = p_tp;
            let mut decode = peer("http://d:8000", "d", 26004, 1);
            decode.tp_size = d_tp;
            let adapter = VllmMoriioWriteAdapter::new(vec![prefill.clone(), decode]).unwrap();
            let ctx = adapter.prepare_pair(p.as_ref(), d.as_ref()).unwrap();
            let (mut pb, mut db) = (json!({}), json!({}));
            adapter.inject_prefill_fields(&mut pb, &ctx).unwrap();
            adapter.inject_decode_fields(&mut db, &ctx).unwrap();
            assert_eq!(pb["kv_transfer_params"]["remote_tp_size"], d_tp);
            assert_eq!(db["kv_transfer_params"]["remote_tp_size"], p_tp);
        }
        let unknown = worker("http://other:8000", WorkerType::Decode);
        assert!(adapter.prepare_pair(p.as_ref(), unknown.as_ref()).is_err());
    }
}
