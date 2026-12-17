// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! Native vLLM MoRI-IO READ using explicit, producer-returned metadata.
//!
//! The prefill leg runs on whichever DP rank vLLM's internal load balancer picks
//! and returns that rank (`remote_dp_rank`, global, `remote_dp_rank_override`)
//! in its `kv_transfer_params` (`moriio_connector.py` `request_finished`). The
//! decode consumer then handshakes every prefill rank `0..remote_dp_size` at
//! `remote_host` and reads/releases rank `r` at `base + r*tp + tp_rank`, with no
//! pod folding (`_eager_handshake_all_dp_ranks`, `_read_blocks`). Prefill DP>1
//! therefore works only for a pool on one node (`remote_dp_size_local` equal to
//! `remote_dp_size`, or the `0` external-DP sentinel); a pool spanning nodes or
//! per-rank external-LB servers (`remote_dp_size_local == 1`) is rejected.
//! Prefill DP>1 has not run against vLLM's MoRIIOConnector yet, so
//! `validate_decode_kv` refuses it for now (as config validation refuses a
//! declared prefill DP pool); the refusal is lifted when a hardware run covers it.
use std::collections::HashMap;
use std::sync::Arc;

use parking_lot::Mutex;

use serde_json::Value;
use uuid::Uuid;

use super::super::types::AdapterError;
use super::{
    prefill_kv,
    vllm::{inject_prefill, require_moriio_servable_request},
    BackendAdapter, PairCtx, PdFlow, PdProfile,
};
use crate::config::{
    moriio_peers::{group_moriio_peers, moriio_tp_compatible, peer_url_key, MoriioPeerPool},
    VllmMoriioPeer,
};
use crate::core::Worker;

/// Prefill servers whose reported DP pool READ cannot address, by base URL,
/// with the reason. Topology is static for a run of the router.
type UnreadablePrefills = Arc<Mutex<HashMap<String, String>>>;

/// Optional static peers (`--vllm-moriio-peers`) only cross-check the topology.
#[derive(Debug, Default)]
pub struct VllmMoriioAdapter {
    pools: HashMap<String, Arc<MoriioPeerPool>>,
    /// A rejected pool is only seen in a prefill's answer, after the producer
    /// deferred freeing its blocks until READ's abort timeout. Later requests to
    /// that prefill fail before dispatch instead of holding more blocks.
    unreadable: UnreadablePrefills,
}

#[derive(Debug)]
struct MoriioPairCtx {
    transfer_id: String,
    /// The selected prefill's declared pool, when peers were given.
    prefill: Option<Arc<MoriioPeerPool>>,
    /// The selected decode's declared TP size, when peers were given.
    decode_tp_size: Option<usize>,
    prefill_url: String,
    unreadable: UnreadablePrefills,
}

impl MoriioPairCtx {
    /// Records that READ cannot use this prefill and returns `reason`. Only
    /// reasons fixed by the prefill's deployment (its DP pool layout, its
    /// reported TP/DP against its declared peer) are recorded; malformed or
    /// per-request metadata is not.
    fn unreadable(&self, reason: String) -> String {
        self.unreadable
            .lock()
            .insert(self.prefill_url.clone(), reason.clone());
        reason
    }
}

fn downcast(ctx: &PairCtx) -> Result<&MoriioPairCtx, AdapterError> {
    ctx.downcast_ref().ok_or(AdapterError::CtxTypeMismatch)
}

fn as_count(kv: &Value, key: &str) -> Option<u64> {
    kv[key].as_u64()
}

impl VllmMoriioAdapter {
    pub fn new(peers: &[VllmMoriioPeer]) -> Result<Self, String> {
        Ok(Self {
            pools: group_moriio_peers(peers)?,
            unreadable: UnreadablePrefills::default(),
        })
    }

    /// Fail closed before D can fall back to local prefill or read the wrong peer.
    /// Keep the complete object, including grouped/hybrid block IDs and extension fields.
    fn validate_decode_kv(kv: &Value, ctx: &PairCtx) -> Result<(), String> {
        let ctx = downcast(ctx).map_err(|e| e.to_string())?;
        let obj = kv
            .as_object()
            .ok_or("kv_transfer_params must be an object")?;
        if kv["transfer_id"].as_str() != Some(&ctx.transfer_id)
            || kv["do_remote_prefill"] != true
            || kv["do_remote_decode"] != false
        {
            return Err(
                "MoRI-IO READ requires matching transfer_id and remote-prefill flags".into(),
            );
        }
        for key in ["remote_engine_id", "remote_host"] {
            if obj
                .get(key)
                .and_then(Value::as_str)
                .is_none_or(|s| s.trim().is_empty())
            {
                return Err(format!("MoRI-IO READ requires nonempty {key}"));
            }
        }
        for key in ["remote_handshake_port", "remote_notify_port"] {
            // vLLM returns configured ports verbatim; srt-slurm supplies strings.
            let port = kv[key].as_u64().or_else(|| kv[key].as_str()?.parse().ok());
            if !port.is_some_and(|p| (1..=65535).contains(&p)) {
                return Err(format!("invalid MoRI-IO {key}"));
            }
        }
        let tp_size = as_count(kv, "tp_size").filter(|size| *size > 0);
        let dp_size = as_count(kv, "remote_dp_size").filter(|size| *size > 0);
        let (Some(tp_size), Some(dp_size)) = (tp_size, dp_size) else {
            return Err("MoRI-IO READ requires explicit TP and DP metadata".into());
        };
        if as_count(kv, "remote_dp_rank").is_none_or(|rank| rank >= dp_size)
            || kv["remote_dp_rank_override"] != true
        {
            return Err(
                "MoRI-IO READ requires the producer's own DP rank (remote_dp_rank < remote_dp_size, remote_dp_rank_override)".into(),
            );
        }
        match as_count(kv, "remote_dp_size_local") {
            // vLLM's default: unset (0) means `remote_dp_size`, one node holds
            // the whole pool. The consumer reads it the same way.
            Some(0) => {}
            Some(local) if local == dp_size => {}
            Some(local) => {
                return Err(ctx.unreadable(format!(
                    "MoRI-IO READ cannot read from a prefill DP pool that spans nodes or uses \
                     per-rank servers (remote_dp_size={dp_size}, remote_dp_size_local={local}): \
                     vLLM's READ consumer addresses every prefill rank at remote_host with \
                     global-rank ports"
                )));
            }
            // A producer that does not report its local DP size never will.
            None => return Err(ctx.unreadable("MoRI-IO READ requires remote_dp_size_local".into())),
        }
        if dp_size > 1 {
            // Addressable (see the module docs), but not yet run against vLLM's
            // MoRIIOConnector: refused until a hardware run covers it, as config
            // validation refuses a declared prefill DP pool.
            return Err(format!(
                "MoRI-IO READ from a prefill DP pool (remote_dp_size={dp_size}) is not yet \
                 validated on hardware with vLLM's MoRIIOConnector, so the router refuses it \
                 until a run covers it"
            ));
        }
        if let Some(pool) = &ctx.prefill {
            if tp_size != pool.tp_size as u64 || dp_size != pool.dp_size as u64 {
                return Err(ctx.unreadable(format!(
                    "MoRI-IO READ prefill reported TP {tp_size}/DP {dp_size}, but its declared \
                     peer is TP {}/DP {}",
                    pool.tp_size, pool.dp_size
                )));
            }
        }
        // Not recorded: with declared peers, startup checks every declared P/D TP
        // pair and the prefill's reported TP equals its declared one (above), so
        // this fails only for a pair startup would have rejected.
        if let Some(decode_tp) = ctx.decode_tp_size {
            if !moriio_tp_compatible(tp_size as usize, decode_tp) {
                return Err(format!(
                    "MoRI-IO READ cannot pair prefill TP {tp_size} with decode TP {decode_tp}"
                ));
            }
        }
        let groups = kv["remote_block_ids"]
            .as_array()
            .ok_or("remote_block_ids must be grouped")?;
        if groups.is_empty()
            || !groups.iter().all(|group| {
                group
                    .as_array()
                    .is_some_and(|ids| ids.iter().all(|id| id.as_u64().is_some()))
            })
        {
            return Err("remote_block_ids must contain groups of nonnegative integers".into());
        }
        Ok(())
    }
}

impl BackendAdapter for VllmMoriioAdapter {
    fn profile(&self) -> PdProfile {
        PdProfile {
            flow: PdFlow::PullAfterPrefill,
            owns_worker_request_id: true,
        }
    }

    /// Worker DP and TP are deployment rules, checked by config validation
    /// (no DP-aware workers; compatible peer TP sizes). vLLM's internal DP
    /// load balancer picks P's rank, and P reports it in its metadata. A
    /// prefill whose metadata showed a pool READ cannot address is refused.
    fn prepare_pair(
        &self,
        prefill: &dyn Worker,
        decode: &dyn Worker,
    ) -> Result<PairCtx, AdapterError> {
        let prefill_url = peer_url_key(prefill.base_url()).to_string();
        if let Some(reason) = self.unreadable.lock().get(&prefill_url) {
            return Err(AdapterError::UnsupportedTopology(reason.clone()));
        }
        let pool = |w: &dyn Worker| self.pools.get(peer_url_key(w.base_url())).cloned();
        Ok(Box::new(MoriioPairCtx {
            transfer_id: format!("xfer-{}", Uuid::new_v4()),
            prefill: pool(prefill),
            decode_tp_size: pool(decode).map(|pool| pool.tp_size),
            prefill_url,
            unreadable: self.unreadable.clone(),
        }))
    }

    fn inject_prefill_fields(&self, body: &mut Value, ctx: &PairCtx) -> Result<(), AdapterError> {
        require_moriio_servable_request(body)?;
        inject_prefill(body, &downcast(ctx)?.transfer_id)?;
        // inject_prefill forces the length-capped finish the producer needs to
        // return transferable blocks (FINISHED_LENGTH_CAPPED).
        body["request_id"] = downcast(ctx)?.transfer_id.clone().into();
        let obj = body.as_object_mut().ok_or(AdapterError::BodyNotObject)?;
        // A caller's DP rank is dropped on both legs, as in WRITE: the router
        // places P and D, and P's actual rank reaches D in the READ metadata.
        obj.remove("data_parallel_rank");
        Ok(())
    }

    fn inject_decode_fields(&self, body: &mut Value, ctx: &PairCtx) -> Result<(), AdapterError> {
        let ctx = downcast(ctx)?;
        let obj = body.as_object_mut().ok_or(AdapterError::BodyNotObject)?;
        obj.remove("kv_transfer_params");
        obj.remove("data_parallel_rank");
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
            return Err(AdapterError::UnsupportedRequest(
                "vLLM MoRI-IO P/D serves one prompt per request".into(),
            ));
        }
        self.inject_prefill_fields(body, ctx)
    }

    fn correlation_id(&self, ctx: &PairCtx) -> Option<String> {
        downcast(ctx).ok().map(|ctx| ctx.transfer_id.clone())
    }

    /// P's params, unchanged, once they name this transfer and P's peer.
    fn decode_kv_from_prefill(
        &self,
        prefill_body: &Value,
        ctx: &PairCtx,
    ) -> Result<Value, AdapterError> {
        let kv = prefill_kv(prefill_body)?;
        Self::validate_decode_kv(&kv, ctx).map_err(AdapterError::InvalidPrefillKv)?;
        Ok(kv)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn context() -> PairCtx {
        Box::new(MoriioPairCtx {
            transfer_id: "xfer-test".into(),
            prefill: None,
            decode_tp_size: None,
            prefill_url: "http://p:8000".into(),
            unreadable: UnreadablePrefills::default(),
        })
    }

    fn metadata() -> Value {
        json!({"transfer_id": "xfer-test", "do_remote_prefill": true,
            "do_remote_decode": false, "remote_engine_id": "producer",
            "remote_host": "10.0.0.1", "remote_handshake_port": "7000",
            "remote_notify_port": 7100, "tp_size": 4, "remote_dp_size": 1,
            "remote_dp_size_local": 1, "remote_dp_rank": 0,
            "remote_dp_rank_override": true, "remote_block_ids": [[1, 2], [], [9]],
            "extension": {"preserve": true}})
    }

    #[test]
    fn moriio_preserves_grouped_metadata_and_empty_prefix_hit_groups() {
        let mut kv = metadata();
        let before = kv.clone();
        VllmMoriioAdapter::validate_decode_kv(&kv, &context()).unwrap();
        assert_eq!(kv, before);
        kv["remote_block_ids"] = json!([[], []]);
        kv["remote_dp_size_local"] = json!(0);
        VllmMoriioAdapter::validate_decode_kv(&kv, &context()).unwrap();
    }

    #[test]
    fn moriio_rejects_missing_or_malformed_fields() {
        let original = metadata();
        for key in original
            .as_object()
            .unwrap()
            .keys()
            .filter(|k| *k != "extension")
        {
            let mut kv = original.clone();
            kv.as_object_mut().unwrap().remove(key);
            assert!(
                VllmMoriioAdapter::validate_decode_kv(&kv, &context()).is_err(),
                "{key}"
            );
        }
        for (key, bad) in [
            ("transfer_id", json!("another")),
            ("remote_host", json!("")),
            ("remote_handshake_port", json!(65536)),
            ("remote_notify_port", json!(0)),
            ("remote_block_ids", json!([1, 2])),
            ("remote_block_ids", json!([[-1]])),
            ("remote_block_ids", json!([])),
            ("remote_block_ids", json!([[true]])),
            ("remote_dp_rank", json!(1)),
            ("remote_dp_size", json!(2)),
            ("remote_dp_size_local", json!(2)),
            ("tp_size", json!(0)),
            ("remote_dp_rank_override", json!(false)),
            ("do_remote_prefill", json!(false)),
        ] {
            let mut kv = original.clone();
            kv[key] = bad;
            assert!(
                VllmMoriioAdapter::validate_decode_kv(&kv, &context()).is_err(),
                "{key}"
            );
        }
    }

    /// READ's prefill leg finishes length-capped (min_tokens 1, ignore_eos, no
    /// stop or stop_token_ids), with or without client stop settings, while
    /// decode keeps the client's settings. The forcing comes from the shared
    /// `inject_prefill` that the Mooncake adapter also uses.
    #[test]
    fn read_prefill_leg_finishes_length_capped() {
        let adapter = VllmMoriioAdapter::default();
        let client = json!({"prompt": [1, 2, 3], "max_tokens": 64,
            "stop": ["\n"], "stop_token_ids": [7], "ignore_eos": false, "min_tokens": 0});
        let mut p = client.clone();
        adapter.inject_prefill_fields(&mut p, &context()).unwrap();
        assert_eq!(p["min_tokens"], 1);
        assert_eq!(p["ignore_eos"], true);
        assert!(p.get("stop").is_none());
        assert!(p.get("stop_token_ids").is_none());
        let mut d = client.clone();
        adapter.inject_decode_fields(&mut d, &context()).unwrap();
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
        adapter
            .inject_prefill_fields(&mut bare, &context())
            .unwrap();
        assert_eq!(bare["min_tokens"], 1);
        assert_eq!(bare["ignore_eos"], true);
    }

    #[test]
    fn moriio_prefill_caps_generation_without_changing_decode() {
        let adapter = VllmMoriioAdapter::default();
        let original = json!({"messages": [{"role":"user","content":"test"}],
            "tools": [{"type":"function"}], "stream": true, "stream_options": {"include_usage":true},
            "max_tokens": 100, "max_completion_tokens": 100, "min_tokens": 10,
            "stop": ["end"], "stop_token_ids": [2], "kv_transfer_params": {"untrusted":true},
            "data_parallel_rank": 3});
        let mut p = original.clone();
        let mut d = original.clone();
        adapter.inject_prefill_fields(&mut p, &context()).unwrap();
        adapter.inject_decode_fields(&mut d, &context()).unwrap();
        assert_eq!(p["max_tokens"], 1);
        assert_eq!(p["max_completion_tokens"], 1);
        assert_eq!(p["min_tokens"], 1);
        assert_eq!(p["ignore_eos"], true);
        assert_eq!(p["stream"], false);
        assert!(p.get("stream_options").is_none());
        assert!(p.get("stop").is_none());
        assert!(p.get("stop_token_ids").is_none());
        assert!(p.get("data_parallel_rank").is_none());
        assert_eq!(p["kv_transfer_params"]["transfer_id"], "xfer-test");
        let mut expected = original;
        expected["request_id"] = json!("xfer-test");
        let obj = expected.as_object_mut().unwrap();
        obj.remove("kv_transfer_params");
        // The caller's DP rank is dropped on both legs, as in WRITE.
        obj.remove("data_parallel_rank");
        assert_eq!(d, expected);
        assert!(adapter
            .inject_batch_prefill_fields(&mut p, &context(), 2)
            .is_err());
        for mut invalid in [
            json!({"n": 2}),
            json!({"best_of": 2}),
            json!({"prompt": ["a", "b"]}),
        ] {
            assert!(adapter
                .inject_prefill_fields(&mut invalid, &context())
                .is_err());
        }
    }

    /// P DEP4 on one node is well formed (any reported rank), but no hardware run
    /// covers it yet, so it is refused for now; a malformed pool still gets its
    /// own error (`moriio_read_rejects_spanning_or_external_lb_prefill_and_bad_ranks`).
    #[test]
    fn moriio_read_refuses_single_node_prefill_dp_pool_until_validated() {
        for (local, rank) in [(4, 0), (4, 3), (0, 3)] {
            let mut kv = metadata();
            kv["remote_dp_size"] = json!(4);
            kv["remote_dp_size_local"] = json!(local);
            kv["remote_dp_rank"] = json!(rank);
            let error = VllmMoriioAdapter::validate_decode_kv(&kv, &context()).unwrap_err();
            assert!(error.contains("not yet validated on hardware"), "{error}");
        }
    }

    #[test]
    fn moriio_read_rejects_spanning_or_external_lb_prefill_and_bad_ranks() {
        for (dp, local, rank, expected) in [
            (8, 4, 5, "spans nodes"),
            (4, 1, 2, "per-rank servers"),
            (4, 4, 4, "remote_dp_rank < remote_dp_size"),
        ] {
            let mut kv = metadata();
            kv["remote_dp_size"] = json!(dp);
            kv["remote_dp_size_local"] = json!(local);
            kv["remote_dp_rank"] = json!(rank);
            let error = VllmMoriioAdapter::validate_decode_kv(&kv, &context()).unwrap_err();
            assert!(error.contains(expected), "{expected}: {error}");
        }
    }

    /// Deployment-fixed rejections mark the prefill unreadable; per-request
    /// ones (a bad rank, malformed blocks) do not.
    #[test]
    fn moriio_read_remembers_only_deployment_fixed_rejections() {
        let adapter = VllmMoriioAdapter::new(&[]).unwrap();
        let worker = |url: &str| {
            crate::core::BasicWorkerBuilder::new(url)
                .worker_type(crate::core::WorkerType::Decode)
                .build()
        };
        let (p, d) = (worker("http://p:8000"), worker("http://d:8000"));
        let pair = || adapter.prepare_pair(&p, &d);
        let metadata_for = |ctx: &PairCtx| {
            let mut kv = metadata();
            kv["transfer_id"] = json!(downcast(ctx).unwrap().transfer_id.clone());
            kv
        };

        let ctx = pair().unwrap();
        let mut kv = metadata_for(&ctx);
        kv["remote_dp_rank"] = json!(5);
        assert!(VllmMoriioAdapter::validate_decode_kv(&kv, &ctx).is_err());
        let mut kv = metadata_for(&ctx);
        kv["remote_block_ids"] = json!("bad");
        assert!(VllmMoriioAdapter::validate_decode_kv(&kv, &ctx).is_err());
        let ctx = pair().expect("per-request rejections are not remembered");

        let mut kv = metadata_for(&ctx);
        kv.as_object_mut().unwrap().remove("remote_dp_size_local");
        assert!(VllmMoriioAdapter::validate_decode_kv(&kv, &ctx).is_err());
        let Err(AdapterError::UnsupportedTopology(reason)) = pair() else {
            panic!("a prefill without remote_dp_size_local should be remembered");
        };
        assert!(reason.contains("remote_dp_size_local"), "{reason}");
    }

    #[test]
    fn moriio_read_checks_declared_peers_and_tp_pairing() {
        let node = |url: &str, tp, dp| VllmMoriioPeer {
            url: url.into(),
            host: "h".into(),
            handshake_port: 7000,
            notify_port: 7100,
            tp_size: tp,
            dp_size: dp,
            ..Default::default()
        };
        let adapter =
            VllmMoriioAdapter::new(&[node("http://p:8000", 4, 1), node("http://d:8000", 1, 4)])
                .unwrap();
        let worker = |url: &str| {
            crate::core::BasicWorkerBuilder::new(url)
                .worker_type(crate::core::WorkerType::Decode)
                .build()
        };
        let ctx = adapter
            .prepare_pair(&worker("http://p:8000"), &worker("http://d:8000"))
            .unwrap();
        let transfer = downcast(&ctx).unwrap().transfer_id.clone();
        let mut kv = metadata();
        kv["transfer_id"] = json!(transfer);
        // P TP4 -> D TP1 (DEP4) matches the declared peers.
        VllmMoriioAdapter::validate_decode_kv(&kv, &ctx).unwrap();
        kv["tp_size"] = json!(2);
        let error = VllmMoriioAdapter::validate_decode_kv(&kv, &ctx).unwrap_err();
        assert!(error.contains("declared"), "{error}");
        // The mismatch is fixed by the prefill's deployment: later pairs with
        // that prefill fail before dispatch.
        let Err(AdapterError::UnsupportedTopology(reason)) =
            adapter.prepare_pair(&worker("http://p:8000"), &worker("http://d:8000"))
        else {
            panic!("the prefill should be remembered as unreadable");
        };
        assert!(reason.contains("declared"), "{reason}");

        let indivisible = Box::new(MoriioPairCtx {
            transfer_id: "xfer-test".into(),
            prefill: None,
            decode_tp_size: Some(3),
            prefill_url: "http://p:8000".into(),
            unreadable: UnreadablePrefills::default(),
        }) as PairCtx;
        let error = VllmMoriioAdapter::validate_decode_kv(&metadata(), &indivisible).unwrap_err();
        assert!(error.contains("cannot pair"), "{error}");
    }
}
