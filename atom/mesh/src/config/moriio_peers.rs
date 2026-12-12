// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! Static native vLLM MoRI-IO peer metadata (`--vllm-moriio-peers`).
//!
//! Every entry describes one node of one HTTP worker's DP pool. Entries that
//! share a `url` are assembled into a [`MoriioPeerPool`]. The rules below are
//! the ones vLLM's MoRIIOConnector (vLLM commit
//! [9c1d45c](https://github.com/vllm-project/vllm/commit/9c1d45c)) relies on
//! when it addresses a peer rank:
//!
//! * A remote rank `r` lives on pod `r / dp_size_local` and listens on
//!   `base_port + (r % dp_size_local) * tp_size + tp_rank`
//!   (`moriio_common.py` `fold_local_rank`/`pod_index`/`get_port_offset`).
//!   The connector receives one `remote_handshake_port`/`remote_notify_port`
//!   and a `remote_hosts` list indexed by pod, so every node of a pool must use
//!   the same base ports and the same local DP size, and nodes must hold
//!   contiguous rank blocks starting at 0.
//! * Peers are addressed by GLOBAL DP rank (`decode_rank` in the WRITE notify,
//!   the handshake loop over `range(remote_dp_size)`). Per-rank HTTP servers
//!   (vLLM external DP load balancing) cannot be described with a single base
//!   port per pod and are rejected.
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::VllmMoriioPeer;

/// One HTTP worker's MoRI-IO DP pool, assembled from its per-node entries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MoriioPeerPool {
    pub url: String,
    pub tp_size: usize,
    pub pp_size: usize,
    /// Global DP size (vLLM `data_parallel_size`).
    pub dp_size: usize,
    /// DP ranks per node (vLLM `data_parallel_size_local`), equal on every node.
    pub dp_size_local: usize,
    pub handshake_port: u16,
    pub notify_port: u16,
    /// Node hosts in pod order: `hosts[i]` owns ranks `i*L .. (i+1)*L`.
    pub hosts: Vec<String>,
    /// Whether the entries describe the pool's nodes (`dp_size_local` or
    /// `dp_start_rank` given, or several entries). A legacy single entry
    /// (ROCm/ATOM#3593 form) does not, so the router leaves `remote_hosts` to
    /// the worker's serve config (`fill_remote_pod_from_config`).
    pub explicit_pods: bool,
}

impl MoriioPeerPool {
    /// Whether the pool spans more than one node.
    pub fn multi_node(&self) -> bool {
        self.hosts.len() > 1
    }
}

/// The key under which a worker URL's pool is stored.
pub fn peer_url_key(url: &str) -> &str {
    url.trim_end_matches('/')
}

/// Whether vLLM's MoRI-IO TP mapping can pair these TP sizes: one must be a
/// multiple of the other (`get_moriio_remote_tp_rank`,
/// `validate_write_tp_topology`). Head-sharding limits for non-MLA models are
/// checked by vLLM itself, since the router does not know the model.
pub fn moriio_tp_compatible(prefill_tp: usize, decode_tp: usize) -> bool {
    let (small, large) = (prefill_tp.min(decode_tp), prefill_tp.max(decode_tp));
    small > 0 && large % small == 0
}

/// Assemble and validate the per-node entries into one pool per worker URL.
pub fn group_moriio_peers(
    peers: &[VllmMoriioPeer],
) -> Result<HashMap<String, Arc<MoriioPeerPool>>, String> {
    let mut by_url: HashMap<&str, Vec<&VllmMoriioPeer>> = HashMap::new();
    let mut order = Vec::new();
    for peer in peers {
        validate_entry(peer)?;
        let key = peer_url_key(&peer.url);
        let entries = by_url.entry(key).or_default();
        if entries.is_empty() {
            order.push(key);
        }
        entries.push(peer);
    }
    let mut pools = HashMap::new();
    for url in order {
        let pool = assemble(url, &by_url[url])?;
        pools.insert(url.to_string(), Arc::new(pool));
    }
    Ok(pools)
}

fn validate_entry(peer: &VllmMoriioPeer) -> Result<(), String> {
    let url = &peer.url;
    if peer.host.is_empty() || peer.host.contains('/') || peer.host.chars().any(char::is_whitespace)
    {
        return Err(format!("MoRI-IO peer {url}: host must be a bare address"));
    }
    let local = peer.dp_size_local.unwrap_or(peer.dp_size);
    let pp = peer.pp_size.unwrap_or(1);
    if peer.handshake_port == 0
        || peer.notify_port == 0
        || peer.tp_size == 0
        || peer.dp_size == 0
        || local == 0
        || pp == 0
    {
        return Err(format!(
            "MoRI-IO peer {url}: ports and TP/DP/PP sizes must be nonzero"
        ));
    }
    let start = peer.dp_start_rank.unwrap_or(0);
    if local > peer.dp_size
        || !start.is_multiple_of(local)
        || start
            .checked_add(local)
            .is_none_or(|end| end > peer.dp_size)
    {
        return Err(format!(
            "MoRI-IO peer {url}: dp_start_rank {start} with dp_size_local {local} must be a \
             multiple of dp_size_local inside dp_size {}",
            peer.dp_size
        ));
    }
    // vLLM binds base + pp*(tp*L) + dp_local*tp + tp_rank on each node.
    let span = peer
        .tp_size
        .checked_mul(local)
        .and_then(|span| span.checked_mul(pp))
        .filter(|span| *span <= usize::from(u16::MAX))
        .ok_or_else(|| format!("MoRI-IO peer {url}: rank port range is too large"))?;
    if usize::from(peer.handshake_port) + span - 1 > usize::from(u16::MAX)
        || usize::from(peer.notify_port) + span - 1 > usize::from(u16::MAX)
    {
        return Err(format!("MoRI-IO peer {url}: rank ports exceed 65535"));
    }
    Ok(())
}

fn assemble(url: &str, entries: &[&VllmMoriioPeer]) -> Result<MoriioPeerPool, String> {
    let first = entries[0];
    let local = first.dp_size_local.unwrap_or(first.dp_size);
    let pool_shape = |peer: &VllmMoriioPeer| {
        (
            peer.tp_size,
            peer.pp_size.unwrap_or(1),
            peer.dp_size,
            peer.dp_size_local.unwrap_or(peer.dp_size),
            peer.handshake_port,
            peer.notify_port,
        )
    };
    if entries
        .iter()
        .any(|peer| pool_shape(peer) != pool_shape(first))
    {
        return Err(format!(
            "MoRI-IO peer {url}: every node of a DP pool must declare the same tp_size, pp_size, \
             dp_size, dp_size_local, handshake_port and notify_port (vLLM addresses all pods \
             with one base port pair and folds ranks by one local DP size)"
        ));
    }
    let mut nodes: Vec<(usize, &str)> = entries
        .iter()
        .map(|peer| (peer.dp_start_rank.unwrap_or(0), peer.host.as_str()))
        .collect();
    nodes.sort_unstable();
    let covers = nodes.len() * local == first.dp_size
        && nodes
            .iter()
            .enumerate()
            .all(|(index, (start, _))| *start == index * local);
    if !covers {
        let external_lb = local == 1 && first.dp_size > 1 && nodes.len() == 1;
        return Err(if external_lb {
            format!(
                "MoRI-IO peer {url}: per-rank HTTP servers (vLLM external DP load balancing) \
                 are not supported; vLLM MoRI-IO addresses peers by global DP rank with one \
                 base port per node. Serve the DP pool from one API server (internal LB)"
            )
        } else {
            format!(
                "MoRI-IO peer {url}: node entries must cover global DP ranks 0..{} in blocks of \
                 dp_size_local={local}, each rank exactly once",
                first.dp_size
            )
        });
    }
    let mut hosts = HashSet::new();
    if !nodes.iter().all(|(_, host)| hosts.insert(*host)) {
        return Err(format!(
            "MoRI-IO peer {url}: each node of a DP pool needs a distinct host"
        ));
    }
    let explicit_pods = entries.len() > 1
        || entries
            .iter()
            .any(|peer| peer.dp_size_local.is_some() || peer.dp_start_rank.is_some());
    Ok(MoriioPeerPool {
        explicit_pods,
        url: url.to_string(),
        tp_size: first.tp_size,
        pp_size: first.pp_size.unwrap_or(1),
        dp_size: first.dp_size,
        dp_size_local: local,
        handshake_port: first.handshake_port,
        notify_port: first.notify_port,
        hosts: nodes
            .into_iter()
            .map(|(_, host)| host.to_string())
            .collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(
        url: &str,
        host: &str,
        dp: usize,
        local: Option<usize>,
        start: Option<usize>,
    ) -> VllmMoriioPeer {
        VllmMoriioPeer {
            url: url.into(),
            host: host.into(),
            handshake_port: 26004,
            notify_port: 27004,
            tp_size: 1,
            dp_size: dp,
            dp_size_local: local,
            dp_start_rank: start,
            pp_size: None,
        }
    }

    #[test]
    fn legacy_entry_is_a_single_node_pool() {
        let pools =
            group_moriio_peers(&[node("http://d:8000/", "10.0.0.2", 4, None, None)]).unwrap();
        let pool = &pools["http://d:8000"];
        assert_eq!((pool.dp_size, pool.dp_size_local), (4, 4));
        assert_eq!(pool.hosts, ["10.0.0.2"]);
        assert!(!pool.multi_node());
    }

    #[test]
    fn per_node_entries_assemble_a_spanning_pool_in_rank_order() {
        // Listed out of order; pods are ordered by dp_start_rank.
        let pools = group_moriio_peers(&[
            node("http://d:8000", "10.0.0.3", 8, Some(4), Some(4)),
            node("http://d:8000", "10.0.0.2", 8, Some(4), Some(0)),
        ])
        .unwrap();
        let pool = &pools["http://d:8000"];
        assert_eq!(pool.hosts, ["10.0.0.2", "10.0.0.3"]);
        assert_eq!((pool.dp_size, pool.dp_size_local), (8, 4));
        assert!(pool.multi_node());
    }

    #[test]
    fn spanning_pool_rejections_name_the_vllm_constraint() {
        let url = "http://d:8000";
        let cases: Vec<(&str, Vec<VllmMoriioPeer>)> = vec![
            ("one base port pair", {
                let mut second = node(url, "b", 8, Some(4), Some(4));
                second.handshake_port = 26008;
                vec![node(url, "a", 8, Some(4), Some(0)), second]
            }),
            (
                "one base port pair",
                vec![
                    node(url, "a", 8, Some(4), Some(0)),
                    node(url, "b", 8, Some(2), Some(4)),
                ],
            ),
            (
                "cover global DP ranks",
                vec![node(url, "a", 8, Some(4), Some(0))],
            ),
            (
                "cover global DP ranks",
                vec![
                    node(url, "a", 8, Some(4), Some(0)),
                    node(url, "b", 8, Some(4), Some(0)),
                ],
            ),
            (
                "distinct host",
                vec![
                    node(url, "a", 8, Some(4), Some(0)),
                    node(url, "a", 8, Some(4), Some(4)),
                ],
            ),
            (
                "external DP load balancing",
                vec![node(url, "a", 4, Some(1), Some(2))],
            ),
            (
                "multiple of dp_size_local",
                vec![node(url, "a", 8, Some(4), Some(2))],
            ),
            (
                "multiple of dp_size_local",
                vec![node(url, "a", 4, Some(8), None)],
            ),
            ("nonzero", vec![node(url, "a", 4, Some(0), None)]),
            // dp_start_rank + dp_size_local would overflow: rejected, no panic.
            (
                "multiple of dp_size_local",
                vec![node(url, "a", 8, Some(4), Some(usize::MAX - 3))],
            ),
        ];
        for (expected, peers) in cases {
            let error = group_moriio_peers(&peers).unwrap_err();
            assert!(error.contains(expected), "{expected}: {error}");
        }
    }

    #[test]
    fn port_range_counts_pipeline_stages() {
        let mut peer = node("http://p:8000", "a", 1, None, None);
        peer.tp_size = 4;
        peer.pp_size = Some(4);
        peer.handshake_port = u16::MAX - 15;
        peer.notify_port = 1000;
        assert!(group_moriio_peers(&[peer.clone()]).is_ok());
        peer.handshake_port += 1;
        assert!(group_moriio_peers(&[peer]).unwrap_err().contains("65535"));
    }

    #[test]
    fn tp_pairs_need_one_size_to_divide_the_other() {
        for (p, d) in [(1, 8), (4, 1), (4, 4), (2, 8)] {
            assert!(moriio_tp_compatible(p, d), "{p}->{d}");
        }
        for (p, d) in [(3, 4), (4, 6), (0, 4)] {
            assert!(!moriio_tp_compatible(p, d), "{p}->{d}");
        }
    }

    #[test]
    fn extended_json_parses_and_rejects_unknown_fields() {
        let peers: Vec<VllmMoriioPeer> = serde_json::from_str(
            r#"[{"url":"http://d:8000","host":"n2","handshake_port":26004,"notify_port":27004,
                "tp_size":1,"dp_size":8,"dp_size_local":4,"dp_start_rank":0},
               {"url":"http://d:8000","host":"n3","handshake_port":26004,"notify_port":27004,
                "tp_size":1,"dp_size":8,"dp_size_local":4,"dp_start_rank":4,"pp_size":1}]"#,
        )
        .unwrap();
        assert_eq!(
            group_moriio_peers(&peers).unwrap()["http://d:8000"]
                .hosts
                .len(),
            2
        );
        assert!(serde_json::from_str::<Vec<VllmMoriioPeer>>(
            r#"[{"url":"u","host":"h","handshake_port":1,"notify_port":2,"tp_size":1,"dp_size":1,"rank":0}]"#
        )
        .is_err());
    }
}
