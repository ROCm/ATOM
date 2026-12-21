//! A scripted `dp_session` trace whose decisions are digested, to pin them across versions.
//! The digest constant is the one 323537638f gave (this file run on that tree).

use std::sync::Arc;

use super::{LoadBalancingPolicy, SelectWorkerInfo, SessionAffinityPolicy};
use crate::core::{
    steps::worker::local::{MAX_NUM_SEQS_LABEL, MAX_POOL_TOKENS_LABEL},
    DPAwareWorkerBuilder, Worker, WorkerLoadGuard, WorkerType,
};
use crate::routers::comm::header_utils::PARENT_SESSION_HEADER;

/// `dp_session(true, 4)`'s digest of [`off_trace`] at 323537638f.
pub(crate) const OFF_TRACE_DIGEST_323537638F: u64 = 0x992a_a545_6b62_a854;

pub(crate) struct Xorshift(pub u64);

impl Xorshift {
    pub(crate) fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    pub(crate) fn below(&mut self, bound: u64) -> u64 {
        self.next() % bound
    }
}

/// 2,000 requests over 16 ranks: sessions, children, sends, ends, failures, each rank's (load,
/// KV) distinct; the digest of the (rank, branch) sequence and the count of each branch.
pub(crate) async fn off_trace(
    policy: &dyn LoadBalancingPolicy,
) -> (u64, Vec<(&'static str, usize)>) {
    const RANKS: usize = 16;
    const POOL: u64 = 20_000_000_000;
    let labels: std::collections::HashMap<_, _> = [
        (MAX_NUM_SEQS_LABEL.to_string(), "32".to_string()),
        (MAX_POOL_TOKENS_LABEL.to_string(), POOL.to_string()),
    ]
    .into();
    let ranks: Vec<Arc<dyn Worker>> = (0..RANKS)
        .map(|rank| {
            let worker = DPAwareWorkerBuilder::new("grpc://decode:8000", rank, RANKS)
                .worker_type(WorkerType::Decode)
                .labels(labels.clone())
                .build();
            Arc::new(worker) as Arc<dyn Worker>
        })
        .collect();
    // One distinct request held on each rank for the whole trace, so no two start equal.
    let _base: Vec<WorkerLoadGuard> = ranks
        .iter()
        .enumerate()
        .map(|(rank, worker)| {
            WorkerLoadGuard::new(worker.clone(), None).with_kv_tokens(1_000 + 7_919 * rank)
        })
        .collect();
    let mut rng = Xorshift(0x9E37_79B9_7F4A_7C15);
    let mut prompts: Vec<usize> = Vec::new();
    let mut parents: Vec<Option<usize>> = Vec::new();
    let mut inflight: Vec<(WorkerLoadGuard, bool, usize, usize)> = Vec::new();
    let (mut digest, mut counts) = (
        0xcbf2_9ce4_8422_2325u64,
        Vec::<(&'static str, usize)>::new(),
    );
    let mut planned = 0;
    while planned < 2_000 {
        // A light load, then past every seat, then light again.
        let target = if (300..1_600).contains(&planned) {
            820
        } else {
            120
        };
        let roll = rng.below(100);
        if inflight.len() < target && roll < 60 {
            let session = if prompts.is_empty() || rng.below(100) < 12 {
                let parent = (!prompts.is_empty() && rng.below(100) < 30)
                    .then(|| rng.below(prompts.len() as u64) as usize);
                prompts.push(0);
                parents.push(parent);
                prompts.len() - 1
            } else {
                rng.below(prompts.len() as u64) as usize
            };
            prompts[session] += 1 + rng.below(400) as usize;
            let mut headers = http::HeaderMap::new();
            headers.insert("x-correlation-id", format!("s{session}").parse().unwrap());
            if let Some(parent) = parents[session] {
                headers.insert(PARENT_SESSION_HEADER, format!("s{parent}").parse().unwrap());
            }
            let loads: Vec<_> = ranks.iter().map(|r| (r.load(), r.kv_tokens())).collect();
            for (i, load) in loads.iter().enumerate() {
                assert!(
                    !loads[..i].contains(load),
                    "a (load, KV) tie at decision {planned}"
                );
            }
            let tokens = vec![0u32; prompts[session]];
            let info = SelectWorkerInfo {
                headers: Some(&headers),
                tokens: Some(&tokens),
                ..Default::default()
            };
            let (selected, decision) = policy.select_with_decision(&ranks, &info).await;
            let rank = selected.expect("a rank");
            for byte in (rank as u64)
                .to_le_bytes()
                .into_iter()
                .chain(decision.branch.bytes())
            {
                digest = (digest ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
            }
            match counts
                .iter_mut()
                .find(|(branch, _)| *branch == decision.branch)
            {
                Some((_, count)) => *count += 1,
                None => counts.push((decision.branch, 1)),
            }
            let kv = 100_000_000 + rng.below(900_000_000) as usize;
            let guard = WorkerLoadGuard::new(ranks[rank].clone(), None)
                .with_kv_tokens(kv)
                .unsent();
            inflight.push((guard, false, rank, session));
            planned += 1;
        } else if !inflight.is_empty() {
            let at = rng.below(inflight.len() as u64) as usize;
            if !inflight[at].1 {
                inflight[at].0.sent();
                inflight[at].1 = true;
            } else if roll < 20 {
                let (_, _, rank, session) = inflight.swap_remove(at);
                if rng.below(100) < 4 {
                    let mut headers = http::HeaderMap::new();
                    headers.insert("x-correlation-id", format!("s{session}").parse().unwrap());
                    policy.on_dispatch_failed(Some(&headers), &ranks[rank]);
                }
            }
        }
    }
    counts.sort();
    (digest, counts)
}

#[tokio::test]
async fn dp_session_decides_the_off_trace_as_323537638f_did() {
    let (digest, counts) = off_trace(&SessionAffinityPolicy::dp_session(true, 4)).await;
    for branch in ["full", "hit", "inherit", "new", "overflow", "rebind"] {
        assert!(
            counts.iter().any(|(b, n)| *b == branch && *n > 0),
            "{counts:?}"
        );
    }
    assert_eq!(
        digest, OFF_TRACE_DIGEST_323537638F,
        "{digest:#x} {counts:?}"
    );
}
