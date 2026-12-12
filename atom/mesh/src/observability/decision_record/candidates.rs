// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! The candidates a `decision` row lists. A policy leaves what it weighed of every
//! candidate as numbers; the row names and writes at most the record's cap of them,
//! so that a large pool costs a request no string and no allocation per candidate
//! that is not written. Of a large pool no policy weighed, the row reads the workers
//! it lists and no other.

use std::sync::Arc;

use serde::Serialize;

use crate::{core::Worker, policies::CandidateDetail};

/// A candidate as a `decision` row lists it. What the policy does not know of it is
/// left out.
#[derive(Debug, Serialize)]
pub(crate) struct Candidate {
    /// `url@rank`, or `url` for a worker without DP ranks.
    pub unit: String,
    /// Healthy, and its circuit not open, when the policy weighed it.
    pub healthy: bool,
    pub active: usize,
    pub inflight_prefill: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cost: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub store: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub predicted: Option<u64>,
}

impl Candidate {
    /// `worker` as the policy `weighed` it.
    pub(super) fn of(worker: &dyn Worker, weighed: &CandidateDetail) -> Self {
        Self {
            unit: worker.url().to_string(),
            healthy: weighed.healthy,
            active: weighed.active,
            inflight_prefill: weighed.inflight_prefill,
            cost: weighed.cost,
            gpu: weighed.gpu,
            store: weighed.store,
            predicted: weighed.predicted,
        }
    }
}

/// The candidates of a row, cut to the record's cap.
pub(super) struct Listed {
    pub candidates: Vec<Candidate>,
    /// If the row lists fewer: how many the policy weighed, or of a policy that
    /// weighed none, how many it was given.
    pub total: Option<usize>,
    /// Where in `candidates` the last one stands that the cut let in for its rank
    /// alone: it gives way if the request is sent to a unit the cut left out.
    pub spare: Option<usize>,
}

/// Lists `workers` as a policy `weighed` them, or with their load alone where it left
/// nothing: all of them up to `cap` (0: however many). Of more, whatever the cap:
/// those at the indices `keep`, the one the policy counts the most reusable tokens
/// for, and the healthy one whose device cache holds the most of the prompt. Then,
/// up to `cap`, the ones of the lowest cost. A policy that weighs no cost adds none:
/// nothing reads its others, and to rank a pool that no policy weighed by its load
/// would read every worker of it. The list is in the order of `workers`.
pub(super) fn list(
    workers: &[Arc<dyn Worker>],
    weighed: &[CandidateDetail],
    keep: &[usize],
    cap: usize,
) -> Listed {
    let total = match weighed.is_empty() {
        true => workers.len(),
        false => weighed.len(),
    };
    let load = |at: usize| CandidateDetail::of(at, workers[at].as_ref());
    let named = |weighed: &CandidateDetail| Candidate::of(workers[weighed.index].as_ref(), weighed);
    if cap == 0 || total <= cap {
        let candidate = |at: usize| named(&weighed.get(at).copied().unwrap_or_else(|| load(at)));
        return Listed {
            candidates: (0..total).map(candidate).collect(),
            total: None,
            spare: None,
        };
    }
    // The lower cost first, and a candidate the policy gave none last.
    let cheaper = |a: &CandidateDetail, b: &CandidateDetail| match (a.cost, b.cost) {
        (Some(a), Some(b)) => a < b,
        (a, b) => a.is_some() && b.is_none(),
    };
    // How many the row takes for their cost: none where the policy weighs no cost.
    let costs = weighed.iter().any(|weighed| weighed.cost.is_some());
    let fill = if costs { cap } else { 0 };
    let mut kept: Vec<CandidateDetail> = Vec::with_capacity(fill.max(keep.len() + 2));
    let mut richest: Option<CandidateDetail> = None;
    // The healthy one with the longest hit on its device: of tiered candidates it
    // may be another than the richest.
    let mut longest: Option<CandidateDetail> = None;
    let device = |candidate: &CandidateDetail| candidate.gpu.unwrap_or(0);
    // The `fill` cheapest of all, cheapest first, and of equals the earlier.
    let mut ranked: Vec<CandidateDetail> = Vec::with_capacity(fill);
    for candidate in weighed {
        if keep.contains(&candidate.index) {
            kept.push(*candidate);
        }
        if candidate.reusable() > richest.map_or(0, |richest| richest.reusable()) {
            richest = Some(*candidate);
        }
        if device(candidate) > longest.as_ref().map_or(0, device) && candidate.healthy {
            longest = Some(*candidate);
        }
        if ranked.len() < fill || ranked.last().is_some_and(|last| cheaper(candidate, last)) {
            let before = ranked.partition_point(|ranked| !cheaper(candidate, ranked));
            ranked.truncate(fill - 1);
            ranked.insert(before, *candidate);
        }
    }
    let listed =
        |kept: &[CandidateDetail], index: usize| kept.iter().any(|kept| kept.index == index);
    // One of `keep` that the policy did not weigh has its load alone: every one, of
    // a pool that no policy weighed.
    for &at in keep {
        if at < workers.len() && !listed(&kept, at) {
            kept.push(load(at));
        }
    }
    for held in [richest, longest].into_iter().flatten() {
        if !listed(&kept, held.index) {
            kept.push(held);
        }
    }
    let mut spare = None;
    for candidate in ranked {
        if kept.len() >= cap {
            break;
        }
        if !listed(&kept, candidate.index) {
            spare = Some(candidate.index);
            kept.push(candidate);
        }
    }
    kept.sort_unstable_by_key(|kept| kept.index);
    Listed {
        spare: spare.and_then(|spare| kept.iter().position(|kept| kept.index == spare)),
        candidates: kept.iter().map(named).collect(),
        total: Some(total),
    }
}
