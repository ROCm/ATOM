use std::sync::Arc;

use super::types::{PlacementError, RequestDescriptor};
use crate::core::{HashRing, Worker};
use crate::observability::{
    decision_record,
    metrics::{metrics_labels, MeshMetrics},
    route_trace,
};
use crate::policies::{
    CandidateSink, LoadBalancingPolicy, RouteDecision, SelectWorkerInfo, ShadowPick,
};

/// A worker chosen by a policy, with the policy's estimate of the prompt tokens it
/// still has to prefill.
#[derive(Debug)]
pub struct PlacedWorker {
    pub worker: Arc<dyn Worker>,
    pub prefill_tokens: Option<usize>,
}

pub async fn apply_policy(
    candidates: &[Arc<dyn Worker>],
    policy: &dyn LoadBalancingPolicy,
    descriptor: &RequestDescriptor<'_>,
    hash_ring: Option<Arc<HashRing>>,
) -> Result<PlacedWorker, PlacementError> {
    if candidates.is_empty() {
        return Err(PlacementError::NoAvailableWorkers);
    }
    // The planner passes the candidates of one pool.
    let pool = candidates[0].worker_type().as_str();
    let capture = decision_record::selection(pool);
    let weighed = capture.as_ref().map(|_| CandidateSink::default());
    let info = SelectWorkerInfo {
        request_text: descriptor.text,
        tokens: descriptor.tokens,
        headers: descriptor.headers,
        session_counts: None,
        hash_ring,
        carries_media: descriptor.carries_media(),
        candidates: weighed.as_ref(),
        shadow: descriptor.shadow,
    };
    let (idx, decision) = policy.select_with_decision(candidates, &info).await;
    let selected = idx.map(|idx| candidates[idx].clone());
    record_decision(pool, policy.name(), selected.as_ref(), decision);
    if let Some(shadow) = decision.shadow {
        record_shadow(pool, shadow, idx, candidates);
    }
    if let (Some(capture), Some(chosen)) = (capture, idx) {
        // A row lists the policy's pick whatever its cap, and whichever other
        // candidate is named here by its index among `candidates`: the pick of the
        // pool's shadow policy, which the row then shows as the live policy weighed
        // it (the live pick once more where the shadow picked none).
        let shadow = decision.shadow.and_then(|shadow| shadow.chosen);
        let keep = [chosen, shadow.unwrap_or(chosen)];
        capture.selected(pool, policy.name(), candidates, &keep, &decision, &info);
    }
    let worker = selected.ok_or(PlacementError::PolicyReturnedNone)?;
    Ok(PlacedWorker {
        worker,
        prefill_tokens: decision.prefill_tokens,
    })
}

/// Counts the pick of the pool's shadow policy against the worker the live policy
/// selected, and keeps it with that selection for the route log.
fn record_shadow(
    pool: &'static str,
    shadow: ShadowPick,
    selected: Option<usize>,
    candidates: &[Arc<dyn Worker>],
) {
    // Among fewer than two candidates (one rank under idx2idx) a pick compares nothing.
    let outcome = match candidates.len() {
        0 | 1 => metrics_labels::SHADOW_SINGLE_CANDIDATE,
        _ => shadow.outcome(selected),
    };
    MeshMetrics::record_route_shadow(pool, outcome);
    if let Some(input) = shadow.without {
        MeshMetrics::record_route_shadow_unprepared(pool, input);
    }
    if selected.is_some() {
        let chosen = shadow.chosen.and_then(|chosen| candidates.get(chosen));
        route_trace::record_shadow(pool, shadow, chosen);
    }
}

/// Records one selection. Runs before the router adds the request, so the
/// selected worker's load does not include it.
fn record_decision(
    pool: &'static str,
    policy: &'static str,
    selected: Option<&Arc<dyn Worker>>,
    decision: RouteDecision,
) {
    MeshMetrics::record_route_branch(pool, policy, decision.branch);
    if let Some(worker) = selected {
        MeshMetrics::record_route_selected_worker_active_requests(
            pool,
            policy,
            decision.branch,
            worker.load(),
        );
    }
    if let Some(ratio) = decision.match_ratio {
        MeshMetrics::record_route_prefix_match_ratio(pool, policy, ratio);
    }
    route_trace::record_selection(
        pool,
        policy,
        selected,
        decision.branch,
        decision.match_ratio,
    );
    route_trace::record_estimate(pool, selected, decision.estimated_hit_ratio, decision.miss);
}
