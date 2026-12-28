use std::sync::Arc;

use async_trait::async_trait;
use tracing::debug;

use super::policy_apply::{apply_policy, PlacedWorker};
use super::traits::{PdPlanner, PolicySource, WorkerSource};
use super::types::{EncodePlan, PlacementError, PlacementPlan, Protocol, RequestDescriptor};
use crate::core::{ConnectionMode, HashRing, Worker, WorkerLoadGuard, WorkerType};
use crate::observability::{
    metrics::{metrics_labels, MeshMetrics},
    route_trace,
};
use crate::policies::{LoadBalancingPolicy, RouteLease, NO_HEALTHY_WORKERS};

fn health_filter(pool: Vec<Arc<dyn Worker>>) -> Vec<Arc<dyn Worker>> {
    pool.into_iter().filter(|w| w.is_available()).collect()
}

/// Records a selection that has no candidate in `pool`. The policy never runs,
/// so it cannot report the failure itself.
fn report_no_candidates(pool: &'static str, policy: &dyn LoadBalancingPolicy) {
    MeshMetrics::record_route_branch(pool, policy.name(), NO_HEALTHY_WORKERS);
    route_trace::record_selection(pool, policy.name(), None, NO_HEALTHY_WORKERS, None);
}

/// What ATOM's idx2idx rank mapping does with a prefill selected for a decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Idx2Idx {
    /// Moved to the decode's DP rank.
    Move(usize),
    /// Kept: no DP rank or size to map, or already on the decode's rank.
    Keep,
    /// Kept: the decode's rank is outside the prefill's DP size.
    OutOfRange { rank: usize, size: usize },
}

pub(crate) fn idx2idx(prefill: &dyn Worker, decode: &dyn Worker) -> Idx2Idx {
    let (Some(rank), Some(size)) = (decode.dp_rank(), prefill.dp_size()) else {
        return Idx2Idx::Keep;
    };
    if rank >= size {
        Idx2Idx::OutOfRange { rank, size }
    } else if prefill.dp_rank() == Some(rank) {
        Idx2Idx::Keep
    } else {
        Idx2Idx::Move(rank)
    }
}

/// The prefill candidates idx2idx keeps for `decode`, or all of them when it would move
/// every one, as the remap then keeps the selected prefill.
fn on_decode_rank(prefill: Vec<Arc<dyn Worker>>, decode: &dyn Worker) -> Vec<Arc<dyn Worker>> {
    let kept: Vec<_> = prefill
        .iter()
        .filter(|worker| !matches!(idx2idx(worker.as_ref(), decode), Idx2Idx::Move(_)))
        .cloned()
        .collect();
    if kept.is_empty() {
        prefill
    } else {
        kept
    }
}

/// Prompt tokens charged to `placed`, which prefills `req`: the policy's estimate, or
/// the whole prompt.
fn prefill_tokens(placed: &PlacedWorker, req: &RequestDescriptor<'_>) -> usize {
    placed
        .prefill_tokens
        .unwrap_or_else(|| req.tokens.map_or(0, <[u32]>::len))
}

pub struct DefaultPlanner {
    workers: Arc<dyn WorkerSource>,
    policies: Arc<dyn PolicySource>,
    prefill_on_decode_rank: bool,
}

impl DefaultPlanner {
    pub fn new(workers: Arc<dyn WorkerSource>, policies: Arc<dyn PolicySource>) -> Self {
        Self {
            workers,
            policies,
            prefill_on_decode_rank: false,
        }
    }

    /// Under ATOM's idx2idx rank mapping, select decode first and offer the prefill policy
    /// the candidates idx2idx keeps for it, so the prefill it selects is the one the
    /// request runs on.
    pub fn with_prefill_on_decode_rank(mut self, enabled: bool) -> Self {
        self.prefill_on_decode_rank = enabled;
        self
    }

    fn connection_mode(&self, req: &RequestDescriptor<'_>) -> Option<ConnectionMode> {
        req.protocol.map(|p| match p {
            Protocol::Http => ConnectionMode::Http,
            Protocol::Grpc => ConnectionMode::Grpc { port: None },
        })
    }

    fn hash_ring_for(&self, model_id: Option<&str>) -> Option<Arc<HashRing>> {
        model_id.and_then(|m| self.workers.hash_ring(m))
    }

    async fn plan_single(
        &self,
        req: &RequestDescriptor<'_>,
        regular_pool_raw: Vec<Arc<dyn Worker>>,
    ) -> Result<(PlacementPlan, Option<RouteLease>), PlacementError> {
        let candidates = health_filter(regular_pool_raw);
        let policy = self.policies.regular_policy(req.model_id);
        if candidates.is_empty() {
            report_no_candidates(metrics_labels::WORKER_REGULAR, policy.as_ref());
            return Err(PlacementError::NoAvailableWorkers);
        }

        let hash_ring = self.hash_ring_for(req.model_id);
        let chosen = apply_policy(&candidates, policy.as_ref(), req, hash_ring).await?;

        let plan = PlacementPlan::Single {
            policy_name: policy.name(),
            // The router releases the charge at the response's first frame, which a
            // non-streaming response sends only after decoding.
            prefill_tokens: if req.stream {
                prefill_tokens(&chosen, req)
            } else {
                0
            },
            worker: chosen.worker,
        };
        Ok((plan, chosen.lease))
    }

    async fn plan_pair(
        &self,
        req: &RequestDescriptor<'_>,
        prefill_pool_raw: Vec<Arc<dyn Worker>>,
        decode_pool_raw: Vec<Arc<dyn Worker>>,
    ) -> Result<(PlacementPlan, Option<RouteLease>), PlacementError> {
        let prefill_policy = self.policies.prefill_policy();
        let decode_policy = self.policies.decode_policy();
        let prefill_candidates = health_filter(prefill_pool_raw);
        if prefill_candidates.is_empty() {
            report_no_candidates(metrics_labels::WORKER_PREFILL, prefill_policy.as_ref());
            return Err(PlacementError::NoAvailableWorkers);
        }
        let decode_candidates = health_filter(decode_pool_raw);
        if decode_candidates.is_empty() {
            report_no_candidates(metrics_labels::WORKER_DECODE, decode_policy.as_ref());
            return Err(PlacementError::NoAvailableWorkers);
        }

        let hash_ring = self.hash_ring_for(req.model_id);

        let select_decode =
            |ring| apply_policy(&decode_candidates, decode_policy.as_ref(), req, ring);
        // A caller reserves the pair's loads only after `plan` returns (every caller that
        // reserves the pair, `reserve_pair`, `PlanLoads::reserve` and the ext_proc executor,
        // does so with no await after `plan()` returns), and the policy selecting the second
        // worker may await (`dp_sticky`'s session-table lock under a burst of new
        // sessions). The first worker selected is charged meanwhile, so a burst's later
        // selections count it; these charges drop when `plan` returns or fails.
        let decode_first = if self.prefill_on_decode_rank {
            Some(select_decode(hash_ring.clone()).await?)
        } else {
            None
        };
        // The same charge `reserve_pair` and `PlanLoads::reserve` take from the plan.
        let decode_tokens = req.tokens.map(<[u32]>::len);
        let _decode_charge = decode_first.as_ref().map(|decode| {
            WorkerLoadGuard::new(decode.worker.clone(), None).with_decode_tokens(decode_tokens)
        });
        let prefill_candidates = match &decode_first {
            Some(decode) => on_decode_rank(prefill_candidates, decode.worker.as_ref()),
            None => prefill_candidates,
        };
        let prefill = apply_policy(
            &prefill_candidates,
            prefill_policy.as_ref(),
            req,
            hash_ring.clone(),
        )
        .await?;
        let prefill_tokens = prefill_tokens(&prefill, req);
        let decode = match decode_first {
            Some(decode) => decode,
            None => {
                // A policy that counted the request on the prefill at its selection
                // (`RouteLease::counting_load`) keeps counting it: no charge on top.
                let counted = prefill.lease.as_ref().is_some_and(RouteLease::counts_load);
                let _prefill_charge = (!counted).then(|| {
                    WorkerLoadGuard::new(prefill.worker.clone(), None)
                        .with_prefill_tokens(prefill_tokens)
                });
                select_decode(hash_ring).await?
            }
        };
        debug!(
            stage = "placement.pair.selected",
            model_id = req.model_id.unwrap_or(""),
            prefill_url = prefill.worker.url(),
            decode_url = decode.worker.url(),
            prefill_policy = prefill_policy.name(),
            decode_policy = decode_policy.name(),
            "prefill and decode workers selected"
        );

        // Nothing follows a request on its decode worker: a decode policy that records
        // its placements counts the prompt as held there.
        if let Some(lease) = decode.lease {
            lease.detach();
        }
        let plan = PlacementPlan::Pair {
            prefill_tokens,
            decode_tokens,
            prefill: prefill.worker,
            decode: decode.worker,
            prefill_policy: prefill_policy.name(),
            decode_policy: decode_policy.name(),
        };
        Ok((plan, prefill.lease))
    }
}

#[async_trait]
impl PdPlanner for DefaultPlanner {
    async fn plan(&self, req: &RequestDescriptor<'_>) -> Result<PlacementPlan, PlacementError> {
        let (plan, lease) = self.plan_tracked(req).await?;
        // The caller does not follow the request: its prompt counts as held from now on.
        if let Some(lease) = lease {
            lease.detach();
        }
        Ok(plan)
    }

    async fn plan_tracked(
        &self,
        req: &RequestDescriptor<'_>,
    ) -> Result<(PlacementPlan, Option<RouteLease>), PlacementError> {
        route_trace::record_media_count(req.media_count);
        let conn_mode = self.connection_mode(req);

        if let Some(m) = req.model_id {
            let any_for_model = self
                .workers
                .workers_filtered(Some(m), None, conn_mode.clone());
            if any_for_model.is_empty() {
                return Err(PlacementError::ModelNotFound {
                    model_id: m.to_string(),
                });
            }
        } else {
            let any = self.workers.workers_filtered(None, None, conn_mode.clone());
            if any.is_empty() {
                return Err(PlacementError::NoWorkers);
            }
        }

        let regular_pool = self.workers.workers_filtered(
            req.model_id,
            Some(WorkerType::Regular),
            conn_mode.clone(),
        );
        let prefill_pool = self.workers.workers_filtered(
            req.model_id,
            Some(WorkerType::Prefill {
                bootstrap_port: None,
            }),
            conn_mode.clone(),
        );
        let decode_pool = self.workers.workers_filtered(
            req.model_id,
            Some(WorkerType::Decode),
            conn_mode.clone(),
        );

        if !regular_pool.is_empty() {
            self.plan_single(req, regular_pool).await
        } else if !prefill_pool.is_empty() && !decode_pool.is_empty() {
            self.plan_pair(req, prefill_pool, decode_pool).await
        } else if prefill_pool.is_empty() && !decode_pool.is_empty() {
            report_no_candidates(
                metrics_labels::WORKER_PREFILL,
                self.policies.prefill_policy().as_ref(),
            );
            Err(PlacementError::NoPrefillWorkers)
        } else if !prefill_pool.is_empty() && decode_pool.is_empty() {
            report_no_candidates(
                metrics_labels::WORKER_DECODE,
                self.policies.decode_policy().as_ref(),
            );
            Err(PlacementError::NoDecodeWorkers)
        } else {
            Err(PlacementError::NoAvailableWorkers)
        }
    }

    async fn plan_encode(
        &self,
        req: &RequestDescriptor<'_>,
    ) -> Result<Option<EncodePlan>, PlacementError> {
        let pool = self.workers.workers_filtered(
            req.model_id,
            Some(WorkerType::Encode),
            self.connection_mode(req),
        );
        // No encode worker at all (PD without --encode): no encode step to report.
        if pool.is_empty() {
            return Ok(None);
        }
        route_trace::record_media_count(req.media_count);
        let policy = self.policies.encode_policy();
        let candidates = health_filter(pool);
        if candidates.is_empty() {
            report_no_candidates(metrics_labels::WORKER_ENCODE, policy.as_ref());
            return Err(PlacementError::NoEncodeWorkers);
        }
        let hash_ring = self.hash_ring_for(req.model_id);
        let placed = apply_policy(&candidates, policy.as_ref(), req, hash_ring).await?;
        Ok(Some(EncodePlan {
            worker: placed.worker,
            policy_name: policy.name(),
        }))
    }
}
