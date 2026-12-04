use std::sync::Arc;

use async_trait::async_trait;

use super::types::{EncodePlan, PlacementError, PlacementPlan, RequestDescriptor};
use crate::core::{ConnectionMode, HashRing, Worker, WorkerType};
use crate::policies::{LoadBalancingPolicy, RouteLease};

pub trait WorkerSource: Send + Sync {
    /// `worker_type` is matched by variant: `Prefill { bootstrap_port: _ }` returns
    /// any prefill regardless of bootstrap_port. Other variants match exactly.
    /// Adapters must not compare the bootstrap_port field when filtering prefill
    /// workers, including when querying a restricted candidate snapshot.
    fn workers_filtered(
        &self,
        model_id: Option<&str>,
        worker_type: Option<WorkerType>,
        connection_mode: Option<ConnectionMode>,
    ) -> Vec<Arc<dyn Worker>>;

    fn hash_ring(&self, model_id: &str) -> Option<Arc<HashRing>>;
}

pub trait PolicySource: Send + Sync {
    fn regular_policy(&self, model_id: Option<&str>) -> Arc<dyn LoadBalancingPolicy>;
    fn prefill_policy(&self) -> Arc<dyn LoadBalancingPolicy>;
    fn decode_policy(&self) -> Arc<dyn LoadBalancingPolicy>;
    fn encode_policy(&self) -> Arc<dyn LoadBalancingPolicy>;

    fn pd_needs_request_text(&self) -> bool {
        self.prefill_policy().needs_request_text() || self.decode_policy().needs_request_text()
    }
}

#[async_trait]
pub trait PdPlanner: Send + Sync {
    async fn plan(&self, req: &RequestDescriptor<'_>) -> Result<PlacementPlan, PlacementError>;

    /// The encode worker that runs `req`'s vision encoder ahead of prefill.
    /// Separate from [`Self::plan`]: E runs once per request, while `plan`
    /// reruns on every P/D retry. `Ok(None)` when the deployment has no
    /// encode worker for the request, so it has no encode step; an error when
    /// it has some and none is available.
    async fn plan_encode(
        &self,
        _req: &RequestDescriptor<'_>,
    ) -> Result<Option<EncodePlan>, PlacementError> {
        Ok(None)
    }

    /// [`Self::plan`] for a router that follows the request on the worker that prefills
    /// it (`worker` of a single plan, `prefill` of a pair): also the request's lease on
    /// the record of the policy that selected that worker, if it keeps one. The router
    /// holds the lease with the worker's load (`WorkerLoadGuard::with_lease`).
    async fn plan_tracked(
        &self,
        req: &RequestDescriptor<'_>,
    ) -> Result<(PlacementPlan, Option<RouteLease>), PlacementError> {
        Ok((self.plan(req).await?, None))
    }
}
