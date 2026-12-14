//! With `--kv-events`, the KV event stream of each worker registered by rank (and of a
//! worker of one rank) is followed from its registration to its removal, at the endpoint
//! the worker reports for the rank at `/kv_event_sources` (ROCm/ATOM#3275; vLLM serves it
//! too), and the rank reads meanwhile the store it reports offloading to, and every store
//! declared to the router that names it. A worker of several ranks that is registered as
//! one worker (its pool is left out of `--dp-aware-pools`, or the router is not DP-aware)
//! has none of them followed: one worker follows one rank.

use async_trait::async_trait;
use tracing::{info, warn};
use wfaas::{StepExecutor, StepId, StepResult, WorkflowContext, WorkflowError, WorkflowResult};

use crate::{
    core::{
        steps::workflow_data::{LocalWorkerWorkflowData, WorkerRemovalWorkflowData},
        ConnectionMode,
    },
    kv_events::source,
};

/// Follows the rank of every worker just registered (none for a worker of several ranks
/// registered as one), and predicts the prompts routed to every worker. A worker whose
/// sources cannot be read still serves.
pub struct FollowKvEventsStep;

#[async_trait]
impl StepExecutor<LocalWorkerWorkflowData> for FollowKvEventsStep {
    async fn execute(
        &self,
        context: &mut WorkflowContext<LocalWorkerWorkflowData>,
    ) -> WorkflowResult<StepResult> {
        let app_context = context
            .data
            .app_context
            .as_ref()
            .ok_or_else(|| WorkflowError::ContextValueNotFound("app_context".to_string()))?;
        let Some(monitor) = &app_context.kv_event_monitor else {
            return Ok(StepResult::Skip);
        };
        let workers = context
            .data
            .actual_workers
            .as_ref()
            .ok_or_else(|| WorkflowError::ContextValueNotFound("workers".to_string()))?;
        for worker in workers {
            monitor.register(worker.url());
            // Registered again under another model, a worker reads no store of the model
            // it served before, whatever the steps below come to.
            if let Some(storage) = &app_context.kv_storage {
                storage.leave_other_models(worker.url(), worker.model_id());
            }
        }
        let Some(first) = workers
            .first()
            .filter(|worker| matches!(worker.connection_mode(), ConnectionMode::Http))
        else {
            return Ok(StepResult::Skip);
        };
        let api_key = first.api_key().as_deref();
        let profile = app_context.backend_profile;
        let sources = source::fetch(&app_context.client, first.base_url(), api_key, profile)
            .await
            .map_err(|message| {
                warn!(worker = first.base_url(), error = %message, "Cannot read KV event sources");
                WorkflowError::StepFailed {
                    step_id: StepId::new("follow_kv_events"),
                    message,
                }
            })?;
        // The answer is all the ranks read now: a store it leaves out is no longer theirs.
        if let Some(storage) = &app_context.kv_storage {
            for worker in workers {
                storage.remove(worker.url());
            }
        }
        if sources.is_empty() {
            warn!(
                worker = first.base_url(),
                "The engine has KV events off (ATOM_KV_EVENTS_ENABLE, vLLM --kv-events-config), or its publisher is null"
            );
            return Ok(StepResult::Skip);
        }
        for worker in workers {
            // Each subscription follows one rank: a DP-aware worker's own, or the only
            // rank of a worker that is not.
            let source = match worker.dp_rank().filter(|_| worker.is_dp_aware()) {
                Some(rank) => sources.get_key_value(&(rank as u32)),
                None if sources.len() == 1 => sources.first_key_value(),
                // Not DP-aware under a DP-aware router: its pool is left out on purpose.
                None if app_context.router_config.dp_aware => {
                    info!(
                        worker = worker.url(),
                        ranks = sources.len(),
                        "A worker kept as one worker (--dp-aware-pools leaves its pool out) \
                         reports several ranks: one worker follows one rank's KV events, \
                         so none of them is followed"
                    );
                    continue;
                }
                None => {
                    warn!(
                        worker = worker.url(),
                        ranks = sources.len(),
                        "Register the worker DP-aware to follow the KV events of each rank"
                    );
                    continue;
                }
            };
            match source {
                Some((&rank, source)) => {
                    // The stores the rank reads first: a declared one is held to the
                    // chains of the stream attached after, from its first batch on, and
                    // the stream of a rank that reads none is not read for them.
                    if let Some(storage) = &app_context.kv_storage {
                        if let Some(offload) = &source.offload {
                            storage.add(worker.url(), worker.model_id(), offload);
                        }
                        // The source followed is the rank's own only for a DP-aware worker.
                        let rank = worker.dp_rank().filter(|_| worker.is_dp_aware());
                        storage.join_rank(worker.url(), rank, worker.model_id());
                    }
                    let pool = worker.worker_type().as_str();
                    monitor.attach(worker.url(), worker.model_id(), pool, rank, source.clone());
                }
                None => warn!(
                    worker = worker.url(),
                    rank = worker.dp_rank(),
                    "No KV events reported for the rank"
                ),
            }
        }
        Ok(StepResult::Success)
    }
}

pub struct StopFollowingKvEventsStep;

#[async_trait]
impl StepExecutor<WorkerRemovalWorkflowData> for StopFollowingKvEventsStep {
    async fn execute(
        &self,
        context: &mut WorkflowContext<WorkerRemovalWorkflowData>,
    ) -> WorkflowResult<StepResult> {
        let app_context = context
            .data
            .app_context
            .as_ref()
            .ok_or_else(|| WorkflowError::ContextValueNotFound("app_context".to_string()))?;
        if let Some(monitor) = &app_context.kv_event_monitor {
            for url in &context.data.worker_urls {
                monitor.detach(url);
            }
        }
        if let Some(storage) = &app_context.kv_storage {
            for url in &context.data.worker_urls {
                storage.remove(url);
            }
        }
        Ok(StepResult::Success)
    }
}
