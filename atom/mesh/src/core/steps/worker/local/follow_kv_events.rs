//! With `--kv-events`, the KV event stream of each worker registered by rank (and of a
//! worker of one rank) is followed from its registration to its removal, at the endpoint
//! the worker reports for the rank: at `/kv_event_sources` (ROCm/ATOM#3275; vLLM serves it
//! too), or, an ATOM gRPC worker, in its GetServerInfo. The rank reads meanwhile the store
//! it reports offloading to. A worker reads every store declared to the router that names
//! it from its registration on, whether its KV events are followed or not. A
//! worker of several ranks that is registered as one worker (its pool is left out of
//! `--dp-aware-pools`, or the router is not DP-aware) has none of them followed: one worker
//! follows one rank.

use std::{collections::BTreeMap, sync::Arc, time::Duration};

use async_trait::async_trait;
use tracing::{info, warn};
use wfaas::{StepExecutor, StepId, StepResult, WorkflowContext, WorkflowError, WorkflowResult};

use crate::{
    app_context::AppContext,
    core::{
        steps::workflow_data::{LocalWorkerWorkflowData, WorkerRemovalWorkflowData},
        ConnectionMode, Worker,
    },
    kv_events::{source, KvEventSource},
    kv_storage::StorageSources,
    routers::grpc::engine::atom::{pair::atom_client, server_info_within},
};

/// How long an ATOM gRPC worker's sources may take to read: `source::fetch`'s limit over
/// HTTP. Inside the step's own timeout, so that a worker that does not answer is named
/// in the step's warning and not cut off by the workflow.
const GRPC_SOURCES_DEADLINE: Duration = Duration::from_secs(5);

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
            // it served before, whatever the steps below come to. It reads the declared
            // stores that name it from here on, whatever they come to as well.
            if let Some(storage) = &app_context.kv_storage {
                storage.leave_other_models(worker.url(), worker.model_id());
                join_declared(storage, worker);
            }
        }
        let Some(first) = workers.first() else {
            return Ok(StepResult::Skip);
        };
        // Every rank of an instance registers together: the first one's answer is theirs.
        let Some(sources) = read_sources(app_context, first).await else {
            info!(
                worker = first.base_url(),
                runtime = %first.metadata().runtime_type,
                "KV events are not followed: over gRPC only an ATOM worker reports its sources"
            );
            return Ok(StepResult::Skip);
        };
        let sources = sources.map_err(|message| {
            warn!(worker = first.base_url(), error = %message, "Cannot read KV event sources");
            WorkflowError::StepFailed {
                step_id: StepId::new("follow_kv_events"),
                message,
            }
        })?;
        // The answer is all the ranks read now: a store it leaves out is no longer theirs.
        // A declared store is theirs by its patterns.
        if let Some(storage) = &app_context.kv_storage {
            for worker in workers {
                storage.remove(worker.url());
                join_declared(storage, worker);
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
                    let pool = worker.worker_type().as_str();
                    monitor.attach(worker.url(), worker.model_id(), pool, rank, source.clone());
                    if let Some(storage) = &app_context.kv_storage {
                        if let Some(offload) = &source.offload {
                            storage.add(worker.url(), worker.model_id(), offload);
                            // The report made it a reader of no store but the one it names.
                            join_declared(storage, worker);
                        }
                    }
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

/// Makes `worker` a reader of the declared stores of its model that name it. A pattern
/// names a rank by its own URL only for a DP-aware worker: another is registered as one.
fn join_declared(storage: &StorageSources, worker: &Arc<dyn Worker>) {
    let rank = worker.dp_rank().filter(|_| worker.is_dp_aware());
    storage.join_rank(worker.url(), rank, worker.model_id());
}

/// Every rank's source as `worker`'s instance reports them: at `/kv_event_sources` over
/// HTTP, in its GetServerInfo over ATOM's gRPC. None for another gRPC worker, whose
/// service reports none.
pub(super) async fn read_sources(
    app_context: &AppContext,
    worker: &Arc<dyn Worker>,
) -> Option<Result<BTreeMap<u32, KvEventSource>, String>> {
    match worker.connection_mode() {
        ConnectionMode::Http => {
            let api_key = worker.api_key().as_deref();
            let profile = app_context.backend_profile;
            Some(source::fetch(&app_context.client, worker.base_url(), api_key, profile).await)
        }
        ConnectionMode::Grpc { .. } if worker.is_atom() => Some(atom_grpc_sources(worker).await),
        ConnectionMode::Grpc { .. } => None,
    }
}

/// The `/kv_event_sources` body in an ATOM gRPC worker's GetServerInfo, asked over the
/// worker's own client within its health timeout, and `GRPC_SOURCES_DEADLINE` at most.
async fn atom_grpc_sources(
    worker: &Arc<dyn Worker>,
) -> Result<BTreeMap<u32, KvEventSource>, String> {
    let url = worker.base_url();
    let health = Duration::from_secs(worker.metadata().health_config.timeout_secs);
    let deadline = health.min(GRPC_SOURCES_DEADLINE);
    let connect = async {
        let client = atom_client(worker).await;
        client.ok_or_else(|| "its gRPC client could not connect".to_string())
    };
    let info = server_info_within(connect, deadline)
        .await
        .map_err(|e| format!("{url}: {e}"))?;
    source::from_body(&info.kv_event_sources_json, url)
        .map_err(|e| format!("{url}: GetServerInfo's kv_event_sources_json: {e}"))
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
