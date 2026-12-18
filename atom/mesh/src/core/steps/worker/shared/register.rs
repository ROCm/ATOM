//! Unified worker registration step.

use std::{collections::HashSet, sync::Arc};

use async_trait::async_trait;
use tracing::debug;
use wfaas::{
    StepExecutor, StepId, StepResult, WorkflowContext, WorkflowData, WorkflowError, WorkflowResult,
};

use crate::{
    app_context::AppContext,
    core::{steps::workflow_data::WorkerRegistrationData, worker_registry::WorkerId, Worker},
    observability::metrics::MeshMetrics,
};

/// Unified step to register workers in the registry.
///
/// Works with both single workers and batches. Always expects `workers` key
/// in context containing `Vec<Arc<dyn Worker>>`.
/// Works with any workflow data type that implements `WorkerRegistrationData`.
pub struct RegisterWorkersStep;

#[async_trait]
impl<D: WorkerRegistrationData + WorkflowData> StepExecutor<D> for RegisterWorkersStep {
    async fn execute(&self, context: &mut WorkflowContext<D>) -> WorkflowResult<StepResult> {
        let app_context = context
            .data
            .get_app_context()
            .ok_or_else(|| WorkflowError::ContextValueNotFound("app_context".to_string()))?
            .clone();

        let workers = context
            .data
            .get_actual_workers()
            .ok_or_else(|| WorkflowError::ContextValueNotFound("workers".to_string()))?;

        let worker_ids = register_workers(&app_context, workers).map_err(|message| {
            WorkflowError::StepFailed {
                step_id: StepId::new("register_workers"),
                message,
            }
        })?;

        // Collect unique worker configurations to avoid redundant metric updates
        let unique_configs: HashSet<_> = workers
            .iter()
            .map(|w| {
                let meta = w.metadata();
                (
                    meta.worker_type.clone(),
                    meta.connection_mode.clone(),
                    w.model_id().to_string(),
                )
            })
            .collect();

        // Update Layer 3 worker pool size metrics per unique type/connection/model
        for (worker_type, connection_mode, model_id) in unique_configs {
            // Get labels before moving values into get_workers_filtered
            let worker_type_label = worker_type.as_str();
            let connection_mode_label = connection_mode.as_metric_label();

            let pool_size = app_context
                .worker_registry
                .get_workers_filtered(
                    Some(&model_id),
                    Some(worker_type),
                    Some(connection_mode),
                    None,
                    false,
                )
                .len();

            MeshMetrics::set_worker_pool_size(
                worker_type_label,
                connection_mode_label,
                &model_id,
                pool_size,
            );
        }

        // Note: worker_ids are stored for potential future use but not persisted
        // as they are internal registry identifiers
        debug!(
            "Registered {} workers with IDs: {:?}",
            worker_ids.len(),
            worker_ids
        );

        Ok(StepResult::Success)
    }

    fn is_retryable(&self, _error: &WorkflowError) -> bool {
        false
    }
}

/// Registers one instance's `workers` once the router admits each
/// ([`AppContext::worker_admission`]) and their model admits each one's profile, under
/// the profiles' lock: of two workers starting together, one sets it and the other is
/// compared. The router's check is held until they are inserted, so a router
/// that installs its check meanwhile reads them in the registry.
fn register_workers(
    app_context: &AppContext,
    workers: &[Arc<dyn Worker>],
) -> Result<Vec<WorkerId>, String> {
    let admission = app_context.worker_admission();
    for worker in workers {
        admission.admit(worker.as_ref())?;
    }
    let mut profiles = app_context.model_profiles.lock();
    for worker in workers {
        profiles.admit(app_context, worker.as_ref())?;
    }
    let register = |worker: &Arc<dyn Worker>| {
        let worker_id = app_context.worker_registry.register(Arc::clone(worker));
        debug!(
            "Registered worker {} (model: {}) with ID {:?}",
            worker.url(),
            worker.model_id(),
            worker_id
        );
        worker_id
    };
    let ids = workers.iter().map(register).collect();
    drop(admission);
    Ok(ids)
}

#[cfg(test)]
mod tests {
    use std::{sync::Arc, thread, time::Duration};

    use super::register_workers;
    use crate::{
        config::RouterConfig,
        core::{BasicWorkerBuilder, Worker, WorkerType},
        routers::test_mocks,
    };

    /// A router that installs its check while a registration is between that
    /// check and the insert waits for the insert, then reads the worker: a
    /// worker is either read by the router or checked by it, never inserted
    /// unchecked after the router read the registry.
    #[test]
    fn a_router_installing_its_check_reads_a_registration_in_progress() {
        let context =
            test_mocks::app_context::app_context_with_router_config(RouterConfig::default());
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://late:8000")
                .worker_type(WorkerType::Decode)
                .model_id("m")
                .build(),
        );
        // Holds the registration below after the router's check, before the insert.
        let profiles = context.model_profiles.lock();
        let registration = thread::spawn({
            let (context, worker) = (Arc::clone(&context), Arc::clone(&worker));
            move || register_workers(&context, &[worker])
        });
        thread::sleep(Duration::from_millis(200));
        let router = thread::spawn({
            let context = Arc::clone(&context);
            move || {
                let refuse =
                    Arc::new(|worker: &dyn Worker| Err(format!("refused {}", worker.url())));
                context.set_worker_admission(refuse);
                context.worker_registry.get_all_urls()
            }
        });
        thread::sleep(Duration::from_millis(200));
        assert!(
            !router.is_finished(),
            "the router read the registry mid-registration"
        );
        drop(profiles);
        registration
            .join()
            .unwrap()
            .expect("registered before the router's check");
        let read = router.join().unwrap();
        assert!(read.iter().any(|url| url.contains("late")), "{read:?}");
        let later = context.admit_worker(worker.as_ref()).unwrap_err();
        assert!(later.contains("refused"), "{later}");
    }
}
