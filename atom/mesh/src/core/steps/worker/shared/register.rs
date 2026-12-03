//! Unified worker registration step.

use std::{collections::HashSet, sync::Arc};

use async_trait::async_trait;
use tracing::debug;
use wfaas::{
    StepExecutor, StepId, StepResult, WorkflowContext, WorkflowData, WorkflowError, WorkflowResult,
};

use crate::{
    app_context::AppContext,
    core::{steps::workflow_data::WorkerRegistrationData, worker::RuntimeType, Worker},
    observability::metrics::MeshMetrics,
    routers::prepare::{chat_template::render_settings, thread_tokenizer::release_copies},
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

        if let Some(atom) = workers.iter().find(|w| is_atom(w.as_ref())) {
            admit_atom(&app_context, atom.as_ref()).map_err(|message| {
                WorkflowError::StepFailed {
                    step_id: StepId::new("register_workers"),
                    message,
                }
            })?;
        }

        let mut worker_ids = Vec::with_capacity(workers.len());

        for worker in workers.iter() {
            let worker_id = app_context.worker_registry.register(Arc::clone(worker));
            debug!(
                "Registered worker {} (model: {}) with ID {:?}",
                worker.url(),
                worker.model_id(),
                worker_id
            );
            worker_ids.push(worker_id);
        }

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
            let worker_type_label = worker_type.as_metric_label();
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

fn is_atom(worker: &dyn Worker) -> bool {
    worker.metadata().runtime_type == RuntimeType::Atom
}

/// What an ATOM worker's chats render with: its template file or advertised template,
/// its default template kwargs and its reasoning toggle.
fn rendering(worker: &dyn Worker) -> impl PartialEq {
    let (file, labels) = (worker.chat_template(), &worker.metadata().labels);
    let template = labels.get("chat_template").cloned();
    (file.map(str::to_string), template, render_settings(labels))
}

/// A model's workers are one build: an ATOM worker rendering chats otherwise than those
/// registered, at its own URL too, is refused. The model's first loads its tokenizer afresh.
fn admit_atom(app_context: &AppContext, atom: &dyn Worker) -> Result<(), String> {
    let model = atom.model_id();
    let registered = app_context.worker_registry.get_by_model(model);
    if registered.is_empty() {
        if let Some(entry) = app_context.tokenizer_registry.remove(model) {
            release_copies(&entry.id);
            app_context.chat_controls.write().remove(&entry.id);
        }
        return Ok(());
    }
    match registered
        .iter()
        .find(|w| rendering(w.as_ref()) != rendering(atom))
    {
        Some(other) => Err(format!(
            "Refused {}: its chat template, default chat template kwargs or reasoning toggle \
             differ from those of {}, a registered worker of model {model}",
            atom.url(),
            other.url()
        )),
        None => Ok(()),
    }
}
