// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! How each model's chats render, set by its first registered worker until its last
//! leaves.

use std::{collections::HashMap, sync::Arc};

use parking_lot::{RwLock, RwLockWriteGuard};
use serde_json::Value;

use crate::{app_context::AppContext, core::Worker};

/// The label with the template kwargs a worker renders chats with by default:
/// ATOM's GetModelInfo `default_chat_template_kwargs_json`, a JSON object.
const DEFAULT_TEMPLATE_KWARGS_LABEL: &str = "default_chat_template_kwargs_json";
/// The label with an ATOM worker's reasoning toggle, `[name, off value, on value]`:
/// GetModelInfo's `reasoning_toggle_json`.
const REASONING_TOGGLE_LABEL: &str = "reasoning_toggle_json";
/// The markers an ATOM worker lists as opening reasoning: GetModelInfo's
/// `reasoning_open_markers`, a JSON list.
const REASONING_OPEN_MARKERS_LABEL: &str = "reasoning_open_markers";
/// GetModelInfo's `implicit_reasoning_opener`, as is.
const IMPLICIT_REASONING_OPENER_LABEL: &str = "implicit_reasoning_opener";
/// The labels a worker advertises its chats' rendering with, fixed while it is registered.
pub(crate) const RENDERING_LABELS: [&str; 5] = [
    "chat_template",
    DEFAULT_TEMPLATE_KWARGS_LABEL,
    REASONING_TOGGLE_LABEL,
    REASONING_OPEN_MARKERS_LABEL,
    IMPLICIT_REASONING_OPENER_LABEL,
];

/// How a model's chats render, as its first registered worker advertised it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ModelRendering {
    /// The worker's template file, else the router's, else the template it advertises.
    pub template: Option<String>,
    pub default_kwargs: HashMap<String, Value>,
    /// `[name, off value, on value]`.
    pub toggle: Option<(String, Value, Value)>,
    /// The markers that open reasoning where a prompt ends on one.
    pub open_markers: Vec<String>,
    /// The opener a reply starts after where its prompt ends on none.
    pub implicit_opener: Option<String>,
    /// Its workers are ATOM's, which read a chat's `thinking` and structured output.
    pub atom: bool,
}

impl ModelRendering {
    /// `worker`'s, under the router's `configured` template; None if it advertises none and
    /// is not ATOM's.
    pub(crate) fn of(
        worker: &dyn Worker,
        configured: Option<&str>,
    ) -> Result<Option<Self>, String> {
        let labels = &worker.metadata().labels;
        let advertised = RENDERING_LABELS
            .iter()
            .any(|label| labels.contains_key(*label));
        if !advertised && !worker.is_atom() {
            return Ok(None);
        }
        let template = worker.chat_template().or(configured).map(str::to_string);
        Ok(Some(Self {
            template: template.or_else(|| labels.get("chat_template").cloned()),
            default_kwargs: parse_label(labels, DEFAULT_TEMPLATE_KWARGS_LABEL)?.unwrap_or_default(),
            toggle: parse_label(labels, REASONING_TOGGLE_LABEL)?,
            open_markers: parse_label(labels, REASONING_OPEN_MARKERS_LABEL)?.unwrap_or_default(),
            implicit_opener: labels.get(IMPLICIT_REASONING_OPENER_LABEL).cloned(),
            atom: worker.is_atom(),
        }))
    }

    /// The opener a reply starts after where its prompt ends on none, unless `kwargs` hold
    /// the toggle's off value: `reasoning_channel` in ATOM's HTTP server.
    pub(crate) fn unprompted_opener(&self, kwargs: &HashMap<String, Value>) -> Option<String> {
        let toggle = self.toggle.as_ref();
        let off = toggle.is_some_and(|(name, off, _)| kwargs.get(name) == Some(off));
        self.implicit_opener.clone().filter(|_| !off)
    }
}

fn parse_label<T: serde::de::DeserializeOwned>(
    labels: &HashMap<String, String>,
    label: &str,
) -> Result<Option<T>, String> {
    let Some(json) = labels.get(label) else {
        return Ok(None);
    };
    serde_json::from_str(json)
        .map(Some)
        .map_err(|e| format!("Invalid {label} label {json}: {e}"))
}

/// Each model's rendering, None where its first worker advertised none.
#[derive(Debug, Default)]
pub(crate) struct ModelRenderings {
    by_model: RwLock<HashMap<String, Option<Arc<ModelRendering>>>>,
}

impl ModelRenderings {
    /// How `model`'s chats render, if its first worker advertised it.
    pub(crate) fn get(&self, model: &str) -> Option<Arc<ModelRendering>> {
        self.by_model.read().get(model).cloned().flatten()
    }

    /// Held while the worker registry changes, so that admission and the insert, or a
    /// removal and the forgetting, are one step.
    pub(crate) fn lock(&self) -> RenderingsLock<'_> {
        RenderingsLock {
            by_model: self.by_model.write(),
        }
    }
}

pub(crate) struct RenderingsLock<'a> {
    by_model: RwLockWriteGuard<'a, HashMap<String, Option<Arc<ModelRendering>>>>,
}

impl RenderingsLock<'_> {
    /// A model's workers are one build. Its first worker sets how its chats render, none
    /// included, until its last worker leaves (`forget`): a later worker advertising
    /// another rendering, at its own URL too, is refused.
    pub(crate) fn admit(&mut self, app: &AppContext, worker: &dyn Worker) -> Result<(), String> {
        let configured = app.router_config.chat_template.as_deref();
        let rendering = ModelRendering::of(worker, configured)?;
        let model = worker.model_id();
        match self.by_model.get(model) {
            None => {
                if rendering.is_some() && brings_template(app, worker) && is_own(app, model) {
                    // The router's own, for the worker's job to load again with its template.
                    app.release_tokenizer(model);
                }
                self.by_model
                    .insert(model.to_string(), rendering.map(Arc::new));
                Ok(())
            }
            Some(admitted) if admitted.as_deref() == rendering.as_ref() => Ok(()),
            Some(_) => Err(format!(
                "Refused {}: its runtime, chat template, default chat template kwargs, reasoning \
                 toggle or reasoning openers differ from those of model {model}'s registered \
                 workers",
                worker.url()
            )),
        }
    }

    /// Forgets `model` once its last worker has left: its rendering, and its tokenizer
    /// unless it is the router's own, so that its next worker is admitted as its first. No
    /// chat can wait on the tokenizer meanwhile: none is placed.
    pub(crate) fn forget(&mut self, app: &AppContext, model: &str) {
        if !app.worker_registry.get_by_model(model).is_empty() {
            return;
        }
        self.by_model.remove(model);
        if !is_own(app, model) {
            app.release_tokenizer(model);
        }
    }
}

/// Whether `model` names the router's own tokenizer (named as its startup job names it).
fn is_own(app: &AppContext, model: &str) -> bool {
    app.own_tokenizer().is_some_and(|(name, _)| name == model)
}

/// Whether `worker` brings a template the router's `--chat-template` does not set. A
/// startup worker's config carries the router's own.
fn brings_template(app: &AppContext, worker: &dyn Worker) -> bool {
    let configured = app.router_config.chat_template.as_deref();
    let labelled = worker.metadata().labels.contains_key("chat_template");
    let own_file = worker
        .chat_template()
        .filter(|file| Some(*file) != configured);
    own_file.is_some() || (labelled && configured.is_none())
}
