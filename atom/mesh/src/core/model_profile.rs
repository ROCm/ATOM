// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! Each model's profile: how its chats render, how its replies are read and what its
//! workers take, set by its first registered worker until its last leaves.

use std::{collections::HashMap, sync::Arc};

use parking_lot::{RwLock, RwLockWriteGuard};
use serde_json::Value;

use crate::{
    app_context::AppContext,
    core::{ConnectionMode, RuntimeType, Worker},
    routers::prepare::{
        capabilities::Capabilities,
        chat_render::RenderDialect,
        dialect::{ForcedToolChoice, ReasoningSpec, ReplyDialect, UsagePlacement},
        response_context::THINK_OPEN,
    },
};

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
/// The label an ATOM worker lists its end-of-sequence ids under, GetModelInfo's.
const EOS_TOKEN_IDS_LABEL: &str = "eos_token_ids";
/// The label, "true" or absent, of GetModelInfo's `usage_on_finish`.
const USAGE_ON_FINISH_LABEL: &str = "usage_on_finish";
/// The labels with the parsers atomesh reads an ATOM worker's GetModelInfo formats with
/// (`ModelInfo::to_labels`).
const TOOL_PARSER_LABEL: &str = "tool_call_parser";
const REASONING_PARSER_LABEL: &str = "reasoning_parser";
/// The labels a worker advertises its chats' rendering with, fixed while it is registered.
pub(crate) const PROFILE_LABELS: [&str; 5] = [
    "chat_template",
    DEFAULT_TEMPLATE_KWARGS_LABEL,
    REASONING_TOGGLE_LABEL,
    REASONING_OPEN_MARKERS_LABEL,
    IMPLICIT_REASONING_OPENER_LABEL,
];

/// What an ATOM gRPC worker takes: a chat's structured output, none of the rest.
const ATOM_GRPC: Capabilities = Capabilities {
    media: false,
    message_tools: false,
    namespaced_tools: false,
    legacy_functions: false,
    responses_api: false,
    completion_logprobs: false,
    structured_output: true,
};

/// A model's profile, as its first registered worker advertised it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ModelProfile {
    /// The worker's template file, else the router's, else the template it advertises;
    /// the bridge's tokenizer source. None: its chats render with no template.
    pub template: Option<String>,
    pub default_kwargs: HashMap<String, Value>,
    pub dialect: Arc<ReplyDialect>,
    pub caps: Capabilities,
    /// Whose server a controlled chat (`ChatControls`) renders as: vLLM's for a model
    /// whose workers are `vllm serve --grpc` (the router's token ids are what the engine
    /// runs), ATOM's otherwise.
    pub render: RenderDialect,
    /// The worker advertised a rendering (template labels, or ATOM's GetModelInfo): the
    /// model's tokenizer is its, released with its last worker. A vLLM gRPC worker's profile
    /// is the router's reading alone, and the model keeps its tokenizer, as one without a
    /// profile does.
    pub advertised: bool,
}

impl ModelProfile {
    /// `worker`'s, under the router's `configured` template; None if it advertises no
    /// rendering and is not ATOM's.
    pub(crate) fn of(
        worker: &dyn Worker,
        configured: Option<&str>,
    ) -> Result<Option<Self>, String> {
        let labels = &worker.metadata().labels;
        let advertised = PROFILE_LABELS
            .iter()
            .any(|label| labels.contains_key(*label));
        let vllm = is_vllm_grpc(worker);
        if !advertised && !worker.is_atom() && !vllm {
            return Ok(None);
        }
        let template = worker.chat_template().or(configured).map(str::to_string);
        let (dialect, caps, render) = match (worker.is_atom(), vllm) {
            (true, _) => (atom_worker_dialect(worker)?, ATOM_GRPC, RenderDialect::Atom),
            (false, true) => (vllm_servers(), Capabilities::default(), RenderDialect::Vllm),
            (false, false) => (
                ReplyDialect::default(),
                Capabilities::default(),
                RenderDialect::Atom,
            ),
        };
        Ok(Some(Self {
            template: template.or_else(|| labels.get("chat_template").cloned()),
            default_kwargs: parse_label(labels, DEFAULT_TEMPLATE_KWARGS_LABEL)?.unwrap_or_default(),
            dialect: Arc::new(dialect),
            caps,
            render,
            advertised: advertised || worker.is_atom(),
        }))
    }

    /// The ATOM bridge's, its engine's `end_token_ids` given: chats render with the
    /// router's `--chat-template`, else its tokenizer's, replies are read as ATOM's servers
    /// read them, and the bridge refuses what it does not serve itself.
    // Unused in a build without the bridge (the `python` feature).
    #[cfg_attr(not(feature = "python"), allow(dead_code))]
    pub(crate) fn bridge(app: &AppContext, end_token_ids: Vec<u32>) -> Self {
        let reasoning = ReasoningSpec {
            open_markers: vec![THINK_OPEN.to_string()],
            ..atom_reasoning()
        };
        let own = app.own_tokenizer().map(|(_, source)| source);
        let template = app.router_config.chat_template.as_deref().or(own);
        Self {
            template: template.map(str::to_string),
            default_kwargs: HashMap::new(),
            dialect: Arc::new(atom_servers(end_token_ids, reasoning)),
            caps: Capabilities::default(),
            render: RenderDialect::Atom,
            advertised: true,
        }
    }
}

/// Whether `worker` is a `vllm serve --grpc` worker: the router renders and tokenizes its
/// chats, so they must render as vLLM renders them.
fn is_vllm_grpc(worker: &dyn Worker) -> bool {
    worker.metadata().runtime_type == RuntimeType::Vllm
        && matches!(worker.connection_mode(), ConnectionMode::Grpc { .. })
}

/// How vLLM's server reads a reply, where it differs from the router's own: a reply
/// starts after the reasoning opener its prompt ends on. A DeepSeek-V4.1 model's opener
/// and parsers are vLLM's (`deepseek_v41`, `dsml_v41_vllm`; `prepare_chat_with`).
fn vllm_servers() -> ReplyDialect {
    ReplyDialect {
        reasoning: ReasoningSpec {
            open_markers: vec![THINK_OPEN.to_string()],
            ..Default::default()
        },
        ..Default::default()
    }
}

/// How ATOM's servers read a reply, the bridge's and its gRPC workers' alike: no stop cut
/// (ATOM ends where a stop's ids match and returns it all), special tokens skipped and
/// end-of-sequence ids hidden, shaped as its HTTP chat shapes it.
fn atom_servers(end_token_ids: Vec<u32>, reasoning: ReasoningSpec) -> ReplyDialect {
    ReplyDialect {
        end_token_ids,
        cut_at_stops: false,
        force_skip_special: true,
        empty_content_as_string: true,
        opening_empty_delta: true,
        usage: UsagePlacement::IncludeUsageOnly,
        forced_tool_choice: ForcedToolChoice::WorkerModelSyntax,
        literal_json_answer: true,
        reasoning,
        tool_parser: None,
    }
}

/// How ATOM's servers read a reply, as render tests set it.
#[cfg(test)]
pub(crate) fn atom_reading() -> ReplyDialect {
    atom_servers(Vec::new(), atom_reasoning())
}

/// ATOM's split: each half of a reply as the model wrote it, but for the markers.
fn atom_reasoning() -> ReasoningSpec {
    ReasoningSpec {
        split_as_written: true,
        ..Default::default()
    }
}

/// An ATOM gRPC `worker`'s reading, with what its GetModelInfo gave: its end ids, usage
/// placement, reasoning markers and toggle, and the parsers its formats map to.
fn atom_worker_dialect(worker: &dyn Worker) -> Result<ReplyDialect, String> {
    let labels = &worker.metadata().labels;
    let listed = labels.get(EOS_TOKEN_IDS_LABEL);
    let end_token_ids = listed
        .and_then(|ids| serde_json::from_str(ids).ok())
        .unwrap_or_default();
    let reasoning = ReasoningSpec {
        toggle: parse_label(labels, REASONING_TOGGLE_LABEL)?,
        open_markers: parse_label(labels, REASONING_OPEN_MARKERS_LABEL)?.unwrap_or_default(),
        implicit_opener: labels.get(IMPLICIT_REASONING_OPENER_LABEL).cloned(),
        parser_name: labels.get(REASONING_PARSER_LABEL).cloned(),
        ..atom_reasoning()
    };
    let usage = match labels
        .get(USAGE_ON_FINISH_LABEL)
        .is_some_and(|v| v == "true")
    {
        true => UsagePlacement::OnFinishChunk,
        false => UsagePlacement::TrailingChunkAlways,
    };
    Ok(ReplyDialect {
        usage,
        tool_parser: labels.get(TOOL_PARSER_LABEL).cloned(),
        ..atom_servers(end_token_ids, reasoning)
    })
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

/// Registers the reasoning parser `profile` names where it is one read from its markers
/// (`reasoning::register_marker_parser`).
fn register_parser(app: &AppContext, profile: &ModelProfile) {
    let name = profile.dialect.reasoning.parser_name.as_deref();
    if let (Some(factory), Some(name)) = (&app.reasoning_parser_factory, name) {
        crate::reasoning::register_marker_parser(factory, name);
    }
}

/// Each model's profile, None where its first worker advertised none.
#[derive(Debug, Default)]
pub(crate) struct ModelProfiles {
    by_model: RwLock<HashMap<String, Option<Arc<ModelProfile>>>>,
}

impl ModelProfiles {
    /// `model`'s profile, if its first worker advertised one.
    pub(crate) fn get(&self, model: &str) -> Option<Arc<ModelProfile>> {
        self.by_model.read().get(model).cloned().flatten()
    }

    /// `model`'s profile where no worker registers it: the ATOM bridge's served model.
    #[cfg_attr(not(feature = "python"), allow(dead_code))]
    pub(crate) fn insert(&self, model: &str, profile: ModelProfile) {
        let profile = Some(Arc::new(profile));
        self.by_model.write().insert(model.to_string(), profile);
    }

    /// Held while the worker registry changes, so that admission and the insert, or a
    /// removal and the forgetting, are one step.
    pub(crate) fn lock(&self) -> ProfilesLock<'_> {
        ProfilesLock {
            by_model: self.by_model.write(),
        }
    }
}

#[cfg(test)]
impl ModelProfiles {
    /// `worker`'s model's profile, set as its first worker sets it, a tokenizer the test
    /// loaded left in place.
    pub(crate) fn set(&self, app: &AppContext, worker: &dyn Worker) {
        let configured = app.router_config.chat_template.as_deref();
        let profile = ModelProfile::of(worker, configured).unwrap();
        if let Some(profile) = &profile {
            register_parser(app, profile);
        }
        let model = worker.model_id().to_string();
        self.by_model.write().insert(model, profile.map(Arc::new));
    }
}

pub(crate) struct ProfilesLock<'a> {
    by_model: RwLockWriteGuard<'a, HashMap<String, Option<Arc<ModelProfile>>>>,
}

impl ProfilesLock<'_> {
    /// A model's workers are one build. Its first worker sets its profile, none included,
    /// until its last worker leaves (`forget`): a later worker advertising another
    /// profile, at its own URL too, is refused.
    pub(crate) fn admit(&mut self, app: &AppContext, worker: &dyn Worker) -> Result<(), String> {
        let configured = app.router_config.chat_template.as_deref();
        let profile = ModelProfile::of(worker, configured)?;
        let model = worker.model_id();
        match self.by_model.get(model) {
            None => {
                let advertised = profile.as_ref().is_some_and(|p| p.advertised);
                if advertised && brings_template(app, worker) {
                    // Loaded without the worker's template (the router's own, or one the model's
                    // workers without a rendering left): its job loads it again with it.
                    app.release_tokenizer(model);
                }
                if let Some(profile) = &profile {
                    register_parser(app, profile);
                }
                self.by_model
                    .insert(model.to_string(), profile.map(Arc::new));
                Ok(())
            }
            Some(admitted) if admitted.as_deref() == profile.as_ref() => Ok(()),
            Some(_) => Err(format!(
                "Refused {}: its runtime, chat template, default chat template kwargs, reasoning \
                 labels, end ids, usage placement or parsers differ from those of model \
                 {model}'s registered workers",
                worker.url()
            )),
        }
    }

    /// Forgets `model` once its last worker has left: its profile, and, where its workers
    /// advertised one, its tokenizer unless it is the router's own, so that its next worker
    /// is admitted as its first. A model without one keeps its tokenizer, as on main.
    pub(crate) fn forget(&mut self, app: &AppContext, model: &str) {
        if !app.worker_registry.get_by_model(model).is_empty() {
            return;
        }
        let profile = self.by_model.remove(model).flatten();
        let rendered = profile.is_some_and(|profile| profile.advertised);
        if rendered && !is_own(app, model) {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        core::{worker::RuntimeType, BasicWorkerBuilder},
        routers::test_mocks::app_context::app_context,
    };

    fn profile(runtime: RuntimeType, labels: &[(&str, &str)]) -> Option<ModelProfile> {
        let mut worker = BasicWorkerBuilder::new("grpc://w:1").runtime_type(runtime);
        for (key, value) in labels {
            worker = worker.label(*key, *value);
        }
        ModelProfile::of(&worker.build(), None).unwrap()
    }

    /// A `vllm serve --grpc` worker gets vLLM's rendering and reading, without a rendering
    /// of its own; a vLLM worker over HTTP renders its chats itself and gets none.
    #[test]
    fn a_vllm_grpc_workers_profile_renders_as_vllm() {
        let worker = |mode| {
            BasicWorkerBuilder::new("grpc://w:1")
                .runtime_type(RuntimeType::Vllm)
                .connection_mode(mode)
                .build()
        };
        let grpc = ModelProfile::of(&worker(ConnectionMode::Grpc { port: None }), None)
            .unwrap()
            .expect("a vLLM gRPC worker has a profile");
        assert_eq!(grpc.render, RenderDialect::Vllm);
        assert!(!grpc.advertised, "the model keeps its tokenizer");
        assert_eq!(grpc.caps, Capabilities::default());
        assert_eq!(
            grpc.dialect.reasoning.open_markers,
            vec![THINK_OPEN.to_string()]
        );
        assert!(grpc.dialect.cut_at_stops);
        assert_eq!(
            ModelProfile::of(&worker(ConnectionMode::Http), None).unwrap(),
            None
        );
        // ATOM's worker keeps ATOM's rendering.
        let atom = profile(RuntimeType::Atom, &[]).unwrap();
        assert_eq!((atom.render, atom.advertised), (RenderDialect::Atom, true));
    }

    /// The end ids, usage placement and parsers an ATOM worker's GetModelInfo gave.
    #[test]
    fn an_atom_workers_profile_reads_its_model_info() {
        let labels = [
            (EOS_TOKEN_IDS_LABEL, "[7, 9]"),
            (USAGE_ON_FINISH_LABEL, "true"),
            (TOOL_PARSER_LABEL, "qwen_xml"),
            (REASONING_PARSER_LABEL, "atom_markers:</think>"),
            (REASONING_OPEN_MARKERS_LABEL, r#"["<think>"]"#),
        ];
        let atom = profile(RuntimeType::Atom, &labels).unwrap();
        let dialect = &atom.dialect;
        assert_eq!(dialect.end_token_ids, [7, 9]);
        assert!(!dialect.cut_at_stops && dialect.force_skip_special);
        assert_eq!(dialect.usage, UsagePlacement::OnFinishChunk);
        assert_eq!(dialect.tool_parser.as_deref(), Some("qwen_xml"));
        let reasoning = &dialect.reasoning;
        assert_eq!(
            reasoning.parser_name.as_deref(),
            Some("atom_markers:</think>")
        );
        assert_eq!(reasoning.open_markers, ["<think>"]);
        assert_eq!(atom.caps, ATOM_GRPC);
        // A worker whose usage does not ride the finish chunk ends every stream with it.
        let atom = profile(RuntimeType::Atom, &[]).unwrap();
        assert_eq!(atom.dialect.usage, UsagePlacement::TrailingChunkAlways);
    }

    /// Another runtime's replies are read as the router reads them, and its end ids,
    /// labelled or not, give it no profile.
    #[test]
    fn another_runtimes_profile_reads_replies_as_the_router_does() {
        let rendered = profile(RuntimeType::Sglang, &[("chat_template", "{{ m }}")]).unwrap();
        assert_eq!(*rendered.dialect, ReplyDialect::default());
        assert_eq!(rendered.caps, Capabilities::default());
        assert_eq!(
            profile(RuntimeType::Sglang, &[(EOS_TOKEN_IDS_LABEL, "[7]")]),
            None
        );
    }

    /// The bridge's usage chunk stays the router's: under include_usage only.
    #[test]
    fn the_bridges_profile_reads_as_atoms_servers_with_the_routers_usage_chunk() {
        let bridge = ModelProfile::bridge(&app_context(), vec![5]);
        let dialect = &bridge.dialect;
        assert_eq!(dialect.end_token_ids, [5]);
        assert!(!dialect.cut_at_stops && dialect.opening_empty_delta);
        assert_eq!(dialect.usage, UsagePlacement::IncludeUsageOnly);
        assert_eq!(dialect.reasoning.open_markers, [THINK_OPEN]);
        assert_eq!(bridge.caps, Capabilities::default());
    }
}
