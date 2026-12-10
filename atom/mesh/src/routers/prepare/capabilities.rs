// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! What a model's workers take (`Capabilities`), set with its profile (`ModelProfile`):
//! a request asking for more is refused where the gRPC routers enter their `Pipeline`.

use axum::response::Response;
use serde_json::{Map, Value};

use super::inference::ParsedInference;
use crate::{
    app_context::AppContext,
    protocols::{
        chat::{ChatCompletionRequest, ChatMessage},
        generate::GenerateRequest,
    },
    routers::comm::error,
};

/// What a model's workers take; by default all a router's own workers take.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Capabilities {
    /// Image, video, audio or embedding input.
    pub media: bool,
    /// The tools a message declares.
    pub message_tools: bool,
    /// A tool's or tool choice's namespace.
    pub namespaced_tools: bool,
    /// The deprecated `functions` and `function_call`.
    pub legacy_functions: bool,
    pub responses_api: bool,
    /// A completion's logprobs; else it is answered without them.
    pub completion_logprobs: bool,
    /// A chat's structured output (`StructuredOutput`), whose constraint the worker derives:
    /// the chat's `tools`, `tool_choice` and `thinking` are read as sent and its prompt
    /// renders with the kwargs the worker merges.
    pub structured_output: bool,
}

impl Default for Capabilities {
    fn default() -> Self {
        Self {
            media: true,
            message_tools: true,
            namespaced_tools: true,
            legacy_functions: true,
            responses_api: true,
            completion_logprobs: true,
            structured_output: false,
        }
    }
}

impl Capabilities {
    /// `model_id`'s, from its profile.
    pub(crate) fn of(context: &AppContext, model_id: Option<&str>) -> Self {
        let profile = model_id.and_then(|model| context.model_profile(model));
        profile.map(|p| p.caps).unwrap_or_default()
    }

    /// Whether a chat is read as the client sent it: for its structured output, or for
    /// what the workers refuse.
    pub(crate) fn reads_chat_as_sent(&self) -> bool {
        self.structured_output
            || !self.message_tools
            || !self.legacy_functions
            || !self.namespaced_tools
    }

    /// Why the workers cannot serve the chat `body`, as `sent` where the caller has it.
    pub(crate) fn refuse_chat(
        &self,
        body: &ChatCompletionRequest,
        sent: Option<&Map<String, Value>>,
    ) -> Option<Response> {
        if !self.media && ParsedInference::chat_carries_media(body) {
            return Some(media_refused());
        }
        if !self.message_tools && declares_message_tools(body, sent) {
            return Some(error::bad_request(
                "unsupported_message_tools",
                "ATOM gRPC workers are not sent the tools a message declares; route such chats \
                 to ATOM over HTTP",
            ));
        }
        let sent_field = |key: &str| {
            sent.and_then(|sent| sent.get(key))
                .is_some_and(|v| !v.is_null())
        };
        if !self.legacy_functions && (sent_field("functions") || sent_field("function_call")) {
            return Some(error::bad_request(
                "unsupported_functions",
                "ATOM gRPC workers take `tools` and `tool_choice`, not the deprecated `functions` \
                 and `function_call`",
            ));
        }
        if !self.namespaced_tools && declares_namespaced_tools(sent) {
            return Some(error::bad_request(
                "unsupported_namespaced_tools",
                "ATOM gRPC workers are not sent a tool's namespace; route chats with namespaced \
                 tools to ATOM over HTTP",
            ));
        }
        None
    }

    /// Why the workers cannot serve the `/generate` request `body`.
    pub(crate) fn refuse_generate(&self, body: &GenerateRequest) -> Option<Response> {
        (!self.media && ParsedInference::generate_carries_media(body)).then(media_refused)
    }

    /// Why the workers cannot serve a Responses request.
    pub(crate) fn refuse_responses(&self) -> Option<Response> {
        (!self.responses_api).then(|| {
            error::not_implemented(
                "unsupported_api",
                "Responses requires an HTTP backend for ATOM workers",
            )
        })
    }
}

/// Whether a tool, or the tool choice, of the chat as `sent` names a namespace, beside or
/// inside its function.
fn declares_namespaced_tools(sent: Option<&Map<String, Value>>) -> bool {
    let named = |v: Option<&Value>| v.is_some_and(|v| !v.is_null());
    let namespaced = |tool: &Value| {
        named(tool.get("namespace")) || named(tool.get("function").and_then(|f| f.get("namespace")))
    };
    let tools = sent.and_then(|sent| sent.get("tools")?.as_array());
    let choice = sent.and_then(|sent| sent.get("tool_choice"));
    tools.is_some_and(|tools| tools.iter().any(namespaced)) || choice.is_some_and(namespaced)
}

/// Whether a message of the chat declares tools of its own, on any role as `sent`.
fn declares_message_tools(body: &ChatCompletionRequest, sent: Option<&Map<String, Value>>) -> bool {
    let declared = |tools: Option<&Value>| {
        tools
            .and_then(Value::as_array)
            .is_some_and(|t| !t.is_empty())
    };
    let sent_messages = sent.and_then(|sent| sent.get("messages")?.as_array());
    let typed = body.messages.iter().any(|message| {
        matches!(message, ChatMessage::Developer { tools: Some(tools), .. } if !tools.is_empty())
    });
    typed || sent_messages.is_some_and(|messages| messages.iter().any(|m| declared(m.get("tools"))))
}

/// The workers take token ids alone, so a request's media would be dropped.
fn media_refused() -> Response {
    error::bad_request(
        "unsupported_media",
        "ATOM gRPC workers serve no image, video, audio or embedding input",
    )
}
