// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors

//! `/v1/responses` on the bridge, as the OpenAI server serves it
//! (`serving_responses.py` and its `/v1/responses` route): the request, read
//! as loosely as there, becomes a chat (`to_chat`) that the bridge's chat
//! route serves, and the chat's reply becomes the Responses object
//! (`to_response`) or event stream (`ResponseStream`).
//!
//! The mesh's own Responses (`routers/openai/responses`, the gRPC routers')
//! is not this one: it parses the strict typed request, which refuses
//! Codex's history shapes, and stores responses, which the OpenAI server does
//! not. Like the OpenAI server, this one keeps no state: a response is not
//! stored, and `previous_response_id`, `conversation` and `background` are
//! refused.

use std::sync::{Arc, OnceLock};

use serde_json::{json, Map, Value};

use super::{
    chat_reply::{event_frame, ChatStreamReader, ChatUsage},
    messages::ModelDefaults,
};

/// Codex's tool and history shapes the OpenAI server rewrites into function
/// calls (`normalize_codex_request`); not carried here yet.
const CODEX_TOOLS: [&str; 3] = ["custom", "namespace", "tool_search"];
const CODEX_ITEMS: [&str; 4] = [
    "custom_tool_call",
    "custom_tool_call_output",
    "tool_search_call",
    "tool_search_output",
];

/// Why a request is refused, and the error code it is refused with.
#[derive(Debug, PartialEq)]
pub(crate) struct Refusal {
    pub code: &'static str,
    pub message: String,
}

impl Refusal {
    fn invalid(message: impl Into<String>) -> Self {
        Self {
            code: "invalid_request",
            message: message.into(),
        }
    }

    fn unsupported(message: impl Into<String>) -> Self {
        Self {
            code: "unsupported_parameter",
            message: message.into(),
        }
    }
}

/// What the response echoes of its request, and how it is named.
#[derive(Debug, Clone)]
pub(crate) struct Echo {
    pub id: String,
    pub model: String,
    pub created_at: u64,
    request: Map<String, Value>,
    /// The engine's reason the reply ended with, filled in as the request
    /// runs (`Returned::leave_reason`): an abort, a rejection or an
    /// unschedulable request fails the response, which the chat's `stop`
    /// would not say.
    pub leave_reason: Arc<OnceLock<String>>,
}

impl Echo {
    /// The request's fields the response object carries (`_terminal_frame`).
    fn fill(&self, response: &mut Map<String, Value>) {
        let field = |name: &str| self.request.get(name).filter(|v| !v.is_null());
        response.insert("store".into(), json!(false));
        response.insert("previous_response_id".into(), Value::Null);
        response.insert(
            "parallel_tool_calls".into(),
            field("parallel_tool_calls").cloned().unwrap_or(json!(true)),
        );
        response.insert("tools".into(), field("tools").cloned().unwrap_or(json!([])));
        response.insert(
            "metadata".into(),
            field("metadata").cloned().unwrap_or(json!({})),
        );
        response.insert(
            "tool_choice".into(),
            field("tool_choice").cloned().unwrap_or(json!("auto")),
        );
        for name in ["instructions", "max_output_tokens", "temperature", "top_p"] {
            if let Some(value) = field(name) {
                response.insert(name.into(), value.clone());
            }
        }
    }
}

/// A request as the chat the bridge serves, and what its response echoes.
#[derive(Debug)]
pub(crate) struct ResponsesChat {
    pub chat: Map<String, Value>,
    pub echo: Echo,
}

/// Text of content parts: input, output and plain text, joined (`_content_text`).
fn content_text(content: &Value) -> String {
    match content {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|part| match part {
                Value::String(s) => Some(s.as_str()),
                Value::Object(p) => match p.get("type").and_then(Value::as_str) {
                    None | Some("input_text" | "output_text" | "text") => {
                        p.get("text").and_then(Value::as_str)
                    }
                    _ => None,
                },
                _ => None,
            })
            .collect(),
        other => other.to_string(),
    }
}

/// A message's content as chat content: its text, or chat parts where it
/// carries an image, which the chat route refuses (`_content`).
fn content(content: &Value) -> Value {
    let parts = content.as_array().filter(|parts| {
        parts
            .iter()
            .any(|p| p.get("type") == Some(&json!("input_image")))
    });
    let Some(parts) = parts else {
        return json!(content_text(content));
    };
    let parts: Vec<Value> = parts
        .iter()
        .filter_map(|part| match part.get("type").and_then(Value::as_str) {
            Some("input_image") => {
                let url = part.get("image_url").cloned().unwrap_or(Value::Null);
                let url = url.get("url").cloned().unwrap_or(url);
                Some(json!({"type": "image_url", "image_url": {"url": url}}))
            }
            _ => {
                let text = content_text(&json!([part]));
                (!text.is_empty()).then(|| json!({"type": "text", "text": text}))
            }
        })
        .collect();
    json!(parts)
}

/// A tool's output as the tool message's content (`_tool_output`).
fn tool_output(output: &Value) -> Value {
    match output {
        Value::Array(_) if content(output).is_array() => content(output),
        Value::Null => json!(""),
        Value::String(_) => output.clone(),
        other => json!(other.to_string()),
    }
}

fn role_message(role: &str, content: Value) -> Value {
    let role = match role {
        "user" | "assistant" | "system" => role,
        _ => "user",
    };
    json!({"role": role, "content": content})
}

/// A string field of an item, or "" (`_string_field`).
fn text_field<'a>(item: &'a Value, name: &str) -> &'a str {
    item.get(name).and_then(Value::as_str).unwrap_or("")
}

/// The chat messages of a request's `instructions` and `input`
/// (`responses_to_openai_messages`): items of an unknown type are skipped,
/// or read as a message where they name a role.
fn chat_messages(body: &Map<String, Value>) -> Result<Vec<Value>, Refusal> {
    let mut messages = Vec::new();
    if let Some(instructions) = body.get("instructions").and_then(Value::as_str) {
        if !instructions.is_empty() {
            messages.push(json!({"role": "system", "content": instructions}));
        }
    }
    let items = match body.get("input") {
        None | Some(Value::Null) => {
            messages.push(json!({"role": "user", "content": ""}));
            return Ok(messages);
        }
        Some(Value::String(text)) => {
            messages.push(json!({"role": "user", "content": text}));
            return Ok(messages);
        }
        Some(Value::Array(items)) => items,
        Some(_) => return Err(Refusal::invalid("input must be a string or an array")),
    };
    for item in items.iter().filter(|item| item.is_object()) {
        let kind = item.get("type").and_then(Value::as_str);
        let role = item.get("role").and_then(Value::as_str);
        let call_id = || {
            let call_id = text_field(item, "call_id");
            if call_id.is_empty() {
                text_field(item, "id")
            } else {
                call_id
            }
        };
        match kind {
            Some(kind) if CODEX_ITEMS.contains(&kind) => {
                return Err(Refusal::invalid(format!(
                    "{kind} items are not supported by the ATOM Rust frontend yet; use the \
                     OpenAI server (USE_ATOMESH_ENTRYPOINTS=0)"
                )))
            }
            None | Some("message") if item.get("role").is_some() => messages.push(role_message(
                role.unwrap_or("user"),
                content(&item["content"]),
            )),
            Some("function_call") => {
                let call_id = call_id();
                messages.push(
                    json!({"role": "assistant", "content": null, "tool_calls": [{
                        "id": call_id,
                        "type": "function",
                        "function": {"name": text_field(item, "name"),
                                     "arguments": text_field(item, "arguments")},
                    }]}),
                );
                if let Some(output) = item.get("output").filter(|o| !o.is_null()) {
                    messages.push(json!({"role": "tool", "tool_call_id": call_id,
                        "content": tool_output(output)}));
                }
            }
            Some("function_call_output") => messages.push(json!({
                "role": "tool",
                "tool_call_id": call_id(),
                "content": tool_output(item.get("output").unwrap_or(&Value::Null)),
            })),
            Some("reasoning") => {
                let text = match item.get("content") {
                    Some(Value::String(text)) => text.clone(),
                    Some(Value::Array(parts)) => parts
                        .iter()
                        .filter(|p| {
                            matches!(
                                p.get("type").and_then(Value::as_str),
                                None | Some("reasoning_text" | "summary_text")
                            )
                        })
                        .map(|p| text_field(p, "text"))
                        .collect::<Vec<_>>()
                        .join("\n"),
                    _ => String::new(),
                };
                messages
                    .push(json!({"role": "assistant", "content": null, "reasoning_content": text}));
            }
            _ if role.is_some() => messages.push(role_message(
                role.unwrap_or("user"),
                content(&item["content"]),
            )),
            _ => {}
        }
    }
    if messages.is_empty() {
        return Err(Refusal::invalid(
            "Request must contain at least one message",
        ));
    }
    Ok(messages)
}

/// The request's function tools as chat tools (`responses_tools_to_openai`):
/// flat or nested; other built-in tools are left out, as there.
fn chat_tools(tools: &[Value]) -> Result<Vec<Value>, Refusal> {
    let mut out = Vec::new();
    for tool in tools {
        match tool.get("type").and_then(Value::as_str) {
            Some("function") => {}
            Some(kind) if CODEX_TOOLS.contains(&kind) => {
                return Err(Refusal::invalid(format!(
                    "{kind} tools are not supported by the ATOM Rust frontend yet; use the \
                     OpenAI server (USE_ATOMESH_ENTRYPOINTS=0)"
                )))
            }
            _ => continue,
        }
        if let Some(function) = tool.get("function").filter(|f| f.is_object()) {
            out.push(json!({"type": "function", "function": function}));
        } else if let Some(name) = tool.get("name").and_then(Value::as_str) {
            out.push(json!({"type": "function", "function": {
                "name": name,
                "description": tool.get("description").filter(|d| !d.is_null()).cloned().unwrap_or(json!("")),
                "parameters": tool.get("parameters").filter(|p| !p.is_null()).cloned().unwrap_or(json!({})),
            }}));
        }
    }
    Ok(out)
}

/// The chat a Responses request is served as, as the OpenAI server's
/// `/v1/responses` builds it: its messages and function tools, a string
/// `tool_choice` (a forbidding one as `"none"`), `reasoning.effort` as the
/// template's `thinking_effort`, `text.format` as `response_format` (which
/// the chat route holds the reply to), and sampling falling back on the
/// model's `generation_config`.
pub(crate) fn to_chat(
    body: &Value,
    defaults: &ModelDefaults,
    served_model: &str,
) -> Result<ResponsesChat, Refusal> {
    let body = body
        .as_object()
        .ok_or_else(|| Refusal::invalid("Responses request must be a JSON object"))?;
    let truthy = |name: &str| {
        body.get(name)
            .is_some_and(|v| !matches!(v, Value::Null | Value::Bool(false)) && v != "")
    };
    if body.get("background") == Some(&Value::Bool(true)) {
        return Err(Refusal::unsupported(
            "Background mode is not supported. Please set 'background' to false or omit it.",
        ));
    }
    for name in ["previous_response_id", "conversation"] {
        if truthy(name) {
            return Err(Refusal::unsupported(format!(
                "{name} is not supported on this server. Include conversation history in 'input'."
            )));
        }
    }
    let mut chat = Map::new();
    chat.insert("model".into(), json!(served_model));
    chat.insert("messages".into(), json!(chat_messages(body)?));
    if let Some(Value::Array(tools)) = body.get("tools") {
        let tools = chat_tools(tools)?;
        if !tools.is_empty() {
            chat.insert("tools".into(), json!(tools));
        }
    }
    match body.get("tool_choice") {
        Some(choice @ Value::String(_)) => {
            chat.insert("tool_choice".into(), choice.clone());
        }
        Some(choice) if choice.get("type") == Some(&json!("none")) => {
            chat.insert("tool_choice".into(), json!("none"));
        }
        _ => {}
    }
    let reasoning = body.get("reasoning").unwrap_or(&Value::Null);
    if let Some(effort) = reasoning.get("effort").filter(|e| !e.is_null()) {
        chat.insert(
            "chat_template_kwargs".into(),
            json!({"thinking_effort": effort}),
        );
    }
    match body.get("text").and_then(|text| text.get("format")) {
        Some(format) if format.get("type") == Some(&json!("json_schema")) => {
            let schema = Map::from_iter(
                ["name", "schema", "strict"]
                    .into_iter()
                    .filter_map(|k| Some((k.to_string(), format.get(k)?.clone()))),
            );
            chat.insert(
                "response_format".into(),
                json!({"type": "json_schema", "json_schema": schema}),
            );
        }
        Some(format) if format.get("type") == Some(&json!("json_object")) => {
            chat.insert("response_format".into(), json!({"type": "json_object"}));
        }
        _ => {}
    }
    if let Some(max) = body.get("max_output_tokens").filter(|v| !v.is_null()) {
        chat.insert("max_tokens".into(), max.clone());
    }
    for name in ["temperature", "top_p", "top_k"] {
        let sent = body.get(name).filter(|v| !v.is_null());
        if let Some(value) = sent.or_else(|| defaults.sampling_defaults.get(name)) {
            chat.insert(name.into(), value.clone());
        }
    }
    if let Some(stop) = body.get("stop").filter(|v| !v.is_null()) {
        chat.insert("stop".into(), stop.clone());
    }
    let stream = body.get("stream") == Some(&Value::Bool(true));
    chat.insert("stream".into(), json!(stream));
    if stream {
        chat.insert("stream_options".into(), json!({"include_usage": true}));
    }
    let id = format!("resp_{}", &uuid::Uuid::new_v4().simple().to_string()[..24]);
    let created_at = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    Ok(ResponsesChat {
        chat,
        echo: Echo {
            id,
            model: served_model.to_string(),
            created_at,
            request: body.clone(),
            leave_reason: Arc::default(),
        },
    })
}

/// The response's terminal status (`response_status`): a reply cut off at its
/// length is incomplete, an error failed -- the engine's `aborted`,
/// `rejected` or `unschedulable: ...` among them.
fn terminal(
    finish: Option<&str>,
    leave_reason: Option<&str>,
    error: Option<Value>,
) -> Map<String, Value> {
    // The engine ended it without a reply: failed, with its reason as the code.
    let error = error.or_else(|| {
        let reason = leave_reason?;
        let code = reason.split(':').next().unwrap_or(reason);
        matches!(code, "unschedulable" | "rejected" | "aborted")
            .then(|| json!({"code": code, "message": reason}))
    });
    let status = match (&error, finish) {
        (Some(_), _) => "failed",
        (None, Some("length")) => "incomplete",
        _ => "completed",
    };
    Map::from_iter([
        ("status".into(), json!(status)),
        ("error".into(), error.unwrap_or(Value::Null)),
        (
            "incomplete_details".into(),
            if status == "incomplete" {
                json!({"reason": "max_output_tokens"})
            } else {
                Value::Null
            },
        ),
    ])
}

/// A chat's usage as a response's (`input_tokens_details.cached_tokens`).
fn responses_usage(usage: &ChatUsage) -> Value {
    json!({
        "input_tokens": usage.prompt,
        "output_tokens": usage.completion,
        "total_tokens": usage.prompt + usage.completion,
        "input_tokens_details": {"cached_tokens": usage.cached},
    })
}

/// A whole chat reply as the Responses object (`build_responses_response`):
/// reasoning, message and function_call items.
pub(crate) fn to_response(chat: &Value, echo: &Echo) -> Value {
    let choice = &chat["choices"][0];
    let message = &choice["message"];
    let id = &echo.id;
    let mut output = Vec::new();
    if let Some(thought) = message["reasoning_content"]
        .as_str()
        .filter(|t| !t.is_empty())
    {
        output.push(
            json!({"id": format!("reasoning_{id}"), "type": "reasoning", "summary": [],
            "content": [{"type": "reasoning_text", "text": thought}], "status": "completed"}),
        );
    }
    if let Some(text) = message["content"].as_str().filter(|t| !t.is_empty()) {
        output.push(
            json!({"id": format!("msg_{id}"), "type": "message", "role": "assistant",
            "content": [{"type": "output_text", "text": text}], "status": "completed"}),
        );
    }
    for call in message["tool_calls"].as_array().into_iter().flatten() {
        output.push(
            json!({"id": call["id"], "type": "function_call", "call_id": call["id"],
            "name": call["function"]["name"], "arguments": call["function"]["arguments"],
            "status": "completed"}),
        );
    }
    let terminal = terminal(
        choice["finish_reason"].as_str(),
        echo.leave_reason.get().map(String::as_str),
        None,
    );
    if terminal["status"] != "completed" {
        if let Some(last) = output.last_mut() {
            last["status"] = json!("incomplete");
        }
    }
    let mut response = Map::from_iter([
        ("id".into(), json!(id)),
        ("object".into(), json!("response")),
        ("created_at".into(), json!(echo.created_at)),
    ]);
    response.extend(terminal);
    response.insert("model".into(), json!(echo.model));
    response.insert("output".into(), json!(output));
    response.insert(
        "usage".into(),
        responses_usage(&ChatUsage::of(&chat["usage"])),
    );
    echo.fill(&mut response);
    Value::Object(response)
}

/// One function call as it streams.
#[derive(Debug, Default)]
struct CallState {
    output_index: usize,
    item_id: String,
    call_id: String,
    name: String,
    arguments: String,
    added: bool,
}

/// A chat's SSE as the Responses event stream, as `ResponseStreamEmitter`
/// writes it: `response.created` and `response.in_progress`, each output item
/// (reasoning, message, function_call) added, streamed and done in turn, and
/// `response.completed`, `response.incomplete` or `response.failed`.
pub(crate) struct ResponseStream {
    echo: Echo,
    sequence: u64,
    next_output_index: usize,
    opened: bool,
    message_id: String,
    reasoning: Option<(usize, String)>,
    reasoning_text: String,
    message: Option<(usize, String)>,
    text: String,
    calls: Vec<CallState>,
    has_calls: bool,
    completed: Vec<Value>,
    item_status: &'static str,
    finish: Option<String>,
    usage: Option<ChatUsage>,
}

impl ResponseStream {
    pub(crate) fn new(echo: Echo) -> Self {
        Self {
            echo,
            sequence: 0,
            next_output_index: 0,
            opened: false,
            message_id: format!("msg_{}", uuid::Uuid::new_v4().simple()),
            reasoning: None,
            reasoning_text: String::new(),
            message: None,
            text: String::new(),
            calls: Vec::new(),
            has_calls: false,
            completed: Vec::new(),
            item_status: "completed",
            finish: None,
            usage: None,
        }
    }

    fn event(&mut self, kind: &str, mut data: Map<String, Value>) -> String {
        data.insert("type".into(), json!(kind));
        data.insert("sequence_number".into(), json!(self.sequence));
        self.sequence += 1;
        event_frame(kind, Value::Object(data))
    }

    fn item_event(&mut self, kind: &str, index: usize, item_id: &str, fields: Value) -> String {
        let mut data = Map::from_iter([
            ("output_index".into(), json!(index)),
            ("item_id".into(), json!(item_id)),
        ]);
        data.extend(fields.as_object().cloned().unwrap_or_default());
        self.event(kind, data)
    }

    fn open(&mut self, out: &mut Vec<String>) {
        if self.opened {
            return;
        }
        self.opened = true;
        let echo = &self.echo;
        let created = json!({"id": echo.id, "object": "response", "created_at": echo.created_at,
            "status": "in_progress", "model": echo.model, "output": []});
        let in_progress = json!({"id": echo.id, "object": "response", "status": "in_progress"});
        out.push(self.event(
            "response.created",
            Map::from_iter([("response".into(), created)]),
        ));
        out.push(self.event(
            "response.in_progress",
            Map::from_iter([("response".into(), in_progress)]),
        ));
    }

    fn allocate(&mut self, prefix: &str) -> (usize, String) {
        let index = self.next_output_index;
        self.next_output_index += 1;
        (index, format!("{prefix}_{}", uuid::Uuid::new_v4().simple()))
    }

    fn item_added(&mut self, index: usize, item: Value) -> String {
        self.event(
            "response.output_item.added",
            Map::from_iter([("output_index".into(), json!(index)), ("item".into(), item)]),
        )
    }

    fn item_done(&mut self, index: usize, item: Value) -> String {
        self.completed.push(item.clone());
        self.event(
            "response.output_item.done",
            Map::from_iter([("output_index".into(), json!(index)), ("item".into(), item)]),
        )
    }

    fn on_reasoning(&mut self, text: &str, out: &mut Vec<String>) {
        self.close_message(out);
        let (index, item_id) = match self.reasoning.clone() {
            Some(open) => open,
            None => {
                let (index, item_id) = self.allocate("rs");
                let item = json!({"id": item_id, "type": "reasoning", "summary": [],
                    "content": [], "status": "in_progress"});
                out.push(self.item_added(index, item));
                out.push(self.item_event(
                    "response.content_part.added",
                    index,
                    &item_id,
                    json!({"content_index": 0, "part": {"type": "reasoning_text", "text": ""}}),
                ));
                self.reasoning = Some((index, item_id.clone()));
                (index, item_id)
            }
        };
        self.reasoning_text.push_str(text);
        out.push(self.item_event(
            "response.reasoning_text.delta",
            index,
            &item_id,
            json!({"content_index": 0, "delta": text}),
        ));
    }

    fn flush_reasoning(&mut self, out: &mut Vec<String>) {
        let Some((index, item_id)) = self.reasoning.take() else {
            return;
        };
        let text = std::mem::take(&mut self.reasoning_text);
        let part = json!({"type": "reasoning_text", "text": text});
        out.push(self.item_event(
            "response.reasoning_text.done",
            index,
            &item_id,
            json!({"content_index": 0, "text": text}),
        ));
        out.push(self.item_event(
            "response.content_part.done",
            index,
            &item_id,
            json!({"content_index": 0, "part": part}),
        ));
        let item = json!({"id": item_id, "type": "reasoning", "summary": [],
            "content": [part], "status": self.item_status});
        out.push(self.item_done(index, item));
    }

    fn on_text(&mut self, text: &str, out: &mut Vec<String>) {
        self.flush_reasoning(out);
        let (index, item_id) = match self.message.clone() {
            Some(open) => open,
            None => {
                self.text.clear();
                let (index, item_id) = self.allocate("msg");
                let item =
                    json!({"id": item_id, "type": "message", "role": "assistant", "content": []});
                out.push(self.item_added(index, item));
                out.push(self.item_event(
                    "response.content_part.added",
                    index,
                    &item_id,
                    json!({"content_index": 0, "part": {"type": "output_text", "text": ""}}),
                ));
                self.message = Some((index, item_id.clone()));
                (index, item_id)
            }
        };
        self.text.push_str(text);
        out.push(self.item_event(
            "response.output_text.delta",
            index,
            &item_id,
            json!({"content_index": 0, "delta": text}),
        ));
    }

    fn close_message(&mut self, out: &mut Vec<String>) {
        let Some((index, item_id)) = self.message.take() else {
            return;
        };
        let part = json!({"type": "output_text", "text": self.text});
        out.push(self.item_event(
            "response.output_text.done",
            index,
            &item_id,
            json!({"content_index": 0, "text": self.text}),
        ));
        out.push(self.item_event(
            "response.content_part.done",
            index,
            &item_id,
            json!({"content_index": 0, "part": part}),
        ));
        let item = json!({"id": item_id, "type": "message", "role": "assistant",
            "content": [part], "status": self.item_status});
        out.push(self.item_done(index, item));
    }

    /// A call's item is added once both its id and its name are known.
    fn add_call(&mut self, index: usize, out: &mut Vec<String>) {
        let call = &self.calls[index];
        if call.added || call.call_id.is_empty() || call.name.is_empty() {
            return;
        }
        let (output_index, item_id) = self.allocate("fc");
        let call = &mut self.calls[index];
        (call.output_index, call.item_id, call.added) = (output_index, item_id.clone(), true);
        let item = json!({"id": item_id, "type": "function_call", "call_id": call.call_id,
            "name": call.name, "arguments": "", "status": "in_progress"});
        let arguments = call.arguments.clone();
        out.push(self.item_added(output_index, item));
        if !arguments.is_empty() {
            out.push(self.item_event(
                "response.function_call_arguments.delta",
                output_index,
                &item_id,
                json!({"delta": arguments}),
            ));
        }
    }

    fn on_call(&mut self, delta: &Value, out: &mut Vec<String>) {
        let index = delta["index"].as_u64().unwrap_or(0) as usize;
        while self.calls.len() <= index {
            self.calls.push(CallState::default());
        }
        let id = delta["id"].as_str().filter(|s| !s.is_empty());
        let name = delta
            .pointer("/function/name")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty());
        if id.is_some() || name.is_some() {
            self.flush_reasoning(out);
            self.close_message(out);
            let call = &mut self.calls[index];
            if let Some(id) = id {
                call.call_id = id.to_string();
            }
            if let Some(name) = name {
                call.name = name.to_string();
            }
            self.add_call(index, out);
        }
        let arguments = delta
            .pointer("/function/arguments")
            .and_then(Value::as_str)
            .unwrap_or("");
        if arguments.is_empty() {
            return;
        }
        self.has_calls = true;
        self.calls[index].arguments.push_str(arguments);
        let call = &self.calls[index];
        if call.added {
            let (output_index, item_id) = (call.output_index, call.item_id.clone());
            out.push(self.item_event(
                "response.function_call_arguments.delta",
                output_index,
                &item_id,
                json!({"delta": arguments}),
            ));
        } else {
            self.add_call(index, out);
        }
    }

    fn finish_calls(&mut self, out: &mut Vec<String>) {
        self.close_message(out);
        for index in 0..self.calls.len() {
            let call = &self.calls[index];
            if !call.added {
                continue;
            }
            let (output_index, item_id) = (call.output_index, call.item_id.clone());
            let item = json!({"id": item_id, "type": "function_call", "call_id": call.call_id,
                "name": call.name, "arguments": call.arguments, "status": self.item_status});
            let arguments = call.arguments.clone();
            out.push(self.item_event(
                "response.function_call_arguments.done",
                output_index,
                &item_id,
                json!({"arguments": arguments}),
            ));
            out.push(self.item_done(output_index, item));
        }
    }

    /// The frames that end the stream, with its `terminal` status.
    fn end(&mut self, terminal: Map<String, Value>) -> Vec<String> {
        let mut out = Vec::new();
        self.open(&mut out);
        let status = terminal["status"]
            .as_str()
            .unwrap_or("completed")
            .to_string();
        if status != "completed" {
            self.item_status = "incomplete";
        }
        self.flush_reasoning(&mut out);
        if self.has_calls || self.calls.iter().any(|c| c.added) {
            self.finish_calls(&mut out);
        } else {
            self.close_message(&mut out);
        }
        let mut output = self.completed.clone();
        if output.is_empty() && status == "completed" {
            output.push(
                json!({"id": self.message_id, "type": "message", "role": "assistant",
                "content": [{"type": "output_text", "text": self.text}]}),
            );
        }
        let echo = &self.echo;
        let mut response = Map::from_iter([
            ("id".into(), json!(echo.id)),
            ("object".into(), json!("response")),
            ("created_at".into(), json!(echo.created_at)),
        ]);
        response.extend(terminal);
        response.insert("model".into(), json!(echo.model));
        response.insert("output".into(), json!(output));
        if let Some(usage) = &self.usage {
            response.insert("usage".into(), responses_usage(usage));
        }
        echo.fill(&mut response);
        let kind = format!("response.{status}");
        out.push(self.event(
            &kind,
            Map::from_iter([("response".into(), Value::Object(response))]),
        ));
        out
    }
}

impl ChatStreamReader for ResponseStream {
    fn chunk(&mut self, chunk: &Value) -> Vec<String> {
        let mut out = Vec::new();
        self.open(&mut out);
        if let Some(usage) = chunk.get("usage").filter(|u| u.is_object()) {
            self.usage = Some(ChatUsage::of(usage));
        }
        let Some(choice) = chunk.pointer("/choices/0") else {
            return out;
        };
        let delta = &choice["delta"];
        if let Some(thought) = delta["reasoning_content"]
            .as_str()
            .filter(|t| !t.is_empty())
        {
            self.on_reasoning(thought, &mut out);
        }
        if let Some(text) = delta["content"].as_str().filter(|t| !t.is_empty()) {
            self.on_text(text, &mut out);
        }
        for call in delta["tool_calls"].as_array().into_iter().flatten() {
            self.on_call(call, &mut out);
        }
        if let Some(finish) = choice["finish_reason"].as_str() {
            self.finish = Some(finish.to_string());
        }
        out
    }

    fn finished(&self) -> bool {
        self.finish.is_some()
    }

    fn finish(&mut self) -> Vec<String> {
        let finish = self.finish.clone();
        let leave_reason = self.echo.leave_reason.get().cloned();
        self.end(terminal(finish.as_deref(), leave_reason.as_deref(), None))
    }

    fn fail(&mut self, message: &str) -> Vec<String> {
        self.end(terminal(
            None,
            None,
            Some(json!({"code": "server_error", "message": message})),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn convert(body: Value) -> Result<ResponsesChat, Refusal> {
        let defaults = ModelDefaults {
            sampling_defaults: Map::from_iter([("top_p".into(), json!(0.95))]),
            ..ModelDefaults::default()
        };
        to_chat(&body, &defaults, "served")
    }

    #[test]
    fn codexs_history_becomes_the_chat_the_openai_server_renders() {
        let body = json!({
            "model": "gpt", "instructions": "be brief", "stream": true,
            "reasoning": {"effort": "max", "summary": "auto"},
            "tool_choice": "auto", "max_output_tokens": 9, "include": ["x"],
            "tools": [{"type": "function", "name": "f", "parameters": {"type": "object"}},
                      {"type": "web_search_preview"}],
            "input": [
                {"role": "developer", "content": "dev"},
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "q"}]},
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": "s"}],
                 "content": [{"type": "reasoning_text", "text": "r"}]},
                {"type": "message", "role": "assistant",
                 "content": [{"type": "output_text", "text": "a"}]},
                {"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c1", "output": "ok"},
                {"type": "item_reference", "id": "x"},
            ],
        });
        let ResponsesChat { chat, echo } = convert(body).unwrap();
        assert_eq!(
            Value::Object(chat),
            json!({
                "model": "served", "stream": true, "stream_options": {"include_usage": true},
                "max_tokens": 9, "top_p": 0.95, "tool_choice": "auto",
                "chat_template_kwargs": {"thinking_effort": "max"},
                "tools": [{"type": "function", "function": {
                    "name": "f", "description": "", "parameters": {"type": "object"}}}],
                "messages": [
                    {"role": "system", "content": "be brief"},
                    {"role": "user", "content": "dev"},
                    {"role": "user", "content": "q"},
                    {"role": "assistant", "content": null, "reasoning_content": "r"},
                    {"role": "assistant", "content": "a"},
                    {"role": "assistant", "content": null, "tool_calls": [{"id": "c1",
                        "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
                    {"role": "tool", "tool_call_id": "c1", "content": "ok"},
                ],
            })
        );
        assert!(echo.id.starts_with("resp_") && echo.id.len() == 29);
    }

    #[test]
    fn state_and_codex_tools_are_refused() {
        for (body, code) in [
            (
                json!({"input": "q", "previous_response_id": "resp_1"}),
                "unsupported_parameter",
            ),
            (
                json!({"input": "q", "conversation": "conv_1"}),
                "unsupported_parameter",
            ),
            (
                json!({"input": "q", "background": true}),
                "unsupported_parameter",
            ),
            (
                json!({"input": "q", "tools": [{"type": "custom", "name": "apply_patch"}]}),
                "invalid_request",
            ),
            (
                json!({"input": [{"type": "custom_tool_call_output", "call_id": "c"}]}),
                "invalid_request",
            ),
            (json!({"input": 3}), "invalid_request"),
        ] {
            assert_eq!(convert(body).unwrap_err().code, code);
        }
    }

    fn echo() -> Echo {
        convert(json!({"input": "q", "temperature": 0.2, "metadata": {"k": "v"}}))
            .unwrap()
            .echo
    }

    /// The engine's own end, which the chat's `stop` folds away, fails the
    /// response as `response_status` fails it; an ordinary end completes it.
    #[test]
    fn an_engine_that_ended_the_request_fails_the_response() {
        let chat = json!({"choices": [{"finish_reason": "stop", "message": {"content": ""}}]});
        assert_eq!(to_response(&chat, &echo())["status"], "completed");
        for (reason, code) in [
            ("aborted", "aborted"),
            ("unschedulable: prompt exceeds the KV pool", "unschedulable"),
        ] {
            let echo = echo();
            echo.leave_reason.set(reason.into()).unwrap();
            let response = to_response(&chat, &echo);
            assert_eq!(response["status"], "failed");
            assert_eq!(response["error"], json!({"code": code, "message": reason}));
        }
    }

    #[test]
    fn a_chat_reply_becomes_the_response_object() {
        let chat = json!({"choices": [{"finish_reason": "length", "message": {
            "reasoning_content": "r", "content": "a",
            "tool_calls": [{"id": "c", "function": {"name": "f", "arguments": "{\"x"}}]}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2,
                      "prompt_tokens_details": {"cached_tokens": 4}}});
        let echo = echo();
        let response = to_response(&chat, &echo);
        let kinds: Vec<&str> = response["output"]
            .as_array()
            .unwrap()
            .iter()
            .map(|item| item["type"].as_str().unwrap())
            .collect();
        assert_eq!(kinds, ["reasoning", "message", "function_call"]);
        assert_eq!(response["output"][2]["status"], "incomplete");
        assert_eq!(response["status"], "incomplete");
        assert_eq!(
            response["incomplete_details"],
            json!({"reason": "max_output_tokens"})
        );
        assert_eq!(
            response["usage"],
            json!({"input_tokens": 5, "output_tokens": 2,
            "total_tokens": 7, "input_tokens_details": {"cached_tokens": 4}})
        );
        assert_eq!(response["output"][1]["id"], format!("msg_{}", echo.id));
        assert_eq!(
            (response["store"].clone(), response["temperature"].clone()),
            (json!(false), json!(0.2))
        );
        assert_eq!(response["metadata"], json!({"k": "v"}));
    }

    fn events(frames: &[String]) -> Vec<String> {
        frames
            .iter()
            .map(|f| {
                f.lines()
                    .next()
                    .unwrap()
                    .trim_start_matches("event: ")
                    .to_string()
            })
            .collect()
    }

    #[test]
    fn a_chat_stream_becomes_the_responses_event_sequence() {
        let mut stream = ResponseStream::new(echo());
        let mut frames = Vec::new();
        for chunk in [
            json!({"choices": [{"delta": {"reasoning_content": "r"}}]}),
            json!({"choices": [{"delta": {"content": "a"}}]}),
            json!({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c", "function": {"name": "f"}}]}}]}),
            json!({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "{}"}}]}}]}),
            json!({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}),
            json!({"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2}}),
        ] {
            frames.extend(stream.chunk(&chunk));
        }
        frames.extend(stream.finish());
        assert_eq!(
            events(&frames),
            [
                "response.created",
                "response.in_progress",
                "response.output_item.added",
                "response.content_part.added",
                "response.reasoning_text.delta",
                "response.reasoning_text.done",
                "response.content_part.done",
                "response.output_item.done",
                "response.output_item.added",
                "response.content_part.added",
                "response.output_text.delta",
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",
                "response.output_item.added",
                "response.function_call_arguments.delta",
                "response.function_call_arguments.done",
                "response.output_item.done",
                "response.completed",
            ]
        );
        let last: Value = serde_json::from_str(
            frames
                .last()
                .unwrap()
                .lines()
                .nth(1)
                .unwrap()
                .trim_start_matches("data: "),
        )
        .unwrap();
        assert_eq!(last["sequence_number"], 18);
        assert_eq!(last["response"]["output"][2]["call_id"], "c");
        assert_eq!(last["response"]["usage"]["input_tokens"], 3);
        // A failure still closes what it opened and ends the response.
        let mut stream = ResponseStream::new(echo());
        let mut frames = stream.chunk(&json!({"choices": [{"delta": {"content": "a"}}]}));
        frames.extend(stream.fail("engine gone"));
        assert_eq!(events(&frames).last().unwrap(), "response.failed");
        assert!(frames.last().unwrap().contains(r#""status":"incomplete""#));
    }
}
