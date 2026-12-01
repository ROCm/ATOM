// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors

//! `/v1/messages` (Anthropic) on the bridge, as the OpenAI server serves it
//! (`serving_anthropic.py` and its `/v1/messages` route): the request becomes
//! a chat (`to_chat`), which the bridge's chat route prepares, runs and parses
//! like any other, and the chat's reply becomes Anthropic's message
//! (`to_message`) or event stream (`MessageStream`).
//!
//! What the chat route refuses (images; regex and EBNF grammars) it refuses
//! here too; its errors reach the client in Anthropic's shape through the
//! ingress's `MeshLocalError` formatting.

use std::{
    sync::{Arc, OnceLock},
    time::{Duration, Instant},
};

use axum::{body::Body, http::header, response::Response};
use bytes::Bytes;
use futures_util::StreamExt;
use serde_json::{json, Map, Value};
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;
use tracing::warn;

/// What the OpenAI server reads of the model for `/v1/messages` at startup,
/// which `TokenBridge.messages_defaults` hands over as JSON.
#[derive(Debug, Clone, Default)]
pub(crate) struct MessagesModel {
    /// `template_takes_mid_system`: a system message inside the conversation
    /// renders where it was sent; else it is folded into a user turn.
    pub takes_mid_system: bool,
    /// `resolve_reasoning_toggle`: the template kwarg that switches reasoning,
    /// and its off and on values.
    pub reasoning_toggle: Option<(String, Value, Value)>,
    /// The model's `generation_config` sampling defaults (`temperature`,
    /// `top_p`, `top_k`), which a message takes where it names none.
    pub sampling_defaults: Map<String, Value>,
    /// `template_opens_reasoning_implicitly`: the template begins its reply
    /// inside reasoning with no opener in the prompt.
    pub starts_in_reasoning: bool,
}

impl MessagesModel {
    pub(crate) fn from_json(raw: &str) -> Result<Self, String> {
        let raw: Map<String, Value> = serde_json::from_str(raw).map_err(|e| e.to_string())?;
        let reasoning_toggle = match raw.get("reasoning_toggle") {
            Some(Value::Array(t)) if t.len() == 3 => Some((
                t[0].as_str().ok_or("reasoning_toggle name")?.to_string(),
                t[1].clone(),
                t[2].clone(),
            )),
            _ => None,
        };
        let sampling_defaults = ["temperature", "top_p", "top_k"]
            .into_iter()
            .filter_map(|k| Some((k.to_string(), raw.get(k).filter(|v| !v.is_null())?.clone())))
            .collect();
        Ok(Self {
            takes_mid_system: raw.get("takes_mid_system") == Some(&Value::Bool(true)),
            reasoning_toggle,
            sampling_defaults,
            starts_in_reasoning: raw.get("starts_in_reasoning") == Some(&Value::Bool(true)),
        })
    }
}

/// How the model renders a chat, as far as a message's conversion depends on it.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Renderer {
    /// An encoder of ATOM's own reads `thinking` from the chat's body.
    pub encoder: bool,
    /// DeepSeek-V4.1's API contract: `output_config.effort` sets the
    /// reasoning effort (`anthropic_output_effort`).
    pub output_effort: bool,
}

/// What the reply needs to know of the message it answers.
#[derive(Debug, Clone)]
pub(crate) struct Reply {
    pub id: String,
    pub model: String,
    /// The client did not ask for thinking (`anthropic_drop_reasoning`): the
    /// reasoning is separated and withheld.
    pub drop_reasoning: bool,
    /// The engine's reason the reply ended with, filled in as the request
    /// runs (`Returned::leave_reason`): `stop_sequence` reads only there.
    pub leave_reason: Arc<OnceLock<String>>,
}

/// A message as the chat the bridge serves, and what its reply needs.
#[derive(Debug)]
pub(crate) struct MessagesChat {
    pub chat: Map<String, Value>,
    pub reply: Reply,
}

/// A required block field (`_block_field`).
fn block_field<'a>(block: &'a Value, key: &str) -> Result<&'a Value, String> {
    block.get(key).filter(|v| !v.is_null()).ok_or_else(|| {
        let kind = block.get("type").and_then(Value::as_str).unwrap_or("");
        format!("{kind} block requires '{key}'")
    })
}

fn block_text(block: &Value) -> Result<String, String> {
    block_field(block, "text")?
        .as_str()
        .map(str::to_string)
        .ok_or_else(|| "text block requires 'text' as a string".to_string())
}

fn blocks_of_type<'a>(blocks: &'a [Value], kind: &'a str) -> impl Iterator<Item = &'a Value> {
    blocks
        .iter()
        .filter(move |b| b.get("type") == Some(&json!(kind)))
}

fn has_image(content: &Value) -> bool {
    content
        .as_array()
        .is_some_and(|blocks| blocks_of_type(blocks, "image").next().is_some())
}

const IMAGES_NOT_HERE: &str = "images are allowed in user messages and tool results only, not in ";

/// Text and image blocks as chat content parts (`_parts`); the chat route
/// refuses the images.
fn parts(blocks: &[Value]) -> Result<Vec<Value>, String> {
    let mut parts = Vec::new();
    for block in blocks {
        match block.get("type").and_then(Value::as_str) {
            Some("text") => parts.push(json!({"type": "text", "text": block_text(block)?})),
            Some("image") => {
                let source = block.get("source").unwrap_or(&Value::Null);
                let url = match source.get("type").and_then(Value::as_str) {
                    Some("base64") => format!(
                        "data:{};base64,{}",
                        source["media_type"].as_str().unwrap_or(""),
                        source["data"].as_str().unwrap_or("")
                    ),
                    Some("url") => source["url"].as_str().unwrap_or("").to_string(),
                    _ => return Err("an image block needs a base64 or url source".into()),
                };
                parts.push(json!({"type": "image_url", "image_url": {"url": url}}));
            }
            _ => {}
        }
    }
    Ok(parts)
}

/// A system prompt, a string or text blocks, as one string (`_system_text`).
fn system_text(content: &Value, place: &str) -> Result<String, String> {
    let Some(blocks) = content.as_array() else {
        return Ok(content.as_str().unwrap_or("").to_string());
    };
    if has_image(content) {
        return Err(format!("{IMAGES_NOT_HERE}{place}"));
    }
    let mut texts = Vec::new();
    for block in blocks_of_type(blocks, "text") {
        let text = block_text(block)?;
        if !text.starts_with("x-anthropic-billing-header") {
            texts.push(text);
        }
    }
    Ok(texts.join("\n"))
}

/// Anthropic's messages as chat messages (`anthropic_to_openai_messages`).
fn chat_messages(body: &Value) -> Result<Vec<Value>, String> {
    let mut out = Vec::new();
    if let Some(system) = body.get("system").filter(|s| !s.is_null()) {
        let text = system_text(system, "the system prompt")?;
        if !text.is_empty() {
            out.push(json!({"role": "system", "content": text}));
        }
    }
    let empty = Vec::new();
    let messages = body
        .get("messages")
        .and_then(Value::as_array)
        .ok_or("messages must be an array")?;
    for message in messages {
        let role = message.get("role").and_then(Value::as_str).unwrap_or("");
        let content = message.get("content").unwrap_or(&Value::Null);
        let blocks = content.as_array().unwrap_or(&empty);
        match role {
            "assistant" if content.is_string() => {
                out.push(json!({"role": "assistant", "content": content}))
            }
            "assistant" if content.is_array() => {
                if has_image(content) {
                    return Err(format!("{IMAGES_NOT_HERE}assistant messages"));
                }
                let (mut texts, mut thoughts, mut calls) = (Vec::new(), Vec::new(), Vec::new());
                for block in blocks {
                    match block.get("type").and_then(Value::as_str) {
                        Some("text") => texts.push(block_text(block)?),
                        Some("thinking") => {
                            if let Some(t) = block["thinking"].as_str().filter(|t| !t.is_empty()) {
                                thoughts.push(t.to_string());
                            }
                        }
                        Some("tool_use") => {
                            let name = block.get("name").and_then(Value::as_str);
                            let name = name.filter(|n| !n.is_empty()).ok_or_else(|| {
                                "tool_use block requires a non-empty 'name'".to_string()
                            })?;
                            let input = block.get("input").cloned().unwrap_or(json!({}));
                            calls.push(json!({
                                "id": block_field(block, "id")?,
                                "type": "function",
                                "function": {"name": name, "arguments": input.to_string()},
                            }));
                        }
                        _ => {}
                    }
                }
                let text = texts.join("\n");
                let mut entry = json!({
                    "role": "assistant",
                    "content": if text.is_empty() { Value::Null } else { json!(text) },
                });
                if !thoughts.is_empty() {
                    entry["reasoning_content"] = json!(thoughts.join("\n"));
                }
                if !calls.is_empty() {
                    entry["tool_calls"] = json!(calls);
                }
                out.push(entry);
            }
            "user" if content.is_string() => out.push(json!({"role": "user", "content": content})),
            "user" if content.is_array() => {
                let mut texts = Vec::new();
                for block in blocks {
                    match block.get("type").and_then(Value::as_str) {
                        Some("text") => texts.push(block_text(block)?),
                        Some("tool_result") => {
                            let result = block.get("content").unwrap_or(&Value::Null);
                            let result = match result {
                                Value::Array(parts_) if has_image(result) => json!(parts(parts_)?),
                                Value::Array(parts_) => json!(blocks_of_type(parts_, "text")
                                    .map(|b| b["text"].as_str().unwrap_or(""))
                                    .collect::<Vec<_>>()
                                    .join("\n")),
                                Value::String(_) => result.clone(),
                                Value::Null => json!(""),
                                other => json!(other.to_string()),
                            };
                            // Tool results first: they answer the call just before.
                            out.push(json!({
                                "role": "tool",
                                "tool_call_id": block_field(block, "tool_use_id")?,
                                "content": result,
                            }));
                        }
                        _ => {}
                    }
                }
                if has_image(content) {
                    out.push(json!({"role": "user", "content": parts(blocks)?}));
                } else if !texts.is_empty() {
                    out.push(json!({"role": "user", "content": texts.join("\n")}));
                }
            }
            "system" => {
                let text = system_text(content, "system messages")?;
                if !text.is_empty() {
                    out.push(json!({"role": "system", "content": text}));
                }
            }
            "user" | "assistant" => {}
            _ => {
                return Err(format!(
                    r#"Unexpected role "{role}": messages take "user", "assistant" and "system""#
                ))
            }
        }
    }
    Ok(out)
}

/// `content` with `texts` added as text, before or after it (`_with_text`).
fn with_text(content: &Value, texts: &[Value], before: bool) -> Value {
    if let Value::Array(parts) = content {
        let added = texts.iter().map(|t| json!({"type": "text", "text": t}));
        let parts: Vec<Value> = if before {
            added.chain(parts.iter().cloned()).collect()
        } else {
            parts.iter().cloned().chain(added).collect()
        };
        return json!(parts);
    }
    let joined = texts
        .iter()
        .map(|t| t.as_str().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n\n");
    match content.as_str().filter(|c| !c.is_empty()) {
        None => json!(joined),
        Some(c) if before => json!(format!("{joined}\n\n{c}")),
        Some(c) => json!(format!("{c}\n\n{joined}")),
    }
}

/// System messages after the conversation has started, folded into user
/// turns, for a template that cannot take them (`fold_mid_system`): each
/// joins the next user message, past any tool results, else the user message
/// before it, else becomes a user message of its own.
fn fold_mid_system(messages: Vec<Value>) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::new();
    let mut pending: Vec<Value> = Vec::new();
    let flush_back = |out: &mut Vec<Value>, pending: &mut Vec<Value>| {
        match out.last_mut().filter(|m| m["role"] == "user") {
            Some(last) => last["content"] = with_text(&last["content"], pending, false),
            None => {
                out.push(json!({"role": "user", "content": with_text(&json!(""), pending, false)}))
            }
        }
        pending.clear();
    };
    let mut started = false;
    for mut message in messages {
        let role = message["role"].as_str().unwrap_or("").to_string();
        if role == "system" && started {
            pending.push(message["content"].clone());
            continue;
        }
        started = started || role != "system";
        if !pending.is_empty() && role == "user" {
            message["content"] = with_text(&message["content"], &pending, true);
            pending.clear();
        } else if !pending.is_empty() && role != "tool" {
            flush_back(&mut out, &mut pending);
        }
        out.push(message);
    }
    if !pending.is_empty() {
        flush_back(&mut out, &mut pending);
    }
    out
}

/// Anthropic tools as chat function tools (`anthropic_to_openai_tools`),
/// checked as `validate_tool_list` checks them.
fn chat_tools(tools: &[Value]) -> Result<Vec<Value>, String> {
    let mut seen = std::collections::HashSet::new();
    tools
        .iter()
        .enumerate()
        .map(|(i, tool)| {
            let name = tool.get("name").and_then(Value::as_str).unwrap_or("");
            if name.is_empty() {
                return Err(format!("tools[{i}].name must be a non-empty string"));
            }
            if !seen.insert(name) {
                return Err(format!("duplicate tool name: {name}"));
            }
            Ok(json!({"type": "function", "function": {
                "name": name,
                "description": tool.get("description").cloned().unwrap_or(json!("")),
                "parameters": tool.get("input_schema").cloned().unwrap_or(json!({})),
            }}))
        })
        .collect()
}

/// The chat a message is served as, as the OpenAI server's `/v1/messages`
/// builds it: its messages, tools, sampling (the model's
/// `generation_config` where the message names none), `thinking` answered in
/// the prompt (the template's own switch, or the encoder's `thinking`), and
/// `tool_choice: {"type": "none"}` as `"none"`; the other tool choices are
/// not held to, there as here.
pub(crate) fn to_chat(
    body: &Value,
    model: &MessagesModel,
    renderer: Renderer,
    served_model: &str,
) -> Result<MessagesChat, String> {
    let max_tokens = match body.get("max_tokens").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => match v.as_i64() {
            Some(n) if n >= 1 => Some(n),
            _ => return Err(format!("max_tokens must be at least 1, got {v}")),
        },
    };
    let tools = match body.get("tools") {
        Some(Value::Array(tools)) if !tools.is_empty() => Some(chat_tools(tools)?),
        Some(Value::Array(_) | Value::Null) | None => None,
        Some(_) => return Err("tools must be an array".into()),
    };
    let mut messages = chat_messages(body)?;
    if !model.takes_mid_system {
        messages = fold_mid_system(messages);
    }
    let mut chat = Map::new();
    chat.insert("model".into(), json!(served_model));
    chat.insert("messages".into(), json!(messages));
    if let Some(tools) = tools {
        chat.insert("tools".into(), json!(tools));
    }
    if body.pointer("/tool_choice/type") == Some(&json!("none")) {
        chat.insert("tool_choice".into(), json!("none"));
    }
    if let Some(max_tokens) = max_tokens {
        chat.insert("max_tokens".into(), json!(max_tokens));
    }
    for name in ["temperature", "top_p", "top_k"] {
        let sent = body.get(name).filter(|v| !v.is_null());
        if let Some(value) = sent.or_else(|| model.sampling_defaults.get(name)) {
            chat.insert(name.into(), value.clone());
        }
    }
    let stop_sequences: Vec<String> = match body.get("stop_sequences") {
        Some(Value::Array(stops)) => stops
            .iter()
            .map(|s| s.as_str().map(str::to_string))
            .collect::<Option<_>>()
            .ok_or("stop_sequences must be strings")?,
        _ => Vec::new(),
    };
    if !stop_sequences.is_empty() {
        chat.insert("stop".into(), json!(stop_sequences));
    }
    let stream = body.get("stream") == Some(&Value::Bool(true));
    chat.insert("stream".into(), json!(stream));
    if stream {
        chat.insert("stream_options".into(), json!({"include_usage": true}));
    }

    // `anthropic_template_kwargs` / `anthropic_drop_reasoning`.
    let thinking = body.get("thinking").filter(|v| !v.is_null());
    let thinking_on = thinking.is_some_and(|t| t.get("type") != Some(&json!("disabled")));
    let mut kwargs = Map::new();
    match (thinking, renderer.encoder, &model.reasoning_toggle) {
        (Some(thinking), true, _) => {
            chat.insert("thinking".into(), thinking.clone());
        }
        (Some(_), false, Some((name, off, on))) => {
            kwargs.insert(name.clone(), if thinking_on { on } else { off }.clone());
        }
        _ => {}
    }
    let mut drop_reasoning = !thinking_on;
    if renderer.output_effort {
        // V4.1's output effort sets the budget without opting into thinking.
        if let Some(effort) = body
            .pointer("/output_config/effort")
            .filter(|v| !v.is_null())
        {
            drop_reasoning |= effort == "none";
            kwargs.insert("thinking_effort".into(), effort.clone());
        }
    }
    if !kwargs.is_empty() {
        chat.insert("chat_template_kwargs".into(), Value::Object(kwargs));
    }
    let id = format!("msg_{}", &uuid::Uuid::new_v4().simple().to_string()[..24]);
    Ok(MessagesChat {
        chat,
        reply: Reply {
            id,
            model: served_model.to_string(),
            drop_reasoning,
            leave_reason: Arc::default(),
        },
    })
}

/// The reply's `stop_reason` (`anthropic_stop_reason_with_calls`): a cut-off
/// outranks a tool call, which outranks the rest; then the engine's own
/// reason (`anthropic_stop_reason`), which the chat's `stop` folds away: one
/// of the client's `stop_sequences` is `stop_sequence`, any other end
/// `end_turn`.
fn stop_reason(finish: Option<&str>, has_calls: bool, leave_reason: Option<&str>) -> &'static str {
    match (finish, leave_reason) {
        (Some("length"), _) => "max_tokens",
        _ if has_calls => "tool_use",
        (_, Some("stop_sequence")) => "stop_sequence",
        _ => "end_turn",
    }
}

/// The usage a chat reports, in Anthropic's terms: `input_tokens` without
/// the prefix-cache hit, which is `cache_read_input_tokens`.
#[derive(Debug, Default, Clone, Copy)]
struct Usage {
    prompt: u64,
    completion: u64,
    cached: u64,
}

impl Usage {
    fn of(usage: &Value) -> Self {
        let n = |p: &str| usage.pointer(p).and_then(Value::as_u64).unwrap_or(0);
        Self {
            prompt: n("/prompt_tokens"),
            completion: n("/completion_tokens"),
            cached: n("/prompt_tokens_details/cached_tokens"),
        }
    }

    fn input(&self) -> Value {
        json!({
            "input_tokens": self.prompt.saturating_sub(self.cached),
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": self.cached,
        })
    }
}

/// A `tool_use` block's input: the arguments as decoded, `{}` where they
/// are not JSON (a call cut off mid-arguments).
fn tool_input(name: &str, arguments: &str) -> Value {
    let raw = if arguments.is_empty() {
        "{}"
    } else {
        arguments
    };
    serde_json::from_str(raw).unwrap_or_else(|_| {
        warn!(
            tool = name,
            "tool call arguments are not JSON, sending {{}}"
        );
        json!({})
    })
}

/// A whole chat reply as Anthropic's message (`build_anthropic_response`):
/// thinking, text and tool_use blocks, never none.
pub(crate) fn to_message(chat: &Value, reply: &Reply) -> Value {
    let choice = &chat["choices"][0];
    let message = &choice["message"];
    let mut content = Vec::new();
    if let Some(thought) = message["reasoning_content"]
        .as_str()
        .filter(|t| !t.is_empty())
    {
        if !reply.drop_reasoning {
            content
                .push(json!({"type": "thinking", "thinking": thought, "signature": signature()}));
        }
    }
    let text = message["content"].as_str().unwrap_or("");
    if !text.is_empty() {
        content.push(json!({"type": "text", "text": text}));
    }
    let calls = message["tool_calls"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    for call in &calls {
        let name = call["function"]["name"].as_str().unwrap_or("");
        let arguments = call["function"]["arguments"].as_str().unwrap_or("");
        content.push(json!({
            "type": "tool_use",
            "id": call["id"],
            "name": name,
            "input": tool_input(name, arguments),
        }));
    }
    if content.is_empty() {
        content.push(json!({"type": "text", "text": ""}));
    }
    let usage = Usage::of(&chat["usage"]);
    let mut usage_json = usage.input();
    usage_json["output_tokens"] = json!(usage.completion);
    json!({
        "id": reply.id,
        "type": "message",
        "role": "assistant",
        "content": content,
        "model": reply.model,
        "stop_reason": stop_reason(
            choice["finish_reason"].as_str(),
            !calls.is_empty(),
            reply.leave_reason.get().map(String::as_str),
        ),
        "stop_sequence": null,
        "usage": usage_json,
    })
}

/// The opaque signature Anthropic puts on a thinking block: 32 random bytes
/// in base64, as `_sig` writes it.
fn signature() -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let bytes: [u8; 32] = rand::random();
    let mut out = String::with_capacity(44);
    for chunk in bytes.chunks(3) {
        let n = chunk.iter().fold(0u32, |n, b| n << 8 | u32::from(*b)) << (8 * (3 - chunk.len()));
        for i in 0..=chunk.len() {
            out.push(ALPHABET[(n >> (18 - 6 * i) & 63) as usize] as char);
        }
    }
    out.push('=');
    out
}

fn frame(event: &str, data: Value) -> String {
    format!("event: {event}\ndata: {data}\n\n")
}

/// Anthropic's keepalive, sent at most this often in place of reasoning the
/// client did not ask to see (`_ANTHROPIC_PING_INTERVAL_SECONDS`).
const PING_INTERVAL: Duration = Duration::from_secs(5);

/// A chat's SSE as Anthropic's event stream, as the OpenAI server writes it:
/// `message_start`, one open content block at a time (`AnthropicBlocks`), a
/// `tool_use` block opened when its arguments arrive, `message_delta` with
/// the stop reason and usage, `message_stop`.
pub(crate) struct MessageStream {
    reply: Reply,
    prompt_tokens: u64,
    started: bool,
    index: usize,
    /// The open block's kind and, for a tool_use, its call's index.
    open: Option<(&'static str, Option<u64>)>,
    /// Each call's id and name, by the index the chat named it at.
    calls: std::collections::HashMap<u64, (Value, Value)>,
    has_calls: bool,
    content: String,
    finish: Option<String>,
    usage: Usage,
    last_ping: Option<Instant>,
}

impl MessageStream {
    pub(crate) fn new(reply: Reply, prompt_tokens: u64) -> Self {
        Self {
            reply,
            prompt_tokens,
            started: false,
            index: 0,
            open: None,
            calls: Default::default(),
            has_calls: false,
            content: String::new(),
            finish: None,
            usage: Usage::default(),
            last_ping: None,
        }
    }

    fn start(&mut self, out: &mut Vec<String>) {
        if self.started {
            return;
        }
        self.started = true;
        let usage = Usage {
            prompt: self.prompt_tokens,
            ..Usage::default()
        };
        let mut usage = usage.input();
        usage["output_tokens"] = json!(0);
        out.push(frame(
            "message_start",
            json!({"type": "message_start", "message": {
                "id": self.reply.id, "type": "message", "role": "assistant", "content": [],
                "model": self.reply.model, "stop_reason": null, "stop_sequence": null,
                "usage": usage,
            }}),
        ));
    }

    fn close(&mut self, out: &mut Vec<String>) {
        let Some((kind, _)) = self.open.take() else {
            return;
        };
        if kind == "thinking" {
            out.push(frame(
                "content_block_delta",
                json!({"type": "content_block_delta", "index": self.index,
                    "delta": {"type": "signature_delta", "signature": signature()}}),
            ));
        }
        out.push(frame(
            "content_block_stop",
            json!({"type": "content_block_stop", "index": self.index}),
        ));
        self.index += 1;
    }

    fn open(&mut self, kind: &'static str, call: Option<u64>, out: &mut Vec<String>) {
        self.close(out);
        let block = match kind {
            "thinking" => json!({"type": "thinking", "thinking": "", "signature": ""}),
            "tool_use" => {
                let (id, name) = self.calls[&call.unwrap_or(0)].clone();
                json!({"type": "tool_use", "id": id, "name": name, "input": {}})
            }
            _ => json!({"type": "text", "text": ""}),
        };
        out.push(frame(
            "content_block_start",
            json!({"type": "content_block_start", "index": self.index, "content_block": block}),
        ));
        self.open = Some((kind, call));
    }

    fn delta(&mut self, kind: &'static str, call: Option<u64>, text: &str, out: &mut Vec<String>) {
        if self.open != Some((kind, call)) {
            self.open(kind, call, out);
        }
        let delta = match kind {
            "thinking" => json!({"type": "thinking_delta", "thinking": text}),
            "tool_use" => json!({"type": "input_json_delta", "partial_json": text}),
            _ => json!({"type": "text_delta", "text": text}),
        };
        out.push(frame(
            "content_block_delta",
            json!({"type": "content_block_delta", "index": self.index, "delta": delta}),
        ));
    }

    /// The frames one chat chunk makes.
    pub(crate) fn chunk(&mut self, chunk: &Value) -> Vec<String> {
        let mut out = Vec::new();
        self.start(&mut out);
        if let Some(usage) = chunk.get("usage").filter(|u| u.is_object()) {
            self.usage = Usage::of(usage);
        }
        let Some(choice) = chunk.pointer("/choices/0") else {
            return out;
        };
        let delta = &choice["delta"];
        if let Some(thought) = delta["reasoning_content"]
            .as_str()
            .filter(|t| !t.is_empty())
        {
            if !self.reply.drop_reasoning {
                self.delta("thinking", None, thought, &mut out);
            } else if self.last_ping.is_none_or(|t| t.elapsed() >= PING_INTERVAL) {
                self.last_ping = Some(Instant::now());
                out.push(frame("ping", json!({"type": "ping"})));
            }
        }
        if let Some(text) = delta["content"].as_str().filter(|t| !t.is_empty()) {
            self.content.push_str(text);
            self.delta("text", None, text, &mut out);
        }
        for call in delta["tool_calls"].as_array().into_iter().flatten() {
            let index = call["index"].as_u64().unwrap_or(0);
            if let Some(name) = call.pointer("/function/name").filter(|n| n.is_string()) {
                let id = call.get("id").cloned().unwrap_or(json!(""));
                self.calls.insert(index, (id, name.clone()));
            }
            let arguments = call.pointer("/function/arguments").and_then(Value::as_str);
            // A name alone is no call on this wire: a tool_use block opens
            // when its arguments arrive (`AnthropicBlocks.tool_delta`).
            if let Some(arguments) = arguments.filter(|a| !a.is_empty()) {
                if self.calls.contains_key(&index) {
                    self.has_calls = true;
                    self.delta("tool_use", Some(index), arguments, &mut out);
                }
            }
        }
        if let Some(finish) = choice["finish_reason"].as_str() {
            self.finish = Some(finish.to_string());
        }
        out
    }

    /// The frames that end the stream: a final text block where no tool was
    /// called and none is open, the stop reason and usage.
    pub(crate) fn finish(&mut self) -> Vec<String> {
        let mut out = Vec::new();
        self.start(&mut out);
        if !self.has_calls && self.open.map(|(kind, _)| kind) != Some("text") {
            self.open("text", None, &mut out);
        }
        self.close(&mut out);
        let reason = stop_reason(
            self.finish.as_deref(),
            self.has_calls,
            self.reply.leave_reason.get().map(String::as_str),
        );
        let mut usage = self.usage.input();
        usage["output_tokens"] = json!(self.usage.completion);
        out.push(frame(
            "message_delta",
            json!({"type": "message_delta",
                "delta": {"stop_reason": reason, "stop_sequence": null}, "usage": usage}),
        ));
        out.push(frame("message_stop", json!({"type": "message_stop"})));
        out
    }

    /// The frames a stream that failed still owes (`stream_failure_frames`).
    pub(crate) fn fail(&mut self, message: &str) -> Vec<String> {
        let mut out = Vec::new();
        self.start(&mut out);
        self.close(&mut out);
        out.push(frame(
            "error",
            json!({"type": "error", "error": {"type": "api_error", "message": message}}),
        ));
        out.push(frame(
            "message_delta",
            json!({"type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": null},
                "usage": {"output_tokens": self.usage.completion}}),
        ));
        out.push(frame("message_stop", json!({"type": "message_stop"})));
        out
    }
}

/// Each complete `data:` payload in `buffer`, which keeps a partial frame.
pub(crate) fn sse_data(buffer: &mut String) -> Vec<String> {
    let mut data = Vec::new();
    while let Some(end) = buffer.find("\n\n") {
        let frame: String = buffer.drain(..end + 2).collect();
        let payload: Vec<&str> = frame
            .lines()
            .filter_map(|line| line.strip_prefix("data:"))
            .map(str::trim_start)
            .collect();
        if !payload.is_empty() {
            data.push(payload.join("\n"));
        }
    }
    data
}

/// A chat's streamed response as Anthropic's event stream.
pub(crate) fn stream_response(chat: Response, mut stream: MessageStream) -> Response {
    let (tx, rx) = mpsc::unbounded_channel::<Result<Bytes, std::io::Error>>();
    let send = move |frames: Vec<String>| {
        frames
            .into_iter()
            .all(|f| tx.send(Ok(Bytes::from(f))).is_ok())
    };
    tokio::spawn(async move {
        let mut body = chat.into_body().into_data_stream();
        let mut buffer = String::new();
        while let Some(bytes) = body.next().await {
            let bytes = match bytes {
                Ok(bytes) => bytes,
                Err(e) => {
                    send(stream.fail(&e.to_string()));
                    return;
                }
            };
            buffer.push_str(&String::from_utf8_lossy(&bytes));
            for data in sse_data(&mut buffer) {
                if data == "[DONE]" {
                    continue;
                }
                let chunk: Value = serde_json::from_str(&data).unwrap_or(Value::Null);
                let frames = match chunk.get("error") {
                    Some(error) => {
                        let message = error["message"].as_str().unwrap_or("stream failed");
                        let frames = stream.fail(message);
                        send(frames);
                        return;
                    }
                    None => stream.chunk(&chunk),
                };
                // The client left: dropping the chat's body aborts the request.
                if !send(frames) {
                    return;
                }
            }
        }
        let frames = match stream.finish.is_some() {
            true => stream.finish(),
            false => stream.fail("the stream ended before the reply did"),
        };
        send(frames);
    });
    Response::builder()
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .header("anthropic-version", "2023-06-01")
        .body(Body::from_stream(UnboundedReceiverStream::new(rx)))
        .expect("static headers")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn convert(body: Value) -> MessagesChat {
        to_chat(
            &body,
            &MessagesModel::default(),
            Renderer::default(),
            "served",
        )
        .unwrap()
    }

    #[test]
    fn a_message_becomes_the_chat_the_openai_server_renders() {
        let model = MessagesModel {
            takes_mid_system: true,
            reasoning_toggle: Some(("enable_thinking".into(), json!(false), json!(true))),
            sampling_defaults: Map::from_iter([("temperature".into(), json!(0.6))]),
            starts_in_reasoning: false,
        };
        let body = json!({
            "model": "claude", "max_tokens": 64, "stop_sequences": ["END"],
            "system": [{"type": "text", "text": "x-anthropic-billing-header: 1"},
                       {"type": "text", "text": "be brief"}],
            "thinking": {"type": "disabled"},
            "tools": [{"name": "f", "input_schema": {"type": "object"}}],
            "tool_choice": {"type": "none"},
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "hmm"},
                    {"type": "text", "text": "calling"},
                    {"type": "tool_use", "id": "c1", "name": "f", "input": {"a": 1}}]},
                {"role": "user", "content": [
                    {"type": "text", "text": "reminder"},
                    {"type": "tool_result", "tool_use_id": "c1",
                     "content": [{"type": "text", "text": "ok"}]}]},
            ],
        });
        let MessagesChat { chat, reply } =
            to_chat(&body, &model, Renderer::default(), "served").unwrap();
        assert_eq!(
            Value::Object(chat),
            json!({
                "model": "served", "max_tokens": 64, "temperature": 0.6, "stop": ["END"],
                "stream": false, "tool_choice": "none",
                "chat_template_kwargs": {"enable_thinking": false},
                "tools": [{"type": "function", "function": {
                    "name": "f", "description": "", "parameters": {"type": "object"}}}],
                "messages": [
                    {"role": "system", "content": "be brief"},
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "calling", "reasoning_content": "hmm",
                     "tool_calls": [{"id": "c1", "type": "function",
                        "function": {"name": "f", "arguments": "{\"a\":1}"}}]},
                    // The result first, then the text that came with it.
                    {"role": "tool", "tool_call_id": "c1", "content": "ok"},
                    {"role": "user", "content": "reminder"},
                ],
            })
        );
        assert!(reply.drop_reasoning && reply.id.len() == 28);
        // Absent `thinking` leaves the template alone but withholds the reasoning;
        // an encoder reads `thinking` from the body.
        let encoder = Renderer {
            encoder: true,
            output_effort: false,
        };
        let on = json!({"model": "m", "messages": [], "thinking": {"type": "enabled", "budget_tokens": 9}});
        let read = to_chat(&on, &model, encoder, "served").unwrap();
        assert_eq!(read.chat["thinking"]["type"], "enabled");
        assert!(!read.reply.drop_reasoning && read.chat.get("chat_template_kwargs").is_none());
    }

    #[test]
    fn mid_conversation_system_messages_fold_into_user_turns() {
        let chat = convert(json!({"model": "m", "messages": [
            {"role": "user", "content": "q"},
            {"role": "system", "content": "r1"},
            {"role": "assistant", "content": "a"},
            {"role": "system", "content": "r2"},
            {"role": "user", "content": "q2"},
            {"role": "system", "content": "r3"},
        ]}))
        .chat;
        let contents: Vec<&str> = chat["messages"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["content"].as_str().unwrap())
            .collect();
        assert_eq!(contents, ["q\n\nr1", "a", "r2\n\nq2\n\nr3"]);
    }

    #[test]
    fn refusals_are_the_openai_servers() {
        for (body, message) in [
            (
                json!({"messages": [], "max_tokens": 0}),
                "max_tokens must be at least 1, got 0",
            ),
            (
                json!({"messages": [{"role": "tool", "content": "x"}]}),
                "Unexpected role",
            ),
            (
                json!({"messages": [], "tools": [{"name": "f"}, {"name": "f"}]}),
                "duplicate tool name: f",
            ),
            (
                json!({"messages": [{"role": "assistant", "content": [{"type": "image"}]}]}),
                "not in assistant messages",
            ),
            (
                json!({"messages": [{"role": "user", "content": [{"type": "tool_result"}]}]}),
                "requires 'tool_use_id'",
            ),
        ] {
            let err =
                to_chat(&body, &MessagesModel::default(), Renderer::default(), "m").unwrap_err();
            assert!(err.contains(message), "{err}");
        }
    }

    fn reply(drop_reasoning: bool) -> Reply {
        Reply {
            id: "msg_1".into(),
            model: "m".into(),
            drop_reasoning,
            leave_reason: Arc::default(),
        }
    }

    #[test]
    fn a_chat_reply_becomes_a_message() {
        let chat = json!({"choices": [{"finish_reason": "tool_calls", "message": {
            "reasoning_content": "think", "content": "see",
            "tool_calls": [{"id": "c", "function": {"name": "f", "arguments": "{\"x\":1}"}}]}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 4,
                      "prompt_tokens_details": {"cached_tokens": 3}}});
        let message = to_message(&chat, &reply(false));
        let kinds: Vec<&str> = message["content"]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| b["type"].as_str().unwrap())
            .collect();
        assert_eq!(kinds, ["thinking", "text", "tool_use"]);
        assert_eq!(message["content"][2]["input"], json!({"x": 1}));
        assert_eq!(message["stop_reason"], "tool_use");
        assert_eq!(
            message["usage"],
            json!({"input_tokens": 7, "output_tokens": 4,
                   "cache_creation_input_tokens": 0, "cache_read_input_tokens": 3})
        );
        // Withheld reasoning leaves an empty text block; a stop sequence ends it.
        let chat =
            json!({"choices": [{"finish_reason": "stop", "message": {"reasoning_content": "t"}}]});
        let message = to_message(&chat, &reply(true));
        assert_eq!(message["content"], json!([{"type": "text", "text": ""}]));
        // The chat's text has the stop trimmed off; the engine's reason says
        // which end it was.
        let chat = json!({"choices": [{"finish_reason": "stop", "message": {"content": "a"}}]});
        assert_eq!(to_message(&chat, &reply(true))["stop_reason"], "end_turn");
        let stopped = reply(true);
        stopped.leave_reason.set("stop_sequence".into()).unwrap();
        assert_eq!(to_message(&chat, &stopped)["stop_reason"], "stop_sequence");
        let end_of_turn = reply(true);
        end_of_turn.leave_reason.set("stop_151645".into()).unwrap();
        assert_eq!(to_message(&chat, &end_of_turn)["stop_reason"], "end_turn");
        let chat = json!({"choices": [{"finish_reason": "length", "message": {"tool_calls": [
            {"id": "c", "function": {"name": "f", "arguments": "{\"x"}}]}}]});
        let message = to_message(&chat, &reply(true));
        assert_eq!(message["stop_reason"], "max_tokens");
        assert_eq!(message["content"][0]["input"], json!({}));
    }

    /// Each frame's event, with a delta's or a block's type.
    fn events(frames: &[String]) -> Vec<String> {
        frames
            .iter()
            .map(|f| {
                let mut lines = f.lines();
                let event = lines
                    .next()
                    .unwrap()
                    .trim_start_matches("event: ")
                    .to_string();
                let data: Value =
                    serde_json::from_str(lines.next().unwrap().trim_start_matches("data: "))
                        .unwrap();
                match data
                    .get("delta")
                    .or(data.get("content_block"))
                    .and_then(|d| d["type"].as_str())
                {
                    Some(kind) if event != "message_delta" => format!("{event}:{kind}"),
                    _ => event,
                }
            })
            .collect()
    }

    #[test]
    fn a_chat_stream_becomes_anthropics_event_sequence() {
        let mut stream = MessageStream::new(reply(false), 10);
        let mut frames = Vec::new();
        for chunk in [
            json!({"choices": [{"delta": {"role": "assistant"}}]}),
            json!({"choices": [{"delta": {"reasoning_content": "hm"}}]}),
            json!({"choices": [{"delta": {"content": "ok"}}]}),
            // A name alone opens nothing; its arguments open the block.
            json!({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c", "function": {"name": "f", "arguments": ""}}]}}]}),
            json!({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "{}"}}]}}]}),
            json!({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}),
            json!({"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}),
        ] {
            frames.extend(stream.chunk(&chunk));
        }
        frames.extend(stream.finish());
        assert_eq!(
            events(&frames),
            [
                "message_start",
                "content_block_start:thinking",
                "content_block_delta:thinking_delta",
                "content_block_delta:signature_delta",
                "content_block_stop",
                "content_block_start:text",
                "content_block_delta:text_delta",
                "content_block_stop",
                "content_block_start:tool_use",
                "content_block_delta:input_json_delta",
                "content_block_stop",
                "message_delta",
                "message_stop",
            ]
        );
        assert!(frames[11].contains(r#""stop_reason":"tool_use""#));
        // Withheld reasoning pings; a reply without text still ends on a text block.
        let mut stream = MessageStream::new(reply(true), 1);
        let mut frames =
            stream.chunk(&json!({"choices": [{"delta": {"reasoning_content": "hm"}}]}));
        frames
            .extend(stream.chunk(&json!({"choices": [{"delta": {}, "finish_reason": "length"}]})));
        frames.extend(stream.finish());
        assert_eq!(
            events(&frames),
            [
                "message_start",
                "ping",
                "content_block_start:text",
                "content_block_stop",
                "message_delta",
                "message_stop"
            ]
        );
        assert!(frames[4].contains(r#""stop_reason":"max_tokens""#));
    }
}
