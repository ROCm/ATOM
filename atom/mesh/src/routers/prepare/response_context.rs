//! Transport-neutral response context: everything the render layer needs to
//! turn `TokenHandle<TokenChunk>` into an HTTP `Response`. Built by the
//! `prepare_chat` / `prepare_generate` helpers alongside `GenerationPayload`.

use std::{sync::Arc, time::Instant};

use http::HeaderMap;

use crate::{
    protocols::{chat::ChatCompletionRequest, common::ResponseFormat, generate::GenerateRequest},
    reasoning_parser::ParserFactory as ReasoningParserFactory,
    routers::prepare::chat_template::ProcessedMessages,
    tokenizer::{traits::Tokenizer, StopSequenceDecoder},
    tool_parser::ParserFactory as ToolParserFactory,
};

pub enum ProtocolRequest {
    Chat(Arc<ChatCompletionRequest>),
    Generate(Arc<GenerateRequest>),
}

impl ProtocolRequest {
    pub fn is_streaming(&self) -> bool {
        match self {
            ProtocolRequest::Chat(r) => r.stream,
            ProtocolRequest::Generate(r) => r.stream,
        }
    }
}

pub struct ResponseContext {
    pub original: ProtocolRequest,
    pub model_id: Option<String>,
    pub headers: Option<HeaderMap>,
    pub original_text: Option<String>,
    pub processed_messages: Option<ProcessedMessages>,
    pub tokenizer: Arc<dyn Tokenizer>,
    pub stop_decoder: StopSequenceDecoder,
    pub request_id: String,
    pub created: u64,
    pub tool_parser_factory: Option<ToolParserFactory>,
    pub reasoning_parser_factory: Option<ReasoningParserFactory>,
    pub configured_tool_parser: Option<String>,
    pub configured_reasoning_parser: Option<String>,
    /// The channel opener the rendered prompt ends on (see [`prompt_opener`]), or the one
    /// the model's replies start after unprompted (DeepSeek-R1's): the reply starts inside
    /// that block, with no opener of its own, so the reasoning parser reads this one before
    /// the reply. Kept only for a reply read as ATOM's.
    pub prompt_opener: Option<String>,
    /// When preparing the request began, on every route: TTFT and `e2e_latency` count
    /// from here, for every backend.
    pub started: Instant,
    /// The reply is ATOM's (`AtomOutput`), and takes the shape ATOM's HTTP chat gives
    /// it: content "" when empty, and a stream opened by an empty assistant delta.
    pub reads_as_atom: bool,
    /// Where an ATOM worker puts a streamed chat's usage (GetModelInfo's
    /// `usage_on_finish`): on the finish chunk, else on a usage chunk ending every stream.
    /// None keeps the router's own, the bridge's included: a usage chunk under include_usage.
    pub usage_on_finish: Option<bool>,
}

impl ResponseContext {
    /// ATOM reads an answer its JSON response format constrains as written, past any
    /// reasoning the prompt opened (`structured_response_channel`).
    pub fn reads_answer_literally(&self) -> bool {
        let ProtocolRequest::Chat(req) = &self.original else {
            return false;
        };
        let constrained = matches!(
            req.response_format,
            Some(ResponseFormat::JsonObject | ResponseFormat::JsonSchema { .. })
        );
        self.reads_as_atom && constrained
    }
}

/// The opener a `<think>` template's generation prompt can end on.
pub const THINK_OPEN: &str = "<think>";

/// ATOM's `prompt_starts_in_reasoning`: the marker among `markers` (GetModelInfo's
/// `reasoning_open_markers`) that the prompt, trailing whitespace aside, ends with.
pub fn prompt_opener(prompt: &str, markers: &[String]) -> Option<String> {
    let prompt = prompt.trim_end();
    markers
        .iter()
        .find(|marker| !marker.is_empty() && prompt.ends_with(marker.as_str()))
        .cloned()
}
