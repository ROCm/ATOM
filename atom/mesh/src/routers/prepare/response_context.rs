//! Transport-neutral response context: everything the render layer needs to
//! turn `TokenHandle<TokenChunk>` into an HTTP `Response`. Built by the
//! `prepare_chat` / `prepare_generate` helpers alongside `GenerationPayload`.

use std::{sync::Arc, time::Instant};

use http::HeaderMap;

use crate::{
    protocols::{chat::ChatCompletionRequest, common::ResponseFormat, generate::GenerateRequest},
    reasoning_parser::ParserFactory as ReasoningParserFactory,
    routers::prepare::{chat_template::ProcessedMessages, dialect::ReplyDialect},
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
    /// the reply. None where the dialect lists no opener (`ReasoningSpec::open_markers`).
    pub prompt_opener: Option<String>,
    /// When preparing the request began, on every route: TTFT and `e2e_latency` count
    /// from here, for every backend.
    pub started: Instant,
    /// How the reply is read and shaped, its model's profile's.
    pub dialect: Arc<ReplyDialect>,
    /// A chat's stops the router reads on the answer instead of the engine
    /// (`render::answer_stops`), and its prompt's length, for the usage of a reply they end.
    pub answer_stops: Vec<String>,
    pub prompt_tokens: u32,
}

impl ResponseContext {
    /// An answer its JSON response format constrains is read as written, past any
    /// reasoning the prompt opened (`ReplyDialect::literal_json_answer`).
    pub fn reads_answer_literally(&self) -> bool {
        let ProtocolRequest::Chat(req) = &self.original else {
            return false;
        };
        let constrained = matches!(
            req.response_format,
            Some(ResponseFormat::JsonObject | ResponseFormat::JsonSchema { .. })
        );
        self.dialect.literal_json_answer && constrained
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
