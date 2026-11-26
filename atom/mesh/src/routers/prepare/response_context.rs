//! Transport-neutral response context: everything the render layer needs to
//! turn `TokenHandle<TokenChunk>` into an HTTP `Response`. Built by the
//! `prepare_chat` / `prepare_generate` helpers alongside `GenerationPayload`.

use std::{sync::Arc, time::Instant};

use http::HeaderMap;

use crate::{
    protocols::{chat::ChatCompletionRequest, generate::GenerateRequest},
    reasoning_parser::ParserFactory as ReasoningParserFactory,
    routers::{prepare::chat_template::ProcessedMessages, render::atom_logprobs::TokenBytes},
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
    /// The channel opener the rendered prompt ends on (see
    /// [`prompt_opener`]): the reply starts inside that block, with no opener
    /// of its own, so the reasoning parser reads this one before the reply.
    /// `<think>`, or a model's own when its prompt is rendered outside the
    /// router (Kimi-K3's `<|open|>think<|sep|>` / `<|open|>response<|sep|>`).
    pub prompt_opener: Option<String>,
    /// When preparing the request began, on every route: TTFT and `e2e_latency` count
    /// from here, for every backend.
    pub started: Instant,
    /// Where a chat's logprobs are written as ATOM's Python server writes
    /// them (`render::atom_logprobs`): the ATOM standalone backend's, for a
    /// chat that asked for them. Otherwise they are rendered per token.
    pub token_bytes: Option<Arc<TokenBytes>>,
    /// The decoders of a streamed chat's further choices (`n > 1`), the
    /// first reading with `stop_decoder`: set where the backend streams its
    /// siblings (`TokenSource::choice_index`), the ATOM standalone backend.
    pub sibling_stop_decoders: Vec<StopSequenceDecoder>,
}

/// The opener a `<think>` template's generation prompt can end on.
pub const THINK_OPEN: &str = "<think>";

/// The Python server's `prompt_starts_in_reasoning` for the `<think>`
/// dialect: the opener, when the prompt (trailing whitespace aside) ends
/// with it.
pub fn prompt_opener(prompt: &str) -> Option<String> {
    prompt
        .trim_end()
        .ends_with(THINK_OPEN)
        .then(|| THINK_OPEN.to_string())
}
