//! Transport-neutral request preparation: HTTP request → (GenerationPayload, ResponseContext).

use std::sync::Arc;

use axum::response::Response;
use http::HeaderMap;
use serde_json::Value;
use tracing::error;
use uuid::Uuid;

use crate::{
    app_context::AppContext,
    protocols::{
        chat::ChatCompletionRequest,
        common::{InputIds, ResponseFormat, StringOrArray},
        generate::GenerateRequest,
    },
    routers::{comm::error, render::answer_stops::answer_side},
    tokenizer::{registry::TokenizerRegistry, traits::Tokenizer},
    tool_parser::registry::{check_tool_parser_availability, create_tool_parser},
};

/// The characters a chat's stops read on its answer hold together, at most.
const MAX_STOP_CHARS: usize = 1024;

pub(crate) mod capabilities;
pub(crate) mod chat_render;
pub(crate) mod chat_template;
pub mod dialect;
pub(crate) mod fast_tokenizer;
pub mod generation_payload;
pub(crate) mod parser_factory_lookup;
pub mod response_context;
pub(crate) mod stop_decoder_builder;
pub(crate) mod thread_tokenizer;
pub(crate) mod tool_constraints;

#[cfg(test)]
mod tests;

use capabilities::Capabilities;
use chat_render::ChatControls;
use chat_template::{merged_template_kwargs, render_chat_messages, ProcessedMessages};
use dialect::{DecoderRequest, ForcedToolChoice, ReplyDialect};
use generation_payload::{
    GenerationPayload, LogprobConfig, SamplingParams, StopConfig, StructuredOutput,
};
use response_context::{ProtocolRequest, ResponseContext};
use tool_constraints::{filter_chat_request_by_tool_choice, generate_tool_constraints};

pub fn lookup_tokenizer(
    model_id: &str,
    registry: &TokenizerRegistry,
) -> Result<Arc<dyn Tokenizer>, Response> {
    registry.get(model_id).ok_or_else(|| {
        error!(model = %model_id, "Tokenizer not found for model");
        error::internal_error(
            "tokenizer_not_found",
            format!("Tokenizer not found for model: {}", model_id),
        )
    })
}

pub fn prepare_chat(
    req: Arc<ChatCompletionRequest>,
    headers: Option<HeaderMap>,
    model_id: Option<String>,
    components: &AppContext,
) -> Result<(GenerationPayload, ResponseContext), Response> {
    prepare_chat_with(req, headers, model_id, components, None)
}

/// A chat's body as the client `sent` it (JSON bytes), for `prepare_chat_with`,
/// where `model` renders with an encoder of its own (`chat_render`) or its workers' read
/// it as sent (`Capabilities::reads_chat_as_sent`): the typed request drops or rewrites
/// the fields these read (`thinking`, `tool_choice`, a message's `tools`). Any other chat
/// is not parsed again.
pub fn sent_chat_body(
    sent: &[u8],
    model: Option<&str>,
    components: &AppContext,
) -> Result<Option<Arc<serde_json::Map<String, Value>>>, Response> {
    let kept = model.is_some_and(|model| {
        components.chat_controls_of(model).is_some()
            || Capabilities::of(components, Some(model)).reads_chat_as_sent()
    });
    if !kept {
        return Ok(None);
    }
    serde_json::from_slice(sent)
        .map(|body| Some(Arc::new(body)))
        .map_err(|e| error::bad_request("invalid_request", e.to_string()))
}

/// `prepare_chat`, rendering the prompt with the chat's body as `sent` where the
/// caller has it: an encoder reads it (`chat_render::render_chat`), and so does a model
/// whose workers take its structured output (`Capabilities::structured_output`). The
/// model's profile sets how its reply is read (`ReplyDialect`).
pub fn prepare_chat_with(
    req: Arc<ChatCompletionRequest>,
    headers: Option<HeaderMap>,
    model_id: Option<String>,
    components: &AppContext,
    sent: Option<&serde_json::Map<String, Value>>,
) -> Result<(GenerationPayload, ResponseContext), Response> {
    let started = std::time::Instant::now();
    let model_id_str = model_id.as_deref().ok_or_else(|| {
        error!("model_id not set");
        error::internal_error("model_id_not_set", "model_id not set in request")
    })?;
    let tokenizer = lookup_tokenizer(model_id_str, &components.tokenizer_registry)?;
    // A model with encoder controls renders without a template.
    let controls = components.chat_controls_of(model_id_str);
    let profile = components.model_profile(model_id_str);
    if controls.is_none() && profile.as_ref().is_some_and(|p| p.template.is_none()) {
        return Err(error::not_implemented(
            "chat_template_unavailable",
            format!(
                "Chats for model {model_id_str} are not served over gRPC: its workers render \
                 them without a chat template, which atomesh needs. Route its chats to ATOM \
                 over HTTP; completions are served over gRPC."
            ),
        ));
    }
    let default_kwargs = profile.as_ref().map(|p| &p.default_kwargs);
    let (dialect, caps) = match &profile {
        Some(profile) => (Arc::clone(&profile.dialect), profile.caps),
        None => (Arc::<ReplyDialect>::default(), Capabilities::default()),
    };
    // A worker deriving the structured output reads `tool_choice` as sent: none sent is
    // none, not ingress normalization's.
    let as_sent = caps.structured_output;
    let unsent = sent.is_some_and(|sent| sent.get("tool_choice").is_none_or(Value::is_null));
    let no_tools = req.tools.as_ref().is_some_and(Vec::is_empty);
    let req = match as_sent && (no_tools || unsent && req.tool_choice.is_some()) {
        true => Arc::new(ChatCompletionRequest {
            tool_choice: req.tool_choice.clone().filter(|_| !unsent),
            // An empty list declares no tool, so no reply is parsed for calls, as in ATOM.
            tools: req.tools.clone().filter(|tools| !tools.is_empty()),
            ..(*req).clone()
        }),
        false => req,
    };
    // A worker holding a forced choice to the model's own syntax renders every tool.
    let mut body_ref = match dialect.forced_tool_choice {
        ForcedToolChoice::WorkerModelSyntax => std::borrow::Cow::Borrowed(&*req),
        ForcedToolChoice::RouterJsonSchema => filter_chat_request_by_tool_choice(&req),
    };
    let merges_defaults = controls.is_some() || as_sent;
    if let Some(defaults) = default_kwargs.filter(|d| merges_defaults && !d.is_empty()) {
        // The defaults under the chat's own kwargs, as ATOM's HTTP chat reads them.
        let own = body_ref.chat_template_kwargs.clone().unwrap_or_default();
        let kwargs = defaults.clone().into_iter().chain(own).collect();
        body_ref.to_mut().chat_template_kwargs = Some(kwargs);
    }
    if let Some(sent) = sent.filter(|_| as_sent) {
        // A `thinking` the worker's request model refuses is refused; the merge reads it.
        read_thinking(sent).map_err(|e| error::bad_request("invalid_request", e))?;
    }

    let template_kwargs = match as_sent {
        // The kwargs the worker merges, its toggle first, so it reads what the prompt renders
        // with.
        true => {
            let label = dialect.reasoning.toggle.as_ref();
            let toggle = label.map(|(name, off, on)| (name.as_str(), off.clone(), on.clone()));
            let toggle = toggle.or_else(|| controls.map(ChatControls::toggle));
            let v41 = controls == Some(ChatControls::DeepseekV41);
            chat_render::merged_kwargs(&body_ref, sent, toggle, v41)
                .map(|kwargs| kwargs.into_iter().collect())
                .map_err(|e| error::bad_request("invalid_reasoning_effort", e))?
        }
        false => merged_template_kwargs(&body_ref, default_kwargs),
    };
    let (text, rendered_opener) = match controls {
        Some(_) => chat_render::render_chat(&body_ref, sent, &*tokenizer, controls, None)
            .map(|(text, opener)| (text, Some(opener))),
        None => render_chat_messages(&body_ref, &body_ref.messages, &*tokenizer, &template_kwargs)
            .map(|processed| (processed.text, None)),
    }
    .map_err(|e| error::bad_request("process_messages_failed", e))?;
    let processed = ProcessedMessages {
        text,
        stop_sequences: body_ref.stop.clone(),
    };
    let encoding = tokenizer
        .encode(&processed.text, false)
        .map_err(|e| error::internal_error("tokenization_failed", format!("{}", e)))?;
    let token_ids = encoding.token_ids().to_vec();

    let tool_constraints = match (body_ref.tools.as_ref(), dialect.forced_tool_choice) {
        (Some(tools), ForcedToolChoice::RouterJsonSchema) => {
            generate_tool_constraints(tools, &req.tool_choice, &req.model)
                .map_err(|e| error::bad_request("invalid_tool_configuration", e))?
        }
        _ => None,
    };

    let reasoning = &dialect.reasoning;
    let structured_output = as_sent.then(|| StructuredOutput {
        tools: req.tools.clone(),
        tool_choice: req.tool_choice.clone(),
        response_format: req.response_format.clone(),
        chat_template_kwargs: template_kwargs.clone(),
        // ATOM's `prompt_starts_in_reasoning`.
        prompt_opens_reasoning: reasoning.marker_opener(&processed.text).is_some(),
    });
    let prompt_opener = reasoning.prompt_opener(&processed.text, rendered_opener, &template_kwargs);

    let stop_decoder = dialect.stop_decoder(
        &tokenizer,
        DecoderRequest {
            stop: req.stop.as_ref(),
            stop_token_ids: req.stop_token_ids.as_ref(),
            skip_special_tokens: req.skip_special_tokens,
            no_stop_trim: req.no_stop_trim,
            ignore_eos: req.ignore_eos,
        },
    );

    let request_id = format!("chatcmpl-{}", Uuid::new_v4());
    let prompt_tokens = token_ids.len() as u32;
    let mut payload = build_chat_payload(
        request_id.clone(),
        &req,
        &body_ref,
        &processed.text,
        token_ids,
        tool_constraints,
        structured_output,
    );

    // Where the worker returns all it generated (ATOM's), the stops the answer can show are
    // read on it (`render::answer_stops`), not matched by the engine over the reasoning too.
    // With a JSON response format they stay with the worker, whose grammar refuses them, as
    // ATOM's HTTP chat refuses a schema with stops.
    // shortcut: under ATOM_TOOL_CALL_GRAMMAR (default off) the worker then builds the tool
    // grammar ATOM's HTTP chat leaves off for a chat with stops; tell it of them if that changes.
    let json_output = matches!(
        req.response_format,
        Some(ResponseFormat::JsonObject | ResponseFormat::JsonSchema { .. })
    );
    // So do they where the chat's tool parser names no call openers (`ToolParser::call_openers`):
    // nothing would tell its calls from the answer the stops end. ATOM's parsers all name some.
    let configured_tool_parser =
        (components.configured_tool_parser.clone()).or_else(|| dialect.tool_parser.clone());
    let tool_model = model_id.as_deref().unwrap_or(&req.model);
    let calls_unbounded = req.tools.is_some()
        && (components.tool_parser_factory.as_ref()).is_some_and(|factory| {
            let configured = configured_tool_parser.as_deref();
            check_tool_parser_availability(factory, configured, tool_model)
                && create_tool_parser(factory, configured, tool_model)
                    .is_some_and(|parser| parser.call_openers().is_empty())
        });
    let mut answer_stops = Vec::new();
    let stop = payload.stop.stop.as_ref();
    let engine_cuts = dialect.cut_at_stops || json_output || calls_unbounded;
    if let (false, Some(stop)) = (engine_cuts, stop) {
        let stops = match stop {
            StringOrArray::String(s) => std::slice::from_ref(s),
            StringOrArray::Array(v) => v.as_slice(),
        };
        // As ATOM's HTTP chat caps them (`MAX_STOP_CHARS`): each token is read against them.
        if stops.iter().map(|s| s.chars().count()).sum::<usize>() > MAX_STOP_CHARS {
            let message = format!("stop strings are at most {MAX_STOP_CHARS} characters together");
            return Err(error::bad_request("invalid_request", message));
        }
        let (answer, engine) = answer_side(stops, &*tokenizer);
        answer_stops = answer;
        payload.stop.stop = (!engine.is_empty()).then_some(StringOrArray::Array(engine));
        // Its tokens as they come, so that an unstreamed reply ends at its answer's stop
        // (`chat_aggregator::read_to_answer_stop`).
        // shortcut: n above 1 is answered whole (neither the bridge nor a Session streams
        // it), so its replies run to their end before each is cut; abort each at its stop
        // if that costs too much.
        payload.stream |= !answer_stops.is_empty() && payload.sampling.n <= 1;
    }

    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let ctx = ResponseContext {
        original: ProtocolRequest::Chat(Arc::clone(&req)),
        model_id,
        headers,
        original_text: Some(processed.text.clone()),
        processed_messages: Some(processed),
        tokenizer,
        stop_decoder,
        request_id,
        created,
        started,
        tool_parser_factory: components.tool_parser_factory.clone(),
        reasoning_parser_factory: components.reasoning_parser_factory.clone(),
        configured_tool_parser,
        configured_reasoning_parser: (components.configured_reasoning_parser.clone())
            .or_else(|| dialect.reasoning.parser_name.clone()),
        prompt_opener,
        dialect,
        answer_stops,
        prompt_tokens,
    };

    Ok((payload, ctx))
}

pub fn prepare_generate(
    req: Arc<GenerateRequest>,
    headers: Option<HeaderMap>,
    model_id: Option<String>,
    components: &AppContext,
) -> Result<(GenerationPayload, ResponseContext), Response> {
    let started = std::time::Instant::now();
    let model_id_str = model_id.as_deref().ok_or_else(|| {
        error!("model_id not set");
        error::internal_error("model_id_not_set", "model_id not set in request")
    })?;
    let tokenizer = lookup_tokenizer(model_id_str, &components.tokenizer_registry)?;

    let (original_text, token_ids) = resolve_generate_input(&req, &tokenizer)
        .map_err(|e| error::bad_request("resolve_input_failed", e))?;

    let params = req.sampling_params.as_ref();
    let profile = components.model_profile(model_id_str);
    let dialect = profile.map_or_else(Arc::default, |profile| Arc::clone(&profile.dialect));
    let stop_decoder = dialect.stop_decoder(
        &tokenizer,
        DecoderRequest {
            stop: params.and_then(|p| p.stop.as_ref()),
            stop_token_ids: params.and_then(|p| p.stop_token_ids.as_ref()),
            skip_special_tokens: params.and_then(|p| p.skip_special_tokens).unwrap_or(true),
            no_stop_trim: params.and_then(|p| p.no_stop_trim).unwrap_or(false),
            ignore_eos: params.and_then(|p| p.ignore_eos).unwrap_or(false),
        },
    );

    let request_id = req
        .rid
        .clone()
        .unwrap_or_else(|| format!("gen-{}", Uuid::new_v4()));
    let payload =
        build_generate_payload(request_id.clone(), &req, original_text.clone(), token_ids);

    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let ctx = ResponseContext {
        original: ProtocolRequest::Generate(Arc::clone(&req)),
        model_id,
        headers,
        original_text,
        processed_messages: None,
        tokenizer,
        stop_decoder,
        request_id,
        created,
        started,
        tool_parser_factory: components.tool_parser_factory.clone(),
        reasoning_parser_factory: components.reasoning_parser_factory.clone(),
        configured_tool_parser: components.configured_tool_parser.clone(),
        configured_reasoning_parser: components.configured_reasoning_parser.clone(),
        prompt_opener: None,
        dialect,
        answer_stops: Vec::new(),
        prompt_tokens: 0,
    };

    Ok((payload, ctx))
}

pub(crate) fn build_chat_payload(
    request_id: String,
    req: &ChatCompletionRequest,
    body_ref: &ChatCompletionRequest,
    text: &str,
    token_ids: Vec<u32>,
    tool_constraints: Option<(String, String)>,
    structured_output: Option<StructuredOutput>,
) -> GenerationPayload {
    use crate::protocols::common::{ToolChoice, ToolChoiceValue};

    // When tools are present and tool_choice is not "none", force-disable
    // skip_special_tokens so tool-call markers survive the decoder.
    let skip_special_tokens = if req.tools.is_some() {
        match &req.tool_choice {
            Some(ToolChoice::Value(ToolChoiceValue::None)) => req.skip_special_tokens,
            Some(_) | None => false,
        }
    } else {
        req.skip_special_tokens
    };

    GenerationPayload {
        request_id,
        text: text.to_string(),
        token_ids,
        sampling: SamplingParams {
            temperature: req.temperature.unwrap_or(1.0),
            top_p: req.top_p.unwrap_or(1.0),
            top_k: req.top_k.unwrap_or(-1),
            min_p: req.min_p.unwrap_or(0.0),
            frequency_penalty: req.frequency_penalty.unwrap_or(0.0),
            presence_penalty: req.presence_penalty.unwrap_or(0.0),
            repetition_penalty: req.repetition_penalty.unwrap_or(1.0),
            max_new_tokens: req.max_completion_tokens.map(|v| v as i32),
            min_new_tokens: 0,
            n: req.n.unwrap_or(1) as i32,
            ignore_eos: req.ignore_eos,
        },
        stop: StopConfig {
            stop: body_ref.stop.clone(),
            stop_token_ids: req.stop_token_ids.clone(),
            skip_special_tokens,
            no_stop_trim: req.no_stop_trim,
        },
        logprob: LogprobConfig {
            return_logprob: req.logprobs,
            top_logprobs_num: req.top_logprobs.unwrap_or(0) as u32,
            logprob_start_len: -1,
            token_ids_logprob: Vec::new(),
            input_logprobs: false,
        },
        tool_constraints,
        pd_metadata: None,
        stream: req.stream,
        return_hidden_states: req.return_hidden_states,
        log_metrics: false,
        structured_output,
    }
}

/// A chat's `thinking` control as `sent`, which the typed request has no field for: an
/// object or none, as ATOM's request model refuses any other (the worker never sees it).
pub fn read_thinking(sent: &serde_json::Map<String, Value>) -> Result<Option<Value>, String> {
    match sent.get("thinking") {
        None | Some(Value::Null) => Ok(None),
        Some(thinking @ Value::Object(_)) => Ok(Some(thinking.clone())),
        Some(_) => Err("thinking: Input should be a valid dictionary".into()),
    }
}

pub(crate) fn build_generate_payload(
    request_id: String,
    req: &GenerateRequest,
    original_text: Option<String>,
    token_ids: Vec<u32>,
) -> GenerationPayload {
    let params = req.sampling_params.as_ref();
    let stop: Option<StringOrArray> = params.and_then(|p| p.stop.clone());
    let stop_token_ids = params.and_then(|p| p.stop_token_ids.clone());

    GenerationPayload {
        request_id,
        text: original_text.unwrap_or_default(),
        token_ids,
        sampling: SamplingParams {
            temperature: params.and_then(|p| p.temperature).unwrap_or(1.0),
            top_p: params.and_then(|p| p.top_p).unwrap_or(1.0),
            top_k: params.and_then(|p| p.top_k).unwrap_or(-1),
            min_p: params.and_then(|p| p.min_p).unwrap_or(0.0),
            frequency_penalty: params.and_then(|p| p.frequency_penalty).unwrap_or(0.0),
            presence_penalty: params.and_then(|p| p.presence_penalty).unwrap_or(0.0),
            repetition_penalty: params.and_then(|p| p.repetition_penalty).unwrap_or(1.0),
            max_new_tokens: params.and_then(|p| p.max_new_tokens).map(|v| v as i32),
            min_new_tokens: params
                .and_then(|p| p.min_new_tokens)
                .and_then(|v| i32::try_from(v).ok())
                .unwrap_or(0),
            n: params.and_then(|p| p.n).unwrap_or(1) as i32,
            ignore_eos: params.and_then(|p| p.ignore_eos).unwrap_or(false),
        },
        stop: StopConfig {
            stop,
            stop_token_ids,
            skip_special_tokens: params.and_then(|p| p.skip_special_tokens).unwrap_or(true),
            no_stop_trim: params.and_then(|p| p.no_stop_trim).unwrap_or(false),
        },
        logprob: LogprobConfig {
            return_logprob: req.return_logprob.unwrap_or(false),
            top_logprobs_num: req.top_logprobs_num.unwrap_or(0).max(0) as u32,
            logprob_start_len: req.logprob_start_len.unwrap_or(-1),
            token_ids_logprob: req.token_ids_logprob.clone().unwrap_or_default(),
            input_logprobs: req.logprob_start_len.unwrap_or(-1) >= 0,
        },
        tool_constraints: None,
        pd_metadata: None,
        stream: req.stream,
        return_hidden_states: req.return_hidden_states,
        log_metrics: req.log_metrics,
        structured_output: None,
    }
}

fn resolve_generate_input(
    req: &GenerateRequest,
    tokenizer: &Arc<dyn Tokenizer>,
) -> Result<(Option<String>, Vec<u32>), String> {
    if let Some(text) = &req.text {
        let encoding = tokenizer
            .encode(text, false)
            .map_err(|e| format!("Tokenization failed: {}", e))?;
        return Ok((Some(text.clone()), encoding.token_ids().to_vec()));
    }

    if let Some(input_ids) = &req.input_ids {
        return match input_ids {
            InputIds::Single(ids) => ids
                .iter()
                .map(|&id| u32::try_from(id))
                .collect::<Result<Vec<u32>, _>>()
                .map(|converted| (None, converted))
                .map_err(|_| "input_ids must be non-negative".to_string()),
            InputIds::Batch(_) => {
                Err("Batch input_ids are not supported over gRPC generate yet".to_string())
            }
        };
    }

    Err("Either `text` or `input_ids` must be provided".to_string())
}

pub mod inference;
