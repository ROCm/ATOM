//! Transport-neutral request preparation: HTTP request → (GenerationPayload, ResponseContext).

use std::{collections::HashMap, sync::Arc};

use axum::response::Response;
use http::HeaderMap;
use serde::Serialize;
use serde_json::Value;
use tracing::error;
use uuid::Uuid;

use crate::{
    app_context::AppContext,
    protocols::{
        chat::ChatCompletionRequest,
        common::{InputIds, StringOrArray},
        generate::GenerateRequest,
    },
    routers::comm::error,
    tokenizer::{registry::TokenizerRegistry, traits::Tokenizer},
};

pub(crate) mod chat_render;
pub(crate) mod chat_template;
pub(crate) mod fast_tokenizer;
pub mod generation_payload;
pub(crate) mod parser_factory_lookup;
pub mod response_context;
pub(crate) mod stop_decoder_builder;
pub(crate) mod thread_tokenizer;
pub(crate) mod tool_constraints;

#[cfg(test)]
mod tests;

use chat_template::{merged_template_kwargs, render_chat_messages, ProcessedMessages};
use generation_payload::{
    GenerationPayload, LogprobConfig, SamplingParams, StopConfig, StructuredOutput,
};
use response_context::{ProtocolRequest, ResponseContext};
use stop_decoder_builder::create_stop_decoder;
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
    prepare_chat_with(req, headers, model_id, components, None, false)
}

/// A chat's body as the client `sent` it (JSON bytes), for `prepare_chat_with`,
/// where `model` renders with an encoder of its own (`chat_render`) or its workers are
/// ATOM's, which read its `thinking` (`read_thinking`): the typed request drops or
/// rewrites the fields these read (`thinking`, `tool_choice`). Any other chat is not
/// parsed again.
pub fn sent_chat_body(
    sent: &[u8],
    model: Option<&str>,
    components: &AppContext,
) -> Result<Option<Arc<serde_json::Map<String, Value>>>, Response> {
    let kept = model.is_some_and(|model| {
        components.chat_controls_of(model).is_some()
            || components.model_rendering(model).is_some_and(|r| r.atom)
    });
    if !kept {
        return Ok(None);
    }
    serde_json::from_slice(sent)
        .map(|body| Some(Arc::new(body)))
        .map_err(|e| error::bad_request("invalid_request", e.to_string()))
}

/// `prepare_chat`, rendering the prompt with the chat's body as `sent` where the
/// caller has it: an encoder reads it (`chat_render::render_chat`), and for a model
/// whose workers are ATOM's, so does its `thinking`.
/// With `reads_prompt_opener`, names the opener the prompt ends on
/// (`ResponseContext::prompt_opener`).
pub fn prepare_chat_with(
    req: Arc<ChatCompletionRequest>,
    headers: Option<HeaderMap>,
    model_id: Option<String>,
    components: &AppContext,
    sent: Option<&serde_json::Map<String, Value>>,
    reads_prompt_opener: bool,
) -> Result<(GenerationPayload, ResponseContext), Response> {
    let started = std::time::Instant::now();
    let model_id_str = model_id.as_deref().ok_or_else(|| {
        error!("model_id not set");
        error::internal_error("model_id_not_set", "model_id not set in request")
    })?;
    let tokenizer = lookup_tokenizer(model_id_str, &components.tokenizer_registry)?;
    // A model with encoder controls renders without a template.
    let controls = components.chat_controls_of(model_id_str);
    let rendering = components.model_rendering(model_id_str);
    if controls.is_none() && rendering.as_ref().is_some_and(|r| r.template.is_none()) {
        return Err(error::not_implemented(
            "chat_template_unavailable",
            format!(
                "Chats for model {model_id_str} are not served over gRPC: its workers render \
                 them without a chat template, which atomesh needs. Route its chats to ATOM \
                 over HTTP; completions are served over gRPC."
            ),
        ));
    }
    let default_kwargs = rendering.as_ref().map(|r| &r.default_kwargs);
    // An ATOM model's chats render, and are read, as ATOM's HTTP chat does.
    let atom_rendering = rendering.as_deref().filter(|r| r.atom);
    let atom = atom_rendering.is_some();
    // ATOM reads `tool_choice` as sent: none sent is none, not ingress normalization's.
    let unsent = sent.is_some_and(|sent| sent.get("tool_choice").is_none_or(Value::is_null));
    let no_tools = req.tools.as_ref().is_some_and(Vec::is_empty);
    let req = match atom && (no_tools || unsent && req.tool_choice.is_some()) {
        true => Arc::new(ChatCompletionRequest {
            tool_choice: req.tool_choice.clone().filter(|_| !unsent),
            // An empty list declares no tool, so no reply is parsed for calls, as in ATOM.
            tools: req.tools.clone().filter(|tools| !tools.is_empty()),
            ..(*req).clone()
        }),
        false => req,
    };
    // ATOM's HTTP chat renders every tool, whatever the choice names.
    let mut body_ref = match atom {
        true => std::borrow::Cow::Borrowed(&*req),
        false => filter_chat_request_by_tool_choice(&req),
    };
    if let Some(defaults) = default_kwargs.filter(|d| controls.is_some() && !d.is_empty()) {
        // An encoder reads the defaults under the chat's own kwargs, as ATOM's HTTP chat does.
        let own = body_ref.chat_template_kwargs.clone().unwrap_or_default();
        let kwargs = defaults.clone().into_iter().chain(own).collect();
        body_ref.to_mut().chat_template_kwargs = Some(kwargs);
    }
    // Only ATOM reads `thinking`: from the chat as sent where the caller has it.
    let thinking = sent.filter(|_| atom).map(read_thinking).transpose();
    let thinking = thinking
        .map_err(|e| error::bad_request("invalid_request", e))?
        .flatten();

    let template_kwargs = match controls.filter(|_| atom) {
        // What its encoder renders the prompt with, so the worker reads the same kwargs.
        Some(controls) => chat_render::merged_chat_kwargs(&body_ref, sent, controls)
            .map(|kwargs| kwargs.into_iter().collect())
            .map_err(|e| error::bad_request("invalid_reasoning_effort", e))?,
        None if atom => {
            let toggle = atom_rendering.and_then(|r| r.toggle.clone());
            atom_template_kwargs(&body_ref, sent, thinking.as_ref(), default_kwargs, toggle)
                .map_err(|e| error::bad_request("invalid_reasoning_effort", e))?
        }
        None => merged_template_kwargs(&body_ref, default_kwargs),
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

    // ATOM derives a forced choice's constraint from the structured output; atomesh makes none.
    let tool_constraints = if let Some(tools) = body_ref.tools.as_ref().filter(|_| !atom) {
        generate_tool_constraints(tools, &req.tool_choice, &req.model)
            .map_err(|e| error::bad_request("invalid_tool_configuration", e))?
    } else {
        None
    };

    // The worker's reasoning opener the prompt ends on (ATOM's `prompt_starts_in_reasoning`).
    let reasoning_opener = atom_rendering
        .and_then(|r| response_context::prompt_opener(&processed.text, &r.open_markers));
    let prompt_opener = match rendered_opener {
        // A prompt its encoder rendered names its own opener, Kimi-K3's answer opener too.
        Some(opener) if atom || reads_prompt_opener => opener,
        Some(_) => None,
        None if atom => reasoning_opener.clone(),
        None if reads_prompt_opener => {
            let think = [response_context::THINK_OPEN.to_string()];
            response_context::prompt_opener(&processed.text, &think)
        }
        None => None,
    };
    let structured_output = atom
        .then(|| {
            let opens = reasoning_opener.is_some();
            structured_output(&req, &template_kwargs, opens)
        })
        .transpose()
        .map_err(|e| error::internal_error("invalid_structured_output", e))?;
    // Else the opener the model's reply starts after unprompted, unless switched off.
    let prompt_opener = match prompt_opener {
        None => atom_rendering.and_then(|r| r.unprompted_opener(&template_kwargs)),
        opener => opener,
    };

    let stop_decoder = create_stop_decoder(
        &tokenizer,
        req.stop.as_ref(),
        req.stop_token_ids.as_ref(),
        req.skip_special_tokens,
        req.no_stop_trim,
    );

    let request_id = format!("chatcmpl-{}", Uuid::new_v4());
    let payload = build_chat_payload(
        request_id.clone(),
        &req,
        &body_ref,
        &processed.text,
        token_ids,
        tool_constraints,
        structured_output,
    );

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
        configured_tool_parser: components.configured_tool_parser.clone(),
        configured_reasoning_parser: components.configured_reasoning_parser.clone(),
        prompt_opener,
        reads_as_atom: false,
        usage_on_finish: false,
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
    let stop_decoder = create_stop_decoder(
        &tokenizer,
        params.and_then(|p| p.stop.as_ref()),
        params.and_then(|p| p.stop_token_ids.as_ref()),
        params.and_then(|p| p.skip_special_tokens).unwrap_or(true),
        params.and_then(|p| p.no_stop_trim).unwrap_or(false),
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
        reads_as_atom: false,
        usage_on_finish: false,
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

/// The efforts ATOM's chat templates read (`VALID_TEMPLATE_EFFORTS` in
/// atom/entrypoints/openai/reasoning.py); ATOM's HTTP chat drops any other.
const ATOM_TEMPLATE_EFFORTS: [&str; 3] = ["low", "high", "max"];

/// The kwargs ATOM's HTTP chat renders `request` with: the defaults, the request's own,
/// its `request_kwargs` from its body as `sent`, then its `thinking` and
/// `reasoning_effort` resolved (`resolve_reasoning_controls`) and applied
/// (`apply_reasoning_controls`): a stated toggle sets `toggle`, an effort becomes
/// `thinking_effort`.
fn atom_template_kwargs(
    request: &ChatCompletionRequest,
    sent: Option<&serde_json::Map<String, Value>>,
    thinking: Option<&Value>,
    default_kwargs: Option<&HashMap<String, Value>>,
    toggle: Option<(String, Value, Value)>,
) -> Result<HashMap<String, Value>, String> {
    let mut kwargs = default_kwargs.cloned().unwrap_or_default();
    if let Some(own) = &request.chat_template_kwargs {
        kwargs.extend(own.iter().map(|(key, value)| (key.clone(), value.clone())));
    }
    let sent = chat_render::body_as_sent(request, sent)?;
    kwargs.extend(chat_render::request_kwargs(&sent));
    let (enabled, effort) = reasoning_controls(thinking, request.reasoning_effort.as_deref())?;
    if let (Some((name, off, on)), Some(enabled)) = (toggle, enabled) {
        kwargs.insert(name, if enabled { on } else { off });
    }
    if let Some(effort) = effort {
        kwargs.insert("thinking_effort".into(), effort);
    }
    Ok(kwargs)
}

/// Whether thinking is on, if stated, and the effort, as ATOM's HTTP chat resolves its
/// `thinking` and `reasoning_effort` (`resolve_reasoning_controls`, chat rules).
fn reasoning_controls(
    thinking: Option<&Value>,
    effort: Option<&str>,
) -> Result<(Option<bool>, Option<Value>), String> {
    let field = |name: &str| {
        let value = thinking.and_then(Value::as_object)?.get(name);
        value.filter(|value| !value.is_null())
    };
    let mut enabled = field("type").map(|kind| kind.as_str() != Some("disabled"));
    if effort == Some("none") {
        enabled = Some(false);
    }
    let effort = field("effort")
        .cloned()
        .or_else(|| effort.map(|e| Value::String(e.into())));
    let effort = match effort {
        Some(Value::Bool(_)) => {
            return Err("reasoning effort must be an integer in [1, 100]".into())
        }
        Some(Value::Number(n)) if n.is_f64() => {
            return Err("reasoning effort must be an integer in [1, 100]".into())
        }
        Some(Value::Number(n)) => match n.as_i64() {
            Some(1..=100) => Some(Value::Number(n)),
            _ => return Err("reasoning effort must be an integer in [1, 100]".into()),
        },
        Some(Value::String(e)) if ATOM_TEMPLATE_EFFORTS.contains(&e.as_str()) => {
            Some(Value::String(e))
        }
        _ => None,
    };
    Ok((enabled, effort))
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

/// What an ATOM worker's chat route derives `req`'s structured output from: its fields
/// as sent, the `kwargs` its prompt rendered with, and whether that prompt opens reasoning.
fn structured_output(
    req: &ChatCompletionRequest,
    kwargs: &HashMap<String, Value>,
    prompt_opens_reasoning: bool,
) -> Result<StructuredOutput, String> {
    Ok(StructuredOutput {
        tools_json: req.tools.as_ref().map(to_json).transpose()?,
        tool_choice_json: req.tool_choice.as_ref().map(to_json).transpose()?,
        response_format_json: req.response_format.as_ref().map(to_json).transpose()?,
        chat_template_kwargs_json: to_json(kwargs)?,
        prompt_opens_reasoning,
    })
}

fn to_json<T: Serialize + ?Sized>(value: &T) -> Result<String, String> {
    serde_json::to_string(value).map_err(|e| e.to_string())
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
