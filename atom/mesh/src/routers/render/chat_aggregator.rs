//! Aggregate a `TokenHandle<TokenChunk>` into a non-streaming
//! `ChatCompletionResponse`.

use std::{borrow::Cow, sync::Arc, time::Instant};

use axum::response::{IntoResponse, Response};
use futures::StreamExt;
use serde_json::Value;
use tracing::error;

use crate::{
    protocols::{
        chat::{ChatChoice, ChatCompletionMessage, ChatCompletionRequest, ChatCompletionResponse},
        common::{FunctionCallResponse, Tool, ToolCall, ToolChoice, ToolChoiceValue, Usage},
    },
    reasoning_parser::{ParserFactory as ReasoningParserFactory, ParserResult},
    routers::{
        comm::error,
        prepare::{
            dialect::{DecoderRequest, ReplyDialect},
            parser_factory_lookup::{
                check_reasoning_parser_availability, create_reasoning_parser, get_reasoning_parser,
            },
            response_context::{ProtocolRequest, ResponseContext},
            tool_constraints::{
                generate_tool_call_id, get_history_tool_calls_count, parse_json_schema_response,
            },
        },
        render::{
            answer_stops::{tool_openers, AnswerStops},
            atom_usage::{self, AtomUsage},
            chat_reading::{read_piece, uses_json_schema},
            chat_streaming::{process_chunk_tokens, process_reasoning_stream},
            logprob_conversion::token_logprobs_to_chat,
        },
        token_handle::{
            token_chunk::{
                FinishReason, MatchedStop, SeqTiming, TokenChunk, Usage as ChunkUsage, WorkerMeta,
            },
            token_handle::TokenHandle,
        },
    },
    tokenizer::{
        stop::{SequenceDecoderOutput, StopSequenceDecoder},
        traits::Tokenizer,
    },
    tool_parser::{
        registry::{check_tool_parser_availability, get_tool_parser},
        ParserFactory as ToolParserFactory,
    },
};

pub async fn process(stream: TokenHandle, ctx: ResponseContext) -> Response {
    match aggregate(stream, ctx).await {
        Ok((resp, None)) => axum::Json(resp).into_response(),
        Ok((resp, Some(atom))) => match atom.extend_response(&resp, atom_usage::CHAT) {
            Ok(value) => axum::Json(value).into_response(),
            Err(e) => error::internal_error("serialize_failed", e.to_string()),
        },
        Err(resp) => resp,
    }
}

pub async fn process_typed(
    stream: TokenHandle,
    ctx: ResponseContext,
) -> Result<ChatCompletionResponse, Response> {
    aggregate(stream, ctx).await.map(|(resp, _)| resp)
}

/// The response, and ATOM's usage additions where the backend has them.
async fn aggregate(
    stream: TokenHandle,
    ctx: ResponseContext,
) -> Result<(ChatCompletionResponse, Option<AtomUsage>), Response> {
    let chat_request = match &ctx.original {
        ProtocolRequest::Chat(r) => Arc::clone(r),
        ProtocolRequest::Generate(_) => {
            return Err(error::internal_error(
                "wrong_render_path",
                "chat_aggregator invoked with a generate request",
            ));
        }
    };

    let completes = if ctx.answer_stops.is_empty() {
        collect_completes(stream).await?
    } else {
        read_to_answer_stop(stream, &ctx, &chat_request).await?
    };
    if completes.is_empty() {
        return Err(error::internal_error(
            "no_responses_from_server",
            "No responses from server",
        ));
    }

    let history_tool_calls_count = get_history_tool_calls_count(&chat_request);

    let reasoning_available = chat_request.separate_reasoning
        && ctx
            .reasoning_parser_factory
            .as_ref()
            .map(|f| {
                check_reasoning_parser_availability(
                    f,
                    ctx.configured_reasoning_parser.as_deref(),
                    &chat_request.model,
                )
            })
            .unwrap_or(false);

    let tool_choice_enabled = !matches!(
        &chat_request.tool_choice,
        Some(ToolChoice::Value(ToolChoiceValue::None))
    );
    let tool_available = tool_choice_enabled
        && chat_request.tools.is_some()
        && ctx
            .tool_parser_factory
            .as_ref()
            .map(|f| {
                check_tool_parser_availability(
                    f,
                    ctx.configured_tool_parser.as_deref(),
                    &chat_request.model,
                )
            })
            .unwrap_or(false);

    let literal_answer = ctx.reads_answer_literally();
    let mut stop_decoder = ctx.stop_decoder;
    let mut choices = Vec::with_capacity(completes.len());
    for (idx, complete) in completes.iter().enumerate() {
        let res = process_choice(
            complete,
            idx as u32,
            &chat_request,
            &ctx.tokenizer,
            &mut stop_decoder,
            history_tool_calls_count,
            reasoning_available,
            tool_available,
            ctx.tool_parser_factory.as_ref(),
            ctx.reasoning_parser_factory.as_ref(),
            ctx.configured_tool_parser.as_deref(),
            ctx.configured_reasoning_parser.as_deref(),
            ctx.prompt_opener.as_deref(),
            &ctx.dialect,
            literal_answer,
            &ctx.answer_stops,
        )
        .await;
        match res {
            Ok(c) => choices.push(c),
            Err(e) => {
                return Err(error::internal_error(
                    "process_choice_failed",
                    format!("Failed to process choice {}: {}", idx, e),
                ))
            }
        }
    }

    let weight_version = completes.iter().find_map(|c| match c {
        TokenChunk::Complete { meta, .. } => meta.weight_version.clone(),
        _ => None,
    });

    let response = ChatCompletionResponse::builder(
        &ctx.request_id,
        ctx.model_id.as_deref().unwrap_or(&chat_request.model),
    )
    .created(ctx.created)
    .choices(choices)
    .usage(build_usage(&completes))
    .maybe_system_fingerprint(weight_version)
    .build();

    Ok((response, AtomUsage::of_completes(&completes)))
}

async fn collect_completes(mut stream: TokenHandle) -> Result<Vec<TokenChunk>, Response> {
    let mut completes = Vec::new();
    while let Some(item) = stream.next().await {
        match item {
            Ok(chunk @ TokenChunk::Complete { .. }) => completes.push(chunk),
            Ok(TokenChunk::Partial { .. }) => continue,
            Err(e) => return Err(e.into()),
        }
    }
    stream.mark_completed();
    Ok(completes)
}

/// `collect_completes`, reading a reply that streams (one sequence) through its answer's
/// stops as it arrives, as the streamed chat does: at a stop the stream is dropped unmarked,
/// which aborts the call, and the reply so far completes it, as ATOM's chat ends it
/// (`answer_stop_check`). `process_choice` cuts it there.
async fn read_to_answer_stop(
    mut stream: TokenHandle,
    ctx: &ResponseContext,
    chat_request: &ChatCompletionRequest,
) -> Result<Vec<TokenChunk>, Response> {
    let model = chat_request.model.as_str();
    let (factory, configured) = (
        ctx.tool_parser_factory.as_ref(),
        ctx.configured_tool_parser.as_deref(),
    );
    let openers = tool_openers(&chat_request.tools, factory, configured, model).await;
    let mut answer = AnswerStops::new(&ctx.answer_stops, openers);
    let mut decoder = ctx.dialect.stop_decoder(
        &ctx.tokenizer,
        DecoderRequest {
            stop: None,
            stop_token_ids: None,
            skip_special_tokens: chat_request.skip_special_tokens,
            no_stop_trim: false,
            ignore_eos: chat_request.ignore_eos,
        },
    );
    let (reasoning_factory, reasoning) = (
        ctx.reasoning_parser_factory.as_ref(),
        ctx.configured_reasoning_parser.as_deref(),
    );
    // As the streamed chat reads the reasoning (`chat_streaming::run_chat_stream`).
    let literal_answer = ctx.reads_answer_literally();
    let reads_reasoning = chat_request.separate_reasoning
        && (ctx.prompt_opener.is_some() || !literal_answer)
        && reasoning_factory
            .is_some_and(|f| check_reasoning_parser_availability(f, reasoning, model));
    let mut parser = None;
    let (mut ids, mut completes) = (Vec::new(), Vec::new());
    let (mut first_at, mut last_at) = (None, None);
    while let Some(item) = stream.next().await {
        match item.map_err(Response::from)? {
            TokenChunk::Partial { token_ids, .. } => {
                ids.extend_from_slice(&token_ids);
                let now = Instant::now();
                first_at.get_or_insert(now);
                last_at = Some(now);
                if !answer.reads() {
                    continue;
                }
                // A token at a time, as the streamed chat reads it while stops are read.
                for id in token_ids {
                    let (text, _) = process_chunk_tokens(&mut decoder, &[id]);
                    let (normal, reasoned, in_reasoning) = if reads_reasoning {
                        let (normal, reasoned, in_reasoning) = process_reasoning_stream(
                            &text,
                            &mut parser,
                            reasoning_factory,
                            reasoning,
                            ctx.prompt_opener.as_deref(),
                            literal_answer,
                            &ctx.request_id,
                            model,
                            ctx.created,
                            None,
                        )
                        .await;
                        (normal, reasoned.is_some(), in_reasoning)
                    } else {
                        (text, false, false)
                    };
                    answer.read(&normal, reasoned, in_reasoning);
                    if answer.matched.is_some() {
                        break;
                    }
                }
                if answer.matched.is_some() {
                    // shortcut: no worker meta arrives after a cut, so ATOM's usage fields
                    // (cached tokens, timings) are left out, as streamed; carry them on
                    // Partial chunks if clients need them.
                    let completion_tokens = ids.len() as u32;
                    let prompt_tokens = ctx.prompt_tokens;
                    return Ok(vec![TokenChunk::Complete {
                        token_ids: ids,
                        finish_reason: FinishReason::Stop,
                        matched_stop: None,
                        usage: ChunkUsage {
                            prompt_tokens,
                            completion_tokens,
                            total_tokens: prompt_tokens + completion_tokens,
                        },
                        logprobs: None,
                        input_logprobs: None,
                        meta: WorkerMeta {
                            request_id: ctx.request_id.clone(),
                            ..WorkerMeta::default()
                        },
                    }]);
                }
            }
            TokenChunk::Complete {
                mut token_ids,
                finish_reason,
                matched_stop,
                usage,
                logprobs,
                input_logprobs,
                mut meta,
            } => {
                if token_ids.is_empty() && !ids.is_empty() {
                    // Streamed for its stops: its ids came in steps, and a Generate's end is
                    // untimed, so it is timed here, as the bridge times its steps.
                    if meta
                        .timing
                        .is_none_or(|timing| timing == SeqTiming::default())
                    {
                        let since = |at: Instant| at.duration_since(ctx.started).as_secs_f64();
                        let steps = (ids.len() - 1).max(1) as f64;
                        meta.timing = first_at.zip(last_at).map(|(first, last)| SeqTiming {
                            ttft: since(first),
                            tpot: last.duration_since(first).as_secs_f64() / steps,
                            latency: since(Instant::now()),
                        });
                    }
                    token_ids = std::mem::take(&mut ids);
                }
                completes.push(TokenChunk::Complete {
                    token_ids,
                    finish_reason,
                    matched_stop,
                    usage,
                    logprobs,
                    input_logprobs,
                    meta,
                });
            }
        }
    }
    stream.mark_completed();
    Ok(completes)
}

#[allow(clippy::too_many_arguments)]
async fn process_choice(
    complete: &TokenChunk,
    index: u32,
    chat_request: &ChatCompletionRequest,
    tokenizer: &Arc<dyn Tokenizer>,
    stop_decoder: &mut StopSequenceDecoder,
    history_tool_calls_count: usize,
    reasoning_available: bool,
    tool_available: bool,
    tool_parser_factory: Option<&ToolParserFactory>,
    reasoning_parser_factory: Option<&ReasoningParserFactory>,
    configured_tool_parser: Option<&str>,
    configured_reasoning_parser: Option<&str>,
    prompt_opener: Option<&str>,
    dialect: &ReplyDialect,
    literal_answer: bool,
    answer_stops: &[String],
) -> Result<ChatChoice, String> {
    let (token_ids, finish_reason, matched_stop, logprobs) = match complete {
        TokenChunk::Complete {
            token_ids,
            finish_reason,
            matched_stop,
            logprobs,
            ..
        } => (token_ids, finish_reason, matched_stop, logprobs.as_ref()),
        TokenChunk::Partial { .. } => return Err("expected Complete chunk".to_string()),
    };

    stop_decoder.reset();
    let outputs = stop_decoder
        .process_tokens(token_ids)
        .map_err(|e| format!("Failed to process tokens: {}", e))?;

    // The decoded pieces, as a streamed reply would carry them.
    let mut pieces = Vec::new();
    for output in outputs {
        match output {
            SequenceDecoderOutput::Text(t) => pieces.push(t),
            SequenceDecoderOutput::StoppedWithText(t) => {
                pieces.push(t);
                break;
            }
            SequenceDecoderOutput::Stopped => break,
            SequenceDecoderOutput::Held => {}
        }
    }
    if let SequenceDecoderOutput::Text(t) = stop_decoder.flush() {
        pieces.push(t);
    }
    let final_text = pieces.concat();

    let mut reasoning_text: Option<String> = None;
    let mut processed_text = final_text;

    // The answer through the stops, as the streamed reply reads it (`answer_stops`), with the
    // reasoning parser's pieces where it splits the reply; a reply that streamed was ended at
    // its stop already (`read_to_answer_stop`).
    let mut answer = None;
    if !answer_stops.is_empty() {
        let model = &chat_request.model;
        let tools = &chat_request.tools;
        let openers = tool_openers(tools, tool_parser_factory, configured_tool_parser, model);
        answer = Some(AnswerStops::new(answer_stops, openers.await));
    }
    let mut answer_read = false;

    // A literal answer the prompt opened no reasoning before is all answer.
    if reasoning_available && (prompt_opener.is_some() || !literal_answer) {
        if let Some(factory) = reasoning_parser_factory {
            answer_read = true;
            let result = split_reasoning(
                factory,
                configured_reasoning_parser,
                &chat_request.model,
                &pieces,
                &processed_text,
                prompt_opener,
                literal_answer,
                dialect.reasoning.split_as_written,
                answer.as_mut(),
            )
            .await
            .map_err(|e| format!("Reasoning parsing error: {}", e))?;
            if !result.reasoning_text.is_empty() {
                reasoning_text = Some(result.reasoning_text);
            }
            processed_text = result.normal_text;
        }
    }

    let mut tool_calls: Option<Vec<ToolCall>> = None;
    let tool_choice_enabled = !matches!(
        &chat_request.tool_choice,
        Some(ToolChoice::Value(ToolChoiceValue::None))
    );

    let mut answer_stop = None;
    if let Some(mut answer) = answer {
        if !answer_read {
            processed_text = cut_whole(&mut answer, &processed_text);
        }
        answer_stop = answer.matched;
    }

    if tool_choice_enabled && chat_request.tools.is_some() {
        let used_json_schema =
            uses_json_schema(&chat_request.tool_choice, dialect.forced_tool_choice);

        if used_json_schema {
            (tool_calls, processed_text) = parse_json_schema_response(
                &processed_text,
                &chat_request.tool_choice,
                &chat_request.model,
                history_tool_calls_count,
            );
        } else if tool_available {
            if let Some(factory) = tool_parser_factory {
                (tool_calls, processed_text) = parse_tool_calls(
                    factory,
                    configured_tool_parser,
                    &processed_text,
                    chat_request.tools.as_deref().unwrap_or_default(),
                    &chat_request.model,
                    history_tool_calls_count,
                )
                .await;
            }
        }
    }

    let finish_reason_str = match answer_stop {
        Some(_) => "stop",
        None => finish_reason_to_str(finish_reason),
    };
    // A reply that called a tool and stopped ends in `tool_calls`; one cut at
    // its length keeps `length`, as the streamed reply does.
    let final_finish_reason = if tool_calls.is_some() && finish_reason_str == "stop" {
        "tool_calls"
    } else {
        finish_reason_str
    };

    let matched_stop_value = answer_stop.map(Value::String).or_else(|| {
        matched_stop.as_ref().map(|ms| match ms {
            MatchedStop::Str(s) => Value::String(s.clone()),
            MatchedStop::TokenId(t) => Value::Number(serde_json::Number::from(*t)),
        })
    });

    let chat_logprobs = logprobs.map(|lp| token_logprobs_to_chat(lp, tokenizer));

    Ok(ChatChoice {
        index,
        message: ChatCompletionMessage {
            role: "assistant".to_string(),
            // None leaves the key out.
            content: (dialect.empty_content_as_string || !processed_text.is_empty())
                .then_some(processed_text),
            tool_calls,
            reasoning_content: reasoning_text,
        },
        logprobs: chat_logprobs,
        finish_reason: Some(final_finish_reason.to_string()),
        matched_stop: matched_stop_value,
        hidden_states: None,
    })
}

/// Every reasoning parser's `max_buffer_size`: `detect_and_parse_reasoning`
/// refuses a longer text outright.
const ONE_SHOT_MAX_BYTES: usize = 65536;
/// A piece no reasoning marker continues (`split_reasoning`).
const FLUSH: &str = "\u{0}";

/// A whole reply (`text`, decoded as `pieces`) split into content and
/// reasoning; `opener`, the prompt's own, is read before it.
///
/// A reply the one-shot parse would refuse, or ATOM's (`as_written`), goes through a fresh
/// parser's streaming path a piece at a time, as a streamed reply does, so its buffer
/// holds only what one piece leaves pending; the result is trimmed as the one-shot parse
/// trims it, but for ATOM's.
async fn split_reasoning(
    factory: &ReasoningParserFactory,
    configured: Option<&str>,
    model: &str,
    pieces: &[String],
    text: &str,
    opener: Option<&str>,
    literal: bool,
    as_written: bool,
    mut answer: Option<&mut AnswerStops>,
) -> Result<ParserResult, String> {
    let opened: Cow<str> = match opener {
        Some(opener) => format!("{opener}{text}").into(),
        None => text.into(),
    };
    // The stops are read on the parser's pieces, as streamed: a stop spans no reasoning,
    // and the reasoning after one is not the reply's.
    if opened.len() <= ONE_SHOT_MAX_BYTES && !as_written && answer.is_none() {
        let pooled = get_reasoning_parser(factory, configured, model);
        let mut parser = pooled.lock().await;
        return parser
            .detect_and_parse_reasoning(&opened)
            .map_err(|e| e.to_string());
    }
    let Some(mut parser) = create_reasoning_parser(factory, configured, model) else {
        return Ok(ParserResult::normal(match answer {
            Some(answer) => cut_whole(answer, text),
            None => text.to_string(),
        }));
    };
    let (mut normal, mut reasoning, mut entered) = (String::new(), String::new(), false);
    // The opener is parsed, no answer of its own; a literal answer is read as written.
    let opener = opener.into_iter().map(|opener| (opener, false, false));
    let reply = pieces.iter().map(|piece| (piece.as_str(), literal, true));
    for (piece, literal, answers) in opener.chain(reply) {
        let result = read_piece(parser.as_mut(), piece, literal).map_err(|e| e.to_string())?;
        entered |= parser.is_in_reasoning() || !result.reasoning_text.is_empty();
        let reasoned = !result.reasoning_text.is_empty();
        match answer.as_deref_mut() {
            Some(answer) if answers => {
                let in_reasoning = parser.is_in_reasoning();
                let ((sent, parsed), kept) =
                    answer.read(&result.normal_text, reasoned, in_reasoning);
                normal += &(sent + &parsed);
                if kept {
                    reasoning.push_str(&result.reasoning_text);
                }
            }
            _ => {
                if answers {
                    normal.push_str(&result.normal_text);
                }
                reasoning.push_str(&result.reasoning_text);
            }
        }
        if answer
            .as_ref()
            .is_some_and(|answer| answer.matched.is_some())
        {
            break;
        }
    }
    if answer
        .as_ref()
        .is_none_or(|answer| answer.matched.is_none())
    {
        // The parser holds an end that may start a marker (`<`) and has no flush: a piece no
        // marker continues releases it, and is dropped again.
        let flushed = parser
            .parse_reasoning_streaming_incremental(FLUSH)
            .map_err(|e| e.to_string())?;
        let released = |text: &str| text.strip_suffix(FLUSH).unwrap_or(text).to_string();
        let tail = released(&flushed.normal_text);
        normal += &match answer.as_deref_mut() {
            Some(answer) => cut_whole(answer, &tail),
            None => tail,
        };
        reasoning.push_str(&released(&flushed.reasoning_text));
    }
    if !entered {
        // The one-shot parse hands back a reply without reasoning as is, here but for a
        // declining closer the parser dropped.
        return Ok(ParserResult::normal(normal));
    }
    if as_written {
        // ATOM's split: each half as the model wrote it, but for the markers.
        return Ok(ParserResult::new(normal, reasoning));
    }
    // It trims the text after the opener, and then what follows the closer.
    let reasoning = if parser.is_in_reasoning() {
        reasoning.trim()
    } else {
        reasoning.trim_start()
    };
    Ok(ParserResult::new(
        normal.trim().to_string(),
        reasoning.to_string(),
    ))
}

/// `text`, the end of an answer, through `answer`'s stops: all of it, or what comes before
/// the stop that cuts it.
fn cut_whole(answer: &mut AnswerStops, text: &str) -> String {
    let ((sent, parsed), (held, held_parsed)) = (answer.feed(text), answer.flush());
    sent + &parsed + &held + &held_parsed
}

async fn parse_tool_calls(
    factory: &ToolParserFactory,
    configured: Option<&str>,
    text: &str,
    tools: &[Tool],
    model: &str,
    history_tool_calls_count: usize,
) -> (Option<Vec<ToolCall>>, String) {
    let pooled = get_tool_parser(factory, configured, model);
    let result = {
        let parser = pooled.lock().await;
        // The declared types, as the streamed reply reads it (`parse_incremental`).
        parser.parse_complete_with_tools(text, tools).await
    };
    match result {
        Ok((normal_text, parsed)) => {
            if parsed.is_empty() {
                return (None, normal_text);
            }
            let calls = parsed
                .into_iter()
                .enumerate()
                .map(|(i, tc)| ToolCall {
                    id: generate_tool_call_id(
                        model,
                        &tc.function.name,
                        i,
                        history_tool_calls_count,
                    ),
                    tool_type: "function".to_string(),
                    function: FunctionCallResponse {
                        name: tc.function.name,
                        arguments: Some(tc.function.arguments),
                    },
                })
                .collect();
            (Some(calls), normal_text)
        }
        Err(e) => {
            error!("Tool call parsing error: {}", e);
            (None, text.to_string())
        }
    }
}

fn build_usage(completes: &[TokenChunk]) -> Usage {
    let mut prompt = 0u32;
    let mut completion = 0u32;
    for c in completes {
        if let TokenChunk::Complete { usage, .. } = c {
            prompt += usage.prompt_tokens;
            completion += usage.completion_tokens;
        }
    }
    Usage {
        prompt_tokens: prompt,
        completion_tokens: completion,
        total_tokens: prompt + completion,
        completion_tokens_details: None,
    }
}

fn finish_reason_to_str(r: &FinishReason) -> &'static str {
    match r {
        FinishReason::Stop => "stop",
        FinishReason::Length => "length",
        FinishReason::ContentFilter => "content_filter",
        FinishReason::ToolCalls => "tool_calls",
        FinishReason::Abort => "abort",
        FinishReason::Other(_) => "stop",
    }
}

#[cfg(test)]
mod split_reasoning_tests {
    use super::*;

    /// A reply as the detokenizer hands it over: text a few bytes at a time,
    /// a special token (`</think>`) whole.
    fn pieces(parts: &[&str]) -> Vec<String> {
        parts
            .iter()
            .flat_map(|part| {
                if part.starts_with('<') {
                    vec![part.to_string()]
                } else {
                    part.as_bytes()
                        .chunks(7)
                        .map(|c| String::from_utf8(c.to_vec()).unwrap())
                        .collect()
                }
            })
            .collect()
    }

    async fn split(parts: &[&str], opener: Option<&str>) -> ParserResult {
        let factory = ReasoningParserFactory::new();
        let text = parts.concat();
        split_reasoning(
            &factory,
            Some("qwen3"),
            "m",
            &pieces(parts),
            &text,
            opener,
            false,
            false,
            None,
        )
        .await
        .unwrap()
    }

    /// A reply declining to think drops its closer at any length.
    #[tokio::test]
    async fn a_long_reply_declining_to_think_drops_its_closer() {
        let factory = ReasoningParserFactory::new();
        let name = crate::reasoning::marker_parser_name("</mm:think>").unwrap();
        crate::reasoning::register_marker_parser(&factory, &name);
        for len in [100, ONE_SHOT_MAX_BYTES + 1000] {
            let answer = "x".repeat(len);
            let parts = ["</mm:think>", answer.as_str()];
            let (text, read) = (parts.concat(), pieces(&parts));
            let split = split_reasoning(
                &factory,
                Some(&name),
                "m",
                &read,
                &text,
                None,
                false,
                false,
                None,
            );
            let result = split.await.unwrap();
            assert_eq!(result.reasoning_text, "", "len {len}");
            assert_eq!(result.normal_text, answer, "len {len}");
        }
    }

    /// A long reply declining to think drops only its first closer, whatever follows.
    #[tokio::test]
    async fn a_long_reply_of_closers_drops_only_the_first() {
        let factory = ReasoningParserFactory::new();
        let name = crate::reasoning::marker_parser_name("</mm:think>").unwrap();
        crate::reasoning::register_marker_parser(&factory, &name);
        let count = ONE_SHOT_MAX_BYTES / "</mm:think>".len() + 2;
        let text = "</mm:think>".repeat(count);
        let read = pieces(&["</mm:think>", &text["</mm:think>".len()..]]);
        let split = split_reasoning(
            &factory,
            Some(&name),
            "m",
            &read,
            &text,
            None,
            false,
            false,
            None,
        );
        let result = split.await.unwrap();
        assert_eq!(result.normal_text, "</mm:think>".repeat(count - 1));
    }

    /// A long reply that never enters reasoning keeps a tail the parser still holds.
    #[tokio::test]
    async fn a_long_reply_keeps_a_held_tail() {
        let answer = format!("{}<", "x".repeat(ONE_SHOT_MAX_BYTES + 1000));
        let result = split(&[&answer], None).await;
        let read = (result.reasoning_text.as_str(), result.normal_text.as_str());
        assert_eq!(read, ("", answer.as_str()));
    }

    #[tokio::test]
    async fn a_reply_over_the_one_shot_limit_splits_as_a_short_one_does() {
        for len in [100, ONE_SHOT_MAX_BYTES + 1000] {
            let thought = "x".repeat(len);
            let result = split(&["<think>", &thought, "</think>", "The answer."], None).await;
            assert_eq!(result.reasoning_text, thought, "len {len}");
            assert_eq!(result.normal_text, "The answer.", "len {len}");
        }
    }

    #[tokio::test]
    async fn a_prompt_that_opened_reasoning_has_its_opener_read_first() {
        for len in [100, ONE_SHOT_MAX_BYTES + 1000] {
            let thought = "y".repeat(len);
            let result = split(&[&thought, "</think>", "Done."], Some("<think>")).await;
            assert_eq!(result.reasoning_text, thought, "len {len}");
            assert_eq!(result.normal_text, "Done.", "len {len}");
        }
        // Without the opener the same reply has no reasoning to find.
        let result = split(&["plain", "</think>", "Done."], None).await;
        assert!(result.reasoning_text.is_empty());
    }
}
