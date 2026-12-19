// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! How a model's replies are read and shaped (`ReplyDialect`): set with its profile
//! (`ModelProfile`) when its first worker registers, carried by each request's
//! `ResponseContext`.

use std::{collections::HashMap, sync::Arc};

use serde_json::Value;

use super::{response_context::prompt_opener, stop_decoder_builder::create_stop_decoder};
use crate::{
    protocols::common::StringOrArray,
    tokenizer::{traits::Tokenizer, StopSequenceDecoder},
};

/// How a model's replies are read: the router's own (`Default`), or as its workers'
/// servers read them.
#[derive(Debug, Clone, PartialEq)]
pub struct ReplyDialect {
    /// The ids that end an output, hidden from its text unless the request runs past them
    /// (`ignore_eos`); read where stops are not cut.
    pub end_token_ids: Vec<u32>,
    /// The text is cut at the request's stops; else the worker ends where a stop's ids
    /// match and returns all of it.
    pub cut_at_stops: bool,
    /// Special tokens are skipped whatever the request asks.
    pub force_skip_special: bool,
    /// An empty answer's content is `""`, not left out.
    pub empty_content_as_string: bool,
    /// A stream opens with an empty assistant delta on the engine's first message, text or not.
    pub opening_empty_delta: bool,
    pub usage: UsagePlacement,
    pub forced_tool_choice: ForcedToolChoice,
    /// An answer a JSON response format constrains is read as written, past any reasoning
    /// the prompt opened.
    pub literal_json_answer: bool,
    pub reasoning: ReasoningSpec,
    /// The tool parser where the router names none.
    pub tool_parser: Option<String>,
}

impl Default for ReplyDialect {
    fn default() -> Self {
        Self {
            end_token_ids: Vec::new(),
            cut_at_stops: true,
            force_skip_special: false,
            empty_content_as_string: false,
            opening_empty_delta: false,
            usage: UsagePlacement::default(),
            forced_tool_choice: ForcedToolChoice::default(),
            literal_json_answer: false,
            reasoning: ReasoningSpec::default(),
            tool_parser: None,
        }
    }
}

/// Where a streamed chat's usage goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum UsagePlacement {
    /// A usage chunk after the finish chunk, under `stream_options.include_usage`.
    #[default]
    IncludeUsageOnly,
    /// On the finish chunk; under include_usage every chunk before it says `usage: null`.
    OnFinishChunk,
    /// A usage chunk after the finish chunk, ending every stream.
    TrailingChunkAlways,
}

/// How a named or required `tool_choice` is held and read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ForcedToolChoice {
    /// The router holds the output to a JSON schema of the tools and reads it as that JSON.
    #[default]
    RouterJsonSchema,
    /// The worker derives the constraint itself: calls come in the model's own syntax,
    /// which the tool parser reads, and every tool is rendered.
    WorkerModelSyntax,
}

/// How a reply's reasoning is found and split.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ReasoningSpec {
    /// `[name, off value, on value]`: the template kwarg that switches reasoning.
    pub toggle: Option<(String, Value, Value)>,
    /// The markers that open reasoning where a prompt ends on one; none, and no reply is
    /// read after an opener of its prompt, except MiniMax-M3's `<mm:think>` under the
    /// `minimax_m3` parser (`reasoning::prompt_opener_of`, applied in `prepare_chat_with`).
    pub open_markers: Vec<String>,
    /// The opener a reply starts after where its prompt ends on none.
    pub implicit_opener: Option<String>,
    /// The reasoning parser where the router names none.
    pub parser_name: Option<String>,
    /// Each half of a split reply as written; else trimmed as a one-shot parse trims it.
    pub split_as_written: bool,
}

impl ReasoningSpec {
    /// The opener the reply is read after: the one its prompt ends on, `rendered` by an
    /// encoder or else among `open_markers`, else `implicit_opener` unless `kwargs` hold
    /// the toggle's off value (`reasoning_channel` in ATOM's HTTP server).
    pub fn prompt_opener(
        &self,
        prompt: &str,
        rendered: Option<Option<String>>,
        kwargs: &HashMap<String, Value>,
    ) -> Option<String> {
        if self.open_markers.is_empty() {
            return None;
        }
        let opener = rendered.unwrap_or_else(|| self.marker_opener(prompt));
        opener.or_else(|| self.unprompted_opener(kwargs))
    }

    /// The marker among `open_markers` the prompt, trailing whitespace aside, ends with.
    pub fn marker_opener(&self, prompt: &str) -> Option<String> {
        prompt_opener(prompt, &self.open_markers)
    }

    fn unprompted_opener(&self, kwargs: &HashMap<String, Value>) -> Option<String> {
        let toggle = self.toggle.as_ref();
        let off =
            toggle.is_some_and(|(name, off, _)| kwargs.get(name).is_some_and(|v| py_eq(v, off)));
        self.implicit_opener.clone().filter(|_| !off)
    }
}

/// What a request asks of its decoder.
pub struct DecoderRequest<'a> {
    pub stop: Option<&'a StringOrArray>,
    pub stop_token_ids: Option<&'a Vec<u32>>,
    pub skip_special_tokens: bool,
    pub no_stop_trim: bool,
    pub ignore_eos: bool,
}

impl ReplyDialect {
    /// The decoder of a request asking `asked`.
    pub fn stop_decoder(
        &self,
        tokenizer: &Arc<dyn Tokenizer>,
        asked: DecoderRequest<'_>,
    ) -> StopSequenceDecoder {
        let skip_special_tokens = asked.skip_special_tokens || self.force_skip_special;
        if self.cut_at_stops {
            let (stop, ids) = (asked.stop, asked.stop_token_ids);
            return create_stop_decoder(
                tokenizer,
                stop,
                ids,
                skip_special_tokens,
                asked.no_stop_trim,
            );
        }
        let end_token_ids = (!asked.ignore_eos).then_some(&self.end_token_ids);
        create_stop_decoder(tokenizer, None, end_token_ids, skip_special_tokens, false)
    }
}

/// `a == b` as ATOM's Python compares them: a bool equals the number it stands for.
fn py_eq(a: &Value, b: &Value) -> bool {
    let number = |v: &Value| match v {
        Value::Bool(b) => Some(f64::from(u8::from(*b))),
        Value::Number(n) => n.as_f64(),
        _ => None,
    };
    match (number(a), number(b)) {
        (Some(a), Some(b)) => a == b,
        _ => a == b,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::{
        routers::test_mocks::tokenizer::byte_level_tokenizer_dir,
        tokenizer::{huggingface::HuggingFaceTokenizer, stop::SequenceDecoderOutput},
    };

    // "<tool>", an added token that is not special: only the end ids' hiding keeps it out.
    const EOS: u32 = 260;
    // "</s>", a special token.
    const SPECIAL: u32 = 257;

    fn byte_level() -> Arc<dyn Tokenizer> {
        let dir = byte_level_tokenizer_dir(&[], false, json!({}));
        let path = dir.path().join("tokenizer.json");
        Arc::new(HuggingFaceTokenizer::from_file(path.to_str().unwrap()).unwrap())
    }

    /// The text `decoder` makes of `ids`.
    fn decode(mut decoder: StopSequenceDecoder, ids: &[u32]) -> String {
        let mut text = String::new();
        for &id in ids {
            match decoder.process_token(id).unwrap() {
                SequenceDecoderOutput::Text(t) | SequenceDecoderOutput::StoppedWithText(t) => {
                    text.push_str(&t)
                }
                SequenceDecoderOutput::Stopped | SequenceDecoderOutput::Held => {}
            }
        }
        if let SequenceDecoderOutput::Text(t) = decoder.flush() {
            text.push_str(&t);
        }
        text
    }

    /// A request stopping at "." that keeps special tokens.
    fn asked(stop: &StringOrArray, ignore_eos: bool) -> DecoderRequest<'_> {
        DecoderRequest {
            stop: Some(stop),
            stop_token_ids: None,
            skip_special_tokens: false,
            no_stop_trim: false,
            ignore_eos,
        }
    }

    #[test]
    fn a_dialect_not_cutting_at_stops_keeps_the_text_past_one_and_hides_its_end_ids() {
        let tokenizer = byte_level();
        let stop = StringOrArray::Array(vec![".".to_string()]);
        let output = [b"ab. c".map(u32::from).as_slice(), &[EOS]].concat();
        // The router's own reading cuts at the stop.
        let router = ReplyDialect::default().stop_decoder(&tokenizer, asked(&stop, false));
        assert_eq!(decode(router, &output), "ab");
        // The worker stopped where the stop's ids matched; the text is all of it.
        let whole = ReplyDialect {
            end_token_ids: vec![EOS],
            cut_at_stops: false,
            ..Default::default()
        };
        let decoder = whole.stop_decoder(&tokenizer, asked(&stop, false));
        assert_eq!(decode(decoder, &output), "ab. c");
        // ignore_eos runs past the end ids, so they stay in the text.
        let decoder = whole.stop_decoder(&tokenizer, asked(&stop, true));
        assert_eq!(decode(decoder, &output), "ab. c<tool>");
    }

    #[test]
    fn a_dialect_skipping_special_tokens_skips_them_whatever_the_request_asks() {
        let tokenizer = byte_level();
        let stop = StringOrArray::Array(Vec::new());
        let output = [u32::from(b'a'), SPECIAL, u32::from(b'b')];
        let kept = ReplyDialect::default().stop_decoder(&tokenizer, asked(&stop, false));
        assert_eq!(decode(kept, &output), "a</s>b");
        let skipping = ReplyDialect {
            force_skip_special: true,
            ..Default::default()
        };
        let skipped = skipping.stop_decoder(&tokenizer, asked(&stop, false));
        assert_eq!(decode(skipped, &output), "ab");
    }

    /// The toggle's off value matches as ATOM's Python compares it: `0` is `False`.
    #[test]
    fn a_numeric_off_value_switches_a_boolean_toggle_off() {
        let reasoning = ReasoningSpec {
            toggle: Some(("thinking".into(), json!(false), json!(true))),
            open_markers: vec!["<think>".into()],
            implicit_opener: Some("<think>".into()),
            ..Default::default()
        };
        let kwargs = |v: Value| HashMap::from([("thinking".to_string(), v)]);
        for off in [json!(false), json!(0), json!(0.0)] {
            let opener = reasoning.prompt_opener("hi", None, &kwargs(off.clone()));
            assert_eq!(opener, None, "{off}");
        }
        let on = reasoning.prompt_opener("hi", None, &kwargs(json!(1)));
        assert_eq!(on.as_deref(), Some("<think>"));
    }
}
