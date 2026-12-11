//! DeepSeek-V4.1's reasoning, split as vLLM's `DeepSeekV41Parser` splits it
//! (`vllm/parser/deepseek_v4.py`, `deepseek_v41.py`: one state machine for
//! `<think>`/`</think>` and the DSML tool block), for the gRPC router in front
//! of vLLM workers:
//!
//! - the reply starts in content; the prompt's own `<think>` (the router's
//!   `prompt_opener`, read first) or the model's opens reasoning;
//! - `</think>` ends reasoning, and a stray one in content is dropped; a
//!   repeated `<think>` while reasoning is dropped;
//! - the DSML tool block's opener (`<｜DSML｜ calls>`, or V4's block name
//!   `<｜DSML｜ tool_calls>` with V4.1's spacing) ends reasoning too and stays,
//!   with all that follows it, for the `dsml_v41_vllm` tool parser; so does a
//!   call without its block (`<｜DSML｜ invoke name="`) in content, which in
//!   reasoning is reasoning;
//! - text is never trimmed at a chunk boundary: only the reasoning's trailing
//!   whitespace is held, until more reasoning follows, and dropped when the
//!   reasoning ends (`strip_trailing_reasoning_whitespace`); content that is
//!   only whitespace so far is held until text or a tool block follows, which
//!   drops it (`drop_whitespace_only_content_before_tools`).

use crate::reasoning_parser::{ParseError, ParserResult, ReasoningParser};

const THINK_START: &str = "<think>";
const THINK_END: &str = "</think>";
/// The tool block's openers vLLM's V4.1 config accepts (`TOOL_START`).
const TOOL_STARTS: [&str; 2] = ["<｜DSML｜ calls>", "<｜DSML｜ tool_calls>"];
/// A call's opener, which starts the calls from content (`INVOKE_PREFIX`).
const INVOKE_PREFIX: &str = "<｜DSML｜ invoke name=\"";
const MARKERS: [&str; 4] = [THINK_START, THINK_END, TOOL_STARTS[0], TOOL_STARTS[1]];
const CONTENT_MARKERS: [&str; 5] = [
    THINK_START,
    THINK_END,
    TOOL_STARTS[0],
    TOOL_STARTS[1],
    INVOKE_PREFIX,
];

/// The largest text a reply may hold back, as the crate's parsers bound theirs.
const MAX_BUFFER: usize = 65536;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum State {
    #[default]
    Content,
    Reasoning,
    /// From the tool block's opener on: all of it is the tool parser's.
    Tools,
}

#[derive(Default)]
pub(super) struct DeepseekV41Parser {
    /// Text not yet handed out: a marker may still be completing at its end.
    buffer: String,
    state: State,
    /// The reasoning's trailing whitespace, held back.
    held_reasoning_ws: String,
    /// Content that is all whitespace so far, held back.
    held_content_ws: String,
    /// Whether content other than whitespace was handed out.
    content_started: bool,
}

impl DeepseekV41Parser {
    fn push_reasoning(&mut self, out: &mut ParserResult, text: &str) {
        if text.is_empty() {
            return;
        }
        let mut combined = std::mem::take(&mut self.held_reasoning_ws);
        combined.push_str(text);
        let kept = combined.trim_end().len();
        self.held_reasoning_ws = combined[kept..].to_string();
        out.reasoning_text.push_str(&combined[..kept]);
    }

    fn push_content(&mut self, out: &mut ParserResult, text: &str) {
        if text.is_empty() {
            return;
        }
        if self.content_started {
            out.normal_text.push_str(text);
        } else if text.trim().is_empty() {
            self.held_content_ws.push_str(text);
        } else {
            self.content_started = true;
            out.normal_text
                .push_str(&std::mem::take(&mut self.held_content_ws));
            out.normal_text.push_str(text);
        }
    }

    fn end_reasoning(&mut self) {
        self.held_reasoning_ws.clear();
    }

    /// Hand out what the buffer resolves; `flush` also hands out a held tail
    /// and held content whitespace.
    fn drain(&mut self, flush: bool) -> ParserResult {
        let mut out = ParserResult::default();
        loop {
            if self.state == State::Tools {
                out.normal_text.push_str(&self.buffer);
                self.buffer.clear();
                return out;
            }
            let markers: &[&str] = match self.state {
                State::Content => &CONTENT_MARKERS,
                _ => &MARKERS,
            };
            if let Some((at, marker)) = earliest(&self.buffer, markers) {
                let before = self.buffer[..at].to_string();
                let after = at + marker.len();
                match (self.state, marker) {
                    (State::Reasoning, THINK_END) => {
                        self.push_reasoning(&mut out, &before);
                        self.end_reasoning();
                        self.state = State::Content;
                    }
                    (State::Reasoning, THINK_START) => self.push_reasoning(&mut out, &before),
                    (State::Content, THINK_START) => {
                        self.push_content(&mut out, &before);
                        self.state = State::Reasoning;
                    }
                    (State::Content, THINK_END) => self.push_content(&mut out, &before),
                    (state, tools_start) => {
                        if state == State::Reasoning {
                            self.push_reasoning(&mut out, &before);
                            self.end_reasoning();
                        } else {
                            self.push_content(&mut out, &before);
                        }
                        self.held_content_ws.clear();
                        out.normal_text.push_str(tools_start);
                        self.state = State::Tools;
                    }
                }
                self.buffer.drain(..after);
                continue;
            }
            let keep = if flush {
                0
            } else {
                held_tail(&self.buffer, markers)
            };
            let ready = self.buffer[..self.buffer.len() - keep].to_string();
            self.buffer.drain(..ready.len());
            match self.state {
                State::Reasoning => self.push_reasoning(&mut out, &ready),
                _ => self.push_content(&mut out, &ready),
            }
            if flush {
                out.normal_text
                    .push_str(&std::mem::take(&mut self.held_content_ws));
            }
            return out;
        }
    }
}

/// The first of `markers` in `text`: its offset and which.
fn earliest<'m>(text: &str, markers: &[&'m str]) -> Option<(usize, &'m str)> {
    markers
        .iter()
        .filter_map(|m| text.find(m).map(|at| (at, *m)))
        .min_by_key(|(at, _)| *at)
}

/// The length of `text`'s longest suffix that may be the start of a marker
/// (cut at character boundaries: the DSML markers are not ASCII).
fn held_tail(text: &str, markers: &[&str]) -> usize {
    text.char_indices()
        .map(|(at, _)| &text[at..])
        .find(|tail| {
            markers
                .iter()
                .any(|m| m.len() > tail.len() && m.starts_with(tail))
        })
        .map_or(0, str::len)
}

impl ReasoningParser for DeepseekV41Parser {
    fn detect_and_parse_reasoning(&mut self, text: &str) -> Result<ParserResult, ParseError> {
        self.buffer.push_str(text);
        let result = self.drain(true);
        self.reset();
        Ok(result)
    }

    fn parse_reasoning_streaming_incremental(
        &mut self,
        text: &str,
    ) -> Result<ParserResult, ParseError> {
        if self.state != State::Tools && self.buffer.len() + text.len() > MAX_BUFFER {
            return Err(ParseError::BufferOverflow(self.buffer.len() + text.len()));
        }
        self.buffer.push_str(text);
        Ok(self.drain(false))
    }

    fn reset(&mut self) {
        *self = Self::default();
    }

    fn model_type(&self) -> &str {
        super::DEEPSEEK_V41
    }

    fn is_in_reasoning(&self) -> bool {
        self.state == State::Reasoning
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CALLS: &str =
        "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";

    /// `pieces` streamed through one parser: content and reasoning.
    fn streamed(pieces: &[&str]) -> (String, String) {
        let mut parser = DeepseekV41Parser::default();
        let (mut normal, mut reasoning) = (String::new(), String::new());
        for piece in pieces {
            let r = parser.parse_reasoning_streaming_incremental(piece).unwrap();
            normal.push_str(&r.normal_text);
            reasoning.push_str(&r.reasoning_text);
        }
        (normal, reasoning)
    }

    fn one_shot(text: &str) -> (String, String) {
        let r = DeepseekV41Parser::default()
            .detect_and_parse_reasoning(text)
            .unwrap();
        (r.normal_text, r.reasoning_text)
    }

    /// Every split of `text` into a byte-wise chunk schedule of `size`.
    fn chunks(text: &str, size: usize) -> Vec<&str> {
        let mut out = Vec::new();
        let mut at = 0;
        while at < text.len() {
            let mut end = (at + size).min(text.len());
            while !text.is_char_boundary(end) {
                end += 1;
            }
            out.push(&text[at..end]);
            at = end;
        }
        out
    }

    #[test]
    fn the_prompts_opener_starts_reasoning_and_nothing_is_trimmed_between_chunks() {
        let reply = "Need the weather tool.</think>\n\nIt is sunny.";
        let expected = (
            "\n\nIt is sunny.".to_string(),
            "Need the weather tool.".to_string(),
        );
        assert_eq!(one_shot(&format!("{THINK_START}{reply}")), expected);
        for size in 1..=7 {
            let mut pieces = vec![THINK_START];
            pieces.extend(chunks(reply, size));
            assert_eq!(streamed(&pieces), expected, "chunk size {size}");
        }
    }

    #[test]
    fn without_the_opener_a_reply_is_content() {
        assert_eq!(one_shot("Hi there."), ("Hi there.".into(), String::new()));
        // A stray closer is dropped, as vLLM drops it.
        assert_eq!(
            one_shot("oops</think>visible"),
            ("oopsvisible".into(), String::new())
        );
        // The model's own opener starts reasoning.
        assert_eq!(
            one_shot("<think>plan</think>done"),
            ("done".into(), "plan".into())
        );
    }

    #[test]
    fn a_repeated_opener_is_dropped_and_trailing_reasoning_whitespace_held() {
        assert_eq!(
            one_shot("<think><think>思考中… 🤔 \n</think>ok"),
            ("ok".into(), "思考中… 🤔".into())
        );
        let (normal, reasoning) = streamed(&["<think>", "a ", "\n", "b \n", "</think>", "c"]);
        assert_eq!((normal.as_str(), reasoning.as_str()), ("c", "a \nb"));
    }

    #[test]
    fn the_tool_block_ends_reasoning_and_stays_for_the_tool_parser() {
        let reply = format!("{THINK_START}plan{CALLS}trailing");
        assert_eq!(
            one_shot(&reply),
            (format!("{CALLS}trailing"), "plan".into())
        );
        // Whitespace-only content before the block is dropped.
        let reply = format!("{THINK_START}plan</think>\n\n{CALLS}");
        assert_eq!(one_shot(&reply), (CALLS.to_string(), "plan".into()));
        for size in 1..=5 {
            assert_eq!(
                streamed(&chunks(&reply, size)),
                (CALLS.to_string(), "plan".into()),
                "chunk size {size}"
            );
        }
        // Content before it is kept as written.
        let reply = format!("Let me check.\n\n{CALLS}");
        assert_eq!(one_shot(&reply), (reply.clone(), String::new()));
        // V4's block name with V4.1's spacing.
        let v4_name = "<｜DSML｜ tool_calls>\n</｜DSML｜ tool_calls>";
        assert_eq!(
            one_shot(&format!("<think>p{v4_name}")),
            (v4_name.into(), "p".into())
        );
    }

    /// A call without its block starts the calls from content, as vLLM's
    /// `INVOKE_PREFIX` does, the whitespace before it dropped; in reasoning
    /// it is reasoning.
    #[test]
    fn a_call_without_its_block_ends_the_content_not_the_reasoning() {
        let call = "<｜DSML｜ invoke name=\"f\">\n</｜DSML｜ invoke>";
        let reply = format!("{THINK_START}plan</think>\n\n{call}");
        let expected = (call.to_string(), "plan".to_string());
        assert_eq!(one_shot(&reply), expected);
        for size in 1..=5 {
            assert_eq!(
                streamed(&chunks(&reply, size)),
                expected,
                "chunk size {size}"
            );
        }
        let reply = format!("{THINK_START}plan {call}");
        assert_eq!(one_shot(&reply), (String::new(), format!("plan {call}")));
    }
}
