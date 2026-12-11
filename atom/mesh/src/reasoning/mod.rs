//! Reasoning parsers the `reasoning-parser` crate does not carry, registered
//! into its factory beside the crate's own.

mod kimi_k3;

use crate::reasoning_parser::{
    BaseReasoningParser, ParseError, ParserConfig, ParserFactory, ParserResult, ReasoningParser,
};

/// The name prefix of a parser read from the marker an ATOM worker ends reasoning with.
const MARKERS: &str = "atom_markers:";
/// MiniMax-M3's reasoning parser: `<mm:think>` … `</mm:think>`, as vLLM's
/// `minimax_m3` reads it. The crate's `minimax` pattern (MiniMax-M2's `<think>`)
/// matches M3 model names first, so `model_reasoning_parser` picks this one.
pub const MINIMAX_M3: &str = "minimax_m3";
const MINIMAX_M3_END: &str = "</mm:think>";

/// Add this crate's parsers to `factory`, by the names `--reasoning-parser`
/// takes.
pub fn register(factory: &ParserFactory) {
    factory
        .registry()
        .register_parser("kimi_k3", || Box::new(kimi_k3::KimiK3Parser::default()));
    register_markers(factory, MINIMAX_M3, MINIMAX_M3_END);
}

/// The parser a model takes when none is configured, where the crate's model
/// patterns would pick the wrong one; None leaves it to the patterns.
pub fn model_reasoning_parser(model: &str) -> Option<&'static str> {
    let model = model.to_lowercase();
    (model.contains("minimax-m3") || model.contains("minimax_m3")).then_some(MINIMAX_M3)
}

/// The opener a prompt read with `parser` may end on where its worker lists none:
/// MiniMax-M3's thinking prompt ends on `<mm:think>`, and vLLM's `minimax_m3` then
/// reads the reply as reasoning from its start.
pub fn prompt_opener_of(parser: &str) -> Option<String> {
    (parser == MINIMAX_M3)
        .then(|| opener(MINIMAX_M3_END))
        .flatten()
}

/// The name of the parser for a reasoning channel `<x>` opens and `end` (`</x>`)
/// closes, as ATOM's dialects delimit it; None for a closer of another shape.
pub fn marker_parser_name(end: &str) -> Option<String> {
    opener(end).map(|_| format!("{MARKERS}{end}"))
}

/// Registers the parser `name` stands for in `factory` when it is a marker parser
/// not registered yet; any other name is left to the factory.
pub fn register_marker_parser(factory: &ParserFactory, name: &str) {
    if let Some(end) = name.strip_prefix(MARKERS) {
        register_markers(factory, name, end);
    }
}

/// Registers `name` as the marker parser of the channel `end` closes, unless
/// `name` is taken or `end` is not a plain `</x>`.
fn register_markers(factory: &ParserFactory, name: &str, end: &str) {
    let registry = factory.registry();
    let Some(start) = opener(end) else {
        return;
    };
    if registry.has_parser(name) {
        return;
    }
    let (end, model_type) = (end.to_string(), name.to_string());
    registry.register_parser(name, move || {
        let config = ParserConfig {
            think_start_token: start.clone(),
            think_end_token: end.clone(),
            stream_reasoning: true,
            max_buffer_size: 65536,
            initial_in_reasoning: false,
        };
        let base = BaseReasoningParser::new(config).with_model_type(model_type.clone());
        Box::new(MarkerParser::new(base, end.clone()))
    });
}

/// A `<x>` / `</x>` channel read as ATOM's `ReasoningFilter` reads it: a closer that starts
/// a reply read outside reasoning is the model declining to think (MiniMax-M3's no-thinking
/// turn), and is dropped, the rest all answer; anywhere else it is the model's own words.
struct MarkerParser {
    base: BaseReasoningParser,
    end: String,
    /// The reply's start while it may still be that closer; None once decided.
    opening: Option<String>,
    /// The reply declined to think: what follows is the answer, markers included.
    declined: bool,
}

impl MarkerParser {
    fn new(base: BaseReasoningParser, end: String) -> Self {
        Self {
            base,
            end,
            opening: Some(String::new()),
            declined: false,
        }
    }

    /// `text` past a declining closer; None while the reply's start is undecided.
    fn past_opening(&mut self, text: &str) -> Option<String> {
        let Some(held) = self.opening.as_mut() else {
            return Some(text.to_string());
        };
        held.push_str(text);
        if self.base.is_in_reasoning() {
            return self.opening.take();
        }
        if self.end.starts_with(held.as_str()) && *held != self.end {
            return None;
        }
        let held = self.opening.take()?;
        match held.strip_prefix(&self.end) {
            Some(answer) => {
                self.declined = true;
                Some(answer.to_string())
            }
            None => Some(held),
        }
    }
}

impl ReasoningParser for MarkerParser {
    /// A whole reply, its start at offset 0; stateless, as the base's, for pooled reuse.
    fn detect_and_parse_reasoning(&mut self, text: &str) -> Result<ParserResult, ParseError> {
        let declined = text.strip_prefix(&self.end);
        match declined.filter(|_| !self.base.is_in_reasoning()) {
            Some(answer) => Ok(ParserResult::normal(answer.to_string())),
            None => self.base.detect_and_parse_reasoning(text),
        }
    }

    fn parse_reasoning_streaming_incremental(
        &mut self,
        text: &str,
    ) -> Result<ParserResult, ParseError> {
        if self.declined {
            return Ok(ParserResult::normal(text.to_string()));
        }
        match self.past_opening(text) {
            Some(text) if self.declined => Ok(ParserResult::normal(text)),
            Some(text) => self.base.parse_reasoning_streaming_incremental(&text),
            None => Ok(ParserResult::default()),
        }
    }

    fn reset(&mut self) {
        self.base.reset();
        self.opening = Some(String::new());
        self.declined = false;
    }

    fn model_type(&self) -> &str {
        self.base.model_type()
    }

    fn is_in_reasoning(&self) -> bool {
        self.base.is_in_reasoning()
    }
}

/// `<x>` for the closer `</x>`.
fn opener(end: &str) -> Option<String> {
    let name = end.strip_prefix("</")?.strip_suffix('>')?;
    let plain = !name.is_empty() && !name.contains(['<', '>', '/']);
    plain.then(|| format!("<{name}>"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reasoning_parser::ReasoningParser;

    fn parser(end: &str) -> Box<dyn ReasoningParser> {
        let factory = ParserFactory::new();
        let name = marker_parser_name(end).unwrap();
        register_marker_parser(&factory, &name);
        factory.registry().create_parser(&name).unwrap()
    }

    #[test]
    fn a_closer_of_the_tag_shape_names_a_marker_parser() {
        assert_eq!(
            marker_parser_name("</mm:think>").as_deref(),
            Some("atom_markers:</mm:think>")
        );
        for end in ["<|close|>think<|sep|>", "</>", "</a/b>", "think"] {
            assert_eq!(marker_parser_name(end), None, "{end}");
        }
    }

    #[test]
    fn a_reply_splits_at_its_own_markers() {
        let mut p = parser("</mm:think>");
        let r = p
            .detect_and_parse_reasoning("<mm:think>17*23=391.</mm:think>391")
            .unwrap();
        assert_eq!(
            (r.reasoning_text.as_str(), r.normal_text.as_str()),
            ("17*23=391.", "391")
        );
        // A reply that opens no reasoning is all answer, as with thinking off.
        let mut p = parser("</mm:think>");
        let r = p.detect_and_parse_reasoning("391").unwrap();
        assert_eq!(
            (r.reasoning_text.as_str(), r.normal_text.as_str()),
            ("", "391")
        );
        // Another dialect's closer does not end this channel.
        let mut p = parser("</mm:think>");
        let r = p
            .detect_and_parse_reasoning("<mm:think>a</think>b")
            .unwrap();
        assert_eq!(
            (r.reasoning_text.as_str(), r.normal_text.as_str()),
            ("a</think>b", "")
        );
    }

    #[test]
    fn a_streamed_reply_splits_across_pieces() {
        // Each marker is one token of M3.1's tokenizer, so it arrives whole; a piece
        // that is a marker's prefix is held until the marker completes.
        for pieces in [
            ["<mm:think>", "17*23", "=391.", "</mm:think>", "391"],
            ["<mm:", "think>17*23", "=391.", "</mm:think>", "391"],
        ] {
            let mut p = parser("</mm:think>");
            let (mut reasoning, mut normal) = (String::new(), String::new());
            for piece in pieces {
                let r = p.parse_reasoning_streaming_incremental(piece).unwrap();
                reasoning.push_str(&r.reasoning_text);
                normal.push_str(&r.normal_text);
            }
            assert_eq!((reasoning.as_str(), normal.as_str()), ("17*23=391.", "391"));
        }
    }

    /// A no-thinking turn starts with the closer (MiniMax-M3's, or a `</think>` model's),
    /// which ATOM drops; further in, a closer outside reasoning is the model's own words.
    #[test]
    fn a_reply_starting_with_the_closer_declined_to_think() {
        for end in ["</mm:think>", "</think>"] {
            let r = parser(end).detect_and_parse_reasoning(&format!("{end}391"));
            let r = r.unwrap();
            let read = (r.reasoning_text.as_str(), r.normal_text.as_str());
            assert_eq!(read, ("", "391"), "{end}");
            let (head, tail) = end.split_at(3);
            for pieces in [[end, "391", ""], [head, tail, "391"]] {
                let mut p = parser(end);
                let mut normal = String::new();
                for piece in pieces {
                    let r = p.parse_reasoning_streaming_incremental(piece).unwrap();
                    assert_eq!(r.reasoning_text, "");
                    normal.push_str(&r.normal_text);
                }
                assert_eq!(normal, "391", "{pieces:?}");
            }
            let r = parser(end).detect_and_parse_reasoning(&format!("a{end}b"));
            assert_eq!(r.unwrap().normal_text, format!("a{end}b"));
            // Past a declined closer, markers are the answer's own words.
            let answer = format!("Use {}x{end} tags", opener(end).unwrap());
            let r = parser(end).detect_and_parse_reasoning(&format!("{end}{answer}"));
            let r = r.unwrap();
            let read = (r.reasoning_text.as_str(), r.normal_text.as_str());
            assert_eq!(read, ("", answer.as_str()), "{end}");
            let mut p = parser(end);
            let mut normal = String::new();
            for piece in [end, "Use ", &answer[4..]] {
                let r = p.parse_reasoning_streaming_incremental(piece).unwrap();
                assert_eq!(r.reasoning_text, "", "{end}");
                normal.push_str(&r.normal_text);
            }
            assert_eq!(normal, answer, "{end}");
        }
    }

    #[test]
    fn registering_twice_or_another_name_changes_nothing() {
        let factory = ParserFactory::new();
        let name = marker_parser_name("</mm:think>").unwrap();
        register_marker_parser(&factory, &name);
        register_marker_parser(&factory, &name);
        assert!(factory.registry().has_parser(&name));
        register_marker_parser(&factory, "atom_markers:think");
        assert!(!factory.registry().has_parser("atom_markers:think"));
        register_marker_parser(&factory, "no_such_parser");
        assert!(!factory.registry().has_parser("no_such_parser"));
    }
}
