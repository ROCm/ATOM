//! Reasoning parsers the `reasoning-parser` crate does not carry, registered
//! into its factory beside the crate's own.

mod kimi_k3;

use crate::reasoning_parser::{BaseReasoningParser, ParserConfig, ParserFactory};

/// The name prefix of a parser read from the marker an ATOM worker ends reasoning with.
const MARKERS: &str = "atom_markers:";

/// Add this crate's parsers to `factory`, by the names `--reasoning-parser`
/// takes.
pub fn register(factory: &ParserFactory) {
    factory
        .registry()
        .register_parser("kimi_k3", || Box::new(kimi_k3::KimiK3Parser::default()));
}

/// The name of the parser for a reasoning channel `<x>` opens and `end` (`</x>`)
/// closes, as ATOM's dialects delimit it; None for a closer of another shape.
pub fn marker_parser_name(end: &str) -> Option<String> {
    opener(end).map(|_| format!("{MARKERS}{end}"))
}

/// Registers the parser `name` stands for in `factory` when it is a marker parser
/// not registered yet; any other name is left to the factory.
pub fn register_marker_parser(factory: &ParserFactory, name: &str) {
    let registry = factory.registry();
    let Some(end) = name.strip_prefix(MARKERS) else {
        return;
    };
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
        Box::new(BaseReasoningParser::new(config).with_model_type(model_type.clone()))
    });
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
