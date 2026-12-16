//! A chat's stop strings read on its answer, as ATOM's OpenAI server reads them
//! (`ReasoningFilter` in `atom/entrypoints/openai/reasoning.py`): never in the reasoning,
//! never in a tool call, and cut off with all that follows. ATOM's engine matches stops as
//! token ids over the whole output, reasoning included, so where the router reads a worker's
//! reply as ATOM's servers do (`ReplyDialect::cut_at_stops` off) it takes the stops a decoded
//! answer can show off the request (`answer_side`) and reads them here.

use crate::{
    protocols::common::Tool,
    tokenizer::traits::Tokenizer,
    tool_parser::{
        registry::{check_tool_parser_availability, get_tool_parser},
        ParserFactory as ToolParserFactory,
    },
};

/// The stops of `stops` the answer's text can show, and those it cannot, which stay with the
/// engine: decoding skips special tokens, so a stop holding one never appears in the text
/// (as ATOM's `stops_on_the_answer` splits them).
pub(crate) fn answer_side(
    stops: &[String],
    tokenizer: &dyn Tokenizer,
) -> (Vec<String>, Vec<String>) {
    let skipped = |id: &u32| {
        let text = |skip| tokenizer.decode(&[*id], skip).unwrap_or_default();
        text(true).is_empty() && !text(false).is_empty()
    };
    let shows = |stop: &String| {
        let ids = tokenizer.encode(stop, false);
        ids.is_ok_and(|e| !e.token_ids().iter().any(skipped))
    };
    stops
        .iter()
        .filter(|stop| !stop.is_empty())
        .cloned()
        .partition(shows)
}

/// Where the answer's text ends for the stops: the openers of the tool parser that reads the
/// reply (`ToolParser::call_openers`), where the chat has tools and so runs it, as ATOM's chat
/// takes them from the parser it runs (`_tool_parser_for_request`). A parser naming none
/// keeps the stops with the engine (`prepare_chat_with`).
pub(crate) async fn tool_openers(
    tools: &Option<Vec<Tool>>,
    factory: Option<&ToolParserFactory>,
    configured: Option<&str>,
    model: &str,
) -> Vec<String> {
    match factory {
        Some(factory)
            if tools.is_some() && check_tool_parser_availability(factory, configured, model) =>
        {
            let parser = get_tool_parser(factory, configured, model);
            let openers = parser.lock().await.call_openers();
            openers
        }
        _ => Vec::new(),
    }
}

/// The answer's text through the stops (`ReasoningFilter._decide`): the stop that ends first
/// cuts it at its start, as a generation would have stopped there whatever the chunking. A
/// stop counts only if it ends before a tool call's opener begins, and none is read past one;
/// the last characters that could still begin a stop or an opener are held until they cannot.
///
/// What it lets out comes in two parts: the answer before any call, sent as it is, and the
/// text from a call's opener on, the tool parser's. Where no stop is read, or no opener is
/// known, it is all the latter, so the tool parser reads the reply as it would without stops.
#[derive(Debug, Default)]
pub(crate) struct AnswerStops {
    stops: Vec<String>,
    openers: Vec<String>,
    held: String,
    /// The stop that cut the answer.
    pub matched: Option<String>,
}

/// The answer sent as it is, and the text for the tool parser.
pub(crate) type Out = (String, String);

impl AnswerStops {
    /// `openers`: the tool parser's (`ToolParser::call_openers`), where the request has tools.
    pub(crate) fn new(stops: &[String], openers: Vec<String>) -> Self {
        Self {
            stops: stops.iter().filter(|s| !s.is_empty()).cloned().collect(),
            openers,
            ..Self::default()
        }
    }

    /// Still reads stops: some were asked for, no opener has come and none has cut.
    pub(crate) fn reads(&self) -> bool {
        !self.stops.is_empty() && self.matched.is_none()
    }

    /// What of `piece` can go out now.
    pub(crate) fn feed(&mut self, piece: &str) -> Out {
        if self.matched.is_some() {
            return Out::default();
        }
        if self.stops.is_empty() {
            return (String::new(), piece.to_string());
        }
        self.held.push_str(piece);
        self.decide(false)
    }

    /// The end of the answer, or of a part of it a reasoning block follows: what is held
    /// could begin no stop or opener any more.
    pub(crate) fn flush(&mut self) -> Out {
        if self.held.is_empty() {
            return Out::default();
        }
        self.decide(true)
    }

    /// One piece of the reply as the reasoning parser read it: its answer `normal`, whether
    /// it held reasoning, and whether it ends in reasoning. The answer precedes the reasoning
    /// a piece enters and follows the one it leaves, and no stop spans the reasoning. Also
    /// whether the reasoning came before any stop, and so goes out.
    pub(crate) fn read(&mut self, normal: &str, reasoned: bool, in_reasoning: bool) -> (Out, bool) {
        let mut out = Out::default();
        let mut add = |(answer, call): Out| {
            out.0 += &answer;
            out.1 += &call;
        };
        let kept = if in_reasoning {
            add(self.feed(normal));
            if reasoned {
                add(self.flush());
            }
            self.matched.is_none()
        } else {
            if reasoned {
                add(self.flush());
            }
            let kept = self.matched.is_none();
            add(self.feed(normal));
            kept
        };
        (out, kept)
    }

    fn decide(&mut self, last: bool) -> Out {
        let text = std::mem::take(&mut self.held);
        let call = (self.openers.iter())
            .filter_map(|opener| text.find(opener.as_str()))
            .min();
        let mut lim = call.unwrap_or(text.len());
        if call.is_none() && !last {
            lim -= opener_prefix_len(&text, &self.openers);
        }
        let first = (self.stops.iter())
            .filter_map(|stop| {
                text.find(stop.as_str())
                    .map(|at| (at + stop.len(), at, stop))
            })
            .filter(|(end, _, _)| *end <= lim)
            .min();
        if let Some((_, at, stop)) = first {
            self.matched = Some(stop.clone());
            return self.answer(&text[..at]);
        }
        if let Some(call) = call {
            self.stops.clear(); // the tool parser's from here
            return (text[..call].to_string(), text[call..].to_string());
        }
        if last {
            return self.answer(&text);
        }
        // The last characters that could begin a stop, the longest one's length less one.
        let longest = self
            .stops
            .iter()
            .map(|s| s.chars().count())
            .max()
            .unwrap_or(0);
        let keep = match longest.checked_sub(2) {
            None => lim,
            Some(back) => (text[..lim].char_indices().rev().nth(back)).map_or(0, |(at, _)| at),
        };
        self.held = text[keep..].to_string();
        self.answer(&text[..keep])
    }

    /// `text`, answer before any call: sent as it is where the openers tell a call apart.
    fn answer(&self, text: &str) -> Out {
        match self.openers.is_empty() {
            true => (String::new(), text.to_string()),
            false => (text.to_string(), String::new()),
        }
    }
}

/// The longest end of `text` that begins one of `openers` without being it.
fn opener_prefix_len(text: &str, openers: &[String]) -> usize {
    (text.char_indices().map(|(at, _)| &text[at..]))
        .find(|end| (openers.iter()).any(|o| o.len() > end.len() && o.starts_with(end)))
        .map_or(0, str::len)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(stops: &[&str], chunks: &[&str]) -> (String, Option<String>) {
        let stops: Vec<String> = stops.iter().map(|s| s.to_string()).collect();
        let mut cut = AnswerStops::new(&stops, Vec::new());
        let mut out: String = chunks.iter().map(|c| cut.feed(c).1).collect();
        out += &cut.flush().1;
        (out, cut.matched)
    }

    #[test]
    fn the_answer_is_cut_before_the_first_stop_whatever_the_chunking() {
        let text = "<block>no</block> tail";
        for size in [1, 2, 3, text.len()] {
            let chunks: Vec<String> = text
                .chars()
                .collect::<Vec<_>>()
                .chunks(size)
                .map(|c| c.iter().collect())
                .collect();
            let chunks: Vec<&str> = chunks.iter().map(String::as_str).collect();
            assert_eq!(
                read(&["</block>"], &chunks),
                ("<block>no".to_string(), Some("</block>".to_string()))
            );
        }
    }

    #[test]
    fn the_stop_that_ends_first_cuts() {
        for chunks in [&["x abcdef"][..], &["x abcd", "ef"], &["x ", "a", "bcdef"]] {
            assert_eq!(read(&["abcdef", "cd"], chunks).0, "x ab");
        }
    }

    #[test]
    fn an_answer_without_a_stop_goes_out_whole() {
        assert_eq!(
            read(&["</block>"], &["Hello ", "</bl", "o"]),
            ("Hello </blo".into(), None)
        );
        assert_eq!(read(&[""], &["any"]), ("any".into(), None));
        assert_eq!(
            read(&["é"], &["café", " au lait"]),
            ("caf".into(), Some("é".into()))
        );
    }

    #[test]
    fn a_stop_counts_only_before_a_tool_call() {
        let opened = |stops: &[&str], chunks: &[&str]| {
            let stops: Vec<String> = stops.iter().map(|s| s.to_string()).collect();
            let mut cut = AnswerStops::new(&stops, vec!["<tool_call>".to_string()]);
            let (mut answer, mut call) = (String::new(), String::new());
            let mut outs: Vec<Out> = chunks.iter().map(|c| cut.feed(c)).collect();
            outs.push(cut.flush());
            for out in outs {
                answer += &out.0;
                call += &out.1;
            }
            (answer, call, cut.matched)
        };
        let call = "<tool_call>{\"city\": \"Paris\"}</tool_call>";
        // Before the opener a stop cuts, the call with it, whatever the chunking.
        for chunks in [&["Look: END ", call][..], &[&format!("Look: END {call}")]] {
            let cut = ("Look: ".into(), String::new(), Some("END".into()));
            assert_eq!(opened(&["END"], chunks), cut);
        }
        // Past it none is read; one reaching into it is not either. The call from its
        // opener on is the tool parser's.
        let after = format!("{call} after");
        let whole = format!("Look: {after}");
        let split = [
            "Look: <tool",
            "_call>{\"city\": \"Paris\"}</tool_call> after",
        ];
        for stop in ["Paris", "after", ": <", "<"] {
            for chunks in [&split[..], &[&whole]] {
                let read = opened(&[stop], chunks);
                assert_eq!(
                    read,
                    ("Look: ".into(), after.clone(), None),
                    "{stop} {chunks:?}"
                );
            }
        }
        // A held opener's beginning that ends the answer is answer text.
        let cut = ("Done ".into(), String::new(), Some("<".into()));
        assert_eq!(opened(&["<"], &["Done <"]), cut);
    }

    #[test]
    fn a_stop_does_not_span_a_reasoning_block() {
        let stops = ["</block>".to_string(), "END".to_string()];
        let answer = |cut: &mut AnswerStops, normal, reasoned, in_reasoning| {
            let ((_, text), kept) = cut.read(normal, reasoned, in_reasoning);
            (text, kept)
        };
        // Answer, then a piece entering reasoning, then one leaving it: no stop spans it.
        let mut cut = AnswerStops::new(&stops, Vec::new());
        let mut text = answer(&mut cut, "a </bl", false, false).0;
        text += &answer(&mut cut, "", true, true).0;
        assert_eq!(text, "a </bl");
        text += &answer(&mut cut, "ock> b", true, false).0;
        text += &cut.flush().1;
        assert_eq!((text.as_str(), cut.matched), ("a </block> b", None));
        // One piece holding the answer and the reasoning it enters: the answer ends there.
        let mut cut = AnswerStops::new(&stops, Vec::new());
        assert_eq!(
            answer(&mut cut, "a </bl", true, true),
            ("a </bl".into(), true)
        );
        // A stop in the answer before the reasoning: the reasoning after it does not go out.
        let mut cut = AnswerStops::new(&stops, Vec::new());
        assert_eq!(
            answer(&mut cut, "a END b", true, true),
            ("a ".into(), false)
        );
        // A stop in the answer after the reasoning a piece leaves: the reasoning goes out.
        let mut cut = AnswerStops::new(&stops, Vec::new());
        assert_eq!(
            answer(&mut cut, "a END b", true, false),
            ("a ".into(), true)
        );
    }
}
