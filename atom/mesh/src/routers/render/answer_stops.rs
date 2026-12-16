//! A chat's stop strings read on its answer, as ATOM's OpenAI server reads them
//! (`ReasoningFilter` in `atom/entrypoints/openai/reasoning.py`): never in the reasoning,
//! never in a tool call, and cut off with all that follows. ATOM's engine matches stops as
//! token ids over the whole output, reasoning included, so where the router reads a worker's
//! reply as ATOM's servers do (`ReplyDialect::cut_at_stops` off) it takes the stops a decoded
//! answer can show off the request (`answer_side`) and reads them here.

use crate::tokenizer::traits::Tokenizer;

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

/// The answer's text through the stops: the stop that ends first cuts it at its start, as a
/// generation would have stopped there whatever the chunking; the last characters that could
/// still begin one are held until they cannot.
#[derive(Debug, Default)]
pub(crate) struct AnswerStops {
    stops: Vec<String>,
    held: String,
    /// The stop that cut the answer.
    pub matched: Option<String>,
}

impl AnswerStops {
    pub(crate) fn new(stops: &[String]) -> Self {
        Self {
            stops: stops.iter().filter(|s| !s.is_empty()).cloned().collect(),
            ..Self::default()
        }
    }

    /// Reads stops at all: some were asked for and none has cut yet.
    pub(crate) fn active(&self) -> bool {
        !self.stops.is_empty() && self.matched.is_none()
    }

    /// No stop is read past here (a tool call has begun): what is held goes out.
    pub(crate) fn end(&mut self) -> String {
        self.stops.clear();
        std::mem::take(&mut self.held)
    }

    /// The text of `piece` that can go out now.
    pub(crate) fn feed(&mut self, piece: &str) -> String {
        if !self.active() {
            return if self.matched.is_some() {
                String::new()
            } else {
                piece.to_string()
            };
        }
        let text = std::mem::take(&mut self.held) + piece;
        let first = self
            .stops
            .iter()
            .filter_map(|stop| {
                text.find(stop.as_str())
                    .map(|at| (at + stop.len(), at, stop))
            })
            .min();
        if let Some((_, at, stop)) = first {
            self.matched = Some(stop.clone());
            return text[..at].to_string();
        }
        let longest = self
            .stops
            .iter()
            .map(|s| s.chars().count())
            .max()
            .unwrap_or(1);
        let keep = text
            .char_indices()
            .rev()
            .nth(longest.saturating_sub(2))
            .map_or(0, |(at, _)| at);
        let keep = if longest > 1 { keep } else { text.len() };
        self.held = text[keep..].to_string();
        text[..keep].to_string()
    }

    /// The end of the answer: what is held could begin no stop.
    pub(crate) fn flush(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(stops: &[&str], chunks: &[&str]) -> (String, Option<String>) {
        let stops: Vec<String> = stops.iter().map(|s| s.to_string()).collect();
        let mut cut = AnswerStops::new(&stops);
        let mut out: String = chunks.iter().map(|c| cut.feed(c)).collect();
        out += &cut.flush();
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
    fn after_the_end_no_stop_is_read() {
        let mut cut = AnswerStops::new(&["<".to_string()]);
        assert_eq!(cut.feed("a"), "a");
        assert_eq!(cut.end(), "");
        assert_eq!(cut.feed("<tool_call>"), "<tool_call>");
        assert_eq!(cut.matched, None);
    }
}
