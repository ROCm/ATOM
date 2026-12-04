// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors

//! A chat's logprobs as ATOM's Python server writes them (`logprobs.py`):
//! each visible field of the reply -- `content`, `reasoning_content` -- carries
//! the tokens its text came from, `{token, bytes, logprob, top_logprobs}`
//! with a token's own bytes (not its decoded text), special tokens left out,
//! and a token whose bytes no visible text holds (a reasoning marker, a tool
//! call) in neither.
//!
//! The Python server follows each byte of a reply through its parsers; the
//! mesh's parsers do not say where their text came from, so a field's text
//! claims the tokens it is found in, searching forward from where the last
//! claim ended. What a parser rewrites rather than passes on (a tool call's
//! arguments) claims nothing, as on the Python server.

use std::{
    collections::{HashMap, HashSet, VecDeque},
    sync::{Arc, OnceLock},
};

use serde_json::{json, Map, Value};

use crate::{
    protocols::common::ChatLogProbs, routers::token_handle::token_chunk::TokenLogprobs,
    tokenizer::traits::Tokenizer,
};

/// A token's bytes, as `TokenBytes` reads them off a byte-level vocabulary.
pub struct TokenBytes {
    tokenizer: Arc<dyn Tokenizer>,
    /// The ids `TokenBytes.special` leaves out of every field.
    special: Arc<HashSet<u32>>,
}

impl TokenBytes {
    pub(crate) fn new(tokenizer: Arc<dyn Tokenizer>, special: Arc<HashSet<u32>>) -> Self {
        Self { tokenizer, special }
    }

    /// The token's vocabulary entry with GPT-2's byte-to-unicode mapping
    /// undone; an entry that is not byte-level text is its UTF-8, and an id
    /// with no entry (a padded vocabulary's) has no bytes.
    fn raw(&self, id: u32) -> Vec<u8> {
        let Some(token) = self.tokenizer.id_to_token(id) else {
            return Vec::new();
        };
        let unicode_to_byte = unicode_to_byte();
        token
            .chars()
            .map(|c| unicode_to_byte.get(&c).copied())
            .collect::<Option<Vec<u8>>>()
            .unwrap_or_else(|| token.into_bytes())
    }

    /// `TokenBytes.candidate`.
    fn candidate(&self, id: u32, logprob: f32) -> (Map<String, Value>, Vec<u8>) {
        let raw = self.raw(id);
        let mut entry = Map::new();
        entry.insert("token".into(), json!(String::from_utf8_lossy(&raw)));
        entry.insert("bytes".into(), json!(raw));
        entry.insert("logprob".into(), json!(f64::from(logprob)));
        (entry, raw)
    }
}

/// GPT-2's `bytes_to_unicode`, inverted.
fn unicode_to_byte() -> &'static HashMap<char, u8> {
    static MAP: OnceLock<HashMap<char, u8>> = OnceLock::new();
    MAP.get_or_init(|| {
        let printable = |b: u8| matches!(b, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
        let mut shifted = 0u32;
        (0..=255u8)
            .map(|b| {
                let c = if printable(b) {
                    char::from(b)
                } else {
                    shifted += 1;
                    char::from_u32(255 + shifted).expect("a valid char")
                };
                (c, b)
            })
            .collect()
    })
}

/// A token's place in the reply's bytes, and its entry.
struct Record {
    start: usize,
    end: usize,
    entry: Value,
}

/// One choice's tokens, waiting for the text that claims them.
pub(crate) struct LogprobClaims {
    codec: Arc<TokenBytes>,
    /// The reply's bytes from `offset` on, special tokens left out.
    raw: Vec<u8>,
    offset: usize,
    records: VecDeque<Record>,
    /// Where the last claim ended: the bytes before it are spoken for.
    cursor: usize,
}

impl LogprobClaims {
    pub(crate) fn new(codec: Arc<TokenBytes>) -> Self {
        Self {
            codec,
            raw: Vec::new(),
            offset: 0,
            records: VecDeque::new(),
            cursor: 0,
        }
    }

    /// Take in a step's tokens.
    pub(crate) fn feed(&mut self, logprobs: &TokenLogprobs) {
        for item in &logprobs.items {
            if self.codec.special.contains(&item.token_id) {
                continue;
            }
            let (mut entry, raw) = self.codec.candidate(item.token_id, item.logprob);
            let top: Vec<Value> = item
                .top
                .iter()
                .map(|(id, logprob, _)| Value::Object(self.codec.candidate(*id, *logprob).0))
                .collect();
            entry.insert("top_logprobs".into(), Value::Array(top));
            let start = self.offset + self.raw.len();
            self.raw.extend_from_slice(&raw);
            self.records.push_back(Record {
                start,
                end: start + raw.len(),
                entry: Value::Object(entry),
            });
        }
    }

    /// The entries of the tokens `text` came from, as `_LogprobStore.within`
    /// hands them out: each once, a token straddling two fields to the first
    /// that claims it. Text not found in what is left claims nothing.
    pub(crate) fn claim(&mut self, text: &str) -> Vec<Value> {
        if text.is_empty() {
            return Vec::new();
        }
        let searched = &self.raw[self.cursor - self.offset..];
        let Some(at) = memchr::memmem::find(searched, text.as_bytes()) else {
            return Vec::new();
        };
        let start = self.cursor + at;
        let end = start + text.len();
        let mut claimed = Vec::new();
        while let Some(record) = self.records.front() {
            let zero_width = record.start == record.end;
            if record.start > end || (record.start == end && !zero_width) {
                break;
            }
            let record = self.records.pop_front().expect("a front record");
            // Passed over (a marker): no field holds it.
            if record.end > start || (zero_width && record.start >= start) {
                claimed.push(record.entry);
            }
        }
        self.cursor = end;
        // What lies before the claim is never searched again.
        let spent = self.records.front().map_or(end, |r| r.start.min(end));
        self.raw.drain(..spent - self.offset);
        self.offset = spent;
        claimed
    }

    /// The `logprobs` of a delta or message with these fields, as
    /// `claim_logprobs` writes them: one list per field present, reasoning
    /// claimed first.
    pub(crate) fn fields(
        &mut self,
        reasoning_content: Option<&str>,
        content: Option<&str>,
    ) -> Option<ChatLogProbs> {
        let mut fields = Map::new();
        if let Some(text) = reasoning_content {
            fields.insert("reasoning_content".into(), Value::from(self.claim(text)));
        }
        if let Some(text) = content {
            fields.insert("content".into(), Value::from(self.claim(text)));
        }
        (!fields.is_empty()).then(|| ChatLogProbs::Raw(Value::Object(fields)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        routers::{
            test_mocks::tokenizer::byte_level_tokenizer_dir,
            token_handle::token_chunk::TokenLogprob,
        },
        tokenizer::huggingface::HuggingFaceTokenizer,
    };

    #[test]
    fn each_field_claims_the_tokens_its_text_came_from() {
        let dir = byte_level_tokenizer_dir(&[], false, json!({}));
        let path = dir.path().join("tokenizer.json");
        let tokenizer: Arc<dyn Tokenizer> =
            Arc::new(HuggingFaceTokenizer::from_file(path.to_str().unwrap()).unwrap());
        // "</s>", the second token added after the 256 bytes, is special.
        let eos = 257;
        let codec = Arc::new(TokenBytes::new(tokenizer, Arc::new(HashSet::from([eos]))));
        let mut claims = LogprobClaims::new(codec);
        // "<t>ab</t> c" byte by byte, then the end of sequence; "é" is two.
        let reply: Vec<u32> = "<t>ab</t> cé".bytes().map(u32::from).chain([eos]).collect();
        claims.feed(&TokenLogprobs {
            items: reply
                .iter()
                .map(|&token_id| TokenLogprob {
                    token_id,
                    logprob: -0.25,
                    decoded_text: None,
                    top: vec![(u32::from(b'z'), -0.5, None)],
                })
                .collect(),
        });
        let tokens = |entries: &[Value]| -> Vec<String> {
            entries
                .iter()
                .map(|e| e["token"].as_str().unwrap().to_string())
                .collect()
        };
        let Some(ChatLogProbs::Raw(reasoning)) = claims.fields(Some("ab"), None) else {
            panic!("no reasoning logprobs");
        };
        let reasoning = reasoning["reasoning_content"].as_array().unwrap();
        assert_eq!(tokens(reasoning), ["a", "b"]);
        assert_eq!(reasoning[0]["bytes"], json!([b'a']));
        assert_eq!(reasoning[0]["top_logprobs"][0]["token"], "z");
        // The marker between is no field's; "é"'s two tokens are its bytes,
        // each written as the replacement its lone byte decodes to.
        let content = claims.claim(" cé");
        assert_eq!(tokens(&content), [" ", "c", "\u{fffd}", "\u{fffd}"]);
        assert_eq!(content[2]["bytes"], json!([0xC3]));
        // Nothing is left to claim; the end of sequence never was.
        assert!(claims.claim("c").is_empty());
    }
}
