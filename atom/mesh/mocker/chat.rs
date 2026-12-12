// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! The chat form of a replay: a turn as a `/v1/chat/completions` request, which the
//! router renders and tokenizes itself, as it does for the clients of a deployment.
//!
//! A trace has token ids, a chat has text. Each id is sent as a word, `w<id>`, and the
//! workers and the router are given a tokenizer in which each such word is one token
//! ([`write_tokenizer`]): a message of n ids is n tokens, and two prompts share the
//! tokens the trace says they share. The conversation is the session's context: what
//! the client said as `user` messages, the answers as `assistant` messages.
//!
//! A chat's answer comes back as text of the worker's own, not as ids, so the session's
//! next prompt goes on with an answer the client makes up, of as many tokens as the turn
//! asked for: a unit reuses the prompt of the turn before, and computes the answer
//! again as part of the next prompt, as with a client that keeps its recorded answers.

use std::{
    fmt::Write as _,
    fs, io,
    path::{Path, PathBuf},
};

use serde_json::{json, Map, Value};

use crate::{
    replay::{Answer, RequestForm},
    trace::Context,
};

/// The words a chat template puts around the messages, which are tokens of their own.
const ROLES: [&str; 5] = ["<s>", "<unk>", "user", "assistant", "system"];

/// Writes, into `dir`, a tokenizer for traces of `vocab` token ids and returns the path
/// of its `tokenizer.json`: every `w<id>` is one token, and its chat template is a
/// message's role, its content, and `assistant` for the answer to come.
pub fn write_tokenizer(dir: &Path, vocab: u32) -> io::Result<PathBuf> {
    fs::create_dir_all(dir)?;
    let roles = ROLES.iter().map(|role| role.to_string());
    let words = roles.chain((0..vocab).map(|id| format!("w{id}")));
    let ids: Map<String, Value> = words
        .zip(0u32..)
        .map(|(word, id)| (word, json!(id)))
        .collect();
    let special = |id: usize| {
        json!({"id": id, "content": ROLES[id], "single_word": false, "lstrip": false,
            "rstrip": false, "normalized": false, "special": true})
    };
    let tokenizer = json!({"version": "1.0", "truncation": null, "padding": null,
        "added_tokens": [special(0), special(1)], "normalizer": null,
        "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null, "decoder": null,
        "model": {"type": "WordLevel", "vocab": ids, "unk_token": "<unk>"}});
    let template = "{% for message in messages %}{{ message['role'] }} \
                    {{ message['content'] }} {% endfor %}\
                    {% if add_generation_prompt %}assistant{% endif %}";
    let config = json!({"add_bos_token": true, "bos_token": "<s>", "chat_template": template});
    fs::write(dir.join("tokenizer.json"), tokenizer.to_string())?;
    fs::write(dir.join("tokenizer_config.json"), config.to_string())?;
    Ok(dir.join("tokenizer.json"))
}

/// The text of token ids: a word for each.
pub fn words(ids: &[u32]) -> String {
    let mut text = String::with_capacity(ids.len() * 7);
    for (index, id) in ids.iter().enumerate() {
        let space = if index > 0 { " " } else { "" };
        let _ = write!(text, "{space}w{id}");
    }
    text
}

/// OpenAI's `/v1/chat/completions` for `model`: the usage comes with the body, or with
/// the last event of a stream that is asked to include it.
pub struct Chat {
    pub model: String,
}

impl RequestForm for Chat {
    fn path(&self) -> &'static str {
        "/v1/chat/completions"
    }

    fn body(&self, context: &Context, output_tokens: usize, stream: bool) -> Vec<u8> {
        let message = |(answer, ids): &(bool, &[u32])| {
            let role = if *answer { "assistant" } else { "user" };
            json!({"role": role, "content": words(ids)})
        };
        let messages: Vec<Value> = context.messages().iter().map(message).collect();
        let mut body = json!({"model": self.model, "messages": messages,
            "max_tokens": output_tokens, "stream": stream});
        if stream {
            body["stream_options"] = json!({"include_usage": true});
        }
        serde_json::to_vec(&body).expect("a request is JSON")
    }

    fn answer(&self, parts: &[String]) -> Option<Answer> {
        let usage = |part: &String| {
            let part: Value = serde_json::from_str(part).ok()?;
            part.get("usage").filter(|usage| usage.is_object()).cloned()
        };
        let usage = parts.iter().rev().find_map(usage)?;
        Some(Answer {
            output_ids: None,
            prompt_tokens: usage["prompt_tokens"].as_u64(),
            cached_tokens: usage["prompt_tokens_details"]["cached_tokens"].as_u64(),
            output_tokens: usage["completion_tokens"].as_u64(),
        })
    }
}

#[cfg(test)]
mod tests {
    use std::{sync::Arc, time::Duration};

    use tokio::sync::mpsc;

    use super::*;
    use crate::{
        replay::{replay, Pace, Replay},
        trace::tests::small,
        EngineConfig, MockCase, VirtualWorker,
    };

    /// A chat's body is the conversation in words, and its answer the usage of the
    /// response, wherever a stream has it.
    #[test]
    fn a_chat_is_the_conversation_in_words() {
        let trace = small();
        let mut context = Context::default();
        context.prompt(&trace.sessions[0].turns[0], 1000);
        context.answered(&[900, 901]);
        context.prompt(&trace.sessions[0].turns[1], 1000);
        let chat = Chat { model: "m".into() };
        let body: Value = serde_json::from_slice(&chat.body(&context, 5, true)).unwrap();
        let expected = json!({"model": "m", "max_tokens": 5, "stream": true,
            "stream_options": {"include_usage": true}});
        for (key, value) in expected.as_object().unwrap() {
            assert_eq!(&body[key], value, "{key}");
        }
        let roles: Vec<&str> = body["messages"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["role"].as_str().unwrap())
            .collect();
        assert_eq!(roles, ["user", "assistant", "user"]);
        assert_eq!(body["messages"][1]["content"], "w900 w901");
        let first = body["messages"][0]["content"].as_str().unwrap();
        assert!(
            first.ends_with(" w1 w2") && first.split(' ').count() == 10,
            "{first}"
        );
        let plain: Value = serde_json::from_slice(&chat.body(&context, 5, false)).unwrap();
        assert_eq!(
            (plain.get("stream_options"), &plain["stream"]),
            (None, &json!(false))
        );

        let usage = r#"{"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":3,"prompt_tokens_details":{"cached_tokens":8}}}"#;
        let chunk = r#"{"object":"chat.completion.chunk","choices":[{"delta":{"content":"hi"}}]}"#;
        let answer = chat.answer(&[chunk.into(), usage.into()]).unwrap();
        let counts = (
            answer.prompt_tokens,
            answer.cached_tokens,
            answer.output_tokens,
        );
        assert_eq!(
            (answer.output_ids, counts),
            (None, (Some(10), Some(8), Some(3)))
        );
        assert_eq!(chat.answer(&[chunk.into()]), None);
    }

    /// A chat session against a worker in cache mode that has the tokenizer of the trace:
    /// each word is a token, a turn reuses the prompt of the turn before it, and what the
    /// client says the answers were is computed with the next prompt.
    #[tokio::test]
    async fn a_chat_session_reuses_the_prompt_of_the_turn_before() {
        let dir = std::env::temp_dir().join(format!("atomesh-chat-{}", std::process::id()));
        let tokenizer = write_tokenizer(&dir, 1000).unwrap();
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures");
        let case = MockCase::from_fixture(fixtures.join("http_regular_chat.json")).unwrap();
        let config = EngineConfig {
            block_tokens: 4,
            tokenizer: Some(tokenizer),
            ..Default::default()
        };
        let mut worker = VirtualWorker::new(case.clone()).with_engine(config);
        let url = worker.start().await.unwrap();
        let (sink, mut sent) = mpsc::unbounded_channel();
        let played = Replay {
            url,
            pace: Pace::Closed { lanes: 1 },
            speedup: 1.0,
            stream: true,
            duration: None,
            timeout: Duration::from_secs(30),
            block_tokens: None,
            repeat: false,
            start: None,
            seed: 0,
        };
        let chat = Chat { model: case.model };
        let summary = replay(Arc::new(small()), played, Box::new(chat), sink)
            .await
            .unwrap();
        assert_eq!(
            (summary.sent, summary.failed, summary.failure),
            (5, 0, None)
        );
        let mut rows = Vec::new();
        while let Some(request) = sent.recv().await {
            let row = request.row;
            assert!(row.ttft_ms.is_some() && row.e2e_ms.is_some());
            rows.push((
                row.request_id,
                row.prompt_tokens.unwrap(),
                row.cached_tokens.unwrap(),
                row.output_tokens.unwrap(),
            ));
        }
        // A prompt is `<s>`, each message's role and words, and `assistant`:
        // a.0: 1 + (1 + 10) + 1 = 13 tokens. a.1 adds the answer of 3 and 5 new words,
        // each after a role: 13 - 1 + (1 + 3) + (1 + 5) + 1 = 23, and reuses the 3 blocks
        // of 4 the first prompt filled. a-1.0 keeps 12 words of its parent's 20, an
        // answer cut to 2 among them, and adds 2: 1 + 11 + 3 + 3 + 1 = 19 tokens, 12 of
        // them the first prompt's. a.2 keeps the first prompt's words and adds 4 to them:
        // one message of 14 words, whose first 12 tokens the unit holds.
        let expected = [
            ("a.0", 13, 0, 3),
            ("a.1", 23, 12, 2),
            ("a-1.0", 19, 12, 2),
            ("a-1.1", 24, 16, 1),
            ("a.2", 17, 12, 1),
        ];
        let expected: Vec<_> = expected
            .iter()
            .map(|(id, prompt, cached, asked)| (id.to_string(), *prompt, *cached, *asked))
            .collect();
        assert_eq!(rows, expected);
        worker.stop().await;
    }
}
