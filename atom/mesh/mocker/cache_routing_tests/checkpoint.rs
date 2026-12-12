// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! A real checkpoint's tokenizer and chat encoder on virtual workers behind the real router:
//! DeepSeek-V4.1-Flash's, whose chats the router renders with the model's own encoder, not
//! with a template. The tests run where `ATOMESH_MOCKER_CHECKPOINT` names the directory of
//! the checkpoint's files and say so where it does not: CI has no checkpoint.

use std::{
    io::Write,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use bytes::Bytes;
use mesh::{
    config::PolicyConfig,
    routers::ingress::routing_tokens,
    tokenizer::{traits::Encoder, HuggingFaceTokenizer},
};
use serde_json::{json, Value};

use super::{pd::Pairs, Fleet};
use crate::{
    virtual_workers::{Backend, ModelTokenizer, RouterTokens},
    EngineConfig, KvEventConfig, MockCase,
};

/// Names the directory with the checkpoint's `tokenizer.json`, `config.json` and
/// `encoding/tests`.
const CHECKPOINT_ENV: &str = "ATOMESH_MOCKER_CHECKPOINT";
const MODEL: &str = "deepseek-ai/DeepSeek-V4.1-Flash";
const CHAT: &str = "/v1/chat/completions";
const BLOCK: usize = 16;

/// Writes past the test harness, which shows a passing test's output to no one.
fn say(line: &str) {
    let _ = writeln!(std::io::stderr(), "{line}");
}

/// The checkpoint's directory, or None, said aloud, where its files are not.
fn checkpoint(test: &str) -> Option<PathBuf> {
    let Some(path) = std::env::var_os(CHECKPOINT_ENV).map(PathBuf::from) else {
        say(&format!(
            "SKIPPED {test}: {CHECKPOINT_ENV} names no DeepSeek-V4.1 checkpoint directory"
        ));
        return None;
    };
    let needed = [
        "tokenizer.json",
        "config.json",
        "encoding/tests/test_input_1.json",
        "encoding/tests/test_output_1.txt",
    ];
    let missing: Vec<&str> = needed
        .into_iter()
        .filter(|file| !path.join(file).is_file())
        .collect();
    if missing.is_empty() {
        return Some(path);
    }
    say(&format!(
        "SKIPPED {test}: no DeepSeek-V4.1 checkpoint at {} (missing {missing:?}); name its \
         directory in {CHECKPOINT_ENV}",
        path.display()
    ));
    None
}

/// A chat fixture whose model is the checkpoint's served name.
fn case(fixture: &str) -> MockCase {
    let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures");
    let mut case = MockCase::from_fixture(fixtures.join(fixture)).unwrap();
    case.model = MODEL.into();
    case
}

/// A session: the requests a client sends as a chat grows, each the chat up to a message
/// it waits for an answer to, a user's or a tool's.
struct Session {
    name: &'static str,
    /// What every request carries beside its messages: the tools, the mode.
    fields: Value,
    messages: Vec<Value>,
    /// The checkpoint's rendering of the session's first messages, and what the prompt of
    /// a request ends with in it.
    golden: Option<(String, &'static str)>,
    /// The tokens at the end of a prompt that are not the start of the next question's:
    /// the opener of the reasoning the encoder drops from a finished answer.
    dropped: usize,
}

/// The checkpoint's own examples of chats, as sessions:
/// - an agent's, with tools: a system prompt, a question, an answer that reasons and calls
///   a tool, the tool's result, an answer that reasons; two more such exchanges follow;
/// - a chat without tools in chat mode, whose answers carry reasoning the mode drops;
/// - the same chat in thinking mode, the default.
fn sessions(checkpoint: &Path) -> Vec<Session> {
    let tests = checkpoint.join("encoding/tests");
    let read = |file: &str| std::fs::read_to_string(tests.join(file)).unwrap();
    let example: Value = serde_json::from_str(&read("test_input_1.json")).unwrap();
    let mut agent = example["messages"].as_array().unwrap().clone();
    // The example's call has no id, which the router's API asks for and the encoder
    // does not render; the tool's result names it.
    agent[2]["tool_calls"][0]["id"] = agent[3]["tool_call_id"].clone();
    let call = |id: &str, city: &str| {
        json!([{"id": id, "type": "function", "function": {"name": "get_weather",
            "arguments": json!({"location": city, "unit": "celsius"}).to_string()}}])
    };
    agent.extend([
        json!({"role": "user", "content": "And in Shanghai? Compare the two cities."}),
        json!({"role": "assistant", "content": "", "tool_calls": call("call_1", "Shanghai"),
            "reasoning_content": "Beijing is known. I need Shanghai's weather to compare."}),
        json!({"role": "tool", "tool_call_id": "call_1",
            "content": "{\"temperature\": 27, \"condition\": \"cloudy\", \"humidity\": 70}"}),
        json!({"role": "assistant", "reasoning_content": "Shanghai is warmer and more humid.",
            "content": "Shanghai is cloudy at 27°C, warmer and more humid than Beijing."}),
        json!({"role": "user", "content": "Which of the two would you visit this week?"}),
    ]);
    let mut chat: Vec<Value> = serde_json::from_str(&read("test_input_2.json")).unwrap();
    chat.push(json!({"role": "user", "content": "And of Italy?"}));
    vec![
        Session {
            name: "an agent's chat with tools",
            fields: json!({"tools": example["tools"]}),
            messages: agent,
            golden: Some((read("test_output_1.txt"), "<｜Assistant｜><think>")),
            dropped: 0,
        },
        Session {
            name: "a chat without tools, in chat mode",
            fields: json!({"chat_template_kwargs": {"thinking_mode": "chat"}}),
            messages: chat.clone(),
            golden: Some((read("test_output_2.txt"), "<｜Assistant｜></think>")),
            dropped: 0,
        },
        Session {
            name: "a chat without tools, in thinking mode",
            fields: json!({}),
            messages: chat,
            golden: None,
            dropped: 1,
        },
    ]
}

impl Session {
    /// The requests of the session, each with the role of its last message.
    fn requests(&self) -> Vec<(String, Value)> {
        let waits = |message: &&Value| matches!(message["role"].as_str(), Some("user" | "tool"));
        let ends = self.messages.iter().enumerate().filter(|(_, m)| waits(m));
        ends.map(|(last, message)| {
            let mut chat = self.fields.clone();
            chat["model"] = json!(MODEL);
            chat["max_tokens"] = json!(8);
            chat["messages"] = json!(self.messages[..=last]);
            (message["role"].as_str().unwrap().to_string(), chat)
        })
        .collect()
    }

    /// The checkpoint's own tokens of the first requests: its rendering of the example up
    /// to each place where the assistant goes on to answer, encoded with its tokenizer.
    fn golden(&self, checkpoint: &Path) -> Vec<Vec<u32>> {
        let Some((golden, answers)) = &self.golden else {
            return Vec::new();
        };
        let tokenizer = checkpoint.join("tokenizer.json");
        let tokenizer = HuggingFaceTokenizer::from_file(&tokenizer.to_string_lossy()).unwrap();
        let ends = golden
            .match_indices(answers)
            .map(|(at, _)| at + answers.len());
        ends.map(|end| {
            let encoded = tokenizer.encode(&golden[..end], true).unwrap();
            encoded.token_ids().to_vec()
        })
        .collect()
    }

    /// What the encoder lets a turn reuse of the turn before, checked on the router's
    /// tokens of the session's requests: the whole prompt of the turn before where the
    /// chat goes on within a tool loop, and where a new question follows a finished
    /// answer all of it but the tokens the encoder then renders otherwise. Returns the
    /// tokens each request shares with the one before.
    fn reuse(&self, roles: &[String], prompts: &[Vec<u32>]) -> Vec<usize> {
        let mut reuse = vec![0];
        for turn in 1..prompts.len() {
            let (before, now) = (&prompts[turn - 1], &prompts[turn]);
            let dropped = match roles[turn].as_str() {
                "tool" => 0,
                _ => self.dropped,
            };
            let alike = shared(before, now);
            assert_eq!(alike, before.len() - dropped, "{}, turn {turn}", self.name);
            reuse.push(alike);
        }
        reuse
    }
}

/// The tokens of `prompt` a unit holds that served the `earlier` prompts: the full blocks
/// of the longest start it shares with one of them, but never the block of its last token.
fn held(earlier: &[Vec<u32>], prompt: &[u32]) -> u64 {
    let reusable = prompt.len().saturating_sub(1) / BLOCK;
    let blocks = earlier.iter().map(|other| shared(other, prompt) / BLOCK);
    (blocks.max().unwrap_or(0).min(reusable) * BLOCK) as u64
}

/// The tokens two prompts start with alike.
fn shared(one: &[u32], other: &[u32]) -> usize {
    one.iter().zip(other).take_while(|(a, b)| a == b).count()
}

/// The router's tokens of a request, which must exist for a checkpoint it has an encoder for.
async fn routers_tokens(context: &mesh::app_context::AppContext, chat: &Value) -> Vec<u32> {
    let body = Bytes::from(chat.to_string());
    let tokens = routing_tokens(context, CHAT, body).await;
    tokens
        .unwrap()
        .expect("the router tokenizes the checkpoint's chats")
}

/// The router and the workers tokenize the checkpoint's chats alike, as the checkpoint's
/// own encoder does, and a unit reuses of every turn what the encoder lets it: behind
/// the HTTP router, placed by `agentic` on the units' KV events.
#[tokio::test]
async fn a_checkpoints_chats_are_tokenized_alike_by_the_router_and_the_workers() {
    let test = "a_checkpoints_chats_are_tokenized_alike_by_the_router_and_the_workers";
    let Some(checkpoint) = checkpoint(test) else {
        return;
    };
    let engine = EngineConfig {
        output_tokens: 8,
        tokenizer: Some(checkpoint.clone()),
        kv_events: Some(KvEventConfig::default()),
        ..Default::default()
    };
    let fleet = Fleet::serve(case("http_regular_chat.json"), 2, engine).await;
    fleet.router_tokenizes(MODEL).await;
    let mut served = vec![Vec::new(); 2];
    for session in sessions(&checkpoint) {
        let golden = session.golden(&checkpoint);
        assert_eq!(
            golden.len(),
            session.golden.iter().len() * 2,
            "{}",
            session.name
        );
        let (mut prompts, mut roles) = (Vec::new(), Vec::new());
        for (turn, (role, chat)) in session.requests().into_iter().enumerate() {
            let at = format!("{}, turn {turn}", session.name);
            let tokens = routers_tokens(&fleet.context, &chat).await;
            if let Some(golden) = golden.get(turn) {
                assert_eq!(&tokens, golden, "{at}: not the checkpoint's rendering");
            }
            let answered = fleet.send(CHAT, chat).await;
            assert_eq!(answered.prompt, tokens.len() as u64, "{at}");
            // The unit that holds the most of the prompt serves it, and reuses that.
            let most = served.iter().map(|unit| held(unit, &tokens)).max();
            let own = held(&served[answered.unit], &tokens);
            assert_eq!(
                (answered.cached, own),
                (most.unwrap(), most.unwrap()),
                "{at}"
            );
            served[answered.unit].push(tokens.clone());
            prompts.push(tokens);
            roles.push(role);
            fleet.indexed().await;
        }
        let reuse = session.reuse(&roles, &prompts);
        let sizes: Vec<usize> = prompts.iter().map(Vec::len).collect();
        say(&format!(
            "{test}: {}: prompt tokens {sizes:?}, shared with the turn before {reuse:?}",
            session.name
        ));
    }
    fleet.stop().await;
}

/// The same over vLLM pairs: the prefill server counts the tokens of its leg, and the decode
/// server those of its own, as the router counts the request's; the prefill unit reuses
/// what the encoder lets it.
#[tokio::test]
async fn a_checkpoints_chats_are_tokenized_alike_over_vllm_pairs() {
    let test = "a_checkpoints_chats_are_tokenized_alike_over_vllm_pairs";
    let Some(checkpoint) = checkpoint(test) else {
        return;
    };
    let policy = PolicyConfig::Agentic {
        request_token_equivalent: 512,
        eviction_interval_secs: 0,
        max_tree_size: 1 << 20,
    };
    let case = case("http_pd_chat.json");
    let pairs = Pairs::serve(Backend::Vllm, policy, true, case, checkpoint.clone()).await;
    let mut served = vec![Vec::new(); 2];
    for session in sessions(&checkpoint) {
        let golden = session.golden(&checkpoint);
        let (mut prompts, mut roles) = (Vec::new(), Vec::new());
        for (turn, (role, chat)) in session.requests().into_iter().enumerate() {
            let at = format!("{}, turn {turn}", session.name);
            let tokens = routers_tokens(&pairs.context, &chat).await;
            if let Some(golden) = golden.get(turn) {
                assert_eq!(&tokens, golden, "{at}: not the checkpoint's rendering");
            }
            let answered = pairs.send(session.name, chat).await;
            let counted = tokens.len() as u64;
            let legs = (answered.prefill_prompt, answered.prompt_tokens);
            assert_eq!(legs, (counted, counted), "{at}");
            // A vLLM decode engine reports all but the last token as cached.
            assert_eq!(answered.cached_tokens, counted - 1, "{at}");
            let most = served.iter().map(|unit| held(unit, &tokens)).max();
            let own = held(&served[answered.prefill], &tokens);
            let reused = (answered.prefill_held, own);
            assert_eq!(reused, (most.unwrap(), most.unwrap()), "{at}");
            served[answered.prefill].push(tokens.clone());
            prompts.push(tokens);
            roles.push(role);
            pairs.indexed().await;
        }
        session.reuse(&roles, &prompts);
    }
    pairs.stop().await;
}

/// The first requests of a worker do not wait for the tokenizer to load in the threads
/// that tokenize, which takes each more than a second for this one: it is loaded in every
/// thread when the worker starts.
#[tokio::test]
async fn a_worker_starts_with_the_checkpoints_tokenizer_loaded_in_every_thread() {
    let test = "a_worker_starts_with_the_checkpoints_tokenizer_loaded_in_every_thread";
    let Some(checkpoint) = checkpoint(test) else {
        return;
    };
    let named = ModelTokenizer {
        model: "a-model-of-its-own".into(),
        source: checkpoint.to_string_lossy().into(),
        chat_template: None,
    };
    let tokens = RouterTokens::shared(Some(named)).await.unwrap();
    let prompt = json!({"model": "a-model-of-its-own", "prompt": "the first request"});
    let encoded = |tokens: &Result<Option<Vec<u32>>, _>| {
        let tokens = tokens.as_ref().ok().and_then(Option::as_ref);
        tokens.is_some_and(|tokens| !tokens.is_empty())
    };
    // 64 requests at once, twice: the first take no longer than the next but for what a
    // busy host adds. Threads that had still to load would make the first wait for them.
    let mut took = Vec::new();
    for _ in 0..2 {
        let started = Instant::now();
        let all = (0..64).map(|_| tokens.of("/v1/completions", &prompt));
        let all = futures_util::future::join_all(all).await;
        took.push(started.elapsed());
        assert!(all.iter().all(encoded));
    }
    assert!(
        took[0] < took[1] * 5 + Duration::from_millis(500),
        "{took:?}"
    );
}
