// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! The tokens of the requests a virtual worker gets, as the router that sent them routes by
//! them. They come from the router's own code (`mesh::routers::ingress::routing_tokens`)
//! over an app context of the worker's side, in which the worker's tokenizer is registered
//! by the workflow the router registers it with. A chat is so rendered with the template,
//! and encoded with the tokenizer, of the router, and the blocks an engine hashes of it are
//! the blocks the router's index looks up.

use std::{
    collections::HashMap,
    path::Path,
    sync::{Arc, OnceLock, Weak},
    time::{Duration, Instant},
};

use bytes::Bytes;
use mesh::{
    app_context::AppContext,
    config::{PreparePoolConfig, RouterConfig},
    core::{prepare_pool::PreparePoolRuntime, steps::TokenizerConfigRequest, Job},
    routers::ingress::routing_tokens,
    tokenizer::TokenizerRegistry,
};
use serde_json::Value;
use tokio::sync::Mutex;

use crate::app_helpers::create_mocker_context;

/// The threads that tokenize the requests of a tokenizer's workers, at most: each loads a
/// copy of the tokenizer, and one tokenizes a prompt of 150,000 tokens in tens of
/// milliseconds.
const THREADS: usize = 16;

/// The tokenizer of a worker's model, as the router loads it for the worker.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ModelTokenizer {
    /// The model the requests name, which the router registers the tokenizer under.
    pub model: String,
    /// A `tokenizer.json` or the directory of one: what the worker names to the router, or
    /// the router's `--tokenizer-path`.
    pub source: String,
    /// The router's `--chat-template`; None for the template the tokenizer comes with.
    pub chat_template: Option<String>,
}

/// A request the router refuses: the status and the reason it answers its client with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refused {
    pub status: u16,
    pub reason: String,
}

/// The router's preparation of requests, on the side of the workers that name one tokenizer.
pub struct RouterTokens {
    app: Arc<AppContext>,
    /// The threads that tokenize.
    threads: usize,
    _prepare: PreparePoolRuntime,
}

impl RouterTokens {
    /// The preparation with `tokenizer`, which the workers of this process that name the
    /// same share; with none, only a request's own `input_ids` are its tokens.
    pub async fn shared(tokenizer: Option<ModelTokenizer>) -> Result<Arc<Self>, String> {
        type Loaded = HashMap<Option<ModelTokenizer>, Weak<RouterTokens>>;
        static LOADED: OnceLock<Mutex<Loaded>> = OnceLock::new();
        let mut loaded = LOADED.get_or_init(Default::default).lock().await;
        if let Some(tokens) = loaded.get(&tokenizer).and_then(Weak::upgrade) {
            return Ok(tokens);
        }
        let tokens = Arc::new(Self::load(tokenizer.as_ref()).await?);
        loaded.retain(|_, tokens| tokens.strong_count() > 0);
        loaded.insert(tokenizer, Arc::downgrade(&tokens));
        Ok(tokens)
    }

    async fn load(tokenizer: Option<&ModelTokenizer>) -> Result<Self, String> {
        // A worker tokenizes every request it gets, however long that takes: the router's
        // limits on a request's preparation are not an engine's.
        let threads = RouterConfig::default()
            .resolved_prepare_workers()
            .min(THREADS);
        let prepare_pool = PreparePoolConfig {
            workers: Some(threads),
            queue_capacity: Some(1 << 16),
            queue_timeout_ms: 600_000,
            prepare_timeout_ms: 600_000,
            max_tokenize_bytes: Some(1 << 40),
        };
        let config = RouterConfig {
            prepare_pool,
            ..Default::default()
        };
        let (app, prepare) = create_mocker_context(config).await;
        let tokens = Self {
            app,
            threads,
            _prepare: prepare,
        };
        if let Some(tokenizer) = tokenizer {
            register(&tokens.app, tokenizer).await?;
            tokens.warm(&tokenizer.model).await;
        }
        Ok(tokens)
    }

    /// Has every thread load its copy of the tokenizer of `model` now, which a thread
    /// does for the first prompt it encodes and which takes a second or more for a real
    /// tokenizer: the first requests of a worker are then not the ones that wait for it.
    /// A prompt to each thread at once keeps them all busy loading.
    async fn warm(&self, model: &str) {
        let prompt = serde_json::json!({"model": model, "prompt": "warm"});
        let all = (0..self.threads).map(|_| self.of("/v1/completions", &prompt));
        futures_util::future::join_all(all).await;
    }

    /// The tokens the router routes the request `body` of `path` by; None where it places
    /// the request by its text. A request the router refuses, as a body that is no request
    /// of the path's API or a chat that asks for no token, is refused as the router
    /// refuses it: it would not have come through one.
    pub async fn of(&self, path: &str, body: &Value) -> Result<Option<Vec<u32>>, Refused> {
        let body = Bytes::from(serde_json::to_vec(body).unwrap_or_default());
        self.of_bytes(path, body).await
    }

    /// As [`Self::of`], for a request's body as it is sent: a caller that has the body
    /// parsed need not keep that while the router's preparation has the request.
    pub async fn of_bytes(&self, path: &str, body: Bytes) -> Result<Option<Vec<u32>>, Refused> {
        let tokens = routing_tokens(&self.app, path, body).await;
        tokens.map_err(|error| Refused {
            status: error.status.as_u16(),
            reason: error.message,
        })
    }
}

/// Registers `tokenizer` in `app` as the router's worker registration does for a worker
/// that names it (`SubmitTokenizerJobStep`), and waits for the registration to end.
async fn register(app: &Arc<AppContext>, tokenizer: &ModelTokenizer) -> Result<(), String> {
    // The router would look for a source that is no file on the Hub; a virtual worker
    // loads nothing from there.
    if !Path::new(&tokenizer.source).exists() {
        return Err(format!("{tokenizer:?}: the source is no local file"));
    }
    let queue = app.worker_job_queue.get().ok_or("no job queue")?;
    let id = TokenizerRegistry::generate_id();
    let config = TokenizerConfigRequest {
        id: id.clone(),
        name: tokenizer.model.clone(),
        source: tokenizer.source.clone(),
        chat_template_path: tokenizer.chat_template.clone(),
        inline_chat_template: None,
        cache_config: app.router_config.tokenizer_cache.to_option(),
        fail_on_duplicate: false,
    };
    let job = Job::AddTokenizer {
        config: Box::new(config),
    };
    queue.submit(job).await?;
    let deadline = Instant::now() + Duration::from_secs(120);
    loop {
        if app
            .tokenizer_registry
            .get_by_name(&tokenizer.model)
            .is_some()
        {
            return Ok(());
        }
        // A job that ended well has no status left; one that failed says why.
        let failed = queue.get_status(&id).filter(|job| job.status == "failed");
        if let Some(failed) = failed {
            let reason = failed.message.unwrap_or_default();
            return Err(format!("{tokenizer:?} cannot be loaded: {reason}"));
        }
        if Instant::now() > deadline {
            return Err(format!("{tokenizer:?} was not loaded within 120 s"));
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::virtual_workers::engine::tests::word_tokenizer;

    fn tokenizer(name: &str) -> ModelTokenizer {
        ModelTokenizer {
            model: "m".into(),
            source: word_tokenizer(name).to_string_lossy().into(),
            chat_template: None,
        }
    }

    /// A chat is rendered with the tokenizer's template and encoded with its special
    /// tokens, a text is encoded with them, and `input_ids` are taken as sent: what the
    /// router does (`routing_tokens_are_the_ones_the_routers_place_a_request_by`).
    #[tokio::test]
    async fn a_requests_tokens_are_the_ones_the_router_routes_it_by() {
        let tokens = RouterTokens::shared(Some(tokenizer("tokens"))).await;
        let tokens = tokens.unwrap();
        let chat = json!({"model": "m", "messages": [
            {"role": "user", "content": "a b"}, {"role": "assistant", "content": "c"},
            {"role": "user", "content": "i"}]});
        // `<s>`, then each message's role and words, then the role to answer in.
        let rendered = vec![0, 11, 2, 3, 12, 4, 11, 10, 12];
        for (path, body, want) in [
            ("/v1/chat/completions", chat.clone(), Some(rendered)),
            (
                "/v1/completions",
                json!({"model": "m", "prompt": "a b i"}),
                Some(vec![0, 2, 3, 10]),
            ),
            (
                "/generate",
                json!({"model": "m", "text": "i a"}),
                Some(vec![0, 10, 2]),
            ),
            (
                "/generate",
                json!({"input_ids": [7, 8, 9]}),
                Some(vec![7, 8, 9]),
            ),
            // Another model's requests have no tokens here.
            (
                "/v1/completions",
                json!({"model": "other", "prompt": "a"}),
                None,
            ),
        ] {
            assert_eq!(tokens.of(path, &body).await, Ok(want), "{path} {body}");
        }
        // Without a tokenizer only `input_ids` are tokens.
        let none = RouterTokens::shared(None).await.unwrap();
        let ids = json!({"input_ids": [7, 8, 9]});
        assert_eq!(none.of("/generate", &ids).await, Ok(Some(vec![7, 8, 9])));
        assert_eq!(none.of("/v1/chat/completions", &chat).await, Ok(None));
    }

    /// What the router refuses has no tokens, with or without a tokenizer: a body that is
    /// no chat, and a chat that asks for no token, which the router's chat API does not
    /// allow (`max_tokens` and `max_completion_tokens` are 1 at least).
    #[tokio::test]
    async fn a_request_the_router_refuses_is_refused_with_its_reason() {
        let with = RouterTokens::shared(Some(tokenizer("refused"))).await;
        let without = RouterTokens::shared(None).await;
        let message = json!([{"role": "user", "content": "a b"}]);
        for tokens in [with.unwrap(), without.unwrap()] {
            for (body, reason) in [
                (json!({"model": "m"}), "messages"),
                (
                    json!({"model": "m", "messages": message, "max_tokens": 0}),
                    "tokens",
                ),
                (
                    json!({"model": "m", "messages": message, "max_completion_tokens": 0}),
                    "max_completion_tokens",
                ),
            ] {
                let refused = tokens.of("/v1/chat/completions", &body).await;
                let refused = refused.expect_err(&body.to_string());
                assert_eq!(refused.status, 400, "{body}");
                assert!(refused.reason.contains(reason), "{body}: {refused:?}");
            }
            // An SGLang `/generate` may ask for none.
            let none = json!({"input_ids": [7], "sampling_params": {"max_new_tokens": 0}});
            assert_eq!(tokens.of("/generate", &none).await, Ok(Some(vec![7])));
        }
    }

    /// A chat template file, the router's `--chat-template`, renders the chats in place of
    /// the tokenizer's own template.
    #[tokio::test]
    async fn a_chat_template_file_takes_the_place_of_the_tokenizers() {
        let own = tokenizer("template");
        let file = Path::new(&own.source).with_file_name("content_only.jinja");
        let template = "{% for message in messages %}{{ message['content'] }} {% endfor %}";
        std::fs::write(&file, template).unwrap();
        let other = ModelTokenizer {
            chat_template: Some(file.to_string_lossy().into()),
            ..own.clone()
        };
        let chat = json!({"model": "m", "messages": [{"role": "user", "content": "a b"}]});
        for (named, want) in [(own, vec![0, 11, 2, 3, 12]), (other, vec![0, 2, 3])] {
            let tokens = RouterTokens::shared(Some(named)).await.unwrap();
            let rendered = tokens.of("/v1/chat/completions", &chat).await;
            assert_eq!(rendered, Ok(Some(want)));
        }
    }

    /// Workers that name the same tokenizer share its preparation.
    #[tokio::test]
    async fn workers_of_one_tokenizer_share_its_preparation() {
        let named = tokenizer("shared");
        let one = RouterTokens::shared(Some(named.clone())).await.unwrap();
        let other = RouterTokens::shared(Some(named.clone())).await.unwrap();
        assert!(Arc::ptr_eq(&one, &other));
        let another = ModelTokenizer {
            model: "n".into(),
            ..named
        };
        let another = RouterTokens::shared(Some(another)).await.unwrap();
        assert!(!Arc::ptr_eq(&one, &another));
    }

    /// A tokenizer that is no local file, or that the router's registration cannot load,
    /// is an error that names it.
    #[tokio::test]
    async fn a_tokenizer_that_cannot_be_loaded_is_refused() {
        let broken = word_tokenizer("broken");
        std::fs::write(&broken, "{").unwrap();
        for (source, reason) in [
            ("/nonexistent/tokenizer.json".to_string(), "no local file"),
            (broken.to_string_lossy().into(), "cannot be loaded"),
        ] {
            let named = ModelTokenizer {
                model: "m".into(),
                source: source.clone(),
                chat_template: None,
            };
            let refused = RouterTokens::shared(Some(named)).await.err().unwrap();
            assert!(
                refused.contains(&source) && refused.contains(reason),
                "{refused}"
            );
        }
    }
}
