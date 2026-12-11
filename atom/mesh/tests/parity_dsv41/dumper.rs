//! DeepSeek-V4.1 parity dumper: what the gRPC router renders, tokenizes
//! and parses for a corpus of chats, to be compared with vLLM's own render /
//! derender of the same chats (`scripts/parity_dsv41`).
//!
//! Compiled into the crate as a test-only child of `chat_render` (so it can
//! read the router's resolved template kwargs) and run with
//!
//! ```text
//! PARITY_CORPUS=corpus.json PARITY_OUT=atomesh.json PARITY_MODEL_DIR=<ckpt> \
//!   cargo test --lib parity_dsv41 -- --ignored --nocapture
//! ```
//!
//! It drives the gRPC router's own path, not a re-implementation of it:
//! - ingress: `ParsedInference::parse` (as `routers::ingress` parses a body);
//! - render + tokenize: `prepare::sent_chat_body` + `prepare::prepare_chat_with`,
//!   as `grpc::pipeline::execute_chat_with` calls it, with the model profile a
//!   `vllm serve --grpc` worker registers (`ModelProfile::of`; a parser config
//!   may name the ATOM bridge's profile or none instead);
//! - parse: `render::chat_aggregator::process_typed` (non-streaming) and
//!   `render::chat_streaming::process` (SSE), fed the engine's output ids as
//!   `TokenChunk`s, as the gRPC engine hands them over.
//!
//! The tokenizer loads as `tokenizer_registration` loads it
//! (`create_tokenizer_async_with_chat_template`, no cache); every render case
//! is also encoded with fastokens (`with_fastokens` under `--fastokens-models
//! '*' --fastokens-strict`, i.e. `token_ids_fastokens`), and
//! its `ChatControls` come from `config.json`'s `model_type` the way
//! `tokenizer_registration::controls_of` finds them.

use std::{collections::BTreeMap, sync::Arc};

use serde_json::{json, Map, Value};

use super::ChatControls;
use crate::{
    app_context::{AppContext, AppContextBuilder},
    config::RouterConfig,
    core::{model_profile::ModelProfile, BasicWorkerBuilder, ConnectionMode, RuntimeType},
    reasoning_parser::ParserFactory as ReasoningParserFactory,
    routers::{
        prepare::{
            fast_tokenizer::with_fastokens, inference::ParsedInference, prepare_chat_with,
            sent_chat_body,
        },
        render::{chat_aggregator, chat_streaming},
        test_mocks::{
            registries::{policy_registry, worker_registry},
            storage::{conversation_item_storage, conversation_storage, response_storage},
        },
        token_handle::{
            test_support::synthetic_single_stream,
            token_chunk::{FinishReason, TokenChunk, Usage, WorkerMeta},
        },
    },
    tokenizer::{factory, registry::TokenizerRegistry, traits::Tokenizer},
    tool_parser::ParserFactory as ToolParserFactory,
};

/// Whose reading the router applies: the profile of `vllm serve --grpc` workers
/// (`Vllm`), the ATOM bridge's (`Atom`), or none (`Router`, gRPC to other backends).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Reading {
    Vllm,
    Atom,
    Router,
}

/// The profile `reading` registers for `model`.
fn register_profile(app: &AppContext, model: &str, reading: Reading) {
    let profile = match reading {
        Reading::Router => return,
        Reading::Atom => ModelProfile::bridge(app, Vec::new()),
        Reading::Vllm => {
            let worker = BasicWorkerBuilder::new("grpc://vllm:1")
                .model_id(model)
                .runtime_type(RuntimeType::Vllm)
                .connection_mode(ConnectionMode::Grpc { port: None })
                .build();
            ModelProfile::of(&worker, None)
                .expect("profile")
                .expect("a vLLM gRPC worker has one")
        }
    };
    app.model_profiles.insert(model, profile);
}

/// One router configuration the parse cases run under.
struct ParserConfig {
    name: String,
    reasoning_parser: Option<String>,
    tool_call_parser: Option<String>,
    /// How the router reads the chat: `vllm` (gRPC, `--backend vllm`),
    /// `atom` (the ATOM bridge) or `router` (gRPC to other backends).
    reading: Reading,
}

fn app_with(registry: Arc<TokenizerRegistry>, cfg: &ParserConfig) -> Arc<AppContext> {
    let config = RouterConfig {
        reasoning_parser: cfg.reasoning_parser.clone(),
        tool_call_parser: cfg.tool_call_parser.clone(),
        ..RouterConfig::default()
    };
    // As `AppContextBuilder::with_reasoning_parser_factory` /
    // `with_tool_parser_factory` build them for gRPC mode.
    let reasoning = ReasoningParserFactory::new();
    crate::reasoning::register(&reasoning);
    let ctx = AppContextBuilder::new()
        .prepare_pool(crate::core::prepare_pool::PrepareHandle::closed())
        .client(reqwest::Client::new())
        .router_config(config)
        .tokenizer_registry(registry)
        .reasoning_parser_factory(Some(reasoning))
        .tool_parser_factory(Some(ToolParserFactory::new()))
        .worker_registry(worker_registry(Vec::new()))
        .policy_registry(policy_registry())
        .response_storage(response_storage())
        .conversation_storage(conversation_storage())
        .conversation_item_storage(conversation_item_storage())
        .worker_job_queue(Arc::new(std::sync::OnceLock::new()))
        .workflow_engines(Arc::new(std::sync::OnceLock::new()))
        .build()
        .expect("AppContext builds");
    Arc::new(ctx)
}

async fn response_text(resp: axum::response::Response) -> (u16, String) {
    let status = resp.status().as_u16();
    let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap_or_default();
    (status, String::from_utf8_lossy(&body).into_owned())
}

/// The prepared chat, or where and why the router refused it.
#[allow(clippy::large_enum_variant)]
enum Prepared {
    Ok {
        payload: crate::routers::prepare::generation_payload::GenerationPayload,
        ctx: crate::routers::prepare::response_context::ResponseContext,
        kwargs: Value,
    },
    Err(Value),
}

async fn prepare(app: &Arc<AppContext>, model: &str, body: &Value, reading: Reading) -> Prepared {
    let bytes = serde_json::to_vec(body).unwrap();
    let parsed = match ParsedInference::parse("/v1/chat/completions", &bytes) {
        Ok(p) => p,
        Err(e) => return Prepared::Err(json!({"stage": "ingress", "error": e})),
    };
    let Some(chat) = parsed.chat().cloned() else {
        return Prepared::Err(json!({"stage": "ingress", "error": "not a chat"}));
    };
    let sent = match sent_chat_body(&bytes, Some(model), app) {
        Ok(s) => s,
        Err(resp) => {
            let (status, text) = response_text(resp).await;
            return Prepared::Err(json!({"stage": "sent_body", "status": status, "error": text}));
        }
    };
    // The kwargs the router renders with (`ChatControls::kwargs`).
    let kwargs = match (app.chat_controls_of(model), sent.as_deref(), reading) {
        (Some(ChatControls::DeepseekV41), Some(sent), Reading::Vllm) => {
            match super::VllmV41Controls::of(sent) {
                Ok(c) => json!({
                    "thinking": c.thinking,
                    "reasoning_effort": c.reasoning_effort,
                    "drop_thinking": c.drop_thinking,
                    "add_generation_prompt": c.add_generation_prompt,
                    "continue_final_message": c.continue_final_message,
                }),
                Err(e) => json!({"_error": e}),
            }
        }
        (Some(controls), Some(sent), _) => match controls.kwargs(&chat, sent) {
            Ok(k) => Value::Object(k),
            Err(e) => json!({"_error": e}),
        },
        _ => Value::Null,
    };
    match prepare_chat_with(
        Arc::new(chat),
        None,
        Some(model.to_string()),
        app,
        sent.as_deref(),
    ) {
        Ok((payload, ctx)) => Prepared::Ok {
            payload,
            ctx,
            kwargs,
        },
        Err(resp) => {
            let (status, text) = response_text(resp).await;
            Prepared::Err(json!({"stage": "prepare", "status": status, "error": text}))
        }
    }
}

fn complete(ids: &[u32], finish: &str) -> TokenChunk {
    TokenChunk::Complete {
        token_ids: ids.to_vec(),
        finish_reason: match finish {
            "length" => FinishReason::Length,
            _ => FinishReason::Stop,
        },
        matched_stop: None,
        usage: Usage {
            prompt_tokens: 0,
            completion_tokens: ids.len() as u32,
            total_tokens: ids.len() as u32,
        },
        logprobs: None,
        input_logprobs: None,
        meta: WorkerMeta {
            request_id: "parity".into(),
            ..Default::default()
        },
    }
}

/// The SSE body's chunks folded into one message, as a client assembles them.
fn assemble_sse(body: &str) -> Value {
    let (mut content, mut reasoning) = (String::new(), String::new());
    let (mut saw_content, mut saw_reasoning) = (false, false);
    let mut calls: BTreeMap<u64, Map<String, Value>> = BTreeMap::new();
    let mut finish = Value::Null;
    let mut errors = Vec::new();
    let mut n_chunks = 0;
    for line in body.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            continue;
        }
        let Ok(chunk) = serde_json::from_str::<Value>(data) else {
            errors.push(data.to_string());
            continue;
        };
        if chunk.get("error").is_some() {
            errors.push(chunk["error"].to_string());
            continue;
        }
        n_chunks += 1;
        for choice in chunk["choices"].as_array().into_iter().flatten() {
            let delta = &choice["delta"];
            if let Some(c) = delta["content"].as_str() {
                saw_content = true;
                content.push_str(c);
            }
            if let Some(r) = delta["reasoning_content"].as_str() {
                saw_reasoning = true;
                reasoning.push_str(r);
            }
            for tc in delta["tool_calls"].as_array().into_iter().flatten() {
                let index = tc["index"].as_u64().unwrap_or(0);
                let entry = calls.entry(index).or_default();
                if let Some(id) = tc["id"].as_str() {
                    entry.insert("id".into(), json!(id));
                }
                if let Some(name) = tc["function"]["name"].as_str() {
                    let prev = entry.get("name").and_then(Value::as_str).unwrap_or("");
                    entry.insert("name".into(), json!(format!("{prev}{name}")));
                }
                if let Some(args) = tc["function"]["arguments"].as_str() {
                    let prev = entry.get("arguments").and_then(Value::as_str).unwrap_or("");
                    entry.insert("arguments".into(), json!(format!("{prev}{args}")));
                }
            }
            if !choice["finish_reason"].is_null() {
                finish = choice["finish_reason"].clone();
            }
        }
    }
    let tool_calls: Vec<Value> = calls
        .into_iter()
        .map(|(index, mut entry)| {
            entry.insert("index".into(), json!(index));
            Value::Object(entry)
        })
        .collect();
    json!({
        "content": if saw_content { json!(content) } else { Value::Null },
        "reasoning_content": if saw_reasoning { json!(reasoning) } else { Value::Null },
        "tool_calls": tool_calls,
        "finish_reason": finish,
        "n_chunks": n_chunks,
        "errors": errors,
    })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "parity dumper: run by scripts/parity_dsv41/run.sh"]
async fn parity_dsv41_dump() {
    let corpus_path = std::env::var("PARITY_CORPUS").expect("PARITY_CORPUS");
    let out_path = std::env::var("PARITY_OUT").expect("PARITY_OUT");
    let model_dir = std::env::var("PARITY_MODEL_DIR").expect("PARITY_MODEL_DIR");
    let corpus: Value = serde_json::from_slice(&std::fs::read(&corpus_path).unwrap()).unwrap();
    let model = corpus["model"].as_str().unwrap().to_string();

    // The tokenizer, as `tokenizer_registration` loads it.
    let tokenizer: Arc<dyn Tokenizer> =
        factory::create_tokenizer_async_with_chat_template(&model_dir, None)
            .await
            .expect("tokenizer loads");
    let registry = Arc::new(TokenizerRegistry::new());
    let id = TokenizerRegistry::generate_id();
    {
        let tokenizer = tokenizer.clone();
        registry
            .load(&id, &model, &model_dir, || async move { Ok(tokenizer) })
            .await
            .expect("registers");
    }
    let config: Value = serde_json::from_slice(
        &std::fs::read(std::path::Path::new(&model_dir).join("config.json")).unwrap(),
    )
    .unwrap();
    let model_type = config["model_type"].as_str().unwrap_or("").to_string();
    let controls = ChatControls::of_model_type(&model_type);

    let configs: Vec<ParserConfig> = corpus["parser_configs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| ParserConfig {
            name: c["name"].as_str().unwrap().to_string(),
            reasoning_parser: c["reasoning_parser"].as_str().map(str::to_string),
            tool_call_parser: c["tool_call_parser"].as_str().map(str::to_string),
            reading: match c["reading"].as_str().unwrap_or("vllm") {
                "atom" => Reading::Atom,
                "router" => Reading::Router,
                _ => Reading::Vllm,
            },
        })
        .collect();
    let apps: Vec<Arc<AppContext>> = configs
        .iter()
        .map(|cfg| {
            let app = app_with(registry.clone(), cfg);
            if let Some(controls) = controls {
                app.chat_controls.write().insert(id.clone(), controls);
            }
            register_profile(&app, &model, cfg.reading);
            app
        })
        .collect();

    // The same tokenizer encoding with fastokens, as `--fastokens-models '*'
    // --fastokens-strict` registers it (refused unless fastokens encodes the
    // probe texts as HuggingFace does).
    let fastokens = crate::config::FastokensConfig {
        models: vec!["*".to_string()],
        strict: true,
        ..Default::default()
    };
    let fast = with_fastokens(tokenizer.clone(), &model, &model_dir, &fastokens)
        .await
        .expect("fastokens encodes the DeepSeek-V4.1 tokenizer's prompts");
    let fast_registry = Arc::new(TokenizerRegistry::new());
    let fast_id = TokenizerRegistry::generate_id();
    fast_registry
        .load(&fast_id, &model, &model_dir, || async move { Ok(fast) })
        .await
        .expect("registers");
    let fast_app = app_with(fast_registry, &configs[0]);
    if let Some(controls) = controls {
        fast_app.chat_controls.write().insert(fast_id, controls);
    }
    register_profile(&fast_app, &model, configs[0].reading);

    // Render: the first configuration's reading (parsers do not affect the prompt).
    let render_reading = configs[0].reading;
    let mut render_out = Map::new();
    for case in corpus["render_cases"].as_array().unwrap() {
        let case_id = case["id"].as_str().unwrap();
        let fast_ids = match prepare(&fast_app, &model, &case["request"], render_reading).await {
            Prepared::Ok { payload, .. } => json!(payload.token_ids),
            Prepared::Err(err) => json!({"error": err}),
        };
        let entry = match prepare(&apps[0], &model, &case["request"], render_reading).await {
            Prepared::Ok {
                payload,
                ctx,
                kwargs,
            } => json!({
                "ok": true,
                "token_ids": payload.token_ids,
                "token_ids_fastokens": fast_ids,
                "prompt_opener": ctx.prompt_opener,
                "prompt": ctx.original_text,
                "kwargs": kwargs,
                "tool_constraints": payload.tool_constraints,
                "skip_special_tokens": payload.stop.skip_special_tokens,
                "prompt_opener_if_read": crate::routers::prepare::response_context::prompt_opener(
                    ctx.original_text.as_deref().unwrap_or(""),
                    &[crate::routers::prepare::response_context::THINK_OPEN.to_string()],
                ),
            }),
            Prepared::Err(err) => json!({"ok": false, "error": err}),
        };
        render_out.insert(case_id.to_string(), entry);
    }

    // Parse: every configuration, non-streaming and per chunk schedule.
    let mut parse_out = Map::new();
    for (cfg, app) in configs.iter().zip(&apps) {
        let mut per_cfg = Map::new();
        for case in corpus["parse_cases"].as_array().unwrap() {
            let case_id = case["id"].as_str().unwrap();
            let ids: Vec<u32> = case["output_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            let finish = case["finish_reason"].as_str().unwrap_or("stop");
            let mut entry = Map::new();
            match prepare(app, &model, &case["request"], cfg.reading).await {
                Prepared::Err(err) => {
                    entry.insert("prepare_error".into(), err);
                }
                Prepared::Ok { ctx, .. } => {
                    entry.insert("prompt_opener".into(), json!(ctx.prompt_opener.clone()));
                    let stream = synthetic_single_stream(vec![Ok(complete(&ids, finish))]);
                    let nonstream = match chat_aggregator::process_typed(stream, ctx).await {
                        Ok(resp) => {
                            let choice = serde_json::to_value(&resp.choices[0]).unwrap();
                            json!({
                                "message": choice["message"],
                                "finish_reason": choice["finish_reason"],
                            })
                        }
                        Err(resp) => {
                            let (status, text) = response_text(resp).await;
                            json!({"error": text, "status": status})
                        }
                    };
                    entry.insert("nonstream".into(), nonstream);
                }
            }
            if entry.contains_key("nonstream") {
                let mut streams = Map::new();
                for (name, sizes) in case["schedules"].as_object().unwrap() {
                    let Prepared::Ok { ctx, .. } =
                        prepare(app, &model, &case["request"], cfg.reading).await
                    else {
                        unreachable!("prepared once already");
                    };
                    let mut chunks = Vec::new();
                    let mut at = 0usize;
                    for size in sizes.as_array().unwrap() {
                        let size = size.as_u64().unwrap() as usize;
                        let end = (at + size).min(ids.len());
                        chunks.push(Ok(TokenChunk::Partial {
                            token_ids: ids[at..end].to_vec(),
                            logprobs: None,
                        }));
                        at = end;
                    }
                    assert_eq!(
                        at,
                        ids.len(),
                        "{case_id}/{name}: schedule covers the output"
                    );
                    chunks.push(Ok(complete(&ids, finish)));
                    let stream = synthetic_single_stream(chunks);
                    let resp = chat_streaming::process(stream, ctx, "parity");
                    let (_, body) = response_text(resp).await;
                    streams.insert(name.clone(), assemble_sse(&body));
                }
                entry.insert("stream".into(), Value::Object(streams));
            }
            per_cfg.insert(case_id.to_string(), Value::Object(entry));
        }
        parse_out.insert(cfg.name.clone(), Value::Object(per_cfg));
    }

    let out = json!({
        "side": "atomesh",
        "model_type": model_type,
        "chat_controls": controls.map(|c| format!("{c:?}")),
        "tokenizer_vocab_size": tokenizer.vocab_size(),
        "render": render_out,
        "parse": parse_out,
    });
    std::fs::write(&out_path, serde_json::to_vec_pretty(&out).unwrap()).unwrap();
    eprintln!("parity_dsv41: wrote {out_path}");
}
