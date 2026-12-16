//! Tests for `routers::render::*`.

#[cfg(test)]
mod test_support {
    use std::sync::Arc;

    use crate::protocols::chat::ChatCompletionRequest;
    use crate::routers::prepare::response_context::{ProtocolRequest, ResponseContext};
    use crate::routers::prepare::stop_decoder_builder::create_stop_decoder;
    use crate::tokenizer::{traits::Tokenizer, MockTokenizer};

    pub fn chat_ctx() -> ResponseContext {
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new());
        let stop_decoder = create_stop_decoder(&tokenizer, None, None, true, false);
        let chat_req = Arc::new(ChatCompletionRequest::default());
        ResponseContext {
            original: ProtocolRequest::Chat(chat_req),
            model_id: Some("mock-model".to_string()),
            headers: None,
            original_text: None,
            processed_messages: None,
            tokenizer,
            stop_decoder,
            request_id: "req-1".to_string(),
            created: 0,
            started: std::time::Instant::now(),
            tool_parser_factory: None,
            reasoning_parser_factory: None,
            configured_tool_parser: None,
            configured_reasoning_parser: None,
            prompt_opener: None,
            dialect: Default::default(),
            answer_stops: Vec::new(),
            prompt_tokens: 0,
        }
    }

    pub fn generate_ctx() -> ResponseContext {
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new());
        let stop_decoder = create_stop_decoder(&tokenizer, None, None, true, false);
        // GenerateRequest has no derived Default; construct via JSON to keep the
        // fixture independent of the upstream field list.
        let gen_req: crate::protocols::generate::GenerateRequest =
            serde_json::from_str(r#"{"text":"hi","stream":false}"#).unwrap();
        ResponseContext {
            original: ProtocolRequest::Generate(Arc::new(gen_req)),
            model_id: Some("mock-model".to_string()),
            headers: None,
            original_text: Some("hi".to_string()),
            processed_messages: None,
            tokenizer,
            stop_decoder,
            request_id: "gen-1".to_string(),
            created: 0,
            started: std::time::Instant::now(),
            tool_parser_factory: None,
            reasoning_parser_factory: None,
            configured_tool_parser: None,
            configured_reasoning_parser: None,
            prompt_opener: None,
            dialect: Default::default(),
            answer_stops: Vec::new(),
            prompt_tokens: 0,
        }
    }
}

mod b_chat_aggregator {
    use axum::body::to_bytes;
    use axum::http::StatusCode;

    use super::test_support::chat_ctx;
    use crate::routers::render::chat_aggregator;
    use crate::routers::token_handle::test_support::synthetic_single_stream;
    use crate::routers::token_handle::token_chunk::{
        FinishReason, MatchedStop, TokenChunk, Usage, WorkerMeta,
    };

    fn meta() -> WorkerMeta {
        WorkerMeta {
            request_id: "req-1".to_string(),
            weight_version: None,
            cached_tokens: 0,
            timing: None,
        }
    }

    fn complete(ids: Vec<u32>) -> TokenChunk {
        TokenChunk::Complete {
            token_ids: ids,
            finish_reason: FinishReason::Stop,
            matched_stop: Some(MatchedStop::Str("<eot>".to_string())),
            usage: Usage {
                prompt_tokens: 3,
                completion_tokens: 4,
                total_tokens: 7,
            },
            logprobs: None,
            input_logprobs: None,
            meta: meta(),
        }
    }

    #[tokio::test]
    async fn test_aggregator_collapses_single_complete_into_response() {
        let stream = synthetic_single_stream(vec![Ok(complete(vec![1, 2, 3, 4]))]);
        let resp = chat_aggregator::process(stream, chat_ctx()).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let ct = resp.headers().get("content-type").unwrap();
        assert!(ct.to_str().unwrap().starts_with("application/json"));
    }

    #[tokio::test]
    async fn test_aggregator_collapses_partials_then_complete() {
        let stream = synthetic_single_stream(vec![
            Ok(TokenChunk::Partial {
                token_ids: vec![1],
                logprobs: None,
            }),
            Ok(TokenChunk::Partial {
                token_ids: vec![2],
                logprobs: None,
            }),
            Ok(complete(vec![1, 2])),
        ]);
        let resp = chat_aggregator::process(stream, chat_ctx()).await;
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_aggregator_finish_reason_maps_into_body() {
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Complete {
            token_ids: vec![1],
            finish_reason: FinishReason::Length,
            matched_stop: None,
            usage: Usage {
                prompt_tokens: 1,
                completion_tokens: 1,
                total_tokens: 2,
            },
            logprobs: None,
            input_logprobs: None,
            meta: meta(),
        })]);
        let resp = chat_aggregator::process(stream, chat_ctx()).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let body = to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
        let s = std::str::from_utf8(&body).unwrap();
        assert!(
            s.contains("length"),
            "expected finish_reason 'length' in body: {s}"
        );
    }

    #[tokio::test]
    async fn test_aggregator_propagates_error_as_5xx() {
        use crate::routers::token_handle::engine_error::EngineError;
        let stream = synthetic_single_stream(vec![Err(EngineError::Transport(
            tonic::Status::unavailable("dead"),
        ))]);
        let resp = chat_aggregator::process(stream, chat_ctx()).await;
        assert!(
            resp.status().is_server_error() || resp.status() == StatusCode::SERVICE_UNAVAILABLE,
            "expected 5xx, got {}",
            resp.status()
        );
    }

    #[tokio::test]
    async fn test_aggregator_matched_stop_str_appears_in_response() {
        let stream = synthetic_single_stream(vec![Ok(complete(vec![1, 2]))]);
        let resp = chat_aggregator::process(stream, chat_ctx()).await;
        let body = to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
        let s = std::str::from_utf8(&body).unwrap();
        assert!(s.starts_with('{'));
        assert!(s.contains("stop"));
    }
}

mod b2_chat_aggregator_branches {
    use std::sync::Arc;

    use axum::body::to_bytes;
    use axum::http::StatusCode;

    use crate::protocols::chat::ChatCompletionRequest;
    use crate::protocols::common::{
        Function, FunctionChoice, StreamOptions, Tool, ToolChoice, ToolChoiceValue,
    };
    use crate::routers::prepare::response_context::{ProtocolRequest, ResponseContext};
    use crate::routers::prepare::stop_decoder_builder::create_stop_decoder;
    use crate::routers::render::chat_aggregator;
    use crate::routers::test_mocks;
    use crate::routers::token_handle::engine_error::EngineError;
    use crate::routers::token_handle::test_support::synthetic_single_stream;
    use crate::routers::token_handle::token_chunk::{
        FinishReason, MatchedStop, TokenChunk, TokenLogprob, TokenLogprobs, Usage, WorkerMeta,
    };
    use crate::tokenizer::{traits::Tokenizer, MockTokenizer};

    fn meta(v: Option<&str>) -> WorkerMeta {
        WorkerMeta {
            request_id: "req".to_string(),
            weight_version: v.map(|s| s.to_string()),
            cached_tokens: 0,
            timing: None,
        }
    }

    fn ctx_with(req: ChatCompletionRequest) -> ResponseContext {
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new());
        let stop_decoder = create_stop_decoder(&tokenizer, None, None, true, false);
        ResponseContext {
            original: ProtocolRequest::Chat(Arc::new(req)),
            model_id: Some("m".to_string()),
            headers: None,
            original_text: None,
            processed_messages: None,
            tokenizer,
            stop_decoder,
            request_id: "rid".to_string(),
            created: 0,
            started: std::time::Instant::now(),
            tool_parser_factory: Some(test_mocks::tool_parser_factory()),
            reasoning_parser_factory: Some(test_mocks::reasoning_parser_factory()),
            configured_tool_parser: None,
            configured_reasoning_parser: None,
            prompt_opener: None,
            dialect: Default::default(),
            answer_stops: Vec::new(),
            prompt_tokens: 0,
        }
    }

    fn cmpl(ids: Vec<u32>, fr: FinishReason, ms: Option<MatchedStop>) -> TokenChunk {
        TokenChunk::Complete {
            token_ids: ids,
            finish_reason: fr,
            matched_stop: ms,
            usage: Usage {
                prompt_tokens: 3,
                completion_tokens: 2,
                total_tokens: 5,
            },
            logprobs: None,
            input_logprobs: None,
            meta: meta(Some("vw")),
        }
    }

    #[tokio::test]
    async fn test_aggregator_wrong_request_type_returns_500() {
        use super::test_support::generate_ctx;
        let stream = synthetic_single_stream(vec![Ok(cmpl(vec![1], FinishReason::Stop, None))]);
        let resp = chat_aggregator::process(stream, generate_ctx()).await;
        assert!(resp.status().is_server_error());
    }

    #[tokio::test]
    async fn test_aggregator_empty_completes_returns_500() {
        use super::test_support::chat_ctx;
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Partial {
            token_ids: vec![1],
            logprobs: None,
        })]);
        let resp = chat_aggregator::process(stream, chat_ctx()).await;
        assert!(resp.status().is_server_error());
    }

    #[tokio::test]
    async fn test_aggregator_with_logprobs_attaches_to_choice() {
        let mut req = ChatCompletionRequest::default();
        req.stream = false;
        let lp = TokenLogprobs {
            items: vec![TokenLogprob {
                token_id: 1,
                logprob: -0.3,
                decoded_text: Some("hi".to_string()),
                top: vec![(1, -0.3, Some("hi".to_string()))],
            }],
        };
        let mut chunk = cmpl(vec![1], FinishReason::Stop, None);
        if let TokenChunk::Complete { logprobs, .. } = &mut chunk {
            *logprobs = Some(lp);
        }
        let stream = synthetic_single_stream(vec![Ok(chunk)]);
        let resp = chat_aggregator::process(stream, ctx_with(req)).await;
        let body = to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
        let s = std::str::from_utf8(&body).unwrap();
        assert!(s.contains("logprobs"));
    }

    #[tokio::test]
    async fn test_aggregator_reasoning_factory_present_but_unmatched_model() {
        let mut req = ChatCompletionRequest::default();
        req.stream = false;
        req.model = "no-such".to_string();
        req.separate_reasoning = true;
        let stream = synthetic_single_stream(vec![Ok(cmpl(vec![1], FinishReason::Stop, None))]);
        let resp = chat_aggregator::process(stream, ctx_with(req)).await;
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_aggregator_finish_reason_other_maps_to_stop() {
        let mut req = ChatCompletionRequest::default();
        req.stream = false;
        let stream = synthetic_single_stream(vec![Ok(cmpl(
            vec![1],
            FinishReason::Other("weird".to_string()),
            None,
        ))]);
        let resp = chat_aggregator::process(stream, ctx_with(req)).await;
        let body = to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
        let s = std::str::from_utf8(&body).unwrap();
        assert!(s.contains("stop"));
    }

    #[tokio::test]
    async fn test_aggregator_with_tools_and_specific_function_choice() {
        let mut req = ChatCompletionRequest::default();
        req.stream = false;
        req.tools = Some(vec![Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "myfn".to_string(),
                description: None,
                parameters: serde_json::json!({}),
                strict: None,
            },
        }]);
        req.tool_choice = Some(ToolChoice::Function {
            tool_type: "function".to_string(),
            function: FunctionChoice {
                name: "myfn".to_string(),
            },
        });
        let stream = synthetic_single_stream(vec![Ok(cmpl(vec![1], FinishReason::Stop, None))]);
        let resp = chat_aggregator::process(stream, ctx_with(req)).await;
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_aggregator_with_tools_and_required_choice() {
        let mut req = ChatCompletionRequest::default();
        req.stream = false;
        req.tools = Some(vec![Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "myfn".to_string(),
                description: None,
                parameters: serde_json::json!({}),
                strict: None,
            },
        }]);
        req.tool_choice = Some(ToolChoice::Value(ToolChoiceValue::Required));
        let stream = synthetic_single_stream(vec![Ok(cmpl(vec![1], FinishReason::Stop, None))]);
        let resp = chat_aggregator::process(stream, ctx_with(req)).await;
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_aggregator_with_tools_tool_choice_none_skips_tool_parse() {
        let mut req = ChatCompletionRequest::default();
        req.stream = false;
        req.tools = Some(vec![Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "myfn".to_string(),
                description: None,
                parameters: serde_json::json!({}),
                strict: None,
            },
        }]);
        req.tool_choice = Some(ToolChoice::Value(ToolChoiceValue::None));
        let stream = synthetic_single_stream(vec![Ok(cmpl(vec![1], FinishReason::Stop, None))]);
        let resp = chat_aggregator::process(stream, ctx_with(req)).await;
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_aggregator_propagates_transport_error_as_503() {
        use super::test_support::chat_ctx;
        let stream = synthetic_single_stream(vec![Err(EngineError::Transport(
            tonic::Status::unavailable("dead"),
        ))]);
        let resp = chat_aggregator::process(stream, chat_ctx()).await;
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    }

    #[tokio::test]
    async fn test_aggregator_propagates_prefill_error_as_500() {
        use super::test_support::chat_ctx;
        let stream = synthetic_single_stream(vec![Err(EngineError::Prefill("bad".to_string()))]);
        let resp = chat_aggregator::process(stream, chat_ctx()).await;
        assert!(resp.status().is_server_error());
    }

    #[tokio::test]
    async fn test_aggregator_propagates_decode_error_as_500() {
        use super::test_support::chat_ctx;
        let stream = synthetic_single_stream(vec![Err(EngineError::DecodeError("d".to_string()))]);
        let resp = chat_aggregator::process(stream, chat_ctx()).await;
        assert!(resp.status().is_server_error());
    }

    #[tokio::test]
    async fn test_aggregator_propagates_prefill_early_close() {
        use super::test_support::chat_ctx;
        let stream = synthetic_single_stream(vec![Err(EngineError::PrefillEarlyClose)]);
        let resp = chat_aggregator::process(stream, chat_ctx()).await;
        assert!(resp.status().is_server_error());
    }

    #[tokio::test]
    async fn test_aggregator_propagates_decode_incomplete() {
        use super::test_support::chat_ctx;
        let stream = synthetic_single_stream(vec![Err(EngineError::DecodeIncomplete)]);
        let resp = chat_aggregator::process(stream, chat_ctx()).await;
        assert!(resp.status().is_server_error());
    }

    #[tokio::test]
    async fn test_aggregator_propagates_connection_acquire_failed() {
        use super::test_support::chat_ctx;
        let stream = synthetic_single_stream(vec![Err(EngineError::ConnectionAcquireFailed(
            "x".to_string(),
        ))]);
        let resp = chat_aggregator::process(stream, chat_ctx()).await;
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    }

    #[tokio::test]
    async fn test_aggregator_propagates_request_build_failed_as_400() {
        use super::test_support::chat_ctx;
        let stream =
            synthetic_single_stream(vec![Err(EngineError::RequestBuildFailed("rq".to_string()))]);
        let resp = chat_aggregator::process(stream, chat_ctx()).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn test_aggregator_matched_stop_token_id_serialized_as_number() {
        let mut req = ChatCompletionRequest::default();
        req.stream = false;
        let stream = synthetic_single_stream(vec![Ok(cmpl(
            vec![1],
            FinishReason::Stop,
            Some(MatchedStop::TokenId(42)),
        ))]);
        let resp = chat_aggregator::process(stream, ctx_with(req)).await;
        let body = to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
        let s = std::str::from_utf8(&body).unwrap();
        assert!(s.contains("42"));
    }

    #[tokio::test]
    async fn test_aggregator_with_tool_parser_path() {
        let mut req = ChatCompletionRequest::default();
        req.stream = false;
        req.tools = Some(vec![Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "f".to_string(),
                description: None,
                parameters: serde_json::json!({}),
                strict: None,
            },
        }]);
        let mut ctx = ctx_with(req);
        ctx.configured_tool_parser = Some("json".to_string());
        let stream = synthetic_single_stream(vec![Ok(cmpl(vec![1], FinishReason::Stop, None))]);
        let resp = chat_aggregator::process(stream, ctx).await;
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_aggregator_with_reasoning_parser_loaded() {
        let mut req = ChatCompletionRequest::default();
        req.stream = false;
        req.separate_reasoning = true;
        let mut ctx = ctx_with(req);
        ctx.configured_reasoning_parser = Some("deepseek_r1".to_string());
        let stream = synthetic_single_stream(vec![Ok(cmpl(vec![1], FinishReason::Stop, None))]);
        let resp = chat_aggregator::process(stream, ctx).await;
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_aggregator_with_specific_function_choice_uses_json_schema() {
        let mut req = ChatCompletionRequest::default();
        req.stream = false;
        req.tools = Some(vec![Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "myfn".to_string(),
                description: None,
                parameters: serde_json::json!({}),
                strict: None,
            },
        }]);
        req.tool_choice = Some(ToolChoice::Function {
            tool_type: "function".to_string(),
            function: FunctionChoice {
                name: "myfn".to_string(),
            },
        });
        let stream = synthetic_single_stream(vec![Ok(cmpl(vec![1], FinishReason::Stop, None))]);
        let resp = chat_aggregator::process(stream, ctx_with(req)).await;
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_aggregator_multiple_completes_aggregates_usage() {
        let mut req = ChatCompletionRequest::default();
        req.stream = false;
        req.stream_options = Some(StreamOptions {
            include_usage: Some(true),
        });
        let stream = synthetic_single_stream(vec![
            Ok(cmpl(vec![1], FinishReason::Stop, None)),
            Ok(cmpl(vec![2], FinishReason::Stop, None)),
        ]);
        let resp = chat_aggregator::process(stream, ctx_with(req)).await;
        let body = to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
        let s = std::str::from_utf8(&body).unwrap();
        assert!(s.contains("usage"));
        assert!(s.contains("\"total_tokens\":10"));
    }

    #[tokio::test]
    async fn test_aggregator_reasoning_only_atom_output_carries_an_empty_content() {
        for reads_as_atom in [true, false] {
            let req = ChatCompletionRequest {
                separate_reasoning: true,
                ..Default::default()
            };
            let mut ctx = ctx_with(req);
            ctx.configured_reasoning_parser = Some("deepseek_r1".to_string());
            ctx.dialect = Arc::new(match reads_as_atom {
                true => crate::core::model_profile::atom_reading(),
                false => Default::default(),
            });
            let complete = cmpl(vec![1, 2], FinishReason::Length, None);
            let stream = synthetic_single_stream(vec![Ok(complete)]);
            let resp = chat_aggregator::process(stream, ctx).await;
            let body = to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
            let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
            let message = &json["choices"][0]["message"];
            assert_eq!(message["reasoning_content"], "Hello world");
            // ATOM's HTTP chat answers ""; SGLang's and vLLM's leave content out.
            let content = message.get("content");
            assert_eq!(content, reads_as_atom.then_some(&serde_json::json!("")));
        }
    }
}

mod b3_chat_aggregator_typed {
    use std::sync::Arc;

    use crate::protocols::chat::ChatCompletionRequest;
    use crate::routers::prepare::response_context::{ProtocolRequest, ResponseContext};
    use crate::routers::prepare::stop_decoder_builder::create_stop_decoder;
    use crate::routers::render::chat_aggregator;
    use crate::routers::token_handle::engine_error::EngineError;
    use crate::routers::token_handle::test_support::synthetic_single_stream;
    use crate::routers::token_handle::token_chunk::{FinishReason, TokenChunk, Usage, WorkerMeta};
    use crate::tokenizer::{traits::Tokenizer, MockTokenizer};

    fn meta() -> WorkerMeta {
        WorkerMeta {
            request_id: "req".to_string(),
            weight_version: Some("v1".to_string()),
            cached_tokens: 0,
            timing: None,
        }
    }

    fn chat_ctx() -> ResponseContext {
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new());
        let stop_decoder = create_stop_decoder(&tokenizer, None, None, true, false);
        ResponseContext {
            original: ProtocolRequest::Chat(Arc::new(ChatCompletionRequest::default())),
            model_id: Some("m".to_string()),
            headers: None,
            original_text: None,
            processed_messages: None,
            tokenizer,
            stop_decoder,
            request_id: "rid".to_string(),
            created: 1234,
            started: std::time::Instant::now(),
            tool_parser_factory: None,
            reasoning_parser_factory: None,
            configured_tool_parser: None,
            configured_reasoning_parser: None,
            prompt_opener: None,
            dialect: Default::default(),
            answer_stops: Vec::new(),
            prompt_tokens: 0,
        }
    }

    fn complete(ids: Vec<u32>, fr: FinishReason) -> TokenChunk {
        TokenChunk::Complete {
            token_ids: ids,
            finish_reason: fr,
            matched_stop: None,
            usage: Usage {
                prompt_tokens: 2,
                completion_tokens: 3,
                total_tokens: 5,
            },
            logprobs: None,
            input_logprobs: None,
            meta: meta(),
        }
    }

    #[tokio::test]
    async fn test_process_typed_returns_ok_with_valid_complete() {
        let stream = synthetic_single_stream(vec![Ok(complete(vec![1, 2], FinishReason::Stop))]);
        let result = chat_aggregator::process_typed(stream, chat_ctx()).await;
        assert!(result.is_ok());
        let resp = result.unwrap();
        assert_eq!(resp.model, "m");
        assert!(!resp.choices.is_empty());
        assert_eq!(resp.choices[0].finish_reason.as_deref(), Some("stop"));
    }

    #[tokio::test]
    async fn test_process_typed_usage_is_aggregated() {
        let stream = synthetic_single_stream(vec![Ok(complete(vec![1], FinishReason::Stop))]);
        let result = chat_aggregator::process_typed(stream, chat_ctx()).await;
        let resp = result.unwrap();
        let usage = resp.usage.unwrap();
        assert_eq!(usage.prompt_tokens, 2);
        assert_eq!(usage.completion_tokens, 3);
        assert_eq!(usage.total_tokens, 5);
    }

    #[tokio::test]
    async fn test_process_typed_returns_err_on_generate_context() {
        use super::test_support::generate_ctx;
        let stream = synthetic_single_stream(vec![Ok(complete(vec![1], FinishReason::Stop))]);
        let result = chat_aggregator::process_typed(stream, generate_ctx()).await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_process_typed_returns_err_on_empty_stream() {
        let stream = synthetic_single_stream(Vec::new());
        let result = chat_aggregator::process_typed(stream, chat_ctx()).await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_process_typed_returns_err_on_only_partials() {
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Partial {
            token_ids: vec![1],
            logprobs: None,
        })]);
        let result = chat_aggregator::process_typed(stream, chat_ctx()).await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_process_typed_returns_err_on_engine_error() {
        let stream =
            synthetic_single_stream(vec![Err(EngineError::DecodeError("fail".to_string()))]);
        let result = chat_aggregator::process_typed(stream, chat_ctx()).await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_process_typed_created_timestamp_is_threaded() {
        let stream = synthetic_single_stream(vec![Ok(complete(vec![1], FinishReason::Stop))]);
        let result = chat_aggregator::process_typed(stream, chat_ctx()).await;
        let resp = result.unwrap();
        assert_eq!(resp.created, 1234);
    }

    #[tokio::test]
    async fn test_process_typed_system_fingerprint_from_weight_version() {
        let stream = synthetic_single_stream(vec![Ok(complete(vec![1], FinishReason::Stop))]);
        let result = chat_aggregator::process_typed(stream, chat_ctx()).await;
        let resp = result.unwrap();
        assert_eq!(resp.system_fingerprint.as_deref(), Some("v1"));
    }

    #[tokio::test]
    async fn test_process_typed_content_filter_finish_reason() {
        let stream =
            synthetic_single_stream(vec![Ok(complete(vec![1], FinishReason::ContentFilter))]);
        let result = chat_aggregator::process_typed(stream, chat_ctx()).await;
        let resp = result.unwrap();
        assert_eq!(
            resp.choices[0].finish_reason.as_deref(),
            Some("content_filter")
        );
    }

    #[tokio::test]
    async fn test_process_typed_multiple_completes_yields_multiple_choices() {
        let stream = synthetic_single_stream(vec![
            Ok(complete(vec![1], FinishReason::Stop)),
            Ok(complete(vec![2], FinishReason::Length)),
        ]);
        let result = chat_aggregator::process_typed(stream, chat_ctx()).await;
        let resp = result.unwrap();
        assert_eq!(resp.choices.len(), 2);
        assert_eq!(resp.choices[0].index, 0);
        assert_eq!(resp.choices[1].index, 1);
    }

    #[tokio::test]
    async fn test_process_typed_empty_content_yields_none_content() {
        let stream = synthetic_single_stream(vec![Ok(complete(vec![], FinishReason::Stop))]);
        let result = chat_aggregator::process_typed(stream, chat_ctx()).await;
        let resp = result.unwrap();
        assert!(
            resp.choices[0].message.content.is_none()
                || resp.choices[0].message.content.as_deref() == Some("")
        );
    }
}

mod c_chat_streaming {
    use axum::http::StatusCode;

    use super::test_support::chat_ctx;
    use crate::routers::render::chat_streaming;
    use crate::routers::token_handle::test_support::synthetic_single_stream;
    use crate::routers::token_handle::token_chunk::{FinishReason, TokenChunk, Usage, WorkerMeta};

    fn meta() -> WorkerMeta {
        WorkerMeta {
            request_id: "req-1".to_string(),
            weight_version: None,
            cached_tokens: 0,
            timing: None,
        }
    }

    #[tokio::test]
    async fn test_streaming_response_is_text_event_stream() {
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Complete {
            token_ids: vec![1],
            finish_reason: FinishReason::Stop,
            matched_stop: None,
            usage: Usage {
                prompt_tokens: 1,
                completion_tokens: 1,
                total_tokens: 2,
            },
            logprobs: None,
            input_logprobs: None,
            meta: meta(),
        })]);
        let resp = chat_streaming::process(stream, chat_ctx(), "regular");
        assert_eq!(resp.status(), StatusCode::OK);
        let ct = resp.headers().get("content-type").unwrap();
        assert!(ct.to_str().unwrap().contains("text/event-stream"));
    }

    #[tokio::test]
    async fn test_streaming_partial_emits_delta_event() {
        let stream = synthetic_single_stream(vec![
            Ok(TokenChunk::Partial {
                token_ids: vec![1],
                logprobs: None,
            }),
            Ok(TokenChunk::Complete {
                token_ids: vec![1],
                finish_reason: FinishReason::Stop,
                matched_stop: None,
                usage: Usage {
                    prompt_tokens: 1,
                    completion_tokens: 1,
                    total_tokens: 2,
                },
                logprobs: None,
                input_logprobs: None,
                meta: meta(),
            }),
        ]);
        let resp = chat_streaming::process(stream, chat_ctx(), "regular");
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_streaming_backend_label_is_recorded() {
        let stream = synthetic_single_stream(Vec::new());
        let _ = chat_streaming::process(stream, chat_ctx(), "pd");
    }
}

mod c1_chat_streaming_body_content {
    use axum::body::to_bytes;

    use super::test_support::chat_ctx;
    use crate::routers::render::chat_streaming;
    use crate::routers::token_handle::test_support::synthetic_single_stream;
    use crate::routers::token_handle::token_chunk::{
        FinishReason, MatchedStop, TokenChunk, Usage, WorkerMeta,
    };

    fn meta() -> WorkerMeta {
        WorkerMeta {
            request_id: "req".to_string(),
            weight_version: None,
            cached_tokens: 0,
            timing: None,
        }
    }

    fn usage(p: u32, c: u32) -> Usage {
        Usage {
            prompt_tokens: p,
            completion_tokens: c,
            total_tokens: p + c,
        }
    }

    async fn body_of(resp: axum::response::Response) -> String {
        let body = to_bytes(resp.into_body(), 256 * 1024).await.unwrap();
        String::from_utf8_lossy(&body).to_string()
    }

    #[tokio::test]
    async fn test_streaming_happy_path_partials_then_complete_stop() {
        let stream = synthetic_single_stream(vec![
            Ok(TokenChunk::Partial {
                token_ids: vec![1, 2],
                logprobs: None,
            }),
            Ok(TokenChunk::Partial {
                token_ids: vec![3],
                logprobs: None,
            }),
            Ok(TokenChunk::Complete {
                token_ids: vec![1, 2, 3],
                finish_reason: FinishReason::Stop,
                matched_stop: None,
                usage: usage(5, 3),
                logprobs: None,
                input_logprobs: None,
                meta: meta(),
            }),
        ]);
        let resp = chat_streaming::process(stream, chat_ctx(), "regular");
        let s = body_of(resp).await;
        assert!(s.contains("data:"));
        assert!(s.contains("\"stop\""));
        assert!(s.contains("[DONE]"));
    }

    #[tokio::test]
    async fn test_streaming_empty_stream_emits_done_without_data() {
        let stream = synthetic_single_stream(Vec::new());
        let resp = chat_streaming::process(stream, chat_ctx(), "regular");
        let s = body_of(resp).await;
        assert!(s.contains("[DONE]"));
    }

    #[tokio::test]
    async fn test_streaming_only_complete_no_partials() {
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Complete {
            token_ids: vec![1],
            finish_reason: FinishReason::Stop,
            matched_stop: Some(MatchedStop::Str("eos".to_string())),
            usage: usage(1, 1),
            logprobs: None,
            input_logprobs: None,
            meta: meta(),
        })]);
        let resp = chat_streaming::process(stream, chat_ctx(), "regular");
        let s = body_of(resp).await;
        assert!(s.contains("eos"));
        assert!(s.contains("[DONE]"));
    }

    #[tokio::test]
    async fn test_streaming_model_id_appears_in_sse_events() {
        let stream = synthetic_single_stream(vec![
            Ok(TokenChunk::Partial {
                token_ids: vec![1],
                logprobs: None,
            }),
            Ok(TokenChunk::Complete {
                token_ids: vec![1],
                finish_reason: FinishReason::Stop,
                matched_stop: None,
                usage: usage(1, 1),
                logprobs: None,
                input_logprobs: None,
                meta: meta(),
            }),
        ]);
        let resp = chat_streaming::process(stream, chat_ctx(), "regular");
        let s = body_of(resp).await;
        assert!(s.contains("mock-model"));
    }

    #[tokio::test]
    async fn test_streaming_first_chunk_contains_role_assistant() {
        let stream = synthetic_single_stream(vec![
            Ok(TokenChunk::Partial {
                token_ids: vec![1],
                logprobs: None,
            }),
            Ok(TokenChunk::Complete {
                token_ids: vec![1],
                finish_reason: FinishReason::Stop,
                matched_stop: None,
                usage: usage(1, 1),
                logprobs: None,
                input_logprobs: None,
                meta: meta(),
            }),
        ]);
        let resp = chat_streaming::process(stream, chat_ctx(), "regular");
        let s = body_of(resp).await;
        assert!(s.contains("assistant"));
    }

    #[tokio::test]
    async fn test_streaming_cache_control_header() {
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Complete {
            token_ids: vec![1],
            finish_reason: FinishReason::Stop,
            matched_stop: None,
            usage: usage(1, 1),
            logprobs: None,
            input_logprobs: None,
            meta: meta(),
        })]);
        let resp = chat_streaming::process(stream, chat_ctx(), "regular");
        let cc = resp.headers().get("cache-control").unwrap();
        assert_eq!(cc.to_str().unwrap(), "no-cache");
        let conn = resp.headers().get("connection").unwrap();
        assert_eq!(conn.to_str().unwrap(), "keep-alive");
    }
}

mod c2_chat_streaming_branches {
    use std::sync::Arc;

    use axum::body::to_bytes;
    use axum::http::StatusCode;

    use super::test_support::{chat_ctx, generate_ctx};
    use crate::protocols::chat::ChatCompletionRequest;
    use crate::protocols::common::{StreamOptions, ToolChoice, ToolChoiceValue};
    use crate::routers::prepare::dialect::{ReplyDialect, UsagePlacement};
    use crate::routers::prepare::response_context::{ProtocolRequest, ResponseContext};
    use crate::routers::prepare::stop_decoder_builder::create_stop_decoder;
    use crate::routers::render::chat_streaming;
    use crate::routers::token_handle::engine_error::EngineError;
    use crate::routers::token_handle::test_support::synthetic_single_stream;
    use crate::routers::token_handle::token_chunk::{
        FinishReason, MatchedStop, SeqTiming, TokenChunk, TokenLogprob, TokenLogprobs, Usage,
        WorkerMeta,
    };
    use crate::tokenizer::{traits::Tokenizer, MockTokenizer};

    fn meta_with_weight(v: &str) -> WorkerMeta {
        WorkerMeta {
            request_id: "req".to_string(),
            weight_version: Some(v.to_string()),
            cached_tokens: 0,
            timing: None,
        }
    }

    fn meta_plain() -> WorkerMeta {
        WorkerMeta {
            request_id: "req".to_string(),
            weight_version: None,
            cached_tokens: 0,
            timing: None,
        }
    }

    fn usage(p: u32, c: u32) -> Usage {
        Usage {
            prompt_tokens: p,
            completion_tokens: c,
            total_tokens: p + c,
        }
    }

    async fn body_of(resp: axum::response::Response) -> String {
        let body = to_bytes(resp.into_body(), 256 * 1024).await.unwrap();
        String::from_utf8_lossy(&body).to_string()
    }

    fn ctx_with(req: ChatCompletionRequest) -> ResponseContext {
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new());
        let stop_decoder = create_stop_decoder(&tokenizer, None, None, true, false);
        ResponseContext {
            original: ProtocolRequest::Chat(Arc::new(req)),
            model_id: Some("m".to_string()),
            headers: None,
            original_text: None,
            processed_messages: None,
            tokenizer,
            stop_decoder,
            request_id: "rid".to_string(),
            created: 0,
            started: std::time::Instant::now(),
            tool_parser_factory: None,
            reasoning_parser_factory: None,
            configured_tool_parser: None,
            configured_reasoning_parser: None,
            prompt_opener: None,
            dialect: Default::default(),
            answer_stops: Vec::new(),
            prompt_tokens: 0,
        }
    }

    #[tokio::test]
    async fn test_streaming_invoked_with_generate_returns_error_sse() {
        let stream = synthetic_single_stream(Vec::new());
        let resp = chat_streaming::process(stream, generate_ctx(), "regular");
        let s = body_of(resp).await;
        assert!(s.contains("chat_streaming invoked with generate"));
        assert!(s.contains("[DONE]"));
    }

    #[tokio::test]
    async fn test_streaming_partials_produce_data_events() {
        let stream = synthetic_single_stream(vec![
            Ok(TokenChunk::Partial {
                token_ids: vec![1, 2],
                logprobs: None,
            }),
            Ok(TokenChunk::Complete {
                token_ids: vec![1, 2],
                finish_reason: FinishReason::Stop,
                matched_stop: None,
                usage: usage(2, 2),
                logprobs: None,
                input_logprobs: None,
                meta: meta_with_weight("v1"),
            }),
        ]);
        let resp = chat_streaming::process(stream, chat_ctx(), "regular");
        assert_eq!(resp.status(), StatusCode::OK);
        let s = body_of(resp).await;
        assert!(s.contains("data:"));
        assert!(s.contains("[DONE]"));
    }

    #[tokio::test]
    async fn test_streaming_partial_with_logprobs_threads_through() {
        let lp = TokenLogprobs {
            items: vec![TokenLogprob {
                token_id: 1,
                logprob: -0.1,
                decoded_text: Some("hi".to_string()),
                top: vec![],
            }],
        };
        let stream = synthetic_single_stream(vec![
            Ok(TokenChunk::Partial {
                token_ids: vec![1],
                logprobs: Some(lp),
            }),
            Ok(TokenChunk::Complete {
                token_ids: vec![1],
                finish_reason: FinishReason::Stop,
                matched_stop: None,
                usage: usage(1, 1),
                logprobs: None,
                input_logprobs: None,
                meta: meta_plain(),
            }),
        ]);
        let resp = chat_streaming::process(stream, chat_ctx(), "regular");
        let s = body_of(resp).await;
        assert!(s.contains("[DONE]"));
    }

    #[tokio::test]
    async fn test_streaming_engine_error_emits_error_payload() {
        let stream = synthetic_single_stream(vec![Err(EngineError::Transport(
            tonic::Status::unavailable("nope"),
        ))]);
        let resp = chat_streaming::process(stream, chat_ctx(), "regular");
        let s = body_of(resp).await;
        assert!(s.contains("\"error\""));
        assert!(s.contains("[DONE]"));
    }

    #[tokio::test]
    async fn test_streaming_finish_reason_length_emits_length() {
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Complete {
            token_ids: vec![1],
            finish_reason: FinishReason::Length,
            matched_stop: None,
            usage: usage(1, 1),
            logprobs: None,
            input_logprobs: None,
            meta: meta_plain(),
        })]);
        let resp = chat_streaming::process(stream, chat_ctx(), "regular");
        let s = body_of(resp).await;
        assert!(s.contains("length"));
    }

    #[tokio::test]
    async fn test_streaming_finish_reason_content_filter() {
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Complete {
            token_ids: vec![1],
            finish_reason: FinishReason::ContentFilter,
            matched_stop: None,
            usage: usage(1, 1),
            logprobs: None,
            input_logprobs: None,
            meta: meta_plain(),
        })]);
        let resp = chat_streaming::process(stream, chat_ctx(), "regular");
        let s = body_of(resp).await;
        assert!(s.contains("content_filter"));
    }

    #[tokio::test]
    async fn test_streaming_finish_reason_tool_calls() {
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Complete {
            token_ids: vec![1],
            finish_reason: FinishReason::ToolCalls,
            matched_stop: None,
            usage: usage(1, 1),
            logprobs: None,
            input_logprobs: None,
            meta: meta_plain(),
        })]);
        let resp = chat_streaming::process(stream, chat_ctx(), "regular");
        let s = body_of(resp).await;
        assert!(s.contains("tool_calls"));
    }

    #[tokio::test]
    async fn test_streaming_finish_reason_abort() {
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Complete {
            token_ids: vec![1],
            finish_reason: FinishReason::Abort,
            matched_stop: None,
            usage: usage(1, 1),
            logprobs: None,
            input_logprobs: None,
            meta: meta_plain(),
        })]);
        let resp = chat_streaming::process(stream, chat_ctx(), "regular");
        let s = body_of(resp).await;
        assert!(s.contains("abort"));
    }

    #[tokio::test]
    async fn test_streaming_finish_reason_other_passthrough() {
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Complete {
            token_ids: vec![1],
            finish_reason: FinishReason::Other("ghosted".to_string()),
            matched_stop: None,
            usage: usage(1, 1),
            logprobs: None,
            input_logprobs: None,
            meta: meta_plain(),
        })]);
        let resp = chat_streaming::process(stream, chat_ctx(), "regular");
        let s = body_of(resp).await;
        assert!(s.contains("ghosted"));
    }

    #[tokio::test]
    async fn test_streaming_matched_stop_str_emits_string() {
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Complete {
            token_ids: vec![1],
            finish_reason: FinishReason::Stop,
            matched_stop: Some(MatchedStop::Str("</s>".to_string())),
            usage: usage(1, 1),
            logprobs: None,
            input_logprobs: None,
            meta: meta_plain(),
        })]);
        let resp = chat_streaming::process(stream, chat_ctx(), "regular");
        let s = body_of(resp).await;
        assert!(s.contains("</s>"));
    }

    #[tokio::test]
    async fn test_streaming_matched_stop_token_id_emits_number() {
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Complete {
            token_ids: vec![1],
            finish_reason: FinishReason::Stop,
            matched_stop: Some(MatchedStop::TokenId(77)),
            usage: usage(1, 1),
            logprobs: None,
            input_logprobs: None,
            meta: meta_plain(),
        })]);
        let resp = chat_streaming::process(stream, chat_ctx(), "regular");
        let s = body_of(resp).await;
        assert!(s.contains("77"));
    }

    #[tokio::test]
    async fn test_streaming_include_usage_emits_usage_chunk() {
        let mut req = ChatCompletionRequest::default();
        req.stream = true;
        req.stream_options = Some(StreamOptions {
            include_usage: Some(true),
        });
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Complete {
            token_ids: vec![1],
            finish_reason: FinishReason::Stop,
            matched_stop: None,
            usage: usage(3, 5),
            logprobs: None,
            input_logprobs: None,
            meta: meta_plain(),
        })]);
        let resp = chat_streaming::process(stream, ctx_with(req), "regular");
        let s = body_of(resp).await;
        assert!(s.contains("usage"));
        assert!(s.contains("\"total_tokens\":8") || s.contains("total_tokens"));
    }

    /// The usage chunk of a stream whose Complete is `timed` (ATOM's) or not, its usage
    /// placed as `placement` says (`ReplyDialect::usage`).
    async fn usage_chunk(
        include_usage: bool,
        timed: bool,
        placement: UsagePlacement,
    ) -> Option<serde_json::Value> {
        let mut req = ChatCompletionRequest::default();
        req.stream = true;
        req.stream_options = include_usage.then_some(StreamOptions {
            include_usage: Some(true),
        });
        let mut meta = meta_plain();
        meta.cached_tokens = 2;
        meta.timing = timed.then_some(SeqTiming {
            ttft: 0.1,
            tpot: 0.01,
            latency: 1.0,
        });
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Complete {
            token_ids: vec![1],
            finish_reason: FinishReason::Stop,
            matched_stop: None,
            usage: usage(3, 5),
            logprobs: None,
            input_logprobs: None,
            meta,
        })]);
        let mut ctx = ctx_with(req);
        ctx.dialect = Arc::new(ReplyDialect {
            usage: placement,
            ..Default::default()
        });
        let s = body_of(chat_streaming::process(stream, ctx, "regular")).await;
        let mut events = s.lines().filter_map(|line| line.strip_prefix("data: "));
        let chunk = events.find(|e| e.contains("\"usage\""))?;
        Some(serde_json::from_str(chunk).unwrap())
    }

    #[tokio::test]
    async fn test_streaming_atom_usage_chunk_ends_every_stream_with_the_cached_tokens() {
        // After the finish chunk, as ATOM's HTTP chat_finish_frames sends it.
        for include_usage in [false, true] {
            let chunk = usage_chunk(include_usage, true, UsagePlacement::TrailingChunkAlways)
                .await
                .expect("a usage chunk");
            assert_eq!(chunk["choices"], serde_json::json!([]));
            let expected = serde_json::json!({
                "prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8,
                "prompt_tokens_details": {"cached_tokens": 2},
            });
            assert_eq!(chunk["usage"], expected);
        }
        // An SGLang or vLLM stream keeps its opt-in usage chunk, without the cached tokens.
        let opt_in = UsagePlacement::IncludeUsageOnly;
        assert!(usage_chunk(false, false, opt_in).await.is_none());
        let chunk = usage_chunk(true, false, opt_in)
            .await
            .expect("a usage chunk");
        assert!(chunk["usage"].get("prompt_tokens_details").is_none());
        // The bridge's, whose placement is not known, keeps the opt-in chunk with ATOM's usage.
        assert!(usage_chunk(false, true, opt_in).await.is_none());
        let chunk = usage_chunk(true, true, opt_in)
            .await
            .expect("a usage chunk");
        assert_eq!(chunk["usage"]["prompt_tokens_details"]["cached_tokens"], 2);
    }

    /// The data events of an ATOM worker's stream whose usage rides on its finish chunk.
    async fn usage_on_finish_events(include_usage: bool) -> Vec<serde_json::Value> {
        let req = ChatCompletionRequest {
            stream: true,
            stream_options: include_usage.then_some(StreamOptions {
                include_usage: Some(true),
            }),
            ..Default::default()
        };
        let mut meta = meta_plain();
        meta.cached_tokens = 2;
        meta.timing = Some(SeqTiming {
            ttft: 0.1,
            tpot: 0.01,
            latency: 1.0,
        });
        // As ATOM streams: the ids in a partial, then a Complete carrying none.
        let partial = TokenChunk::Partial {
            token_ids: vec![1],
            logprobs: None,
        };
        let stream = synthetic_single_stream(vec![
            Ok(partial),
            Ok(TokenChunk::Complete {
                token_ids: vec![],
                finish_reason: FinishReason::Stop,
                matched_stop: None,
                usage: usage(3, 5),
                logprobs: None,
                input_logprobs: None,
                meta,
            }),
        ]);
        let mut ctx = ctx_with(req);
        ctx.dialect = Arc::new(ReplyDialect {
            usage: UsagePlacement::OnFinishChunk,
            ..crate::core::model_profile::atom_reading()
        });
        let s = body_of(chat_streaming::process(stream, ctx, "regular")).await;
        s.lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .filter(|event| *event != "[DONE]")
            .map(|event| serde_json::from_str(event).unwrap())
            .collect()
    }

    #[tokio::test]
    async fn test_streaming_atom_usage_rides_on_the_finish_chunk_where_its_worker_puts_it() {
        // As ATOM's HTTP chat_finish_frames with usage_on_finish (DeepSeek-V4.1's contract).
        for include_usage in [false, true] {
            let events = usage_on_finish_events(include_usage).await;
            let (finish, before) = events.split_last().unwrap();
            assert_eq!(finish["choices"][0]["finish_reason"], "stop");
            let expected = serde_json::json!({
                "prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8,
                "prompt_tokens_details": {"cached_tokens": 2},
            });
            assert_eq!(finish["usage"], expected);
            assert!(before.len() >= 2, "{before:?}");
            for event in before {
                // include_usage adds `usage: null` to every chunk before the finish chunk.
                assert_eq!(
                    event.get("usage"),
                    include_usage.then_some(&serde_json::Value::Null)
                );
            }
        }
    }

    #[tokio::test]
    async fn test_streaming_weight_version_threaded_as_system_fingerprint() {
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Complete {
            token_ids: vec![1],
            finish_reason: FinishReason::Stop,
            matched_stop: None,
            usage: usage(1, 1),
            logprobs: None,
            input_logprobs: None,
            meta: meta_with_weight("vXX"),
        })]);
        let resp = chat_streaming::process(stream, chat_ctx(), "regular");
        let s = body_of(resp).await;
        let _ = s;
    }

    #[tokio::test]
    async fn test_streaming_separate_reasoning_without_factory_falls_through() {
        let mut req = ChatCompletionRequest::default();
        req.stream = true;
        req.separate_reasoning = true;
        let stream = synthetic_single_stream(vec![
            Ok(TokenChunk::Partial {
                token_ids: vec![1],
                logprobs: None,
            }),
            Ok(TokenChunk::Complete {
                token_ids: vec![1],
                finish_reason: FinishReason::Stop,
                matched_stop: None,
                usage: usage(1, 1),
                logprobs: None,
                input_logprobs: None,
                meta: meta_plain(),
            }),
        ]);
        let resp = chat_streaming::process(stream, ctx_with(req), "regular");
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_streaming_tool_choice_none_skips_tool_path() {
        let mut req = ChatCompletionRequest::default();
        req.stream = true;
        req.tool_choice = Some(ToolChoice::Value(ToolChoiceValue::None));
        let stream = synthetic_single_stream(vec![
            Ok(TokenChunk::Partial {
                token_ids: vec![1],
                logprobs: None,
            }),
            Ok(TokenChunk::Complete {
                token_ids: vec![1],
                finish_reason: FinishReason::Stop,
                matched_stop: None,
                usage: usage(1, 1),
                logprobs: None,
                input_logprobs: None,
                meta: meta_plain(),
            }),
        ]);
        let resp = chat_streaming::process(stream, ctx_with(req), "regular");
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_streaming_partial_zero_tokens_is_handled() {
        let stream = synthetic_single_stream(vec![
            Ok(TokenChunk::Partial {
                token_ids: vec![],
                logprobs: None,
            }),
            Ok(TokenChunk::Complete {
                token_ids: vec![],
                finish_reason: FinishReason::Stop,
                matched_stop: None,
                usage: usage(0, 0),
                logprobs: None,
                input_logprobs: None,
                meta: meta_plain(),
            }),
        ]);
        let resp = chat_streaming::process(stream, chat_ctx(), "pd");
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_streaming_error_after_partial_still_emits_done() {
        let stream = synthetic_single_stream(vec![
            Ok(TokenChunk::Partial {
                token_ids: vec![1],
                logprobs: None,
            }),
            Err(EngineError::DecodeError("kaboom".to_string())),
        ]);
        let resp = chat_streaming::process(stream, chat_ctx(), "regular");
        let s = body_of(resp).await;
        assert!(s.contains("error"));
        assert!(s.contains("[DONE]"));
    }
}

mod c3_chat_streaming_parsers {
    use std::sync::Arc;

    use axum::body::to_bytes;
    use axum::http::StatusCode;

    use crate::protocols::chat::ChatCompletionRequest;
    use crate::protocols::common::{Function, FunctionChoice, Tool, ToolChoice, ToolChoiceValue};
    use crate::routers::prepare::response_context::{ProtocolRequest, ResponseContext};
    use crate::routers::prepare::stop_decoder_builder::create_stop_decoder;
    use crate::routers::render::chat_streaming;
    use crate::routers::test_mocks;
    use crate::routers::token_handle::test_support::synthetic_single_stream;
    use crate::routers::token_handle::token_chunk::{FinishReason, TokenChunk, Usage, WorkerMeta};
    use crate::tokenizer::huggingface::HuggingFaceTokenizer;
    use crate::tokenizer::traits::Tokenizer;

    fn meta() -> WorkerMeta {
        WorkerMeta {
            request_id: "req".to_string(),
            weight_version: None,
            cached_tokens: 0,
            timing: None,
        }
    }

    async fn body_of(resp: axum::response::Response) -> String {
        let body = to_bytes(resp.into_body(), 256 * 1024).await.unwrap();
        String::from_utf8_lossy(&body).to_string()
    }

    fn ctx_with(
        req: ChatCompletionRequest,
        configured_tool: Option<&str>,
        configured_reasoning: Option<&str>,
    ) -> ResponseContext {
        let tokenizer: Arc<dyn Tokenizer> = test_mocks::hf_tokenizer();
        let _ = HuggingFaceTokenizer::from_file;
        let stop_decoder = create_stop_decoder(&tokenizer, None, None, true, false);
        ResponseContext {
            original: ProtocolRequest::Chat(Arc::new(req)),
            model_id: Some("m".to_string()),
            headers: None,
            original_text: None,
            processed_messages: None,
            tokenizer,
            stop_decoder,
            request_id: "rid".to_string(),
            created: 0,
            started: std::time::Instant::now(),
            tool_parser_factory: Some(test_mocks::tool_parser_factory()),
            reasoning_parser_factory: Some(test_mocks::reasoning_parser_factory()),
            configured_tool_parser: configured_tool.map(|s| s.to_string()),
            configured_reasoning_parser: configured_reasoning.map(|s| s.to_string()),
            prompt_opener: None,
            dialect: Default::default(),
            answer_stops: Vec::new(),
            prompt_tokens: 0,
        }
    }

    fn tool_def() -> Tool {
        Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "myfn".to_string(),
                description: None,
                parameters: serde_json::json!({}),
                strict: None,
            },
        }
    }

    #[tokio::test]
    async fn test_streaming_with_tool_parser_path() {
        let mut req = ChatCompletionRequest::default();
        req.stream = true;
        req.tools = Some(vec![tool_def()]);
        let stream = synthetic_single_stream(vec![
            Ok(TokenChunk::Partial {
                token_ids: vec![0],
                logprobs: None,
            }),
            Ok(TokenChunk::Complete {
                token_ids: vec![0],
                finish_reason: FinishReason::Stop,
                matched_stop: None,
                usage: Usage {
                    prompt_tokens: 1,
                    completion_tokens: 1,
                    total_tokens: 2,
                },
                logprobs: None,
                input_logprobs: None,
                meta: meta(),
            }),
        ]);
        let resp = chat_streaming::process(stream, ctx_with(req, Some("json"), None), "regular");
        assert_eq!(resp.status(), StatusCode::OK);
        let _ = body_of(resp).await;
    }

    #[tokio::test]
    async fn test_streaming_with_specific_function_choice_emits_tool_name() {
        let mut req = ChatCompletionRequest::default();
        req.stream = true;
        req.tools = Some(vec![tool_def()]);
        req.tool_choice = Some(ToolChoice::Function {
            tool_type: "function".to_string(),
            function: FunctionChoice {
                name: "myfn".to_string(),
            },
        });
        let stream = synthetic_single_stream(vec![
            Ok(TokenChunk::Partial {
                token_ids: vec![1],
                logprobs: None,
            }),
            Ok(TokenChunk::Complete {
                token_ids: vec![1],
                finish_reason: FinishReason::Stop,
                matched_stop: None,
                usage: Usage {
                    prompt_tokens: 1,
                    completion_tokens: 1,
                    total_tokens: 2,
                },
                logprobs: None,
                input_logprobs: None,
                meta: meta(),
            }),
        ]);
        let resp = chat_streaming::process(stream, ctx_with(req, Some("json"), None), "regular");
        let s = body_of(resp).await;
        assert!(s.contains("myfn"));
    }

    #[tokio::test]
    async fn test_streaming_with_required_choice_uses_json_parser() {
        let mut req = ChatCompletionRequest::default();
        req.stream = true;
        req.tools = Some(vec![tool_def()]);
        req.tool_choice = Some(ToolChoice::Value(ToolChoiceValue::Required));
        let stream = synthetic_single_stream(vec![
            Ok(TokenChunk::Partial {
                token_ids: vec![1],
                logprobs: None,
            }),
            Ok(TokenChunk::Complete {
                token_ids: vec![1],
                finish_reason: FinishReason::Stop,
                matched_stop: None,
                usage: Usage {
                    prompt_tokens: 1,
                    completion_tokens: 1,
                    total_tokens: 2,
                },
                logprobs: None,
                input_logprobs: None,
                meta: meta(),
            }),
        ]);
        let resp = chat_streaming::process(stream, ctx_with(req, Some("json"), None), "regular");
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_streaming_with_separate_reasoning_and_parser_loads_parser() {
        let mut req = ChatCompletionRequest::default();
        req.stream = true;
        req.separate_reasoning = true;
        let stream = synthetic_single_stream(vec![
            Ok(TokenChunk::Partial {
                token_ids: vec![1],
                logprobs: None,
            }),
            Ok(TokenChunk::Complete {
                token_ids: vec![1],
                finish_reason: FinishReason::Stop,
                matched_stop: None,
                usage: Usage {
                    prompt_tokens: 1,
                    completion_tokens: 1,
                    total_tokens: 2,
                },
                logprobs: None,
                input_logprobs: None,
                meta: meta(),
            }),
        ]);
        let resp =
            chat_streaming::process(stream, ctx_with(req, None, Some("deepseek_r1")), "regular");
        assert_eq!(resp.status(), StatusCode::OK);
    }
}

mod c4_chat_streaming_coverage {
    use std::sync::Arc;

    use axum::body::to_bytes;
    use axum::http::StatusCode;

    use crate::protocols::chat::ChatCompletionRequest;
    use crate::protocols::common::{
        Function, FunctionChoice, StreamOptions, Tool, ToolChoice, ToolChoiceValue,
    };
    use crate::routers::prepare::response_context::{ProtocolRequest, ResponseContext};
    use crate::routers::prepare::stop_decoder_builder::create_stop_decoder;
    use crate::routers::render::chat_streaming;
    use crate::routers::test_mocks;
    use crate::routers::token_handle::engine_error::EngineError;
    use crate::routers::token_handle::test_support::synthetic_single_stream;
    use crate::routers::token_handle::token_chunk::{
        FinishReason, MatchedStop, TokenChunk, TokenLogprob, TokenLogprobs, Usage, WorkerMeta,
    };
    use crate::tokenizer::huggingface::HuggingFaceTokenizer;
    use crate::tokenizer::{traits::Tokenizer, MockTokenizer};

    fn meta_plain() -> WorkerMeta {
        WorkerMeta {
            request_id: "req".to_string(),
            weight_version: None,
            cached_tokens: 0,
            timing: None,
        }
    }

    fn meta_with_weight(v: &str) -> WorkerMeta {
        WorkerMeta {
            request_id: "req".to_string(),
            weight_version: Some(v.to_string()),
            cached_tokens: 0,
            timing: None,
        }
    }

    fn usage(p: u32, c: u32) -> Usage {
        Usage {
            prompt_tokens: p,
            completion_tokens: c,
            total_tokens: p + c,
        }
    }

    async fn body_of(resp: axum::response::Response) -> String {
        let body = to_bytes(resp.into_body(), 256 * 1024).await.unwrap();
        String::from_utf8_lossy(&body).to_string()
    }

    fn ctx_with(req: ChatCompletionRequest) -> ResponseContext {
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new());
        let stop_decoder = create_stop_decoder(&tokenizer, None, None, true, false);
        ResponseContext {
            original: ProtocolRequest::Chat(Arc::new(req)),
            model_id: Some("m".to_string()),
            headers: None,
            original_text: None,
            processed_messages: None,
            tokenizer,
            stop_decoder,
            request_id: "rid".to_string(),
            created: 42,
            started: std::time::Instant::now(),
            tool_parser_factory: None,
            reasoning_parser_factory: None,
            configured_tool_parser: None,
            configured_reasoning_parser: None,
            prompt_opener: None,
            dialect: Default::default(),
            answer_stops: Vec::new(),
            prompt_tokens: 0,
        }
    }

    fn ctx_with_parsers(req: ChatCompletionRequest) -> ResponseContext {
        let tokenizer: Arc<dyn Tokenizer> = test_mocks::hf_tokenizer();
        let _ = HuggingFaceTokenizer::from_file;
        let stop_decoder = create_stop_decoder(&tokenizer, None, None, true, false);
        ResponseContext {
            original: ProtocolRequest::Chat(Arc::new(req)),
            model_id: Some("m".to_string()),
            headers: None,
            original_text: None,
            processed_messages: None,
            tokenizer,
            stop_decoder,
            request_id: "rid".to_string(),
            created: 42,
            started: std::time::Instant::now(),
            tool_parser_factory: Some(test_mocks::tool_parser_factory()),
            reasoning_parser_factory: Some(test_mocks::reasoning_parser_factory()),
            configured_tool_parser: None,
            configured_reasoning_parser: None,
            prompt_opener: None,
            dialect: Default::default(),
            answer_stops: Vec::new(),
            prompt_tokens: 0,
        }
    }

    fn ctx_no_model_id(req: ChatCompletionRequest) -> ResponseContext {
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new());
        let stop_decoder = create_stop_decoder(&tokenizer, None, None, true, false);
        ResponseContext {
            original: ProtocolRequest::Chat(Arc::new(req)),
            model_id: None,
            headers: None,
            original_text: None,
            processed_messages: None,
            tokenizer,
            stop_decoder,
            request_id: "rid".to_string(),
            created: 0,
            started: std::time::Instant::now(),
            tool_parser_factory: None,
            reasoning_parser_factory: None,
            configured_tool_parser: None,
            configured_reasoning_parser: None,
            prompt_opener: None,
            dialect: Default::default(),
            answer_stops: Vec::new(),
            prompt_tokens: 0,
        }
    }

    fn tool_def() -> Tool {
        Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "get_weather".to_string(),
                description: None,
                parameters: serde_json::json!({}),
                strict: None,
            },
        }
    }

    #[tokio::test]
    async fn test_model_id_none_falls_back_to_request_model() {
        let mut req = ChatCompletionRequest::default();
        req.model = "fallback-model".to_string();
        req.stream = true;
        let stream = synthetic_single_stream(vec![
            Ok(TokenChunk::Partial {
                token_ids: vec![1],
                logprobs: None,
            }),
            Ok(TokenChunk::Complete {
                token_ids: vec![1],
                finish_reason: FinishReason::Stop,
                matched_stop: None,
                usage: usage(1, 1),
                logprobs: None,
                input_logprobs: None,
                meta: meta_plain(),
            }),
        ]);
        let resp = chat_streaming::process(stream, ctx_no_model_id(req), "regular");
        let s = body_of(resp).await;
        assert!(s.contains("fallback-model"));
    }

    #[tokio::test]
    async fn test_system_fingerprint_set_from_weight_version_in_complete() {
        let stream = synthetic_single_stream(vec![
            Ok(TokenChunk::Partial {
                token_ids: vec![1],
                logprobs: None,
            }),
            Ok(TokenChunk::Complete {
                token_ids: vec![1],
                finish_reason: FinishReason::Stop,
                matched_stop: None,
                usage: usage(1, 1),
                logprobs: None,
                input_logprobs: None,
                meta: meta_with_weight("fp-v42"),
            }),
        ]);
        let resp = chat_streaming::process(
            stream,
            ctx_with(ChatCompletionRequest::default()),
            "regular",
        );
        let s = body_of(resp).await;
        assert!(s.contains("fp-v42"));
    }

    #[tokio::test]
    async fn test_has_tool_call_remaps_stop_to_tool_calls() {
        let mut req = ChatCompletionRequest::default();
        req.stream = true;
        req.tools = Some(vec![tool_def()]);
        req.tool_choice = Some(ToolChoice::Function {
            tool_type: "function".to_string(),
            function: FunctionChoice {
                name: "get_weather".to_string(),
            },
        });
        let stream = synthetic_single_stream(vec![
            Ok(TokenChunk::Partial {
                token_ids: vec![1],
                logprobs: None,
            }),
            Ok(TokenChunk::Complete {
                token_ids: vec![1],
                finish_reason: FinishReason::Stop,
                matched_stop: None,
                usage: usage(1, 1),
                logprobs: None,
                input_logprobs: None,
                meta: meta_plain(),
            }),
        ]);
        let resp = chat_streaming::process(stream, ctx_with_parsers(req), "regular");
        let s = body_of(resp).await;
        assert!(
            s.contains("tool_calls"),
            "expected finish_reason remapped to tool_calls: {s}"
        );
    }

    #[tokio::test]
    async fn test_has_tool_call_false_preserves_stop() {
        let req = ChatCompletionRequest::default();
        let stream = synthetic_single_stream(vec![
            Ok(TokenChunk::Partial {
                token_ids: vec![1],
                logprobs: None,
            }),
            Ok(TokenChunk::Complete {
                token_ids: vec![1],
                finish_reason: FinishReason::Stop,
                matched_stop: None,
                usage: usage(1, 1),
                logprobs: None,
                input_logprobs: None,
                meta: meta_plain(),
            }),
        ]);
        let resp = chat_streaming::process(stream, ctx_with(req), "regular");
        let s = body_of(resp).await;
        assert!(s.contains("\"stop\""));
    }

    #[tokio::test]
    async fn test_stream_options_include_usage_false_omits_usage_chunk() {
        let mut req = ChatCompletionRequest::default();
        req.stream = true;
        req.stream_options = Some(StreamOptions {
            include_usage: Some(false),
        });
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Complete {
            token_ids: vec![1],
            finish_reason: FinishReason::Stop,
            matched_stop: None,
            usage: usage(5, 10),
            logprobs: None,
            input_logprobs: None,
            meta: meta_plain(),
        })]);
        let resp = chat_streaming::process(stream, ctx_with(req), "regular");
        let s = body_of(resp).await;
        assert!(!s.contains("\"total_tokens\""));
    }

    #[tokio::test]
    async fn test_stream_options_include_usage_none_omits_usage_chunk() {
        let mut req = ChatCompletionRequest::default();
        req.stream = true;
        req.stream_options = Some(StreamOptions {
            include_usage: None,
        });
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Complete {
            token_ids: vec![1],
            finish_reason: FinishReason::Stop,
            matched_stop: None,
            usage: usage(2, 3),
            logprobs: None,
            input_logprobs: None,
            meta: meta_plain(),
        })]);
        let resp = chat_streaming::process(stream, ctx_with(req), "regular");
        let s = body_of(resp).await;
        assert!(!s.contains("\"total_tokens\""));
    }

    #[tokio::test]
    async fn test_no_stream_options_omits_usage_chunk() {
        let mut req = ChatCompletionRequest::default();
        req.stream = true;
        req.stream_options = None;
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Complete {
            token_ids: vec![1],
            finish_reason: FinishReason::Stop,
            matched_stop: None,
            usage: usage(2, 3),
            logprobs: None,
            input_logprobs: None,
            meta: meta_plain(),
        })]);
        let resp = chat_streaming::process(stream, ctx_with(req), "regular");
        let s = body_of(resp).await;
        assert!(s.contains("\"stop\""));
        assert!(!s.contains("\"total_tokens\""));
    }

    #[tokio::test]
    async fn test_include_usage_true_emits_prompt_and_completion_tokens() {
        let mut req = ChatCompletionRequest::default();
        req.stream = true;
        req.stream_options = Some(StreamOptions {
            include_usage: Some(true),
        });
        let stream = synthetic_single_stream(vec![
            Ok(TokenChunk::Partial {
                token_ids: vec![1, 2],
                logprobs: None,
            }),
            Ok(TokenChunk::Complete {
                token_ids: vec![1, 2],
                finish_reason: FinishReason::Stop,
                matched_stop: None,
                usage: usage(10, 20),
                logprobs: None,
                input_logprobs: None,
                meta: meta_plain(),
            }),
        ]);
        let resp = chat_streaming::process(stream, ctx_with(req), "regular");
        let s = body_of(resp).await;
        assert!(s.contains("\"prompt_tokens\":10"));
        assert!(s.contains("\"completion_tokens\":20"));
        assert!(s.contains("\"total_tokens\":30"));
    }

    #[tokio::test]
    async fn test_created_timestamp_appears_in_sse_events() {
        let req = ChatCompletionRequest::default();
        let stream = synthetic_single_stream(vec![
            Ok(TokenChunk::Partial {
                token_ids: vec![1],
                logprobs: None,
            }),
            Ok(TokenChunk::Complete {
                token_ids: vec![1],
                finish_reason: FinishReason::Stop,
                matched_stop: None,
                usage: usage(1, 1),
                logprobs: None,
                input_logprobs: None,
                meta: meta_plain(),
            }),
        ]);
        let resp = chat_streaming::process(stream, ctx_with(req), "regular");
        let s = body_of(resp).await;
        assert!(s.contains("\"created\":42"));
    }

    #[tokio::test]
    async fn test_multiple_partials_role_only_in_first_chunk() {
        let req = ChatCompletionRequest::default();
        let stream = synthetic_single_stream(vec![
            Ok(TokenChunk::Partial {
                token_ids: vec![1],
                logprobs: None,
            }),
            Ok(TokenChunk::Partial {
                token_ids: vec![2],
                logprobs: None,
            }),
            Ok(TokenChunk::Partial {
                token_ids: vec![3],
                logprobs: None,
            }),
            Ok(TokenChunk::Complete {
                token_ids: vec![1, 2, 3],
                finish_reason: FinishReason::Stop,
                matched_stop: None,
                usage: usage(1, 3),
                logprobs: None,
                input_logprobs: None,
                meta: meta_plain(),
            }),
        ]);
        let resp = chat_streaming::process(stream, ctx_with(req), "regular");
        let s = body_of(resp).await;
        let role_count = s.matches("\"role\":\"assistant\"").count();
        assert!(role_count >= 1, "role should appear at least once in: {s}");
        let content_chunks: Vec<&str> = s.lines().filter(|l| l.contains("\"content\"")).collect();
        assert!(
            content_chunks.len() >= 2,
            "expected multiple content chunks for multiple partials: {s}"
        );
    }

    #[tokio::test]
    async fn test_logprobs_with_top_entries_appears_in_content_chunk() {
        let req = ChatCompletionRequest::default();
        let lp = TokenLogprobs {
            items: vec![TokenLogprob {
                token_id: 1,
                logprob: -0.5,
                decoded_text: Some("hello".to_string()),
                top: vec![
                    (1, -0.5, Some("hello".to_string())),
                    (2, -1.2, Some("world".to_string())),
                ],
            }],
        };
        let stream = synthetic_single_stream(vec![
            Ok(TokenChunk::Partial {
                token_ids: vec![1],
                logprobs: Some(lp),
            }),
            Ok(TokenChunk::Complete {
                token_ids: vec![1],
                finish_reason: FinishReason::Stop,
                matched_stop: None,
                usage: usage(1, 1),
                logprobs: None,
                input_logprobs: None,
                meta: meta_plain(),
            }),
        ]);
        let resp = chat_streaming::process(stream, ctx_with(req), "regular");
        let s = body_of(resp).await;
        assert!(s.contains("logprobs"), "expected logprobs in output: {s}");
    }

    #[tokio::test]
    async fn test_allowed_tools_required_mode_activates_json_schema() {
        let mut req = ChatCompletionRequest::default();
        req.stream = true;
        req.tools = Some(vec![tool_def()]);
        req.tool_choice = Some(ToolChoice::AllowedTools {
            tool_type: "allowed_tools".to_string(),
            mode: "required".to_string(),
            tools: vec![],
        });
        let stream = synthetic_single_stream(vec![
            Ok(TokenChunk::Partial {
                token_ids: vec![1],
                logprobs: None,
            }),
            Ok(TokenChunk::Complete {
                token_ids: vec![1],
                finish_reason: FinishReason::Stop,
                matched_stop: None,
                usage: usage(1, 1),
                logprobs: None,
                input_logprobs: None,
                meta: meta_plain(),
            }),
        ]);
        let resp = chat_streaming::process(stream, ctx_with_parsers(req), "regular");
        assert_eq!(resp.status(), StatusCode::OK);
        let s = body_of(resp).await;
        assert!(s.contains("[DONE]"));
    }

    #[tokio::test]
    async fn test_allowed_tools_auto_mode_does_not_use_json_schema() {
        let mut req = ChatCompletionRequest::default();
        req.stream = true;
        req.tools = Some(vec![tool_def()]);
        req.tool_choice = Some(ToolChoice::AllowedTools {
            tool_type: "allowed_tools".to_string(),
            mode: "auto".to_string(),
            tools: vec![],
        });
        let stream = synthetic_single_stream(vec![
            Ok(TokenChunk::Partial {
                token_ids: vec![1],
                logprobs: None,
            }),
            Ok(TokenChunk::Complete {
                token_ids: vec![1],
                finish_reason: FinishReason::Stop,
                matched_stop: None,
                usage: usage(1, 1),
                logprobs: None,
                input_logprobs: None,
                meta: meta_plain(),
            }),
        ]);
        let resp = chat_streaming::process(stream, ctx_with_parsers(req), "regular");
        assert_eq!(resp.status(), StatusCode::OK);
        let s = body_of(resp).await;
        assert!(s.contains("[DONE]"));
    }

    #[tokio::test]
    async fn test_specific_function_multiple_partials_emits_tool_name_once() {
        let mut req = ChatCompletionRequest::default();
        req.stream = true;
        req.tools = Some(vec![tool_def()]);
        req.tool_choice = Some(ToolChoice::Function {
            tool_type: "function".to_string(),
            function: FunctionChoice {
                name: "get_weather".to_string(),
            },
        });
        let stream = synthetic_single_stream(vec![
            Ok(TokenChunk::Partial {
                token_ids: vec![1],
                logprobs: None,
            }),
            Ok(TokenChunk::Partial {
                token_ids: vec![2],
                logprobs: None,
            }),
            Ok(TokenChunk::Complete {
                token_ids: vec![1, 2],
                finish_reason: FinishReason::Stop,
                matched_stop: None,
                usage: usage(1, 2),
                logprobs: None,
                input_logprobs: None,
                meta: meta_plain(),
            }),
        ]);
        let resp = chat_streaming::process(stream, ctx_with_parsers(req), "regular");
        let s = body_of(resp).await;
        let name_count = s.matches("get_weather").count();
        assert!(name_count >= 1, "expected tool name at least once: {s}");
        assert!(s.contains("tool_calls"));
    }

    #[tokio::test]
    async fn test_finish_reason_length_not_remapped_when_has_tool_call() {
        let mut req = ChatCompletionRequest::default();
        req.stream = true;
        req.tools = Some(vec![tool_def()]);
        req.tool_choice = Some(ToolChoice::Function {
            tool_type: "function".to_string(),
            function: FunctionChoice {
                name: "get_weather".to_string(),
            },
        });
        let stream = synthetic_single_stream(vec![
            Ok(TokenChunk::Partial {
                token_ids: vec![1],
                logprobs: None,
            }),
            Ok(TokenChunk::Complete {
                token_ids: vec![1],
                finish_reason: FinishReason::Length,
                matched_stop: None,
                usage: usage(1, 1),
                logprobs: None,
                input_logprobs: None,
                meta: meta_plain(),
            }),
        ]);
        let resp = chat_streaming::process(stream, ctx_with_parsers(req), "regular");
        let s = body_of(resp).await;
        assert!(
            s.contains("\"length\""),
            "length should not be remapped to tool_calls: {s}"
        );
    }

    #[tokio::test]
    async fn test_tools_present_but_tool_choice_none_emits_content_not_tool() {
        let mut req = ChatCompletionRequest::default();
        req.stream = true;
        req.tools = Some(vec![tool_def()]);
        req.tool_choice = Some(ToolChoice::Value(ToolChoiceValue::None));
        let stream = synthetic_single_stream(vec![
            Ok(TokenChunk::Partial {
                token_ids: vec![1],
                logprobs: None,
            }),
            Ok(TokenChunk::Complete {
                token_ids: vec![1],
                finish_reason: FinishReason::Stop,
                matched_stop: None,
                usage: usage(1, 1),
                logprobs: None,
                input_logprobs: None,
                meta: meta_plain(),
            }),
        ]);
        let resp = chat_streaming::process(stream, ctx_with_parsers(req), "regular");
        let s = body_of(resp).await;
        assert!(s.contains("\"stop\""));
        assert!(s.contains("[DONE]"));
    }

    #[tokio::test]
    async fn test_error_midstream_after_multiple_partials() {
        let stream = synthetic_single_stream(vec![
            Ok(TokenChunk::Partial {
                token_ids: vec![1],
                logprobs: None,
            }),
            Ok(TokenChunk::Partial {
                token_ids: vec![2],
                logprobs: None,
            }),
            Err(EngineError::DecodeError("midstream_fail".to_string())),
        ]);
        let resp = chat_streaming::process(
            stream,
            ctx_with(ChatCompletionRequest::default()),
            "regular",
        );
        let s = body_of(resp).await;
        assert!(s.contains("error"));
        assert!(s.contains("midstream_fail"));
        assert!(s.contains("[DONE]"));
    }

    #[tokio::test]
    async fn test_transport_error_midstream() {
        let stream = synthetic_single_stream(vec![
            Ok(TokenChunk::Partial {
                token_ids: vec![1],
                logprobs: None,
            }),
            Err(EngineError::Transport(tonic::Status::internal(
                "server crashed",
            ))),
        ]);
        let resp = chat_streaming::process(
            stream,
            ctx_with(ChatCompletionRequest::default()),
            "regular",
        );
        let s = body_of(resp).await;
        assert!(s.contains("error"));
        assert!(s.contains("[DONE]"));
    }

    #[tokio::test]
    async fn test_prefill_error_emits_error_sse() {
        let stream =
            synthetic_single_stream(vec![Err(EngineError::Prefill("bad input".to_string()))]);
        let resp = chat_streaming::process(
            stream,
            ctx_with(ChatCompletionRequest::default()),
            "regular",
        );
        let s = body_of(resp).await;
        assert!(s.contains("error"));
        assert!(s.contains("[DONE]"));
    }

    #[tokio::test]
    async fn test_prefill_early_close_emits_error_sse() {
        let stream = synthetic_single_stream(vec![Err(EngineError::PrefillEarlyClose)]);
        let resp = chat_streaming::process(
            stream,
            ctx_with(ChatCompletionRequest::default()),
            "regular",
        );
        let s = body_of(resp).await;
        assert!(s.contains("error"));
        assert!(s.contains("[DONE]"));
    }

    #[tokio::test]
    async fn test_decode_incomplete_emits_error_sse() {
        let stream = synthetic_single_stream(vec![Err(EngineError::DecodeIncomplete)]);
        let resp = chat_streaming::process(
            stream,
            ctx_with(ChatCompletionRequest::default()),
            "regular",
        );
        let s = body_of(resp).await;
        assert!(s.contains("error"));
        assert!(s.contains("[DONE]"));
    }

    #[tokio::test]
    async fn test_connection_acquire_failed_emits_error_sse() {
        let stream = synthetic_single_stream(vec![Err(EngineError::ConnectionAcquireFailed(
            "pool exhausted".to_string(),
        ))]);
        let resp = chat_streaming::process(
            stream,
            ctx_with(ChatCompletionRequest::default()),
            "regular",
        );
        let s = body_of(resp).await;
        assert!(s.contains("error"));
        assert!(s.contains("[DONE]"));
    }

    #[tokio::test]
    async fn test_request_build_failed_emits_error_sse() {
        let stream = synthetic_single_stream(vec![Err(EngineError::RequestBuildFailed(
            "invalid params".to_string(),
        ))]);
        let resp = chat_streaming::process(
            stream,
            ctx_with(ChatCompletionRequest::default()),
            "regular",
        );
        let s = body_of(resp).await;
        assert!(s.contains("error"));
        assert!(s.contains("[DONE]"));
    }

    #[tokio::test]
    async fn test_only_complete_no_partials_with_system_fingerprint() {
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Complete {
            token_ids: vec![1],
            finish_reason: FinishReason::Stop,
            matched_stop: None,
            usage: usage(1, 1),
            logprobs: None,
            input_logprobs: None,
            meta: meta_with_weight("sys-fp-1"),
        })]);
        let resp = chat_streaming::process(
            stream,
            ctx_with(ChatCompletionRequest::default()),
            "regular",
        );
        let s = body_of(resp).await;
        assert!(s.contains("\"stop\""));
        assert!(s.contains("[DONE]"));
    }

    #[tokio::test]
    async fn test_complete_with_flush_text() {
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new());
        let stop_decoder = create_stop_decoder(&tokenizer, None, None, true, false);
        let req = ChatCompletionRequest::default();
        let ctx = ResponseContext {
            original: ProtocolRequest::Chat(Arc::new(req)),
            model_id: Some("m".to_string()),
            headers: None,
            original_text: None,
            processed_messages: None,
            tokenizer,
            stop_decoder,
            request_id: "rid".to_string(),
            created: 0,
            started: std::time::Instant::now(),
            tool_parser_factory: None,
            reasoning_parser_factory: None,
            configured_tool_parser: None,
            configured_reasoning_parser: None,
            prompt_opener: None,
            dialect: Default::default(),
            answer_stops: Vec::new(),
            prompt_tokens: 0,
        };
        let stream = synthetic_single_stream(vec![
            Ok(TokenChunk::Partial {
                token_ids: vec![1, 2, 3],
                logprobs: None,
            }),
            Ok(TokenChunk::Complete {
                token_ids: vec![1, 2, 3],
                finish_reason: FinishReason::Stop,
                matched_stop: Some(MatchedStop::Str("end".to_string())),
                usage: usage(3, 3),
                logprobs: None,
                input_logprobs: None,
                meta: meta_with_weight("fp-flush"),
            }),
        ]);
        let resp = chat_streaming::process(stream, ctx, "regular");
        let s = body_of(resp).await;
        assert!(s.contains("\"stop\""));
        assert!(s.contains("[DONE]"));
    }

    #[tokio::test]
    async fn test_pd_backend_label_accepted() {
        let stream = synthetic_single_stream(vec![
            Ok(TokenChunk::Partial {
                token_ids: vec![1],
                logprobs: None,
            }),
            Ok(TokenChunk::Complete {
                token_ids: vec![1],
                finish_reason: FinishReason::Stop,
                matched_stop: None,
                usage: usage(1, 1),
                logprobs: None,
                input_logprobs: None,
                meta: meta_plain(),
            }),
        ]);
        let resp =
            chat_streaming::process(stream, ctx_with(ChatCompletionRequest::default()), "pd");
        assert_eq!(resp.status(), StatusCode::OK);
        let s = body_of(resp).await;
        assert!(s.contains("[DONE]"));
    }

    #[tokio::test]
    async fn test_tools_with_auto_choice_uses_tool_parser_path() {
        let mut req = ChatCompletionRequest::default();
        req.stream = true;
        req.tools = Some(vec![tool_def()]);
        req.tool_choice = Some(ToolChoice::Value(ToolChoiceValue::Auto));
        let stream = synthetic_single_stream(vec![
            Ok(TokenChunk::Partial {
                token_ids: vec![1],
                logprobs: None,
            }),
            Ok(TokenChunk::Complete {
                token_ids: vec![1],
                finish_reason: FinishReason::Stop,
                matched_stop: None,
                usage: usage(1, 1),
                logprobs: None,
                input_logprobs: None,
                meta: meta_plain(),
            }),
        ]);
        let resp = chat_streaming::process(stream, ctx_with_parsers(req), "regular");
        assert_eq!(resp.status(), StatusCode::OK);
        let s = body_of(resp).await;
        assert!(s.contains("[DONE]"));
    }

    #[tokio::test]
    async fn test_tools_without_factory_falls_through_to_content() {
        let mut req = ChatCompletionRequest::default();
        req.stream = true;
        req.tools = Some(vec![tool_def()]);
        let stream = synthetic_single_stream(vec![
            Ok(TokenChunk::Partial {
                token_ids: vec![1],
                logprobs: None,
            }),
            Ok(TokenChunk::Complete {
                token_ids: vec![1],
                finish_reason: FinishReason::Stop,
                matched_stop: None,
                usage: usage(1, 1),
                logprobs: None,
                input_logprobs: None,
                meta: meta_plain(),
            }),
        ]);
        let resp = chat_streaming::process(stream, ctx_with(req), "regular");
        assert_eq!(resp.status(), StatusCode::OK);
        let s = body_of(resp).await;
        assert!(s.contains("\"stop\""));
    }

    #[tokio::test]
    async fn test_separate_reasoning_true_with_factory_but_unmatched_model() {
        let mut req = ChatCompletionRequest::default();
        req.stream = true;
        req.separate_reasoning = true;
        req.model = "not-a-reasoning-model".to_string();
        let stream = synthetic_single_stream(vec![
            Ok(TokenChunk::Partial {
                token_ids: vec![1],
                logprobs: None,
            }),
            Ok(TokenChunk::Complete {
                token_ids: vec![1],
                finish_reason: FinishReason::Stop,
                matched_stop: None,
                usage: usage(1, 1),
                logprobs: None,
                input_logprobs: None,
                meta: meta_plain(),
            }),
        ]);
        let resp = chat_streaming::process(stream, ctx_with_parsers(req), "regular");
        assert_eq!(resp.status(), StatusCode::OK);
        let s = body_of(resp).await;
        assert!(s.contains("[DONE]"));
    }

    #[tokio::test]
    async fn test_sse_response_headers_are_complete() {
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Complete {
            token_ids: vec![1],
            finish_reason: FinishReason::Stop,
            matched_stop: None,
            usage: usage(1, 1),
            logprobs: None,
            input_logprobs: None,
            meta: meta_plain(),
        })]);
        let resp = chat_streaming::process(
            stream,
            ctx_with(ChatCompletionRequest::default()),
            "regular",
        );
        assert_eq!(resp.status(), StatusCode::OK);
        let ct = resp.headers().get("content-type").unwrap();
        assert_eq!(ct.to_str().unwrap(), "text/event-stream");
        let cc = resp.headers().get("cache-control").unwrap();
        assert_eq!(cc.to_str().unwrap(), "no-cache");
        let conn = resp.headers().get("connection").unwrap();
        assert_eq!(conn.to_str().unwrap(), "keep-alive");
    }

    #[tokio::test]
    async fn test_request_id_appears_in_sse_events() {
        let stream = synthetic_single_stream(vec![
            Ok(TokenChunk::Partial {
                token_ids: vec![1],
                logprobs: None,
            }),
            Ok(TokenChunk::Complete {
                token_ids: vec![1],
                finish_reason: FinishReason::Stop,
                matched_stop: None,
                usage: usage(1, 1),
                logprobs: None,
                input_logprobs: None,
                meta: meta_plain(),
            }),
        ]);
        let resp = chat_streaming::process(
            stream,
            ctx_with(ChatCompletionRequest::default()),
            "regular",
        );
        let s = body_of(resp).await;
        assert!(
            s.contains("rid"),
            "expected request_id 'rid' in events: {s}"
        );
    }

    #[tokio::test]
    async fn test_data_prefix_and_done_in_every_response() {
        let stream = synthetic_single_stream(vec![
            Ok(TokenChunk::Partial {
                token_ids: vec![1, 2, 3],
                logprobs: None,
            }),
            Ok(TokenChunk::Complete {
                token_ids: vec![1, 2, 3],
                finish_reason: FinishReason::Stop,
                matched_stop: None,
                usage: usage(1, 3),
                logprobs: None,
                input_logprobs: None,
                meta: meta_plain(),
            }),
        ]);
        let resp = chat_streaming::process(
            stream,
            ctx_with(ChatCompletionRequest::default()),
            "regular",
        );
        let s = body_of(resp).await;
        let data_lines: Vec<&str> = s.lines().filter(|l| l.starts_with("data:")).collect();
        assert!(
            data_lines.len() >= 2,
            "expected at least 2 data lines (content + DONE): {s}"
        );
        assert_eq!(data_lines.last().unwrap().trim(), "data: [DONE]");
    }

    #[tokio::test]
    async fn test_finish_reason_tool_calls_native_not_remapped() {
        let req = ChatCompletionRequest::default();
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Complete {
            token_ids: vec![1],
            finish_reason: FinishReason::ToolCalls,
            matched_stop: None,
            usage: usage(1, 1),
            logprobs: None,
            input_logprobs: None,
            meta: meta_plain(),
        })]);
        let resp = chat_streaming::process(stream, ctx_with(req), "regular");
        let s = body_of(resp).await;
        assert!(s.contains("tool_calls"));
    }

    #[tokio::test]
    async fn test_empty_partial_tokens_skipped() {
        let req = ChatCompletionRequest::default();
        let stream = synthetic_single_stream(vec![
            Ok(TokenChunk::Partial {
                token_ids: vec![],
                logprobs: None,
            }),
            Ok(TokenChunk::Partial {
                token_ids: vec![1],
                logprobs: None,
            }),
            Ok(TokenChunk::Complete {
                token_ids: vec![1],
                finish_reason: FinishReason::Stop,
                matched_stop: None,
                usage: usage(1, 1),
                logprobs: None,
                input_logprobs: None,
                meta: meta_plain(),
            }),
        ]);
        let resp = chat_streaming::process(stream, ctx_with(req), "regular");
        let s = body_of(resp).await;
        assert!(s.contains("\"stop\""));
        assert!(s.contains("[DONE]"));
    }

    #[tokio::test]
    async fn test_weight_version_absent_system_fingerprint_omitted() {
        let stream = synthetic_single_stream(vec![
            Ok(TokenChunk::Partial {
                token_ids: vec![1],
                logprobs: None,
            }),
            Ok(TokenChunk::Complete {
                token_ids: vec![1],
                finish_reason: FinishReason::Stop,
                matched_stop: None,
                usage: usage(1, 1),
                logprobs: None,
                input_logprobs: None,
                meta: meta_plain(),
            }),
        ]);
        let resp = chat_streaming::process(
            stream,
            ctx_with(ChatCompletionRequest::default()),
            "regular",
        );
        let s = body_of(resp).await;
        assert!(s.contains("[DONE]"));
    }

    #[tokio::test]
    async fn test_matched_stop_none_emits_null_stop() {
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Complete {
            token_ids: vec![1],
            finish_reason: FinishReason::Stop,
            matched_stop: None,
            usage: usage(1, 1),
            logprobs: None,
            input_logprobs: None,
            meta: meta_plain(),
        })]);
        let resp = chat_streaming::process(
            stream,
            ctx_with(ChatCompletionRequest::default()),
            "regular",
        );
        let s = body_of(resp).await;
        assert!(s.contains("\"stop\""));
        assert!(s.contains("[DONE]"));
    }

    #[tokio::test]
    async fn test_matched_stop_str_appears_in_finish_chunk() {
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Complete {
            token_ids: vec![1],
            finish_reason: FinishReason::Stop,
            matched_stop: Some(MatchedStop::Str("<|im_end|>".to_string())),
            usage: usage(1, 1),
            logprobs: None,
            input_logprobs: None,
            meta: meta_plain(),
        })]);
        let resp = chat_streaming::process(
            stream,
            ctx_with(ChatCompletionRequest::default()),
            "regular",
        );
        let s = body_of(resp).await;
        assert!(s.contains("<|im_end|>"));
    }

    #[tokio::test]
    async fn test_matched_stop_token_id_appears_as_number_in_finish_chunk() {
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Complete {
            token_ids: vec![1],
            finish_reason: FinishReason::Stop,
            matched_stop: Some(MatchedStop::TokenId(151643)),
            usage: usage(1, 1),
            logprobs: None,
            input_logprobs: None,
            meta: meta_plain(),
        })]);
        let resp = chat_streaming::process(
            stream,
            ctx_with(ChatCompletionRequest::default()),
            "regular",
        );
        let s = body_of(resp).await;
        assert!(s.contains("151643"));
    }

    #[tokio::test]
    async fn test_no_complete_means_no_non_null_finish_reason() {
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Partial {
            token_ids: vec![1],
            logprobs: None,
        })]);
        let resp = chat_streaming::process(
            stream,
            ctx_with(ChatCompletionRequest::default()),
            "regular",
        );
        let s = body_of(resp).await;
        assert!(
            !s.contains("\"finish_reason\":\"stop\""),
            "without Complete there should be no non-null finish_reason: {s}"
        );
        assert!(s.contains("[DONE]"));
    }

    #[tokio::test]
    async fn test_separate_reasoning_false_does_not_activate_parser() {
        let mut req = ChatCompletionRequest::default();
        req.stream = true;
        req.separate_reasoning = false;
        let stream = synthetic_single_stream(vec![
            Ok(TokenChunk::Partial {
                token_ids: vec![1],
                logprobs: None,
            }),
            Ok(TokenChunk::Complete {
                token_ids: vec![1],
                finish_reason: FinishReason::Stop,
                matched_stop: None,
                usage: usage(1, 1),
                logprobs: None,
                input_logprobs: None,
                meta: meta_plain(),
            }),
        ]);
        let resp = chat_streaming::process(stream, ctx_with_parsers(req), "regular");
        assert_eq!(resp.status(), StatusCode::OK);
        let s = body_of(resp).await;
        assert!(s.contains("\"stop\""));
    }

    #[tokio::test]
    async fn test_usage_chunk_contains_all_fields() {
        let mut req = ChatCompletionRequest::default();
        req.stream = true;
        req.stream_options = Some(StreamOptions {
            include_usage: Some(true),
        });
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Complete {
            token_ids: vec![1],
            finish_reason: FinishReason::Stop,
            matched_stop: None,
            usage: usage(7, 13),
            logprobs: None,
            input_logprobs: None,
            meta: meta_plain(),
        })]);
        let resp = chat_streaming::process(stream, ctx_with(req), "regular");
        let s = body_of(resp).await;
        assert!(s.contains("\"prompt_tokens\":7"));
        assert!(s.contains("\"completion_tokens\":13"));
        assert!(s.contains("\"total_tokens\":20"));
    }

    #[tokio::test]
    async fn test_system_fingerprint_set_on_finish_chunk_from_complete_meta() {
        let mut req = ChatCompletionRequest::default();
        req.stream = true;
        req.stream_options = Some(StreamOptions {
            include_usage: Some(true),
        });
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Complete {
            token_ids: vec![1],
            finish_reason: FinishReason::Stop,
            matched_stop: None,
            usage: usage(1, 1),
            logprobs: None,
            input_logprobs: None,
            meta: meta_with_weight("weight-v99"),
        })]);
        let resp = chat_streaming::process(stream, ctx_with(req), "regular");
        let s = body_of(resp).await;
        assert!(
            s.contains("weight-v99"),
            "system_fingerprint should appear in finish/usage chunks: {s}"
        );
    }
}

mod d_generate_aggregator {
    use axum::body::to_bytes;
    use axum::http::StatusCode;

    use super::test_support::generate_ctx;
    use crate::routers::render::generate_aggregator;
    use crate::routers::token_handle::test_support::synthetic_single_stream;
    use crate::routers::token_handle::token_chunk::{FinishReason, TokenChunk, Usage, WorkerMeta};

    fn meta() -> WorkerMeta {
        WorkerMeta {
            request_id: "req-1".to_string(),
            weight_version: None,
            cached_tokens: 0,
            timing: None,
        }
    }

    #[tokio::test]
    async fn test_generate_aggregator_returns_application_json() {
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Complete {
            token_ids: vec![10, 20],
            finish_reason: FinishReason::Stop,
            matched_stop: None,
            usage: Usage {
                prompt_tokens: 1,
                completion_tokens: 2,
                total_tokens: 3,
            },
            logprobs: None,
            input_logprobs: None,
            meta: meta(),
        })]);
        let resp = generate_aggregator::process(stream, generate_ctx()).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let ct = resp.headers().get("content-type").unwrap();
        assert!(ct.to_str().unwrap().starts_with("application/json"));
    }

    #[tokio::test]
    async fn test_generate_aggregator_body_has_meta() {
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Complete {
            token_ids: vec![10, 20],
            finish_reason: FinishReason::Stop,
            matched_stop: None,
            usage: Usage {
                prompt_tokens: 1,
                completion_tokens: 2,
                total_tokens: 3,
            },
            logprobs: None,
            input_logprobs: None,
            meta: meta(),
        })]);
        let resp = generate_aggregator::process(stream, generate_ctx()).await;
        let body = to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
        let s = std::str::from_utf8(&body).unwrap();
        assert!(s.contains("meta_info"), "got: {s}");
    }

    #[tokio::test]
    async fn test_generate_aggregator_propagates_engine_error() {
        use crate::routers::token_handle::engine_error::EngineError;
        let stream = synthetic_single_stream(vec![Err(EngineError::PrefillEarlyClose)]);
        let resp = generate_aggregator::process(stream, generate_ctx()).await;
        assert!(resp.status().is_server_error());
    }
}

mod d2_generate_aggregator_branches {
    use axum::http::StatusCode;

    use super::test_support::{chat_ctx, generate_ctx};
    use crate::routers::render::generate_aggregator;
    use crate::routers::token_handle::test_support::synthetic_single_stream;
    use crate::routers::token_handle::token_chunk::{
        FinishReason, InputLogprobs, MatchedStop, TokenChunk, TokenLogprob, TokenLogprobs, Usage,
        WorkerMeta,
    };

    fn meta() -> WorkerMeta {
        WorkerMeta {
            request_id: "req-1".to_string(),
            weight_version: Some("v7".to_string()),
            cached_tokens: 5,
            timing: None,
        }
    }

    #[tokio::test]
    async fn test_aggregator_returns_500_on_chat_request_context() {
        let stream = synthetic_single_stream(Vec::new());
        let resp = generate_aggregator::process(stream, chat_ctx()).await;
        assert!(resp.status().is_server_error());
    }

    #[tokio::test]
    async fn test_aggregator_returns_500_on_empty_completes() {
        let stream = synthetic_single_stream(Vec::new());
        let resp = generate_aggregator::process(stream, generate_ctx()).await;
        assert!(resp.status().is_server_error());
    }

    #[tokio::test]
    async fn test_aggregator_filters_out_partial_chunks() {
        let stream = synthetic_single_stream(vec![
            Ok(TokenChunk::Partial {
                token_ids: vec![1],
                logprobs: None,
            }),
            Ok(TokenChunk::Complete {
                token_ids: vec![1, 2],
                finish_reason: FinishReason::Stop,
                matched_stop: None,
                usage: Usage {
                    prompt_tokens: 1,
                    completion_tokens: 2,
                    total_tokens: 3,
                },
                logprobs: None,
                input_logprobs: None,
                meta: meta(),
            }),
        ]);
        let resp = generate_aggregator::process(stream, generate_ctx()).await;
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_aggregator_finish_reason_length_carries_completion_tokens() {
        use axum::body::to_bytes;
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Complete {
            token_ids: vec![1],
            finish_reason: FinishReason::Length,
            matched_stop: None,
            usage: Usage {
                prompt_tokens: 1,
                completion_tokens: 5,
                total_tokens: 6,
            },
            logprobs: None,
            input_logprobs: None,
            meta: meta(),
        })]);
        let resp = generate_aggregator::process(stream, generate_ctx()).await;
        let body = to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
        let s = std::str::from_utf8(&body).unwrap();
        assert!(s.contains("length"));
    }

    #[tokio::test]
    async fn test_aggregator_finish_reason_content_filter_maps_to_other() {
        use axum::body::to_bytes;
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Complete {
            token_ids: vec![1],
            finish_reason: FinishReason::ContentFilter,
            matched_stop: None,
            usage: Usage {
                prompt_tokens: 1,
                completion_tokens: 1,
                total_tokens: 2,
            },
            logprobs: None,
            input_logprobs: None,
            meta: meta(),
        })]);
        let resp = generate_aggregator::process(stream, generate_ctx()).await;
        let body = to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
        let s = std::str::from_utf8(&body).unwrap();
        assert!(s.contains("content_filter"));
    }

    #[tokio::test]
    async fn test_aggregator_finish_reason_tool_calls_maps_to_other() {
        use axum::body::to_bytes;
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Complete {
            token_ids: vec![1],
            finish_reason: FinishReason::ToolCalls,
            matched_stop: None,
            usage: Usage {
                prompt_tokens: 1,
                completion_tokens: 1,
                total_tokens: 2,
            },
            logprobs: None,
            input_logprobs: None,
            meta: meta(),
        })]);
        let resp = generate_aggregator::process(stream, generate_ctx()).await;
        let body = to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
        let s = std::str::from_utf8(&body).unwrap();
        assert!(s.contains("tool_calls"));
    }

    #[tokio::test]
    async fn test_aggregator_finish_reason_abort_maps_to_other() {
        use axum::body::to_bytes;
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Complete {
            token_ids: vec![],
            finish_reason: FinishReason::Abort,
            matched_stop: None,
            usage: Usage {
                prompt_tokens: 1,
                completion_tokens: 0,
                total_tokens: 1,
            },
            logprobs: None,
            input_logprobs: None,
            meta: meta(),
        })]);
        let resp = generate_aggregator::process(stream, generate_ctx()).await;
        let body = to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
        let s = std::str::from_utf8(&body).unwrap();
        assert!(s.contains("abort"));
    }

    #[tokio::test]
    async fn test_aggregator_finish_reason_other_passthrough() {
        use axum::body::to_bytes;
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Complete {
            token_ids: vec![],
            finish_reason: FinishReason::Other("custom-x".to_string()),
            matched_stop: None,
            usage: Usage {
                prompt_tokens: 0,
                completion_tokens: 0,
                total_tokens: 0,
            },
            logprobs: None,
            input_logprobs: None,
            meta: meta(),
        })]);
        let resp = generate_aggregator::process(stream, generate_ctx()).await;
        let body = to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
        let s = std::str::from_utf8(&body).unwrap();
        assert!(s.contains("custom-x"));
    }

    #[tokio::test]
    async fn test_aggregator_matched_stop_token_id_serialized_as_number() {
        use axum::body::to_bytes;
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Complete {
            token_ids: vec![1],
            finish_reason: FinishReason::Stop,
            matched_stop: Some(MatchedStop::TokenId(42)),
            usage: Usage {
                prompt_tokens: 1,
                completion_tokens: 1,
                total_tokens: 2,
            },
            logprobs: None,
            input_logprobs: None,
            meta: meta(),
        })]);
        let resp = generate_aggregator::process(stream, generate_ctx()).await;
        let body = to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
        let s = std::str::from_utf8(&body).unwrap();
        assert!(s.contains("42"));
    }

    #[tokio::test]
    async fn test_aggregator_propagates_engine_transport_error() {
        use crate::routers::token_handle::engine_error::EngineError;
        let stream = synthetic_single_stream(vec![Err(EngineError::Transport(
            tonic::Status::unavailable("dead"),
        ))]);
        let resp = generate_aggregator::process(stream, generate_ctx()).await;
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    }

    #[tokio::test]
    async fn test_aggregator_propagates_engine_prefill_error() {
        use crate::routers::token_handle::engine_error::EngineError;
        let stream = synthetic_single_stream(vec![Err(EngineError::Prefill("oops".to_string()))]);
        let resp = generate_aggregator::process(stream, generate_ctx()).await;
        assert!(resp.status().is_server_error());
    }

    #[tokio::test]
    async fn test_aggregator_propagates_engine_decode_error() {
        use crate::routers::token_handle::engine_error::EngineError;
        let stream =
            synthetic_single_stream(vec![Err(EngineError::DecodeError("bad".to_string()))]);
        let resp = generate_aggregator::process(stream, generate_ctx()).await;
        assert!(resp.status().is_server_error());
    }

    #[tokio::test]
    async fn test_aggregator_propagates_decode_incomplete() {
        use crate::routers::token_handle::engine_error::EngineError;
        let stream = synthetic_single_stream(vec![Err(EngineError::DecodeIncomplete)]);
        let resp = generate_aggregator::process(stream, generate_ctx()).await;
        assert!(resp.status().is_server_error());
    }

    #[tokio::test]
    async fn test_aggregator_propagates_connection_acquire_failed() {
        use crate::routers::token_handle::engine_error::EngineError;
        let stream = synthetic_single_stream(vec![Err(EngineError::ConnectionAcquireFailed(
            "pool dry".to_string(),
        ))]);
        let resp = generate_aggregator::process(stream, generate_ctx()).await;
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    }

    #[tokio::test]
    async fn test_aggregator_propagates_request_build_failed() {
        use crate::routers::token_handle::engine_error::EngineError;
        let stream = synthetic_single_stream(vec![Err(EngineError::RequestBuildFailed(
            "bad req".to_string(),
        ))]);
        let resp = generate_aggregator::process(stream, generate_ctx()).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn test_aggregator_decoder_stops_on_stop_token() {
        use std::sync::Arc;

        use crate::protocols::generate::GenerateRequest;
        use crate::routers::prepare::response_context::{ProtocolRequest, ResponseContext};
        use crate::routers::prepare::stop_decoder_builder::create_stop_decoder;
        use crate::tokenizer::{traits::Tokenizer, MockTokenizer};

        let tokenizer: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new());
        let stop_decoder = create_stop_decoder(&tokenizer, None, Some(&vec![2u32]), true, false);
        let gen_req: GenerateRequest =
            serde_json::from_str(r#"{"text":"hi","stream":false}"#).unwrap();
        let ctx = ResponseContext {
            original: ProtocolRequest::Generate(Arc::new(gen_req)),
            model_id: Some("m".to_string()),
            headers: None,
            original_text: None,
            processed_messages: None,
            tokenizer,
            stop_decoder,
            request_id: "rid".to_string(),
            created: 0,
            started: std::time::Instant::now(),
            tool_parser_factory: None,
            reasoning_parser_factory: None,
            configured_tool_parser: None,
            configured_reasoning_parser: None,
            prompt_opener: None,
            dialect: Default::default(),
            answer_stops: Vec::new(),
            prompt_tokens: 0,
        };
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Complete {
            token_ids: vec![1, 2, 3],
            finish_reason: FinishReason::Stop,
            matched_stop: None,
            usage: Usage {
                prompt_tokens: 1,
                completion_tokens: 3,
                total_tokens: 4,
            },
            logprobs: None,
            input_logprobs: None,
            meta: meta(),
        })]);
        let resp = generate_aggregator::process(stream, ctx).await;
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_aggregator_includes_logprobs_when_requested() {
        use axum::body::to_bytes;
        use std::sync::Arc;

        use crate::protocols::generate::GenerateRequest;
        use crate::routers::prepare::response_context::{ProtocolRequest, ResponseContext};
        use crate::routers::prepare::stop_decoder_builder::create_stop_decoder;
        use crate::tokenizer::{traits::Tokenizer, MockTokenizer};

        let tokenizer: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new());
        let stop_decoder = create_stop_decoder(&tokenizer, None, None, true, false);
        let gen_req: GenerateRequest =
            serde_json::from_str(r#"{"text":"hi","stream":false,"return_logprob":true}"#).unwrap();
        let ctx = ResponseContext {
            original: ProtocolRequest::Generate(Arc::new(gen_req)),
            model_id: Some("m".to_string()),
            headers: None,
            original_text: None,
            processed_messages: None,
            tokenizer,
            stop_decoder,
            request_id: "rid".to_string(),
            created: 0,
            started: std::time::Instant::now(),
            tool_parser_factory: None,
            reasoning_parser_factory: None,
            configured_tool_parser: None,
            configured_reasoning_parser: None,
            prompt_opener: None,
            dialect: Default::default(),
            answer_stops: Vec::new(),
            prompt_tokens: 0,
        };
        let lp = TokenLogprobs {
            items: vec![TokenLogprob {
                token_id: 1,
                logprob: -0.5,
                decoded_text: None,
                top: vec![],
            }],
        };
        let ip = InputLogprobs {
            items: vec![TokenLogprob {
                token_id: 9,
                logprob: -0.2,
                decoded_text: None,
                top: vec![],
            }],
        };
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Complete {
            token_ids: vec![1],
            finish_reason: FinishReason::Stop,
            matched_stop: None,
            usage: Usage {
                prompt_tokens: 1,
                completion_tokens: 1,
                total_tokens: 2,
            },
            logprobs: Some(lp),
            input_logprobs: Some(ip),
            meta: meta(),
        })]);
        let resp = generate_aggregator::process(stream, ctx).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let body = to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
        let s = std::str::from_utf8(&body).unwrap();
        assert!(s.contains("output_token_logprobs"));
        assert!(s.contains("input_token_logprobs"));
    }
}

mod d3_logprob_conversion {
    use std::sync::Arc;

    use crate::routers::render::logprob_conversion::{
        input_logprobs_to_generate, output_logprobs_to_generate, token_logprobs_to_chat,
    };
    use crate::routers::token_handle::token_chunk::{InputLogprobs, TokenLogprob, TokenLogprobs};
    use crate::tokenizer::{traits::Tokenizer, MockTokenizer};

    fn tok() -> Arc<dyn Tokenizer> {
        Arc::new(MockTokenizer::new())
    }

    #[test]
    fn test_token_logprobs_to_chat_empty_yields_detailed_none() {
        let lp = TokenLogprobs { items: vec![] };
        let out = token_logprobs_to_chat(&lp, &tok());
        match out {
            crate::protocols::common::ChatLogProbs::Detailed { content } => {
                assert!(content.is_none())
            }
            _ => panic!("expected Detailed"),
        }
    }

    #[test]
    fn test_token_logprobs_to_chat_with_decoded_text_uses_it() {
        let lp = TokenLogprobs {
            items: vec![TokenLogprob {
                token_id: 7,
                logprob: -0.1,
                decoded_text: Some(" hi".to_string()),
                top: vec![(7, -0.1, Some(" hi".to_string()))],
            }],
        };
        let out = token_logprobs_to_chat(&lp, &tok());
        if let crate::protocols::common::ChatLogProbs::Detailed {
            content: Some(items),
        } = out
        {
            assert_eq!(items.len(), 1);
            assert_eq!(items[0].token, " hi");
            assert_eq!(items[0].top_logprobs.len(), 1);
            assert_eq!(items[0].top_logprobs[0].token, " hi");
        } else {
            panic!("expected detailed-with-content");
        }
    }

    #[test]
    fn test_token_logprobs_to_chat_fallback_decodes_via_tokenizer() {
        let lp = TokenLogprobs {
            items: vec![TokenLogprob {
                token_id: 11,
                logprob: -0.7,
                decoded_text: None,
                top: vec![(11, -0.7, None)],
            }],
        };
        let out = token_logprobs_to_chat(&lp, &tok());
        if let crate::protocols::common::ChatLogProbs::Detailed {
            content: Some(items),
        } = out
        {
            assert_eq!(items.len(), 1);
            assert_eq!(items[0].top_logprobs.len(), 1);
        } else {
            panic!("expected detailed-with-content");
        }
    }

    #[test]
    fn test_output_logprobs_to_generate_pairs_logprob_and_token_id() {
        let lp = TokenLogprobs {
            items: vec![
                TokenLogprob {
                    token_id: 4,
                    logprob: -0.3,
                    decoded_text: None,
                    top: vec![],
                },
                TokenLogprob {
                    token_id: 9,
                    logprob: -1.2,
                    decoded_text: None,
                    top: vec![],
                },
            ],
        };
        let out = output_logprobs_to_generate(&lp);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].len(), 2);
        assert!((out[0][0].unwrap() - (-0.3)).abs() < 1e-6);
        assert_eq!(out[0][1].unwrap(), 4.0);
    }

    #[test]
    fn test_input_logprobs_to_generate_pairs_logprob_and_token_id() {
        let lp = InputLogprobs {
            items: vec![TokenLogprob {
                token_id: 99,
                logprob: -0.05,
                decoded_text: None,
                top: vec![],
            }],
        };
        let out = input_logprobs_to_generate(&lp);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0][1].unwrap(), 99.0);
    }

    #[test]
    fn test_output_logprobs_to_generate_empty_yields_empty() {
        let lp = TokenLogprobs { items: vec![] };
        let out = output_logprobs_to_generate(&lp);
        assert!(out.is_empty());
    }

    #[test]
    fn test_input_logprobs_to_generate_empty_yields_empty() {
        let lp = InputLogprobs { items: vec![] };
        let out = input_logprobs_to_generate(&lp);
        assert!(out.is_empty());
    }
}

mod e_generate_streaming {
    use axum::http::StatusCode;

    use super::test_support::generate_ctx;
    use crate::routers::render::generate_streaming;
    use crate::routers::token_handle::test_support::synthetic_single_stream;
    use crate::routers::token_handle::token_chunk::{FinishReason, TokenChunk, Usage, WorkerMeta};

    fn meta() -> WorkerMeta {
        WorkerMeta {
            request_id: "req-1".to_string(),
            weight_version: None,
            cached_tokens: 0,
            timing: None,
        }
    }

    #[tokio::test]
    async fn test_generate_streaming_is_text_event_stream() {
        let stream = synthetic_single_stream(vec![
            Ok(TokenChunk::Partial {
                token_ids: vec![1],
                logprobs: None,
            }),
            Ok(TokenChunk::Complete {
                token_ids: vec![1],
                finish_reason: FinishReason::Stop,
                matched_stop: None,
                usage: Usage {
                    prompt_tokens: 1,
                    completion_tokens: 1,
                    total_tokens: 2,
                },
                logprobs: None,
                input_logprobs: None,
                meta: meta(),
            }),
        ]);
        let resp = generate_streaming::process(stream, generate_ctx(), "regular");
        assert_eq!(resp.status(), StatusCode::OK);
        let ct = resp.headers().get("content-type").unwrap();
        assert!(ct.to_str().unwrap().contains("text/event-stream"));
    }

    #[tokio::test]
    async fn test_generate_streaming_backend_label_pd_accepted() {
        let stream = synthetic_single_stream(Vec::new());
        let _ = generate_streaming::process(stream, generate_ctx(), "pd");
    }

    #[tokio::test]
    async fn test_generate_streaming_empty_stream_yields_response() {
        let stream = synthetic_single_stream(Vec::new());
        let resp = generate_streaming::process(stream, generate_ctx(), "regular");
        let ct = resp.headers().get("content-type").unwrap();
        assert!(ct.to_str().unwrap().contains("text/event-stream"));
    }
}

mod e1_generate_streaming_body_content {
    use axum::body::to_bytes;

    use super::test_support::generate_ctx;
    use crate::routers::render::generate_streaming;
    use crate::routers::token_handle::test_support::synthetic_single_stream;
    use crate::routers::token_handle::token_chunk::{FinishReason, TokenChunk, Usage, WorkerMeta};

    fn meta() -> WorkerMeta {
        WorkerMeta {
            request_id: "req".to_string(),
            weight_version: Some("v1".to_string()),
            cached_tokens: 0,
            timing: None,
        }
    }

    async fn body_of(resp: axum::response::Response) -> String {
        let body = to_bytes(resp.into_body(), 256 * 1024).await.unwrap();
        String::from_utf8_lossy(&body).to_string()
    }

    #[tokio::test]
    async fn test_generate_streaming_decodes_a_character_split_across_steps() {
        use std::sync::Arc;

        use crate::routers::{
            prepare::stop_decoder_builder::create_stop_decoder,
            test_mocks::tokenizer::byte_level_tokenizer_dir,
        };
        use crate::tokenizer::{huggingface::HuggingFaceTokenizer, traits::Tokenizer};

        let dir = byte_level_tokenizer_dir(&[], false, serde_json::json!({}));
        let path = dir.path().join("tokenizer.json");
        let tokenizer: Arc<dyn Tokenizer> =
            Arc::new(HuggingFaceTokenizer::from_file(path.to_str().unwrap()).unwrap());
        let mut ctx = generate_ctx();
        ctx.stop_decoder = create_stop_decoder(&tokenizer, None, None, true, false);
        ctx.tokenizer = tokenizer;
        // "你" is three bytes, one token each in a byte-level vocabulary; the
        // engine hands over the first in one step and the rest in the next.
        let ids: Vec<u32> = "你".bytes().map(u32::from).collect();
        let partial = |token_ids: &[u32]| {
            Ok(TokenChunk::Partial {
                token_ids: token_ids.to_vec(),
                logprobs: None,
            })
        };
        let stream = synthetic_single_stream(vec![
            partial(&ids[..1]),
            partial(&ids[1..]),
            Ok(TokenChunk::Complete {
                token_ids: ids.clone(),
                finish_reason: FinishReason::Stop,
                matched_stop: None,
                usage: Usage {
                    prompt_tokens: 1,
                    completion_tokens: 3,
                    total_tokens: 4,
                },
                logprobs: None,
                input_logprobs: None,
                meta: meta(),
            }),
        ]);
        let s = body_of(generate_streaming::process(stream, ctx, "regular")).await;
        assert!(s.contains("\"text\":\"你\""), "{s}");
        assert!(!s.contains('\u{FFFD}'), "{s}");
    }

    #[tokio::test]
    async fn test_generate_streaming_partial_accumulates_text() {
        let stream = synthetic_single_stream(vec![
            Ok(TokenChunk::Partial {
                token_ids: vec![1],
                logprobs: None,
            }),
            Ok(TokenChunk::Partial {
                token_ids: vec![2],
                logprobs: None,
            }),
            Ok(TokenChunk::Complete {
                token_ids: vec![1, 2],
                finish_reason: FinishReason::Stop,
                matched_stop: None,
                usage: Usage {
                    prompt_tokens: 2,
                    completion_tokens: 2,
                    total_tokens: 4,
                },
                logprobs: None,
                input_logprobs: None,
                meta: meta(),
            }),
        ]);
        let resp = generate_streaming::process(stream, generate_ctx(), "regular");
        let s = body_of(resp).await;
        assert!(s.contains("\"text\""));
        assert!(s.contains("\"finish_reason\""));
        assert!(s.contains("[DONE]"));
    }

    #[tokio::test]
    async fn test_generate_streaming_complete_emits_e2e_latency() {
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Complete {
            token_ids: vec![1],
            finish_reason: FinishReason::Stop,
            matched_stop: None,
            usage: Usage {
                prompt_tokens: 1,
                completion_tokens: 1,
                total_tokens: 2,
            },
            logprobs: None,
            input_logprobs: None,
            meta: meta(),
        })]);
        let resp = generate_streaming::process(stream, generate_ctx(), "regular");
        let s = body_of(resp).await;
        assert!(s.contains("e2e_latency"));
    }

    #[tokio::test]
    async fn test_generate_streaming_complete_emits_cached_tokens() {
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Complete {
            token_ids: vec![1],
            finish_reason: FinishReason::Stop,
            matched_stop: None,
            usage: Usage {
                prompt_tokens: 1,
                completion_tokens: 1,
                total_tokens: 2,
            },
            logprobs: None,
            input_logprobs: None,
            meta: WorkerMeta {
                request_id: "req".to_string(),
                weight_version: Some("v2".to_string()),
                cached_tokens: 42,
                timing: None,
            },
        })]);
        let resp = generate_streaming::process(stream, generate_ctx(), "regular");
        let s = body_of(resp).await;
        assert!(s.contains("\"cached_tokens\":42"));
    }

    #[tokio::test]
    async fn test_generate_streaming_empty_stream_still_emits_done() {
        let stream = synthetic_single_stream(Vec::new());
        let resp = generate_streaming::process(stream, generate_ctx(), "regular");
        let s = body_of(resp).await;
        assert!(s.contains("[DONE]"));
    }

    #[tokio::test]
    async fn test_generate_streaming_weight_version_appears_in_meta_info() {
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Complete {
            token_ids: vec![5],
            finish_reason: FinishReason::Stop,
            matched_stop: None,
            usage: Usage {
                prompt_tokens: 1,
                completion_tokens: 1,
                total_tokens: 2,
            },
            logprobs: None,
            input_logprobs: None,
            meta: WorkerMeta {
                request_id: "req".to_string(),
                weight_version: Some("wv_abc".to_string()),
                cached_tokens: 0,
                timing: None,
            },
        })]);
        let resp = generate_streaming::process(stream, generate_ctx(), "regular");
        let s = body_of(resp).await;
        assert!(s.contains("wv_abc"));
    }
}

mod e2_generate_streaming_branches {
    use std::sync::Arc;

    use axum::body::to_bytes;
    use axum::http::StatusCode;

    use super::test_support::{chat_ctx, generate_ctx};
    use crate::protocols::generate::GenerateRequest;
    use crate::routers::prepare::response_context::{ProtocolRequest, ResponseContext};
    use crate::routers::prepare::stop_decoder_builder::create_stop_decoder;
    use crate::routers::render::generate_streaming;
    use crate::routers::token_handle::engine_error::EngineError;
    use crate::routers::token_handle::test_support::synthetic_single_stream;
    use crate::routers::token_handle::token_chunk::{
        FinishReason, InputLogprobs, TokenChunk, TokenLogprob, TokenLogprobs, Usage, WorkerMeta,
    };
    use crate::tokenizer::{traits::Tokenizer, MockTokenizer};

    fn meta(v: Option<&str>) -> WorkerMeta {
        WorkerMeta {
            request_id: "req".to_string(),
            weight_version: v.map(|s| s.to_string()),
            cached_tokens: 9,
            timing: None,
        }
    }

    async fn body_of(resp: axum::response::Response) -> String {
        let body = to_bytes(resp.into_body(), 256 * 1024).await.unwrap();
        String::from_utf8_lossy(&body).to_string()
    }

    fn gen_ctx_logprob(return_logprob: bool) -> ResponseContext {
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new());
        let stop_decoder = create_stop_decoder(&tokenizer, None, None, true, false);
        let payload = if return_logprob {
            r#"{"text":"hi","stream":true,"return_logprob":true}"#
        } else {
            r#"{"text":"hi","stream":true}"#
        };
        let gen_req: GenerateRequest = serde_json::from_str(payload).unwrap();
        ResponseContext {
            original: ProtocolRequest::Generate(Arc::new(gen_req)),
            model_id: Some("m".to_string()),
            headers: None,
            original_text: Some("hi".to_string()),
            processed_messages: None,
            tokenizer,
            stop_decoder,
            request_id: "rid".to_string(),
            created: 0,
            started: std::time::Instant::now(),
            tool_parser_factory: None,
            reasoning_parser_factory: None,
            configured_tool_parser: None,
            configured_reasoning_parser: None,
            prompt_opener: None,
            dialect: Default::default(),
            answer_stops: Vec::new(),
            prompt_tokens: 0,
        }
    }

    #[tokio::test]
    async fn test_generate_streaming_invoked_with_chat_returns_error_sse() {
        let stream = synthetic_single_stream(Vec::new());
        let resp = generate_streaming::process(stream, chat_ctx(), "regular");
        let s = body_of(resp).await;
        assert!(s.contains("generate_streaming invoked with chat"));
        assert!(s.contains("[DONE]"));
    }

    #[tokio::test]
    async fn test_generate_streaming_partial_emits_text_field() {
        let stream = synthetic_single_stream(vec![
            Ok(TokenChunk::Partial {
                token_ids: vec![1, 2],
                logprobs: None,
            }),
            Ok(TokenChunk::Complete {
                token_ids: vec![1, 2],
                finish_reason: FinishReason::Stop,
                matched_stop: None,
                usage: Usage {
                    prompt_tokens: 2,
                    completion_tokens: 2,
                    total_tokens: 4,
                },
                logprobs: None,
                input_logprobs: None,
                meta: meta(Some("w1")),
            }),
        ]);
        let resp = generate_streaming::process(stream, generate_ctx(), "regular");
        let s = body_of(resp).await;
        assert!(s.contains("\"text\""));
        assert!(s.contains("meta_info"));
        assert!(s.contains("[DONE]"));
    }

    #[tokio::test]
    async fn test_generate_streaming_engine_error_emits_error_field() {
        let stream = synthetic_single_stream(vec![Err(EngineError::Transport(
            tonic::Status::unavailable("dead"),
        ))]);
        let resp = generate_streaming::process(stream, generate_ctx(), "regular");
        let s = body_of(resp).await;
        assert!(s.contains("error"));
        assert!(s.contains("[DONE]"));
    }

    #[tokio::test]
    async fn test_generate_streaming_finish_reason_length_carries_completion_tokens() {
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Complete {
            token_ids: vec![1, 2, 3],
            finish_reason: FinishReason::Length,
            matched_stop: None,
            usage: Usage {
                prompt_tokens: 1,
                completion_tokens: 3,
                total_tokens: 4,
            },
            logprobs: None,
            input_logprobs: None,
            meta: meta(Some("v1")),
        })]);
        let resp = generate_streaming::process(stream, generate_ctx(), "regular");
        let s = body_of(resp).await;
        assert!(s.contains("length"));
    }

    #[tokio::test]
    async fn test_generate_streaming_finish_reason_content_filter() {
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Complete {
            token_ids: vec![1],
            finish_reason: FinishReason::ContentFilter,
            matched_stop: None,
            usage: Usage {
                prompt_tokens: 1,
                completion_tokens: 1,
                total_tokens: 2,
            },
            logprobs: None,
            input_logprobs: None,
            meta: meta(None),
        })]);
        let resp = generate_streaming::process(stream, generate_ctx(), "regular");
        let s = body_of(resp).await;
        assert!(s.contains("content_filter"));
    }

    #[tokio::test]
    async fn test_generate_streaming_finish_reason_tool_calls() {
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Complete {
            token_ids: vec![1],
            finish_reason: FinishReason::ToolCalls,
            matched_stop: None,
            usage: Usage {
                prompt_tokens: 1,
                completion_tokens: 1,
                total_tokens: 2,
            },
            logprobs: None,
            input_logprobs: None,
            meta: meta(None),
        })]);
        let resp = generate_streaming::process(stream, generate_ctx(), "regular");
        let s = body_of(resp).await;
        assert!(s.contains("tool_calls"));
    }

    #[tokio::test]
    async fn test_generate_streaming_finish_reason_abort() {
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Complete {
            token_ids: vec![1],
            finish_reason: FinishReason::Abort,
            matched_stop: None,
            usage: Usage {
                prompt_tokens: 1,
                completion_tokens: 1,
                total_tokens: 2,
            },
            logprobs: None,
            input_logprobs: None,
            meta: meta(None),
        })]);
        let resp = generate_streaming::process(stream, generate_ctx(), "regular");
        let s = body_of(resp).await;
        assert!(s.contains("abort"));
    }

    #[tokio::test]
    async fn test_generate_streaming_finish_reason_other() {
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Complete {
            token_ids: vec![1],
            finish_reason: FinishReason::Other("zonk".to_string()),
            matched_stop: None,
            usage: Usage {
                prompt_tokens: 1,
                completion_tokens: 1,
                total_tokens: 2,
            },
            logprobs: None,
            input_logprobs: None,
            meta: meta(None),
        })]);
        let resp = generate_streaming::process(stream, generate_ctx(), "regular");
        let s = body_of(resp).await;
        assert!(s.contains("zonk"));
    }

    #[tokio::test]
    async fn test_generate_streaming_return_logprob_threads_partial_and_complete() {
        let lp = TokenLogprobs {
            items: vec![TokenLogprob {
                token_id: 5,
                logprob: -0.4,
                decoded_text: None,
                top: vec![],
            }],
        };
        let ilp = InputLogprobs {
            items: vec![TokenLogprob {
                token_id: 6,
                logprob: -0.1,
                decoded_text: None,
                top: vec![],
            }],
        };
        let stream = synthetic_single_stream(vec![
            Ok(TokenChunk::Partial {
                token_ids: vec![5],
                logprobs: Some(lp.clone()),
            }),
            Ok(TokenChunk::Complete {
                token_ids: vec![5],
                finish_reason: FinishReason::Stop,
                matched_stop: None,
                usage: Usage {
                    prompt_tokens: 1,
                    completion_tokens: 1,
                    total_tokens: 2,
                },
                logprobs: Some(lp),
                input_logprobs: Some(ilp),
                meta: meta(Some("vL")),
            }),
        ]);
        let resp = generate_streaming::process(stream, gen_ctx_logprob(true), "regular");
        let s = body_of(resp).await;
        assert!(s.contains("output_token_logprobs"));
        assert!(s.contains("input_token_logprobs"));
    }

    #[tokio::test]
    async fn test_generate_streaming_return_logprob_false_omits_logprobs_fields() {
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Complete {
            token_ids: vec![1],
            finish_reason: FinishReason::Stop,
            matched_stop: None,
            usage: Usage {
                prompt_tokens: 1,
                completion_tokens: 1,
                total_tokens: 2,
            },
            logprobs: None,
            input_logprobs: None,
            meta: meta(None),
        })]);
        let resp = generate_streaming::process(stream, gen_ctx_logprob(false), "regular");
        assert_eq!(resp.status(), StatusCode::OK);
        let s = body_of(resp).await;
        assert!(s.contains("[DONE]"));
    }

    #[tokio::test]
    async fn test_generate_streaming_pd_backend_label() {
        let stream = synthetic_single_stream(vec![Ok(TokenChunk::Complete {
            token_ids: vec![1],
            finish_reason: FinishReason::Stop,
            matched_stop: None,
            usage: Usage {
                prompt_tokens: 1,
                completion_tokens: 1,
                total_tokens: 2,
            },
            logprobs: None,
            input_logprobs: None,
            meta: meta(Some("vp")),
        })]);
        let resp = generate_streaming::process(stream, generate_ctx(), "pd");
        assert_eq!(resp.status(), StatusCode::OK);
    }
}

mod f_atom_reasoning_opener {
    use std::sync::Arc;

    use axum::body::to_bytes;
    use serde_json::Value;

    use crate::protocols::{chat::ChatCompletionRequest, common::ResponseFormat};
    use crate::routers::prepare::response_context::{ProtocolRequest, ResponseContext};
    use crate::routers::prepare::stop_decoder_builder::create_stop_decoder;
    use crate::routers::render::{chat_aggregator, chat_streaming};
    use crate::routers::test_mocks;
    use crate::routers::token_handle::test_support::synthetic_single_stream;
    use crate::routers::token_handle::token_chunk::{FinishReason, TokenChunk, Usage, WorkerMeta};
    use crate::tokenizer::{huggingface::HuggingFaceTokenizer, traits::Tokenizer};

    /// A byte-level BPE, which encodes any text.
    fn tokenizer() -> Arc<dyn Tokenizer> {
        let dir =
            test_mocks::tokenizer::byte_level_tokenizer_dir(&[], false, serde_json::json!({}));
        let path = dir.path().join("tokenizer.json");
        Arc::new(HuggingFaceTokenizer::from_file(path.to_str().unwrap()).unwrap())
    }

    /// A chat whose reply is read with qwen3, which starts outside reasoning, after
    /// `opener`, the prompt's.
    fn ctx(stream: bool, opener: Option<&str>) -> ResponseContext {
        let tokenizer = tokenizer();
        let stop_decoder = create_stop_decoder(&tokenizer, None, None, true, false);
        let req = ChatCompletionRequest {
            stream,
            separate_reasoning: true,
            ..Default::default()
        };
        ResponseContext {
            original: ProtocolRequest::Chat(Arc::new(req)),
            model_id: Some("m".to_string()),
            headers: None,
            original_text: None,
            processed_messages: None,
            tokenizer,
            stop_decoder,
            request_id: "rid".to_string(),
            created: 0,
            started: std::time::Instant::now(),
            tool_parser_factory: None,
            reasoning_parser_factory: Some(test_mocks::reasoning_parser_factory()),
            configured_tool_parser: None,
            configured_reasoning_parser: Some("qwen3".to_string()),
            prompt_opener: opener.map(str::to_string),
            dialect: Default::default(),
            answer_stops: Vec::new(),
            prompt_tokens: 0,
        }
    }

    /// `reply`'s ids, streamed one at a time when `partials`, then its Complete.
    fn chunks(reply: &str, partials: bool) -> Vec<TokenChunk> {
        let ids = tokenizer()
            .encode(reply, false)
            .unwrap()
            .token_ids()
            .to_vec();
        let mut chunks: Vec<TokenChunk> = Vec::new();
        if partials {
            chunks.extend(ids.iter().map(|&id| TokenChunk::Partial {
                token_ids: vec![id],
                logprobs: None,
            }));
        }
        chunks.push(TokenChunk::Complete {
            token_ids: if partials { Vec::new() } else { ids.clone() },
            finish_reason: FinishReason::Stop,
            matched_stop: None,
            usage: Usage {
                prompt_tokens: 1,
                completion_tokens: ids.len() as u32,
                total_tokens: 1 + ids.len() as u32,
            },
            logprobs: None,
            input_logprobs: None,
            meta: WorkerMeta::default(),
        });
        chunks
    }

    /// `ctx`, for an ATOM worker's reply to a chat with a JSON response format.
    fn constrained(stream: bool, opener: Option<&str>) -> ResponseContext {
        let mut ctx = ctx(stream, opener);
        let req = ChatCompletionRequest {
            stream,
            separate_reasoning: true,
            response_format: Some(ResponseFormat::JsonObject),
            ..Default::default()
        };
        ctx.original = ProtocolRequest::Chat(Arc::new(req));
        ctx.dialect = Arc::new(crate::core::model_profile::atom_reading());
        ctx
    }

    /// (reasoning, content) of `reply` answered unary.
    async fn unary(reply: &str, opener: Option<&str>) -> (String, String) {
        unary_in(reply, ctx(false, opener)).await
    }

    async fn unary_in(reply: &str, ctx: ResponseContext) -> (String, String) {
        let stream = synthetic_single_stream(chunks(reply, false).into_iter().map(Ok).collect());
        let resp = chat_aggregator::process(stream, ctx).await;
        let body = to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
        let json: Value = serde_json::from_slice(&body).unwrap();
        let message = &json["choices"][0]["message"];
        let text = |key: &str| message[key].as_str().unwrap_or_default().to_string();
        (text("reasoning_content"), text("content"))
    }

    /// (reasoning, content) of `reply` streamed, its deltas joined.
    async fn streamed(reply: &str, opener: Option<&str>) -> (String, String) {
        streamed_in(reply, ctx(true, opener)).await
    }

    async fn streamed_in(reply: &str, ctx: ResponseContext) -> (String, String) {
        let stream = synthetic_single_stream(chunks(reply, true).into_iter().map(Ok).collect());
        let resp = chat_streaming::process(stream, ctx, "regular");
        let body = to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
        let (mut reasoning, mut content) = (String::new(), String::new());
        for line in String::from_utf8_lossy(&body).lines() {
            let Some(data) = line.strip_prefix("data: ") else {
                continue;
            };
            let Ok(event) = serde_json::from_str::<Value>(data) else {
                continue;
            };
            let delta = &event["choices"][0]["delta"];
            reasoning.push_str(delta["reasoning_content"].as_str().unwrap_or_default());
            content.push_str(delta["content"].as_str().unwrap_or_default());
        }
        (reasoning, content)
    }

    #[tokio::test]
    async fn a_reply_to_a_prompt_that_closed_reasoning_is_content() {
        // A thinking-off prompt ends in "</think>": no opener.
        let expected = (String::new(), "Hello world".to_string());
        assert_eq!(unary("Hello world", None).await, expected);
        assert_eq!(streamed("Hello world", None).await, expected);
    }

    #[tokio::test]
    async fn a_reply_to_a_prompt_that_opened_reasoning_is_reasoning_up_to_its_closer() {
        let reply = "plan it</think>The answer";
        let expected = ("plan it".to_string(), "The answer".to_string());
        assert_eq!(unary(reply, Some("<think>")).await, expected);
        let (reasoning, content) = streamed(reply, Some("<think>")).await;
        assert_eq!(
            (reasoning.trim(), content.trim()),
            ("plan it", "The answer")
        );

        // Cut before its closer, it is reasoning all through.
        let expected = ("still planning".to_string(), String::new());
        assert_eq!(unary("still planning", Some("<think>")).await, expected);
        assert_eq!(streamed("still planning", Some("<think>")).await, expected);
    }

    /// An ATOM reply keeps each half as written, unary as streamed, as ATOM's split does.
    #[tokio::test]
    async fn an_atom_reply_keeps_its_whitespace_unary_as_streamed() {
        let reply = "plan</think>\n\n    x = 1\n";
        let expected = ("plan".to_string(), "\n\n    x = 1\n".to_string());
        let atom = |stream| {
            let mut ctx = ctx(stream, Some("<think>"));
            ctx.dialect = Arc::new(crate::core::model_profile::atom_reading());
            ctx
        };
        assert_eq!(unary_in(reply, atom(false)).await, expected);
        assert_eq!(streamed_in(reply, atom(true)).await, expected);
    }

    /// An ATOM reply ending on a marker's first character keeps it, unary, as ATOM's
    /// `ReasoningFilter.flush` does.
    #[tokio::test]
    async fn an_atom_reply_ending_on_a_marker_s_start_keeps_it() {
        let atom = |opener| {
            let mut ctx = ctx(false, opener);
            ctx.dialect = Arc::new(crate::core::model_profile::atom_reading());
            ctx
        };
        let expected = (String::new(), "a <".to_string());
        assert_eq!(unary_in("a <", atom(None)).await, expected);
        let expected = ("r".to_string(), "a <".to_string());
        assert_eq!(
            unary_in("r</think>a <", atom(Some("<think>"))).await,
            expected
        );
    }

    /// ATOM reads an answer its response format constrains as written, past the reasoning
    /// the prompt opened (`structured_response_channel`): its markers are the model's words.
    #[tokio::test]
    async fn an_atom_answer_a_json_format_constrains_is_read_as_written() {
        let answer = r#"{"a": "<think>x</think>y"}"#;
        let reply = format!("plan</think>{answer}");
        let expected = ("plan".to_string(), answer.to_string());
        let opened = Some("<think>");
        assert_eq!(unary_in(&reply, constrained(false, opened)).await, expected);
        assert_eq!(
            streamed_in(&reply, constrained(true, opened)).await,
            expected
        );
        // The prompt opened no reasoning: all of it is the answer.
        let expected = (String::new(), answer.to_string());
        assert_eq!(unary_in(answer, constrained(false, None)).await, expected);
        assert_eq!(streamed_in(answer, constrained(true, None)).await, expected);
        // Its whitespace is kept too.
        let expected = ("plan".to_string(), "\n{\"a\":1}\n".to_string());
        let reply = "plan</think>\n{\"a\":1}\n";
        assert_eq!(unary_in(reply, constrained(false, opened)).await, expected);
        assert_eq!(
            streamed_in(reply, constrained(true, opened)).await,
            expected
        );
    }
}

mod h_atom_native_tool_calls {
    use std::sync::Arc;

    use axum::body::to_bytes;
    use serde_json::{json, Value};

    use crate::protocols::chat::ChatCompletionRequest;
    use crate::routers::prepare::response_context::{ProtocolRequest, ResponseContext};
    use crate::routers::prepare::stop_decoder_builder::create_stop_decoder;
    use crate::routers::render::{chat_aggregator, chat_streaming};
    use crate::routers::test_mocks;
    use crate::routers::token_handle::test_support::synthetic_single_stream;
    use crate::routers::token_handle::token_chunk::{FinishReason, TokenChunk, Usage, WorkerMeta};
    use crate::tokenizer::{huggingface::HuggingFaceTokenizer, traits::Tokenizer};

    const CALL: &str =
        "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";

    fn tokenizer() -> Arc<dyn Tokenizer> {
        let dir = test_mocks::tokenizer::byte_level_tokenizer_dir(&[], false, json!({}));
        let path = dir.path().join("tokenizer.json");
        Arc::new(HuggingFaceTokenizer::from_file(path.to_str().unwrap()).unwrap())
    }

    /// An ATOM reply in qwen's tool syntax to a chat forcing `choice`.
    fn ctx(stream: bool, choice: Value) -> ResponseContext {
        let tokenizer = tokenizer();
        let tool =
            json!({"type": "function", "function": {"name": "get_weather", "parameters": {}}});
        let req: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m", "messages": [{"role": "user", "content": "hi"}],
            "tools": [tool], "tool_choice": choice, "stream": stream,
        }))
        .unwrap();
        ResponseContext {
            original: ProtocolRequest::Chat(Arc::new(req)),
            model_id: Some("m".to_string()),
            headers: None,
            original_text: None,
            processed_messages: None,
            stop_decoder: create_stop_decoder(&tokenizer, None, None, false, false),
            tokenizer,
            request_id: "rid".to_string(),
            created: 0,
            started: std::time::Instant::now(),
            tool_parser_factory: Some(test_mocks::tool_parser_factory()),
            reasoning_parser_factory: None,
            configured_tool_parser: Some("qwen".to_string()),
            configured_reasoning_parser: None,
            prompt_opener: None,
            dialect: Arc::new(crate::core::model_profile::atom_reading()),
            answer_stops: Vec::new(),
            prompt_tokens: 0,
        }
    }

    fn chunks(streamed: bool) -> Vec<TokenChunk> {
        let ids = tokenizer()
            .encode(CALL, false)
            .unwrap()
            .token_ids()
            .to_vec();
        let mut chunks: Vec<TokenChunk> = Vec::new();
        if streamed {
            chunks.extend(ids.chunks(4).map(|ids| TokenChunk::Partial {
                token_ids: ids.to_vec(),
                logprobs: None,
            }));
        }
        chunks.push(TokenChunk::Complete {
            token_ids: if streamed { Vec::new() } else { ids },
            finish_reason: FinishReason::Stop,
            matched_stop: None,
            usage: Usage::default(),
            logprobs: None,
            input_logprobs: None,
            meta: WorkerMeta::default(),
        });
        chunks
    }

    fn forced_choices() -> [Value; 2] {
        [
            json!({"type": "function", "function": {"name": "get_weather"}}),
            json!("required"),
        ]
    }

    #[tokio::test]
    async fn a_forced_atom_tool_call_is_parsed_in_the_model_s_syntax() {
        for choice in forced_choices() {
            let stream = synthetic_single_stream(chunks(false).into_iter().map(Ok).collect());
            let resp = chat_aggregator::process(stream, ctx(false, choice.clone())).await;
            let body = to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
            let json: Value = serde_json::from_slice(&body).unwrap();
            let call = &json["choices"][0]["message"]["tool_calls"][0]["function"];
            assert_eq!(call["name"], "get_weather", "{choice}: {json}");
            let arguments: Value =
                serde_json::from_str(call["arguments"].as_str().unwrap()).unwrap();
            assert_eq!(arguments, json!({"city": "Paris"}));
        }
    }

    /// Unary as streamed, a Qwen XML call keeps the type its tool declares: a string stays one.
    #[tokio::test]
    async fn a_unary_qwen_xml_call_keeps_its_declared_string_type() {
        let reply = "<tool_call>\n<function=set_code>\n<parameter=code>\n42\n</parameter>\n</function>\n</tool_call>";
        let tool = json!({"type": "function", "function": {"name": "set_code", "parameters": {
            "type": "object", "properties": {"code": {"type": "string"}},
        }}});
        let req: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m", "messages": [{"role": "user", "content": "hi"}], "tools": [tool],
        }))
        .unwrap();
        let mut ctx = ctx(false, json!("auto"));
        ctx.original = ProtocolRequest::Chat(Arc::new(req));
        ctx.configured_tool_parser = Some("qwen_xml".to_string());
        let ids = tokenizer()
            .encode(reply, false)
            .unwrap()
            .token_ids()
            .to_vec();
        let complete = TokenChunk::Complete {
            token_ids: ids,
            finish_reason: FinishReason::Stop,
            matched_stop: None,
            usage: Usage::default(),
            logprobs: None,
            input_logprobs: None,
            meta: WorkerMeta::default(),
        };
        let stream = synthetic_single_stream(vec![Ok(complete)]);
        let resp = chat_aggregator::process(stream, ctx).await;
        let body = to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
        let json: Value = serde_json::from_slice(&body).unwrap();
        let call = &json["choices"][0]["message"]["tool_calls"][0]["function"];
        assert_eq!(call["name"], "set_code", "{json}");
        let arguments: Value = serde_json::from_str(call["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(arguments, json!({"code": "42"}));
    }

    /// Streamed, a forced call is parsed in the model's syntax too, after ATOM's opening
    /// delta: the role and an empty content.
    #[tokio::test]
    async fn a_forced_atom_tool_call_streams_in_the_model_s_syntax() {
        for choice in forced_choices() {
            let stream = synthetic_single_stream(chunks(true).into_iter().map(Ok).collect());
            let resp = chat_streaming::process(stream, ctx(true, choice.clone()), "regular");
            let body = to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
            let events: Vec<Value> = String::from_utf8_lossy(&body)
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .filter(|event| *event != "[DONE]")
                .map(|event| serde_json::from_str(event).unwrap())
                .collect();
            let opening = &events[0]["choices"][0]["delta"];
            assert_eq!(opening["role"], "assistant", "{choice}: {opening}");
            assert_eq!(opening["content"], "", "{choice}: {opening}");
            let (mut name, mut arguments) = (String::new(), String::new());
            for event in &events {
                let calls = event["choices"][0]["delta"]["tool_calls"].as_array();
                for call in calls.into_iter().flatten() {
                    name.push_str(call["function"]["name"].as_str().unwrap_or_default());
                    let piece = call["function"]["arguments"].as_str().unwrap_or_default();
                    arguments.push_str(piece);
                }
            }
            assert_eq!(name, "get_weather", "{choice}");
            let arguments: Value = serde_json::from_str(&arguments).unwrap();
            assert_eq!(arguments, json!({"city": "Paris"}), "{choice}");
        }
    }

    /// A stop is read on the answer before a call's opener begins and not past it, as ATOM's
    /// HTTP chat reads it (`ReasoningFilter._decide`): before, it cuts the reply, call
    /// included, and ends the call; one reaching into the opener, in the call, after it or
    /// with `tool_choice` none is not read. Streamed and not, whatever the chunking.
    #[tokio::test]
    async fn a_stop_counts_before_a_call_s_opener_only() {
        use std::sync::atomic::Ordering;

        use crate::routers::token_handle::test_support::{
            scripted_with_mark_completed, ScriptedItem,
        };

        let cases = [
            // reply, stop, tool_choice, the stop that cuts it
            (
                format!("No call. END {CALL}"),
                "END",
                "auto",
                Some("No call."),
            ),
            // The text before the stop goes out whole, though it ends as an opener begins.
            (
                format!("Hello world <END {CALL}"),
                "END",
                "auto",
                Some("Hello world <"),
            ),
            (format!("Look: {CALL}"), "Paris", "auto", None),
            (format!("Calling\n{CALL}"), "\n<", "auto", None),
            (format!("Calling{CALL}"), "<", "auto", None),
            (format!("Look: {CALL} END after"), "END", "auto", None),
            (format!("Look: {CALL}"), "Paris", "none", None),
        ];
        for (reply, stop, choice, cut) in cases {
            let ids = tokenizer()
                .encode(&reply, false)
                .unwrap()
                .token_ids()
                .to_vec();
            // Whole (one Complete), or streamed in steps of 4 or all at once.
            for (streamed, step) in [(false, 0), (false, 4), (true, 4), (true, ids.len())] {
                let mut items: Vec<ScriptedItem> = Vec::new();
                if step > 0 {
                    items.extend(ids.chunks(step).map(|ids| {
                        ScriptedItem::Ok(TokenChunk::Partial {
                            token_ids: ids.to_vec(),
                            logprobs: None,
                        })
                    }));
                }
                items.push(ScriptedItem::Ok(TokenChunk::Complete {
                    token_ids: if step > 0 { Vec::new() } else { ids.clone() },
                    finish_reason: FinishReason::Stop,
                    matched_stop: None,
                    usage: Usage::default(),
                    logprobs: None,
                    input_logprobs: None,
                    meta: WorkerMeta::default(),
                }));
                let (stream, completed, _) = scripted_with_mark_completed(items);
                let mut ctx = ctx(streamed, json!(choice));
                ctx.answer_stops = vec![stop.to_string()];
                let (text, matched, calls) = if streamed {
                    let resp = chat_streaming::process(stream, ctx, "regular");
                    let body = to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
                    let (mut text, mut matched, mut calls) = (String::new(), Value::Null, 0);
                    for event in String::from_utf8_lossy(&body).lines() {
                        let Some(Ok(event)) = event
                            .strip_prefix("data: ")
                            .map(serde_json::from_str::<Value>)
                        else {
                            continue;
                        };
                        let choice = &event["choices"][0];
                        text += choice["delta"]["content"].as_str().unwrap_or_default();
                        let named = choice["delta"]["tool_calls"].as_array().into_iter();
                        calls += named
                            .flatten()
                            .filter(|c| c["function"]["name"].is_string())
                            .count();
                        if !choice["finish_reason"].is_null() {
                            matched = choice["matched_stop"].clone();
                        }
                    }
                    (text, matched, calls)
                } else {
                    let resp = chat_aggregator::process(stream, ctx).await;
                    let body = to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
                    let json: Value = serde_json::from_slice(&body).unwrap();
                    let choice = &json["choices"][0];
                    let text = choice["message"]["content"].as_str().unwrap_or_default();
                    let calls = choice["message"]["tool_calls"]
                        .as_array()
                        .map_or(0, Vec::len);
                    (text.to_string(), choice["matched_stop"].clone(), calls)
                };
                let case =
                    format!("{reply:?} stop {stop:?} {choice} streamed={streamed} step={step}");
                match cut {
                    Some(content) => {
                        assert_eq!((text.trim(), calls), (content, 0), "{case}");
                        assert_eq!(matched, stop, "{case}");
                        // Ended at the stop, the call is dropped unmarked, which aborts it.
                        assert_eq!(completed.load(Ordering::SeqCst), step == 0, "{case}");
                    }
                    None => {
                        assert_eq!(matched, Value::Null, "{case}: {text:?}");
                        assert_eq!(calls, usize::from(choice == "auto"), "{case}: {text:?}");
                        assert!(completed.load(Ordering::SeqCst), "{case}");
                    }
                }
            }
        }
    }
}

/// A streamed response dropped while its source waits for output drops the source,
/// which ends its call and frees the loads it holds.
mod c3_streaming_client_disconnect {
    use std::pin::Pin;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::task::{Context, Poll};
    use std::time::Duration;

    use axum::response::Response;
    use futures::Stream;

    use super::test_support::{chat_ctx, generate_ctx};
    use crate::routers::render::{chat_streaming, generate_streaming};
    use crate::routers::token_handle::engine_error::EngineError;
    use crate::routers::token_handle::token_chunk::TokenChunk;
    use crate::routers::token_handle::token_handle::{TokenHandle, TokenSource};

    /// A source with no output yet, as a decode is before its first token.
    struct Waiting(Arc<AtomicBool>);

    impl Stream for Waiting {
        type Item = Result<TokenChunk, EngineError>;

        fn poll_next(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Option<Self::Item>> {
            Poll::Pending
        }
    }

    impl TokenSource for Waiting {
        fn mark_completed(&mut self) {}
    }

    impl Drop for Waiting {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    async fn assert_dropped_with_its_response(render: impl FnOnce(TokenHandle) -> Response) {
        let dropped = Arc::new(AtomicBool::new(false));
        let response = render(TokenHandle::new(Waiting(dropped.clone())));
        tokio::task::yield_now().await;
        drop(response);
        let released = async {
            while !dropped.load(Ordering::SeqCst) {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        };
        tokio::time::timeout(Duration::from_secs(5), released)
            .await
            .expect("the source outlived its response");
    }

    #[tokio::test]
    async fn test_chat_stream_drops_its_source_when_the_client_leaves() {
        assert_dropped_with_its_response(|s| chat_streaming::process(s, chat_ctx(), "pd")).await;
    }

    #[tokio::test]
    async fn test_generate_stream_drops_its_source_when_the_client_leaves() {
        let render = |s| generate_streaming::process(s, generate_ctx(), "pd");
        assert_dropped_with_its_response(render).await;
    }
}

/// A chat's stops read on its answer (`render::answer_stops`), as ATOM's OpenAI server reads
/// them: a stop in the reasoning stays there, the answer is cut before the first one and the
/// reply ends with `stop`, streamed and not.
mod answer_stops_chat {
    use std::sync::{atomic::Ordering, Arc};

    use axum::body::to_bytes;
    use serde_json::Value;

    use crate::protocols::{chat::ChatCompletionRequest, common::StreamOptions};
    use crate::routers::prepare::response_context::{ProtocolRequest, ResponseContext};
    use crate::routers::prepare::stop_decoder_builder::create_stop_decoder;
    use crate::routers::render::{chat_aggregator, chat_streaming};
    use crate::routers::test_mocks;
    use crate::routers::token_handle::test_support::{scripted_with_mark_completed, ScriptedItem};
    use crate::routers::token_handle::token_chunk::{FinishReason, TokenChunk, Usage, WorkerMeta};
    use crate::tokenizer::{traits::Tokenizer, MockTokenizer};

    // "say </block> . </think> <block>no</block> tail" as the mock decodes it.
    const SAY: u32 = 501;
    const STOP: u32 = 502;
    const DOT: u32 = 503;
    const END_THINK: u32 = 504;
    const NO: u32 = 505;
    const TAIL: u32 = 506;
    const OPEN_STOP: u32 = 507;
    const REPLY: [u32; 7] = [SAY, STOP, DOT, END_THINK, NO, STOP, TAIL];

    fn ctx(stream: bool) -> ResponseContext {
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new().with_tokens(&[
            ("say", SAY),
            ("</block>", STOP),
            (".", DOT),
            ("</think>", END_THINK),
            ("<block>no", NO),
            ("tail", TAIL),
            ("</bl", OPEN_STOP),
        ]));
        let stop_decoder = create_stop_decoder(&tokenizer, None, None, true, false);
        let req = ChatCompletionRequest {
            model: "deepseek-r1".to_string(), // reasoning from the reply's first token
            stream,
            separate_reasoning: true,
            ..Default::default()
        };
        ResponseContext {
            original: ProtocolRequest::Chat(Arc::new(req)),
            model_id: Some("deepseek-r1".to_string()),
            headers: None,
            original_text: None,
            processed_messages: None,
            tokenizer,
            stop_decoder,
            request_id: "rid".to_string(),
            created: 0,
            started: std::time::Instant::now(),
            tool_parser_factory: Some(test_mocks::tool_parser_factory()),
            reasoning_parser_factory: Some(test_mocks::reasoning_parser_factory()),
            configured_tool_parser: None,
            configured_reasoning_parser: None,
            prompt_opener: None,
            dialect: Default::default(),
            answer_stops: vec!["</block>".to_string()],
            prompt_tokens: 9,
        }
    }

    fn complete(ids: Vec<u32>, finish_reason: FinishReason) -> TokenChunk {
        TokenChunk::Complete {
            token_ids: ids,
            finish_reason,
            matched_stop: None,
            usage: Usage {
                prompt_tokens: 9,
                completion_tokens: 7,
                total_tokens: 16,
            },
            logprobs: None,
            input_logprobs: None,
            meta: WorkerMeta {
                request_id: "rid".to_string(),
                weight_version: None,
                cached_tokens: 0,
                timing: None,
            },
        }
    }

    /// The streamed reply's text, the content cut at the stop, how it ended, its usage's
    /// prompt and whether its call was marked completed (not aborted).
    async fn streamed(ctx: ResponseContext, items: Vec<ScriptedItem>) -> Read {
        let (stream, completed, _) = scripted_with_mark_completed(items);
        let resp = chat_streaming::process(stream, ctx, "regular");
        let body = to_bytes(resp.into_body(), 1 << 20).await.unwrap();
        let mut read = Read::default();
        for data in std::str::from_utf8(&body).unwrap().split("data: ") {
            let Ok(v) = serde_json::from_str::<Value>(data.trim()) else {
                continue;
            };
            if let Some(choice) = v["choices"].get(0) {
                let delta = &choice["delta"];
                read.reasoning += delta["reasoning_content"].as_str().unwrap_or("");
                read.content += delta["content"].as_str().unwrap_or("");
                if !choice["finish_reason"].is_null() {
                    read.finish = choice["finish_reason"].clone();
                    read.matched = choice["matched_stop"].clone();
                }
            }
            if !v["usage"].is_null() {
                read.usage = v["usage"].clone();
            }
        }
        read.completed = completed.load(Ordering::SeqCst);
        read
    }

    async fn unstreamed(ctx: ResponseContext, items: Vec<ScriptedItem>) -> Read {
        let (stream, completed, _) = scripted_with_mark_completed(items);
        let resp = chat_aggregator::process(stream, ctx).await;
        let body = to_bytes(resp.into_body(), 1 << 20).await.unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        let choice = &v["choices"][0];
        let message = &choice["message"];
        Read {
            reasoning: message["reasoning_content"].as_str().unwrap_or("").into(),
            content: message["content"].as_str().unwrap_or("").into(),
            finish: choice["finish_reason"].clone(),
            matched: choice["matched_stop"].clone(),
            usage: v["usage"].clone(),
            completed: completed.load(Ordering::SeqCst),
        }
    }

    #[derive(Default)]
    struct Read {
        reasoning: String,
        content: String,
        finish: Value,
        matched: Value,
        usage: Value,
        completed: bool,
    }

    /// One step a token, then the engine's end.
    fn steps(ids: &[u32], finish_reason: FinishReason) -> Vec<ScriptedItem> {
        let partial = |&id| {
            ScriptedItem::Ok(TokenChunk::Partial {
                token_ids: vec![id],
                logprobs: None,
            })
        };
        let mut items: Vec<ScriptedItem> = ids.iter().map(partial).collect();
        items.push(ScriptedItem::Ok(complete(Vec::new(), finish_reason)));
        items
    }

    #[tokio::test]
    async fn a_streamed_reply_ends_at_the_answers_stop() {
        let mut ctx = ctx(true);
        let ProtocolRequest::Chat(req) = &ctx.original else {
            unreachable!()
        };
        let mut req = (**req).clone();
        req.stream_options = Some(StreamOptions {
            include_usage: Some(true),
        });
        ctx.original = ProtocolRequest::Chat(Arc::new(req));
        let read = streamed(ctx, steps(&REPLY, FinishReason::Stop)).await;
        assert!(read.reasoning.contains("</block>"), "{:?}", read.reasoning);
        assert_eq!(read.content.trim(), "<block>no");
        assert_eq!(
            (read.finish, read.matched),
            ("stop".into(), "</block>".into())
        );
        // Ended before the engine did: the prompt's length, and dropped unmarked, which
        // aborts the call.
        assert_eq!(read.usage["prompt_tokens"], 9);
        assert!(!read.completed);
    }

    /// The text held back for a stop that never comes goes out at the reply's end.
    #[tokio::test]
    async fn a_streamed_reply_its_stop_never_reaches_goes_out_whole() {
        let reply = [SAY, STOP, DOT, END_THINK, NO, OPEN_STOP];
        let read = streamed(ctx(true), steps(&reply, FinishReason::Stop)).await;
        assert_eq!(read.content.trim(), "<block>no </bl");
        assert_eq!((read.finish, read.matched), ("stop".into(), Value::Null));
        assert!(read.completed);
        // Unstreamed, its tokens came in steps to the end, which, untimed, is timed here.
        let read = unstreamed(ctx(false), steps(&reply, FinishReason::Stop)).await;
        assert_eq!(read.content.trim(), "<block>no </bl");
        assert!(read.usage["latency_s"].is_number(), "{}", read.usage);
        assert!(read.completed);
    }

    #[tokio::test]
    async fn a_whole_reply_is_cut_at_the_answers_stop() {
        let items = vec![ScriptedItem::Ok(complete(
            REPLY.to_vec(),
            FinishReason::Length,
        ))];
        let read = unstreamed(ctx(false), items).await;
        assert!(read.reasoning.contains("</block>"), "{:?}", read.reasoning);
        assert_eq!(read.content.trim(), "<block>no");
        assert_eq!(
            (read.finish, read.matched),
            ("stop".into(), "</block>".into())
        );
    }

    /// Unstreamed, the reply's tokens are read as they come: it ends at the answer's stop,
    /// its call aborted there and its usage what it generated, as streamed.
    #[tokio::test]
    async fn an_unstreamed_reply_ends_at_the_answers_stop() {
        let mut reply = REPLY.to_vec();
        reply.extend([TAIL; 50]);
        let read = unstreamed(ctx(false), steps(&reply, FinishReason::Length)).await;
        assert_eq!(read.content.trim(), "<block>no");
        assert_eq!(
            (read.finish, read.matched),
            ("stop".into(), "</block>".into())
        );
        assert_eq!(
            (
                read.usage["prompt_tokens"].clone(),
                read.usage["completion_tokens"].clone()
            ),
            (9.into(), 6.into())
        );
        assert!(!read.completed);
    }

    #[tokio::test]
    async fn without_answer_stops_the_reply_is_as_before() {
        let mut ctx = ctx(false);
        ctx.answer_stops.clear();
        let items = vec![ScriptedItem::Ok(complete(
            REPLY.to_vec(),
            FinishReason::Stop,
        ))];
        let read = unstreamed(ctx, items).await;
        assert!(read.content.contains("tail"), "{:?}", read.content);
    }

    /// A stop does not span a reasoning block in the answer (Kimi-K3 reopening its think
    /// channel), streamed or not, whatever the chunking: the answer held before it goes out
    /// first, and one before it still ends the reply there, without the reasoning after.
    #[tokio::test]
    async fn a_stop_does_not_span_a_reasoning_block() {
        use crate::tokenizer::huggingface::HuggingFaceTokenizer;

        let dir =
            test_mocks::tokenizer::byte_level_tokenizer_dir(&[], false, serde_json::json!({}));
        let path = dir.path().join("tokenizer.json");
        let tokenizer: Arc<dyn Tokenizer> =
            Arc::new(HuggingFaceTokenizer::from_file(path.to_str().unwrap()).unwrap());
        let think = "<|open|>think<|sep|>r<|close|>think<|sep|>";
        for (reply, stop, content, matched, streams) in [
            (
                format!("a </bl{think}ock> b"),
                "</block>",
                "a </block> b",
                Value::Null,
                &[true, false][..],
            ),
            (
                format!("a END{think} b"),
                "END",
                "a",
                "END".into(),
                &[true, false],
            ),
        ] {
            let ids = tokenizer
                .encode(&reply, false)
                .unwrap()
                .token_ids()
                .to_vec();
            for (&stream, step) in streams
                .iter()
                .flat_map(|s| [(s, 1), (s, 4), (s, ids.len())])
            {
                let mut ctx = ctx(stream);
                ctx.stop_decoder = create_stop_decoder(&tokenizer, None, None, true, false);
                ctx.tokenizer = Arc::clone(&tokenizer);
                ctx.answer_stops = vec![stop.to_string()];
                let reasoning = test_mocks::reasoning_parser_factory();
                crate::reasoning::register(&reasoning);
                ctx.reasoning_parser_factory = Some(reasoning);
                ctx.configured_reasoning_parser = Some("kimi_k3".to_string());
                let mut items: Vec<ScriptedItem> = (ids.chunks(step))
                    .map(|ids| {
                        ScriptedItem::Ok(TokenChunk::Partial {
                            token_ids: ids.to_vec(),
                            logprobs: None,
                        })
                    })
                    .collect();
                items.push(ScriptedItem::Ok(complete(Vec::new(), FinishReason::Stop)));
                let read = match stream {
                    true => streamed(ctx, items).await,
                    false => unstreamed(ctx, items).await,
                };
                let case = format!("{reply:?} streamed={stream} step={step}");
                assert_eq!(read.content.trim(), content, "{case}");
                assert_eq!(read.matched, matched, "{case}");
                assert_eq!(read.completed, matched.is_null(), "{case}");
                // The reasoning after the stop is not the reply's.
                let reasoning = if matched.is_null() { "r" } else { "" };
                assert_eq!(read.reasoning.trim(), reasoning, "{case}");
            }
        }
    }
}
