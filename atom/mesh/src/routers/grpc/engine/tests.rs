mod a_payload_to_proto {
    use crate::protocols::common::StringOrArray;
    use crate::routers::grpc::engine::payload_to_proto::{to_sglang_proto, to_vllm_proto};
    use crate::routers::prepare::generation_payload::{
        GenerationPayload, LogprobConfig, PdMetadata, SamplingParams, StopConfig,
    };

    fn default_sampling() -> SamplingParams {
        SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            top_k: -1,
            min_p: 0.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            repetition_penalty: 1.0,
            max_new_tokens: Some(64),
            min_new_tokens: 0,
            n: 1,
            ignore_eos: false,
        }
    }

    fn default_logprob() -> LogprobConfig {
        LogprobConfig {
            return_logprob: false,
            top_logprobs_num: 0,
            logprob_start_len: -1,
            token_ids_logprob: Vec::new(),
            input_logprobs: false,
        }
    }

    fn default_stop() -> StopConfig {
        StopConfig {
            stop: None,
            stop_token_ids: None,
            skip_special_tokens: true,
            no_stop_trim: false,
        }
    }

    fn base_payload() -> GenerationPayload {
        GenerationPayload {
            request_id: "snap-A".to_string(),
            text: "hi".to_string(),
            token_ids: vec![1, 2, 3],
            sampling: default_sampling(),
            stop: default_stop(),
            logprob: default_logprob(),
            tool_constraints: None,
            pd_metadata: None,
            stream: false,
            return_hidden_states: false,
            log_metrics: false,
            structured_output: None,
        }
    }

    #[test]
    fn test_sampling_params_temperature_threads_through() {
        let mut p = base_payload();
        p.sampling.temperature = 0.123_456;
        let proto = to_sglang_proto(&p);
        let s = proto.sampling_params.as_ref().expect("sampling_params");
        assert!((s.temperature - 0.123_456).abs() < f32::EPSILON);
    }

    #[test]
    fn test_top_k_minus_one_disables_filter() {
        let mut p = base_payload();
        p.sampling.top_k = -1;
        let proto = to_sglang_proto(&p);
        let s = proto.sampling_params.as_ref().unwrap();
        assert_eq!(s.top_k, -1);
    }

    #[test]
    fn test_max_new_tokens_threads_through() {
        let mut p = base_payload();
        p.sampling.max_new_tokens = Some(999);
        let proto = to_sglang_proto(&p);
        let s = proto.sampling_params.as_ref().unwrap();
        assert_eq!(s.max_new_tokens, Some(999));
    }

    #[test]
    fn test_stop_string_threads_through_as_string() {
        let mut p = base_payload();
        p.stop.stop = Some(StringOrArray::String("<|im_end|>".to_string()));
        let proto = to_sglang_proto(&p);
        let s = proto.sampling_params.as_ref().unwrap();
        assert!(s.stop.iter().any(|x| x == "<|im_end|>"));
    }

    #[test]
    fn test_stop_array_threads_through_as_repeated() {
        let mut p = base_payload();
        p.stop.stop = Some(StringOrArray::Array(vec![
            "\n\n".to_string(),
            "END".to_string(),
        ]));
        let proto = to_sglang_proto(&p);
        let s = proto.sampling_params.as_ref().unwrap();
        assert!(s.stop.iter().any(|x| x == "\n\n"));
        assert!(s.stop.iter().any(|x| x == "END"));
    }

    #[test]
    fn test_stop_token_ids_threads_through() {
        let mut p = base_payload();
        p.stop.stop_token_ids = Some(vec![151645]);
        let proto = to_sglang_proto(&p);
        let s = proto.sampling_params.as_ref().unwrap();
        assert!(s.stop_token_ids.contains(&151645));
    }

    #[test]
    fn test_token_ids_threads_through() {
        let p = base_payload();
        let proto = to_sglang_proto(&p);
        let tok = proto.tokenized.as_ref().unwrap();
        assert_eq!(tok.input_ids, p.token_ids);
    }

    #[test]
    fn test_request_id_threads_through() {
        let mut p = base_payload();
        p.request_id = "snap-B".to_string();
        let proto = to_sglang_proto(&p);
        assert_eq!(proto.request_id, "snap-B");
    }

    #[test]
    fn test_return_logprob_threads_through() {
        let mut p = base_payload();
        p.logprob.return_logprob = true;
        let proto = to_sglang_proto(&p);
        assert!(proto.return_logprob);
    }

    #[test]
    fn test_top_logprobs_num_threads_through() {
        let mut p = base_payload();
        p.logprob.top_logprobs_num = 5;
        let proto = to_sglang_proto(&p);
        assert_eq!(proto.top_logprobs_num, 5);
    }

    #[test]
    fn test_logprob_start_len_threads_through() {
        let mut p = base_payload();
        p.logprob.logprob_start_len = 7;
        let proto = to_sglang_proto(&p);
        assert_eq!(proto.logprob_start_len, 7);
    }

    #[test]
    fn test_tool_constraint_emits_constrained_decoding_field() {
        use mesh_grpc::sglang_proto::sampling_params::Constraint;
        let mut p = base_payload();
        p.tool_constraints = Some((
            "json_schema".to_string(),
            r#"{"type":"object"}"#.to_string(),
        ));
        let proto = to_sglang_proto(&p);
        let s = proto.sampling_params.as_ref().unwrap();
        assert!(matches!(s.constraint, Some(Constraint::JsonSchema(_))));
    }

    #[test]
    fn test_pd_metadata_threads_into_disaggregated_params() {
        let mut p = base_payload();
        p.pd_metadata = Some(PdMetadata {
            bootstrap_host: "prefill-host".to_string(),
            bootstrap_port: 8998,
            bootstrap_room: 0x4_5b4c,
        });
        let proto = to_sglang_proto(&p);
        let dp = proto
            .disaggregated_params
            .as_ref()
            .expect("disaggregated_params populated for PD payload");
        assert_eq!(dp.bootstrap_host, "prefill-host");
        assert_eq!(dp.bootstrap_port, 8998);
        assert_eq!(dp.bootstrap_room, 0x4_5b4c);
    }

    #[test]
    fn test_no_pd_metadata_yields_no_disaggregated_params() {
        let p = base_payload();
        let proto = to_sglang_proto(&p);
        assert!(proto.disaggregated_params.is_none());
    }

    #[test]
    fn test_vllm_min_p_threads_through() {
        let mut p = base_payload();
        p.sampling.min_p = 0.05;
        let proto = to_vllm_proto(&p);
        let s = proto.sampling_params.as_ref().unwrap();
        assert!((s.min_p - 0.05).abs() < f32::EPSILON);
    }

    #[test]
    fn test_vllm_top_k_minus_one_clamped_to_zero() {
        let mut p = base_payload();
        p.sampling.top_k = -1;
        let proto = to_vllm_proto(&p);
        let s = proto.sampling_params.as_ref().unwrap();
        assert_eq!(s.top_k, 0);
    }

    #[test]
    fn test_vllm_temperature_wrapped_in_some() {
        let mut p = base_payload();
        p.sampling.temperature = 0.5;
        let proto = to_vllm_proto(&p);
        let s = proto.sampling_params.as_ref().unwrap();
        assert_eq!(s.temperature, Some(0.5));
    }
}

mod b_proto_to_chunk {
    use mesh_grpc::sglang_proto;

    use crate::routers::grpc::engine::proto_stream_wrapper::{
        ProtoGenerateComplete, ProtoGenerateStreamChunk,
    };
    use crate::routers::grpc::engine::proto_to_chunk::{
        proto_chunk_to_chunk, proto_complete_to_chunk,
    };
    use crate::routers::token_handle::token_chunk::{FinishReason, MatchedStop, TokenChunk};

    fn sg_complete(token_ids: Vec<u32>) -> sglang_proto::GenerateComplete {
        sglang_proto::GenerateComplete {
            output_ids: token_ids,
            finish_reason: "stop".to_string(),
            ..Default::default()
        }
    }

    fn wrap_complete(c: sglang_proto::GenerateComplete) -> ProtoGenerateComplete {
        ProtoGenerateComplete::Sglang(c)
    }

    fn wrap_chunk(c: sglang_proto::GenerateStreamChunk) -> ProtoGenerateStreamChunk {
        ProtoGenerateStreamChunk::Sglang(c)
    }

    #[test]
    fn test_sglang_complete_to_chunk_maps_token_ids() {
        let c = proto_complete_to_chunk(wrap_complete(sg_complete(vec![1, 2, 3])));
        match c {
            TokenChunk::Complete { token_ids, .. } => assert_eq!(token_ids, vec![1, 2, 3]),
            _ => panic!("expected Complete"),
        }
    }

    #[test]
    fn test_sglang_complete_to_chunk_maps_finish_reason_stop() {
        let c = proto_complete_to_chunk(wrap_complete(sg_complete(vec![1])));
        match c {
            TokenChunk::Complete { finish_reason, .. } => {
                assert!(matches!(finish_reason, FinishReason::Stop));
            }
            _ => panic!("expected Complete"),
        }
    }

    #[test]
    fn test_sglang_complete_to_chunk_maps_finish_reason_length() {
        let mut c = sg_complete(vec![1]);
        c.finish_reason = "length".to_string();
        let chunk = proto_complete_to_chunk(wrap_complete(c));
        match chunk {
            TokenChunk::Complete { finish_reason, .. } => {
                assert!(matches!(finish_reason, FinishReason::Length));
            }
            _ => panic!("expected Complete"),
        }
    }

    #[test]
    fn test_sglang_complete_to_chunk_matched_stop_str() {
        let mut c = sg_complete(vec![1]);
        c.matched_stop =
            Some(sglang_proto::generate_complete::MatchedStop::MatchedStopStr("<eot>".to_string()));
        let chunk = proto_complete_to_chunk(wrap_complete(c));
        match chunk {
            TokenChunk::Complete {
                matched_stop: Some(MatchedStop::Str(s)),
                ..
            } => assert_eq!(s, "<eot>"),
            other => panic!("expected MatchedStop::Str, got {other:?}"),
        }
    }

    #[test]
    fn test_sglang_complete_to_chunk_matched_stop_token_id() {
        let mut c = sg_complete(vec![1]);
        c.matched_stop = Some(sglang_proto::generate_complete::MatchedStop::MatchedTokenId(2));
        let chunk = proto_complete_to_chunk(wrap_complete(c));
        match chunk {
            TokenChunk::Complete {
                matched_stop: Some(MatchedStop::TokenId(t)),
                ..
            } => assert_eq!(t, 2),
            other => panic!("expected MatchedStop::TokenId, got {other:?}"),
        }
    }

    #[test]
    fn test_sglang_complete_to_chunk_no_matched_stop() {
        let chunk = proto_complete_to_chunk(wrap_complete(sg_complete(vec![1])));
        match chunk {
            TokenChunk::Complete { matched_stop, .. } => assert!(matched_stop.is_none()),
            _ => panic!("expected Complete"),
        }
    }

    #[test]
    fn test_sglang_complete_to_chunk_usage_fields() {
        let mut c = sg_complete(vec![1]);
        c.prompt_tokens = 10;
        c.completion_tokens = 5;
        let chunk = proto_complete_to_chunk(wrap_complete(c));
        match chunk {
            TokenChunk::Complete { usage, .. } => {
                assert_eq!(usage.prompt_tokens, 10);
                assert_eq!(usage.completion_tokens, 5);
                assert_eq!(usage.total_tokens, 15);
            }
            _ => panic!("expected Complete"),
        }
    }

    #[test]
    fn test_sglang_chunk_to_chunk_returns_partial() {
        let c = sglang_proto::GenerateStreamChunk {
            token_ids: vec![42],
            ..Default::default()
        };
        let chunk = proto_chunk_to_chunk(wrap_chunk(c));
        match chunk {
            TokenChunk::Partial { token_ids, .. } => assert_eq!(token_ids, vec![42]),
            _ => panic!("expected Partial"),
        }
    }

    #[test]
    fn test_sglang_chunk_to_chunk_logprob_collapse() {
        let c = sglang_proto::GenerateStreamChunk {
            token_ids: vec![42],
            output_logprobs: Some(sglang_proto::OutputLogProbs {
                token_logprobs: vec![-0.5],
                token_ids: vec![42],
                top_logprobs: vec![],
            }),
            ..Default::default()
        };
        let chunk = proto_chunk_to_chunk(wrap_chunk(c));
        if let TokenChunk::Partial {
            logprobs: Some(lps),
            ..
        } = chunk
        {
            assert_eq!(lps.items.len(), 1);
            assert_eq!(lps.items[0].token_id, 42);
            assert!((lps.items[0].logprob - (-0.5)).abs() < f32::EPSILON);
        } else {
            panic!("expected logprobs");
        }
    }

    #[test]
    fn test_sglang_complete_to_chunk_input_logprobs_populated_in_single_mode() {
        let mut c = sg_complete(vec![1]);
        c.input_logprobs = Some(sglang_proto::InputLogProbs {
            token_logprobs: vec![
                sglang_proto::InputTokenLogProb { value: Some(-0.1) },
                sglang_proto::InputTokenLogProb { value: Some(-0.2) },
            ],
            token_ids: vec![10, 20],
            top_logprobs: vec![],
        });
        let chunk = proto_complete_to_chunk(wrap_complete(c));
        if let TokenChunk::Complete {
            input_logprobs: Some(ip),
            ..
        } = chunk
        {
            assert_eq!(ip.items.len(), 2);
        } else {
            panic!("expected input_logprobs");
        }
    }

    #[test]
    fn test_sglang_complete_to_chunk_input_logprobs_none_when_missing() {
        let c = sg_complete(vec![1]);
        let chunk = proto_complete_to_chunk(wrap_complete(c));
        if let TokenChunk::Complete { input_logprobs, .. } = chunk {
            assert!(input_logprobs.is_none());
        } else {
            panic!("expected Complete");
        }
    }

    #[test]
    fn test_vllm_complete_to_chunk_parallel_to_sglang() {
        let c = mesh_grpc::vllm_proto::GenerateComplete {
            output_ids: vec![7, 8],
            finish_reason: "stop".to_string(),
            ..Default::default()
        };
        let chunk = proto_complete_to_chunk(ProtoGenerateComplete::Vllm(c));
        match chunk {
            TokenChunk::Complete {
                token_ids,
                finish_reason,
                ..
            } => {
                assert_eq!(token_ids, vec![7, 8]);
                assert!(matches!(finish_reason, FinishReason::Stop));
            }
            _ => panic!("expected Complete"),
        }
    }

    #[test]
    fn test_vllm_chunk_to_chunk_parallel_to_sglang() {
        let c = mesh_grpc::vllm_proto::GenerateStreamChunk {
            token_ids: vec![42],
            ..Default::default()
        };
        let chunk = proto_chunk_to_chunk(ProtoGenerateStreamChunk::Vllm(c));
        assert!(matches!(chunk, TokenChunk::Partial { .. }));
    }

    #[test]
    fn test_meta_cached_tokens_threads_through() {
        let mut c = sg_complete(vec![1]);
        c.cached_tokens = 7;
        let chunk = proto_complete_to_chunk(wrap_complete(c));
        if let TokenChunk::Complete { meta, .. } = chunk {
            assert_eq!(meta.cached_tokens, 7);
        } else {
            panic!("expected Complete");
        }
    }
}

mod c_worker_client_cache {
    use crate::core::worker::WorkerType;
    use crate::routers::grpc::engine::worker_client_cache::get_grpc_client_from_worker;
    use crate::routers::test_mocks::{mock_grpc_worker, mock_http_only_worker};

    #[tokio::test]
    async fn test_get_client_from_http_only_worker_returns_5xx_response() {
        let w = mock_http_only_worker("http://h:8000");
        match get_grpc_client_from_worker(&w).await {
            Ok(_) => panic!("expected error for http-only worker"),
            Err(resp) => assert!(resp.status().is_server_error()),
        }
    }

    #[tokio::test]
    async fn test_get_client_from_grpc_worker_attempts_connect_and_fails_offline() {
        let w = mock_grpc_worker("http://127.0.0.1:1", WorkerType::Regular);
        match get_grpc_client_from_worker(&w).await {
            Ok(_) => panic!("expected connect failure for offline grpc worker"),
            Err(resp) => assert!(resp.status().is_server_error()),
        }
    }

    #[tokio::test]
    async fn test_get_client_from_grpc_prefill_worker_attempts_connect_and_fails_offline() {
        let w = mock_grpc_worker(
            "http://127.0.0.1:1",
            WorkerType::Prefill {
                bootstrap_port: None,
            },
        );
        match get_grpc_client_from_worker(&w).await {
            Ok(_) => panic!("expected connect failure for offline grpc prefill worker"),
            Err(resp) => assert!(resp.status().is_server_error()),
        }
    }
}

mod d_pd_stream_merge {
    use std::time::Duration;

    use futures::StreamExt;

    use crate::routers::grpc::engine::pd_stream_merge::merge_pd_streams;
    use crate::routers::token_handle::engine_error::EngineError;
    use crate::routers::token_handle::test_support::{
        scripted_stream_with_drop_observer, scripted_stream_with_poll_counter, ScriptedItem,
    };
    use crate::routers::token_handle::token_chunk::{
        FinishReason, InputLogprobs, TokenChunk, TokenLogprob, Usage, WorkerMeta,
    };

    fn meta() -> WorkerMeta {
        WorkerMeta {
            request_id: "r".to_string(),
            weight_version: None,
            cached_tokens: 0,
            timing: None,
        }
    }

    fn partial(token_id: u32) -> TokenChunk {
        TokenChunk::Partial {
            token_ids: vec![token_id],
            logprobs: None,
        }
    }

    fn complete_with_input_logprobs(ip: Option<InputLogprobs>) -> TokenChunk {
        TokenChunk::Complete {
            token_ids: vec![],
            finish_reason: FinishReason::Stop,
            matched_stop: None,
            usage: Usage {
                prompt_tokens: 0,
                completion_tokens: 0,
                total_tokens: 0,
            },
            logprobs: None,
            input_logprobs: ip,
            meta: meta(),
        }
    }

    fn ip(n: u32) -> InputLogprobs {
        InputLogprobs {
            items: (0..n)
                .map(|i| TokenLogprob {
                    token_id: i,
                    logprob: -0.1,
                    decoded_text: None,
                    top: vec![],
                })
                .collect(),
        }
    }

    #[tokio::test]
    async fn pd_merge_t1_prefill_drained_beside_decode_when_no_input_logprobs() {
        let (prefill, prefill_poll_count) = scripted_stream_with_poll_counter(vec![
            ScriptedItem::Ok(partial(1)),
            ScriptedItem::Ok(complete_with_input_logprobs(None)),
        ]);
        let (decode, _) = scripted_stream_with_poll_counter(vec![
            ScriptedItem::Ok(partial(10)),
            ScriptedItem::Ok(partial(20)),
            ScriptedItem::Ok(partial(30)),
            ScriptedItem::Ok(complete_with_input_logprobs(None)),
        ]);

        let mut merged = merge_pd_streams(prefill, decode, false);
        let mut yielded = Vec::new();
        while let Some(item) = merged.next().await {
            yielded.push(item.unwrap());
        }
        assert_eq!(yielded.len(), 4, "3 Partial + 1 Complete from decode only");
        assert_eq!(
            prefill_poll_count.load(std::sync::atomic::Ordering::SeqCst),
            2,
            "prefill is drained to its Complete, and no further"
        );
    }

    #[tokio::test]
    async fn pd_merge_t2_injects_input_logprobs_from_prefill_into_decode_complete() {
        let injected = ip(5);
        let injected_clone = injected.clone();
        let (prefill, _) = scripted_stream_with_poll_counter(vec![ScriptedItem::Ok(
            complete_with_input_logprobs(Some(injected_clone)),
        )]);
        let (decode, _) = scripted_stream_with_poll_counter(vec![
            ScriptedItem::Ok(partial(7)),
            ScriptedItem::Ok(complete_with_input_logprobs(None)),
        ]);

        let mut merged = merge_pd_streams(prefill, decode, true);
        let items: Vec<_> = (&mut merged).map(|i| i.unwrap()).collect::<Vec<_>>().await;
        assert_eq!(items.len(), 2);
        match &items[1] {
            TokenChunk::Complete {
                input_logprobs: Some(actual),
                ..
            } => {
                assert_eq!(actual.items.len(), injected.items.len());
            }
            other => panic!("expected Complete with injected logprobs, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn pd_merge_t2_no_partial_from_prefill_leaks_to_consumer() {
        let (prefill, _) = scripted_stream_with_poll_counter(vec![
            ScriptedItem::Ok(partial(99)),
            ScriptedItem::Ok(complete_with_input_logprobs(Some(ip(1)))),
        ]);
        let (decode, _) = scripted_stream_with_poll_counter(vec![
            ScriptedItem::Ok(partial(10)),
            ScriptedItem::Ok(complete_with_input_logprobs(None)),
        ]);
        let mut merged = merge_pd_streams(prefill, decode, true);
        let items: Vec<_> = (&mut merged).map(|i| i.unwrap()).collect::<Vec<_>>().await;
        let token_ids_seen: Vec<u32> = items
            .iter()
            .flat_map(|c| match c {
                TokenChunk::Partial { token_ids, .. } => token_ids.clone(),
                _ => vec![],
            })
            .collect();
        assert!(!token_ids_seen.contains(&99), "prefill Partial 99 leaked");
        assert!(token_ids_seen.contains(&10), "decode Partial missing");
    }

    #[tokio::test]
    async fn pd_merge_t3_prefill_error_propagates_and_decode_dropped() {
        let (prefill, _) = scripted_stream_with_poll_counter(vec![ScriptedItem::Err(
            EngineError::Prefill(String::new()),
        )]);
        let (decode, decode_polls) = scripted_stream_with_poll_counter(vec![
            ScriptedItem::Ok(partial(1)),
            ScriptedItem::Ok(complete_with_input_logprobs(None)),
        ]);
        let mut merged = merge_pd_streams(prefill, decode, true);
        let first = merged.next().await.expect("merger yields one item");
        assert!(matches!(first, Err(EngineError::Prefill(_))));
        let second = merged.next().await;
        assert!(
            second.is_none(),
            "Terminal state must yield None subsequently"
        );
        assert_eq!(
            decode_polls.load(std::sync::atomic::Ordering::SeqCst),
            0,
            "decode must not be polled when prefill fails first"
        );
    }

    #[tokio::test]
    async fn pd_merge_t4_prefill_silent_after_streaming_transition() {
        let (prefill, prefill_polls) = scripted_stream_with_poll_counter(vec![ScriptedItem::Ok(
            complete_with_input_logprobs(Some(ip(2))),
        )]);
        let (decode, _) = scripted_stream_with_poll_counter(vec![
            ScriptedItem::Ok(partial(1)),
            ScriptedItem::Ok(partial(2)),
            ScriptedItem::Ok(partial(3)),
            ScriptedItem::Ok(partial(4)),
            ScriptedItem::Ok(partial(5)),
            ScriptedItem::Ok(complete_with_input_logprobs(None)),
        ]);
        let mut merged = merge_pd_streams(prefill, decode, true);
        let items: Vec<_> = (&mut merged).map(|i| i.unwrap()).collect::<Vec<_>>().await;
        assert_eq!(items.len(), 6);
        assert_eq!(prefill_polls.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn pd_merge_t5_decode_transport_error_propagates_and_prefill_dropped() {
        let (prefill, _, prefill_drop_observed) =
            scripted_stream_with_drop_observer(vec![ScriptedItem::Ok(
                complete_with_input_logprobs(None),
            )]);
        let (decode, _, _) = scripted_stream_with_drop_observer(vec![
            ScriptedItem::Ok(partial(1)),
            ScriptedItem::Ok(partial(2)),
            ScriptedItem::Err(EngineError::Transport(tonic::Status::aborted("dead"))),
        ]);
        let mut merged = merge_pd_streams(prefill, decode, true);
        let mut yielded = Vec::new();
        while let Some(item) = merged.next().await {
            yielded.push(item);
            if matches!(yielded.last(), Some(Err(_))) {
                break;
            }
        }
        assert_eq!(yielded.len(), 3);
        assert!(matches!(yielded[0], Ok(TokenChunk::Partial { .. })));
        assert!(matches!(yielded[1], Ok(TokenChunk::Partial { .. })));
        assert!(matches!(yielded[2], Err(EngineError::Transport(_))));
        drop(merged);
        assert!(
            prefill_drop_observed.load(std::sync::atomic::Ordering::SeqCst),
            "prefill must be dropped after decode error"
        );
    }

    #[tokio::test]
    async fn pd_merge_t5_prefill_early_close_yields_typed_error() {
        let (prefill, _) = scripted_stream_with_poll_counter(Vec::new());
        let (decode, _) = scripted_stream_with_poll_counter(vec![ScriptedItem::Ok(
            complete_with_input_logprobs(None),
        )]);
        let mut merged = merge_pd_streams(prefill, decode, true);
        let first = merged.next().await.unwrap();
        assert!(matches!(first, Err(EngineError::PrefillEarlyClose)));
    }

    #[tokio::test]
    async fn pd_merge_t6_consumer_drop_propagates_to_both_upstreams() {
        let (prefill, _, prefill_drop_observed) =
            scripted_stream_with_drop_observer(vec![ScriptedItem::Ok(
                complete_with_input_logprobs(None),
            )]);
        let (decode, _, decode_drop_observed) = scripted_stream_with_drop_observer(vec![
            ScriptedItem::Ok(partial(1)),
            ScriptedItem::Ok(partial(2)),
            ScriptedItem::Ok(partial(3)),
            ScriptedItem::Ok(partial(4)),
        ]);
        let mut merged = merge_pd_streams(prefill, decode, true);
        for _ in 0..3 {
            let _ = merged.next().await;
        }
        drop(merged);
        assert!(prefill_drop_observed.load(std::sync::atomic::Ordering::SeqCst));
        assert!(decode_drop_observed.load(std::sync::atomic::Ordering::SeqCst));
    }

    #[tokio::test]
    async fn pd_merge_t7_pending_prefill_blocks_decode_until_timeout() {
        let (prefill, _) = crate::routers::token_handle::test_support::pending_forever_stream();
        let (decode, _) = scripted_stream_with_poll_counter(vec![
            ScriptedItem::Ok(partial(1)),
            ScriptedItem::Ok(complete_with_input_logprobs(None)),
        ]);
        let mut merged = merge_pd_streams(prefill, decode, true);
        let timed = tokio::time::timeout(Duration::from_millis(100), merged.next()).await;
        assert!(timed.is_err());
    }

    #[tokio::test]
    async fn pd_merge_decode_incomplete_yields_typed_error() {
        let (prefill, _) = scripted_stream_with_poll_counter(vec![ScriptedItem::Ok(
            complete_with_input_logprobs(None),
        )]);
        let (decode, _) = scripted_stream_with_poll_counter(vec![ScriptedItem::Ok(partial(1))]);
        let mut merged = merge_pd_streams(prefill, decode, true);
        let _first = merged.next().await.unwrap().unwrap();
        let second = merged.next().await.unwrap();
        assert!(matches!(second, Err(EngineError::DecodeIncomplete)));
    }

    #[tokio::test]
    async fn pd_merge_prefill_partial_in_waiting_state_silently_dropped() {
        let (prefill, _) = scripted_stream_with_poll_counter(vec![
            ScriptedItem::Ok(partial(99)),
            ScriptedItem::Ok(partial(100)),
            ScriptedItem::Ok(complete_with_input_logprobs(Some(ip(1)))),
        ]);
        let (decode, _) = scripted_stream_with_poll_counter(vec![
            ScriptedItem::Ok(partial(1)),
            ScriptedItem::Ok(complete_with_input_logprobs(None)),
        ]);
        let mut merged = merge_pd_streams(prefill, decode, true);
        let items: Vec<_> = (&mut merged).map(|i| i.unwrap()).collect::<Vec<_>>().await;
        assert_eq!(items.len(), 2);
    }
}

mod e_engine_dispatch {
    use std::sync::{Arc, LazyLock};

    use crate::core::placement::types::PlacementPlan;
    use crate::core::worker::WorkerType;
    use crate::routers::grpc::engine::{DispatchContext, Dispatcher, GrpcEngine, PlanLoads};
    use crate::routers::prepare::generation_payload::{
        GenerationPayload, LogprobConfig, SamplingParams, StopConfig,
    };
    use crate::routers::test_mocks::{mock_grpc_worker, mock_http_only_worker, MockDispatcher};
    use crate::routers::token_handle::engine_error::EngineError;
    use crate::routers::token_handle::test_support::synthetic_single_stream;
    use crate::tokenizer::MockTokenizer;

    /// The mock tokenizer, and no headers.
    fn context() -> DispatchContext<'static> {
        static TOKENIZER: LazyLock<MockTokenizer> = LazyLock::new(MockTokenizer::new);
        DispatchContext {
            tokenizer: &*TOKENIZER,
            headers: None,
            model_id: None,
            policies: None,
        }
    }

    fn basic_payload() -> GenerationPayload {
        GenerationPayload {
            request_id: "r".to_string(),
            text: "x".to_string(),
            token_ids: vec![1],
            sampling: SamplingParams {
                temperature: 1.0,
                top_p: 1.0,
                top_k: -1,
                min_p: 0.0,
                frequency_penalty: 0.0,
                presence_penalty: 0.0,
                repetition_penalty: 1.0,
                max_new_tokens: Some(1),
                min_new_tokens: 0,
                n: 1,
                ignore_eos: false,
            },
            stop: StopConfig {
                stop: None,
                stop_token_ids: None,
                skip_special_tokens: false,
                no_stop_trim: false,
            },
            logprob: LogprobConfig {
                return_logprob: false,
                top_logprobs_num: 0,
                logprob_start_len: -1,
                token_ids_logprob: Vec::new(),
                input_logprobs: false,
            },
            tool_constraints: None,
            pd_metadata: None,
            stream: false,
            return_hidden_states: false,
            log_metrics: false,
            structured_output: None,
        }
    }

    #[tokio::test]
    async fn test_dispatch_single_connection_acquire_failure_returns_typed_error() {
        let e = GrpcEngine::new();
        let plan = PlacementPlan::Single {
            worker: mock_http_only_worker("http://unreachable:8000"),
            policy_name: "rr",
            prefill_tokens: 0,
        };
        match Dispatcher::dispatch(
            &e,
            &plan,
            PlanLoads::reserve(&plan, None),
            &mut basic_payload(),
            context(),
        )
        .await
        {
            Ok(_) => panic!("expected ConnectionAcquireFailed"),
            Err(err) => assert!(matches!(err, EngineError::ConnectionAcquireFailed(_))),
        }
    }

    #[test]
    fn plan_loads_charge_decode_the_planned_prompt_tokens() {
        let (prefill, decode) = (
            mock_http_only_worker("http://p:8000"),
            mock_http_only_worker("http://d:8000"),
        );
        let plan = PlacementPlan::Pair {
            prefill: prefill.clone(),
            decode: decode.clone(),
            prefill_policy: "rr",
            decode_policy: "least_load",
            prefill_tokens: 0,
            decode_tokens: Some(7),
        };
        let charged = |w: &Arc<dyn crate::core::Worker>| (w.load(), w.decode_kv_tokens());
        let loads = PlanLoads::reserve(&plan, None);
        assert_eq!((charged(&prefill), charged(&decode)), ((1, 0), (1, 7)));
        drop(loads);
        assert_eq!((charged(&prefill), charged(&decode)), ((0, 0), (0, 0)));
    }

    #[tokio::test]
    async fn test_dispatch_pair_connection_acquire_failure_returns_typed_error() {
        let e = GrpcEngine::new();
        let plan = PlacementPlan::Pair {
            prefill: mock_http_only_worker("http://p:8000"),
            decode: mock_http_only_worker("http://d:8000"),
            prefill_policy: "rr",
            decode_policy: "rr",
            prefill_tokens: 0,
            decode_tokens: None,
        };
        match Dispatcher::dispatch(
            &e,
            &plan,
            PlanLoads::reserve(&plan, None),
            &mut basic_payload(),
            context(),
        )
        .await
        {
            Ok(_) => panic!("expected ConnectionAcquireFailed"),
            Err(err) => assert!(matches!(err, EngineError::ConnectionAcquireFailed(_))),
        }
    }

    #[tokio::test]
    async fn test_mock_dispatcher_single_records_call_and_returns_scripted_stream() {
        let stream = synthetic_single_stream(Vec::new());
        let mock = MockDispatcher::new(vec![Ok(stream)]);
        let plan = PlacementPlan::Single {
            worker: mock_grpc_worker("http://w:8000", WorkerType::Regular),
            policy_name: "rr",
            prefill_tokens: 0,
        };
        let _s = mock
            .dispatch(
                &plan,
                PlanLoads::reserve(&plan, None),
                &mut basic_payload(),
                context(),
            )
            .await
            .unwrap();
        let calls = mock.calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].placement_kind, "single");
        assert_eq!(calls[0].worker_url, "http://w:8000");
    }

    #[tokio::test]
    async fn test_mock_dispatcher_pair_records_both_worker_urls() {
        let stream = synthetic_single_stream(Vec::new());
        let mock = MockDispatcher::new(vec![Ok(stream)]);
        let plan = PlacementPlan::Pair {
            prefill: mock_grpc_worker(
                "http://p:8000",
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
            ),
            decode: mock_grpc_worker("http://d:8000", WorkerType::Decode),
            prefill_policy: "rr",
            decode_policy: "rr",
            prefill_tokens: 0,
            decode_tokens: None,
        };
        let _s = mock
            .dispatch(
                &plan,
                PlanLoads::reserve(&plan, None),
                &mut basic_payload(),
                context(),
            )
            .await
            .unwrap();
        let calls = mock.calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].placement_kind, "pair");
        assert_eq!(calls[0].worker_url, "http://p:8000|http://d:8000");
    }

    #[tokio::test]
    async fn test_mock_dispatcher_returns_scripted_error() {
        let mock = MockDispatcher::new(vec![Err(EngineError::RequestBuildFailed("bad".into()))]);
        let plan = PlacementPlan::Single {
            worker: mock_grpc_worker("http://w:8000", WorkerType::Regular),
            policy_name: "rr",
            prefill_tokens: 0,
        };
        match mock
            .dispatch(
                &plan,
                PlanLoads::reserve(&plan, None),
                &mut basic_payload(),
                context(),
            )
            .await
        {
            Ok(_) => panic!("expected RequestBuildFailed"),
            Err(err) => assert!(matches!(err, EngineError::RequestBuildFailed(_))),
        }
    }

    #[test]
    fn test_engine_is_dispatcher_trait_object_safe() {
        let e: Arc<dyn Dispatcher> = Arc::new(GrpcEngine::new());
        let _ = e;
    }
}

mod f_drop_propagation {
    use std::sync::atomic::Ordering;

    use crate::routers::grpc::engine::pd_stream_merge::merge_pd_streams;
    use crate::routers::token_handle::engine_error::EngineError;
    use crate::routers::token_handle::test_support::{
        scripted_stream_with_drop_observer, ScriptedItem,
    };
    use crate::routers::token_handle::token_chunk::{FinishReason, TokenChunk, Usage, WorkerMeta};

    fn done() -> TokenChunk {
        TokenChunk::Complete {
            token_ids: vec![],
            finish_reason: FinishReason::Stop,
            matched_stop: None,
            usage: Usage {
                prompt_tokens: 0,
                completion_tokens: 0,
                total_tokens: 0,
            },
            logprobs: None,
            input_logprobs: None,
            meta: WorkerMeta {
                request_id: "r".to_string(),
                weight_version: None,
                cached_tokens: 0,
                timing: None,
            },
        }
    }

    #[tokio::test]
    async fn test_drop_single_mode_propagates_to_inner_streaming() {
        let (s, _, drop_observed) =
            scripted_stream_with_drop_observer(vec![ScriptedItem::Ok(done())]);
        drop(s);
        assert!(drop_observed.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn test_drop_pd_mode_propagates_to_both_inner_streams() {
        let (p, _, p_drop) = scripted_stream_with_drop_observer(vec![ScriptedItem::Ok(done())]);
        let (d, _, d_drop) = scripted_stream_with_drop_observer(vec![ScriptedItem::Ok(done())]);
        let merged = merge_pd_streams(p, d, false);
        drop(merged);
        assert!(p_drop.load(Ordering::SeqCst));
        assert!(d_drop.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn test_clean_exit_pd_mode_marks_prefill_completed_before_drop() {
        let (p, mark_completed_observed, p_drop) =
            crate::routers::token_handle::test_support::scripted_with_mark_completed(vec![
                ScriptedItem::Ok(done()),
            ]);
        let (d, _, _) = scripted_stream_with_drop_observer(vec![ScriptedItem::Ok(done())]);
        let mut merged = merge_pd_streams(p, d, true);
        use futures::StreamExt;
        while merged.next().await.is_some() {}
        drop(merged);
        assert!(
            mark_completed_observed.load(Ordering::SeqCst),
            "prefill must be mark_completed() on clean exit"
        );
        assert!(p_drop.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn test_non_clean_exit_does_not_mark_completed() {
        let (p, mark_completed_observed, _) =
            crate::routers::token_handle::test_support::scripted_with_mark_completed(vec![
                ScriptedItem::Err(EngineError::Prefill(String::new())),
            ]);
        let (d, _, _) = scripted_stream_with_drop_observer(vec![ScriptedItem::Ok(done())]);
        let mut merged = merge_pd_streams(p, d, true);
        use futures::StreamExt;
        let _ = merged.next().await;
        drop(merged);
        assert!(
            !mark_completed_observed.load(Ordering::SeqCst),
            "prefill must NOT be mark_completed() on error path"
        );
    }
}

/// A vLLM or SGLang worker that fails a request before it answers: through the gRPC
/// router with `dp_sticky` placing, and at the engine for a pair's legs.
mod g_worker_failures {
    use std::collections::VecDeque;
    use std::pin::Pin;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use http::StatusCode;
    use mesh_grpc::sglang_proto::{self as sglang, sglang_scheduler_server as sglang_server};
    use mesh_grpc::vllm_proto::{self as vllm, vllm_engine_server as vllm_server};
    use serde_json::json;
    use tonic::transport::{server::TcpIncoming, Server};
    use tonic::{Code, Request, Response, Status};

    use crate::core::placement::types::PlacementPlan;
    use crate::core::worker::{ConnectionMode, RuntimeType, Worker, WorkerType};
    use crate::core::BasicWorkerBuilder;
    use crate::protocols::generate::GenerateRequest as GenerateBody;
    use crate::routers::grpc::engine::{DispatchContext, GrpcEngine, PlanLoads};
    use crate::routers::grpc::router::GrpcRouter;
    use crate::routers::prepare::build_generate_payload;
    use crate::routers::test_mocks::sticky_grpc_router;
    use crate::routers::token_handle::engine_error::EngineError;
    use crate::routers::RouterTrait;
    use crate::tokenizer::MockTokenizer;

    type Answers<T> = Pin<Box<dyn futures::Stream<Item = Result<T, Status>> + Send>>;

    /// How a worker answers one Generate call.
    #[derive(Clone, Copy, Debug)]
    enum Answer {
        /// The call does not open: its status comes in place of the response.
        Refused(Code),
        /// The call opens and ends with its status, no message before it.
        Failed(Code),
        /// The call opens and ends with no message.
        Silent,
        /// SGLang's error message, with the HTTP status it names.
        Error(&'static str),
        Complete,
    }

    /// A vLLM or SGLang worker that answers its Generate calls in turn, and completes
    /// those past the last one scripted.
    #[derive(Default)]
    struct Fake {
        answers: Mutex<VecDeque<Answer>>,
        calls: Mutex<usize>,
    }

    impl Fake {
        fn answering(answers: &[Answer]) -> Arc<Self> {
            Arc::new(Self {
                answers: Mutex::new(answers.iter().copied().collect()),
                calls: Mutex::default(),
            })
        }

        fn calls(&self) -> usize {
            *self.calls.lock().unwrap()
        }

        /// The next call's answer as a stream of a runtime's messages: `complete`, and
        /// `error` for the HTTP status an error message names.
        fn answer<T: Send + 'static>(
            &self,
            complete: T,
            error: impl Fn(&str) -> T,
        ) -> Result<Response<Answers<T>>, Status> {
            *self.calls.lock().unwrap() += 1;
            let scripted = self.answers.lock().unwrap().pop_front();
            let messages = match scripted.unwrap_or(Answer::Complete) {
                Answer::Refused(code) => return Err(Status::new(code, "refused")),
                Answer::Failed(code) => vec![Err(Status::new(code, "failed"))],
                Answer::Silent => Vec::new(),
                Answer::Error(http_status) => vec![Ok(error(http_status))],
                Answer::Complete => vec![Ok(complete)],
            };
            Ok(Response::new(Box::pin(futures::stream::iter(messages))))
        }
    }

    fn unserved<T>(what: &'static str) -> Result<Response<T>, Status> {
        Err(Status::unimplemented(what))
    }

    #[tonic::async_trait]
    impl vllm_server::VllmEngine for Fake {
        type GenerateStream = Answers<vllm::GenerateResponse>;

        async fn generate(
            &self,
            _: Request<vllm::GenerateRequest>,
        ) -> Result<Response<Self::GenerateStream>, Status> {
            let message = |response| vllm::GenerateResponse {
                response: Some(response),
            };
            let complete = vllm::GenerateComplete {
                output_ids: vec![4],
                finish_reason: "stop".into(),
                ..Default::default()
            };
            let complete = message(vllm::generate_response::Response::Complete(complete));
            // vLLM has no error message: a call of its fails by its status.
            self.answer(complete, |_| unreachable!("vLLM sends no error message"))
        }

        async fn embed(
            &self,
            _: Request<vllm::EmbedRequest>,
        ) -> Result<Response<vllm::EmbedResponse>, Status> {
            unserved("embed")
        }

        async fn health_check(
            &self,
            _: Request<vllm::HealthCheckRequest>,
        ) -> Result<Response<vllm::HealthCheckResponse>, Status> {
            unserved("health_check")
        }

        async fn abort(
            &self,
            _: Request<vllm::AbortRequest>,
        ) -> Result<Response<vllm::AbortResponse>, Status> {
            unserved("abort")
        }

        async fn get_model_info(
            &self,
            _: Request<vllm::GetModelInfoRequest>,
        ) -> Result<Response<vllm::GetModelInfoResponse>, Status> {
            unserved("get_model_info")
        }

        async fn get_server_info(
            &self,
            _: Request<vllm::GetServerInfoRequest>,
        ) -> Result<Response<vllm::GetServerInfoResponse>, Status> {
            unserved("get_server_info")
        }
    }

    #[tonic::async_trait]
    impl sglang_server::SglangScheduler for Fake {
        type GenerateStream = Answers<sglang::GenerateResponse>;

        async fn generate(
            &self,
            _: Request<sglang::GenerateRequest>,
        ) -> Result<Response<Self::GenerateStream>, Status> {
            let message = |response| sglang::GenerateResponse {
                request_id: "r".into(),
                response: Some(response),
            };
            let complete = sglang::GenerateComplete {
                output_ids: vec![4],
                finish_reason: "stop".into(),
                ..Default::default()
            };
            let complete = message(sglang::generate_response::Response::Complete(complete));
            self.answer(complete, |http_status| {
                let error = sglang::GenerateError {
                    message: "the engine's error".into(),
                    http_status_code: http_status.into(),
                    details: String::new(),
                };
                message(sglang::generate_response::Response::Error(error))
            })
        }

        async fn embed(
            &self,
            _: Request<sglang::EmbedRequest>,
        ) -> Result<Response<sglang::EmbedResponse>, Status> {
            unserved("embed")
        }

        async fn health_check(
            &self,
            _: Request<sglang::HealthCheckRequest>,
        ) -> Result<Response<sglang::HealthCheckResponse>, Status> {
            unserved("health_check")
        }

        async fn abort(
            &self,
            _: Request<sglang::AbortRequest>,
        ) -> Result<Response<sglang::AbortResponse>, Status> {
            unserved("abort")
        }

        async fn get_model_info(
            &self,
            _: Request<sglang::GetModelInfoRequest>,
        ) -> Result<Response<sglang::GetModelInfoResponse>, Status> {
            unserved("get_model_info")
        }

        async fn get_server_info(
            &self,
            _: Request<sglang::GetServerInfoRequest>,
        ) -> Result<Response<sglang::GetServerInfoResponse>, Status> {
            unserved("get_server_info")
        }

        async fn get_loads(
            &self,
            _: Request<sglang::GetLoadsRequest>,
        ) -> Result<Response<sglang::GetLoadsResponse>, Status> {
            unserved("get_loads")
        }
    }

    /// `fake` served on a free local port as a `runtime` worker of model "m" and `kind`.
    async fn serve(fake: &Arc<Fake>, runtime: RuntimeType, kind: WorkerType) -> Arc<dyn Worker> {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("grpc://{}", listener.local_addr().unwrap());
        let mut server = Server::builder();
        let router = match runtime {
            RuntimeType::Vllm => {
                server.add_service(vllm_server::VllmEngineServer::from_arc(fake.clone()))
            }
            _ => server.add_service(sglang_server::SglangSchedulerServer::from_arc(fake.clone())),
        };
        tokio::spawn(router.serve_with_incoming(TcpIncoming::from(listener)));
        let worker = BasicWorkerBuilder::new(url)
            .worker_type(kind)
            .connection_mode(ConnectionMode::Grpc { port: None })
            .runtime_type(runtime)
            .model_id("m")
            .build();
        Arc::new(worker)
    }

    /// Two `runtime` workers behind the sticky router. A new session goes to the worker
    /// with the least load: the first, which answers by `script`; the other completes.
    async fn pair_of(runtime: RuntimeType, script: &[Answer]) -> (GrpcRouter, [Arc<Fake>; 2]) {
        let fakes = [Fake::answering(script), Fake::answering(&[])];
        let workers = [
            serve(&fakes[0], runtime.clone(), WorkerType::Regular).await,
            serve(&fakes[1], runtime, WorkerType::Regular).await,
        ];
        workers[1].increment_load();
        (sticky_grpc_router(&workers).await, fakes)
    }

    /// A /generate request of session "s" through `router`, to its response's status.
    async fn generate(router: &GrpcRouter, stream: bool) -> StatusCode {
        let mut headers = http::HeaderMap::new();
        headers.insert("x-session-id", "s".parse().unwrap());
        let body = json!({
            "rid": "r", "input_ids": [7, 8, 9], "stream": stream,
            "sampling_params": {"max_new_tokens": 8},
        });
        let body: GenerateBody = serde_json::from_value(body).unwrap();
        let request = router.route_generate(Some(&headers), &body, Some("m"));
        let answered = tokio::time::timeout(Duration::from_secs(60), request).await;
        let response = answered.expect("the request hung");
        let status = response.status();
        // A streamed answer is read to its end, so each call it makes has been made.
        let read = axum::body::to_bytes(response.into_body(), usize::MAX);
        tokio::time::timeout(Duration::from_secs(60), read)
            .await
            .expect("the answer hung")
            .unwrap();
        status
    }

    fn calls(fakes: &[Arc<Fake>; 2]) -> [usize; 2] {
        [fakes[0].calls(), fakes[1].calls()]
    }

    const MOVED: &str = r#"mesh_session_worker_change_total{pool="regular",reason="rebind"} 1"#;

    /// A server's status is one that gRPC's HTTP mapping answers with a 5xx; any other
    /// is the request's own.
    #[test]
    fn the_statuses_of_a_server_error_are_the_worker_s() {
        let servers = [
            Code::Unknown,
            Code::DeadlineExceeded,
            Code::Unimplemented,
            Code::Internal,
            Code::Unavailable,
            Code::DataLoss,
        ];
        for value in 0..=16 {
            let code = Code::from(value);
            let server = super::super::is_server_status(code);
            assert_eq!(server, servers.contains(&code), "{code:?}");
        }
    }

    /// The worker's failure before its first answer, however the call carries it: the
    /// request is retried on the other worker and the session moves there, streamed or
    /// not.
    #[tokio::test]
    async fn a_session_leaves_the_worker_that_fails_before_its_first_answer() {
        use Answer::{Error, Failed, Refused, Silent};
        use RuntimeType::{Sglang, Vllm};
        for (runtime, failure) in [
            (Vllm, Refused(Code::Unavailable)),
            (Vllm, Refused(Code::Internal)),
            (Vllm, Refused(Code::DeadlineExceeded)),
            (Vllm, Failed(Code::Internal)),
            (Vllm, Silent),
            (Sglang, Refused(Code::Unavailable)),
            (Sglang, Error("500")),
            (Sglang, Error("")),
        ] {
            for stream in [false, true] {
                let recorder =
                    metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
                let handle = recorder.handle();
                let _recorder = metrics::set_default_local_recorder(&recorder);
                let (router, fakes) = pair_of(runtime.clone(), &[failure]).await;
                let named = format!("{runtime} worker, {failure:?}, stream {stream}");
                assert_eq!(generate(&router, stream).await, StatusCode::OK, "{named}");
                assert_eq!(calls(&fakes), [1, 1], "{named}");
                let rendered = handle.render();
                assert!(rendered.contains(MOVED), "{named}: {rendered}");
            }
        }
    }

    /// A request the worker refuses as the request's own, here a 400 or 422, is answered
    /// with that status and not retried, and the session's next request is the worker's
    /// still.
    #[tokio::test]
    async fn a_request_s_own_error_keeps_its_status_and_its_session() {
        use Answer::{Error, Failed, Refused};
        use RuntimeType::{Sglang, Vllm};
        for (runtime, refusal, status) in [
            (
                Vllm,
                Refused(Code::InvalidArgument),
                StatusCode::BAD_REQUEST,
            ),
            (Vllm, Failed(Code::InvalidArgument), StatusCode::BAD_REQUEST),
            (
                Sglang,
                Refused(Code::InvalidArgument),
                StatusCode::BAD_REQUEST,
            ),
            (Sglang, Error("400"), StatusCode::BAD_REQUEST),
            (Sglang, Error("422"), StatusCode::UNPROCESSABLE_ENTITY),
        ] {
            let (router, fakes) = pair_of(runtime.clone(), &[refusal]).await;
            let named = format!("{runtime} worker, {refusal:?}");
            assert_eq!(generate(&router, false).await, status, "{named}");
            assert_eq!(generate(&router, false).await, StatusCode::OK, "{named}");
            assert_eq!(calls(&fakes), [2, 0], "{named}");
        }
    }

    /// A 408 or 429 that SGLang's error message names is the request's own as well: the
    /// policy is not told, so the session's next request is the worker's still. Of the
    /// request's own answers these alone are retried, as over HTTP, and the retry is the
    /// worker's too.
    #[tokio::test]
    async fn a_request_s_own_408_or_429_is_retried_on_its_worker() {
        for http_status in ["408", "429"] {
            let script = [Answer::Error(http_status)];
            let (router, fakes) = pair_of(RuntimeType::Sglang, &script).await;
            let named = format!("an error message naming a {http_status}");
            assert_eq!(generate(&router, false).await, StatusCode::OK, "{named}");
            assert_eq!(calls(&fakes), [2, 0], "{named}");
            assert_eq!(generate(&router, false).await, StatusCode::OK, "{named}");
            assert_eq!(calls(&fakes), [3, 0], "{named}");
        }
    }

    /// A pair's leg that does not open for its worker's reason fails as that leg's error
    /// is typed in its stream; for the request's own reason, as a request that could
    /// not be built.
    #[tokio::test]
    async fn a_pair_s_leg_that_does_not_open_fails_as_its_leg() {
        let prefill = WorkerType::Prefill {
            bootstrap_port: None,
        };
        for (failing_prefill, code) in [
            (true, Code::Unavailable),
            (false, Code::Unavailable),
            (true, Code::InvalidArgument),
            (false, Code::InvalidArgument),
        ] {
            let (refusing, serving) = (
                Fake::answering(&[Answer::Refused(code)]),
                Fake::answering(&[]),
            );
            let (p, d) = if failing_prefill {
                (&refusing, &serving)
            } else {
                (&serving, &refusing)
            };
            let plan = PlacementPlan::Pair {
                prefill: serve(p, RuntimeType::Vllm, prefill.clone()).await,
                decode: serve(d, RuntimeType::Vllm, WorkerType::Decode).await,
                prefill_policy: "rr",
                decode_policy: "rr",
                prefill_tokens: 0,
                decode_tokens: None,
            };
            let body: GenerateBody = serde_json::from_value(json!({"input_ids": [7]})).unwrap();
            let mut payload = build_generate_payload("r".into(), &body, None, vec![7]);
            let tokenizer = MockTokenizer::new();
            let context = DispatchContext {
                tokenizer: &tokenizer,
                headers: None,
                model_id: None,
                policies: None,
            };
            let loads = PlanLoads::reserve(&plan, None);
            let engine = GrpcEngine::new();
            let dispatched = engine.dispatch(&plan, loads, &mut payload, context);
            let dispatched = tokio::time::timeout(Duration::from_secs(60), dispatched).await;
            let Err(error) = dispatched.expect("the dispatch hung") else {
                panic!("the pair opened: prefill failing {failing_prefill}, {code:?}");
            };
            let as_expected = match (code, failing_prefill) {
                (Code::InvalidArgument, _) => matches!(error, EngineError::RequestBuildFailed(_)),
                (_, true) => matches!(error, EngineError::Prefill(_)),
                (_, false) => matches!(error, EngineError::DecodeError(_)),
            };
            assert!(
                as_expected,
                "prefill failing {failing_prefill}, {code:?}: {error}"
            );
        }
    }
}

mod g_followed_loads {
    use std::sync::{Arc, Mutex};

    use futures::StreamExt;

    use crate::core::placement::PlacementPlan;
    use crate::core::{BasicWorkerBuilder, Worker};
    use crate::policies::{RouteLease, RouteTracker};
    use crate::routers::grpc::engine::{PlanLoads, PrefillLeg};
    use crate::routers::token_handle::engine_error::EngineError;
    use crate::routers::token_handle::test_support::synthetic_single_stream;
    use crate::routers::token_handle::token_chunk::{FinishReason, TokenChunk, Usage, WorkerMeta};

    /// What a policy that follows its requests is told of one.
    #[derive(Debug, Default)]
    struct Told(Mutex<Vec<&'static str>>);

    impl RouteTracker for Told {
        fn prefill_complete(&self, _request: u64) {
            self.0.lock().unwrap().push("prefilled");
        }
        fn released(&self, _request: u64) {
            self.0.lock().unwrap().push("released");
        }
    }

    impl Told {
        fn lease(self: &Arc<Self>) -> Option<RouteLease> {
            Some(RouteLease::new(self.clone(), 7))
        }

        fn seen(&self) -> Vec<&'static str> {
            std::mem::take(&mut *self.0.lock().unwrap())
        }
    }

    fn worker(url: &str) -> Arc<dyn Worker> {
        Arc::new(BasicWorkerBuilder::new(url).build())
    }

    fn single() -> PlacementPlan {
        PlacementPlan::Single {
            worker: worker("grpc://w:1"),
            policy_name: "share_cache",
            prefill_tokens: 3,
        }
    }

    fn pair() -> PlacementPlan {
        PlacementPlan::Pair {
            prefill: worker("grpc://p:1"),
            decode: worker("grpc://d:1"),
            prefill_policy: "share_cache",
            decode_policy: "random",
            prefill_tokens: 3,
            decode_tokens: None,
        }
    }

    fn done() -> TokenChunk {
        TokenChunk::Complete {
            token_ids: vec![],
            finish_reason: FinishReason::Stop,
            matched_stop: None,
            usage: Usage {
                prompt_tokens: 0,
                completion_tokens: 0,
                total_tokens: 0,
            },
            logprobs: None,
            input_logprobs: None,
            meta: WorkerMeta {
                request_id: "r".to_string(),
                weight_version: None,
                cached_tokens: 0,
                timing: None,
            },
        }
    }

    /// P's leg of `pair()`, reading `chunks`, with P's load and the lease it carries.
    fn prefill_leg(told: &Arc<Told>, chunks: Vec<Result<TokenChunk, EngineError>>) -> PrefillLeg {
        let loads = PlanLoads::reserve(&pair(), None).with_lease(told.lease());
        let (load, _decode) = loads.take_prefill();
        assert!(load.is_some());
        PrefillLeg::new(synthetic_single_stream(chunks), load)
    }

    #[tokio::test]
    async fn a_single_workers_lease_hears_of_its_first_output_then_that_it_left() {
        let told = Arc::new(Told::default());
        let loads = PlanLoads::reserve(&single(), None).with_lease(told.lease());
        let mut handle = loads.held_by(synthetic_single_stream(vec![Ok(done())]));
        assert!(told.seen().is_empty());
        assert!(matches!(handle.next().await, Some(Ok(_))));
        assert_eq!(told.seen(), ["prefilled"]);
        drop(handle);
        assert_eq!(told.seen(), ["released"]);
    }

    #[tokio::test]
    async fn a_single_worker_that_fails_first_leaves_unprefilled() {
        let told = Arc::new(Told::default());
        let loads = PlanLoads::reserve(&single(), None).with_lease(told.lease());
        let failed = Err(EngineError::Prefill(String::new()));
        let mut handle = loads.held_by(synthetic_single_stream(vec![failed]));
        assert!(matches!(handle.next().await, Some(Err(_))));
        drop(handle);
        assert_eq!(told.seen(), ["released"]);
    }

    #[tokio::test]
    async fn a_pairs_lease_goes_with_the_prefill_legs_load() {
        // P's Complete ends the prefill and P's load with it.
        let told = Arc::new(Told::default());
        let mut leg = prefill_leg(&told, vec![Ok(done())]);
        leg.drain().await;
        assert_eq!(told.seen(), ["prefilled", "released"]);

        // A prefill that fails never finished.
        let told = Arc::new(Told::default());
        let failed = Err(EngineError::Prefill(String::new()));
        let mut leg = prefill_leg(&told, vec![failed]);
        leg.drain().await;
        assert_eq!(told.seen(), ["released"]);

        // The decode's load carries no lease.
        let told = Arc::new(Told::default());
        let loads = PlanLoads::reserve(&pair(), None).with_lease(told.lease());
        let (prefill, decode) = loads.take_prefill();
        drop(decode.held_by(synthetic_single_stream(vec![Ok(done())])));
        assert!(told.seen().is_empty());
        drop(prefill);
        assert_eq!(told.seen(), ["released"]);
    }
}
