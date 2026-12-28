mod a_candidate {
    use std::sync::Arc;

    use super::super::test_support::*;
    use super::super::traits::WorkerSource;
    use crate::core::{ConnectionMode, Worker, WorkerType};

    fn filter_candidates(
        src: &dyn WorkerSource,
        model_id: Option<&str>,
        worker_type: Option<WorkerType>,
        connection_mode: Option<ConnectionMode>,
    ) -> Vec<Arc<dyn Worker>> {
        src.workers_filtered(model_id, worker_type, connection_mode)
            .into_iter()
            .filter(|w| w.is_available())
            .collect()
    }

    #[test]
    fn test_filters_to_specified_model_only() {
        let src = MockWorkerSource::new()
            .add_worker(make_regular_http("http://m1-w1:8000", "m1"))
            .add_worker(make_regular_http("http://m1-w2:8000", "m1"))
            .add_worker(make_regular_http("http://m2-w1:8000", "m2"));

        let result = filter_candidates(&src, Some("m1"), None, None);
        assert_eq!(result.len(), 2);
        assert!(result.iter().all(|w| w.model_id() == "m1"));
    }

    #[test]
    fn test_model_id_none_returns_all_workers() {
        let src = MockWorkerSource::new()
            .add_worker(make_regular_http("http://w1:8000", "m1"))
            .add_worker(make_regular_http("http://w2:8000", "m2"));

        let result = filter_candidates(&src, None, None, None);
        assert_eq!(result.len(), 2);
    }

    #[test]
    fn test_unknown_model_returns_empty() {
        let src = MockWorkerSource::new().add_worker(make_regular_http("http://w:8000", "m1"));

        let result = filter_candidates(&src, Some("m_missing"), None, None);
        assert!(result.is_empty());
    }

    #[test]
    fn test_no_cross_model_contamination() {
        let src = MockWorkerSource::new()
            .add_worker(make_regular_http("http://m1-w:8000", "m1"))
            .add_worker(make_regular_http("http://m2-w:8000", "m2"));

        let result = filter_candidates(&src, Some("m1"), None, None);
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].url(), "http://m1-w:8000");
        assert!(result.iter().all(|w| w.model_id() != "m2"));
    }

    #[test]
    fn test_worker_type_regular_excludes_pd() {
        let src = MockWorkerSource::new()
            .add_worker(make_regular_http("http://r:8000", "m"))
            .add_worker(make_prefill_http("http://p:8000", "m", Some(8998)))
            .add_worker(make_decode_http("http://d:8000", "m"));

        let result = filter_candidates(&src, None, Some(WorkerType::Regular), None);
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].url(), "http://r:8000");
    }

    #[test]
    fn test_worker_type_prefill_excludes_regular_and_decode() {
        let src = MockWorkerSource::new()
            .add_worker(make_regular_http("http://r:8000", "m"))
            .add_worker(make_prefill_http("http://p:8000", "m", Some(8998)))
            .add_worker(make_decode_http("http://d:8000", "m"));

        let result = filter_candidates(
            &src,
            None,
            Some(WorkerType::Prefill {
                bootstrap_port: None,
            }),
            None,
        );
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].url(), "http://p:8000");
    }

    #[test]
    fn test_worker_type_decode_excludes_regular_and_prefill() {
        let src = MockWorkerSource::new()
            .add_worker(make_regular_http("http://r:8000", "m"))
            .add_worker(make_prefill_http("http://p:8000", "m", Some(8998)))
            .add_worker(make_decode_http("http://d:8000", "m"));

        let result = filter_candidates(&src, None, Some(WorkerType::Decode), None);
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].url(), "http://d:8000");
    }

    #[test]
    fn test_connection_mode_http_excludes_grpc() {
        let src = MockWorkerSource::new()
            .add_worker(make_regular_http("http://h:8000", "m"))
            .add_worker(make_regular_grpc("http://g:8000", "m"));

        let result = filter_candidates(&src, None, None, Some(ConnectionMode::Http));
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].url(), "http://h:8000");
    }

    #[test]
    fn test_connection_mode_grpc_excludes_http() {
        let src = MockWorkerSource::new()
            .add_worker(make_regular_http("http://h:8000", "m"))
            .add_worker(make_regular_grpc("http://g:8000", "m"));

        let result = filter_candidates(&src, None, None, Some(ConnectionMode::Grpc { port: None }));
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].url(), "http://g:8000");
    }

    #[test]
    fn test_all_healthy_all_pass() {
        let src = MockWorkerSource::new()
            .add_worker(make_regular_http("http://w1:8000", "m"))
            .add_worker(make_regular_http("http://w2:8000", "m"));

        let result = filter_candidates(&src, None, None, None);
        assert_eq!(result.len(), 2);
    }

    #[test]
    fn test_all_unhealthy_empty_set() {
        let w1 = make_regular_http("http://w1:8000", "m");
        let w2 = make_regular_http("http://w2:8000", "m");
        w1.set_healthy(false);
        w2.set_healthy(false);
        let src = MockWorkerSource::new().add_worker(w1).add_worker(w2);

        let result = filter_candidates(&src, None, None, None);
        assert!(result.is_empty());
    }

    #[test]
    fn test_mixed_health_only_healthy_pass() {
        let healthy = make_regular_http("http://h:8000", "m");
        let unhealthy = make_regular_http("http://u:8000", "m");
        unhealthy.set_healthy(false);
        let src = MockWorkerSource::new()
            .add_worker(healthy)
            .add_worker(unhealthy);

        let result = filter_candidates(&src, None, None, None);
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].url(), "http://h:8000");
    }

    #[test]
    fn test_empty_registry_returns_empty_no_panic() {
        let src = MockWorkerSource::new();
        let result = filter_candidates(&src, Some("m"), None, None);
        assert!(result.is_empty());
        let result2 = filter_candidates(&src, None, None, None);
        assert!(result2.is_empty());
    }

    #[test]
    fn test_prefill_bootstrap_port_variants_both_match() {
        let src = MockWorkerSource::new()
            .add_worker(make_prefill_http("http://sg:8000", "m", Some(8998)))
            .add_worker(make_prefill_http("http://vl:8000", "m", None));

        let result = filter_candidates(
            &src,
            None,
            Some(WorkerType::Prefill {
                bootstrap_port: None,
            }),
            None,
        );
        assert_eq!(result.len(), 2);
    }

    #[test]
    fn test_combined_filters_all_apply() {
        let unhealthy = make_regular_http("http://m1-u:8000", "m1");
        unhealthy.set_healthy(false);
        let src = MockWorkerSource::new()
            .add_worker(make_regular_http("http://m1-h:8000", "m1"))
            .add_worker(unhealthy)
            .add_worker(make_regular_http("http://m2-h:8000", "m2"))
            .add_worker(make_regular_grpc("http://m1-g:8000", "m1"))
            .add_worker(make_prefill_http("http://m1-p:8000", "m1", Some(8998)));

        let result = filter_candidates(
            &src,
            Some("m1"),
            Some(WorkerType::Regular),
            Some(ConnectionMode::Http),
        );
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].url(), "http://m1-h:8000");
    }

    #[test]
    fn test_model_id_some_worker_type_none_returns_all_for_model() {
        let src = MockWorkerSource::new()
            .add_worker(make_regular_http("http://m1-r:8000", "m1"))
            .add_worker(make_prefill_http("http://m1-p:8000", "m1", Some(8998)))
            .add_worker(make_decode_http("http://m1-d:8000", "m1"))
            .add_worker(make_regular_http("http://m2:8000", "m2"));

        let result = filter_candidates(&src, Some("m1"), None, None);
        assert_eq!(result.len(), 3);
        assert!(result.iter().all(|w| w.model_id() == "m1"));
    }

    #[test]
    fn test_dp_aware_same_url_different_dp_rank_both_pass() {
        let src = MockWorkerSource::new()
            .add_worker(make_regular_http("http://shared:8000", "m"))
            .add_worker(make_regular_http("http://shared:8000", "m"));

        let result = filter_candidates(&src, None, None, None);
        assert_eq!(result.len(), 2);
    }

    #[test]
    fn test_filter_scales_linearly_with_worker_count() {
        let mut src = MockWorkerSource::new();
        for i in 0..256 {
            src = src.add_worker(make_regular_http(&format!("http://w{}:8000", i), "m"));
        }

        let result = filter_candidates(&src, Some("m"), Some(WorkerType::Regular), None);
        assert_eq!(result.len(), 256);

        let mut urls: Vec<&str> = result.iter().map(|w| w.url()).collect();
        urls.sort();
        urls.dedup();
        assert_eq!(
            urls.len(),
            256,
            "filter_candidates dropped or duplicated workers"
        );
    }
}

mod b_policy_apply {
    use std::sync::Arc;

    use http::HeaderMap;

    use super::super::policy_apply::apply_policy;
    use super::super::test_support::*;
    use super::super::types::PlacementError;
    use crate::core::{HashRing, Worker};
    use crate::policies::{
        AgenticPolicy, CacheAwarePolicy, LoadBalancingPolicy, PowerOfTwoPolicy, PrefixHashConfig,
        PrefixHashPolicy, RandomPolicy, RoundRobinPolicy,
    };

    fn two_workers() -> Vec<Arc<dyn Worker>> {
        vec![
            make_regular_http("http://w1:8000", "m"),
            make_regular_http("http://w2:8000", "m"),
        ]
    }

    #[tokio::test]
    async fn test_policy_reports_its_prefill_estimate() {
        let candidates = two_workers();
        let tokens = [1u32, 2, 3];
        let descriptor = make_descriptor(Some("m"), None, Some(&tokens), None);
        let (round_robin, agentic) = (RoundRobinPolicy::new(), AgenticPolicy::default());
        let placed = apply_policy(&candidates, &round_robin, &descriptor, None).await;
        assert_eq!(placed.unwrap().prefill_tokens, None);
        let placed = apply_policy(&candidates, &agentic, &descriptor, None).await;
        assert_eq!(placed.unwrap().prefill_tokens, Some(3));
    }

    #[tokio::test]
    async fn test_round_robin_invoked_once_idx_in_range() {
        let candidates = two_workers();
        let recorder = RecordingPolicy::wrap(Arc::new(RoundRobinPolicy::new()));
        let descriptor = make_descriptor(Some("m"), None, None, None);

        let chosen = apply_policy(&candidates, &recorder, &descriptor, None)
            .await
            .unwrap();
        assert_eq!(recorder.call_count(), 1);
        assert!(candidates.iter().any(|w| Arc::ptr_eq(w, &chosen.worker)));
    }

    #[tokio::test]
    async fn test_random_invoked_once_returns_valid_idx() {
        let candidates = two_workers();
        let recorder = RecordingPolicy::wrap(Arc::new(RandomPolicy::new()));
        let descriptor = make_descriptor(Some("m"), None, None, None);

        let chosen = apply_policy(&candidates, &recorder, &descriptor, None)
            .await
            .unwrap();
        assert_eq!(recorder.call_count(), 1);
        assert!(candidates.iter().any(|w| Arc::ptr_eq(w, &chosen.worker)));
    }

    #[tokio::test]
    async fn test_power_of_two_invoked_once() {
        let candidates = two_workers();
        let recorder = RecordingPolicy::wrap(Arc::new(PowerOfTwoPolicy::new()));
        let descriptor = make_descriptor(Some("m"), None, None, None);

        let chosen = apply_policy(&candidates, &recorder, &descriptor, None)
            .await
            .unwrap();
        assert_eq!(recorder.call_count(), 1);
        assert!(candidates.iter().any(|w| Arc::ptr_eq(w, &chosen.worker)));
    }

    #[tokio::test]
    async fn test_cache_aware_receives_request_text() {
        let candidates = two_workers();
        let recorder = RecordingPolicy::wrap(Arc::new(CacheAwarePolicy::new()));
        let descriptor = make_descriptor(Some("m"), Some("hello world"), None, None);

        let _ = apply_policy(&candidates, &recorder, &descriptor, None).await;
        let calls = recorder.calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].request_text.as_deref(), Some("hello world"));
        assert!(recorder.needs_request_text());
    }

    #[tokio::test]
    async fn test_prefix_hash_receives_tokens() {
        let candidates = two_workers();
        let policy = PrefixHashPolicy::new(PrefixHashConfig::default());
        let recorder = RecordingPolicy::wrap(Arc::new(policy));
        let tokens = [10u32, 20, 30];
        let descriptor = make_descriptor(Some("m"), None, Some(&tokens), None);

        let _ = apply_policy(&candidates, &recorder, &descriptor, None).await;
        let calls = recorder.calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].tokens.as_deref(), Some(&tokens[..]));
    }

    #[tokio::test]
    async fn test_hash_ring_keyed_by_real_model_id() {
        let candidates = two_workers();
        let ring = Arc::new(HashRing::new(&candidates));
        let recorder = RecordingPolicy::round_robin();
        let descriptor = make_descriptor(Some("m1"), None, None, None);

        let _ = apply_policy(&candidates, &recorder, &descriptor, Some(ring.clone()))
            .await
            .unwrap();
        let calls = recorder.calls();
        assert_eq!(calls.len(), 1);
        let received = calls[0].hash_ring.as_ref().expect("hash_ring forwarded");
        assert!(Arc::ptr_eq(received, &ring));
    }

    #[tokio::test]
    async fn test_no_hash_ring_for_model_falls_back_gracefully() {
        let candidates = two_workers();
        let recorder = RecordingPolicy::round_robin();
        let descriptor = make_descriptor(Some("m_no_ring"), None, None, None);

        let chosen = apply_policy(&candidates, &recorder, &descriptor, None)
            .await
            .unwrap();
        let calls = recorder.calls();
        assert_eq!(calls.len(), 1);
        assert!(calls[0].hash_ring.is_none());
        assert!(candidates.iter().any(|w| Arc::ptr_eq(w, &chosen.worker)));
    }

    #[tokio::test]
    async fn test_request_text_passes_through() {
        let candidates = two_workers();
        let recorder = RecordingPolicy::round_robin();
        let descriptor = make_descriptor(Some("m"), Some("hello"), None, None);

        let _ = apply_policy(&candidates, &recorder, &descriptor, None).await;
        let calls = recorder.calls();
        assert_eq!(calls[0].request_text.as_deref(), Some("hello"));
    }

    #[tokio::test]
    async fn test_tokens_pass_through() {
        let candidates = two_workers();
        let recorder = RecordingPolicy::round_robin();
        let tokens = [1u32, 2, 3];
        let descriptor = make_descriptor(Some("m"), None, Some(&tokens), None);

        let _ = apply_policy(&candidates, &recorder, &descriptor, None).await;
        let calls = recorder.calls();
        assert_eq!(calls[0].tokens.as_deref(), Some(&tokens[..]));
    }

    #[tokio::test]
    async fn test_headers_pass_through() {
        let candidates = two_workers();
        let recorder = RecordingPolicy::round_robin();
        let mut hm = HeaderMap::new();
        hm.insert("x-trace", "abc".parse().unwrap());
        let descriptor = make_descriptor(Some("m"), None, None, Some(&hm));

        let _ = apply_policy(&candidates, &recorder, &descriptor, None).await;
        let calls = recorder.calls();
        let received = calls[0].headers.as_ref().expect("headers passed through");
        assert_eq!(received.get("x-trace"), Some(&"abc".parse().unwrap()));
    }

    #[tokio::test]
    async fn test_policy_returns_none_yields_typed_error() {
        let candidates = two_workers();
        let descriptor = make_descriptor(Some("m"), None, None, None);

        let err = apply_policy(&candidates, &AlwaysNonePolicy, &descriptor, None)
            .await
            .unwrap_err();
        assert_eq!(err, PlacementError::PolicyReturnedNone);
    }

    #[tokio::test]
    async fn test_empty_candidates_does_not_call_policy() {
        let candidates: Vec<Arc<dyn Worker>> = Vec::new();
        let recorder = RecordingPolicy::round_robin();
        let descriptor = make_descriptor(Some("m"), None, None, None);

        let err = apply_policy(&candidates, &recorder, &descriptor, None)
            .await
            .unwrap_err();
        assert_eq!(recorder.call_count(), 0);
        assert_eq!(err, PlacementError::NoAvailableWorkers);
    }

    #[test]
    fn test_pd_needs_request_text_aggregated_from_policies() {
        use super::super::traits::PolicySource;

        let yes: Arc<dyn LoadBalancingPolicy> = Arc::new(StaticNeedsTextPolicy::new("yes", true));
        let no: Arc<dyn LoadBalancingPolicy> = Arc::new(StaticNeedsTextPolicy::new("no", false));

        let none_needs = MockPolicySource::new()
            .with_prefill(no.clone())
            .with_decode(no.clone());
        assert!(!none_needs.pd_needs_request_text());

        let prefill_needs = MockPolicySource::new()
            .with_prefill(yes.clone())
            .with_decode(no.clone());
        assert!(prefill_needs.pd_needs_request_text());

        let decode_needs = MockPolicySource::new().with_prefill(no).with_decode(yes);
        assert!(decode_needs.pd_needs_request_text());
    }

    #[tokio::test]
    async fn test_returned_worker_belongs_to_candidate_set() {
        let candidates = two_workers();
        let candidate_urls: Vec<String> = candidates.iter().map(|w| w.url().to_string()).collect();
        let descriptor = make_descriptor(Some("m"), None, None, None);
        let policy = RandomPolicy::new();

        for _ in 0..32 {
            let chosen = apply_policy(&candidates, &policy, &descriptor, None)
                .await
                .unwrap();
            assert!(candidate_urls.iter().any(|u| u == chosen.worker.url()));
        }
    }
}

mod c_regular_planning {
    use std::sync::Arc;

    use super::super::planner::DefaultPlanner;
    use super::super::test_support::*;
    use super::super::traits::{PdPlanner, PolicySource, WorkerSource};
    use super::super::types::{PlacementError, PlacementPlan, Protocol, RequestDescriptor};
    use crate::policies::{LoadBalancingPolicy, PrefixHashConfig, PrefixHashPolicy};

    fn make_planner(src: MockWorkerSource, policies: MockPolicySource) -> DefaultPlanner {
        DefaultPlanner::new(
            Arc::new(src) as Arc<dyn WorkerSource>,
            Arc::new(policies) as Arc<dyn PolicySource>,
        )
    }

    #[tokio::test]
    async fn test_single_worker_for_specified_model() {
        let src = MockWorkerSource::new().add_worker(make_regular_http("http://m1-w:8000", "m1"));
        let planner = make_planner(src, MockPolicySource::new());

        let plan = planner
            .plan(&make_descriptor(Some("m1"), None, None, None))
            .await
            .unwrap();

        match plan {
            PlacementPlan::Single { worker, .. } => {
                assert_eq!(worker.url(), "http://m1-w:8000");
            }
            other => panic!("expected Single, got {:?}", other),
        }
    }

    #[tokio::test]
    async fn test_model_id_none_falls_back_to_default_policy() {
        let src = MockWorkerSource::new().add_worker(make_regular_http("http://w:8000", "m"));
        let planner = make_planner(src, MockPolicySource::new());

        let plan = planner
            .plan(&make_descriptor(None, None, None, None))
            .await
            .unwrap();

        match plan {
            PlacementPlan::Single { worker, .. } => assert_eq!(worker.url(), "http://w:8000"),
            other => panic!("expected Single, got {:?}", other),
        }
    }

    #[tokio::test]
    async fn test_model_not_found_returns_typed_error() {
        let src =
            MockWorkerSource::new().add_worker(make_regular_http("http://w:8000", "m_present"));
        let planner = make_planner(src, MockPolicySource::new());

        let err = planner
            .plan(&make_descriptor(Some("m_missing"), None, None, None))
            .await
            .unwrap_err();

        assert_eq!(
            err,
            PlacementError::ModelNotFound {
                model_id: "m_missing".to_string()
            }
        );
    }

    #[tokio::test]
    async fn test_cross_model_isolation_100_iterations() {
        let src = MockWorkerSource::new()
            .add_worker(make_regular_http("http://m1-a:8000", "m1"))
            .add_worker(make_regular_http("http://m1-b:8000", "m1"))
            .add_worker(make_regular_http("http://m2-a:8000", "m2"))
            .add_worker(make_regular_http("http://m2-b:8000", "m2"));
        let planner = make_planner(src, MockPolicySource::new());

        for _ in 0..100 {
            let plan = planner
                .plan(&make_descriptor(Some("m1"), None, None, None))
                .await
                .unwrap();
            match plan {
                PlacementPlan::Single { worker, .. } => {
                    assert_eq!(worker.model_id(), "m1", "leaked m2 worker into m1 routing");
                }
                other => panic!("expected Single, got {:?}", other),
            }
        }
    }

    #[tokio::test]
    async fn test_hash_ring_called_with_real_model_id() {
        let workers = vec![
            make_regular_http("http://w1:8000", "m1"),
            make_regular_http("http://w2:8000", "m1"),
        ];
        let ring = Arc::new(crate::core::HashRing::new(&workers));
        let src = MockWorkerSource::new()
            .add_worker(workers[0].clone())
            .add_worker(workers[1].clone())
            .with_hash_ring("m1", ring);
        let call_log = src.hash_ring_calls.clone();

        let policies = MockPolicySource::new()
            .with_regular(Arc::new(PrefixHashPolicy::new(PrefixHashConfig::default())));
        let planner = make_planner(src, policies);

        let _ = planner
            .plan(&RequestDescriptor {
                model_id: Some("m1"),
                protocol: None,
                text: None,
                tokens: Some(&[1u32, 2, 3]),
                headers: None,
                stream: false,
                ..Default::default()
            })
            .await
            .unwrap();

        let calls = call_log.lock().unwrap().clone();
        assert!(
            calls.iter().any(|c| c == "m1"),
            "hash_ring not queried with real model_id; calls={:?}",
            calls
        );
        assert!(
            calls.iter().all(|c| c != crate::core::UNKNOWN_MODEL_ID),
            "hash_ring queried with UNKNOWN_MODEL_ID; calls={:?}",
            calls
        );
    }

    #[tokio::test]
    async fn test_single_charges_the_prompt_only_when_streaming() {
        let src = MockWorkerSource::new().add_worker(make_regular_http("http://m1-w:8000", "m1"));
        let planner = make_planner(src, MockPolicySource::new());
        let tokens = [1u32, 2, 3];
        for (stream, charged) in [(true, 3), (false, 0)] {
            let descriptor = RequestDescriptor {
                stream,
                ..make_descriptor(Some("m1"), None, Some(&tokens), None)
            };
            match planner.plan(&descriptor).await.unwrap() {
                PlacementPlan::Single { prefill_tokens, .. } => {
                    assert_eq!(prefill_tokens, charged, "stream={stream}");
                }
                other => panic!("expected Single, got {:?}", other),
            }
        }
    }

    #[tokio::test]
    async fn test_grpc_single_worker_excludes_http() {
        let src = MockWorkerSource::new()
            .add_worker(make_regular_http("http://h:8000", "m"))
            .add_worker(make_regular_grpc("http://g:8000", "m"));
        let planner = make_planner(src, MockPolicySource::new());

        let plan = planner
            .plan(&RequestDescriptor {
                model_id: Some("m"),
                protocol: Some(Protocol::Grpc),
                text: None,
                tokens: None,
                headers: None,
                stream: false,
                ..Default::default()
            })
            .await
            .unwrap();

        match plan {
            PlacementPlan::Single { worker, .. } => assert_eq!(worker.url(), "http://g:8000"),
            other => panic!("expected gRPC Single, got {:?}", other),
        }
    }

    #[tokio::test]
    async fn test_grpc_model_id_none_falls_back_to_default() {
        let src = MockWorkerSource::new().add_worker(make_regular_grpc("http://g:8000", "m"));
        let planner = make_planner(src, MockPolicySource::new());

        let plan = planner
            .plan(&RequestDescriptor {
                model_id: None,
                protocol: Some(Protocol::Grpc),
                text: None,
                tokens: None,
                headers: None,
                stream: false,
                ..Default::default()
            })
            .await
            .unwrap();

        match plan {
            PlacementPlan::Single { worker, .. } => assert_eq!(worker.url(), "http://g:8000"),
            other => panic!("expected Single, got {:?}", other),
        }
    }

    #[tokio::test]
    async fn test_all_unhealthy_returns_no_available_workers() {
        let w1 = make_regular_http("http://w1:8000", "m");
        let w2 = make_regular_http("http://w2:8000", "m");
        w1.set_healthy(false);
        w2.set_healthy(false);
        let src = MockWorkerSource::new().add_worker(w1).add_worker(w2);
        let planner = make_planner(src, MockPolicySource::new());

        let err = planner
            .plan(&make_descriptor(Some("m"), None, None, None))
            .await
            .unwrap_err();
        assert_eq!(err, PlacementError::NoAvailableWorkers);
    }

    #[tokio::test]
    async fn test_empty_registry_model_id_none_returns_no_workers() {
        let src = MockWorkerSource::new();
        let planner = make_planner(src, MockPolicySource::new());

        let err = planner
            .plan(&make_descriptor(None, None, None, None))
            .await
            .unwrap_err();
        assert_eq!(err, PlacementError::NoWorkers);
    }

    #[tokio::test]
    async fn test_pd_mode_all_unhealthy_returns_no_available_workers() {
        let p = make_prefill_http("http://p:8000", "m", Some(8998));
        let d = make_decode_http("http://d:8000", "m");
        p.set_healthy(false);
        d.set_healthy(false);
        let src = MockWorkerSource::new().add_worker(p).add_worker(d);
        let planner = make_planner(src, MockPolicySource::new());

        let err = planner
            .plan(&make_descriptor(None, None, None, None))
            .await
            .unwrap_err();
        assert_eq!(err, PlacementError::NoAvailableWorkers);
    }

    #[tokio::test]
    async fn test_policy_returned_none_propagates() {
        let src = MockWorkerSource::new().add_worker(make_regular_http("http://w:8000", "m"));
        let policies = MockPolicySource::new()
            .with_regular(Arc::new(AlwaysNonePolicy) as Arc<dyn LoadBalancingPolicy>);
        let planner = make_planner(src, policies);

        let err = planner
            .plan(&make_descriptor(Some("m"), None, None, None))
            .await
            .unwrap_err();
        assert_eq!(err, PlacementError::PolicyReturnedNone);
    }
}

mod d_pd_planning {
    use std::sync::Arc;

    use http::HeaderMap;

    use super::super::planner::{idx2idx, DefaultPlanner, Idx2Idx};
    use super::super::test_support::*;
    use super::super::traits::{PdPlanner, PolicySource, WorkerSource};
    use super::super::types::{PlacementError, PlacementPlan, Protocol, RequestDescriptor};
    use crate::core::{ConnectionMode, DPAwareWorkerBuilder, RuntimeType, Worker, WorkerType};
    use crate::policies::{LoadBalancingPolicy, RandomPolicy, RoundRobinPolicy};

    fn make_planner(src: MockWorkerSource, policies: MockPolicySource) -> DefaultPlanner {
        DefaultPlanner::new(
            Arc::new(src) as Arc<dyn WorkerSource>,
            Arc::new(policies) as Arc<dyn PolicySource>,
        )
    }

    fn one_p_one_d_http(model: &str) -> MockWorkerSource {
        MockWorkerSource::new()
            .add_worker(make_prefill_http(
                &format!("http://{}-p:8000", model),
                model,
                Some(8998),
            ))
            .add_worker(make_decode_http(&format!("http://{}-d:8000", model), model))
    }

    fn one_p_one_d_grpc(model: &str) -> MockWorkerSource {
        MockWorkerSource::new()
            .add_worker(make_prefill_grpc(
                &format!("http://{}-p:8000", model),
                model,
                Some(8998),
            ))
            .add_worker(make_decode_grpc(&format!("http://{}-d:8000", model), model))
    }

    fn dp_worker(base_url: &str, dp_rank: usize, worker_type: WorkerType) -> Arc<dyn Worker> {
        let builder = DPAwareWorkerBuilder::new_with_type(base_url, dp_rank, 2, worker_type);
        Arc::new(builder.model_id("m").build())
    }

    fn prefill_url(plan: PlacementPlan) -> String {
        match plan {
            PlacementPlan::Pair { prefill, .. } => prefill.url().to_string(),
            other => panic!("expected Pair, got {:?}", other),
        }
    }

    fn prefill() -> WorkerType {
        WorkerType::Prefill {
            bootstrap_port: None,
        }
    }

    /// Picks the least-loaded worker.
    #[derive(Debug)]
    struct LeastLoad;
    #[async_trait::async_trait]
    impl LoadBalancingPolicy for LeastLoad {
        async fn select_with_decision(
            &self,
            workers: &[Arc<dyn Worker>],
            _info: &crate::policies::SelectWorkerInfo<'_>,
        ) -> (Option<usize>, crate::policies::RouteDecision) {
            let i = (0..workers.len()).min_by_key(|&i| workers[i].load());
            (i, crate::policies::RouteDecision::branch("least"))
        }
        fn name(&self) -> &'static str {
            "least_load_test"
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    /// Picks the worker with the fewest prompt tokens in flight, as
    /// `dp_sticky`'s prefill placement (`DpStickyPlacement`) weighs them.
    #[derive(Debug)]
    struct LeastPrefillTokens;
    #[async_trait::async_trait]
    impl LoadBalancingPolicy for LeastPrefillTokens {
        async fn select_with_decision(
            &self,
            workers: &[Arc<dyn Worker>],
            _info: &crate::policies::SelectWorkerInfo<'_>,
        ) -> (Option<usize>, crate::policies::RouteDecision) {
            let i = (0..workers.len()).min_by_key(|&i| workers[i].prefill_tokens());
            (i, crate::policies::RouteDecision::branch("least_tokens"))
        }
        fn name(&self) -> &'static str {
            "least_prefill_tokens_test"
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    /// Yields once, as a session table's lock does under a burst of new
    /// sessions, then picks the worker its field names (none: no worker).
    #[derive(Debug)]
    struct Yielding(Option<usize>);
    #[async_trait::async_trait]
    impl LoadBalancingPolicy for Yielding {
        async fn select_with_decision(
            &self,
            _workers: &[Arc<dyn Worker>],
            _info: &crate::policies::SelectWorkerInfo<'_>,
        ) -> (Option<usize>, crate::policies::RouteDecision) {
            tokio::task::yield_now().await;
            (self.0, crate::policies::RouteDecision::branch("yielding"))
        }
        fn name(&self) -> &'static str {
            "yielding_test"
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    /// A planner over `workers`, with `prefill` and `decode` as the pools' policies.
    fn burst_planner(
        workers: &[Arc<dyn Worker>],
        prefill: impl LoadBalancingPolicy + 'static,
        decode: impl LoadBalancingPolicy + 'static,
    ) -> DefaultPlanner {
        let source = workers
            .iter()
            .fold(MockWorkerSource::new(), |source, worker| {
                source.add_worker(worker.clone())
            });
        let policies = MockPolicySource::new()
            .with_prefill(Arc::new(prefill))
            .with_decode(Arc::new(decode));
        make_planner(source, policies)
    }

    /// Plans `n` pairs at once and reserves each as the routers do once `plan()`
    /// returns: both workers, the prefill with the plan's prompt tokens.
    async fn plan_burst(
        planner: &DefaultPlanner,
        descriptor: &RequestDescriptor<'_>,
        n: usize,
    ) -> Vec<Result<[crate::core::WorkerLoadGuard; 2], PlacementError>> {
        futures::future::join_all((0..n).map(|_| async {
            match planner.plan(descriptor).await? {
                PlacementPlan::Pair {
                    prefill,
                    decode,
                    prefill_tokens,
                    ..
                } => Ok([
                    crate::core::WorkerLoadGuard::new(prefill, None)
                        .with_prefill_tokens(prefill_tokens),
                    crate::core::WorkerLoadGuard::new(decode, None),
                ]),
                other => panic!("expected Pair, got {other:?}"),
            }
        }))
        .await
    }

    /// Prefill selected first: a burst of pairs spreads over the prefill pool by the
    /// prompt tokens in flight, though the decode policy yields before each pair is
    /// reserved. The selected prefill is charged, tokens included, meanwhile.
    #[tokio::test(flavor = "current_thread")]
    async fn a_burst_of_pairs_spreads_over_the_least_loaded_prefills() {
        let prefills: Vec<Arc<dyn Worker>> = (0..4)
            .map(|i| dp_worker(&format!("http://p{i}"), 0, prefill()))
            .collect();
        let decode = dp_worker("http://d", 0, WorkerType::Decode);
        let workers: Vec<_> = prefills.iter().cloned().chain([decode]).collect();
        let planner = burst_planner(&workers, LeastPrefillTokens, Yielding(Some(0)));
        let prompt = vec![1u32; 100];
        let descriptor = make_descriptor(Some("m"), None, Some(&prompt), None);
        let reserved = plan_burst(&planner, &descriptor, 8).await;
        let charged: Vec<(usize, usize)> = prefills
            .iter()
            .map(|p| (p.load(), p.prefill_tokens()))
            .collect();
        assert_eq!(charged, vec![(2, 200); 4], "8 pairs over 4 prefills");
        drop(reserved);
        assert!(prefills
            .iter()
            .all(|p| p.load() == 0 && p.prefill_tokens() == 0));
    }

    /// Decode selected first (idx2idx): a burst of pairs spreads over the decode pool,
    /// though the prefill policy yields before each pair is reserved.
    #[tokio::test(flavor = "current_thread")]
    async fn a_decode_first_burst_spreads_over_the_least_loaded_decodes() {
        let worker = |base: &str, rank, worker_type| -> Arc<dyn Worker> {
            let builder = DPAwareWorkerBuilder::new_with_type(base, rank, 4, worker_type);
            Arc::new(builder.model_id("m").build())
        };
        let decodes: Vec<_> = (0..4)
            .map(|rank| worker("http://d", rank, WorkerType::Decode))
            .collect();
        let prefills = (0..4).map(|rank| worker("http://p", rank, prefill()));
        let workers: Vec<_> = decodes.iter().cloned().chain(prefills).collect();
        let planner =
            burst_planner(&workers, Yielding(Some(0)), LeastLoad).with_prefill_on_decode_rank(true);
        let descriptor = make_descriptor(Some("m"), None, None, None);
        let reserved = plan_burst(&planner, &descriptor, 8).await;
        let loads: Vec<usize> = decodes.iter().map(|d| d.load()).collect();
        assert_eq!(loads, vec![2, 2, 2, 2], "8 pairs over 4 decodes");
        drop(reserved);
        assert!(decodes.iter().all(|d| d.load() == 0));
    }

    /// Decode selected first under `least_load`: the decode is charged the prompt's
    /// tokens while the prefill policy yields, as it is once the pair is reserved, so a
    /// burst fills the decode ranks up by tokens instead of all going to the rank that
    /// held the fewest when it began.
    #[tokio::test(flavor = "current_thread")]
    async fn a_decode_first_burst_under_least_load_counts_its_prompt_tokens() {
        let worker = |base: &str, rank, worker_type| -> Arc<dyn Worker> {
            let builder = DPAwareWorkerBuilder::new_with_type(base, rank, 4, worker_type);
            Arc::new(builder.model_id("m").build())
        };
        let decodes: Vec<_> = (0..4)
            .map(|rank| worker("http://d", rank, WorkerType::Decode))
            .collect();
        let prefills = (0..4).map(|rank| worker("http://p", rank, prefill()));
        let workers: Vec<_> = decodes.iter().cloned().chain(prefills).collect();
        // Rank r already holds r prompts: the ranks are further apart than the 512
        // tokens a request counts for, times the burst.
        let prompt = vec![1u32; 10_000];
        let held: Vec<_> = decodes
            .iter()
            .enumerate()
            .skip(1)
            .map(|(rank, decode)| {
                crate::core::WorkerLoadGuard::new(decode.clone(), None)
                    .with_decode_tokens(Some(rank * prompt.len()))
            })
            .collect();
        let before: Vec<usize> = decodes.iter().map(|d| d.load()).collect();
        let least_load = crate::policies::LeastLoadPolicy::new(512);
        let planner = burst_planner(&workers, Yielding(Some(0)), least_load)
            .with_prefill_on_decode_rank(true);
        let descriptor = make_descriptor(Some("m"), None, Some(&prompt), None);
        let reserved = plan_burst(&planner, &descriptor, 8).await;
        let placed: Vec<usize> = decodes
            .iter()
            .zip(&before)
            .map(|(decode, before)| decode.load() - before)
            .collect();
        assert_eq!(
            placed,
            vec![3, 2, 2, 1],
            "8 pairs fill 4 decodes up by tokens"
        );
        drop(reserved);
        drop(held);
        assert!(decodes
            .iter()
            .all(|d| d.load() == 0 && d.decode_kv_tokens() == 0));
    }

    /// A pair whose decode is not found leaves no charge behind on its prefill.
    #[tokio::test(flavor = "current_thread")]
    async fn a_pair_without_a_decode_releases_its_prefill_charge() {
        let prefills: Vec<Arc<dyn Worker>> = (0..2)
            .map(|i| dp_worker(&format!("http://p{i}"), 0, prefill()))
            .collect();
        let decode = dp_worker("http://d", 0, WorkerType::Decode);
        let workers: Vec<_> = prefills.iter().cloned().chain([decode]).collect();
        let planner = burst_planner(&workers, LeastPrefillTokens, Yielding(None));
        let prompt = vec![1u32; 100];
        let descriptor = make_descriptor(Some("m"), None, Some(&prompt), None);
        let planned = plan_burst(&planner, &descriptor, 4).await;
        assert!(planned
            .iter()
            .all(|p| matches!(p, Err(PlacementError::PolicyReturnedNone))));
        assert!(prefills
            .iter()
            .all(|p| p.load() == 0 && p.prefill_tokens() == 0));
    }

    /// A request its policy counted on a worker, until its lease drops.
    #[derive(Debug)]
    struct Counted {
        worker: Arc<dyn Worker>,
        tokens: usize,
    }
    impl crate::policies::RouteTracker for Counted {
        fn prefill_complete(&self, _request: u64) {}
        fn released(&self, _request: u64) {
            self.worker.release_prefill_tokens(self.tokens);
            self.worker.decrement_load();
        }
    }

    /// Picks the first worker and counts the request on it at once, its load and its
    /// prompt tokens, as a policy that keeps its own record does
    /// (`RouteLease::counting_load`).
    #[derive(Debug)]
    struct Counting;
    #[async_trait::async_trait]
    impl LoadBalancingPolicy for Counting {
        async fn select_with_decision(
            &self,
            _workers: &[Arc<dyn Worker>],
            _info: &crate::policies::SelectWorkerInfo<'_>,
        ) -> (Option<usize>, crate::policies::RouteDecision) {
            (Some(0), crate::policies::RouteDecision::branch("counting"))
        }
        async fn select_tracked(
            &self,
            workers: &[Arc<dyn Worker>],
            info: &crate::policies::SelectWorkerInfo<'_>,
        ) -> (
            Option<usize>,
            crate::policies::RouteDecision,
            Option<crate::policies::RouteLease>,
        ) {
            let worker = workers[0].clone();
            let tokens = info.tokens.map_or(0, <[u32]>::len);
            worker.increment_load();
            worker.charge_prefill_tokens(tokens);
            let counted = Arc::new(Counted { worker, tokens });
            let lease = crate::policies::RouteLease::new(counted, 0).counting_load();
            let decision = crate::policies::RouteDecision::branch("counting");
            (Some(0), decision, Some(lease))
        }
        fn name(&self) -> &'static str {
            "counting_test"
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    /// Picks the first worker, and notes what its first field is charged meanwhile:
    /// its load and its prefill tokens.
    #[derive(Debug)]
    struct Observing(Arc<dyn Worker>, Arc<std::sync::Mutex<Vec<(usize, usize)>>>);
    #[async_trait::async_trait]
    impl LoadBalancingPolicy for Observing {
        async fn select_with_decision(
            &self,
            _workers: &[Arc<dyn Worker>],
            _info: &crate::policies::SelectWorkerInfo<'_>,
        ) -> (Option<usize>, crate::policies::RouteDecision) {
            let charged = (self.0.load(), self.0.prefill_tokens());
            self.1.lock().unwrap().push(charged);
            (Some(0), crate::policies::RouteDecision::branch("observing"))
        }
        fn name(&self) -> &'static str {
            "observing_test"
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    /// A prefill whose policy counted the request on it at its selection is not
    /// charged again while the decode is selected; one whose policy did not is.
    #[tokio::test(flavor = "current_thread")]
    async fn a_prefill_its_policy_counted_is_charged_once_while_the_decode_is_selected() {
        let prompt = vec![1u32; 100];
        let descriptor = make_descriptor(Some("m"), None, Some(&prompt), None);
        let pair = || {
            let prefill = dp_worker("http://p", 0, prefill());
            let decode = dp_worker("http://d", 0, WorkerType::Decode);
            let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
            let observing = Observing(prefill.clone(), seen.clone());
            (prefill.clone(), [prefill, decode], observing, seen)
        };

        let (prefill, workers, observing, seen) = pair();
        let planner = burst_planner(&workers, Counting, observing);
        let (plan, lease) = planner.plan_tracked(&descriptor).await.unwrap();
        assert_eq!(*seen.lock().unwrap(), [(1, 100)]);
        // The policy counts the request until its lease drops.
        assert!(lease.as_ref().is_some_and(|lease| lease.counts_load()));
        assert_eq!((prefill.load(), prefill.prefill_tokens()), (1, 100));
        drop((plan, lease));
        assert_eq!((prefill.load(), prefill.prefill_tokens()), (0, 0));

        let (prefill, workers, observing, seen) = pair();
        let planner = burst_planner(&workers, LeastPrefillTokens, observing);
        let (_plan, lease) = planner.plan_tracked(&descriptor).await.unwrap();
        assert!(lease.is_none());
        assert_eq!(*seen.lock().unwrap(), [(1, 100)]);
        assert_eq!((prefill.load(), prefill.prefill_tokens()), (0, 0));
    }

    #[test]
    fn test_idx2idx_moves_keeps_or_reports_a_dp_size_mismatch() {
        let decode = |rank| dp_worker("http://d", rank, WorkerType::Decode);
        let prefill_rank_0 = dp_worker("http://p", 0, prefill());
        let move_to = |decode: Arc<dyn Worker>| idx2idx(prefill_rank_0.as_ref(), decode.as_ref());
        assert_eq!(move_to(decode(1)), Idx2Idx::Move(1));
        assert_eq!(move_to(decode(0)), Idx2Idx::Keep);
        let wider = DPAwareWorkerBuilder::new_with_type("http://d", 3, 4, WorkerType::Decode);
        let wider: Arc<dyn Worker> = Arc::new(wider.model_id("m").build());
        assert_eq!(move_to(wider), Idx2Idx::OutOfRange { rank: 3, size: 2 });
        let at_size = DPAwareWorkerBuilder::new_with_type("http://d", 2, 4, WorkerType::Decode);
        let at_size: Arc<dyn Worker> = Arc::new(at_size.model_id("m").build());
        assert_eq!(move_to(at_size), Idx2Idx::OutOfRange { rank: 2, size: 2 });
        let no_dp = make_prefill_http("http://q:8000", "m", None);
        assert_eq!(idx2idx(no_dp.as_ref(), decode(1).as_ref()), Idx2Idx::Keep);
    }

    #[tokio::test]
    async fn test_idx2idx_selects_decode_first_and_prefill_on_its_rank() {
        let workers = [
            dp_worker("http://p", 0, prefill()),
            dp_worker("http://p", 1, prefill()),
            dp_worker("http://d", 1, WorkerType::Decode),
        ];
        let source = workers
            .iter()
            .fold(MockWorkerSource::new(), |source, worker| {
                source.add_worker(worker.clone())
            });
        let planner =
            make_planner(source, MockPolicySource::new()).with_prefill_on_decode_rank(true);
        let descriptor = make_descriptor(Some("m"), None, None, None);

        for _ in 0..4 {
            let plan = planner.plan(&descriptor).await.unwrap();
            assert_eq!(prefill_url(plan), "http://p@1");
        }
        // Without a healthy prefill on the decode's rank, any prefill is a candidate.
        workers[1].set_healthy(false);
        let plan = planner.plan(&descriptor).await.unwrap();
        assert_eq!(prefill_url(plan), "http://p@0");
    }

    /// Prefill instances p1 and p2 and decode instance d, each on DP ranks 0 and 1, planned
    /// decode first with `prefill_policy`.
    struct Idx2IdxCluster {
        planner: DefaultPlanner,
        prefills: [Arc<dyn Worker>; 4],
        decodes: [Arc<dyn Worker>; 2],
    }

    const ALL: &[usize] = &[0, 1, 2, 3];

    impl Idx2IdxCluster {
        fn new(prefill_policy: Arc<dyn LoadBalancingPolicy>) -> Self {
            let prefills = [("p1", 0), ("p1", 1), ("p2", 0), ("p2", 1)]
                .map(|(host, rank)| dp_worker(&format!("http://{host}"), rank, prefill()));
            let decodes = [0, 1].map(|rank| dp_worker("http://d", rank, WorkerType::Decode));
            let source = prefills
                .iter()
                .chain(&decodes)
                .fold(MockWorkerSource::new(), |source, worker| {
                    source.add_worker(worker.clone())
                });
            let policies = MockPolicySource::new().with_prefill(prefill_policy);
            let planner = make_planner(source, policies).with_prefill_on_decode_rank(true);
            Self {
                planner,
                prefills,
                decodes,
            }
        }

        /// The prefill planned for `text` with only decode rank `decode_rank` and the
        /// prefills at `healthy` available.
        async fn place(
            &self,
            text: &str,
            headers: Option<&HeaderMap>,
            decode_rank: usize,
            healthy: &[usize],
        ) -> Arc<dyn Worker> {
            for (rank, decode) in self.decodes.iter().enumerate() {
                decode.set_healthy(rank == decode_rank);
            }
            for (idx, prefill) in self.prefills.iter().enumerate() {
                prefill.set_healthy(healthy.contains(&idx));
            }
            let descriptor = make_descriptor(Some("m"), Some(text), None, headers);
            match self.planner.plan(&descriptor).await.unwrap() {
                PlacementPlan::Pair { prefill, .. } => prefill,
                other => panic!("expected Pair, got {:?}", other),
            }
        }
    }

    fn cache_aware_idx2idx() -> Idx2IdxCluster {
        let cache_aware = Arc::new(crate::policies::CacheAwarePolicy::new());
        let cluster = Idx2IdxCluster::new(cache_aware.clone());
        cache_aware.init_workers(&cluster.prefills);
        cluster
    }

    /// `cache_aware` keeps a tenant on another rank: turn 2 returns to the prefill that
    /// holds its prefix although the decode moved in between and the holder has load.
    #[tokio::test]
    async fn test_idx2idx_cache_aware_keeps_other_rank_tenants() {
        let text = "a session's growing conversation ".repeat(64);
        let cluster = cache_aware_idx2idx();

        let turn1 = cluster.place(&text, None, 0, &[2]).await;
        assert_eq!(turn1.url(), "http://p2@0");
        cluster.prefills[2].increment_load();
        cluster.place(&text, None, 1, ALL).await;
        let turn2 = cluster.place(&text, None, 0, ALL).await;
        assert_eq!(turn2.url(), "http://p2@0");
    }

    /// A prefix another rank's worker placed first is credited to the candidate sharing it,
    /// rather than relocated by load.
    #[tokio::test]
    async fn test_idx2idx_cache_aware_credits_the_candidate_sharing_a_prefix() {
        let system = "a shared system prompt ".repeat(32);
        let ask = |question: &str| format!("{system}{question}");
        let cluster = cache_aware_idx2idx();

        // p1@1 places the shared prefix first, then p2@0 holds it too.
        cluster.place(&ask("question a"), None, 1, &[1]).await;
        cluster.place(&ask("question c"), None, 0, &[2]).await;
        cluster.prefills[2].increment_load();
        let shared = cluster.place(&ask("question b"), None, 0, ALL).await;
        assert_eq!(shared.url(), "http://p2@0");
    }

    /// Round-robin on both pools still reaches every prefill: each rank's prefill
    /// candidates keep their own position instead of moving in step with the decode's.
    #[tokio::test]
    async fn test_idx2idx_round_robin_reaches_every_prefill() {
        let cluster = Idx2IdxCluster::new(Arc::new(RoundRobinPolicy::new()));
        let descriptor = make_descriptor(Some("m"), None, None, None);

        let mut placed = std::collections::HashMap::new();
        for _ in 0..8 {
            let url = prefill_url(cluster.planner.plan(&descriptor).await.unwrap());
            *placed.entry(url).or_insert(0) += 1;
        }
        assert_eq!(placed.len(), 4, "{placed:?}");
        assert!(placed.values().all(|&requests| requests == 2), "{placed:?}");
    }

    /// A session pinned to a prefill off the decode's rank is rebound by the planner.
    #[tokio::test]
    async fn test_idx2idx_dp_sticky_rebinds_to_the_decode_rank() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let dp_sticky = Arc::new(crate::policies::SessionAffinityPolicy::dp_sticky());
        let cluster = Idx2IdxCluster::new(dp_sticky.clone());
        let mut headers = HeaderMap::new();
        headers.insert("x-session-id", http::HeaderValue::from_static("session-1"));

        for (decode_rank, pinned) in [(0, "http://p1@0"), (1, "http://p1@1")] {
            let prefill = cluster
                .place("", Some(&headers), decode_rank, &[0, 1])
                .await;
            assert_eq!(prefill.url(), pinned);
            dp_sticky.on_dispatch("prefill", Some(&headers), &prefill);
        }
        let changes: Vec<_> = handle
            .render()
            .lines()
            .filter(|line| line.starts_with("mesh_session_worker_change_total{"))
            .map(str::to_owned)
            .collect();
        assert_eq!(
            changes,
            [r#"mesh_session_worker_change_total{pool="prefill",reason="rebind"} 1"#]
        );
    }

    /// Under idx2idx, decode is selected first and is the bound worker: a failure on it
    /// moves the session's decode, and the prefill follows to the new rank.
    #[tokio::test]
    async fn test_idx2idx_decode_failure_moves_the_prefill_with_it() {
        let decode_policy = Arc::new(crate::policies::SessionAffinityPolicy::dp_sticky());
        let source = [
            dp_worker("http://p", 0, prefill()),
            dp_worker("http://p", 1, prefill()),
            dp_worker("http://d", 0, WorkerType::Decode),
            dp_worker("http://d", 1, WorkerType::Decode),
        ]
        .into_iter()
        .fold(MockWorkerSource::new(), MockWorkerSource::add_worker);
        let policies = MockPolicySource::new()
            .with_prefill(Arc::new(crate::policies::SessionAffinityPolicy::dp_sticky()))
            .with_decode(decode_policy.clone());
        let planner = make_planner(source, policies).with_prefill_on_decode_rank(true);
        let mut headers = HeaderMap::new();
        headers.insert("x-session-id", http::HeaderValue::from_static("session-1"));
        let descriptor = make_descriptor(Some("m"), None, None, Some(&headers));
        let PlacementPlan::Pair { decode, .. } = planner.plan(&descriptor).await.unwrap() else {
            panic!("expected Pair");
        };
        assert_eq!(decode.url(), "http://d@0");
        decode_policy.on_dispatch_failed(Some(&headers), &decode);
        let PlacementPlan::Pair {
            prefill, decode, ..
        } = planner.plan(&descriptor).await.unwrap()
        else {
            panic!("expected Pair");
        };
        assert_eq!((prefill.url(), decode.url()), ("http://p@1", "http://d@1"));
    }

    #[tokio::test]
    async fn test_pair_charges_the_prefill_worker_whether_or_not_streaming() {
        let planner = make_planner(one_p_one_d_http("m"), MockPolicySource::new());
        let tokens = [1u32, 2, 3, 4];
        for stream in [true, false] {
            let descriptor = RequestDescriptor {
                stream,
                ..make_descriptor(Some("m"), None, Some(&tokens), None)
            };
            match planner.plan(&descriptor).await.unwrap() {
                PlacementPlan::Pair { prefill_tokens, .. } => {
                    assert_eq!(prefill_tokens, 4, "stream={stream}");
                }
                other => panic!("expected Pair, got {:?}", other),
            }
        }
    }

    #[tokio::test]
    async fn test_http_1p1d_pair() {
        let planner = make_planner(one_p_one_d_http("m"), MockPolicySource::new());
        let plan = planner
            .plan(&make_descriptor(Some("m"), None, None, None))
            .await
            .unwrap();

        match plan {
            PlacementPlan::Pair {
                prefill, decode, ..
            } => {
                assert_eq!(prefill.url(), "http://m-p:8000");
                assert_eq!(decode.url(), "http://m-d:8000");
            }
            other => panic!("expected Pair, got {:?}", other),
        }
    }

    #[tokio::test]
    async fn test_grpc_1p1d_pair() {
        let planner = make_planner(one_p_one_d_grpc("m"), MockPolicySource::new());
        let plan = planner
            .plan(&RequestDescriptor {
                model_id: Some("m"),
                protocol: Some(Protocol::Grpc),
                text: None,
                tokens: None,
                headers: None,
                stream: false,
                ..Default::default()
            })
            .await
            .unwrap();

        match plan {
            PlacementPlan::Pair {
                prefill, decode, ..
            } => {
                assert_eq!(prefill.url(), "http://m-p:8000");
                assert_eq!(decode.url(), "http://m-d:8000");
            }
            other => panic!("expected Pair, got {:?}", other),
        }
    }

    #[tokio::test]
    async fn test_pd_cross_model_isolation() {
        let src = MockWorkerSource::new()
            .add_worker(make_prefill_http("http://m1-p:8000", "m1", Some(8998)))
            .add_worker(make_decode_http("http://m1-d:8000", "m1"))
            .add_worker(make_prefill_http("http://m2-p:8000", "m2", Some(8998)))
            .add_worker(make_decode_http("http://m2-d:8000", "m2"));
        let planner = make_planner(src, MockPolicySource::new());

        for model in ["m1", "m2", "m1"] {
            let plan = planner
                .plan(&make_descriptor(Some(model), None, None, None))
                .await
                .unwrap();
            match plan {
                PlacementPlan::Pair {
                    prefill, decode, ..
                } => {
                    assert_eq!(prefill.model_id(), model);
                    assert_eq!(decode.model_id(), model);
                }
                other => panic!("expected Pair, got {:?}", other),
            }
        }
    }

    #[tokio::test]
    async fn test_pd_hash_ring_keyed_by_real_model_id() {
        let src = MockWorkerSource::new()
            .add_worker(make_prefill_http("http://m1-p:8000", "m1", Some(8998)))
            .add_worker(make_decode_http("http://m1-d:8000", "m1"));
        let call_log = src.hash_ring_calls.clone();
        let planner = make_planner(src, MockPolicySource::new());

        let _ = planner
            .plan(&make_descriptor(Some("m1"), None, None, None))
            .await
            .unwrap();

        let calls = call_log.lock().unwrap().clone();
        assert!(
            calls.iter().any(|c| c == "m1"),
            "hash_ring not queried with model_id; calls={:?}",
            calls
        );
        assert!(
            calls.iter().all(|c| c != crate::core::UNKNOWN_MODEL_ID),
            "hash_ring queried with UNKNOWN_MODEL_ID; calls={:?}",
            calls
        );
    }

    #[tokio::test]
    async fn test_zero_prefill_returns_no_prefill_workers() {
        let src = MockWorkerSource::new().add_worker(make_decode_http("http://d:8000", "m"));
        let planner = make_planner(src, MockPolicySource::new());

        let err = planner
            .plan(&make_descriptor(Some("m"), None, None, None))
            .await
            .unwrap_err();
        assert_eq!(err, PlacementError::NoPrefillWorkers);
    }

    #[tokio::test]
    async fn test_zero_decode_returns_no_decode_workers() {
        let src =
            MockWorkerSource::new().add_worker(make_prefill_http("http://p:8000", "m", Some(8998)));
        let planner = make_planner(src, MockPolicySource::new());

        let err = planner
            .plan(&make_descriptor(Some("m"), None, None, None))
            .await
            .unwrap_err();
        assert_eq!(err, PlacementError::NoDecodeWorkers);
    }

    #[tokio::test]
    async fn test_grpc_pd_uses_separated_policies() {
        let prefill_recorder = Arc::new(RecordingPolicy::wrap(Arc::new(RoundRobinPolicy::new())));
        let decode_recorder = Arc::new(RecordingPolicy::wrap(Arc::new(RandomPolicy::new())));

        let prefill_calls = prefill_recorder.calls.clone();
        let decode_calls = decode_recorder.calls.clone();

        let policies = MockPolicySource::new()
            .with_prefill(prefill_recorder as Arc<dyn LoadBalancingPolicy>)
            .with_decode(decode_recorder as Arc<dyn LoadBalancingPolicy>);

        let planner = make_planner(one_p_one_d_grpc("m"), policies);
        let _ = planner
            .plan(&RequestDescriptor {
                model_id: Some("m"),
                protocol: Some(Protocol::Grpc),
                text: None,
                tokens: None,
                headers: None,
                stream: false,
                ..Default::default()
            })
            .await
            .unwrap();

        assert_eq!(prefill_calls.lock().unwrap().len(), 1);
        assert_eq!(decode_calls.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn test_http_pd_uses_separated_policies() {
        let prefill_recorder = Arc::new(RecordingPolicy::wrap(Arc::new(RoundRobinPolicy::new())));
        let decode_recorder = Arc::new(RecordingPolicy::wrap(Arc::new(RandomPolicy::new())));

        let prefill_calls = prefill_recorder.calls.clone();
        let decode_calls = decode_recorder.calls.clone();

        let policies = MockPolicySource::new()
            .with_prefill(prefill_recorder as Arc<dyn LoadBalancingPolicy>)
            .with_decode(decode_recorder as Arc<dyn LoadBalancingPolicy>);

        let planner = make_planner(one_p_one_d_http("m"), policies);
        let _ = planner
            .plan(&make_descriptor(Some("m"), None, None, None))
            .await
            .unwrap();

        assert_eq!(prefill_calls.lock().unwrap().len(), 1);
        assert_eq!(decode_calls.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn test_prefill_none_short_circuits_decode() {
        let decode_recorder = Arc::new(RecordingPolicy::wrap(Arc::new(RoundRobinPolicy::new())));
        let decode_calls = decode_recorder.calls.clone();

        let policies = MockPolicySource::new()
            .with_prefill(Arc::new(AlwaysNonePolicy) as Arc<dyn LoadBalancingPolicy>)
            .with_decode(decode_recorder as Arc<dyn LoadBalancingPolicy>);

        let planner = make_planner(one_p_one_d_http("m"), policies);
        let err = planner
            .plan(&make_descriptor(Some("m"), None, None, None))
            .await
            .unwrap_err();

        assert_eq!(err, PlacementError::PolicyReturnedNone);
        assert_eq!(
            decode_calls.lock().unwrap().len(),
            0,
            "decode policy must not be called after prefill returns None"
        );
    }

    #[tokio::test]
    async fn test_decode_none_returns_policy_returned_none_with_prefill_in_trace() {
        let prefill_recorder = Arc::new(RecordingPolicy::wrap(Arc::new(RoundRobinPolicy::new())));
        let prefill_calls = prefill_recorder.calls.clone();

        let policies = MockPolicySource::new()
            .with_prefill(prefill_recorder as Arc<dyn LoadBalancingPolicy>)
            .with_decode(Arc::new(AlwaysNonePolicy) as Arc<dyn LoadBalancingPolicy>);

        let planner = make_planner(one_p_one_d_http("m"), policies);
        let err = planner
            .plan(&make_descriptor(Some("m"), None, None, None))
            .await
            .unwrap_err();

        assert_eq!(err, PlacementError::PolicyReturnedNone);
        assert_eq!(
            prefill_calls.lock().unwrap().len(),
            1,
            "prefill must be selected before decode policy is consulted"
        );
    }

    #[tokio::test]
    async fn test_tokens_pass_to_both_pd_policies() {
        let prefill_recorder = Arc::new(RecordingPolicy::wrap(Arc::new(RoundRobinPolicy::new())));
        let decode_recorder = Arc::new(RecordingPolicy::wrap(Arc::new(RoundRobinPolicy::new())));
        let prefill_calls = prefill_recorder.calls.clone();
        let decode_calls = decode_recorder.calls.clone();

        let policies = MockPolicySource::new()
            .with_prefill(prefill_recorder as Arc<dyn LoadBalancingPolicy>)
            .with_decode(decode_recorder as Arc<dyn LoadBalancingPolicy>);

        let planner = make_planner(one_p_one_d_http("m"), policies);
        let tokens = [11u32, 22, 33];
        let _ = planner
            .plan(&make_descriptor(Some("m"), None, Some(&tokens), None))
            .await
            .unwrap();

        assert_eq!(
            prefill_calls.lock().unwrap()[0].tokens.as_deref(),
            Some(&tokens[..])
        );
        assert_eq!(
            decode_calls.lock().unwrap()[0].tokens.as_deref(),
            Some(&tokens[..])
        );
    }

    #[tokio::test]
    async fn test_text_passes_to_both_pd_policies() {
        let prefill_recorder = Arc::new(RecordingPolicy::wrap(Arc::new(RoundRobinPolicy::new())));
        let decode_recorder = Arc::new(RecordingPolicy::wrap(Arc::new(RoundRobinPolicy::new())));
        let prefill_calls = prefill_recorder.calls.clone();
        let decode_calls = decode_recorder.calls.clone();

        let policies = MockPolicySource::new()
            .with_prefill(prefill_recorder as Arc<dyn LoadBalancingPolicy>)
            .with_decode(decode_recorder as Arc<dyn LoadBalancingPolicy>);

        let planner = make_planner(one_p_one_d_http("m"), policies);
        let _ = planner
            .plan(&make_descriptor(Some("m"), Some("hello"), None, None))
            .await
            .unwrap();

        assert_eq!(
            prefill_calls.lock().unwrap()[0].request_text.as_deref(),
            Some("hello")
        );
        assert_eq!(
            decode_calls.lock().unwrap()[0].request_text.as_deref(),
            Some("hello")
        );
    }

    #[tokio::test]
    async fn test_headers_pass_to_both_pd_policies() {
        let prefill_recorder = Arc::new(RecordingPolicy::wrap(Arc::new(RoundRobinPolicy::new())));
        let decode_recorder = Arc::new(RecordingPolicy::wrap(Arc::new(RoundRobinPolicy::new())));
        let prefill_calls = prefill_recorder.calls.clone();
        let decode_calls = decode_recorder.calls.clone();

        let policies = MockPolicySource::new()
            .with_prefill(prefill_recorder as Arc<dyn LoadBalancingPolicy>)
            .with_decode(decode_recorder as Arc<dyn LoadBalancingPolicy>);

        let planner = make_planner(one_p_one_d_http("m"), policies);
        let mut hm = HeaderMap::new();
        hm.insert("x-trace", "abc".parse().unwrap());
        let _ = planner
            .plan(&make_descriptor(Some("m"), None, None, Some(&hm)))
            .await
            .unwrap();

        let p_headers = prefill_calls.lock().unwrap()[0].headers.clone().unwrap();
        let d_headers = decode_calls.lock().unwrap()[0].headers.clone().unwrap();
        assert_eq!(p_headers.get("x-trace"), Some(&"abc".parse().unwrap()));
        assert_eq!(d_headers.get("x-trace"), Some(&"abc".parse().unwrap()));
    }

    #[tokio::test]
    async fn test_pair_preserves_prefill_bootstrap_port() {
        let planner = make_planner(one_p_one_d_http("m"), MockPolicySource::new());
        let plan = planner
            .plan(&make_descriptor(Some("m"), None, None, None))
            .await
            .unwrap();

        match plan {
            PlacementPlan::Pair { prefill, .. } => match prefill.worker_type() {
                WorkerType::Prefill { bootstrap_port } => {
                    assert_eq!(*bootstrap_port, Some(8998));
                }
                other => panic!("expected Prefill worker_type, got {:?}", other),
            },
            other => panic!("expected Pair, got {:?}", other),
        }
    }
    fn encode_worker(url: &str, healthy: bool, connection_mode: ConnectionMode) -> Arc<dyn Worker> {
        make_worker(
            url,
            WorkerType::Encode,
            healthy,
            Some("m"),
            None,
            connection_mode,
            RuntimeType::Sglang,
        )
    }

    #[tokio::test]
    async fn plan_encode_selects_a_healthy_http_encode_worker_of_the_model() {
        let src = one_p_one_d_http("m")
            .add_worker(encode_worker(
                "http://e-down:8000",
                false,
                ConnectionMode::Http,
            ))
            .add_worker(encode_worker(
                "http://e-grpc:8000",
                true,
                ConnectionMode::Grpc { port: None },
            ))
            .add_worker(make_worker(
                "http://e-other:8000",
                WorkerType::Encode,
                true,
                Some("other"),
                None,
                ConnectionMode::Http,
                RuntimeType::Sglang,
            ))
            .add_worker(encode_worker("http://e:8000", true, ConnectionMode::Http));
        let planner = make_planner(src, MockPolicySource::new());
        let req = RequestDescriptor {
            model_id: Some("m"),
            protocol: Some(Protocol::Http),
            media_count: 1,
            ..Default::default()
        };
        for _ in 0..3 {
            let encode = planner.plan_encode(&req).await.unwrap().unwrap();
            assert_eq!(encode.worker.url(), "http://e:8000");
        }
    }

    fn image_request() -> RequestDescriptor<'static> {
        RequestDescriptor {
            model_id: Some("m"),
            protocol: Some(Protocol::Http),
            media_count: 1,
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn plan_encode_without_encode_workers_has_no_encode_step() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let planner = make_planner(one_p_one_d_http("m"), MockPolicySource::new());

        assert!(planner
            .plan_encode(&image_request())
            .await
            .unwrap()
            .is_none());
        assert!(
            !handle.render().contains(r#"pool="encode""#),
            "{}",
            handle.render()
        );
    }

    #[tokio::test]
    async fn plan_encode_with_no_healthy_encode_worker_reports_the_empty_pool() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let src = one_p_one_d_http("m").add_worker(encode_worker(
            "http://e-down:8000",
            false,
            ConnectionMode::Http,
        ));
        let planner = make_planner(src, MockPolicySource::new());

        assert_eq!(
            planner.plan_encode(&image_request()).await.unwrap_err(),
            PlacementError::NoEncodeWorkers
        );
        assert!(
            handle
                .render()
                .contains(r#"mesh_route_branch_total{pool="encode",policy="round_robin",branch="no_healthy_workers"}"#),
            "{}",
            handle.render()
        );
    }

    #[tokio::test]
    async fn plan_encode_uses_the_encode_policy() {
        let src = one_p_one_d_http("m")
            .add_worker(encode_worker("http://e1:8000", true, ConnectionMode::Http))
            .add_worker(encode_worker("http://e2:8000", true, ConnectionMode::Http));
        let encode = Arc::new(RecordingPolicy::round_robin());
        let calls = encode.calls.clone();
        let mut policies = MockPolicySource::new();
        policies.encode = encode;
        let planner = make_planner(src, policies);
        let req = RequestDescriptor {
            model_id: Some("m"),
            protocol: Some(Protocol::Http),
            media_count: 1,
            ..Default::default()
        };
        let plan = planner.plan_encode(&req).await.unwrap().unwrap();
        assert_eq!(calls.lock().unwrap().len(), 1);
        assert_eq!(plan.policy_name, "round_robin");
    }
}

mod e_adapter {
    use std::collections::HashMap;
    use std::sync::Arc;

    use serde_json::{json, Value};

    use super::super::backend::sglang::SglangAdapter;
    use super::super::backend::vllm::{VllmAdapter, VllmPrefillInfo};
    use super::super::backend::BackendAdapter;
    use super::super::test_support::*;
    use super::super::types::AdapterError;

    fn sglang_pair() -> (SglangAdapter, super::super::backend::PairCtx) {
        let prefill = make_prefill_http("http://prefill-1:8000", "m", Some(8998));
        let decode = make_decode_http("http://decode-1:8000", "m");
        let adapter = SglangAdapter;
        let ctx = adapter
            .prepare_pair(prefill.as_ref(), decode.as_ref())
            .expect("prepare_pair");
        (adapter, ctx)
    }

    #[test]
    fn test_sglang_inject_prefill_writes_three_keys() {
        let (adapter, ctx) = sglang_pair();
        let mut body = json!({"prompt": "hi"});
        adapter.inject_prefill_fields(&mut body, &ctx).unwrap();
        let obj = body.as_object().unwrap();
        assert_eq!(obj["bootstrap_host"], json!("prefill-1"));
        assert_eq!(obj["bootstrap_port"], json!(8998));
        assert!(obj["bootstrap_room"].is_u64());
        assert_eq!(obj["prompt"], json!("hi"));
    }

    #[test]
    fn test_sglang_inject_prefill_port_none_writes_null() {
        let prefill = make_prefill_http("http://prefill-2:8000", "m", None);
        let decode = make_decode_http("http://decode-2:8000", "m");
        let adapter = SglangAdapter;
        let ctx = adapter
            .prepare_pair(prefill.as_ref(), decode.as_ref())
            .unwrap();
        let mut body = json!({});
        adapter.inject_prefill_fields(&mut body, &ctx).unwrap();
        assert_eq!(body["bootstrap_port"], Value::Null);
        assert!(body.as_object().unwrap().contains_key("bootstrap_port"));
    }

    #[test]
    fn test_sglang_inject_decode_is_noop() {
        let (adapter, ctx) = sglang_pair();
        let mut body = json!({"prompt": "hi"});
        let before = body.clone();
        adapter.inject_decode_fields(&mut body, &ctx).unwrap();
        assert_eq!(body, before);
    }

    #[test]
    fn test_sglang_inject_batch_writes_three_arrays_of_size_n() {
        let (adapter, ctx) = sglang_pair();
        let mut body = json!({});
        adapter
            .inject_batch_prefill_fields(&mut body, &ctx, 3)
            .unwrap();
        let obj = body.as_object().unwrap();
        assert_eq!(obj["bootstrap_host"].as_array().unwrap().len(), 3);
        assert_eq!(obj["bootstrap_port"].as_array().unwrap().len(), 3);
        assert_eq!(obj["bootstrap_room"].as_array().unwrap().len(), 3);
        for v in obj["bootstrap_host"].as_array().unwrap() {
            assert_eq!(v, &json!("prefill-1"));
        }
        for v in obj["bootstrap_port"].as_array().unwrap() {
            assert_eq!(v, &json!(8998));
        }
    }

    #[test]
    fn test_sglang_inject_batch_room_ids_are_distinct() {
        let (adapter, ctx) = sglang_pair();
        let mut body = json!({});
        adapter
            .inject_batch_prefill_fields(&mut body, &ctx, 3)
            .unwrap();
        let rooms: Vec<u64> = body["bootstrap_room"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        let unique: std::collections::HashSet<_> = rooms.iter().collect();
        assert_eq!(unique.len(), 3);
    }

    #[test]
    fn test_sglang_inject_on_non_object_returns_body_not_object() {
        let (adapter, ctx) = sglang_pair();
        let mut body = json!([1, 2, 3]);
        let before = body.clone();
        let err = adapter.inject_prefill_fields(&mut body, &ctx).unwrap_err();
        assert_eq!(err, AdapterError::BodyNotObject);
        assert_eq!(body, before);

        let err = adapter
            .inject_batch_prefill_fields(&mut body, &ctx, 2)
            .unwrap_err();
        assert_eq!(err, AdapterError::BodyNotObject);
        assert_eq!(body, before);
    }

    fn vllm_info_with(prefill_url: &str, dp_rank: usize) -> Arc<VllmPrefillInfo> {
        let mut bootstrap_addrs = HashMap::new();
        bootstrap_addrs.insert(prefill_url.to_string(), "10.0.0.1:9000".to_string());
        let mut engine_ids = HashMap::new();
        let mut per_rank = HashMap::new();
        per_rank.insert(dp_rank, "engine-abc".to_string());
        engine_ids.insert(prefill_url.to_string(), per_rank);
        Arc::new(VllmPrefillInfo {
            bootstrap_addrs,
            engine_ids,
        })
    }

    fn vllm_pair_for(
        prefill_url: &str,
        dp_rank: usize,
    ) -> (VllmAdapter, super::super::backend::PairCtx) {
        let prefill = make_prefill_http(prefill_url, "m", None);
        let decode = make_decode_http("http://decode:8000", "m");
        let adapter = VllmAdapter::new(vllm_info_with(prefill_url, dp_rank));
        let ctx = adapter
            .prepare_pair(prefill.as_ref(), decode.as_ref())
            .expect("prepare_pair");
        (adapter, ctx)
    }

    #[test]
    fn test_vllm_inject_prefill_kv_and_force_prefill_rewrites() {
        let (adapter, ctx) = vllm_pair_for("http://p:8000", 0);
        let mut body = json!({
            "prompt": "hi",
            "stream": true,
            "max_tokens": 256,
            "max_completion_tokens": 100,
        });
        adapter.inject_prefill_fields(&mut body, &ctx).unwrap();
        let obj = body.as_object().unwrap();
        let kv = &obj["kv_transfer_params"];
        assert_eq!(kv["do_remote_decode"], json!(true));
        assert_eq!(kv["do_remote_prefill"], json!(false));
        assert!(kv["transfer_id"].as_str().unwrap().starts_with("xfer-"));
        assert_eq!(obj["stream"], json!(false));
        assert_eq!(obj["max_tokens"], json!(1));
        assert_eq!(obj["max_completion_tokens"], json!(1));
    }

    #[test]
    fn test_vllm_inject_decode_lookups_and_shared_transfer_id() {
        let (adapter, ctx) = vllm_pair_for("http://p:8000", 0);
        let mut prefill_body = json!({});
        adapter
            .inject_prefill_fields(&mut prefill_body, &ctx)
            .unwrap();
        let prefill_xfer = prefill_body["kv_transfer_params"]["transfer_id"]
            .as_str()
            .unwrap()
            .to_string();

        let mut decode_body = json!({});
        adapter
            .inject_decode_fields(&mut decode_body, &ctx)
            .unwrap();
        let kv = &decode_body["kv_transfer_params"];
        assert_eq!(kv["do_remote_decode"], json!(false));
        assert_eq!(kv["do_remote_prefill"], json!(true));
        assert_eq!(kv["remote_bootstrap_addr"], json!("10.0.0.1:9000"));
        assert_eq!(kv["remote_engine_id"], json!("engine-abc"));
        assert_eq!(kv["transfer_id"].as_str().unwrap(), prefill_xfer);
    }

    #[test]
    fn test_vllm_force_prefill_max_completion_tokens_only_overwrites() {
        let (adapter, ctx) = vllm_pair_for("http://p:8000", 0);
        let mut body = json!({"prompt": "hi"});
        adapter.inject_prefill_fields(&mut body, &ctx).unwrap();
        let obj = body.as_object().unwrap();
        assert!(!obj.contains_key("max_completion_tokens"));
        assert_eq!(obj["max_tokens"], json!(1));
        assert_eq!(obj["stream"], json!(false));
    }

    #[test]
    fn test_vllm_force_prefill_removes_stream_options() {
        let (adapter, ctx) = vllm_pair_for("http://p:8000", 0);
        let mut body = json!({
            "prompt": "hi",
            "stream_options": {"include_usage": true},
        });
        adapter.inject_prefill_fields(&mut body, &ctx).unwrap();
        assert!(!body.as_object().unwrap().contains_key("stream_options"));
    }

    #[test]
    fn test_vllm_prepare_pair_missing_bootstrap_addr() {
        let prefill = make_prefill_http("http://unknown:8000", "m", None);
        let decode = make_decode_http("http://decode:8000", "m");
        let adapter = VllmAdapter::new(vllm_info_with("http://other:8000", 0));
        let err = adapter
            .prepare_pair(prefill.as_ref(), decode.as_ref())
            .unwrap_err();
        assert_eq!(
            err,
            AdapterError::BootstrapAddrMissing {
                prefill_url: "http://unknown:8000".to_string()
            }
        );
    }

    #[test]
    fn vllm_inject_prefill_on_non_object_returns_body_not_object() {
        let (adapter, ctx) = vllm_pair_for("http://p:8000", 0);
        let mut body = json!([1, 2, 3]);
        let before = body.clone();
        let err = adapter.inject_prefill_fields(&mut body, &ctx).unwrap_err();
        assert_eq!(err, AdapterError::BodyNotObject);
        assert_eq!(body, before);
    }

    /// The prefill leg must finish length-capped for vLLM's Mooncake connector to
    /// send its KV: one token, no EOS, no stop tokens. Decode keeps the client's
    /// stop settings.
    #[test]
    fn vllm_prefill_leg_finishes_length_capped() {
        let (adapter, ctx) = vllm_pair_for("http://p:8000", 0);
        let client = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 64,
            "max_completion_tokens": 64,
            "stream": true,
            "stream_options": {"include_usage": true},
            "stop": ["\n"],
            "stop_token_ids": [7],
            "ignore_eos": false,
            "min_tokens": 0,
        });

        let mut prefill = client.clone();
        adapter.inject_prefill_fields(&mut prefill, &ctx).unwrap();
        assert_eq!(prefill["max_tokens"], 1);
        assert_eq!(prefill["max_completion_tokens"], 1);
        assert_eq!(prefill["min_tokens"], 1);
        assert_eq!(prefill["ignore_eos"], true);
        assert_eq!(prefill["stream"], false);
        for key in ["stop", "stop_token_ids", "stream_options"] {
            assert!(prefill.get(key).is_none(), "prefill keeps {key}");
        }
        assert_eq!(prefill["messages"], client["messages"]);

        let mut decode = client.clone();
        adapter.inject_decode_fields(&mut decode, &ctx).unwrap();
        for key in [
            "stop",
            "stop_token_ids",
            "ignore_eos",
            "min_tokens",
            "max_tokens",
        ] {
            assert_eq!(decode[key], client[key], "decode changed {key}");
        }
    }

    /// The Mooncake prefill body, key order included (serde_json preserve_order),
    /// is exactly what #4240 produced: the shared `inject_prefill` applies the
    /// same edits in the same order.
    #[test]
    fn vllm_prefill_leg_bytes_are_pinned() {
        let (adapter, ctx) = vllm_pair_for("http://p:8000", 0);
        let mut prefill = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 64,
            "max_completion_tokens": 64,
            "stream": true,
            "stream_options": {"include_usage": true},
            "stop": ["\n"],
            "stop_token_ids": [7],
            "ignore_eos": false,
            "min_tokens": 0,
            "temperature": 0.5,
        });
        adapter.inject_prefill_fields(&mut prefill, &ctx).unwrap();
        let transfer_id = prefill["kv_transfer_params"]["transfer_id"]
            .as_str()
            .unwrap()
            .to_string();
        let expected = format!(
            "{{\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}],\"max_tokens\":1,\
             \"max_completion_tokens\":1,\"stream\":false,\
             \"kv_transfer_params\":{{\"do_remote_decode\":true,\"do_remote_prefill\":false,\
             \"transfer_id\":\"{transfer_id}\"}},\
             \"temperature\":0.5,\"min_tokens\":1,\"ignore_eos\":true}}"
        );
        assert_eq!(serde_json::to_string(&prefill).unwrap(), expected);
    }

    /// A client body without stop settings gets the same prefill fields, and the
    /// batch path (one request per vLLM Mooncake prefill) matches it.
    #[test]
    fn vllm_prefill_leg_finishes_length_capped_without_client_stop_fields() {
        let (adapter, ctx) = vllm_pair_for("http://p:8000", 0);
        let mut prefill = json!({"prompt": "hi"});
        adapter.inject_prefill_fields(&mut prefill, &ctx).unwrap();
        assert_eq!(prefill["min_tokens"], 1);
        assert_eq!(prefill["ignore_eos"], true);
        assert!(prefill.get("max_completion_tokens").is_none());

        let mut batch = json!({"prompt": "hi", "stop": ["x"]});
        adapter
            .inject_batch_prefill_fields(&mut batch, &ctx, 1)
            .unwrap();
        assert_eq!(batch["min_tokens"], 1);
        assert_eq!(batch["ignore_eos"], true);
        assert!(batch.get("stop").is_none());
    }

    #[test]
    fn vllm_inject_decode_on_non_object_returns_body_not_object() {
        let (adapter, ctx) = vllm_pair_for("http://p:8000", 0);
        let mut body = json!("not-an-object");
        let before = body.clone();
        let err = adapter.inject_decode_fields(&mut body, &ctx).unwrap_err();
        assert_eq!(err, AdapterError::BodyNotObject);
        assert_eq!(body, before);
    }

    #[test]
    fn test_vllm_correlation_id_matches_transfer_id() {
        let (adapter, ctx) = vllm_pair_for("http://p:8000", 0);
        let mut body = json!({});
        adapter.inject_prefill_fields(&mut body, &ctx).unwrap();
        let body_xfer = body["kv_transfer_params"]["transfer_id"]
            .as_str()
            .unwrap()
            .to_string();
        assert_eq!(adapter.correlation_id(&ctx), Some(body_xfer));
    }

    #[test]
    fn test_sglang_correlation_id_matches_bootstrap_room() {
        let (adapter, ctx) = sglang_pair();
        let mut body = json!({});
        adapter.inject_prefill_fields(&mut body, &ctx).unwrap();
        let body_room = body["bootstrap_room"].as_u64().unwrap().to_string();
        assert_eq!(adapter.correlation_id(&ctx), Some(body_room));
    }

    #[test]
    fn test_vllm_prepare_pair_missing_engine_id() {
        let prefill = make_prefill_http("http://p:8000", "m", None);
        let decode = make_decode_http("http://decode:8000", "m");
        let adapter = VllmAdapter::new(vllm_info_with("http://p:8000", 7));
        let err = adapter
            .prepare_pair(prefill.as_ref(), decode.as_ref())
            .unwrap_err();
        assert_eq!(
            err,
            AdapterError::EngineIdMissing {
                prefill_url: "http://p:8000".to_string(),
                dp_rank: 0,
            }
        );
    }
}

mod f_atom_adapter {
    use std::collections::HashMap;
    use std::sync::Arc;

    use serde_json::json;

    use super::super::backend::atom::{
        early_handoff_enabled_from, offers_early_handoff, AtomAdapter, AtomChunkedReceive,
        AtomPairCtx, AtomPrefillInfo,
    };
    use super::super::backend::BackendAdapter;
    use super::super::test_support::*;
    use super::super::types::AdapterError;

    #[test]
    fn atom_chunked_injection_uses_discovery_and_shared_transfer_id() {
        let mut info = AtomPrefillInfo::default();
        info.tp_sizes.insert("http://p:8000".into(), 4);
        info.chunked_transfer.insert(
            "http://p:8000".into(),
            json!({
                "remote_host": "10.0.0.1", "remote_handshake_port": 6301,
                "remote_pp_size": 3,
            }),
        );
        let adapter = AtomAdapter::new(Arc::new(info));
        let ctx: super::super::backend::PairCtx = Box::new(AtomPairCtx {
            transfer_id: "chunked-id".into(),
            prefill_url: "http://p:8000".into(),
            prefill_dp_size: 2,
            prefill_dp_rank: Some(1),
            decode_url: "http://decode:8000".into(),
            decode_dp_rank: None,
            carries_media: false,
        });
        let mut p = json!({"prompt": [1, 2, 3], "stream": true, "max_tokens": 10});
        let mut d = p.clone();
        adapter.inject_prefill_fields(&mut p, &ctx).unwrap();
        adapter.inject_decode_fields(&mut d, &ctx).unwrap();
        assert_eq!(p["kv_transfer_params"]["transfer_id"], "chunked-id");
        assert_eq!(d["kv_transfer_params"]["transfer_id"], "chunked-id");
        assert_eq!(p["kv_transfer_params"]["chunked_transfer"], true);
        assert_eq!(d["kv_transfer_params"]["chunked_transfer"], true);
        assert_eq!(d["kv_transfer_params"]["do_remote_prefill"], true);
        assert_eq!(d["kv_transfer_params"]["do_remote_decode"], false);
        assert_eq!(d["kv_transfer_params"]["remote_pp_size"], 3);
        assert_eq!(d["kv_transfer_params"]["remote_dp_rank"], 1);
        assert_eq!(d["kv_transfer_params"]["remote_tp_size"], 4);
        assert_eq!(d["max_tokens"], 10);
        assert_eq!(p["max_tokens"], 1);
        assert_eq!(p["stream"], false);
        assert!(d["kv_transfer_params"].get("remote_block_ids").is_none());
        for mut body in [json!({"n": 2}), json!({"prompt": ["a", "b"]})] {
            let mut decode = body.clone();
            adapter.inject_prefill_fields(&mut body, &ctx).unwrap();
            adapter.inject_decode_fields(&mut decode, &ctx).unwrap();
            assert!(body["kv_transfer_params"].get("chunked_transfer").is_none());
            assert!(decode.get("kv_transfer_params").is_none());
        }
    }

    /// P offers early handoff at `prefill_tp`; D answers `receive` (None: an old,
    /// non-ATOM or unreachable D). Returns P's kv_transfer_params and D's body.
    fn early_handoff_case(
        prefill_tp: usize,
        receive: Option<AtomChunkedReceive>,
        tweak: impl FnOnce(&mut AtomPrefillInfo),
        enabled: bool,
        body: serde_json::Value,
        media_count: usize,
    ) -> (serde_json::Value, serde_json::Value) {
        let prefill = make_prefill_http("http://p:8000", "m", None);
        let decode = make_decode_http("http://decode:8000", "m");
        let mut info = AtomPrefillInfo::default();
        info.tp_sizes.insert(prefill.url().to_string(), prefill_tp);
        info.early_handoff.insert(prefill.url().to_string());
        if let Some(receive) = receive {
            info.decode_receive
                .insert(decode.url().to_string(), receive);
        }
        tweak(&mut info);
        let adapter = AtomAdapter::new(Arc::new(info)).with_early_handoff(enabled);
        let ctx = adapter
            .prepare_pair_with_media(prefill.as_ref(), decode.as_ref(), media_count)
            .unwrap();
        let (mut p, mut d) = (body.clone(), body);
        adapter.inject_prefill_fields(&mut p, &ctx).unwrap();
        adapter.inject_decode_fields(&mut d, &ctx).unwrap();
        (p["kv_transfer_params"].clone(), d)
    }

    fn accepts(tp_size: usize) -> Option<AtomChunkedReceive> {
        Some(AtomChunkedReceive {
            accepts: true,
            tp_size,
        })
    }

    #[test]
    fn atom_early_handoff_decision_matrix() {
        let text = || json!({"prompt": [1, 2, 3], "max_tokens": 8});
        let rejecting = Some(AtomChunkedReceive {
            accepts: false,
            tp_size: 8,
        });
        // (name, P tp, D receive, kill switch on, body, media, expected flag)
        let cases = [
            ("offer+accept+tp ok", 4, accepts(8), true, text(), 0, true),
            ("equal tp", 8, accepts(8), true, text(), 0, true),
            (
                "D accepts=false (Kimi-K3 DCP)",
                4,
                rejecting,
                true,
                text(),
                0,
                false,
            ),
            ("D tp not a multiple", 4, accepts(6), true, text(), 0, false),
            ("D tp smaller", 8, accepts(4), true, text(), 0, false),
            ("D unknown", 4, None, true, text(), 0, false),
            ("media", 4, accepts(8), true, text(), 1, false),
            (
                "n=2",
                4,
                accepts(8),
                true,
                json!({"prompt": "x", "n": 2}),
                0,
                false,
            ),
            ("kill switch", 4, accepts(8), false, text(), 0, false),
        ];
        for (name, p_tp, receive, enabled, body, media, expected) in cases {
            let before = body.clone();
            let (p_kv, d) = early_handoff_case(p_tp, receive, |_| {}, enabled, body, media);
            let flag = p_kv.get("early_handoff").cloned();
            if expected {
                assert_eq!(flag, Some(json!(true)), "{name}: {p_kv}");
            } else {
                assert_eq!(flag, None, "{name}: {p_kv}");
            }
            assert!(p_kv.get("chunked_transfer").is_none(), "{name}: {p_kv}");
            // The decode body is untouched; the relay fills it from P's answer.
            assert_eq!(d, before, "{name}");
        }
        // P without the offer, or with an unknown TP: no flag.
        let (p_kv, _) = early_handoff_case(
            4,
            accepts(8),
            |info| info.early_handoff.clear(),
            true,
            text(),
            0,
        );
        assert!(p_kv.get("early_handoff").is_none(), "{p_kv}");
        let (p_kv, _) =
            early_handoff_case(4, accepts(8), |info| info.tp_sizes.clear(), true, text(), 0);
        assert!(p_kv.get("early_handoff").is_none(), "{p_kv}");
        // A P that also offers router-chunked transfer keeps today's chunked path.
        let (p_kv, d) = early_handoff_case(
            4,
            accepts(8),
            |info| {
                info.chunked_transfer
                    .insert("http://p:8000".into(), json!({"remote_host": "10.0.0.1"}));
            },
            true,
            text(),
            0,
        );
        assert!(p_kv.get("early_handoff").is_none(), "{p_kv}");
        assert_eq!(p_kv["chunked_transfer"], true);
        assert_eq!(d["kv_transfer_params"]["chunked_transfer"], true);
    }

    #[test]
    fn atom_early_handoff_discovery_parsing() {
        assert!(early_handoff_enabled_from(None));
        assert!(early_handoff_enabled_from(Some("1")));
        assert!(early_handoff_enabled_from(Some("")));
        assert!(!early_handoff_enabled_from(Some("0")));
        assert!(!early_handoff_enabled_from(Some(" 0 ")));

        assert!(offers_early_handoff(
            &json!({"kv_role": "kv_producer", "early_handoff": {"version": 1}})
        ));
        for no in [
            json!({"kv_role": "kv_producer"}),
            json!({"early_handoff": {"version": 2}}),
            json!({"early_handoff": true}),
        ] {
            assert!(!offers_early_handoff(&no), "{no}");
        }

        let consumer = |receive: serde_json::Value| {
            AtomChunkedReceive::from_kv_transfer_info(
                &json!({"kv_role": "kv_consumer", "tp_size": 8, "chunked_receive": receive}),
            )
        };
        assert_eq!(
            consumer(json!({"version": 1, "accepts": true, "tp_size": 8,
                "pp_size": 1, "dcp_size": 1, "reason": null})),
            accepts(8)
        );
        // Kimi-K3 DCP decode: answers, but declines.
        assert_eq!(
            consumer(
                json!({"version": 1, "accepts": false, "tp_size": 8, "pp_size": 1,
                "dcp_size": 8, "reason": "DCP decode keeps per-request state"})
            ),
            Some(AtomChunkedReceive {
                accepts: false,
                tp_size: 8
            })
        );
        for bad in [
            json!(null),
            json!({"version": 2, "accepts": true, "tp_size": 8}),
            json!({"version": 1, "tp_size": 8}),
            json!({"version": 1, "accepts": true}),
            json!({"version": 1, "accepts": true, "tp_size": 0}),
        ] {
            assert_eq!(consumer(bad.clone()), None, "{bad}");
        }
        // A producer (or an old D without the key) is never a receiver.
        assert_eq!(
            AtomChunkedReceive::from_kv_transfer_info(&json!({"kv_role": "kv_producer",
                "chunked_receive": {"version": 1, "accepts": true, "tp_size": 8}})),
            None
        );
        assert_eq!(
            AtomChunkedReceive::from_kv_transfer_info(&json!({"kv_role": "kv_consumer"})),
            None
        );
    }

    fn atom_info_with(prefill_url: &str, tp_size: usize) -> Arc<AtomPrefillInfo> {
        let mut tp_sizes = HashMap::new();
        tp_sizes.insert(prefill_url.to_string(), tp_size);
        Arc::new(AtomPrefillInfo {
            tp_sizes,
            ..Default::default()
        })
    }

    fn atom_pair_for(
        prefill_url: &str,
        tp_size: usize,
    ) -> (AtomAdapter, super::super::backend::PairCtx) {
        let prefill = make_prefill_http(prefill_url, "m", None);
        let decode = make_decode_http("http://decode:8000", "m");
        let adapter = AtomAdapter::new(atom_info_with(prefill_url, tp_size));
        let ctx = adapter
            .prepare_pair(prefill.as_ref(), decode.as_ref())
            .expect("prepare_pair");
        (adapter, ctx)
    }

    #[test]
    fn test_atom_inject_prefill_writes_kv_and_force_prefill() {
        let (adapter, ctx) = atom_pair_for("http://p:8000", 8);
        let mut body = json!({
            "prompt": "hi",
            "stream": true,
            "max_tokens": 256,
            "max_completion_tokens": 100,
        });
        adapter.inject_prefill_fields(&mut body, &ctx).unwrap();
        let obj = body.as_object().unwrap();
        let kv = &obj["kv_transfer_params"];
        assert_eq!(kv["do_remote_decode"], json!(true));
        assert_eq!(kv["do_remote_prefill"], json!(false));
        assert_eq!(obj["stream"], json!(false));
        assert_eq!(obj["max_tokens"], json!(1));
        assert_eq!(obj["max_completion_tokens"], json!(1));
    }

    #[test]
    fn test_atom_inject_prefill_removes_stream_options() {
        let (adapter, ctx) = atom_pair_for("http://p:8000", 8);
        let mut body = json!({
            "prompt": "hi",
            "stream_options": {"include_usage": true},
        });
        adapter.inject_prefill_fields(&mut body, &ctx).unwrap();
        assert!(!body.as_object().unwrap().contains_key("stream_options"));
    }

    #[test]
    fn test_atom_inject_prefill_does_not_add_max_completion_tokens() {
        let (adapter, ctx) = atom_pair_for("http://p:8000", 8);
        let mut body = json!({"prompt": "hi"});
        adapter.inject_prefill_fields(&mut body, &ctx).unwrap();
        let obj = body.as_object().unwrap();
        assert!(!obj.contains_key("max_completion_tokens"));
        assert_eq!(obj["max_tokens"], json!(1));
    }

    #[test]
    fn test_atom_inject_decode_is_noop() {
        let (adapter, ctx) = atom_pair_for("http://p:8000", 8);
        let mut body = json!({"prompt": "hi", "kv_transfer_params": {"x": 1}});
        let before = body.clone();
        adapter.inject_decode_fields(&mut body, &ctx).unwrap();
        assert_eq!(body, before);
    }

    #[test]
    fn test_atom_inject_prefill_on_non_object_returns_body_not_object() {
        let (adapter, ctx) = atom_pair_for("http://p:8000", 8);
        let mut body = json!([1, 2, 3]);
        let before = body.clone();
        let err = adapter.inject_prefill_fields(&mut body, &ctx).unwrap_err();
        assert_eq!(err, AdapterError::BodyNotObject);
        assert_eq!(body, before);
    }

    #[test]
    fn test_atom_inject_batch_equals_single_for_batch_one() {
        let (adapter, ctx) = atom_pair_for("http://p:8000", 8);
        let mut a = json!({"prompt": "hi"});
        let mut b = json!({"prompt": "hi"});
        adapter.inject_prefill_fields(&mut a, &ctx).unwrap();
        adapter
            .inject_batch_prefill_fields(&mut b, &ctx, 1)
            .unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn test_atom_correlation_id_matches_ctx_transfer_id() {
        let (adapter, ctx) = atom_pair_for("http://p:8000", 8);
        let cid = adapter.correlation_id(&ctx).unwrap();
        let downcast = ctx
            .downcast_ref::<AtomPairCtx>()
            .expect("downcast atom ctx");
        assert!(cid.starts_with("xfer-"));
        assert_eq!(cid, downcast.transfer_id);
    }

    #[test]
    fn test_atom_prepare_pair_captures_default_dp_size_one() {
        let (_adapter, ctx) = atom_pair_for("http://p:8000", 4);
        let c = ctx.downcast_ref::<AtomPairCtx>().unwrap();
        assert_eq!(c.prefill_url, "http://p:8000");
        assert_eq!(c.prefill_dp_size, 1);
    }

    #[test]
    fn test_atom_enrich_decode_kv_single_dp() {
        let (adapter, ctx) = atom_pair_for("http://p:8000", 8);
        let mut kv = json!({
            "do_remote_prefill": true,
            "do_remote_decode": false,
            "remote_block_ids": [0, 1, 2],
            "remote_engine_id": "10.24.112.168:6301",
            "transfer_id": 42,
        });
        adapter.enrich_decode_kv(&mut kv, &ctx).unwrap();
        assert_eq!(kv["remote_dp_size"], json!(1));
        assert_eq!(kv["remote_tp_size"], json!(8));
        assert_eq!(kv["transfer_id"], json!(42));
    }

    #[test]
    fn test_atom_enrich_decode_kv_multi_dp() {
        let info = atom_info_with("http://p:8000", 8);
        let adapter = AtomAdapter::new(info);
        let ctx: super::super::backend::PairCtx = Box::new(AtomPairCtx {
            transfer_id: "xfer-test".to_string(),
            prefill_url: "http://p:8000".to_string(),
            prefill_dp_size: 4,
            prefill_dp_rank: Some(2),
            decode_url: "http://decode:8000".into(),
            decode_dp_rank: Some(2),
            carries_media: false,
        });
        let mut kv = json!({});
        adapter.enrich_decode_kv(&mut kv, &ctx).unwrap();
        assert_eq!(kv["remote_dp_size"], json!(4));
        assert_eq!(kv["remote_dp_rank"], json!(2));
        assert_eq!(kv["remote_tp_size"], json!(8));
    }

    #[test]
    fn test_atom_enrich_decode_kv_maps_dp_rank_to_remote_dp_rank() {
        let (adapter, ctx) = atom_pair_for("http://p:8000", 8);
        let mut kv = json!({
            "do_remote_prefill": true,
            "dp_rank": 3,
            "transfer_id": 7,
        });
        adapter.enrich_decode_kv(&mut kv, &ctx).unwrap();
        // The owning producer DP rank must be propagated so the decode side
        // sends its write_request to the correct side-channel port.
        assert_eq!(kv["remote_dp_rank"], json!(3));
        assert_eq!(kv["remote_dp_size"], json!(1));
        assert_eq!(kv["remote_tp_size"], json!(8));
    }

    #[test]
    fn test_atom_enrich_decode_kv_no_dp_rank_leaves_remote_dp_rank_unset() {
        let (adapter, ctx) = atom_pair_for("http://p:8000", 8);
        let mut kv = json!({ "transfer_id": 1 });
        adapter.enrich_decode_kv(&mut kv, &ctx).unwrap();
        // Absent dp_rank: decode's ReqMeta default (0) applies, matching the
        // single-DP case; we must not invent a rank.
        assert!(kv.get("remote_dp_rank").is_none());
    }

    #[test]
    fn test_atom_enrich_decode_kv_null_dp_rank_leaves_remote_dp_rank_unset() {
        let (adapter, ctx) = atom_pair_for("http://p:8000", 8);
        let mut kv = json!({ "dp_rank": serde_json::Value::Null });
        adapter.enrich_decode_kv(&mut kv, &ctx).unwrap();
        // A null dp_rank must not be propagated: decode would default to 0,
        // whereas copying null verbatim would crash its integer port math.
        assert!(kv.get("remote_dp_rank").is_none());
    }

    #[test]
    fn test_atom_enrich_decode_kv_missing_tp_size_errors() {
        let info = atom_info_with("http://other:8000", 8);
        let adapter = AtomAdapter::new(info);
        let ctx: super::super::backend::PairCtx = Box::new(AtomPairCtx {
            transfer_id: "x".to_string(),
            prefill_url: "http://unknown:8000".to_string(),
            prefill_dp_size: 1,
            prefill_dp_rank: None,
            decode_url: "http://decode:8000".into(),
            decode_dp_rank: None,
            carries_media: false,
        });
        let mut kv = json!({});
        let err = adapter.enrich_decode_kv(&mut kv, &ctx).unwrap_err();
        assert_eq!(
            err,
            AdapterError::TpSizeMissing {
                prefill_url: "http://unknown:8000".to_string()
            }
        );
        assert_eq!(kv, json!({}));
    }

    #[test]
    fn test_atom_enrich_decode_kv_non_object_errors() {
        let (adapter, ctx) = atom_pair_for("http://p:8000", 8);
        let mut kv = json!("not-an-object");
        let err = adapter.enrich_decode_kv(&mut kv, &ctx).unwrap_err();
        assert_eq!(err, AdapterError::BodyNotObject);
    }

    #[test]
    fn test_atom_inject_prefill_asks_for_token_ids() {
        let (adapter, ctx) = atom_pair_for("http://p:8000", 8);
        let mut body = json!({"prompt": "hi"});
        adapter.inject_prefill_fields(&mut body, &ctx).unwrap();
        assert_eq!(body["return_token_ids"], json!(true));
    }

    #[test]
    fn test_carry_prompt_token_ids_moves_them_into_decode_kv() {
        let prefill_body = json!({
            "id": "cmpl-1",
            "prompt_token_ids": [5, 6, 7],
            "kv_transfer_params": {"do_remote_prefill": true},
        });
        let mut kv = json!({"do_remote_prefill": true});
        let carried = AtomAdapter::carry_prompt_token_ids(&prefill_body, &mut kv);
        assert_eq!(carried, 3);
        assert_eq!(kv["prompt_token_ids"], json!([5, 6, 7]));
        // Preserve the existing transfer metadata.
        assert_eq!(kv["do_remote_prefill"], json!(true));
    }

    #[test]
    fn test_carry_prompt_token_ids_absent_is_not_an_error() {
        // Older prefill servers omit IDs; decode falls back to tokenization.
        let prefill_body = json!({"kv_transfer_params": {"do_remote_prefill": true}});
        let mut kv = json!({"do_remote_prefill": true});
        let carried = AtomAdapter::carry_prompt_token_ids(&prefill_body, &mut kv);
        assert_eq!(carried, 0);
        assert!(kv.get("prompt_token_ids").is_none());
    }

    #[test]
    fn test_carry_prompt_token_ids_skips_unusable_shapes() {
        for unusable in [json!(null), json!([]), json!("5,6,7"), json!(7)] {
            let prefill_body = json!({"prompt_token_ids": unusable.clone()});
            let mut kv = json!({});
            let carried = AtomAdapter::carry_prompt_token_ids(&prefill_body, &mut kv);
            assert_eq!(carried, 0, "must not carry {}", unusable);
            assert!(kv.get("prompt_token_ids").is_none());
        }
    }

    #[test]
    fn test_carry_prompt_token_ids_non_object_kv_is_dropped() {
        let prefill_body = json!({"prompt_token_ids": [1, 2]});
        let mut kv = json!("not-an-object");
        let carried = AtomAdapter::carry_prompt_token_ids(&prefill_body, &mut kv);
        assert_eq!(carried, 0);
        assert_eq!(kv, json!("not-an-object"));
    }

    #[test]
    fn test_atom_enrich_decode_kv_wrong_ctx_errors() {
        let info = atom_info_with("http://p:8000", 8);
        let adapter = AtomAdapter::new(info);
        let wrong: super::super::backend::PairCtx = Box::new(42u32);
        let mut kv = json!({});
        let err = adapter.enrich_decode_kv(&mut kv, &wrong).unwrap_err();
        assert_eq!(err, AdapterError::CtxTypeMismatch);
    }
    fn pair_ctx(carries_media: bool) -> super::super::backend::PairCtx {
        Box::new(AtomPairCtx {
            transfer_id: "id".into(),
            prefill_url: "http://p:8000".into(),
            prefill_dp_size: 1,
            prefill_dp_rank: None,
            decode_url: "http://d:8000".into(),
            decode_dp_rank: None,
            carries_media,
        })
    }

    #[test]
    fn atom_encode_request_is_a_non_streaming_chat_with_media() {
        let adapter = AtomAdapter::new(Arc::default());
        let body = json!({
            "messages": [], "stream": true,
            "stream_options": {"include_usage": true},
        });
        let encode = adapter
            .encode_request(&body, "/v1/chat/completions?x=1", 1)
            .unwrap();
        assert_eq!(encode, json!({"messages": [], "stream": false}));
        assert!(adapter
            .encode_request(&body, "/v1/chat/completions", 0)
            .is_none());
        assert!(adapter
            .encode_request(&body, "/v1/completions", 1)
            .is_none());
    }

    #[test]
    fn atom_encode_output_reaches_prefill_and_never_decode() {
        let adapter = AtomAdapter::new(Arc::default());
        let params = json!({"kind": "atom.ec_transfer"});
        let mut body = json!({"messages": []});
        adapter
            .inject_encode_output(&mut body, params.clone())
            .unwrap();
        assert_eq!(body["ec_transfer_params"], params);
        let mut decode = body.clone();
        adapter
            .inject_decode_fields(&mut decode, &pair_ctx(true))
            .unwrap();
        assert!(decode.get("ec_transfer_params").is_none(), "{decode}");
    }

    #[test]
    fn other_backends_run_no_encode_step() {
        use super::super::backend::{sglang::SglangAdapter, vllm::VllmAdapter};
        let body = json!({"messages": []});
        let adapters: [&dyn BackendAdapter; 2] =
            [&SglangAdapter, &VllmAdapter::new(Arc::default())];
        for adapter in adapters {
            assert!(adapter
                .encode_request(&body, "/v1/chat/completions", 1)
                .is_none());
        }
    }
}

mod g_error {
    use std::sync::Arc;

    use super::super::planner::DefaultPlanner;
    use super::super::test_support::*;
    use super::super::traits::{PdPlanner, PolicySource, WorkerSource};
    use super::super::types::{AdapterError, PlacementError};
    use crate::policies::LoadBalancingPolicy;

    fn make_planner(src: MockWorkerSource, policies: MockPolicySource) -> DefaultPlanner {
        DefaultPlanner::new(
            Arc::new(src) as Arc<dyn WorkerSource>,
            Arc::new(policies) as Arc<dyn PolicySource>,
        )
    }

    #[tokio::test]
    async fn test_no_workers_triggered_by_empty_registry_and_no_model() {
        let planner = make_planner(MockWorkerSource::new(), MockPolicySource::new());
        let err = planner
            .plan(&make_descriptor(None, None, None, None))
            .await
            .unwrap_err();
        assert_eq!(err, PlacementError::NoWorkers);
    }

    #[tokio::test]
    async fn test_no_available_workers_triggered_by_all_unhealthy() {
        let w = make_regular_http("http://w:8000", "m");
        w.set_healthy(false);
        let planner = make_planner(
            MockWorkerSource::new().add_worker(w),
            MockPolicySource::new(),
        );
        let err = planner
            .plan(&make_descriptor(Some("m"), None, None, None))
            .await
            .unwrap_err();
        assert_eq!(err, PlacementError::NoAvailableWorkers);
    }

    #[tokio::test]
    async fn test_no_prefill_workers_triggered_in_pd_path() {
        let src = MockWorkerSource::new().add_worker(make_decode_http("http://d:8000", "m"));
        let planner = make_planner(src, MockPolicySource::new());
        let err = planner
            .plan(&make_descriptor(Some("m"), None, None, None))
            .await
            .unwrap_err();
        assert_eq!(err, PlacementError::NoPrefillWorkers);
    }

    #[tokio::test]
    async fn test_no_decode_workers_triggered_in_pd_path() {
        let src =
            MockWorkerSource::new().add_worker(make_prefill_http("http://p:8000", "m", Some(8998)));
        let planner = make_planner(src, MockPolicySource::new());
        let err = planner
            .plan(&make_descriptor(Some("m"), None, None, None))
            .await
            .unwrap_err();
        assert_eq!(err, PlacementError::NoDecodeWorkers);
    }

    #[tokio::test]
    async fn test_policy_returned_none_triggered_by_always_none_policy() {
        let policies = MockPolicySource::new()
            .with_regular(Arc::new(AlwaysNonePolicy) as Arc<dyn LoadBalancingPolicy>);
        let planner = make_planner(
            MockWorkerSource::new().add_worker(make_regular_http("http://w:8000", "m")),
            policies,
        );
        let err = planner
            .plan(&make_descriptor(Some("m"), None, None, None))
            .await
            .unwrap_err();
        assert_eq!(err, PlacementError::PolicyReturnedNone);
    }

    #[tokio::test]
    async fn test_model_not_found_triggered_when_model_id_unknown() {
        let src =
            MockWorkerSource::new().add_worker(make_regular_http("http://w:8000", "m_present"));
        let planner = make_planner(src, MockPolicySource::new());
        let err = planner
            .plan(&make_descriptor(Some("m_missing"), None, None, None))
            .await
            .unwrap_err();
        assert_eq!(
            err,
            PlacementError::ModelNotFound {
                model_id: "m_missing".to_string()
            }
        );
    }

    #[tokio::test]
    async fn test_no_available_workers_in_pd_path_when_all_unhealthy() {
        let p = make_prefill_http("http://p:8000", "m", Some(8998));
        let d = make_decode_http("http://d:8000", "m");
        p.set_healthy(false);
        d.set_healthy(false);
        let src = MockWorkerSource::new().add_worker(p).add_worker(d);
        let planner = make_planner(src, MockPolicySource::new());

        let err = planner
            .plan(&make_descriptor(Some("m"), None, None, None))
            .await
            .unwrap_err();
        assert_eq!(err, PlacementError::NoAvailableWorkers);
    }

    #[test]
    fn test_adapter_errors_map_to_5xx_response() {
        let body_not_object = AdapterError::BodyNotObject;
        let bootstrap_missing = AdapterError::BootstrapAddrMissing {
            prefill_url: "http://p:8000".to_string(),
        };
        let engine_missing = AdapterError::EngineIdMissing {
            prefill_url: "http://p:8000".to_string(),
            dp_rank: 2,
        };
        let ctx_mismatch = AdapterError::CtxTypeMismatch;

        assert!(!format!("{}", body_not_object).is_empty());
        assert!(format!("{}", bootstrap_missing).contains("http://p:8000"));
        assert!(format!("{}", engine_missing).contains("2"));
        assert!(!format!("{}", ctx_mismatch).is_empty());
    }

    #[test]
    fn test_error_display_includes_key_fields() {
        let model_not_found = PlacementError::ModelNotFound {
            model_id: "m_xyz".to_string(),
        };
        assert!(format!("{}", model_not_found).contains("m_xyz"));

        let engine_missing = AdapterError::EngineIdMissing {
            prefill_url: "http://p:8000".to_string(),
            dp_rank: 7,
        };
        let display = format!("{}", engine_missing);
        assert!(
            display.contains("http://p:8000"),
            "missing prefill_url: {}",
            display
        );
        assert!(display.contains('7'), "missing dp_rank: {}", display);
    }
}

mod h_integration {
    #![allow(unused_imports)]

    use super::super::test_support::*;

    #[tokio::test]
    async fn test_http_regular_planner_single_dispatches_to_worker_url() {
        use crate::core::placement::planner::DefaultPlanner;
        use crate::core::placement::traits::PdPlanner;
        use crate::core::placement::types::{PlacementPlan, Protocol, RequestDescriptor};
        use std::sync::Arc;

        let src = MockWorkerSource::new().add_worker(make_regular_http("http://w-1:8000", "m"));
        let policies = MockPolicySource::new();
        let planner = DefaultPlanner::new(Arc::new(src), Arc::new(policies));

        let descriptor = RequestDescriptor {
            model_id: Some("m"),
            protocol: Some(Protocol::Http),
            ..Default::default()
        };

        let plan = planner
            .plan(&descriptor)
            .await
            .expect("plan should succeed");
        match plan {
            PlacementPlan::Single { worker, .. } => {
                assert_eq!(worker.url(), "http://w-1:8000");
            }
            _ => panic!("expected Single"),
        }
    }

    #[tokio::test]
    async fn test_http_regular_no_workers_returns_503() {
        use crate::core::placement::planner::DefaultPlanner;
        use crate::core::placement::traits::PdPlanner;
        use crate::core::placement::types::{PlacementError, Protocol, RequestDescriptor};
        use crate::routers::comm::placement_response::placement_err_to_response;
        use axum::body::to_bytes;
        use axum::http::StatusCode;
        use std::sync::Arc;

        let src = MockWorkerSource::new();
        let policies = MockPolicySource::new();
        let planner = DefaultPlanner::new(Arc::new(src), Arc::new(policies));

        let descriptor = RequestDescriptor {
            model_id: None,
            protocol: Some(Protocol::Http),
            ..Default::default()
        };

        let err = planner
            .plan(&descriptor)
            .await
            .expect_err("plan should fail");
        assert_eq!(err, PlacementError::NoWorkers);

        let resp = placement_err_to_response(err, None);
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        let body = to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
        let body_str = std::str::from_utf8(&body).unwrap();
        assert!(
            body_str.contains("no_workers"),
            "expected body to contain 'no_workers', got: {}",
            body_str
        );
    }

    #[tokio::test]
    async fn test_http_regular_model_not_found_returns_503_with_model_name() {
        use crate::core::placement::planner::DefaultPlanner;
        use crate::core::placement::traits::PdPlanner;
        use crate::core::placement::types::{PlacementError, Protocol, RequestDescriptor};
        use crate::routers::comm::placement_response::placement_err_to_response;
        use axum::body::to_bytes;
        use axum::http::StatusCode;
        use std::sync::Arc;

        let src =
            MockWorkerSource::new().add_worker(make_regular_http("http://w-other:8000", "other"));
        let policies = MockPolicySource::new();
        let planner = DefaultPlanner::new(Arc::new(src), Arc::new(policies));

        let descriptor = RequestDescriptor {
            model_id: Some("requested_model"),
            protocol: Some(Protocol::Http),
            ..Default::default()
        };

        let err = planner
            .plan(&descriptor)
            .await
            .expect_err("plan should fail");
        assert_eq!(
            err,
            PlacementError::ModelNotFound {
                model_id: "requested_model".to_string()
            }
        );

        let resp = placement_err_to_response(err, Some("requested_model"));
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        let body = to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
        let body_str = std::str::from_utf8(&body).unwrap();
        assert!(
            body_str.contains("requested_model"),
            "expected body to contain 'requested_model', got: {}",
            body_str
        );
    }

    #[tokio::test]
    async fn test_grpc_stage_planner_err_returns_service_unavailable() {
        use crate::core::placement::types::PlacementError;
        use crate::routers::comm::placement_response::placement_err_to_response;
        use axum::body::to_bytes;
        use axum::http::StatusCode;

        let resp =
            placement_err_to_response(PlacementError::NoAvailableWorkers, Some("test_model"));
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        let body = to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
        let body_str = std::str::from_utf8(&body).unwrap();
        assert!(
            body_str.contains("test_model"),
            "expected body to mention model_id, got: {}",
            body_str
        );
    }

    #[tokio::test]
    async fn test_http_pd_sglang_dual_dispatch_to_prefill_and_decode() {
        use crate::core::placement::backend::sglang::SglangAdapter;
        use crate::core::placement::backend::BackendAdapter;
        use crate::core::placement::planner::DefaultPlanner;
        use crate::core::placement::traits::PdPlanner;
        use crate::core::placement::types::{PlacementPlan, Protocol, RequestDescriptor};
        use serde_json::json;
        use std::sync::Arc;

        let prefill = make_prefill_http("http://prefill-1:8000", "m", Some(8998));
        let decode = make_decode_http("http://decode-1:8000", "m");
        let src = MockWorkerSource::new()
            .add_worker(prefill.clone())
            .add_worker(decode.clone());
        let policies = MockPolicySource::new();
        let planner = DefaultPlanner::new(Arc::new(src), Arc::new(policies));

        let descriptor = RequestDescriptor {
            model_id: Some("m"),
            protocol: Some(Protocol::Http),
            ..Default::default()
        };
        let plan = planner.plan(&descriptor).await.expect("plan");
        let (p, d) = match plan {
            PlacementPlan::Pair {
                prefill, decode, ..
            } => (prefill, decode),
            _ => panic!("expected Pair"),
        };
        assert_eq!(p.url(), "http://prefill-1:8000");
        assert_eq!(d.url(), "http://decode-1:8000");

        let adapter = SglangAdapter;
        let ctx = adapter
            .prepare_pair(p.as_ref(), d.as_ref())
            .expect("prepare");
        let mut prefill_body = json!({"prompt": "hello"});
        let mut decode_body = prefill_body.clone();
        adapter
            .inject_prefill_fields(&mut prefill_body, &ctx)
            .unwrap();
        adapter
            .inject_decode_fields(&mut decode_body, &ctx)
            .unwrap();
        assert_eq!(prefill_body["bootstrap_host"], json!("prefill-1"));
        assert_eq!(prefill_body["bootstrap_port"], json!(8998));
        assert!(prefill_body["bootstrap_room"].is_u64());
        assert_eq!(decode_body, json!({"prompt": "hello"}));
    }

    #[tokio::test]
    async fn test_http_pd_vllm_pair_uses_shared_transfer_id() {
        use crate::core::placement::backend::vllm::{VllmAdapter, VllmPrefillInfo};
        use crate::core::placement::backend::BackendAdapter;
        use crate::core::placement::planner::DefaultPlanner;
        use crate::core::placement::traits::PdPlanner;
        use crate::core::placement::types::{PlacementPlan, Protocol, RequestDescriptor};
        use serde_json::json;
        use std::collections::HashMap;
        use std::sync::Arc;

        let prefill_url = "http://prefill-1:8000";
        let prefill = make_prefill_http(prefill_url, "m", None);
        let decode = make_decode_http("http://decode-1:8000", "m");
        let src = MockWorkerSource::new()
            .add_worker(prefill.clone())
            .add_worker(decode.clone());
        let policies = MockPolicySource::new();
        let planner = DefaultPlanner::new(Arc::new(src), Arc::new(policies));

        let descriptor = RequestDescriptor {
            model_id: Some("m"),
            protocol: Some(Protocol::Http),
            ..Default::default()
        };
        let plan = planner.plan(&descriptor).await.expect("plan");
        let (p, d) = match plan {
            PlacementPlan::Pair {
                prefill, decode, ..
            } => (prefill, decode),
            _ => panic!("expected Pair"),
        };

        let mut bootstrap_addrs = HashMap::new();
        bootstrap_addrs.insert(prefill_url.to_string(), "http://10.0.0.1:9000".to_string());
        let mut engine_ids = HashMap::new();
        let mut per_rank = HashMap::new();
        per_rank.insert(0usize, "engine-xyz".to_string());
        engine_ids.insert(prefill_url.to_string(), per_rank);
        let info = Arc::new(VllmPrefillInfo {
            bootstrap_addrs,
            engine_ids,
        });
        let adapter = VllmAdapter::new(info);
        let ctx = adapter
            .prepare_pair(p.as_ref(), d.as_ref())
            .expect("prepare");

        let mut prefill_body = json!({"prompt": "hi"});
        let mut decode_body = prefill_body.clone();
        adapter
            .inject_prefill_fields(&mut prefill_body, &ctx)
            .unwrap();
        adapter
            .inject_decode_fields(&mut decode_body, &ctx)
            .unwrap();

        let prefill_kv = &prefill_body["kv_transfer_params"];
        let decode_kv = &decode_body["kv_transfer_params"];
        assert_eq!(prefill_kv["do_remote_decode"], json!(true));
        assert_eq!(prefill_kv["do_remote_prefill"], json!(false));
        assert_eq!(decode_kv["do_remote_decode"], json!(false));
        assert_eq!(decode_kv["do_remote_prefill"], json!(true));
        assert_eq!(decode_kv["remote_engine_id"], json!("engine-xyz"));
        let pid = prefill_kv["transfer_id"].as_str().unwrap();
        let did = decode_kv["transfer_id"].as_str().unwrap();
        assert_eq!(pid, did);
    }

    #[tokio::test]
    async fn test_http_pd_sglang_batch_writes_length_n_arrays() {
        use crate::core::placement::backend::sglang::SglangAdapter;
        use crate::core::placement::backend::BackendAdapter;
        use crate::core::placement::planner::DefaultPlanner;
        use crate::core::placement::traits::PdPlanner;
        use crate::core::placement::types::{PlacementPlan, Protocol, RequestDescriptor};
        use serde_json::json;
        use std::sync::Arc;

        let prefill = make_prefill_http("http://prefill-1:8000", "m", Some(8998));
        let decode = make_decode_http("http://decode-1:8000", "m");
        let src = MockWorkerSource::new()
            .add_worker(prefill)
            .add_worker(decode);
        let policies = MockPolicySource::new();
        let planner = DefaultPlanner::new(Arc::new(src), Arc::new(policies));

        let descriptor = RequestDescriptor {
            model_id: Some("m"),
            protocol: Some(Protocol::Http),
            ..Default::default()
        };
        let (p, d) = match planner.plan(&descriptor).await.expect("plan") {
            PlacementPlan::Pair {
                prefill, decode, ..
            } => (prefill, decode),
            _ => panic!("expected Pair"),
        };

        let adapter = SglangAdapter;
        let ctx = adapter.prepare_pair(p.as_ref(), d.as_ref()).unwrap();
        let mut body = json!({"prompt": ["a", "b", "c"]});
        adapter
            .inject_batch_prefill_fields(&mut body, &ctx, 3)
            .unwrap();
        assert_eq!(body["bootstrap_host"].as_array().unwrap().len(), 3);
        assert_eq!(body["bootstrap_port"].as_array().unwrap().len(), 3);
        assert_eq!(body["bootstrap_room"].as_array().unwrap().len(), 3);
    }

    #[tokio::test]
    async fn test_http_pd_retry_preserves_text_headers_tokens() {
        use crate::core::placement::planner::DefaultPlanner;
        use crate::core::placement::traits::PdPlanner;
        use crate::core::placement::types::{PlacementPlan, Protocol, RequestDescriptor};
        use http::HeaderMap;
        use std::sync::Arc;

        let prefill = make_prefill_http("http://prefill-1:8000", "m", Some(8998));
        let decode = make_decode_http("http://decode-1:8000", "m");
        let src = MockWorkerSource::new()
            .add_worker(prefill)
            .add_worker(decode);
        let recording = Arc::new(RecordingPolicy::round_robin());
        let policies = MockPolicySource::new()
            .with_prefill(recording.clone())
            .with_decode(recording.clone());
        let planner = DefaultPlanner::new(Arc::new(src), Arc::new(policies));

        let mut headers = HeaderMap::new();
        headers.insert("x-trace", "abc".parse().unwrap());
        let tokens = vec![10u32, 20, 30];
        let descriptor = RequestDescriptor {
            model_id: Some("m"),
            protocol: Some(Protocol::Http),
            text: Some("hello"),
            tokens: Some(&tokens),
            headers: Some(&headers),
            stream: false,
            ..Default::default()
        };

        for _ in 0..2 {
            let plan = planner.plan(&descriptor).await.expect("plan");
            assert!(matches!(plan, PlacementPlan::Pair { .. }));
        }

        let calls = recording.calls();
        assert_eq!(calls.len(), 4);
        for call in &calls {
            assert_eq!(call.request_text.as_deref(), Some("hello"));
            assert_eq!(call.tokens.as_deref(), Some(&[10u32, 20, 30][..]));
            assert_eq!(
                call.headers.as_ref().and_then(|h| h.get("x-trace")),
                Some(&"abc".parse().unwrap())
            );
        }
    }
}

mod i_route_metrics {
    use std::sync::Arc;

    use super::super::planner::DefaultPlanner;
    use super::super::policy_apply::apply_policy;
    use super::super::test_support::*;
    use super::super::traits::{PdPlanner, PolicySource, WorkerSource};
    use super::super::types::PlacementError;
    use crate::core::Worker;
    use crate::policies::{LeastLoadPolicy, LoadBalancingPolicy, PolicyFactory};

    const POLICIES: [&str; 9] = [
        "random",
        "round_robin",
        "dp_sticky",
        "power_of_two",
        "cache_aware",
        "prefix_hash",
        "agentic",
        "least_load",
        "share_cache",
    ];

    /// `least_load` is not available by name: a label policy never reserves decode load.
    fn policy(name: &str) -> Arc<dyn LoadBalancingPolicy> {
        match name {
            "least_load" => Arc::new(LeastLoadPolicy::default()),
            _ => PolicyFactory::create_by_name(name, &Default::default(), None).unwrap(),
        }
    }

    fn unhealthy(worker: Arc<dyn Worker>) -> Arc<dyn Worker> {
        worker.set_healthy(false);
        worker
    }

    /// Sum of the samples of `metric` whose labels include every one of `labels`.
    fn total(rendered: &str, metric: &str, labels: &[&str]) -> f64 {
        rendered
            .lines()
            .filter(|line| {
                line.starts_with(metric) && labels.iter().all(|label| line.contains(label))
            })
            .map(|line| line.rsplit_once(' ').unwrap().1.parse::<f64>().unwrap())
            .sum()
    }

    #[tokio::test]
    async fn every_policy_records_one_decision_per_selection() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let candidates = [
            make_regular_http("http://w1:8000", "m"),
            make_regular_http("http://w2:8000", "m"),
        ];
        let tokens = [1, 2, 3];
        let descriptor = make_descriptor(Some("m"), Some("hello"), Some(&tokens), None);

        for name in POLICIES {
            let policy = policy(name);
            apply_policy(&candidates, policy.as_ref(), &descriptor, None)
                .await
                .unwrap();
        }

        let rendered = handle.render();
        for name in POLICIES {
            let labels = [r#"pool="regular""#, &format!("policy=\"{name}\"")];
            for metric in [
                "mesh_route_branch_total{",
                "mesh_route_selected_worker_active_requests_count{",
            ] {
                assert_eq!(
                    total(&rendered, metric, &labels),
                    1.0,
                    "{name} {metric}\n{rendered}"
                );
            }
            // The load before the request, also of a policy that counts the request
            // on its worker when it selects it.
            let loads = "mesh_route_selected_worker_active_requests_sum{";
            assert_eq!(total(&rendered, loads, &labels), 0.0, "{name}\n{rendered}");
        }
    }

    #[tokio::test]
    async fn a_selection_without_healthy_candidates_counts_once_in_its_pool() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let candidates = [
            unhealthy(make_prefill_http("http://p1:8000", "m", None)),
            unhealthy(make_prefill_http("http://p2:8000", "m", None)),
        ];
        let tokens = [1, 2, 3];
        let descriptor = make_descriptor(Some("m"), Some("hello"), Some(&tokens), None);

        for name in POLICIES {
            let policy = policy(name);
            let err = apply_policy(&candidates, policy.as_ref(), &descriptor, None)
                .await
                .unwrap_err();
            assert_eq!(err, PlacementError::PolicyReturnedNone, "{name}");
        }

        let rendered = handle.render();
        for name in POLICIES {
            let policy = format!("policy=\"{name}\"");
            let failure = [
                r#"pool="prefill""#,
                policy.as_str(),
                r#"branch="no_healthy_workers""#,
            ];
            let branches = "mesh_route_branch_total{";
            assert_eq!(
                total(&rendered, branches, &failure),
                1.0,
                "{name}\n{rendered}"
            );
            assert_eq!(
                total(&rendered, branches, &[&policy]),
                1.0,
                "{name}\n{rendered}"
            );
            let samples = "mesh_route_selected_worker_active_requests_count{";
            assert_eq!(
                total(&rendered, samples, &[&policy]),
                0.0,
                "{name}\n{rendered}"
            );
        }
    }

    #[tokio::test]
    async fn a_pool_without_candidates_counts_once_as_no_healthy_workers() {
        let cases = [
            (
                "regular",
                MockWorkerSource::new()
                    .add_worker(unhealthy(make_regular_http("http://r1:8000", "m")))
                    .add_worker(unhealthy(make_regular_http("http://r2:8000", "m"))),
                PlacementError::NoAvailableWorkers,
            ),
            (
                "prefill",
                MockWorkerSource::new()
                    .add_worker(unhealthy(make_prefill_http("http://p:8000", "m", None)))
                    .add_worker(make_decode_http("http://d:8000", "m")),
                PlacementError::NoAvailableWorkers,
            ),
            (
                "decode",
                MockWorkerSource::new()
                    .add_worker(make_prefill_http("http://p:8000", "m", None))
                    .add_worker(unhealthy(make_decode_http("http://d:8000", "m"))),
                PlacementError::NoAvailableWorkers,
            ),
            (
                "prefill",
                MockWorkerSource::new().add_worker(make_decode_http("http://d:8000", "m")),
                PlacementError::NoPrefillWorkers,
            ),
            (
                "decode",
                MockWorkerSource::new().add_worker(make_prefill_http("http://p:8000", "m", None)),
                PlacementError::NoDecodeWorkers,
            ),
        ];

        for (pool, workers, expected) in cases {
            let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
            let handle = recorder.handle();
            let _recorder = metrics::set_default_local_recorder(&recorder);
            let planner = DefaultPlanner::new(
                Arc::new(workers) as Arc<dyn WorkerSource>,
                Arc::new(MockPolicySource::new()) as Arc<dyn PolicySource>,
            );

            let err = planner
                .plan(&make_descriptor(Some("m"), None, None, None))
                .await
                .unwrap_err();
            assert_eq!(err, expected, "{pool}");
            let rendered = handle.render();
            let branches: Vec<_> = rendered
                .lines()
                .filter(|line| line.starts_with("mesh_route_branch_total{"))
                .collect();
            let line = format!(
                r#"mesh_route_branch_total{{pool="{pool}",policy="round_robin",branch="no_healthy_workers"}} 1"#
            );
            assert_eq!(branches, [line.as_str()], "{expected:?}");
        }
    }
}
