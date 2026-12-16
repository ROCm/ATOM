//! Sampled `Selected worker` log of the routing decisions behind each dispatch,
//! and the router's cache estimate that the response's usage is reconciled with,
//! and the count of the tokens the selected worker's device cache lacks.
//!
//! While `--route-log-sample-rate` is above 0, inference requests pass through
//! [`scope`], and a sampled request gets a trace. Policies select and routers
//! dispatch on the request task, so both reach the trace through a task-local
//! instead of the placement API. Work spawned off the request task, such as the
//! detached Mooncake prefill, takes the trace and the request span along with
//! [`carry`], and the request's decision record and the count of a leg it has still
//! to send. The HTTP routers run each request's attempts in [`estimated`], whatever
//! the sample rate.

use std::{
    cell::{Cell, RefCell},
    future::Future,
    sync::Arc,
};

use axum::{
    extract::{Request, State},
    http::HeaderMap,
    middleware::Next,
    response::Response,
};
use rand::Rng;
use tracing::{info, Instrument};

use crate::{
    core::Worker,
    observability::{
        decision_record,
        metrics::{metrics_labels, MeshMetrics},
        ttft,
    },
    policies::{MissTokens, ShadowPick},
};

/// Request header that logs the routing decisions of one request while the
/// sample rate is above 0.
pub const ROUTE_TRACE_HEADER: &str = "x-mesh-route-trace";

tokio::task_local! {
    static TRACE: RouteTrace;
    static ESTIMATE: RefCell<Option<Estimate>>;
}

/// What the latest selection in the pool that computes the prompt expects of the
/// worker it selected.
struct Estimate {
    worker: Arc<dyn Worker>,
    hit_ratio: Option<f64>,
    /// The tokens its device cache lacks, until the leg is sent and they are counted.
    miss: Option<MissTokens>,
}

/// Latest policy selection per pool; retries replace it.
#[derive(Default)]
struct RouteTrace {
    selections: RefCell<Vec<Selection>>,
    /// The request's media items, as the planner received them.
    media_count: Cell<usize>,
}

#[derive(Clone)]
struct Selection {
    pool: &'static str,
    policy: &'static str,
    url: String,
    /// Router-tracked active requests on the worker when the policy selected it.
    active_requests: usize,
    branch: &'static str,
    match_ratio: Option<f64>,
    /// The pick of the pool's shadow policy, when it has one.
    shadow: Option<ShadowSelection>,
}

/// What a pool's shadow policy would have selected, beside the live selection.
#[derive(Clone)]
struct ShadowSelection {
    /// The shadow policy, and each policy's cost of its own pick when it has one.
    pick: ShadowPick,
    /// The worker; none when the shadow selected none.
    url: Option<String>,
}

/// Clients can send the header, so it only applies once the operator enables sampling.
fn should_log(headers: &HeaderMap, rate: f64) -> bool {
    rate > 0.0 && (headers.contains_key(ROUTE_TRACE_HEADER) || rand::rng().random::<f64>() < rate)
}

pub(crate) async fn scope(State(rate): State<f64>, request: Request, next: Next) -> Response {
    if should_log(request.headers(), rate) {
        TRACE.scope(RouteTrace::default(), next.run(request)).await
    } else {
        next.run(request).await
    }
}

/// Runs `future` in the current request span and, for a sampled request, with a
/// copy of its decisions, wherever the future is spawned. A request whose
/// decisions are recorded stays so. A selection whose leg the request has not sent
/// goes along with the tokens its worker lacks, which the work counts if it sends
/// the leg. The estimate the response is reconciled with stays the request task's.
pub(crate) fn carry<F: Future>(future: F) -> impl Future<Output = F::Output> {
    let future = decision_record::carry(future);
    let trace = TRACE
        .try_with(|trace| (trace.selections.borrow().clone(), trace.media_count.get()))
        .ok();
    let unsent = ESTIMATE.try_with(|estimate| {
        let mut estimate = estimate.borrow_mut();
        let selected = estimate.as_mut()?;
        let miss = selected.miss.take()?;
        Some(Estimate {
            worker: selected.worker.clone(),
            hit_ratio: None,
            miss: Some(miss),
        })
    });
    let unsent = unsent.ok().flatten();
    let future = async move {
        match trace {
            Some((selections, media_count)) => {
                let trace = RouteTrace {
                    selections: RefCell::new(selections),
                    media_count: Cell::new(media_count),
                };
                TRACE.scope(trace, future).await
            }
            None => future.await,
        }
    };
    async move {
        match unsent {
            Some(unsent) => ESTIMATE.scope(RefCell::new(Some(unsent)), future).await,
            None => future.await,
        }
    }
    .instrument(tracing::Span::current())
}

/// Keeps the request's media count for the selections the planner logs.
pub(crate) fn record_media_count(media_count: usize) {
    let _ = TRACE.try_with(|trace| trace.media_count.set(media_count));
}

/// Keeps the decision of a policy selection until the router dispatches it.
pub(crate) fn record_selection(
    pool: &'static str,
    policy: &'static str,
    worker: Option<&Arc<dyn Worker>>,
    branch: &'static str,
    match_ratio: Option<f64>,
) {
    let _ = TRACE.try_with(|trace| {
        let Some(worker) = worker else {
            let media_count = trace.media_count.get();
            info!(target: "mesh::route", pool, policy, branch, media_count, "No worker selected");
            return;
        };
        let mut selections = trace.selections.borrow_mut();
        selections.retain(|selection| selection.pool != pool);
        selections.push(Selection {
            pool,
            policy,
            url: worker.url().to_string(),
            active_requests: worker.load(),
            branch,
            match_ratio,
            shadow: None,
        });
    });
}

/// Keeps what the pool's shadow policy would have selected with the selection the
/// live policy just made in `pool`; `worker` is none when it would have selected
/// none.
pub(crate) fn record_shadow(
    pool: &'static str,
    pick: ShadowPick,
    worker: Option<&Arc<dyn Worker>>,
) {
    let _ = TRACE.try_with(|trace| {
        let mut selections = trace.selections.borrow_mut();
        if let Some(selection) = selections.iter_mut().find(|s| s.pool == pool) {
            let url = worker.map(|worker| worker.url().to_string());
            selection.shadow = Some(ShadowSelection { pick, url });
        }
    });
}

/// Runs the attempts of one routed request, and returns the cache hit ratio its
/// last selection expected on the worker that computes the prompt, unless the
/// request went to another worker.
pub(crate) async fn estimated<F: Future>(attempts: F) -> (F::Output, Option<f64>) {
    ESTIMATE
        .scope(RefCell::new(None), async {
            let output = attempts.await;
            let estimate = ESTIMATE.with(|estimate| estimate.take());
            (output, estimate.and_then(|estimate| estimate.hit_ratio))
        })
        .await
}

fn computes_prompt(pool: &'static str) -> bool {
    matches!(
        pool,
        metrics_labels::WORKER_REGULAR | metrics_labels::WORKER_PREFILL
    )
}

/// Keeps what a selection in the pool that computes the prompt expects of its
/// worker: the hit ratio, and the tokens its device cache lacks. A retry replaces it.
pub(crate) fn record_estimate(
    pool: &'static str,
    worker: Option<&Arc<dyn Worker>>,
    hit_ratio: Option<f64>,
    miss: Option<MissTokens>,
) {
    if !computes_prompt(pool) {
        return;
    }
    let _ = ESTIMATE.try_with(|estimate| {
        let expects = hit_ratio.is_some() || miss.is_some();
        *estimate.borrow_mut() = worker.filter(|_| expects).map(|worker| Estimate {
            worker: worker.clone(),
            hit_ratio,
            miss,
        });
    });
}

/// Records the worker a request is sent to after rank mapping and when, and writes
/// the leg's row of the decision record.
pub(crate) fn record_dispatch(pool: &'static str, worker: &Arc<dyn Worker>) {
    ttft::dispatched();
    MeshMetrics::record_selected_dp_rank(pool, worker.base_url(), worker.dp_rank());
    if computes_prompt(pool) {
        let _ = ESTIMATE.try_with(|estimate| {
            let mut estimate = estimate.borrow_mut();
            let Some(selected) = estimate.as_mut() else {
                return;
            };
            // DP ranks keep separate KV caches: of a request sent to another rank than
            // the selected one, the router cannot tell what that rank's cache lacks,
            // and the request loses the estimate.
            let remapped = selected.worker.url() != worker.url();
            if let Some(miss) = selected.miss.take() {
                let miss = match remapped {
                    true => MissTokens::unknown(miss.prompt as usize),
                    false => miss,
                };
                MeshMetrics::record_route_miss_tokens(pool, &miss);
            }
            if remapped {
                *estimate = None;
            }
        });
    }
    let _ = TRACE.try_with(|trace| {
        let selections = trace.selections.borrow();
        let selection = selections.iter().find(|selection| selection.pool == pool);
        let shadow = selection.and_then(|selection| selection.shadow.as_ref());
        info!(
            target: "mesh::route",
            pool,
            policy = selection.map(|selection| selection.policy),
            branch = selection.map(|selection| selection.branch),
            worker = worker.base_url(),
            dp_rank = worker.dp_rank(),
            remapped_from = selection
                .filter(|selection| selection.url != worker.url())
                .map(|selection| selection.url.as_str()),
            match_ratio = selection.and_then(|selection| selection.match_ratio),
            active_requests = selection.map(|selection| selection.active_requests),
            shadow_policy = shadow.map(|shadow| shadow.pick.policy),
            shadow_worker = shadow.and_then(|shadow| shadow.url.as_deref()),
            shadow_branch = shadow.map(|shadow| shadow.pick.branch),
            cost_live = shadow.and_then(|shadow| shadow.pick.cost_live),
            cost_shadow = shadow.and_then(|shadow| shadow.pick.cost_shadow),
            media_count = trace.media_count.get(),
            "Selected worker"
        );
    });
    decision_record::dispatched(pool, worker);
}

#[cfg(test)]
mod tests {
    use std::io;

    use axum::{body::Body, routing::get, Router};
    use tower::ServiceExt;

    use super::*;
    use crate::core::{BasicWorkerBuilder, DPAwareWorkerBuilder, WorkerType};

    #[derive(Clone, Default)]
    struct Capture(Arc<std::sync::Mutex<Vec<u8>>>);

    impl io::Write for Capture {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for Capture {
        type Writer = Self;

        fn make_writer(&'a self) -> Self::Writer {
            self.clone()
        }
    }

    impl Capture {
        fn text(&self) -> String {
            String::from_utf8(self.0.lock().unwrap().clone()).unwrap()
        }
    }

    fn prefill_rank(rank: usize) -> Arc<dyn Worker> {
        Arc::new(
            DPAwareWorkerBuilder::new("http://prefill:8000", rank, 2)
                .worker_type(WorkerType::Prefill {
                    bootstrap_port: None,
                })
                .build(),
        )
    }

    async fn logs(sampled: bool, run: impl Future<Output = ()>) -> String {
        let capture = Capture::default();
        let subscriber = tracing_subscriber::fmt()
            .with_writer(capture.clone())
            .with_ansi(false)
            .finish();
        let _subscriber = tracing::subscriber::set_default(subscriber);
        if sampled {
            TRACE.scope(RouteTrace::default(), run).await;
        } else {
            run.await;
        }
        capture.text()
    }

    #[test]
    fn header_forces_the_log_only_while_sampling() {
        let mut headers = HeaderMap::new();
        assert!(!should_log(&headers, 0.0));
        assert!(should_log(&headers, 1.0));
        headers.insert(ROUTE_TRACE_HEADER, "1".parse().unwrap());
        assert!(!should_log(&headers, 0.0));
        assert!(should_log(&headers, f64::MIN_POSITIVE));
    }

    #[tokio::test]
    async fn only_sampled_requests_get_a_trace() {
        let cases = [
            (1.0, false, "true"),
            (f64::MIN_POSITIVE, true, "true"),
            (f64::MIN_POSITIVE, false, "false"),
        ];
        for (rate, header, traced) in cases {
            let app = Router::new()
                .route(
                    "/",
                    get(|| async { TRACE.try_with(|_| ()).is_ok().to_string() }),
                )
                .layer(axum::middleware::from_fn_with_state(rate, scope));
            let mut request = Request::builder().uri("/");
            if header {
                request = request.header(ROUTE_TRACE_HEADER, "1");
            }

            let response = app
                .oneshot(request.body(Body::empty()).unwrap())
                .await
                .unwrap();
            let body = axum::body::to_bytes(response.into_body(), 64)
                .await
                .unwrap();
            assert_eq!(&body[..], traced.as_bytes(), "rate {rate} header {header}");
        }
    }

    #[test]
    fn dispatch_counts_the_rank_after_mapping() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let regular: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://regular:8000")
                .worker_type(WorkerType::Regular)
                .build(),
        );

        metrics::with_local_recorder(&recorder, || {
            record_dispatch("prefill", &prefill_rank(1));
            record_dispatch("regular", &regular);
        });

        let rendered = handle.render();
        for line in [
            r#"mesh_selected_dp_rank_total{pool="prefill",worker="http://prefill:8000",dp_rank="1"} 1"#,
            r#"mesh_selected_dp_rank_total{pool="regular",worker="http://regular:8000",dp_rank="none"} 1"#,
        ] {
            assert!(rendered.contains(line), "missing {line} in\n{rendered}");
        }
    }

    #[tokio::test]
    async fn the_estimate_follows_the_last_prompt_selection_until_a_remap() {
        let worker = |url: &str, worker_type| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .worker_type(worker_type)
                    .build(),
            )
        };
        let regular = worker("http://regular:8000", WorkerType::Regular);
        let decode = worker("http://decode:8000", WorkerType::Decode);

        let (_, kept) = estimated(async {
            record_estimate("prefill", Some(&prefill_rank(0)), Some(0.5), None);
            record_estimate("decode", Some(&decode), Some(0.9), None);
            record_dispatch("prefill", &prefill_rank(0));
            record_dispatch("decode", &decode);
        })
        .await;
        let (_, remapped) = estimated(async {
            record_estimate("prefill", Some(&prefill_rank(0)), Some(0.5), None);
            record_dispatch("prefill", &prefill_rank(1));
        })
        .await;
        let (_, retried) = estimated(async {
            record_estimate("regular", Some(&regular), Some(0.5), None);
            record_estimate("regular", Some(&regular), None, None);
            record_dispatch("regular", &regular);
        })
        .await;
        assert_eq!((kept, remapped, retried), (Some(0.5), None, None));
        // Outside `estimated` there is nothing to keep.
        record_estimate("regular", Some(&regular), Some(0.5), None);
        record_dispatch("regular", &regular);
    }

    /// The prefill leg of a vLLM Mooncake pair is sent from a task the request spawns.
    /// The estimate that the response's usage is reconciled with stays the request
    /// task's own: no dispatch of spawned work clears it.
    #[tokio::test]
    async fn a_leg_sent_from_spawned_work_leaves_the_requests_estimate_as_it_is() {
        for miss in [None, Some(MissTokens::unknown(100))] {
            let (_, kept) = estimated(async {
                record_estimate("prefill", Some(&prefill_rank(0)), Some(0.5), miss);
                let remapped = carry(async { record_dispatch("prefill", &prefill_rank(1)) });
                tokio::spawn(remapped).await.unwrap();
            })
            .await;
            assert_eq!(kept, Some(0.5), "with {miss:?}");
        }
    }

    #[tokio::test]
    async fn the_tokens_a_selected_worker_lacks_are_counted_when_its_leg_is_sent() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let worker = |url: &str, worker_type| -> Arc<dyn Worker> {
            let worker = BasicWorkerBuilder::new(url).worker_type(worker_type);
            Arc::new(worker.build())
        };
        let regular = worker("http://regular:8000", WorkerType::Regular);
        let decode = worker("http://decode:8000", WorkerType::Decode);
        // 35 of the prompt's 100 tokens are on the selected worker's device.
        let miss = Some(MissTokens {
            prompt: 100,
            not_picked: 30,
            store: 20,
            uncached: 10,
            unknown: 5,
        });
        let counted = |pool: &str| -> Vec<u64> {
            let rendered = handle.render();
            let count = |reason: &str| {
                let series =
                    format!(r#"mesh_route_miss_tokens_total{{pool="{pool}",reason="{reason}"}} "#);
                let line = rendered.lines().find(|line| line.starts_with(&series));
                line.map_or(0, |line| line[series.len()..].parse().unwrap())
            };
            ["not_picked", "store", "uncached", "unknown"]
                .map(count)
                .into()
        };
        estimated(async {
            // A selection counts nothing until its leg is sent, and then once.
            record_estimate("prefill", Some(&prefill_rank(0)), None, miss);
            assert_eq!(counted("prefill"), [0, 0, 0, 0]);
            record_dispatch("prefill", &prefill_rank(0));
            record_dispatch("prefill", &prefill_rank(0));
            assert_eq!(counted("prefill"), [30, 20, 10, 5]);
            // A retry selects again. Sent to another rank, whose cache the selection
            // says nothing of, the whole prompt is unknown.
            record_estimate("prefill", Some(&prefill_rank(0)), Some(0.5), miss);
            record_dispatch("prefill", &prefill_rank(1));
            assert_eq!(counted("prefill"), [30, 20, 10, 105]);
            // Not counted: a selection that is not sent, and a pool that computes no prompt.
            record_estimate("prefill", Some(&prefill_rank(0)), None, miss);
            record_estimate("decode", Some(&decode), None, miss);
            record_dispatch("decode", &decode);
            // Work the request spawns counts its leg if it carries the request along.
            record_estimate("regular", Some(&regular), None, miss);
            let (plain, carried) = (regular.clone(), regular.clone());
            let sent = tokio::spawn(async move { record_dispatch("regular", &plain) });
            sent.await.unwrap();
            assert_eq!(counted("regular"), [0, 0, 0, 0]);
            let sent = tokio::spawn(carry(async move { record_dispatch("regular", &carried) }));
            sent.await.unwrap();
        })
        .await;
        assert_eq!(counted("prefill"), [30, 20, 10, 105]);
        assert_eq!(counted("regular"), [30, 20, 10, 5]);
        assert_eq!(counted("decode"), [0, 0, 0, 0]);
        // Outside the attempts of a routed request nothing is kept, so nothing counted.
        record_estimate("regular", Some(&regular), None, miss);
        record_dispatch("regular", &regular);
        assert_eq!(counted("regular"), [30, 20, 10, 5]);
    }

    #[tokio::test]
    async fn sampled_dispatch_logs_the_decision_and_remap() {
        let run = || {
            let selected = prefill_rank(0);
            record_selection(
                "prefill",
                "cache_aware",
                Some(&selected),
                "affinity",
                Some(0.75),
            );
            record_dispatch("prefill", &prefill_rank(1));
        };

        let sampled = logs(true, async { run() }).await;
        for field in [
            "Selected worker",
            r#"pool="prefill""#,
            r#"policy="cache_aware""#,
            r#"branch="affinity""#,
            r#"worker="http://prefill:8000""#,
            "dp_rank=1",
            r#"remapped_from="http://prefill:8000@0""#,
            "match_ratio=0.75",
            "active_requests=0",
        ] {
            assert!(sampled.contains(field), "missing {field} in\n{sampled}");
        }
        assert!(logs(false, async { run() }).await.is_empty());
    }

    #[tokio::test]
    async fn sampled_dispatch_logs_the_shadow_policys_pick() {
        // The pick of an `agentic` shadow, with the costs if the policies left any.
        let pick = |chosen, costs: Option<(f64, f64)>| ShadowPick {
            policy: "agentic",
            chosen,
            branch: if chosen.is_some() {
                "text_hit"
            } else {
                "no_healthy_workers"
            },
            cost_live: costs.map(|(live, _)| live),
            cost_shadow: costs.map(|(_, shadow)| shadow),
            without: None,
        };
        let dispatched = |shadow: Option<ShadowPick>| {
            logs(true, async move {
                let selected = prefill_rank(0);
                record_selection("prefill", "dp_sticky", Some(&selected), "hit", None);
                if let Some(shadow) = shadow {
                    let chosen = shadow.chosen.map(prefill_rank);
                    record_shadow("prefill", shadow, chosen.as_ref());
                }
                record_dispatch("prefill", &selected);
            })
        };

        let other = dispatched(Some(pick(Some(1), Some((1536.0, 640.5))))).await;
        for field in [
            r#"policy="dp_sticky""#,
            r#"shadow_policy="agentic""#,
            r#"shadow_worker="http://prefill:8000@1""#,
            r#"shadow_branch="text_hit""#,
            "cost_live=1536",
            "cost_shadow=640.5",
        ] {
            assert!(other.contains(field), "missing {field} in\n{other}");
        }
        // A shadow that selected none names no worker, costs the policies did not leave
        // are left out, and a pool without a shadow logs none of it.
        let none = dispatched(Some(pick(None, None))).await;
        assert!(none.contains(r#"shadow_policy="agentic""#), "{none}");
        assert!(
            none.contains(r#"shadow_branch="no_healthy_workers""#),
            "{none}"
        );
        for field in ["shadow_worker", "cost_live", "cost_shadow"] {
            assert!(!none.contains(field), "{field} in\n{none}");
        }
        let plain = dispatched(None).await;
        assert!(
            !plain.contains("shadow_") && !plain.contains("cost_"),
            "{plain}"
        );

        // A retry's selection starts without the pick of the one it replaces.
        let retried = logs(true, async {
            let selected = prefill_rank(0);
            record_selection("prefill", "dp_sticky", Some(&selected), "hit", None);
            record_shadow("prefill", pick(Some(1), None), Some(&prefill_rank(1)));
            record_selection("prefill", "dp_sticky", Some(&selected), "hit", None);
            record_dispatch("prefill", &selected);
        })
        .await;
        assert!(!retried.contains("shadow_"), "{retried}");

        // The placement layer hands the pick over with the selection of a pool that
        // has a shadow policy.
        let placed = logs(true, async {
            use crate::{
                core::placement::{policy_apply::apply_policy, RequestDescriptor},
                policies::{RandomPolicy, RoundRobinPolicy, ShadowedPolicy},
            };
            let ranks = [prefill_rank(0), prefill_rank(1)];
            let live = Arc::new(RandomPolicy::new());
            let policy = ShadowedPolicy::new(live, Arc::new(RoundRobinPolicy::new()));
            let request = RequestDescriptor::default();
            let placed = apply_policy(&ranks, &policy, &request, None).await;
            record_dispatch("prefill", &placed.unwrap().worker);
        })
        .await;
        for field in [
            r#"policy="random""#,
            r#"shadow_policy="round_robin""#,
            r#"shadow_worker="http://prefill:8000@"#,
            r#"shadow_branch="round_robin""#,
        ] {
            assert!(placed.contains(field), "missing {field} in\n{placed}");
        }
    }

    #[tokio::test]
    async fn carried_work_dispatches_in_the_request_span_and_trace() {
        let sampled = logs(true, async {
            let selected = prefill_rank(0);
            record_selection("prefill", "cache_aware", Some(&selected), "affinity", None);
            async {
                let plain = async { record_dispatch("prefill", &prefill_rank(0)) };
                tokio::spawn(plain).await.unwrap();
                let carried = carry(async { record_dispatch("prefill", &prefill_rank(0)) });
                tokio::spawn(carried).await.unwrap();
            }
            .instrument(tracing::info_span!("request", id = 7))
            .await;
        })
        .await;

        assert_eq!(sampled.matches("Selected worker").count(), 1, "{sampled}");
        assert!(sampled.contains("request{id=7}"), "{sampled}");
        assert!(
            sampled.contains(r#"policy="cache_aware" branch="affinity""#),
            "{sampled}"
        );
    }

    #[tokio::test]
    async fn a_retry_replaces_the_pools_selection() {
        let sampled = logs(true, async {
            record_selection(
                "prefill",
                "cache_aware",
                Some(&prefill_rank(0)),
                "affinity",
                Some(0.75),
            );
            record_selection(
                "prefill",
                "round_robin",
                Some(&prefill_rank(1)),
                "round_robin",
                None,
            );
            record_dispatch("prefill", &prefill_rank(1));
        })
        .await;

        assert_eq!(sampled.matches("Selected worker").count(), 1, "{sampled}");
        assert!(
            sampled.contains(r#"policy="round_robin" branch="round_robin""#),
            "{sampled}"
        );
        assert!(!sampled.contains("remapped_from"), "{sampled}");
    }

    #[tokio::test]
    async fn a_selection_without_a_worker_logs_its_pool() {
        let sampled = logs(true, async {
            record_selection("decode", "round_robin", None, "no_healthy_workers", None);
        })
        .await;

        for field in [
            "No worker selected",
            r#"pool="decode""#,
            r#"policy="round_robin""#,
            r#"branch="no_healthy_workers""#,
        ] {
            assert!(sampled.contains(field), "missing {field} in\n{sampled}");
        }
    }

    #[tokio::test]
    async fn a_pool_without_candidates_logs_its_failure() {
        use crate::core::placement::{planner::DefaultPlanner, test_support::*, PdPlanner};

        let unhealthy = |worker: Arc<dyn Worker>| {
            worker.set_healthy(false);
            worker
        };
        let prefill = || make_prefill_http("http://p:8000", "m", Some(8998));
        let decode = || make_decode_http("http://d:8000", "m");
        let cases = [
            (
                "regular",
                vec![unhealthy(make_regular_http("http://w:8000", "m"))],
            ),
            ("prefill", vec![unhealthy(prefill()), decode()]),
            ("decode", vec![prefill(), unhealthy(decode())]),
            ("prefill", vec![decode()]),
            ("decode", vec![prefill()]),
        ];
        for (pool, workers) in cases {
            let source = workers
                .into_iter()
                .fold(MockWorkerSource::new(), MockWorkerSource::add_worker);
            let planner = DefaultPlanner::new(Arc::new(source), Arc::new(MockPolicySource::new()));
            let sampled = logs(true, async {
                let descriptor = make_descriptor(Some("m"), None, None, None);
                assert!(planner.plan(&descriptor).await.is_err());
            })
            .await;

            for field in [
                "No worker selected",
                &format!(r#"pool="{pool}""#),
                r#"policy="round_robin""#,
                r#"branch="no_healthy_workers""#,
            ] {
                assert!(sampled.contains(field), "missing {field} in\n{sampled}");
            }
        }
    }

    /// The planner gives the trace the request's media count, which both the
    /// selected and the unplaced request log.
    #[tokio::test]
    async fn a_round_robin_selection_logs_the_requests_media_count() {
        use crate::core::placement::{
            planner::DefaultPlanner, test_support::*, PdPlanner, PlacementPlan, RequestDescriptor,
        };
        use crate::routers::prepare::inference::{InferenceRequest, ParsedInference};

        let image = |url: &str| serde_json::json!({"type": "image_url", "image_url": {"url": url}});
        let body = serde_json::json!({"model": "m", "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Which colors are these?"},
            image("https://example.com/red.png"),
            image("https://example.com/blue.png"),
        ]}]});
        let parsed =
            ParsedInference::parse("/v1/chat/completions", body.to_string().as_bytes()).unwrap();
        let metadata = parsed.metadata();
        let descriptor = RequestDescriptor {
            media_count: metadata.media_count,
            ..make_descriptor(Some("m"), Some(&metadata.text), None, None)
        };
        let planner = |worker: Arc<dyn Worker>| {
            DefaultPlanner::new(
                Arc::new(MockWorkerSource::new().add_worker(worker)),
                Arc::new(MockPolicySource::new()),
            )
        };
        let sampled = logs(true, async {
            let plan = planner(make_regular_http("http://w:8000", "m"))
                .plan(&descriptor)
                .await
                .unwrap();
            let PlacementPlan::Single { worker, .. } = plan else {
                panic!("a regular worker gets a single placement");
            };
            record_dispatch("regular", &worker);
        })
        .await;
        assert_eq!(sampled.matches("Selected worker").count(), 1, "{sampled}");
        for field in [r#"policy="round_robin""#, "media_count=2"] {
            assert!(sampled.contains(field), "missing {field} in\n{sampled}");
        }

        let unplaced = logs(true, async {
            let decode = planner(make_decode_http("http://d:8000", "m"));
            assert!(decode.plan(&descriptor).await.is_err());
        })
        .await;
        assert_eq!(
            unplaced.matches("No worker selected").count(),
            1,
            "{unplaced}"
        );
        assert!(unplaced.contains("media_count=2"), "{unplaced}");
    }
}
