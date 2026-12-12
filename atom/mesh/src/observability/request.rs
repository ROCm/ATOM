//! One business observation per request, shared by HTTP and ext-proc.
//! The owner lives through body completion or cancellation, outside backend retries.
use super::{
    decision_record::{self, Capture},
    metrics::{bool_to_static_str, metrics_labels, MeshMetrics},
    ttft::FirstOutputSse,
    usage::{Usage, UsageObserver},
};
use crate::{
    core::UNKNOWN_MODEL_ID,
    routers::comm::{
        error::MeshLocalError,
        metrics_utils::{error_type_from_status, route_to_endpoint},
    },
};
use axum::{body::Body, response::Response};
use http::StatusCode;
use http_body::{Body as HttpBody, Frame, SizeHint};
use std::{
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
    time::{Duration, Instant},
};
use tokio::sync::watch;

/// On the response of a P/D pair whose decode engine reports its own prefix cache:
/// the usage the prefill worker reported in its own answer, once the router has
/// read that answer (`None` inside: it had no usage). The request's cached tokens
/// are reconciled with it. A response never waits for it: one that ends first
/// leaves the reconciliation to a task that waits for the answer.
#[derive(Clone)]
pub(crate) struct PrefillUsage(Arc<watch::Sender<Option<Option<Usage>>>>);
impl Default for PrefillUsage {
    fn default() -> Self {
        Self(Arc::new(watch::channel(None).0))
    }
}
impl PrefillUsage {
    /// How long a request that has ended waits for its prefill worker's answer.
    const WAIT: Duration = Duration::from_secs(5);

    /// The prefill worker's answer has been read, with this usage.
    pub fn answered(&self, usage: Option<Usage>) {
        self.0.send_replace(Some(usage));
    }

    /// Reconciles a request that has ended with the prefill worker's usage: now if
    /// the answer has been read, else when it is, off the response's path.
    fn reconcile(&self, pool: &'static str, estimate: Option<f64>) {
        let read = *self.0.borrow();
        if let Some(answered) = read {
            return Self::record(pool, estimate, answered);
        }
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            return unreported(pool, "no_answer");
        };
        let mut answer = self.0.subscribe();
        runtime.spawn(async move {
            let read = tokio::time::timeout(Self::WAIT, answer.wait_for(Option::is_some)).await;
            let read = read.ok().and_then(|read| read.ok().and_then(|read| *read));
            match read {
                Some(answered) => Self::record(pool, estimate, answered),
                None => unreported(pool, "no_answer"),
            }
        });
    }

    /// Hands `then` the usage of the prefill worker's answer for a request that has
    /// ended, for the decision record's end row: now if the answer has been read,
    /// else when it is, off the response's path. `None` if the answer has no usage
    /// or is not read in time.
    fn when_answered(&self, then: impl FnOnce(Option<Usage>) + Send + 'static) {
        let read = *self.0.borrow();
        if let Some(answered) = read {
            return then(answered);
        }
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            return then(None);
        };
        let mut answer = self.0.subscribe();
        runtime.spawn(async move {
            let read = tokio::time::timeout(Self::WAIT, answer.wait_for(Option::is_some)).await;
            then(
                read.ok()
                    .and_then(|read| read.ok().and_then(|read| *read).flatten()),
            );
        });
    }

    /// A usage without a cached count is zero cached: an engine may leave a zero
    /// out, and one that never reports the count shows in the counter.
    fn record(pool: &'static str, estimate: Option<f64>, answered: Option<Usage>) {
        let Some(usage) = answered else {
            return unreported(pool, "no_usage");
        };
        if usage.cached.is_none() {
            unreported(pool, "no_cached_count");
            static FIRST: std::sync::Once = std::sync::Once::new();
            FIRST.call_once(|| {
                tracing::warn!(
                    "a prefill worker's usage has no cached-token count; counted as 0 \
                     cached (a vLLM server reports the count only with \
                     --enable-prompt-tokens-details)"
                )
            });
        }
        reconcile(pool, estimate, usage.prompt, usage.cached.unwrap_or(0));
    }
}

/// Records the cached tokens the engine that computed the prompt reported, and
/// compares them with the router's estimate.
fn reconcile(pool: &'static str, estimate: Option<f64>, prompt: u64, cached: u64) {
    MeshMetrics::record_route_cache_tokens(pool, prompt, cached);
    if let Some(ratio) = estimate {
        let estimated = (ratio * prompt as f64).round() as u64;
        MeshMetrics::record_route_cache_estimate(pool, prompt, estimated, cached);
    }
}

pub(crate) struct RequestMetrics {
    router: &'static str,
    backend: &'static str,
    model: String,
    endpoint: &'static str,
    pub streaming: bool,
    started: Instant,
    status: Option<u16>,
    error: Option<&'static str>,
    detector: FirstOutputSse,
    usage: UsageObserver,
    /// Pool that computed the prompt, and the router's expected hit ratio there.
    reconcile: Option<(&'static str, Option<f64>)>,
    /// The request's decision record, if it has one, and when the first byte of the
    /// response left for the client.
    capture: Option<Arc<Capture>>,
    first_byte: Option<Instant>,
    prefill_usage: Option<PrefillUsage>,
}
impl RequestMetrics {
    pub fn new(
        router: &'static str,
        backend: &'static str,
        model: &str,
        route: &str,
        streaming: bool,
    ) -> Self {
        let model = if model.is_empty() {
            UNKNOWN_MODEL_ID
        } else {
            model
        };
        let endpoint = route_to_endpoint(route);
        MeshMetrics::record_router_request(
            router,
            backend,
            metrics_labels::CONNECTION_HTTP,
            model,
            endpoint,
            bool_to_static_str(streaming),
        );
        Self {
            router,
            backend,
            model: model.to_owned(),
            endpoint,
            streaming,
            started: Instant::now(),
            status: None,
            error: Some("canceled"),
            detector: FirstOutputSse::default(),
            usage: UsageObserver::default(),
            reconcile: None,
            capture: decision_record::current(),
            first_byte: None,
            prefill_usage: None,
        }
    }
    /// Records the cached tokens the response reports against `pool`, the pool
    /// that computed the prompt, and compares them with `estimated_hit_ratio`.
    pub fn reconcile(mut self, pool: &'static str, estimated_hit_ratio: Option<f64>) -> Self {
        self.reconcile = Some((pool, estimated_hit_ratio));
        self
    }
    #[cfg(feature = "ext-proc")]
    pub fn started_at(mut self, started: Instant) -> Self {
        self.started = started;
        self
    }
    pub fn body(&mut self, bytes: &[u8]) {
        if self.capture.is_some() && self.first_byte.is_none() {
            self.first_byte = Some(Instant::now());
        }
        self.usage.feed(bytes, self.streaming);
        // HTTP TTFT is measured by the outer ingress middleware, which includes
        // admission and upload time. Only ext-proc records it here.
        if self.router == "ext_proc" && self.streaming && self.detector.feed(bytes) {
            MeshMetrics::record_router_ttft(
                self.router,
                self.backend,
                &self.model,
                self.endpoint,
                self.started.elapsed(),
            );
            metrics::histogram!("mesh_ext_proc_ttft_seconds")
                .record(self.started.elapsed().as_secs_f64());
        }
    }
    pub fn finish(&mut self, status: Option<u16>, error: Option<&'static str>) {
        self.status = status;
        self.error = error.or_else(|| {
            status
                .and_then(|s| StatusCode::from_u16(s).ok())
                .filter(|s| s.is_client_error() || s.is_server_error())
                .map(error_type_from_status)
        });
    }
    pub fn wrap_response(mut self, response: Response) -> Response {
        self.status = Some(response.status().as_u16());
        if let Some(content_type) = response.headers().get(http::header::CONTENT_TYPE) {
            self.streaming = content_type.as_bytes().starts_with(b"text/event-stream");
        } else if !response.status().is_success() {
            self.streaming = false;
        }
        let (mut parts, inner) = response.into_parts();
        self.prefill_usage = parts.extensions.remove();
        // Empty responses may never be polled by hyper, and ingress replaces the
        // body of Mesh-local errors before it is polled.
        if inner.is_end_stream() || parts.extensions.get::<MeshLocalError>().is_some() {
            self.finish(self.status, None);
        }
        Response::from_parts(
            parts,
            Body::new(ObservedBody {
                inner,
                observation: Some(self),
            }),
        )
    }
}
impl Drop for RequestMetrics {
    fn drop(&mut self) {
        MeshMetrics::record_router_duration(
            self.router,
            self.backend,
            metrics_labels::CONNECTION_HTTP,
            &self.model,
            self.endpoint,
            self.started.elapsed(),
        );
        if let Some(error) = self.error {
            MeshMetrics::record_router_error(
                self.router,
                self.backend,
                metrics_labels::CONNECTION_HTTP,
                &self.model,
                self.endpoint,
                error,
            );
        }
        let usage = self.usage.usage(self.streaming);
        // The engine that computed the prompt says what it reused: in the response,
        // or as a prefill worker in its own answer.
        if let Some(capture) = &self.capture {
            // The body ended only if `finish` saw it end: else the client went away.
            let gone = self.error == Some("canceled");
            let status = self.status.filter(|_| !gone).unwrap_or(0);
            // The cached tokens are the ones reconciled below, with the prompt tokens
            // of the usage that reports them, else of the response's.
            let (capture, first_byte) = (capture.clone(), self.first_byte);
            let end = move |computed: Option<Usage>, cached: Option<u64>| {
                let prompt = computed.or(usage).map(|usage| usage.prompt);
                capture.end(status, prompt, cached, first_byte);
            };
            match &self.prefill_usage {
                // The prefill worker's count, when its answer has been read: like the
                // reconciliation, off the response's path. A usage without the count
                // is zero cached, as it is reconciled.
                Some(prefill) if self.status.is_some_and(|s| (200..300).contains(&s)) => {
                    let counted = |usage: Usage| usage.cached.unwrap_or(0);
                    prefill.when_answered(move |answered| end(answered, answered.map(counted)));
                }
                // A request that failed is not reconciled, and its row has no count.
                Some(_) => end(None, None),
                None => end(usage, usage.and_then(|usage| usage.cached)),
            }
        }
        if let Some((pool, estimate)) = self.reconcile {
            match (&self.prefill_usage, usage) {
                // A request that failed after its prefill answered is not reconciled,
                // as where the usage is the response's: a failed response has none.
                (Some(prefill), _) => {
                    if self.status.is_some_and(|s| (200..300).contains(&s)) {
                        prefill.reconcile(pool, estimate);
                    }
                }
                (None, Some(usage)) => {
                    if let Some(cached) = usage.cached {
                        reconcile(pool, estimate, usage.prompt, cached);
                    }
                }
                (None, None) => {}
            }
        }
        if let Some(usage) = usage {
            for (kind, token_type, count) in [
                ("prompt", metrics_labels::TOKEN_INPUT, usage.prompt),
                ("completion", metrics_labels::TOKEN_OUTPUT, usage.completion),
            ] {
                MeshMetrics::record_router_tokens(
                    self.router,
                    self.backend,
                    &self.model,
                    self.endpoint,
                    token_type,
                    count,
                );
                if self.router == "ext_proc" {
                    metrics::counter!("mesh_ext_proc_tokens_total", "kind" => kind)
                        .increment(count);
                }
            }
        }
    }
}
/// Counts a request whose prefill worker did not report what it reused.
fn unreported(pool: &'static str, reason: &'static str) {
    metrics::counter!("mesh_route_cache_unreported_total", "pool" => pool, "reason" => reason)
        .increment(1);
}
struct ObservedBody {
    inner: Body,
    observation: Option<RequestMetrics>,
}
impl HttpBody for ObservedBody {
    type Data = bytes::Bytes;
    type Error = axum::Error;
    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        let this = self.get_mut();
        let frame = Pin::new(&mut this.inner).poll_frame(cx);
        if let Some(observation) = &mut this.observation {
            let terminal = match &frame {
                Poll::Ready(Some(Ok(frame))) => {
                    if let Some(bytes) = frame.data_ref() {
                        observation.body(bytes);
                    }
                    this.inner.is_end_stream().then_some(None)
                }
                Poll::Ready(Some(Err(_))) => Some(Some("body_error")),
                Poll::Ready(None) => Some(None),
                Poll::Pending => None,
            };
            if let Some(error) = terminal {
                observation.finish(observation.status, error);
                this.observation.take();
            }
        }
        frame
    }
    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }
    fn size_hint(&self) -> SizeHint {
        self.inner.size_hint()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use http_body_util::BodyExt;

    fn total(rendered: &str, name: &str, labels: &[&str]) -> f64 {
        rendered
            .lines()
            .filter(|line| {
                line.starts_with(&format!("{name}{{"))
                    && labels.iter().all(|label| line.contains(label))
            })
            .map(|line| line.rsplit_once(' ').unwrap().1.parse::<f64>().unwrap())
            .sum()
    }

    #[tokio::test]
    async fn mesh_local_error_records_its_status_before_ingress_replaces_the_body() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let response = RequestMetrics::new("http", "regular", "m", "/v1/chat/completions", false)
            .wrap_response(crate::routers::comm::error::service_unavailable(
                "no_workers",
                "No available workers",
            ));
        drop(MeshLocalError::format_response(
            "/v1/chat/completions",
            response,
        ));
        let rendered = handle.render();
        assert_eq!(
            total(&rendered, "mesh_router_request_errors_total", &["canceled"]),
            0.0,
            "{rendered}"
        );
        assert_eq!(
            total(
                &rendered,
                "mesh_router_request_errors_total",
                &[&format!("error_type=\"{}\"", metrics_labels::ERROR_BACKEND)]
            ),
            1.0,
            "{rendered}"
        );
    }

    #[tokio::test]
    async fn reported_cached_tokens_are_reconciled_on_the_prompt_pool() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let body = |prompt: u64, cached: &str| {
            format!(r#"{{"usage":{{"prompt_tokens":{prompt},"completion_tokens":1{cached}}}}}"#)
        };
        let cached =
            |tokens: u64| format!(r#","prompt_tokens_details":{{"cached_tokens":{tokens}}}"#);
        let cases = [
            ("http", Some(0.5), body(100, &cached(40))),
            ("http", None, body(100, &cached(40))),
            // No report, and a prompt of 0 tokens, which has no error ratio.
            ("http", Some(0.5), body(100, "")),
            ("http", Some(0.5), body(0, &cached(0))),
            // Not reconciled by its router.
            ("ext_proc", None, body(100, &cached(40))),
        ];
        for (ingress, estimate, body) in cases {
            let observation =
                RequestMetrics::new(ingress, "pd", "m", "/v1/chat/completions", false);
            let observation = if ingress == "http" {
                observation.reconcile(metrics_labels::WORKER_PREFILL, estimate)
            } else {
                observation
            };
            let response = observation.wrap_response(Response::new(Body::from(body)));
            axum::body::to_bytes(response.into_body(), 4096)
                .await
                .unwrap();
        }

        let rendered = handle.render();
        for line in [
            r#"mesh_route_cache_tokens_total{pool="prefill",kind="prompt"} 200"#,
            r#"mesh_route_cache_tokens_total{pool="prefill",kind="cached"} 80"#,
            r#"mesh_route_cache_estimate_tokens_total{pool="prefill",kind="prompt"} 100"#,
            r#"mesh_route_cache_estimate_tokens_total{pool="prefill",kind="estimated"} 50"#,
            r#"mesh_route_cache_estimate_tokens_total{pool="prefill",kind="actual"} 40"#,
            r#"mesh_route_cache_estimate_error_ratio_sum{pool="prefill"} 0.1"#,
            r#"mesh_route_cache_estimate_error_ratio_count{pool="prefill"} 1"#,
        ] {
            assert!(rendered.contains(line), "missing {line} in\n{rendered}");
        }
    }

    /// A response that ends before its prefill worker's answer is read is not
    /// held: its own records are written at its end, and the reconciliation when
    /// the answer comes, or `no_answer` when it does not come in time.
    #[tokio::test(start_paused = true)]
    async fn a_response_that_ends_first_is_reconciled_when_its_prefill_usage_arrives() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let body = r#"{"usage":{"prompt_tokens":100,"completion_tokens":7,"prompt_tokens_details":{"cached_tokens":99}}}"#;
        for arrives in [true, false] {
            let prefill = PrefillUsage::default();
            let mut response = Response::new(Body::from(body));
            response.extensions_mut().insert(prefill.clone());
            let response = RequestMetrics::new("http", "pd", "m", "/v1/completions", false)
                .reconcile(metrics_labels::WORKER_PREFILL, Some(0.5))
                .wrap_response(response);
            axum::body::to_bytes(response.into_body(), 4096)
                .await
                .unwrap();
            let ended = handle.render();
            assert_eq!(
                total(&ended, "mesh_router_tokens_total", &["output"]),
                if arrives { 7.0 } else { 14.0 },
                "{ended}"
            );
            tokio::time::sleep(PrefillUsage::WAIT - Duration::from_millis(1)).await;
            assert_eq!(
                total(&handle.render(), "mesh_route_cache_tokens_total", &[]),
                if arrives { 0.0 } else { 140.0 }
            );
            if arrives {
                prefill.answered(Some(Usage {
                    prompt: 100,
                    completion: 1,
                    cached: Some(40),
                }));
            }
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        let rendered = handle.render();
        for line in [
            r#"mesh_route_cache_tokens_total{pool="prefill",kind="prompt"} 100"#,
            r#"mesh_route_cache_tokens_total{pool="prefill",kind="cached"} 40"#,
            r#"mesh_route_cache_estimate_tokens_total{pool="prefill",kind="actual"} 40"#,
            r#"mesh_route_cache_unreported_total{pool="prefill",reason="no_answer"} 1"#,
        ] {
            assert!(rendered.contains(line), "missing {line} in\n{rendered}");
        }
    }

    #[tokio::test]
    async fn both_ingresses_record_usage_once_even_when_the_body_is_canceled_or_fails() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let chunk = bytes::Bytes::from_static(b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}],\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":3}}\n\n");
        for ingress in ["http", "ext_proc"] {
            for outcome in ["completed", "canceled", "body_error"] {
                let observation =
                    RequestMetrics::new(ingress, "pd", "m", "/v1/chat/completions", true);
                let mut chunks = vec![Ok::<_, std::io::Error>(chunk.clone())];
                if outcome != "completed" {
                    chunks.push(Err(std::io::Error::other("upstream reset")));
                }
                let stream = futures_util::stream::iter(chunks);
                let mut response =
                    observation.wrap_response(Response::new(Body::from_stream(stream)));
                assert_eq!(
                    response
                        .body_mut()
                        .frame()
                        .await
                        .unwrap()
                        .unwrap()
                        .into_data()
                        .unwrap(),
                    chunk
                );
                if outcome == "body_error" {
                    assert!(response.body_mut().frame().await.unwrap().is_err());
                } else if outcome == "completed" {
                    // A finite stream reaches EOF without requiring the response to drop.
                    assert!(response.body_mut().frame().await.is_none());
                }
                drop(response);
            }
            let response = RequestMetrics::new(ingress, "pd", "m", "/v1/chat/completions", false)
                .wrap_response(Response::new(Body::from(
                    r#"{"usage":{"prompt_tokens":12,"completion_tokens":3}}"#,
                )));
            axum::body::to_bytes(response.into_body(), 4096)
                .await
                .unwrap();
        }
        let rendered = handle.render();
        for ingress in ["http", "ext_proc"] {
            let router_label = format!("router_type=\"{ingress}\"");
            assert_eq!(
                total(&rendered, "mesh_router_requests_total", &[&router_label]),
                4.0,
                "{rendered}"
            );
            assert_eq!(
                total(
                    &rendered,
                    "mesh_router_request_duration_seconds_count",
                    &[&router_label]
                ),
                4.0,
                "{rendered}"
            );
            assert_eq!(
                total(
                    &rendered,
                    "mesh_router_tokens_total",
                    &[&router_label, "token_type=\"input\""]
                ),
                48.0,
                "{rendered}"
            );
            assert_eq!(
                total(
                    &rendered,
                    "mesh_router_tokens_total",
                    &[&router_label, "token_type=\"output\""]
                ),
                12.0,
                "{rendered}"
            );
            assert_eq!(
                total(
                    &rendered,
                    "mesh_router_request_errors_total",
                    &[&router_label, "error_type=\"body_error\""]
                ),
                1.0,
                "{rendered}"
            );
        }
        assert_eq!(
            total(
                &rendered,
                "mesh_router_ttft_seconds_count",
                &["router_type=\"http\""]
            ),
            0.0
        );
        assert_eq!(
            total(
                &rendered,
                "mesh_router_ttft_seconds_count",
                &["router_type=\"ext_proc\""]
            ),
            3.0
        );
        assert_eq!(
            total(
                &rendered,
                "mesh_ext_proc_tokens_total",
                &["kind=\"prompt\""]
            ),
            48.0
        );
    }
}
