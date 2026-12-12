//! HTTP ingress to first generated SSE output, measured on the Mesh clock.

use std::{
    cell::Cell,
    pin::Pin,
    task::{Context, Poll},
    time::{Duration, Instant},
};

use axum::{
    body::Body,
    extract::{Request, State},
    http::{header::CONTENT_TYPE, Method},
    middleware::Next,
    response::Response,
};
use bytes::Bytes;
use http_body::Frame;
use serde_json::Value;

use crate::{
    config::{RouterConfig, RoutingMode},
    core::{ConnectionMode, UNKNOWN_MODEL_ID},
    observability::metrics::{metrics_labels, MeshMetrics},
    routers::comm::metrics_utils::route_to_endpoint,
};

/// The server holds a RouterManager, so resolve the backend from its configuration.
pub fn http_backend_type(config: &RouterConfig) -> &'static str {
    if config.atom_standalone || !matches!(config.connection_mode, ConnectionMode::Http) {
        return "unsupported";
    }
    match config.mode {
        RoutingMode::Regular { .. } => "regular",
        RoutingMode::PrefillDecode { .. } => "pd",
    }
}

tokio::task_local! {
    /// When the task of a request first sent it to a worker.
    static DISPATCHED: Cell<Option<Instant>>;
}

/// Notes that the request this task serves is being sent to a worker. The first
/// dispatch its own task makes counts, on the first attempt, and reads the clock;
/// a leg that work the request spawned sends is not seen here.
pub(crate) fn dispatched() {
    let _ = DISPATCHED.try_with(|dispatched| {
        if dispatched.get().is_none() {
            dispatched.set(Some(Instant::now()));
        }
    });
}

/// Installed outside the concurrency queue, so retries and queueing retain t0.
pub async fn track_http_ttft(
    State(backend_type): State<&'static str>,
    request: Request,
    next: Next,
) -> Response {
    // Other router types already collect their own generation metrics.
    if !matches!(backend_type, "regular" | "pd")
        || request.method() != Method::POST
        || !matches!(
            request.uri().path(),
            "/v1/chat/completions" | "/v1/completions" | "/v1/messages" | "/v1/responses"
        )
    {
        return next.run(request).await;
    }
    let started_at = Instant::now();
    let endpoint = route_to_endpoint(request.uri().path());
    let (response, dispatched) = DISPATCHED
        .scope(Cell::new(None), async {
            let response = next.run(request).await;
            (response, DISPATCHED.with(Cell::get))
        })
        .await;
    let dispatch_wait = dispatched.map(|at| at.saturating_duration_since(started_at));
    wrap_response(response, started_at, dispatch_wait, backend_type, endpoint)
}

fn wrap_response(
    response: Response,
    started_at: Instant,
    dispatch_wait: Option<Duration>,
    backend_type: &'static str,
    endpoint: &'static str,
) -> Response {
    if !response.status().is_success()
        || !response
            .headers()
            .get(CONTENT_TYPE)
            .is_some_and(|value| value.as_bytes().starts_with(b"text/event-stream"))
    {
        // A buffered JSON response cannot reveal when the first token existed.
        return response;
    }
    let (parts, body) = response.into_parts();
    Response::from_parts(
        parts,
        Body::new(FirstOutputBody {
            inner: body,
            detector: FirstOutputSse::default(),
            started_at,
            dispatch_wait,
            backend_type,
            endpoint,
        }),
    )
}

struct FirstOutputBody {
    inner: Body,
    detector: FirstOutputSse,
    started_at: Instant,
    /// From `started_at` to the request's first dispatch, if it was dispatched.
    dispatch_wait: Option<Duration>,
    backend_type: &'static str,
    endpoint: &'static str,
}

impl http_body::Body for FirstOutputBody {
    type Data = Bytes;
    type Error = axum::Error;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        let this = self.get_mut();
        let result = Pin::new(&mut this.inner).poll_frame(cx);
        if let Poll::Ready(Some(Ok(frame))) = &result {
            if let Some(data) = frame.data_ref() {
                if this.detector.feed(data) {
                    let router = metrics_labels::ROUTER_HTTP;
                    let (backend, endpoint) = (this.backend_type, this.endpoint);
                    let model = this.detector.model.as_deref().unwrap_or(UNKNOWN_MODEL_ID);
                    let ttft = this.started_at.elapsed();
                    MeshMetrics::record_router_ttft(router, backend, model, endpoint, ttft);
                    // The same requests under the same labels, so that the two subtract.
                    if let Some(wait) = this.dispatch_wait {
                        MeshMetrics::record_router_dispatch_wait(
                            router, backend, model, endpoint, wait,
                        );
                    }
                }
            }
        }
        // Forward the original frame, preserving bytes, errors, trailers and backpressure.
        result
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> http_body::SizeHint {
        self.inner.size_hint()
    }
}

#[derive(Default)]
pub(crate) struct SseFrames {
    pending: Vec<u8>,
    start: usize,
    search: usize,
    oversized: bool,
}

impl SseFrames {
    pub(crate) const MAX_FRAME_BYTES: usize = 1024 * 1024;

    pub(crate) fn exceeded_limit(&self) -> bool {
        self.oversized
    }

    pub(crate) fn append(&mut self, chunk: &[u8]) {
        // Amortize compaction over the consumed bytes, not over frames.
        if self.start > 0 && self.start >= self.pending.len() / 2 {
            self.pending.drain(..self.start);
            self.search -= self.start;
            self.start = 0;
        }
        self.pending.extend_from_slice(chunk);
    }

    pub(crate) fn next_frame(&mut self) -> Option<&[u8]> {
        while let Some(offset) = memchr::memchr(b'\n', &self.pending[self.search..]) {
            let end = self.search + offset;
            self.search = end + 1;
            // Inspect preceding bytes so delimiters spanning appends require no
            // rescan of the buffered prefix. Each newline is visited once.
            let frame_end = if end > self.start && self.pending[end - 1] == b'\n' {
                Some(end - 1)
            } else if end >= self.start + 3 && &self.pending[end - 3..end] == b"\r\n\r" {
                Some(end - 3)
            } else {
                None
            };
            if let Some(frame_end) = frame_end {
                if frame_end - self.start > Self::MAX_FRAME_BYTES {
                    self.oversized = true;
                    return None;
                }
                let start = self.start;
                self.start = self.search;
                return Some(&self.pending[start..frame_end]);
            }
        }
        self.search = self.pending.len();
        self.oversized = self.pending.len() - self.start > Self::MAX_FRAME_BYTES;
        None
    }
}

/// Extract one SSE event's data, following the single-optional-space rule.
pub(crate) fn sse_data(frame: &[u8]) -> Option<String> {
    let frame = std::str::from_utf8(frame).ok()?;
    let lines: Vec<_> = frame
        .lines()
        .filter_map(|line| {
            if line == "data" {
                Some("")
            } else {
                line.strip_prefix("data:")
                    .map(|value| value.strip_prefix(' ').unwrap_or(value))
            }
        })
        .collect();
    (!lines.is_empty()).then(|| lines.join("\n"))
}

#[derive(Default)]
pub(crate) struct FirstOutputSse {
    frames: SseFrames,
    model: Option<String>,
    done: bool,
}

impl FirstOutputSse {
    pub(crate) fn feed(&mut self, chunk: &[u8]) -> bool {
        if self.done {
            return false;
        }
        self.frames.append(chunk);
        while let Some(frame) = self.frames.next_frame() {
            let Some(data) = sse_data(frame) else {
                continue;
            };
            if data == "[DONE]" {
                self.finish();
                return false;
            }
            let Ok(payload) = serde_json::from_str::<Value>(&data) else {
                continue;
            };
            if payload.get("error").is_some()
                || matches!(
                    payload["type"].as_str(),
                    Some(
                        "error"
                            | "message_stop"
                            | "response.completed"
                            | "response.failed"
                            | "response.incomplete"
                    )
                )
            {
                self.finish();
                return false;
            }
            if let Some(model) = payload
                .get("model")
                .or_else(|| payload["message"].get("model"))
                .or_else(|| payload["response"].get("model"))
                .and_then(Value::as_str)
            {
                self.model = Some(model.to_owned());
            }
            if Self::has_generated_output(&payload) {
                self.finish();
                return true;
            }
        }
        if self.frames.oversized {
            self.finish();
        }
        false
    }

    fn finish(&mut self) {
        self.done = true;
        self.frames = SseFrames::default();
    }

    fn nonempty_string(value: &Value) -> bool {
        value.as_str().is_some_and(|s| !s.is_empty())
    }

    fn has_function_output(value: &Value) -> bool {
        Self::nonempty_string(&value["name"]) || Self::nonempty_string(&value["arguments"])
    }

    fn has_generated_output(payload: &Value) -> bool {
        match payload["type"].as_str() {
            Some("content_block_delta") => {
                return ["text", "thinking", "partial_json"]
                    .iter()
                    .any(|key| Self::nonempty_string(&payload["delta"][key]))
            }
            Some("content_block_start") => {
                return Self::nonempty_string(&payload["content_block"]["text"])
                    || Self::nonempty_string(&payload["content_block"]["thinking"])
                    || payload["content_block"]["type"] == "tool_use"
            }
            Some(
                "response.output_text.delta"
                | "response.refusal.delta"
                | "response.reasoning_text.delta"
                | "response.reasoning_summary_text.delta"
                | "response.function_call_arguments.delta",
            ) => return Self::nonempty_string(&payload["delta"]),
            Some("response.output_item.added") => {
                return payload["item"]["type"] == "function_call"
                    && Self::nonempty_string(&payload["item"]["name"])
            }
            _ => {}
        }
        payload["choices"].as_array().is_some_and(|choices| {
            choices.iter().any(|choice| {
                let delta = &choice["delta"];
                Self::nonempty_string(&choice["text"])
                    || ["content", "reasoning_content", "reasoning"]
                        .iter()
                        .any(|key| Self::nonempty_string(&delta[key]))
                    || Self::has_function_output(&delta["function_call"])
                    || delta["tool_calls"].as_array().is_some_and(|calls| {
                        calls
                            .iter()
                            .any(|call| Self::has_function_output(&call["function"]))
                    })
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use std::{convert::Infallible, sync::Arc};

    use axum::{
        http::{HeaderMap, StatusCode},
        routing::post,
        Router,
    };
    use http_body_util::{BodyExt, StreamBody};
    use metrics_exporter_prometheus::PrometheusBuilder;
    use serde_json::json;
    use tower::ServiceExt;

    use super::*;

    #[test]
    fn managed_http_backends_use_config_and_other_transports_are_excluded() {
        let mut config = RouterConfig::default();
        assert_eq!(http_backend_type(&config), "regular");
        config.mode = RoutingMode::PrefillDecode {
            prefill_urls: vec![],
            decode_urls: vec![],
            prefill_policy: None,
            decode_policy: None,
            encode: Default::default(),
        };
        assert_eq!(http_backend_type(&config), "pd");
        config.connection_mode = ConnectionMode::Grpc { port: None };
        assert_eq!(http_backend_type(&config), "unsupported");
        config.connection_mode = ConnectionMode::Http;
        config.atom_standalone = true;
        assert_eq!(http_backend_type(&config), "unsupported");
    }

    fn sse(value: Value) -> Vec<u8> {
        format!("data: {value}\r\n\r\n").into_bytes()
    }

    #[test]
    fn fragmented_unicode_and_metadata_are_handled_without_duplicate_samples() {
        for payload in [
            json!({"choices": [{"delta": {"content": "你好"}}]}),
            json!({"choices": [{"delta": {"reasoning_content": "thinking"}}]}),
            json!({"choices": [{"delta": {"tool_calls": [{"function": {"name": "search"}}]}}]}),
            json!({"choices": [{"delta": {"function_call": {"arguments": "{"}}}]}),
            json!({"choices": [{"text": " "}]}),
        ] {
            let mut detector = FirstOutputSse::default();
            assert!(!detector.feed(b": keepalive\n\n"));
            assert!(!detector.feed(&sse(json!({"model": "test-model", "choices": [{"delta": {"role": "assistant", "content": ""}}]}))));
            let bytes = sse(payload);
            for (index, byte) in bytes.iter().enumerate() {
                assert_eq!(detector.feed(&[*byte]), index == bytes.len() - 1);
            }
            assert_eq!(detector.model.as_deref(), Some("test-model"));
            assert!(!detector.feed(&bytes));
        }
    }

    #[test]
    fn invalid_terminal_and_oversized_events_do_not_fabricate_ttft() {
        let valid = sse(json!({"choices": [{"text": "ok"}]}));
        for terminal in [
            b"data: [DONE]\n\n".to_vec(),
            sse(json!({"error": "failed"})),
        ] {
            let mut detector = FirstOutputSse::default();
            assert!(!detector.feed(&terminal));
            assert!(!detector.feed(&valid));
        }
        let mut detector = FirstOutputSse::default();
        for invalid in [
            json!(null),
            json!({"choices": 42}),
            json!({"choices": [null]}),
            json!({"choices": [{"delta": {"tool_calls": 42}}]}),
            json!({"usage": {"completion_tokens": 3}}),
        ] {
            assert!(!detector.feed(&sse(invalid)));
        }
        assert!(detector.feed(&valid));
        let mut detector = FirstOutputSse::default();
        assert!(!detector.feed(&vec![b'x'; SseFrames::MAX_FRAME_BYTES + 1]));
        assert!(detector.done && detector.frames.pending.is_empty());
    }

    fn sample(rendered: &str, suffix: &str) -> f64 {
        rendered
            .lines()
            .find(|line| line.starts_with(&format!("mesh_router_ttft_seconds_{suffix}{{")))
            .unwrap_or_else(|| panic!("missing {suffix}: {rendered}"))
            .rsplit_once(' ')
            .unwrap()
            .1
            .parse()
            .unwrap()
    }

    #[test]
    fn many_metadata_frames_and_large_fragmented_output() {
        let mut payload = b": keepalive\n\ndata: {}\r\n\r\n".repeat(100);
        payload.extend(sse(json!({"choices": [{"text": "x".repeat(65536)}]})));
        for chunk_size in [1, 3, 1024, 65536] {
            let mut detector = FirstOutputSse::default();
            let count = payload.chunks(chunk_size).len();
            for (index, chunk) in payload.chunks(chunk_size).enumerate() {
                assert_eq!(detector.feed(chunk), index + 1 == count);
            }
            assert!(detector.frames.pending.is_empty());
        }
    }

    #[test]
    fn frame_limit_applies_after_consumed_metadata() {
        let mut payload = b"data: {}\r\n\r\ndata: ".to_vec();
        payload.extend(vec![b'x'; SseFrames::MAX_FRAME_BYTES]);
        payload.extend_from_slice(b"\n\n");
        let mut detector = FirstOutputSse::default();
        assert!(!detector.feed(&payload));
        assert!(detector.done);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn preserves_body_frames_and_trailers_and_records_once_at_first_content() {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let role = Bytes::from(sse(
            json!({"model": "test-model", "choices": [{"delta": {"role": "assistant"}}]}),
        ));
        let content = Bytes::from(sse(
            json!({"choices": [{"delta": {"content": "four tokens"}}]}),
        ));
        let mut trailers = HeaderMap::new();
        trailers.insert("x-test", "retained".parse().unwrap());
        let frames: Vec<Result<_, Infallible>> = vec![
            Ok(Frame::data(role.clone())),
            Ok(Frame::data(content.clone())),
            Ok(Frame::data(content.clone())),
            Ok(Frame::trailers(trailers.clone())),
        ];
        let response = Response::builder()
            .header(CONTENT_TYPE, "text/event-stream")
            .body(Body::new(StreamBody::new(futures_util::stream::iter(
                frames,
            ))))
            .unwrap();
        let mut body = wrap_response(
            response,
            Instant::now() - Duration::from_secs(1),
            None,
            "pd",
            "chat",
        )
        .into_body();
        assert_eq!(
            body.frame().await.unwrap().unwrap().into_data().unwrap(),
            role
        );
        assert!(!handle.render().contains("mesh_router_ttft_seconds_count"));
        assert_eq!(
            body.frame().await.unwrap().unwrap().into_data().unwrap(),
            content
        );
        let rendered = handle.render();
        assert_eq!(sample(&rendered, "count"), 1.0);
        assert!(sample(&rendered, "sum") >= 1.0);
        assert!(rendered.contains("model=\"test-model\""));
        assert_eq!(
            body.frame().await.unwrap().unwrap().into_data().unwrap(),
            content
        );
        assert_eq!(
            body.frame()
                .await
                .unwrap()
                .unwrap()
                .into_trailers()
                .unwrap(),
            trailers
        );
        assert!(body.frame().await.is_none());
        assert_eq!(sample(&handle.render(), "count"), 1.0);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn ingress_timing_includes_handler_wait_and_skips_buffered_or_failed_responses() {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let app = Router::new()
            .route(
                "/v1/chat/completions",
                post(|| async {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                    let response = Response::builder()
                        .header(CONTENT_TYPE, "text/event-stream")
                        .body(Body::from(sse(
                            json!({"model": "test-model", "choices": [{"text": "ok"}]}),
                        )))
                        .unwrap();
                    // Business observation and outer ingress timing must emit one TTFT.
                    crate::observability::request::RequestMetrics::new(
                        "http",
                        "regular",
                        "test-model",
                        "/v1/chat/completions",
                        true,
                    )
                    .wrap_response(response)
                }),
            )
            .layer(axum::middleware::from_fn_with_state(
                http_backend_type(&RouterConfig::default()),
                track_http_ttft,
            ));
        let response = app
            .oneshot(
                Request::post("/v1/chat/completions")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert!(!handle.render().contains("mesh_router_ttft_seconds_count"));
        response.into_body().collect().await.unwrap();
        assert_eq!(sample(&handle.render(), "count"), 1.0);
        assert!(sample(&handle.render(), "sum") >= 0.01);
        for (status, content_type) in [
            (StatusCode::OK, "application/json"),
            (StatusCode::BAD_GATEWAY, "text/event-stream"),
        ] {
            let response = Response::builder()
                .status(status)
                .header(CONTENT_TYPE, content_type)
                .body(Body::from(sse(json!({"choices": [{"text": "ignored"}]}))))
                .unwrap();
            wrap_response(response, Instant::now(), None, "pd", "chat")
                .into_body()
                .collect()
                .await
                .unwrap();
        }
        assert_eq!(sample(&handle.render(), "count"), 1.0);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn the_wait_for_the_first_dispatch_is_recorded_under_the_labels_of_the_ttft() {
        use crate::{
            core::{BasicWorkerBuilder, Worker, WorkerType},
            observability::route_trace::{carry, record_dispatch},
        };

        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let streamed = || {
            let event = sse(json!({"model": "test-model", "choices": [{"text": "ok"}]}));
            Response::builder()
                .header(CONTENT_TYPE, "text/event-stream")
                .body(Body::from(event))
                .unwrap()
        };
        let dispatch = || {
            let worker = BasicWorkerBuilder::new("http://w:8000").worker_type(WorkerType::Regular);
            let worker: Arc<dyn Worker> = Arc::new(worker.build());
            record_dispatch("regular", &worker);
        };
        let wait = || tokio::time::sleep(Duration::from_millis(20));
        // A request waits, is sent, and is sent again later, as a retry is.
        let sent_twice = move || async move {
            wait().await;
            dispatch();
            wait().await;
            dispatch();
            streamed()
        };
        // A leg that work the request spawned sends, and a response nothing was sent for.
        let sent_apart = move || async move {
            tokio::spawn(carry(async move { dispatch() }))
                .await
                .unwrap();
            streamed()
        };
        let app = Router::new()
            .route("/v1/chat/completions", post(sent_twice))
            .route("/v1/completions", post(sent_apart))
            .route("/v1/messages", post(move || async move { streamed() }))
            .layer(axum::middleware::from_fn_with_state(
                "regular",
                track_http_ttft,
            ));
        for path in ["/v1/chat/completions", "/v1/completions", "/v1/messages"] {
            let request = Request::post(path).body(Body::empty()).unwrap();
            let response = app.clone().oneshot(request).await.unwrap();
            response.into_body().collect().await.unwrap();
        }

        let rendered = handle.render();
        let samples = |name: &str, suffix: &str| -> Vec<(String, f64)> {
            let prefix = format!("mesh_router_{name}_seconds_{suffix}{{");
            let labelled = |line: &str| {
                let (labels, value) = line.strip_prefix(&prefix)?.rsplit_once(' ')?;
                Some((labels.to_string(), value.parse().unwrap()))
            };
            rendered.lines().filter_map(labelled).collect()
        };
        let (ttft, waited) = (samples("ttft", "sum"), samples("dispatch_wait", "sum"));
        assert_eq!(samples("ttft", "count").len(), 3, "{rendered}");
        // One request has a dispatch the router knows of: its labels are its TTFT's.
        let chat = |(labels, _): &&(String, f64)| labels.contains(r#"endpoint="chat""#);
        let (labels, ttft) = ttft.iter().find(chat).expect(&rendered);
        assert_eq!(samples("dispatch_wait", "count"), [(labels.clone(), 1.0)]);
        assert_eq!(waited[0].0, *labels);
        // It waited for its first dispatch, and its first output came after the second.
        let waited = waited[0].1;
        assert!(
            (0.02..=ttft - 0.019).contains(&waited),
            "waited {waited} of {ttft}"
        );
    }

    #[test]
    fn messages_and_responses_observe_output_once_and_stop_at_terminal_events() {
        for payload in [
            serde_json::json!({"type":"content_block_delta","delta":{"text":"你好"}}),
            serde_json::json!({"type":"content_block_delta","delta":{"thinking":"thinking"}}),
            serde_json::json!({"type":"content_block_delta","delta":{"partial_json":"{"}}),
            serde_json::json!({"type":"response.output_text.delta","delta":"你好"}),
            serde_json::json!({"type":"response.reasoning_summary_text.delta","delta":"thinking"}),
            serde_json::json!({"type":"response.function_call_arguments.delta","delta":"{"}),
            serde_json::json!({"type":"response.refusal.delta","delta":"I can't"}),
        ] {
            let mut observer = FirstOutputSse::default();
            assert!(!observer.feed(
                b": heartbeat\n\nevent: message_start\ndata: {\"type\":\"message_start\"}\n\n"
            ));
            let bytes = format!("data: {payload}\n\n");
            let hits = bytes
                .as_bytes()
                .iter()
                .filter(|b| observer.feed(&[**b]))
                .count();
            assert_eq!(hits, 1);
            assert!(!observer.feed(bytes.as_bytes()));
        }
        for terminal in [
            "message_stop",
            "response.completed",
            "response.failed",
            "response.incomplete",
            "error",
        ] {
            let mut observer = FirstOutputSse::default();
            assert!(!observer.feed(format!("data: {{\"type\":\"{terminal}\"}}\n\n").as_bytes()));
            assert!(!observer
                .feed(b"data: {\"type\":\"response.output_text.delta\",\"delta\":\"late\"}\n\n"));
        }
    }
}
