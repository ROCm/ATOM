// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors

//! A chat's reply read back for another API (`/v1/messages`,
//! `/v1/responses`), which the bridge serves as a chat: its usage, and its
//! SSE rewritten as that API's event stream by a `ChatStreamReader`.

use axum::{body::Body, http::header, response::Response};
use bytes::Bytes;
use futures_util::StreamExt;
use serde_json::Value;
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;

/// The usage a chat reports, with the engine's prefix-cache hit.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct ChatUsage {
    pub prompt: u64,
    pub completion: u64,
    pub cached: u64,
}

impl ChatUsage {
    pub(crate) fn of(usage: &Value) -> Self {
        let n = |p: &str| usage.pointer(p).and_then(Value::as_u64).unwrap_or(0);
        Self {
            prompt: n("/prompt_tokens"),
            completion: n("/completion_tokens"),
            cached: n("/prompt_tokens_details/cached_tokens"),
        }
    }
}

/// One named-event SSE frame (`sse.event_frame`).
pub(crate) fn event_frame(event: &str, data: Value) -> String {
    format!("event: {event}\ndata: {data}\n\n")
}

/// An API's event stream written from a chat's stream chunks.
pub(crate) trait ChatStreamReader: Send + 'static {
    /// The frames one chat chunk makes.
    fn chunk(&mut self, chunk: &Value) -> Vec<String>;
    /// Whether the chat named its finish.
    fn finished(&self) -> bool;
    /// The frames that end a stream whose chat finished.
    fn finish(&mut self) -> Vec<String>;
    /// The frames a stream that failed still owes the client.
    fn fail(&mut self, message: &str) -> Vec<String>;
}

/// Each complete `data:` payload in `buffer`, which keeps a partial frame.
pub(crate) fn sse_data(buffer: &mut Vec<u8>) -> Vec<String> {
    let mut data = Vec::new();
    while let Some(end) = memchr::memmem::find(buffer, b"\n\n") {
        let frame: Vec<u8> = buffer.drain(..end + 2).collect();
        let frame = String::from_utf8_lossy(&frame);
        let payload: Vec<&str> = frame
            .lines()
            .filter_map(|line| line.strip_prefix("data:"))
            .map(str::trim_start)
            .collect();
        if !payload.is_empty() {
            data.push(payload.join("\n"));
        }
    }
    data
}

/// A chat's streamed `response` as `reader`'s event stream. A client that
/// leaves drops the chat's body, which aborts the request.
pub(crate) fn read_chat_stream(chat: Response, mut reader: impl ChatStreamReader) -> Response {
    let (tx, rx) = mpsc::unbounded_channel::<Result<Bytes, std::io::Error>>();
    let send = move |frames: Vec<String>| {
        frames
            .into_iter()
            .all(|f| tx.send(Ok(Bytes::from(f))).is_ok())
    };
    tokio::spawn(async move {
        let mut body = chat.into_body().into_data_stream();
        let mut buffer = Vec::new();
        while let Some(bytes) = body.next().await {
            let bytes = match bytes {
                Ok(bytes) => bytes,
                Err(e) => {
                    send(reader.fail(&e.to_string()));
                    return;
                }
            };
            buffer.extend_from_slice(&bytes);
            for data in sse_data(&mut buffer) {
                if data == "[DONE]" {
                    continue;
                }
                let chunk: Value = serde_json::from_str(&data).unwrap_or(Value::Null);
                if let Some(error) = chunk.get("error") {
                    let message = error["message"].as_str().unwrap_or("stream failed");
                    send(reader.fail(message));
                    return;
                }
                if !send(reader.chunk(&chunk)) {
                    return;
                }
            }
        }
        send(match reader.finished() {
            true => reader.finish(),
            false => reader.fail("the stream ended before the reply did"),
        });
    });
    Response::builder()
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .body(Body::from_stream(UnboundedReceiverStream::new(rx)))
        .expect("static headers")
}
