// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! ATOM's Generate stream, or a Session request's stream of the same messages, as
//! `TokenChunk`s. A GenerateError keeps the HTTP status ATOM's HTTP routes answer.

use std::pin::Pin;
use std::task::{ready, Context, Poll};

use futures::{Stream, StreamExt};
use http::StatusCode;
use tonic::{Status, Streaming};

use super::AtomClient;
use crate::atom_engine::grpc::{
    generate_response::Response, GenerateComplete, GenerateError, GenerateRequest, GenerateResponse,
};
use crate::routers::atom_bridge::events::finish_reason;
use crate::routers::token_handle::engine_error::EngineError;
use crate::routers::token_handle::token_chunk::{SeqTiming, TokenChunk, Usage, WorkerMeta};
use crate::routers::token_handle::token_handle::TokenSource;

pub(crate) struct AtomStream<S = Streaming<GenerateResponse>> {
    inner: S,
    /// The first message, read by `start`.
    first: Option<TokenChunk>,
    /// Streamed, its Complete ends the stream; unstreamed, ATOM sends each sibling's
    /// Complete in index order, then ends the call.
    streamed: bool,
    completed: bool,
    finished: bool,
}

impl AtomStream {
    /// Starts the call and reads its first message, as `start` does.
    pub(crate) async fn open(
        client: &AtomClient,
        request: GenerateRequest,
    ) -> Result<Self, EngineError> {
        let streamed = request.stream;
        let inner = client
            .generate(request)
            .await
            .map_err(EngineError::Transport)?;
        Self::start(inner, streamed).await
    }
}

impl<S: Stream<Item = Result<GenerateResponse, Status>> + Unpin> AtomStream<S> {
    /// Reads `inner`'s first message, so a request ATOM refuses fails here,
    /// before a response has begun.
    pub(crate) async fn start(inner: S, streamed: bool) -> Result<Self, EngineError> {
        let mut stream = Self {
            inner,
            first: None,
            streamed,
            completed: false,
            finished: false,
        };
        let first = stream.next().await;
        stream.first = Some(first.unwrap_or(Err(EngineError::DecodeIncomplete))?);
        Ok(stream)
    }
}

impl<S: Stream<Item = Result<GenerateResponse, Status>> + Unpin> Stream for AtomStream<S> {
    type Item = Result<TokenChunk, EngineError>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if let Some(chunk) = self.first.take() {
            return Poll::Ready(Some(Ok(chunk)));
        }
        if self.finished {
            return Poll::Ready(None);
        }
        loop {
            let response = match ready!(self.inner.poll_next_unpin(cx)) {
                Some(Ok(GenerateResponse { response: Some(r) })) => r,
                Some(Ok(GenerateResponse { response: None })) => continue,
                Some(Err(status)) => {
                    self.finished = true;
                    return Poll::Ready(Some(Err(EngineError::Transport(status))));
                }
                None => {
                    self.finished = true;
                    let incomplete = !self.completed;
                    return Poll::Ready(incomplete.then_some(Err(EngineError::DecodeIncomplete)));
                }
            };
            let item = match response {
                Response::Chunk(chunk) => Ok(TokenChunk::Partial {
                    token_ids: chunk.token_ids,
                    logprobs: None,
                }),
                Response::Complete(complete) => {
                    self.completed = true;
                    Ok(complete_chunk(complete))
                }
                Response::Error(error) => Err(http_error(error)),
            };
            self.finished = item.is_err() || (self.streamed && self.completed);
            return Poll::Ready(Some(item));
        }
    }
}

impl<S: Stream<Item = Result<GenerateResponse, Status>> + Send + Unpin> TokenSource
    for AtomStream<S>
{
    /// Nothing to suppress: a cancelled call or a dropped Session request is
    /// ATOM's abort, and a finished one has nothing left to cancel.
    fn mark_completed(&mut self) {}
}

/// A GenerateError, with the status ATOM's HTTP routes answer its request with.
pub(super) fn http_error(error: GenerateError) -> EngineError {
    EngineError::Http {
        status: u16::try_from(error.http_status)
            .ok()
            .and_then(|code| StatusCode::from_u16(code).ok())
            .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
        message: error.message,
    }
}

fn complete_chunk(complete: GenerateComplete) -> TokenChunk {
    TokenChunk::Complete {
        finish_reason: finish_reason(Some(&complete.finish_reason)),
        // ATOM's HTTP routes report none.
        matched_stop: None,
        usage: Usage {
            prompt_tokens: complete.prompt_tokens,
            completion_tokens: complete.completion_tokens,
            total_tokens: complete.prompt_tokens + complete.completion_tokens,
        },
        logprobs: None,
        input_logprobs: None,
        meta: WorkerMeta {
            request_id: String::new(),
            weight_version: None,
            cached_tokens: complete.cached_tokens,
            timing: Some(SeqTiming {
                ttft: complete.ttft_s,
                tpot: complete.tpot_s,
                latency: complete.latency_s,
            }),
        },
        token_ids: complete.output_ids,
    }
}
