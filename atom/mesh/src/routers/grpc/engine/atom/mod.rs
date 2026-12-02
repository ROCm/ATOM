// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! ATOM workers over `atom.grpc.v1`: the client, a payload as a GenerateRequest,
//! a Generate stream as `TokenChunk`s, ATOM's P/D flow for a pair, and the Session.

pub(crate) mod pair;
pub(crate) mod request;
// No router sends requests over a Session yet; its tests do.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) mod session;
pub(crate) mod stream;

use std::{fmt, future::Future, time::Duration};

use futures::Stream;
use tonic::{transport::Channel, Status, Streaming};

use crate::atom_engine::grpc::{
    atom_engine_client::AtomEngineClient, Frames, GenerateRequest, GenerateResponse,
    GetModelInfoRequest, GetModelInfoResponse, GetServerInfoRequest, GetServerInfoResponse,
    HealthCheckRequest, HealthCheckResponse,
};

/// Why GetServerInfo gave no answer.
#[derive(Debug)]
pub(crate) enum ServerInfoError {
    Connect(String),
    Call(Status),
    TimedOut(Duration),
}

impl fmt::Display for ServerInfoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Connect(e) => f.write_str(e),
            Self::Call(status) => write!(f, "GetServerInfo failed: {status}"),
            Self::TimedOut(deadline) => write!(f, "GetServerInfo timed out after {deadline:?}"),
        }
    }
}

/// GetServerInfo on the client `connect` yields, connecting and reading within the
/// worker's health timeout `deadline`: discovery's and a pair's alike.
pub(crate) async fn server_info_within(
    connect: impl Future<Output = Result<AtomClient, String>>,
    deadline: Duration,
) -> Result<GetServerInfoResponse, ServerInfoError> {
    let read = async {
        let client = connect.await.map_err(ServerInfoError::Connect)?;
        client
            .get_server_info()
            .await
            .map_err(ServerInfoError::Call)
    };
    tokio::time::timeout(deadline, read)
        .await
        .map_err(|_| ServerInfoError::TimedOut(deadline))?
}

/// atomesh's tool-call parser for ATOM's tool-call format (its parser's NAME); None
/// leaves the model-name mapping to choose, as for GLM's two dialects, one ATOM parser.
pub(crate) fn tool_call_parser(format: &str) -> Option<&'static str> {
    Some(match format {
        "dsml" => "dsml",
        "dsml_v41" => "dsml_v41",
        "kimi" => "kimik2",
        "kimi_k3" => "kimi_k3",
        "minimax" => "minimax",
        "qwen" => "qwen_xml", // ATOM's qwen is the XML syntax
        _ => return None,
    })
}

/// atomesh's reasoning parser for the marker that ends ATOM's reasoning channel: qwen3
/// for `</think>`, kimi_k3 for Kimi-K3's channel, else one read from the marker itself.
pub(crate) fn reasoning_parser(end_marker: &str) -> Option<String> {
    match end_marker {
        "</think>" => Some("qwen3".to_string()),
        "<|close|>think<|sep|>" => Some("kimi_k3".to_string()),
        _ => crate::reasoning::marker_parser_name(end_marker),
    }
}

/// One ATOM instance's `AtomEngine` service.
#[derive(Clone)]
pub struct AtomClient {
    client: AtomEngineClient<Channel>,
}

impl AtomClient {
    /// Connects as the SGLang and vLLM clients do; `grpc://` is read as `http://`.
    pub async fn connect(url: &str) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let endpoint = match url.strip_prefix("grpc://") {
            Some(addr) => format!("http://{addr}"),
            None => url.to_string(),
        };
        let channel = Channel::from_shared(endpoint)?
            .http2_keep_alive_interval(Duration::from_secs(30))
            .keep_alive_timeout(Duration::from_secs(10))
            .keep_alive_while_idle(true)
            .tcp_keepalive(Some(Duration::from_secs(60)))
            .tcp_nodelay(true)
            .http2_adaptive_window(true)
            .initial_stream_window_size(Some(16 * 1024 * 1024))
            .initial_connection_window_size(Some(32 * 1024 * 1024))
            .connect()
            .await?;
        // ATOM's server sends messages of any size (grpc's default send limit).
        let client = AtomEngineClient::new(channel).max_decoding_message_size(usize::MAX);
        Ok(Self { client })
    }

    pub async fn health_check(&self) -> Result<HealthCheckResponse, Status> {
        let mut client = self.client.clone();
        Ok(client
            .health_check(HealthCheckRequest {})
            .await?
            .into_inner())
    }

    pub async fn get_model_info(&self) -> Result<GetModelInfoResponse, Status> {
        let mut client = self.client.clone();
        Ok(client
            .get_model_info(GetModelInfoRequest {})
            .await?
            .into_inner())
    }

    pub async fn get_server_info(&self) -> Result<GetServerInfoResponse, Status> {
        let mut client = self.client.clone();
        Ok(client
            .get_server_info(GetServerInfoRequest {})
            .await?
            .into_inner())
    }

    /// Dropping the returned stream before its last message cancels the call,
    /// which ends the request at ATOM.
    pub async fn generate(
        &self,
        request: GenerateRequest,
    ) -> Result<Streaming<GenerateResponse>, Status> {
        let mut client = self.client.clone();
        Ok(client.generate(request).await?.into_inner())
    }

    /// The Session call: ATOM reads `frames` as they come and answers on the
    /// returned stream.
    #[cfg_attr(not(test), allow(dead_code))]
    pub async fn session(
        &self,
        frames: impl Stream<Item = Frames> + Send + 'static,
    ) -> Result<Streaming<Frames>, Status> {
        let mut client = self.client.clone();
        Ok(client.session(frames).await?.into_inner())
    }
}

#[cfg(test)]
mod tests;
