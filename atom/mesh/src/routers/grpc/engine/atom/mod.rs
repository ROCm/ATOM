// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! ATOM workers over `atom.grpc.v1`: the client, a payload as a GenerateRequest sent
//! on a Generate call or the Session, its stream as `TokenChunk`s, and ATOM's P/D flow.

pub(crate) mod pair;
pub(crate) mod request;
pub(crate) mod session;
pub(crate) mod stream;

use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use futures::Stream;
use http::StatusCode;
use tonic::{transport::Channel, Status, Streaming};

use self::session::AtomSessions;
use self::stream::http_error;
use crate::atom_engine::grpc::{
    atom_engine_client::AtomEngineClient, prepare_structured_output_response::Response as Prepared,
    Frames, GenerateRequest, GenerateResponse, GetModelInfoRequest, GetModelInfoResponse,
    GetServerInfoRequest, GetServerInfoResponse, HealthCheckRequest, HealthCheckResponse,
    PrepareStructuredOutputRequest, PrepareStructuredOutputResponse,
};
use crate::atom_engine::wire::pb::SamplingParams;
use crate::core::Worker;
use crate::routers::token_handle::engine_error::EngineError;

/// A request's messages from ATOM, as its Generate call sends them.
pub(crate) type Responses = Pin<Box<dyn Stream<Item = Result<GenerateResponse, Status>> + Send>>;

/// How each request reaches its ATOM instance: a Generate call of its own, or the
/// instance's Session (`--atom-grpc-session`).
#[derive(Clone, Default)]
pub(crate) enum AtomCalls {
    #[default]
    Generate,
    Session(Arc<AtomSessions>),
}

impl AtomCalls {
    /// Starts `request` on `worker`'s instance, which `client` reaches. Dropping the
    /// stream before its last message ends the request at ATOM.
    pub(crate) async fn start(
        &self,
        worker: &Arc<dyn Worker>,
        client: &AtomClient,
        mut request: GenerateRequest,
    ) -> Result<Responses, EngineError> {
        let prepared = self.prepare(client, &mut request, false).await?;
        self.start_prepared(worker, client, request, prepared).await
    }

    /// What `start_prepared` sends `request` with. Over the Session that is its
    /// engine_v1 sampling, for which ATOM's API process is asked once when the request
    /// has a StructuredOutput (taken from it here); a Generate call carries its own.
    /// `awaits_handoff`: a decode leg prepared before its prefill has answered, whose
    /// kv_transfer_params are still to come; ATOM prepares it as the P/D leg it is.
    pub(crate) async fn prepare(
        &self,
        client: &AtomClient,
        request: &mut GenerateRequest,
        awaits_handoff: bool,
    ) -> Result<Option<SamplingParams>, EngineError> {
        match self {
            Self::Generate => Ok(None),
            Self::Session(_) => prepare_structured_output(client, request, awaits_handoff)
                .await
                .map(Some),
        }
    }

    /// `start`, with what `prepare` returned for `request`.
    pub(crate) async fn start_prepared(
        &self,
        worker: &Arc<dyn Worker>,
        client: &AtomClient,
        request: GenerateRequest,
        prepared: Option<SamplingParams>,
    ) -> Result<Responses, EngineError> {
        match self {
            Self::Generate => {
                let call = client.generate(request).await;
                Ok(Box::pin(call.map_err(EngineError::Transport)?))
            }
            Self::Session(sessions) => {
                let sampling =
                    prepared.unwrap_or_else(|| request::engine_sampling(request.sampling.as_ref()));
                let stream = request.stream;
                let (spec, prompt) = request::request_spec(request, sampling)?;
                let submitted = sessions.submit(worker, spec, prompt, stream).await?;
                Ok(Box::pin(submitted))
            }
        }
    }
}

/// The kv_transfer_params a decode leg is prepared with before its prefill has answered.
/// ATOM derives the structured fields from whether the request is a P/D leg, which this
/// says; the checks it makes on the params' content (a chunked receive's topology,
/// cache_seed, mrope_position_delta) find nothing here and run on the real params when
/// the Session admits the submit.
const HANDOFF_TO_COME: &str = r#"{"do_remote_prefill":true,"do_remote_decode":false}"#;

/// The engine_v1 sampling the Session sends for `request`, whose StructuredOutput this
/// takes: its own fields and those ATOM's PrepareStructuredOutput derives from that
/// StructuredOutput, when it has one.
async fn prepare_structured_output(
    client: &AtomClient,
    request: &mut GenerateRequest,
    awaits_handoff: bool,
) -> Result<SamplingParams, EngineError> {
    let mut sampling = request::engine_sampling(request.sampling.as_ref());
    let Some(structured_output) = request.structured_output.take() else {
        return Ok(sampling);
    };
    let kv_transfer_params_json = match &request.kv_transfer_params_json {
        None if awaits_handoff => Some(HANDOFF_TO_COME.to_string()),
        kv => kv.clone(),
    };
    let asked = PrepareStructuredOutputRequest {
        structured_output: Some(structured_output),
        sampling: Some(sampling.clone()),
        stop_token_sequences: request.stop_token_sequences.clone(),
        kv_transfer_params_json,
    };
    let answer = client.prepare_structured_output(asked).await;
    let derived = match answer.map_err(EngineError::Transport)?.response {
        Some(Prepared::Sampling(derived)) => derived,
        Some(Prepared::Error(error)) => return Err(http_error(error)),
        None => {
            return Err(EngineError::Http {
                status: StatusCode::INTERNAL_SERVER_ERROR,
                message: "PrepareStructuredOutput answered neither sampling nor error".into(),
            })
        }
    };
    sampling.required_channel = derived.required_channel;
    sampling.json_schema = derived.json_schema;
    sampling.structured_tool_format = derived.structured_tool_format;
    sampling.structured_reasoning_end = derived.structured_reasoning_end;
    Ok(sampling)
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
    pub async fn session(
        &self,
        frames: impl Stream<Item = Frames> + Send + 'static,
    ) -> Result<Streaming<Frames>, Status> {
        let mut client = self.client.clone();
        Ok(client.session(frames).await?.into_inner())
    }

    pub async fn prepare_structured_output(
        &self,
        request: PrepareStructuredOutputRequest,
    ) -> Result<PrepareStructuredOutputResponse, Status> {
        let mut client = self.client.clone();
        Ok(client
            .prepare_structured_output(request)
            .await?
            .into_inner())
    }
}

#[cfg(test)]
mod tests;
