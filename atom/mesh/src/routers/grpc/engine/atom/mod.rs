// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! ATOM workers over `atom.grpc.v1`: the client, a payload as a GenerateRequest sent
//! on a Generate call or the Session, its stream as `TokenChunk`s, and ATOM's P/D flow.

pub(crate) mod pair;
pub(crate) mod request;
pub(crate) mod session;
pub(crate) mod stream;

use std::{fmt, future::Future, pin::Pin, sync::Arc, time::Duration};

use futures::Stream;
use http::StatusCode;
use tonic::{metadata::MetadataValue, transport::Channel, Request, Status, Streaming};

use self::session::AtomSessions;
use self::stream::http_error;
use crate::atom_engine::grpc::{
    atom_engine_client::AtomEngineClient, prepare_structured_output_response::Response as Derived,
    Frames, GenerateRequest, GenerateResponse, GetModelInfoRequest, GetModelInfoResponse,
    GetServerInfoRequest, GetServerInfoResponse, HealthCheckRequest, HealthCheckResponse,
    PrepareStructuredOutputRequest, PrepareStructuredOutputResponse,
};
use crate::atom_engine::wire::pb::SamplingParams;
use crate::core::Worker;
use crate::routers::token_handle::engine_error::EngineError;

/// The Session call metadata of a client that reads engine_v1's `Value.int_list_value`.
pub(crate) const PACKED_INTS_METADATA: &str = "atom-packed-int-lists";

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
        request: GenerateRequest,
    ) -> Result<Responses, EngineError> {
        let prepared = self.prepare(client, request).await?;
        prepared.start(worker, client).await
    }

    /// The Sessions `request` goes over, or None when it goes as a Generate call: the
    /// Session serves one sequence a request; Generate serves `n` above 1.
    fn sessions_for(&self, request: &GenerateRequest) -> Option<&Arc<AtomSessions>> {
        let siblings = request
            .sampling
            .as_ref()
            .and_then(|s| s.n)
            .is_some_and(|n| n > 1);
        match self {
            Self::Session(sessions) if !siblings => Some(sessions),
            _ => None,
        }
    }

    /// `request` made ready to start. Over the Session that is its engine_v1 sampling,
    /// for which ATOM's API process is asked once when the request has a
    /// StructuredOutput; a Generate call carries its StructuredOutput itself. ATOM is
    /// asked with the request as it is now: what its caller changes afterwards
    /// (`Prepared::request_mut`) is not prepared again.
    pub(crate) async fn prepare(
        &self,
        client: &AtomClient,
        request: GenerateRequest,
    ) -> Result<Prepared, EngineError> {
        let Some(sessions) = self.sessions_for(&request) else {
            return Ok(Prepared::Generate(request));
        };
        let (request, sampling) = prepare_structured_output(client, request).await?;
        Ok(Prepared::Session(
            sessions.clone(),
            request,
            Box::new(sampling),
        ))
    }
}

/// A request ready to start over the calls that prepared it.
pub(crate) enum Prepared {
    /// Over the Session, with the engine_v1 sampling the submit carries: the request's
    /// StructuredOutput was taken into it.
    Session(Arc<AtomSessions>, GenerateRequest, Box<SamplingParams>),
    /// As a Generate call, which carries the request as it is.
    Generate(GenerateRequest),
}

impl Prepared {
    /// The request, for what is known only after its preparation: a decode leg's
    /// kv_transfer_params, which its prefill hands off.
    pub(crate) fn request_mut(&mut self) -> &mut GenerateRequest {
        match self {
            Self::Session(_, request, _) | Self::Generate(request) => request,
        }
    }

    /// Starts the request on `worker`'s instance, which `client` reaches. Dropping the
    /// stream before its last message ends the request at ATOM.
    pub(crate) async fn start(
        self,
        worker: &Arc<dyn Worker>,
        client: &AtomClient,
    ) -> Result<Responses, EngineError> {
        match self {
            Self::Session(sessions, request, sampling) => {
                let stream = request.stream;
                let (spec, prompt) = request::request_spec(request, *sampling)?;
                let submitted = sessions.submit(worker, spec, prompt, stream).await?;
                Ok(Box::pin(submitted))
            }
            Self::Generate(request) => {
                let call = client.generate(request).await;
                Ok(Box::pin(call.map_err(EngineError::Transport)?))
            }
        }
    }
}

/// `request`, its StructuredOutput taken, and the engine_v1 sampling the Session sends
/// for it: its own fields and those ATOM's PrepareStructuredOutput derives from that
/// StructuredOutput, when it has one.
async fn prepare_structured_output(
    client: &AtomClient,
    mut request: GenerateRequest,
) -> Result<(GenerateRequest, SamplingParams), EngineError> {
    let mut sampling = request::engine_sampling(request.sampling.as_ref());
    let Some(structured_output) = request.structured_output.take() else {
        return Ok((request, sampling));
    };
    let asked = PrepareStructuredOutputRequest {
        structured_output: Some(structured_output),
        sampling: Some(sampling.clone()),
        stop_token_sequences: request.stop_token_sequences.clone(),
        kv_transfer_params_json: request.kv_transfer_params_json.clone(),
    };
    let answer = client.prepare_structured_output(asked).await;
    let derived = match answer.map_err(EngineError::Transport)?.response {
        Some(Derived::Sampling(derived)) => derived,
        Some(Derived::Error(error)) => return Err(http_error(error)),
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
    Ok((request, sampling))
}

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

/// atomesh's reasoning parser for the marker that ends ATOM's reasoning channel: kimi_k3
/// for Kimi-K3's channel, else one read from the marker itself, `</think>` included.
pub(crate) fn reasoning_parser(end_marker: &str) -> Option<String> {
    match end_marker {
        "<|close|>think<|sep|>" => Some("kimi_k3".to_string()),
        _ => crate::reasoning::marker_parser_name(end_marker),
    }
}

/// One ATOM instance's `AtomEngine` service.
#[derive(Clone)]
pub struct AtomClient {
    client: AtomEngineClient<Channel>,
}

/// A stream's HTTP/2 receive window: the Session carries every request of an instance
/// on one stream, in messages of any size.
const STREAM_WINDOW: u32 = 16 * 1024 * 1024;
/// A connection's. h2 0.4.19 or later sizes its budget from this window: it ends a
/// connection with GOAWAY too_many_data_frames once DATA frames under 256 bytes, which a
/// token chunk is, have spent a budget of half this window, each the bytes it is short
/// of 256: a frame held unread, until it is read; a frame that arrives on a stream the
/// router has already reset (a cancelled request, a health check that timed out), for
/// good (hyperium/h2#1015; hyperium/h2#1016 stops charging those). A frame of 256 bytes
/// or more gives its excess back. That is about a million small frames here, against
/// about 128 at 65,535 bytes, where an adaptive window starts both windows whatever is
/// set; that is why this client does not use one.
///
/// The size is for a whole instance's token streams left unread for seconds, and, until
/// h2 stops charging them, for what cancelled requests leave behind over a connection's
/// life: 1024 streams of up to 250 chunks a second each are 256,000 frames a second,
/// which this window holds for about 4 s (128 MiB would for 1 s). It is a bound for each
/// connection and allocates nothing: this much payload unread at most, or about half of
/// it in h2's bookkeeping where the frames are small.
const CONNECTION_WINDOW: u32 = 512 * 1024 * 1024;

impl AtomClient {
    /// Connects with keepalive and fixed flow-control windows; `grpc://` is read as
    /// `http://`.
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
            .initial_stream_window_size(Some(STREAM_WINDOW))
            .initial_connection_window_size(Some(CONNECTION_WINDOW))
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
    /// returned stream. The call says it reads packed int lists, which an ATOM that
    /// sends them then sends it.
    pub async fn session(
        &self,
        frames: impl Stream<Item = Frames> + Send + 'static,
    ) -> Result<Streaming<Frames>, Status> {
        let mut client = self.client.clone();
        let mut request = Request::new(frames);
        request
            .metadata_mut()
            .insert(PACKED_INTS_METADATA, MetadataValue::from_static("1"));
        Ok(client.session(request).await?.into_inner())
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
