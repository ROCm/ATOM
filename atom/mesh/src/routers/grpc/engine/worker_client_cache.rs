//! Unified gRPC client wrapper for SGLang, vLLM and ATOM backends, plus the
//! per-worker client lookup used by dispatch.

use std::{future::Future, sync::Arc};

use axum::response::Response;
use mesh_grpc::SglangSchedulerClient;
use tracing::error;

use crate::core::Worker;
use crate::routers::comm::error;
use crate::routers::grpc::engine::atom::AtomClient;
use crate::routers::grpc::engine::proto_stream_wrapper::{
    ProtoEmbedRequest, ProtoEmbedResponse, ProtoGenerateRequest, ProtoStream,
};
use crate::routers::grpc::engine::vllm_engine::{proto as vllm_proto, VllmEngineClient};

#[derive(Debug, Clone)]
pub struct HealthCheckResponse {
    pub healthy: bool,
    pub message: String,
}

#[derive(Clone)]
pub enum GrpcClient {
    Sglang(SglangSchedulerClient),
    Vllm(VllmEngineClient),
    Atom(AtomClient),
}

impl GrpcClient {
    pub fn as_sglang(&self) -> &SglangSchedulerClient {
        match self {
            Self::Sglang(client) => client,
            Self::Vllm(_) => panic!("Expected SGLang client, got vLLM"),
            Self::Atom(_) => panic!("Expected SGLang client, got ATOM"),
        }
    }

    pub fn as_sglang_mut(&mut self) -> &mut SglangSchedulerClient {
        match self {
            Self::Sglang(client) => client,
            Self::Vllm(_) => panic!("Expected SGLang client, got vLLM"),
            Self::Atom(_) => panic!("Expected SGLang client, got ATOM"),
        }
    }

    pub fn as_vllm(&self) -> &VllmEngineClient {
        match self {
            Self::Vllm(client) => client,
            Self::Sglang(_) => panic!("Expected vLLM client, got SGLang"),
            Self::Atom(_) => panic!("Expected vLLM client, got ATOM"),
        }
    }

    pub fn as_vllm_mut(&mut self) -> &mut VllmEngineClient {
        match self {
            Self::Vllm(client) => client,
            Self::Sglang(_) => panic!("Expected vLLM client, got SGLang"),
            Self::Atom(_) => panic!("Expected vLLM client, got ATOM"),
        }
    }

    pub fn is_sglang(&self) -> bool {
        matches!(self, Self::Sglang(_))
    }

    pub fn is_vllm(&self) -> bool {
        matches!(self, Self::Vllm(_))
    }

    /// The runtimes a gRPC worker without `--runtime` is probed as, in order.
    pub const PROBE_ORDER: [&'static str; 3] = ["sglang", "vllm", "atom"];

    /// `probe` on each of `PROBE_ORDER` in turn: the first answer, with its runtime.
    pub async fn probe_runtimes<T, Fut>(
        probe: impl Fn(&'static str) -> Fut,
    ) -> Result<(T, &'static str), String>
    where
        Fut: Future<Output = Result<T, String>>,
    {
        let mut last = String::new();
        for runtime in Self::PROBE_ORDER {
            match probe(runtime).await {
                Ok(answer) => return Ok((answer, runtime)),
                Err(e) => last = e,
            }
        }
        Err(format!("tried {}: {last}", Self::PROBE_ORDER.join(", ")))
    }

    /// Whether its health check passes only when it says healthy, as an HTTP worker's
    /// /health must answer 2xx. SGLang's and vLLM's pass on any answer, as before ATOM's.
    pub fn must_say_healthy(&self) -> bool {
        matches!(self, Self::Atom(_))
    }

    pub async fn connect(
        url: &str,
        runtime_type: &str,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        match runtime_type {
            "sglang" => Ok(Self::Sglang(SglangSchedulerClient::connect(url).await?)),
            "vllm" => Ok(Self::Vllm(VllmEngineClient::connect(url).await?)),
            "atom" => Ok(Self::Atom(AtomClient::connect(url).await?)),
            _ => Err(format!("Unknown runtime type: {}", runtime_type).into()),
        }
    }

    pub async fn health_check(
        &self,
    ) -> Result<HealthCheckResponse, Box<dyn std::error::Error + Send + Sync>> {
        match self {
            Self::Sglang(client) => {
                let resp = client.health_check().await?;
                Ok(HealthCheckResponse {
                    healthy: resp.healthy,
                    message: resp.message,
                })
            }
            Self::Vllm(client) => {
                let resp = client.health_check().await?;
                Ok(HealthCheckResponse {
                    healthy: resp.healthy,
                    message: resp.message,
                })
            }
            Self::Atom(client) => {
                let resp = client.health_check().await?;
                Ok(HealthCheckResponse {
                    healthy: resp.healthy,
                    message: resp.message,
                })
            }
        }
    }

    pub async fn get_model_info(
        &self,
    ) -> Result<ModelInfo, Box<dyn std::error::Error + Send + Sync>> {
        match self {
            Self::Sglang(client) => {
                let info = client.get_model_info().await?;
                Ok(ModelInfo::Sglang(Box::new(info)))
            }
            Self::Vllm(client) => {
                let info = client.get_model_info().await?;
                Ok(ModelInfo::Vllm(info))
            }
            Self::Atom(client) => {
                let info = client.get_model_info().await?;
                Ok(ModelInfo::Atom(Box::new(info)))
            }
        }
    }

    pub async fn generate(
        &mut self,
        req: ProtoGenerateRequest,
    ) -> Result<ProtoStream, Box<dyn std::error::Error + Send + Sync>> {
        match (self, req) {
            (Self::Sglang(client), ProtoGenerateRequest::Sglang(boxed_req)) => {
                let stream = client.generate(*boxed_req).await?;
                Ok(ProtoStream::Sglang(stream))
            }
            (Self::Vllm(client), ProtoGenerateRequest::Vllm(boxed_req)) => {
                let stream = client.generate(*boxed_req).await?;
                Ok(ProtoStream::vllm(stream))
            }
            _ => panic!("Mismatched client and request types"),
        }
    }

    pub async fn embed(
        &mut self,
        req: ProtoEmbedRequest,
    ) -> Result<ProtoEmbedResponse, Box<dyn std::error::Error + Send + Sync>> {
        match (self, req) {
            (Self::Sglang(client), ProtoEmbedRequest::Sglang(boxed_req)) => {
                let resp = client.embed(*boxed_req).await?;
                Ok(ProtoEmbedResponse::Sglang(resp))
            }
            _ => panic!("Mismatched client and request types or unsupported embedding backend"),
        }
    }
}

pub enum ModelInfo {
    Sglang(Box<mesh_grpc::sglang_proto::GetModelInfoResponse>),
    Vllm(vllm_proto::GetModelInfoResponse),
    Atom(Box<crate::atom_engine::grpc::GetModelInfoResponse>),
}

impl ModelInfo {
    /// Project the proto into a label map, dropping zero/empty/false fields.
    pub fn to_labels(&self) -> std::collections::HashMap<String, String> {
        let mut labels = std::collections::HashMap::new();

        let value = match self {
            ModelInfo::Sglang(info) => serde_json::to_value(info).ok(),
            ModelInfo::Vllm(info) => serde_json::to_value(info).ok(),
            ModelInfo::Atom(info) => serde_json::to_value(info).ok(),
        };

        if let Some(serde_json::Value::Object(obj)) = value {
            for (key, val) in obj {
                match val {
                    serde_json::Value::String(s) if !s.is_empty() => {
                        labels.insert(key, s);
                    }
                    serde_json::Value::Number(n) if n.as_i64().unwrap_or(0) > 0 => {
                        labels.insert(key, n.to_string());
                    }
                    serde_json::Value::Bool(true) => {
                        labels.insert(key, "true".to_string());
                    }
                    serde_json::Value::Array(arr) if !arr.is_empty() => {
                        if let Ok(json_str) = serde_json::to_string(&arr) {
                            labels.insert(key, json_str);
                        }
                    }
                    _ => {}
                }
            }
        }
        // ATOM names its own formats; the parsers atomesh reads them with.
        if let ModelInfo::Atom(info) = self {
            use crate::routers::grpc::engine::atom::{reasoning_parser, tool_call_parser};
            let format = info.tool_call_format.as_deref();
            let end_marker = info.reasoning_end_marker.as_deref();
            // A worker naming no format parses no tool calls; one atomesh has no name for
            // is left to the model-name mapping.
            let tool = format.map_or(Some("passthrough"), tool_call_parser);
            for (key, parser) in [
                ("tool_call_parser", tool.map(str::to_string)),
                ("reasoning_parser", end_marker.and_then(reasoning_parser)),
            ] {
                if let Some(parser) = parser {
                    labels.insert(key.to_string(), parser);
                }
            }
        }

        labels
    }
}

pub(crate) async fn get_grpc_client_from_worker(
    worker: &Arc<dyn Worker>,
) -> Result<GrpcClient, Response> {
    let client_arc = worker
        .get_grpc_client()
        .await
        .map_err(|e| {
            error!(
                function = "get_grpc_client_from_worker",
                error = %e,
                "Failed to get gRPC client from worker"
            );
            error::internal_error(
                "get_grpc_client_failed",
                format!("Failed to get gRPC client: {}", e),
            )
        })?
        .ok_or_else(|| {
            error!(
                function = "get_grpc_client_from_worker",
                "Selected worker not configured for gRPC"
            );
            error::internal_error(
                "worker_not_configured_for_grpc",
                "Selected worker is not configured for gRPC",
            )
        })?;

    Ok((*client_arc).clone())
}
