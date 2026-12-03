//! Unified gRPC client wrapper for SGLang, vLLM and ATOM backends, plus the
//! per-worker client lookup used by dispatch.

use std::sync::Arc;

use axum::response::Response;
use mesh_grpc::{SglangSchedulerClient, VllmEngineClient};
use tracing::error;

use crate::core::Worker;
use crate::routers::comm::error;
#[cfg(feature = "grpc-client")]
use crate::routers::grpc::engine::atom::AtomClient;
use crate::routers::grpc::engine::proto_stream_wrapper::{
    ProtoEmbedRequest, ProtoEmbedResponse, ProtoGenerateRequest, ProtoStream,
};

#[derive(Debug, Clone)]
pub struct HealthCheckResponse {
    pub healthy: bool,
    pub message: String,
}

#[derive(Clone)]
pub enum GrpcClient {
    Sglang(SglangSchedulerClient),
    Vllm(VllmEngineClient),
    #[cfg(feature = "grpc-client")]
    Atom(AtomClient),
}

impl GrpcClient {
    pub fn as_sglang(&self) -> &SglangSchedulerClient {
        match self {
            Self::Sglang(client) => client,
            Self::Vllm(_) => panic!("Expected SGLang client, got vLLM"),
            #[cfg(feature = "grpc-client")]
            Self::Atom(_) => panic!("Expected SGLang client, got ATOM"),
        }
    }

    pub fn as_sglang_mut(&mut self) -> &mut SglangSchedulerClient {
        match self {
            Self::Sglang(client) => client,
            Self::Vllm(_) => panic!("Expected SGLang client, got vLLM"),
            #[cfg(feature = "grpc-client")]
            Self::Atom(_) => panic!("Expected SGLang client, got ATOM"),
        }
    }

    pub fn as_vllm(&self) -> &VllmEngineClient {
        match self {
            Self::Vllm(client) => client,
            Self::Sglang(_) => panic!("Expected vLLM client, got SGLang"),
            #[cfg(feature = "grpc-client")]
            Self::Atom(_) => panic!("Expected vLLM client, got ATOM"),
        }
    }

    pub fn as_vllm_mut(&mut self) -> &mut VllmEngineClient {
        match self {
            Self::Vllm(client) => client,
            Self::Sglang(_) => panic!("Expected vLLM client, got SGLang"),
            #[cfg(feature = "grpc-client")]
            Self::Atom(_) => panic!("Expected vLLM client, got ATOM"),
        }
    }

    pub fn is_sglang(&self) -> bool {
        matches!(self, Self::Sglang(_))
    }

    pub fn is_vllm(&self) -> bool {
        matches!(self, Self::Vllm(_))
    }

    pub async fn connect(
        url: &str,
        runtime_type: &str,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        match runtime_type {
            "sglang" => Ok(Self::Sglang(SglangSchedulerClient::connect(url).await?)),
            "vllm" => Ok(Self::Vllm(VllmEngineClient::connect(url).await?)),
            #[cfg(feature = "grpc-client")]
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
            #[cfg(feature = "grpc-client")]
            Self::Atom(client) => {
                let resp = client.health_check().await?;
                Ok(HealthCheckResponse {
                    healthy: resp.healthy,
                    message: resp.message,
                })
            }
        }
    }

    /// Why this router refuses the worker: an ATOM worker's `atom.grpc.v1` protocol
    /// version differs from the router's. SGLang and vLLM workers report none.
    pub async fn protocol_refusal(
        &self,
    ) -> Result<Option<String>, Box<dyn std::error::Error + Send + Sync>> {
        #[cfg(feature = "grpc-client")]
        if let Self::Atom(client) = self {
            let version = client.get_server_info().await?.protocol_version;
            let current = crate::atom_engine::grpc::ProtocolVersion::Current as u32;
            return Ok((version != current).then(|| {
                format!("its atom.grpc.v1 protocol version is {version}, this router's {current}")
            }));
        }
        Ok(None)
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
            #[cfg(feature = "grpc-client")]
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
                Ok(ProtoStream::Vllm(stream))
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
    Vllm(mesh_grpc::vllm_proto::GetModelInfoResponse),
    #[cfg(feature = "grpc-client")]
    Atom(Box<crate::atom_engine::grpc::GetModelInfoResponse>),
}

impl ModelInfo {
    /// Project the proto into a label map, dropping zero/empty/false fields.
    pub fn to_labels(&self) -> std::collections::HashMap<String, String> {
        let mut labels = std::collections::HashMap::new();

        let value = match self {
            ModelInfo::Sglang(info) => serde_json::to_value(info).ok(),
            ModelInfo::Vllm(info) => serde_json::to_value(info).ok(),
            #[cfg(feature = "grpc-client")]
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
        #[cfg(feature = "grpc-client")]
        if let ModelInfo::Atom(info) = self {
            use crate::routers::grpc::engine::atom::{reasoning_parser, tool_call_parser};
            let format = info.tool_call_format.as_deref();
            let end_marker = info.reasoning_end_marker.as_deref();
            for (key, parser) in [
                (
                    "tool_call_parser",
                    format.and_then(tool_call_parser).map(str::to_string),
                ),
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
