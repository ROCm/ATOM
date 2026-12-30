//! Router implementations

use std::fmt::Debug;

use async_trait::async_trait;
use axum::{
    body::Body,
    extract::Request,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
};

use crate::protocols::{
    chat::ChatCompletionRequest, completion::CompletionRequest, generate::GenerateRequest,
    responses::ResponsesRequest,
};

#[cfg(feature = "python")]
pub mod atom_bridge;
/// Built without the `python` feature there is no token bridge, and so never
/// a runtime of one. The server still threads an `Option` of the runtime
/// through (`ServerConfig`, `AppContext`): this is its type there, which
/// nothing can construct.
#[cfg(not(feature = "python"))]
pub mod atom_bridge {
    use axum::response::Response;

    pub struct AtomBridgeRuntime {
        pub served_model_name: String,
        never: std::convert::Infallible,
    }

    /// The bridge's `/kv_transfer_info`, which the server routes to a runtime: never here.
    pub(crate) async fn kv_transfer_info(runtime: &AtomBridgeRuntime) -> Response {
        match runtime.never {}
    }

    /// The bridge's `/server_info`: as `kv_transfer_info`.
    pub(crate) async fn server_info(runtime: &AtomBridgeRuntime) -> Response {
        match runtime.never {}
    }

    /// The bridge's `/kv_event_sources`: as `kv_transfer_info`.
    pub(crate) async fn kv_event_sources(runtime: &AtomBridgeRuntime) -> Response {
        match runtime.never {}
    }
}
pub mod atom_worker;
pub mod comm;
pub mod factory;
pub mod grpc;
pub mod http_pd_router;
pub mod http_router;
pub mod ingress;
pub mod openai;
pub mod prepare;
pub mod render;
pub mod router_manager;
#[cfg(test)]
pub(crate) mod test_mocks;
pub mod token_handle;

pub use factory::RouterFactory;

/// A chat's body as the client sent it (`RouterTrait::sent_chat_body`).
pub type SentChatBody = std::sync::Arc<serde_json::Map<String, serde_json::Value>>;

/// A Responses request from its JSON body. The typed request fills in a
/// `medium` effort for a `reasoning` that names none, which the client did not
/// ask for (and ATOM's `/v1/responses` does not read): it is left unset.
fn responses_request(body: serde_json::Value) -> serde_json::Result<ResponsesRequest> {
    let unstated_effort = body
        .get("reasoning")
        .and_then(|r| r.as_object())
        .is_some_and(|r| r.get("effort").is_none_or(|e| e.is_null()));
    let mut request: ResponsesRequest = serde_json::from_value(body)?;
    if unstated_effort {
        if let Some(reasoning) = request.reasoning.as_mut() {
            reasoning.effort = None;
        }
    }
    Ok(request)
}

#[cfg(test)]
mod responses_request_tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn an_unstated_effort_stays_unset() {
        let effort = |reasoning| {
            let body = json!({"model": "m", "input": "hi", "reasoning": reasoning});
            let request = responses_request(body).unwrap();
            serde_json::to_value(request.reasoning.and_then(|r| r.effort)).unwrap()
        };
        assert_eq!(effort(json!({"summary": "auto"})), json!(null));
        assert_eq!(effort(json!({"effort": null})), json!(null));
        assert_eq!(effort(json!({"effort": "low"})), json!("low"));
    }
}

/// Core trait for all router implementations
///
/// This trait provides a unified interface for routing requests,
/// regardless of whether it's a regular router or PD router.
#[async_trait]
pub trait RouterTrait: Send + Sync + Debug {
    /// Get a reference to self as Any for downcasting
    fn as_any(&self) -> &dyn std::any::Any;

    /// Gracefully release router-owned resources during server shutdown.
    async fn shutdown(&self) {}

    /// Raw ingress dispatch. Native backends retain their existing typed API handling.
    async fn route_inference(
        &self,
        request: ingress::InferenceEnvelope,
        _app: &std::sync::Arc<crate::app_context::AppContext>,
    ) -> Response {
        use prepare::inference::ParsedInference;
        let sent = match &request.parsed {
            ParsedInference::Chat(_) => {
                match self.sent_chat_body(&request.body, request.metadata.model.as_deref()) {
                    Ok(sent) => sent,
                    Err(response) => return response,
                }
            }
            _ => None,
        };
        let (uri, headers, parsed, metadata) = request.into_native_parts();
        let headers = Some(&headers);
        let model = metadata.model.as_deref();
        match parsed {
            ParsedInference::Chat(body) => {
                self.route_chat_as_sent(headers, &body, sent, model).await
            }
            ParsedInference::Completion(body) => self.route_completion(headers, &body, model).await,
            ParsedInference::Generate(body) => self.route_generate(headers, &body, model).await,
            ParsedInference::Responses(body) => {
                use crate::protocols::validated::Normalizable;
                use validator::Validate;
                match responses_request(body) {
                    Ok(mut body) => {
                        body.normalize();
                        if let Err(err) = body.validate() {
                            return comm::error::IngressError::invalid(err.to_string())
                                .response(uri.path());
                        }
                        self.route_responses(headers, &body, model).await
                    }
                    Err(err) => {
                        comm::error::IngressError::invalid(err.to_string()).response(uri.path())
                    }
                }
            }
            ParsedInference::Messages(_) => comm::error::IngressError::new(
                StatusCode::NOT_IMPLEMENTED,
                "unsupported_api",
                "Messages requires an HTTP backend",
            )
            .response(uri.path()),
        }
    }

    /// Route a health generate request
    async fn health_generate(&self, _req: Request<Body>) -> Response {
        (
            StatusCode::NOT_IMPLEMENTED,
            "Health generate not implemented",
        )
            .into_response()
    }

    /// Get server information
    async fn get_server_info(&self, _req: Request<Body>) -> Response {
        (StatusCode::NOT_IMPLEMENTED, "Server info not implemented").into_response()
    }

    /// Get available models
    async fn get_models(&self, _req: Request<Body>) -> Response {
        (StatusCode::NOT_IMPLEMENTED, "Get models not implemented").into_response()
    }

    /// Get model information
    async fn get_model_info(&self, _req: Request<Body>) -> Response {
        (
            StatusCode::NOT_IMPLEMENTED,
            "Get model info not implemented",
        )
            .into_response()
    }

    /// Route a generate request
    async fn route_generate(
        &self,
        _headers: Option<&HeaderMap>,
        _body: &GenerateRequest,
        _model_id: Option<&str>,
    ) -> Response {
        (
            StatusCode::NOT_IMPLEMENTED,
            "Generate endpoint not implemented",
        )
            .into_response()
    }

    /// A chat's body as the client `sent` it (JSON bytes), read before the
    /// raw request is released, for a router whose prompt render reads fields
    /// the typed request drops (`chat_render`); the others keep none.
    fn sent_chat_body(
        &self,
        _sent: &[u8],
        _model_id: Option<&str>,
    ) -> Result<Option<SentChatBody>, Response> {
        Ok(None)
    }

    /// Route a chat completion request, given also its body as sent where
    /// `sent_chat_body` kept it. The others route the typed request.
    async fn route_chat_as_sent(
        &self,
        headers: Option<&HeaderMap>,
        body: &ChatCompletionRequest,
        _sent: Option<SentChatBody>,
        model_id: Option<&str>,
    ) -> Response {
        self.route_chat(headers, body, model_id).await
    }

    /// Route a chat completion request
    async fn route_chat(
        &self,
        _headers: Option<&HeaderMap>,
        _body: &ChatCompletionRequest,
        _model_id: Option<&str>,
    ) -> Response {
        (
            StatusCode::NOT_IMPLEMENTED,
            "Chat completions endpoint not implemented",
        )
            .into_response()
    }

    /// Route a completion request
    async fn route_completion(
        &self,
        _headers: Option<&HeaderMap>,
        _body: &CompletionRequest,
        _model_id: Option<&str>,
    ) -> Response {
        (
            StatusCode::NOT_IMPLEMENTED,
            "Completion endpoint not implemented",
        )
            .into_response()
    }

    /// Route a responses request
    async fn route_responses(
        &self,
        _headers: Option<&HeaderMap>,
        _body: &ResponsesRequest,
        _model_id: Option<&str>,
    ) -> Response {
        (
            StatusCode::NOT_IMPLEMENTED,
            "Responses endpoint not implemented",
        )
            .into_response()
    }

    /// Retrieve a stored/background response by id
    async fn get_response(
        &self,
        _headers: Option<&HeaderMap>,
        _response_id: &str,
        _query: Option<&str>,
    ) -> Response {
        (StatusCode::NOT_IMPLEMENTED, "Get response not implemented").into_response()
    }

    /// Cancel a background response by id
    async fn cancel_response(
        &self,
        _headers: Option<&HeaderMap>,
        _response_id: &str,
        _query: Option<&str>,
    ) -> Response {
        (
            StatusCode::NOT_IMPLEMENTED,
            "Cancel response not implemented",
        )
            .into_response()
    }

    /// Delete a response by id
    async fn delete_response(
        &self,
        _headers: Option<&HeaderMap>,
        _response_id: &str,
        _query: Option<&str>,
    ) -> Response {
        (
            StatusCode::NOT_IMPLEMENTED,
            "Responses delete endpoint not implemented",
        )
            .into_response()
    }

    /// List input items of a response by id
    async fn list_response_input_items(
        &self,
        _headers: Option<&HeaderMap>,
        _response_id: &str,
        _query: Option<&str>,
    ) -> Response {
        (
            StatusCode::NOT_IMPLEMENTED,
            "Responses list input items endpoint not implemented",
        )
            .into_response()
    }

    /// Get router type name
    fn router_type(&self) -> &'static str;

    /// Check if this is a PD router
    fn is_pd_mode(&self) -> bool {
        self.router_type() == "pd"
    }
}
