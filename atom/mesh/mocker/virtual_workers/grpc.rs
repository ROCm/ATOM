//! Tonic-backed virtual gRPC worker for Atomesh harness tests.
//!
//! This worker implements the backend-specific gRPC services expected by
//! Atomesh's gRPC routers. It remains fixture-driven like `VirtualWorker`, but
//! exercises the real gRPC client, worker registration, and router execution path.

use std::{
    net::SocketAddr,
    pin::Pin,
    sync::{Arc, Mutex},
};

use futures_util::{stream, Stream};
use mesh_grpc::{
    sglang_proto::{
        self as sglang,
        sglang_scheduler_server::{SglangScheduler, SglangSchedulerServer},
    },
    vllm_proto::{
        self as vllm,
        vllm_engine_server::{VllmEngine, VllmEngineServer},
    },
    SglangSchedulerClient, VllmEngineClient,
};
use serde_json::Value;
use tokio::sync::oneshot;
use tonic::{transport::Server, Request, Response, Status};

use super::{
    request_log::RequestLog, BackendFixture, ConnectionModeFixture, EngineConfig, MockCase,
    VirtualEngine, WorkerKindFixture,
};

type SglangGenerateStream =
    Pin<Box<dyn Stream<Item = Result<sglang::GenerateResponse, Status>> + Send + 'static>>;
type VllmGenerateStream =
    Pin<Box<dyn Stream<Item = Result<vllm::GenerateResponse, Status>> + Send + 'static>>;

#[derive(Debug)]
pub struct VirtualGrpcWorker {
    case: MockCase,
    case_name: String,
    worker_kind: WorkerKindFixture,
    request_log: Arc<Mutex<RequestLog>>,
    engine_config: Option<EngineConfig>,
    engine: Option<Arc<VirtualEngine>>,
    shutdown_tx: Option<oneshot::Sender<()>>,
    shutdown_handle: Option<tokio::task::JoinHandle<()>>,
    pub url: Option<String>,
}

impl VirtualGrpcWorker {
    /// Create a virtual gRPC worker for a single fixture case.
    pub fn new(case: MockCase) -> Result<Self, Box<dyn std::error::Error>> {
        if case.route.connection_mode != ConnectionModeFixture::Grpc {
            return Err("VirtualGrpcWorker requires a gRPC fixture".into());
        }

        Ok(Self {
            case: case.clone(),
            case_name: case.name.clone(),
            worker_kind: case.route.worker_kind.clone(),
            request_log: Arc::default(),
            engine_config: None,
            engine: None,
            shutdown_tx: None,
            shutdown_handle: None,
            url: None,
        })
    }

    /// Serve in cache mode: an engine models the worker's cache, and the worker reports
    /// what it reused of the prompt the router sent it.
    pub fn with_engine(mut self, config: EngineConfig) -> Self {
        self.engine_config = Some(config);
        self
    }

    pub fn case_name(&self) -> &str {
        &self.case_name
    }

    pub fn worker_kind(&self) -> &WorkerKindFixture {
        &self.worker_kind
    }

    /// The endpoints the worker was asked on last, oldest first.
    pub fn request_log(&self) -> Vec<String> {
        self.request_log.lock().unwrap().entries()
    }

    /// Start the tonic worker on a random local port and wait for readiness.
    pub async fn start(&mut self) -> Result<String, Box<dyn std::error::Error>> {
        let port = portpicker::pick_unused_port().expect("no free port for virtual gRPC worker");
        self.start_on("127.0.0.1", port).await
    }

    /// Start the tonic worker on a deterministic host and port.
    pub async fn start_on(
        &mut self,
        host: &str,
        port: u16,
    ) -> Result<String, Box<dyn std::error::Error>> {
        let addr: SocketAddr = format!("{}:{}", host, port).parse()?;
        self.start_with_addr(host, port, addr).await
    }

    async fn start_with_addr(
        &mut self,
        host: &str,
        port: u16,
        addr: SocketAddr,
    ) -> Result<String, Box<dyn std::error::Error>> {
        let url = format!("grpc://{}:{}", host, port);
        if let Some(config) = self.engine_config.clone() {
            let engine = VirtualEngine::start(config)?.publish_at(host).await?;
            self.engine = Some(Arc::new(engine));
        }
        let service = VirtualGrpcServiceState {
            case: self.case.clone(),
            request_log: Arc::clone(&self.request_log),
            engine: self.engine.clone(),
        };

        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
        let backend = self.case.route.backend.clone();
        let handle = match backend {
            BackendFixture::Sglang => tokio::spawn(async move {
                let server = Server::builder()
                    .add_service(SglangSchedulerServer::new(SglangVirtualGrpcService {
                        state: service,
                    }))
                    .serve_with_shutdown(addr, async move {
                        let _ = shutdown_rx.await;
                    });
                if let Err(error) = server.await {
                    eprintln!("virtual SGLang gRPC worker error on {}: {}", addr, error);
                }
            }),
            BackendFixture::Vllm => tokio::spawn(async move {
                let server = Server::builder()
                    .add_service(VllmEngineServer::new(VllmVirtualGrpcService {
                        state: service,
                    }))
                    .serve_with_shutdown(addr, async move {
                        let _ = shutdown_rx.await;
                    });
                if let Err(error) = server.await {
                    eprintln!("virtual vLLM gRPC worker error on {}: {}", addr, error);
                }
            }),
        };

        self.shutdown_tx = Some(shutdown_tx);
        self.shutdown_handle = Some(handle);
        self.url = Some(url.clone());
        wait_until_ready(&url, &self.case.route.backend).await?;
        Ok(url)
    }

    /// Stop the worker and wait briefly for the tonic server task to exit.
    pub async fn stop(&mut self) {
        if let Some(shutdown_tx) = self.shutdown_tx.take() {
            let _ = shutdown_tx.send(());
        }

        if let Some(handle) = self.shutdown_handle.take() {
            let _ = tokio::time::timeout(tokio::time::Duration::from_secs(5), handle).await;
        }
    }
}

impl Drop for VirtualGrpcWorker {
    fn drop(&mut self) {
        if let Some(shutdown_tx) = self.shutdown_tx.take() {
            let _ = shutdown_tx.send(());
        }
    }
}

#[derive(Clone)]
struct VirtualGrpcServiceState {
    case: MockCase,
    request_log: Arc<Mutex<RequestLog>>,
    engine: Option<Arc<VirtualEngine>>,
}

impl VirtualGrpcServiceState {
    /// The fixture's answer, and in cache mode what the engine reused of the prompt, which
    /// is the tokens the router routed the request by, on the DP rank the request names.
    ///
    /// A rank the worker does not have is refused: served by another, a request the router
    /// sent astray would pass for one it placed.
    async fn answer(&self, prompt: &[u32], rank: Option<i32>) -> Result<(Vec<u32>, u32), Status> {
        let output_ids = expected_output_ids(&self.case.expected_response.body);
        let rank = rank.and_then(|rank| usize::try_from(rank).ok());
        let Some(engine) = &self.engine else {
            return Ok((output_ids, 0));
        };
        let ranks = engine.config().dp_size;
        if let Some(rank) = rank.filter(|rank| *rank >= ranks) {
            let unknown = format!("data_parallel_rank {rank}: the worker has {ranks} DP ranks");
            return Err(Status::invalid_argument(unknown));
        }
        let answering = engine.answer(rank, prompt, output_ids.clone()).await;
        let cached = answering.finish().await.cached_tokens as u32;
        Ok((output_ids, cached))
    }
}

#[derive(Clone)]
struct SglangVirtualGrpcService {
    state: VirtualGrpcServiceState,
}

#[derive(Clone)]
struct VllmVirtualGrpcService {
    state: VirtualGrpcServiceState,
}

#[tonic::async_trait]
impl SglangScheduler for SglangVirtualGrpcService {
    type GenerateStream = SglangGenerateStream;

    async fn generate(
        &self,
        request: Request<sglang::GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        self.state
            .request_log
            .lock()
            .unwrap()
            .push("generate".to_string());
        let request = request.into_inner();
        let tokenized = request.tokenized.as_ref();
        let prompt = tokenized.map_or(&[][..], |tokenized| &tokenized.input_ids[..]);
        let rank = Some(request.data_parallel_rank);
        let (output_ids, cached) = self.state.answer(prompt, rank).await?;
        let complete = sglang::GenerateComplete {
            output_ids,
            finish_reason: "stop".to_string(),
            prompt_tokens: prompt.len() as i32,
            completion_tokens: 2,
            cached_tokens: cached as i32,
            output_logprobs: None,
            all_hidden_states: Vec::new(),
            matched_stop: None,
            input_logprobs: None,
            index: 0,
        };
        let response = sglang::GenerateResponse {
            request_id: request.request_id,
            response: Some(sglang::generate_response::Response::Complete(complete)),
        };

        Ok(Response::new(Box::pin(stream::iter(vec![Ok(response)]))))
    }

    async fn embed(
        &self,
        _request: Request<sglang::EmbedRequest>,
    ) -> Result<Response<sglang::EmbedResponse>, Status> {
        self.state
            .request_log
            .lock()
            .unwrap()
            .push("embed".to_string());
        Err(Status::unimplemented(
            "virtual gRPC embed is not implemented",
        ))
    }

    async fn health_check(
        &self,
        _request: Request<sglang::HealthCheckRequest>,
    ) -> Result<Response<sglang::HealthCheckResponse>, Status> {
        self.state
            .request_log
            .lock()
            .unwrap()
            .push("health_check".to_string());
        Ok(Response::new(sglang::HealthCheckResponse {
            healthy: true,
            message: "healthy".to_string(),
        }))
    }

    async fn abort(
        &self,
        _request: Request<sglang::AbortRequest>,
    ) -> Result<Response<sglang::AbortResponse>, Status> {
        self.state
            .request_log
            .lock()
            .unwrap()
            .push("abort".to_string());
        Ok(Response::new(sglang::AbortResponse {
            success: true,
            message: "aborted".to_string(),
        }))
    }

    async fn get_model_info(
        &self,
        _request: Request<sglang::GetModelInfoRequest>,
    ) -> Result<Response<sglang::GetModelInfoResponse>, Status> {
        self.state
            .request_log
            .lock()
            .unwrap()
            .push("get_model_info".to_string());
        Ok(Response::new(sglang::GetModelInfoResponse {
            model_path: self.state.case.model.clone(),
            tokenizer_path: "mock-tokenizer".to_string(),
            is_generation: true,
            preferred_sampling_params: String::new(),
            weight_version: "virtual".to_string(),
            served_model_name: self.state.case.model.clone(),
            max_context_length: 32768,
            vocab_size: 16,
            supports_vision: false,
            model_type: "virtual".to_string(),
            eos_token_ids: vec![999],
            pad_token_id: 0,
            bos_token_id: 1000,
            max_req_input_len: 32768,
            architectures: vec!["VirtualGrpcWorker".to_string()],
            id2label_json: String::new(),
            num_labels: 0,
        }))
    }

    async fn get_server_info(
        &self,
        _request: Request<sglang::GetServerInfoRequest>,
    ) -> Result<Response<sglang::GetServerInfoResponse>, Status> {
        self.state
            .request_log
            .lock()
            .unwrap()
            .push("get_server_info".to_string());
        Ok(Response::new(sglang::GetServerInfoResponse {
            server_args: None,
            scheduler_info: None,
            active_requests: 0,
            is_paused: false,
            last_receive_timestamp: 0.0,
            uptime_seconds: 0.0,
            sglang_version: "virtual-worker".to_string(),
            server_type: "grpc".to_string(),
            start_time: None,
        }))
    }

    async fn get_loads(
        &self,
        _request: Request<sglang::GetLoadsRequest>,
    ) -> Result<Response<sglang::GetLoadsResponse>, Status> {
        self.state
            .request_log
            .lock()
            .unwrap()
            .push("get_loads".to_string());
        Ok(Response::new(sglang::GetLoadsResponse::default()))
    }
}

#[tonic::async_trait]
impl VllmEngine for VllmVirtualGrpcService {
    type GenerateStream = VllmGenerateStream;

    async fn generate(
        &self,
        request: Request<vllm::GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        self.state
            .request_log
            .lock()
            .unwrap()
            .push("generate".to_string());
        let request = request.into_inner();
        let prompt = match &request.input {
            Some(vllm::generate_request::Input::Tokenized(tokenized)) => &tokenized.input_ids[..],
            _ => &[][..],
        };
        let (output_ids, cached_tokens) = self.state.answer(prompt, None).await?;
        let complete = vllm::GenerateComplete {
            output_ids,
            finish_reason: "stop".to_string(),
            prompt_tokens: prompt.len() as u32,
            completion_tokens: 2,
            cached_tokens,
        };
        let response = vllm::GenerateResponse {
            response: Some(vllm::generate_response::Response::Complete(complete)),
        };

        Ok(Response::new(Box::pin(stream::iter(vec![Ok(response)]))))
    }

    async fn embed(
        &self,
        _request: Request<vllm::EmbedRequest>,
    ) -> Result<Response<vllm::EmbedResponse>, Status> {
        self.state
            .request_log
            .lock()
            .unwrap()
            .push("embed".to_string());
        Err(Status::unimplemented(
            "virtual vLLM embed is not implemented",
        ))
    }

    async fn health_check(
        &self,
        _request: Request<vllm::HealthCheckRequest>,
    ) -> Result<Response<vllm::HealthCheckResponse>, Status> {
        self.state
            .request_log
            .lock()
            .unwrap()
            .push("health_check".to_string());
        Ok(Response::new(vllm::HealthCheckResponse {
            healthy: true,
            message: "healthy".to_string(),
        }))
    }

    async fn abort(
        &self,
        _request: Request<vllm::AbortRequest>,
    ) -> Result<Response<vllm::AbortResponse>, Status> {
        self.state
            .request_log
            .lock()
            .unwrap()
            .push("abort".to_string());
        Ok(Response::new(vllm::AbortResponse {}))
    }

    async fn get_model_info(
        &self,
        _request: Request<vllm::GetModelInfoRequest>,
    ) -> Result<Response<vllm::GetModelInfoResponse>, Status> {
        self.state
            .request_log
            .lock()
            .unwrap()
            .push("get_model_info".to_string());
        Ok(Response::new(vllm::GetModelInfoResponse {
            model_path: self.state.case.model.clone(),
            is_generation: true,
            max_context_length: 32768,
            vocab_size: 16,
            supports_vision: false,
        }))
    }

    async fn get_server_info(
        &self,
        _request: Request<vllm::GetServerInfoRequest>,
    ) -> Result<Response<vllm::GetServerInfoResponse>, Status> {
        self.state
            .request_log
            .lock()
            .unwrap()
            .push("get_server_info".to_string());
        Ok(Response::new(vllm::GetServerInfoResponse {
            active_requests: 0,
            is_paused: false,
            last_receive_timestamp: 0.0,
            uptime_seconds: 0.0,
            server_type: "vllm-grpc".to_string(),
        }))
    }
}

async fn wait_until_ready(
    url: &str,
    backend: &BackendFixture,
) -> Result<(), Box<dyn std::error::Error>> {
    let deadline = tokio::time::Instant::now() + tokio::time::Duration::from_secs(3);

    loop {
        match backend {
            BackendFixture::Sglang => {
                if let Ok(client) = SglangSchedulerClient::connect(url).await {
                    if let Ok(response) = client.health_check().await {
                        if response.healthy {
                            return Ok(());
                        }
                    }
                }
            }
            BackendFixture::Vllm => {
                if let Ok(client) = VllmEngineClient::connect(url).await {
                    if let Ok(response) = client.health_check().await {
                        if response.healthy {
                            return Ok(());
                        }
                    }
                }
            }
        }

        if tokio::time::Instant::now() > deadline {
            return Err(format!("virtual gRPC worker at {} did not become ready", url).into());
        }

        tokio::time::sleep(tokio::time::Duration::from_millis(20)).await;
    }
}

// The production gRPC path returns token ids, then Atomesh decodes them through
// the test tokenizer. Keep this mapping tiny and explicit so fixture text drives
// the observed API response without depending on a real tokenizer model.
fn expected_output_ids(body: &Value) -> Vec<u32> {
    let text = body
        .as_array()
        .and_then(|items| items.first())
        .and_then(|item| item.get("text"))
        .and_then(Value::as_str)
        .or_else(|| body.get("text").and_then(Value::as_str))
        .unwrap_or("Hello world");

    text.split_whitespace()
        .filter_map(|token| match token {
            "Hello" => Some(1),
            "world" => Some(2),
            "test" => Some(3),
            "token" => Some(4),
            _ => None,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    /// In cache mode a gRPC worker reports what its engine reused of the ids the router
    /// sent it, the fixture's answer among those of the next turn; from its fixture alone
    /// it reports none.
    #[tokio::test]
    async fn a_worker_in_cache_mode_reports_what_it_reused_of_the_routers_ids() {
        let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures");
        let case = MockCase::from_fixture(fixtures.join("grpc_regular_generate.json")).unwrap();
        let config = EngineConfig {
            block_tokens: 2,
            ..Default::default()
        };
        let mut state = VirtualGrpcServiceState {
            case,
            request_log: Arc::default(),
            engine: Some(Arc::new(VirtualEngine::start(config).unwrap())),
        };
        let prompt: Vec<u32> = (10..19).collect();
        let first = state.answer(&prompt, Some(0)).await.unwrap();
        assert_eq!(first, (vec![1, 2], 0));
        let again = state.answer(&prompt, Some(0)).await.unwrap();
        assert_eq!(again, (vec![1, 2], 8));
        // The 9 + 2 tokens of the first turn fill 5 blocks of 2.
        let next = [prompt.as_slice(), &[1, 2], &[30, 31, 32]].concat();
        assert_eq!(state.answer(&next, Some(0)).await.unwrap().1, 10);
        // The worker has one rank: a request for another is refused, and not counted.
        let astray = state.answer(&next, Some(1)).await.unwrap_err();
        assert_eq!(astray.code(), tonic::Code::InvalidArgument, "{astray}");
        let engine = state.engine.take().unwrap();
        assert_eq!(engine.stats()[0].requests, 3);
        let plain = state.answer(&next, Some(1)).await.unwrap();
        assert_eq!(plain, (vec![1, 2], 0));
    }
}
