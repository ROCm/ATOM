//! Virtual backend worker implementations and worker-pool orchestration.

pub mod engine;
pub mod golden_assert;
pub mod grpc;
pub mod http;
pub mod kv_publisher;
pub mod metrics;
pub mod mock_case;
pub mod pool;
pub mod req_metrics;
pub mod replay_case_store;
pub mod request;
pub mod request_log;
pub mod router_tokens;

pub use engine::{
    Answering, Backend, EngineConfig, Handoff, Leg, PdRole, Request, Served, ServiceConfig,
    StepGroup, UnitStats, VirtualEngine,
};
pub use golden_assert::{
    any_json_contains, assert_any_json_contains, assert_json_contains, json_contains, GoldenAssert,
};
pub use grpc::VirtualGrpcWorker;
pub use http::VirtualWorker;
pub use kv_publisher::KvEventConfig;
pub use mock_case::{BackendFixture, ConnectionModeFixture, MockCase, WorkerKindFixture};
pub use pool::{
    VirtualWorkerInstance, VirtualWorkerPool, VirtualWorkerPoolConfig, VirtualWorkerSpec,
};
pub use replay_case_store::ReplayCaseStore;
pub use request::{
    VirtualRequest, VirtualRequestEndpoint, VirtualRequestMode, VirtualRequestPipeline,
    VirtualRequestPipelineConfig, VirtualRequestPipelineResult, VirtualResponse,
};
pub use router_tokens::{ModelTokenizer, RouterTokens};
