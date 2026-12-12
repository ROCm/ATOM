#![allow(dead_code)]

//! Fixture-driven Atomesh mocker utilities.
//!
//! This crate contains reusable mocker primitives for Atomesh integration tests:
//! fixture schemas, virtual requests, replay stores, virtual backend workers,
//! golden response assertions, and full harness execution.

pub mod agentx_chains;
pub mod app_helpers;
pub mod cache_model;
#[cfg(test)]
mod cache_routing_tests;
pub mod calibrate;
pub mod chat;
pub mod replay;
#[cfg(test)]
mod replay_tests;
pub mod run_dir;
#[cfg(test)]
mod run_dir_tests;
pub mod scenario;
pub mod service_model;
pub mod test_harness;
pub mod trace;
pub mod trace_gen;
pub mod trace_import;
pub mod trace_stat;
pub mod virtual_workers;

pub use test_harness::{TestHarness, TestHarnessResult};
pub use virtual_workers::{
    any_json_contains, assert_any_json_contains, assert_json_contains, json_contains, Answering,
    BackendFixture, ConnectionModeFixture, EngineConfig, GoldenAssert, KvEventConfig, MockCase,
    ReplayCaseStore, Served, ServiceConfig, UnitStats, VirtualEngine, VirtualGrpcWorker,
    VirtualRequest, VirtualRequestEndpoint, VirtualRequestMode, VirtualRequestPipeline,
    VirtualRequestPipelineConfig, VirtualRequestPipelineResult, VirtualResponse, VirtualWorker,
    VirtualWorkerInstance, VirtualWorkerPool, VirtualWorkerPoolConfig, VirtualWorkerSpec,
    WorkerKindFixture,
};
