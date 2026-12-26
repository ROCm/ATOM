#![allow(dead_code)]

//! Fixture-driven Atomesh mocker utilities.
//!
//! This crate contains reusable mocker primitives for Atomesh integration tests:
//! fixture schemas, virtual requests, replay stores, virtual backend workers,
//! golden response assertions, and full harness execution.

pub mod app_helpers;
pub mod cache_model;
#[cfg(test)]
mod cache_routing_tests;
pub mod service_model;
pub mod test_harness;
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
