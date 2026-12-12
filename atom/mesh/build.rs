use std::process::Command;

const DEFAULT_VERSION: &str = "0.0.0";
const DEFAULT_PROJECT_NAME: &str = "atomesh";

/// Set a compile-time environment variable with the ATOM_MESH_ prefix
macro_rules! set_env {
    ($name:expr, $value:expr) => {
        println!("cargo:rustc-env=ATOM_MESH_{}={}", $name, $value);
    };
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // This crate's .protos are compiled by protox, but the smg-grpc-client
    // dependency's build script still runs protoc, so builds need it.
    {
        // The vLLM engine's gRPC protocol (`vllm serve --grpc`, smg-grpc-servicer):
        // `vllm_engine.proto` and `common.proto` of smg-grpc-client 1.17.0, as
        // published on crates.io (Apache-2.0, proto/licenses/smg.txt). The crate
        // itself cannot be a dependency: from 1.6.0 it needs openai-protocol
        // >=1.8, and this crate's whole OpenAI surface is openai-protocol 1.0
        // (`crate::protocols`). The SGLang client stays smg-grpc-client 1.0.0.
        const SMG_PROTO_DIR: &str = "proto/smg";
        let vllm_proto = protox::compile(["vllm_engine.proto"], [SMG_PROTO_DIR])?;
        tonic_prost_build::configure()
            .build_client(true)
            // The server half serves the in-process mock workers of the tests.
            .build_server(true)
            // Unimplemented by default, so a mock implements only what it serves.
            .generate_default_stubs(true)
            .type_attribute(
                "vllm.grpc.engine.GetModelInfoResponse",
                "#[derive(serde::Serialize)]",
            )
            .include_file("smg_vllm.rs")
            .compile_fds(vllm_proto)?;
        println!("cargo:rerun-if-changed={SMG_PROTO_DIR}");
    }
    {
        // ATOM's protos at their repository paths, by which atom_grpc.proto imports
        // engine_v1.proto; its engine_v1 fields take atom_engine::wire::pb's types.
        const REPO_ROOT: &str = "../..";
        const ENGINE_PROTO: &str = "atom/model_engine/zmq_protocol/engine_v1.proto";
        const GRPC_PROTO: &str = "atom/entrypoints/grpc/atom_grpc.proto";
        let engine_proto = protox::compile([ENGINE_PROTO], [REPO_ROOT])?;
        tonic_prost_build::configure()
            .build_client(false)
            .build_server(false)
            .compile_fds(engine_proto)?;
        let grpc_proto = protox::compile([GRPC_PROTO], [REPO_ROOT])?;
        tonic_prost_build::configure()
            .extern_path(".atom.engine.v1", "crate::atom_engine::wire::pb")
            .type_attribute(
                ".atom.grpc.v1.GetModelInfoResponse",
                "#[derive(serde::Serialize)]",
            )
            .compile_fds(grpc_proto)?;
        for proto in [ENGINE_PROTO, GRPC_PROTO] {
            println!("cargo:rerun-if-changed={REPO_ROOT}/{proto}");
        }
    }
    #[cfg(feature = "ext-proc")]
    {
        let ext_proc_protos = protox::compile(
            [
                "envoy/service/ext_proc/v3/external_processor.proto",
                "grpc/health/v1/health.proto",
            ],
            ["proto"],
        )?;
        tonic_prost_build::configure()
            .include_file("ext_proc.rs")
            .compile_fds(ext_proc_protos)?;
        println!("cargo:rerun-if-changed=proto");
    }
    // Rebuild triggers
    println!("cargo:rerun-if-changed=Cargo.toml");

    // Set version info environment variables
    // A wheel build names the version it is published as, which for a build
    // between releases is not Cargo.toml's (`0.2.0.dev202612070701`).
    println!("cargo:rerun-if-env-changed=ATOMESH_RELEASE_VERSION");
    let version = std::env::var("ATOMESH_RELEASE_VERSION")
        .ok()
        .filter(|version| !version.is_empty())
        .or_else(|| read_cargo_version().ok())
        .unwrap_or_else(|| DEFAULT_VERSION.to_string());
    let target = std::env::var("TARGET").unwrap_or_else(|_| get_rustc_host().unwrap_or_default());
    let profile = std::env::var("PROFILE").unwrap_or_default();

    set_env!("PROJECT_NAME", DEFAULT_PROJECT_NAME);
    set_env!("VERSION", version);
    set_env!(
        "BUILD_TIME",
        chrono::Utc::now().format("%Y-%m-%d %H:%M:%S UTC")
    );
    set_env!(
        "BUILD_MODE",
        if profile == "release" {
            "release"
        } else {
            "debug"
        }
    );
    set_env!("TARGET_TRIPLE", target);
    set_env!(
        "GIT_BRANCH",
        git_branch().unwrap_or_else(|| "unknown".into())
    );
    set_env!(
        "GIT_COMMIT",
        git_commit().unwrap_or_else(|| "unknown".into())
    );
    set_env!(
        "GIT_STATUS",
        git_status().unwrap_or_else(|| "unknown".into())
    );
    set_env!(
        "RUSTC_VERSION",
        rustc_version().unwrap_or_else(|| "unknown".into())
    );
    set_env!(
        "CARGO_VERSION",
        cargo_version().unwrap_or_else(|| "unknown".into())
    );

    Ok(())
}

fn read_cargo_version() -> Result<String, Box<dyn std::error::Error>> {
    let content = std::fs::read_to_string("Cargo.toml")?;
    let toml: toml::Value = toml::from_str(&content)?;
    toml.get("package")
        .and_then(|p| p.get("version"))
        .and_then(|v| v.as_str())
        .map(String::from)
        .ok_or_else(|| "Missing version in Cargo.toml".into())
}

fn run_cmd(cmd: &str, args: &[&str]) -> Option<String> {
    Command::new(cmd)
        .args(args)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
}

fn git_branch() -> Option<String> {
    run_cmd("git", &["rev-parse", "--abbrev-ref", "HEAD"])
}

fn git_commit() -> Option<String> {
    run_cmd("git", &["rev-parse", "--short", "HEAD"])
}

fn git_status() -> Option<String> {
    run_cmd("git", &["status", "--porcelain"])
        .map(|s| if s.is_empty() { "clean" } else { "dirty" }.into())
}

fn rustc_version() -> Option<String> {
    run_cmd("rustc", &["--version"])
}

fn cargo_version() -> Option<String> {
    run_cmd("cargo", &["--version"])
}

fn get_rustc_host() -> Option<String> {
    run_cmd("rustc", &["-vV"])?
        .lines()
        .find(|l| l.starts_with("host: "))
        .and_then(|l| l.strip_prefix("host: "))
        .map(|s| s.trim().to_string())
}
