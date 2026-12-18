//! `ATOMESH_VLLM_GRPC_CONNECTIONS` through the vLLM gRPC client's own
//! constructor. The width is read once per process, so this test runs in a
//! binary of its own and sets the variable before anything reads it.

use mesh::routers::grpc::engine::vllm_engine::{
    connections_per_worker, VllmEngineClient, DEFAULT_CONNECTIONS_PER_WORKER,
};

#[tokio::test]
async fn configured_connections_reach_the_vllm_client() {
    std::env::set_var("ATOMESH_VLLM_GRPC_CONNECTIONS", "3");
    assert_ne!(DEFAULT_CONNECTIONS_PER_WORKER, 3);
    // An HTTP/2 server for the first connection, which is dialled at once.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, axum::Router::new()).await });

    let client = VllmEngineClient::connect(&format!("grpc://{address}"))
        .await
        .unwrap();
    assert_eq!(client.connections(), 3);
    assert_eq!(connections_per_worker(), 3);
}
