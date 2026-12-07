//! harness-agent server entry point.
//!
//! Serves the ACP v1 agent over HTTP/WebSocket at `/acp` (plus `/health`):
//!
//! ```text
//! ws://127.0.0.1:8080          # WebSocket transport (ACP v1)
//! http://127.0.0.1:8080/acp    # HTTP/SSE transport, same protocol
//! ```
//!
//! Configuration comes from the environment; see [`harness_agent::config`].

use std::error::Error;

use agent_client_protocol_http::AcpHttpServer;

use harness_agent::agent::{AgentState, build_agent};
use harness_agent::config::Config;

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| {
                "harness_agent=info,agent_client_protocol=warn,agent_client_protocol_http=warn".into()
            }),
        )
        .init();

    let config = Config::from_env();
    let bind_addr = config.bind_addr.clone();
    tracing::info!(
        %bind_addr,
        model = %config.llm_model,
        base_url = %config.llm_base_url,
        "harness-agent starting"
    );

    let state = AgentState::new(config);
    // One agent component per connection; all share `state`.
    let app = AcpHttpServer::new(move || build_agent(state.clone())).into_router();

    let listener = tokio::net::TcpListener::bind(&bind_addr).await?;
    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}