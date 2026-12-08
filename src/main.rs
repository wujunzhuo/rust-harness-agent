//! harness-agent server entry point.
//!
//! Serves the multi-tenant ACP v1 agent over HTTP/WebSocket at `/acp` (plus
//! `/health`):
//!
//! ```text
//! ws://127.0.0.1:8080          # WebSocket transport (ACP v1)
//! http://127.0.0.1:8080/acp    # HTTP/SSE transport, same protocol
//! ```
//!
//! Every connection authenticates with one tenant app's token (see
//! [`harness_agent::apps`] for the apps file format). Server-level settings
//! come from the environment; see [`harness_agent::config`].

use std::error::Error;
use std::time::Duration;

use agent_client_protocol_http::AcpHttpServer;

use harness_agent::agent::{ServerCtx, build_agent};
use harness_agent::apps::AppsRegistry;
use harness_agent::config::ServerConfig;
use harness_agent::session::SessionRegistry;

/// How often the session GC sweeps for expired sessions.
const GC_INTERVAL: Duration = Duration::from_secs(60);

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| {
                "harness_agent=info,agent_client_protocol=warn,agent_client_protocol_http=warn".into()
            }),
        )
        .init();

    let config = ServerConfig::from_env();
    // Fail fast: an unreadable or invalid apps file means no client could
    // ever authenticate, so refuse to start instead of failing per connection.
    let registry = AppsRegistry::load(&config.apps_file)?;
    let app_ids: Vec<&str> = registry.apps.iter().map(|app| app.id.as_str()).collect();
    tracing::info!(
        bind_addr = %config.bind_addr,
        apps = ?app_ids,
        session_ttl_secs = config.session_ttl.as_secs(),
        "harness-agent starting"
    );

    let server = ServerCtx {
        apps_file: config.apps_file.clone(),
        sessions: SessionRegistry::new(),
        session_ttl: config.session_ttl,
    };

    // Session GC: drop sessions idle past the TTL (and without a live turn).
    // Sessions survive disconnects so a reconnect within the TTL can reuse
    // them by id.
    let gc_sessions = server.sessions.clone();
    let ttl = server.session_ttl;
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(GC_INTERVAL);
        ticker.tick().await; // the first tick completes immediately
        loop {
            ticker.tick().await;
            let evicted = gc_sessions.evict_expired(ttl).await;
            if evicted > 0 {
                tracing::debug!(evicted, "expired sessions evicted");
            }
        }
    });

    // One agent component per connection; all share `server`.
    let app = AcpHttpServer::new(move || build_agent(server.clone())).into_router();

    let listener = tokio::net::TcpListener::bind(&config.bind_addr).await?;
    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}