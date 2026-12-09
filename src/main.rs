//! harness-agent server entry point.
//!
//! Architecture: a single axum router exposing the multi-tenant ACP v1 agent
//! at `/acp` (WebSocket + HTTP/SSE) plus `/health`. Every connection
//! authenticates against one tenant app; server-level settings come from a
//! JSON config file (see [`harness_agent::config`]) and per-app settings from
//! the config file (see [`harness_agent::apps`]). A background task garbage
//! collects idle sessions past the configured TTL.

use std::error::Error;
use std::path::Path;
use std::time::Duration;

use agent_client_protocol_http::{AcpHttpServer, CorsOptions, ServerOptions};

use harness_agent::agent::{ServerCtx, build_agent};
use harness_agent::apps::AppsRegistry;
use harness_agent::config::{DEFAULT_CONFIG_PATH, ServerConfig};

/// How often the session GC sweeps for expired sessions.
const GC_INTERVAL: Duration = Duration::from_secs(60);

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| {
                "harness_agent=info,agent_client_protocol=warn,agent_client_protocol_http=warn"
                    .into()
            }),
        )
        .init();

    let config = ServerConfig::load(Path::new(DEFAULT_CONFIG_PATH))?;
    // Fail fast: an unreadable or invalid config means no client could ever
    // authenticate, so refuse to start instead of failing per connection.
    let registry = AppsRegistry::load_dir(&config.apps_dir)?;
    let app_ids: Vec<&str> = registry.apps.iter().map(|app| app.id.as_str()).collect();
    tracing::info!(
        bind_addr = %config.bind_addr,
        apps_dir = %config.apps_dir.display(),
        apps = ?app_ids,
        session_ttl_secs = config.session_ttl.as_secs(),
        "harness-agent starting"
    );

    if let Some(parent) = config
        .db_path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent)?;
    }
    let server = ServerCtx::open(config.apps_dir.clone(), config.session_ttl, &config.db_path)?;

    // Session GC: drop sessions idle past the TTL and without a turn slot.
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
    //
    // CORS is opened to any origin so the standalone browser demo (web/) can
    // connect — browsers always send an Origin header, which the default
    // (disabled) policy rejects. Prototype-only; restrict before production.
    // The SDK installs `GET /health` by default; keep it explicit so the
    // endpoint survives option changes (the 404 in the demo came from the
    // Python static server, not from this router).
    let agent_server = server.clone();
    let app = AcpHttpServer::new(move || build_agent(agent_server.clone()))
        .with_options(
            ServerOptions::default()
                .with_cors(CorsOptions::allow_any_origin())
                .with_health_endpoint(true),
        )
        .into_router();

    let listener = tokio::net::TcpListener::bind(&config.bind_addr).await?;
    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    // Graceful shutdown: the server has stopped accepting work, so drain
    // queued writes before the process exits.
    server.sessions.close().await?;
    Ok(())
}
