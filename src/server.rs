//! Assemble and run the HTTP server from a [`ServerCtx`].
//!
//! `build_router` can be merged into another router by library users.

use std::error::Error;

use axum::Router;
use axum::routing::get;
use tower_http::cors::CorsLayer;

use crate::agent::ServerCtx;

/// Build the base router (`/health`) so callers can merge other routes into
/// the same listener. `serve` also merges the turn routes; custom wiring should
/// merge [`crate::turn::http::router`] itself.
pub fn build_router(_ctx: ServerCtx) -> Router {
    Router::new().route("/health", get(|| async { "ok" }))
}

/// Serve HTTP on `bind_addr` until Ctrl-C, then drain queued session writes.
pub async fn serve(ctx: ServerCtx, bind_addr: &str) -> Result<(), Box<dyn Error>> {
    let agent: Router = build_router(ctx.clone()).merge(crate::turn::http::router(
        crate::turn::http::TurnHttpState { ctx: ctx.clone() },
    ));

    // Browsers connect directly to the SSE endpoint, so allow all origins.
    let agent = agent.layer(CorsLayer::permissive());

    let listener = tokio::net::TcpListener::bind(bind_addr).await?;
    axum::serve(listener, agent)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    ctx.sessions.close().await?;
    Ok(())
}
