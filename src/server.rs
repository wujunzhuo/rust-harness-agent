//! Assemble and run the HTTP server from a [`ServerCtx`].
//!
//! `build_router` can be merged into another router by library users.
//!
//! The standalone demo's `/api/*` routes and local token issuance live behind
//! the `demo` feature. With `default-features = false`, they are not compiled.

use std::error::Error;

use axum::Router;
use axum::routing::get;
use tower_http::cors::CorsLayer;

use crate::agent::ServerCtx;

/// Build the base router (`/health`) so callers can merge other routes
/// into the same listener. `serve` also merges the turn routes and, with the
/// `demo` feature, the `/api/*` router; custom wiring should merge
/// [`crate::turn_http::router`] itself.
pub fn build_router(_ctx: ServerCtx) -> Router {
    Router::new().route("/health", get(|| async { "ok" }))
}

/// Serve HTTP on `bind_addr` until Ctrl-C, then drain queued session writes.
///
/// With the `demo` feature the `/api/*` REST router is merged in as well.
pub async fn serve(ctx: ServerCtx, bind_addr: &str) -> Result<(), Box<dyn Error>> {
    let agent: Router = build_router(ctx.clone()).merge(crate::turn_http::router(
        crate::turn_http::TurnHttpState { ctx: ctx.clone() },
    ));

    #[cfg(feature = "demo")]
    let agent = agent.merge(crate::api::router(crate::api::ApiState::from_ctx(
        &ctx,
        reqwest::Client::new(),
    )));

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
