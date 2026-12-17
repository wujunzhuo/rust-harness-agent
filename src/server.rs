//! Assemble and run the HTTP server from a [`ServerCtx`].
//!
//! Keeping this in the library lets a deployment depend on `harness-agent` as
//! a crate, wire its own [`AgentProfileResolver`] and [`TokenVerifier`], and start the
//! server without copying the router setup or changing this repository.
//!
//! The standalone demo's `/api/*` routes live behind the `demo` feature. A
//! shim built with `default-features = false` gets only AG-UI and `/health`: no
//! demo REST endpoints and no local token issuance are compiled into it.

use std::error::Error;

use axum::Router;
use axum::routing::get;

use crate::agent::ServerCtx;

/// Build the base router (`/health`) so a deployment can merge its own routes
/// into the same listener. HTTP turn routes are added by `serve`.
pub fn build_router(_ctx: ServerCtx) -> Router {
    Router::new().route("/health", get(|| async { "ok" }))
}

/// Serve HTTP on `bind_addr` until Ctrl-C, then drain queued session writes.
///
/// With the `demo` feature the `/api/*` REST router is merged in as well.
pub async fn serve(ctx: ServerCtx, bind_addr: &str) -> Result<(), Box<dyn Error>> {
    let agent: Router = build_router(ctx.clone())
        .merge(crate::turn_http::router(crate::turn_http::TurnHttpState {
            ctx: ctx.clone(),
        }))
        .merge(crate::chat_proxy::router(
            crate::chat_proxy::ChatProxyState::from_ctx(&ctx, reqwest::Client::new()),
        ));

    #[cfg(feature = "demo")]
    let agent = agent.merge(crate::api::router(crate::api::ApiState::from_ctx(
        &ctx,
        reqwest::Client::new(),
    )));

    let listener = tokio::net::TcpListener::bind(bind_addr).await?;
    axum::serve(listener, agent)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    ctx.sessions.close().await?;
    Ok(())
}
