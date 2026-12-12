//! Assemble and run the HTTP/WebSocket server from a [`ServerCtx`].
//!
//! Keeping this in the library lets a deployment depend on `harness-agent` as
//! a crate, wire its own [`AppResolver`] and [`TokenVerifier`], and start the
//! server without copying the router setup or changing this repository.

use std::error::Error;

use agent_client_protocol_http::{AcpHttpServer, CorsOptions, ServerOptions};
use axum::Router;

use crate::agent::{ServerCtx, build_agent};
use crate::api;

/// Serve ACP and the `/api/*` REST endpoints on `bind_addr` until Ctrl-C,
/// then drain queued session writes before returning.
pub async fn serve(ctx: ServerCtx, bind_addr: &str) -> Result<(), Box<dyn Error>> {
    let acp_router = AcpHttpServer::new({
        let ctx = ctx.clone();
        move || build_agent(ctx.clone())
    })
    .with_options(
        ServerOptions::default()
            .with_cors(CorsOptions::allow_any_origin())
            .with_health_endpoint(true),
    )
    .into_router();

    let app: Router = acp_router.merge(api::router(api::ApiState::from_ctx(
        &ctx,
        reqwest::Client::new(),
    )));

    let listener = tokio::net::TcpListener::bind(bind_addr).await?;
    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    ctx.sessions.close().await?;
    Ok(())
}
