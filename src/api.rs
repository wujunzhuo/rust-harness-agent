//! Business REST API mounted under `/api/`.
//!
//! The API key never reaches the browser in either mode.
//!
use std::sync::Arc;
use std::time::Duration;

use axum::Json;
use axum::Router;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use serde::Serialize;

use crate::agent::ServerCtx;
use crate::agent_config::load_by_id;
use crate::agent_profile::{AgentProfile, AgentProfileResolver};
use crate::auth::{AuthContext, TokenVerifier};
use crate::config::ServerLimits;
use crate::http_error::{agent_error, error};
use crate::model_limits::DefaultModelLimits;

#[derive(Clone)]
pub struct ApiState {
    /// Profile lookup for already verified tokens.
    pub store: Arc<dyn AgentProfileResolver>,
    /// The single configured agent, used by the standalone demo token exchange.
    pub profile: AgentProfile,
    /// Verifies access tokens on every REST request.
    pub verifier: Arc<dyn TokenVerifier>,
    /// HMAC secret used only by the demo's token exchange.
    pub signing_secret: Option<String>,
    pub jwt_ttl: Duration,
    /// Secret accepted by the demo token exchange.
    /// HTTP client used to reach the agent's provider.
    pub http: reqwest::Client,
}

impl ApiState {
    /// Build the REST state from a server context, using the same agent
    /// resolver and token verifier as AG-UI connections.
    pub fn from_ctx(ctx: &ServerCtx, http: reqwest::Client) -> Self {
        Self {
            store: ctx.store.clone(),
            profile: ctx.demo.profile.clone(),
            verifier: ctx.verifier.clone(),
            signing_secret: ctx.demo.signing_secret.clone(),
            jwt_ttl: ctx.demo.jwt_ttl,
            http,
        }
    }
}

/// Build the `/api/*` router. Merge it with the AG-UI router in `main.rs`.
pub fn router(state: ApiState) -> Router {
    Router::new()
        .route("/api/agent", get(agent_info))
        .with_state(state)
}

/// Configuration stored on the agent row, for the browser header. These are the
/// *request* settings, not the model a provider may report on a response.
#[derive(Debug, Serialize)]
struct AgentInfoResponse {
    agent_id: String,
    model: String,
    /// `null` when the row stores no window and the agent discovers it at
    /// connection time.
    context_model_window: Option<usize>,
    context_max_output_tokens: usize,
}

/// Return the agent's configured model and context budgets. The JWT selects the
/// agent; nothing is discovered or persisted here.
pub async fn agent_info(State(state): State<ApiState>, headers: HeaderMap) -> Response {
    let access_token = match bearer_token(&headers) {
        Some(token) => token,
        None => return error(StatusCode::UNAUTHORIZED, "missing_access_token"),
    };
    let claims = match state.verifier.verify(access_token) {
        Ok(claims) => claims,
        Err(_) => return error(StatusCode::UNAUTHORIZED, "invalid_access_token"),
    };
    let auth = AuthContext::from_claims(&claims);
    let agent = match load_by_id(
        state.store.as_ref(),
        &ServerLimits::default(),
        &DefaultModelLimits,
        &auth,
    )
    .await
    {
        Ok(Some(agent)) => agent,
        Ok(None) => return error(StatusCode::UNAUTHORIZED, "unknown_agent"),
        Err(err) => return agent_error(&err, "agent_info"),
    };
    Json(AgentInfoResponse {
        agent_id: agent.agent_id,
        model: agent.config.llm_model.clone().unwrap_or_default(),
        context_model_window: Some(agent.config.context.model_window),
        context_max_output_tokens: agent.config.context.max_output_tokens,
    })
    .into_response()
}

fn bearer_token(headers: &HeaderMap) -> Option<&str> {
    let value = headers
        .get(axum::http::header::AUTHORIZATION)?
        .to_str()
        .ok()?;
    value
        .strip_prefix("Bearer ")
        .filter(|token| !token.is_empty())
}
