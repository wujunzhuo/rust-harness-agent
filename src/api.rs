//! Business REST API mounted under `/api/`.
//!
//! `POST /api/access_token` is demo-only: the standalone Python server presents
//! the agent's API key and the opaque `subject` it has authenticated, and the
//! agent signs a JWT. Production deployments issue tokens in their own service
//! and this endpoint is disabled; the agent only verifies public-key tokens.
//! The API key never reaches the browser in either mode.
//!
//! `POST /api/v1/chat/completions` is a transparent, stateless proxy to the
//! agent's OpenAI-compatible provider. The JWT selects the agent; the request body
//! is forwarded verbatim except for a missing `model`, which is filled in
//! from the agent configuration. Responses — including SSE streams and error
//! bodies — are relayed unchanged.

use std::sync::Arc;
use std::time::Duration;

use axum::Json;
use axum::Router;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use serde::{Deserialize, Serialize};

use crate::agent::ServerCtx;
use crate::agent_config::{load_by_api_key, load_by_id};
use crate::agent_profile::{AgentProfileResolver, AgentProfileStore};
use crate::auth::{AuthContext, TokenVerifier, issue_access_token};
use crate::config::ServerLimits;
use crate::http_error::{agent_error, error};
use crate::model_limits::DefaultModelLimits;

/// Maximum length of the opaque subject supplied by the tenant server.
const MAX_SUBJECT_LEN: usize = 256;
#[derive(Clone)]
pub struct ApiState {
    /// App config for already verified tokens. In production this resolves
    /// agents through the tenant's own service.
    pub store: Arc<dyn AgentProfileResolver>,
    /// Local agent administration, only available in the standalone demo.
    pub admin_agents: Option<Arc<dyn AgentProfileStore>>,
    /// Verifies access tokens on every REST request.
    pub verifier: Arc<dyn TokenVerifier>,
    /// HMAC secret used only by the demo's token exchange.
    pub signing_secret: Option<String>,
    pub jwt_ttl: Duration,
    /// HTTP client used to reach the agent's provider.
    pub http: reqwest::Client,
}

impl ApiState {
    /// Build the REST state from a server context, using the same agent
    /// resolver and token verifier as AG-UI connections.
    pub fn from_ctx(ctx: &ServerCtx, http: reqwest::Client) -> Self {
        Self {
            store: ctx.store.clone(),
            admin_agents: ctx.demo.admin_agents.clone(),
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
        .route("/api/access_token", post(access_token))
        .route("/api/agent", get(agent_info))
        .with_state(state)
}

#[derive(Debug, Deserialize)]
struct IssueRequest {
    agent_key: String,
    subject: String,
}

#[derive(Debug, Serialize)]
struct IssueResponse {
    access_token: String,
    expires_at: i64,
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

/// Exchange an agent API key + subject for a signed access token.
///
/// Demo-only: production deployments issue tokens in their own service and
/// this endpoint is disabled because the agent holds no signing key.
async fn access_token(State(state): State<ApiState>, Json(body): Json<IssueRequest>) -> Response {
    let (admin_agents, signing_secret) = match (&state.admin_agents, &state.signing_secret) {
        (Some(admin), Some(secret)) => (admin, secret),
        _ => return error(StatusCode::NOT_IMPLEMENTED, "token_issuance_disabled"),
    };
    if body.agent_key.is_empty() || body.subject.is_empty() || body.subject.len() > MAX_SUBJECT_LEN
    {
        return error(StatusCode::BAD_REQUEST, "invalid_request");
    }
    let agent = match load_by_api_key(
        admin_agents.as_ref(),
        &ServerLimits::default(),
        &DefaultModelLimits,
        &body.agent_key,
    )
    .await
    {
        Ok(Some(agent)) => agent,
        Ok(None) => return error(StatusCode::UNAUTHORIZED, "invalid_agent_key"),
        Err(err) => return agent_error(&err, "access_token"),
    };
    let issued = match issue_access_token(
        signing_secret,
        state.jwt_ttl,
        &agent.agent_id,
        &body.subject,
    ) {
        Ok(issued) => issued,
        Err(err) => {
            tracing::error!(err = %err, "failed to issue access token");
            return error(StatusCode::INTERNAL_SERVER_ERROR, "signing_error");
        }
    };
    (
        StatusCode::OK,
        Json(IssueResponse {
            access_token: issued.access_token,
            expires_at: issued.expires_at,
        }),
    )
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
