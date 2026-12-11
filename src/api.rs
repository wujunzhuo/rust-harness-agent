//! Business REST API mounted under `/api/`.
//!
//! `POST /api/access_token` is called by the tenant's own server (the Python
//! demo), which presents the app's API key and the opaque `subject` it has
//! authenticated. The API key never reaches the browser: the tenant server
//! exchanges it for a signed JWT access token and returns only that token to
//! the frontend.
//!
//! `POST /api/llm` is a plain, authenticated LLM completion. It knows nothing
//! about what the caller does with the reply (the demo uses it to pick a
//! session title locally), writes nothing to the store, and reuses the app's
//! provider configuration selected by the access token.

use std::sync::Arc;
use std::time::Duration;

use axum::Json;
use axum::Router;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::app::AppRegistry;
use crate::auth::{issue_access_token, verify_access_token};
use crate::config::ServerLimits;
use crate::context::ChatMessage;
use crate::llm::LlmClient;
use crate::store::Store;

/// Maximum length of the opaque subject supplied by the tenant server.
const MAX_SUBJECT_LEN: usize = 256;
/// Bounds one stateless LLM completion (title picking in the demo).
const LLM_DEADLINE: Duration = Duration::from_secs(15);
const LLM_MAX_OUTPUT_TOKENS: u32 = 64;
const MAX_PROMPT_LEN: usize = 4_000;

#[derive(Clone)]
pub struct ApiState {
    pub store: Arc<dyn Store>,
    pub jwt_secret: String,
    pub jwt_ttl: Duration,
}

/// Build the `/api/*` router. Merge it with the ACP router in `main.rs`.
pub fn router(state: ApiState) -> Router {
    Router::new()
        .route("/api/access_token", post(access_token))
        .route("/api/llm", post(llm_completion))
        .with_state(state)
}

#[derive(Debug, Deserialize)]
struct IssueRequest {
    #[serde(rename = "appKey")]
    app_key: String,
    subject: String,
}

#[derive(Debug, Serialize)]
struct IssueResponse {
    #[serde(rename = "accessToken")]
    access_token: String,
    #[serde(rename = "expiresAt")]
    expires_at: i64,
}

fn error(status: StatusCode, reason: &'static str) -> Response {
    (status, Json(json!({ "error": reason }))).into_response()
}

/// Exchange an app API key + subject for a signed access token.
///
/// `appKey` is the tenant secret: it is accepted here server-to-server and is
/// never stored in a JWT or sent back to the caller.
async fn access_token(State(state): State<ApiState>, Json(body): Json<IssueRequest>) -> Response {
    if body.app_key.is_empty() || body.subject.is_empty() || body.subject.len() > MAX_SUBJECT_LEN {
        return error(StatusCode::BAD_REQUEST, "invalid_request");
    }
    let registry =
        match AppRegistry::load_store_with_limits(state.store.as_ref(), &ServerLimits::default())
            .await
        {
            Ok(registry) => registry,
            Err(err) => {
                tracing::error!(err = %err, "app registry load failed during access_token issue");
                return error(StatusCode::INTERNAL_SERVER_ERROR, "apps_file_error");
            }
        };
    let Some(app) = registry.find_by_api_key(&body.app_key) else {
        return error(StatusCode::UNAUTHORIZED, "invalid_app_key");
    };
    let issued = match issue_access_token(&state.jwt_secret, state.jwt_ttl, &app.id, &body.subject)
    {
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

#[derive(Debug, Deserialize)]
struct CompletionRequest {
    prompt: String,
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

/// One stateless completion with the caller's prompt against the app's LLM.
///
/// Nothing is persisted: the caller decides what to do with `text` (the demo
/// uses it as a local session title and stores it only in sessionStorage).
async fn llm_completion(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Json(body): Json<CompletionRequest>,
) -> Response {
    let access_token = match bearer_token(&headers) {
        Some(token) => token,
        None => return error(StatusCode::UNAUTHORIZED, "missing_access_token"),
    };
    let claims = match verify_access_token(&state.jwt_secret, access_token) {
        Ok(claims) => claims,
        Err(_) => return error(StatusCode::UNAUTHORIZED, "invalid_access_token"),
    };
    if body.prompt.trim().is_empty() || body.prompt.len() > MAX_PROMPT_LEN {
        return error(StatusCode::BAD_REQUEST, "invalid_request");
    }
    let registry =
        match AppRegistry::load_store_with_limits(state.store.as_ref(), &ServerLimits::default())
            .await
        {
            Ok(registry) => registry,
            Err(err) => {
                tracing::error!(err = %err, "app registry load failed during llm completion");
                return error(StatusCode::INTERNAL_SERVER_ERROR, "apps_file_error");
            }
        };
    let Some(app) = registry.find_by_id(&claims.app_id) else {
        return error(StatusCode::UNAUTHORIZED, "unknown_app");
    };
    let llm = LlmClient::new(&app.config);
    let text = match llm
        .complete(
            tokio::time::Instant::now() + LLM_DEADLINE,
            vec![ChatMessage::user(body.prompt)],
            LLM_MAX_OUTPUT_TOKENS,
        )
        .await
    {
        Ok(text) => text,
        Err(err) => {
            tracing::warn!(err = %err, "stateless llm completion failed");
            return error(StatusCode::BAD_GATEWAY, "llm_error");
        }
    };
    (StatusCode::OK, Json(json!({ "text": text }))).into_response()
}
