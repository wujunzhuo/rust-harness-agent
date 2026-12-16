//! Business REST API mounted under `/api/`.
//!
//! `POST /api/access_token` is demo-only: the standalone Python server presents
//! the app's API key and the opaque `subject` it has authenticated, and the
//! agent signs a JWT. Production deployments issue tokens in their own service
//! and this endpoint is disabled; the agent only verifies public-key tokens.
//! The API key never reaches the browser in either mode.
//!
//! `POST /api/v1/chat/completions` is a transparent, stateless proxy to the
//! app's OpenAI-compatible provider. The JWT selects the app; the request body
//! is forwarded verbatim except for a missing `model`, which is filled in
//! from the app configuration. Responses — including SSE streams and error
//! bodies — are relayed unchanged.

use std::sync::Arc;
use std::time::Duration;

use axum::Json;
use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::agent::ServerCtx;
use crate::app::{load_by_api_key, load_by_id};
use crate::app_store::{AppResolver, AppStore};
use crate::auth::{AuthContext, TokenVerifier, issue_access_token};
use crate::config::ServerLimits;
use crate::model_limits::DefaultModelLimits;

/// Maximum length of the opaque subject supplied by the tenant server.
const MAX_SUBJECT_LEN: usize = 256;
/// Bounds the wait for the provider's response headers. The response body is
/// streamed back without buffering or parsing.
const LLM_DEADLINE: Duration = Duration::from_secs(15);

#[derive(Clone)]
pub struct ApiState {
    /// App config for already verified tokens. In production this resolves
    /// apps through the tenant's own service.
    pub store: Arc<dyn AppResolver>,
    /// Local app administration, only available in the standalone demo.
    pub admin_apps: Option<Arc<dyn AppStore>>,
    /// Verifies access tokens on every REST request.
    pub verifier: Arc<dyn TokenVerifier>,
    /// HMAC secret used only by the demo's token exchange.
    pub signing_secret: Option<String>,
    pub jwt_ttl: Duration,
    /// HTTP client used to reach the app's provider.
    pub http: reqwest::Client,
}

impl ApiState {
    /// Build the REST state from a server context, using the same app
    /// resolver and token verifier as ACP connections.
    pub fn from_ctx(ctx: &ServerCtx, http: reqwest::Client) -> Self {
        Self {
            store: ctx.store.clone(),
            admin_apps: ctx.demo.admin_apps.clone(),
            verifier: ctx.verifier.clone(),
            signing_secret: ctx.demo.signing_secret.clone(),
            jwt_ttl: ctx.demo.jwt_ttl,
            http,
        }
    }
}

/// Build the `/api/*` router. Merge it with the ACP router in `main.rs`.
pub fn router(state: ApiState) -> Router {
    Router::new()
        .route("/api/access_token", post(access_token))
        .route("/api/app", get(app_info))
        .route("/api/v1/chat/completions", post(chat_completion))
        .with_state(state)
}

#[derive(Debug, Deserialize)]
struct IssueRequest {
    app_key: String,
    subject: String,
}

#[derive(Debug, Serialize)]
struct IssueResponse {
    access_token: String,
    expires_at: i64,
}

fn error(status: StatusCode, reason: &'static str) -> Response {
    (status, Json(json!({ "error": reason }))).into_response()
}

/// Configuration stored on the app row, for the browser header. These are the
/// *request* settings, not the model a provider may report on a response.
#[derive(Debug, Serialize)]
struct AppInfoResponse {
    app_id: String,
    model: String,
    /// `null` when the row stores no window and the agent discovers it at
    /// connection time.
    context_model_window: Option<usize>,
    context_max_output_tokens: usize,
}

/// Return the app's configured model and context budgets. The JWT selects the
/// app; nothing is discovered or persisted here.
pub async fn app_info(State(state): State<ApiState>, headers: HeaderMap) -> Response {
    let access_token = match bearer_token(&headers) {
        Some(token) => token,
        None => return error(StatusCode::UNAUTHORIZED, "missing_access_token"),
    };
    let claims = match state.verifier.verify(access_token) {
        Ok(claims) => claims,
        Err(_) => return error(StatusCode::UNAUTHORIZED, "invalid_access_token"),
    };
    let auth = AuthContext::from_claims(&claims);
    let app = match load_by_id(
        state.store.as_ref(),
        &ServerLimits::default(),
        &DefaultModelLimits,
        &auth,
    )
    .await
    {
        Ok(Some(app)) => app,
        Ok(None) => return error(StatusCode::UNAUTHORIZED, "unknown_app"),
        Err(err) => {
            tracing::error!(err = %err, "app lookup failed during app info");
            return error(StatusCode::INTERNAL_SERVER_ERROR, "apps_file_error");
        }
    };
    Json(AppInfoResponse {
        app_id: app.id,
        model: app.config.llm_model.clone().unwrap_or_default(),
        context_model_window: Some(app.config.context.model_window),
        context_max_output_tokens: app.config.context.max_output_tokens,
    })
    .into_response()
}

/// Exchange an app API key + subject for a signed access token.
///
/// Demo-only: production deployments issue tokens in their own service and
/// this endpoint is disabled because the agent holds no signing key.
async fn access_token(State(state): State<ApiState>, Json(body): Json<IssueRequest>) -> Response {
    let (admin_apps, signing_secret) = match (&state.admin_apps, &state.signing_secret) {
        (Some(admin), Some(secret)) => (admin, secret),
        _ => return error(StatusCode::NOT_IMPLEMENTED, "token_issuance_disabled"),
    };
    if body.app_key.is_empty() || body.subject.is_empty() || body.subject.len() > MAX_SUBJECT_LEN {
        return error(StatusCode::BAD_REQUEST, "invalid_request");
    }
    let app = match load_by_api_key(
        admin_apps.as_ref(),
        &ServerLimits::default(),
        &DefaultModelLimits,
        &body.app_key,
    )
    .await
    {
        Ok(Some(app)) => app,
        Ok(None) => return error(StatusCode::UNAUTHORIZED, "invalid_app_key"),
        Err(err) => {
            tracing::error!(err = %err, "app lookup failed during access_token issue");
            return error(StatusCode::INTERNAL_SERVER_ERROR, "apps_file_error");
        }
    };
    let issued = match issue_access_token(signing_secret, state.jwt_ttl, &app.id, &body.subject) {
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

/// Proxy an OpenAI-compatible chat completion to the app's provider.
///
/// The caller's JWT is used only to resolve the app and its provider config;
/// the provider receives the app's API key, never the caller's token. Nothing
/// is persisted: the demo uses the reply as a local session title.
pub async fn chat_completion(
    State(state): State<ApiState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let access_token = match bearer_token(&headers) {
        Some(token) => token,
        None => return error(StatusCode::UNAUTHORIZED, "missing_access_token"),
    };
    let claims = match state.verifier.verify(access_token) {
        Ok(claims) => claims,
        Err(_) => return error(StatusCode::UNAUTHORIZED, "invalid_access_token"),
    };
    let auth = AuthContext::from_claims(&claims);
    let app = match load_by_id(
        state.store.as_ref(),
        &ServerLimits::default(),
        &DefaultModelLimits,
        &auth,
    )
    .await
    {
        Ok(Some(app)) => app,
        Ok(None) => return error(StatusCode::UNAUTHORIZED, "unknown_app"),
        Err(err) => {
            tracing::error!(err = %err, "app lookup failed during chat completion");
            return error(StatusCode::INTERNAL_SERVER_ERROR, "apps_file_error");
        }
    };

    // The only intervention in the request body: supply the configured model
    // when the caller did not name one. Messages, tools, streaming options and
    // unknown provider extensions are passed through untouched.
    let body = match serde_json::from_slice::<Value>(&body) {
        Ok(mut value) => {
            if let Some(object) = value.as_object_mut()
                && object
                    .get("model")
                    .and_then(Value::as_str)
                    .is_none_or(str::is_empty)
                && let Some(model) = app.config.llm_model.as_deref()
            {
                object.insert("model".to_string(), json!(model));
            }
            Bytes::from(serde_json::to_vec(&value).unwrap_or_else(|_| body.to_vec()))
        }
        Err(_) => body,
    };

    let mut request = state
        .http
        .post(app.config.chat_completions_url())
        .header(header::CONTENT_TYPE, "application/json")
        .body(body);
    if !app.config.llm_api_key.is_empty() {
        request = request.bearer_auth(&app.config.llm_api_key);
    }

    let provider = match tokio::time::timeout(LLM_DEADLINE, request.send()).await {
        Ok(Ok(response)) => response,
        Ok(Err(err)) => {
            tracing::warn!(err = %err, "chat completion proxy request failed");
            return error(StatusCode::BAD_GATEWAY, "llm_error");
        }
        Err(_) => return error(StatusCode::GATEWAY_TIMEOUT, "llm_timeout"),
    };

    // Relay status, content type and body as-is. In particular an SSE stream
    // is never parsed or reassembled here, so stream:true works unchanged.
    let status = provider.status();
    let content_type = provider.headers().get(header::CONTENT_TYPE).cloned();
    let mut response = Response::new(Body::from_stream(provider.bytes_stream()));
    *response.status_mut() = status;
    if let Some(value) = content_type {
        response.headers_mut().insert(header::CONTENT_TYPE, value);
    }
    response
}
