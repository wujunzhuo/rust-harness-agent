//! Business REST API mounted under `/api/`.
//!
//! `POST /api/access_token` is called by the tenant's own server (the Python
//! demo), which presents the app's API key and the opaque `subject` it has
//! authenticated. The API key never reaches the browser: the tenant server
//! exchanges it for a signed JWT access token and returns only that token to
//! the frontend.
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

use crate::app::{load_by_api_key, load_by_id};
use crate::auth::{issue_access_token, verify_access_token};
use crate::config::ServerLimits;
use crate::store::Store;

/// Maximum length of the opaque subject supplied by the tenant server.
const MAX_SUBJECT_LEN: usize = 256;
/// Bounds the wait for the provider's response headers. The response body is
/// streamed back without buffering or parsing.
const LLM_DEADLINE: Duration = Duration::from_secs(15);

#[derive(Clone)]
pub struct ApiState {
    pub store: Arc<dyn Store>,
    pub jwt_secret: String,
    pub jwt_ttl: Duration,
    /// HTTP client used to reach the app's provider.
    pub http: reqwest::Client,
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

/// Configuration stored on the app row, for the browser header. These are the
/// *request* settings, not the model a provider may report on a response.
#[derive(Debug, Serialize)]
struct AppInfoResponse {
    #[serde(rename = "appId")]
    app_id: String,
    model: String,
    /// `null` when the row stores no window and the agent discovers it at
    /// connection time.
    #[serde(rename = "contextModelWindow")]
    context_model_window: Option<usize>,
    #[serde(rename = "contextMaxOutputTokens")]
    context_max_output_tokens: usize,
}

/// Return the app's configured model and context budgets. The JWT selects the
/// app; nothing is discovered or persisted here.
async fn app_info(State(state): State<ApiState>, headers: HeaderMap) -> Response {
    let access_token = match bearer_token(&headers) {
        Some(token) => token,
        None => return error(StatusCode::UNAUTHORIZED, "missing_access_token"),
    };
    let claims = match verify_access_token(&state.jwt_secret, access_token) {
        Ok(claims) => claims,
        Err(_) => return error(StatusCode::UNAUTHORIZED, "invalid_access_token"),
    };
    let app = match load_by_id(
        state.store.as_ref(),
        &ServerLimits::default(),
        &claims.app_id,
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
        model: app.config.llm_model.clone(),
        context_model_window: (!app.auto_window).then_some(app.config.context.model_window),
        context_max_output_tokens: app.config.context.max_output_tokens,
    })
    .into_response()
}

/// Exchange an app API key + subject for a signed access token.
///
/// `appKey` is the tenant secret: it is accepted here server-to-server and is
/// never stored in a JWT or sent back to the caller.
async fn access_token(State(state): State<ApiState>, Json(body): Json<IssueRequest>) -> Response {
    if body.app_key.is_empty() || body.subject.is_empty() || body.subject.len() > MAX_SUBJECT_LEN {
        return error(StatusCode::BAD_REQUEST, "invalid_request");
    }
    let app = match load_by_api_key(
        state.store.as_ref(),
        &ServerLimits::default(),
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
async fn chat_completion(
    State(state): State<ApiState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let access_token = match bearer_token(&headers) {
        Some(token) => token,
        None => return error(StatusCode::UNAUTHORIZED, "missing_access_token"),
    };
    let claims = match verify_access_token(&state.jwt_secret, access_token) {
        Ok(claims) => claims,
        Err(_) => return error(StatusCode::UNAUTHORIZED, "invalid_access_token"),
    };
    let app = match load_by_id(
        state.store.as_ref(),
        &ServerLimits::default(),
        &claims.app_id,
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
            {
                object.insert("model".to_string(), json!(app.config.llm_model));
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
