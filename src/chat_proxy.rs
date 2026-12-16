//! OpenAI-compatible chat-completions proxy.
//!
//! Generic, production-safe capability: the caller's JWT selects the app, the
//! provider key comes from that app's server-side config, and the request body
//! is forwarded verbatim except for a missing `model`. SSE streams are relayed
//! untouched. Unlike the demo REST API this module is always compiled.

use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use serde_json::{Value, json};

use crate::agent::ServerCtx;
use crate::app::load_by_id;
use crate::app_store::AppResolver;
use crate::auth::{AuthContext, TokenVerifier};
use crate::config::ServerLimits;
use crate::model_limits::DefaultModelLimits;

/// Bounds the wait for the provider's response headers. The body streams.
const LLM_DEADLINE: Duration = Duration::from_secs(15);

#[derive(Clone)]
pub struct ChatProxyState {
    pub store: Arc<dyn AppResolver>,
    pub verifier: Arc<dyn TokenVerifier>,
    pub http: reqwest::Client,
}

impl ChatProxyState {
    pub fn from_ctx(ctx: &ServerCtx, http: reqwest::Client) -> Self {
        Self {
            store: ctx.store.clone(),
            verifier: ctx.verifier.clone(),
            http,
        }
    }
}

pub fn router(state: ChatProxyState) -> Router {
    Router::new()
        .route("/api/v1/chat/completions", post(chat_completion))
        .with_state(state)
}

fn error(status: StatusCode, reason: &'static str) -> Response {
    (status, axum::Json(json!({ "error": reason }))).into_response()
}

fn bearer_token(headers: &HeaderMap) -> Option<&str> {
    headers
        .get(header::AUTHORIZATION)?
        .to_str()
        .ok()?
        .strip_prefix("Bearer ")
        .filter(|token| !token.is_empty())
}

/// Proxy one chat-completions request to the app's provider.
pub async fn chat_completion(
    State(state): State<ChatProxyState>,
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

    let status = provider.status();
    let content_type = provider.headers().get(header::CONTENT_TYPE).cloned();
    let mut response = Response::new(Body::from_stream(provider.bytes_stream()));
    *response.status_mut() = status;
    if let Some(value) = content_type {
        response.headers_mut().insert(header::CONTENT_TYPE, value);
    }
    response
}
