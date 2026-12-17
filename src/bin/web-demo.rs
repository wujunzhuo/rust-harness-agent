//! Rust replacement for `web/serve.py`: static demo page, browser-facing
//! token broker and REST helpers, plus the AG-UI endpoint in one process.
//!
//! The agent key never leaves this process. The browser only gets a short-lived
//! JWT bound to its cookie subject.

use std::path::Path;

use axum::Json;
use axum::Router;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::get;
use serde_json::json;
use uuid::Uuid;

use harness_agent::agent::ServerCtx;
use harness_agent::api::{self, ApiState};
use harness_agent::auth::issue_access_token;
use harness_agent::config::ServerConfig;
use harness_agent::server::build_router;
use harness_agent::turn_http::{TurnHttpState, router as turn_router};

const SUBJECT_COOKIE: &str = "ha_sub";

#[derive(Clone)]
struct DemoState {
    api: ApiState,
    agent_key: String,
}

fn subject_from_headers(headers: &HeaderMap) -> (String, Option<String>) {
    if let Some(value) = headers.get(header::COOKIE).and_then(|v| v.to_str().ok()) {
        for part in value.split(';') {
            if let Some((name, value)) = part.trim().split_once('=')
                && name == SUBJECT_COOKIE
                && (1..=256).contains(&value.len())
            {
                return (value.to_string(), None);
            }
        }
    }
    let subject = Uuid::now_v7().simple().to_string();
    (subject.clone(), Some(subject))
}

fn with_subject_cookie(mut response: Response, subject: Option<String>) -> Response {
    if let Some(subject) = subject {
        let line = format!(
            "{SUBJECT_COOKIE}={subject}; Path=/; SameSite=Lax; HttpOnly; Max-Age={}",
            365 * 24 * 60 * 60
        );
        if let Ok(value) = HeaderValue::from_str(&line) {
            response.headers_mut().append(header::SET_COOKIE, value);
        }
    }
    response
}

fn error(status: StatusCode, reason: &str) -> Response {
    (status, Json(json!({ "error": reason }))).into_response()
}

impl DemoState {
    async fn issue(&self, subject: &str) -> Result<(String, i64), &'static str> {
        let secret = self
            .api
            .signing_secret
            .as_ref()
            .ok_or("token_issuance_disabled")?;
        if self.agent_key != self.api.demo_api_key {
            return Err("invalid_agent_key");
        }
        let issued = issue_access_token(
            secret,
            self.api.jwt_ttl,
            &self.api.profile.agent_id,
            subject,
        )
        .map_err(|_| "signing_error")?;
        Ok((issued.access_token, issued.expires_at))
    }

    async fn bearer_headers(
        &self,
        headers: &HeaderMap,
    ) -> Result<(HeaderMap, Option<String>), Response> {
        let (subject, new_cookie) = subject_from_headers(headers);
        let (token, _) = self
            .issue(&subject)
            .await
            .map_err(|reason| error(StatusCode::UNAUTHORIZED, reason))?;
        let mut headers = headers.clone();
        let value = HeaderValue::from_str(&format!("Bearer {token}"))
            .map_err(|_| error(StatusCode::INTERNAL_SERVER_ERROR, "invalid_token"))?;
        headers.insert(header::AUTHORIZATION, value);
        Ok((headers, new_cookie))
    }
}

async fn access_token(State(state): State<DemoState>, headers: HeaderMap) -> Response {
    let (subject, new_cookie) = subject_from_headers(&headers);
    match state.issue(&subject).await {
        Ok((token, expires_at)) => with_subject_cookie(
            (
                StatusCode::OK,
                Json(json!({ "access_token": token, "expires_at": expires_at })),
            )
                .into_response(),
            new_cookie,
        ),
        Err(reason) => with_subject_cookie(error(StatusCode::UNAUTHORIZED, reason), new_cookie),
    }
}

async fn agent_info(State(state): State<DemoState>, headers: HeaderMap) -> Response {
    let (headers, new_cookie) = match state.bearer_headers(&headers).await {
        Ok(value) => value,
        Err(response) => return response,
    };
    let response = api::agent_info(State(state.api.clone()), headers).await;
    with_subject_cookie(response, new_cookie)
}

async fn index() -> Html<&'static str> {
    Html(include_str!("../../web/index.html"))
}

async fn vendor() -> Response {
    (
        StatusCode::OK,
        [(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/javascript"),
        )],
        include_str!("../../web/vendor/markdown-it.min.js"),
    )
        .into_response()
}

fn demo_router(state: DemoState) -> Router {
    Router::new()
        .route("/", get(index))
        .route("/vendor/markdown-it.min.js", get(vendor))
        .route("/api/access_token", get(access_token))
        .route("/api/agent", get(agent_info))
        .with_state(state)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let config = ServerConfig::load(Path::new(ServerConfig::DEFAULT_CONFIG_PATH))?;
    if let Some(parent) = config.db_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let agent_key = config.demo_api_key;
    let mut ctx = ServerCtx::open(
        &config.db_path,
        config.jwt_secret,
        config.jwt_ttl,
        config.profile,
    )?
    .with_demo_api_key(agent_key.clone());
    if !config.mcp_endpoints.is_empty() {
        ctx = ctx.with_mcp_tools(config.mcp_endpoints, config.mcp_ttl);
    }
    let state = DemoState {
        api: ApiState::from_ctx(&ctx, reqwest::Client::new()),
        agent_key,
    };
    let app = Router::new()
        .merge(build_router(ctx.clone()))
        .merge(turn_router(TurnHttpState { ctx: ctx.clone() }))
        .merge(demo_router(state));
    let bind = config.bind_addr;
    println!("serving http://{bind} (AG-UI + demo /api)");
    let listener = tokio::net::TcpListener::bind(&bind).await?;
    axum::serve(listener, app).await?;
    ctx.sessions.close().await?;
    Ok(())
}
