//! Rust replacement for `web/serve.py`: static demo page, browser-facing
//! token broker and REST helpers, plus the ACP endpoint in one process.
//!
//! The agent key never leaves this process. The browser only gets a short-lived
//! JWT bound to its cookie subject.

use std::path::Path;
use std::time::Duration;

use axum::Json;
use axum::Router;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use clap::Parser;
use serde_json::json;
use uuid::Uuid;

use harness_agent::agent::ServerCtx;
use harness_agent::agent_config::load_by_api_key;
use harness_agent::api::{self, ApiState};
use harness_agent::auth::{DEV_JWT_SECRET, issue_access_token};
use harness_agent::chat_proxy;
use harness_agent::config::ServerLimits;
use harness_agent::model_limits::DefaultModelLimits;
use harness_agent::server::build_router;

const SUBJECT_COOKIE: &str = "ha_sub";

#[derive(Parser)]
#[command(about = "Browser demo: static page + ACP + /api broker")]
struct Args {
    /// Tenant agent key; supplied to this process only, never to the browser.
    #[arg(long)]
    agent_key: String,
    /// ACP WebSocket URL handed to the page.
    #[arg(long, default_value = "ws://127.0.0.1:8080/acp")]
    ws_url: String,
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    #[arg(long, default_value_t = 8000)]
    port: u16,
    /// SQLite file holding the demo agent row and sessions.
    #[arg(long, default_value = "data/demo.db")]
    db_path: String,
}

#[derive(Clone)]
struct DemoState {
    api: ApiState,
    agent_key: String,
    ws_url: String,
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
        let admin = self
            .api
            .admin_agents
            .as_ref()
            .ok_or("token_issuance_disabled")?;
        let secret = self
            .api
            .signing_secret
            .as_ref()
            .ok_or("token_issuance_disabled")?;
        let agent = load_by_api_key(
            admin.as_ref(),
            &ServerLimits::default(),
            &DefaultModelLimits,
            &self.agent_key,
        )
        .await
        .map_err(|_| "agent_profile_error")?
        .ok_or("invalid_agent_key")?;
        let issued = issue_access_token(secret, self.api.jwt_ttl, &agent.agent_id, subject)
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

async fn config(State(state): State<DemoState>) -> Json<serde_json::Value> {
    Json(json!({ "wsUrl": state.ws_url }))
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

async fn chat(State(state): State<DemoState>, headers: HeaderMap, body: Bytes) -> Response {
    let (headers, new_cookie) = match state.bearer_headers(&headers).await {
        Ok(value) => value,
        Err(response) => return response,
    };
    let proxy = chat_proxy::ChatProxyState {
        store: state.api.store.clone(),
        verifier: state.api.verifier.clone(),
        http: state.api.http.clone(),
    };
    let response = chat_proxy::chat_completion(State(proxy), headers, body).await;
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
        .route("/api/config", get(config))
        .route("/api/access_token", get(access_token))
        .route("/api/agent", get(agent_info))
        .route("/api/v1/chat/completions", post(chat))
        .with_state(state)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    if let Some(parent) = Path::new(&args.db_path).parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let ctx = ServerCtx::open(
        Path::new(&args.db_path),
        DEV_JWT_SECRET.to_string(),
        Duration::from_secs(3600),
    )?;
    let state = DemoState {
        api: ApiState::from_ctx(&ctx, reqwest::Client::new()),
        agent_key: args.agent_key,
        ws_url: args.ws_url,
    };
    let agent = Router::new()
        .merge(build_router(ctx.clone()))
        .merge(demo_router(state));
    let bind = format!("{}:{}", args.host, args.port);
    println!("serving http://{bind} (ACP + demo /api)");
    let listener = tokio::net::TcpListener::bind(&bind).await?;
    axum::serve(listener, agent).await?;
    ctx.sessions.close().await?;
    Ok(())
}
