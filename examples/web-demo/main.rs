//! Local demo: login with an LLM endpoint/key, configure MCP servers in the
//! page, then chat over AG-UI.
//!
//! The profile and its MCP server list live only in this process and expire
//! with the session TTL. The browser keeps the JWT in sessionStorage; closing
//! the tab drops it.

mod api;
mod auth;
mod config;

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use axum::Json;
use axum::Router;
use axum::extract::State;
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::RwLock;
use tower_http::cors::CorsLayer;
use uuid::Uuid;

use harness_agent::agent::ServerCtx;
use harness_agent::agent::profile::{AgentProfile, AgentProfileResolver};
use harness_agent::auth::AuthContext;
use harness_agent::docs::{GuideVars, router_with as docs_router};
use harness_agent::error::{EndpointValidationError, McpError};
use harness_agent::policy::ServerPolicy;
use harness_agent::store::{MemorySessionStore, Result as StoreResult, SessionStore};
use harness_agent::tool::mcp::{EndpointResolver, McpEndpoint, McpToolFactory};
use harness_agent::tool::{AgentBinding, ToolFactory};
use harness_agent::turn::http::{TurnHttpState, router as turn_router};

use crate::auth::{HmacVerifier, issue_access_token, verify_access_token};
use crate::config::ServerConfig;

type ProfileEntry = (AgentProfile, Vec<McpEndpoint>, Instant);
type ProfileEntries = Arc<RwLock<HashMap<String, ProfileEntry>>>;

/// Profiles created at login, kept only until their TTL expires.
/// Each agent also owns the MCP servers it configured in the browser.
#[derive(Clone, Default)]
struct DemoProfiles {
    entries: ProfileEntries,
}

impl DemoProfiles {
    async fn insert(&self, agent_id: String, profile: AgentProfile, ttl: Duration) {
        self.entries
            .write()
            .await
            .insert(agent_id, (profile, Vec::new(), Instant::now() + ttl));
    }

    /// MCP endpoints are looked up per agent on every turn, so changes made
    /// through the page take effect on the next request.
    async fn mcp_for(&self, agent_id: &str) -> Option<Vec<McpEndpoint>> {
        let entries = self.entries.read().await;
        let (_, endpoints, expires) = entries.get(agent_id)?;
        (*expires > Instant::now()).then(|| endpoints.clone())
    }

    async fn set_mcp(&self, agent_id: &str, endpoints: Vec<McpEndpoint>) -> bool {
        let mut entries = self.entries.write().await;
        match entries.get_mut(agent_id) {
            Some((_, stored, expires)) if *expires > Instant::now() => {
                *stored = endpoints;
                true
            }
            Some(_) => {
                entries.remove(agent_id);
                false
            }
            None => false,
        }
    }

    async fn update(
        &self,
        agent_id: &str,
        model: Option<String>,
        system_prompt: Option<String>,
    ) -> Option<AgentProfile> {
        let mut entries = self.entries.write().await;
        match entries.get_mut(agent_id) {
            Some((profile, _, expires)) if *expires > Instant::now() => {
                if let Some(model) = model {
                    profile.llm_model = Some(model);
                }
                if let Some(system_prompt) = system_prompt {
                    profile.system_prompt = Some(system_prompt);
                }
                Some(profile.clone())
            }
            Some(_) => {
                entries.remove(agent_id);
                None
            }
            None => None,
        }
    }
}

#[async_trait]
impl AgentProfileResolver for DemoProfiles {
    async fn resolve(&self, auth: &AuthContext) -> StoreResult<Option<AgentProfile>> {
        let mut entries = self.entries.write().await;
        match entries.get(&auth.agent_id) {
            Some((profile, _, expires)) if *expires > Instant::now() => Ok(Some(profile.clone())),
            Some(_) => {
                entries.remove(&auth.agent_id);
                Ok(None)
            }
            None => Ok(None),
        }
    }
}

/// Resolves each agent's own MCP servers from the demo's in-memory store.
struct DemoMcpResolver {
    profiles: Arc<DemoProfiles>,
}

#[async_trait]
impl EndpointResolver for DemoMcpResolver {
    async fn resolve(&self, agent: &AgentBinding) -> Result<Vec<McpEndpoint>, McpError> {
        Ok(self
            .profiles
            .mcp_for(&agent.agent_id)
            .await
            .unwrap_or_default())
    }
}

#[derive(Clone)]
struct DemoState {
    profiles: Arc<DemoProfiles>,
    jwt_secret: String,
    ttl: Duration,
    http: reqwest::Client,
}

fn error(status: StatusCode, reason: &str) -> Response {
    (status, Json(json!({ "error": reason }))).into_response()
}

/// Resolve the agent id from the demo JWT, or build the 401 response.
fn authenticated_agent(
    state: &DemoState,
    headers: &axum::http::HeaderMap,
) -> Result<String, Response> {
    let token = headers
        .get(header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("Bearer "))
        .unwrap_or("");
    let claims = verify_access_token(&state.jwt_secret, token)
        .map_err(|_| error(StatusCode::UNAUTHORIZED, "invalid_token"))?;
    Ok(claims.agent_id)
}

#[derive(Debug, Deserialize)]
struct LoginRequest {
    llm_base_url: String,
    llm_api_key: String,
    sub: String,
    model: Option<String>,
}

async fn login(State(state): State<DemoState>, Json(input): Json<LoginRequest>) -> Response {
    let base_url = input.llm_base_url.trim().trim_end_matches('/');
    if base_url.is_empty() || input.llm_api_key.trim().is_empty() || input.sub.trim().is_empty() {
        tracing::warn!("rejected login request: missing base URL, API key or subject");
        return error(StatusCode::BAD_REQUEST, "invalid_request");
    }
    let url = format!("{base_url}/models");
    tracing::debug!(endpoint = %url, "checking LLM credentials");
    let response = match tokio::time::timeout(Duration::from_secs(15), async {
        state
            .http
            .get(url)
            .bearer_auth(input.llm_api_key.trim())
            .send()
            .await
    })
    .await
    {
        Ok(Ok(response)) => response,
        _ => {
            tracing::warn!(endpoint = %base_url, "LLM endpoint unavailable during login");
            return error(StatusCode::BAD_GATEWAY, "llm_unavailable");
        }
    };
    if !response.status().is_success() {
        tracing::warn!(endpoint = %base_url, status = %response.status(), "LLM credentials rejected");
        return error(StatusCode::UNAUTHORIZED, "invalid_llm_credentials");
    }
    let body: Value = response.json().await.unwrap_or(Value::Null);
    let models: Vec<String> = body
        .get("data")
        .and_then(Value::as_array)
        .map(|entries| {
            entries
                .iter()
                .filter_map(|entry| entry.get("id").and_then(Value::as_str))
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();

    let agent_id = Uuid::now_v7().simple().to_string();
    let model = input
        .model
        .filter(|model| !model.trim().is_empty())
        .or_else(|| models.first().cloned());
    let profile = AgentProfile {
        agent_id: agent_id.clone(),
        llm_base_url: base_url.to_string(),
        llm_model: model.clone(),
        llm_api_key: input.llm_api_key.trim().to_string(),
        system_prompt: None,
        persistent_session: false,
        context_config_json: None,
    };
    state
        .profiles
        .insert(agent_id.clone(), profile, state.ttl)
        .await;
    let issued = match issue_access_token(&state.jwt_secret, state.ttl, &agent_id, input.sub.trim())
    {
        Ok(issued) => issued,
        Err(err) => return error(StatusCode::INTERNAL_SERVER_ERROR, &err.to_string()),
    };
    tracing::info!(
        agent_id = %agent_id,
        endpoint = %base_url,
        model = ?model,
        models = models.len(),
        "demo login succeeded"
    );
    Json(json!({
        "access_token": issued.access_token,
        "expires_at": issued.expires_at,
        "agent_id": agent_id,
        "model": model,
        "models": models,
    }))
    .into_response()
}

#[derive(Debug, Deserialize)]
struct ProfileUpdate {
    model: Option<String>,
    system_prompt: Option<String>,
}

async fn update_profile(
    State(state): State<DemoState>,
    headers: axum::http::HeaderMap,
    Json(input): Json<ProfileUpdate>,
) -> Response {
    let token = headers
        .get(header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("Bearer "))
        .unwrap_or("");
    let claims = match verify_access_token(&state.jwt_secret, token) {
        Ok(claims) => claims,
        Err(_) => {
            tracing::debug!("rejected profile update: invalid access token");
            return error(StatusCode::UNAUTHORIZED, "invalid_token");
        }
    };
    let model = input.model.filter(|model| !model.trim().is_empty());
    let system_prompt = input.system_prompt.filter(|text| !text.trim().is_empty());
    let model_updated = model.is_some();
    let prompt_updated = system_prompt.is_some();
    match state
        .profiles
        .update(&claims.agent_id, model, system_prompt)
        .await
    {
        Some(profile) => {
            tracing::info!(
                agent_id = %claims.agent_id,
                model = ?profile.llm_model,
                model_updated,
                prompt_updated,
                "demo profile updated"
            );
            Json(json!({
                "model": profile.llm_model,
                "system_prompt": profile.system_prompt,
            }))
            .into_response()
        }
        None => {
            tracing::debug!(agent_id = %claims.agent_id, "profile update failed: profile expired");
            // The demo profile lives only in this process. A token can outlive
            // it after a restart, so report expiry without a 4xx response:
            // browsers log every 4xx as a console error even when the client
            // handles it. The client checks `expired` and reconnects.
            Json(json!({ "expired": true })).into_response()
        }
    }
}

#[derive(Debug, Deserialize)]
struct McpServerInput {
    endpoint: String,
    token: Option<String>,
}

#[derive(Debug, Deserialize)]
struct McpConfigUpdate {
    servers: Vec<McpServerInput>,
}

/// Keep validation to the bare minimum: a well-formed http(s) URL. Self-hosted
/// users own both the server and the endpoint, so localhost and private hosts
/// are intentionally allowed. The token is never echoed back to the browser.
fn validate_endpoint(raw: &str) -> Result<String, EndpointValidationError> {
    let url = raw.trim();
    if url.is_empty() {
        return Err(EndpointValidationError::Required);
    }
    if !(url.starts_with("http://") || url.starts_with("https://")) {
        return Err(EndpointValidationError::InvalidScheme);
    }
    let host = url.split_once("://").map(|(_, rest)| rest).unwrap_or("");
    if host.is_empty() || host.starts_with('/') {
        return Err(EndpointValidationError::MissingHost);
    }
    Ok(url.to_string())
}

async fn get_mcp(State(state): State<DemoState>, headers: axum::http::HeaderMap) -> Response {
    let agent_id = match authenticated_agent(&state, &headers) {
        Ok(agent_id) => agent_id,
        Err(response) => return response,
    };
    match state.profiles.mcp_for(&agent_id).await {
        Some(endpoints) => Json(json!({
            "servers": endpoints
                .iter()
                .map(|endpoint| json!({
                    "endpoint": endpoint.url,
                    "has_token": !endpoint.token.is_empty(),
                }))
                .collect::<Vec<_>>(),
        }))
        .into_response(),
        None => Json(json!({ "expired": true })).into_response(),
    }
}

async fn set_mcp(
    State(state): State<DemoState>,
    headers: axum::http::HeaderMap,
    Json(input): Json<McpConfigUpdate>,
) -> Response {
    let agent_id = match authenticated_agent(&state, &headers) {
        Ok(agent_id) => agent_id,
        Err(response) => return response,
    };
    let existing = state.profiles.mcp_for(&agent_id).await;
    let mut endpoints = Vec::new();
    for (index, server) in input.servers.into_iter().enumerate() {
        if endpoints.len() >= 32 {
            return error(StatusCode::BAD_REQUEST, "too_many_servers");
        }
        let url = match validate_endpoint(&server.endpoint) {
            Ok(url) => url,
            Err(reason) => {
                return error(
                    StatusCode::BAD_REQUEST,
                    &format!("server {}: {}", index + 1, reason),
                );
            }
        };
        // A blank token means "keep the token already stored for this URL",
        // so opening the dialog never leaks or clobbers the saved credential.
        let mut token = server.token.unwrap_or_default().trim().to_string();
        if token.is_empty()
            && let Some(previous) = existing
                .as_ref()
                .and_then(|list| list.iter().find(|endpoint| endpoint.url == url))
        {
            token = previous.token.clone();
        }
        endpoints.push(McpEndpoint {
            url,
            token,
            headers: Vec::new(),
            context: None,
        });
    }
    let count = endpoints.len();
    if !state.profiles.set_mcp(&agent_id, endpoints).await {
        return Json(json!({ "expired": true })).into_response();
    }
    tracing::info!(agent_id = %agent_id, servers = count, "demo MCP servers updated");
    Json(json!({ "ok": true })).into_response()
}

async fn index() -> Html<&'static str> {
    Html(include_str!("web/index.html"))
}

async fn vendor() -> Response {
    (
        StatusCode::OK,
        [(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/javascript"),
        )],
        include_str!("web/vendor/markdown-it.min.js"),
    )
        .into_response()
}

async fn stylesheet() -> Response {
    (
        StatusCode::OK,
        [(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/css; charset=utf-8"),
        )],
        include_str!("web/style.css"),
    )
        .into_response()
}

fn demo_router(state: DemoState) -> Router {
    Router::new()
        .route("/", get(index))
        .route("/style.css", get(stylesheet))
        .route("/vendor/markdown-it.min.js", get(vendor))
        .route("/api/login", post(login))
        .route("/api/profile", post(update_profile))
        .route("/api/mcp", get(get_mcp).post(set_mcp))
        .with_state(state)
}

fn init_tracing() {
    use tracing_subscriber::EnvFilter;

    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .compact()
        .init();
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    init_tracing();
    let config = ServerConfig::load(Path::new(ServerConfig::DEFAULT_CONFIG_PATH))?;
    let ttl = Duration::from_secs(config.session_ttl_secs);
    let profiles = Arc::new(DemoProfiles::default());
    let sessions: Arc<dyn SessionStore> = Arc::new(MemorySessionStore::with_ttl(ttl));
    // The demo has no built-in tools: every agent gets exactly the MCP
    // servers it configured on the page. Library users can still install any
    // ToolFactory on their own ServerCtx.
    let tool_factory: Arc<dyn ToolFactory> =
        Arc::new(McpToolFactory::new(Arc::new(DemoMcpResolver {
            profiles: profiles.clone(),
        })));
    let ctx = ServerCtx::with_stores(
        profiles.clone(),
        sessions,
        ServerPolicy::default(),
        Arc::new(HmacVerifier::new(config.jwt_secret.clone())),
    )
    .with_tool_factory(tool_factory);
    let api_state = api::ApiState::from_ctx(&ctx);
    let state = DemoState {
        profiles,
        jwt_secret: config.jwt_secret,
        ttl,
        http: reqwest::Client::new(),
    };
    let mut docs_vars = GuideVars::from_policy(&ServerPolicy::default());
    docs_vars.set("demo_bind_addr", config.bind_addr.clone());
    docs_vars.set("demo_db_path", config.db_path.to_string_lossy());
    docs_vars.set("demo_jwt_ttl_secs", config.jwt_ttl.as_secs());
    docs_vars.set("demo_session_ttl_secs", config.session_ttl_secs);
    docs_vars.set_rendered("config_section", harness_agent::docs::SECTION_DEMO_CONFIG);
    let app = Router::new()
        .route("/health", get(|| async { "ok" }))
        .merge(turn_router(TurnHttpState { ctx }))
        .merge(api::router(api_state))
        .merge(docs_router(docs_vars, GuideVars::new()))
        .merge(demo_router(state))
        .layer(CorsLayer::permissive());
    let bind = config.bind_addr;
    println!("serving http://{bind} (AG-UI + demo /api)");
    tracing::info!(
        bind = %bind,
        tools = "mcp (per-agent)",
        session_ttl_secs = config.session_ttl_secs,
        "web-demo started"
    );
    let listener = tokio::net::TcpListener::bind(&bind).await?;
    axum::serve(listener, app).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn new_agent_starts_without_any_mcp_servers() {
        let profiles = DemoProfiles::default();
        profiles
            .insert(
                "agent-1".into(),
                AgentProfile::default(),
                Duration::from_secs(60),
            )
            .await;
        assert!(profiles.mcp_for("agent-1").await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn expired_profile_cannot_be_updated() {
        let profiles = DemoProfiles::default();
        profiles
            .insert("agent-1".into(), AgentProfile::default(), Duration::ZERO)
            .await;
        assert!(
            profiles
                .update("agent-1", Some("model".into()), None)
                .await
                .is_none()
        );
    }
}
