//! Local demo: login with an LLM endpoint/key, then chat over AG-UI.
//!
//! The profile lives only in this process and expires with the session TTL.
//! The browser keeps the JWT in sessionStorage; closing the tab drops it.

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
use harness_agent::agent_profile::{AgentProfile, AgentProfileResolver};
use harness_agent::auth::{AuthContext, HmacVerifier, issue_access_token, verify_access_token};
use harness_agent::builtin::BuiltinToolFactory;
use harness_agent::config::{ServerConfig, ServerLimits};
use harness_agent::mcp::{McpToolFactory, StaticEndpoints};
use harness_agent::server::build_router;
use harness_agent::store::{MemorySessionStore, Result as StoreResult, SessionStore};
use harness_agent::tool::ToolFactory;
use harness_agent::turn_http::{TurnHttpState, router as turn_router};

/// Profiles created at login, kept only until their TTL expires.
#[derive(Clone, Default)]
struct DemoProfiles {
    entries: Arc<RwLock<HashMap<String, (AgentProfile, Instant)>>>,
}

impl DemoProfiles {
    async fn insert(&self, agent_id: String, profile: AgentProfile, ttl: Duration) {
        self.entries
            .write()
            .await
            .insert(agent_id, (profile, Instant::now() + ttl));
    }
}

impl DemoProfiles {
    async fn update(
        &self,
        agent_id: &str,
        model: Option<String>,
        system_prompt: Option<String>,
    ) -> Option<AgentProfile> {
        let mut entries = self.entries.write().await;
        let (profile, _expires) = entries.get_mut(agent_id)?;
        if let Some(model) = model {
            profile.llm_model = Some(model);
        }
        if let Some(system_prompt) = system_prompt {
            profile.system_prompt = Some(system_prompt);
        }
        Some(profile.clone())
    }
}

#[async_trait]
impl AgentProfileResolver for DemoProfiles {
    async fn profile_by_id(&self, auth: &AuthContext) -> StoreResult<Option<AgentProfile>> {
        let mut entries = self.entries.write().await;
        match entries.get(&auth.agent_id) {
            Some((profile, expires)) if *expires > Instant::now() => Ok(Some(profile.clone())),
            Some(_) => {
                entries.remove(&auth.agent_id);
                Ok(None)
            }
            None => Ok(None),
        }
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

async fn stylesheet() -> Response {
    (
        StatusCode::OK,
        [(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/css; charset=utf-8"),
        )],
        include_str!("../../web/style.css"),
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
    let has_mcp = !config.mcp_endpoints.is_empty();
    let tool_factory: Arc<dyn ToolFactory> = if has_mcp {
        Arc::new(McpToolFactory::with_ttl(
            Arc::new(StaticEndpoints::new(config.mcp_endpoints)),
            config.mcp_ttl,
        ))
    } else {
        Arc::new(BuiltinToolFactory)
    };
    let ctx = ServerCtx::with_stores(
        profiles.clone(),
        sessions,
        ServerLimits::default(),
        Arc::new(HmacVerifier::new(config.jwt_secret.clone())),
    )
    .with_tool_factory(tool_factory);
    let state = DemoState {
        profiles,
        jwt_secret: config.jwt_secret,
        ttl,
        http: reqwest::Client::new(),
    };
    let app = Router::new()
        .merge(build_router(ctx.clone()))
        .merge(turn_router(TurnHttpState { ctx }))
        .merge(demo_router(state))
        .layer(CorsLayer::permissive());
    let bind = config.bind_addr;
    println!("serving http://{bind} (AG-UI + demo /api)");
    tracing::info!(
        bind = %bind,
        tools = if has_mcp { "mcp" } else { "builtin:bash" },
        session_ttl_secs = config.session_ttl_secs,
        "web-demo started"
    );
    let listener = tokio::net::TcpListener::bind(&bind).await?;
    axum::serve(listener, app).await?;
    Ok(())
}
