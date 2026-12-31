//! Config-driven standalone harness server for internal deployments.
//!
//! Authenticates requests with a static shared token plus a trusted on-behalf-of
//! metadata key, resolves a layered `mcp:` configuration (transport, extra
//! headers and `_meta.context` templates), and signs an Ed25519 context token
//! for downstream domain APIs.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use axum::body::Body;
use axum::http::{HeaderName, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use base64::{
    Engine as _, engine::general_purpose::URL_SAFE, engine::general_purpose::URL_SAFE_NO_PAD,
};
use harness_agent::agent::ServerCtx;
use harness_agent::agent::{AgentProfile, ConfiguredProfile};
use harness_agent::auth::{AuthContext, StaticMetadataVerifier, TokenVerifier};
use harness_agent::policy::ServerPolicy;
use harness_agent::store::SqliteStore;
use harness_agent::tool::mcp::{EndpointResolver, McpEndpoint, McpToolFactory};
use harness_agent::tool::{AgentBinding, ToolFactory};
use harness_agent::turn::http::{TurnHttpState, router as turn_router};
use jsonwebtoken::{Algorithm, EncodingKey, Header, encode};
use serde::Deserialize;
use serde_json::{Map, Value, json};

const DEFAULT_CONFIG_PATH: &str = "config.server.yaml";
const CONTEXT_TOKEN_ISSUER: &str = "harness-agent";
const CONTEXT_TOKEN_AUDIENCE: &str = "harness-domain";
const CONTEXT_METADATA_KEY: &str = "context";
const DEFAULT_CONTEXT_TTL_SECS: i64 = 12 * 60 * 60;
const DEFAULT_DB_PATH: &str = "data/harness_sessions.db";
const CREDENTIALS_HEADER: &str = "x-harness-credentials";

const SUBJECT_VAR: &str = "$subject";
const AGENT_ID_VAR: &str = "$agent_id";
const CREDENTIALS_VAR: &str = "$credentials";
const CONTEXT_TOKEN_VAR: &str = "$context_token";

const MAX_CREDENTIAL_NAME_LEN: usize = 64;
const MAX_CREDENTIAL_VALUE_BYTES: usize = 16 * 1024;
const MAX_CREDENTIALS_BYTES: usize = 8 * 1024;

tokio::task_local! {
    static TURN_CREDENTIALS: HashMap<String, String>;
}

fn current_credentials() -> HashMap<String, String> {
    TURN_CREDENTIALS
        .try_with(|creds| creds.clone())
        .unwrap_or_default()
}

fn default_context_ttl_secs() -> i64 {
    DEFAULT_CONTEXT_TTL_SECS
}
fn default_db_path() -> PathBuf {
    PathBuf::from(DEFAULT_DB_PATH)
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ServerConfig {
    bind_addr: String,
    auth_token: String,
    agent_id: String,
    jwt_private_key_path: PathBuf,
    #[serde(default = "default_context_ttl_secs")]
    context_token_ttl_secs: i64,
    llm_base_url: String,
    llm_api_key: String,
    #[serde(default)]
    llm_model: Option<String>,
    #[serde(default)]
    system_prompt: Option<String>,
    mcp: McpConfig,
    #[serde(default = "default_db_path")]
    db_path: PathBuf,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct McpConfig {
    url: String,
    auth_token: String,
    #[serde(default)]
    headers: Vec<McpHeader>,
    #[serde(default)]
    meta: McpMeta,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct McpHeader {
    name: String,
    value: String,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct McpMeta {
    #[serde(default)]
    context: BTreeMap<String, String>,
}

impl ServerConfig {
    fn load(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|err| format!("missing or unreadable config {}: {err}", path.display()))?;
        let config: Self = serde_yaml_ng::from_str(&text)
            .map_err(|err| format!("invalid config {}: {err}", path.display()))?;
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<(), String> {
        if self.auth_token.trim().is_empty() || self.mcp.auth_token.trim().is_empty() {
            return Err("auth_token and mcp.auth_token must not be empty".into());
        }
        if self.agent_id.trim().is_empty() {
            return Err("agent_id must not be empty".into());
        }
        if self.context_token_ttl_secs <= 0 {
            return Err("context_token_ttl_secs must be positive".into());
        }
        self.bind_addr
            .parse::<std::net::SocketAddr>()
            .map_err(|err| format!("invalid bind_addr: {err}"))?;
        if self.mcp.url.trim().is_empty() {
            return Err("mcp.url must not be empty".into());
        }
        for header in &self.mcp.headers {
            HeaderName::from_bytes(header.name.as_bytes())
                .map_err(|err| format!("invalid mcp.headers name `{}`: {err}", header.name))?;
            if is_template(&header.value)
                && !matches!(header.value.as_str(), SUBJECT_VAR | AGENT_ID_VAR)
            {
                return Err(format!(
                    "unsupported mcp.headers value template `{}`",
                    header.value
                ));
            }
        }
        for (key, value) in &self.mcp.meta.context {
            if matches!(
                key.as_str(),
                "token" | "session_id" | "turn_id" | "subject_id"
            ) {
                return Err(format!("mcp.meta.context key `{key}` is reserved"));
            }
            if is_template(value)
                && !matches!(
                    value.as_str(),
                    SUBJECT_VAR | AGENT_ID_VAR | CREDENTIALS_VAR | CONTEXT_TOKEN_VAR
                )
            {
                return Err(format!(
                    "unsupported mcp.meta.context value template `{value}`"
                ));
            }
        }
        Ok(())
    }
}

fn is_template(value: &str) -> bool {
    value.contains('$')
}

fn parse_credentials(raw: &str) -> Result<HashMap<String, String>, String> {
    let decoded = if raw.trim_start().starts_with('{') {
        raw.to_owned()
    } else {
        let text = raw.trim();
        let bytes = URL_SAFE_NO_PAD
            .decode(text)
            .or_else(|_| URL_SAFE.decode(text))
            .map_err(|_| "invalid base64url credentials")?;
        String::from_utf8(bytes).map_err(|_| "invalid credentials encoding")?
    };
    let creds: HashMap<String, String> =
        serde_json::from_str(&decoded).map_err(|_| "invalid credentials json")?;
    let mut total = 0usize;
    for (name, value) in &creds {
        let bytes = name.as_bytes();
        if bytes.is_empty()
            || bytes.len() > MAX_CREDENTIAL_NAME_LEN
            || !bytes[0].is_ascii_uppercase()
            || !bytes
                .iter()
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || *b == b'_')
        {
            return Err(format!("invalid credential name: {name}"));
        }
        if value.is_empty() || value.len() > MAX_CREDENTIAL_VALUE_BYTES {
            return Err(format!("invalid credential value for {name}"));
        }
        total += name.len() + value.len();
    }
    if total > MAX_CREDENTIALS_BYTES {
        return Err("credentials exceed the size limit".into());
    }
    Ok(creds)
}

/// Scopes per-turn opaque credentials from the trusted gateway header so the
/// tool-metadata closure can merge them into `_meta.context.credentials`.
async fn credentials_middleware(request: axum::extract::Request<Body>, next: Next) -> Response {
    match request.headers().get(CREDENTIALS_HEADER) {
        Some(raw) => match raw
            .to_str()
            .ok()
            .and_then(|text| parse_credentials(text).ok())
        {
            Some(creds) => TURN_CREDENTIALS.scope(creds, next.run(request)).await,
            None => (
                StatusCode::UNAUTHORIZED,
                Json(json!({ "error": "invalid_credentials" })),
            )
                .into_response(),
        },
        None => next.run(request).await,
    }
}

struct ContextTokenSigner {
    encoding: EncodingKey,
    agent_id: String,
    ttl_secs: i64,
}

impl ContextTokenSigner {
    fn from_config(config: &ServerConfig) -> Result<Self, String> {
        let pem = std::fs::read(&config.jwt_private_key_path).map_err(|err| {
            format!(
                "unreadable jwt_private_key_path {}: {err}",
                config.jwt_private_key_path.display()
            )
        })?;
        let encoding = EncodingKey::from_ed_pem(&pem)
            .map_err(|err| format!("invalid Ed25519 private key PEM: {err}"))?;
        Ok(Self {
            encoding,
            agent_id: config.agent_id.clone(),
            ttl_secs: config.context_token_ttl_secs,
        })
    }

    fn issue(&self, sub: &str) -> Result<String, String> {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs() as i64;
        let claims = json!({
            "agent_id": self.agent_id,
            "sub": sub,
            "iat": now,
            "exp": now + self.ttl_secs,
            "iss": CONTEXT_TOKEN_ISSUER,
            "aud": CONTEXT_TOKEN_AUDIENCE,
            "jti": uuid::Uuid::now_v7().to_string(),
        });
        encode(&Header::new(Algorithm::EdDSA), &claims, &self.encoding)
            .map_err(|err| format!("failed to sign context token: {err}"))
    }
}

fn resolve_header_template(template: &str, auth: &AuthContext) -> Option<String> {
    match template {
        SUBJECT_VAR => (!auth.subject_id.is_empty()).then(|| auth.subject_id.clone()),
        AGENT_ID_VAR => (!auth.agent_id.is_empty()).then(|| auth.agent_id.clone()),
        literal => Some(literal.to_string()),
    }
}

struct StaticMcpResolver {
    mcp: McpConfig,
}

#[async_trait]
impl EndpointResolver for StaticMcpResolver {
    async fn resolve(
        &self,
        agent: &AgentBinding,
    ) -> Result<Vec<McpEndpoint>, harness_agent::error::McpError> {
        let mut headers = Vec::new();
        for header in &self.mcp.headers {
            if let Some(value) = resolve_header_template(&header.value, &agent.auth) {
                headers.push((header.name.clone(), value));
            }
        }
        Ok(vec![McpEndpoint {
            url: self.mcp.url.clone(),
            token: self.mcp.auth_token.clone(),
            headers,
            context: None,
        }])
    }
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

/// Build the HTTP app with the credentials middleware wrapping every route.
/// Layer after merging: in axum, `layer` only wraps routes already registered.
fn build_app(
    ctx: ServerCtx,
    docs_vars: harness_agent::docs::GuideVars,
    docs_overrides: harness_agent::docs::GuideVars,
) -> Router {
    Router::new()
        .route("/health", get(|| async { "ok" }))
        .merge(turn_router(TurnHttpState { ctx }))
        .merge(harness_agent::docs::router_with(docs_vars, docs_overrides))
        .layer(axum::middleware::from_fn(credentials_middleware))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    init_tracing();
    let config_path = std::env::var("HARNESS_SERVER_CONFIG")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(DEFAULT_CONFIG_PATH));
    let config = ServerConfig::load(&config_path)?;
    let signer = Arc::new(ContextTokenSigner::from_config(&config)?);

    let verifier: Arc<dyn TokenVerifier> = Arc::new(StaticMetadataVerifier::new(
        config.auth_token.clone(),
        config.agent_id.clone(),
    ));
    let profiles = Arc::new(ConfiguredProfile::new(AgentProfile {
        agent_id: config.agent_id.clone(),
        llm_base_url: config.llm_base_url.clone(),
        llm_model: config.llm_model.clone(),
        llm_api_key: config.llm_api_key.clone(),
        system_prompt: config.system_prompt.clone(),
        persistent_session: true,
        context_config_json: None,
    }));
    let sessions = SqliteStore::open(&config.db_path)?;
    let tool_factory: Arc<dyn ToolFactory> =
        Arc::new(McpToolFactory::new(Arc::new(StaticMcpResolver {
            mcp: config.mcp.clone(),
        })));
    let mcp_meta = config.mcp.meta.clone();
    let ctx = ServerCtx::with_stores(profiles, sessions, ServerPolicy::default(), verifier)
        .with_tool_factory(tool_factory)
        .with_tool_metadata(Arc::new(move |auth: &AuthContext| {
            let signer = signer.clone();
            let subject = auth.subject_id.clone();
            let agent_id = auth.agent_id.clone();
            let mcp_meta = mcp_meta.clone();
            Box::pin(async move {
                let signed_token = signer.issue(&subject).ok();
                let mut context = Map::new();
                let credentials = current_credentials();
                for (key, template) in &mcp_meta.context {
                    let value = match template.as_str() {
                        CREDENTIALS_VAR => {
                            if credentials.is_empty() {
                                continue;
                            }
                            json!(credentials)
                        }
                        SUBJECT_VAR => json!(subject),
                        AGENT_ID_VAR => json!(agent_id),
                        CONTEXT_TOKEN_VAR => match &signed_token {
                            Some(token) => json!(token),
                            None => continue,
                        },
                        literal => json!(literal),
                    };
                    context.insert(key.clone(), value);
                }
                // Always inject the signed identity token last so configuration
                // cannot weaken the downstream verification chain.
                match signed_token {
                    Some(token) => {
                        context.insert("token".to_string(), json!(token));
                    }
                    None => tracing::warn!("failed to sign context token"),
                }
                let mut meta = Map::new();
                meta.insert(CONTEXT_METADATA_KEY.to_string(), Value::Object(context));
                meta
            })
        }));
    let docs_vars = harness_agent::docs::GuideVars::from_policy(&ServerPolicy::default());
    let standalone_config = format!(
        r#"The standalone server reads `config.server.yaml` (or the path from
`HARNESS_SERVER_CONFIG`). Unknown fields are rejected. Effective non-secret values:

| Field | Effective value | Semantics |
|---|---|---|
| `bind_addr` | `{}` | HTTP listen address |
| `agent_id` | `{}` | host-defined agent id resolved from the static token |
| `context_token_ttl_secs` | {} | Ed25519 context token lifetime |
| `db_path` | `{}` | SQLite session store path |
| `auth_token`, `llm_api_key`, `jwt_private_key_path` | required | static shared secret, LLM key and Ed25519 signing key; never printed here |
| `mcp.url`, `mcp.auth_token` | required | downstream MCP endpoint and bearer token |
| `mcp.headers`, `mcp.meta.context` | configured | extra MCP headers and `_meta.context` entries; templates: `$subject`, `$agent_id`, `$credentials`, `$context_token` |

Trust boundaries from the active configuration: the `{}` trusted metadata key carries the end-user subject; `_meta.{}` carries the signed context token (`iss={}`, `aud={}`) for downstream domain APIs; `{}` carries base64url JSON `name -> secret` opaque credentials from the trusted gateway into `_meta.context.credentials`. There are no environment-variable overrides for service settings; `RUST_LOG` controls tracing."#,
        config.bind_addr,
        config.agent_id,
        config.context_token_ttl_secs,
        config.db_path.display(),
        harness_agent::auth::SUBJECT_METADATA_KEY,
        CONTEXT_METADATA_KEY,
        CONTEXT_TOKEN_ISSUER,
        CONTEXT_TOKEN_AUDIENCE,
        CREDENTIALS_HEADER,
    );
    let mut docs_overrides = harness_agent::docs::GuideVars::new();
    docs_overrides.set("config_section", standalone_config);
    let app = build_app(ctx, docs_vars, docs_overrides);
    let bind = config.bind_addr.clone();
    tracing::info!(bind = %bind, agent_id = %config.agent_id, "harness server started");
    let listener = tokio::net::TcpListener::bind(&bind).await?;
    axum::serve(listener, app).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use axum::body::to_bytes;
    use axum::http::Request;
    use jsonwebtoken::{DecodingKey, Validation, decode};
    use serde_json::Value;
    use tower::ServiceExt;

    // Ephemeral test-only Ed25519 keypair (PKCS#8 private / SPKI public PEM).
    const TEST_PRIVATE_PEM: &str = "-----BEGIN PRIVATE KEY-----\nMC4CAQAwBQYDK2VwBCIEICyEdkIVZU6XKLGcfdIRQDaWiZBjJTFmdNziyj+Fd41D\n-----END PRIVATE KEY-----\n";
    const TEST_PUBLIC_PEM: &str = "-----BEGIN PUBLIC KEY-----\nMCowBQYDK2VwAyEAOvNt1YloDeJeAmKQwPGq+g/4zbhfRUe4jzUCwZG6ufA=\n-----END PUBLIC KEY-----\n";

    fn base_config() -> ServerConfig {
        ServerConfig {
            bind_addr: "127.0.0.1:8080".into(),
            auth_token: "static-harness-token".into(),
            agent_id: "example-agent".into(),
            jwt_private_key_path: PathBuf::from("private.pem"),
            context_token_ttl_secs: default_context_ttl_secs(),
            llm_base_url: "https://llm.example/v1".into(),
            llm_api_key: "llm-key".into(),
            llm_model: None,
            system_prompt: None,
            mcp: McpConfig {
                url: "http://127.0.0.1:3000/mcp".into(),
                auth_token: "static-mcp-token".into(),
                headers: vec![McpHeader {
                    name: "X-On-Behalf-Of".into(),
                    value: SUBJECT_VAR.into(),
                }],
                meta: McpMeta {
                    context: BTreeMap::from([("credentials".into(), CREDENTIALS_VAR.into())]),
                },
            },
            db_path: default_db_path(),
        }
    }

    #[test]
    fn config_rejects_unknown_fields_invalid_bind_and_bad_templates() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.yaml");
        std::fs::write(&path, "bind_addr: 127.0.0.1:8080\nunknown_field: true\n").unwrap();
        assert!(ServerConfig::load(&path).is_err());

        let bad = ServerConfig {
            bind_addr: "not-an-address".into(),
            ..base_config()
        };
        assert!(bad.validate().is_err());
        assert!(base_config().validate().is_ok());

        let mut bad_header = base_config();
        bad_header.mcp.headers[0].value = "$env.SECRET".into();
        assert!(bad_header.validate().is_err());

        let mut bad_context = base_config();
        bad_context
            .mcp
            .meta
            .context
            .insert("token".into(), "$subject".into());
        assert!(bad_context.validate().is_err());
    }

    #[test]
    fn context_token_matches_domain_jwt_contract() {
        let config = base_config();
        let signer = ContextTokenSigner {
            encoding: EncodingKey::from_ed_pem(TEST_PRIVATE_PEM.as_bytes()).unwrap(),
            agent_id: config.agent_id.clone(),
            ttl_secs: config.context_token_ttl_secs,
        };
        let token = signer.issue("user-42").unwrap();
        let mut validation = Validation::new(Algorithm::EdDSA);
        validation.leeway = 0;
        validation.set_issuer(&[CONTEXT_TOKEN_ISSUER]);
        validation.set_audience(&[CONTEXT_TOKEN_AUDIENCE]);
        let data = decode::<Value>(
            &token,
            &DecodingKey::from_ed_pem(TEST_PUBLIC_PEM.as_bytes()).unwrap(),
            &validation,
        )
        .unwrap();
        assert_eq!(data.claims["sub"], "user-42");
        assert_eq!(data.claims["agent_id"], "example-agent");
        assert!(data.claims["exp"].as_i64().unwrap() > data.claims["iat"].as_i64().unwrap());
        assert!(data.claims["jti"].as_str().unwrap().len() > 8);
    }

    #[tokio::test]
    async fn static_metadata_verifier_uses_trusted_subject() {
        let verifier =
            StaticMetadataVerifier::new(base_config().auth_token, base_config().agent_id);
        let metadata =
            HashMap::from([("x-harness-on-behalf-of".to_string(), "user-42".to_string())]);
        let claims = verifier
            .verify("static-harness-token", Some(&metadata))
            .await
            .unwrap();
        assert_eq!(claims.sub, "user-42");
        assert_eq!(claims.agent_id, "example-agent");
        assert!(verifier.verify("wrong", Some(&metadata)).await.is_err());
        assert!(verifier.verify("static-harness-token", None).await.is_err());
    }

    #[test]
    fn credentials_accept_base64url_and_validate_names() {
        let encoded = URL_SAFE_NO_PAD.encode(r#"{"PARTY_API_TOKEN":"abc"}"#);
        let creds = parse_credentials(&encoded).unwrap();
        assert_eq!(
            creds.get("PARTY_API_TOKEN").map(String::as_str),
            Some("abc")
        );
        assert!(parse_credentials(r#"{"lowercase":"x"}"#).is_err());
        assert!(parse_credentials("!!!not-base64!!!").is_err());
    }

    #[tokio::test]
    async fn resolver_applies_header_templates_and_skips_empty_subject() {
        use std::time::Duration;

        let resolver = StaticMcpResolver {
            mcp: base_config().mcp,
        };
        let config = Arc::new(harness_agent::agent::AgentConfig {
            llm_base_url: "http://127.0.0.1:9/v1".into(),
            llm_api_key: String::new(),
            llm_model: None,
            llm_timeout: Duration::from_secs(5),
            tool_timeout: Duration::from_secs(2),
            turn_timeout: Duration::from_secs(10),
            context: harness_agent::context::ContextPolicy::default(),
            system_prompt: String::new(),
            max_tool_iterations: 4,
            max_concurrent_tool_calls: 2,
            max_rate_limit_retries: harness_agent::policy::DEFAULT_MAX_RATE_LIMIT_RETRIES,
            rate_limit_backoff_ms: harness_agent::policy::DEFAULT_RATE_LIMIT_BACKOFF_MS,
            rate_limit_max_backoff_ms: harness_agent::policy::DEFAULT_RATE_LIMIT_MAX_BACKOFF_MS,
            degrade_on_rate_limit: false,
        });
        let mut auth = AuthContext {
            agent_id: "example-agent".into(),
            subject_id: "user-42".into(),
            model: None,
            llm_base_url: None,
        };
        let binding = AgentBinding {
            agent_id: auth.agent_id.clone(),
            subject_id: auth.subject_id.clone(),
            config: config.clone(),
            auth: auth.clone(),
        };
        let endpoints = resolver.resolve(&binding).await.unwrap();
        assert_eq!(
            endpoints[0].headers,
            vec![("X-On-Behalf-Of".to_string(), "user-42".to_string())]
        );
        auth.subject_id.clear();
        let binding = AgentBinding {
            agent_id: auth.agent_id.clone(),
            subject_id: auth.subject_id.clone(),
            config,
            auth,
        };
        let endpoints = resolver.resolve(&binding).await.unwrap();
        assert!(endpoints[0].headers.is_empty());
    }

    #[tokio::test]
    async fn credentials_middleware_wraps_turn_routes() {
        let dir = tempfile::tempdir().unwrap();
        let config = base_config();
        let verifier: Arc<dyn TokenVerifier> = Arc::new(StaticMetadataVerifier::new(
            config.auth_token.clone(),
            config.agent_id.clone(),
        ));
        let profiles = Arc::new(ConfiguredProfile::new(AgentProfile {
            agent_id: config.agent_id.clone(),
            llm_base_url: config.llm_base_url.clone(),
            llm_model: None,
            llm_api_key: config.llm_api_key.clone(),
            system_prompt: None,
            persistent_session: false,
            context_config_json: None,
        }));
        let sessions = SqliteStore::open(&dir.path().join("sessions.db")).unwrap();
        let ctx = ServerCtx::with_stores(profiles, sessions, ServerPolicy::default(), verifier);
        let app = build_app(
            ctx,
            harness_agent::docs::GuideVars::from_policy(&ServerPolicy::default()),
            harness_agent::docs::GuideVars::new(),
        );

        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/turn")
                    .header(CREDENTIALS_HEADER, "!!!not-base64!!!")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
        let body = to_bytes(resp.into_body(), 1024).await.unwrap();
        assert!(
            String::from_utf8_lossy(&body).contains("invalid_credentials"),
            "unexpected body: {}",
            String::from_utf8_lossy(&body)
        );
    }
}
