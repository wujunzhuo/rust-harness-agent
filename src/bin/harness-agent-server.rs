//! Config-driven standalone harness server for internal deployments.
//!
//! Authenticates requests with a static shared token plus a trusted on-behalf-of
//! metadata key, resolves a configured LLM endpoint and Custos MCP endpoint,
//! and signs an Ed25519 context token for downstream domain APIs.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use axum::Router;
use axum::routing::get;
use harness_agent::agent::ServerCtx;
use harness_agent::agent::profile::{AgentProfile, ConfiguredProfile};
use harness_agent::auth::{AuthContext, StaticMetadataVerifier, TokenVerifier};
use harness_agent::policy::ServerPolicy;
use harness_agent::store::SqliteStore;
use harness_agent::tool::mcp::{EndpointResolver, McpEndpoint, McpToolFactory};
use harness_agent::tool::{AgentBinding, ToolFactory};
use harness_agent::turn::http::{TurnHttpState, router as turn_router};
use jsonwebtoken::{Algorithm, EncodingKey, Header, encode};
use serde::Deserialize;
use serde_json::{Map, json};

const DEFAULT_CONFIG_PATH: &str = "config.server.yaml";
const CONTEXT_TOKEN_ISSUER: &str = "harness-agent";
const CONTEXT_TOKEN_AUDIENCE: &str = "harness-domain";
const CONTEXT_METADATA_KEY: &str = "context";
const DEFAULT_CONTEXT_TTL_SECS: i64 = 12 * 60 * 60;
const DEFAULT_DB_PATH: &str = "data/harness_sessions.db";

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
    custos_mcp_url: String,
    custos_auth_token: String,
    #[serde(default = "default_db_path")]
    db_path: PathBuf,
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
        if self.auth_token.trim().is_empty() || self.custos_auth_token.trim().is_empty() {
            return Err("auth_token and custos_auth_token must not be empty".into());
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
        Ok(())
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

struct StaticCustosResolver {
    url: String,
    token: String,
}

#[async_trait]
impl EndpointResolver for StaticCustosResolver {
    async fn resolve(
        &self,
        _agent: &AgentBinding,
    ) -> Result<Vec<McpEndpoint>, harness_agent::error::McpError> {
        Ok(vec![McpEndpoint {
            url: self.url.clone(),
            token: self.token.clone(),
            headers: Vec::new(),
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
        Arc::new(McpToolFactory::new(Arc::new(StaticCustosResolver {
            url: config.custos_mcp_url.clone(),
            token: config.custos_auth_token.clone(),
        })));
    let ctx = ServerCtx::with_stores(profiles, sessions, ServerPolicy::default(), verifier)
        .with_tool_factory(tool_factory)
        .with_tool_metadata(Arc::new(move |auth: &AuthContext| {
            let signer = signer.clone();
            let subject = auth.subject_id.clone();
            Box::pin(async move {
                let mut meta = Map::new();
                match signer.issue(&subject) {
                    Ok(token) => {
                        meta.insert(CONTEXT_METADATA_KEY.to_string(), json!({ "token": token }));
                    }
                    Err(err) => tracing::warn!(%err, "failed to sign context token"),
                }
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
| `auth_token`, `custos_auth_token`, `llm_api_key`, `jwt_private_key_path` | required | static shared secret, Custos MCP token, LLM key and Ed25519 signing key; never printed here |

Trust boundaries from the active configuration: the `{}` trusted metadata key carries the end-user subject; `_meta.{}` carries the signed context token (`iss={}`, `aud={}`) for downstream domain APIs. There are no environment-variable overrides for service settings; `RUST_LOG` controls tracing."#,
        config.bind_addr,
        config.agent_id,
        config.context_token_ttl_secs,
        config.db_path.display(),
        harness_agent::auth::static_metadata::SUBJECT_METADATA_KEY,
        CONTEXT_METADATA_KEY,
        CONTEXT_TOKEN_ISSUER,
        CONTEXT_TOKEN_AUDIENCE,
    );
    let mut docs_overrides = harness_agent::docs::GuideVars::new();
    docs_overrides.set("config_section", standalone_config);
    let app = Router::new()
        .route("/health", get(|| async { "ok" }))
        .merge(turn_router(TurnHttpState { ctx }))
        .merge(harness_agent::docs::router_with(docs_vars, docs_overrides));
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
    use jsonwebtoken::{DecodingKey, Validation, decode};
    use serde_json::Value;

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
            custos_mcp_url: "http://127.0.0.1:3000/mcp".into(),
            custos_auth_token: "static-custos-token".into(),
            db_path: default_db_path(),
        }
    }

    #[test]
    fn config_rejects_unknown_fields_and_invalid_bind() {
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
}
