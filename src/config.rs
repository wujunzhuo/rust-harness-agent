//! Process configuration and the agent profile.
//!
//! [`ServerConfig`] holds the bind address, database path, token settings and
//! one agent profile, read from `config.yaml` at startup. Server-enforced
//! limits live in [`ServerLimits`].

use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::Deserialize;

use crate::agent_profile::AgentProfile;
use crate::context::ContextConfig;
use crate::llm_token::TokenizerKind;
use crate::mcp::McpEndpoint;

/// Built-in system prompt for agents that do not set one.
pub const DEFAULT_SYSTEM_PROMPT: &str = "You are a general-purpose agent running on a server. Your only tool is `bash`, which runs a single shell command in a fresh temporary directory. There is no persistent workspace and no file-editing tool: use shell commands to inspect data, run programs and produce results, and verify your work as you go. Be concise.";

/// Default path of the server config file (relative to the cwd).
pub const DEFAULT_CONFIG_PATH: &str = "config.yaml";

/// Default lifetime of an issued `access_token`: one week. The token holder
/// caches the token until shortly before expiry, so a long TTL is safe.
pub const DEFAULT_JWT_TTL_SECS: u64 = 604_800;

/// Server-enforced LLM deadline for one streaming request.
pub const LLM_TIMEOUT_SECS: u64 = 120;
/// Server-enforced deadline for one tool call.
pub const TOOL_TIMEOUT_SECS: u64 = 120;
/// Server-enforced deadline for an entire user turn, including prompt
/// assembly, queued tools and every LLM round-trip.
pub const TURN_TIMEOUT_SECS: u64 = 600;
/// Upper bound on LLM round-trips inside one user turn.
pub const DEFAULT_MAX_TOOL_ITERATIONS: usize = 32;
/// Maximum concurrent tool executions per agent.
pub const DEFAULT_MAX_CONCURRENT_TOOL_CALLS: usize = 4;

/// Limits and policy knobs the server enforces for every agent. Not customer
/// configurable; later they can come from server config.
#[derive(Debug, Clone)]
pub struct ServerLimits {
    pub llm_timeout: Duration,
    pub tool_timeout: Duration,
    pub turn_timeout: Duration,
    pub max_tool_iterations: usize,
    pub max_concurrent_tool_calls: usize,
    pub safety_margin_tokens: usize,
    pub token_budget: Option<usize>,
    pub max_turns: usize,
    pub compress_at_ratio: f64,
    pub compress_at_tokens: Option<usize>,
    pub summary_target_ratio: f64,
    pub summary_max_tokens: usize,
    pub tokenizer: TokenizerKind,
}

impl Default for ServerLimits {
    fn default() -> Self {
        Self {
            llm_timeout: Duration::from_secs(LLM_TIMEOUT_SECS),
            tool_timeout: Duration::from_secs(TOOL_TIMEOUT_SECS),
            turn_timeout: Duration::from_secs(TURN_TIMEOUT_SECS),
            max_tool_iterations: DEFAULT_MAX_TOOL_ITERATIONS,
            max_concurrent_tool_calls: DEFAULT_MAX_CONCURRENT_TOOL_CALLS,
            safety_margin_tokens: crate::context::DEFAULT_SAFETY_MARGIN_TOKENS,
            token_budget: None,
            max_turns: crate::context::DEFAULT_MAX_TURNS,
            compress_at_ratio: crate::context::DEFAULT_COMPRESS_AT_RATIO,
            compress_at_tokens: None,
            summary_target_ratio: crate::context::DEFAULT_SUMMARY_TARGET_RATIO,
            summary_max_tokens: crate::context::DEFAULT_SUMMARY_MAX_TOKENS,
            tokenizer: TokenizerKind::default(),
        }
    }
}

/// Process-level configuration.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// Address the HTTP server binds to.
    pub bind_addr: String,
    /// Path of the SQLite file holding sessions, checkpoints and tool results.
    pub db_path: PathBuf,
    /// Persistent HMAC secret used to sign `access_token` JWTs. Must survive
    /// restarts; loaded from the gitignored config file.
    pub jwt_secret: String,
    /// Lifetime of an issued `access_token`.
    pub jwt_ttl: Duration,
    /// Secret accepted by the standalone demo's local token exchange.
    pub demo_api_key: String,
    /// The single agent this engine serves.
    pub profile: AgentProfile,
    /// Optional static MCP endpoints.
    pub mcp_endpoints: Vec<McpEndpoint>,
    /// Cache lifetime for MCP tool listings.
    pub mcp_ttl: Duration,
}

impl ServerConfig {
    /// Default config file path.
    pub const DEFAULT_CONFIG_PATH: &'static str = DEFAULT_CONFIG_PATH;

    /// Load from `path`. The file is mandatory: it holds the persistent JWT
    /// secret. A missing or malformed file is a hard error (fail fast); agents
    /// and sessions live in the SQLite database named by `db_path`.
    pub fn load(path: &Path) -> Result<Self, ConfigError> {
        let file: ServerConfigFile = match std::fs::read_to_string(path) {
            Ok(text) => serde_yaml_ng::from_str(&text).map_err(|source| ConfigError::Parse {
                path: path.to_path_buf(),
                source,
            })?,
            Err(source) if source.kind() == std::io::ErrorKind::NotFound => {
                return Err(ConfigError::Missing {
                    path: path.to_path_buf(),
                });
            }
            Err(source) => {
                return Err(ConfigError::Io {
                    path: path.to_path_buf(),
                    source,
                });
            }
        };
        crate::auth::validate_secret(&file.jwt_secret)
            .map_err(|err| ConfigError::WeakSecret(err.to_string()))?;
        Ok(Self {
            bind_addr: file.bind_addr,
            db_path: file.db_path,
            jwt_secret: file.jwt_secret,
            jwt_ttl: Duration::from_secs(file.jwt_ttl_secs),
            demo_api_key: file.demo_api_key,
            mcp_endpoints: file.mcp.endpoints(),
            mcp_ttl: Duration::from_secs(file.mcp.tools_cache_ttl_secs),
            profile: AgentProfile {
                agent_id: file.agent_profile.agent_id,
                llm_base_url: file.agent_profile.llm_base_url,
                llm_model: (!file.agent_profile.llm_model.is_empty())
                    .then_some(file.agent_profile.llm_model),
                llm_api_key: file.agent_profile.llm_api_key,
                system_prompt: (!file.agent_profile.system_prompt.is_empty())
                    .then_some(file.agent_profile.system_prompt),
                persistent_session: file.agent_profile.persistent_session,
            },
        })
    }
}

/// Wire format of the config file (snake_case, unknown fields rejected).
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "snake_case")]
struct ServerConfigFile {
    #[serde(default = "default_bind_addr")]
    bind_addr: String,
    #[serde(default = "default_db_path")]
    db_path: PathBuf,
    /// Persistent signing secret. No default value.
    jwt_secret: String,
    #[serde(default = "default_jwt_ttl_secs")]
    jwt_ttl_secs: u64,
    #[serde(default)]
    demo_api_key: String,
    #[serde(default)]
    agent_profile: AgentProfileFile,
    #[serde(default)]
    mcp: McpFile,
}

/// Single agent profile in the config file.
#[derive(Debug, Deserialize)]
#[serde(default, rename_all = "snake_case")]
struct AgentProfileFile {
    agent_id: String,
    llm_base_url: String,
    llm_model: String,
    llm_api_key: String,
    system_prompt: String,
    persistent_session: bool,
}

impl Default for AgentProfileFile {
    fn default() -> Self {
        Self {
            agent_id: String::new(),
            llm_base_url: String::new(),
            llm_model: String::new(),
            llm_api_key: String::new(),
            system_prompt: String::new(),
            persistent_session: false,
        }
    }
}

/// Optional static MCP endpoints. An empty `servers` list disables MCP tools.
#[derive(Debug, Deserialize)]
#[serde(default, rename_all = "snake_case")]
struct McpFile {
    servers: Vec<McpServerFile>,
    tools_cache_ttl_secs: u64,
}

#[derive(Debug, Deserialize)]
#[serde(default, rename_all = "snake_case")]
struct McpServerFile {
    endpoint: String,
    token: String,
    headers: std::collections::HashMap<String, String>,
}

impl Default for McpServerFile {
    fn default() -> Self {
        Self {
            endpoint: String::new(),
            token: String::new(),
            headers: std::collections::HashMap::new(),
        }
    }
}

impl McpFile {
    fn endpoints(&self) -> Vec<McpEndpoint> {
        self.servers
            .iter()
            .filter(|server| !server.endpoint.trim().is_empty())
            .map(|server| McpEndpoint {
                url: server.endpoint.clone(),
                token: server.token.clone(),
                headers: server
                    .headers
                    .iter()
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect(),
            })
            .collect()
    }
}

impl Default for McpFile {
    fn default() -> Self {
        Self {
            servers: Vec::new(),
            tools_cache_ttl_secs: 60,
        }
    }
}

impl Default for ServerConfigFile {
    fn default() -> Self {
        Self {
            bind_addr: default_bind_addr(),
            db_path: default_db_path(),
            jwt_secret: String::new(),
            jwt_ttl_secs: default_jwt_ttl_secs(),
            demo_api_key: String::new(),
            agent_profile: AgentProfileFile::default(),
            mcp: McpFile::default(),
        }
    }
}

fn default_jwt_ttl_secs() -> u64 {
    DEFAULT_JWT_TTL_SECS
}

fn default_bind_addr() -> String {
    "127.0.0.1:8080".to_string()
}

fn default_db_path() -> PathBuf {
    PathBuf::from("data/sessions.db")
}

/// What went wrong loading the config file.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    /// `config.yaml` is mandatory now: it holds the persistent JWT secret.
    #[error("missing config file {}: copy config.example.yaml and set jwt_secret", path.display())]
    Missing { path: PathBuf },
    #[error("invalid JWT signing secret: {0}")]
    WeakSecret(String),
    #[error("cannot read config file {}: {source}", path.display())]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("config file {} is not valid: {source}", path.display())]
    Parse {
        path: PathBuf,
        source: serde_yaml_ng::Error,
    },
}

/// Per-agent runtime configuration: customer fields from the `agents` table plus
/// server-enforced limits from [`ServerLimits`].
#[derive(Debug, Clone)]
pub struct AgentConfig {
    /// Base URL of an OpenAI-compatible API (without the `/chat/completions`
    /// suffix).
    pub llm_base_url: String,
    /// Bearer token for the LLM API. Empty is allowed; calls then fail with
    /// an auth error mapped to a JSON-RPC error.
    pub llm_api_key: String,
    /// Model name passed to the provider. `None` omits the field so the
    /// provider can select its own model.
    pub llm_model: Option<String>,
    /// Overall deadline for one streaming LLM request.
    pub llm_timeout: Duration,
    /// Per-tool-call deadline: a call exceeding it (including time spent
    /// waiting for a concurrency slot) is killed and its error fed back.
    pub tool_timeout: Duration,
    /// Absolute deadline for the whole turn, from prompt assembly to the final
    /// answer. Every phase is capped by it.
    pub turn_timeout: Duration,
    /// Context window policy: exact token budget, compression thresholds
    /// and summary checkpointing.
    pub context: ContextConfig,
    /// System prompt prepended to every LLM request (not stored in sessions).
    pub system_prompt: String,
    /// Upper bound on LLM round-trips inside one user turn (tool loop budget).
    pub max_tool_iterations: usize,
    /// Maximum number of tool calls executing concurrently for this agent.
    pub max_concurrent_tool_calls: usize,
}

impl AgentConfig {
    /// Full chat-completions endpoint URL derived from [`Self::llm_base_url`].
    pub fn chat_completions_url(&self) -> String {
        format!(
            "{}/chat/completions",
            self.llm_base_url.trim_end_matches('/')
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_sane() {
        let file = ServerConfigFile::default();
        assert_eq!(file.bind_addr, "127.0.0.1:8080");
        assert_eq!(file.jwt_ttl_secs, DEFAULT_JWT_TTL_SECS);
    }

    #[test]
    fn missing_file_is_a_hard_error() {
        assert!(matches!(
            ServerConfig::load(Path::new("/nonexistent/config.yaml")),
            Err(ConfigError::Missing { .. })
        ));
    }

    #[test]
    fn yaml_config_loads_server_fields() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.yaml");
        std::fs::write(
            &path,
            r#"
# server
bind_addr: 0.0.0.0:9000
jwt_secret: abcdef0123456789abcdef0123456789
jwt_ttl_secs: 3600
"#,
        )
        .unwrap();
        let cfg = ServerConfig::load(&path).unwrap();
        assert_eq!(cfg.bind_addr, "0.0.0.0:9000");
        assert_eq!(cfg.jwt_secret, "abcdef0123456789abcdef0123456789");
        assert_eq!(cfg.jwt_ttl, Duration::from_secs(3600));
    }

    #[test]
    fn example_config_parses() {
        let text = include_str!("../config.example.yaml");
        let file: ServerConfigFile = serde_yaml_ng::from_str(text).expect("example config");
        assert_eq!(file.bind_addr, "127.0.0.1:8080");
        assert_eq!(file.jwt_ttl_secs, DEFAULT_JWT_TTL_SECS);
        assert!(!file.jwt_secret.is_empty());
    }

    #[test]
    fn weak_jwt_secret_is_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.yaml");
        std::fs::write(&path, "jwt_secret: too-short\n").unwrap();
        assert!(matches!(
            ServerConfig::load(&path),
            Err(ConfigError::WeakSecret(_))
        ));
    }

    #[test]
    fn malformed_yaml_is_a_parse_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.yaml");
        std::fs::write(&path, "bind_addr: [unclosed").unwrap();
        assert!(matches!(
            ServerConfig::load(&path),
            Err(ConfigError::Parse { .. })
        ));
    }

    #[test]
    fn base_url_trailing_slash_is_normalized() {
        let cfg = AgentConfig {
            llm_base_url: "https://example.com/v1/".into(),
            llm_api_key: String::new(),
            llm_model: Some("test-model".into()),
            llm_timeout: Duration::from_secs(120),
            tool_timeout: Duration::from_secs(120),
            turn_timeout: Duration::from_secs(600),
            context: ContextConfig::default(),
            system_prompt: DEFAULT_SYSTEM_PROMPT.to_string(),
            max_tool_iterations: DEFAULT_MAX_TOOL_ITERATIONS,
            max_concurrent_tool_calls: DEFAULT_MAX_CONCURRENT_TOOL_CALLS,
        };
        assert_eq!(
            cfg.chat_completions_url(),
            "https://example.com/v1/chat/completions"
        );
    }
}
