//! Configuration: process-level settings and per-app runtime settings.
//!
//! Architecture: [`ServerConfig`] (bind address, SQLite path, session TTL) is
//! read once at startup from `config.yaml`. The `apps` table of that SQLite
//! file holds only customer-chosen settings (provider endpoint, model, system
//! prompt, context window); everything else is a server-enforced limit from
//! [`ServerLimits`], re-assembled into [`AppConfig`] on every `authenticate`.

use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::Deserialize;

use crate::context::ContextConfig;
use crate::tokens::TokenizerKind;

/// Built-in system prompt for apps that do not set one.
pub const DEFAULT_SYSTEM_PROMPT: &str = "You are a general-purpose agent running on a server. Your only tool is `bash`, which runs a single shell command in a fresh temporary directory. There is no persistent workspace and no file-editing tool: use shell commands to inspect data, run programs and produce results, and verify your work as you go. Be concise.";

/// Default path of the server config file (relative to the cwd).
pub const DEFAULT_CONFIG_PATH: &str = "config.yaml";

/// Server-enforced LLM deadline for one streaming request.
pub const LLM_TIMEOUT_SECS: u64 = 120;
/// Server-enforced deadline for one tool call.
pub const TOOL_TIMEOUT_SECS: u64 = 120;
/// Upper bound on LLM round-trips inside one user turn.
pub const DEFAULT_MAX_TOOL_ITERATIONS: usize = 32;
/// Maximum concurrent tool executions per app.
pub const DEFAULT_MAX_CONCURRENT_TOOL_CALLS: usize = 4;

/// Limits and policy knobs the server enforces for every app. Not customer
/// configurable; later they can come from server config or a tenant tier.
#[derive(Debug, Clone)]
pub struct ServerLimits {
    pub llm_timeout: Duration,
    pub tool_timeout: Duration,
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
    /// Address the HTTP/WebSocket server binds to.
    pub bind_addr: String,
    /// How long a session survives after its last activity before the GC
    /// drops it (and its SQLite rows).
    pub session_ttl: Duration,
    /// Path of the SQLite file holding sessions, checkpoints and tool results.
    pub db_path: PathBuf,
}

impl ServerConfig {
    /// Load from `path`. A missing file yields server defaults (the app
    /// directory is validated separately at startup); a malformed file is a
    /// hard error (fail fast).
    pub fn load(path: &Path) -> Result<Self, ConfigError> {
        let file = match std::fs::read_to_string(path) {
            Ok(text) => serde_yaml_ng::from_str(&text).map_err(|source| ConfigError::Parse {
                path: path.to_path_buf(),
                source,
            })?,
            Err(source) if source.kind() == std::io::ErrorKind::NotFound => {
                ServerConfigFile::default()
            }
            Err(source) => {
                return Err(ConfigError::Io {
                    path: path.to_path_buf(),
                    source,
                });
            }
        };
        Ok(Self {
            bind_addr: file.bind_addr,
            session_ttl: Duration::from_secs(file.session_ttl_secs),
            db_path: file.db_path,
        })
    }
}

/// Wire format of the config file (camelCase, unknown fields rejected).
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
struct ServerConfigFile {
    #[serde(default = "default_bind_addr")]
    bind_addr: String,
    #[serde(default = "default_session_ttl_secs")]
    session_ttl_secs: u64,
    #[serde(default = "default_db_path")]
    db_path: PathBuf,
}

impl Default for ServerConfigFile {
    fn default() -> Self {
        Self {
            bind_addr: default_bind_addr(),
            session_ttl_secs: default_session_ttl_secs(),
            db_path: default_db_path(),
        }
    }
}

fn default_bind_addr() -> String {
    "127.0.0.1:8080".to_string()
}

fn default_session_ttl_secs() -> u64 {
    // Seven days: sessions now live in SQLite rather than only in memory.
    604_800
}

fn default_db_path() -> PathBuf {
    PathBuf::from("data/sessions.db")
}

/// What went wrong loading the config file.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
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

/// Per-app runtime configuration: customer fields from the `apps` table plus
/// server-enforced limits from [`ServerLimits`].
#[derive(Debug, Clone)]
pub struct AppConfig {
    /// Base URL of an OpenAI-compatible API (without the `/chat/completions`
    /// suffix).
    pub llm_base_url: String,
    /// Bearer token for the LLM API. Empty is allowed; calls then fail with
    /// an auth error mapped to a JSON-RPC error.
    pub llm_api_key: String,
    /// Model name passed to the provider.
    pub llm_model: String,
    /// Overall deadline for one streaming LLM request.
    pub llm_timeout: Duration,
    /// Per-tool-call deadline: a call exceeding it is killed (bash children
    /// included) and its error fed back to the model.
    pub tool_timeout: Duration,
    /// Context window policy: exact token budget, compression thresholds
    /// and summary checkpointing.
    pub context: ContextConfig,
    /// System prompt prepended to every LLM request (not stored in sessions).
    pub system_prompt: String,
    /// Upper bound on LLM round-trips inside one user turn (tool loop budget).
    pub max_tool_iterations: usize,
    /// Maximum number of tool calls executing concurrently for this app.
    pub max_concurrent_tool_calls: usize,
}

impl AppConfig {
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
        assert_eq!(file.session_ttl_secs, 604_800);
    }

    #[test]
    fn missing_file_uses_defaults() {
        let cfg = ServerConfig::load(Path::new("/nonexistent/config.yaml"))
            .expect("missing config file should yield defaults");
        assert_eq!(cfg.bind_addr, "127.0.0.1:8080");
        assert!(cfg.session_ttl.as_secs() > 0);
    }

    #[test]
    fn yaml_config_loads_server_fields() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.yaml");
        std::fs::write(
            &path,
            r#"
# server
bindAddr: 0.0.0.0:9000
sessionTtlSecs: 60
"#,
        )
        .unwrap();
        let cfg = ServerConfig::load(&path).unwrap();
        assert_eq!(cfg.bind_addr, "0.0.0.0:9000");
        assert_eq!(cfg.session_ttl, Duration::from_secs(60));
    }

    #[test]
    fn example_config_parses() {
        let text = include_str!("../config.example.yaml");
        let file: ServerConfigFile = serde_yaml_ng::from_str(text).expect("example config");
        assert_eq!(file.bind_addr, "127.0.0.1:8080");
        assert_eq!(file.session_ttl_secs, 604_800);
    }

    #[test]
    fn malformed_yaml_is_a_parse_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.yaml");
        std::fs::write(&path, "bindAddr: [unclosed").unwrap();
        assert!(matches!(
            ServerConfig::load(&path),
            Err(ConfigError::Parse { .. })
        ));
    }

    #[test]
    fn base_url_trailing_slash_is_normalized() {
        let cfg = AppConfig {
            llm_base_url: "https://example.com/v1/".into(),
            llm_api_key: String::new(),
            llm_model: "test-model".into(),
            llm_timeout: Duration::from_secs(120),
            tool_timeout: Duration::from_secs(120),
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
