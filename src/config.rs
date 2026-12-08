//! Server-level and per-app configuration.
//!
//! The process-level [`ServerConfig`] comes from the environment. Every app's
//! runtime settings ([`AppConfig`]: LLM endpoint/credentials, context limits,
//! iteration budget, workdir, system prompt, ...) live in the apps file loaded
//! by [`crate::apps`] — one entry per tenant app. The file is re-read on every
//! `authenticate`, so operator edits apply to the next connection without a
//! restart.

use std::env;
use std::path::PathBuf;
use std::time::Duration;

use crate::context::ContextConfig;

/// Built-in system prompt for apps that do not set one.
pub const DEFAULT_SYSTEM_PROMPT: &str = "You are a coding agent running on a server. You have tools to read, write and edit files and to run bash commands in the working directory; use them to accomplish tasks and verify your work. Be concise.";

/// Process-level configuration, from the environment.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// Address the HTTP/WebSocket server binds to.
    pub bind_addr: String,
    /// Apps file (JSON) listing every tenant app. Re-read on every
    /// `authenticate`; validated at startup so a broken file fails fast.
    pub apps_file: PathBuf,
    /// How long a session survives after its last activity before the GC
    /// drops it.
    pub session_ttl: Duration,
}

impl ServerConfig {
    /// Build from environment variables:
    ///
    /// | Variable            | Default          |
    /// |---------------------|------------------|
    /// | `HARNESS_BIND_ADDR` | `127.0.0.1:8080` |
    /// | `HARNESS_APPS_FILE` | `apps.json`      |
    /// | `SESSION_TTL_SECS`  | `900`            |
    pub fn from_env() -> Self {
        Self {
            bind_addr: env_str("HARNESS_BIND_ADDR", "127.0.0.1:8080"),
            apps_file: PathBuf::from(env_str("HARNESS_APPS_FILE", "apps.json")),
            session_ttl: Duration::from_secs(env_u64("SESSION_TTL_SECS", 900)),
        }
    }
}

/// Per-app runtime configuration, from one entry of the apps file.
#[derive(Debug, Clone)]
pub struct AppConfig {
    /// Working directory tools operate in: relative file paths resolve
    /// against it and `bash` commands run with it as cwd.
    pub workdir: PathBuf,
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
    /// Context window policy (token budget + max turns).
    pub context: ContextConfig,
    /// System prompt prepended to every LLM request (not stored in sessions).
    pub system_prompt: String,
    /// Upper bound on LLM round-trips inside one user turn (tool loop budget).
    pub max_tool_iterations: usize,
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

fn env_str(key: &str, default: &str) -> String {
    env::var(key).unwrap_or_else(|_| default.to_string())
}

fn env_u64(key: &str, default: u64) -> u64 {
    env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn server_defaults_are_sane() {
        // Note: depends on the ambient environment; only asserts the shape.
        let cfg = ServerConfig::from_env();
        assert!(!cfg.bind_addr.is_empty());
        assert!(!cfg.apps_file.as_os_str().is_empty());
        assert!(cfg.session_ttl.as_secs() > 0);
    }

    fn sample_app() -> AppConfig {
        AppConfig {
            workdir: PathBuf::from("/srv/agents/acme"),
            llm_base_url: "https://example.com/v1/".into(),
            llm_api_key: String::new(),
            llm_model: "test-model".into(),
            llm_timeout: Duration::from_secs(120),
            tool_timeout: Duration::from_secs(120),
            context: ContextConfig::default(),
            system_prompt: DEFAULT_SYSTEM_PROMPT.to_string(),
            max_tool_iterations: 8,
        }
    }

    #[test]
    fn base_url_trailing_slash_is_normalized() {
        let cfg = sample_app();
        assert_eq!(
            cfg.chat_completions_url(),
            "https://example.com/v1/chat/completions"
        );
    }
}