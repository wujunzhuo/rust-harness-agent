//! Environment-based configuration.
//!
//! Every knob has a sane default so the agent runs with no configuration;
//! real deployments point `LLM_BASE_URL`/`LLM_API_KEY`/`LLM_MODEL` at their
//! OpenAI-compatible provider.

use std::env;
use std::path::PathBuf;
use std::time::Duration;

use crate::context::ContextConfig;

#[derive(Debug, Clone)]
pub struct Config {
    /// Address the HTTP/WebSocket server binds to.
    pub bind_addr: String,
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
}

impl Config {
    /// Build from environment variables:
    ///
    /// | Variable                | Default                      |
    /// |-------------------------|------------------------------|
    /// | `HARNESS_BIND_ADDR`     | `127.0.0.1:8080`             |
    /// | `HARNESS_WORKDIR`       | process current directory    |
    /// | `LLM_BASE_URL`          | `https://api.openai.com/v1`  |
    /// | `LLM_API_KEY`           | *(empty)*                    |
    /// | `LLM_MODEL`             | `gpt-4o-mini`                |
    /// | `LLM_TIMEOUT_SECS`      | `120`                        |
    /// | `TOOL_TIMEOUT_SECS`     | `120`                        |
    /// | `CONTEXT_TOKEN_BUDGET`  | `8000`                       |
    /// | `CONTEXT_MAX_TURNS`     | `16`                         |
    /// | `SYSTEM_PROMPT`         | built-in concise-assistant prompt |
    pub fn from_env() -> Self {
        Self {
            bind_addr: env_str("HARNESS_BIND_ADDR", "127.0.0.1:8080"),
            workdir: env::var_os("HARNESS_WORKDIR")
                .map(PathBuf::from)
                .unwrap_or_else(|| {
                    env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
                }),
            llm_base_url: env_str("LLM_BASE_URL", "https://api.openai.com/v1"),
            llm_api_key: env_str("LLM_API_KEY", ""),
            llm_model: env_str("LLM_MODEL", "gpt-4o-mini"),
            llm_timeout: Duration::from_secs(env_u64("LLM_TIMEOUT_SECS", 120)),
            tool_timeout: Duration::from_secs(env_u64("TOOL_TIMEOUT_SECS", 120)),
            context: ContextConfig {
                token_budget: env_usize("CONTEXT_TOKEN_BUDGET", 8_000),
                max_turns: env_usize("CONTEXT_MAX_TURNS", 16),
            },
            system_prompt: env_str(
                "SYSTEM_PROMPT",
                "You are a coding agent running on a server. You have tools \
                 to read, write and edit files and to run bash commands in \
                 the working directory; use them to accomplish tasks and \
                 verify your work. Be concise.",
            ),
        }
    }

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

fn env_usize(key: &str, default: usize) -> usize {
    env_u64(key, default as u64) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_sane() {
        // Note: depends on the ambient environment; only asserts the shape.
        let cfg = Config::from_env();
        assert!(!cfg.bind_addr.is_empty());
        assert!(cfg.chat_completions_url().ends_with("/chat/completions"));
        assert!(cfg.llm_timeout.as_secs() > 0);
        assert!(cfg.tool_timeout.as_secs() > 0);
        assert!(!cfg.workdir.as_os_str().is_empty());
        assert!(cfg.context.max_turns >= 1);
    }

    #[test]
    fn base_url_trailing_slash_is_normalized() {
        let mut cfg = Config::from_env();
        cfg.llm_base_url = "https://example.com/v1/".into();
        assert_eq!(
            cfg.chat_completions_url(),
            "https://example.com/v1/chat/completions"
        );
    }
}