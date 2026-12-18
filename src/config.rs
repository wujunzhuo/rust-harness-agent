//! Runtime configuration constants and per-agent configuration.
//!
//! Server-enforced limits live in [`ServerLimits`]; each resolved profile
//! becomes an [`AgentConfig`].

use std::time::Duration;

use crate::context::ContextConfig;
use crate::llm::TokenizerKind;

/// Built-in system prompt for agents that do not set one.
pub const DEFAULT_SYSTEM_PROMPT: &str = "You are a general-purpose agent running on a server. Use the tools available to you when appropriate, and verify your work as you go. Workspaces provided by tools may be temporary. Be concise.";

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

/// Per-agent runtime configuration built from an [`crate::agent_profile::AgentProfile`]
/// plus server-enforced limits from [`ServerLimits`].
#[derive(Debug, Clone)]
pub struct AgentConfig {
    /// Base URL of an OpenAI-compatible API (without the `/chat/completions`
    /// suffix).
    pub llm_base_url: String,
    /// Bearer token for the LLM API. Empty is allowed; calls then fail with
    /// an authentication error from the provider.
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
