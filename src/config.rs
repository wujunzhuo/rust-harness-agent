//! Server-wide runtime limits and context defaults.

use std::time::Duration;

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

/// Server-enforced runtime limits shared by every agent.
#[derive(Debug, Clone)]
pub struct RuntimeLimits {
    pub llm_timeout: Duration,
    pub tool_timeout: Duration,
    pub turn_timeout: Duration,
    pub max_tool_iterations: usize,
    pub max_concurrent_tool_calls: usize,
}

impl Default for RuntimeLimits {
    fn default() -> Self {
        Self {
            llm_timeout: Duration::from_secs(LLM_TIMEOUT_SECS),
            tool_timeout: Duration::from_secs(TOOL_TIMEOUT_SECS),
            turn_timeout: Duration::from_secs(TURN_TIMEOUT_SECS),
            max_tool_iterations: DEFAULT_MAX_TOOL_ITERATIONS,
            max_concurrent_tool_calls: DEFAULT_MAX_CONCURRENT_TOOL_CALLS,
        }
    }
}

/// Default context policy applied to every agent before per-agent overrides
/// and model-limit lookup.
#[derive(Debug, Clone)]
pub struct ContextDefaults {
    pub safety_margin_tokens: usize,
    pub token_budget: Option<usize>,
    pub max_turns: usize,
    pub compress_at_ratio: f64,
    pub compress_at_tokens: Option<usize>,
    pub summary_target_ratio: f64,
    pub summary_max_tokens: usize,
    pub tokenizer: TokenizerKind,
}

impl Default for ContextDefaults {
    fn default() -> Self {
        Self {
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

/// Process-wide server policy: runtime limits plus context defaults.
#[derive(Debug, Clone, Default)]
pub struct ServerPolicy {
    pub runtime: RuntimeLimits,
    pub context: ContextDefaults,
}
