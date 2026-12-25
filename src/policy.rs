//! Server-wide policy: runtime limits, context defaults and model limits.

use crate::context::ContextDefaults;
use crate::context::DEFAULT_MAX_OUTPUT_TOKENS;
use crate::context::DEFAULT_MODEL_WINDOW;
use std::time::Duration;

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

/// Process-wide server policy: runtime limits plus context defaults.
#[derive(Debug, Clone, Default)]
pub struct ServerPolicy {
    pub runtime: RuntimeLimits,
    pub context: ContextDefaults,
}

/// Look up `(context_window, max_output_tokens)` for a model id.
pub trait ModelLimits: Send + Sync {
    /// `None` means the provider selects the model.
    fn limits(&self, model: Option<&str>) -> (usize, usize);
}

/// Conservative fallback: 128K context, 4K output for every model.
#[derive(Debug, Default, Clone, Copy)]
pub struct DefaultModelLimits;

impl ModelLimits for DefaultModelLimits {
    fn limits(&self, _model: Option<&str>) -> (usize, usize) {
        (DEFAULT_MODEL_WINDOW, DEFAULT_MAX_OUTPUT_TOKENS)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_limits_are_conservative() {
        let limits = DefaultModelLimits;
        assert_eq!(limits.limits(None), (131_072, 4_096));
        assert_eq!(limits.limits(Some("default-model")), (131_072, 4_096));
    }
}
