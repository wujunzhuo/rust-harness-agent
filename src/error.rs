//! Agent error taxonomy.
//!
//! A stable `reason` discriminator is carried by HTTP error responses and by
//! AG-UI `RUN_ERROR` events. Providers may attach extra data (`retryAfterMs`,
//! `status`) for logging; clients match on `reason` rather than prose.

use serde_json::json;

use crate::session::SessionError;

/// Errors that can occur while running a turn.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum AgentError {
    /// The provider rate-limited us (HTTP 429).
    #[error("LLM provider rate limit exceeded")]
    RateLimited { retry_after_ms: Option<u64> },
    /// The LLM request exceeded its overall deadline.
    #[error("LLM request timed out")]
    Timeout,
    /// The provider rejected our API key (HTTP 401/403).
    #[error("LLM provider authentication failed")]
    LlmAuth,
    /// Any other provider-side failure.
    #[error("LLM provider error: {message}")]
    LlmProvider {
        message: String,
        status: Option<u16>,
    },
    /// A session referenced an unknown conversation.
    #[error("session not found: {0}")]
    SessionNotFound(String),
    /// A prompt carried no usable text content.
    #[error("prompt contains no text content")]
    EmptyPrompt,
    /// A prompt turn is already in flight for this session.
    #[error("a turn is already in progress for this session")]
    TurnInProgress,
    /// The session is currently claimed by another connection.
    #[error("session is already in use by another connection")]
    SessionInUse,
    /// Authentication failed or was not supplied.
    #[error("authentication required ({detail})")]
    Unauthenticated { detail: &'static str },
    /// An agent profile could not be loaded or validated.
    #[error("agent profile error: {0}")]
    AgentProfileError(String),
    /// The tool set could not be assembled.
    #[error("tool configuration error: {0}")]
    Tools(String),
    /// Unexpected internal failure.
    #[error("internal error: {0}")]
    Internal(String),
    /// The session store failed.
    #[error("session storage error: {0}")]
    Storage(String),
    /// The fixed parts of the prompt do not fit the model's context window.
    #[error("context window exceeded: {needed} tokens needed, {available} available")]
    ContextOverflow { needed: usize, available: usize },
}

impl AgentError {
    /// Stable machine-readable discriminator.
    pub fn reason(&self) -> &'static str {
        match self {
            Self::RateLimited { .. } => "rate_limited",
            Self::Timeout => "timeout",
            Self::LlmAuth => "llm_auth",
            Self::LlmProvider { .. } => "llm_error",
            Self::SessionNotFound(_) => "session_not_found",
            Self::EmptyPrompt => "empty_prompt",
            Self::TurnInProgress => "turn_in_progress",
            Self::SessionInUse => "session_in_use",
            Self::Unauthenticated { detail } => detail,
            Self::AgentProfileError(_) => "agent_profile_error",
            Self::Tools(_) => "tools_error",
            Self::Internal(_) => "internal_error",
            Self::Storage(_) => "storage_error",
            Self::ContextOverflow { .. } => "context_overflow",
        }
    }

    /// Extra structured data for logs and error bodies.
    pub fn data(&self) -> serde_json::Value {
        match self {
            Self::RateLimited {
                retry_after_ms: Some(ms),
            } => json!({ "retryAfterMs": ms }),
            Self::LlmProvider {
                status: Some(status),
                ..
            } => json!({ "status": status }),
            Self::ContextOverflow { needed, available } => {
                json!({ "needed": needed, "available": available })
            }
            _ => json!({}),
        }
    }
}

impl From<SessionError> for AgentError {
    fn from(err: SessionError) -> Self {
        match err {
            SessionError::NotFound(id) => Self::SessionNotFound(id),
            SessionError::TurnInProgress => Self::TurnInProgress,
            SessionError::SessionInUse => Self::SessionInUse,
            SessionError::Storage(msg) => Self::Storage(msg),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reasons_are_stable() {
        assert_eq!(AgentError::Timeout.reason(), "timeout");
        assert_eq!(AgentError::TurnInProgress.reason(), "turn_in_progress");
        assert_eq!(
            AgentError::from(SessionError::NotFound("s1".into())).reason(),
            "session_not_found"
        );
    }
}
