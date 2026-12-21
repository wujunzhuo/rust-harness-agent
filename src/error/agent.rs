//! Agent error taxonomy.
//!
//! `reason()` returns a stable discriminator shared with HTTP error bodies
//! (see [`crate::error::http`]); AG-UI `RUN_ERROR` events carry the error's
//! display message. Variants keep structured provider details
//! (`retry_after_ms`, `status`) for logging and matching.

use super::session::SessionError;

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
    /// A prompt turn is already in flight for this session.
    #[error("a turn is already in progress for this session")]
    TurnInProgress,
    /// The session is currently claimed by another connection.
    #[error("session is already in use by another connection")]
    SessionInUse,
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
    /// Whether this failure means the assembled prompt exceeded the model's
    /// context window and a stricter compression pass could help.
    pub fn is_context_overflow(&self) -> bool {
        match self {
            Self::ContextOverflow { .. } => true,
            Self::LlmProvider { status, message } => {
                if *status != Some(400) {
                    return false;
                }
                let lower = message.to_ascii_lowercase();
                lower.contains("context")
                    || lower.contains("max")
                    || lower.contains("length")
                    || lower.contains("too long")
                    || lower.contains("token")
            }
            _ => false,
        }
    }

    /// Stable machine-readable discriminator.
    pub fn reason(&self) -> &'static str {
        match self {
            Self::RateLimited { .. } => "rate_limited",
            Self::Timeout => "timeout",
            Self::LlmAuth => "llm_auth",
            Self::LlmProvider { .. } => "llm_error",
            Self::SessionNotFound(_) => "session_not_found",
            Self::TurnInProgress => "turn_in_progress",
            Self::SessionInUse => "session_in_use",
            Self::Internal(_) => "internal_error",
            Self::Storage(_) => "storage_error",
            Self::ContextOverflow { .. } => "context_overflow",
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
    fn context_overflow_is_detected() {
        assert!(
            AgentError::ContextOverflow {
                needed: 10,
                available: 5
            }
            .is_context_overflow()
        );
        assert!(
            AgentError::LlmProvider {
                message: "HTTP 400: maximum context length exceeded".into(),
                status: Some(400),
            }
            .is_context_overflow()
        );
        assert!(
            !AgentError::LlmProvider {
                message: "HTTP 400: bad request".into(),
                status: Some(400),
            }
            .is_context_overflow()
        );
        assert!(!AgentError::Timeout.is_context_overflow());
    }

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
