//! Agent error taxonomy and its mapping onto JSON-RPC error objects.
//!
//! Architecture: only standard JSON-RPC/ACP codes are used (no vendor code
//! space); a stable `data.reason` discriminator carries the specifics, so
//! clients match on `reason` rather than on codes. Each [`AgentError`] variant
//! maps to one code + reason; provider errors optionally carry extra data
//! (`retryAfterMs`, `status`).

use agent_client_protocol::{Error as AcpError, ErrorCode};
use serde_json::json;

use crate::session::SessionError;

/// Errors that can occur while serving an ACP request.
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
    /// `session/*` referenced an unknown session: wrong agent/subject, removed,
    /// or never existed.
    #[error("session not found: {0}")]
    SessionNotFound(String),
    /// The prompt carried no usable text content.
    #[error("prompt contains no text content")]
    EmptyPrompt,
    /// A prompt turn is already in flight for this session.
    #[error("a turn is already in progress for this session")]
    TurnInProgress,
    /// The session is currently claimed by another connection.
    #[error("session is already in use by another connection")]
    SessionInUse,
    /// The connection must `authenticate` before it may use sessions (or the
    /// `authenticate` attempt failed). `detail` is the stable `data.reason`.
    #[error("authentication required ({detail})")]
    Unauthenticated { detail: &'static str },
    /// The requested agent row could not be loaded or failed validation.
    #[error("agent configuration error: {0}")]
    AgentProfileError(String),
    /// The agent's tool set could not be assembled (e.g. its tool provider is
    /// unreachable).
    #[error("tool configuration error: {0}")]
    Tools(String),
    /// Unexpected internal failure (e.g. a detached task ended without a result).
    #[error("internal error: {0}")]
    Internal(String),
    /// The SQLite session store failed.
    #[error("session storage error: {0}")]
    Storage(String),
    /// The fixed parts of the prompt (system prompt, newest turn and the
    /// output reservation) do not fit the model's context window. Surfaced
    /// instead of silently truncating instructions.
    #[error("context window exceeded: {needed} tokens needed, {available} available")]
    ContextOverflow { needed: usize, available: usize },
}

impl AgentError {
    /// Stable machine-readable discriminator, carried in `data.reason`.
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

    /// The JSON-RPC error code for this error (standard codes only).
    pub fn code(&self) -> ErrorCode {
        match self {
            Self::RateLimited { .. }
            | Self::Timeout
            | Self::LlmAuth
            | Self::LlmProvider { .. }
            | Self::TurnInProgress
            | Self::SessionInUse
            | Self::AgentProfileError(_)
            | Self::Tools(_)
            | Self::Internal(_)
            | Self::Storage(_)
            | Self::ContextOverflow { .. } => ErrorCode::INTERNAL_ERROR,
            Self::SessionNotFound(_) => ErrorCode::RESOURCE_NOT_FOUND,
            Self::EmptyPrompt => ErrorCode::INVALID_PARAMS,
            Self::Unauthenticated { .. } => ErrorCode::AUTH_REQUIRED,
        }
    }
}

impl From<AgentError> for AcpError {
    fn from(err: AgentError) -> Self {
        let mut data = json!({ "reason": err.reason() });
        match &err {
            AgentError::RateLimited {
                retry_after_ms: Some(ms),
            } => {
                data["retryAfterMs"] = json!(ms);
            }
            AgentError::LlmProvider {
                status: Some(status),
                ..
            } => {
                data["status"] = json!(status);
            }
            AgentError::AgentProfileError(message)
            | AgentError::Tools(message)
            | AgentError::Storage(message)
            | AgentError::Internal(message) => {
                data["message"] = json!(message);
            }
            AgentError::ContextOverflow { needed, available } => {
                data["needed"] = json!(needed);
                data["available"] = json!(available);
            }
            _ => {}
        }
        AcpError::new(err.code(), err.to_string()).data(data)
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
    fn provider_errors_map_to_internal_error_with_stable_reasons() {
        let rate_limited: AcpError = AgentError::RateLimited {
            retry_after_ms: Some(1_500),
        }
        .into();
        assert_eq!(rate_limited.code.value(), -32603);
        assert_eq!(
            rate_limited.data.as_ref().unwrap()["reason"],
            json!("rate_limited")
        );
        assert_eq!(
            rate_limited.data.as_ref().unwrap()["retryAfterMs"],
            json!(1_500)
        );

        let timeout: AcpError = AgentError::Timeout.into();
        assert_eq!(timeout.code.value(), -32603);
        assert_eq!(timeout.data.as_ref().unwrap()["reason"], json!("timeout"));

        let llm_auth: AcpError = AgentError::LlmAuth.into();
        assert_eq!(llm_auth.code.value(), -32603);
        assert_eq!(llm_auth.data.as_ref().unwrap()["reason"], json!("llm_auth"));
    }

    #[test]
    fn provider_error_carries_status_when_known() {
        let err: AcpError = AgentError::LlmProvider {
            message: "internal server error".into(),
            status: Some(503),
        }
        .into();
        assert_eq!(err.code.value(), -32603);
        assert_eq!(err.data.as_ref().unwrap()["reason"], json!("llm_error"));
        assert_eq!(err.data.as_ref().unwrap()["status"], json!(503));
    }

    #[test]
    fn unauthenticated_maps_to_auth_required_with_detail_reason() {
        let err: AcpError = AgentError::Unauthenticated {
            detail: "invalid_api_key",
        }
        .into();
        assert_eq!(err.code.value(), -32000);
        assert_eq!(
            err.data.as_ref().unwrap()["reason"],
            json!("invalid_api_key")
        );
    }

    #[test]
    fn agent_profile_error_carries_message() {
        let err: AcpError = AgentError::AgentProfileError("boom".into()).into();
        assert_eq!(err.code.value(), -32603);
        assert_eq!(
            err.data.as_ref().unwrap()["reason"],
            json!("agent_profile_error")
        );
        assert_eq!(err.data.as_ref().unwrap()["message"], json!("boom"));
    }

    #[test]
    fn session_errors_map_with_stable_reasons() {
        let not_found: AcpError = AgentError::from(SessionError::NotFound("s1".into())).into();
        assert_eq!(not_found.code.value(), -32002);
        assert_eq!(
            not_found.data.as_ref().unwrap()["reason"],
            json!("session_not_found")
        );

        let busy: AcpError = AgentError::from(SessionError::TurnInProgress).into();
        assert_eq!(busy.code.value(), -32603);
        assert_eq!(
            busy.data.as_ref().unwrap()["reason"],
            json!("turn_in_progress")
        );
    }
}
