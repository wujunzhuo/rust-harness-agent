//! Agent error taxonomy and its mapping onto JSON-RPC error objects.
//!
//! Failure modes that originate from the LLM provider (or from session state)
//! are mapped to JSON-RPC errors so client SDKs can identify them:
//!
//! | `AgentError`        | code     | `data.reason`        |
//! |---------------------|----------|----------------------|
//! | `RateLimited`       | `-32020` | `rate_limited`       |
//! | `Timeout`           | `-32021` | `timeout`            |
//! | `LlmProvider`       | `-32022` | `llm_error`          |
//! | `LlmAuth`           | `-32023` | `llm_auth`           |
//! | `TurnInProgress`    | `-32024` | `turn_in_progress`   |
//! | `SessionNotFound`   | `-32002` | `session_not_found`  |
//! | `EmptyPrompt`       | `-32602` | `empty_prompt`       |
//!
//! All custom codes live in the JSON-RPC server-error range
//! (`-32000..=-32099`). Every error carries a stable `data.reason`
//! discriminator, so clients can match on `data.reason` even if codes shift.
//! `rate_limited` additionally carries `data.retryAfterMs` when the provider
//! sent a `Retry-After` header, and `llm_error` carries `data.status` when the
//! provider answered with an HTTP status.

use agent_client_protocol::{Error as AcpError, ErrorCode};
use serde_json::json;

use crate::session::SessionError;

/// Provider rate limit (HTTP 429).
pub const CODE_RATE_LIMITED: i32 = -32020;
/// The LLM request exceeded its deadline.
pub const CODE_TIMEOUT: i32 = -32021;
/// Generic LLM provider failure (connection, 5xx, malformed stream, ...).
pub const CODE_LLM_ERROR: i32 = -32022;
/// LLM provider rejected our credentials (HTTP 401/403).
pub const CODE_LLM_AUTH: i32 = -32023;
/// Another prompt turn is already running for the session.
pub const CODE_TURN_IN_PROGRESS: i32 = -32024;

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
    /// `session/prompt` referenced an unknown session.
    #[error("session not found: {0}")]
    SessionNotFound(String),
    /// The prompt carried no usable text content.
    #[error("prompt contains no text content")]
    EmptyPrompt,
    /// A prompt turn is already in flight for this session.
    #[error("a turn is already in progress for this session")]
    TurnInProgress,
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
        }
    }

    /// The JSON-RPC error code for this error.
    pub fn code(&self) -> ErrorCode {
        match self {
            Self::RateLimited { .. } => ErrorCode::new(CODE_RATE_LIMITED),
            Self::Timeout => ErrorCode::new(CODE_TIMEOUT),
            Self::LlmAuth => ErrorCode::new(CODE_LLM_AUTH),
            Self::LlmProvider { .. } => ErrorCode::new(CODE_LLM_ERROR),
            Self::SessionNotFound(_) => ErrorCode::RESOURCE_NOT_FOUND,
            Self::EmptyPrompt => ErrorCode::INVALID_PARAMS,
            Self::TurnInProgress => ErrorCode::new(CODE_TURN_IN_PROGRESS),
        }
    }
}

impl From<AgentError> for AcpError {
    fn from(err: AgentError) -> Self {
        let mut data = json!({ "reason": err.reason() });
        match &err {
            AgentError::RateLimited { retry_after_ms } => {
                if let Some(ms) = retry_after_ms {
                    data["retryAfterMs"] = json!(ms);
                }
            }
            AgentError::LlmProvider { status, .. } => {
                if let Some(status) = status {
                    data["status"] = json!(status);
                }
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
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rate_limited_maps_to_dedicated_code_and_reason() {
        let err: AcpError = AgentError::RateLimited {
            retry_after_ms: Some(1_500),
        }
        .into();
        assert_eq!(err.code.value(), CODE_RATE_LIMITED);
        assert_eq!(err.data.as_ref().unwrap()["reason"], json!("rate_limited"));
        assert_eq!(
            err.data.as_ref().unwrap()["retryAfterMs"],
            json!(1_500)
        );
    }

    #[test]
    fn timeout_maps_to_dedicated_code_and_reason() {
        let err: AcpError = AgentError::Timeout.into();
        assert_eq!(err.code.value(), CODE_TIMEOUT);
        assert_eq!(err.data.as_ref().unwrap()["reason"], json!("timeout"));
    }

    #[test]
    fn provider_error_carries_status_when_known() {
        let err: AcpError = AgentError::LlmProvider {
            message: "internal server error".into(),
            status: Some(503),
        }
        .into();
        assert_eq!(err.code.value(), CODE_LLM_ERROR);
        assert_eq!(err.data.as_ref().unwrap()["reason"], json!("llm_error"));
        assert_eq!(err.data.as_ref().unwrap()["status"], json!(503));
    }

    #[test]
    fn auth_failure_maps_to_dedicated_code() {
        let err: AcpError = AgentError::LlmAuth.into();
        assert_eq!(err.code.value(), CODE_LLM_AUTH);
        assert_eq!(err.data.as_ref().unwrap()["reason"], json!("llm_auth"));
    }

    #[test]
    fn session_errors_map_with_stable_reasons() {
        let not_found: AcpError =
            AgentError::from(SessionError::NotFound("s1".into())).into();
        assert_eq!(not_found.code.value(), -32002);
        assert_eq!(
            not_found.data.as_ref().unwrap()["reason"],
            json!("session_not_found")
        );

        let busy: AcpError = AgentError::from(SessionError::TurnInProgress).into();
        assert_eq!(busy.code.value(), CODE_TURN_IN_PROGRESS);
        assert_eq!(
            busy.data.as_ref().unwrap()["reason"],
            json!("turn_in_progress")
        );
    }
}