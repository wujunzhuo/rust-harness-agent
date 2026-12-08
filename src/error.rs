//! Agent error taxonomy and its mapping onto JSON-RPC error objects.
//!
//! Only standard JSON-RPC/ACP codes are used; the stable `data.reason`
//! discriminator carries the specifics, so clients match on `reason` and
//! never on vendor codes:
//!
//! | `AgentError`        | code                            | `data.reason`         |
//! |---------------------|---------------------------------|-----------------------|
//! | `RateLimited`       | `-32603` InternalError          | `rate_limited`        |
//! | `Timeout`           | `-32603` InternalError          | `timeout`             |
//! | `LlmProvider`       | `-32603` InternalError          | `llm_error`           |
//! | `LlmAuth`           | `-32603` InternalError          | `llm_auth`            |
//! | `TurnInProgress`    | `-32603` InternalError          | `turn_in_progress`    |
//! | `AppsFile`          | `-32603` InternalError          | `apps_file_error`     |
//! | `SessionNotFound`   | `-32002` ResourceNotFound       | `session_not_found`   |
//! | `EmptyPrompt`       | `-32602` InvalidParams          | `empty_prompt`        |
//! | `Unauthenticated`   | `-32000` AuthRequired           | *(the detail string)* |
//!
//! `Unauthenticated`'s `detail` is one of `unauthenticated` (a session method
//! was called before `authenticate`), `invalid_token`, `missing_token`,
//! `unknown_auth_method` or `already_authenticated` (failed `authenticate`).
//! `rate_limited` carries `data.retryAfterMs` when the provider sent a
//! `Retry-After` header, `llm_error` carries `data.status` when the provider
//! answered with an HTTP status, and `apps_file_error` carries `data.message`.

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
    /// `session/*` referenced an unknown session: wrong app, expired (TTL),
    /// or never existed.
    #[error("session not found: {0}")]
    SessionNotFound(String),
    /// The prompt carried no usable text content.
    #[error("prompt contains no text content")]
    EmptyPrompt,
    /// A prompt turn is already in flight for this session.
    #[error("a turn is already in progress for this session")]
    TurnInProgress,
    /// The connection must `authenticate` before it may use sessions (or the
    /// `authenticate` attempt failed). `detail` is the stable `data.reason`.
    #[error("authentication required ({detail})")]
    Unauthenticated { detail: &'static str },
    /// The apps file could not be loaded or failed validation.
    #[error("apps file error: {0}")]
    AppsFile(String),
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
            Self::Unauthenticated { detail } => detail,
            Self::AppsFile(_) => "apps_file_error",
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
            | Self::AppsFile(_) => ErrorCode::INTERNAL_ERROR,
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
                status: Some(status), ..
            } => {
                data["status"] = json!(status);
            }
            AgentError::AppsFile(message) => {
                data["message"] = json!(message);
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
            detail: "invalid_token",
        }
        .into();
        assert_eq!(err.code.value(), -32000);
        assert_eq!(
            err.data.as_ref().unwrap()["reason"],
            json!("invalid_token")
        );
    }

    #[test]
    fn apps_file_error_carries_message() {
        let err: AcpError = AgentError::AppsFile("boom".into()).into();
        assert_eq!(err.code.value(), -32603);
        assert_eq!(
            err.data.as_ref().unwrap()["reason"],
            json!("apps_file_error")
        );
        assert_eq!(err.data.as_ref().unwrap()["message"], json!("boom"));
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
        assert_eq!(busy.code.value(), -32603);
        assert_eq!(
            busy.data.as_ref().unwrap()["reason"],
            json!("turn_in_progress")
        );
    }
}