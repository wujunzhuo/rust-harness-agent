//! Error responses shared by the engine's HTTP endpoints.
//!
//! Reasons are stable snake_case discriminators sharing their vocabulary with
//! [`super::AgentError`] where a failure crosses both layers; auth and request
//! validation reasons are HTTP-only. Internal error text is logged server-side
//! and never exposed in the response body.

use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::json;

use super::{ProfileError, SessionError, ToolError};

/// Return `{ "error": reason }` with an explicit HTTP status.
pub fn error(status: StatusCode, reason: &'static str) -> Response {
    (status, Json(json!({ "error": reason }))).into_response()
}

/// An agent profile could not be loaded or validated. This is a server-side
/// configuration/storage problem, never a bad request from the caller.
pub fn agent_error(err: &ProfileError, context: &'static str) -> Response {
    tracing::error!(err = %err, context, "agent lookup failed");
    error(StatusCode::INTERNAL_SERVER_ERROR, "agent_profile_error")
}

/// Map a session failure to the matching HTTP status and stable reason.
///
/// A missing session is a 404, a concurrent turn or a session claimed by
/// another client is a 409, and a storage failure is a 500.
pub fn session_error(err: &SessionError) -> Response {
    match err {
        SessionError::NotFound(_) => error(StatusCode::NOT_FOUND, "session_not_found"),
        SessionError::TurnInProgress => error(StatusCode::CONFLICT, "turn_in_progress"),
        SessionError::SessionInUse => error(StatusCode::CONFLICT, "session_in_use"),
        SessionError::Storage(message) => {
            tracing::error!(err = %message, "session storage error");
            error(StatusCode::INTERNAL_SERVER_ERROR, "storage_error")
        }
    }
}

/// A tool set could not be assembled for the agent.
pub fn tools_error(err: &ToolError) -> Response {
    tracing::error!(err = %err, "tool binding failed");
    error(StatusCode::INTERNAL_SERVER_ERROR, "tools_error")
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn status_and_reason(response: Response) -> (StatusCode, String) {
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), 1024)
            .await
            .unwrap();
        let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        (status, value["error"].as_str().unwrap().to_string())
    }

    #[tokio::test]
    async fn session_errors_have_precise_statuses() {
        let (status, reason) =
            status_and_reason(session_error(&SessionError::NotFound("s".into()))).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(reason, "session_not_found");

        let (status, reason) =
            status_and_reason(session_error(&SessionError::TurnInProgress)).await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(reason, "turn_in_progress");

        let (status, reason) = status_and_reason(session_error(&SessionError::SessionInUse)).await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(reason, "session_in_use");

        let (status, reason) =
            status_and_reason(session_error(&SessionError::Storage("x".into()))).await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(reason, "storage_error");
    }

    #[tokio::test]
    async fn internal_error_text_is_not_exposed() {
        let (status, reason) = status_and_reason(agent_error(
            &ProfileError::Storage("secret path: /etc/passwd".into()),
            "test",
        ))
        .await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(reason, "agent_profile_error");
    }
}
