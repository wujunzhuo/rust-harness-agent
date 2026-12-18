//! Session registry errors.

use super::store::StoreError;

/// Errors returned by [`crate::session::SessionRegistry`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SessionError {
    #[error("session not found: {0}")]
    NotFound(String),
    #[error("a prompt turn is already in progress for this session")]
    TurnInProgress,
    #[error("session is already in use by another connection")]
    SessionInUse,
    #[error("session storage error: {0}")]
    Storage(String),
}

impl From<StoreError> for SessionError {
    fn from(err: StoreError) -> Self {
        match err {
            StoreError::NotFound(id) => Self::NotFound(id),
            other => Self::Storage(other.to_string()),
        }
    }
}

/// Failure reported by a [`crate::session::SessionCloseHook`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SessionCloseError {
    #[error("{0}")]
    Failed(String),
}
