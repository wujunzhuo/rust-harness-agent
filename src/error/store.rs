//! Session store errors.

/// Failures from a [`crate::store::SessionStore`] backend.
#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    #[error("cannot open session database: {0}")]
    Open(String),
    #[error("database error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid stored value: {0}")]
    Decode(String),
    #[error("session not found: {0}")]
    NotFound(String),
    #[error("storage channel closed")]
    Channel,
    #[error("version conflict: expected {expected}, found {found}")]
    Conflict { expected: u64, found: u64 },
    #[error("HTTP store error: {0}")]
    Http(String),
}
