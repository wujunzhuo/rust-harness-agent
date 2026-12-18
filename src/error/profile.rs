//! Agent profile lookup and validation errors.

/// What went wrong looking up and validating one agent profile.
#[derive(Debug, thiserror::Error)]
pub enum ProfileError {
    #[error("cannot load agent record from storage: {0}")]
    Storage(String),
    #[error("agent '{agent}': API key must be present and non-empty")]
    BadApiKey { agent: String },
    #[error("agent '{agent}': {message}")]
    Invalid { agent: String, message: String },
}
