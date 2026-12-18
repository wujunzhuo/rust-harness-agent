//! Access-token issuance and verification errors.

/// Failures while issuing or verifying an access token.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AuthError {
    /// The configured secret is too short or otherwise unusable.
    #[error("jwt secret must be at least 32 bytes")]
    WeakSecret,
    /// Signing failed.
    #[error("failed to sign access token")]
    Sign,
    /// The token is malformed or carries an unsupported algorithm.
    #[error("malformed access token")]
    Malformed,
    /// Signature mismatch.
    #[error("invalid access token signature")]
    InvalidSignature,
    /// `exp` is in the past.
    #[error("access token expired")]
    Expired,
    /// A required claim is empty.
    #[error("access token is missing a required claim")]
    MissingClaim,
    /// The configured verification key could not be parsed.
    #[error("invalid token verification key")]
    InvalidKey,
}
