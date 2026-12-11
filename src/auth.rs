//! HS256 JWTs for the `access_token` used by ACP connections.
//!
//! The Rust service never knows what a `subject` is: it is an opaque identity
//! chosen by the tenant's own server (the Python demo) and carried in the JWT's
//! standard `sub` claim. Rust only signs, verifies and uses it as a namespace
//! key. The signing secret is persistent (from `config.yaml`), so a restart
//! does not invalidate issued access tokens.

use std::fmt;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use jsonwebtoken::{
    Algorithm, DecodingKey, EncodingKey, Header, TokenData, Validation, decode, encode,
};
use serde::{Deserialize, Serialize};

/// Minimum length of the configured signing secret. Short secrets make an
/// offline brute force of the HMAC key practical.
pub const MIN_SECRET_LEN: usize = 32;

/// Secret used by in-memory/test `ServerCtx` instances. Production loads a
/// persistent secret from `config.yaml` via [`crate::config::ServerConfig`].
pub const DEV_JWT_SECRET: &str = "harness-agent-dev-only-jwt-secret-0123456789";

/// Claims carried by an access token. `sub` is the opaque tenant-side subject;
/// `app_id` selects the app configuration. Both are validated on verification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AccessTokenClaims {
    pub sub: String,
    pub app_id: String,
    pub iat: i64,
    pub exp: i64,
}

/// A freshly issued access token and its expiry (Unix seconds).
#[derive(Debug, Clone)]
pub struct IssuedAccessToken {
    pub access_token: String,
    pub expires_at: i64,
}

/// Failures while issuing or verifying an access token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuthError {
    /// The configured secret is too short or otherwise unusable.
    WeakSecret,
    /// Signing failed.
    Sign,
    /// The token is malformed or carries an unsupported algorithm.
    Malformed,
    /// Signature mismatch.
    InvalidSignature,
    /// `exp` is in the past.
    Expired,
    /// A required claim is empty.
    MissingClaim,
}

impl fmt::Display for AuthError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::WeakSecret => "jwt secret must be at least 32 bytes",
            Self::Sign => "failed to sign access token",
            Self::Malformed => "malformed access token",
            Self::InvalidSignature => "invalid access token signature",
            Self::Expired => "access token expired",
            Self::MissingClaim => "access token is missing a required claim",
        };
        f.write_str(text)
    }
}

impl std::error::Error for AuthError {}

/// Validate the configured secret once at startup so a bad deployment fails
/// fast instead of handing out tokens that no connection can verify.
pub fn validate_secret(secret: &str) -> Result<(), AuthError> {
    if secret.len() < MIN_SECRET_LEN {
        Err(AuthError::WeakSecret)
    } else {
        Ok(())
    }
}

fn now_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64
}

fn encoding_key(secret: &str) -> Result<EncodingKey, AuthError> {
    validate_secret(secret)?;
    EncodingKey::from_secret(secret.as_bytes()).map_err(|_| AuthError::WeakSecret)
}

fn decoding_key(secret: &str) -> Result<DecodingKey, AuthError> {
    validate_secret(secret)?;
    DecodingKey::from_secret(secret.as_bytes()).map_err(|_| AuthError::WeakSecret)
}

/// Issue a long-lived (default one week) access token for `(app_id, subject)`.
pub fn issue_access_token(
    secret: &str,
    ttl: Duration,
    app_id: &str,
    subject: &str,
) -> Result<IssuedAccessToken, AuthError> {
    let key = encoding_key(secret)?;
    if app_id.is_empty() || subject.is_empty() {
        return Err(AuthError::MissingClaim);
    }
    let iat = now_secs();
    let exp = iat.saturating_add(ttl.as_secs().min(i64::MAX as u64) as i64);
    let claims = AccessTokenClaims {
        sub: subject.to_string(),
        app_id: app_id.to_string(),
        iat,
        exp,
    };
    let access_token =
        encode(&Header::new(Algorithm::HS256), &claims, &key).map_err(|_| AuthError::Sign)?;
    Ok(IssuedAccessToken {
        access_token,
        expires_at: exp,
    })
}

fn verification(secret: &str) -> Result<(DecodingKey, Validation), AuthError> {
    let mut validation = Validation::new(Algorithm::HS256);
    validation.leeway = 0;
    validation.validate_aud = false;
    Ok((decoding_key(secret)?, validation))
}

fn map_decode_error(err: &jsonwebtoken::errors::Error) -> AuthError {
    use jsonwebtoken::errors::ErrorKind::*;
    match err.kind() {
        ExpiredSignature => AuthError::Expired,
        InvalidToken
        | InvalidAlgorithm
        | UnsupportedAlgorithm
        | MissingRequiredClaim(_)
        | InvalidClaimFormat(_) => AuthError::Malformed,
        InvalidSignature => AuthError::InvalidSignature,
        _ => AuthError::Malformed,
    }
}

/// Verify the signature and `exp` of an access token and return its claims.
pub fn verify_access_token(
    secret: &str,
    access_token: &str,
) -> Result<AccessTokenClaims, AuthError> {
    let (key, validation) = verification(secret)?;
    let TokenData { claims, .. }: TokenData<AccessTokenClaims> =
        decode(access_token, &key, &validation).map_err(|err| map_decode_error(&err))?;
    if claims.sub.is_empty() || claims.app_id.is_empty() {
        return Err(AuthError::MissingClaim);
    }
    Ok(claims)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SECRET: &str = "0123456789abcdef0123456789abcdef";

    #[test]
    fn issued_token_round_trips_and_expires() {
        let issued =
            issue_access_token(SECRET, Duration::from_secs(604_800), "app-1", "subject-1").unwrap();
        assert_eq!(issued.access_token.split('.').count(), 3);
        let claims = verify_access_token(SECRET, &issued.access_token).unwrap();
        assert_eq!(claims.sub, "subject-1");
        assert_eq!(claims.app_id, "app-1");
        assert_eq!(claims.exp, issued.expires_at);
        assert!(claims.exp > claims.iat);

        let mut bad = issued.access_token.clone();
        bad.replace_range(..1, "x");
        assert!(verify_access_token(SECRET, &bad).is_err());
        assert_eq!(
            verify_access_token(
                "another-32-byte-secret-abcdefghijklmn",
                &issued.access_token
            ),
            Err(AuthError::InvalidSignature)
        );
    }

    #[test]
    fn expired_and_malformed_tokens_are_rejected() {
        let now = now_secs();
        let claims = AccessTokenClaims {
            sub: "sub".into(),
            app_id: "app".into(),
            iat: now - 10,
            exp: now - 1,
        };
        let token = encode(
            &Header::new(Algorithm::HS256),
            &claims,
            &EncodingKey::from_secret(SECRET.as_bytes()).unwrap(),
        )
        .unwrap();
        assert_eq!(verify_access_token(SECRET, &token), Err(AuthError::Expired));
        assert_eq!(
            verify_access_token(SECRET, "not-a-jwt"),
            Err(AuthError::Malformed)
        );
        assert!(verify_access_token("short", "x.y.z").is_err());
    }
}
