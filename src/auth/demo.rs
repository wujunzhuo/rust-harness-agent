//! HMAC access tokens for the standalone demo only.
//!
//! Compiled only with the `demo` feature, so it can be excluded from a build
//! does not compile any signing key or HMAC code at all.

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use jsonwebtoken::{
    Algorithm, DecodingKey, EncodingKey, Header, TokenData, Validation, decode, encode,
};

use super::{
    AccessTokenClaims, AuthError, IssuedAccessToken, TokenVerifier, map_decode_error,
    validate_secret,
};

/// Secret used by the standalone demo's in-memory `ServerCtx`.
pub const DEV_JWT_SECRET: &str = "harness-agent-dev-only-jwt-secret-0123456789";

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

/// Issue a long-lived access token for `(agent_id, subject)`.
/// Only compiled for the standalone demo; other tokens come from the configured
/// configured issuer.
pub fn issue_access_token(
    secret: &str,
    ttl: Duration,
    agent_id: &str,
    subject: &str,
) -> Result<IssuedAccessToken, AuthError> {
    let key = encoding_key(secret)?;
    if agent_id.is_empty() || subject.is_empty() {
        return Err(AuthError::MissingClaim);
    }
    let iat = now_secs();
    let exp = iat.saturating_add(ttl.as_secs().min(i64::MAX as u64) as i64);
    let claims = AccessTokenClaims {
        sub: subject.to_string(),
        agent_id: agent_id.to_string(),
        iat,
        exp,
        model: None,
        llm_base_url: None,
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

/// Verify an HMAC access token issued by the standalone demo.
pub fn verify_access_token(
    secret: &str,
    access_token: &str,
) -> Result<AccessTokenClaims, AuthError> {
    let (key, validation) = verification(secret)?;
    let TokenData { claims, .. }: TokenData<AccessTokenClaims> =
        decode(access_token, &key, &validation).map_err(|err| map_decode_error(&err))?;
    if claims.sub.is_empty() || claims.agent_id.is_empty() {
        return Err(AuthError::MissingClaim);
    }
    Ok(claims)
}

/// HS256 verifier for the standalone demo and tests.
///
/// This is the only verifier that can also issue tokens. Other setups should
/// use [`AsymmetricVerifier`] so the agent never holds a signing key.
#[derive(Clone)]
pub struct HmacVerifier {
    secret: String,
}

impl HmacVerifier {
    pub fn new(secret: impl Into<String>) -> Self {
        Self {
            secret: secret.into(),
        }
    }

    /// Issue a token, for the demo's `POST /api/access_token` only.
    pub fn issue(
        &self,
        ttl: Duration,
        agent_id: &str,
        subject: &str,
    ) -> Result<IssuedAccessToken, AuthError> {
        issue_access_token(&self.secret, ttl, agent_id, subject)
    }
}

impl TokenVerifier for HmacVerifier {
    fn verify(&self, access_token: &str) -> Result<AccessTokenClaims, AuthError> {
        verify_access_token(&self.secret, access_token)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    const SECRET: &str = "0123456789abcdef0123456789abcdef";

    #[test]
    fn issued_token_round_trips_and_expires() {
        let issued =
            issue_access_token(SECRET, Duration::from_secs(604_800), "agent-1", "subject-1")
                .unwrap();
        assert_eq!(issued.access_token.split('.').count(), 3);
        let claims = verify_access_token(SECRET, &issued.access_token).unwrap();
        assert_eq!(claims.sub, "subject-1");
        assert_eq!(claims.agent_id, "agent-1");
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
            agent_id: "agent".into(),
            iat: now - 10,
            exp: now - 1,
            model: None,
            llm_base_url: None,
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
