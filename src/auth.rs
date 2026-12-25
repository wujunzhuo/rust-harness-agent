//! Access token issuance and verification.
//!
//! The Rust service never knows what a `subject` is: it is an opaque identity
//! chosen by the token issuer and carried in the JWT's standard `sub`
//! claim. Rust only verifies the token and uses `sub` / `agent_id` as namespace
//! keys. [`AsymmetricVerifier`] verifies tokens with a public key,
//! so the agent holds no signing key. Token issuance is external; the
//! `web-demo` example implements HMAC issuance/verification on top of these
//! primitives.

use crate::error::AuthError;
use async_trait::async_trait;
use jsonwebtoken::Algorithm;
use jsonwebtoken::DecodingKey;
use jsonwebtoken::TokenData;
use jsonwebtoken::Validation;
use jsonwebtoken::decode;
use serde::Deserialize;
use serde::Serialize;
use std::collections::HashMap;
use std::time::SystemTime;
use std::time::UNIX_EPOCH;

/// Minimum length of the configured signing secret. Short secrets make an
/// offline brute force of the HMAC key practical.
pub const MIN_SECRET_LEN: usize = 32;

/// Claims carried by an access token. `sub` is the opaque end-user subject;
/// `agent_id` selects the agent configuration. Both are validated on verification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AccessTokenClaims {
    pub sub: String,
    pub agent_id: String,
    pub iat: i64,
    pub exp: i64,
    /// Optional provider model. `None` lets the LLM server choose.
    #[serde(default)]
    pub model: Option<String>,
    /// Optional LLM endpoint. `None` uses the configured default.
    #[serde(default)]
    pub llm_base_url: Option<String>,
}

/// Verified identity and per-request preferences passed to agent resolution,
/// tool factories and endpoint resolvers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthContext {
    pub agent_id: String,
    pub subject_id: String,
    pub model: Option<String>,
    pub llm_base_url: Option<String>,
}

impl AuthContext {
    /// Build the request context from a verified token.
    pub fn from_claims(claims: &AccessTokenClaims) -> Self {
        Self {
            agent_id: claims.agent_id.clone(),
            subject_id: claims.sub.clone(),
            model: claims.model.clone(),
            llm_base_url: claims.llm_base_url.clone(),
        }
    }
}

/// A freshly issued access token and its expiry (Unix seconds).
#[derive(Debug, Clone)]
pub struct IssuedAccessToken {
    pub access_token: String,
    pub expires_at: i64,
}

/// Validate the configured secret once at startup so a bad key fails
/// fast instead of handing out tokens that no client can verify.
pub fn validate_secret(secret: &str) -> Result<(), AuthError> {
    if secret.len() < MIN_SECRET_LEN {
        Err(AuthError::WeakSecret)
    } else {
        Ok(())
    }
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

/// Verifies the `access_token` presented on AG-UI and REST requests.
///
/// The engine never decides who the users are: it only verifies the
/// token and uses `agent_id` / `sub` as namespace keys. `metadata` carries
/// optional string key/value context supplied by the host (for example
/// trusted headers collected by the HTTP layer); implementations decide
/// whether and how it contributes to identity. Verification is async so
/// callers can resolve per-agent keys from a remote store.
#[async_trait]
pub trait TokenVerifier: Send + Sync {
    async fn verify(
        &self,
        access_token: &str,
        metadata: Option<&HashMap<String, String>>,
    ) -> Result<AccessTokenClaims, AuthError>;
}

/// Public-key verifier for tokens issued by a configured issuer.
///
/// The agent holds only the public key, so it can verify tokens but cannot
/// mint them. `iss` and `aud` are checked when configured; they prevent a
/// token issued for another environment from being replayed here.
pub struct AsymmetricVerifier {
    key: DecodingKey,
    algorithm: Algorithm,
    issuer: Option<String>,
    audience: Option<String>,
}

impl AsymmetricVerifier {
    /// Verify RS256 tokens signed by the matching private key.
    /// `public_key_pem` is a PEM-encoded RSA public key.
    pub fn rs256(public_key_pem: &[u8]) -> Result<Self, AuthError> {
        let key = DecodingKey::from_rsa_pem(public_key_pem).map_err(|_| AuthError::InvalidKey)?;
        Ok(Self {
            key,
            algorithm: Algorithm::RS256,
            issuer: None,
            audience: None,
        })
    }

    /// Verify EdDSA (Ed25519) tokens. `public_key_pem` is a PEM-encoded key.
    pub fn eddsa(public_key_pem: &[u8]) -> Result<Self, AuthError> {
        let key = DecodingKey::from_ed_pem(public_key_pem).map_err(|_| AuthError::InvalidKey)?;
        Ok(Self {
            key,
            algorithm: Algorithm::EdDSA,
            issuer: None,
            audience: None,
        })
    }

    /// Require an exact `iss` claim.
    pub fn with_issuer(mut self, issuer: impl Into<String>) -> Self {
        self.issuer = Some(issuer.into());
        self
    }

    /// Require an exact `aud` claim.
    pub fn with_audience(mut self, audience: impl Into<String>) -> Self {
        self.audience = Some(audience.into());
        self
    }
}

#[async_trait]
impl TokenVerifier for AsymmetricVerifier {
    async fn verify(
        &self,
        access_token: &str,
        _metadata: Option<&HashMap<String, String>>,
    ) -> Result<AccessTokenClaims, AuthError> {
        let mut validation = Validation::new(self.algorithm);
        validation.leeway = 0;
        validation.validate_aud = self.audience.is_some();
        if let Some(issuer) = &self.issuer {
            validation.set_issuer(std::slice::from_ref(issuer));
        }
        if let Some(audience) = &self.audience {
            validation.set_audience(std::slice::from_ref(audience));
        }
        let TokenData { claims, .. }: TokenData<AccessTokenClaims> =
            decode(access_token, &self.key, &validation).map_err(|err| map_decode_error(&err))?;
        if claims.sub.is_empty() || claims.agent_id.is_empty() {
            return Err(AuthError::MissingClaim);
        }
        Ok(claims)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jsonwebtoken::{EncodingKey, Header, encode};
    use std::time::{SystemTime, UNIX_EPOCH};

    const SECRET: &str = "0123456789abcdef0123456789abcdef";

    fn now_secs() -> i64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs() as i64
    }

    // A fixed test keypair, used only by the demo:
    // the agent holds only the public half.
    const TEST_PRIVATE_PEM: &[u8] = br#"-----BEGIN PRIVATE KEY-----
MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQCp2kCc87KX8gAv
41j9emQrNjx+Bb4h1YLOiP0Wz5BfrEfjUag++w9dfDcZzK7+Q6JRycx7tMPpnHkO
qgF99wYwyCY6QsknbQAPNb815Kx46WkRVxrVFYwZPILgyYdlozkUXyC1x/5no+yE
hf7cNftrhkWvCCQG1FAyawdrjcdCoueQpAEoSTU+L13PoDRu62A4uat8TET285PF
X3sLEPRd43IRpRenA59UrThuFR7LQFxc4JBBf1NQQdb+34VRXjTLOe7OXsfyab6n
2jF+pGc4HV8DAWAWErId77LwFHWQpasca5LVIm8Gfz4rNqoNaFvYDcaMfcBsNpmM
xNZDtoOxAgMBAAECggEAF1zob05L/f9xDCU6697GYXU729/BV9kM/Yi1O0qAotBJ
MRjdyg/xfJvl3lwbo+i8roBR6qAiJIN72UsEGoX8aYBWVcQy9APXsr/jVa/nE1iT
talkDPRCSYRbwjymLZJGeylcj/R651mSYmYl+LdKJm+ZLSqy/ed9QnobUq11P5J7
8QE0+t3pYwHULvRP3Z5+9FvZtpZ3EJ+RE9Jwx/nYZPiqejzXhEAfBvMRKOBE/d/C
jb1hpcMMbxNd0hVnIbuNvRH7c2K9OXwMBmrgHDR9D0LpH5d7FO0BGZFV7Ewjd/pk
E4O3DGAfVu/jsASm6DwAcu+cAQbxLNKmDW8MJx4s2QKBgQDss7oq9UDouFprU3CM
pz//JK9jWDcexqjUXbSo0VYGQKPLsVJWGD+KbqRfP1iNt1AVABKlob0FSWrkGypy
7HZmeMwA9DaFbQjiy2gkI3sSwsiyVBSnon1dCVCGv7NTLo6Z6b9zEt47w3DBOG1t
i/wxczWAbA6MVOKxx91tyf3CjQKBgQC3s0p6V3iUhAldo7eehiETU6ilIlwDhoj6
SvSnpN/3OKMwU11I5zlU+mwR/upK2AY/SHkFlaS8dzgL/s65VP84szER816ybxPi
R70Uqp5BBsopx4sb+jRzEUloqQPsGINZj3w2s9Ihe5BAmpHyO2TZBO00mc/aSXTZ
82sMO1lOtQKBgFYwu8GYvKIBPyuFnp4Y6LzHZvYN0URrol5yIK64S1LLhtlNIGYp
PjnyP/hO4Lf54DdFZ4TYeDPMoBefrL1cTWDS67YNNy0unuW2m51NLiuOsfX9l+fS
y0NteN0YQPwxH8v7ybLlU/b/G7fADFiveI2pHfo9Xq7K2iFSXdb0jmqhAoGBAI1h
cNW90nDDOg4WfbCE3JnqTiZhzl1sQqoX3DnWPAUiUv5Ter0sMETFwz0KazmVDyHP
Xk09AZ+HRdx9jI646wCxcPe2zdAYiz4hJlXshoXXeuoyyE6M/6b7y/q/8ePYbecU
9m2HchcQ6VG/ZMoAijo4f3N3WbBPzp4bqOyuFKrtAoGAYNpkagaV8evIHAL9i9wD
QsV4Y6UDNLLh97a+2X97AiYS+sdoSpq+C8JgMEIumt5sqSMlAe78b+BtZgzvk0oK
xJ8NMtdGWoTT/uFW0Yvk1/M6q7YQO8CWb9fPVvVa/2++7AdxFfElK0XldbDjAOWh
0zwYeCuB4Z4D7+Zml6oloGw=
-----END PRIVATE KEY-----"#;

    const TEST_PUBLIC_PEM: &[u8] = br#"-----BEGIN PUBLIC KEY-----
MIIBIjANBgkqhkiG9w0BAQEFAAOCAQ8AMIIBCgKCAQEAqdpAnPOyl/IAL+NY/Xpk
KzY8fgW+IdWCzoj9Fs+QX6xH41GoPvsPXXw3Gcyu/kOiUcnMe7TD6Zx5DqoBffcG
MMgmOkLJJ20ADzW/NeSseOlpEVca1RWMGTyC4MmHZaM5FF8gtcf+Z6PshIX+3DX7
a4ZFrwgkBtRQMmsHa43HQqLnkKQBKEk1Pi9dz6A0butgOLmrfExE9vOTxV97CxD0
XeNyEaUXpwOfVK04bhUey0BcXOCQQX9TUEHW/t+FUV40yznuzl7H8mm+p9oxfqRn
OB1fAwFgFhKyHe+y8BR1kKWrHGuS1SJvBn8+KzaqDWhb2A3GjH3AbDaZjMTWQ7aD
sQIDAQAB
-----END PUBLIC KEY-----"#;

    #[derive(Serialize, Clone)]
    struct ClaimsWithAudience {
        #[serde(flatten)]
        base: AccessTokenClaims,
        iss: &'static str,
        aud: &'static str,
    }

    fn signed_rs256<C: Serialize>(claims: &C) -> String {
        encode(
            &Header::new(Algorithm::RS256),
            claims,
            &EncodingKey::from_rsa_pem(TEST_PRIVATE_PEM).unwrap(),
        )
        .unwrap()
    }

    #[tokio::test]
    async fn asymmetric_verifier_checks_signature_issuer_and_audience() {
        let verifier = AsymmetricVerifier::rs256(TEST_PUBLIC_PEM)
            .unwrap()
            .with_issuer("internal-service")
            .with_audience("harness-agent");
        let claims = ClaimsWithAudience {
            base: AccessTokenClaims {
                sub: "subject-1".into(),
                agent_id: "agent-1".into(),
                iat: now_secs(),
                exp: now_secs() + 600,
                model: Some("default-model".into()),
                llm_base_url: None,
            },
            iss: "internal-service",
            aud: "harness-agent",
        };
        let token = signed_rs256(&claims);
        let verified = verifier.verify(&token, None).await.unwrap();
        assert_eq!(verified.sub, "subject-1");
        assert_eq!(verified.agent_id, "agent-1");

        // A token signed with the demo's HMAC secret is not accepted here:
        // the public-key verifier only trusts the configured key.
        let hs256 = encode(
            &Header::new(Algorithm::HS256),
            &claims,
            &EncodingKey::from_secret(SECRET.as_bytes()).unwrap(),
        )
        .unwrap();
        assert!(verifier.verify(&hs256, None).await.is_err());

        let wrong_audience = ClaimsWithAudience {
            aud: "other-agent",
            ..claims.clone()
        };
        assert!(
            verifier
                .verify(&signed_rs256(&wrong_audience), None)
                .await
                .is_err()
        );
        let wrong_issuer = ClaimsWithAudience {
            iss: "other-service",
            ..wrong_audience
        };
        assert!(
            verifier
                .verify(&signed_rs256(&wrong_issuer), None)
                .await
                .is_err()
        );
    }

    #[test]
    fn asymmetric_verifier_rejects_an_invalid_key() {
        assert!(matches!(
            AsymmetricVerifier::rs256(b"not a pem"),
            Err(AuthError::InvalidKey)
        ));
    }
}

/// Fixed metadata key for the on-behalf-of end-user subject.
pub const SUBJECT_METADATA_KEY: &str = "x-harness-on-behalf-of";

/// Maximum length of an accepted subject id.
pub const MAX_SUBJECT_CHARS: usize = 256;

/// Verifies a static shared token and derives `sub` from the trusted metadata.
pub struct StaticMetadataVerifier {
    auth_token: String,
    agent_id: String,
    subject_key: String,
}

impl StaticMetadataVerifier {
    pub fn new(auth_token: String, agent_id: String) -> Self {
        Self {
            auth_token,
            agent_id,
            subject_key: SUBJECT_METADATA_KEY.to_string(),
        }
    }

    /// Override the metadata key used to read the subject (defaults to
    /// [`SUBJECT_METADATA_KEY`]).
    pub fn with_subject_key(mut self, subject_key: impl Into<String>) -> Self {
        self.subject_key = subject_key.into();
        self
    }
}

#[async_trait]
impl TokenVerifier for StaticMetadataVerifier {
    async fn verify(
        &self,
        access_token: &str,
        metadata: Option<&HashMap<String, String>>,
    ) -> Result<AccessTokenClaims, AuthError> {
        if self.auth_token.is_empty() || self.agent_id.is_empty() {
            return Err(AuthError::InvalidKey);
        }
        if !constant_time_eq(self.auth_token.as_bytes(), access_token.as_bytes()) {
            return Err(AuthError::InvalidSignature);
        }
        let subject = metadata
            .and_then(|map| map.get(&self.subject_key))
            .map(|value| value.trim())
            .ok_or(AuthError::MissingClaim)?;
        if subject.is_empty()
            || subject.chars().count() > MAX_SUBJECT_CHARS
            || subject.chars().any(char::is_control)
        {
            return Err(AuthError::MissingClaim);
        }
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs() as i64;
        Ok(AccessTokenClaims {
            sub: subject.to_string(),
            agent_id: self.agent_id.clone(),
            iat: now,
            exp: now + 3600,
            model: None,
            llm_base_url: None,
        })
    }
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = a.len() ^ b.len();
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= (*x ^ *y) as usize;
    }
    diff == 0
}

#[cfg(test)]
mod static_metadata_tests {
    use super::*;

    fn metadata(subject: &str) -> HashMap<String, String> {
        HashMap::from([(SUBJECT_METADATA_KEY.to_string(), subject.to_string())])
    }

    #[tokio::test]
    async fn accepts_configured_token_with_trusted_subject() {
        let verifier = StaticMetadataVerifier::new("secret-token".into(), "agent-1".into());
        let claims = verifier
            .verify("secret-token", Some(&metadata("alice")))
            .await
            .unwrap();
        assert_eq!(claims.sub, "alice");
        assert_eq!(claims.agent_id, "agent-1");
        assert!(claims.exp > claims.iat);
    }

    #[tokio::test]
    async fn rejects_wrong_token_or_missing_metadata() {
        let verifier = StaticMetadataVerifier::new("secret-token".into(), "agent-1".into());
        assert_eq!(
            verifier
                .verify("other-token", Some(&metadata("alice")))
                .await
                .unwrap_err(),
            AuthError::InvalidSignature
        );
        assert_eq!(
            verifier.verify("secret-token", None).await.unwrap_err(),
            AuthError::MissingClaim
        );
        assert_eq!(
            verifier
                .verify("secret-token", Some(&HashMap::new()))
                .await
                .unwrap_err(),
            AuthError::MissingClaim
        );
    }

    #[tokio::test]
    async fn rejects_invalid_subjects() {
        let verifier = StaticMetadataVerifier::new("secret-token".into(), "agent-1".into());
        for subject in ["", "   ", "a\nb", &"x".repeat(MAX_SUBJECT_CHARS + 1)] {
            assert_eq!(
                verifier
                    .verify("secret-token", Some(&metadata(subject)))
                    .await
                    .unwrap_err(),
                AuthError::MissingClaim,
                "subject={subject:?}"
            );
        }
    }
}
