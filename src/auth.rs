//! Access tokens used by ACP and REST connections.
//!
//! The Rust service never knows what a `subject` is: it is an opaque identity
//! chosen by the tenant's own server and carried in the JWT's standard `sub`
//! claim. Rust only verifies the token and uses `sub` / `app_id` as namespace
//! keys. Production uses [`AsymmetricVerifier`] with the tenant's public key,
//! so the agent holds no signing key; [`HmacVerifier`] and the free functions
//! below exist for the standalone demo and tests.

use std::fmt;
#[cfg(any(feature = "demo", test))]
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use jsonwebtoken::{Algorithm, DecodingKey, TokenData, Validation, decode};
#[cfg(any(feature = "demo", test))]
use jsonwebtoken::{EncodingKey, Header, encode};
use serde::{Deserialize, Serialize};

/// Minimum length of the configured signing secret. Short secrets make an
/// offline brute force of the HMAC key practical.
pub const MIN_SECRET_LEN: usize = 32;

/// Secret used by the standalone demo's in-memory `ServerCtx`.
#[cfg(feature = "demo")]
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
    /// The configured verification key could not be parsed.
    InvalidKey,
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
            Self::InvalidKey => "invalid token verification key",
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

#[cfg(any(feature = "demo", test))]
fn now_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64
}

#[cfg(feature = "demo")]
fn encoding_key(secret: &str) -> Result<EncodingKey, AuthError> {
    validate_secret(secret)?;
    EncodingKey::from_secret(secret.as_bytes()).map_err(|_| AuthError::WeakSecret)
}

#[cfg(feature = "demo")]
fn decoding_key(secret: &str) -> Result<DecodingKey, AuthError> {
    validate_secret(secret)?;
    DecodingKey::from_secret(secret.as_bytes()).map_err(|_| AuthError::WeakSecret)
}

/// Issue a long-lived access token for `(app_id, subject)`.
/// Only compiled for the standalone demo; production tokens come from the
/// tenant service.
#[cfg(feature = "demo")]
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

#[cfg(feature = "demo")]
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

/// Verify an HMAC access token issued by the standalone demo.
#[cfg(feature = "demo")]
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

/// Verifies the `access_token` presented on ACP and REST connections.
///
/// The agent never decides who a tenant's users are: it only verifies the
/// token and uses `app_id` / `sub` as namespace keys. Production deployments
/// use [`AsymmetricVerifier`] with the tenant service's public key; the
/// standalone demo and tests use [`HmacVerifier`].
pub trait TokenVerifier: Send + Sync {
    fn verify(&self, access_token: &str) -> Result<AccessTokenClaims, AuthError>;
}

/// HS256 verifier for the standalone demo and tests.
///
/// This is the only verifier that can also issue tokens. Production should
/// use [`AsymmetricVerifier`] so the agent never holds a signing key.
#[cfg(feature = "demo")]
#[derive(Clone)]
pub struct HmacVerifier {
    secret: String,
}

#[cfg(feature = "demo")]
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
        app_id: &str,
        subject: &str,
    ) -> Result<IssuedAccessToken, AuthError> {
        issue_access_token(&self.secret, ttl, app_id, subject)
    }
}

#[cfg(feature = "demo")]
impl TokenVerifier for HmacVerifier {
    fn verify(&self, access_token: &str) -> Result<AccessTokenClaims, AuthError> {
        verify_access_token(&self.secret, access_token)
    }
}

/// Public-key verifier for tokens issued by the tenant's own service.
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
    /// Verify RS256 tokens signed by the tenant service's private key.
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

impl TokenVerifier for AsymmetricVerifier {
    fn verify(&self, access_token: &str) -> Result<AccessTokenClaims, AuthError> {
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
        if claims.sub.is_empty() || claims.app_id.is_empty() {
            return Err(AuthError::MissingClaim);
        }
        Ok(claims)
    }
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

    // A fixed test keypair. It is never used to issue tokens in production:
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

    #[test]
    fn asymmetric_verifier_checks_signature_issuer_and_audience() {
        let verifier = AsymmetricVerifier::rs256(TEST_PUBLIC_PEM)
            .unwrap()
            .with_issuer("internal-service")
            .with_audience("harness-agent");
        let claims = ClaimsWithAudience {
            base: AccessTokenClaims {
                sub: "subject-1".into(),
                app_id: "app-1".into(),
                iat: now_secs(),
                exp: now_secs() + 600,
            },
            iss: "internal-service",
            aud: "harness-agent",
        };
        let token = signed_rs256(&claims);
        let verified = verifier.verify(&token).unwrap();
        assert_eq!(verified.sub, "subject-1");
        assert_eq!(verified.app_id, "app-1");

        // A token signed with the demo's HMAC secret is not accepted here:
        // the public-key verifier only trusts the tenant service's key.
        let hs256 = encode(
            &Header::new(Algorithm::HS256),
            &claims,
            &EncodingKey::from_secret(SECRET.as_bytes()).unwrap(),
        )
        .unwrap();
        assert!(verifier.verify(&hs256).is_err());

        let wrong_audience = ClaimsWithAudience {
            aud: "other-agent",
            ..claims.clone()
        };
        assert!(verifier.verify(&signed_rs256(&wrong_audience)).is_err());
        let wrong_issuer = ClaimsWithAudience {
            iss: "other-service",
            ..wrong_audience
        };
        assert!(verifier.verify(&signed_rs256(&wrong_issuer)).is_err());
    }

    #[test]
    fn asymmetric_verifier_rejects_an_invalid_key() {
        assert!(matches!(
            AsymmetricVerifier::rs256(b"not a pem"),
            Err(AuthError::InvalidKey)
        ));
    }
}
