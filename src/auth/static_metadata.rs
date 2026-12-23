//! Static shared token plus trusted metadata subject for internal deployments.
//!
//! A trusted forwarding service authenticates with a configured static token
//! and supplies the end-user subject in a fixed metadata key. The subject is
//! never read from untrusted request payloads.

use std::collections::HashMap;
use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;

use crate::auth::{AccessTokenClaims, TokenVerifier};
use crate::error::AuthError;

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
mod tests {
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
