//! Tenant agent lookup. Production deployments resolve agents through their own
//! service via [`AgentProfileResolver`]; the standalone demo reads a local SQLite table
//! through [`AgentProfileStore`].
//!
//! Validated agents carry the LLM endpoint/model/credentials, system prompt and
//! context window. Budgets and limits come from [`ServerLimits`] and are not
//! customer configurable. Each request reads only the agent it needs: by API key
//! when the demo exchanges a tenant secret for a JWT, by id for JWT-authenticated
//! AG-UI and REST requests. Validation is per row — one broken agent cannot block
//! any other tenant.

use crate::agent_profile::{AgentProfile, AgentProfileResolver};
use crate::auth::AuthContext;
use crate::config::{AgentConfig, DEFAULT_SYSTEM_PROMPT, ServerLimits};
use crate::context::ContextConfig;
use crate::model_limits::ModelLimits;

/// A validated agent, ready to serve.
#[derive(Debug, Clone)]
pub struct LoadedAgent {
    /// Agent identifier (unique, stable; scopes sessions with the subject).
    pub agent_id: String,
    /// Shared secret accepted only by `POST /api/access_token`; it is never
    /// sent to browsers or included in a JWT.
    pub api_key: String,
    /// Runtime configuration for this agent. When the agent row has no stored
    /// window, `context.model_window` is a temporary default and the caller
    /// should discover the real value from the provider.
    pub config: AgentConfig,
    /// Whether this agent's sessions should outlive the connection.
    pub persistent_session: bool,
}

/// Read the agent named by a verified access token.
///
/// `Ok(None)` means the agent was removed after the token was issued.
pub async fn load_by_id(
    store: &dyn AgentProfileResolver,
    limits: &ServerLimits,
    model_limits: &dyn ModelLimits,
    auth: &AuthContext,
) -> Result<Option<LoadedAgent>, ProfileError> {
    let Some(row) = store
        .profile_by_id(auth)
        .await
        .map_err(|err| ProfileError::Storage(err.to_string()))?
    else {
        return Ok(None);
    };
    Ok(Some(from_row(row, limits, model_limits)?))
}

/// Validate and build one agent. Failures are scoped to this single row.
fn from_row(
    row: AgentProfile,
    limits: &ServerLimits,
    model_limits: &dyn ModelLimits,
) -> Result<LoadedAgent, ProfileError> {
    let agent = row.agent_id;
    if agent.is_empty() {
        return Err(ProfileError::Invalid {
            agent,
            message: "id must not be empty".into(),
        });
    }
    if row.llm_base_url.trim().is_empty() {
        return Err(ProfileError::Invalid {
            agent,
            message: "llm_base_url must not be empty".into(),
        });
    }
    let llm_model = row.llm_model.filter(|model| !model.trim().is_empty());
    let (model_window, max_output_tokens) = model_limits.limits(llm_model.as_deref());
    let reserved = max_output_tokens.saturating_add(limits.safety_margin_tokens);
    if reserved >= model_window {
        return Err(ProfileError::Invalid {
            agent,
            message: format!(
                "model context window ({model_window}) must exceed \
                 max output tokens + safety margin ({reserved})"
            ),
        });
    }
    let config = AgentConfig {
        llm_base_url: row.llm_base_url,
        llm_api_key: row.llm_api_key,
        llm_model,
        llm_timeout: limits.llm_timeout,
        tool_timeout: limits.tool_timeout,
        turn_timeout: limits.turn_timeout,
        context: ContextConfig {
            model_window,
            max_output_tokens,
            safety_margin_tokens: limits.safety_margin_tokens,
            token_budget: limits.token_budget,
            max_turns: limits.max_turns,
            compress_at_ratio: limits.compress_at_ratio,
            compress_at_tokens: limits.compress_at_tokens,
            summary_target_ratio: limits.summary_target_ratio,
            summary_max_tokens: limits.summary_max_tokens,
            tokenizer: limits.tokenizer,
        },
        system_prompt: row
            .system_prompt
            .filter(|text| !text.is_empty())
            .unwrap_or_else(|| DEFAULT_SYSTEM_PROMPT.to_string()),
        max_tool_iterations: limits.max_tool_iterations,
        max_concurrent_tool_calls: limits.max_concurrent_tool_calls,
    };
    Ok(LoadedAgent {
        agent_id: agent,
        api_key: row.api_key,
        config,
        persistent_session: row.persistent_session,
    })
}

/// What went wrong looking up and validating one agent row.
#[derive(Debug, thiserror::Error)]
pub enum ProfileError {
    #[error("cannot load agent record from storage: {0}")]
    Storage(String),
    #[error("agent '{agent}': API key must be present and non-empty")]
    BadApiKey { agent: String },
    #[error("agent '{agent}': {message}")]
    Invalid { agent: String, message: String },
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent_profile::ConfiguredProfile;
    use crate::model_limits::DefaultModelLimits;

    fn auth(id: &str) -> AuthContext {
        AuthContext {
            agent_id: id.into(),
            subject_id: "subject-1".into(),
            model: None,
            llm_base_url: None,
        }
    }

    fn profile() -> AgentProfile {
        AgentProfile {
            agent_id: "agent".into(),
            api_key: "secret".into(),
            llm_base_url: "http://127.0.0.1:9/v1".into(),
            llm_model: Some("m".into()),
            llm_api_key: "provider-key".into(),
            system_prompt: None,
            persistent_session: true,
        }
    }

    #[tokio::test]
    async fn loads_the_single_configured_profile() {
        let resolver = ConfiguredProfile::new(profile());
        let loaded = load_by_id(
            &resolver,
            &ServerLimits::default(),
            &DefaultModelLimits,
            &auth("agent"),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(loaded.agent_id, "agent");
        assert_eq!(loaded.config.llm_base_url, "http://127.0.0.1:9/v1");
        assert_eq!(loaded.config.llm_model.as_deref(), Some("m"));
        assert!(loaded.persistent_session);
    }

    #[tokio::test]
    async fn an_invalid_profile_is_rejected() {
        let mut row = profile();
        row.llm_base_url = String::new();
        let resolver = ConfiguredProfile::new(row);
        let err = load_by_id(
            &resolver,
            &ServerLimits::default(),
            &DefaultModelLimits,
            &auth("agent"),
        )
        .await
        .unwrap_err();
        assert!(matches!(err, ProfileError::Invalid { .. }));
    }
}
