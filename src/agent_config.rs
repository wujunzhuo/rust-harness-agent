//! Agent lookup and validation.
//!
//! `load_by_id` resolves a profile through [`AgentProfileResolver`] and builds a
//! [`LoadedAgent`] with server-enforced limits. Validation applies to the
//! resolved profile only.

use crate::agent_profile::{AgentProfile, AgentProfileResolver};
use crate::auth::AuthContext;
use crate::config::{AgentConfig, DEFAULT_SYSTEM_PROMPT, ServerLimits};
use crate::context::ContextConfig;
use crate::model_limits::ModelLimits;
use serde::Deserialize;

/// A validated agent, ready to serve.
#[derive(Debug, Clone)]
pub struct LoadedAgent {
    /// Agent identifier (unique, stable; scopes sessions with the subject).
    pub agent_id: String,
    /// Runtime configuration for this agent. When the profile does not
    /// override `model_window`, `context.model_window` holds the
    /// [`ModelLimits`] default for the model.
    pub config: AgentConfig,
    /// Whether this agent's sessions use the persistent store instead of the
    /// ephemeral in-memory store.
    pub persistent_session: bool,
}

/// Optional per-agent overrides for context/compression tuning.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct ContextOverrides {
    pub model_window: Option<usize>,
    pub max_output_tokens: Option<usize>,
    pub safety_margin_tokens: Option<usize>,
    pub token_budget: Option<usize>,
    pub max_turns: Option<usize>,
    pub compress_at_ratio: Option<f64>,
    pub compress_at_tokens: Option<usize>,
    pub summary_target_ratio: Option<f64>,
    pub summary_max_tokens: Option<usize>,
}

fn parse_overrides(raw: Option<&str>) -> Result<ContextOverrides, ProfileError> {
    let Some(raw) = raw.filter(|text| !text.trim().is_empty()) else {
        return Ok(ContextOverrides::default());
    };
    serde_json::from_str(raw).map_err(|err| ProfileError::Invalid {
        agent: String::new(),
        message: format!("invalid context_config_json: {err}"),
    })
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

/// Validate and build one agent. Failures are scoped to this single profile.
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
    let overrides = parse_overrides(row.context_config_json.as_deref())?;
    let (default_window, default_output) = model_limits.limits(llm_model.as_deref());
    let model_window = overrides.model_window.unwrap_or(default_window);
    let max_output_tokens = overrides.max_output_tokens.unwrap_or(default_output);
    let safety = overrides.safety_margin_tokens.unwrap_or(limits.safety_margin_tokens);
    let max_turns = overrides.max_turns.unwrap_or(limits.max_turns).clamp(1, 1_000);
    let compress_at_ratio = overrides
        .compress_at_ratio
        .unwrap_or(limits.compress_at_ratio)
        .clamp(0.01, 1.0);
    let summary_target_ratio = overrides
        .summary_target_ratio
        .unwrap_or(limits.summary_target_ratio)
        .clamp(0.01, 1.0);
    let reserved = max_output_tokens.saturating_add(safety);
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
            safety_margin_tokens: safety,
            token_budget: overrides.token_budget.or(limits.token_budget),
            max_turns,
            compress_at_ratio,
            compress_at_tokens: overrides.compress_at_tokens.or(limits.compress_at_tokens),
            summary_target_ratio,
            summary_max_tokens: overrides.summary_max_tokens.unwrap_or(limits.summary_max_tokens),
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
        config,
        persistent_session: row.persistent_session,
    })
}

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
            llm_base_url: "http://127.0.0.1:9/v1".into(),
            llm_model: Some("m".into()),
            llm_api_key: "provider-key".into(),
            system_prompt: None,
            persistent_session: true,
            context_config_json: None,
        }
    }

    #[tokio::test]
    async fn profile_overrides_are_merged_into_context_config() {
        let mut row = profile();
        row.context_config_json = Some(
            r#"{"max_turns":8,"compress_at_ratio":0.5,"summary_target_ratio":0.4}"#.into(),
        );
        let resolver = ConfiguredProfile::new(row);
        let loaded = load_by_id(
            &resolver,
            &ServerLimits::default(),
            &DefaultModelLimits,
            &AuthContext {
                agent_id: "agent".into(),
                subject_id: "user".into(),
                model: None,
                llm_base_url: None,
            },
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(loaded.config.context.max_turns, 8);
        assert_eq!(loaded.config.context.compress_at_ratio, 0.5);
        assert_eq!(loaded.config.context.summary_target_ratio, 0.4);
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
