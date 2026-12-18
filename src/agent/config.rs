//! Agent lookup and validation.
//!
//! `load_by_id` resolves a profile through [`AgentProfileResolver`] and builds a
//! [`LoadedAgent`] with server-enforced limits. Validation applies to the
//! resolved profile only.

use std::time::Duration;

use crate::agent::profile::{AgentProfile, AgentProfileResolver};
use crate::auth::AuthContext;
use crate::context::{ContextOverrides, ContextPolicy};
use crate::error::ProfileError;
use crate::policy::ServerPolicy;
use crate::policy::model_limits::ModelLimits;

/// Built-in system prompt for agents that do not set one.
pub const DEFAULT_SYSTEM_PROMPT: &str = "You are a general-purpose agent running on a server. Use the tools available to you when appropriate, and verify your work as you go. Workspaces provided by tools may be temporary. Be concise.";

/// Per-agent runtime configuration built from an [`AgentProfile`] plus
/// server-wide [`ServerPolicy`].
#[derive(Debug, Clone)]
pub struct AgentConfig {
    /// Base URL of the upstream LLM API (protocol modules append their own
    /// endpoint path, e.g. `/chat/completions`).
    pub llm_base_url: String,
    /// Bearer token for the LLM API. Empty is allowed; calls then fail with
    /// an authentication error from the provider.
    pub llm_api_key: String,
    /// Model name passed to the provider. `None` omits the field so the
    /// provider can select its own model.
    pub llm_model: Option<String>,
    /// Overall deadline for one streaming LLM request.
    pub llm_timeout: Duration,
    /// Per-tool-call deadline: a call exceeding it (including time spent
    /// waiting for a concurrency slot) is killed and its error fed back.
    pub tool_timeout: Duration,
    /// Absolute deadline for the whole turn, from prompt assembly to the final
    /// answer. Every phase is capped by it.
    pub turn_timeout: Duration,
    /// Context window policy: exact token budget, compression thresholds
    /// and summary checkpointing.
    pub context: ContextPolicy,
    /// System prompt prepended to every LLM request (not stored in sessions).
    pub system_prompt: String,
    /// Upper bound on LLM round-trips inside one user turn (tool loop budget).
    pub max_tool_iterations: usize,
    /// Maximum number of tool calls executing concurrently for this agent.
    pub max_concurrent_tool_calls: usize,
}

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
    policy: &ServerPolicy,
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
    Ok(Some(from_row(row, policy, model_limits)?))
}

/// Validate and build one agent. Failures are scoped to this single profile.
fn from_row(
    row: AgentProfile,
    policy: &ServerPolicy,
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
    let context =
        ContextPolicy::resolve(&policy.context, overrides, default_window, default_output);
    let reserved = context
        .max_output_tokens
        .saturating_add(context.safety_margin_tokens);
    if reserved >= context.model_window {
        return Err(ProfileError::Invalid {
            agent,
            message: format!(
                "model context window ({}) must exceed \
                 max output tokens + safety margin ({reserved})",
                context.model_window
            ),
        });
    }
    let config = AgentConfig {
        llm_base_url: row.llm_base_url,
        llm_api_key: row.llm_api_key,
        llm_model,
        llm_timeout: policy.runtime.llm_timeout,
        tool_timeout: policy.runtime.tool_timeout,
        turn_timeout: policy.runtime.turn_timeout,
        context,
        system_prompt: row
            .system_prompt
            .filter(|text| !text.is_empty())
            .unwrap_or_else(|| DEFAULT_SYSTEM_PROMPT.to_string()),
        max_tool_iterations: policy.runtime.max_tool_iterations,
        max_concurrent_tool_calls: policy.runtime.max_concurrent_tool_calls,
    };
    Ok(LoadedAgent {
        agent_id: agent,
        config,
        persistent_session: row.persistent_session,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::profile::ConfiguredProfile;
    use crate::policy::model_limits::DefaultModelLimits;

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
        row.context_config_json =
            Some(r#"{"max_turns":8,"compress_at_ratio":0.5,"summary_target_ratio":0.4}"#.into());
        let resolver = ConfiguredProfile::new(row);
        let loaded = load_by_id(
            &resolver,
            &ServerPolicy::default(),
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
            &ServerPolicy::default(),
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
    async fn policy_and_model_limits_are_applied() {
        struct FixedModelLimits;

        impl crate::policy::model_limits::ModelLimits for FixedModelLimits {
            fn limits(&self, _model: Option<&str>) -> (usize, usize) {
                (1_000_000, 64_000)
            }
        }

        let policy = ServerPolicy {
            runtime: crate::policy::RuntimeLimits {
                max_tool_iterations: 7,
                ..crate::policy::RuntimeLimits::default()
            },
            ..ServerPolicy::default()
        };
        let resolver = ConfiguredProfile::new(profile());
        let loaded = load_by_id(&resolver, &policy, &FixedModelLimits, &auth("agent"))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(loaded.config.context.model_window, 1_000_000);
        assert_eq!(loaded.config.context.max_output_tokens, 64_000);
        assert_eq!(loaded.config.max_tool_iterations, 7);
    }

    #[tokio::test]
    async fn an_invalid_profile_is_rejected() {
        let mut row = profile();
        row.llm_base_url = String::new();
        let resolver = ConfiguredProfile::new(row);
        let err = load_by_id(
            &resolver,
            &ServerPolicy::default(),
            &DefaultModelLimits,
            &auth("agent"),
        )
        .await
        .unwrap_err();
        assert!(matches!(err, ProfileError::Invalid { .. }));
    }
}
