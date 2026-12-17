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

use crate::agent_profile::{AgentProfile, AgentProfileResolver, AgentProfileStore};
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

/// Read the agent presenting `api_key` at `POST /api/access_token`.
///
/// `Ok(None)` means the key is unknown. Only this row is read and validated;
/// unrelated agents cannot affect the result.
pub async fn load_by_api_key(
    store: &dyn AgentProfileStore,
    limits: &ServerLimits,
    model_limits: &dyn ModelLimits,
    api_key: &str,
) -> Result<Option<LoadedAgent>, ProfileError> {
    let Some(row) = store
        .profile_by_api_key(api_key)
        .await
        .map_err(|err| ProfileError::Storage(err.to_string()))?
    else {
        return Ok(None);
    };
    // The demo's API key is the tenant secret; an external resolver never
    // supplies one, so it is only required on this path.
    if row.api_key.is_empty() {
        return Err(ProfileError::BadApiKey {
            agent: row.agent_id,
        });
    }
    Ok(Some(from_row(row, limits, model_limits)?))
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

    fn auth(id: &str) -> AuthContext {
        AuthContext {
            agent_id: id.into(),
            subject_id: "subject-1".into(),
            model: None,
            llm_base_url: None,
        }
    }
    use crate::agent_profile::AgentProfileStore;
    use crate::context::DEFAULT_MODEL_WINDOW;
    use crate::llm_token::TokenizerKind;
    use crate::model_limits::DefaultModelLimits;
    use crate::store::SqliteStore;
    use std::sync::Arc;

    fn profile_row(id: &str, api_key: &str) -> AgentProfile {
        AgentProfile {
            agent_id: id.into(),
            api_key: api_key.into(),
            llm_base_url: "http://127.0.0.1:9/v1".into(),
            llm_model: Some("m".into()),
            llm_api_key: "provider-key".into(),
            system_prompt: None,
            persistent_session: true,
        }
    }

    async fn store_with(rows: Vec<AgentProfile>) -> Arc<SqliteStore> {
        let store = SqliteStore::memory();
        for row in rows {
            store.insert_profile(row).await.expect("insert agent");
        }
        store
    }

    #[tokio::test]
    async fn loads_only_the_requested_app() {
        let store = store_with(vec![
            profile_row("acme", "secret-a"),
            profile_row("beta", "secret-b"),
        ])
        .await;
        let limits = ServerLimits::default();

        let acme = load_by_api_key(store.as_ref(), &limits, &DefaultModelLimits, "secret-a")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(acme.agent_id, "acme");
        assert_eq!(acme.api_key, "secret-a");
        assert_eq!(
            load_by_id(store.as_ref(), &limits, &DefaultModelLimits, &auth("beta"))
                .await
                .unwrap()
                .unwrap()
                .agent_id,
            "beta"
        );
        assert!(
            load_by_api_key(store.as_ref(), &limits, &DefaultModelLimits, "secret-c")
                .await
                .unwrap()
                .is_none()
        );
        assert!(
            load_by_id(
                store.as_ref(),
                &limits,
                &DefaultModelLimits,
                &auth("missing")
            )
            .await
            .unwrap()
            .is_none()
        );

        let config = acme.config;
        assert_eq!(config.llm_base_url, "http://127.0.0.1:9/v1");
        assert_eq!(config.llm_model.as_deref(), Some("m"));
        assert_eq!(config.llm_api_key, "provider-key");
        assert_eq!(config.system_prompt, DEFAULT_SYSTEM_PROMPT);
        assert_eq!(config.max_tool_iterations, 32);
        assert_eq!(config.max_concurrent_tool_calls, 4);
        assert_eq!(config.context.model_window, DEFAULT_MODEL_WINDOW);
        assert!(config.context.model_window >= 128 * 1024);
        assert_eq!(config.context.tokenizer, TokenizerKind::Cl100kBase);
    }

    #[tokio::test]
    async fn a_broken_agent_does_not_block_another_tenant() {
        let mut broken = profile_row("broken", "broken-key");
        broken.llm_base_url = String::new();
        let store = store_with(vec![profile_row("acme", "secret"), broken]).await;
        let limits = ServerLimits::default();

        assert_eq!(
            load_by_api_key(store.as_ref(), &limits, &DefaultModelLimits, "secret")
                .await
                .unwrap()
                .unwrap()
                .agent_id,
            "acme"
        );
        assert_eq!(
            load_by_id(store.as_ref(), &limits, &DefaultModelLimits, &auth("acme"))
                .await
                .unwrap()
                .unwrap()
                .agent_id,
            "acme"
        );
        assert!(matches!(
            load_by_id(
                store.as_ref(),
                &limits,
                &DefaultModelLimits,
                &auth("broken")
            )
            .await,
            Err(ProfileError::Invalid { .. })
        ));
        assert!(matches!(
            load_by_api_key(store.as_ref(), &limits, &DefaultModelLimits, "broken-key").await,
            Err(ProfileError::Invalid { .. })
        ));
    }

    #[tokio::test]
    async fn custom_system_prompt_is_kept() {
        let mut row = profile_row("acme", "secret");
        row.system_prompt = Some("Be terse.".into());
        let store = store_with(vec![row]).await;
        let agent = load_by_id(
            store.as_ref(),
            &ServerLimits::default(),
            &DefaultModelLimits,
            &auth("acme"),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(agent.config.system_prompt, "Be terse.");
    }

    #[tokio::test]
    async fn persistent_session_is_carried_from_the_profile_row() {
        let mut row = profile_row("acme", "secret");
        row.persistent_session = false;
        let store = store_with(vec![row]).await;
        let agent = load_by_id(
            store.as_ref(),
            &ServerLimits::default(),
            &DefaultModelLimits,
            &auth("acme"),
        )
        .await
        .unwrap()
        .unwrap();
        assert!(!agent.persistent_session);
    }

    #[tokio::test]
    async fn invalid_field_is_rejected_for_that_agent_only() {
        let mut row = profile_row("acme", "secret");
        row.api_key = String::new();
        let store = store_with(vec![row]).await;
        let limits = ServerLimits::default();
        // API keys are only relevant on the demo's exchange path. An external
        // resolver may leave the field empty when loading by id.
        assert!(matches!(
            load_by_api_key(store.as_ref(), &limits, &DefaultModelLimits, "").await,
            Err(ProfileError::BadApiKey { .. })
        ));
        assert!(
            load_by_id(store.as_ref(), &limits, &DefaultModelLimits, &auth("acme"))
                .await
                .is_ok()
        );

        let mut row = profile_row("acme", "secret");
        // An absent model is valid: the provider selects one and the window
        // becomes auto-discovered.
        row.llm_model = None;
        let store = store_with(vec![row]).await;
        let loaded = load_by_id(store.as_ref(), &limits, &DefaultModelLimits, &auth("acme"))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(loaded.config.context.model_window, DEFAULT_MODEL_WINDOW);
    }

    struct FixedLimits;

    impl ModelLimits for FixedLimits {
        fn limits(&self, _model: Option<&str>) -> (usize, usize) {
            (65_536, 4_096)
        }
    }

    #[tokio::test]
    async fn injected_model_limits_are_used() {
        let store = store_with(vec![profile_row("acme", "secret")]).await;
        let agent = load_by_id(
            store.as_ref(),
            &ServerLimits::default(),
            &FixedLimits,
            &auth("acme"),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(agent.config.context.model_window, 65_536);
        assert_eq!(agent.config.context.max_output_tokens, 4_096);
    }

    #[tokio::test]
    async fn duplicate_id_and_api_key_are_rejected_by_storage() {
        let store = SqliteStore::memory();
        store
            .insert_profile(profile_row("acme", "a"))
            .await
            .expect("insert agent");
        assert!(
            store
                .insert_profile(profile_row("acme", "b"))
                .await
                .is_err()
        );
        assert!(
            store
                .insert_profile(profile_row("beta", "a"))
                .await
                .is_err()
        );
    }
}
