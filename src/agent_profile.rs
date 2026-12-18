//! Agent profile lookup.
//!
//! Profiles are fetched through [`AgentProfileResolver`] for authenticated
//! turns. [`ConfiguredProfile`] serves one fixed profile; the web demo resolves
//! per-login profiles from memory.

use async_trait::async_trait;

use crate::auth::AuthContext;
use crate::error::StoreError;
use crate::store::Result;

/// One configured agent: its LLM endpoint, credential and runtime settings.
/// Budgets and limits are enforced separately and are not part of a profile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentProfile {
    pub agent_id: String,
    pub llm_base_url: String,
    /// `None` lets the LLM provider choose its own model.
    pub llm_model: Option<String>,
    pub llm_api_key: String,
    /// `None` means use the built-in system prompt.
    pub system_prompt: Option<String>,
    pub persistent_session: bool,
    /// JSON object of per-agent [`crate::context::ContextOverrides`]
    /// (model_window, max_turns, ratios, etc.).
    pub context_config_json: Option<String>,
}

impl Default for AgentProfile {
    fn default() -> Self {
        Self {
            agent_id: String::new(),
            llm_base_url: String::new(),
            llm_model: None,
            llm_api_key: String::new(),
            system_prompt: None,
            persistent_session: false,
            context_config_json: None,
        }
    }
}

/// Profile lookup used by every authenticated request.
#[async_trait]
pub trait AgentProfileResolver: Send + Sync {
    async fn profile_by_id(&self, auth: &AuthContext) -> Result<Option<AgentProfile>>;
}

/// A single fixed profile served to every authenticated turn.
#[derive(Clone)]
pub struct ConfiguredProfile {
    profile: AgentProfile,
}

impl ConfiguredProfile {
    pub fn new(profile: AgentProfile) -> Self {
        Self { profile }
    }

    pub fn profile(&self) -> &AgentProfile {
        &self.profile
    }
}

#[async_trait]
impl AgentProfileResolver for ConfiguredProfile {
    async fn profile_by_id(&self, _auth: &AuthContext) -> Result<Option<AgentProfile>> {
        if self.profile.agent_id.is_empty() {
            return Err(StoreError::Decode("agent profile has no id".into()));
        }
        Ok(Some(self.profile.clone()))
    }
}
