//! The engine's single agent profile.
//!
//! The open-source engine is single-tenant: one `AgentProfile` is read from
//! `config.yaml` at startup. The resolver trait stays open so a deployment
//! (e.g. the platform shim) can supply its own multi-tenant lookup without
//! changing the engine.

use async_trait::async_trait;

use crate::auth::AuthContext;
use crate::store::{Result, StoreError};

/// One configured agent. Only deployment-chosen fields live here; budgets and
/// limits are server-enforced and are not part of a profile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentProfile {
    pub agent_id: String,
    /// Secret accepted only by the demo's local token exchange.
    pub api_key: String,
    pub llm_base_url: String,
    /// `None` lets the LLM provider choose its own model.
    pub llm_model: Option<String>,
    pub llm_api_key: String,
    /// `None` means use the built-in system prompt.
    pub system_prompt: Option<String>,
    pub persistent_session: bool,
}

impl Default for AgentProfile {
    fn default() -> Self {
        Self {
            agent_id: String::new(),
            api_key: String::new(),
            llm_base_url: String::new(),
            llm_model: None,
            llm_api_key: String::new(),
            system_prompt: None,
            persistent_session: false,
        }
    }
}

/// Read-side lookup used on every authenticated request. Deployments may
/// implement this against their own store; the default is one config profile.
#[async_trait]
pub trait AgentProfileResolver: Send + Sync {
    async fn profile_by_id(&self, auth: &AuthContext) -> Result<Option<AgentProfile>>;
}

/// The single profile from the config file.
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
