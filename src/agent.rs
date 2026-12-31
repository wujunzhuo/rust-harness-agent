//! Agent runtime wiring.
//!
//! [`BoundAgent`] carries the verified identity and per-agent runtime for one turn.
//! It is built from an authenticated [`AuthContext`] and a loaded [`LoadedAgent`].

use crate::auth::AuthContext;
use crate::auth::TokenVerifier;
use crate::context::ContextOverrides;
use crate::context::ContextPolicy;
use crate::error::ProfileError;
use crate::error::StoreError;
use crate::error::ToolError;
use crate::llm::LlmClient;
use crate::llm::chat::ChatClient;
use crate::policy::DefaultModelLimits;
use crate::policy::ModelLimits;
use crate::policy::ServerPolicy;
use crate::session::SessionCloseHook;
use crate::session::SessionRegistry;
use crate::store::MemorySessionStore;
use crate::store::SessionStore;
use crate::tool::EmptyToolFactory;
use crate::tool::ToolFactory;
use crate::tool::ToolRegistry;
use async_trait::async_trait;
use serde_json::Map;
use serde_json::Value;
use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::Mutex;
use std::time::Duration;

/// Per-agent shared tool concurrency limiter.
type AgentSemaphoreRegistry = Arc<Mutex<HashMap<String, (usize, Arc<tokio::sync::Semaphore>)>>>;

/// Builds extra MCP `_meta` for one turn.
/// Keys must be namespaced (e.g. `acme/context`) because reserved keys such as
/// `subject_id`, `session_id` and `turn_id` are written by the engine itself.
pub type ToolMetadataProvider = Arc<
    dyn Fn(&AuthContext) -> Pin<Box<dyn Future<Output = Map<String, Value>> + Send>> + Send + Sync,
>;

/// Process-level state shared by every turn.
#[derive(Clone)]
pub struct ServerCtx {
    /// Agent profile resolver used on the authenticated path. Profiles are
    /// read on every turn, so edits apply to the next request.
    pub store: Arc<dyn AgentProfileResolver>,
    /// Process-level session registry keyed by `(agent, subject, session)`.
    pub sessions: SessionRegistry,
    /// Server-wide runtime limits and context defaults.
    pub policy: ServerPolicy,
    /// Factory for each turn's tool set.
    pub tools: Arc<dyn ToolFactory>,
    /// Extra MCP metadata, built for each turn from the verified auth
    /// context. Defaults to empty.
    pub tool_metadata: ToolMetadataProvider,
    /// Shared semaphore registry keyed by agent id.
    tool_semaphores: AgentSemaphoreRegistry,
    /// Context/output limits per model. A lookup table can be supplied;
    /// the default is a conservative 128K/4K.
    pub model_limits: Arc<dyn ModelLimits>,
    /// Verifies access tokens presented by clients (public key or HMAC).
    pub verifier: Arc<dyn TokenVerifier>,
    /// Optional best-effort cleanup invoked by `POST /v1/turn/close`.
    pub session_close_hook: Option<SessionCloseHook>,
}

impl ServerCtx {
    /// Use an external agent resolver, a session store and an explicit token
    /// verifier. There is no default verifier: callers must decide whose tokens
    /// they trust. Per-agent session stores are selected from each loaded
    /// profile on every request. No local agent administration is wired.
    pub fn with_stores(
        store: Arc<dyn AgentProfileResolver>,
        sessions: Arc<dyn SessionStore>,
        policy: ServerPolicy,
        verifier: Arc<dyn TokenVerifier>,
    ) -> Self {
        Self::with_session_stores(
            store,
            sessions,
            Arc::new(MemorySessionStore::new()),
            policy,
            verifier,
        )
    }

    /// Like [`Self::with_stores`], but accepts an explicit ephemeral
    /// session store (e.g. to clean up external per-session resources when an
    /// owner disconnects).
    pub fn with_session_stores(
        store: Arc<dyn AgentProfileResolver>,
        sessions: Arc<dyn SessionStore>,
        memory_sessions: Arc<dyn SessionStore>,
        policy: ServerPolicy,
        verifier: Arc<dyn TokenVerifier>,
    ) -> Self {
        Self {
            sessions: SessionRegistry::with_stores(sessions, memory_sessions),
            policy,
            store,
            tools: Arc::new(EmptyToolFactory),
            tool_metadata: Arc::new(|_| Box::pin(async { Map::new() })),
            tool_semaphores: Arc::new(Mutex::new(HashMap::new())),
            model_limits: Arc::new(DefaultModelLimits),
            verifier,
            session_close_hook: None,
        }
    }

    /// Replace the process-wide runtime limits and context defaults.
    pub fn with_policy(mut self, policy: ServerPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Register a hook to release external resources when a client explicitly
    /// closes a session. The message log is never deleted by this path.
    pub fn with_session_close_hook(mut self, hook: SessionCloseHook) -> Self {
        self.session_close_hook = Some(hook);
        self
    }

    /// Replace the tools advertised to the model. The factory is called once
    /// per turn so registries stay isolated.
    pub fn with_tool_factory(mut self, factory: Arc<dyn ToolFactory>) -> Self {
        self.tools = factory;
        self
    }

    /// Add extra `_meta` to every MCP tool call made in a turn. Called with the
    /// verified context when the turn is bound, so the model cannot supply or
    /// alter these values.
    pub fn with_tool_metadata(mut self, provider: ToolMetadataProvider) -> Self {
        self.tool_metadata = provider;
        self
    }

    /// Inject per-model context/output limits. Without this, every model gets
    /// the conservative default (128K context, 4K output).
    pub fn with_model_limits(mut self, limits: Arc<dyn ModelLimits>) -> Self {
        self.model_limits = limits;
        self
    }

    pub(crate) fn semaphore_for(&self, agent: &LoadedAgent) -> Arc<tokio::sync::Semaphore> {
        let mut semaphores = self.tool_semaphores.lock().unwrap();
        match semaphores.get(&agent.agent_id) {
            Some((limit, semaphore)) if *limit == agent.config.max_concurrent_tool_calls => {
                semaphore.clone()
            }
            _ => {
                let semaphore = Arc::new(tokio::sync::Semaphore::new(
                    agent.config.max_concurrent_tool_calls,
                ));
                semaphores.insert(
                    agent.agent_id.clone(),
                    (agent.config.max_concurrent_tool_calls, semaphore.clone()),
                );
                semaphore
            }
        }
    }
}

/// Per-agent runtime state for one turn.
#[derive(Clone)]
pub struct AgentRuntime {
    /// LLM provider client for this agent.
    pub llm: Arc<dyn LlmClient>,
    /// This agent's runtime configuration.
    pub config: Arc<AgentConfig>,
}

/// The agent and subject a turn is bound to, resolved from the verified token.
#[derive(Clone)]
pub struct BoundAgent {
    /// Extra MCP `_meta` for this turn.
    pub metadata: Map<String, Value>,
    /// Agent id; namespaces this turn's sessions.
    pub agent_id: String,
    /// Opaque end-user identity from the access token's `sub` claim.
    pub subject_id: String,
    /// Full verified context from the access token.
    pub auth: AuthContext,
    /// Per-agent LLM client + config.
    pub runtime: AgentRuntime,
    /// This turn's tool registry.
    pub tools: Arc<ToolRegistry>,
    /// Process-local per-agent limit shared across turns.
    pub tool_semaphore: Arc<tokio::sync::Semaphore>,
}

impl BoundAgent {
    pub(crate) async fn from_loaded(
        loaded: &LoadedAgent,
        auth: &AuthContext,
        tools: Arc<dyn ToolFactory>,
        tool_semaphore: Arc<tokio::sync::Semaphore>,
        metadata: Map<String, Value>,
    ) -> Result<Self, ToolError> {
        let config = Arc::new(loaded.config.clone());
        let registry = tools
            .build(&crate::tool::AgentBinding {
                agent_id: loaded.agent_id.clone(),
                subject_id: auth.subject_id.clone(),
                config: config.clone(),
                auth: auth.clone(),
            })
            .await?;
        Ok(Self {
            metadata,
            agent_id: loaded.agent_id.clone(),
            subject_id: auth.subject_id.clone(),
            auth: auth.clone(),
            runtime: AgentRuntime {
                llm: Arc::new(ChatClient::new(&config)),
                config,
            },
            tools: Arc::new(registry),
            tool_semaphore,
        })
    }
}

/// One configured agent: its LLM endpoint, credential and runtime settings.
/// Runtime and model limits are resolved server-side; profiles may override
/// context policy through `context_config_json`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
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

/// Profile lookup used by every authenticated request.
#[async_trait]
pub trait AgentProfileResolver: Send + Sync {
    async fn resolve(&self, auth: &AuthContext) -> crate::store::Result<Option<AgentProfile>>;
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

    /// Borrow the fixed profile.
    pub fn profile(&self) -> &AgentProfile {
        &self.profile
    }
}

#[async_trait]
impl AgentProfileResolver for ConfiguredProfile {
    async fn resolve(&self, _auth: &AuthContext) -> crate::store::Result<Option<AgentProfile>> {
        if self.profile.agent_id.is_empty() {
            return Err(StoreError::Decode("agent profile has no id".into()));
        }
        Ok(Some(self.profile.clone()))
    }
}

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
    /// Maximum number of retries after an HTTP 429 before surfacing the error.
    pub max_rate_limit_retries: usize,
    /// Fallback backoff in ms when the provider sends no usable `Retry-After`.
    pub rate_limit_backoff_ms: u64,
    /// Upper bound in ms on any 429 backoff (including `Retry-After`).
    pub rate_limit_max_backoff_ms: u64,
    /// End the turn with an in-band notice instead of `RUN_ERROR` when 429s persist.
    pub degrade_on_rate_limit: bool,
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
        .resolve(auth)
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
        max_rate_limit_retries: policy.runtime.max_rate_limit_retries,
        rate_limit_backoff_ms: policy.runtime.rate_limit_backoff_ms,
        rate_limit_max_backoff_ms: policy.runtime.rate_limit_max_backoff_ms,
        degrade_on_rate_limit: policy.runtime.degrade_on_rate_limit,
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
    async fn profile_overrides_are_merged_into_context_policy() {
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

        impl crate::policy::ModelLimits for FixedModelLimits {
            fn limits(&self, _model: Option<&str>) -> (usize, usize) {
                (1_000_000, 64_000)
            }
        }

        let policy = ServerPolicy {
            runtime: crate::policy::RuntimeLimits {
                max_tool_iterations: 7,
                max_rate_limit_retries: 3,
                rate_limit_backoff_ms: 250,
                rate_limit_max_backoff_ms: 4_000,
                degrade_on_rate_limit: true,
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
        assert_eq!(loaded.config.max_rate_limit_retries, 3);
        assert_eq!(loaded.config.rate_limit_backoff_ms, 250);
        assert_eq!(loaded.config.rate_limit_max_backoff_ms, 4_000);
        assert!(loaded.config.degrade_on_rate_limit);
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
