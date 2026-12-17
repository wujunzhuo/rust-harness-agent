//! AG-UI agent wiring: multi-tenant, `access_token`-gated.
//!
//! Architecture: one agent component per connection, all sharing a
//! [`ServerCtx`]. A connection starts unbound; `initialize` is reachable
//! without auth (it advertises the `access-token` method), and `authenticate`
//! verifies the JWT in `_meta.accessToken`, resolving its `agent_id` and opaque
//! `sub` (subject). Every session method reads that binding and answers
//! `auth_required` when it is empty.
//!
//! A connection may own **several** sessions at once: `session/new` and
//! `session/load` add to its `owned_sessions` set instead of replacing a single
//! binding. `session/prompt` / `session/cancel` name the session they target,
//! and the server still enforces that a session is claimed by at most one live
//! connection. Sessions live in the process-level [`SessionRegistry`] keyed by
//! `(agent_id, subject_id, session_id)`, so they survive disconnects. The SDK's
//! factory builds the component before any message arrives, which is why the
//! binding is a mutable slot rather than a parameter.
//!
//! Standalone-demo helpers live in the gated [`demo`] submodule.

#[cfg(feature = "demo")]
mod demo;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use serde_json::{Map, Value};

use crate::agent_config::LoadedAgent;
use crate::agent_profile::AgentProfileResolver;
use crate::auth::{AuthContext, TokenVerifier};
use crate::config::{AgentConfig, ServerLimits};
use crate::execution::{ExecutionBackend, SubprocessBackend};
use crate::llm::LlmClient;
use crate::model_limits::{DefaultModelLimits, ModelLimits};
use crate::session::{SessionCloseHook, SessionRegistry};
use crate::store::{MemorySessionStore, SessionStore};
use crate::tool::{EmptyToolFactory, ToolFactory, ToolRegistry};

/// The only auth method advertised in `initialize` and expected in
/// `authenticate`. The JWT access token travels in `_meta.accessToken`.
pub const AUTH_METHOD_ID: &str = "access-token";

/// All sessions share this sentinel cwd: the agent has no workdir.
/// Page size for `session/list`. One extra row is read to detect `nextCursor`.

/// Per-agent shared tool concurrency limiter.
type AgentSemaphoreRegistry = Arc<Mutex<HashMap<String, (usize, Arc<tokio::sync::Semaphore>)>>>;

/// Builds deployment-specific MCP `_meta` for one authenticated connection.
/// Keys must be namespaced (e.g. `acme/context`) because reserved keys such as
/// `subject_id` and `session_id` are written by the engine itself.
pub type ToolMetadataProvider = Arc<dyn Fn(&AuthContext) -> Map<String, Value> + Send + Sync>;

/// Process-level state shared by every connection's agent component.
#[derive(Clone)]
pub struct ServerCtx {
    /// App resolver used on the authenticated path. The agent is read on every
    /// `authenticate`, so config edits apply to the next connection.
    pub store: Arc<dyn AgentProfileResolver>,
    /// Process-level session registry keyed by `(agent, subject, session)`.
    pub sessions: SessionRegistry,
    /// Server-enforced budgets and limits, applied to every agent.
    pub limits: ServerLimits,
    /// Backend implementation for shell command tools.
    pub execution: Arc<dyn ExecutionBackend>,
    /// Factory for each connection's tool set.
    pub tools: Arc<dyn ToolFactory>,
    /// Deployment-specific MCP metadata, built once per connection from the
    /// verified auth context. Defaults to empty.
    pub tool_metadata: ToolMetadataProvider,
    /// Shared semaphore registry keyed by agent id.
    tool_semaphores: AgentSemaphoreRegistry,
    /// Context/output limits per model. Deployments can inject a lookup table;
    /// the default is a conservative 128K/4K.
    pub model_limits: Arc<dyn ModelLimits>,
    /// Verifies access tokens presented by clients. Production uses a public
    /// key; the standalone demo uses HMAC with a shared secret.
    pub verifier: Arc<dyn TokenVerifier>,
    /// Optional best-effort cleanup invoked by `POST /v1/turn/close`.
    pub session_close_hook: Option<SessionCloseHook>,
    /// Standalone-demo state, compiled only with the `demo` feature.
    #[cfg(feature = "demo")]
    pub demo: demo::DemoState,
}

impl ServerCtx {
    /// Use an external agent resolver, a session store and an explicit token
    /// verifier. There is deliberately no default verifier: a deployment must
    /// decide whose tokens it trusts. Per-agent session engines are selected at
    /// authentication time. No local agent administration is wired.
    pub fn with_stores(
        store: Arc<dyn AgentProfileResolver>,
        sessions: Arc<dyn SessionStore>,
        limits: ServerLimits,
        verifier: Arc<dyn TokenVerifier>,
    ) -> Self {
        Self::with_session_stores(
            store,
            sessions,
            Arc::new(MemorySessionStore::new()),
            limits,
            verifier,
        )
    }

    /// Like [`Self::with_stores`], but lets a deployment supply the ephemeral
    /// session store (e.g. to clean up external per-session resources when an
    /// owner disconnects).
    pub fn with_session_stores(
        store: Arc<dyn AgentProfileResolver>,
        sessions: Arc<dyn SessionStore>,
        memory_sessions: Arc<dyn SessionStore>,
        limits: ServerLimits,
        verifier: Arc<dyn TokenVerifier>,
    ) -> Self {
        Self {
            sessions: SessionRegistry::with_stores(sessions, memory_sessions),
            limits,
            store,
            #[cfg(feature = "demo")]
            demo: demo::DemoState::new(),
            execution: Arc::new(SubprocessBackend),
            tools: Arc::new(EmptyToolFactory),
            tool_metadata: Arc::new(|_| Map::new()),
            tool_semaphores: Arc::new(Mutex::new(HashMap::new())),
            model_limits: Arc::new(DefaultModelLimits),
            verifier,
            session_close_hook: None,
        }
    }

    /// Register a hook to release external resources when a client explicitly
    /// closes a session. The message log is never deleted by this path.
    pub fn with_session_close_hook(mut self, hook: SessionCloseHook) -> Self {
        self.session_close_hook = Some(hook);
        self
    }

    pub fn with_execution(mut self, execution: Arc<dyn ExecutionBackend>) -> Self {
        self.execution = execution;
        self
    }

    /// Replace the tools advertised to the model. The factory is called once
    /// per authenticated connection so registries stay isolated.
    pub fn with_tool_factory(mut self, factory: Arc<dyn ToolFactory>) -> Self {
        self.tools = factory;
        self
    }

    /// Add deployment-specific `_meta` to every MCP tool call made by this
    /// connection. Called once at `authenticate` with the verified context, so
    /// the model cannot supply or alter these values.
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

    pub(crate) fn semaphore_for(
        &self,
        agent: &crate::agent_config::LoadedAgent,
    ) -> Arc<tokio::sync::Semaphore> {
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

/// Per-agent runtime state, built when a connection authenticates.
#[derive(Clone)]
pub struct AgentState {
    /// LLM provider client for this agent.
    pub llm: LlmClient,
    /// This agent's runtime configuration.
    pub config: Arc<AgentConfig>,
}

/// The agent and subject a connection is bound to, resolved at `authenticate`.
#[derive(Clone)]
pub struct BoundApp {
    /// Deployment-specific MCP `_meta` for this connection.
    pub metadata: Map<String, Value>,
    /// Tenant id; namespaces this connection's sessions.
    pub agent_id: String,
    /// Opaque tenant-side identity from the access token's `sub` claim.
    pub subject_id: String,
    /// Full verified context from the access token.
    pub auth: AuthContext,
    /// Per-agent LLM client + config.
    pub state: AgentState,
    /// This connection's tool registry, shared across its sessions.
    pub tools: Arc<ToolRegistry>,
    /// Backend used by command-execution tools.
    pub execution: Arc<dyn ExecutionBackend>,
    /// Process-local per-agent limit shared across authenticated connections.
    pub tool_semaphore: Arc<tokio::sync::Semaphore>,
}

impl BoundApp {
    pub(crate) async fn from_loaded(
        loaded: &LoadedAgent,
        auth: &AuthContext,
        execution: Arc<dyn ExecutionBackend>,
        tools: Arc<dyn ToolFactory>,
        tool_semaphore: Arc<tokio::sync::Semaphore>,
        metadata: Map<String, Value>,
    ) -> Result<Self, String> {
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
            state: AgentState {
                llm: LlmClient::new(&config),
                config,
            },
            tools: Arc::new(registry),
            execution,
            tool_semaphore,
        })
    }
}
