//! Standalone-demo wiring for [`ServerCtx`].
//!
//! Everything in this module is gated by the `demo` feature, so a build
//! binary never contains local agent administration or HMAC token issuance.

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use crate::agent_profile::AgentProfile;
use crate::auth::{DEV_JWT_SECRET, HmacVerifier};
use crate::builtin::BuiltinToolFactory;
use crate::config::ServerLimits;
use crate::mcp::{McpEndpoint, McpToolFactory, StaticEndpoints};
use crate::session::SessionError;
use crate::store::{SessionStore, SqliteStore};

use super::ServerCtx;

/// Demo-only state, kept in one field so the rest of `ServerCtx` needs no
/// feature attributes.
#[derive(Clone)]
pub struct DemoState {
    pub profile: AgentProfile,
    pub signing_secret: Option<String>,
    pub jwt_ttl: Duration,
    pub demo_api_key: String,
}

impl DemoState {
    pub fn new() -> Self {
        Self {
            profile: AgentProfile::default(),
            signing_secret: None,
            jwt_ttl: Duration::from_secs(crate::config::DEFAULT_JWT_TTL_SECS),
            demo_api_key: String::new(),
        }
    }
}

impl Default for DemoState {
    fn default() -> Self {
        Self::new()
    }
}

impl Default for ServerCtx {
    fn default() -> Self {
        Self::new()
    }
}

impl ServerCtx {
    pub fn new() -> Self {
        Self::with_store(SqliteStore::memory())
    }

    /// Use one shared backend for agents and sessions (demo / direct wiring).
    /// Uses the dev secret so tests can issue tokens without a config file.
    pub fn with_store<T>(store: Arc<T>) -> Self
    where
        T: SessionStore + 'static,
    {
        Self::with_store_and_limits(store, ServerLimits::default())
    }

    /// Like [`Self::with_store`], with explicit server limits.
    pub fn with_store_and_limits<T>(store: Arc<T>, limits: ServerLimits) -> Self
    where
        T: SessionStore + 'static,
    {
        Self::with_session_stores(
            Arc::new(crate::agent_profile::ConfiguredProfile::new(
                AgentProfile::default(),
            )),
            store.clone(),
            Arc::new(crate::store::MemorySessionStore::new()),
            limits,
            Arc::new(HmacVerifier::new(DEV_JWT_SECRET)),
        )
        .with_signing_secret(DEV_JWT_SECRET)
        .with_tool_factory(Arc::new(BuiltinToolFactory))
    }

    /// Standalone wiring: one SQLite file for agents and the default session
    /// engine, plus a shared in-memory store for memory-engine agents. Tokens
    /// are signed and verified with the configured HMAC secret.
    pub fn open(
        db_path: &Path,
        jwt_secret: String,
        jwt_ttl: Duration,
        profile: AgentProfile,
    ) -> Result<Self, SessionError> {
        let store =
            SqliteStore::open(db_path).map_err(|err| SessionError::Storage(err.to_string()))?;
        let mut ctx = Self::with_store(store).with_profile(profile);
        ctx.verifier = Arc::new(HmacVerifier::new(jwt_secret.clone()));
        ctx.demo.signing_secret = Some(jwt_secret);
        ctx.demo.jwt_ttl = jwt_ttl;
        Ok(ctx)
    }

    /// Register tools from a static MCP endpoint.
    pub fn with_mcp_tools(mut self, endpoints: Vec<McpEndpoint>, ttl: Duration) -> Self {
        self.tools = Arc::new(McpToolFactory::with_ttl(
            Arc::new(StaticEndpoints::new(endpoints)),
            ttl,
        ));
        self
    }

    /// HMAC secret for the demo's local token issuance.
    pub fn with_signing_secret(mut self, secret: impl Into<String>) -> Self {
        self.demo.signing_secret = Some(secret.into());
        self
    }

    /// Set the single agent profile served by this engine.
    pub fn with_profile(mut self, profile: AgentProfile) -> Self {
        self.store = Arc::new(crate::agent_profile::ConfiguredProfile::new(
            profile.clone(),
        ));
        self.demo.profile = profile;
        self
    }

    /// Lifetime of tokens issued locally by the demo.
    pub fn with_jwt_ttl(mut self, ttl: Duration) -> Self {
        self.demo.jwt_ttl = ttl;
        self
    }

    /// Secret accepted by the demo's local token exchange.
    pub fn with_demo_api_key(mut self, key: impl Into<String>) -> Self {
        self.demo.demo_api_key = key.into();
        self
    }
}
