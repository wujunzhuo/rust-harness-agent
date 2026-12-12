//! ACP v1 agent wiring: multi-tenant, `access_token`-gated.
//!
//! Architecture: one agent component per connection, all sharing a
//! [`ServerCtx`]. A connection starts unbound; `initialize` is reachable
//! without auth (it advertises the `access-token` method), and `authenticate`
//! verifies the JWT in `_meta.accessToken`, resolving its `app_id` and opaque
//! `sub` (subject). Every session method reads that binding and answers
//! `auth_required` when it is empty.
//!
//! A connection may own **several** sessions at once: `session/new` and
//! `session/load` add to its `owned_sessions` set instead of replacing a single
//! binding. `session/prompt` / `session/cancel` name the session they target,
//! and the server still enforces that a session is claimed by at most one live
//! connection. Sessions live in the process-level [`SessionRegistry`] keyed by
//! `(app_id, subject_id, session_id)`, so they survive disconnects. The SDK's
//! factory builds the component before any message arrives, which is why the
//! binding is a mutable slot rather than a parameter.

use std::collections::{HashMap, HashSet};
#[cfg(feature = "demo")]
use std::path::Path;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use agent_client_protocol::v1::ConnectionTo;
use agent_client_protocol::v1::schema::{
    AgentCapabilities, AuthMethod, AuthMethodAgent, AuthMethodId, AuthenticateRequest,
    AuthenticateResponse, CancelNotification, Content, ContentBlock, ContentChunk,
    DeleteSessionRequest, DeleteSessionResponse, Implementation, InitializeRequest,
    InitializeResponse, ListSessionsRequest, ListSessionsResponse, LoadSessionRequest,
    LoadSessionResponse, MessageId, NewSessionRequest, NewSessionResponse, PromptCapabilities,
    PromptRequest, PromptResponse, SessionCapabilities, SessionDeleteCapabilities, SessionId,
    SessionInfo, SessionListCapabilities, SessionNotification, SessionUpdate, TextContent,
    ToolCall, ToolCallContent, ToolCallId, ToolCallStatus, ToolCallUpdate, ToolCallUpdateFields,
    ToolKind,
};
use agent_client_protocol::{
    Agent, Client, ConnectTo, on_receive_notification, on_receive_request,
};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::app::{LoadedApp, load_by_id};
use crate::auth::TokenVerifier;
#[cfg(feature = "demo")]
use crate::auth::{DEV_JWT_SECRET, HmacVerifier};
use crate::config::{AppConfig, ServerLimits};
use crate::context::{ChatMessage, DEFAULT_MODEL_WINDOW, Role};
use crate::error::AgentError;
use crate::execution::{ExecutionBackend, SubprocessBackend};
use crate::llm::LlmClient;
#[cfg(feature = "demo")]
use crate::session::SessionError;
use crate::session::SessionRegistry;
use crate::store::{AppResolver, SessionStore};
#[cfg(feature = "demo")]
use crate::store::{AppStore, SqliteStore};
#[cfg(feature = "demo")]
use crate::tool::BuiltinToolFactory;
use crate::tool::{EmptyToolFactory, ToolFactory, ToolRegistry};
use crate::turn;

/// The only auth method advertised in `initialize` and expected in
/// `authenticate`. The JWT access token travels in `_meta.accessToken`.
pub const AUTH_METHOD_ID: &str = "access-token";

/// All sessions share this sentinel cwd: the agent has no workdir.
const SESSION_CWD: &str = "/";
/// Page size for `session/list`. One extra row is read to detect `nextCursor`.
const LIST_SESSIONS_PAGE_SIZE: usize = 100;

/// Per-app shared tool concurrency limiter.
type AppSemaphoreRegistry = Arc<Mutex<HashMap<String, (usize, Arc<tokio::sync::Semaphore>)>>>;

/// Process-level state shared by every connection's agent component.
#[derive(Clone)]
pub struct ServerCtx {
    /// App resolver used on the authenticated path. The app is read on every
    /// `authenticate`, so config edits apply to the next connection.
    pub store: Arc<dyn AppResolver>,
    /// Local app administration; only the standalone demo needs this.
    #[cfg(feature = "demo")]
    pub admin_apps: Option<Arc<dyn AppStore>>,
    /// Process-level session registry keyed by `(app, subject, session)`.
    pub sessions: SessionRegistry,
    /// Server-enforced budgets and limits, applied to every app.
    pub limits: ServerLimits,
    /// Backend implementation for shell command tools.
    pub execution: Arc<dyn ExecutionBackend>,
    /// Factory for each connection's tool set.
    pub tools: Arc<dyn ToolFactory>,
    /// Shared semaphore registry keyed by app id.
    tool_semaphores: AppSemaphoreRegistry,
    /// Discovered model windows, keyed by (base URL, model). Filled lazily so
    /// `/models` is queried once per provider, not once per connection.
    model_windows: Arc<Mutex<HashMap<String, usize>>>,
    /// Verifies access tokens presented by clients. Production uses a public
    /// key; the standalone demo uses HMAC with a shared secret.
    pub verifier: Arc<dyn TokenVerifier>,
    /// Lifetime of access tokens issued locally by the demo.
    #[cfg(feature = "demo")]
    pub jwt_ttl: Duration,
    /// HMAC secret for local token issuance; demo only.
    #[cfg(feature = "demo")]
    pub signing_secret: Option<String>,
}

#[cfg(feature = "demo")]
impl Default for ServerCtx {
    fn default() -> Self {
        Self::new()
    }
}

impl ServerCtx {
    #[cfg(feature = "demo")]
    pub fn new() -> Self {
        Self::with_store(SqliteStore::memory())
    }

    /// Use one shared backend for apps and sessions (demo / direct wiring).
    /// Uses the dev secret so tests can issue tokens without a config file.
    #[cfg(feature = "demo")]
    pub fn with_store<T>(store: Arc<T>) -> Self
    where
        T: AppStore + SessionStore + 'static,
    {
        Self::with_store_and_limits(store, ServerLimits::default())
    }

    /// Like [`Self::with_store`], with explicit server limits.
    #[cfg(feature = "demo")]
    pub fn with_store_and_limits<T>(store: Arc<T>, limits: ServerLimits) -> Self
    where
        T: AppStore + SessionStore + 'static,
    {
        Self::with_stores(
            store.clone(),
            store.clone(),
            limits,
            Arc::new(HmacVerifier::new(DEV_JWT_SECRET)),
        )
        .with_admin_store(store)
        .with_signing_secret(DEV_JWT_SECRET)
        .with_tool_factory(Arc::new(BuiltinToolFactory))
    }

    /// Use an external app resolver, a session store and an explicit token
    /// verifier. There is deliberately no default verifier: a deployment must
    /// decide whose tokens it trusts. Per-app session engines are selected at
    /// authentication time. No local app administration is wired.
    pub fn with_stores(
        store: Arc<dyn AppResolver>,
        sessions: Arc<dyn SessionStore>,
        limits: ServerLimits,
        verifier: Arc<dyn TokenVerifier>,
    ) -> Self {
        Self {
            sessions: SessionRegistry::with_store(sessions),
            limits,
            store,
            #[cfg(feature = "demo")]
            admin_apps: None,
            #[cfg(feature = "demo")]
            signing_secret: None,
            execution: Arc::new(SubprocessBackend),
            tools: Arc::new(EmptyToolFactory),
            tool_semaphores: Arc::new(Mutex::new(HashMap::new())),
            model_windows: Arc::new(Mutex::new(HashMap::new())),
            verifier,
            #[cfg(feature = "demo")]
            jwt_ttl: Duration::from_secs(crate::config::DEFAULT_JWT_TTL_SECS),
        }
    }

    /// Standalone wiring: one SQLite file for apps and the default session
    /// engine, plus a shared in-memory store for memory-engine apps. Tokens
    /// are signed and verified with the configured HMAC secret.
    #[cfg(feature = "demo")]
    pub fn open(
        db_path: &Path,
        jwt_secret: String,
        jwt_ttl: Duration,
    ) -> Result<Self, SessionError> {
        let store =
            SqliteStore::open(db_path).map_err(|err| SessionError::Storage(err.to_string()))?;
        let mut ctx = Self::with_store(store);
        ctx.verifier = Arc::new(HmacVerifier::new(jwt_secret.clone()));
        ctx.signing_secret = Some(jwt_secret);
        ctx.jwt_ttl = jwt_ttl;
        Ok(ctx)
    }

    /// HMAC secret for the demo's local token issuance.
    #[cfg(feature = "demo")]
    pub fn with_signing_secret(mut self, secret: impl Into<String>) -> Self {
        self.signing_secret = Some(secret.into());
        self
    }

    /// Enable local app administration (demo token exchange / `create-app`).
    #[cfg(feature = "demo")]
    pub fn with_admin_store(mut self, store: Arc<dyn AppStore>) -> Self {
        self.admin_apps = Some(store);
        self
    }

    /// Lifetime of tokens issued locally by the demo.
    #[cfg(feature = "demo")]
    pub fn with_jwt_ttl(mut self, ttl: Duration) -> Self {
        self.jwt_ttl = ttl;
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

    fn semaphore_for(&self, app: &crate::app::LoadedApp) -> Arc<tokio::sync::Semaphore> {
        let mut semaphores = self.tool_semaphores.lock().unwrap();
        match semaphores.get(&app.id) {
            Some((limit, semaphore)) if *limit == app.config.max_concurrent_tool_calls => {
                semaphore.clone()
            }
            _ => {
                let semaphore = Arc::new(tokio::sync::Semaphore::new(
                    app.config.max_concurrent_tool_calls,
                ));
                semaphores.insert(
                    app.id.clone(),
                    (app.config.max_concurrent_tool_calls, semaphore.clone()),
                );
                semaphore
            }
        }
    }

    /// Effective context window for a freshly loaded app. Rows without a
    /// stored window are discovered from the provider and cached; a failed
    /// discovery falls back to the built-in default and is retried later.
    async fn model_window_for(&self, app: &LoadedApp) -> usize {
        if !app.auto_window {
            return app.config.context.model_window;
        }
        let key = format!("{}|{}", app.config.llm_base_url, app.config.llm_model);
        if let Some(window) = self.model_windows.lock().unwrap().get(&key).copied() {
            return window;
        }
        let client = LlmClient::new(&app.config);
        let discovered = client.discover_model_window(Duration::from_secs(3)).await;
        let reserved = app
            .config
            .context
            .max_output_tokens
            .saturating_add(app.config.context.safety_margin_tokens);
        let Some(window) = discovered.filter(|window| *window > reserved) else {
            tracing::warn!(
                model = %app.config.llm_model,
                "model window discovery failed; using the built-in default"
            );
            return DEFAULT_MODEL_WINDOW;
        };
        self.model_windows.lock().unwrap().insert(key, window);
        window
    }
}

/// Per-app runtime state, built when a connection authenticates.
#[derive(Clone)]
pub struct AppState {
    /// LLM provider client for this app.
    pub llm: LlmClient,
    /// This app's runtime configuration.
    pub config: Arc<AppConfig>,
}

/// The app and subject a connection is bound to, resolved at `authenticate`.
#[derive(Clone)]
pub struct BoundApp {
    /// Tenant id; namespaces this connection's sessions.
    pub app_id: String,
    /// Opaque tenant-side identity from the access token's `sub` claim.
    pub subject_id: String,
    /// Per-app LLM client + config.
    pub state: AppState,
    /// This connection's tool registry, shared across its sessions.
    pub tools: Arc<ToolRegistry>,
    /// Backend used by command-execution tools.
    pub execution: Arc<dyn ExecutionBackend>,
    /// Process-local per-app limit shared across authenticated connections.
    pub tool_semaphore: Arc<tokio::sync::Semaphore>,
}

impl BoundApp {
    fn from_loaded(
        loaded: &LoadedApp,
        subject_id: &str,
        execution: Arc<dyn ExecutionBackend>,
        tools: Arc<dyn ToolFactory>,
        tool_semaphore: Arc<tokio::sync::Semaphore>,
        model_window: usize,
    ) -> Self {
        let mut resolved = loaded.config.clone();
        resolved.context.model_window = model_window;
        let config = Arc::new(resolved);
        Self {
            app_id: loaded.id.clone(),
            subject_id: subject_id.to_string(),
            state: AppState {
                llm: LlmClient::new(&config),
                config: config.clone(),
            },
            tools: Arc::new(tools.build()),
            execution,
            tool_semaphore,
        }
    }
}

/// Fires the turn's cancellation token when dropped.
///
/// On connection teardown the guard requests cancellation and schedules
/// slot cleanup; normal cancellation waits for backend cleanup before release.
struct TurnGuard {
    token: CancellationToken,
    sessions: SessionRegistry,
    app_id: String,
    subject_id: String,
    session_id: String,
    turn: crate::session::TurnHandle,
    active: bool,
}

impl TurnGuard {
    fn disarm(&mut self) {
        self.active = false;
    }
}

impl Drop for TurnGuard {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        self.token.cancel();
        let sessions = self.sessions.clone();
        let app_id = self.app_id.clone();
        let subject_id = self.subject_id.clone();
        let session_id = self.session_id.clone();
        let turn = self.turn.clone();
        tokio::spawn(async move {
            sessions
                .end_turn(&app_id, &subject_id, &session_id, &turn)
                .await;
        });
    }
}

/// Cancels the detached turn if its reply task is dropped before completion.
struct CancelOnDrop {
    token: CancellationToken,
    active: bool,
}

impl CancelOnDrop {
    fn disarm(&mut self) {
        self.active = false;
    }
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if self.active {
            self.token.cancel();
        }
    }
}

/// Push the stored transcript to a client as standard `session/update`
/// notifications. This is the replay required by ACP `session/load`.
fn replay_history(cx: &ConnectionTo<Client>, session_id: &SessionId, history: &[ChatMessage]) {
    let results: HashMap<String, String> = history
        .iter()
        .filter(|msg| msg.role == Role::Tool)
        .filter_map(|msg| {
            msg.tool_call_id
                .as_ref()
                .map(|id| (id.clone(), msg.content.clone()))
        })
        .collect();
    let send = |update: SessionUpdate| {
        let notification = SessionNotification::new(session_id.clone(), update);
        if let Err(err) = cx.send_notification(notification) {
            tracing::warn!(err = ?err, "failed to replay session/update");
        }
    };
    let chunk = |text: &str| {
        ContentChunk::new(ContentBlock::Text(TextContent::new(text)))
            .message_id(MessageId::from(Uuid::now_v7().simple().to_string()))
    };
    for msg in history {
        match msg.role {
            Role::User => send(SessionUpdate::UserMessageChunk(chunk(&msg.content))),
            Role::Assistant => {
                if !msg.content.is_empty() {
                    send(SessionUpdate::AgentMessageChunk(chunk(&msg.content)));
                }
                for call in &msg.tool_calls {
                    let raw_input = serde_json::from_str(&call.arguments).unwrap_or(Value::Null);
                    send(SessionUpdate::ToolCall(
                        ToolCall::new(
                            ToolCallId::from(call.id.clone()),
                            format!("Run {}", call.name),
                        )
                        .name(call.name.clone())
                        .kind(ToolKind::Other)
                        .status(ToolCallStatus::InProgress)
                        .raw_input(raw_input),
                    ));
                    if let Some(result) = results.get(&call.id) {
                        let fields = ToolCallUpdateFields::new()
                            .status(ToolCallStatus::Completed)
                            .content(vec![ToolCallContent::Content(Content::new(
                                ContentBlock::Text(TextContent::new(result)),
                            ))])
                            .raw_output(json!(result));
                        send(SessionUpdate::ToolCallUpdate(ToolCallUpdate::new(
                            ToolCallId::from(call.id.clone()),
                            fields,
                        )));
                    }
                }
            }
            // System/developer prompts and tool-result rows are not transcript
            // chunks: tool results are replayed as ToolCallUpdate above.
            Role::System | Role::Developer | Role::Tool => {}
        }
    }
}

/// Build one ACP v1 agent component for a new connection.
///
/// [`agent_client_protocol_http::AcpHttpServer`] calls this once per
/// connection. The component starts unbound: `initialize` works immediately,
/// everything else requires a successful `authenticate`. A connection can own
/// multiple sessions; each session is still claimed by at most one connection.
pub fn build_agent(server: ServerCtx) -> impl ConnectTo<Client> {
    // Per-connection binding slot: empty until `authenticate` succeeds.
    let binding: Arc<Mutex<Option<BoundApp>>> = Arc::new(Mutex::new(None));
    // Sessions this connection currently owns. A new/load adds one; delete
    // removes one; prompt/cancel must name a member.
    let owned_sessions: Arc<Mutex<HashSet<String>>> = Arc::new(Mutex::new(HashSet::new()));
    // Stable identity of this connection, used to claim sessions. Released
    // when the connection terminates so a later client can take them over.
    let owner_id = Uuid::now_v7().simple().to_string();

    let init_server = server.clone();
    let init_owner = owner_id.clone();
    let auth_server = server.clone();
    let auth_binding = binding.clone();
    let new_server = server.clone();
    let new_binding = binding.clone();
    let new_owned = owned_sessions.clone();
    let new_owner = owner_id.clone();
    let prompt_server = server.clone();
    let prompt_binding = binding.clone();
    let prompt_owned = owned_sessions.clone();
    let prompt_owner = owner_id.clone();
    let load_server = server.clone();
    let load_binding = binding.clone();
    let load_owned = owned_sessions.clone();
    let load_owner = owner_id.clone();
    let list_server = server.clone();
    let list_binding = binding.clone();
    let delete_server = server.clone();
    let delete_binding = binding.clone();
    let delete_owned = owned_sessions.clone();
    let cancel_server = server.clone();
    let cancel_binding = binding.clone();
    let cancel_owned = owned_sessions;
    let cancel_owner = owner_id;

    Agent
        .v1()
        .name("harness-agent")
        // ------------------------------------------------------------------
        // initialize (must stay reachable without authentication)
        // ------------------------------------------------------------------
        .on_receive_request(
            async move |req: InitializeRequest, responder, cx| {
                // One watcher per connection: when the driver terminates for
                // any reason, drop every session this connection claimed.
                let watcher_sessions = init_server.sessions.clone();
                let watcher_owner = init_owner.clone();
                let watcher_cx = cx.clone();
                tokio::spawn(async move {
                    watcher_cx.terminated().await;
                    watcher_sessions.release_owner(&watcher_owner).await;
                });

                let capabilities = AgentCapabilities::new()
                    .load_session(true)
                    .session_capabilities(
                        SessionCapabilities::new()
                            .list(SessionListCapabilities::new())
                            .delete(SessionDeleteCapabilities::new()),
                    )
                    .prompt_capabilities(
                        PromptCapabilities::new()
                            .image(false)
                            .audio(false)
                            .embedded_context(false),
                    );
                responder.respond(
                    InitializeResponse::new(req.protocol_version)
                        .agent_capabilities(capabilities)
                        .auth_methods(vec![AuthMethod::Agent(
                            AuthMethodAgent::new(AuthMethodId::new(AUTH_METHOD_ID), "Access token")
                                .description(
                                    "JWT obtained from the tenant server's access_token API; \
                                     travels in authenticate's _meta.accessToken",
                                ),
                        )])
                        .agent_info(Implementation::new(
                            "harness-agent",
                            env!("CARGO_PKG_VERSION"),
                        )),
                )
            },
            on_receive_request!(),
        )
        // ------------------------------------------------------------------
        // authenticate: verify the access token and bind app + subject
        // ------------------------------------------------------------------
        .on_receive_request(
            async move |req: AuthenticateRequest, responder, _cx| {
                if &*req.method_id.0 != AUTH_METHOD_ID {
                    let _ = responder.respond_with_error(
                        AgentError::Unauthenticated {
                            detail: "unknown_auth_method",
                        }
                        .into(),
                    );
                    return Ok(());
                }
                let presented = req
                    .meta
                    .as_ref()
                    .and_then(|meta| meta.get("accessToken"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if presented.is_empty() {
                    let _ = responder.respond_with_error(
                        AgentError::Unauthenticated {
                            detail: "missing_access_token",
                        }
                        .into(),
                    );
                    return Ok(());
                }
                let claims = match auth_server.verifier.verify(presented) {
                    Ok(claims) => claims,
                    Err(_) => {
                        let _ = responder.respond_with_error(
                            AgentError::Unauthenticated {
                                detail: "invalid_access_token",
                            }
                            .into(),
                        );
                        return Ok(());
                    }
                };

                // Read just this app, so a broken tenant cannot block others.
                // No cache: edits apply to the next connection without a restart.
                let loaded = match load_by_id(
                    auth_server.store.as_ref(),
                    &auth_server.limits,
                    &claims.app_id,
                )
                .await
                {
                    Ok(Some(loaded)) => loaded,
                    Ok(None) => {
                        let _ = responder.respond_with_error(
                            AgentError::Unauthenticated {
                                detail: "unknown_app",
                            }
                            .into(),
                        );
                        return Ok(());
                    }
                    Err(err) => {
                        tracing::error!(err = %err, "app lookup failed during authenticate");
                        let _ = responder
                            .respond_with_error(AgentError::AppsFile(err.to_string()).into());
                        return Ok(());
                    }
                };

                // Select this app's session engine before any session method
                // can run on this connection.
                auth_server
                    .sessions
                    .set_persistent_session(&loaded.id, loaded.persistent_session);

                // Discovery may await the provider; do it before taking the
                // binding lock so the guard is never held across an await.
                let model_window = auth_server.model_window_for(&loaded).await;

                // Check and set under one lock: concurrent authenticate requests
                // on this connection must not both bind successfully.
                let mut slot = auth_binding.lock().unwrap();
                if slot.is_some() {
                    let _ = responder.respond_with_error(
                        AgentError::Unauthenticated {
                            detail: "already_authenticated",
                        }
                        .into(),
                    );
                    return Ok(());
                }
                let bound = BoundApp::from_loaded(
                    &loaded,
                    &claims.sub,
                    auth_server.execution.clone(),
                    auth_server.tools.clone(),
                    auth_server.semaphore_for(&loaded),
                    model_window,
                );

                tracing::info!(
                    app = %bound.app_id,
                    subject = %bound.subject_id,
                    "connection authenticated"
                );
                *slot = Some(bound);

                let mut meta = serde_json::Map::new();
                meta.insert("appId".to_string(), json!(loaded.id));
                responder.respond(AuthenticateResponse::new().meta(meta))
            },
            on_receive_request!(),
        )
        // ------------------------------------------------------------------
        // session/new: add a new session to this connection's owned set
        // ------------------------------------------------------------------
        .on_receive_request(
            async move |req: NewSessionRequest, responder, _cx| {
                let _ = req;
                let Some(bound) = new_binding.lock().unwrap().clone() else {
                    let _ = responder.respond_with_error(
                        AgentError::Unauthenticated {
                            detail: "unauthenticated",
                        }
                        .into(),
                    );
                    return Ok(());
                };
                let session_id = match new_server
                    .sessions
                    .create(&bound.app_id, &bound.subject_id)
                    .await
                {
                    Ok(session_id) => session_id,
                    Err(err) => {
                        let _ = responder.respond_with_error(AgentError::from(err).into());
                        return Ok(());
                    }
                };
                if let Err(err) = new_server
                    .sessions
                    .claim_session(&bound.app_id, &bound.subject_id, &session_id, &new_owner)
                    .await
                {
                    let _ = responder.respond_with_error(AgentError::from(err).into());
                    return Ok(());
                }
                new_owned.lock().unwrap().insert(session_id.clone());
                responder.respond(NewSessionResponse::new(session_id))
            },
            on_receive_request!(),
        )
        // ------------------------------------------------------------------
        // session/list: metadata only, scoped to the bound (app, subject)
        // ------------------------------------------------------------------
        .on_receive_request(
            async move |req: ListSessionsRequest, responder, _cx| {
                let Some(bound) = list_binding.lock().unwrap().clone() else {
                    let _ = responder.respond_with_error(
                        AgentError::Unauthenticated {
                            detail: "unauthenticated",
                        }
                        .into(),
                    );
                    return Ok(());
                };
                // UUIDv7 ids are time-ordered, so the id itself is a stable
                // descending cursor. Fetch one extra row to decide whether a
                // next page exists; the ACP cursor is always the last id sent.
                let limit = LIST_SESSIONS_PAGE_SIZE + 1;
                let rows = match list_server
                    .sessions
                    .list_sessions(
                        &bound.app_id,
                        &bound.subject_id,
                        req.cursor.as_deref(),
                        limit,
                    )
                    .await
                {
                    Ok(rows) => rows,
                    Err(err) => {
                        let _ = responder
                            .respond_with_error(AgentError::Internal(err.to_string()).into());
                        return Ok(());
                    }
                };
                let has_more = rows.len() > LIST_SESSIONS_PAGE_SIZE;
                let page = if has_more {
                    &rows[..LIST_SESSIONS_PAGE_SIZE]
                } else {
                    &rows
                };
                let next_cursor = page.last().map(|row| row.session_id.clone());
                let infos = page
                    .iter()
                    .map(|row| {
                        SessionInfo::new(
                            SessionId::from(row.session_id.clone()),
                            PathBuf::from(SESSION_CWD),
                        )
                    })
                    .collect();
                let mut response = ListSessionsResponse::new(infos);
                if has_more && let Some(cursor) = next_cursor {
                    response = response.next_cursor(cursor);
                }
                responder.respond(response)
            },
            on_receive_request!(),
        )
        // ------------------------------------------------------------------
        // session/load: claim the session, replay history, add to owned set
        // ------------------------------------------------------------------
        .on_receive_request(
            async move |req: LoadSessionRequest, responder, cx| {
                let Some(bound) = load_binding.lock().unwrap().clone() else {
                    let _ = responder.respond_with_error(
                        AgentError::Unauthenticated {
                            detail: "unauthenticated",
                        }
                        .into(),
                    );
                    return Ok(());
                };
                let session_id = req.session_id.0.to_string();
                if let Err(err) = load_server
                    .sessions
                    .claim_session(&bound.app_id, &bound.subject_id, &session_id, &load_owner)
                    .await
                {
                    let _ = responder.respond_with_error(AgentError::from(err).into());
                    return Ok(());
                }
                let Some((history, _checkpoint)) = load_server
                    .sessions
                    .snapshot(&bound.app_id, &bound.subject_id, &session_id)
                    .await
                else {
                    let _ = responder
                        .respond_with_error(AgentError::SessionNotFound(session_id).into());
                    return Ok(());
                };
                load_owned.lock().unwrap().insert(session_id);
                replay_history(&cx, &req.session_id, &history);
                responder.respond(LoadSessionResponse::new())
            },
            on_receive_request!(),
        )
        // ------------------------------------------------------------------
        // session/delete: soft-delete an idle session of the bound (app, subject)
        // ------------------------------------------------------------------
        .on_receive_request(
            async move |req: DeleteSessionRequest, responder, _cx| {
                let Some(bound) = delete_binding.lock().unwrap().clone() else {
                    let _ = responder.respond_with_error(
                        AgentError::Unauthenticated {
                            detail: "unauthenticated",
                        }
                        .into(),
                    );
                    return Ok(());
                };
                let session_id = req.session_id.0.to_string();
                match delete_server
                    .sessions
                    .delete_session(&bound.app_id, &bound.subject_id, &session_id)
                    .await
                {
                    Ok(true) => {
                        delete_owned.lock().unwrap().remove(&session_id);
                        responder.respond(DeleteSessionResponse::new())
                    }
                    Ok(false) => {
                        let _ = responder
                            .respond_with_error(AgentError::SessionNotFound(session_id).into());
                        Ok(())
                    }
                    Err(err) => {
                        let _ = responder.respond_with_error(AgentError::from(err).into());
                        Ok(())
                    }
                }
            },
            on_receive_request!(),
        )
        // ------------------------------------------------------------------
        // session/prompt: any session owned by this connection
        // ------------------------------------------------------------------
        .on_receive_request(
            async move |req: PromptRequest, responder, cx| {
                let Some(bound) = prompt_binding.lock().unwrap().clone() else {
                    let _ = responder.respond_with_error(
                        AgentError::Unauthenticated {
                            detail: "unauthenticated",
                        }
                        .into(),
                    );
                    return Ok(());
                };
                let text = extract_prompt_text(&req.prompt);
                if text.trim().is_empty() {
                    let _ = responder.respond_with_error(AgentError::EmptyPrompt.into());
                    return Ok(());
                }
                let session_id = req.session_id.0.to_string();
                // The connection must own the named session; no single-session
                // binding, but sessions are still exclusive across connections.
                {
                    let owned = prompt_owned.lock().unwrap();
                    if !owned.contains(&session_id) {
                        let _ = responder
                            .respond_with_error(AgentError::SessionNotFound(session_id).into());
                        return Ok(());
                    }
                }
                if let Err(err) = prompt_server
                    .sessions
                    .claim_session(&bound.app_id, &bound.subject_id, &session_id, &prompt_owner)
                    .await
                {
                    let _ = responder.respond_with_error(AgentError::from(err).into());
                    return Ok(());
                }
                let turn = match prompt_server
                    .sessions
                    .begin_turn(&bound.app_id, &bound.subject_id, &session_id)
                    .await
                {
                    Ok(turn) => turn,
                    Err(err) => {
                        let _ = responder.respond_with_error(AgentError::from(err).into());
                        return Ok(());
                    }
                };
                let token = turn.token().clone();

                let task_cx = cx.clone();
                let task_bound = bound.clone();
                let task_sessions = prompt_server.sessions.clone();
                let task_app_id = bound.app_id.clone();
                let task_subject_id = bound.subject_id.clone();
                let task_session_id = session_id.clone();
                let task_turn = turn.clone();
                let task_token = token.clone();
                let (outcome_tx, outcome_rx) = tokio::sync::oneshot::channel();

                // Keep the turn task alive after its connection disappears so
                // cancellation can propagate through tools and their backends
                // before the session slot becomes reusable.
                tokio::spawn(async move {
                    let mut guard = TurnGuard {
                        token: task_token.clone(),
                        sessions: task_sessions.clone(),
                        app_id: task_app_id.clone(),
                        subject_id: task_subject_id.clone(),
                        session_id: task_session_id.clone(),
                        turn: task_turn.clone(),
                        active: true,
                    };
                    let outcome = turn::run_turn(
                        &task_cx,
                        &task_sessions,
                        &task_subject_id,
                        &task_session_id,
                        &text,
                        &task_bound,
                        task_turn.turn_id(),
                        task_token,
                    )
                    .await;
                    task_sessions
                        .end_turn(&task_app_id, &task_subject_id, &task_session_id, &task_turn)
                        .await;
                    guard.disarm();
                    let _ = outcome_tx.send(outcome);
                });

                // The HTTP transport can drop the ACP driver before it marks
                // the connection as closing. Keep the responder outside the
                // driver's task queue so that teardown cannot drop it unanswered.
                let mut cancel_guard = CancelOnDrop {
                    token,
                    active: true,
                };
                tokio::spawn(async move {
                    let outcome = tokio::select! {
                        biased;
                        _ = cx.terminated() => {
                            // The turn worker retains the slot until cleanup.
                            cancel_guard.token.cancel();
                            cancel_guard.disarm();
                            let _ = responder.respond(PromptResponse::new(
                                turn::TurnOutcome::Cancelled.to_stop_reason(),
                            ));
                            return;
                        }
                        outcome = outcome_rx => outcome,
                    };
                    let outcome = match outcome {
                        Ok(outcome) => outcome,
                        Err(_) => Err(AgentError::Internal(
                            "turn task terminated unexpectedly".into(),
                        )),
                    };
                    cancel_guard.disarm();
                    let result = match outcome {
                        Ok(outcome) => {
                            let mut response =
                                PromptResponse::new(outcome.outcome.to_stop_reason());
                            if let Some(usage) = outcome.usage {
                                // Standard ACP `Usage` (unstable capability).
                                response =
                                    response.usage(agent_client_protocol::v1::schema::Usage::new(
                                        usage.total_tokens,
                                        usage.input_tokens,
                                        usage.output_tokens,
                                    ));
                                // Model is not part of `Usage`; `_meta` is the
                                // protocol's reserved extension point for it.
                                if let Some(model) = usage.model {
                                    let mut meta = serde_json::Map::new();
                                    meta.insert("model".to_string(), json!(model));
                                    response = response.meta(meta);
                                }
                            }
                            responder.respond(response)
                        }
                        Err(err) => responder.respond_with_error(err.into()),
                    };
                    if let Err(err) = result {
                        tracing::warn!(err = ?err, "failed to answer session/prompt");
                    }
                });
                Ok(())
            },
            on_receive_request!(),
        )
        // ------------------------------------------------------------------
        // session/cancel (unauthenticated connections: no-op)
        // ------------------------------------------------------------------
        .on_receive_notification(
            async move |notif: CancelNotification, _cx| {
                let bound = cancel_binding.lock().unwrap().clone();
                if let Some(bound) = bound {
                    let owned = cancel_owned
                        .lock()
                        .unwrap()
                        .contains(notif.session_id.0.as_ref());
                    if !owned
                        || !cancel_server
                            .sessions
                            .is_owner(
                                &bound.app_id,
                                &bound.subject_id,
                                &notif.session_id.0,
                                &cancel_owner,
                            )
                            .await
                    {
                        return Ok(());
                    }
                    let cancelled = cancel_server
                        .sessions
                        .cancel(&bound.app_id, &bound.subject_id, &notif.session_id.0)
                        .await;
                    tracing::debug!(
                        app = %bound.app_id,
                        session = %notif.session_id,
                        cancelled,
                        "session/cancel received"
                    );
                }
                Ok(())
            },
            on_receive_notification!(),
        )
}

/// Concatenate the text blocks of a prompt (images/audio/embedded resources
/// are not advertised capabilities, so anything else is ignored).
fn extract_prompt_text(blocks: &[ContentBlock]) -> String {
    blocks
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Text(text) => Some(text.text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_client_protocol::v1::schema::TextContent;

    #[test]
    fn initialize_response_carries_access_token_auth_method_on_the_wire() {
        let resp = InitializeResponse::new(agent_client_protocol::schema::ProtocolVersion::V1)
            .auth_methods(vec![AuthMethod::Agent(AuthMethodAgent::new(
                AuthMethodId::new("access-token"),
                "Access token",
            ))]);
        let json = serde_json::to_value(&resp).unwrap();
        let methods = json["authMethods"]
            .as_array()
            .expect("authMethods should be an array");
        assert_eq!(methods.len(), 1, "{json}");
        assert_eq!(methods[0]["id"], json!("access-token"));
        assert_eq!(methods[0]["name"], json!("Access token"));
    }

    #[test]
    fn load_session_request_requires_mcp_servers_field() {
        // The SDK schema does not mark `mcpServers` as serde-default: clients
        // must send it (an empty array is enough).
        assert!(
            serde_json::from_value::<LoadSessionRequest>(json!({
                "sessionId": "s",
                "cwd": "/"
            }))
            .is_err()
        );
        assert!(
            serde_json::from_value::<LoadSessionRequest>(json!({
                "sessionId": "s",
                "cwd": "/",
                "mcpServers": []
            }))
            .is_ok()
        );
    }

    #[test]
    fn prompt_text_joins_text_blocks_only() {
        let blocks = vec![
            ContentBlock::Text(TextContent::new("hello")),
            ContentBlock::Text(TextContent::new("world")),
        ];
        assert_eq!(extract_prompt_text(&blocks), "hello\nworld");
    }

    #[test]
    fn empty_prompt_has_no_text() {
        assert_eq!(extract_prompt_text(&[]), "");
    }
}
