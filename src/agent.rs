//! ACP v1 agent wiring: multi-tenant, `authenticate`-gated.
//!
//! Architecture: one agent component per connection, all sharing a
//! [`ServerCtx`]. A connection starts unbound; `initialize` is reachable
//! without auth (it advertises the `app-api-key` method), and `authenticate`
//! resolves the connection's app from the config file and fills a per-connection
//! `Mutex<Option<BoundApp>>` slot. Every session method reads that slot and
//! answers `auth_required` when it is empty. Sessions live in the process-level
//! [`SessionRegistry`] (keyed by app), not in the binding, so they survive
//! disconnects. The SDK's factory builds the component before any message
//! arrives, which is why the binding is a mutable slot rather than a parameter.
//!
//! Unregistered methods (`session/load`, MCP, permissions, ...) get the SDK's
//! standard `Method not found`, matching the advertised capabilities. See the
//! README for the method surface and wire format.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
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
    Agent, Client, ConnectTo, Error as RpcError, on_receive_notification, on_receive_request,
};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::app::AppRegistry;
use crate::config::{AppConfig, ServerLimits};
use crate::context::{ChatMessage, Role};
use crate::error::AgentError;
use crate::execution::{ExecutionBackend, SubprocessBackend};
use crate::llm::LlmClient;
use crate::session::{SessionError, SessionRegistry};
use crate::store::{SqliteStore, Store, utc_from_millis};
use crate::tool::ToolRegistry;
use crate::turn;

/// The only auth method advertised in `initialize` and expected in
/// `authenticate`. The app's shared secret travels in `_meta.apiKey`.
pub const AUTH_METHOD_ID: &str = "app-api-key";

/// Page size for `session/list`.
const SESSION_LIST_LIMIT: usize = 50;

/// All sessions share this sentinel cwd: the agent has no workdir.
const SESSION_CWD: &str = "/";

/// Parse the opaque `session/list` cursor: `<last_seen_ms>:<session_id>`.
fn parse_session_cursor(cursor: &str) -> Option<(i64, &str)> {
    let (ms, id) = cursor.split_once(':')?;
    let ms = ms.parse::<i64>().ok()?;
    (!id.is_empty()).then_some((ms, id))
}

/// Per-app shared tool concurrency limiter.
type AppSemaphoreRegistry = Arc<Mutex<HashMap<String, (usize, Arc<tokio::sync::Semaphore>)>>>;

/// Process-level state shared by every connection's agent component.
#[derive(Clone)]
pub struct ServerCtx {
    /// SQLite store holding apps and sessions. The apps table is re-read on
    /// every `authenticate`, so edits apply to the next connection.
    pub store: Arc<dyn Store>,
    /// Process-level session registry (app-scoped keys, TTL expiry).
    pub sessions: SessionRegistry,
    /// How long an idle session survives before the GC drops it.
    pub session_ttl: Duration,
    /// Server-enforced budgets and limits, applied to every app.
    pub limits: ServerLimits,
    /// Backend implementation for shell command tools.
    pub execution: Arc<dyn ExecutionBackend>,
    /// Shared semaphore registry keyed by app id.
    tool_semaphores: AppSemaphoreRegistry,
}

impl ServerCtx {
    pub fn new(session_ttl: Duration) -> Self {
        Self::with_store(SqliteStore::memory(), session_ttl)
    }

    /// Use a shared store backend (tests and direct wiring).
    pub fn with_store(store: Arc<dyn Store>, session_ttl: Duration) -> Self {
        Self::with_store_and_limits(store, session_ttl, ServerLimits::default())
    }

    /// Use explicit server limits (tests and future server-side tiers).
    pub fn with_store_and_limits(
        store: Arc<dyn Store>,
        session_ttl: Duration,
        limits: ServerLimits,
    ) -> Self {
        Self {
            sessions: SessionRegistry::with_store(store.clone()),
            session_ttl,
            limits,
            store,
            execution: Arc::new(SubprocessBackend),
            tool_semaphores: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// Production wiring: one SQLite file shared by apps and sessions.
    pub fn open(session_ttl: Duration, db_path: &Path) -> Result<Self, SessionError> {
        let sessions = SessionRegistry::open(db_path)?;
        Ok(Self::with_store(sessions.store(), session_ttl))
    }

    pub fn with_execution(mut self, execution: Arc<dyn ExecutionBackend>) -> Self {
        self.execution = execution;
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
}

/// Per-app runtime state, built when a connection authenticates (from the
/// config file contents at that moment).
#[derive(Clone)]
pub struct AppState {
    /// LLM provider client for this app.
    pub llm: LlmClient,
    /// This app's runtime configuration.
    pub config: Arc<AppConfig>,
}

/// The app a connection is bound to, resolved at `authenticate`.
#[derive(Clone)]
pub struct BoundApp {
    /// Tenant id; namespaces this connection's sessions.
    pub app_id: String,
    /// Per-app LLM client + config.
    pub state: AppState,
    /// This app's tool registry, shared across its sessions; the per-turn
    /// working directory comes from the session, not from here.
    pub tools: Arc<ToolRegistry>,
    /// Backend used by command-execution tools.
    pub execution: Arc<dyn ExecutionBackend>,
    /// Process-local per-app limit shared across authenticated connections.
    pub tool_semaphore: Arc<tokio::sync::Semaphore>,
}

impl BoundApp {
    fn from_loaded(
        loaded: &crate::app::LoadedApp,
        execution: Arc<dyn ExecutionBackend>,
        tool_semaphore: Arc<tokio::sync::Semaphore>,
    ) -> Self {
        let config = Arc::new(loaded.config.clone());
        Self {
            app_id: loaded.id.clone(),
            state: AppState {
                llm: LlmClient::new(&config),
                config: config.clone(),
            },
            tools: Arc::new(ToolRegistry::with_builtins()),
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
        let session_id = self.session_id.clone();
        let turn = self.turn.clone();
        tokio::spawn(async move {
            sessions.end_turn(&app_id, &session_id, &turn).await;
        });
    }
}

/// Cancels the detached turn when the owning connection task goes away.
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
/// everything else requires a successful `authenticate`, which resolves the
/// connection's app from the config file and fills the connection's binding
/// slot. Each connection gets its **own** [`ToolRegistry`] (per-app isolation
/// — registries are never shared).
pub fn build_agent(server: ServerCtx) -> impl ConnectTo<Client> {
    // Per-connection binding slot: empty until `authenticate` succeeds.
    let binding: Arc<Mutex<Option<BoundApp>>> = Arc::new(Mutex::new(None));
    // One session per connection: set by authenticate (_meta.sessionId) or by
    // the first session/new. prompt/cancel must name this exact session.
    let session_binding: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    // Stable identity of this connection, used to claim sessions. Released
    // when the connection terminates so a later client can take them over.
    let owner_id = Uuid::now_v7().simple().to_string();

    let init_server = server.clone();
    let init_owner = owner_id.clone();
    let auth_server = server.clone();
    let auth_binding = binding.clone();
    let auth_session = session_binding.clone();
    let auth_owner = owner_id.clone();
    let new_server = server.clone();
    let new_binding = binding.clone();
    let new_session_binding = session_binding.clone();
    let new_owner = owner_id.clone();
    let prompt_server = server.clone();
    let prompt_binding = binding.clone();
    let prompt_session_binding = session_binding.clone();
    let prompt_owner = owner_id.clone();
    let load_server = server.clone();
    let load_binding = binding.clone();
    let load_session_binding = session_binding.clone();
    let load_owner = owner_id.clone();
    let list_server = server.clone();
    let list_binding = binding.clone();
    let delete_server = server.clone();
    let delete_binding = binding.clone();
    let delete_session_binding = session_binding.clone();
    let delete_owner = owner_id.clone();
    let cancel_server = server.clone();
    let cancel_binding = binding.clone();
    let cancel_session_binding = session_binding;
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

                // Protocol version: the v1 builder already rejects anything
                // else, so echoing the requested version is always v1.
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
                            AuthMethodAgent::new(AuthMethodId::new(AUTH_METHOD_ID), "App API key")
                                .description(
                                    "Identifies the tenant app; the shared secret \
                                 travels in authenticate's _meta.apiKey",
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
        // authenticate: resolve this connection's app, fill the binding slot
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
                // The app's shared secret arrives in `_meta.apiKey` (ACP
                // reserves `_meta` for exactly this kind of extension).
                let presented = req
                    .meta
                    .as_ref()
                    .and_then(|meta| meta.get("apiKey"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if presented.is_empty() {
                    let _ = responder.respond_with_error(
                        AgentError::Unauthenticated {
                            detail: "missing_api_key",
                        }
                        .into(),
                    );
                    return Ok(());
                }

                // Re-read the app table now: hot reload — edits apply to the
                // next connection without a restart.
                let registry = match AppRegistry::load_store_with_limits(
                    auth_server.store.as_ref(),
                    &auth_server.limits,
                )
                .await
                {
                    Ok(registry) => registry,
                    Err(err) => {
                        tracing::error!(err = %err, "config load failed during authenticate");
                        let _ = responder
                            .respond_with_error(AgentError::AppsFile(err.to_string()).into());
                        return Ok(());
                    }
                };
                let Some(loaded) = registry.find_by_api_key(presented) else {
                    let _ = responder.respond_with_error(
                        AgentError::Unauthenticated {
                            detail: "invalid_api_key",
                        }
                        .into(),
                    );
                    return Ok(());
                };

                // One binding per connection: a second `authenticate` (even
                // with a valid API key) is rejected.
                {
                    let slot = auth_binding.lock().unwrap();
                    if slot.is_some() {
                        let _ = responder.respond_with_error(
                            AgentError::Unauthenticated {
                                detail: "already_authenticated",
                            }
                            .into(),
                        );
                        return Ok(());
                    }
                }
                let bound = BoundApp::from_loaded(
                    loaded,
                    auth_server.execution.clone(),
                    auth_server.semaphore_for(loaded),
                );

                // `_meta.sessionId` asks to take over an existing session. If
                // another connection still holds it, reject so the client can
                // create a new session instead of blending two conversations.
                if let Some(session_id) = req
                    .meta
                    .as_ref()
                    .and_then(|meta| meta.get("sessionId"))
                    .and_then(Value::as_str)
                    .filter(|id| !id.is_empty())
                {
                    if let Err(err) = auth_server
                        .sessions
                        .claim_session(&bound.app_id, session_id, &auth_owner)
                        .await
                    {
                        let _ = responder.respond_with_error(AgentError::from(err).into());
                        return Ok(());
                    }
                    *auth_session.lock().unwrap() = Some(session_id.to_string());
                }

                tracing::info!(app = %bound.app_id, "connection authenticated");
                *auth_binding.lock().unwrap() = Some(bound);

                let mut meta = serde_json::Map::new();
                meta.insert("appId".to_string(), json!(loaded.id));
                responder.respond(AuthenticateResponse::new().meta(meta))
            },
            on_receive_request!(),
        )
        // ------------------------------------------------------------------
        // session/new
        // ------------------------------------------------------------------
        .on_receive_request(
            async move |req: NewSessionRequest, responder, _cx| {
                // v1 ignores `cwd` and `mcpServers`: sessions are plain
                // in-memory conversations under the bound app.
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
                let session_id = match new_server.sessions.create(&bound.app_id).await {
                    Ok(session_id) => session_id,
                    Err(err) => {
                        let _ = responder.respond_with_error(AgentError::from(err).into());
                        return Ok(());
                    }
                };
                if let Err(err) = new_server
                    .sessions
                    .claim_session(&bound.app_id, &session_id, &new_owner)
                    .await
                {
                    let _ = responder.respond_with_error(AgentError::from(err).into());
                    return Ok(());
                }
                // A new session explicitly replaces this connection's binding.
                let previous = {
                    let mut bound_session = new_session_binding.lock().unwrap();
                    bound_session.replace(session_id.clone())
                };
                if let Some(old) = previous {
                    new_server
                        .sessions
                        .release_session(&bound.app_id, &old, &new_owner)
                        .await;
                }
                responder.respond(NewSessionResponse::new(session_id))
            },
            on_receive_request!(),
        )
        // ------------------------------------------------------------------
        // session/list: metadata only, app-scoped, newest first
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
                let cursor = match req.cursor.as_deref() {
                    Some(raw) => match parse_session_cursor(raw) {
                        Some(parsed) => Some(parsed),
                        None => {
                            let _ = responder.respond_with_error(
                                RpcError::invalid_params().data("invalid session/list cursor"),
                            );
                            return Ok(());
                        }
                    },
                    None => None,
                };
                let mut rows = match list_server
                    .store
                    .list_sessions(&bound.app_id, cursor, SESSION_LIST_LIMIT + 1)
                    .await
                {
                    Ok(rows) => rows,
                    Err(err) => {
                        let _ = responder
                            .respond_with_error(AgentError::Internal(err.to_string()).into());
                        return Ok(());
                    }
                };
                let has_more = rows.len() > SESSION_LIST_LIMIT;
                if has_more {
                    rows.truncate(SESSION_LIST_LIMIT);
                }
                let next_cursor = has_more.then(|| {
                    let last = rows.last().expect("page is non-empty");
                    format!("{}:{}", last.last_seen_ms, last.session_id)
                });
                let infos = rows
                    .into_iter()
                    .map(|row| {
                        SessionInfo::new(
                            SessionId::from(row.session_id),
                            PathBuf::from(SESSION_CWD),
                        )
                        .updated_at(utc_from_millis(row.last_seen_ms))
                    })
                    .collect();
                responder.respond(ListSessionsResponse::new(infos).next_cursor(next_cursor))
            },
            on_receive_request!(),
        )
        // ------------------------------------------------------------------
        // session/load: claim the session, replay history, then bind it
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
                    .claim_session(&bound.app_id, &session_id, &load_owner)
                    .await
                {
                    let _ = responder.respond_with_error(AgentError::from(err).into());
                    return Ok(());
                }
                // Loading a session replaces this connection's binding, just
                // like session/new. The old claim is released after the new
                // one succeeds.
                let previous = {
                    let mut slot = load_session_binding.lock().unwrap();
                    slot.replace(session_id.clone())
                };
                if let Some(old) = previous.filter(|old| old != &session_id) {
                    load_server
                        .sessions
                        .release_session(&bound.app_id, &old, &load_owner)
                        .await;
                }
                let Some((history, _checkpoint)) = load_server
                    .sessions
                    .snapshot_without_touch(&bound.app_id, &session_id)
                    .await
                else {
                    let _ = responder
                        .respond_with_error(AgentError::SessionNotFound(session_id).into());
                    return Ok(());
                };
                replay_history(&cx, &req.session_id, &history);
                responder.respond(LoadSessionResponse::new())
            },
            on_receive_request!(),
        )
        // ------------------------------------------------------------------
        // session/delete: soft-delete any session of the bound app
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
                    .delete_session(&bound.app_id, &session_id, &delete_owner)
                    .await
                {
                    Ok(true) => {
                        // Deleting the currently bound session leaves the
                        // connection unbound; the client picks another one.
                        let mut slot = delete_session_binding.lock().unwrap();
                        if slot.as_deref() == Some(session_id.as_str()) {
                            *slot = None;
                        }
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
        // session/prompt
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

                // One connection, one session: a prompt may only name the
                // session this connection claimed at authenticate/new.
                match prompt_session_binding.lock().unwrap().clone() {
                    None => {
                        let _ = responder.respond_with_error(
                            AgentError::SessionNotFound(req.session_id.0.to_string()).into(),
                        );
                        return Ok(());
                    }
                    Some(bound) if bound.as_str() != &*req.session_id.0 => {
                        let _ =
                            responder.respond_with_error(AgentError::SessionAlreadyBound.into());
                        return Ok(());
                    }
                    Some(_) => {}
                }

                // Sessions are owned by one connection at a time, so a second
                // client cannot append to a conversation it does not own.
                if let Err(err) = prompt_server
                    .sessions
                    .claim_session(&bound.app_id, &req.session_id.0, &prompt_owner)
                    .await
                {
                    let _ = responder.respond_with_error(AgentError::from(err).into());
                    return Ok(());
                }

                // Claim the session's turn slot (rejects concurrent prompts).
                let turn = match prompt_server
                    .sessions
                    .begin_turn(&bound.app_id, &req.session_id.0)
                    .await
                {
                    Ok(turn) => turn,
                    Err(err) => {
                        let _ = responder.respond_with_error(AgentError::from(err).into());
                        return Ok(());
                    }
                };
                let token = turn.token().clone();
                let session_id = req.session_id.0.to_string();

                let task_cx = cx.clone();
                let task_bound = bound.clone();
                let task_sessions = prompt_server.sessions.clone();
                let task_app_id = bound.app_id.clone();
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
                        session_id: task_session_id.clone(),
                        turn: task_turn.clone(),
                        active: true,
                    };
                    let outcome = turn::run_turn(
                        &task_cx,
                        &task_sessions,
                        &task_session_id,
                        &text,
                        &task_bound,
                        task_turn.turn_id(),
                        task_token,
                    )
                    .await;
                    task_sessions
                        .end_turn(&task_app_id, &task_session_id, &task_turn)
                        .await;
                    guard.disarm();
                    let _ = outcome_tx.send(outcome);
                });

                // This connection-scoped waiter can be aborted on disconnect.
                // Its guard cancels the detached turn but never frees its slot.
                let wait_token = token.clone();
                let spawned = cx.spawn(async move {
                    let mut cancel_guard = CancelOnDrop {
                        token: wait_token,
                        active: true,
                    };
                    let outcome = match outcome_rx.await {
                        Ok(outcome) => outcome,
                        Err(_) => Err(AgentError::Internal(
                            "turn task terminated unexpectedly".into(),
                        )),
                    };
                    cancel_guard.disarm();
                    let result = match outcome {
                        Ok(outcome) => {
                            responder.respond(PromptResponse::new(outcome.to_stop_reason()))
                        }
                        Err(err) => responder.respond_with_error(err.into()),
                    };
                    if let Err(err) = result {
                        tracing::warn!(err = ?err, "failed to answer session/prompt");
                    }
                    Ok(())
                });
                if spawned.is_err() {
                    // Dropping the waiter future fires its cancellation guard.
                }
                Ok(())
            },
            on_receive_request!(),
        )
        // ------------------------------------------------------------------
        // session/cancel (unauthenticated connections: no-op)
        // ------------------------------------------------------------------
        .on_receive_notification(
            async move |notif: CancelNotification, _cx| {
                // Bind before the `if`: a MutexGuard created in an `if let`
                // scrutinee would live across the `.await` below (not Send).
                let bound = cancel_binding.lock().unwrap().clone();
                if let Some(bound) = bound {
                    let is_bound = cancel_session_binding.lock().unwrap().as_deref()
                        == Some(&*notif.session_id.0);
                    if !is_bound
                        || !cancel_server
                            .sessions
                            .is_owner(&bound.app_id, &notif.session_id.0, &cancel_owner)
                            .await
                    {
                        return Ok(());
                    }
                    let cancelled = cancel_server
                        .sessions
                        .cancel(&bound.app_id, &notif.session_id.0)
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
    fn initialize_response_carries_auth_method_on_the_wire() {
        let resp = InitializeResponse::new(agent_client_protocol::schema::ProtocolVersion::V1)
            .auth_methods(vec![AuthMethod::Agent(AuthMethodAgent::new(
                AuthMethodId::new("app-api-key"),
                "App API key",
            ))]);
        let json = serde_json::to_value(&resp).unwrap();
        let methods = json["authMethods"]
            .as_array()
            .expect("authMethods should be an array");
        assert_eq!(methods.len(), 1, "{json}");
        assert_eq!(methods[0]["id"], json!("app-api-key"));
        assert_eq!(methods[0]["name"], json!("App API key"));
    }

    #[test]
    fn load_session_request_requires_mcp_servers_field() {
        // The SDK schema does not mark `mcpServers` as serde-default: clients
        // must send it (an empty array is enough). The demo UI used to omit it
        // and every session/load was rejected with -32602.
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
