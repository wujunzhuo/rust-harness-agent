//! ACP v1 agent wiring: multi-tenant, `access_token`-gated.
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

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use agent_client_protocol::v1::ConnectionTo;
use agent_client_protocol::v1::schema::{
    AgentCapabilities, AuthMethod, AuthMethodAgent, AuthMethodId, AuthenticateRequest,
    AuthenticateResponse, CancelNotification, Content, ContentBlock, ContentChunk,
    DeleteSessionRequest, DeleteSessionResponse, ImageContent, Implementation, InitializeRequest,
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
use serde_json::{Map, Value, json};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::agent_config::{LoadedAgent, load_by_id};
use crate::agent_profile::AgentProfileResolver;
use crate::auth::{AuthContext, TokenVerifier};
use crate::config::{AgentConfig, ServerLimits};
use crate::context::{ChatMessage, ImageRef, Role};
use crate::error::AgentError;
use crate::execution::{ExecutionBackend, SubprocessBackend};
use crate::llm::LlmClient;
use crate::model_limits::{DefaultModelLimits, ModelLimits};
use crate::session::{SessionCloseHook, SessionRegistry};
use crate::store::{MemorySessionStore, SessionStore};
use crate::tool::{EmptyToolFactory, ToolFactory, ToolRegistry};
use crate::turn;

/// The only auth method advertised in `initialize` and expected in
/// `authenticate`. The JWT access token travels in `_meta.accessToken`.
pub const AUTH_METHOD_ID: &str = "access-token";

/// All sessions share this sentinel cwd: the agent has no workdir.
const SESSION_CWD: &str = "/";
/// Page size for `session/list`. One extra row is read to detect `nextCursor`.
const LIST_SESSIONS_PAGE_SIZE: usize = 100;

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

/// Fires the turn's cancellation token when dropped.
///
/// On connection teardown the guard requests cancellation and schedules
/// slot cleanup; normal cancellation waits for backend cleanup before release.
struct TurnGuard {
    token: CancellationToken,
    sessions: SessionRegistry,
    agent_id: String,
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
        let agent_id = self.agent_id.clone();
        let subject_id = self.subject_id.clone();
        let session_id = self.session_id.clone();
        let turn = self.turn.clone();
        tokio::spawn(async move {
            sessions
                .end_turn(&agent_id, &subject_id, &session_id, &turn)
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
    let image_blocks = |msg: &ChatMessage| -> Vec<ContentBlock> {
        msg.images
            .iter()
            .map(|image| {
                ContentBlock::Image(
                    ImageContent::new("AA==", image.mime.clone()).uri(image.url.clone()),
                )
            })
            .collect()
    };
    for msg in history {
        match msg.role {
            Role::User => {
                if !msg.content.is_empty() {
                    send(SessionUpdate::UserMessageChunk(chunk(&msg.content)));
                }
                for block in image_blocks(msg) {
                    send(SessionUpdate::UserMessageChunk(
                        ContentChunk::new(block)
                            .message_id(MessageId::from(Uuid::now_v7().simple().to_string())),
                    ));
                }
            }
            Role::Assistant => {
                if !msg.content.is_empty() {
                    send(SessionUpdate::AgentMessageChunk(chunk(&msg.content)));
                }
                for block in image_blocks(msg) {
                    send(SessionUpdate::AgentMessageChunk(
                        ContentChunk::new(block)
                            .message_id(MessageId::from(Uuid::now_v7().simple().to_string())),
                    ));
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
                            .image(true)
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
        // authenticate: verify the access token and bind agent + subject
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

                // Read just this agent, so a broken tenant cannot block others.
                // No cache: edits apply to the next connection without a restart.
                let auth = AuthContext::from_claims(&claims);
                let loaded = match load_by_id(
                    auth_server.store.as_ref(),
                    &auth_server.limits,
                    auth_server.model_limits.as_ref(),
                    &auth,
                )
                .await
                {
                    Ok(Some(loaded)) => loaded,
                    Ok(None) => {
                        let _ = responder.respond_with_error(
                            AgentError::Unauthenticated {
                                detail: "unknown_agent",
                            }
                            .into(),
                        );
                        return Ok(());
                    }
                    Err(err) => {
                        tracing::error!(err = %err, "agent lookup failed during authenticate");
                        let _ = responder
                            .respond_with_error(AgentError::AgentProfileError(err.to_string()).into());
                        return Ok(());
                    }
                };

                // Select this agent's session engine before any session method
                // can run on this connection.
                auth_server
                    .sessions
                    .set_persistent_session(&loaded.agent_id, loaded.persistent_session);

                // Build before taking the binding lock: assembling tools may
                // await a remote catalog, and no lock may be held across it.
                let bound = match BoundApp::from_loaded(
                    &loaded,
                    &auth,
                    auth_server.execution.clone(),
                    auth_server.tools.clone(),
                    auth_server.semaphore_for(&loaded),
                    (auth_server.tool_metadata)(&auth),
                )
                .await
                {
                    Ok(bound) => bound,
                    Err(err) => {
                        let _ = responder.respond_with_error(AgentError::Tools(err).into());
                        return Ok(());
                    }
                };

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

                tracing::info!(
                    agent = %bound.agent_id,
                    subject = %bound.subject_id,
                    "connection authenticated"
                );
                *slot = Some(bound);

                let mut meta = serde_json::Map::new();
                meta.insert("agentId".to_string(), json!(loaded.agent_id));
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
                    .create(&bound.agent_id, &bound.subject_id)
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
                    .claim_session(&bound.agent_id, &bound.subject_id, &session_id, &new_owner)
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
        // session/list: metadata only, scoped to the bound (agent, subject)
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
                        &bound.agent_id,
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
                    .claim_session(&bound.agent_id, &bound.subject_id, &session_id, &load_owner)
                    .await
                {
                    let _ = responder.respond_with_error(AgentError::from(err).into());
                    return Ok(());
                }
                let Some((history, _checkpoint)) = load_server
                    .sessions
                    .snapshot(&bound.agent_id, &bound.subject_id, &session_id)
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
        // session/delete: soft-delete an idle session of the bound (agent, subject)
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
                    .delete_session(&bound.agent_id, &bound.subject_id, &session_id)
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
                let (text, images) = extract_prompt_content(&req.prompt);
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
                    .claim_session(&bound.agent_id, &bound.subject_id, &session_id, &prompt_owner)
                    .await
                {
                    let _ = responder.respond_with_error(AgentError::from(err).into());
                    return Ok(());
                }
                let turn = match prompt_server
                    .sessions
                    .begin_turn(&bound.agent_id, &bound.subject_id, &session_id)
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
                let task_agent_id = bound.agent_id.clone();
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
                        agent_id: task_agent_id.clone(),
                        subject_id: task_subject_id.clone(),
                        session_id: task_session_id.clone(),
                        turn: task_turn.clone(),
                        active: true,
                    };
                    let notify_session_id = task_session_id.clone();
                    let notify: turn::TurnNotifier = Arc::new(move |update: SessionUpdate| {
                        let notification = SessionNotification::new(notify_session_id.clone(), update);
                        if let Err(err) = task_cx.send_notification(notification) {
                            tracing::warn!(err = ?err, "failed to send session/update notification");
                        }
                    });
                    let outcome = turn::run_turn(
                        &notify,
                        &task_sessions,
                        &task_subject_id,
                        &task_session_id,
                        &text,
                        images.clone(),
                        &task_bound,
                        task_turn.turn_id(),
                        task_token,
                    )
                    .await;
                    task_sessions
                        .end_turn(&task_agent_id, &task_subject_id, &task_session_id, &task_turn)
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
                                &bound.agent_id,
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
                        .cancel(&bound.agent_id, &bound.subject_id, &notif.session_id.0)
                        .await;
                    tracing::debug!(
                        agent = %bound.agent_id,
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

/// Split a prompt into text and image references. ACP image blocks carry
/// base64 in `data`; we treat `uri` as authoritative and ignore `data`.
fn extract_prompt_content(blocks: &[ContentBlock]) -> (String, Vec<ImageRef>) {
    let text = blocks
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Text(text) => Some(text.text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n");
    let images = blocks
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Image(image) => {
                let url = image.uri.as_ref()?;
                if url.is_empty() {
                    return None;
                }
                Some(ImageRef {
                    url: url.clone(),
                    mime: image.mime_type.clone(),
                })
            }
            _ => None,
        })
        .collect();
    (text, images)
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
        assert_eq!(extract_prompt_content(&blocks).0, "hello\nworld");
    }

    #[test]
    fn empty_prompt_has_no_text() {
        assert_eq!(extract_prompt_content(&[]).0, "");
    }
}
