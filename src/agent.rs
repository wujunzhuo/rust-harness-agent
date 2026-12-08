//! ACP v1 agent wiring: multi-tenant, `authenticate`-gated.
//!
//! Method surface:
//!
//! | Method              | Behavior                                              |
//! |---------------------|-------------------------------------------------------|
//! | `initialize`        | protocol v1; `loadSession: false`, all prompt         |
//! |                     | capabilities false; advertises the `app-token` auth   |
//! |                     | method. Reachable **without** authentication (the     |
//! |                     | client needs it to discover how to authenticate).     |
//! | `authenticate`      | resolves the connection's app: reads the apps file    |
//! |                     | *now* (hot reload), matches `_meta.token` against     |
//! |                     | every app's secret, and binds the connection to that  |
//! |                     | app's freshly built state. Once per connection.       |
//! | `session/new`       | creates an in-memory session under the bound app      |
//! | `session/prompt`    | runs one turn off the dispatch loop, streams          |
//! |                     | `agent_message_chunk` + `tool_call`/`tool_call_update`|
//! |                     | updates, answers with a `stopReason` (`end_turn` /   |
//! |                     | `cancelled` / `max_turn_requests`) or a mapped        |
//! |                     | JSON-RPC error                                       |
//! | `session/cancel`    | fires the in-flight turn's cancellation token         |
//!
//! Every session method is gated: before `authenticate` succeeds it answers
//! with `auth_required` (`-32000`). `session/cancel` on an unauthenticated
//! connection is a no-op (there is no turn to cancel).
//!
//! The per-connection agent component is built **before** any message
//! arrives (the SDK's factory takes no request context), so the app binding
//! is a `Mutex<Option<BoundApp>>` slot captured by every handler:
//! `authenticate` fills it, session handlers read it. Sessions live in the
//! process-level [`SessionRegistry`] (not in the binding), so they survive
//! disconnects and are reusable by id within the TTL.
//!
//! Everything else (`session/load`, MCP tools, permissions, ...) is simply
//! not registered: the SDK answers unknown methods with `Method not found`,
//! matching the advertised capabilities.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use agent_client_protocol::v1::schema::{
    AgentCapabilities, AuthenticateRequest, AuthenticateResponse, AuthMethod, AuthMethodAgent,
    AuthMethodId, CancelNotification, ContentBlock, Implementation, InitializeRequest,
    InitializeResponse, NewSessionRequest, NewSessionResponse, PromptCapabilities, PromptRequest,
    PromptResponse,
};
use agent_client_protocol::{
    Agent, Client, ConnectTo, on_receive_notification, on_receive_request,
};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use crate::apps::AppsRegistry;
use crate::config::AppConfig;
use crate::error::AgentError;
use crate::llm::LlmClient;
use crate::session::SessionRegistry;
use crate::tools::{AppContext, ToolRegistry};
use crate::turn;

/// The only auth method advertised in `initialize` and expected in
/// `authenticate`. The app's shared secret travels in `_meta.token`.
pub const AUTH_METHOD_ID: &str = "app-token";

/// Process-level state shared by every connection's agent component.
#[derive(Clone)]
pub struct ServerCtx {
    /// Path of the apps JSON file. Re-read on every `authenticate`, so
    /// operator edits apply to the next connection without a restart.
    pub apps_file: PathBuf,
    /// Process-level session registry (app-scoped keys, TTL expiry).
    pub sessions: SessionRegistry,
    /// How long an idle session survives before the GC drops it.
    pub session_ttl: Duration,
}

/// Per-app runtime state, built when a connection authenticates (from the
/// apps file contents at that moment).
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
    /// Per-connection tool context (workdir + tool registry).
    pub ctx: AppContext,
}

impl BoundApp {
    fn from_loaded(loaded: &crate::apps::LoadedApp) -> Self {
        let config = Arc::new(loaded.config.clone());
        Self {
            app_id: loaded.id.clone(),
            state: AppState {
                llm: LlmClient::new(&config),
                config: config.clone(),
            },
            ctx: AppContext::new(config.workdir.clone(), ToolRegistry::with_builtins()),
        }
    }
}

/// Fires the turn's cancellation token when dropped.
///
/// Covers connection teardown mid-turn: the SDK aborts spawned tasks on
/// disconnect, so `end_turn` would never run and the session's turn slot
/// would stay occupied. Firing on drop makes the slot read as free (a
/// cancelled token is "free" in [`SessionRegistry::begin_turn`]), so the
/// session is reusable after a reconnect instead of stranded until TTL
/// expiry. On the normal path the token was already detached by `end_turn`,
/// so firing it is a harmless no-op on an orphaned token.
struct TurnGuard {
    token: CancellationToken,
}

impl Drop for TurnGuard {
    fn drop(&mut self) {
        self.token.cancel();
    }
}

/// Build one ACP v1 agent component for a new connection.
///
/// [`agent_client_protocol_http::AcpHttpServer`] calls this once per
/// connection. The component starts unbound: `initialize` works immediately,
/// everything else requires a successful `authenticate`, which resolves the
/// connection's app from the apps file and fills the connection's binding
/// slot. Each connection gets its **own** [`AppContext`] and
/// [`ToolRegistry`] (per-app isolation — registries are never shared).
pub fn build_agent(server: ServerCtx) -> impl ConnectTo<Client> {
    // Per-connection binding slot: empty until `authenticate` succeeds.
    let binding: Arc<Mutex<Option<BoundApp>>> = Arc::new(Mutex::new(None));

    let auth_server = server.clone();
    let auth_binding = binding.clone();
    let new_server = server.clone();
    let new_binding = binding.clone();
    let prompt_server = server.clone();
    let prompt_binding = binding.clone();
    let cancel_server = server.clone();
    let cancel_binding = binding.clone();

    Agent.v1()
        .name("harness-agent")
        // ------------------------------------------------------------------
        // initialize (must stay reachable without authentication)
        // ------------------------------------------------------------------
        .on_receive_request(
            async move |req: InitializeRequest, responder, _cx| {
                // Protocol version: the v1 builder already rejects anything
                // else, so echoing the requested version is always v1.
                let capabilities = AgentCapabilities::new()
                    .load_session(false)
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
                            AuthMethodAgent::new(
                                AuthMethodId::new(AUTH_METHOD_ID),
                                "App token",
                            )
                            .description(
                                "Identifies the tenant app; the shared secret \
                                 travels in authenticate's _meta.token",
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
                // The app's shared secret arrives in `_meta.token` (ACP
                // reserves `_meta` for exactly this kind of extension).
                let presented = req
                    .meta
                    .as_ref()
                    .and_then(|meta| meta.get("token"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if presented.is_empty() {
                    let _ = responder.respond_with_error(
                        AgentError::Unauthenticated {
                            detail: "missing_token",
                        }
                        .into(),
                    );
                    return Ok(());
                }

                // Re-read the apps file now: hot reload — edits apply to the
                // next connection without a restart. (Small file, blocking
                // read is fine; validated at startup so breakage is loud.)
                let registry = match AppsRegistry::load(&auth_server.apps_file) {
                    Ok(registry) => registry,
                    Err(err) => {
                        tracing::error!(err = %err, "apps file load failed during authenticate");
                        let _ =
                            responder.respond_with_error(AgentError::AppsFile(err.to_string()).into());
                        return Ok(());
                    }
                };
                let Some(loaded) = registry.find_by_token(presented) else {
                    let _ = responder.respond_with_error(
                        AgentError::Unauthenticated {
                            detail: "invalid_token",
                        }
                        .into(),
                    );
                    return Ok(());
                };

                // One binding per connection: a second `authenticate` (even
                // with a valid token) is rejected.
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
                let bound = BoundApp::from_loaded(loaded);
                tracing::info!(app = %bound.app_id, "connection authenticated");
                *slot = Some(bound);
                drop(slot);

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
                let session_id = new_server.sessions.create(&bound.app_id).await;
                responder.respond(NewSessionResponse::new(session_id))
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

                // Claim the session's turn slot (rejects concurrent prompts).
                let turn =
                    match prompt_server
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

                // Run the turn in a spawned task: the dispatch loop must stay
                // free so `session/cancel` can arrive while we stream.
                let session_id = req.session_id.0.to_string();
                // The task gets its own connection handle; `cx` itself stays
                // borrowed by the `spawn` call below. Local copies: the inner
                // `async move` block may not move variables captured by the
                // outer handler closure.
                let task_cx = cx.clone();
                let task_bound = bound.clone();
                let task_sessions = prompt_server.sessions.clone();
                // Cleanup copies for the (unlikely) case the spawn itself
                // fails: the originals move into the task below.
                let cleanup_session_id = session_id.clone();
                let cleanup_turn = turn.clone();
                let spawned = cx.spawn(async move {
                    // If this task is aborted (connection teardown), the
                    // guard fires the token so the session's turn slot frees
                    // up instead of stranding the session.
                    let _guard = TurnGuard {
                        token: token.clone(),
                    };
                    let outcome = turn::run_turn(
                        &task_cx,
                        &task_sessions,
                        &session_id,
                        &text,
                        &task_bound,
                        token,
                    )
                    .await;
                    task_sessions
                        .end_turn(&task_bound.app_id, &session_id, &turn)
                        .await;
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
                    // The connection's task queue is closed: the future (and
                    // its responder) was dropped — the guard already fired
                    // the token. Release the turn slot and let the SDK answer
                    // the request with an internal error automatically.
                    prompt_server
                        .sessions
                        .end_turn(&bound.app_id, &cleanup_session_id, &cleanup_turn)
                        .await;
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
                    let cancelled =
                        cancel_server.sessions.cancel(&bound.app_id, &notif.session_id.0).await;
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
                AuthMethodId::new("app-token"),
                "App token",
            ))]);
        let json = serde_json::to_value(&resp).unwrap();
        let methods = json["authMethods"]
            .as_array()
            .expect("authMethods should be an array");
        assert_eq!(methods.len(), 1, "{json}");
        assert_eq!(methods[0]["id"], json!("app-token"));
        assert_eq!(methods[0]["name"], json!("App token"));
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