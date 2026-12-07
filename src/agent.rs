//! ACP v1 agent wiring: request/notification handlers over the turn loop.
//!
//! Method surface (minimal by design):
//!
//! | Method              | Behavior                                              |
//! |---------------------|-------------------------------------------------------|
//! | `initialize`        | protocol v1; `loadSession: false`, all prompt         |
//! |                     | capabilities false, `authMethods: []`                 |
//! | `session/new`       | creates an in-memory session, returns its id          |
//! | `session/prompt`    | runs one turn off the dispatch loop, streams          |
//! |                     | `agent_message_chunk` + `tool_call`/`tool_call_update`|
//! |                     | updates, answers with a `stopReason` (`end_turn` /   |
//! |                     | `cancelled` / `max_turn_requests`) or a mapped        |
//! |                     | JSON-RPC error                                       |
//! | `session/cancel`    | fires the in-flight turn's cancellation token         |
//!
//! Everything else (`session/load`, MCP tools, permissions, ...) is simply
//! not registered: the SDK answers unknown methods with
//! `Method not found`, matching the advertised capabilities.

use std::sync::Arc;

use agent_client_protocol::v1::schema::{
    AgentCapabilities, CancelNotification, ContentBlock, Implementation, InitializeRequest,
    InitializeResponse, NewSessionRequest, NewSessionResponse, PromptCapabilities, PromptRequest,
    PromptResponse,
};
use agent_client_protocol::{
    Agent, Client, ConnectTo, on_receive_notification, on_receive_request,
};

use crate::config::Config;
use crate::error::AgentError;
use crate::llm::LlmClient;
use crate::session::SessionStore;
use crate::tools::{AppContext, ToolRegistry};
use crate::turn;

/// Shared state behind every per-connection agent component.
#[derive(Clone)]
pub struct AgentState {
    /// Process-lifetime session store (messages + cancellation tokens).
    pub store: SessionStore,
    /// LLM provider client.
    pub llm: LlmClient,
    /// Runtime configuration.
    pub config: Arc<Config>,
}

impl AgentState {
    pub fn new(config: Config) -> Self {
        Self {
            store: SessionStore::new(),
            llm: LlmClient::new(&config),
            config: Arc::new(config),
        }
    }
}

/// Build one ACP v1 agent component with the built-in tool set.
///
/// [`agent_client_protocol_http::AcpHttpServer`] calls this once per
/// connection: every connection gets its **own** [`AppContext`] and
/// [`ToolRegistry`] (per-app isolation — registries are never shared), while
/// [`AgentState`] (sessions, LLM client, config) is shared.
pub fn build_agent(state: AgentState) -> impl ConnectTo<Client> {
    let app = AppContext::new(
        state.config.workdir.clone(),
        ToolRegistry::with_builtins(),
    );
    build_agent_with_app(state, app)
}

/// Like [`build_agent`], but with a caller-provided app context. Tests and
/// embedders use this to inject custom tools.
pub fn build_agent_with_app(state: AgentState, app: AppContext) -> impl ConnectTo<Client> {
    let new_session_state = state.clone();
    let prompt_state = state.clone();
    let cancel_state = state.clone();
    let prompt_app = app.clone();

    Agent.v1()
        .name("harness-agent")
        // ------------------------------------------------------------------
        // initialize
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
                        .auth_methods(vec![])
                        .agent_info(Implementation::new(
                            "harness-agent",
                            env!("CARGO_PKG_VERSION"),
                        )),
                )
            },
            on_receive_request!(),
        )
        // ------------------------------------------------------------------
        // session/new
        // ------------------------------------------------------------------
        .on_receive_request(
            async move |req: NewSessionRequest, responder, _cx| {
                // v1 ignores `cwd` and `mcpServers`: sessions are plain
                // in-memory conversations.
                let _ = req;
                let session_id = new_session_state.store.create().await;
                responder.respond(NewSessionResponse::new(session_id))
            },
            on_receive_request!(),
        )
        // ------------------------------------------------------------------
        // session/prompt
        // ------------------------------------------------------------------
        .on_receive_request(
            async move |req: PromptRequest, responder, cx| {
                let text = extract_prompt_text(&req.prompt);
                if text.trim().is_empty() {
                    let _ = responder.respond_with_error(AgentError::EmptyPrompt.into());
                    return Ok(());
                }

                // Claim the session's turn slot (rejects concurrent prompts).
                let token = match prompt_state.store.begin_turn(&req.session_id.0).await {
                    Ok(token) => token,
                    Err(err) => {
                        let _ = responder.respond_with_error(AgentError::from(err).into());
                        return Ok(());
                    }
                };

                // Run the turn in a spawned task: the dispatch loop must stay
                // free so `session/cancel` can arrive while we stream.
                let session_id = req.session_id.0.to_string();
                let AgentState {
                    store,
                    llm,
                    config,
                } = prompt_state.clone();
                // The task gets its own connection handle; `cx` itself stays
                // borrowed by the `spawn` call below. `task_app` is a local
                // copy: the inner `async move` block may not move variables
                // captured by the outer handler closure.
                let task_cx = cx.clone();
                let task_app = prompt_app.clone();
                let spawned = cx.spawn(async move {
                    let outcome = turn::run_turn(
                        &task_cx,
                        &store,
                        &session_id,
                        &text,
                        &llm,
                        &task_app,
                        &config,
                        token,
                    )
                    .await;
                    store.end_turn(&session_id).await;
                    let result =
                        match outcome {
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
                    // its responder) was dropped, so the SDK answers the
                    // request with an internal error automatically. Release
                    // the turn slot and let that happen.
                    prompt_state.store.end_turn(&req.session_id.0).await;
                }
                Ok(())
            },
            on_receive_request!(),
        )
        // ------------------------------------------------------------------
        // session/cancel
        // ------------------------------------------------------------------
        .on_receive_notification(
            async move |notif: CancelNotification, _cx| {
                let cancelled = cancel_state.store.cancel(&notif.session_id.0).await;
                tracing::debug!(
                    session = %notif.session_id,
                    cancelled,
                    "session/cancel received"
                );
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