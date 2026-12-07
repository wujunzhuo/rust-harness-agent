//! The agent turn loop.
//!
//! One user turn: append the user message, stream the assistant reply as
//! `session/update` notifications, execute any tool calls the model
//! requests, feed results back, and repeat until the model produces a final
//! answer (or the cancellation / deadline / iteration budget fires).

use std::collections::BTreeMap;

use futures::StreamExt;
use tokio_util::sync::CancellationToken;
use tracing::warn;
use uuid::Uuid;

use agent_client_protocol::v1::schema::{
    ContentBlock, ContentChunk, MessageId, SessionId, SessionNotification, SessionUpdate,
    TextContent,
};
use agent_client_protocol::v1::ConnectionTo;
use agent_client_protocol::Client;

use crate::config::Config;
use crate::context::{ChatMessage, ToolCallRequest, trim_context};
use crate::error::AgentError;
use crate::llm::{LlmClient, LlmDelta};
use crate::session::SessionStore;
use crate::tools::AppContext;

/// Upper bound on LLM round-trips inside one user turn (tool loop budget).
pub const MAX_TOOL_ITERATIONS: usize = 8;

/// Why a turn ended. Maps 1:1 onto an ACP `StopReason`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurnOutcome {
    EndTurn,
    Cancelled,
    MaxTurnRequests,
}

impl TurnOutcome {
    pub fn to_stop_reason(self) -> agent_client_protocol::v1::schema::StopReason {
        use agent_client_protocol::v1::schema::StopReason;
        match self {
            Self::EndTurn => StopReason::EndTurn,
            Self::Cancelled => StopReason::Cancelled,
            Self::MaxTurnRequests => StopReason::MaxTurnRequests,
        }
    }
}

/// A tool call being accumulated across stream deltas.
#[derive(Debug, Default)]
struct PartialToolCall {
    id: String,
    name: String,
    arguments: String,
}

/// How the streaming phase of one LLM call ended.
enum StreamEnd {
    Cancelled,
    TimedOut,
    Eof,
    Failed(AgentError),
}

/// Run one user turn to completion.
///
/// Cancellation is cooperative: `token` is fired by `session/cancel` and
/// every await point races against it. A cancelled turn returns
/// [`TurnOutcome::Cancelled`] rather than an error, as the ACP spec requires
/// (cancellation-induced exceptions are swallowed and reported as
/// `stopReason: "cancelled"`).
///
/// Partial assistant output from a cancelled or failed turn is *not*
/// appended to the session history; the user message stays as the last
/// entry, so the next prompt continues cleanly.
#[allow(clippy::too_many_arguments)] // internal wiring fn; a context struct would add indirection without value
pub async fn run_turn(
    cx: &ConnectionTo<Client>,
    store: &SessionStore,
    session_id: &str,
    user_text: &str,
    llm: &LlmClient,
    app: &AppContext,
    config: &Config,
    token: CancellationToken,
) -> Result<TurnOutcome, AgentError> {
    store
        .append(session_id, ChatMessage::user(user_text))
        .await?;
    let session_id = SessionId::from(session_id.to_string());

    for _iteration in 0..MAX_TOOL_ITERATIONS {
        if token.is_cancelled() {
            return Ok(TurnOutcome::Cancelled);
        }

        // Context v1: system prompt + the most recent turns that fit the
        // token budget (no compression).
        let history = store
            .history(&session_id.0)
            .await
            .ok_or_else(|| AgentError::SessionNotFound(session_id.to_string()))?;
        let mut llm_messages = vec![ChatMessage::system(config.system_prompt.clone())];
        llm_messages.extend(trim_context(&history, &config.context));

        // Opening the HTTP stream races cancellation as well.
        let tool_specs = app.tools.openai_specs();
        let mut stream = tokio::select! {
            opened = llm.stream_chat(&llm_messages, &tool_specs) => opened?,
            _ = token.cancelled() => return Ok(TurnOutcome::Cancelled),
        };

        let deadline = tokio::time::sleep(config.llm_timeout);
        tokio::pin!(deadline);

        let mut content = String::new();
        let mut tool_calls: BTreeMap<usize, PartialToolCall> = BTreeMap::new();
        // All chunks of one assistant message share this id; a new LLM call
        // (e.g. after tool results) starts a new message.
        let message_id = MessageId::from(Uuid::new_v4().simple().to_string());

        let stream_end = loop {
            tokio::select! {
                _ = token.cancelled() => break StreamEnd::Cancelled,
                _ = &mut deadline => break StreamEnd::TimedOut,
                item = stream.next() => match item {
                    None => break StreamEnd::Eof,
                    Some(Err(err)) => break StreamEnd::Failed(err),
                    Some(Ok(delta)) => match delta {
                        LlmDelta::Text(text) => {
                            content.push_str(&text);
                            send_chunk(cx, &session_id, &message_id, &text);
                        }
                        LlmDelta::ToolCallStart { index, id, name } => {
                            let call = tool_calls.entry(index).or_default();
                            if !id.is_empty() {
                                call.id = id;
                            }
                            call.name = name;
                        }
                        LlmDelta::ToolCallArguments { index, fragment } => {
                            tool_calls
                                .entry(index)
                                .or_default()
                                .arguments
                                .push_str(&fragment);
                        }
                    },
                },
            }
        };

        match stream_end {
            StreamEnd::Cancelled => return Ok(TurnOutcome::Cancelled),
            StreamEnd::TimedOut => return Err(AgentError::Timeout),
            StreamEnd::Failed(err) => {
                // A cancellation racing the error wins: report `cancelled`.
                if token.is_cancelled() {
                    return Ok(TurnOutcome::Cancelled);
                }
                return Err(err);
            }
            StreamEnd::Eof => {}
        }

        // Final answer: no tool calls requested.
        if tool_calls.is_empty() {
            store
                .append(&session_id.0, ChatMessage::assistant(content))
                .await?;
            return Ok(TurnOutcome::EndTurn);
        }

        // Record the assistant message that requested the tools, then run
        // each call and feed the results back for another iteration.
        let calls: Vec<ToolCallRequest> = tool_calls
            .into_values()
            .map(|call| ToolCallRequest {
                id: if call.id.is_empty() {
                    format!("call_{}", Uuid::new_v4().simple())
                } else {
                    call.id
                },
                name: call.name,
                arguments: call.arguments,
            })
            .collect();
        store
            .append(
                &session_id.0,
                ChatMessage::assistant_with_tool_calls(content, calls.clone()),
            )
            .await?;

        for call in &calls {
            if token.is_cancelled() {
                return Ok(TurnOutcome::Cancelled);
            }
            let result = execute_tool_call(app, call).await;
            store
                .append(&session_id.0, ChatMessage::tool(&call.id, &call.name, result))
                .await?;
        }
    }

    // Iteration budget exhausted while the model still wanted tools.
    Ok(TurnOutcome::MaxTurnRequests)
}

/// Execute one tool call, rendering the outcome as tool-message content.
async fn execute_tool_call(app: &AppContext, call: &ToolCallRequest) -> String {
    let arguments: serde_json::Value =
        serde_json::from_str(&call.arguments).unwrap_or_else(|_| serde_json::json!({}));
    match app.tools.get(&call.name) {
        None => format!("error: unknown tool '{}'", call.name),
        Some(tool) => match tool.execute(arguments, app).await {
            Ok(result) => result.text,
            Err(message) => format!("error: {message}"),
        },
    }
}

/// Send one `agent_message_chunk` update. A failed send means the connection
/// is dying; log and keep going — the final response will surface it.
fn send_chunk(
    cx: &ConnectionTo<Client>,
    session_id: &SessionId,
    message_id: &MessageId,
    text: &str,
) {
    let notification = SessionNotification::new(
        session_id.clone(),
        SessionUpdate::AgentMessageChunk(
            ContentChunk::new(ContentBlock::Text(TextContent::new(text)))
                .message_id(message_id.clone()),
        ),
    );
    if let Err(err) = cx.send_notification(notification) {
        warn!(err = ?err, "failed to send session/update notification");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::ToolRegistry;
    use std::sync::Arc;

    fn call(name: &str, arguments: &str) -> ToolCallRequest {
        ToolCallRequest {
            id: "c1".into(),
            name: name.into(),
            arguments: arguments.into(),
        }
    }

    fn app_with_echo() -> AppContext {
        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(crate::tools::EchoTool));
        AppContext::new(std::env::temp_dir(), registry)
    }

    #[tokio::test]
    async fn known_tool_result_is_rendered_text() {
        let app = app_with_echo();
        let result = execute_tool_call(&app, &call("echo", r#"{"message":"hi"}"#)).await;
        assert_eq!(result, r#"{"echoed":"hi"}"#);
    }

    #[tokio::test]
    async fn unknown_tool_becomes_error_content() {
        let app = app_with_echo();
        let result = execute_tool_call(&app, &call("missing", "{}")).await;
        assert!(result.starts_with("error: unknown tool"));
    }

    #[tokio::test]
    async fn malformed_arguments_do_not_panic() {
        let app = app_with_echo();
        // Invalid JSON degrades to `{}`, which echo rejects -> error content.
        let result = execute_tool_call(&app, &call("echo", "{broken")).await;
        assert!(result.starts_with("error:"));
    }
}