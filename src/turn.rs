//! The agent turn loop.
//!
//! One user turn: append the user message, stream the assistant reply as
//! `session/update` notifications, execute any tool calls the model
//! requests, feed results back, and repeat until the model produces a final
//! answer (or the cancellation / deadline / iteration budget fires).
//!
//! Tool calls within one assistant message are independent and run **in
//! parallel**, each bounded by the per-tool timeout and racing the turn's
//! cancellation token. Progress is pushed over ACP as standard
//! `tool_call` / `tool_call_update` session updates, so client SDKs can
//! render tool activity without any agent-specific protocol.

use std::collections::{BTreeMap, HashSet};

use futures::StreamExt;
use futures::future::join_all;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;
use tracing::warn;
use uuid::Uuid;

use agent_client_protocol::Client;
use agent_client_protocol::v1::ConnectionTo;
use agent_client_protocol::v1::schema::{
    Content, ContentBlock, ContentChunk, MessageId, SessionId, SessionNotification, SessionUpdate,
    TextContent, ToolCall, ToolCallContent, ToolCallId, ToolCallStatus, ToolCallUpdate,
    ToolCallUpdateFields, ToolKind,
};

use crate::agent::BoundApp;
use crate::context::{ChatMessage, ImageRef, ToolCallRequest};
use crate::error::AgentError;
use crate::llm::{LlmDelta, validate_completion};
use crate::llm_token::LlmTokenCounter;
use crate::prompt::{Prepared, build_prompt};
use crate::session::SessionRegistry;
use crate::tool::{AppContext, ToolResult};

/// Why a turn ended. Maps 1:1 onto an ACP `StopReason`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurnOutcome {
    EndTurn,
    Cancelled,
    MaxTurnRequests,
}

/// Billed token counts reported by the provider for one user turn, summed
/// across its LLM calls (a tool loop makes several).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub total_tokens: u64,
    /// Model reported by the provider, if any.
    pub model: Option<String>,
}

/// A turn outcome plus the provider's usage, when it reported any.
#[derive(Debug, Clone)]
pub struct TurnResult {
    pub outcome: TurnOutcome,
    pub usage: Option<TurnUsage>,
}

impl From<TurnOutcome> for TurnResult {
    fn from(outcome: TurnOutcome) -> Self {
        Self {
            outcome,
            usage: None,
        }
    }
}

fn turn_result(
    outcome: TurnOutcome,
    totals: Option<(u64, u64, u64)>,
    model: Option<String>,
) -> TurnResult {
    TurnResult {
        outcome,
        usage: totals.map(|(input_tokens, output_tokens, total_tokens)| TurnUsage {
            input_tokens,
            output_tokens,
            total_tokens,
            model,
        }),
    }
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

/// Maximum tool calls accepted from one assistant response.
const MAX_TOOL_CALLS_PER_RESPONSE: usize = 64;
const INTERRUPTED_TOOL_RESULT: &str =
    "turn cancelled; tool execution interrupted or skipped, result unknown";

/// Attach an exact token count so the store can persist it and later prompt
/// assembly can reuse it instead of re-encoding the message.
fn counted(mut msg: ChatMessage, counter: &LlmTokenCounter) -> ChatMessage {
    msg.tokens = Some(counter.count_message(&msg) as u64);
    msg.tokenizer = Some(counter.kind());
    msg
}

/// A tool call being accumulated across stream deltas.
#[derive(Debug, Default)]
struct PartialToolCall {
    id: String,
    name: String,
    arguments: String,
}

fn merge_tool_call_start(call: &mut PartialToolCall, id: String, name: String) {
    if !id.is_empty() {
        call.id = id;
    }
    if !name.is_empty() {
        call.name = name;
    }
}

/// How the streaming phase of one LLM call ended. Deadlines are enforced by
/// the LLM client (see [`crate::llm::Deadline`]) and surface as a failed
/// stream carrying [`AgentError::Timeout`].
enum StreamEnd {
    Cancelled,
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
/// Partial model streams are not appended. A tool batch is persisted only
/// with a matching result for every call, including interrupted calls.
///
/// All per-app state (LLM client, config, tool registry) travels in `bound`,
/// resolved from the config file when the connection authenticated; sessions
/// are addressed by `(bound.app_id, bound.subject_id, session_id)`. The per-turn [`AppContext`]
/// (session temp dir + tool registry) is built here from the session.
#[allow(clippy::too_many_arguments)]
pub async fn run_turn(
    cx: &ConnectionTo<Client>,
    sessions: &SessionRegistry,
    subject_id: &str,
    session_id: &str,
    user_text: &str,
    images: Vec<ImageRef>,
    bound: &BoundApp,
    turn_id: u64,
    token: CancellationToken,
) -> Result<TurnResult, AgentError> {
    let app_id = bound.app_id.as_str();
    // One absolute budget for the whole turn. Each phase (prompt assembly,
    // LLM calls, semaphore queue and tool execution) is capped by it.
    let turn_deadline = Instant::now() + bound.state.config.turn_timeout;
    let request_model = bound.state.llm.model().map(str::to_string);
    // Provider-reported usage is per LLM call; a tool loop makes several.
    let mut usage_totals: Option<(u64, u64, u64)> = None;
    let mut reported_model: Option<String> = None;
    let context_cfg = &bound.state.config.context;
    let counter = LlmTokenCounter::new(context_cfg.tokenizer);
    // Count once at write time; the cache is stored with the message so later
    // prompt assembly never has to re-encode large tool outputs.
    sessions
        .append_with_model(
            app_id,
            subject_id,
            session_id,
            turn_id,
            counted(ChatMessage::user(user_text).with_images(images), &counter),
            request_model.clone(),
        )
        .await?;
    // Per-turn tool context: the app's tool registry and execution backend.
    let mut ctx = AppContext::with_execution(
        bound.tools.clone(),
        bound.execution.clone(),
        bound.tool_semaphore.clone(),
    );
    // Remote tools (e.g. MCP) scope per-session state with `_meta.session_id`.
    // Without this, each backend invents its own session id and the harness
    // cannot delete that state when the agent session ends.
    ctx.session_id = session_id.to_string();
    // Deployment-specific `_meta` is computed from the verified auth context
    // at authenticate time; the model cannot supply or alter these values.
    ctx.metadata = bound.metadata.clone();
    // Tools may need the authenticated end-user id (e.g. to sign scoped
    // credentials for per-user data access).
    ctx.subject_id = bound.auth.subject_id.clone();
    let session_id = SessionId::from(session_id.to_string());
    let tool_specs = ctx.tools.openai_specs();
    // Tool definitions count against the model window too.
    let tool_tokens = counter.count(&serde_json::to_string(&tool_specs).unwrap_or_default());

    for _iteration in 0..bound.state.config.max_tool_iterations {
        if token.is_cancelled() {
            return Ok(TurnOutcome::Cancelled.into());
        }
        if Instant::now() >= turn_deadline {
            return Err(AgentError::Timeout);
        }

        // Exact budget, tool-result elision, summary checkpoint, hard trim.
        let prepared = tokio::time::timeout_at(
            turn_deadline,
            build_prompt(
                context_cfg,
                &bound.state.config.system_prompt,
                tool_tokens,
                &bound.state.llm,
                bound
                    .state
                    .config
                    .llm_timeout
                    .min(turn_deadline.saturating_duration_since(Instant::now())),
                sessions,
                app_id,
                subject_id,
                &session_id.0,
                &token,
            ),
        )
        .await
        .map_err(|_| AgentError::Timeout)??;
        let llm_messages = match prepared {
            Prepared::Prompt {
                messages,
                interrupted,
            } => {
                if interrupted {
                    // The stored history was unbalanced by a crash. Tell the
                    // client in-band; the in-memory marker only aligns the
                    // prompt and is never written back.
                    let notice_id = MessageId::from(Uuid::now_v7().simple().to_string());
                    send_chunk(
                        cx,
                        &session_id,
                        &notice_id,
                        crate::context::INTERRUPTED_TURN_NOTICE,
                    );
                }
                messages
            }
            Prepared::Cancelled => return Ok(TurnOutcome::Cancelled.into()),
        };

        // One absolute deadline for this LLM call: it starts before `send()`
        // and is carried through headers and the whole stream, so a slow
        // provider cannot spend the budget before the first byte arrives.
        let deadline = turn_deadline.min(Instant::now() + bound.state.config.llm_timeout);
        // Opening the HTTP stream (including waiting for headers) races
        // cancellation as well.
        let mut stream = tokio::select! {
            opened = bound.state.llm.stream_chat(deadline, llm_messages, &tool_specs) => match opened {
                Ok(stream) => stream,
                Err(_) if token.is_cancelled() => return Ok(TurnOutcome::Cancelled.into()),
                Err(err) => return Err(err),
            },
            _ = token.cancelled() => return Ok(TurnOutcome::Cancelled.into()),
        };

        let mut content = String::new();
        let mut response_model: Option<String> = None;
        let mut tool_calls: BTreeMap<usize, PartialToolCall> = BTreeMap::new();
        // Why the provider ended this completion, if it reported one.
        let mut finish_reason = None;
        // All chunks of one assistant message share this id; a new LLM call
        // (e.g. after tool results) starts a new message. Reasoning chunks use
        // their own id so clients can render and collapse them separately.
        let message_id = MessageId::from(Uuid::now_v7().simple().to_string());
        let thought_id = MessageId::from(Uuid::now_v7().simple().to_string());

        let stream_end = loop {
            tokio::select! {
                _ = token.cancelled() => break StreamEnd::Cancelled,
                item = stream.next() => match item {
                    None => break StreamEnd::Eof,
                    Some(Err(err)) => break StreamEnd::Failed(err),
                    Some(Ok(delta)) => match delta {
                        LlmDelta::Model(model) => {
                            reported_model = Some(model.clone());
                            response_model = Some(model);
                        }
                        LlmDelta::Usage {
                            prompt_tokens,
                            completion_tokens,
                            total_tokens,
                        } => {
                            let totals = usage_totals.get_or_insert((0, 0, 0));
                            totals.0 = totals.0.saturating_add(prompt_tokens);
                            totals.1 = totals.1.saturating_add(completion_tokens);
                            totals.2 = totals.2.saturating_add(total_tokens);
                        }
                        LlmDelta::Reasoning(text) => {
                            send_thought_chunk(cx, &session_id, &thought_id, &text);
                        }
                        LlmDelta::Text(text) => {
                            content.push_str(&text);
                            send_chunk(cx, &session_id, &message_id, &text);
                        }
                        LlmDelta::ToolCallStart { index, id, name } => {
                            if index >= MAX_TOOL_CALLS_PER_RESPONSE {
                                break StreamEnd::Failed(AgentError::LlmProvider {
                                    message: format!("provider requested too many tool calls (limit {MAX_TOOL_CALLS_PER_RESPONSE})"),
                                    status: None,
                                });
                            }
                            let call = tool_calls.entry(index).or_default();
                            merge_tool_call_start(call, id, name);
                        }
                        LlmDelta::ToolCallArguments { index, fragment } => {
                            if index >= MAX_TOOL_CALLS_PER_RESPONSE {
                                break StreamEnd::Failed(AgentError::LlmProvider {
                                    message: format!("provider requested too many tool calls (limit {MAX_TOOL_CALLS_PER_RESPONSE})"),
                                    status: None,
                                });
                            }
                            tool_calls
                                .entry(index)
                                .or_default()
                                .arguments
                                .push_str(&fragment);
                        }
                        LlmDelta::FinishReason(reason) => {
                            finish_reason = Some(reason);
                        }
                    },
                },
            }
        };

        match stream_end {
            StreamEnd::Cancelled => return Ok(TurnOutcome::Cancelled.into()),
            StreamEnd::Failed(err) => {
                // A cancellation racing the error wins: report `cancelled`.
                if token.is_cancelled() {
                    return Ok(TurnOutcome::Cancelled.into());
                }
                return Err(err);
            }
            StreamEnd::Eof => {}
        }

        if token.is_cancelled() {
            return Ok(TurnOutcome::Cancelled.into());
        }
        validate_completion(finish_reason.as_ref(), !tool_calls.is_empty())?;
        if tool_calls.is_empty() {
            sessions
                .append_with_model(
                    app_id,
                    subject_id,
                    &session_id.0,
                    turn_id,
                    counted(ChatMessage::assistant(content), &counter),
                    response_model,
                )
                .await?;
            if token.is_cancelled() {
                return Ok(TurnOutcome::Cancelled.into());
            }
            return Ok(turn_result(
                TurnOutcome::EndTurn,
                usage_totals,
                reported_model,
            ));
        }

        // Run the calls, then commit the request and all results together.
        let mut call_ids = HashSet::new();
        let calls: Vec<ToolCallRequest> = tool_calls
            .into_values()
            .map(|call| ToolCallRequest {
                id: if !call.id.is_empty() && call_ids.insert(call.id.clone()) {
                    call.id
                } else {
                    let id = format!("call_{}", Uuid::now_v7().simple());
                    call_ids.insert(id.clone());
                    id
                },
                name: call.name,
                arguments: call.arguments,
            })
            .collect();
        // Calls run in parallel up to the app-wide semaphore limit. The same
        // absolute deadline covers queueing and execution, and cancellation
        // stops them cooperatively.
        let tool_deadline = turn_deadline.min(Instant::now() + bound.state.config.tool_timeout);
        let outcomes = run_tool_calls(cx, &ctx, &session_id, &calls, &token, tool_deadline).await;
        let mut batch = Vec::with_capacity(calls.len() + 1);
        batch.push((
            counted(
                ChatMessage::assistant_with_tool_calls(content, calls.clone()),
                &counter,
            ),
            response_model,
        ));
        for (call, outcome) in calls.iter().zip(outcomes) {
            let message = match outcome {
                Ok(result) => ChatMessage::tool(&call.id, &call.name, result.text),
                Err(message) => {
                    ChatMessage::tool(&call.id, &call.name, format!("error: {message}"))
                }
            };
            batch.push((counted(message, &counter), request_model.clone()));
        }
        sessions
            .append_tool_batch(app_id, subject_id, &session_id.0, turn_id, batch)
            .await?;
        if token.is_cancelled() {
            return Ok(TurnOutcome::Cancelled.into());
        }
    }

    // Iteration budget exhausted while the model still wanted tools.
    Ok(turn_result(
        TurnOutcome::MaxTurnRequests,
        usage_totals,
        reported_model,
    ))
}

/// Longest tool-call title before truncation.
const TITLE_MAX_CHARS: usize = 80;

/// Run every tool call requested by one assistant message.
///
/// Calls within a message are independent, so they run in parallel (see
/// [`execute_tool_calls`]). Each call is announced up front with a `tool_call`
/// update (status `in_progress`) and reported as it finishes with a
/// `tool_call_update` (completed/failed, text or diff content).
///
/// After cancellation, `stopReason` is the client signal; results are still
/// returned for persistence, with an error for each interrupted call.
async fn run_tool_calls(
    cx: &ConnectionTo<Client>,
    app: &AppContext,
    session_id: &SessionId,
    calls: &[ToolCallRequest],
    token: &CancellationToken,
    deadline: Instant,
) -> Vec<Result<ToolResult, String>> {
    for call in calls {
        send_tool_call_started(cx, session_id, call);
    }

    // The callback owns clones of the connection handle and session id, and
    // is cloned into each parallel task — no `Sync` bound needed.
    let notify_cx = cx.clone();
    let notify_session = session_id.clone();
    let on_result = move |call: &ToolCallRequest, result: &Result<ToolResult, String>| {
        send_tool_call_finished(&notify_cx, &notify_session, call, result);
    };
    execute_tool_calls(app, calls, token, deadline, on_result).await
}

/// Fan out independent tool calls, bounded by the app semaphore and racing cancellation.
///
/// Each call is bounded by one absolute `deadline`, including queue time
/// (see [`execute_one`]). `on_result` is invoked per call as it finishes,
/// including interrupted calls, so every announced call receives a terminal
/// update. It is cloned into every task, so it must be `Clone + Send`.
async fn execute_tool_calls<F>(
    app: &AppContext,
    calls: &[ToolCallRequest],
    token: &CancellationToken,
    deadline: Instant,
    on_result: F,
) -> Vec<Result<ToolResult, String>>
where
    F: Fn(&ToolCallRequest, &Result<ToolResult, String>) + Clone + Send,
{
    let futures = calls.iter().map(|call| {
        let app = app.clone();
        let call = call.clone();
        let token = token.clone();
        let on_result = on_result.clone();
        async move {
            let result = execute_one(&app, &call, deadline, &token).await;
            on_result(&call, &result);
            result
        }
    });
    join_all(futures).await
}

/// Execute a single tool call under one absolute deadline. The deadline
/// covers both waiting for a concurrency slot and running the tool itself.
/// Timeout and cancellation signal the backend and wait for its cleanup.
async fn execute_one(
    app: &AppContext,
    call: &ToolCallRequest,
    deadline: Instant,
    cancellation: &CancellationToken,
) -> Result<ToolResult, String> {
    let arguments = parse_arguments(&call.arguments)?;
    let Some(tool) = app.tools.get(&call.name) else {
        return Err(format!("unknown tool '{}'", call.name));
    };
    let child_token = cancellation.child_token();
    let timer = tokio::time::sleep_until(deadline);
    tokio::pin!(timer);
    let permit = tokio::select! {
        biased;
        _ = cancellation.cancelled() => return Err(INTERRUPTED_TOOL_RESULT.into()),
        _ = &mut timer => return Err(tool_timeout_message(call)),
        permit = app.tool_semaphore.clone().acquire_owned() => {
            permit.map_err(|_| "tool execution limit is closed".to_string())?
        }
    };
    let execution = tool.execute(arguments, app, &child_token);
    tokio::pin!(execution);
    let result = tokio::select! {
        biased;
        _ = cancellation.cancelled() => {
            child_token.cancel();
            let _ = execution.await;
            Err(INTERRUPTED_TOOL_RESULT.into())
        }
        result = &mut execution => result,
        _ = &mut timer => {
            child_token.cancel();
            let _ = execution.await;
            Err(tool_timeout_message(call))
        }
    };
    drop(permit);
    result
}

fn tool_timeout_message(call: &ToolCallRequest) -> String {
    format!("tool '{}' timed out (including queue wait)", call.name)
}

/// Parse accumulated argument fragments. Empty arguments mean "no arguments"
/// (valid for argument-less tools); anything else must be JSON.
fn parse_arguments(raw: &str) -> Result<serde_json::Value, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(serde_json::json!({}));
    }
    serde_json::from_str(trimmed).map_err(|e| format!("malformed JSON arguments: {e}"))
}

/// Send one `session/update` announcing a tool call (status `in_progress`).
fn send_tool_call_started(
    cx: &ConnectionTo<Client>,
    session_id: &SessionId,
    call: &ToolCallRequest,
) {
    let arguments = parse_arguments(&call.arguments).unwrap_or_default();
    let tool_call = ToolCall::new(
        ToolCallId::from(call.id.clone()),
        tool_title(&call.name, &arguments),
    )
    .name(call.name.clone())
    .kind(tool_kind(&call.name))
    .status(ToolCallStatus::InProgress)
    .raw_input(arguments);
    send_session_update(cx, session_id, SessionUpdate::ToolCall(tool_call));
}

/// Send one `session/update` reporting a tool call's outcome: `completed`
/// with text/diff content, or `failed` with the error message.
fn send_tool_call_finished(
    cx: &ConnectionTo<Client>,
    session_id: &SessionId,
    call: &ToolCallRequest,
    result: &Result<ToolResult, String>,
) {
    let (status, content, raw_output) = match result {
        Ok(tool_result) => (
            ToolCallStatus::Completed,
            vec![text_content(&tool_result.text)],
            Some(serde_json::json!(tool_result.text)),
        ),
        Err(message) => (
            ToolCallStatus::Failed,
            vec![text_content(&format!("error: {message}"))],
            None,
        ),
    };

    let mut fields = ToolCallUpdateFields::new().status(status).content(content);
    if let Some(raw_output) = raw_output {
        fields = fields.raw_output(raw_output);
    }
    send_session_update(
        cx,
        session_id,
        SessionUpdate::ToolCallUpdate(ToolCallUpdate::new(
            ToolCallId::from(call.id.clone()),
            fields,
        )),
    );
}

/// A tool result rendered as one text content block.
fn text_content(text: &str) -> ToolCallContent {
    ToolCallContent::Content(Content::new(ContentBlock::Text(TextContent::new(text))))
}

/// Human-readable title for a tool call, derived from its arguments.
fn tool_title(name: &str, arguments: &serde_json::Value) -> String {
    match name {
        "bash" => {
            let command = arguments
                .get("command")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("?");
            truncate_chars(command, TITLE_MAX_CHARS)
        }
        _ => format!("Run {name}"),
    }
}

/// Map tool names onto ACP `ToolKind`s so clients pick the right icon.
fn tool_kind(name: &str) -> ToolKind {
    match name {
        "bash" => ToolKind::Execute,
        _ => ToolKind::Other,
    }
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        text.to_string()
    } else {
        let mut out: String = text.chars().take(max_chars).collect();
        out.push('…');
        out
    }
}

/// Send one `agent_message_chunk` update.
fn send_chunk(
    cx: &ConnectionTo<Client>,
    session_id: &SessionId,
    message_id: &MessageId,
    text: &str,
) {
    send_session_update(
        cx,
        session_id,
        SessionUpdate::AgentMessageChunk(
            ContentChunk::new(ContentBlock::Text(TextContent::new(text)))
                .message_id(message_id.clone()),
        ),
    );
}

/// Send one `agent_thought_chunk` update (model reasoning, not final answer).
fn send_thought_chunk(
    cx: &ConnectionTo<Client>,
    session_id: &SessionId,
    message_id: &MessageId,
    text: &str,
) {
    send_session_update(
        cx,
        session_id,
        SessionUpdate::AgentThoughtChunk(
            ContentChunk::new(ContentBlock::Text(TextContent::new(text)))
                .message_id(message_id.clone()),
        ),
    );
}

/// Send one `session/update`. A failed send means the connection is dying;
/// log and keep going — the final response will surface it.
fn send_session_update(cx: &ConnectionTo<Client>, session_id: &SessionId, update: SessionUpdate) {
    let notification = SessionNotification::new(session_id.clone(), update);
    if let Err(err) = cx.send_notification(notification) {
        warn!(err = ?err, "failed to send session/update notification");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tool::ToolRegistry;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    fn call(id: &str, name: &str, arguments: &str) -> ToolCallRequest {
        ToolCallRequest {
            id: id.into(),
            name: name.into(),
            arguments: arguments.into(),
        }
    }

    fn app_with(tool: impl crate::tool::Tool + 'static) -> AppContext {
        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(tool));
        AppContext::new(Arc::new(registry))
    }

    /// Tool that sleeps forever unless the timeout drops it.
    struct SleepTool;

    #[async_trait::async_trait]
    impl crate::tool::Tool for SleepTool {
        fn name(&self) -> &str {
            "sleep"
        }
        fn description(&self) -> &str {
            "sleeps"
        }
        fn input_schema(&self) -> serde_json::Value {
            serde_json::json!({ "type": "object" })
        }
        async fn execute(
            &self,
            _args: serde_json::Value,
            _ctx: &AppContext,
            cancellation: &CancellationToken,
        ) -> Result<ToolResult, String> {
            tokio::select! {
                _ = tokio::time::sleep(Duration::from_secs(30)) => Ok(ToolResult::text("done")),
                _ = cancellation.cancelled() => Err("cancelled".into()),
            }
        }
    }

    /// Tool that only completes when a sibling call runs alongside it.
    struct BarrierTool(Arc<tokio::sync::Barrier>);

    #[async_trait::async_trait]
    impl crate::tool::Tool for BarrierTool {
        fn name(&self) -> &str {
            "barrier"
        }
        fn description(&self) -> &str {
            "waits for its sibling call"
        }
        fn input_schema(&self) -> serde_json::Value {
            serde_json::json!({ "type": "object" })
        }
        async fn execute(
            &self,
            _args: serde_json::Value,
            _ctx: &AppContext,
            _cancellation: &CancellationToken,
        ) -> Result<ToolResult, String> {
            tokio::time::timeout(Duration::from_secs(5), self.0.wait())
                .await
                .map_err(|_| "barrier never filled: calls did not run in parallel".to_string())?;
            Ok(ToolResult::text("released"))
        }
    }

    // -- execute_one ---------------------------------------------------------

    #[tokio::test]
    async fn known_tool_result_is_returned() {
        let app = app_with(crate::tool::EchoTool);
        let result = execute_one(
            &app,
            &call("c1", "echo", r#"{"message":"hi"}"#),
            Instant::now() + Duration::from_secs(5),
            &CancellationToken::new(),
        )
        .await
        .expect("echo should succeed");
        assert_eq!(result.text, r#"{"echoed":"hi"}"#);
    }

    #[tokio::test]
    async fn unknown_tool_is_an_error() {
        let app = app_with(crate::tool::EchoTool);
        let err = execute_one(
            &app,
            &call("c1", "missing", "{}"),
            Instant::now() + Duration::from_secs(5),
            &CancellationToken::new(),
        )
        .await
        .unwrap_err();
        assert!(err.contains("unknown tool"), "{err}");
    }

    #[tokio::test]
    async fn argument_parsing_rules() {
        let app = app_with(crate::tool::EchoTool);
        // Garbage JSON is an error, not a panic.
        let err = execute_one(
            &app,
            &call("c1", "echo", "{broken"),
            Instant::now() + Duration::from_secs(5),
            &CancellationToken::new(),
        )
        .await
        .unwrap_err();
        assert!(err.contains("malformed JSON"), "{err}");
        // Empty arguments mean `{}` (valid for argument-less tools); echo
        // then rejects the missing `message`.
        let err = execute_one(
            &app,
            &call("c1", "echo", "  "),
            Instant::now() + Duration::from_secs(5),
            &CancellationToken::new(),
        )
        .await
        .unwrap_err();
        assert!(err.contains("message"), "{err}");
    }

    #[tokio::test]
    async fn tool_timeout_fires_promptly() {
        let app = app_with(SleepTool);
        let start = std::time::Instant::now();
        let err = execute_one(
            &app,
            &call("c1", "sleep", "{}"),
            Instant::now() + Duration::from_millis(100),
            &CancellationToken::new(),
        )
        .await
        .unwrap_err();
        assert!(err.contains("timed out"), "{err}");
        assert!(start.elapsed() < Duration::from_secs(5));
    }

    // -- execute_tool_calls fan-out ------------------------------------------

    #[tokio::test]
    async fn tool_fanout_obeys_semaphore_limit() {
        struct ActiveTool(Arc<AtomicUsize>, Arc<AtomicUsize>);
        #[async_trait::async_trait]
        impl crate::tool::Tool for ActiveTool {
            fn name(&self) -> &str {
                "active"
            }
            fn description(&self) -> &str {
                "tracks active calls"
            }
            fn input_schema(&self) -> serde_json::Value {
                serde_json::json!({"type":"object"})
            }
            async fn execute(
                &self,
                _args: serde_json::Value,
                _ctx: &AppContext,
                cancellation: &CancellationToken,
            ) -> Result<ToolResult, String> {
                let active = self.0.fetch_add(1, Ordering::SeqCst) + 1;
                self.1.fetch_max(active, Ordering::SeqCst);
                tokio::select! {
                    _ = tokio::time::sleep(Duration::from_millis(30)) => {},
                    _ = cancellation.cancelled() => {},
                }
                self.0.fetch_sub(1, Ordering::SeqCst);
                Ok(ToolResult::text("ok"))
            }
        }

        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(ActiveTool(active, peak.clone())));
        let app = AppContext::with_execution(
            Arc::new(registry),
            Arc::new(crate::execution::SubprocessBackend),
            Arc::new(tokio::sync::Semaphore::new(2)),
        );
        let calls: Vec<_> = (0..8)
            .map(|i| call(&format!("c{i}"), "active", "{}"))
            .collect();
        let outcomes = execute_tool_calls(
            &app,
            &calls,
            &CancellationToken::new(),
            Instant::now() + Duration::from_secs(3),
            |_, _| {},
        )
        .await;
        assert!(outcomes.iter().all(Result::is_ok));
        assert_eq!(peak.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn queue_wait_counts_toward_the_tool_deadline() {
        let base = app_with(SleepTool);
        // No permits are ever released, so the call can only leave by timeout.
        let app = AppContext::with_execution(
            base.tools.clone(),
            base.execution.clone(),
            Arc::new(tokio::sync::Semaphore::new(0)),
        );
        let start = Instant::now();
        let err = execute_one(
            &app,
            &call("c1", "sleep", "{}"),
            Instant::now() + Duration::from_millis(100),
            &CancellationToken::new(),
        )
        .await
        .unwrap_err();
        assert!(err.contains("timed out"), "{err}");
        assert!(start.elapsed() < Duration::from_secs(2));
    }

    #[tokio::test]
    async fn cancellation_waits_for_tool_cleanup_before_releasing_slot() {
        struct CleanupTool(Arc<AtomicUsize>);
        #[async_trait::async_trait]
        impl crate::tool::Tool for CleanupTool {
            fn name(&self) -> &str {
                "cleanup"
            }
            fn description(&self) -> &str {
                "simulates cancellation cleanup"
            }
            fn input_schema(&self) -> serde_json::Value {
                serde_json::json!({"type":"object"})
            }
            async fn execute(
                &self,
                _args: serde_json::Value,
                _ctx: &AppContext,
                cancellation: &CancellationToken,
            ) -> Result<ToolResult, String> {
                cancellation.cancelled().await;
                tokio::time::sleep(Duration::from_millis(100)).await;
                self.0.store(1, Ordering::SeqCst);
                Err("cancelled after cleanup".into())
            }
        }

        let cleaned = Arc::new(AtomicUsize::new(0));
        let base = app_with(CleanupTool(cleaned.clone()));
        let app = AppContext::with_execution(
            base.tools.clone(),
            base.execution.clone(),
            Arc::new(tokio::sync::Semaphore::new(1)),
        );
        let token = CancellationToken::new();
        let task_token = token.clone();
        let task_app = app.clone();
        let task = tokio::spawn(async move {
            execute_one(
                &task_app,
                &call("c1", "cleanup", "{}"),
                Instant::now() + Duration::from_secs(3),
                &task_token,
            )
            .await
        });

        tokio::time::sleep(Duration::from_millis(20)).await;
        token.cancel();
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(!task.is_finished(), "turn must wait for backend cleanup");
        assert_eq!(cleaned.load(Ordering::SeqCst), 0);
        assert_eq!(app.tool_semaphore.available_permits(), 0);

        assert!(task.await.unwrap().unwrap_err().contains("cancelled"));
        assert_eq!(cleaned.load(Ordering::SeqCst), 1);
        assert_eq!(app.tool_semaphore.available_permits(), 1);
    }

    #[tokio::test]
    async fn independent_calls_run_in_parallel() {
        // Both calls wait on the same 2-party barrier: they only complete if
        // the loop actually runs them concurrently.
        let barrier = Arc::new(tokio::sync::Barrier::new(2));
        let app = app_with(BarrierTool(barrier));
        let calls = vec![call("c1", "barrier", "{}"), call("c2", "barrier", "{}")];
        let token = CancellationToken::new();
        let outcomes = execute_tool_calls(
            &app,
            &calls,
            &token,
            Instant::now() + Duration::from_secs(10),
            |_, _| {},
        )
        .await;
        assert!(
            outcomes.iter().all(|outcome| outcome.is_ok()),
            "{outcomes:?}"
        );
    }

    #[tokio::test]
    async fn cancelled_turn_reports_terminal_results_for_announced_calls() {
        let app = app_with(SleepTool);
        let calls = vec![call("c1", "sleep", "{}")];
        let token = CancellationToken::new();
        token.cancel();

        let fired = Arc::new(AtomicUsize::new(0));
        let counter = fired.clone();
        let outcomes = execute_tool_calls(
            &app,
            &calls,
            &token,
            Instant::now() + Duration::from_secs(5),
            move |_, _| {
                counter.fetch_add(1, Ordering::SeqCst);
            },
        )
        .await;

        assert!(outcomes.iter().all(|outcome| outcome.is_err()));
        assert_eq!(fired.load(Ordering::SeqCst), calls.len());
    }

    #[test]
    fn empty_tool_name_fragment_does_not_clear_known_name() {
        let mut call = PartialToolCall {
            id: "call-1".into(),
            name: "bash".into(),
            arguments: String::new(),
        };
        merge_tool_call_start(&mut call, "call-1".into(), String::new());
        assert_eq!(call.name, "bash");
    }

    // -- title / kind mapping --------------------------------------------------

    #[test]
    fn titles_and_kinds_follow_the_tool_name() {
        let args = serde_json::json!({ "command": "ls -la" });
        assert_eq!(tool_title("bash", &args), "ls -la");
        assert_eq!(tool_title("echo", &args), "Run echo");
        assert_eq!(tool_kind("bash"), ToolKind::Execute);
        assert_eq!(tool_kind("echo"), ToolKind::Other);
    }
}
