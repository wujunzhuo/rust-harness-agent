//! One-turn execution loop and streaming response accumulation.

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use futures::StreamExt;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;
use tracing::Instrument;
use uuid::Uuid;

use crate::agent::BoundAgent;
use crate::context::{ChatMessage, ImageRef, ToolCallRequest};
use crate::error::AgentError;
use crate::llm::{LlmDelta, LlmRequestContext, LlmTokenCounter, validate_completion};
use crate::prompt::{Prepared, build_prompt};
use crate::session::SessionRegistry;
use crate::tool::ToolContext;

use super::event::TurnEvent;
use super::tools::run_tool_calls;

/// Why a turn ended.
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

/// Delivery of live turn events. A transport adapter supplies the closure.
pub type TurnNotifier = Arc<dyn Fn(TurnEvent) + Send + Sync>;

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

/// Maximum tool calls accepted from one assistant response.
const MAX_TOOL_CALLS_PER_RESPONSE: usize = 64;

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
/// Cancellation is cooperative: `token` is fired by `POST /v1/turn/cancel`
/// (via [`crate::session::SessionRegistry::cancel`]) and every await point
/// races against it. A cancelled turn returns [`TurnOutcome::Cancelled`]
/// rather than an error, so callers can treat it as a normal stop.
///
/// Partial model streams are not appended. A tool batch is persisted only
/// with a matching result for every call, including interrupted calls.
///
/// All per-agent state (LLM client, config, tool registry) travels in `bound`,
/// built from the resolved profile when the turn starts; sessions are
/// addressed by `(bound.agent_id, bound.subject_id, session_id)`. The per-turn
/// [`ToolContext`] is built here from `bound`.
#[allow(clippy::too_many_arguments)]
pub async fn run_turn(
    notify: &TurnNotifier,
    sessions: &SessionRegistry,
    subject_id: &str,
    session_id: &str,
    user_text: &str,
    images: Vec<ImageRef>,
    bound: &BoundAgent,
    turn_id: u64,
    token: CancellationToken,
) -> Result<TurnResult, AgentError> {
    // Every event emitted while this turn runs (prompt assembly, LLM client,
    // tool execution, store I/O) inherits these correlation ids.
    let turn_span = tracing::info_span!(
        "turn",
        agent_id = %bound.agent_id,
        subject_id = %subject_id,
        session_id = %session_id,
        turn_id = turn_id,
    );
    run_turn_inner(
        notify, sessions, subject_id, session_id, user_text, images, bound, turn_id, token,
    )
    .instrument(turn_span)
    .await
}

#[allow(clippy::too_many_arguments)]
async fn run_turn_inner(
    notify: &TurnNotifier,
    sessions: &SessionRegistry,
    subject_id: &str,
    session_id: &str,
    user_text: &str,
    images: Vec<ImageRef>,
    bound: &BoundAgent,
    turn_id: u64,
    token: CancellationToken,
) -> Result<TurnResult, AgentError> {
    let agent_id = bound.agent_id.as_str();
    // One absolute budget for the whole turn. Each phase (prompt assembly,
    // LLM calls, semaphore queue and tool execution) is capped by it.
    let turn_deadline = Instant::now() + bound.runtime.config.turn_timeout;
    let request_model = bound.runtime.llm.model().map(str::to_string);
    // Provider-reported usage is per LLM call; a tool loop makes several.
    let mut usage_totals: Option<(u64, u64, u64)> = None;
    let mut reported_model: Option<String> = None;
    let context_cfg = &bound.runtime.config.context;
    let counter = LlmTokenCounter::new(context_cfg.tokenizer);
    // Count once at write time; the cache is stored with the message so later
    // prompt assembly never has to re-encode large tool outputs.
    sessions
        .append_with_model(
            agent_id,
            subject_id,
            session_id,
            turn_id,
            counted(ChatMessage::user(user_text).with_images(images), &counter),
            request_model.clone(),
        )
        .await?;
    // Per-turn tool context: the agent's tool registry and concurrency limit.
    let mut ctx = ToolContext::new(bound.tools.clone(), bound.tool_semaphore.clone());
    // Remote tools (e.g. MCP) scope per-session state with `_meta.session_id`
    // and correlate executions by `_meta.turn_id`.
    ctx.session_id = session_id.to_string();
    ctx.turn_id = turn_id;
    // Extra `_meta` is computed from the verified auth context when the turn
    // is bound; the model cannot supply or alter these values.
    ctx.metadata = bound.metadata.clone();
    // Tools may need the authenticated end-user id (e.g. to sign scoped
    // credentials for per-user data access).
    ctx.subject_id = bound.auth.subject_id.clone();
    let session_id = session_id.to_string();
    let llm_context = LlmRequestContext {
        session_id: session_id.clone(),
        turn_id,
    };
    let tool_specs = ctx.tools.openai_specs();
    let system_prompt = bound
        .tools
        .compose_system_prompt(&bound.runtime.config.system_prompt);
    // Tool definitions count against the model window too.
    let tool_tokens = counter.count(&serde_json::to_string(&tool_specs).unwrap_or_default());

    for iteration in 0..bound.runtime.config.max_tool_iterations {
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
                &system_prompt,
                tool_tokens,
                bound.runtime.llm.as_ref(),
                bound
                    .runtime
                    .config
                    .llm_timeout
                    .min(turn_deadline.saturating_duration_since(Instant::now())),
                sessions,
                agent_id,
                subject_id,
                &session_id,
                &llm_context,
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
                    let id = format!("notice-{iteration}");
                    notify(TurnEvent::MessageStart { id: id.clone() });
                    notify(TurnEvent::Message {
                        id: id.clone(),
                        text: crate::context::INTERRUPTED_TURN_NOTICE.to_string(),
                    });
                    notify(TurnEvent::MessageEnd { id });
                }
                messages
            }
            Prepared::Cancelled => return Ok(TurnOutcome::Cancelled.into()),
        };

        tracing::debug!(
            session_id = %session_id,
            turn_id = turn_id,
            iteration,
            messages = llm_messages.len(),
            tools = tool_specs.len(),
            "calling LLM"
        );

        // One absolute deadline for this LLM call: it starts before `send()`
        // and is carried through headers and the whole stream, so a slow
        // provider cannot spend the budget before the first byte arrives.
        let deadline = turn_deadline.min(Instant::now() + bound.runtime.config.llm_timeout);
        // Opening the HTTP stream (including waiting for headers) races
        // cancellation as well.
        let mut stream = tokio::select! {
            opened = bound.runtime.llm.stream_chat(deadline, llm_messages, &tool_specs, &llm_context) => match opened {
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
        // Each LLM round owns its own visible message and reasoning blocks so
        // tool loops do not merge every round into one card.
        let mut thought_seq = 0usize;
        let mut message_seq = 0usize;
        let mut thought_id: Option<String> = None;
        let mut message_id: Option<String> = None;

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
                            if let Some(id) = message_id.take() {
                                notify(TurnEvent::MessageEnd { id });
                            }
                            if thought_id.is_none() {
                                thought_seq += 1;
                                let id = format!("reasoning-{iteration}-{thought_seq}");
                                notify(TurnEvent::ThoughtStart { id: id.clone() });
                                thought_id = Some(id);
                            }
                            let id = thought_id.clone().unwrap_or_default();
                            notify(TurnEvent::Thought {
                                id,
                                text,
                            });
                        }
                        LlmDelta::Text(text) => {
                            if let Some(id) = thought_id.take() {
                                notify(TurnEvent::ThoughtEnd { id });
                            }
                            if message_id.is_none() {
                                message_seq += 1;
                                let id = format!("assistant-{iteration}-{message_seq}");
                                notify(TurnEvent::MessageStart { id: id.clone() });
                                message_id = Some(id);
                            }
                            let id = message_id.clone().unwrap_or_default();
                            content.push_str(&text);
                            notify(TurnEvent::Message { id, text });
                        }
                        LlmDelta::ToolCallStart { index, id, name } => {
                            if let Some(thought) = thought_id.take() {
                                notify(TurnEvent::ThoughtEnd { id: thought });
                            }
                            if let Some(message) = message_id.take() {
                                notify(TurnEvent::MessageEnd { id: message });
                            }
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
                            if let Some(thought) = thought_id.take() {
                                notify(TurnEvent::ThoughtEnd { id: thought });
                            }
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
        if let Some(id) = thought_id.take() {
            notify(TurnEvent::ThoughtEnd { id });
        }
        if let Some(id) = message_id.take() {
            notify(TurnEvent::MessageEnd { id });
        }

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
        tracing::debug!(
            session_id = %session_id,
            turn_id = turn_id,
            iteration,
            finish_reason = ?finish_reason,
            tool_calls = tool_calls.len(),
            reply_chars = content.chars().count(),
            "LLM response complete"
        );
        validate_completion(finish_reason.as_ref(), !tool_calls.is_empty())?;
        if tool_calls.is_empty() {
            sessions
                .append_with_model(
                    agent_id,
                    subject_id,
                    &session_id,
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
                reported_model.or_else(|| request_model.clone()),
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
        // Calls run in parallel up to the agent-wide semaphore limit. The same
        // absolute deadline covers queueing and execution, and cancellation
        // stops them cooperatively.
        tracing::info!(
            session_id = %session_id,
            turn_id = turn_id,
            calls = calls.len(),
            tools = ?calls.iter().map(|call| call.name.as_str()).collect::<Vec<_>>(),
            "executing tool calls"
        );
        let tool_deadline = turn_deadline.min(Instant::now() + bound.runtime.config.tool_timeout);
        let outcomes = run_tool_calls(
            notify,
            &ctx,
            &session_id,
            turn_id,
            &calls,
            &token,
            tool_deadline,
        )
        .await;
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
            .append_tool_batch(agent_id, subject_id, &session_id, turn_id, batch)
            .await?;
        if token.is_cancelled() {
            return Ok(TurnOutcome::Cancelled.into());
        }
    }

    // Iteration budget exhausted while the model still wanted tools.
    Ok(turn_result(
        TurnOutcome::MaxTurnRequests,
        usage_totals,
        reported_model.or_else(|| request_model.clone()),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
