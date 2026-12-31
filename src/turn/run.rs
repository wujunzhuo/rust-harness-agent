//! One-turn execution loop and streaming response accumulation.

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use futures::StreamExt;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;
use tracing::{Instrument, warn};
use uuid::Uuid;

use crate::agent::BoundAgent;
use crate::context::{ChatMessage, ImageRef, SummaryCheckpoint, ToolCallRequest};
use crate::error::AgentError;
use crate::llm::{LlmDelta, LlmRequestContext, LlmTokenCounter, validate_completion};
use crate::prompt::{Prepared, build_prompt_from_snapshot};
use crate::session::SessionRegistry;
use crate::store::{Usage, now_millis};
use crate::tool::ToolContext;

use super::event::TurnEvent;
use super::tools::run_tool_calls;

/// Active history snapshot kept for the duration of one turn so prompt
/// assembly does not re-read the session store before every LLM call.
struct TurnCache {
    history: Vec<ChatMessage>,
    checkpoint: Option<SummaryCheckpoint>,
    last_usage: Option<Usage>,
}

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

/// Accumulators for the per-turn `usage` record. Input is deliberately
/// kept as the last call's prompt size, never a sum (see [`Usage`]).
#[derive(Debug, Default)]
struct TurnTokenMetrics {
    covered_seq: i64,
    last_prompt_tokens: u64,
    completion_tokens: u64,
    last_completion_tokens: u64,
    reasoning_tokens: u64,
    llm_calls: u32,
    estimated: bool,
}

/// Split a provider's completion total into reasoning vs re-sent output when
/// the provider did not break it out. The character ratio is used as a proxy
/// for the token ratio, anchored on the provider's real total so tokenizer
/// differences mostly cancel out.
fn estimate_reasoning_tokens(
    completion_tokens: u64,
    reasoning_chars: usize,
    output_chars: usize,
) -> u64 {
    let total_chars = reasoning_chars.saturating_add(output_chars);
    if total_chars == 0 || completion_tokens == 0 {
        return 0;
    }
    ((completion_tokens as u128 * reasoning_chars as u128) / total_chars as u128) as u64
}

/// Finish a turn, appending one usage record when it made LLM calls.
#[allow(clippy::too_many_arguments)]
async fn finish_turn(
    sessions: &SessionRegistry,
    agent_id: &str,
    subject_id: &str,
    session_id: &str,
    turn_id: u64,
    outcome: TurnOutcome,
    totals: Option<(u64, u64, u64)>,
    model: Option<String>,
    metrics: &TurnTokenMetrics,
) -> TurnResult {
    if metrics.llm_calls > 0 {
        let counts = Usage {
            covered_seq: metrics.covered_seq,
            prompt_tokens: metrics.last_prompt_tokens,
            completion_tokens: metrics.completion_tokens,
            last_completion_tokens: metrics.last_completion_tokens,
            reasoning_tokens: metrics.reasoning_tokens,
            llm_calls: metrics.llm_calls,
            estimated: metrics.estimated,
            turn_id,
            time: now_millis(),
        };
        if let Err(err) = sessions
            .record_usage(agent_id, subject_id, session_id, &counts)
            .await
        {
            warn!(%session_id, turn_id, err = %err, "failed to record token counts");
        }
    }
    turn_result(outcome, totals, model)
}

/// Maximum tool calls accepted from one assistant response.
const MAX_TOOL_CALLS_PER_RESPONSE: usize = 64;

/// In-band notice emitted when `degrade_on_rate_limit` turns a persistent
/// upstream 429 into a graceful end-of-turn instead of `RUN_ERROR`.
pub const RATE_LIMIT_DEGRADE_NOTICE: &str = "The service is temporarily at capacity, so I'm answering with the results gathered so far. Please try again shortly.";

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
    forwarded_for: Option<String>,
    real_ip: Option<String>,
    user_agent: Option<String>,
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
        notify,
        sessions,
        subject_id,
        session_id,
        user_text,
        images,
        bound,
        turn_id,
        token,
        forwarded_for,
        real_ip,
        user_agent,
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
    forwarded_for: Option<String>,
    real_ip: Option<String>,
    user_agent: Option<String>,
) -> Result<TurnResult, AgentError> {
    let agent_id = bound.agent_id.as_str();
    // One absolute budget for the whole turn. Each phase (prompt assembly,
    // LLM calls, semaphore queue and tool execution) is capped by it.
    let turn_deadline = Instant::now() + bound.runtime.config.turn_timeout;
    let request_model = bound.runtime.llm.model().map(str::to_string);
    // Provider-reported usage is per LLM call; a tool loop makes several.
    let mut usage_totals: Option<(u64, u64, u64)> = None;
    let mut token_metrics = TurnTokenMetrics::default();
    let mut reported_model: Option<String> = None;
    let context_cfg = &bound.runtime.config.context;
    let counter = LlmTokenCounter::new(context_cfg.tokenizer);
    // Active history is loaded once per turn and kept in memory across tool
    // iterations; local appends update it, and a new compression checkpoint
    // invalidates it for one reload. This avoids re-reading the full event log
    // before every LLM call (especially expensive for HTTP session stores).
    let mut cached_history: Option<TurnCache> = None;
    let user_message = sessions
        .append_with_model(
            agent_id,
            subject_id,
            session_id,
            turn_id,
            ChatMessage::user(user_text).with_images(images),
            request_model.clone(),
        )
        .await?;
    if let Some(cache) = &mut cached_history {
        cache.history.push(user_message);
    }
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
    // Every exit of the turn funnels through `finish_turn` so exactly one
    // `usage` record is appended when the turn made LLM calls.
    macro_rules! finish {
        ($outcome:expr, $totals:expr, $model:expr) => {
            finish_turn(
                sessions,
                agent_id,
                subject_id,
                &session_id,
                turn_id,
                $outcome,
                $totals,
                $model,
                &token_metrics,
            )
            .await
        };
    }
    let llm_context = LlmRequestContext {
        session_id: session_id.clone(),
        turn_id,
        forwarded_for,
        real_ip,
        user_agent,
    };
    let tool_specs = ctx.tools.openai_specs();
    let system_prompt = bound
        .tools
        .compose_system_prompt(&bound.runtime.config.system_prompt);
    // Tool definitions count against the model window too.
    let tool_tokens = counter.count(&serde_json::to_string(&tool_specs).unwrap_or_default());

    let mut tool_iteration = 0usize;
    let mut compression_retry = 0usize;
    while tool_iteration < bound.runtime.config.max_tool_iterations {
        let iteration = tool_iteration;
        if token.is_cancelled() {
            return Ok(finish!(TurnOutcome::Cancelled, None, None));
        }
        if Instant::now() >= turn_deadline {
            return Err(AgentError::Timeout);
        }

        // Exact budget, tool-result elision, summary checkpoint, hard trim.
        if cached_history.is_none() {
            let snapshot = sessions
                .snapshot_with_usage(agent_id, subject_id, &session_id)
                .await
                .ok_or_else(|| AgentError::SessionNotFound(session_id.clone()))?;
            cached_history = Some(TurnCache {
                history: snapshot.0,
                checkpoint: snapshot.1,
                last_usage: snapshot.2,
            });
        }
        let cache = cached_history.as_ref().expect("history snapshot");
        let mut checkpoint_updated = false;
        let prepared = tokio::time::timeout_at(
            turn_deadline,
            build_prompt_from_snapshot(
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
                compression_retry,
                &cache.history,
                cache.checkpoint.as_ref(),
                cache.last_usage.as_ref(),
                &mut checkpoint_updated,
            ),
        )
        .await
        .map_err(|_| AgentError::Timeout)??;
        if checkpoint_updated {
            cached_history = None;
        }
        let estimated_tokens;
        let llm_messages = match prepared {
            Prepared::Prompt {
                messages,
                interrupted,
                estimated_tokens: estimate,
            } => {
                estimated_tokens = estimate;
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
            Prepared::Cancelled => return Ok(finish!(TurnOutcome::Cancelled, None, None)),
        };
        token_metrics.covered_seq = llm_messages
            .iter()
            .filter(|msg| msg.seq > 0)
            .map(|msg| msg.seq)
            .max()
            .unwrap_or(0);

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
                Err(_) if token.is_cancelled() => return Ok(finish!(TurnOutcome::Cancelled, None, None)),
                Err(err)
                    if err.is_context_overflow()
                        && compression_retry < context_cfg.max_compression_retries =>
                {
                    tracing::warn!(
                        retry = compression_retry + 1,
                        "provider reported context overflow; retrying with stricter compression"
                    );
                    compression_retry = compression_retry.saturating_add(1);
                    continue;
                }
                Err(AgentError::RateLimited { .. })
                    if bound.runtime.config.degrade_on_rate_limit =>
                {
                    // All bounded 429 retries were exhausted. Instead of
                    // failing the run, tell the client in-band and finish
                    // cleanly with whatever was gathered so far.
                    tracing::warn!(
                        session_id = %session_id,
                        turn_id = turn_id,
                        iteration,
                        "LLM rate limit exhausted; degrading gracefully"
                    );
                    // Persist the notice as the final assistant message so the
                    // history stays balanced: otherwise the last stored user/tool
                    // message makes the next turn look interrupted.
                    let notice_model = reported_model.clone().or_else(|| request_model.clone());
                    match sessions
                        .append_with_model(
                            agent_id,
                            subject_id,
                            &session_id,
                            turn_id,
                            ChatMessage::assistant(RATE_LIMIT_DEGRADE_NOTICE.to_string()),
                            notice_model.clone(),
                        )
                        .await
                    {
                        Ok(msg) => {
                            if let Some(cache) = &mut cached_history {
                                cache.history.push(msg);
                            }
                        }
                        Err(err) => {
                            warn!(%session_id, turn_id, %err, "failed to persist rate-limit degrade notice");
                        }
                    }
                    let id = format!("rate-limit-notice-{iteration}");
                    notify(TurnEvent::MessageStart { id: id.clone() });
                    notify(TurnEvent::Message {
                        id: id.clone(),
                        text: RATE_LIMIT_DEGRADE_NOTICE.to_string(),
                    });
                    notify(TurnEvent::MessageEnd { id });
                    return Ok(finish!(
                        TurnOutcome::EndTurn,
                        usage_totals,
                        notice_model
                    ));
                }
                Err(err) => return Err(err),
            },
            _ = token.cancelled() => return Ok(finish!(TurnOutcome::Cancelled, None, None)),
        };
        // A successful call resets the retry budget for the next tool step.
        compression_retry = 0;

        let mut content = String::new();
        let mut response_model: Option<String> = None;
        // Usage for this call only; `usage_totals` accumulates across the tool loop.
        let mut call_usage: Option<(u64, u64, u64)> = None;
        let mut call_reasoning_tokens: Option<u64> = None;
        // Character counts for the reasoning/reply split when the provider
        // reports only a combined completion total.
        let mut reasoning_chars: usize = 0;
        let mut output_chars: usize = 0;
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
                            reasoning_tokens,
                        } => {
                            if reasoning_tokens.is_some() {
                                call_reasoning_tokens = reasoning_tokens;
                            }
                            let reported = call_usage.get_or_insert((0, 0, 0));
                            reported.0 = reported.0.saturating_add(prompt_tokens);
                            reported.1 = reported.1.saturating_add(completion_tokens);
                            reported.2 = reported.2.saturating_add(total_tokens);
                            let totals = usage_totals.get_or_insert((0, 0, 0));
                            totals.0 = totals.0.saturating_add(prompt_tokens);
                            totals.1 = totals.1.saturating_add(completion_tokens);
                            totals.2 = totals.2.saturating_add(total_tokens);
                        }
                        LlmDelta::Reasoning(text) => {
                            reasoning_chars = reasoning_chars.saturating_add(text.chars().count());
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
                            output_chars = output_chars.saturating_add(text.chars().count());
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
                            output_chars = output_chars.saturating_add(name.chars().count());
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
                            output_chars = output_chars.saturating_add(fragment.chars().count());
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
            StreamEnd::Cancelled => return Ok(finish!(TurnOutcome::Cancelled, None, None)),
            StreamEnd::Failed(err) => {
                // A cancellation racing the error wins: report `cancelled`.
                if token.is_cancelled() {
                    return Ok(finish!(TurnOutcome::Cancelled, None, None));
                }
                return Err(err);
            }
            StreamEnd::Eof => {}
        }

        // One record per turn. Store the last call's prompt size, never a sum:
        // every call re-sends the system prompt and the accumulated history.
        // Only output tokens are summed (for display), reasoning included.
        token_metrics.llm_calls = token_metrics.llm_calls.saturating_add(1);
        match call_usage {
            Some((input, output, _)) => {
                token_metrics.last_prompt_tokens = input;
                token_metrics.completion_tokens =
                    token_metrics.completion_tokens.saturating_add(output);
                token_metrics.last_completion_tokens = output;
                token_metrics.reasoning_tokens = call_reasoning_tokens.unwrap_or_else(|| {
                    estimate_reasoning_tokens(output, reasoning_chars, output_chars)
                });
            }
            None => {
                let mut output_tokens = counter.count(&content);
                for call in tool_calls.values() {
                    output_tokens = output_tokens.saturating_add(counter.count(&call.name));
                    output_tokens = output_tokens.saturating_add(counter.count(&call.arguments));
                }
                let output = output_tokens as u64;
                token_metrics.last_prompt_tokens = estimated_tokens as u64;
                token_metrics.completion_tokens =
                    token_metrics.completion_tokens.saturating_add(output);
                token_metrics.last_completion_tokens = output;
                token_metrics.reasoning_tokens =
                    estimate_reasoning_tokens(output, reasoning_chars, output_chars);
                token_metrics.estimated = true;
            }
        }

        if token.is_cancelled() {
            return Ok(finish!(TurnOutcome::Cancelled, None, None));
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
            let assistant_message = sessions
                .append_with_model(
                    agent_id,
                    subject_id,
                    &session_id,
                    turn_id,
                    ChatMessage::assistant(content),
                    response_model,
                )
                .await?;
            if let Some(cache) = &mut cached_history {
                cache.history.push(assistant_message);
            }
            if token.is_cancelled() {
                return Ok(finish!(TurnOutcome::Cancelled, None, None));
            }
            return Ok(finish!(
                TurnOutcome::EndTurn,
                usage_totals,
                reported_model.or_else(|| request_model.clone())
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
            ChatMessage::assistant_with_tool_calls(content, calls.clone()),
            response_model,
        ));
        for (call, outcome) in calls.iter().zip(outcomes) {
            let message = match outcome {
                Ok(result) => ChatMessage::tool(&call.id, &call.name, result.text),
                Err(message) => {
                    ChatMessage::tool(&call.id, &call.name, format!("error: {message}"))
                }
            };
            batch.push((message, request_model.clone()));
        }
        let appended = sessions
            .append_tool_batch(agent_id, subject_id, &session_id, turn_id, batch)
            .await?;
        if let Some(cache) = &mut cached_history {
            cache.history.extend(appended);
        }
        if token.is_cancelled() {
            return Ok(finish!(TurnOutcome::Cancelled, None, None));
        }
        tool_iteration = tool_iteration.saturating_add(1);
    }

    // Iteration budget exhausted while the model still wanted tools.
    Ok(finish!(
        TurnOutcome::MaxTurnRequests,
        usage_totals,
        reported_model.or_else(|| request_model.clone())
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::{AgentConfig, AgentRuntime, BoundAgent};
    use crate::auth::AuthContext;
    use crate::llm::{Deadline, DeltaStream, LlmClient};
    use crate::tool::ToolRegistry;
    use async_trait::async_trait;
    use serde_json::Value;
    use std::sync::Mutex;

    #[test]
    fn reasoning_split_uses_character_ratio() {
        // 300 reasoning chars vs 100 reply chars -> 3/4 of 80 tokens = 60.
        assert_eq!(estimate_reasoning_tokens(80, 300, 100), 60);
        assert_eq!(estimate_reasoning_tokens(80, 0, 100), 0);
        assert_eq!(estimate_reasoning_tokens(0, 300, 100), 0);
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

    struct RateLimitedLlm {
        seen_context: Mutex<Option<LlmRequestContext>>,
    }

    #[async_trait]
    impl LlmClient for RateLimitedLlm {
        fn model(&self) -> Option<&str> {
            Some("mock-model")
        }

        async fn stream_chat(
            &self,
            _deadline: Deadline,
            _messages: Vec<ChatMessage>,
            _tools: &[Value],
            context: &LlmRequestContext,
        ) -> Result<DeltaStream, AgentError> {
            *self.seen_context.lock().unwrap() = Some(context.clone());
            Err(AgentError::RateLimited {
                retry_after_ms: None,
            })
        }

        async fn complete(
            &self,
            _deadline: Deadline,
            _messages: Vec<ChatMessage>,
            _max_completion_tokens: u32,
            _context: &LlmRequestContext,
        ) -> Result<String, AgentError> {
            Err(AgentError::RateLimited {
                retry_after_ms: None,
            })
        }
    }

    fn rate_limited_binding(degrade: bool) -> (BoundAgent, Arc<RateLimitedLlm>) {
        let llm = Arc::new(RateLimitedLlm {
            seen_context: Mutex::new(None),
        });
        let shared = llm.clone();
        let config = Arc::new(AgentConfig {
            llm_base_url: "http://127.0.0.1:9/v1".into(),
            llm_api_key: String::new(),
            llm_model: Some("mock-model".into()),
            llm_timeout: std::time::Duration::from_secs(5),
            tool_timeout: std::time::Duration::from_secs(5),
            turn_timeout: std::time::Duration::from_secs(10),
            context: crate::context::ContextPolicy::default(),
            system_prompt: String::new(),
            max_tool_iterations: 1,
            max_concurrent_tool_calls: 2,
            max_rate_limit_retries: 0,
            rate_limit_backoff_ms: 0,
            rate_limit_max_backoff_ms: 0,
            degrade_on_rate_limit: degrade,
        });
        let bound = BoundAgent {
            metadata: serde_json::Map::new(),
            agent_id: "agent".into(),
            subject_id: "subject".into(),
            auth: AuthContext {
                agent_id: "agent".into(),
                subject_id: "subject".into(),
                model: None,
                llm_base_url: None,
            },
            runtime: AgentRuntime { llm, config },
            tools: Arc::new(ToolRegistry::new()),
            tool_semaphore: Arc::new(tokio::sync::Semaphore::new(2)),
        };
        (bound, shared)
    }

    #[tokio::test]
    async fn rate_limit_degrade_emits_notice_and_finishes_turn() {
        let (bound, llm) = rate_limited_binding(true);
        let sessions = SessionRegistry::new();
        let session_id = sessions.create("agent", "subject").await.unwrap();
        let events = Arc::new(Mutex::new(Vec::<TurnEvent>::new()));
        let sink = events.clone();
        let notify: TurnNotifier = Arc::new(move |event| sink.lock().unwrap().push(event));

        let result = run_turn(
            &notify,
            &sessions,
            "subject",
            &session_id,
            "hello",
            Vec::new(),
            &bound,
            1,
            CancellationToken::new(),
            Some("203.0.113.7".into()),
            Some("203.0.113.7".into()),
            Some("test-client".into()),
        )
        .await
        .expect("degraded rate limit should not fail the turn");
        assert_eq!(result.outcome, TurnOutcome::EndTurn);

        {
            let events = events.lock().unwrap();
            let notice_id = events.iter().find_map(|event| match event {
                TurnEvent::Message { id, text } if text == RATE_LIMIT_DEGRADE_NOTICE => {
                    Some(id.clone())
                }
                _ => None,
            });
            let notice_id = notice_id.expect("in-band rate limit notice");
            assert!(events.contains(&TurnEvent::MessageStart {
                id: notice_id.clone()
            }));
            assert!(events.contains(&TurnEvent::MessageEnd { id: notice_id }));
        }

        let context = llm.seen_context.lock().unwrap().clone().unwrap();
        assert_eq!(context.forwarded_for.as_deref(), Some("203.0.113.7"));
        assert_eq!(context.real_ip.as_deref(), Some("203.0.113.7"));
        assert_eq!(context.user_agent.as_deref(), Some("test-client"));

        // The degrade notice is persisted as the final assistant message so the
        // stored history is balanced and the next turn is not flagged interrupted.
        let (history, _, _) = sessions
            .snapshot_with_usage("agent", "subject", &session_id)
            .await
            .unwrap();
        let last = history.last().expect("persisted assistant notice");
        assert_eq!(last.role, crate::context::Role::Assistant);
        assert_eq!(last.content, RATE_LIMIT_DEGRADE_NOTICE);
        assert!(last.tool_calls.is_empty());
    }

    #[tokio::test]
    async fn rate_limit_still_errors_when_degrade_is_disabled() {
        let (bound, _) = rate_limited_binding(false);
        let sessions = SessionRegistry::new();
        let session_id = sessions.create("agent", "subject").await.unwrap();
        let notify: TurnNotifier = Arc::new(|_| {});
        let result = run_turn(
            &notify,
            &sessions,
            "subject",
            &session_id,
            "hello",
            Vec::new(),
            &bound,
            1,
            CancellationToken::new(),
            None,
            None,
            None,
        )
        .await;
        assert!(matches!(result, Err(AgentError::RateLimited { .. })));
    }
}
