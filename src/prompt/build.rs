//! Prompt assembly, budget enforcement and checkpoint creation.

use std::time::Duration;

use tokio_util::sync::CancellationToken;
use tracing::{debug, warn};

use crate::context::{
    ChatMessage, ContextPolicy, KEEP_RECENT_TOOL_RESULTS, Role, SummaryCheckpoint,
    elide_old_tool_results, retention_start, turn_count,
};
use crate::error::AgentError;
use crate::llm::{LlmClient, LlmTokenCounter};
use crate::session::SessionRegistry;

use super::summarize::{SummaryAttempt, summarize_prefix};

/// Result of preparing one prompt.
#[derive(Debug)]
pub enum Prepared {
    Prompt {
        messages: Vec<ChatMessage>,
        /// A turn interrupted by a restart was aligned in memory; the caller
        /// should tell the client before streaming the new answer.
        interrupted: bool,
    },
    /// The turn's cancellation token fired during summary generation.
    Cancelled,
}

/// The in-memory marker added by [`crate::session::SessionRegistry::snapshot`]
/// when a session is loaded after an interrupted turn.
fn interrupted(history: &[ChatMessage]) -> bool {
    history
        .iter()
        .any(|msg| msg.content == crate::context::INTERRUPTED_TURN_NOTICE)
}


/// Fill cached token counts for messages that do not have one yet (legacy
/// rows, elided stubs, synthetic notices). BPE is CPU-bound: run it on a
/// blocking thread so prompt assembly never stalls a tokio worker.
async fn fill_token_counts(
    counter: LlmTokenCounter,
    messages: &mut [ChatMessage],
    sessions: &SessionRegistry,
    agent_id: &str,
    subject_id: &str,
    session_id: &str,
) {
    let pending: Vec<ChatMessage> = messages
        .iter()
        .filter(|msg| msg.tokens.is_none())
        .cloned()
        .collect();
    if pending.is_empty() {
        return;
    }
    let counted = tokio::task::spawn_blocking(move || {
        pending
            .iter()
            .map(|msg| counter.count_message(msg) as u64)
            .collect::<Vec<_>>()
    })
    .await;
    let counts = counted.unwrap_or_else(|_| {
        messages
            .iter()
            .filter(|msg| msg.tokens.is_none())
            .map(|msg| counter.count_message(msg) as u64)
            .collect()
    });
    let mut writeback = Vec::new();
    let mut iter = counts.into_iter();
    for msg in messages.iter_mut() {
        if msg.tokens.is_none() {
            let count = iter.next().unwrap_or(0);
            // A stored row with a stale tokenizer gets its count corrected.
            // Synthetic messages (seq == 0) and locally elided stubs
            // (tokenizer == None) must never overwrite the stored row.
            if msg.seq > 0 && msg.tokenizer.is_some() {
                writeback.push((msg.seq, count, counter.kind().as_u8()));
            }
            msg.tokens = Some(count);
            msg.tokenizer = Some(counter.kind());
        }
    }
    if !writeback.is_empty() {
        let _ = sessions
            .cache_token_counts(agent_id, subject_id, session_id, writeback)
            .await;
    }
}

/// Build the message list for the next LLM call.
#[allow(clippy::too_many_arguments)]
pub async fn build_prompt(
    cfg: &ContextPolicy,
    system_prompt: &str,
    tool_tokens: usize,
    llm: &dyn LlmClient,
    llm_timeout: Duration,
    sessions: &SessionRegistry,
    agent_id: &str,
    subject_id: &str,
    session_id: &str,
    token: &CancellationToken,
) -> Result<Prepared, AgentError> {
    let counter = LlmTokenCounter::new(cfg.tokenizer);
    let system = ChatMessage::system(system_prompt);
    let system_tokens = counter.count_message(&system);
    let reserved = system_tokens.saturating_add(tool_tokens);
    let hard_budget = match cfg.window_budget(reserved) {
        Some(budget) => budget,
        None => {
            return Err(AgentError::ContextOverflow {
                needed: reserved
                    .saturating_add(cfg.max_output_tokens)
                    .saturating_add(cfg.safety_margin_tokens),
                available: cfg.model_window,
            });
        }
    };
    let budget = cfg.token_budget.unwrap_or(hard_budget).min(hard_budget);

    let (mut history, checkpoint) = sessions
        .snapshot(agent_id, subject_id, session_id)
        .await
        .ok_or_else(|| AgentError::SessionNotFound(session_id.to_string()))?;
    let covered = checkpoint
        .as_ref()
        .map(|checkpoint| {
            if checkpoint.turn_id == 0 {
                // Checkpoint written before turn_id existed.
                return checkpoint.covered_messages.min(history.len());
            }
            // Coverage is bounded by both the recorded count and the turns the
            // checkpoint actually summarizes. If the record store lags behind
            // the metadata store, the summary never eats unseen messages.
            let covered_by_turn = history
                .iter()
                .take_while(|message| message.turn_id <= checkpoint.turn_id)
                .count();
            checkpoint.covered_messages.min(covered_by_turn)
        })
        .unwrap_or(0);
    // Counts are bound to the tokenizer that produced them. A switch makes
    // every cached count stale; keep the old tokenizer as a marker so the
    // corrected count can be written back.
    for msg in &mut history {
        if msg.tokenizer.is_some() && msg.tokenizer != Some(cfg.tokenizer) {
            msg.tokens = None;
        }
    }
    // Old rows may not have a stored count. Fill them once, off the runtime
    // worker, so all later budget checks reuse integers.
    fill_token_counts(
        counter,
        &mut history[covered..],
        sessions,
        agent_id,
        subject_id,
        session_id,
    )
    .await;
    let active = &history[covered..];
    let was_interrupted = interrupted(&history);
    let mut summary = checkpoint
        .as_ref()
        .map(|checkpoint| checkpoint.summary.clone())
        .unwrap_or_default();
    let mut summary_tokens = counter.count(&summary);

    let threshold = cfg.compress_threshold(budget);
    let active_tokens = counter
        .count_messages(active)
        .saturating_add(summary_tokens);

    // Fast path: no policy threshold reached.
    if active_tokens < threshold && active_tokens <= budget && turn_count(active) <= cfg.max_turns {
        return Ok(Prepared::Prompt {
            messages: assemble(&system, &summary, active),
            interrupted: was_interrupted,
        });
    }

    // Step 1: elide old tool results. If that alone is enough, stop here.
    let mut elided = elide_old_tool_results(active, KEEP_RECENT_TOOL_RESULTS);
    fill_token_counts(
        counter,
        &mut elided,
        sessions,
        agent_id,
        subject_id,
        session_id,
    )
    .await;
    let elided_tokens = counter
        .count_messages(&elided)
        .saturating_add(summary_tokens);
    if elided_tokens < threshold && elided_tokens <= budget && turn_count(&elided) <= cfg.max_turns
    {
        return Ok(Prepared::Prompt {
            messages: assemble(&system, &summary, &elided),
            interrupted: was_interrupted,
        });
    }

    // Step 2: split off an old prefix to summarize and a recent tail to keep.
    let target = cfg.retained_target(budget);
    let prefix_len = retention_start(&elided, &counter, target, cfg.max_turns);
    if prefix_len == 0 {
        // Nothing older to summarize. If it still fits the model window,
        // compression was only triggered by the target ratio (or the explicit
        // budget is smaller than the newest turn) and is unnecessary;
        // otherwise the newest turn alone is oversized.
        if elided_tokens <= hard_budget && turn_count(&elided) <= cfg.max_turns {
            return Ok(Prepared::Prompt {
                messages: assemble(&system, &summary, &elided),
                interrupted: was_interrupted,
            });
        }
        return Err(overflow_error(
            &counter,
            cfg,
            &editable_history(&summary, &elided),
            reserved,
        ));
    }

    // Summarize the elided prefix: full old tool outputs are already on disk
    // behind their refs, so the summary only needs the stubs.
    let prefix = &elided[..prefix_len];
    let mut tail = elided[prefix_len..].to_vec();
    let mut compressed = false;
    let mut fallback = false;
    let mut new_covered = covered;

    match summarize_prefix(&counter, cfg, llm, llm_timeout, token, &summary, prefix).await {
        SummaryAttempt::Summary(text) => {
            summary = text;
            summary_tokens = counter.count(&summary);
            new_covered = covered + prefix_len;
            compressed = true;
        }
        SummaryAttempt::Cancelled => return Ok(Prepared::Cancelled),
        SummaryAttempt::Failed => {
            // Keep the previous checkpoint (it is still valid) and trim the
            // new prefix away, but leave a visible marker. The next turn will
            // retry compression because `covered` did not advance.
            fallback = true;
            let available = budget.saturating_sub(summary_tokens);
            let keep_from = retention_start(&elided, &counter, available, cfg.max_turns);
            tail = elided[keep_from..].to_vec();
        }
    }

    let mut history_messages = compose_history(&summary, fallback, &tail);
    fill_token_counts(
        counter,
        &mut history_messages,
        sessions,
        agent_id,
        subject_id,
        session_id,
    )
    .await;
    if counter.count_messages(&history_messages) > budget {
        // Final hard trim: keep as much of the recent tail as the budget
        // allows, but never drop the summary/marker or the newest turn.
        let leading_len = history_messages.len().saturating_sub(tail.len());
        let leading_tokens = counter.count_messages(&history_messages[..leading_len]);
        let available = budget.saturating_sub(leading_tokens);
        let keep_from = retention_start(&tail, &counter, available, cfg.max_turns);
        if keep_from > 0 {
            warn!(
                dropped = keep_from,
                "dropping recent turns to fit the context budget"
            );
            tail = tail[keep_from..].to_vec();
            history_messages = compose_history(&summary, fallback, &tail);
            fill_token_counts(
                counter,
                &mut history_messages,
                sessions,
                agent_id,
                subject_id,
                session_id,
            )
            .await;
            // Make the loss explicit rather than silent.
            let notice =
                ChatMessage::system("[Some recent turns were omitted to fit the context window.]");
            let notice_pos = history_messages
                .iter()
                .take_while(|msg| msg.role == Role::System && msg.content.starts_with('['))
                .count();
            history_messages.insert(notice_pos, notice);
        }
    }

    // The soft target may be exceeded by the newest turn; only the hard model
    // window is a failure.
    if counter.count_messages(&history_messages) > hard_budget {
        return Err(overflow_error(&counter, cfg, &history_messages, reserved));
    }

    if compressed && new_covered > covered && !summary.is_empty() {
        // Record the last covered turn so the checkpoint can be aligned to a
        // turn boundary when records and metadata are stored separately.
        let covered_turn_id = history
            .get(new_covered.saturating_sub(1))
            .map(|message| message.turn_id)
            .unwrap_or(0);
        let checkpoint = SummaryCheckpoint {
            covered_messages: new_covered,
            summary: summary.clone(),
            turn_id: covered_turn_id,
        };
        if let Err(err) = sessions
            .set_checkpoint(agent_id, subject_id, session_id, checkpoint)
            .await
        {
            warn!(err = %err, "failed to store summary checkpoint");
        } else {
            debug!(
                covered = new_covered,
                summary_tokens,
                total = history.len(),
                "context checkpoint updated"
            );
        }
    }

    let mut out = Vec::with_capacity(history_messages.len() + 1);
    out.push(system);
    out.extend(history_messages);
    Ok(Prepared::Prompt {
        messages: out,
        interrupted: was_interrupted,
    })
}

fn assemble(system: &ChatMessage, summary: &str, tail: &[ChatMessage]) -> Vec<ChatMessage> {
    let mut out = Vec::with_capacity(tail.len() + 2);
    out.push(system.clone());
    if !summary.is_empty() {
        out.push(summary_message(summary));
    }
    out.extend_from_slice(tail);
    out
}

fn summary_message(summary: &str) -> ChatMessage {
    ChatMessage::system(format!(
        "[Earlier conversation summary; older messages omitted]\n{summary}"
    ))
}

pub(super) fn compose_history(summary: &str, fallback: bool, tail: &[ChatMessage]) -> Vec<ChatMessage> {
    let mut out = Vec::with_capacity(tail.len() + 2);
    if !summary.is_empty() {
        out.push(summary_message(summary));
    }
    if fallback {
        out.push(ChatMessage::system(
            "[Older conversation was omitted because summary compression failed.]",
        ));
    }
    out.extend_from_slice(tail);
    out
}

fn editable_history(summary: &str, tail: &[ChatMessage]) -> Vec<ChatMessage> {
    compose_history(summary, false, tail)
}

fn overflow_error(
    counter: &LlmTokenCounter,
    cfg: &ContextPolicy,
    history: &[ChatMessage],
    reserved: usize,
) -> AgentError {
    let needed = counter
        .count_messages(history)
        .saturating_add(reserved)
        .saturating_add(cfg.max_output_tokens)
        .saturating_add(cfg.safety_margin_tokens);
    AgentError::ContextOverflow {
        needed,
        available: cfg.model_window,
    }
}
