//! Prompt assembly, budget enforcement and checkpoint creation.

use std::time::Duration;

use tokio_util::sync::CancellationToken;
use tracing::{debug, warn};

use crate::context::{
    ChatMessage, ContextPolicy, KEEP_RECENT_TOOL_RESULTS, Role, SummaryCheckpoint,
    elide_old_tool_results, retention_start, turn_count,
};
use crate::error::AgentError;
use crate::llm::{LlmClient, LlmRequestContext, LlmTokenCounter, REPLY_PRIMING_TOKENS};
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
        /// Pre-flight estimate of this request's input tokens, including the
        /// system prompt, tool specs and the configured estimation margin.
        /// Recorded when the provider reports no usage.
        estimated_tokens: usize,
    },
    /// The turn's cancellation token fired during summary generation.
    Cancelled,
}

/// Returns whether `history` contains the in-memory marker added by
/// [`crate::session::SessionRegistry::snapshot`] after an interrupted turn.
fn interrupted(history: &[ChatMessage]) -> bool {
    history
        .iter()
        .any(|msg| msg.content == crate::context::INTERRUPTED_TURN_NOTICE)
}

/// Build the prompt result together with its pre-flight token estimate.
fn prepared(
    counter: &LlmTokenCounter,
    cfg: &ContextPolicy,
    messages: Vec<ChatMessage>,
    interrupted: bool,
    tool_tokens: usize,
) -> Prepared {
    let estimated_tokens = counter
        .count_messages(&messages)
        .saturating_add(tool_tokens)
        .saturating_add(cfg.estimation_margin_tokens);
    Prepared::Prompt {
        messages,
        interrupted,
        estimated_tokens,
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
    llm_context: &LlmRequestContext,
    token: &CancellationToken,
    compression_retry: usize,
) -> Result<Prepared, AgentError> {
    // Each retry compresses more aggressively: lower trigger/target ratios and
    // fewer retained tool results. The checkpoint from the first pass is kept,
    // so retries trim the tail instead of re-summarizing the same prefix.
    let mut effective = cfg.clone();
    if compression_retry > 0 {
        let factor = 0.5_f64.powi(compression_retry as i32);
        effective.compress_at_ratio = (cfg.compress_at_ratio * factor).max(0.01);
        effective.summary_target_ratio = (cfg.summary_target_ratio * factor).max(0.01);
    }
    let cfg = &effective;
    let counter = LlmTokenCounter::new(cfg.tokenizer);
    let system = ChatMessage::system(system_prompt);
    let system_tokens = counter.count_message(&system);
    let reserved = system_tokens
        .saturating_add(tool_tokens)
        .saturating_add(cfg.estimation_margin_tokens);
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

    // `snapshot()` returns only events after the newest checkpoint; the
    // checkpoint summary covers the omitted prefix of the full log, so every
    // returned message is active.
    let (history, checkpoint) = sessions
        .snapshot(agent_id, subject_id, session_id)
        .await
        .ok_or_else(|| AgentError::SessionNotFound(session_id.to_string()))?;
    let covered_before = checkpoint
        .as_ref()
        .map(|checkpoint| checkpoint.covered_messages)
        .unwrap_or(0);
    let active = &history;
    let was_interrupted = interrupted(&history);
    let mut summary = checkpoint
        .as_ref()
        .map(|checkpoint| checkpoint.summary.clone())
        .unwrap_or_default();
    let mut summary_tokens = counter.count(&summary);

    let threshold = cfg.compress_threshold(budget);
    // Prefer the provider's real prompt size from the last call as the
    // baseline. `prompt_tokens` includes the system prompt and tool specs;
    // subtract them so it is comparable with the local history budget, then
    // add the locally estimated tokens of messages appended since that call.
    let last_counts = sessions.last_usage(agent_id, subject_id, session_id).await;
    let local_tokens = || {
        counter
            .count_messages(active)
            .saturating_add(summary_tokens)
    };
    let active_tokens = match &last_counts {
        Some(counts)
            if !counts.estimated
                && counts.prompt_tokens > 0
                && counts.prompt_tokens
                    >= (system_tokens + tool_tokens + summary_tokens) as u64 =>
        {
            // The real prompt already contains the system prompt, tool specs
            // and the summary message; subtract all three to get the history
            // portion comparable with the local budget.
            let fixed = (system_tokens + tool_tokens + summary_tokens) as u64;
            let new_tokens: usize = history
                .iter()
                .filter(|msg| msg.seq > counts.covered_seq && msg.seq > 0)
                .map(|msg| counter.count_message(msg))
                .sum();
            ((counts.prompt_tokens - fixed) as usize)
                .saturating_add(new_tokens)
                .saturating_add(REPLY_PRIMING_TOKENS)
        }
        _ => local_tokens(),
    };

    // Fast path: no policy threshold reached. A retry always forces compaction.
    if compression_retry == 0
        && active_tokens < threshold
        && active_tokens <= budget
        && turn_count(active) <= cfg.max_turns
    {
        return Ok(prepared(
            &counter,
            cfg,
            assemble(&system, &summary, active),
            was_interrupted,
            tool_tokens,
        ));
    }

    // Step 1: elide old tool results. If that alone is enough, stop here.
    let elided = elide_old_tool_results(active, KEEP_RECENT_TOOL_RESULTS);
    let elided_tokens = counter
        .count_messages(&elided)
        .saturating_add(summary_tokens);
    if compression_retry == 0
        && elided_tokens < threshold
        && elided_tokens <= budget
        && turn_count(&elided) <= cfg.max_turns
    {
        return Ok(prepared(
            &counter,
            cfg,
            assemble(&system, &summary, &elided),
            was_interrupted,
            tool_tokens,
        ));
    }

    // Step 2: split off an old prefix to summarize and a recent tail to keep.
    let target = cfg.retained_target(budget);
    let prefix_len = retention_start(&elided, &counter, target, cfg.max_turns);
    if prefix_len == 0 {
        // Nothing older to summarize. If it still fits the model window,
        // compression was only triggered by the target ratio (or the explicit
        // budget is smaller than the newest turn) and is unnecessary;
        // otherwise the newest turn alone is oversized.
        if compression_retry > 0
            || (elided_tokens <= hard_budget && turn_count(&elided) <= cfg.max_turns)
        {
            return Ok(prepared(
                &counter,
                cfg,
                assemble(&system, &summary, &elided),
                was_interrupted,
                tool_tokens,
            ));
        }
        return Err(overflow_error(
            &counter,
            cfg,
            &editable_history(&summary, &elided),
            reserved,
        ));
    }

    // Summarize the elided prefix: full old tool outputs remain in the
    // session store, so the summary only sees the elided stubs.
    let prefix = &elided[..prefix_len];
    let mut tail = elided[prefix_len..].to_vec();
    let mut compressed = false;
    let mut fallback = false;
    let mut new_covered = covered_before;

    match summarize_prefix(
        &counter,
        cfg,
        llm,
        llm_timeout,
        llm_context,
        token,
        &summary,
        prefix,
    )
    .await
    {
        SummaryAttempt::Summary(text) => {
            summary = text;
            summary_tokens = counter.count(&summary);
            new_covered = covered_before + prefix_len;
            compressed = true;
        }
        SummaryAttempt::Cancelled => return Ok(Prepared::Cancelled),
        SummaryAttempt::Failed => {
            // Keep the previous checkpoint (it is still valid) and trim the
            // new prefix away, but leave a visible marker. The next turn will
            // retry compression because coverage did not advance.
            fallback = true;
            let available = budget.saturating_sub(summary_tokens);
            let keep_from = retention_start(&elided, &counter, available, cfg.max_turns);
            tail = elided[keep_from..].to_vec();
        }
    }

    let mut history_messages = compose_history(&summary, fallback, &tail);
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

    // Post-compaction sizes are intentionally not re-checked against the
    // window: the provider's response (or a stricter-compression retry) is the
    // authority now. Only the pre-compaction irreducible case above fails here.

    if compressed && new_covered > covered_before && !summary.is_empty() {
        // Record the last covered turn so the checkpoint can be aligned to a
        // turn boundary when records and metadata are stored separately.
        let covered_turn_id = prefix
            .iter()
            .rev()
            .find(|message| message.turn_id > 0)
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
    Ok(prepared(&counter, cfg, out, was_interrupted, tool_tokens))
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

pub(super) fn compose_history(
    summary: &str,
    fallback: bool,
    tail: &[ChatMessage],
) -> Vec<ChatMessage> {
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
