//! Prompt/context assembly for one LLM call.
//!
//! The policy is intentionally ordered and observable:
//!
//! 1. **Elide old tool results** — the prompt keeps a stub; the full text
//!    stays in the session store, and longer-lived file storage is the client's job.
//! 2. **Summarize old turns** — everything older than the retained tail is
//!    compressed by an LLM into a rolling per-session checkpoint. The summary
//!    is prepended to the prompt and the raw messages stop being sent.
//! 3. **Hard-trim** — if summary + tail still exceed the budget, drop the
//!    oldest remaining turns, never the system prompt or the newest turn.
//!
//! If system prompt + tools + newest turn + output reservation cannot fit the
//! configured window, the turn fails with `context_overflow` instead of
//! silently truncating key instructions.

use crate::context::ChatMessage;
use crate::context::ContextPolicy;
use crate::context::KEEP_RECENT_TOOL_RESULTS;
use crate::context::Role;
use crate::context::SummaryCheckpoint;
use crate::context::elide_old_tool_results;
use crate::context::retention_start;
use crate::context::turn_count;
use crate::error::AgentError;
use crate::llm::LlmClient;
use crate::llm::LlmRequestContext;
use crate::llm::LlmTokenCounter;
use crate::llm::REPLY_PRIMING_TOKENS;
use crate::session::SessionRegistry;
use crate::store::Usage;
use std::fmt::Write as _;
use std::time::Duration;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;
use tracing::debug;
use tracing::warn;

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

/// Build the message list for the next LLM call, reading the session snapshot
/// from the store.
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
    let snapshot = sessions
        .snapshot_with_usage(agent_id, subject_id, session_id)
        .await
        .ok_or_else(|| AgentError::SessionNotFound(session_id.to_string()))?;
    build_prompt_from_snapshot(
        cfg,
        system_prompt,
        tool_tokens,
        llm,
        llm_timeout,
        sessions,
        agent_id,
        subject_id,
        session_id,
        llm_context,
        token,
        compression_retry,
        &snapshot.0,
        snapshot.1.as_ref(),
        snapshot.2.as_ref(),
        &mut false,
    )
    .await
}

/// Like [`build_prompt`] but uses a caller-supplied snapshot, letting a turn
/// reuse its in-memory history across tool iterations instead of re-reading
/// the whole event log before every LLM call. Sets `checkpoint_updated` when a
/// new compression checkpoint was persisted, so the caller can invalidate its
/// cached snapshot and reload after the checkpoint.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn build_prompt_from_snapshot(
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
    snapshot_history: &[ChatMessage],
    snapshot_checkpoint: Option<&SummaryCheckpoint>,
    last_usage: Option<&Usage>,
    checkpoint_updated: &mut bool,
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

    // The snapshot contains only events after the newest checkpoint; the
    // checkpoint summary covers the omitted prefix of the full log, so every
    // returned message is active.
    let history = snapshot_history.to_vec();
    let checkpoint = snapshot_checkpoint.cloned();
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
    let last_counts = last_usage;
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
            *checkpoint_updated = true;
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

const SUMMARY_INSTRUCTION: &str = "You compress the earlier part of an agent conversation into a compact summary. Preserve: the user's goals and constraints; important decisions; commands and their outcomes; and open TODOs. Do not invent facts. Output only the summary, with no preamble.";

pub(crate) enum SummaryAttempt {
    Summary(String),
    Failed,
    Cancelled,
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn summarize_prefix(
    counter: &LlmTokenCounter,
    cfg: &ContextPolicy,
    llm: &dyn LlmClient,
    llm_timeout: Duration,
    llm_context: &LlmRequestContext,
    token: &CancellationToken,
    prior: &str,
    prefix: &[ChatMessage],
) -> SummaryAttempt {
    if prefix.is_empty() {
        return SummaryAttempt::Summary(prior.to_string());
    }
    let chunk_budget = cfg.summarization_chunk_budget();
    let mut summary = prior.to_string();
    let mut chunk: Vec<&ChatMessage> = Vec::new();
    let mut chunk_tokens = 0usize;

    for msg in prefix {
        let tokens = counter.count_message(msg);
        if !chunk.is_empty() && chunk_tokens + tokens > chunk_budget {
            match summarize_chunk(
                counter,
                cfg,
                llm,
                llm_timeout,
                llm_context,
                token,
                &summary,
                &chunk,
            )
            .await
            {
                ChunkOutcome::Summary(text) => summary = text,
                ChunkOutcome::Failed => return SummaryAttempt::Failed,
                ChunkOutcome::Cancelled => return SummaryAttempt::Cancelled,
            }
            chunk.clear();
            chunk_tokens = 0;
        }
        chunk.push(msg);
        chunk_tokens += tokens;
    }
    if !chunk.is_empty() {
        match summarize_chunk(
            counter,
            cfg,
            llm,
            llm_timeout,
            llm_context,
            token,
            &summary,
            &chunk,
        )
        .await
        {
            ChunkOutcome::Summary(text) => summary = text,
            ChunkOutcome::Failed => return SummaryAttempt::Failed,
            ChunkOutcome::Cancelled => return SummaryAttempt::Cancelled,
        }
    }
    SummaryAttempt::Summary(summary)
}

enum ChunkOutcome {
    Summary(String),
    Failed,
    Cancelled,
}

#[allow(clippy::too_many_arguments)]
async fn summarize_chunk(
    counter: &LlmTokenCounter,
    cfg: &ContextPolicy,
    llm: &dyn LlmClient,
    llm_timeout: Duration,
    llm_context: &LlmRequestContext,
    token: &CancellationToken,
    prior: &str,
    chunk: &[&ChatMessage],
) -> ChunkOutcome {
    let mut body = String::new();
    if !prior.is_empty() {
        body.push_str("Previous summary:\n");
        body.push_str(prior);
        body.push_str("\n\n");
    }
    body.push_str("Conversation to merge:\n");
    for msg in chunk {
        render_message(&mut body, msg);
    }
    let messages = vec![
        ChatMessage::system(SUMMARY_INSTRUCTION),
        ChatMessage::user(body),
    ];
    // The client owns one absolute deadline covering send, headers and the
    // whole body; start it here, not after headers arrive.
    let deadline = Instant::now() + llm_timeout;
    let request = llm.complete(
        deadline,
        messages,
        cfg.summary_max_tokens as u32,
        llm_context,
    );
    let result = tokio::select! {
        _ = token.cancelled() => return ChunkOutcome::Cancelled,
        result = request => result,
    };
    match result {
        Err(err) => {
            warn!(err = %err, "context summary request failed");
            ChunkOutcome::Failed
        }
        Ok(text) => {
            let text = text.trim();
            if text.is_empty() {
                warn!("context summary was empty");
                ChunkOutcome::Failed
            } else {
                ChunkOutcome::Summary(counter.truncate(text, cfg.summary_max_tokens))
            }
        }
    }
}

fn render_message(out: &mut String, msg: &ChatMessage) {
    match msg.role {
        Role::System => {
            let _ = writeln!(out, "SYSTEM: {}", msg.content);
        }
        Role::Developer => {
            let _ = writeln!(out, "DEVELOPER: {}", msg.content);
        }
        Role::User => {
            let _ = writeln!(out, "USER: {}", msg.content);
        }
        Role::Assistant => {
            let _ = write!(out, "ASSISTANT: {}", msg.content);
            for call in &msg.tool_calls {
                let _ = write!(out, " [tool_call {} {}]", call.name, call.arguments);
            }
            out.push('\n');
        }
        Role::Tool => {
            let name = msg.tool_name.as_deref().unwrap_or("tool");
            let id = msg.tool_call_id.as_deref().unwrap_or("?");
            let _ = writeln!(out, "TOOL {name} (call {id}): {}", msg.content);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use tokio_util::sync::CancellationToken;

    use crate::agent::AgentConfig;
    use crate::context::{ChatMessage, ContextPolicy, Role, SummaryCheckpoint};
    use crate::error::AgentError;
    use crate::llm::TokenizerKind;
    use crate::policy::DEFAULT_MAX_CONCURRENT_TOOL_CALLS;
    use crate::session::SessionRegistry;
    use crate::store::Usage;

    fn test_llm() -> crate::llm::ChatClient {
        let cfg = AgentConfig {
            llm_base_url: "http://127.0.0.1:9/v1".into(),
            llm_api_key: String::new(),
            llm_model: Some("test-model".into()),
            llm_timeout: Duration::from_secs(5),
            tool_timeout: Duration::from_secs(5),
            turn_timeout: Duration::from_secs(30),
            context: ContextPolicy::default(),
            system_prompt: String::new(),
            max_tool_iterations: 1,
            max_concurrent_tool_calls: DEFAULT_MAX_CONCURRENT_TOOL_CALLS,
            max_rate_limit_retries: crate::policy::DEFAULT_MAX_RATE_LIMIT_RETRIES,
            rate_limit_backoff_ms: crate::policy::DEFAULT_RATE_LIMIT_BACKOFF_MS,
            rate_limit_max_backoff_ms: crate::policy::DEFAULT_RATE_LIMIT_MAX_BACKOFF_MS,
            degrade_on_rate_limit: false,
        };
        crate::llm::ChatClient::new(&cfg)
    }

    fn test_cfg() -> ContextPolicy {
        ContextPolicy {
            model_window: 8_192,
            max_output_tokens: 512,
            safety_margin_tokens: 64,
            estimation_margin_tokens: 0,
            token_budget: Some(4_000),
            tokenizer: TokenizerKind::Cl100kBase,
            ..ContextPolicy::default()
        }
    }

    #[tokio::test]
    async fn real_prompt_baseline_avoids_unnecessary_compression() {
        let sessions = SessionRegistry::new();
        let id = sessions.create("agent", "subject").await.unwrap();
        let long = "word ".repeat(1_000);
        sessions
            .append("agent", "subject", &id, 1, ChatMessage::user(long.clone()))
            .await
            .unwrap();
        let seq = sessions.history("agent", "subject", &id).await.unwrap()[0].seq;
        sessions
            .record_usage(
                "agent",
                "subject",
                &id,
                &Usage {
                    covered_seq: seq,
                    prompt_tokens: 50,
                    completion_tokens: 10,
                    last_completion_tokens: 10,
                    reasoning_tokens: 0,
                    llm_calls: 1,
                    estimated: false,
                    turn_id: 1,
                    time: 0,
                },
            )
            .await
            .unwrap();

        let cfg = ContextPolicy {
            model_window: 8_192,
            max_output_tokens: 512,
            safety_margin_tokens: 64,
            estimation_margin_tokens: 0,
            token_budget: Some(1_000),
            ..test_cfg()
        };
        let prepared = build_prompt(
            &cfg,
            "",
            0,
            &test_llm(),
            Duration::from_secs(5),
            &sessions,
            "agent",
            "subject",
            &id,
            &crate::llm::LlmRequestContext::default(),
            &CancellationToken::new(),
            0,
        )
        .await
        .unwrap();
        let Prepared::Prompt { messages, .. } = prepared else {
            panic!("expected a prompt");
        };
        // The real 50-token baseline wins over the locally over-counted ~1000.
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[1].content, long);
    }

    #[tokio::test]
    async fn fast_path_returns_system_plus_history() {
        let sessions = SessionRegistry::new();
        let id = sessions.create("agent", "subject").await.unwrap();
        sessions
            .append("agent", "subject", &id, 1, ChatMessage::user("hello"))
            .await
            .unwrap();
        sessions
            .append("agent", "subject", &id, 1, ChatMessage::assistant("hi"))
            .await
            .unwrap();

        let prepared = build_prompt(
            &test_cfg(),
            "sys",
            10,
            &test_llm(),
            Duration::from_secs(5),
            &sessions,
            "agent",
            "subject",
            &id,
            &crate::llm::LlmRequestContext::default(),
            &CancellationToken::new(),
            0,
        )
        .await
        .unwrap();
        let Prepared::Prompt { messages, .. } = prepared else {
            panic!("expected a prompt");
        };
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[0].role, Role::System);
        assert_eq!(messages[1].content, "hello");
        assert_eq!(messages[2].content, "hi");
    }

    #[tokio::test]
    async fn checkpoint_summary_is_prepended_without_resending_covered_messages() {
        let sessions = SessionRegistry::new();
        let id = sessions.create("agent", "subject").await.unwrap();
        sessions
            .append(
                "agent",
                "subject",
                &id,
                1,
                ChatMessage::user("old question"),
            )
            .await
            .unwrap();
        sessions
            .append(
                "agent",
                "subject",
                &id,
                1,
                ChatMessage::assistant("old answer"),
            )
            .await
            .unwrap();
        sessions
            .set_checkpoint(
                "agent",
                "subject",
                &id,
                SummaryCheckpoint {
                    covered_messages: 2,
                    summary: "the earlier plan".into(),
                    turn_id: 1,
                },
            )
            .await
            .unwrap();

        let prepared = build_prompt(
            &test_cfg(),
            "sys",
            10,
            &test_llm(),
            Duration::from_secs(5),
            &sessions,
            "agent",
            "subject",
            &id,
            &crate::llm::LlmRequestContext::default(),
            &CancellationToken::new(),
            0,
        )
        .await
        .unwrap();
        let Prepared::Prompt { messages, .. } = prepared else {
            panic!("expected a prompt");
        };
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].content, "sys");
        assert!(messages[1].content.contains("the earlier plan"));
        assert!(messages[1].content.contains("summary"));
    }

    #[tokio::test]
    async fn checkpoint_summary_is_followed_by_messages_after_the_checkpoint() {
        let sessions = SessionRegistry::new();
        let id = sessions.create("agent", "subject").await.unwrap();
        sessions
            .append(
                "agent",
                "subject",
                &id,
                1,
                ChatMessage::user("old question"),
            )
            .await
            .unwrap();
        sessions
            .append(
                "agent",
                "subject",
                &id,
                1,
                ChatMessage::assistant("old answer"),
            )
            .await
            .unwrap();
        sessions
            .set_checkpoint(
                "agent",
                "subject",
                &id,
                SummaryCheckpoint {
                    covered_messages: 2,
                    summary: "the earlier plan".into(),
                    turn_id: 1,
                },
            )
            .await
            .unwrap();
        sessions
            .append(
                "agent",
                "subject",
                &id,
                2,
                ChatMessage::user("new question"),
            )
            .await
            .unwrap();
        sessions
            .append(
                "agent",
                "subject",
                &id,
                2,
                ChatMessage::assistant("new answer"),
            )
            .await
            .unwrap();

        let prepared = build_prompt(
            &test_cfg(),
            "sys",
            10,
            &test_llm(),
            Duration::from_secs(5),
            &sessions,
            "agent",
            "subject",
            &id,
            &crate::llm::LlmRequestContext::default(),
            &CancellationToken::new(),
            0,
        )
        .await
        .unwrap();
        let Prepared::Prompt { messages, .. } = prepared else {
            panic!("expected a prompt");
        };
        assert_eq!(messages.len(), 4);
        assert_eq!(messages[0].content, "sys");
        assert!(messages[1].content.contains("the earlier plan"));
        assert_eq!(messages[2].content, "new question");
        assert_eq!(messages[3].content, "new answer");
    }

    #[tokio::test]
    async fn fixed_parts_that_do_not_fit_are_reported_as_overflow() {
        let sessions = SessionRegistry::new();
        let id = sessions.create("agent", "subject").await.unwrap();
        let cfg = ContextPolicy {
            model_window: 100,
            max_output_tokens: 50,
            safety_margin_tokens: 40,
            ..test_cfg()
        };
        let err = build_prompt(
            &cfg,
            "a very long system prompt",
            100,
            &test_llm(),
            Duration::from_secs(5),
            &sessions,
            "agent",
            "subject",
            &id,
            &crate::llm::LlmRequestContext::default(),
            &CancellationToken::new(),
            0,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, AgentError::ContextOverflow { .. }), "{err}");
    }

    #[tokio::test]
    async fn oversized_newest_turn_is_reported_instead_of_truncated() {
        let sessions = SessionRegistry::new();
        let id = sessions.create("agent", "subject").await.unwrap();
        sessions
            .append(
                "agent",
                "subject",
                &id,
                1,
                ChatMessage::user("word ".repeat(3_000)),
            )
            .await
            .unwrap();
        let cfg = ContextPolicy {
            model_window: 2_048,
            max_output_tokens: 256,
            safety_margin_tokens: 64,
            token_budget: Some(300),
            ..test_cfg()
        };
        let err = build_prompt(
            &cfg,
            "sys",
            10,
            &test_llm(),
            Duration::from_secs(5),
            &sessions,
            "agent",
            "subject",
            &id,
            &crate::llm::LlmRequestContext::default(),
            &CancellationToken::new(),
            0,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, AgentError::ContextOverflow { needed, available }
                if needed > available && available == 2_048),
            "{err}"
        );
    }

    #[tokio::test]
    async fn small_explicit_budget_does_not_reject_a_newest_turn_that_fits_the_window() {
        let sessions = SessionRegistry::new();
        let id = sessions.create("agent", "subject").await.unwrap();
        sessions
            .append(
                "agent",
                "subject",
                &id,
                1,
                ChatMessage::user("word ".repeat(1_000)),
            )
            .await
            .unwrap();
        let cfg = ContextPolicy {
            model_window: 4_096,
            max_output_tokens: 256,
            safety_margin_tokens: 64,
            token_budget: Some(300),
            ..test_cfg()
        };
        let prepared = build_prompt(
            &cfg,
            "sys",
            10,
            &test_llm(),
            Duration::from_secs(5),
            &sessions,
            "agent",
            "subject",
            &id,
            &crate::llm::LlmRequestContext::default(),
            &CancellationToken::new(),
            0,
        )
        .await
        .unwrap();
        let Prepared::Prompt { messages, .. } = prepared else {
            panic!("expected a prompt");
        };
        assert_eq!(messages.len(), 2);
        assert!(messages[1].content.starts_with("word word"));
    }

    #[tokio::test]
    async fn prompt_from_caller_snapshot_matches_store_read() {
        let sessions = SessionRegistry::new();
        let id = sessions.create("agent", "subject").await.unwrap();
        sessions
            .append("agent", "subject", &id, 1, ChatMessage::user("hello"))
            .await
            .unwrap();
        let snapshot = sessions
            .snapshot_with_usage("agent", "subject", &id)
            .await
            .unwrap();
        let llm = test_llm();
        let ctx = LlmRequestContext {
            session_id: id.clone(),
            turn_id: 1,
            ..LlmRequestContext::default()
        };
        let cfg = test_cfg();
        let from_store = build_prompt(
            &cfg,
            "system",
            0,
            &llm,
            Duration::from_secs(5),
            &sessions,
            "agent",
            "subject",
            &id,
            &ctx,
            &CancellationToken::new(),
            0,
        )
        .await
        .unwrap();
        let mut updated = false;
        let from_snapshot = build_prompt_from_snapshot(
            &cfg,
            "system",
            0,
            &llm,
            Duration::from_secs(5),
            &sessions,
            "agent",
            "subject",
            &id,
            &ctx,
            &CancellationToken::new(),
            0,
            &snapshot.0,
            snapshot.1.as_ref(),
            snapshot.2.as_ref(),
            &mut updated,
        )
        .await
        .unwrap();
        let Prepared::Prompt { messages: a, .. } = from_store else {
            panic!("expected prompt");
        };
        let Prepared::Prompt { messages: b, .. } = from_snapshot else {
            panic!("expected prompt");
        };
        assert_eq!(a.len(), b.len());
        assert_eq!(a[1].content, b[1].content);
        assert!(!updated);
    }

    #[test]
    fn compose_history_places_summary_and_marker_before_the_tail() {
        let tail = vec![ChatMessage::user("new")];
        let with_summary = compose_history("old stuff", false, &tail);
        assert_eq!(with_summary.len(), 2);
        assert!(with_summary[0].content.contains("old stuff"));
        assert_eq!(with_summary[1].content, "new");

        let fallback = compose_history("old stuff", true, &tail);
        assert_eq!(fallback.len(), 3);
        assert!(fallback[1].content.contains("compression failed"));
    }
}
