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

use std::fmt::Write as _;
use std::time::Duration;

use tokio::time::Instant;
use tokio_util::sync::CancellationToken;
use tracing::{debug, warn};

use crate::context::{
    ChatMessage, ContextConfig, KEEP_RECENT_TOOL_RESULTS, Role, SummaryCheckpoint,
    elide_old_tool_results, retention_start, turn_count,
};
use crate::error::AgentError;
use crate::llm::{LlmClient, LlmTokenCounter};
use crate::session::SessionRegistry;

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

const SUMMARY_INSTRUCTION: &str = "You compress the earlier part of an agent conversation into a compact summary. Preserve: the user's goals and constraints; important decisions; commands and their outcomes; and open TODOs. Do not invent facts. Output only the summary, with no preamble.";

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
    cfg: &ContextConfig,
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

fn compose_history(summary: &str, fallback: bool, tail: &[ChatMessage]) -> Vec<ChatMessage> {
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
    cfg: &ContextConfig,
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

enum SummaryAttempt {
    Summary(String),
    Failed,
    Cancelled,
}

async fn summarize_prefix(
    counter: &LlmTokenCounter,
    cfg: &ContextConfig,
    llm: &dyn LlmClient,
    llm_timeout: Duration,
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
        let tokens = counter.count_message_cached(msg);
        if !chunk.is_empty() && chunk_tokens + tokens > chunk_budget {
            match summarize_chunk(counter, cfg, llm, llm_timeout, token, &summary, &chunk).await {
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
        match summarize_chunk(counter, cfg, llm, llm_timeout, token, &summary, &chunk).await {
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

async fn summarize_chunk(
    counter: &LlmTokenCounter,
    cfg: &ContextConfig,
    llm: &dyn LlmClient,
    llm_timeout: Duration,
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
    let request = llm.complete(deadline, messages, cfg.summary_max_tokens as u32);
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
    use crate::agent::config::AgentConfig;
    use crate::llm::TokenizerKind;

    fn test_llm() -> crate::llm::ChatClient {
        let cfg = AgentConfig {
            llm_base_url: "http://127.0.0.1:9/v1".into(),
            llm_api_key: String::new(),
            llm_model: Some("test-model".into()),
            llm_timeout: Duration::from_secs(5),
            tool_timeout: Duration::from_secs(5),
            turn_timeout: Duration::from_secs(30),
            context: ContextConfig::default(),
            system_prompt: String::new(),
            max_tool_iterations: 1,
            max_concurrent_tool_calls: crate::config::DEFAULT_MAX_CONCURRENT_TOOL_CALLS,
        };
        crate::llm::ChatClient::new(&cfg)
    }

    fn test_cfg() -> ContextConfig {
        ContextConfig {
            model_window: 8_192,
            max_output_tokens: 512,
            safety_margin_tokens: 64,
            token_budget: Some(4_000),
            tokenizer: TokenizerKind::Cl100kBase,
            ..ContextConfig::default()
        }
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
            &CancellationToken::new(),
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
            &CancellationToken::new(),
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
    async fn fixed_parts_that_do_not_fit_are_reported_as_overflow() {
        let sessions = SessionRegistry::new();
        let id = sessions.create("agent", "subject").await.unwrap();
        let cfg = ContextConfig {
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
            &CancellationToken::new(),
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
        let cfg = ContextConfig {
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
            &CancellationToken::new(),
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
        let cfg = ContextConfig {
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
            &CancellationToken::new(),
        )
        .await
        .unwrap();
        let Prepared::Prompt { messages, .. } = prepared else {
            panic!("expected a prompt");
        };
        assert_eq!(messages.len(), 2);
        assert!(messages[1].content.starts_with("word word"));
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
