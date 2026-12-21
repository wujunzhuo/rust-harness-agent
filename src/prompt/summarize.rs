//! Summarization requests and message rendering for context compression.

use std::fmt::Write as _;
use std::time::Duration;

use tokio::time::Instant;
use tokio_util::sync::CancellationToken;
use tracing::warn;

use crate::context::{ChatMessage, ContextPolicy, Role};
use crate::llm::{LlmClient, LlmRequestContext, LlmTokenCounter};

const SUMMARY_INSTRUCTION: &str = "You compress the earlier part of an agent conversation into a compact summary. Preserve: the user's goals and constraints; important decisions; commands and their outcomes; and open TODOs. Do not invent facts. Output only the summary, with no preamble.";

pub(super) enum SummaryAttempt {
    Summary(String),
    Failed,
    Cancelled,
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn summarize_prefix(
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
