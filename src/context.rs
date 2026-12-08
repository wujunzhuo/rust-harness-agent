//! Session message model and context policy.
//!
//! History is append-only in a session. Before each LLM call the prompt
//! builder (see [`crate::prompt`]) applies this policy, in order:
//!
//! 1. elide the oldest tool results (their full text stays retrievable via a
//!    `tool_result_get` reference);
//! 2. summarize older turns into a per-session checkpoint (an LLM call) and
//!    keep only a recent tail;
//! 3. hard-trim the oldest remaining turns if even the summary + tail do not
//!    fit.
//!
//! The system prompt and the newest turn are never dropped. If those alone
//! exceed the window the turn fails with a `context_overflow` error instead of
//! silently truncating instructions.

use serde::{Deserialize, Serialize};

use crate::tokens::TokenCounter;

/// Default total context window assumed for an app that does not override it.
pub const DEFAULT_MODEL_WINDOW: usize = 32_768;
/// Default tokens reserved for the model's reply.
pub const DEFAULT_MAX_OUTPUT_TOKENS: usize = 4_096;
/// Default safety headroom below the theoretical window.
pub const DEFAULT_SAFETY_MARGIN_TOKENS: usize = 512;
/// Default maximum retained user turns.
pub const DEFAULT_MAX_TURNS: usize = 64;
/// Default fraction of the budget that triggers compression.
pub const DEFAULT_COMPRESS_AT_RATIO: f64 = 0.8;
/// Default target fill fraction after compression.
pub const DEFAULT_SUMMARY_TARGET_RATIO: f64 = 0.6;
/// Default size of a generated summary.
pub const DEFAULT_SUMMARY_MAX_TOKENS: usize = 1_024;
/// Default preview size injected for an externalized tool result.
pub const DEFAULT_TOOL_PREVIEW_TOKENS: usize = 1_024;
/// Default size above which a tool result is externalized.
pub const DEFAULT_TOOL_EXTERNALIZE_TOKENS: usize = 2_048;
/// How many of the newest tool results are never elided.
pub const KEEP_RECENT_TOOL_RESULTS: usize = 4;

/// Role of an internal chat message. Mirrors the OpenAI-compatible chat
/// completions format used by [`crate::llm`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

/// One tool invocation requested by the model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCallRequest {
    /// Provider-assigned call id, echoed back in the tool result message.
    pub id: String,
    /// Tool name to execute.
    pub name: String,
    /// Raw JSON arguments, accumulated from stream fragments.
    pub arguments: String,
}

/// One message in a session's history.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: Role,
    pub content: String,
    /// Assistant messages only: tool calls requested by the model.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCallRequest>,
    /// Tool result messages only: id of the [`ToolCallRequest`] answered.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Tool result messages only: tool name (for display/logging).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
    /// Tool result messages only: reference id of the externalized full output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_result_ref: Option<String>,
    /// Tool result messages only: total character count of the full output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_result_chars: Option<usize>,
}

impl ChatMessage {
    fn new(role: Role, content: String) -> Self {
        Self {
            role,
            content,
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_name: None,
            tool_result_ref: None,
            tool_result_chars: None,
        }
    }

    pub fn system(content: impl Into<String>) -> Self {
        Self::new(Role::System, content.into())
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self::new(Role::User, content.into())
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new(Role::Assistant, content.into())
    }

    pub fn assistant_with_tool_calls(
        content: impl Into<String>,
        tool_calls: Vec<ToolCallRequest>,
    ) -> Self {
        let mut msg = Self::new(Role::Assistant, content.into());
        msg.tool_calls = tool_calls;
        msg
    }

    pub fn tool(
        call_id: impl Into<String>,
        name: impl Into<String>,
        content: impl Into<String>,
    ) -> Self {
        let mut msg = Self::new(Role::Tool, content.into());
        msg.tool_call_id = Some(call_id.into());
        msg.tool_name = Some(name.into());
        msg
    }

    /// A tool result whose full text lives in the session artifact store.
    pub fn tool_with_ref(
        call_id: impl Into<String>,
        name: impl Into<String>,
        preview: impl Into<String>,
        reference: impl Into<String>,
        total_chars: usize,
    ) -> Self {
        let mut msg = Self::tool(call_id, name, preview);
        msg.tool_result_ref = Some(reference.into());
        msg.tool_result_chars = Some(total_chars);
        msg
    }

    /// Whether this message carries an externalized tool result.
    pub fn has_tool_ref(&self) -> bool {
        self.tool_result_ref.is_some()
    }
}

/// Context window policy, per app.
#[derive(Debug, Clone)]
pub struct ContextConfig {
    /// Model's total context window in tokens (e.g. 131072 for 128k models).
    pub model_window: usize,
    /// Tokens reserved for the model's next reply.
    pub max_output_tokens: usize,
    /// Headroom kept below the theoretical window.
    pub safety_margin_tokens: usize,
    /// Explicit history budget. When `None`, derived from the model window
    /// minus output reservation, safety margin, system prompt and tool specs.
    pub token_budget: Option<usize>,
    /// Maximum number of recent user turns to retain.
    pub max_turns: usize,
    /// Compress when the history reaches this fraction of the budget.
    pub compress_at_ratio: f64,
    /// Absolute compression trigger in tokens; overrides the ratio when set.
    pub compress_at_tokens: Option<usize>,
    /// Target fill fraction of the budget after compression.
    pub summary_target_ratio: f64,
    /// Maximum tokens in a generated summary.
    pub summary_max_tokens: usize,
    /// Preview size injected for an externalized tool result.
    pub tool_preview_tokens: usize,
    /// Tool results larger than this many tokens are externalized.
    pub tool_externalize_tokens: usize,
    /// BPE encoding used for counting.
    pub tokenizer: crate::tokens::TokenizerKind,
}

impl Default for ContextConfig {
    fn default() -> Self {
        Self {
            model_window: DEFAULT_MODEL_WINDOW,
            max_output_tokens: DEFAULT_MAX_OUTPUT_TOKENS,
            safety_margin_tokens: DEFAULT_SAFETY_MARGIN_TOKENS,
            token_budget: None,
            max_turns: DEFAULT_MAX_TURNS,
            compress_at_ratio: DEFAULT_COMPRESS_AT_RATIO,
            compress_at_tokens: None,
            summary_target_ratio: DEFAULT_SUMMARY_TARGET_RATIO,
            summary_max_tokens: DEFAULT_SUMMARY_MAX_TOKENS,
            tool_preview_tokens: DEFAULT_TOOL_PREVIEW_TOKENS,
            tool_externalize_tokens: DEFAULT_TOOL_EXTERNALIZE_TOKENS,
            tokenizer: crate::tokens::TokenizerKind::Cl100kBase,
        }
    }
}

impl ContextConfig {
    /// Hard history cap: the model window minus reply/safety reservations and
    /// the system prompt/tool definitions. `None` means the fixed parts alone
    /// do not fit and the turn must fail with `context_overflow`.
    pub fn window_budget(&self, reserved_tokens: usize) -> Option<usize> {
        let available = self
            .model_window
            .checked_sub(self.max_output_tokens)?
            .checked_sub(self.safety_margin_tokens)?
            .checked_sub(reserved_tokens)?;
        (available > 0).then_some(available)
    }

    /// Target history budget used for trimming/compression.
    ///
    /// This is the explicit `tokenBudget` when set (capped by
    /// [`Self::window_budget`]), otherwise the full hard cap. The hard cap is
    /// still enforced separately so the newest turn may exceed this target
    /// rather than being rejected while the model window has room.
    pub fn history_budget(&self, reserved_tokens: usize) -> Option<usize> {
        let hard = self.window_budget(reserved_tokens)?;
        Some(self.token_budget.unwrap_or(hard).min(hard))
    }

    /// Token count at which compression starts.
    pub fn compress_threshold(&self, budget: usize) -> usize {
        let ratio = (budget as f64 * self.compress_at_ratio).round() as usize;
        self.compress_at_tokens
            .map(|tokens| tokens.min(budget))
            .unwrap_or(ratio)
            .clamp(1, budget.max(1))
    }

    /// How many tokens of recent turns to keep after compression.
    pub fn retained_target(&self, budget: usize) -> usize {
        ((budget as f64 * self.summary_target_ratio).round() as usize).clamp(1, budget.max(1))
    }

    /// Token budget for one summarization request's conversation chunk.
    pub fn summarization_chunk_budget(&self) -> usize {
        self.model_window
            .saturating_sub(self.max_output_tokens)
            .saturating_sub(self.safety_margin_tokens)
            .saturating_sub(self.summary_max_tokens)
            // Room for the summary instruction and message framing.
            .saturating_sub(256)
            .max(1_024)
    }
}

/// Per-session summary checkpoint.
///
/// `covered_messages` counts from the start of the session history; messages
/// before it are represented by `summary` and are no longer sent verbatim.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SummaryCheckpoint {
    pub covered_messages: usize,
    pub summary: String,
}

/// Message-list turn boundaries: a turn starts at a `User` message and runs
/// until the next `User`. Leading non-user messages are grouped with the first
/// user turn.
fn turn_ranges(messages: &[ChatMessage]) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    let mut start = 0;
    for (i, msg) in messages.iter().enumerate() {
        if msg.role == Role::User && i > start {
            ranges.push((start, i));
            start = i;
        }
    }
    if start < messages.len() {
        ranges.push((start, messages.len()));
    }
    ranges
}

/// Number of turns in a message list (see [`turn_ranges`]).
pub fn turn_count(messages: &[ChatMessage]) -> usize {
    turn_ranges(messages).len()
}

/// Index of the first message to retain when keeping at most `target_tokens`
/// and `max_turns` turns, walking backwards from the newest.
///
/// The newest turn is always retained, even if it alone exceeds the target.
pub fn retention_start(
    messages: &[ChatMessage],
    counter: &TokenCounter,
    target_tokens: usize,
    max_turns: usize,
) -> usize {
    let ranges = turn_ranges(messages);
    let mut start = messages.len();
    let mut used = 0usize;
    for (index, (turn_start, turn_end)) in ranges.iter().rev().enumerate() {
        if index >= max_turns {
            break;
        }
        let tokens: usize = messages[*turn_start..*turn_end]
            .iter()
            .map(|msg| counter.count_message(msg))
            .sum();
        if index > 0 && used + tokens > target_tokens {
            break;
        }
        used += tokens;
        start = *turn_start;
    }
    start
}

/// Replace the content of all but the newest `keep_recent` tool results with a
/// short stub that preserves the artifact reference.
pub fn elide_old_tool_results(messages: &[ChatMessage], keep_recent: usize) -> Vec<ChatMessage> {
    let tool_indices: Vec<usize> = messages
        .iter()
        .enumerate()
        .filter(|(_, msg)| msg.role == Role::Tool)
        .map(|(i, _)| i)
        .collect();
    if tool_indices.len() <= keep_recent {
        return messages.to_vec();
    }
    let cutoff = tool_indices[tool_indices.len() - keep_recent];
    messages
        .iter()
        .enumerate()
        .map(|(i, msg)| {
            if i < cutoff && msg.role == Role::Tool && !msg.content.is_empty() {
                let mut elided = msg.clone();
                elided.content = match &msg.tool_result_ref {
                    Some(reference) => format!(
                        "[tool result elided to save context; ref={reference}; \
                         call tool_result_get with this ref to read the full output]"
                    ),
                    None => "[tool result elided to save context]".to_string(),
                };
                elided
            } else {
                msg.clone()
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokens::{TokenCounter, TokenizerKind};

    fn counter() -> TokenCounter {
        TokenCounter::new(TokenizerKind::Cl100kBase)
    }

    fn turn(user: &str, assistant: &str) -> Vec<ChatMessage> {
        vec![ChatMessage::user(user), ChatMessage::assistant(assistant)]
    }

    #[test]
    fn history_budget_reserves_output_safety_and_tools() {
        let cfg = ContextConfig {
            model_window: 10_000,
            max_output_tokens: 1_000,
            safety_margin_tokens: 500,
            token_budget: None,
            ..ContextConfig::default()
        };
        assert_eq!(cfg.history_budget(1_500), Some(7_000));
        // An explicit budget is capped by the available window.
        let capped = ContextConfig {
            token_budget: Some(9_000),
            ..cfg
        };
        assert_eq!(capped.history_budget(1_500), Some(7_000));
        // Too small a window yields no budget.
        assert_eq!(capped.history_budget(9_000), None);
    }

    #[test]
    fn large_windows_are_supported() {
        let cfg = ContextConfig {
            model_window: 131_072,
            max_output_tokens: 8_192,
            safety_margin_tokens: 1_024,
            token_budget: None,
            ..ContextConfig::default()
        };
        assert_eq!(cfg.window_budget(2_000), Some(119_856));
        assert_eq!(cfg.history_budget(2_000), Some(119_856));
    }

    #[test]
    fn compression_trigger_supports_ratio_and_absolute_tokens() {
        let cfg = ContextConfig::default();
        assert_eq!(cfg.compress_threshold(10_000), 8_000);
        let absolute = ContextConfig {
            compress_at_tokens: Some(4_000),
            ..ContextConfig::default()
        };
        assert_eq!(absolute.compress_threshold(10_000), 4_000);
        // Absolute triggers are capped by the budget.
        assert_eq!(absolute.compress_threshold(3_000), 3_000);
    }

    #[test]
    fn retention_keeps_newest_turns_and_drops_oldest() {
        // "word " is one cl100k token per repetition, so each assistant
        // message is ~300 tokens plus framing.
        let long = "word ".repeat(300);
        let messages = vec![
            ChatMessage::user("old-q"),
            ChatMessage::assistant(long.clone()),
            ChatMessage::user("mid-q"),
            ChatMessage::assistant(long.clone()),
            ChatMessage::user("new-q"),
            ChatMessage::assistant(long),
        ];
        let cfg = counter();
        // Two newest turns fit in ~700 tokens; the third does not.
        let start = retention_start(&messages, &cfg, 700, 16);
        assert_eq!(messages[start].content, "mid-q");
    }

    #[test]
    fn retention_always_keeps_the_newest_turn_even_if_oversized() {
        let messages = vec![
            ChatMessage::user("q"),
            ChatMessage::assistant("a"),
            ChatMessage::user("very long question ".repeat(100)),
            ChatMessage::assistant("very long answer ".repeat(100)),
        ];
        let start = retention_start(&messages, &counter(), 10, 16);
        assert_eq!(start, 2);
    }

    #[test]
    fn retention_respects_max_turns() {
        let mut messages = Vec::new();
        for i in 0..5 {
            messages.extend(turn(&format!("q{i}"), &format!("a{i}")));
        }
        let start = retention_start(&messages, &counter(), usize::MAX, 2);
        assert_eq!(messages[start].content, "q3");
    }

    #[test]
    fn tool_result_elision_keeps_recent_results_and_refs() {
        let mut messages = Vec::new();
        for i in 0..6 {
            messages.push(ChatMessage::tool_with_ref(
                format!("c{i}"),
                "bash",
                format!("result {i}"),
                format!("ref{i}"),
                100,
            ));
        }
        let elided = elide_old_tool_results(&messages, 2);
        assert!(elided[0].content.contains("ref=ref0"));
        assert!(elided[0].content.contains("tool_result_get"));
        assert_eq!(elided[4].content, "result 4");
        assert_eq!(elided[5].content, "result 5");
        assert_eq!(elided[4].tool_result_ref.as_deref(), Some("ref4"));
    }

    #[test]
    fn tool_results_without_refs_are_stubbed() {
        let messages = vec![
            ChatMessage::tool("c0", "bash", "x".repeat(100)),
            ChatMessage::tool("c1", "bash", "recent"),
        ];
        let elided = elide_old_tool_results(&messages, 1);
        assert_eq!(elided[0].content, "[tool result elided to save context]");
        assert_eq!(elided[1].content, "recent");
    }
}
