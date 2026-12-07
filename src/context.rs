//! Session message model and context management (v1).
//!
//! v1 policy: keep the most recent turns that fit a token budget; older turns
//! are dropped entirely. No compression/summarization.
//!
//! Token counts are rough estimates (no tokenizer dependency): ASCII text is
//! estimated at ~4 characters per token, non-ASCII text (e.g. CJK) at ~1
//! token per character, plus a small per-message overhead. This is good enough
//! for budgeting; exact counts come from the provider only when it reports usage.

use serde::{Deserialize, Serialize};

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
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: Role::System,
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_name: None,
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_name: None,
        }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: Role::Assistant,
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_name: None,
        }
    }

    pub fn assistant_with_tool_calls(
        content: impl Into<String>,
        tool_calls: Vec<ToolCallRequest>,
    ) -> Self {
        Self {
            role: Role::Assistant,
            content: content.into(),
            tool_calls,
            tool_call_id: None,
            tool_name: None,
        }
    }

    pub fn tool(call_id: impl Into<String>, name: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: Role::Tool,
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: Some(call_id.into()),
            tool_name: Some(name.into()),
        }
    }
}

/// Rough token estimate for a single message (content + tool call payloads).
pub fn estimate_message_tokens(msg: &ChatMessage) -> usize {
    let mut tokens = estimate_tokens(&msg.content);
    for call in &msg.tool_calls {
        tokens += estimate_tokens(&call.name) + estimate_tokens(&call.arguments);
    }
    tokens
}

/// Rough token estimate for a message list.
pub fn estimate_messages_tokens(messages: &[ChatMessage]) -> usize {
    messages.iter().map(estimate_message_tokens).sum()
}

/// Rough token estimate for free text: ~4 ASCII characters per token, ~1
/// token per non-ASCII character, plus a per-message overhead of 4 tokens.
pub fn estimate_tokens(text: &str) -> usize {
    let total_chars = text.chars().count();
    let ascii_chars = text.chars().filter(|c| c.is_ascii()).count();
    let non_ascii_chars = total_chars - ascii_chars;
    ascii_chars / 4 + non_ascii_chars + 4
}

/// Context window settings (see [`trim_context`]).
#[derive(Debug, Clone)]
pub struct ContextConfig {
    /// Token budget for the history sent to the LLM (system prompt excluded).
    pub token_budget: usize,
    /// Maximum number of recent user turns to keep.
    pub max_turns: usize,
}

impl Default for ContextConfig {
    fn default() -> Self {
        Self {
            token_budget: 8_000,
            max_turns: 16,
        }
    }
}

/// Split a message list into turns. A turn starts at a `User` message and
/// runs until the next `User` message. Any leading messages before the first
/// user message form their own segment (defensive: the system prompt is not
/// stored in session history, so this is normally empty).
fn split_turns(messages: &[ChatMessage]) -> Vec<&[ChatMessage]> {
    let mut turns: Vec<&[ChatMessage]> = Vec::new();
    let mut start = 0;
    for (i, msg) in messages.iter().enumerate() {
        if msg.role == Role::User && i > start {
            turns.push(&messages[start..i]);
            start = i;
        }
    }
    if start < messages.len() {
        turns.push(&messages[start..]);
    }
    turns
}

/// v1 context management: return the most recent turns that fit `cfg`, in
/// original order. Older turns are dropped without compression.
///
/// Guarantees:
/// - the newest turn is always kept, even if it alone exceeds the budget;
/// - at most `cfg.max_turns` turns are kept;
/// - kept turns are whole (a turn is never half-truncated).
pub fn trim_context(messages: &[ChatMessage], cfg: &ContextConfig) -> Vec<ChatMessage> {
    let turns = split_turns(messages);
    // Collected newest-first, then reversed at turn level so each turn's
    // internal order survives.
    let mut kept_turns: Vec<&[ChatMessage]> = Vec::new();
    let mut turns_kept = 0usize;
    let mut budget_used = 0usize;

    for turn in turns.iter().rev() {
        if turns_kept >= cfg.max_turns {
            break;
        }
        let turn_tokens = turn.iter().map(estimate_message_tokens).sum::<usize>();
        // The newest turn is kept unconditionally; older turns must fit.
        if turns_kept > 0 && budget_used + turn_tokens > cfg.token_budget {
            break;
        }
        budget_used += turn_tokens;
        turns_kept += 1;
        kept_turns.push(turn);
    }

    let mut kept: Vec<ChatMessage> = Vec::new();
    for turn in kept_turns.into_iter().rev() {
        kept.extend_from_slice(turn);
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;

    fn turn(user_text: &str, assistant_text: &str) -> Vec<ChatMessage> {
        vec![ChatMessage::user(user_text), ChatMessage::assistant(assistant_text)]
    }

    #[test]
    fn ascii_estimate_is_chars_over_four_plus_overhead() {
        // 8 ascii chars -> 2 tokens + 4 overhead
        assert_eq!(estimate_tokens("abcdefgh"), 6);
        // CJK: ~1 token per char + overhead
        assert_eq!(estimate_tokens("你好"), 6);
    }

    #[test]
    fn keeps_all_turns_under_budget() {
        let cfg = ContextConfig {
            token_budget: 10_000,
            max_turns: 16,
        };
        let mut messages = Vec::new();
        for i in 0..5 {
            messages.extend(turn(&format!("q{i}"), &format!("a{i}")));
        }
        let trimmed = trim_context(&messages, &cfg);
        assert_eq!(trimmed, messages);
    }

    #[test]
    fn drops_oldest_turns_over_budget() {
        // Assistant messages are ~304 tokens each ("x"*1200 -> 300 + 4 overhead),
        // so each turn is ~309 tokens. A budget of 700 fits the two newest turns
        // (618) but not the oldest (927).
        let long = "x".repeat(1200);
        let cfg = ContextConfig {
            token_budget: 700,
            max_turns: 16,
        };
        let messages = vec![
            ChatMessage::user("old-q"),
            ChatMessage::assistant(long.clone()),
            ChatMessage::user("mid-q"),
            ChatMessage::assistant(long.clone()),
            ChatMessage::user("new-q"),
            ChatMessage::assistant(long),
        ];
        let trimmed = trim_context(&messages, &cfg);
        assert_eq!(trimmed.len(), 4);
        assert_eq!(trimmed[0].content, "mid-q");
        assert_eq!(trimmed[3].content.len(), 1200);
    }

    #[test]
    fn newest_turn_always_kept_even_if_oversized() {
        let cfg = ContextConfig {
            token_budget: 10,
            max_turns: 16,
        };
        let messages = vec![
            ChatMessage::user("q"),
            ChatMessage::assistant("a"),
            ChatMessage::user("very long question ".repeat(100)),
            ChatMessage::assistant("very long answer ".repeat(100)),
        ];
        let trimmed = trim_context(&messages, &cfg);
        assert_eq!(trimmed.len(), 2);
        assert!(trimmed[0].content.starts_with("very long question"));
    }

    #[test]
    fn respects_max_turns() {
        let cfg = ContextConfig {
            token_budget: usize::MAX,
            max_turns: 2,
        };
        let mut messages = Vec::new();
        for i in 0..5 {
            messages.extend(turn(&format!("q{i}"), &format!("a{i}")));
        }
        let trimmed = trim_context(&messages, &cfg);
        assert_eq!(trimmed.len(), 4);
        assert_eq!(trimmed[0].content, "q3");
        assert_eq!(trimmed[3].content, "a4");
    }

    #[test]
    fn tool_results_stay_with_their_turn() {
        let cfg = ContextConfig {
            token_budget: 10_000,
            max_turns: 16,
        };
        let messages = vec![
            ChatMessage::user("q1"),
            ChatMessage::assistant_with_tool_calls(
                "",
                vec![ToolCallRequest {
                    id: "c1".into(),
                    name: "echo".into(),
                    arguments: "{}".into(),
                }],
            ),
            ChatMessage::tool("c1", "echo", "result"),
            ChatMessage::assistant("done"),
            ChatMessage::user("q2"),
            ChatMessage::assistant("a2"),
        ];
        let trimmed = trim_context(&messages, &cfg);
        assert_eq!(trimmed, messages);
    }
}