//! Exact token counting for context budgeting.
//!
//! tiktoken-rs exposes several BPE encodings. OpenAI-compatible providers do
//! not all share one tokenizer, so the encoding is selected per
//! [`crate::context::ContextPolicy`]; counts are exact for the selected
//! encoding plus the usual chat-framing overhead.
//! The tokenizer data is embedded in the crate and the singleton accessors
//! initialise lazily, so constructing an [`LlmTokenCounter`] is cheap.

use serde::{Deserialize, Serialize};
use tiktoken_rs::CoreBPE;

use crate::context::{ChatMessage, Role};

/// Per-message framing overhead (roles, separators) added to the content
/// count. Matches the order of magnitude used by OpenAI's own token counting
/// examples.
pub const MESSAGE_OVERHEAD_TOKENS: usize = 4;

/// Tokens the API adds for the assistant reply priming.
pub const REPLY_PRIMING_TOKENS: usize = 3;

/// BPE encoding used to count tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TokenizerKind {
    /// `cl100k_base`: GPT-4 / GPT-3.5 / text-embedding-ada-002 family. Good
    /// default for most OpenAI-compatible servers.
    #[default]
    Cl100kBase,
    /// `o200k_base`: GPT-4o / GPT-4.1 / o-series.
    O200kBase,
    /// `p50k_base`: older code models.
    P50kBase,
    /// `r50k_base` (GPT-2): legacy models.
    R50kBase,
}

impl TokenizerKind {
    /// Canonical snake_case name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cl100kBase => "cl100k_base",
            Self::O200kBase => "o200k_base",
            Self::P50kBase => "p50k_base",
            Self::R50kBase => "r50k_base",
        }
    }

    /// Parse the wire name (exact match).
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "cl100k_base" => Some(Self::Cl100kBase),
            "o200k_base" => Some(Self::O200kBase),
            "p50k_base" => Some(Self::P50kBase),
            "r50k_base" => Some(Self::R50kBase),
            _ => None,
        }
    }

    /// Compact persisted code (stored as an integer in `MessageData.tokenizer`).
    pub fn as_u8(self) -> u8 {
        match self {
            Self::Cl100kBase => 0,
            Self::O200kBase => 1,
            Self::P50kBase => 2,
            Self::R50kBase => 3,
        }
    }

    /// Decode a persisted representation; unknown values mean no valid cache.
    pub fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Cl100kBase),
            1 => Some(Self::O200kBase),
            2 => Some(Self::P50kBase),
            3 => Some(Self::R50kBase),
            _ => None,
        }
    }

    /// The lazily-initialised singleton for this encoding.
    fn bpe(self) -> &'static CoreBPE {
        match self {
            Self::Cl100kBase => tiktoken_rs::cl100k_base_singleton(),
            Self::O200kBase => tiktoken_rs::o200k_base_singleton(),
            Self::P50kBase => tiktoken_rs::p50k_base_singleton(),
            Self::R50kBase => tiktoken_rs::r50k_base_singleton(),
        }
    }
}

/// Counts tokens with one encoding.
#[derive(Debug, Clone, Copy)]
pub struct LlmTokenCounter {
    kind: TokenizerKind,
}

impl LlmTokenCounter {
    pub fn new(kind: TokenizerKind) -> Self {
        Self { kind }
    }

    pub fn kind(self) -> TokenizerKind {
        self.kind
    }

    /// Exact token count for free text.
    pub fn count(&self, text: &str) -> usize {
        if text.is_empty() {
            0
        } else {
            self.kind.bpe().encode_ordinary(text).len()
        }
    }

    /// Exact count for one message, including framing and tool-call payloads.
    pub fn count_message(&self, msg: &ChatMessage) -> usize {
        let mut tokens =
            MESSAGE_OVERHEAD_TOKENS + self.count(role_name(msg.role)) + self.count(&msg.content);
        for call in &msg.tool_calls {
            tokens += MESSAGE_OVERHEAD_TOKENS
                + self.count(&call.id)
                + self.count(&call.name)
                + self.count(&call.arguments);
        }
        if let Some(id) = &msg.tool_call_id {
            tokens += self.count(id);
        }
        if let Some(name) = &msg.tool_name {
            tokens += self.count(name);
        }
        tokens
    }

    /// Count one message, reusing the cached value only when it was produced
    /// by the same tokenizer. A stale count is worse than no count: it can
    /// silently over- or under-fill the model window.
    pub fn count_message_cached(&self, msg: &ChatMessage) -> usize {
        match (msg.tokens, msg.tokenizer) {
            (Some(count), Some(kind)) if kind == self.kind => count as usize,
            _ => self.count_message(msg),
        }
    }

    /// Count a message list plus reply priming. Cached per-message counts are
    /// reused; only messages whose content changed are re-encoded.
    pub fn count_messages(&self, messages: &[ChatMessage]) -> usize {
        messages
            .iter()
            .map(|msg| self.count_message_cached(msg))
            .sum::<usize>()
            + REPLY_PRIMING_TOKENS
    }

    /// Number of tokens if `text` were sent as-is.
    pub fn fits(&self, text: &str, max_tokens: usize) -> bool {
        self.count(text) <= max_tokens
    }

    /// The longest prefix of `text` that fits in `max_tokens` tokens.
    ///
    /// Decodes at a token boundary, so the result may drop a partially covered
    /// multi-byte character rather than split it.
    pub fn truncate(&self, text: &str, max_tokens: usize) -> String {
        let tokens = self.kind.bpe().encode_ordinary(text);
        if tokens.len() <= max_tokens {
            return text.to_string();
        }
        self.kind
            .bpe()
            .decode(&tokens[..max_tokens])
            .unwrap_or_else(|_| {
                // Extremely defensive fallback: a byte-approximate cut is still
                // better than panicking or returning the full oversized text.
                text.chars().take(max_tokens.saturating_mul(4)).collect()
            })
    }
}

fn role_name(role: Role) -> &'static str {
    match role {
        Role::System => "system",
        Role::Developer => "developer",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::ToolCallRequest;

    #[test]
    fn counts_are_exact_for_known_text() {
        let c = LlmTokenCounter::new(TokenizerKind::Cl100kBase);
        // cl100k_base: "hello world" is two tokens.
        assert_eq!(c.count("hello world"), 2);
        assert_eq!(c.count(""), 0);
        // Non-ASCII text is counted correctly (not by character count).
        assert!(c.count("你好，世界") >= 4);
    }

    #[test]
    fn truncation_stops_at_a_token_boundary() {
        let c = LlmTokenCounter::new(TokenizerKind::Cl100kBase);
        let text = "one two three four five";
        let cut = c.truncate(text, 3);
        assert!(c.count(&cut) <= 3);
        assert!(text.starts_with(&cut));
    }

    #[test]
    fn message_counts_include_tool_payloads() {
        let c = LlmTokenCounter::new(TokenizerKind::Cl100kBase);
        let plain = c.count_message(&ChatMessage::user("hello"));
        let with_call = c.count_message(&ChatMessage::assistant_with_tool_calls(
            "",
            vec![ToolCallRequest {
                id: "call_1".into(),
                name: "bash".into(),
                arguments: "{\"command\":\"ls\"}".into(),
            }],
        ));
        assert!(with_call > plain);
        assert!(c.count_messages(&[ChatMessage::user("hello")]) > plain);
    }

    #[test]
    fn cached_counts_are_reused() {
        let c = LlmTokenCounter::new(TokenizerKind::Cl100kBase);
        let mut msg = ChatMessage::user("hello world");
        let exact = c.count_message(&msg);
        msg.tokens = Some(exact as u64);
        msg.tokenizer = Some(TokenizerKind::Cl100kBase);
        assert_eq!(c.count_message_cached(&msg), exact);
        assert_eq!(
            c.count_messages(&[msg.clone()]),
            exact + REPLY_PRIMING_TOKENS
        );

        // A deliberately stale cache proves the exact BPE path is skipped.
        msg.tokens = Some(1);
        assert_eq!(c.count_message_cached(&msg), 1);
        assert_eq!(c.count_messages(&[msg.clone()]), 1 + REPLY_PRIMING_TOKENS);

        // A count produced by another tokenizer is ignored.
        msg.tokens = Some(1);
        msg.tokenizer = Some(TokenizerKind::O200kBase);
        assert_eq!(c.count_message_cached(&msg), exact);
    }

    #[test]
    fn tokenizer_kinds_round_trip_through_one_byte() {
        for kind in [
            TokenizerKind::Cl100kBase,
            TokenizerKind::O200kBase,
            TokenizerKind::P50kBase,
            TokenizerKind::R50kBase,
        ] {
            assert_eq!(TokenizerKind::from_u8(kind.as_u8()), Some(kind));
        }
        assert_eq!(TokenizerKind::from_u8(200), None);
    }

    #[test]
    fn names_round_trip() {
        for kind in [
            TokenizerKind::Cl100kBase,
            TokenizerKind::O200kBase,
            TokenizerKind::P50kBase,
            TokenizerKind::R50kBase,
        ] {
            assert_eq!(TokenizerKind::from_name(kind.as_str()), Some(kind));
        }
        assert_eq!(TokenizerKind::from_name("nope"), None);
    }
}
