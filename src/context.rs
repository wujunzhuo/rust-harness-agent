//! Session message model and context policy.
//!
//! History is append-only in a session. Before each LLM call the prompt
//! builder (see [`crate::prompt`]) applies this policy, in order:
//!
//! 1. elide the oldest tool results in the prompt (the full text stays in
//!    the session store; longer-lived file storage is the client's job);
//! 2. summarize older turns into a per-session checkpoint (an LLM call) and
//!    keep only a recent tail;
//! 3. hard-trim the oldest remaining turns if even the summary + tail do not
//!    fit.
//!
//! The system prompt and the newest turn are never dropped. If those alone
//! exceed the window the turn fails with a `context_overflow` error instead of
//! silently truncating instructions.

use crate::llm::LlmTokenCounter;
use crate::llm::TokenizerKind;
use serde::Deserialize;
use serde::Serialize;

/// Default total context window assumed for an agent that does not override it.
pub const DEFAULT_MODEL_WINDOW: usize = 131_072;
/// Default tokens reserved for the model's reply.
pub const DEFAULT_MAX_OUTPUT_TOKENS: usize = 4_096;
/// Default safety headroom below the theoretical window.
pub const DEFAULT_SAFETY_MARGIN_TOKENS: usize = 512;
/// Headroom for pre-flight estimates: provider tokenizers differ from the one
/// used locally, and providers may inject system prompts/tools server-side.
/// Real usage is recorded after each call; this absorbs the gap before then.
pub const DEFAULT_ESTIMATION_MARGIN_TOKENS: usize = 8_192;
/// Default number of stricter-compression retries after a context-length 400.
pub const DEFAULT_MAX_COMPRESSION_RETRIES: usize = 2;
/// Default maximum retained user turns.
pub const DEFAULT_MAX_TURNS: usize = 64;
/// Default fraction of the budget that triggers compression.
pub const DEFAULT_COMPRESS_AT_RATIO: f64 = 0.8;
/// Default target fill fraction after compression.
pub const DEFAULT_SUMMARY_TARGET_RATIO: f64 = 0.6;
/// Default size of a generated summary.
pub const DEFAULT_SUMMARY_MAX_TOKENS: usize = 1_024;
/// How many of the newest tool results are never elided.
pub const KEEP_RECENT_TOOL_RESULTS: usize = 4;

/// In-memory assistant message added when a session is loaded after a turn
/// was interrupted (e.g. by a restart). It keeps the history well-formed for
/// the model without writing a repair back to storage.
pub const INTERRUPTED_TURN_NOTICE: &str =
    "[Previous turn was interrupted before it produced a final answer.]";

/// Role of an internal chat message. Shared across protocol adapters in
/// [`crate::llm`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    System,
    Developer,
    User,
    Assistant,
    Tool,
}

impl Role {
    /// Lowercase name matching the serde representation of this role.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::Developer => "developer",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
        }
    }
}

impl std::str::FromStr for Role {
    type Err = String;

    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        match value {
            "system" => Ok(Self::System),
            "developer" => Ok(Self::Developer),
            "user" => Ok(Self::User),
            "assistant" => Ok(Self::Assistant),
            "tool" => Ok(Self::Tool),
            other => Err(format!("unknown role: {other}")),
        }
    }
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

/// A reference to an image the model should see. The URL is authoritative; it
/// comes from AG-UI `{type:"image", source:{value}}` parts (plus legacy
/// `image_url.url` and bare `url` fallbacks), with `source.mimeType`
/// defaulting to `image/png`. No image bytes are stored or forwarded by the
/// engine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageRef {
    pub url: String,
    pub mime: String,
}

/// One message in a session's history.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatMessage {
    /// 1-based turn this message belongs to; 0 for synthetic messages.
    #[serde(default)]
    pub turn_id: u64,
    /// Per-session message sequence number; 0 for synthetic messages.
    #[serde(default)]
    pub seq: i64,
    pub role: Role,
    pub content: String,
    /// Images referenced by this message, carried as URLs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<ImageRef>,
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
    fn new(role: Role, content: String) -> Self {
        Self {
            turn_id: 0,
            seq: 0,
            role,
            content,
            images: Vec::new(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_name: None,
        }
    }

    /// Attach image references to this message (URLs only, no bytes).
    pub fn with_images(mut self, images: Vec<ImageRef>) -> Self {
        self.images = images;
        self
    }

    pub fn system(content: impl Into<String>) -> Self {
        Self::new(Role::System, content.into())
    }

    pub fn developer(content: impl Into<String>) -> Self {
        Self::new(Role::Developer, content.into())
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
}

/// Per-session summary checkpoint.
///
/// `covered_messages` counts from the start of the session history; messages
/// before it are represented by `summary` and are no longer sent verbatim.
/// Stores clamp history reads to events after the newest checkpoint, so a
/// snapshot returns those later messages as the active suffix. `turn_id`
/// records the last fully covered turn so coverage can be aligned to a turn
/// boundary when messages and metadata are stored separately. Older
/// checkpoints written before this field existed use `turn_id == 0`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SummaryCheckpoint {
    pub covered_messages: usize,
    pub summary: String,
    #[serde(default)]
    pub turn_id: u64,
}

/// Message-list turn boundaries: a turn starts at a `User` message and runs
/// until the next `User`. Leading non-user messages form a leading range of
/// their own.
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

/// Number of turns in a message list.
pub fn turn_count(messages: &[ChatMessage]) -> usize {
    turn_ranges(messages).len()
}

/// Index of the first message to retain when keeping at most `target_tokens`
/// and `max_turns` turns, walking backwards from the newest.
///
/// The newest turn is always retained, even if it alone exceeds the target.
pub fn retention_start(
    messages: &[ChatMessage],
    counter: &LlmTokenCounter,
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

/// Maximum characters of one tool result kept in the assembled prompt.
/// Oversized results (e.g. raw web pages) are excerpted head + tail with an
/// explicit truncation marker, so the model never mistakes them for complete.
pub const MAX_TOOL_RESULT_CHARS: usize = 8_192;
const TOOL_RESULT_HEAD_CHARS: usize = 2_048;
const TOOL_RESULT_TAIL_CHARS: usize = 1_024;

fn excerpt_tool_result(content: &str) -> String {
    let len = content.chars().count();
    if len <= MAX_TOOL_RESULT_CHARS {
        return content.to_string();
    }
    let head: String = content.chars().take(TOOL_RESULT_HEAD_CHARS).collect();
    let tail: String = content.chars().skip(len - TOOL_RESULT_TAIL_CHARS).collect();
    format!(
        "{head}\n...[truncated {} chars from {len}-char tool result; full text in session store]...\n{tail}",
        len - TOOL_RESULT_HEAD_CHARS - TOOL_RESULT_TAIL_CHARS
    )
}

/// Replace the content of all but the newest `keep_recent` tool results with a
/// short stub, and excerpt any remaining oversized result. This only changes
/// the assembled prompt; stored history is intact.
pub fn elide_old_tool_results(messages: &[ChatMessage], keep_recent: usize) -> Vec<ChatMessage> {
    let tool_indices: Vec<usize> = messages
        .iter()
        .enumerate()
        .filter(|(_, msg)| msg.role == Role::Tool)
        .map(|(i, _)| i)
        .collect();
    let cutoff = if tool_indices.len() <= keep_recent {
        0
    } else if keep_recent == 0 {
        usize::MAX
    } else {
        tool_indices[tool_indices.len() - keep_recent]
    };
    messages
        .iter()
        .enumerate()
        .map(|(i, msg)| {
            if msg.role != Role::Tool {
                return msg.clone();
            }
            let mut out = msg.clone();
            if i < cutoff && !out.content.is_empty() {
                out.content = "[tool result elided to save context]".to_string();
            } else if out.content.chars().count() > MAX_TOOL_RESULT_CHARS {
                out.content = excerpt_tool_result(&out.content);
            }
            out
        })
        .collect()
}

/// Default context policy applied to every agent before per-agent overrides
/// and model-limit lookup.
#[derive(Debug, Clone)]
pub struct ContextDefaults {
    pub safety_margin_tokens: usize,
    /// Conservative headroom added to pre-flight token estimates.
    pub estimation_margin_tokens: usize,
    /// Max stricter-compression retries when the provider reports a
    /// context-length overflow.
    pub max_compression_retries: usize,
    pub token_budget: Option<usize>,
    pub max_turns: usize,
    pub compress_at_ratio: f64,
    pub compress_at_tokens: Option<usize>,
    pub summary_target_ratio: f64,
    pub summary_max_tokens: usize,
    pub tokenizer: TokenizerKind,
}

impl Default for ContextDefaults {
    fn default() -> Self {
        Self {
            safety_margin_tokens: DEFAULT_SAFETY_MARGIN_TOKENS,
            estimation_margin_tokens: DEFAULT_ESTIMATION_MARGIN_TOKENS,
            max_compression_retries: DEFAULT_MAX_COMPRESSION_RETRIES,
            token_budget: None,
            max_turns: DEFAULT_MAX_TURNS,
            compress_at_ratio: DEFAULT_COMPRESS_AT_RATIO,
            compress_at_tokens: None,
            summary_target_ratio: DEFAULT_SUMMARY_TARGET_RATIO,
            summary_max_tokens: DEFAULT_SUMMARY_MAX_TOKENS,
            tokenizer: TokenizerKind::default(),
        }
    }
}

/// Optional per-agent overrides for context/compression tuning.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct ContextOverrides {
    pub model_window: Option<usize>,
    pub max_output_tokens: Option<usize>,
    pub safety_margin_tokens: Option<usize>,
    pub estimation_margin_tokens: Option<usize>,
    pub max_compression_retries: Option<usize>,
    pub token_budget: Option<usize>,
    pub max_turns: Option<usize>,
    pub compress_at_ratio: Option<f64>,
    pub compress_at_tokens: Option<usize>,
    pub summary_target_ratio: Option<f64>,
    pub summary_max_tokens: Option<usize>,
}

/// Context window policy, per agent.
#[derive(Debug, Clone)]
pub struct ContextPolicy {
    /// Model's total context window in tokens (e.g. 131072 for 128k models).
    pub model_window: usize,
    /// Tokens reserved for the model's next reply.
    pub max_output_tokens: usize,
    /// Headroom kept below the theoretical window.
    pub safety_margin_tokens: usize,
    /// Conservative headroom added to pre-flight estimates to absorb tokenizer
    /// differences and server-injected system prompts/tools.
    pub estimation_margin_tokens: usize,
    /// Max retries with a stricter compression target after a context-length 400.
    pub max_compression_retries: usize,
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
    /// BPE encoding used for counting.
    pub tokenizer: TokenizerKind,
}

impl Default for ContextPolicy {
    fn default() -> Self {
        Self {
            model_window: DEFAULT_MODEL_WINDOW,
            max_output_tokens: DEFAULT_MAX_OUTPUT_TOKENS,
            safety_margin_tokens: DEFAULT_SAFETY_MARGIN_TOKENS,
            estimation_margin_tokens: DEFAULT_ESTIMATION_MARGIN_TOKENS,
            max_compression_retries: DEFAULT_MAX_COMPRESSION_RETRIES,
            token_budget: None,
            max_turns: DEFAULT_MAX_TURNS,
            compress_at_ratio: DEFAULT_COMPRESS_AT_RATIO,
            compress_at_tokens: None,
            summary_target_ratio: DEFAULT_SUMMARY_TARGET_RATIO,
            summary_max_tokens: DEFAULT_SUMMARY_MAX_TOKENS,
            tokenizer: TokenizerKind::Cl100kBase,
        }
    }
}

impl ContextPolicy {
    /// Merge server-wide [`ContextDefaults`], per-agent [`ContextOverrides`]
    /// and the model's default limits into one resolved context policy.
    pub fn resolve(
        defaults: &ContextDefaults,
        overrides: ContextOverrides,
        default_model_window: usize,
        default_max_output_tokens: usize,
    ) -> Self {
        let model_window = overrides.model_window.unwrap_or(default_model_window);
        let max_output_tokens = overrides
            .max_output_tokens
            .unwrap_or(default_max_output_tokens);
        let safety_margin_tokens = overrides
            .safety_margin_tokens
            .unwrap_or(defaults.safety_margin_tokens);
        let estimation_margin_tokens = overrides
            .estimation_margin_tokens
            .unwrap_or(defaults.estimation_margin_tokens);
        let max_compression_retries = overrides
            .max_compression_retries
            .unwrap_or(defaults.max_compression_retries);
        let max_turns = overrides
            .max_turns
            .unwrap_or(defaults.max_turns)
            .clamp(1, 1_000);
        let compress_at_ratio = overrides
            .compress_at_ratio
            .unwrap_or(defaults.compress_at_ratio)
            .clamp(0.01, 1.0);
        let summary_target_ratio = overrides
            .summary_target_ratio
            .unwrap_or(defaults.summary_target_ratio)
            .clamp(0.01, 1.0);
        Self {
            model_window,
            max_output_tokens,
            safety_margin_tokens,
            estimation_margin_tokens,
            max_compression_retries,
            token_budget: overrides.token_budget.or(defaults.token_budget),
            max_turns,
            compress_at_ratio,
            compress_at_tokens: overrides.compress_at_tokens.or(defaults.compress_at_tokens),
            summary_target_ratio,
            summary_max_tokens: overrides
                .summary_max_tokens
                .unwrap_or(defaults.summary_max_tokens),
            tokenizer: defaults.tokenizer,
        }
    }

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
    /// This is the explicit `token_budget` when set (capped by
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::{LlmTokenCounter, TokenizerKind};

    fn counter() -> LlmTokenCounter {
        LlmTokenCounter::new(TokenizerKind::Cl100kBase)
    }

    #[test]
    fn resolve_merges_defaults_and_clamps_overrides() {
        let defaults = ContextDefaults::default();
        let overrides = ContextOverrides {
            model_window: Some(200_000),
            max_output_tokens: Some(8_000),
            max_turns: Some(5_000),
            compress_at_ratio: Some(2.0),
            summary_target_ratio: Some(0.0),
            token_budget: Some(50_000),
            ..ContextOverrides::default()
        };
        let cfg = ContextPolicy::resolve(&defaults, overrides, 128_000, 4_096);
        assert_eq!(cfg.model_window, 200_000);
        assert_eq!(cfg.max_output_tokens, 8_000);
        assert_eq!(cfg.max_turns, 1_000);
        assert_eq!(cfg.compress_at_ratio, 1.0);
        assert_eq!(cfg.summary_target_ratio, 0.01);
        assert_eq!(cfg.token_budget, Some(50_000));
    }

    fn turn(user: &str, assistant: &str) -> Vec<ChatMessage> {
        vec![ChatMessage::user(user), ChatMessage::assistant(assistant)]
    }

    #[test]
    fn history_budget_reserves_output_safety_and_tools() {
        let cfg = ContextPolicy {
            model_window: 10_000,
            max_output_tokens: 1_000,
            safety_margin_tokens: 500,
            estimation_margin_tokens: 0,
            token_budget: None,
            ..ContextPolicy::default()
        };
        assert_eq!(cfg.history_budget(1_500), Some(7_000));
        // An explicit budget is capped by the available window.
        let capped = ContextPolicy {
            token_budget: Some(9_000),
            ..cfg
        };
        assert_eq!(capped.history_budget(1_500), Some(7_000));
        // Too small a window yields no budget.
        assert_eq!(capped.history_budget(9_000), None);
    }

    #[test]
    fn large_windows_are_supported() {
        let cfg = ContextPolicy {
            model_window: 131_072,
            max_output_tokens: 8_192,
            safety_margin_tokens: 1_024,
            estimation_margin_tokens: 0,
            token_budget: None,
            ..ContextPolicy::default()
        };
        assert_eq!(cfg.window_budget(2_000), Some(119_856));
        assert_eq!(cfg.history_budget(2_000), Some(119_856));
    }

    #[test]
    fn compression_trigger_supports_ratio_and_absolute_tokens() {
        let cfg = ContextPolicy::default();
        assert_eq!(cfg.compress_threshold(10_000), 8_000);
        let absolute = ContextPolicy {
            compress_at_tokens: Some(4_000),
            ..ContextPolicy::default()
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
    fn tool_result_elision_keeps_the_newest_results() {
        let mut messages = Vec::new();
        for i in 0..6 {
            messages.push(ChatMessage::tool(
                format!("c{i}"),
                "bash",
                format!("result {i}"),
            ));
        }
        let elided = elide_old_tool_results(&messages, 2);
        assert_eq!(elided[0].content, "[tool result elided to save context]");
        assert_eq!(elided[4].content, "result 4");
        assert_eq!(elided[5].content, "result 5");
        // Elision is prompt-only: stored messages are untouched.
        assert_eq!(messages[0].content, "result 0");
    }

    #[test]
    fn oversized_tool_result_is_excerpted_with_head_and_tail() {
        let big = format!("HEAD-{} -TAIL", "x".repeat(MAX_TOOL_RESULT_CHARS + 2_000));
        let messages = vec![ChatMessage::tool("call-1", "run_code", big.clone())];
        let elided = elide_old_tool_results(&messages, 4);
        let content = &elided[0].content;
        assert!(content.starts_with("HEAD-"));
        assert!(content.ends_with("-TAIL"));
        assert!(content.contains("[truncated"));
        assert!(content.chars().count() < 4_000);
        // Stored message is intact.
        assert_eq!(messages[0].content, big);
    }

    #[test]
    fn keep_zero_stubs_all_non_empty_tool_results() {
        let messages = vec![
            ChatMessage::tool("call-1", "run_code", "first"),
            ChatMessage::tool("call-2", "run_code", ""),
        ];
        let elided = elide_old_tool_results(&messages, 0);
        assert_eq!(elided[0].content, "[tool result elided to save context]");
        assert_eq!(elided[1].content, "");
    }
}
