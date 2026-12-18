//! Transport-agnostic live events emitted while a turn runs.
//!
//! These describe observable facts about the turn, not a wire protocol. A
//! transport adapter maps them onto its wire format. Durable, message-level
//! events live in the store and are separate from these streaming chunks.

use serde_json::Value;

/// One live update from a running turn.
#[derive(Debug, Clone, PartialEq)]
pub enum TurnEvent {
    /// An assistant answer message started; `id` stays stable for its chunks.
    MessageStart { id: String },
    /// A fragment of the assistant's user-visible answer.
    Message { id: String, text: String },
    /// The assistant answer message for `id` ended.
    MessageEnd { id: String },
    /// A model reasoning block started; each LLM call gets its own block.
    ThoughtStart { id: String },
    /// A fragment of the model's reasoning, not part of the answer.
    Thought { id: String, text: String },
    /// The reasoning block for `id` ended.
    ThoughtEnd { id: String },
    /// A tool invocation is about to run.
    ToolCall {
        id: String,
        name: String,
        arguments: Value,
    },
    /// A tool finished, successfully or with an error.
    ToolResult {
        id: String,
        result: Option<String>,
        error: Option<String>,
    },
}
