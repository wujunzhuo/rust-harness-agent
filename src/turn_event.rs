//! Transport-agnostic live events emitted while a turn runs.
//!
//! These describe observable facts about the turn, not a wire protocol. A
//! transport adapter maps them onto its own event format (AG-UI, a shim's
//! private format, etc.). Durable, message-level events live in the store and
//! are intentionally separate from these streaming chunks.

use serde_json::Value;

/// One live update from a running turn.
#[derive(Debug, Clone, PartialEq)]
pub enum TurnEvent {
    /// A fragment of the assistant's user-visible answer.
    Message { text: String },
    /// A fragment of the model's reasoning, not part of the answer.
    Thought { text: String },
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
