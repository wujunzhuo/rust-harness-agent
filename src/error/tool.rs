//! Tool execution and tool-factory errors.

use super::mcp::McpError;

/// Failure while building a tool registry or executing one tool call.
///
/// Tool failures are reported to the model as tool results (`error: ...`),
/// while factory failures reject the turn before it starts.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ToolError {
    /// A tool reported an arbitrary failure message.
    #[error("{0}")]
    Failed(String),
    /// The model requested a tool that is not registered.
    #[error("unknown tool '{0}'")]
    UnknownTool(String),
    /// Tool arguments were not valid JSON.
    #[error("malformed JSON arguments: {0}")]
    InvalidArguments(String),
    /// The tool concurrency limiter was closed.
    #[error("tool execution limit is closed")]
    ExecutionLimitClosed,
    /// A tool call exceeded its absolute deadline (including queue wait).
    #[error("tool '{tool}' timed out (including queue wait)")]
    TimedOut { tool: String },
    /// The turn was cancelled while the tool ran or was queued.
    #[error("turn cancelled; tool execution interrupted or skipped, result unknown")]
    Interrupted,
    /// The tool run was cancelled before completion.
    #[error("execution cancelled")]
    Cancelled,
    /// An MCP discovery/call failure propagated as a tool error.
    #[error("{0}")]
    Mcp(#[from] McpError),
}

impl ToolError {
    /// Construct an arbitrary tool failure message.
    pub fn failed(message: impl Into<String>) -> Self {
        Self::Failed(message.into())
    }
}
