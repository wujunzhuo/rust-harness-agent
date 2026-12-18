//! MCP client, endpoint-resolution and demo endpoint-validation errors.

use std::time::Duration;

/// Failure while resolving or talking to an MCP server.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum McpError {
    /// An [`crate::tool::mcp::EndpointResolver`] rejected the agent lookup.
    #[error("{0}")]
    Resolver(String),
    /// A configured custom HTTP header name was invalid.
    #[error("invalid MCP header name {name}: {message}")]
    InvalidHeaderName { name: String, message: String },
    /// A configured custom HTTP header value was invalid.
    #[error("invalid MCP header value for {name}: {message}")]
    InvalidHeaderValue { name: String, message: String },
    /// The MCP client could not initialize the session.
    #[error("MCP initialize failed: {0}")]
    Initialize(String),
    /// Listing the remote tool catalog failed.
    #[error("MCP tools/list failed: {0}")]
    ListTools(String),
    /// Tool arguments were not a JSON object.
    #[error("MCP tool arguments must be a JSON object, got {0}")]
    InvalidArguments(String),
    /// Calling a remote tool failed.
    #[error("MCP tools/call failed: {0}")]
    CallFailed(String),
    /// The remote tool call exceeded its deadline.
    #[error("MCP tool timed out after {0:?}")]
    ToolTimeout(Duration),
}

/// Why a user-entered MCP endpoint was rejected by the demo page.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum EndpointValidationError {
    #[error("endpoint is required")]
    Required,
    #[error("endpoint must start with http:// or https://")]
    InvalidScheme,
    #[error("endpoint must include a host")]
    MissingHost,
}
