//! All error types, grouped by domain.
//!
//! Each domain error lives in its own submodule and is re-exported here, so
//! callers can import every error type from `crate::error`. Cross-domain
//! conversions also live here.

pub mod agent;
pub mod auth;
pub mod config;
pub mod execution;
pub mod http;
pub mod mcp;
pub mod profile;
pub mod session;
pub mod store;
pub mod tool;

pub use agent::AgentError;
pub use auth::AuthError;
pub use config::ConfigError;
pub use execution::ExecutionError;
pub use mcp::{EndpointValidationError, McpError};
pub use profile::ProfileError;
pub use session::{SessionCloseError, SessionError};
pub use store::StoreError;
pub use tool::ToolError;
