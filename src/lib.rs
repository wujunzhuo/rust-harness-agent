//! # harness-agent
//!
//! A minimal server-side agent that speaks the Agent Client Protocol (ACP) v1
//! over WebSocket (via `agent-client-protocol` + `agent-client-protocol-http`).
//!

pub mod agent;
pub mod agent_config;
pub mod agent_profile;
#[cfg(feature = "demo")]
pub mod api;
pub mod auth;
#[cfg(feature = "demo")]
pub mod builtin;
pub mod chat_proxy;
pub mod config;
pub mod context;
pub mod error;
pub mod execution;
pub mod http_error;
pub mod llm;
pub mod llm_token;
pub mod mcp;
pub mod model_limits;
pub mod prompt;
pub mod server;
pub mod session;
pub mod store;
pub mod tool;
pub mod turn;
pub mod turn_http;
