//! # harness-agent
//!
//! A server-side agent runtime. HTTP + SSE carries AG-UI; DSH events are kept
//! in the session store.
//!

pub mod agent;
pub mod agent_config;
pub mod agent_profile;
#[cfg(feature = "demo")]
pub mod api;
pub mod auth;
#[cfg(feature = "demo")]
pub mod builtin;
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
pub mod turn_event;
pub mod turn_http;
