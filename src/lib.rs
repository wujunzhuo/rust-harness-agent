//! # harness-agent
//!
//! A minimal server-side agent that speaks the Agent Client Protocol (ACP) v1
//! over WebSocket (via `agent-client-protocol` + `agent-client-protocol-http`).
//!
//! Modules are added incrementally; see the git history for the build-up.

pub mod agent;
pub mod api;
pub mod app;
pub mod auth;
pub mod builtin;
pub mod config;
pub mod context;
pub mod error;
pub mod execution;
pub mod llm;
pub mod llm_token;
pub mod prompt;
pub mod session;
pub mod store;
pub mod tool;
pub mod turn;
