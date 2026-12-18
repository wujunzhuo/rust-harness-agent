//! # harness-agent
//!
//! A server-side agent runtime. HTTP + SSE carries AG-UI; DSH events are kept
//! in the session store.
//!

pub mod agent;
pub mod auth;
pub mod context;
pub mod error;
pub mod llm;
pub mod policy;
pub mod prompt;
pub mod server;
pub mod session;
pub mod store;
pub mod tool;
pub mod turn;
pub mod turn_event;
pub mod turn_http;
