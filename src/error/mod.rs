//! All error types, grouped by domain.
//!
//! Each domain error lives in its own submodule and is re-exported both here
//! and from the module that owns the operation, so existing paths keep
//! working. Cross-domain conversions also live here.

pub mod agent;
pub mod auth;
pub mod config;
pub mod profile;
pub mod session;
pub mod store;

pub use agent::AgentError;
pub use auth::AuthError;
pub use config::ConfigError;
pub use profile::ProfileError;
pub use session::SessionError;
pub use store::StoreError;
