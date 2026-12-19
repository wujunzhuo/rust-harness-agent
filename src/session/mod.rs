//! Session registry backed by a pluggable [`crate::store::SessionStore`].
//!
//! Sessions — not agents — are the unit of isolation, and are keyed by
//! `(agent_id, subject_id, session_id)`: `agent_id` names the agent,
//! `subject_id` is the opaque end-user identity from the access token, and
//! `session_id` names a conversation within that scope. Rust never interprets
//! the subject: it is only a namespace. A session is claimed by one owner id
//! at a time, so two owners cannot blend conversations even if one learns the
//! other's id; the claim is released by the explicit close endpoint or
//! [`SessionRegistry::release_owner`].
//!
//! History and the compression checkpoint live in the store and are read on
//! every access — there is no in-memory history cache. A turn's snapshot reads
//! the store version metadata (newest checkpoint seq and summary) and loads
//! only events after that checkpoint, so long sessions never replay the whole
//! event log. Process-local state is limited to registry bookkeeping
//! (ownership, repair markers, turn counters, persistent-agent flags) and live
//! turn handles, since cancellation tokens cannot be persisted. A session
//! therefore survives both disconnects and process restarts.
//!
//! This registry has no expiry or garbage-collection policy. Session lifetime
//! is determined by the store implementation.

mod codec;
mod registry;

#[cfg(test)]
mod tests;

pub use registry::{SessionCloseHook, SessionRegistry, TurnHandle};
