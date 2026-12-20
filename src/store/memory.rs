//! In-memory [`SessionStore`] for ephemeral sessions.
//!
//! Message rows are append-only. `delete_session` marks the session deleted
//! (the message log is left intact, matching the persistent store), and the
//! idle sweeper eventually drops both. Nothing is written to disk.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use async_trait::async_trait;
use tokio::time::sleep;

use crate::error::StoreError;
use crate::store::{
    MessageKind, Result, SessionMeta, SessionStore, StoreVersion, StoredMessage, now_millis,
};

type Key = (String, String, String);

/// Ephemeral sessions expire 12 hours after their last append.
pub const DEFAULT_EPHEMERAL_SESSION_TTL: Duration = Duration::from_secs(12 * 60 * 60);

#[derive(Debug)]
struct MemorySession {
    version: u64,
    checkpoint: u64,
    deleted: bool,
    created_order: u64,
    updated_at_ms: i64,
}

#[derive(Debug, Default)]
struct MemoryState {
    sessions: HashMap<Key, MemorySession>,
    messages: HashMap<Key, Vec<StoredMessage>>,
    next_created_order: u64,
}

#[derive(Clone, Debug)]
pub struct MemorySessionStore {
    state: Arc<Mutex<MemoryState>>,
    ttl: Duration,
}

impl Default for MemorySessionStore {
    fn default() -> Self {
        Self::with_ttl(DEFAULT_EPHEMERAL_SESSION_TTL)
    }
}

impl MemorySessionStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_ttl(ttl: Duration) -> Self {
        let store = Self {
            state: Arc::new(Mutex::new(MemoryState::default())),
            ttl,
        };
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            let sweeper = store.clone();
            let period = (ttl / 2).max(Duration::from_secs(1));
            handle.spawn(async move {
                loop {
                    sleep(period).await;
                    drop(sweeper.lock());
                }
            });
        }
        store
    }

    fn lock(&self) -> MutexGuard<'_, MemoryState> {
        let mut state = self.state.lock().unwrap();
        let now = now_millis();
        let ttl_ms = self.ttl.as_millis() as i64;
        let expired: Vec<Key> = state
            .sessions
            .iter()
            .filter(|(_, session)| now.saturating_sub(session.updated_at_ms) >= ttl_ms)
            .map(|(key, _)| key.clone())
            .collect();
        for key in expired {
            state.sessions.remove(&key);
            state.messages.remove(&key);
        }
        state
    }

    fn key(agent: &str, subject: &str, session: &str) -> Key {
        (agent.to_string(), subject.to_string(), session.to_string())
    }

    fn live(state: &MemoryState, key: &Key) -> Result<()> {
        if state.sessions.get(key).is_some_and(|s| !s.deleted) {
            Ok(())
        } else {
            Err(StoreError::NotFound(key.2.clone()))
        }
    }
}

#[async_trait]
impl SessionStore for MemorySessionStore {
    async fn create_session(&self, agent: &str, subject: &str, session: &str) -> Result<()> {
        let mut state = self.lock();
        let key = Self::key(agent, subject, session);
        let created_order = state.next_created_order;
        state.next_created_order += 1;
        state
            .sessions
            .entry(key.clone())
            .and_modify(|record| {
                if record.deleted {
                    record.deleted = false;
                    record.version = 0;
                    record.checkpoint = 0;
                    record.updated_at_ms = now_millis();
                }
            })
            .or_insert(MemorySession {
                version: 0,
                checkpoint: 0,
                deleted: false,
                created_order,
                updated_at_ms: now_millis(),
            });
        state.messages.entry(key).or_default();
        Ok(())
    }

    async fn list_sessions(
        &self,
        agent: &str,
        subject: &str,
        after: Option<&str>,
        limit: usize,
    ) -> Result<Vec<SessionMeta>> {
        let state = self.lock();
        let mut entries: Vec<(u64, String)> = state
            .sessions
            .iter()
            .filter(|((a, s, _), record)| a == agent && s == subject && !record.deleted)
            .map(|((_, _, id), record)| (record.created_order, id.clone()))
            .collect();
        entries.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
        if let Some(after) = after
            && let Some(order) = entries
                .iter()
                .find(|(_, id)| id == after)
                .map(|(order, _)| *order)
        {
            entries.retain(|(created, _)| *created < order);
        }
        Ok(entries
            .into_iter()
            .take(limit)
            .map(|(_, session_id)| SessionMeta { session_id })
            .collect())
    }

    async fn delete_session(&self, agent: &str, subject: &str, session: &str) -> Result<bool> {
        let mut state = self.lock();
        let key = Self::key(agent, subject, session);
        match state.sessions.get_mut(&key) {
            Some(record) if !record.deleted => {
                record.deleted = true;
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    async fn version(&self, agent: &str, subject: &str, session: &str) -> Result<StoreVersion> {
        let state = self.lock();
        let key = Self::key(agent, subject, session);
        Self::live(&state, &key)?;
        let record = &state.sessions[&key];
        let checkpoint_summary = state
            .messages
            .get(&key)
            .and_then(|messages| {
                messages
                    .iter()
                    .rev()
                    .find(|message| message.kind == crate::store::MessageKind::Checkpoint)
            })
            .and_then(|message| {
                serde_json::from_str::<serde_json::Value>(&message.data.content)
                    .ok()?
                    .get("covered_messages")
                    .map(|_| message.data.content.clone())
            });
        Ok(StoreVersion {
            version: record.version,
            checkpoint: record.checkpoint,
            checkpoint_summary,
        })
    }

    async fn append_message(
        &self,
        agent: &str,
        subject: &str,
        session: &str,
        expected_version: Option<u64>,
        message: &StoredMessage,
    ) -> Result<u64> {
        let mut state = self.lock();
        let key = Self::key(agent, subject, session);
        Self::live(&state, &key)?;
        let record = state.sessions.get_mut(&key).unwrap();
        if let Some(expected) = expected_version
            && record.version != expected
        {
            return Err(StoreError::Conflict {
                expected,
                found: record.version,
            });
        }
        record.version += 1;
        if message.kind == MessageKind::Checkpoint {
            record.checkpoint = record.version;
        }
        record.updated_at_ms = now_millis();
        let version = record.version;
        let mut stored = message.clone();
        stored.seq = version;
        state.messages.entry(key).or_default().push(stored);
        Ok(version)
    }

    async fn load_message_history(
        &self,
        agent: &str,
        subject: &str,
        session: &str,
        after_seq: Option<u64>,
        limit: usize,
    ) -> Result<Vec<StoredMessage>> {
        let state = self.lock();
        let key = Self::key(agent, subject, session);
        Self::live(&state, &key)?;
        let checkpoint = state
            .sessions
            .get(&key)
            .map(|record| record.checkpoint)
            .unwrap_or(0);
        let after = after_seq.unwrap_or(0).max(checkpoint);
        Ok(state
            .messages
            .get(&key)
            .map(|messages| {
                messages
                    .iter()
                    .filter(|m| m.seq > after)
                    .take(limit)
                    .cloned()
                    .collect()
            })
            .unwrap_or_default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::Role;
    use crate::store::MessageKind;

    fn message(content: &str) -> StoredMessage {
        StoredMessage {
            seq: 0,
            time: crate::store::now_millis(),
            kind: MessageKind::User,
            data: crate::store::MessageData {
                role: Role::User,
                turn_id: 1,
                content: content.into(),
                images: Vec::new(),
                tool_calls: Vec::new(),
                tool_call_id: None,
                tool_name: None,
                model: None,
            },
            surface_op: Some("append".into()),
            ignorable: None,
        }
    }

    #[tokio::test]
    async fn version_reports_newest_checkpoint_seq() {
        let store = MemorySessionStore::new();
        store
            .create_session("agent", "subject", "s1")
            .await
            .unwrap();
        store
            .append_message("agent", "subject", "s1", None, &message("a"))
            .await
            .unwrap();
        let mut checkpoint = message("{}");
        checkpoint.kind = MessageKind::Checkpoint;
        store
            .append_message("agent", "subject", "s1", None, &checkpoint)
            .await
            .unwrap();
        store
            .append_message("agent", "subject", "s1", None, &message("b"))
            .await
            .unwrap();
        assert_eq!(
            store.version("agent", "subject", "s1").await.unwrap(),
            StoreVersion {
                version: 3,
                checkpoint: 2,
                checkpoint_summary: None,
            }
        );
    }

    #[tokio::test]
    async fn append_is_monotonic_and_cas_enforced() {
        let store = MemorySessionStore::new();
        store
            .create_session("agent", "subject", "s1")
            .await
            .unwrap();
        assert_eq!(
            store.version("agent", "subject", "s1").await.unwrap(),
            StoreVersion {
                version: 0,
                checkpoint: 0,
                checkpoint_summary: None,
            }
        );
        assert_eq!(
            store
                .append_message("agent", "subject", "s1", Some(0), &message("a"))
                .await
                .unwrap(),
            1
        );
        assert!(matches!(
            store
                .append_message("agent", "subject", "s1", Some(0), &message("b"))
                .await,
            Err(StoreError::Conflict {
                expected: 0,
                found: 1
            })
        ));
        store
            .append_message("agent", "subject", "s1", Some(1), &message("b"))
            .await
            .unwrap();
        let history = store
            .load_message_history("agent", "subject", "s1", None, 10)
            .await
            .unwrap();
        assert_eq!(
            history.iter().map(|m| m.seq).collect::<Vec<_>>(),
            vec![1, 2]
        );
        let page = store
            .load_message_history("agent", "subject", "s1", Some(1), 10)
            .await
            .unwrap();
        assert_eq!(page.len(), 1);
        assert_eq!(page[0].data.content, "b");
    }

    #[tokio::test]
    async fn delete_hides_session_but_not_the_message_log() {
        let store = MemorySessionStore::new();
        store
            .create_session("agent", "subject", "s1")
            .await
            .unwrap();
        store
            .append_message("agent", "subject", "s1", None, &message("a"))
            .await
            .unwrap();
        assert!(
            store
                .delete_session("agent", "subject", "s1")
                .await
                .unwrap()
        );
        assert!(
            store
                .list_sessions("agent", "subject", None, 10)
                .await
                .unwrap()
                .is_empty()
        );
        assert!(matches!(
            store.version("agent", "subject", "s1").await,
            Err(StoreError::NotFound(_))
        ));
    }
}
