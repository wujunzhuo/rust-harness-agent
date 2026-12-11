//! In-memory [`SessionStore`] for ephemeral sessions.
//!
//! Apps are always persistent ([`crate::store::AppStore`]); a session, however,
//! can live only as long as the connection that owns it. This implementation
//! keeps session metadata and messages in one lock-guarded map, so `snapshot`
//! and `append_batch` have the same atomicity guarantees as the SQLite store.
//! Nothing is written to disk. When the owner disconnects,
//! [`crate::session::SessionRegistry`] calls `remove_session` to drop the data.
//! Exporting history to a remote log is a separate job over the persistent
//! SQLite store, not a concern of this type.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use serde_json::Value;

use crate::store::{Result, SessionMeta, SessionStore, Snapshot, StoreError, StoredMessage};

type Key = (String, String, String);

#[derive(Debug, Default)]
struct MemorySession {
    next_seq: i64,
    max_turn_id: u64,
    checkpoint: Option<Value>,
    deleted_at: Option<i64>,
    /// Monotonic creation order, used by `list_sessions` instead of UUIDv7.
    created_order: u64,
}

#[derive(Debug, Default)]
struct MemoryState {
    sessions: HashMap<Key, MemorySession>,
    messages: HashMap<Key, Vec<StoredMessage>>,
    next_created_order: u64,
}

/// Session store whose contents disappear with the process or on owner
/// disconnect. Cheap to clone: all clones share the same in-memory state.
#[derive(Clone, Debug, Default)]
pub struct MemorySessionStore {
    state: Arc<Mutex<MemoryState>>,
}

impl MemorySessionStore {
    pub fn new() -> Self {
        Self::default()
    }

    fn key(app: &str, subject: &str, session: &str) -> Key {
        (app.to_string(), subject.to_string(), session.to_string())
    }

    fn live(state: &Mutex<MemoryState>, key: &Key) -> Result<bool> {
        Ok(state
            .lock()
            .unwrap()
            .sessions
            .get(key)
            .is_some_and(|session| session.deleted_at.is_none()))
    }
}

#[async_trait]
impl SessionStore for MemorySessionStore {
    async fn create(&self, app: &str, subject: &str, session: &str) -> Result<()> {
        let mut state = self.state.lock().unwrap();
        let key = Self::key(app, subject, session);
        if !state.sessions.contains_key(&key) {
            let created_order = state.next_created_order;
            state.next_created_order += 1;
            state.sessions.insert(
                key.clone(),
                MemorySession {
                    next_seq: 1,
                    created_order,
                    ..MemorySession::default()
                },
            );
            state.messages.insert(key, Vec::new());
        }
        Ok(())
    }

    async fn soft_delete_session(
        &self,
        app: &str,
        subject: &str,
        session: &str,
        deleted_at_ms: i64,
    ) -> Result<bool> {
        let mut state = self.state.lock().unwrap();
        let key = Self::key(app, subject, session);
        match state.sessions.get_mut(&key) {
            Some(record) if record.deleted_at.is_none() => {
                record.deleted_at = Some(deleted_at_ms);
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    async fn list_sessions(
        &self,
        app: &str,
        subject: &str,
        after: Option<&str>,
        limit: usize,
    ) -> Result<Vec<SessionMeta>> {
        let state = self.state.lock().unwrap();
        let mut rows: Vec<(u64, String)> = state
            .sessions
            .iter()
            .filter(|(key, record)| {
                key.0 == app
                    && key.1 == subject
                    && record.deleted_at.is_none()
                    && after.is_none_or(|cursor| key.2.as_str() > cursor)
            })
            .map(|(key, record)| (record.created_order, key.2.clone()))
            .collect();
        rows.sort_by_key(|row| std::cmp::Reverse(row.0));
        Ok(rows
            .into_iter()
            .take(limit)
            .map(|(_, session_id)| SessionMeta { session_id })
            .collect())
    }

    async fn allocate_turn(&self, app: &str, subject: &str, session: &str) -> Result<u64> {
        let mut state = self.state.lock().unwrap();
        let key = Self::key(app, subject, session);
        let record = state
            .sessions
            .get_mut(&key)
            .ok_or_else(|| StoreError::Decode(format!("unknown session {session}")))?;
        record.max_turn_id = record.max_turn_id.saturating_add(1);
        Ok(record.max_turn_id)
    }

    async fn allocate_seq(&self, app: &str, subject: &str, session: &str) -> Result<u64> {
        let mut state = self.state.lock().unwrap();
        let key = Self::key(app, subject, session);
        let record = state
            .sessions
            .get_mut(&key)
            .ok_or_else(|| StoreError::Decode(format!("unknown session {session}")))?;
        let next = record.next_seq;
        record.next_seq = record.next_seq.saturating_add(1);
        Ok(next as u64)
    }

    async fn set_checkpoint(
        &self,
        app: &str,
        subject: &str,
        session: &str,
        json: &str,
    ) -> Result<()> {
        let value: Value = serde_json::from_str(json)?;
        let mut state = self.state.lock().unwrap();
        let key = Self::key(app, subject, session);
        let record = state
            .sessions
            .get_mut(&key)
            .ok_or_else(|| StoreError::Decode(format!("unknown session {session}")))?;
        record.checkpoint = Some(value);
        Ok(())
    }

    async fn checkpoint(&self, app: &str, subject: &str, session: &str) -> Result<Option<Value>> {
        let state = self.state.lock().unwrap();
        let key = Self::key(app, subject, session);
        Ok(state
            .sessions
            .get(&key)
            .and_then(|record| record.checkpoint.clone()))
    }

    async fn exists(&self, app: &str, subject: &str, session: &str) -> Result<bool> {
        Self::live(&self.state, &Self::key(app, subject, session))
    }

    async fn append(
        &self,
        app: &str,
        subject: &str,
        session: &str,
        message: &StoredMessage,
    ) -> Result<()> {
        let mut state = self.state.lock().unwrap();
        let key = Self::key(app, subject, session);
        state.messages.entry(key).or_default().push(message.clone());
        Ok(())
    }

    async fn list_by_session(
        &self,
        app: &str,
        subject: &str,
        session: &str,
    ) -> Result<Vec<StoredMessage>> {
        let state = self.state.lock().unwrap();
        let key = Self::key(app, subject, session);
        let mut messages = state.messages.get(&key).cloned().unwrap_or_default();
        messages.sort_by_key(|message| message.seq);
        Ok(messages)
    }

    async fn update_token_counts(
        &self,
        app: &str,
        subject: &str,
        session: &str,
        entries: Vec<(i64, u64, u8)>,
    ) -> Result<()> {
        let mut state = self.state.lock().unwrap();
        let key = Self::key(app, subject, session);
        if let Some(messages) = state.messages.get_mut(&key) {
            for (seq, tokens, tokenizer) in entries {
                if let Some(message) = messages.iter_mut().find(|message| message.seq == seq) {
                    message.tokens = Some(tokens as i64);
                    message.tokenizer = Some(tokenizer as i64);
                }
            }
        }
        Ok(())
    }

    async fn append_batch(
        &self,
        app: &str,
        subject: &str,
        session: &str,
        mut messages: Vec<StoredMessage>,
    ) -> Result<bool> {
        let mut state = self.state.lock().unwrap();
        let key = Self::key(app, subject, session);
        let Some(record) = state
            .sessions
            .get_mut(&key)
            .filter(|record| record.deleted_at.is_none())
        else {
            return Ok(false);
        };
        let first_seq = record.next_seq;
        record.next_seq = record.next_seq.saturating_add(messages.len() as i64);
        for (offset, message) in messages.iter_mut().enumerate() {
            message.seq = first_seq + offset as i64;
        }
        state.messages.entry(key).or_default().extend(messages);
        Ok(true)
    }

    async fn snapshot(&self, app: &str, subject: &str, session: &str) -> Result<Option<Snapshot>> {
        let state = self.state.lock().unwrap();
        let key = Self::key(app, subject, session);
        let Some(record) = state
            .sessions
            .get(&key)
            .filter(|record| record.deleted_at.is_none())
        else {
            return Ok(None);
        };
        let mut messages = state.messages.get(&key).cloned().unwrap_or_default();
        messages.sort_by_key(|message| message.seq);
        Ok(Some(Snapshot {
            messages,
            checkpoint: record.checkpoint.clone(),
        }))
    }

    async fn remove_session(&self, app: &str, subject: &str, session: &str) -> Result<()> {
        let mut state = self.state.lock().unwrap();
        let key = Self::key(app, subject, session);
        state.sessions.remove(&key);
        state.messages.remove(&key);
        Ok(())
    }

    async fn close(&self) -> Result<()> {
        let mut state = self.state.lock().unwrap();
        state.sessions.clear();
        state.messages.clear();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::Role;

    fn message(turn_id: u64, role: Role, content: &str) -> StoredMessage {
        StoredMessage {
            turn_id,
            seq: 0,
            tokens: None,
            tokenizer: None,
            role,
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_name: None,
            created_at: crate::store::utc_now(),
            model: None,
        }
    }

    #[tokio::test]
    async fn batch_and_snapshot_are_consistent_and_ordered() {
        let store = MemorySessionStore::new();
        store.create("app", "subject", "s1").await.unwrap();
        assert!(store.exists("app", "subject", "s1").await.unwrap());
        assert_eq!(
            store.allocate_turn("app", "subject", "s1").await.unwrap(),
            1
        );
        let committed = store
            .append_batch(
                "app",
                "subject",
                "s1",
                vec![
                    message(1, Role::User, "q"),
                    message(1, Role::Assistant, "a"),
                ],
            )
            .await
            .unwrap();
        assert!(committed);
        let seq = store.allocate_seq("app", "subject", "s1").await.unwrap();
        let mut extra = message(1, Role::User, "q2");
        extra.seq = seq as i64;
        store.append("app", "subject", "s1", &extra).await.unwrap();

        let snapshot = store
            .snapshot("app", "subject", "s1")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            snapshot
                .messages
                .iter()
                .map(|msg| msg.seq)
                .collect::<Vec<_>>(),
            vec![1, 2, 3]
        );
        assert_eq!(snapshot.messages[0].content, "q");
    }

    #[tokio::test]
    async fn delete_and_owner_cleanup_drop_everything() {
        let store = MemorySessionStore::new();
        store.create("app", "subject", "s1").await.unwrap();
        store.create("app", "subject", "s2").await.unwrap();
        assert_eq!(
            store
                .list_sessions("app", "subject", None, 10)
                .await
                .unwrap()
                .len(),
            2
        );

        assert!(
            store
                .soft_delete_session("app", "subject", "s2", 1)
                .await
                .unwrap()
        );
        assert!(!store.exists("app", "subject", "s2").await.unwrap());
        assert_eq!(
            store
                .list_sessions("app", "subject", None, 10)
                .await
                .unwrap()
                .len(),
            1
        );

        store.remove_session("app", "subject", "s1").await.unwrap();
        assert!(!store.exists("app", "subject", "s1").await.unwrap());
        assert!(
            store
                .snapshot("app", "subject", "s1")
                .await
                .unwrap()
                .is_none()
        );
    }

    #[tokio::test]
    async fn unknown_session_rejects_writes() {
        let store = MemorySessionStore::new();
        assert!(
            !store
                .append_batch(
                    "app",
                    "subject",
                    "missing",
                    vec![message(1, Role::User, "q")]
                )
                .await
                .unwrap()
        );
        assert!(
            store
                .allocate_seq("app", "subject", "missing")
                .await
                .is_err()
        );
    }
}
