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
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use serde_json::Value;
use tokio::time::sleep;

use crate::store::{Result, SessionMeta, SessionStore, Snapshot, StoreError, StoredMessage};

type Key = (String, String, String);

/// Ephemeral sessions expire 12 hours after their last message was written.
pub const DEFAULT_EPHEMERAL_SESSION_TTL: Duration = Duration::from_secs(12 * 60 * 60);

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}

#[derive(Debug, Default)]
struct MemorySession {
    next_seq: i64,
    max_turn_id: u64,
    checkpoint: Option<Value>,
    deleted_at: Option<i64>,
    /// Monotonic creation order, used by `list_sessions` instead of UUIDv7.
    created_order: u64,
    /// Last message write (or creation for an empty session), Unix ms.
    updated_at_ms: i64,
}

#[derive(Debug, Default)]
struct MemoryState {
    sessions: HashMap<Key, MemorySession>,
    messages: HashMap<Key, Vec<StoredMessage>>,
    next_created_order: u64,
}

/// Session store whose contents disappear with the process or on owner
/// disconnect. Cheap to clone: all clones share the same in-memory state.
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
        // A background sweep frees inactive sessions without waiting for a
        // request. Skip when constructed outside a Tokio runtime (e.g. tests).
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

    /// Lock the state and drop sessions idle longer than the TTL.
    fn lock(&self) -> MutexGuard<'_, MemoryState> {
        let mut state = self.state.lock().unwrap();
        let now = now_ms();
        let ttl_ms = self.ttl.as_millis() as i64;
        let expired: Vec<Key> = state
            .sessions
            .iter()
            .filter(|(_, record)| now.saturating_sub(record.updated_at_ms) >= ttl_ms)
            .map(|(key, _)| key.clone())
            .collect();
        for key in expired {
            state.sessions.remove(&key);
            state.messages.remove(&key);
        }
        state
    }

    fn key(app: &str, subject: &str, session: &str) -> Key {
        (app.to_string(), subject.to_string(), session.to_string())
    }

    fn live(state: &MemoryState, key: &Key) -> Result<bool> {
        Ok(state
            .sessions
            .get(key)
            .is_some_and(|session| session.deleted_at.is_none()))
    }
}

#[async_trait]
impl SessionStore for MemorySessionStore {
    async fn create(&self, app: &str, subject: &str, session: &str) -> Result<()> {
        let mut state = self.lock();
        let key = Self::key(app, subject, session);
        if !state.sessions.contains_key(&key) {
            let created_order = state.next_created_order;
            state.next_created_order += 1;
            state.sessions.insert(
                key.clone(),
                MemorySession {
                    next_seq: 1,
                    created_order,
                    updated_at_ms: now_ms(),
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
        let mut state = self.lock();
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
        let state = self.lock();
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
        let mut state = self.lock();
        let key = Self::key(app, subject, session);
        let record = state
            .sessions
            .get_mut(&key)
            .ok_or_else(|| StoreError::Decode(format!("unknown session {session}")))?;
        record.max_turn_id = record.max_turn_id.saturating_add(1);
        Ok(record.max_turn_id)
    }

    async fn allocate_seq(&self, app: &str, subject: &str, session: &str) -> Result<u64> {
        let mut state = self.lock();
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
        let mut state = self.lock();
        let key = Self::key(app, subject, session);
        let record = state
            .sessions
            .get_mut(&key)
            .ok_or_else(|| StoreError::Decode(format!("unknown session {session}")))?;
        record.checkpoint = Some(value);
        Ok(())
    }

    async fn checkpoint(&self, app: &str, subject: &str, session: &str) -> Result<Option<Value>> {
        let state = self.lock();
        let key = Self::key(app, subject, session);
        Ok(state
            .sessions
            .get(&key)
            .and_then(|record| record.checkpoint.clone()))
    }

    async fn exists(&self, app: &str, subject: &str, session: &str) -> Result<bool> {
        Self::live(&self.lock(), &Self::key(app, subject, session))
    }

    async fn append(
        &self,
        app: &str,
        subject: &str,
        session: &str,
        message: &StoredMessage,
    ) -> Result<()> {
        let mut state = self.lock();
        let key = Self::key(app, subject, session);
        state
            .messages
            .entry(key.clone())
            .or_default()
            .push(message.clone());
        if let Some(record) = state.sessions.get_mut(&key) {
            record.updated_at_ms = now_ms();
        }
        Ok(())
    }

    async fn list_by_session(
        &self,
        app: &str,
        subject: &str,
        session: &str,
    ) -> Result<Vec<StoredMessage>> {
        let state = self.lock();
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
        let mut state = self.lock();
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
        let mut state = self.lock();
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
        state
            .messages
            .entry(key.clone())
            .or_default()
            .extend(messages);
        if let Some(record) = state.sessions.get_mut(&key) {
            record.updated_at_ms = now_ms();
        }
        Ok(true)
    }

    async fn snapshot(&self, app: &str, subject: &str, session: &str) -> Result<Option<Snapshot>> {
        let state = self.lock();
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
        let mut state = self.lock();
        let key = Self::key(app, subject, session);
        state.sessions.remove(&key);
        state.messages.remove(&key);
        Ok(())
    }

    async fn close(&self) -> Result<()> {
        let mut state = self.lock();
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
    async fn idle_ephemeral_session_expires() {
        let store = MemorySessionStore::with_ttl(Duration::from_millis(80));
        store.create("app", "subject", "s1").await.unwrap();
        store
            .append_batch("app", "subject", "s1", vec![message(1, Role::User, "q")])
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(120)).await;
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
    async fn message_write_refreshes_ephemeral_ttl() {
        let store = MemorySessionStore::with_ttl(Duration::from_millis(120));
        store.create("app", "subject", "s1").await.unwrap();
        tokio::time::sleep(Duration::from_millis(80)).await;
        store
            .append("app", "subject", "s1", &message(1, Role::User, "q"))
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(80)).await;
        assert!(store.exists("app", "subject", "s1").await.unwrap());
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
