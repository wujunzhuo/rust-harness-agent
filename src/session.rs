//! Session registry backed by SQLite.
//!
//! Sessions — not apps — are the unit of isolation, and are keyed by
//! `(app_id, subject_id, session_id)`: `app_id` is the tenant, `subject_id` is
//! the tenant's opaque end-user identity from the access token, and
//! `session_id` names a conversation within that scope. Rust never interprets
//! the subject: it is only a namespace. A session is claimed by one live
//! connection at a time, so two connections cannot blend conversations even if
//! one learns the other's id; the claim is released when that connection
//! terminates.
//!
//! History and the compression checkpoint live in SQLite and are read on every
//! access — there is no in-memory history cache. The only process-local state
//! is live turn handles (a cancellation token cannot be persisted). Tools get
//! their own temporary directories per call; sessions own no filesystem.
//! A session therefore survives both disconnects and process restarts.
//!
//! This registry deliberately has no expiry/GC policy. A real deployment can
//! back the store with Redis and let its own key TTL reclaim idle sessions;
//! soft-deleted rows are likewise reclaimed by that external service.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::context::{ChatMessage, INTERRUPTED_TURN_NOTICE, Role, SummaryCheckpoint};
use crate::llm_token::TokenizerKind;
use crate::store::{SqliteStore, Store, StoredMessage};

/// Errors returned by [`SessionRegistry`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SessionError {
    #[error("session not found: {0}")]
    NotFound(String),
    #[error("a prompt turn is already in progress for this session")]
    TurnInProgress,
    #[error("session is already in use by another connection")]
    SessionInUse,
    #[error("session storage error: {0}")]
    Storage(String),
}

/// Identity of a live prompt turn: the persisted per-session turn number plus
/// its cancellation token. The token is process-local; `turn_id` is shared by
/// every message the turn appends.
#[derive(Debug, Clone)]
pub struct TurnHandle {
    turn_id: u64,
    token: CancellationToken,
}

impl TurnHandle {
    pub fn token(&self) -> &CancellationToken {
        &self.token
    }

    /// 1-based turn number within the session, also stored on every message.
    pub fn turn_id(&self) -> u64 {
        self.turn_id
    }
}

#[derive(Debug, Default)]
struct RegistryInner {
    /// Live turns. A cancelled turn keeps its slot until its task ends.
    turns: HashMap<Key, TurnHandle>,
    /// Connection that currently owns each session. Process-local: released
    /// when the owning connection terminates.
    owners: HashMap<Key, String>,
    /// Sessions created by this process: their snapshots are never "recovered".
    created: HashSet<Key>,
    /// Loaded sessions whose first snapshot has been checked already, so an
    /// interrupted-turn marker is never injected twice.
    repair_checked: HashSet<Key>,
}

type Key = (String, String, String);

/// Shared session registry. Cheap to clone (an `Arc`).
#[derive(Clone)]
pub struct SessionRegistry {
    store: Arc<dyn Store>,
    inner: Arc<Mutex<RegistryInner>>,
}

impl Default for SessionRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for SessionRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SessionRegistry")
    }
}

impl SessionRegistry {
    /// In-memory storage: useful for tests and for running without a DB file.
    pub fn new() -> Self {
        Self::with_store(SqliteStore::memory())
    }

    /// Use a specific store backend (used by `ServerCtx::open`).
    pub fn with_store(store: Arc<dyn Store>) -> Self {
        Self {
            store,
            inner: Arc::new(Mutex::new(RegistryInner::default())),
        }
    }

    /// Persistent storage in the SQLite file at `path`.
    pub fn open(path: &std::path::Path) -> Result<Self, SessionError> {
        let store =
            SqliteStore::open(path).map_err(|err| SessionError::Storage(err.to_string()))?;
        Ok(Self {
            store,
            inner: Arc::new(Mutex::new(RegistryInner::default())),
        })
    }

    /// Handle to the shared store (also used for the apps table).
    pub fn store(&self) -> Arc<dyn Store> {
        self.store.clone()
    }

    /// Drain queued writes and stop the storage thread.
    pub async fn close(&self) -> Result<(), SessionError> {
        self.store
            .close()
            .await
            .map_err(|err| SessionError::Storage(err.to_string()))
    }

    /// Create a session under `(app_id, subject_id)` and return its id.
    pub async fn create(&self, app_id: &str, subject_id: &str) -> Result<String, SessionError> {
        // UUID v7 is time-ordered and `.simple()` omits the hyphens.
        let id = Uuid::now_v7().simple().to_string();
        self.store
            .create(app_id, subject_id, &id, now_millis())
            .await
            .map_err(|err| SessionError::Storage(err.to_string()))?;
        self.inner
            .lock()
            .await
            .created
            .insert(key(app_id, subject_id, &id));
        Ok(id)
    }

    /// Append a message without a model name (tests / direct wiring).
    pub async fn append(
        &self,
        app_id: &str,
        subject_id: &str,
        session_id: &str,
        turn_id: u64,
        msg: ChatMessage,
    ) -> Result<(), SessionError> {
        self.append_with_model(app_id, subject_id, session_id, turn_id, msg, None)
            .await
    }

    /// Append a message with the model name for its side of the conversation:
    /// the requested model for user/tool messages, the provider-reported model
    /// for assistant messages. All messages of a turn share its `turn_id`.
    pub async fn append_with_model(
        &self,
        app_id: &str,
        subject_id: &str,
        session_id: &str,
        turn_id: u64,
        msg: ChatMessage,
        model: Option<String>,
    ) -> Result<(), SessionError> {
        let exists = self
            .store
            .exists(app_id, subject_id, session_id)
            .await
            .map_err(|err| SessionError::Storage(err.to_string()))?;
        if !exists {
            return Err(SessionError::NotFound(session_id.to_string()));
        }
        // Allocate the sequence number from the session row before recording
        // the message; the message store never runs aggregate queries.
        let seq = self
            .store
            .allocate_seq(app_id, subject_id, session_id)
            .await
            .map_err(|err| SessionError::Storage(err.to_string()))?;
        let stored = StoredMessage {
            turn_id,
            seq: seq as i64,
            tokens: msg.tokens.map(|count| count as i64),
            tokenizer: msg.tokenizer.map(|kind| kind.as_u8() as i64),
            role: msg.role,
            content: msg.content,
            tool_calls: msg.tool_calls,
            tool_call_id: msg.tool_call_id,
            tool_name: msg.tool_name,
            created_at: crate::store::utc_now(),
            model,
        };
        self.store
            .append(app_id, subject_id, session_id, &stored)
            .await
            .map_err(|err| SessionError::Storage(err.to_string()))
    }

    /// Clone of a session's full history, or `None` if it is unknown.
    pub async fn history(
        &self,
        app_id: &str,
        subject_id: &str,
        session_id: &str,
    ) -> Option<Vec<ChatMessage>> {
        let snapshot = self
            .store
            .snapshot(app_id, subject_id, session_id)
            .await
            .ok()??;
        self.store
            .touch(app_id, subject_id, session_id, now_millis())
            .await
            .ok()?;
        decode_messages(snapshot.messages)
    }

    /// Snapshot of a session's history plus its compression checkpoint.
    ///
    /// Both are read in one SQLite transaction so the checkpoint always
    /// refers to a prefix of the returned history. After a restart, a turn
    /// interrupted mid-flight is aligned in memory with an assistant failure
    /// message; nothing is written back to the database.
    pub async fn snapshot(
        &self,
        app_id: &str,
        subject_id: &str,
        session_id: &str,
    ) -> Option<(Vec<ChatMessage>, Option<SummaryCheckpoint>)> {
        let result = self.snapshot_inner(app_id, subject_id, session_id).await?;
        self.store
            .touch(app_id, subject_id, session_id, now_millis())
            .await
            .ok()?;
        Some(result)
    }

    /// Read the same view without updating `last_seen_ms`. Used by
    /// `session/load`: viewing a session is not new chat activity and must not
    /// reorder `session/list`.
    pub async fn snapshot_without_touch(
        &self,
        app_id: &str,
        subject_id: &str,
        session_id: &str,
    ) -> Option<(Vec<ChatMessage>, Option<SummaryCheckpoint>)> {
        self.snapshot_inner(app_id, subject_id, session_id).await
    }

    async fn snapshot_inner(
        &self,
        app_id: &str,
        subject_id: &str,
        session_id: &str,
    ) -> Option<(Vec<ChatMessage>, Option<SummaryCheckpoint>)> {
        let snapshot = self
            .store
            .snapshot(app_id, subject_id, session_id)
            .await
            .ok()??;
        let mut messages = decode_messages(snapshot.messages)?;
        let checkpoint = snapshot
            .checkpoint
            .and_then(|value| serde_json::from_value::<SummaryCheckpoint>(value).ok());

        let key = key(app_id, subject_id, session_id);
        let mut inner = self.inner.lock().await;
        // A live turn means this is a healthy in-progress turn, not a crash.
        let live = inner.turns.contains_key(&key);
        if !inner.created.contains(&key)
            && inner.repair_checked.insert(key)
            && !live
            && interrupted_turn(&messages)
        {
            messages.push(ChatMessage::assistant(INTERRUPTED_TURN_NOTICE));
        }
        drop(inner);
        Some((messages, checkpoint))
    }

    /// Replace a session's compression checkpoint.
    pub async fn set_checkpoint(
        &self,
        app_id: &str,
        subject_id: &str,
        session_id: &str,
        checkpoint: SummaryCheckpoint,
    ) -> Result<(), SessionError> {
        let value = serde_json::to_string(&checkpoint)
            .map_err(|err| SessionError::Storage(err.to_string()))?;
        self.store
            .set_checkpoint(app_id, subject_id, session_id, &value)
            .await
            .map_err(|err| SessionError::Storage(err.to_string()))
    }

    /// Persist counts recomputed after a tokenizer change. Each entry is
    /// `(seq, tokens, tokenizer)`; writes are fire-and-forget like other
    /// message writes.
    pub async fn cache_token_counts(
        &self,
        app_id: &str,
        subject_id: &str,
        session_id: &str,
        entries: Vec<(i64, u64, u8)>,
    ) -> Result<(), SessionError> {
        self.store
            .update_token_counts(app_id, subject_id, session_id, entries)
            .await
            .map_err(|err| SessionError::Storage(err.to_string()))
    }

    /// Soft-delete a session, drop any live turn slot for it, and release the
    /// caller's claim. Messages are kept in the log (the `deleted_at` marker
    /// hides the session from list/load/exists); physical cleanup is left to
    /// the storage backend (e.g. Redis TTL or an external janitor).
    pub async fn delete_session(
        &self,
        app_id: &str,
        subject_id: &str,
        session_id: &str,
        owner_id: &str,
    ) -> Result<bool, SessionError> {
        let deleted = self
            .store
            .soft_delete_session(app_id, subject_id, session_id, now_millis())
            .await
            .map_err(|err| SessionError::Storage(err.to_string()))?;
        if deleted {
            let key = key(app_id, subject_id, session_id);
            let mut inner = self.inner.lock().await;
            inner.turns.remove(&key);
            inner.created.remove(&key);
            inner.repair_checked.remove(&key);
            drop(inner);
            self.release_session(app_id, subject_id, session_id, owner_id)
                .await;
        }
        Ok(deleted)
    }

    /// Claim a session for one connection. A session already held by another
    /// connection is rejected; an unknown session is reported so the client
    /// can create a fresh one. Repeated claims by the same owner are no-ops.
    pub async fn claim_session(
        &self,
        app_id: &str,
        subject_id: &str,
        session_id: &str,
        owner_id: &str,
    ) -> Result<(), SessionError> {
        let exists = self
            .store
            .exists(app_id, subject_id, session_id)
            .await
            .map_err(|err| SessionError::Storage(err.to_string()))?;
        if !exists {
            return Err(SessionError::NotFound(session_id.to_string()));
        }
        let mut inner = self.inner.lock().await;
        let key = key(app_id, subject_id, session_id);
        match inner.owners.get(&key) {
            Some(current) if current != owner_id => Err(SessionError::SessionInUse),
            Some(_) => Ok(()),
            None => {
                inner.owners.insert(key, owner_id.to_string());
                Ok(())
            }
        }
    }

    /// Whether a connection owns a session. Unclaimed sessions are open to the
    /// first connection that uses them.
    pub async fn is_owner(
        &self,
        app_id: &str,
        subject_id: &str,
        session_id: &str,
        owner_id: &str,
    ) -> bool {
        let inner = self.inner.lock().await;
        inner
            .owners
            .get(&key(app_id, subject_id, session_id))
            .is_none_or(|owner| owner == owner_id)
    }

    /// Release one session when its owner rotates to a new one.
    pub async fn release_session(
        &self,
        app_id: &str,
        subject_id: &str,
        session_id: &str,
        owner_id: &str,
    ) {
        let mut inner = self.inner.lock().await;
        let key = key(app_id, subject_id, session_id);
        if inner
            .owners
            .get(&key)
            .is_some_and(|owner| owner == owner_id)
        {
            inner.owners.remove(&key);
        }
    }

    /// Release all sessions held by a terminated connection.
    pub async fn release_owner(&self, owner_id: &str) {
        let mut inner = self.inner.lock().await;
        inner.owners.retain(|_, owner| owner != owner_id);
    }

    /// Begin a prompt turn. Rejects concurrent prompts for the same session.
    pub async fn begin_turn(
        &self,
        app_id: &str,
        subject_id: &str,
        session_id: &str,
    ) -> Result<TurnHandle, SessionError> {
        let exists = self
            .store
            .exists(app_id, subject_id, session_id)
            .await
            .map_err(|err| SessionError::Storage(err.to_string()))?;
        if !exists {
            return Err(SessionError::NotFound(session_id.to_string()));
        }
        let mut inner = self.inner.lock().await;
        let key = key(app_id, subject_id, session_id);
        if inner.turns.contains_key(&key) {
            return Err(SessionError::TurnInProgress);
        }
        // Turn numbers are allocated atomically in the session row, not derived
        // from the message log; no FIFO ordering assumption is needed.
        let turn_id = self
            .store
            .allocate_turn(app_id, subject_id, session_id, now_millis())
            .await
            .map_err(|err| SessionError::Storage(err.to_string()))?;
        let turn = TurnHandle {
            turn_id,
            token: CancellationToken::new(),
        };
        inner.turns.insert(key, turn.clone());
        self.store
            .touch(app_id, subject_id, session_id, now_millis())
            .await
            .map_err(|err| SessionError::Storage(err.to_string()))?;
        Ok(turn)
    }

    /// Finish the current turn, clearing the slot only if it still owns it.
    pub async fn end_turn(
        &self,
        app_id: &str,
        subject_id: &str,
        session_id: &str,
        turn: &TurnHandle,
    ) {
        let mut inner = self.inner.lock().await;
        let key = key(app_id, subject_id, session_id);
        if inner
            .turns
            .get(&key)
            .is_some_and(|current| current.turn_id == turn.turn_id)
        {
            inner.turns.remove(&key);
        }
        self.store
            .touch(app_id, subject_id, session_id, now_millis())
            .await
            .ok();
    }

    /// Fire the in-flight turn's cancellation token. The slot stays occupied
    /// until the turn task calls `end_turn`.
    pub async fn cancel(&self, app_id: &str, subject_id: &str, session_id: &str) -> bool {
        let inner = self.inner.lock().await;
        match inner.turns.get(&key(app_id, subject_id, session_id)) {
            Some(turn) => {
                turn.token.cancel();
                true
            }
            None => false,
        }
    }
}

fn now_millis() -> i64 {
    crate::store::now_millis()
}

fn key(app_id: &str, subject_id: &str, session_id: &str) -> Key {
    (
        app_id.to_string(),
        subject_id.to_string(),
        session_id.to_string(),
    )
}

fn decode_messages(messages: Vec<StoredMessage>) -> Option<Vec<ChatMessage>> {
    Some(
        messages
            .into_iter()
            .map(|stored| ChatMessage {
                turn_id: stored.turn_id,
                seq: stored.seq,
                tokens: stored.tokens.map(|count| count as u64),
                tokenizer: stored
                    .tokenizer
                    .and_then(|value| u8::try_from(value).ok())
                    .and_then(TokenizerKind::from_u8),
                role: stored.role,
                content: stored.content,
                tool_calls: stored.tool_calls,
                tool_call_id: stored.tool_call_id,
                tool_name: stored.tool_name,
            })
            .collect(),
    )
}

/// A turn that ended without a final answer leaves the history unbalanced.
fn interrupted_turn(messages: &[ChatMessage]) -> bool {
    match messages.last() {
        None => false,
        Some(msg) => match msg.role {
            Role::User | Role::Tool => true,
            Role::Assistant => !msg.tool_calls.is_empty(),
            Role::System | Role::Developer => false,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::SessionStore;

    const APP: &str = "app";
    const SUBJECT: &str = "subject";

    #[tokio::test]
    async fn loading_a_session_does_not_change_list_order() {
        let store = SqliteStore::memory();
        let registry = SessionRegistry::with_store(store.clone());
        store.create(APP, SUBJECT, "s1", 1_000).await.unwrap();
        store.create(APP, SUBJECT, "s2", 2_000).await.unwrap();

        assert!(
            registry
                .snapshot_without_touch(APP, SUBJECT, "s1")
                .await
                .is_some()
        );
        let rows = store.list_sessions(APP, SUBJECT, None, 10).await.unwrap();
        assert_eq!(rows[0].session_id, "s2");
        assert_eq!(rows[1].session_id, "s1");
        assert_eq!(rows[1].last_seen_ms, 1_000);
    }

    #[tokio::test]
    async fn create_returns_unique_ids() {
        let registry = SessionRegistry::new();
        let a = registry.create(APP, SUBJECT).await.unwrap();
        let b = registry.create(APP, SUBJECT).await.unwrap();
        assert_ne!(a, b);
        assert!(registry.history(APP, SUBJECT, &a).await.is_some());
    }

    #[tokio::test]
    async fn session_ids_are_uuid_v7_without_hyphens() {
        let registry = SessionRegistry::new();
        let id = registry.create(APP, SUBJECT).await.unwrap();
        assert_eq!(id.len(), 32, "simple UUID format: {id}");
        assert!(!id.contains('-'), "{id}");
        let parsed = uuid::Uuid::try_parse(&id).expect("valid UUID");
        assert_eq!(parsed.get_version_num(), 7, "{id}");
    }

    #[tokio::test]
    async fn messages_carry_turn_id_seq_and_utc_timestamp() {
        let store = SqliteStore::memory();
        let registry = SessionRegistry::with_store(store.clone());
        let id = registry.create(APP, SUBJECT).await.unwrap();

        let first = registry.begin_turn(APP, SUBJECT, &id).await.unwrap();
        assert_eq!(first.turn_id(), 1);
        registry
            .append(APP, SUBJECT, &id, first.turn_id(), ChatMessage::user("q1"))
            .await
            .unwrap();
        registry
            .append(
                APP,
                SUBJECT,
                &id,
                first.turn_id(),
                ChatMessage::assistant("a1"),
            )
            .await
            .unwrap();
        registry.end_turn(APP, SUBJECT, &id, &first).await;

        let second = registry.begin_turn(APP, SUBJECT, &id).await.unwrap();
        assert_eq!(second.turn_id(), 2);
        registry
            .append(APP, SUBJECT, &id, second.turn_id(), ChatMessage::user("q2"))
            .await
            .unwrap();

        let snapshot = store.snapshot(APP, SUBJECT, &id).await.unwrap().unwrap();
        assert_eq!(
            snapshot
                .messages
                .iter()
                .map(|m| m.turn_id)
                .collect::<Vec<_>>(),
            vec![1, 1, 2]
        );
        assert_eq!(
            snapshot.messages.iter().map(|m| m.seq).collect::<Vec<_>>(),
            vec![1, 2, 3]
        );
        assert!(
            snapshot
                .messages
                .iter()
                .all(|m| m.created_at.len() == 24 && m.created_at.ends_with('Z'))
        );
    }

    #[tokio::test]
    async fn append_preserves_order() {
        let registry = SessionRegistry::new();
        let id = registry.create(APP, SUBJECT).await.unwrap();
        registry
            .append(APP, SUBJECT, &id, 1, ChatMessage::user("q1"))
            .await
            .unwrap();
        registry
            .append(APP, SUBJECT, &id, 1, ChatMessage::assistant("a1"))
            .await
            .unwrap();
        registry
            .append(APP, SUBJECT, &id, 1, ChatMessage::user("q2"))
            .await
            .unwrap();
        let history = registry.history(APP, SUBJECT, &id).await.unwrap();
        assert_eq!(history.len(), 3);
        assert_eq!(history[0].content, "q1");
        assert_eq!(history[2].content, "q2");
    }

    #[tokio::test]
    async fn sessions_are_scoped_per_app_and_subject() {
        let registry = SessionRegistry::new();
        let id = registry.create("app-a", "s1").await.unwrap();
        assert!(registry.history("app-b", "s1", &id).await.is_none());
        assert!(registry.history("app-a", "s2", &id).await.is_none());
        assert_eq!(
            registry
                .append("app-b", "s1", &id, 1, ChatMessage::user("x"))
                .await,
            Err(SessionError::NotFound(id.clone()))
        );
        assert!(registry.history("app-a", "s1", &id).await.is_some());
    }

    #[tokio::test]
    async fn checkpoint_round_trips_with_the_session() {
        let registry = SessionRegistry::new();
        let id = registry.create(APP, SUBJECT).await.unwrap();
        let (history, checkpoint) = registry.snapshot(APP, SUBJECT, &id).await.unwrap();
        assert!(history.is_empty());
        assert!(checkpoint.is_none());

        registry
            .set_checkpoint(
                APP,
                SUBJECT,
                &id,
                SummaryCheckpoint {
                    covered_messages: 3,
                    summary: "earlier".into(),
                    turn_id: 1,
                },
            )
            .await
            .unwrap();
        let (_, checkpoint) = registry.snapshot(APP, SUBJECT, &id).await.unwrap();
        assert_eq!(checkpoint.unwrap().covered_messages, 3);

        // Appending to an unknown session is an error; rows are scoped.
        assert_eq!(
            registry
                .append(APP, SUBJECT, "nope", 1, ChatMessage::user("x"))
                .await,
            Err(SessionError::NotFound("nope".into()))
        );
    }

    #[tokio::test]
    async fn unknown_session_errors() {
        let registry = SessionRegistry::new();
        assert_eq!(
            registry
                .append(APP, SUBJECT, "nope", 1, ChatMessage::user("x"))
                .await,
            Err(SessionError::NotFound("nope".into()))
        );
        assert!(registry.history(APP, SUBJECT, "nope").await.is_none());
        assert_eq!(
            registry.begin_turn(APP, SUBJECT, "nope").await.unwrap_err(),
            SessionError::NotFound("nope".into())
        );
    }

    #[tokio::test]
    async fn second_concurrent_turn_is_rejected() {
        let registry = SessionRegistry::new();
        let id = registry.create(APP, SUBJECT).await.unwrap();
        let first = registry.begin_turn(APP, SUBJECT, &id).await.unwrap();
        assert!(!first.token().is_cancelled());
        assert_eq!(
            registry.begin_turn(APP, SUBJECT, &id).await.unwrap_err(),
            SessionError::TurnInProgress
        );

        registry.end_turn(APP, SUBJECT, &id, &first).await;
        assert!(registry.begin_turn(APP, SUBJECT, &id).await.is_ok());
    }

    #[tokio::test]
    async fn cancelled_turn_keeps_slot_until_task_finishes() {
        let registry = SessionRegistry::new();
        let id = registry.create(APP, SUBJECT).await.unwrap();
        let first = registry.begin_turn(APP, SUBJECT, &id).await.unwrap();
        first.token().cancel();
        assert_eq!(
            registry.begin_turn(APP, SUBJECT, &id).await.unwrap_err(),
            SessionError::TurnInProgress
        );
        registry
            .append(APP, SUBJECT, &id, first.turn_id(), ChatMessage::user("q"))
            .await
            .unwrap();
        registry.end_turn(APP, SUBJECT, &id, &first).await;
        let second = registry.begin_turn(APP, SUBJECT, &id).await.unwrap();
        assert!(second.turn_id() > first.turn_id());
    }

    #[tokio::test]
    async fn end_turn_only_clears_its_own_turn() {
        let registry = SessionRegistry::new();
        let id = registry.create(APP, SUBJECT).await.unwrap();
        let first = registry.begin_turn(APP, SUBJECT, &id).await.unwrap();
        first.token().cancel();
        registry
            .append(APP, SUBJECT, &id, first.turn_id(), ChatMessage::user("q1"))
            .await
            .unwrap();
        registry.end_turn(APP, SUBJECT, &id, &first).await;

        let second = registry.begin_turn(APP, SUBJECT, &id).await.unwrap();
        assert!(second.turn_id() > first.turn_id());
        registry
            .append(APP, SUBJECT, &id, second.turn_id(), ChatMessage::user("q2"))
            .await
            .unwrap();
        // Stale end_turn must not clear the newer turn's slot.
        registry.end_turn(APP, SUBJECT, &id, &first).await;
        assert_eq!(
            registry.begin_turn(APP, SUBJECT, &id).await.unwrap_err(),
            SessionError::TurnInProgress
        );
        registry.end_turn(APP, SUBJECT, &id, &second).await;
        assert!(
            registry
                .begin_turn(APP, SUBJECT, &id)
                .await
                .unwrap()
                .turn_id()
                > second.turn_id()
        );
    }

    #[tokio::test]
    async fn cancel_fires_inflight_token() {
        let registry = SessionRegistry::new();
        let id = registry.create(APP, SUBJECT).await.unwrap();
        let turn = registry.begin_turn(APP, SUBJECT, &id).await.unwrap();
        assert!(registry.cancel(APP, SUBJECT, &id).await);
        assert!(turn.token().is_cancelled());
        assert!(registry.cancel(APP, SUBJECT, &id).await);
        registry.end_turn(APP, SUBJECT, &id, &turn).await;
        assert!(!registry.cancel(APP, SUBJECT, &id).await);
        assert!(!registry.cancel(APP, SUBJECT, "unknown").await);
    }

    // -- persistence --------------------------------------------------------

    #[tokio::test]
    async fn history_survives_a_restart() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sessions.db");
        let id = {
            let registry = SessionRegistry::open(&path).unwrap();
            let id = registry.create(APP, SUBJECT).await.unwrap();
            registry
                .append(APP, SUBJECT, &id, 1, ChatMessage::user("before restart"))
                .await
                .unwrap();
            registry
                .set_checkpoint(
                    APP,
                    SUBJECT,
                    &id,
                    SummaryCheckpoint {
                        covered_messages: 1,
                        summary: "checkpoint".into(),
                        turn_id: 1,
                    },
                )
                .await
                .unwrap();
            registry.close().await.unwrap();
            id
        };
        let registry = SessionRegistry::open(&path).unwrap();
        let history = registry.history(APP, SUBJECT, &id).await.unwrap();
        assert_eq!(history.len(), 1);
        assert_eq!(history[0].content, "before restart");
    }

    #[tokio::test]
    async fn interrupted_turn_is_aligned_in_memory_only() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sessions.db");
        let id = {
            let registry = SessionRegistry::open(&path).unwrap();
            let id = registry.create(APP, SUBJECT).await.unwrap();
            // A crash after the user message but before the answer.
            registry
                .append(APP, SUBJECT, &id, 1, ChatMessage::user("unanswered"))
                .await
                .unwrap();
            registry.close().await.unwrap();
            id
        };
        let registry = SessionRegistry::open(&path).unwrap();
        let (history, _) = registry.snapshot(APP, SUBJECT, &id).await.unwrap();
        assert_eq!(history.len(), 2);
        assert_eq!(history[1].role, Role::Assistant);
        assert_eq!(history[1].content, INTERRUPTED_TURN_NOTICE);

        // The repair is not written back to SQLite.
        let raw = registry.history(APP, SUBJECT, &id).await.unwrap();
        assert_eq!(raw.len(), 1);
        // It is not injected again on later snapshots (one marker per restart).
        let (again, _) = registry.snapshot(APP, SUBJECT, &id).await.unwrap();
        assert_eq!(again.len(), 1);
    }
}
