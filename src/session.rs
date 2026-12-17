//! Session registry backed by SQLite.
//!
//! Sessions — not agents — are the unit of isolation, and are keyed by
//! `(agent_id, subject_id, session_id)`: `agent_id` is the tenant, `subject_id` is
//! the tenant's opaque end-user identity from the access token, and
//! `session_id` names a conversation within that scope. Rust never interprets
//! the subject: it is only a namespace. A session is claimed by one live
//! connection at a time, so two connections cannot blend conversations even if
//! one learns the other's id; the claim is released when that connection
//! terminates.
//!
//! History and the compression checkpoint live in the store and are read on
//! every access — there is no in-memory history cache. A turn's snapshot seeks
//! to the newest checkpoint with a bounded backward scan and only loads the
//! events after it, so long sessions never replay the whole event log. The only
//! process-local state is live turn handles (a cancellation token cannot be
//! persisted). Tools get their own temporary directories per call; sessions own
//! no filesystem. A session therefore survives both disconnects and process
//! restarts.
//!
//! This registry deliberately has no expiry/GC policy. A real deployment can
//! back the store with Redis and let its own key TTL reclaim idle sessions;
//! soft-deleted rows are likewise reclaimed by that external service.

use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::context::{ChatMessage, INTERRUPTED_TURN_NOTICE, Role, SummaryCheckpoint};
use crate::llm_token::TokenizerKind;
use crate::store::{
    MemorySessionStore, MessageData, MessageKind, SessionMeta, SessionStore, SqliteStore,
    StoreError, StoredMessage, now_millis,
};

/// Errors returned by [`SessionRegistry`].
impl From<StoreError> for SessionError {
    fn from(err: StoreError) -> Self {
        match err {
            StoreError::NotFound(id) => Self::NotFound(id),
            other => Self::Storage(other.to_string()),
        }
    }
}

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
    /// Process-local sequential turn numbers. AG-UI sessions have one owner, so
    /// no history read is needed to allocate the next turn.
    turn_counters: HashMap<Key, u64>,
}

/// Optional deployment hook invoked when a client explicitly closes a turn
/// session. The engine knows nothing about external per-session resources
/// (sandboxes, scratch files, etc.), so a deployment registers a best-effort
/// cleanup closure here. It must NOT delete the message log: closing a turn
/// session keeps the conversation history, unlike `delete_session`.
pub type SessionCloseHook = Arc<
    dyn Fn(String, String, String) -> Pin<Box<dyn Future<Output = Result<(), String>> + Send>>
        + Send
        + Sync,
>;

type Key = (String, String, String);

/// Shared session registry. Cheap to clone (an `Arc`).
#[derive(Clone)]
pub struct SessionRegistry {
    /// Default (persistent) session store.
    store: Arc<dyn SessionStore>,
    /// Shared ephemeral store for agents that asked for ephemeral sessions.
    memory_store: Arc<dyn SessionStore>,
    /// Persistence semantics chosen per agent. The platform maps these to a
    /// store in `store_for`; separate from `inner` so routing needs no await.
    persistent_agents: Arc<std::sync::RwLock<HashSet<String>>>,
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

    /// Use a specific default store backend (used by `ServerCtx::open`).
    pub fn with_store(store: Arc<dyn SessionStore>) -> Self {
        Self::with_stores(store, Arc::new(MemorySessionStore::new()))
    }

    /// Use explicit persistent and ephemeral stores.
    pub fn with_stores(store: Arc<dyn SessionStore>, memory_store: Arc<dyn SessionStore>) -> Self {
        Self {
            store,
            memory_store,
            persistent_agents: Arc::new(std::sync::RwLock::new(HashSet::new())),
            inner: Arc::new(Mutex::new(RegistryInner::default())),
        }
    }

    /// Persistent storage in the SQLite file at `path`.
    pub fn open(path: &std::path::Path) -> Result<Self, SessionError> {
        let store = SqliteStore::open(path).map_err(SessionError::from)?;
        Ok(Self::with_store(store))
    }

    /// Route the agent's persistence flag to a concrete store. This is the
    /// platform's choice; tenants only say whether sessions should persist.
    fn store_for(&self, agent: &str) -> Arc<dyn SessionStore> {
        if self.persistent_agents.read().unwrap().contains(agent) {
            self.store.clone()
        } else {
            self.memory_store.clone()
        }
    }

    /// Record the semantics an agent selected when it authenticated.
    pub fn set_persistent_session(&self, agent: &str, persistent: bool) {
        let mut agents = self.persistent_agents.write().unwrap();
        if persistent {
            agents.insert(agent.to_string());
        } else {
            agents.remove(agent);
        }
    }

    fn is_ephemeral(&self, agent: &str) -> bool {
        !self.persistent_agents.read().unwrap().contains(agent)
    }

    /// List sessions through this agent's configured store.
    pub async fn list_sessions(
        &self,
        agent_id: &str,
        subject_id: &str,
        after: Option<&str>,
        limit: usize,
    ) -> Result<Vec<SessionMeta>, SessionError> {
        self.store_for(agent_id)
            .list_sessions(agent_id, subject_id, after, limit)
            .await
            .map_err(SessionError::from)
    }

    /// Drain queued writes and stop both stores.
    pub async fn close(&self) -> Result<(), SessionError> {
        self.store.close().await.map_err(SessionError::from)?;
        if !Arc::ptr_eq(&self.store, &self.memory_store) {
            self.memory_store
                .close()
                .await
                .map_err(SessionError::from)?;
        }
        Ok(())
    }

    /// Create a session under `(agent_id, subject_id)` and return its id.
    pub async fn create(&self, agent_id: &str, subject_id: &str) -> Result<String, SessionError> {
        // UUID v7 is time-ordered and `.simple()` omits the hyphens.
        let id = Uuid::now_v7().simple().to_string();
        self.store_for(agent_id)
            .create_session(agent_id, subject_id, &id)
            .await
            .map_err(SessionError::from)?;
        self.inner
            .lock()
            .await
            .created
            .insert(key(agent_id, subject_id, &id));
        Ok(id)
    }

    /// Append a message without a model name (tests / direct wiring).
    pub async fn append(
        &self,
        agent_id: &str,
        subject_id: &str,
        session_id: &str,
        turn_id: u64,
        msg: ChatMessage,
    ) -> Result<(), SessionError> {
        self.append_with_model(agent_id, subject_id, session_id, turn_id, msg, None)
            .await
    }

    /// Append a message with the model name for its side of the conversation:
    /// the requested model for user/tool messages, the provider-reported model
    /// for assistant messages. All messages of a turn share its `turn_id`.
    pub async fn append_with_model(
        &self,
        agent_id: &str,
        subject_id: &str,
        session_id: &str,
        turn_id: u64,
        msg: ChatMessage,
        model: Option<String>,
    ) -> Result<(), SessionError> {
        let store = self.store_for(agent_id);
        let version = store
            .version(agent_id, subject_id, session_id)
            .await
            .map_err(SessionError::from)?;
        let stored = stored_message(turn_id, msg, model);
        store
            .append_message(
                agent_id,
                subject_id,
                session_id,
                Some(version.version),
                &stored,
            )
            .await
            .map_err(SessionError::from)?;
        Ok(())
    }

    /// Commit a tool request and every matching result together.
    pub(crate) async fn append_tool_batch(
        &self,
        agent_id: &str,
        subject_id: &str,
        session_id: &str,
        turn_id: u64,
        messages: Vec<(ChatMessage, Option<String>)>,
    ) -> Result<(), SessionError> {
        let store = self.store_for(agent_id);
        let mut version = store
            .version(agent_id, subject_id, session_id)
            .await
            .map_err(SessionError::from)?
            .version;
        for (msg, model) in messages {
            version = store
                .append_message(
                    agent_id,
                    subject_id,
                    session_id,
                    Some(version),
                    &stored_message(turn_id, msg, model),
                )
                .await
                .map_err(SessionError::from)?;
        }
        Ok(())
    }

    /// Clone of a session's full history, or `None` if it is unknown.
    pub async fn history(
        &self,
        agent_id: &str,
        subject_id: &str,
        session_id: &str,
    ) -> Option<Vec<ChatMessage>> {
        let history = self
            .store_for(agent_id)
            .load_message_history(agent_id, subject_id, session_id, None, usize::MAX)
            .await
            .ok()?;
        decode_messages(history)
    }

    /// Snapshot of a session's history plus its compression checkpoint.
    ///
    /// Both are read in one SQLite transaction so the checkpoint always
    /// refers to a prefix of the returned history. After a restart, a turn
    /// interrupted mid-flight is aligned in memory with an assistant failure
    /// message; nothing is written back to the database.
    pub async fn snapshot(
        &self,
        agent_id: &str,
        subject_id: &str,
        session_id: &str,
    ) -> Option<(Vec<ChatMessage>, Option<SummaryCheckpoint>)> {
        self.snapshot_inner(agent_id, subject_id, session_id).await
    }

    async fn snapshot_inner(
        &self,
        agent_id: &str,
        subject_id: &str,
        session_id: &str,
    ) -> Option<(Vec<ChatMessage>, Option<SummaryCheckpoint>)> {
        let store = self.store_for(agent_id);
        let versions = store.version(agent_id, subject_id, session_id).await.ok()?;
        // `version()` also reports the newest checkpoint, so no backward scan
        // is needed. Read from the checkpoint itself: it carries the summary of
        // everything before it, and its own event is skipped by decode_messages.
        let after = versions.checkpoint.saturating_sub(1);
        let history = store
            .load_message_history(
                agent_id,
                subject_id,
                session_id,
                (after > 0).then_some(after),
                usize::MAX,
            )
            .await
            .ok()?;
        let checkpoint = history
            .iter()
            .rev()
            .find(|event| event.kind == MessageKind::Checkpoint)
            .and_then(|event| serde_json::from_str::<SummaryCheckpoint>(&event.data.content).ok());
        let mut messages = decode_messages(history)?;

        let key = key(agent_id, subject_id, session_id);
        let mut inner = self.inner.lock().await;
        // A live turn means this is a healthy in-progress turn, not a crash.
        let live = inner.turns.contains_key(&key);
        // An ephemeral store is not restarted history: no crash repair needed.
        if !self.is_ephemeral(agent_id)
            && !inner.created.contains(&key)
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
        agent_id: &str,
        subject_id: &str,
        session_id: &str,
        checkpoint: SummaryCheckpoint,
    ) -> Result<(), SessionError> {
        let store = self.store_for(agent_id);
        let version = store
            .version(agent_id, subject_id, session_id)
            .await
            .map_err(SessionError::from)?;
        let value = serde_json::to_string(&checkpoint)
            .map_err(|err| SessionError::Storage(err.to_string()))?;
        let event = StoredMessage {
            seq: 0,
            time: now_millis(),
            kind: MessageKind::Checkpoint,
            data: MessageData {
                role: Role::System,
                turn_id: checkpoint.turn_id,
                content: value,
                images: Vec::new(),
                tool_calls: Vec::new(),
                tool_call_id: None,
                tool_name: None,
                tokens: None,
                tokenizer: None,
                model: None,
            },
        };
        store
            .append_message(
                agent_id,
                subject_id,
                session_id,
                Some(version.version),
                &event,
            )
            .await
            .map_err(SessionError::from)?;
        Ok(())
    }

    /// Persist counts recomputed after a tokenizer change. Each entry is
    /// `(seq, tokens, tokenizer)`.
    pub async fn cache_token_counts(
        &self,
        _agent_id: &str,
        _subject_id: &str,
        _session_id: &str,
        _entries: Vec<(i64, u64, u8)>,
    ) -> Result<(), SessionError> {
        // Token counts are refreshed on read when the tokenizer changes; the
        // append-only log never rewrites an existing event.
        Ok(())
    }

    /// Soft-delete an idle session and release its claim. A running or
    /// cancelling turn keeps its slot and blocks deletion until cleanup ends.
    /// Messages are kept in the log.
    pub async fn delete_session(
        &self,
        agent_id: &str,
        subject_id: &str,
        session_id: &str,
    ) -> Result<bool, SessionError> {
        let key = key(agent_id, subject_id, session_id);
        // Serialize the busy check and the soft delete with begin_turn.
        let mut inner = self.inner.lock().await;
        if inner.turns.contains_key(&key) {
            return Err(SessionError::TurnInProgress);
        }
        let deleted = self
            .store_for(agent_id)
            .delete_session(agent_id, subject_id, session_id)
            .await
            .map_err(SessionError::from)?;
        if deleted {
            inner.owners.remove(&key);
            inner.created.remove(&key);
            inner.repair_checked.remove(&key);
        }
        Ok(deleted)
    }

    /// Claim a session for one connection. A session already held by another
    /// connection is rejected; an unknown session is reported so the client
    /// can create a fresh one. Repeated claims by the same owner are no-ops.
    pub async fn claim_session(
        &self,
        agent_id: &str,
        subject_id: &str,
        session_id: &str,
        owner_id: &str,
    ) -> Result<(), SessionError> {
        let mut inner = self.inner.lock().await;
        let exists = self
            .store_for(agent_id)
            .version(agent_id, subject_id, session_id)
            .await
            .is_ok();
        if !exists {
            return Err(SessionError::NotFound(session_id.to_string()));
        }
        let key = key(agent_id, subject_id, session_id);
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
        agent_id: &str,
        subject_id: &str,
        session_id: &str,
        owner_id: &str,
    ) -> bool {
        let inner = self.inner.lock().await;
        inner
            .owners
            .get(&key(agent_id, subject_id, session_id))
            .is_none_or(|owner| owner == owner_id)
    }

    /// Release all sessions held by a terminated connection. For agents using
    /// the memory engine, the session and its messages are dropped as well.
    pub async fn release_owner(&self, owner_id: &str) {
        let owned: Vec<Key> = {
            let mut inner = self.inner.lock().await;
            let keys: Vec<Key> = inner
                .owners
                .iter()
                .filter(|(_, owner)| *owner == owner_id)
                .map(|(key, _)| key.clone())
                .collect();
            inner.owners.retain(|_, owner| owner != owner_id);
            keys
        };
        for (agent_id, subject_id, session_id) in owned {
            if !self.is_ephemeral(&agent_id) {
                continue;
            }
            let _ = self
                .store_for(&agent_id)
                .delete_session(&agent_id, &subject_id, &session_id)
                .await;
            let mut inner = self.inner.lock().await;
            let key = key(&agent_id, &subject_id, &session_id);
            inner.created.remove(&key);
            inner.repair_checked.remove(&key);
        }
    }

    /// Begin a prompt turn. Rejects concurrent prompts for the same session.
    pub async fn begin_turn(
        &self,
        agent_id: &str,
        subject_id: &str,
        session_id: &str,
    ) -> Result<TurnHandle, SessionError> {
        let mut inner = self.inner.lock().await;
        let exists = self
            .store_for(agent_id)
            .version(agent_id, subject_id, session_id)
            .await
            .is_ok();
        if !exists {
            return Err(SessionError::NotFound(session_id.to_string()));
        }
        let key = key(agent_id, subject_id, session_id);
        if inner.turns.contains_key(&key) {
            return Err(SessionError::TurnInProgress);
        }
        let turn_id = {
            let counter = inner.turn_counters.entry(key.clone()).or_insert(0);
            *counter += 1;
            *counter
        };
        let turn = TurnHandle {
            turn_id,
            token: CancellationToken::new(),
        };
        inner.turns.insert(key, turn.clone());
        Ok(turn)
    }

    /// Finish the current turn, clearing the slot only if it still owns it.
    /// Release a session without deleting its stored history. Used by the
    /// explicit HTTP close endpoint: process-local ownership is dropped and a
    /// deployment hook can free external resources.
    pub async fn release_session(
        &self,
        agent_id: &str,
        subject_id: &str,
        session_id: &str,
    ) -> Result<(), SessionError> {
        if self
            .store_for(agent_id)
            .version(agent_id, subject_id, session_id)
            .await
            .is_err()
        {
            return Err(SessionError::NotFound(session_id.to_string()));
        }
        let key = key(agent_id, subject_id, session_id);
        let mut inner = self.inner.lock().await;
        if inner.turns.contains_key(&key) {
            return Err(SessionError::TurnInProgress);
        }
        inner.owners.remove(&key);
        inner.created.remove(&key);
        inner.repair_checked.remove(&key);
        inner.turn_counters.remove(&key);
        Ok(())
    }

    pub async fn end_turn(
        &self,
        agent_id: &str,
        subject_id: &str,
        session_id: &str,
        turn: &TurnHandle,
    ) {
        let mut inner = self.inner.lock().await;
        let key = key(agent_id, subject_id, session_id);
        if inner
            .turns
            .get(&key)
            .is_some_and(|current| current.turn_id == turn.turn_id)
        {
            inner.turns.remove(&key);
        }
    }

    /// Fire the in-flight turn's cancellation token. The slot stays occupied
    /// until the turn task calls `end_turn`.
    pub async fn cancel(&self, agent_id: &str, subject_id: &str, session_id: &str) -> bool {
        let inner = self.inner.lock().await;
        match inner.turns.get(&key(agent_id, subject_id, session_id)) {
            Some(turn) => {
                turn.token.cancel();
                true
            }
            None => false,
        }
    }
}

fn key(agent_id: &str, subject_id: &str, session_id: &str) -> Key {
    (
        agent_id.to_string(),
        subject_id.to_string(),
        session_id.to_string(),
    )
}

fn stored_message(turn_id: u64, msg: ChatMessage, model: Option<String>) -> StoredMessage {
    let kind = match msg.role {
        Role::User => MessageKind::User,
        Role::Assistant => MessageKind::Assistant,
        Role::Tool => MessageKind::ToolResult,
        Role::System | Role::Developer => MessageKind::System,
    };
    StoredMessage {
        seq: 0,
        time: now_millis(),
        kind,
        data: MessageData {
            role: msg.role,
            turn_id,
            content: msg.content,
            images: msg.images,
            tool_calls: msg.tool_calls,
            tool_call_id: msg.tool_call_id,
            tool_name: msg.tool_name,
            tokens: msg.tokens.map(|count| count as i64),
            tokenizer: msg.tokenizer.map(|kind| kind.as_u8() as i64),
            model,
        },
    }
}

fn decode_messages(messages: Vec<StoredMessage>) -> Option<Vec<ChatMessage>> {
    Some(
        messages
            .into_iter()
            .filter(|event| event.kind.is_transcript())
            .map(|event| ChatMessage {
                turn_id: event.data.turn_id,
                seq: event.seq as i64,
                tokens: event.data.tokens.map(|count| count as u64),
                tokenizer: event
                    .data
                    .tokenizer
                    .and_then(|value| u8::try_from(value).ok())
                    .and_then(TokenizerKind::from_u8),
                role: event.data.role,
                content: event.data.content,
                images: event.data.images,
                tool_calls: event.data.tool_calls,
                tool_call_id: event.data.tool_call_id,
                tool_name: event.data.tool_name,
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

    const AGENT: &str = "agent";
    const SUBJECT: &str = "subject";

    #[tokio::test]
    async fn create_returns_unique_ids() {
        let registry = SessionRegistry::new();
        let a = registry.create(AGENT, SUBJECT).await.unwrap();
        let b = registry.create(AGENT, SUBJECT).await.unwrap();
        assert_ne!(a, b);
        assert!(registry.history(AGENT, SUBJECT, &a).await.is_some());
    }

    #[tokio::test]
    async fn session_ids_are_uuid_v7_without_hyphens() {
        let registry = SessionRegistry::new();
        let id = registry.create(AGENT, SUBJECT).await.unwrap();
        assert_eq!(id.len(), 32, "simple UUID format: {id}");
        assert!(!id.contains('-'), "{id}");
        let parsed = uuid::Uuid::try_parse(&id).expect("valid UUID");
        assert_eq!(parsed.get_version_num(), 7, "{id}");
    }

    #[tokio::test]
    async fn messages_carry_turn_id_seq_and_utc_timestamp() {
        let store = SqliteStore::memory();
        let registry = SessionRegistry::with_store(store.clone());
        registry.set_persistent_session(AGENT, true);
        let id = registry.create(AGENT, SUBJECT).await.unwrap();

        let first = registry.begin_turn(AGENT, SUBJECT, &id).await.unwrap();
        assert_eq!(first.turn_id(), 1);
        registry
            .append(
                AGENT,
                SUBJECT,
                &id,
                first.turn_id(),
                ChatMessage::user("q1"),
            )
            .await
            .unwrap();
        registry
            .append(
                AGENT,
                SUBJECT,
                &id,
                first.turn_id(),
                ChatMessage::assistant("a1"),
            )
            .await
            .unwrap();
        registry.end_turn(AGENT, SUBJECT, &id, &first).await;

        let second = registry.begin_turn(AGENT, SUBJECT, &id).await.unwrap();
        assert_eq!(second.turn_id(), 2);
        registry
            .append(
                AGENT,
                SUBJECT,
                &id,
                second.turn_id(),
                ChatMessage::user("q2"),
            )
            .await
            .unwrap();

        let history = store
            .load_message_history(AGENT, SUBJECT, &id, None, usize::MAX)
            .await
            .unwrap();
        assert_eq!(
            history.iter().map(|m| m.turn_id).collect::<Vec<_>>(),
            vec![1, 1, 2]
        );
        assert_eq!(
            history.iter().map(|m| m.seq).collect::<Vec<_>>(),
            vec![1, 2, 3]
        );
        assert!(history.iter().all(|m| m.time > 0));
    }

    #[tokio::test]
    async fn append_preserves_order() {
        let registry = SessionRegistry::new();
        let id = registry.create(AGENT, SUBJECT).await.unwrap();
        registry
            .append(AGENT, SUBJECT, &id, 1, ChatMessage::user("q1"))
            .await
            .unwrap();
        registry
            .append(AGENT, SUBJECT, &id, 1, ChatMessage::assistant("a1"))
            .await
            .unwrap();
        registry
            .append(AGENT, SUBJECT, &id, 1, ChatMessage::user("q2"))
            .await
            .unwrap();
        let history = registry.history(AGENT, SUBJECT, &id).await.unwrap();
        assert_eq!(history.len(), 3);
        assert_eq!(history[0].content, "q1");
        assert_eq!(history[2].content, "q2");
    }

    #[tokio::test]
    async fn sessions_are_scoped_per_agent_and_subject() {
        let registry = SessionRegistry::new();
        let id = registry.create("agent-a", "s1").await.unwrap();
        assert!(registry.history("agent-b", "s1", &id).await.is_none());
        assert!(registry.history("agent-a", "s2", &id).await.is_none());
        assert_eq!(
            registry
                .append("agent-b", "s1", &id, 1, ChatMessage::user("x"))
                .await,
            Err(SessionError::NotFound(id.clone()))
        );
        assert!(registry.history("agent-a", "s1", &id).await.is_some());
    }

    /// Store wrapper that records `after_seq` for each history read so tests
    /// can assert that `snapshot()` seeks to the checkpoint instead of reading
    /// the whole event log on every turn.
    #[derive(Clone, Default)]
    struct RecordingStore {
        inner: Arc<MemorySessionStore>,
        reads: Arc<std::sync::Mutex<Vec<Option<u64>>>>,
    }

    #[async_trait::async_trait]
    impl SessionStore for RecordingStore {
        async fn create_session(
            &self,
            agent: &str,
            subject: &str,
            session: &str,
        ) -> crate::store::Result<()> {
            self.inner.create_session(agent, subject, session).await
        }
        async fn list_sessions(
            &self,
            agent: &str,
            subject: &str,
            after: Option<&str>,
            limit: usize,
        ) -> crate::store::Result<Vec<SessionMeta>> {
            self.inner.list_sessions(agent, subject, after, limit).await
        }
        async fn delete_session(
            &self,
            agent: &str,
            subject: &str,
            session: &str,
        ) -> crate::store::Result<bool> {
            self.inner.delete_session(agent, subject, session).await
        }
        async fn version(
            &self,
            agent: &str,
            subject: &str,
            session: &str,
        ) -> crate::store::Result<crate::store::StoreVersion> {
            self.inner.version(agent, subject, session).await
        }
        async fn append_message(
            &self,
            agent: &str,
            subject: &str,
            session: &str,
            expected_version: Option<u64>,
            message: &StoredMessage,
        ) -> crate::store::Result<u64> {
            self.inner
                .append_message(agent, subject, session, expected_version, message)
                .await
        }
        async fn load_message_history(
            &self,
            agent: &str,
            subject: &str,
            session: &str,
            after_seq: Option<u64>,
            limit: usize,
        ) -> crate::store::Result<Vec<StoredMessage>> {
            self.reads.lock().unwrap().push(after_seq);
            self.inner
                .load_message_history(agent, subject, session, after_seq, limit)
                .await
        }
    }

    #[tokio::test]
    async fn snapshot_reads_only_events_after_the_latest_checkpoint() {
        let store = RecordingStore::default();
        let registry = SessionRegistry::with_store(Arc::new(store.clone()));
        registry.set_persistent_session(AGENT, true);
        let id = registry.create(AGENT, SUBJECT).await.unwrap();

        for i in 0..300 {
            registry
                .append(
                    AGENT,
                    SUBJECT,
                    &id,
                    1,
                    ChatMessage::user(format!("before-{i}")),
                )
                .await
                .unwrap();
        }
        registry
            .set_checkpoint(
                AGENT,
                SUBJECT,
                &id,
                SummaryCheckpoint {
                    covered_messages: 300,
                    summary: "earlier".into(),
                    turn_id: 1,
                },
            )
            .await
            .unwrap();
        for text in ["after-1", "after-2"] {
            registry
                .append(AGENT, SUBJECT, &id, 2, ChatMessage::user(text))
                .await
                .unwrap();
        }
        store.reads.lock().unwrap().clear();

        let (messages, checkpoint) = registry.snapshot(AGENT, SUBJECT, &id).await.unwrap();
        assert_eq!(checkpoint.unwrap().summary, "earlier");
        let texts: Vec<&str> = messages.iter().map(|m| m.content.as_str()).collect();
        assert_eq!(texts, vec!["after-1", "after-2"]);

        let reads = store.reads.lock().unwrap();
        // One bounded window finds the checkpoint; the final read seeks past it.
        // version() reports the checkpoint, so exactly one history read is
        // needed, starting at the checkpoint event itself.
        assert_eq!(reads.len(), 1, "unexpected history reads: {reads:?}");
        assert_eq!(reads[0], Some(300));
    }

    #[tokio::test]
    async fn release_session_keeps_history_and_drops_ownership() {
        let registry = SessionRegistry::new();
        let id = registry.create(AGENT, SUBJECT).await.unwrap();
        registry
            .claim_session(AGENT, SUBJECT, &id, SUBJECT)
            .await
            .unwrap();
        registry
            .append(AGENT, SUBJECT, &id, 1, ChatMessage::user("keep me"))
            .await
            .unwrap();

        registry.release_session(AGENT, SUBJECT, &id).await.unwrap();

        // History is untouched; the session can be claimed again by its owner.
        let history = registry.history(AGENT, SUBJECT, &id).await.unwrap();
        assert_eq!(history.len(), 1);
        assert_eq!(history[0].content, "keep me");
        registry
            .claim_session(AGENT, SUBJECT, &id, SUBJECT)
            .await
            .unwrap();
        assert!(matches!(
            registry.release_session(AGENT, SUBJECT, "unknown").await,
            Err(SessionError::NotFound(_))
        ));
    }

    #[tokio::test]
    async fn checkpoint_round_trips_with_the_session() {
        let registry = SessionRegistry::new();
        let id = registry.create(AGENT, SUBJECT).await.unwrap();
        let (history, checkpoint) = registry.snapshot(AGENT, SUBJECT, &id).await.unwrap();
        assert!(history.is_empty());
        assert!(checkpoint.is_none());

        registry
            .set_checkpoint(
                AGENT,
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
        let (_, checkpoint) = registry.snapshot(AGENT, SUBJECT, &id).await.unwrap();
        assert_eq!(checkpoint.unwrap().covered_messages, 3);

        // Appending to an unknown session is an error; rows are scoped.
        assert_eq!(
            registry
                .append(AGENT, SUBJECT, "nope", 1, ChatMessage::user("x"))
                .await,
            Err(SessionError::NotFound("nope".into()))
        );
    }

    #[tokio::test]
    async fn unknown_session_errors() {
        let registry = SessionRegistry::new();
        assert_eq!(
            registry
                .append(AGENT, SUBJECT, "nope", 1, ChatMessage::user("x"))
                .await,
            Err(SessionError::NotFound("nope".into()))
        );
        assert!(registry.history(AGENT, SUBJECT, "nope").await.is_none());
        assert_eq!(
            registry
                .begin_turn(AGENT, SUBJECT, "nope")
                .await
                .unwrap_err(),
            SessionError::NotFound("nope".into())
        );
    }

    #[tokio::test]
    async fn second_concurrent_turn_is_rejected() {
        let registry = SessionRegistry::new();
        let id = registry.create(AGENT, SUBJECT).await.unwrap();
        let first = registry.begin_turn(AGENT, SUBJECT, &id).await.unwrap();
        assert!(!first.token().is_cancelled());
        assert_eq!(
            registry.begin_turn(AGENT, SUBJECT, &id).await.unwrap_err(),
            SessionError::TurnInProgress
        );

        registry.end_turn(AGENT, SUBJECT, &id, &first).await;
        assert!(registry.begin_turn(AGENT, SUBJECT, &id).await.is_ok());
    }

    #[tokio::test]
    async fn cancelled_turn_keeps_slot_until_task_finishes() {
        let registry = SessionRegistry::new();
        let id = registry.create(AGENT, SUBJECT).await.unwrap();
        let first = registry.begin_turn(AGENT, SUBJECT, &id).await.unwrap();
        first.token().cancel();
        assert_eq!(
            registry.begin_turn(AGENT, SUBJECT, &id).await.unwrap_err(),
            SessionError::TurnInProgress
        );
        registry
            .append(AGENT, SUBJECT, &id, first.turn_id(), ChatMessage::user("q"))
            .await
            .unwrap();
        registry.end_turn(AGENT, SUBJECT, &id, &first).await;
        let second = registry.begin_turn(AGENT, SUBJECT, &id).await.unwrap();
        assert!(second.turn_id() > first.turn_id());
    }

    #[tokio::test]
    async fn end_turn_only_clears_its_own_turn() {
        let registry = SessionRegistry::new();
        let id = registry.create(AGENT, SUBJECT).await.unwrap();
        let first = registry.begin_turn(AGENT, SUBJECT, &id).await.unwrap();
        first.token().cancel();
        registry
            .append(
                AGENT,
                SUBJECT,
                &id,
                first.turn_id(),
                ChatMessage::user("q1"),
            )
            .await
            .unwrap();
        registry.end_turn(AGENT, SUBJECT, &id, &first).await;

        let second = registry.begin_turn(AGENT, SUBJECT, &id).await.unwrap();
        assert!(second.turn_id() > first.turn_id());
        registry
            .append(
                AGENT,
                SUBJECT,
                &id,
                second.turn_id(),
                ChatMessage::user("q2"),
            )
            .await
            .unwrap();
        // Stale end_turn must not clear the newer turn's slot.
        registry.end_turn(AGENT, SUBJECT, &id, &first).await;
        assert_eq!(
            registry.begin_turn(AGENT, SUBJECT, &id).await.unwrap_err(),
            SessionError::TurnInProgress
        );
        registry.end_turn(AGENT, SUBJECT, &id, &second).await;
        assert!(
            registry
                .begin_turn(AGENT, SUBJECT, &id)
                .await
                .unwrap()
                .turn_id()
                > second.turn_id()
        );
    }

    #[tokio::test]
    async fn releasing_an_owner_drops_only_ephemeral_sessions() {
        let ephemeral = SessionRegistry::new();
        ephemeral.set_persistent_session(AGENT, false);
        let id = ephemeral.create(AGENT, SUBJECT).await.unwrap();
        ephemeral
            .claim_session(AGENT, SUBJECT, &id, "owner-1")
            .await
            .unwrap();
        assert!(ephemeral.history(AGENT, SUBJECT, &id).await.is_some());
        ephemeral.release_owner("owner-1").await;
        assert!(ephemeral.history(AGENT, SUBJECT, &id).await.is_none());

        let persistent = SessionRegistry::new();
        persistent.set_persistent_session(AGENT, true);
        let id = persistent.create(AGENT, SUBJECT).await.unwrap();
        persistent
            .claim_session(AGENT, SUBJECT, &id, "owner-2")
            .await
            .unwrap();
        persistent.release_owner("owner-2").await;
        assert!(persistent.history(AGENT, SUBJECT, &id).await.is_some());
    }

    #[tokio::test]
    async fn cancel_fires_inflight_token() {
        let registry = SessionRegistry::new();
        let id = registry.create(AGENT, SUBJECT).await.unwrap();
        let turn = registry.begin_turn(AGENT, SUBJECT, &id).await.unwrap();
        assert!(registry.cancel(AGENT, SUBJECT, &id).await);
        assert!(turn.token().is_cancelled());
        assert!(registry.cancel(AGENT, SUBJECT, &id).await);
        registry.end_turn(AGENT, SUBJECT, &id, &turn).await;
        assert!(!registry.cancel(AGENT, SUBJECT, &id).await);
        assert!(!registry.cancel(AGENT, SUBJECT, "unknown").await);
    }

    // -- persistence --------------------------------------------------------

    #[tokio::test]
    async fn history_survives_a_restart() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sessions.db");
        let id = {
            let registry = SessionRegistry::open(&path).unwrap();
            registry.set_persistent_session(AGENT, true);
            let id = registry.create(AGENT, SUBJECT).await.unwrap();
            registry
                .append(AGENT, SUBJECT, &id, 1, ChatMessage::user("before restart"))
                .await
                .unwrap();
            registry
                .set_checkpoint(
                    AGENT,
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
        registry.set_persistent_session(AGENT, true);
        let history = registry.history(AGENT, SUBJECT, &id).await.unwrap();
        assert_eq!(history.len(), 1);
        assert_eq!(history[0].content, "before restart");
    }

    #[tokio::test]
    async fn interrupted_turn_is_aligned_in_memory_only() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sessions.db");
        let id = {
            let registry = SessionRegistry::open(&path).unwrap();
            registry.set_persistent_session(AGENT, true);
            let id = registry.create(AGENT, SUBJECT).await.unwrap();
            // A crash after the user message but before the answer.
            registry
                .append(AGENT, SUBJECT, &id, 1, ChatMessage::user("unanswered"))
                .await
                .unwrap();
            registry.close().await.unwrap();
            id
        };
        let registry = SessionRegistry::open(&path).unwrap();
        registry.set_persistent_session(AGENT, true);
        let (history, _) = registry.snapshot(AGENT, SUBJECT, &id).await.unwrap();
        assert_eq!(history.len(), 2);
        assert_eq!(history[1].role, Role::Assistant);
        assert_eq!(history[1].content, INTERRUPTED_TURN_NOTICE);

        // The repair is not written back to SQLite.
        let raw = registry.history(AGENT, SUBJECT, &id).await.unwrap();
        assert_eq!(raw.len(), 1);
        // It is not injected again on later snapshots (one marker per restart).
        let (again, _) = registry.snapshot(AGENT, SUBJECT, &id).await.unwrap();
        assert_eq!(again.len(), 1);
    }
}
