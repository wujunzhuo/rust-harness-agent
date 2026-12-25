//! Session registry state, ownership claims and live turn handles.

use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::context::{ChatMessage, INTERRUPTED_TURN_NOTICE, Role, SummaryCheckpoint};
use crate::error::{SessionCloseError, SessionError};
use crate::store::{
    MemorySessionStore, MessageData, MessageKind, SessionMeta, SessionStore, SqliteStore,
    StoreVersion, StoredMessage, Usage, now_millis,
};

use super::codec::{decode_messages, decode_usage, interrupted_turn, stored_message, usage_event};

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
    /// Owner id that currently owns each session. Process-local: released by
    /// the close endpoint or when the owning client terminates.
    owners: HashMap<Key, String>,
    /// Sessions created by this process: their snapshots are never "recovered".
    created: HashSet<Key>,
    /// Loaded sessions whose first snapshot has been checked already, so an
    /// interrupted-turn marker is never injected twice.
    repair_checked: HashSet<Key>,
    /// Process-local allocation cache for turn numbers. Hydrated from the
    /// session store when absent (after a process restart or explicit release)
    /// so persistent sessions continue numbering instead of starting at 1.
    turn_counters: HashMap<Key, u64>,
}

/// Live turns, kept under a std mutex so a `Drop` guard in the HTTP handler
/// can synchronously release a slot when a client aborts mid-request. A
/// cancelled turn keeps its slot until its task ends.
type TurnSlots = Arc<std::sync::Mutex<HashMap<Key, TurnHandle>>>;

/// Hook invoked when a client closes a session. It releases external
/// resources and does not delete the stored message log.
pub type SessionCloseHook = Arc<
    dyn Fn(
            String,
            String,
            String,
        ) -> Pin<Box<dyn Future<Output = Result<(), SessionCloseError>> + Send>>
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
    turns: TurnSlots,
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
    /// In-memory SQLite storage: useful for tests and for running without a DB
    /// file.
    pub fn new() -> Self {
        Self::with_store(SqliteStore::memory())
    }

    /// Use a specific default store backend.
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
            turns: Arc::new(std::sync::Mutex::new(HashMap::new())),
        }
    }

    /// Persistent storage in the SQLite file at `path`.
    pub fn open(path: &std::path::Path) -> Result<Self, SessionError> {
        let store = SqliteStore::open(path).map_err(SessionError::from)?;
        Ok(Self::with_store(store))
    }

    /// Route the agent's persistence flag to a concrete store. This is the
    /// server's choice; profiles only say whether sessions should persist.
    fn store_for(&self, agent: &str) -> Arc<dyn SessionStore> {
        if self.persistent_agents.read().unwrap().contains(agent) {
            self.store.clone()
        } else {
            self.memory_store.clone()
        }
    }

    /// Record the persistence semantics chosen for an agent.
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
            .map(|_| ())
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
    ) -> Result<ChatMessage, SessionError> {
        let store = self.store_for(agent_id);
        let version = store
            .version(agent_id, subject_id, session_id)
            .await
            .map_err(SessionError::from)?;
        let stored = stored_message(turn_id, msg.clone(), model);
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
        Ok(msg)
    }

    /// Commit a tool request and every matching result together.
    pub(crate) async fn append_tool_batch(
        &self,
        agent_id: &str,
        subject_id: &str,
        session_id: &str,
        turn_id: u64,
        messages: Vec<(ChatMessage, Option<String>)>,
    ) -> Result<Vec<ChatMessage>, SessionError> {
        let store = self.store_for(agent_id);
        let mut version = store
            .version(agent_id, subject_id, session_id)
            .await
            .map_err(SessionError::from)?
            .version;
        let mut appended = Vec::with_capacity(messages.len());
        for (msg, model) in messages {
            version = store
                .append_message(
                    agent_id,
                    subject_id,
                    session_id,
                    Some(version),
                    &stored_message(turn_id, msg.clone(), model),
                )
                .await
                .map_err(SessionError::from)?;
            appended.push(msg);
        }
        Ok(appended)
    }

    /// Clone of a session's active history (events after the newest
    /// checkpoint), or `None` if it is unknown.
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
        Some(decode_messages(history))
    }

    /// Snapshot of a session's active history plus its compression checkpoint.
    ///
    /// The store clamps the history cursor to the newest checkpoint, so the
    /// returned history starts after that checkpoint and the returned
    /// checkpoint summary covers the omitted prefix of the full log. After a
    /// restart, a turn interrupted mid-flight is aligned in memory with an
    /// assistant failure message; nothing is written back to the database.
    pub async fn snapshot(
        &self,
        agent_id: &str,
        subject_id: &str,
        session_id: &str,
    ) -> Option<(Vec<ChatMessage>, Option<SummaryCheckpoint>)> {
        self.snapshot_with_usage(agent_id, subject_id, session_id)
            .await
            .map(|(messages, checkpoint, _)| (messages, checkpoint))
    }

    /// Snapshot plus the latest `usage` record, read in one store pass so a
    /// turn can keep its prompt baseline in memory instead of re-reading the
    /// whole event log before every LLM call.
    pub async fn snapshot_with_usage(
        &self,
        agent_id: &str,
        subject_id: &str,
        session_id: &str,
    ) -> Option<(Vec<ChatMessage>, Option<SummaryCheckpoint>, Option<Usage>)> {
        let store = self.store_for(agent_id);
        let versions = store.version(agent_id, subject_id, session_id).await.ok()?;
        // Stores clamp the cursor to the newest checkpoint, so only the active
        // window is read. The checkpoint summary comes from version metadata.
        let history = store
            .load_message_history(
                agent_id,
                subject_id,
                session_id,
                Some(versions.checkpoint),
                usize::MAX,
            )
            .await
            .ok()?;
        let checkpoint = versions
            .checkpoint_summary
            .as_deref()
            .and_then(|summary| serde_json::from_str::<SummaryCheckpoint>(summary).ok());
        let last_usage = history.iter().rev().find_map(decode_usage);
        let mut messages = decode_messages(history);

        let key = key(agent_id, subject_id, session_id);
        let mut inner = self.inner.lock().await;
        // A live turn means this is a healthy in-progress turn, not a crash.
        let live = self.turns.lock().unwrap().contains_key(&key);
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
        Some((messages, checkpoint, last_usage))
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
                model: None,
            },
            surface_op: None,
            ignorable: Some(true),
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

    /// Append the token accounting for one LLM call. `estimated` marks values
    /// produced by the local estimator because the provider reported no usage.
    /// Always appended as a new event; existing events are never rewritten.
    pub async fn record_usage(
        &self,
        agent_id: &str,
        subject_id: &str,
        session_id: &str,
        counts: &Usage,
    ) -> Result<(), SessionError> {
        let store = self.store_for(agent_id);
        let version = store
            .version(agent_id, subject_id, session_id)
            .await
            .map_err(SessionError::from)?;
        let event = usage_event(counts.turn_id, counts)
            .map_err(|err| SessionError::Storage(err.to_string()))?;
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

    /// Most recent usage record for a session, when one was written.
    /// Reads are clamped to the newest checkpoint, so records before it are
    /// not visible.
    pub async fn last_usage(
        &self,
        agent_id: &str,
        subject_id: &str,
        session_id: &str,
    ) -> Option<Usage> {
        let events = self
            .store_for(agent_id)
            .load_message_history(agent_id, subject_id, session_id, None, usize::MAX)
            .await
            .ok()?;
        events.iter().rev().find_map(decode_usage)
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
        if self.turns.lock().unwrap().contains_key(&key) {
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
            inner.turn_counters.remove(&key);
        }
        Ok(deleted)
    }

    /// Claim a session for one owner. A session already held by another owner
    /// is rejected; an unknown session is reported so the client can create a
    /// fresh one. Repeated claims by the same owner are no-ops.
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

    /// Whether an owner owns a session. Unclaimed sessions are open to the
    /// first owner that uses them.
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

    /// Release all sessions held by a terminated owner. For agents using the
    /// ephemeral memory engine, the session is soft-deleted and its log is
    /// later swept together with it.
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
            inner.turn_counters.remove(&key);
        }
    }

    /// Begin a prompt turn. Rejects concurrent prompts for the same session.
    pub async fn begin_turn(
        &self,
        agent_id: &str,
        subject_id: &str,
        session_id: &str,
    ) -> Result<TurnHandle, SessionError> {
        let store = self.store_for(agent_id);
        let version = store
            .version(agent_id, subject_id, session_id)
            .await
            .map_err(SessionError::from)?;
        let key = key(agent_id, subject_id, session_id);
        let mut inner = self.inner.lock().await;
        if self.turns.lock().unwrap().contains_key(&key) {
            return Err(SessionError::TurnInProgress);
        }
        let turn_id = match inner.turn_counters.get(&key) {
            Some(counter) => {
                let next = counter.saturating_add(1);
                inner.turn_counters.insert(key.clone(), next);
                next
            }
            None => {
                // Numbering is per session, not per process. On the first turn
                // handled after a restart (or after release_session) recover
                // the last stored turn from the checkpoint summary and the
                // active events after that checkpoint.
                let last =
                    latest_turn_id(&*store, agent_id, subject_id, session_id, &version).await?;
                let next = last.saturating_add(1);
                inner.turn_counters.insert(key.clone(), next);
                next
            }
        };
        let turn = TurnHandle {
            turn_id,
            token: CancellationToken::new(),
        };
        self.turns.lock().unwrap().insert(key, turn.clone());
        Ok(turn)
    }

    /// Release a session without deleting its stored history. Process-local
    /// ownership is dropped; `POST /v1/turn/close` invokes the optional
    /// cleanup hook after this method succeeds.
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
        if self.turns.lock().unwrap().contains_key(&key) {
            return Err(SessionError::TurnInProgress);
        }
        inner.owners.remove(&key);
        inner.created.remove(&key);
        inner.repair_checked.remove(&key);
        inner.turn_counters.remove(&key);
        Ok(())
    }

    /// Finish the current turn, clearing the slot only if it still owns it.
    pub async fn end_turn(
        &self,
        agent_id: &str,
        subject_id: &str,
        session_id: &str,
        turn: &TurnHandle,
    ) {
        self.force_end_turn(agent_id, subject_id, session_id, turn);
    }

    /// Synchronous variant of [`Self::end_turn`] for `Drop` guards in the
    /// HTTP handler, where an aborted client future cannot `.await`.
    pub fn force_end_turn(
        &self,
        agent_id: &str,
        subject_id: &str,
        session_id: &str,
        turn: &TurnHandle,
    ) {
        let mut turns = self.turns.lock().unwrap();
        let key = key(agent_id, subject_id, session_id);
        if turns
            .get(&key)
            .is_some_and(|current| current.turn_id == turn.turn_id)
        {
            turns.remove(&key);
        }
    }

    /// Fire the in-flight turn's cancellation token. The slot stays occupied
    /// until the turn task calls `end_turn`.
    pub async fn cancel(&self, agent_id: &str, subject_id: &str, session_id: &str) -> bool {
        match self
            .turns
            .lock()
            .unwrap()
            .get(&key(agent_id, subject_id, session_id))
        {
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

/// Last turn number already present in the store for one session. `version`
/// identifies the newest checkpoint and supplies its summary (`turn_id` is
/// the last fully covered turn); active events after it may have newer ids.
async fn latest_turn_id(
    store: &dyn SessionStore,
    agent_id: &str,
    subject_id: &str,
    session_id: &str,
    version: &StoreVersion,
) -> Result<u64, SessionError> {
    let checkpoint_turn = version
        .checkpoint_summary
        .as_deref()
        .and_then(|raw| serde_json::from_str::<SummaryCheckpoint>(raw).ok())
        .map_or(0, |checkpoint| checkpoint.turn_id);
    if version.version == 0 {
        return Ok(0);
    }
    if version.checkpoint > 0 && version.checkpoint == version.version {
        // The newest event is the checkpoint itself; there is no active
        // history after it to scan.
        return Ok(checkpoint_turn);
    }
    let mut last = checkpoint_turn;
    let history = store
        .load_message_history(
            agent_id,
            subject_id,
            session_id,
            Some(version.checkpoint),
            usize::MAX,
        )
        .await
        .map_err(SessionError::from)?;
    for message in history {
        last = last.max(message.turn_id);
    }
    Ok(last)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn usage_is_appended_and_read_back() {
        let sessions = SessionRegistry::new();
        let id = sessions.create("agent", "subject").await.unwrap();
        assert!(sessions.last_usage("agent", "subject", &id).await.is_none());

        let real = Usage {
            covered_seq: 2,
            prompt_tokens: 10,
            completion_tokens: 2,
            last_completion_tokens: 2,
            reasoning_tokens: 0,
            llm_calls: 1,
            estimated: false,
            turn_id: 1,
            time: 1_000,
        };
        sessions
            .record_usage("agent", "subject", &id, &real)
            .await
            .unwrap();
        assert_eq!(
            sessions.last_usage("agent", "subject", &id).await,
            Some(real)
        );

        let estimate = Usage {
            covered_seq: 4,
            prompt_tokens: 20,
            completion_tokens: 3,
            last_completion_tokens: 3,
            reasoning_tokens: 1,
            llm_calls: 2,
            estimated: true,
            turn_id: 1,
            time: 2_000,
        };
        sessions
            .record_usage("agent", "subject", &id, &estimate)
            .await
            .unwrap();
        assert_eq!(
            sessions.last_usage("agent", "subject", &id).await,
            Some(estimate)
        );

        // Metadata events must not leak into the model transcript.
        assert!(
            sessions
                .history("agent", "subject", &id)
                .await
                .unwrap()
                .is_empty()
        );
    }
}
