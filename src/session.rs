//! Session registry backed by SQLite.
//!
//! Sessions — not apps — are the unit of isolation: they are keyed by
//! `(app_id, session_id)`, so a session is reachable only through the app it
//! was created under, and only by a client that presents its id (the id is
//! the access capability). Two clients of the same app never see each other's
//! sessions unless one presents the other's id.
//!
//! History, tool results and the compression checkpoint live in SQLite and are
//! read on every access — there is no in-memory history cache. Only process-
//! local state stays in memory: live turn handles (a cancellation token cannot
//! be persisted) and session working-directory paths. A session therefore
//! survives both disconnects and process restarts within its TTL.
//!
//! Idle sessions are expired by the server's GC task via
//! [`SessionRegistry::evict_expired`], which deletes their rows and workdirs.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use serde_json::Value;
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::context::{ChatMessage, INTERRUPTED_TURN_NOTICE, Role, SummaryCheckpoint};
use crate::store::Store;

/// Errors returned by [`SessionRegistry`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SessionError {
    #[error("session not found: {0}")]
    NotFound(String),
    #[error("a prompt turn is already in progress for this session")]
    TurnInProgress,
    /// The per-session working directory could not be created.
    #[error("cannot create session workdir: {0}")]
    Workdir(String),
    #[error("session storage error: {0}")]
    Storage(String),
}

/// Identity of a live prompt turn: a registry-wide increasing id plus its
/// cancellation token. Process-local only.
#[derive(Debug, Clone)]
pub struct TurnHandle {
    id: u64,
    token: CancellationToken,
}

impl TurnHandle {
    pub fn token(&self) -> &CancellationToken {
        &self.token
    }
}

#[derive(Debug, Default)]
struct RegistryInner {
    /// Live turns. A cancelled turn keeps its slot until its task ends.
    turns: HashMap<(String, String), TurnHandle>,
    next_turn_id: u64,
    /// Lazy working directories, recreated after a restart on first access.
    workdirs: HashMap<(String, String), PathBuf>,
    /// Sessions created by this process: their snapshots are never "recovered".
    created: HashSet<(String, String)>,
    /// Loaded sessions whose first snapshot has been checked already, so an
    /// interrupted-turn marker is never injected twice.
    repair_checked: HashSet<(String, String)>,
}

/// Shared session registry. Cheap to clone (an `Arc`).
#[derive(Clone)]
pub struct SessionRegistry {
    store: Arc<Store>,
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
        Self::with_store(Store::memory())
    }

    /// Use a specific store handle (used by `ServerCtx::open`).
    pub fn with_store(store: Arc<Store>) -> Self {
        Self {
            store,
            inner: Arc::new(Mutex::new(RegistryInner::default())),
        }
    }

    /// Persistent storage in the SQLite file at `path`.
    pub fn open(path: &std::path::Path) -> Result<Self, SessionError> {
        let store = Store::open(path).map_err(|err| SessionError::Storage(err.to_string()))?;
        Ok(Self {
            store,
            inner: Arc::new(Mutex::new(RegistryInner::default())),
        })
    }

    /// Drain queued writes and stop the storage thread.
    pub async fn close(&self) -> Result<(), SessionError> {
        self.store
            .close()
            .await
            .map_err(|err| SessionError::Storage(err.to_string()))
    }

    /// Create a session under `app_id` and return its id.
    pub async fn create(&self, app_id: &str) -> Result<String, SessionError> {
        // UUID v7 is time-ordered and `.simple()` omits the hyphens.
        let id = Uuid::now_v7().simple().to_string();
        let workdir = workdir_path(app_id, &id);
        tokio::fs::create_dir_all(&workdir)
            .await
            .map_err(|err| SessionError::Workdir(err.to_string()))?;
        self.store
            .create(app_id, &id, now_millis())
            .await
            .map_err(|err| SessionError::Storage(err.to_string()))?;
        let mut inner = self.inner.lock().await;
        inner.workdirs.insert(key(app_id, &id), workdir);
        inner.created.insert(key(app_id, &id));
        drop(inner);
        Ok(id)
    }

    /// The session's working directory, creating it lazily after a restart.
    pub async fn workdir(&self, app_id: &str, session_id: &str) -> Option<PathBuf> {
        let key = key(app_id, session_id);
        let mut inner = self.inner.lock().await;
        if let Some(path) = inner.workdirs.get(&key) {
            return Some(path.clone());
        }
        let path = workdir_path(app_id, session_id);
        if tokio::fs::create_dir_all(&path).await.is_err() {
            return None;
        }
        inner.workdirs.insert(key, path.clone());
        Some(path)
    }

    /// Append a message to a session's history and mark it active.
    pub async fn append(
        &self,
        app_id: &str,
        session_id: &str,
        msg: ChatMessage,
    ) -> Result<(), SessionError> {
        let exists = self
            .store
            .exists(app_id, session_id)
            .await
            .map_err(|err| SessionError::Storage(err.to_string()))?;
        if !exists {
            return Err(SessionError::NotFound(session_id.to_string()));
        }
        let value =
            serde_json::to_value(&msg).map_err(|err| SessionError::Storage(err.to_string()))?;
        self.store
            .append(app_id, session_id, &value, now_millis())
            .await
            .map_err(|err| SessionError::Storage(err.to_string()))
    }

    /// Clone of a session's full history, or `None` if it is unknown.
    pub async fn history(&self, app_id: &str, session_id: &str) -> Option<Vec<ChatMessage>> {
        let snapshot = self.store.snapshot(app_id, session_id).await.ok()??;
        self.store
            .touch(app_id, session_id, now_millis())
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
        session_id: &str,
    ) -> Option<(Vec<ChatMessage>, Option<SummaryCheckpoint>)> {
        let snapshot = self.store.snapshot(app_id, session_id).await.ok()??;
        let mut messages = decode_messages(snapshot.messages)?;
        let checkpoint = snapshot
            .checkpoint
            .and_then(|value| serde_json::from_value::<SummaryCheckpoint>(value).ok());

        let key = key(app_id, session_id);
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

        self.store
            .touch(app_id, session_id, now_millis())
            .await
            .ok()?;
        Some((messages, checkpoint))
    }

    /// Replace a session's compression checkpoint.
    pub async fn set_checkpoint(
        &self,
        app_id: &str,
        session_id: &str,
        checkpoint: SummaryCheckpoint,
    ) -> Result<(), SessionError> {
        let value = serde_json::to_value(&checkpoint)
            .map_err(|err| SessionError::Storage(err.to_string()))?;
        self.store
            .set_checkpoint(app_id, session_id, &value)
            .await
            .map_err(|err| SessionError::Storage(err.to_string()))
    }

    /// Begin a prompt turn. Rejects concurrent prompts for the same session.
    pub async fn begin_turn(
        &self,
        app_id: &str,
        session_id: &str,
    ) -> Result<TurnHandle, SessionError> {
        let exists = self
            .store
            .exists(app_id, session_id)
            .await
            .map_err(|err| SessionError::Storage(err.to_string()))?;
        if !exists {
            return Err(SessionError::NotFound(session_id.to_string()));
        }
        let mut inner = self.inner.lock().await;
        let key = key(app_id, session_id);
        if inner.turns.contains_key(&key) {
            return Err(SessionError::TurnInProgress);
        }
        inner.next_turn_id = inner
            .next_turn_id
            .checked_add(1)
            .expect("turn id exhausted");
        let turn = TurnHandle {
            id: inner.next_turn_id,
            token: CancellationToken::new(),
        };
        inner.turns.insert(key, turn.clone());
        self.store
            .touch(app_id, session_id, now_millis())
            .await
            .map_err(|err| SessionError::Storage(err.to_string()))?;
        Ok(turn)
    }

    /// Finish the current turn, clearing the slot only if it still owns it.
    pub async fn end_turn(&self, app_id: &str, session_id: &str, turn: &TurnHandle) {
        let mut inner = self.inner.lock().await;
        let key = key(app_id, session_id);
        if inner
            .turns
            .get(&key)
            .is_some_and(|current| current.id == turn.id)
        {
            inner.turns.remove(&key);
        }
        self.store
            .touch(app_id, session_id, now_millis())
            .await
            .ok();
    }

    /// Fire the in-flight turn's cancellation token. The slot stays occupied
    /// until the turn task calls `end_turn`.
    pub async fn cancel(&self, app_id: &str, session_id: &str) -> bool {
        let inner = self.inner.lock().await;
        match inner.turns.get(&key(app_id, session_id)) {
            Some(turn) => {
                turn.token.cancel();
                true
            }
            None => false,
        }
    }

    /// Delete sessions idle for at least `ttl` whose turn is not live.
    /// Returns the number evicted.
    pub async fn evict_expired(&self, ttl: Duration) -> usize {
        let live: Vec<(String, String)> = self.inner.lock().await.turns.keys().cloned().collect();
        let ttl_ms = ttl.as_millis().min(i64::MAX as u128) as i64;
        let expired = match self.store.evict_expired(now_millis(), ttl_ms, live).await {
            Ok(expired) => expired,
            Err(err) => {
                tracing::warn!(err = %err, "session eviction failed");
                return 0;
            }
        };
        let count = expired.len();
        let mut inner = self.inner.lock().await;
        for key in expired {
            if let Some(workdir) = inner.workdirs.remove(&key) {
                let _ = tokio::fs::remove_dir_all(workdir).await;
            }
            inner.repair_checked.remove(&key);
            inner.created.remove(&key);
        }
        count
    }
}

fn now_millis() -> i64 {
    crate::store::now_millis()
}

fn key(app_id: &str, session_id: &str) -> (String, String) {
    (app_id.to_string(), session_id.to_string())
}

fn workdir_path(app_id: &str, session_id: &str) -> PathBuf {
    // App ids and session ids are operator/provider controlled; keep them out
    // of path components by hashing the pair into a fixed-safe directory name.
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    key(app_id, session_id).hash(&mut hasher);
    let name = format!("{:016x}", hasher.finish());
    std::env::temp_dir().join(format!("harness-agent-wd-{name}"))
}

fn decode_messages(messages: Vec<Value>) -> Option<Vec<ChatMessage>> {
    messages
        .into_iter()
        .map(serde_json::from_value::<ChatMessage>)
        .collect::<Result<Vec<_>, _>>()
        .ok()
}

/// A turn that ended without a final answer leaves the history unbalanced.
fn interrupted_turn(messages: &[ChatMessage]) -> bool {
    match messages.last() {
        None => false,
        Some(msg) => match msg.role {
            Role::User | Role::Tool => true,
            Role::Assistant => !msg.tool_calls.is_empty(),
            Role::System => false,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const APP: &str = "app";

    #[tokio::test]
    async fn create_returns_unique_ids() {
        let registry = SessionRegistry::new();
        let a = registry.create(APP).await.unwrap();
        let b = registry.create(APP).await.unwrap();
        assert_ne!(a, b);
        assert!(registry.history(APP, &a).await.is_some());
    }

    #[tokio::test]
    async fn session_ids_are_uuid_v7_without_hyphens() {
        let registry = SessionRegistry::new();
        let id = registry.create(APP).await.unwrap();
        assert_eq!(id.len(), 32, "simple UUID format: {id}");
        assert!(!id.contains('-'), "{id}");
        let parsed = uuid::Uuid::try_parse(&id).expect("valid UUID");
        assert_eq!(parsed.get_version_num(), 7, "{id}");
    }

    #[tokio::test]
    async fn append_preserves_order() {
        let registry = SessionRegistry::new();
        let id = registry.create(APP).await.unwrap();
        registry
            .append(APP, &id, ChatMessage::user("q1"))
            .await
            .unwrap();
        registry
            .append(APP, &id, ChatMessage::assistant("a1"))
            .await
            .unwrap();
        registry
            .append(APP, &id, ChatMessage::user("q2"))
            .await
            .unwrap();
        let history = registry.history(APP, &id).await.unwrap();
        assert_eq!(history.len(), 3);
        assert_eq!(history[0].content, "q1");
        assert_eq!(history[2].content, "q2");
    }

    #[tokio::test]
    async fn sessions_are_scoped_per_app() {
        let registry = SessionRegistry::new();
        let id = registry.create("app-a").await.unwrap();
        assert!(registry.history("app-b", &id).await.is_none());
        assert_eq!(
            registry.append("app-b", &id, ChatMessage::user("x")).await,
            Err(SessionError::NotFound(id.clone()))
        );
        assert!(registry.history("app-a", &id).await.is_some());
    }

    #[tokio::test]
    async fn session_owns_a_working_directory() {
        let registry = SessionRegistry::new();
        let id = registry.create(APP).await.unwrap();
        let wd = registry.workdir(APP, &id).await.expect("workdir");
        assert!(wd.is_dir(), "workdir exists: {wd:?}");
        assert_ne!(registry.workdir("other-app", &id).await, Some(wd.clone()));

        assert_eq!(registry.evict_expired(Duration::ZERO).await, 1);
        assert!(!wd.exists(), "workdir cleaned up after eviction: {wd:?}");
    }

    #[tokio::test]
    async fn checkpoint_round_trips_with_the_session() {
        let registry = SessionRegistry::new();
        let id = registry.create(APP).await.unwrap();
        let (history, checkpoint) = registry.snapshot(APP, &id).await.unwrap();
        assert!(history.is_empty());
        assert!(checkpoint.is_none());

        registry
            .set_checkpoint(
                APP,
                &id,
                SummaryCheckpoint {
                    covered_messages: 3,
                    summary: "earlier".into(),
                },
            )
            .await
            .unwrap();
        let (_, checkpoint) = registry.snapshot(APP, &id).await.unwrap();
        assert_eq!(checkpoint.unwrap().covered_messages, 3);

        // Appending to an unknown session is an error; rows are app-scoped.
        assert_eq!(
            registry.append(APP, "nope", ChatMessage::user("x")).await,
            Err(SessionError::NotFound("nope".into()))
        );
    }

    #[tokio::test]
    async fn unknown_session_errors() {
        let registry = SessionRegistry::new();
        assert_eq!(
            registry.append(APP, "nope", ChatMessage::user("x")).await,
            Err(SessionError::NotFound("nope".into()))
        );
        assert!(registry.history(APP, "nope").await.is_none());
        assert_eq!(
            registry.begin_turn(APP, "nope").await.unwrap_err(),
            SessionError::NotFound("nope".into())
        );
    }

    #[tokio::test]
    async fn second_concurrent_turn_is_rejected() {
        let registry = SessionRegistry::new();
        let id = registry.create(APP).await.unwrap();
        let first = registry.begin_turn(APP, &id).await.unwrap();
        assert!(!first.token().is_cancelled());
        assert_eq!(
            registry.begin_turn(APP, &id).await.unwrap_err(),
            SessionError::TurnInProgress
        );

        registry.end_turn(APP, &id, &first).await;
        assert!(registry.begin_turn(APP, &id).await.is_ok());
    }

    #[tokio::test]
    async fn cancelled_turn_keeps_slot_until_task_finishes() {
        let registry = SessionRegistry::new();
        let id = registry.create(APP).await.unwrap();
        let first = registry.begin_turn(APP, &id).await.unwrap();
        first.token().cancel();
        assert_eq!(
            registry.begin_turn(APP, &id).await.unwrap_err(),
            SessionError::TurnInProgress
        );
        registry.end_turn(APP, &id, &first).await;
        let second = registry.begin_turn(APP, &id).await.unwrap();
        assert!(second.id > first.id);
    }

    #[tokio::test]
    async fn end_turn_only_clears_its_own_turn() {
        let registry = SessionRegistry::new();
        let id = registry.create(APP).await.unwrap();
        let first = registry.begin_turn(APP, &id).await.unwrap();
        first.token().cancel();
        registry.end_turn(APP, &id, &first).await;

        let second = registry.begin_turn(APP, &id).await.unwrap();
        assert!(second.id > first.id);
        registry.end_turn(APP, &id, &first).await;
        assert_eq!(
            registry.begin_turn(APP, &id).await.unwrap_err(),
            SessionError::TurnInProgress
        );
        registry.end_turn(APP, &id, &second).await;
        assert!(registry.begin_turn(APP, &id).await.unwrap().id > second.id);
    }

    #[tokio::test]
    async fn cancel_fires_inflight_token() {
        let registry = SessionRegistry::new();
        let id = registry.create(APP).await.unwrap();
        let turn = registry.begin_turn(APP, &id).await.unwrap();
        assert!(registry.cancel(APP, &id).await);
        assert!(turn.token().is_cancelled());
        assert!(registry.cancel(APP, &id).await);
        registry.end_turn(APP, &id, &turn).await;
        assert!(!registry.cancel(APP, &id).await);
        assert!(!registry.cancel(APP, "unknown").await);
    }

    #[tokio::test]
    async fn evict_expired_drops_idle_sessions() {
        let registry = SessionRegistry::new();
        let id = registry.create(APP).await.unwrap();
        assert_eq!(registry.evict_expired(Duration::ZERO).await, 1);
        assert!(registry.history(APP, &id).await.is_none());
    }

    #[tokio::test]
    async fn evict_expired_keeps_fresh_and_live_turn_sessions() {
        let registry = SessionRegistry::new();
        let idle = registry.create(APP).await.unwrap();
        let busy = registry.create(APP).await.unwrap();
        let turn = registry.begin_turn(APP, &busy).await.unwrap();

        assert_eq!(registry.evict_expired(Duration::from_secs(900)).await, 0);
        assert_eq!(registry.evict_expired(Duration::ZERO).await, 1);
        assert!(registry.history(APP, &idle).await.is_none());
        assert!(registry.history(APP, &busy).await.is_some());

        turn.token().cancel();
        assert_eq!(registry.evict_expired(Duration::ZERO).await, 0);
        registry.end_turn(APP, &busy, &turn).await;
        assert_eq!(registry.evict_expired(Duration::ZERO).await, 1);
        assert!(registry.history(APP, &busy).await.is_none());
    }

    // -- persistence --------------------------------------------------------

    #[tokio::test]
    async fn history_survives_a_restart() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sessions.db");
        let id = {
            let registry = SessionRegistry::open(&path).unwrap();
            let id = registry.create(APP).await.unwrap();
            registry
                .append(APP, &id, ChatMessage::user("before restart"))
                .await
                .unwrap();
            registry
                .set_checkpoint(
                    APP,
                    &id,
                    SummaryCheckpoint {
                        covered_messages: 1,
                        summary: "checkpoint".into(),
                    },
                )
                .await
                .unwrap();
            registry.close().await.unwrap();
            id
        };
        let registry = SessionRegistry::open(&path).unwrap();
        let history = registry.history(APP, &id).await.unwrap();
        assert_eq!(history.len(), 1);
        assert_eq!(history[0].content, "before restart");
    }

    #[tokio::test]
    async fn interrupted_turn_is_aligned_in_memory_only() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sessions.db");
        let id = {
            let registry = SessionRegistry::open(&path).unwrap();
            let id = registry.create(APP).await.unwrap();
            // A crash after the user message but before the answer.
            registry
                .append(APP, &id, ChatMessage::user("unanswered"))
                .await
                .unwrap();
            registry.close().await.unwrap();
            id
        };
        let registry = SessionRegistry::open(&path).unwrap();
        let (history, _) = registry.snapshot(APP, &id).await.unwrap();
        assert_eq!(history.len(), 2);
        assert_eq!(history[1].role, Role::Assistant);
        assert_eq!(history[1].content, INTERRUPTED_TURN_NOTICE);

        // The repair is not written back to SQLite.
        let raw = registry.history(APP, &id).await.unwrap();
        assert_eq!(raw.len(), 1);
        // It is not injected again on later snapshots (one marker per restart).
        let (again, _) = registry.snapshot(APP, &id).await.unwrap();
        assert_eq!(again.len(), 1);
    }
}
