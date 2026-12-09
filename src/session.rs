//! Process-level session registry.
//!
//! Sessions — not apps — are the unit of isolation: they are keyed by
//! `(app_id, session_id)`, so a session is reachable only through the app it
//! was created under, and only by a client that presents its id (the id is
//! the access capability; UUIDv4 makes it unguessable). Two clients of the
//! same app never see each other's sessions unless one presents the other's
//! id.
//!
//! State is purely in-memory: a process restart loses everything (on-disk
//! persistence is a future step — this registry is where it would hook in).
//! Idle sessions expire after a TTL swept by the server's GC task via
//! [`SessionRegistry::evict_expired`]; a session survives disconnects and can
//! be reused by reconnecting with its id within the TTL.
//!
//! Each session also owns a temporary working directory — the cwd for its
//! tool subprocesses — created with the session and removed automatically
//! when the session is dropped or evicted, so it never outlives the
//! conversation.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use tempfile::TempDir;
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::context::{ChatMessage, SummaryCheckpoint};

/// Errors returned by [`SessionRegistry`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SessionError {
    #[error("session not found: {0}")]
    NotFound(String),
    #[error("a prompt turn is already in progress for this session")]
    TurnInProgress,
    /// The per-session temporary working directory could not be created.
    #[error("cannot create session workdir: {0}")]
    Workdir(String),
}

/// Identity of a live prompt turn: a registry-wide increasing id plus its
/// cancellation token.
///
/// [`SessionRegistry::end_turn`] clear only its own turn's slot. Turn ids are
/// monotonic for the lifetime of the registry and are never reused.
#[derive(Debug, Clone)]
pub struct TurnHandle {
    id: u64,
    token: CancellationToken,
}

impl TurnHandle {
    /// The turn's cancellation token (`session/cancel` fires it).
    pub fn token(&self) -> &CancellationToken {
        &self.token
    }
}

#[derive(Debug)]
struct Session {
    messages: Vec<ChatMessage>,
    /// Rolling compression checkpoint for the oldest messages. `None` until
    /// the first compression; stays in memory for the session's lifetime.
    checkpoint: Option<SummaryCheckpoint>,
    /// Set while a prompt turn is live.
    turn: Option<TurnHandle>,
    /// Last activity; the GC evicts sessions idle past the TTL.
    last_seen: Instant,
    /// Per-session temporary working directory — the cwd for this session's
    /// tool subprocesses (`bash`). Removed automatically when the session is
    /// dropped or evicted, so it never outlives the conversation.
    workdir: TempDir,
}

#[derive(Debug, Default)]
struct RegistryInner {
    sessions: HashMap<(String, String), Session>,
    next_turn_id: u64,
}

/// Shared, process-lifetime registry of all sessions. Cheap to clone (an
/// `Arc`).
#[derive(Debug, Default, Clone)]
pub struct SessionRegistry {
    inner: Arc<Mutex<RegistryInner>>,
}

impl SessionRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a new session under `app_id` and return its id.
    ///
    /// Each session owns a temporary working directory (the cwd for its tool
    /// subprocesses); it is removed when the session is dropped or evicted.
    pub async fn create(&self, app_id: &str) -> Result<String, SessionError> {
        // UUID v7 is time-ordered and `.simple()` omits the hyphens.
        let id = Uuid::now_v7().simple().to_string();
        // Created before taking the lock: a filesystem op should not block
        // the rest of the registry.
        let workdir = tempfile::Builder::new()
            .prefix("harness-agent-session-")
            .tempdir()
            .map_err(|e| SessionError::Workdir(e.to_string()))?;
        let mut inner = self.inner.lock().await;
        inner.sessions.insert(
            key(app_id, &id),
            Session {
                messages: Vec::new(),
                checkpoint: None,
                turn: None,
                last_seen: Instant::now(),
                workdir,
            },
        );
        Ok(id)
    }

    /// The session's temporary working directory path, or `None` if the
    /// session is unknown under `app_id`.
    pub async fn workdir(&self, app_id: &str, session_id: &str) -> Option<PathBuf> {
        let inner = self.inner.lock().await;
        inner
            .sessions
            .get(&key(app_id, session_id))
            .map(|session| session.workdir.path().to_path_buf())
    }

    /// Append a message to a session's history (and mark it active).
    pub async fn append(
        &self,
        app_id: &str,
        session_id: &str,
        msg: ChatMessage,
    ) -> Result<(), SessionError> {
        let mut inner = self.inner.lock().await;
        let session = inner
            .sessions
            .get_mut(&key(app_id, session_id))
            .ok_or_else(|| SessionError::NotFound(session_id.to_string()))?;
        session.messages.push(msg);
        session.last_seen = Instant::now();
        Ok(())
    }

    /// Clone of a session's full history, or `None` if the session is unknown
    /// under `app_id`. Marks the session active.
    pub async fn history(&self, app_id: &str, session_id: &str) -> Option<Vec<ChatMessage>> {
        let mut inner = self.inner.lock().await;
        let session = inner.sessions.get_mut(&key(app_id, session_id))?;
        session.last_seen = Instant::now();
        Some(session.messages.clone())
    }

    /// Snapshot of a session's history plus its compression checkpoint.
    ///
    /// One lock acquisition keeps the two consistent (a checkpoint always
    /// refers to a prefix of the history returned alongside it).
    pub async fn snapshot(
        &self,
        app_id: &str,
        session_id: &str,
    ) -> Option<(Vec<ChatMessage>, Option<SummaryCheckpoint>)> {
        let mut inner = self.inner.lock().await;
        let session = inner.sessions.get_mut(&key(app_id, session_id))?;
        session.last_seen = Instant::now();
        Some((session.messages.clone(), session.checkpoint.clone()))
    }

    /// Replace a session's compression checkpoint.
    pub async fn set_checkpoint(
        &self,
        app_id: &str,
        session_id: &str,
        checkpoint: SummaryCheckpoint,
    ) -> Result<(), SessionError> {
        let mut inner = self.inner.lock().await;
        let session = inner
            .sessions
            .get_mut(&key(app_id, session_id))
            .ok_or_else(|| SessionError::NotFound(session_id.to_string()))?;
        session.checkpoint = Some(checkpoint);
        session.last_seen = Instant::now();
        Ok(())
    }

    /// Begin a prompt turn: registers a fresh [`TurnHandle`] on the session.
    ///
    /// Fails with [`SessionError::TurnInProgress`] while the previous turn's
    /// task still owns the slot, including while cancellation is unwinding.
    pub async fn begin_turn(
        &self,
        app_id: &str,
        session_id: &str,
    ) -> Result<TurnHandle, SessionError> {
        let mut inner = self.inner.lock().await;
        // Destructure so `sessions` and `next_turn_id` borrow disjointly
        // (field access through the MutexGuard's DerefMut would not).
        let RegistryInner {
            sessions,
            next_turn_id,
        } = &mut *inner;
        let session = sessions
            .get_mut(&key(app_id, session_id))
            .ok_or_else(|| SessionError::NotFound(session_id.to_string()))?;
        if session.turn.is_some() {
            return Err(SessionError::TurnInProgress);
        }
        *next_turn_id = next_turn_id.checked_add(1).expect("turn id exhausted");
        let turn = TurnHandle {
            id: *next_turn_id,
            token: CancellationToken::new(),
        };
        session.turn = Some(turn.clone());
        session.last_seen = Instant::now();
        Ok(turn)
    }

    /// Finish the current turn. Clears the slot only if it still holds this
    /// turn's handle — after a cancel race a newer turn may own it.
    pub async fn end_turn(&self, app_id: &str, session_id: &str, turn: &TurnHandle) {
        let mut inner = self.inner.lock().await;
        if let Some(session) = inner.sessions.get_mut(&key(app_id, session_id)) {
            if session
                .turn
                .as_ref()
                .is_some_and(|current| current.id == turn.id)
            {
                session.turn = None;
            }
            session.last_seen = Instant::now();
        }
    }

    /// Fire the in-flight turn's cancellation token. The session slot remains
    /// occupied until the turn task completes and calls `end_turn`.
    /// Returns `true` if a turn was registered (repeated cancels are
    /// idempotent), `false` if the session or turn is unknown.
    pub async fn cancel(&self, app_id: &str, session_id: &str) -> bool {
        let mut inner = self.inner.lock().await;
        match inner.sessions.get_mut(&key(app_id, session_id)) {
            Some(session) => {
                session.last_seen = Instant::now();
                match session.turn.as_ref() {
                    Some(turn) => {
                        turn.token.cancel();
                        true
                    }
                    None => false,
                }
            }
            None => false,
        }
    }

    /// Drop sessions idle for at least `ttl` whose turn is not live; returns
    /// the number evicted. Called periodically by the server's GC task.
    pub async fn evict_expired(&self, ttl: Duration) -> usize {
        let mut inner = self.inner.lock().await;
        let now = Instant::now();
        let before = inner.sessions.len();
        inner.sessions.retain(|_, session| {
            session.turn.is_some() || now.duration_since(session.last_seen) < ttl
        });
        before - inner.sessions.len()
    }
}

fn key(app_id: &str, session_id: &str) -> (String, String) {
    (app_id.to_string(), session_id.to_string())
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
        // The same session id under a different app is a different (unknown)
        // session: cross-app access is structurally impossible.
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
    async fn session_owns_a_temporary_workdir() {
        let registry = SessionRegistry::new();
        let id = registry.create(APP).await.unwrap();

        // The session exposes a real, existing temporary directory.
        let wd = registry.workdir(APP, &id).await.expect("workdir");
        assert!(wd.is_dir(), "workdir exists: {wd:?}");
        // Unknown app/session -> None.
        assert!(registry.workdir("other-app", &id).await.is_none());

        // Eviction drops the session, which drops its TempDir and removes
        // the directory from disk.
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

        // Unknown sessions cannot be updated.
        assert_eq!(
            registry
                .set_checkpoint(
                    APP,
                    "nope",
                    SummaryCheckpoint {
                        covered_messages: 0,
                        summary: String::new(),
                    },
                )
                .await,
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

        // Cancellation is only a signal. The slot stays owned until the turn
        // task has stopped and explicitly ends its handle.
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

        // A cancelled turn still owns the slot until its task ends.
        assert_eq!(
            registry.begin_turn(APP, &id).await.unwrap_err(),
            SessionError::TurnInProgress
        );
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

        // The turn stays registered until end_turn, so a repeated cancel is
        // idempotent and still reports "a turn was active".
        assert!(registry.cancel(APP, &id).await);

        // Once the turn finishes, cancel is a no-op.
        registry.end_turn(APP, &id, &turn).await;
        assert!(!registry.cancel(APP, &id).await);
        // Cancelling an unknown session is a no-op too.
        assert!(!registry.cancel(APP, "unknown").await);
    }

    #[tokio::test]
    async fn evict_expired_drops_idle_sessions() {
        let registry = SessionRegistry::new();
        let id = registry.create(APP).await.unwrap();
        // A zero TTL evicts everything without a live turn.
        assert_eq!(registry.evict_expired(Duration::ZERO).await, 1);
        assert!(registry.history(APP, &id).await.is_none());
    }

    #[tokio::test]
    async fn evict_expired_keeps_fresh_and_live_turn_sessions() {
        let registry = SessionRegistry::new();
        let idle = registry.create(APP).await.unwrap();
        let busy = registry.create(APP).await.unwrap();
        let turn = registry.begin_turn(APP, &busy).await.unwrap();

        // Generous TTL: both sessions are fresh enough to survive.
        assert_eq!(registry.evict_expired(Duration::from_secs(900)).await, 0);
        // Zero TTL: the idle one goes, the live turn is spared.
        assert_eq!(registry.evict_expired(Duration::ZERO).await, 1);
        assert!(registry.history(APP, &idle).await.is_none());
        assert!(registry.history(APP, &busy).await.is_some());

        // A cancelled (but not yet ended) turn still owns the session slot.
        turn.token().cancel();
        assert_eq!(registry.evict_expired(Duration::ZERO).await, 0);
        assert!(registry.history(APP, &busy).await.is_some());

        // Once task cleanup ends the turn, it becomes evictable.
        registry.end_turn(APP, &busy, &turn).await;
        assert_eq!(registry.evict_expired(Duration::ZERO).await, 1);
        assert!(registry.history(APP, &busy).await.is_none());
    }
}
