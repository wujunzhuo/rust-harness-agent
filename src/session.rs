//! In-memory session store.
//!
//! Each session owns its message history (user/assistant/tool messages,
//! appended in order) and, while a prompt turn is in flight, a
//! [`CancellationToken`] that `session/cancel` fires to interrupt the turn.
//!
//! Sessions live only for the lifetime of the process (the agent advertises
//! `loadSession: false`).

use std::collections::HashMap;

use std::sync::Arc;
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::context::ChatMessage;

/// Errors returned by [`SessionStore`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SessionError {
    #[error("session not found: {0}")]
    NotFound(String),
    #[error("a prompt turn is already in progress for this session")]
    TurnInProgress,
}

/// State of one session.
#[derive(Debug, Default)]
struct Session {
    messages: Vec<ChatMessage>,
    /// Set while a prompt turn is running; fired by `session/cancel`.
    cancel_token: Option<CancellationToken>,
}

/// Shared, process-lifetime store of all sessions. Cheap to clone (an `Arc`).
#[derive(Debug, Default, Clone)]
pub struct SessionStore {
    inner: Arc<Mutex<HashMap<String, Session>>>,
}

impl SessionStore {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// Create a new session and return its id.
    pub async fn create(&self) -> String {
        let id = Uuid::new_v4().to_string();
        self.inner.lock().await.insert(id.clone(), Session::default());
        id
    }

    /// Append a message to a session's history.
    pub async fn append(&self, session_id: &str, msg: ChatMessage) -> Result<(), SessionError> {
        let mut sessions = self.inner.lock().await;
        let session = sessions
            .get_mut(session_id)
            .ok_or_else(|| SessionError::NotFound(session_id.to_string()))?;
        session.messages.push(msg);
        Ok(())
    }

    /// Clone of a session's full history, or `None` if the session is unknown.
    pub async fn history(&self, session_id: &str) -> Option<Vec<ChatMessage>> {
        self.inner.lock().await.get(session_id).map(|s| s.messages.clone())
    }

    /// Begin a prompt turn: creates the turn's [`CancellationToken`] and
    /// registers it on the session.
    ///
    /// Fails with [`SessionError::TurnInProgress`] if another turn is already
    /// running (v1 does not queue concurrent prompts per session).
    pub async fn begin_turn(&self, session_id: &str) -> Result<CancellationToken, SessionError> {
        let mut sessions = self.inner.lock().await;
        let session = sessions
            .get_mut(session_id)
            .ok_or_else(|| SessionError::NotFound(session_id.to_string()))?;
        if session.cancel_token.is_some() {
            return Err(SessionError::TurnInProgress);
        }
        let token = CancellationToken::new();
        session.cancel_token = Some(token.clone());
        Ok(token)
    }

    /// Finish the current turn: drop its cancellation token.
    pub async fn end_turn(&self, session_id: &str) {
        if let Some(session) = self.inner.lock().await.get_mut(session_id) {
            session.cancel_token = None;
        }
    }

    /// Fire the in-flight turn's cancellation token.
    ///
    /// Returns `true` if a turn was active and got cancelled.
    pub async fn cancel(&self, session_id: &str) -> bool {
        let guard = self.inner.lock().await;
        match guard.get(session_id).and_then(|s| s.cancel_token.clone()) {
            Some(token) => {
                token.cancel();
                true
            }
            None => false,
        }
    }

    /// Whether a prompt turn is currently in flight for the session.
    pub async fn turn_active(&self, session_id: &str) -> bool {
        self.inner
            .lock()
            .await
            .get(session_id)
            .is_some_and(|s| s.cancel_token.is_some())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn create_returns_unique_ids() {
        let store = SessionStore::new();
        let a = store.create().await;
        let b = store.create().await;
        assert_ne!(a, b);
        assert!(store.history(&a).await.is_some());
    }

    #[tokio::test]
    async fn append_preserves_order() {
        let store = SessionStore::new();
        let id = store.create().await;
        store.append(&id, ChatMessage::user("q1")).await.unwrap();
        store.append(&id, ChatMessage::assistant("a1")).await.unwrap();
        store.append(&id, ChatMessage::user("q2")).await.unwrap();
        let history = store.history(&id).await.unwrap();
        assert_eq!(history.len(), 3);
        assert_eq!(history[0].content, "q1");
        assert_eq!(history[2].content, "q2");
    }

    #[tokio::test]
    async fn unknown_session_errors() {
        let store = SessionStore::new();
        assert_eq!(
            store.append("nope", ChatMessage::user("x")).await,
            Err(SessionError::NotFound("nope".into()))
        );
        assert!(store.history("nope").await.is_none());
        assert_eq!(
            store.begin_turn("nope").await,
            Err(SessionError::NotFound("nope".into()))
        );
    }

    #[tokio::test]
    async fn second_concurrent_turn_is_rejected() {
        let store = SessionStore::new();
        let id = store.create().await;
        let first = store.begin_turn(&id).await.unwrap();
        assert!(!first.is_cancelled());
        assert_eq!(store.begin_turn(&id).await, Err(SessionError::TurnInProgress));
        assert!(store.turn_active(&id).await);

        store.end_turn(&id).await;
        assert!(!store.turn_active(&id).await);
        assert!(store.begin_turn(&id).await.is_ok());
    }

    #[tokio::test]
    async fn cancel_fires_inflight_token() {
        let store = SessionStore::new();
        let id = store.create().await;
        let token = store.begin_turn(&id).await.unwrap();

        assert!(store.cancel(&id).await);
        assert!(token.is_cancelled());

        // The token stays registered until the turn task calls end_turn, so a
        // repeated cancel is idempotent and still reports "a turn was active".
        assert!(store.cancel(&id).await);

        // Once the turn finishes, cancel is a no-op.
        store.end_turn(&id).await;
        assert!(!store.cancel(&id).await);
        // Cancelling an unknown session is a no-op too.
        assert!(!store.cancel("unknown").await);
    }
}