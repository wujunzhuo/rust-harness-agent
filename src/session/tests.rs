use super::*;
use std::sync::Arc;

use crate::context::{ChatMessage, INTERRUPTED_TURN_NOTICE, Role, SummaryCheckpoint};
use crate::error::SessionError;
use crate::store::{MemorySessionStore, SessionMeta, SessionStore, SqliteStore, StoredMessage};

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
    // version() reports the checkpoint, so exactly one history read is needed,
    // starting at the checkpoint event itself.
    assert_eq!(reads.len(), 1, "unexpected history reads: {reads:?}");
    assert_eq!(reads[0], Some(301));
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
    // Releasing removed the process-local counter; the next turn resumes
    // from the stored history instead of restarting at turn 1.
    let next = registry.begin_turn(AGENT, SUBJECT, &id).await.unwrap();
    assert_eq!(next.turn_id(), 2);
    registry.end_turn(AGENT, SUBJECT, &id, &next).await;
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
        registry
            .append(
                AGENT,
                SUBJECT,
                &id,
                2,
                ChatMessage::user("after checkpoint"),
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
    assert_eq!(history[0].content, "after checkpoint");
}

#[tokio::test]
async fn persistent_session_continues_turn_ids_after_restart() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("sessions.db");
    let (id, checkpoint_only_id) = {
        let registry = SessionRegistry::open(&path).unwrap();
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
        registry.end_turn(AGENT, SUBJECT, &id, &first).await;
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
        registry.end_turn(AGENT, SUBJECT, &id, &second).await;

        // A session whose only turn id is in the checkpoint summary (no active
        // messages after it) must also resume from that summary.
        let checkpoint_only_id = registry.create(AGENT, SUBJECT).await.unwrap();
        registry
            .append(
                AGENT,
                SUBJECT,
                &checkpoint_only_id,
                5,
                ChatMessage::user("old"),
            )
            .await
            .unwrap();
        registry
            .set_checkpoint(
                AGENT,
                SUBJECT,
                &checkpoint_only_id,
                SummaryCheckpoint {
                    covered_messages: 1,
                    summary: "old".into(),
                    turn_id: 5,
                },
            )
            .await
            .unwrap();
        registry.close().await.unwrap();
        (id, checkpoint_only_id)
    };

    let registry = SessionRegistry::open(&path).unwrap();
    registry.set_persistent_session(AGENT, true);
    let third = registry.begin_turn(AGENT, SUBJECT, &id).await.unwrap();
    assert_eq!(third.turn_id(), 3);
    registry.end_turn(AGENT, SUBJECT, &id, &third).await;

    let resumed = registry
        .begin_turn(AGENT, SUBJECT, &checkpoint_only_id)
        .await
        .unwrap();
    assert_eq!(resumed.turn_id(), 6);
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

#[tokio::test]
async fn force_end_turn_releases_a_dropped_handlers_slot() {
    let registry = SessionRegistry::new();
    let id = registry.create(AGENT, SUBJECT).await.unwrap();
    let first = registry.begin_turn(AGENT, SUBJECT, &id).await.unwrap();
    assert!(registry.begin_turn(AGENT, SUBJECT, &id).await.is_err());

    // Simulates a Drop guard firing when the HTTP future is aborted before
    // the spawned turn task takes ownership.
    registry.force_end_turn(AGENT, SUBJECT, &id, &first);
    let second = registry.begin_turn(AGENT, SUBJECT, &id).await.unwrap();
    assert_eq!(second.turn_id(), first.turn_id() + 1);

    // A stale guard must not clear the newer turn's slot.
    registry.force_end_turn(AGENT, SUBJECT, &id, &first);
    assert!(registry.begin_turn(AGENT, SUBJECT, &id).await.is_err());
    registry.end_turn(AGENT, SUBJECT, &id, &second).await;
}
