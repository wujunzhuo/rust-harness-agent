//! SQLite [`SessionStore`]: append-only DSH-style events plus session metadata.
//! App configuration is delegated to [`crate::agent_profile::SqliteAgentProfileStore`].

use async_trait::async_trait;
use rusqlite::{Connection, OptionalExtension, params};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use tokio::sync::{mpsc, oneshot};

use super::{
    MessageKind, Result, SessionMeta, SessionStore, StoreError, StoreVersion, StoredMessage,
};
use crate::agent_profile::{
    AgentProfile, AgentProfileResolver, AgentProfileStore, SqliteAgentProfileStore,
};
use crate::auth::AuthContext;

impl From<mpsc::error::SendError<Command>> for StoreError {
    fn from(_: mpsc::error::SendError<Command>) -> Self {
        Self::Channel
    }
}

impl From<oneshot::error::RecvError> for StoreError {
    fn from(_: oneshot::error::RecvError) -> Self {
        Self::Channel
    }
}

enum Command {
    Create {
        agent: String,
        subject: String,
        session: String,
        reply: oneshot::Sender<Result<()>>,
    },
    List {
        agent: String,
        subject: String,
        after: Option<String>,
        limit: usize,
        reply: oneshot::Sender<Result<Vec<SessionMeta>>>,
    },
    Delete {
        agent: String,
        subject: String,
        session: String,
        reply: oneshot::Sender<Result<bool>>,
    },
    Version {
        agent: String,
        subject: String,
        session: String,
        reply: oneshot::Sender<Result<StoreVersion>>,
    },
    Append {
        agent: String,
        subject: String,
        session: String,
        expected: Option<u64>,
        message: StoredMessage,
        reply: oneshot::Sender<Result<u64>>,
    },
    History {
        agent: String,
        subject: String,
        session: String,
        after_seq: Option<u64>,
        limit: usize,
        reply: oneshot::Sender<Result<Vec<StoredMessage>>>,
    },
    Shutdown,
}

#[derive(Clone)]
pub struct SqliteStore {
    agents: SqliteAgentProfileStore,
    tx: mpsc::Sender<Command>,
    handle: Arc<Mutex<Option<JoinHandle<()>>>>,
}

impl SqliteStore {
    pub fn open(path: &Path) -> Result<Arc<Self>> {
        let conn = Connection::open(path).map_err(|err| StoreError::Open(err.to_string()))?;
        let agents = SqliteAgentProfileStore::open(path)?;
        Self::from_connection_with_apps(conn, agents)
    }

    pub fn memory() -> Arc<Self> {
        let conn = Connection::open_in_memory().expect("open in-memory sqlite");
        Self::from_connection_with_apps(conn, SqliteAgentProfileStore::memory())
            .expect("initialize in-memory sqlite")
    }

    fn from_connection_with_apps(
        conn: Connection,
        agents: SqliteAgentProfileStore,
    ) -> Result<Arc<Self>> {
        init_schema(&conn)?;
        conn.busy_timeout(std::time::Duration::from_secs(5))?;
        let (tx, rx) = mpsc::channel(1024);
        let handle = std::thread::Builder::new()
            .name("session-store".into())
            .spawn(move || run(conn, rx))
            .map_err(|err| StoreError::Open(err.to_string()))?;
        Ok(Arc::new(Self {
            agents,
            tx,
            handle: Arc::new(Mutex::new(Some(handle))),
        }))
    }

    async fn request<T>(
        &self,
        make: impl FnOnce(oneshot::Sender<Result<T>>) -> Command,
    ) -> Result<T> {
        let (reply, rx) = oneshot::channel();
        self.tx.send(make(reply)).await?;
        rx.await?
    }
}

#[async_trait]
impl AgentProfileResolver for SqliteStore {
    async fn profile_by_id(&self, auth: &AuthContext) -> Result<Option<AgentProfile>> {
        self.agents.profile_by_id(auth).await
    }
}

#[async_trait]
impl AgentProfileStore for SqliteStore {
    async fn profile_by_api_key(&self, api_key: &str) -> Result<Option<AgentProfile>> {
        self.agents.profile_by_api_key(api_key).await
    }

    async fn insert_profile(&self, row: AgentProfile) -> Result<()> {
        self.agents.insert_profile(row).await
    }
}

#[async_trait]
impl SessionStore for SqliteStore {
    async fn create_session(&self, agent: &str, subject: &str, session: &str) -> Result<()> {
        self.request(|reply| Command::Create {
            agent: agent.into(),
            subject: subject.into(),
            session: session.into(),
            reply,
        })
        .await
    }

    async fn list_sessions(
        &self,
        agent: &str,
        subject: &str,
        after: Option<&str>,
        limit: usize,
    ) -> Result<Vec<SessionMeta>> {
        self.request(|reply| Command::List {
            agent: agent.into(),
            subject: subject.into(),
            after: after.map(str::to_string),
            limit,
            reply,
        })
        .await
    }

    async fn delete_session(&self, agent: &str, subject: &str, session: &str) -> Result<bool> {
        self.request(|reply| Command::Delete {
            agent: agent.into(),
            subject: subject.into(),
            session: session.into(),
            reply,
        })
        .await
    }

    async fn version(&self, agent: &str, subject: &str, session: &str) -> Result<StoreVersion> {
        self.request(|reply| Command::Version {
            agent: agent.into(),
            subject: subject.into(),
            session: session.into(),
            reply,
        })
        .await
    }

    async fn append_message(
        &self,
        agent: &str,
        subject: &str,
        session: &str,
        expected_version: Option<u64>,
        message: &StoredMessage,
    ) -> Result<u64> {
        self.request(|reply| Command::Append {
            agent: agent.into(),
            subject: subject.into(),
            session: session.into(),
            expected: expected_version,
            message: message.clone(),
            reply,
        })
        .await
    }

    async fn load_message_history(
        &self,
        agent: &str,
        subject: &str,
        session: &str,
        after_seq: Option<u64>,
        limit: usize,
    ) -> Result<Vec<StoredMessage>> {
        self.request(|reply| Command::History {
            agent: agent.into(),
            subject: subject.into(),
            session: session.into(),
            after_seq,
            limit,
            reply,
        })
        .await
    }

    async fn close(&self) -> Result<()> {
        let handle = self.handle.lock().unwrap().take();
        if let Some(handle) = handle {
            let _ = self.tx.send(Command::Shutdown).await;
            let joined = tokio::task::spawn_blocking(move || handle.join())
                .await
                .map_err(|_| StoreError::Channel)?;
            joined.map_err(|_| StoreError::Channel)?;
        }
        Ok(())
    }
}

fn init_schema(conn: &Connection) -> Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS session_meta (
             agent_id TEXT NOT NULL,
             subject_id TEXT NOT NULL,
             session_id TEXT NOT NULL,
             deleted INTEGER NOT NULL DEFAULT 0,
             checkpoint_seq INTEGER NOT NULL DEFAULT 0,
             created_order INTEGER NOT NULL,
             PRIMARY KEY (agent_id, subject_id, session_id)
         );
         CREATE TABLE IF NOT EXISTS message (
             agent_id TEXT NOT NULL,
             subject_id TEXT NOT NULL,
             session_id TEXT NOT NULL,
             seq INTEGER NOT NULL,
             payload TEXT NOT NULL,
             PRIMARY KEY (agent_id, subject_id, session_id, seq)
         );
         CREATE INDEX IF NOT EXISTS message_session
             ON message(agent_id, subject_id, session_id, seq);",
    )?;
    Ok(())
}

fn run(mut conn: Connection, mut rx: mpsc::Receiver<Command>) {
    while let Some(command) = rx.blocking_recv() {
        match command {
            Command::Create {
                agent,
                subject,
                session,
                reply,
            } => {
                let result = (|| -> Result<()> {
                    let next: i64 = conn.query_row(
                        "SELECT COALESCE(MAX(created_order), 0) + 1 FROM session_meta",
                        [],
                        |row| row.get(0),
                    )?;
                    conn.execute(
                        "INSERT OR IGNORE INTO session_meta
                         (agent_id, subject_id, session_id, created_order)
                         VALUES (?1, ?2, ?3, ?4)",
                        params![agent, subject, session, next],
                    )?;
                    Ok(())
                })();
                let _ = reply.send(result);
            }
            Command::List {
                agent,
                subject,
                after,
                limit,
                reply,
            } => {
                let result = (|| -> Result<Vec<SessionMeta>> {
                    let mut stmt = conn.prepare(
                        "SELECT session_id, created_order FROM session_meta
                         WHERE agent_id = ?1 AND subject_id = ?2 AND deleted = 0
                         ORDER BY created_order DESC",
                    )?;
                    let rows = stmt
                        .query_map(params![agent, subject], |row| {
                            Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?))
                        })?
                        .collect::<std::result::Result<Vec<_>, _>>()?;
                    drop(stmt);
                    let after_order = after.as_ref().and_then(|id| {
                        rows.iter()
                            .find(|(session, _)| session == id)
                            .map(|(_, order)| *order)
                    });
                    Ok(rows
                        .into_iter()
                        .filter(|(_, order)| after_order.is_none_or(|cursor| *order < cursor))
                        .take(limit)
                        .map(|(session_id, _)| SessionMeta { session_id })
                        .collect())
                })();
                let _ = reply.send(result);
            }
            Command::Delete {
                agent,
                subject,
                session,
                reply,
            } => {
                let result = conn
                    .execute(
                        "UPDATE session_meta SET deleted = 1
                         WHERE agent_id = ?1 AND subject_id = ?2 AND session_id = ?3 AND deleted = 0",
                        params![agent, subject, session],
                    )
                    .map(|rows| rows > 0)
                    .map_err(StoreError::from);
                let _ = reply.send(result);
            }
            Command::Version {
                agent,
                subject,
                session,
                reply,
            } => {
                let result = session_version(&conn, &agent, &subject, &session);
                let _ = reply.send(result);
            }
            Command::Append {
                agent,
                subject,
                session,
                expected,
                message,
                reply,
            } => {
                let result = (|| -> Result<u64> {
                    let tx = conn.transaction()?;
                    let current = session_version(&tx, &agent, &subject, &session)?;
                    if let Some(expected) = expected
                        && current.version != expected
                    {
                        return Err(StoreError::Conflict {
                            expected,
                            found: current.version,
                        });
                    }
                    let seq = current.version + 1;
                    let is_checkpoint = message.kind == MessageKind::Checkpoint;
                    let mut stored = message;
                    stored.seq = seq;
                    tx.execute(
                        "INSERT INTO message(seq, agent_id, subject_id, session_id, payload)
                         VALUES (?1, ?2, ?3, ?4, ?5)",
                        params![
                            seq as i64,
                            agent,
                            subject,
                            session,
                            serde_json::to_string(&stored)?,
                        ],
                    )?;
                    if is_checkpoint {
                        tx.execute(
                            "UPDATE session_meta SET checkpoint_seq = ?4
                             WHERE agent_id = ?1 AND subject_id = ?2 AND session_id = ?3",
                            params![agent, subject, session, seq as i64],
                        )?;
                    }
                    tx.commit()?;
                    Ok(seq)
                })();
                let _ = reply.send(result);
            }
            Command::History {
                agent,
                subject,
                session,
                after_seq,
                limit,
                reply,
            } => {
                let result = (|| -> Result<Vec<StoredMessage>> {
                    session_version(&conn, &agent, &subject, &session)?;
                    let mut stmt = conn.prepare(
                        "SELECT payload FROM message
                         WHERE agent_id = ?1 AND subject_id = ?2 AND session_id = ?3 AND seq > ?4
                         ORDER BY seq LIMIT ?5",
                    )?;
                    let rows = stmt
                        .query_map(
                            params![
                                agent,
                                subject,
                                session,
                                after_seq.unwrap_or(0) as i64,
                                limit as i64,
                            ],
                            |row| row.get::<_, String>(0),
                        )?
                        .collect::<std::result::Result<Vec<_>, _>>()?;
                    rows.into_iter()
                        .map(|payload| serde_json::from_str(&payload).map_err(StoreError::from))
                        .collect()
                })();
                let _ = reply.send(result);
            }
            Command::Shutdown => break,
        }
    }
}

fn session_version(
    conn: &Connection,
    agent: &str,
    subject: &str,
    session: &str,
) -> Result<StoreVersion> {
    let meta: Option<(i64, i64)> = conn
        .query_row(
            "SELECT deleted, checkpoint_seq FROM session_meta
             WHERE agent_id = ?1 AND subject_id = ?2 AND session_id = ?3",
            params![agent, subject, session],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .optional()?;
    let Some((deleted, checkpoint)) = meta else {
        return Err(StoreError::NotFound(session.to_string()));
    };
    if deleted == 1 {
        return Err(StoreError::NotFound(session.to_string()));
    }
    let version: i64 = conn.query_row(
        "SELECT COALESCE(MAX(seq), 0) FROM message
         WHERE agent_id = ?1 AND subject_id = ?2 AND session_id = ?3",
        params![agent, subject, session],
        |row| row.get(0),
    )?;
    Ok(StoreVersion {
        version: version.max(0) as u64,
        checkpoint: checkpoint.max(0) as u64,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::Role;
    use crate::store::{MessageData, MessageKind, utc_now};

    fn message(kind: MessageKind, content: &str) -> StoredMessage {
        StoredMessage {
            seq: 0,
            time: crate::store::now_millis(),
            kind,
            data: MessageData {
                role: Role::User,
                turn_id: 1,
                content: content.into(),
                images: Vec::new(),
                tool_calls: Vec::new(),
                tool_call_id: None,
                tool_name: None,
                tokens: None,
                tokenizer: None,
                model: None,
            },
        }
    }

    #[test]
    fn utc_now_is_iso8601_utc() {
        let stamp = utc_now();
        assert_eq!(stamp.len(), 24);
        assert!(stamp.ends_with('Z'));
        assert_eq!(crate::store::civil_from_days(0), (1970, 1, 1));
    }

    #[tokio::test]
    async fn version_reports_newest_checkpoint_seq() {
        let store = SqliteStore::memory();
        store
            .create_session("agent", "subject", "s1")
            .await
            .unwrap();
        store
            .append_message(
                "agent",
                "subject",
                "s1",
                None,
                &message(MessageKind::User, "a"),
            )
            .await
            .unwrap();
        store
            .append_message(
                "agent",
                "subject",
                "s1",
                None,
                &message(MessageKind::Checkpoint, "{}"),
            )
            .await
            .unwrap();
        store
            .append_message(
                "agent",
                "subject",
                "s1",
                None,
                &message(MessageKind::User, "b"),
            )
            .await
            .unwrap();
        assert_eq!(
            store.version("agent", "subject", "s1").await.unwrap(),
            StoreVersion {
                version: 3,
                checkpoint: 2
            }
        );
    }

    #[tokio::test]
    async fn append_history_and_cas() {
        let store = SqliteStore::memory();
        store
            .create_session("agent", "subject", "s1")
            .await
            .unwrap();
        assert_eq!(
            store.version("agent", "subject", "s1").await.unwrap(),
            StoreVersion {
                version: 0,
                checkpoint: 0
            }
        );
        assert_eq!(
            store
                .append_message(
                    "agent",
                    "subject",
                    "s1",
                    Some(0),
                    &message(MessageKind::User, "a")
                )
                .await
                .unwrap(),
            1
        );
        assert!(matches!(
            store
                .append_message(
                    "agent",
                    "subject",
                    "s1",
                    Some(0),
                    &message(MessageKind::User, "b")
                )
                .await,
            Err(StoreError::Conflict {
                expected: 0,
                found: 1
            })
        ));
        store
            .append_message(
                "agent",
                "subject",
                "s1",
                Some(1),
                &message(MessageKind::Checkpoint, "ckpt"),
            )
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
        assert_eq!(history[1].kind, MessageKind::Checkpoint);
        let page = store
            .load_message_history("agent", "subject", "s1", Some(1), 10)
            .await
            .unwrap();
        assert_eq!(page.len(), 1);
        assert_eq!(page[0].data.content, "ckpt");
    }

    #[tokio::test]
    async fn delete_is_soft_and_hides_listing() {
        let store = SqliteStore::memory();
        store
            .create_session("agent", "subject", "s1")
            .await
            .unwrap();
        store
            .append_message(
                "agent",
                "subject",
                "s1",
                None,
                &message(MessageKind::User, "a"),
            )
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
